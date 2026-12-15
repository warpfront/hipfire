// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

// Split-K sparse-attention (QSA) decode for the Q8_0 K/V cache, head_dim 256, EIGHT query heads
// per KV head (Qwen4-35B-A3B: 16 query heads over 2 KV heads), 1..=few_row_limit rows (grid z =
// rows), on exact gfx1151 (the body also runs on gfx1100; not admitted there).
//
// Module `qsa_decode_splitk_q8_g8` (`kernels::QSA_DECODE_SPLITK_Q8_G8_SRC`): the partial kernel
// only. The merge is `qsa_decode_splitk_combine_lds_f32` of `qsa_decode_splitk.hip` (module
// `qsa_decode_splitk`) over the same workspace records, ((row * n_heads + head) * splits + split)
// * SPLITK_WS_STRIDE floats = (m, l, acc[256]); the constants below mirror that file's.
//
// `qsa_decode_splitk_partial_q8_g8` is `qsa_decode_splitk_partial_fp8` (the recordable gfx1201
// route: grid [n_kv_heads, splits, rows], block 256, one block serves the eight query heads of a
// KV head from one K read and one V read, slice bounds derived in the kernel from
// `position_start + row`, dynamic LDS 36 B per slice entry sized by the host from the
// position-independent shape bound, static LDS `maxes[8][8]`) with the K/V decode replaced by the
// Q8_0 body of the per-head attention kernels in tensor_ops.hip:
//   * Q8_0 cache [token][n_kv_heads][8 blocks][34 B]: f16 scale then 32 int8 codes; head row 272 B,
//     token row n_kv_heads * 272 B. value = f32(code) * f32(scale).
//   * Key score = the incumbent's `qsa_kv_key_dots<Q8, HG>` chain for each of the eight heads: per
//     32-channel block, `dot = sum_d q[d] * code[d]` ascending d from +0, then
//     `total += dot * scale_block` in ascending block order; `score = total / sqrt(head_dim)`.
//     So every score is bitwise the per-head kernel's score; only the cross-slice softmax merge
//     association (slice-local max / expf, combine) differs. KLD-gated, not bit-exact.
//   * Value channel = `qsa_kv_value<Q8>`: `(float)(signed char)code * scale`, one thread per channel,
//     ascending-token accumulation per slice.
// Position-rebindable (the host declares `position_start` as a PositionPlusU32 kernarg), so the
// same arithmetic runs recorded, captured and eager.

#include <hip/hip_runtime.h>

#define SPLITK_Q8_GROUP 8
#define SPLITK_HD 256
#define SPLITK_WS_STRIDE 258
#define SPLITK_FLT_LOWEST (-3.402823466e+38f)
#define SPLITK_SUM_ACC(acc, w, v) ((acc) += (w) * (v))

static __device__ __forceinline__ float splitk_q8_code(unsigned int word, int byte) {
    return (float)((int)(word << (24 - 8 * byte)) >> 24);
}

static __device__ __forceinline__ float splitk_q8_half(unsigned int bits) {
    return (float)__builtin_bit_cast(_Float16, (unsigned short)bits);
}

// One 32-channel block of codes against the eight query heads: `total[j] += dot_j * scale`.
static __device__ __forceinline__ void splitk_q8_block_dots(
    const float* __restrict__ q, int q_stride, const float (&code)[32], float scale,
    float (&total)[SPLITK_Q8_GROUP]) {
#pragma unroll
    for (int j = 0; j < SPLITK_Q8_GROUP; ++j) {
        const float* qh = q + (size_t)j * q_stride;
        float dot = 0.0f;
#pragma unroll
        for (int d = 0; d < 32; ++d) dot += qh[d] * code[d];
        total[j] += dot * scale;
    }
}

extern "C" __global__ __launch_bounds__(256) void qsa_decode_splitk_partial_q8_g8(
    const float* __restrict__ q_with_gate,
    const unsigned char* __restrict__ full_keys,
    const unsigned char* __restrict__ full_values,
    const int* __restrict__ selected,
    float* __restrict__ workspace,
    int rows,
    int position_start,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int budget_blocks,
    int compress,
    int capacity,
    int full_capacity,
    int splits) {
    extern __shared__ float splitk_q8_lds[];
    __shared__ float maxes[SPLITK_Q8_GROUP][8];
    const int tid = (int)threadIdx.x;
    const int kv_head = (int)blockIdx.x;
    const int split = (int)blockIdx.y;
    const int row = (int)blockIdx.z;
    if (row >= rows || kv_head >= n_kv_heads || split >= splits) return;
    if (head_dim != SPLITK_HD || n_heads != n_kv_heads * SPLITK_Q8_GROUP) return;
    if ((int)blockDim.x != SPLITK_HD) return;

    const int visible = position_start + row + 1;
    const int block_count = visible / compress;
    const int chosen = budget_blocks < block_count ? budget_blocks : block_count;
    int len = chosen * compress + visible - block_count * compress;
    if (len > capacity) len = capacity;
    const int per = (len + splits - 1) / splits;
    const int begin = split * per;
    const int end = min(len, begin + per);
    const int n = end > begin ? end - begin : 0;

    const int head0 = kv_head * SPLITK_Q8_GROUP;
    float* ws = workspace + (size_t)((row * n_heads + head0) * splits + split) * SPLITK_WS_STRIDE;
    const size_t ws_head_step = (size_t)splits * SPLITK_WS_STRIDE;
    const int channel = tid;
    if (n == 0) {
        if (tid < SPLITK_Q8_GROUP) {
            float* rec = ws + (size_t)tid * ws_head_step;
            rec[0] = SPLITK_FLT_LOWEST;
            rec[1] = 0.0f;
        }
#pragma unroll
        for (int j = 0; j < SPLITK_Q8_GROUP; ++j) ws[(size_t)j * ws_head_step + 2 + channel] = 0.0f;
        return;
    }

    float* weights = splitk_q8_lds;
    int* row_tokens = reinterpret_cast<int*>(splitk_q8_lds + SPLITK_Q8_GROUP * n);
    const size_t row_bytes = (size_t)n_kv_heads * 272;  // n_kv_heads * (head_dim / 32) * 34
    const int* slice_selected = selected + (size_t)row * capacity + begin;
    const float* q = q_with_gate + (size_t)row * 2 * n_heads * head_dim + (size_t)head0 * 2 * head_dim;
    const int q_stride = 2 * head_dim;
    const float inv_scale_div = sqrtf((float)head_dim);

    // Scoring: thread = token (the incumbent's serial per-block dot chains for the eight heads).
    float lane_max[SPLITK_Q8_GROUP];
#pragma unroll
    for (int j = 0; j < SPLITK_Q8_GROUP; ++j) lane_max[j] = SPLITK_FLT_LOWEST;
    for (int i = tid; i < n; i += (int)blockDim.x) {
        const int token = slice_selected[i];
        const bool ok = token >= 0 && token < full_capacity && token < visible;
        row_tokens[i] = ok ? token : -1;
        float score[SPLITK_Q8_GROUP];
#pragma unroll
        for (int j = 0; j < SPLITK_Q8_GROUP; ++j) score[j] = 0.0f;
        if (ok) {
            // A pair of blocks is 68 bytes, 4-byte aligned: word 0 = scale0 | codes0[0..1],
            // words 1..7 = codes0[2..29], word 8 = codes0[30..31] | scale1, words 9..16 = codes1.
            const unsigned int* pairs = reinterpret_cast<const unsigned int*>(
                full_keys + (size_t)token * row_bytes + (size_t)kv_head * 272);
            float total[SPLITK_Q8_GROUP];
#pragma unroll
            for (int j = 0; j < SPLITK_Q8_GROUP; ++j) total[j] = 0.0f;
#pragma unroll 1
            for (int pair = 0; pair < SPLITK_HD / 64; ++pair) {
                unsigned int w[17];
#pragma unroll
                for (int k = 0; k < 17; ++k) w[k] = pairs[pair * 17 + k];
                float code[32];
                code[0] = splitk_q8_code(w[0], 2);
                code[1] = splitk_q8_code(w[0], 3);
#pragma unroll
                for (int k = 1; k < 8; ++k) {
#pragma unroll
                    for (int b = 0; b < 4; ++b) code[4 * k - 2 + b] = splitk_q8_code(w[k], b);
                }
                code[30] = splitk_q8_code(w[8], 0);
                code[31] = splitk_q8_code(w[8], 1);
                splitk_q8_block_dots(q + pair * 64, q_stride, code, splitk_q8_half(w[0] & 0xFFFFu), total);
#pragma unroll
                for (int k = 0; k < 8; ++k) {
#pragma unroll
                    for (int b = 0; b < 4; ++b) code[4 * k + b] = splitk_q8_code(w[9 + k], b);
                }
                splitk_q8_block_dots(q + pair * 64 + 32, q_stride, code, splitk_q8_half(w[8] >> 16), total);
            }
#pragma unroll
            for (int j = 0; j < SPLITK_Q8_GROUP; ++j) {
                score[j] += total[j];
                score[j] /= inv_scale_div;
                lane_max[j] = fmaxf(lane_max[j], score[j]);
            }
        }
        *reinterpret_cast<float4*>(weights + i * SPLITK_Q8_GROUP) =
            make_float4(score[0], score[1], score[2], score[3]);
        *reinterpret_cast<float4*>(weights + i * SPLITK_Q8_GROUP + 4) =
            make_float4(score[4], score[5], score[6], score[7]);
    }
#pragma unroll
    for (int j = 0; j < SPLITK_Q8_GROUP; ++j) {
        float m = lane_max[j];
        for (int offset = 16; offset > 0; offset >>= 1) m = fmaxf(m, __shfl_xor(m, offset, 32));
        if ((tid & 31) == 0) maxes[j][tid >> 5] = m;
    }
    __syncthreads();
    float slice_max[SPLITK_Q8_GROUP];
#pragma unroll
    for (int j = 0; j < SPLITK_Q8_GROUP; ++j) {
        float m = maxes[j][0];
#pragma unroll
        for (int w = 1; w < 8; ++w) m = fmaxf(m, maxes[j][w]);
        slice_max[j] = m;
    }
    for (int i = tid; i < n; i += (int)blockDim.x) {
        float4* w4 = reinterpret_cast<float4*>(weights + i * SPLITK_Q8_GROUP);
        const float4 a = w4[0];
        const float4 b = w4[1];
        if (row_tokens[i] >= 0) {
            w4[0] = make_float4(expf(a.x - slice_max[0]), expf(a.y - slice_max[1]),
                                expf(a.z - slice_max[2]), expf(a.w - slice_max[3]));
            w4[1] = make_float4(expf(b.x - slice_max[4]), expf(b.y - slice_max[5]),
                                expf(b.z - slice_max[6]), expf(b.w - slice_max[7]));
        } else {
            w4[0] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            w4[1] = w4[0];
        }
    }
    __syncthreads();

    // Value phase: thread = channel; each selected V element is decoded once for the eight chains.
    const unsigned char* block =
        full_values + (size_t)kv_head * 272 + (size_t)(channel >> 5) * 34;
    auto load = [&](int token) -> float {
        const unsigned char* b = block + (size_t)token * row_bytes;
        return (float)(signed char)b[2 + (channel & 31)] *
               splitk_q8_half(*reinterpret_cast<const unsigned short*>(b));
    };
    float den[SPLITK_Q8_GROUP];
    float num[SPLITK_Q8_GROUP];
#pragma unroll
    for (int j = 0; j < SPLITK_Q8_GROUP; ++j) {
        den[j] = 0.0f;
        num[j] = 0.0f;
    }
    auto accumulate = [&](int i, float value) {
        const float4 a = *reinterpret_cast<const float4*>(weights + i * SPLITK_Q8_GROUP);
        const float4 b = *reinterpret_cast<const float4*>(weights + i * SPLITK_Q8_GROUP + 4);
        const float w[SPLITK_Q8_GROUP] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
        for (int j = 0; j < SPLITK_Q8_GROUP; ++j) {
            den[j] += w[j];
            SPLITK_SUM_ACC(num[j], w[j], value);
        }
    };
    constexpr int UNROLL = 8;
    int i = 0;
    for (; i + UNROLL <= n; i += UNROLL) {
        float value[UNROLL];
        int token[UNROLL];
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            token[u] = row_tokens[i + u];
            value[u] = load(token[u] < 0 ? 0 : token[u]);
        }
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) accumulate(i + u, token[u] < 0 ? 0.0f : value[u]);
    }
    for (; i < n; ++i) {
        const int token = row_tokens[i];
        accumulate(i, token < 0 ? 0.0f : load(token));
    }
#pragma unroll
    for (int j = 0; j < SPLITK_Q8_GROUP; ++j) {
        float* rec = ws + (size_t)j * ws_head_step;
        if (tid == 0) {
            rec[0] = slice_max[j];
            rec[1] = den[j];
        }
        rec[2 + channel] = num[j];
    }
}
