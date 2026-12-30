// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

// Multi-lane FP8 split-K QSA decode attention (fn-lanes), exact gfx1201,
// head_dim 256, eight query heads per KV head (n_heads == 8 * n_kv_heads,
// e.g. Qwen4-35B-A3B 16q / 2kv). Appended after mq_fwht256.h and
// qsa_decode_splitk.hip as its own module (`qsa_lanes_splitk_fp8`), so the
// singleton `qsa_decode_splitk` code object is untouched.
//
// Each lane runs the exact arithmetic of `qsa_decode_splitk_partial_fp8` and
// `qsa_decode_splitk_combine_lds_f32` on its own state pointers, position and
// 1..=8 rows, with optional fused `mq_rotate_x` in the combine launch (one
// head is one 256-value MQ group):
//   qsa_decode_splitk_partial_fp8_lanes:
//     grid [n_kv_heads, splits, lanes * max_rows], block 256,
//     dynamic LDS 36 * ceil(max_shape_selected / splits) bytes.
//   qsa_decode_splitk_combine_rot_f32_lanes:
//     grid [n_heads, 1, lanes * max_rows], block 256, static LDS 576 B.
#if defined(__GFX12__)
#define QSA_SPLITK_LANES_MAX 8

struct QsaSplitKLanes {
    const unsigned char* full_keys[QSA_SPLITK_LANES_MAX];
    const unsigned char* full_values[QSA_SPLITK_LANES_MAX];
    const float* qgate[QSA_SPLITK_LANES_MAX];
    const int* selected[QSA_SPLITK_LANES_MAX];
    float* output[QSA_SPLITK_LANES_MAX];
    int pos[QSA_SPLITK_LANES_MAX];
    int rows[QSA_SPLITK_LANES_MAX];
};

struct QsaSplitKLanesRot {
    float* x_rot[QSA_SPLITK_LANES_MAX];
};

extern "C" __global__ __launch_bounds__(256) void qsa_decode_splitk_partial_fp8_lanes(
    float* __restrict__ workspace,
    QsaSplitKLanes lanes,
    int max_rows,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int budget_blocks,
    int compress,
    int capacity,
    int full_capacity,
    int splits) {
    extern __shared__ float splitk_fp8_lds[];
    __shared__ float maxes[SPLITK_FP8_GROUP][8];
    const int tid = (int)threadIdx.x;
    const int kv_head = (int)blockIdx.x;
    const int split = (int)blockIdx.y;
    const int slot_row = (int)blockIdx.z;
    const int l = slot_row / max_rows;
    const int row = slot_row - l * max_rows;
    if (l >= QSA_SPLITK_LANES_MAX || row >= lanes.rows[l] || kv_head >= n_kv_heads
        || split >= splits) {
        return;
    }
    if (head_dim != SPLITK_HD || n_heads != n_kv_heads * SPLITK_FP8_GROUP) return;
    if ((int)blockDim.x != SPLITK_HD) return;

    const int visible = lanes.pos[l] + row + 1;
    const int block_count = visible / compress;
    const int chosen = budget_blocks < block_count ? budget_blocks : block_count;
    int len = chosen * compress + visible - block_count * compress;
    if (len > capacity) len = capacity;
    const int per = (len + splits - 1) / splits;
    const int begin = split * per;
    const int end = min(len, begin + per);
    const int n = end > begin ? end - begin : 0;

    const int head0 = kv_head * SPLITK_FP8_GROUP;
    float* ws = workspace + (size_t)((slot_row * n_heads + head0) * splits + split) * SPLITK_WS_STRIDE;
    const size_t ws_head_step = (size_t)splits * SPLITK_WS_STRIDE;
    const int channel = tid;
    if (n == 0) {
        if (tid < SPLITK_FP8_GROUP) {
            float* rec = ws + (size_t)tid * ws_head_step;
            rec[0] = SPLITK_FLT_LOWEST;
            rec[1] = 0.0f;
        }
#pragma unroll
        for (int j = 0; j < SPLITK_FP8_GROUP; ++j) ws[(size_t)j * ws_head_step + 2 + channel] = 0.0f;
        return;
    }

    const unsigned char* full_keys = lanes.full_keys[l];
    const unsigned char* full_values = lanes.full_values[l];
    float* weights = splitk_fp8_lds;
    int* row_tokens = reinterpret_cast<int*>(splitk_fp8_lds + SPLITK_FP8_GROUP * n);
    const size_t row_bytes = (size_t)n_kv_heads * (head_dim + 2);
    const int* slice_selected = lanes.selected[l] + (size_t)row * capacity + begin;
    const float* q =
        lanes.qgate[l] + (size_t)row * 2 * n_heads * head_dim + (size_t)head0 * 2 * head_dim;
    const float inv_scale_div = sqrtf((float)head_dim);

    // Scoring: thread = token (exact match to qsa_decode_splitk_partial_fp8).
    float lane_max[SPLITK_FP8_GROUP];
#pragma unroll
    for (int j = 0; j < SPLITK_FP8_GROUP; ++j) lane_max[j] = SPLITK_FLT_LOWEST;
    for (int i = tid; i < n; i += (int)blockDim.x) {
        const int token = slice_selected[i];
        const bool ok = token >= 0 && token < full_capacity && token < visible;
        row_tokens[i] = ok ? token : -1;
        float score[SPLITK_FP8_GROUP];
#pragma unroll
        for (int j = 0; j < SPLITK_FP8_GROUP; ++j) score[j] = 0.0f;
        if (ok) {
            const unsigned char* key_row = full_keys + (size_t)token * row_bytes;
            const unsigned int* codes = reinterpret_cast<const unsigned int*>(key_row + kv_head * head_dim);
            const float scale = splitk_half_bits(
                *reinterpret_cast<const unsigned short*>(key_row + n_kv_heads * head_dim + 2 * kv_head));
            float dot[SPLITK_FP8_GROUP];
#pragma unroll
            for (int j = 0; j < SPLITK_FP8_GROUP; ++j) dot[j] = 0.0f;
#pragma unroll 4
            for (int d4 = 0; d4 < SPLITK_HD / 4; ++d4) {
                const unsigned int word = codes[d4];
                const splitk_f32x2 lo = __builtin_amdgcn_cvt_pk_f32_fp8(word, false);
                const splitk_f32x2 hi = __builtin_amdgcn_cvt_pk_f32_fp8(word, true);
#pragma unroll
                for (int j = 0; j < SPLITK_FP8_GROUP; ++j) {
                    const float* qh = q + (size_t)j * 2 * head_dim + 4 * d4;
                    dot[j] += qh[0] * lo.x;
                    dot[j] += qh[1] * lo.y;
                    dot[j] += qh[2] * hi.x;
                    dot[j] += qh[3] * hi.y;
                }
            }
#pragma unroll
            for (int j = 0; j < SPLITK_FP8_GROUP; ++j) {
                score[j] += dot[j] * scale;
                score[j] /= inv_scale_div;
                lane_max[j] = fmaxf(lane_max[j], score[j]);
            }
        }
        *reinterpret_cast<float4*>(weights + i * SPLITK_FP8_GROUP) =
            make_float4(score[0], score[1], score[2], score[3]);
        *reinterpret_cast<float4*>(weights + i * SPLITK_FP8_GROUP + 4) =
            make_float4(score[4], score[5], score[6], score[7]);
    }
#pragma unroll
    for (int j = 0; j < SPLITK_FP8_GROUP; ++j) {
        float m = lane_max[j];
        for (int offset = 16; offset > 0; offset >>= 1) m = fmaxf(m, __shfl_xor(m, offset, 32));
        if ((tid & 31) == 0) maxes[j][tid >> 5] = m;
    }
    __syncthreads();
    float slice_max[SPLITK_FP8_GROUP];
#pragma unroll
    for (int j = 0; j < SPLITK_FP8_GROUP; ++j) {
        float m = maxes[j][0];
#pragma unroll
        for (int w = 1; w < 8; ++w) m = fmaxf(m, maxes[j][w]);
        slice_max[j] = m;
    }
    for (int i = tid; i < n; i += (int)blockDim.x) {
        float4* w4 = reinterpret_cast<float4*>(weights + i * SPLITK_FP8_GROUP);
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

    // Value phase: thread = channel; each selected V byte loaded once for the eight chains.
    const unsigned char* values = full_values + (size_t)kv_head * head_dim + channel;
    const unsigned char* value_scales = full_values + (size_t)n_kv_heads * head_dim + 2 * kv_head;
    auto load = [&](int token) -> float {
        const float scale = splitk_half_bits(
            *reinterpret_cast<const unsigned short*>(value_scales + (size_t)token * row_bytes));
        return splitk_fp8_code(values[(size_t)token * row_bytes]) * scale;
    };
    float den[SPLITK_FP8_GROUP];
    float num[SPLITK_FP8_GROUP];
#pragma unroll
    for (int j = 0; j < SPLITK_FP8_GROUP; ++j) {
        den[j] = 0.0f;
        num[j] = 0.0f;
    }
    auto accumulate = [&](int i, float value) {
        const float4 a = *reinterpret_cast<const float4*>(weights + i * SPLITK_FP8_GROUP);
        const float4 b = *reinterpret_cast<const float4*>(weights + i * SPLITK_FP8_GROUP + 4);
        const float w[SPLITK_FP8_GROUP] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
        for (int j = 0; j < SPLITK_FP8_GROUP; ++j) {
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
    for (int j = 0; j < SPLITK_FP8_GROUP; ++j) {
        float* rec = ws + (size_t)j * ws_head_step;
        if (tid == 0) {
            rec[0] = slice_max[j];
            rec[1] = den[j];
        }
        rec[2 + channel] = num[j];
    }
}

extern "C" __global__ __launch_bounds__(256) void qsa_decode_splitk_combine_rot_f32_lanes(
    const float* __restrict__ workspace,
    const float* __restrict__ signs1,
    const float* __restrict__ signs2,
    QsaSplitKLanes lanes,
    QsaSplitKLanesRot rot,
    int max_rows,
    int n_heads,
    int head_dim,
    int splits) {
    __shared__ float slice_m[SPLITK_COMBINE_MAX_SPLITS];
    __shared__ float slice_l[SPLITK_COMBINE_MAX_SPLITS];
    __shared__ float slice_scale[SPLITK_COMBINE_MAX_SPLITS];
    const int head = (int)blockIdx.x;
    const int slot_row = (int)blockIdx.z;
    const int l = slot_row / max_rows;
    const int row = slot_row - l * max_rows;
    const int tid = (int)threadIdx.x;
    if (l >= QSA_SPLITK_LANES_MAX || row >= lanes.rows[l] || head >= n_heads
        || head_dim != (int)blockDim.x) {
        return;
    }
    if (splits < 1 || splits > SPLITK_COMBINE_MAX_SPLITS) return;
    const float* ws = workspace + (size_t)((slot_row * n_heads + head) * splits) * SPLITK_WS_STRIDE;
    const int channel = tid;
    float acc[SPLITK_COMBINE_MAX_SPLITS];
#pragma unroll
    for (int s = 0; s < SPLITK_COMBINE_MAX_SPLITS; ++s) {
        acc[s] = s < splits ? ws[(size_t)s * SPLITK_WS_STRIDE + 2 + channel] : 0.0f;
    }
    if (tid < splits) {
        const float* rec = ws + (size_t)tid * SPLITK_WS_STRIDE;
        slice_m[tid] = rec[0];
        slice_l[tid] = rec[1];
    }
    __syncthreads();
    float global_max = SPLITK_FLT_LOWEST;
    bool any = false;
    for (int s = 0; s < splits; ++s) {
        if (slice_l[s] > 0.0f) {
            global_max = any ? fmaxf(global_max, slice_m[s]) : slice_m[s];
            any = true;
        }
    }
    if (tid < splits && slice_l[tid] > 0.0f) slice_scale[tid] = expf(slice_m[tid] - global_max);
    __syncthreads();
    float denominator = 0.0f;
    float numerator = 0.0f;
    if (any) {
        for (int s = 0; s < splits; ++s) {
            if (slice_l[s] > 0.0f) denominator += slice_l[s] * slice_scale[s];
        }
#pragma unroll
        for (int s = 0; s < SPLITK_COMBINE_MAX_SPLITS; ++s) {
            if (s < splits && slice_l[s] > 0.0f) numerator += acc[s] * slice_scale[s];
        }
    }
    const float gate =
        lanes.qgate[l][(size_t)row * 2 * n_heads * head_dim + (size_t)head * head_dim * 2
                       + head_dim + channel];
    float* out_head =
        lanes.output[l] + (size_t)row * n_heads * head_dim + (size_t)head * head_dim;
    out_head[channel] =
        denominator > 0.0f ? numerator / denominator / (1.0f + expf(-gate)) : 0.0f;
    float* x_rot = rot.x_rot[l];
    if (x_rot == nullptr) return;
    // One head is one 256-value MQ group (head_dim == 256): wave 0 rotates this head's
    // output row identically to mq_rotate_x into the out-projection's rotation scratch row.
    __syncthreads();
    if (tid >= 32) return;
    const int d0 = tid * 8;
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = out_head[d0 + i] * signs1[d0 + i];
    mq_fwht256_lane(v, tid);
    float* dst = x_rot + (size_t)row * n_heads * head_dim + (size_t)head * head_dim;
    const float s = 0.0625f;
#pragma unroll
    for (int i = 0; i < 8; ++i) dst[d0 + i] = v[i] * s * signs2[d0 + i];
}
#undef QSA_SPLITK_LANES_MAX
#endif
