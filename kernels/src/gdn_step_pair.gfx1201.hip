// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.
//
// Qwen4-35B-A3B (16 key / 32 value heads x 128, Q8 state) single-token GDN decode step
// with the gated RMSNorm and the output projection's 256-wide rotation fused, one block
// per head PAIR.  Bytewise `gated_delta_step_gate_norm128_q8` (tensor_ops.hip,
// gated_delta_step_norm128_body + gated_delta_gate_channel + the pair rotation): every
// float expression, its operand order, every fused multiply-add and every serial
// accumulation chain is the one of that kernel; only the schedule differs.
//
//   * Block = 288 threads: two heads x 128 row threads (thread = value channel of its
//     head, as in the original) plus one extra wave that owns the serial reductions
//     and the epilogue.  A block owns both heads of a rotation group, so the head-pair
//     rotation reads the gated outputs from LDS (the original hands them over through
//     global memory and an arrival counter, a fence + atomic round trip per pair).
//   * The head's recurrent output exists after the output pass; the extra wave then
//     computes the gated RMSNorm and the rotation while the row threads requantize
//     the state (the original runs them one after the other).
//   * The q/k square sums (kd order, plain adds), and the gate norm's sum of squares
//     (fused multiply-adds, channel order) are serial chains; the extra wave runs them
//     from LDS in 32-element batches (the original's loop reads one LDS value per
//     iteration behind a wait and branches on the BF16 conversion's NaN check).
//   * A row thread loads its whole state row and its scalars before the first barrier,
//     computes `(scale * code) * decay` once and keeps it in registers for the three
//     passes (the original recomputes it per pass), and stores the post-update value
//     back for the requantization.
//   * LDS-only barriers: the blocks' global reads need no fence.
//   * No scratch: the dequantized row is 128 live registers, and without the scheduling
//     barriers after each 16-element word the compiler hoists the LDS reads of all
//     words ahead of the arithmetic and spills (a PM4 dispatch cannot carry a private
//     segment).  The code object must keep private_segment_fixed_size 0.
//
// Grid [value_heads / 2], block 288 (value_heads even, key_dim = value_dim = 128; the
// kernel returns early otherwise, and for `rotated == nullptr` it skips the rotation).
// Kernel arguments are exactly those of gated_delta_step_gate_norm128_q8; the arrival
// counters `pair_counters` are unused.  `mq_fwht256.h` is prepended (mq_fwht256_lane).

#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>

using __hip_bfloat16 = hip_bfloat16;

// GDN-PAIR-HELPERS-BEGIN (copies of the tensor_ops.hip helpers of the same names)
static __device__ __forceinline__ float bf16_to_f32(__hip_bfloat16 value) {
    return static_cast<float>(value);
}

static __device__ __forceinline__ __hip_bfloat16 bf16_round(float value) {
    return static_cast<__hip_bfloat16>(value);
}

static __device__ __forceinline__ signed char* gdn_q8_row(void* slot, int head, int row) {
    return reinterpret_cast<signed char*>(slot) + ((size_t)head * 128 + row) * 128;
}

static __device__ __forceinline__ float* gdn_q8_scales(void* slot, int value_heads) {
    return reinterpret_cast<float*>(
        reinterpret_cast<signed char*>(slot) + (size_t)value_heads * 128 * 128);
}

static __device__ __forceinline__ signed char gdn_q8_round(
    float value, float inv, int head, int row, int column, unsigned int frame) {
    unsigned int rng = (unsigned int)head * 1664525u + (unsigned int)row * 1013904223u
        + (unsigned int)column * 214013u + frame * 2531011u;
    rng = rng * 1664525u + 1013904223u;
    const float noise = (float)(rng >> 8) * (1.0f / 16777216.0f);
    return (signed char)fminf(fmaxf(floorf(value * inv + noise), -128.0f), 127.0f);
}

static __device__ __forceinline__ float gdn_q8_inv(float peak) {
    return peak > 0.0f ? 127.0f / peak : 0.0f;
}

static __device__ __forceinline__ float gdn_q8_scale(float peak) {
    return peak > 0.0f ? peak / 127.0f : 1.0f;
}

// Code `b` (0..15, a constant after unrolling) of a 16-byte code word.
static __device__ __forceinline__ float gdn_q8_code(int4 word, int b) {
    const int lane = b < 4 ? word.x : b < 8 ? word.y : b < 12 ? word.z : word.w;
    return (float)(signed char)(lane >> ((b & 3) * 8));
}
// GDN-PAIR-HELPERS-END

typedef float gdn_f4 __attribute__((ext_vector_type(4)));

// Barrier that orders LDS only (no global-memory fence, so outstanding loads stay in flight).
#define GDN_PAIR_LDS_BARRIER()                                          \
    do {                                                                \
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local"); \
        __builtin_amdgcn_s_barrier();                                   \
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local"); \
    } while (0)

// Four consecutive LDS floats.
static __device__ __forceinline__ gdn_f4 gdn_pair_lds4(const float* p) {
    return *reinterpret_cast<const gdn_f4*>(p);
}

extern "C" __global__ __launch_bounds__(288) void gated_delta_step_gate_norm128_q8_pair(
    const float* q, const float* k, const float* v, const float* gate, const float* beta,
    signed char* state, const float* z, const __hip_bfloat16* norm, float* output,
    int key_heads, int value_heads, int key_dim, int value_dim, float query_scale,
    float* rotated, const float* signs1, const float* signs2, unsigned int* pair_counters,
    unsigned int frame) {
    (void)pair_counters;
    const int pair = (int)blockIdx.x;
    // Block-uniform: nothing below has been synchronized yet.
    if (key_dim != 128 || value_dim != 128 || key_heads <= 0 || 2 * pair + 1 >= value_heads)
        return;
    const int tid = (int)threadIdx.x;
    __shared__ __align__(16) float sq[4][128];       // [half * 2 + (0 q, 1 k)] BF16-rounded squares
    __shared__ __align__(16) float q_s[2][128];      // normalized q (BF16 value) * query_scale
    __shared__ __align__(16) float k_f[2][128];      // normalized k (BF16 value)
    __shared__ __align__(16) float head_values[2][128];  // recurrent output through its BF16 boundary
    __shared__ __align__(16) float gated[256];       // the pair's gated outputs
    __shared__ float inv_sh[4];                      // [half * 2 + (0 q, 1 k)] BF16-valued 1/rms
    const int repeat = value_heads / key_heads;

    if (tid >= 256) {
        // ---- reduction / epilogue wave --------------------------------------------------
        const int lane = tid - 256;
        const int base = pair * 256;
        // Global reads of the epilogue, issued before the first barrier.
        float zr[2][4];
        float nr[4];
        float s1[8], s2[8];
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int i = 0; i < 4; ++i) zr[h][i] = z[base + h * 128 + lane + 32 * i];
#pragma unroll
        for (int i = 0; i < 4; ++i) nr[i] = bf16_to_f32(norm[lane + 32 * i]);
        if (rotated) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                s1[e] = signs1[lane * 8 + e];
                s2[e] = signs2[lane * 8 + e];
            }
        }
        GDN_PAIR_LDS_BARRIER();  // B1: squares written
        {
            // Lanes 0..3: the serial kd-order sums of q^2 / k^2 of both heads.
            const float* sp = sq[lane & 3];
            float s = 0.0f;
#pragma unroll 1
            for (int b0 = 0; b0 < 128; b0 += 32) {
                gdn_f4 t[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) t[j] = *reinterpret_cast<const gdn_f4*>(sp + b0 + 4 * j);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    s += t[j][0];
                    s += t[j][1];
                    s += t[j][2];
                    s += t[j][3];
                }
            }
            if (lane < 4) {
                const __hip_bfloat16 eps = bf16_round(1.0e-6f);
                const __hip_bfloat16 sum_bf = bf16_round(s);
                inv_sh[lane] =
                    bf16_to_f32(bf16_round(rsqrtf(bf16_to_f32(sum_bf) + bf16_to_f32(eps))));
            }
        }
        GDN_PAIR_LDS_BARRIER();  // B2: inverse norms
        GDN_PAIR_LDS_BARRIER();  // B3: q / k normalized
        GDN_PAIR_LDS_BARRIER();  // B4: recurrent outputs written
        float sum;
        {
            // Lanes 0 / 1: the gated RMSNorm's serial channel-order sum of squares of head 0 / 1.
            const float* hp = head_values[lane & 1];
            float s = 0.0f;
#pragma unroll 1
            for (int b0 = 0; b0 < 128; b0 += 32) {
                gdn_f4 t[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) t[j] = gdn_pair_lds4(hp + b0 + 4 * j);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    s = fmaf(t[j][0], t[j][0], s);
                    s = fmaf(t[j][1], t[j][1], s);
                    s = fmaf(t[j][2], t[j][2], s);
                    s = fmaf(t[j][3], t[j][3], s);
                }
            }
            sum = s;
        }
        const float ginv_lane = rsqrtf(sum / (float)128 + 1.0e-6f);  // lane parity = head
        float res[2][4];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float ginv = __shfl(ginv_lane, h, 32);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int ch = lane + 32 * i;
                const float normalized =
                    bf16_to_f32(bf16_round(head_values[h][ch] * ginv * nr[i]));
                const float gate_value = bf16_to_f32(bf16_round(zr[h][i]));
                res[h][i] = bf16_to_f32(bf16_round(normalized / (1.0f + expf(-gate_value))));
                output[base + h * 128 + ch] = res[h][i];
            }
        }
        if (!rotated) return;
        // mq_rotate_x of the pair's 256 gated outputs, from LDS.
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int i = 0; i < 4; ++i) gated[h * 128 + lane + 32 * i] = res[h][i];
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
        float values[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) values[e] = gated[lane * 8 + e] * s1[e];
        mq_fwht256_lane(values, lane);
#pragma unroll
        for (int e = 0; e < 8; ++e) rotated[base + lane * 8 + e] = values[e] * 0.0625f * s2[e];
        return;
    }

    // ---- row threads: thread (half, row) owns value channel `row` of head 2 * pair + half ----
    const int half = tid >> 7;
    const int row_i = tid & 127;
    const int value_head = 2 * pair + half;
    const int key_base = (value_head / repeat) * 128;
    // Every global read of the row, issued before the first barrier.
    const float q_raw = q[key_base + row_i];
    const float k_raw = k[key_base + row_i];
    int4* row = reinterpret_cast<int4*>(gdn_q8_row(state, value_head, row_i));
    float* scale_slot = gdn_q8_scales(state, value_heads) + value_head * 128 + row_i;
    int4 w[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) w[i] = row[i];
    const float scale = *scale_slot;
    const float decay = expf(gate[value_head]);
    const float beta_value = beta[value_head];
    const __hip_bfloat16 v_value = bf16_round(v[value_head * 128 + row_i]);

    const __hip_bfloat16 q_bf = bf16_round(q_raw);
    const __hip_bfloat16 k_bf = bf16_round(k_raw);
    const float q_float = bf16_to_f32(q_bf);
    const float k_float = bf16_to_f32(k_bf);
    sq[half * 2 + 0][row_i] = bf16_to_f32(bf16_round(q_float * q_float));
    sq[half * 2 + 1][row_i] = bf16_to_f32(bf16_round(k_float * k_float));
    GDN_PAIR_LDS_BARRIER();  // B1
    GDN_PAIR_LDS_BARRIER();  // B2
    {
        const __hip_bfloat16 q_inv = bf16_round(inv_sh[half * 2 + 0]);
        const __hip_bfloat16 k_inv = bf16_round(inv_sh[half * 2 + 1]);
        const __hip_bfloat16 qn = bf16_round(bf16_to_f32(q_bf) * bf16_to_f32(q_inv));
        const __hip_bfloat16 kn = bf16_round(bf16_to_f32(k_bf) * bf16_to_f32(k_inv));
        q_s[half][row_i] = bf16_to_f32(qn) * query_scale;
        k_f[half][row_i] = bf16_to_f32(kn);
    }
    GDN_PAIR_LDS_BARRIER();  // B3
    const float* kfp = k_f[half];
    const float* qsp = q_s[half];

    // Pass 1: the decayed dequantized row and kv_mem (serial kd-order fused chain).
    float kv_mem = 0.0f;
    float av[128];
#pragma unroll
    for (int word = 0; word < 8; ++word) {
        const int4 codes = w[word];
#pragma unroll
        for (int bq = 0; bq < 4; ++bq) {
            const gdn_f4 kk = gdn_pair_lds4(kfp + word * 16 + bq * 4);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int b = bq * 4 + e;
                const float decayed = (scale * gdn_q8_code(codes, b)) * decay;
                av[word * 16 + b] = decayed;
                kv_mem = fmaf(decayed, kk[e], kv_mem);
            }
        }
        __builtin_amdgcn_sched_barrier(0);
    }
    const float delta = (bf16_to_f32(v_value) - kv_mem) * beta_value;

    // Pass 2: the updated row (kept in `av`), its absmax and the output (serial fused chain).
    float out = 0.0f;
    float peak = 0.0f;
#pragma unroll
    for (int word = 0; word < 8; ++word) {
#pragma unroll
        for (int bq = 0; bq < 4; ++bq) {
            const gdn_f4 kk = gdn_pair_lds4(kfp + word * 16 + bq * 4);
            const gdn_f4 qq = gdn_pair_lds4(qsp + word * 16 + bq * 4);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int idx = word * 16 + bq * 4 + e;
                const float decayed = fmaf(kk[e], delta, av[idx]);
                av[idx] = decayed;
                peak = fmaxf(peak, fabsf(decayed));
                out = fmaf(decayed, qq[e], out);
            }
        }
        __builtin_amdgcn_sched_barrier(0);
    }
    const float inv = gdn_q8_inv(peak);
    head_values[half][row_i] = bf16_to_f32(bf16_round(out));
    GDN_PAIR_LDS_BARRIER();  // B4: the epilogue wave proceeds with the gated norm

    // Pass 3: requantize the row (stochastic rounding keyed by head, row, channel, frame).
#pragma unroll
    for (int word = 0; word < 8; ++word) {
        int packed[4] = {0, 0, 0, 0};
#pragma unroll
        for (int b = 0; b < 16; ++b) {
            const int kd = word * 16 + b;
            const int code = gdn_q8_round(av[kd], inv, value_head, row_i, kd, frame);
            packed[b >> 2] |= (code & 0xff) << ((b & 3) * 8);
        }
        row[word] = make_int4(packed[0], packed[1], packed[2], packed[3]);
        __builtin_amdgcn_sched_barrier(0);
    }
    *scale_slot = gdn_q8_scale(peak);
}
