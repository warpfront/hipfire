// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.
//
// Single-row & batched MoE GEMV kernels for sub-4-bit Viterbi trellis quantization
// (`TQ3G256` qt=58 gate/up + `TQ3G128` qt=59 down, 3.25 bpw, 52 B per 128 weights) on gfx1201.
//
// Optimized for gfx1201 AR decode:
//   - Direct scalar header + L1-cached dword loads (zero `ds_bpermute` on weights)
//   - 4-group batch prefetching (hides GDDR6 latency across 4 groups per burst)
//   - Zero-LDS, zero-bank-conflict `v_sad_u8` Irwin-Hall decode (exact [-30..+30])
//   - Coalesced `float4` loads + 1-cycle pair-swap for `x` in gate/up
//
// Exports (exact ABI twins of the shipped MQ4G256V2 / MQ4G128V2 MoE GEMVs):
//   - gemv_tq3g256_moe_gate_up_k8_indexed_gfx1201
//   - gemv_tq3g256_moe_gate_up_k8_indexed_bf16rt_gfx1201
//   - gemv_tq3g256_moe_gate_up_k8_indexed_batched_gfx1201
//   - gemv_tq3g128_moe_ninepath_d4_gfx1201
//   - gemv_tq3g128_moe_ninepath_d4_bf16rt_gfx1201
//   - gemv_tq3g128_moe_down_top10_indexed_batched_expanded_gfx1201

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

static __device__ __forceinline__ float tq3_bf16_rt(float v) {
    if (!isfinite(v)) return v;
    const unsigned int u = __float_as_uint(v);
    return __uint_as_float((u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u);
}

static __device__ __forceinline__ const unsigned char* tq3_uniform_ptr(const unsigned char* p) {
    const unsigned long long v = (unsigned long long)p;
    const unsigned int lo = __builtin_amdgcn_readfirstlane((unsigned int)v);
    const unsigned int hi = __builtin_amdgcn_readfirstlane((unsigned int)(v >> 32));
    return (const unsigned char*)(((unsigned long long)hi << 32) | lo);
}

// Register-only, zero-LDS Irwin-Hall decode using gfx12 `v_sad_u8`:
// sums the 4 nibbles of `(trans * 0x9E3779B1u) >> 16` minus 30 -> exact [-30..+30].
static __device__ __forceinline__ float tq3_decode_f32_sad(unsigned int trans) {
    const unsigned int m = trans * 0x9E3779B1u;
    const unsigned int p = ((m >> 16) & 0x0F0Fu) + ((m >> 20) & 0x0F0Fu);
    const int q = (int)__builtin_amdgcn_sad_u8(p, 0u, (unsigned int)-30);
    return (float)q;
}

static __device__ __forceinline__ float tq3_dot4_decoded(
    unsigned int hdr,
    unsigned int w_lo,
    unsigned int w_hi,
    int lane,
    int sh,
    float x0, float x1, float x2, float x3
) {
    const float sc = __half2float(__ushort_as_half((unsigned short)(hdr & 0xFFFFu)));
    const unsigned int bits21 = (sh == 0) ? w_lo : ((w_lo >> sh) | (w_hi << (32 - sh)));
    const unsigned int st_mid =
        (((bits21 >> 0) & 1u) << 6) | (((bits21 >> 3) & 7u) << 3) | ((bits21 >> 6) & 7u);
    const unsigned int st0 = (lane == 0) ? ((hdr >> 16) & 0x7Fu) : st_mid;
    const unsigned int bits12 = (lane == 0) ? w_lo : (bits21 >> 9);

    const unsigned int t0 = ((st0 << 3) | (bits12 & 7u)) & 0x3FFu;
    const unsigned int t1 = ((t0 << 3) | ((bits12 >> 3) & 7u)) & 0x3FFu;
    const unsigned int t2 = ((t1 << 3) | ((bits12 >> 6) & 7u)) & 0x3FFu;
    const unsigned int t3 = ((t2 << 3) | ((bits12 >> 9) & 7u)) & 0x3FFu;

    float s = __fmul_rn(tq3_decode_f32_sad(t0), x0);
    s = __fmaf_rn(tq3_decode_f32_sad(t1), x1, s);
    s = __fmaf_rn(tq3_decode_f32_sad(t2), x2, s);
    s = __fmaf_rn(tq3_decode_f32_sad(t3), x3, s);
    return __fmul_rn(sc, s);
}

static __device__ __forceinline__ float tq3_wave_sum(float v) {
    v += __shfl_down(v, 16, 32);
    v += __shfl_down(v, 8, 32);
    v += __shfl_down(v, 4, 32);
    v += __shfl_down(v, 2, 32);
    v += __shfl_down(v, 1, 32);
    return v;
}

// ── 1. Single-row indexed gate/up (`rows = 1`, `k_top = 8`, 1 wave/CTA, 0 LDS, 4-group prefetch) ─────────────

template <bool BF16RT>
static __device__ __forceinline__ void tq3_gate_up_k8_indexed_impl(
    const unsigned long long* __restrict__ expert_ptrs,
    const int* __restrict__ topk_indices,
    const float* __restrict__ x,
    float* __restrict__ y_gate,
    float* __restrict__ y_up,
    int M, int K, int n_experts
) {
    const int mi = M >> 1;
    const int row = blockIdx.x;
    const int krank = blockIdx.y;
    const int lane = threadIdx.x;
    if (row >= mi) return;

    const int expert_id = __builtin_amdgcn_readfirstlane(topk_indices[krank]);
    if ((unsigned)expert_id >= (unsigned)n_experts) {
        if (lane == 0) {
            y_gate[krank * mi + row] = 0.0f;
            y_up[krank * mi + row] = 0.0f;
        }
        return;
    }

    const unsigned char* __restrict__ A =
        tq3_uniform_ptr(reinterpret_cast<const unsigned char*>(expert_ptrs[expert_id]));
    const int n_groups = K >> 7;
    const size_t row_bytes = (size_t)n_groups * 52u;
    const unsigned char* __restrict__ gp_gate = A + (size_t)row * row_bytes;
    const unsigned char* __restrict__ gp_up = A + (size_t)(row + mi) * row_bytes;

    const int bit_start = (lane == 0) ? 0 : (12 * lane - 9);
    const int widx0 = bit_start >> 5;
    const int widx1 = (widx0 < 11) ? (widx0 + 1) : 11;
    const int sh = bit_start & 31;
    const int d0 = lane * 4;

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    int g = 0;
    for (; g + 3 < n_groups; g += 4) {
        unsigned int hg[4], gl[4], gh[4], hu[4], ul[4], uh[4];
        float4 xv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned char* pg = gp_gate + (size_t)(g + j) * 52u;
            const unsigned char* pu = gp_up + (size_t)(g + j) * 52u;
            hg[j] = *(const unsigned int*)pg;
            gl[j] = reinterpret_cast<const unsigned int*>(pg + 4)[widx0];
            gh[j] = reinterpret_cast<const unsigned int*>(pg + 4)[widx1];
            hu[j] = *(const unsigned int*)pu;
            ul[j] = reinterpret_cast<const unsigned int*>(pu + 4)[widx0];
            uh[j] = reinterpret_cast<const unsigned int*>(pu + 4)[widx1];
            xv[j] = *reinterpret_cast<const float4*>(x + (g + j) * 128 + d0);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float p0 = __shfl_xor(xv[j].x, 1, 32);
            const float p1 = __shfl_xor(xv[j].y, 1, 32);
            const float p2 = __shfl_xor(xv[j].z, 1, 32);
            const float p3 = __shfl_xor(xv[j].w, 1, 32);
            const float x0 = ((lane & 1) == 0) ? xv[j].x : p1;
            const float x1 = ((lane & 1) == 0) ? xv[j].z : p3;
            const float x2 = ((lane & 1) == 0) ? p0 : xv[j].y;
            const float x3 = ((lane & 1) == 0) ? p2 : xv[j].w;
            acc_g += tq3_dot4_decoded(hg[j], gl[j], gh[j], lane, sh, x0, x1, x2, x3);
            acc_u += tq3_dot4_decoded(hu[j], ul[j], uh[j], lane, sh, x0, x1, x2, x3);
        }
    }
    for (; g < n_groups; ++g) {
        const unsigned char* pg = gp_gate + (size_t)g * 52u;
        const unsigned char* pu = gp_up + (size_t)g * 52u;
        const float4 xv = *reinterpret_cast<const float4*>(x + g * 128 + d0);
        const float p0 = __shfl_xor(xv.x, 1, 32);
        const float p1 = __shfl_xor(xv.y, 1, 32);
        const float p2 = __shfl_xor(xv.z, 1, 32);
        const float p3 = __shfl_xor(xv.w, 1, 32);
        const float x0 = ((lane & 1) == 0) ? xv.x : p1;
        const float x1 = ((lane & 1) == 0) ? xv.z : p3;
        const float x2 = ((lane & 1) == 0) ? p0 : xv.y;
        const float x3 = ((lane & 1) == 0) ? p2 : xv.w;
        acc_g += tq3_dot4_decoded(
            *(const unsigned int*)pg,
            reinterpret_cast<const unsigned int*>(pg + 4)[widx0],
            reinterpret_cast<const unsigned int*>(pg + 4)[widx1],
            lane, sh, x0, x1, x2, x3
        );
        acc_u += tq3_dot4_decoded(
            *(const unsigned int*)pu,
            reinterpret_cast<const unsigned int*>(pu + 4)[widx0],
            reinterpret_cast<const unsigned int*>(pu + 4)[widx1],
            lane, sh, x0, x1, x2, x3
        );
    }

    acc_g = tq3_wave_sum(acc_g);
    acc_u = tq3_wave_sum(acc_u);
    if (lane == 0) {
        y_gate[krank * mi + row] = BF16RT ? tq3_bf16_rt(acc_g) : acc_g;
        y_up[krank * mi + row] = BF16RT ? tq3_bf16_rt(acc_u) : acc_u;
    }
}

__launch_bounds__(32, 8)
extern "C" __global__ void gemv_tq3g256_moe_gate_up_k8_indexed_gfx1201(
    const unsigned long long* __restrict__ expert_ptrs,
    const int* __restrict__ topk_indices,
    const float* __restrict__ x,
    float* __restrict__ y_gate,
    float* __restrict__ y_up,
    int M, int K, int n_experts
) {
    tq3_gate_up_k8_indexed_impl<false>(expert_ptrs, topk_indices, x, y_gate, y_up, M, K, n_experts);
}

__launch_bounds__(32, 8)
extern "C" __global__ void gemv_tq3g256_moe_gate_up_k8_indexed_bf16rt_gfx1201(
    const unsigned long long* __restrict__ expert_ptrs,
    const int* __restrict__ topk_indices,
    const float* __restrict__ x,
    float* __restrict__ y_gate,
    float* __restrict__ y_up,
    int M, int K, int n_experts
) {
    tq3_gate_up_k8_indexed_impl<true>(expert_ptrs, topk_indices, x, y_gate, y_up, M, K, n_experts);
}

// ── 2. Batched indexed gate/up fallback (`grid = (M, k_top, batch_size)`, `block = 32`) ─────────────────────

__launch_bounds__(32, 8)
extern "C" __global__ void gemv_tq3g256_moe_gate_up_k8_indexed_batched_gfx1201(
    const unsigned long long* __restrict__ expert_ptrs,
    const int* __restrict__ topk_indices,
    const float* __restrict__ x,
    float* __restrict__ y_gate,
    float* __restrict__ y_up,
    int M, int K, int k_top, int n_experts
) {
    const int row = blockIdx.x;
    const int krank = blockIdx.y;
    const int batch = blockIdx.z;
    const int lane = threadIdx.x;
    const int mi = M >> 1;
    if (row >= M) return;

    const int slot = batch * k_top + krank;
    const int expert_id = __builtin_amdgcn_readfirstlane(topk_indices[slot]);
    float* __restrict__ out = (row < mi) ? (y_gate + (size_t)slot * mi + row)
                                         : (y_up + (size_t)slot * mi + (row - mi));
    if ((unsigned)expert_id >= (unsigned)n_experts) {
        if (lane == 0) *out = 0.0f;
        return;
    }

    const unsigned char* __restrict__ A =
        tq3_uniform_ptr(reinterpret_cast<const unsigned char*>(expert_ptrs[expert_id]));
    const int n_groups = K >> 7;
    const unsigned char* __restrict__ row_ptr = A + (size_t)row * (size_t)n_groups * 52u;
    const float* __restrict__ x_row = x + (size_t)batch * K;

    const int bit_start = (lane == 0) ? 0 : (12 * lane - 9);
    const int widx0 = bit_start >> 5;
    const int widx1 = (widx0 < 11) ? (widx0 + 1) : 11;
    const int sh = bit_start & 31;
    const int d0 = lane * 4;

    float acc = 0.0f;
    for (int g = 0; g < n_groups; ++g) {
        const unsigned char* pg = row_ptr + (size_t)g * 52u;
        const float4 xv = *reinterpret_cast<const float4*>(x_row + g * 128 + d0);
        const float p0 = __shfl_xor(xv.x, 1, 32);
        const float p1 = __shfl_xor(xv.y, 1, 32);
        const float p2 = __shfl_xor(xv.z, 1, 32);
        const float p3 = __shfl_xor(xv.w, 1, 32);
        const float x0 = ((lane & 1) == 0) ? xv.x : p1;
        const float x1 = ((lane & 1) == 0) ? xv.z : p3;
        const float x2 = ((lane & 1) == 0) ? p0 : xv.y;
        const float x3 = ((lane & 1) == 0) ? p2 : xv.w;
        acc += tq3_dot4_decoded(
            *(const unsigned int*)pg,
            reinterpret_cast<const unsigned int*>(pg + 4)[widx0],
            reinterpret_cast<const unsigned int*>(pg + 4)[widx1],
            lane, sh, x0, x1, x2, x3
        );
    }
    acc = tq3_wave_sum(acc);
    if (lane == 0) *out = acc;
}

// ── 3. Nine-path fused activation + FWHT128 + down + weighted combine (`rows = 1`, `down_k = 512`, `k_top = 8`)

template <bool BF16RT>
static __device__ __forceinline__ void tq3_ninepath_d4_impl(
    const unsigned long long* __restrict__ expert_ptrs,
    const int* __restrict__ topk_indices,
    const float* __restrict__ topk_weights,
    const float* __restrict__ gate,
    const float* __restrict__ up,
    const float* __restrict__ signs1,
    const float* __restrict__ signs2,
    float* __restrict__ out,
    int down_m, int down_k, int n_experts
) {
    constexpr int RPB = 16;
    constexpr int ROW_BYTES = 4 * 52;
    __shared__ float lane_part[8 * RPB * 33];
    __shared__ float part[8][RPB];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int d0 = lane * 4;

    // 1. SwiGLU + FWHT128 in registers, then 1-shuffle even/odd lane permute into TQ3 element order.
    float xs[4][4];
    {
        const float4 s1v = *reinterpret_cast<const float4*>(signs1 + d0);
        const float4 s2v = *reinterpret_cast<const float4*>(signs2 + d0);
        const float sg1[4] = {s1v.x, s1v.y, s1v.z, s1v.w};
        const float sg2[4] = {s2v.x, s2v.y, s2v.z, s2v.w};
#pragma unroll
        for (int g = 0; g < 4; g++) {
            const int base = warp * 512 + g * 128 + d0;
            const float4 gv = *reinterpret_cast<const float4*>(gate + base);
            const float4 uv = *reinterpret_cast<const float4*>(up + base);
            const float gg[4] = {gv.x, gv.y, gv.z, gv.w};
            const float uu[4] = {uv.x, uv.y, uv.z, uv.w};
            float a[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const float v = gg[i];
                a[i] = __fmul_rn(v / (1.0f + expf(-v)), uu[i]);
            }
            const float p1 = __fmul_rn(a[1], sg1[1]);
            float v0 = __fmaf_rn(a[0], sg1[0], p1);
            float v1 = __fmaf_rn(a[0], sg1[0], -p1);
            const float p3 = __fmul_rn(a[3], sg1[3]);
            float v2 = __fmaf_rn(a[2], sg1[2], p3);
            float v3 = __fmaf_rn(a[2], sg1[2], -p3);
            float t;
            t = v0; v0 = v0 + v2; v2 = t - v2;
            t = v1; v1 = v1 + v3; v3 = t - v3;
#define TQ3_HBFLY(v, pat, str) do { \
        float _p = __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (pat))); \
        if (lane & (str)) (v) = _p - (v); else (v) = (v) + _p; \
    } while (0)
#define TQ3_HBFLY4(pat, str) \
    TQ3_HBFLY(v0, pat, str); TQ3_HBFLY(v1, pat, str); TQ3_HBFLY(v2, pat, str); TQ3_HBFLY(v3, pat, str)
            TQ3_HBFLY4(0x041F, 1);
            TQ3_HBFLY4(0x081F, 2);
            TQ3_HBFLY4(0x101F, 4);
            TQ3_HBFLY4(0x201F, 8);
            TQ3_HBFLY4(0x401F, 16);
#undef TQ3_HBFLY4
#undef TQ3_HBFLY
            const float scale = 0.0883883476f;
            float r0 = __fmul_rn(__fmul_rn(v0, scale), sg2[0]);
            float r1 = __fmul_rn(__fmul_rn(v1, scale), sg2[1]);
            float r2 = __fmul_rn(__fmul_rn(v2, scale), sg2[2]);
            float r3 = __fmul_rn(__fmul_rn(v3, scale), sg2[3]);
            if (BF16RT) {
                r0 = tq3_bf16_rt(r0);
                r1 = tq3_bf16_rt(r1);
                r2 = tq3_bf16_rt(r2);
                r3 = tq3_bf16_rt(r3);
            }
            const float p0 = __shfl_xor(r0, 1, 32);
            const float p1x = __shfl_xor(r1, 1, 32);
            const float p2 = __shfl_xor(r2, 1, 32);
            const float p3x = __shfl_xor(r3, 1, 32);
            if ((lane & 1) == 0) {
                xs[g][0] = r0;
                xs[g][1] = r2;
                xs[g][2] = p0;
                xs[g][3] = p2;
            } else {
                xs[g][0] = p1x;
                xs[g][1] = p3x;
                xs[g][2] = r1;
                xs[g][3] = r3;
            }
        }
    }

    // 2. Down: RPB rows of this warp's expert (4 groups prefetched up front per row, zero LDS LUT).
    const int expert_id = __builtin_amdgcn_readfirstlane(topk_indices[warp]);
    const bool expert_valid = (unsigned)expert_id < (unsigned)n_experts;
    const unsigned char* __restrict__ A = expert_valid
        ? tq3_uniform_ptr(reinterpret_cast<const unsigned char*>(expert_ptrs[expert_id]))
        : nullptr;
    const int r0 = blockIdx.x * RPB;
    float* __restrict__ lp = lane_part + (warp * RPB) * 33;

    const int bit_start = (lane == 0) ? 0 : (12 * lane - 9);
    const int widx0 = bit_start >> 5;
    const int widx1 = (widx0 < 11) ? (widx0 + 1) : 11;
    const int sh = bit_start & 31;

#pragma unroll 4
    for (int r = 0; r < RPB; r++) {
        float acc = 0.0f;
        if (expert_valid) {
            const unsigned char* row_ptr = A + (size_t)(r0 + r) * ROW_BYTES;
            unsigned int hdr[4], wl[4], wh[4];
#pragma unroll
            for (int g = 0; g < 4; g++) {
                const unsigned char* pg = row_ptr + g * 52;
                hdr[g] = *(const unsigned int*)pg;
                wl[g] = reinterpret_cast<const unsigned int*>(pg + 4)[widx0];
                wh[g] = reinterpret_cast<const unsigned int*>(pg + 4)[widx1];
            }
#pragma unroll
            for (int g = 0; g < 4; g++) {
                acc += tq3_dot4_decoded(
                    hdr[g], wl[g], wh[g], lane, sh,
                    xs[g][0], xs[g][1], xs[g][2], xs[g][3]
                );
            }
        }
        lp[r * 33 + lane] = acc;
    }
    __syncthreads();

    // 3. Per-(warp, row) lane reduction.
    for (int t = tid; t < 8 * RPB; t += 256) {
        const float* __restrict__ a = lane_part + t * 33;
        float s1[16];
#pragma unroll
        for (int i = 0; i < 16; i++) s1[i] = a[i] + a[i + 16];
        float s2[8];
#pragma unroll
        for (int i = 0; i < 8; i++) s2[i] = s1[i] + s1[i + 8];
        float s3[4];
#pragma unroll
        for (int i = 0; i < 4; i++) s3[i] = s2[i] + s2[i + 4];
        const float s4 = (s3[0] + s3[2]) + (s3[1] + s3[3]);
        (&part[0][0])[t] = BF16RT ? tq3_bf16_rt(s4) : s4;
    }
    __syncthreads();

    // 4. Weighted residual fold.
    if (tid < RPB) {
        float a = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; w++)
            a = __fmaf_rn(topk_weights[w], part[w][tid], a);
        out[r0 + tid] += a;
    }
}

__launch_bounds__(256, 4)
extern "C" __global__ void gemv_tq3g128_moe_ninepath_d4_gfx1201(
    const unsigned long long* __restrict__ expert_ptrs,
    const int* __restrict__ topk_indices,
    const float* __restrict__ topk_weights,
    const float* __restrict__ gate,
    const float* __restrict__ up,
    const float* __restrict__ signs1,
    const float* __restrict__ signs2,
    float* __restrict__ out,
    int down_m, int down_k, int n_experts
) {
    tq3_ninepath_d4_impl<false>(
        expert_ptrs, topk_indices, topk_weights, gate, up, signs1, signs2, out,
        down_m, down_k, n_experts
    );
}

__launch_bounds__(256, 4)
extern "C" __global__ void gemv_tq3g128_moe_ninepath_d4_bf16rt_gfx1201(
    const unsigned long long* __restrict__ expert_ptrs,
    const int* __restrict__ topk_indices,
    const float* __restrict__ topk_weights,
    const float* __restrict__ gate,
    const float* __restrict__ up,
    const float* __restrict__ signs1,
    const float* __restrict__ signs2,
    float* __restrict__ out,
    int down_m, int down_k, int n_experts
) {
    tq3_ninepath_d4_impl<true>(
        expert_ptrs, topk_indices, topk_weights, gate, up, signs1, signs2, out,
        down_m, down_k, n_experts
    );
}

// ── 4. Batched expanded down fallback (`grid = (M, k_top, N)`, `block = 32`) ────────────────────────────────

__launch_bounds__(32, 8)
extern "C" __global__ void gemv_tq3g128_moe_down_top10_indexed_batched_expanded_gfx1201(
    const unsigned long long* __restrict__ expert_ptrs,
    const int* __restrict__ topk_indices,
    const float* __restrict__ hidden_batch,
    float* __restrict__ expert_outputs,
    int M, int K, int N, int n_experts, int k_top
) {
    const int row = blockIdx.x;
    const int krank = blockIdx.y;
    const int batch = blockIdx.z;
    const int lane = threadIdx.x;
    if (row >= M || krank >= k_top || batch >= N) return;

    const int slot = batch * k_top + krank;
    const int expert_id = __builtin_amdgcn_readfirstlane(topk_indices[slot]);
    float* __restrict__ out = expert_outputs + (size_t)slot * M + row;
    if ((unsigned)expert_id >= (unsigned)n_experts) {
        if (lane == 0) *out = 0.0f;
        return;
    }

    const unsigned char* __restrict__ A =
        tq3_uniform_ptr(reinterpret_cast<const unsigned char*>(expert_ptrs[expert_id]));
    const int n_groups = K >> 7;
    const unsigned char* __restrict__ row_ptr = A + (size_t)row * (size_t)n_groups * 52u;
    const float* __restrict__ x_row = hidden_batch + (size_t)slot * K;

    const int bit_start = (lane == 0) ? 0 : (12 * lane - 9);
    const int widx0 = bit_start >> 5;
    const int widx1 = (widx0 < 11) ? (widx0 + 1) : 11;
    const int sh = bit_start & 31;
    const int d0 = lane * 4;

    float acc = 0.0f;
    for (int g = 0; g < n_groups; ++g) {
        const unsigned char* pg = row_ptr + (size_t)g * 52u;
        const float4 xv = *reinterpret_cast<const float4*>(x_row + g * 128 + d0);
        const float p0 = __shfl_xor(xv.x, 1, 32);
        const float p1 = __shfl_xor(xv.y, 1, 32);
        const float p2 = __shfl_xor(xv.z, 1, 32);
        const float p3 = __shfl_xor(xv.w, 1, 32);
        const float x0 = ((lane & 1) == 0) ? xv.x : p1;
        const float x1 = ((lane & 1) == 0) ? xv.z : p3;
        const float x2 = ((lane & 1) == 0) ? p0 : xv.y;
        const float x3 = ((lane & 1) == 0) ? p2 : xv.w;
        acc += tq3_dot4_decoded(
            *(const unsigned int*)pg,
            reinterpret_cast<const unsigned int*>(pg + 4)[widx0],
            reinterpret_cast<const unsigned int*>(pg + 4)[widx1],
            lane, sh, x0, x1, x2, x3
        );
    }
    acc = tq3_wave_sum(acc);
    if (lane == 0) *out = acc;
}
