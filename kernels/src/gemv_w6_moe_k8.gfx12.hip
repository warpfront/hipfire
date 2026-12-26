// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.
//
// Single-row & batched MoE GEMV kernels for 6.125 bpw symmetric planar W6 (`W6G256` qt=62
// gate/up + `W6G128` qt=63 down):
//   [lo4 plane:    M * (K / 2) bytes]    (64 B per 128-group, 2 nibbles/byte)
//   [hi2 plane:    M * (K / 4) bytes]    (32 B per 128-group, 4 crumbs/byte)
//   [scales plane: M * (K / 128) LE f16] ( 2 B per 128-group)
//
// Dequantized value in rotated FWHT basis: `w = sc * ((lo4 | (hi2 << 4)) - 32)` for 6-bit
// code `q in 0..63` (`[-32..+31] * sc`), zero-point free, LUT free, 100% coalesced loads.
//
// Exports (exact ABI twins of the shipped MQ4G256V2 / MQ4G128V2 and W3 MoE GEMVs):
//   - gemv_w6g256_moe_gate_up_k8_indexed_gfx1201
//   - gemv_w6g256_moe_gate_up_k8_indexed_bf16rt_gfx1201
//   - gemv_w6g256_moe_gate_up_k8_indexed_batched_gfx1201
//   - gemv_w6g128_moe_ninepath_d4_gfx1201
//   - gemv_w6g128_moe_ninepath_d4_bf16rt_gfx1201
//   - gemv_w6g128_moe_down_top10_indexed_batched_expanded_gfx1201

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

static __device__ __forceinline__ float w6_bf16_rt(float v) {
    if (!isfinite(v)) return v;
    const unsigned int u = __float_as_uint(v);
    return __uint_as_float((u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u);
}

static __device__ __forceinline__ const unsigned char* w6_uniform_ptr(const unsigned char* p) {
    const unsigned long long v = (unsigned long long)p;
    const unsigned int lo = __builtin_amdgcn_readfirstlane((unsigned int)v);
    const unsigned int hi = __builtin_amdgcn_readfirstlane((unsigned int)(v >> 32));
    return (const unsigned char*)(((unsigned long long)hi << 32) | lo);
}

static __device__ __forceinline__ float w6_scale_u32(unsigned int h, int shift) {
    return __half2float(__ushort_as_half((unsigned short)((h >> shift) & 0xFFFFu)));
}

static __device__ __forceinline__ float w6_dot8(
    float sc, unsigned int lo32, unsigned int hi16,
    float x0, float x1, float x2, float x3, float x4, float x5, float x6, float x7
) {
    const float zp = -32.0f * sc;
    const float w0 = __fmaf_rn(sc, (float)((lo32 & 0xFu) | ((hi16 & 0x3u) << 4)), zp);
    const float w1 = __fmaf_rn(sc, (float)(((lo32 >> 4) & 0xFu) | ((hi16 & 0xCu) << 2)), zp);
    const float w2 = __fmaf_rn(sc, (float)(((lo32 >> 8) & 0xFu) | (hi16 & 0x30u)), zp);
    const float w3 = __fmaf_rn(sc, (float)(((lo32 >> 12) & 0xFu) | ((hi16 & 0xC0u) >> 2)), zp);
    const float w4 = __fmaf_rn(sc, (float)(((lo32 >> 16) & 0xFu) | ((hi16 & 0x300u) >> 4)), zp);
    const float w5 = __fmaf_rn(sc, (float)(((lo32 >> 20) & 0xFu) | ((hi16 & 0xC00u) >> 6)), zp);
    const float w6 = __fmaf_rn(sc, (float)(((lo32 >> 24) & 0xFu) | ((hi16 & 0x3000u) >> 8)), zp);
    const float w7 = __fmaf_rn(sc, (float)(((lo32 >> 28) & 0xFu) | ((hi16 & 0xC000u) >> 10)), zp);
    float e = __fmul_rn(w0, x0);
    e = __fmaf_rn(w1, x1, e);
    e = __fmaf_rn(w2, x2, e);
    e = __fmaf_rn(w3, x3, e);
    e = __fmaf_rn(w4, x4, e);
    e = __fmaf_rn(w5, x5, e);
    e = __fmaf_rn(w6, x6, e);
    e = __fmaf_rn(w7, x7, e);
    return e;
}

static __device__ __forceinline__ float w6_wave_sum(float v) {
    v += __shfl_down(v, 16, 32);
    v += __shfl_down(v, 8, 32);
    v += __shfl_down(v, 4, 32);
    v += __shfl_down(v, 2, 32);
    v += __shfl_down(v, 1, 32);
    return v;
}

// ── 1. Single-row indexed gate/up (`rows = 1`, `k_top = 8`, 1 wave/CTA, 0 LDS, 4-group prefetch) ─────────────

template <bool BF16RT>
static __device__ __forceinline__ void w6_gate_up_k8_indexed_impl(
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
    const int tid = threadIdx.x;
    if (row >= mi) return;

    const int expert_id = __builtin_amdgcn_readfirstlane(topk_indices[krank]);
    if ((unsigned)expert_id >= (unsigned)n_experts) {
        if (tid == 0) {
            y_gate[krank * mi + row] = 0.0f;
            y_up[krank * mi + row] = 0.0f;
        }
        return;
    }

    const unsigned char* __restrict__ A =
        w6_uniform_ptr(reinterpret_cast<const unsigned char*>(expert_ptrs[expert_id]));
    const int groups_per_row = K / 256;
    const size_t row_lo_bytes = (size_t)(K >> 1);
    const size_t row_hi_bytes = (size_t)(K >> 2);
    const size_t lo_plane_bytes = (size_t)M * row_lo_bytes;
    const size_t hi_plane_bytes = (size_t)M * row_hi_bytes;
    const size_t row_scale_bytes = (size_t)groups_per_row * 4u;

    const unsigned char* __restrict__ gate_lo = A + (size_t)row * row_lo_bytes;
    const unsigned char* __restrict__ up_lo = A + (size_t)(row + mi) * row_lo_bytes;
    const unsigned char* __restrict__ gate_hi = A + lo_plane_bytes + (size_t)row * row_hi_bytes;
    const unsigned char* __restrict__ up_hi = A + lo_plane_bytes + (size_t)(row + mi) * row_hi_bytes;
    const unsigned char* __restrict__ gate_scales =
        A + lo_plane_bytes + hi_plane_bytes + (size_t)row * row_scale_bytes;
    const unsigned char* __restrict__ up_scales =
        A + lo_plane_bytes + hi_plane_bytes + (size_t)(row + mi) * row_scale_bytes;

    const int lo_off = tid * 4;
    const int hi_off = tid * 2;
    const int shift = (tid < 16) ? 0 : 16;

    float gacc0 = 0.0f, gacc1 = 0.0f, gacc2 = 0.0f, gacc3 = 0.0f;
    float uacc0 = 0.0f, uacc1 = 0.0f, uacc2 = 0.0f, uacc3 = 0.0f;
    const int quads = groups_per_row >> 2;
    const int tail = groups_per_row & 3;

    #define LOAD_X8_INTO(b, pfx) \
        const float4 pfx##v0 = *reinterpret_cast<const float4*>(x + (b)); \
        const float4 pfx##v1 = *reinterpret_cast<const float4*>(x + (b) + 4); \
        const float pfx##0 = pfx##v0.x, pfx##1 = pfx##v0.y, pfx##2 = pfx##v0.z, pfx##3 = pfx##v0.w; \
        const float pfx##4 = pfx##v1.x, pfx##5 = pfx##v1.y, pfx##6 = pfx##v1.z, pfx##7 = pfx##v1.w

    for (int q = 0; q < quads; q++) {
        const int g = q << 2;
        const int base0 = g * 256 + tid * 8;

        const uint4 gh = *reinterpret_cast<const uint4*>(gate_scales + (size_t)g * 4u);
        const uint4 uh = *reinterpret_cast<const uint4*>(up_scales + (size_t)g * 4u);

        const unsigned int gl0 = *reinterpret_cast<const unsigned int*>(gate_lo + (g + 0) * 128 + lo_off);
        const unsigned int ul0 = *reinterpret_cast<const unsigned int*>(up_lo   + (g + 0) * 128 + lo_off);
        const unsigned int gl1 = *reinterpret_cast<const unsigned int*>(gate_lo + (g + 1) * 128 + lo_off);
        const unsigned int ul1 = *reinterpret_cast<const unsigned int*>(up_lo   + (g + 1) * 128 + lo_off);
        const unsigned int gl2 = *reinterpret_cast<const unsigned int*>(gate_lo + (g + 2) * 128 + lo_off);
        const unsigned int ul2 = *reinterpret_cast<const unsigned int*>(up_lo   + (g + 2) * 128 + lo_off);
        const unsigned int gl3 = *reinterpret_cast<const unsigned int*>(gate_lo + (g + 3) * 128 + lo_off);
        const unsigned int ul3 = *reinterpret_cast<const unsigned int*>(up_lo   + (g + 3) * 128 + lo_off);

        const unsigned int gi0 = *reinterpret_cast<const unsigned short*>(gate_hi + (g + 0) * 64 + hi_off);
        const unsigned int ui0 = *reinterpret_cast<const unsigned short*>(up_hi   + (g + 0) * 64 + hi_off);
        const unsigned int gi1 = *reinterpret_cast<const unsigned short*>(gate_hi + (g + 1) * 64 + hi_off);
        const unsigned int ui1 = *reinterpret_cast<const unsigned short*>(up_hi   + (g + 1) * 64 + hi_off);
        const unsigned int gi2 = *reinterpret_cast<const unsigned short*>(gate_hi + (g + 2) * 64 + hi_off);
        const unsigned int ui2 = *reinterpret_cast<const unsigned short*>(up_hi   + (g + 2) * 64 + hi_off);
        const unsigned int gi3 = *reinterpret_cast<const unsigned short*>(gate_hi + (g + 3) * 64 + hi_off);
        const unsigned int ui3 = *reinterpret_cast<const unsigned short*>(up_hi   + (g + 3) * 64 + hi_off);

        LOAD_X8_INTO(base0,       xa);
        LOAD_X8_INTO(base0 + 256, xb);
        LOAD_X8_INTO(base0 + 512, xc);
        LOAD_X8_INTO(base0 + 768, xd);

        gacc0 += w6_dot8(w6_scale_u32(gh.x, shift), gl0, gi0, xa0, xa1, xa2, xa3, xa4, xa5, xa6, xa7);
        uacc0 += w6_dot8(w6_scale_u32(uh.x, shift), ul0, ui0, xa0, xa1, xa2, xa3, xa4, xa5, xa6, xa7);
        gacc1 += w6_dot8(w6_scale_u32(gh.y, shift), gl1, gi1, xb0, xb1, xb2, xb3, xb4, xb5, xb6, xb7);
        uacc1 += w6_dot8(w6_scale_u32(uh.y, shift), ul1, ui1, xb0, xb1, xb2, xb3, xb4, xb5, xb6, xb7);
        gacc2 += w6_dot8(w6_scale_u32(gh.z, shift), gl2, gi2, xc0, xc1, xc2, xc3, xc4, xc5, xc6, xc7);
        uacc2 += w6_dot8(w6_scale_u32(uh.z, shift), ul2, ui2, xc0, xc1, xc2, xc3, xc4, xc5, xc6, xc7);
        gacc3 += w6_dot8(w6_scale_u32(gh.w, shift), gl3, gi3, xd0, xd1, xd2, xd3, xd4, xd5, xd6, xd7);
        uacc3 += w6_dot8(w6_scale_u32(uh.w, shift), ul3, ui3, xd0, xd1, xd2, xd3, xd4, xd5, xd6, xd7);
    }

    for (int t = 0; t < tail; t++) {
        const int g = (quads << 2) + t;
        const int base = g * 256 + tid * 8;
        LOAD_X8_INTO(base, xt);
        const unsigned int gh = *reinterpret_cast<const unsigned int*>(gate_scales + (size_t)g * 4u);
        const unsigned int uh = *reinterpret_cast<const unsigned int*>(up_scales + (size_t)g * 4u);
        const unsigned int gl = *reinterpret_cast<const unsigned int*>(gate_lo + g * 128 + lo_off);
        const unsigned int ul = *reinterpret_cast<const unsigned int*>(up_lo   + g * 128 + lo_off);
        const unsigned int gi = *reinterpret_cast<const unsigned short*>(gate_hi + g * 64 + hi_off);
        const unsigned int ui = *reinterpret_cast<const unsigned short*>(up_hi   + g * 64 + hi_off);
        const float gv = w6_dot8(w6_scale_u32(gh, shift), gl, gi, xt0, xt1, xt2, xt3, xt4, xt5, xt6, xt7);
        const float uv = w6_dot8(w6_scale_u32(uh, shift), ul, ui, xt0, xt1, xt2, xt3, xt4, xt5, xt6, xt7);
        if (t == 0) { gacc0 += gv; uacc0 += uv; }
        else if (t == 1) { gacc1 += gv; uacc1 += uv; }
        else { gacc2 += gv; uacc2 += uv; }
    }
    #undef LOAD_X8_INTO

    const float gacc = w6_wave_sum((gacc0 + gacc1) + (gacc2 + gacc3));
    const float uacc = w6_wave_sum((uacc0 + uacc1) + (uacc2 + uacc3));
    if (tid == 0) {
        y_gate[krank * mi + row] = BF16RT ? w6_bf16_rt(gacc) : gacc;
        y_up[krank * mi + row] = BF16RT ? w6_bf16_rt(uacc) : uacc;
    }
}

__launch_bounds__(32, 8)
extern "C" __global__ void gemv_w6g256_moe_gate_up_k8_indexed_gfx1201(
    const unsigned long long* __restrict__ expert_ptrs,
    const int* __restrict__ topk_indices,
    const float* __restrict__ x,
    float* __restrict__ y_gate,
    float* __restrict__ y_up,
    int M, int K, int n_experts
) {
    w6_gate_up_k8_indexed_impl<false>(expert_ptrs, topk_indices, x, y_gate, y_up, M, K, n_experts);
}

__launch_bounds__(32, 8)
extern "C" __global__ void gemv_w6g256_moe_gate_up_k8_indexed_bf16rt_gfx1201(
    const unsigned long long* __restrict__ expert_ptrs,
    const int* __restrict__ topk_indices,
    const float* __restrict__ x,
    float* __restrict__ y_gate,
    float* __restrict__ y_up,
    int M, int K, int n_experts
) {
    w6_gate_up_k8_indexed_impl<true>(expert_ptrs, topk_indices, x, y_gate, y_up, M, K, n_experts);
}

// ── 2. N-batched indexed gate/up (`grid (M, K_TOP, N)`, `block 32`) ─────────────────────────────────────────

__launch_bounds__(32, 16)
extern "C" __global__ void gemv_w6g256_moe_gate_up_k8_indexed_batched_gfx1201(
    const unsigned long long* __restrict__ expert_ptrs,
    const int* __restrict__ topk_indices,
    const float* __restrict__ x,
    float* __restrict__ y_gate,
    float* __restrict__ y_up,
    int M, int K, int K_TOP, int n_experts
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int krank = blockIdx.y;
    const int bid = blockIdx.z;
    const int tid = threadIdx.x;

    const int mi = M >> 1;
    const long long out_base = (long long)bid * K_TOP * mi + (long long)krank * mi;
    const int expert_id = __builtin_amdgcn_readfirstlane(topk_indices[bid * K_TOP + krank]);
    if ((unsigned)expert_id >= (unsigned)n_experts) {
        if (tid == 0) {
            if (row < mi) y_gate[out_base + row] = 0.0f;
            else          y_up[out_base + (row - mi)] = 0.0f;
        }
        return;
    }

    const unsigned char* __restrict__ A =
        w6_uniform_ptr(reinterpret_cast<const unsigned char*>(expert_ptrs[expert_id]));
    const float* __restrict__ x_row = x + (long long)bid * K;
    const int groups_per_row = K / 256;
    const size_t row_lo_bytes = (size_t)(K >> 1);
    const size_t row_hi_bytes = (size_t)(K >> 2);
    const size_t lo_plane_bytes = (size_t)M * row_lo_bytes;
    const size_t hi_plane_bytes = (size_t)M * row_hi_bytes;
    const size_t row_scale_bytes = (size_t)groups_per_row * 4u;

    const unsigned char* __restrict__ lo_row = A + (size_t)row * row_lo_bytes;
    const unsigned char* __restrict__ hi_row = A + lo_plane_bytes + (size_t)row * row_hi_bytes;
    const unsigned char* __restrict__ scales_row =
        A + lo_plane_bytes + hi_plane_bytes + (size_t)row * row_scale_bytes;

    const int lo_off = tid * 4;
    const int hi_off = tid * 2;
    const int shift = (tid < 16) ? 0 : 16;

    float acc = 0.0f;
    for (int g = 0; g < groups_per_row; g++) {
        const unsigned int h = *reinterpret_cast<const unsigned int*>(scales_row + (size_t)g * 4u);
        const unsigned int lo32 = *reinterpret_cast<const unsigned int*>(lo_row + (size_t)g * 128u + lo_off);
        const unsigned int hi16 = *reinterpret_cast<const unsigned short*>(hi_row + (size_t)g * 64u + hi_off);
        const int base = g * 256 + tid * 8;
        const float4 xv0 = *reinterpret_cast<const float4*>(x_row + base);
        const float4 xv1 = *reinterpret_cast<const float4*>(x_row + base + 4);
        acc += w6_dot8(
            w6_scale_u32(h, shift), lo32, hi16,
            xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w);
    }

    acc = w6_wave_sum(acc);
    if (tid == 0) {
        if (row < mi) y_gate[out_base + row] = acc;
        else          y_up[out_base + (row - mi)] = acc;
    }
}

// ── 3. Nine-path fused MoE activation + down + combine (`down_k = 512`, `k_top = 8`, `RPB = 16`) ─────────────

template <bool BF16RT>
static __device__ __forceinline__ void w6_ninepath_d4_impl(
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
    (void)down_k;
    constexpr int RPB = 16;
    __shared__ float part[8][RPB];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int d0 = lane * 4;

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
#define W6_HBFLY(v, pat, str) do { \
        float _p = __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (pat))); \
        if (lane & (str)) (v) = _p - (v); else (v) = (v) + _p; \
    } while (0)
#define W6_HBFLY4(pat, str) \
    W6_HBFLY(v0, pat, str); W6_HBFLY(v1, pat, str); W6_HBFLY(v2, pat, str); W6_HBFLY(v3, pat, str)
            W6_HBFLY4(0x041F, 1);
            W6_HBFLY4(0x081F, 2);
            W6_HBFLY4(0x101F, 4);
            W6_HBFLY4(0x201F, 8);
            W6_HBFLY4(0x401F, 16);
#undef W6_HBFLY4
#undef W6_HBFLY
            const float scale = 0.0883883476f;
            float r0 = __fmul_rn(__fmul_rn(v0, scale), sg2[0]);
            float r1 = __fmul_rn(__fmul_rn(v1, scale), sg2[1]);
            float r2 = __fmul_rn(__fmul_rn(v2, scale), sg2[2]);
            float r3 = __fmul_rn(__fmul_rn(v3, scale), sg2[3]);
            xs[g][0] = BF16RT ? w6_bf16_rt(r0) : r0;
            xs[g][1] = BF16RT ? w6_bf16_rt(r1) : r1;
            xs[g][2] = BF16RT ? w6_bf16_rt(r2) : r2;
            xs[g][3] = BF16RT ? w6_bf16_rt(r3) : r3;
        }
    }

    const int expert_id = __builtin_amdgcn_readfirstlane(topk_indices[warp]);
    const bool expert_valid = (unsigned)expert_id < (unsigned)n_experts;
    const unsigned char* __restrict__ A = expert_valid
        ? w6_uniform_ptr(reinterpret_cast<const unsigned char*>(expert_ptrs[expert_id]))
        : nullptr;
    // down_k = 512 => row_lo = 256 B (4 x 64 B), row_hi = 128 B (4 x 32 B), row_sc = 8 B
    const size_t lo_plane_bytes = (size_t)down_m * 256u;
    const size_t hi_plane_bytes = (size_t)down_m * 128u;
    const int lo_off = lane * 2;
    const int hi_off = lane;
    const int r0 = blockIdx.x * RPB;

    #pragma unroll 4
    for (int r = 0; r < RPB; r++) {
        float acc = 0.0f;
        if (expert_valid) {
            const int row = r0 + r;
            const unsigned char* lo_row = A + (size_t)row * 256u;
            const unsigned char* hi_row = A + lo_plane_bytes + (size_t)row * 128u;
            const uint2 sc_pair =
                *reinterpret_cast<const uint2*>(A + lo_plane_bytes + hi_plane_bytes + (size_t)row * 8u);
            const float sc[4] = {
                __half2float(__ushort_as_half((unsigned short)(sc_pair.x & 0xFFFFu))),
                __half2float(__ushort_as_half((unsigned short)(sc_pair.x >> 16))),
                __half2float(__ushort_as_half((unsigned short)(sc_pair.y & 0xFFFFu))),
                __half2float(__ushort_as_half((unsigned short)(sc_pair.y >> 16))),
            };
            const unsigned int l0 = *reinterpret_cast<const unsigned short*>(lo_row + 0   + lo_off);
            const unsigned int l1 = *reinterpret_cast<const unsigned short*>(lo_row + 64  + lo_off);
            const unsigned int l2 = *reinterpret_cast<const unsigned short*>(lo_row + 128 + lo_off);
            const unsigned int l3 = *reinterpret_cast<const unsigned short*>(lo_row + 192 + lo_off);
            const unsigned int h0 = hi_row[0  + hi_off];
            const unsigned int h1 = hi_row[32 + hi_off];
            const unsigned int h2 = hi_row[64 + hi_off];
            const unsigned int h3 = hi_row[96 + hi_off];
            const unsigned int ls[4] = {l0, l1, l2, l3};
            const unsigned int hs[4] = {h0, h1, h2, h3};
            #pragma unroll
            for (int g = 0; g < 4; g++) {
                const float scale = sc[g];
                const float zp = -32.0f * scale;
                const unsigned int lo16 = ls[g];
                const unsigned int hi8 = hs[g];
                const float d0f = __fmaf_rn(scale, (float)((lo16 & 0xFu) | ((hi8 & 0x3u) << 4)), zp);
                const float d1f = __fmaf_rn(scale, (float)(((lo16 >> 4) & 0xFu) | ((hi8 & 0xCu) << 2)), zp);
                const float d2f = __fmaf_rn(scale, (float)(((lo16 >> 8) & 0xFu) | (hi8 & 0x30u)), zp);
                const float d3f = __fmaf_rn(scale, (float)(((lo16 >> 12) & 0xFu) | ((hi8 & 0xC0u) >> 2)), zp);
                float s = __fmul_rn(d1f, xs[g][1]);
                s = __fmaf_rn(d0f, xs[g][0], s);
                s = __fmaf_rn(d2f, xs[g][2], s);
                s = __fmaf_rn(d3f, xs[g][3], s);
                acc += s;
            }
        }
        // Exact binary-tree wave reduction in registers (0 LDS for lane_part, 1 barrier saved).
        const float sum = w6_wave_sum(acc);
        if (lane == 0) {
            part[warp][r] = BF16RT ? w6_bf16_rt(sum) : sum;
        }
    }
    __syncthreads();

    if (tid < RPB) {
        float a = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; w++)
            a = __fmaf_rn(topk_weights[w], part[w][tid], a);
        out[r0 + tid] += a;
    }
}

__launch_bounds__(256, 4)
extern "C" __global__ void gemv_w6g128_moe_ninepath_d4_gfx1201(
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
    w6_ninepath_d4_impl<false>(
        expert_ptrs, topk_indices, topk_weights, gate, up, signs1, signs2, out,
        down_m, down_k, n_experts);
}

__launch_bounds__(256, 4)
extern "C" __global__ void gemv_w6g128_moe_ninepath_d4_bf16rt_gfx1201(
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
    w6_ninepath_d4_impl<true>(
        expert_ptrs, topk_indices, topk_weights, gate, up, signs1, signs2, out,
        down_m, down_k, n_experts);
}

// ── 4. Expanded batched down GEMV (`grid (M, K_TOP, N)`, `block 32`) ─────────────────────────────────────────

__launch_bounds__(32, 16)
extern "C" __global__ void gemv_w6g128_moe_down_top10_indexed_batched_expanded_gfx1201(
    const unsigned long long* __restrict__ expert_ptrs,
    const int* __restrict__ topk_indices,
    const float* __restrict__ x_expanded,
    float* __restrict__ y_expanded,
    int M, int K, int N, int n_experts, int k_top
) {
    const int row = blockIdx.x;
    const int krank = blockIdx.y;
    const int batch = blockIdx.z;
    if (row >= M || krank >= k_top || batch >= N) return;
    const int lane = threadIdx.x;

    const int slot = batch * k_top + krank;
    const int expert_id = __builtin_amdgcn_readfirstlane(topk_indices[slot]);
    if ((unsigned)expert_id >= (unsigned)n_experts) {
        if (lane == 0) y_expanded[(long long)slot * M + row] = 0.0f;
        return;
    }

    const unsigned char* __restrict__ A =
        w6_uniform_ptr(reinterpret_cast<const unsigned char*>(expert_ptrs[expert_id]));
    const float* __restrict__ x_row = x_expanded + (long long)slot * K;
    const int n_groups = K >> 7;
    const size_t row_lo_bytes = (size_t)n_groups * 64u;
    const size_t row_hi_bytes = (size_t)n_groups * 32u;
    const size_t lo_plane_bytes = (size_t)M * row_lo_bytes;
    const size_t hi_plane_bytes = (size_t)M * row_hi_bytes;
    const unsigned char* __restrict__ lo_row = A + (size_t)row * row_lo_bytes;
    const unsigned char* __restrict__ hi_row = A + lo_plane_bytes + (size_t)row * row_hi_bytes;
    const unsigned short* __restrict__ scales_row = reinterpret_cast<const unsigned short*>(
        A + lo_plane_bytes + hi_plane_bytes + (size_t)row * (size_t)n_groups * 2u);

    const int lo_off = lane * 2;
    const int hi_off = lane;

    float acc = 0.0f;
    for (int g = 0; g < n_groups; g++) {
        const float scale = __half2float(__ushort_as_half(scales_row[g]));
        const float zp = -32.0f * scale;
        const unsigned int lo16 = *reinterpret_cast<const unsigned short*>(lo_row + (size_t)g * 64u + lo_off);
        const unsigned int hi8 = hi_row[(size_t)g * 32u + hi_off];
        const float4 xv = *reinterpret_cast<const float4*>(x_row + g * 128 + lane * 4);
        const float d0f = __fmaf_rn(scale, (float)((lo16 & 0xFu) | ((hi8 & 0x3u) << 4)), zp);
        const float d1f = __fmaf_rn(scale, (float)(((lo16 >> 4) & 0xFu) | ((hi8 & 0xCu) << 2)), zp);
        const float d2f = __fmaf_rn(scale, (float)(((lo16 >> 8) & 0xFu) | (hi8 & 0x30u)), zp);
        const float d3f = __fmaf_rn(scale, (float)(((lo16 >> 12) & 0xFu) | ((hi8 & 0xC0u) >> 2)), zp);
        float s = __fmul_rn(d1f, xv.y);
        s = __fmaf_rn(d0f, xv.x, s);
        s = __fmaf_rn(d2f, xv.z, s);
        s = __fmaf_rn(d3f, xv.w, s);
        acc += s;
    }

    acc = w6_wave_sum(acc);
    if (lane == 0) y_expanded[(long long)slot * M + row] = acc;
}
