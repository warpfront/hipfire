// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.
//
// Single-row & batched MoE GEMV kernels for 3.125 bpw symmetric planar W3 (`W3G256` qt=60
// gate/up + `W3G128` qt=61 down; exact `MQ3I4` wire layout: `[codes: M*K*3/8][scales: M*(K/128)*2]`).
//
// Dequantized value in rotated FWHT basis: `w = d * (2 * c - 7)` for 3-bit code `c in 0..7`
// (`±{1,3,5,7} * d`), zero-point free, LUT free, trellis-state free, 100% 4-byte aligned loads.
//
// Exports (exact ABI twins of the shipped MQ4G256V2 / MQ4G128V2 MoE GEMVs):
//   - gemv_w3g256_moe_gate_up_k8_indexed_gfx1201
//   - gemv_w3g256_moe_gate_up_k8_indexed_bf16rt_gfx1201
//   - gemv_w3g256_moe_gate_up_k8_indexed_batched_gfx1201
//   - gemv_w3g128_moe_ninepath_d4_gfx1201
//   - gemv_w3g128_moe_ninepath_d4_bf16rt_gfx1201
//   - gemv_w3g128_moe_down_top10_indexed_batched_expanded_gfx1201

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

static __device__ __forceinline__ float w3_bf16_rt(float v) {
    if (!isfinite(v)) return v;
    const unsigned int u = __float_as_uint(v);
    return __uint_as_float((u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u);
}

static __device__ __forceinline__ const unsigned char* w3_uniform_ptr(const unsigned char* p) {
    const unsigned long long v = (unsigned long long)p;
    const unsigned int lo = __builtin_amdgcn_readfirstlane((unsigned int)v);
    const unsigned int hi = __builtin_amdgcn_readfirstlane((unsigned int)(v >> 32));
    return (const unsigned char*)(((unsigned long long)hi << 32) | lo);
}

static __device__ __forceinline__ float w3_scale_u32(unsigned int h, int shift) {
    return __half2float(__ushort_as_half((unsigned short)((h >> shift) & 0xFFFFu)));
}

// Read 24 bits starting at byte `tid * 3` inside a 96-byte (24-dword) 256-weight group.
// Every load is 4-byte aligned and strictly within dwords [0..23].
static __device__ __forceinline__ unsigned int w3_load24_lane(
    const unsigned int* __restrict__ grp_u32,
    int widx,
    int sh
) {
    const unsigned int lo = grp_u32[widx];
    if (sh <= 8) {
        return lo >> sh;
    }
    const unsigned int hi = grp_u32[widx + 1];
    return (lo >> sh) | (hi << (32 - sh));
}

// Read 12 bits starting at bit `lane * 12` inside a 48-byte (12-dword) 128-weight group.
// Every load is 4-byte aligned and strictly within dwords [0..11].
static __device__ __forceinline__ unsigned int w3_load12_lane(
    const unsigned int* __restrict__ grp_u32,
    int widx,
    int sh
) {
    const unsigned int lo = grp_u32[widx];
    if (sh <= 20) {
        return lo >> sh;
    }
    const unsigned int hi = grp_u32[widx + 1];
    return (lo >> sh) | (hi << (32 - sh));
}

static __device__ __forceinline__ float w3_dot8(
    float sc, unsigned int b24,
    float x0, float x1, float x2, float x3, float x4, float x5, float x6, float x7
) {
    const float sc2 = 2.0f * sc;
    const float zp = -7.0f * sc;
    const float w0 = __fmaf_rn(sc2, (float)(b24 & 7u), zp);
    const float w1 = __fmaf_rn(sc2, (float)((b24 >> 3) & 7u), zp);
    const float w2 = __fmaf_rn(sc2, (float)((b24 >> 6) & 7u), zp);
    const float w3 = __fmaf_rn(sc2, (float)((b24 >> 9) & 7u), zp);
    const float w4 = __fmaf_rn(sc2, (float)((b24 >> 12) & 7u), zp);
    const float w5 = __fmaf_rn(sc2, (float)((b24 >> 15) & 7u), zp);
    const float w6 = __fmaf_rn(sc2, (float)((b24 >> 18) & 7u), zp);
    const float w7 = __fmaf_rn(sc2, (float)((b24 >> 21) & 7u), zp);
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

static __device__ __forceinline__ float w3_wave_sum(float v) {
    v += __shfl_down(v, 16, 32);
    v += __shfl_down(v, 8, 32);
    v += __shfl_down(v, 4, 32);
    v += __shfl_down(v, 2, 32);
    v += __shfl_down(v, 1, 32);
    return v;
}

// ── 1. Single-row indexed gate/up (`rows = 1`, `k_top = 8`, 1 wave/CTA, 0 LDS, 4-group prefetch) ─────────────

template <bool BF16RT>
static __device__ __forceinline__ void w3_gate_up_k8_indexed_impl(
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
        w3_uniform_ptr(reinterpret_cast<const unsigned char*>(expert_ptrs[expert_id]));
    const int groups_per_row = K / 256;
    const size_t row_code_bytes = (size_t)groups_per_row * 96u;
    const size_t codes_plane_bytes = (size_t)M * row_code_bytes;
    const size_t row_scale_bytes = (size_t)groups_per_row * 4u;

    const unsigned char* __restrict__ gate_codes = A + (size_t)row * row_code_bytes;
    const unsigned char* __restrict__ up_codes = A + (size_t)(row + mi) * row_code_bytes;
    const unsigned char* __restrict__ gate_scales = A + codes_plane_bytes + (size_t)row * row_scale_bytes;
    const unsigned char* __restrict__ up_scales = A + codes_plane_bytes + (size_t)(row + mi) * row_scale_bytes;

    const int widx = (tid * 3) >> 2;
    const int sh = ((tid * 3) & 3) * 8;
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

        const unsigned int gb0 = w3_load24_lane(reinterpret_cast<const unsigned int*>(gate_codes + (g + 0) * 96), widx, sh);
        const unsigned int ub0 = w3_load24_lane(reinterpret_cast<const unsigned int*>(up_codes   + (g + 0) * 96), widx, sh);
        const unsigned int gb1 = w3_load24_lane(reinterpret_cast<const unsigned int*>(gate_codes + (g + 1) * 96), widx, sh);
        const unsigned int ub1 = w3_load24_lane(reinterpret_cast<const unsigned int*>(up_codes   + (g + 1) * 96), widx, sh);
        const unsigned int gb2 = w3_load24_lane(reinterpret_cast<const unsigned int*>(gate_codes + (g + 2) * 96), widx, sh);
        const unsigned int ub2 = w3_load24_lane(reinterpret_cast<const unsigned int*>(up_codes   + (g + 2) * 96), widx, sh);
        const unsigned int gb3 = w3_load24_lane(reinterpret_cast<const unsigned int*>(gate_codes + (g + 3) * 96), widx, sh);
        const unsigned int ub3 = w3_load24_lane(reinterpret_cast<const unsigned int*>(up_codes   + (g + 3) * 96), widx, sh);

        LOAD_X8_INTO(base0,       xa);
        LOAD_X8_INTO(base0 + 256, xb);
        LOAD_X8_INTO(base0 + 512, xc);
        LOAD_X8_INTO(base0 + 768, xd);

        gacc0 += w3_dot8(w3_scale_u32(gh.x, shift), gb0, xa0, xa1, xa2, xa3, xa4, xa5, xa6, xa7);
        uacc0 += w3_dot8(w3_scale_u32(uh.x, shift), ub0, xa0, xa1, xa2, xa3, xa4, xa5, xa6, xa7);
        gacc1 += w3_dot8(w3_scale_u32(gh.y, shift), gb1, xb0, xb1, xb2, xb3, xb4, xb5, xb6, xb7);
        uacc1 += w3_dot8(w3_scale_u32(uh.y, shift), ub1, xb0, xb1, xb2, xb3, xb4, xb5, xb6, xb7);
        gacc2 += w3_dot8(w3_scale_u32(gh.z, shift), gb2, xc0, xc1, xc2, xc3, xc4, xc5, xc6, xc7);
        uacc2 += w3_dot8(w3_scale_u32(uh.z, shift), ub2, xc0, xc1, xc2, xc3, xc4, xc5, xc6, xc7);
        gacc3 += w3_dot8(w3_scale_u32(gh.w, shift), gb3, xd0, xd1, xd2, xd3, xd4, xd5, xd6, xd7);
        uacc3 += w3_dot8(w3_scale_u32(uh.w, shift), ub3, xd0, xd1, xd2, xd3, xd4, xd5, xd6, xd7);
    }

    for (int t = 0; t < tail; t++) {
        const int g = (quads << 2) + t;
        const int base = g * 256 + tid * 8;
        LOAD_X8_INTO(base, xt);
        const unsigned int gh = *reinterpret_cast<const unsigned int*>(gate_scales + (size_t)g * 4u);
        const unsigned int uh = *reinterpret_cast<const unsigned int*>(up_scales + (size_t)g * 4u);
        const unsigned int gb = w3_load24_lane(reinterpret_cast<const unsigned int*>(gate_codes + g * 96), widx, sh);
        const unsigned int ub = w3_load24_lane(reinterpret_cast<const unsigned int*>(up_codes   + g * 96), widx, sh);
        const float gv = w3_dot8(w3_scale_u32(gh, shift), gb, xt0, xt1, xt2, xt3, xt4, xt5, xt6, xt7);
        const float uv = w3_dot8(w3_scale_u32(uh, shift), ub, xt0, xt1, xt2, xt3, xt4, xt5, xt6, xt7);
        if (t == 0) { gacc0 += gv; uacc0 += uv; }
        else if (t == 1) { gacc1 += gv; uacc1 += uv; }
        else { gacc2 += gv; uacc2 += uv; }
    }
    #undef LOAD_X8_INTO

    const float gacc = w3_wave_sum((gacc0 + gacc1) + (gacc2 + gacc3));
    const float uacc = w3_wave_sum((uacc0 + uacc1) + (uacc2 + uacc3));
    if (tid == 0) {
        y_gate[krank * mi + row] = BF16RT ? w3_bf16_rt(gacc) : gacc;
        y_up[krank * mi + row] = BF16RT ? w3_bf16_rt(uacc) : uacc;
    }
}

__launch_bounds__(32, 8)
extern "C" __global__ void gemv_w3g256_moe_gate_up_k8_indexed_gfx1201(
    const unsigned long long* __restrict__ expert_ptrs,
    const int* __restrict__ topk_indices,
    const float* __restrict__ x,
    float* __restrict__ y_gate,
    float* __restrict__ y_up,
    int M, int K, int n_experts
) {
    w3_gate_up_k8_indexed_impl<false>(expert_ptrs, topk_indices, x, y_gate, y_up, M, K, n_experts);
}

__launch_bounds__(32, 8)
extern "C" __global__ void gemv_w3g256_moe_gate_up_k8_indexed_bf16rt_gfx1201(
    const unsigned long long* __restrict__ expert_ptrs,
    const int* __restrict__ topk_indices,
    const float* __restrict__ x,
    float* __restrict__ y_gate,
    float* __restrict__ y_up,
    int M, int K, int n_experts
) {
    w3_gate_up_k8_indexed_impl<true>(expert_ptrs, topk_indices, x, y_gate, y_up, M, K, n_experts);
}

// ── 2. N-batched indexed gate/up (`grid (M, K_TOP, N)`, `block 32`) ─────────────────────────────────────────

__launch_bounds__(32, 16)
extern "C" __global__ void gemv_w3g256_moe_gate_up_k8_indexed_batched_gfx1201(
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
        w3_uniform_ptr(reinterpret_cast<const unsigned char*>(expert_ptrs[expert_id]));
    const float* __restrict__ x_row = x + (long long)bid * K;
    const int groups_per_row = K / 256;
    const size_t row_code_bytes = (size_t)groups_per_row * 96u;
    const size_t codes_plane_bytes = (size_t)M * row_code_bytes;
    const size_t row_scale_bytes = (size_t)groups_per_row * 4u;

    const unsigned char* __restrict__ codes_row = A + (size_t)row * row_code_bytes;
    const unsigned char* __restrict__ scales_row = A + codes_plane_bytes + (size_t)row * row_scale_bytes;

    const int widx = (tid * 3) >> 2;
    const int sh = ((tid * 3) & 3) * 8;
    const int shift = (tid < 16) ? 0 : 16;

    float acc = 0.0f;
    for (int g = 0; g < groups_per_row; g++) {
        const unsigned int h = *reinterpret_cast<const unsigned int*>(scales_row + (size_t)g * 4u);
        const unsigned int b24 = w3_load24_lane(
            reinterpret_cast<const unsigned int*>(codes_row + (size_t)g * 96u), widx, sh);
        const int base = g * 256 + tid * 8;
        const float4 xv0 = *reinterpret_cast<const float4*>(x_row + base);
        const float4 xv1 = *reinterpret_cast<const float4*>(x_row + base + 4);
        acc += w3_dot8(
            w3_scale_u32(h, shift), b24,
            xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w);
    }

    acc = w3_wave_sum(acc);
    if (tid == 0) {
        if (row < mi) y_gate[out_base + row] = acc;
        else          y_up[out_base + (row - mi)] = acc;
    }
}

// ── 3. Nine-path fused MoE activation + down + combine (`down_k = 512`, `k_top = 8`, `RPB = 16`) ─────────────

template <bool BF16RT>
static __device__ __forceinline__ void w3_ninepath_d4_impl(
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
    __shared__ float lane_part[8 * RPB * 33];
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
#define W3_HBFLY(v, pat, str) do { \
        float _p = __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (pat))); \
        if (lane & (str)) (v) = _p - (v); else (v) = (v) + _p; \
    } while (0)
#define W3_HBFLY4(pat, str) \
    W3_HBFLY(v0, pat, str); W3_HBFLY(v1, pat, str); W3_HBFLY(v2, pat, str); W3_HBFLY(v3, pat, str)
            W3_HBFLY4(0x041F, 1);
            W3_HBFLY4(0x081F, 2);
            W3_HBFLY4(0x101F, 4);
            W3_HBFLY4(0x201F, 8);
            W3_HBFLY4(0x401F, 16);
#undef W3_HBFLY4
#undef W3_HBFLY
            const float scale = 0.0883883476f;
            float r0 = __fmul_rn(__fmul_rn(v0, scale), sg2[0]);
            float r1 = __fmul_rn(__fmul_rn(v1, scale), sg2[1]);
            float r2 = __fmul_rn(__fmul_rn(v2, scale), sg2[2]);
            float r3 = __fmul_rn(__fmul_rn(v3, scale), sg2[3]);
            xs[g][0] = BF16RT ? w3_bf16_rt(r0) : r0;
            xs[g][1] = BF16RT ? w3_bf16_rt(r1) : r1;
            xs[g][2] = BF16RT ? w3_bf16_rt(r2) : r2;
            xs[g][3] = BF16RT ? w3_bf16_rt(r3) : r3;
        }
    }

    const int expert_id = __builtin_amdgcn_readfirstlane(topk_indices[warp]);
    const bool expert_valid = (unsigned)expert_id < (unsigned)n_experts;
    const unsigned char* __restrict__ A = expert_valid
        ? w3_uniform_ptr(reinterpret_cast<const unsigned char*>(expert_ptrs[expert_id]))
        : nullptr;
    const size_t codes_plane_bytes = (size_t)down_m * 192u;
    const int bit_pos = lane * 12;
    const int widx = bit_pos >> 5;
    const int sh = bit_pos & 31;
    const int r0 = blockIdx.x * RPB;
    float* __restrict__ lp = lane_part + (warp * RPB) * 33;

    #pragma unroll 4
    for (int r = 0; r < RPB; r++) {
        float acc = 0.0f;
        if (expert_valid) {
            const int row = r0 + r;
            const unsigned char* codes_row = A + (size_t)row * 192u;
            const uint2 sc_pair = *reinterpret_cast<const uint2*>(A + codes_plane_bytes + (size_t)row * 8u);
            const float sc[4] = {
                __half2float(__ushort_as_half((unsigned short)(sc_pair.x & 0xFFFFu))),
                __half2float(__ushort_as_half((unsigned short)(sc_pair.x >> 16))),
                __half2float(__ushort_as_half((unsigned short)(sc_pair.y & 0xFFFFu))),
                __half2float(__ushort_as_half((unsigned short)(sc_pair.y >> 16))),
            };
            const unsigned int b0 = w3_load12_lane(reinterpret_cast<const unsigned int*>(codes_row + 0),   widx, sh);
            const unsigned int b1 = w3_load12_lane(reinterpret_cast<const unsigned int*>(codes_row + 48),  widx, sh);
            const unsigned int b2 = w3_load12_lane(reinterpret_cast<const unsigned int*>(codes_row + 96),  widx, sh);
            const unsigned int b3 = w3_load12_lane(reinterpret_cast<const unsigned int*>(codes_row + 144), widx, sh);
            const unsigned int bs[4] = {b0, b1, b2, b3};
            #pragma unroll
            for (int g = 0; g < 4; g++) {
                const float scale = sc[g];
                const float sc2 = 2.0f * scale;
                const float zp = -7.0f * scale;
                const unsigned int b12 = bs[g];
                const float d0f = __fmaf_rn(sc2, (float)(b12 & 7u), zp);
                const float d1f = __fmaf_rn(sc2, (float)((b12 >> 3) & 7u), zp);
                const float d2f = __fmaf_rn(sc2, (float)((b12 >> 6) & 7u), zp);
                const float d3f = __fmaf_rn(sc2, (float)((b12 >> 9) & 7u), zp);
                float s = __fmul_rn(d1f, xs[g][1]);
                s = __fmaf_rn(d0f, xs[g][0], s);
                s = __fmaf_rn(d2f, xs[g][2], s);
                s = __fmaf_rn(d3f, xs[g][3], s);
                acc += s;
            }
        }
        lp[r * 33 + lane] = acc;
    }
    __syncthreads();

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
        const float sum = (s3[0] + s3[2]) + (s3[1] + s3[3]);
        (&part[0][0])[t] = BF16RT ? w3_bf16_rt(sum) : sum;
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
extern "C" __global__ void gemv_w3g128_moe_ninepath_d4_gfx1201(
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
    w3_ninepath_d4_impl<false>(
        expert_ptrs, topk_indices, topk_weights, gate, up, signs1, signs2, out,
        down_m, down_k, n_experts);
}

__launch_bounds__(256, 4)
extern "C" __global__ void gemv_w3g128_moe_ninepath_d4_bf16rt_gfx1201(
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
    w3_ninepath_d4_impl<true>(
        expert_ptrs, topk_indices, topk_weights, gate, up, signs1, signs2, out,
        down_m, down_k, n_experts);
}

// ── 4. Expanded batched down GEMV (`grid (M, K_TOP, N)`, `block 32`) ─────────────────────────────────────────

__launch_bounds__(32, 16)
extern "C" __global__ void gemv_w3g128_moe_down_top10_indexed_batched_expanded_gfx1201(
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
        w3_uniform_ptr(reinterpret_cast<const unsigned char*>(expert_ptrs[expert_id]));
    const float* __restrict__ x_row = x_expanded + (long long)slot * K;
    const int n_groups = K >> 7;
    const size_t row_code_bytes = (size_t)n_groups * 48u;
    const size_t codes_plane_bytes = (size_t)M * row_code_bytes;
    const unsigned char* __restrict__ codes_row = A + (size_t)row * row_code_bytes;
    const unsigned short* __restrict__ scales_row =
        reinterpret_cast<const unsigned short*>(A + codes_plane_bytes + (size_t)row * (size_t)n_groups * 2u);

    const int bit_pos = lane * 12;
    const int widx = bit_pos >> 5;
    const int sh = bit_pos & 31;

    float acc = 0.0f;
    for (int g = 0; g < n_groups; g++) {
        const float scale = __half2float(__ushort_as_half(scales_row[g]));
        const float sc2 = 2.0f * scale;
        const float zp = -7.0f * scale;
        const unsigned int b12 = w3_load12_lane(
            reinterpret_cast<const unsigned int*>(codes_row + (size_t)g * 48u), widx, sh);
        const float4 xv = *reinterpret_cast<const float4*>(x_row + g * 128 + lane * 4);
        const float d0f = __fmaf_rn(sc2, (float)(b12 & 7u), zp);
        const float d1f = __fmaf_rn(sc2, (float)((b12 >> 3) & 7u), zp);
        const float d2f = __fmaf_rn(sc2, (float)((b12 >> 6) & 7u), zp);
        const float d3f = __fmaf_rn(sc2, (float)((b12 >> 9) & 7u), zp);
        float s = __fmul_rn(d1f, xv.y);
        s = __fmaf_rn(d0f, xv.x, s);
        s = __fmaf_rn(d2f, xv.z, s);
        s = __fmaf_rn(d3f, xv.w, s);
        acc += s;
    }

    acc = w3_wave_sum(acc);
    if (lane == 0) y_expanded[(long long)slot * M + row] = acc;
}
