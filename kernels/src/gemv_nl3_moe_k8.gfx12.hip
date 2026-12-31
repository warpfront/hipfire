// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.
//
// Single-row & batched MoE GEMV kernels for 3.375 bpw non-linear Gaussian Lloyd-Max 3-bit G=16
// (`NL3G256` qt=68 gate/up + `NL3G128` qt=69 down; 54 B/128 weights planar layout):
//   Plane 1: [codes:     M * (K/128) * 48 B]  (packed 3-bit codes, identical to W3)
//   Plane 2: [sub_u4:    M * (K/128) *  4 B]  (8 x u4 sub-scales per 128 weights, G=16, (nib+1)/16)
//   Plane 3: [super_f16: M * (K/128) *  2 B]  (1 x f16 super-scale per 128 weights)
//
// Dequantized value in rotated FWHT basis:
//   `w = (D_f16 / (16.0 * 125.0)) * ((nib_s + 1) as f32) * NL3_I8[c]`
// where `NL3_I8[8] = {-125, -78, -44, -14, +14, +44, +78, +125}`.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

static constexpr float NL3_INV_NORM = 1.0f / (16.0f * 125.0f);

static __device__ __forceinline__ float nl3_lut(unsigned int c) {
    // 1-cycle RDNA4 v_perm_b32 LUT (zero .rodata / flat-memory access):
    //   lo (bytes 0..3): -125 (0x83), -78 (0xB2), -44 (0xD4), -14 (0xF2)
    //   hi (bytes 4..7):  +14 (0x0E), +44 (0x2C), +78 (0x4E), +125 (0x7D)
    const unsigned int b = __builtin_amdgcn_perm(0x7D4E2C0Eu, 0xF2D4B283u, c & 7u);
    return (float)(int)(signed char)(b & 0xFFu);
}

static __device__ __forceinline__ float nl3_bf16_rt(float v) {
    if (!isfinite(v)) return v;
    const unsigned int u = __float_as_uint(v);
    return __uint_as_float((u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u);
}

static __device__ __forceinline__ const unsigned char* nl3_uniform_ptr(const unsigned char* p) {
    const unsigned long long v = (unsigned long long)p;
    const unsigned int lo = __builtin_amdgcn_readfirstlane((unsigned int)v);
    const unsigned int hi = __builtin_amdgcn_readfirstlane((unsigned int)(v >> 32));
    return (const unsigned char*)(((unsigned long long)hi << 32) | lo);
}

static __device__ __forceinline__ float nl3_f16_u32(unsigned int h, int shift) {
    return __half2float(__ushort_as_half((unsigned short)((h >> shift) & 0xFFFFu)));
}

static __device__ __forceinline__ unsigned int nl3_load24_lane(
    const unsigned int* __restrict__ grp_u32,
    int widx,
    int sh
) {
    const unsigned int lo = grp_u32[widx];
    if (sh <= 8) return lo >> sh;
    const unsigned int hi = grp_u32[widx + 1];
    return (lo >> sh) | (hi << (32 - sh));
}

static __device__ __forceinline__ unsigned int nl3_load12_lane(
    const unsigned int* __restrict__ grp_u32,
    int widx,
    int sh
) {
    const unsigned int lo = grp_u32[widx];
    if (sh <= 20) return lo >> sh;
    const unsigned int hi = grp_u32[widx + 1];
    return (lo >> sh) | (hi << (32 - sh));
}

static __device__ __forceinline__ float nl3_dot8(
    float sc, unsigned int b24,
    float x0, float x1, float x2, float x3, float x4, float x5, float x6, float x7
) {
    float e = __fmul_rn(nl3_lut(b24), x0);
    e = __fmaf_rn(nl3_lut(b24 >> 3),  x1, e);
    e = __fmaf_rn(nl3_lut(b24 >> 6),  x2, e);
    e = __fmaf_rn(nl3_lut(b24 >> 9),  x3, e);
    e = __fmaf_rn(nl3_lut(b24 >> 12), x4, e);
    e = __fmaf_rn(nl3_lut(b24 >> 15), x5, e);
    e = __fmaf_rn(nl3_lut(b24 >> 18), x6, e);
    e = __fmaf_rn(nl3_lut(b24 >> 21), x7, e);
    return __fmul_rn(sc, e);
}

static __device__ __forceinline__ float nl3_wave_sum(float v) {
    v += __shfl_down(v, 16, 32);
    v += __shfl_down(v, 8, 32);
    v += __shfl_down(v, 4, 32);
    v += __shfl_down(v, 2, 32);
    v += __shfl_down(v, 1, 32);
    return v;
}

// ── 1. Single-row indexed gate/up (`rows = 1`, `k_top = 8`, 1 wave/CTA) ───────────────────────

template <bool BF16RT>
static __device__ __forceinline__ void nl3_gate_up_k8_indexed_impl(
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
        nl3_uniform_ptr(reinterpret_cast<const unsigned char*>(expert_ptrs[expert_id]));
    const int groups_per_row = K / 256;
    const size_t row_code_bytes  = (size_t)groups_per_row * 96u;
    const size_t row_sub_bytes   = (size_t)groups_per_row * 8u;
    const size_t row_super_bytes = (size_t)groups_per_row * 4u;
    const size_t codes_plane_bytes = (size_t)M * row_code_bytes;
    const size_t sub_plane_bytes   = (size_t)M * row_sub_bytes;

    const unsigned char* __restrict__ gate_codes  = A + (size_t)row * row_code_bytes;
    const unsigned char* __restrict__ up_codes    = A + (size_t)(row + mi) * row_code_bytes;
    const unsigned char* __restrict__ gate_subs   = A + codes_plane_bytes + (size_t)row * row_sub_bytes;
    const unsigned char* __restrict__ up_subs     = A + codes_plane_bytes + (size_t)(row + mi) * row_sub_bytes;
    const unsigned char* __restrict__ gate_supers = A + codes_plane_bytes + sub_plane_bytes + (size_t)row * row_super_bytes;
    const unsigned char* __restrict__ up_supers   = A + codes_plane_bytes + sub_plane_bytes + (size_t)(row + mi) * row_super_bytes;

    const int widx = (tid * 3) >> 2;
    const int sh = ((tid * 3) & 3) * 8;
    const int sup_shift = (tid < 16) ? 0 : 16;
    const int sub_hi = (tid >= 16) ? 1 : 0;
    const int sg_shift = ((tid & 15) >> 1) * 4;

    float gacc0 = 0.0f, gacc1 = 0.0f, gacc2 = 0.0f, gacc3 = 0.0f;
    float uacc0 = 0.0f, uacc1 = 0.0f, uacc2 = 0.0f, uacc3 = 0.0f;
    const int quads = groups_per_row >> 2;
    const int tail = groups_per_row & 3;
    for (int q = 0; q < quads; q++) {
        const int g = q << 2;
        const uint4 gh = *reinterpret_cast<const uint4*>(gate_supers + (size_t)g * 4u);
        const uint4 uh = *reinterpret_cast<const uint4*>(up_supers   + (size_t)g * 4u);
        const uint4 gs01 = *reinterpret_cast<const uint4*>(gate_subs + (size_t)g * 8u);
        const uint4 gs23 = *reinterpret_cast<const uint4*>(gate_subs + (size_t)(g + 2) * 8u);
        const uint4 us01 = *reinterpret_cast<const uint4*>(up_subs   + (size_t)g * 8u);
        const uint4 us23 = *reinterpret_cast<const uint4*>(up_subs   + (size_t)(g + 2) * 8u);

        const unsigned int gb0 = nl3_load24_lane(reinterpret_cast<const unsigned int*>(gate_codes + (size_t)(g + 0) * 96u), widx, sh);
        const unsigned int ub0 = nl3_load24_lane(reinterpret_cast<const unsigned int*>(up_codes   + (size_t)(g + 0) * 96u), widx, sh);
        const unsigned int gb1 = nl3_load24_lane(reinterpret_cast<const unsigned int*>(gate_codes + (size_t)(g + 1) * 96u), widx, sh);
        const unsigned int ub1 = nl3_load24_lane(reinterpret_cast<const unsigned int*>(up_codes   + (size_t)(g + 1) * 96u), widx, sh);
        const unsigned int gb2 = nl3_load24_lane(reinterpret_cast<const unsigned int*>(gate_codes + (size_t)(g + 2) * 96u), widx, sh);
        const unsigned int ub2 = nl3_load24_lane(reinterpret_cast<const unsigned int*>(up_codes   + (size_t)(g + 2) * 96u), widx, sh);
        const unsigned int gb3 = nl3_load24_lane(reinterpret_cast<const unsigned int*>(gate_codes + (size_t)(g + 3) * 96u), widx, sh);
        const unsigned int ub3 = nl3_load24_lane(reinterpret_cast<const unsigned int*>(up_codes   + (size_t)(g + 3) * 96u), widx, sh);

        const int base0 = g * 256 + tid * 8;
        const float4 x0a = *reinterpret_cast<const float4*>(x + base0);
        const float4 x0b = *reinterpret_cast<const float4*>(x + base0 + 4);
        const float4 x1a = *reinterpret_cast<const float4*>(x + base0 + 256);
        const float4 x1b = *reinterpret_cast<const float4*>(x + base0 + 260);
        const float4 x2a = *reinterpret_cast<const float4*>(x + base0 + 512);
        const float4 x2b = *reinterpret_cast<const float4*>(x + base0 + 516);
        const float4 x3a = *reinterpret_cast<const float4*>(x + base0 + 768);
        const float4 x3b = *reinterpret_cast<const float4*>(x + base0 + 772);

        const float gsc0 = nl3_f16_u32(gh.x, sup_shift) * (float)((((sub_hi ? gs01.y : gs01.x) >> sg_shift) & 15u) + 1u) * NL3_INV_NORM;
        const float usc0 = nl3_f16_u32(uh.x, sup_shift) * (float)((((sub_hi ? us01.y : us01.x) >> sg_shift) & 15u) + 1u) * NL3_INV_NORM;
        const float gsc1 = nl3_f16_u32(gh.y, sup_shift) * (float)((((sub_hi ? gs01.w : gs01.z) >> sg_shift) & 15u) + 1u) * NL3_INV_NORM;
        const float usc1 = nl3_f16_u32(uh.y, sup_shift) * (float)((((sub_hi ? us01.w : us01.z) >> sg_shift) & 15u) + 1u) * NL3_INV_NORM;
        const float gsc2 = nl3_f16_u32(gh.z, sup_shift) * (float)((((sub_hi ? gs23.y : gs23.x) >> sg_shift) & 15u) + 1u) * NL3_INV_NORM;
        const float usc2 = nl3_f16_u32(uh.z, sup_shift) * (float)((((sub_hi ? us23.y : us23.x) >> sg_shift) & 15u) + 1u) * NL3_INV_NORM;
        const float gsc3 = nl3_f16_u32(gh.w, sup_shift) * (float)((((sub_hi ? gs23.w : gs23.z) >> sg_shift) & 15u) + 1u) * NL3_INV_NORM;
        const float usc3 = nl3_f16_u32(uh.w, sup_shift) * (float)((((sub_hi ? us23.w : us23.z) >> sg_shift) & 15u) + 1u) * NL3_INV_NORM;

        gacc0 += nl3_dot8(gsc0, gb0, x0a.x, x0a.y, x0a.z, x0a.w, x0b.x, x0b.y, x0b.z, x0b.w);
        uacc0 += nl3_dot8(usc0, ub0, x0a.x, x0a.y, x0a.z, x0a.w, x0b.x, x0b.y, x0b.z, x0b.w);
        gacc1 += nl3_dot8(gsc1, gb1, x1a.x, x1a.y, x1a.z, x1a.w, x1b.x, x1b.y, x1b.z, x1b.w);
        uacc1 += nl3_dot8(usc1, ub1, x1a.x, x1a.y, x1a.z, x1a.w, x1b.x, x1b.y, x1b.z, x1b.w);
        gacc2 += nl3_dot8(gsc2, gb2, x2a.x, x2a.y, x2a.z, x2a.w, x2b.x, x2b.y, x2b.z, x2b.w);
        uacc2 += nl3_dot8(usc2, ub2, x2a.x, x2a.y, x2a.z, x2a.w, x2b.x, x2b.y, x2b.z, x2b.w);
        gacc3 += nl3_dot8(gsc3, gb3, x3a.x, x3a.y, x3a.z, x3a.w, x3b.x, x3b.y, x3b.z, x3b.w);
        uacc3 += nl3_dot8(usc3, ub3, x3a.x, x3a.y, x3a.z, x3a.w, x3b.x, x3b.y, x3b.z, x3b.w);
    }
    float gacc = (gacc0 + gacc1) + (gacc2 + gacc3);
    float uacc = (uacc0 + uacc1) + (uacc2 + uacc3);
    for (int t = 0; t < tail; t++) {
        const int g = (quads << 2) + t;
        const int base = g * 256 + tid * 8;
        const float4 xv0 = *reinterpret_cast<const float4*>(x + base);
        const float4 xv1 = *reinterpret_cast<const float4*>(x + base + 4);
        const unsigned int gh = *reinterpret_cast<const unsigned int*>(gate_supers + (size_t)g * 4u);
        const unsigned int uh = *reinterpret_cast<const unsigned int*>(up_supers   + (size_t)g * 4u);
        const uint2 gsub2 = *reinterpret_cast<const uint2*>(gate_subs + (size_t)g * 8u);
        const uint2 usub2 = *reinterpret_cast<const uint2*>(up_subs   + (size_t)g * 8u);
        const unsigned int gsub = sub_hi ? gsub2.y : gsub2.x;
        const unsigned int usub = sub_hi ? usub2.y : usub2.x;
        const float gsc = nl3_f16_u32(gh, sup_shift) * (float)(((gsub >> sg_shift) & 15u) + 1u) * NL3_INV_NORM;
        const float usc = nl3_f16_u32(uh, sup_shift) * (float)(((usub >> sg_shift) & 15u) + 1u) * NL3_INV_NORM;
        const unsigned int gb = nl3_load24_lane(reinterpret_cast<const unsigned int*>(gate_codes + (size_t)g * 96u), widx, sh);
        const unsigned int ub = nl3_load24_lane(reinterpret_cast<const unsigned int*>(up_codes   + (size_t)g * 96u), widx, sh);
        gacc += nl3_dot8(gsc, gb, xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w);
        uacc += nl3_dot8(usc, ub, xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w);
    }

    gacc = nl3_wave_sum(gacc);
    uacc = nl3_wave_sum(uacc);
    if (tid == 0) {
        y_gate[krank * mi + row] = BF16RT ? nl3_bf16_rt(gacc) : gacc;
        y_up[krank * mi + row]   = BF16RT ? nl3_bf16_rt(uacc) : uacc;
    }
}

__launch_bounds__(32, 8)
extern "C" __global__ void gemv_nl3g256_moe_gate_up_k8_indexed_gfx1201(
    const unsigned long long* __restrict__ expert_ptrs,
    const int* __restrict__ topk_indices,
    const float* __restrict__ x,
    float* __restrict__ y_gate,
    float* __restrict__ y_up,
    int M, int K, int n_experts
) {
    nl3_gate_up_k8_indexed_impl<false>(expert_ptrs, topk_indices, x, y_gate, y_up, M, K, n_experts);
}

__launch_bounds__(32, 8)
extern "C" __global__ void gemv_nl3g256_moe_gate_up_k8_indexed_bf16rt_gfx1201(
    const unsigned long long* __restrict__ expert_ptrs,
    const int* __restrict__ topk_indices,
    const float* __restrict__ x,
    float* __restrict__ y_gate,
    float* __restrict__ y_up,
    int M, int K, int n_experts
) {
    nl3_gate_up_k8_indexed_impl<true>(expert_ptrs, topk_indices, x, y_gate, y_up, M, K, n_experts);
}

// ── 2. N-batched indexed gate/up (`grid (M, K_TOP, N)`, `block 32`) ───────────────────────────

__launch_bounds__(32, 16)
extern "C" __global__ void gemv_nl3g256_moe_gate_up_k8_indexed_batched_gfx1201(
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
        nl3_uniform_ptr(reinterpret_cast<const unsigned char*>(expert_ptrs[expert_id]));
    const float* __restrict__ x_row = x + (long long)bid * K;
    const int groups_per_row = K / 256;
    const size_t row_code_bytes  = (size_t)groups_per_row * 96u;
    const size_t row_sub_bytes   = (size_t)groups_per_row * 8u;
    const size_t row_super_bytes = (size_t)groups_per_row * 4u;
    const size_t codes_plane_bytes = (size_t)M * row_code_bytes;
    const size_t sub_plane_bytes   = (size_t)M * row_sub_bytes;

    const unsigned char* __restrict__ codes_row  = A + (size_t)row * row_code_bytes;
    const unsigned char* __restrict__ subs_row   = A + codes_plane_bytes + (size_t)row * row_sub_bytes;
    const unsigned char* __restrict__ supers_row = A + codes_plane_bytes + sub_plane_bytes + (size_t)row * row_super_bytes;

    const int widx = (tid * 3) >> 2;
    const int sh = ((tid * 3) & 3) * 8;
    const int sup_shift = (tid < 16) ? 0 : 16;
    const int sub_hi = (tid >= 16) ? 1 : 0;
    const int sg_shift = ((tid & 15) >> 1) * 4;

    float acc = 0.0f;
    for (int g = 0; g < groups_per_row; g++) {
        const unsigned int h = *reinterpret_cast<const unsigned int*>(supers_row + (size_t)g * 4u);
        const uint2 sub2 = *reinterpret_cast<const uint2*>(subs_row + (size_t)g * 8u);
        const unsigned int sub = sub_hi ? sub2.y : sub2.x;
        const float sc = nl3_f16_u32(h, sup_shift) * (float)(((sub >> sg_shift) & 15u) + 1u) * NL3_INV_NORM;
        const unsigned int b24 = nl3_load24_lane(
            reinterpret_cast<const unsigned int*>(codes_row + (size_t)g * 96u), widx, sh);
        const int base = g * 256 + tid * 8;
        const float4 xv0 = *reinterpret_cast<const float4*>(x_row + base);
        const float4 xv1 = *reinterpret_cast<const float4*>(x_row + base + 4);
        acc += nl3_dot8(sc, b24, xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w);
    }

    acc = nl3_wave_sum(acc);
    if (tid == 0) {
        if (row < mi) y_gate[out_base + row] = acc;
        else          y_up[out_base + (row - mi)] = acc;
    }
}

// ── 3. Nine-path fused MoE activation + down + combine (`down_k = 512`, `k_top = 8`, `RPB = 16`) ──

template <bool BF16RT>
static __device__ __forceinline__ void nl3_ninepath_d4_impl(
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
#define NL3_HBFLY(v, pat, str) do { \
        float _p = __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (pat))); \
        if (lane & (str)) (v) = _p - (v); else (v) = (v) + _p; \
    } while (0)
#define NL3_HBFLY4(pat, str) \
    NL3_HBFLY(v0, pat, str); NL3_HBFLY(v1, pat, str); NL3_HBFLY(v2, pat, str); NL3_HBFLY(v3, pat, str)
            NL3_HBFLY4(0x041F, 1);
            NL3_HBFLY4(0x081F, 2);
            NL3_HBFLY4(0x101F, 4);
            NL3_HBFLY4(0x201F, 8);
            NL3_HBFLY4(0x401F, 16);
#undef NL3_HBFLY4
#undef NL3_HBFLY
            const float scale = 0.0883883476f;
            float r0 = __fmul_rn(__fmul_rn(v0, scale), sg2[0]);
            float r1 = __fmul_rn(__fmul_rn(v1, scale), sg2[1]);
            float r2 = __fmul_rn(__fmul_rn(v2, scale), sg2[2]);
            float r3 = __fmul_rn(__fmul_rn(v3, scale), sg2[3]);
            xs[g][0] = BF16RT ? nl3_bf16_rt(r0) : r0;
            xs[g][1] = BF16RT ? nl3_bf16_rt(r1) : r1;
            xs[g][2] = BF16RT ? nl3_bf16_rt(r2) : r2;
            xs[g][3] = BF16RT ? nl3_bf16_rt(r3) : r3;
        }
    }

    const int expert_id = __builtin_amdgcn_readfirstlane(topk_indices[warp]);
    const bool expert_valid = (unsigned)expert_id < (unsigned)n_experts;
    const unsigned char* __restrict__ A = expert_valid
        ? nl3_uniform_ptr(reinterpret_cast<const unsigned char*>(expert_ptrs[expert_id]))
        : nullptr;
    const size_t codes_plane_bytes = (size_t)down_m * 192u;
    const size_t sub_plane_bytes   = (size_t)down_m * 16u;
    const int bit_pos = lane * 12;
    const int widx = bit_pos >> 5;
    const int sh = bit_pos & 31;
    const int sg_shift = (lane >> 2) * 4;
    const int r0 = blockIdx.x * RPB;
    float* __restrict__ lp = lane_part + (warp * RPB) * 33;

    #pragma unroll 4
    for (int r = 0; r < RPB; r++) {
        float acc = 0.0f;
        if (expert_valid) {
            const int row = r0 + r;
            const unsigned char* codes_row = A + (size_t)row * 192u;
            const uint4 sub4 = *reinterpret_cast<const uint4*>(A + codes_plane_bytes + (size_t)row * 16u);
            const uint2 sc_pair = *reinterpret_cast<const uint2*>(A + codes_plane_bytes + sub_plane_bytes + (size_t)row * 8u);
            const unsigned int subs[4] = {sub4.x, sub4.y, sub4.z, sub4.w};
            const float sc[4] = {
                __half2float(__ushort_as_half((unsigned short)(sc_pair.x & 0xFFFFu))),
                __half2float(__ushort_as_half((unsigned short)(sc_pair.x >> 16))),
                __half2float(__ushort_as_half((unsigned short)(sc_pair.y & 0xFFFFu))),
                __half2float(__ushort_as_half((unsigned short)(sc_pair.y >> 16))),
            };
            const unsigned int b0 = nl3_load12_lane(reinterpret_cast<const unsigned int*>(codes_row + 0),   widx, sh);
            const unsigned int b1 = nl3_load12_lane(reinterpret_cast<const unsigned int*>(codes_row + 48),  widx, sh);
            const unsigned int b2 = nl3_load12_lane(reinterpret_cast<const unsigned int*>(codes_row + 96),  widx, sh);
            const unsigned int b3 = nl3_load12_lane(reinterpret_cast<const unsigned int*>(codes_row + 144), widx, sh);
            const unsigned int bs[4] = {b0, b1, b2, b3};
            #pragma unroll
            for (int g = 0; g < 4; g++) {
                const float scale = sc[g] * (float)(((subs[g] >> sg_shift) & 15u) + 1u) * NL3_INV_NORM;
                const unsigned int b12 = bs[g];
                float s = __fmul_rn(nl3_lut(b12), xs[g][0]);
                s = __fmaf_rn(nl3_lut(b12 >> 3), xs[g][1], s);
                s = __fmaf_rn(nl3_lut(b12 >> 6), xs[g][2], s);
                s = __fmaf_rn(nl3_lut(b12 >> 9), xs[g][3], s);
                acc = __fmaf_rn(scale, s, acc);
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
        (&part[0][0])[t] = BF16RT ? nl3_bf16_rt(sum) : sum;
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
extern "C" __global__ void gemv_nl3g128_moe_ninepath_d4_gfx1201(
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
    nl3_ninepath_d4_impl<false>(
        expert_ptrs, topk_indices, topk_weights, gate, up, signs1, signs2, out,
        down_m, down_k, n_experts);
}

__launch_bounds__(256, 4)
extern "C" __global__ void gemv_nl3g128_moe_ninepath_d4_bf16rt_gfx1201(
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
    nl3_ninepath_d4_impl<true>(
        expert_ptrs, topk_indices, topk_weights, gate, up, signs1, signs2, out,
        down_m, down_k, n_experts);
}

// ── 4. Expanded batched down GEMV (`grid (M, K_TOP, N)`, `block 32`) ──────────────────────────

__launch_bounds__(32, 16)
extern "C" __global__ void gemv_nl3g128_moe_down_top10_indexed_batched_expanded_gfx1201(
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
        nl3_uniform_ptr(reinterpret_cast<const unsigned char*>(expert_ptrs[expert_id]));
    const float* __restrict__ x_row = x_expanded + (long long)slot * K;
    const int n_groups = K >> 7;
    const size_t row_code_bytes  = (size_t)n_groups * 48u;
    const size_t row_sub_bytes   = (size_t)n_groups * 4u;
    const size_t codes_plane_bytes = (size_t)M * row_code_bytes;
    const size_t sub_plane_bytes   = (size_t)M * row_sub_bytes;

    const unsigned char* __restrict__ codes_row  = A + (size_t)row * row_code_bytes;
    const unsigned int* __restrict__ subs_row    =
        reinterpret_cast<const unsigned int*>(A + codes_plane_bytes + (size_t)row * row_sub_bytes);
    const unsigned short* __restrict__ supers_row =
        reinterpret_cast<const unsigned short*>(A + codes_plane_bytes + sub_plane_bytes + (size_t)row * (size_t)n_groups * 2u);

    const int bit_pos = lane * 12;
    const int widx = bit_pos >> 5;
    const int sh = bit_pos & 31;
    const int sg_shift = (lane >> 2) * 4;

    float acc = 0.0f;
    for (int g = 0; g < n_groups; g++) {
        const float scale = __half2float(__ushort_as_half(supers_row[g]))
            * (float)(((subs_row[g] >> sg_shift) & 15u) + 1u) * NL3_INV_NORM;
        const unsigned int b12 = nl3_load12_lane(
            reinterpret_cast<const unsigned int*>(codes_row + (size_t)g * 48u), widx, sh);
        const float4 xv = *reinterpret_cast<const float4*>(x_row + g * 128 + lane * 4);
        float s = __fmul_rn(nl3_lut(b12), xv.x);
        s = __fmaf_rn(nl3_lut(b12 >> 3), xv.y, s);
        s = __fmaf_rn(nl3_lut(b12 >> 6), xv.z, s);
        s = __fmaf_rn(nl3_lut(b12 >> 9), xv.w, s);
        acc = __fmaf_rn(scale, s, acc);
    }

    acc = nl3_wave_sum(acc);
    if (lane == 0) y_expanded[(long long)slot * M + row] = acc;
}
