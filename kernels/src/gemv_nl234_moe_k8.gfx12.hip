// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.
//
// Per-expert 3-tier mixed NL2/NL3/NL4 (`NL234G256` qt=74 gate/up + `NL234G128` qt=75 down)
// MoE GEMV kernels for gfx1201. Each expert pointer in `expert_ptrs[e]` is >=256-byte aligned
// with bits [1:0] tagging the codec for that expert:
//   (expert_ptrs[e] & 3ULL) == 0 => NL3 (3.375 bpw, 54 B/128 weights, G=16 u4_shift)
//   (expert_ptrs[e] & 3ULL) == 1 => NL4 (4.375 bpw, 70 B/128 weights, G=16 u4_shift)
//   (expert_ptrs[e] & 3ULL) == 2 => NL2 (2.375 bpw, 38 B/128 weights, G=16 u4_shift)
// Because `expert_id` is readfirstlane-uniform per 32-lane wave, branching on `tag` has zero
// intra-wave divergence and zero extra kernel arguments.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

static constexpr float NL234_NL2_INV_NORM = 1.0f / (16.0f * 127.0f);
static constexpr float NL234_NL3_INV_NORM = 1.0f / (16.0f * 125.0f);
static constexpr float NL234_NL4_INV_NORM = 1.0f / (16.0f * 127.0f);

static __device__ __forceinline__ float nl234_lut2(unsigned int c) {
    const unsigned int b = __builtin_amdgcn_perm(0u, 0x7F26DA81u, c & 3u);
    return (float)(int)(signed char)(b & 0xFFu);
}

static __device__ __forceinline__ float nl234_lut3(unsigned int c) {
    const unsigned int b = __builtin_amdgcn_perm(0x7D4E2C0Eu, 0xF2D4B283u, c & 7u);
    return (float)(int)(signed char)(b & 0xFFu);
}

static __device__ __forceinline__ float nl234_lut4(unsigned int c) {
    const unsigned int mag = __builtin_amdgcn_perm(0x7F604B3Au, 0x2C1F1206u, c & 7u) & 0xFFu;
    const float f = (float)(int)mag;
    return (c & 8u) ? -f : f;
}

static __device__ __forceinline__ float nl234_bf16_rt(float v) {
    if (!isfinite(v)) return v;
    const unsigned int u = __float_as_uint(v);
    return __uint_as_float((u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u);
}

static __device__ __forceinline__ unsigned long long nl234_uniform_u64(unsigned long long v) {
    const unsigned int lo = __builtin_amdgcn_readfirstlane((unsigned int)v);
    const unsigned int hi = __builtin_amdgcn_readfirstlane((unsigned int)(v >> 32));
    return ((unsigned long long)hi << 32) | lo;
}

static __device__ __forceinline__ float nl234_f16_u32(unsigned int h, int shift) {
    return __half2float(__ushort_as_half((unsigned short)((h >> shift) & 0xFFFFu)));
}

static __device__ __forceinline__ unsigned int nl234_load24_lane(
    const unsigned int* __restrict__ grp_u32, int widx, int sh
) {
    const unsigned int lo = grp_u32[widx];
    if (sh <= 8) return lo >> sh;
    const unsigned int hi = grp_u32[widx + 1];
    return (lo >> sh) | (hi << (32 - sh));
}

static __device__ __forceinline__ unsigned int nl234_load12_lane(
    const unsigned int* __restrict__ grp_u32, int widx, int sh
) {
    const unsigned int lo = grp_u32[widx];
    if (sh <= 20) return lo >> sh;
    const unsigned int hi = grp_u32[widx + 1];
    return (lo >> sh) | (hi << (32 - sh));
}

static __device__ __forceinline__ float nl234_dot8_nl2(
    float sc, unsigned int pk16,
    float x0, float x1, float x2, float x3, float x4, float x5, float x6, float x7
) {
    float e = __fmul_rn(nl234_lut2(pk16), x0);
    e = __fmaf_rn(nl234_lut2(pk16 >> 2),  x1, e);
    e = __fmaf_rn(nl234_lut2(pk16 >> 4),  x2, e);
    e = __fmaf_rn(nl234_lut2(pk16 >> 6),  x3, e);
    e = __fmaf_rn(nl234_lut2(pk16 >> 8),  x4, e);
    e = __fmaf_rn(nl234_lut2(pk16 >> 10), x5, e);
    e = __fmaf_rn(nl234_lut2(pk16 >> 12), x6, e);
    e = __fmaf_rn(nl234_lut2(pk16 >> 14), x7, e);
    return __fmul_rn(sc, e);
}

static __device__ __forceinline__ float nl234_dot8_nl3(
    float sc, unsigned int b24,
    float x0, float x1, float x2, float x3, float x4, float x5, float x6, float x7
) {
    float e = __fmul_rn(nl234_lut3(b24), x0);
    e = __fmaf_rn(nl234_lut3(b24 >> 3),  x1, e);
    e = __fmaf_rn(nl234_lut3(b24 >> 6),  x2, e);
    e = __fmaf_rn(nl234_lut3(b24 >> 9),  x3, e);
    e = __fmaf_rn(nl234_lut3(b24 >> 12), x4, e);
    e = __fmaf_rn(nl234_lut3(b24 >> 15), x5, e);
    e = __fmaf_rn(nl234_lut3(b24 >> 18), x6, e);
    e = __fmaf_rn(nl234_lut3(b24 >> 21), x7, e);
    return __fmul_rn(sc, e);
}

static __device__ __forceinline__ float nl234_dot8_nl4(
    float sc, unsigned int pk,
    float x0, float x1, float x2, float x3, float x4, float x5, float x6, float x7
) {
    float e = __fmul_rn(nl234_lut4(pk), x0);
    e = __fmaf_rn(nl234_lut4(pk >> 4),  x1, e);
    e = __fmaf_rn(nl234_lut4(pk >> 8),  x2, e);
    e = __fmaf_rn(nl234_lut4(pk >> 12), x3, e);
    e = __fmaf_rn(nl234_lut4(pk >> 16), x4, e);
    e = __fmaf_rn(nl234_lut4(pk >> 20), x5, e);
    e = __fmaf_rn(nl234_lut4(pk >> 24), x6, e);
    e = __fmaf_rn(nl234_lut4(pk >> 28), x7, e);
    return __fmul_rn(sc, e);
}

static __device__ __forceinline__ float nl234_wave_sum(float v) {
    v += __shfl_down(v, 16, 32);
    v += __shfl_down(v, 8, 32);
    v += __shfl_down(v, 4, 32);
    v += __shfl_down(v, 2, 32);
    v += __shfl_down(v, 1, 32);
    return v;
}

// ── 1. Single-row indexed gate/up (`rows = 1`, `k_top = 8`, 1 wave/CTA) ───────────────────────

template <bool BF16RT>
static __device__ __forceinline__ void nl234_gate_up_k8_indexed_impl(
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

    const unsigned long long raw_ptr = nl234_uniform_u64(expert_ptrs[expert_id]);
    const unsigned int tag = (unsigned int)(raw_ptr & 3ULL);
    const unsigned char* __restrict__ A = reinterpret_cast<const unsigned char*>(raw_ptr & ~3ULL);

    const int groups_per_row = K / 256;
    const int sup_shift = (tid < 16) ? 0 : 16;
    const int sub_hi = (tid >= 16) ? 1 : 0;
    const int sg_shift = ((tid & 15) >> 1) * 4;

    float gacc = 0.0f, uacc = 0.0f;

    if (tag == 1u) {
        // NL4 (70 B/128)
        const size_t row_code_bytes  = (size_t)groups_per_row * 128u;
        const size_t row_sub_bytes   = (size_t)groups_per_row * 8u;
        const size_t row_super_bytes = (size_t)groups_per_row * 4u;
        const size_t codes_plane_bytes = (size_t)M * row_code_bytes;
        const size_t sub_plane_bytes   = (size_t)M * row_sub_bytes;

        const unsigned int* __restrict__ gate_codes   = reinterpret_cast<const unsigned int*>(A + (size_t)row * row_code_bytes);
        const unsigned int* __restrict__ up_codes     = reinterpret_cast<const unsigned int*>(A + (size_t)(row + mi) * row_code_bytes);
        const unsigned char* __restrict__ gate_subs   = A + codes_plane_bytes + (size_t)row * row_sub_bytes;
        const unsigned char* __restrict__ up_subs     = A + codes_plane_bytes + (size_t)(row + mi) * row_sub_bytes;
        const unsigned char* __restrict__ gate_supers = A + codes_plane_bytes + sub_plane_bytes + (size_t)row * row_super_bytes;
        const unsigned char* __restrict__ up_supers   = A + codes_plane_bytes + sub_plane_bytes + (size_t)(row + mi) * row_super_bytes;

        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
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

            const unsigned int gpk0 = gate_codes[(size_t)(g + 0) * 32u + tid];
            const unsigned int upk0 = up_codes[(size_t)(g + 0) * 32u + tid];
            const unsigned int gpk1 = gate_codes[(size_t)(g + 1) * 32u + tid];
            const unsigned int upk1 = up_codes[(size_t)(g + 1) * 32u + tid];
            const unsigned int gpk2 = gate_codes[(size_t)(g + 2) * 32u + tid];
            const unsigned int upk2 = up_codes[(size_t)(g + 2) * 32u + tid];
            const unsigned int gpk3 = gate_codes[(size_t)(g + 3) * 32u + tid];
            const unsigned int upk3 = up_codes[(size_t)(g + 3) * 32u + tid];

            const int base0 = g * 256 + tid * 8;
            const float4 x0a = *reinterpret_cast<const float4*>(x + base0);
            const float4 x0b = *reinterpret_cast<const float4*>(x + base0 + 4);
            const float4 x1a = *reinterpret_cast<const float4*>(x + base0 + 256);
            const float4 x1b = *reinterpret_cast<const float4*>(x + base0 + 260);
            const float4 x2a = *reinterpret_cast<const float4*>(x + base0 + 512);
            const float4 x2b = *reinterpret_cast<const float4*>(x + base0 + 516);
            const float4 x3a = *reinterpret_cast<const float4*>(x + base0 + 768);
            const float4 x3b = *reinterpret_cast<const float4*>(x + base0 + 772);

            const float gsc0 = nl234_f16_u32(gh.x, sup_shift) * (float)((((sub_hi ? gs01.y : gs01.x) >> sg_shift) & 15u) + 1u) * NL234_NL4_INV_NORM;
            const float usc0 = nl234_f16_u32(uh.x, sup_shift) * (float)((((sub_hi ? us01.y : us01.x) >> sg_shift) & 15u) + 1u) * NL234_NL4_INV_NORM;
            const float gsc1 = nl234_f16_u32(gh.y, sup_shift) * (float)((((sub_hi ? gs01.w : gs01.z) >> sg_shift) & 15u) + 1u) * NL234_NL4_INV_NORM;
            const float usc1 = nl234_f16_u32(uh.y, sup_shift) * (float)((((sub_hi ? us01.w : us01.z) >> sg_shift) & 15u) + 1u) * NL234_NL4_INV_NORM;
            const float gsc2 = nl234_f16_u32(gh.z, sup_shift) * (float)((((sub_hi ? gs23.y : gs23.x) >> sg_shift) & 15u) + 1u) * NL234_NL4_INV_NORM;
            const float usc2 = nl234_f16_u32(uh.z, sup_shift) * (float)((((sub_hi ? us23.y : us23.x) >> sg_shift) & 15u) + 1u) * NL234_NL4_INV_NORM;
            const float gsc3 = nl234_f16_u32(gh.w, sup_shift) * (float)((((sub_hi ? gs23.w : gs23.z) >> sg_shift) & 15u) + 1u) * NL234_NL4_INV_NORM;
            const float usc3 = nl234_f16_u32(uh.w, sup_shift) * (float)((((sub_hi ? us23.w : us23.z) >> sg_shift) & 15u) + 1u) * NL234_NL4_INV_NORM;

            g0 += nl234_dot8_nl4(gsc0, gpk0, x0a.x, x0a.y, x0a.z, x0a.w, x0b.x, x0b.y, x0b.z, x0b.w);
            u0 += nl234_dot8_nl4(usc0, upk0, x0a.x, x0a.y, x0a.z, x0a.w, x0b.x, x0b.y, x0b.z, x0b.w);
            g1 += nl234_dot8_nl4(gsc1, gpk1, x1a.x, x1a.y, x1a.z, x1a.w, x1b.x, x1b.y, x1b.z, x1b.w);
            u1 += nl234_dot8_nl4(usc1, upk1, x1a.x, x1a.y, x1a.z, x1a.w, x1b.x, x1b.y, x1b.z, x1b.w);
            g2 += nl234_dot8_nl4(gsc2, gpk2, x2a.x, x2a.y, x2a.z, x2a.w, x2b.x, x2b.y, x2b.z, x2b.w);
            u2 += nl234_dot8_nl4(usc2, upk2, x2a.x, x2a.y, x2a.z, x2a.w, x2b.x, x2b.y, x2b.z, x2b.w);
            g3 += nl234_dot8_nl4(gsc3, gpk3, x3a.x, x3a.y, x3a.z, x3a.w, x3b.x, x3b.y, x3b.z, x3b.w);
            u3 += nl234_dot8_nl4(usc3, upk3, x3a.x, x3a.y, x3a.z, x3a.w, x3b.x, x3b.y, x3b.z, x3b.w);
        }
        gacc = (g0 + g1) + (g2 + g3);
        uacc = (u0 + u1) + (u2 + u3);
        for (int t = 0; t < tail; t++) {
            const int g = (quads << 2) + t;
            const int base = g * 256 + tid * 8;
            const float4 xv0 = *reinterpret_cast<const float4*>(x + base);
            const float4 xv1 = *reinterpret_cast<const float4*>(x + base + 4);
            const unsigned int gh = *reinterpret_cast<const unsigned int*>(gate_supers + (size_t)g * 4u);
            const unsigned int uh = *reinterpret_cast<const unsigned int*>(up_supers   + (size_t)g * 4u);
            const uint2 gsub2 = *reinterpret_cast<const uint2*>(gate_subs + (size_t)g * 8u);
            const uint2 usub2 = *reinterpret_cast<const uint2*>(up_subs   + (size_t)g * 8u);
            const float gsc = nl234_f16_u32(gh, sup_shift) * (float)((((sub_hi ? gsub2.y : gsub2.x) >> sg_shift) & 15u) + 1u) * NL234_NL4_INV_NORM;
            const float usc = nl234_f16_u32(uh, sup_shift) * (float)((((sub_hi ? usub2.y : usub2.x) >> sg_shift) & 15u) + 1u) * NL234_NL4_INV_NORM;
            gacc += nl234_dot8_nl4(gsc, gate_codes[(size_t)g * 32u + tid], xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w);
            uacc += nl234_dot8_nl4(usc, up_codes[(size_t)g * 32u + tid],   xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w);
        }
    } else if (tag == 2u) {
        // NL2 (38 B/128: 64 code bytes per 256 weights = 1 u16 per lane)
        const size_t row_code_bytes  = (size_t)groups_per_row * 64u;
        const size_t row_sub_bytes   = (size_t)groups_per_row * 8u;
        const size_t row_super_bytes = (size_t)groups_per_row * 4u;
        const size_t codes_plane_bytes = (size_t)M * row_code_bytes;
        const size_t sub_plane_bytes   = (size_t)M * row_sub_bytes;

        const unsigned short* __restrict__ gate_codes = reinterpret_cast<const unsigned short*>(A + (size_t)row * row_code_bytes);
        const unsigned short* __restrict__ up_codes   = reinterpret_cast<const unsigned short*>(A + (size_t)(row + mi) * row_code_bytes);
        const unsigned char* __restrict__ gate_subs   = A + codes_plane_bytes + (size_t)row * row_sub_bytes;
        const unsigned char* __restrict__ up_subs     = A + codes_plane_bytes + (size_t)(row + mi) * row_sub_bytes;
        const unsigned char* __restrict__ gate_supers = A + codes_plane_bytes + sub_plane_bytes + (size_t)row * row_super_bytes;
        const unsigned char* __restrict__ up_supers   = A + codes_plane_bytes + sub_plane_bytes + (size_t)(row + mi) * row_super_bytes;

        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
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

            const unsigned int gpk0 = (unsigned int)gate_codes[(size_t)(g + 0) * 32u + tid];
            const unsigned int upk0 = (unsigned int)up_codes[(size_t)(g + 0) * 32u + tid];
            const unsigned int gpk1 = (unsigned int)gate_codes[(size_t)(g + 1) * 32u + tid];
            const unsigned int upk1 = (unsigned int)up_codes[(size_t)(g + 1) * 32u + tid];
            const unsigned int gpk2 = (unsigned int)gate_codes[(size_t)(g + 2) * 32u + tid];
            const unsigned int upk2 = (unsigned int)up_codes[(size_t)(g + 2) * 32u + tid];
            const unsigned int gpk3 = (unsigned int)gate_codes[(size_t)(g + 3) * 32u + tid];
            const unsigned int upk3 = (unsigned int)up_codes[(size_t)(g + 3) * 32u + tid];

            const int base0 = g * 256 + tid * 8;
            const float4 x0a = *reinterpret_cast<const float4*>(x + base0);
            const float4 x0b = *reinterpret_cast<const float4*>(x + base0 + 4);
            const float4 x1a = *reinterpret_cast<const float4*>(x + base0 + 256);
            const float4 x1b = *reinterpret_cast<const float4*>(x + base0 + 260);
            const float4 x2a = *reinterpret_cast<const float4*>(x + base0 + 512);
            const float4 x2b = *reinterpret_cast<const float4*>(x + base0 + 516);
            const float4 x3a = *reinterpret_cast<const float4*>(x + base0 + 768);
            const float4 x3b = *reinterpret_cast<const float4*>(x + base0 + 772);

            const float gsc0 = nl234_f16_u32(gh.x, sup_shift) * (float)((((sub_hi ? gs01.y : gs01.x) >> sg_shift) & 15u) + 1u) * NL234_NL2_INV_NORM;
            const float usc0 = nl234_f16_u32(uh.x, sup_shift) * (float)((((sub_hi ? us01.y : us01.x) >> sg_shift) & 15u) + 1u) * NL234_NL2_INV_NORM;
            const float gsc1 = nl234_f16_u32(gh.y, sup_shift) * (float)((((sub_hi ? gs01.w : gs01.z) >> sg_shift) & 15u) + 1u) * NL234_NL2_INV_NORM;
            const float usc1 = nl234_f16_u32(uh.y, sup_shift) * (float)((((sub_hi ? us01.w : us01.z) >> sg_shift) & 15u) + 1u) * NL234_NL2_INV_NORM;
            const float gsc2 = nl234_f16_u32(gh.z, sup_shift) * (float)((((sub_hi ? gs23.y : gs23.x) >> sg_shift) & 15u) + 1u) * NL234_NL2_INV_NORM;
            const float usc2 = nl234_f16_u32(uh.z, sup_shift) * (float)((((sub_hi ? us23.y : us23.x) >> sg_shift) & 15u) + 1u) * NL234_NL2_INV_NORM;
            const float gsc3 = nl234_f16_u32(gh.w, sup_shift) * (float)((((sub_hi ? gs23.w : gs23.z) >> sg_shift) & 15u) + 1u) * NL234_NL2_INV_NORM;
            const float usc3 = nl234_f16_u32(uh.w, sup_shift) * (float)((((sub_hi ? us23.w : us23.z) >> sg_shift) & 15u) + 1u) * NL234_NL2_INV_NORM;

            g0 += nl234_dot8_nl2(gsc0, gpk0, x0a.x, x0a.y, x0a.z, x0a.w, x0b.x, x0b.y, x0b.z, x0b.w);
            u0 += nl234_dot8_nl2(usc0, upk0, x0a.x, x0a.y, x0a.z, x0a.w, x0b.x, x0b.y, x0b.z, x0b.w);
            g1 += nl234_dot8_nl2(gsc1, gpk1, x1a.x, x1a.y, x1a.z, x1a.w, x1b.x, x1b.y, x1b.z, x1b.w);
            u1 += nl234_dot8_nl2(usc1, upk1, x1a.x, x1a.y, x1a.z, x1a.w, x1b.x, x1b.y, x1b.z, x1b.w);
            g2 += nl234_dot8_nl2(gsc2, gpk2, x2a.x, x2a.y, x2a.z, x2a.w, x2b.x, x2b.y, x2b.z, x2b.w);
            u2 += nl234_dot8_nl2(usc2, upk2, x2a.x, x2a.y, x2a.z, x2a.w, x2b.x, x2b.y, x2b.z, x2b.w);
            g3 += nl234_dot8_nl2(gsc3, gpk3, x3a.x, x3a.y, x3a.z, x3a.w, x3b.x, x3b.y, x3b.z, x3b.w);
            u3 += nl234_dot8_nl2(usc3, upk3, x3a.x, x3a.y, x3a.z, x3a.w, x3b.x, x3b.y, x3b.z, x3b.w);
        }
        gacc = (g0 + g1) + (g2 + g3);
        uacc = (u0 + u1) + (u2 + u3);
        for (int t = 0; t < tail; t++) {
            const int g = (quads << 2) + t;
            const int base = g * 256 + tid * 8;
            const float4 xv0 = *reinterpret_cast<const float4*>(x + base);
            const float4 xv1 = *reinterpret_cast<const float4*>(x + base + 4);
            const unsigned int gh = *reinterpret_cast<const unsigned int*>(gate_supers + (size_t)g * 4u);
            const unsigned int uh = *reinterpret_cast<const unsigned int*>(up_supers   + (size_t)g * 4u);
            const uint2 gsub2 = *reinterpret_cast<const uint2*>(gate_subs + (size_t)g * 8u);
            const uint2 usub2 = *reinterpret_cast<const uint2*>(up_subs   + (size_t)g * 8u);
            const float gsc = nl234_f16_u32(gh, sup_shift) * (float)((((sub_hi ? gsub2.y : gsub2.x) >> sg_shift) & 15u) + 1u) * NL234_NL2_INV_NORM;
            const float usc = nl234_f16_u32(uh, sup_shift) * (float)((((sub_hi ? usub2.y : usub2.x) >> sg_shift) & 15u) + 1u) * NL234_NL2_INV_NORM;
            gacc += nl234_dot8_nl2(gsc, (unsigned int)gate_codes[(size_t)g * 32u + tid], xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w);
            uacc += nl234_dot8_nl2(usc, (unsigned int)up_codes[(size_t)g * 32u + tid],   xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w);
        }
    } else {
        // NL3 (54 B/128)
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
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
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

            const unsigned int gb0 = nl234_load24_lane(reinterpret_cast<const unsigned int*>(gate_codes + (size_t)(g + 0) * 96u), widx, sh);
            const unsigned int ub0 = nl234_load24_lane(reinterpret_cast<const unsigned int*>(up_codes   + (size_t)(g + 0) * 96u), widx, sh);
            const unsigned int gb1 = nl234_load24_lane(reinterpret_cast<const unsigned int*>(gate_codes + (size_t)(g + 1) * 96u), widx, sh);
            const unsigned int ub1 = nl234_load24_lane(reinterpret_cast<const unsigned int*>(up_codes   + (size_t)(g + 1) * 96u), widx, sh);
            const unsigned int gb2 = nl234_load24_lane(reinterpret_cast<const unsigned int*>(gate_codes + (size_t)(g + 2) * 96u), widx, sh);
            const unsigned int ub2 = nl234_load24_lane(reinterpret_cast<const unsigned int*>(up_codes   + (size_t)(g + 2) * 96u), widx, sh);
            const unsigned int gb3 = nl234_load24_lane(reinterpret_cast<const unsigned int*>(gate_codes + (size_t)(g + 3) * 96u), widx, sh);
            const unsigned int ub3 = nl234_load24_lane(reinterpret_cast<const unsigned int*>(up_codes   + (size_t)(g + 3) * 96u), widx, sh);

            const int base0 = g * 256 + tid * 8;
            const float4 x0a = *reinterpret_cast<const float4*>(x + base0);
            const float4 x0b = *reinterpret_cast<const float4*>(x + base0 + 4);
            const float4 x1a = *reinterpret_cast<const float4*>(x + base0 + 256);
            const float4 x1b = *reinterpret_cast<const float4*>(x + base0 + 260);
            const float4 x2a = *reinterpret_cast<const float4*>(x + base0 + 512);
            const float4 x2b = *reinterpret_cast<const float4*>(x + base0 + 516);
            const float4 x3a = *reinterpret_cast<const float4*>(x + base0 + 768);
            const float4 x3b = *reinterpret_cast<const float4*>(x + base0 + 772);

            const float gsc0 = nl234_f16_u32(gh.x, sup_shift) * (float)((((sub_hi ? gs01.y : gs01.x) >> sg_shift) & 15u) + 1u) * NL234_NL3_INV_NORM;
            const float usc0 = nl234_f16_u32(uh.x, sup_shift) * (float)((((sub_hi ? us01.y : us01.x) >> sg_shift) & 15u) + 1u) * NL234_NL3_INV_NORM;
            const float gsc1 = nl234_f16_u32(gh.y, sup_shift) * (float)((((sub_hi ? gs01.w : gs01.z) >> sg_shift) & 15u) + 1u) * NL234_NL3_INV_NORM;
            const float usc1 = nl234_f16_u32(uh.y, sup_shift) * (float)((((sub_hi ? us01.w : us01.z) >> sg_shift) & 15u) + 1u) * NL234_NL3_INV_NORM;
            const float gsc2 = nl234_f16_u32(gh.z, sup_shift) * (float)((((sub_hi ? gs23.y : gs23.x) >> sg_shift) & 15u) + 1u) * NL234_NL3_INV_NORM;
            const float usc2 = nl234_f16_u32(uh.z, sup_shift) * (float)((((sub_hi ? us23.y : us23.x) >> sg_shift) & 15u) + 1u) * NL234_NL3_INV_NORM;
            const float gsc3 = nl234_f16_u32(gh.w, sup_shift) * (float)((((sub_hi ? gs23.w : gs23.z) >> sg_shift) & 15u) + 1u) * NL234_NL3_INV_NORM;
            const float usc3 = nl234_f16_u32(uh.w, sup_shift) * (float)((((sub_hi ? us23.w : us23.z) >> sg_shift) & 15u) + 1u) * NL234_NL3_INV_NORM;

            g0 += nl234_dot8_nl3(gsc0, gb0, x0a.x, x0a.y, x0a.z, x0a.w, x0b.x, x0b.y, x0b.z, x0b.w);
            u0 += nl234_dot8_nl3(usc0, ub0, x0a.x, x0a.y, x0a.z, x0a.w, x0b.x, x0b.y, x0b.z, x0b.w);
            g1 += nl234_dot8_nl3(gsc1, gb1, x1a.x, x1a.y, x1a.z, x1a.w, x1b.x, x1b.y, x1b.z, x1b.w);
            u1 += nl234_dot8_nl3(usc1, ub1, x1a.x, x1a.y, x1a.z, x1a.w, x1b.x, x1b.y, x1b.z, x1b.w);
            g2 += nl234_dot8_nl3(gsc2, gb2, x2a.x, x2a.y, x2a.z, x2a.w, x2b.x, x2b.y, x2b.z, x2b.w);
            u2 += nl234_dot8_nl3(usc2, ub2, x2a.x, x2a.y, x2a.z, x2a.w, x2b.x, x2b.y, x2b.z, x2b.w);
            g3 += nl234_dot8_nl3(gsc3, gb3, x3a.x, x3a.y, x3a.z, x3a.w, x3b.x, x3b.y, x3b.z, x3b.w);
            u3 += nl234_dot8_nl3(usc3, ub3, x3a.x, x3a.y, x3a.z, x3a.w, x3b.x, x3b.y, x3b.z, x3b.w);
        }
        gacc = (g0 + g1) + (g2 + g3);
        uacc = (u0 + u1) + (u2 + u3);
        for (int t = 0; t < tail; t++) {
            const int g = (quads << 2) + t;
            const int base = g * 256 + tid * 8;
            const float4 xv0 = *reinterpret_cast<const float4*>(x + base);
            const float4 xv1 = *reinterpret_cast<const float4*>(x + base + 4);
            const unsigned int gh = *reinterpret_cast<const unsigned int*>(gate_supers + (size_t)g * 4u);
            const unsigned int uh = *reinterpret_cast<const unsigned int*>(up_supers   + (size_t)g * 4u);
            const uint2 gsub2 = *reinterpret_cast<const uint2*>(gate_subs + (size_t)g * 8u);
            const uint2 usub2 = *reinterpret_cast<const uint2*>(up_subs   + (size_t)g * 8u);
            const float gsc = nl234_f16_u32(gh, sup_shift) * (float)((((sub_hi ? gsub2.y : gsub2.x) >> sg_shift) & 15u) + 1u) * NL234_NL3_INV_NORM;
            const float usc = nl234_f16_u32(uh, sup_shift) * (float)((((sub_hi ? usub2.y : usub2.x) >> sg_shift) & 15u) + 1u) * NL234_NL3_INV_NORM;
            const unsigned int gb = nl234_load24_lane(reinterpret_cast<const unsigned int*>(gate_codes + (size_t)g * 96u), widx, sh);
            const unsigned int ub = nl234_load24_lane(reinterpret_cast<const unsigned int*>(up_codes   + (size_t)g * 96u), widx, sh);
            gacc += nl234_dot8_nl3(gsc, gb, xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w);
            uacc += nl234_dot8_nl3(usc, ub, xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w);
        }
    }

    gacc = nl234_wave_sum(gacc);
    uacc = nl234_wave_sum(uacc);
    if (tid == 0) {
        y_gate[krank * mi + row] = BF16RT ? nl234_bf16_rt(gacc) : gacc;
        y_up[krank * mi + row]   = BF16RT ? nl234_bf16_rt(uacc) : uacc;
    }
}

__launch_bounds__(32, 8)
extern "C" __global__ void gemv_nl234g256_moe_gate_up_k8_indexed_gfx1201(
    const unsigned long long* __restrict__ expert_ptrs,
    const int* __restrict__ topk_indices,
    const float* __restrict__ x,
    float* __restrict__ y_gate,
    float* __restrict__ y_up,
    int M, int K, int n_experts
) {
    nl234_gate_up_k8_indexed_impl<false>(expert_ptrs, topk_indices, x, y_gate, y_up, M, K, n_experts);
}

__launch_bounds__(32, 8)
extern "C" __global__ void gemv_nl234g256_moe_gate_up_k8_indexed_bf16rt_gfx1201(
    const unsigned long long* __restrict__ expert_ptrs,
    const int* __restrict__ topk_indices,
    const float* __restrict__ x,
    float* __restrict__ y_gate,
    float* __restrict__ y_up,
    int M, int K, int n_experts
) {
    nl234_gate_up_k8_indexed_impl<true>(expert_ptrs, topk_indices, x, y_gate, y_up, M, K, n_experts);
}

// ── 2. N-batched indexed gate/up (`grid (M, K_TOP, N)`, `block 32`) ───────────────────────────

__launch_bounds__(32, 16)
extern "C" __global__ void gemv_nl234g256_moe_gate_up_k8_indexed_batched_gfx1201(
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

    const unsigned long long raw_ptr = nl234_uniform_u64(expert_ptrs[expert_id]);
    const unsigned int tag = (unsigned int)(raw_ptr & 3ULL);
    const unsigned char* __restrict__ A = reinterpret_cast<const unsigned char*>(raw_ptr & ~3ULL);
    const float* __restrict__ x_row = x + (long long)bid * K;
    const int groups_per_row = K / 256;
    const int sup_shift = (tid < 16) ? 0 : 16;
    const int sub_hi = (tid >= 16) ? 1 : 0;
    const int sg_shift = ((tid & 15) >> 1) * 4;

    float acc = 0.0f;
    const int quads = groups_per_row >> 2;
    const int tail = groups_per_row & 3;
    if (tag == 1u) {
        const size_t row_code_bytes  = (size_t)groups_per_row * 128u;
        const size_t row_sub_bytes   = (size_t)groups_per_row * 8u;
        const size_t row_super_bytes = (size_t)groups_per_row * 4u;
        const size_t codes_plane_bytes = (size_t)M * row_code_bytes;
        const size_t sub_plane_bytes   = (size_t)M * row_sub_bytes;

        const unsigned int* __restrict__ codes_row  = reinterpret_cast<const unsigned int*>(A + (size_t)row * row_code_bytes);
        const unsigned char* __restrict__ subs_row   = A + codes_plane_bytes + (size_t)row * row_sub_bytes;
        const unsigned char* __restrict__ supers_row = A + codes_plane_bytes + sub_plane_bytes + (size_t)row * row_super_bytes;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int q = 0; q < quads; q++) {
            const int g = q << 2;
            const uint4 h4 = *reinterpret_cast<const uint4*>(supers_row + (size_t)g * 4u);
            const uint4 s01 = *reinterpret_cast<const uint4*>(subs_row + (size_t)g * 8u);
            const uint4 s23 = *reinterpret_cast<const uint4*>(subs_row + (size_t)(g + 2) * 8u);
            const unsigned int pk0 = codes_row[(size_t)(g + 0) * 32u + tid];
            const unsigned int pk1 = codes_row[(size_t)(g + 1) * 32u + tid];
            const unsigned int pk2 = codes_row[(size_t)(g + 2) * 32u + tid];
            const unsigned int pk3 = codes_row[(size_t)(g + 3) * 32u + tid];
            const int base0 = g * 256 + tid * 8;
            const float4 x0a = *reinterpret_cast<const float4*>(x_row + base0);
            const float4 x0b = *reinterpret_cast<const float4*>(x_row + base0 + 4);
            const float4 x1a = *reinterpret_cast<const float4*>(x_row + base0 + 256);
            const float4 x1b = *reinterpret_cast<const float4*>(x_row + base0 + 260);
            const float4 x2a = *reinterpret_cast<const float4*>(x_row + base0 + 512);
            const float4 x2b = *reinterpret_cast<const float4*>(x_row + base0 + 516);
            const float4 x3a = *reinterpret_cast<const float4*>(x_row + base0 + 768);
            const float4 x3b = *reinterpret_cast<const float4*>(x_row + base0 + 772);
            const float sc0 = nl234_f16_u32(h4.x, sup_shift) * (float)((((sub_hi ? s01.y : s01.x) >> sg_shift) & 15u) + 1u) * NL234_NL4_INV_NORM;
            const float sc1 = nl234_f16_u32(h4.y, sup_shift) * (float)((((sub_hi ? s01.w : s01.z) >> sg_shift) & 15u) + 1u) * NL234_NL4_INV_NORM;
            const float sc2 = nl234_f16_u32(h4.z, sup_shift) * (float)((((sub_hi ? s23.y : s23.x) >> sg_shift) & 15u) + 1u) * NL234_NL4_INV_NORM;
            const float sc3 = nl234_f16_u32(h4.w, sup_shift) * (float)((((sub_hi ? s23.w : s23.z) >> sg_shift) & 15u) + 1u) * NL234_NL4_INV_NORM;
            a0 += nl234_dot8_nl4(sc0, pk0, x0a.x, x0a.y, x0a.z, x0a.w, x0b.x, x0b.y, x0b.z, x0b.w);
            a1 += nl234_dot8_nl4(sc1, pk1, x1a.x, x1a.y, x1a.z, x1a.w, x1b.x, x1b.y, x1b.z, x1b.w);
            a2 += nl234_dot8_nl4(sc2, pk2, x2a.x, x2a.y, x2a.z, x2a.w, x2b.x, x2b.y, x2b.z, x2b.w);
            a3 += nl234_dot8_nl4(sc3, pk3, x3a.x, x3a.y, x3a.z, x3a.w, x3b.x, x3b.y, x3b.z, x3b.w);
        }
        acc = (a0 + a1) + (a2 + a3);
        for (int t = 0; t < tail; t++) {
            const int g = (quads << 2) + t;
            const unsigned int h = *reinterpret_cast<const unsigned int*>(supers_row + (size_t)g * 4u);
            const uint2 sub2 = *reinterpret_cast<const uint2*>(subs_row + (size_t)g * 8u);
            const float sc = nl234_f16_u32(h, sup_shift) * (float)((((sub_hi ? sub2.y : sub2.x) >> sg_shift) & 15u) + 1u) * NL234_NL4_INV_NORM;
            const unsigned int pk = codes_row[(size_t)g * 32u + tid];
            const int base = g * 256 + tid * 8;
            const float4 xv0 = *reinterpret_cast<const float4*>(x_row + base);
            const float4 xv1 = *reinterpret_cast<const float4*>(x_row + base + 4);
            acc += nl234_dot8_nl4(sc, pk, xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w);
        }
    } else if (tag == 2u) {
        const size_t row_code_bytes  = (size_t)groups_per_row * 64u;
        const size_t row_sub_bytes   = (size_t)groups_per_row * 8u;
        const size_t row_super_bytes = (size_t)groups_per_row * 4u;
        const size_t codes_plane_bytes = (size_t)M * row_code_bytes;
        const size_t sub_plane_bytes   = (size_t)M * row_sub_bytes;

        const unsigned short* __restrict__ codes_row = reinterpret_cast<const unsigned short*>(A + (size_t)row * row_code_bytes);
        const unsigned char* __restrict__ subs_row   = A + codes_plane_bytes + (size_t)row * row_sub_bytes;
        const unsigned char* __restrict__ supers_row = A + codes_plane_bytes + sub_plane_bytes + (size_t)row * row_super_bytes;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int q = 0; q < quads; q++) {
            const int g = q << 2;
            const uint4 h4 = *reinterpret_cast<const uint4*>(supers_row + (size_t)g * 4u);
            const uint4 s01 = *reinterpret_cast<const uint4*>(subs_row + (size_t)g * 8u);
            const uint4 s23 = *reinterpret_cast<const uint4*>(subs_row + (size_t)(g + 2) * 8u);
            const unsigned int pk0 = (unsigned int)codes_row[(size_t)(g + 0) * 32u + tid];
            const unsigned int pk1 = (unsigned int)codes_row[(size_t)(g + 1) * 32u + tid];
            const unsigned int pk2 = (unsigned int)codes_row[(size_t)(g + 2) * 32u + tid];
            const unsigned int pk3 = (unsigned int)codes_row[(size_t)(g + 3) * 32u + tid];
            const int base0 = g * 256 + tid * 8;
            const float4 x0a = *reinterpret_cast<const float4*>(x_row + base0);
            const float4 x0b = *reinterpret_cast<const float4*>(x_row + base0 + 4);
            const float4 x1a = *reinterpret_cast<const float4*>(x_row + base0 + 256);
            const float4 x1b = *reinterpret_cast<const float4*>(x_row + base0 + 260);
            const float4 x2a = *reinterpret_cast<const float4*>(x_row + base0 + 512);
            const float4 x2b = *reinterpret_cast<const float4*>(x_row + base0 + 516);
            const float4 x3a = *reinterpret_cast<const float4*>(x_row + base0 + 768);
            const float4 x3b = *reinterpret_cast<const float4*>(x_row + base0 + 772);
            const float sc0 = nl234_f16_u32(h4.x, sup_shift) * (float)((((sub_hi ? s01.y : s01.x) >> sg_shift) & 15u) + 1u) * NL234_NL2_INV_NORM;
            const float sc1 = nl234_f16_u32(h4.y, sup_shift) * (float)((((sub_hi ? s01.w : s01.z) >> sg_shift) & 15u) + 1u) * NL234_NL2_INV_NORM;
            const float sc2 = nl234_f16_u32(h4.z, sup_shift) * (float)((((sub_hi ? s23.y : s23.x) >> sg_shift) & 15u) + 1u) * NL234_NL2_INV_NORM;
            const float sc3 = nl234_f16_u32(h4.w, sup_shift) * (float)((((sub_hi ? s23.w : s23.z) >> sg_shift) & 15u) + 1u) * NL234_NL2_INV_NORM;
            a0 += nl234_dot8_nl2(sc0, pk0, x0a.x, x0a.y, x0a.z, x0a.w, x0b.x, x0b.y, x0b.z, x0b.w);
            a1 += nl234_dot8_nl2(sc1, pk1, x1a.x, x1a.y, x1a.z, x1a.w, x1b.x, x1b.y, x1b.z, x1b.w);
            a2 += nl234_dot8_nl2(sc2, pk2, x2a.x, x2a.y, x2a.z, x2a.w, x2b.x, x2b.y, x2b.z, x2b.w);
            a3 += nl234_dot8_nl2(sc3, pk3, x3a.x, x3a.y, x3a.z, x3a.w, x3b.x, x3b.y, x3b.z, x3b.w);
        }
        acc = (a0 + a1) + (a2 + a3);
        for (int t = 0; t < tail; t++) {
            const int g = (quads << 2) + t;
            const unsigned int h = *reinterpret_cast<const unsigned int*>(supers_row + (size_t)g * 4u);
            const uint2 sub2 = *reinterpret_cast<const uint2*>(subs_row + (size_t)g * 8u);
            const float sc = nl234_f16_u32(h, sup_shift) * (float)((((sub_hi ? sub2.y : sub2.x) >> sg_shift) & 15u) + 1u) * NL234_NL2_INV_NORM;
            const unsigned int pk16 = (unsigned int)codes_row[(size_t)g * 32u + tid];
            const int base = g * 256 + tid * 8;
            const float4 xv0 = *reinterpret_cast<const float4*>(x_row + base);
            const float4 xv1 = *reinterpret_cast<const float4*>(x_row + base + 4);
            acc += nl234_dot8_nl2(sc, pk16, xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w);
        }
    } else {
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

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int q = 0; q < quads; q++) {
            const int g = q << 2;
            const uint4 h4 = *reinterpret_cast<const uint4*>(supers_row + (size_t)g * 4u);
            const uint4 s01 = *reinterpret_cast<const uint4*>(subs_row + (size_t)g * 8u);
            const uint4 s23 = *reinterpret_cast<const uint4*>(subs_row + (size_t)(g + 2) * 8u);
            const unsigned int b0 = nl234_load24_lane(reinterpret_cast<const unsigned int*>(codes_row + (size_t)(g + 0) * 96u), widx, sh);
            const unsigned int b1 = nl234_load24_lane(reinterpret_cast<const unsigned int*>(codes_row + (size_t)(g + 1) * 96u), widx, sh);
            const unsigned int b2 = nl234_load24_lane(reinterpret_cast<const unsigned int*>(codes_row + (size_t)(g + 2) * 96u), widx, sh);
            const unsigned int b3 = nl234_load24_lane(reinterpret_cast<const unsigned int*>(codes_row + (size_t)(g + 3) * 96u), widx, sh);
            const int base0 = g * 256 + tid * 8;
            const float4 x0a = *reinterpret_cast<const float4*>(x_row + base0);
            const float4 x0b = *reinterpret_cast<const float4*>(x_row + base0 + 4);
            const float4 x1a = *reinterpret_cast<const float4*>(x_row + base0 + 256);
            const float4 x1b = *reinterpret_cast<const float4*>(x_row + base0 + 260);
            const float4 x2a = *reinterpret_cast<const float4*>(x_row + base0 + 512);
            const float4 x2b = *reinterpret_cast<const float4*>(x_row + base0 + 516);
            const float4 x3a = *reinterpret_cast<const float4*>(x_row + base0 + 768);
            const float4 x3b = *reinterpret_cast<const float4*>(x_row + base0 + 772);
            const float sc0 = nl234_f16_u32(h4.x, sup_shift) * (float)((((sub_hi ? s01.y : s01.x) >> sg_shift) & 15u) + 1u) * NL234_NL3_INV_NORM;
            const float sc1 = nl234_f16_u32(h4.y, sup_shift) * (float)((((sub_hi ? s01.w : s01.z) >> sg_shift) & 15u) + 1u) * NL234_NL3_INV_NORM;
            const float sc2 = nl234_f16_u32(h4.z, sup_shift) * (float)((((sub_hi ? s23.y : s23.x) >> sg_shift) & 15u) + 1u) * NL234_NL3_INV_NORM;
            const float sc3 = nl234_f16_u32(h4.w, sup_shift) * (float)((((sub_hi ? s23.w : s23.z) >> sg_shift) & 15u) + 1u) * NL234_NL3_INV_NORM;
            a0 += nl234_dot8_nl3(sc0, b0, x0a.x, x0a.y, x0a.z, x0a.w, x0b.x, x0b.y, x0b.z, x0b.w);
            a1 += nl234_dot8_nl3(sc1, b1, x1a.x, x1a.y, x1a.z, x1a.w, x1b.x, x1b.y, x1b.z, x1b.w);
            a2 += nl234_dot8_nl3(sc2, b2, x2a.x, x2a.y, x2a.z, x2a.w, x2b.x, x2b.y, x2b.z, x2b.w);
            a3 += nl234_dot8_nl3(sc3, b3, x3a.x, x3a.y, x3a.z, x3a.w, x3b.x, x3b.y, x3b.z, x3b.w);
        }
        acc = (a0 + a1) + (a2 + a3);
        for (int t = 0; t < tail; t++) {
            const int g = (quads << 2) + t;
            const unsigned int h = *reinterpret_cast<const unsigned int*>(supers_row + (size_t)g * 4u);
            const uint2 sub2 = *reinterpret_cast<const uint2*>(subs_row + (size_t)g * 8u);
            const float sc = nl234_f16_u32(h, sup_shift) * (float)((((sub_hi ? sub2.y : sub2.x) >> sg_shift) & 15u) + 1u) * NL234_NL3_INV_NORM;
            const unsigned int b24 = nl234_load24_lane(
                reinterpret_cast<const unsigned int*>(codes_row + (size_t)g * 96u), widx, sh);
            const int base = g * 256 + tid * 8;
            const float4 xv0 = *reinterpret_cast<const float4*>(x_row + base);
            const float4 xv1 = *reinterpret_cast<const float4*>(x_row + base + 4);
            acc += nl234_dot8_nl3(sc, b24, xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w);
        }
    }

    acc = nl234_wave_sum(acc);
    if (tid == 0) {
        if (row < mi) y_gate[out_base + row] = acc;
        else          y_up[out_base + (row - mi)] = acc;
    }
}

// ── 3. Nine-path fused MoE activation + down + combine (`down_k = 512`, `k_top = 8`, `RPB = 16`) ──

template <bool BF16RT>
static __device__ __forceinline__ void nl234_ninepath_d4_impl(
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
#define NL234_HBFLY(v, pat, str) do { \
        float _p = __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (pat))); \
        if (lane & (str)) (v) = _p - (v); else (v) = (v) + _p; \
    } while (0)
#define NL234_HBFLY4(pat, str) \
    NL234_HBFLY(v0, pat, str); NL234_HBFLY(v1, pat, str); NL234_HBFLY(v2, pat, str); NL234_HBFLY(v3, pat, str)
            NL234_HBFLY4(0x041F, 1);
            NL234_HBFLY4(0x081F, 2);
            NL234_HBFLY4(0x101F, 4);
            NL234_HBFLY4(0x201F, 8);
            NL234_HBFLY4(0x401F, 16);
#undef NL234_HBFLY4
#undef NL234_HBFLY
            const float scale = 0.0883883476f;
            float r0 = __fmul_rn(__fmul_rn(v0, scale), sg2[0]);
            float r1 = __fmul_rn(__fmul_rn(v1, scale), sg2[1]);
            float r2 = __fmul_rn(__fmul_rn(v2, scale), sg2[2]);
            float r3 = __fmul_rn(__fmul_rn(v3, scale), sg2[3]);
            xs[g][0] = BF16RT ? nl234_bf16_rt(r0) : r0;
            xs[g][1] = BF16RT ? nl234_bf16_rt(r1) : r1;
            xs[g][2] = BF16RT ? nl234_bf16_rt(r2) : r2;
            xs[g][3] = BF16RT ? nl234_bf16_rt(r3) : r3;
        }
    }

    const int expert_id = __builtin_amdgcn_readfirstlane(topk_indices[warp]);
    const bool expert_valid = (unsigned)expert_id < (unsigned)n_experts;
    const unsigned long long raw_ptr = expert_valid ? nl234_uniform_u64(expert_ptrs[expert_id]) : 0ULL;
    const unsigned int tag = (unsigned int)(raw_ptr & 3ULL);
    const unsigned char* __restrict__ A = reinterpret_cast<const unsigned char*>(raw_ptr & ~3ULL);
    const int sg_shift = (lane >> 2) * 4;
    const int r0 = blockIdx.x * RPB;
    float* __restrict__ lp = lane_part + (warp * RPB) * 33;

    if (tag == 1u) {
        const size_t codes_plane_bytes = (size_t)down_m * 256u;
        const size_t sub_plane_bytes   = (size_t)down_m * 16u;
        #pragma unroll 4
        for (int r = 0; r < RPB; r++) {
            float acc = 0.0f;
            if (expert_valid) {
                const int row = r0 + r;
                const unsigned short* codes_u16 = reinterpret_cast<const unsigned short*>(A + (size_t)row * 256u);
                const uint4 sub4 = *reinterpret_cast<const uint4*>(A + codes_plane_bytes + (size_t)row * 16u);
                const uint2 sc_pair = *reinterpret_cast<const uint2*>(A + codes_plane_bytes + sub_plane_bytes + (size_t)row * 8u);
                const unsigned int subs[4] = {sub4.x, sub4.y, sub4.z, sub4.w};
                const float sc[4] = {
                    __half2float(__ushort_as_half((unsigned short)(sc_pair.x & 0xFFFFu))),
                    __half2float(__ushort_as_half((unsigned short)(sc_pair.x >> 16))),
                    __half2float(__ushort_as_half((unsigned short)(sc_pair.y & 0xFFFFu))),
                    __half2float(__ushort_as_half((unsigned short)(sc_pair.y >> 16))),
                };
                #pragma unroll
                for (int g = 0; g < 4; g++) {
                    const float scale = sc[g] * (float)(((subs[g] >> sg_shift) & 15u) + 1u) * NL234_NL4_INV_NORM;
                    const unsigned int p16 = (unsigned int)codes_u16[g * 32 + lane];
                    float s = __fmul_rn(nl234_lut4(p16), xs[g][0]);
                    s = __fmaf_rn(nl234_lut4(p16 >> 4),  xs[g][1], s);
                    s = __fmaf_rn(nl234_lut4(p16 >> 8),  xs[g][2], s);
                    s = __fmaf_rn(nl234_lut4(p16 >> 12), xs[g][3], s);
                    acc = __fmaf_rn(scale, s, acc);
                }
            }
            lp[r * 33 + lane] = acc;
        }
    } else if (tag == 2u) {
        // NL2: 4 groups * 32 code bytes = 128 code bytes per row -> 1 byte per lane per group!
        const size_t codes_plane_bytes = (size_t)down_m * 128u;
        const size_t sub_plane_bytes   = (size_t)down_m * 16u;
        #pragma unroll 4
        for (int r = 0; r < RPB; r++) {
            float acc = 0.0f;
            if (expert_valid) {
                const int row = r0 + r;
                const unsigned char* codes_u8 = A + (size_t)row * 128u;
                const uint4 sub4 = *reinterpret_cast<const uint4*>(A + codes_plane_bytes + (size_t)row * 16u);
                const uint2 sc_pair = *reinterpret_cast<const uint2*>(A + codes_plane_bytes + sub_plane_bytes + (size_t)row * 8u);
                const unsigned int subs[4] = {sub4.x, sub4.y, sub4.z, sub4.w};
                const float sc[4] = {
                    __half2float(__ushort_as_half((unsigned short)(sc_pair.x & 0xFFFFu))),
                    __half2float(__ushort_as_half((unsigned short)(sc_pair.x >> 16))),
                    __half2float(__ushort_as_half((unsigned short)(sc_pair.y & 0xFFFFu))),
                    __half2float(__ushort_as_half((unsigned short)(sc_pair.y >> 16))),
                };
                #pragma unroll
                for (int g = 0; g < 4; g++) {
                    const float scale = sc[g] * (float)(((subs[g] >> sg_shift) & 15u) + 1u) * NL234_NL2_INV_NORM;
                    const unsigned int b8 = (unsigned int)codes_u8[g * 32 + lane];
                    float s = __fmul_rn(nl234_lut2(b8), xs[g][0]);
                    s = __fmaf_rn(nl234_lut2(b8 >> 2), xs[g][1], s);
                    s = __fmaf_rn(nl234_lut2(b8 >> 4), xs[g][2], s);
                    s = __fmaf_rn(nl234_lut2(b8 >> 6), xs[g][3], s);
                    acc = __fmaf_rn(scale, s, acc);
                }
            }
            lp[r * 33 + lane] = acc;
        }
    } else {
        const size_t codes_plane_bytes = (size_t)down_m * 192u;
        const size_t sub_plane_bytes   = (size_t)down_m * 16u;
        const int bit_pos = lane * 12;
        const int widx = bit_pos >> 5;
        const int sh = bit_pos & 31;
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
                const unsigned int bs[4] = {
                    nl234_load12_lane(reinterpret_cast<const unsigned int*>(codes_row + 0),   widx, sh),
                    nl234_load12_lane(reinterpret_cast<const unsigned int*>(codes_row + 48),  widx, sh),
                    nl234_load12_lane(reinterpret_cast<const unsigned int*>(codes_row + 96),  widx, sh),
                    nl234_load12_lane(reinterpret_cast<const unsigned int*>(codes_row + 144), widx, sh),
                };
                #pragma unroll
                for (int g = 0; g < 4; g++) {
                    const float scale = sc[g] * (float)(((subs[g] >> sg_shift) & 15u) + 1u) * NL234_NL3_INV_NORM;
                    const unsigned int b12 = bs[g];
                    float s = __fmul_rn(nl234_lut3(b12), xs[g][0]);
                    s = __fmaf_rn(nl234_lut3(b12 >> 3), xs[g][1], s);
                    s = __fmaf_rn(nl234_lut3(b12 >> 6), xs[g][2], s);
                    s = __fmaf_rn(nl234_lut3(b12 >> 9), xs[g][3], s);
                    acc = __fmaf_rn(scale, s, acc);
                }
            }
            lp[r * 33 + lane] = acc;
        }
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
        (&part[0][0])[t] = BF16RT ? nl234_bf16_rt(sum) : sum;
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
extern "C" __global__ void gemv_nl234g128_moe_ninepath_d4_gfx1201(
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
    nl234_ninepath_d4_impl<false>(
        expert_ptrs, topk_indices, topk_weights, gate, up, signs1, signs2, out,
        down_m, down_k, n_experts);
}

__launch_bounds__(256, 4)
extern "C" __global__ void gemv_nl234g128_moe_ninepath_d4_bf16rt_gfx1201(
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
    nl234_ninepath_d4_impl<true>(
        expert_ptrs, topk_indices, topk_weights, gate, up, signs1, signs2, out,
        down_m, down_k, n_experts);
}

// ── 4. Expanded batched down GEMV (`grid (M, K_TOP, N)`, `block 32`) ──────────────────────────

__launch_bounds__(32, 16)
extern "C" __global__ void gemv_nl234g128_moe_down_top10_indexed_batched_expanded_gfx1201(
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

    const unsigned long long raw_ptr = nl234_uniform_u64(expert_ptrs[expert_id]);
    const unsigned int tag = (unsigned int)(raw_ptr & 3ULL);
    const unsigned char* __restrict__ A = reinterpret_cast<const unsigned char*>(raw_ptr & ~3ULL);
    const float* __restrict__ x_row = x_expanded + (long long)slot * K;
    const int n_groups = K >> 7;
    const int sg_shift = (lane >> 2) * 4;

    float acc = 0.0f;
    if (tag == 1u) {
        const size_t row_code_bytes = (size_t)n_groups * 64u;
        const size_t row_sub_bytes  = (size_t)n_groups * 4u;
        const size_t codes_plane_bytes = (size_t)M * row_code_bytes;
        const size_t sub_plane_bytes   = (size_t)M * row_sub_bytes;

        const unsigned short* __restrict__ codes_u16 =
            reinterpret_cast<const unsigned short*>(A + (size_t)row * row_code_bytes);
        const unsigned int* __restrict__ subs_row =
            reinterpret_cast<const unsigned int*>(A + codes_plane_bytes + (size_t)row * row_sub_bytes);
        const unsigned short* __restrict__ supers_row =
            reinterpret_cast<const unsigned short*>(A + codes_plane_bytes + sub_plane_bytes + (size_t)row * (size_t)n_groups * 2u);

        for (int g = 0; g < n_groups; g++) {
            const float scale = __half2float(__ushort_as_half(supers_row[g]))
                * (float)(((subs_row[g] >> sg_shift) & 15u) + 1u) * NL234_NL4_INV_NORM;
            const unsigned int p16 = (unsigned int)codes_u16[(size_t)g * 32u + lane];
            const float4 xv = *reinterpret_cast<const float4*>(x_row + g * 128 + lane * 4);
            float s = __fmul_rn(nl234_lut4(p16), xv.x);
            s = __fmaf_rn(nl234_lut4(p16 >> 4),  xv.y, s);
            s = __fmaf_rn(nl234_lut4(p16 >> 8),  xv.z, s);
            s = __fmaf_rn(nl234_lut4(p16 >> 12), xv.w, s);
            acc = __fmaf_rn(scale, s, acc);
        }
    } else if (tag == 2u) {
        const size_t row_code_bytes = (size_t)n_groups * 32u;
        const size_t row_sub_bytes  = (size_t)n_groups * 4u;
        const size_t codes_plane_bytes = (size_t)M * row_code_bytes;
        const size_t sub_plane_bytes   = (size_t)M * row_sub_bytes;

        const unsigned char* __restrict__ codes_u8 = A + (size_t)row * row_code_bytes;
        const unsigned int* __restrict__ subs_row =
            reinterpret_cast<const unsigned int*>(A + codes_plane_bytes + (size_t)row * row_sub_bytes);
        const unsigned short* __restrict__ supers_row =
            reinterpret_cast<const unsigned short*>(A + codes_plane_bytes + sub_plane_bytes + (size_t)row * (size_t)n_groups * 2u);

        for (int g = 0; g < n_groups; g++) {
            const float scale = __half2float(__ushort_as_half(supers_row[g]))
                * (float)(((subs_row[g] >> sg_shift) & 15u) + 1u) * NL234_NL2_INV_NORM;
            const unsigned int b8 = (unsigned int)codes_u8[(size_t)g * 32u + lane];
            const float4 xv = *reinterpret_cast<const float4*>(x_row + g * 128 + lane * 4);
            float s = __fmul_rn(nl234_lut2(b8), xv.x);
            s = __fmaf_rn(nl234_lut2(b8 >> 2), xv.y, s);
            s = __fmaf_rn(nl234_lut2(b8 >> 4), xv.z, s);
            s = __fmaf_rn(nl234_lut2(b8 >> 6), xv.w, s);
            acc = __fmaf_rn(scale, s, acc);
        }
    } else {
        const size_t row_code_bytes  = (size_t)n_groups * 48u;
        const size_t row_sub_bytes   = (size_t)n_groups * 4u;
        const size_t codes_plane_bytes = (size_t)M * row_code_bytes;
        const size_t sub_plane_bytes   = (size_t)M * row_sub_bytes;

        const unsigned char* __restrict__ codes_row = A + (size_t)row * row_code_bytes;
        const unsigned int* __restrict__ subs_row =
            reinterpret_cast<const unsigned int*>(A + codes_plane_bytes + (size_t)row * row_sub_bytes);
        const unsigned short* __restrict__ supers_row =
            reinterpret_cast<const unsigned short*>(A + codes_plane_bytes + sub_plane_bytes + (size_t)row * (size_t)n_groups * 2u);

        const int bit_pos = lane * 12;
        const int widx = bit_pos >> 5;
        const int sh = bit_pos & 31;

        for (int g = 0; g < n_groups; g++) {
            const float scale = __half2float(__ushort_as_half(supers_row[g]))
                * (float)(((subs_row[g] >> sg_shift) & 15u) + 1u) * NL234_NL3_INV_NORM;
            const unsigned int b12 = nl234_load12_lane(
                reinterpret_cast<const unsigned int*>(codes_row + (size_t)g * 48u), widx, sh);
            const float4 xv = *reinterpret_cast<const float4*>(x_row + g * 128 + lane * 4);
            float s = __fmul_rn(nl234_lut3(b12), xv.x);
            s = __fmaf_rn(nl234_lut3(b12 >> 3), xv.y, s);
            s = __fmaf_rn(nl234_lut3(b12 >> 6), xv.z, s);
            s = __fmaf_rn(nl234_lut3(b12 >> 9), xv.w, s);
            acc = __fmaf_rn(scale, s, acc);
        }
    }

    acc = nl234_wave_sum(acc);
    if (lane == 0) y_expanded[(long long)slot * M + row] = acc;
}
