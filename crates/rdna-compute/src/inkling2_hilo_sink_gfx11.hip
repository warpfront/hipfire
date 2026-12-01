// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

// gfx11 attention-sink projection, owned form: y [1, 24] = x [1, 2304] . W [24, 2304]^T.
//
// The same arithmetic as `inkling2_gemm_hilo_f32_r1_gfx11` (hl_gemm<1, 1, 4> /
// hl_tile<1, 1, 1, 4> in INKLING2_HILO_GFX11_HIP_SRC) for one problem at
// (M, K, N) = (24, 2304, 1): the same hi/lo F16 split, the same 16-row m tile
// per workgroup, the same eight K waves of 18 contiguous 16-wide steps with
// four steps of operands loaded ahead, the same WMMA chain per step and the
// same wave-ordered LDS sum. Only the launch surface differs: three explicit
// pointers instead of by-value pointer arrays indexed by blockIdx.z, the shape
// and wave count are compile-time constants, the reduction scratch is static
// LDS. Grid (2, 1, 1), block (32, 8, 1).
#include <hip/hip_runtime.h>

typedef _Float16 __attribute__((ext_vector_type(16))) half16_t;
typedef float __attribute__((ext_vector_type(8))) float8_t;
typedef float __attribute__((ext_vector_type(4))) f32x4_t;

#define HL_LO_SCALE 2048.0f
#define HL_LO_INV (1.0f / 2048.0f)

#define SK_M 24
#define SK_K 2304
#define SK_KS 8
#define SK_U 4

// v = hi + lo / 2048, hi = f16(v), lo = f16((v - hi) * 2048), sixteen K values.
__device__ __forceinline__ void hl_split(const f32x4_t (&a)[4], half16_t& hi, half16_t& lo)
{
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float v[4] = {a[q].x, a[q].y, a[q].z, a[q].w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const _Float16 h = (_Float16)v[j];
            hi[4 * q + j] = h;
            lo[4 * q + j] = (_Float16)((v[j] - (float)h) * HL_LO_SCALE);
        }
    }
}

__launch_bounds__(256)
extern "C" __global__ void inkling2_gemm_hilo_f32_r1_own_gfx11(const float* W, const float* X, float* Y)
{
    __shared__ float red[(SK_KS - 1) * 8 * 32];

    const int lane = threadIdx.x;
    const int wave = threadIdx.y;
    const int lm = lane & 15;
    const int kg = lane >> 4;
    const int row0 = blockIdx.x * 16;
    constexpr int steps = SK_K >> 4;
    constexpr int chunk = (steps + SK_KS - 1) / SK_KS;
    const int s0 = min(steps, wave * chunk);
    const int s1 = min(steps, s0 + chunk);

    const int r = row0 + lm;
    const bool win = r < SK_M;
    const float* wp = W + (size_t)(win ? r : 0) * SK_K;
    const bool xin = lm < 1;
    const float* xp = X;

    float8_t hh = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float8_t cr = hh;

    const f32x4_t z4 = {0.f, 0.f, 0.f, 0.f};
    for (int s = s0; s < s1; s += SK_U) {
        f32x4_t xv[SK_U][4], wv[SK_U][4];
#pragma unroll
        for (int u = 0; u < SK_U; ++u) {
            const int ko = (s + u) << 4;
            const bool live = s + u < s1;
#pragma unroll
            for (int h = 0; h < 4; ++h) xv[u][h] = live ? *(const f32x4_t*)(xp + ko + 4 * h) : z4;
#pragma unroll
            for (int h = 0; h < 4; ++h) wv[u][h] = live ? *(const f32x4_t*)(wp + ko + 4 * h) : z4;
        }
#pragma unroll
        for (int u = 0; u < SK_U; ++u) {
            if (s + u >= s1) break;
            half16_t xh, xl;
            if (!xin)
#pragma unroll
                for (int h = 0; h < 4; ++h) xv[u][h] = z4;
            hl_split(xv[u], xh, xl);
            if (!win)
#pragma unroll
                for (int h = 0; h < 4; ++h) wv[u][h] = z4;
            half16_t wh, wl;
            hl_split(wv[u], wh, wl);
            hh = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(xh, wh, hh);
            cr = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(xh, wl, cr);
            cr = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(xl, wh, cr);
        }
    }

    float8_t out;
#pragma unroll
    for (int j = 0; j < 8; ++j) out[j] = hh[j] + cr[j] * HL_LO_INV;

    if (wave > 0) {
        float* dst = red + (size_t)(wave - 1) * 8 * 32;
#pragma unroll
        for (int j = 0; j < 8; ++j) dst[j * 32 + lane] = out[j];
    }
    __syncthreads();
    if (wave != 0) return;
    for (int v = 1; v < SK_KS; ++v) {
        const float* src = red + (size_t)(v - 1) * 8 * 32;
#pragma unroll
        for (int j = 0; j < 8; ++j) out[j] += src[j * 32 + lane];
    }
    const int m = row0 + lm;
    if (m >= SK_M) return;
    // N == 1: the one output row is n = 0 = 2 * 0 + 0, accumulator 0 of lanes 0..15.
    if (kg == 0) Y[m] = out[0];
}
