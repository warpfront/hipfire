// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Inkling-2 blocked-prefill F32 projections on gfx12 / gfx11 WMMA (hi/lo F16).
//!
//! The loop controllers (`down [64, 4608]`, `gain`/`forget [2304, 64]`; compact
//! F16 weights), the attention sinks (`[24, 2304]`) and the dynamic conv taps
//! (`[32, 2304]`; F32 keep-list weights). Their singleton GEMV per row reads the
//! weight once per eight rows; over a block of rows these kernels run them as
//! tiled GEMMs.
//!
//! Both operands enter the WMMA as hi/lo F16 pairs, `x = hi + lo / 2048` with
//! `hi = f16(x)` and `lo = f16((x - hi) * 2048)` (the lo plane is pre-scaled so
//! it stays clear of the F16 subnormals). Each 16x16x16 step accumulates
//! `hi.hi` into one F32 accumulator and `hi.lo + lo.hi` into a second; the
//! output is `acc + corr / 2048`. F16 x F16 products are exact in F32, so the
//! result keeps ~22 mantissa bits per product (the dropped `lo.lo` term is
//! below 2^-22 relative): F32-class, not the GEMV's summation order.
//!
//! K is split over up to eight waves of a workgroup; their partials are summed
//! in wave order through LDS, so the result is deterministic run to run.
//!
//! * [`Gpu::inkling2_gemm_hilo_f32`]: `y_z [n, m] = x_z [n, k] . w_z [m, k]^T`
//!   for up to [`INKLING2_HILO_MAX_PROBLEMS`] same-shape problems (grid z). The
//!   weights are F32 (sinks, dynamic taps) or the compact F16 backing (the loop
//!   controllers); one launch carries one weight format.
//! * [`Gpu::inkling2_control_up_blend_hilo`]: the controller's gain and forget
//!   projections of the same `g` plus the blend epilogue
//!   `out = cur - tanh(F.g) cur + tanh(G.g) msg` (no gain/forget round trip);
//!   gain / forget are the compact F16 backing.
//!
//! **Compact controllers.** The controller weights stay on the device as the
//! on-disk F16 halves (one buffer per tensor, no F32 copy). The F16 kernels feed
//! each half as the `hi` weight operand and `lo = +0` (exactly what the F32
//! kernels' split of the widened half yields, for every finite half including
//! `-0` and the subnormals), keep all three WMMAs and the split-K order, so every
//! output is bitwise the F32 kernel's over the widened weights.
//!
//! gfx12 and gfx11 (RDNA3 / RDNA3.5) wave32 WMMA only (separate sources, same
//! launchers; each card's one-row and tiled launches are bitwise each other's rows,
//! the cards are not bitwise each other's); callers keep the GEMV for the bitwise
//! oracle mode.

use std::ffi::c_void;

use crate::dispatch::{DType, Gpu, GpuTensor};
use hip_bridge::{HipError, HipResult};

/// Runtime module name of [`INKLING2_HILO_HIP_SRC`].
pub const INKLING2_HILO_MODULE: &str = "inkling2_hilo_gemm";

/// Problems one launch carries (grid z).
pub const INKLING2_HILO_MAX_PROBLEMS: usize = 4;

/// The kernels behind [`Gpu::inkling2_gemm_hilo_f32`] (F32 weights: `inkling2_gemm_hilo_f32*`;
/// compact F16 weights: `inkling2_gemm_hilo_h16*`) and [`Gpu::inkling2_control_up_blend_hilo`].
pub const INKLING2_HILO_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>

typedef _Float16 __attribute__((ext_vector_type(8))) half8_t;
typedef float __attribute__((ext_vector_type(8))) float8_t;
typedef float __attribute__((ext_vector_type(4))) f32x4_t;

#define HL_MAXP 4
#define HL_LO_SCALE 2048.0f
#define HL_LO_INV (1.0f / 2048.0f)

struct HlPtrs {
    const float* p[HL_MAXP];
};

// v = hi + lo / 2048, hi = f16(v), lo = f16((v - hi) * 2048).
__device__ __forceinline__ void hl_split(f32x4_t a, f32x4_t b, half8_t& hi, half8_t& lo)
{
    const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const _Float16 h = (_Float16)v[j];
        hi[j] = h;
        lo[j] = (_Float16)((v[j] - (float)h) * HL_LO_SCALE);
    }
}

// One wave's (16 TM) m x (16 TN) n tile of NW weights against the same x,
// over its K slice (blockDim.y waves split K into contiguous 16-wide step
// ranges); wave 0 returns the wave-ordered sum. x is the WMMA A operand and w
// the B operand (C = A B^T is [n, m]), so with the gfx12 layout (lane & 15 the
// operand row, lane >> 4 the K half) out[q][tm][tn][j] is element
// (n = 16 tn + 8 (lane >> 4) + j, m = 16 tm + (lane & 15)): sixteen lanes hold
// sixteen consecutive m of one output row (coalesced stores). U steps of
// operands are loaded ahead of their WMMAs. Rows past M / N are read from
// row 0 and zeroed (no divergent loads).
template <int TM, int TN, int NW, int U>
__device__ __forceinline__ void hl_tile(
    const float* const* w, const float* x, int M, int K, int N, int row0, int col0,
    float8_t (&out)[NW][TM][TN], float* red)
{
    const int lane = threadIdx.x;
    const int wave = threadIdx.y;
    const int ks = blockDim.y;
    const int lm = lane & 15;
    const int kg = lane >> 4;
    const int steps = K >> 4;
    const int chunk = (steps + ks - 1) / ks;
    const int s0 = min(steps, wave * chunk);
    const int s1 = min(steps, s0 + chunk);

    const float* wp[NW][TM];
    bool win[TM];
#pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
        const int r = row0 + tm * 16 + lm;
        win[tm] = r < M;
#pragma unroll
        for (int q = 0; q < NW; ++q) wp[q][tm] = w[q] + (size_t)(win[tm] ? r : 0) * K + kg * 8;
    }
    const float* xp[TN];
    bool xin[TN];
#pragma unroll
    for (int tn = 0; tn < TN; ++tn) {
        const int c = col0 + tn * 16 + lm;
        xin[tn] = c < N;
        xp[tn] = x + (size_t)(xin[tn] ? c : 0) * K + kg * 8;
    }

    float8_t hh[NW][TM][TN], cr[NW][TM][TN];
#pragma unroll
    for (int q = 0; q < NW; ++q)
#pragma unroll
        for (int tm = 0; tm < TM; ++tm)
#pragma unroll
            for (int tn = 0; tn < TN; ++tn) {
                hh[q][tm][tn] = (float8_t){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                cr[q][tm][tn] = hh[q][tm][tn];
            }

    const f32x4_t z4 = {0.f, 0.f, 0.f, 0.f};
    for (int s = s0; s < s1; s += U) {
        f32x4_t xv[U][TN][2], wv[U][NW][TM][2];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int ko = (s + u) << 4;
            const bool live = s + u < s1;
#pragma unroll
            for (int tn = 0; tn < TN; ++tn) {
                xv[u][tn][0] = live ? *(const f32x4_t*)(xp[tn] + ko) : z4;
                xv[u][tn][1] = live ? *(const f32x4_t*)(xp[tn] + ko + 4) : z4;
            }
#pragma unroll
            for (int q = 0; q < NW; ++q)
#pragma unroll
                for (int tm = 0; tm < TM; ++tm) {
                    wv[u][q][tm][0] = live ? *(const f32x4_t*)(wp[q][tm] + ko) : z4;
                    wv[u][q][tm][1] = live ? *(const f32x4_t*)(wp[q][tm] + ko + 4) : z4;
                }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if (s + u >= s1) break;
            half8_t xh[TN], xl[TN];
#pragma unroll
            for (int tn = 0; tn < TN; ++tn) {
                if (!xin[tn]) { xv[u][tn][0] = z4; xv[u][tn][1] = z4; }
                hl_split(xv[u][tn][0], xv[u][tn][1], xh[tn], xl[tn]);
            }
#pragma unroll
            for (int q = 0; q < NW; ++q)
#pragma unroll
                for (int tm = 0; tm < TM; ++tm) {
                    if (!win[tm]) { wv[u][q][tm][0] = z4; wv[u][q][tm][1] = z4; }
                    half8_t wh, wl;
                    hl_split(wv[u][q][tm][0], wv[u][q][tm][1], wh, wl);
#pragma unroll
                    for (int tn = 0; tn < TN; ++tn) {
                        hh[q][tm][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xh[tn], wh, hh[q][tm][tn]);
                        cr[q][tm][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xh[tn], wl, cr[q][tm][tn]);
                        cr[q][tm][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xl[tn], wh, cr[q][tm][tn]);
                    }
                }
        }
    }

#pragma unroll
    for (int q = 0; q < NW; ++q)
#pragma unroll
        for (int tm = 0; tm < TM; ++tm)
#pragma unroll
            for (int tn = 0; tn < TN; ++tn)
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    out[q][tm][tn][j] = hh[q][tm][tn][j] + cr[q][tm][tn][j] * HL_LO_INV;

    if (ks > 1) {
        constexpr int NA = NW * TM * TN * 8;
        if (wave > 0) {
            float* dst = red + (size_t)(wave - 1) * NA * 32;
            int i = 0;
#pragma unroll
            for (int q = 0; q < NW; ++q)
#pragma unroll
                for (int tm = 0; tm < TM; ++tm)
#pragma unroll
                    for (int tn = 0; tn < TN; ++tn)
#pragma unroll
                        for (int j = 0; j < 8; ++j) dst[(i++) * 32 + lane] = out[q][tm][tn][j];
        }
        __syncthreads();
        if (wave == 0) {
            for (int v = 1; v < ks; ++v) {
                const float* src = red + (size_t)(v - 1) * NA * 32;
                int i = 0;
#pragma unroll
                for (int q = 0; q < NW; ++q)
#pragma unroll
                    for (int tm = 0; tm < TM; ++tm)
#pragma unroll
                        for (int tn = 0; tn < TN; ++tn)
#pragma unroll
                            for (int j = 0; j < 8; ++j) out[q][tm][tn][j] += src[(i++) * 32 + lane];
            }
        }
    }
}

// Y_z [N, M] = X_z [N, K] . W_z [M, K]^T, z = blockIdx.z, one (16 TM m) x (16 TN n)
// tile per workgroup.
template <int TM, int TN, int U>
__device__ __forceinline__ void hl_gemm(const HlPtrs& W, const HlPtrs& X, const HlPtrs& Y, int M, int K, int N, float* red)
{
    const int z = blockIdx.z;
    const int row0 = blockIdx.x * 16 * TM;
    const int col0 = blockIdx.y * 16 * TN;
    const float* w[1] = {W.p[z]};
    float8_t acc[1][TM][TN];
    hl_tile<TM, TN, 1, U>(w, X.p[z], M, K, N, row0, col0, acc, red);
    if (threadIdx.y != 0) return;
    float* y = (float*)Y.p[z];
    const int lm = threadIdx.x & 15;
    const int kg = threadIdx.x >> 4;
#pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
        const int m = row0 + tm * 16 + lm;
        if (m >= M) continue;
#pragma unroll
        for (int tn = 0; tn < TN; ++tn)
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int n = col0 + tn * 16 + 8 * kg + j;
                if (n < N) y[(size_t)n * M + m] = acc[0][tm][tn][j];
            }
    }
}

// ---- F16-weight sibling of hl_tile / hl_gemm (see the block above the h16 kernels) ----

// The stored halves as the WMMA B operand.
__device__ __forceinline__ void hl_weight_h16(half8_t raw, half8_t& wh, half8_t& wl)
{
    wh = raw;
    wl = (half8_t){0, 0, 0, 0, 0, 0, 0, 0};
}

template <int TM, int TN, int NW, int U>
__device__ __forceinline__ void hl_tile_h16(
    const _Float16* const* w, const float* x, int M, int K, int N, int row0, int col0,
    float8_t (&out)[NW][TM][TN], float* red)
{
    const int lane = threadIdx.x;
    const int wave = threadIdx.y;
    const int ks = blockDim.y;
    const int lm = lane & 15;
    const int kg = lane >> 4;
    const int steps = K >> 4;
    const int chunk = (steps + ks - 1) / ks;
    const int s0 = min(steps, wave * chunk);
    const int s1 = min(steps, s0 + chunk);

    const _Float16* wp[NW][TM];
    bool win[TM];
#pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
        const int r = row0 + tm * 16 + lm;
        win[tm] = r < M;
#pragma unroll
        for (int q = 0; q < NW; ++q) wp[q][tm] = w[q] + (size_t)(win[tm] ? r : 0) * K + kg * 8;
    }
    const float* xp[TN];
    bool xin[TN];
#pragma unroll
    for (int tn = 0; tn < TN; ++tn) {
        const int c = col0 + tn * 16 + lm;
        xin[tn] = c < N;
        xp[tn] = x + (size_t)(xin[tn] ? c : 0) * K + kg * 8;
    }

    float8_t hh[NW][TM][TN], cr[NW][TM][TN];
#pragma unroll
    for (int q = 0; q < NW; ++q)
#pragma unroll
        for (int tm = 0; tm < TM; ++tm)
#pragma unroll
            for (int tn = 0; tn < TN; ++tn) {
                hh[q][tm][tn] = (float8_t){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                cr[q][tm][tn] = hh[q][tm][tn];
            }

    const f32x4_t z4 = {0.f, 0.f, 0.f, 0.f};
    const half8_t zh = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int s = s0; s < s1; s += U) {
        f32x4_t xv[U][TN][2];
        half8_t wv[U][NW][TM];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int ko = (s + u) << 4;
            const bool live = s + u < s1;
#pragma unroll
            for (int tn = 0; tn < TN; ++tn) {
                xv[u][tn][0] = live ? *(const f32x4_t*)(xp[tn] + ko) : z4;
                xv[u][tn][1] = live ? *(const f32x4_t*)(xp[tn] + ko + 4) : z4;
            }
#pragma unroll
            for (int q = 0; q < NW; ++q)
#pragma unroll
                for (int tm = 0; tm < TM; ++tm) wv[u][q][tm] = live ? *(const half8_t*)(wp[q][tm] + ko) : zh;
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if (s + u >= s1) break;
            half8_t xh[TN], xl[TN];
#pragma unroll
            for (int tn = 0; tn < TN; ++tn) {
                if (!xin[tn]) { xv[u][tn][0] = z4; xv[u][tn][1] = z4; }
                hl_split(xv[u][tn][0], xv[u][tn][1], xh[tn], xl[tn]);
            }
#pragma unroll
            for (int q = 0; q < NW; ++q)
#pragma unroll
                for (int tm = 0; tm < TM; ++tm) {
                    if (!win[tm]) wv[u][q][tm] = zh;
                    half8_t wh, wl;
                    hl_weight_h16(wv[u][q][tm], wh, wl);
#pragma unroll
                    for (int tn = 0; tn < TN; ++tn) {
                        hh[q][tm][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xh[tn], wh, hh[q][tm][tn]);
                        cr[q][tm][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xh[tn], wl, cr[q][tm][tn]);
                        cr[q][tm][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xl[tn], wh, cr[q][tm][tn]);
                    }
                }
        }
    }

#pragma unroll
    for (int q = 0; q < NW; ++q)
#pragma unroll
        for (int tm = 0; tm < TM; ++tm)
#pragma unroll
            for (int tn = 0; tn < TN; ++tn)
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    out[q][tm][tn][j] = hh[q][tm][tn][j] + cr[q][tm][tn][j] * HL_LO_INV;

    if (ks > 1) {
        constexpr int NA = NW * TM * TN * 8;
        if (wave > 0) {
            float* dst = red + (size_t)(wave - 1) * NA * 32;
            int i = 0;
#pragma unroll
            for (int q = 0; q < NW; ++q)
#pragma unroll
                for (int tm = 0; tm < TM; ++tm)
#pragma unroll
                    for (int tn = 0; tn < TN; ++tn)
#pragma unroll
                        for (int j = 0; j < 8; ++j) dst[(i++) * 32 + lane] = out[q][tm][tn][j];
        }
        __syncthreads();
        if (wave == 0) {
            for (int v = 1; v < ks; ++v) {
                const float* src = red + (size_t)(v - 1) * NA * 32;
                int i = 0;
#pragma unroll
                for (int q = 0; q < NW; ++q)
#pragma unroll
                    for (int tm = 0; tm < TM; ++tm)
#pragma unroll
                        for (int tn = 0; tn < TN; ++tn)
#pragma unroll
                            for (int j = 0; j < 8; ++j) out[q][tm][tn][j] += src[(i++) * 32 + lane];
            }
        }
    }
}

// Y_z [N, M] = X_z [N, K] . W_z [M, K]^T (W_z F16), z = blockIdx.z.
template <int TM, int TN, int U>
__device__ __forceinline__ void hl_gemm_h16(const HlPtrs& W, const HlPtrs& X, const HlPtrs& Y, int M, int K, int N, float* red)
{
    const int z = blockIdx.z;
    const int row0 = blockIdx.x * 16 * TM;
    const int col0 = blockIdx.y * 16 * TN;
    const _Float16* w[1] = {(const _Float16*)W.p[z]};
    float8_t acc[1][TM][TN];
    hl_tile_h16<TM, TN, 1, U>(w, X.p[z], M, K, N, row0, col0, acc, red);
    if (threadIdx.y != 0) return;
    float* y = (float*)Y.p[z];
    const int lm = threadIdx.x & 15;
    const int kg = threadIdx.x >> 4;
#pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
        const int m = row0 + tm * 16 + lm;
        if (m >= M) continue;
#pragma unroll
        for (int tn = 0; tn < TN; ++tn)
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int n = col0 + tn * 16 + 8 * kg + j;
                if (n < N) y[(size_t)n * M + m] = acc[0][tm][tn][j];
            }
    }
}

// Grid (ceil(M / 32), ceil(N / 16), problems), block (32, split-K waves): the
// few-output shapes (sinks, dynamic taps), where waves are scarce.
__launch_bounds__(256)
extern "C" __global__ void inkling2_gemm_hilo_f32(HlPtrs W, HlPtrs X, HlPtrs Y, int M, int K, int N)
{
    extern __shared__ float red[];
    hl_gemm<2, 1, 4>(W, X, Y, M, K, N, red);
}

// Grid (ceil(M / 32), ceil(N / 32), problems), block (32, split-K waves): half
// the operand traffic per output (controller down projections).
__launch_bounds__(256)
extern "C" __global__ void inkling2_gemm_hilo_f32_n32(HlPtrs W, HlPtrs X, HlPtrs Y, int M, int K, int N)
{
    extern __shared__ float red[];
    hl_gemm<2, 2, 4>(W, X, Y, M, K, N, red);
}

// One activation row (N == 1, decode). Grid (ceil(M / 16), 1, problems),
// block (32, split-K waves): one 16-wide m tile per workgroup, twice the
// workgroups of the 32-row tiles, and none of their dead column tiles. Every
// output element sees the same WMMA chain over the same K slices and the same
// wave-ordered sum as in the tiled kernels, so the row is bitwise theirs.
__launch_bounds__(256)
extern "C" __global__ void inkling2_gemm_hilo_f32_r1(HlPtrs W, HlPtrs X, HlPtrs Y, int M, int K, int N)
{
    extern __shared__ float red[];
    hl_gemm<1, 1, 4>(W, X, Y, M, K, N, red);
}

// ---- compact controller weights: F16 [M, K] rows, widened in-register ------------------
// The weight operand is the stored F16 halves: wh = the half, wl = +0 (the value
// hl_split(widen(h)) yields for every finite half, -0 and the subnormals included);
// all three WMMAs per step, the split-K slices and the wave-ordered sum are the F32
// kernels', so each output is bitwise the F32 kernel fed the widened weights.

// Grid (ceil(M / 32), ceil(N / 16), problems), block (32, split-K waves).
__launch_bounds__(256)
extern "C" __global__ void inkling2_gemm_hilo_h16(HlPtrs W, HlPtrs X, HlPtrs Y, int M, int K, int N)
{
    extern __shared__ float red[];
    hl_gemm_h16<2, 1, 4>(W, X, Y, M, K, N, red);
}

// Grid (ceil(M / 32), ceil(N / 32), problems), block (32, split-K waves).
__launch_bounds__(256)
extern "C" __global__ void inkling2_gemm_hilo_h16_n32(HlPtrs W, HlPtrs X, HlPtrs Y, int M, int K, int N)
{
    extern __shared__ float red[];
    hl_gemm_h16<2, 2, 4>(W, X, Y, M, K, N, red);
}

// One activation row (N == 1, decode). Grid (ceil(M / 16), 1, problems), block
// (32, split-K waves); bitwise the tiled kernels' row.
__launch_bounds__(256)
extern "C" __global__ void inkling2_gemm_hilo_h16_r1(HlPtrs W, HlPtrs X, HlPtrs Y, int M, int K, int N)
{
    extern __shared__ float red[];
    hl_gemm_h16<1, 1, 4>(W, X, Y, M, K, N, red);
}

// Controller tail over rows: a = G_z . g_z, f = F_z . g_z (both [N, M]; G, F the F16
// [M, K] gain / forget weights), then out_z = cur_z - tanh(f) * cur_z + tanh(a) * msg_z
// (inkling2_control_blend_f32). Grid (ceil(M / 16), ceil(N / 16), problems), block
// (32, split-K waves).
__launch_bounds__(256)
extern "C" __global__ void inkling2_control_up_blend_hilo(
    HlPtrs G, HlPtrs F, HlPtrs X, HlPtrs CUR, HlPtrs MSG, HlPtrs OUT, int M, int K, int N)
{
    extern __shared__ float red[];
    const int z = blockIdx.z;
    const int row0 = blockIdx.x * 16;
    const int col0 = blockIdx.y * 16;
    const _Float16* w[2] = {(const _Float16*)G.p[z], (const _Float16*)F.p[z]};
    float8_t acc[2][1][1];
    hl_tile_h16<1, 1, 2, 4>(w, X.p[z], M, K, N, row0, col0, acc, red);
    if (threadIdx.y != 0) return;
    const int m = row0 + (threadIdx.x & 15);
    if (m >= M) return;
    const float* cur = CUR.p[z];
    const float* msg = MSG.p[z];
    float* out = (float*)OUT.p[z];
    const int kg = threadIdx.x >> 4;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int n = col0 + 8 * kg + j;
        if (n >= N) continue;
        const size_t i = (size_t)n * M + m;
        const float c = cur[i];
        const float f = tanhf(acc[1][0][0][j]);
        const float a = tanhf(acc[0][0][0][j]);
        out[i] = c - f * c + a * msg[i];
    }
}
"#;

/// gfx11 (RDNA3 / RDNA3.5) sibling of [`INKLING2_HILO_HIP_SRC`]: same hi/lo
/// split, same per-wave K slices, same wave-ordered LDS sum, same entry
/// signatures (symbols carry a `_gfx11` suffix). Only the WMMA operand layout
/// differs: a gfx11 wave32 16x16x16 F16 WMMA takes `half16` operands in which
/// both lane halves hold the same sixteen K values of row `lane & 15`, and
/// returns `C[2 j + (lane >> 4)][lane & 15]` in `acc[j]`. With x the A operand
/// and w the B operand, `out[q][tm][tn][j]` is element
/// (n = 16 tn + 2 j + (lane >> 4), m = 16 tm + (lane & 15)).
pub const INKLING2_HILO_GFX11_MODULE: &str = "inkling2_hilo_gemm_gfx11";

/// The gfx11 kernels behind the same launchers.
pub const INKLING2_HILO_GFX11_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>

typedef _Float16 __attribute__((ext_vector_type(16))) half16_t;
typedef float __attribute__((ext_vector_type(8))) float8_t;
typedef float __attribute__((ext_vector_type(4))) f32x4_t;

#define HL_MAXP 4
#define HL_LO_SCALE 2048.0f
#define HL_LO_INV (1.0f / 2048.0f)

struct HlPtrs {
    const float* p[HL_MAXP];
};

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

// One wave's (16 TM) m x (16 TN) n tile of NW weights against the same x, over
// its K slice (blockDim.y waves split K into contiguous 16-wide step ranges);
// wave 0 returns the wave-ordered sum. U steps of operands are loaded ahead of
// their WMMAs. Rows past M / N are read from row 0 and zeroed.
template <int TM, int TN, int NW, int U>
__device__ __forceinline__ void hl_tile(
    const float* const* w, const float* x, int M, int K, int N, int row0, int col0,
    float8_t (&out)[NW][TM][TN], float* red)
{
    const int lane = threadIdx.x;
    const int wave = threadIdx.y;
    const int ks = blockDim.y;
    const int lm = lane & 15;
    const int steps = K >> 4;
    const int chunk = (steps + ks - 1) / ks;
    const int s0 = min(steps, wave * chunk);
    const int s1 = min(steps, s0 + chunk);

    const float* wp[NW][TM];
    bool win[TM];
#pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
        const int r = row0 + tm * 16 + lm;
        win[tm] = r < M;
#pragma unroll
        for (int q = 0; q < NW; ++q) wp[q][tm] = w[q] + (size_t)(win[tm] ? r : 0) * K;
    }
    const float* xp[TN];
    bool xin[TN];
#pragma unroll
    for (int tn = 0; tn < TN; ++tn) {
        const int c = col0 + tn * 16 + lm;
        xin[tn] = c < N;
        xp[tn] = x + (size_t)(xin[tn] ? c : 0) * K;
    }

    float8_t hh[NW][TM][TN], cr[NW][TM][TN];
#pragma unroll
    for (int q = 0; q < NW; ++q)
#pragma unroll
        for (int tm = 0; tm < TM; ++tm)
#pragma unroll
            for (int tn = 0; tn < TN; ++tn) {
                hh[q][tm][tn] = (float8_t){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                cr[q][tm][tn] = hh[q][tm][tn];
            }

    const f32x4_t z4 = {0.f, 0.f, 0.f, 0.f};
    for (int s = s0; s < s1; s += U) {
        f32x4_t xv[U][TN][4], wv[U][NW][TM][4];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int ko = (s + u) << 4;
            const bool live = s + u < s1;
#pragma unroll
            for (int tn = 0; tn < TN; ++tn)
#pragma unroll
                for (int h = 0; h < 4; ++h) xv[u][tn][h] = live ? *(const f32x4_t*)(xp[tn] + ko + 4 * h) : z4;
#pragma unroll
            for (int q = 0; q < NW; ++q)
#pragma unroll
                for (int tm = 0; tm < TM; ++tm)
#pragma unroll
                    for (int h = 0; h < 4; ++h)
                        wv[u][q][tm][h] = live ? *(const f32x4_t*)(wp[q][tm] + ko + 4 * h) : z4;
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if (s + u >= s1) break;
            half16_t xh[TN], xl[TN];
#pragma unroll
            for (int tn = 0; tn < TN; ++tn) {
                if (!xin[tn])
#pragma unroll
                    for (int h = 0; h < 4; ++h) xv[u][tn][h] = z4;
                hl_split(xv[u][tn], xh[tn], xl[tn]);
            }
#pragma unroll
            for (int q = 0; q < NW; ++q)
#pragma unroll
                for (int tm = 0; tm < TM; ++tm) {
                    if (!win[tm])
#pragma unroll
                        for (int h = 0; h < 4; ++h) wv[u][q][tm][h] = z4;
                    half16_t wh, wl;
                    hl_split(wv[u][q][tm], wh, wl);
#pragma unroll
                    for (int tn = 0; tn < TN; ++tn) {
                        hh[q][tm][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(xh[tn], wh, hh[q][tm][tn]);
                        cr[q][tm][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(xh[tn], wl, cr[q][tm][tn]);
                        cr[q][tm][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(xl[tn], wh, cr[q][tm][tn]);
                    }
                }
        }
    }

#pragma unroll
    for (int q = 0; q < NW; ++q)
#pragma unroll
        for (int tm = 0; tm < TM; ++tm)
#pragma unroll
            for (int tn = 0; tn < TN; ++tn)
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    out[q][tm][tn][j] = hh[q][tm][tn][j] + cr[q][tm][tn][j] * HL_LO_INV;

    if (ks > 1) {
        constexpr int NA = NW * TM * TN * 8;
        if (wave > 0) {
            float* dst = red + (size_t)(wave - 1) * NA * 32;
            int i = 0;
#pragma unroll
            for (int q = 0; q < NW; ++q)
#pragma unroll
                for (int tm = 0; tm < TM; ++tm)
#pragma unroll
                    for (int tn = 0; tn < TN; ++tn)
#pragma unroll
                        for (int j = 0; j < 8; ++j) dst[(i++) * 32 + lane] = out[q][tm][tn][j];
        }
        __syncthreads();
        if (wave == 0) {
            for (int v = 1; v < ks; ++v) {
                const float* src = red + (size_t)(v - 1) * NA * 32;
                int i = 0;
#pragma unroll
                for (int q = 0; q < NW; ++q)
#pragma unroll
                    for (int tm = 0; tm < TM; ++tm)
#pragma unroll
                        for (int tn = 0; tn < TN; ++tn)
#pragma unroll
                            for (int j = 0; j < 8; ++j) out[q][tm][tn][j] += src[(i++) * 32 + lane];
            }
        }
    }
}

// Y_z [N, M] = X_z [N, K] . W_z [M, K]^T, z = blockIdx.z, one (16 TM m) x (16 TN n)
// tile per workgroup.
template <int TM, int TN, int U>
__device__ __forceinline__ void hl_gemm(const HlPtrs& W, const HlPtrs& X, const HlPtrs& Y, int M, int K, int N, float* red)
{
    const int z = blockIdx.z;
    const int row0 = blockIdx.x * 16 * TM;
    const int col0 = blockIdx.y * 16 * TN;
    const float* w[1] = {W.p[z]};
    float8_t acc[1][TM][TN];
    hl_tile<TM, TN, 1, U>(w, X.p[z], M, K, N, row0, col0, acc, red);
    if (threadIdx.y != 0) return;
    float* y = (float*)Y.p[z];
    const int lm = threadIdx.x & 15;
    const int kg = threadIdx.x >> 4;
#pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
        const int m = row0 + tm * 16 + lm;
        if (m >= M) continue;
#pragma unroll
        for (int tn = 0; tn < TN; ++tn)
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int n = col0 + tn * 16 + 2 * j + kg;
                if (n < N) y[(size_t)n * M + m] = acc[0][tm][tn][j];
            }
    }
}

// ---- F16-weight sibling of hl_tile / hl_gemm (see the block above the h16 kernels) ----
typedef unsigned short __attribute__((ext_vector_type(16))) u16x16_t;
typedef _Float16 __attribute__((ext_vector_type(8))) half8_t;

// The stored halves (sixteen K values as two 16-B loads) as the WMMA B operand.
__device__ __forceinline__ void hl_weight_h16(half8_t r0, half8_t r1, half16_t& wh, half16_t& wl)
{
    const u16x16_t b = __builtin_bit_cast(u16x16_t, __builtin_shufflevector(r0, r1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));
    wh = __builtin_bit_cast(half16_t, b);
    wl = (half16_t){0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
}

template <int TM, int TN, int NW, int U>
__device__ __forceinline__ void hl_tile_h16(
    const _Float16* const* w, const float* x, int M, int K, int N, int row0, int col0,
    float8_t (&out)[NW][TM][TN], float* red)
{
    const int lane = threadIdx.x;
    const int wave = threadIdx.y;
    const int ks = blockDim.y;
    const int lm = lane & 15;
    const int steps = K >> 4;
    const int chunk = (steps + ks - 1) / ks;
    const int s0 = min(steps, wave * chunk);
    const int s1 = min(steps, s0 + chunk);

    const _Float16* wp[NW][TM];
    bool win[TM];
#pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
        const int r = row0 + tm * 16 + lm;
        win[tm] = r < M;
#pragma unroll
        for (int q = 0; q < NW; ++q) wp[q][tm] = w[q] + (size_t)(win[tm] ? r : 0) * K;
    }
    const float* xp[TN];
    bool xin[TN];
#pragma unroll
    for (int tn = 0; tn < TN; ++tn) {
        const int c = col0 + tn * 16 + lm;
        xin[tn] = c < N;
        xp[tn] = x + (size_t)(xin[tn] ? c : 0) * K;
    }

    float8_t hh[NW][TM][TN], cr[NW][TM][TN];
#pragma unroll
    for (int q = 0; q < NW; ++q)
#pragma unroll
        for (int tm = 0; tm < TM; ++tm)
#pragma unroll
            for (int tn = 0; tn < TN; ++tn) {
                hh[q][tm][tn] = (float8_t){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                cr[q][tm][tn] = hh[q][tm][tn];
            }

    const f32x4_t z4 = {0.f, 0.f, 0.f, 0.f};
    const half8_t zh = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int s = s0; s < s1; s += U) {
        f32x4_t xv[U][TN][4];
        half8_t wv[U][NW][TM][2];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int ko = (s + u) << 4;
            const bool live = s + u < s1;
#pragma unroll
            for (int tn = 0; tn < TN; ++tn)
#pragma unroll
                for (int h = 0; h < 4; ++h) xv[u][tn][h] = live ? *(const f32x4_t*)(xp[tn] + ko + 4 * h) : z4;
#pragma unroll
            for (int q = 0; q < NW; ++q)
#pragma unroll
                for (int tm = 0; tm < TM; ++tm)
#pragma unroll
                    for (int h = 0; h < 2; ++h)
                        wv[u][q][tm][h] = live ? *(const half8_t*)(wp[q][tm] + ko + 8 * h) : zh;
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if (s + u >= s1) break;
            half16_t xh[TN], xl[TN];
#pragma unroll
            for (int tn = 0; tn < TN; ++tn) {
                if (!xin[tn])
#pragma unroll
                    for (int h = 0; h < 4; ++h) xv[u][tn][h] = z4;
                hl_split(xv[u][tn], xh[tn], xl[tn]);
            }
#pragma unroll
            for (int q = 0; q < NW; ++q)
#pragma unroll
                for (int tm = 0; tm < TM; ++tm) {
                    if (!win[tm]) { wv[u][q][tm][0] = zh; wv[u][q][tm][1] = zh; }
                    half16_t wh, wl;
                    hl_weight_h16(wv[u][q][tm][0], wv[u][q][tm][1], wh, wl);
#pragma unroll
                    for (int tn = 0; tn < TN; ++tn) {
                        hh[q][tm][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(xh[tn], wh, hh[q][tm][tn]);
                        cr[q][tm][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(xh[tn], wl, cr[q][tm][tn]);
                        cr[q][tm][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(xl[tn], wh, cr[q][tm][tn]);
                    }
                }
        }
    }

#pragma unroll
    for (int q = 0; q < NW; ++q)
#pragma unroll
        for (int tm = 0; tm < TM; ++tm)
#pragma unroll
            for (int tn = 0; tn < TN; ++tn)
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    out[q][tm][tn][j] = hh[q][tm][tn][j] + cr[q][tm][tn][j] * HL_LO_INV;

    if (ks > 1) {
        constexpr int NA = NW * TM * TN * 8;
        if (wave > 0) {
            float* dst = red + (size_t)(wave - 1) * NA * 32;
            int i = 0;
#pragma unroll
            for (int q = 0; q < NW; ++q)
#pragma unroll
                for (int tm = 0; tm < TM; ++tm)
#pragma unroll
                    for (int tn = 0; tn < TN; ++tn)
#pragma unroll
                        for (int j = 0; j < 8; ++j) dst[(i++) * 32 + lane] = out[q][tm][tn][j];
        }
        __syncthreads();
        if (wave == 0) {
            for (int v = 1; v < ks; ++v) {
                const float* src = red + (size_t)(v - 1) * NA * 32;
                int i = 0;
#pragma unroll
                for (int q = 0; q < NW; ++q)
#pragma unroll
                    for (int tm = 0; tm < TM; ++tm)
#pragma unroll
                        for (int tn = 0; tn < TN; ++tn)
#pragma unroll
                            for (int j = 0; j < 8; ++j) out[q][tm][tn][j] += src[(i++) * 32 + lane];
            }
        }
    }
}

// Y_z [N, M] = X_z [N, K] . W_z [M, K]^T (W_z F16), z = blockIdx.z.
template <int TM, int TN, int U>
__device__ __forceinline__ void hl_gemm_h16(const HlPtrs& W, const HlPtrs& X, const HlPtrs& Y, int M, int K, int N, float* red)
{
    const int z = blockIdx.z;
    const int row0 = blockIdx.x * 16 * TM;
    const int col0 = blockIdx.y * 16 * TN;
    const _Float16* w[1] = {(const _Float16*)W.p[z]};
    float8_t acc[1][TM][TN];
    hl_tile_h16<TM, TN, 1, U>(w, X.p[z], M, K, N, row0, col0, acc, red);
    if (threadIdx.y != 0) return;
    float* y = (float*)Y.p[z];
    const int lm = threadIdx.x & 15;
    const int kg = threadIdx.x >> 4;
#pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
        const int m = row0 + tm * 16 + lm;
        if (m >= M) continue;
#pragma unroll
        for (int tn = 0; tn < TN; ++tn)
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int n = col0 + tn * 16 + 2 * j + kg;
                if (n < N) y[(size_t)n * M + m] = acc[0][tm][tn][j];
            }
    }
}

// Grid (ceil(M / 32), ceil(N / 16), problems), block (32, split-K waves).
__launch_bounds__(256)
extern "C" __global__ void inkling2_gemm_hilo_f32_gfx11(HlPtrs W, HlPtrs X, HlPtrs Y, int M, int K, int N)
{
    extern __shared__ float red[];
    hl_gemm<2, 1, 2>(W, X, Y, M, K, N, red);
}

// Grid (ceil(M / 32), ceil(N / 32), problems), block (32, split-K waves).
__launch_bounds__(256)
extern "C" __global__ void inkling2_gemm_hilo_f32_n32_gfx11(HlPtrs W, HlPtrs X, HlPtrs Y, int M, int K, int N)
{
    extern __shared__ float red[];
    hl_gemm<2, 2, 2>(W, X, Y, M, K, N, red);
}

// One activation row (N == 1). Grid (ceil(M / 16), 1, problems), block (32,
// split-K waves). Same WMMA chain per output element and the same wave-ordered
// sum as the tiled kernels, so the row is bitwise theirs.
__launch_bounds__(256)
extern "C" __global__ void inkling2_gemm_hilo_f32_r1_gfx11(HlPtrs W, HlPtrs X, HlPtrs Y, int M, int K, int N)
{
    extern __shared__ float red[];
    hl_gemm<1, 1, 4>(W, X, Y, M, K, N, red);
}

// ---- compact controller weights: F16 [M, K] rows, widened in-register ------------------
// The weight operand is the stored F16 halves: wh = the half, wl = +0 (the value
// hl_split(widen(h)) yields for every finite half, -0 and the subnormals included);
// all three WMMAs per step, the split-K slices and the wave-ordered sum are the F32
// kernels', so each output is bitwise the F32 kernel fed the widened weights.

// Grid (ceil(M / 32), ceil(N / 16), problems), block (32, split-K waves).
__launch_bounds__(256)
extern "C" __global__ void inkling2_gemm_hilo_h16_gfx11(HlPtrs W, HlPtrs X, HlPtrs Y, int M, int K, int N)
{
    extern __shared__ float red[];
    hl_gemm_h16<2, 1, 2>(W, X, Y, M, K, N, red);
}

// Grid (ceil(M / 32), ceil(N / 32), problems), block (32, split-K waves).
__launch_bounds__(256)
extern "C" __global__ void inkling2_gemm_hilo_h16_n32_gfx11(HlPtrs W, HlPtrs X, HlPtrs Y, int M, int K, int N)
{
    extern __shared__ float red[];
    hl_gemm_h16<2, 2, 2>(W, X, Y, M, K, N, red);
}

// One activation row (N == 1). Grid (ceil(M / 16), 1, problems), block (32,
// split-K waves); bitwise the tiled kernels' row.
__launch_bounds__(256)
extern "C" __global__ void inkling2_gemm_hilo_h16_r1_gfx11(HlPtrs W, HlPtrs X, HlPtrs Y, int M, int K, int N)
{
    extern __shared__ float red[];
    hl_gemm_h16<1, 1, 4>(W, X, Y, M, K, N, red);
}

// Controller tail over rows: a = G_z . g_z, f = F_z . g_z (both [N, M]; G, F the F16
// [M, K] gain / forget weights), then out_z = cur_z - tanh(f) * cur_z + tanh(a) * msg_z
// (inkling2_control_blend_f32). Grid (ceil(M / 16), ceil(N / 16), problems), block
// (32, split-K waves).
__launch_bounds__(256)
extern "C" __global__ void inkling2_control_up_blend_hilo_gfx11(
    HlPtrs G, HlPtrs F, HlPtrs X, HlPtrs CUR, HlPtrs MSG, HlPtrs OUT, int M, int K, int N)
{
    extern __shared__ float red[];
    const int z = blockIdx.z;
    const int row0 = blockIdx.x * 16;
    const int col0 = blockIdx.y * 16;
    const _Float16* w[2] = {(const _Float16*)G.p[z], (const _Float16*)F.p[z]};
    float8_t acc[2][1][1];
    hl_tile_h16<1, 1, 2, 2>(w, X.p[z], M, K, N, row0, col0, acc, red);
    if (threadIdx.y != 0) return;
    const int m = row0 + (threadIdx.x & 15);
    if (m >= M) return;
    const float* cur = CUR.p[z];
    const float* msg = MSG.p[z];
    float* out = (float*)OUT.p[z];
    const int kg = threadIdx.x >> 4;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int n = col0 + 2 * j + kg;
        if (n >= N) continue;
        const size_t i = (size_t)n * M + m;
        const float c = cur[i];
        const float f = tanhf(acc[1][0][0][j]);
        const float a = tanhf(acc[0][0][0][j]);
        out[i] = c - f * c + a * msg[i];
    }
}
"#;

/// Runtime module name of [`INKLING2_HILO_SINK_GFX11_HIP_SRC`].
pub const INKLING2_HILO_SINK_GFX11_MODULE: &str = "inkling2_hilo_sink_gfx11";

/// The owned sink kernel's symbol; its kernarg is `(w, x, y)`, three device pointers.
pub const INKLING2_HILO_SINK_GFX11_SYMBOL: &str = "inkling2_gemm_hilo_f32_r1_own_gfx11";

/// Sink projection rows / depth / K waves baked into the owned kernel.
pub const INKLING2_HILO_SINK_M: usize = 24;
pub const INKLING2_HILO_SINK_K: usize = 2304;
pub const INKLING2_HILO_SINK_KS: usize = 8;

/// gfx11 sink kernel (`(M, K) = (24, 2304)`, one row): the incumbent r1 arithmetic behind explicit pointers.
pub const INKLING2_HILO_SINK_GFX11_HIP_SRC: &str = include_str!("inkling2_hilo_sink_gfx11.hip");

/// Runtime module name of [`INKLING2_HILO_FLAT_GFX11_HIP_SRC`].
pub const INKLING2_HILO_FLAT_GFX11_MODULE: &str = "inkling2_hilo_flat_gfx11";

/// The exact-gfx1151 flat one-row projection: the incumbent `inkling2_gemm_hilo_f32_r1_gfx11` arithmetic with
/// every root a separate 8-byte kernel parameter at the incumbent's table-slot offset.
pub const INKLING2_GEMM_HILO_F32_R1_FLAT_GFX11: &str = "inkling2_gemm_hilo_f32_r1_flat_gfx11";

/// The F16-weight sibling of [`INKLING2_GEMM_HILO_F32_R1_FLAT_GFX11`] (the loop controller down, compact backing).
pub const INKLING2_GEMM_HILO_H16_R1_FLAT_GFX11: &str = "inkling2_gemm_hilo_h16_r1_flat_gfx11";

/// The exact-gfx1151 flat controller up+blend, the same flattening of `inkling2_control_up_blend_hilo_gfx11`.
pub const INKLING2_CONTROL_UP_BLEND_HILO_FLAT_GFX11: &str =
    "inkling2_control_up_blend_hilo_flat_gfx11";

/// gfx1151 owned kernels of the controller `down` / dynamic-tap projection and the controller up+blend:
/// by-value root flattening of the incumbent r1 and blend kernels (see the source header). Kernarg image,
/// grid, block and dynamic LDS of every launch are byte-identical to the incumbent's.
pub const INKLING2_HILO_FLAT_GFX11_HIP_SRC: &str = include_str!("inkling2_hilo_flat_gfx11.hip");

/// Runtime module name of [`INKLING2_HILO_FLAT_GFX12_HIP_SRC`].
pub const INKLING2_HILO_FLAT_GFX12_MODULE: &str = "inkling2_hilo_gemm_flat_gfx12";

/// The exact-gfx1201 flat one-row projection (sink, controller down, dynamic tap): the stock gfx12 hi/lo
/// `hl_tile` arithmetic with the W / X / Y roots as 4 + 4 + 4 separate 8-byte kernel parameters at the
/// incumbent's table-slot offsets.
pub const INKLING2_GEMM_HILO_F32_R1_FLAT_GFX12: &str = "inkling2_gemm_hilo_f32_r1_flat_gfx12";

/// The F16-weight sibling of [`INKLING2_GEMM_HILO_F32_R1_FLAT_GFX12`] (the loop controller down, compact
/// backing: the stored half is the WMMA `wh`, `wl = +0`).
pub const INKLING2_GEMM_HILO_H16_R1_FLAT_GFX12: &str = "inkling2_gemm_hilo_h16_r1_flat_gfx12";

/// The exact-gfx1201 flat controller up+blend, the same flattening of `inkling2_control_up_blend_hilo`.
pub const INKLING2_CONTROL_UP_BLEND_HILO_FLAT_GFX12: &str =
    "inkling2_control_up_blend_hilo_flat_gfx12";

/// gfx12 owned kernels of the one-row projection and the controller up+blend: [`INKLING2_HILO_HIP_SRC`]
/// verbatim (every incumbent kernel stays in the object) with the three flat kernels appended (F32 r1, F16
/// r1, F16-weight up+blend). Kernarg image, grid, block and dynamic LDS of every launch equal the
/// incumbent's.
pub const INKLING2_HILO_FLAT_GFX12_HIP_SRC: &str = include_str!("inkling2_hilo_flat_gfx12.hip");

/// The flat object of one owned card: module, source and the flat symbols (F32 and compact-F16 one-row
/// projections, the up+blend).
struct HiloFlatObject {
    module: &'static str,
    src: &'static str,
    r1_f32: &'static str,
    r1_h16: &'static str,
    blend: &'static str,
}

impl HiloFlatObject {
    /// The one-row projection symbol of a weight format.
    fn r1(&self, wfmt: HiloWeights) -> &'static str {
        match wfmt {
            HiloWeights::F32 => self.r1_f32,
            HiloWeights::F16 => self.r1_h16,
        }
    }
}

/// One problem of [`Gpu::inkling2_gemm_hilo_f32`]: `y [n, m] = x [n, k] . w [m, k]^T`.
pub struct Inkling2HiloGemm<'a> {
    /// `[m, k]` weight: F32, or the compact F16 backing (F16 dtype); one launch, one format.
    pub w: &'a GpuTensor,
    /// F32 `[n, k]` activation rows.
    pub x: &'a GpuTensor,
    /// F32 `[n, m]` output rows.
    pub y: &'a GpuTensor,
}

/// One controller of [`Gpu::inkling2_control_up_blend_hilo`].
pub struct Inkling2HiloBlend<'a> {
    /// Compact F16 `[m, k]` gain weight `G`.
    pub gain_w: &'a GpuTensor,
    /// Compact F16 `[m, k]` forget weight `F`.
    pub forget_w: &'a GpuTensor,
    /// F32 `[n, k]` down-projected rows `g`.
    pub g: &'a GpuTensor,
    /// F32 `[n, m]` controlled input rows.
    pub cur: &'a GpuTensor,
    /// F32 `[n, m]` message rows.
    pub msg: &'a GpuTensor,
    /// F32 `[n, m]` output rows (may not alias `cur` / `msg`).
    pub out: &'a GpuTensor,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct HlPtrs([*const c_void; INKLING2_HILO_MAX_PROBLEMS]);

impl HlPtrs {
    fn of<'a>(ts: impl Iterator<Item = &'a GpuTensor>) -> Self {
        let mut p = [std::ptr::null(); INKLING2_HILO_MAX_PROBLEMS];
        for (slot, t) in p.iter_mut().zip(ts) {
            *slot = t.buf.as_ptr() as *const c_void;
        }
        Self(p)
    }
}

/// Split-K waves for a `k`-deep reduction: >= 16 WMMA steps per wave, <= 8 waves.
fn split_k(k: usize) -> usize {
    (k / 256).clamp(1, 8)
}

/// Bytes of LDS the split-K reduction over `ks` waves needs for `accs`
/// accumulator floats per lane (`NW * TM * TN * 8` of the kernel's tile).
fn red_bytes(ks: usize, accs: usize) -> u32 {
    ((ks - 1) * accs * 32 * 4) as u32
}

/// Kernarg image of one one-row projection launch: the W, X and Y four-pointer tables, then M, K, N (108 B,
/// padded to 16 by the launch funnel). The incumbent r1 launch and the flat launch share it, so the two
/// kernarg images are the same bytes by construction.
fn hl_gemm_blob(
    w: &HlPtrs,
    x: &HlPtrs,
    y: &HlPtrs,
    m: i32,
    k: i32,
    n: i32,
) -> hip_bridge::KernargBlob {
    let mut b = hip_bridge::KernargBlob::new();
    for set in [w, x, y] {
        for p in set.0 {
            b.push_ptr(p);
        }
    }
    b.push_i32(m);
    b.push_i32(k);
    b.push_i32(n);
    b
}

/// Kernarg image of one controller up+blend launch: the G, F, X, CUR, MSG and OUT four-pointer tables, then
/// M, K, N (204 B). Shared by the incumbent and flat launches.
fn hl_blend_blob(sets: [&HlPtrs; 6], m: i32, k: i32, n: i32) -> hip_bridge::KernargBlob {
    let mut b = hip_bridge::KernargBlob::new();
    for set in sets {
        for p in set.0 {
            b.push_ptr(p);
        }
    }
    b.push_i32(m);
    b.push_i32(k);
    b.push_i32(n);
    b
}

/// The explicit kernel-parameter pointers of a flat launch: every pointer slot of every table in order, then
/// M, K, N (the HIP `kernelParams` view of the image [`hl_gemm_blob`] / [`hl_blend_blob`] builds).
fn hl_flat_params(sets: &[&HlPtrs], m: &i32, k: &i32, n: &i32) -> Vec<*mut c_void> {
    let mut params: Vec<*mut c_void> =
        Vec::with_capacity(sets.len() * INKLING2_HILO_MAX_PROBLEMS + 3);
    for set in sets {
        for p in &set.0 {
            params.push(p as *const _ as *mut c_void);
        }
    }
    params.extend([
        m as *const _ as *mut c_void,
        k as *const _ as *mut c_void,
        n as *const _ as *mut c_void,
    ]);
    params
}

/// Storage of the weight operand of a hi/lo projection launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HiloWeights {
    /// F32 `[m, k]` (attention sinks, dynamic conv taps).
    F32,
    /// The compact F16 backing `[m, k]` (loop controllers), widened in-register.
    F16,
}

impl HiloWeights {
    /// The format of a weight tensor, `None` for any other dtype.
    pub fn of(t: &GpuTensor) -> Option<Self> {
        match t.dtype {
            DType::F32 => Some(Self::F32),
            DType::F16 => Some(Self::F16),
            _ => None,
        }
    }
}

/// The one weight format of a launch's weights; an empty set, a dtype other than F32 / F16
/// or a mix is an error (a launch never half-converts).
pub(crate) fn hilo_weights<'a>(
    what: &str,
    ws: impl Iterator<Item = &'a GpuTensor>,
) -> HipResult<HiloWeights> {
    let mut fmt = None;
    for t in ws {
        let f = HiloWeights::of(t).ok_or_else(|| {
            HipError::new(
                0,
                &format!(
                    "{what}: weight dtype {:?} (F32 or compact F16 only)",
                    t.dtype
                ),
            )
        })?;
        if *fmt.get_or_insert(f) != f {
            return Err(HipError::new(
                0,
                &format!("{what}: one launch carries one weight format, got F32 and F16"),
            ));
        }
    }
    fmt.ok_or_else(|| HipError::new(0, &format!("{what}: no problems")))
}

impl Gpu {
    /// `(module, source, symbol suffix)` of this card's hi/lo kernels: the gfx12
    /// WMMA source (no suffix) or its gfx11 sibling (`_gfx11`). Callers have
    /// passed [`Self::inkling2_hilo_check`].
    fn inkling2_hilo_target(&self) -> (&'static str, &'static str, &'static str) {
        if self.arch_caps.has_wmma_w32_gfx12() {
            (INKLING2_HILO_MODULE, INKLING2_HILO_HIP_SRC, "")
        } else {
            (
                INKLING2_HILO_GFX11_MODULE,
                INKLING2_HILO_GFX11_HIP_SRC,
                "_gfx11",
            )
        }
    }

    pub(crate) fn inkling2_hilo_check(
        &self,
        what: &str,
        problems: usize,
        m: usize,
        k: usize,
        n: usize,
        extents: &[(&GpuTensor, usize, bool)],
    ) -> HipResult<()> {
        let bad = |msg: String| Err(HipError::new(0, &format!("{what}: {msg}")));
        if !self.arch_caps.has_wmma_w32_gfx12() && !self.arch_caps.has_wmma_w32() {
            return bad(format!(
                "needs gfx12 or gfx11 wave32 WMMA, not {}",
                self.arch
            ));
        }
        if !(1..=INKLING2_HILO_MAX_PROBLEMS).contains(&problems) {
            return bad(format!(
                "{problems} problems (1..={INKLING2_HILO_MAX_PROBLEMS})"
            ));
        }
        if m == 0 || n == 0 || k == 0 || k % 16 != 0 {
            return bad(format!("shape m={m} k={k} n={n} (k % 16 == 0, all > 0)"));
        }
        if i32::try_from(m.max(n).max(k)).is_err()
            || u32::try_from(n.div_ceil(16)).is_err()
            || m.checked_mul(k).is_none()
            || n.checked_mul(k.max(m)).is_none()
        {
            return bad(format!("shape m={m} k={k} n={n} exceeds i32"));
        }
        for &(t, elems, aligned) in extents {
            let elem_bytes = if t.dtype == DType::F16 { 2 } else { 4 };
            if t.buf.size() < elems * elem_bytes {
                return bad(format!(
                    "operand of {} bytes < {} elements of {} bytes",
                    t.buf.size(),
                    elems,
                    elem_bytes
                ));
            }
            if aligned && (t.buf.as_ptr() as usize) % 16 != 0 {
                return bad("WMMA operand not 16-byte aligned".into());
            }
        }
        Ok(())
    }

    /// `y_z [n, m] = x_z [n, k] . w_z [m, k]^T` for every problem `z` (F32 in
    /// and out, hi/lo F16 WMMA; see the module docs). gfx12 / gfx11; `k % 16 == 0`,
    /// 16-byte aligned `w` / `x`, contiguous rows.
    pub fn inkling2_gemm_hilo_f32(
        &mut self,
        problems: &[Inkling2HiloGemm<'_>],
        m: usize,
        k: usize,
        n: usize,
    ) -> HipResult<()> {
        let wfmt = hilo_weights("inkling2_gemm_hilo_f32", problems.iter().map(|p| p.w))?;
        if let Some(r) = self.owned_hilo_gemm(problems, m, k, n, wfmt) {
            return r;
        }
        let mut ext = Vec::with_capacity(problems.len() * 3);
        for p in problems {
            ext.extend([(p.w, m * k, true), (p.x, n * k, true), (p.y, n * m, false)]);
        }
        self.inkling2_hilo_check("inkling2_gemm_hilo_f32", problems.len(), m, k, n, &ext)?;
        self.bind_thread()?;
        // One row (decode): 16-row m tiles, the only source of waves left
        // (bitwise the tiled kernels' row). M <= 32 is one workgroup row, so
        // column tiles are the only source of waves (sinks, dynamic taps):
        // 16-row tiles. Wider M (controller down) takes 32-row tiles, half the
        // operand traffic per output.
        let (base, m_tile, n_tile, accs) = match (wfmt, n == 1, m >= 64) {
            (HiloWeights::F32, true, _) => ("inkling2_gemm_hilo_f32_r1", 16, 16, 8),
            (HiloWeights::F32, false, true) => ("inkling2_gemm_hilo_f32_n32", 32, 32, 32),
            (HiloWeights::F32, false, false) => ("inkling2_gemm_hilo_f32", 32, 16, 16),
            (HiloWeights::F16, true, _) => ("inkling2_gemm_hilo_h16_r1", 16, 16, 8),
            (HiloWeights::F16, false, true) => ("inkling2_gemm_hilo_h16_n32", 32, 32, 32),
            (HiloWeights::F16, false, false) => ("inkling2_gemm_hilo_h16", 32, 16, 16),
        };
        let (module, src, suffix) = self.inkling2_hilo_target();
        let sym = format!("{base}{suffix}");
        self.ensure_kernel(module, src, &sym)?;
        let w = HlPtrs::of(problems.iter().map(|p| p.w));
        let x = HlPtrs::of(problems.iter().map(|p| p.x));
        let y = HlPtrs::of(problems.iter().map(|p| p.y));
        let (mi, ki, ni) = (m as i32, k as i32, n as i32);
        let ks = split_k(k);
        let mut params: Vec<*mut c_void> = vec![
            &w as *const _ as *mut c_void,
            &x as *const _ as *mut c_void,
            &y as *const _ as *mut c_void,
            &mi as *const _ as *mut c_void,
            &ki as *const _ as *mut c_void,
            &ni as *const _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            &sym,
            [
                m.div_ceil(m_tile) as u32,
                n.div_ceil(n_tile) as u32,
                problems.len() as u32,
            ],
            [32, ks as u32, 1],
            red_bytes(ks, accs),
            &mut params,
            || hl_gemm_blob(&w, &x, &y, mi, ki, ni),
        )
    }

    /// Owned form of the attention-sink projection: `y [1, 24] = x [1, 2304] . w [24, 2304]^T`
    /// through [`INKLING2_HILO_SINK_GFX11_SYMBOL`], bitwise the `P = 1` row of
    /// [`Self::inkling2_gemm_hilo_f32`] at that shape. Explicit pointers, constant shape: any
    /// other `(m, k, n)`, a non-gfx11 card or a missing operand extent is an error, never a
    /// fallback. The incumbent launcher and symbol are untouched.
    pub fn inkling2_gemm_hilo_f32_r1_owned(
        &mut self,
        problem: &Inkling2HiloGemm<'_>,
        m: usize,
        k: usize,
        n: usize,
    ) -> HipResult<()> {
        if (m, k, n) != (INKLING2_HILO_SINK_M, INKLING2_HILO_SINK_K, 1) {
            return Err(HipError::new(
                0,
                &format!(
                    "inkling2_gemm_hilo_f32_r1_owned: shape m={m} k={k} n={n} is not the sink ({INKLING2_HILO_SINK_M}, {INKLING2_HILO_SINK_K}, 1)"
                ),
            ));
        }
        if HiloWeights::of(problem.w) != Some(HiloWeights::F32) {
            return Err(HipError::new(
                0,
                "inkling2_gemm_hilo_f32_r1_owned: the sink weight is F32",
            ));
        }
        if self.arch_caps.has_wmma_w32_gfx12() || !self.arch_caps.has_wmma_w32() {
            return Err(HipError::new(
                0,
                &format!(
                    "inkling2_gemm_hilo_f32_r1_owned: gfx11 wave32 WMMA only, not {}",
                    self.arch
                ),
            ));
        }
        self.inkling2_hilo_check(
            "inkling2_gemm_hilo_f32_r1_owned",
            1,
            m,
            k,
            n,
            &[
                (problem.w, m * k, true),
                (problem.x, n * k, true),
                (problem.y, n * m, false),
            ],
        )?;
        self.bind_thread()?;
        self.ensure_kernel(
            INKLING2_HILO_SINK_GFX11_MODULE,
            INKLING2_HILO_SINK_GFX11_HIP_SRC,
            INKLING2_HILO_SINK_GFX11_SYMBOL,
        )?;
        let w = problem.w.buf.as_ptr() as *const c_void;
        let x = problem.x.buf.as_ptr() as *const c_void;
        let y = problem.y.buf.as_ptr() as *const c_void;
        let mut params: Vec<*mut c_void> = vec![
            &w as *const _ as *mut c_void,
            &x as *const _ as *mut c_void,
            &y as *const _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            INKLING2_HILO_SINK_GFX11_SYMBOL,
            [(INKLING2_HILO_SINK_M.div_ceil(16)) as u32, 1, 1],
            [32, INKLING2_HILO_SINK_KS as u32, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(w);
                b.push_ptr(x);
                b.push_ptr(y);
                b
            },
        )
    }

    /// Exact-gfx1151 / gfx1201 flat form of the one-row [`Self::inkling2_gemm_hilo_f32`] (`n == 1`): the
    /// F32-weight kernel ([`INKLING2_GEMM_HILO_F32_R1_FLAT_GFX11`] / [`INKLING2_GEMM_HILO_F32_R1_FLAT_GFX12`]:
    /// sink, dynamic taps) or the compact-F16-weight kernel ([`INKLING2_GEMM_HILO_H16_R1_FLAT_GFX11`] /
    /// [`INKLING2_GEMM_HILO_H16_R1_FLAT_GFX12`]: controller down) of the card, the incumbent r1 arithmetic with
    /// every root a separate kernel parameter. Same grid, block, dynamic LDS and kernarg bytes as the incumbent
    /// r1 launch; any other card or row count is an error, never a fallback. The incumbent launcher and symbol
    /// are untouched.
    pub fn inkling2_gemm_hilo_r1_flat(
        &mut self,
        problems: &[Inkling2HiloGemm<'_>],
        m: usize,
        k: usize,
        n: usize,
        wfmt: HiloWeights,
    ) -> HipResult<()> {
        const WHAT: &str = "inkling2_gemm_hilo_r1_flat";
        let obj = self.inkling2_hilo_flat_object(WHAT)?;
        let sym = obj.r1(wfmt);
        if n != 1 {
            return Err(HipError::new(
                0,
                &format!("{WHAT}: one activation row only, n={n}"),
            ));
        }
        let mut ext = Vec::with_capacity(problems.len() * 3);
        for p in problems {
            ext.extend([(p.w, m * k, true), (p.x, n * k, true), (p.y, n * m, false)]);
        }
        self.inkling2_hilo_check(WHAT, problems.len(), m, k, n, &ext)?;
        self.bind_thread()?;
        self.ensure_kernel(obj.module, obj.src, sym)?;
        let w = HlPtrs::of(problems.iter().map(|p| p.w));
        let x = HlPtrs::of(problems.iter().map(|p| p.x));
        let y = HlPtrs::of(problems.iter().map(|p| p.y));
        let (mi, ki, ni) = (m as i32, k as i32, n as i32);
        let ks = split_k(k);
        let mut params = hl_flat_params(&[&w, &x, &y], &mi, &ki, &ni);
        self.launch_maybe_blob(
            sym,
            [m.div_ceil(16) as u32, 1, problems.len() as u32],
            [32, ks as u32, 1],
            red_bytes(ks, 8),
            &mut params,
            || hl_gemm_blob(&w, &x, &y, mi, ki, ni),
        )
    }

    /// The flat object of this card: exact gfx1151 or exact gfx1201 only.
    fn inkling2_hilo_flat_object(&self, what: &str) -> HipResult<HiloFlatObject> {
        if self.arch_caps.is_gfx1151() {
            Ok(HiloFlatObject {
                module: INKLING2_HILO_FLAT_GFX11_MODULE,
                src: INKLING2_HILO_FLAT_GFX11_HIP_SRC,
                r1_f32: INKLING2_GEMM_HILO_F32_R1_FLAT_GFX11,
                r1_h16: INKLING2_GEMM_HILO_H16_R1_FLAT_GFX11,
                blend: INKLING2_CONTROL_UP_BLEND_HILO_FLAT_GFX11,
            })
        } else if self.arch_caps.is_gfx1201() {
            Ok(HiloFlatObject {
                module: INKLING2_HILO_FLAT_GFX12_MODULE,
                src: INKLING2_HILO_FLAT_GFX12_HIP_SRC,
                r1_f32: INKLING2_GEMM_HILO_F32_R1_FLAT_GFX12,
                r1_h16: INKLING2_GEMM_HILO_H16_R1_FLAT_GFX12,
                blend: INKLING2_CONTROL_UP_BLEND_HILO_FLAT_GFX12,
            })
        } else {
            Err(HipError::new(
                0,
                &format!("{what}: exact gfx1151 or gfx1201 only, not {}", self.arch),
            ))
        }
    }

    /// Controller tail for every problem `z` over `n` rows: `a = G g`,
    /// `f = F g` (`G`, `F` the compact F16 `[m, k]` gain / forget weights, `g` F32
    /// `[n, k]`), then `out = cur - tanh(f) cur + tanh(a) msg` (`[n, m]`). hi/lo F16
    /// WMMA (see the module docs); gfx12 / gfx11, `k % 16 == 0`, 16-byte aligned
    /// weights and `g`, contiguous rows. An F32 weight is an error: the controllers
    /// have exactly one backing.
    pub fn inkling2_control_up_blend_hilo(
        &mut self,
        problems: &[Inkling2HiloBlend<'_>],
        m: usize,
        k: usize,
        n: usize,
    ) -> HipResult<()> {
        let wfmt = hilo_weights(
            "inkling2_control_up_blend_hilo",
            problems.iter().flat_map(|p| [p.gain_w, p.forget_w]),
        )?;
        if wfmt != HiloWeights::F16 {
            return Err(HipError::new(
                0,
                "inkling2_control_up_blend_hilo: gain / forget weights must be the compact F16 backing",
            ));
        }
        if let Some(r) = self.owned_hilo_blend(problems, m, k, n) {
            return r;
        }
        let mut ext = Vec::with_capacity(problems.len() * 6);
        for p in problems {
            ext.extend([
                (p.gain_w, m * k, true),
                (p.forget_w, m * k, true),
                (p.g, n * k, true),
                (p.cur, n * m, false),
                (p.msg, n * m, false),
                (p.out, n * m, false),
            ]);
        }
        self.inkling2_hilo_check(
            "inkling2_control_up_blend_hilo",
            problems.len(),
            m,
            k,
            n,
            &ext,
        )?;
        self.bind_thread()?;
        let (module, src, suffix) = self.inkling2_hilo_target();
        let sym = format!("inkling2_control_up_blend_hilo{suffix}");
        self.ensure_kernel(module, src, &sym)?;
        let gw = HlPtrs::of(problems.iter().map(|p| p.gain_w));
        let fw = HlPtrs::of(problems.iter().map(|p| p.forget_w));
        let g = HlPtrs::of(problems.iter().map(|p| p.g));
        let cur = HlPtrs::of(problems.iter().map(|p| p.cur));
        let msg = HlPtrs::of(problems.iter().map(|p| p.msg));
        let out = HlPtrs::of(problems.iter().map(|p| p.out));
        let (mi, ki, ni) = (m as i32, k as i32, n as i32);
        let ks = split_k(k);
        let mut params: Vec<*mut c_void> = vec![
            &gw as *const _ as *mut c_void,
            &fw as *const _ as *mut c_void,
            &g as *const _ as *mut c_void,
            &cur as *const _ as *mut c_void,
            &msg as *const _ as *mut c_void,
            &out as *const _ as *mut c_void,
            &mi as *const _ as *mut c_void,
            &ki as *const _ as *mut c_void,
            &ni as *const _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            &sym,
            [
                m.div_ceil(16) as u32,
                n.div_ceil(16) as u32,
                problems.len() as u32,
            ],
            [32, ks as u32, 1],
            red_bytes(ks, 16),
            &mut params,
            || hl_blend_blob([&gw, &fw, &g, &cur, &msg, &out], mi, ki, ni),
        )
    }

    /// Exact-gfx1151 / gfx1201 flat form of [`Self::inkling2_control_up_blend_hilo`]: the
    /// [`INKLING2_CONTROL_UP_BLEND_HILO_FLAT_GFX11`] kernel, the incumbent arithmetic with every root a
    /// separate kernel parameter. Same grid, block, dynamic LDS and kernarg bytes as the incumbent launch; any
    /// other card is an error, never a fallback.
    pub fn inkling2_control_up_blend_hilo_flat(
        &mut self,
        problems: &[Inkling2HiloBlend<'_>],
        m: usize,
        k: usize,
        n: usize,
    ) -> HipResult<()> {
        const WHAT: &str = "inkling2_control_up_blend_hilo_flat";
        let obj = self.inkling2_hilo_flat_object(WHAT)?;
        let wfmt = hilo_weights(WHAT, problems.iter().flat_map(|p| [p.gain_w, p.forget_w]))?;
        if wfmt != HiloWeights::F16 {
            return Err(HipError::new(
                0,
                &format!("{WHAT}: gain / forget weights must be the compact F16 backing"),
            ));
        }
        let mut ext = Vec::with_capacity(problems.len() * 6);
        for p in problems {
            ext.extend([
                (p.gain_w, m * k, true),
                (p.forget_w, m * k, true),
                (p.g, n * k, true),
                (p.cur, n * m, false),
                (p.msg, n * m, false),
                (p.out, n * m, false),
            ]);
        }
        self.inkling2_hilo_check(WHAT, problems.len(), m, k, n, &ext)?;
        self.bind_thread()?;
        self.ensure_kernel(obj.module, obj.src, obj.blend)?;
        let gw = HlPtrs::of(problems.iter().map(|p| p.gain_w));
        let fw = HlPtrs::of(problems.iter().map(|p| p.forget_w));
        let g = HlPtrs::of(problems.iter().map(|p| p.g));
        let cur = HlPtrs::of(problems.iter().map(|p| p.cur));
        let msg = HlPtrs::of(problems.iter().map(|p| p.msg));
        let out = HlPtrs::of(problems.iter().map(|p| p.out));
        let (mi, ki, ni) = (m as i32, k as i32, n as i32);
        let ks = split_k(k);
        let mut params = hl_flat_params(&[&gw, &fw, &g, &cur, &msg, &out], &mi, &ki, &ni);
        self.launch_maybe_blob(
            obj.blend,
            [
                m.div_ceil(16) as u32,
                n.div_ceil(16) as u32,
                problems.len() as u32,
            ],
            [32, ks as u32, 1],
            red_bytes(ks, 16),
            &mut params,
            || hl_blend_blob([&gw, &fw, &g, &cur, &msg, &out], mi, ki, ni),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_k_keeps_sixteen_steps_per_wave() {
        assert_eq!(split_k(64), 1);
        assert_eq!(split_k(2304), 8);
        assert_eq!(split_k(4608), 8);
        assert_eq!(split_k(512), 2);
        for k in (16..=8192).step_by(16) {
            let ks = split_k(k);
            assert!((1..=8).contains(&ks));
            assert!(ks == 1 || k / 16 / ks >= 16);
        }
    }

    #[test]
    fn reduction_fits_lds() {
        assert_eq!(red_bytes(1, 32), 0);
        assert!(red_bytes(8, 32) <= 64 * 1024);
    }

    fn table(base: usize) -> HlPtrs {
        let mut p = [std::ptr::null::<c_void>(); INKLING2_HILO_MAX_PROBLEMS];
        for (z, slot) in p.iter_mut().enumerate() {
            *slot = (base + 0x1000 * z) as *const c_void;
        }
        HlPtrs(p)
    }

    fn le64(b: &[u8], at: usize) -> u64 {
        u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
    }

    fn le32(b: &[u8], at: usize) -> i32 {
        i32::from_le_bytes(b[at..at + 4].try_into().unwrap())
    }

    /// The shared kernarg builders emit the incumbent's byte layout (three / six four-pointer tables at 32 B
    /// strides, then M, K, N), which is what the flat kernels' separate parameters sit at.
    #[test]
    fn kernarg_images_are_the_incumbent_table_layout() {
        let (w, x, y) = (table(0x1_0000), table(0x2_0000), table(0x3_0000));
        let blob = hl_gemm_blob(&w, &x, &y, 64, 4608, 1);
        let b = blob.as_bytes();
        assert_eq!(b.len(), 108);
        for (s, set) in [&w, &x, &y].into_iter().enumerate() {
            for z in 0..INKLING2_HILO_MAX_PROBLEMS {
                assert_eq!(le64(b, 32 * s + 8 * z), set.0[z] as u64, "set {s} slot {z}");
            }
        }
        assert_eq!([le32(b, 96), le32(b, 100), le32(b, 104)], [64, 4608, 1]);

        let sets = [
            table(0x1_0000),
            table(0x2_0000),
            table(0x3_0000),
            table(0x4_0000),
            table(0x5_0000),
            table(0x6_0000),
        ];
        let blob = hl_blend_blob(
            [&sets[0], &sets[1], &sets[2], &sets[3], &sets[4], &sets[5]],
            2304,
            64,
            1,
        );
        let b = blob.as_bytes();
        assert_eq!(b.len(), 204);
        for (s, set) in sets.iter().enumerate() {
            for z in 0..INKLING2_HILO_MAX_PROBLEMS {
                assert_eq!(le64(b, 32 * s + 8 * z), set.0[z] as u64, "set {s} slot {z}");
            }
        }
        assert_eq!([le32(b, 192), le32(b, 196), le32(b, 200)], [2304, 64, 1]);
    }

    /// The kernelParams view of a flat launch dereferences, parameter by parameter, to the very bytes of the
    /// kernarg image (pointer slot `i` at `8 i`, M / K / N after the tables).
    #[test]
    fn flat_params_dereference_to_the_kernarg_image() {
        let (w, x, y) = (table(0x1_0000), table(0x2_0000), table(0x3_0000));
        let (m, k, n) = (32i32, 2304i32, 1i32);
        let params = hl_flat_params(&[&w, &x, &y], &m, &k, &n);
        assert_eq!(params.len(), 15);
        let blob = hl_gemm_blob(&w, &x, &y, m, k, n);
        let b = blob.as_bytes();
        for (i, p) in params.iter().enumerate().take(12) {
            // SAFETY: every parameter points at a live `*const c_void` slot of a table above.
            assert_eq!(unsafe { *(*p as *const u64) }, le64(b, 8 * i), "param {i}");
        }
        for (i, (p, off)) in params[12..].iter().zip([96, 100, 104]).enumerate() {
            // SAFETY: the last three parameters point at the live i32s above.
            assert_eq!(unsafe { *(*p as *const i32) }, le32(b, off), "int {i}");
        }
        let sets = [
            table(0x1_0000),
            table(0x2_0000),
            table(0x3_0000),
            table(0x4_0000),
            table(0x5_0000),
            table(0x6_0000),
        ];
        let refs = [&sets[0], &sets[1], &sets[2], &sets[3], &sets[4], &sets[5]];
        let params = hl_flat_params(&refs, &2304, &64, &1);
        assert_eq!(params.len(), 27);
        let blob = hl_blend_blob(refs, 2304, 64, 1);
        let b = blob.as_bytes();
        for (i, p) in params.iter().enumerate().take(24) {
            // SAFETY: as above.
            assert_eq!(
                unsafe { *(*p as *const u64) },
                le64(b, 8 * i),
                "blend param {i}"
            );
        }
    }

    /// Explicit parameters of `kernel` in `src` with their C ABI byte offsets (pointer: 8 B aligned, int: 4 B).
    fn kernel_params(src: &str, kernel: &str) -> Vec<(String, usize)> {
        let at = src
            .find(&format!("void {kernel}("))
            .expect("kernel in source");
        let rest = &src[at + "void ".len() + kernel.len() + 1..];
        let decl = &rest[..rest.find(')').unwrap()];
        let mut off = 0usize;
        let mut out = Vec::new();
        for p in decl.split(',') {
            let p = p.trim();
            let name = p.rsplit([' ', '*']).next().unwrap().to_owned();
            let size = if p.contains('*') { 8 } else { 4 };
            off = off.next_multiple_of(size);
            out.push((name, off));
            off += size;
        }
        out
    }

    /// The flat kernels declare the incumbent table slots as separate parameters at the incumbent's offsets.
    #[test]
    fn flat_kernel_signatures_sit_at_the_incumbent_offsets() {
        let gemm = kernel_params(
            INKLING2_HILO_FLAT_GFX11_HIP_SRC,
            INKLING2_GEMM_HILO_F32_R1_FLAT_GFX11,
        );
        let want_gemm: Vec<(String, usize)> = ["W", "X", "Y"]
            .iter()
            .flat_map(|t| (0..4).map(move |z| format!("{t}{z}")))
            .chain(["M", "K", "N"].map(String::from))
            .zip((0..12).map(|i| 8 * i).chain([96, 100, 104]))
            .collect();
        assert_eq!(gemm, want_gemm);

        let h16 = kernel_params(
            INKLING2_HILO_FLAT_GFX11_HIP_SRC,
            INKLING2_GEMM_HILO_H16_R1_FLAT_GFX11,
        );
        assert_eq!(h16, want_gemm);

        let blend = kernel_params(
            INKLING2_HILO_FLAT_GFX11_HIP_SRC,
            INKLING2_CONTROL_UP_BLEND_HILO_FLAT_GFX11,
        );
        let want: Vec<(String, usize)> = ["G", "F", "X", "C", "S", "O"]
            .iter()
            .flat_map(|t| (0..4).map(move |z| format!("{t}{z}")))
            .chain(["M", "K", "N"].map(String::from))
            .zip((0..24).map(|i| 8 * i).chain([192, 196, 200]))
            .collect();
        assert_eq!(blend, want);

        // The incumbent's by-value tables occupy exactly those slots: G, F, X, CUR, MSG, OUT.
        let inc = INKLING2_HILO_GFX11_HIP_SRC;
        assert!(inc.contains(
            "inkling2_gemm_hilo_f32_r1_gfx11(HlPtrs W, HlPtrs X, HlPtrs Y, int M, int K, int N)"
        ));
        assert!(inc.contains("HlPtrs G, HlPtrs F, HlPtrs X, HlPtrs CUR, HlPtrs MSG, HlPtrs OUT, int M, int K, int N)"));
    }

    /// `hl_split` and `hl_tile` of the flat source are a literal copy of the incumbent gfx11 source.
    #[test]
    fn flat_arithmetic_source_is_the_incumbent_copy() {
        let span = |src: &str, end: &str| -> String {
            let a = src
                .find("// v = hi + lo / 2048, hi = f16(v)")
                .expect("hl_split");
            let b = src.find(end).expect("end marker");
            src[a..b].trim().to_owned()
        };
        let inc = span(
            INKLING2_HILO_GFX11_HIP_SRC,
            "// Y_z [N, M] = X_z [N, K] . W_z [M, K]^T, z = blockIdx.z",
        );
        let flat = span(
            INKLING2_HILO_FLAT_GFX11_HIP_SRC,
            "// ---- F16-weight sibling of hl_tile",
        );
        assert!(
            inc.contains("hl_tile") && inc.contains("__builtin_amdgcn_wmma_f32_16x16x16_f16_w32")
        );
        assert_eq!(inc, flat);

        // The F16-weight sibling (compact controller backing), from its typedefs through hl_tile_h16.
        let h16 = |src: &str, end: &str| -> String {
            let a = src
                .find("typedef unsigned short __attribute__((ext_vector_type(16))) u16x16_t;")
                .expect("h16 typedefs");
            let b = src.find(end).expect("end marker");
            src[a..b].trim().to_owned()
        };
        let inc = h16(
            INKLING2_HILO_GFX11_HIP_SRC,
            "// Y_z [N, M] = X_z [N, K] . W_z [M, K]^T (W_z F16), z = blockIdx.z",
        );
        let flat = h16(INKLING2_HILO_FLAT_GFX11_HIP_SRC, "// Scalar-kept root");
        assert!(inc.contains("hl_tile_h16") && inc.contains("hl_weight_h16"));
        assert_eq!(inc, flat);
    }

    /// Tile parameters, epilogues and launch bounds of the flat kernels are the incumbent's.
    #[test]
    fn flat_kernels_instantiate_the_incumbent_tiles() {
        let flat = INKLING2_HILO_FLAT_GFX11_HIP_SRC;
        assert!(flat.contains(
            "hl_tile<1, 1, 1, 4>(w, ink_pick4(X0, X1, X2, X3, z), M, K, N, row0, col0, acc, red)"
        ));
        assert!(flat.contains(
            "hl_tile_h16<1, 1, 1, 4>(w, ink_pick4(X0, X1, X2, X3, z), M, K, N, row0, col0, acc, red)"
        ));
        assert!(flat.contains(
            "hl_tile_h16<1, 1, 2, 2>(w, ink_pick4(X0, X1, X2, X3, z), M, K, N, row0, col0, acc, red)"
        ));
        assert_eq!(flat.matches("__launch_bounds__(256)").count(), 3);
        let inc = INKLING2_HILO_GFX11_HIP_SRC;
        assert!(inc.contains("hl_gemm<1, 1, 4>(W, X, Y, M, K, N, red)"));
        assert!(inc.contains("hl_tile_h16<1, 1, 2, 2>(w, X.p[z], M, K, N, row0, col0, acc, red)"));
        assert!(inc.contains("hl_gemm_h16<1, 1, 4>(W, X, Y, M, K, N, red)"));
        // The blend epilogue is the incumbent's text; the r1 store is the incumbent's `hl_gemm` store at
        // `TM = TN = 1`.
        for line in [
            "out[i] = c - f * c + a * msg[i];",
            "const float f = tanhf(acc[1][0][0][j]);",
            "const float a = tanhf(acc[0][0][0][j]);",
        ] {
            assert!(flat.contains(line) && inc.contains(line), "{line}");
        }
        assert!(flat.contains("if (n < N) y[(size_t)n * M + m] = acc[0][0][0][j];"));
        assert!(inc.contains("if (n < N) y[(size_t)n * M + m] = acc[0][tm][tn][j];"));
        // Dynamic LDS: ks - 1 waves of NW * TM * TN * 8 accumulators per lane.
        assert_eq!(red_bytes(split_k(4608), 8), 7 * 8 * 32 * 4);
        assert_eq!(red_bytes(split_k(2304), 8), 7 * 8 * 32 * 4);
        assert_eq!(red_bytes(split_k(64), 16), 0);
    }

    /// The gfx12 flat object is the stock gfx12 hi/lo source byte for byte with the three flat kernels
    /// appended (the incumbent kernels stay in the object, so the incumbent text is the prefix).
    #[test]
    fn gfx12_flat_source_is_the_stock_source_plus_the_flat_kernels() {
        let flat = INKLING2_HILO_FLAT_GFX12_HIP_SRC;
        assert!(flat.starts_with(INKLING2_HILO_HIP_SRC));
        let tail = &flat[INKLING2_HILO_HIP_SRC.len()..];
        for sym in [
            INKLING2_GEMM_HILO_F32_R1_FLAT_GFX12,
            INKLING2_GEMM_HILO_H16_R1_FLAT_GFX12,
            INKLING2_CONTROL_UP_BLEND_HILO_FLAT_GFX12,
        ] {
            assert_eq!(tail.matches(&format!("void {sym}(")).count(), 1, "{sym}");
        }
        assert!(!INKLING2_HILO_HIP_SRC.contains("_flat_gfx12"));
        assert_eq!(tail.matches("__launch_bounds__(256)").count(), 3);
        // Tile parameters and epilogues of the incumbent kernels.
        let inc = INKLING2_HILO_HIP_SRC;
        assert!(tail.contains("hl_tile<1, 1, 1, 4>("));
        assert!(tail.contains("hl_tile_h16<1, 1, 1, 4>("));
        assert!(tail.contains("hl_tile_h16<1, 1, 2, 4>("));
        assert!(
            inc.contains("hl_gemm<1, 1, 4>(W, X, Y, M, K, N, red)")
                && inc.contains("hl_gemm_h16<1, 1, 4>(W, X, Y, M, K, N, red)")
                && inc.contains("hl_tile_h16<1, 1, 2, 4>(")
        );
        for line in [
            "out[i] = c - f * c + a * msg[i];",
            "const float f = tanhf(acc[1][0][0][j]);",
            "const float a = tanhf(acc[0][0][0][j]);",
        ] {
            assert!(tail.contains(line) && inc.contains(line), "{line}");
        }
    }

    /// The source text is pinned: a change moves the loaded object away from the certified fixture.
    #[test]
    fn gfx12_flat_source_digest_is_pinned() {
        use sha2::{Digest, Sha256};
        let d = Sha256::digest(INKLING2_HILO_FLAT_GFX12_HIP_SRC.as_bytes());
        let hex: String = d.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(
            hex,
            "5bd108de2b2063f1f958537b06d645aa7d3300aada86e2198ac3e7d11117024c"
        );
    }

    /// The gfx12 flat kernels declare the incumbent table slots as separate parameters at the incumbent's
    /// offsets (kernarg 108 B and 204 B, the same images the shared blob builders emit).
    #[test]
    fn gfx12_flat_kernel_signatures_sit_at_the_incumbent_offsets() {
        let gemm = kernel_params(
            INKLING2_HILO_FLAT_GFX12_HIP_SRC,
            INKLING2_GEMM_HILO_F32_R1_FLAT_GFX12,
        );
        let want: Vec<(String, usize)> = ["W", "X", "Y"]
            .iter()
            .flat_map(|t| (0..4).map(move |z| format!("{t}{z}")))
            .chain(["M", "K", "N"].map(String::from))
            .zip((0..12).map(|i| 8 * i).chain([96, 100, 104]))
            .collect();
        assert_eq!(gemm, want);
        let h16 = kernel_params(
            INKLING2_HILO_FLAT_GFX12_HIP_SRC,
            INKLING2_GEMM_HILO_H16_R1_FLAT_GFX12,
        );
        assert_eq!(h16, want);
        let blend = kernel_params(
            INKLING2_HILO_FLAT_GFX12_HIP_SRC,
            INKLING2_CONTROL_UP_BLEND_HILO_FLAT_GFX12,
        );
        let want: Vec<(String, usize)> = ["G", "F", "X", "C", "S", "O"]
            .iter()
            .flat_map(|t| (0..4).map(move |z| format!("{t}{z}")))
            .chain(["M", "K", "N"].map(String::from))
            .zip((0..24).map(|i| 8 * i).chain([192, 196, 200]))
            .collect();
        assert_eq!(blend, want);
        let inc = INKLING2_HILO_HIP_SRC;
        assert!(inc.contains(
            "inkling2_gemm_hilo_f32_r1(HlPtrs W, HlPtrs X, HlPtrs Y, int M, int K, int N)"
        ));
        assert!(inc.contains("HlPtrs G, HlPtrs F, HlPtrs X, HlPtrs CUR, HlPtrs MSG, HlPtrs OUT, int M, int K, int N)"));
    }
}
