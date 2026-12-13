// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

// gfx11 (RDNA3.5, gfx1151) owned hi/lo F32 decode kernels, by-value root flattening.
//
// The incumbent r1 projection and controller up+blend (inkling2_hilo.rs INKLING2_HILO_GFX11_HIP_SRC) take
// their roots as by-value four-pointer tables (`HlPtrs`) indexed with the workgroup's z id; the compiler lowers
// that to a kernarg load at a computed offset, which `railgun-cert` cannot root (`base-memory-derived`). Here
// every root is a SEPARATE 8-byte kernel parameter at exactly the byte offset the incumbent's table slot
// occupies (W[z] at 8 z, X[z] at 32 + 8 z, Y[z] at 64 + 8 z, M/K/N at 96/100/104; blend: six tables at 32 i,
// M/K/N at 192/196/200), read at a constant offset; `z` only selects among the already-loaded scalar values.
// The kernarg image, grid, block and dynamic LDS of every launch are byte-identical to the incumbent's.
//
// Arithmetic is the incumbent's, verbatim: `hl_split` and `hl_tile` below are a literal copy of the gfx11
// source, instantiated with the incumbent's tile parameters (down/r1: <1, 1, 1, 4>; blend: <1, 1, 2, 2>), the
// same epilogue and the same wave-ordered split-K LDS sum, so each output element runs the same WMMA chain on
// the same hardware instruction path.

#include <hip/hip_runtime.h>

typedef _Float16 __attribute__((ext_vector_type(16))) half16_t;
typedef float __attribute__((ext_vector_type(8))) float8_t;
typedef float __attribute__((ext_vector_type(4))) f32x4_t;

#define HL_LO_SCALE 2048.0f
#define HL_LO_INV (1.0f / 2048.0f)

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

// ---- F16-weight sibling of hl_tile (compact controller backing; literal copy of the incumbent gfx11
// hl_tile_h16): the stored halves are the WMMA B operand, widened in the matrix unit, lo = 0. ----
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

// Scalar-kept root: the empty asm pins the value in an SGPR at its constant kernarg offset, so the select
// below never re-reads kernarg memory at a z-computed offset. The roots are device-global buffers and the
// pin is taken on the address-space-1 pointer, so every operand access stays `global_*` like the
// incumbent's (a generic pointer through the asm would turn them into `flat_*`).
template <class T>
__device__ __forceinline__ T* ink_kv(T* v)
{
    __attribute__((address_space(1))) T* g = (__attribute__((address_space(1))) T*)v;
    asm("" : "+s"(g));
    return (T*)g;
}

// The z-th of four already-loaded roots (z in 0..3; the host admits one to four problems).
template <class T>
__device__ __forceinline__ T ink_pick4(T p0, T p1, T p2, T p3, int z)
{
    p0 = ink_kv(p0); p1 = ink_kv(p1); p2 = ink_kv(p2); p3 = ink_kv(p3);
    T r = p3;
    r = (z == 2) ? p2 : r; r = (z == 1) ? p1 : r; r = (z == 0) ? p0 : r;
    return r;
}

// One activation row (N == 1): Y_z [N, M] = X_z [N, K] . W_z [M, K]^T. Grid (ceil(M / 16), 1, problems),
// block (32, split-K waves). Incumbent: inkling2_gemm_hilo_f32_r1_gfx11 (hl_gemm<1, 1, 4>); kernarg 104 B.
__launch_bounds__(256)
extern "C" __global__ void inkling2_gemm_hilo_f32_r1_flat_gfx11(
    const float* W0, const float* W1, const float* W2, const float* W3,
    const float* X0, const float* X1, const float* X2, const float* X3,
    float* Y0, float* Y1, float* Y2, float* Y3, int M, int K, int N)
{
    extern __shared__ float red[];
    const int z = blockIdx.z;
    const int row0 = blockIdx.x * 16;
    const int col0 = blockIdx.y * 16;
    const float* w[1] = {ink_pick4(W0, W1, W2, W3, z)};
    float8_t acc[1][1][1];
    hl_tile<1, 1, 1, 4>(w, ink_pick4(X0, X1, X2, X3, z), M, K, N, row0, col0, acc, red);
    if (threadIdx.y != 0) return;
    float* y = ink_pick4(Y0, Y1, Y2, Y3, z);
    const int lm = threadIdx.x & 15;
    const int kg = threadIdx.x >> 4;
    const int m = row0 + lm;
    if (m >= M) return;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int n = col0 + 2 * j + kg;
        if (n < N) y[(size_t)n * M + m] = acc[0][0][0][j];
    }
}

// The same one-row projection with compact F16 weights (the loop controller down): W_z is the stored halves.
// Incumbent: inkling2_gemm_hilo_h16_r1_gfx11 (hl_gemm_h16<1, 1, 4>); kernarg 104 B.
__launch_bounds__(256)
extern "C" __global__ void inkling2_gemm_hilo_h16_r1_flat_gfx11(
    const _Float16* W0, const _Float16* W1, const _Float16* W2, const _Float16* W3,
    const float* X0, const float* X1, const float* X2, const float* X3,
    float* Y0, float* Y1, float* Y2, float* Y3, int M, int K, int N)
{
    extern __shared__ float red[];
    const int z = blockIdx.z;
    const int row0 = blockIdx.x * 16;
    const int col0 = blockIdx.y * 16;
    const _Float16* w[1] = {ink_pick4(W0, W1, W2, W3, z)};
    float8_t acc[1][1][1];
    hl_tile_h16<1, 1, 1, 4>(w, ink_pick4(X0, X1, X2, X3, z), M, K, N, row0, col0, acc, red);
    if (threadIdx.y != 0) return;
    float* y = ink_pick4(Y0, Y1, Y2, Y3, z);
    const int lm = threadIdx.x & 15;
    const int kg = threadIdx.x >> 4;
    const int m = row0 + lm;
    if (m >= M) return;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int n = col0 + 2 * j + kg;
        if (n < N) y[(size_t)n * M + m] = acc[0][0][0][j];
    }
}

// Controller tail over rows: a = G_z . g_z, f = F_z . g_z (both [N, M]; G, F the compact F16 [M, K]
// gain / forget weights), then out_z = cur_z - tanh(f) * cur_z + tanh(a) * msg_z (inkling2_control_blend_f32).
// Grid (ceil(M / 16), ceil(N / 16), problems), block (32, split-K waves).
// Incumbent: inkling2_control_up_blend_hilo_gfx11 (hl_tile_h16<1, 1, 2, 2>); kernarg 204 B.
__launch_bounds__(256)
extern "C" __global__ void inkling2_control_up_blend_hilo_flat_gfx11(
    const _Float16* G0, const _Float16* G1, const _Float16* G2, const _Float16* G3,
    const _Float16* F0, const _Float16* F1, const _Float16* F2, const _Float16* F3,
    const float* X0, const float* X1, const float* X2, const float* X3,
    const float* C0, const float* C1, const float* C2, const float* C3,
    const float* S0, const float* S1, const float* S2, const float* S3,
    float* O0, float* O1, float* O2, float* O3, int M, int K, int N)
{
    extern __shared__ float red[];
    const int z = blockIdx.z;
    const int row0 = blockIdx.x * 16;
    const int col0 = blockIdx.y * 16;
    const _Float16* w[2] = {ink_pick4(G0, G1, G2, G3, z), ink_pick4(F0, F1, F2, F3, z)};
    float8_t acc[2][1][1];
    hl_tile_h16<1, 1, 2, 2>(w, ink_pick4(X0, X1, X2, X3, z), M, K, N, row0, col0, acc, red);
    if (threadIdx.y != 0) return;
    const int m = row0 + (threadIdx.x & 15);
    if (m >= M) return;
    const float* cur = ink_pick4(C0, C1, C2, C3, z);
    const float* msg = ink_pick4(S0, S1, S2, S3, z);
    float* out = ink_pick4(O0, O1, O2, O3, z);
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
