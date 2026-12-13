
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

// ---- R9700 census closure: by-value root flattening (see receipts/r9cov/CENSUS.md) ----
template <class T>
__device__ __forceinline__ T ink_kv(T v) { asm("" : "+s"(v)); return v; }
template <class T>
__device__ __forceinline__ T ink_pick8(T p0, T p1, T p2, T p3, T p4, T p5, T p6, T p7, int z)
{
    p0 = ink_kv(p0); p1 = ink_kv(p1); p2 = ink_kv(p2); p3 = ink_kv(p3);
    p4 = ink_kv(p4); p5 = ink_kv(p5); p6 = ink_kv(p6); p7 = ink_kv(p7);
    T r = p7;
    r = (z == 6) ? p6 : r; r = (z == 5) ? p5 : r; r = (z == 4) ? p4 : r; r = (z == 3) ? p3 : r;
    r = (z == 2) ? p2 : r; r = (z == 1) ? p1 : r; r = (z == 0) ? p0 : r;
    return r;
}
template <class T>
__device__ __forceinline__ T ink_pick4(T p0, T p1, T p2, T p3, int z)
{
    p0 = ink_kv(p0); p1 = ink_kv(p1); p2 = ink_kv(p2); p3 = ink_kv(p3);
    T r = p3;
    r = (z == 2) ? p2 : r; r = (z == 1) ? p1 : r; r = (z == 0) ? p0 : r;
    return r;
}

__launch_bounds__(256)
extern "C" __global__ void inkling2_gemm_hilo_f32_r1_flat_gfx12(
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
        const int n = col0 + 8 * kg + j;
        if (n < N) y[(size_t)n * M + m] = acc[0][0][0][j];
    }
}

// The compact-F16 controller down: the stored halves are the WMMA B operand (hl_weight_h16), the rest is the
// F32 flat kernel's tile, store and split-K order.
__launch_bounds__(256)
extern "C" __global__ void inkling2_gemm_hilo_h16_r1_flat_gfx12(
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
        const int n = col0 + 8 * kg + j;
        if (n < N) y[(size_t)n * M + m] = acc[0][0][0][j];
    }
}

__launch_bounds__(256)
extern "C" __global__ void inkling2_control_up_blend_hilo_flat_gfx12(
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
    hl_tile_h16<1, 1, 2, 4>(w, ink_pick4(X0, X1, X2, X3, z), M, K, N, row0, col0, acc, red);
    if (threadIdx.y != 0) return;
    const int m = row0 + (threadIdx.x & 15);
    if (m >= M) return;
    const float* cur = ink_pick4(C0, C1, C2, C3, z);
    const float* msg = ink_pick4(S0, S1, S2, S3, z);
    float* out = ink_pick4(O0, O1, O2, O3, z);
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
