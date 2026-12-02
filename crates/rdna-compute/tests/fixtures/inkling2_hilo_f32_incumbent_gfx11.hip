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

// Controller tail over rows: a = G_z . g_z, f = F_z . g_z (both [N, M]), then
// out_z = cur_z - tanh(f) * cur_z + tanh(a) * msg_z (inkling2_control_blend_f32).
// Grid (ceil(M / 16), ceil(N / 16), problems), block (32, split-K waves).
__launch_bounds__(256)
extern "C" __global__ void inkling2_control_up_blend_hilo_gfx11(
    HlPtrs G, HlPtrs F, HlPtrs X, HlPtrs CUR, HlPtrs MSG, HlPtrs OUT, int M, int K, int N)
{
    extern __shared__ float red[];
    const int z = blockIdx.z;
    const int row0 = blockIdx.x * 16;
    const int col0 = blockIdx.y * 16;
    const float* w[2] = {G.p[z], F.p[z]};
    float8_t acc[2][1][1];
    hl_tile<1, 1, 2, 2>(w, X.p[z], M, K, N, row0, col0, acc, red);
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
