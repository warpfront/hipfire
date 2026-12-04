// SPDX-License-Identifier: Apache-2.0
// hipfire — calibration activation reductions (Tier-1 native Hessian/imatrix).
//
// Two accumulate-in-place reductions over a captured activation block
// x[N, K] (row-major, F32; N = tokens this call, K = linear input dim):
//
//   calib_sumsq_reduce_f32      acc[c]   += Σ_n x[n,c]²          (imatrix / diag(H))
//   calib_hessian_outer_f32     H[i,j]   += Σ_n x[n,i]·x[n,j]    (GPTQ Hessian, K×K)
//
// Both ADD into their destination so the caller accumulates across the whole
// calibration corpus (one call per captured linear per forward). Destinations
// are caller-zeroed once at start.

#include <hip/hip_runtime.h>

// acc[c] += Σ_n x[n,c]².  One thread per column; the inner loop walks rows.
// Threads in a warp cover consecutive columns → coalesced reads of x[n, c..c+31].
extern "C" __global__ void calib_sumsq_reduce_f32(
    const float* __restrict__ x,
    float* __restrict__ acc,
    int N, int K
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= K) return;
    float s = 0.0f;
    for (int n = 0; n < N; n++) {
        float v = x[(long long)n * K + c];
        s += v * v;
    }
    acc[c] += s;
}

// H[i,j] += Σ_n x[n,i]·x[n,j].  Tiled GEMM of A=xᵀ (Aᵢₙ = x[n,i]) by B=x
// (Bₙⱼ = x[n,j]) → C[i,j]. TILE×TILE block computes one output tile, streaming
// the contraction dim N in TILE-row chunks through shared memory.
#define CALIB_TILE 16
extern "C" __global__ void calib_hessian_outer_f32(
    const float* __restrict__ x,
    float* __restrict__ H,
    int N, int K
) {
    __shared__ float As[CALIB_TILE][CALIB_TILE]; // As[t][i] = x[n0+t, i_tile+i]
    __shared__ float Bs[CALIB_TILE][CALIB_TILE]; // Bs[t][j] = x[n0+t, j_tile+j]

    int i = blockIdx.y * CALIB_TILE + threadIdx.y; // output row (channel i)
    int j = blockIdx.x * CALIB_TILE + threadIdx.x; // output col (channel j)

    float acc = 0.0f;
    for (int n0 = 0; n0 < N; n0 += CALIB_TILE) {
        // Cooperative load of the [CALIB_TILE rows × CALIB_TILE cols] tiles.
        int load_i = blockIdx.y * CALIB_TILE + threadIdx.x; // col index for As
        int load_j = blockIdx.x * CALIB_TILE + threadIdx.x; // col index for Bs
        int rA = n0 + threadIdx.y;
        int rB = n0 + threadIdx.y;
        As[threadIdx.y][threadIdx.x] =
            (rA < N && load_i < K) ? x[(long long)rA * K + load_i] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] =
            (rB < N && load_j < K) ? x[(long long)rB * K + load_j] : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int t = 0; t < CALIB_TILE; t++) {
            // As[t][threadIdx.y] = x[n0+t, i] ; Bs[t][threadIdx.x] = x[n0+t, j]
            acc += As[t][threadIdx.y] * Bs[t][threadIdx.x];
        }
        __syncthreads();
    }
    if (i < K && j < K) {
        H[(long long)i * K + j] += acc;
    }
}

// acc[c] += Σ_n w[n]·x[n,c]².  Per-row-weighted column sum-of-squares = the
// diagonal of the weighted Hessian (diag(H̄)). One thread per column.
extern "C" __global__ void calib_sumsq_weighted_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ acc,
    int N, int K
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= K) return;
    float s = 0.0f;
    for (int n = 0; n < N; n++) {
        float v = x[(long long)n * K + c];
        s += w[n] * v * v;
    }
    acc[c] += s;
}

// w[n] += (1/K) Σ_c d[n,c]².  One thread per ROW (token); the inner loop walks
// the K columns. Used by GuidedQuant calibration to turn a linear's output-grad
// block d[N,K] (∂ℓ/∂z) into the per-token Fisher weight w[n] that reweights the
// Hessian. ADDS into w (caller-zeroed) so it can accumulate if needed; for the
// per-batch use the caller passes a fresh w.
extern "C" __global__ void calib_row_meansq_f32(
    const float* __restrict__ d,
    float* __restrict__ w,
    int N, int K
) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    float s = 0.0f;
    for (int c = 0; c < K; c++) {
        float v = d[(long long)n * K + c];
        s += v * v;
    }
    w[n] += s / (float)K;
}

// H[i,j] += Σ_n w[n]·x[n,i]·x[n,j].  The per-row-weighted Hessian (GuidedQuant /
// empirical-Fisher): identical tiling to calib_hessian_outer_f32, but each
// rank-1 contribution x[n,:]x[n,:]ᵀ is scaled by the token weight w[n]. With
// w≡1 this reduces exactly to the unweighted outer product.
extern "C" __global__ void calib_hessian_outer_weighted_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ H,
    int N, int K
) {
    __shared__ float As[CALIB_TILE][CALIB_TILE];
    __shared__ float Bs[CALIB_TILE][CALIB_TILE];

    int i = blockIdx.y * CALIB_TILE + threadIdx.y;
    int j = blockIdx.x * CALIB_TILE + threadIdx.x;

    float acc = 0.0f;
    for (int n0 = 0; n0 < N; n0 += CALIB_TILE) {
        int load_i = blockIdx.y * CALIB_TILE + threadIdx.x;
        int load_j = blockIdx.x * CALIB_TILE + threadIdx.x;
        int rA = n0 + threadIdx.y;
        int rB = n0 + threadIdx.y;
        As[threadIdx.y][threadIdx.x] =
            (rA < N && load_i < K) ? x[(long long)rA * K + load_i] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] =
            (rB < N && load_j < K) ? x[(long long)rB * K + load_j] : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int t = 0; t < CALIB_TILE; t++) {
            int row = n0 + t;
            float wt = (row < N) ? w[row] : 0.0f;
            acc += wt * As[t][threadIdx.y] * Bs[t][threadIdx.x];
        }
        __syncthreads();
    }
    if (i < K && j < K) {
        H[(long long)i * K + j] += acc;
    }
}

// Routed (per-expert) batched Hessian accumulation for MoE calibration.
//
//   HA[e,i,j] += Σ_{s in [off[e], off[e+1])} x[sel[s], i] · x[sel[s], j]            (unit)
//   HB[e,i,j] += Σ_{s in [off[e], off[e+1])} w[s] · x[sel[s], i] · x[sel[s], j]     (weighted)
//
// One launch covers every expert: grid = (K/16, K/16, E), TILE×TILE block per
// output tile of one expert. `sel` lists, per routed entry sorted by expert, the
// row of `x` the entry reads; `off` is the E+1 expert offset table. `w` carries
// the per-entry weight (the router probability squared for the objective that
// scales each routed row by p). Either output may be null (skipped); a null `HB`
// ignores `w`.
//
// Only the upper triangle (tile column >= tile row) is computed: the lower
// triangle of each K×K block is left untouched (zero for a zeroed accumulator)
// and the host mirrors it when it writes the matrix out. Experts that received no
// entries exit before touching memory. Accumulation is F32 per launch and the
// caller sums launches into the F32 destination.
extern "C" __global__ void calib_hessian_routed_f32(
    const float* __restrict__ x,
    const int* __restrict__ sel,
    const float* __restrict__ w,
    const int* __restrict__ off,
    float* __restrict__ HA,
    float* __restrict__ HB,
    int K
) {
    const int e = blockIdx.z;
    const int tile_i = blockIdx.y;
    const int tile_j = blockIdx.x;
    if (tile_j < tile_i) return; // lower triangle: mirrored on the host

    const int s0 = off[e];
    const int s1 = off[e + 1];
    if (s1 <= s0) return;

    __shared__ float As[CALIB_TILE][CALIB_TILE]; // As[t][i] = x[sel[n0+t], i_tile+i]
    __shared__ float Bs[CALIB_TILE][CALIB_TILE]; // Bs[t][j] = x[sel[n0+t], j_tile+j]
    __shared__ float Ws[CALIB_TILE];             // Ws[t]    = w[n0+t]

    const int i = tile_i * CALIB_TILE + threadIdx.y;
    const int j = tile_j * CALIB_TILE + threadIdx.x;
    const int load_i = tile_i * CALIB_TILE + threadIdx.x;
    const int load_j = tile_j * CALIB_TILE + threadIdx.x;

    float acc_a = 0.0f;
    float acc_b = 0.0f;
    for (int n0 = s0; n0 < s1; n0 += CALIB_TILE) {
        const int r = n0 + threadIdx.y;
        const bool live = r < s1;
        const long long row = live ? (long long)sel[r] * K : 0;
        As[threadIdx.y][threadIdx.x] = (live && load_i < K) ? x[row + load_i] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (live && load_j < K) ? x[row + load_j] : 0.0f;
        if (threadIdx.y == 0) {
            const int rw = n0 + threadIdx.x;
            Ws[threadIdx.x] = (rw < s1 && w != nullptr) ? w[rw] : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int t = 0; t < CALIB_TILE; t++) {
            const float prod = As[t][threadIdx.y] * Bs[t][threadIdx.x];
            acc_a += prod;
            acc_b += Ws[t] * prod;
        }
        __syncthreads();
    }
    if (i < K && j < K) {
        const long long at = (long long)e * K * K + (long long)i * K + j;
        if (HA != nullptr) HA[at] += acc_a;
        if (HB != nullptr) HB[at] += acc_b;
    }
}
