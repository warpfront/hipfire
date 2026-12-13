// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

// hipcc few-row MQ4-G256-v2 GEMV for the Inkling-2 verify window (design
// slice 1C), gfx1201 only: `y_p[c] = W_p . x[c]` for up to four matrices
// `p` that share the pre-rotated F32 activation rows `x [N, K]`, N = 1..8
// independent columns, in ONE launch. No PeaceMaker object is involved.
//
// Per (matrix row, column) the arithmetic is the singleton
// `gemv_mq4g256v2_multirow_r2` (the shipped C1 one-row GEMV on gfx1201), op for
// op:
//   * one wave (32 lanes) per ROW PAIR (row0 = 2*i, row1 = row0 + 1; an OOB
//     row1 is clamped to row0 for the reads and masked on the store), so each
//     row keeps the parity-dependent contraction the singleton compiles to;
//   * lane l owns elements l*8..l*8+7 of every 256-group, header dword
//     (scale/zero halves) = dword0 for lanes < 16, dword1 for lanes >= 16;
//   * w_i = scale * (float)nibble_i + zero  (exact: scale*nibble is exact);
//   * group partial E = w0*x0 + w1*x1 + ... + w7*x7 in source order with the
//     singleton's contraction (even row: mul(w0,x0) then fma(w1,x1); odd row:
//     mul(w1,x1) then fma(w0,x0); then one fma per remaining term), spelled
//     with explicit fmaf so the column loop cannot change it;
//   * accumulator a_j (j = g % 4) += E(g) over g = j, j+4, ... in order, from
//     +0.0f (G = K/256 groups: full quads first, then a tail of G % 4 groups
//     into a0..a2);
//   * lane partial s = (a0 + a1) + (a2 + a3), then the 16, 8, 4, 2, 1
//     shuffle-down tree; lane 0 stores.
// The weight dequantization is shared by all N columns (each weight dword is
// loaded once per row pair). A workgroup of W = 16 waves handles 32 rows of one part;
// (for N > 4 the waves are split into two column halves over the same rows, so
// each wave carries at most 4 columns of accumulators and nothing spills; the
// weights are re-read, the arithmetic per output is unchanged); its N
// activation columns are staged in LDS four 256-groups at a time (exact
// f32 copies, laid out so a lane's two b128 reads are lane-contiguous) and shared
// by the W waves, which walk the groups in order so every accumulator sees the
// singleton's group order. The next chunk's weight dwords and x values are
// loaded into registers before the current chunk's arithmetic (latency hiding);
// that reorders loads only, never arithmetic.
//
// Layout: part p reads `A_p [m_p, K]` (136 B per group) and writes
// `y_p [N, m_p]` (column c at y_p + c*m_p). Unused parts carry m = 0.
// Grid = sum_p ceil(m_p / (2W/S)) workgroups of 512 threads, S = 2 for N > 4 else 1.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

struct WinParts {
    const char* a[4];
    float* y[4];
    int m[4];
};

#define WIN_E_EVEN(w, x, e)                                              \
    do {                                                                 \
        (e) = (w)[0] * (x)[0];                                           \
        (e) = __builtin_fmaf((w)[1], (x)[1], (e));                       \
        (e) = __builtin_fmaf((w)[2], (x)[2], (e));                       \
        (e) = __builtin_fmaf((w)[3], (x)[3], (e));                       \
        (e) = __builtin_fmaf((w)[4], (x)[4], (e));                       \
        (e) = __builtin_fmaf((w)[5], (x)[5], (e));                       \
        (e) = __builtin_fmaf((w)[6], (x)[6], (e));                       \
        (e) = __builtin_fmaf((w)[7], (x)[7], (e));                       \
    } while (0)

#define WIN_E_ODD(w, x, e)                                               \
    do {                                                                 \
        (e) = (w)[1] * (x)[1];                                           \
        (e) = __builtin_fmaf((w)[0], (x)[0], (e));                       \
        (e) = __builtin_fmaf((w)[2], (x)[2], (e));                       \
        (e) = __builtin_fmaf((w)[3], (x)[3], (e));                       \
        (e) = __builtin_fmaf((w)[4], (x)[4], (e));                       \
        (e) = __builtin_fmaf((w)[5], (x)[5], (e));                       \
        (e) = __builtin_fmaf((w)[6], (x)[6], (e));                       \
        (e) = __builtin_fmaf((w)[7], (x)[7], (e));                       \
    } while (0)

#define WIN_CG 4  // groups per chunk (one accumulator quad)

// Raw weight dwords of one chunk for this lane: per group, per row of the pair,
// the header dword this lane uses (lane < 16: dword0, else dword1) and its packed dword.
struct WinW {
    unsigned int h[WIN_CG][2];
    unsigned int p[WIN_CG][2];
};

__device__ __forceinline__ void win_load_w(
    WinW& w, const char* rp0, const char* rp1, int gc, int ng, int lane) {
    const int hoff = (lane >> 4) << 2;
    const int poff = 8 + lane * 4;
#pragma unroll
    for (int gl = 0; gl < WIN_CG; ++gl) {
        if (gl < ng) {
            const int g = gc + gl;
            w.h[gl][0] = *(const unsigned int*)(rp0 + g * 136 + hoff);
            w.p[gl][0] = *(const unsigned int*)(rp0 + g * 136 + poff);
            w.h[gl][1] = *(const unsigned int*)(rp1 + g * 136 + hoff);
            w.p[gl][1] = *(const unsigned int*)(rp1 + g * 136 + poff);
        }
    }
}

// Dequantize 8 weights of one row/group from its raw dwords: w_i = scale * nibble_i + zero
// (every nibble is an integer 0..15, so scale * nibble is exact and the one add rounds once).
__device__ __forceinline__ void win_dequant(unsigned int hs, unsigned int pk, float* w) {
    const float sc = __half2float(__ushort_as_half((unsigned short)(hs & 0xFFFFu)));
    const float zp = __half2float(__ushort_as_half((unsigned short)(hs >> 16)));
    w[0] = sc * (float)(pk & 0xFu) + zp;
    w[1] = sc * (float)((pk >> 4) & 0xFu) + zp;
    w[2] = sc * (float)((pk >> 8) & 0xFu) + zp;
    w[3] = sc * (float)((pk >> 12) & 0xFu) + zp;
    w[4] = sc * (float)((pk >> 16) & 0xFu) + zp;
    w[5] = sc * (float)((pk >> 20) & 0xFu) + zp;
    w[6] = sc * (float)((pk >> 24) & 0xFu) + zp;
    w[7] = sc * (float)((pk >> 28) & 0xFu) + zp;
}

template <int N, int CN>
__device__ __forceinline__ void win_group(
    const WinW& wr, int gl, const float4* xs, int lane, int c0, float (&a)[CN], float (&b)[CN]) {
    float w0[8], w1[8];
    win_dequant(wr.h[gl][0], wr.p[gl][0], w0);
    win_dequant(wr.h[gl][1], wr.p[gl][1], w1);
#pragma unroll
    for (int c = 0; c < CN; ++c) {
        if (c0 + c < N) {
            const float4 xa = xs[(((c0 + c) * WIN_CG + gl) << 6) + lane];
            const float4 xb = xs[(((c0 + c) * WIN_CG + gl) << 6) + 32 + lane];
            const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            float e0, e1;
            WIN_E_EVEN(w0, xv, e0);
            WIN_E_ODD(w1, xv, e1);
            a[c] += e0;
            b[c] += e1;
        }
    }
}

template <int N, int W>
__device__ __forceinline__ void win_body(WinParts P, const float* __restrict__ x, int K) {
    constexpr int S = N > 4 ? 2 : 1;          // column halves
    constexpr int CN = (N + S - 1) / S;       // columns per wave
    constexpr int WP = W / S;                 // waves per column half = row pairs per workgroup
    constexpr int XR = (N * WIN_CG * 64 + 32 * W - 1) / (32 * W);  // x float4 per thread per chunk
    __shared__ float4 xs[N * WIN_CG * 64];
    int blk = (int)blockIdx.x;
    int part = 0;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int nb = (P.m[i] + 2 * WP - 1) / (2 * WP);
        if (part == i && blk >= nb) {
            blk -= nb;
            part = i + 1;
        }
    }
    const char* A = part == 0 ? P.a[0] : part == 1 ? P.a[1] : part == 2 ? P.a[2] : P.a[3];
    float* y = part == 0 ? P.y[0] : part == 1 ? P.y[1] : part == 2 ? P.y[2] : P.y[3];
    const int M = part == 0 ? P.m[0] : part == 1 ? P.m[1] : part == 2 ? P.m[2] : P.m[3];

    const int tid = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int pw = wave % WP;
    const int c0 = (wave / WP) * CN;       // first column of this wave
    const int row0 = (blk * WP + pw) << 1;
    const bool valid = row0 < M;           // waves past the part still join the barriers
    const int row0c = valid ? row0 : 0;
    const int row1 = row0c + 1;
    const bool have_row1 = row1 < M;

    const int groups = K >> 8;
    const long long row_stride = (long long)groups * 136;
    const char* rp0 = A + (long long)row0c * row_stride;
    const char* rp1 = A + (long long)(have_row1 ? row1 : row0c) * row_stride;

    float a[4][CN], b[4][CN];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int c = 0; c < CN; ++c) {
            a[j][c] = 0.0f;
            b[j][c] = 0.0f;
        }

    const float4* x4 = reinterpret_cast<const float4*>(x);
    const size_t k4 = (size_t)K >> 2;
    float xr[XR][4];
    WinW wc, wn;
    // x float4 slot f of a chunk: [c][gl][q], q = lane*2 + half of group gc+gl.
#define WIN_LOAD_X(gc_, ng_)                                                          \
    _Pragma("unroll") for (int t = 0; t < XR; ++t) {                                  \
        const int f = tid + t * 32 * W;                                               \
        const int c = f / (WIN_CG * 64);                                              \
        const int gl = (f % (WIN_CG * 64)) >> 6;                                      \
        if (f < N * WIN_CG * 64 && gl < (ng_))                                        \
        { const float4 v_ = x4[(size_t)c * k4 + (size_t)((gc_) + gl) * 64 + (f & 63)];      \
          xr[t][0] = v_.x; xr[t][1] = v_.y; xr[t][2] = v_.z; xr[t][3] = v_.w; }       \
    }
    int ng = groups < WIN_CG ? groups : WIN_CG;
    WIN_LOAD_X(0, ng);
    win_load_w(wc, rp0, rp1, 0, ng, lane);
    for (int gc = 0; gc < groups; gc += WIN_CG) {
#pragma unroll
        for (int t = 0; t < XR; ++t) {
            const int f = tid + t * 32 * W;
            const int c = f / (WIN_CG * 64);
            const int rem = f % (WIN_CG * 64);
            const int gl = rem >> 6;
            const int q = rem & 63;
            if (f < N * WIN_CG * 64 && gl < ng)
                xs[((c * WIN_CG + gl) << 6) + ((q & 1) << 5) + (q >> 1)] = make_float4(xr[t][0], xr[t][1], xr[t][2], xr[t][3]);
        }
        __syncthreads();
        const int gcn = gc + WIN_CG;
        const int ngn = (groups - gcn) < WIN_CG ? (groups - gcn) : WIN_CG;
        if (gcn < groups) {
            WIN_LOAD_X(gcn, ngn);
            win_load_w(wn, rp0, rp1, gcn, ngn, lane);
        }
        // Full quads feed a0..a3 in order; a tail chunk (ng < 4) feeds a0..a(ng-1).
#pragma unroll
        for (int gl = 0; gl < WIN_CG; ++gl) {
            if (gl < ng) win_group<N, CN>(wc, gl, xs, lane, c0, a[gl], b[gl]);
        }
        __syncthreads();
        wc = wn;
        ng = ngn;
    }
#undef WIN_LOAD_X

    if (!valid) return;
#pragma unroll
    for (int c = 0; c < CN; ++c) {
        float s0 = (a[0][c] + a[1][c]) + (a[2][c] + a[3][c]);
        float s1 = (b[0][c] + b[1][c]) + (b[2][c] + b[3][c]);
        for (int offset = 16; offset > 0; offset >>= 1) {
            s0 += __shfl_down(s0, offset);
            s1 += __shfl_down(s1, offset);
        }
        if (lane == 0 && c0 + c < N) {
            y[(size_t)(c0 + c) * (size_t)M + row0] = s0;
            if (have_row1) y[(size_t)(c0 + c) * (size_t)M + row1] = s1;
        }
    }
}

#define WIN_ENTRY(NN)                                                        \
    extern "C" __global__ __launch_bounds__(512)                             \
    void gemv_mq4g256v2_rows_x4_window_n##NN(                                \
        WinParts P, const float* __restrict__ x, int K) {                    \
        win_body<NN, 16>(P, x, K);                                           \
    }
WIN_ENTRY(1)
WIN_ENTRY(2)
WIN_ENTRY(3)
WIN_ENTRY(4)
WIN_ENTRY(5)
WIN_ENTRY(6)
WIN_ENTRY(7)
WIN_ENTRY(8)
