// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.
//
// Q8G256 decode-copy GEMVs (module `qwen4_gemv_q8g`, exact gfx1201): the Qwen4-35B-A3B
// hyper-connection mixers, shared expert (gate / up K = 2048, down K = 512) and router (K = 2048)
// read at decode and in the few-row (<= 8 rows) verify.
//
// Q8G256 holds the same values the Q8_0 decode copy holds (per 32 elements: f16 scale
// amax / 127, int8 round-to-nearest) regrouped for wide loads. A row is K / 256 records of
// 272 bytes: 256 offset-binary codes (u = q + 128, q in [-127, 127]) followed by the eight f16
// scales of the record's 32-element blocks. Every record starts on a 16-byte boundary, so a
// wave reads one record with a single 8-byte load per lane (lane l owns elements [8l, 8l + 8),
// all in block l / 4) plus one 2-byte scale load, where the 34-byte Q8_0 block made every lane
// issue one byte load and one scale load per 32 elements (the Q8_0 kernels are bound by load
// instructions, not by bytes).
//
// Per-(row, output) arithmetic, identical for every row count R (row r of an R-row launch is
// bitwise the R = 1 launch on x row r, which is the decode kernel):
//   w_j  = fma(d, (float)u_j, -128 d)      exact: d * (u_j - 128), |u_j - 128| <= 127
//   chains a0..a3: a_{j & 3} = fma(w_j, x_j, a_{j & 3}) over a lane's eight elements in
//   element order, then over the record's in record order; acc = (a0 + a1) + (a2 + a3);
//   wave tree `v += __shfl_down(v, o)`, o = 16, 8, 4, 2, 1.
// The HC down additionally splits K over four waves (quarter fold (q0 + q1) + (q2 + q3)) and
// applies the HC activation in its epilogue, as gemv_bf16_xf32_k4 does.

#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>

#define Q8G_REC 272
// Byte k of a dword as a float (selected into v_cvt_f32_ubyte<k>).
#define Q8G_U8(v, k) ((float)(((v) >> (8 * (k))) & 0xffu))

// One wave's slice of G records of NO weight rows against R activation rows (activation row
// stride `x_stride`, `x` already offset to the slice). The partial sum stays per lane:
// acc[o][r] = (a0 + a1) + (a2 + a3), before the wave tree.
template <int R, int NO, int G, bool PIN = false>
static __device__ __forceinline__ void q8g_dot(
    const unsigned char* const (&w)[NO],
    const float* __restrict__ x,
    int x_stride,
    int lane,
    float (&acc)[NO][R]
) {
    uint2 q[G][NO];
    float d[G][NO];
#pragma unroll
    for (int g = 0; g < G; ++g) {
#pragma unroll
        for (int o = 0; o < NO; ++o) {
            const unsigned char* rec = w[o] + (size_t)g * Q8G_REC;
            q[g][o] = *reinterpret_cast<const uint2*>(rec + 8 * lane);
            d[g][o] = (float)*reinterpret_cast<const _Float16*>(rec + 256 + 2 * (lane >> 2));
        }
    }
    float a0[NO][R], a1[NO][R], a2[NO][R], a3[NO][R];
#pragma unroll
    for (int o = 0; o < NO; ++o) {
#pragma unroll
        for (int r = 0; r < R; ++r) a0[o][r] = a1[o][r] = a2[o][r] = a3[o][r] = 0.0f;
    }
    if constexpr (PIN && R > (G >= 16 ? 1 : 3)) {
        // More than three activation rows (more than one at K = 4096, sixteen records): the
        // whole-row x of the unrolled record loop spills the register file (the compiler issues
        // every x load of every record up front). The rows go
        // through in chunks of three instead: the lane's weights are dequantized once per record, each
        // chunk re-reads its x rows, and an empty asm on the chunk's accumulators keeps the next
        // chunk's loads below its FMAs, so one chunk of x is live at a time. Every (o, r) chain sees
        // the record's elements in the same order, so row r is bitwise the R = 1 launch's.
        constexpr int CH = 3;
#pragma unroll
        for (int g = 0; g < G; ++g) {
            float wf[NO][8];
#pragma unroll
            for (int o = 0; o < NO; ++o) {
                const float dd = d[g][o];
                const float nd = -128.0f * dd;
                wf[o][0] = __builtin_fmaf(dd, Q8G_U8(q[g][o].x, 0), nd);
                wf[o][1] = __builtin_fmaf(dd, Q8G_U8(q[g][o].x, 1), nd);
                wf[o][2] = __builtin_fmaf(dd, Q8G_U8(q[g][o].x, 2), nd);
                wf[o][3] = __builtin_fmaf(dd, Q8G_U8(q[g][o].x, 3), nd);
                wf[o][4] = __builtin_fmaf(dd, Q8G_U8(q[g][o].y, 0), nd);
                wf[o][5] = __builtin_fmaf(dd, Q8G_U8(q[g][o].y, 1), nd);
                wf[o][6] = __builtin_fmaf(dd, Q8G_U8(q[g][o].y, 2), nd);
                wf[o][7] = __builtin_fmaf(dd, Q8G_U8(q[g][o].y, 3), nd);
            }
#pragma unroll
            for (int rb = 0; rb < R; rb += CH) {
                float4 xa[CH], xb[CH];
#pragma unroll
                for (int c = 0; c < CH; ++c) {
                    if (rb + c < R) {
                        const float* xr = x + (size_t)(rb + c) * x_stride + g * 256 + 8 * lane;
                        xa[c] = *reinterpret_cast<const float4*>(xr);
                        xb[c] = *reinterpret_cast<const float4*>(xr + 4);
                    }
                }
#pragma unroll
                for (int o = 0; o < NO; ++o) {
#pragma unroll
                    for (int c = 0; c < CH; ++c) {
                        if (rb + c < R) {
                            const int r = rb + c;
                            a0[o][r] = __builtin_fmaf(wf[o][0], xa[c].x, a0[o][r]);
                            a1[o][r] = __builtin_fmaf(wf[o][1], xa[c].y, a1[o][r]);
                            a2[o][r] = __builtin_fmaf(wf[o][2], xa[c].z, a2[o][r]);
                            a3[o][r] = __builtin_fmaf(wf[o][3], xa[c].w, a3[o][r]);
                            a0[o][r] = __builtin_fmaf(wf[o][4], xb[c].x, a0[o][r]);
                            a1[o][r] = __builtin_fmaf(wf[o][5], xb[c].y, a1[o][r]);
                            a2[o][r] = __builtin_fmaf(wf[o][6], xb[c].z, a2[o][r]);
                            a3[o][r] = __builtin_fmaf(wf[o][7], xb[c].w, a3[o][r]);
                        }
                    }
                }
#pragma unroll
                for (int o = 0; o < NO; ++o) {
#pragma unroll
                    for (int c = 0; c < CH; ++c) {
                        if (rb + c < R) {
                            const int r = rb + c;
                            asm volatile("" : "+v"(a0[o][r]), "+v"(a1[o][r]), "+v"(a2[o][r]), "+v"(a3[o][r]) : : "memory");
                        }
                    }
                }
            }
        }
    } else {
    #pragma unroll
        for (int g = 0; g < G; ++g) {
            float4 xa[R], xb[R];
    #pragma unroll
            for (int r = 0; r < R; ++r) {
                xa[r] = *reinterpret_cast<const float4*>(x + (size_t)r * x_stride + g * 256 + 8 * lane);
                xb[r] = *reinterpret_cast<const float4*>(x + (size_t)r * x_stride + g * 256 + 8 * lane + 4);
            }
    #pragma unroll
            for (int o = 0; o < NO; ++o) {
                const float dd = d[g][o];
                const float nd = -128.0f * dd;
                float wf[8];
                wf[0] = __builtin_fmaf(dd, Q8G_U8(q[g][o].x, 0), nd);
                wf[1] = __builtin_fmaf(dd, Q8G_U8(q[g][o].x, 1), nd);
                wf[2] = __builtin_fmaf(dd, Q8G_U8(q[g][o].x, 2), nd);
                wf[3] = __builtin_fmaf(dd, Q8G_U8(q[g][o].x, 3), nd);
                wf[4] = __builtin_fmaf(dd, Q8G_U8(q[g][o].y, 0), nd);
                wf[5] = __builtin_fmaf(dd, Q8G_U8(q[g][o].y, 1), nd);
                wf[6] = __builtin_fmaf(dd, Q8G_U8(q[g][o].y, 2), nd);
                wf[7] = __builtin_fmaf(dd, Q8G_U8(q[g][o].y, 3), nd);
    #pragma unroll
                for (int r = 0; r < R; ++r) {
                    a0[o][r] = __builtin_fmaf(wf[0], xa[r].x, a0[o][r]);
                    a1[o][r] = __builtin_fmaf(wf[1], xa[r].y, a1[o][r]);
                    a2[o][r] = __builtin_fmaf(wf[2], xa[r].z, a2[o][r]);
                    a3[o][r] = __builtin_fmaf(wf[3], xa[r].w, a3[o][r]);
                    a0[o][r] = __builtin_fmaf(wf[4], xb[r].x, a0[o][r]);
                    a1[o][r] = __builtin_fmaf(wf[5], xb[r].y, a1[o][r]);
                    a2[o][r] = __builtin_fmaf(wf[6], xb[r].z, a2[o][r]);
                    a3[o][r] = __builtin_fmaf(wf[7], xb[r].w, a3[o][r]);
                }
            }
        }
    }
#pragma unroll
    for (int o = 0; o < NO; ++o) {
#pragma unroll
        for (int r = 0; r < R; ++r) acc[o][r] = (a0[o][r] + a1[o][r]) + (a2[o][r] + a3[o][r]);
    }
}

// Plain rows GEMV: NO consecutive weight rows per wave, WPB waves per workgroup, the whole row
// (G records, K = 256 G) per wave. y row r at y + r * M.
template <int R, int NO, int G, int WPB, bool PIN = (G >= 8)>
static __device__ __forceinline__ void q8g_rows_body(
    const unsigned char* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M
) {
    const int tile = blockIdx.x * WPB + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int row0 = tile * NO;
    if (row0 >= M) return;
    const unsigned char* w[NO];
#pragma unroll
    for (int o = 0; o < NO; ++o) {
        const int row = row0 + o < M ? row0 + o : M - 1;
        w[o] = W + (size_t)row * G * Q8G_REC;
    }
    float s[NO][R];
    q8g_dot<R, NO, G, PIN>(w, x, G * 256, lane, s);
#pragma unroll
    for (int o = 0; o < NO; ++o) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float v = s[o][r];
            for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down(v, offset);
            if (lane == 0 && row0 + o < M) y[(size_t)r * M + row0 + o] = v;
        }
    }
}

// gfx1151 Qwen4-35B MTP prompt FCs, M = K = 2048. Each wave reuses four
// activation rows across two outputs. A stripe of 128 workgroups (512 outputs)
// visits all four-row groups before moving to the next stripe. Full batches
// only: grid (128 * rows/4, 4), block 64. The singleton dot and tree stay exact.
extern "C" __global__ __launch_bounds__(64) void gemv_q8g_rows_g8_o2_r4_mtp(
    const unsigned char* __restrict__ W, const float* __restrict__ x,
    float* __restrict__ y, int M
) {
    const int tile = (blockIdx.x % 128 + blockIdx.y * 128) * 2 + (threadIdx.x >> 5);
    const int row0 = tile * 2;
    const int base = (blockIdx.x / 128) * 4;
    const int lane = threadIdx.x & 31;
    const unsigned char* w[2] = {W + row0 * 8 * Q8G_REC, W + (row0 + 1) * 8 * Q8G_REC};
    float s[2][4];
    q8g_dot<4, 2, 8, true>(w, x + base * 2048, 2048, lane, s);
#pragma unroll
    for (int o = 0; o < 2; ++o) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            float v = s[o][r];
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down(v, offset);
            if (lane == 0) y[(base + r) * M + row0 + o] = v;
        }
    }
}

// K-split rows GEMV with the HC activation epilogue (the HC read down): four waves split each
// row's K = 1024 G in quarters of G records, NO rows per workgroup (block 128).
template <int R, int NO, int G, bool PIN = false>
static __device__ __forceinline__ void q8g_k4_rows_body(
    const unsigned char* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M,
    float scale,
    int hc_act
) {
    __shared__ float quarter[NO][R][4];
    const int row0 = blockIdx.x * NO;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const unsigned char* w[NO];
#pragma unroll
    for (int o = 0; o < NO; ++o) {
        const int row = row0 + o < M ? row0 + o : M - 1;
        w[o] = W + ((size_t)row * 4 + wave) * G * Q8G_REC;
    }
    float s[NO][R];
    q8g_dot<R, NO, G, PIN>(w, x + (size_t)wave * G * 256, 4 * G * 256, lane, s);
#pragma unroll
    for (int o = 0; o < NO; ++o) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float v = s[o][r];
            for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down(v, offset);
            s[o][r] = v;
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int o = 0; o < NO; ++o) {
#pragma unroll
            for (int r = 0; r < R; ++r) quarter[o][r][wave] = s[o][r];
        }
    }
    __syncthreads();
    const int t = threadIdx.x;
    if (t >= NO * R) return;
    const int o = t / R;
    const int r = t - o * R;
    if (row0 + o >= M) return;
    float value = (quarter[o][r][0] + quarter[o][r][1]) + (quarter[o][r][2] + quarter[o][r][3]);
    if (hc_act) {
        value = static_cast<float>(static_cast<hip_bfloat16>(value));
        value *= scale;
        value = static_cast<float>(static_cast<hip_bfloat16>(value));
        value = value / (1.0f + expf(-value));
        value = static_cast<float>(static_cast<hip_bfloat16>(value));
    }
    y[(size_t)r * M + row0 + o] = value;
}

// ---- entries ---------------------------------------------------------------
// gemv_q8g_k4_rows_o<NO>_r<R>: K = 8192 (G = 8 records per wave), grid [ceil(M / NO)], block 128.
#define Q8G_K4(R, NO)                                                                     \
    __launch_bounds__(128) extern "C" __global__ void gemv_q8g_k4_rows_o##NO##_r##R(      \
        const unsigned char* __restrict__ W, const float* __restrict__ x,                 \
        float* __restrict__ y, int M, float scale, int hc_act) {                          \
        q8g_k4_rows_body<R, NO, 8>(W, x, y, M, scale, hc_act);                            \
    }
// gemv_q8g_rows_g<G>_o<NO>_r<R>: K = 256 G, WPB = 2 waves per workgroup (block 64),
// grid [ceil(M / (2 NO))].
#define Q8G_ROWS(R, G, NO)                                                                \
    __launch_bounds__(64) extern "C" __global__ void gemv_q8g_rows_g##G##_o##NO##_r##R(   \
        const unsigned char* __restrict__ W, const float* __restrict__ x,                 \
        float* __restrict__ y, int M) {                                                   \
        q8g_rows_body<R, NO, G, 2>(W, x, y, M);                                           \
    }
#define Q8G_K4_ALL(NO) \
    Q8G_K4(1, NO) Q8G_K4(2, NO) Q8G_K4(3, NO) Q8G_K4(4, NO) Q8G_K4(5, NO) Q8G_K4(6, NO) \
    Q8G_K4(7, NO) Q8G_K4(8, NO)
#define Q8G_ROWS_ALL(G, NO) \
    Q8G_ROWS(1, G, NO) Q8G_ROWS(2, G, NO) Q8G_ROWS(3, G, NO) Q8G_ROWS(4, G, NO) \
    Q8G_ROWS(5, G, NO) Q8G_ROWS(6, G, NO) Q8G_ROWS(7, G, NO) Q8G_ROWS(8, G, NO)
Q8G_K4_ALL(1)
Q8G_ROWS_ALL(1, 1)
Q8G_ROWS_ALL(1, 2)
// K = 512 (the shared expert's down) and K = 2048 (the router, the selector, the shared gate / up).
Q8G_ROWS_ALL(2, 1)
Q8G_ROWS_ALL(2, 2)
Q8G_ROWS_ALL(8, 1)
Q8G_ROWS_ALL(8, 2)
// Output-tile variants outside the plain (o, r) grid, instantiated where the microbench found them
// faster on gfx1201 (q8g_tile_oracle):
//   gemv_q8g_rows_g1_o1_w1_r<R>: one wave per workgroup (block 32), the HC up at 2..=8 rows;
//   gemv_q8g_k4_rows_o2_pin_r<R>: two weight rows per workgroup with the x rows pinned in chunks
//   of three (PIN), the HC down at 5 and 8 rows.
#define Q8G_ROWSX(R, G, NO, WPB, PIN, TAG)                                                    \
    __launch_bounds__(32 * WPB) extern "C" __global__                                         \
    void gemv_q8g_rows_g##G##_o##NO##TAG##_r##R(                                              \
        const unsigned char* __restrict__ W, const float* __restrict__ x,                     \
        float* __restrict__ y, int M) {                                                       \
        q8g_rows_body<R, NO, G, WPB, PIN>(W, x, y, M);                                        \
    }
#define Q8G_K4X(R, NO, PIN, TAG)                                                          \
    __launch_bounds__(128) extern "C" __global__ void gemv_q8g_k4_rows_o##NO##TAG##_r##R( \
        const unsigned char* __restrict__ W, const float* __restrict__ x,                 \
        float* __restrict__ y, int M, float scale, int hc_act) {                          \
        q8g_k4_rows_body<R, NO, 8, PIN>(W, x, y, M, scale, hc_act);                       \
    }
Q8G_ROWSX(2, 1, 1, 1, false, _w1) Q8G_ROWSX(3, 1, 1, 1, false, _w1)
Q8G_ROWSX(4, 1, 1, 1, false, _w1) Q8G_ROWSX(5, 1, 1, 1, false, _w1)
Q8G_ROWSX(6, 1, 1, 1, false, _w1) Q8G_ROWSX(7, 1, 1, 1, false, _w1)
Q8G_ROWSX(8, 1, 1, 1, false, _w1)
Q8G_K4X(5, 2, true, _pin) Q8G_K4X(8, 2, true, _pin)
#ifdef Q8G_SWEEP
// Sweep-only exports (the q8g_tile_oracle example compiles the module with Q8G_SWEEP defined):
// every other tile of the families above, so the sweep covers the whole grid.
#define Q8G_K4X_ALL(NO, PIN, TAG) \
    Q8G_K4X(1, NO, PIN, TAG) Q8G_K4X(2, NO, PIN, TAG) Q8G_K4X(3, NO, PIN, TAG) \
    Q8G_K4X(4, NO, PIN, TAG) Q8G_K4X(5, NO, PIN, TAG) Q8G_K4X(6, NO, PIN, TAG) \
    Q8G_K4X(7, NO, PIN, TAG) Q8G_K4X(8, NO, PIN, TAG)
#define Q8G_ROWSX_ALL(G, NO, WPB, PIN, TAG) \
    Q8G_ROWSX(1, G, NO, WPB, PIN, TAG) Q8G_ROWSX(2, G, NO, WPB, PIN, TAG) \
    Q8G_ROWSX(3, G, NO, WPB, PIN, TAG) Q8G_ROWSX(4, G, NO, WPB, PIN, TAG) \
    Q8G_ROWSX(5, G, NO, WPB, PIN, TAG) Q8G_ROWSX(6, G, NO, WPB, PIN, TAG) \
    Q8G_ROWSX(7, G, NO, WPB, PIN, TAG) Q8G_ROWSX(8, G, NO, WPB, PIN, TAG)
Q8G_K4X_ALL(2, false, )
Q8G_K4X_ALL(1, true, _pin)
Q8G_K4X(1, 2, true, _pin) Q8G_K4X(2, 2, true, _pin) Q8G_K4X(3, 2, true, _pin)
Q8G_K4X(4, 2, true, _pin) Q8G_K4X(6, 2, true, _pin) Q8G_K4X(7, 2, true, _pin)
Q8G_ROWSX(1, 1, 1, 1, false, _w1)
Q8G_ROWSX_ALL(1, 2, 1, false, _w1)
Q8G_ROWSX_ALL(1, 1, 4, false, _w4)
Q8G_ROWSX_ALL(1, 2, 4, false, _w4)
Q8G_ROWSX_ALL(1, 1, 2, true, _pin)
Q8G_ROWSX_ALL(1, 2, 2, true, _pin)
Q8G_ROWSX_ALL(2, 1, 4, false, _w4)
Q8G_ROWSX_ALL(2, 2, 4, false, _w4)
Q8G_ROWSX_ALL(2, 1, 1, false, _w1)
Q8G_ROWSX_ALL(2, 2, 1, false, _w1)
Q8G_ROWSX_ALL(2, 1, 2, true, _pin)
Q8G_ROWSX_ALL(2, 2, 2, true, _pin)
#undef Q8G_K4X_ALL
#undef Q8G_ROWSX_ALL
#endif
#undef Q8G_ROWSX
#undef Q8G_K4X
// K = 4096 (the Qwen4-35B-A3B GDN and QSA output projections, decode copies of Q8_0 sources).
Q8G_ROWS_ALL(16, 1)
Q8G_ROWS_ALL(16, 2)
#undef Q8G_K4_ALL
#undef Q8G_ROWS_ALL
#undef Q8G_ROWS
#undef Q8G_K4

// Up to four K = 2048 weights (segments, each [M_s, 2048]) over the same R activation rows in one
// launch: wave tile t of segment s computes NO consecutive rows of it, every output row bitwise the
// plain rows GEMV's (gemv_q8g_rows_g8_o*_r*) on that row. y_s row r at y_s + r * M_s. A segment of
// M_s = 0 owns no tiles. Grid [ceil(sum_s ceil(M_s / NO) / 2)], block 64.
template <int R, int NO, int G>
static __device__ __forceinline__ void q8g_multi_body(
    const unsigned char* __restrict__ W0, const unsigned char* __restrict__ W1,
    const unsigned char* __restrict__ W2, const unsigned char* __restrict__ W3,
    float* __restrict__ y0, float* __restrict__ y1, float* __restrict__ y2, float* __restrict__ y3,
    const float* __restrict__ x, int M0, int M1, int M2, int M3
) {
    int tile = blockIdx.x * 2 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const unsigned char* W;
    float* y;
    int M;
    const int t0 = (M0 + NO - 1) / NO;
    const int t1 = (M1 + NO - 1) / NO;
    const int t2 = (M2 + NO - 1) / NO;
    const int t3 = (M3 + NO - 1) / NO;
    if (tile < t0) {
        W = W0; y = y0; M = M0;
    } else if ((tile -= t0) < t1) {
        W = W1; y = y1; M = M1;
    } else if ((tile -= t1) < t2) {
        W = W2; y = y2; M = M2;
    } else if ((tile -= t2) < t3) {
        W = W3; y = y3; M = M3;
    } else {
        return;
    }
    const int row0 = tile * NO;
    const unsigned char* w[NO];
#pragma unroll
    for (int o = 0; o < NO; ++o) {
        const int row = row0 + o < M ? row0 + o : M - 1;
        w[o] = W + (size_t)row * G * Q8G_REC;
    }
    float s[NO][R];
    q8g_dot<R, NO, G, (G >= 8)>(w, x, G * 256, lane, s);
#pragma unroll
    for (int o = 0; o < NO; ++o) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float v = s[o][r];
            for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down(v, offset);
            if (lane == 0 && row0 + o < M) y[(size_t)r * M + row0 + o] = v;
        }
    }
}

#define Q8G_MULTI(R, NO)                                                                          \
    __launch_bounds__(64) extern "C" __global__ void gemv_q8g_multi_g8_o##NO##_r##R(              \
        const unsigned char* __restrict__ W0, const unsigned char* __restrict__ W1,               \
        const unsigned char* __restrict__ W2, const unsigned char* __restrict__ W3,               \
        float* __restrict__ y0, float* __restrict__ y1, float* __restrict__ y2,                   \
        float* __restrict__ y3, const float* __restrict__ x, int M0, int M1, int M2, int M3) {    \
        q8g_multi_body<R, NO, 8>(W0, W1, W2, W3, y0, y1, y2, y3, x, M0, M1, M2, M3);              \
    }
#define Q8G_MULTI_ALL(NO) \
    Q8G_MULTI(1, NO) Q8G_MULTI(2, NO) Q8G_MULTI(3, NO) Q8G_MULTI(4, NO) \
    Q8G_MULTI(5, NO) Q8G_MULTI(6, NO) Q8G_MULTI(7, NO) Q8G_MULTI(8, NO)
Q8G_MULTI_ALL(1)
Q8G_MULTI_ALL(2)
#undef Q8G_MULTI_ALL
#undef Q8G_MULTI

// The one-row shared down (K = 512, G = 2) folded into the residual as bf16_scaled_add_f32 does:
// residual[row] = bf16(bf16(residual) + bf16(bf16(scalar[0]) * bf16(v))), v the plain rows GEMV's
// output row, which is not stored. Grid [ceil(M / (2 NO))], block 64.
static __device__ __forceinline__ float q8g_bf16(float v) {
    return static_cast<float>(static_cast<hip_bfloat16>(v));
}
template <int NO, int G>
static __device__ __forceinline__ void q8g_sadd_body(
    const unsigned char* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ residual,
    const float* __restrict__ scalar,
    int M
) {
    const int tile = blockIdx.x * 2 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int row0 = tile * NO;
    if (row0 >= M) return;
    const unsigned char* w[NO];
#pragma unroll
    for (int o = 0; o < NO; ++o) {
        const int row = row0 + o < M ? row0 + o : M - 1;
        w[o] = W + (size_t)row * G * Q8G_REC;
    }
    float s[NO][1];
    q8g_dot<1, NO, G>(w, x, G * 256, lane, s);
    const float gate = q8g_bf16(scalar[0]);
#pragma unroll
    for (int o = 0; o < NO; ++o) {
        float v = s[o][0];
        for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down(v, offset);
        if (lane == 0 && row0 + o < M) {
            const float lhs = q8g_bf16(residual[row0 + o]);
            const float rhs = q8g_bf16(v);
            const float product = q8g_bf16(gate * rhs);
            residual[row0 + o] = q8g_bf16(lhs + product);
        }
    }
}
#define Q8G_SADD(NO)                                                                             \
    __launch_bounds__(64) extern "C" __global__ void gemv_q8g_sadd_g2_o##NO(                     \
        const unsigned char* __restrict__ W, const float* __restrict__ x,                        \
        float* __restrict__ residual, const float* __restrict__ scalar, int M) {                 \
        q8g_sadd_body<NO, 2>(W, x, residual, scalar, M);                                         \
    }
Q8G_SADD(1)
Q8G_SADD(2)
#undef Q8G_SADD

// Requantize a row-major BF16 [rows, K] weight (K % 256 == 0) to Q8G256, one thread per
// 32-element block: scale = f16(amax / 127), u = q + 128 with q = round(w / scale) against the
// stored (f16) scale: the values `quantize_bf16_q8_0` stores, regrouped.
extern "C" __global__ void quantize_bf16_q8g256(
    const unsigned short* __restrict__ w,
    unsigned char* __restrict__ out,
    int blocks,
    int blocks_per_row
) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= blocks) return;
    float v[32];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        v[i] = __uint_as_float((unsigned int)w[(size_t)b * 32 + i] << 16);
        amax = fmaxf(amax, fabsf(v[i]));
    }
    const _Float16 d16 = (_Float16)(amax / 127.0f);
    const float d = (float)d16;
    const int row = b / blocks_per_row;
    const int blk = b - row * blocks_per_row;
    unsigned char* rec = out + ((size_t)row * (blocks_per_row >> 3) + (blk >> 3)) * Q8G_REC;
    *reinterpret_cast<_Float16*>(rec + 256 + 2 * (blk & 7)) = d16;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int q = d == 0.0f ? 0 : max(-127, min(127, (int)rintf(v[i] / d)));
        rec[(blk & 7) * 32 + i] = (unsigned char)(q + 128);
    }
}

// Regroup a row-major Q8_0 [rows, K] weight (K % 256 == 0; per 32 elements an f16 scale then 32
// int8 codes, 34 bytes) to Q8G256, one thread per 32-element block: the same scales and codes
// (u = q + 128), so the copy holds exactly the source's values.
extern "C" __global__ void repack_q8_0_q8g256(
    const unsigned char* __restrict__ w,
    unsigned char* __restrict__ out,
    int blocks,
    int blocks_per_row
) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= blocks) return;
    const unsigned char* src = w + (size_t)b * 34;
    const int row = b / blocks_per_row;
    const int blk = b - row * blocks_per_row;
    unsigned char* rec = out + ((size_t)row * (blocks_per_row >> 3) + (blk >> 3)) * Q8G_REC;
    rec[256 + 2 * (blk & 7)] = src[0];
    rec[256 + 2 * (blk & 7) + 1] = src[1];
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        rec[(blk & 7) * 32 + i] = (unsigned char)((int)(signed char)src[2 + i] + 128);
    }
}
