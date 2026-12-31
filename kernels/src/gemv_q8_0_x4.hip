// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>

// Multi-projection (up to 4) fused Q8_0 GEMV kernels sharing one activation tensor `x`
// (exact ABI twin of `gemv_mq6g256v2_x4` / `gemm_mq6g256v2_f32_rows_x4`):
//   - `gemv_q8_0_x4` (R = 1, 1 wave/block, bit-identical to `gemv_q8_0`)
//   - `gemv_q8_0_fast_x4_r2` .. `gemv_q8_0_fast_x4_r16` (R = 2..16, 8 waves/block,
//     bit-identical to `gemv_q8_0_fast_r<R>` and `gemv_q8_0` per row).
//
// Eliminates separate launches and small-M tail underutilization (e.g., GDN `in_proj_qkv` +
// `in_proj_z` + `in_proj_a(M=32)` + `in_proj_b(M=32)`, QSA `q_proj` + `k_proj` + `v_proj` =
// 110 fewer kernel launches per 40-layer Q8-trunk forward pass).

__launch_bounds__(32, 16)
extern "C" __global__ void gemv_q8_0_x4(
    const unsigned char* __restrict__ A0,
    const unsigned char* __restrict__ A1,
    const unsigned char* __restrict__ A2,
    const unsigned char* __restrict__ A3,
    const float* __restrict__ x,
    float* __restrict__ y0,
    float* __restrict__ y1,
    float* __restrict__ y2,
    float* __restrict__ y3,
    int M0, int M1, int M2, int M3, int K
) {
    const int g = blockIdx.x;
    const unsigned char* __restrict__ A_q8;
    float* __restrict__ y;
    int row;
    if (g < M0) {
        A_q8 = A0; y = y0; row = g;
    } else if (g < M0 + M1) {
        A_q8 = A1; y = y1; row = g - M0;
    } else if (g < M0 + M1 + M2) {
        A_q8 = A2; y = y2; row = g - M0 - M1;
    } else {
        row = g - M0 - M1 - M2;
        if (row >= M3) return;
        A_q8 = A3; y = y3;
    }

    const int tid = threadIdx.x;
    const int blocks_per_row = K / 32;
    const unsigned char* row_data = A_q8 + (size_t)row * blocks_per_row * 34;

    float sum = 0.0f;
    const int outer_iters = blocks_per_row / 8;
    for (int oi = 0; oi < outer_iters; oi++) {
        const unsigned char* base = row_data + oi * 8 * 34;
        const float* xb = x + oi * 256;
        #pragma unroll
        for (int sub = 0; sub < 8; sub++) {
            const unsigned char* block = base + sub * 34;
            float d = (float)*((const _Float16*)block);
            signed char qval = (signed char)block[2 + tid];
            sum += d * (float)qval * xb[sub * 32 + tid];
        }
    }
    for (int bi = outer_iters * 8; bi < blocks_per_row; bi++) {
        const unsigned char* block = row_data + bi * 34;
        float d = (float)*((const _Float16*)block);
        signed char qval = (signed char)block[2 + tid];
        sum += d * (float)qval * x[bi * 32 + tid];
    }

    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down(sum, offset);
    if (tid == 0) y[row] = sum;
}

#define Q8FX4_WAVES 8
#define Q8FX4_THREADS (Q8FX4_WAVES * 32)

template <int R>
struct Q8FX4Chunk {
    static constexpr int raw = 2048 / (R * 32);
    static constexpr int capped = raw > 16 ? 16 : raw;
    static constexpr int value = (capped & ~1) < 2 ? 2 : (capped & ~1);
};

template <int R>
static __device__ __forceinline__ void gemv_q8_0_fast_x4_body(
    const unsigned char* __restrict__ A0,
    const unsigned char* __restrict__ A1,
    const unsigned char* __restrict__ A2,
    const unsigned char* __restrict__ A3,
    const float* __restrict__ x,
    float* __restrict__ y0,
    float* __restrict__ y1,
    float* __restrict__ y2,
    float* __restrict__ y3,
    int M0, int M1, int M2, int M3, int K
) {
    const int b0 = (M0 + Q8FX4_WAVES - 1) / Q8FX4_WAVES;
    const int b1 = (M1 + Q8FX4_WAVES - 1) / Q8FX4_WAVES;
    const int b2 = (M2 + Q8FX4_WAVES - 1) / Q8FX4_WAVES;
    const int b3 = (M3 + Q8FX4_WAVES - 1) / Q8FX4_WAVES;

    const int gb = blockIdx.x;
    const unsigned char* __restrict__ A_q8;
    float* __restrict__ y;
    int M;
    int local_b;
    if (gb < b0) {
        A_q8 = A0; y = y0; M = M0; local_b = gb;
    } else if (gb < b0 + b1) {
        A_q8 = A1; y = y1; M = M1; local_b = gb - b0;
    } else if (gb < b0 + b1 + b2) {
        A_q8 = A2; y = y2; M = M2; local_b = gb - b0 - b1;
    } else {
        local_b = gb - b0 - b1 - b2;
        if (local_b >= b3) return;
        A_q8 = A3; y = y3; M = M3;
    }

    constexpr int C = Q8FX4Chunk<R>::value;
    constexpr int WD = C / 2 * 17;
    constexpr int XF4 = C * 8;
    constexpr int XT = (R * XF4 + Q8FX4_THREADS - 1) / Q8FX4_THREADS;
    constexpr int WT = (WD + 31) / 32;

    __shared__ __attribute__((aligned(16))) float sx[2][R * C * 32];
    __shared__ __attribute__((aligned(16))) unsigned int sw[2][Q8FX4_WAVES][WD];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row = local_b * Q8FX4_WAVES + wave;
    const bool live = row < M;

    const int nb = K >> 5;
    const int nchunks = (nb + C - 1) / C;
    const unsigned int* rowdw =
        reinterpret_cast<const unsigned int*>(A_q8 + (size_t)row * (size_t)nb * 34);

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; r++) acc[r] = 0.0f;

    float4 xr[XT];
    unsigned int wr[WT];

    auto load_chunk = [&](int c) {
        const int cnt = (nb - c * C < C) ? (nb - c * C) : C;
        const size_t xbase = (size_t)c * (C * 32);
#pragma unroll
        for (int t = 0; t < XT; t++) {
            const int idx = tid + Q8FX4_THREADS * t;
            const int r = idx / XF4;
            const int j4 = idx - r * XF4;
            xr[t] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (r < R && j4 < cnt * 8)
                xr[t] = *reinterpret_cast<const float4*>(x + (size_t)r * K + xbase + j4 * 4);
        }
        const int ndw = cnt / 2 * 17;
        const size_t wbase = (size_t)c * (C / 2 * 17);
#pragma unroll
        for (int t = 0; t < WT; t++) {
            const int i = lane + 32 * t;
            wr[t] = 0u;
            if (live && i < ndw) wr[t] = rowdw[wbase + i];
        }
    };
    auto store_chunk = [&](int buf, int c) {
        const int cnt = (nb - c * C < C) ? (nb - c * C) : C;
#pragma unroll
        for (int t = 0; t < XT; t++) {
            const int idx = tid + Q8FX4_THREADS * t;
            const int r = idx / XF4;
            const int j4 = idx - r * XF4;
            if (r < R && j4 < cnt * 8)
                *reinterpret_cast<float4*>(&sx[buf][r * C * 32 + j4 * 4]) = xr[t];
        }
        const int ndw = cnt / 2 * 17;
#pragma unroll
        for (int t = 0; t < WT; t++) {
            const int i = lane + 32 * t;
            if (i < ndw) sw[buf][wave][i] = wr[t];
        }
    };

    load_chunk(0);
    for (int c = 0; c < nchunks; c++) {
        const int buf = c & 1;
        store_chunk(buf, c);
        if (c + 1 < nchunks) load_chunk(c + 1);
        __syncthreads();

        if (live) {
            const int cnt = (nb - c * C < C) ? (nb - c * C) : C;
            const unsigned char* wb = reinterpret_cast<const unsigned char*>(&sw[buf][wave][0]);
#pragma unroll 4
            for (int b = 0; b < cnt; b++) {
                const unsigned char* blk = wb + b * 34;
                const float d = (float)*reinterpret_cast<const _Float16*>(blk);
                const float dq = d * (float)(signed char)blk[2 + lane];
#pragma unroll
                for (int r = 0; r < R; r++)
                    acc[r] = __builtin_fmaf(dq, sx[buf][r * C * 32 + b * 32 + lane], acc[r]);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; r++) {
        float s = acc[r];
        for (int offset = 16; offset > 0; offset >>= 1)
            s += __shfl_down(s, offset);
        if (live && lane == 0) y[(size_t)r * M + row] = s;
    }
}

#define GEMV_Q8_0_FAST_X4(R)                                                  \
    __launch_bounds__(Q8FX4_THREADS)                                          \
    extern "C" __global__ void gemv_q8_0_fast_x4_r##R(                        \
        const unsigned char* __restrict__ A0,                                 \
        const unsigned char* __restrict__ A1,                                 \
        const unsigned char* __restrict__ A2,                                 \
        const unsigned char* __restrict__ A3,                                 \
        const float* __restrict__ x,                                          \
        float* __restrict__ y0,                                               \
        float* __restrict__ y1,                                               \
        float* __restrict__ y2,                                               \
        float* __restrict__ y3,                                               \
        int M0, int M1, int M2, int M3, int K                                 \
    ) {                                                                       \
        gemv_q8_0_fast_x4_body<R>(A0, A1, A2, A3, x, y0, y1, y2, y3,          \
                                  M0, M1, M2, M3, K);                         \
    }

GEMV_Q8_0_FAST_X4(2)
GEMV_Q8_0_FAST_X4(3)
GEMV_Q8_0_FAST_X4(4)
GEMV_Q8_0_FAST_X4(5)
GEMV_Q8_0_FAST_X4(6)
GEMV_Q8_0_FAST_X4(7)
GEMV_Q8_0_FAST_X4(8)
GEMV_Q8_0_FAST_X4(9)
GEMV_Q8_0_FAST_X4(10)
GEMV_Q8_0_FAST_X4(11)
GEMV_Q8_0_FAST_X4(12)
GEMV_Q8_0_FAST_X4(13)
GEMV_Q8_0_FAST_X4(14)
GEMV_Q8_0_FAST_X4(15)
GEMV_Q8_0_FAST_X4(16)
