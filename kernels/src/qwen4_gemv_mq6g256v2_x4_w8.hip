// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.
//
// gfx1151 geometry twin of gemv_mq6g256v2_x4, compiled after qwen4_gemv_mq6g256v2.hip
// (module qwen4_gemv_mq6g256v2_x4_w8): eight waves per 256-thread block, one output row per
// wave, the same 13 arguments and the same `mq6g256v2_row_dot` body, so every output keeps
// its summation order. The grid is ceil(rows / 8) blocks.

__launch_bounds__(256)
extern "C" __global__ void gemv_mq6g256v2_x4_w8(
    const char* __restrict__ A0,
    const char* __restrict__ A1,
    const char* __restrict__ A2,
    const char* __restrict__ A3,
    const float* __restrict__ x,
    float* __restrict__ y0,
    float* __restrict__ y1,
    float* __restrict__ y2,
    float* __restrict__ y3,
    int M0, int M1, int M2, int M3, int K
) {
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const char* A = A0;
    float* y = y0;
    if (row >= M0) {
        row -= M0; A = A1; y = y1;
        if (row >= M1) {
            row -= M1; A = A2; y = y2;
            if (row >= M2) {
                row -= M2; A = A3; y = y3;
                if (row >= M3) return;
            }
        }
    }
    const float acc = mq6g256v2_row_dot(A, x, row, K, threadIdx.x & 31);
    if ((threadIdx.x & 31) == 0) y[row] = acc;
}
