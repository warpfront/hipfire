// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>

// gfx906 (wave64) row-tile twin of `gemm_q8_0_batched_wide_exact`
// (kernels/src/gemm_q8_0_batched_wide_exact.hip), HIPF-1721. The baseline
// launches one 32-thread block per output row: half of each wave64 is idle
// and every block re-loads the whole input X from global memory. This kernel
// launches 64-thread blocks that each compute eight output rows, four per
// wave64 half. Each half loads every X element once per quad and batch slot
// into registers and applies it to its four rows, and both halves load the
// same X addresses, so the wave fetches each X line once. Per output row the
// arithmetic is the baseline's: same quad order over the K/32 Q8_0 blocks,
// same four FP32 accumulators, same tail mapping (t -> acc0/1/2), same
// sum = (acc0+acc1)+(acc2+acc3), same 32-lane __shfl_down tree (offsets
// 16..1, width 32 so each half reduces its own rows), so every output is
// bitwise equal to the baseline's. MAX_BATCH=4 bounds the per-lane live
// accumulator set at 4 rows x 4 accumulators x 4 batch slots = 64 floats;
// __launch_bounds__(64, 1) lifts clang's default 64-VGPR wave64 cap (which
// would spill the accumulators to scratch) and the measured register use is
// 109 VGPRs at 8 blocks/CU on the MI50.
//
// Measured on the MI50 at the Muse Glimmer 1.5 lm_head shape M=202048
// K=6656, B=1..16, real weight bytes, bitwise-checked against the baseline
// at every B (HIPF-1721 microbench, kit
// ~/mesh-validation/HIPF-1721/hephaestus/): median per call 5.71-45.62 ms
// against the baseline's 9.80-113.23 ms (1.7x-2.7x, best in the DFlash-2
// verify range B=3..9). The host launcher sub-batches the batch at
// MAX_BATCH=4, so B=5..16 runs ceil(B/4) launches; each launch still reads
// the weight once, which the microbench accounts for.

#define W64R4C4_MAX_BATCH 4
#define W64R4C4_ROWS_PER_HALF 4

extern "C" __global__ __launch_bounds__(64, 1) void
gemm_q8_0_batched_wide_exact_w64r4c4(
    const unsigned char* __restrict__ A_q8,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int K, int batch_size
) {
    const int half = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 =
        (int)blockIdx.x * (2 * W64R4C4_ROWS_PER_HALF) + half * W64R4C4_ROWS_PER_HALF;
    const int blocks_per_row = K / 32;
    const int quads = blocks_per_row >> 2;
    const int tail = blocks_per_row & 3;

    float acc[W64R4C4_ROWS_PER_HALF][4][W64R4C4_MAX_BATCH];
    #pragma unroll
    for (int r = 0; r < W64R4C4_ROWS_PER_HALF; r++)
        #pragma unroll
        for (int j = 0; j < 4; j++)
            #pragma unroll
            for (int b = 0; b < W64R4C4_MAX_BATCH; b++)
                acc[r][j][b] = 0.0f;

    for (int q = 0; q < quads; q++) {
        const int bi = q << 2;
        float xv[W64R4C4_MAX_BATCH][4];
        #pragma unroll
        for (int b = 0; b < W64R4C4_MAX_BATCH; b++) {
            if (b < batch_size) {
                const float* x = X + (size_t)b * K;
                xv[b][0] = x[(bi + 0) * 32 + lane];
                xv[b][1] = x[(bi + 1) * 32 + lane];
                xv[b][2] = x[(bi + 2) * 32 + lane];
                xv[b][3] = x[(bi + 3) * 32 + lane];
            }
        }
        #pragma unroll
        for (int r = 0; r < W64R4C4_ROWS_PER_HALF; r++) {
            const int row = row0 + r;
            if (row >= M) continue;
            const unsigned char* row_data =
                A_q8 + (size_t)row * blocks_per_row * 34;
            const unsigned char* bp0 = row_data + (bi + 0) * 34;
            const unsigned char* bp1 = row_data + (bi + 1) * 34;
            const unsigned char* bp2 = row_data + (bi + 2) * 34;
            const unsigned char* bp3 = row_data + (bi + 3) * 34;
            const float d0 = (float)*((const _Float16*)bp0);
            const float d1 = (float)*((const _Float16*)bp1);
            const float d2 = (float)*((const _Float16*)bp2);
            const float d3 = (float)*((const _Float16*)bp3);
            const signed char q0 = (signed char)bp0[2 + lane];
            const signed char q1 = (signed char)bp1[2 + lane];
            const signed char q2 = (signed char)bp2[2 + lane];
            const signed char q3 = (signed char)bp3[2 + lane];
            #pragma unroll
            for (int b = 0; b < W64R4C4_MAX_BATCH; b++) {
                if (b < batch_size) {
                    acc[r][0][b] += d0 * (float)q0 * xv[b][0];
                    acc[r][1][b] += d1 * (float)q1 * xv[b][1];
                    acc[r][2][b] += d2 * (float)q2 * xv[b][2];
                    acc[r][3][b] += d3 * (float)q3 * xv[b][3];
                }
            }
        }
    }

    for (int t = 0; t < tail; t++) {
        const int bi = (quads << 2) + t;
        #pragma unroll
        for (int r = 0; r < W64R4C4_ROWS_PER_HALF; r++) {
            const int row = row0 + r;
            if (row >= M) continue;
            const unsigned char* bp =
                A_q8 + (size_t)row * blocks_per_row * 34 + bi * 34;
            const float d = (float)*((const _Float16*)bp);
            const signed char qv = (signed char)bp[2 + lane];
            #pragma unroll
            for (int b = 0; b < W64R4C4_MAX_BATCH; b++) {
                if (b < batch_size) {
                    const float contribution =
                        d * (float)qv * X[(size_t)b * K + bi * 32 + lane];
                    if (t == 0) acc[r][0][b] += contribution;
                    else if (t == 1) acc[r][1][b] += contribution;
                    else if (t == 2) acc[r][2][b] += contribution;
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < W64R4C4_ROWS_PER_HALF; r++) {
        const int row = row0 + r;
        if (row >= M) continue;
        #pragma unroll
        for (int b = 0; b < W64R4C4_MAX_BATCH; b++) {
            if (b < batch_size) {
                float sum =
                    (acc[r][0][b] + acc[r][1][b]) + (acc[r][2][b] + acc[r][3][b]);
                for (int offset = 16; offset > 0; offset >>= 1)
                    sum += __shfl_down(sum, offset, 32);
                if (lane == 0) Y[(size_t)b * M + row] = sum;
            }
        }
    }
}
