// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nick Woolmer
// hipfire — see LICENSE and NOTICE in the project root.

// Few-row MagnumQuant 2-bit GEMV with per-block 4-entry fp16 Lloyd-Max
// codebook, over R (2..=8) activation rows in ONE launch.
//
// `gemv_mq2g256_lloyd_rows_r<R>` computes, for every weight row, the R dots
// W[row] · x[r] with the weight row loaded ONCE per launch: each thread keeps
// R accumulators and repeats the one-row kernel's exact per-group expression
// for each activation row. Every output word is bitwise the one-row
// `gemv_mq2g256_lloyd`'s: the per-group codebook load, the 8-term product
// sum's operand order, the per-thread accumulation order over groups and the
// final __shfl_down tree are copied verbatim from that kernel; only the
// activation pointer changes per row. `gemv_mq2g256_lloyd_rows_residual_r<R>`
// is the same body with `y[r] += acc` (the fused o-projection residual: bitwise
// the one-row GEMV into scratch followed by `add_inplace_f32`'s single f32
// add).
//
// Block layout (72 B/group, identical to gemv_mq2g256_lloyd.hip):
//   bytes [0..8)   : 4 × fp16 codebook entries (sorted ascending)
//   bytes [8..72)  : 64 bytes packed 2-bit indices (4 per byte, LE in byte)
//
// Shapes:
//   A : [M × K/256 × 72] bytes   (K % 256 == 0)
//   x : [R × K] f32, row-major
//   y : [R × M] f32, row-major (residual variant: read+write, in-place +=)
//
// Grid: [M, 1, 1]. Block: [32, 1, 1] — one weight row per workgroup, exactly
// the one-row kernel's geometry, so each workgroup's instruction stream per
// accumulator is the one-row kernel's.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

template <int R, bool RESIDUAL>
__device__ __forceinline__ void gemv_mq2g256_lloyd_rows_body(
    const char* __restrict__ A,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M,
    int K
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;

    const int groups_per_row = K / 256;
    const int row_bytes = groups_per_row * 72;
    const char* row_ptr = A + (long long)row * row_bytes;

    __shared__ float cbt[4];

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;

    for (int g = 0; g < groups_per_row; g++) {
        const char* gptr = row_ptr + g * 72;

        if (tid < 4) {
            cbt[tid] = __half2float(((const __half*)gptr)[tid]);
        }
        __syncthreads();

        const unsigned char* data = (const unsigned char*)(gptr + 8);

        int base_idx = g * 256 + tid * 8;
        int byte_off = tid * 2;

        unsigned char b0 = data[byte_off];
        unsigned char b1 = data[byte_off + 1];

        // The one-row kernel's expression, verbatim, once per activation row.
        // Operand order and grouping are identical, so each acc[r] accumulates
        // bit-for-bit what the one-row kernel's acc accumulates for x[r].
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float* xr = x + (long long)r * K;
            acc[r] += cbt[b0 & 3]        * xr[base_idx]
                    + cbt[(b0 >> 2) & 3] * xr[base_idx + 1]
                    + cbt[(b0 >> 4) & 3] * xr[base_idx + 2]
                    + cbt[b0 >> 6]       * xr[base_idx + 3]
                    + cbt[b1 & 3]        * xr[base_idx + 4]
                    + cbt[(b1 >> 2) & 3] * xr[base_idx + 5]
                    + cbt[(b1 >> 4) & 3] * xr[base_idx + 6]
                    + cbt[b1 >> 6]       * xr[base_idx + 7];
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        float a = acc[r];
        for (int offset = 16; offset > 0; offset >>= 1)
            a += __shfl_down(a, offset);
        if (tid == 0) {
            if (RESIDUAL) {
                y[(long long)r * M + row] += a;
            } else {
                y[(long long)r * M + row] = a;
            }
        }
    }
}

#define GEMV_MQ2G256_LLOYD_ROWS(R)                                                  \
    __launch_bounds__(32, 16) extern "C" __global__ void                             \
    gemv_mq2g256_lloyd_rows_r##R(                                                    \
        const char* __restrict__ A, const float* __restrict__ x,                     \
        float* __restrict__ y, int M, int K) {                                       \
        gemv_mq2g256_lloyd_rows_body<R, false>(A, x, y, M, K);                       \
    }                                                                                \
    __launch_bounds__(32, 16) extern "C" __global__ void                             \
    gemv_mq2g256_lloyd_rows_residual_r##R(                                           \
        const char* __restrict__ A, const float* __restrict__ x,                     \
        float* __restrict__ y, int M, int K) {                                       \
        gemv_mq2g256_lloyd_rows_body<R, true>(A, x, y, M, K);                       \
    }

GEMV_MQ2G256_LLOYD_ROWS(2)
GEMV_MQ2G256_LLOYD_ROWS(3)
GEMV_MQ2G256_LLOYD_ROWS(4)
GEMV_MQ2G256_LLOYD_ROWS(5)
GEMV_MQ2G256_LLOYD_ROWS(6)
GEMV_MQ2G256_LLOYD_ROWS(7)
GEMV_MQ2G256_LLOYD_ROWS(8)
#undef GEMV_MQ2G256_LLOYD_ROWS
