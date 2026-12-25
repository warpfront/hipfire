// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

// Row-exact slotted flash attention reduce (HIPF-1793).
//
// The arithmetic body is the singleton decode reduce
// (attention_flash_q8_0_reduce in attention_flash_q8_0_reduce.hip) verbatim:
// the same 2-pass combination (global max, then per-tile correction and
// accumulation in increasing tile order), the same correction LUT in
// dynamic LDS and the same final normalize. Only the row addressing
// changes: each blockIdx.y row reads its own position and its own partials
// row and writes its own output row, so per-row results are bitwise
// identical to the singleton reduce on that row's partials.
//
// Grid: [n_heads, chunk_rows, 1]. Block: [256, 1, 1] (eight WAVE32s).
// Dynamic shared memory: max_tiles floats for the cross-tile correction
// factors (unchanged).
#include <hip/hip_runtime.h>

extern "C" __launch_bounds__(256, 4)
__global__ void attention_flash_q8_0_reduce_rows_exact(
    const float* __restrict__ partials,  // [chunk_rows x n_heads x max_tiles x (2 + head_dim)]
    float* __restrict__ out,             // [total_rows x n_heads x head_dim]
    int n_heads,
    int head_dim,
    const int* __restrict__ positions,   // [total_rows] i32 logical position of each row
    int tile_size,                       // tile_size used by tile kernel (= blockDim.x of tile)
    int max_tiles,                       // partials buffer capacity per head and row
    int batch_offset                     // first global row of this launch chunk
) {
    const int h = blockIdx.x;
    if (h >= n_heads) return;
    const int local_row = blockIdx.y;
    const int global_row = batch_offset + local_row;
    const int tid = threadIdx.x;
    const int stride = 2 + head_dim;
    const float* row_partials =
        partials + ((size_t)local_row * n_heads + h) * max_tiles * stride;
    const int seq_len = positions[global_row] + 1;
    const int n_tiles = min((seq_len + tile_size - 1) / tile_size, max_tiles);

    extern __shared__ float corr_lut[]; // [max_tiles]
    __shared__ float global_max_shared;
    __shared__ float global_sum_shared;

    // Preserve the reference kernel's increasing-tile fmax order exactly.
    if (tid == 0) {
        float global_max = -1e30f;
        for (int tile = 0; tile < n_tiles; tile++) {
            const float* p = row_partials + tile * stride;
            if (p[1] > 0.0f)
                global_max = fmaxf(global_max, p[0]);
        }
        global_max_shared = global_max;
    }
    __syncthreads();

    // Compute each correction once. The old 32-thread kernel recomputed the
    // same exp for every lane and for both 128-dimension halves.
    for (int tile = tid; tile < n_tiles; tile += blockDim.x) {
        const float* p = row_partials + tile * stride;
        corr_lut[tile] = p[1] > 0.0f ? expf(p[0] - global_max_shared) : 0.0f;
    }
    __syncthreads();

    // Preserve the reference kernel's increasing-tile global-sum order.
    if (tid == 0) {
        float global_sum = 0.0f;
        for (int tile = 0; tile < n_tiles; tile++) {
            const float* p = row_partials + tile * stride;
            global_sum += p[1] * corr_lut[tile];
        }
        global_sum_shared = global_sum;
    }
    __syncthreads();

    const float inv_sum = global_sum_shared > 0.0f ? 1.0f / global_sum_shared : 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float g = 0.0f;
        for (int tile = 0; tile < n_tiles; tile++) {
            const float* p = row_partials + tile * stride;
            g += p[2 + d] * corr_lut[tile];
        }
        out[((size_t)global_row * n_heads + h) * head_dim + d] = g * inv_sum;
    }
}
