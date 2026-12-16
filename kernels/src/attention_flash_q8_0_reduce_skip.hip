// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

// Flash attention reduce kernel — 2-pass combination of tile partials.
//
// Gemma 4 decode twin of attention_flash_q8_0_reduce.hip, paired with
// attention_flash_q8_0_tile_swa and the gfx1151 Gemma GQA tile: a tile with
// zero weight (empty or wholly below the sliding window) adds nothing and its V
// partials are never read (they may be unwritten); the global max is a
// parallel fmaxf reduction and partial loads are issued eight tiles at a time.
// Same result as the reference reduce on fully written partials.
//
// Grid: [n_heads, 1, 1]. Block: [256, 1, 1] (eight WAVE32s).
// Dynamic shared memory: max_tiles floats for the cross-tile correction
// factors. One thread retains the original sequential scalar reduction order;
// the wider block parallelizes the independent output dimensions.
//
// CRITICAL: uses 2-pass reduction (find global max first, then accumulate)
// instead of online softmax. Online softmax introduces ~1e-5 error per
// tile correction which is enough to flip argmax at decision boundaries.
// The 2-pass approach computes the exact same result as if all positions
// were processed in one pass (baseline-equivalent numerics).
//
// Pass 1: find global_max = max of all tile_max values
// Pass 2: accumulate exp(tile_max - global_max) * tile_out and sum
// Final: normalize by global_sum
//
// This is numerically equivalent to baseline because:
// - global_max = max(all scores) — exact, same as baseline
// - each tile_out = Σ exp(score - tile_max) * V
// - rescaled: tile_out * exp(tile_max - global_max)
//   = Σ exp(score - tile_max + tile_max - global_max) * V
//   = Σ exp(score - global_max) * V — exact
// - global_sum = Σ tile_sum * exp(tile_max - global_max) — exact
#include <hip/hip_runtime.h>

// One head's reduce over tiles [tile_lo, n_tiles). Every tile below tile_lo
// must have zero weight (the one-row entry passes 0). Such a tile adds
// exactly +0 to both sums, so starting past it gives the same bits.
static __device__ __forceinline__ void reduce_skip_head(
    const float* __restrict__ partials,  // [n_heads, max_tiles, 2 + head_dim]
    float* __restrict__ out,             // [n_heads, head_dim]
    int h,
    int head_dim,
    int tile_lo,
    int n_tiles,
    int max_tiles
) {
    const int tid = threadIdx.x;
    const int stride = 2 + head_dim;

    extern __shared__ float corr_lut[]; // [max_tiles]
    __shared__ float global_max_shared;
    __shared__ float global_sum_shared;
    __shared__ float wave_max[32];

    // Global max over tiles with a positive sum. fmaxf is exact and
    // order-independent, so a parallel reduction equals the reference's
    // increasing-tile serial order; it avoids a serial chain of global loads.
    float local_max = -1e30f;
    for (int tile = tile_lo + tid; tile < n_tiles; tile += blockDim.x) {
        const float* p = partials + (h * max_tiles + tile) * stride;
        if (p[1] > 0.0f)
            local_max = fmaxf(local_max, p[0]);
    }
    for (int off = warpSize / 2; off > 0; off >>= 1)
        local_max = fmaxf(local_max, __shfl_xor(local_max, off));
    if ((tid % warpSize) == 0) wave_max[tid / warpSize] = local_max;
    __syncthreads();
    if (tid == 0) {
        float global_max = -1e30f;
        for (int w = 0; w < (int)((blockDim.x + warpSize - 1) / warpSize); w++)
            global_max = fmaxf(global_max, wave_max[w]);
        global_max_shared = global_max;
    }
    __syncthreads();

    // Compute each correction once. The old 32-thread kernel recomputed the
    // same exp for every lane and for both 128-dimension halves.
    for (int tile = tile_lo + tid; tile < n_tiles; tile += blockDim.x) {
        const float* p = partials + (h * max_tiles + tile) * stride;
        corr_lut[tile] = p[1] > 0.0f ? expf(p[0] - global_max_shared) : 0.0f;
    }
    __syncthreads();

    // Preserve the reference kernel's increasing-tile global-sum order; the
    // p[1] loads are issued eight at a time so they overlap.
    if (tid == 0) {
        float global_sum = 0.0f;
        int tile = tile_lo;
        for (; tile + 8 <= n_tiles; tile += 8) {
            float s[8];
#pragma unroll
            for (int j = 0; j < 8; j++)
                s[j] = partials[(h * max_tiles + tile + j) * stride + 1];
#pragma unroll
            for (int j = 0; j < 8; j++)
                global_sum += s[j] * corr_lut[tile + j];
        }
        for (; tile < n_tiles; tile++) {
            const float* p = partials + (h * max_tiles + tile) * stride;
            global_sum += p[1] * corr_lut[tile];
        }
        global_sum_shared = global_sum;
    }
    __syncthreads();

    const float inv_sum = global_sum_shared > 0.0f ? 1.0f / global_sum_shared : 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float g = 0.0f;
        // Zero-weight tiles (empty or fully masked) add exactly 0; their V
        // partials may be unwritten, so do not read them. Loads are issued
        // eight tiles at a time; the adds keep increasing-tile order.
        int tile = tile_lo;
        for (; tile + 8 <= n_tiles; tile += 8) {
            float c[8], v[8];
#pragma unroll
            for (int j = 0; j < 8; j++) c[j] = corr_lut[tile + j];
#pragma unroll
            for (int j = 0; j < 8; j++)
                v[j] = c[j] != 0.0f ? partials[(h * max_tiles + tile + j) * stride + 2 + d] : 0.0f;
#pragma unroll
            for (int j = 0; j < 8; j++)
                if (c[j] != 0.0f) g += v[j] * c[j];
        }
        for (; tile < n_tiles; tile++) {
            const float c = corr_lut[tile];
            if (c == 0.0f) continue;
            const float* p = partials + (h * max_tiles + tile) * stride;
            g += p[2 + d] * c;
        }
        out[h * head_dim + d] = g * inv_sum;
    }
}

extern "C" __launch_bounds__(256, 4)
__global__ void attention_flash_q8_0_reduce_skip(
    const float* __restrict__ partials,  // [n_heads, max_tiles, 2 + head_dim]
    float* __restrict__ out,             // [n_heads, head_dim]
    int n_heads,
    int head_dim,
    const int* __restrict__ pos_buf,     // device buffer: pos_buf[0] = last position
    int tile_size,                       // tile_size used by tile kernel (= blockDim.x of tile)
    int max_tiles                        // partials buffer capacity per head
) {
    const int h = blockIdx.x;
    if (h >= n_heads) return;
    const int seq_len = pos_buf[0] + 1;
    const int n_tiles = min((seq_len + tile_size - 1) / tile_size, max_tiles);
    reduce_skip_head(partials, out, h, head_dim, 0, n_tiles, max_tiles);
}

// Engine lanes twin (HIPF-697), paired with the gfx1151 Gemma GQA lane tile:
// grid [n_heads, rows]; batch row `lane` = blockIdx.y reduces its own
// `[n_heads, max_tiles, 2 + head_dim]` partials at `positions[lane]` into its
// output row. It starts at the first tile with a key inside the window, the
// first tile the lane tile writes. Lanes outside `active_mask` return before
// any read or write.
extern "C" __launch_bounds__(256, 4)
__global__ void attention_flash_q8_0_reduce_skip_lanes(
    const float* __restrict__ partials,  // [rows, n_heads, max_tiles, 2 + head_dim]
    float* __restrict__ out,             // [rows, n_heads, head_dim]
    int n_heads,
    int head_dim,
    const int* __restrict__ positions,   // [rows] lane positions
    int tile_size,
    int max_tiles,
    int window,
    unsigned long long active_mask
) {
    const int h = blockIdx.x;
    const int lane = blockIdx.y;
    if (h >= n_heads || ((active_mask >> lane) & 1ULL) == 0) return;
    const int seq_len = positions[lane] + 1;
    const int n_tiles = min((seq_len + tile_size - 1) / tile_size, max_tiles);
    const int tile_lo = window > 0 && seq_len > window ? (seq_len - window) / tile_size : 0;
    const size_t lane_heads = (size_t)lane * n_heads;
    reduce_skip_head(partials + lane_heads * max_tiles * (2 + head_dim),
                     out + lane_heads * head_dim, h, head_dim, tile_lo, n_tiles, max_tiles);
}
