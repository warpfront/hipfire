// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 tibcsi0407
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>

#ifndef NEMO_INDEX_SCORE_ROWS
// Keep this default in sync with NEMO_INDEX_SCORE_ROWS_PER_TILE in index.rs.
#define NEMO_INDEX_SCORE_ROWS 4
#endif
// Eight waves of eight keys each. Keep in sync with NEMO_INDEX_SCORE_KEYS_PER_BLOCK
// in index.rs.
#define NEMO_INDEX_SCORE_KEYS_PER_BLOCK 64
#if NEMO_INDEX_SCORE_ROWS != 1 && NEMO_INDEX_SCORE_ROWS != 2 && \
    NEMO_INDEX_SCORE_ROWS != 4 && NEMO_INDEX_SCORE_ROWS != 8
#error "NEMO_INDEX_SCORE_ROWS must be 1, 2, 4, or 8"
#endif

__device__ __forceinline__ int nemo_index_rev5(int value) {
    return ((value & 1) << 4) | ((value & 2) << 2) | (value & 4) |
           ((value & 8) >> 2) | ((value & 16) >> 4);
}

// The value held by lane `lane ^ MASK`. On gfx10 and later the fixed-mask DPP and
// swizzle forms; `__shfl_xor` compiles to a generic permute.
template <int MASK>
__device__ __forceinline__ float nemo_index_xor(float value) {
#if defined(__AMDGCN__) && \
    (defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__))
    const int bits = __builtin_bit_cast(int, value);
    int other;
    if constexpr (MASK == 16) {
        other = __builtin_amdgcn_ds_swizzle(bits, 0x401f);
    } else if constexpr (MASK == 8) {
        other = __builtin_amdgcn_ds_swizzle(bits, 0x201f);
    } else if constexpr (MASK == 4) {
        other = __builtin_amdgcn_mov_dpp8(bits, 0x688fac);
    } else if constexpr (MASK == 2) {
        other = __builtin_amdgcn_mov_dpp(bits, 0x4e, 0xf, 0xf, false);
    } else {
        other = __builtin_amdgcn_mov_dpp(bits, 0xb1, 0xf, 0xf, false);
    }
    return __builtin_bit_cast(float, other);
#else
    return __shfl_xor(value, MASK);
#endif
}

// Each lane keeps one half of its sums and adds the partner's share of that half.
template <int MASK>
__device__ __forceinline__ void nemo_index_butterfly(float* partial, int lane) {
    const bool hi = (lane & MASK) != 0;
    #pragma unroll
    for (int m = 0; m < MASK; ++m) {
        const float keep = hi ? partial[2 * m + 1] : partial[2 * m];
        const float send = hi ? partial[2 * m] : partial[2 * m + 1];
        partial[m] = keep + nemo_index_xor<MASK>(send);
    }
}

__device__ __forceinline__ void nemo_index_load_query(
    float4* query,
    const float* __restrict__ iq,
    long long row0,
    int n,
    int ih,
    int id,
    int half,
    int lane
) {
    const int d = half * 128 + 4 * lane;
    #pragma unroll
    for (int r = 0; r < NEMO_INDEX_SCORE_ROWS; ++r) {
        const long long row = row0 + r;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            query[r * 4 + h] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (row < n && d < id) {
                query[r * 4 + h] = *reinterpret_cast<const float4*>(
                    iq + (row * ih + h) * id + d);
            }
        }
    }
}

__device__ __forceinline__ void nemo_index_accumulate(
    float* partial,
    const float4* query,
    const float* __restrict__ keys,
    long long row0,
    int n,
    int ih,
    int id,
    int base,
    long long end,
    long long j,
    int kk,
    int half,
    int lane
) {
    const int d = half * 128 + 4 * lane;
    const long long remaining = (long long)n - row0;
    if (d >= id || j >= end || remaining <= 0) return;
    const int rows = remaining < NEMO_INDEX_SCORE_ROWS
        ? (int)remaining : NEMO_INDEX_SCORE_ROWS;
    const long long last_position = (long long)base + row0 + rows - 1;
    if (j > last_position) return;

    const float4 key = *reinterpret_cast<const float4*>(keys + j * id + d);
    #pragma unroll
    for (int r = 0; r < NEMO_INDEX_SCORE_ROWS; ++r) {
        const long long row = row0 + r;
        if (row >= n || j > (long long)base + row) continue;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const int natural = (kk * NEMO_INDEX_SCORE_ROWS + r) * 4 + h;
            const int slot = nemo_index_rev5(natural);
            const float4 q = query[r * 4 + h];
            float sum = partial[slot];
            sum = fmaf(q.x, key.x, sum);
            sum = fmaf(q.y, key.y, sum);
            sum = fmaf(q.z, key.z, sum);
            sum = fmaf(q.w, key.w, sum);
            partial[slot] = sum;
        }
    }
}

__device__ __forceinline__ void nemo_index_finish_group(
    float* partial,
    const float* __restrict__ iw,
    float* __restrict__ score,
    long long row0,
    long long group_key0,
    int n,
    int base,
    long long end,
    int ih,
    int stride,
    float iw_scale,
    int lane
) {
    // Packed transposed butterfly: 31 shuffles reduce 32 key/row/head sums;
    // rev5 wiring leaves logical sum r in lane r.
    nemo_index_butterfly<16>(partial, lane);
    nemo_index_butterfly<8>(partial, lane);
    nemo_index_butterfly<4>(partial, lane);
    nemo_index_butterfly<2>(partial, lane);
    nemo_index_butterfly<1>(partial, lane);

    const int head = lane & 3;
    const int r = (lane >> 2) % NEMO_INDEX_SCORE_ROWS;
    const int kk = lane / (4 * NEMO_INDEX_SCORE_ROWS);
    const long long row = row0 + r;
    const long long j = group_key0 + kk;
    float weight = 0.0f;
    if (row < n) weight = iw[(long long)row * ih + head] * iw_scale;
    const float dot = partial[0];
    float value = fmaxf(dot, 0.0f) * weight;
    // The four heads are adjacent; two xor steps leave their sum in head 0.
    value += nemo_index_xor<2>(value);
    value += nemo_index_xor<1>(value);
    if ((lane & 3) == 0 && row < n && j < end) {
        float* score_row = score + (long long)row * stride;
        if (j > (long long)base + row) score_row[j] = -INFINITY;
        else score_row[j] = value;
    }
}

// The lanes of a wave share one key row, and each of the eight waves of a block
// owns eight consecutive keys. The query rows of the tile stay in registers, so
// there is no shared memory and no barrier.
extern "C" __global__ void nemochonk_index_score(
    const float* __restrict__ iq,
    const float* __restrict__ iw,
    const float* __restrict__ keys,
    float* __restrict__ score,
    int n,
    int base,
    int ih,
    int id,
    float iw_scale,
    int stride
) {
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const long long row0 = (long long)blockIdx.y * NEMO_INDEX_SCORE_ROWS;
    const long long key0 =
        (long long)blockIdx.x * NEMO_INDEX_SCORE_KEYS_PER_BLOCK + wave * 8;
    const long long end = (long long)base + n;
    if (key0 >= end) return;
    const int keys_per_step = 8 / NEMO_INDEX_SCORE_ROWS;

    if (id <= 128) {
        float4 query[NEMO_INDEX_SCORE_ROWS * 4];
        nemo_index_load_query(query, iq, row0, n, ih, id, 0, lane);
        #pragma unroll
        for (int group = 0; group < NEMO_INDEX_SCORE_ROWS; ++group) {
            const long long group_key0 = key0 + group * keys_per_step;
            if (group_key0 >= end) continue;
            float partial[32];
            #pragma unroll
            for (int s = 0; s < 32; ++s) partial[s] = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < keys_per_step; ++kk) {
                nemo_index_accumulate(
                    partial, query, keys, row0, n, ih, id, base, end,
                    group_key0 + kk, kk, 0, lane);
            }
            nemo_index_finish_group(
                partial, iw, score, row0, group_key0, n, base, end,
                ih, stride, iw_scale, lane);
        }
    } else {
        #pragma unroll
        for (int group = 0; group < NEMO_INDEX_SCORE_ROWS; ++group) {
            const long long group_key0 = key0 + group * keys_per_step;
            if (group_key0 >= end) continue;
            float partial[32];
            #pragma unroll
            for (int s = 0; s < 32; ++s) partial[s] = 0.0f;
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                float4 query[NEMO_INDEX_SCORE_ROWS * 4];
                nemo_index_load_query(query, iq, row0, n, ih, id, half, lane);
                #pragma unroll
                for (int kk = 0; kk < keys_per_step; ++kk) {
                    nemo_index_accumulate(
                        partial, query, keys, row0, n, ih, id, base, end,
                        group_key0 + kk, kk, half, lane);
                }
            }
            nemo_index_finish_group(
                partial, iw, score, row0, group_key0, n, base, end,
                ih, stride, iw_scale, lane);
        }
    }
}
