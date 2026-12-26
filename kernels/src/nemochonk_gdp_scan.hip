// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 tibcsi0407
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>

#ifndef NEMO_GDP_SCAN_ROWS
#define NEMO_GDP_SCAN_ROWS 4
#endif
#if NEMO_GDP_SCAN_ROWS != 4 && NEMO_GDP_SCAN_ROWS != 8
#error "NEMO_GDP_SCAN_ROWS must be 4 or 8"
#endif

// One wave owns NEMO_GDP_SCAN_ROWS neighbouring state rows of one head.
// Lane l holds columns 4l..4l+3 of each of those rows as a float4, so the
// wave loads its rows once, keeps them in registers for every token, and
// stores them once at the end. A block of 256 threads is eight waves;
// with 4 rows that is two blocks per head (48 blocks), with 8 rows one
// head per block (24 blocks).
__device__ __forceinline__ float nemo_gdp_xor(float value, int mask) {
#if defined(__AMDGCN__) && \
    (defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__))
    switch (mask) {
        case 1:
            return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(
                __builtin_bit_cast(int, value), 0xb1, 0xf, 0xf, false));
        case 2:
            return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(
                __builtin_bit_cast(int, value), 0x4e, 0xf, 0xf, false));
        case 4:
            return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp8(
                __builtin_bit_cast(int, value), 0x688fac));
        case 8:
            return __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(
                __builtin_bit_cast(int, value), 0x201f));
        case 16:
            return __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(
                __builtin_bit_cast(int, value), 0x401f));
        default:
            return __shfl_xor(value, mask);
    }
#else
    return __shfl_xor(value, mask);
#endif
}

// The lowest log2(ROWS) bits of `i` in reverse order.
__device__ __forceinline__ int nemo_gdp_rev(int i) {
#if NEMO_GDP_SCAN_ROWS == 8
    return ((i & 1) << 2) | (i & 2) | ((i & 4) >> 2);
#else
    return ((i & 1) << 1) | ((i & 2) >> 1);
#endif
}

// Reduce per-lane partial sums over the 4 columns each lane holds to one
// full dot product per row. First, inside a group of NEMO_GDP_SCAN_ROWS
// lanes, each lane gives away the half of its sums it does not keep and
// adds what it receives to the half it keeps, so lane l ends with the
// sum of row l & (ROWS-1) over its group. Then exchanges with masks
// above the group size add the other groups' sums to every lane, so
// every lane holds the full dot product of row l & (ROWS-1) and the
// groups hold the same bits.
__device__ __forceinline__ float nemo_gdp_reduce_rows(
    float partial[NEMO_GDP_SCAN_ROWS], int lane) {
    float p[NEMO_GDP_SCAN_ROWS];
#pragma unroll
    for (int r = 0; r < NEMO_GDP_SCAN_ROWS; ++r) {
        p[nemo_gdp_rev(r)] = partial[r];
    }
#pragma unroll
    for (int mask = NEMO_GDP_SCAN_ROWS / 2; mask > 0; mask /= 2) {
        const bool hi = (lane & mask) != 0;
#pragma unroll
        for (int m = 0; m < mask; ++m) {
            const float keep = hi ? p[2 * m + 1] : p[2 * m];
            const float give = hi ? p[2 * m] : p[2 * m + 1];
            p[m] = keep + nemo_gdp_xor(give, mask);
        }
    }
    float value = p[0];
#pragma unroll
    for (int mask = NEMO_GDP_SCAN_ROWS; mask <= 16; mask *= 2) {
        value += nemo_gdp_xor(value, mask);
    }
    return value;
}

// Broadcast the d value each lane computed for its own row to every lane
// in the wave, running the reduction masks in the other order: each step
// doubles the contiguous block of d values a lane knows, exchanging the
// block with the neighbouring block. Afterwards every lane holds all
// NEMO_GDP_SCAN_ROWS d values.
__device__ __forceinline__ void nemo_gdp_broadcast_d(
    float dvals[NEMO_GDP_SCAN_ROWS], int lane, float own) {
    float p[NEMO_GDP_SCAN_ROWS];
    p[0] = own;
#pragma unroll
    for (int mask = 1; mask < NEMO_GDP_SCAN_ROWS; mask *= 2) {
        const bool hi = (lane & mask) != 0;
#pragma unroll
        for (int m = mask - 1; m >= 0; --m) {
            const float mine = p[m];
            const float other = nemo_gdp_xor(mine, mask);
            p[2 * m] = hi ? other : mine;
            p[2 * m + 1] = hi ? mine : other;
        }
    }
#pragma unroll
    for (int r = 0; r < NEMO_GDP_SCAN_ROWS; ++r) {
        dvals[r] = p[nemo_gdp_rev(r)];
    }
}

extern "C" __global__ void nemochonk_gdp_scan(
    float* __restrict__ state,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ v_post,
    const float* __restrict__ decay,
    const float* __restrict__ beta,
    float* __restrict__ ov,
    int n_tokens
) {
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int rows_per_block = (int)(blockDim.x >> 5) * NEMO_GDP_SCAN_ROWS;
    const int first_row = (int)blockIdx.x * rows_per_block;
    const int head = first_row / 64;
    const int row_base = first_row % 64 + wave * NEMO_GDP_SCAN_ROWS;

    float4 st[NEMO_GDP_SCAN_ROWS];
#pragma unroll
    for (int r = 0; r < NEMO_GDP_SCAN_ROWS; ++r) {
        st[r] = ((const float4*)state)[(head * 64 + row_base + r) * 32 + lane];
    }

    for (int t = 0; t < n_tokens; ++t) {
        const float alpha = expf(decay[(long long)t * 24 + head]);
#pragma unroll
        for (int r = 0; r < NEMO_GDP_SCAN_ROWS; ++r) {
            st[r].x *= alpha;
            st[r].y *= alpha;
            st[r].z *= alpha;
            st[r].w *= alpha;
        }

#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const long long kj = (long long)t * 72 + head * 3 + j;
            const float4 kv = ((const float4*)k_norm)[kj * 32 + lane];
            float partial[NEMO_GDP_SCAN_ROWS];
#pragma unroll
            for (int r = 0; r < NEMO_GDP_SCAN_ROWS; ++r) {
                float sum = 0.0f;
                sum = fmaf(st[r].x, kv.x, sum);
                sum = fmaf(st[r].y, kv.y, sum);
                sum = fmaf(st[r].z, kv.z, sum);
                sum = fmaf(st[r].w, kv.w, sum);
                partial[r] = sum;
            }
            const float dot = nemo_gdp_reduce_rows(partial, lane);
            const int gl = lane & (NEMO_GDP_SCAN_ROWS - 1);
            const float d_own = (v_post[kj * 64 + row_base + gl] - dot) *
                                beta[kj];
            float dvals[NEMO_GDP_SCAN_ROWS];
            nemo_gdp_broadcast_d(dvals, lane, d_own);
#pragma unroll
            for (int r = 0; r < NEMO_GDP_SCAN_ROWS; ++r) {
                st[r].x = fmaf(kv.x, dvals[r], st[r].x);
                st[r].y = fmaf(kv.y, dvals[r], st[r].y);
                st[r].z = fmaf(kv.z, dvals[r], st[r].z);
                st[r].w = fmaf(kv.w, dvals[r], st[r].w);
            }
        }

        const float4 qv = ((const float4*)q_norm)[((long long)t * 24 + head) * 32 + lane];
        float partial[NEMO_GDP_SCAN_ROWS];
#pragma unroll
        for (int r = 0; r < NEMO_GDP_SCAN_ROWS; ++r) {
            float sum = 0.0f;
            sum = fmaf(st[r].x, qv.x, sum);
            sum = fmaf(st[r].y, qv.y, sum);
            sum = fmaf(st[r].z, qv.z, sum);
            sum = fmaf(st[r].w, qv.w, sum);
            partial[r] = sum;
        }
        const float dot = nemo_gdp_reduce_rows(partial, lane);
        if (lane < NEMO_GDP_SCAN_ROWS) {
            ov[((long long)t * 24 + head) * 64 + row_base + lane] = dot;
        }
    }

#pragma unroll
    for (int r = 0; r < NEMO_GDP_SCAN_ROWS; ++r) {
        ((float4*)state)[(head * 64 + row_base + r) * 32 + lane] = st[r];
    }
}
