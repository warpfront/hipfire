// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 tibcsi0407
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>

// One block per row and 256 key columns per block. The query tile is shared;
// keys remain row-major so each key row is read contiguously.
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
    __shared__ float queries[2048];
    const int t = blockIdx.y;
    if (t >= n) return;
    for (int i = threadIdx.x; i < ih * id; i += 256) {
        queries[i] = iq[(long long)t * ih * id + i];
    }
    __syncthreads();

    const long long j = (long long)blockIdx.x * 256 + threadIdx.x;
    const long long row_end = (long long)base + n;
    if (j >= row_end) return;
    const long long position = (long long)base + t;
    float* score_row = score + (long long)t * stride;
    if (j > position) {
        score_row[j] = -INFINITY;
        return;
    }

    float dot[8];
    for (int h = 0; h < ih; ++h) {
        dot[h] = 0.0f;
    }
    for (int d = 0; d < id; ++d) {
        const float key = keys[j * id + d];
        for (int h = 0; h < ih; ++h) {
            dot[h] += queries[h * id + d] * key;
        }
    }
    float sum = 0.0f;
    for (int h = 0; h < ih; ++h) {
        const float weight = iw[(long long)t * ih + h] * iw_scale;
        const float head_dot = dot[h];
        float dot = head_dot;
        sum += fmaxf(dot, 0.0f) * weight;
    }
    score_row[j] = sum;
}
