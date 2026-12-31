// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 tibcsi0407
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>

// One 64-thread block per token/head. The first barrier also makes an in-place
// output safe: every input value has been read before any output is written.
extern "C" __global__ void nemochonk_gdp_norm(
    const float* x,
    const float* o_norm,
    float* out,
    int n_tokens,
    float eps
) {
    extern __shared__ float sdata[];
    const int tid = threadIdx.x;
    const int token_head = blockIdx.x;
    const int head = token_head % 24;
    const int base = token_head * 64;
    const float value = x[base + tid];

    sdata[tid] = value * value;
    __syncthreads();
    for (int s = 32; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // The epsilon is inside the root, after division by the 64-wide row.
    const float inv = rsqrtf(sdata[0] / 64.0f + eps);
    out[base + tid] = (value * inv) * o_norm[head * 64 + tid];
}
