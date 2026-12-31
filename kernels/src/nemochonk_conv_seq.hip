// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 tibcsi0407
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>

// One thread per channel, with tokens visited in their recurrence order. The
// ring is newest-at-0; weight taps run from oldest (0) to newest (3).
extern "C" __global__ void nemochonk_conv_seq(
    const float* raw,
    const float* __restrict__ w,
    float* __restrict__ ring,
    float* post,
    int channels,
    int n_tokens
) {
    const long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) {
        return;
    }

    for (int t = 0; t < n_tokens; ++t) {
        const long long index = (long long)t * channels + c;
        const float x = raw[index];
        float y = w[c*4+3] * x;
        y += w[c*4+2] * ring[c*3+0];
        y += w[c*4+1] * ring[c*3+1];
        y += w[c*4+0] * ring[c*3+2];
        const float sigmoid = 1.0f / (1.0f + expf(-y));
        post[index] = y * sigmoid;

        ring[c*3+2] = ring[c*3+1];
        ring[c*3+1] = ring[c*3+0];
        ring[c*3+0] = x;
    }
}
