// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 tibcsi0407
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>

// In-place squared ReLU-tanh activation. The clamp scales the tanh input;
// it is not a saturation threshold. Each element is independent, so the tail
// needs only the usual bounds check.
extern "C" __global__ void relu_clamp_sq(
    float* __restrict__ x,
    int n,
    float clamp
) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = x[i];
        const float t = fmaxf(v, 0.0f);
        const float y = clamp * tanhf(t / clamp);
        x[i] = y * y;
    }
}
