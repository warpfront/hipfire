// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 tibcsi0407
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>

// One 256-thread block per row. The two reductions keep the mean and the
// variance separate, and the output is required to be disjoint from the input.
extern "C" __global__ void nemochonk_layer_norm(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int n,
    int dim,
    float eps
) {
    __shared__ float red[256];
    const int row = blockIdx.x;
    if (row >= n) return;
    const long long row_offset = (long long)row * dim;
    const float* xr = x + row_offset;
    float* out_row = out + row_offset;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += 256) sum += xr[i];
    red[threadIdx.x] = sum;
    __syncthreads();
    for (int offset = 128; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset) red[threadIdx.x] += red[threadIdx.x + offset];
        __syncthreads();
    }
    const float mean = red[0] / (float)dim;
    __syncthreads();

    float variance_sum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += 256) {
        const float difference = xr[i] - mean;
        variance_sum += difference * difference;
    }
    red[threadIdx.x] = variance_sum;
    __syncthreads();
    for (int offset = 128; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset) red[threadIdx.x] += red[threadIdx.x + offset];
        __syncthreads();
    }
    const float inv = rsqrtf(red[0] / (float)dim + eps);
    for (int i = threadIdx.x; i < dim; i += 256) {
        out_row[i] = ((xr[i] - mean) * inv) * weight[i] + bias[i];
    }
}
