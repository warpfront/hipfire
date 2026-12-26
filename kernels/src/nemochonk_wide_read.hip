// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 tibcsi0407
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>

__device__ __forceinline__ float nemo_read_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// One 256-thread block per token. The three input planes are stream-major;
// the output is token-major. Every thread participates in the barriers, including
// when dim is smaller than the block, and the strided loops cover the tail.
extern "C" __global__ void nemochonk_wide_read(
    const float* __restrict__ streams,
    const float* __restrict__ read_logit,
    const float* __restrict__ norm,
    float* __restrict__ out,
    int n_tokens,
    int dim,
    float eps
) {
    extern __shared__ float sdata[];
    const int tid = threadIdx.x;
    const int token = blockIdx.x;
    const long long token_base = (long long)token * dim;
    const long long stream_stride = (long long)n_tokens * dim;

    const float w0 = nemo_read_sigmoid(read_logit[0]);
    const float w1 = nemo_read_sigmoid(read_logit[1]);
    const float w2 = nemo_read_sigmoid(read_logit[2]);

    float sum_sq = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        const float s0 = streams[token_base + i];
        const float s1 = streams[stream_stride + token_base + i];
        const float s2 = streams[2 * stream_stride + token_base + i];
        // Keep the oracle's left-to-right grouping: (w0*s0 + w1*s1) + w2*s2.
        const float sum = (w0 * s0 + w1 * s1) + w2 * s2;
        sum_sq += sum * sum;
    }

    sdata[tid] = sum_sq;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // eps is inside the square root, after division by dim.
    const float inv = rsqrtf(sdata[0] / (float)dim + eps);
    for (int i = tid; i < dim; i += blockDim.x) {
        const float s0 = streams[token_base + i];
        const float s1 = streams[stream_stride + token_base + i];
        const float s2 = streams[2 * stream_stride + token_base + i];
        const float sum = (w0 * s0 + w1 * s1) + w2 * s2;
        out[token_base + i] = (sum * inv) * norm[i];
    }
}
