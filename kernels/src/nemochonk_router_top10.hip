// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 tibcsi0407
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>

// Convert an F32 to the signed key used by Rust's f32::total_cmp. The flip is
// done in the bit pattern, then reinterpreted without a numeric cast.
__device__ __forceinline__ int nemo_router_total_key(float value) {
    const int bits = __float_as_int(value);
    return bits ^ ((bits >> 31) & 0x7fffffff);
}

__device__ __forceinline__ bool nemo_router_before(
    int a,
    int b,
    const int* keys
) {
    return keys[a] > keys[b] || (keys[a] == keys[b] && a < b);
}

// One block per token. Each thread computes a strided subset of experts and
// counts the experts that precede it in the same total order as the oracle.
extern "C" __global__ void nemochonk_router_top10(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    unsigned int* __restrict__ ids,
    float* __restrict__ wts,
    int n_tokens,
    int n_experts
) {
    const int token = blockIdx.x;
    if (token >= n_tokens) return;

    __shared__ float sig[512];
    __shared__ int keys[512];
    __shared__ float top[10];
    const size_t input_base = (size_t)token * n_experts;
    const size_t output_base = (size_t)token * 10;
    for (int i = threadIdx.x; i < n_experts; i += 256) {
        const float value = 1.0f / (1.0f + expf(-logits[input_base + i]));
        sig[i] = value;
        keys[i] = nemo_router_total_key(value + bias[i]);
    }
    __syncthreads();

    for (int i = threadIdx.x; i < n_experts; i += 256) {
        int count = 0;
        for (int j = 0; j < n_experts; ++j) {
            if (nemo_router_before(j, i, keys)) {
                ++count;
                if (count >= 10) break;
            }
        }
        if (count < 10) {
            const unsigned int id = (unsigned int)i;
            ids[output_base + count] = id;
            const float weight = sig[id];
            top[count] = weight;
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float wsum = 0.0f;
        for (int rank = 0; rank < 10; ++rank) {
            const float weight = top[rank];
            wts[output_base + rank] = weight;
            wsum += weight;
        }
        for (int rank = 0; rank < 10; ++rank) {
            wts[output_base + rank] /= wsum;
        }
    }
}
