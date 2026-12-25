// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 tibcsi0407
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>

// One block per token. Each element accumulates in route order in F32, then
// the scaled values are reduced in element order so the RMS matches the oracle.
extern "C" __global__ void nemochonk_comb_norm(
    const float* __restrict__ dn,
    const float* __restrict__ wts,
    const float* __restrict__ latent_norm,
    float* __restrict__ out,
    int n_tokens,
    int dim,
    float routed_scale,
    float eps
) {
    extern __shared__ float scomb[];
    const int tid = threadIdx.x;
    const int token = blockIdx.x;
    if (token >= n_tokens) return;

    const size_t route_base = (size_t)token * 10 * dim;
    const size_t weight_base = (size_t)token * 10;
    for (int k = tid; k < dim; k += blockDim.x) {
        float comb = 0.0f;
        for (int j = 0; j < 10; ++j) {
            comb += wts[weight_base + j] * dn[route_base + (size_t)j * dim + k];
        }
        scomb[k] = comb * routed_scale;
    }
    __syncthreads();

    if (tid == 0) {
        float ss = 0.0f;
        for (int k = 0; k < dim; ++k) {
            ss += scomb[k] * scomb[k];
        }
        scomb[dim] = rsqrtf(ss / (float)dim + eps);
    }
    __syncthreads();

    for (int k = tid; k < dim; k += blockDim.x) {
        out[(size_t)token * dim + k] =
            (scomb[k] * scomb[dim]) * latent_norm[k];
    }
}
