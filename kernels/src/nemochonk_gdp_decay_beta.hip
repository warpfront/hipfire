// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 tibcsi0407
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>

__device__ __forceinline__ float nemo_decay_softplus(float x) {
    return (x > 20.0f) ? x : ((x < -20.0f) ? expf(x) : logf(1.0f + expf(x)));
}

// One launch covers both token-major ranges. Each element is read before its
// same-index output write, so decay_raw/decay and beta_raw/beta may alias.
extern "C" __global__ void nemochonk_gdp_decay_beta(
    const float* decay_raw,
    const float* dt_bias,
    const float* a_log,
    const float* beta_raw,
    float* decay,
    float* beta,
    int n_tokens
) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long decay_len = (long long)n_tokens * 24;
    const long long beta_len = (long long)n_tokens * 72;
    if (i < decay_len) {
        const int channel = i % 24;
        const float biased = decay_raw[i] + dt_bias[channel];
        const float sp = nemo_decay_softplus(biased);
        decay[i] = sp * (-expf(a_log[channel]));
    }
    if (i < beta_len) {
        beta[i] = 1.0f / (1.0f + expf(-beta_raw[i]));
    }
}
