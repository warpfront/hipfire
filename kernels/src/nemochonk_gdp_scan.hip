// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 tibcsi0407
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>

// One thread owns one (head, value-row) state row. Rows are disjoint, so tokens
// and the rank loop can stay sequential without a block barrier.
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
    const long long row = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= 24 * 64) {
        return;
    }
    const int head = row / 64;
    const int r = row % 64;
    const long long state_base = row * 128;

    for (int t = 0; t < n_tokens; ++t) {
        const float alpha = expf(decay[(long long)t * 24 + head]);
        for (int c = 0; c < 128; ++c) {
            state[state_base + c] *= alpha;
        }

        for (int j = 0; j < 3; ++j) {
            const long long kbase = ((long long)t * 72 + head * 3 + j) * 128;
            const long long vbase = ((long long)t * 72 + head * 3 + j) * 64;
            const long long beta_index = (long long)t * 72 + head * 3 + j;
            float kv = 0.0f;
            for (int c = 0; c < 128; ++c) {
                kv += state[state_base + c] * k_norm[kbase + c];
            }
            const float d = (v_post[vbase + r] - kv) * beta[beta_index];
            for (int c = 0; c < 128; ++c) {
                state[state_base + c] += k_norm[kbase + c] * d;
            }
        }

        const long long qbase = ((long long)t * 24 + head) * 128;
        float output = 0.0f;
        for (int c = 0; c < 128; ++c) {
            output += state[state_base + c] * q_norm[qbase + c];
        }
        ov[((long long)t * 24 + head) * 64 + r] = output;
    }
}
