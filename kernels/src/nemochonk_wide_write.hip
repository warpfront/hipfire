// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 tibcsi0407
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>

__device__ __forceinline__ float nemo_write_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// One thread per stream element. The flat index is stream-major, while update
// is token-major. The final bounds check makes a partial block tail-safe.
extern "C" __global__ void nemochonk_wide_write(
    float* __restrict__ streams,
    const float* __restrict__ update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    int n_tokens,
    int dim
) {
    const long long total = 3LL * n_tokens * dim;
    const long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= total) {
        return;
    }

    const int i = index % dim;
    const long long stream_token = index / dim;
    const int token = stream_token % n_tokens;
    const int stream = stream_token / n_tokens;

    const float keep =
        1.0f - max_forget * nemo_write_sigmoid(-retention_logit[stream]);
    const float gain = 2.0f * nemo_write_sigmoid(write_logit[stream]);
    const long long stream_index = ((long long)stream * n_tokens + token) * dim + i;
    const long long update_index = (long long)token * dim + i;
    streams[stream_index] =
        streams[stream_index] * keep + update[update_index] * gain;
}
