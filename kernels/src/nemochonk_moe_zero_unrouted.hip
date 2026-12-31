// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 tibcsi0407
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>

// Clear the output rows of routes which have no grouped expert. One 32-lane
// block owns one route; routed routes return without touching their output.
__launch_bounds__(32, 16)
extern "C" __global__ void nemochonk_moe_zero_unrouted(
    const int* __restrict__ inverse,
    float* __restrict__ out,
    int routes,
    int width
) {
    const int route = (int)blockIdx.x;
    if (route >= routes || inverse[route] >= 0) return;
    const int lane = threadIdx.x;
    for (int i = lane; i < width; i += 32) {
        out[(long long)route * width + i] = 0.0f;
    }
}
