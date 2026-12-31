// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 tibcsi0407
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>

// One thread per output float. Unsigned loads and stores preserve every F32
// bit, including signed zeroes and NaN payloads. Invalid device ids produce a
// zero row without reading the source.
extern "C" __global__ void nemochonk_gather_rows(
    const unsigned int* __restrict__ src,
    const int* __restrict__ ids,
    unsigned int* __restrict__ out,
    int count,
    int width,
    int src_rows
) {
    const long long index = (long long)blockIdx.x * 256 + threadIdx.x;
    const long long total = (long long)count * width;
    if (index >= total) return;
    const long long row = index / width;
    const long long column = index - row * width;
    const int id = ids[row];
    unsigned int value = 0u;
    if (id >= 0 && id < src_rows) {
        value = src[(long long)id * width + column];
    }
    out[index] = value;
}
