// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 tibcsi0407
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>

#define NEMO_SELECT_THREADS 256
#define NEMO_SELECT_BINS 2048

// This is the unsigned order key for Rust's total_cmp after a +0.0
// adjustment, which also makes the two signed zeroes compare equal.
static __device__ __forceinline__ unsigned int nemo_select_key(float value) {
    const unsigned int bits = __float_as_uint(value + 0.0f);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// One block per row. Three radix passes find the k-th largest key. All threads
// count into one shared histogram with shared-memory atomics. The final pass
// leaves the number of equal keys still to take; the ordered pass then emits
// selected positions by ascending position, not by rank.
extern "C" __global__ __launch_bounds__(256) void nemochonk_index_select(
    const float* __restrict__ score,
    int* __restrict__ ids,
    int n,
    int base,
    int stride,
    int topk
) {
    __shared__ unsigned int hist[NEMO_SELECT_BINS];
    __shared__ int larger_scan[NEMO_SELECT_THREADS];
    __shared__ int equal_scan[NEMO_SELECT_THREADS];
    __shared__ int totals[2];
    __shared__ unsigned int control[2];
    const int tid = threadIdx.x;
    const int t = blockIdx.x;
    if (t >= n) return;
    const long long m = (long long)base + t + 1;
    const float* score_row = score + (long long)t * stride;
    int* output = ids + (long long)t * topk;

    if (tid == 0) {
        control[0] = 0;
        control[1] = topk;
        totals[0] = 0;
        totals[1] = 0;
    }
    __syncthreads();

    unsigned int prefix_mask = 0;
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = pass == 0 ? 21 : (pass == 1 ? 10 : 0);
        const int width = pass == 2 ? 10 : 11;
        const unsigned int digit_mask = (1u << width) - 1u;
        const unsigned int prefix = control[0];
        const unsigned int remaining = control[1];
        for (int i = tid; i < NEMO_SELECT_BINS; i += NEMO_SELECT_THREADS) {
            hist[i] = 0;
        }
        __syncthreads();
        for (long long j = tid; j < m; j += NEMO_SELECT_THREADS) {
            const unsigned int key = nemo_select_key(score_row[j]);
            if ((key & prefix_mask) == prefix) {
                const unsigned int digit = (key >> shift) & digit_mask;
                atomicAdd(&hist[digit], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            unsigned int left = remaining;
            int digit = NEMO_SELECT_BINS - 1;
            while (digit > 0) {
                const unsigned int count = hist[digit];
                if (left <= count) break;
                left -= count;
                --digit;
            }
            control[0] = prefix | ((unsigned int)digit << shift);
            control[1] = left;
        }
        __syncthreads();
        prefix_mask |= digit_mask << shift;
    }

    const unsigned int threshold = control[0];
    const int need = control[1];
    for (long long group = 0; group < m; group += NEMO_SELECT_THREADS) {
        const long long j = group + tid;
        const bool valid = j < m;
        const unsigned int key = valid ? nemo_select_key(score_row[j]) : 0u;
        const int larger = valid && key > threshold;
        const int equal = valid && key == threshold;
        larger_scan[tid] = larger;
        equal_scan[tid] = equal;
        __syncthreads();

        // Inclusive scans of the two flags; the following values are
        // exclusive prefixes within this group.
        for (int offset = 1; offset < NEMO_SELECT_THREADS; offset <<= 1) {
            const int larger_value = tid >= offset ? larger_scan[tid - offset] : 0;
            const int equal_value = tid >= offset ? equal_scan[tid - offset] : 0;
            __syncthreads();
            larger_scan[tid] += larger_value;
            equal_scan[tid] += equal_value;
            __syncthreads();
        }
        const int larger_before = totals[0] + larger_scan[tid] - larger;
        const int equal_before = totals[1] + equal_scan[tid] - equal;
        const int equal_taken = min(equal_before, need);
        if (larger || (equal && equal_before < need)) {
            const int slot = larger_before + equal_taken;
            output[slot] = (int)j;
        }
        __syncthreads();
        if (tid == 0) {
            totals[0] += larger_scan[NEMO_SELECT_THREADS - 1];
            totals[1] += equal_scan[NEMO_SELECT_THREADS - 1];
        }
        __syncthreads();
    }
}
