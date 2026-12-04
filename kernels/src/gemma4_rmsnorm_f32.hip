// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>

// Keep this reduction identical to rmsnorm_f32: same strided sum order, LDS
// halving tree, and rounded rsqrt input for both Gemma4 fusion kernels.
__device__ __forceinline__ float gemma4_rmsnorm_rms(
    const float* x,
    int n,
    float eps,
    float* sdata
) {
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = x[i];
        sum_sq += v * v;
    }
    sdata[threadIdx.x] = sum_sq;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sdata[threadIdx.x] += sdata[threadIdx.x + s];
        __syncthreads();
    }
    return rsqrtf(sdata[0] / (float)n + eps);
}

// Grid segments are Q heads, K heads, then (when vw != nullptr) V heads.
// q_heads and kv_heads are totals across tokens; each block normalizes one
// contiguous head in place and preserves rmsnorm_batched's multiply order.
extern "C" __global__ void gemma4_rmsnorm_qkv_f32(
    float* __restrict__ q,
    const float* __restrict__ qw,
    float* __restrict__ k,
    const float* __restrict__ kw,
    float* __restrict__ v,
    const float* __restrict__ vw,
    int q_heads,
    int kv_heads,
    int n,
    float eps
) {
    extern __shared__ float sdata[];
    const int head = blockIdx.x;
    float* row;
    const float* weight;
    if (head < q_heads) {
        row = q + (long long)head * n;
        weight = qw;
    } else if (head < q_heads + kv_heads) {
        const int kv_head = head - q_heads;
        row = k + (long long)kv_head * n;
        weight = kw;
    } else {
        const int v_head = head - q_heads - kv_heads;
        row = v + (long long)v_head * n;
        weight = vw;
    }

    const float rms = gemma4_rmsnorm_rms(row, n, eps, sdata);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        row[i] = row[i] * weight[i] * rms;
    }
}

// One block per row. Inputs and output are distinct; force the final norm
// multiply to round before the separate residual addition, as in the unfused
// RMSNorm store followed by add_f32.
extern "C" __global__ void gemma4_rmsnorm_residual_f32(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ residual,
    float* __restrict__ out,
    int rows,
    int n,
    float eps
) {
    extern __shared__ float sdata[];
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int base = row * n;
    const float* x_row = x + (long long)row * n;
    const float rms = gemma4_rmsnorm_rms(x_row, n, eps, sdata);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        #pragma clang fp contract(off)
        const int idx = base + i;
        const float norm = x[idx] * weight[i] * rms;
        out[idx] = residual[idx] + norm;
    }
}
