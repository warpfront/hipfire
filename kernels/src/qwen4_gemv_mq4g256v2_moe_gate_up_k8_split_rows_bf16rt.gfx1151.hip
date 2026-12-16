// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nick Woolmer
// hipfire — see LICENSE and NOTICE in the project root.
//
// Seed-matched split gate/up for the Qwen4 35B-A3B few-row MoE stage on exact gfx1151
// (MQ4G256V2 experts, M = 1024, K = 2048, K_TOP = 8, 1..=8 rows).
//
// The ABI and grid are the batched split kernel's
// (qwen4_gemv_mq4g256v2_moe_gate_up_k8_indexed_batched.hip): grid (M, K_TOP, N), 32 threads,
// one output row per wave, no LDS. The group dot is written the way the single-row paired
// kernel (gemv_mq4g256v2_moe_gate_up_k8_indexed.hip) compiles on gfx1151, with the contraction
// pinned by explicit __fmul_rn / __fmaf_rn so no toolchain change can move it:
//
//   w_i  = fma(scale, (float)nibble_i, zero)
//   gate rows (row < M/2): e = w0*x0; e = fma(w1, x1, e); then fma terms 2..7 in order
//   up rows:               e = w1*x1; e = fma(w0, x0, e); then fma terms 2..7 in order
//   acc[g & 3] += e; lane value (acc0 + acc1) + (acc2 + acc3); then shfl_down 16, 8, 4, 2, 1.
//
// Both stored values are rounded through BF16 once, in the store, with the expression of
// kernels/src/bf16_round_trip.hip: each row equals one launch of
// gemv_mq4g256v2_moe_gate_up_k8_indexed_bf16rt for that row alone.
//
// The gate/up choice is block-uniform and taken once, outside the group loop.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

static __device__ __forceinline__ float mq4v2_gate_up_bf16_rt(float v) {
    if (!isfinite(v)) return v;
    const unsigned int u = __float_as_uint(v);
    return __uint_as_float((u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u);
}

// One lane's partial over the two quad trips (eight groups of 256 weights).
template <bool GATE>
static __device__ __forceinline__ float split_rows_lane_dot(
    const char* __restrict__ row_ptr, const float* __restrict__ x_row, int tid
) {
    const int boff = tid * 4;
    const int hoff = (tid < 16) ? 0 : 4;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 1
    for (int q = 0; q < 2; ++q) {
        unsigned int h[4], pk[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const char* gp = row_ptr + (q * 4 + j) * 136;
            h[j] = *(const unsigned int*)(gp + hoff);
            pk[j] = *(const unsigned int*)(gp + 8 + boff);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int b = (q * 4 + j) * 256 + tid * 8;
            const float4 v0 = *reinterpret_cast<const float4*>(x_row + b);
            const float4 v1 = *reinterpret_cast<const float4*>(x_row + b + 4);
            const float xv[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
            const float sc = __half2float(__ushort_as_half((unsigned short)(h[j] & 0xFFFFu)));
            const float zp = __half2float(__ushort_as_half((unsigned short)(h[j] >> 16)));
            float w[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                w[i] = __fmaf_rn(sc, (float)((pk[j] >> (4 * i)) & 0xFu), zp);
            float e;
            if (GATE) {
                e = __fmul_rn(w[0], xv[0]);
                e = __fmaf_rn(w[1], xv[1], e);
            } else {
                e = __fmul_rn(w[1], xv[1]);
                e = __fmaf_rn(w[0], xv[0], e);
            }
            #pragma unroll
            for (int i = 2; i < 8; ++i) e = __fmaf_rn(w[i], xv[i], e);
            acc[j] += e;
        }
    }
    return (acc[0] + acc[1]) + (acc[2] + acc[3]);
}

__launch_bounds__(32, 16)
extern "C" __global__ void gemv_mq4g256v2_moe_gate_up_k8_split_rows_bf16rt(
    const unsigned long long* __restrict__ expert_ptrs, // [n_exp]
    const int* __restrict__ topk_indices,                // [N x K_TOP]
    const float* __restrict__ x,                         // [N x 2048]
    float* __restrict__ y_gate,                          // [N x K_TOP x MI]
    float* __restrict__ y_up,                            // [N x K_TOP x MI]
    int M, int K, int K_TOP, int n_experts
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int krank = blockIdx.y;
    const int bid = blockIdx.z;
    const int tid = threadIdx.x;
    const int mi = M >> 1;
    const long long base_out = (long long)bid * K_TOP * mi + (long long)krank * mi;

    const int expert_id = topk_indices[bid * K_TOP + krank];
    if ((unsigned)expert_id >= (unsigned)n_experts) {
        if (tid == 0) {
            if (row < mi) y_gate[base_out + row] = 0.0f;
            else          y_up[base_out + (row - mi)] = 0.0f;
        }
        return;
    }
    const char* __restrict__ A = reinterpret_cast<const char*>(expert_ptrs[expert_id]);
    const float* __restrict__ x_row = x + (long long)bid * K;
    const char* __restrict__ row_ptr = A + (long long)row * 8 * 136;

    float acc;
    if (row < mi) acc = split_rows_lane_dot<true>(row_ptr, x_row, tid);
    else          acc = split_rows_lane_dot<false>(row_ptr, x_row, tid);
    for (int offset = 16; offset > 0; offset >>= 1)
        acc += __shfl_down(acc, offset);

    if (tid == 0) {
        if (row < mi) y_gate[base_out + row] = mq4v2_gate_up_bf16_rt(acc);
        else          y_up[base_out + (row - mi)] = mq4v2_gate_up_bf16_rt(acc);
    }
}
