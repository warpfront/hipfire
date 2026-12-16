// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.
//
// topk8_rescore_mq6g256v2_k2560 at K = 2048 (the Qwen4-35B-A3B MQ6G256V2 lm_head):
// each of the ranking copy's top 8 candidates is scored with the decode GEMV's row
// dot; x is in the head's FWHT basis. Compiled after topk8_select.hip and
// qwen4_gemv_mq6g256v2.hip.

__launch_bounds__(256)
extern "C" __global__ void topk8_rescore_mq6g256v2_k2048(
    const float* __restrict__ pv, const int* __restrict__ pi, int m,
    const char* __restrict__ A, const float* __restrict__ x, int* __restrict__ out
) {
    __shared__ int cand[8];
    __shared__ float exact[8];
    topk8_select(pv, pi, m, cand);
    const int wave = threadIdx.x >> 5;
    const float s = mq6g256v2_row_dot(A, x, cand[wave], 2048, threadIdx.x & 31);
    if ((threadIdx.x & 31) == 0) exact[wave] = s;
    __syncthreads();
    if (threadIdx.x == 0) topk8_finish(exact, cand, out);
}
