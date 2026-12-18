// SPDX-License-Identifier: Apache-2.0
// Appended to the singleton source. Each wave computes one rank. The block
// adds the rounded products to the residual in rank order, not arrival order.
#if defined(HIPFIRE_MQ2_DOWN_ROWS) || defined(HIPFIRE_MQ3_DOWN_ROWS)
#ifdef HIPFIRE_MQ2_DOWN_ROWS
#define DOWN_ENTRY gemv_mq2g256_lloyd_down_rows_exact
constexpr int group_bytes = 72, codebook_size = 16;
#else
#define DOWN_ENTRY gemv_mq3g256_lloyd_down_rows_exact
constexpr int group_bytes = 112, codebook_size = 32;
#endif

__launch_bounds__(256, 2)
extern "C" __global__ void DOWN_ENTRY(
    const unsigned long long* __restrict__ expert_ptrs,
    const int* __restrict__ topk_indices,
    const float* __restrict__ topk_weights,
    const float* __restrict__ rot_batch,
    float* __restrict__ x_residual,
    int M, int K, int K_TOP, int n_experts
) {
    const int row = blockIdx.x;
    const int rank = threadIdx.y;
    const int route = blockIdx.z * K_TOP + rank;
    const int id = topk_indices[route];
    // All waves must reach the barriers even for a rejected index.
    const bool valid = (unsigned)id < (unsigned)n_experts;
    const char* A = reinterpret_cast<const char*>(expert_ptrs[valid ? id : 0]);
    __shared__ float cb[8][codebook_size];
    __shared__ float partial[8];
    const float dot = down_rows_dot(A + row * (K / 256) * group_bytes,
                                    rot_batch + route * K, K, cb[rank]);
    if (threadIdx.x == 0)
        partial[rank] = valid ? __fmul_rn(topk_weights[route], dot) : 0.0f;
    __syncthreads();
    if (threadIdx.x == 0 && rank == 0) {
        const int output = blockIdx.z * M + row;
        float result = x_residual[output];
        #pragma unroll
        for (int r = 0; r < 8; ++r) result = __fadd_rn(result, partial[r]);
        x_residual[output] = result;
    }
}
#endif
