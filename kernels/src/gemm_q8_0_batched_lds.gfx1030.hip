// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_runtime.h>

// Q8_0 weights keep their 34-byte blocks. Four output-row waves share a
// 16-row activation tile. Each lane accumulates the same K positions in the
// same order as gemm_q8_0_batched before the original wave32 reduction.
extern "C" __global__ void gemm_q8_0_batched_lds_gfx1030(
    const unsigned char* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int m, int k, int n
) {
    constexpr int batch_tile = 16;
    constexpr int waves = 4;
    constexpr int k_tile = 256;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * waves + threadIdx.x / 32;
    const int b0 = blockIdx.y * batch_tile;
    const int groups = k / 32;
    const bool valid = row < m;
    float sum[batch_tile]{};
    __shared__ float xs[k_tile / 32][batch_tile][32];
    for (int g0 = 0; g0 < groups; g0 += k_tile / 32) {
        for (int i = threadIdx.x; i < k_tile * batch_tile; i += 32 * waves) {
            const int b = (i / 32) % batch_tile;
            const int g = i / (batch_tile * 32);
            const int ki = (g0 + g) * 32 + lane;
            xs[g][b][lane] = b0 + b < n && ki < k ? x[size_t(b0 + b) * k + ki] : 0.0f;
        }
        __syncthreads();
        if (valid) {
            for (int g = 0; g < k_tile / 32 && g0 + g < groups; ++g) {
                const auto* q = w + (size_t(row) * groups + g0 + g) * 34;
                const float dq = float(*reinterpret_cast<const _Float16*>(q)) *
                                 float(reinterpret_cast<const signed char*>(q)[2 + lane]);
                #pragma unroll
                for (int b = 0; b < batch_tile; ++b) {
                    sum[b] += dq * xs[g][b][lane];
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int b = 0; b < batch_tile; ++b) {
        if (valid && b0 + b < n) {
            float s = sum[b];
            for (int offset = 16; offset > 0; offset >>= 1) s += __shfl_down(s, offset);
            if (lane == 0) y[size_t(b0 + b) * m + row] = s;
        }
    }
}
