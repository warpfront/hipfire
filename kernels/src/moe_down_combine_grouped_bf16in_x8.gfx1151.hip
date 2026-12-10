// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.
//
// gfx1151 hipcc twin of the slot-ops grouped BF16-input down combine v2
// (`moe_down_combine_grouped_bf16in_v2_pm_gfx1201`): same operands, kernarg
// layout and arithmetic as the v1 builder kernel `moe_down_combine_grouped_bf16in_pm_gfx1151`,
// but each of the 256 lanes owns eight contiguous columns, so the slot index and
// weight are block-uniform and one 16-byte load fetches eight BF16 values.
//
// Per output column m of token t:
//   acc = +0.0
//   for k in 0..k_top ascending:
//     slot = inverse_perm[t*k_top + k]; skip when (unsigned)slot >= grouped_rows
//     acc = fma(topk_weights[t*k_top + k], bf16_to_f32(y[slot*dim + m]), acc)
//   x_residual[t*dim + m] = x_residual[t*dim + m] + acc        (one RN add)
//
// Grid [n_tokens, dim / 2048, 1], block [256, 1, 1]; dim a positive multiple of 2048.

#include <hip/hip_runtime.h>

extern "C" __launch_bounds__(256) __global__ void moe_down_combine_grouped_bf16in_x8_gfx1151(
    const unsigned short* __restrict__ y,
    const int* __restrict__ inverse_perm,
    const float* __restrict__ topk_weights,
    float* __restrict__ x_residual,
    unsigned int dim,
    unsigned int k_top,
    unsigned int grouped_rows,
    unsigned int n_tokens
) {
    const unsigned int t = blockIdx.x;
    if (t >= n_tokens) return;
    const unsigned int m = blockIdx.y * 2048u + threadIdx.x * 8u;
    if (m >= dim) return;

    float acc[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) acc[j] = 0.0f;

    for (unsigned int k = 0; k < k_top; k++) {
        const unsigned int slot = (unsigned int)inverse_perm[t * k_top + k];
        if (slot >= grouped_rows) continue;
        const float w = topk_weights[t * k_top + k];
        const uint4 v = *(const uint4*)(y + (size_t)slot * dim + m);
        const unsigned int p[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            acc[2 * j] = __builtin_fmaf(w, __uint_as_float(p[j] << 16), acc[2 * j]);
            acc[2 * j + 1] = __builtin_fmaf(w, __uint_as_float(p[j] & 0xffff0000u), acc[2 * j + 1]);
        }
    }

    float4* r = (float4*)(x_residual + (size_t)t * dim + m);
    float4 r0 = r[0], r1 = r[1];
    r0.x += acc[0]; r0.y += acc[1]; r0.z += acc[2]; r0.w += acc[3];
    r1.x += acc[4]; r1.y += acc[5]; r1.z += acc[6]; r1.w += acc[7];
    r[0] = r0;
    r[1] = r1;
}
