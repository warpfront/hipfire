// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.
//
// Single-token decode BF16 GEMVs of the Qwen4 35B-A3B geometry on exact gfx1201, specialised on
// the shapes the 35B decode step launches. Every entry is byte-identical to the incumbent in
// `qwen4_gemv_bf16_xf32.hip` it replaces: the same per-lane four-chain accumulation over the same
// element positions (lane l, position l * 8 + 256 * s, chains a0..a3 in that file's order and
// FMA contraction), the same `(a0 + a1) + (a2 + a3)` fold and the same 16/8/4/2/1 pairing tree,
// and for the quarter-split and scaled-add forms the same epilogues. What changes is the code
// shape: K is a compile-time constant, so every weight and activation load of a row is issued
// before the first FMA (no K-dependent loop control, no scalar tail), which is what keeps the
// small decode GEMVs at the DRAM streaming rate instead of ~30 % below it.
//
//   gemv_bf16_xf32_k4_k8192_dec               == gemv_bf16_xf32_k4 at K = 8192
//                                                (HC down 256 x 8192 with the hc_act epilogue,
//                                                 HC block-inject 4 x 8192)
//   gemv_bf16_xf32_x4_k2048_dec               == gemv_bf16_xf32_x4 at K = 2048
//                                                (router, selector, shared gate/up; also the
//                                                 single-matrix gemv_bf16_xf32 at K = 2048 with
//                                                 three empty matrices)
//   gemv_bf16_xf32_bf16_scaled_add_k512_dec   == gemv_bf16_xf32_bf16_scaled_add at K = 512
//                                                (shared-expert down, two rows per wave)
//
// Launch geometry: k4 grid [M] block 128; x4 grid [sum(M)] block 32; scaled_add grid
// [ceil(M / 2)] block 32.

#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>

// bf16 -> f32 is a lossless 16-bit shift; within each u32 of a dwordx4 the LOW half is the even
// element, the HIGH half the odd one.
#define HF_BF16_LO(u) __uint_as_float((u) << 16)
#define HF_BF16_HI(u) __uint_as_float((u) & 0xFFFF0000u)

// One dwordx4 (8 bf16 weights) against 8 activations into the four chains, in the incumbent's
// per-chain order.
static __device__ __forceinline__ void dec_step(float& a0, float& a1, float& a2, float& a3,
                                                const uint4 wv, const float4 xa, const float4 xb) {
    a0 += HF_BF16_LO(wv.x) * xa.x;
    a1 += HF_BF16_HI(wv.x) * xa.y;
    a2 += HF_BF16_LO(wv.y) * xa.z;
    a3 += HF_BF16_HI(wv.y) * xa.w;
    a0 += HF_BF16_LO(wv.z) * xb.x;
    a1 += HF_BF16_HI(wv.z) * xb.y;
    a2 += HF_BF16_LO(wv.w) * xb.z;
    a3 += HF_BF16_HI(wv.w) * xb.w;
}

// One wave's dot product of a row of `STEPS * 256` weights against `x` (lane l reads positions
// l * 8 + 256 * s), valid in lane 0 after the incumbent's shuffle tree.
template <int STEPS>
static __device__ __forceinline__ float dec_row(const unsigned short* __restrict__ w_row,
                                                const float* __restrict__ x, int lane) {
    uint4 wv[STEPS];
    float4 xa[STEPS], xb[STEPS];
#pragma unroll
    for (int s = 0; s < STEPS; ++s) wv[s] = *(const uint4*)(w_row + lane * 8 + s * 256);
#pragma unroll
    for (int s = 0; s < STEPS; ++s) {
        xa[s] = *(const float4*)(x + lane * 8 + s * 256);
        xb[s] = *(const float4*)(x + lane * 8 + s * 256 + 4);
    }
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
    for (int s = 0; s < STEPS; ++s) dec_step(a0, a1, a2, a3, wv[s], xa[s], xb[s]);
    float sum = (a0 + a1) + (a2 + a3);
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down(sum, offset);
    }
    return sum;
}

// HC projections: four waves split each row's K = 8192 into quarters of 2048 (eight steps per
// lane), quarter sums fold as (q0 + q1) + (q2 + q3), `hc_act` applies hc_activation_fused_f32.
__launch_bounds__(128)
extern "C" __global__ void gemv_bf16_xf32_k4_k8192_dec(
    const unsigned short* __restrict__ W,  // [M, 8192] bf16 (raw u16)
    const float*          __restrict__ x,  // [8192] F32
    float*                __restrict__ y,  // [M] F32
    int M,
    float scale,
    int hc_act
) {
    __shared__ float quarter[4];
    const int row = blockIdx.x;
    if (row >= M) return;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float s = dec_row<8>(W + (size_t)row * 8192 + wave * 2048, x + wave * 2048, lane);
    if (lane == 0) quarter[wave] = s;
    __syncthreads();
    if (threadIdx.x != 0) return;
    float value = (quarter[0] + quarter[1]) + (quarter[2] + quarter[3]);
    if (hc_act) {
        value = static_cast<float>(static_cast<hip_bfloat16>(value));
        value *= scale;
        value = static_cast<float>(static_cast<hip_bfloat16>(value));
        value = value / (1.0f + expf(-value));
        value = static_cast<float>(static_cast<hip_bfloat16>(value));
    }
    y[row] = value;
}

// Four BF16 matrices of width K = 2048 reading the same x: blocks [0, M0) are rows of W0, the
// next M1 rows of W1, and so on. One wave per row, grid [M0 + M1 + M2 + M3].
__launch_bounds__(32)
extern "C" __global__ void gemv_bf16_xf32_x4_k2048_dec(
    const unsigned short* __restrict__ W0,
    const unsigned short* __restrict__ W1,
    const unsigned short* __restrict__ W2,
    const unsigned short* __restrict__ W3,
    const float*          __restrict__ x,
    float* __restrict__ y0,
    float* __restrict__ y1,
    float* __restrict__ y2,
    float* __restrict__ y3,
    int M0, int M1, int M2, int M3
) {
    int row = blockIdx.x;
    const unsigned short* W = W0;
    float* y = y0;
    if (row >= M0) {
        row -= M0; W = W1; y = y1;
        if (row >= M1) {
            row -= M1; W = W2; y = y2;
            if (row >= M2) {
                row -= M2; W = W3; y = y3;
                if (row >= M3) return;
            }
        }
    }
    const float sum = dec_row<8>(W + (size_t)row * 2048, x, threadIdx.x);
    if (threadIdx.x == 0) y[row] = sum;
}

// bf16_scaled_add of one GEMV row into the residual, bf16(bf16(residual) + bf16(bf16(scalar[0]) *
// bf16(W[row] . x))) (the incumbent's expression), K = 512. One wave owns two consecutive rows:
// the weight loads of both are in flight together, and the two lane reductions share their first
// pairing step (lanes 0..15 take row 0's partials and lanes 16..31 row 1's, each half then runs
// the 8/4/2/1 tail, so every row sees the incumbent's pairing tree). Row 0's total ends in lane
// 0, row 1's in lane 16.
__launch_bounds__(32)
extern "C" __global__ void gemv_bf16_xf32_bf16_scaled_add_k512_dec(
    const unsigned short* __restrict__ W,  // [M, 512] bf16 (raw u16)
    const float*          __restrict__ x,  // [512] F32
    float*                __restrict__ residual,  // [M] F32
    const float*          __restrict__ scalar,  // [1]
    int M
) {
    const int lane = threadIdx.x;
    const int row0 = blockIdx.x * 2;
    const int row1 = row0 + 1 < M ? row0 + 1 : row0;
    uint4 wv0[2], wv1[2];
    float4 xa[2], xb[2];
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        wv0[s] = *(const uint4*)(W + (size_t)row0 * 512 + lane * 8 + s * 256);
        wv1[s] = *(const uint4*)(W + (size_t)row1 * 512 + lane * 8 + s * 256);
        xa[s] = *(const float4*)(x + lane * 8 + s * 256);
        xb[s] = *(const float4*)(x + lane * 8 + s * 256 + 4);
    }
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        dec_step(a0, a1, a2, a3, wv0[s], xa[s], xb[s]);
        dec_step(b0, b1, b2, b3, wv1[s], xa[s], xb[s]);
    }
    const float p0 = (a0 + a1) + (a2 + a3);
    const float p1 = (b0 + b1) + (b2 + b3);
    const bool hi = lane >= 16;
    float t = (hi ? p1 : p0) + __shfl_xor(hi ? p0 : p1, 16);
    for (int offset = 8; offset > 0; offset >>= 1) {
        t += __shfl_down(t, offset);
    }
    if ((lane & 15) != 0) return;
    const int row = hi ? row0 + 1 : row0;
    if (row >= M) return;
    const hip_bfloat16 lhs = static_cast<hip_bfloat16>(residual[row]);
    const hip_bfloat16 rhs = static_cast<hip_bfloat16>(t);
    const hip_bfloat16 gate = static_cast<hip_bfloat16>(scalar[0]);
    const hip_bfloat16 product = static_cast<hip_bfloat16>(
        static_cast<float>(gate) * static_cast<float>(rhs));
    residual[row] = static_cast<float>(static_cast<hip_bfloat16>(
        static_cast<float>(lhs) + static_cast<float>(product)));
}
