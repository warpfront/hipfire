// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.
//
// `hyper_write_norm_f32` of `qwen4_gemv_bf16_xf32.hip` at the Qwen4 35B stream width (hidden 2048,
// four branches) on exact gfx1201 and exact gfx1151: the same kernel text with eight columns per thread instead of
// ten (HW_NPT = HW_HIDDEN / 256), so the write, the norm's partials in u order, the 256-wide LDS
// tree, the normalized store, the next write's norm into LDS and the k4 gate quarters
// (`gemv_bf16_xf32_row` over K = 2048, lane * 8 + 256 * s, s = 0..7, `(a0 + a1) + (a2 + a3)`,
// shfl_down 16..1) are the incumbent's expressions at that width. It is a separate module so the
// 2560-wide entry and its code object are untouched.

#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>

#define HF_BF16_LO(u) __uint_as_float((u) << 16)
#define HF_BF16_HI(u) __uint_as_float((u) & 0xFFFF0000u)

#define HW_HIDDEN 2048
#define HW_NPT (HW_HIDDEN / 256)

// Decode HC write + next HC read norm (tensor_ops.hip's hyper_write_f32 and
// hyper_norm_f32 on one F32 row, bitwise): one block per branch; each thread
// writes its eight columns of the new streams, keeps them, and normalizes them
// with hyper_norm_rows' partials, 256-wide LDS tree and expression.
//
// `quarters_in` (optional) replaces `gates`: gate[b] is the k4 fold
// (q[b][0] + q[b][1]) + (q[b][2] + q[b][3]) of four quarter dots.
// `quarters_out` (optional) produces those quarters for the NEXT hyper write
// of these same streams: its norm (`next_norm`) has hyper_norm's `inv` (same
// rows), so block b normalizes its branch into LDS and waves 0..3 run
// gemv_bf16_xf32_k4's quarter b of gate rows 0..3 (gemv_bf16_xf32_row over
// that branch) — the next write then needs neither its norm nor its gate
// GEMV. `clear` (optional) zeroes `clear_elements` floats, the
// zero_f32 of a Clear step this launch absorbs. Grid [branches = 4],
// block 256, hidden == 2048.
static __device__ __forceinline__ float hf_bf16(float v) {
    return static_cast<float>(static_cast<hip_bfloat16>(v));
}

__launch_bounds__(256)
extern "C" __global__ void hyper_write_norm_h2048_f32(
    const float* __restrict__ input,
    const float* __restrict__ mixed,
    const float* __restrict__ gates,
    const float* __restrict__ quarters_in,
    float* output,
    const unsigned short* __restrict__ norm_weight,
    float* __restrict__ normalized,
    const unsigned short* __restrict__ next_norm,
    const unsigned short* __restrict__ next_inject,
    float* __restrict__ quarters_out,
    float* __restrict__ clear,
    int clear_elements,
    int branches,
    int hidden
) {
    // Grid [branches, rows]: block (branch, row) owns one branch of one token
    // row; the weights are per branch.
    const int branch = (int)blockIdx.x;
    const int row = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int woff = branch * hidden;
    const int offset = row * branches * hidden + woff;
    mixed += (size_t)row * hidden;
    gates += (size_t)row * branches;
    if (quarters_in) quarters_in += (size_t)row * 16;
    if (quarters_out) quarters_out += (size_t)row * 16;
    // Optional: a scratch prefix the following steps expect zeroed.
    if (clear) {
        const int blocks = (int)gridDim.y * branches;
        for (int i = (row * branches + branch) * 256 + tid; i < clear_elements; i += blocks * 256)
            clear[i] = 0.0f;
    }
    __shared__ float rms_sum[256];
    __shared__ __align__(16) float xn[HW_HIDDEN];
    const int wave = tid >> 5;
    const int lane = tid & 31;
    // Every load issues up front, including the next write's norm weights and
    // (waves 0..3) its gate row quarter: gemv_bf16_xf32_row's eight bf16 per
    // lane at lane * 8 + s * 256, s = 0..7 for K = 2048.
    float raw[HW_NPT], mix[HW_NPT], weight[HW_NPT], next_weight[HW_NPT];
    uint4 wv[HW_NPT];
#pragma unroll
    for (int u = 0; u < HW_NPT; ++u) {
        raw[u] = input[offset + tid + u * 256];
        mix[u] = mixed[tid + u * 256];
        weight[u] = HF_BF16_LO((unsigned int)norm_weight[woff + tid + u * 256]);
    }
    if (quarters_out) {
#pragma unroll
        for (int u = 0; u < HW_NPT; ++u)
            next_weight[u] = HF_BF16_LO((unsigned int)next_norm[woff + tid + u * 256]);
        if (wave < 4) {
            const unsigned short* w_row = next_inject + (size_t)wave * 4 * hidden + woff;
#pragma unroll
            for (int s = 0; s < HW_NPT; ++s) wv[s] = *(const uint4*)(w_row + lane * 8 + s * 256);
        }
    }
    const float* q = quarters_in + branch * 4;
    const float gate_logit = hf_bf16(
        quarters_in ? (q[0] + q[1]) + (q[2] + q[3]) : gates[branch]);
    const float gate_scaled = hf_bf16(gate_logit / (float)branches);
    const float gate = hf_bf16(2.0f * hf_bf16(1.0f / (1.0f + expf(-gate_scaled))));
    float partial = 0.0f;
#pragma unroll
    for (int u = 0; u < HW_NPT; ++u) {
        const float injection = hf_bf16(gate * hf_bf16(mix[u]));
        raw[u] = hf_bf16(hf_bf16(raw[u]) + injection);
        output[offset + tid + u * 256] = raw[u];
        const float normed_in = hf_bf16(raw[u]);
        partial += normed_in * normed_in;
    }
    rms_sum[tid] = partial;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) rms_sum[tid] += rms_sum[tid + stride];
        __syncthreads();
    }
    const float inv = rsqrtf(rms_sum[0] / (float)hidden + 1.0e-6f);
#pragma unroll
    for (int u = 0; u < HW_NPT; ++u) {
        normalized[offset + tid + u * 256] = hf_bf16(hf_bf16(raw[u]) * inv * (1.0f + weight[u]));
    }
    if (!quarters_out) return;
#pragma unroll
    for (int u = 0; u < HW_NPT; ++u) {
        xn[tid + u * 256] = hf_bf16(hf_bf16(raw[u]) * inv * (1.0f + next_weight[u]));
    }
    __syncthreads();
    if (wave >= 4) return;
    // gemv_bf16_xf32_row's accumulation for K = 2048, on the preloaded row.
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
    for (int s = 0; s < HW_NPT; ++s) {
        const float4 xa = *(const float4*)(xn + lane * 8 + s * 256);
        const float4 xb = *(const float4*)(xn + lane * 8 + s * 256 + 4);
        a0 += HF_BF16_LO(wv[s].x) * xa.x;
        a1 += HF_BF16_HI(wv[s].x) * xa.y;
        a2 += HF_BF16_LO(wv[s].y) * xa.z;
        a3 += HF_BF16_HI(wv[s].y) * xa.w;
        a0 += HF_BF16_LO(wv[s].z) * xb.x;
        a1 += HF_BF16_HI(wv[s].z) * xb.y;
        a2 += HF_BF16_LO(wv[s].w) * xb.z;
        a3 += HF_BF16_HI(wv[s].w) * xb.w;
    }
    float sum = (a0 + a1) + (a2 + a3);
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down(sum, off);
    if (lane == 0) quarters_out[wave * 4 + branch] = sum;
}
