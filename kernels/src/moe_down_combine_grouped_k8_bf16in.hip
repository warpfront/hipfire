// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026
// hipfire — fixed top-8 (A3B live-k) BF16 grouped-down combine.
//
// The eight-slot twin of moe_down_combine_grouped_top10.hip's fixed ten-slot
// grammar: identical arithmetic (ascending expert-ID rank order, every
// residual / weight / output / product / accumulation rounded through the
// BF16 contract), over `token * 8` route slots. The incumbent ten-slot source
// is untouched; Flash-Next keeps its recorded symbols and identity.

#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>

using __hip_bfloat16 = hip_bfloat16;

static __device__ __forceinline__ __hip_bfloat16 moe_k8_bf16_round(float value) {
    return static_cast<__hip_bfloat16>(value);
}

static __device__ __forceinline__ float moe_k8_bf16_to_f32(__hip_bfloat16 value) {
    return static_cast<float>(value);
}

// `inverse_perm[token * 8 + rank]` maps a route slot to the sorted grouped
// row. Ranks are selected by ascending expert ID, and residual, weight,
// output, product, and every accumulation are each rounded through the source
// BF16 contract before the next rank — the exact moe_down_combine_grouped law
// at eight slots.
static __device__ __forceinline__ float moe_down_widen_k8(float v) { return v; }
static __device__ __forceinline__ float moe_down_widen_k8(unsigned short b) {
    return __uint_as_float((unsigned int)b << 16);
}

// The BF16-input combine's rank order, once per token: the eight route ranks
// in ascending expert ID as (grouped row or -1, BF16-rounded weight bits).
// Grid [ceil(tokens / 64)], block 64.
extern "C" __global__ __launch_bounds__(64) void moe_combine_order_k8(
    const int* __restrict__ inverse_perm, const int* __restrict__ topk_indices,
    const float* __restrict__ topk_weights, int2* __restrict__ order, int grouped_rows,
    int tokens, int n_experts) {
    const int token = blockIdx.x * blockDim.x + threadIdx.x;
    if (token >= tokens) return;
    const size_t route_base = (size_t)token * 8;
    int expert[8];
    int used_ranks = 0;
#pragma unroll
    for (int rank = 0; rank < 8; ++rank) {
        expert[rank] = topk_indices[route_base + rank];
        // Id outside [0, n_experts): unrouted, never selected (order slot stays (-1, 0)).
        if (expert[rank] < 0 || expert[rank] >= n_experts) used_ranks |= 1 << rank;
    }
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        int selected_rank = -1, selected_expert = 0x7fffffff;
#pragma unroll
        for (int rank = 0; rank < 8; ++rank) {
            if (!(used_ranks & (1 << rank)) && expert[rank] < selected_expert) {
                selected_expert = expert[rank];
                selected_rank = rank;
            }
        }
        if (selected_rank < 0) {  // no rank left: adds a zero (the sum is unchanged)
            order[route_base + c] = make_int2(-1, 0);
            continue;
        }
        used_ranks |= 1 << selected_rank;
        const int grouped_row = inverse_perm[route_base + selected_rank];
        const float weight =
            moe_k8_bf16_to_f32(moe_k8_bf16_round(topk_weights[route_base + selected_rank]));
        order[route_base + c] = make_int2(
            (grouped_row >= 0 && grouped_row < grouped_rows) ? grouped_row : -1,
            __float_as_int(weight));
    }
}

// `moe_combine_order_k8` under the EP partial tile mask: a rank whose expert
// another rank owns (`owner[expert] != rank`) keeps its place and its BF16
// weight but gets row -1. Every consumer substitutes a +0 BF16 row for -1, so
// the multiply, add and rounding of that zero term still run in the
// eight-term order. Grid [ceil(tokens / 64)], block 64.
extern "C" __global__ __launch_bounds__(64) void moe_combine_order_k8_owned(
    const int* __restrict__ inverse_perm, const int* __restrict__ topk_indices,
    const float* __restrict__ topk_weights, int2* __restrict__ order, int grouped_rows,
    int tokens, int n_experts, const int* __restrict__ owner, int rank) {
    const int token = blockIdx.x * blockDim.x + threadIdx.x;
    if (token >= tokens) return;
    const size_t route_base = (size_t)token * 8;
    int expert[8];
    int used_ranks = 0;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        expert[r] = topk_indices[route_base + r];
        if (expert[r] < 0 || expert[r] >= n_experts) used_ranks |= 1 << r;
    }
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        int selected_rank = -1, selected_expert = 0x7fffffff;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (!(used_ranks & (1 << r)) && expert[r] < selected_expert) {
                selected_expert = expert[r];
                selected_rank = r;
            }
        }
        if (selected_rank < 0) {
            order[route_base + c] = make_int2(-1, 0);
            continue;
        }
        used_ranks |= 1 << selected_rank;
        const int grouped_row = inverse_perm[route_base + selected_rank];
        const float weight =
            moe_k8_bf16_to_f32(moe_k8_bf16_round(topk_weights[route_base + selected_rank]));
        const bool live = grouped_row >= 0 && grouped_row < grouped_rows &&
                          owner[selected_expert] == rank;
        order[route_base + c] = make_int2(live ? grouped_row : -1, __float_as_int(weight));
    }
}

// Grouped down stored as BF16 bits, eight columns per thread, in
// moe_combine_order_k8's order: all eight ranks' 16-byte slices are loaded
// before the in-order accumulation, and each column runs the exact
// moe_down_combine_grouped arithmetic. Grid [ceil(hidden / 512), tokens],
// block 64, hidden % 8 == 0.
//
// `initial_zero`: the destination was just cleared to +0.0 by a ClearOp and
// carries no residual, so the accumulator starts as a register +0.0 and the
// destination is write-only. Only the `_zinit` symbol instantiates it; the
// original symbol is `false`.
template <bool initial_zero>
static __device__ __forceinline__ void moe_down_combine_grouped_k8_bf16in(
    const unsigned short* __restrict__ grouped_down, const int2* __restrict__ order,
    float* __restrict__ residual, int hidden, int tokens) {
    const int token = blockIdx.y;
    const int col0 = (blockIdx.x * 64 + threadIdx.x) * 8;
    if (token >= tokens || col0 >= hidden) return;
    const size_t route_base = (size_t)token * 8;
    uint4 rows[8];
    float wts[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int2 o = order[route_base + c];
        wts[c] = __int_as_float(o.y);
        rows[c] = o.x >= 0 ? *(const uint4*)(grouped_down + (size_t)o.x * hidden + col0)
                           : make_uint4(0, 0, 0, 0);
    }
    float* res = residual + (size_t)token * hidden + col0;
    float acc[8];
    if (initial_zero) {
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] = 0.0f;
    } else {
        const float4 r0 = *(const float4*)res, r1 = *(const float4*)(res + 4);
        acc[0] = r0.x; acc[1] = r0.y; acc[2] = r0.z; acc[3] = r0.w;
        acc[4] = r1.x; acc[5] = r1.y; acc[6] = r1.z; acc[7] = r1.w;
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        __hip_bfloat16 accumulated = moe_k8_bf16_round(acc[e]);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const unsigned int w = (&rows[c].x)[e >> 1];
            const float raw_output = __uint_as_float((e & 1) ? (w & 0xFFFF0000u) : (w << 16));
            const __hip_bfloat16 output = moe_k8_bf16_round(raw_output);
            const __hip_bfloat16 weighted = moe_k8_bf16_round(
                moe_k8_bf16_to_f32(output) * wts[c]);
            accumulated = moe_k8_bf16_round(
                moe_k8_bf16_to_f32(accumulated) + moe_k8_bf16_to_f32(weighted));
        }
        acc[e] = moe_k8_bf16_to_f32(accumulated);
    }
    *(float4*)res = make_float4(acc[0], acc[1], acc[2], acc[3]);
    *(float4*)(res + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
}

extern "C" __global__ __launch_bounds__(64) void moe_down_combine_grouped_k8_bf16in(
    const unsigned short* __restrict__ grouped_down, const int2* __restrict__ order,
    float* __restrict__ residual, int hidden, int tokens) {
    moe_down_combine_grouped_k8_bf16in<false>(grouped_down, order, residual, hidden, tokens);
}

// Same arguments and launch as the symbol above; `residual` is write-only.
extern "C" __global__ __launch_bounds__(64) void moe_down_combine_grouped_k8_bf16in_zinit(
    const unsigned short* __restrict__ grouped_down, const int2* __restrict__ order,
    float* __restrict__ residual, int hidden, int tokens) {
    moe_down_combine_grouped_k8_bf16in<true>(grouped_down, order, residual, hidden, tokens);
}
