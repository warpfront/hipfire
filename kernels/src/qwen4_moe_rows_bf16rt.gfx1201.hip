// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.
//
// Row wrappers of the Qwen4 35B-A3B BF16-recipe decode MoE singletons for the
// row-exact verify window (exact gfx1201, `moe_program/batched_rows.rs`): the
// window's R rows share one launch, and row r's bytes are the singleton
// kernel's bytes on row r's operands.
//
// The host (crates/rdna-compute/src/moe_decode_lanes.rs `moe_lane_module_source`)
// assembles each module exactly as the A3B lane twins
// (`moe_decode_lanes_mq4rs.gfx1201.hip`):
//
//   <singleton source; its `extern "C" ... __global__` entry header rewritten
//    to `__device__ __forceinline__ void <kernel>_row_body(`; nothing else
//    changed>
//   #define HIPFIRE_QWEN4_ROWS_<X> 1
//   <this file>
//
// so every row runs the singleton kernel's own body (same arithmetic, same
// reduction order, same FMA contraction, same compiler flags: the router module
// keeps the singleton's whole-TU `-mwavefrontsize64`) with the singleton's grid
// and block, plus the row index in a spare grid dimension and the row's slice of
// every per-row operand.
//
// Layout contract: row-major f32/i32 `[rows][len]`.

#ifdef HIPFIRE_QWEN4_ROWS_ROUTER_BF16RT
// Singleton: `moe_router_softmax_topk_k8_wave64_bf16rt`, grid 1 x block 64.
extern "C" __launch_bounds__(64, 4)
__global__ void moe_router_softmax_topk_k8_wave64_bf16rt_rows(
    const float* __restrict__ logits,   // [rows, n_exp]
    int* __restrict__ topk_idx,         // [rows, 8]
    float* __restrict__ topk_w,         // [rows, 8]
    int n_exp,
    int norm_topk
) {
    const size_t r = blockIdx.x;
    moe_router_softmax_topk_k8_wave64_bf16rt_row_body(
        logits + r * (size_t)n_exp,
        topk_idx + r * 8,
        topk_w + r * 8,
        n_exp, norm_topk);
}
#endif
