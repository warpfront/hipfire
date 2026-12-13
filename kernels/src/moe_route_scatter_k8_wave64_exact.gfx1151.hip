// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.
//
// Fused Qwen4 E256/top-8 router + grouped scatter, one launch (exact gfx1151, 1..=8 rows).
//
// The module source is assembled by `kernels::moe_route_scatter_k8_wave64_exact_src`: the
// shipped `moe_router_softmax_topk_k8_wave64_exact.hip` with ONLY its kernel header rewritten
// into a device function (`moe_router_k8_wave64_exact_body`) and its one `lane = threadIdx.x`
// line made wave-relative (`threadIdx.x & 63`), then `qwen4_moe_scatter_fused_k8.hip`, then this
// unit: it adds no arithmetic of its own. The module is compiled wave64 (the router's own
// `-mwavefrontsize64` flag line rides in the router text).
//
//   phase 1  wave w (w < n_rows) routes row w with `moe_router_k8_wave64_exact_body` on the
//            row-offset pointers: the very text of the one-row kernel the gfx1151 verify window
//            launches once per row (softmax, top-8, renorm and the topk_idx / topk_w stores).
//   barrier  __syncthreads(): every wave's topk_idx stores are visible to the whole CTA.
//   phase 2  `qwen4_moe_scatter_body<scan, ORDERED = true>` over the `n_rows * 8` slots (the body
//            of moe_scatter_fused_k8: LDS histogram, padded prefix, bucket fill, tile ids) with
//            the bucket fill on the first 32 lanes in ascending slot order.
//
// Outputs are byte for byte those of the chain (one router launch per row, then the scatter):
// topk_idx, topk_w, expert_token_counts, expert_offsets, expert_tile_ids; sorted_slot_index /
// inverse_perm up to the order of the slots INSIDE one expert's bucket, which the chain's atomic
// fill leaves to wave arrival order (a race). The ORDERED fill pins it to ascending slot order.
// No device counter and no cross-workgroup state, so the launch records and replays like any
// single-CTA kernel.
//
// Launch: grid [1,1,1], block [512,1,1] (8 wave64 waves), dynamic LDS = n_experts * 4.

#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__)
#error "moe_route_scatter_k8_wave64_exact.gfx1151.hip is gfx1151-only"
#endif

#define ROUTE_SCATTER_W64_ROWS 8
#define ROUTE_SCATTER_W64_NEXP (ROUTER_EXACT_PER_LANE * 64)

__launch_bounds__(ROUTE_SCATTER_W64_ROWS * 64)
extern "C" __global__ void moe_route_scatter_k8_wave64_exact(
    const float* __restrict__ logits,       // [n_rows, 256] raw router logits
    int* topk_idx,                          // [n_rows, 8]  (router output, scatter input)
    float* __restrict__ topk_w,             // [n_rows, 8]
    int n_rows,                             // 1..=8
    int norm_topk,
    int* __restrict__ expert_token_counts,  // [256]
    int* __restrict__ expert_offsets,       // [257]
    int* __restrict__ sorted_slot_index,    // [m_total_max] (-1 padding)
    int* __restrict__ expert_tile_ids,      // [m_total_max / block_m]
    int* __restrict__ inverse_perm,         // [n_rows * 8]
    int m_total_max,
    int block_m
) {
    // Wave w routes row w; waves past n_rows skip the router but still reach the barrier.
    const int row = threadIdx.x >> 6;
    if (row < n_rows) {
        moe_router_k8_wave64_exact_body(
            logits + row * ROUTE_SCATTER_W64_NEXP,
            topk_idx + row * ROUTER_EXACT_K,
            topk_w + row * ROUTER_EXACT_K,
            ROUTE_SCATTER_W64_NEXP,
            norm_topk);
    }
    __syncthreads();
    qwen4_moe_scatter_body<QWEN4_SCATTER_DEFAULT_SCAN, true>(
        topk_idx, expert_token_counts, expert_offsets, sorted_slot_index, expert_tile_ids,
        inverse_perm, n_rows * ROUTER_EXACT_K, ROUTE_SCATTER_W64_NEXP, m_total_max, block_m);
}
