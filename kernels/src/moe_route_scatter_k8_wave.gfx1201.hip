// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.
//
// Fused Qwen4 E256/top-8 router + grouped scatter, one launch (exact gfx1201, 1..=8 rows).
//
// The module source is assembled by `kernels::moe_route_scatter_k8_wave_src`: the shipped
// `moe_topk_renorm_k8_batched.hip` with ONLY the header of `moe_router_softmax_topk_k8_wave`
// rewritten into a device function (`moe_router_k8_wave_body`, the very text of the kernel),
// then `qwen4_moe_scatter_fused_k8.hip`, then this unit: it adds no arithmetic of its own.
//
//   phase 1  wave w (w < n_rows) routes row w with `moe_router_k8_wave_body`: softmax, top-8,
//            renorm, clamp and the topk_idx / topk_w stores of the incumbent router. With <= 8
//            rows the router is one workgroup, so the whole route fits the one CTA below.
//   barrier  __syncthreads(): every wave's topk_idx stores are visible to the whole CTA.
//   phase 2  `qwen4_moe_scatter_body<scan, ORDERED = true>` over the `n_rows * 8` slots (the body
//            of moe_scatter_fused_k8: LDS histogram, padded prefix, bucket fill, tile ids) with
//            the bucket fill on one wave in ascending slot order.
//
// Outputs are byte for byte those of the two-launch chain (router, scatter): topk_idx, topk_w,
// expert_token_counts, expert_offsets, expert_tile_ids; sorted_slot_index / inverse_perm up to the
// order of the slots INSIDE one expert's bucket, which the chain's atomic fill leaves to wave
// arrival order (a race). The ORDERED fill pins it to ascending slot order. No device counter and
// no cross-workgroup state, so the launch records and replays like any single-CTA kernel.
//
// Launch: grid [1,1,1], block [256,1,1], dynamic LDS = n_experts * 4.

#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1201__)
#error "moe_route_scatter_k8_wave.gfx1201.hip is gfx1201-only"
#endif

__launch_bounds__(WAVE_ROWS * 32)
extern "C" __global__ void moe_route_scatter_k8_wave(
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
    // Every wave runs the body (waves past n_rows return inside it): no wave misses the barrier.
    moe_router_k8_wave_body(logits, topk_idx, topk_w, n_rows, norm_topk);
    __syncthreads();
    qwen4_moe_scatter_body<QWEN4_SCATTER_DEFAULT_SCAN, true>(
        topk_idx, expert_token_counts, expert_offsets, sorted_slot_index, expert_tile_ids,
        inverse_perm, n_rows * K_TOP, WAVE_NEXP, m_total_max, block_m);
}
