// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

// Ring-addressed slotted Q8_0 KV write (HIPF-1793).
//
// The quantization arithmetic is the batched slotted writer's verbatim
// (kv_cache_write_q8_0_batched in kv_cache_write_q8_0_batched.hip), which is
// itself character-identical to the singleton writers kv_cache_write_q8_0
// and kv_cache_write_q8_0_ring: the same amax wave reduction, scale,
// inv_scale, __float2int_rn quantize and clamp. Only the destination
// addressing changes: each row writes its own slot slab (descriptor base)
// at the ring row pos % cache_capacity for window > 0 (the singleton
// sliding decode contract) or at pos for window <= 0 (the singleton full
// decode contract), so the committed KV bytes are bitwise identical to the
// singleton write on that row's slot slab viewed as a standalone cache.
//
// Grid: [total_blocks, batch_size, 1]. Block: [32, 1, 1].
// `cache_capacity` is one slot's capacity, uniform across slots.
#include <hip/hip_runtime.h>
#include "kv_slot_desc_paged.h"

extern "C" __global__ void kv_cache_write_q8_0_ring_slots(
    unsigned char* __restrict__ dst,
    const float* __restrict__ src,        // [batch_size × kv_dim]
    const int* __restrict__ positions,    // [batch_size] i32 logical position of each row
    int n_kv_heads,
    int head_dim,
    int batch_size,
    const KvSlotDesc* __restrict__ slot_descs,  // [n_slots]
    const int* __restrict__ row_slot,           // [batch_size] i32 slot index of each row
    int use_v_base,                       // nonzero writes V at desc.legacy_v_base
    int window,                           // sliding-window span; <= 0 = full causal
    int cache_capacity                   // one slot's capacity; ring modulus when window > 0
) {
    if (cache_capacity <= 0) return;
    const int gid = blockIdx.x;           // Q8_0 block index within one position
    const int bid = blockIdx.y;           // batch index
    if (bid >= batch_size) return;
    const int tid = threadIdx.x;          // 0..31

    const int blocks_per_head = head_dim / 32;
    const int total_blocks = n_kv_heads * blocks_per_head;
    if (gid >= total_blocks) return;

    const int slot = row_slot[bid];
    const KvSlotDesc desc = slot_descs[slot];
    const int per_pos_bytes = total_blocks * 34;

    const int pos = positions[bid];
    const int head_idx = gid / blocks_per_head;
    const int block_idx = gid % blocks_per_head;
    const int kv_dim = n_kv_heads * head_dim;
    const int elem_offset = bid * kv_dim + head_idx * head_dim + block_idx * 32 + tid;

    float val = src[elem_offset];

    // Warp max absolute value
    float amax = fabsf(val);
    for (int offset = 16; offset > 0; offset >>= 1)
        amax = fmaxf(amax, __shfl_xor(amax, offset));

    float scale = amax / 127.0f;
    float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(val * inv_scale);
    q = max(-127, min(127, q));

    // Ring addressing over the row's own slot slab: the singleton sliding
    // decode writes at pos % cache_capacity (kv_cache_write_q8_0_ring) and
    // the singleton full decode writes at pos (kv_cache_write_q8_0). The
    // quantization arithmetic above is verbatim from both.
    const int row = (window > 0) ? (pos % cache_capacity) : pos;
    unsigned char* out =
        dst
        + (use_v_base ? desc.legacy_v_base : desc.legacy_k_base)
        + (size_t)row * (size_t)per_pos_bytes
        + gid * 34;
    if (tid == 0) *((_Float16*)(out)) = (_Float16)scale;
    out[2 + tid] = (unsigned char)(signed char)q;
}
