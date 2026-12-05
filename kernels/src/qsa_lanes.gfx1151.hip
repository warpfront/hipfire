// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

// Multi-lane QSA decode prologue, pool and select (fn-lanes), exact gfx1151, q8 K/V, BF16
// index keys, one-row AR lanes: these launches of up to QSA_LANES_GFX1151_MAX lanes of one
// QSA layer as ONE launch per kernel, instead of one per lane. Lane `l` (blockIdx.z) runs the
// device template of its per-lane route on its own state pointers, its own position and its
// own scratch row:
//   qsa_lanes_decode_prologue_q8_gfx1151 = indexed_attention_decode_prologue_q8
//     (qsa_decode_prologue<QSA_KV_Q8, bf16>; grid [index_heads + heads + kv_heads + 1, 1, lanes])
//   qsa_lanes_pool_rope_bf16_gfx1151     = indexed_attention_pool_rope_bf16, incremental
//     (qsa_pool_rope<bf16>; grid [1, ceil(index_dim / 256), lanes]; a lane with no complete
//      block returns before its first read, as the per-lane path skips the launch)
//   qsa_lanes_select_bf16_gfx1151        = indexed_attention_select_bf16_batched
//     (qsa_select_batched<bf16>, LDS-resident scores, persistent mirror; grid [1, 1, lanes]).
//     The per-lane route is the PM score / select pair, whose selection and mirror bytes
//     equal this fused selector's (the BF16 gate of examples/qsa_select_pm_check.rs).
// Appended to tensor_ops.hip (same helpers, same compile flags).
#if defined(__gfx1151__)
#define QSA_LANES_GFX1151_MAX 8

struct QsaLanesGfx1151 {
    // Persistent per-lane state.
    unsigned char* full_keys[QSA_LANES_GFX1151_MAX];
    unsigned char* full_values[QSA_LANES_GFX1151_MAX];
    __hip_bfloat16* raw_idx[QSA_LANES_GFX1151_MAX];
    __hip_bfloat16* pooled[QSA_LANES_GFX1151_MAX];
    int* sel_persist[QSA_LANES_GFX1151_MAX];
    // Per-lane scratch row.
    float* index_row[QSA_LANES_GFX1151_MAX];
    float* qgate[QSA_LANES_GFX1151_MAX];
    float* keys[QSA_LANES_GFX1151_MAX];
    const float* values[QSA_LANES_GFX1151_MAX];
    int* selected[QSA_LANES_GFX1151_MAX];
    int pos[QSA_LANES_GFX1151_MAX];          // state.position of the lane
    int blocks[QSA_LANES_GFX1151_MAX];       // (pos + 1) / compress
    int first_block[QSA_LANES_GFX1151_MAX];  // pos / compress
};

extern "C" __global__ __launch_bounds__(256) void qsa_lanes_decode_prologue_q8_gfx1151(
    const __hip_bfloat16* index_q_norm,
    const __hip_bfloat16* q_norm,
    const __hip_bfloat16* k_norm,
    int index_heads,
    int index_dim,
    int index_kv_width,
    int heads,
    int kv_heads,
    int head_dim,
    RopeYarn yarn,
    QsaLanesGfx1151 lanes) {
    const int l = (int)blockIdx.z;
    qsa_decode_prologue<QSA_KV_Q8, __hip_bfloat16>(
        lanes.index_row[l], lanes.qgate[l], lanes.keys[l], lanes.values[l],
        lanes.full_keys[l], lanes.full_values[l], lanes.raw_idx[l], index_q_norm, q_norm,
        k_norm, index_heads, index_dim, index_kv_width, heads, kv_heads, head_dim,
        lanes.pos[l], yarn);
}

extern "C" __global__ void qsa_lanes_pool_rope_bf16_gfx1151(
    const __hip_bfloat16* norm,
    int compress,
    int index_dim,
    RopeYarn yarn,
    QsaLanesGfx1151 lanes) {
    const int l = (int)blockIdx.z;
    qsa_pool_rope<__hip_bfloat16>(lanes.raw_idx[l], lanes.pooled[l], norm, lanes.blocks[l],
                                  compress, index_dim, lanes.first_block[l], yarn);
}

extern "C" __global__ void qsa_lanes_select_bf16_gfx1151(
    int query_row_stride,
    int index_heads,
    int index_dim,
    int budget_blocks,
    int compress,
    int capacity,
    QsaLanesGfx1151 lanes) {
    const int l = (int)blockIdx.z;
    // One row per lane: the template mirrors that row into the persistent selection and never
    // touches global scores (scores_global null).
    qsa_select_batched<__hip_bfloat16>(
        lanes.index_row[l], lanes.pooled[l], lanes.selected[l], 1, query_row_stride,
        lanes.blocks[l], index_heads, index_dim, budget_blocks, compress, lanes.pos[l],
        capacity, lanes.sel_persist[l], nullptr, 0);
}
#undef QSA_LANES_GFX1151_MAX
#endif
