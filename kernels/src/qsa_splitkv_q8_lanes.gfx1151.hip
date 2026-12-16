
// Multi-lane q8 split-KV partial (fn-lanes), exact gfx1151, one-row AR lanes: the partial
// launches of up to QSA_SKV_LANES_MAX lanes of one QSA layer as ONE launch, instead of one
// per lane. Appended to qsa_decode_splitkv_q8.hip (same body, same compile flags).
//
// The lanes' q / selected rows are consecutive rows of one scratch (lane l = row l) and their
// partial records are the records of one `lanes`-row launch, so the unchanged
// qsa_decode_splitkv_merge_f32 over `lanes` rows merges every lane. The body takes the row from
// blockIdx.z, so lane l runs as row l with its own K/V caches and full capacity, and its
// position enters as `pos - l`: the body's only use of the position is
// visible = position_start + row + 1 = pos + 1, the per-lane launch's value. Every record
// byte equals the per-lane launch's.
#if defined(__gfx1151__)
#define QSA_SKV_LANES_MAX 8

struct QsaSkvLanes {
    const unsigned char* full_keys[QSA_SKV_LANES_MAX];
    const unsigned char* full_values[QSA_SKV_LANES_MAX];
    int pos[QSA_SKV_LANES_MAX];
    int full_capacity[QSA_SKV_LANES_MAX];
};

extern "C" __global__ __launch_bounds__(QSA_SKV_THREADS) void qsa_lanes_splitkv_partial_q8_gfx1151(
    const float* __restrict__ q_with_gate,
    const int* __restrict__ selected,
    float* __restrict__ partials,
    int lanes,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int budget_blocks,
    int compress,
    int capacity,
    int n_splits,
    QsaSkvLanes table) {
    const int l = (int)blockIdx.z;
    if (l >= lanes) return;
    qsa_skv_partial_body<QsaSkvQ8>(q_with_gate, table.full_keys[l], table.full_values[l],
                                   selected, partials, lanes, table.pos[l] - l, n_heads,
                                   n_kv_heads, head_dim, budget_blocks, compress, capacity,
                                   table.full_capacity[l], n_splits);
}
#undef QSA_SKV_LANES_MAX
#endif
