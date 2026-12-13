// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

// Inkling-2 blocked-prefill router, one launch for the projection, the score,
// the ordered top-8, the renormalised weights and the scatter histogram
// (gfx12 / RDNA4, wave32). The stable placement and inverse-permutation
// launches of `moe_scatter_stable_k8.hip` follow it unchanged.
//
// Bitwise contract: every output equals what the incumbent chain leaves,
//   gemm_f16_wmma_n16_gfx12  (logits [N, 128] F32)
//   ffn_moe_router_topk_f32  (kind 1: sigmoid + correction bias + renorm)
//   moe_scatter_stable_hist_k8 (-1 fills, per-chunk histogram cells)
// - Projection: the SAME wmma_f32_16x16x16_f16 chain per 16 x 16 tile (A = W
//   rows, B = the F32 activation row rounded to F16 by the same conversion,
//   ascending K, accumulator zero-initialised); the logits only go to LDS
//   instead of global memory.
// - Score: sg = 1 / (1 + expf(-logit)), selection score sg + bias[e], a NaN or
//   -inf selection score ranked as -FLT_MAX (still selectable).
// - Order: descending selection score, a tie to the SMALLER expert id: a total
//   order, so the wave reduction below picks exactly what the incumbent's
//   256-thread tree picks. Chosen scores are the UNBIASED sg values, summed
//   sequentially from 0.0f in rank order, w = (sg / (sum + eps)) * scale.
//
// Geometry: block 256 = 8 waves, one block per RF_TOK = 32 token rows (grid
// N / 32). Wave w owns experts [16w, 16w + 16) for both 16-token tiles (two
// accumulators sharing one A fragment per K step). The activation block streams
// through LDS: 128-wide K chunks are loaded as F32 three chunks ahead, rounded
// to F16 and stored once per block (not once per wave) into a double buffer,
// one barrier per chunk; the A fragments are prefetched the same three chunks
// ahead. After the chain, 8 lanes per token each scan 16 experts into a sorted
// register list of 8, and the 8 lists merge in 8 rounds of a 3-level head
// reduction. The block's 256 slots are consecutive flat slots (one chunk of
// the multi-workgroup scatter at groups = N / 32); their histogram cells go to
// the `part` scratch, and `inkling2_route_place_gfx12` below turns the cells
// into every map.
//
// Requires: experts == 128, top_k == 8, bias non-null, K % 128 == 0,
// N % 32 == 0, 16-byte aligned W / X (launcher-checked).

#define RF_E 128
#define RF_TOPK 8
#define RF_TOK 32
#ifndef RF_CK
#define RF_CK 128
#endif
#define RF_QPR (RF_CK / 4) /* f32x4 quads per activation row chunk */
#define RF_XQ (RF_TOK * RF_QPR / 256) /* quads per thread per chunk */
#define RF_STEPS (RF_CK / 16)
#define RF_XS (RF_CK + 8) /* LDS row stride in halves: 16-byte aligned, skews banks */
#define RF_LOWEST (-3.4028234663852886e38f) /* -FLT_MAX */

typedef _Float16 __attribute__((ext_vector_type(8))) half8_t;
typedef _Float16 __attribute__((ext_vector_type(4))) half4_t;
typedef float    __attribute__((ext_vector_type(8))) float8_t;
typedef unsigned int u32x4_t __attribute__((ext_vector_type(4)));
typedef float        f32x4_t __attribute__((ext_vector_type(4)));

extern "C" __global__ __launch_bounds__(256) void inkling2_router_fused_gfx12(
    const _Float16* __restrict__ W,     // [128, K] F16
    const float*    __restrict__ X,     // [N, K] F32
    const float*    __restrict__ bias,  // [128] F32
    int*            __restrict__ idx_out,   // [N * 8]
    float*          __restrict__ w_out,     // [N * 8]
    int*            __restrict__ part,      // [(N / 32) * 128] histogram cells (scratch)
    int*            __restrict__ sorted_slot_index, // [m_total_max], filled -1
    int*            __restrict__ expert_tile_ids,   // [m_total_max / block_m], filled -1
    int K, int N, int m_total_max, int block_m,
    float eps, float scale
) {
    __shared__ _Float16 s_x[2][RF_TOK * RF_XS];
    __shared__ float s_logit[RF_TOK][RF_E + 4];
    __shared__ int   s_ids[RF_TOK * RF_TOPK];
    __shared__ int   s_hist[RF_E];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane_m = lane & 15;
    const int k_grp = lane >> 4;
    const int blk = blockIdx.x;

    if (tid < RF_E) s_hist[tid] = 0;
    {
        const int gtid = blk * 256 + tid;
        const int stride = gridDim.x * 256;
        for (int i = gtid; i < m_total_max; i += stride) sorted_slot_index[i] = -1;
        const int ntiles = m_total_max / block_m;
        for (int i = gtid; i < ntiles; i += stride) expert_tile_ids[i] = -1;
    }

    // ---- projection: experts 16 * wave.., tokens 32 * blk.. ----
    const u32x4_t* __restrict__ wa = reinterpret_cast<const u32x4_t*>(
        W + (long long)(wave * 16 + lane_m) * K + k_grp * 8);
    // This thread's activation quads: i = tid + 256 * j, row i / QPR, quad i % QPR.
    const f32x4_t* __restrict__ xg = reinterpret_cast<const f32x4_t*>(
        X + ((long long)blk * RF_TOK + (tid / RF_QPR)) * K + (tid % RF_QPR) * 4);
    const long long xrow_step = (long long)(256 / RF_QPR) * K / 4; // rows per j, in f32x4

    float8_t acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float8_t acc1 = acc0;
    const int nchunk = K / RF_CK;

    u32x4_t ar[3][RF_STEPS];
    f32x4_t xr[3][RF_XQ];

#define RF_LOAD(S, c) do { \
        _Pragma("unroll") \
        for (int u = 0; u < RF_STEPS; u++) ar[S][u] = wa[2 * ((c) * RF_STEPS + u)]; \
        _Pragma("unroll") \
        for (int j = 0; j < RF_XQ; j++) \
            xr[S][j] = xg[(long long)j * xrow_step + (long long)(c) * (RF_CK / 4)]; \
    } while (0)
#define RF_STORE_X(S, buf) do { \
        _Pragma("unroll") \
        for (int j = 0; j < RF_XQ; j++) { \
            const int i = tid + 256 * j; \
            half4_t h; \
            h[0] = (_Float16)xr[S][j].x; h[1] = (_Float16)xr[S][j].y; \
            h[2] = (_Float16)xr[S][j].z; h[3] = (_Float16)xr[S][j].w; \
            *reinterpret_cast<half4_t*>(&s_x[(buf)][(i / RF_QPR) * RF_XS + (i % RF_QPR) * 4]) = h; \
        } \
    } while (0)
#define RF_ITER(S, c) do { \
        const int cur = (c) & 1; \
        _Pragma("unroll") \
        for (int u = 0; u < RF_STEPS; u++) { \
            const half8_t a_reg = __builtin_bit_cast(half8_t, ar[S][u]); \
            const half8_t b0 = *reinterpret_cast<const half8_t*>( \
                &s_x[cur][lane_m * RF_XS + u * 16 + k_grp * 8]); \
            const half8_t b1 = *reinterpret_cast<const half8_t*>( \
                &s_x[cur][(16 + lane_m) * RF_XS + u * 16 + k_grp * 8]); \
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_reg, b0, acc0); \
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_reg, b1, acc1); \
        } \
        if ((c) + 1 < nchunk) RF_STORE_X(((S) + 1) % 3, cur ^ 1); \
        if ((c) + 3 < nchunk) RF_LOAD(S, (c) + 3); \
        __syncthreads(); \
    } while (0)

    RF_LOAD(0, 0);
    if (1 < nchunk) RF_LOAD(1, 1);
    if (2 < nchunk) RF_LOAD(2, 2);
    RF_STORE_X(0, 0);
    __syncthreads();
    for (int c = 0; c < nchunk; c += 3) {
        RF_ITER(0, c);
        if (c + 1 < nchunk) RF_ITER(1, c + 1);
        if (c + 2 < nchunk) RF_ITER(2, c + 2);
    }
#undef RF_ITER
#undef RF_STORE_X
#undef RF_LOAD

    // acc[j] = C[expert 8 * k_grp + j][token lane_m (+ 16 for acc1)]
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        s_logit[lane_m][wave * 16 + 8 * k_grp + j] = acc0[j];
        s_logit[16 + lane_m][wave * 16 + 8 * k_grp + j] = acc1[j];
    }
    __syncthreads();

    // ---- score, ordered top-8, renorm: 8 lanes per token ----
    // Lane s of token t = tid >> 3 owns experts s + 8 m (m = 0..15, ascending ids). It keeps
    // the best 8 of its 16 in a register list sorted by (selection score desc, id asc); a
    // newcomer scanned later has the larger id, so it passes an entry only on a STRICTLY
    // greater score. The 8 lists then merge by 8 rounds of a 3-level head reduction.
    {
        const int t = tid >> 3;
        const int sl = tid & 7;
        float lv[RF_TOPK];
        int li[RF_TOPK];
        #pragma unroll
        for (int k = 0; k < RF_TOPK; k++) { lv[k] = -INFINITY; li[k] = 0x7fffffff; }
        float sc[RF_E / 8];
        #pragma unroll
        for (int m = 0; m < RF_E / 8; m++) {
            const int e = sl + 8 * m;
            const float xv = s_logit[t][e];
            const float sgv = 1.0f / (1.0f + expf(-xv));
            const float sv = sgv + bias[e];
            sc[m] = (sv >= RF_LOWEST) ? sv : RF_LOWEST;
        }
        #pragma unroll
        for (int m = 0; m < RF_E / 8; m++) {
            const int e = sl + 8 * m;
            const float v = sc[m];
            if (v > lv[RF_TOPK - 1]) {
                bool gt[RF_TOPK];
                #pragma unroll
                for (int k = 0; k < RF_TOPK; k++) gt[k] = v > lv[k];
                #pragma unroll
                for (int k = RF_TOPK - 1; k >= 0; k--) {
                    const float pv = (k > 0) ? lv[k - 1] : v;
                    const int pi = (k > 0) ? li[k - 1] : e;
                    const bool shift = (k > 0) && gt[k - 1];
                    const float nv = shift ? pv : v;
                    const int ni = shift ? pi : e;
                    lv[k] = gt[k] ? nv : lv[k];
                    li[k] = gt[k] ? ni : li[k];
                }
            }
        }
        int cidx[RF_TOPK];
        float cs[RF_TOPK];
        #pragma unroll
        for (int r = 0; r < RF_TOPK; r++) {
            float bv = lv[0];
            int bi = li[0];
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const float ov = __shfl_xor(bv, off, 32);
                const int oi = __shfl_xor(bi, off, 32);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            cidx[r] = bi;
            const float xw = s_logit[t][bi];
            cs[r] = 1.0f / (1.0f + expf(-xw));
            if (li[0] == bi) {
                #pragma unroll
                for (int k = 0; k < RF_TOPK - 1; k++) { lv[k] = lv[k + 1]; li[k] = li[k + 1]; }
                lv[RF_TOPK - 1] = -INFINITY;
                li[RF_TOPK - 1] = 0x7fffffff;
            }
        }
        float sum = 0.0f;
        #pragma unroll
        for (int r = 0; r < RF_TOPK; r++) sum += cs[r];
        const float denom = sum + eps;
        float wr = 0.0f;
        int ir = 0;
        #pragma unroll
        for (int r = 0; r < RF_TOPK; r++) {
            if (sl == r) { wr = (cs[r] / denom) * scale; ir = cidx[r]; }
        }
        const long long o = ((long long)blk * RF_TOK + t) * RF_TOPK + sl;
        idx_out[o] = ir;
        w_out[o] = wr;
        s_ids[t * RF_TOPK + sl] = ir;
    }
    __syncthreads();

    // ---- histogram cell of this chunk (slots 256 * blk .. 256 * blk + 255) ----
    atomicAdd(&s_hist[s_ids[tid]], 1);
    __syncthreads();
    if (tid < RF_E) part[blk * RF_E + tid] = s_hist[tid];
}


// ---------------------------------------------------------------------------
// Stable placement: offsets, counts, tile ids, sorted slots and the inverse map
// in one launch (the incumbent's place + inverse kernels of
// `moe_scatter_stable_k8.hip`, whose outputs this equals byte for byte for ids in
// [0, 128), which the router kernel above guarantees). Block g owns the 256
// consecutive slots of router block g; `part` holds the per-block histogram cells
// (a scratch of its own: this kernel writes `inverse_perm` while other blocks
// still read the cells). Order inside an expert is ascending flat slot, so no
// global atomic order enters any output.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void inkling2_route_place_gfx12(
    const int* __restrict__ ids,           // [G * 256] expert per flat slot
    const int* __restrict__ part,          // [G * 128] histogram cells
    int* __restrict__ counts,              // [128] padded counts
    int* __restrict__ offsets,             // [129]
    int* __restrict__ sorted_slot_index,   // [m_total_max], pre-filled -1
    int* __restrict__ expert_tile_ids,     // [m_total_max / block_m], pre-filled -1
    int* __restrict__ inverse_perm,        // [G * 256]
    int block_m
) {
    __shared__ int s_bef[2][RF_E];
    __shared__ int s_tot[2][RF_E];
    __shared__ int s_cursor[RF_E];
    __shared__ int s_pad[RF_E];
    __shared__ int s_scan[RF_E];
    __shared__ int s_wc[8][RF_E];

    const int tid = threadIdx.x;
    const int g = blockIdx.x;
    const int G = gridDim.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;

    // Per-expert before / total over the G cells, two halves in parallel.
    {
        const int e = tid & (RF_E - 1);
        const int h = tid >> 7;
        const int g2 = (G + 1) >> 1;
        const int c0 = h * g2;
        const int c1 = min(G, c0 + g2);
        int before = 0, total = 0;
        #pragma unroll 8
        for (int c = c0; c < c1; c++) {
            const int v = part[c * RF_E + e];
            before += (c < g) ? v : 0;
            total += v;
        }
        s_bef[h][e] = before;
        s_tot[h][e] = total;
    }
    for (int w = 0; w < 8; w++) s_wc[w][tid & (RF_E - 1)] = 0;
    __syncthreads();
    int padded = 0;
    if (tid < RF_E) {
        const int before = s_bef[0][tid] + s_bef[1][tid];
        const int total = s_tot[0][tid] + s_tot[1][tid];
        padded = ((total + block_m - 1) / block_m) * block_m;
        s_cursor[tid] = before;
        s_pad[tid] = padded;
        s_scan[tid] = padded;
    }
    __syncthreads();
    // Inclusive scan of the padded counts over the 128 experts.
    for (int d = 1; d < RF_E; d <<= 1) {
        int v = 0;
        if (tid < RF_E) { v = s_scan[tid]; if (tid >= d) v += s_scan[tid - d]; }
        __syncthreads();
        if (tid < RF_E) s_scan[tid] = v;
        __syncthreads();
    }
    if (tid < RF_E) {
        const int run = s_scan[tid] - padded;
        s_cursor[tid] += run;
        if (g == 0) {
            counts[tid] = padded;
            offsets[tid] = run;
            if (tid == RF_E - 1) offsets[RF_E] = s_scan[RF_E - 1];
        }
        if (tid % G == g) {
            const int tile_end = (run + padded) / block_m;
            for (int t = run / block_m; t < tile_end; t++) expert_tile_ids[t] = tid;
        }
    }
    __syncthreads();

    // Placement of this block's 256 slots.
    const int i = g * 256 + tid;
    const int my = ids[i];
    int rank = 0;
    #pragma unroll
    for (int j = 0; j < 32; j++) {
        const int other = __builtin_amdgcn_readlane(my, j);
        rank += (j < lane && other == my) ? 1 : 0;
    }
    atomicAdd(&s_wc[wave][my], 1);
    __syncthreads();
    for (int w = 0; w < wave; w++) rank += s_wc[w][my];
    const int pos = s_cursor[my] + rank;
    sorted_slot_index[pos] = i;
    inverse_perm[i] = pos;
}
