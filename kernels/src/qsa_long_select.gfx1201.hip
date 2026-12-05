// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.
//
// Tiled exact block scorer for long-prompt QSA prefill (module
// qsa_long_select_gfx1201), gfx1201 only. It replaces the score stage in front
// of the exact filter trio (qsa_filter_select.hip); every score word it writes
// is bit-identical to the fused BF16 selector's
// indexed_attention_select_score4_f32<__hip_bfloat16> and to
// indexed_attention_select_scores_rows16_bf16 (qsa_bf16_scores.hip).
//
// Arithmetic (frozen, the only thing the exactness depends on):
//   * a pooled element widens exactly (bits << 16);
//   * every (row, head) dot is ONE serial chain over ascending d, starting at
//     +0.0f, one FMA per step: dot = fma(q[d], key[d], dot). The contraction
//     policy is pinned in the source (`fp contract(off)` plus explicit
//     __builtin_fmaf), so it cannot depend on the compile flags: the shipped
//     objects compile `dot += a * p` to v_fma_f32 / v_fmac_f32 (see the
//     disassembly receipt in the commit notes);
//   * `dot / sqrt(128)` is an IEEE divide by the correctly rounded float
//     sqrt(128) (0x413504f3), no reciprocal multiply;
//   * fmaxf(., 0) clamps and the four heads are summed in head order from +0.
//
// Schedule: no LDS and no barrier. A wave owns NR consecutive query rows and
// NB*32 pooled blocks (lane j*32+l owns block base + j*32 + l, NR*4 chains per
// block live in registers). The query values of one wave are uniform, so the
// compiler issues them as scalar loads and feeds v_fma_f32 an SGPR operand: no
// LDS read per FMA. A workgroup is 8 waves = 8*NR rows over the same NB*32
// blocks (the key tile is shared through the vector cache).
//
// ABI (module qsa_long_select_gfx1201):
//   (const float* query, const __hip_bfloat16* pooled, float* scores,
//    int rows, int query_row_stride, int block_count, int compress,
//    int position_start, int score_stride)
// index_heads is 4 and index_dim is 128 by symbol; pooled rows are 16-byte
// aligned (the host checks the base). Row r (0-based within the launch)
// scores blocks below min(block_count, (position_start + r + 1) / compress)
// into scores[r * score_stride + block]; every other score word is left
// untouched. Grid [ceil(bound / (NB * 32)), ceil(rows / (8 * NR))], block 256,
// where bound may exceed the live block_count: waves past their rows'
// visible-block ceiling return before reading a pooled key, lanes past it
// read nothing.
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>

using __hip_bfloat16 = hip_bfloat16;

// Pin the policy for everything below: only the explicit fmaf fuses.
#pragma clang fp contract(off)

#define QSA_LONG_DIM 128
#define QSA_LONG_HEADS 4

// Correctly rounded float sqrt(128.0), the divisor of the incumbent's
// `dot / sqrtf((float)index_dim)`.
#define QSA_LONG_SCALE 0x1.6a09e6p+3f

static __device__ __forceinline__ float qsa_long_lo(unsigned int w) { return __uint_as_float(w << 16); }
static __device__ __forceinline__ float qsa_long_hi(unsigned int w) { return __uint_as_float(w & 0xFFFF0000u); }

template <int NR, int NB>
static __device__ __forceinline__ void qsa_long_score_body(
    const float* __restrict__ query,
    const __hip_bfloat16* __restrict__ pooled,
    float* __restrict__ scores,
    int rows,
    int query_row_stride,
    int block_count,
    int compress,
    int position_start,
    int score_stride) {
    // Wave-uniform indices (kept in SGPRs: the query loads below must be scalar loads).
    const int wave = __builtin_amdgcn_readfirstlane((int)(threadIdx.x >> 5));
    const int lane = (int)(threadIdx.x & 31);
    const int row0 = __builtin_amdgcn_readfirstlane((int)blockIdx.y * (8 * NR) + wave * NR);
    const int nrows = min(NR, rows - row0);
    if (nrows <= 0) return;
    // Largest visible-block count over the wave's rows (the last row dominates).
    const int live = min(block_count, (position_start + row0 + nrows) / compress);
    const int tile0 = __builtin_amdgcn_readfirstlane((int)blockIdx.x * (NB * 32));
    if (tile0 >= live) return;

    // Row base pointers for the wave's NR rows (clamped: a row past `rows` repeats the last,
    // its chains are computed and never stored).
    const float* qrow[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        const int rr = min(row0 + r, rows - 1);
        qrow[r] = query + (long long)rr * query_row_stride;
    }

    const uint4* krow[NB];
    bool ok[NB];
#pragma unroll
    for (int j = 0; j < NB; ++j) {
        const int block = tile0 + j * 32 + lane;
        ok[j] = block < live;
        krow[j] = reinterpret_cast<const uint4*>(pooled + (long long)(ok[j] ? block : 0) * QSA_LONG_DIM);
    }

    float acc[NB][NR][QSA_LONG_HEADS];
#pragma unroll
    for (int j = 0; j < NB; ++j)
#pragma unroll
        for (int r = 0; r < NR; ++r)
#pragma unroll
            for (int h = 0; h < QSA_LONG_HEADS; ++h) acc[j][r][h] = 0.0f;

    // One d4 step per iteration (a d8 step would need 128 SGPRs of query values and spill).
    // The key words of step d4+1 are loaded before step d4's FMAs, so the vector-load latency
    // is hidden inside the iteration. Lanes past `live` load block 0's row (always a valid
    // read: the host never launches with an empty prefix) and are masked at the store, so the
    // loads carry no exec branches; the prefetch index is clamped to the row's last word.
    uint2 kw[NB];
#pragma unroll
    for (int j = 0; j < NB; ++j) kw[j] = reinterpret_cast<const uint2*>(krow[j])[0];
#pragma unroll 1
    for (int d4 = 0; d4 < QSA_LONG_DIM / 4; ++d4) {
        float key[NB][4];
        const int dn = min(d4 + 1, QSA_LONG_DIM / 4 - 1);
#pragma unroll
        for (int j = 0; j < NB; ++j) {
            key[j][0] = qsa_long_lo(kw[j].x); key[j][1] = qsa_long_hi(kw[j].x);
            key[j][2] = qsa_long_lo(kw[j].y); key[j][3] = qsa_long_hi(kw[j].y);
            kw[j] = reinterpret_cast<const uint2*>(krow[j])[dn];
        }
#pragma unroll
        for (int r = 0; r < NR; ++r) {
#pragma unroll
            for (int h = 0; h < QSA_LONG_HEADS; ++h) {
                const float4 a = *reinterpret_cast<const float4*>(
                    qrow[r] + h * QSA_LONG_DIM + d4 * 4);
#pragma unroll
                for (int j = 0; j < NB; ++j) {
                    float v = acc[j][r][h];
                    v = __builtin_fmaf(a.x, key[j][0], v);
                    v = __builtin_fmaf(a.y, key[j][1], v);
                    v = __builtin_fmaf(a.z, key[j][2], v);
                    v = __builtin_fmaf(a.w, key[j][3], v);
                    acc[j][r][h] = v;
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < NR; ++r) {
        const int visible_blocks = (position_start + row0 + r + 1) / compress;
#pragma unroll
        for (int j = 0; j < NB; ++j) {
            const int block = tile0 + j * 32 + lane;
            if (r < nrows && ok[j] && block < visible_blocks) {
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < QSA_LONG_HEADS; ++h)
                    score += fmaxf(acc[j][r][h] / QSA_LONG_SCALE, 0.0f);
                scores[(long long)(row0 + r) * score_stride + block] = score;
            }
        }
    }
}

#ifndef QSA_LONG_NR
#define QSA_LONG_NR 4
#endif
#ifndef QSA_LONG_NB
#define QSA_LONG_NB 4
#endif

extern "C" __global__ __launch_bounds__(256) void qsa_long_score(
    const float* __restrict__ query, const __hip_bfloat16* __restrict__ pooled,
    float* __restrict__ scores, int rows, int query_row_stride, int block_count,
    int compress, int position_start, int score_stride) {
    qsa_long_score_body<QSA_LONG_NR, QSA_LONG_NB>(query, pooled, scores, rows, query_row_stride,
                                                 block_count, compress, position_start,
                                                 score_stride);
}
