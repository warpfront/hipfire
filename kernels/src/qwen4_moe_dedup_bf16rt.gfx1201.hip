// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.
//
// Expert-deduplicating routed MoE kernels of the Qwen4 35B-A3B row-exact verify
// window (BF16 recipe, exact gfx1201; crates/rdna-compute/src/moe_decode_lanes.rs,
// `moe_program/batched_rows.rs`).
//
// The window's R rows (1..=16) x 8 routed slots are up to 128 (row, slot) "pairs"
// per layer. One-row decode reads an expert's weights once per pair that selected
// it; rows of one window share many experts. These kernels read each distinct
// expert's weights once per QD_CHUNK pairs that selected it: one wave per
// (row tile, row, slot) pair reads the pair->expert table (tiny, L2-resident),
// orders the pairs that selected the same expert (its members) by pair index
// (pair = row * 8 + slot) and
//
//   * exits at once unless its rank among the members is a multiple of
//     QD_CHUNK, else
//   * leads the chunk of up to QD_CHUNK members from itself on: it loads the
//     expert's weights for its row tile once and computes each member's column
//     from them, writing it to that pair's own output slice. The chunks of one
//     expert run in parallel and share the weights through the cache.
//
// No host sync, no atomics, no global ordering assumption: the chunks of an
// expert are a function of the id table alone. A member's column depends only on
// its own inputs, never on which other pairs share the expert or in what order
// they are computed.
//
// Per-column arithmetic is the one-row singleton's, operation for operation (the
// structure and pinned contractions of the A3B `moe_dedup_mq4rs.gfx1201.hip`,
// whose bytes are proven equal to the plain singletons, plus the BF16 round trips
// of the Qwen4 recipe exports):
//
// gate/up (singleton `gemv_mq4g256v2_moe_gate_up_k8_indexed_k2048_nolds_bf16rt_gfx1201`,
// grid (512, 8) x 32 threads, K = 2048): see `qd_gate_up_cols`; both stored
// accumulators are rounded through BF16.
//
// routed down (singleton `gemv_mq4g128v2_moe_ninepath_d4_bf16rt`): per (row,
// slot) the activation silu(gate)*up -> FWHT128 (qt53) in registers, each rotated
// element rounded through BF16; per output row the expert's 68-byte-group row is
// dotted (acc = 0; acc += s per group, s = d1*x1 rounded, then fma d0*x0, d2*x2,
// d3*x3), the 32 lane partials are folded in the shuffle-down tree order (16, 8,
// 4, 2, 1) and the slot part is rounded through BF16; the 8 slot parts are then
// combined per output row by `a = 0; a = fma(topk_w[k], part[k], a)` for
// k = 0..7 and added into the residual. Stage A (`..._down_dedup_bf16rt_rows`)
// writes the parts of every pair into the expanded `[row][slot][2048]` scratch
// (one weight read per distinct expert); stage B (`..._down_combine_rows` of
// this module) is the singleton's combine, per row.
//
// Geometry is fixed (Qwen4 35B-A3B): hidden 2048, routed intermediate 512, gate/up
// K = 2048 (8 groups of 136 B), down K = 512 (4 groups of 68 B), 256 experts, top-8.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#ifndef QD_MINB
#define QD_MINB 8           // __launch_bounds__ min blocks per multiprocessor (register budget)
#endif
#ifndef QD_CHUNK
#define QD_CHUNK 2          // columns per weight read; more members loop (weights re-read from cache)
#endif
#ifndef QD_DOWN_ROWS
#define QD_DOWN_ROWS 32     // output rows per stage-A wave (groups of 8)
#endif
#ifndef QD_DOWN_MINB
// Stage-A __launch_bounds__ min blocks per multiprocessor. AMD clang 22 (ROCm 7.2.x) needs
// 201 VGPRs for stage A: under the 8-block budget (192) it spills 40 bytes of scratch, which
// the PM4 tape refuses (every verify window would run eager). Clang 24 (HIP 7.16, 7.17)
// fits 186 in the 8-block budget.
#if defined(__clang_major__) && __clang_major__ < 24
#define QD_DOWN_MINB 7
#else
#define QD_DOWN_MINB 8
#endif
#endif
#ifndef QD_GU_ROWS
#define QD_GU_ROWS 4        // gate/up row pairs per wave (512 % QD_GU_ROWS == 0)
#endif
// The chunk switches below serve 1..4 members; the host sizes its grids from QD_GU_ROWS and
// QD_DOWN_ROWS (`QWEN4_DEDUP_GATE_UP_ROWS` / `QWEN4_DEDUP_DOWN_ROWS`, moe_decode_lanes.rs,
// whose tests read these defines).
static_assert(QD_CHUNK >= 1 && QD_CHUNK <= 4, "the chunk switches serve 1..4 members");
static_assert(512 % QD_GU_ROWS == 0, "gate/up row tiles must cover the 512 rows");
static_assert(QD_DOWN_ROWS % 8 == 0 && 2048 % QD_DOWN_ROWS == 0,
              "stage-A row tiles are groups of 8 covering the 2048 rows");

// RN-even BF16 round trip, non-finite values unchanged (kernels/src/bf16_round_trip.hip).
static __device__ __forceinline__ float qd_bf16_rt(float v) {
    if (!isfinite(v)) return v;
    const unsigned int u = __float_as_uint(v);
    const unsigned int lsb = (u >> 16) & 1u;
    return __uint_as_float((u + 0x7FFFu + lsb) & 0xFFFF0000u);
}

// ---------------------------------------------------------------------------
// Pair table (up to 128 pairs)
// ---------------------------------------------------------------------------

struct QdMask {
    unsigned long long lo, hi;   // bit p: pair p (lo: 0..63, hi: 64..127)
};

// The pairs (< npairs) that selected expert `e`.
static __device__ __forceinline__ QdMask qd_member_mask(
    const int* __restrict__ ids, int npairs, int e
) {
    const int t = threadIdx.x;
    unsigned long long m[4];
    #pragma unroll
    for (int q = 0; q < 4; q++) {
        const int p = t + 32 * q;
        const bool in = (p < npairs) && (ids[p] == e);
        m[q] = (unsigned long long)__builtin_amdgcn_ballot_w32(in);
    }
    return QdMask{m[0] | (m[1] << 32), m[2] | (m[3] << 32)};
}

static __device__ __forceinline__ bool qd_any(const QdMask& m) {
    return (m.lo | m.hi) != 0;
}

// Lowest member (the mask is not empty).
static __device__ __forceinline__ int qd_first(const QdMask& m) {
    return m.lo ? __builtin_ctzll(m.lo) : 64 + __builtin_ctzll(m.hi);
}

static __device__ __forceinline__ void qd_pop(QdMask& m) {
    if (m.lo) m.lo &= m.lo - 1;
    else m.hi &= m.hi - 1;
}

// The chunk `pair` leads: the members of `m` from `pair` on, up to QD_CHUNK of them, when the
// number of members below `pair` is a multiple of QD_CHUNK; else none (another member leads
// the chunk holding `pair`). Every member is in exactly one chunk, and the chunks of one
// expert run as separate waves.
static __device__ __forceinline__ int qd_chunk(QdMask m, int pair, int pc[QD_CHUNK]) {
    const unsigned long long lo_below = pair >= 64 ? ~0ull : ((1ull << pair) - 1);
    const unsigned long long hi_below = pair >= 64 ? ((1ull << (pair - 64)) - 1) : 0ull;
    const int rank = __builtin_popcountll(m.lo & lo_below) + __builtin_popcountll(m.hi & hi_below);
    if (rank % QD_CHUNK != 0) return 0;
    m.lo &= ~lo_below;
    m.hi &= ~hi_below;
    int c = 0;
    while (c < QD_CHUNK && qd_any(m)) {
        pc[c++] = qd_first(m);
        qd_pop(m);
    }
    return c;
}

static __device__ __forceinline__ const char* qd_uniform_ptr(const char* p) {
    const unsigned long long v = (unsigned long long)p;
    const unsigned lo = __builtin_amdgcn_readfirstlane((unsigned)v);
    const unsigned hi = __builtin_amdgcn_readfirstlane((unsigned)(v >> 32));
    return (const char*)(((unsigned long long)hi << 32) | lo);
}

// ---------------------------------------------------------------------------
// Gate/up (singleton `gemv_mq4g256v2_moe_gate_up_k8_indexed_k2048_nolds_bf16rt_gfx1201`)
// ---------------------------------------------------------------------------

// Member columns of one expert for QD_GU_ROWS row pairs (gate row i, up row i + 512),
// weights decoded once per group and applied to every column. Per column the singleton's
// arithmetic (`mq4v2_gate_up_chain8`): thread `l` owns weights l*8..l*8+7 of every
// 256-group, header dword `l < 16 ? 0 : 4`; w_i = fma(scale, (float)nibble_i, zero); the GATE
// chain multiplies term 0 then fma's terms 1..7 in order, the UP chain multiplies term 1,
// fma's term 0 onto it, then terms 2..7; accumulator j (= group % 4) sums groups j and j + 4
// onto +0.0f; lane partial = (a0 + a1) + (a2 + a3); cross-lane sum = shuffle-down 16, 8, 4,
// 2, 1; the stored value is rounded through BF16.
template <int C>
static __device__ __forceinline__ void qd_gate_up_cols(
    const char* __restrict__ A,             // expert gate/up weight [1024][8 x 136 B]
    const float* __restrict__ x,            // [rows][2048]
    const int* pairs,                       // C pair indices (uniform)
    float* __restrict__ y_gate,             // [pair][512]
    float* __restrict__ y_up,               // [pair][512]
    int row0
) {
    const int tid = threadIdx.x;
    const int boff = tid * 4;
    const int hoff = (tid < 16) ? 0 : 4;

    const float* xc[C];
    #pragma unroll
    for (int c = 0; c < C; c++) xc[c] = x + (size_t)(pairs[c] >> 3) * 2048 + tid * 8;

    const char* gate_ptr[QD_GU_ROWS];
    const char* up_ptr[QD_GU_ROWS];
    #pragma unroll
    for (int rr = 0; rr < QD_GU_ROWS; rr++) {
        gate_ptr[rr] = A + (long long)(row0 + rr) * 8 * 136;
        up_ptr[rr] = A + (long long)(row0 + rr + 512) * 8 * 136;
    }

    float ga[C][QD_GU_ROWS][4], ua[C][QD_GU_ROWS][4];
    #pragma unroll
    for (int c = 0; c < C; c++)
        #pragma unroll
        for (int rr = 0; rr < QD_GU_ROWS; rr++)
            #pragma unroll
            for (int j = 0; j < 4; j++) { ga[c][rr][j] = 0.0f; ua[c][rr][j] = 0.0f; }

    #pragma unroll 1
    for (int q = 0; q < 2; q++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const int g = q * 4 + j;
            float gw[QD_GU_ROWS][8], uw[QD_GU_ROWS][8];
            #pragma unroll
            for (int rr = 0; rr < QD_GU_ROWS; rr++) {
                const char* gp = gate_ptr[rr] + g * 136;
                const char* upp = up_ptr[rr] + g * 136;
                const unsigned int gh = *(const unsigned int*)(gp + hoff);
                const unsigned int gk = *(const unsigned int*)(gp + 8 + boff);
                const unsigned int uh = *(const unsigned int*)(upp + hoff);
                const unsigned int uk = *(const unsigned int*)(upp + 8 + boff);
                const float gsc = __half2float(__ushort_as_half((unsigned short)(gh & 0xFFFFu)));
                const float gzp = __half2float(__ushort_as_half((unsigned short)(gh >> 16)));
                const float usc = __half2float(__ushort_as_half((unsigned short)(uh & 0xFFFFu)));
                const float uzp = __half2float(__ushort_as_half((unsigned short)(uh >> 16)));
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    gw[rr][i] = __fmaf_rn(gsc, (float)((gk >> (4 * i)) & 0xFu), gzp);
                    uw[rr][i] = __fmaf_rn(usc, (float)((uk >> (4 * i)) & 0xFu), uzp);
                }
            }
            #pragma unroll
            for (int c = 0; c < C; c++) {
                const float4 v0 = *reinterpret_cast<const float4*>(xc[c] + g * 256);
                const float4 v1 = *reinterpret_cast<const float4*>(xc[c] + g * 256 + 4);
                const float xv[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
                #pragma unroll
                for (int rr = 0; rr < QD_GU_ROWS; rr++) {
                    float e = __fmul_rn(gw[rr][0], xv[0]);
                    e = __fmaf_rn(gw[rr][1], xv[1], e);
                    #pragma unroll
                    for (int i = 2; i < 8; i++) e = __fmaf_rn(gw[rr][i], xv[i], e);
                    ga[c][rr][j] += e;
                    float f = __fmul_rn(uw[rr][1], xv[1]);
                    f = __fmaf_rn(uw[rr][0], xv[0], f);
                    #pragma unroll
                    for (int i = 2; i < 8; i++) f = __fmaf_rn(uw[rr][i], xv[i], f);
                    ua[c][rr][j] += f;
                }
            }
        }
    }

    #pragma unroll
    for (int c = 0; c < C; c++) {
        #pragma unroll
        for (int rr = 0; rr < QD_GU_ROWS; rr++) {
            float gacc = (ga[c][rr][0] + ga[c][rr][1]) + (ga[c][rr][2] + ga[c][rr][3]);
            float uacc = (ua[c][rr][0] + ua[c][rr][1]) + (ua[c][rr][2] + ua[c][rr][3]);
            for (int offset = 16; offset > 0; offset >>= 1)
                gacc += __shfl_down(gacc, offset);
            for (int offset = 16; offset > 0; offset >>= 1)
                uacc += __shfl_down(uacc, offset);
            if (tid == 0) {
                y_gate[(size_t)pairs[c] * 512 + row0 + rr] = qd_bf16_rt(gacc);
                y_up[(size_t)pairs[c] * 512 + row0 + rr] = qd_bf16_rt(uacc);
            }
        }
    }
}

// Grid (512 / QD_GU_ROWS row tiles, 8 slots, rows) x 32 threads.
extern "C" __launch_bounds__(32, QD_MINB)
__global__ void gemv_mq4g256v2_moe_gate_up_k8_dedup_bf16rt_rows(
    const unsigned long long* __restrict__ expert_ptrs, // [n_exp], shared
    const int* __restrict__ topk_indices,               // [rows, 8]
    const float* __restrict__ x,                        // [rows, 2048]
    float* __restrict__ y_gate,                         // [rows, 8, 512]
    float* __restrict__ y_up,                           // [rows, 8, 512]
    int rows, int n_experts
) {
    const int row0 = blockIdx.x * QD_GU_ROWS;
    const int pair = blockIdx.z * 8 + blockIdx.y;
    const int npairs = rows * 8;
    const int e = __builtin_amdgcn_readfirstlane(topk_indices[pair]);
    const QdMask members = qd_member_mask(topk_indices, npairs, e);
    int pc[QD_CHUNK];
    const int c = qd_chunk(members, pair, pc);
    if (c == 0) return;                               // another wave leads this chunk

    if ((unsigned)e >= (unsigned)n_experts) {
        // The singleton stores 0 for an out-of-range expert (BF16 of 0 is 0).
        if (threadIdx.x == 0) {
            for (int i = 0; i < c; i++) {
                for (int rr = 0; rr < QD_GU_ROWS; rr++) {
                    y_gate[(size_t)pc[i] * 512 + row0 + rr] = 0.0f;
                    y_up[(size_t)pc[i] * 512 + row0 + rr] = 0.0f;
                }
            }
        }
        return;
    }
    const char* __restrict__ A = reinterpret_cast<const char*>(expert_ptrs[e]);

    switch (c) {
        case 1: qd_gate_up_cols<1>(A, x, pc, y_gate, y_up, row0); break;
        case 2: qd_gate_up_cols<2>(A, x, pc, y_gate, y_up, row0); break;
#if QD_CHUNK >= 3
        case 3: qd_gate_up_cols<3>(A, x, pc, y_gate, y_up, row0); break;
#endif
#if QD_CHUNK >= 4
        default: qd_gate_up_cols<4>(A, x, pc, y_gate, y_up, row0); break;
#else
        default: break;
#endif
    }
}

// ---------------------------------------------------------------------------
// Routed down: stage A (per-pair BF16 slot parts, one weight read per expert)
// ---------------------------------------------------------------------------

// silu(gate)*up -> FWHT128 (qt53) -> BF16, lane `lane` owns elements
// 4*lane..4*lane+3 of each of the four 128-wide groups; the singleton
// ninepath's own code.
static __device__ __forceinline__ void qd_down_activation(
    const float* __restrict__ gate_row,     // [512]
    const float* __restrict__ up_row,       // [512]
    const float* __restrict__ signs1,
    const float* __restrict__ signs2,
    float xs[4][4]
) {
    const int lane = threadIdx.x & 31;
    const int d0 = lane * 4;
    const float4 s1v = *reinterpret_cast<const float4*>(signs1 + d0);
    const float4 s2v = *reinterpret_cast<const float4*>(signs2 + d0);
    const float sg1[4] = {s1v.x, s1v.y, s1v.z, s1v.w};
    const float sg2[4] = {s2v.x, s2v.y, s2v.z, s2v.w};
    #pragma unroll
    for (int g = 0; g < 4; g++) {
        const int base = g * 128 + d0;
        const float4 gv = *reinterpret_cast<const float4*>(gate_row + base);
        const float4 uv = *reinterpret_cast<const float4*>(up_row + base);
        const float gg[4] = {gv.x, gv.y, gv.z, gv.w};
        const float uu[4] = {uv.x, uv.y, uv.z, uv.w};
        float a[4];
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            const float v = gg[i];
            a[i] = __fmul_rn(v / (1.0f + expf(-v)), uu[i]);
        }
        const float p1 = __fmul_rn(a[1], sg1[1]);
        float v0 = __fmaf_rn(a[0], sg1[0], p1);
        float v1 = __fmaf_rn(a[0], sg1[0], -p1);
        const float p3 = __fmul_rn(a[3], sg1[3]);
        float v2 = __fmaf_rn(a[2], sg1[2], p3);
        float v3 = __fmaf_rn(a[2], sg1[2], -p3);
        float t;
        t = v0; v0 = v0 + v2; v2 = t - v2;
        t = v1; v1 = v1 + v3; v3 = t - v3;
#define QD_HBFLY(v, pat, str) do { \
        float _p = __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (pat))); \
        if (lane & (str)) (v) = _p - (v); else (v) = (v) + _p; \
    } while (0)
#define QD_HBFLY4(pat, str) \
    QD_HBFLY(v0, pat, str); QD_HBFLY(v1, pat, str); QD_HBFLY(v2, pat, str); QD_HBFLY(v3, pat, str)
        QD_HBFLY4(0x041F, 1);
        QD_HBFLY4(0x081F, 2);
        QD_HBFLY4(0x101F, 4);
        QD_HBFLY4(0x201F, 8);
        QD_HBFLY4(0x401F, 16);
#undef QD_HBFLY4
#undef QD_HBFLY
        const float scale = 0.0883883476f;
        xs[g][0] = qd_bf16_rt(__fmul_rn(__fmul_rn(v0, scale), sg2[0]));
        xs[g][1] = qd_bf16_rt(__fmul_rn(__fmul_rn(v1, scale), sg2[1]));
        xs[g][2] = qd_bf16_rt(__fmul_rn(__fmul_rn(v2, scale), sg2[2]));
        xs[g][3] = qd_bf16_rt(__fmul_rn(__fmul_rn(v3, scale), sg2[3]));
    }
}

// 8 values per lane (one per row of an 8-row group) -> the shuffle-down sum
// tree (16, 8, 4, 2, 1) of every row at once. Value k of the group ends in
// every lane whose bits (4, 3, 2) spell k as b4 | b3 << 1 | b2 << 2 (all four
// lanes of a (b4 b3 b2) cell hold it); the per-row additions pair the same
// operands as the singleton's tree, only commuted.
static __device__ __forceinline__ float qd_row8_tree(const float u[8]) {
    const int lane = threadIdx.x & 31;
    const bool h16 = (lane & 16) != 0, h8 = (lane & 8) != 0, h4 = (lane & 4) != 0;
    float w[4];
    #pragma unroll
    for (int m = 0; m < 4; m++) {
        const float keep = h16 ? u[2 * m + 1] : u[2 * m];
        const float send = h16 ? u[2 * m] : u[2 * m + 1];
        w[m] = keep + __shfl_xor(send, 16);
    }
    float z[2];
    #pragma unroll
    for (int m = 0; m < 2; m++) {
        const float keep = h8 ? w[2 * m + 1] : w[2 * m];
        const float send = h8 ? w[2 * m] : w[2 * m + 1];
        z[m] = keep + __shfl_xor(send, 8);
    }
    float y;
    {
        const float keep = h4 ? z[1] : z[0];
        const float send = h4 ? z[0] : z[1];
        y = keep + __shfl_xor(send, 4);
    }
    y = y + __shfl_xor(y, 2);
    y = y + __shfl_xor(y, 1);
    return y;
}

template <int C>
static __device__ __forceinline__ void qd_down_cols(
    const char* __restrict__ A,             // expert down weight (uniform)
    const int* pairs,                       // C pair indices (uniform)
    const float* __restrict__ gate,         // [pair][512]
    const float* __restrict__ up,           // [pair][512]
    const float* __restrict__ signs1,
    const float* __restrict__ signs2,
    float* __restrict__ expanded,           // [pair][2048]
    int r0
) {
    const int lane = threadIdx.x & 31;
    float xs[C][4][4];
    #pragma unroll
    for (int c = 0; c < C; c++)
        qd_down_activation(gate + (size_t)pairs[c] * 512, up + (size_t)pairs[c] * 512,
                           signs1, signs2, xs[c]);

    #pragma unroll 1
    for (int rb = 0; rb < QD_DOWN_ROWS / 8; rb++) {
        float u[C][8];
        #pragma unroll
        for (int rr = 0; rr < 8; rr++) {
            const char* row_ptr = A + (long long)(r0 + rb * 8 + rr) * (4 * 68);
            float acc[C];
            #pragma unroll
            for (int c = 0; c < C; c++) acc[c] = 0.0f;
            #pragma unroll
            for (int g = 0; g < 4; g++) {
                const char* gp = row_ptr + g * 68;
                const unsigned int hdr = *reinterpret_cast<const unsigned int*>(gp);
                const float scale = __half2float(__ushort_as_half((unsigned short)(hdr & 0xFFFFu)));
                const float zero = __half2float(__ushort_as_half((unsigned short)(hdr >> 16)));
                const unsigned int pk = *reinterpret_cast<const unsigned short*>(gp + 4 + lane * 2);
                const float d0f = __fmaf_rn(scale, (float)(pk & 0xFu), zero);
                const float d1f = __fmaf_rn(scale, (float)((pk >> 4) & 0xFu), zero);
                const float d2f = __fmaf_rn(scale, (float)((pk >> 8) & 0xFu), zero);
                const float d3f = __fmaf_rn(scale, (float)((pk >> 12) & 0xFu), zero);
                #pragma unroll
                for (int c = 0; c < C; c++) {
                    float s = __fmul_rn(d1f, xs[c][g][1]);
                    s = __fmaf_rn(d0f, xs[c][g][0], s);
                    s = __fmaf_rn(d2f, xs[c][g][2], s);
                    s = __fmaf_rn(d3f, xs[c][g][3], s);
                    acc[c] += s;
                }
            }
            #pragma unroll
            for (int c = 0; c < C; c++) u[c][rr] = acc[c];
        }
        #pragma unroll
        for (int c = 0; c < C; c++) {
            const float y = qd_row8_tree(u[c]);
            if ((lane & 3) == 0) {
                const int k = ((lane >> 4) & 1) | (((lane >> 3) & 1) << 1) | (((lane >> 2) & 1) << 2);
                expanded[(size_t)pairs[c] * 2048 + r0 + rb * 8 + k] = qd_bf16_rt(y);
            }
        }
    }
}

// Grid (2048 / QD_DOWN_ROWS row tiles, 8 slots, rows) x 32 threads.
extern "C" __launch_bounds__(32, QD_DOWN_MINB)
__global__ void gemv_mq4g128v2_moe_down_dedup_bf16rt_rows(
    const unsigned long long* __restrict__ expert_ptrs, // [n_exp], shared
    const int* __restrict__ topk_indices,               // [rows, 8]
    const float* __restrict__ gate,                     // [rows, 8, 512]
    const float* __restrict__ up,                       // [rows, 8, 512]
    const float* __restrict__ signs1,                   // [128], shared
    const float* __restrict__ signs2,                   // [128], shared
    float* __restrict__ expanded,                       // [rows, 8, 2048]
    int rows, int n_experts
) {
    const int r0 = blockIdx.x * QD_DOWN_ROWS;
    const int pair = blockIdx.z * 8 + blockIdx.y;
    const int npairs = rows * 8;
    const int e = __builtin_amdgcn_readfirstlane(topk_indices[pair]);
    const QdMask members = qd_member_mask(topk_indices, npairs, e);
    int pc[QD_CHUNK];
    const int c = qd_chunk(members, pair, pc);
    if (c == 0) return;                               // another wave leads this chunk

    const int lane = threadIdx.x & 31;
    if ((unsigned)e >= (unsigned)n_experts) {
        // The singleton parks acc = 0 for every row of an invalid expert (BF16 of 0 is 0).
        for (int i = 0; i < c; i++)
            for (int j = lane; j < QD_DOWN_ROWS; j += 32)
                expanded[(size_t)pc[i] * 2048 + r0 + j] = 0.0f;
        return;
    }
    const char* __restrict__ A = qd_uniform_ptr(reinterpret_cast<const char*>(expert_ptrs[e]));

    switch (c) {
        case 1: qd_down_cols<1>(A, pc, gate, up, signs1, signs2, expanded, r0); break;
        case 2: qd_down_cols<2>(A, pc, gate, up, signs1, signs2, expanded, r0); break;
#if QD_CHUNK >= 3
        case 3: qd_down_cols<3>(A, pc, gate, up, signs1, signs2, expanded, r0); break;
#endif
#if QD_CHUNK >= 4
        default: qd_down_cols<4>(A, pc, gate, up, signs1, signs2, expanded, r0); break;
#else
        default: break;
#endif
    }
}

// ---------------------------------------------------------------------------
// Routed down: stage B (the singleton's ascending-slot weighted fold)
// ---------------------------------------------------------------------------

// Grid (2048 / 256, rows) x 256 threads: one output row per thread, single owner.
extern "C" __launch_bounds__(256, 4)
__global__ void gemv_mq4g128v2_moe_down_combine_bf16rt_rows(
    const float* __restrict__ topk_weights,             // [rows, 8]
    const float* __restrict__ expanded,                 // [rows, 8, 2048]
    float* __restrict__ out                             // [rows, 2048] residual stream
) {
    const size_t r = blockIdx.y;
    const int row = blockIdx.x * 256 + threadIdx.x;
    const float* __restrict__ w = topk_weights + r * 8;
    const float* __restrict__ part = expanded + r * 8 * 2048 + row;
    float a = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; k++)
        a = __fmaf_rn(w[k], part[(size_t)k * 2048], a);
    out[r * 2048 + row] += a;
}
