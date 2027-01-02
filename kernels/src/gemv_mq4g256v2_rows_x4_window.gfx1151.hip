// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

// hipcc few-row MQ4-G256-v2 GEMV for the Inkling-2 verify window, gfx1151:
// `y_p[c] = W_p . x[c]` for up to four matrices `p` that share the
// pre-rotated F32 activation columns `x [N, K]`, N = 1..=8 independent
// columns, in ONE launch (HIPF-2273 round 3).
//
// Bitwise contract: every output element is the shipped C1 one-row GEMV on
// gfx1151, `gemv_mq4g256v2_multirow_r2` (kernels/src/gemv_mq4g256v2_multirow.hip,
// the R=2 default there), op for op. The arithmetic below is spelled with
// explicit fmaf in the order that the gfx1151 compile of that singleton
// emits (extracted by disassembly tracing of the runtime recipe compile;
// the main-quad chains and the tail chains both use it):
//   * one wave (32 lanes) per output ROW PAIR of one part (row0 = 2*blk,
//     row1 = row0+1; an OOB row1 is clamped to row0 for the reads and
//     masked on the store); the grid sums the row pairs of all four parts;
//   * lane l owns elements l*8..l*8+7 of every 256-group; header dword =
//     dword0 for lanes < 16, dword1 for lanes >= 16;
//   * dequant w_i = scale * (float)nibble_i + zero (scale*nibble is exact in
//     f32, so the add rounds once; the singleton's compile emits the same
//     value as one v_fma_mix_f32);
//   * group partial e = w1*x1 (a rounded mul), then e = fma(w0,x0,e), then
//     one fma per remaining term in order 2..7 — the same order for both
//     rows of the pair on gfx1151;
//   * accumulator a_j (j = g % 4) += e(g) as a separate rounded add, groups
//     in ascending order per slot (full quads first, then the tail groups
//     into a0..a2);
//   * lane partial s = (a0 + a1) + (a2 + a3), then the 16, 8, 4, 2, 1
//     shuffle-down tree; lane 0 stores.
//
// Round 3 keeps that arithmetic unchanged and takes the tile efficiency of
// the PeaceMaker `rows_x4` tile (which is not bitwise the singleton on
// gfx1151, HIPF-2014) without taking its arithmetic: the round 1 rocprofv3
// attribution showed the window GEMV sites are bound by per-column work
// (x reads and FMA chains at row-pair wave granularity), not by weight
// loads, and the PeaceMaker tile runs the same sites 2.7x faster at the
// same row-pair wave granularity. The levers this kernel copies from that
// tile, each of which reorders loads or independent chains only, never
// arithmetic:
//   * ONE launch covers all four parts (grid.x = sum of ceil(m_p/2));
//     the round 1 kernel launched once per part;
//   * the x tiles of the columns double-buffer in a two-deep register
//     ring: tiles 0 and 1 load up front, and inside the column loop the
//     tile of column c+2 is issued after column c is consumed, so one
//     tile is always in flight while the other is used;
//   * the two rows' dot chains are spelled term-by-term interleaved, so
//     the compiler can dual-issue them (v_dual_fmac) as the PeaceMaker
//     object does; each row's own chain keeps the singleton's term order.
// The weight dequant is hoisted per (group, row) and shared by all N
// columns, as in round 1. The hardware proof is
// `window_gfx1151_is_bit_identical_to_r2_launches` and
// `window_gfx1151_multipart_is_bit_identical_to_r2_launches` in
// rdna-compute, and the Inkling-2 site probe (`window_site_probe`).
//
// Layout: part p reads `A_p [m_p, K]` (136 B per 256-group: 8 B header,
// 128 B packed nibbles) and writes `y_p [N, m_p]` (column c at
// y_p + c*m_p). Unused parts carry m = 0. `x [N, K]` F32. Grid =
// sum_p ceil(m_p/2) workgroups of 32 threads (one wave each). K must be
// a positive multiple of 256. Runtime source = "#define
// HIPFIRE_GFX12_WEIGHT_CACHE_ELIGIBLE 1" + gfx12_weight_cache_policy.inc
// + this file, like GEMV_MQ4G256V2_MULTIROW_SRC (on gfx1151 the policy
// resolves to plain pointer loads, as in the singleton).

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#ifndef HIPFIRE_WEIGHT_LOAD_PTR_U32
#define HIPFIRE_GFX12_WEIGHT_BUFFER_LOADS 0
#define HIPFIRE_WEIGHT_RSRC(base) 0
#define HIPFIRE_WEIGHT_LOAD_PTR_U32(rsrc, ptr, byte_offset) \
    (*(const unsigned int*)(ptr))
#endif

struct WinParts {
    const char* a[4];
    float* y[4];
    int m[4];
};

template <int N>
__device__ __forceinline__ void win_gfx1151_body(
    WinParts P,
    const float* __restrict__ x,
    int K
) {
    // Part routing: workgroup blk belongs to the first part whose
    // cumulative row-pair count covers it (same scheme as the gfx1201
    // twin; one wave covers one row pair here, so the part size is
    // ceil(m_p/2)).
    int blk = (int)blockIdx.x;
    int part = 0;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int nb = (P.m[i] + 1) >> 1;
        if (part == i && blk >= nb) {
            blk -= nb;
            part = i + 1;
        }
    }
    const char* A = part == 0 ? P.a[0] : part == 1 ? P.a[1] : part == 2 ? P.a[2] : P.a[3];
    float* y = part == 0 ? P.y[0] : part == 1 ? P.y[1] : part == 2 ? P.y[2] : P.y[3];
    const int M = part == 0 ? P.m[0] : part == 1 ? P.m[1] : part == 2 ? P.m[2] : P.m[3];

    const int row0 = blk << 1;
    if (row0 >= M) return;
    const int row1 = row0 + 1;
    const bool have_row1 = row1 < M;
    const int tid = threadIdx.x;

    const int groups_per_row = K / 256;
    const long long row_stride = (long long)groups_per_row * 136;
    // Clamp OOB row1 to row0 so weight reads stay in-bounds; store is masked.
    const char* row_ptr0 = A + (long long)row0 * row_stride;
    const char* row_ptr1 = A + (long long)(have_row1 ? row1 : row0) * row_stride;
    const int boff = tid * 4;
    const unsigned int row_weight_offset0 = (unsigned int)((long long)row0 * row_stride);
    const unsigned int row_weight_offset1 =
        (unsigned int)((long long)(have_row1 ? row1 : row0) * row_stride);
#if HIPFIRE_GFX12_WEIGHT_BUFFER_LOADS
    // Same SRD scheme as the singleton r2 body.
    const auto weight_rsrc = HIPFIRE_WEIGHT_RSRC(A);
#endif

    // Weight loads, the singleton's pointer+offset scheme (plain pointer
    // loads on gfx1151; raw-buffer loads when the policy opts in).
#define WIN_GFX1151_LOAD(gp, off) HIPFIRE_WEIGHT_LOAD_PTR_U32(weight_rsrc, gp, off)

    // One group of one row: load the header and the lane's packed dword and
    // dequantize the lane's 8 weights. w_i = scale * nibble_i + zero.
#define WIN_GFX1151_DEQUAT(gp, off, w)                                     \
    do {                                                                   \
        const unsigned int hA = WIN_GFX1151_LOAD(gp, off);                 \
        const unsigned int hB = WIN_GFX1151_LOAD((gp) + 4, (off) + 4);     \
        const unsigned int hs = (tid < 16) ? hA : hB;                      \
        const float sc = __half2float(__ushort_as_half((unsigned short)(hs & 0xFFFFu))); \
        const float zp = __half2float(__ushort_as_half((unsigned short)(hs >> 16))); \
        const unsigned int pk = WIN_GFX1151_LOAD((gp) + 8 + boff, (off) + 8 + boff); \
        _Pragma("unroll")                                                  \
        for (int i = 0; i < 8; ++i)                                        \
            (w)[i] = sc * (float)((pk >> (4 * i)) & 0xFu) + zp;            \
    } while (0)

    // One x tile of one column: the lane's 8 elements of group g, as two
    // float4 loads.
#define WIN_GFX1151_LOAD_X(dst, c, g)                                      \
    do {                                                                   \
        const float* xc = x + (long long)(c) * K + (long long)(g) * 256 + tid * 8; \
        const float4 v0 = *reinterpret_cast<const float4*>(xc);            \
        const float4 v1 = *reinterpret_cast<const float4*>(xc + 4);        \
        (dst)[0] = v0.x; (dst)[1] = v0.y; (dst)[2] = v0.z; (dst)[3] = v0.w; \
        (dst)[4] = v1.x; (dst)[5] = v1.y; (dst)[6] = v1.z; (dst)[7] = v1.w; \
    } while (0)

    // The group partials of both rows of the pair, the singleton's gfx1151
    // term order per row (mul term 1, fma term 0, then fma terms 2..7),
    // spelled term-by-term interleaved so the compiler can dual-issue the
    // two independent chains. Each row's own chain keeps its order, so
    // each output stays bitwise the singleton row.
#define WIN_GFX1151_PARTIAL2(w0, w1, xv, e0, e1)                           \
    do {                                                                   \
        (e0) = (w0)[1] * (xv)[1];                                          \
        (e1) = (w1)[1] * (xv)[1];                                          \
        (e0) = __builtin_fmaf((w0)[0], (xv)[0], (e0));                     \
        (e1) = __builtin_fmaf((w1)[0], (xv)[0], (e1));                     \
        (e0) = __builtin_fmaf((w0)[2], (xv)[2], (e0));                     \
        (e1) = __builtin_fmaf((w1)[2], (xv)[2], (e1));                     \
        (e0) = __builtin_fmaf((w0)[3], (xv)[3], (e0));                     \
        (e1) = __builtin_fmaf((w1)[3], (xv)[3], (e1));                     \
        (e0) = __builtin_fmaf((w0)[4], (xv)[4], (e0));                     \
        (e1) = __builtin_fmaf((w1)[4], (xv)[4], (e1));                     \
        (e0) = __builtin_fmaf((w0)[5], (xv)[5], (e0));                     \
        (e1) = __builtin_fmaf((w1)[5], (xv)[5], (e1));                     \
        (e0) = __builtin_fmaf((w0)[6], (xv)[6], (e0));                     \
        (e1) = __builtin_fmaf((w1)[6], (xv)[6], (e1));                     \
        (e0) = __builtin_fmaf((w0)[7], (xv)[7], (e0));                     \
        (e1) = __builtin_fmaf((w1)[7], (xv)[7], (e1));                     \
    } while (0)

    float a[N][4], b[N][4];
#pragma unroll
    for (int c = 0; c < N; ++c)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            a[c][j] = 0.0f;
            b[c][j] = 0.0f;
        }

    // Groups in ascending order; group g feeds slot g % 4 (full quads first,
    // then the tail groups into slots 0..2), as the singleton does.
    for (int g = 0; g < groups_per_row; ++g) {
        const int slot = g & 3;
        const long long goff = (long long)g * 136;
        float w0[8], w1[8];
        WIN_GFX1151_DEQUAT(row_ptr0 + goff, row_weight_offset0 + (unsigned int)goff, w0);
        WIN_GFX1151_DEQUAT(row_ptr1 + goff, row_weight_offset1 + (unsigned int)goff, w1);
        // Two-deep x ring over the columns: tiles 0 and 1 load up front;
        // inside the loop the tile of column c+2 is issued after column c
        // is consumed, so one tile is in flight while the other is used.
        float xr[2][8];
        WIN_GFX1151_LOAD_X(xr[0], 0, g);
        if (N > 1) WIN_GFX1151_LOAD_X(xr[1], 1, g);
#pragma unroll
        for (int c = 0; c < N; ++c) {
            const int cur = c & 1;
            float e0, e1;
            WIN_GFX1151_PARTIAL2(w0, w1, xr[cur], e0, e1);
            a[c][slot] += e0;
            b[c][slot] += e1;
            if (c + 2 < N) WIN_GFX1151_LOAD_X(xr[cur], c + 2, g);
        }
    }

#pragma unroll
    for (int c = 0; c < N; ++c) {
        float s0 = (a[c][0] + a[c][1]) + (a[c][2] + a[c][3]);
        float s1 = (b[c][0] + b[c][1]) + (b[c][2] + b[c][3]);
        for (int offset = 16; offset > 0; offset >>= 1) {
            s0 += __shfl_down(s0, offset);
            s1 += __shfl_down(s1, offset);
        }
        if (tid == 0) {
            y[(long long)c * M + row0] = s0;
            if (have_row1) y[(long long)c * M + row1] = s1;
        }
    }

#undef WIN_GFX1151_PARTIAL2
#undef WIN_GFX1151_LOAD_X
#undef WIN_GFX1151_DEQUAT
#undef WIN_GFX1151_LOAD
}

// __launch_bounds__(32, 10): the x ring and the interleaved row chains need
// about 120 VGPR at N = 8; the (32, 16) bound of round 1 capped the kernel
// at 96 VGPR on gfx1151 (48K registers per CU) and spilled at N >= 5, and
// (32, 12) still spilled the N = 8 accumulators to scratch. (32, 10) caps
// at 153 VGPR; the narrower entries keep their natural 41..111 VGPR, so
// their occupancy is unchanged. The PeaceMaker rows_x4 tile runs at 121
// VGPR (about 12 waves per CU).
#define WIN_GFX1151_ENTRY(NN)                                               \
    __launch_bounds__(32, 10)                                               \
    extern "C" __global__ void gemv_mq4g256v2_rows_x4_window_gfx1151_n##NN( \
        WinParts P, const float* __restrict__ x, int K) {                   \
        win_gfx1151_body<NN>(P, x, K);                                      \
    }
WIN_GFX1151_ENTRY(1)
WIN_GFX1151_ENTRY(2)
WIN_GFX1151_ENTRY(3)
WIN_GFX1151_ENTRY(4)
WIN_GFX1151_ENTRY(5)
WIN_GFX1151_ENTRY(6)
WIN_GFX1151_ENTRY(7)
WIN_GFX1151_ENTRY(8)
