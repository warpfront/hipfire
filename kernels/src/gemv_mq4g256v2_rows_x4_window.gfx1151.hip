// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

// hipcc few-row MQ4-G256-v2 GEMV for the Inkling-2 verify window, gfx1151:
// `y[c] = W . x[c]` for one matrix `W [M, K]` and N = 1..=8 independent
// activation columns `x [N, K]` (already FWHT-rotated), in ONE launch. Each
// weight dword is loaded once per launch and applied to all N columns, so a
// window reads each weight once instead of once per row (HIPF-2273; the
// per-row C1 fallback of HIPF-2014 read them N times).
//
// Bitwise contract: every output element is the shipped C1 one-row GEMV on
// gfx1151, `gemv_mq4g256v2_multirow_r2` (kernels/src/gemv_mq4g256v2_multirow.hip,
// the R=2 default there), op for op. The arithmetic below is spelled with
// explicit fmaf in the order that the gfx1151 compile of that singleton
// emits (extracted by disassembly tracing of the runtime recipe compile;
// the main-quad chains and the tail chains both use it):
//   * one wave (32 lanes) per output ROW PAIR (row0 = 2*block, row1 = row0+1;
//     an OOB row1 is clamped to row0 for the reads and masked on the store);
//   * lane l owns elements l*8..l*8+7 of every 256-group; header dword =
//     dword0 for lanes < 16, dword1 for lanes >= 16;
//   * dequant w_i = scale * (float)nibble_i + zero (scale*nibble is exact in
//     f32, so the add rounds once; the singleton's compile emits the same
//     value as one v_fma_mix_f32);
//   * group partial e = w1*x1 (a rounded mul), then e = fma(w0,x0,e), then
//     one fma per remaining term in order 2..7;
//   * accumulator a_j (j = g % 4) += e(g) as a separate rounded add, groups
//     in ascending order per slot (full quads first, then the tail groups
//     into a0..a2);
//   * lane partial s = (a0 + a1) + (a2 + a3), then the 16, 8, 4, 2, 1
//     shuffle-down tree; lane 0 stores.
// The dequant is hoisted per (group, row) and shared by all N columns; the
// per-column chains keep the singleton's term order, so each column is
// bitwise the singleton row on that activation column. The hardware proof is
// `window_gfx1151_is_bit_identical_to_r2_launches` in rdna-compute and the
// Inkling-2 site probe (`window_site_probe`, sites=dense,head on gfx1151).
//
// Layout: `A [M, K]` (136 B per 256-group: 8 B header, 128 B packed nibbles),
// `x [N, K]` F32, `y [N, M]` F32 (column c at y + c*M). Grid = ceil(M/2)
// workgroups of 32 threads (the singleton's grid). K must be a positive
// multiple of 256. Runtime source = "#define HIPFIRE_GFX12_WEIGHT_CACHE_ELIGIBLE 1"
// + gfx12_weight_cache_policy.inc + this file, like GEMV_MQ4G256V2_MULTIROW_SRC
// (on gfx1151 the policy resolves to plain pointer loads, as in the singleton).

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#ifndef HIPFIRE_WEIGHT_LOAD_PTR_U32
#define HIPFIRE_GFX12_WEIGHT_BUFFER_LOADS 0
#define HIPFIRE_WEIGHT_RSRC(base) 0
#define HIPFIRE_WEIGHT_LOAD_PTR_U32(rsrc, ptr, byte_offset) \
    (*(const unsigned int*)(ptr))
#endif

template <int N>
__device__ __forceinline__ void win_gfx1151_body(
    const char* __restrict__ A,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M, int K
) {
    const int row0 = blockIdx.x << 1;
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

    // One group partial of one column, the singleton's gfx1151 term order:
    // mul term 1, fma term 0, then fma terms 2..7; the caller adds e to the
    // slot accumulator with a separate rounded add.
#define WIN_GFX1151_PARTIAL(w, xv, e)                                      \
    do {                                                                   \
        (e) = (w)[1] * (xv)[1];                                            \
        (e) = __builtin_fmaf((w)[0], (xv)[0], (e));                        \
        (e) = __builtin_fmaf((w)[2], (xv)[2], (e));                        \
        (e) = __builtin_fmaf((w)[3], (xv)[3], (e));                        \
        (e) = __builtin_fmaf((w)[4], (xv)[4], (e));                        \
        (e) = __builtin_fmaf((w)[5], (xv)[5], (e));                        \
        (e) = __builtin_fmaf((w)[6], (xv)[6], (e));                        \
        (e) = __builtin_fmaf((w)[7], (xv)[7], (e));                        \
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
#pragma unroll
        for (int c = 0; c < N; ++c) {
            const float* xc = x + (long long)c * K + g * 256 + tid * 8;
            const float4 xv0 = *reinterpret_cast<const float4*>(xc);
            const float4 xv1 = *reinterpret_cast<const float4*>(xc + 4);
            const float xv[8] = {xv0.x, xv0.y, xv0.z, xv0.w,
                                 xv1.x, xv1.y, xv1.z, xv1.w};
            float e0, e1;
            WIN_GFX1151_PARTIAL(w0, xv, e0);
            WIN_GFX1151_PARTIAL(w1, xv, e1);
            a[c][slot] += e0;
            b[c][slot] += e1;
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

#undef WIN_GFX1151_PARTIAL
#undef WIN_GFX1151_DEQUAT
#undef WIN_GFX1151_LOAD
}

#define WIN_GFX1151_ENTRY(NN)                                               \
    __launch_bounds__(32, 16)                                               \
    extern "C" __global__ void gemv_mq4g256v2_rows_x4_window_gfx1151_n##NN( \
        const char* __restrict__ A, const float* __restrict__ x,            \
        float* __restrict__ y, int M, int K) {                              \
        win_gfx1151_body<NN>(A, x, y, M, K);                                \
    }
WIN_GFX1151_ENTRY(1)
WIN_GFX1151_ENTRY(2)
WIN_GFX1151_ENTRY(3)
WIN_GFX1151_ENTRY(4)
WIN_GFX1151_ENTRY(5)
WIN_GFX1151_ENTRY(6)
WIN_GFX1151_ENTRY(7)
WIN_GFX1151_ENTRY(8)
