// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.
//
// Grouped symmetric MQ3G256V2 (qt49) experts x int8 activations (W3A8), gfx1201
// (`v_wmma_i32_16x16x16_iu8`). The qt49 twin of `moe_grouped_qt44_a8_sym.gfx12.hip`: the ONLY change is the
// global weight load. The kernel reads the qt49p table: the on-disk qt49 wire (`qt49-sym-v1`) after the load-time
// `repack_planes` of crates/rdna-compute/src/moe_grouped_qt49_a8.rs. A group is 104 B per K256, `[d0 z0 d1 z1]`
// f16 LE (8 B, the incumbent's header position) then two 48 B halves (half h at byte 8 + 48 h). Inside a half,
// with nibble dword n (0..15; elements 8 n .. 8 n + 7) the qt44 emulation dword (nibble j = c3[8 n + j] + 4):
// L[p], p = 0..7 (u32 LE, bytes 0..31) holds the low two bits of the codes of nibble dwords 2 p, 2 p + 1
// (bits 4 j + 2 a .. +1), H[r], r = 0..3 (bytes 32..47) the high bits of nibble dwords 4 r .. 4 r + 3 (bit
// 4 j + b). Lane `hi` (elements 64 hi .. 64 hi + 63 = nibble dwords 8 hi .. 8 hi + 7) reads L[4 hi .. 4 hi + 3]
// (two b64 at half + 16 hi) and H[2 hi .. 2 hi + 1] (one b64 at half + 32 + 8 hi), and expands nibble dword n by
// `lo = (L[n >> 1] >> 2 (n & 1)) & 0x33333333; hi = ((H[n >> 2] >> (n & 3)) << 2) & 0x44444444;
// nib = lo + hi + 0x44444444` (no carry since <= 11), exactly the nibble dword the qt44 emulation stores
// (`c44 = c3 + 4`, same d). Every instruction after that is the incumbent's, so the output is BITWISE equal to
// the incumbent's on the emulation table. Weights are symmetric (`w = d * (c3 - 4)`); the row scale is `d_h`
// (the z halves are never read, as in the incumbent).
//
// Same grouped ABI, tile-run scheme, F32 output and fold arithmetic, with X the signed
// `block_i8_128` sidecar of `quantize_int8_mmq_ds128` (136 B per K128: `[f32 d][i32 s][128 i8]`,
// epoch-major `[K/128, x_src_rows]`). A nibble `u` becomes the int8 `u - 8` exactly (`((u + 0x78) ^ 0x80)`
// per byte, no cross-byte carry) and is fed as SIGNED A. Per output and ascending K128 epoch h:
//   C_h = exact int32 sum_k128(A_signed * X_signed)            (8 K16 WMMA steps)
//   sum = fma(RN(float(sc_h) * d_h), float(C_h), sum), sum starts +0
//
// K order inside an epoch is permuted identically on A and X: lane `hi` takes elements
// `64*hi + 8*s .. +8` at step `s`, i.e. its own nibble dword `s` (local index) and bytes `64*hi + 8*s` of the
// epoch's X; the int32 chain is order independent.
//
// Alignment: a qt49 block is 104 B = 8 mod 16, so every weight read is a b64 at an 8-aligned address (the
// expert tensor base is 8-aligned; the row stride `K/256*104` and the 8 + 48 h + 16 hi / 32 + 8 hi offsets are
// multiples of 8).
//
// Tiling and leader/tile-run scheme: see the IU4 twin (4 waves, `RF` 16-row fragments per wave,
// `NT`-aligned expert runs from `expert_offsets`).

#include <hip/hip_runtime.h>
#include <stdint.h>

#if !defined(__gfx1201__) && defined(__HIP_DEVICE_COMPILE__)
#error "moe_grouped_qt49_a8_sym.gfx12.hip is gfx1201-only"
#endif

struct a8_block_i8_128 {
    float d;
    int s;
    signed char qs[128];
};

typedef int a8_i32x2 __attribute__((ext_vector_type(2)));
typedef int a8_i32x8 __attribute__((ext_vector_type(8)));
typedef unsigned a8_u32x2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float a8_f16_lo(unsigned int w) {
    return (float)__builtin_bit_cast(_Float16, (unsigned short)(w & 0xFFFFu));
}

struct a8_aop {
    unsigned r[6];  // this lane's qt49p planes of half-epoch h, raw: L[4 hi .. 4 hi + 3], H[2 hi .. 2 hi + 1]
    float sc;
};
struct a8_xop {
    a8_u32x2 w[8];
    float d;
};

#define A8_QBLOCK_BYTES 104

// Nibble dword `j` (0..7: nibble dword 8 hi + j of the half, i.e. elements 64 hi + 8 j .. +7) of the lane's raw
// qt49p planes `r` (r[0..4] = L[4 hi .. 4 hi + 3], r[4..6] = H[2 hi .. 2 hi + 1]): the qt44 emulation dword
// (nibble = c3 + 4). `j` is a compile-time constant after unrolling; 4 hi and 2 hi are even / 8 hi is a multiple
// of 4, so the L word / shift and the H word / shift depend on `j` only:
//   lo = (L[j >> 1] >> 2 (j & 1)) & 0x33333333; hi = ((H[j >> 2] >> (j & 3)) << 2) & 0x44444444;
//   nib = lo + hi + 0x44444444 (no carry since <= 11).
__device__ __forceinline__ unsigned a8_nibdw(const unsigned (&r)[6], int j) {
    const unsigned lo = (r[j >> 1] >> (2 * (j & 1))) & 0x33333333u;
    const unsigned hi = ((r[4 + (j >> 2)] >> (j & 3)) << 2) & 0x44444444u;
    return lo + hi + 0x44444444u;
}

__device__ __forceinline__ void a8_load_a(a8_aop& o, const unsigned char* row, int h, int hi) {
    const unsigned char* g = row + (size_t)(h >> 1) * A8_QBLOCK_BYTES;
    o.sc = a8_f16_lo(*(const unsigned int*)(g + 4 * (h & 1)));
    const unsigned char* p = g + 8 + 48 * (h & 1);
    // L[4 hi .. 4 hi + 3]: two b64 at half + 16 hi; H[2 hi .. 2 hi + 1]: one b64 at half + 32 + 8 hi
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        const a8_u32x2 v = *(const a8_u32x2*)(p + 16 * hi + 8 * s);
        o.r[2 * s] = v.x;
        o.r[2 * s + 1] = v.y;
    }
    const a8_u32x2 v = *(const a8_u32x2*)(p + 32 + 8 * hi);
    o.r[4] = v.x;
    o.r[5] = v.y;
}

__device__ __forceinline__ void a8_load_x(a8_xop& o, const a8_block_i8_128* xrow, bool live, int h,
                                          size_t x_src_rows, int hi) {
    if (live) {
        const a8_block_i8_128* b = xrow + (size_t)h * x_src_rows;
        o.d = b->d;
        const signed char* p = b->qs + 64 * hi;
#pragma unroll
        for (int s = 0; s < 8; ++s) o.w[s] = *(const a8_u32x2*)(p + 8 * s);
    } else {
        o.d = 0.0f;
#pragma unroll
        for (int s = 0; s < 8; ++s) o.w[s] = (a8_u32x2){0u, 0u};
    }
}

// Eight nibbles (one dword) -> eight signed int8 in the activation block's "nibble-pair order"
// (`block_i8_128_quant.hip`): bytes 0..3 = elements 0,2,4,6, bytes 4..7 = elements 1,3,5,7, so no
// byte shuffle is needed between the weight dword and the X bytes.
__device__ __forceinline__ a8_i32x2 a8_expand(unsigned w) {
    const unsigned lo = ((w & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;         // e0 e2 e4 e6
    const unsigned hi = (((w >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;  // e1 e3 e5 e7
    a8_i32x2 r;
    r.x = (int)lo;
    r.y = (int)hi;
    return r;
}

template <int NT, int RF, bool FULL>
__device__ __forceinline__ void a8_epoch(float (&sum)[NT][RF][8], const a8_aop (&a)[RF], const a8_xop (&x)[NT],
                                         int ntv, int hi) {
    float scr[RF][8];
    a8_i32x2 ax[RF][8];
#pragma unroll
    for (int rf = 0; rf < RF; ++rf) {
#pragma unroll
        for (int j = 0; j < 8; ++j) scr[rf][j] = __shfl(a[rf].sc, 8 * hi + j, 32);
#pragma unroll
        for (int s = 0; s < 8; ++s) ax[rf][s] = a8_expand(a8_nibdw(a[rf].r, s));
    }
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        if (!FULL && i >= ntv) break;
#pragma unroll
        for (int rf = 0; rf < RF; ++rf) {
            a8_i32x8 c = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const a8_i32x2 xv = {(int)x[i].w[s].x, (int)x[i].w[s].y};
                c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, ax[rf][s], true, xv, c, false);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j)
                sum[i][rf][j] = __fmaf_rn(__fmul_rn(scr[rf][j], x[i].d), (float)c[j], sum[i][rf][j]);
        }
    }
}

template <int NT, int RF, bool FULL>
__device__ __forceinline__ void a8_body(const unsigned char* const (&wrow)[RF], const a8_block_i8_128* const (&xrow)[NT],
                                        const bool (&live)[NT], float* __restrict__ Y, int tile, int ntv, int rbase,
                                        int M, int K, int m_total, size_t x_src_rows, int lr, int hi) {
    float sum[NT][RF][8];
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int rf = 0; rf < RF; ++rf)
#pragma unroll
            for (int j = 0; j < 8; ++j) sum[i][rf][j] = 0.0f;

    const int epochs = K >> 7;  // even (K % 256 == 0)
    a8_aop a0[RF], a1[RF];
    a8_xop x0[NT], x1[NT];
#define A8_LOAD(h, A, X)                                                                      \
    do {                                                                                      \
        _Pragma("unroll") for (int rf = 0; rf < RF; ++rf) a8_load_a(A[rf], wrow[rf], (h), hi); \
        _Pragma("unroll") for (int i = 0; i < NT; ++i) {                                      \
            if (FULL || i < ntv) a8_load_x(X[i], xrow[i], live[i], (h), x_src_rows, hi);       \
        }                                                                                     \
    } while (0)
    A8_LOAD(0, a0, x0);
    for (int h = 0; h < epochs; h += 2) {
        A8_LOAD(h + 1, a1, x1);
        a8_epoch<NT, RF, FULL>(sum, a0, x0, ntv, hi);
        if (h + 2 < epochs) A8_LOAD(h + 2, a0, x0);
        a8_epoch<NT, RF, FULL>(sum, a1, x1, ntv, hi);
    }
#undef A8_LOAD
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        if (!FULL && i >= ntv) break;
        const int pos = (tile + i) * 16 + lr;
        if (pos < m_total) {
#pragma unroll
            for (int rf = 0; rf < RF; ++rf) {
                float* y = Y + (size_t)pos * M + rbase + rf * 16 + 8 * hi;
                *(float4*)(y) = make_float4(sum[i][rf][0], sum[i][rf][1], sum[i][rf][2], sum[i][rf][3]);
                *(float4*)(y + 4) = make_float4(sum[i][rf][4], sum[i][rf][5], sum[i][rf][6], sum[i][rf][7]);
            }
        }
    }
}

template <int NT, int RF>
__device__ __forceinline__ void a8_moe(
    const unsigned long long* __restrict__ expert_weight_ptrs, const int* __restrict__ expert_tile_ids,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_slot_index,
    const a8_block_i8_128* __restrict__ Xq, float* __restrict__ Y, int M, int K, int x_row_div, int m_total,
    int x_src_rows, int n_experts) {
    const int tile = blockIdx.y;
    if (tile * 16 >= m_total) return;
    const int e = expert_tile_ids[tile];
    if (e < 0 || e >= n_experts) return;
    const int first = expert_offsets[e] >> 4;
    if (((tile - first) % NT) != 0) return;
    const int tiles_total = m_total >> 4;
    int ntv = 1;
    while (ntv < NT && tile + ntv < tiles_total && expert_tile_ids[tile + ntv] == e) ++ntv;

    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, lr = lane & 15, hi = lane >> 4;
    const int rbase = blockIdx.x * (64 * RF) + wave * (16 * RF);
    const size_t row_bytes = (size_t)(K >> 8) * A8_QBLOCK_BYTES;
    const unsigned char* W = (const unsigned char*)expert_weight_ptrs[e];
    const unsigned char* wrow[RF];
#pragma unroll
    for (int rf = 0; rf < RF; ++rf) wrow[rf] = W + (size_t)(rbase + rf * 16 + lr) * row_bytes;

    const a8_block_i8_128* xrow[NT];
    bool live[NT];
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        int slot = -1;
        if (i < ntv) slot = sorted_slot_index[(tile + i) * 16 + lr];
        live[i] = slot >= 0;
        xrow[i] = Xq + (live[i] ? slot / x_row_div : 0);
    }
    if (ntv == NT) {
        a8_body<NT, RF, true>(wrow, xrow, live, Y, tile, ntv, rbase, M, K, m_total, (size_t)x_src_rows, lr, hi);
    } else {
        a8_body<NT, RF, false>(wrow, xrow, live, Y, tile, ntv, rbase, M, K, m_total, (size_t)x_src_rows, lr, hi);
    }
}

#define A8_ENTRY(NT, RF)                                                                                    \
    extern "C" __global__ __launch_bounds__(128) void moe_grouped_qt49_a8_sym_gfx1201_nt##NT##r##RF(        \
        const unsigned long long* __restrict__ expert_weight_ptrs, const int* __restrict__ expert_tile_ids, \
        const int* __restrict__ expert_offsets, const int* __restrict__ sorted_slot_index,                  \
        const a8_block_i8_128* __restrict__ Xq, float* __restrict__ Y, int M, int K, int x_row_div,         \
        int m_total, int x_src_rows, int n_experts) {                                                       \
        a8_moe<NT, RF>(expert_weight_ptrs, expert_tile_ids, expert_offsets, sorted_slot_index, Xq, Y, M, K, \
                       x_row_div, m_total, x_src_rows, n_experts);                                          \
    }

A8_ENTRY(1, 1)
A8_ENTRY(2, 1)
A8_ENTRY(1, 2)
A8_ENTRY(2, 2)
