// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.
//
// Grouped symmetric MQ6G256V2 (qt47) experts x int8 activations (W6A8), gfx1201
// (`v_wmma_i32_16x16x16_iu8`). The 200 B-container twin of
// `moe_grouped_qt44_a8_sym.gfx12.hip`: same grouped ABI, tile-run scheme, F32
// output and fold arithmetic, with X the signed `block_i8_128` sidecar of
// `quantize_int8_mmq_ds128` (136 B per K128: `[f32 d][i32 s][128 i8]`,
// epoch-major `[K/128, x_src_rows]`). Weights are symmetric (`zp == -4 * sc`,
// `w = sc * (u - 32)`): a 6-bit code `u` becomes the signed int8 `u - 32`
// (range -32..+31, exact) and is fed as SIGNED A. Per output and ascending
// K128 epoch h:
//   C_h = exact int32 sum_k128(A_signed * X_signed)            (8 K16 WMMA steps)
//   sum = fma(RN(float(sc_h) * d_h), float(C_h), sum), sum starts +0
// Activation noise is ~1/16 of the A4 route's (int8 step amax/127), so it is the quality tier.
//
// qt47 group contract (200 B, dual fp16 headers, 6-bit payload):
//   [0..4)   : s0 (fp16 lo) | z0 (fp16 hi) → governs weights 0..127
//   [4..8)   : s1 (fp16 lo) | z1 (fp16 hi) → governs weights 128..255
//   [8..200) : 192 bytes of 6-bit packs (4 values / 3 bytes = 256 weights)
// A K128 epoch is 128 values = 96 payload bytes; a lane half `hi` covers 64
// values = 48 bytes = 16 three-byte groups, two per WMMA step. The 6-bit pack is
// LSB-first 24-bit (4 values / 3 bytes, the MQ6V2 wire format):
//   q0 = b0 & 63;                       q1 = ((b0>>6)&3)|((b1&15)<<2);
//   q2 = ((b1>>4)&15)|((b2&3)<<4);       q3 = (b2>>2) & 63
//   (two three-byte groups per step, 8 codes per step)
//   (step s reads bytes 6*s..6*s+6 of the lane half's 48 bytes)
//
// K order inside an epoch is permuted identically on A and X: lane `hi` takes
// elements `64*hi + 8*s .. +8` at step `s`, i.e. three-byte groups `2*s`/`2*s+1` of its own
// 48 contiguous weight bytes and bytes `64*hi + 8*s` of the epoch's X; the
// int32 chain is order independent.
//
// Tiling and leader/tile-run scheme: see the IU4 twin (4 waves, `RF` 16-row
// fragments per wave, `NT`-aligned expert runs from `expert_offsets`).
//
// Status: UNMEASURED (this file is new for Item 3; the gfx11 oracle below is the
// first proof). The dequant math is pinned by the CPU `unpack6`
// unit test (`moe_grouped_qt47_a8.rs`); the `(nt, rf)` set mirrors the qt44
// A8 gfx12 entries (no `nt4r1`: same grid discipline as qt44/qt48, not a new
// width-derived widening) and the selector stays on the safe `(2, 1)` default
// until the node sweep re-benches per-width thresholds. Never reuse the qt44
// 4096-row constant here.

#include <hip/hip_runtime.h>
#include <stdint.h>

#if !defined(__gfx1201__) && defined(__HIP_DEVICE_COMPILE__)
#error "moe_grouped_qt47_a8_sym.gfx12.hip is gfx1201-only"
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
    unsigned w[12];
    float sc;
};
struct a8_xop {
    a8_u32x2 w[8];
    float d;
};

__device__ __forceinline__ void a8_load_a(a8_aop& o, const unsigned char* row, int h, int hi) {
    const unsigned char* g = row + (size_t)(h >> 1) * 200;
    o.sc = a8_f16_lo(*(const unsigned int*)(g + 4 * (h & 1)));
    const unsigned char* p = g + 8 + 96 * (h & 1) + 48 * hi;
#pragma unroll
    for (int s = 0; s < 6; ++s) {
        const a8_u32x2 v = *(const a8_u32x2*)(p + 8 * s);
        o.w[2 * s] = v.x;
        o.w[2 * s + 1] = v.y;
    }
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

// Eight 6-bit codes (two three-byte groups) -> eight signed int8 in the
// activation block's "nibble-pair order" (`block_i8_128_quant.hip`):
// bytes 0..3 = elements 0,2,4,6, bytes 4..7 = elements 1,3,5,7, so no
// byte shuffle is needed between the weight bytes and the X bytes.
// LSB-first pack, then recenter: a = u - 32 (symmetric mid-32 grid).
__device__ __forceinline__ a8_i32x2 a8_expand_6(const unsigned char* p) {
    const unsigned b0 = p[0], b1 = p[1], b2 = p[2], b3 = p[3], b4 = p[4], b5 = p[5];
    const int v0 = (int)(b0 & 0x3fu) - 32;
    const int v1 = (int)(((b0 >> 6) & 0x03u) | ((b1 & 0x0fu) << 2)) - 32;
    const int v2 = (int)(((b1 >> 4) & 0x0fu) | ((b2 & 0x03u) << 4)) - 32;
    const int v3 = (int)((b2 >> 2) & 0x3fu) - 32;
    const int v4 = (int)(b3 & 0x3fu) - 32;
    const int v5 = (int)(((b3 >> 6) & 0x03u) | ((b4 & 0x0fu) << 2)) - 32;
    const int v6 = (int)(((b4 >> 4) & 0x0fu) | ((b5 & 0x03u) << 4)) - 32;
    const int v7 = (int)((b5 >> 2) & 0x3fu) - 32;
    a8_i32x2 r;
    r.x = (v0 & 0xff) | ((v2 & 0xff) << 8) | ((v4 & 0xff) << 16) | ((v6 & 0xff) << 24);
    r.y = (v1 & 0xff) | ((v3 & 0xff) << 8) | ((v5 & 0xff) << 16) | ((v7 & 0xff) << 24);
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
        for (int s = 0; s < 8; ++s) {
            const unsigned char* wb = (const unsigned char*)a[rf].w;
            ax[rf][s] = a8_expand_6(wb + 6 * s);
        }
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
    const size_t row_bytes = (size_t)(K >> 8) * 200;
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
    extern "C" __global__ __launch_bounds__(128) void moe_grouped_qt47_a8_sym_gfx1201_nt##NT##r##RF(        \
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
