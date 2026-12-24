// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.
//
// 5.125 bpw symmetric planar W5 (`W5G256` qt=64 / `W5G128` qt=65)
// A8 grouped MoE WMMA kernels for gfx1201 (`v_wmma_i32_16x16x16_iu8_w32_gfx12`).
//
// Planar layout ([M, K], K % 128 == 0):
//   [lo4 plane:    M * (K / 2) bytes]    (64 B per 128-group, 2 nibbles/byte)
//   [hi1 plane:    M * (K / 8) bytes]    (16 B per 128-group, 8 high bits/byte)
//   [scales plane: M * (K / 128) LE f16] ( 2 B per 128-group)
//   Total: 82 B per 128 weights = 5.125 bpw.
//   Dequantized weight: `sc * ((lo4 | (hi1 << 4)) - 16)` in `[-16..+15] * sc`.
//
// Zero LDS codebook, 100% coalesced vector loads (`2x uint4` lo4 + `1x uint2` hi1
// per 64-weight K-half), branchless SWAR unpack to `int8` `block_i8_128` nibble-pair order.
//
// The host concatenates `block_i8_128_quant.hip` (`HIPFIRE_BLOCK_I8_128_QUANT_NO_STANDALONE=1`) in front.

#include <hip/hip_runtime.h>
#include <stdint.h>

#if !defined(__gfx1201__) && defined(__HIP_DEVICE_COMPILE__)
#error "qwen4_moe_ep_a8_w5.gfx12.hip is gfx1201-only"
#endif

struct ep8w5_block {
    float d;
    int s;
    signed char qs[128];
};

typedef int ep8w5_i32x2 __attribute__((ext_vector_type(2)));
typedef int ep8w5_i32x8 __attribute__((ext_vector_type(8)));
typedef unsigned ep8w5_u32x2 __attribute__((ext_vector_type(2), aligned(4)));
typedef unsigned ep8w5_u32x4 __attribute__((ext_vector_type(4), aligned(4)));

__device__ __forceinline__ float ep8w5_f16(unsigned short b) {
    return (float)__builtin_bit_cast(_Float16, b);
}
__device__ __forceinline__ unsigned short ep8w5_bf16_bits(float v) {
    const unsigned int u = __float_as_uint(v);
    if (!isfinite(v)) return (unsigned short)(u >> 16);
    return (unsigned short)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float ep8w5_bf16_rt(float v) {
    if (!isfinite(v)) return v;
    const unsigned int u = __float_as_uint(v);
    return __uint_as_float((u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u);
}

struct ep8w5_aop {
    unsigned lo[8];
    unsigned hi[2];
    float sc;
};
struct ep8w5_xop {
    ep8w5_u32x2 w[8];
    float d;
};
struct ep8w5_wrow {
    const unsigned char* lo;
    const unsigned char* hi;
    const unsigned char* s;
};

__device__ __forceinline__ ep8w5_wrow ep8w5_wrow_of(const unsigned char* W, int r, int M, int K) {
    const size_t row_lo_bytes = (size_t)(K >> 1);
    const size_t row_hi_bytes = (size_t)(K >> 3);
    const size_t lo_plane_bytes = (size_t)M * row_lo_bytes;
    const size_t hi_plane_bytes = (size_t)M * row_hi_bytes;
    ep8w5_wrow o;
    o.lo = W + (size_t)r * row_lo_bytes;
    o.hi = W + lo_plane_bytes + (size_t)r * row_hi_bytes;
    o.s = W + lo_plane_bytes + hi_plane_bytes + 2u * (size_t)r * (size_t)(K >> 7);
    return o;
}

__device__ __forceinline__ void ep8w5_load_a(ep8w5_aop& o, const ep8w5_wrow& r, int h, int hi) {
    o.sc = ep8w5_f16(*(const unsigned short*)(r.s + 2 * h));
    const unsigned char* plo = r.lo + (size_t)h * 64u + (size_t)hi * 32u;
    const unsigned char* phi = r.hi + (size_t)h * 16u + (size_t)hi * 8u;
    const ep8w5_u32x4 l0 = *(const ep8w5_u32x4*)(plo);
    const ep8w5_u32x4 l1 = *(const ep8w5_u32x4*)(plo + 16);
    const ep8w5_u32x2 hv = *(const ep8w5_u32x2*)(phi);
    o.lo[0] = l0.x; o.lo[1] = l0.y; o.lo[2] = l0.z; o.lo[3] = l0.w;
    o.lo[4] = l1.x; o.lo[5] = l1.y; o.lo[6] = l1.z; o.lo[7] = l1.w;
    o.hi[0] = hv.x; o.hi[1] = hv.y;
}

__device__ __forceinline__ void ep8w5_load_x(ep8w5_xop& o, const ep8w5_block* xrow, bool live, int h,
                                             size_t x_src_rows, int hi) {
    if (live) {
        const ep8w5_block* b = xrow + (size_t)h * x_src_rows;
        o.d = b->d;
        const signed char* p = b->qs + 64 * hi;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const ep8w5_u32x4 v = *(const ep8w5_u32x4*)(p + 16 * s);
            o.w[2 * s] = (ep8w5_u32x2){v.x, v.y};
            o.w[2 * s + 1] = (ep8w5_u32x2){v.z, v.w};
        }
    } else {
        o.d = 0.0f;
#pragma unroll
        for (int s = 0; s < 8; ++s) o.w[s] = (ep8w5_u32x2){0u, 0u};
    }
}

// Fast branchless SWAR unpack of 8 consecutive 5-bit codes (`lo32` nibbles + `hi8` high bits) into
// 8x-scaled signed int8 `8*(q-16)` in `[-128..+120]` in `block_i8_128` WMMA nibble-pair order:
//   r.x = i8x4(8*(q0-16), 8*(q2-16), 8*(q4-16), 8*(q6-16))
//   r.y = i8x4(8*(q1-16), 8*(q3-16), 8*(q5-16), 8*(q7-16))
// The per-epoch int32 WMMA sum is exact `8*C` (`|8*C| <= 2,080,768 << 2^31`); `c[j] >> 3`
// recovers the bit-exact `(q - 16)` sum with zero subtracts.
__device__ __forceinline__ ep8w5_i32x2 ep8w5_unpack8(unsigned lo32, unsigned hi8) {
    const unsigned lo_e = (lo32 << 3) & 0x78787878u;
    const unsigned lo_o = (lo32 >> 1) & 0x78787878u;
    const unsigned h_e = ((hi8 & 0x55u) * 0x02082080u) & 0x80808080u;
    const unsigned h_o = (((hi8 >> 1) & 0x55u) * 0x02082080u) & 0x80808080u;
    ep8w5_i32x2 r;
    r.x = (int)((lo_e | h_e) ^ 0x80808080u);
    r.y = (int)((lo_o | h_o) ^ 0x80808080u);
    return r;
}

__device__ __forceinline__ void ep8w5_decode_half(ep8w5_i32x2 (&ax)[8], const ep8w5_aop& a) {
    ax[0] = ep8w5_unpack8(a.lo[0], a.hi[0] & 0xFFu);
    ax[1] = ep8w5_unpack8(a.lo[1], (a.hi[0] >> 8) & 0xFFu);
    ax[2] = ep8w5_unpack8(a.lo[2], (a.hi[0] >> 16) & 0xFFu);
    ax[3] = ep8w5_unpack8(a.lo[3], a.hi[0] >> 24);
    ax[4] = ep8w5_unpack8(a.lo[4], a.hi[1] & 0xFFu);
    ax[5] = ep8w5_unpack8(a.lo[5], (a.hi[1] >> 8) & 0xFFu);
    ax[6] = ep8w5_unpack8(a.lo[6], (a.hi[1] >> 16) & 0xFFu);
    ax[7] = ep8w5_unpack8(a.lo[7], a.hi[1] >> 24);
}

template <int NF, int NT, bool FULL>
__device__ __forceinline__ void ep8w5_epoch(float (&sum)[NF][NT][8], const ep8w5_aop (&a)[NF],
                                            const ep8w5_xop (&x)[NT], int ntv, int hi) {
#pragma unroll
    for (int f = 0; f < NF; ++f) {
        float scr[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) scr[j] = __shfl(a[f].sc, 8 * hi + j, 32);
        ep8w5_i32x2 ax[8];
        ep8w5_decode_half(ax, a[f]);
#pragma unroll
        for (int i = 0; i < NT; ++i) {
            if (!FULL && i >= ntv) break;
            ep8w5_i32x8 c = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const ep8w5_i32x2 xv = {(int)x[i].w[s].x, (int)x[i].w[s].y};
                c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, ax[s], true, xv, c, false);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j)
                sum[f][i][j] = __fmaf_rn(__fmul_rn(scr[j], x[i].d), (float)(c[j] >> 3), sum[f][i][j]);
        }
    }
}

// ── Fused Gate/Up + SwiGLU + FWHT128 + A8 down-producer ─────────────────────────────────────────────────────

#define EP8W5R_LD 136

template <int NT, bool FULL>
__device__ __forceinline__ void ep8w5r_body(const ep8w5_wrow (&wrow)[2],
                                            const ep8w5_block* const (&xrow)[NT], const bool (&live)[NT],
                                            unsigned short* __restrict__ stage, int ntv, int wave, int K,
                                            size_t x_src_rows, int lr, int hi) {
    constexpr int NF = 2;
    float sum[NF][NT][8];
#pragma unroll
    for (int f = 0; f < NF; ++f)
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) sum[f][i][j] = 0.0f;

    const int epochs = K >> 7;
    ep8w5_aop a0[NF], a1[NF];
    ep8w5_xop x0[NT], x1[NT];
#define EP8W5R_LOAD(h, A, X)                                                                       \
    do {                                                                                           \
        _Pragma("unroll") for (int i = 0; i < NT; ++i) {                                           \
            if (FULL || i < ntv) ep8w5_load_x(X[i], xrow[i], live[i], (h), x_src_rows, hi);        \
        }                                                                                          \
        _Pragma("unroll") for (int f = 0; f < NF; ++f) ep8w5_load_a(A[f], wrow[f], (h), hi);       \
    } while (0)
    EP8W5R_LOAD(0, a0, x0);
    for (int h = 0; h < epochs; h += 2) {
        const bool two = (h + 1) < epochs;
        if (two) EP8W5R_LOAD(h + 1, a1, x1);
        ep8w5_epoch<NF, NT, FULL>(sum, a0, x0, ntv, hi);
        if (two) {
            if (h + 2 < epochs) EP8W5R_LOAD(h + 2, a0, x0);
            ep8w5_epoch<NF, NT, FULL>(sum, a1, x1, ntv, hi);
        }
    }
#undef EP8W5R_LOAD

#pragma unroll
    for (int i = 0; i < NT; ++i) {
        if (!FULL && i >= ntv) break;
        if (!live[i]) continue;
        unsigned short o[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v = ep8w5_bf16_rt(sum[0][i][j]);
            const float w = ep8w5_bf16_rt(sum[1][i][j]);
            const float r = ep8w5_bf16_rt((v / (1.0f + expf(-v))) * w);
            o[j] = ep8w5_bf16_bits(r);
        }
        uint4 pk;
        pk.x = (unsigned)o[0] | ((unsigned)o[1] << 16);
        pk.y = (unsigned)o[2] | ((unsigned)o[3] << 16);
        pk.z = (unsigned)o[4] | ((unsigned)o[5] << 16);
        pk.w = (unsigned)o[6] | ((unsigned)o[7] << 16);
        *(uint4*)(stage + (i * 16 + lr) * EP8W5R_LD + wave * 16 + 8 * hi) = pk;
    }
}

template <int NT>
__device__ __forceinline__ void ep8w5r_moe(const unsigned long long* __restrict__ expert_weight_ptrs,
                                           const int* __restrict__ expert_tile_ids,
                                           const int* __restrict__ sorted_slot_index,
                                           const ep8w5_block* __restrict__ Xq, ep8w5_block* __restrict__ Xdown,
                                           const float* __restrict__ signs1, const float* __restrict__ signs2,
                                           int M, int K, int x_row_div, int m_total, int x_src_rows,
                                           int n_experts, int L) {
    __shared__ __attribute__((aligned(16))) unsigned short stage[NT * 16 * EP8W5R_LD];

    const int tile = blockIdx.y;
    if (tile * 16 >= m_total) return;
    const int e = expert_tile_ids[tile];
    if (e < 0 || e >= n_experts) return;
    if ((tile % NT) != 0 && expert_tile_ids[tile - 1] == e) return;
    const int tiles_total = m_total >> 4;
    int ntv = 1;
    while (ntv < NT && ((tile + ntv) % NT) != 0 && tile + ntv < tiles_total &&
           expert_tile_ids[tile + ntv] == e)
        ++ntv;

    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, lr = lane & 15, hi = lane >> 4;
    const int group = blockIdx.x;
    const int rbase = group * 128 + wave * 16;
    const unsigned char* W = (const unsigned char*)expert_weight_ptrs[e];
    ep8w5_wrow wrow[2];
    wrow[0] = ep8w5_wrow_of(W, rbase + lr, M, K);
    wrow[1] = ep8w5_wrow_of(W, rbase + lr + (M >> 1), M, K);

    const ep8w5_block* xrow[NT];
    bool live[NT];
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        int slot = -1;
        if (i < ntv) slot = sorted_slot_index[(tile + i) * 16 + lr];
        live[i] = slot >= 0;
        xrow[i] = Xq + (live[i] ? slot / x_row_div : 0);
    }
    if (ntv == NT) {
        ep8w5r_body<NT, true>(wrow, xrow, live, stage, ntv, wave, K, (size_t)x_src_rows, lr, hi);
    } else {
        ep8w5r_body<NT, false>(wrow, xrow, live, stage, ntv, wave, K, (size_t)x_src_rows, lr, hi);
    }
    __syncthreads();

    const int d0 = lane * 4;
    const float s1_0 = signs1[d0], s1_1 = signs1[d0 + 1], s1_2 = signs1[d0 + 2], s1_3 = signs1[d0 + 3];
    const float s2_0 = signs2[d0], s2_1 = signs2[d0 + 1], s2_2 = signs2[d0 + 2], s2_3 = signs2[d0 + 3];
    const int tid = lane;
    for (int q = wave; q < NT * 16; q += 8) {
        const int i = q >> 4;
        if (i >= ntv) break;
        const int slot = sorted_slot_index[(tile + i) * 16 + (q & 15)];
        if (slot < 0) continue;
        const uint2 raw = *(const uint2*)(stage + q * EP8W5R_LD + d0);
        float v0 = __uint_as_float(raw.x << 16) * s1_0;
        float v1 = __uint_as_float(raw.x & 0xFFFF0000u) * s1_1;
        float v2 = __uint_as_float(raw.y << 16) * s1_2;
        float v3 = __uint_as_float(raw.y & 0xFFFF0000u) * s1_3;

        float t;
        t = v0; v0 = v0 + v1; v1 = t - v1;
        t = v2; v2 = v2 + v3; v3 = t - v3;
        t = v0; v0 = v0 + v2; v2 = t - v2;
        t = v1; v1 = v1 + v3; v3 = t - v3;

#define EP8W5R_HBFLY(v, pat, str)                                                          \
    do {                                                                                   \
        float _p = __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (pat)));  \
        if (tid & (str)) (v) = _p - (v); else (v) = (v) + _p;                              \
    } while (0)
#define EP8W5R_HBFLY4(pat, str)                                                            \
    EP8W5R_HBFLY(v0, pat, str); EP8W5R_HBFLY(v1, pat, str);                                \
    EP8W5R_HBFLY(v2, pat, str); EP8W5R_HBFLY(v3, pat, str)
        EP8W5R_HBFLY4(0x041F, 1);
        EP8W5R_HBFLY4(0x081F, 2);
        EP8W5R_HBFLY4(0x101F, 4);
        EP8W5R_HBFLY4(0x201F, 8);
        EP8W5R_HBFLY4(0x401F, 16);
#undef EP8W5R_HBFLY4
#undef EP8W5R_HBFLY

        const float scale = 0.0883883476f;
        float xv[4];
        xv[0] = v0 * scale * s2_0;
        xv[1] = v1 * scale * s2_1;
        xv[2] = v2 * scale * s2_2;
        xv[3] = v3 * scale * s2_3;
        quantize_block_i8_128_wave(xv, (block_i8_128*)(Xdown + (size_t)group * (size_t)L + slot), tid);
    }
}

// ── Unfused Gate/Up (SwiGLU -> BF16) and Down (BF16) GEMMs ──────────────────────────────────────────────────

template <bool DOWN, int NT, bool FULL>
__device__ __forceinline__ void ep8w5_body(const ep8w5_wrow (&wrow)[DOWN ? 1 : 2],
                                           const ep8w5_block* const (&xrow)[NT], const bool (&live)[NT],
                                           unsigned short* __restrict__ Y, int tile, int ntv, int rbase,
                                           int M, int K, size_t x_src_rows, int lr, int hi) {
    constexpr int NF = DOWN ? 1 : 2;
    float sum[NF][NT][8];
#pragma unroll
    for (int f = 0; f < NF; ++f)
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) sum[f][i][j] = 0.0f;

    const int epochs = K >> 7;
    ep8w5_aop a0[NF], a1[NF];
    ep8w5_xop x0[NT], x1[NT];
#define EP8W5_LOAD(h, A, X)                                                                        \
    do {                                                                                           \
        _Pragma("unroll") for (int f = 0; f < NF; ++f) ep8w5_load_a(A[f], wrow[f], (h), hi);       \
        _Pragma("unroll") for (int i = 0; i < NT; ++i) {                                           \
            if (FULL || i < ntv) ep8w5_load_x(X[i], xrow[i], live[i], (h), x_src_rows, hi);        \
        }                                                                                          \
    } while (0)
    EP8W5_LOAD(0, a0, x0);
    for (int h = 0; h < epochs; h += 2) {
        const bool two = (h + 1) < epochs;
        if (two) EP8W5_LOAD(h + 1, a1, x1);
        ep8w5_epoch<NF, NT, FULL>(sum, a0, x0, ntv, hi);
        if (two) {
            if (h + 2 < epochs) EP8W5_LOAD(h + 2, a0, x0);
            ep8w5_epoch<NF, NT, FULL>(sum, a1, x1, ntv, hi);
        }
    }
#undef EP8W5_LOAD

    const size_t ystride = (size_t)(DOWN ? M : (M >> 1));
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        if (!FULL && i >= ntv) break;
        const size_t gy = (size_t)((tile + i) * 16 + lr);
        unsigned short* yp = Y + gy * ystride + rbase + 8 * hi;
        unsigned short o[8];
        if (!live[i]) {
#pragma unroll
            for (int j = 0; j < 8; ++j) o[j] = 0u;
        } else if (DOWN) {
#pragma unroll
            for (int j = 0; j < 8; ++j) o[j] = ep8w5_bf16_bits(sum[0][i][j]);
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float v = ep8w5_bf16_rt(sum[0][i][j]);
                const float w = ep8w5_bf16_rt(sum[NF - 1][i][j]);
                const float r = ep8w5_bf16_rt((v / (1.0f + expf(-v))) * w);
                o[j] = ep8w5_bf16_bits(r);
            }
        }
        uint4 pk;
        pk.x = (unsigned)o[0] | ((unsigned)o[1] << 16);
        pk.y = (unsigned)o[2] | ((unsigned)o[3] << 16);
        pk.z = (unsigned)o[4] | ((unsigned)o[5] << 16);
        pk.w = (unsigned)o[6] | ((unsigned)o[7] << 16);
        *(uint4*)yp = pk;
    }
}

template <bool DOWN, int NT>
__device__ __forceinline__ void ep8w5_moe(const unsigned long long* __restrict__ expert_weight_ptrs,
                                          const int* __restrict__ expert_tile_ids,
                                          const int* __restrict__ sorted_slot_index,
                                          const ep8w5_block* __restrict__ Xq, unsigned short* __restrict__ Y,
                                          int M, int K, int x_row_div, int m_total, int x_src_rows,
                                          int n_experts) {
    const int tile = blockIdx.y;
    if (tile * 16 >= m_total) return;
    const int e = expert_tile_ids[tile];
    if (e < 0 || e >= n_experts) return;
    if ((tile % NT) != 0 && expert_tile_ids[tile - 1] == e) return;
    const int tiles_total = m_total >> 4;
    int ntv = 1;
    while (ntv < NT && ((tile + ntv) % NT) != 0 && tile + ntv < tiles_total &&
           expert_tile_ids[tile + ntv] == e)
        ++ntv;

    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, lr = lane & 15, hi = lane >> 4;
    const int rbase = blockIdx.x * 64 + wave * 16;
    const unsigned char* W = (const unsigned char*)expert_weight_ptrs[e];
    ep8w5_wrow wrow[DOWN ? 1 : 2];
    wrow[0] = ep8w5_wrow_of(W, rbase + lr, M, K);
    if constexpr (!DOWN) wrow[1] = ep8w5_wrow_of(W, rbase + lr + (M >> 1), M, K);

    const ep8w5_block* xrow[NT];
    bool live[NT];
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        int slot = -1;
        if (i < ntv) slot = sorted_slot_index[(tile + i) * 16 + lr];
        live[i] = slot >= 0;
        xrow[i] = Xq + (live[i] ? (DOWN ? slot : (slot / x_row_div)) : 0);
    }
    if (ntv == NT) {
        ep8w5_body<DOWN, NT, true>(wrow, xrow, live, Y, tile, ntv, rbase, M, K, (size_t)x_src_rows, lr, hi);
    } else {
        ep8w5_body<DOWN, NT, false>(wrow, xrow, live, Y, tile, ntv, rbase, M, K, (size_t)x_src_rows, lr, hi);
    }
}

#define EP8W5_ROT_EXPORT(name, nt)                                                                          \
    __launch_bounds__(256, 2) extern "C" __global__ void name(                                              \
        const unsigned long long* __restrict__ expert_weight_ptrs,                                          \
        const int* __restrict__ expert_tile_ids, const int* __restrict__ sorted_slot_index,                 \
        const ep8w5_block* __restrict__ Xq, ep8w5_block* __restrict__ Xdown,                                \
        const float* __restrict__ signs1, const float* __restrict__ signs2, int M, int K, int x_row_div,    \
        int m_total, int x_src_rows, int n_experts, int L) {                                                \
        ep8w5r_moe<nt>(expert_weight_ptrs, expert_tile_ids, sorted_slot_index, Xq, Xdown, signs1, signs2,   \
                       M, K, x_row_div, m_total, x_src_rows, n_experts, L);                                 \
    }

#define EP8W5_GEMM_EXPORT(name, down, nt)                                                                   \
    __launch_bounds__(128, 2) extern "C" __global__ void name(                                              \
        const unsigned long long* __restrict__ expert_weight_ptrs,                                          \
        const int* __restrict__ expert_tile_ids, const int* __restrict__ sorted_slot_index,                 \
        const ep8w5_block* __restrict__ Xq, unsigned short* __restrict__ Y, int M, int K, int x_row_div,    \
        int m_total, int x_src_rows, int n_experts) {                                                       \
        ep8w5_moe<down, nt>(expert_weight_ptrs, expert_tile_ids, sorted_slot_index, Xq, Y, M, K,            \
                            x_row_div, m_total, x_src_rows, n_experts);                                     \
    }

EP8W5_ROT_EXPORT(qwen4_moe_ep_a8_w5_gate_up_rot_nt1, 1)
EP8W5_ROT_EXPORT(qwen4_moe_ep_a8_w5_gate_up_rot_nt2, 2)
EP8W5_GEMM_EXPORT(qwen4_moe_ep_a8_w5_gate_up_nt1, false, 1)
EP8W5_GEMM_EXPORT(qwen4_moe_ep_a8_w5_gate_up_nt2, false, 2)
EP8W5_GEMM_EXPORT(qwen4_moe_ep_a8_w5_down_nt1, true, 1)
EP8W5_GEMM_EXPORT(qwen4_moe_ep_a8_w5_down_nt2, true, 2)
