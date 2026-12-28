// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.
//
// 3.375 bpw non-linear Gaussian Lloyd-Max 3-bit G=16 (`NL3G256` qt=68 / `NL3G128` qt=69)
// A8 grouped MoE WMMA kernels for gfx1201 (`v_wmma_i32_16x16x16_iu8_w32_gfx12`).
//
// Planar layout ([M, K], K % 128 == 0, nb = K / 128):
//   Plane 1: [codes:     M * nb * 48 B]  (8 consecutive 3-bit codes per 24 bits)
//   Plane 2: [sub_u4:    M * nb *  4 B]  (8 x u4 sub-scales per 128 weights, G=16, (nib+1)/16)
//   Plane 3: [super_f16: M * nb *  2 B]  (1 x f16 super-scale per 128 weights)
//
// Each WMMA K-step `s in 0..7` multiplies contiguous weights `[16*s .. 16*s+15]`
// (`hi=0` holds even 8-weight chunk `2*s`, `hi=1` holds odd 8-weight chunk `2*s+1`),
// mapping 3-bit codes to exact int8 Gaussian Lloyd-Max centroids `±{14,44,78,125}` in
// 1 hardware instruction via `__builtin_amdgcn_perm(0x7D4E2C0Eu, 0xF2D4B283u, idx4)`.
//
// The host concatenates `block_i8_128_quant.hip` (`HIPFIRE_BLOCK_I8_128_QUANT_NO_STANDALONE=1`) in front.

#include <hip/hip_runtime.h>
#include <stdint.h>

#if !defined(__gfx1201__) && defined(__HIP_DEVICE_COMPILE__)
#error "qwen4_moe_ep_a8_nl3.gfx12.hip is gfx1201-only"
#endif

static constexpr float EP8NL3_INV_NORM = 1.0f / (16.0f * 125.0f);

struct ep8nl3_block {
    float d;
    int s;
    signed char qs[128];
};

typedef int ep8nl3_i32x2 __attribute__((ext_vector_type(2)));
typedef int ep8nl3_i32x8 __attribute__((ext_vector_type(8)));
typedef unsigned ep8nl3_u32x2 __attribute__((ext_vector_type(2), aligned(4)));
typedef unsigned ep8nl3_u32x4 __attribute__((ext_vector_type(4), aligned(4)));

__device__ __forceinline__ float ep8nl3_f16(unsigned short b) {
    return (float)__builtin_bit_cast(_Float16, b);
}
__device__ __forceinline__ unsigned short ep8nl3_bf16_bits(float v) {
    const unsigned int u = __float_as_uint(v);
    if (!isfinite(v)) return (unsigned short)(u >> 16);
    return (unsigned short)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float ep8nl3_bf16_rt(float v) {
    if (!isfinite(v)) return v;
    const unsigned int u = __float_as_uint(v);
    return __uint_as_float((u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u);
}

struct ep8nl3_aop {
    unsigned b[8];
    unsigned sub_u4;
    float super_sc;
};
struct ep8nl3_xop {
    ep8nl3_u32x2 w[8];
    float d;
};
struct ep8nl3_wrow {
    const unsigned char* c;
    const unsigned char* sub;
    const unsigned char* sup;
};

__device__ __forceinline__ ep8nl3_wrow ep8nl3_wrow_of(const unsigned char* W, int r, int M, int K) {
    const size_t nb = (size_t)(K >> 7);
    const size_t row_code_bytes = nb * 48u;
    const size_t row_sub_bytes  = nb * 4u;
    const size_t codes_plane = (size_t)M * row_code_bytes;
    const size_t sub_plane   = (size_t)M * row_sub_bytes;
    ep8nl3_wrow o;
    o.c   = W + (size_t)r * row_code_bytes;
    o.sub = W + codes_plane + (size_t)r * row_sub_bytes;
    o.sup = W + codes_plane + sub_plane + (size_t)r * nb * 2u;
    return o;
}

// Both `hi=0` and `hi=1` lanes for row `lr` read the same 48-byte cache line (coalesced in L1),
// extracting ONLY this lane's 8 x 24-bit chunks (`b[0..7]`) to halve VGPR footprint (0 spills!).
__device__ __forceinline__ void ep8nl3_load_a(ep8nl3_aop& o, const ep8nl3_wrow& r, int h, int hi) {
    o.super_sc = ep8nl3_f16(*(const unsigned short*)(r.sup + 2 * h)) * EP8NL3_INV_NORM;
    o.sub_u4   = *(const unsigned int*)(r.sub + 4 * h);
    const unsigned char* p = r.c + (size_t)h * 48u;
    const ep8nl3_u32x4 v0 = *(const ep8nl3_u32x4*)(p);
    const ep8nl3_u32x4 v1 = *(const ep8nl3_u32x4*)(p + 16);
    const ep8nl3_u32x4 v2 = *(const ep8nl3_u32x4*)(p + 32);
    if (hi == 0) {
        o.b[0] = v0.x;
        o.b[1] = (v0.y >> 16) | (v0.z << 16);
        o.b[2] = v0.w;
        o.b[3] = (v1.x >> 16) | (v1.y << 16);
        o.b[4] = v1.z;
        o.b[5] = (v1.w >> 16) | (v2.x << 16);
        o.b[6] = v2.y;
        o.b[7] = (v2.z >> 16) | (v2.w << 16);
    } else {
        o.b[0] = (v0.x >> 24) | (v0.y << 8);
        o.b[1] = v0.z >> 8;
        o.b[2] = (v0.w >> 24) | (v1.x << 8);
        o.b[3] = v1.y >> 8;
        o.b[4] = (v1.z >> 24) | (v1.w << 8);
        o.b[5] = v2.x >> 8;
        o.b[6] = (v2.y >> 24) | (v2.z << 8);
        o.b[7] = v2.w >> 8;
    }
}

// Load contiguous 16-weight K-tiles: `hi=0` loads even 8-byte groups `2*s`, `hi=1` loads odd `2*s+1`.
__device__ __forceinline__ void ep8nl3_load_x(ep8nl3_xop& o, const ep8nl3_block* xrow, bool live, int h,
                                              size_t x_src_rows, int hi) {
    if (live) {
        const ep8nl3_block* b = xrow + (size_t)h * x_src_rows;
        o.d = b->d;
        const signed char* p = b->qs + 8 * hi;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            o.w[s] = *(const ep8nl3_u32x2*)(p + 16 * s);
        }
    } else {
        o.d = 0.0f;
#pragma unroll
        for (int s = 0; s < 8; ++s) o.w[s] = (ep8nl3_u32x2){0u, 0u};
    }
}

// 1-instruction RDNA hardware LUT unpack of 8 consecutive 3-bit codes `c0..c7` into signed int8
// Gaussian Lloyd-Max centroids `{-125, -78, -44, -14, +14, +44, +78, +125}` in nibble-pair order.
__device__ __forceinline__ ep8nl3_i32x2 ep8nl3_unpack8(unsigned bits24) {
    const unsigned ev = (bits24 & 0x7u)
                      | ((bits24 & 0x0001C0u) << 2)
                      | ((bits24 & 0x007000u) << 4)
                      | ((bits24 & 0x1C0000u) << 6);
    const unsigned b3 = bits24 >> 3;
    const unsigned od = (b3 & 0x7u)
                      | ((b3 & 0x0001C0u) << 2)
                      | ((b3 & 0x007000u) << 4)
                      | ((b3 & 0x1C0000u) << 6);
    ep8nl3_i32x2 r;
    r.x = (int)__builtin_amdgcn_perm(0x7D4E2C0Eu, 0xF2D4B283u, ev);
    r.y = (int)__builtin_amdgcn_perm(0x7D4E2C0Eu, 0xF2D4B283u, od);
    return r;
}

template <int NF, int NT, bool FULL>
__device__ __forceinline__ void ep8nl3_epoch(float (&sum)[NF][NT][8], const ep8nl3_aop (&a)[NF],
                                             const ep8nl3_xop (&x)[NT], int ntv, int hi) {
#pragma unroll
    for (int f = 0; f < NF; ++f) {
        float sup[8];
        unsigned sub[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            sup[j] = __shfl(a[f].super_sc, 8 * hi + j, 32);
            sub[j] = (unsigned)__shfl((int)a[f].sub_u4, 8 * hi + j, 32);
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const ep8nl3_i32x2 ax_s = ep8nl3_unpack8(a[f].b[s]);
            float sc_s[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                sc_s[j] = __fmul_rn(sup[j], (float)(((sub[j] >> (4 * s)) & 15u) + 1u));
            }
#pragma unroll
            for (int i = 0; i < NT; ++i) {
                if (!FULL && i >= ntv) break;
                const ep8nl3_i32x2 xv = {(int)x[i].w[s].x, (int)x[i].w[s].y};
                const ep8nl3_i32x8 z = {0, 0, 0, 0, 0, 0, 0, 0};
                const ep8nl3_i32x8 c =
                    __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, ax_s, true, xv, z, false);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    sum[f][i][j] = __fmaf_rn(__fmul_rn(sc_s[j], x[i].d), (float)c[j], sum[f][i][j]);
                }
            }
        }
    }
}

// ── Fused Gate/Up + SwiGLU + FWHT128 + A8 down-producer ──────────────────────────────────────

#define EP8NL3R_LD 136

template <int NT, bool FULL>
__device__ __forceinline__ void ep8nl3r_body(const ep8nl3_wrow (&wrow)[2],
                                             const ep8nl3_block* const (&xrow)[NT], const bool (&live)[NT],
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
    for (int h = 0; h < epochs; ++h) {
        ep8nl3_xop xcur[NT];
#pragma unroll
        for (int i = 0; i < NT; ++i) {
            if (FULL || i < ntv) ep8nl3_load_x(xcur[i], xrow[i], live[i], h, x_src_rows, hi);
        }
        ep8nl3_aop acur[NF];
#pragma unroll
        for (int f = 0; f < NF; ++f) ep8nl3_load_a(acur[f], wrow[f], h, hi);
        ep8nl3_epoch<NF, NT, FULL>(sum, acur, xcur, ntv, hi);
    }

#pragma unroll
    for (int i = 0; i < NT; ++i) {
        if (!FULL && i >= ntv) break;
        if (!live[i]) continue;
        unsigned short o[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v = ep8nl3_bf16_rt(sum[0][i][j]);
            const float w = ep8nl3_bf16_rt(sum[1][i][j]);
            const float r = ep8nl3_bf16_rt((v / (1.0f + expf(-v))) * w);
            o[j] = ep8nl3_bf16_bits(r);
        }
        uint4 pk;
        pk.x = (unsigned)o[0] | ((unsigned)o[1] << 16);
        pk.y = (unsigned)o[2] | ((unsigned)o[3] << 16);
        pk.z = (unsigned)o[4] | ((unsigned)o[5] << 16);
        pk.w = (unsigned)o[6] | ((unsigned)o[7] << 16);
        *(uint4*)(stage + (i * 16 + lr) * EP8NL3R_LD + wave * 16 + 8 * hi) = pk;
    }
}

template <int NT, int TAG_FILTER = -1>
__device__ __forceinline__ void ep8nl3r_moe(const unsigned long long* __restrict__ expert_weight_ptrs,
                                            const int* __restrict__ expert_tile_ids,
                                            const int* __restrict__ sorted_slot_index,
                                            const ep8nl3_block* __restrict__ Xq, ep8nl3_block* __restrict__ Xdown,
                                            const float* __restrict__ signs1, const float* __restrict__ signs2,
                                            int M, int K, int x_row_div, int m_total, int x_src_rows,
                                            int n_experts, int L) {
    __shared__ __attribute__((aligned(16))) unsigned short stage[NT * 16 * EP8NL3R_LD];

    const int tile = blockIdx.y;
    if (tile * 16 >= m_total) return;
    const int e = expert_tile_ids[tile];
    if (e < 0 || e >= n_experts) return;
    const unsigned long long raw_ptr = expert_weight_ptrs[e];
    if constexpr (TAG_FILTER == 0) {
        if ((raw_ptr & 3ULL) != 0ULL) return;
    } else if constexpr (TAG_FILTER == 1) {
        if ((raw_ptr & 3ULL) != 1ULL) return;
    }
    if ((tile % NT) != 0 && expert_tile_ids[tile - 1] == e) return;
    const int tiles_total = m_total >> 4;
    int ntv = 1;
    while (ntv < NT && ((tile + ntv) % NT) != 0 && tile + ntv < tiles_total &&
           expert_tile_ids[tile + ntv] == e)
        ++ntv;

    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, lr = lane & 15, hi = lane >> 4;
    const int group = blockIdx.x;
    const int rbase = group * 128 + wave * 16;
    const unsigned char* W = (const unsigned char*)(raw_ptr & ~3ULL);
    ep8nl3_wrow wrow[2];
    wrow[0] = ep8nl3_wrow_of(W, rbase + lr, M, K);
    wrow[1] = ep8nl3_wrow_of(W, rbase + lr + (M >> 1), M, K);

    const ep8nl3_block* xrow[NT];
    bool live[NT];
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        int slot = -1;
        if (i < ntv) slot = sorted_slot_index[(tile + i) * 16 + lr];
        live[i] = slot >= 0;
        xrow[i] = Xq + (live[i] ? slot / x_row_div : 0);
    }
    if (ntv == NT) {
        ep8nl3r_body<NT, true>(wrow, xrow, live, stage, ntv, wave, K, (size_t)x_src_rows, lr, hi);
    } else {
        ep8nl3r_body<NT, false>(wrow, xrow, live, stage, ntv, wave, K, (size_t)x_src_rows, lr, hi);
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
        const uint2 raw = *(const uint2*)(stage + q * EP8NL3R_LD + d0);
        float v0 = __uint_as_float(raw.x << 16) * s1_0;
        float v1 = __uint_as_float(raw.x & 0xFFFF0000u) * s1_1;
        float v2 = __uint_as_float(raw.y << 16) * s1_2;
        float v3 = __uint_as_float(raw.y & 0xFFFF0000u) * s1_3;

        float t;
        t = v0; v0 = v0 + v1; v1 = t - v1;
        t = v2; v2 = v2 + v3; v3 = t - v3;
        t = v0; v0 = v0 + v2; v2 = t - v2;
        t = v1; v1 = v1 + v3; v3 = t - v3;

#define EP8NL3R_HBFLY(v, pat, str)                                                         \
    do {                                                                                   \
        float _p = __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (pat)));  \
        if (tid & (str)) (v) = _p - (v); else (v) = (v) + _p;                              \
    } while (0)
#define EP8NL3R_HBFLY4(pat, str)                                                           \
    EP8NL3R_HBFLY(v0, pat, str); EP8NL3R_HBFLY(v1, pat, str);                              \
    EP8NL3R_HBFLY(v2, pat, str); EP8NL3R_HBFLY(v3, pat, str)
        EP8NL3R_HBFLY4(0x041F, 1);
        EP8NL3R_HBFLY4(0x081F, 2);
        EP8NL3R_HBFLY4(0x101F, 4);
        EP8NL3R_HBFLY4(0x201F, 8);
        EP8NL3R_HBFLY4(0x401F, 16);
#undef EP8NL3R_HBFLY4
#undef EP8NL3R_HBFLY

        const float scale = 0.0883883476f;
        float xv[4];
        xv[0] = v0 * scale * s2_0;
        xv[1] = v1 * scale * s2_1;
        xv[2] = v2 * scale * s2_2;
        xv[3] = v3 * scale * s2_3;
        quantize_block_i8_128_wave(xv, (block_i8_128*)(Xdown + (size_t)group * (size_t)L + slot), tid);
    }
}

// ── Unfused Gate/Up (SwiGLU -> BF16) and Down (BF16) GEMMs ───────────────────────────────────

template <bool DOWN, int NT, bool FULL>
__device__ __forceinline__ void ep8nl3_body(const ep8nl3_wrow (&wrow)[DOWN ? 1 : 2],
                                            const ep8nl3_block* const (&xrow)[NT], const bool (&live)[NT],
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
    for (int h = 0; h < epochs; ++h) {
        ep8nl3_aop acur[NF];
#pragma unroll
        for (int f = 0; f < NF; ++f) ep8nl3_load_a(acur[f], wrow[f], h, hi);
        ep8nl3_xop xcur[NT];
#pragma unroll
        for (int i = 0; i < NT; ++i) {
            if (FULL || i < ntv) ep8nl3_load_x(xcur[i], xrow[i], live[i], h, x_src_rows, hi);
        }
        ep8nl3_epoch<NF, NT, FULL>(sum, acur, xcur, ntv, hi);
    }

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
            for (int j = 0; j < 8; ++j) o[j] = ep8nl3_bf16_bits(sum[0][i][j]);
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float v = ep8nl3_bf16_rt(sum[0][i][j]);
                const float w = ep8nl3_bf16_rt(sum[NF - 1][i][j]);
                const float r = ep8nl3_bf16_rt((v / (1.0f + expf(-v))) * w);
                o[j] = ep8nl3_bf16_bits(r);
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

template <bool DOWN, int NT, int TAG_FILTER = -1>
__device__ __forceinline__ void ep8nl3_moe(const unsigned long long* __restrict__ expert_weight_ptrs,
                                           const int* __restrict__ expert_tile_ids,
                                           const int* __restrict__ sorted_slot_index,
                                           const ep8nl3_block* __restrict__ Xq, unsigned short* __restrict__ Y,
                                           int M, int K, int x_row_div, int m_total, int x_src_rows,
                                           int n_experts) {
    const int tile = blockIdx.y;
    if (tile * 16 >= m_total) return;
    const int e = expert_tile_ids[tile];
    if (e < 0 || e >= n_experts) return;
    const unsigned long long raw_ptr = expert_weight_ptrs[e];
    if constexpr (TAG_FILTER == 0) {
        if ((raw_ptr & 3ULL) != 0ULL) return;
    } else if constexpr (TAG_FILTER == 1) {
        if ((raw_ptr & 3ULL) != 1ULL) return;
    }
    if ((tile % NT) != 0 && expert_tile_ids[tile - 1] == e) return;
    const int tiles_total = m_total >> 4;
    int ntv = 1;
    while (ntv < NT && ((tile + ntv) % NT) != 0 && tile + ntv < tiles_total &&
           expert_tile_ids[tile + ntv] == e)
        ++ntv;

    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, lr = lane & 15, hi = lane >> 4;
    const int rbase = blockIdx.x * 64 + wave * 16;
    const unsigned char* W = (const unsigned char*)(raw_ptr & ~3ULL);
    ep8nl3_wrow wrow[DOWN ? 1 : 2];
    wrow[0] = ep8nl3_wrow_of(W, rbase + lr, M, K);
    if constexpr (!DOWN) wrow[1] = ep8nl3_wrow_of(W, rbase + lr + (M >> 1), M, K);

    const ep8nl3_block* xrow[NT];
    bool live[NT];
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        int slot = -1;
        if (i < ntv) slot = sorted_slot_index[(tile + i) * 16 + lr];
        live[i] = slot >= 0;
        xrow[i] = Xq + (live[i] ? (DOWN ? slot : (slot / x_row_div)) : 0);
    }
    if (ntv == NT) {
        ep8nl3_body<DOWN, NT, true>(wrow, xrow, live, Y, tile, ntv, rbase, M, K, (size_t)x_src_rows, lr, hi);
    } else {
        ep8nl3_body<DOWN, NT, false>(wrow, xrow, live, Y, tile, ntv, rbase, M, K, (size_t)x_src_rows, lr, hi);
    }
}

#define EP8NL3_ROT_EXPORT(name, nt, tagf)                                                                   \
    __launch_bounds__(256, 1) extern "C" __global__ void name(                                              \
        const unsigned long long* __restrict__ expert_weight_ptrs,                                          \
        const int* __restrict__ expert_tile_ids, const int* __restrict__ sorted_slot_index,                 \
        const ep8nl3_block* __restrict__ Xq, ep8nl3_block* __restrict__ Xdown,                              \
        const float* __restrict__ signs1, const float* __restrict__ signs2, int M, int K, int x_row_div,    \
        int m_total, int x_src_rows, int n_experts, int L) {                                                \
        ep8nl3r_moe<nt, tagf>(expert_weight_ptrs, expert_tile_ids, sorted_slot_index, Xq, Xdown, signs1,    \
                              signs2, M, K, x_row_div, m_total, x_src_rows, n_experts, L);                  \
    }

#define EP8NL3_GEMM_EXPORT(name, down, nt, tagf)                                                            \
    __launch_bounds__(128, 2) extern "C" __global__ void name(                                              \
        const unsigned long long* __restrict__ expert_weight_ptrs,                                          \
        const int* __restrict__ expert_tile_ids, const int* __restrict__ sorted_slot_index,                 \
        const ep8nl3_block* __restrict__ Xq, unsigned short* __restrict__ Y, int M, int K, int x_row_div,   \
        int m_total, int x_src_rows, int n_experts) {                                                       \
        ep8nl3_moe<down, nt, tagf>(expert_weight_ptrs, expert_tile_ids, sorted_slot_index, Xq, Y, M, K,     \
                                   x_row_div, m_total, x_src_rows, n_experts);                              \
    }

EP8NL3_ROT_EXPORT(qwen4_moe_ep_a8_nl3_gate_up_rot_nt1, 1, -1)
EP8NL3_ROT_EXPORT(qwen4_moe_ep_a8_nl3_gate_up_rot_nt2, 2, -1)
EP8NL3_GEMM_EXPORT(qwen4_moe_ep_a8_nl3_gate_up_nt1, false, 1, -1)
EP8NL3_GEMM_EXPORT(qwen4_moe_ep_a8_nl3_gate_up_nt2, false, 2, -1)
EP8NL3_GEMM_EXPORT(qwen4_moe_ep_a8_nl3_down_nt1, true, 1, -1)
EP8NL3_GEMM_EXPORT(qwen4_moe_ep_a8_nl3_down_nt2, true, 2, -1)

// Per-expert mixed NL34 cold pass (processes only experts with bit-0 == 0, i.e., NL3):
EP8NL3_ROT_EXPORT(qwen4_moe_ep_a8_nl34_cold_gate_up_rot_nt1, 1, 0)
EP8NL3_ROT_EXPORT(qwen4_moe_ep_a8_nl34_cold_gate_up_rot_nt2, 2, 0)
EP8NL3_GEMM_EXPORT(qwen4_moe_ep_a8_nl34_cold_gate_up_nt1, false, 1, 0)
EP8NL3_GEMM_EXPORT(qwen4_moe_ep_a8_nl34_cold_gate_up_nt2, false, 2, 0)
EP8NL3_GEMM_EXPORT(qwen4_moe_ep_a8_nl34_cold_down_nt1, true, 1, 0)
EP8NL3_GEMM_EXPORT(qwen4_moe_ep_a8_nl34_cold_down_nt2, true, 2, 0)
