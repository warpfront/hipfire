// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.
//
// Sub-4-bit Viterbi trellis quantization (`TQ3G256` qt=58 / `TQ3G128` qt=59, 3.25 bpw)
// A8 grouped MoE WMMA kernels for gfx1201 (`v_wmma_i32_16x16x16_iu8_w32_gfx12`).
//
// Row-local 52-byte group per 128 weights (4-byte aligned everywhere):
//   [0..2)  f16 scale `sc`
//   [2..4)  u16 initial 7-bit trellis state `init_state` (0..127)
//   [4..52) 12 x u32 packed 3-bit codes (2 x 6-dword halves for hi=0,1)
//
// Element order matches `block_i8_128` WMMA nibble-pair order directly (PERM8 = [0,2,4,6,1,3,5,7]).
// Uses a 1 KiB CTA-local LDS codebook (`tq3_lut[1024]`, initialized once at CTA entry from the
// 1-mul Irwin-Hall formula) so each weight decodes via 1x `ds_load_u8` overlapped with VALU/WMMA,
// plus `v_permlanex16` (`__shfl_xor(..., 16, 32)`) cross-half state carry from hi=0 -> hi=1.
//
// The host concatenates `block_i8_128_quant.hip` (`HIPFIRE_BLOCK_I8_128_QUANT_NO_STANDALONE=1`) in front.

#include <hip/hip_runtime.h>
#include <stdint.h>

#if !defined(__gfx1201__) && defined(__HIP_DEVICE_COMPILE__)
#error "qwen4_moe_ep_a8_tq3.gfx12.hip is gfx1201-only"
#endif

struct ep8t_block {
    float d;
    int s;
    signed char qs[128];
};

typedef int ep8t_i32x2 __attribute__((ext_vector_type(2)));
typedef int ep8t_i32x8 __attribute__((ext_vector_type(8)));
typedef unsigned ep8t_u32x2 __attribute__((ext_vector_type(2), aligned(4)));
typedef unsigned ep8t_u32x4 __attribute__((ext_vector_type(4), aligned(4)));

__device__ __forceinline__ float ep8t_f16(unsigned short b) {
    return (float)__builtin_bit_cast(_Float16, b);
}
__device__ __forceinline__ unsigned short ep8t_bf16_bits(float v) {
    const unsigned int u = __float_as_uint(v);
    if (!isfinite(v)) return (unsigned short)(u >> 16);
    return (unsigned short)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float ep8t_bf16_rt(float v) {
    if (!isfinite(v)) return v;
    const unsigned int u = __float_as_uint(v);
    return __uint_as_float((u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u);
}

__device__ __forceinline__ void ep8t_init_lut(unsigned char* __restrict__ lut, int tid, int nthreads) {
    for (int t = tid; t < 1024; t += nthreads) {
        const unsigned h = ((unsigned)t * 0x9E3779B1u) >> 16;
        const int q = (int)((h & 0xFu) + ((h >> 4) & 0xFu) + ((h >> 8) & 0xFu) + ((h >> 12) & 0xFu)) - 30;
        lut[t] = (unsigned char)(q & 0xFF);
    }
}

struct ep8t_aop {
    unsigned w[6];
    unsigned st;
    float sc;
};
struct ep8t_xop {
    ep8t_u32x2 w[8];
    float d;
};

__device__ __forceinline__ const unsigned char* ep8t_wrow_of(const unsigned char* W, int r, int K) {
    return W + (size_t)r * (size_t)(K >> 7) * 52u;
}

__device__ __forceinline__ void ep8t_load_a(ep8t_aop& o, const unsigned char* row, int h, int hi) {
    const unsigned char* g = row + (size_t)h * 52u;
    const unsigned hdr = *(const unsigned*)g;
    o.sc = ep8t_f16((unsigned short)(hdr & 0xFFFFu));
    const unsigned init_st = (hdr >> 16) & 0x7Fu;
    const unsigned char* p = g + 4 + 24 * hi;
    const ep8t_u32x4 v0 = *(const ep8t_u32x4*)(p);
    const ep8t_u32x2 v1 = *(const ep8t_u32x2*)(p + 16);
    o.w[0] = v0.x;
    o.w[1] = v0.y;
    o.w[2] = v0.z;
    o.w[3] = v0.w;
    o.w[4] = v1.x;
    o.w[5] = v1.y;
    const unsigned end_st =
        (((v1.y >> 23) & 1u) << 6) | (((v1.y >> 26) & 7u) << 3) | ((v1.y >> 29) & 7u);
    const unsigned st_from_h0 = (unsigned)__shfl_xor((int)end_st, 16, 32);
    o.st = hi ? st_from_h0 : init_st;
}

__device__ __forceinline__ void ep8t_load_x(ep8t_xop& o, const ep8t_block* xrow, bool live, int h,
                                            size_t x_src_rows, int hi) {
    if (live) {
        const ep8t_block* b = xrow + (size_t)h * x_src_rows;
        o.d = b->d;
        const signed char* p = b->qs + 64 * hi;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const ep8t_u32x4 v = *(const ep8t_u32x4*)(p + 16 * s);
            o.w[2 * s] = (ep8t_u32x2){v.x, v.y};
            o.w[2 * s + 1] = (ep8t_u32x2){v.z, v.w};
        }
    } else {
        o.d = 0.0f;
#pragma unroll
        for (int s = 0; s < 8; ++s) o.w[s] = (ep8t_u32x2){0u, 0u};
    }
}

__device__ __forceinline__ ep8t_i32x2 ep8t_decode_step(const unsigned char* __restrict__ lut,
                                                       unsigned& st, unsigned bits24) {
    const unsigned t0 = ((st << 3) | (bits24 & 7u)) & 0x3FFu;
    const unsigned t1 = ((t0 << 3) | ((bits24 >> 3) & 7u)) & 0x3FFu;
    const unsigned t2 = ((t1 << 3) | ((bits24 >> 6) & 7u)) & 0x3FFu;
    const unsigned t3 = ((t2 << 3) | ((bits24 >> 9) & 7u)) & 0x3FFu;
    const unsigned t4 = ((t3 << 3) | ((bits24 >> 12) & 7u)) & 0x3FFu;
    const unsigned t5 = ((t4 << 3) | ((bits24 >> 15) & 7u)) & 0x3FFu;
    const unsigned t6 = ((t5 << 3) | ((bits24 >> 18) & 7u)) & 0x3FFu;
    const unsigned t7 = ((t6 << 3) | ((bits24 >> 21) & 7u)) & 0x3FFu;
    st = t7;
    const unsigned q0 = (unsigned)lut[t0];
    const unsigned q1 = (unsigned)lut[t1];
    const unsigned q2 = (unsigned)lut[t2];
    const unsigned q3 = (unsigned)lut[t3];
    const unsigned q4 = (unsigned)lut[t4];
    const unsigned q5 = (unsigned)lut[t5];
    const unsigned q6 = (unsigned)lut[t6];
    const unsigned q7 = (unsigned)lut[t7];
    ep8t_i32x2 r;
    r.x = (int)(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
    r.y = (int)(q4 | (q5 << 8) | (q6 << 16) | (q7 << 24));
    return r;
}

__device__ __forceinline__ void ep8t_decode_half(const unsigned char* __restrict__ lut,
                                                 ep8t_i32x2 (&ax)[8], const ep8t_aop& a) {
    unsigned st = a.st;
    ax[0] = ep8t_decode_step(lut, st, a.w[0]);
    ax[1] = ep8t_decode_step(lut, st, (a.w[0] >> 24) | (a.w[1] << 8));
    ax[2] = ep8t_decode_step(lut, st, (a.w[1] >> 16) | (a.w[2] << 16));
    ax[3] = ep8t_decode_step(lut, st, a.w[2] >> 8);
    ax[4] = ep8t_decode_step(lut, st, a.w[3]);
    ax[5] = ep8t_decode_step(lut, st, (a.w[3] >> 24) | (a.w[4] << 8));
    ax[6] = ep8t_decode_step(lut, st, (a.w[4] >> 16) | (a.w[5] << 16));
    ax[7] = ep8t_decode_step(lut, st, a.w[5] >> 8);
}

// Process one feature plane `f` at a time (gate then up) to halve live `ax` and `scr` VGPRs,
// raising gfx1201 wave occupancy while still decoding each weight once across all `NT` tiles.
template <int NF, int NT, bool FULL>
__device__ __forceinline__ void ep8t_epoch(const unsigned char* __restrict__ lut,
                                           float (&sum)[NF][NT][8], const ep8t_aop (&a)[NF],
                                           const ep8t_xop (&x)[NT], int ntv, int hi) {
#pragma unroll
    for (int f = 0; f < NF; ++f) {
        float scr[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) scr[j] = __shfl(a[f].sc, 8 * hi + j, 32);
        ep8t_i32x2 ax[8];
        ep8t_decode_half(lut, ax, a[f]);
#pragma unroll
        for (int i = 0; i < NT; ++i) {
            if (!FULL && i >= ntv) break;
            ep8t_i32x8 c = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const ep8t_i32x2 xv = {(int)x[i].w[s].x, (int)x[i].w[s].y};
                c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, ax[s], true, xv, c, false);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j)
                sum[f][i][j] = __fmaf_rn(__fmul_rn(scr[j], x[i].d), (float)c[j], sum[f][i][j]);
        }
    }
}

// ── Fused Gate/Up + SwiGLU + FWHT128 + A8 down-producer ─────────────────────────────────────────────────────

#define EP8TR_LD 136

template <int NT, bool FULL>
__device__ __forceinline__ void ep8tr_body(const unsigned char* __restrict__ lut,
                                           const unsigned char* const (&wrow)[2],
                                           const ep8t_block* const (&xrow)[NT], const bool (&live)[NT],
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
    ep8t_aop a0[NF], a1[NF];
    ep8t_xop x0[NT], x1[NT];
#define EP8TR_LOAD(h, A, X)                                                                       \
    do {                                                                                          \
        _Pragma("unroll") for (int i = 0; i < NT; ++i) {                                          \
            if (FULL || i < ntv) ep8t_load_x(X[i], xrow[i], live[i], (h), x_src_rows, hi);        \
        }                                                                                         \
        _Pragma("unroll") for (int f = 0; f < NF; ++f) ep8t_load_a(A[f], wrow[f], (h), hi);       \
    } while (0)
    EP8TR_LOAD(0, a0, x0);
    for (int h = 0; h < epochs; h += 2) {
        const bool two = (h + 1) < epochs;
        if (two) EP8TR_LOAD(h + 1, a1, x1);
        ep8t_epoch<NF, NT, FULL>(lut, sum, a0, x0, ntv, hi);
        if (two) {
            if (h + 2 < epochs) EP8TR_LOAD(h + 2, a0, x0);
            ep8t_epoch<NF, NT, FULL>(lut, sum, a1, x1, ntv, hi);
        }
    }
#undef EP8TR_LOAD

#pragma unroll
    for (int i = 0; i < NT; ++i) {
        if (!FULL && i >= ntv) break;
        if (!live[i]) continue;
        unsigned short o[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v = ep8t_bf16_rt(sum[0][i][j]);
            const float w = ep8t_bf16_rt(sum[1][i][j]);
            const float r = ep8t_bf16_rt((v / (1.0f + expf(-v))) * w);
            o[j] = ep8t_bf16_bits(r);
        }
        uint4 pk;
        pk.x = (unsigned)o[0] | ((unsigned)o[1] << 16);
        pk.y = (unsigned)o[2] | ((unsigned)o[3] << 16);
        pk.z = (unsigned)o[4] | ((unsigned)o[5] << 16);
        pk.w = (unsigned)o[6] | ((unsigned)o[7] << 16);
        *(uint4*)(stage + (i * 16 + lr) * EP8TR_LD + wave * 16 + 8 * hi) = pk;
    }
}

template <int NT>
__device__ __forceinline__ void ep8tr_moe(const unsigned long long* __restrict__ expert_weight_ptrs,
                                          const int* __restrict__ expert_tile_ids,
                                          const int* __restrict__ sorted_slot_index,
                                          const ep8t_block* __restrict__ Xq, ep8t_block* __restrict__ Xdown,
                                          const float* __restrict__ signs1, const float* __restrict__ signs2,
                                          int M, int K, int x_row_div, int m_total, int x_src_rows,
                                          int n_experts, int L) {
    __shared__ __attribute__((aligned(16))) unsigned short stage[NT * 16 * EP8TR_LD];
    __shared__ __attribute__((aligned(16))) unsigned char tq3_lut[1024];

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

    ep8t_init_lut(tq3_lut, threadIdx.x, 256);
    __syncthreads();

    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, lr = lane & 15, hi = lane >> 4;
    const int group = blockIdx.x;
    const int rbase = group * 128 + wave * 16;
    const unsigned char* W = (const unsigned char*)expert_weight_ptrs[e];
    const unsigned char* wrow[2];
    wrow[0] = ep8t_wrow_of(W, rbase + lr, K);
    wrow[1] = ep8t_wrow_of(W, rbase + lr + (M >> 1), K);

    const ep8t_block* xrow[NT];
    bool live[NT];
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        int slot = -1;
        if (i < ntv) slot = sorted_slot_index[(tile + i) * 16 + lr];
        live[i] = slot >= 0;
        xrow[i] = Xq + (live[i] ? slot / x_row_div : 0);
    }
    if (ntv == NT) {
        ep8tr_body<NT, true>(tq3_lut, wrow, xrow, live, stage, ntv, wave, K, (size_t)x_src_rows, lr, hi);
    } else {
        ep8tr_body<NT, false>(tq3_lut, wrow, xrow, live, stage, ntv, wave, K, (size_t)x_src_rows, lr, hi);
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
        const uint2 raw = *(const uint2*)(stage + q * EP8TR_LD + d0);
        float v0 = __uint_as_float(raw.x << 16) * s1_0;
        float v1 = __uint_as_float(raw.x & 0xFFFF0000u) * s1_1;
        float v2 = __uint_as_float(raw.y << 16) * s1_2;
        float v3 = __uint_as_float(raw.y & 0xFFFF0000u) * s1_3;

        float t;
        t = v0; v0 = v0 + v1; v1 = t - v1;
        t = v2; v2 = v2 + v3; v3 = t - v3;
        t = v0; v0 = v0 + v2; v2 = t - v2;
        t = v1; v1 = v1 + v3; v3 = t - v3;

#define EP8TR_HBFLY(v, pat, str)                                                           \
    do {                                                                                   \
        float _p = __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (pat)));  \
        if (tid & (str)) (v) = _p - (v); else (v) = (v) + _p;                              \
    } while (0)
#define EP8TR_HBFLY4(pat, str)                                                             \
    EP8TR_HBFLY(v0, pat, str); EP8TR_HBFLY(v1, pat, str);                                  \
    EP8TR_HBFLY(v2, pat, str); EP8TR_HBFLY(v3, pat, str)
        EP8TR_HBFLY4(0x041F, 1);
        EP8TR_HBFLY4(0x081F, 2);
        EP8TR_HBFLY4(0x101F, 4);
        EP8TR_HBFLY4(0x201F, 8);
        EP8TR_HBFLY4(0x401F, 16);
#undef EP8TR_HBFLY4
#undef EP8TR_HBFLY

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
__device__ __forceinline__ void ep8t_body(const unsigned char* __restrict__ lut,
                                          const unsigned char* const (&wrow)[DOWN ? 1 : 2],
                                          const ep8t_block* const (&xrow)[NT], const bool (&live)[NT],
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
    ep8t_aop a0[NF], a1[NF];
    ep8t_xop x0[NT], x1[NT];
#define EP8T_LOAD(h, A, X)                                                                        \
    do {                                                                                          \
        _Pragma("unroll") for (int f = 0; f < NF; ++f) ep8t_load_a(A[f], wrow[f], (h), hi);       \
        _Pragma("unroll") for (int i = 0; i < NT; ++i) {                                          \
            if (FULL || i < ntv) ep8t_load_x(X[i], xrow[i], live[i], (h), x_src_rows, hi);        \
        }                                                                                         \
    } while (0)
    EP8T_LOAD(0, a0, x0);
    for (int h = 0; h < epochs; h += 2) {
        const bool two = (h + 1) < epochs;
        if (two) EP8T_LOAD(h + 1, a1, x1);
        ep8t_epoch<NF, NT, FULL>(lut, sum, a0, x0, ntv, hi);
        if (two) {
            if (h + 2 < epochs) EP8T_LOAD(h + 2, a0, x0);
            ep8t_epoch<NF, NT, FULL>(lut, sum, a1, x1, ntv, hi);
        }
    }
#undef EP8T_LOAD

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
            for (int j = 0; j < 8; ++j) o[j] = ep8t_bf16_bits(sum[0][i][j]);
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float v = ep8t_bf16_rt(sum[0][i][j]);
                const float w = ep8t_bf16_rt(sum[NF - 1][i][j]);
                const float r = ep8t_bf16_rt((v / (1.0f + expf(-v))) * w);
                o[j] = ep8t_bf16_bits(r);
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
__device__ __forceinline__ void ep8t_moe(const unsigned long long* __restrict__ expert_weight_ptrs,
                                         const int* __restrict__ expert_tile_ids,
                                         const int* __restrict__ sorted_slot_index,
                                         const ep8t_block* __restrict__ Xq, unsigned short* __restrict__ Y,
                                         int M, int K, int x_row_div, int m_total, int x_src_rows,
                                         int n_experts) {
    __shared__ __attribute__((aligned(16))) unsigned char tq3_lut[1024];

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

    ep8t_init_lut(tq3_lut, threadIdx.x, 128);
    __syncthreads();

    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, lr = lane & 15, hi = lane >> 4;
    const int rbase = blockIdx.x * 64 + wave * 16;
    const unsigned char* W = (const unsigned char*)expert_weight_ptrs[e];
    const unsigned char* wrow[DOWN ? 1 : 2];
    wrow[0] = ep8t_wrow_of(W, rbase + lr, K);
    if constexpr (!DOWN) wrow[1] = ep8t_wrow_of(W, rbase + lr + (M >> 1), K);

    const ep8t_block* xrow[NT];
    bool live[NT];
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        int slot = -1;
        if (i < ntv) slot = sorted_slot_index[(tile + i) * 16 + lr];
        live[i] = slot >= 0;
        xrow[i] = Xq + (live[i] ? (DOWN ? slot : (slot / x_row_div)) : 0);
    }
    if (ntv == NT) {
        ep8t_body<DOWN, NT, true>(tq3_lut, wrow, xrow, live, Y, tile, ntv, rbase, M, K, (size_t)x_src_rows, lr, hi);
    } else {
        ep8t_body<DOWN, NT, false>(tq3_lut, wrow, xrow, live, Y, tile, ntv, rbase, M, K, (size_t)x_src_rows, lr, hi);
    }
}

#define EP8T_ROT_EXPORT(name, nt)                                                                           \
    __launch_bounds__(256, 2) extern "C" __global__ void name(                                              \
        const unsigned long long* __restrict__ expert_weight_ptrs,                                          \
        const int* __restrict__ expert_tile_ids, const int* __restrict__ sorted_slot_index,                 \
        const ep8t_block* __restrict__ Xq, ep8t_block* __restrict__ Xdown,                                  \
        const float* __restrict__ signs1, const float* __restrict__ signs2, int M, int K, int x_row_div,    \
        int m_total, int x_src_rows, int n_experts, int L) {                                                \
        ep8tr_moe<nt>(expert_weight_ptrs, expert_tile_ids, sorted_slot_index, Xq, Xdown, signs1, signs2,    \
                      M, K, x_row_div, m_total, x_src_rows, n_experts, L);                                  \
    }

#define EP8T_GEMM_EXPORT(name, down, nt)                                                                    \
    __launch_bounds__(128, 2) extern "C" __global__ void name(                                              \
        const unsigned long long* __restrict__ expert_weight_ptrs,                                          \
        const int* __restrict__ expert_tile_ids, const int* __restrict__ sorted_slot_index,                 \
        const ep8t_block* __restrict__ Xq, unsigned short* __restrict__ Y, int M, int K, int x_row_div,     \
        int m_total, int x_src_rows, int n_experts) {                                                       \
        ep8t_moe<down, nt>(expert_weight_ptrs, expert_tile_ids, sorted_slot_index, Xq, Y, M, K,             \
                           x_row_div, m_total, x_src_rows, n_experts);                                      \
    }

EP8T_ROT_EXPORT(qwen4_moe_ep_a8_tq3_gate_up_rot_nt1, 1)
EP8T_ROT_EXPORT(qwen4_moe_ep_a8_tq3_gate_up_rot_nt2, 2)
EP8T_GEMM_EXPORT(qwen4_moe_ep_a8_tq3_gate_up_nt1, false, 1)
EP8T_GEMM_EXPORT(qwen4_moe_ep_a8_tq3_gate_up_nt2, false, 2)
EP8T_GEMM_EXPORT(qwen4_moe_ep_a8_tq3_down_nt1, true, 1)
EP8T_GEMM_EXPORT(qwen4_moe_ep_a8_tq3_down_nt2, true, 2)
