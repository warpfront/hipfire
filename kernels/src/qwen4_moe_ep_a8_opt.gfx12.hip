// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.
//
// Optimized small-M / verify A8 grouped MoE kernels for gfx1201 (`v_wmma_i32_16x16x16_iu8`):
//   1. Fused gate/up + SwiGLU + FWHT128 + A8 down-producer (`qwen4_moe_ep_a8_opt_gate_up_rot[_planar]_nt{1,2}`)
//      for BOTH shipped non-planar QT44 (`MQ4G256V2`) and drop-zero planar (`MQ4G256V2P`), eliminating
//      the standalone `qwen4_moe_rotate128_i8` launch and the BF16 `y_gate_up_grouped` VRAM round-trip.
//   2. Vectorized `global_load_b128` (`aligned(4)` u32x4) loads for A and X in both fused gate/up and
//      `qwen4_moe_ep_a8_opt_down[_planar]_nt{1,2}` (2x b128 instead of 8x b32 on 68 B non-planar QT53
//      down groups, and 2x b128 instead of 4x b64 on gate/up).
//   3. Dead-lane skip in the gate/up SwiGLU epilogue (skips `expf` and LDS writes for padding slots).
//
// Bit-exact with `qwen4_moe_ep_a8_gate_up[_planar]_nt*` + `qwen4_moe_rotate128_i8` +
// `qwen4_moe_ep_a8_down[_planar]_nt*`: identical per-K128 int32 WMMA chain, `__fmaf_rn(__fmul_rn(...))`
// fold, BF16 round-trip SwiGLU, radix-2 FWHT128 butterflies, and `quantize_block_i8_128_wave`.
//
// The host concatenates `block_i8_128_quant.hip` (`HIPFIRE_BLOCK_I8_128_QUANT_NO_STANDALONE=1`) in front.

#include <hip/hip_runtime.h>
#include <stdint.h>

#if !defined(__gfx1201__) && defined(__HIP_DEVICE_COMPILE__)
#error "qwen4_moe_ep_a8_opt.gfx12.hip is gfx1201-only"
#endif

struct ep8o_block {
    float d;
    int s;
    signed char qs[128];
};

typedef int ep8o_i32x2 __attribute__((ext_vector_type(2)));
typedef int ep8o_i32x8 __attribute__((ext_vector_type(8)));
typedef unsigned ep8o_u32x2 __attribute__((ext_vector_type(2)));
typedef unsigned ep8o_u32x4 __attribute__((ext_vector_type(4), aligned(4)));

__device__ __forceinline__ float ep8o_f16(unsigned short b) {
    return (float)__builtin_bit_cast(_Float16, b);
}
__device__ __forceinline__ unsigned short ep8o_bf16_bits(float v) {
    const unsigned int u = __float_as_uint(v);
    if (!isfinite(v)) return (unsigned short)(u >> 16);
    return (unsigned short)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float ep8o_bf16_rt(float v) {
    if (!isfinite(v)) return v;
    const unsigned int u = __float_as_uint(v);
    return __uint_as_float((u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u);
}

struct ep8o_aop {
    unsigned w[8];
    float sc;
};
struct ep8o_xop {
    ep8o_u32x2 w[8];
    float d;
};
struct ep8o_wrow {
    const unsigned char* c;
    const unsigned char* s;
};

template <bool DOWN, bool PLANAR>
__device__ __forceinline__ ep8o_wrow ep8o_wrow_of(const unsigned char* W, int r, int M, int K) {
    ep8o_wrow o;
    if (PLANAR) {
        o.c = W + (size_t)r * (size_t)(K >> 1);
        o.s = W + (size_t)M * (size_t)(K >> 1) + 2 * (size_t)r * (size_t)(K >> 7);
    } else if (DOWN) {
        o.c = W + (size_t)r * (size_t)(K >> 7) * 68;
        o.s = o.c;
    } else {
        o.c = W + (size_t)r * (size_t)(K >> 8) * 136;
        o.s = o.c;
    }
    return o;
}

// K128 epoch `h`, K-half `hi` of one weight row: f16 scale + 32 contiguous nibble bytes via 2x b128.
// Every weight layout is >= 4-byte aligned (68 B down, 136 B gate/up, 64 B planar), which satisfies
// gfx1201 `global_load_b128` hardware alignment directly.
template <bool DOWN, bool PLANAR>
__device__ __forceinline__ void ep8o_load_a(ep8o_aop& o, const ep8o_wrow& r, int h, int hi) {
    const unsigned char* p;
    if (PLANAR) {
        o.sc = ep8o_f16(*(const unsigned short*)(r.s + 2 * h));
        p = r.c + 64 * h + 32 * hi;
    } else if (DOWN) {
        const unsigned char* g = r.c + (size_t)h * 68;
        o.sc = ep8o_f16(*(const unsigned short*)g);
        p = g + 4 + 32 * hi;
    } else {
        const unsigned char* g = r.c + (size_t)(h >> 1) * 136;
        o.sc = ep8o_f16(*(const unsigned short*)(g + 4 * (h & 1)));
        p = g + 8 + 64 * (h & 1) + 32 * hi;
    }
    const ep8o_u32x4 v0 = *(const ep8o_u32x4*)(p);
    const ep8o_u32x4 v1 = *(const ep8o_u32x4*)(p + 16);
    o.w[0] = v0.x;
    o.w[1] = v0.y;
    o.w[2] = v0.z;
    o.w[3] = v0.w;
    o.w[4] = v1.x;
    o.w[5] = v1.y;
    o.w[6] = v1.z;
    o.w[7] = v1.w;
}

__device__ __forceinline__ void ep8o_load_x(ep8o_xop& o, const ep8o_block* xrow, bool live, int h,
                                            size_t x_src_rows, int hi) {
    if (live) {
        const ep8o_block* b = xrow + (size_t)h * x_src_rows;
        o.d = b->d;
        const signed char* p = b->qs + 64 * hi;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const ep8o_u32x4 v = *(const ep8o_u32x4*)(p + 16 * s);
            o.w[2 * s] = (ep8o_u32x2){v.x, v.y};
            o.w[2 * s + 1] = (ep8o_u32x2){v.z, v.w};
        }
    } else {
        o.d = 0.0f;
#pragma unroll
        for (int s = 0; s < 8; ++s) o.w[s] = (ep8o_u32x2){0u, 0u};
    }
}

__device__ __forceinline__ ep8o_i32x2 ep8o_expand(unsigned w) {
    const unsigned lo = ((w & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
    const unsigned hi = (((w >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
    ep8o_i32x2 r;
    r.x = (int)lo;
    r.y = (int)hi;
    return r;
}

template <int NF, int NT, bool FULL>
__device__ __forceinline__ void ep8o_epoch(float (&sum)[NF][NT][8], const ep8o_aop (&a)[NF],
                                           const ep8o_xop (&x)[NT], int ntv, int hi) {
    float scr[NF][8];
    ep8o_i32x2 ax[NF][8];
#pragma unroll
    for (int f = 0; f < NF; ++f) {
#pragma unroll
        for (int j = 0; j < 8; ++j) scr[f][j] = __shfl(a[f].sc, 8 * hi + j, 32);
#pragma unroll
        for (int s = 0; s < 8; ++s) ax[f][s] = ep8o_expand(a[f].w[s]);
    }
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        if (!FULL && i >= ntv) break;
#pragma unroll
        for (int f = 0; f < NF; ++f) {
            ep8o_i32x8 c = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const ep8o_i32x2 xv = {(int)x[i].w[s].x, (int)x[i].w[s].y};
                c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, ax[f][s], true, xv, c, false);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j)
                sum[f][i][j] = __fmaf_rn(__fmul_rn(scr[f][j], x[i].d), (float)c[j], sum[f][i][j]);
        }
    }
}

// ── Fused Gate/Up + SwiGLU + FWHT128 + A8 down-producer ─────────────────────────────────────────────────────

#define EP8OR_LD 136

template <bool PLANAR, int NT, bool FULL>
__device__ __forceinline__ void ep8or_body(const ep8o_wrow (&wrow)[2], const ep8o_block* const (&xrow)[NT],
                                           const bool (&live)[NT], unsigned short* __restrict__ stage, int ntv,
                                           int wave, int K, size_t x_src_rows, int lr, int hi) {
    constexpr int NF = 2;
    float sum[NF][NT][8];
#pragma unroll
    for (int f = 0; f < NF; ++f)
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) sum[f][i][j] = 0.0f;

    const int epochs = K >> 7;
    ep8o_aop a0[NF], a1[NF];
    ep8o_xop x0[NT], x1[NT];
#define EP8OR_LOAD(h, A, X)                                                                                 \
    do {                                                                                                    \
        _Pragma("unroll") for (int i = 0; i < NT; ++i) {                                                    \
            if (FULL || i < ntv) ep8o_load_x(X[i], xrow[i], live[i], (h), x_src_rows, hi);                  \
        }                                                                                                   \
        _Pragma("unroll") for (int f = 0; f < NF; ++f) ep8o_load_a<false, PLANAR>(A[f], wrow[f], (h), hi);  \
    } while (0)
    EP8OR_LOAD(0, a0, x0);
    for (int h = 0; h < epochs; h += 2) {
        const bool two = (h + 1) < epochs;
        if (two) EP8OR_LOAD(h + 1, a1, x1);
        ep8o_epoch<NF, NT, FULL>(sum, a0, x0, ntv, hi);
        if (two) {
            if (h + 2 < epochs) EP8OR_LOAD(h + 2, a0, x0);
            ep8o_epoch<NF, NT, FULL>(sum, a1, x1, ntv, hi);
        }
    }
#undef EP8OR_LOAD

    // SwiGLU epilogue -> LDS. Dead slots (`!live[i]`) are never read by the rotate phase below,
    // so skip both `expf` and LDS stores for padding lanes.
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        if (!FULL && i >= ntv) break;
        if (!live[i]) continue;
        unsigned short o[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v = ep8o_bf16_rt(sum[0][i][j]);
            const float w = ep8o_bf16_rt(sum[NF - 1][i][j]);
            const float r = ep8o_bf16_rt((v / (1.0f + expf(-v))) * w);
            o[j] = ep8o_bf16_bits(r);
        }
        uint4 pk;
        pk.x = (unsigned)o[0] | ((unsigned)o[1] << 16);
        pk.y = (unsigned)o[2] | ((unsigned)o[3] << 16);
        pk.z = (unsigned)o[4] | ((unsigned)o[5] << 16);
        pk.w = (unsigned)o[6] | ((unsigned)o[7] << 16);
        *(uint4*)(stage + (i * 16 + lr) * EP8OR_LD + wave * 16 + 8 * hi) = pk;
    }
}

template <bool PLANAR, int NT>
__device__ __forceinline__ void ep8or_moe(const unsigned long long* __restrict__ expert_weight_ptrs,
                                          const int* __restrict__ expert_tile_ids,
                                          const int* __restrict__ sorted_slot_index,
                                          const ep8o_block* __restrict__ Xq, ep8o_block* __restrict__ Xdown,
                                          const float* __restrict__ signs1, const float* __restrict__ signs2,
                                          int M, int K, int x_row_div, int m_total, int x_src_rows,
                                          int n_experts, int L) {
    __shared__ __attribute__((aligned(16))) unsigned short stage[NT * 16 * EP8OR_LD];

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
    ep8o_wrow wrow[2];
    wrow[0] = ep8o_wrow_of<false, PLANAR>(W, rbase + lr, M, K);
    wrow[1] = ep8o_wrow_of<false, PLANAR>(W, rbase + lr + (M >> 1), M, K);

    const ep8o_block* xrow[NT];
    bool live[NT];
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        int slot = -1;
        if (i < ntv) slot = sorted_slot_index[(tile + i) * 16 + lr];
        live[i] = slot >= 0;
        xrow[i] = Xq + (live[i] ? slot / x_row_div : 0);
    }
    if (ntv == NT) {
        ep8or_body<PLANAR, NT, true>(wrow, xrow, live, stage, ntv, wave, K, (size_t)x_src_rows, lr, hi);
    } else {
        ep8or_body<PLANAR, NT, false>(wrow, xrow, live, stage, ntv, wave, K, (size_t)x_src_rows, lr, hi);
    }
    __syncthreads();

    // `qwen4_moe_rotate128_i8` per-row body over the live staged rows.
    const int d0 = lane * 4;
    const float s1_0 = signs1[d0], s1_1 = signs1[d0 + 1], s1_2 = signs1[d0 + 2], s1_3 = signs1[d0 + 3];
    const float s2_0 = signs2[d0], s2_1 = signs2[d0 + 1], s2_2 = signs2[d0 + 2], s2_3 = signs2[d0 + 3];
    const int tid = lane;
    for (int q = wave; q < NT * 16; q += 8) {
        const int i = q >> 4;
        if (i >= ntv) break;
        const int slot = sorted_slot_index[(tile + i) * 16 + (q & 15)];
        if (slot < 0) continue;
        const uint2 raw = *(const uint2*)(stage + q * EP8OR_LD + d0);
        float v0 = __uint_as_float(raw.x << 16) * s1_0;
        float v1 = __uint_as_float(raw.x & 0xFFFF0000u) * s1_1;
        float v2 = __uint_as_float(raw.y << 16) * s1_2;
        float v3 = __uint_as_float(raw.y & 0xFFFF0000u) * s1_3;

        float t;
        t = v0; v0 = v0 + v1; v1 = t - v1;
        t = v2; v2 = v2 + v3; v3 = t - v3;
        t = v0; v0 = v0 + v2; v2 = t - v2;
        t = v1; v1 = v1 + v3; v3 = t - v3;

#define EP8OR_HBFLY(v, pat, str)                                                           \
    do {                                                                                   \
        float _p = __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (pat)));  \
        if (tid & (str)) (v) = _p - (v); else (v) = (v) + _p;                              \
    } while (0)
#define EP8OR_HBFLY4(pat, str)                                                             \
    EP8OR_HBFLY(v0, pat, str); EP8OR_HBFLY(v1, pat, str);                                  \
    EP8OR_HBFLY(v2, pat, str); EP8OR_HBFLY(v3, pat, str)
        EP8OR_HBFLY4(0x041F, 1);
        EP8OR_HBFLY4(0x081F, 2);
        EP8OR_HBFLY4(0x101F, 4);
        EP8OR_HBFLY4(0x201F, 8);
        EP8OR_HBFLY4(0x401F, 16);
#undef EP8OR_HBFLY4
#undef EP8OR_HBFLY

        const float scale = 0.0883883476f;
        float xv[4];
        xv[0] = v0 * scale * s2_0;
        xv[1] = v1 * scale * s2_1;
        xv[2] = v2 * scale * s2_2;
        xv[3] = v3 * scale * s2_3;
        quantize_block_i8_128_wave(xv, (block_i8_128*)(Xdown + (size_t)group * (size_t)L + slot), tid);
    }
}

// ── Vectorized A8 Down GEMM ─────────────────────────────────────────────────────────────────────────────────

template <bool PLANAR, int NT, bool FULL>
__device__ __forceinline__ void ep8od_body(const ep8o_wrow (&wrow)[1], const ep8o_block* const (&xrow)[NT],
                                           const bool (&live)[NT], unsigned short* __restrict__ Y, int tile,
                                           int ntv, int rbase, int M, int K, size_t x_src_rows, int lr,
                                           int hi) {
    float sum[1][NT][8];
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) sum[0][i][j] = 0.0f;

    const int epochs = K >> 7;
    ep8o_aop a0[1], a1[1];
    ep8o_xop x0[NT], x1[NT];
#define EP8OD_LOAD(h, A, X)                                                                   \
    do {                                                                                      \
        ep8o_load_a<true, PLANAR>(A[0], wrow[0], (h), hi);                                    \
        _Pragma("unroll") for (int i = 0; i < NT; ++i) {                                      \
            if (FULL || i < ntv) ep8o_load_x(X[i], xrow[i], live[i], (h), x_src_rows, hi);    \
        }                                                                                     \
    } while (0)
    EP8OD_LOAD(0, a0, x0);
    for (int h = 0; h < epochs; h += 2) {
        const bool two = (h + 1) < epochs;
        if (two) EP8OD_LOAD(h + 1, a1, x1);
        ep8o_epoch<1, NT, FULL>(sum, a0, x0, ntv, hi);
        if (two) {
            if (h + 2 < epochs) EP8OD_LOAD(h + 2, a0, x0);
            ep8o_epoch<1, NT, FULL>(sum, a1, x1, ntv, hi);
        }
    }
#undef EP8OD_LOAD

#pragma unroll
    for (int i = 0; i < NT; ++i) {
        if (!FULL && i >= ntv) break;
        const int pos = (tile + i) * 16 + lr;
        unsigned short o[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float r = live[i] ? sum[0][i][j] : 0.0f;
            o[j] = ep8o_bf16_bits(r);
        }
        uint4 pk;
        pk.x = (unsigned)o[0] | ((unsigned)o[1] << 16);
        pk.y = (unsigned)o[2] | ((unsigned)o[3] << 16);
        pk.z = (unsigned)o[4] | ((unsigned)o[5] << 16);
        pk.w = (unsigned)o[6] | ((unsigned)o[7] << 16);
        *(uint4*)(Y + (size_t)pos * M + rbase + 8 * hi) = pk;
    }
}

template <bool PLANAR, int NT>
__device__ __forceinline__ void ep8od_moe(const unsigned long long* __restrict__ expert_weight_ptrs,
                                          const int* __restrict__ expert_tile_ids,
                                          const int* __restrict__ sorted_slot_index,
                                          const ep8o_block* __restrict__ Xq, unsigned short* __restrict__ Y,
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
    ep8o_wrow wrow[1];
    wrow[0] = ep8o_wrow_of<true, PLANAR>(W, rbase + lr, M, K);

    const ep8o_block* xrow[NT];
    bool live[NT];
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        int slot = -1;
        if (i < ntv) slot = sorted_slot_index[(tile + i) * 16 + lr];
        live[i] = slot >= 0;
        xrow[i] = Xq + (live[i] ? slot / x_row_div : 0);
    }
    if (ntv == NT) {
        ep8od_body<PLANAR, NT, true>(wrow, xrow, live, Y, tile, ntv, rbase, M, K, (size_t)x_src_rows, lr, hi);
    } else {
        ep8od_body<PLANAR, NT, false>(wrow, xrow, live, Y, tile, ntv, rbase, M, K, (size_t)x_src_rows, lr, hi);
    }
}

#define EP8OR_ENTRY(NAME, PLANAR, NT)                                                                          \
    extern "C" __global__ __launch_bounds__(256) void NAME(                                                    \
        const unsigned long long* __restrict__ expert_weight_ptrs, const int* __restrict__ expert_tile_ids,    \
        const int* __restrict__ sorted_slot_index, const ep8o_block* __restrict__ Xq,                          \
        ep8o_block* __restrict__ Xdown, const float* __restrict__ signs1, const float* __restrict__ signs2,    \
        int M, int K, int x_row_div, int m_total, int x_src_rows, int n_experts, int L) {                      \
        ep8or_moe<PLANAR, NT>(expert_weight_ptrs, expert_tile_ids, sorted_slot_index, Xq, Xdown, signs1,       \
                              signs2, M, K, x_row_div, m_total, x_src_rows, n_experts, L);                     \
    }

#define EP8OD_ENTRY(NAME, PLANAR, NT)                                                                          \
    extern "C" __global__ __launch_bounds__(128) void NAME(                                                    \
        const unsigned long long* __restrict__ expert_weight_ptrs, const int* __restrict__ expert_tile_ids,    \
        const int* __restrict__ sorted_slot_index, const ep8o_block* __restrict__ Xq,                          \
        unsigned short* __restrict__ Y, int M, int K, int x_row_div, int m_total, int x_src_rows,              \
        int n_experts) {                                                                                       \
        ep8od_moe<PLANAR, NT>(expert_weight_ptrs, expert_tile_ids, sorted_slot_index, Xq, Y, M, K, x_row_div,  \
                              m_total, x_src_rows, n_experts);                                                 \
    }

EP8OR_ENTRY(qwen4_moe_ep_a8_opt_gate_up_rot_nt1, false, 1)
EP8OR_ENTRY(qwen4_moe_ep_a8_opt_gate_up_rot_nt2, false, 2)
EP8OR_ENTRY(qwen4_moe_ep_a8_opt_gate_up_rot_planar_nt1, true, 1)
EP8OR_ENTRY(qwen4_moe_ep_a8_opt_gate_up_rot_planar_nt2, true, 2)
EP8OD_ENTRY(qwen4_moe_ep_a8_opt_down_nt1, false, 1)
EP8OD_ENTRY(qwen4_moe_ep_a8_opt_down_nt2, false, 2)
EP8OD_ENTRY(qwen4_moe_ep_a8_opt_down_planar_nt1, true, 1)
EP8OD_ENTRY(qwen4_moe_ep_a8_opt_down_planar_nt2, true, 2)
