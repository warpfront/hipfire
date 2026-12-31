// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.
//
// 4.375 bpw non-linear Gaussian Lloyd-Max 4-bit G=16 (`NL4G256` qt=70 / `NL4G128` qt=71)
// A8 grouped MoE WMMA kernels for gfx1201 (`v_wmma_i32_16x16x16_iu8_w32_gfx12`).
//
// Planar layout ([M, K], K % 128 == 0, nb = K / 128):
//   Plane 1: [codes:     M * nb * 64 B]  (nibble-pair u32 per 8 weights, sign-magnitude NL4)
//   Plane 2: [sub_u4:    M * nb *  4 B]  (8 x u4 sub-scales per 128 weights, G=16, (nib+1)/16)
//   Plane 3: [super_f16: M * nb *  2 B]  (1 x f16 super-scale per 128 weights)
//
// Each WMMA K-step `s in 0..7` multiplies contiguous weights `[16*s .. 16*s+15]`
// (`hi=0` loads even dwords `2*s`, `hi=1` loads odd dwords `2*s+1`), unpacking 4-bit
// sign-magnitude codes to exact int8 Lloyd-Max centroids `±{6,18,31,44,58,75,96,127}`
// via two 1-cycle `__builtin_amdgcn_perm` instructions + byte-mask blend.
//
// The host concatenates `block_i8_128_quant.hip` (`HIPFIRE_BLOCK_I8_128_QUANT_NO_STANDALONE=1`) in front.

#include <hip/hip_runtime.h>
#include <stdint.h>

#if !defined(__gfx1201__) && defined(__HIP_DEVICE_COMPILE__)
#error "qwen4_moe_ep_a8_nl4.gfx12.hip is gfx1201-only"
#endif

static constexpr float EP8NL4_INV_NORM = 1.0f / (16.0f * 127.0f);

struct ep8nl4_block {
    float d;
    int s;
    signed char qs[128];
};

typedef int ep8nl4_i32x2 __attribute__((ext_vector_type(2)));
typedef int ep8nl4_i32x8 __attribute__((ext_vector_type(8)));
typedef unsigned ep8nl4_u32x2 __attribute__((ext_vector_type(2), aligned(4)));

__device__ __forceinline__ float ep8nl4_f16(unsigned short b) {
    return (float)__builtin_bit_cast(_Float16, b);
}
__device__ __forceinline__ unsigned short ep8nl4_bf16_bits(float v) {
    const unsigned int u = __float_as_uint(v);
    if (!isfinite(v)) return (unsigned short)(u >> 16);
    return (unsigned short)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float ep8nl4_bf16_rt(float v) {
    if (!isfinite(v)) return v;
    const unsigned int u = __float_as_uint(v);
    return __uint_as_float((u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u);
}

struct ep8nl4_wrow {
    const unsigned char* c;
    const unsigned char* sub;
    const unsigned char* sup;
};

__device__ __forceinline__ ep8nl4_wrow ep8nl4_wrow_of(const unsigned char* W, int r, int M, int K) {
    const size_t nb = (size_t)(K >> 7);
    const size_t row_code_bytes = nb * 64u;
    const size_t row_sub_bytes  = nb * 4u;
    const size_t codes_plane = (size_t)M * row_code_bytes;
    const size_t sub_plane   = (size_t)M * row_sub_bytes;
    ep8nl4_wrow o;
    o.c   = W + (size_t)r * row_code_bytes;
    o.sub = W + codes_plane + (size_t)r * row_sub_bytes;
    o.sup = W + codes_plane + sub_plane + (size_t)r * nb * 2u;
    return o;
}

// Map 4 bytes of 4-bit sign-magnitude NL4 codes to signed int8 Lloyd-Max centroids:
//   0..7  -> {+6, +18, +31, +44, +58, +75, +96, +127}
//   8..15 -> {-6, -18, -31, -44, -58, -75, -96, -127}
__device__ __forceinline__ int ep8nl4_lut4(unsigned x) {
    const unsigned mag  = x & 0x07070707u;
    const unsigned pos  = __builtin_amdgcn_perm(0x7F604B3Au, 0x2C1F1206u, mag);
    const unsigned neg  = __builtin_amdgcn_perm(0x81A0B5C6u, 0xD4E1EEFAu, mag);
    const unsigned mask = ((x & 0x08080808u) >> 3) * 0xFFu;
    return (int)((pos & ~mask) | (neg & mask));
}

__device__ __forceinline__ ep8nl4_i32x2 ep8nl4_unpack8(unsigned pk) {
    ep8nl4_i32x2 r;
    r.x = ep8nl4_lut4(pk & 0x0F0F0F0Fu);
    r.y = ep8nl4_lut4((pk >> 4) & 0x0F0F0F0Fu);
    return r;
}

// Stream 16-weight K-tiles `s in 0..7` one at a time (`s`-outer, `f`-inner):
// loads each `x[i]` 8-byte chunk ONCE into 2 VGPRs and reuses it across both gate (`f=0`)
// and up (`f=1`), eliminating the 32-VGPR `xop.w[8]` + 16-VGPR `aop.w[8]` live ranges so
// ALL 6 NL4 A8 kernels compile with 0 spills (`private_segment_fixed_size = 0`).
template <int NF, int NT, bool FULL>
__device__ __forceinline__ void ep8nl4_epoch_stream(float (&sum)[NF][NT][8],
                                                    const ep8nl4_wrow (&wrow)[NF],
                                                    const ep8nl4_block* const (&xrow)[NT],
                                                    const bool (&live)[NT],
                                                    int h, size_t x_src_rows, int ntv, int hi) {
    float a_sup[NF];
    unsigned a_sub[NF];
    const unsigned int* a_c[NF];
#pragma unroll
    for (int f = 0; f < NF; ++f) {
        a_sup[f] = ep8nl4_f16(*(const unsigned short*)(wrow[f].sup + 2 * h)) * EP8NL4_INV_NORM;
        a_sub[f] = *(const unsigned int*)(wrow[f].sub + 4 * h);
        a_c[f]   = (const unsigned int*)(wrow[f].c + (size_t)h * 64u) + hi;
    }

    float x_d[NT];
    const signed char* x_qs[NT];
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        if ((FULL || i < ntv) && live[i]) {
            const ep8nl4_block* b = xrow[i] + (size_t)h * x_src_rows;
            x_d[i]  = b->d;
            x_qs[i] = b->qs + 8 * hi;
        } else {
            x_d[i]  = 0.0f;
            x_qs[i] = nullptr;
        }
    }

#pragma unroll 1
    for (int s = 0; s < 8; ++s) {
        ep8nl4_i32x2 xv[NT];
#pragma unroll
        for (int i = 0; i < NT; ++i) {
            if ((FULL || i < ntv) && live[i]) {
                const ep8nl4_u32x2 u = *(const ep8nl4_u32x2*)(x_qs[i] + 16 * s);
                xv[i] = {(int)u.x, (int)u.y};
            } else {
                xv[i] = {0, 0};
            }
        }
#pragma unroll
        for (int f = 0; f < NF; ++f) {
            const ep8nl4_i32x2 ax = ep8nl4_unpack8(a_c[f][2 * s]);
            float sc_s[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float sup_j = __shfl(a_sup[f], 8 * hi + j, 32);
                const unsigned sub_j = (unsigned)__shfl((int)a_sub[f], 8 * hi + j, 32);
                sc_s[j] = __fmul_rn(sup_j, (float)(((sub_j >> (4 * s)) & 15u) + 1u));
            }
#pragma unroll
            for (int i = 0; i < NT; ++i) {
                if (!FULL && i >= ntv) break;
                const ep8nl4_i32x8 z = {0, 0, 0, 0, 0, 0, 0, 0};
                const ep8nl4_i32x8 c =
                    __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, ax, true, xv[i], z, false);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    sum[f][i][j] = __fmaf_rn(__fmul_rn(sc_s[j], x_d[i]), (float)c[j], sum[f][i][j]);
                }
            }
        }
        __builtin_amdgcn_sched_barrier(0);
    }
}

// ── Fused Gate/Up + SwiGLU + FWHT128 + A8 down-producer ──────────────────────────────────────

#define EP8NL4R_LD 136

template <int NT, bool FULL>
__device__ __forceinline__ void ep8nl4r_body(const ep8nl4_wrow (&wrow)[2],
                                             const ep8nl4_block* const (&xrow)[NT], const bool (&live)[NT],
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
        ep8nl4_epoch_stream<NF, NT, FULL>(sum, wrow, xrow, live, h, x_src_rows, ntv, hi);
    }

#pragma unroll
    for (int i = 0; i < NT; ++i) {
        if (!FULL && i >= ntv) break;
        if (!live[i]) continue;
        unsigned short o[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v = ep8nl4_bf16_rt(sum[0][i][j]);
            const float w = ep8nl4_bf16_rt(sum[1][i][j]);
            const float r = ep8nl4_bf16_rt((v / (1.0f + expf(-v))) * w);
            o[j] = ep8nl4_bf16_bits(r);
        }
        uint4 pk;
        pk.x = (unsigned)o[0] | ((unsigned)o[1] << 16);
        pk.y = (unsigned)o[2] | ((unsigned)o[3] << 16);
        pk.z = (unsigned)o[4] | ((unsigned)o[5] << 16);
        pk.w = (unsigned)o[6] | ((unsigned)o[7] << 16);
        *(uint4*)(stage + (i * 16 + lr) * EP8NL4R_LD + wave * 16 + 8 * hi) = pk;
    }
}

template <int NT, int TAG_FILTER = -1>
__device__ __forceinline__ void ep8nl4r_moe(const unsigned long long* __restrict__ expert_weight_ptrs,
                                            const int* __restrict__ expert_tile_ids,
                                            const int* __restrict__ sorted_slot_index,
                                            const ep8nl4_block* __restrict__ Xq, ep8nl4_block* __restrict__ Xdown,
                                            const float* __restrict__ signs1, const float* __restrict__ signs2,
                                            int M, int K, int x_row_div, int m_total, int x_src_rows,
                                            int n_experts, int L) {
    __shared__ __attribute__((aligned(16))) unsigned short stage[NT * 16 * EP8NL4R_LD];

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
    ep8nl4_wrow wrow[2];
    wrow[0] = ep8nl4_wrow_of(W, rbase + lr, M, K);
    wrow[1] = ep8nl4_wrow_of(W, rbase + lr + (M >> 1), M, K);

    const ep8nl4_block* xrow[NT];
    bool live[NT];
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        int slot = -1;
        if (i < ntv) slot = sorted_slot_index[(tile + i) * 16 + lr];
        live[i] = slot >= 0;
        xrow[i] = Xq + (live[i] ? slot / x_row_div : 0);
    }
    ep8nl4r_body<NT, false>(wrow, xrow, live, stage, ntv, wave, K, (size_t)x_src_rows, lr, hi);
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
        const uint2 raw = *(const uint2*)(stage + q * EP8NL4R_LD + d0);
        float v0 = __uint_as_float(raw.x << 16) * s1_0;
        float v1 = __uint_as_float(raw.x & 0xFFFF0000u) * s1_1;
        float v2 = __uint_as_float(raw.y << 16) * s1_2;
        float v3 = __uint_as_float(raw.y & 0xFFFF0000u) * s1_3;

        float t;
        t = v0; v0 = v0 + v1; v1 = t - v1;
        t = v2; v2 = v2 + v3; v3 = t - v3;
        t = v0; v0 = v0 + v2; v2 = t - v2;
        t = v1; v1 = v1 + v3; v3 = t - v3;

#define EP8NL4R_HBFLY(v, pat, str)                                                         \
    do {                                                                                   \
        float _p = __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (pat)));  \
        if (tid & (str)) (v) = _p - (v); else (v) = (v) + _p;                              \
    } while (0)
#define EP8NL4R_HBFLY4(pat, str)                                                           \
    EP8NL4R_HBFLY(v0, pat, str); EP8NL4R_HBFLY(v1, pat, str);                              \
    EP8NL4R_HBFLY(v2, pat, str); EP8NL4R_HBFLY(v3, pat, str)
        EP8NL4R_HBFLY4(0x041F, 1);
        EP8NL4R_HBFLY4(0x081F, 2);
        EP8NL4R_HBFLY4(0x101F, 4);
        EP8NL4R_HBFLY4(0x201F, 8);
        EP8NL4R_HBFLY4(0x401F, 16);
#undef EP8NL4R_HBFLY4
#undef EP8NL4R_HBFLY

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
__device__ __forceinline__ void ep8nl4_body(const ep8nl4_wrow (&wrow)[DOWN ? 1 : 2],
                                            const ep8nl4_block* const (&xrow)[NT], const bool (&live)[NT],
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
        ep8nl4_epoch_stream<NF, NT, FULL>(sum, wrow, xrow, live, h, x_src_rows, ntv, hi);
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
            for (int j = 0; j < 8; ++j) o[j] = ep8nl4_bf16_bits(sum[0][i][j]);
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float v = ep8nl4_bf16_rt(sum[0][i][j]);
                const float w = ep8nl4_bf16_rt(sum[NF - 1][i][j]);
                const float r = ep8nl4_bf16_rt((v / (1.0f + expf(-v))) * w);
                o[j] = ep8nl4_bf16_bits(r);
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
__device__ __forceinline__ void ep8nl4_moe(const unsigned long long* __restrict__ expert_weight_ptrs,
                                           const int* __restrict__ expert_tile_ids,
                                           const int* __restrict__ sorted_slot_index,
                                           const ep8nl4_block* __restrict__ Xq, unsigned short* __restrict__ Y,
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
    ep8nl4_wrow wrow[DOWN ? 1 : 2];
    wrow[0] = ep8nl4_wrow_of(W, rbase + lr, M, K);
    if constexpr (!DOWN) wrow[1] = ep8nl4_wrow_of(W, rbase + lr + (M >> 1), M, K);

    const ep8nl4_block* xrow[NT];
    bool live[NT];
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        int slot = -1;
        if (i < ntv) slot = sorted_slot_index[(tile + i) * 16 + lr];
        live[i] = slot >= 0;
        xrow[i] = Xq + (live[i] ? (DOWN ? slot : (slot / x_row_div)) : 0);
    }
    if (ntv == NT) {
        ep8nl4_body<DOWN, NT, true>(wrow, xrow, live, Y, tile, ntv, rbase, M, K, (size_t)x_src_rows, lr, hi);
    } else {
        ep8nl4_body<DOWN, NT, false>(wrow, xrow, live, Y, tile, ntv, rbase, M, K, (size_t)x_src_rows, lr, hi);
    }
}

#define EP8NL4_ROT_EXPORT(name, nt, tagf)                                                                   \
    __launch_bounds__(256, 2) extern "C" __global__ void name(                                              \
        const unsigned long long* __restrict__ expert_weight_ptrs,                                          \
        const int* __restrict__ expert_tile_ids, const int* __restrict__ sorted_slot_index,                 \
        const ep8nl4_block* __restrict__ Xq, ep8nl4_block* __restrict__ Xdown,                              \
        const float* __restrict__ signs1, const float* __restrict__ signs2, int M, int K, int x_row_div,    \
        int m_total, int x_src_rows, int n_experts, int L) {                                                \
        ep8nl4r_moe<nt, tagf>(expert_weight_ptrs, expert_tile_ids, sorted_slot_index, Xq, Xdown, signs1,    \
                              signs2, M, K, x_row_div, m_total, x_src_rows, n_experts, L);                  \
    }

#define EP8NL4_GEMM_EXPORT(name, down, nt, tagf)                                                            \
    __launch_bounds__(128, 2) extern "C" __global__ void name(                                              \
        const unsigned long long* __restrict__ expert_weight_ptrs,                                          \
        const int* __restrict__ expert_tile_ids, const int* __restrict__ sorted_slot_index,                 \
        const ep8nl4_block* __restrict__ Xq, unsigned short* __restrict__ Y, int M, int K, int x_row_div,   \
        int m_total, int x_src_rows, int n_experts) {                                                       \
        ep8nl4_moe<down, nt, tagf>(expert_weight_ptrs, expert_tile_ids, sorted_slot_index, Xq, Y, M, K,     \
                                   x_row_div, m_total, x_src_rows, n_experts);                              \
    }

EP8NL4_ROT_EXPORT(qwen4_moe_ep_a8_nl4_gate_up_rot_nt1, 1, -1)
EP8NL4_ROT_EXPORT(qwen4_moe_ep_a8_nl4_gate_up_rot_nt2, 2, -1)
EP8NL4_GEMM_EXPORT(qwen4_moe_ep_a8_nl4_gate_up_nt1, false, 1, -1)
EP8NL4_GEMM_EXPORT(qwen4_moe_ep_a8_nl4_gate_up_nt2, false, 2, -1)
EP8NL4_GEMM_EXPORT(qwen4_moe_ep_a8_nl4_down_nt1, true, 1, -1)
EP8NL4_GEMM_EXPORT(qwen4_moe_ep_a8_nl4_down_nt2, true, 2, -1)

// Per-expert mixed NL34 hot pass (processes only experts with bit-0 == 1, i.e., NL4):
EP8NL4_ROT_EXPORT(qwen4_moe_ep_a8_nl34_hot_gate_up_rot_nt1, 1, 1)
EP8NL4_ROT_EXPORT(qwen4_moe_ep_a8_nl34_hot_gate_up_rot_nt2, 2, 1)
EP8NL4_GEMM_EXPORT(qwen4_moe_ep_a8_nl34_hot_gate_up_nt1, false, 1, 1)
EP8NL4_GEMM_EXPORT(qwen4_moe_ep_a8_nl34_hot_gate_up_nt2, false, 2, 1)
EP8NL4_GEMM_EXPORT(qwen4_moe_ep_a8_nl34_hot_down_nt1, true, 1, 1)
EP8NL4_GEMM_EXPORT(qwen4_moe_ep_a8_nl34_hot_down_nt2, true, 2, 1)
