// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.
//
// High-throughput single-pass 3-tier mixed Gaussian Lloyd-Max NL2/NL3/NL4
// (`NL34` qt=72/73 & `NL234` qt=74/75) A8 grouped MoE WMMA kernels for gfx1201
// (`v_wmma_i32_16x16x16_iu8_w32_gfx12`).
//
// Each expert pointer in `expert_weight_ptrs[e]` is >=256-byte aligned with bits [1:0] tagging
// that expert's planar codec:
//   tag == 0 => NL3 (3.375 bpw, 48 code B / 128 weights, centroids ±{14,44,78,125})
//   tag == 1 => NL4 (4.375 bpw, 64 code B / 128 weights, centroids ±{6,18,31,44,58,75,96,127})
//   tag == 2 => NL2 (2.375 bpw, 32 code B / 128 weights, centroids ±{38,127})
//
// Performance & exactness architecture (0 VGPR spills, 0-ULP bit-exact to separate NL{2,3,4}):
//   1. Single-pass CTA-uniform tag dispatch (`readfirstlane`, 0 divergence, -160 launches/step).
//   2. Half-epoch (64-weight) coalesced 128-bit (`global_load_b128`) weight code loads and
//      64-bit (`global_load_b64`) activation loads issued upfront before the 4-step unrolled WMMA
//      loop (no scalar 2B/4B code loads or per-step `sched_barrier` stalls).
//   3. Exact F32 per-subgroup scale FMA matching `qwen4_moe_ep_a8_nl{2,3,4}.gfx12.hip` bit-for-bit
//      (0 ULP), using full-rate RDNA4 `v_fma_f32` instead of quarter-rate INT32 multiplies.
//
// The host concatenates `block_i8_128_quant.hip` (`HIPFIRE_BLOCK_I8_128_QUANT_NO_STANDALONE=1`) in front.

#include <hip/hip_runtime.h>
#include <stdint.h>

#if !defined(__gfx1201__) && defined(__HIP_DEVICE_COMPILE__)
#error "qwen4_moe_ep_a8_nl234.gfx12.hip is gfx1201-only"
#endif

static constexpr float EP8NL234_NL2_INV_NORM = 1.0f / (16.0f * 127.0f);
static constexpr float EP8NL234_NL3_INV_NORM = 1.0f / (16.0f * 125.0f);
static constexpr float EP8NL234_NL4_INV_NORM = 1.0f / (16.0f * 127.0f);

struct ep8nl234_block {
    float d;
    int s;
    signed char qs[128];
};

typedef int ep8nl234_i32x2 __attribute__((ext_vector_type(2)));
typedef int ep8nl234_i32x8 __attribute__((ext_vector_type(8)));
typedef unsigned ep8nl234_u32x2 __attribute__((ext_vector_type(2), aligned(4)));
typedef unsigned ep8nl234_u32x4 __attribute__((ext_vector_type(4), aligned(4)));

__device__ __forceinline__ float ep8nl234_f16(unsigned short b) {
    return (float)__builtin_bit_cast(_Float16, b);
}
__device__ __forceinline__ unsigned short ep8nl234_bf16_bits(float v) {
    const unsigned int u = __float_as_uint(v);
    if (!isfinite(v)) return (unsigned short)(u >> 16);
    return (unsigned short)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float ep8nl234_bf16_rt(float v) {
    if (!isfinite(v)) return v;
    const unsigned int u = __float_as_uint(v);
    return __uint_as_float((u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u);
}

struct ep8nl234_wrow {
    const unsigned char* c;
    const unsigned char* sub;
    const unsigned char* sup;
};

__device__ __forceinline__ ep8nl234_wrow ep8nl234_wrow_of(
    const unsigned char* W, int r, int M, int K, size_t code_bytes_per_128
) {
    const size_t nb = (size_t)(K >> 7);
    const size_t row_code_bytes = nb * code_bytes_per_128;
    const size_t row_sub_bytes  = nb * 4u;
    const size_t codes_plane = (size_t)M * row_code_bytes;
    const size_t sub_plane   = (size_t)M * row_sub_bytes;
    ep8nl234_wrow o;
    o.c   = W + (size_t)r * row_code_bytes;
    o.sub = W + codes_plane + (size_t)r * row_sub_bytes;
    o.sup = W + codes_plane + sub_plane + (size_t)r * nb * 2u;
    return o;
}

struct ep8nl234_ahalf {
    unsigned b[4];
};

struct ep8nl234_xhalf {
    ep8nl234_u32x2 w[4];
};

// Coalesced vectorized load of 64 weights (`half` in {0, 1}) of epoch `h`.
// Expert bases are >=256B aligned; per-row code strides are multiples of 48B/64B/32B.
template <int TAG>
__device__ __forceinline__ void ep8nl234_load_ahalf(
    ep8nl234_ahalf& o, const ep8nl234_wrow& r, int h, int half, int hi
) {
    if constexpr (TAG == 0) {
        // NL3: 24 B per 64 weights = 1 x b128 + 1 x b64
        const unsigned char* p = r.c + (size_t)h * 48u + (size_t)half * 24u;
        const ep8nl234_u32x4 v0 = *(const ep8nl234_u32x4*)(p);
        const ep8nl234_u32x2 v1 = *(const ep8nl234_u32x2*)(p + 16);
        if (hi == 0) {
            o.b[0] = v0.x;
            o.b[1] = (v0.y >> 16) | (v0.z << 16);
            o.b[2] = v0.w;
            o.b[3] = (v1.x >> 16) | (v1.y << 16);
        } else {
            o.b[0] = (v0.x >> 24) | (v0.y << 8);
            o.b[1] = v0.z >> 8;
            o.b[2] = (v0.w >> 24) | (v1.x << 8);
            o.b[3] = v1.y >> 8;
        }
    } else if constexpr (TAG == 1) {
        // NL4: 32 B per 64 weights = 2 x b128
        const unsigned char* p = r.c + (size_t)h * 64u + (size_t)half * 32u;
        const ep8nl234_u32x4 v0 = *(const ep8nl234_u32x4*)(p);
        const ep8nl234_u32x4 v1 = *(const ep8nl234_u32x4*)(p + 16);
        if (hi == 0) {
            o.b[0] = v0.x; o.b[1] = v0.z; o.b[2] = v1.x; o.b[3] = v1.z;
        } else {
            o.b[0] = v0.y; o.b[1] = v0.w; o.b[2] = v1.y; o.b[3] = v1.w;
        }
    } else {
        // NL2: 16 B per 64 weights = 1 x b128
        const unsigned char* p = r.c + (size_t)h * 32u + (size_t)half * 16u;
        const ep8nl234_u32x4 v0 = *(const ep8nl234_u32x4*)(p);
        const int sh = hi * 16;
        o.b[0] = (v0.x >> sh) & 0xFFFFu;
        o.b[1] = (v0.y >> sh) & 0xFFFFu;
        o.b[2] = (v0.z >> sh) & 0xFFFFu;
        o.b[3] = (v0.w >> sh) & 0xFFFFu;
    }
}

__device__ __forceinline__ void ep8nl234_load_xhalf(
    ep8nl234_xhalf& o, const signed char* x_qs, bool live, int half
) {
    if (live) {
        const signed char* p = x_qs + 64 * half;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            o.w[s] = *(const ep8nl234_u32x2*)(p + 16 * s);
        }
    } else {
#pragma unroll
        for (int s = 0; s < 4; ++s) o.w[s] = (ep8nl234_u32x2){0u, 0u};
    }
}

__device__ __forceinline__ ep8nl234_i32x2 ep8nl234_unpack8_nl2(unsigned pk16) {
    const unsigned ev = (pk16 & 0x3u)
                      | ((pk16 & 0x0030u) << 4)
                      | ((pk16 & 0x0300u) << 8)
                      | ((pk16 & 0x3000u) << 12);
    const unsigned p2 = pk16 >> 2;
    const unsigned od = (p2 & 0x3u)
                      | ((p2 & 0x0030u) << 4)
                      | ((p2 & 0x0300u) << 8)
                      | ((p2 & 0x3000u) << 12);
    ep8nl234_i32x2 r;
    r.x = (int)__builtin_amdgcn_perm(0u, 0x7F26DA81u, ev);
    r.y = (int)__builtin_amdgcn_perm(0u, 0x7F26DA81u, od);
    return r;
}

__device__ __forceinline__ ep8nl234_i32x2 ep8nl234_unpack8_nl3(unsigned bits24) {
    const unsigned ev = (bits24 & 0x7u)
                      | ((bits24 & 0x0001C0u) << 2)
                      | ((bits24 & 0x007000u) << 4)
                      | ((bits24 & 0x1C0000u) << 6);
    const unsigned b3 = bits24 >> 3;
    const unsigned od = (b3 & 0x7u)
                      | ((b3 & 0x0001C0u) << 2)
                      | ((b3 & 0x007000u) << 4)
                      | ((b3 & 0x1C0000u) << 6);
    ep8nl234_i32x2 r;
    r.x = (int)__builtin_amdgcn_perm(0x7D4E2C0Eu, 0xF2D4B283u, ev);
    r.y = (int)__builtin_amdgcn_perm(0x7D4E2C0Eu, 0xF2D4B283u, od);
    return r;
}

__device__ __forceinline__ int ep8nl234_lut4(unsigned x) {
    const unsigned mag  = x & 0x07070707u;
    const unsigned pos  = __builtin_amdgcn_perm(0x7F604B3Au, 0x2C1F1206u, mag);
    const unsigned neg  = __builtin_amdgcn_perm(0x81A0B5C6u, 0xD4E1EEFAu, mag);
    const unsigned mask = ((x & 0x08080808u) >> 3) * 0xFFu;
    return (int)((pos & ~mask) | (neg & mask));
}

__device__ __forceinline__ ep8nl234_i32x2 ep8nl234_unpack8_nl4(unsigned pk) {
    ep8nl234_i32x2 r;
    r.x = ep8nl234_lut4(pk & 0x0F0F0F0Fu);
    r.y = ep8nl234_lut4((pk >> 4) & 0x0F0F0F0Fu);
    return r;
}

template <int TAG, int NF, int NT, bool FULL>
__device__ __forceinline__ void ep8nl234_tag_loop(
    float (&sum)[NF][NT][8],
    const unsigned char* W, int rbase, int lr, int M, int K,
    const ep8nl234_block* const (&xrow)[NT], const bool (&live)[NT],
    size_t x_src_rows, int ntv, int hi
) {
    constexpr float INV_NORM =
        (TAG == 0) ? EP8NL234_NL3_INV_NORM :
        (TAG == 1) ? EP8NL234_NL4_INV_NORM : EP8NL234_NL2_INV_NORM;
    constexpr size_t CODE_BYTES = (TAG == 0) ? 48u : ((TAG == 1) ? 64u : 32u);

    ep8nl234_wrow wrow[NF];
    wrow[0] = ep8nl234_wrow_of(W, rbase + lr, M, K, CODE_BYTES);
    if constexpr (NF == 2) wrow[1] = ep8nl234_wrow_of(W, rbase + lr + (M >> 1), M, K, CODE_BYTES);

    const int epochs = K >> 7;
    for (int h = 0; h < epochs; ++h) {
        float x_d[NT];
        const signed char* x_qs[NT];
#pragma unroll
        for (int i = 0; i < NT; ++i) {
            if ((FULL || i < ntv) && live[i]) {
                const ep8nl234_block* b = xrow[i] + (size_t)h * x_src_rows;
                x_d[i]  = b->d;
                x_qs[i] = b->qs + 8 * hi;
            } else {
                x_d[i]  = 0.0f;
                x_qs[i] = nullptr;
            }
        }

        float a_sup[NF];
        unsigned a_sub[NF];
#pragma unroll
        for (int f = 0; f < NF; ++f) {
            a_sup[f] = ep8nl234_f16(*(const unsigned short*)(wrow[f].sup + 2 * h)) * INV_NORM;
            a_sub[f] = *(const unsigned int*)(wrow[f].sub + 4 * h);
        }

        // Process the 128-weight epoch in 2 x 64-weight halves (`half` unroll 1 keeps
        // vectorized 128-bit weight loads + unrolled 4-step WMMA with 0 VGPR spills).
#pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            ep8nl234_xhalf xh[NT];
#pragma unroll
            for (int i = 0; i < NT; ++i) {
                if (FULL || i < ntv) ep8nl234_load_xhalf(xh[i], x_qs[i], live[i], half);
            }
#pragma unroll
            for (int f = 0; f < NF; ++f) {
                ep8nl234_ahalf ah;
                ep8nl234_load_ahalf<TAG>(ah, wrow[f], h, half, hi);
                float sup[8];
                unsigned sub_h[8];
                const int sub_shift = half * 16;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    sup[j]   = __shfl(a_sup[f], 8 * hi + j, 32);
                    sub_h[j] = ((unsigned)__shfl((int)a_sub[f], 8 * hi + j, 32)) >> sub_shift;
                }
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    ep8nl234_i32x2 ax;
                    if constexpr (TAG == 0) {
                        ax = ep8nl234_unpack8_nl3(ah.b[s]);
                    } else if constexpr (TAG == 1) {
                        ax = ep8nl234_unpack8_nl4(ah.b[s]);
                    } else {
                        ax = ep8nl234_unpack8_nl2(ah.b[s]);
                    }
                    float sc_s[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        sc_s[j] = __fmul_rn(sup[j], (float)(((sub_h[j] >> (4 * s)) & 15u) + 1u));
                    }
#pragma unroll
                    for (int i = 0; i < NT; ++i) {
                        if (!FULL && i >= ntv) break;
                        const ep8nl234_i32x2 xv = {(int)xh[i].w[s].x, (int)xh[i].w[s].y};
                        const ep8nl234_i32x8 z = {0, 0, 0, 0, 0, 0, 0, 0};
                        const ep8nl234_i32x8 c =
                            __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, ax, true, xv, z, false);
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            sum[f][i][j] = __fmaf_rn(__fmul_rn(sc_s[j], x_d[i]), (float)c[j], sum[f][i][j]);
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    }
}

template <int NF, int NT, bool FULL>
__device__ __forceinline__ void ep8nl234_kloop_dispatch(
    float (&sum)[NF][NT][8],
    unsigned int tag,
    const unsigned char* W, int rbase, int lr, int M, int K,
    const ep8nl234_block* const (&xrow)[NT], const bool (&live)[NT],
    size_t x_src_rows, int ntv, int hi
) {
    if (tag == 0u) {
        ep8nl234_tag_loop<0, NF, NT, FULL>(sum, W, rbase, lr, M, K, xrow, live, x_src_rows, ntv, hi);
    } else if (tag == 1u) {
        ep8nl234_tag_loop<1, NF, NT, FULL>(sum, W, rbase, lr, M, K, xrow, live, x_src_rows, ntv, hi);
    } else {
        ep8nl234_tag_loop<2, NF, NT, FULL>(sum, W, rbase, lr, M, K, xrow, live, x_src_rows, ntv, hi);
    }
}

// ── Fused Gate/Up + SwiGLU + FWHT128 + A8 down-producer ──────────────────────────────────────

#define EP8NL234R_LD 136

template <int NT, bool FULL>
__device__ __forceinline__ void ep8nl234r_body(
    unsigned int tag, const unsigned char* W, int rbase, int M, int K,
    const ep8nl234_block* const (&xrow)[NT], const bool (&live)[NT],
    unsigned short* __restrict__ stage, int ntv, int wave,
    size_t x_src_rows, int lr, int hi
) {
    constexpr int NF = 2;
    float sum[NF][NT][8];
#pragma unroll
    for (int f = 0; f < NF; ++f)
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) sum[f][i][j] = 0.0f;

    ep8nl234_kloop_dispatch<NF, NT, FULL>(sum, tag, W, rbase, lr, M, K, xrow, live, x_src_rows, ntv, hi);

#pragma unroll
    for (int i = 0; i < NT; ++i) {
        if (!FULL && i >= ntv) break;
        if (!live[i]) continue;
        unsigned short o[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v = ep8nl234_bf16_rt(sum[0][i][j]);
            const float w = ep8nl234_bf16_rt(sum[1][i][j]);
            const float r = ep8nl234_bf16_rt((v / (1.0f + expf(-v))) * w);
            o[j] = ep8nl234_bf16_bits(r);
        }
        uint4 pk;
        pk.x = (unsigned)o[0] | ((unsigned)o[1] << 16);
        pk.y = (unsigned)o[2] | ((unsigned)o[3] << 16);
        pk.z = (unsigned)o[4] | ((unsigned)o[5] << 16);
        pk.w = (unsigned)o[6] | ((unsigned)o[7] << 16);
        *(uint4*)(stage + (i * 16 + lr) * EP8NL234R_LD + wave * 16 + 8 * hi) = pk;
    }
}

template <int NT>
__device__ __forceinline__ void ep8nl234r_moe(
    const unsigned long long* __restrict__ expert_weight_ptrs,
    const int* __restrict__ expert_tile_ids,
    const int* __restrict__ sorted_slot_index,
    const ep8nl234_block* __restrict__ Xq, ep8nl234_block* __restrict__ Xdown,
    const float* __restrict__ signs1, const float* __restrict__ signs2,
    int M, int K, int x_row_div, int m_total, int x_src_rows, int n_experts, int L
) {
    __shared__ __attribute__((aligned(16))) unsigned short stage[NT * 16 * EP8NL234R_LD];

    const int tile = blockIdx.y;
    if (tile * 16 >= m_total) return;
    const int e = __builtin_amdgcn_readfirstlane(expert_tile_ids[tile]);
    if (e < 0 || e >= n_experts) return;
    if ((tile % NT) != 0 && expert_tile_ids[tile - 1] == e) return;
    const int tiles_total = m_total >> 4;
    int ntv = 1;
    while (ntv < NT && ((tile + ntv) % NT) != 0 && tile + ntv < tiles_total &&
           expert_tile_ids[tile + ntv] == e)
        ++ntv;

    const unsigned long long raw_ptr = expert_weight_ptrs[e];
    const unsigned int tag = __builtin_amdgcn_readfirstlane((unsigned int)(raw_ptr & 3ULL));
    const unsigned char* W = (const unsigned char*)(raw_ptr & ~3ULL);

    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, lr = lane & 15, hi = lane >> 4;
    const int group = blockIdx.x;
    const int rbase = group * 128 + wave * 16;

    const ep8nl234_block* xrow[NT];
    bool live[NT];
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        int slot = -1;
        if (i < ntv) slot = sorted_slot_index[(tile + i) * 16 + lr];
        live[i] = slot >= 0;
        xrow[i] = Xq + (live[i] ? slot / x_row_div : 0);
    }
    if (ntv == NT) {
        ep8nl234r_body<NT, true>(tag, W, rbase, M, K, xrow, live, stage, ntv, wave, (size_t)x_src_rows, lr, hi);
    } else {
        ep8nl234r_body<NT, false>(tag, W, rbase, M, K, xrow, live, stage, ntv, wave, (size_t)x_src_rows, lr, hi);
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
        const uint2 raw = *(const uint2*)(stage + q * EP8NL234R_LD + d0);
        float v0 = __uint_as_float(raw.x << 16) * s1_0;
        float v1 = __uint_as_float(raw.x & 0xFFFF0000u) * s1_1;
        float v2 = __uint_as_float(raw.y << 16) * s1_2;
        float v3 = __uint_as_float(raw.y & 0xFFFF0000u) * s1_3;

        float t;
        t = v0; v0 = v0 + v1; v1 = t - v1;
        t = v2; v2 = v2 + v3; v3 = t - v3;
        t = v0; v0 = v0 + v2; v2 = t - v2;
        t = v1; v1 = v1 + v3; v3 = t - v3;

#define EP8NL234R_HBFLY(v, pat, str)                                                       \
    do {                                                                                   \
        float _p = __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (pat)));  \
        if (tid & (str)) (v) = _p - (v); else (v) = (v) + _p;                              \
    } while (0)
#define EP8NL234R_HBFLY4(pat, str)                                                         \
    EP8NL234R_HBFLY(v0, pat, str); EP8NL234R_HBFLY(v1, pat, str);                          \
    EP8NL234R_HBFLY(v2, pat, str); EP8NL234R_HBFLY(v3, pat, str)
        EP8NL234R_HBFLY4(0x041F, 1);
        EP8NL234R_HBFLY4(0x081F, 2);
        EP8NL234R_HBFLY4(0x101F, 4);
        EP8NL234R_HBFLY4(0x201F, 8);
        EP8NL234R_HBFLY4(0x401F, 16);
#undef EP8NL234R_HBFLY4
#undef EP8NL234R_HBFLY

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
__device__ __forceinline__ void ep8nl234_body(
    unsigned int tag, const unsigned char* W, int rbase,
    const ep8nl234_block* const (&xrow)[NT], const bool (&live)[NT],
    unsigned short* __restrict__ Y, int tile, int ntv,
    int M, int K, size_t x_src_rows, int lr, int hi
) {
    constexpr int NF = DOWN ? 1 : 2;
    float sum[NF][NT][8];
#pragma unroll
    for (int f = 0; f < NF; ++f)
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) sum[f][i][j] = 0.0f;

    ep8nl234_kloop_dispatch<NF, NT, FULL>(sum, tag, W, rbase, lr, M, K, xrow, live, x_src_rows, ntv, hi);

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
            for (int j = 0; j < 8; ++j) o[j] = ep8nl234_bf16_bits(sum[0][i][j]);
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float v = ep8nl234_bf16_rt(sum[0][i][j]);
                const float w = ep8nl234_bf16_rt(sum[NF - 1][i][j]);
                const float r = ep8nl234_bf16_rt((v / (1.0f + expf(-v))) * w);
                o[j] = ep8nl234_bf16_bits(r);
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
__device__ __forceinline__ void ep8nl234_moe(
    const unsigned long long* __restrict__ expert_weight_ptrs,
    const int* __restrict__ expert_tile_ids,
    const int* __restrict__ sorted_slot_index,
    const ep8nl234_block* __restrict__ Xq, unsigned short* __restrict__ Y,
    int M, int K, int x_row_div, int m_total, int x_src_rows, int n_experts
) {
    const int tile = blockIdx.y;
    if (tile * 16 >= m_total) return;
    const int e = __builtin_amdgcn_readfirstlane(expert_tile_ids[tile]);
    if (e < 0 || e >= n_experts) return;
    if ((tile % NT) != 0 && expert_tile_ids[tile - 1] == e) return;
    const int tiles_total = m_total >> 4;
    int ntv = 1;
    while (ntv < NT && ((tile + ntv) % NT) != 0 && tile + ntv < tiles_total &&
           expert_tile_ids[tile + ntv] == e)
        ++ntv;

    const unsigned long long raw_ptr = expert_weight_ptrs[e];
    const unsigned int tag = __builtin_amdgcn_readfirstlane((unsigned int)(raw_ptr & 3ULL));
    const unsigned char* W = (const unsigned char*)(raw_ptr & ~3ULL);

    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, lr = lane & 15, hi = lane >> 4;
    const int rbase = blockIdx.x * 64 + wave * 16;

    const ep8nl234_block* xrow[NT];
    bool live[NT];
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        int slot = -1;
        if (i < ntv) slot = sorted_slot_index[(tile + i) * 16 + lr];
        live[i] = slot >= 0;
        xrow[i] = Xq + (live[i] ? (DOWN ? slot : (slot / x_row_div)) : 0);
    }
    if (ntv == NT) {
        ep8nl234_body<DOWN, NT, true>(tag, W, rbase, xrow, live, Y, tile, ntv, M, K, (size_t)x_src_rows, lr, hi);
    } else {
        ep8nl234_body<DOWN, NT, false>(tag, W, rbase, xrow, live, Y, tile, ntv, M, K, (size_t)x_src_rows, lr, hi);
    }
}

#define EP8NL234_ROT_EXPORT(name, nt)                                                                       \
    __launch_bounds__(256, 1) extern "C" __global__ void name(                                              \
        const unsigned long long* __restrict__ expert_weight_ptrs,                                          \
        const int* __restrict__ expert_tile_ids, const int* __restrict__ sorted_slot_index,                 \
        const ep8nl234_block* __restrict__ Xq, ep8nl234_block* __restrict__ Xdown,                          \
        const float* __restrict__ signs1, const float* __restrict__ signs2, int M, int K, int x_row_div,    \
        int m_total, int x_src_rows, int n_experts, int L) {                                                \
        ep8nl234r_moe<nt>(expert_weight_ptrs, expert_tile_ids, sorted_slot_index, Xq, Xdown, signs1,        \
                          signs2, M, K, x_row_div, m_total, x_src_rows, n_experts, L);                      \
    }

#define EP8NL234_GEMM_EXPORT(name, down, nt)                                                                \
    __launch_bounds__(128, 2) extern "C" __global__ void name(                                              \
        const unsigned long long* __restrict__ expert_weight_ptrs,                                          \
        const int* __restrict__ expert_tile_ids, const int* __restrict__ sorted_slot_index,                 \
        const ep8nl234_block* __restrict__ Xq, unsigned short* __restrict__ Y, int M, int K, int x_row_div, \
        int m_total, int x_src_rows, int n_experts) {                                                       \
        ep8nl234_moe<down, nt>(expert_weight_ptrs, expert_tile_ids, sorted_slot_index, Xq, Y, M, K,         \
                               x_row_div, m_total, x_src_rows, n_experts);                                  \
    }

EP8NL234_ROT_EXPORT(qwen4_moe_ep_a8_nl234_gate_up_rot_nt1, 1)
EP8NL234_ROT_EXPORT(qwen4_moe_ep_a8_nl234_gate_up_rot_nt2, 2)
EP8NL234_GEMM_EXPORT(qwen4_moe_ep_a8_nl234_gate_up_nt1, false, 1)
EP8NL234_GEMM_EXPORT(qwen4_moe_ep_a8_nl234_gate_up_nt2, false, 2)
EP8NL234_GEMM_EXPORT(qwen4_moe_ep_a8_nl234_down_nt1, true, 1)
EP8NL234_GEMM_EXPORT(qwen4_moe_ep_a8_nl234_down_nt2, true, 2)
