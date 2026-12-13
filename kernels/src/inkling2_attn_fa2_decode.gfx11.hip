// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.
//
// Inkling-2 singleton decode attention, split-KV FA2, gfx11 wave32
// (gfx1100 / gfx1151). The gfx11 twin of the gfx1201 partial + merge family in
// `inkling2_attention.rs` (`inkling2_attn_fa2_{partial,partial_relb,
// partial_pos,merge,merge_pos}_gfx1201`): same operands, split geometry
// (grid (n_splits, 8), block 128, KT64 tiles, wave w owns KT16 subtile w),
// score contract, hi/lo f16 Q and P, LSE + normalized-O split records and
// stable max-LSE merge. Only the WMMA fragment law differs (see
// `inkling2_attn_fa2_prefill.gfx11.hip` for the full derivation):
//
//   * A/B operands are `half16`, replicated across lane halves; C rows are
//     `2*j + kg` in accumulator `j` of lane `16*kg + ml`.
//   * K fragment row `m` holds key `pi(m)` of the 16-key subtile and V
//     fragment row `m` holds channel `pi(m)` of the 16-channel chunk, with
//     `pi(m) = 8*(m&1) + (m>>1)`; then lane `(ml, kg)` owns keys `8*kg + j` and
//     output channels `dc*16 + 8*kg + j`, exactly as the gfx12 lane does, so
//     bias indexing, masking, the split records and the epilogue are the
//     gfx12 expressions unchanged.
//   * The P operand carries all 16 keys in every lane: own 8 hi/lo
//     probabilities plus the partner half-wave's (v_permlanex16), ordered
//     `[keys 0..7 | keys 8..15]`.
//
// Built with INK_FA2_RELB the biased score is computed in place from the rel
// row, rel table, sink and distances (module `inkling2_attention_fa2_relb_gfx11`);
// with INK_FA2_POS (implies INK_FA2_RELB) from the device position alone
// (module `inkling2_attention_fa2_pos_gfx11`).
#include <hip/hip_runtime.h>

#define IH 24
#define IKV 8
#define ID 128
#define IGQA 3

typedef _Float16 __attribute__((ext_vector_type(16))) half16_t;
typedef _Float16 __attribute__((ext_vector_type(8))) half8_t;
typedef float __attribute__((ext_vector_type(8))) float8_t;
typedef unsigned __attribute__((ext_vector_type(4))) u4_t;
typedef unsigned __attribute__((ext_vector_type(8))) u8_t;

struct KvPlanes {
    const unsigned short* p[8];
};

// LDS fragment planes (half16 units), KT64 tile:
//   K [0,512):    Kfrag(sub,dc,ml)[e] = K[key = sub*16 + pi(ml)][dim = dc*16 + e]
//   V [512,1024): Vfrag(sub,dc,ml)[e] = V[key = sub*16 + e][dim = dc*16 + pi(ml)]
__device__ __forceinline__ int ik_inv(int r)
{
    return 2 * (r & 7) + (r >> 3);
}
__device__ __forceinline__ int ik_kfrag(int sub, int dc, int ml)
{
    return (dc * 4 + sub) * 16 + ml;
}
__device__ __forceinline__ int ik_vfrag(int sub, int dc, int ml)
{
    return (sub * 8 + dc) * 16 + ml;
}

// This lane's 8 probabilities (keys 8*kg + j) widened to the 16-key B operand
// `[keys 0..7 | keys 8..15]`, identical in both lane halves.
__device__ __forceinline__ half16_t ik_p16(half8_t own, int kg)
{
    const u4_t o = __builtin_bit_cast(u4_t, own);
    u4_t t;
#pragma unroll
    for (int m = 0; m < 4; ++m)
        t[m] = __builtin_amdgcn_permlanex16(o[m], o[m], 0x76543210u, 0xfedcba98u, false, false);
    const u4_t lo = kg ? t : o;
    const u4_t hi = kg ? o : t;
    const u8_t r = {lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]};
    return __builtin_bit_cast(half16_t, r);
}

// With INK_KV_Q8 the K/V planes are the shared Q8_0 bytes (`[rows][8][4][34]`,
// f16 scale + 32 int8 per block) and `KvPlanes.p[h]` is `plane_base + h * 136`;
// kernel symbols gain a `_q8` suffix (module-global symbol namespace) and the
// merge kernels are not emitted (the F16 module's merge is reused).
#ifdef INK_KV_Q8
#define INK_SYM(n) n##_q8
#else
#define INK_SYM(n) n
#endif

// Eight consecutive channels `c*8 .. c*8+7` of row `slot`, as halves.
__device__ __forceinline__ half8_t ink_kv_load8(const unsigned short* plane, int slot, int c)
{
#ifdef INK_KV_Q8
    const unsigned char* rb = (const unsigned char*)plane + (size_t)slot * 1088 + (size_t)(c >> 2) * 34;
    const unsigned short sbits = (unsigned short)((unsigned)rb[0] | ((unsigned)rb[1] << 8));
    const float sc = (float)__builtin_bit_cast(_Float16, sbits);
    const signed char* qv = (const signed char*)(rb + 2 + (c & 3) * 8);
    half8_t r;
#pragma unroll
    for (int i = 0; i < 8; ++i)
        r[i] = (_Float16)(sc * (float)qv[i]);
    return r;
#else
    return *(const half8_t*)(plane + (size_t)slot * ID + (size_t)c * 8);
#endif
}

#ifdef INK_FA2_RELB
// `inkling2_rel_bias_gather_f32`'s element (h, key) at distance `d0`.
__device__ __forceinline__ float ink_fa2_relb(
    const float* __restrict__ rrow, const float* __restrict__ table, float sk,
    int d0, int n_rel, int n_extent)
{
    float v = 0.0f;
    if (d0 >= 0 && d0 < n_extent) {
        for (int r = 0; r < n_rel; ++r) {
            v += table[r * n_extent + d0] * rrow[r];
        }
    }
    return v - sk;
}
#endif

#ifdef INK_FA2_POS
// `inkling2_attn_fa2_splits` with `inkling2_attn_fa2_long_splits`
// (rdna-compute/src/inkling2_attention.rs); the two MUST stay identical.
#if defined(__gfx1100__) || defined(__gfx1151__)
#define INK_FA2_LONG_SPLITS 32
#else
#define INK_FA2_LONG_SPLITS 8
#endif
__device__ __forceinline__ int ink_fa2_splits(int n)
{
    return n <= 128 ? 2 : n <= 192 ? 4 : n <= 2048 ? 8 : n <= 4096 ? 16
         : n <= 8192 ? 8 : INK_FA2_LONG_SPLITS;
}
#endif

// Grid (n_splits, 8), block 128 (four wave32s; every wave fills, wave w owns
// KT16 subtile w of each KT64 tile).
#if defined(INK_FA2_POS)
// Device-position variant: no slot/dist maps, no host live length. Grid
// (split_cap, 8); splits at or past the device split count return before any
// LDS use.
extern "C" __global__ __launch_bounds__(128, 1) void INK_SYM(inkling2_attn_fa2_partial_pos_gfx11)(
    const float* __restrict__ q,
    KvPlanes kp,
    KvPlanes vp,
    const float* __restrict__ rel,
    const float* __restrict__ table,
    const float* __restrict__ sink,
    const unsigned* __restrict__ pos,
    float* __restrict__ lse,
    float* __restrict__ oacc,
    int ring,
    int n_rel,
    int n_extent,
    float inv_sqrt_d)
#elif defined(INK_FA2_RELB)
extern "C" __global__ __launch_bounds__(128, 1) void INK_SYM(inkling2_attn_fa2_partial_relb_gfx11)(
    const float* __restrict__ q,
    KvPlanes kp,
    KvPlanes vp,
    const float* __restrict__ rel,
    const float* __restrict__ table,
    const float* __restrict__ sink,
    const int* __restrict__ dists,
    int n_rel,
    int n_extent,
    const int* __restrict__ slots,
    float* __restrict__ lse,
    float* __restrict__ oacc,
    int n_kv,
    int n_splits,
    float inv_sqrt_d)
#else
extern "C" __global__ __launch_bounds__(128, 1) void INK_SYM(inkling2_attn_fa2_partial_gfx11)(
    const float* __restrict__ q,
    KvPlanes kp,
    KvPlanes vp,
    const float* __restrict__ bias,
    const int* __restrict__ slots,
    float* __restrict__ lse,
    float* __restrict__ oacc,
    int n_kv,
    int n_splits,
    float inv_sqrt_d)
#endif
{
#ifdef INK_FA2_POS
    // Logical window of the device position: oldest key `win0`, `n_kv` keys.
    const int pos_v = (int)(*pos);
    const int n_kv = min(pos_v + 1, ring);
    const int win0 = pos_v + 1 - n_kv;
    const int n_splits = ink_fa2_splits(n_kv);
#endif
    const int split = (int)blockIdx.x;
    const int kv_h = (int)blockIdx.y;
    if (split >= n_splits || kv_h >= IKV)
        return;
    const int tid = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int ml = lane & 15;
    const int kg = lane >> 4;

    __shared__ half16_t KV16[1024];        // K frags [0,512), V frags [512,1024)
    __shared__ float red_m[4][IGQA];
    __shared__ float red_l[4][IGQA];
    _Float16* V16 = (_Float16*)(KV16 + 512);

    const unsigned short* kb = kp.p[kv_h];
    const unsigned short* vb = vp.p[kv_h];

    const bool live = ml < IGQA;
    const int h = IGQA * kv_h + (live ? ml : 0);
#ifdef INK_FA2_RELB
    // The tile's biased scores of the three live heads, computed once by the
    // whole block (64 keys x 3 heads) during the K/V fill.
    __shared__ float relb[IGQA][64];
#else
    const float* brow = bias + (size_t)h * (size_t)n_kv;
#endif

    half16_t qhi[8];
    half16_t qlo[8];
#pragma unroll
    for (int dc = 0; dc < 8; ++dc) {
        half16_t f = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        half16_t g = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        if (live) {
            const float* qr = q + (size_t)h * ID + dc * 16;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                f[j] = (_Float16)qr[j];
                g[j] = (_Float16)(qr[j] - (float)f[j]);
            }
        }
        qhi[dc] = f;
        qlo[dc] = g;
    }

    const int tiles_total = (n_kv + 63) / 64;
    const int per = (tiles_total + n_splits - 1) / n_splits;
    const int t_begin = split * per;
    const int t_end = min(t_begin + per, tiles_total);
    const int key_end = min(n_kv, t_end * 64);

    float8_t Ofr[8];
#pragma unroll
    for (int dc = 0; dc < 8; ++dc)
        Ofr[dc] = (float8_t){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m_old = -INFINITY;
    float l_val = 0.0f;

    for (int tile = t_begin; tile < t_end; ++tile) {
        const int kt = tile * 64;
#pragma unroll 2
        for (int t = 0; t < 8; ++t) {
            const int idx = tid + t * 128;
            const int k = idx >> 4;
            const int c = idx & 15;
            const int gk = kt + k;
            half8_t kv = {0, 0, 0, 0, 0, 0, 0, 0};
            half8_t vv = {0, 0, 0, 0, 0, 0, 0, 0};
            if (gk < key_end) {
#ifdef INK_FA2_POS
                const int slot = (int)((unsigned)(win0 + gk) % (unsigned)ring);
#else
                const int slot = slots[gk];
#endif
                kv = ink_kv_load8(kb, slot, c);
                vv = ink_kv_load8(vb, slot, c);
            }
            const int sub = k >> 4;
            ((half8_t*)(KV16 + ik_kfrag(sub, c >> 1, ik_inv(k & 15))))[c & 1] = kv;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = c * 8 + i;
                V16[ik_vfrag(sub, d >> 4, ik_inv(d & 15)) * 16 + (k & 15)] = vv[i];
            }
        }
#ifdef INK_FA2_RELB
        for (int idx = tid; idx < IGQA * 64; idx += 128) {
            const int hh = idx >> 6;
            const int kk = idx & 63;
            const int hq = IGQA * kv_h + hh;
#ifdef INK_FA2_POS
            if (kt + kk < key_end)
                relb[hh][kk] = ink_fa2_relb(rel + (size_t)hq * (size_t)n_rel, table, sink[hq],
                                            n_kv - 1 - (kt + kk), n_rel, n_extent);
#else
            if (kt + kk < key_end)
                relb[hh][kk] = ink_fa2_relb(rel + (size_t)hq * (size_t)n_rel, table, sink[hq],
                                            dists[kt + kk], n_rel, n_extent);
#endif
        }
#endif
        __syncthreads();

        const int ks = kt + wave * 16;
        if (ks < key_end) {
            float8_t sacc = (float8_t){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                const half16_t kf = KV16[ik_kfrag(wave, dc, ml)];
                sacc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf, qhi[dc], sacc);
                sacc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf, qlo[dc], sacc);
            }
            float mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int key = ks + 8 * kg + j;
#ifdef INK_FA2_RELB
                const float x = (live && key < key_end)
                    ? sacc[j] * inv_sqrt_d + relb[ml][key - kt]
                    : -INFINITY;
#else
                const float x = (live && key < key_end)
                    ? sacc[j] * inv_sqrt_d + brow[key]
                    : -INFINITY;
#endif
                sacc[j] = x;
                mx = fmaxf(mx, x);
            }
            mx = fmaxf(mx, __shfl_xor(mx, 16, 32));
            const float m_new = fmaxf(m_old, mx);
            const float alpha = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
            m_old = m_new;
            const float origin = (m_new == -INFINITY) ? 0.0f : m_new;
            half8_t phi, plo;
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float e = expf(sacc[j] - origin);
                phi[j] = (_Float16)e;
                plo[j] = (_Float16)(e - (float)phi[j]);
                sum += e;
            }
            sum += __shfl_xor(sum, 16, 32);
            l_val = l_val * alpha + sum;
            const half16_t p_hi = ik_p16(phi, kg);
            const half16_t p_lo = ik_p16(plo, kg);
#pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                const half16_t vf = KV16[512 + ik_vfrag(wave, dc, ml)];
                Ofr[dc] *= alpha;
                Ofr[dc] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vf, p_hi, Ofr[dc]);
                Ofr[dc] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vf, p_lo, Ofr[dc]);
            }
        }
        __syncthreads();
    }

    float* ost = (float*)KV16;  // [4][3][128]
    if (live) {
        if (kg == 0) {
            red_m[wave][ml] = m_old;
            red_l[wave][ml] = l_val;
        }
#pragma unroll
        for (int dc = 0; dc < 8; ++dc)
#pragma unroll
            for (int j = 0; j < 8; ++j)
                ost[(wave * IGQA + ml) * ID + dc * 16 + kg * 8 + j] = Ofr[dc][j];
    }
    __syncthreads();
    const int d = tid;
#pragma unroll
    for (int r = 0; r < IGQA; ++r) {
        float M = -INFINITY;
#pragma unroll
        for (int w = 0; w < 4; ++w)
            M = fmaxf(M, red_m[w][r]);
        float L = 0.0f, O = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float mw = red_m[w][r];
            const float wt = (mw == -INFINITY) ? 0.0f : expf(mw - M);
            L += wt * red_l[w][r];
            O += wt * ost[(w * IGQA + r) * ID + d];
        }
        const int rec = split * IH + IGQA * kv_h + r;
        if (d == 0)
            lse[rec] = L > 0.0f ? M + logf(L) : -INFINITY;
        oacc[(size_t)rec * ID + d] = L > 0.0f ? O / L : 0.0f;
    }
}

#if !defined(INK_KV_Q8) && (!defined(INK_FA2_RELB) || defined(INK_FA2_POS))
// Grid 24, block 128. The sink is one synthetic key, score 0 and value 0.
// Built with INK_FA2_POS (module `inkling2_attention_fa2_pos_gfx11`) the split
// count is `ink_fa2_splits(min(pos + 1, ring))` from the device position.
#ifdef INK_FA2_POS
extern "C" __global__ __launch_bounds__(128) void inkling2_attn_fa2_merge_pos_gfx11(
    const float* __restrict__ lse,
    const float* __restrict__ oacc,
    float* __restrict__ out,
    const unsigned* __restrict__ pos,
    int ring)
#else
extern "C" __global__ __launch_bounds__(128) void inkling2_attn_fa2_merge_gfx11(
    const float* __restrict__ lse,
    const float* __restrict__ oacc,
    float* __restrict__ out,
    int n_splits)
#endif
{
#ifdef INK_FA2_POS
    const int n_splits = ink_fa2_splits(min((int)(*pos) + 1, ring));
#endif
    const int h = (int)blockIdx.x;
    const int d = (int)threadIdx.x;
    if (h >= IH)
        return;
    float m = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float v = lse[s * IH + h];
        if (isfinite(v))
            m = fmaxf(m, v);
    }
    float den = expf(0.0f - m);
    float num = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float v = lse[s * IH + h];
        if (!isfinite(v))
            continue;
        const float w = expf(v - m);
        den += w;
        num += w * oacc[((size_t)s * IH + h) * ID + d];
    }
    out[(size_t)h * ID + d] = num / den;
}
#endif
