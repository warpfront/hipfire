// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.
//
// Inkling-2 singleton decode attention, Q4 HFQ4-G128 split-KV FA2, gfx11
// wave32 (gfx1100 / gfx1151). Derived from the incumbent KT64 F16 body in
// `inkling2_attn_fa2_decode.gfx11.hip`: H24/KV8/D128/GQA3, KT64 tiles, four
// wave32 subtiles, the same gfx11 fragment/lane law, hi/lo f16 Q and P,
// normalized-O split records, stable max-LSE sink merge and split table.
//
// Each 72-byte K/V record is dequantized during the tile fill, once per KV
// head/tile, then shared by the three GQA heads. The affine value is computed
// in F32 and cast to F16 exactly like `inkling2_gf_attn_decode_q4_f32`.
// Mapped physical slots outside [0, cache_rows) are absent keys: neither K nor
// V is read and the key receives zero softmax weight. POS uses the validated
// ring capacity and the upstream physical-slot formula.
//
// Built with INK_FA2_RELB the biased score is computed in place from the rel
// row, rel table, sink and distances; with INK_FA2_POS (implies INK_FA2_RELB)
// from the device position alone. This source is developer-only and is not
// selected by product host/default dispatch.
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
    const unsigned char* p[8];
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

// Eight consecutive HFQ4-G128 values. Byte i stores dimensions 2*i (low
// nibble) and 2*i+1 (high nibble). Keep the scalar Q4 expression and its F32
// affine -> F16 cast unchanged; the WMMA consumes the resulting f16 values.
__device__ __forceinline__ half8_t ik_q4_8(const unsigned char* row, int c)
{
    const float scale = *(const float*)row;
    const float zero = *(const float*)(row + 4);
    half8_t v;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const unsigned char packed = row[8 + c * 4 + (i >> 1)];
        const int code = (i & 1) ? (packed >> 4) : (packed & 0xF);
        v[i] = (_Float16)(scale * (float)code + zero);
    }
    return v;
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
// `inkling2_attn_fa2_splits` (rdna-compute/src/inkling2_attention.rs); the
// two MUST stay identical.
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
extern "C" __global__ __launch_bounds__(128, 1) void inkling2_attn_fa2_partial_pos_q4_kt64_gfx11(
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
extern "C" __global__ __launch_bounds__(128, 1) void inkling2_attn_fa2_partial_relb_q4_kt64_gfx11(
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
    int cache_rows,
    float inv_sqrt_d)
#else
extern "C" __global__ __launch_bounds__(128, 1) void inkling2_attn_fa2_partial_q4_kt64_gfx11(
    const float* __restrict__ q,
    KvPlanes kp,
    KvPlanes vp,
    const float* __restrict__ bias,
    const int* __restrict__ slots,
    float* __restrict__ lse,
    float* __restrict__ oacc,
    int n_kv,
    int n_splits,
    int cache_rows,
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
    __shared__ unsigned char key_valid[64];
    _Float16* V16 = (_Float16*)(KV16 + 512);

    const unsigned char* kb = kp.p[kv_h];
    const unsigned char* vb = vp.p[kv_h];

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
            bool valid = false;
            int slot = 0;
#ifdef INK_FA2_POS
            if (gk < key_end) {
                slot = (int)(((unsigned)win0 + (unsigned)gk) % (unsigned)ring);
                valid = true;
            }
#else
            if (gk < key_end) {
                slot = slots[gk];
                valid = slot >= 0 && slot < cache_rows;
            }
#endif
            if (valid) {
                const size_t row = (size_t)slot * 72;
                kv = ik_q4_8(kb + row, c);
                vv = ik_q4_8(vb + row, c);
            }
            // Every key has one c==0 publisher; no atomics or divergent
            // barriers are needed for the validity mask.
            if (c == 0)
                key_valid[k] = (unsigned char)valid;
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
                const bool valid = live && key < key_end && key_valid[key - kt];
#ifdef INK_FA2_RELB
                const float x = valid
                    ? sacc[j] * inv_sqrt_d + relb[ml][key - kt]
                    : -INFINITY;
#else
                const float x = valid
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

#if !defined(INK_FA2_RELB) || defined(INK_FA2_POS)
// Grid 24, block 128. The sink is one synthetic key, score 0 and value 0.
// Built with INK_FA2_POS the split count is `ink_fa2_splits(min(pos + 1, ring))`
// from the device position.
#ifdef INK_FA2_POS
extern "C" __global__ __launch_bounds__(128) void inkling2_attn_fa2_merge_pos_q4_kt64_gfx11(
    const float* __restrict__ lse,
    const float* __restrict__ oacc,
    float* __restrict__ out,
    const unsigned* __restrict__ pos,
    int ring)
#else
extern "C" __global__ __launch_bounds__(128) void inkling2_attn_fa2_merge_q4_kt64_gfx11(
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

#ifdef INK_FA2_Q4_FILL_BENCH
// Test-only contiguous-row fill hook. It uses the same record helper and LDS
// fragment stores as the partial kernel, then consumes the tile so the fill
// cannot be optimized away. Grid [ceil(n_kv/64), 8], block 128.
extern "C" __global__ __launch_bounds__(128, 1) void inkling2_attn_fa2_q4_fill_bench_gfx11(
    KvPlanes kp,
    KvPlanes vp,
    float* __restrict__ out,
    int n_kv,
    int cache_rows)
{
    const int tile = (int)blockIdx.x;
    const int kv_h = (int)blockIdx.y;
    const int kt = tile * 64;
    if (kt >= n_kv || kv_h >= IKV)
        return;
    const int tid = (int)threadIdx.x;
    __shared__ half16_t KV16[1024];
    _Float16* V16 = (_Float16*)(KV16 + 512);
    const unsigned char* kb = kp.p[kv_h];
    const unsigned char* vb = vp.p[kv_h];
#pragma unroll 2
    for (int t = 0; t < 8; ++t) {
        const int idx = tid + t * 128;
        const int k = idx >> 4;
        const int c = idx & 15;
        const int gk = kt + k;
        half8_t kv = {0, 0, 0, 0, 0, 0, 0, 0};
        half8_t vv = {0, 0, 0, 0, 0, 0, 0, 0};
        if (gk < n_kv && gk < cache_rows) {
            const size_t row = (size_t)gk * 72;
            kv = ik_q4_8(kb + row, c);
            vv = ik_q4_8(vb + row, c);
        }
        const int sub = k >> 4;
        ((half8_t*)(KV16 + ik_kfrag(sub, c >> 1, ik_inv(k & 15))))[c & 1] = kv;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = c * 8 + i;
            V16[ik_vfrag(sub, d >> 4, ik_inv(d & 15)) * 16 + (k & 15)] = vv[i];
        }
    }
    __syncthreads();
    float sum = 0.0f;
    for (int i = tid; i < 1024; i += 128) {
#pragma unroll
        for (int j = 0; j < 16; ++j)
            sum += (float)KV16[i][j];
    }
    out[((size_t)tile * IKV + kv_h) * 128 + tid] = sum;
}
#endif
