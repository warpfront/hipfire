// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.
//
// Inkling-2 singleton decode attention, split-KV FA2 partial, device-position
// build, gfx1201 wave32: the FLAT twin of `inkling2_attn_fa2_partial_pos_gfx1201`
// (the stock FA2 decode source in `inkling2_attention.rs`, built with INK_FA2_POS
// and INK_FA2_RELB), for the exact-gfx1201 owned decode program.
//
// Same operands, same 200 B kernarg ABI, same grid (split_cap, 8) x block 128,
// same arithmetic as the incumbent; the merge kernels are the stock text. The ONE
// difference is how a K/V plane root is chosen: the incumbent indexes by-value
// 64-byte `KvPlanes` tables with the block's KV head (a kernarg load at a computed
// offset the certifier cannot attribute to a root); here the 8 K and 8 V roots are
// SEPARATE 8-byte pointer parameters at the incumbent's byte offsets and `kv_h`
// only picks among the already-loaded values (`ink_pick8`).
//
// Built with INK_KV_Q8 the planes are the shared Q8_0 bytes, root `h` is
// `plane_base + h * 136`, and the symbol gains a `_q8` suffix.

#include <hip/hip_runtime.h>

#define IH 24
#define IKV 8
#define ID 128
#define IGQA 3

typedef _Float16 __attribute__((ext_vector_type(8))) half8_t;
typedef float __attribute__((ext_vector_type(8))) float8_t;

struct KvPlanes {
    const unsigned short* p[8];
};


// ---- R9700 census closure: by-value root flattening (see receipts/r9cov/CENSUS.md) ----
template <class T>
__device__ __forceinline__ T ink_kv(T v) { asm("" : "+s"(v)); return v; }
template <class T>
__device__ __forceinline__ T ink_pick8(T p0, T p1, T p2, T p3, T p4, T p5, T p6, T p7, int z)
{
    p0 = ink_kv(p0); p1 = ink_kv(p1); p2 = ink_kv(p2); p3 = ink_kv(p3);
    p4 = ink_kv(p4); p5 = ink_kv(p5); p6 = ink_kv(p6); p7 = ink_kv(p7);
    T r = p7;
    r = (z == 6) ? p6 : r; r = (z == 5) ? p5 : r; r = (z == 4) ? p4 : r; r = (z == 3) ? p3 : r;
    r = (z == 2) ? p2 : r; r = (z == 1) ? p1 : r; r = (z == 0) ? p0 : r;
    return r;
}
template <class T>
__device__ __forceinline__ T ink_pick4(T p0, T p1, T p2, T p3, int z)
{
    p0 = ink_kv(p0); p1 = ink_kv(p1); p2 = ink_kv(p2); p3 = ink_kv(p3);
    T r = p3;
    r = (z == 2) ? p2 : r; r = (z == 1) ? p1 : r; r = (z == 0) ? p0 : r;
    return r;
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

// lane = 16*kg + ml:
//   Kfrag(sub,dc,lane)[j] = K[key=sub*16+ml][dim=dc*16+kg*8+j]
//   Vfrag(sub,dc,lane)[j] = V[key=sub*16+kg*8+j][dim=dc*16+ml]
__device__ __forceinline__ int ik_kfrag8(int sub, int dc, int lane)
{
    return (dc * 4 + sub) * 32 + lane;
}
__device__ __forceinline__ int ik_vfrag8(int sub, int dc, int lane)
{
    return (sub * 8 + dc) * 32 + lane;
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
__device__ __forceinline__ int ink_fa2_splits(int n)
{
    return n <= 128 ? 2 : n <= 192 ? 4 : n <= 2048 ? 8 : n <= 4096 ? 16 : 8;
}
#endif

// Grid (n_splits, 8), block 128 (four wave32s; every wave fills, wave w owns
// KT16 subtile w of each KT64 tile). Built with INK_FA2_RELB (module
// `inkling2_attention_fa2_relb`), the biased score is computed in place from
// the rel row, rel table, sink and distances instead of read from `bias`.
#if defined(INK_FA2_POS)
// Device-position variant: no slot/dist maps, no host live length. Grid
// (split_cap, 8); splits at or past the device split count return before any
// LDS use.
extern "C" __global__ __launch_bounds__(128, 1) void INK_SYM(inkling2_attn_fa2_partial_pos_flat_gfx1201)(
    const float* __restrict__ q,
    const unsigned short* k0, const unsigned short* k1, const unsigned short* k2, const unsigned short* k3,
    const unsigned short* k4, const unsigned short* k5, const unsigned short* k6, const unsigned short* k7,
    const unsigned short* v0, const unsigned short* v1, const unsigned short* v2, const unsigned short* v3,
    const unsigned short* v4, const unsigned short* v5, const unsigned short* v6, const unsigned short* v7,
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
extern "C" __global__ __launch_bounds__(128, 1) void INK_SYM(inkling2_attn_fa2_partial_relb_gfx1201)(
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
extern "C" __global__ __launch_bounds__(128, 1) void INK_SYM(inkling2_attn_fa2_partial_gfx1201)(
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

    __shared__ half8_t KV8[2048];          // K frags [0,1024), V frags [1024,2048)
    __shared__ float red_m[4][IGQA];
    __shared__ float red_l[4][IGQA];
    _Float16* V16 = (_Float16*)(KV8 + 1024);

    const unsigned short* kb = ink_pick8(k0, k1, k2, k3, k4, k5, k6, k7, kv_h);
    const unsigned short* vb = ink_pick8(v0, v1, v2, v3, v4, v5, v6, v7, kv_h);

    const bool live = ml < IGQA;
    const int h = IGQA * kv_h + (live ? ml : 0);
#ifdef INK_FA2_RELB
    // The tile's biased scores of the three live heads, computed once by the
    // whole block (64 keys x 3 heads) during the K/V fill.
    __shared__ float relb[IGQA][64];
#else
    const float* brow = bias + (size_t)h * (size_t)n_kv;
#endif

    half8_t qhi[8];
    half8_t qlo[8];
#pragma unroll
    for (int dc = 0; dc < 8; ++dc) {
        half8_t f = {0, 0, 0, 0, 0, 0, 0, 0};
        half8_t g = {0, 0, 0, 0, 0, 0, 0, 0};
        if (live) {
            const float* qr = q + (size_t)h * ID + dc * 16 + kg * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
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
            KV8[ik_kfrag8(sub, c >> 1, 16 * (c & 1) + (k & 15))] = kv;
            const int vkg = (k >> 3) & 1;
            const int vj = k & 7;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = c * 8 + i;
                V16[ik_vfrag8(sub, d >> 4, 16 * vkg + (d & 15)) * 8 + vj] = vv[i];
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
                const half8_t kf = KV8[ik_kfrag8(wave, dc, lane)];
                sacc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kf, qhi[dc], sacc);
                sacc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kf, qlo[dc], sacc);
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
#pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                const half8_t vf = KV8[1024 + ik_vfrag8(wave, dc, lane)];
                Ofr[dc] *= alpha;
                Ofr[dc] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vf, phi, Ofr[dc]);
                Ofr[dc] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vf, plo, Ofr[dc]);
            }
        }
        __syncthreads();
    }

    float* ost = (float*)KV8;  // [4][3][128]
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
// Built with INK_FA2_POS (module `inkling2_attention_fa2_pos`) the split count
// is `ink_fa2_splits(min(pos + 1, ring))` from the device position.
#ifdef INK_FA2_POS
extern "C" __global__ __launch_bounds__(128) void inkling2_attn_fa2_merge_pos_gfx1201(
    const float* __restrict__ lse,
    const float* __restrict__ oacc,
    float* __restrict__ out,
    const unsigned* __restrict__ pos,
    int ring)
#else
extern "C" __global__ __launch_bounds__(128) void inkling2_attn_fa2_merge_gfx1201(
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
