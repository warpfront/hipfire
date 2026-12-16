// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.
//
// Inkling-2 singleton decode attention, split-KV FA2 partial, device-position
// build, gfx11 wave32: the OWNED twin of `inkling2_attn_fa2_partial_pos_gfx11`
// (kernels/src/inkling2_attn_fa2_decode.gfx11.hip, built with INK_FA2_POS and
// INK_FA2_RELB), for the M4b whole-step owned decode program.
//
// Same operands, same 200 B kernarg ABI, same grid (split_cap, 8) x block 128,
// same split / tile / mask / relative-bias order and the same arithmetic as the
// incumbent; the merge kernel is the incumbent's. The ONE difference is how a
// K/V plane root is chosen. The incumbent indexes by-value 64-byte plane tables
// with the block's KV head (`kp.p[kv_h]`), which the compiler lowers to a
// kernarg load at a computed offset, so the plane base is a value the
// certifier cannot attribute to a kernarg root, and a 64-byte aggregate is not
// an 8-byte pointer argument (railgun::kernel::author refuses it). Here the 8 K
// and the 8 V roots are SEPARATE 8-byte pointer parameters (the kernarg byte
// layout is the incumbent's: K at +8..+64, V at +72..+128, no padding), read at
// their constant kernarg offsets, and `kv_h` only picks one of the eight
// already-loaded pointers with a scalar select chain: every K/V load is then
// based on a (select of) constant-offset kernarg pointer dwords, and the
// certified read set is the union of the eight bound planes (the conservative
// full-plane read of each bound allocation).
//
// Built with INK_KV_Q8 the planes are the shared Q8_0 bytes and root `h` is
// `plane_base + h * 136`; the symbol gains a `_q8` suffix.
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

// K/V plane roots are global-memory pointers; selecting among eight kernarg
// pointers through an opaque value loses the compiler's inference of that, so
// the roots carry the global address space explicitly (no instruction: a
// flat -> global cast of a 64-bit address) and the K/V loads stay global_load.
typedef const __attribute__((address_space(1))) unsigned short* gplane_t;

// Each of the eight roots is a distinct constant-offset kernarg load whose
// value is passed through an empty scalar-register asm: the optimizer cannot
// see that the eight values are eight dwords of one table, so it cannot fold
// `select(h == k, load(p + 8k), ...)` back into one load at a selected
// (computed) offset, which is the incumbent's dynamic kernarg read.
__device__ __forceinline__ gplane_t ink_root_dw(const unsigned short* p)
{
    gplane_t g = (gplane_t)p;
    asm("" : "+s"(g));
    return g;
}

// The plane root of KV head `h` (0..7), by scalar select over the eight
// constant-offset kernarg dwords. `h` is the workgroup's y id (uniform).
__device__ __forceinline__ gplane_t ink_plane_root(
    const unsigned short* q0, const unsigned short* q1, const unsigned short* q2,
    const unsigned short* q3, const unsigned short* q4, const unsigned short* q5,
    const unsigned short* q6, const unsigned short* q7, int h)
{
    gplane_t p0 = ink_root_dw(q0);
    gplane_t p1 = ink_root_dw(q1);
    gplane_t p2 = ink_root_dw(q2);
    gplane_t p3 = ink_root_dw(q3);
    gplane_t p4 = ink_root_dw(q4);
    gplane_t p5 = ink_root_dw(q5);
    gplane_t p6 = ink_root_dw(q6);
    gplane_t p7 = ink_root_dw(q7);
    gplane_t r = p7;
    r = (h == 6) ? p6 : r;
    r = (h == 5) ? p5 : r;
    r = (h == 4) ? p4 : r;
    r = (h == 3) ? p3 : r;
    r = (h == 2) ? p2 : r;
    r = (h == 1) ? p1 : r;
    r = (h == 0) ? p0 : r;
    return r;
}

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

#ifdef INK_KV_Q8
#define INK_SYM(n) n##_q8
#else
#define INK_SYM(n) n
#endif

// Eight consecutive channels `c*8 .. c*8+7` of row `slot`, as halves.
__device__ __forceinline__ half8_t ink_kv_load8(gplane_t plane, int slot, int c)
{
#ifdef INK_KV_Q8
    const __attribute__((address_space(1))) unsigned char* rb =
        (const __attribute__((address_space(1))) unsigned char*)plane + (size_t)slot * 1088 + (size_t)(c >> 2) * 34;
    const unsigned short sbits = (unsigned short)((unsigned)rb[0] | ((unsigned)rb[1] << 8));
    const float sc = (float)__builtin_bit_cast(_Float16, sbits);
    const __attribute__((address_space(1))) signed char* qv =
        (const __attribute__((address_space(1))) signed char*)(rb + 2 + (c & 3) * 8);
    half8_t r;
#pragma unroll
    for (int i = 0; i < 8; ++i)
        r[i] = (_Float16)(sc * (float)qv[i]);
    return r;
#else
    return *(const __attribute__((address_space(1))) half8_t*)(plane + (size_t)slot * ID + (size_t)c * 8);
#endif
}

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

// Grid (split_cap, 8), block 128 (four wave32s; every wave fills, wave w owns
// KT16 subtile w of each KT64 tile). Splits at or past the device split count
// return before any LDS use.
extern "C" __global__ __launch_bounds__(128, 1) void INK_SYM(inkling2_attn_fa2_partial_pos_own_gfx11)(
    const float* __restrict__ q,
    const unsigned short* k0,
    const unsigned short* k1,
    const unsigned short* k2,
    const unsigned short* k3,
    const unsigned short* k4,
    const unsigned short* k5,
    const unsigned short* k6,
    const unsigned short* k7,
    const unsigned short* v0,
    const unsigned short* v1,
    const unsigned short* v2,
    const unsigned short* v3,
    const unsigned short* v4,
    const unsigned short* v5,
    const unsigned short* v6,
    const unsigned short* v7,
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
{
    // Logical window of the device position: oldest key `win0`, `n_kv` keys.
    const int pos_v = (int)(*pos);
    const int n_kv = min(pos_v + 1, ring);
    const int win0 = pos_v + 1 - n_kv;
    const int n_splits = ink_fa2_splits(n_kv);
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

    const gplane_t kb = ink_plane_root(k0, k1, k2, k3, k4, k5, k6, k7, kv_h);
    const gplane_t vb = ink_plane_root(v0, v1, v2, v3, v4, v5, v6, v7, kv_h);

    const bool live = ml < IGQA;
    // The tile's biased scores of the three live heads, computed once by the
    // whole block (64 keys x 3 heads) during the K/V fill.
    __shared__ float relb[IGQA][64];

    // Q hi/lo fragments of the block's three heads, `x = f16(x) + f16(x - f16(x))`,
    // computed once per block into LDS (all four waves use the same fragments, and
    // the 16 hi/lo half16 per lane would not fit the register file next to the O
    // accumulators: they spilled to private memory). Same per-element arithmetic.
    __shared__ half16_t QS[2][IGQA][8];
    const half16_t zero16 = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    const int qrow = live ? ml : 0;
    for (int e = tid; e < IGQA * ID; e += 128) {
        const int hh = e / ID;
        const int d = e % ID;
        const float qv = q[(size_t)(IGQA * kv_h + hh) * ID + d];
        const _Float16 f = (_Float16)qv;
        const _Float16 g = (_Float16)(qv - (float)f);
        ((_Float16*)&QS[0][hh][d >> 4])[d & 15] = f;
        ((_Float16*)&QS[1][hh][d >> 4])[d & 15] = g;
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
                const int slot = (int)((unsigned)(win0 + gk) % (unsigned)ring);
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
        for (int idx = tid; idx < IGQA * 64; idx += 128) {
            const int hh = idx >> 6;
            const int kk = idx & 63;
            const int hq = IGQA * kv_h + hh;
            if (kt + kk < key_end)
                relb[hh][kk] = ink_fa2_relb(rel + (size_t)hq * (size_t)n_rel, table, sink[hq],
                                            n_kv - 1 - (kt + kk), n_rel, n_extent);
        }
        __syncthreads();

        const int ks = kt + wave * 16;
        if (ks < key_end) {
            float8_t sacc = (float8_t){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                const half16_t kf = KV16[ik_kfrag(wave, dc, ml)];
                // This lane's Q fragment (hi, lo) of its head: rows of ml >= 3 are zero.
                const half16_t qh = live ? QS[0][qrow][dc] : zero16;
                const half16_t ql = live ? QS[1][qrow][dc] : zero16;
                sacc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf, qh, sacc);
                sacc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf, ql, sacc);
            }
            float mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int key = ks + 8 * kg + j;
                const float x = (live && key < key_end)
                    ? sacc[j] * inv_sqrt_d + relb[ml][key - kt]
                    : -INFINITY;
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
