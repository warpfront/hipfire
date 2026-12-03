// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.
//
// Inkling-2 verify-window attention, gfx1201 (`window_attn8`): the N-row causal
// decode attention of one visit as two ordered dispatches.
//
//   * Partial8, grid (split_cap, 8 kv heads, N), block 128: CTA (s, h, i) is
//     the singleton device-position partial of `inkling2_attention.rs`
//     (`inkling2_attn_fa2_partial_pos_gfx1201`) for query row `i` at position
//     `p_i = pos[i]`, with the same arithmetic. Only the key load differs:
//     key `t = win0 + gk` with `t < P` (`P = pos[0]`) is read from the live
//     ring slot `t % ring` (untouched during this dispatch), `P <= t <= p_i`
//     from the staged rows (row `t - P`); never `t > p_i` (the window `[win0,
//     p_i]` ends at `p_i`).
//   * Merge_store8, grid (24, N), block 128: CTA (hq, i) merges splits
//     `0..s_i` (ascending, as the incumbent merge, sink = score 0 / value 0)
//     and, for `hq % 3 == 0`, stores row `i`'s staged K/V bits to ring slot
//     `p_i % ring` of KV head `hq / 3`. It runs after every partial.
//
// `split_cap` is grid capacity only: both kernels use `s_i =
// ink_fa2_splits(min(p_i + 1, ring))`; excess CTAs return before any scratch
// access. Scratch `lse [N][cap][24]`, `oacc [N][cap][24][128]` F32.
//
// With INK_KV_Q8 the planes (live and staged) are the shared Q8_0 bytes (row
// 1088 B, head 136 B): the live `KvPlanes.p[h]` is `plane + h*136`, the stage
// is `[N][1088]`. Symbols gain `_q8`.
//
// `fault` is a test-only seam, 0 in every product launch: bit 1 reads live for
// `t >= P`, bit 2 reads the stage for `t < P`, bit 8 merges to `split_cap`.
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
struct KvPlanesW {
    unsigned short* p[8];
};

#ifdef INK_KV_Q8
#define INK_SYM(n) n##_q8
#else
#define INK_SYM(n) n
#endif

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

// The staged plane of KV head `h` (F16 `[8, rows, 128]`; Q8 `[rows][1088]`).
__device__ __forceinline__ const unsigned short* ink_stage_plane(
    const unsigned short* base, int h, int rows)
{
#ifdef INK_KV_Q8
    return (const unsigned short*)((const unsigned char*)base + (size_t)h * 136);
#else
    return base + (size_t)h * (size_t)rows * ID;
#endif
}

__device__ __forceinline__ int ik_kfrag8(int sub, int dc, int lane)
{
    return (dc * 4 + sub) * 32 + lane;
}
__device__ __forceinline__ int ik_vfrag8(int sub, int dc, int lane)
{
    return (sub * 8 + dc) * 32 + lane;
}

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

// `inkling2_attn_fa2_splits` (rdna-compute/src/inkling2_attention.rs); the two
// MUST stay identical.
__device__ __forceinline__ int ink_fa2_splits(int n)
{
    return n <= 128 ? 2 : n <= 192 ? 4 : n <= 2048 ? 8 : n <= 4096 ? 16 : 8;
}

extern "C" __global__ __launch_bounds__(128, 1) void INK_SYM(inkling2_win_attn8_partial_gfx1201)(
    const float* __restrict__ q_all,
    KvPlanes kp,
    KvPlanes vp,
    const unsigned short* __restrict__ stage_k,
    const unsigned short* __restrict__ stage_v,
    const float* __restrict__ rel_all,
    const float* __restrict__ table,
    const float* __restrict__ sink_all,
    const unsigned* __restrict__ pos,
    float* __restrict__ lse_all,
    float* __restrict__ oacc_all,
    int ring,
    int cap,
    int rows,
    int n_rel,
    int n_extent,
    float inv_sqrt_d,
    int fault)
{
    const int row_i = (int)blockIdx.z;
    const int P = (int)pos[0];
    const int pos_v = (int)pos[row_i];
    const int n_kv = min(pos_v + 1, ring);
    const int win0 = pos_v + 1 - n_kv;
    const int n_splits = ink_fa2_splits(n_kv);
    const int split = (int)blockIdx.x;
    const int kv_h = (int)blockIdx.y;
    if (split >= n_splits || kv_h >= IKV) {
        // Test seam (bit 8, merge to the padded cap): the padded records hold
        // finite junk instead of whatever the scratch had.
        if ((fault & 8) && split < cap && kv_h < IKV) {
            float* l = lse_all + (size_t)row_i * cap * IH;
            float* o = oacc_all + (size_t)row_i * cap * IH * ID;
            for (int r = 0; r < IGQA; ++r) {
                const int rec = split * IH + IGQA * kv_h + r;
                if (threadIdx.x == 0)
                    l[rec] = 0.0f;
                o[(size_t)rec * ID + threadIdx.x] = 1.0f;
            }
        }
        return;
    }
    const float* q = q_all + (size_t)row_i * IH * ID;
    const float* rel = rel_all + (size_t)row_i * IH * n_rel;
    const float* sink = sink_all + (size_t)row_i * IH;
    float* lse = lse_all + (size_t)row_i * cap * IH;
    float* oacc = oacc_all + (size_t)row_i * cap * IH * ID;

    const int tid = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int ml = lane & 15;
    const int kg = lane >> 4;

    __shared__ half8_t KV8[2048];          // K frags [0,1024), V frags [1024,2048)
    __shared__ float red_m[4][IGQA];
    __shared__ float red_l[4][IGQA];
    _Float16* V16 = (_Float16*)(KV8 + 1024);

    const unsigned short* kb = kp.p[kv_h];
    const unsigned short* vb = vp.p[kv_h];
    const unsigned short* skb = ink_stage_plane(stage_k, kv_h, rows);
    const unsigned short* svb = ink_stage_plane(stage_v, kv_h, rows);

    const bool live = ml < IGQA;
    const int h = IGQA * kv_h + (live ? ml : 0);
    __shared__ float relb[IGQA][64];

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
                const int key = win0 + gk;
                bool from_stage = key >= P;
                if (fault & 1)
                    from_stage = false;
                if (fault & 2)
                    from_stage = true;
                if (from_stage) {
                    const int srow = key >= P ? key - P : key % rows;
                    kv = ink_kv_load8(skb, srow, c);
                    vv = ink_kv_load8(svb, srow, c);
                } else {
                    const int slot = (int)((unsigned)key % (unsigned)ring);
                    kv = ink_kv_load8(kb, slot, c);
                    vv = ink_kv_load8(vb, slot, c);
                }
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
                const half8_t kf = KV8[ik_kfrag8(wave, dc, lane)];
                sacc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kf, qhi[dc], sacc);
                sacc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kf, qlo[dc], sacc);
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

// Grid (24, N), block 128. `mode` bit 0: store the staged K/V of row i (CTAs
// with hq % 3 == 0); bit 1: merge. Product launches use mode 3.
extern "C" __global__ __launch_bounds__(128) void INK_SYM(inkling2_win_attn8_merge_store_gfx1201)(
    const float* __restrict__ lse_all,
    const float* __restrict__ oacc_all,
    float* __restrict__ out_all,
    KvPlanesW kp,
    KvPlanesW vp,
    const unsigned short* __restrict__ stage_k,
    const unsigned short* __restrict__ stage_v,
    const unsigned* __restrict__ pos,
    int ring,
    int cap,
    int rows,
    int mode,
    int fault)
{
    const int hq = (int)blockIdx.x;
    const int row_i = (int)blockIdx.y;
    const int d = (int)threadIdx.x;
    if (hq >= IH)
        return;
    const int pos_v = (int)pos[row_i];
    if (mode & 2) {
        const int n_splits = (fault & 8) ? cap : ink_fa2_splits(min(pos_v + 1, ring));
        const float* lse = lse_all + (size_t)row_i * cap * IH;
        const float* oacc = oacc_all + (size_t)row_i * cap * IH * ID;
        float m = 0.0f;
        for (int s = 0; s < n_splits; ++s) {
            const float v = lse[s * IH + hq];
            if (isfinite(v))
                m = fmaxf(m, v);
        }
        float den = expf(0.0f - m);
        float num = 0.0f;
        for (int s = 0; s < n_splits; ++s) {
            const float v = lse[s * IH + hq];
            if (!isfinite(v))
                continue;
            const float w = expf(v - m);
            den += w;
            num += w * oacc[((size_t)s * IH + hq) * ID + d];
        }
        out_all[((size_t)row_i * IH + hq) * ID + d] = num / den;
    }
    if ((mode & 1) && hq % IGQA == 0) {
        const int h = hq / IGQA;
        const int slot = (int)((unsigned)pos_v % (unsigned)ring);
#ifdef INK_KV_Q8
        const unsigned char* sk = (const unsigned char*)stage_k + (size_t)row_i * 1088 + (size_t)h * 136;
        const unsigned char* sv = (const unsigned char*)stage_v + (size_t)row_i * 1088 + (size_t)h * 136;
        unsigned char* dk = (unsigned char*)kp.p[h] + (size_t)slot * 1088;
        unsigned char* dv = (unsigned char*)vp.p[h] + (size_t)slot * 1088;
        for (int b = d; b < 136; b += 128) {
            dk[b] = sk[b];
            dv[b] = sv[b];
        }
#else
        const size_t src = ((size_t)h * rows + row_i) * ID + d;
        const size_t dst = (size_t)slot * ID + d;
        kp.p[h][dst] = stage_k[src];
        vp.p[h][dst] = stage_v[src];
#endif
    }
}
