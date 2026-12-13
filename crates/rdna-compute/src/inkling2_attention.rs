// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Inkling-2 singleton decode attention, split-KV FA2 (gfx1201, gfx1100, gfx1151).
//!
//! Drop-in numerical replacement for the scalar `inkling2_gf_attn_decode_f32`
//! (`hipfire-arch-inkling2/src/gpu_forward.rs`) on the same operands:
//! `q [24,128]` F32, eight F16 `[rows,128]` K and V head planes, the beta
//! biased scores `bias [24,n_kv]` (`rel - sink`, from
//! [`Gpu::inkling2_rel_bias_gather_f32`], clamp unchanged) and the ring
//! `slots [n_kv]` (logical key `k` lives in physical row `slots[k]`).
//!
//! Derived from the shared gfx1201 Q8 FA2 partial+merge family
//! (`kernels/src/attention_q8_0_fa2_gqa.gfx1201.hip`): fragment-major KT64
//! LDS planes, swapped-operand WMMA, CK-style LSE + normalized-O split
//! records, stable max-LSE merge. Shape: H24/KV8/D128 (GQA3); one 16-row
//! tile per KV head carries the three live Q heads in rows 0..2. Q and P
//! enter the WMMA as hi/lo f16 pairs (`x = f16(x) + f16(x - f16(x))`; f16 x
//! f16 products are exact in the f32 accumulator), so the remaining named
//! differences vs the scalar kernel are the dot-product order and the online
//! split merge. The sink is beta's zero-score, zero-value key, added ONCE in
//! the merge; empty partitions write `LSE=-inf, O=0`.
//!
//! Evidence (R9700, `release-0.5.0/inkling/speed/attn-replay`): bitwise
//! ring/linear identity, max |FA2 - scalar| 8.0e-6 against a beta-calibrated
//! budget of 3.5e-5, f64-reference error 4.2e-6 vs beta's 5.8e-6, planted
//! faults 38/38. Not a serving route: no dispatch or route selects it.
//!
//! Scratch is caller-owned F32: `lse [splits,24]`, `oacc [splits,24,128]`.
//!
//! gfx11 (gfx1100 / gfx1151 exactly): the same family built from the separate
//! source `kernels/src/inkling2_attn_fa2_decode.gfx11.hip` (symbols suffixed
//! `_gfx11`, modules suffixed `_gfx11`) on the gfx11 fragment law: `half16`
//! lane-replicated WMMA operands, accumulator rows `2*j + kg`, and a
//! lane-row permutation that keeps each lane on the gfx12 lane's keys and
//! output channels, so the split geometry, the split records (`lse`, `oacc`),
//! the merge and the device-position contract are unchanged. The launchers
//! select the gfx1201 or gfx11 kernels on the exact target; the gfx1201
//! sources and symbols are untouched.

pub const INKLING2_ATTN_FA2_MODULE: &str = "inkling2_attention_fa2";

/// Module of the partial kernel with the relative bias folded in
/// ([`Fa2Bias::Rel`]): the same source built with `INK_FA2_RELB`.
pub const INKLING2_ATTN_FA2_RELB_MODULE: &str = "inkling2_attention_fa2_relb";

/// Module of the device-position kernels ([`Gpu::inkling2_attn_decode_fa2_pos`]).
pub const INKLING2_ATTN_FA2_POS_MODULE: &str = "inkling2_attention_fa2_pos";

macro_rules! fa2_src {
    () => {
        r#"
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
extern "C" __global__ __launch_bounds__(128, 1) void INK_SYM(inkling2_attn_fa2_partial_pos_gfx1201)(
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
"#
    };
}

pub const INKLING2_ATTN_FA2_HIP_SRC: &str = fa2_src!();

pub const INKLING2_ATTN_FA2_RELB_HIP_SRC: &str = concat!("#define INK_FA2_RELB 1\n", fa2_src!());

/// Module of the device-position partial and merge kernels
/// ([`Gpu::inkling2_attn_decode_fa2_pos`]): the same source built with
/// `INK_FA2_POS` (which implies the in-kernel relative bias).
pub const INKLING2_ATTN_FA2_POS_HIP_SRC: &str = concat!(
    "#define INK_FA2_POS 1\n#define INK_FA2_RELB 1\n",
    fa2_src!()
);

/// Device-position partial kernel symbol (grid `[split_cap, 8, 1]`).
pub const INKLING2_ATTN_FA2_PARTIAL_POS: &str = "inkling2_attn_fa2_partial_pos_gfx1201";

/// Device-position merge kernel symbol (grid `[24, 1, 1]`).
pub const INKLING2_ATTN_FA2_MERGE_POS: &str = "inkling2_attn_fa2_merge_pos_gfx1201";

/// gfx11 (gfx1100 / gfx1151) sources, the same three builds as above.
pub const INKLING2_ATTN_FA2_GFX11_MODULE: &str = "inkling2_attention_fa2_gfx11";
pub const INKLING2_ATTN_FA2_GFX11_RELB_MODULE: &str = "inkling2_attention_fa2_relb_gfx11";
pub const INKLING2_ATTN_FA2_GFX11_POS_MODULE: &str = "inkling2_attention_fa2_pos_gfx11";
pub const INKLING2_ATTN_FA2_GFX11_HIP_SRC: &str =
    include_str!("../../../kernels/src/inkling2_attn_fa2_decode.gfx11.hip");
pub const INKLING2_ATTN_FA2_GFX11_RELB_HIP_SRC: &str = concat!(
    "#define INK_FA2_RELB 1\n",
    include_str!("../../../kernels/src/inkling2_attn_fa2_decode.gfx11.hip")
);
pub const INKLING2_ATTN_FA2_GFX11_POS_HIP_SRC: &str = concat!(
    "#define INK_FA2_POS 1\n#define INK_FA2_RELB 1\n",
    include_str!("../../../kernels/src/inkling2_attn_fa2_decode.gfx11.hip")
);

/// Q8_0 KV builds (`INK_KV_Q8`): separate `_q8` modules and `_q8` partial
/// symbols; the merge kernels are the F16 modules'.
pub const INKLING2_ATTN_FA2_Q8_MODULE: &str = "inkling2_attention_fa2_q8";
pub const INKLING2_ATTN_FA2_RELB_Q8_MODULE: &str = "inkling2_attention_fa2_relb_q8";
pub const INKLING2_ATTN_FA2_POS_Q8_MODULE: &str = "inkling2_attention_fa2_pos_q8";
pub const INKLING2_ATTN_FA2_GFX11_Q8_MODULE: &str = "inkling2_attention_fa2_gfx11_q8";
pub const INKLING2_ATTN_FA2_GFX11_RELB_Q8_MODULE: &str = "inkling2_attention_fa2_relb_gfx11_q8";
pub const INKLING2_ATTN_FA2_GFX11_POS_Q8_MODULE: &str = "inkling2_attention_fa2_pos_gfx11_q8";
pub const INKLING2_ATTN_FA2_Q8_HIP_SRC: &str = concat!("#define INK_KV_Q8 1\n", fa2_src!());
pub const INKLING2_ATTN_FA2_RELB_Q8_HIP_SRC: &str =
    concat!("#define INK_KV_Q8 1\n#define INK_FA2_RELB 1\n", fa2_src!());
pub const INKLING2_ATTN_FA2_POS_Q8_HIP_SRC: &str = concat!(
    "#define INK_KV_Q8 1\n#define INK_FA2_POS 1\n#define INK_FA2_RELB 1\n",
    fa2_src!()
);
pub const INKLING2_ATTN_FA2_GFX11_Q8_HIP_SRC: &str = concat!(
    "#define INK_KV_Q8 1\n",
    include_str!("../../../kernels/src/inkling2_attn_fa2_decode.gfx11.hip")
);
pub const INKLING2_ATTN_FA2_GFX11_RELB_Q8_HIP_SRC: &str = concat!(
    "#define INK_KV_Q8 1\n#define INK_FA2_RELB 1\n",
    include_str!("../../../kernels/src/inkling2_attn_fa2_decode.gfx11.hip")
);
pub const INKLING2_ATTN_FA2_GFX11_POS_Q8_HIP_SRC: &str = concat!(
    "#define INK_KV_Q8 1\n#define INK_FA2_POS 1\n#define INK_FA2_RELB 1\n",
    include_str!("../../../kernels/src/inkling2_attn_fa2_decode.gfx11.hip")
);

/// Q8 bytes per cache row (`8 heads * 4 blocks * 34`) and per head.
pub const INKLING2_Q8_ROW_BYTES: usize = 1088;
pub const INKLING2_Q8_HEAD_BYTES: usize = 136;

/// Modules, sources and partial symbols of one target's Q8 KV builds.
struct Fa2Q8Target {
    plain: (&'static str, &'static str),
    partial: &'static str,
    relb: (&'static str, &'static str),
    partial_relb: &'static str,
    pos: (&'static str, &'static str),
    partial_pos: &'static str,
}

/// gfx11 device-position partial kernel symbol (grid `[split_cap, 8, 1]`).
pub const INKLING2_ATTN_FA2_PARTIAL_POS_GFX11: &str = "inkling2_attn_fa2_partial_pos_gfx11";

/// gfx11 device-position merge kernel symbol (grid `[24, 1, 1]`).
pub const INKLING2_ATTN_FA2_MERGE_POS_GFX11: &str = "inkling2_attn_fa2_merge_pos_gfx11";

/// Owned (M4b whole-step program) gfx1100 device-position partial: a separately
/// named twin of [`INKLING2_ATTN_FA2_PARTIAL_POS_GFX11`] (same operands, 200 B
/// ABI, grid `[split_cap, 8, 1]`, split / tile / mask / relative-bias order and
/// arithmetic) whose K/V plane roots are the eight constant-offset kernarg
/// dwords each, chosen by a scalar select on the KV head, so every vector load
/// is based on a certifiable kernarg root. Source
/// `kernels/src/inkling2_attn_fa2_decode_own.gfx11.hip`; the merge is
/// [`INKLING2_ATTN_FA2_MERGE_POS_GFX11`]. Only
/// [`Gpu::inkling2_attn_decode_fa2_pos_owned`] / `_q8_owned` launch it.
pub const INKLING2_ATTN_FA2_PARTIAL_POS_OWN_GFX11: &str = "inkling2_attn_fa2_partial_pos_own_gfx11";

/// Q8_0 KV build of [`INKLING2_ATTN_FA2_PARTIAL_POS_OWN_GFX11`].
pub const INKLING2_ATTN_FA2_PARTIAL_POS_OWN_GFX11_Q8: &str =
    "inkling2_attn_fa2_partial_pos_own_gfx11_q8";

/// Module of [`INKLING2_ATTN_FA2_PARTIAL_POS_OWN_GFX11`] (partial only).
pub const INKLING2_ATTN_FA2_POS_OWN_GFX11_MODULE: &str = "inkling2_attention_fa2_pos_own_gfx11";

/// Module of [`INKLING2_ATTN_FA2_PARTIAL_POS_OWN_GFX11_Q8`] (partial only).
pub const INKLING2_ATTN_FA2_POS_OWN_GFX11_Q8_MODULE: &str =
    "inkling2_attention_fa2_pos_own_gfx11_q8";

pub const INKLING2_ATTN_FA2_POS_OWN_GFX11_HIP_SRC: &str =
    include_str!("../../../kernels/src/inkling2_attn_fa2_decode_own.gfx11.hip");
pub const INKLING2_ATTN_FA2_POS_OWN_GFX11_Q8_HIP_SRC: &str = concat!(
    "#define INK_KV_Q8 1\n",
    include_str!("../../../kernels/src/inkling2_attn_fa2_decode_own.gfx11.hip")
);

/// Flat gfx1201 (R9700) device-position partial: the stock
/// [`INKLING2_ATTN_FA2_PARTIAL_POS`] body with the two by-value `KvPlanes`
/// tables replaced by 16 separate 8-byte root parameters (same 200 B kernarg
/// bytes, grid and arithmetic) and a scalar select on the KV head, so every K/V
/// load is based on a certifiable kernarg root. Source
/// `kernels/src/inkling2_attn_fa2_decode_flat.gfx1201.hip`; the merge is
/// [`INKLING2_ATTN_FA2_MERGE_POS`]. Only [`Gpu::inkling2_attn_decode_fa2_pos_owned`]
/// / `_q8_owned` launch it, on exact gfx1201.
pub const INKLING2_ATTN_FA2_PARTIAL_POS_FLAT_GFX1201: &str =
    "inkling2_attn_fa2_partial_pos_flat_gfx1201";

/// Q8_0 KV build of [`INKLING2_ATTN_FA2_PARTIAL_POS_FLAT_GFX1201`].
pub const INKLING2_ATTN_FA2_PARTIAL_POS_FLAT_GFX1201_Q8: &str =
    "inkling2_attn_fa2_partial_pos_flat_gfx1201_q8";

/// Module of [`INKLING2_ATTN_FA2_PARTIAL_POS_FLAT_GFX1201`] (partial + merge, as the stock pos module).
pub const INKLING2_ATTN_FA2_POS_FLAT_GFX1201_MODULE: &str =
    "inkling2_attention_fa2_pos_flat_gfx1201";

/// Module of [`INKLING2_ATTN_FA2_PARTIAL_POS_FLAT_GFX1201_Q8`].
pub const INKLING2_ATTN_FA2_POS_FLAT_GFX1201_Q8_MODULE: &str =
    "inkling2_attention_fa2_pos_flat_gfx1201_q8";

pub const INKLING2_ATTN_FA2_POS_FLAT_GFX1201_HIP_SRC: &str = concat!(
    "#define INK_FA2_POS 1\n#define INK_FA2_RELB 1\n",
    include_str!("../../../kernels/src/inkling2_attn_fa2_decode_flat.gfx1201.hip")
);
pub const INKLING2_ATTN_FA2_POS_FLAT_GFX1201_Q8_HIP_SRC: &str = concat!(
    "#define INK_KV_Q8 1\n#define INK_FA2_POS 1\n#define INK_FA2_RELB 1\n",
    include_str!("../../../kernels/src/inkling2_attn_fa2_decode_flat.gfx1201.hip")
);

/// Modules, sources and symbols of the FA2 decode kernels of one exact target.
struct Fa2Target {
    /// Plain (`Fa2Bias::Rows`) partial and the merge share this module.
    plain: (&'static str, &'static str),
    partial: &'static str,
    merge: &'static str,
    relb: (&'static str, &'static str),
    partial_relb: &'static str,
    /// Device-position partial and merge share this module.
    pos: (&'static str, &'static str),
    partial_pos: &'static str,
    merge_pos: &'static str,
    q8: Fa2Q8Target,
}

const FA2_GFX1201: Fa2Target = Fa2Target {
    plain: (INKLING2_ATTN_FA2_MODULE, INKLING2_ATTN_FA2_HIP_SRC),
    partial: "inkling2_attn_fa2_partial_gfx1201",
    merge: "inkling2_attn_fa2_merge_gfx1201",
    relb: (
        INKLING2_ATTN_FA2_RELB_MODULE,
        INKLING2_ATTN_FA2_RELB_HIP_SRC,
    ),
    partial_relb: "inkling2_attn_fa2_partial_relb_gfx1201",
    pos: (INKLING2_ATTN_FA2_POS_MODULE, INKLING2_ATTN_FA2_POS_HIP_SRC),
    partial_pos: INKLING2_ATTN_FA2_PARTIAL_POS,
    merge_pos: INKLING2_ATTN_FA2_MERGE_POS,
    q8: Fa2Q8Target {
        plain: (INKLING2_ATTN_FA2_Q8_MODULE, INKLING2_ATTN_FA2_Q8_HIP_SRC),
        partial: "inkling2_attn_fa2_partial_gfx1201_q8",
        relb: (
            INKLING2_ATTN_FA2_RELB_Q8_MODULE,
            INKLING2_ATTN_FA2_RELB_Q8_HIP_SRC,
        ),
        partial_relb: "inkling2_attn_fa2_partial_relb_gfx1201_q8",
        pos: (
            INKLING2_ATTN_FA2_POS_Q8_MODULE,
            INKLING2_ATTN_FA2_POS_Q8_HIP_SRC,
        ),
        partial_pos: "inkling2_attn_fa2_partial_pos_gfx1201_q8",
    },
};

const FA2_GFX11: Fa2Target = Fa2Target {
    plain: (
        INKLING2_ATTN_FA2_GFX11_MODULE,
        INKLING2_ATTN_FA2_GFX11_HIP_SRC,
    ),
    partial: "inkling2_attn_fa2_partial_gfx11",
    merge: "inkling2_attn_fa2_merge_gfx11",
    relb: (
        INKLING2_ATTN_FA2_GFX11_RELB_MODULE,
        INKLING2_ATTN_FA2_GFX11_RELB_HIP_SRC,
    ),
    partial_relb: "inkling2_attn_fa2_partial_relb_gfx11",
    pos: (
        INKLING2_ATTN_FA2_GFX11_POS_MODULE,
        INKLING2_ATTN_FA2_GFX11_POS_HIP_SRC,
    ),
    partial_pos: INKLING2_ATTN_FA2_PARTIAL_POS_GFX11,
    merge_pos: INKLING2_ATTN_FA2_MERGE_POS_GFX11,
    q8: Fa2Q8Target {
        plain: (
            INKLING2_ATTN_FA2_GFX11_Q8_MODULE,
            INKLING2_ATTN_FA2_GFX11_Q8_HIP_SRC,
        ),
        partial: "inkling2_attn_fa2_partial_gfx11_q8",
        relb: (
            INKLING2_ATTN_FA2_GFX11_RELB_Q8_MODULE,
            INKLING2_ATTN_FA2_GFX11_RELB_Q8_HIP_SRC,
        ),
        partial_relb: "inkling2_attn_fa2_partial_relb_gfx11_q8",
        pos: (
            INKLING2_ATTN_FA2_GFX11_POS_Q8_MODULE,
            INKLING2_ATTN_FA2_GFX11_POS_Q8_HIP_SRC,
        ),
        partial_pos: "inkling2_attn_fa2_partial_pos_gfx11_q8",
    },
};

/// The FA2 decode kernels of this exact target (`None` off gfx1201, gfx1100,
/// gfx1151).
fn fa2_target(caps: &ArchCaps) -> Option<&'static Fa2Target> {
    if caps.is_gfx1201() {
        Some(&FA2_GFX1201)
    } else if caps.is_gfx1100() || caps.is_gfx1151() {
        Some(&FA2_GFX11)
    } else {
        None
    }
}

use std::ffi::c_void;

use crate::arch_caps::ArchCaps;
use crate::dispatch::{Gpu, GpuTensor, ReplayLaunchBindings};
use crate::inkling2_fuse_post::Inkling2DecodeAddr;
use hip_bridge::{HipError, HipResult};

pub const INKLING2_ATTN_HEADS: usize = 24;
pub const INKLING2_ATTN_KV_HEADS: usize = 8;
pub const INKLING2_ATTN_HEAD_DIM: usize = 128;
pub const INKLING2_ATTN_MAX_SPLITS: usize = 32;

/// Key count past which the per-arch long-context partition count applies
/// ([`inkling2_attn_fa2_long_splits`]); at or below it the rule is the one
/// measured on R9700 (replay receipts `attn-replay/out/receipts-v2.jsonl`).
pub const INKLING2_ATTN_LONG_FROM: usize = 8192;

/// Partition count for `n_kv > INKLING2_ATTN_LONG_FROM` on this card: 32 on
/// gfx1100 and gfx1151, 8 elsewhere. Kernel sweep (`inkling2_split_sweep_hw`,
/// one full-attention visit, 8K..1M keys, 2026-11-29): gfx1100 runs 8 splits
/// at about half the speed of 32. gfx1201 keeps 8: its kernel sweep favoured
/// 32 by 5-25%, but the served decode ABBA was 1.7% slower at 524,288 keys
/// (50.7 vs 49.8 ms/token) and 0.5% slower at 32,768. The gfx11 device twin
/// `ink_fa2_splits` picks the same value from the compile target.
pub fn inkling2_attn_fa2_long_splits(caps: &ArchCaps) -> usize {
    if caps.is_gfx1100() || caps.is_gfx1151() {
        32
    } else {
        8
    }
}

/// Partition count per key count; `long` is the card's
/// [`inkling2_attn_fa2_long_splits`].
pub fn inkling2_attn_fa2_splits(n_kv: usize, long: usize) -> usize {
    match n_kv {
        0..=128 => 2,
        129..=192 => 4,
        193..=2048 => 8,
        2049..=4096 => 16,
        4097..=INKLING2_ATTN_LONG_FROM => 8,
        _ => long,
    }
}

#[repr(C)]
struct KvPlanes([*const c_void; 8]);

/// Biased scores `rel - sink` of [`Gpu::inkling2_attn_decode_fa2`].
pub enum Fa2Bias<'a> {
    /// Precomputed `[24, n_kv]` ([`Gpu::inkling2_rel_bias_gather_f32`]).
    Rows(&'a GpuTensor),
    /// Computed in the partial kernel, bitwise the gather: `rel [24, n_rel]`,
    /// `table [n_rel, n_extent]`, `sink [24]`, i32 distances `[n_kv]`.
    Rel {
        rel: &'a GpuTensor,
        table: &'a GpuTensor,
        sink: &'a GpuTensor,
        dists: &'a GpuTensor,
        n_rel: usize,
        n_extent: usize,
    },
}

impl Gpu {
    /// Split-KV FA2 decode attention for one Inkling-2 query row.
    /// `out [24,128]` F32; `lse`/`oacc` are caller-owned scratch of at least
    /// `splits*24` / `splits*24*128` F32. Fails closed off gfx1201, gfx1100 and
    /// gfx1151.
    #[allow(clippy::too_many_arguments)]
    pub fn inkling2_attn_decode_fa2(
        &mut self,
        q: &GpuTensor,
        k_cache: &[GpuTensor],
        v_cache: &[GpuTensor],
        bias: Fa2Bias<'_>,
        slots: &GpuTensor,
        lse: &GpuTensor,
        oacc: &GpuTensor,
        out: &GpuTensor,
        n_kv: usize,
        splits: usize,
    ) -> HipResult<()> {
        self.inkling2_attn_decode_fa2_impl(
            q, k_cache, v_cache, bias, slots, lse, oacc, out, n_kv, splits, false,
        )
    }

    /// [`Gpu::inkling2_attn_decode_fa2`] over Q8_0 K/V: `k_cache` / `v_cache`
    /// are ONE-element slices, each the visit's Q8 plane (shared Q8_0 bytes
    /// `[rows][8][4][34]`, row stride 1088 B, head stride 136 B), each at least
    /// one row and a whole number of rows. Bitwise the F16 launcher over the
    /// planes dequantized as `(f16)(f32(scale) * f32(q))`.
    #[allow(clippy::too_many_arguments)]
    pub fn inkling2_attn_decode_fa2_q8(
        &mut self,
        q: &GpuTensor,
        k_cache: &[GpuTensor],
        v_cache: &[GpuTensor],
        bias: Fa2Bias<'_>,
        slots: &GpuTensor,
        lse: &GpuTensor,
        oacc: &GpuTensor,
        out: &GpuTensor,
        n_kv: usize,
        splits: usize,
    ) -> HipResult<()> {
        self.inkling2_attn_decode_fa2_impl(
            q, k_cache, v_cache, bias, slots, lse, oacc, out, n_kv, splits, true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn inkling2_attn_decode_fa2_impl(
        &mut self,
        q: &GpuTensor,
        k_cache: &[GpuTensor],
        v_cache: &[GpuTensor],
        bias: Fa2Bias<'_>,
        slots: &GpuTensor,
        lse: &GpuTensor,
        oacc: &GpuTensor,
        out: &GpuTensor,
        n_kv: usize,
        splits: usize,
        q8: bool,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let (h, kvh, d) = (
            INKLING2_ATTN_HEADS,
            INKLING2_ATTN_KV_HEADS,
            INKLING2_ATTN_HEAD_DIM,
        );
        let Some(t) = fa2_target(&self.arch_caps) else {
            return Err(HipError::new(
                0,
                &format!(
                    "inkling2_attn_decode_fa2: gfx1201, gfx1100 and gfx1151 only, not {}",
                    self.arch
                ),
            ));
        };
        if q8 {
            if k_cache.len() != 1
                || v_cache.len() != 1
                || k_cache.iter().chain(v_cache).any(|t| {
                    t.buf.size() < INKLING2_Q8_ROW_BYTES
                        || t.buf.size() % INKLING2_Q8_ROW_BYTES != 0
                })
            {
                return Err(HipError::new(
                    0,
                    "inkling2_attn_decode_fa2_q8: need one Q8 K plane and one Q8 V plane \
                     (whole rows of 1088 bytes)",
                ));
            }
        } else if k_cache.len() != kvh || v_cache.len() != kvh {
            return Err(HipError::new(
                0,
                "inkling2_attn_decode_fa2: need 8 K and 8 V head planes",
            ));
        }
        if splits == 0 || splits > INKLING2_ATTN_MAX_SPLITS || n_kv == 0 {
            return Err(HipError::new(
                0,
                &format!("inkling2_attn_decode_fa2: splits {splits}, n_kv {n_kv}"),
            ));
        }
        let f32_len = |t: &GpuTensor| t.buf.size() / 4;
        let bias_ok = match &bias {
            Fa2Bias::Rows(b) => f32_len(b) >= h * n_kv,
            Fa2Bias::Rel {
                rel,
                table,
                sink,
                dists,
                n_rel,
                n_extent,
            } => {
                f32_len(rel) >= h * n_rel
                    && f32_len(table) >= n_rel * n_extent
                    && f32_len(sink) >= h
                    && dists.buf.size() >= n_kv * 4
            }
        };
        if f32_len(q) < h * d
            || f32_len(out) < h * d
            || !bias_ok
            || slots.buf.size() < n_kv * 4
            || f32_len(lse) < splits * h
            || f32_len(oacc) < splits * h * d
        {
            return Err(HipError::new(
                0,
                "inkling2_attn_decode_fa2: operand too small",
            ));
        }
        let (pm, ps, pk, rm, rs, rk, mm, ms, mk) = if q8 {
            (
                t.q8.plain.0,
                t.q8.plain.1,
                t.q8.partial,
                t.q8.relb.0,
                t.q8.relb.1,
                t.q8.partial_relb,
                t.plain.0,
                t.plain.1,
                t.merge,
            )
        } else {
            (
                t.plain.0,
                t.plain.1,
                t.partial,
                t.relb.0,
                t.relb.1,
                t.partial_relb,
                t.plain.0,
                t.plain.1,
                t.merge,
            )
        };
        let partial = match bias {
            Fa2Bias::Rows(_) => {
                self.ensure_kernel(pm, ps, pk)?;
                pk
            }
            Fa2Bias::Rel { .. } => {
                self.ensure_kernel(rm, rs, rk)?;
                rk
            }
        };
        self.ensure_kernel(mm, ms, mk)?;

        let q_ptr = q.buf.as_ptr();
        let (kp, vp) = if q8 {
            let head = |t: &GpuTensor| {
                KvPlanes(std::array::from_fn(|i| unsafe {
                    (t.buf.as_ptr() as *const u8).add(i * INKLING2_Q8_HEAD_BYTES) as *const c_void
                }))
            };
            (head(&k_cache[0]), head(&v_cache[0]))
        } else {
            (
                KvPlanes(std::array::from_fn(|i| {
                    k_cache[i].buf.as_ptr() as *const c_void
                })),
                KvPlanes(std::array::from_fn(|i| {
                    v_cache[i].buf.as_ptr() as *const c_void
                })),
            )
        };
        let slots_ptr = slots.buf.as_ptr();
        let lse_ptr = lse.buf.as_ptr();
        let oacc_ptr = oacc.buf.as_ptr();
        let out_ptr = out.buf.as_ptr();
        let n_kv_val = n_kv as i32;
        let splits_val = splits as i32;
        let isd = 1.0f32 / (d as f32).sqrt();
        // Bias operands: one pointer (rows), or rel / table / sink / dists
        // pointers then n_rel, n_extent.
        let (bias_ptrs, bias_ints): (Vec<*mut c_void>, Vec<i32>) = match &bias {
            Fa2Bias::Rows(b) => (vec![b.buf.as_ptr()], Vec::new()),
            Fa2Bias::Rel {
                rel,
                table,
                sink,
                dists,
                n_rel,
                n_extent,
            } => (
                vec![
                    rel.buf.as_ptr(),
                    table.buf.as_ptr(),
                    sink.buf.as_ptr(),
                    dists.buf.as_ptr(),
                ],
                vec![*n_rel as i32, *n_extent as i32],
            ),
        };
        let mut params: Vec<*mut c_void> = vec![
            &q_ptr as *const _ as *mut c_void,
            &kp as *const _ as *mut c_void,
            &vp as *const _ as *mut c_void,
        ];
        params.extend(bias_ptrs.iter().map(|p| p as *const _ as *mut c_void));
        params.extend(bias_ints.iter().map(|v| v as *const _ as *mut c_void));
        params.extend([
            &slots_ptr as *const _ as *mut c_void,
            &lse_ptr as *const _ as *mut c_void,
            &oacc_ptr as *const _ as *mut c_void,
            &n_kv_val as *const _ as *mut c_void,
            &splits_val as *const _ as *mut c_void,
            &isd as *const _ as *mut c_void,
        ]);
        self.launch_maybe_blob(
            partial,
            [splits as u32, kvh as u32, 1],
            [128, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(q_ptr);
                for p in kp.0.iter().chain(vp.0.iter()) {
                    b.push_ptr(*p);
                }
                for p in &bias_ptrs {
                    b.push_ptr(*p);
                }
                for v in &bias_ints {
                    b.push_i32(*v);
                }
                b.push_ptr(slots_ptr);
                b.push_ptr(lse_ptr);
                b.push_ptr(oacc_ptr);
                b.push_i32(n_kv_val);
                b.push_i32(splits_val);
                b.push_f32(isd);
                b
            },
        )?;
        let mut mparams: Vec<*mut c_void> = vec![
            &lse_ptr as *const _ as *mut c_void,
            &oacc_ptr as *const _ as *mut c_void,
            &out_ptr as *const _ as *mut c_void,
            &splits_val as *const _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            t.merge,
            [h as u32, 1, 1],
            [d as u32, 1, 1],
            0,
            &mut mparams,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(lse_ptr);
                b.push_ptr(oacc_ptr);
                b.push_ptr(out_ptr);
                b.push_i32(splits_val);
                b
            },
        )
    }
}

/// Operands of [`Gpu::inkling2_attn_decode_fa2_pos`]: the device-position
/// singleton FA2 decode attention. The live window comes from the device
/// position and the visit's constant ring size alone (`n = min(pos+1, ring)`,
/// oldest key position `pos+1-n`, physical slot `key_pos % ring`, relative
/// distance `n-1-j`); no slot/distance maps and no by-value live length.
///
/// `split_cap` is the immutable grid width: it MUST be at least
/// `inkling2_attn_fa2_splits(min(pos+1, ring))` for every position the
/// recording serves (the device cannot report a violation; splits past the cap
/// would be missing from the merge). `lse` / `oacc` are caller-owned scratch of
/// at least `split_cap * 24` / `split_cap * 24 * 128` F32.
pub struct Inkling2Fa2DecodePos<'a> {
    /// `[24, 128]` F32.
    pub q: &'a GpuTensor,
    /// Eight F16 `[ring, 128]` head planes each.
    pub k_cache: &'a [GpuTensor],
    pub v_cache: &'a [GpuTensor],
    /// `[24, n_rel]` F32 (clipped).
    pub rel: &'a GpuTensor,
    /// `[n_rel, n_extent]` F32.
    pub table: &'a GpuTensor,
    /// `[24]` F32.
    pub sink: &'a GpuTensor,
    pub lse: &'a GpuTensor,
    pub oacc: &'a GpuTensor,
    /// `[24, 128]` F32.
    pub out: &'a GpuTensor,
    pub addr: Inkling2DecodeAddr<'a>,
    pub n_rel: usize,
    pub n_extent: usize,
    pub split_cap: usize,
}

impl Gpu {
    /// Device-position split-KV FA2 decode attention for one Inkling-2 query
    /// row ([`Inkling2Fa2DecodePos`]). Bitwise
    /// [`Gpu::inkling2_attn_decode_fa2`] with [`Fa2Bias::Rel`] over the map
    /// of the same position and `splits = inkling2_attn_fa2_splits(n)`: the
    /// partial grid is `[split_cap, 8, 1]` (splits past the actual count
    /// return before touching LDS or scratch), the merge grid `[24, 1, 1]`;
    /// both derive the actual split count from the device position. Fails
    /// closed off gfx1201, gfx1100 and gfx1151.
    pub fn inkling2_attn_decode_fa2_pos(&mut self, a: &Inkling2Fa2DecodePos<'_>) -> HipResult<()> {
        if crate::owned_subst::active(crate::owned_subst::Subst::AttnPartial) {
            return self.inkling2_attn_decode_fa2_pos_owned(a);
        }
        self.inkling2_attn_decode_fa2_pos_impl(a, false, false)
    }

    /// [`Gpu::inkling2_attn_decode_fa2_pos`] over Q8_0 K/V: `a.k_cache` /
    /// `a.v_cache` are ONE-element slices, each the visit's Q8 plane of at
    /// least `ring_rows * 1088` bytes (shared Q8_0 layout `[ring][8][4][34]`,
    /// head stride 136 B). The merge kernel is the F16 module's.
    pub fn inkling2_attn_decode_fa2_pos_q8(
        &mut self,
        a: &Inkling2Fa2DecodePos<'_>,
    ) -> HipResult<()> {
        if crate::owned_subst::active(crate::owned_subst::Subst::AttnPartial) {
            return self.inkling2_attn_decode_fa2_pos_q8_owned(a);
        }
        self.inkling2_attn_decode_fa2_pos_impl(a, true, false)
    }

    /// [`Gpu::inkling2_attn_decode_fa2_pos`] with the OWNED partial
    /// ([`INKLING2_ATTN_FA2_PARTIAL_POS_OWN_GFX11`]): same operands, args
    /// struct, grid, kernarg bytes and results; the merge is the incumbent's.
    /// Called only by the owned decode collection. Fails closed off exact
    /// gfx1100, gfx1151 and gfx1201 (gfx1201 binds the flat object,
    /// [`INKLING2_ATTN_FA2_PARTIAL_POS_FLAT_GFX1201`]).
    pub fn inkling2_attn_decode_fa2_pos_owned(
        &mut self,
        a: &Inkling2Fa2DecodePos<'_>,
    ) -> HipResult<()> {
        self.inkling2_attn_decode_fa2_pos_impl(a, false, true)
    }

    /// [`Gpu::inkling2_attn_decode_fa2_pos_q8`] with the OWNED Q8_0 partial
    /// ([`INKLING2_ATTN_FA2_PARTIAL_POS_OWN_GFX11_Q8`]; on exact gfx1201
    /// [`INKLING2_ATTN_FA2_PARTIAL_POS_FLAT_GFX1201_Q8`]). Fails closed off
    /// exact gfx1100, gfx1151 and gfx1201.
    pub fn inkling2_attn_decode_fa2_pos_q8_owned(
        &mut self,
        a: &Inkling2Fa2DecodePos<'_>,
    ) -> HipResult<()> {
        self.inkling2_attn_decode_fa2_pos_impl(a, true, true)
    }

    fn inkling2_attn_decode_fa2_pos_impl(
        &mut self,
        a: &Inkling2Fa2DecodePos<'_>,
        q8: bool,
        owned: bool,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let bad = |m: String| {
            Err(HipError::new(
                0,
                &format!("inkling2_attn_decode_fa2_pos: {m}"),
            ))
        };
        let (h, kvh, d) = (
            INKLING2_ATTN_HEADS,
            INKLING2_ATTN_KV_HEADS,
            INKLING2_ATTN_HEAD_DIM,
        );
        let Some(t) = fa2_target(&self.arch_caps) else {
            return bad(format!(
                "gfx1201, gfx1100 and gfx1151 only, not {}",
                self.arch
            ));
        };
        // The owned objects: exact gfx1100 / gfx1151 (the own twins) or exact gfx1201 (the flat objects).
        if owned && crate::owned_subst::OwnedArch::of(&self.arch_caps).is_none() {
            return bad(format!(
                "owned partial: exact gfx1100, gfx1151 or gfx1201 only, not {}",
                self.arch
            ));
        }
        if q8 {
            if a.k_cache.len() != 1 || a.v_cache.len() != 1 {
                return bad("q8: need one Q8 K plane and one Q8 V plane".into());
            }
        } else if a.k_cache.len() != kvh || a.v_cache.len() != kvh {
            return bad("need 8 K and 8 V head planes".into());
        }
        let ring = a.addr.ring_rows as usize;
        let (n_rel, n_extent, cap) = (a.n_rel, a.n_extent, a.split_cap);
        if cap == 0 || cap > INKLING2_ATTN_MAX_SPLITS || ring == 0 || ring > i32::MAX as usize {
            return bad(format!("split_cap {cap}, ring_rows {ring}"));
        }
        if n_rel == 0 || n_rel > i32::MAX as usize || n_extent == 0 || n_extent > i32::MAX as usize
        {
            return bad(format!("n_rel {n_rel}, n_extent {n_extent}"));
        }
        let f32_len = |t: &GpuTensor| t.buf.size() / 4;
        let plane_bytes = if q8 {
            ring * INKLING2_Q8_ROW_BYTES
        } else {
            ring * d * 2
        };
        if f32_len(a.q) < h * d
            || f32_len(a.out) < h * d
            || f32_len(a.rel) < h * n_rel
            || f32_len(a.table) < n_rel * n_extent
            || f32_len(a.sink) < h
            || a.addr.pos.buf.size() < 4
            || f32_len(a.lse) < cap * h
            || f32_len(a.oacc) < cap * h * d
            || a.k_cache
                .iter()
                .chain(a.v_cache)
                .any(|t| t.buf.size() < plane_bytes)
        {
            return bad("operand too small".into());
        }
        let r9 = matches!(
            crate::owned_subst::OwnedArch::of(&self.arch_caps),
            Some(crate::owned_subst::OwnedArch::Gfx1201)
        );
        let (pm, ps, pk) = match (q8, owned, r9) {
            (false, false, _) => (t.pos.0, t.pos.1, t.partial_pos),
            (true, false, _) => (t.q8.pos.0, t.q8.pos.1, t.q8.partial_pos),
            (false, true, true) => (
                INKLING2_ATTN_FA2_POS_FLAT_GFX1201_MODULE,
                INKLING2_ATTN_FA2_POS_FLAT_GFX1201_HIP_SRC,
                INKLING2_ATTN_FA2_PARTIAL_POS_FLAT_GFX1201,
            ),
            (true, true, true) => (
                INKLING2_ATTN_FA2_POS_FLAT_GFX1201_Q8_MODULE,
                INKLING2_ATTN_FA2_POS_FLAT_GFX1201_Q8_HIP_SRC,
                INKLING2_ATTN_FA2_PARTIAL_POS_FLAT_GFX1201_Q8,
            ),
            (false, true, false) => (
                INKLING2_ATTN_FA2_POS_OWN_GFX11_MODULE,
                INKLING2_ATTN_FA2_POS_OWN_GFX11_HIP_SRC,
                INKLING2_ATTN_FA2_PARTIAL_POS_OWN_GFX11,
            ),
            (true, true, false) => (
                INKLING2_ATTN_FA2_POS_OWN_GFX11_Q8_MODULE,
                INKLING2_ATTN_FA2_POS_OWN_GFX11_Q8_HIP_SRC,
                INKLING2_ATTN_FA2_PARTIAL_POS_OWN_GFX11_Q8,
            ),
        };
        self.ensure_kernel(pm, ps, pk)?;
        self.ensure_kernel(t.pos.0, t.pos.1, t.merge_pos)?;
        let p = |t: &GpuTensor| t.buf.as_ptr() as *const c_void;
        let (lse_ptr, oacc_ptr, pos_ptr) = (p(a.lse), p(a.oacc), p(a.addr.pos));
        let isd = 1.0f32 / (d as f32).sqrt();
        let mut b = hip_bridge::KernargBlob::new();
        b.push_ptr(p(a.q));
        for planes in [a.k_cache, a.v_cache] {
            if q8 {
                let base = p(&planes[0]) as *const u8;
                for i in 0..kvh {
                    b.push_ptr(unsafe { base.add(i * INKLING2_Q8_HEAD_BYTES) } as *const c_void);
                }
            } else {
                for t in planes {
                    b.push_ptr(p(t));
                }
            }
        }
        b.push_ptr(p(a.rel));
        b.push_ptr(p(a.table));
        b.push_ptr(p(a.sink));
        b.push_ptr(pos_ptr);
        b.push_ptr(lse_ptr);
        b.push_ptr(oacc_ptr);
        b.push_i32(ring as i32);
        b.push_i32(n_rel as i32);
        b.push_i32(n_extent as i32);
        b.push_f32(isd);
        b.pad_to(16);
        self.launch_blob_recorded(
            pk,
            [cap as u32, kvh as u32, 1],
            [128, 1, 1],
            0,
            b.as_mut_slice(),
            ReplayLaunchBindings::NONE,
        )?;
        let mut m = hip_bridge::KernargBlob::new();
        m.push_ptr(lse_ptr);
        m.push_ptr(oacc_ptr);
        m.push_ptr(p(a.out));
        m.push_ptr(pos_ptr);
        m.push_i32(ring as i32);
        m.pad_to(16);
        self.launch_blob_recorded(
            t.merge_pos,
            [h as u32, 1, 1],
            [d as u32, 1, 1],
            0,
            m.as_mut_slice(),
            ReplayLaunchBindings::NONE,
        )
    }
}
