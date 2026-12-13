// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

// Inkling prefill expert producers, v2 (gfx1201, blocked A8 route, both KV codecs).
//
//   ink_pf_rotate_awq_slots_i8_v2  gate/up producer: per-slot per-expert AWQ divide + FWHT256 + block_i8_128
//                                  (twin of `ink_pf_rotate_awq_slots_i8` in gpu_prefill.rs)
//   ink_pf_situ_down_i8_v2         down producer: SiTU + per-expert AWQ + pad 1152 -> 1280 + FWHT256 + block_i8_128
//                                  (twin of `ffn_situ_grouped_rotate_i8_gfx1201`)
//
// Both are bit-identical to their twins (byte oracle: tests/prefill_producers_hw.rs). The arithmetic is the
// twin's; only data movement and divisions change, each under an exactness argument:
//   * FWHT butterflies: `p - v` / `v + p` are `fmaf(v, -1/+1, p)` (one rounding of the exact sum); the lane
//     exchanges are DPP row_xmask / permlanex16 instead of ds_swizzle. A wave whose transformed values are not
//     all finite re-runs the twin's arithmetic (NaN payload / overflow behaviour is the twin's by construction).
//   * quantizer divide: `x / d` with d in [2^-60, 2^60] is RN(x / d) by two residual corrections from the
//     correctly rounded reciprocal of d (Markstein); only rint() of it is used. Other d use the IEEE divide.
//   * SiTU gate divide `g / p0`: multiply by the exact reciprocal when p0 is a normal power of two.
//   * the padding half of the last group is zero: a row pair shares one wave, each row an independent 128-point
//     transform, the high 128 outputs are the low 128 values times the high half of signs2.
// Sign tables are exactly +-1.0 (`mq_signs1`/`mq_signs2`); the twin's `(a*s0) + (b*s1)` contraction is then exact.

#include <hip/hip_runtime.h>
// Shared exact helpers for the v2 prefill producers (lab copy).

// 4-byte aligned 16-byte load (activation / AWQ rows carry no 16-byte alignment guarantee).
typedef float pf_f4u __attribute__((ext_vector_type(4), aligned(4)));

struct block_i8_128 {
    float d;
    int s;
    signed char qs[128];
};

// DPP row_xmask: lane l reads lane (l ^ M) of its 16-lane row.
template <int M>
__device__ __forceinline__ float pf_xm_f32(float v) {
    return __int_as_float(
        __builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x160 | M, 0xF, 0xF, true));
}
template <int M>
__device__ __forceinline__ int pf_xm_i32(int v) {
    return __builtin_amdgcn_update_dpp(0, v, 0x160 | M, 0xF, 0xF, true);
}
// lane l reads lane l ^ 16 (wave32 row swap).
__device__ __forceinline__ float pf_x16_f32(float v) {
    return __int_as_float(__builtin_amdgcn_permlanex16(
        __float_as_int(v), __float_as_int(v), 0x76543210u, 0xfedcba98u, false, false));
}

// Signed butterfly: lane without the stride bit: v + p; with it: p - v.
// fmaf(v, +-1, p) is the single-rounded exact sum, i.e. bitwise v + p / p - v.
#define PF_BFLY(v, p, sg) (v) = fmaf((v), (sg), (p))

// FWHT, lane tid owns 8 consecutive elements; same butterfly order as mq_fwht256_lane (local strides 1,
// 2, 4 then lane strides 1..8, and 16 for the 256-point transform). FULL256 = false: 128 points per
// 16-lane row (the two rows of the wave are independent).
template <bool FULL256>
__device__ __forceinline__ void pf_fwht_lane(float (&v)[8], int tid) {
    float t;
    t = v[0]; v[0] = v[0] + v[1]; v[1] = t - v[1];
    t = v[2]; v[2] = v[2] + v[3]; v[3] = t - v[3];
    t = v[4]; v[4] = v[4] + v[5]; v[5] = t - v[5];
    t = v[6]; v[6] = v[6] + v[7]; v[7] = t - v[7];
    t = v[0]; v[0] = v[0] + v[2]; v[2] = t - v[2];
    t = v[1]; v[1] = v[1] + v[3]; v[3] = t - v[3];
    t = v[4]; v[4] = v[4] + v[6]; v[6] = t - v[6];
    t = v[5]; v[5] = v[5] + v[7]; v[7] = t - v[7];
    t = v[0]; v[0] = v[0] + v[4]; v[4] = t - v[4];
    t = v[1]; v[1] = v[1] + v[5]; v[5] = t - v[5];
    t = v[2]; v[2] = v[2] + v[6]; v[6] = t - v[6];
    t = v[3]; v[3] = v[3] + v[7]; v[7] = t - v[7];
#define PF_STAGE(EXPR_P, BIT)                                                         \
    {                                                                                 \
        const float sg = (tid & (BIT)) ? -1.0f : 1.0f;                                \
        float p0 = EXPR_P(v[0]), p1 = EXPR_P(v[1]), p2 = EXPR_P(v[2]), p3 = EXPR_P(v[3]); \
        float p4 = EXPR_P(v[4]), p5 = EXPR_P(v[5]), p6 = EXPR_P(v[6]), p7 = EXPR_P(v[7]); \
        PF_BFLY(v[0], p0, sg); PF_BFLY(v[1], p1, sg); PF_BFLY(v[2], p2, sg); PF_BFLY(v[3], p3, sg); \
        PF_BFLY(v[4], p4, sg); PF_BFLY(v[5], p5, sg); PF_BFLY(v[6], p6, sg); PF_BFLY(v[7], p7, sg); \
    }
#define PF_XM1(x) pf_xm_f32<1>(x)
#define PF_XM2(x) pf_xm_f32<2>(x)
#define PF_XM4(x) pf_xm_f32<4>(x)
#define PF_XM8(x) pf_xm_f32<8>(x)
    PF_STAGE(PF_XM1, 1)
    PF_STAGE(PF_XM2, 2)
    PF_STAGE(PF_XM4, 4)
    PF_STAGE(PF_XM8, 8)
    if (FULL256) PF_STAGE(pf_x16_f32, 16)
#undef PF_XM1
#undef PF_XM2
#undef PF_XM4
#undef PF_XM8
#undef PF_STAGE
}

// The twin's butterflies (ds_swizzle, branch on the stride bit): run only when the fast transform produced a
// non-finite value, so overflow / NaN payload behaviour is the twin's.
__device__ __forceinline__ void pf_fwht_ref(float (&v)[8], int tid) {
    float t;
    t = v[0]; v[0] = v[0] + v[1]; v[1] = t - v[1];
    t = v[2]; v[2] = v[2] + v[3]; v[3] = t - v[3];
    t = v[4]; v[4] = v[4] + v[5]; v[5] = t - v[5];
    t = v[6]; v[6] = v[6] + v[7]; v[7] = t - v[7];
    t = v[0]; v[0] = v[0] + v[2]; v[2] = t - v[2];
    t = v[1]; v[1] = v[1] + v[3]; v[3] = t - v[3];
    t = v[4]; v[4] = v[4] + v[6]; v[6] = t - v[6];
    t = v[5]; v[5] = v[5] + v[7]; v[7] = t - v[7];
    t = v[0]; v[0] = v[0] + v[4]; v[4] = t - v[4];
    t = v[1]; v[1] = v[1] + v[5]; v[5] = t - v[5];
    t = v[2]; v[2] = v[2] + v[6]; v[6] = t - v[6];
    t = v[3]; v[3] = v[3] + v[7]; v[7] = t - v[7];
#define PF_HB(x, pat, str) do { \
        float _p = __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), (pat))); \
        if (tid & (str)) { (x) = _p - (x); } else { (x) = (x) + _p; } \
    } while (0)
#define PF_HB8(pat, str) PF_HB(v[0],pat,str); PF_HB(v[1],pat,str); PF_HB(v[2],pat,str); PF_HB(v[3],pat,str); \
                         PF_HB(v[4],pat,str); PF_HB(v[5],pat,str); PF_HB(v[6],pat,str); PF_HB(v[7],pat,str)
    PF_HB8(0x041F, 1); PF_HB8(0x081F, 2); PF_HB8(0x101F, 4); PF_HB8(0x201F, 8); PF_HB8(0x401F, 16);
#undef PF_HB8
#undef PF_HB
}

// RN(a / b) from r = RN(1 / b) (callers guarantee b, r normal and the quotient in
// range): two residual corrections (Markstein), each an exactly representable
// fma residual.
__device__ __forceinline__ float pf_div_rn(float a, float b, float r) {
    float q = a * r;
    float e = fmaf(-q, b, a);
    q = fmaf(e, r, q);
    e = fmaf(-q, b, a);
    return fmaf(e, r, q);
}

// block_i8_128 emit of the producer-final values f[0..7] of lane `lane` (16-lane DPP row =
// one 128 block). Bit-identical to the standalone quantizer. d range guard: the
// reciprocal path needs d in [2^-60, 2^60]; otherwise the IEEE divides run.
__device__ __forceinline__ void pf_emit_i8(const float (&x)[8], block_i8_128* __restrict__ out_base,
                                           long long block_stride, int group, int slot, int lane) {
    float amax = fmaxf(fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3]))),
                       fmaxf(fmaxf(fabsf(x[4]), fabsf(x[5])), fmaxf(fabsf(x[6]), fabsf(x[7]))));
    amax = fmaxf(amax, pf_xm_f32<8>(amax));
    amax = fmaxf(amax, pf_xm_f32<4>(amax));
    amax = fmaxf(amax, pf_xm_f32<2>(amax));
    amax = fmaxf(amax, pf_xm_f32<1>(amax));
    const bool zero = amax == 0.0f;
    const float d = zero ? 0.0f : __fdiv_rn(amax, 127.0f);
    int q[8];
    int s = 0;
    if (d >= 0x1p-60f && d <= 0x1p60f) {
        // y = x * RN(1/d) is within 2.3e-5 of RN(x / d) (|x / d| <= 127.00001); when y is at least 1e-4 away
        // from a rounding tie, rint(RN(x / d)) = rint(y). (y - rint(y) is exact: Sterbenz.) Lanes near a tie
        // take the exactly rounded quotient (two Markstein corrections from the correctly rounded reciprocal).
        const float rd = 1.0f / d;
        float k[8];
        float tmax = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float y = x[e] * rd;
            k[e] = rintf(y);
            tmax = fmaxf(tmax, fabsf(y - k[e]));
        }
        if (tmax >= 0.4999f) {
#pragma unroll
            for (int e = 0; e < 8; ++e) k[e] = rintf(pf_div_rn(x[e], d, rd));
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float qf = fminf(fmaxf(k[e], -127.0f), 127.0f);
            q[e] = (int)qf;
            s += q[e];
        }
    } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float qf = zero ? 0.0f : fminf(fmaxf(rintf(__fdiv_rn(x[e], d)), -127.0f), 127.0f);
            q[e] = (int)qf;
            s += q[e];
        }
    }
    s += pf_xm_i32<8>(s);
    s += pf_xm_i32<4>(s);
    s += pf_xm_i32<2>(s);
    s += pf_xm_i32<1>(s);
    const unsigned lo = ((unsigned)q[0] & 255u) | (((unsigned)q[2] & 255u) << 8)
                      | (((unsigned)q[4] & 255u) << 16) | ((unsigned)q[6] << 24);
    const unsigned hi = ((unsigned)q[1] & 255u) | (((unsigned)q[3] & 255u) << 8)
                      | (((unsigned)q[5] & 255u) << 16) | ((unsigned)q[7] << 24);
    block_i8_128* out = out_base + (long long)(2 * group + (lane >> 4)) * block_stride + slot;
    const int j = lane & 15;
    reinterpret_cast<uint2*>(out->qs)[j] = make_uint2(lo, hi);
    if (j == 0) {
        *reinterpret_cast<uint2*>(out) = make_uint2(__float_as_uint(d), (unsigned)s);
    }
}

// GU producer v2, expert-sorted (twin of `ink_pf_rotate_awq_slots_i8`): wave = (tile of block_m grouped rows of
// one expert, 256-group). The expert's AWQ row, its correctly rounded reciprocal and the sign slices are loaded /
// formed once per wave and reused for every row of the tile; each row is the twin's per-slot arithmetic and its
// sidecar blocks land at the slot's own position (sidecar block (2 * group + half) * n_slots + slot). Slots whose
// expert id is outside [0, n_exp) have no grouped row (`inverse_perm[slot] < 0`): the extra waves write the twin's
// zero blocks for them. Needs the scatter tables (sorted_slot_index, expert_tile_ids, inverse_perm).
extern "C" __launch_bounds__(32, 16)
__global__ void ink_pf_rotate_awq_sorted_i8_v2(
    const float* __restrict__ x_in,
    block_i8_128* __restrict__ y,
    const unsigned long long* __restrict__ scale_ptrs,
    const int* __restrict__ sorted_slot_index,
    const int* __restrict__ expert_tile_ids,
    const int* __restrict__ inverse_perm,
    const float* __restrict__ signs1,
    const float* __restrict__ signs2,
    int K, int n_exp, int top_k, int n_slots, int m_total, int block_m)
{
    const int tid = threadIdx.x;
    const int groups_total = K / 256;
    const int tiles = m_total / block_m;
    const unsigned bx = blockIdx.x;
    const long long main_waves = (long long)tiles * groups_total;
    if ((long long)bx >= main_waves) {
        // unrouted slots (expert id outside [0, n_exp)): the twin writes the zero row's blocks.
        const int slot = (int)((long long)bx - main_waves) * 32 + tid;
        if (slot < n_slots && inverse_perm[slot] < 0) {
            for (int blk = 0; blk < K / 128; ++blk) {
                uint2* o = reinterpret_cast<uint2*>(y + (long long)blk * n_slots + slot);
#pragma unroll
                for (int w = 0; w < 17; ++w) o[w] = make_uint2(0u, 0u);
            }
        }
        return;
    }
    const int tile = (int)(bx / (unsigned)groups_total);
    const int group = (int)(bx - (unsigned)tile * (unsigned)groups_total);
    const int e_id = expert_tile_ids[tile];
    if (e_id < 0 || e_id >= n_exp) return;
    const float* __restrict__ awq = reinterpret_cast<const float*>(scale_ptrs[e_id]);
    const int d0 = tid * 8;
    const int base = group * 256 + d0;
    const pf_f4u aa = *reinterpret_cast<const pf_f4u*>(awq + base);
    const pf_f4u ab = *reinterpret_cast<const pf_f4u*>(awq + base + 4);
    const float4 sa = *reinterpret_cast<const float4*>(signs1 + d0);
    const float4 sb = *reinterpret_cast<const float4*>(signs1 + d0 + 4);
    const float4 ta = *reinterpret_cast<const float4*>(signs2 + d0);
    const float4 tb = *reinterpret_cast<const float4*>(signs2 + d0 + 4);
    const float av[8] = {aa.x, aa.y, aa.z, aa.w, ab.x, ab.y, ab.z, ab.w};
    const float sv[8] = {sa.x, sa.y, sa.z, sa.w, sb.x, sb.y, sb.z, sb.w};
    float tv[8] = {ta.x, ta.y, ta.z, ta.w, tb.x, tb.y, tb.z, tb.w};
#pragma unroll
    for (int e = 0; e < 8; ++e) tv[e] *= 0.0625f;
    float rv[8];
    bool a_ok = true;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        rv[e] = 1.0f / av[e];
        a_ok = a_ok && (fabsf(av[e]) >= 0x1p-40f) && (fabsf(av[e]) <= 0x1p40f);
    }
    const bool wave_a_ok = __builtin_amdgcn_ballot_w32(!a_ok) == 0;
    for (int rr = 0; rr < block_m; ++rr) {
        const int flat = sorted_slot_index[tile * block_m + rr];
        if (flat < 0 || flat >= n_slots) continue;
        const float* __restrict__ xr = x_in + (long long)(flat / top_k) * K + base;
        const pf_f4u xa = *reinterpret_cast<const pf_f4u*>(xr);
        const pf_f4u xb = *reinterpret_cast<const pf_f4u*>(xr + 4);
        const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        float v[8];
        bool slow = !wave_a_ok;
        if (!slow) {
            const float mn = fminf(fminf(fminf(fabsf(xv[0]), fabsf(xv[1])), fminf(fabsf(xv[2]), fabsf(xv[3]))),
                                   fminf(fminf(fabsf(xv[4]), fabsf(xv[5])), fminf(fabsf(xv[6]), fabsf(xv[7]))));
            const float mx = fmaxf(fmaxf(fmaxf(fabsf(xv[0]), fabsf(xv[1])), fmaxf(fabsf(xv[2]), fabsf(xv[3]))),
                                   fmaxf(fmaxf(fabsf(xv[4]), fabsf(xv[5])), fmaxf(fabsf(xv[6]), fabsf(xv[7]))));
            slow = __builtin_amdgcn_ballot_w32(!(mn >= 0x1p-60f) || !(mx <= 0x1p60f)) != 0;
        }
        if (!slow) {
#pragma unroll
            for (int e = 0; e < 8; ++e) v[e] = pf_div_rn(xv[e], av[e], rv[e]) * sv[e];
            pf_fwht_lane<true>(v, tid);
            slow = __builtin_amdgcn_ballot_w32(!(fabsf(v[0]) <= 3.4028234663852886e38f)) != 0;
        }
        if (slow) {
#pragma unroll
            for (int e = 0; e < 8; ++e) v[e] = (xv[e] / av[e]) * sv[e];
            pf_fwht_ref(v, tid);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) v[e] = v[e] * tv[e];
        pf_emit_i8(v, y, n_slots, group, flat, tid);
    }
}

// Down producer v2 (SiTU, per-expert AWQ table, no x_out, round flags off).
// Host contract (gpu_prefill.rs): logical_n % 256 == 128, phys_n == logical_n + 128, m_total even,
// round_inputs = round_output = false, awq table present.
// Reference (bit identity target): ffn_situ_grouped_rotate_i8_gfx1201.
//
// Waves run from the last grouped row to the first: the gate/up GEMM wrote the F32 rows in ascending order
// and the highest rows are the ones still in the infinity cache (the order changes no byte).
//
// Grid: m_total * (logical_n / 256) full-group waves (one grouped row, one 256-column group each), then
// m_total / 2 tail waves: rows (2i, 2i + 1) (same expert tile: block_m is even) share a wave, lanes 0-15 the
// first row, lanes 16-31 the second, columns logical_n - 128 .. logical_n - 1 live, the 128 padding columns
// of the last group are exact zeros.

// The reference's arithmetic for one (row, 256-group) with the full 32-lane FWHT, quantizer IEEE divides.
static __device__ __forceinline__ void pf_dn_ref_group(
    const float* __restrict__ y_grouped, const float* __restrict__ scale,
    const float* __restrict__ signs1, const float* __restrict__ signs2,
    block_i8_128* __restrict__ x_i8,
    int g_row, int flat, bool zero_row, int group,
    int logical_n, int total_slots, float p0, float p1, int lane)
{
    const int d0 = lane * 8;
    const int base = group * 256 + d0;
    float r[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) r[e] = 0.0f;
    if (!zero_row) {
        if (base < logical_n) {
            const float* yg = y_grouped + (long long)g_row * 2 * logical_n + base;
            const float4 ga = *reinterpret_cast<const float4*>(yg);
            const float4 gb = *reinterpret_cast<const float4*>(yg + 4);
            const float4 ua = *reinterpret_cast<const float4*>(yg + logical_n);
            const float4 ub = *reinterpret_cast<const float4*>(yg + logical_n + 4);
            const float gv[8] = {ga.x, ga.y, ga.z, ga.w, gb.x, gb.y, gb.z, gb.w};
            const float uv[8] = {ua.x, ua.y, ua.z, ua.w, ub.x, ub.y, ub.z, ub.w};
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float g = gv[e];
                const float u = uv[e];
                const float sig = 1.0f / (1.0f + expf(-g));
                const float gate = (p0 * tanhf(g / p0)) * sig;
                const float value = p1 * tanhf(u / p1);
                r[e] = gate * value;
            }
        }
        if (scale != nullptr) {
#pragma unroll
            for (int e = 0; e < 8; ++e) r[e] = r[e] / scale[base + e];
        }
    }
    float v[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) v[e] = r[e] * signs1[d0 + e];
    float t;
    t = v[0]; v[0] = v[0] + v[1]; v[1] = t - v[1];
    t = v[2]; v[2] = v[2] + v[3]; v[3] = t - v[3];
    t = v[4]; v[4] = v[4] + v[5]; v[5] = t - v[5];
    t = v[6]; v[6] = v[6] + v[7]; v[7] = t - v[7];
    t = v[0]; v[0] = v[0] + v[2]; v[2] = t - v[2];
    t = v[1]; v[1] = v[1] + v[3]; v[3] = t - v[3];
    t = v[4]; v[4] = v[4] + v[6]; v[6] = t - v[6];
    t = v[5]; v[5] = v[5] + v[7]; v[7] = t - v[7];
    t = v[0]; v[0] = v[0] + v[4]; v[4] = t - v[4];
    t = v[1]; v[1] = v[1] + v[5]; v[5] = t - v[5];
    t = v[2]; v[2] = v[2] + v[6]; v[6] = t - v[6];
    t = v[3]; v[3] = v[3] + v[7]; v[7] = t - v[7];
#define PF_HB(x, pat, str) do { \
        float _p = __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), (pat))); \
        if (lane & (str)) { (x) = _p - (x); } else { (x) = (x) + _p; } \
    } while (0)
#define PF_HB8(pat, str) PF_HB(v[0],pat,str); PF_HB(v[1],pat,str); PF_HB(v[2],pat,str); PF_HB(v[3],pat,str); \
                         PF_HB(v[4],pat,str); PF_HB(v[5],pat,str); PF_HB(v[6],pat,str); PF_HB(v[7],pat,str)
    PF_HB8(0x041F, 1); PF_HB8(0x081F, 2); PF_HB8(0x101F, 4); PF_HB8(0x201F, 8); PF_HB8(0x401F, 16);
#undef PF_HB8
#undef PF_HB
    float f[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) f[e] = v[e] * 0.0625f * signs2[d0 + e];
    float amax = fmaxf(fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))),
                       fmaxf(fmaxf(fabsf(f[4]), fabsf(f[5])), fmaxf(fabsf(f[6]), fabsf(f[7]))));
    amax = fmaxf(amax, pf_xm_f32<8>(amax));
    amax = fmaxf(amax, pf_xm_f32<4>(amax));
    amax = fmaxf(amax, pf_xm_f32<2>(amax));
    amax = fmaxf(amax, pf_xm_f32<1>(amax));
    const bool zero = amax == 0.0f;
    const float d = zero ? 0.0f : __fdiv_rn(amax, 127.0f);
    int q[8];
    int s = 0;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float qf = zero ? 0.0f : fminf(fmaxf(rintf(__fdiv_rn(f[e], d)), -127.0f), 127.0f);
        q[e] = (int)qf;
        s += q[e];
    }
    s += pf_xm_i32<8>(s);
    s += pf_xm_i32<4>(s);
    s += pf_xm_i32<2>(s);
    s += pf_xm_i32<1>(s);
    const unsigned lo = ((unsigned)q[0] & 255u) | (((unsigned)q[2] & 255u) << 8)
                      | (((unsigned)q[4] & 255u) << 16) | ((unsigned)q[6] << 24);
    const unsigned hi = ((unsigned)q[1] & 255u) | (((unsigned)q[3] & 255u) << 8)
                      | (((unsigned)q[5] & 255u) << 16) | ((unsigned)q[7] << 24);
    block_i8_128* out = x_i8 + (long long)(2 * group + (lane >> 4)) * total_slots + flat;
    const int j = lane & 15;
    reinterpret_cast<uint2*>(out->qs)[j] = make_uint2(lo, hi);
    if (j == 0) *reinterpret_cast<uint2*>(out) = make_uint2(__float_as_uint(d), (unsigned)s);
}

extern "C" __global__ __launch_bounds__(32, 16) void ink_pf_situ_down_i8_v2(
    const float* __restrict__ y_grouped, const int* __restrict__ sorted_slot_index,
    const int* __restrict__ expert_tile_ids, const unsigned long long* __restrict__ awq_table,
    const float* __restrict__ signs1, const float* __restrict__ signs2,
    block_i8_128* __restrict__ x_i8,
    int m_total, int block_m, int logical_n, int n_experts, int total_slots,
    float p0, float p1)
{
    const int lane = threadIdx.x;
    const int full_groups = logical_n / 256;
    const long long full_waves = (long long)m_total * full_groups;
    const unsigned bx = blockIdx.x;
    const bool full = (long long)bx < full_waves;
    int g_row, group, fa, fb = -1;
    if (full) {
        const int ridx = (int)(bx / (unsigned)full_groups);
        group = (int)(bx - (unsigned)ridx * (unsigned)full_groups);
        g_row = m_total - 1 - ridx;
        fa = sorted_slot_index[g_row];
        if (fa < 0 || fa >= total_slots) return;
    } else {
        g_row = (m_total / 2 - 1 - (int)((long long)bx - full_waves)) * 2;
        group = full_groups;
        fa = sorted_slot_index[g_row];
        fb = sorted_slot_index[g_row + 1];
        if (fa < 0 || fa >= total_slots) fa = -1;
        if (fb < 0 || fb >= total_slots) fb = -1;
        if (fa < 0 && fb < 0) return;
    }
    const int e_id = expert_tile_ids[g_row / block_m];
    const float* scale = nullptr;
    if (e_id >= 0 && e_id < n_experts) scale = reinterpret_cast<const float*>(awq_table[e_id]);

    bool ok = false;
    if (scale != nullptr) {
        // Per-lane row / column: full wave = (g_row, lane 8 columns of the group); tail wave = lane half h is
        // row g_row + h, 16 lanes x 8 columns.
        const int half = lane >> 4;
        const int j = lane & 15;
        const int row = full ? g_row : g_row + half;
        const int flat = full ? fa : (half ? fb : fa);
        const int sidx = full ? lane * 8 : j * 8;                  // index into the 256-entry sign tables
        const int col0 = group * 256 + sidx;
        const bool p0_pow2 = ((__float_as_uint(p0) & 0x007fffffu) == 0u) &&
                             (((__float_as_uint(p0) >> 23) & 255u) - 1u < 253u);
        const float rp0 = 1.0f / p0;
        float v[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = 0.0f;
        if (flat >= 0) {
            const float* yg = y_grouped + (long long)row * 2 * logical_n + col0;
            const float4 ga = *reinterpret_cast<const float4*>(yg);
            const float4 gb = *reinterpret_cast<const float4*>(yg + 4);
            const float4 ua = *reinterpret_cast<const float4*>(yg + logical_n);
            const float4 ub = *reinterpret_cast<const float4*>(yg + logical_n + 4);
            const float4 ca = *reinterpret_cast<const float4*>(scale + col0);
            const float4 cb = *reinterpret_cast<const float4*>(scale + col0 + 4);
            const float gv[8] = {ga.x, ga.y, ga.z, ga.w, gb.x, gb.y, gb.z, gb.w};
            const float uv[8] = {ua.x, ua.y, ua.z, ua.w, ub.x, ub.y, ub.z, ub.w};
            const float cv[8] = {ca.x, ca.y, ca.z, ca.w, cb.x, cb.y, cb.z, cb.w};
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float g = gv[k];
                const float u = uv[k];
                const float sig = 1.0f / (1.0f + expf(-g));
                float ga_;
                if (p0_pow2) ga_ = g * rp0; else ga_ = g / p0;
                const float gate = (p0 * tanhf(ga_)) * sig;
                const float value = p1 * tanhf(u / p1);
                v[k] = (gate * value) / cv[k];
            }
        }
        const float4 sa = *reinterpret_cast<const float4*>(signs1 + sidx);
        const float4 sb = *reinterpret_cast<const float4*>(signs1 + sidx + 4);
        const float sv[8] = {sa.x, sa.y, sa.z, sa.w, sb.x, sb.y, sb.z, sb.w};
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = v[k] * sv[k];
        if (full) pf_fwht_lane<true>(v, lane); else pf_fwht_lane<false>(v, lane);
        const bool bad = !(fabsf(v[0]) <= 3.4028234663852886e38f);
        if (!__builtin_amdgcn_ballot_w32(bad)) {
            ok = true;
            const float4 ta = *reinterpret_cast<const float4*>(signs2 + sidx);
            const float4 tb = *reinterpret_cast<const float4*>(signs2 + sidx + 4);
            const float tv[8] = {ta.x, ta.y, ta.z, ta.w, tb.x, tb.y, tb.z, tb.w};
            float f[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) f[k] = v[k] * (0.0625f * tv[k]);
            if (full) {
                pf_emit_i8(f, x_i8, total_slots, group, flat, lane);
            } else {
                // The 256-point transform of [x128 | 0]: both halves hold the 128-point result; the high half
                // takes signs2[128 + sidx ...].
                const float4 ha = *reinterpret_cast<const float4*>(signs2 + 128 + sidx);
                const float4 hb = *reinterpret_cast<const float4*>(signs2 + 128 + sidx + 4);
                const float hv[8] = {ha.x, ha.y, ha.z, ha.w, hb.x, hb.y, hb.z, hb.w};
                float h[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) h[k] = v[k] * (0.0625f * hv[k]);
                if (flat >= 0) {
                    pf_emit_i8(f, x_i8, total_slots, group, flat, j);        // block 2 * group
                    pf_emit_i8(h, x_i8, total_slots, group, flat, 16 + j);   // block 2 * group + 1
                }
            }
        }
    }
    if (!ok) {
        // The reference arithmetic, one row at a time on all 32 lanes.
        const bool zero_row = (scale == nullptr);
#pragma unroll 1
        for (int rr = 0; rr < (full ? 1 : 2); ++rr) {
            const int flat_r = rr ? fb : fa;
            if (flat_r >= 0) {
                pf_dn_ref_group(y_grouped, scale, signs1, signs2, x_i8, g_row + rr, flat_r, zero_row, group,
                                logical_n, total_slots, p0, p1, lane);
            }
        }
    }
}
