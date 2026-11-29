// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.
//
// Inkling-2 blocked (multi-row) causal prefill attention for packed fwht4-K +
// lloyd4-V records, FA2, gfx1100 wave32. Same score contract and online-softmax
// schedule as the F16 gfx11 kernel; K/V records dequantize during the shared
// tile fill.
//
// NOTE on `TURBO_C4`: the centroid table lives in `kernels/src/turbo_common.h`,
// which the launcher prepends to this source at build time (the runtime hipcc
// has no `-I kernels/src`, so this file must NOT `#include` it here —
// `rdna-compute/src/inkling2_attention_prefill.rs` builds the module with
// `concat!(include_str!(turbo_common.h), include_str!(this file))`).
//
//   * gfx11 F16 16x16x16 takes `half16` A/B operands that are REPLICATED across
//     lane halves (lane = 16*kg + ml carries row/column `ml`, all 16 K
//     elements, in both halves) and returns C rows `2*j + kg` in accumulator
//     `j` of the lane (gfx12: `8*kg + j`, 8-element K halves in lane bit 4).
//   * The row/column assignment of an operand is free, so the A operands are
//     built with the lane-row permutation `pi(m) = 8*(m & 1) + (m >> 1)`:
//     K fragment row `m` holds key `pi(m)` of the 16-key subtile, V fragment
//     row `m` holds channel `pi(m)` of the 16-channel chunk. Then C row
//     `2*j + kg` is key (channel) `8*kg + j`, i.e. lane `(ml, kg)` owns the
//     SAME keys / output channels as the gfx12 lane: the mask, relative-bias,
//     online-softmax and output code below is the gfx12 code, expression for
//     expression.
//   * The P operand of `O += V * P` needs all 16 keys of the subtile in every
//     lane: the own 8 hi/lo probabilities plus the partner half-wave's
//     (v_permlanex16), ordered `[keys 0..7 | keys 8..15]`.
//
// Score contract (identical to the decode route on the same operands):
// `dot(Q_h,K_j)/sqrt(128) + (sum_r table[r,d] * R[h,r] - sink[h])` with
// `d = pos - j`; the relative term is zero for `d >= n_extent`. The sink is
// the synthetic zero-score zero-value key: the online state starts at
// `m = 0, l = 1, O = 0`. Q and P enter the WMMA as hi/lo f16 pairs.
//
// FWHT rotation: K and V records hold FWHT-rotated coefficients, so the Q
// rows this kernel reads are already rotated (the host runs the Q
// pre-convert once before this launch) and the O rows it writes stay in
// rotated space (the host runs the O post-invert once after).
//
// Key addressing: logical key `j` of the block starting at `pos0` reads the
// block's own 68-byte fwht4/lloyd4 staging planes when `j >= pos0` and the
// visit's 68-byte cache slot `j % ring_rows` otherwise. Query row `i` sees
// `[max(0, pos - window + 1), pos]` (`window = 0`: full causal).
// Output `out [rows, 24, 128]` F32.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#define IH 24
#define IKV 8
#define ID 128
#define IGQA 3
#define NQT 4
#define QROWS (16 * NQT)
#define NT (32 * IGQA * NQT)
#define KT 32
#define NREL 16
#define TBR 128   // relative-table ring columns: >= QROWS + 2 * KT - 1, a power of two
#define TBS 20    // ring column stride in floats: 16 channels + 4 pad (conflict-free b128 reads)
#define VTH 128   // threads staging V (4 keys x 8 channels each)
#define KPER (512 / (NT - VTH))
#define NPF (KPER > 4 ? KPER : 4)
#define TPER ((NREL * KT + NT - 1) / NT)

typedef _Float16 __attribute__((ext_vector_type(16))) half16_t;
typedef _Float16 __attribute__((ext_vector_type(8))) half8_t;
typedef _Float16 __attribute__((ext_vector_type(4))) half4_t;
typedef float __attribute__((ext_vector_type(8))) float8_t;
typedef float __attribute__((ext_vector_type(4))) float4_t;
typedef unsigned __attribute__((ext_vector_type(4))) u4_t;
typedef unsigned __attribute__((ext_vector_type(8))) u8_t;

struct KvPlanes {
    const unsigned char* p[8];
};

// LDS fragment planes, in half16 units, per buffer:
//   K [0,256):   Kfrag(sub,dc,ml)[e] = K[key = sub*16 + pi(ml)][dim = dc*16 + e]
//   V [256,512): Vfrag(sub,dc,ml)[e] = V[key = sub*16 + e][dim = dc*16 + pi(ml)]
// (pi(m) = 8*(m&1) + (m>>1); pi^-1(r) = 2*(r&7) + (r>>3).)
__device__ __forceinline__ int ip_inv(int r)
{
    return 2 * (r & 7) + (r >> 3);
}
__device__ __forceinline__ int ip_kfrag(int sub, int dc, int ml)
{
    return (dc * 2 + sub) * 16 + ml;
}
__device__ __forceinline__ int ip_vfrag(int sub, int dc, int ml)
{
    return (sub * 8 + dc) * 16 + ml;
}

// One 68-byte fwht4/lloyd4 record: f32 cnorm, then 64 nibble codes, low
// nibble first. Dequantization is `cnorm * TURBO_C4[code]` cast to F16, the
// same fill precision as the scalar fwht4/lloyd4 decode attention.
__device__ __forceinline__ half8_t ip_load(const unsigned char* sb, const unsigned char* cb,
    int j, int jhi, int c, int pos0, int ring_rows)
{
    half8_t x = {0, 0, 0, 0, 0, 0, 0, 0};
    if (j <= jhi) {
        const unsigned char* row = j >= pos0
            ? sb + (size_t)(j - pos0) * 68
            : cb + (size_t)(j % ring_rows) * 68;
        const float cnorm = *(const float*)row;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned char code = row[4+c*4+(i>>1)];
            int q = (i & 1) ? (code >> 4) : (code & 0xF);
            x[i] = (_Float16)(cnorm * TURBO_C4[q]);
        }
    }
    return x;
}

// Relative-term dot for distance d (caller guarantees 0 <= d < n_extent).
__device__ __forceinline__ float ip_rel(const float* TB, int d, const float* R)
{
    const float4_t* t = (const float4_t*)(TB + (d & (TBR - 1)) * TBS);
    float v = 0.0f;
#pragma unroll
    for (int q4 = 0; q4 < 4; ++q4) {
        const float4_t w = t[q4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            v += w[i] * R[q4 * 4 + i];
    }
    return v;
}

// This lane's 8 probabilities (keys 8*kg + j) widened to the 16-key B operand
// `[keys 0..7 | keys 8..15]`, identical in both lane halves.
__device__ __forceinline__ half16_t ip_p16(half8_t own, int kg)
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

// Grid (ceil(rows / 64), 8), block 384: wave w owns Q head 3*kv_h + w%3 over
// query subtile w/3 (16 rows).
extern "C" __global__ __launch_bounds__(NT, 1) void inkling2_attn_fa2_prefill_fwht4_gfx1100(
    const float* __restrict__ q,
    const float* __restrict__ rel,
    const float* __restrict__ sinks,
    const float* __restrict__ table,
    KvPlanes kc,
    KvPlanes vc,
    KvPlanes ks,
    KvPlanes vs,
    float* __restrict__ out,
    int n_rows,
    int pos0,
    int window,
    int ring_rows,
    int n_extent,
    float inv_sqrt_d)
{
    const int kv_h = (int)blockIdx.y;
    // Longest-first: the last query tile has the longest causal key range.
    const int q0 = ((int)gridDim.x - 1 - (int)blockIdx.x) * QROWS;
    if (kv_h >= IKV || q0 >= n_rows)
        return;
    const int tid = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int ml = lane & 15;
    const int kg = lane >> 4;
    const int hsub = wave % IGQA;
    const int qt = wave / IGQA;
    const int h = IGQA * kv_h + hsub;
    const int qi = q0 + qt * 16 + ml;
    const bool qlive = qi < n_rows;
    const int qpos = pos0 + qi;
    const int qlo = window > 0 ? max(0, qpos - window + 1) : 0;

    __shared__ half16_t KV16[2][512];         // per buffer: K frags [0,256), V frags [256,512)
    __shared__ float TB[TBR * TBS];           // relative-table ring: column d at (d & 127) * 20

    const unsigned char* kcb = kc.p[kv_h];
    const unsigned char* vcb = vc.p[kv_h];
    const unsigned char* ksb = ks.p[kv_h];
    const unsigned char* vsb = vs.p[kv_h];

    half16_t qhi[8];
    half16_t qlw[8];
#pragma unroll
    for (int dc = 0; dc < 8; ++dc) {
        half16_t f = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        half16_t g = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        if (qlive) {
            const float* qr = q + ((size_t)qi * IH + h) * ID + dc * 16;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                f[j] = (_Float16)qr[j];
                g[j] = (_Float16)(qr[j] - (float)f[j]);
            }
        }
        qhi[dc] = f;
        qlw[dc] = g;
    }
    float R[NREL];
    float sink = 0.0f;
#pragma unroll
    for (int r = 0; r < NREL; ++r)
        R[r] = qlive ? rel[((size_t)qi * IH + h) * NREL + r] : 0.0f;
    if (qlive)
        sink = sinks[(size_t)qi * IH + h];

    const int q_last = min(q0 + QROWS, n_rows) - 1;
    const int p_first = pos0 + q0;
    const int jlo = window > 0 ? max(0, p_first - window + 1) : 0;
    const int jhi = pos0 + q_last;
    const int ntiles = (jhi - jlo) / KT + 1;

    // Wave-uniform live query range (subtile skips and the unmasked fast path).
    const int wq_first = q0 + qt * 16;
    const int wq_last = min(wq_first + 15, n_rows - 1);
    const bool wave_live = wq_first < n_rows;
    const bool wave_full = wq_first + 15 < n_rows;
    const int w_key_hi = pos0 + wq_last;
    const int w_key_lo = window > 0 ? max(0, pos0 + wq_first - window + 1) : 0;
    const int w_pos_lo = pos0 + wq_first;
    const int w_qlo_hi = window > 0 ? max(0, pos0 + wq_last - window + 1) : 0;

    // Prefetch registers: threads [0, VTH) stage V as 4 keys x 8 channels
    // (transposed into the fragment layout with 8-byte stores), the rest
    // stage K rows; every thread carries TPER relative-table entries.
    half8_t pf[NPF];
    float tpf[TPER];
    auto load_tile = [&](int kt) {
        if (tid < VTH) {
            const int k0 = (tid >> 4) * 4;
            const int c = tid & 15;
#pragma unroll
            for (int i = 0; i < 4; ++i)
                pf[i] = ip_load(vsb, vcb, kt + k0 + i, jhi, c, pos0, ring_rows);
        } else {
#pragma unroll
            for (int i = 0; i < KPER; ++i) {
                const int idx = (tid - VTH) + i * (NT - VTH);
                pf[i] = ip_load(ksb, kcb, kt + (idx >> 4), jhi, idx & 15, pos0, ring_rows);
            }
        }
        // New relative-table columns of this tile: d in [p_first - kt - KT + 1, +KT).
        const int dnew = p_first - kt - (KT - 1);
#pragma unroll
        for (int i = 0; i < TPER; ++i) {
            const int idx = tid + i * NT;
            float x = 0.0f;
            if (idx < NREL * KT) {
                const int d = dnew + (idx & (KT - 1));
                if (d >= 0 && d < n_extent)
                    x = table[(size_t)(idx / KT) * n_extent + d];
            }
            tpf[i] = x;
        }
    };
    auto store_tile = [&](int kt, int b) {
        half16_t* KB = KV16[b];
        if (tid < VTH) {
            const int k0 = (tid >> 4) * 4;
            const int c = tid & 15;
            const int sub = k0 >> 4;
            _Float16* V16 = (_Float16*)(KB + 256);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = c * 8 + i;
                const half4_t w = {pf[0][i], pf[1][i], pf[2][i], pf[3][i]};
                *(half4_t*)(V16 + ip_vfrag(sub, d >> 4, ip_inv(d & 15)) * 16 + (k0 & 15)) = w;
            }
        } else {
#pragma unroll
            for (int i = 0; i < KPER; ++i) {
                const int idx = (tid - VTH) + i * (NT - VTH);
                const int k = idx >> 4;
                const int c = idx & 15;
                half8_t* kd = (half8_t*)(KB + ip_kfrag(k >> 4, c >> 1, ip_inv(k & 15)));
                kd[c & 1] = pf[i];
            }
        }
        const int dnew = p_first - kt - (KT - 1);
#pragma unroll
        for (int i = 0; i < TPER; ++i) {
            const int idx = tid + i * NT;
            if (idx < NREL * KT) {
                const int d = dnew + (idx & (KT - 1));
                TB[(d & (TBR - 1)) * TBS + idx / KT] = tpf[i];
            }
        }
    };

    // Prologue: tile 0 into buffer 0 with its whole table window, tile 1 into registers.
    load_tile(jlo);
    store_tile(jlo, 0);
    {
        const int d0 = p_first - jlo - (KT - 1);
        for (int idx = tid; idx < NREL * (QROWS - 1); idx += NT) {
            const int r = idx / (QROWS - 1);
            const int d = d0 + KT + (idx - r * (QROWS - 1));
            TB[(d & (TBR - 1)) * TBS + r] = (d >= 0 && d < n_extent) ? table[(size_t)r * n_extent + d] : 0.0f;
        }
    }
    if (ntiles > 1)
        load_tile(jlo + KT);
    __syncthreads();

    float8_t Ofr[8];
#pragma unroll
    for (int dc = 0; dc < 8; ++dc)
        Ofr[dc] = (float8_t){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m_old = 0.0f;
    float l_val = 1.0f;

#pragma unroll 1
    for (int t = 0; t < ntiles; ++t) {
        const int kt = jlo + t * KT;
        if (t + 1 < ntiles)
            store_tile(kt + KT, (t + 1) & 1);
        if (t + 2 < ntiles)
            load_tile(kt + 2 * KT);
        const half16_t* KB = KV16[t & 1];

        if (wave_live) {
#pragma unroll 1
            for (int sub = 0; sub < 2; ++sub) {
                const int ks0 = kt + sub * 16;
                if (ks0 > w_key_hi)
                    break;
                if (ks0 + 15 < w_key_lo)
                    continue;
                float8_t sacc = (float8_t){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int dc = 0; dc < 8; ++dc) {
                    const half16_t kf = KB[ip_kfrag(sub, dc, ml)];
                    sacc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf, qhi[dc], sacc);
                    sacc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf, qlw[dc], sacc);
                }
                float mx = -INFINITY;
                const int kb = ks0 + 8 * kg;
                if (wave_full && ks0 + 15 <= w_pos_lo && ks0 >= w_qlo_hi
                    && w_key_hi - ks0 < n_extent) {
                    // Interior subtile: every key is visible to every row and
                    // inside the table extent; no mask, no extent test.
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float v = ip_rel(TB, qpos - kb - j, R);
                        const float x = sacc[j] * inv_sqrt_d + (v - sink);
                        sacc[j] = x;
                        mx = fmaxf(mx, x);
                    }
                } else if (w_pos_lo - (ks0 + 15) >= n_extent) {
                    // Every visible key is past the extent: relative term zero.
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int key = kb + j;
                        float x = -INFINITY;
                        if (qlive && key >= qlo && key <= qpos) {
                            const float v = 0.0f;
                            x = sacc[j] * inv_sqrt_d + (v - sink);
                        }
                        sacc[j] = x;
                        mx = fmaxf(mx, x);
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int key = kb + j;
                        float x = -INFINITY;
                        if (qlive && key >= qlo && key <= qpos) {
                            const int d = qpos - key;
                            float v = 0.0f;
                            if (d < n_extent)
                                v = ip_rel(TB, d, R);
                            x = sacc[j] * inv_sqrt_d + (v - sink);
                        }
                        sacc[j] = x;
                        mx = fmaxf(mx, x);
                    }
                }
                mx = fmaxf(mx, __shfl_xor(mx, 16, 32));
                const float m_new = fmaxf(m_old, mx);
                const float alpha = expf(m_old - m_new);
                m_old = m_new;
                half8_t phi, plo;
                float sum = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float e = expf(sacc[j] - m_new);
                    phi[j] = (_Float16)e;
                    plo[j] = (_Float16)(e - (float)phi[j]);
                    sum += e;
                }
                sum += __shfl_xor(sum, 16, 32);
                l_val = l_val * alpha + sum;
                if (alpha != 1.0f) {
#pragma unroll
                    for (int dc = 0; dc < 8; ++dc)
                        Ofr[dc] *= alpha;
                }
                const half16_t p_hi = ip_p16(phi, kg);
                const half16_t p_lo = ip_p16(plo, kg);
#pragma unroll
                for (int dc = 0; dc < 8; ++dc) {
                    const half16_t vf = KB[256 + ip_vfrag(sub, dc, ml)];
                    Ofr[dc] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vf, p_hi, Ofr[dc]);
                    Ofr[dc] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vf, p_lo, Ofr[dc]);
                }
            }
        }
        __syncthreads();
    }

    if (qlive) {
        float* orow = out + ((size_t)qi * IH + h) * ID;
#pragma unroll
        for (int dc = 0; dc < 8; ++dc)
#pragma unroll
            for (int j = 0; j < 8; ++j)
                orow[dc * 16 + kg * 8 + j] = Ofr[dc][j] / l_val;
    }
}
