// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>

// Selected-set FlashAttention for Qwen4-35B-A3B QSA prefill rows (gfx1201, RDNA E4M3 K/V state of 516-byte
// token rows, 16 query / 2 KV heads of 256, selection capacity C). One workgroup of four wave32 per
// (row, KV head). Single-row engine (no pair union):
//
//   * Visit set. The row's ids are a SET: they are OR-ed into a token bitmap in LDS and enumerated in
//     ascending physical block order (a block is four aligned tokens plus a 4-bit presence mask), so the output
//     bytes do not depend on the order of ids inside the row. Ids outside [0, min(visible, full_capacity)) are
//     rejected before any address is formed; duplicates collapse.
//   * Tiles. A tile is four consecutive visit entries = 16 key slots (slots of an entry without a present token
//     are masked). Wave w owns tiles w, w+4, ...; softmax state (m, l, O) is wave-local; the four partitions are
//     merged once at the end in wave order 0..3.
//   * QK in native E4M3: K token rows are the A operand, the per-head Q codes (per-head maxabs/448 scale, RNE
//     cvt_pk_fp8_f32, the qsa_dense_fa law) the resident B operand, v_wmma_f32_16x16x16_fp8_fp8. The reduction
//     axis (depth) is permuted inside a lane: lane half h holds depth bytes [128 h + 8 f, +8) of fragment f, the
//     same permutation in K and Q, so each lane loads 128 contiguous K bytes. The score of key row i of lane
//     (l16, half) is acc * kscale(token) * (qscale * 1/16), head = l16 (lanes >= 8 are padding columns).
//   * PV in F16: A = V^T [16 dims, 16 tokens], B = P in the score lane order, F32 accumulate. V codes are decoded
//     exactly, multiplied by the token's F16 scale (one RNE rounding, bit-identical to rounding the F32 product)
//     and fed to v_wmma_f32_16x16x16_f16. Output row r of tile dc is dim 16 r + dc (lane l16 owns 16 contiguous
//     bytes of each of its 8 token rows; dword q of every token row supplies dims 4 q .. 4 q + 3, and the two
//     cvt halves of two tokens pair into one F16 2-vector per dim). P is F16 for the WMMA only; the denominator
//     is F32.
//   * Epilogue: Osum / lsum / (1 + exp(-gate)), +0 for an empty row, written once.
//
// The paired union engine (F2, `qsa_long_fa_pair_gfx1201`, below the single-row kernel) shares this arithmetic law
// per row; the single-row kernel stays as the fallback and as the byte reference of the even row of a pair.
//
// Lab-only variants (compile-time macros, not the frozen law, measured for the record): QLF_FAST_EXP (hardware
// 2^x instead of expf) and QLF_FOLD_VS (V scale folded into P instead of into the decoded V).
//
// ABI (56 bytes): qgate*, kbytes*, vbytes*, selected_i32*, out_f32*, i32 R, P, full_capacity, C at
// 0/8/16/24/32, 40/44/48/52. Grid [R, 2, 1], block [128, 1, 1], dynamic LDS qsa_long_fa_lds_bytes(P + R, C)
// (rdna-compute).
//
// LDS arena (one extern block): [0,256) wave scale exchange, [256,512) merge stats, [512,768) scan, then the
// visit list (C entries rounded up to 4, 256-aligned), then one region reused in two epochs: the token bitmap
// (ceil(visible/32) words) and later the four-wave merge stripe (4*8*68 floats).

typedef int qlf_v2i __attribute__((ext_vector_type(2)));
typedef float qlf_f8 __attribute__((ext_vector_type(8)));
typedef float qlf_f2 __attribute__((ext_vector_type(2)));
typedef _Float16 qlf_h8 __attribute__((ext_vector_type(8)));
typedef _Float16 qlf_h2 __attribute__((ext_vector_type(2)));
typedef unsigned qlf_u4 __attribute__((ext_vector_type(4), aligned(4)));
typedef unsigned qlf_u4a __attribute__((ext_vector_type(4), aligned(16)));

#if defined(__GFX12__)
#define QLF_HD 256
#define QLF_HEADS 16
#define QLF_KVH 2
#define QLF_ROW 516

static __device__ __forceinline__ qlf_h2 qlf_pk(float a, float b) {
    return __builtin_bit_cast(qlf_h2, __builtin_amdgcn_cvt_pkrtz(a, b));
}

#ifdef QLF_FAST_EXP
// Lab variant: exp(x) as the hardware 2^(x log2 e); differs from expf in the last bits.
#define QLF_EXP(x) __builtin_amdgcn_exp2f((x) * 1.4426950408889634f)
#else
#define QLF_EXP(x) expf(x)
#endif

// q / b with the IEEE-754 correctly rounded result, from r = RN(1 / b): y = q r, e = fma(-b, y, q),
// y' = fma(e, r, y) (Markstein: y' = RN(q / b) for finite q, b away from the over/underflow range, which the
// per-head scale a / 448 with a > 0 the max of finite |q| is).
static __device__ __forceinline__ float qlf_div(float q, float b, float r) {
    const float y = q * r;
    const float e = __builtin_fmaf(-b, y, q);
    return __builtin_fmaf(e, r, y);
}

static __device__ __forceinline__ float qlf_other_half(float v) {
    return __int_as_float(__builtin_amdgcn_permlanex16(
        __float_as_int(v), __float_as_int(v), 0x76543210u, 0xfedcba98u, false, false));
}

// Per-row geometry (compress 4, budget 512 blocks): selected length L(v) and visibility bound.
static __device__ __forceinline__ int qlf_row_len(int v, int C) {
    const int b = v >> 2;
    const int chosen = b < 512 ? b : 512;
    const int len = chosen * 4 + (v - b * 4);
    return len < C ? len : C;
}

// Build the visit list of one row (all 128 threads): bitmap -> ascending (block << 4 | mask) entries.
// Returns the entry count (uniform). bm: >= ceil(v/32) words, vis: >= round4(entries) words.
static __device__ __forceinline__ int qlf_build_visits(
    const int* __restrict__ ids, int L, int v, int full_capacity, unsigned* bm, unsigned* vis,
    int vis_words, unsigned* scan_lds) {
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, wave = tid >> 5;
    const int words = (v + 31) >> 5;
    for (int w = tid; w < words; w += 128) bm[w] = 0u;
    __syncthreads();
    const int lim = v < full_capacity ? v : full_capacity;
    const int groups = (L + 3) >> 2;
    for (int g = tid; g < groups; g += 128) {
        const int s0 = 4 * g;
        int t[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) t[j] = (s0 + j < L) ? ids[s0 + j] : -1;
        const bool ok0 = t[0] >= 0 && t[0] < lim;
        if (ok0 && (t[0] & 3) == 0 && t[1] == t[0] + 1 && t[2] == t[0] + 2 && t[3] == t[0] + 3 &&
            t[3] < lim) {
            atomicOr(&bm[t[0] >> 5], 0xfu << (t[0] & 31));
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (t[j] >= 0 && t[j] < lim) atomicOr(&bm[t[j] >> 5], 1u << (t[j] & 31));
            }
        }
    }
    __syncthreads();
    // Contiguous word range per thread; count non-empty blocks, exclusive scan, emit ascending.
    const int per = (words + 127) >> 7;
    const int w0 = tid * per;
    const int w1 = w0 + per < words ? w0 + per : words;
    int cnt = 0;
    for (int w = w0; w < w1; ++w) {
        const unsigned x = bm[w];
        const unsigned y = (x | (x >> 1) | (x >> 2) | (x >> 3)) & 0x11111111u;
        cnt += __builtin_popcount(y);
    }
    int incl = cnt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int n = __shfl_up(incl, o, 32);
        if (lane >= o) incl += n;
    }
    if (lane == 31) scan_lds[wave] = (unsigned)incl;
    __syncthreads();
    int base = 0;
    for (int w = 0; w < wave; ++w) base += (int)scan_lds[w];
    int total = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) total += (int)scan_lds[w];
    int pos = base + incl - cnt;
    for (int w = w0; w < w1; ++w) {
        const unsigned x = bm[w];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const unsigned m = (x >> (4 * n)) & 0xfu;
            if (m != 0u && pos < vis_words) vis[pos] = ((unsigned)(w * 8 + n) << 4) | m;
            pos += (m != 0u);
        }
    }
    const int e4 = (total + 3) & ~3;
    for (int e = total + tid; e < e4 && e < vis_words; e += 128) vis[e] = 0u;
    __syncthreads();
    return total < vis_words ? total : vis_words;
}

// Lab: the visit list of every row, for the oracle's physical-visit check. Grid [R], block [128].
// entries: R x vis_words u32 (zero past the entry count), counts: R i32.
extern "C" __global__ __launch_bounds__(128) void qsa_long_fa_visits_lab(
    const int* __restrict__ selected, unsigned* __restrict__ entries, int* __restrict__ counts,
    int R, int P, int full_capacity, int C, int vis_words) {
    extern __shared__ __attribute__((aligned(256))) unsigned char qlf_arena[];
    unsigned* scan_lds = (unsigned*)qlf_arena;
    const int row = (int)blockIdx.x;
    if (row >= R) return;
    const int v = P + row + 1;
    const int L = qlf_row_len(v, C);
    unsigned* vis = (unsigned*)(qlf_arena + 256);
    unsigned* bm = vis + vis_words;
    const int n = qlf_build_visits(selected + (size_t)row * C, L, v, full_capacity, bm, vis, vis_words,
                                   scan_lds);
    for (int e = (int)threadIdx.x; e < vis_words; e += 128)
        entries[(size_t)row * vis_words + e] = e < n ? vis[e] : 0u;
    if (threadIdx.x == 0) counts[row] = n;
}

extern "C" __global__ __launch_bounds__(128) void qsa_long_fa_gfx1201(
    const float* __restrict__ qgate, const unsigned char* __restrict__ kb,
    const unsigned char* __restrict__ vb, const int* __restrict__ selected, float* __restrict__ out,
    int R, int P, int full_capacity, int C) {
    extern __shared__ __attribute__((aligned(256))) unsigned char qlf_arena[];
    const int row = (int)blockIdx.x, kvh = (int)blockIdx.y;
    if (row >= R) return;
    const int tid = (int)threadIdx.x, wave = tid >> 5, lane = tid & 31, l16 = lane & 15,
              half = lane >> 4;
    const int vis_words = (C + 3) & ~3;
    unsigned* sx = (unsigned*)qlf_arena;                    // [4][16] {kscale | vscale << 16}
    float* st = (float*)(qlf_arena + 256);                  // [4][2][8] m, l
    unsigned* scan_lds = (unsigned*)(qlf_arena + 512);
    unsigned* vis = (unsigned*)(qlf_arena + 768);
    unsigned char* region = qlf_arena + 768 + (((size_t)vis_words * 4 + 255) & ~(size_t)255);
    unsigned* bm = (unsigned*)region;
    float* ob = (float*)region;                              // [4][8][68]

    const int v = P + row + 1;
    const int L = qlf_row_len(v, C);
    const int ne = qlf_build_visits(selected + (size_t)row * C, L, v, full_capacity, bm, vis, vis_words,
                                    scan_lds);
    const int nt = (ne + 3) >> 2;

    // ---- resident Q fragments (fp8) of head l16 (< 8), this lane's half of the depth axis
    qlf_v2i qf[16];
    float qscale = 1.0f;
#pragma unroll
    for (int f = 0; f < 16; ++f) qf[f] = qlf_v2i{0, 0};
    if (l16 < 8) {
        const float4* qp = (const float4*)(qgate + ((size_t)row * QLF_HEADS + kvh * 8 + l16) * (2 * QLF_HD) +
                                           128 * half);
        float a = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float4 x = qp[i];
            a = fmaxf(a, fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w))));
        }
        a = fmaxf(a, qlf_other_half(a));
        qscale = (a == 0.0f) ? 1.0f : a / 448.0f;
        const float rq = 1.0f / qscale;  // correctly rounded; q / qscale below is the IEEE quotient (qlf_div)
#pragma unroll
        for (int f = 0; f < 16; ++f) {
            const float4 x0 = qp[2 * f], x1 = qp[2 * f + 1];
            unsigned w0 = __builtin_amdgcn_cvt_pk_fp8_f32(qlf_div(x0.x, qscale, rq), qlf_div(x0.y, qscale, rq), 0u, false);
            w0 = __builtin_amdgcn_cvt_pk_fp8_f32(qlf_div(x0.z, qscale, rq), qlf_div(x0.w, qscale, rq), w0, true);
            unsigned w1 = __builtin_amdgcn_cvt_pk_fp8_f32(qlf_div(x1.x, qscale, rq), qlf_div(x1.y, qscale, rq), 0u, false);
            w1 = __builtin_amdgcn_cvt_pk_fp8_f32(qlf_div(x1.z, qscale, rq), qlf_div(x1.w, qscale, rq), w1, true);
            qf[f] = qlf_v2i{(int)w0, (int)w1};
        }
    }
    const float qs16 = qscale * 0.0625f;

    float m_run = -INFINITY, l_run = 0.0f;
    qlf_f8 o[16];
#pragma unroll
    for (int dc = 0; dc < 16; ++dc) o[dc] = qlf_f8{0, 0, 0, 0, 0, 0, 0, 0};

    // K rows of a tile (token l16 of the tile: entry l16 >> 2, position l16 & 3, this half's 128 depth bytes)
    // and the token's F16 scales. (Requesting tile t + 4 during tile t's softmax / PV needs 256 VGPR and
    // spills 784 B per lane; measured and rejected.)
    qlf_u4 kv[8];
    unsigned ksb = 0, vsb = 0;
    auto load_k = [&](int t) {
        const unsigned ek = vis[4 * t + (l16 >> 2)];
        const int jn = l16 & 3;
        const unsigned mk = ek & 15u;
        const int tk = ek ? 4 * (int)(ek >> 4) + (((mk >> jn) & 1u) ? jn : __builtin_ctz(mk)) : 0;
        const unsigned char* kp = kb + (size_t)tk * QLF_ROW + kvh * QLF_HD + 128 * half;
#pragma unroll
        for (int m = 0; m < 8; ++m) kv[m] = *(const qlf_u4*)(kp + 16 * m);
        ksb = *(const unsigned short*)(kb + (size_t)tk * QLF_ROW + 512 + 2 * kvh);
        vsb = *(const unsigned short*)(vb + (size_t)tk * QLF_ROW + 512 + 2 * kvh);
    };

    for (int tile = wave; tile < nt; tile += 4) {
        load_k(tile);
        // per-token F16 scales of the lane's own token, exchanged through wave-private LDS
        if (half == 0) sx[wave * 16 + l16] = ksb | (vsb << 16);
        __builtin_amdgcn_wave_barrier();
        asm volatile("" ::: "memory");
        const qlf_u4a xa = *(const qlf_u4a*)(sx + wave * 16 + 8 * half);
        const qlf_u4a xb = *(const qlf_u4a*)(sx + wave * 16 + 8 * half + 4);
        const unsigned xw[8] = {xa[0], xa[1], xa[2], xa[3], xb[0], xb[1], xb[2], xb[3]};

        // -- QK
        qlf_f8 sacc = qlf_f8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int f = 0; f < 16; ++f) {
            const qlf_v2i kf = qlf_v2i{(int)kv[f >> 1][(f & 1) * 2], (int)kv[f >> 1][(f & 1) * 2 + 1]};
            sacc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(kf, qf[f], sacc);
        }
        asm volatile("" ::: "memory");
        // -- V: blocks 2 half, 2 half + 1 of the tile, 16 bytes (dims 16 l16 ..) of each of 4 token rows
        qlf_u4 vv[2][4];
        unsigned eb[2];
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const unsigned e = vis[4 * tile + 2 * half + b];
            eb[b] = e;
            const unsigned mm = e & 15u;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int t = e ? 4 * (int)(e >> 4) + (((mm >> j) & 1u) ? j : __builtin_ctz(mm)) : 0;
                vv[b][j] = *(const qlf_u4*)(vb + (size_t)t * QLF_ROW + kvh * QLF_HD + 16 * l16);
            }
        }
        // presence of key slots 8 half + i
        const unsigned pm = ((eb[0] & 15u) | ((eb[1] & 15u) << 4));
        float sv[8];
        float mt = -INFINITY;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float ks = (float)__builtin_bit_cast(_Float16, (unsigned short)(xw[i] & 0xffffu));
            const float s = sacc[i] * ks * qs16;
            sv[i] = ((pm >> i) & 1u) ? s : -INFINITY;
            mt = fmaxf(mt, sv[i]);
        }
        mt = fmaxf(mt, qlf_other_half(mt));
        const float m_new = fmaxf(m_run, mt);
        const float msh = (m_new == -INFINITY) ? 0.0f : m_new;
        // alpha = exp(m_run - msh) is exactly 1 on every lane unless the running max moved
        float alpha = 1.0f;
        if (__any(m_new != m_run)) alpha = QLF_EXP(m_run - msh);
        float lsum = 0.0f;
        qlf_h8 pb;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float p = QLF_EXP(sv[i] - msh);
            lsum += p;
#ifdef QLF_FOLD_VS
            // Lab variant: the token's V scale is folded into P (one F16 rounding of p * vscale); V codes are
            // decoded exactly. The denominator keeps the unscaled p.
            pb[i] = (_Float16)(p * (float)__builtin_bit_cast(_Float16, (unsigned short)(xw[i] >> 16)));
#else
            pb[i] = (_Float16)p;
#endif
        }
        lsum += qlf_other_half(lsum);
        l_run = l_run * alpha + lsum;
        m_run = m_new;
        if (__any(alpha != 1.0f)) {
#pragma unroll
            for (int dc = 0; dc < 16; ++dc) o[dc] *= alpha;
        }
        // -- PV: per-token F16 V scales of slots 8 half + i as F16 pairs
        qlf_h2 vsp[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned pr = (xw[2 * j] >> 16) | (xw[2 * j + 1] & 0xffff0000u);
            vsp[j] = __builtin_bit_cast(qlf_h2, pr);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            // dword q of each token row = dims 4 q .. 4 q + 3 of lane l16's 16-byte chunk; (cvt lo, cvt hi) of
            // two tokens pair into F16 2-vectors of the same dim.
            qlf_f2 fa[8], fb[8];
#pragma unroll
            for (int b = 0; b < 2; ++b) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const unsigned wq = vv[b][j][q];
                    fa[4 * b + j] = __builtin_amdgcn_cvt_pk_f32_fp8(wq, false);
                    fb[4 * b + j] = __builtin_amdgcn_cvt_pk_f32_fp8(wq, true);
                }
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                float val[8];
#pragma unroll
                for (int t = 0; t < 8; ++t)
                    val[t] = (c == 0) ? fa[t].x : (c == 1) ? fa[t].y : (c == 2) ? fb[t].x : fb[t].y;
#ifdef QLF_FOLD_VS
                const qlf_h2 h0 = qlf_pk(val[0], val[1]);
                const qlf_h2 h1 = qlf_pk(val[2], val[3]);
                const qlf_h2 h2 = qlf_pk(val[4], val[5]);
                const qlf_h2 h3 = qlf_pk(val[6], val[7]);
#else
                const qlf_h2 h0 = qlf_pk(val[0], val[1]) * vsp[0];
                const qlf_h2 h1 = qlf_pk(val[2], val[3]) * vsp[1];
                const qlf_h2 h2 = qlf_pk(val[4], val[5]) * vsp[2];
                const qlf_h2 h3 = qlf_pk(val[6], val[7]) * vsp[3];
#endif
                const qlf_h8 a = qlf_h8{h0.x, h0.y, h1.x, h1.y, h2.x, h2.y, h3.x, h3.y};
                o[4 * q + c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, pb, o[4 * q + c]);
            }
        }
    }

    // ---- four-wave merge in four 64-dim stripes (stripe sp: lane half sp >> 1, i in [4 (sp & 1), +4): dims
    // 128 half + 16 i + dc)
    if (half == 0 && l16 < 8) {
        st[wave * 16 + l16] = m_run;
        st[wave * 16 + 8 + l16] = l_run;
    }
#pragma unroll
    for (int sp = 0; sp < 4; ++sp) {
        const int hs = sp >> 1, qq = sp & 1;
        __syncthreads();
        if (half == hs && l16 < 8) {
            float* dst = ob + (wave * 8 + l16) * 68;
#pragma unroll
            for (int ii = 0; ii < 4; ++ii) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    *(float4*)(dst + 16 * ii + 4 * k) = make_float4(
                        o[4 * k][4 * qq + ii], o[4 * k + 1][4 * qq + ii], o[4 * k + 2][4 * qq + ii],
                        o[4 * k + 3][4 * qq + ii]);
                }
            }
        }
        __syncthreads();
        const int d = tid & 63;  // dim within the stripe
        const int hb = tid >> 6;
#pragma unroll
        for (int hh = 0; hh < 4; ++hh) {
            const int h = hb + 2 * hh;
            float mw[4], lw[4];
            float M = -INFINITY;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                mw[w] = st[w * 16 + h];
                lw[w] = st[w * 16 + 8 + h];
                if (lw[w] > 0.0f) M = fmaxf(M, mw[w]);
            }
            float lsum = 0.0f, osum = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float e = lw[w] > 0.0f ? expf(mw[w] - M) : 0.0f;
                lsum += e * lw[w];
                osum += e * ob[(w * 8 + h) * 68 + d];
            }
            const int head = kvh * 8 + h;
            const int dim = 128 * hs + 64 * qq + d;
            float r = 0.0f;
            if (lsum > 0.0f) {
                const float g = qgate[((size_t)row * QLF_HEADS + head) * (2 * QLF_HD) + QLF_HD + dim];
                r = osum / lsum / (1.0f + expf(-g));
            }
            out[((size_t)row * QLF_HEADS + head) * QLF_HD + dim] = r;
        }
    }
}

// =============================================================================================================
// Paired union visit (F2): one workgroup per (launch-relative row pair, KV head).
//
// Pair p = rows (2p, 2p + 1) of the launch (no absolute-parity seam: the pairing restarts at every launch). The
// rows' selections are canonical selector rows: aligned four-id groups (a complete block each, ids in any order
// inside the group, groups in any order) followed by the ids of the row's incomplete tail block, -1 fill. A group
// that is not one complete block of valid ids is not a block; its valid ids inside the row's own tail block are
// tail tokens, everything else in it is dropped (it is never addressed). Duplicates collapse, so the bytes do not
// depend on the order of the ids.
//
//   * Union list. Two block-granular planes (one bit per block per row) in LDS; the tail block of a row (<= 3 tokens)
//     carries its nibble in a scalar. Entries are `block << 8 | maskB << 4 | maskA` (the token presence of the
//     block for the even row A and the odd row B). Phase I lists the blocks of A in ascending order, phase II the
//     blocks of B that A does not have, also ascending: the two-way merge of the two ascending lists, produced by
//     one popcount scan over the planes. Each phase is padded with zero entries to a multiple of four.
//   * Tiles. A tile is four consecutive entries of one phase (16 key slots). Every phase numbers its tiles from
//     zero and wave w owns tiles w, w + 4, ... of each phase (phase I first), independent of the partner. K tokens
//     and V tokens are the union tokens of an entry; presence per column group is the entry's maskA (columns 0-7,
//     the heads of A) or maskB (columns 8-15, the heads of B). A masked slot has P = 0 exactly, so a row's state is
//     the identity on every slot and tile it does not own: phase I is exactly the single-row engine's tile
//     sequence of A (same entries, same tile boundaries, same waves, same arithmetic), phase II leaves A's state
//     untouched, so A's output bytes equal the single-row engine's and do not depend on B. B visits its blocks
//     in A-shared-then-B-only order; its bytes depend on A's list but not on any later row.
//   * Odd final row of a launch: B is absent (zero Q codes, empty planes, nothing stored), the pair runs as the
//     single row A.
//
// ABI as the single-row engine (56 bytes); grid [ceil(R / 2), 2, 1], block [128, 1, 1], dynamic LDS
// qsa_long_fa_pair_lds_bytes(P + R, C) (rdna-compute). LDS arena: [0,256) scale exchange, [256,768) merge stats
// [4][2][16], [768,1024) scan totals + tail nibbles, [1024,1536) merge weights [16][8], then one region in two
// epochs: the entry list (2 x round4(ceil(C / 4) + 1) words, 256-aligned) followed by the two block planes while
// the tiles run, and from the first merge barrier on the merge stripe (4 * 16 * 68 floats) over the same bytes.

// Entry-list build of one pair (all 128 threads). Returns na | nb << 16 (A blocks, B-only blocks); phase I is
// vis[0, round4(na)), phase II vis[round4(na), round4(na) + round4(nb)).
static __device__ __forceinline__ unsigned qlf2_build(
    const int* __restrict__ ids_a, int la, int va, const int* __restrict__ ids_b, int lb, int vb,
    int full_capacity, unsigned* pa, int words, unsigned* vis, int vis_words, unsigned* scan_lds) {
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, wave = tid >> 5;
    unsigned* pb = pa + words;
    for (int w = tid; w < 2 * words; w += 128) pa[w] = 0u;
    if (tid < 2) scan_lds[4 + tid] = 0u;
    __syncthreads();
    const int ga = (la + 3) >> 2, gb = (lb + 3) >> 2;
    // every id group this thread owns (g = tid + 128 k, both rows: at most 2 x 513 groups) is loaded before the
    // first LDS atomic, so the global latencies overlap
    int ts[9][4];
#pragma unroll
    for (int k = 0; k < 9; ++k) {
        const int g = tid + 128 * k;
        const bool rb = g >= ga;
        const int gi = rb ? g - ga : g;
        const int* ids = rb ? ids_b : ids_a;
        const int l = rb ? lb : la;
        const bool live = g < ga + gb;
#pragma unroll
        for (int j = 0; j < 4; ++j) ts[k][j] = (live && 4 * gi + j < l) ? ids[4 * gi + j] : -1;
    }
#pragma unroll
    for (int k = 0; k < 9; ++k) {
        const bool rb = tid + 128 * k >= ga;
        const int v = rb ? vb : va;
        const int lim = v < full_capacity ? v : full_capacity;
        unsigned* plane = rb ? pb : pa;
        const int tb = v >> 2;
        const int* t = ts[k];
        const int blk = t[0] >> 2;
        bool full = true;
        unsigned mm = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            full = full && t[j] >= 0 && t[j] < lim && (t[j] >> 2) == blk;
            mm |= 1u << (t[j] & 3);
        }
        if (full && mm == 15u) {
            atomicOr(&plane[blk >> 5], 1u << (blk & 31));
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (t[j] >= 0 && t[j] < lim && (t[j] >> 2) == tb) {
                    atomicOr(&scan_lds[4 + (rb ? 1 : 0)], 1u << (t[j] & 3));
                    atomicOr(&plane[tb >> 5], 1u << (tb & 31));
                }
            }
        }
    }
    __syncthreads();
    // contiguous word range per thread: A blocks and B-only blocks counted as two packed 16-bit fields
    const int per = (words + 127) >> 7;
    const int w0 = tid * per;
    const int w1 = w0 + per < words ? w0 + per : words;
    unsigned c = 0u;
    for (int w = w0; w < w1; ++w) {
        const unsigned xa = pa[w], xb = pb[w];
        c += (unsigned)__builtin_popcount(xa) + ((unsigned)__builtin_popcount(xb & ~xa) << 16);
    }
    unsigned incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned n = __shfl_up(incl, o, 32);
        if (lane >= o) incl += n;
    }
    if (lane == 31) scan_lds[wave] = incl;
    __syncthreads();
    unsigned base = 0u;
    for (int w = 0; w < wave; ++w) base += scan_lds[w];
    unsigned total = 0u;
#pragma unroll
    for (int w = 0; w < 4; ++w) total += scan_lds[w];
    const unsigned na = total & 0xffffu, nb = total >> 16;
    const unsigned r4a = (na + 3u) & ~3u, r4b = (nb + 3u) & ~3u;
    const unsigned excl = base + incl - c;
    unsigned posa = excl & 0xffffu;
    unsigned posb = r4a + (excl >> 16);
    const int tba = va >> 2, tbb = vb >> 2;
    const unsigned tna = scan_lds[4], tnb = scan_lds[5];
    for (int w = w0; w < w1; ++w) {
        const unsigned xa = pa[w], xb = pb[w];
        unsigned x = xa;
        while (x) {
            const int n = __builtin_ctz(x);
            x &= x - 1u;
            const int b = w * 32 + n;
            const unsigned ma = (b == tba) ? tna : 15u;
            const unsigned mb = ((xb >> n) & 1u) ? ((b == tbb) ? tnb : 15u) : 0u;
            if (posa < (unsigned)vis_words) vis[posa] = ((unsigned)b << 8) | (mb << 4) | ma;
            ++posa;
        }
        unsigned y = xb & ~xa;
        while (y) {
            const int n = __builtin_ctz(y);
            y &= y - 1u;
            const int b = w * 32 + n;
            const unsigned mb = (b == tbb) ? tnb : 15u;
            if (posb < (unsigned)vis_words) vis[posb] = ((unsigned)b << 8) | (mb << 4);
            ++posb;
        }
    }
    for (unsigned e = na + (unsigned)tid; e < r4a && e < (unsigned)vis_words; e += 128) vis[e] = 0u;
    for (unsigned e = r4a + nb + (unsigned)tid; e < r4a + r4b && e < (unsigned)vis_words; e += 128) vis[e] = 0u;
    __syncthreads();
    return total;
}

// Lab: the union entry list of every pair. Grid [ceil(R / 2)], block [128]. entries: pairs x vis_words u32,
// counts: pairs x 2 i32 (na, nb).
extern "C" __global__ __launch_bounds__(128) void qsa_long_fa_pair_visits_lab(
    const int* __restrict__ selected, unsigned* __restrict__ entries, int* __restrict__ counts, int R, int P,
    int full_capacity, int C, int vis_words) {
    extern __shared__ __attribute__((aligned(256))) unsigned char qlf_arena[];
    unsigned* scan_lds = (unsigned*)(qlf_arena + 768);
    unsigned* vis = (unsigned*)(qlf_arena + 1536);
    unsigned* pa = (unsigned*)(qlf_arena + 1536 + (((size_t)vis_words * 4 + 255) & ~(size_t)255));
    const int pair = (int)blockIdx.x;
    const int ra = 2 * pair, rb = ra + 1;
    if (ra >= R) return;
    const int va = P + ra + 1, vb = va + 1;
    const int la = qlf_row_len(va, C), lb = (rb < R) ? qlf_row_len(vb, C) : 0;
    const int wpl = (((vb + 3) >> 2) + 31) >> 5;
    const unsigned total = qlf2_build(selected + (size_t)ra * C, la, va,
                                      selected + (size_t)(rb < R ? rb : ra) * C, lb, vb, full_capacity, pa,
                                      wpl, vis, vis_words, scan_lds);
    const int e_end = (int)((((total & 0xffffu) + 3u) & ~3u) + ((((total >> 16) + 3u) & ~3u)));
    for (int e = (int)threadIdx.x; e < vis_words; e += 128) entries[(size_t)pair * vis_words + e] = e < e_end ? vis[e] : 0u;
    if (threadIdx.x == 0) {
        counts[2 * pair] = (int)(total & 0xffffu);
        counts[2 * pair + 1] = (int)(total >> 16);
    }
}

extern "C" __global__ __launch_bounds__(128) void qsa_long_fa_pair_gfx1201(
    const float* __restrict__ qgate, const unsigned char* __restrict__ kb,
    const unsigned char* __restrict__ vb, const int* __restrict__ selected, float* __restrict__ out,
    int R, int P, int full_capacity, int C) {
    extern __shared__ __attribute__((aligned(256))) unsigned char qlf_arena[];
    const int pair = (int)blockIdx.x, kvh = (int)blockIdx.y;
    const int rowa = 2 * pair, rowb = rowa + 1;
    if (rowa >= R) return;
    const int tid = (int)threadIdx.x, wave = tid >> 5, lane = tid & 31, l16 = lane & 15, half = lane >> 4;
    const int vis_words = 2 * ((((C + 3) >> 2) + 1 + 3) & ~3);
    unsigned* sx = (unsigned*)qlf_arena;                    // [4][16] {kscale | vscale << 16}
    float* st = (float*)(qlf_arena + 256);                  // [4][2][16] m, l
    unsigned* scan_lds = (unsigned*)(qlf_arena + 768);
    float* wt = (float*)(qlf_arena + 1024);                  // [16][8] merge weights: e0..e3, lsum, 1 / lsum
    unsigned* vis = (unsigned*)(qlf_arena + 1536);
    unsigned char* region = qlf_arena + 1536 + (((size_t)vis_words * 4 + 255) & ~(size_t)255);
    unsigned* pa = (unsigned*)region;
    float* ob = (float*)vis;                                 // [4][16][68], overlays the entry list and planes

    const int v_a = P + rowa + 1, v_b = v_a + 1;
    const bool hasb = rowb < R;
    const int la = qlf_row_len(v_a, C), lb = hasb ? qlf_row_len(v_b, C) : 0;
    const int wpl = (((v_b + 3) >> 2) + 31) >> 5;
    const unsigned total = qlf2_build(selected + (size_t)rowa * C, la, v_a,
                                      selected + (size_t)(hasb ? rowb : rowa) * C, lb, v_b, full_capacity, pa,
                                      wpl, vis, vis_words, scan_lds);
    const int na = (int)(total & 0xffffu), nbo = (int)(total >> 16);
    const int r4a = (na + 3) & ~3;
    const int nt1 = r4a >> 2, nt2 = (nbo + 3) >> 2;

    // ---- resident Q fragments (fp8): column l16 is head (l16 & 7) of row A (l16 < 8) or row B, this lane's half of
    // the depth axis
    const int lrow = (l16 < 8) ? rowa : rowb;
    const bool lvalid = lrow < R;
    qlf_v2i qf[16];
    float qscale = 1.0f;
#pragma unroll
    for (int f = 0; f < 16; ++f) qf[f] = qlf_v2i{0, 0};
    if (lvalid) {
        const float4* qp = (const float4*)(qgate + ((size_t)lrow * QLF_HEADS + kvh * 8 + (l16 & 7)) * (2 * QLF_HD) +
                                           128 * half);
        float a = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float4 x = qp[i];
            a = fmaxf(a, fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w))));
        }
        a = fmaxf(a, qlf_other_half(a));
        qscale = (a == 0.0f) ? 1.0f : a / 448.0f;
        const float rq = 1.0f / qscale;
#pragma unroll
        for (int f = 0; f < 16; ++f) {
            const float4 x0 = qp[2 * f], x1 = qp[2 * f + 1];
            unsigned w0 = __builtin_amdgcn_cvt_pk_fp8_f32(qlf_div(x0.x, qscale, rq), qlf_div(x0.y, qscale, rq), 0u, false);
            w0 = __builtin_amdgcn_cvt_pk_fp8_f32(qlf_div(x0.z, qscale, rq), qlf_div(x0.w, qscale, rq), w0, true);
            unsigned w1 = __builtin_amdgcn_cvt_pk_fp8_f32(qlf_div(x1.x, qscale, rq), qlf_div(x1.y, qscale, rq), 0u, false);
            w1 = __builtin_amdgcn_cvt_pk_fp8_f32(qlf_div(x1.z, qscale, rq), qlf_div(x1.w, qscale, rq), w1, true);
            qf[f] = qlf_v2i{(int)w0, (int)w1};
        }
    }
    const float qs16 = qscale * 0.0625f;
    const int csh = (l16 >> 3) * 4;  // this column's nibble in an entry: 0 = A, 4 = B

    float m_run = -INFINITY, l_run = 0.0f;
    qlf_f8 o[16];
#pragma unroll
    for (int dc = 0; dc < 16; ++dc) o[dc] = qlf_f8{0, 0, 0, 0, 0, 0, 0, 0};

    qlf_u4 kv[8];
    unsigned ksb = 0, vsb = 0;
    // token of slot j of entry e: the slot's own token when either row has it, else the first present one. A
    // padding entry (zero) names token 0 (ctz(0 | 16) & 3), a real row whose probability is masked to exactly 0
    auto tok = [](unsigned e, int j) -> unsigned {
        const unsigned mu = (e | (e >> 4)) & 15u;
        return (e >> 8) * 4u + (((mu >> j) & 1u) ? (unsigned)j : ((unsigned)__builtin_ctz(mu | 16u) & 3u));
    };
    auto load_k = [&](int e0) {
        const unsigned ek = vis[e0 + (l16 >> 2)];
        const unsigned row_off = tok(ek, l16 & 3) * (unsigned)QLF_ROW;
        const unsigned char* kp = kb + (size_t)(row_off + (unsigned)(kvh * QLF_HD + 128 * half));
#pragma unroll
        for (int m = 0; m < 8; ++m) kv[m] = *(const qlf_u4*)(kp + 16 * m);
        ksb = *(const unsigned short*)(kb + (size_t)(row_off + (unsigned)(512 + 2 * kvh)));
        vsb = *(const unsigned short*)(vb + (size_t)(row_off + (unsigned)(512 + 2 * kvh)));
    };

#pragma unroll 1
    for (int ph = 0; ph < 2; ++ph) {
        const int nt = ph ? nt2 : nt1;
        const int ebase = ph ? r4a : 0;
        for (int tile = wave; tile < nt; tile += 4) {
            const int e0 = ebase + 4 * tile;
            load_k(e0);
            // per-token F16 scales of the lane's own token, exchanged through wave-private LDS
            if (half == 0) sx[wave * 16 + l16] = ksb | (vsb << 16);
            __builtin_amdgcn_wave_barrier();
            asm volatile("" ::: "memory");
            const qlf_u4a xa = *(const qlf_u4a*)(sx + wave * 16 + 8 * half);
            const qlf_u4a xb = *(const qlf_u4a*)(sx + wave * 16 + 8 * half + 4);
            const unsigned xw[8] = {xa[0], xa[1], xa[2], xa[3], xb[0], xb[1], xb[2], xb[3]};

            // -- QK
            qlf_f8 sacc = qlf_f8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int f = 0; f < 16; ++f) {
                const qlf_v2i kf = qlf_v2i{(int)kv[f >> 1][(f & 1) * 2], (int)kv[f >> 1][(f & 1) * 2 + 1]};
                sacc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(kf, qf[f], sacc);
            }
            asm volatile("" ::: "memory");
            // -- V: entries 2 half, 2 half + 1 of the tile, 16 bytes (dims 16 l16 ..) of each of 4 token rows
            qlf_u4 vv[2][4];
            unsigned eb[2];
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const unsigned e = vis[e0 + 2 * half + b];
                eb[b] = e;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const unsigned off = tok(e, j) * (unsigned)QLF_ROW + (unsigned)(kvh * QLF_HD + 16 * l16);
                    vv[b][j] = *(const qlf_u4*)(vb + (size_t)off);
                }
            }
            // presence of key slots 8 half + i for this lane's column
            const unsigned pm = ((eb[0] >> csh) & 15u) | (((eb[1] >> csh) & 15u) << 4);
            float sv[8];
            float mt = -INFINITY;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float ks = (float)__builtin_bit_cast(_Float16, (unsigned short)(xw[i] & 0xffffu));
                const float s = sacc[i] * ks * qs16;
                sv[i] = ((pm >> i) & 1u) ? s : -INFINITY;
                mt = fmaxf(mt, sv[i]);
            }
            mt = fmaxf(mt, qlf_other_half(mt));
            const float m_new = fmaxf(m_run, mt);
            const float msh = (m_new == -INFINITY) ? 0.0f : m_new;
            // alpha = exp(m_run - msh) is exactly 1 on every lane unless the running max moved
            float alpha = 1.0f;
            if (__any(m_new != m_run)) alpha = QLF_EXP(m_run - msh);
            float lsum = 0.0f;
            qlf_h8 pb;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float p = QLF_EXP(sv[i] - msh);
                lsum += p;
                pb[i] = (_Float16)p;
            }
            lsum += qlf_other_half(lsum);
            l_run = l_run * alpha + lsum;
            m_run = m_new;
            if (__any(alpha != 1.0f)) {
#pragma unroll
                for (int dc = 0; dc < 16; ++dc) o[dc] *= alpha;
            }
            // -- PV: per-token F16 V scales of slots 8 half + i as F16 pairs
            qlf_h2 vsp[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned pr = (xw[2 * j] >> 16) | (xw[2 * j + 1] & 0xffff0000u);
                vsp[j] = __builtin_bit_cast(qlf_h2, pr);
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                qlf_f2 fa[8], fb[8];
#pragma unroll
                for (int b = 0; b < 2; ++b) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const unsigned wq = vv[b][j][q];
                        fa[4 * b + j] = __builtin_amdgcn_cvt_pk_f32_fp8(wq, false);
                        fb[4 * b + j] = __builtin_amdgcn_cvt_pk_f32_fp8(wq, true);
                    }
                }
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float val[8];
#pragma unroll
                    for (int t = 0; t < 8; ++t)
                        val[t] = (c == 0) ? fa[t].x : (c == 1) ? fa[t].y : (c == 2) ? fb[t].x : fb[t].y;
                    const qlf_h2 h0 = qlf_pk(val[0], val[1]) * vsp[0];
                    const qlf_h2 h1 = qlf_pk(val[2], val[3]) * vsp[1];
                    const qlf_h2 h2 = qlf_pk(val[4], val[5]) * vsp[2];
                    const qlf_h2 h3 = qlf_pk(val[6], val[7]) * vsp[3];
                    const qlf_h8 a = qlf_h8{h0.x, h0.y, h1.x, h1.y, h2.x, h2.y, h3.x, h3.y};
                    o[4 * q + c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, pb, o[4 * q + c]);
                }
            }
        }
    }

    // ---- four-wave merge in four 64-dim stripes (stripe sp: lane half sp >> 1, i in [4 (sp & 1), +4): dims
    // 128 half + 16 i + dc), all 16 columns at once. The per-head weights (M, e_w, lsum, 1 / lsum) do not depend
    // on the stripe: one thread per head computes them once, after the barrier that publishes the stats (and
    // retires every wave's use of the entry list the stripe overlays); the first stripe barrier publishes them.
    if (half == 0) {
        st[wave * 32 + l16] = m_run;
        st[wave * 32 + 16 + l16] = l_run;
    }
    __syncthreads();
    if (tid < 16) {  // column tid: heads 0-7 of A, 8-15 of B
        float mw[4], lw[4];
        float M = -INFINITY;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            mw[w] = st[w * 32 + tid];
            lw[w] = st[w * 32 + 16 + tid];
            if (lw[w] > 0.0f) M = fmaxf(M, mw[w]);
        }
        float lsum = 0.0f;
        float e[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            e[w] = lw[w] > 0.0f ? expf(mw[w] - M) : 0.0f;
            lsum += e[w] * lw[w];
        }
        *(float4*)(wt + tid * 8) = make_float4(e[0], e[1], e[2], e[3]);
        // 1 / lsum is correctly rounded: the seed of qlf_div below
        *(float2*)(wt + tid * 8 + 4) = make_float2(lsum, lsum > 0.0f ? 1.0f / lsum : 0.0f);
    }
    const int d = tid & 63;  // dim within the stripe
    const int hb = tid >> 6;
#pragma unroll
    for (int sp = 0; sp < 4; ++sp) {
        const int hs = sp >> 1, qq = sp & 1;
        if (sp > 0) __syncthreads();
        if (half == hs) {
            float* dst = ob + (wave * 16 + l16) * 68;
#pragma unroll
            for (int ii = 0; ii < 4; ++ii) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    *(float4*)(dst + 16 * ii + 4 * k) = make_float4(
                        o[4 * k][4 * qq + ii], o[4 * k + 1][4 * qq + ii], o[4 * k + 2][4 * qq + ii],
                        o[4 * k + 3][4 * qq + ii]);
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int hh = 0; hh < 8; ++hh) {
            const int h = hb + 2 * hh;  // column
            const float4 e = *(const float4*)(wt + h * 8);
            const float2 lr = *(const float2*)(wt + h * 8 + 4);
            float osum = 0.0f;
            osum += e.x * ob[(0 * 16 + h) * 68 + d];
            osum += e.y * ob[(1 * 16 + h) * 68 + d];
            osum += e.z * ob[(2 * 16 + h) * 68 + d];
            osum += e.w * ob[(3 * 16 + h) * 68 + d];
            const int row = (h < 8) ? rowa : rowb;
            const int head = kvh * 8 + (h & 7);
            const int dim = 128 * hs + 64 * qq + d;
            if (row < R) {
                float r = 0.0f;
                if (lr.x > 0.0f) {
                    const float g = qgate[((size_t)row * QLF_HEADS + head) * (2 * QLF_HD) + QLF_HD + dim];
                    r = qlf_div(osum, lr.x, lr.y) / (1.0f + expf(-g));
                }
                out[((size_t)row * QLF_HEADS + head) * QLF_HD + dim] = r;
            }
        }
    }
}
#endif  // __GFX12__
