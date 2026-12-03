// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.
//
// Grouped symmetric MQ3G256V2 (qt49) experts x int8 activations, ONE-ROW decode twin (gfx1100, gfx1151;
// gfx1201 sign convention in the same source). The qt49 twin of `moe_grouped_qt44_a8_sym_m1.hip` for the
// gate/up site (K = 2304 only; down stays qt44): the ONLY change is the global weight load. A qt49 group is
// 104 B per K256, `[d0 z0 d1 z1]` f16 LE (the incumbent's 8 B header) then 96 B of codes, code i of the
// 256-group at bit 3i of the LSB-first bitstream (half h codes = bytes 8 + 48 h .. +48). Each lane reads its
// 16 codes per half (48 bits) with two aligned dword loads and expands each 24-bit chunk of eight 3-bit
// codes `c3` into the qt44 nibble dword (nibble i = c3_i + 4, no carry since <= 11), i.e. exactly the dword
// the qt44 emulation stores (`c44 = c3 + 4`, same d). Everything after that (dot8 planes, -8 s seed /
// gfx1201 u ^ 8 recentering, DPP reduce, fold order) is the incumbent's, so the output is BITWISE equal to
// the incumbent's on the emulation table; the z halves are never read. Same lane layout, LDS layout,
// 72-byte kernarg image and F32 grouped output as `moe_grouped_qt44_a8_sym_m1.hip`: binds exactly where the
// qt44 twin binds (selector `expert_m1` in crates/rdna-compute/src/moe_grouped_qt44_iu4.rs, mirrored by
// `expert_m1_qt49` in moe_grouped_qt49_a8.rs), (M, K, m_total, x_src_rows, x_row_div) = (2304, 2304, 128, 8, 1)
// on the Inkling one-row decode recipe, bit-identical for the one-row route contract: each expert tile t has
// ONE live slot `s = sorted[16 t]` at row 16 t, rows 16 t + 1 .. 16 t + 15 are pads and the output is zero there.
//
// Schedule (unchanged): grid (144, 8, 1), 128 threads, one WG = one expert tile t = blockIdx.y and 16
// adjacent output channels 16 * blockIdx.x ...; wave w owns 4 channels; an 8-lane cohort (j = lane >> 3,
// q = lane & 7) covers all 128 K elements of one output / epoch. Weights are read straight from global memory
// (header b64 + 2 x 2 dwords per lane and K256 group, a two-packet register ring), no W staging. Each signed
// activation byte x is split IN THE CTA into two four-bit planes, x = u4(L) + 16 * i4(Hn), published once to
// LDS (2448 B); two `v_dot8_i32_iu4` per weight dword then give lo = sum u * L and hi = sum u * Hn exactly, and
// C_h = reduce8(lo + 16 hi) - 8 s_h (gfx11: unsigned codes + header code sum; gfx1201: signed u ^ 8 codes,
// no sum). reduce8 = three DPP adds (row_xmask 1, 2, 4) inside each 8-lane cohort. Lane q = 0 folds
// `sum = fma(mul_RN(sc, d_h), float(C_h), sum)` over ascending h from +0 (the incumbent's order), stores the
// live row and the 15 pad rows are written +0 cooperatively.
//
// Lab planted-defect entries (`_p<N>`, never selected by the product route; the design gate-3 controls):
//  1 swapped nibble sign (Hn plane treated unsigned)   2 swapped half-epoch scales
//  3 lost -8 s seed (gfx1201: lost u ^ 8 recentering)  4 the two epochs of a K256 group folded in swapped order
//  5 pad stores omitted                                 6 slot = t (rank) instead of sorted[16 t]
//  7 last K128 epoch omitted
//  8 the 3-bit codes read MSB first (bit order of the 24-bit chunk reversed)
//  9 lost +4 (nibbles hold c3, not c3 + 4)
// 10 the odd lanes' 16-bit alignment shift lost (each odd lane reads its neighbour's codes)

#include <hip/hip_runtime.h>
#include <stdint.h>

#if !defined(__gfx1100__) && !defined(__gfx1151__) && !defined(__gfx1201__) && defined(__HIP_DEVICE_COMPILE__)
#error "moe_grouped_qt49_a8_sym_m1.hip is gfx1100 / gfx1151 / gfx1201 only"
#endif

#define M1_WBLOCK_BYTES 104  // qt49 weight block: [d0 z0 d1 z1] + 96 B of 3-bit codes
#define M1_XBLOCK_BYTES 136  // block_i8_128 x 1 activation sidecar block (unchanged)

__device__ __forceinline__ float m1_f16_lo(unsigned int w) {
    return (float)__builtin_bit_cast(_Float16, (unsigned short)(w & 0xFFFFu));
}

// v_dot8_i32_iu4, no clamp: sum over the eight nibbles of a and b, each read signed or unsigned.
template <bool AS, bool BS>
__device__ __forceinline__ int m1_dot8(unsigned a, unsigned b, int c) {
    return __builtin_amdgcn_sudot8(AS, (int)a, BS, (int)b, c, false);
}

// DPP row_xmask:MASK (lane ^ MASK inside a 16-lane row), all lanes active.
template <int CTRL>
__device__ __forceinline__ int m1_xmask_add(int v) {
    return v + __builtin_amdgcn_update_dpp(0, v, CTRL, 0xf, 0xf, true);
}

// One lane's share of one K256 group: the 8 B header and, per K128 half f, the lane's 16 codes = 48 bits at
// byte 8 + 48 f + 6 q of the 104-byte block. That address is 4-aligned for even q and 2 mod 4 for odd q, so
// each half is read as two ALIGNED dwords at 4 * floor((8 + 48 f + 6 q) / 4) (bytes [a, a + 8) always cover
// the 6 live bytes) and the odd lanes drop their 16 leading bits in the register (no unaligned or sub-dword
// global read; the last lane's dwords end exactly at the block's end, 104).
struct m1_pkt {
    uint2 hdr;
    uint2 raw[2];
};

__device__ __forceinline__ void m1_load(m1_pkt& o, const unsigned char* row, int g, int q) {
    const unsigned char* b = row + (size_t)g * M1_WBLOCK_BYTES;
    o.hdr = *(const uint2*)b;
#pragma unroll
    for (int f = 0; f < 2; ++f) {
        const unsigned* a = (const unsigned*)(b + ((8 + 48 * f + 6 * q) & ~3));
        o.raw[f] = make_uint2(a[0], a[1]);
    }
}

// Eight 3-bit codes (bits 0..23, code i at bit 3i) -> the qt44 nibble dword (nibble i = code i + 4, no carry).
template <int PL>
__device__ __forceinline__ unsigned m1_nib3(unsigned x) {
    x &= 0xFFFFFFu;
    if (PL == 8) x = __builtin_bitreverse32(x) >> 8;  // planted 8: the bitstream read MSB first
    const unsigned y = (x & 0x000FFFu) | ((x & 0xFFF000u) << 4);     // 4 + 4 codes, 16-bit spaced
    const unsigned z = (y & 0x003F003Fu) | ((y & 0x0FC00FC0u) << 2);  // 2 codes per byte
    const unsigned w = (z & 0x07070707u) | ((z & 0x38383838u) << 1); // 1 code per nibble
    return PL == 9 ? w : w + 0x44444444u;                             // planted 9: the +4 is lost
}

// The lane's two nibble dwords (elements 16 q .. 16 q + 7 and + 8 .. + 15 of half f) = the qt44 emulation's
// `p[f].x`, `p[f].y`.
template <int PL>
__device__ __forceinline__ void m1_codes(const m1_pkt& pk, int f, int q, unsigned& w0, unsigned& w1) {
    const unsigned long long v = ((unsigned long long)pk.raw[f].y << 32) | pk.raw[f].x;
    const int sh = (PL == 10) ? 0 : 16 * (q & 1);  // planted 10: the odd lanes' 16-bit alignment shift is lost
    w0 = m1_nib3<PL>((unsigned)(v >> sh));
    w1 = m1_nib3<PL>((unsigned)(v >> (sh + 24)));
}

template <int K, int PL>
__device__ __forceinline__ void m1_body(const unsigned long long* __restrict__ expert_weight_ptrs,
                                        const int* __restrict__ expert_tile_ids,
                                        const int* __restrict__ sorted_slot_index,
                                        const unsigned char* __restrict__ Xq, float* __restrict__ Y, int M,
                                        int x_row_div, int m_total, int x_src_rows, int n_experts) {
    constexpr int G = K / 256;  // K256 groups per row
    constexpr int H = K / 128;  // K128 epochs per row
    constexpr int PAY = H * 128;
    __shared__ __attribute__((aligned(16))) unsigned char lds[PAY + H * 8];

    const int t = blockIdx.y;
    if (t * 16 >= m_total) return;
    const int e = expert_tile_ids[t];
    if (e < 0 || e >= n_experts) return;  // sentinel tile: untouched

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, j = lane >> 3, q = lane & 7;
    const int r = blockIdx.x * 16 + wave * 4 + j;
    const int slot = (PL == 6) ? t : sorted_slot_index[16 * t];
    const bool live = (unsigned)slot < (unsigned)x_src_rows;
    float* ytile = Y + (size_t)(16 * t) * M + blockIdx.x * 16;

    if (!live) {
        // valid all-pad tile: visible rows are +0, X is never read. 256 outputs over 128 threads: two stores
        // per thread, no loop (a loop before the pointer-table read makes railgun-cert refuse the sealed table).
        ytile[(size_t)(tid >> 4) * M + (tid & 15)] = 0.0f;
        ytile[(size_t)((tid >> 4) + 8) * M + (tid & 15)] = 0.0f;
        return;
    }

    const unsigned char* W = (const unsigned char*)expert_weight_ptrs[e];
    const unsigned char* row = W + (size_t)r * (G * M1_WBLOCK_BYTES);

    m1_pkt pk[2];
    m1_load(pk[0], row, 0, q);
    if (G > 1) m1_load(pk[1], row, 1, q);

    // CTA prologue: split the slot's X into the two nibble planes + publish d and the code sum.
    const unsigned char* xs = Xq + (size_t)(slot / x_row_div) * M1_XBLOCK_BYTES;
    const size_t x_epoch_bytes = (size_t)x_src_rows * M1_XBLOCK_BYTES;
    for (int n = tid; n < H * 16; n += 128) {
        const int h = n >> 4, i = n & 15;
        const uint2 v = *(const uint2*)(xs + (size_t)h * x_epoch_bytes + 8 + 8 * i);
        const unsigned mask = 0x0f0f0f0fu;
        const unsigned L = (v.x & mask) | ((v.y & mask) << 4);
        const unsigned Hn = ((v.x >> 4) & mask) | (v.y & 0xf0f0f0f0u);
        *(uint2*)(lds + n * 8) = make_uint2(L, Hn);
    }
    if (tid < H) {
        const int2 hd = *(const int2*)(xs + (size_t)tid * x_epoch_bytes);  // [f32 d][i32 s]
        *(int*)(lds + PAY + tid * 4) = hd.x;
        *(int*)(lds + PAY + H * 4 + tid * 4) = hd.y;
    }
    __syncthreads();

    float sum = 0.0f;
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const m1_pkt cur = pk[g & 1];
        float pv[2] = {0.0f, 0.0f};
        int cv[2] = {0, 0};
#pragma unroll
        for (int f = 0; f < 2; ++f) {
            const int h = 2 * g + f;
            if (PL == 7 && h == H - 1) continue;
            const uint4 xl = *(const uint4*)(lds + (h * 8 + q) * 16);
            unsigned w0, w1;
            m1_codes<PL>(cur, f, q, w0, w1);
            int lo, hi;
#if defined(__gfx1201__)
            if (PL != 3) {  // planted 3 on gfx1201: the signed recentering (u ^ 8) is lost
                w0 ^= 0x88888888u;
                w1 ^= 0x88888888u;
            }
            lo = m1_dot8<true, false>(w0, xl.x, 0);
            lo = m1_dot8<true, false>(w1, xl.z, lo);
            if (PL == 1) {  // planted 1: the Hn plane treated unsigned
                hi = m1_dot8<true, false>(w0, xl.y, 0);
                hi = m1_dot8<true, false>(w1, xl.w, hi);
            } else {
                hi = m1_dot8<true, true>(w0, xl.y, 0);
                hi = m1_dot8<true, true>(w1, xl.w, hi);
            }
#else
            lo = m1_dot8<false, false>(w0, xl.x, 0);
            lo = m1_dot8<false, false>(w1, xl.z, lo);
            if (PL == 1) {
                hi = m1_dot8<false, false>(w0, xl.y, 0);
                hi = m1_dot8<false, false>(w1, xl.w, hi);
            } else {
                hi = m1_dot8<false, true>(w0, xl.y, 0);
                hi = m1_dot8<false, true>(w1, xl.w, hi);
            }
#endif
            int c = lo + hi * 16;
            c = m1_xmask_add<0x161>(c);
            c = m1_xmask_add<0x162>(c);
            c = m1_xmask_add<0x164>(c);
#if !defined(__gfx1201__)
            if (PL != 3) c -= 8 * *(const int*)(lds + PAY + H * 4 + h * 4);
#endif
            const float d = *(const float*)(lds + PAY + h * 4);
            const unsigned sw = ((PL == 2) ? !f : f) ? cur.hdr.y : cur.hdr.x;
            const float p = __fmul_rn(m1_f16_lo(sw), d);
            pv[f] = p;
            cv[f] = c;
        }
        if (PL == 4) {
            // planted defect: the two epochs of the group are folded in swapped order
            sum = __fmaf_rn(pv[1], (float)cv[1], sum);
            sum = __fmaf_rn(pv[0], (float)cv[0], sum);
        } else {
            sum = __fmaf_rn(pv[0], (float)cv[0], sum);
            sum = __fmaf_rn(pv[1], (float)cv[1], sum);
        }
        if (g + 2 < G) m1_load(pk[g & 1], row, g + 2, q);
    }

    if (q == 0) ytile[r - blockIdx.x * 16] = sum;
    if (PL != 5)
        for (int a = tid; a < 240; a += 128) ytile[(size_t)(1 + (a >> 4)) * M + (a & 15)] = 0.0f;
}

#define M1_ENTRY(NAME, K, PL)                                                                              \
    extern "C" __global__ __launch_bounds__(128) void moe_grouped_qt49_a8_sym_m1_##NAME(                   \
        const unsigned long long* __restrict__ expert_weight_ptrs, const int* __restrict__ expert_tile_ids, \
        const int* __restrict__ expert_offsets, const int* __restrict__ sorted_slot_index,                  \
        const unsigned char* __restrict__ Xq, float* __restrict__ Y, int M, int Kk, int x_row_div,          \
        int m_total, int x_src_rows, int n_experts) {                                                       \
        m1_body<K, PL>(expert_weight_ptrs, expert_tile_ids, sorted_slot_index, Xq, Y, M, x_row_div,         \
                       m_total, x_src_rows, n_experts);                                                     \
    }

M1_ENTRY(gu, 2304, 0)
M1_ENTRY(gu_p1, 2304, 1)
M1_ENTRY(gu_p2, 2304, 2)
M1_ENTRY(gu_p3, 2304, 3)
M1_ENTRY(gu_p4, 2304, 4)
M1_ENTRY(gu_p5, 2304, 5)
M1_ENTRY(gu_p6, 2304, 6)
M1_ENTRY(gu_p7, 2304, 7)
M1_ENTRY(gu_p8, 2304, 8)
M1_ENTRY(gu_p9, 2304, 9)
M1_ENTRY(gu_p10, 2304, 10)
