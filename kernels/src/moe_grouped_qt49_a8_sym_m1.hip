// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.
//
// Grouped symmetric MQ3G256V2 (qt49) experts x int8 activations, ONE-ROW decode twin (gfx1100, gfx1151;
// gfx1201 sign convention in the same source). The qt49 twin of `moe_grouped_qt44_a8_sym_m1.hip` for the
// gate/up site (K = 2304 only; down stays qt44): the ONLY change is the global weight load. The kernel reads
// the qt49p table, i.e. the on-disk qt49 wire (`qt49-sym-v1`) after the load-time `repack_planes` of
// crates/rdna-compute/src/moe_grouped_qt49_a8.rs. A group is 104 B per K256, `[d0 z0 d1 z1]` f16 LE (the
// incumbent's 8 B header) then two 48 B halves (half f at byte 8 + 48 f). Inside a half, with nibble dword n
// (0..15; elements 8 n .. 8 n + 7) the qt44 emulation dword (nibble j = c3[8 n + j] + 4): L[p], p = 0..7 (u32 LE,
// bytes 0..31) holds the low two bits of the codes of nibble dwords 2 p, 2 p + 1 (bits 4 j + 2 a .. +1), H[r],
// r = 0..3 (bytes 32..47) the high bits of nibble dwords 4 r .. 4 r + 3 (bit 4 j + b). A nibble dword is
// `lo = (L[n >> 1] >> 2 (n & 1)) & 0x33333333; hi = ((H[n >> 2] >> (n & 3)) << 2) & 0x44444444;
// nib = lo + hi + 0x44444444` (no carry since <= 11), exactly the dword the qt44 emulation stores
// (`c44 = c3 + 4`, same d). Everything after that (dot8 planes, -8 s seed / gfx1201 u ^ 8 recentering, fold
// order) is the incumbent's, so the output is BITWISE equal to the incumbent's on the emulation table; the z
// halves are never read. Same LDS layout, 72-byte kernarg image and F32 grouped output as
// `moe_grouped_qt44_a8_sym_m1.hip`: binds exactly where the qt44 twin binds (selector `expert_m1` in
// crates/rdna-compute/src/moe_grouped_qt44_iu4.rs, mirrored by `expert_m1_qt49` in moe_grouped_qt49_a8.rs),
// (M, K, m_total, x_src_rows, x_row_div) = (2304, 2304, 128, 8, 1) on the Inkling one-row decode recipe,
// bit-identical for the one-row route contract: each expert tile t has ONE live slot `s = sorted[16 t]` at row
// 16 t, rows 16 t + 1 .. 16 t + 15 are pads and the output is zero there.
//
// Schedule: grid (144, 8, 1), 128 threads, one WG = one expert tile t = blockIdx.y and 16 adjacent output
// channels 16 * blockIdx.x ...; wave w owns 4 channels; an 8-lane cohort (j = lane >> 3, q = lane & 7) covers
// one output: lane q takes half f = q >> 2 of every K256 group and quarter q' = q & 3 of it, i.e. the nibble
// dwords 4 q' .. 4 q' + 3 (32 elements) of K128 epoch h = 2 g + f. Weights are read straight from global memory
// per K256 group (header b64, one b64 of `L[2 q'], L[2 q' + 1]` and one b32 `H[q']`: every cohort reads
// contiguous bytes; a two-packet register ring), no W staging. Each signed activation byte x is split IN THE
// CTA into two four-bit planes, x = u4(L) + 16 * i4(Hn), published once to LDS (2448 B); the lane's 32
// elements are the 16-byte LDS chunks 2 q', 2 q' + 1 of epoch h, and two `v_dot8_i32_iu4` per weight dword give
// lo = sum u * L and hi = sum u * Hn exactly. C_h = reduce4(lo + 16 hi) - 8 s_h (gfx11: unsigned codes +
// header code sum; gfx1201: signed u ^ 8 codes, no sum), reduce4 = two DPP adds (row_xmask 1, 2) inside the
// 4-lane half cohort; lane q = 0 takes C_1 from lane 4 by one more DPP (row_xmask 4). Lane q = 0 folds
// `sum = fma(mul_RN(sc, d_h), float(C_h), sum)` over ascending h from +0 (the incumbent's order), stores the
// live row and the 15 pad rows are written +0 cooperatively.
//
// Lab planted-defect entries (`_p<N>`, never selected by the product route; the design gate-3 controls):
//  1 swapped nibble sign (Hn plane treated unsigned)   2 swapped half-epoch scales
//  3 lost -8 s seed (gfx1201: lost u ^ 8 recentering)  4 the two epochs of a K256 group folded in swapped order
//  5 pad stores omitted                                 6 slot = t (rank) instead of sorted[16 t]
//  7 last K128 epoch omitted
//  8 the per-dword shift of the H (high-bit) plane lost (every dword takes H's bit 4 j)
//  9 lost +4 (nibbles hold c3, not c3 + 4)
// 10 lanes 4..7 (half 1) read half 0's codes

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

// One lane's share of one K256 group of the qt49p table (`repack_planes`): the 8 B header, and from half f
// (byte 8 + 48 f of the 104 B block; 8 B L-plane pair `L[2 q'], L[2 q' + 1]` at half + 8 q' (one b64) and the
// H-plane dword `H[q']` at half + 32 + 4 q' (one b32)), i.e. the 3-bit codes of nibble dwords 4 q' .. 4 q' + 3
// (elements 32 q' .. 32 q' + 31 of the half). Every address is 8- (b64) or 4- (b32) aligned.
struct m1_pkt {
    uint2 hdr;
    uint2 L;
    unsigned H;
};

__device__ __forceinline__ void m1_load(m1_pkt& o, const unsigned char* row, int g, int f, int qp) {
    const unsigned char* b = row + (size_t)g * M1_WBLOCK_BYTES;
    o.hdr = *(const uint2*)b;
    const unsigned char* half = b + 8 + 48 * f;
    o.L = *(const uint2*)(half + 8 * qp);
    o.H = *(const unsigned*)(half + 32 + 4 * qp);
}

// The lane's four nibble dwords k = 0..3 (nibble dwords 4 q' + k of half f) = the qt44 emulation's dwords:
//   lo = (L[k >> 1] >> 2 (k & 1)) & 0x33333333, hi = ((H >> k) << 2) & 0x44444444, nib = lo + hi + 0x44444444
// (nibble = lo2 + 4 hi + 4 = c3 + 4, no carry since <= 11; 4 q' is even, so the L index and shift depend on k only).
template <int PL>
__device__ __forceinline__ void m1_codes(const m1_pkt& pk, unsigned (&w)[4]) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const unsigned lo = ((k >> 1 ? pk.L.y : pk.L.x) >> (2 * (k & 1))) & 0x33333333u;
        const unsigned hs = (PL == 8) ? pk.H : (pk.H >> k);  // planted 8: the per-dword high-plane shift is lost
        const unsigned hi = (hs << 2) & 0x44444444u;
        w[k] = (PL == 9) ? lo + hi : lo + hi + 0x44444444u;  // planted 9: the +4 is lost
    }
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
    const int f = q >> 2, qp = q & 3;  // lane q reads half f, quarter q' of it
    const int fl = (PL == 10 && f == 1) ? 0 : f;  // planted 10: lanes 4..7 read half 0's codes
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
    m1_load(pk[0], row, 0, fl, qp);
    if (G > 1) m1_load(pk[1], row, 1, fl, qp);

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
        const int h = 2 * g + f;  // this lane's K128 epoch (half f of group g)
        // elements 32 q' .. 32 q' + 31 of the epoch = LDS chunks 2 q', 2 q' + 1 (two 8-element groups each)
        const uint4 xa = *(const uint4*)(lds + (h * 8 + 2 * qp) * 16);
        const uint4 xb = *(const uint4*)(lds + (h * 8 + 2 * qp + 1) * 16);
        unsigned w[4];
        m1_codes<PL>(cur, w);
        int lo, hi;
#if defined(__gfx1201__)
        if (PL != 3) {  // planted 3 on gfx1201: the signed recentering (u ^ 8) is lost
#pragma unroll
            for (int k = 0; k < 4; ++k) w[k] ^= 0x88888888u;
        }
        lo = m1_dot8<true, false>(w[0], xa.x, 0);
        lo = m1_dot8<true, false>(w[1], xa.z, lo);
        lo = m1_dot8<true, false>(w[2], xb.x, lo);
        lo = m1_dot8<true, false>(w[3], xb.z, lo);
        if (PL == 1) {  // planted 1: the Hn plane treated unsigned
            hi = m1_dot8<true, false>(w[0], xa.y, 0);
            hi = m1_dot8<true, false>(w[1], xa.w, hi);
            hi = m1_dot8<true, false>(w[2], xb.y, hi);
            hi = m1_dot8<true, false>(w[3], xb.w, hi);
        } else {
            hi = m1_dot8<true, true>(w[0], xa.y, 0);
            hi = m1_dot8<true, true>(w[1], xa.w, hi);
            hi = m1_dot8<true, true>(w[2], xb.y, hi);
            hi = m1_dot8<true, true>(w[3], xb.w, hi);
        }
#else
        lo = m1_dot8<false, false>(w[0], xa.x, 0);
        lo = m1_dot8<false, false>(w[1], xa.z, lo);
        lo = m1_dot8<false, false>(w[2], xb.x, lo);
        lo = m1_dot8<false, false>(w[3], xb.z, lo);
        if (PL == 1) {
            hi = m1_dot8<false, false>(w[0], xa.y, 0);
            hi = m1_dot8<false, false>(w[1], xa.w, hi);
            hi = m1_dot8<false, false>(w[2], xb.y, hi);
            hi = m1_dot8<false, false>(w[3], xb.w, hi);
        } else {
            hi = m1_dot8<false, true>(w[0], xa.y, 0);
            hi = m1_dot8<false, true>(w[1], xa.w, hi);
            hi = m1_dot8<false, true>(w[2], xb.y, hi);
            hi = m1_dot8<false, true>(w[3], xb.w, hi);
        }
#endif
        // reduce4 inside the 4-lane half cohort (row_xmask 1, 2): every lane of cohort half f holds C_h.
        int c = lo + hi * 16;
        c = m1_xmask_add<0x161>(c);
        c = m1_xmask_add<0x162>(c);
#if !defined(__gfx1201__)
        if (PL != 3) c -= 8 * *(const int*)(lds + PAY + H * 4 + h * 4);
#endif
        if (PL == 7 && g == G - 1 && f == 1) c = 0;  // planted 7: the last K128 epoch is omitted
        // lane 0 (half 0) takes C_1 from lane 4 (half 1) of its cohort
        const int c1 = __builtin_amdgcn_update_dpp(0, c, 0x164, 0xf, 0xf, true);
        const float d0 = *(const float*)(lds + PAY + (2 * g) * 4);
        const float d1 = *(const float*)(lds + PAY + (2 * g + 1) * 4);
        const float p0 = __fmul_rn(m1_f16_lo(PL == 2 ? cur.hdr.y : cur.hdr.x), d0);
        const float p1 = __fmul_rn(m1_f16_lo(PL == 2 ? cur.hdr.x : cur.hdr.y), d1);
        if (PL == 4) {
            // planted defect: the two epochs of the group are folded in swapped order
            sum = __fmaf_rn(p1, (float)c1, sum);
            sum = __fmaf_rn(p0, (float)c, sum);
        } else {
            sum = __fmaf_rn(p0, (float)c, sum);
            sum = __fmaf_rn(p1, (float)c1, sum);
        }
        if (g + 2 < G) m1_load(pk[g & 1], row, g + 2, fl, qp);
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
