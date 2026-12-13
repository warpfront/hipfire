// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.
//
// Grouped symmetric MQ4G256V2 (qt44) experts x int8 activations, ONE-ROW decode twin (gfx1100, gfx1151;
// gfx1201 sign convention in the same source). Product default on exact gfx1100 and gfx1201 (selector
// `expert_m1` in crates/rdna-compute/src/moe_grouped_qt44_iu4.rs, load attests `experts_symmetric`; lab
// arming `Gpu::lab_expert_m1_*` for the shadow harness; gfx1201 receipt receipts/expert/s2/S2-gfx1201.md) for exactly
// (M, K, m_total, x_src_rows, x_row_div) = (2304, {2304 | 1280}, 128, 8, 1) on the Inkling one-row decode
// recipe. Design: inkling/pmrg/EXPERT-M1-DESIGN.md section 3 (verdict EXPERT-M1-VERDICT.md wins).
//
// Same 72-byte kernarg image and the same F32 grouped output as `moe_grouped_qt44_a8_sym.gfx11.hip`
// (`nt2r1` / `nt4r1`), bit-identical for the one-row route contract: each expert tile t has ONE live slot
// `s = sorted[16 t]` at row 16 t, rows 16 t + 1 .. 16 t + 15 are pads and the output is zero there.
//
// Schedule (design section 3, one schedule, no knobs): grid (144, 8, 1), 128 threads, one WG = one expert
// tile t = blockIdx.y and 16 adjacent output channels 16 * blockIdx.x ...; wave w owns 4 channels; an
// 8-lane cohort (j = lane >> 3, q = lane & 7) covers all 128 K elements of one output / epoch. Native qt44
// weights are read straight from global memory (header b64 + 2 x b64 payload per lane and K256 group, a
// two-packet register ring), no W staging. Each signed activation byte x is split IN THE CTA into two
// four-bit planes, x = u4(L) + 16 * i4(Hn), published once to LDS (2448 B GU / 1360 B down); two
// `v_dot8_i32_iu4` per weight dword then give lo = sum u * L and hi = sum u * Hn exactly, and
// C_h = reduce8(lo + 16 hi) - 8 s_h (gfx11: unsigned codes + header code sum; gfx1201: signed u ^ 8 codes,
// no sum). reduce8 = three DPP adds (row_xmask 1, 2, 4) inside each 8-lane cohort. Lane q = 0 folds
// `sum = fma(mul_RN(sc, d_h), float(C_h), sum)` over ascending h from +0 (the incumbent's order), stores the
// live row and the 15 pad rows are written +0 cooperatively.
//
// Lab planted-defect entries (`_p<N>`, never selected by the product route; the design gate-3 controls):
//  1 swapped nibble sign (Hn plane treated unsigned)   2 swapped half-epoch scales
//  3 lost -8 s seed (gfx1201: lost u ^ 8 recentering)                                     4 the two epochs of a K256 group folded in swapped order
//  5 pad stores omitted                                 6 slot = t (rank) instead of sorted[16 t]
//  7 last K128 epoch omitted

#include <hip/hip_runtime.h>
#include <stdint.h>

#if !defined(__gfx1100__) && !defined(__gfx1151__) && !defined(__gfx1201__) && defined(__HIP_DEVICE_COMPILE__)
#error "moe_grouped_qt44_a8_sym_m1.hip is gfx1100 / gfx1151 / gfx1201 only"
#endif

#define M1_BLOCK_BYTES 136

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

struct m1_pkt {
    uint2 hdr;
    uint2 p[2];
};

__device__ __forceinline__ void m1_load(m1_pkt& o, const unsigned char* row, int g, int q) {
    const unsigned char* b = row + (size_t)g * M1_BLOCK_BYTES;
    o.hdr = *(const uint2*)b;
    o.p[0] = *(const uint2*)(b + 8 + 8 * q);
    o.p[1] = *(const uint2*)(b + 8 + 64 + 8 * q);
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
    const unsigned char* row = W + (size_t)r * (G * M1_BLOCK_BYTES);

    m1_pkt pk[2];
    m1_load(pk[0], row, 0, q);
    if (G > 1) m1_load(pk[1], row, 1, q);

    // CTA prologue: split the slot's X into the two nibble planes + publish d and the code sum.
    const unsigned char* xs = Xq + (size_t)(slot / x_row_div) * M1_BLOCK_BYTES;
    const size_t x_epoch_bytes = (size_t)x_src_rows * M1_BLOCK_BYTES;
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
            unsigned w0 = f ? cur.p[1].x : cur.p[0].x;
            unsigned w1 = f ? cur.p[1].y : cur.p[0].y;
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
    extern "C" __global__ __launch_bounds__(128) void moe_grouped_qt44_a8_sym_m1_##NAME(                   \
        const unsigned long long* __restrict__ expert_weight_ptrs, const int* __restrict__ expert_tile_ids, \
        const int* __restrict__ expert_offsets, const int* __restrict__ sorted_slot_index,                  \
        const unsigned char* __restrict__ Xq, float* __restrict__ Y, int M, int Kk, int x_row_div,          \
        int m_total, int x_src_rows, int n_experts) {                                                       \
        m1_body<K, PL>(expert_weight_ptrs, expert_tile_ids, sorted_slot_index, Xq, Y, M, x_row_div,         \
                       m_total, x_src_rows, n_experts);                                                     \
    }

M1_ENTRY(gu, 2304, 0)
M1_ENTRY(down, 1280, 0)
M1_ENTRY(gu_p1, 2304, 1)
M1_ENTRY(gu_p2, 2304, 2)
M1_ENTRY(gu_p3, 2304, 3)
M1_ENTRY(gu_p4, 2304, 4)
M1_ENTRY(gu_p5, 2304, 5)
M1_ENTRY(gu_p6, 2304, 6)
M1_ENTRY(gu_p7, 2304, 7)
M1_ENTRY(down_p1, 1280, 1)
M1_ENTRY(down_p2, 1280, 2)
M1_ENTRY(down_p3, 1280, 3)
M1_ENTRY(down_p4, 1280, 4)
M1_ENTRY(down_p5, 1280, 5)
M1_ENTRY(down_p6, 1280, 6)
M1_ENTRY(down_p7, 1280, 7)
