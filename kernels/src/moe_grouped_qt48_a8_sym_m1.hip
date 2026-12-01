// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.
//
// Grouped symmetric MQ5G256V2 (qt48) experts x int8 activations (W4A8), ONE-ROW decode twin (gfx1100;
// gfx1151 in the same source, never bound by the product selector). The qt48 twin of
// `moe_grouped_qt49_a8_sym_m1.hip`: same grouped ABI and kernargs, same tile-run scheme, same
// `block_i8_128` activation sidecar, same F32 output and the same fold, so for equal
// inputs the output is bit-identical to the grouped `moe_grouped_qt48_a8_sym_gfx11` entry's one-row
// result. Product-default on exact gfx1100: binds the exact Inkling one-row
// decode tuple (M, K, m_total, x_src_rows, x_row_div) = (2304, {2304 | 1280},
// 128, 8, 1) when the load attests symmetric qt48 experts (every other shape
// runs the incumbent entry).
//
// Weights are symmetric (`zp == -16 * sc`, `w = sc * (u - 16)`). The codes `u` enter the dot raw and
// UNSIGNED (0..31) against the signed int8 activations, and the zero point rides in the `-16 * s`
// chain seed (`s` = the slot's exact int32 code sum from the sidecar header), so the chain equals
// `sum (u - 16) * x` exactly. Per output and ascending K128 epoch h:
//   C_h = -16 * s_h + exact int32 sum_k128(X_signed * U_unsigned)   (4 sdot4 per lane)
//   sum = fma(RN(sc_h * d_h), float(C_h), sum), sum starts +0
//
// Schedule (one schedule, no knobs): grid (144, 8, 1), 128 threads, one WG = one expert
// tile t = blockIdx.y and 16 adjacent output channels 16 * blockIdx.x ...; wave w owns 4 channels; an
// 8-lane cohort (j = lane >> 3, q = lane & 7) covers all 128 K elements of one output / epoch. Native qt48
// weights are read straight from global memory (8-byte header + 2 x 10-byte epoch payloads per lane and
// K256 group, a two-group register ring), no W staging. The 5-bit codes are expanded IN REGISTERS to
// unsigned bytes (never reuse the qt44/qt49 nibble thresholds or the grouped kernel's WMMA packing here:
// this fold is scalar SIMT, not WMMA; the 0..31 codes need full bytes, not nibbles). The sidecar X epoch
// is un-permuted to logical K order in the CTA prologue (the sidecar stores nibble-pair order; the twin
// consumes logical order, mirroring the CPU reference) and published once to LDS (128 B per K128 epoch,
// the same shape as the qt49 twin's LDS); four `sdot4` per lane per epoch then give C_h exactly
// (weight bytes are all < 128, so signed sdot4 equals the unsigned dot), and reduce8 = three DPP adds
// (row_xmask 1, 2, 4) inside each 8-lane cohort. Lane q = 0
// folds `sum = fma(RN(sc_h, d_h), float(C_h), sum)` over ascending h (the incumbent's order), stores the
// live row and the 15 pad rows are written +0 cooperatively.
//
// Lab planted-defect entries (`_p<N>`, never selected by the product route):
//  1 X treated unsigned (sign bits flipped)                       2 swapped half-epoch scales
//  3 lost -16 s seed                                              4 the two epochs of a K256 group folded in swapped order
//  5 pad stores omitted                                           6 slot = t (rank) instead of sorted[16 t]
//  7 last K128 epoch omitted
//
// Never reuse qt44/qt49 dequant/threshold constants across widths: every width-derived number here (168 B
// groups, 80 B epochs, 10-byte lane shares, 5-bit LSB-first packs, the -16 seed) comes from the qt48 container.

#include <hip/hip_runtime.h>
#include <stdint.h>

#if !defined(__gfx1100__) && !defined(__gfx1151__) && defined(__HIP_DEVICE_COMPILE__)
#error "moe_grouped_qt48_a8_sym_m1.hip is gfx1100 / gfx1151 only"
#endif

#define M1Q_BLOCK_BYTES 168
#define M1Q_X_BLOCK_BYTES 136

__device__ __forceinline__ float m1q_f16_lo(unsigned int w) {
    return (float)__builtin_bit_cast(_Float16, (unsigned short)(w & 0xFFFFu));
}

// Byte dot: RDNA3 has no dot1-insts, so `__builtin_amdgcn_sdot4` does not
// compile for gfx1100 (this kernel never built with it). `sudot4` with both
// operands signed is the same exact int32 signed dot (the tree's `gemv_mq8g256`
// pattern). Weight bytes are 0..31 (< 128), so signed == unsigned for them;
// X bytes are signed int8.
// v_dot4: signed x signed 4-byte dot, no clamp.
template <bool AS, bool BS>
__device__ __forceinline__ int m1q_dot4(unsigned a, unsigned b, int c) {
    return __builtin_amdgcn_sudot4(AS, (int)a, BS, (int)b, c, false);
}

// DPP row_xmask:MASK (lane ^ MASK inside a 16-lane row), all lanes active.
template <int CTRL>
__device__ __forceinline__ int m1q_xmask_add(int v) {
    return v + __builtin_amdgcn_update_dpp(0, v, CTRL, 0xf, 0xf, true);
}

struct m1q_pkt {
    uint2 hdr;      // [sc0 f16][zp0 f16] [sc1 f16][zp1 f16] (zp halves unread)
    unsigned char pay[2][10];  // per K128 epoch: 2 five-byte groups (16 codes)
};

__device__ __forceinline__ void m1q_load(m1q_pkt& o, const unsigned char* row, int g, int q) {
    const unsigned char* b = row + (size_t)g * M1Q_BLOCK_BYTES;
    o.hdr = *(const uint2*)b;
    // Byte-wise payload reads: lane q's 10 bytes sit at 2-byte alignment for
    // odd q, and the compiler may assume dword alignment from a wider type.
    const unsigned char* p0 = b + 8 + (size_t)10 * q;
    const unsigned char* p1 = b + 8 + 80 + (size_t)10 * q;
#pragma unroll
    for (int i = 0; i < 10; ++i) {
        o.pay[0][i] = p0[i];
        o.pay[1][i] = p1[i];
    }
}

// One five-byte group (8 LSB-first 5-bit codes) -> the 8 UNSIGNED codes (0..31).
__device__ __forceinline__ void m1q_expand_8(unsigned b0, unsigned b1, unsigned b2, unsigned b3,
                                             unsigned b4, unsigned* u) {
    u[0] = (b0 & 0x1fu);
    u[1] = (((b0 >> 5) & 0x07u) | ((b1 & 0x03u) << 3));
    u[2] = ((b1 >> 2) & 0x1fu);
    u[3] = (((b1 >> 7) & 0x01u) | ((b2 & 0x0fu) << 1));
    u[4] = (((b2 >> 4) & 0x0fu) | ((b3 & 0x01u) << 4));
    u[5] = ((b3 >> 1) & 0x1fu);
    u[6] = (((b3 >> 6) & 0x03u) | ((b4 & 0x07u) << 2));
    u[7] = ((b4 >> 3) & 0x1fu);
}

// Two five-byte groups (16 codes, 10 bytes) -> 16 codes packed as bytes in
// four dwords (the dot consumes bytes: 0..31 needs the full byte, unlike the
// qt44/qt49 nibble twins).
__device__ __forceinline__ void m1q_expand_16bytes(const unsigned char* p, unsigned* w) {
    unsigned u[16];
    m1q_expand_8(p[0], p[1], p[2], p[3], p[4], u);
    m1q_expand_8(p[5], p[6], p[7], p[8], p[9], u + 8);
    w[0] = u[0] | (u[1] << 8) | (u[2] << 16) | (u[3] << 24);
    w[1] = u[4] | (u[5] << 8) | (u[6] << 16) | (u[7] << 24);
    w[2] = u[8] | (u[9] << 8) | (u[10] << 16) | (u[11] << 24);
    w[3] = u[12] | (u[13] << 8) | (u[14] << 16) | (u[15] << 24);
}

template <int K, int PL>
__device__ __forceinline__ void m1q_body(const unsigned long long* __restrict__ expert_weight_ptrs,
                                        const int* __restrict__ expert_tile_ids,
                                        const int* __restrict__ expert_offsets,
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
    const unsigned char* row = W + (size_t)r * (G * M1Q_BLOCK_BYTES);

    m1q_pkt pk[2];
    m1q_load(pk[0], row, 0, q);
    if (G > 1) m1q_load(pk[1], row, 1, q);

    // CTA prologue: publish the slot's X into LDS in LOGICAL K order, 8 bytes
    // per group (the twin consumes logical bytes directly: 5-bit codes need
    // full bytes, so there is no L/Hn nibble split as in the qt44/qt49 twins).
    // The `block_i8_128` sidecar stores each K128 epoch permuted ("nibble-pair
    // order": logical element 8i+b lives at sidecar byte 8*pair_order(8i+b),
    // i.e. the even sub-indices first, then the odd ones), so each 8-byte group
    // is read as two 4-byte halves and interleaved back to logical order. d and
    // the code sum publish alongside, as in the qt49 twin.
    const unsigned char* xs = Xq + (size_t)(slot / x_row_div) * M1Q_X_BLOCK_BYTES;
    const size_t x_epoch_bytes = (size_t)x_src_rows * M1Q_X_BLOCK_BYTES;
    for (int n = tid; n < H * 16; n += 128) {
        const int h = n >> 4, i = n & 15;
        const unsigned char* b = xs + (size_t)h * x_epoch_bytes + 8 + 8 * i;
        const unsigned lo = *(const unsigned*)b;       // logical 8i + {0,2,4,6}
        const unsigned hi = *(const unsigned*)(b + 4); // logical 8i + {1,3,5,7}
        // Un-permute to logical K order first (sidecar holds
        // [l0,l2,l4,l6,l1,l3,l5,l7] per 8; logical is [l0..l7]).
        const unsigned lb0 = lo & 0xffu, lb2 = (lo >> 8) & 0xffu;
        const unsigned lb4 = (lo >> 16) & 0xffu, lb6 = (lo >> 24) & 0xffu;
        const unsigned lb1 = hi & 0xffu, lb3 = (hi >> 8) & 0xffu;
        const unsigned lb5 = (hi >> 16) & 0xffu, lb7 = (hi >> 24) & 0xffu;
        const unsigned wlo = lb0 | (lb1 << 8) | (lb2 << 16) | (lb3 << 24);
        const unsigned whi = lb4 | (lb5 << 8) | (lb6 << 16) | (lb7 << 24);
        *(uint2*)(lds + n * 8) = make_uint2(wlo, whi);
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
        const m1q_pkt cur = pk[g & 1];
        float pv[2] = {0.0f, 0.0f};
        int cv[2] = {0, 0};
#pragma unroll
        for (int f = 0; f < 2; ++f) {
            const int h = 2 * g + f;
            if (PL == 7 && h == H - 1) continue;
            const uint4 xl = *(const uint4*)(lds + (h * 8 + q) * 16);
            unsigned w[4];
            m1q_expand_16bytes(cur.pay[f], w);
            int c = 0;
            if (PL == 1) {  // planted 1: the X bytes treated unsigned
                c = m1q_dot4<true, false>(w[0], xl.x, c);
                c = m1q_dot4<true, false>(w[1], xl.y, c);
                c = m1q_dot4<true, false>(w[2], xl.z, c);
                c = m1q_dot4<true, false>(w[3], xl.w, c);
            } else {
                c = m1q_dot4<true, true>(w[0], xl.x, c);
                c = m1q_dot4<true, true>(w[1], xl.y, c);
                c = m1q_dot4<true, true>(w[2], xl.z, c);
                c = m1q_dot4<true, true>(w[3], xl.w, c);
            }
            c = m1q_xmask_add<0x161>(c);
            c = m1q_xmask_add<0x162>(c);
            c = m1q_xmask_add<0x164>(c);
            // C_h = reduce8(sum u*x) - 16 s_h (the symmetric mid-16 zero point).
            if (PL != 3) c -= 16 * *(const int*)(lds + PAY + H * 4 + h * 4);
            const float d = *(const float*)(lds + PAY + h * 4);
            const unsigned swh = ((PL == 2) ? !f : f) ? cur.hdr.y : cur.hdr.x;
            const float p = __fmul_rn(m1q_f16_lo(swh), d);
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
        if (g + 2 < G) m1q_load(pk[g & 1], row, g + 2, q);
    }

    if (q == 0) ytile[r - blockIdx.x * 16] = sum;
    if (PL != 5)
        for (int a = tid; a < 240; a += 128) ytile[(size_t)(1 + (a >> 4)) * M + (a & 15)] = 0.0f;
}

#define M1Q_ENTRY(NAME, K, PL)                                                                          \
    extern "C" __global__ __launch_bounds__(128) void moe_grouped_qt48_a8_sym_m1_##NAME(                 \
        const unsigned long long* __restrict__ expert_weight_ptrs, const int* __restrict__ expert_tile_ids, \
        const int* __restrict__ expert_offsets, const int* __restrict__ sorted_slot_index,                  \
        const unsigned char* __restrict__ Xq, float* __restrict__ Y, int M, int Kk, int x_row_div,          \
        int m_total, int x_src_rows, int n_experts) {                                                       \
        m1q_body<K, PL>(expert_weight_ptrs, expert_tile_ids, expert_offsets, sorted_slot_index, Xq, Y, M, x_row_div,        \
                        m_total, x_src_rows, n_experts);                                                    \
    }

M1Q_ENTRY(gu, 2304, 0)
M1Q_ENTRY(down, 1280, 0)
M1Q_ENTRY(gu_p1, 2304, 1)
M1Q_ENTRY(gu_p2, 2304, 2)
M1Q_ENTRY(gu_p3, 2304, 3)
M1Q_ENTRY(gu_p4, 2304, 4)
M1Q_ENTRY(gu_p5, 2304, 5)
M1Q_ENTRY(gu_p6, 2304, 6)
M1Q_ENTRY(gu_p7, 2304, 7)
M1Q_ENTRY(down_p1, 1280, 1)
M1Q_ENTRY(down_p2, 1280, 2)
M1Q_ENTRY(down_p3, 1280, 3)
M1Q_ENTRY(down_p4, 1280, 4)
M1Q_ENTRY(down_p5, 1280, 5)
M1Q_ENTRY(down_p6, 1280, 6)
M1Q_ENTRY(down_p7, 1280, 7)
