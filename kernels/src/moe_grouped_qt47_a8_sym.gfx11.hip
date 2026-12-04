// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.
//
// Grouped symmetric MQ6G256V2 (qt47) experts x int8 activations (W6A8), gfx1100 /
// gfx1151 (RDNA3 wave32 `v_wmma_i32_16x16x16_iu8`). The gfx11 twin of
// `moe_grouped_qt47_a8_sym.gfx12.hip`: same grouped ABI and kernargs, same tile-run scheme, same
// `block_i8_128` activation sidecar of `quantize_int8_mmq_ds128` (136 B per K128: `[f32 d][i32 s]`
// [128 i8], epoch-major `[K/128, x_src_rows]`), same F32 output and the same fold, so for equal
// inputs the output is bit-identical to the gfx1201 kernel's. Weights are symmetric
// (`zp == -32 * sc`, `w = sc * (u - 32)`). The codes `u` enter the WMMA raw and UNSIGNED (0..63)
// against the signed int8 activations, and the zero point rides in the chain seed `-32 * s` (`s` =
// the slot's exact int32 code sum from the sidecar header), so the chain equals the gfx1201
// kernel's signed `sum (u - 32) * x` exactly. Per output and ascending K128 epoch h:
//   C_h = -32 * s_h + exact int32 sum_k128(X_signed * U_unsigned)   (8 K16 WMMA steps)
//   sum = fma(RN(sc_h * d_h), float(C_h), sum), sum starts +0
//
// RDNA3 WMMA operand form (wave32): A and B are 16 int8 per lane (one K16 step), lanes r and r + 16
// carry identical operands, and C element j of lane L is C[2j + (L >> 4)][L & 15]. The kernel puts
// the ACTIVATIONS on A (C rows = grouped token slots) and the expanded WEIGHTS on B (C columns =
// weight rows), as `gemm_mq4g256v2_residual_mmq_i8.gfx11.hip` does, so the row scale is the lane's
// own and each store instruction writes two 64-byte runs of `Y = [m_total][M]`.
//
// Data movement per K128 epoch:
// - Activations: the CTA's `NT` 16-slot tiles (2 KB each) are loaded once per CTA, one 16-byte chunk
//   per thread per tile, into a double-buffered LDS plane (chunk c of slot e at chunk c ^ (e & 7)),
//   and every wave reads its A operands from it (one b128 per step and tile). Slot scales `d` and
//   code sums `s` go to LDS in C-row order (slot 2j + hi at index 8 * hi + j), two b128 reads each
//   per tile.
// - Weights, exchange form (`NX` = false): per K256 group each lane loads the 96 payload bytes of one
//   of its row's two epochs (lane half hi takes epoch 2g + hi, six b128; the row's whole 200-byte
//   group is requested at once) and the other half-row's lanes take them with `v_permlanex16`. Direct
//   form (`NX` = true, `nt2r2`): the two 16-lane rows of the wave load the same 192 payload bytes
//   (twelve b128, identical addresses coalesce), so the 24 `v_permlanex16` plus 24 select per epoch
//   and fragment disappear (about a quarter of the VALU per WMMA at nt2r2). The K16 B operand is the
//   four three-byte groups of the step (16 codes, 12 bytes at epoch-relative bytes `96 * hi + 12 * s`),
//   expanded to the nibble-pair byte order of the activations (per 8 elements: e0 e2 e4 e6 |
//   e1 e3 e5 e7), so no byte shuffle exists in the K loop. The int32 chain is exact and order
//   independent.
// - Weights and activations of K256 group g + PD are requested while group g computes (a PD-deep
//   register ring); one barrier per K128 epoch.
//
// The chain seed `-32 * s` is formed once when a tile is published (stored to LDS as `-32 * s`), not per
// lane per epoch; the permlane `old` operand is left undefined (every lane is active and every source
// lane valid), so no copy of the operand is made. Neither changes a value.
//
// Tiling: 4 waves per CTA, `RF` 16-row weight fragments per wave (CTA = 64 * RF weight rows), `NT`
// 16-slot tiles of one expert run per CTA (`NT`-aligned runs from `expert_offsets`).
//
// Status: MEASURED on gfx1100 (RX 7900 XTX, HIP 7.17). The dequant math is pinned by the CPU
// `unpack6` unit test (`moe_grouped_qt47_a8.rs`); the per-entry GPU oracle
// (`moe_grouped_qt47_gfx11_oracle`) bit-checks every entry against a CPU recompute (bit-identical
// entries, 128/128 exact at 3 token counts x gate_up/down), and the selector pins `(2, 1)` at every
// width (`receipts/selectors/qt47_gfx11_a8_default.json`; `nt2r2` is 4.7-6.3x slower in every cell
// so RF=2 is never selected, no xlds analogue admitted). Never reuse the qt44 4096/12288-row
// constants here.

#include <hip/hip_runtime.h>
#include <stdint.h>

#if !defined(__gfx1100__) && !defined(__gfx1151__) && defined(__HIP_DEVICE_COMPILE__)
#error "moe_grouped_qt47_a8_sym.gfx11.hip is gfx1100 / gfx1151 only"
#endif

typedef int a7g11_i32x4 __attribute__((ext_vector_type(4)));
typedef int a7g11_i32x8 __attribute__((ext_vector_type(8)));
typedef float a7g11_f32x4 __attribute__((ext_vector_type(4)));

#define A7G11_BLOCK_BYTES 200
// Activation sidecar pitch: X stays the `block_i8_128` of `quantize_int8_mmq_ds128` (136 B per K128),
// only the weight groups grow to 200 B.
#define A7G11_X_BLOCK_BYTES 136

// Memory accessors. Production builds dereference directly. The bounds guard (lab only,
// `-DA7G11_GUARD`, raon/pfx/ev/xmoe) compiles every global and LDS access through a range check that
// counts a violation per region and skips the access; the index expressions are the same.
enum { A7G11_R_PTRS, A7G11_R_TILES, A7G11_R_OFFS, A7G11_R_SORT, A7G11_R_X, A7G11_R_Y, A7G11_R_W, A7G11_R_LDS_XS, A7G11_R_LDS_DS, A7G11_R_LDS_SS, A7G11_R_N };
#ifdef A7G11_GUARD
__device__ unsigned long long a7g11_glo[A7G11_R_N], a7g11_ghi[A7G11_R_N], a7g11_viol[A7G11_R_N];
__device__ unsigned long long a7g11_wlo[256], a7g11_whi[256];
template <typename T>
__device__ __forceinline__ bool a7g11_ok(const void* p, int r, int e) {
    const unsigned long long a = (unsigned long long)p;
    const unsigned long long lo = r == A7G11_R_W ? a7g11_wlo[e] : a7g11_glo[r], hi = r == A7G11_R_W ? a7g11_whi[e] : a7g11_ghi[r];
    if (a < lo || a + sizeof(T) > hi) {
        atomicAdd(&a7g11_viol[r], 1ull);
        return false;
    }
    return true;
}
template <typename T>
__device__ __forceinline__ T a7g11_ld(const void* p, int r, int e = 0) {
    T z;
    __builtin_memset(&z, 0, sizeof z);
    return a7g11_ok<T>(p, r, e) ? *(const T*)p : z;
}
template <typename T>
__device__ __forceinline__ void a7g11_st(void* p, T v, int r) {
    if (a7g11_ok<T>(p, r, 0)) *(T*)p = v;
}
// LDS: range is the byte window [base, base + size) of the named array.
template <typename T>
__device__ __forceinline__ T a7g11_lds_ld(const void* base, size_t size, const void* p, int r) {
    const unsigned long long a = (unsigned long long)p, b = (unsigned long long)base;
    if (a < b || a + sizeof(T) > b + size) {
        atomicAdd(&a7g11_viol[r], 1ull);
        T z;
        __builtin_memset(&z, 0, sizeof z);
        return z;
    }
    return *(const T*)p;
}
template <typename T>
__device__ __forceinline__ void a7g11_lds_st(const void* base, size_t size, void* p, T v, int r) {
    const unsigned long long a = (unsigned long long)p, b = (unsigned long long)base;
    if (a < b || a + sizeof(T) > b + size) {
        atomicAdd(&a7g11_viol[r], 1ull);
        return;
    }
    *(T*)p = v;
}
#else
template <typename T>
__device__ __forceinline__ T a7g11_ld(const void* p, int, int = 0) {
    return *(const T*)p;
}
template <typename T>
__device__ __forceinline__ void a7g11_st(void* p, T v, int) {
    *(T*)p = v;
}
template <typename T>
__device__ __forceinline__ T a7g11_lds_ld(const void*, size_t, const void* p, int) {
    return *(const T*)p;
}
template <typename T>
__device__ __forceinline__ void a7g11_lds_st(const void*, size_t, void* p, T v, int) {
    *(T*)p = v;
}
#endif

__device__ __forceinline__ float a7g11_f16_lo(unsigned int w) {
    return (float)__builtin_bit_cast(_Float16, (unsigned short)(w & 0xFFFFu));
}

// One three-byte group (4 LSB-first 6-bit codes) -> the 4 UNSIGNED codes (0..63). The mid-32
// recenter rides in the `-32 * s` chain seed, so the codes enter the WMMA raw.
__device__ __forceinline__ void a7g11_expand_4(unsigned b0, unsigned b1, unsigned b2, unsigned* u) {
    u[0] = (b0 & 0x3fu);
    u[1] = (((b0 >> 6) & 0x03u) | ((b1 & 0x0fu) << 2));
    u[2] = (((b1 >> 4) & 0x0fu) | ((b2 & 0x03u) << 4));
    u[3] = ((b2 >> 2) & 0x3fu);
}

// Four three-byte groups (16 codes, 12 bytes) -> the K16 B operand in the activations'
// nibble-pair byte order: bytes 0..3 = elements 0,2,4,6, bytes 4..7 = 1,3,5,7 of the first 8,
// then the next 8.
__device__ __forceinline__ a7g11_i32x4 a7g11_b16(const unsigned char* p) {
    unsigned u[16];
    a7g11_expand_4(p[0], p[1], p[2], u);
    a7g11_expand_4(p[3], p[4], p[5], u + 4);
    a7g11_expand_4(p[6], p[7], p[8], u + 8);
    a7g11_expand_4(p[9], p[10], p[11], u + 12);
    a7g11_i32x4 b;
    b.x = (int)(u[0] | (u[2] << 8) | (u[4] << 16) | (u[6] << 24));
    b.y = (int)(u[1] | (u[3] << 8) | (u[5] << 16) | (u[7] << 24));
    b.z = (int)(u[8] | (u[10] << 8) | (u[12] << 16) | (u[14] << 24));
    b.w = (int)(u[9] | (u[11] << 8) | (u[13] << 16) | (u[15] << 24));
    return b;
}

__device__ __forceinline__ unsigned a7g11_xrow(unsigned v) {
    // Value of the same lane index in the opposite 16-lane row. The `old` operand is dead (every lane
    // is active and every source lane valid), so it is left undefined: no copy of `v` is made for it.
    int dead;
    return (unsigned)__builtin_amdgcn_permlanex16(dead, (int)v, 0x76543210, 0xfedcba98, false, false);
}

// One lane's raw share of one weight fragment for one K256 group. Exchange form (NX = false): the 96
// payload bytes of epoch 2g + hi (24 dwords), the other half-row's lanes take them with
// `v_permlanex16`. Direct form (NX = true): both epochs' 192 bytes (48 dwords), the two 16-lane rows
// of the wave load the same bytes, no exchange. Both epochs' row scales either way.
template <bool NX>
struct a7g11_wraw {
    a7g11_i32x4 v[NX ? 12 : 6];
    float sc0, sc1;
};

template <bool NX>
__device__ __forceinline__ void a7g11_load_w(a7g11_wraw<NX>& o, const unsigned char* row, int e, int g, int hi) {
    const unsigned char* p = row + (size_t)g * A7G11_BLOCK_BYTES;
    const uint2 hdr = a7g11_ld<uint2>(p, A7G11_R_W, e);
    o.sc0 = a7g11_f16_lo(hdr.x);
    o.sc1 = a7g11_f16_lo(hdr.y);
    const unsigned char* q = p + 8 + (NX ? 0 : 96 * hi);
#pragma unroll
    for (int k = 0; k < (NX ? 12 : 6); ++k) o.v[k] = a7g11_ld<a7g11_i32x4>(q + 16 * k, A7G11_R_W, e);
}

// NT 16-slot tiles per run, RF 16-row fragments per wave, PD-deep K256 prefetch ring, NX direct weight
// form (no exchange). One barrier per K128 epoch.
template <int NT, int RF, int PD, bool NX, bool FULL>
__device__ __forceinline__ void a7g11_body(const unsigned char* const (&wrow)[RF], const unsigned char* const (&xsrc)[NT],
                                           const bool (&xlive)[NT], float* __restrict__ Y, int tile, int ntv, int rbase,
                                           int M, int K, int m_total, size_t x_epoch_bytes, int lr, int hi, int t, int ex,
                                           unsigned char* __restrict__ xs, float* __restrict__ ds, int* __restrict__ ss) {
    // LDS plane per buffer: NT tiles x 16 slots x 128 B; scales and (-32 * code sums) NT x 16 each.
    constexpr int XS_TILE = 16 * 128;
    constexpr int NPL = 2;
    const size_t xs_size = (size_t)NPL * NT * XS_TILE, ds_size = (size_t)NPL * NT * 16 * sizeof(float);
    const int xe = t >> 3, xc = t & 7;                  // cooperative load: slot, 16-byte chunk
    const int xs_store = xe * 128 + 16 * (xc ^ (xe & 7));
    const int ds_store = (xe & 1) * 8 + (xe >> 1);       // C-row order

    float sum[NT][RF][8];
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int rf = 0; rf < RF; ++rf)
#pragma unroll
            for (int j = 0; j < 8; ++j) sum[i][rf][j] = 0.0f;

    const int groups = K >> 8;
    // Prefetch ring: group g's weights and activations (both of its K128 epochs) sit in slot g % PD
    // and are requested PD groups before they are consumed (the loop below is unrolled by PD so slots
    // index statically). Each row's whole 200-byte group is requested at once.
    a7g11_wraw<NX> wq[PD][RF];
    a7g11_i32x4 xq[PD][2][NT];
    float dq[PD][2][NT];
    int sq[PD][2][NT];

    auto load = [&](int d, int g) {
#pragma unroll
        for (int rf = 0; rf < RF; ++rf) a7g11_load_w<NX>(wq[d][rf], wrow[rf], ex, g, hi);
#pragma unroll
        for (int e = 0; e < 2; ++e) {
#pragma unroll
            for (int i = 0; i < NT; ++i) {
                if (!FULL && i >= ntv) break;
                if (xlive[i]) {
                    const unsigned char* b = xsrc[i] + (size_t)(2 * g + e) * x_epoch_bytes;
                    xq[d][e][i] = a7g11_ld<a7g11_i32x4>(b + 8 + 16 * xc, A7G11_R_X);
                    const int2 hdr = a7g11_ld<int2>(b, A7G11_R_X);  // [f32 d][i32 s]
                    dq[d][e][i] = __int_as_float(hdr.x);
                    sq[d][e][i] = hdr.y;
                } else {
                    xq[d][e][i] = (a7g11_i32x4){0, 0, 0, 0};
                    dq[d][e][i] = 0.0f;
                    sq[d][e][i] = 0;
                }
            }
        }
    };

    // Publish epoch e of ring slot d into LDS plane `pl`.
    auto publish = [&](int d, int e, int pl) {
        unsigned char* xb = xs + pl * (NT * XS_TILE);
        float* db = ds + pl * (NT * 16);
        int* sb = ss + pl * (NT * 16);
#pragma unroll
        for (int i = 0; i < NT; ++i) {
            if (!FULL && i >= ntv) break;
            a7g11_lds_st<a7g11_i32x4>(xs, xs_size, xb + i * XS_TILE + xs_store, xq[d][e][i], A7G11_R_LDS_XS);
            if (xc == 0) {
                a7g11_lds_st<float>(ds, ds_size, db + i * 16 + ds_store, dq[d][e][i], A7G11_R_LDS_DS);
                a7g11_lds_st<int>(ss, ds_size, sb + i * 16 + ds_store, -32 * sq[d][e][i], A7G11_R_LDS_SS);  // chain seed
            }
        }
    };

    // Epoch 2g + e of ring slot d from plane `pl`.
    auto epoch = [&](int d, int e, int g, int pl) {
        unsigned char* xb = xs + pl * (NT * XS_TILE);
        float* db = ds + pl * (NT * 16);
        int* sb = ss + pl * (NT * 16);
        // Weight dword k (0..23) of this epoch's 96 payload bytes, per fragment.
        unsigned w[RF][NX ? 1 : 24];
        float sc[RF];
#pragma unroll
        for (int rf = 0; rf < RF; ++rf) {
            sc[rf] = e ? wq[d][rf].sc1 : wq[d][rf].sc0;
            if (!NX) {
                // Epoch e's 96 bytes: the lane half hi == e loaded them; the other half takes them from
                // the opposite 16-lane row.
#pragma unroll
                for (int k = 0; k < 24; ++k) {
                    const a7g11_i32x4 v = wq[d][rf].v[k >> 2];
                    const unsigned own = (unsigned)((k & 3) == 0 ? v.x : (k & 3) == 1 ? v.y : (k & 3) == 2 ? v.z : v.w);
                    const unsigned other = a7g11_xrow(own);
                    w[rf][NX ? 0 : k] = (hi == e) ? own : other;
                }
            }
        }
        if (!NX && e == 1 && g + PD < groups) load(d, g + PD);
        // Codes enter the WMMA unsigned (0..63); the zero point rides in the chain seed (-32 s, formed
        // when the tile was published): sum_k (u - 32) x = sum_k u x - 32 s, s = sum_k x of the slot (exact int32).
        a7g11_i32x8 c[NT][RF];
#pragma unroll
        for (int i = 0; i < NT; ++i) {
            if (!FULL && i >= ntv) break;
            const a7g11_i32x4 s0 = a7g11_lds_ld<a7g11_i32x4>(ss, ds_size, sb + i * 16 + 8 * hi, A7G11_R_LDS_SS);
            const a7g11_i32x4 s1 = a7g11_lds_ld<a7g11_i32x4>(ss, ds_size, sb + i * 16 + 8 * hi + 4, A7G11_R_LDS_SS);
            const a7g11_i32x8 seed = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
#pragma unroll
            for (int rf = 0; rf < RF; ++rf) c[i][rf] = seed;
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            a7g11_i32x4 a[NT];
#pragma unroll
            for (int i = 0; i < NT; ++i) {
                if (!FULL && i >= ntv) break;
                a[i] = a7g11_lds_ld<a7g11_i32x4>(xs, xs_size, xb + i * XS_TILE + lr * 128 + 16 * (s ^ (lr & 7)), A7G11_R_LDS_XS);
            }
#pragma unroll
            for (int rf = 0; rf < RF; ++rf) {
                // Step s covers 16 codes: the four three-byte groups at epoch-relative bytes 12 * s.
                const unsigned char* wb;
                if (NX) {
                    wb = (const unsigned char*)wq[d][rf].v + 96 * e + 12 * s;
                } else {
                    wb = (const unsigned char*)w[rf] + 12 * s;
                }
                const a7g11_i32x4 b = a7g11_b16(wb);
#pragma unroll
                for (int i = 0; i < NT; ++i) {
                    if (!FULL && i >= ntv) break;
                    c[i][rf] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a[i], false, b, c[i][rf], false);
                }
            }
        }
        if (NX && e == 1 && g + PD < groups) load(d, g + PD);
        // Fold epoch 2g + e: C row 2j + hi is slot 2j + hi of the tile; the row scale is this lane's own.
#pragma unroll
        for (int i = 0; i < NT; ++i) {
            if (!FULL && i >= ntv) break;
            const a7g11_f32x4 d0 = a7g11_lds_ld<a7g11_f32x4>(ds, ds_size, db + i * 16 + 8 * hi, A7G11_R_LDS_DS);
            const a7g11_f32x4 d1 = a7g11_lds_ld<a7g11_f32x4>(ds, ds_size, db + i * 16 + 8 * hi + 4, A7G11_R_LDS_DS);
            const float dj[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
#pragma unroll
            for (int rf = 0; rf < RF; ++rf)
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    sum[i][rf][j] = __fmaf_rn(__fmul_rn(sc[rf], dj[j]), (float)c[i][rf][j], sum[i][rf][j]);
        }
    };

#pragma unroll
    for (int d = 0; d < PD; ++d)
        if (d < groups) load(d, d);
    for (int g0 = 0; g0 < groups; g0 += PD) {
#pragma unroll
        for (int d = 0; d < PD; ++d) {
            const int g = g0 + d;
            if (g >= groups) break;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                // Epoch 2g + e -> plane parity e (the barrier below also retires every wave's reads
                // of this plane from epoch 2g + e - 2).
                publish(d, e, e);
                __syncthreads();
                epoch(d, e, g, e);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        if (!FULL && i >= ntv) break;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int pos = (tile + i) * 16 + 2 * j + hi;
            if (pos < m_total) {
                float* y = Y + (size_t)pos * M + rbase + lr;
#pragma unroll
                for (int rf = 0; rf < RF; ++rf) a7g11_st<float>(y + rf * 16, sum[i][rf][j], A7G11_R_Y);
            }
        }
    }
}

template <int NT, int RF, int PD, bool NX>
__device__ __forceinline__ void a7g11_moe(
    const unsigned long long* __restrict__ expert_weight_ptrs, const int* __restrict__ expert_tile_ids,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_slot_index,
    const unsigned char* __restrict__ Xq, float* __restrict__ Y, int M, int K, int x_row_div, int m_total,
    int x_src_rows, int n_experts) {
    constexpr int NPL = 2;
    __shared__ __attribute__((aligned(16))) unsigned char xs[NPL * NT * 16 * 128];
    __shared__ __attribute__((aligned(16))) float ds[NPL * NT * 16];
    __shared__ __attribute__((aligned(16))) int ss[NPL * NT * 16];
    const int tile = blockIdx.y;
    if (tile * 16 >= m_total) return;
    const int e = a7g11_ld<int>(expert_tile_ids + tile, A7G11_R_TILES);
    if (e < 0 || e >= n_experts) return;
    const int first = a7g11_ld<int>(expert_offsets + e, A7G11_R_OFFS) >> 4;
    if (((tile - first) % NT) != 0) return;
    const int tiles_total = m_total >> 4;
    int ntv = 1;
    while (ntv < NT && tile + ntv < tiles_total && a7g11_ld<int>(expert_tile_ids + tile + ntv, A7G11_R_TILES) == e) ++ntv;

    const int t = threadIdx.x, wave = t >> 5, lane = t & 31, lr = lane & 15, hi = lane >> 4;
    const int rbase = blockIdx.x * (64 * RF) + wave * (16 * RF);
    const size_t row_bytes = (size_t)(K >> 8) * A7G11_BLOCK_BYTES;
    const unsigned char* W = (const unsigned char*)a7g11_ld<unsigned long long>(expert_weight_ptrs + e, A7G11_R_PTRS);
    const unsigned char* wrow[RF];
#pragma unroll
    for (int rf = 0; rf < RF; ++rf) wrow[rf] = W + (size_t)(rbase + rf * 16 + lr) * row_bytes;

    // Cooperative activation source of this thread: slot (t >> 3) of each tile.
    const unsigned char* xsrc[NT];
    bool xlive[NT];
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        int slot = -1;
        if (i < ntv) slot = a7g11_ld<int>(sorted_slot_index + (tile + i) * 16 + (t >> 3), A7G11_R_SORT);
        xlive[i] = slot >= 0;
        xsrc[i] = Xq + (size_t)(xlive[i] ? slot / x_row_div : 0) * A7G11_X_BLOCK_BYTES;
    }
    const size_t x_epoch_bytes = (size_t)x_src_rows * A7G11_X_BLOCK_BYTES;
    if (ntv == NT) {
        a7g11_body<NT, RF, PD, NX, true>(wrow, xsrc, xlive, Y, tile, ntv, rbase, M, K, m_total, x_epoch_bytes, lr, hi, t, e, xs,
                                             ds, ss);
    } else {
        a7g11_body<NT, RF, PD, NX, false>(wrow, xsrc, xlive, Y, tile, ntv, rbase, M, K, m_total, x_epoch_bytes, lr, hi, t, e,
                                              xs, ds, ss);
    }
}

#define A7G11_ENTRY(NAME, NT, RF, PD, NX)                                                                     \
    extern "C" __global__ __launch_bounds__(128) void moe_grouped_qt47_a8_sym_gfx11_##NAME(                       \
        const unsigned long long* __restrict__ expert_weight_ptrs, const int* __restrict__ expert_tile_ids,       \
        const int* __restrict__ expert_offsets, const int* __restrict__ sorted_slot_index,                        \
        const unsigned char* __restrict__ Xq, float* __restrict__ Y, int M, int K, int x_row_div,                 \
        int m_total, int x_src_rows, int n_experts) {                                                             \
        a7g11_moe<NT, RF, PD, NX>(expert_weight_ptrs, expert_tile_ids, expert_offsets, sorted_slot_index, Xq, \
                                      Y, M, K, x_row_div, m_total, x_src_rows, n_experts);                        \
    }

// (name, NT, RF, prefetch depth PD in K256 groups, NX direct weights)
A7G11_ENTRY(nt1r1, 1, 1, 2, false)
A7G11_ENTRY(nt2r1, 2, 1, 2, false)
A7G11_ENTRY(nt1r2, 1, 2, 2, false)
A7G11_ENTRY(nt2r2, 2, 2, 1, true)
