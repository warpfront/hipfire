// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>  // __ushort_as_half / __half2float for headers + LUT

// Grouped Lloyd-MoE GEMM over MQ4G256V2Lloyd (qt=52) routed experts, F32
// datapath, exact gfx1100.
//
// Transcribed from `gemm_mq4g256v2_moe_grouped_wmma_k2.hip` (qt44 uniform):
// same grid/ABI/output contract (grid (M/16, m_total/16), block 32, one CTA
// covers 16 weight rows x 16 same-expert slots, `Y_grouped [m_total, M]` F32
// in grouped order, the same gather mapping `x_row = flat / x_row_div`), the
// same per-CTA expert guard and the same out-of-range guards. The ONLY
// differences are the datapath and the decode:
//
// - X enters as F32 rows (no `convert_fp16_x` round trip): the producer rows
//   stay exactly what the scalar loop feeds the indexed Lloyd kernels, which
//   is what keeps the 1e-4 kernel-vs-scalar bar (an F16 input rounding alone
//   is ~5e-2 on a K=2304 dot).
// - Each nibble decodes through the per-tensor centered f16 codebook
//   (`w = sc*C[q] + zp'`, `C[q] = L[q]-7.5` staged in LDS from 8 LUT dwords)
//   instead of the uniform affine grid. Headers MUST be centered at upload
//   (`zp -> zp + 7.5*sc` per half, `apply_lloyd_centering`): an uncentered
//   tensor through this kernel mis-decodes every weight.
// - Accumulation is F32 SIMT over an LDS-staged weight tile (16 rows x 256
//   cols dequantized once per K-group, shared by the CTA's 16 slots) rather
//   than a matrix-core intrinsic: no int8/f16 tensor form can carry an
//   arbitrary per-tensor LUT exactly, so the quantized grouped cores stay
//   out of this lever. The weight tile is what restores the grouped weight
//   reuse the indexed launchers lack (each expert row read once per 16-slot
//   tile, not once per slot).
//
// Plain HIP only (no matrix-core intrinsics), so the source JITs anywhere; the
// launcher admits exact gfx1100 (the lever's card) and the inkling2 prefill
// admits the mq4l file on exact gfx1100 only.
//
// Shapes:
//   expert_weight_ptrs : [n_exp] device pointers to centered qt52 experts.
//   expert_tile_ids    : [m_total / 16] i32.
//   sorted_slot_index  : [m_total] i32, flat slot or -1 on pad rows.
//   X_src              : [x_src_rows x K] F32, flat-slot order.
//   Y_grouped          : [m_total x M] F32, grouped order.

__launch_bounds__(32, 2)
extern "C" __global__ void gemm_mq4g256v2l_moe_grouped_f32(
    const unsigned long long* __restrict__ expert_weight_ptrs, // [E]
    const int*                __restrict__ expert_tile_ids,    // [m_total / 16]
    const int*                __restrict__ sorted_slot_index,  // [m_total]
    const float*              __restrict__ X_src,              // [x_src_rows x K] F32
    float*                    __restrict__ Y_grouped,          // [m_total x M] F32
    int M, int K, int x_row_div, int m_total,
    int n_experts,
    const unsigned int LUT0, const unsigned int LUT1,
    const unsigned int LUT2, const unsigned int LUT3,
    const unsigned int LUT4, const unsigned int LUT5,
    const unsigned int LUT6, const unsigned int LUT7
) {
    const int tid = threadIdx.x;
    const int row_start = blockIdx.x * 16;
    const int tile_y = blockIdx.y;
    const int slot_start = tile_y * 16;

    if (row_start >= M || slot_start >= m_total) return;

    const int expert_id = expert_tile_ids[tile_y];
    if (expert_id < 0 || expert_id >= n_experts) return;

    const char* __restrict__ A =
        reinterpret_cast<const char*>(expert_weight_ptrs[expert_id]);

    const int lane = tid & 15;
    const int hi = tid >> 4;

    // Centered-codebook LUT: 16 f16 levels in 8 dwords (2 per dword, LE),
    // staged once to LDS; per-nibble decode reads LUT_SMEM[q].
    __shared__ unsigned short LUT_SMEM[16];
    {
        unsigned int d;
        if (tid == 0) d = LUT0; else if (tid == 1) d = LUT1;
        else if (tid == 2) d = LUT2; else if (tid == 3) d = LUT3;
        else if (tid == 4) d = LUT4; else if (tid == 5) d = LUT5;
        else if (tid == 6) d = LUT6; else d = LUT7;
        if (tid < 8) ((unsigned int*)LUT_SMEM)[tid] = d;
    }
    __syncthreads();
#define MQ4V2L_LUT(q) (__half2float(__ushort_as_half(LUT_SMEM[(q)])))

    // This CTA's 16 slots -> X rows (copied from the uniform kernel's gather
    // mapping; pad slots read X zeros). Redundant over the 32 lanes (16 ints).
    int x_row[16];
#pragma unroll
    for (int s = 0; s < 16; ++s) {
        int flat = -1;
        if (slot_start + s < m_total) flat = sorted_slot_index[slot_start + s];
        x_row[s] = (flat >= 0) ? ((x_row_div > 1) ? (flat / x_row_div) : flat) : -1;
    }

    // Weight tile (16 rows x 256 cols F32, dequantized once per K-group) and
    // the matching X tile (16 slots x 256 cols, k-major so the 32 lanes'
    // reads stay bank-parallel). 32 KiB of LDS total.
    __shared__ float Wt[16 * 256];
    __shared__ float Xt[256 * 16];
    // Per (row, half) headers of the current group, loaded cooperatively
    // (32 lanes = 16 rows x 2 halves).
    __shared__ float Hsc[16 * 2];
    __shared__ float Hzp[16 * 2];

    const int groups_per_row = K / 256;
    const size_t row_bytes = (size_t)groups_per_row * 136;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int g = 0; g < groups_per_row; g++) {
        // Headers of the 16 tile rows (clamped like the uniform kernel's
        // safe_row: rows past M reread the last valid row; their outputs are
        // guarded at the store).
        {
            const int r = tid >> 1, h = tid & 1;
            int grow = row_start + r;
            if (grow >= M) grow = M - 1;
            const char* gp = A + (long long)grow * row_bytes + g * 136;
            unsigned int hdr = *(const unsigned int*)(gp + h * 4);
            Hsc[r * 2 + h] = __half2float(__ushort_as_half((unsigned short)(hdr & 0xFFFFu)));
            Hzp[r * 2 + h] = __half2float(__ushort_as_half((unsigned short)(hdr >> 16)));
        }
        __syncthreads();
        // Dequantize the tile: 4096 values over 32 lanes (128 each).
#pragma unroll 1
        for (int i = 0; i < 128; ++i) {
            const int idx = tid * 128 + i;
            const int r = idx / 256, k = idx % 256, h = (k >= 128) ? 1 : 0;
            int grow = row_start + r;
            if (grow >= M) grow = M - 1;
            const char* gp = A + (long long)grow * row_bytes + g * 136;
            unsigned char nib = *(const unsigned char*)(gp + 8 + k / 2);
            unsigned int q = (k & 1) ? (nib >> 4) : (nib & 0xFu);
            Wt[idx] = Hsc[r * 2 + h] * MQ4V2L_LUT(q) + Hzp[r * 2 + h];
        }
        // Stage the X tile: element (s, k), zeros on pad slots (k-major).
#pragma unroll 1
        for (int i = 0; i < 128; ++i) {
            const int idx = tid * 128 + i;
            const int s = idx / 256, k = idx % 256;
            const int xr = x_row[s];
            Xt[k * 16 + s] = (xr >= 0) ? X_src[(long long)xr * K + g * 256 + k] : 0.0f;
        }
        __syncthreads();
        // Dots: lane L owns slot L, rows row_start + 2j + hi (8 outputs).
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int R = (2 * j + hi) * 256;
            float s = 0.0f;
#pragma unroll 1
            for (int k = 0; k < 256; ++k) s += Wt[R + k] * Xt[k * 16 + lane];
            acc[j] += s;
        }
        __syncthreads();
    }
#undef MQ4V2L_LUT

    // Store mapping copied from the uniform kernel (C element j of lane L is
    // Y[col = slot_start + L][row = row_start + 2j + hi]).
    const int out_col = slot_start + lane;
    if (out_col < m_total) {
#pragma unroll
        for (int j = 0; j < 8; j++) {
            int out_row = row_start + 2 * j + hi;
            if (out_row < M) {
                Y_grouped[(long long)out_col * M + out_row] = acc[j];
            }
        }
    }
}
