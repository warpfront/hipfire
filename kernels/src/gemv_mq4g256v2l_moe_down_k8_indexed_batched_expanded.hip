// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>  // __ushort_as_half / __half2float for the f16 header + LUT

// MQ4G256V2-Lloyd (qt=52) sister of
// `gemv_mq4g256v2_moe_down_k8_indexed_batched_expanded`.
//
// Transcribed from that kernel. Tiling (4 rows/workgroup, pairwise fold,
// wavefront reduction), x float4 hoisting, the K=512 fast path, the general
// K%256==0 group loop, gfx12 buffer-load lowering, the N-token batching
// (grid.z = N, K_TOP ABI) and the expanded [N × K_TOP × M] output contract
// are identical. The ONLY difference is the nibble decode: each nibble q
// looks up the per-tensor centered f16 codebook
// (d = fma(sc, C[q], zp'), C[q] = L[q]-7.5 staged in LDS from 8 LUT dwords)
// instead of decoding on the uniform affine grid.
//
// Wire layout is byte-identical to qt44 (136 B/group, dual-half f16
// scale/zero + 128 nibbles). Headers MUST be centered at upload
// (`zp -> zp + 7.5*sc` per half, `apply_lloyd_centering`).
//
// Atomic-free expanded variant (no LAST_COMBINE tail): each output address
// is written by exactly one workgroup. A separate `moe_down_combine_k8`
// kernel folds K_TOP rows with topk_weights — unchanged.
//
// Grid: (M, K_TOP, N) with the row0=row-block*4 contraction (m/4 tiles
// cover M; three quarters exit at the row0 guard unless the tight-grid
// launcher contracts). Block = 32 threads. Kernarg ABI is the V2 expanded
// ABI plus 8 LUT dwords (80 B total).
//
// Shapes:
//   expert_ptrs    : [n_exp]                — unchanged
//   topk_indices   : [N × K_TOP]            — unchanged
//   rot_batch      : [N × K_TOP × K]        — unchanged
//   expert_outputs : [N × K_TOP × M]        — unchanged

__launch_bounds__(32, 16)
extern "C" __global__ void gemv_mq4g256v2l_moe_down_k8_indexed_batched_expanded(
    const unsigned long long* __restrict__ expert_ptrs, // [n_exp]
    const int*   __restrict__ topk_indices,              // [N × K_TOP]
    const float* __restrict__ rot_batch,                 // [N × K_TOP × K]
    float*       __restrict__ expert_outputs,            // [N × K_TOP × M]
    int M, int K, int K_TOP, int n_experts,
    const unsigned int LUT0, const unsigned int LUT1,
    const unsigned int LUT2, const unsigned int LUT3,
    const unsigned int LUT4, const unsigned int LUT5,
    const unsigned int LUT6, const unsigned int LUT7
) {
    const int row0 = blockIdx.x * 4;
    if (row0 >= M) return;
    const int row1 = row0 + 1;
    const int row2 = row0 + 2;
    const int row3 = row0 + 3;
    const bool have_row1 = row1 < M;
    const bool have_row2 = row2 < M;
    const bool have_row3 = row3 < M;
    const int krank = blockIdx.y;
    const int bid = blockIdx.z;
    const int tid = threadIdx.x;

    // Centered-codebook LUT: 16 f16 levels in 8 dwords (2 per dword, LE).
    // Staged once to 32 B of LDS before any early exit so every lane in
    // the wave reaches the barrier.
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
#define MQ4V2_LUT(q) (__half2float(__ushort_as_half(LUT_SMEM[(q)])))

    const int routing_base = bid * K_TOP;
    const int expert_id = topk_indices[routing_base + krank];
    const bool expert_valid = (unsigned)expert_id < (unsigned)n_experts;
    if (!expert_valid) {
        if (tid == 0) {
            const long long out_inv = ((long long)bid * K_TOP + krank) * (long long)M;
            expert_outputs[out_inv + row0] = 0.0f;
            if (have_row1) expert_outputs[out_inv + row1] = 0.0f;
            if (have_row2) expert_outputs[out_inv + row2] = 0.0f;
            if (have_row3) expert_outputs[out_inv + row3] = 0.0f;
        }
    } else {
    const char* __restrict__ A =
        reinterpret_cast<const char*>(expert_ptrs[expert_id]);
    const float* __restrict__ x =
        rot_batch + ((long long)bid * K_TOP + krank) * K;
    // Arbitrary K%256==0: groups_per_row = K/256 (K=512 → 2). Row stride is groups*136.
    const int groups_per_row = K / 256;
    const long long row_stride = (long long)groups_per_row * 136;
    const char* row_ptr0 = A + (long long)row0 * row_stride;
    const char* row_ptr1 = A + (long long)(have_row1 ? row1 : row0) * row_stride;
    const char* row_ptr2 = A + (long long)(have_row2 ? row2 : row0) * row_stride;
    const char* row_ptr3 = A + (long long)(have_row3 ? row3 : row0) * row_stride;
    const int boff = tid * 4;
    // Lane-constant affine-grid header offset: tid 0..15 -> weights 0..127
    // (grid 0, header at gp+0); tid 16..31 -> weights 128..255 (grid 1, gp+4).
    const int hoff = (tid < 16) ? 0 : 4;
#if HIPFIRE_GFX12_WEIGHT_BUFFER_LOADS
    const auto row_rsrc0 = HIPFIRE_WEIGHT_RSRC(row_ptr0);
    const auto row_rsrc1 = HIPFIRE_WEIGHT_RSRC(row_ptr1);
    const auto row_rsrc2 = HIPFIRE_WEIGHT_RSRC(row_ptr2);
    const auto row_rsrc3 = HIPFIRE_WEIGHT_RSRC(row_ptr3);
#endif

    // gfx12: initiate the four first-demand group-0 cacheline fetches while
    // the existing x float4 hoist provides independent VMEM work.  Group 1
    // is adjacent and already covered by the group-0 compute window.
#if defined(__gfx1200__) || defined(__gfx1201__)
    __builtin_amdgcn_s_prefetch_data((const void*)row_ptr0, 0);
    __builtin_amdgcn_s_prefetch_data((const void*)row_ptr1, 0);
    __builtin_amdgcn_s_prefetch_data((const void*)row_ptr2, 0);
    __builtin_amdgcn_s_prefetch_data((const void*)row_ptr3, 0);
#endif

    // Accumulators — general K%256==0, K=512 fast path identical.
    float acc = 0.0f, bcc = 0.0f, ccc = 0.0f, dcc = 0.0f;

    #if HIPFIRE_GFX1151_MOE_DOWN_HYBRID_BUFFER
    // gfx1151 hybrid cache lowering: scale/zero-point are wave-uniform, so
    // preserve their scalar/global path. Only the lane-divergent packed nibbles
    // use temporal buffer VMEM.
    #define HIPFIRE_MOE_DOWN_LOAD_HDR(rsrc, gp, weight_offset) (*(const unsigned int*)((gp) + hoff))
    #else
    #define HIPFIRE_MOE_DOWN_LOAD_HDR(rsrc, gp, weight_offset) \
        HIPFIRE_WEIGHT_LOAD_PTR_U32(rsrc, (gp) + hoff, (weight_offset) + hoff)
    #endif

    #define DOG_X8_LUT(gp, rsrc, weight_offset, a, x0, x1, x2, x3, x4, x5, x6, x7) do { \
        unsigned int h = HIPFIRE_MOE_DOWN_LOAD_HDR(rsrc, gp, weight_offset); \
        float sc = __half2float(__ushort_as_half((unsigned short)(h & 0xFFFFu))); \
        float zp = __half2float(__ushort_as_half((unsigned short)(h >> 16))); \
        unsigned int pk = HIPFIRE_WEIGHT_LOAD_PTR_U32(rsrc, (gp) + 8 + boff, (weight_offset) + 8 + boff); \
        /* Pinned contraction orientation (must match shipped fused D4 */ \
        /* ninepath: round d1*x1 first, then FMA(d0,x0,that), then d2..d7), */ \
        /* NOT the compiler's default of rounding d0*x0 then FMA(d1,x1,..). */ \
        /* Dequant d_i = fma(sc,C[q_i],zp) is fused in both. Group sum is formed */ \
        /* separately and added to the accumulator (a) += sum, never seeded. */ \
        const float d0 = __fmaf_rn(sc, MQ4V2_LUT((pk) & 0xFu), zp); \
        const float d1 = __fmaf_rn(sc, MQ4V2_LUT(((pk) >> 4) & 0xFu), zp); \
        const float d2 = __fmaf_rn(sc, MQ4V2_LUT(((pk) >> 8) & 0xFu), zp); \
        const float d3 = __fmaf_rn(sc, MQ4V2_LUT(((pk) >> 12) & 0xFu), zp); \
        const float d4 = __fmaf_rn(sc, MQ4V2_LUT(((pk) >> 16) & 0xFu), zp); \
        const float d5 = __fmaf_rn(sc, MQ4V2_LUT(((pk) >> 20) & 0xFu), zp); \
        const float d6 = __fmaf_rn(sc, MQ4V2_LUT(((pk) >> 24) & 0xFu), zp); \
        const float d7 = __fmaf_rn(sc, MQ4V2_LUT(((pk) >> 28) & 0xFu), zp); \
        float sum = __fmul_rn(d1, (x1)); \
        sum = __fmaf_rn(d0, (x0), sum); \
        sum = __fmaf_rn(d2, (x2), sum); \
        sum = __fmaf_rn(d3, (x3), sum); \
        sum = __fmaf_rn(d4, (x4), sum); \
        sum = __fmaf_rn(d5, (x5), sum); \
        sum = __fmaf_rn(d6, (x6), sum); \
        sum = __fmaf_rn(d7, (x7), sum); \
        (a) += sum; \
    } while (0)

    if (groups_per_row == 2) {
        // K=512 fast/unrolled — same fold as the V2 twin, LUT decode only.
        float acc0 = 0.0f, acc1 = 0.0f;
        float bcc0 = 0.0f, bcc1 = 0.0f;
        float ccc0 = 0.0f, ccc1 = 0.0f;
        float dcc0 = 0.0f, dcc1 = 0.0f;
        const int base0 = tid * 8;
        const float4 xv0a = *reinterpret_cast<const float4*>(x + base0);
        const float4 xv0b = *reinterpret_cast<const float4*>(x + base0 + 4);
        const float4 xv1a = *reinterpret_cast<const float4*>(x + base0 + 256);
        const float4 xv1b = *reinterpret_cast<const float4*>(x + base0 + 260);
        DOG_X8_LUT(row_ptr0 + 0 * 136, row_rsrc0, 0 * 136, acc0,
               xv0a.x, xv0a.y, xv0a.z, xv0a.w, xv0b.x, xv0b.y, xv0b.z, xv0b.w);
        DOG_X8_LUT(row_ptr1 + 0 * 136, row_rsrc1, 0 * 136, bcc0,
               xv0a.x, xv0a.y, xv0a.z, xv0a.w, xv0b.x, xv0b.y, xv0b.z, xv0b.w);
        DOG_X8_LUT(row_ptr2 + 0 * 136, row_rsrc2, 0 * 136, ccc0,
               xv0a.x, xv0a.y, xv0a.z, xv0a.w, xv0b.x, xv0b.y, xv0b.z, xv0b.w);
        DOG_X8_LUT(row_ptr3 + 0 * 136, row_rsrc3, 0 * 136, dcc0,
               xv0a.x, xv0a.y, xv0a.z, xv0a.w, xv0b.x, xv0b.y, xv0b.z, xv0b.w);
        DOG_X8_LUT(row_ptr0 + 1 * 136, row_rsrc0, 1 * 136, acc1,
               xv1a.x, xv1a.y, xv1a.z, xv1a.w, xv1b.x, xv1b.y, xv1b.z, xv1b.w);
        DOG_X8_LUT(row_ptr1 + 1 * 136, row_rsrc1, 1 * 136, bcc1,
               xv1a.x, xv1a.y, xv1a.z, xv1a.w, xv1b.x, xv1b.y, xv1b.z, xv1b.w);
        DOG_X8_LUT(row_ptr2 + 1 * 136, row_rsrc2, 1 * 136, ccc1,
               xv1a.x, xv1a.y, xv1a.z, xv1a.w, xv1b.x, xv1b.y, xv1b.z, xv1b.w);
        DOG_X8_LUT(row_ptr3 + 1 * 136, row_rsrc3, 1 * 136, dcc1,
               xv1a.x, xv1a.y, xv1a.z, xv1a.w, xv1b.x, xv1b.y, xv1b.z, xv1b.w);
        acc = acc0 + acc1;
        bcc = bcc0 + bcc1;
        ccc = ccc0 + ccc1;
        dcc = dcc0 + dcc1;
    } else {
        // General K%256==0: sequential group loop, one accumulator per row.
        for (int g = 0; g < groups_per_row; ++g) {
            const char* gp0 = row_ptr0 + (long long)g * 136;
            const char* gp1 = row_ptr1 + (long long)g * 136;
            const char* gp2 = row_ptr2 + (long long)g * 136;
            const char* gp3 = row_ptr3 + (long long)g * 136;
            const long long w_off = (long long)g * 136;
            const int x_off = g * 256 + tid * 8;
            const float4 xv_a = *reinterpret_cast<const float4*>(x + x_off);
            const float4 xv_b = *reinterpret_cast<const float4*>(x + x_off + 4);
            DOG_X8_LUT(gp0, row_rsrc0, w_off, acc,
                   xv_a.x, xv_a.y, xv_a.z, xv_a.w, xv_b.x, xv_b.y, xv_b.z, xv_b.w);
            DOG_X8_LUT(gp1, row_rsrc1, w_off, bcc,
                   xv_a.x, xv_a.y, xv_a.z, xv_a.w, xv_b.x, xv_b.y, xv_b.z, xv_b.w);
            DOG_X8_LUT(gp2, row_rsrc2, w_off, ccc,
                   xv_a.x, xv_a.y, xv_a.z, xv_a.w, xv_b.x, xv_b.y, xv_b.z, xv_b.w);
            DOG_X8_LUT(gp3, row_rsrc3, w_off, dcc,
                   xv_a.x, xv_a.y, xv_a.z, xv_a.w, xv_b.x, xv_b.y, xv_b.z, xv_b.w);
        }
    }
    #undef DOG_X8_LUT
    #undef HIPFIRE_MOE_DOWN_LOAD_HDR
#undef MQ4V2_LUT
    for (int offset = 16; offset > 0; offset >>= 1)
        acc += __shfl_down(acc, offset);
    for (int offset = 16; offset > 0; offset >>= 1)
        bcc += __shfl_down(bcc, offset);
    for (int offset = 16; offset > 0; offset >>= 1)
        ccc += __shfl_down(ccc, offset);
    for (int offset = 16; offset > 0; offset >>= 1)
        dcc += __shfl_down(dcc, offset);

    if (tid == 0) {
        // Direct store to per-(token, krank) row — no atomic contention.
        // Layout: expert_outputs[bid][krank][row].
        const long long out_base =
            ((long long)bid * K_TOP + krank) * (long long)M;
        expert_outputs[out_base + row0] = acc;
        if (have_row1) expert_outputs[out_base + row1] = bcc;
        if (have_row2) expert_outputs[out_base + row2] = ccc;
        if (have_row3) expert_outputs[out_base + row3] = dcc;
    }

    }  // expert_valid
}
