// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>  // __ushort_as_half / __half2float for the f16 header + LUT

// MQ4G256V2-Lloyd (qt=52) sister of
// `gemv_mq4g256v2_moe_gate_up_k8_indexed_batched`
// (kernels/src/gemv_mq4g256v2_moe_gate_up_k8_indexed_batched.hip).
//
// Transcribed from that kernel. Tiling, single-row-per-block gate/up split,
// wavefront reduction, N-token batching (grid.z = N, K_TOP ABI) and output
// layout are identical line for line. The ONLY difference is the nibble
// decode: each nibble q looks up the per-tensor centered f16 codebook
// (w = sc*C[q] + zp', C[q] = L[q]-7.5 staged in LDS from 8 LUT dwords)
// instead of decoding on the uniform affine grid.
//
// Wire layout is byte-identical to qt44 (136 B/group, dual-half f16
// scale/zero + 128 nibbles), so the header read, group stride, quad+tail
// walk and lane-constant `hoff` are unchanged. Headers MUST be centered at
// upload (`zp -> zp + 7.5*sc` per half, `apply_lloyd_centering`): an
// uncentered tensor through this kernel mis-decodes every weight.
//
// Grid: (M, K_TOP, N). Each block reduces one output row for one expert
// for one token. Block = 32 threads. Kernarg ABI is the V2 batched ABI
// plus 8 LUT dwords (88 B total).
//
// Shapes:
//   expert_ptrs : [n_exp] device pointer table, shared across tokens.
//   topk_indices: [N × K_TOP]
//   x           : [N × K]                           (FWHT-rotated post-RMSNorm)
//   y_gate      : [N × K_TOP × MI]                  (MI = M / 2)
//   y_up        : [N × K_TOP × MI]

__launch_bounds__(32, 16)
extern "C" __global__ void gemv_mq4g256v2l_moe_gate_up_k8_indexed_batched(
    const unsigned long long* __restrict__ expert_ptrs, // [n_exp]
    const int* __restrict__ topk_indices,                // [N × K_TOP]
    const float* __restrict__ x,                         // [N × K]
    float* __restrict__ y_gate,                          // [N × K_TOP × MI]
    float* __restrict__ y_up,                            // [N × K_TOP × MI]
    int M, int K, int K_TOP, int n_experts,
    const unsigned int LUT0, const unsigned int LUT1,
    const unsigned int LUT2, const unsigned int LUT3,
    const unsigned int LUT4, const unsigned int LUT5,
    const unsigned int LUT6, const unsigned int LUT7
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int krank = blockIdx.y;
    const int bid = blockIdx.z;
    const int tid = threadIdx.x;

    // Centered-codebook LUT: 16 f16 levels in 8 dwords (2 per dword, LE).
    // Staged once to 32 B of LDS (lanes 0..7 write one dword each to
    // disjoint slots, then barrier); per-nibble decode reads LUT_SMEM[q].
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

    // Per-token slices into routing + input.
    const int expert_id = topk_indices[bid * K_TOP + krank];
    if ((unsigned)expert_id >= (unsigned)n_experts) {
        if (tid == 0) {
            const int mi_inv = M >> 1;
            const long long base_inv = (long long)bid * K_TOP * mi_inv + (long long)krank * mi_inv;
            if (row < mi_inv) y_gate[base_inv + row] = 0.0f;
            else              y_up[base_inv + (row - mi_inv)] = 0.0f;
        }
        return;
    }
    const char* __restrict__ A =
        reinterpret_cast<const char*>(expert_ptrs[expert_id]);
    const float* __restrict__ x_row = x + (long long)bid * K;

    const int groups_per_row = K / 256;
    const char* row_ptr = A + (long long)row * groups_per_row * 136;
    const int boff = tid * 4;
    // Lane-constant affine-grid header offset — same note as the V2 twin:
    //   tid  0..15 → weights   0..127 → grid 0 → header at gp+0
    //   tid 16..31 → weights 128..255 → grid 1 → header at gp+4
    const int hoff = (tid < 16) ? 0 : 4;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const int quads = groups_per_row >> 2;
    const int tail = groups_per_row & 3;

    for (int q = 0; q < quads; q++) {
        const int g = q << 2;
        const char* gp0 = row_ptr + g * 136;
        const char* gp1 = gp0 + 136;
        const char* gp2 = gp1 + 136;
        const char* gp3 = gp2 + 136;

        unsigned int h0 = *(const unsigned int*)(gp0 + hoff);
        float sc0 = __half2float(__ushort_as_half((unsigned short)(h0 & 0xFFFFu)));
        float zp0 = __half2float(__ushort_as_half((unsigned short)(h0 >> 16)));
        unsigned int h1 = *(const unsigned int*)(gp1 + hoff);
        float sc1 = __half2float(__ushort_as_half((unsigned short)(h1 & 0xFFFFu)));
        float zp1 = __half2float(__ushort_as_half((unsigned short)(h1 >> 16)));
        unsigned int h2 = *(const unsigned int*)(gp2 + hoff);
        float sc2 = __half2float(__ushort_as_half((unsigned short)(h2 & 0xFFFFu)));
        float zp2 = __half2float(__ushort_as_half((unsigned short)(h2 >> 16)));
        unsigned int h3 = *(const unsigned int*)(gp3 + hoff);
        float sc3 = __half2float(__ushort_as_half((unsigned short)(h3 & 0xFFFFu)));
        float zp3 = __half2float(__ushort_as_half((unsigned short)(h3 >> 16)));

        unsigned int pk0 = *(const unsigned int*)(gp0 + 8 + boff);
        unsigned int pk1 = *(const unsigned int*)(gp1 + 8 + boff);
        unsigned int pk2 = *(const unsigned int*)(gp2 + 8 + boff);
        unsigned int pk3 = *(const unsigned int*)(gp3 + 8 + boff);

        int base = g * 256 + tid * 8;

        #define DOG_LUT(pk, sc, zp, b, a) \
            (a) += (sc * MQ4V2_LUT((pk) & 0xFu)       + zp) * x_row[(b)]     \
                 + (sc * MQ4V2_LUT(((pk) >> 4) & 0xFu)  + zp) * x_row[(b) + 1] \
                 + (sc * MQ4V2_LUT(((pk) >> 8) & 0xFu)  + zp) * x_row[(b) + 2] \
                 + (sc * MQ4V2_LUT(((pk) >> 12) & 0xFu) + zp) * x_row[(b) + 3] \
                 + (sc * MQ4V2_LUT(((pk) >> 16) & 0xFu) + zp) * x_row[(b) + 4] \
                 + (sc * MQ4V2_LUT(((pk) >> 20) & 0xFu) + zp) * x_row[(b) + 5] \
                 + (sc * MQ4V2_LUT(((pk) >> 24) & 0xFu) + zp) * x_row[(b) + 6] \
                 + (sc * MQ4V2_LUT(((pk) >> 28) & 0xFu) + zp) * x_row[(b) + 7]

        DOG_LUT(pk0, sc0, zp0, base, acc0);
        DOG_LUT(pk1, sc1, zp1, base + 256, acc1);
        DOG_LUT(pk2, sc2, zp2, base + 512, acc2);
        DOG_LUT(pk3, sc3, zp3, base + 768, acc3);
        #undef DOG_LUT
    }

    #define TAIL_DOG_LUT(pk, sc, zp, b, a) \
        (a) += (sc * MQ4V2_LUT((pk) & 0xFu)       + zp) * x_row[(b)]     \
             + (sc * MQ4V2_LUT(((pk) >> 4) & 0xFu)  + zp) * x_row[(b) + 1] \
             + (sc * MQ4V2_LUT(((pk) >> 8) & 0xFu)  + zp) * x_row[(b) + 2] \
             + (sc * MQ4V2_LUT(((pk) >> 12) & 0xFu) + zp) * x_row[(b) + 3] \
             + (sc * MQ4V2_LUT(((pk) >> 16) & 0xFu) + zp) * x_row[(b) + 4] \
             + (sc * MQ4V2_LUT(((pk) >> 20) & 0xFu) + zp) * x_row[(b) + 5] \
             + (sc * MQ4V2_LUT(((pk) >> 24) & 0xFu) + zp) * x_row[(b) + 6] \
             + (sc * MQ4V2_LUT(((pk) >> 28) & 0xFu) + zp) * x_row[(b) + 7]

    if (tail >= 1) {
        const int g = quads << 2;
        const char* gp = row_ptr + g * 136;
        unsigned int h = *(const unsigned int*)(gp + hoff);
        float sc = __half2float(__ushort_as_half((unsigned short)(h & 0xFFFFu)));
        float zp = __half2float(__ushort_as_half((unsigned short)(h >> 16)));
        unsigned int pk = *(const unsigned int*)(gp + 8 + boff);
        int base = g * 256 + tid * 8;
        TAIL_DOG_LUT(pk, sc, zp, base, acc0);
    }
    if (tail >= 2) {
        const int g = (quads << 2) + 1;
        const char* gp = row_ptr + g * 136;
        unsigned int h = *(const unsigned int*)(gp + hoff);
        float sc = __half2float(__ushort_as_half((unsigned short)(h & 0xFFFFu)));
        float zp = __half2float(__ushort_as_half((unsigned short)(h >> 16)));
        unsigned int pk = *(const unsigned int*)(gp + 8 + boff);
        int base = g * 256 + tid * 8;
        TAIL_DOG_LUT(pk, sc, zp, base, acc1);
    }
    if (tail >= 3) {
        const int g = (quads << 2) + 2;
        const char* gp = row_ptr + g * 136;
        unsigned int h = *(const unsigned int*)(gp + hoff);
        float sc = __half2float(__ushort_as_half((unsigned short)(h & 0xFFFFu)));
        float zp = __half2float(__ushort_as_half((unsigned short)(h >> 16)));
        unsigned int pk = *(const unsigned int*)(gp + 8 + boff);
        int base = g * 256 + tid * 8;
        TAIL_DOG_LUT(pk, sc, zp, base, acc2);
    }
    #undef TAIL_DOG_LUT
#undef MQ4V2_LUT

    float acc = (acc0 + acc1) + (acc2 + acc3);
    for (int offset = 16; offset > 0; offset >>= 1)
        acc += __shfl_down(acc, offset);

    if (tid == 0) {
        const int mi = M >> 1;
        const long long base_out = (long long)bid * K_TOP * mi + (long long)krank * mi;
        if (row < mi) {
            y_gate[base_out + row] = acc;
        } else {
            y_up[base_out + (row - mi)] = acc;
        }
    }
}
