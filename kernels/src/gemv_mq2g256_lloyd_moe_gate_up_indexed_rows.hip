// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nick Woolmer
// hipfire — see LICENSE and NOTICE in the project root.

// Batched-rows twin of `gemv_mq2g256_lloyd_moe_gate_up_k8_indexed`
// (gemv_mq2g256_lloyd_moe_gate_up_indexed.hip): the same indexed MoE gate/up
// GEMV over N activation rows in ONE launch, grid (M, K_TOP, N).
//
// Every (row, krank, bid) workgroup runs the singleton kernel's body VERBATIM
// — the K4 main loop with the cooperative 16-slot LDS codebook, the tail
// groups' accumulator distribution (tail>=1 -> acc0, >=2 -> acc1, >=3 -> acc2),
// the final (acc0+acc1)+(acc2+acc3) pairing and the __shfl_down tree — so each
// output word is bitwise the singleton launch's for the same (row, expert).
// The only differences from the singleton are the blockIdx.z row select and
// the [N × K_TOP]-strided topk_indices / x / y_gate / y_up addressing.
//
// X is the NATURAL-basis activation for MQ2G256LloydU experts (Maple): the
// kernel only dots weight rows with x rows; any rotation is the caller's
// separate launch, exactly as in the singleton.
//
// Shapes:
//   expert_ptrs : [n_exp]   u64 device-pointer table
//   topk_indices: [N × K_TOP] i32
//   x           : [N × K] f32
//   y_gate      : [N × K_TOP × MI] f32   (MI = M/2)
//   y_up        : [N × K_TOP × MI] f32
//
// Grid: (M, K_TOP, N). Block: (32, 1, 1).

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

__launch_bounds__(32, 20)
extern "C" __global__ void gemv_mq2g256_lloyd_moe_gate_up_indexed_rows(
    const unsigned long long* __restrict__ expert_ptrs, // [n_exp] device pointers
    const int* __restrict__ topk_indices,                // [N × K_TOP]
    const float* __restrict__ x,                         // [N × K]
    float* __restrict__ y_gate,                          // [N × K_TOP × MI]
    float* __restrict__ y_up,                            // [N × K_TOP × MI]
    int M, int K, int K_TOP, int n_experts
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int krank = blockIdx.y;
    const int bid = blockIdx.z;
    const int tid = threadIdx.x;

    const int expert_id = topk_indices[bid * K_TOP + krank];
    if ((unsigned)expert_id >= (unsigned)n_experts) {
        if (tid == 0) {
            const int mi_inv = M >> 1;
            const long long base_inv =
                ((long long)bid * K_TOP + krank) * mi_inv;
            if (row < mi_inv) y_gate[base_inv + row] = 0.0f;
            else              y_up[base_inv + (row - mi_inv)] = 0.0f;
        }
        return;
    }
    const char* __restrict__ A =
        reinterpret_cast<const char*>(expert_ptrs[expert_id]);
    const float* __restrict__ x_row = x + (long long)bid * K;

    const int groups_per_row = K / 256;
    const int row_bytes = groups_per_row * 72;
    const char* row_ptr = A + (long long)row * row_bytes;
    const int boff = tid * 2;  // 2 bytes of indices per group per thread

    // 16-slot LDS codebook: 4 groups × 4 entries. Group g's codebook
    // occupies cb_lds[g*4 .. g*4+4]. (Verbatim the singleton's.)
    __shared__ float cb_lds[16];

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const int quads = groups_per_row >> 2;
    const int tail = groups_per_row & 3;

    // ----- main K4 loop (verbatim the singleton's) -----
    for (int q = 0; q < quads; q++) {
        const int g = q << 2;
        const char* gp0 = row_ptr + g * 72;
        const char* gp1 = gp0 + 72;
        const char* gp2 = gp1 + 72;
        const char* gp3 = gp2 + 72;

        // Cooperative load: 16 threads × 1 fp16 → 16 fp32 entries in LDS.
        // thread tid<16 → group (tid >> 2), entry (tid & 3).
        if (tid < 16) {
            const __half* cb_h =
                (const __half*)(gp0 + (long long)(tid >> 2) * 72);
            cb_lds[tid] = __half2float(cb_h[tid & 3]);
        }
        __syncthreads();

        // Load 2 packed-uint16 indices (one per group, this thread's 2 bytes).
        const unsigned char* d0 = (const unsigned char*)(gp0 + 8) + boff;
        const unsigned char* d1 = (const unsigned char*)(gp1 + 8) + boff;
        const unsigned char* d2 = (const unsigned char*)(gp2 + 8) + boff;
        const unsigned char* d3 = (const unsigned char*)(gp3 + 8) + boff;

        unsigned int pk0 = (unsigned int)d0[0] | ((unsigned int)d0[1] << 8);
        unsigned int pk1 = (unsigned int)d1[0] | ((unsigned int)d1[1] << 8);
        unsigned int pk2 = (unsigned int)d2[0] | ((unsigned int)d2[1] << 8);
        unsigned int pk3 = (unsigned int)d3[0] | ((unsigned int)d3[1] << 8);

        int base = g * 256 + tid * 8;

        #define DOG2_LDS(pk, lds, b, a)                                  \
            (a) += cb_lds[(lds) + ( (pk)        & 3u)] * x_row[(b)]      \
                 + cb_lds[(lds) + (((pk) >>  2) & 3u)] * x_row[(b) + 1]  \
                 + cb_lds[(lds) + (((pk) >>  4) & 3u)] * x_row[(b) + 2]  \
                 + cb_lds[(lds) + (((pk) >>  6) & 3u)] * x_row[(b) + 3]  \
                 + cb_lds[(lds) + (((pk) >>  8) & 3u)] * x_row[(b) + 4]  \
                 + cb_lds[(lds) + (((pk) >> 10) & 3u)] * x_row[(b) + 5]  \
                 + cb_lds[(lds) + (((pk) >> 12) & 3u)] * x_row[(b) + 6]  \
                 + cb_lds[(lds) + (((pk) >> 14) & 3u)] * x_row[(b) + 7]

        DOG2_LDS(pk0,  0, base,        acc0);
        DOG2_LDS(pk1,  4, base + 256,  acc1);
        DOG2_LDS(pk2,  8, base + 512,  acc2);
        DOG2_LDS(pk3, 12, base + 768,  acc3);
        #undef DOG2_LDS
    }

    // ----- tail loop (1, 2, or 3 leftover groups; verbatim the singleton's) -----
    #define TAIL_LOAD_AND_DOT(g_expr, acc) do {                                 \
        const int g = (g_expr);                                                  \
        const char* gp = row_ptr + g * 72;                                       \
        if (tid < 4) {                                                           \
            cb_lds[tid] = __half2float(((const __half*)gp)[tid]);                \
        }                                                                        \
        __syncthreads();                                                         \
        const unsigned char* d = (const unsigned char*)(gp + 8) + boff;          \
        unsigned int pk = (unsigned int)d[0] | ((unsigned int)d[1] << 8);        \
        int base = g * 256 + tid * 8;                                            \
        (acc) += cb_lds[ (pk)        & 3u] * x_row[base]                         \
               + cb_lds[((pk) >>  2) & 3u] * x_row[base + 1]                     \
               + cb_lds[((pk) >>  4) & 3u] * x_row[base + 2]                     \
               + cb_lds[((pk) >>  6) & 3u] * x_row[base + 3]                     \
               + cb_lds[((pk) >>  8) & 3u] * x_row[base + 4]                     \
               + cb_lds[((pk) >> 10) & 3u] * x_row[base + 5]                     \
               + cb_lds[((pk) >> 12) & 3u] * x_row[base + 6]                     \
               + cb_lds[((pk) >> 14) & 3u] * x_row[base + 7];                    \
    } while (0)

    if (tail >= 1) TAIL_LOAD_AND_DOT( quads << 2,       acc0);
    if (tail >= 2) TAIL_LOAD_AND_DOT((quads << 2) + 1,  acc1);
    if (tail >= 3) TAIL_LOAD_AND_DOT((quads << 2) + 2,  acc2);
    #undef TAIL_LOAD_AND_DOT

    float acc = (acc0 + acc1) + (acc2 + acc3);
    for (int offset = 16; offset > 0; offset >>= 1)
        acc += __shfl_down(acc, offset);

    if (tid == 0) {
        const int mi = M >> 1;
        const long long stride = (long long)K_TOP * mi;
        if (row < mi) {
            y_gate[(long long)bid * stride + krank * mi + row] = acc;
        } else {
            y_up[(long long)bid * stride + krank * mi + (row - mi)] = acc;
        }
    }
}
