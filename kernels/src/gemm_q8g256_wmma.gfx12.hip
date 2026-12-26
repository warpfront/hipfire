// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

// WMMA batched GEMM of a Q8G256 weight (no residual), gfx12 (RDNA4).
// Y[N, M] = X[N, K] @ W[M, K]^T, K % 256 == 0.
//
// The twin of `gemm_q8_0_wmma_gfx12` for the Q8G256 regroup of a Q8_0 weight
// (`repack_q8_0_q8g256`): a row is K / 256 records of 272 bytes, 256
// offset-binary codes (u = q + 128) then the eight f16 scales of the record's
// 32-element blocks. Block `bi` of a row is record `bi / 8`, codes at
// `32 * (bi % 8)`, scale at `256 + 2 * (bi % 8)`; `u ^ 0x80` is the int8 byte
// the Q8_0 block stores. Everything else — the tile and lane mapping, the F16
// dequant `scale * (f16)(float)q`, the X loads and the order of the WMMA
// accumulations — is the Q8_0 kernel's, so every output is bitwise
// `gemm_q8_0_wmma_gfx12` on the Q8_0 source. The record layout makes every
// 8-byte code load aligned (the 34-byte Q8_0 block does not), and a record's
// eight scales arrive in one 16-byte load. K % 256 == 0, so the block count is
// a multiple of eight and the Q8_0 kernel's odd-block tail never runs.
//
// Grid: [ceil(M/16), ceil(N/16), 1]. Block: [32, 1, 1]. LDS: 0.

typedef _Float16 __attribute__((ext_vector_type(8))) half8_t;
typedef float    __attribute__((ext_vector_type(8))) float8_t;

#define Q8G_WMMA_REC 272
#define Q8G_WMMA_SIGN 0x8080808080808080ull

// One record's four block pairs, unrolled (UNROLL_PAIRS = 4: every pair's loads issue together,
// 97 VGPRs, occupancy 12) or not (1: one pair's loads at a time, 81 VGPRs, occupancy 16). Which
// is faster depends on the shape (receipts/selectors/q8g_wmma_unroll.json); both give the same
// bits, the Q8_0 kernel's.
template <int UNROLL_PAIRS>
static __device__ __forceinline__ void gemm_q8g256_wmma_body(
    const unsigned char* __restrict__ W,
    const _Float16*      __restrict__ X,
    float*               __restrict__ Y,
    int M, int K, int N
) {
    const int row_start   = blockIdx.x * 16;
    const int batch_start = blockIdx.y * 16;
    const int tid         = threadIdx.x;

    if (row_start >= M)   return;
    if (batch_start >= N) return;

    const int m_lane = tid & 15;
    const int k_grp  = tid >> 4;

    const int my_row   = row_start + m_lane;
    const int safe_row = (my_row < M) ? my_row : (M - 1);

    const long long row_stride = (long long)(K / 256) * Q8G_WMMA_REC;
    const unsigned char* row_base = W + (long long)safe_row * row_stride;

    const int safe_batch = ((batch_start + m_lane) < N)
                           ? (batch_start + m_lane) : 0;

    float8_t acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    #define DQ8_Q(pk, sc) \
        a_reg[0] = (sc) * (_Float16)(float)(signed char)(((pk) >>  0) & 0xFFu); \
        a_reg[1] = (sc) * (_Float16)(float)(signed char)(((pk) >>  8) & 0xFFu); \
        a_reg[2] = (sc) * (_Float16)(float)(signed char)(((pk) >> 16) & 0xFFu); \
        a_reg[3] = (sc) * (_Float16)(float)(signed char)(((pk) >> 24) & 0xFFu); \
        a_reg[4] = (sc) * (_Float16)(float)(signed char)(((pk) >> 32) & 0xFFu); \
        a_reg[5] = (sc) * (_Float16)(float)(signed char)(((pk) >> 40) & 0xFFu); \
        a_reg[6] = (sc) * (_Float16)(float)(signed char)(((pk) >> 48) & 0xFFu); \
        a_reg[7] = (sc) * (_Float16)(float)(signed char)(((pk) >> 56) & 0xFFu)

    // One record (eight 32-element blocks) per outer step: its eight f16 scales come in with one
    // aligned 16-byte load (rows and records are 16-byte aligned), then the record's four block
    // pairs run exactly the Q8_0 kernel's pair body, in the Q8_0 kernel's block order. Loading
    // the scales per record instead of per block keeps each block pair's loads on the code lines
    // (the per-block 2-byte scale load touched the record's separate scale line every pair:
    // ~1.45x slower at N = 2048 on gfx1201).
    const int records = K / 256;
    for (int g = 0; g < records; ++g) {
        const unsigned char* rec = row_base + (long long)g * Q8G_WMMA_REC;
        const uint4 sv = *(const uint4*)(rec + 256);
        const _Float16* scales = (const _Float16*)&sv;
        #pragma unroll UNROLL_PAIRS
        for (int p = 0; p < 4; ++p) {
            const int bi = g * 8 + 2 * p;
            const unsigned char* cp_a = rec + (2 * p) * 32;
            const unsigned char* cp_b = rec + (2 * p + 1) * 32;
            const _Float16 sc_a = scales[2 * p];
            const _Float16 sc_b = scales[2 * p + 1];

            const _Float16* x_a = X + (long long)safe_batch * K + bi * 32;
            const _Float16* x_b = X + (long long)safe_batch * K + (bi + 1) * 32;

            const unsigned long long pk0a = *(const unsigned long long*)(cp_a +  0 + k_grp * 8) ^ Q8G_WMMA_SIGN;
            const unsigned long long pk1a = *(const unsigned long long*)(cp_a + 16 + k_grp * 8) ^ Q8G_WMMA_SIGN;
            const unsigned long long pk0b = *(const unsigned long long*)(cp_b +  0 + k_grp * 8) ^ Q8G_WMMA_SIGN;
            const unsigned long long pk1b = *(const unsigned long long*)(cp_b + 16 + k_grp * 8) ^ Q8G_WMMA_SIGN;

            half8_t b0a = *(const half8_t*)(x_a +  0 + k_grp * 8);
            half8_t b1a = *(const half8_t*)(x_a + 16 + k_grp * 8);
            half8_t b0b = *(const half8_t*)(x_b +  0 + k_grp * 8);
            half8_t b1b = *(const half8_t*)(x_b + 16 + k_grp * 8);

            half8_t a_reg;
            DQ8_Q(pk0a, sc_a);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_reg, b0a, acc);
            DQ8_Q(pk1a, sc_a);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_reg, b1a, acc);
            DQ8_Q(pk0b, sc_b);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_reg, b0b, acc);
            DQ8_Q(pk1b, sc_b);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_reg, b1b, acc);
        }
    }
    #undef DQ8_Q

    // gfx12 C-output mapping: acc[j] = C[8*(tid>>4) + j][tid & 15]
    const int out_col = batch_start + m_lane;
    if (out_col >= N) return;
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        const int out_row = row_start + 8 * k_grp + j;
        if (out_row < M) {
            Y[(long long)out_col * M + out_row] = acc[j];
        }
    }
}

// Grid: [ceil(M/16), ceil(N/16), 1]. Block: [32, 1, 1]. LDS: 0.
__launch_bounds__(32, 2)
extern "C" __global__ void gemm_q8g256_wmma_gfx12(
    const unsigned char* __restrict__ W, const _Float16* __restrict__ X, float* __restrict__ Y,
    int M, int K, int N) {
    gemm_q8g256_wmma_body<1>(W, X, Y, M, K, N);
}
__launch_bounds__(32, 2)
extern "C" __global__ void gemm_q8g256_wmma_u4_gfx12(
    const unsigned char* __restrict__ W, const _Float16* __restrict__ X, float* __restrict__ Y,
    int M, int K, int N) {
    gemm_q8g256_wmma_body<4>(W, X, Y, M, K, N);
}
