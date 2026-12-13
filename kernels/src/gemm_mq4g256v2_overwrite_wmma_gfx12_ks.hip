// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Signalistics
// hipfire — see LICENSE and NOTICE in the project root.

// K-split overwrite WMMA MQ4G256V2 kernels for small-batch (1..=16 rows) gfx1201 DFlash2 draft
// GEMMs (`gemm_mq4g256v2_overwrite_wmma_gfx12_ks4` and `_ks8`).
//
// Motivation: for DFlash2 draft shapes (`batch_size = 8`, `M = 256..6144`, `K = 2048..10240`),
// the 1-wave-per-16-rows kernel launches only 16..128 waves across 64 CUs (`0.25..2` waves/CU),
// leaving most of the GPU idle and stalling on GDDR6 latency. Splitting K across `S = 4` (128
// threads) or `S = 8` (256 threads) waves per 16-row tile raises CU occupancy 4x-8x, uses packed
// FP16 (`0x64006400` bias + `v_pk_fma_f16`) dequant, folds partials in 4-8 KB LDS, and writes
// coalesced 64-byte output rows (`sum + 0.0f`).
//
// Same ABI as gemm_mq4g256v2_overwrite_wmma_gfx12: (A, X_f16, Y, M, K, batch_size).
// Grid: [ceil(M/16), 1, 1]. Block: [32 * S, 1, 1].

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

typedef _Float16 __attribute__((ext_vector_type(2))) mq4ks_half2_t;
typedef _Float16 __attribute__((ext_vector_type(8))) mq4ks_half8_t;
typedef float    __attribute__((ext_vector_type(8))) mq4ks_float8_t;

__device__ __forceinline__ mq4ks_half8_t mq4ks_dq8(
    unsigned int pk, mq4ks_half2_t sc2, mq4ks_half2_t zp2, mq4ks_half2_t bias
) {
    const unsigned int u0 = (pk & 0x0000000Fu) | ((pk & 0x000000F0u) << 12) | 0x64006400u;
    const unsigned int u1 = ((pk >> 8) & 0x0000000Fu) | ((pk & 0x0000F000u) << 4) | 0x64006400u;
    const unsigned int u2 = ((pk >> 16) & 0x0000000Fu) | ((pk & 0x00F00000u) >> 4) | 0x64006400u;
    const unsigned int u3 = ((pk >> 24) & 0x0000000Fu) | ((pk & 0xF0000000u) >> 12) | 0x64006400u;
    const mq4ks_half2_t w0 = (__builtin_bit_cast(mq4ks_half2_t, u0) + bias) * sc2 + zp2;
    const mq4ks_half2_t w1 = (__builtin_bit_cast(mq4ks_half2_t, u1) + bias) * sc2 + zp2;
    const mq4ks_half2_t w2 = (__builtin_bit_cast(mq4ks_half2_t, u2) + bias) * sc2 + zp2;
    const mq4ks_half2_t w3 = (__builtin_bit_cast(mq4ks_half2_t, u3) + bias) * sc2 + zp2;
    mq4ks_half8_t out;
    out[0] = w0[0]; out[1] = w0[1];
    out[2] = w1[0]; out[3] = w1[1];
    out[4] = w2[0]; out[5] = w2[1];
    out[6] = w3[0]; out[7] = w3[1];
    return out;
}

template <int S>
__device__ __forceinline__ void mq4_overwrite_wmma_ks_body(
    const char* __restrict__ A,
    const _Float16* __restrict__ X,
    float* __restrict__ Y,
    int M, int K, int batch_size,
    float* red
) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int m_lane = lane & 15;
    const int k_grp = lane >> 4;
    const int row_start = blockIdx.x * 16;
    if (row_start >= M) return;

    const int safe_row = (row_start + m_lane < M) ? (row_start + m_lane) : (M - 1);
    const int safe_batch = (m_lane < batch_size) ? m_lane : 0;
    const int gpr = K >> 8;
    const char* row_base = A + (size_t)safe_row * (size_t)gpr * 136u;
    const _Float16* x_base = X + (size_t)safe_batch * (size_t)K;

    const mq4ks_half2_t bias = {(_Float16)(-1024.0f), (_Float16)(-1024.0f)};
    mq4ks_float8_t acc = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int g = wave; g < gpr; g += S) {
        const char* gp = row_base + (size_t)g * 136u;
        const uint2 hdr = *(const uint2*)gp;
        const _Float16 sc0 = __builtin_bit_cast(_Float16, (unsigned short)(hdr.x & 0xFFFFu));
        const _Float16 zp0 = __builtin_bit_cast(_Float16, (unsigned short)(hdr.x >> 16));
        const _Float16 sc1 = __builtin_bit_cast(_Float16, (unsigned short)(hdr.y & 0xFFFFu));
        const _Float16 zp1 = __builtin_bit_cast(_Float16, (unsigned short)(hdr.y >> 16));
        const mq4ks_half2_t sc0_2 = {sc0, sc0}, zp0_2 = {zp0, zp0};
        const mq4ks_half2_t sc1_2 = {sc1, sc1}, zp1_2 = {zp1, zp1};
        const _Float16* xg = x_base + g * 256;

        for (int kt = 0; kt < 16; kt += 4) {
            const mq4ks_half2_t sc2 = (kt < 8) ? sc0_2 : sc1_2;
            const mq4ks_half2_t zp2 = (kt < 8) ? zp0_2 : zp1_2;
            const unsigned int pka = *(const unsigned int*)(gp + 8 + (kt + 0) * 8 + k_grp * 4);
            const unsigned int pkb = *(const unsigned int*)(gp + 8 + (kt + 1) * 8 + k_grp * 4);
            const unsigned int pkc = *(const unsigned int*)(gp + 8 + (kt + 2) * 8 + k_grp * 4);
            const unsigned int pkd = *(const unsigned int*)(gp + 8 + (kt + 3) * 8 + k_grp * 4);

            const mq4ks_half8_t b_a = *(const mq4ks_half8_t*)(xg + (kt + 0) * 16 + k_grp * 8);
            const mq4ks_half8_t b_b = *(const mq4ks_half8_t*)(xg + (kt + 1) * 16 + k_grp * 8);
            const mq4ks_half8_t b_c = *(const mq4ks_half8_t*)(xg + (kt + 2) * 16 + k_grp * 8);
            const mq4ks_half8_t b_d = *(const mq4ks_half8_t*)(xg + (kt + 3) * 16 + k_grp * 8);

            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(mq4ks_dq8(pka, sc2, zp2, bias), b_a, acc);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(mq4ks_dq8(pkb, sc2, zp2, bias), b_b, acc);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(mq4ks_dq8(pkc, sc2, zp2, bias), b_c, acc);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(mq4ks_dq8(pkd, sc2, zp2, bias), b_d, acc);
        }
    }

    // Unconditional store so LLVM never sinks WMMA under a divergent m_lane < batch_size exec mask.
    float* dst = red + (wave * 16 + m_lane) * 16 + 8 * k_grp;
#pragma unroll
    for (int j = 0; j < 8; ++j) dst[j] = acc[j];
    __syncthreads();

    const int total = batch_size * 16;
    for (int i = tid; i < total; i += 32 * S) {
        const int r = i >> 4;
        const int m = i & 15;
        if (row_start + m < M) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < S; ++w) sum += red[(w * 16 + r) * 16 + m];
            Y[(size_t)r * M + row_start + m] = sum + 0.0f;
        }
    }
}

extern "C" __launch_bounds__(128, 2)
__global__ void gemm_mq4g256v2_overwrite_wmma_gfx12_ks4(
    const char* __restrict__ A,
    const _Float16* __restrict__ X,
    float* __restrict__ Y,
    int M, int K, int batch_size
) {
    __shared__ float red[4 * 16 * 16];
    mq4_overwrite_wmma_ks_body<4>(A, X, Y, M, K, batch_size, red);
}

extern "C" __launch_bounds__(256, 2)
__global__ void gemm_mq4g256v2_overwrite_wmma_gfx12_ks8(
    const char* __restrict__ A,
    const _Float16* __restrict__ X,
    float* __restrict__ Y,
    int M, int K, int batch_size
) {
    __shared__ float red[8 * 16 * 16];
    mq4_overwrite_wmma_ks_body<8>(A, X, Y, M, K, batch_size, red);
}
