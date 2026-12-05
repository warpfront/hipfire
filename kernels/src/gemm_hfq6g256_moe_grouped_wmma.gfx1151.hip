// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire -- see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

// gfx1151 (RDNA3.5) HFQ6/MQ6 sister of
// `gemm_hfq4g256_moe_grouped_wmma_k2`.
//
// This keeps the gfx11/gfx1151 WMMA lane layout from the HFQ4 grouped
// kernel and swaps only the HFQ6-G256 dequant:
//   group stride: 200 B = 4 B scale + 4 B zero + 192 B packed 6-bit
//   K tile:       12 B  = 16 values * 6 bits
//
// MQ6G256 uses the same on-disk layout as HFQ6G256; callers rotate X
// before dispatch, following the MQ4/HFQ4 convention.

#if defined(__gfx1151__)

typedef _Float16 __attribute__((ext_vector_type(16))) half16_t;
typedef float    __attribute__((ext_vector_type(8)))  float8_t;
typedef _Float16 __attribute__((ext_vector_type(2))) hfq6_half2_t;
typedef unsigned int __attribute__((ext_vector_type(8))) hfq6_uint8_t;

__device__ __forceinline__ hfq6_half2_t dequant_pair(unsigned int mantissas, hfq6_half2_t sc,
                                                    hfq6_half2_t zp) {
    // At 1024, each FP16 mantissa increment represents one integer.
    const auto codes = __builtin_bit_cast(hfq6_half2_t, 0x64006400u | mantissas) - (_Float16)1024;
    return sc * codes + zp;
}

__device__ __forceinline__ half16_t dequant_tile(const unsigned int* p, hfq6_half2_t sc, hfq6_half2_t zp) {
    const unsigned int a = p[0], b = p[1], c = p[2];
    const unsigned int bytes[4] = {a, (b << 8) | (a >> 24), (c << 16) | (b >> 16), c >> 8};
    hfq6_uint8_t tile;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned int d = bytes[i];
        const unsigned int lo = (d & 0x3fu) | ((d & 0xfc0u) << 10);
        const unsigned int hi = ((d >> 12) & 0x3fu) | ((d >> 2) & 0x003f0000u);
        tile[2*i] = __builtin_bit_cast(unsigned int, dequant_pair(lo, sc, zp));
        tile[2*i+1] = __builtin_bit_cast(unsigned int, dequant_pair(hi, sc, zp));
    }
    return __builtin_bit_cast(half16_t, tile);
}

// `x_row_div` controls how sorted_slot_index maps to X_src rows:
//   gate_up: X_src = x_rot_batch[N x K], x_row_div = K_TOP -> x_row = flat / K_TOP
//   down:    X_src = rot_batch[total_slots x K], x_row_div = 1 -> x_row = flat
__launch_bounds__(32, 2)
extern "C" __global__ void gemm_hfq6g256_moe_grouped_wmma_gfx1151(
    const unsigned long long* __restrict__ expert_weight_ptrs, // [E]
    const int*                __restrict__ expert_tile_ids,    // [m_total / 16]
    const int*                __restrict__ sorted_slot_index,  // [m_total]
    const _Float16*           __restrict__ X_src,              // [n_rows x K]
    float*                    __restrict__ Y_grouped,          // [m_total x M]
    int M, int K, int x_row_div, int m_total,
    int n_experts
) {
    const int tid = threadIdx.x;
    const int row_start = blockIdx.x * 16;
    const int tile_y = blockIdx.y;
    const int slot_start = tile_y * 16;

    if (row_start >= M || slot_start >= m_total) return;

    const int expert_id = expert_tile_ids[tile_y];
    if (expert_id < 0 || expert_id >= n_experts) return;

    const char* __restrict__ A = reinterpret_cast<const char*>(expert_weight_ptrs[expert_id]);

    const int lane = tid & 15;
    const int slot_idx = slot_start + lane;
    int x_row = -1;
    if (slot_idx < m_total) {
        const int flat = sorted_slot_index[slot_idx];
        if (flat >= 0) {
            x_row = (x_row_div > 1) ? (flat / x_row_div) : flat;
        }
    }
    const _Float16* x_base = (x_row >= 0) ? (X_src + (long long)x_row * K) : (const _Float16*)nullptr;

    const int safe_row = (row_start + lane < M) ? (row_start + lane) : (M - 1);
    const int groups_per_row = K / 256;
    const char* row_base = A + (long long)safe_row * groups_per_row * 200;

    float8_t acc = {0, 0, 0, 0, 0, 0, 0, 0};
    const half16_t zero_b = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

    for (int g = 0; g < groups_per_row; g++) {
        const char* gp = row_base + g * 200;
        hfq6_half2_t sc = (_Float16)__builtin_bit_cast(float, *(const unsigned int*)(gp));
        hfq6_half2_t zp = (_Float16)__builtin_bit_cast(float, *(const unsigned int*)(gp + 4));
        const _Float16* xg = (x_base != nullptr) ? (x_base + g * 256) : nullptr;

        for (int kt = 0; kt < 16; kt += 4) {
            // Read four K tiles ahead without crossing the end of the packed group.
            unsigned int p[12];
            __builtin_memcpy(p, gp + 8 + kt * 12, sizeof(p));
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                half16_t b = xg ? *(const half16_t*)(xg + (kt + j) * 16) : zero_b;
                const half16_t a = dequant_tile(p + 3*j, sc, zp);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
            }
        }
    }

    const int out_col = slot_start + lane;
    if (out_col < m_total) {
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            int out_row = row_start + 2 * j + (tid >> 4);
            if (out_row < M) {
                Y_grouped[(long long)out_col * M + out_row] = acc[j];
            }
        }
    }
}

#else

extern "C" __global__ void gemm_hfq6g256_moe_grouped_wmma_gfx1151(
    const unsigned long long*, const int*, const int*,
    const _Float16*, float*, int, int, int, int, int
) {}

#endif
