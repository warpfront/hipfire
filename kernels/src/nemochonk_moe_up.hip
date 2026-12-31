// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 tibcsi0407
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>

#ifndef NEMO_MOE_UP_ROWS
// Measured on gfx1151: 8 is the fastest; 68 VGPRs, so 16 waves still fit a SIMD.
#define NEMO_MOE_UP_ROWS 8
#endif

// UE8M0 exponent zero is the denormal 2^-127, not a zero float bit pattern.
__device__ __forceinline__ float nemo_moe_up_pow2(int exponent) {
    if (exponent == 0) return __uint_as_float(0x00400000u);
    return __uint_as_float((unsigned int)exponent << 23);
}

// Unaligned loads: rows start at odd addresses for some K.
__device__ __forceinline__ unsigned int nemo_moe_up_load_u32(const unsigned char* p) {
    unsigned int value;
    __builtin_memcpy(&value, p, sizeof(value));
    return value;
}

__device__ __forceinline__ unsigned short nemo_moe_up_load_u16(const unsigned char* p) {
    unsigned short value;
    __builtin_memcpy(&value, p, sizeof(value));
    return value;
}

// One wave (32 lanes) owns one route and NEMO_MOE_UP_ROWS neighbouring rows.
// Lane l handles words w = l, l + 32, ...; a word is 4 code bytes = 8 elements,
// in block w >> 2 at byte 1 + (w & 3) * 4 of that block. The inputs of a word
// are loaded once and reused for every row of the wave.
// Row layout: 16 header bytes (FP16 row_scale first), then K/32 blocks of
// 17 bytes (exponent byte, then 16 code bytes, low nibble first).
// A code's 3 magnitude bits are the top bits of an FP16 value: packing
// ((code & 7) << 9) | ((code & 8) << 12) gives LUT[code] * 2^-14, so two
// elements are decoded at once from one 32-bit word and scaled once.
__launch_bounds__(32, 16)
extern "C" __global__ void nemochonk_moe_up(
    const float* __restrict__ lat,
    const unsigned long long* __restrict__ expert_ptrs_w1,
    const unsigned int* __restrict__ ids,
    float* __restrict__ act,
    int n_tokens,
    int latent,
    int rows,
    int n_experts,
    float clamp
) {
    (void)n_tokens;
    const int lane = threadIdx.x;
    const int row0 = (int)blockIdx.x * NEMO_MOE_UP_ROWS;
    const int route = (int)blockIdx.y;  // token * 10 + rank
    const long long token = route / 10;
    const unsigned int expert = ids[route];
    if (expert >= (unsigned int)n_experts) {
        if (lane == 0) {
            #pragma unroll
            for (int r = 0; r < NEMO_MOE_UP_ROWS; ++r) {
                const int row = row0 + r;
                if (row < rows) act[(long long)route * rows + row] = 0.0f;
            }
        }
        return;
    }

    const unsigned char* matrix = reinterpret_cast<const unsigned char*>(
        expert_ptrs_w1[expert]);
    const long long row_stride = 16LL + (long long)(latent / 32) * 17LL;
    const float* input = lat + token * (long long)latent;

    float row_scale[NEMO_MOE_UP_ROWS];
    bool valid[NEMO_MOE_UP_ROWS];
    float acc[NEMO_MOE_UP_ROWS];
    #pragma unroll
    for (int r = 0; r < NEMO_MOE_UP_ROWS; ++r) {
        const int row = row0 + r;
        valid[r] = row < rows;
        row_scale[r] = valid[r]
            ? (float)__builtin_bit_cast(
                  _Float16, nemo_moe_up_load_u16(matrix + (long long)row * row_stride))
            : 0.0f;
        acc[r] = 0.0f;
    }

    const int words = latent / 8;
    for (int w = lane; w < words; w += 32) {
        const float4 x0 = *(const float4*)(input + (long long)w * 8);
        const float4 x1 = *(const float4*)(input + (long long)w * 8 + 4);
        const long long block_off = 16LL + (long long)(w >> 2) * 17LL;
        unsigned int word[NEMO_MOE_UP_ROWS];
        unsigned char exponent[NEMO_MOE_UP_ROWS];
        #pragma unroll
        for (int r = 0; r < NEMO_MOE_UP_ROWS; ++r) {
            const unsigned char* row_ptr = matrix + (long long)(row0 + r) * row_stride;
            if (valid[r]) {
                word[r] = nemo_moe_up_load_u32(row_ptr + block_off + 1 + (w & 3) * 4);
                exponent[r] = row_ptr[block_off];
            } else {
                word[r] = 0;
                exponent[r] = 127;
            }
        }
        const float xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        #pragma unroll
        for (int r = 0; r < NEMO_MOE_UP_ROWS; ++r) {
            if (!valid[r]) continue;
            const float block_scale = row_scale[r] * nemo_moe_up_pow2((int)exponent[r]);
            float sum_lo = 0.0f;
            float sum_hi = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const unsigned int t = (word[r] >> (4 * i)) & 0x000F000Fu;
                const unsigned int h = ((t & 0x00070007u) << 9) | ((t & 0x00080008u) << 12);
                const float vlo = (float)__builtin_bit_cast(
                    _Float16, (unsigned short)(h & 0xFFFFu));
                const float vhi = (float)__builtin_bit_cast(
                    _Float16, (unsigned short)(h >> 16));
                sum_lo = fmaf(vlo, xv[i], sum_lo);
                sum_hi = fmaf(vhi, xv[i + 4], sum_hi);
            }
            const float s = sum_lo + sum_hi;
            acc[r] = fmaf(s * 16384.0f, block_scale, acc[r]);
        }
    }

    #pragma unroll
    for (int r = 0; r < NEMO_MOE_UP_ROWS; ++r) {
        float v = acc[r];
        for (int offset = 16; offset > 0; offset >>= 1)
            v += __shfl_down(v, offset);
        if (lane == 0 && valid[r]) {
            const float s = fmaxf(v, 0.0f);
            const float y = clamp * tanhf(s / clamp);
            act[(long long)route * rows + (row0 + r)] = y * y;
        }
    }
}
