// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 tibcsi0407
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>

#ifndef NEMO_MOE_GROUP_ROWS
#define NEMO_MOE_GROUP_ROWS 8
#endif

#ifndef NEMO_MOE_GROUP_SLOTS
#define NEMO_MOE_GROUP_SLOTS 8
#endif

#if (NEMO_MOE_GROUP_ROWS != 4 && NEMO_MOE_GROUP_ROWS != 8 && NEMO_MOE_GROUP_ROWS != 16) || \
    (NEMO_MOE_GROUP_SLOTS != 4 && NEMO_MOE_GROUP_SLOTS != 8 && NEMO_MOE_GROUP_SLOTS != 16)
#error "NEMO_MOE_GROUP_ROWS and NEMO_MOE_GROUP_SLOTS must be 4, 8, or 16"
#endif

// UE8M0 exponent zero is the denormal 2^-127, not a zero float bit pattern.
__device__ __forceinline__ float nemo_moe_up_grouped_pow2(int exponent) {
    if (exponent == 0) return __uint_as_float(0x00400000u);
    return __uint_as_float((unsigned int)exponent << 23);
}

// Unaligned loads: rows start at odd addresses for some K.
__device__ __forceinline__ unsigned int nemo_moe_up_grouped_load_u32(const unsigned char* p) {
    unsigned int value;
    __builtin_memcpy(&value, p, sizeof(value));
    return value;
}

__device__ __forceinline__ unsigned short nemo_moe_up_grouped_load_u16(const unsigned char* p) {
    unsigned short value;
    __builtin_memcpy(&value, p, sizeof(value));
    return value;
}

// One wave owns one row group of one expert and one part of a 16-place tile.
// Weight words, exponents and row scales are loaded once per wave and reused
// for every valid route in that part. Each route keeps its own accumulator and
// follows the route-order kernel's arithmetic exactly.
__launch_bounds__(32)
extern "C" __global__ void nemochonk_moe_up_grouped(
    const float* __restrict__ lat,
    const unsigned long long* __restrict__ expert_ptrs_w1,
    const int* __restrict__ sorted,
    const int* __restrict__ tiles,
    float* __restrict__ act,
    float clamp,
    int n_tokens,
    int grouped_rows,
    int latent,
    int rows,
    int n_experts
) {
    const int lane = threadIdx.x;
    const int parts = 16 / NEMO_MOE_GROUP_SLOTS;
    const int tile = (int)blockIdx.y / parts;
    const int part = (int)blockIdx.y - tile * parts;
    const int place0 = tile * 16 + part * NEMO_MOE_GROUP_SLOTS;
    const int expert = tiles[tile];
    if (expert < 0 || expert >= n_experts || place0 >= grouped_rows) return;
    if (sorted[place0] < 0) return;

    const long long route_count = (long long)n_tokens * 10LL;
    int route[NEMO_MOE_GROUP_SLOTS];
    bool valid_slot[NEMO_MOE_GROUP_SLOTS];
    #pragma unroll
    for (int s = 0; s < NEMO_MOE_GROUP_SLOTS; ++s) {
        const int place = place0 + s;
        route[s] = sorted[place];
        valid_slot[s] = route[s] >= 0 && (long long)route[s] < route_count;
    }

    const unsigned char* matrix = reinterpret_cast<const unsigned char*>(
        expert_ptrs_w1[expert]);
    const long long row_stride = 16LL + (long long)(latent / 32) * 17LL;
    const int row0 = (int)blockIdx.x * NEMO_MOE_GROUP_ROWS;

    float row_scale[NEMO_MOE_GROUP_ROWS];
    bool valid_row[NEMO_MOE_GROUP_ROWS];
    __shared__ float acc[32][NEMO_MOE_GROUP_ROWS][NEMO_MOE_GROUP_SLOTS];
    #pragma unroll
    for (int r = 0; r < NEMO_MOE_GROUP_ROWS; ++r) {
        const int row = row0 + r;
        valid_row[r] = row < rows;
        row_scale[r] = valid_row[r]
            ? (float)__builtin_bit_cast(
                  _Float16, nemo_moe_up_grouped_load_u16(matrix + (long long)row * row_stride))
            : 0.0f;
        #pragma unroll
        for (int s = 0; s < NEMO_MOE_GROUP_SLOTS; ++s) acc[lane][r][s] = 0.0f;
    }

    const int words = latent / 8;
    for (int w = lane; w < words; w += 32) {
        const long long block_off = 16LL + (long long)(w >> 2) * 17LL;
        unsigned int word[NEMO_MOE_GROUP_ROWS];
        unsigned char exponent[NEMO_MOE_GROUP_ROWS];
        float block_scale[NEMO_MOE_GROUP_ROWS];
        #pragma unroll
        for (int r = 0; r < NEMO_MOE_GROUP_ROWS; ++r) {
            const unsigned char* row_ptr = matrix + (long long)(row0 + r) * row_stride;
            if (valid_row[r]) {
                word[r] = nemo_moe_up_grouped_load_u32(row_ptr + block_off + 1 + (w & 3) * 4);
                exponent[r] = row_ptr[block_off];
                block_scale[r] = row_scale[r] * nemo_moe_up_grouped_pow2((int)exponent[r]);
            } else {
                word[r] = 0;
                exponent[r] = 127;
                block_scale[r] = 0.0f;
            }
        }

        #pragma unroll
        for (int s = 0; s < NEMO_MOE_GROUP_SLOTS; ++s) {
            if (!valid_slot[s]) continue;
            const long long token = (long long)route[s] / 10LL;
            const float* input = lat + token * (long long)latent;
            const float4 x0 = *(const float4*)(input + (long long)w * 8);
            const float4 x1 = *(const float4*)(input + (long long)w * 8 + 4);
            const float xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
            #pragma unroll
            for (int r = 0; r < NEMO_MOE_GROUP_ROWS; ++r) {
                if (!valid_row[r]) continue;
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
                const float sum = sum_lo + sum_hi;
                acc[lane][r][s] = fmaf(
                    sum * 16384.0f, block_scale[r], acc[lane][r][s]);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < NEMO_MOE_GROUP_ROWS; ++r) {
        #pragma unroll
        for (int s = 0; s < NEMO_MOE_GROUP_SLOTS; ++s) {
            float v = acc[lane][r][s];
            for (int offset = 16; offset > 0; offset >>= 1)
                v += __shfl_down(v, offset);
            if (lane == 0 && valid_row[r] && valid_slot[s]) {
                const float sum = fmaxf(v, 0.0f);
                const float y = clamp * tanhf(sum / clamp);
                act[(long long)route[s] * rows + (row0 + r)] = y * y;
            }
        }
    }
}
