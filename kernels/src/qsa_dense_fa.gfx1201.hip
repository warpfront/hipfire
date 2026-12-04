// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>

// gfx1201 adapters that let a QSA layer whose selection covers the whole causal
// prefix run on the dense native-fp8 Q-resident FA2 attention
// (attention_fp8_e4m3_fa2_gqa_qresident_v2_q8_a3b_gfx1201), H16 / KV2 / D256.
//
// qsa_dense_fa_q_pack_gfx1201: the QSA prologue has already normalised and
// rotated the query rows in place inside the interleaved [q | gate] rows. This
// kernel only quantises them, with the code layout, row scale and rounding of
// qwen35_fa_prep_fp8q_batched_gfx1201 (a = max |q|, s = a / 448, E4M3 code of
// q / s; dim d = 16 f + 8 kg + j at byte kg * 128 + f * 8 + j of the head's 256
// code bytes; scales [rows x heads] F32 after all rows' codes), and writes the
// absolute position of every row for the attention's causal bound. It does not
// touch K/V: the QSA cache rows are already in the layout that attention reads.
// One wave32 per (row, head); lane l holds dims l + 32 k.
//
// qsa_dense_fa_gate_mul_gfx1201: QSA's output gate, out *= sigmoid(gate), with
// the gate read in place from the interleaved rows (the gathered kernel's
// epilogue formula: x / (1 + exp(-gate))).

#if defined(__GFX12__)
#define QDF_HD 256
#define QDF_HEADS 16

extern "C" __global__ __launch_bounds__(256) void qsa_dense_fa_q_pack_gfx1201(
    const float* __restrict__ q_with_gate, unsigned char* __restrict__ q_codes,
    float* __restrict__ q_scale, int* __restrict__ positions, int rows, int position_start) {
    const int lane = (int)threadIdx.x & 31;
    const long long r = (long long)blockIdx.x * 8 + ((int)threadIdx.x >> 5);
    if (r >= (long long)rows * QDF_HEADS) return;
    const int b = (int)(r / QDF_HEADS);
    const int head = (int)(r - (long long)b * QDF_HEADS);
    const float* src = q_with_gate + (long long)b * QDF_HEADS * QDF_HD * 2 + (long long)head * QDF_HD * 2;
    float o[8];
    float a = 0.0f;
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        o[kk] = src[lane + 32 * kk];
        a = fmaxf(a, fabsf(o[kk]));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) a = fmaxf(a, __shfl_xor(a, off, 32));
    const float scale = (a == 0.0f) ? 1.0f : a / 448.0f;
    unsigned char* dst = q_codes + r * QDF_HD + ((lane >> 3) & 1) * 128 + (lane >> 4) * 8 + (lane & 7);
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        const unsigned code =
            __builtin_amdgcn_cvt_pk_fp8_f32(o[kk] / scale, 0.0f, 0u, false) & 0xffu;
        dst[kk * 16] = (unsigned char)code;
    }
    if (lane == 0) {
        q_scale[r] = scale;
        if (head == 0) positions[b] = position_start + b;
    }
}

// Grid [ceil(rows * 16 * 256 / 4 / 256)], block 256: four consecutive output
// channels of one head per thread.
extern "C" __global__ __launch_bounds__(256) void qsa_dense_fa_gate_mul_gfx1201(
    float* __restrict__ out, const float* __restrict__ q_with_gate, int quads) {
    const int i = (int)(blockIdx.x * 256u + threadIdx.x);
    if (i >= quads) return;
    const int e = i * 4;
    const int row = e / (QDF_HEADS * QDF_HD);
    const int rem = e - row * (QDF_HEADS * QDF_HD);
    const int head = rem / QDF_HD;
    const int d = rem - head * QDF_HD;
    const float4 g = *(const float4*)(q_with_gate + (long long)row * QDF_HEADS * QDF_HD * 2 +
                                      (long long)head * QDF_HD * 2 + QDF_HD + d);
    float4 v = *(const float4*)(out + e);
    v.x = v.x / (1.0f + expf(-g.x));
    v.y = v.y / (1.0f + expf(-g.y));
    v.z = v.z / (1.0f + expf(-g.z));
    v.w = v.w / (1.0f + expf(-g.w));
    *(float4*)(out + e) = v;
}
#endif  // __GFX12__
