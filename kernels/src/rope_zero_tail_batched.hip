// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>

// Batched per-row twin of `rope_zero_tail_f32` (kernels/src/rope_zero_tail.hip).
// Same zero-tail partial RoPE layout (LFM3 full-attention layers,
// partial_rotary_factor = 0.5, HF modeling_lfm3.py
// compute_default_rope_parameters): pairs (d, d + head_dim/2) for
// d < rope_angles rotate at freq base^(-2d/head_dim); every other dim passes
// through. See the singleton kernel header for the full HF derivation.
//
// Grid: [1, batch_size, 1], 256 threads per row. Each row computes its
// cos/sin table once in dynamic LDS (2 * rope_angles floats, cos then sin),
// then the threads rotate the Q and K heads of that row. Q and K are
// contiguous [batch_size, n_heads, head_dim] row-major. Row b rotates at
// positions[b] + pos_offset; pos_offset carries kv_cache.compact_offset so
// post-eviction rows rotate at absolute phase (0 = no-op), same contract as
// rope_partial_halfsplit_batched_f32.
//
// The angle expressions and the rotation arithmetic keep the exact text and
// operation order of `rope_zero_tail_f32` so each row agrees with the
// singleton kernel bit for bit (or within 1 ULP) at the same position.
extern "C" __global__ void rope_zero_tail_batched_f32(
    float* __restrict__ q,
    float* __restrict__ k,
    const int* __restrict__ positions,
    int n_heads_q,
    int n_heads_k,
    int head_dim,
    int rope_angles,
    float freq_base,
    int batch_size,
    int pos_offset  // added to positions[b] for the RoPE angle (NOT the KV slot); 0 = no-op
) {
    int b = blockIdx.y;
    if (b >= batch_size) return;

    int half = head_dim / 2;
    // The launch supplies 2 * rope_angles floats of dynamic LDS. The angle
    // expressions retain the singleton's text and order for bit-identical
    // output.
    extern __shared__ float angles[];
    float* cos_angles = angles;
    float* sin_angles = angles + rope_angles;
    int pos = positions[b] + pos_offset;
    for (int i = threadIdx.x; i < rope_angles; i += blockDim.x) {
        // HF: inv_freq[i] = 1 / base^(2i / head_dim) — the FULL head_dim in
        // the denominator, not the rotated-pair count.
        float freq = 1.0f / powf(freq_base, (float)(2 * i) / (float)head_dim);
        float angle = (float)pos * freq;
        cos_angles[i] = cosf(angle);
        sin_angles[i] = sinf(angle);
    }
    __syncthreads();

    int q_stride = n_heads_q * head_dim;
    int k_stride = n_heads_k * head_dim;
    for (int j = threadIdx.x; j < n_heads_q * rope_angles; j += blockDim.x) {
        int h = j / rope_angles;
        int i = j - h * rope_angles;
        int base = b * q_stride + h * head_dim;
        float cos_a = cos_angles[i];
        float sin_a = sin_angles[i];
        float q0 = q[base + i];
        float q1 = q[base + i + half];
        q[base + i]        = q0 * cos_a - q1 * sin_a;
        q[base + i + half] = q0 * sin_a + q1 * cos_a;
    }

    for (int j = threadIdx.x; j < n_heads_k * rope_angles; j += blockDim.x) {
        int h = j / rope_angles;
        int i = j - h * rope_angles;
        int base = b * k_stride + h * head_dim;
        float cos_a = cos_angles[i];
        float sin_a = sin_angles[i];
        float k0 = k[base + i];
        float k1 = k[base + i + half];
        k[base + i]        = k0 * cos_a - k1 * sin_a;
        k[base + i + half] = k0 * sin_a + k1 * cos_a;
    }
}
