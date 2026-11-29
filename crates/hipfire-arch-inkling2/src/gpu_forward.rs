// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! GPU forward for Inkling-2-Mini (arch 24): the 48-visit decode loop.
//!
//! Brief 03 owns this file. It consumes brief 01's bundle/state
//! (`Inkling2GpuWeights`, `Inkling2GpuLayer`, `Inkling2GpuState` in
//! `gpu.rs` — read-only) and brief 02's four dispatches
//! (`inkling2_l2_clip_rows_f32`, `inkling2_rmsnorm_nogamma_f32`,
//! `inkling2_control_blend_f32` / `inkling2_control_f32_gpu`,
//! `inkling2_rel_bias_gather_f32`, `inkling2_mix_query_row_f32` /
//! `inkling2_mix_f32_gpu`). It mirrors `forward.rs::forward_token` exactly:
//! prelude visits 0..5, three core passes over 6..17, post visits 18..23
//! (physical), i.e. 48 visits keyed by visit index, never by physical layer.
//!
//! Binding kernel choices (from review; do not improvise):
//! * No `attention_dflash_sliding_f32`, no `dynamic_causal_conv_f32`, no
//!   `conv1d_silu_split_f32`, no `seal_decode` — all four are wrong here
//!   (SwiGLU vs SiTU, missing sink/past/scale). The dedicated HIP below owns
//!   conv, F16/Q8/Q4/fwht-lloyd decode attention and the packed cache writers.
//! * MoE calls the building blocks directly in the minimax pattern:
//!   router GEMV, `ffn_moe_router_topk_f32` (SigmoidBiasRenorm, eps 1e-20,
//!   scale 8.0), `rotate_x_mq`, the `_batched` gate_up (NOT the unbatched
//!   one: K=2304 drops group 9 there), `ffn_activation_rows_f32`
//!   (Situ(4.0, 25.0), rows 8, logical 1152, phys 1280), the
//!   `_batched_expanded` down (2304, 1280, 8, 1), `ffn_moe_combine_f32`
//!   (Rank).
//!
//! Kernel contract of the two dedicated kernels:
//! * `inkling2_gf_conv_f32`: short conv with history in place.
//!   Static path: `out[ch] = (cur[ch] + sum_l x[l]*W[l,C]) / sqrt(5)`.
//!   Dynamic path (full-layer K/V): torch-view static taps plus
//!   `dyn_w[h,lag]` over reversed history, `/ sqrt(9)`.
//!   Weights arrive pre-transformed from 01 (`[kernel, channels]`, row 0 =
//!   oldest tap), matching `oracle::convolve_static` / `convolve_dynamic`
//!   tap conventions. The unified per-visit state is `[3, 6656]` with
//!   segments K(0..1024) / V(1024..2048) / attn-out(2048..4352) /
//!   ffn-out(4352..6656).
//! * `inkling2_gf_attn_decode_f32`: 1-query decode attention, 1 block of 128
//!   threads per Q head (h in 0..24, kv_h = h/3). Online softmax over
//!   `0..n_kv` with the sink folded into `bias` (02's gather subtracts it):
//!   `m = 0, l = 1`, `score = dot/sqrt(d) + bias[h,k]`.
//!   Position-correct for any `pos >= 0`: logical row `k` reads physical
//!   slot `slots[k]` (SWA ring; identity below the ring size), dist from
//!   the position tags. F16 caches convert on write; the Q8 twin reads packed
//!   Q8_0 rows and the Q4 twin reads packed HFQ4-G128 rows, dequantizing on load.

use crate::arch_model::Inkling2Bundle;
use crate::config::Inkling2Config;
use crate::gpu::{
    swa_gather_map, swa_slot, Inkling2Controller, Inkling2GpuLayer, Inkling2GpuState,
    Inkling2GpuWeights, Inkling2KvMode, Inkling2XtsLayer, INKLING2_CONV_WIDTH,
};
use crate::gpu_prefill::mq_signs_ptrs;
use hip_bridge::{DeviceBuffer, KernargBlob};
use hipfire_dispatch::pipeline::run_uniform_moe_down_expanded;
use hipfire_runtime::llama::{rotate_x_mq_for, weight_gemv};
use rdna_compute::ffn_activation::{
    CombineOrder, FfnActivation, FfnActivationRows, FfnAwq, MoeCombine, MoeRouterTopK, RouterKind,
};
use rdna_compute::inkling2_attention::{inkling2_attn_fa2_splits, Fa2Bias};
use rdna_compute::{DType, Gpu, GpuTensor};
use std::collections::HashMap;
use std::ffi::c_void;

// ---------------------------------------------------------------------------
// Dedicated HIP (the only two kernels in this file)
// ---------------------------------------------------------------------------

const INKLING2_GF_MODULE: &str = "inkling2_gpu_forward";

const INKLING2_GF_HIP_SRC: &str = concat!(
    r#"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <math.h>

// Short conv, one thread per channel. Static path taps W[l,C] over
// x = [past0, past1, past2, cur] (01 uploads [K,C] with row 0 oldest).
// Dynamic path (full-layer K/V): static taps in torch view static_w[ch*4+lag]
// over history[lag] plus dyn_w[h*4+lag] over history[3-lag]; /sqrt(9).
// History updates in place; out is separate (no aliasing).
extern "C" __global__ void inkling2_gf_conv_f32(
    const float* __restrict__ cur,
    const float* __restrict__ sw,
    const float* __restrict__ dyn_w,
    float* __restrict__ state,
    float* __restrict__ out,
    int state_stride, int col_off, int channels,
    int dyn_heads, int head_dim, float inv_scale)
{
    int ch = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (ch >= channels) return;
    float x0 = state[col_off + ch];
    float x1 = state[state_stride + col_off + ch];
    float x2 = state[state_stride * 2 + col_off + ch];
    float xc = cur[ch];
    float acc;
    if (dyn_heads == 0) {
        acc = x0 * sw[ch] + x1 * sw[channels + ch]
            + x2 * sw[channels * 2 + ch] + xc * sw[channels * 3 + ch];
    } else {
        int h = ch / head_dim;
        const float* drow = dyn_w + (size_t)h * 4;
        // Static taps share 01's [K,C] layout (row = tap, oldest first),
        // identical to the static path above; only the dynamic taps (torch
        // view dyn_w[h,lag] over reversed history) differ.
        acc = x0 * sw[ch] + x1 * sw[channels + ch]
            + x2 * sw[channels * 2 + ch] + xc * sw[channels * 3 + ch]
            + xc * drow[0] + x2 * drow[1] + x1 * drow[2] + x0 * drow[3];
    }
    out[ch] = (acc + xc) * inv_scale;
    state[col_off + ch] = x1;
    state[state_stride + col_off + ch] = x2;
    state[state_stride * 2 + col_off + ch] = xc;
}

// 1-query decode attention: 1 block of 128 threads per Q head.
// Online softmax (m = 0, l = 1: the sink is already folded into bias by
// inkling2_rel_bias_gather_f32, whose zero sink value contributes nothing).
// K/V are F16 cache rows, converted on load.
extern "C" __global__ void inkling2_gf_attn_decode_f32(
    const float* __restrict__ q,
    const unsigned short* __restrict__ k0, const unsigned short* __restrict__ k1,
    const unsigned short* __restrict__ k2, const unsigned short* __restrict__ k3,
    const unsigned short* __restrict__ k4, const unsigned short* __restrict__ k5,
    const unsigned short* __restrict__ k6, const unsigned short* __restrict__ k7,
    const unsigned short* __restrict__ v0, const unsigned short* __restrict__ v1,
    const unsigned short* __restrict__ v2, const unsigned short* __restrict__ v3,
    const unsigned short* __restrict__ v4, const unsigned short* __restrict__ v5,
    const unsigned short* __restrict__ v6, const unsigned short* __restrict__ v7,
    const float* __restrict__ bias,
    const int* __restrict__ slots,
    float* __restrict__ out,
    int n_kv, float inv_sqrt_d)
{
    int h = (int)blockIdx.x;    // 0..24
    int d = (int)threadIdx.x;   // 0..127
    const unsigned short* ks[8] = {k0, k1, k2, k3, k4, k5, k6, k7};
    const unsigned short* vs[8] = {v0, v1, v2, v3, v4, v5, v6, v7};
    const unsigned short* kb = ks[h / 3];
    const unsigned short* vb = vs[h / 3];
    const float* qh = q + (size_t)h * 128;
    const float* bh = bias + (size_t)h * (size_t)n_kv;
    float qd = qh[d];
    float m = 0.0f, l = 1.0f, o = 0.0f;
    __shared__ float sh[128];
    for (int k = 0; k < n_kv; ++k) {
        // Ring indirection: logical row k lives in physical slot slots[k].
        // Below the ring size slots[k] == k, identical to direct indexing.
        int kk = slots[k];
        float kd = __half2float(__ushort_as_half(kb[(size_t)kk * 128 + d]));
        sh[d] = qd * kd;
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (d < s) sh[d] += sh[d + s];
            __syncthreads();
        }
        float s = sh[0] * inv_sqrt_d + bh[k];
        float m_new = fmaxf(m, s);
        float a = expf(m - m_new);
        float e = expf(s - m_new);
        l = l * a + e;
        float vd = __half2float(__ushort_as_half(vb[(size_t)kk * 128 + d]));
        o = o * a + e * vd;
        m = m_new;
        __syncthreads();
    }
    out[(size_t)h * 128 + d] = o / l;
}

// Batched Q8_0 KV write: one block per (head, side), one wave per 32-value
// group, one launch for K+V. Each group stores an f16 absmax scale + 32 int8.
extern "C" __global__ void inkling2_gf_kv_write_q8_batched(
    const float* __restrict__ k_conv,
    const float* __restrict__ vc,
    unsigned char* __restrict__ k0, unsigned char* __restrict__ k1,
    unsigned char* __restrict__ k2, unsigned char* __restrict__ k3,
    unsigned char* __restrict__ k4, unsigned char* __restrict__ k5,
    unsigned char* __restrict__ k6, unsigned char* __restrict__ k7,
    unsigned char* __restrict__ v0, unsigned char* __restrict__ v1,
    unsigned char* __restrict__ v2, unsigned char* __restrict__ v3,
    unsigned char* __restrict__ v4, unsigned char* __restrict__ v5,
    unsigned char* __restrict__ v6, unsigned char* __restrict__ v7,
    int row_base, int rows, int row_bytes)
{
    int h = (int)blockIdx.x;
    int kv = (int)blockIdx.y;
    int r = (int)blockIdx.z;
    int d = (int)threadIdx.x;
    if (h >= 8 || r >= rows || d >= 128) return;
    int grp = d / 32, l = d % 32;
    unsigned char* ks[8] = {k0, k1, k2, k3, k4, k5, k6, k7};
    unsigned char* vs[8] = {v0, v1, v2, v3, v4, v5, v6, v7};
    const float* src = (kv == 0 ? k_conv : vc) + ((size_t)r * 8 + h) * 128;
    unsigned char* row = (kv == 0 ? ks[h] : vs[h]) + (size_t)(row_base + r) * (size_t)row_bytes;
    float v = src[d];
    __shared__ float sh[128];
    sh[d] = fabsf(v);
    __syncthreads();
    for (int s = 16; s > 0; s >>= 1) {
        if (l < s) sh[grp * 32 + l] = fmaxf(sh[grp * 32 + l], sh[grp * 32 + l + s]);
        __syncthreads();
    }
    float amax = sh[grp * 32];
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    float qf = roundf(v * inv);
    qf = fminf(fmaxf(qf, -127.0f), 127.0f);
    if (l == 0) {
        float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
        ((unsigned short*)row)[grp * 17] = __half_as_ushort(__float2half(sc));
    }
    __syncthreads();
    ((signed char*)row)[grp * 34 + 2 + l] = (signed char)qf;
}

// Q8_0 twin of the scalar decode attention. Bias is the same precomputed
// [24,n_kv] rel-sink slab used by the F16 route. Hardware gate still owed:
// slots [-1, cache_rows] must produce the valid-only reference without OOB reads.
extern "C" __global__ void inkling2_gf_attn_decode_q8_f32(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k0, const unsigned char* __restrict__ k1,
    const unsigned char* __restrict__ k2, const unsigned char* __restrict__ k3,
    const unsigned char* __restrict__ k4, const unsigned char* __restrict__ k5,
    const unsigned char* __restrict__ k6, const unsigned char* __restrict__ k7,
    const unsigned char* __restrict__ v0, const unsigned char* __restrict__ v1,
    const unsigned char* __restrict__ v2, const unsigned char* __restrict__ v3,
    const unsigned char* __restrict__ v4, const unsigned char* __restrict__ v5,
    const unsigned char* __restrict__ v6, const unsigned char* __restrict__ v7,
    const float* __restrict__ bias,
    const int* __restrict__ slots,
    float* __restrict__ out,
    int row_stride, int cache_rows, int n_kv, float inv_sqrt_d)
{
    int h = (int)blockIdx.x;
    int d = (int)threadIdx.x;
    int grp = d / 32, l = d % 32;
    const unsigned char* ks[8] = {k0, k1, k2, k3, k4, k5, k6, k7};
    const unsigned char* vs[8] = {v0, v1, v2, v3, v4, v5, v6, v7};
    const unsigned char* kb = ks[h / 3];
    const unsigned char* vb = vs[h / 3];
    const float* qh = q + (size_t)h * 128;
    const float* bh = bias + (size_t)h * (size_t)n_kv;
    float qd = qh[d];
    float m = 0.0f, l_ = 1.0f, o = 0.0f;
    __shared__ float sh[128];
    for (int k = 0; k < n_kv; ++k) {
        int kk = slots[k];
        // A bad physical slot is an absent key, never an out-of-bounds read.
        // Keep every barrier unconditional: valid is uniform across the block.
        const bool valid = (kk >= 0 && kk < cache_rows);
        float kd = 0.0f;
        if (valid) {
            const unsigned char* krow = kb + (size_t)kk * (size_t)row_stride;
            const unsigned short* ksc = (const unsigned short*)krow;
            const signed char* kq = (const signed char*)(krow + 2);
            float ks_ = __half2float(__ushort_as_half(ksc[grp * 17]));
            kd = ks_ * (float)kq[grp * 34 + l];
        }
        sh[d] = qd * kd;
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (d < s) sh[d] += sh[d + s];
            __syncthreads();
        }
        float s = valid ? sh[0] * inv_sqrt_d + bh[k] : -INFINITY;
        float m_new = fmaxf(m, s);
        float a = expf(m - m_new);
        float e = valid ? expf(s - m_new) : 0.0f;
        l_ = l_ * a + e;
        float vd = 0.0f;
        if (valid) {
            const unsigned char* vrow = vb + (size_t)kk * (size_t)row_stride;
            const unsigned short* vsc = (const unsigned short*)vrow;
            const signed char* vq = (const signed char*)(vrow + 2);
            float vs_ = __half2float(__ushort_as_half(vsc[grp * 17]));
            vd = vs_ * (float)vq[grp * 34 + l];
        }
        o = o * a + e * vd;
        m = m_new;
        __syncthreads();
    }
    out[(size_t)h * 128 + d] = o / l_;
}

// HFQ4-G128 twin of the batched writer. One 32-thread wave per (head, side,
// row) reproduces the generic writer's min/max, round-to-nearest-even and
// nibble order, but addresses Inkling2's head-major [slot][72 B] records.
extern "C" __global__ void inkling2_gf_kv_write_q4_batched(
    const float* __restrict__ k_conv,
    const float* __restrict__ vc,
    unsigned char* __restrict__ k0, unsigned char* __restrict__ k1,
    unsigned char* __restrict__ k2, unsigned char* __restrict__ k3,
    unsigned char* __restrict__ k4, unsigned char* __restrict__ k5,
    unsigned char* __restrict__ k6, unsigned char* __restrict__ k7,
    unsigned char* __restrict__ v0, unsigned char* __restrict__ v1,
    unsigned char* __restrict__ v2, unsigned char* __restrict__ v3,
    unsigned char* __restrict__ v4, unsigned char* __restrict__ v5,
    unsigned char* __restrict__ v6, unsigned char* __restrict__ v7,
    int row_base, int rows, int row_stride)
{
    int h = (int)blockIdx.x;
    int kv = (int)blockIdx.y;
    int r = (int)blockIdx.z;
    int tid = (int)threadIdx.x;
    if (h >= 8 || r >= rows || tid >= 32) return;
    unsigned char* ks[8] = {k0, k1, k2, k3, k4, k5, k6, k7};
    unsigned char* vs[8] = {v0, v1, v2, v3, v4, v5, v6, v7};
    const float* src = (kv == 0 ? k_conv : vc) + ((size_t)r * 8 + h) * 128;
    unsigned char* row = (kv == 0 ? ks[h] : vs[h]) + (size_t)(row_base + r) * (size_t)row_stride;
    float x0 = src[tid * 4];
    float x1 = src[tid * 4 + 1];
    float x2 = src[tid * 4 + 2];
    float x3 = src[tid * 4 + 3];
    float local_min = fminf(fminf(x0, x1), fminf(x2, x3));
    float local_max = fmaxf(fmaxf(x0, x1), fmaxf(x2, x3));
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_min = fminf(local_min, __shfl_xor(local_min, offset));
        local_max = fmaxf(local_max, __shfl_xor(local_max, offset));
    }
    float scale = (local_max - local_min) / 15.0f;
    float zero = local_min;
    float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    if (tid == 0) {
        *(float*)row = scale;
        *(float*)(row + 4) = zero;
    }
    int q0 = __float2int_rn((x0 - zero) * inv_scale); q0 = max(0, min(15, q0));
    int q1 = __float2int_rn((x1 - zero) * inv_scale); q1 = max(0, min(15, q1));
    int q2 = __float2int_rn((x2 - zero) * inv_scale); q2 = max(0, min(15, q2));
    int q3 = __float2int_rn((x3 - zero) * inv_scale); q3 = max(0, min(15, q3));
    row[8 + tid * 2] = (unsigned char)((q1 << 4) | q0);
    row[8 + tid * 2 + 1] = (unsigned char)((q3 << 4) | q2);
}

// HFQ4-G128 scalar decode attention. Dequantization matches the FA2 fill
// precision: affine F32 value, cast to F16, then widened back to F32.
extern "C" __global__ void inkling2_gf_attn_decode_q4_f32(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k0, const unsigned char* __restrict__ k1,
    const unsigned char* __restrict__ k2, const unsigned char* __restrict__ k3,
    const unsigned char* __restrict__ k4, const unsigned char* __restrict__ k5,
    const unsigned char* __restrict__ k6, const unsigned char* __restrict__ k7,
    const unsigned char* __restrict__ v0, const unsigned char* __restrict__ v1,
    const unsigned char* __restrict__ v2, const unsigned char* __restrict__ v3,
    const unsigned char* __restrict__ v4, const unsigned char* __restrict__ v5,
    const unsigned char* __restrict__ v6, const unsigned char* __restrict__ v7,
    const float* __restrict__ bias,
    const int* __restrict__ slots,
    float* __restrict__ out,
    int row_stride, int cache_rows, int n_kv, float inv_sqrt_d)
{
    int h = (int)blockIdx.x;
    int d = (int)threadIdx.x;
    const unsigned char* ks[8] = {k0, k1, k2, k3, k4, k5, k6, k7};
    const unsigned char* vs[8] = {v0, v1, v2, v3, v4, v5, v6, v7};
    const unsigned char* kb = ks[h / 3];
    const unsigned char* vb = vs[h / 3];
    const float* qh = q + (size_t)h * 128;
    const float* bh = bias + (size_t)h * (size_t)n_kv;
    float qd = qh[d];
    float m = 0.0f, l_ = 1.0f, o = 0.0f;
    __shared__ float sh[128];
    for (int k = 0; k < n_kv; ++k) {
        int kk = slots[k];
        // A bad physical slot is an absent key, never an out-of-bounds read.
        // Keep every barrier unconditional: valid is uniform across the block.
        const bool valid = (kk >= 0 && kk < cache_rows);
        float kd = 0.0f;
        if (valid) {
            const unsigned char* krow = kb + (size_t)kk * (size_t)row_stride;
            float ksc = *(const float*)krow;
            float kzr = *(const float*)(krow + 4);
            unsigned char kp = krow[8 + d / 2];
            int kc = (d & 1) ? (kp >> 4) : (kp & 0xF);
            kd = __half2float(__float2half(ksc * (float)kc + kzr));
        }
        sh[d] = qd * kd;
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (d < s) sh[d] += sh[d + s];
            __syncthreads();
        }
        float s = valid ? sh[0] * inv_sqrt_d + bh[k] : -INFINITY;
        float m_new = fmaxf(m, s);
        float a = expf(m - m_new);
        float e = valid ? expf(s - m_new) : 0.0f;
        l_ = l_ * a + e;
        float vd = 0.0f;
        if (valid) {
            const unsigned char* vrow = vb + (size_t)kk * (size_t)row_stride;
            float vsc = *(const float*)vrow;
            float vzr = *(const float*)(vrow + 4);
            unsigned char vp = vrow[8 + d / 2];
            int vc = (d & 1) ? (vp >> 4) : (vp & 0xF);
            vd = __half2float(__float2half(vsc * (float)vc + vzr));
        }
        o = o * a + e * vd;
        m = m_new;
        __syncthreads();
    }
    out[(size_t)h * 128 + d] = o / l_;
}
"#,
    include_str!("../../../kernels/src/turbo_common.h"),
    r#"
// D128 fwht4-K + lloyd4-V writer. One wave per (head, side, row); the first
// 128 entries of the existing MQ sign tables are the shared rotation.
extern "C" __global__ void inkling2_gf_kv_write_fwht4_lloyd4_batched(
    const float* __restrict__ k_conv,
    const float* __restrict__ vc,
    unsigned char* __restrict__ k0, unsigned char* __restrict__ k1,
    unsigned char* __restrict__ k2, unsigned char* __restrict__ k3,
    unsigned char* __restrict__ k4, unsigned char* __restrict__ k5,
    unsigned char* __restrict__ k6, unsigned char* __restrict__ k7,
    unsigned char* __restrict__ v0, unsigned char* __restrict__ v1,
    unsigned char* __restrict__ v2, unsigned char* __restrict__ v3,
    unsigned char* __restrict__ v4, unsigned char* __restrict__ v5,
    unsigned char* __restrict__ v6, unsigned char* __restrict__ v7,
    const float* __restrict__ signs1, const float* __restrict__ signs2,
    int row_base, int rows, int row_stride)
{
    const int h = (int)blockIdx.x;
    const int side = (int)blockIdx.y;
    const int r = (int)blockIdx.z;
    const int tid = (int)threadIdx.x;
    if (h >= 8 || side >= 2 || r >= rows || tid >= 32) return;
    unsigned char* ks[8] = {k0, k1, k2, k3, k4, k5, k6, k7};
    unsigned char* vs[8] = {v0, v1, v2, v3, v4, v5, v6, v7};
    const float* src = (side == 0 ? k_conv : vc) + ((size_t)r * 8 + h) * 128;
    unsigned char* row = (side == 0 ? ks[h] : vs[h])
        + (size_t)(row_base + r) * (size_t)row_stride;

    const int d0 = tid * 4;
    float a = src[d0];
    float b = src[d0 + 1];
    float c = src[d0 + 2];
    float d = src[d0 + 3];
    float sum = a * a + b * b + c * c + d * d;
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_xor(sum, offset);
    }
    const float orig_norm = sqrtf(sum);
    const float inv_norm = orig_norm > 1e-10f ? 1.0f / orig_norm : 0.0f;
    a *= inv_norm; b *= inv_norm; c *= inv_norm; d *= inv_norm;
    fwht_shfl_forward(a, b, c, d, signs1, signs2, tid);

    const int qa = turbo_quantize_4bit(a);
    const int qb = turbo_quantize_4bit(b);
    const int qc = turbo_quantize_4bit(c);
    const int qd = turbo_quantize_4bit(d);
    float recon_sq = TURBO_C4[qa] * TURBO_C4[qa]
        + TURBO_C4[qb] * TURBO_C4[qb]
        + TURBO_C4[qc] * TURBO_C4[qc]
        + TURBO_C4[qd] * TURBO_C4[qd];
    for (int offset = 16; offset > 0; offset >>= 1) {
        recon_sq += __shfl_xor(recon_sq, offset);
    }
    const float recon_norm = sqrtf(recon_sq);
    const float cnorm = recon_norm > 1e-10f ? orig_norm / recon_norm : orig_norm;
    if (tid == 0) *(float*)row = cnorm;
    row[4 + tid * 2] = (unsigned char)((qb << 4) | qa);
    row[5 + tid * 2] = (unsigned char)((qd << 4) | qc);
}

// In-place D128 FWHT rotation of `[rows, 24, 128]` F32 (Q-space into the
// rotated space the fwht4-K FA2 consumes). One wave32 per (row, head); the
// lane owns dims `lane*4..+3`. Reads the first 128 entries of the G256 MQ
// sign tables (seeds 42/1042).
extern "C" __global__ void inkling2_gf_fwht_q_preconvert_f32(
    float* __restrict__ io,
    const float* __restrict__ signs1, const float* __restrict__ signs2,
    int rows)
{
    const int r = (int)blockIdx.x;
    const int h = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    if (r >= rows || h >= 24 || tid >= 32) return;
    float* row = io + ((size_t)r * 24 + h) * 128;
    const int d0 = tid * 4;
    float a = row[d0];
    float b = row[d0 + 1];
    float c = row[d0 + 2];
    float d = row[d0 + 3];
    fwht_shfl_forward(a, b, c, d, signs1, signs2, tid);
    row[d0] = a;
    row[d0 + 1] = b;
    row[d0 + 2] = c;
    row[d0 + 3] = d;
}

// Inverse of the pre-convert: in-place D128 inverse FWHT of
// `[rows, 24, 128]` F32 (rotated-space O back to output space). Same grid
// and lane mapping, so the blocked FA2's rotated output is recovered with
// one launch on the same stream.
extern "C" __global__ void inkling2_gf_fwht_o_postinvert_f32(
    float* __restrict__ io,
    const float* __restrict__ signs1, const float* __restrict__ signs2,
    int rows)
{
    const int r = (int)blockIdx.x;
    const int h = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    if (r >= rows || h >= 24 || tid >= 32) return;
    float* row = io + ((size_t)r * 24 + h) * 128;
    const int d0 = tid * 4;
    float a = row[d0];
    float b = row[d0 + 1];
    float c = row[d0 + 2];
    float d = row[d0 + 3];
    fwht_shfl_inverse(a, b, c, d, signs1, signs2, tid);
    row[d0] = a;
    row[d0 + 1] = b;
    row[d0 + 2] = c;
    row[d0 + 3] = d;
}

// D128 scalar decode. Each wave rotates Q once, keeps V accumulation in the
// rotated space, and inverse-rotates the final 128-value output once.
extern "C" __global__ void inkling2_gf_attn_decode_fwht4_lloyd4_f32(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k0, const unsigned char* __restrict__ k1,
    const unsigned char* __restrict__ k2, const unsigned char* __restrict__ k3,
    const unsigned char* __restrict__ k4, const unsigned char* __restrict__ k5,
    const unsigned char* __restrict__ k6, const unsigned char* __restrict__ k7,
    const unsigned char* __restrict__ v0, const unsigned char* __restrict__ v1,
    const unsigned char* __restrict__ v2, const unsigned char* __restrict__ v3,
    const unsigned char* __restrict__ v4, const unsigned char* __restrict__ v5,
    const unsigned char* __restrict__ v6, const unsigned char* __restrict__ v7,
    const float* __restrict__ bias,
    const int* __restrict__ slots,
    float* __restrict__ out,
    const float* __restrict__ signs1, const float* __restrict__ signs2,
    int row_stride, int cache_rows, int n_kv, float inv_sqrt_d)
{
    const int h = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (h >= 24 || tid >= 32) return;
    const unsigned char* ks[8] = {k0, k1, k2, k3, k4, k5, k6, k7};
    const unsigned char* vs[8] = {v0, v1, v2, v3, v4, v5, v6, v7};
    const unsigned char* kb = ks[h / 3];
    const unsigned char* vb = vs[h / 3];
    const int d0 = tid * 4;
    const float* qh = q + (size_t)h * 128;
    const float* bh = bias + (size_t)h * (size_t)n_kv;
    float qa = qh[d0];
    float qb = qh[d0 + 1];
    float qc = qh[d0 + 2];
    float qd = qh[d0 + 3];
    fwht_shfl_forward(qa, qb, qc, qd, signs1, signs2, tid);

    float m = 0.0f;
    float l = 1.0f;
    float oa = 0.0f, ob = 0.0f, oc = 0.0f, od = 0.0f;
    for (int k = 0; k < n_kv; ++k) {
        const int slot = slots[k];
        const bool valid = slot >= 0 && slot < cache_rows;
        float ka = 0.0f, kbb = 0.0f, kc = 0.0f, kd = 0.0f;
        if (valid) {
            const unsigned char* krow = kb + (size_t)slot * (size_t)row_stride;
            const float cnorm = *(const float*)krow;
            const unsigned int packed = *(const unsigned short*)(krow + 4 + tid * 2);
            ka = cnorm * TURBO_C4[packed & 15];
            kbb = cnorm * TURBO_C4[(packed >> 4) & 15];
            kc = cnorm * TURBO_C4[(packed >> 8) & 15];
            kd = cnorm * TURBO_C4[(packed >> 12) & 15];
        }
        float dot = qa * ka + qb * kbb + qc * kc + qd * kd;
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor(dot, offset);
        }
        const float score = valid ? dot * inv_sqrt_d + bh[k] : -INFINITY;
        const float m_new = fmaxf(m, score);
        const float a = expf(m - m_new);
        const float e = valid ? expf(score - m_new) : 0.0f;
        l = l * a + e;
        float va = 0.0f, vbb = 0.0f, vc = 0.0f, vd = 0.0f;
        if (valid) {
            const unsigned char* vrow = vb + (size_t)slot * (size_t)row_stride;
            const float cnorm = *(const float*)vrow;
            const unsigned int packed = *(const unsigned short*)(vrow + 4 + tid * 2);
            va = cnorm * TURBO_C4[packed & 15];
            vbb = cnorm * TURBO_C4[(packed >> 4) & 15];
            vc = cnorm * TURBO_C4[(packed >> 8) & 15];
            vd = cnorm * TURBO_C4[(packed >> 12) & 15];
        }
        oa = oa * a + e * va;
        ob = ob * a + e * vbb;
        oc = oc * a + e * vc;
        od = od * a + e * vd;
        m = m_new;
    }
    fwht_shfl_inverse(oa, ob, oc, od, signs1, signs2, tid);
    float* out_h = out + (size_t)h * 128;
    out_h[d0] = oa / l;
    out_h[d0 + 1] = ob / l;
    out_h[d0 + 2] = oc / l;
    out_h[d0 + 3] = od / l;
}

// D128 fwht3-K + lloyd3-V writer. Pairs of lanes own disjoint 3-byte groups:
// eight 3-bit codes per group, with no overlapping cross-lane byte writes.
extern "C" __global__ void inkling2_gf_kv_write_fwht3_lloyd3_batched(
    const float* __restrict__ k_conv,
    const float* __restrict__ vc,
    unsigned char* __restrict__ k0, unsigned char* __restrict__ k1,
    unsigned char* __restrict__ k2, unsigned char* __restrict__ k3,
    unsigned char* __restrict__ k4, unsigned char* __restrict__ k5,
    unsigned char* __restrict__ k6, unsigned char* __restrict__ k7,
    unsigned char* __restrict__ v0, unsigned char* __restrict__ v1,
    unsigned char* __restrict__ v2, unsigned char* __restrict__ v3,
    unsigned char* __restrict__ v4, unsigned char* __restrict__ v5,
    unsigned char* __restrict__ v6, unsigned char* __restrict__ v7,
    const float* __restrict__ signs1, const float* __restrict__ signs2,
    int wpos, int row_stride)
{
    const int h = (int)blockIdx.x;
    const int side = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    if (h >= 8 || side >= 2 || tid >= 32) return;
    unsigned char* ks[8] = {k0, k1, k2, k3, k4, k5, k6, k7};
    unsigned char* vs[8] = {v0, v1, v2, v3, v4, v5, v6, v7};
    const float* src = (side == 0 ? k_conv : vc) + (size_t)h * 128;
    unsigned char* row = (side == 0 ? ks[h] : vs[h])
        + (size_t)wpos * (size_t)row_stride;

    const int d0 = tid * 4;
    float a = src[d0];
    float b = src[d0 + 1];
    float c = src[d0 + 2];
    float d = src[d0 + 3];
    float sum = a * a + b * b + c * c + d * d;
    for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_xor(sum, offset);
    const float orig_norm = sqrtf(sum);
    const float inv_norm = orig_norm > 1e-10f ? 1.0f / orig_norm : 0.0f;
    a *= inv_norm; b *= inv_norm; c *= inv_norm; d *= inv_norm;
    fwht_shfl_forward(a, b, c, d, signs1, signs2, tid);

    const int qa = turbo_quantize_3bit(a);
    const int qb = turbo_quantize_3bit(b);
    const int qc = turbo_quantize_3bit(c);
    const int qd = turbo_quantize_3bit(d);
    float recon_sq = TURBO_C3[qa] * TURBO_C3[qa]
        + TURBO_C3[qb] * TURBO_C3[qb]
        + TURBO_C3[qc] * TURBO_C3[qc]
        + TURBO_C3[qd] * TURBO_C3[qd];
    for (int offset = 16; offset > 0; offset >>= 1) recon_sq += __shfl_xor(recon_sq, offset);
    const float recon_norm = sqrtf(recon_sq);
    const float cnorm = recon_norm > 1e-10f ? orig_norm / recon_norm : orig_norm;
    if (tid == 0) *(float*)row = cnorm;

    // Fetch both lanes before the even-lane store branch: warp shuffles in
    // divergent control flow do not have valid odd-lane source operands.
    const int qe = __shfl_xor(qa, 1);
    const int qf = __shfl_xor(qb, 1);
    const int qg = __shfl_xor(qc, 1);
    const int qh = __shfl_xor(qd, 1);
    if ((tid & 1) == 0) {
        unsigned char* out = row + 4 + (tid / 2) * 3;
        out[0] = (unsigned char)((qa & 7) | ((qb & 7) << 3) | ((qc & 7) << 6));
        out[1] = (unsigned char)(((qc >> 2) & 1) | ((qd & 7) << 1)
            | ((qe & 7) << 4) | ((qf & 7) << 7));
        out[2] = (unsigned char)(((qf >> 1) & 3) | ((qg & 7) << 2) | ((qh & 7) << 5));
    }
}

extern "C" __global__ void inkling2_gf_attn_decode_fwht3_lloyd3_f32(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k0, const unsigned char* __restrict__ k1,
    const unsigned char* __restrict__ k2, const unsigned char* __restrict__ k3,
    const unsigned char* __restrict__ k4, const unsigned char* __restrict__ k5,
    const unsigned char* __restrict__ k6, const unsigned char* __restrict__ k7,
    const unsigned char* __restrict__ v0, const unsigned char* __restrict__ v1,
    const unsigned char* __restrict__ v2, const unsigned char* __restrict__ v3,
    const unsigned char* __restrict__ v4, const unsigned char* __restrict__ v5,
    const unsigned char* __restrict__ v6, const unsigned char* __restrict__ v7,
    const float* __restrict__ bias,
    const int* __restrict__ slots,
    float* __restrict__ out,
    const float* __restrict__ signs1, const float* __restrict__ signs2,
    int row_stride, int cache_rows, int n_kv, float inv_sqrt_d)
{
    const int h = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (h >= 24 || tid >= 32) return;
    const unsigned char* ks[8] = {k0, k1, k2, k3, k4, k5, k6, k7};
    const unsigned char* vs[8] = {v0, v1, v2, v3, v4, v5, v6, v7};
    const unsigned char* kb = ks[h / 3];
    const unsigned char* vb = vs[h / 3];
    const int d0 = tid * 4;
    const float* qh = q + (size_t)h * 128;
    const float* bh = bias + (size_t)h * (size_t)n_kv;
    float qa = qh[d0];
    float qb = qh[d0 + 1];
    float qc = qh[d0 + 2];
    float qd = qh[d0 + 3];
    fwht_shfl_forward(qa, qb, qc, qd, signs1, signs2, tid);

    float m = 0.0f;
    float l = 1.0f;
    float oa = 0.0f, ob = 0.0f, oc = 0.0f, od = 0.0f;
    for (int k = 0; k < n_kv; ++k) {
        const int slot = slots[k];
        const bool valid = slot >= 0 && slot < cache_rows;
        float ka = 0.0f, kbb = 0.0f, kc = 0.0f, kd = 0.0f;
        if (valid) {
            const unsigned char* krow = kb + (size_t)slot * (size_t)row_stride;
            const float cnorm = *(const float*)krow;
            const unsigned char* payload = krow + 4;
            const int byte_at = (tid * 3) / 2;
            const int shift = (tid & 1) * 4;
            unsigned int packed = payload[byte_at];
            if (byte_at + 1 < 48) packed |= ((unsigned int)payload[byte_at + 1]) << 8;
            ka = cnorm * TURBO_C3[(packed >> shift) & 7];
            kbb = cnorm * TURBO_C3[(packed >> (shift + 3)) & 7];
            kc = cnorm * TURBO_C3[(packed >> (shift + 6)) & 7];
            kd = cnorm * TURBO_C3[(packed >> (shift + 9)) & 7];
        }
        float dot = qa * ka + qb * kbb + qc * kc + qd * kd;
        for (int offset = 16; offset > 0; offset >>= 1) dot += __shfl_xor(dot, offset);
        const float score = valid ? dot * inv_sqrt_d + bh[k] : -INFINITY;
        const float m_new = fmaxf(m, score);
        const float a = expf(m - m_new);
        const float e = valid ? expf(score - m_new) : 0.0f;
        l = l * a + e;
        float va = 0.0f, vbb = 0.0f, vc = 0.0f, vd = 0.0f;
        if (valid) {
            const unsigned char* vrow = vb + (size_t)slot * (size_t)row_stride;
            const float cnorm = *(const float*)vrow;
            const unsigned char* payload = vrow + 4;
            const int byte_at = (tid * 3) / 2;
            const int shift = (tid & 1) * 4;
            unsigned int packed = payload[byte_at];
            if (byte_at + 1 < 48) packed |= ((unsigned int)payload[byte_at + 1]) << 8;
            va = cnorm * TURBO_C3[(packed >> shift) & 7];
            vbb = cnorm * TURBO_C3[(packed >> (shift + 3)) & 7];
            vc = cnorm * TURBO_C3[(packed >> (shift + 6)) & 7];
            vd = cnorm * TURBO_C3[(packed >> (shift + 9)) & 7];
        }
        oa = oa * a + e * va;
        ob = ob * a + e * vbb;
        oc = oc * a + e * vc;
        od = od * a + e * vd;
        m = m_new;
    }
    fwht_shfl_inverse(oa, ob, oc, od, signs1, signs2, tid);
    float* out_h = out + (size_t)h * 128;
    out_h[d0] = oa / l;
    out_h[d0 + 1] = ob / l;
    out_h[d0 + 2] = oc / l;
    out_h[d0 + 3] = od / l;
}

// D128 fwht2-K + lloyd2-V writer. Each lane owns one disjoint packed byte.
extern "C" __global__ void inkling2_gf_kv_write_fwht2_lloyd2_batched(
    const float* __restrict__ k_conv,
    const float* __restrict__ vc,
    unsigned char* __restrict__ k0, unsigned char* __restrict__ k1,
    unsigned char* __restrict__ k2, unsigned char* __restrict__ k3,
    unsigned char* __restrict__ k4, unsigned char* __restrict__ k5,
    unsigned char* __restrict__ k6, unsigned char* __restrict__ k7,
    unsigned char* __restrict__ v0, unsigned char* __restrict__ v1,
    unsigned char* __restrict__ v2, unsigned char* __restrict__ v3,
    unsigned char* __restrict__ v4, unsigned char* __restrict__ v5,
    unsigned char* __restrict__ v6, unsigned char* __restrict__ v7,
    const float* __restrict__ signs1, const float* __restrict__ signs2,
    int wpos, int row_stride)
{
    const int h = (int)blockIdx.x;
    const int side = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    if (h >= 8 || side >= 2 || tid >= 32) return;
    unsigned char* ks[8] = {k0, k1, k2, k3, k4, k5, k6, k7};
    unsigned char* vs[8] = {v0, v1, v2, v3, v4, v5, v6, v7};
    const float* src = (side == 0 ? k_conv : vc) + (size_t)h * 128;
    unsigned char* row = (side == 0 ? ks[h] : vs[h])
        + (size_t)wpos * (size_t)row_stride;

    const int d0 = tid * 4;
    float a = src[d0];
    float b = src[d0 + 1];
    float c = src[d0 + 2];
    float d = src[d0 + 3];
    float sum = a * a + b * b + c * c + d * d;
    for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_xor(sum, offset);
    const float orig_norm = sqrtf(sum);
    const float inv_norm = orig_norm > 1e-10f ? 1.0f / orig_norm : 0.0f;
    a *= inv_norm; b *= inv_norm; c *= inv_norm; d *= inv_norm;
    fwht_shfl_forward(a, b, c, d, signs1, signs2, tid);

    const int qa = turbo_quantize_2bit(a);
    const int qb = turbo_quantize_2bit(b);
    const int qc = turbo_quantize_2bit(c);
    const int qd = turbo_quantize_2bit(d);
    float recon_sq = TURBO_C2[qa] * TURBO_C2[qa]
        + TURBO_C2[qb] * TURBO_C2[qb]
        + TURBO_C2[qc] * TURBO_C2[qc]
        + TURBO_C2[qd] * TURBO_C2[qd];
    for (int offset = 16; offset > 0; offset >>= 1) recon_sq += __shfl_xor(recon_sq, offset);
    const float recon_norm = sqrtf(recon_sq);
    const float cnorm = recon_norm > 1e-10f ? orig_norm / recon_norm : orig_norm;
    if (tid == 0) *(float*)row = cnorm;
    row[4 + tid] = (unsigned char)((qa & 3) | ((qb & 3) << 2)
        | ((qc & 3) << 4) | ((qd & 3) << 6));
}

extern "C" __global__ void inkling2_gf_attn_decode_fwht2_lloyd2_f32(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k0, const unsigned char* __restrict__ k1,
    const unsigned char* __restrict__ k2, const unsigned char* __restrict__ k3,
    const unsigned char* __restrict__ k4, const unsigned char* __restrict__ k5,
    const unsigned char* __restrict__ k6, const unsigned char* __restrict__ k7,
    const unsigned char* __restrict__ v0, const unsigned char* __restrict__ v1,
    const unsigned char* __restrict__ v2, const unsigned char* __restrict__ v3,
    const unsigned char* __restrict__ v4, const unsigned char* __restrict__ v5,
    const unsigned char* __restrict__ v6, const unsigned char* __restrict__ v7,
    const float* __restrict__ bias,
    const int* __restrict__ slots,
    float* __restrict__ out,
    const float* __restrict__ signs1, const float* __restrict__ signs2,
    int row_stride, int cache_rows, int n_kv, float inv_sqrt_d)
{
    const int h = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (h >= 24 || tid >= 32) return;
    const unsigned char* ks[8] = {k0, k1, k2, k3, k4, k5, k6, k7};
    const unsigned char* vs[8] = {v0, v1, v2, v3, v4, v5, v6, v7};
    const unsigned char* kb = ks[h / 3];
    const unsigned char* vb = vs[h / 3];
    const int d0 = tid * 4;
    const float* qh = q + (size_t)h * 128;
    const float* bh = bias + (size_t)h * (size_t)n_kv;
    float qa = qh[d0];
    float qb = qh[d0 + 1];
    float qc = qh[d0 + 2];
    float qd = qh[d0 + 3];
    fwht_shfl_forward(qa, qb, qc, qd, signs1, signs2, tid);

    float m = 0.0f;
    float l = 1.0f;
    float oa = 0.0f, ob = 0.0f, oc = 0.0f, od = 0.0f;
    for (int k = 0; k < n_kv; ++k) {
        const int slot = slots[k];
        const bool valid = slot >= 0 && slot < cache_rows;
        float ka = 0.0f, kbb = 0.0f, kc = 0.0f, kd = 0.0f;
        if (valid) {
            const unsigned char* krow = kb + (size_t)slot * (size_t)row_stride;
            const float cnorm = *(const float*)krow;
            const unsigned int packed = krow[4 + tid];
            ka = cnorm * TURBO_C2[packed & 3];
            kbb = cnorm * TURBO_C2[(packed >> 2) & 3];
            kc = cnorm * TURBO_C2[(packed >> 4) & 3];
            kd = cnorm * TURBO_C2[(packed >> 6) & 3];
        }
        float dot = qa * ka + qb * kbb + qc * kc + qd * kd;
        for (int offset = 16; offset > 0; offset >>= 1) dot += __shfl_xor(dot, offset);
        const float score = valid ? dot * inv_sqrt_d + bh[k] : -INFINITY;
        const float m_new = fmaxf(m, score);
        const float a = expf(m - m_new);
        const float e = valid ? expf(score - m_new) : 0.0f;
        l = l * a + e;
        float va = 0.0f, vbb = 0.0f, vc = 0.0f, vd = 0.0f;
        if (valid) {
            const unsigned char* vrow = vb + (size_t)slot * (size_t)row_stride;
            const float cnorm = *(const float*)vrow;
            const unsigned int packed = vrow[4 + tid];
            va = cnorm * TURBO_C2[packed & 3];
            vbb = cnorm * TURBO_C2[(packed >> 2) & 3];
            vc = cnorm * TURBO_C2[(packed >> 4) & 3];
            vd = cnorm * TURBO_C2[(packed >> 6) & 3];
        }
        oa = oa * a + e * va;
        ob = ob * a + e * vbb;
        oc = oc * a + e * vc;
        od = od * a + e * vd;
        m = m_new;
    }
    fwht_shfl_inverse(oa, ob, oc, od, signs1, signs2, tid);
    float* out_h = out + (size_t)h * 128;
    out_h[d0] = oa / l;
    out_h[d0 + 1] = ob / l;
    out_h[d0 + 2] = oc / l;
    out_h[d0 + 3] = od / l;
}
"#
);

pub(crate) fn ensure_kernels(gpu: &mut Gpu) -> Result<(), String> {
    gpu.ensure_kernel_public(
        INKLING2_GF_MODULE,
        INKLING2_GF_HIP_SRC,
        "inkling2_gf_conv_f32",
    )
    .map_err(|e| format!("inkling2 gpu fwd: conv kernel: {e:?}"))?;
    gpu.ensure_kernel_public(
        INKLING2_GF_MODULE,
        INKLING2_GF_HIP_SRC,
        "inkling2_gf_attn_decode_f32",
    )
    .map_err(|e| format!("inkling2 gpu fwd: attn kernel: {e:?}"))?;
    Ok(())
}

pub(crate) fn ensure_q8_kernels(gpu: &mut Gpu) -> Result<(), String> {
    gpu.ensure_kernel_public(
        INKLING2_GF_MODULE,
        INKLING2_GF_HIP_SRC,
        "inkling2_gf_kv_write_q8_batched",
    )
    .map_err(|e| format!("inkling2 gpu fwd: q8 kv write kernel: {e:?}"))?;
    gpu.ensure_kernel_public(
        INKLING2_GF_MODULE,
        INKLING2_GF_HIP_SRC,
        "inkling2_gf_attn_decode_q8_f32",
    )
    .map_err(|e| format!("inkling2 gpu fwd: q8 attn kernel: {e:?}"))?;
    Ok(())
}

pub(crate) fn ensure_q4_kernels(gpu: &mut Gpu) -> Result<(), String> {
    gpu.ensure_kernel_public(
        INKLING2_GF_MODULE,
        INKLING2_GF_HIP_SRC,
        "inkling2_gf_kv_write_q4_batched",
    )
    .map_err(|e| format!("inkling2 gpu fwd: q4 kv write kernel: {e:?}"))?;
    gpu.ensure_kernel_public(
        INKLING2_GF_MODULE,
        INKLING2_GF_HIP_SRC,
        "inkling2_gf_attn_decode_q4_f32",
    )
    .map_err(|e| format!("inkling2 gpu fwd: q4 attn kernel: {e:?}"))?;
    Ok(())
}

pub(crate) fn ensure_fwht4_lloyd4_kernels(gpu: &mut Gpu) -> Result<(), String> {
    for sym in [
        "inkling2_gf_kv_write_fwht4_lloyd4_batched",
        "inkling2_gf_attn_decode_fwht4_lloyd4_f32",
        "inkling2_gf_fwht_q_preconvert_f32",
        "inkling2_gf_fwht_o_postinvert_f32",
    ] {
        gpu.ensure_kernel_public(INKLING2_GF_MODULE, INKLING2_GF_HIP_SRC, sym)
            .map_err(|e| format!("inkling2 gpu fwd: fwht4/lloyd4 kernel {sym}: {e:?}"))?;
    }
    Ok(())
}

fn ensure_fwht3_lloyd3_kernels(gpu: &mut Gpu) -> Result<(), String> {
    gpu.ensure_kernel_public(
        INKLING2_GF_MODULE,
        INKLING2_GF_HIP_SRC,
        "inkling2_gf_kv_write_fwht3_lloyd3_batched",
    )
    .map_err(|e| format!("inkling2 gpu fwd: fwht3/lloyd3 kv write kernel: {e:?}"))?;
    gpu.ensure_kernel_public(
        INKLING2_GF_MODULE,
        INKLING2_GF_HIP_SRC,
        "inkling2_gf_attn_decode_fwht3_lloyd3_f32",
    )
    .map_err(|e| format!("inkling2 gpu fwd: fwht3/lloyd3 attn kernel: {e:?}"))?;
    Ok(())
}

fn ensure_fwht2_lloyd2_kernels(gpu: &mut Gpu) -> Result<(), String> {
    gpu.ensure_kernel_public(
        INKLING2_GF_MODULE,
        INKLING2_GF_HIP_SRC,
        "inkling2_gf_kv_write_fwht2_lloyd2_batched",
    )
    .map_err(|e| format!("inkling2 gpu fwd: fwht2/lloyd2 kv write kernel: {e:?}"))?;
    gpu.ensure_kernel_public(
        INKLING2_GF_MODULE,
        INKLING2_GF_HIP_SRC,
        "inkling2_gf_attn_decode_fwht2_lloyd2_f32",
    )
    .map_err(|e| format!("inkling2 gpu fwd: fwht2/lloyd2 attn kernel: {e:?}"))?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn launch_conv(
    gpu: &mut Gpu,
    cur: &GpuTensor,
    static_w: &GpuTensor,
    dyn_w: Option<&GpuTensor>,
    state: &GpuTensor,
    out: &GpuTensor,
    col_off: usize,
    channels: usize,
    dyn_heads: usize,
    head_dim: usize,
    inv_scale: f32,
) -> Result<(), String> {
    let null: *mut c_void = std::ptr::null_mut();
    let mut blob = KernargBlob::new();
    blob.push_ptr(cur.buf.as_ptr());
    blob.push_ptr(static_w.buf.as_ptr());
    blob.push_ptr(dyn_w.map(|t| t.buf.as_ptr()).unwrap_or(null));
    blob.push_ptr(state.buf.as_ptr());
    blob.push_ptr(out.buf.as_ptr());
    blob.push_i32(INKLING2_CONV_WIDTH as i32);
    blob.push_i32(col_off as i32);
    blob.push_i32(channels as i32);
    blob.push_i32(dyn_heads as i32);
    blob.push_i32(head_dim as i32);
    blob.push_f32(inv_scale);
    blob.pad_to(16);
    let grid = [(channels as u32).div_ceil(256), 1, 1];
    gpu.launch_kernel_blob(
        "inkling2_gf_conv_f32",
        grid,
        [256, 1, 1],
        0,
        blob.as_mut_slice(),
    )
    .map_err(|e| format!("inkling2 gpu fwd: conv launch: {e:?}"))
}

#[allow(clippy::too_many_arguments)]
fn launch_kv_write_q8(
    gpu: &mut Gpu,
    k_conv: &GpuTensor,
    vc: &GpuTensor,
    k_cache: &[GpuTensor],
    v_cache: &[GpuTensor],
    row_base: usize,
    rows: usize,
    row_bytes: usize,
) -> Result<(), String> {
    if k_cache.len() != 8 || v_cache.len() != 8 {
        return Err("inkling2 gpu fwd: q8 kv write needs 8 K and 8 V planes".into());
    }
    if row_bytes != 136 || rows == 0 {
        return Err(format!(
            "inkling2 gpu fwd: q8 row stride must be 136 and rows > 0, got {row_bytes}/{rows}"
        ));
    }
    let src_bytes = rows
        .checked_mul(8 * 128 * 4)
        .ok_or("inkling2 gpu fwd: q8 source extent overflows")?;
    if k_conv.dtype != DType::F32
        || vc.dtype != DType::F32
        || k_conv.byte_size() < src_bytes
        || vc.byte_size() < src_bytes
        || k_conv.buf.size() < src_bytes
        || vc.buf.size() < src_bytes
    {
        return Err("inkling2 gpu fwd: q8 kv source bank must be F32 [rows,8,128]".into());
    }
    let end = row_base
        .checked_add(rows)
        .and_then(|v| v.checked_mul(row_bytes));
    if i32::try_from(row_base).is_err()
        || i32::try_from(rows).is_err()
        || end.is_none_or(|v| {
            k_cache.iter().chain(v_cache.iter()).any(|t| {
                t.dtype != DType::Q8_0
                    || t.byte_size() < v
                    || t.byte_size() % row_bytes != 0
                    || t.buf.size() < v
            })
        })
    {
        return Err("inkling2 gpu fwd: q8 plane extent or row range is invalid".into());
    }
    let mut blob = KernargBlob::new();
    blob.push_ptr(k_conv.buf.as_ptr());
    blob.push_ptr(vc.buf.as_ptr());
    for t in k_cache {
        blob.push_ptr(t.buf.as_ptr());
    }
    for t in v_cache {
        blob.push_ptr(t.buf.as_ptr());
    }
    blob.push_i32(row_base as i32);
    blob.push_i32(rows as i32);
    blob.push_i32(row_bytes as i32);
    blob.pad_to(16);
    gpu.launch_kernel_blob(
        "inkling2_gf_kv_write_q8_batched",
        [8, 2, rows as u32],
        [128, 1, 1],
        128 * 4,
        blob.as_mut_slice(),
    )
    .map_err(|e| format!("inkling2 gpu fwd: q8 kv write launch: {e:?}"))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_kv_write_q8_batched(
    gpu: &mut Gpu,
    k_conv: &GpuTensor,
    vc: &GpuTensor,
    k_cache: &[GpuTensor],
    v_cache: &[GpuTensor],
    wpos: usize,
    row_bytes: usize,
) -> Result<(), String> {
    launch_kv_write_q8(gpu, k_conv, vc, k_cache, v_cache, wpos, 1, row_bytes)
}

/// Quantize all rows of a blocked prefill into head-major Q8 staging planes.
pub(crate) fn launch_kv_write_q8_rows(
    gpu: &mut Gpu,
    k_conv: &GpuTensor,
    vc: &GpuTensor,
    k_stage: &[GpuTensor],
    v_stage: &[GpuTensor],
    rows: usize,
    row_bytes: usize,
) -> Result<(), String> {
    launch_kv_write_q8(gpu, k_conv, vc, k_stage, v_stage, 0, rows, row_bytes)
}

#[allow(clippy::too_many_arguments)]
fn launch_kv_write_q4(
    gpu: &mut Gpu,
    k_conv: &GpuTensor,
    vc: &GpuTensor,
    k_cache: &[GpuTensor],
    v_cache: &[GpuTensor],
    row_base: usize,
    rows: usize,
    row_bytes: usize,
) -> Result<(), String> {
    if k_cache.len() != 8 || v_cache.len() != 8 {
        return Err("inkling2 gpu fwd: q4 kv write needs 8 K and 8 V planes".into());
    }
    if row_bytes != 72 || rows == 0 {
        return Err(format!(
            "inkling2 gpu fwd: q4 row stride must be 72 and rows > 0, got {row_bytes}/{rows}"
        ));
    }
    let src_bytes = rows
        .checked_mul(8 * 128 * 4)
        .ok_or("inkling2 gpu fwd: q4 source extent overflows")?;
    if k_conv.dtype != DType::F32
        || vc.dtype != DType::F32
        || k_conv.byte_size() < src_bytes
        || vc.byte_size() < src_bytes
        || k_conv.buf.size() < src_bytes
        || vc.buf.size() < src_bytes
    {
        return Err("inkling2 gpu fwd: q4 kv source bank must be F32 [rows,8,128]".into());
    }
    let end = row_base
        .checked_add(rows)
        .and_then(|v| v.checked_mul(row_bytes));
    if i32::try_from(row_base).is_err()
        || i32::try_from(rows).is_err()
        || end.is_none_or(|v| {
            k_cache.iter().chain(v_cache.iter()).any(|t| {
                t.dtype != DType::Raw
                    || t.byte_size() < v
                    || t.byte_size() % row_bytes != 0
                    || t.buf.size() < v
            })
        })
    {
        return Err("inkling2 gpu fwd: q4 plane extent or row range is invalid".into());
    }
    let mut blob = KernargBlob::new();
    blob.push_ptr(k_conv.buf.as_ptr());
    blob.push_ptr(vc.buf.as_ptr());
    for t in k_cache {
        blob.push_ptr(t.buf.as_ptr());
    }
    for t in v_cache {
        blob.push_ptr(t.buf.as_ptr());
    }
    blob.push_i32(row_base as i32);
    blob.push_i32(rows as i32);
    blob.push_i32(row_bytes as i32);
    blob.pad_to(16);
    gpu.launch_kernel_blob(
        "inkling2_gf_kv_write_q4_batched",
        [8, 2, rows as u32],
        [32, 1, 1],
        0,
        blob.as_mut_slice(),
    )
    .map_err(|e| format!("inkling2 gpu fwd: q4 kv write launch: {e:?}"))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_kv_write_q4_batched(
    gpu: &mut Gpu,
    k_conv: &GpuTensor,
    vc: &GpuTensor,
    k_cache: &[GpuTensor],
    v_cache: &[GpuTensor],
    wpos: usize,
    row_bytes: usize,
) -> Result<(), String> {
    launch_kv_write_q4(gpu, k_conv, vc, k_cache, v_cache, wpos, 1, row_bytes)
}

/// Quantize all rows of a blocked prefill into head-major Q4 staging planes.
pub(crate) fn launch_kv_write_q4_rows(
    gpu: &mut Gpu,
    k_conv: &GpuTensor,
    vc: &GpuTensor,
    k_stage: &[GpuTensor],
    v_stage: &[GpuTensor],
    rows: usize,
    row_bytes: usize,
) -> Result<(), String> {
    launch_kv_write_q4(gpu, k_conv, vc, k_stage, v_stage, 0, rows, row_bytes)
}

/// One-row packed KV write, dispatched by the load's encoding (blocked
/// prefill and row-exact attention share it).
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_kv_write_packed_batched(
    gpu: &mut Gpu,
    kv_mode: Inkling2KvMode,
    k_conv: &GpuTensor,
    vc: &GpuTensor,
    k_cache: &[GpuTensor],
    v_cache: &[GpuTensor],
    wpos: usize,
    row_bytes: usize,
) -> Result<(), String> {
    match kv_mode {
        Inkling2KvMode::Q8 => {
            launch_kv_write_q8_batched(gpu, k_conv, vc, k_cache, v_cache, wpos, row_bytes)
        }
        Inkling2KvMode::Q4 => {
            launch_kv_write_q4_batched(gpu, k_conv, vc, k_cache, v_cache, wpos, row_bytes)
        }
        Inkling2KvMode::Fwht4Lloyd4 => {
            launch_kv_write_fwht4_lloyd4_batched(gpu, k_conv, vc, k_cache, v_cache, wpos, row_bytes)
        }
        other => Err(format!(
            "inkling2 gpu fwd: no packed one-row kv writer for {}",
            other.name()
        )),
    }
}

/// Multi-row packed KV write into head-major staging planes, dispatched by
/// the load's encoding.
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_kv_write_packed_rows(
    gpu: &mut Gpu,
    kv_mode: Inkling2KvMode,
    k_conv: &GpuTensor,
    vc: &GpuTensor,
    k_stage: &[GpuTensor],
    v_stage: &[GpuTensor],
    rows: usize,
    row_bytes: usize,
) -> Result<(), String> {
    match kv_mode {
        Inkling2KvMode::Q8 => {
            launch_kv_write_q8_rows(gpu, k_conv, vc, k_stage, v_stage, rows, row_bytes)
        }
        Inkling2KvMode::Q4 => {
            launch_kv_write_q4_rows(gpu, k_conv, vc, k_stage, v_stage, rows, row_bytes)
        }
        Inkling2KvMode::Fwht4Lloyd4 => {
            launch_kv_write_fwht4_lloyd4_rows(gpu, k_conv, vc, k_stage, v_stage, rows, row_bytes)
        }
        other => Err(format!(
            "inkling2 gpu fwd: no packed multi-row kv writer for {}",
            other.name()
        )),
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_kv_write_fwht4_lloyd4(
    gpu: &mut Gpu,
    k_conv: &GpuTensor,
    vc: &GpuTensor,
    k_cache: &[GpuTensor],
    v_cache: &[GpuTensor],
    row_base: usize,
    rows: usize,
    row_bytes: usize,
) -> Result<(), String> {
    if k_cache.len() != 8 || v_cache.len() != 8 {
        return Err("inkling2 gpu fwd: fwht4/lloyd4 kv write needs 8 K and 8 V planes".into());
    }
    if row_bytes != 68 || rows == 0 {
        return Err(format!(
            "inkling2 gpu fwd: fwht4/lloyd4 row stride must be 68 and rows > 0, got {row_bytes}/{rows}"
        ));
    }
    let src_bytes = rows
        .checked_mul(8 * 128 * 4)
        .ok_or("inkling2 gpu fwd: fwht4/lloyd4 source extent overflows")?;
    if k_conv.dtype != DType::F32
        || vc.dtype != DType::F32
        || k_conv.byte_size() < src_bytes
        || vc.byte_size() < src_bytes
        || k_conv.buf.size() < src_bytes
        || vc.buf.size() < src_bytes
    {
        return Err("inkling2 gpu fwd: fwht4/lloyd4 source bank must be F32 [rows,8,128]".into());
    }
    let end = row_base
        .checked_add(rows)
        .and_then(|v| v.checked_mul(row_bytes));
    if i32::try_from(row_base).is_err()
        || i32::try_from(rows).is_err()
        || end.is_none_or(|v| {
            k_cache.iter().chain(v_cache.iter()).any(|t| {
                t.dtype != DType::Raw
                    || t.byte_size() < v
                    || t.byte_size() % row_bytes != 0
                    || t.buf.size() < v
            })
        })
    {
        return Err("inkling2 gpu fwd: fwht4/lloyd4 plane extent or row range is invalid".into());
    }
    let (signs1, signs2) = mq_signs_ptrs(gpu)?;
    let mut blob = KernargBlob::new();
    blob.push_ptr(k_conv.buf.as_ptr());
    blob.push_ptr(vc.buf.as_ptr());
    for t in k_cache {
        blob.push_ptr(t.buf.as_ptr());
    }
    for t in v_cache {
        blob.push_ptr(t.buf.as_ptr());
    }
    blob.push_ptr(signs1);
    blob.push_ptr(signs2);
    blob.push_i32(row_base as i32);
    blob.push_i32(rows as i32);
    blob.push_i32(row_bytes as i32);
    blob.pad_to(16);
    gpu.launch_kernel_blob(
        "inkling2_gf_kv_write_fwht4_lloyd4_batched",
        [8, 2, rows as u32],
        [32, 1, 1],
        0,
        blob.as_mut_slice(),
    )
    .map_err(|e| format!("inkling2 gpu fwd: fwht4/lloyd4 kv write launch: {e:?}"))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_kv_write_fwht4_lloyd4_batched(
    gpu: &mut Gpu,
    k_conv: &GpuTensor,
    vc: &GpuTensor,
    k_cache: &[GpuTensor],
    v_cache: &[GpuTensor],
    wpos: usize,
    row_bytes: usize,
) -> Result<(), String> {
    launch_kv_write_fwht4_lloyd4(gpu, k_conv, vc, k_cache, v_cache, wpos, 1, row_bytes)
}

/// Quantize all rows of a blocked prefill into head-major fwht4/lloyd4
/// staging planes.
pub(crate) fn launch_kv_write_fwht4_lloyd4_rows(
    gpu: &mut Gpu,
    k_conv: &GpuTensor,
    vc: &GpuTensor,
    k_stage: &[GpuTensor],
    v_stage: &[GpuTensor],
    rows: usize,
    row_bytes: usize,
) -> Result<(), String> {
    launch_kv_write_fwht4_lloyd4(gpu, k_conv, vc, k_stage, v_stage, 0, rows, row_bytes)
}

/// In-place D128 rotation of a `[rows, 24, 128]` F32 visit buffer (the
/// blocked fwht4 FA2's Q pre-convert / O post-invert): one wave32 per
/// (row, head), lane owns four dims, same stream as the attention launch.
fn launch_fwht_rot(
    gpu: &mut Gpu,
    sym: &str,
    io: &GpuTensor,
    rows: usize,
    what: &str,
) -> Result<(), String> {
    let want = rows
        .checked_mul(24 * 128 * 4)
        .ok_or_else(|| format!("inkling2 gpu fwd: {what} extent overflows"))?;
    if rows == 0 || i32::try_from(rows).is_err() {
        return Err(format!(
            "inkling2 gpu fwd: {what} needs 1..=i32::MAX rows, got {rows}"
        ));
    }
    if io.dtype != DType::F32 || io.byte_size() < want || io.buf.size() < want {
        return Err(format!(
            "inkling2 gpu fwd: {what} buffer must be F32 [rows,24,128]"
        ));
    }
    let (signs1, signs2) = mq_signs_ptrs(gpu)?;
    let mut blob = KernargBlob::new();
    blob.push_ptr(io.buf.as_ptr());
    blob.push_ptr(signs1);
    blob.push_ptr(signs2);
    blob.push_i32(rows as i32);
    blob.pad_to(16);
    gpu.launch_kernel_blob(
        sym,
        [rows as u32, 24, 1],
        [32, 1, 1],
        0,
        blob.as_mut_slice(),
    )
    .map_err(|e| format!("inkling2 gpu fwd: {what} launch: {e:?}"))
}

/// Rotate Q into FWHT space before the blocked fwht4 FA2.
pub(crate) fn launch_fwht_q_preconvert(
    gpu: &mut Gpu,
    q: &GpuTensor,
    rows: usize,
) -> Result<(), String> {
    launch_fwht_rot(
        gpu,
        "inkling2_gf_fwht_q_preconvert_f32",
        q,
        rows,
        "fwht q preconvert",
    )
}

/// Inverse-rotate the blocked fwht4 FA2's rotated-space output.
pub(crate) fn launch_fwht_o_postinvert(
    gpu: &mut Gpu,
    out: &GpuTensor,
    rows: usize,
) -> Result<(), String> {
    launch_fwht_rot(
        gpu,
        "inkling2_gf_fwht_o_postinvert_f32",
        out,
        rows,
        "fwht o postinvert",
    )
}

#[allow(clippy::too_many_arguments)]
fn launch_kv_write_fwht_lloyd_batched(
    gpu: &mut Gpu,
    k_conv: &GpuTensor,
    vc: &GpuTensor,
    k_cache: &[GpuTensor],
    v_cache: &[GpuTensor],
    wpos: usize,
    row_bytes: usize,
    bits: usize,
) -> Result<(), String> {
    let (expected_bytes, kernel) = match bits {
        3 => (52, "inkling2_gf_kv_write_fwht3_lloyd3_batched"),
        2 => (36, "inkling2_gf_kv_write_fwht2_lloyd2_batched"),
        _ => {
            return Err(format!(
                "inkling2 gpu fwd: unsupported fwht{bits}/lloyd{bits} writer"
            ));
        }
    };
    let label = format!("fwht{bits}/lloyd{bits}");
    if k_cache.len() != 8 || v_cache.len() != 8 {
        return Err(format!(
            "inkling2 gpu fwd: {label} kv write needs 8 K and 8 V caches"
        ));
    }
    if row_bytes != expected_bytes {
        return Err(format!(
            "inkling2 gpu fwd: {label} row stride must be {expected_bytes}, got {row_bytes}"
        ));
    }
    let src_bytes = 8 * 128 * 4;
    if k_conv.dtype != DType::F32
        || vc.dtype != DType::F32
        || k_conv.buf.size() < src_bytes
        || vc.buf.size() < src_bytes
    {
        return Err(format!(
            "inkling2 gpu fwd: {label} source bank must be F32 [8,128]"
        ));
    }
    let end = wpos
        .checked_mul(row_bytes)
        .and_then(|v| v.checked_add(row_bytes));
    if i32::try_from(wpos).is_err()
        || end.is_none_or(|v| {
            k_cache.iter().chain(v_cache.iter()).any(|t| {
                t.dtype != DType::Raw
                    || t.byte_size() < v
                    || t.byte_size() % row_bytes != 0
                    || t.buf.size() < v
            })
        })
    {
        return Err(format!(
            "inkling2 gpu fwd: {label} cache extent or wpos is invalid"
        ));
    }
    let (signs1, signs2) = mq_signs_ptrs(gpu)?;
    let mut blob = KernargBlob::new();
    blob.push_ptr(k_conv.buf.as_ptr());
    blob.push_ptr(vc.buf.as_ptr());
    for t in k_cache {
        blob.push_ptr(t.buf.as_ptr());
    }
    for t in v_cache {
        blob.push_ptr(t.buf.as_ptr());
    }
    blob.push_ptr(signs1);
    blob.push_ptr(signs2);
    blob.push_i32(wpos as i32);
    blob.push_i32(row_bytes as i32);
    blob.pad_to(16);
    gpu.launch_kernel_blob(kernel, [8, 2, 1], [32, 1, 1], 0, blob.as_mut_slice())
        .map_err(|e| format!("inkling2 gpu fwd: {label} kv write launch: {e:?}"))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_attn(
    gpu: &mut Gpu,
    q: &GpuTensor,
    k_cache: &[GpuTensor],
    v_cache: &[GpuTensor],
    bias: &GpuTensor,
    slots: &GpuTensor,
    out: &GpuTensor,
    n_kv: usize,
    n_head: usize,
    head_dim: usize,
    kv_mode: Inkling2KvMode,
) -> Result<(), String> {
    if k_cache.len() != 8 || v_cache.len() != 8 {
        return Err("inkling2 gpu fwd: need exactly 8 K and 8 V caches".to_string());
    }
    if head_dim != 128 {
        return Err("inkling2 gpu fwd: attn kernel is head_dim=128".to_string());
    }
    let row_bytes = kv_mode.kv_row_bytes(head_dim);
    if kv_mode != Inkling2KvMode::F16
        && k_cache.iter().chain(v_cache.iter()).any(|t| {
            t.dtype != kv_mode.dtype()
                || t.byte_size() < row_bytes
                || t.byte_size() % row_bytes != 0
                || t.buf.size() < t.byte_size()
        })
    {
        return Err("inkling2 gpu fwd: packed cache rows have invalid dtype or extent".into());
    }
    let mut blob = KernargBlob::new();
    blob.push_ptr(q.buf.as_ptr());
    for t in k_cache {
        blob.push_ptr(t.buf.as_ptr());
    }
    for t in v_cache {
        blob.push_ptr(t.buf.as_ptr());
    }
    blob.push_ptr(bias.buf.as_ptr());
    blob.push_ptr(slots.buf.as_ptr());
    blob.push_ptr(out.buf.as_ptr());
    let (func, block, shared) = match kv_mode {
        Inkling2KvMode::F16 => ("inkling2_gf_attn_decode_f32", 128, 128 * 4),
        Inkling2KvMode::Q8 => {
            let cache_rows = packed_cache_rows(k_cache, v_cache, row_bytes)
                .ok_or("inkling2 gpu fwd: q8 cache row capacity is unavailable")?;
            let cache_rows = i32::try_from(cache_rows)
                .map_err(|_| "inkling2 gpu fwd: q8 cache row capacity exceeds i32".to_string())?;
            blob.push_i32(row_bytes as i32);
            blob.push_i32(cache_rows);
            ("inkling2_gf_attn_decode_q8_f32", 128, 128 * 4)
        }
        Inkling2KvMode::Q4 => {
            let cache_rows = packed_cache_rows(k_cache, v_cache, row_bytes)
                .ok_or("inkling2 gpu fwd: q4 cache row capacity is unavailable")?;
            let cache_rows = i32::try_from(cache_rows)
                .map_err(|_| "inkling2 gpu fwd: q4 cache row capacity exceeds i32".to_string())?;
            blob.push_i32(row_bytes as i32);
            blob.push_i32(cache_rows);
            ("inkling2_gf_attn_decode_q4_f32", 128, 128 * 4)
        }
        Inkling2KvMode::Fwht4Lloyd4 => {
            if row_bytes != 68 {
                return Err(
                    "inkling2 gpu fwd: fwht4/lloyd4 attention requires 68-byte rows".into(),
                );
            }
            let cache_rows = packed_cache_rows(k_cache, v_cache, row_bytes)
                .ok_or("inkling2 gpu fwd: fwht4/lloyd4 cache row capacity is unavailable")?;
            let cache_rows = i32::try_from(cache_rows).map_err(|_| {
                "inkling2 gpu fwd: fwht4/lloyd4 cache row capacity exceeds i32".to_string()
            })?;
            let (signs1, signs2) = mq_signs_ptrs(gpu)?;
            blob.push_ptr(signs1);
            blob.push_ptr(signs2);
            blob.push_i32(row_bytes as i32);
            blob.push_i32(cache_rows);
            ("inkling2_gf_attn_decode_fwht4_lloyd4_f32", 32, 0)
        }
        Inkling2KvMode::Fwht3Lloyd3 => {
            if row_bytes != 52 {
                return Err(
                    "inkling2 gpu fwd: fwht3/lloyd3 attention requires 52-byte rows".into(),
                );
            }
            let cache_rows = packed_cache_rows(k_cache, v_cache, row_bytes)
                .ok_or("inkling2 gpu fwd: fwht3/lloyd3 cache row capacity is unavailable")?;
            let cache_rows = i32::try_from(cache_rows).map_err(|_| {
                "inkling2 gpu fwd: fwht3/lloyd3 cache row capacity exceeds i32".to_string()
            })?;
            let (signs1, signs2) = mq_signs_ptrs(gpu)?;
            blob.push_ptr(signs1);
            blob.push_ptr(signs2);
            blob.push_i32(row_bytes as i32);
            blob.push_i32(cache_rows);
            ("inkling2_gf_attn_decode_fwht3_lloyd3_f32", 32, 0)
        }
        Inkling2KvMode::Fwht2Lloyd2 => {
            if row_bytes != 36 {
                return Err(
                    "inkling2 gpu fwd: fwht2/lloyd2 attention requires 36-byte rows".into(),
                );
            }
            let cache_rows = packed_cache_rows(k_cache, v_cache, row_bytes)
                .ok_or("inkling2 gpu fwd: fwht2/lloyd2 cache row capacity is unavailable")?;
            let cache_rows = i32::try_from(cache_rows).map_err(|_| {
                "inkling2 gpu fwd: fwht2/lloyd2 cache row capacity exceeds i32".to_string()
            })?;
            let (signs1, signs2) = mq_signs_ptrs(gpu)?;
            blob.push_ptr(signs1);
            blob.push_ptr(signs2);
            blob.push_i32(row_bytes as i32);
            blob.push_i32(cache_rows);
            ("inkling2_gf_attn_decode_fwht2_lloyd2_f32", 32, 0)
        }
    };
    blob.push_i32(n_kv as i32);
    blob.push_f32(1.0 / (head_dim as f32).sqrt());
    blob.pad_to(16);
    gpu.launch_kernel_blob(
        func,
        [n_head as u32, 1, 1],
        [block as u32, 1, 1],
        shared as u32,
        blob.as_mut_slice(),
    )
    .map_err(|e| format!("inkling2 gpu fwd: attn launch: {e:?}"))
}

/// Minimum physical packed row capacity across every K/V plane. The attention
/// kernel admits only slots in `[0, cache_rows)`; pool slack is not capacity.
fn packed_cache_rows(
    k_cache: &[GpuTensor],
    v_cache: &[GpuTensor],
    row_bytes: usize,
) -> Option<usize> {
    if row_bytes == 0 {
        return None;
    }
    k_cache
        .iter()
        .chain(v_cache.iter())
        .map(|t| t.byte_size() / row_bytes)
        .min()
}

// Host Q8_0 codec: pins the writer/reader byte contract without a GPU.
fn q8_quantize_row_f32(x: &[f32]) -> Vec<u8> {
    assert!(!x.is_empty() && x.len().is_multiple_of(32));
    assert!(x.iter().all(|v| v.is_finite()));
    let mut out = vec![0u8; Inkling2KvMode::Q8.kv_row_bytes(x.len())];
    for (g, blk) in x.chunks_exact(32).enumerate() {
        let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let scale = if amax > 0.0 { amax / 127.0 } else { 1.0 };
        let bits = half::f16::from_f32(scale).to_bits().to_le_bytes();
        out[g * 34] = bits[0];
        out[g * 34 + 1] = bits[1];
        let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        for (l, &v) in blk.iter().enumerate() {
            out[g * 34 + 2 + l] = (v * inv).round().clamp(-127.0, 127.0) as i8 as u8;
        }
    }
    out
}

fn q8_dequantize_row(q: &[u8], hd: usize) -> Vec<f32> {
    assert_eq!(q.len(), Inkling2KvMode::Q8.kv_row_bytes(hd));
    let mut out = vec![0.0f32; hd];
    for g in 0..hd / 32 {
        let bits = u16::from_le_bytes([q[g * 34], q[g * 34 + 1]]);
        let scale = half::f16::from_bits(bits).to_f32();
        for l in 0..32 {
            out[g * 32 + l] = scale * (q[g * 34 + 2 + l] as i8 as f32);
        }
    }
    out
}

// Host HFQ4-G128 codec: same 72-byte record and round-to-nearest-even nibble
// contract as kv_cache_write_hfq4. Dequantization stays F32 here; the scalar
// kernel applies the separate F16 fill-precision cast.
fn q4_quantize_row_f32(x: &[f32]) -> Vec<u8> {
    assert_eq!(x.len(), 128);
    assert!(x.iter().all(|v| v.is_finite()));
    let min = x.iter().fold(f32::INFINITY, |m, &v| m.min(v));
    let max = x.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
    let scale = (max - min) / 15.0;
    let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
    let mut out = vec![0u8; Inkling2KvMode::Q4.kv_row_bytes(x.len())];
    out[..4].copy_from_slice(&scale.to_le_bytes());
    out[4..8].copy_from_slice(&min.to_le_bytes());
    for i in 0..x.len() / 2 {
        let q0 = ((x[2 * i] - min) * inv_scale)
            .round_ties_even()
            .clamp(0.0, 15.0) as u8;
        let q1 = ((x[2 * i + 1] - min) * inv_scale)
            .round_ties_even()
            .clamp(0.0, 15.0) as u8;
        out[8 + i] = (q1 << 4) | q0;
    }
    out
}

#[cfg(test)]
const FWHT4_LLOYD4_CENTROIDS: [f32; 16] = [
    -0.241565, -0.182875, -0.143012, -0.111016, -0.083262, -0.057983, -0.034295, -0.011225,
    0.011225, 0.034295, 0.057983, 0.083262, 0.111016, 0.143012, 0.182875, 0.241565,
];

#[cfg(test)]
fn fwht128_cpu(x: &mut [f32; 128], signs1: &[f32], signs2: &[f32], inverse: bool) {
    let order = if inverse {
        [4, 8, 16, 32, 64, 2, 1]
    } else {
        [1, 2, 4, 8, 16, 32, 64]
    };
    if inverse {
        for i in 0..128 {
            x[i] *= signs2[i];
        }
    } else {
        for i in 0..128 {
            x[i] *= signs1[i];
        }
    }
    for stride in order {
        for base in (0..128).step_by(stride * 2) {
            for j in 0..stride {
                let a = x[base + j];
                let b = x[base + j + stride];
                x[base + j] = a + b;
                x[base + j + stride] = a - b;
            }
        }
    }
    for i in 0..128 {
        x[i] *= 0.08838834764831845 * if inverse { signs1[i] } else { signs2[i] };
    }
}

#[cfg(test)]
fn fwht4_lloyd4_quantize_row_f32(x: &[f32]) -> Vec<u8> {
    assert_eq!(x.len(), 128);
    assert!(x.iter().all(|v| v.is_finite()));
    let signs1 = rdna_compute::gen_fwht_signs(42, 128);
    let signs2 = rdna_compute::gen_fwht_signs(1042, 128);
    let mut sums = [0.0f32; 32];
    for lane in 0..32 {
        let d = lane * 4;
        sums[lane] = x[d] * x[d] + x[d + 1] * x[d + 1] + x[d + 2] * x[d + 2] + x[d + 3] * x[d + 3];
    }
    for offset in [16, 8, 4, 2, 1] {
        let prev = sums;
        for lane in 0..32 {
            sums[lane] = prev[lane] + prev[lane ^ offset];
        }
    }
    let orig_norm = sums[0].sqrt();
    let inv_norm = if orig_norm > 1e-10 {
        1.0 / orig_norm
    } else {
        0.0
    };
    let mut rotated = [0.0f32; 128];
    for i in 0..128 {
        rotated[i] = x[i] * inv_norm;
    }
    fwht128_cpu(&mut rotated, &signs1, &signs2, false);

    let mut codes = [0u8; 128];
    let thresholds = [
        -0.212220, -0.162944, -0.127014, -0.097139, -0.070622, -0.046139, -0.022760, 0.0, 0.022760,
        0.046139, 0.070622, 0.097139, 0.127014, 0.162944, 0.212220,
    ];
    for i in 0..128 {
        codes[i] = thresholds.iter().filter(|&&t| rotated[i] > t).count() as u8;
    }
    let mut recon_sums = [0.0f32; 32];
    for lane in 0..32 {
        let d = lane * 4;
        recon_sums[lane] = (0..4)
            .map(|j| {
                let c = FWHT4_LLOYD4_CENTROIDS[codes[d + j] as usize];
                c * c
            })
            .sum();
    }
    for offset in [16, 8, 4, 2, 1] {
        let prev = recon_sums;
        for lane in 0..32 {
            recon_sums[lane] = prev[lane] + prev[lane ^ offset];
        }
    }
    let recon_norm = recon_sums[0].sqrt();
    let cnorm = if recon_norm > 1e-10 {
        orig_norm / recon_norm
    } else {
        orig_norm
    };
    let mut out = vec![0u8; Inkling2KvMode::Fwht4Lloyd4.kv_row_bytes(128)];
    out[..4].copy_from_slice(&cnorm.to_le_bytes());
    for i in 0..64 {
        out[4 + i] = (codes[2 * i + 1] << 4) | codes[2 * i];
    }
    out
}

#[cfg(test)]
fn fwht4_lloyd4_dequantize_row(q: &[u8]) -> [f32; 128] {
    assert_eq!(q.len(), 68);
    let cnorm = f32::from_le_bytes(q[..4].try_into().unwrap());
    let mut out = [0.0f32; 128];
    for i in 0..128 {
        let packed = q[4 + i / 2];
        let code = if i % 2 == 0 { packed & 15 } else { packed >> 4 };
        out[i] = cnorm * FWHT4_LLOYD4_CENTROIDS[code as usize];
    }
    out
}

#[cfg(test)]
fn fwht4_lloyd4_attention_reference(
    q: &[f32],
    k_cache: &[Vec<u8>],
    v_cache: &[Vec<u8>],
    bias: &[f32],
    slots: &[i32],
    cache_rows: usize,
) -> Vec<f32> {
    assert_eq!(q.len(), 24 * 128);
    assert_eq!(k_cache.len(), 8);
    assert_eq!(v_cache.len(), 8);
    assert_eq!(bias.len(), 24 * slots.len());
    let signs1 = rdna_compute::gen_fwht_signs(42, 128);
    let signs2 = rdna_compute::gen_fwht_signs(1042, 128);
    let mut out = vec![0.0f32; 24 * 128];
    let inv_sqrt_d = 1.0f32 / 128.0f32.sqrt();
    for h in 0..24 {
        let kvh = h / 3;
        let mut qr = [0.0f32; 128];
        qr.copy_from_slice(&q[h * 128..(h + 1) * 128]);
        fwht128_cpu(&mut qr, &signs1, &signs2, false);
        let mut m = 0.0f32;
        let mut l = 1.0f32;
        let mut o = [0.0f32; 128];
        for (k, &slot) in slots.iter().enumerate() {
            if slot < 0 || slot as usize >= cache_rows {
                continue;
            }
            let slot = slot as usize;
            let kr = fwht4_lloyd4_dequantize_row(&k_cache[kvh][slot * 68..(slot + 1) * 68]);
            let dot = (0..128).map(|d| qr[d] * kr[d]).sum::<f32>();
            let score = dot * inv_sqrt_d + bias[h * slots.len() + k];
            let m_new = m.max(score);
            let a = (m - m_new).exp();
            let e = (score - m_new).exp();
            l = l * a + e;
            let vr = fwht4_lloyd4_dequantize_row(&v_cache[kvh][slot * 68..(slot + 1) * 68]);
            for d in 0..128 {
                o[d] = o[d] * a + e * vr[d];
            }
            m = m_new;
        }
        fwht128_cpu(&mut o, &signs1, &signs2, true);
        for d in 0..128 {
            out[h * 128 + d] = o[d] / l;
        }
    }
    out
}

#[cfg(test)]
const FWHT3_LLOYD3_CENTROIDS: [f32; 8] = [
    -0.190685, -0.117832, -0.065717, -0.021460, 0.021460, 0.065717, 0.117832, 0.190685,
];

#[cfg(test)]
const FWHT3_LLOYD3_THRESHOLDS: [f32; 7] = [
    -0.154258, -0.091775, -0.043589, 0.0, 0.043589, 0.091775, 0.154258,
];

#[cfg(test)]
const FWHT2_LLOYD2_CENTROIDS: [f32; 4] = [-0.133466, -0.040022, 0.040022, 0.133466];

#[cfg(test)]
const FWHT2_LLOYD2_THRESHOLDS: [f32; 3] = [-0.086744, 0.0, 0.086744];

#[cfg(test)]
fn fwht_lloyd_centroids(bits: usize) -> &'static [f32] {
    match bits {
        3 => &FWHT3_LLOYD3_CENTROIDS,
        2 => &FWHT2_LLOYD2_CENTROIDS,
        _ => panic!("unsupported test codec width {bits}"),
    }
}

#[cfg(test)]
fn fwht_lloyd_quantize_row_f32(x: &[f32], bits: usize) -> Vec<u8> {
    assert_eq!(x.len(), 128);
    assert!(x.iter().all(|v| v.is_finite()));
    let signs1 = rdna_compute::gen_fwht_signs(42, 128);
    let signs2 = rdna_compute::gen_fwht_signs(1042, 128);
    let mut sums = [0.0f32; 32];
    for lane in 0..32 {
        let d = lane * 4;
        sums[lane] = x[d] * x[d] + x[d + 1] * x[d + 1] + x[d + 2] * x[d + 2] + x[d + 3] * x[d + 3];
    }
    for offset in [16, 8, 4, 2, 1] {
        let prev = sums;
        for lane in 0..32 {
            sums[lane] = prev[lane] + prev[lane ^ offset];
        }
    }
    let orig_norm = sums[0].sqrt();
    let inv_norm = if orig_norm > 1e-10 {
        1.0 / orig_norm
    } else {
        0.0
    };
    let mut rotated = [0.0f32; 128];
    for i in 0..128 {
        rotated[i] = x[i] * inv_norm;
    }
    fwht128_cpu(&mut rotated, &signs1, &signs2, false);

    let centroids = fwht_lloyd_centroids(bits);
    let mut codes = [0u8; 128];
    for i in 0..128 {
        codes[i] = match bits {
            3 => FWHT3_LLOYD3_THRESHOLDS
                .iter()
                .filter(|&&t| rotated[i] > t)
                .count() as u8,
            2 => FWHT2_LLOYD2_THRESHOLDS
                .iter()
                .filter(|&&t| rotated[i] > t)
                .count() as u8,
            _ => unreachable!(),
        };
    }
    let mut recon_sums = [0.0f32; 32];
    for lane in 0..32 {
        let d = lane * 4;
        recon_sums[lane] = (0..4)
            .map(|j| {
                let c = centroids[codes[d + j] as usize];
                c * c
            })
            .sum();
    }
    for offset in [16, 8, 4, 2, 1] {
        let prev = recon_sums;
        for lane in 0..32 {
            recon_sums[lane] = prev[lane] + prev[lane ^ offset];
        }
    }
    let recon_norm = recon_sums[0].sqrt();
    let cnorm = if recon_norm > 1e-10 {
        orig_norm / recon_norm
    } else {
        orig_norm
    };
    let payload_bytes = 128 * bits / 8;
    let mut out = vec![0u8; 4 + payload_bytes];
    out[..4].copy_from_slice(&cnorm.to_le_bytes());
    for (i, &code) in codes.iter().enumerate() {
        for bit in 0..bits {
            if code & (1 << bit) != 0 {
                let at = i * bits + bit;
                out[4 + at / 8] |= 1 << (at % 8);
            }
        }
    }
    out
}

#[cfg(test)]
fn fwht_lloyd_dequantize_row(q: &[u8], bits: usize) -> [f32; 128] {
    let payload_bytes = 128 * bits / 8;
    assert_eq!(q.len(), 4 + payload_bytes);
    let cnorm = f32::from_le_bytes(q[..4].try_into().unwrap());
    let centroids = fwht_lloyd_centroids(bits);
    let mask = (1u32 << bits) - 1;
    let mut out = [0.0f32; 128];
    for i in 0..128 {
        let at = i * bits;
        let byte = at / 8;
        let shift = at % 8;
        let mut packed = q[4 + byte] as u32;
        if byte + 1 < payload_bytes {
            packed |= (q[4 + byte + 1] as u32) << 8;
        }
        let code = ((packed >> shift) & mask) as usize;
        out[i] = cnorm * centroids[code];
    }
    out
}

#[cfg(test)]
fn fwht_lloyd_attention_reference(
    q: &[f32],
    k_cache: &[Vec<u8>],
    v_cache: &[Vec<u8>],
    bias: &[f32],
    slots: &[i32],
    cache_rows: usize,
    row_bytes: usize,
    bits: usize,
) -> Vec<f32> {
    assert_eq!(q.len(), 24 * 128);
    assert_eq!(k_cache.len(), 8);
    assert_eq!(v_cache.len(), 8);
    assert_eq!(bias.len(), 24 * slots.len());
    let signs1 = rdna_compute::gen_fwht_signs(42, 128);
    let signs2 = rdna_compute::gen_fwht_signs(1042, 128);
    let mut out = vec![0.0f32; 24 * 128];
    let inv_sqrt_d = 1.0f32 / 128.0f32.sqrt();
    for h in 0..24 {
        let kvh = h / 3;
        let mut qr = [0.0f32; 128];
        qr.copy_from_slice(&q[h * 128..(h + 1) * 128]);
        fwht128_cpu(&mut qr, &signs1, &signs2, false);
        let mut m = 0.0f32;
        let mut l = 1.0f32;
        let mut o = [0.0f32; 128];
        for (k, &slot) in slots.iter().enumerate() {
            if slot < 0 || slot as usize >= cache_rows {
                continue;
            }
            let slot = slot as usize;
            let kr = fwht_lloyd_dequantize_row(
                &k_cache[kvh][slot * row_bytes..(slot + 1) * row_bytes],
                bits,
            );
            let dot = (0..128).map(|d| qr[d] * kr[d]).sum::<f32>();
            let score = dot * inv_sqrt_d + bias[h * slots.len() + k];
            let m_new = m.max(score);
            let a = (m - m_new).exp();
            let e = (score - m_new).exp();
            l = l * a + e;
            let vr = fwht_lloyd_dequantize_row(
                &v_cache[kvh][slot * row_bytes..(slot + 1) * row_bytes],
                bits,
            );
            for d in 0..128 {
                o[d] = o[d] * a + e * vr[d];
            }
            m = m_new;
        }
        fwht128_cpu(&mut o, &signs1, &signs2, true);
        for d in 0..128 {
            out[h * 128 + d] = o[d] / l;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

fn hip<T>(r: Result<T, hip_bridge::HipError>, what: &str) -> Result<T, String> {
    r.map_err(|e| format!("inkling2 gpu fwd: {what}: {e:?}"))
}

/// Allocate a visit temp. Temps die at visit end; results never live here.
fn at(
    gpu: &mut Gpu,
    tmp: &mut Vec<GpuTensor>,
    shape: &[usize],
    what: &str,
) -> Result<usize, String> {
    let t = gpu
        .alloc_tensor(shape, DType::F32)
        .map_err(|e| format!("inkling2 gpu fwd: alloc {what}: {e:?}"))?;
    tmp.push(t);
    Ok(tmp.len() - 1)
}

fn free_all(gpu: &mut Gpu, ts: Vec<GpuTensor>) {
    for t in ts {
        let _ = gpu.free_tensor(t);
    }
}

/// Host→device upload into a pool-served buffer. `Gpu::upload_raw` /
/// `upload_f32` `hipMalloc` outside the pool, and `free_tensor` then parks that
/// buffer, so a per-token upload grows device memory and the free list without
/// bound. Here the pool serves the buffer and `free_tensor` returns it, so the
/// same bytes are reused from the next token on.
fn upload_pooled(
    gpu: &mut Gpu,
    bytes: &[u8],
    shape: &[usize],
    dtype: DType,
    what: &str,
) -> Result<GpuTensor, String> {
    let t = gpu
        .alloc_tensor(shape, dtype)
        .map_err(|e| format!("inkling2 gpu fwd: alloc {what}: {e:?}"))?;
    if let Err(e) = gpu.memcpy_htod_auto(&t.buf, bytes) {
        let _ = gpu.free_tensor(t);
        return Err(format!("inkling2 gpu fwd: upload {what}: {e:?}"));
    }
    Ok(t)
}

/// Return every tensor in `v` to the pool (all of them, even after a failure)
/// and report the first failure.
fn free_owned(gpu: &mut Gpu, v: &mut Vec<GpuTensor>, what: &str) -> Result<(), String> {
    let mut res = Ok(());
    for t in std::mem::take(v) {
        let f = hip(gpu.free_tensor(t), what);
        if res.is_ok() {
            res = f;
        }
    }
    res
}

/// Checked non-owning byte-range view into a pool-served buffer.
///
/// The reuse pool best-fit may hand a larger buffer to an exact-size request,
/// so a bigger buffer is normal: the view takes the logical
/// `[byte_offset, byte_offset + byte_len)` prefix (same elements a fresh
/// exact buffer would hold — `>=`, not `==`). A short buffer fails closed
/// with `Err` (surfaces as 503) instead of an `assert!` panic that would
/// kill the daemon when the pool retires under OOM pressure. Never clamps:
/// short is refused, never silently truncated.
fn sub_buf(
    t: &GpuTensor,
    byte_offset: usize,
    byte_len: usize,
    what: &str,
) -> Result<DeviceBuffer, String> {
    let end = byte_offset.checked_add(byte_len).ok_or_else(|| {
        format!("inkling2 gpu fwd: {what}: offset {byte_offset}+len {byte_len} overflows")
    })?;
    let have = t.buf.size();
    if end > have {
        return Err(format!(
            "inkling2 gpu fwd: {what}: need [{byte_offset},{end}) of {have} buffer bytes"
        ));
    }
    Ok(t.buf.byte_view(byte_offset, byte_len))
}

/// Non-owning `[rows, cols]` F32 view of a whole buffer. The pool best-fit may
/// hand a larger buffer to an exact-size request; the view takes the logical
/// prefix (same elements a fresh exact buffer would hold), so `>=` is the
/// correct gate, not `==`. Short buffers and wrong dtypes fail closed with
/// `Err`, never a daemon-killing `assert!`.
fn view2(t: &GpuTensor, rows: usize, cols: usize) -> Result<GpuTensor, String> {
    if t.dtype != DType::F32 {
        return Err(format!(
            "inkling2 gpu fwd: view2 of {:?}, need F32",
            t.dtype
        ));
    }
    let len = rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| format!("inkling2 gpu fwd: view2 [{rows},{cols}] extent overflows"))?;
    Ok(GpuTensor {
        buf: sub_buf(t, 0, len, "view2")?,
        shape: vec![rows, cols],
        dtype: DType::F32,
    })
}

/// Non-owning `[hd]` F32 view of one head row inside a `[heads*hd]` buffer.
/// A short pool buffer fails closed with `Err`, never a `byte_view` panic.
fn head_view(t: &GpuTensor, h: usize, hd: usize) -> Result<GpuTensor, String> {
    if t.dtype != DType::F32 {
        return Err(format!(
            "inkling2 gpu fwd: head view of {:?}, need F32",
            t.dtype
        ));
    }
    let row_len = hd
        .checked_mul(4)
        .ok_or_else(|| "inkling2 gpu fwd: head view extent overflows".to_string())?;
    let off = h
        .checked_mul(row_len)
        .ok_or_else(|| format!("inkling2 gpu fwd: head view head {h}*{hd} overflows"))?;
    Ok(GpuTensor {
        buf: sub_buf(t, off, row_len, "head_view")?,
        shape: vec![hd],
        dtype: DType::F32,
    })
}

/// Copy row `row` of a `[rows, e]` buffer into a flat `[e]` buffer.
fn copy_row_from(
    gpu: &mut Gpu,
    src_2d: &GpuTensor,
    row: usize,
    dst: &GpuTensor,
    e: usize,
    what: &str,
) -> Result<(), String> {
    let need = e
        .checked_mul(4)
        .ok_or_else(|| format!("inkling2 gpu fwd: copy_row_from [{e}] extent overflows"))?;
    let off = row
        .checked_mul(need)
        .ok_or_else(|| format!("inkling2 gpu fwd: copy_row_from row {row}*{e} overflows"))?;
    let view = GpuTensor {
        buf: sub_buf(src_2d, off, need, "copy_row_from src")?,
        shape: vec![e],
        dtype: DType::F32,
    };
    if dst.buf.size() < need {
        return Err(format!(
            "inkling2 gpu fwd: copy_row_from dst: need {need} of {} buffer bytes",
            dst.buf.size()
        ));
    }
    hip(
        gpu.copy_rows_strided_f32(&view, dst, 1, e, e, e, 0, None),
        what,
    )
}

fn dup(gpu: &mut Gpu, src: &GpuTensor, what: &str) -> Result<GpuTensor, String> {
    // Size the copy from the shape, not the buffer: the pool best-fit may
    // hand a larger buffer to an exact-size request, and sizing from the
    // buffer would clone pool slack into the copy. The buffer must still
    // hold all logical elements; a short buffer fails closed, never a panic.
    let n: usize = src.shape.iter().product();
    if src.buf.size() / 4 < n {
        return Err(format!(
            "inkling2 gpu fwd: dup {what}: buffer {} words < shape {n}",
            src.buf.size() / 4
        ));
    }
    let out = gpu
        .alloc_tensor(&[n], DType::F32)
        .map_err(|e| format!("inkling2 gpu fwd: dup {what}: {e:?}"))?;
    if let Err(e) = hip(
        gpu.copy_rows_strided_f32(src, &out, 1, n, n, n, 0, None),
        "dup",
    ) {
        let _ = gpu.free_tensor(out);
        return Err(e);
    }
    Ok(out)
}

fn dl(gpu: &Gpu, t: &GpuTensor) -> Result<Vec<f32>, String> {
    gpu.download_f32(t)
        .map_err(|e| format!("inkling2 gpu fwd: download: {e:?}"))
}

fn cap_put(
    cap: &mut Option<HashMap<String, Vec<f32>>>,
    gpu: &Gpu,
    key: &str,
    t: &GpuTensor,
) -> Result<(), String> {
    if let Some(m) = cap.as_mut() {
        m.insert(key.to_string(), dl(gpu, t)?);
    }
    Ok(())
}

/// Routed-expert stage of a typed-XTS (`qt44-padded-awq-v1`) layer for one row
/// (scalar decode): returns the `tmp` index of `down_exp [top_k, n_embd]`.
///
/// 1. `rotate_x_mq_awq_topk`: `rows[r] = FWHT256(ffn_normed / S_gu[e_r])` (exact f32
///    divide; with `S == 1` bitwise `rotate_x_mq` of the shared row);
/// 2. gate_up through the qt44 expanded GEMV with per-rank rows (`m = 2*inter`,
///    `k = n_embd`) -> `[top_k, 2*inter]` rows `[gate | up]`;
/// 3. SiTU (gate offset 0, up offset `inter`, ld `2*inter`, logical `inter`, physical
///    `down_k_physical`) with the per-expert down AWQ divide (`row_expert` = route ids);
/// 4. `rotate_x_mq_batched` over the physical width;
/// 5. down through the same expanded GEMV (`m = n_embd`, `k = down_k_physical`).
///
/// No D2H of route ids, no host expert loop, no per-token table rebuild: the
/// pointer tables live on the layer. Failure leaves `tmp` for the caller to free.
pub(crate) fn xts_expert_stage(
    gpu: &mut Gpu,
    cfg: &Inkling2Config,
    xl: &Inkling2XtsLayer,
    tmp: &mut Vec<GpuTensor>,
    ffn_normed: usize,
    topk_idx: usize,
    cap: &mut Option<HashMap<String, Vec<f32>>>,
) -> Result<usize, String> {
    let e = cfg.n_embd;
    let inter = cfg.inter;
    let phys = crate::weights::xts_down_dims(cfg).1;
    let k_top = cfg.n_expert_used;
    let n_exp = cfg.n_experts;
    let rows = at(gpu, tmp, &[k_top, e], "xts_x_rot")?;
    gpu.rotate_x_mq_awq_topk(
        &tmp[ffn_normed],
        &xl.gu_awq_ptrs,
        &tmp[topk_idx],
        &tmp[rows],
        e,
        k_top,
        n_exp,
    )
    .map_err(|e2| format!("inkling2 gpu fwd: xts producer: {e2:?}"))?;
    let gu = at(gpu, tmp, &[k_top, 2 * inter], "xts_gate_up")?;
    run_uniform_moe_down_expanded(
        gpu,
        DType::MQ4G256V2,
        &xl.gu_ptrs,
        &tmp[topk_idx],
        &tmp[rows],
        &tmp[gu],
        2 * inter,
        e,
        k_top,
        1,
    )
    .map_err(|e2| format!("inkling2 gpu fwd: xts gate_up: {e2:?}"))?;
    cap_put(cap, gpu, "gate_up", &tmp[gu])?;
    let act = at(gpu, tmp, &[k_top, phys], "xts_act")?;
    gpu.ffn_activation_rows_f32(&FfnActivationRows {
        activation: FfnActivation::Situ {
            gate_beta: cfg.situ_beta,
            value_beta: cfg.situ_linear_beta,
        },
        gate: &tmp[gu],
        gate_offset: 0,
        gate_ld: 2 * inter,
        up: &tmp[gu],
        up_offset: inter,
        up_ld: 2 * inter,
        out: &tmp[act],
        rows: k_top,
        logical_n: inter,
        phys_n: phys,
        round_inputs: false,
        round_output: false,
        awq: FfnAwq::PerExpert {
            table: &xl.down_awq_ptrs,
            row_expert: &tmp[topk_idx],
            n_experts: n_exp,
        },
    })
    .map_err(|e2| format!("inkling2 gpu fwd: xts situ: {e2:?}"))?;
    cap_put(cap, gpu, "act", &tmp[act])?;
    let rot = at(gpu, tmp, &[k_top, phys], "xts_rot")?;
    gpu.rotate_x_mq_batched(&tmp[act], &tmp[rot], phys, k_top)
        .map_err(|e2| format!("inkling2 gpu fwd: xts act rotate: {e2:?}"))?;
    let down_exp = at(gpu, tmp, &[k_top, e], "xts_down_exp")?;
    run_uniform_moe_down_expanded(
        gpu,
        DType::MQ4G256V2,
        &xl.down_ptrs,
        &tmp[topk_idx],
        &tmp[rot],
        &tmp[down_exp],
        e,
        phys,
        k_top,
        1,
    )
    .map_err(|e2| format!("inkling2 gpu fwd: xts down: {e2:?}"))?;
    cap_put(cap, gpu, "down_exp", &tmp[down_exp])?;
    cap_put(cap, gpu, "rot_b", &tmp[rot])?;
    Ok(down_exp)
}

/// AttnRes-style mix over `bank_rows + cur` with a `[qr, e]` query.
/// Self-contained scratch: only the `[qr, e]` output escapes.
/// Peak AttnRes state count is 5 (post-loop visits, final output mix),
/// inside 02's 6-state kernel cap.
fn gpu_mix(
    gpu: &mut Gpu,
    bank_rows: &[&GpuTensor],
    cur: &GpuTensor,
    query: &GpuTensor,
    e: usize,
    qr: usize,
    eps: f32,
) -> Result<GpuTensor, String> {
    let n = bank_rows.len() + 1;
    if !(1..=6).contains(&n) {
        return Err(format!("inkling2 gpu fwd: mix states {n} exceeds 6"));
    }
    let mut tmp = Vec::new();
    let fail = |gpu: &mut Gpu, tmp: Vec<GpuTensor>, msg: String| -> Result<GpuTensor, String> {
        free_all(gpu, tmp);
        Err(msg)
    };
    let b = match at(gpu, &mut tmp, &[n, e], "mix_bank") {
        Ok(i) => i,
        Err(msg) => return fail(gpu, tmp, msg),
    };
    for (i, r) in bank_rows.iter().chain(std::iter::once(&cur)).enumerate() {
        if let Err(e2) = gpu.copy_rows_strided_f32(r, &tmp[b], 1, e, e, e, i * e, None) {
            return fail(gpu, tmp, format!("inkling2 gpu fwd: mix bank row: {e2:?}"));
        }
    }
    let normed = match at(gpu, &mut tmp, &[n, e], "mix_normed") {
        Ok(i) => i,
        Err(msg) => return fail(gpu, tmp, msg),
    };
    let out = match at(gpu, &mut tmp, &[qr, e], "mix_out") {
        Ok(i) => i,
        Err(msg) => return fail(gpu, tmp, msg),
    };
    let qv = match view2(query, qr, e) {
        Ok(v) => v,
        Err(msg) => return fail(gpu, tmp, msg),
    };
    if let Err(e2) = gpu.inkling2_mix_f32_gpu(&tmp[b], &qv, &tmp[normed], &tmp[out], n, e, qr, eps)
    {
        return fail(gpu, tmp, format!("inkling2 gpu fwd: mix: {e2:?}"));
    }
    let got = tmp.pop().expect("mix out is last");
    free_all(gpu, tmp);
    Ok(got)
}

/// One fused controller step. Self-contained scratch; only the output escapes.
fn gpu_control(
    gpu: &mut Gpu,
    cur: &GpuTensor,
    msg: &GpuTensor,
    ctrl: &Inkling2Controller,
    e: usize,
    rank: usize,
) -> Result<GpuTensor, String> {
    let mut tmp = Vec::new();
    let fail = |gpu: &mut Gpu, tmp: Vec<GpuTensor>, msg: String| -> Result<GpuTensor, String> {
        free_all(gpu, tmp);
        Err(msg)
    };
    let out = match at(gpu, &mut tmp, &[e], "ctrl_out") {
        Ok(i) => i,
        Err(msg) => return fail(gpu, tmp, msg),
    };
    let scratch = match at(gpu, &mut tmp, &[4 * e + rank], "ctrl_scratch") {
        Ok(i) => i,
        Err(msg) => return fail(gpu, tmp, msg),
    };
    if let Err(e2) = gpu.inkling2_control_f32_gpu(
        cur,
        msg,
        &ctrl.down,
        &ctrl.gain,
        &ctrl.forget,
        &tmp[out],
        &tmp[scratch],
        e,
        rank,
    ) {
        return fail(gpu, tmp, format!("inkling2 gpu fwd: control: {e2:?}"));
    }
    // The scratch is a pool owner: return it (dropping the handle would leak
    // the pool buffer for the life of the Gpu).
    let _ = gpu.free_tensor(tmp.remove(scratch));
    let got = tmp.remove(out);
    free_all(gpu, tmp);
    Ok(got)
}

// ---------------------------------------------------------------------------
// One attention+MoE visit on the GPU
// ---------------------------------------------------------------------------

struct VisitOut {
    visit_out: GpuTensor,
    push: Option<GpuTensor>,
}

/// `msgs`: pass > 0 core visits carry `(msg_bank, prev_out, cross[4,e], ctrls)`.
/// `gs` carries the visit's conv slice, KV caches and cursor (updated here).
#[allow(clippy::too_many_arguments)]
fn run_visit(
    gpu: &mut Gpu,
    cfg: &Inkling2Config,
    layer: &Inkling2GpuLayer,
    x: &GpuTensor,
    blocks: &[GpuTensor],
    visit: usize,
    phys: usize,
    pos: usize,
    msgs: Option<(
        &[GpuTensor],
        &GpuTensor,
        &GpuTensor,
        &[Inkling2Controller; 4],
    )>,
    gs: &mut Inkling2GpuState,
    cap: &mut Option<HashMap<String, Vec<f32>>>,
) -> Result<VisitOut, String> {
    let e = cfg.n_embd;
    let nh = cfg.n_head;
    let nkv = cfg.n_head_kv;
    let hd = cfg.head_dim;
    let ekv = nkv * hd;
    let eattn = nh * hd;
    let erel = nh * cfg.n_rel;
    let eps = cfg.rms_norm_eps;
    let swa = cfg.swa_layers[phys];
    let mut tmp: Vec<GpuTensor> = Vec::new();
    // Block-push made before the MoE half; freed with tmp on error.
    let mut push: Option<GpuTensor> = None;
    macro_rules! step {
        ($expr:expr, $what:literal) => {
            match $expr {
                Ok(v) => v,
                Err(e) => {
                    if let Some(p) = push.take() {
                        let _ = gpu.free_tensor(p);
                    }
                    free_all(gpu, tmp);
                    return Err(format!("inkling2 gpu fwd: {}: {e:?}", $what));
                }
            }
        };
    }
    // No bare `?` below this point: every failure must free tmp/push.

    if cfg.conv_kernel != 4 {
        free_all(gpu, tmp);
        return Err(format!(
            "inkling2 gpu fwd: conv_kernel {} != 4",
            cfg.conv_kernel
        ));
    }
    step!(cap_put(cap, gpu, "x_in", x), "capture");
    // --- attention input: AttnRes mix (no query feeds visit 0) ---
    // The triple holds temp indices; single-query layers share one buffer
    // for q/k/v (read-only until the norms write into fresh buffers).
    let (bq, bk, bv): (Option<usize>, Option<usize>, Option<usize>) = if phys == 0 {
        (None, None, None)
    } else {
        let aq = match layer.attn_query.as_ref() {
            Some(t) => t,
            None => {
                free_all(gpu, tmp);
                return Err(format!(
                    "inkling2 gpu fwd: visit {visit} phys {phys} missing attn_query"
                ));
            }
        };
        let total = aq.buf.size() / 4;
        if total % e != 0 {
            free_all(gpu, tmp);
            return Err(format!(
                "inkling2 gpu fwd: attn_query len {total} not a multiple of {e}"
            ));
        }
        // Mirrors forward.rs: 3 rows when the query carries them, else 1.
        let qr = if total / e >= 3 { 3 } else { 1 };
        let bank_rows: Vec<&GpuTensor> = blocks.iter().collect();
        let mixed = step!(gpu_mix(gpu, &bank_rows, x, aq, e, qr, eps), "attn mix");
        tmp.push(mixed);
        let mi = tmp.len() - 1;
        if qr >= 3 {
            let r0 = step!(at(gpu, &mut tmp, &[e], "base_q"), "alloc");
            let r1 = step!(at(gpu, &mut tmp, &[e], "base_k"), "alloc");
            let r2 = step!(at(gpu, &mut tmp, &[e], "base_v"), "alloc");
            step!(
                copy_row_from(gpu, &tmp[mi], 0, &tmp[r0], e, "copy"),
                "base_q"
            );
            step!(
                copy_row_from(gpu, &tmp[mi], 1, &tmp[r1], e, "copy"),
                "base_k"
            );
            step!(
                copy_row_from(gpu, &tmp[mi], 2, &tmp[r2], e, "copy"),
                "base_v"
            );
            (Some(r0), Some(r1), Some(r2))
        } else {
            let r0 = step!(at(gpu, &mut tmp, &[e], "base_qkv"), "alloc");
            step!(
                gpu.copy_rows_strided_f32(&tmp[mi], &tmp[r0], 1, e, e, e, 0, None),
                "base"
            );
            (Some(r0), Some(r0), Some(r0))
        }
    };
    // Loop messages (pass > 0): control each input; pass 0: bases as-is.
    // Visit 0 (phys 0, no mix): all three inputs are x itself.
    // mids survive in tmp for the MoE half (FFN message + controller 3).
    let mut mids: Option<[usize; 4]> = None;
    let (qc0, kc0, vc0) = match &msgs {
        Some((bank, prev_out, cross, ctrls)) => {
            let (bqi, bki, bvi) = match (bq, bk, bv) {
                (Some(a), Some(b), Some(c)) => (a, b, c),
                _ => {
                    free_all(gpu, tmp);
                    return Err("inkling2 gpu fwd: phys 0 has no base".to_string());
                }
            };
            if cross.buf.size() / 4 != 4 * e {
                free_all(gpu, tmp);
                return Err(format!(
                    "inkling2 gpu fwd: cross len {} != 4*{e}",
                    cross.buf.size() / 4
                ));
            }
            let mut m = [0usize; 4];
            for j in 0..4 {
                let qj = GpuTensor {
                    buf: step!(sub_buf(cross, j * e * 4, e * 4, "cross"), "view"),
                    shape: vec![1, e],
                    dtype: DType::F32,
                };
                let bank_refs: Vec<&GpuTensor> = bank.iter().collect();
                let msg = step!(
                    gpu_mix(gpu, &bank_refs, prev_out, &qj, e, 1, eps),
                    "msg mix"
                );
                tmp.push(msg);
                let mi = tmp.len() - 1;
                let row = step!(at(gpu, &mut tmp, &[e], "msg"), "alloc");
                step!(
                    gpu.copy_rows_strided_f32(&tmp[mi], &tmp[row], 1, e, e, e, 0, None),
                    "msg row"
                );
                m[j] = row;
            }
            let q = step!(
                gpu_control(
                    gpu,
                    &tmp[bqi],
                    &tmp[m[0]],
                    &ctrls[0],
                    e,
                    cfg.loop_cfg.gate_rank
                ),
                "q control"
            );
            tmp.push(q);
            let qi = tmp.len() - 1;
            let k = step!(
                gpu_control(
                    gpu,
                    &tmp[bki],
                    &tmp[m[1]],
                    &ctrls[1],
                    e,
                    cfg.loop_cfg.gate_rank
                ),
                "k control"
            );
            tmp.push(k);
            let ki = tmp.len() - 1;
            let v = step!(
                gpu_control(
                    gpu,
                    &tmp[bvi],
                    &tmp[m[2]],
                    &ctrls[2],
                    e,
                    cfg.loop_cfg.gate_rank
                ),
                "v control"
            );
            tmp.push(v);
            let vi = tmp.len() - 1;
            step!(cap_put(cap, gpu, "base_q", &tmp[bqi]), "capture");
            step!(cap_put(cap, gpu, "q_ctrl", &tmp[qi]), "capture");
            mids = Some(m);
            (qi, ki, vi)
        }
        None if phys == 0 => {
            let xi = step!(at(gpu, &mut tmp, &[e], "x_dup"), "alloc");
            step!(
                gpu.copy_rows_strided_f32(x, &tmp[xi], 1, e, e, e, 0, None),
                "x dup"
            );
            (xi, xi, xi)
        }
        None => match (bq, bk, bv) {
            (Some(a), Some(b), Some(c)) => (a, b, c),
            _ => {
                free_all(gpu, tmp);
                return Err("inkling2 gpu fwd: phys 0 has no base".to_string());
            }
        },
    };
    // Norms: SWA applies attn_norm to all three inputs (pass > 0 SWA has
    // three different controllers, so q/k/v are already distinct); full
    // layers use the three input norms.
    let (qi, ki, vi) = if swa {
        let an = match layer.attn_norm.as_ref() {
            Some(t) => t,
            None => {
                free_all(gpu, tmp);
                return Err("inkling2 gpu fwd: SWA layer missing attn_norm".to_string());
            }
        };
        let q = step!(at(gpu, &mut tmp, &[e], "q_inp"), "alloc");
        let k = step!(at(gpu, &mut tmp, &[e], "k_inp"), "alloc");
        let v = step!(at(gpu, &mut tmp, &[e], "v_inp"), "alloc");
        step!(gpu.rmsnorm_f32(&tmp[qc0], an, &tmp[q], eps), "q norm");
        step!(gpu.rmsnorm_f32(&tmp[kc0], an, &tmp[k], eps), "k norm");
        step!(gpu.rmsnorm_f32(&tmp[vc0], an, &tmp[v], eps), "v norm");
        (q, k, v)
    } else {
        let (qn, kn, vn) = match (
            &layer.q_input_norm,
            &layer.k_input_norm,
            &layer.v_input_norm,
        ) {
            (Some(a), Some(b), Some(c)) => (a, b, c),
            _ => {
                free_all(gpu, tmp);
                return Err("inkling2 gpu fwd: full layer missing input norms".to_string());
            }
        };
        let q = step!(at(gpu, &mut tmp, &[e], "q_inp"), "alloc");
        let k = step!(at(gpu, &mut tmp, &[e], "k_inp"), "alloc");
        let v = step!(at(gpu, &mut tmp, &[e], "v_inp"), "alloc");
        step!(gpu.rmsnorm_f32(&tmp[qc0], qn, &tmp[q], eps), "q norm");
        step!(gpu.rmsnorm_f32(&tmp[kc0], kn, &tmp[k], eps), "k norm");
        step!(gpu.rmsnorm_f32(&tmp[vc0], vn, &tmp[v], eps), "v norm");
        (q, k, v)
    };
    step!(cap_put(cap, gpu, "q_inp", &tmp[qi]), "capture");
    step!(cap_put(cap, gpu, "k_inp", &tmp[ki]), "capture");
    step!(cap_put(cap, gpu, "v_inp", &tmp[vi]), "capture");
    // Projections.
    let q = step!(at(gpu, &mut tmp, &[eattn], "q"), "alloc");
    let k_raw = step!(at(gpu, &mut tmp, &[ekv], "k_raw"), "alloc");
    let v_raw = step!(at(gpu, &mut tmp, &[ekv], "v_raw"), "alloc");
    let r = step!(at(gpu, &mut tmp, &[erel], "r_raw"), "alloc");
    step!(weight_gemv(gpu, &layer.wq, &tmp[qi], &tmp[q]), "wq");
    step!(weight_gemv(gpu, &layer.wk, &tmp[ki], &tmp[k_raw]), "wk");
    step!(weight_gemv(gpu, &layer.wv, &tmp[vi], &tmp[v_raw]), "wv");
    step!(weight_gemv(gpu, &layer.wr, &tmp[qi], &tmp[r]), "wr");
    step!(cap_put(cap, gpu, "k_raw", &tmp[k_raw]), "capture");
    step!(cap_put(cap, gpu, "v_raw", &tmp[v_raw]), "capture");
    // Convs (static on SWA; dynamic taps on full layers).
    let k_conv = step!(at(gpu, &mut tmp, &[ekv], "k_conv"), "alloc");
    let v_conv = step!(at(gpu, &mut tmp, &[ekv], "v_conv"), "alloc");
    if swa {
        step!(
            launch_conv(
                gpu,
                &tmp[k_raw],
                &layer.k_conv,
                None,
                &gs.conv[visit],
                &tmp[k_conv],
                0,
                ekv,
                0,
                hd,
                1.0 / 5.0f32.sqrt()
            ),
            "k conv"
        );
        step!(
            launch_conv(
                gpu,
                &tmp[v_raw],
                &layer.v_conv,
                None,
                &gs.conv[visit],
                &tmp[v_conv],
                ekv,
                ekv,
                0,
                hd,
                1.0 / 5.0f32.sqrt()
            ),
            "v conv"
        );
    } else {
        let (kp, vp) = match (&layer.k_proj, &layer.v_proj) {
            (Some(a), Some(b)) => (a, b),
            _ => {
                free_all(gpu, tmp);
                return Err("inkling2 gpu fwd: full layer missing k/v proj".to_string());
            }
        };
        let dk = step!(
            at(gpu, &mut tmp, &[nkv * cfg.conv_kernel], "dyn_k"),
            "alloc"
        );
        let dv = step!(
            at(gpu, &mut tmp, &[nkv * cfg.conv_kernel], "dyn_v"),
            "alloc"
        );
        step!(gpu.gemv_f32(kp, &tmp[ki], &tmp[dk]), "k dyn proj");
        step!(gpu.gemv_f32(vp, &tmp[vi], &tmp[dv]), "v dyn proj");
        step!(
            launch_conv(
                gpu,
                &tmp[k_raw],
                &layer.k_conv,
                Some(&tmp[dk]),
                &gs.conv[visit],
                &tmp[k_conv],
                0,
                ekv,
                nkv,
                hd,
                1.0 / 3.0
            ),
            "k conv"
        );
        step!(
            launch_conv(
                gpu,
                &tmp[v_raw],
                &layer.v_conv,
                Some(&tmp[dv]),
                &gs.conv[visit],
                &tmp[v_conv],
                ekv,
                ekv,
                nkv,
                hd,
                1.0 / 3.0
            ),
            "v conv"
        );
    }
    step!(cap_put(cap, gpu, "k_conv", &tmp[k_conv]), "capture");
    step!(cap_put(cap, gpu, "v_conv", &tmp[v_conv]), "capture");
    // Clips + V head-norm. Full visits scale the clipped Q and R by the CPU
    // τ of `pos` in the same launch (exactly 1.0, no multiply, below the
    // floor); K and every SWA visit stay unscaled.
    let tau = if swa {
        1.0
    } else {
        cfg.full_attention_tau(pos)
    };
    {
        let qv = step!(view2(&tmp[q], nh, hd), "view");
        step!(
            gpu.inkling2_l2_clip_rows_tau_f32(&qv, Some(&layer.q_clip), nh, hd, cfg.qk_clip, tau),
            "q clip"
        );
        let kv = step!(view2(&tmp[k_conv], nkv, hd), "view");
        step!(
            gpu.inkling2_l2_clip_rows_f32(&kv, None, nkv, hd, cfg.qk_clip),
            "k clip"
        );
        let rv = step!(view2(&tmp[r], nh, cfg.n_rel), "view");
        step!(
            gpu.inkling2_l2_clip_rows_tau_f32(
                &rv,
                Some(&layer.rel_clip),
                nh,
                cfg.n_rel,
                cfg.rel_clip,
                tau
            ),
            "r clip"
        );
    }
    let vc = step!(at(gpu, &mut tmp, &[ekv], "vc"), "alloc");
    {
        let vin = step!(view2(&tmp[v_conv], nkv, hd), "view");
        step!(
            gpu.inkling2_rmsnorm_nogamma_f32(&vin, &tmp[vc], nkv, hd, eps),
            "v norm"
        );
    }
    // Sinks + relative bias (sink folded in by the gather).
    let sinks = step!(at(gpu, &mut tmp, &[nh], "sinks"), "alloc");
    step!(gpu.gemv_f32(&layer.sink, &tmp[qi], &tmp[sinks]), "sink");
    // KV write + gather map: full visits grow to max_seq and fail closed
    // past it; SWA visits are an evict-on-write ring (slot `pos % rows`)
    // holding the trailing `min(pos+1, rows)` keys with true positions in
    // the per-slot tags. Below the ring size both reduce to the old path
    // (slot == pos, tag == pos) bit-identically.
    let rows = gs.visit_rows[visit];
    if !swa && pos >= rows {
        free_all(gpu, tmp);
        return Err(format!(
            "inkling2 gpu fwd: visit {visit} KV overflow at pos {pos} (rows {rows})"
        ));
    }
    let wpos = if swa { swa_slot(pos, rows) } else { pos };
    gs.visit_pos_tags[visit][wpos] = pos as u32;
    let (slots, dists) = match swa_gather_map(&gs.visit_pos_tags[visit], pos, rows) {
        Ok(m) => m,
        Err(e) => {
            free_all(gpu, tmp);
            return Err(format!("inkling2 gpu fwd: {e}"));
        }
    };
    let n_kv = slots.len();
    let dist_bytes: Vec<u8> = dists.iter().flat_map(|d| d.to_le_bytes()).collect();
    let dist = step!(
        upload_pooled(gpu, &dist_bytes, &[dist_bytes.len()], DType::Raw, "dist"),
        "dist"
    );
    tmp.push(dist);
    let di = tmp.len() - 1;
    let slot_bytes: Vec<u8> = slots.iter().flat_map(|s| s.to_le_bytes()).collect();
    let slot_buf = step!(
        upload_pooled(gpu, &slot_bytes, &[slot_bytes.len()], DType::Raw, "slots"),
        "slots"
    );
    tmp.push(slot_buf);
    let si = tmp.len() - 1;
    let rel_bias = step!(at(gpu, &mut tmp, &[nh, n_kv], "rel_bias"), "alloc");
    {
        let rv = step!(view2(&tmp[r], nh, cfg.n_rel), "view");
        step!(
            gpu.inkling2_rel_bias_gather_f32(
                &rv,
                &layer.rel_table,
                &tmp[sinks],
                &tmp[di],
                &tmp[rel_bias],
                cfg.n_rel,
                nh,
                cfg.n_extent,
                n_kv
            ),
            "rel_bias"
        );
    }
    step!(cap_put(cap, gpu, "qc", &tmp[q]), "capture");
    step!(cap_put(cap, gpu, "kc", &tmp[k_conv]), "capture");
    step!(cap_put(cap, gpu, "vc", &tmp[vc]), "capture");
    step!(cap_put(cap, gpu, "rc", &tmp[r]), "capture");
    step!(cap_put(cap, gpu, "sinks", &tmp[sinks]), "capture");
    step!(cap_put(cap, gpu, "rel_bias", &tmp[rel_bias]), "capture");
    // KV write, then decode attention over 0..n_kv.
    match gs.kv_mode {
        Inkling2KvMode::F16 => {
            for h in 0..nkv {
                let src_k = step!(head_view(&tmp[k_conv], h, hd), "view");
                let dst_k = gs.k_cache[visit][h].sub_offset(wpos * hd, hd);
                step!(
                    gpu.convert_f32_to_f16_into(&src_k, &dst_k, hd),
                    "k cache write"
                );
                let src_v = step!(head_view(&tmp[vc], h, hd), "view");
                let dst_v = gs.v_cache[visit][h].sub_offset(wpos * hd, hd);
                step!(
                    gpu.convert_f32_to_f16_into(&src_v, &dst_v, hd),
                    "v cache write"
                );
            }
        }
        Inkling2KvMode::Q8 => step!(
            launch_kv_write_q8_batched(
                gpu,
                &tmp[k_conv],
                &tmp[vc],
                &gs.k_cache[visit],
                &gs.v_cache[visit],
                wpos,
                gs.kv_mode.kv_row_bytes(hd),
            ),
            "q8 kv write"
        ),
        Inkling2KvMode::Q4 => step!(
            launch_kv_write_q4_batched(
                gpu,
                &tmp[k_conv],
                &tmp[vc],
                &gs.k_cache[visit],
                &gs.v_cache[visit],
                wpos,
                gs.kv_mode.kv_row_bytes(hd),
            ),
            "q4 kv write"
        ),
        Inkling2KvMode::Fwht4Lloyd4 => step!(
            launch_kv_write_fwht4_lloyd4_batched(
                gpu,
                &tmp[k_conv],
                &tmp[vc],
                &gs.k_cache[visit],
                &gs.v_cache[visit],
                wpos,
                gs.kv_mode.kv_row_bytes(hd),
            ),
            "fwht4/lloyd4 kv write"
        ),
        Inkling2KvMode::Fwht3Lloyd3 => step!(
            launch_kv_write_fwht_lloyd_batched(
                gpu,
                &tmp[k_conv],
                &tmp[vc],
                &gs.k_cache[visit],
                &gs.v_cache[visit],
                wpos,
                gs.kv_mode.kv_row_bytes(hd),
                3,
            ),
            "fwht3/lloyd3 kv write"
        ),
        Inkling2KvMode::Fwht2Lloyd2 => step!(
            launch_kv_write_fwht_lloyd_batched(
                gpu,
                &tmp[k_conv],
                &tmp[vc],
                &gs.k_cache[visit],
                &gs.v_cache[visit],
                wpos,
                gs.kv_mode.kv_row_bytes(hd),
                2,
            ),
            "fwht2/lloyd2 kv write"
        ),
    }
    gs.visit_cap[visit] = pos + 1;
    let attn_heads = step!(at(gpu, &mut tmp, &[eattn], "attn_heads"), "alloc");
    if gs.attn_fa2 && gs.kv_mode.supports_fa2() {
        // F16 split-KV FA2 (gfx1201): same q / KV / biased scores / ring slots;
        // partition scratch is the state's persistent `fa2_lse` / `fa2_oacc`.
        // Packed modes keep the scalar kernel here; Q4 decode FA2 lives in
        // the one-row blocked path.
        let splits = inkling2_attn_fa2_splits(n_kv);
        let qv = step!(view2(&tmp[q], nh, hd), "view");
        step!(
            hip(
                gpu.inkling2_attn_decode_fa2(
                    &qv,
                    &gs.k_cache[visit],
                    &gs.v_cache[visit],
                    Fa2Bias::Rows(&tmp[rel_bias]),
                    &tmp[si],
                    &gs.fa2_lse,
                    &gs.fa2_oacc,
                    &tmp[attn_heads],
                    n_kv,
                    splits
                ),
                "attn fa2"
            ),
            "attn"
        );
    } else {
        let qv = step!(view2(&tmp[q], nh, hd), "view");
        step!(
            launch_attn(
                gpu,
                &qv,
                &gs.k_cache[visit],
                &gs.v_cache[visit],
                &tmp[rel_bias],
                &tmp[si],
                &tmp[attn_heads],
                n_kv,
                nh,
                hd,
                gs.kv_mode,
            ),
            "attn"
        );
    }
    step!(cap_put(cap, gpu, "attn_heads", &tmp[attn_heads]), "capture");
    // Output gate + projection + post conv.
    let gate = step!(at(gpu, &mut tmp, &[eattn], "gate"), "alloc");
    step!(
        weight_gemv(gpu, &layer.wgate, &tmp[qi], &tmp[gate]),
        "wgate"
    );
    step!(gpu.sigmoid_f32(&tmp[gate]), "gate sigmoid");
    step!(
        gpu.mul_f32(&tmp[attn_heads], &tmp[gate], &tmp[attn_heads]),
        "gate mul"
    );
    let wo_out = step!(at(gpu, &mut tmp, &[e], "wo_out"), "alloc");
    step!(
        weight_gemv(gpu, &layer.wo, &tmp[attn_heads], &tmp[wo_out]),
        "wo"
    );
    step!(cap_put(cap, gpu, "wo_out", &tmp[wo_out]), "capture");
    let attn_res = step!(at(gpu, &mut tmp, &[e], "attn_res"), "alloc");
    step!(
        launch_conv(
            gpu,
            &tmp[wo_out],
            &layer.attn_post_conv,
            None,
            &gs.conv[visit],
            &tmp[attn_res],
            2 * ekv,
            e,
            0,
            hd,
            1.0 / 5.0f32.sqrt()
        ),
        "attn post"
    );
    // AttnRes bookkeeping: first visit of a block pushes x, others add.
    let has_push = phys % cfg.attn_res_block == 0;
    if has_push {
        push = Some(step!(dup(gpu, x, "block"), "dup"));
    }
    let cur = step!(at(gpu, &mut tmp, &[e], "cur"), "alloc");
    if has_push {
        step!(
            gpu.copy_rows_strided_f32(&tmp[attn_res], &tmp[cur], 1, e, e, e, 0, None),
            "cur copy"
        );
    } else {
        step!(gpu.add_f32(x, &tmp[attn_res], &tmp[cur]), "attn residual");
    }
    step!(cap_put(cap, gpu, "cur_attn", &tmp[cur]), "capture");
    step!(cap_put(cap, gpu, "cur", &tmp[cur]), "capture");
    // --- MoE: mix over blocks+cur. The just-pushed block IS included:
    // CPU pushes during attention bookkeeping, before the MoE half.
    // Control (pass > 0), norm, routed MoE follow.
    if layer.mlp_query.buf.size() / 4 != e {
        free_all(gpu, tmp);
        if let Some(p) = push.take() {
            let _ = gpu.free_tensor(p);
        }
        return Err(format!(
            "inkling2 gpu fwd: mlp_query len {} != {e}",
            layer.mlp_query.buf.size() / 4
        ));
    }
    let block_rows: Vec<&GpuTensor> = blocks.iter().chain(push.iter()).collect();
    let ffn_mixed = step!(
        gpu_mix(gpu, &block_rows, &tmp[cur], &layer.mlp_query, e, 1, eps),
        "ffn mix"
    );
    tmp.push(ffn_mixed);
    let fmi = tmp.len() - 1;
    let ffn_in = match (&msgs, mids) {
        (Some((_, _, _, ctrls)), Some(m)) => {
            let f = step!(
                gpu_control(
                    gpu,
                    &tmp[fmi],
                    &tmp[m[3]],
                    &ctrls[3],
                    e,
                    cfg.loop_cfg.gate_rank
                ),
                "ffn control"
            );
            tmp.push(f);
            tmp.len() - 1
        }
        _ => fmi,
    };
    let ffn_normed = step!(at(gpu, &mut tmp, &[e], "ffn_normed"), "alloc");
    step!(
        gpu.rmsnorm_f32(&tmp[ffn_in], &layer.mlp_norm, &tmp[ffn_normed], eps),
        "ffn norm"
    );
    step!(cap_put(cap, gpu, "ffn_mix", &tmp[ffn_in]), "capture");
    step!(cap_put(cap, gpu, "ffn_normed", &tmp[ffn_normed]), "capture");
    // Router: logits, top-8 (SigmoidBiasRenorm eps 1e-20, scale route_scale).
    let router_logits = step!(
        at(gpu, &mut tmp, &[cfg.n_experts], "router_logits"),
        "alloc"
    );
    step!(
        weight_gemv(gpu, &layer.router, &tmp[ffn_normed], &tmp[router_logits]),
        "router"
    );
    step!(
        cap_put(cap, gpu, "router_logits", &tmp[router_logits]),
        "capture"
    );
    let topk_idx = step!(at(gpu, &mut tmp, &[cfg.n_expert_used], "topk_idx"), "alloc");
    let topk_w = step!(at(gpu, &mut tmp, &[cfg.n_expert_used], "topk_w"), "alloc");
    step!(
        gpu.ffn_moe_router_topk_f32(&MoeRouterTopK {
            kind: RouterKind::SigmoidBiasRenorm {
                eps: 1e-20,
                scale: cfg.route_scale
            },
            logits: &tmp[router_logits],
            correction_bias: layer.router_bias.as_ref(),
            topk_indices: &tmp[topk_idx],
            topk_weights: &tmp[topk_w],
            rows: 1,
            n_experts: cfg.n_experts,
            top_k: cfg.n_expert_used,
        }),
        "router topk"
    );
    step!(cap_put(cap, gpu, "topk_idx", &tmp[topk_idx]), "capture");
    step!(cap_put(cap, gpu, "topk_w", &tmp[topk_w]), "capture");
    // Typed XTS layout: one indexed AWQ+FWHT producer, qt44 expanded GEMVs, all
    // tables built at load and owned by the layer. Legacy layers (`xts == None`)
    // take the unchanged branch below.
    let down_exp = if let Some(xl) = layer.xts.as_ref() {
        step!(
            xts_expert_stage(gpu, cfg, xl, &mut tmp, ffn_normed, topk_idx, cap),
            "xts experts"
        )
    } else {
        // Expert pointer tables (per-expert buffers; rebuilt per visit —
        // 2 KiB of H2D, no lifetime questions).
        let gu_bytes: Vec<u8> = layer
            .experts
            .iter()
            .flat_map(|x| (x.gate_up.buf.buf.as_ptr() as u64).to_ne_bytes())
            .collect();
        let dn_bytes: Vec<u8> = layer
            .experts
            .iter()
            .flat_map(|x| (x.down.buf.buf.as_ptr() as u64).to_ne_bytes())
            .collect();
        let ptr_gu = step!(at(gpu, &mut tmp, &[2 * cfg.n_experts], "ptr_gu"), "alloc");
        let ptr_dn = step!(at(gpu, &mut tmp, &[2 * cfg.n_experts], "ptr_dn"), "alloc");
        step!(
            gpu.hip.memcpy_htod(&tmp[ptr_gu].buf, &gu_bytes),
            "gu ptr table"
        );
        step!(
            gpu.hip.memcpy_htod(&tmp[ptr_dn].buf, &dn_bytes),
            "dn ptr table"
        );
        // Rotate, gate_up (batched), SiTU, rotate, down (batched expanded).
        let ffn_x_rot = step!(at(gpu, &mut tmp, &[e], "ffn_x_rot"), "alloc");
        step!(
            rotate_x_mq_for(
                gpu,
                &layer.experts[0].gate_up,
                &tmp[ffn_normed],
                &tmp[ffn_x_rot],
                e
            ),
            "ffn rotate"
        );
        step!(cap_put(cap, gpu, "ffn_x_rot", &tmp[ffn_x_rot]), "capture");
        let inter = cfg.inter;
        let gate_b = step!(
            at(gpu, &mut tmp, &[cfg.n_expert_used, inter], "gate_b"),
            "alloc"
        );
        let up_b = step!(
            at(gpu, &mut tmp, &[cfg.n_expert_used, inter], "up_b"),
            "alloc"
        );
        step!(
            gpu.gemv_hfq4g256_moe_gate_up_k8_indexed_batched(
                &tmp[ptr_gu],
                &tmp[topk_idx],
                &tmp[ffn_x_rot],
                &tmp[gate_b],
                &tmp[up_b],
                2 * inter,
                e,
                cfg.n_expert_used,
                1
            ),
            "gate_up"
        );
        step!(cap_put(cap, gpu, "gate_b", &tmp[gate_b]), "capture");
        step!(cap_put(cap, gpu, "up_b", &tmp[up_b]), "capture");
        let act = step!(
            at(gpu, &mut tmp, &[cfg.n_expert_used, 1280], "act"),
            "alloc"
        );
        step!(
            gpu.ffn_activation_rows_f32(&FfnActivationRows {
                activation: FfnActivation::Situ {
                    gate_beta: cfg.situ_beta,
                    value_beta: cfg.situ_linear_beta
                },
                gate: &tmp[gate_b],
                gate_offset: 0,
                gate_ld: inter,
                up: &tmp[up_b],
                up_offset: 0,
                up_ld: inter,
                out: &tmp[act],
                rows: cfg.n_expert_used,
                logical_n: inter,
                phys_n: 1280,
                round_inputs: false,
                round_output: false,
                awq: FfnAwq::None,
            }),
            "situ"
        );
        step!(cap_put(cap, gpu, "act", &tmp[act]), "capture");
        let rot = step!(
            at(gpu, &mut tmp, &[cfg.n_expert_used, 1280], "rot"),
            "alloc"
        );
        step!(
            gpu.rotate_x_mq_batched(&tmp[act], &tmp[rot], 1280, cfg.n_expert_used),
            "act rotate"
        );
        let down_exp = step!(
            at(gpu, &mut tmp, &[cfg.n_expert_used, e], "down_exp"),
            "alloc"
        );
        step!(
            gpu.gemv_mq4g256v2_moe_down_k8_indexed_batched_expanded(
                &tmp[ptr_dn],
                &tmp[topk_idx],
                &tmp[rot],
                &tmp[down_exp],
                e,
                1280,
                cfg.n_expert_used,
                1
            ),
            "down"
        );
        step!(cap_put(cap, gpu, "down_exp", &tmp[down_exp]), "capture");
        step!(cap_put(cap, gpu, "rot_b", &tmp[rot]), "capture");
        down_exp
    };
    let moe_raw = step!(at(gpu, &mut tmp, &[e], "moe_raw"), "alloc");
    step!(
        gpu.ffn_moe_combine_f32(&MoeCombine {
            order: CombineOrder::Rank,
            round_expert_outputs: false,
            round_routed_sum: false,
            round_final: false,
            down_rows: &tmp[down_exp],
            row_of_slot: None,
            topk_indices: &tmp[topk_idx],
            topk_weights: &tmp[topk_w],
            shared: None,
            routed_out: None,
            out: &tmp[moe_raw],
            rows: 1,
            hidden: e,
            top_k: cfg.n_expert_used,
            n_experts: cfg.n_experts,
        }),
        "combine"
    );
    step!(cap_put(cap, gpu, "moe_raw", &tmp[moe_raw]), "capture");
    let moe_conv = step!(at(gpu, &mut tmp, &[e], "moe_conv"), "alloc");
    step!(
        launch_conv(
            gpu,
            &tmp[moe_raw],
            &layer.mlp_post_conv,
            None,
            &gs.conv[visit],
            &tmp[moe_conv],
            // ffn-out segment starts after K, V and attn-out: 2*ekv + e
            // (was 4 * ekv, which overlapped the last 256 attn-out channels).
            2 * ekv + e,
            e,
            0,
            hd,
            1.0 / 5.0f32.sqrt()
        ),
        "moe post"
    );
    step!(cap_put(cap, gpu, "moe_conv", &tmp[moe_conv]), "capture");
    // Tail: visit_out escapes; everything else dies here. Only add/capture
    // can fail past this point — free the three survivors explicitly.
    let visit_out = match gpu.alloc_tensor(&[e], DType::F32) {
        Ok(t) => t,
        Err(e2) => {
            if let Some(p) = push.take() {
                let _ = gpu.free_tensor(p);
            }
            free_all(gpu, tmp);
            return Err(format!("inkling2 gpu fwd: alloc visit_out: {e2:?}"));
        }
    };
    if let Err(e2) = gpu.add_f32(&tmp[cur], &tmp[moe_conv], &visit_out) {
        let _ = gpu.free_tensor(visit_out);
        if let Some(p) = push.take() {
            let _ = gpu.free_tensor(p);
        }
        free_all(gpu, tmp);
        return Err(format!("inkling2 gpu fwd: moe residual: {e2:?}"));
    }
    if let Err(e2) = cap_put(cap, gpu, "visit_out", &visit_out) {
        let _ = gpu.free_tensor(visit_out);
        if let Some(p) = push.take() {
            let _ = gpu.free_tensor(p);
        }
        free_all(gpu, tmp);
        return Err(format!("inkling2 gpu fwd: capture: {e2:?}"));
    }
    free_all(gpu, tmp);
    Ok(VisitOut { visit_out, push })
}

// ---------------------------------------------------------------------------
// Token driver (mirrors forward.rs::forward_token)
// ---------------------------------------------------------------------------

/// Token-level owned tensors, freed on every path by [`drive`].
#[derive(Default)]
struct Owned {
    x: Option<GpuTensor>,
    blocks: Vec<GpuTensor>,
    prelude_x: Option<GpuTensor>,
    prelude_blocks: Vec<GpuTensor>,
    prev_blocks: Vec<GpuTensor>,
    prev_out: Option<GpuTensor>,
}

impl Owned {
    fn free(self, gpu: &mut Gpu) {
        if let Some(t) = self.x {
            let _ = gpu.free_tensor(t);
        }
        for t in self.blocks {
            let _ = gpu.free_tensor(t);
        }
        if let Some(t) = self.prelude_x {
            let _ = gpu.free_tensor(t);
        }
        for t in self.prelude_blocks {
            let _ = gpu.free_tensor(t);
        }
        for t in self.prev_blocks {
            let _ = gpu.free_tensor(t);
        }
        if let Some(t) = self.prev_out {
            let _ = gpu.free_tensor(t);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn drive(
    gpu: &mut Gpu,
    cfg: &Inkling2Config,
    gw: &Inkling2GpuWeights,
    gs: &mut Inkling2GpuState,
    token_id: u32,
    pos: usize,
    capture_visit: Option<usize>,
    cap: &mut Option<HashMap<String, Vec<f32>>>,
    trace: &mut Option<Vec<Vec<f32>>>,
) -> Result<Vec<f32>, String> {
    if gw.layers.len() != cfg.n_phys {
        return Err(format!(
            "inkling2 gpu fwd: {} layers != n_phys {}",
            gw.layers.len(),
            cfg.n_phys
        ));
    }
    if pos != gs.seq_pos {
        return Err(format!(
            "inkling2 gpu fwd: pos {pos} != seq_pos {} (out-of-order)",
            gs.seq_pos
        ));
    }
    ensure_kernels(gpu)?;
    match gs.kv_mode {
        Inkling2KvMode::F16 => {}
        Inkling2KvMode::Q8 => ensure_q8_kernels(gpu)?,
        Inkling2KvMode::Q4 => ensure_q4_kernels(gpu)?,
        Inkling2KvMode::Fwht4Lloyd4 => ensure_fwht4_lloyd4_kernels(gpu)?,
        Inkling2KvMode::Fwht3Lloyd3 => ensure_fwht3_lloyd3_kernels(gpu)?,
        Inkling2KvMode::Fwht2Lloyd2 => ensure_fwht2_lloyd2_kernels(gpu)?,
    }
    let mut o = Owned::default();
    let r = drive_body(
        gpu,
        cfg,
        gw,
        gs,
        token_id,
        pos,
        capture_visit,
        cap,
        trace,
        &mut o,
    );
    o.free(gpu);
    r
}

/// Run one visit, pushing `visit_out` to `trace` and moving the stream.
/// `take_msgs` builds the pass > 0 message tuple (or None).
/// `cap` is `Some` iff this is the captured visit (run_visit fills it).
#[allow(clippy::too_many_arguments)]
fn step_visit(
    gpu: &mut Gpu,
    cfg: &Inkling2Config,
    gw: &Inkling2GpuWeights,
    gs: &mut Inkling2GpuState,
    o: &mut Owned,
    visit: usize,
    pos: usize,
    take_msgs: Option<(usize, usize)>,
    cap: &mut Option<HashMap<String, Vec<f32>>>,
    trace: &mut Option<Vec<Vec<f32>>>,
) -> Result<(), String> {
    let phys = cfg.loop_cfg.layer_phys(visit);
    // Validate and build the message tuple before `o.x` is taken: an early
    // refusal must leave the stream owner where `drive` frees it.
    let msgs = match take_msgs {
        Some((core_i, _)) => {
            let skip = o.prelude_blocks.len() + 1;
            if o.prev_blocks.len() < skip {
                return Err(format!(
                    "inkling2 gpu fwd: pass prev_blocks {} < skip {skip}",
                    o.prev_blocks.len()
                ));
            }
            let ctrls = match &gw.layers[phys].controllers {
                Some(c) => c,
                None => {
                    return Err(format!(
                        "inkling2 gpu fwd: core layer {phys} missing controllers"
                    ));
                }
            };
            Some((
                // The bank is the previous pass's blocks after the prelude and
                // the first core block (`blocks[prelude_len + 1..]`), as in the
                // CPU reference; the mix appends `prev_out`.
                &o.prev_blocks[skip..],
                o.prev_out.as_ref().expect("prev_out"),
                &gw.cross_pass[core_i],
                ctrls,
            ))
        }
        None => None,
    };
    let x = o.x.take().expect("inkling2 gpu fwd: missing x");
    let vo = match run_visit(
        gpu,
        cfg,
        &gw.layers[phys],
        &x,
        &o.blocks,
        visit,
        phys,
        pos,
        msgs,
        gs,
        cap,
    ) {
        Ok(vo) => vo,
        Err(e) => {
            // run_visit released its own temporaries; the stream owner goes
            // back so `drive` frees it.
            o.x = Some(x);
            return Err(e);
        }
    };
    // Register every surviving owner before any fallible step.
    let trace_row = trace.as_ref().map(|_| dl(gpu, &vo.visit_out));
    if let Some(p) = vo.push {
        o.blocks.push(p);
    }
    o.x = Some(vo.visit_out);
    let freed = hip(gpu.free_tensor(x), "x free");
    if let (Some(row), Some(t)) = (trace_row, trace.as_mut()) {
        t.push(row?);
    }
    freed
}

/// Capture-swap helper: run one loop iteration capturing only when
/// `capture_visit == visit`, merging the map into `cap`.
#[allow(clippy::too_many_arguments)]
fn step_capture(
    gpu: &mut Gpu,
    cfg: &Inkling2Config,
    gw: &Inkling2GpuWeights,
    gs: &mut Inkling2GpuState,
    o: &mut Owned,
    visit: usize,
    pos: usize,
    take_msgs: Option<(usize, usize)>,
    capture_visit: Option<usize>,
    cap: &mut Option<HashMap<String, Vec<f32>>>,
    trace: &mut Option<Vec<Vec<f32>>>,
) -> Result<(), String> {
    let mut one: Option<HashMap<String, Vec<f32>>> = if capture_visit == Some(visit) {
        Some(HashMap::new())
    } else {
        None
    };
    step_visit(gpu, cfg, gw, gs, o, visit, pos, take_msgs, &mut one, trace)?;
    if let Some(m) = one {
        *cap = Some(m);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn drive_body(
    gpu: &mut Gpu,
    cfg: &Inkling2Config,
    gw: &Inkling2GpuWeights,
    gs: &mut Inkling2GpuState,
    token_id: u32,
    pos: usize,
    capture_visit: Option<usize>,
    cap: &mut Option<HashMap<String, Vec<f32>>>,
    trace: &mut Option<Vec<Vec<f32>>>,
    o: &mut Owned,
) -> Result<Vec<f32>, String> {
    let e = cfg.n_embd;
    let core_len = cfg.loop_cfg.core_end - cfg.loop_cfg.core_start;
    if gw.cross_pass.len() != core_len {
        return Err(format!(
            "inkling2 gpu fwd: {} cross_pass != core_len {core_len}",
            gw.cross_pass.len()
        ));
    }
    // Embed: host row decode (packed qt44 stays on the host by 01 design),
    // then the token RMSNorm on the device.
    let row = gw.embed_packed.row_f32(token_id)?;
    let row_bytes: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
    let emb = upload_pooled(gpu, &row_bytes, &[e], DType::F32, "embed upload")?;
    let tok = match hip(gpu.alloc_tensor(&[e], DType::F32), "tok") {
        Ok(t) => t,
        Err(msg) => {
            let _ = gpu.free_tensor(emb);
            return Err(msg);
        }
    };
    // `tok` is registered before the norm: `drive` frees it on any failure.
    o.x = Some(tok);
    let normed = hip(
        gpu.rmsnorm_f32(
            &emb,
            &gw.embed_norm,
            o.x.as_ref().expect("x"),
            cfg.rms_norm_eps,
        ),
        "embed norm",
    );
    let emb_freed = hip(gpu.free_tensor(emb), "embed free");
    normed?;
    emb_freed?;
    let mut visit = 0usize;
    // Prelude visits 0..core_start.
    for _ in 0..cfg.loop_cfg.core_start {
        step_capture(
            gpu,
            cfg,
            gw,
            gs,
            o,
            visit,
            pos,
            None,
            capture_visit,
            cap,
            trace,
        )?;
        visit += 1;
    }
    // Snapshot prelude stream for the pass resets.
    o.prelude_x = Some(dup(gpu, o.x.as_ref().expect("x"), "prelude_x")?);
    // Every drained block is freed even if a dup fails part-way.
    let src_blocks = std::mem::take(&mut o.blocks);
    let mut moved = Ok(());
    for b in src_blocks {
        if moved.is_ok() {
            match dup(gpu, &b, "prelude_block") {
                Ok(d) => o.prelude_blocks.push(d),
                Err(msg) => moved = Err(msg),
            }
        }
        let f = hip(gpu.free_tensor(b), "block free");
        if moved.is_ok() {
            moved = f;
        }
    }
    moved?;
    // prev_* seeds pass 1's bank (pass 0 itself takes no messages).
    for b in &o.prelude_blocks {
        o.prev_blocks.push(dup(gpu, b, "prev_block")?);
    }
    o.prev_out = Some(dup(gpu, o.prelude_x.as_ref().expect("x"), "prev_out")?);
    // Loop passes.
    for pass in 0..cfg.loop_cfg.num_passes {
        // Reset the stream to the prelude output.
        if let Some(x) = o.x.take() {
            hip(gpu.free_tensor(x), "x free")?;
        }
        free_owned(gpu, &mut o.blocks, "block free")?;
        o.x = Some(dup(gpu, o.prelude_x.as_ref().expect("x"), "pass x")?);
        for b in &o.prelude_blocks {
            o.blocks.push(dup(gpu, b, "pass block")?);
        }
        for i in 0..core_len {
            let take = if pass > 0 { Some((i, 0)) } else { None };
            step_capture(
                gpu,
                cfg,
                gw,
                gs,
                o,
                visit,
                pos,
                take,
                capture_visit,
                cap,
                trace,
            )?;
            visit += 1;
        }
        // prev_* for the next pass (dead after the last one — skip it).
        if pass + 1 < cfg.loop_cfg.num_passes {
            free_owned(gpu, &mut o.prev_blocks, "prev block free")?;
            for b in &o.blocks {
                o.prev_blocks.push(dup(gpu, b, "prev block")?);
            }
            if let Some(p) = o.prev_out.take() {
                hip(gpu.free_tensor(p), "prev out free")?;
            }
            o.prev_out = Some(dup(gpu, o.x.as_ref().expect("x"), "prev out")?);
        }
    }
    // Post-loop layers core_end..n_phys once (stream continues).
    for _ in cfg.loop_cfg.core_end..cfg.n_phys {
        step_capture(
            gpu,
            cfg,
            gw,
            gs,
            o,
            visit,
            pos,
            None,
            capture_visit,
            cap,
            trace,
        )?;
        visit += 1;
    }
    assert_eq!(
        visit,
        cfg.loop_cfg.n_slot(),
        "inkling2 gpu fwd: visit count"
    );
    // Final: mix the collected blocks with the output query, final RMSNorm.
    let mut ftmp = Vec::new();
    let ffail = |gpu: &mut Gpu, ftmp: Vec<GpuTensor>, msg: String| -> Result<Vec<f32>, String> {
        free_all(gpu, ftmp);
        Err(msg)
    };
    if gw.output_query.buf.size() / 4 != e {
        return Err(format!(
            "inkling2 gpu fwd: output_query len {} != {e}",
            gw.output_query.buf.size() / 4
        ));
    }
    let x = o.x.take().expect("x");
    let block_refs: Vec<&GpuTensor> = o.blocks.iter().collect();
    let mixed = match gpu_mix(
        gpu,
        &block_refs,
        &x,
        &gw.output_query,
        e,
        1,
        cfg.rms_norm_eps,
    ) {
        Ok(t) => t,
        Err(msg) => {
            let _ = gpu.free_tensor(x);
            return ffail(gpu, ftmp, msg);
        }
    };
    let _ = gpu.free_tensor(x);
    ftmp.push(mixed);
    let mi = ftmp.len() - 1;
    let final_row = match at(gpu, &mut ftmp, &[e], "final") {
        Ok(i) => i,
        Err(msg) => return ffail(gpu, ftmp, msg),
    };
    if let Err(e2) = gpu.copy_rows_strided_f32(&ftmp[mi], &ftmp[final_row], 1, e, e, e, 0, None) {
        return ffail(gpu, ftmp, format!("inkling2 gpu fwd: final row: {e2:?}"));
    }
    let hidden = match at(gpu, &mut ftmp, &[e], "hidden") {
        Ok(i) => i,
        Err(msg) => return ffail(gpu, ftmp, msg),
    };
    if let Err(e2) = gpu.rmsnorm_f32(&ftmp[final_row], &gw.norm, &ftmp[hidden], cfg.rms_norm_eps) {
        return ffail(gpu, ftmp, format!("inkling2 gpu fwd: final norm: {e2:?}"));
    }
    let logits_full = match gpu.alloc_tensor(&[cfg.vocab_size], DType::F32) {
        Ok(t) => t,
        Err(e2) => return ffail(gpu, ftmp, format!("inkling2 gpu fwd: logits alloc: {e2:?}")),
    };
    if let Err(e2) = weight_gemv(gpu, &gw.unembed, &ftmp[hidden], &logits_full) {
        let _ = gpu.free_tensor(logits_full);
        return ffail(gpu, ftmp, format!("inkling2 gpu fwd: unembed: {e2:?}"));
    }
    if let Err(e2) = gpu.logit_softcap_f32(&logits_full, cfg.vocab_size, cfg.softcap) {
        let _ = gpu.free_tensor(logits_full);
        return ffail(gpu, ftmp, format!("inkling2 gpu fwd: softcap: {e2:?}"));
    }
    let full = match dl(gpu, &logits_full) {
        Ok(v) => v,
        Err(msg) => {
            let _ = gpu.free_tensor(logits_full);
            return ffail(gpu, ftmp, msg);
        }
    };
    let _ = gpu.free_tensor(logits_full);
    free_all(gpu, ftmp);
    gs.seq_pos = pos + 1;
    Ok(full[..cfg.unpadded_vocab_size].to_vec())
}

// ---------------------------------------------------------------------------
// Public entry points (brief 05 calls forward_token_gpu)
// ---------------------------------------------------------------------------

/// One full token on the GPU: 48 visits, final mix + norm, LM head, softcap.
/// Returns host logits of length `unpadded_vocab_size`. `pos` must equal the
/// session cursor (out-of-order calls fail closed); the cursor advances by 1.
pub fn forward_token_gpu(
    bundle: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    token_id: u32,
    pos: usize,
) -> Result<Vec<f32>, String> {
    let cfg = bundle.config.clone();
    let gw = bundle
        .gpu_weights
        .as_ref()
        .ok_or("inkling2 gpu fwd: no gpu weights")?;
    let gs = bundle
        .gpu_state
        .as_mut()
        .ok_or("inkling2 gpu fwd: no gpu state")?;
    let mut cap: Option<HashMap<String, Vec<f32>>> = None;
    let mut trace: Option<Vec<Vec<f32>>> = None;
    drive(gpu, &cfg, gw, gs, token_id, pos, None, &mut cap, &mut trace)
}

/// One full token, downloading every visit's `visit_out` (48 × n_embd).
/// Gate/debug helper; same numerics as [`forward_token_gpu`].
pub fn forward_token_gpu_trace(
    bundle: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    token_id: u32,
    pos: usize,
) -> Result<(Vec<f32>, Vec<Vec<f32>>), String> {
    let cfg = bundle.config.clone();
    let gw = bundle
        .gpu_weights
        .as_ref()
        .ok_or("inkling2 gpu fwd: no gpu weights")?;
    let gs = bundle
        .gpu_state
        .as_mut()
        .ok_or("inkling2 gpu fwd: no gpu state")?;
    let mut cap: Option<HashMap<String, Vec<f32>>> = None;
    let mut trace: Option<Vec<Vec<f32>>> = Some(Vec::new());
    let logits = drive(gpu, &cfg, gw, gs, token_id, pos, None, &mut cap, &mut trace)?;
    Ok((logits, trace.expect("trace")))
}

/// One full token, downloading one visit's intermediates (CPU-debug keys).
/// Gate/debug helper; the full token still runs (state evolves per visit).
pub fn forward_token_gpu_capture(
    bundle: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    token_id: u32,
    pos: usize,
    visit: usize,
) -> Result<HashMap<String, Vec<f32>>, String> {
    let cfg = bundle.config.clone();
    let gw = bundle
        .gpu_weights
        .as_ref()
        .ok_or("inkling2 gpu fwd: no gpu weights")?;
    let gs = bundle
        .gpu_state
        .as_mut()
        .ok_or("inkling2 gpu fwd: no gpu state")?;
    let mut cap: Option<HashMap<String, Vec<f32>>> = Some(HashMap::new());
    let mut trace: Option<Vec<Vec<f32>>> = None;
    drive(
        gpu,
        &cfg,
        gw,
        gs,
        token_id,
        pos,
        Some(visit),
        &mut cap,
        &mut trace,
    )?;
    Ok(cap.expect("cap"))
}

#[cfg(test)]
mod tests {
    use crate::gpu::{SWA_WINDOW_ROWS, swa_gather_map, swa_slot, swa_window_len};

    /// Simulate `n` sequential ring writes into a tag array, as `run_visit`
    /// does (`tags[slot] = pos`), then check the gather map at `pos`.
    fn written_tags(rows: usize, n: usize) -> Vec<u32> {
        let mut tags = vec![0u32; rows];
        for pos in 0..n {
            tags[swa_slot(pos, rows)] = pos as u32;
        }
        tags
    }

    #[test]
    fn ring_is_identity_below_window() {
        // Bit-identity hard requirement: pos < 1024 keeps slot == pos and
        // dist == pos - k exactly as the pre-ring path computed them.
        for pos in [0usize, 1, 7, 512, 1023] {
            let tags = written_tags(SWA_WINDOW_ROWS, pos + 1);
            let (slots, dists) = swa_gather_map(&tags, pos, SWA_WINDOW_ROWS).unwrap();
            assert_eq!(slots.len(), pos + 1);
            for (k, (&s, &d)) in slots.iter().zip(dists.iter()).enumerate() {
                assert_eq!(s as usize, k, "pos {pos} slot {k}");
                assert_eq!(d as usize, pos - k, "pos {pos} dist {k}");
            }
        }
    }

    #[test]
    fn ring_wraps_with_true_positions() {
        // First wrap: pos 1024 evicts key 0; window is keys 1..=1024.
        let tags = written_tags(SWA_WINDOW_ROWS, 1025);
        let (slots, dists) = swa_gather_map(&tags, 1024, SWA_WINDOW_ROWS).unwrap();
        assert_eq!(slots.len(), SWA_WINDOW_ROWS);
        assert_eq!(slots[0] as usize, 1);
        assert_eq!(slots[SWA_WINDOW_ROWS - 1] as usize, 0);
        assert_eq!(dists[0] as usize, 1023);
        assert_eq!(dists[SWA_WINDOW_ROWS - 1], 0);
        // Order preserved across the physical seam: consecutive logical rows
        // are consecutive true positions.
        for w in slots.windows(2) {
            let (a, b) = (w[0] as usize, w[1] as usize);
            assert_eq!(tags[b] - tags[a], 1);
        }
        // Deep wrap: pos 2500 holds keys 1477..=2500.
        let tags = written_tags(SWA_WINDOW_ROWS, 2501);
        let (slots, dists) = swa_gather_map(&tags, 2500, SWA_WINDOW_ROWS).unwrap();
        assert_eq!(slots.len(), SWA_WINDOW_ROWS);
        assert_eq!(tags[slots[0] as usize], 1477);
        assert_eq!(tags[*slots.last().unwrap() as usize], 2500);
        assert_eq!(dists[0] as usize, 1023);
        assert_eq!(dists[dists.len() - 1], 0);
    }

    #[test]
    fn ring_window_len_caps_at_rows() {
        assert_eq!(swa_window_len(0, SWA_WINDOW_ROWS), 1);
        assert_eq!(swa_window_len(1023, SWA_WINDOW_ROWS), 1024);
        assert_eq!(swa_window_len(1024, SWA_WINDOW_ROWS), 1024);
        assert_eq!(swa_window_len(5000, SWA_WINDOW_ROWS), 1024);
        // Small rings (e.g. max_seq=64 test loads) wrap at their own size.
        assert_eq!(swa_window_len(63, 64), 64);
        assert_eq!(swa_window_len(64, 64), 64);
        assert_eq!(swa_slot(64, 64), 0);
        assert_eq!(swa_slot(65, 64), 1);
    }

    #[test]
    fn ring_tag_mismatch_fails_closed() {
        // Stale tag (skipped write) is an error, never a silent wrong gather.
        let mut tags = written_tags(SWA_WINDOW_ROWS, 1025);
        tags[swa_slot(500, SWA_WINDOW_ROWS)] = 0;
        assert!(swa_gather_map(&tags, 1024, SWA_WINDOW_ROWS).is_err());
        // Shape mismatches fail closed too.
        assert!(swa_gather_map(&tags[..100], 50, SWA_WINDOW_ROWS).is_err());
        assert!(swa_gather_map(&tags, 50, 0).is_err());
    }

    // View-cut bounds gates (upstream #1192): the reuse pool best-fit may
    // hand a LARGER buffer to an exact-size request (Kaden's case: 15704 B
    // handed to a 12288 B view). The view must take the logical prefix;
    // a SHORT buffer must fail closed with Err (503), never panic the
    // daemon, and never silently clamp. Host-only: view cuts are pure
    // pointer arithmetic + size checks, no kernel launch.
    use super::{
        ensure_fwht2_lloyd2_kernels, ensure_fwht3_lloyd3_kernels, ensure_fwht4_lloyd4_kernels,
        ensure_q4_kernels, ensure_q8_kernels, fwht128_cpu, fwht4_lloyd4_attention_reference,
        fwht4_lloyd4_dequantize_row, fwht4_lloyd4_quantize_row_f32, fwht_lloyd_attention_reference,
        fwht_lloyd_dequantize_row, fwht_lloyd_quantize_row_f32, head_view, launch_attn,
        launch_fwht_o_postinvert, launch_fwht_q_preconvert, launch_kv_write_fwht4_lloyd4_batched,
        launch_kv_write_fwht4_lloyd4_rows, launch_kv_write_fwht_lloyd_batched,
        launch_kv_write_q4_batched, launch_kv_write_q4_rows, launch_kv_write_q8_batched,
        launch_kv_write_q8_rows, packed_cache_rows, q4_quantize_row_f32, q8_dequantize_row,
        q8_quantize_row_f32, sub_buf, upload_pooled, view2, Inkling2GpuState, Inkling2KvMode,
    };
    use hip_bridge::DeviceBuffer;
    use hipfire_runtime::weight_backend::dequantize_weight_to_f32 as q4_decode;
    use rdna_compute::{DType, Gpu, GpuTensor};

    /// Fake pool buffer: host backing, never launched. Views only read the
    /// pointer + size, so no device is touched. The backing vec must stay
    /// alive while views exist (same rule as a real pool buffer).
    fn fake_tensor(backing: &[u8], shape: Vec<usize>, dtype: DType) -> GpuTensor {
        GpuTensor {
            buf: unsafe {
                DeviceBuffer::from_raw(backing.as_ptr() as *mut std::ffi::c_void, backing.len())
            },
            shape,
            dtype,
        }
    }

    #[test]
    fn view2_oversized_pool_buffer_takes_logical_prefix() {
        // Kaden's exact bytes: 15704 B buffer, 12288 B ([1, 3072]) wanted.
        let backing = vec![0xABu8; 15704];
        let t = fake_tensor(&backing, vec![3926], DType::F32);
        let v = view2(&t, 1, 3072).expect("oversized buffer must view");
        assert_eq!(v.shape, vec![1, 3072]);
        assert_eq!(v.dtype, DType::F32);
        // Prefix, not the whole buffer: slack is excluded from the view.
        assert_eq!(v.buf.size(), 12288);
        assert_eq!(v.buf.as_ptr(), t.buf.as_ptr());
    }

    #[test]
    fn view2_exact_size_unchanged() {
        // Happy path is bit-identical to the old assert-gated behavior:
        // same shape, same extent, same base.
        let backing = vec![0u8; 12288];
        let t = fake_tensor(&backing, vec![3072], DType::F32);
        let v = view2(&t, 1, 3072).expect("exact buffer must view");
        assert_eq!(v.shape, vec![1, 3072]);
        assert_eq!(v.buf.size(), 12288);
        assert_eq!(v.buf.as_ptr(), t.buf.as_ptr());
    }

    #[test]
    fn view2_short_buffer_fails_closed() {
        // One word short: Err, never a panic, never a clamped view.
        let backing = vec![0u8; 12284];
        let t = fake_tensor(&backing, vec![3071], DType::F32);
        assert!(view2(&t, 1, 3072).is_err());
    }

    #[test]
    fn view2_wrong_dtype_fails_closed() {
        let backing = vec![0u8; 12288];
        let t = fake_tensor(&backing, vec![3072], DType::F16);
        assert!(view2(&t, 1, 3072).is_err());
    }

    #[test]
    fn view2_extent_overflow_fails_closed() {
        // Checked arithmetic: no panic even in debug builds.
        let backing = vec![0u8; 16];
        let t = fake_tensor(&backing, vec![4], DType::F32);
        assert!(view2(&t, usize::MAX, usize::MAX).is_err());
    }

    #[test]
    fn sub_buf_never_clamps() {
        let backing = vec![0u8; 100];
        let t = fake_tensor(&backing, vec![25], DType::F32);
        // Exact and prefix both fine.
        assert_eq!(sub_buf(&t, 0, 100, "t").unwrap().size(), 100);
        assert_eq!(sub_buf(&t, 0, 64, "t").unwrap().size(), 64);
        assert_eq!(sub_buf(&t, 36, 64, "t").unwrap().size(), 64);
        // Short by one byte, and offset+len overflow: Err, not clamped.
        assert!(sub_buf(&t, 0, 101, "t").is_err());
        assert!(sub_buf(&t, 37, 64, "t").is_err());
        assert!(sub_buf(&t, usize::MAX, 1, "t").is_err());
    }

    #[test]
    fn q8_codec_zero_group_and_roundtrip() {
        let zero = vec![0.0f32; 128];
        let z = q8_quantize_row_f32(&zero);
        assert_eq!(z.len(), 136);
        for g in 0..4 {
            assert_eq!(
                &z[g * 34..g * 34 + 2],
                &half::f16::from_f32(1.0).to_bits().to_le_bytes()
            );
            assert!(z[g * 34 + 2..g * 34 + 34].iter().all(|&b| b == 0));
        }
        assert_eq!(q8_dequantize_row(&z, 128), zero);

        let mut x = vec![0.0f32; 128];
        x[0] = -1.0;
        x[31] = 1.0;
        let q = q8_quantize_row_f32(&x);
        assert_eq!(q[2] as i8, -127);
        assert_eq!(q[33] as i8, 127);
        let back = q8_dequantize_row(&q, 128);
        let scale = half::f16::from_bits(u16::from_le_bytes([q[0], q[1]])).to_f32();
        assert!((back[0] + 1.0).abs() <= scale);
        assert!((back[31] - 1.0).abs() <= scale);
    }

    #[test]
    fn q4_codec_constant_nibbles_and_roundtrip() {
        let zero = vec![0.0f32; 128];
        let z = q4_quantize_row_f32(&zero);
        assert_eq!(z.len(), 72);
        assert_eq!(&z[..8], &[0u8; 8]);
        assert!(z[8..].iter().all(|&b| b == 0));
        assert_eq!(q4_decode(7, &z, 128), zero);

        let constant = vec![2.5f32; 128];
        let c = q4_quantize_row_f32(&constant);
        assert_eq!(&c[..4], &0.0f32.to_le_bytes());
        assert_eq!(&c[4..8], &2.5f32.to_le_bytes());
        assert!(c[8..].iter().all(|&b| b == 0));
        assert_eq!(q4_decode(7, &c, 128), constant);

        let x: Vec<f32> = (0..128).map(|d| (d % 16) as f32).collect();
        let q = q4_quantize_row_f32(&x);
        assert_eq!(&q[..4], &1.0f32.to_le_bytes());
        assert_eq!(&q[4..8], &0.0f32.to_le_bytes());
        let expected: Vec<u8> = (0..64)
            .map(|i| (((2 * i + 1) % 16) as u8) << 4 | ((2 * i) % 16) as u8)
            .collect();
        assert_eq!(&q[8..], expected.as_slice());
        assert_eq!(q4_decode(7, &q, 128), x);

        // __float2int_rn is nearest-even: 0.5->0, 1.5->2, 2.5->2, 3.5->4.
        let mut ties = vec![0.0f32; 128];
        ties[..5].copy_from_slice(&[0.5, 1.5, 2.5, 3.5, 15.0]);
        let t = q4_quantize_row_f32(&ties);
        assert_eq!(&t[8..11], &[0x20, 0x42, 0x0f]);
    }

    #[test]
    fn fwht4_lloyd4_codec_zero_constant_and_finite_rows() {
        let zero = vec![0.0f32; 128];
        let z = fwht4_lloyd4_quantize_row_f32(&zero);
        assert_eq!(z.len(), 68);
        assert_eq!(&z[..4], &[0u8; 4]);
        assert!(z[4..].iter().all(|&b| b == 0x77));
        assert_eq!(fwht4_lloyd4_dequantize_row(&z), [0.0; 128]);

        for value in [2.5f32, -2.5f32] {
            let constant = vec![value; 128];
            let q = fwht4_lloyd4_quantize_row_f32(&constant);
            let cnorm = f32::from_le_bytes(q[..4].try_into().unwrap());
            assert!(cnorm.is_finite() && cnorm > 0.0);
            let back = fwht4_lloyd4_dequantize_row(&q);
            assert!(back.iter().all(|v| v.is_finite()));
            let back_norm = back.iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!((back_norm - value.abs() * 128.0f32.sqrt()).abs() < 1e-3);
        }

        let mut impulse = vec![0.0f32; 128];
        impulse[0] = 1.0;
        let q = fwht4_lloyd4_quantize_row_f32(&impulse);
        let signs2 = rdna_compute::gen_fwht_signs(1042, 128);
        let expected: Vec<u8> = (0..64)
            .map(|i| {
                let lo = if signs2[2 * i] > 0.0 { 11 } else { 4 };
                let hi = if signs2[2 * i + 1] > 0.0 { 11 } else { 4 };
                (hi << 4) | lo
            })
            .collect();
        assert_eq!(&q[4..], expected.as_slice());

        let x: Vec<f32> = (0..128)
            .map(|i| (((i * 7919 + 17) % 2003) as f32 / 1001.0) - 1.0)
            .collect();
        let q = fwht4_lloyd4_quantize_row_f32(&x);
        assert_eq!(q.len(), 68);
        let back = fwht4_lloyd4_dequantize_row(&q);
        assert!(back.iter().all(|v| v.is_finite()));
        let orig_norm = x.iter().map(|v| v * v).sum::<f32>().sqrt();
        let back_norm = back.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((back_norm - orig_norm).abs() <= orig_norm * 1e-5);
    }

    fn pack_fwht3_group(c: &[u8; 8]) -> [u8; 3] {
        [
            c[0] | (c[1] << 3) | (c[2] << 6),
            (c[2] >> 2) | (c[3] << 1) | (c[4] << 4) | (c[5] << 7),
            (c[5] >> 1) | (c[6] << 2) | (c[7] << 5),
        ]
    }

    #[test]
    fn fwht3_packing_owns_disjoint_24_bit_groups() {
        // Eight code-3 values are the zero-row CPU pattern. Reading the odd
        // lane as zero produces [db,06,00], which this exact group test rejects.
        assert_eq!(pack_fwht3_group(&[3; 8]), [0xdb, 0xb6, 0x6d]);
        assert_eq!(
            pack_fwht3_group(&[0, 1, 2, 3, 4, 5, 6, 7]),
            [0x88, 0xc6, 0xfa]
        );
    }

    #[test]
    fn fwht3_lloyd3_codec_zero_constant_and_finite_rows() {
        let zero = vec![0.0f32; 128];
        let z = fwht_lloyd_quantize_row_f32(&zero, 3);
        assert_eq!(z.len(), 52);
        assert_eq!(&z[..4], &[0u8; 4]);
        assert_eq!(z[4..].len(), 48);
        assert_eq!(fwht_lloyd_dequantize_row(&z, 3), [0.0; 128]);

        for value in [2.5f32, -2.5f32] {
            let q = fwht_lloyd_quantize_row_f32(&vec![value; 128], 3);
            let cnorm = f32::from_le_bytes(q[..4].try_into().unwrap());
            assert!(cnorm.is_finite() && cnorm > 0.0);
            let back = fwht_lloyd_dequantize_row(&q, 3);
            assert!(back.iter().all(|v| v.is_finite()));
            let back_norm = back.iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!((back_norm - value.abs() * 128.0f32.sqrt()).abs() < 1e-3);
        }

        let mut impulse = vec![0.0f32; 128];
        impulse[0] = 1.0;
        let q = fwht_lloyd_quantize_row_f32(&impulse, 3);
        let helper_record = fwht_lloyd_quantize_row_f32(&impulse, 3);
        assert_eq!(q, helper_record);
        assert_eq!(q.len(), 52);
        assert_eq!(&q[4..], &helper_record[4..]);
        let signs1 = rdna_compute::gen_fwht_signs(42, 128);
        let signs2 = rdna_compute::gen_fwht_signs(1042, 128);
        let mut rotated = fwht_lloyd_dequantize_row(&q, 3);
        for i in 0..128 {
            assert_eq!(rotated[i].is_sign_positive(), signs2[i].is_sign_positive());
        }
        fwht128_cpu(&mut rotated, &signs1, &signs2, true);
        assert!(rotated.iter().all(|v| v.is_finite()));
        assert!((rotated[0] - 1.0).abs() < 0.3);
        let tail = rotated[1..].iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(tail < 0.3);

        let x: Vec<f32> = (0..128)
            .map(|i| (((i * 7919 + 17) % 2003) as f32 / 1001.0) - 1.0)
            .collect();
        let q = fwht_lloyd_quantize_row_f32(&x, 3);
        let back = fwht_lloyd_dequantize_row(&q, 3);
        assert!(back.iter().all(|v| v.is_finite()));
        let orig_norm = x.iter().map(|v| v * v).sum::<f32>().sqrt();
        let back_norm = back.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((back_norm - orig_norm).abs() <= orig_norm * 1e-5);
    }

    #[test]
    fn fwht2_lloyd2_codec_zero_constant_and_finite_rows() {
        let zero = vec![0.0f32; 128];
        let z = fwht_lloyd_quantize_row_f32(&zero, 2);
        assert_eq!(z.len(), 36);
        assert_eq!(&z[..4], &[0u8; 4]);
        assert_eq!(z[4..].len(), 32);
        assert_eq!(fwht_lloyd_dequantize_row(&z, 2), [0.0; 128]);

        for value in [2.5f32, -2.5f32] {
            let q = fwht_lloyd_quantize_row_f32(&vec![value; 128], 2);
            let cnorm = f32::from_le_bytes(q[..4].try_into().unwrap());
            assert!(cnorm.is_finite() && cnorm > 0.0);
            let back = fwht_lloyd_dequantize_row(&q, 2);
            assert!(back.iter().all(|v| v.is_finite()));
            let back_norm = back.iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!((back_norm - value.abs() * 128.0f32.sqrt()).abs() < 1e-3);
        }

        let mut impulse = vec![0.0f32; 128];
        impulse[0] = 1.0;
        let q = fwht_lloyd_quantize_row_f32(&impulse, 2);
        let helper_record = fwht_lloyd_quantize_row_f32(&impulse, 2);
        assert_eq!(q, helper_record);
        assert_eq!(q.len(), 36);
        assert_eq!(&q[4..], &helper_record[4..]);
        let signs1 = rdna_compute::gen_fwht_signs(42, 128);
        let signs2 = rdna_compute::gen_fwht_signs(1042, 128);
        let mut rotated = fwht_lloyd_dequantize_row(&q, 2);
        for i in 0..128 {
            assert_eq!(rotated[i].is_sign_positive(), signs2[i].is_sign_positive());
        }
        fwht128_cpu(&mut rotated, &signs1, &signs2, true);
        assert!(rotated.iter().all(|v| v.is_finite()));
        assert!((rotated[0] - 1.0).abs() < 0.3);
        let tail = rotated[1..].iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(tail < 0.3);

        let x: Vec<f32> = (0..128)
            .map(|i| (((i * 7919 + 17) % 2003) as f32 / 1001.0) - 1.0)
            .collect();
        let q = fwht_lloyd_quantize_row_f32(&x, 2);
        let back = fwht_lloyd_dequantize_row(&q, 2);
        assert!(back.iter().all(|v| v.is_finite()));
        let orig_norm = x.iter().map(|v| v * v).sum::<f32>().sqrt();
        let back_norm = back.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((back_norm - orig_norm).abs() <= orig_norm * 1e-5);
    }

    fn check_fwht_lloyd_cpu_attention(bits: usize, row_bytes: usize) {
        let signs1 = rdna_compute::gen_fwht_signs(42, 128);
        let signs2 = rdna_compute::gen_fwht_signs(1042, 128);
        let mut k_cache = vec![Vec::new(); 8];
        let mut v_cache = vec![Vec::new(); 8];
        for h in 0..8 {
            for row in 0..2 {
                let k: Vec<f32> = (0..128)
                    .map(|d| (((h * 128 + d) * 7919 + row * 101 + 17) % 2003) as f32 / 1001.0 - 1.0)
                    .collect();
                let v: Vec<f32> = (0..128)
                    .map(|d| (((h * 128 + d) * 3571 + row * 211 + 29) % 2017) as f32 / 1008.5 - 1.0)
                    .collect();
                k_cache[h].extend_from_slice(&fwht_lloyd_quantize_row_f32(&k, bits));
                v_cache[h].extend_from_slice(&fwht_lloyd_quantize_row_f32(&v, bits));
            }
        }
        let slots = [1i32, -1, 0, 2, i32::MAX];
        let mut q = vec![0.0f32; 24 * 128];
        let mut bias = vec![0.0f32; 24 * slots.len()];
        for h in 0..24 {
            for d in 0..128 {
                q[h * 128 + d] = (((h * 128 + d) * 613 + 31) % 1021) as f32 / 510.5 - 1.0;
            }
            for k in 0..slots.len() {
                bias[h * slots.len() + k] = (((h * 17 + k * 13) % 101) as f32 / 50.0) - 1.0;
            }
        }
        let got = fwht_lloyd_attention_reference(
            &q, &k_cache, &v_cache, &bias, &slots, 2, row_bytes, bits,
        );
        let mut want = vec![0.0f32; 24 * 128];
        let inv_sqrt_d = 1.0f32 / 128.0f32.sqrt();
        for h in 0..24 {
            let kvh = h / 3;
            let mut m = 0.0f32;
            let mut l = 1.0f32;
            let mut o = [0.0f32; 128];
            for (k, &slot) in slots.iter().enumerate() {
                if slot < 0 || slot as usize >= 2 {
                    continue;
                }
                let slot = slot as usize;
                let mut kr = fwht_lloyd_dequantize_row(
                    &k_cache[kvh][slot * row_bytes..(slot + 1) * row_bytes],
                    bits,
                );
                let mut vr = fwht_lloyd_dequantize_row(
                    &v_cache[kvh][slot * row_bytes..(slot + 1) * row_bytes],
                    bits,
                );
                fwht128_cpu(&mut kr, &signs1, &signs2, true);
                fwht128_cpu(&mut vr, &signs1, &signs2, true);
                let dot = (0..128).map(|d| q[h * 128 + d] * kr[d]).sum::<f32>();
                let score = dot * inv_sqrt_d + bias[h * slots.len() + k];
                let m_new = m.max(score);
                let a = (m - m_new).exp();
                let e = (score - m_new).exp();
                l = l * a + e;
                for d in 0..128 {
                    o[d] = o[d] * a + e * vr[d];
                }
                m = m_new;
            }
            want[h * 128..(h + 1) * 128].copy_from_slice(&o.map(|v| v / l));
        }
        let max_diff = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(got.iter().all(|v| v.is_finite()));
        assert!(max_diff <= 1e-4, "rotated attention max diff {max_diff}");
    }

    #[test]
    fn fwht3_lloyd3_cpu_attention_matches_natural_domain_reference() {
        check_fwht_lloyd_cpu_attention(3, 52);
    }

    #[test]
    fn fwht2_lloyd2_cpu_attention_matches_natural_domain_reference() {
        check_fwht_lloyd_cpu_attention(2, 36);
    }

    #[test]
    fn fwht128_cpu_forward_inverse_roundtrip() {
        let signs1 = rdna_compute::gen_fwht_signs(42, 128);
        let signs2 = rdna_compute::gen_fwht_signs(1042, 128);
        let mut x = [0.0f32; 128];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i * 613 + 31) % 1021) as f32 / 510.5 - 1.0;
        }
        let orig = x;
        fwht128_cpu(&mut x, &signs1, &signs2, false);
        fwht128_cpu(&mut x, &signs1, &signs2, true);
        let err = x
            .iter()
            .zip(orig.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(err < 1e-4, "D128 FWHT roundtrip error {err}");
    }

    #[test]
    fn fwht4_lloyd4_cpu_attention_matches_natural_domain_reference() {
        let signs1 = rdna_compute::gen_fwht_signs(42, 128);
        let signs2 = rdna_compute::gen_fwht_signs(1042, 128);
        let mut k_cache = vec![Vec::new(); 8];
        let mut v_cache = vec![Vec::new(); 8];
        for h in 0..8 {
            for row in 0..2 {
                let k: Vec<f32> = (0..128)
                    .map(|d| (((h * 128 + d) * 7919 + row * 101 + 17) % 2003) as f32 / 1001.0 - 1.0)
                    .collect();
                let v: Vec<f32> = (0..128)
                    .map(|d| (((h * 128 + d) * 3571 + row * 211 + 29) % 2017) as f32 / 1008.5 - 1.0)
                    .collect();
                k_cache[h].extend_from_slice(&fwht4_lloyd4_quantize_row_f32(&k));
                v_cache[h].extend_from_slice(&fwht4_lloyd4_quantize_row_f32(&v));
            }
        }
        let slots = [1i32, -1, 0, 2, i32::MAX];
        let mut q = vec![0.0f32; 24 * 128];
        let mut bias = vec![0.0f32; 24 * slots.len()];
        for h in 0..24 {
            for d in 0..128 {
                q[h * 128 + d] = (((h * 128 + d) * 613 + 31) % 1021) as f32 / 510.5 - 1.0;
            }
            for k in 0..slots.len() {
                bias[h * slots.len() + k] = (((h * 17 + k * 13) % 101) as f32 / 50.0) - 1.0;
            }
        }
        let got = fwht4_lloyd4_attention_reference(&q, &k_cache, &v_cache, &bias, &slots, 2);
        let mut want = vec![0.0f32; 24 * 128];
        let inv_sqrt_d = 1.0f32 / 128.0f32.sqrt();
        for h in 0..24 {
            let kvh = h / 3;
            let mut m = 0.0f32;
            let mut l = 1.0f32;
            let mut o = [0.0f32; 128];
            for (k, &slot) in slots.iter().enumerate() {
                if slot < 0 || slot as usize >= 2 {
                    continue;
                }
                let slot = slot as usize;
                let mut kr = fwht4_lloyd4_dequantize_row(&k_cache[kvh][slot * 68..(slot + 1) * 68]);
                let mut vr = fwht4_lloyd4_dequantize_row(&v_cache[kvh][slot * 68..(slot + 1) * 68]);
                fwht128_cpu(&mut kr, &signs1, &signs2, true);
                fwht128_cpu(&mut vr, &signs1, &signs2, true);
                let dot = (0..128).map(|d| q[h * 128 + d] * kr[d]).sum::<f32>();
                let score = dot * inv_sqrt_d + bias[h * slots.len() + k];
                let m_new = m.max(score);
                let a = (m - m_new).exp();
                let e = (score - m_new).exp();
                l = l * a + e;
                for d in 0..128 {
                    o[d] = o[d] * a + e * vr[d];
                }
                m = m_new;
            }
            want[h * 128..(h + 1) * 128].copy_from_slice(&o.map(|v| v / l));
        }
        let max_diff = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(got.iter().all(|v| v.is_finite()));
        assert!(max_diff <= 1e-4, "rotated attention max diff {max_diff}");
    }

    #[test]
    fn packed_cache_rows_uses_minimum_logical_extent() {
        let tensor = |rows: usize| {
            let mut t = GpuTensor::null_for_test();
            t.shape = vec![rows * 136];
            t.dtype = DType::Q8_0;
            t
        };
        let k = vec![tensor(2), tensor(3)];
        let v = vec![tensor(4), tensor(1)];
        assert_eq!(packed_cache_rows(&k, &v, 136), Some(1));
        assert_eq!(packed_cache_rows(&k, &v, 0), None);
        // The hardware bad-slot gate uses this bound: -1 and 1 are absent,
        // while 0 is the only admitted physical row in this fixture.
        let cache_rows = packed_cache_rows(&k, &v, 136).unwrap() as i32;
        assert!(!(-1 >= 0 && -1 < cache_rows));
        assert!(0 >= 0 && 0 < cache_rows);
        assert!(!(cache_rows >= 0 && cache_rows < cache_rows));

        let q4_tensor = |rows: usize| {
            let mut t = GpuTensor::null_for_test();
            t.shape = vec![rows * 72];
            t.dtype = DType::Raw;
            t
        };
        let k = vec![q4_tensor(2), q4_tensor(3)];
        let v = vec![q4_tensor(4), q4_tensor(1)];
        assert_eq!(packed_cache_rows(&k, &v, 72), Some(1));

        let fwht_tensor = |rows: usize| {
            let mut t = GpuTensor::null_for_test();
            t.shape = vec![rows * 68];
            t.dtype = DType::Raw;
            t
        };
        let k = vec![fwht_tensor(2), fwht_tensor(3)];
        let v = vec![fwht_tensor(4), fwht_tensor(1)];
        assert_eq!(packed_cache_rows(&k, &v, 68), Some(1));

        let fwht3_tensor = |rows: usize| {
            let mut t = GpuTensor::null_for_test();
            t.shape = vec![rows * 52];
            t.dtype = DType::Raw;
            t
        };
        let k = vec![fwht3_tensor(2), fwht3_tensor(3)];
        let v = vec![fwht3_tensor(4), fwht3_tensor(1)];
        assert_eq!(packed_cache_rows(&k, &v, 52), Some(1));

        let fwht2_tensor = |rows: usize| {
            let mut t = GpuTensor::null_for_test();
            t.shape = vec![rows * 36];
            t.dtype = DType::Raw;
            t
        };
        let k = vec![fwht2_tensor(2), fwht2_tensor(3)];
        let v = vec![fwht2_tensor(4), fwht2_tensor(1)];
        assert_eq!(packed_cache_rows(&k, &v, 36), Some(1));
    }

    const Q4_FA2_HEADS: usize = 24;
    const Q4_FA2_KV_HEADS: usize = 8;
    const Q4_FA2_DIM: usize = 128;
    const Q4_FA2_ROW_BYTES: usize = 72;
    const Q4_FA2_NREL: usize = 16;
    const Q4_FA2_EXTENT: usize = 1024;
    const Q4_FA2_MAX_SPLITS: usize = 32;
    const Q4_FA2_BAR: f32 = 1e-5;

    struct Q4Fa2Planes {
        k: Vec<GpuTensor>,
        v: Vec<GpuTensor>,
    }

    impl Q4Fa2Planes {
        fn new(gpu: &mut Gpu, rows: usize) -> Self {
            let row = |h: usize, slot: usize, side: usize| {
                (0..Q4_FA2_DIM)
                    .map(|d| {
                        ((h * 131 + slot * 17 + side * 977 + d * 13) % 2003) as f32 / 1001.0 - 1.0
                    })
                    .collect::<Vec<_>>()
            };
            let mut k = Vec::with_capacity(Q4_FA2_KV_HEADS);
            let mut v = Vec::with_capacity(Q4_FA2_KV_HEADS);
            for h in 0..Q4_FA2_KV_HEADS {
                let mut kb = Vec::with_capacity(rows * Q4_FA2_ROW_BYTES);
                let mut vb = Vec::with_capacity(rows * Q4_FA2_ROW_BYTES);
                for slot in 0..rows {
                    kb.extend(q4_quantize_row_f32(&row(h, slot, 0)));
                    vb.extend(q4_quantize_row_f32(&row(h, slot, 1)));
                }
                k.push(
                    upload_pooled(gpu, &kb, &[kb.len()], DType::Raw, "Q4 FA2 K plane")
                        .expect("Q4 FA2 K plane"),
                );
                v.push(
                    upload_pooled(gpu, &vb, &[vb.len()], DType::Raw, "Q4 FA2 V plane")
                        .expect("Q4 FA2 V plane"),
                );
            }
            Self { k, v }
        }

        fn free(self, gpu: &mut Gpu) {
            for t in self.k.into_iter().chain(self.v) {
                gpu.free_tensor(t).expect("free Q4 FA2 plane");
            }
        }
    }

    struct Q4Fa2Scratch {
        lse: GpuTensor,
        oacc: GpuTensor,
        out: GpuTensor,
    }

    impl Q4Fa2Scratch {
        fn new(gpu: &mut Gpu) -> Self {
            Self {
                lse: gpu
                    .alloc_tensor(&[Q4_FA2_MAX_SPLITS * Q4_FA2_HEADS], DType::F32)
                    .unwrap(),
                oacc: gpu
                    .alloc_tensor(&[Q4_FA2_MAX_SPLITS * Q4_FA2_HEADS * Q4_FA2_DIM], DType::F32)
                    .unwrap(),
                out: gpu
                    .alloc_tensor(&[Q4_FA2_HEADS, Q4_FA2_DIM], DType::F32)
                    .unwrap(),
            }
        }

        fn poison(&self, gpu: &Gpu, tag: u32) -> (Vec<f32>, Vec<f32>) {
            let poison = |len: usize, salt: u32| {
                (0..len)
                    .map(|i| {
                        f32::from_bits(
                            0x7fc0_0000u32
                                | ((i as u32).wrapping_mul(2_654_435_761) ^ tag ^ salt)
                                    & 0x003f_ffff,
                        )
                    })
                    .collect::<Vec<_>>()
            };
            let lse = poison(Q4_FA2_MAX_SPLITS * Q4_FA2_HEADS, 0x5555_5555);
            let oacc = poison(Q4_FA2_MAX_SPLITS * Q4_FA2_HEADS * Q4_FA2_DIM, 0xaaaa_aaaa);
            put_f32(gpu, &self.lse, &lse);
            put_f32(gpu, &self.oacc, &oacc);
            (lse, oacc)
        }

        fn free(self, gpu: &mut Gpu) {
            for t in [self.lse, self.oacc, self.out] {
                gpu.free_tensor(t).expect("free Q4 FA2 scratch");
            }
        }
    }

    fn put_f32(gpu: &Gpu, t: &GpuTensor, values: &[f32]) {
        let bytes = values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        gpu.memcpy_htod_auto(&t.buf, &bytes).expect("htod f32");
    }

    fn get_f32(gpu: &Gpu, t: &GpuTensor) -> Vec<f32> {
        gpu.hip.device_synchronize().expect("sync");
        gpu.download_f32(t).expect("dtoh f32")
    }

    fn raw_i32(gpu: &Gpu, values: &[i32]) -> GpuTensor {
        let bytes = values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        gpu.upload_raw(&bytes, &[bytes.len()])
            .expect("upload i32 map")
    }

    fn q4_fa2_bias(
        gpu: &mut Gpu,
        rel: &GpuTensor,
        table: &GpuTensor,
        sink: &GpuTensor,
        dists: &GpuTensor,
        n: usize,
    ) -> GpuTensor {
        let bias = gpu
            .alloc_tensor(&[Q4_FA2_HEADS, n], DType::F32)
            .expect("alloc Q4 FA2 bias");
        gpu.inkling2_rel_bias_gather_f32(
            rel,
            table,
            sink,
            dists,
            &bias,
            Q4_FA2_NREL,
            Q4_FA2_HEADS,
            Q4_FA2_EXTENT,
            n,
        )
        .expect("gather Q4 FA2 bias");
        bias
    }

    fn q4_fa2_scalar(
        gpu: &mut Gpu,
        planes: &Q4Fa2Planes,
        q: &GpuTensor,
        bias: &GpuTensor,
        slots: &GpuTensor,
        out: &GpuTensor,
        n: usize,
    ) -> Vec<f32> {
        launch_attn(
            gpu,
            q,
            &planes.k,
            &planes.v,
            bias,
            slots,
            out,
            n,
            Q4_FA2_HEADS,
            Q4_FA2_DIM,
            Inkling2KvMode::Q4,
        )
        .expect("scalar Q4 attention");
        get_f32(gpu, out)
    }

    fn q4_fa2_rows(
        gpu: &mut Gpu,
        planes: &Q4Fa2Planes,
        q: &GpuTensor,
        bias: &GpuTensor,
        slots: &GpuTensor,
        scratch: &Q4Fa2Scratch,
        n: usize,
        splits: usize,
        tag: u32,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        use rdna_compute::inkling2_attention::Fa2Bias;

        scratch.poison(gpu, tag);
        gpu.inkling2_attn_decode_fa2_q4_kt64(
            q,
            &planes.k,
            &planes.v,
            Fa2Bias::Rows(bias),
            slots,
            &scratch.lse,
            &scratch.oacc,
            &scratch.out,
            n,
            splits,
        )
        .expect("Q4 KT64 Rows");
        let lse = get_f32(gpu, &scratch.lse);
        let oacc = get_f32(gpu, &scratch.oacc);
        (
            get_f32(gpu, &scratch.out),
            lse[..splits * Q4_FA2_HEADS].to_vec(),
            oacc[..splits * Q4_FA2_HEADS * Q4_FA2_DIM].to_vec(),
        )
    }

    fn q4_fa2_relb(
        gpu: &mut Gpu,
        planes: &Q4Fa2Planes,
        q: &GpuTensor,
        rel: &GpuTensor,
        table: &GpuTensor,
        sink: &GpuTensor,
        dists: &GpuTensor,
        slots: &GpuTensor,
        scratch: &Q4Fa2Scratch,
        n: usize,
        splits: usize,
        tag: u32,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        use rdna_compute::inkling2_attention::Fa2Bias;

        scratch.poison(gpu, tag);
        gpu.inkling2_attn_decode_fa2_q4_kt64(
            q,
            &planes.k,
            &planes.v,
            Fa2Bias::Rel {
                rel,
                table,
                sink,
                dists,
                n_rel: Q4_FA2_NREL,
                n_extent: Q4_FA2_EXTENT,
            },
            slots,
            &scratch.lse,
            &scratch.oacc,
            &scratch.out,
            n,
            splits,
        )
        .expect("Q4 KT64 RELB");
        let lse = get_f32(gpu, &scratch.lse);
        let oacc = get_f32(gpu, &scratch.oacc);
        (
            get_f32(gpu, &scratch.out),
            lse[..splits * Q4_FA2_HEADS].to_vec(),
            oacc[..splits * Q4_FA2_HEADS * Q4_FA2_DIM].to_vec(),
        )
    }

    fn q4_fa2_pos(
        gpu: &mut Gpu,
        planes: &Q4Fa2Planes,
        q: &GpuTensor,
        rel: &GpuTensor,
        table: &GpuTensor,
        sink: &GpuTensor,
        pos: &GpuTensor,
        scratch: &Q4Fa2Scratch,
        cap: usize,
        tag: u32,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        use rdna_compute::inkling2_attention::Inkling2Fa2DecodePos;
        use rdna_compute::inkling2_fuse_post::Inkling2DecodeAddr;

        let poison = scratch.poison(gpu, tag);
        gpu.inkling2_attn_decode_fa2_q4_kt64_pos(&Inkling2Fa2DecodePos {
            q,
            k_cache: &planes.k,
            v_cache: &planes.v,
            rel,
            table,
            sink,
            lse: &scratch.lse,
            oacc: &scratch.oacc,
            out: &scratch.out,
            addr: Inkling2DecodeAddr {
                pos,
                ring_rows: 1024u32,
            },
            n_rel: Q4_FA2_NREL,
            n_extent: Q4_FA2_EXTENT,
            split_cap: cap,
        })
        .expect("Q4 KT64 POS");
        (
            get_f32(gpu, &scratch.out),
            get_f32(gpu, &scratch.lse),
            get_f32(gpu, &scratch.oacc),
            poison.0,
            poison.1,
        )
    }

    fn q4_fa2_assert_close(what: &str, got: &[f32], scalar: &[f32]) -> f32 {
        assert_eq!(got.len(), scalar.len(), "{what}: length");
        assert!(got.iter().all(|v| v.is_finite()), "{what}: FA2 non-finite");
        assert!(
            scalar.iter().all(|v| v.is_finite()),
            "{what}: scalar Q4 non-finite"
        );
        let worst = got
            .iter()
            .zip(scalar)
            .map(|(g, s)| (g - s).abs())
            .fold(0.0f32, f32::max);
        assert!(
            worst <= Q4_FA2_BAR,
            "{what}: max |FA2-scalar Q4| {worst:.3e}"
        );
        worst
    }

    fn q4_fa2_check_neutral_record(what: &str, split: usize, lse: &[f32], oacc: &[f32]) {
        for h in 0..Q4_FA2_HEADS {
            let rec = split * Q4_FA2_HEADS + h;
            assert_eq!(lse[rec], f32::NEG_INFINITY, "{what}: split {split} h {h}");
            let row = &oacc[rec * Q4_FA2_DIM..(rec + 1) * Q4_FA2_DIM];
            assert!(row.iter().all(|&v| v == 0.0), "{what}: split {split} h {h}");
        }
    }

    fn q4_fa2_check_empty_splits(what: &str, n: usize, splits: usize, lse: &[f32], oacc: &[f32]) {
        let tiles = n.div_ceil(64);
        let per = tiles.div_ceil(splits);
        for split in 0..splits {
            if split * per < tiles {
                continue;
            }
            q4_fa2_check_neutral_record(what, split, lse, oacc);
        }
    }

    #[test]
    #[ignore = "requires gfx1100 or gfx1151 and the HIP toolchain"]
    fn gpu_q4_fa2_kt64_matches_scalar_q4_maps_wrap_bad_slots_and_empty_splits() {
        use rdna_compute::inkling2_attention::inkling2_attn_fa2_splits;

        let mut gpu = Gpu::init().expect("GPU required");
        assert!(
            matches!(gpu.arch.as_str(), "gfx1100" | "gfx1151"),
            "Q4 FA2 oracle requires gfx1100/gfx1151, got {}",
            gpu.arch
        );
        ensure_q4_kernels(&mut gpu).expect("scalar Q4 kernels");
        let planes = Q4Fa2Planes::new(&mut gpu, 1024);
        let scratch = Q4Fa2Scratch::new(&mut gpu);
        let scalar_out = gpu
            .alloc_tensor(&[Q4_FA2_HEADS, Q4_FA2_DIM], DType::F32)
            .unwrap();
        let host_q = (0..Q4_FA2_HEADS * Q4_FA2_DIM)
            .map(|i| ((i * 613 + 31) % 1021) as f32 / 510.5 - 1.0)
            .collect::<Vec<_>>();
        let host_rel = (0..Q4_FA2_HEADS * Q4_FA2_NREL)
            .map(|i| ((i * 37 + 11) % 101) as f32 / 50.0 - 1.0)
            .collect::<Vec<_>>();
        let host_table = (0..Q4_FA2_NREL * Q4_FA2_EXTENT)
            .map(|i| ((i * 17 + 7) % 127) as f32 / 127.0 - 0.5)
            .collect::<Vec<_>>();
        let host_sink = (0..Q4_FA2_HEADS)
            .map(|h| ((h * 29 + 3) % 101) as f32 / 50.0 - 1.0)
            .collect::<Vec<_>>();
        let q = gpu
            .upload_f32(&host_q, &[Q4_FA2_HEADS, Q4_FA2_DIM])
            .unwrap();
        let rel = gpu
            .upload_f32(&host_rel, &[Q4_FA2_HEADS, Q4_FA2_NREL])
            .unwrap();
        let table = gpu
            .upload_f32(&host_table, &[Q4_FA2_NREL, Q4_FA2_EXTENT])
            .unwrap();
        let sink = gpu.upload_f32(&host_sink, &[Q4_FA2_HEADS]).unwrap();

        let mut cases = vec![
            (
                "kt-tail",
                65usize,
                2usize,
                (0..65).map(|v| v as i32).collect::<Vec<_>>(),
            ),
            (
                "reversed",
                257,
                8,
                (0..257).rev().map(|v| v as i32).collect::<Vec<_>>(),
            ),
            (
                "pre-wrap-1023",
                1023,
                8,
                (0..1023).map(|v| v as i32).collect::<Vec<_>>(),
            ),
            (
                "wrap-1024",
                1024,
                8,
                (0..1024).map(|v| v as i32).collect::<Vec<_>>(),
            ),
            (
                "post-wrap-1024",
                1024,
                8,
                (1..=1024).map(|v| (v % 1024) as i32).collect::<Vec<_>>(),
            ),
        ];
        let mut bad = (0..65).map(|v| v as i32).collect::<Vec<_>>();
        bad[0] = -1;
        bad[31] = 1024;
        bad[32] = i32::MAX;
        bad[64] = -7;
        cases.push(("bad-slots", 65, 2, bad));
        cases.push(("all-invalid", 33, 2, vec![-1; 33]));
        cases.push(("empty-splits", 1, 32, vec![0]));

        let mut worst = 0.0f32;
        for (i, (name, n, splits, slots)) in cases.iter().enumerate() {
            let dists = (0..*n).rev().map(|v| v as i32).collect::<Vec<_>>();
            let d_slots = raw_i32(&gpu, slots);
            let d_dists = raw_i32(&gpu, &dists);
            let bias = q4_fa2_bias(&mut gpu, &rel, &table, &sink, &d_dists, *n);
            let scalar = q4_fa2_scalar(&mut gpu, &planes, &q, &bias, &d_slots, &scalar_out, *n);
            let rows = q4_fa2_rows(
                &mut gpu,
                &planes,
                &q,
                &bias,
                &d_slots,
                &scratch,
                *n,
                *splits,
                0x9400_0000 + i as u32 * 2,
            );
            let relb = q4_fa2_relb(
                &mut gpu,
                &planes,
                &q,
                &rel,
                &table,
                &sink,
                &d_dists,
                &d_slots,
                &scratch,
                *n,
                *splits,
                0x9400_0001 + i as u32 * 2,
            );
            assert_eq!(rows.0, relb.0, "{name}: Rows vs RELB out");
            assert_eq!(rows.1, relb.1, "{name}: Rows vs RELB lse");
            assert_eq!(rows.2, relb.2, "{name}: Rows vs RELB oacc");
            let case_worst = q4_fa2_assert_close(name, &rows.0, &scalar);
            worst = worst.max(case_worst);
            q4_fa2_check_empty_splits(name, *n, *splits, &rows.1, &rows.2);
            if *name == "bad-slots" {
                q4_fa2_check_neutral_record("bad-slot all-invalid partition", 1, &rows.1, &rows.2);
            }
            if *name == "all-invalid" {
                q4_fa2_check_neutral_record("all-invalid live partition", 0, &rows.1, &rows.2);
                assert!(rows.0.iter().all(|&v| v == 0.0), "all-invalid sink");
            }
            eprintln!("Q4 FA2 map {name}: n={n} splits={splits} worst={case_worst:.3e}");
            for t in [d_slots, d_dists, bias] {
                gpu.free_tensor(t).unwrap();
            }
        }

        for pos_value in [1022usize, 1023, 1024, 2047] {
            let n = (pos_value + 1).min(1024);
            let start = pos_value + 1 - n;
            let slots = (0..n)
                .map(|j| ((start + j) % 1024) as i32)
                .collect::<Vec<_>>();
            let dists = (0..n).rev().map(|v| v as i32).collect::<Vec<_>>();
            let d_slots = raw_i32(&gpu, &slots);
            let d_dists = raw_i32(&gpu, &dists);
            let bias = q4_fa2_bias(&mut gpu, &rel, &table, &sink, &d_dists, n);
            let scalar = q4_fa2_scalar(&mut gpu, &planes, &q, &bias, &d_slots, &scalar_out, n);
            let mut pos_bytes = vec![0xabu8; 16];
            pos_bytes[..4].copy_from_slice(&(pos_value as u32).to_le_bytes());
            let d_pos = gpu.upload_raw(&pos_bytes, &[pos_bytes.len()]).unwrap();
            let cap = Q4_FA2_MAX_SPLITS;
            let pos = q4_fa2_pos(
                &mut gpu,
                &planes,
                &q,
                &rel,
                &table,
                &sink,
                &d_pos,
                &scratch,
                cap,
                0x9500_0000 + pos_value as u32,
            );
            let case_worst = q4_fa2_assert_close("POS", &pos.0, &scalar);
            worst = worst.max(case_worst);
            let live = inkling2_attn_fa2_splits(n);
            assert_eq!(
                pos.1[live * Q4_FA2_HEADS..]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                pos.3[live * Q4_FA2_HEADS..]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                pos.2[live * Q4_FA2_HEADS * Q4_FA2_DIM..]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                pos.4[live * Q4_FA2_HEADS * Q4_FA2_DIM..]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
            eprintln!("Q4 FA2 POS pos={pos_value} n={n} live={live} worst={case_worst:.3e}");
            for t in [d_slots, d_dists, bias, d_pos] {
                gpu.free_tensor(t).unwrap();
            }
        }
        eprintln!("Q4 FA2 vs scalar Q4: PASS worst={worst:.3e} bar={Q4_FA2_BAR:.3e}");

        for t in [scalar_out, q, rel, table, sink] {
            gpu.free_tensor(t).unwrap();
        }
        scratch.free(&mut gpu);
        planes.free(&mut gpu);
    }

    const FWHT4_FA2_HEADS: usize = 24;
    const FWHT4_FA2_KV_HEADS: usize = 8;
    const FWHT4_FA2_DIM: usize = 128;
    const FWHT4_FA2_ROW_BYTES: usize = 68;
    const FWHT4_FA2_NREL: usize = 16;
    const FWHT4_FA2_EXTENT: usize = 1024;
    const FWHT4_FA2_MAX_SPLITS: usize = 32;
    const FWHT4_FA2_BAR: f32 = 1e-4;

    struct Fwht4Fa2Planes {
        k: Vec<GpuTensor>,
        v: Vec<GpuTensor>,
    }

    impl Fwht4Fa2Planes {
        fn new(gpu: &mut Gpu, rows: usize) -> Self {
            let row = |h: usize, slot: usize, side: usize| {
                (0..FWHT4_FA2_DIM)
                    .map(|d| {
                        ((h * 131 + slot * 17 + side * 977 + d * 13) % 2003) as f32 / 1001.0 - 1.0
                    })
                    .collect::<Vec<_>>()
            };
            let mut k = Vec::with_capacity(FWHT4_FA2_KV_HEADS);
            let mut v = Vec::with_capacity(FWHT4_FA2_KV_HEADS);
            for h in 0..FWHT4_FA2_KV_HEADS {
                let mut kb = Vec::with_capacity(rows * FWHT4_FA2_ROW_BYTES);
                let mut vb = Vec::with_capacity(rows * FWHT4_FA2_ROW_BYTES);
                for slot in 0..rows {
                    kb.extend(fwht4_lloyd4_quantize_row_f32(&row(h, slot, 0)));
                    vb.extend(fwht4_lloyd4_quantize_row_f32(&row(h, slot, 1)));
                }
                k.push(
                    upload_pooled(gpu, &kb, &[kb.len()], DType::Raw, "FWHT4 FA2 K plane")
                        .expect("FWHT4 FA2 K plane"),
                );
                v.push(
                    upload_pooled(gpu, &vb, &[vb.len()], DType::Raw, "FWHT4 FA2 V plane")
                        .expect("FWHT4 FA2 V plane"),
                );
            }
            Self { k, v }
        }

        fn free(self, gpu: &mut Gpu) {
            for t in self.k.into_iter().chain(self.v) {
                gpu.free_tensor(t).expect("free FWHT4 FA2 plane");
            }
        }
    }

    struct Fwht4Fa2Scratch {
        lse: GpuTensor,
        oacc: GpuTensor,
        out: GpuTensor,
    }

    impl Fwht4Fa2Scratch {
        fn new(gpu: &mut Gpu) -> Self {
            Self {
                lse: gpu
                    .alloc_tensor(&[FWHT4_FA2_MAX_SPLITS * FWHT4_FA2_HEADS], DType::F32)
                    .unwrap(),
                oacc: gpu
                    .alloc_tensor(
                        &[FWHT4_FA2_MAX_SPLITS * FWHT4_FA2_HEADS * FWHT4_FA2_DIM],
                        DType::F32,
                    )
                    .unwrap(),
                out: gpu
                    .alloc_tensor(&[FWHT4_FA2_HEADS, FWHT4_FA2_DIM], DType::F32)
                    .unwrap(),
            }
        }

        fn poison(&self, gpu: &Gpu, tag: u32) -> (Vec<f32>, Vec<f32>) {
            let poison = |len: usize, salt: u32| {
                (0..len)
                    .map(|i| {
                        f32::from_bits(
                            0x7fc0_0000u32
                                | ((i as u32).wrapping_mul(2_654_435_761) ^ tag ^ salt)
                                    & 0x003f_ffff,
                        )
                    })
                    .collect::<Vec<_>>()
            };
            let lse = poison(FWHT4_FA2_MAX_SPLITS * FWHT4_FA2_HEADS, 0x5555_5555);
            let oacc = poison(
                FWHT4_FA2_MAX_SPLITS * FWHT4_FA2_HEADS * FWHT4_FA2_DIM,
                0xaaaa_aaaa,
            );
            put_f32(gpu, &self.lse, &lse);
            put_f32(gpu, &self.oacc, &oacc);
            (lse, oacc)
        }

        fn free(self, gpu: &mut Gpu) {
            for t in [self.lse, self.oacc, self.out] {
                gpu.free_tensor(t).expect("free FWHT4 FA2 scratch");
            }
        }
    }

    fn fwht4_fa2_bias(
        gpu: &mut Gpu,
        rel: &GpuTensor,
        table: &GpuTensor,
        sink: &GpuTensor,
        dists: &GpuTensor,
        n: usize,
    ) -> GpuTensor {
        let bias = gpu
            .alloc_tensor(&[FWHT4_FA2_HEADS, n], DType::F32)
            .expect("alloc FWHT4 FA2 bias");
        gpu.inkling2_rel_bias_gather_f32(
            rel,
            table,
            sink,
            dists,
            &bias,
            FWHT4_FA2_NREL,
            FWHT4_FA2_HEADS,
            FWHT4_FA2_EXTENT,
            n,
        )
        .expect("gather FWHT4 FA2 bias");
        bias
    }

    fn fwht4_fa2_scalar(
        gpu: &mut Gpu,
        planes: &Fwht4Fa2Planes,
        q: &GpuTensor,
        bias: &GpuTensor,
        slots: &GpuTensor,
        out: &GpuTensor,
        n: usize,
    ) -> Vec<f32> {
        launch_attn(
            gpu,
            q,
            &planes.k,
            &planes.v,
            bias,
            slots,
            out,
            n,
            FWHT4_FA2_HEADS,
            FWHT4_FA2_DIM,
            Inkling2KvMode::Fwht4Lloyd4,
        )
        .expect("scalar FWHT4 attention");
        get_f32(gpu, out)
    }

    /// Refresh the rotated-space Q from the host row and run the FWHT4 KT64
    /// kernel, then inverse-rotate O back: the same Q-preconvert / O-postinvert
    /// discipline `attn_one_row` uses in production.
    fn fwht4_fa2_rotated_q(gpu: &mut Gpu, q_rot: &GpuTensor, host_q: &[f32]) {
        put_f32(gpu, q_rot, host_q);
        launch_fwht_q_preconvert(gpu, q_rot, 1).expect("FWHT4 FA2 q preconvert");
    }

    fn fwht4_fa2_natural_out(gpu: &mut Gpu, scratch: &Fwht4Fa2Scratch) -> Vec<f32> {
        launch_fwht_o_postinvert(gpu, &scratch.out, 1).expect("FWHT4 FA2 o postinvert");
        get_f32(gpu, &scratch.out)
    }

    fn fwht4_fa2_rows(
        gpu: &mut Gpu,
        planes: &Fwht4Fa2Planes,
        host_q: &[f32],
        q_rot: &GpuTensor,
        bias: &GpuTensor,
        slots: &GpuTensor,
        scratch: &Fwht4Fa2Scratch,
        n: usize,
        splits: usize,
        tag: u32,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        use rdna_compute::inkling2_attention::Fa2Bias;

        scratch.poison(gpu, tag);
        fwht4_fa2_rotated_q(gpu, q_rot, host_q);
        gpu.inkling2_attn_decode_fa2_fwht4_kt64(
            q_rot,
            &planes.k,
            &planes.v,
            Fa2Bias::Rows(bias),
            slots,
            &scratch.lse,
            &scratch.oacc,
            &scratch.out,
            n,
            splits,
        )
        .expect("FWHT4 KT64 Rows");
        let lse = get_f32(gpu, &scratch.lse);
        let oacc = get_f32(gpu, &scratch.oacc);
        (
            fwht4_fa2_natural_out(gpu, scratch),
            lse[..splits * FWHT4_FA2_HEADS].to_vec(),
            oacc[..splits * FWHT4_FA2_HEADS * FWHT4_FA2_DIM].to_vec(),
        )
    }

    fn fwht4_fa2_relb(
        gpu: &mut Gpu,
        planes: &Fwht4Fa2Planes,
        host_q: &[f32],
        q_rot: &GpuTensor,
        rel: &GpuTensor,
        table: &GpuTensor,
        sink: &GpuTensor,
        dists: &GpuTensor,
        slots: &GpuTensor,
        scratch: &Fwht4Fa2Scratch,
        n: usize,
        splits: usize,
        tag: u32,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        use rdna_compute::inkling2_attention::Fa2Bias;

        scratch.poison(gpu, tag);
        fwht4_fa2_rotated_q(gpu, q_rot, host_q);
        gpu.inkling2_attn_decode_fa2_fwht4_kt64(
            q_rot,
            &planes.k,
            &planes.v,
            Fa2Bias::Rel {
                rel,
                table,
                sink,
                dists,
                n_rel: FWHT4_FA2_NREL,
                n_extent: FWHT4_FA2_EXTENT,
            },
            slots,
            &scratch.lse,
            &scratch.oacc,
            &scratch.out,
            n,
            splits,
        )
        .expect("FWHT4 KT64 RELB");
        let lse = get_f32(gpu, &scratch.lse);
        let oacc = get_f32(gpu, &scratch.oacc);
        (
            fwht4_fa2_natural_out(gpu, scratch),
            lse[..splits * FWHT4_FA2_HEADS].to_vec(),
            oacc[..splits * FWHT4_FA2_HEADS * FWHT4_FA2_DIM].to_vec(),
        )
    }

    fn fwht4_fa2_pos(
        gpu: &mut Gpu,
        planes: &Fwht4Fa2Planes,
        host_q: &[f32],
        q_rot: &GpuTensor,
        rel: &GpuTensor,
        table: &GpuTensor,
        sink: &GpuTensor,
        pos: &GpuTensor,
        scratch: &Fwht4Fa2Scratch,
        cap: usize,
        tag: u32,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        use rdna_compute::inkling2_attention::Inkling2Fa2DecodePos;
        use rdna_compute::inkling2_fuse_post::Inkling2DecodeAddr;

        let poison = scratch.poison(gpu, tag);
        fwht4_fa2_rotated_q(gpu, q_rot, host_q);
        gpu.inkling2_attn_decode_fa2_fwht4_kt64_pos(&Inkling2Fa2DecodePos {
            q: q_rot,
            k_cache: &planes.k,
            v_cache: &planes.v,
            rel,
            table,
            sink,
            lse: &scratch.lse,
            oacc: &scratch.oacc,
            out: &scratch.out,
            addr: Inkling2DecodeAddr {
                pos,
                ring_rows: 1024u32,
            },
            n_rel: FWHT4_FA2_NREL,
            n_extent: FWHT4_FA2_EXTENT,
            split_cap: cap,
        })
        .expect("FWHT4 KT64 POS");
        (
            fwht4_fa2_natural_out(gpu, scratch),
            get_f32(gpu, &scratch.lse),
            get_f32(gpu, &scratch.oacc),
            poison.0,
            poison.1,
        )
    }

    fn fwht4_fa2_assert_close(what: &str, got: &[f32], scalar: &[f32]) -> f32 {
        assert_eq!(got.len(), scalar.len(), "{what}: length");
        assert!(got.iter().all(|v| v.is_finite()), "{what}: FA2 non-finite");
        assert!(
            scalar.iter().all(|v| v.is_finite()),
            "{what}: scalar FWHT4 non-finite"
        );
        let worst = got
            .iter()
            .zip(scalar)
            .map(|(g, s)| (g - s).abs())
            .fold(0.0f32, f32::max);
        assert!(
            worst <= FWHT4_FA2_BAR,
            "{what}: max |FA2-scalar FWHT4| {worst:.3e}"
        );
        worst
    }

    fn fwht4_fa2_check_neutral_record(what: &str, split: usize, lse: &[f32], oacc: &[f32]) {
        for h in 0..FWHT4_FA2_HEADS {
            let rec = split * FWHT4_FA2_HEADS + h;
            assert_eq!(lse[rec], f32::NEG_INFINITY, "{what}: split {split} h {h}");
            let row = &oacc[rec * FWHT4_FA2_DIM..(rec + 1) * FWHT4_FA2_DIM];
            assert!(row.iter().all(|&v| v == 0.0), "{what}: split {split} h {h}");
        }
    }

    fn fwht4_fa2_check_empty_splits(
        what: &str,
        n: usize,
        splits: usize,
        lse: &[f32],
        oacc: &[f32],
    ) {
        let tiles = n.div_ceil(64);
        let per = tiles.div_ceil(splits);
        for split in 0..splits {
            if split * per < tiles {
                continue;
            }
            fwht4_fa2_check_neutral_record(what, split, lse, oacc);
        }
    }

    #[test]
    #[ignore = "requires exact gfx1100 and the HIP toolchain"]
    fn gpu_fwht4_fa2_kt64_matches_scalar_fwht4_maps_wrap_bad_slots_and_empty_splits() {
        use rdna_compute::inkling2_attention::inkling2_attn_fa2_splits;

        let mut gpu = Gpu::init().expect("GPU required");
        assert_eq!(
            gpu.arch.as_str(),
            "gfx1100",
            "FWHT4 FA2 oracle requires exact gfx1100, got {}",
            gpu.arch
        );
        ensure_fwht4_lloyd4_kernels(&mut gpu).expect("scalar FWHT4 kernels");
        let planes = Fwht4Fa2Planes::new(&mut gpu, 1024);
        let scratch = Fwht4Fa2Scratch::new(&mut gpu);
        let scalar_out = gpu
            .alloc_tensor(&[FWHT4_FA2_HEADS, FWHT4_FA2_DIM], DType::F32)
            .unwrap();
        let host_q = (0..FWHT4_FA2_HEADS * FWHT4_FA2_DIM)
            .map(|i| ((i * 613 + 31) % 1021) as f32 / 510.5 - 1.0)
            .collect::<Vec<_>>();
        let host_rel = (0..FWHT4_FA2_HEADS * FWHT4_FA2_NREL)
            .map(|i| ((i * 37 + 11) % 101) as f32 / 50.0 - 1.0)
            .collect::<Vec<_>>();
        let host_table = (0..FWHT4_FA2_NREL * FWHT4_FA2_EXTENT)
            .map(|i| ((i * 17 + 7) % 127) as f32 / 127.0 - 0.5)
            .collect::<Vec<_>>();
        let host_sink = (0..FWHT4_FA2_HEADS)
            .map(|h| ((h * 29 + 3) % 101) as f32 / 50.0 - 1.0)
            .collect::<Vec<_>>();
        let q = gpu
            .upload_f32(&host_q, &[FWHT4_FA2_HEADS, FWHT4_FA2_DIM])
            .unwrap();
        let q_rot = gpu
            .upload_f32(&host_q, &[FWHT4_FA2_HEADS, FWHT4_FA2_DIM])
            .unwrap();
        let rel = gpu
            .upload_f32(&host_rel, &[FWHT4_FA2_HEADS, FWHT4_FA2_NREL])
            .unwrap();
        let table = gpu
            .upload_f32(&host_table, &[FWHT4_FA2_NREL, FWHT4_FA2_EXTENT])
            .unwrap();
        let sink = gpu.upload_f32(&host_sink, &[FWHT4_FA2_HEADS]).unwrap();

        let mut cases = vec![
            (
                "kt-tail",
                65usize,
                2usize,
                (0..65).map(|v| v as i32).collect::<Vec<_>>(),
            ),
            (
                "reversed",
                257,
                8,
                (0..257).rev().map(|v| v as i32).collect::<Vec<_>>(),
            ),
            (
                "pre-wrap-1023",
                1023,
                8,
                (0..1023).map(|v| v as i32).collect::<Vec<_>>(),
            ),
            (
                "wrap-1024",
                1024,
                8,
                (0..1024).map(|v| v as i32).collect::<Vec<_>>(),
            ),
            (
                "post-wrap-1024",
                1024,
                8,
                (1..=1024).map(|v| (v % 1024) as i32).collect::<Vec<_>>(),
            ),
        ];
        let mut bad = (0..65).map(|v| v as i32).collect::<Vec<_>>();
        bad[0] = -1;
        bad[31] = 1024;
        bad[32] = i32::MAX;
        bad[64] = -7;
        cases.push(("bad-slots", 65, 2, bad));
        cases.push(("all-invalid", 33, 2, vec![-1; 33]));
        cases.push(("empty-splits", 1, 32, vec![0]));

        let mut worst = 0.0f32;
        for (i, (name, n, splits, slots)) in cases.iter().enumerate() {
            let dists = (0..*n).rev().map(|v| v as i32).collect::<Vec<_>>();
            let d_slots = raw_i32(&gpu, slots);
            let d_dists = raw_i32(&gpu, &dists);
            let bias = fwht4_fa2_bias(&mut gpu, &rel, &table, &sink, &d_dists, *n);
            let scalar = fwht4_fa2_scalar(&mut gpu, &planes, &q, &bias, &d_slots, &scalar_out, *n);
            let rows = fwht4_fa2_rows(
                &mut gpu,
                &planes,
                &host_q,
                &q_rot,
                &bias,
                &d_slots,
                &scratch,
                *n,
                *splits,
                0xf440_0000 + i as u32 * 2,
            );
            let relb = fwht4_fa2_relb(
                &mut gpu,
                &planes,
                &host_q,
                &q_rot,
                &rel,
                &table,
                &sink,
                &d_dists,
                &d_slots,
                &scratch,
                *n,
                *splits,
                0xf440_0001 + i as u32 * 2,
            );
            assert_eq!(rows.0, relb.0, "{name}: Rows vs RELB out");
            assert_eq!(rows.1, relb.1, "{name}: Rows vs RELB lse");
            assert_eq!(rows.2, relb.2, "{name}: Rows vs RELB oacc");
            let case_worst = fwht4_fa2_assert_close(name, &rows.0, &scalar);
            worst = worst.max(case_worst);
            fwht4_fa2_check_empty_splits(name, *n, *splits, &rows.1, &rows.2);
            if *name == "bad-slots" {
                fwht4_fa2_check_neutral_record(
                    "bad-slot all-invalid partition",
                    1,
                    &rows.1,
                    &rows.2,
                );
            }
            if *name == "all-invalid" {
                fwht4_fa2_check_neutral_record("all-invalid live partition", 0, &rows.1, &rows.2);
                assert!(rows.0.iter().all(|&v| v == 0.0), "all-invalid sink");
            }
            eprintln!("FWHT4 FA2 map {name}: n={n} splits={splits} worst={case_worst:.3e}");
            for t in [d_slots, d_dists, bias] {
                gpu.free_tensor(t).unwrap();
            }
        }

        for pos_value in [1022usize, 1023, 1024, 2047] {
            let n = (pos_value + 1).min(1024);
            let start = pos_value + 1 - n;
            let slots = (0..n)
                .map(|j| ((start + j) % 1024) as i32)
                .collect::<Vec<_>>();
            let dists = (0..n).rev().map(|v| v as i32).collect::<Vec<_>>();
            let d_slots = raw_i32(&gpu, &slots);
            let d_dists = raw_i32(&gpu, &dists);
            let bias = fwht4_fa2_bias(&mut gpu, &rel, &table, &sink, &d_dists, n);
            let scalar = fwht4_fa2_scalar(&mut gpu, &planes, &q, &bias, &d_slots, &scalar_out, n);
            let mut pos_bytes = vec![0xabu8; 16];
            pos_bytes[..4].copy_from_slice(&(pos_value as u32).to_le_bytes());
            let d_pos = gpu.upload_raw(&pos_bytes, &[pos_bytes.len()]).unwrap();
            let cap = FWHT4_FA2_MAX_SPLITS;
            let pos = fwht4_fa2_pos(
                &mut gpu,
                &planes,
                &host_q,
                &q_rot,
                &rel,
                &table,
                &sink,
                &d_pos,
                &scratch,
                cap,
                0xf450_0000 + pos_value as u32,
            );
            let case_worst = fwht4_fa2_assert_close("POS", &pos.0, &scalar);
            worst = worst.max(case_worst);
            let live = inkling2_attn_fa2_splits(n);
            assert_eq!(
                pos.1[live * FWHT4_FA2_HEADS..]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                pos.3[live * FWHT4_FA2_HEADS..]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                pos.2[live * FWHT4_FA2_HEADS * FWHT4_FA2_DIM..]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                pos.4[live * FWHT4_FA2_HEADS * FWHT4_FA2_DIM..]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
            eprintln!("FWHT4 FA2 POS pos={pos_value} n={n} live={live} worst={case_worst:.3e}");
            for t in [d_slots, d_dists, bias, d_pos] {
                gpu.free_tensor(t).unwrap();
            }
        }
        eprintln!("FWHT4 FA2 vs scalar FWHT4: PASS worst={worst:.3e} bar={FWHT4_FA2_BAR:.3e}");

        for t in [scalar_out, q, q_rot, rel, table, sink] {
            gpu.free_tensor(t).unwrap();
        }
        scratch.free(&mut gpu);
        planes.free(&mut gpu);
    }

    const Q8_FA2_HEADS: usize = 24;
    const Q8_FA2_KV_HEADS: usize = 8;
    const Q8_FA2_DIM: usize = 128;
    const Q8_FA2_ROW_BYTES: usize = 136;
    const Q8_FA2_NREL: usize = 16;
    const Q8_FA2_EXTENT: usize = 1024;
    const Q8_FA2_MAX_SPLITS: usize = 32;
    const Q8_FA2_BAR: f32 = 1e-5;

    struct Q8Fa2Planes {
        k: Vec<GpuTensor>,
        v: Vec<GpuTensor>,
    }

    impl Q8Fa2Planes {
        fn new(gpu: &mut Gpu, rows: usize) -> Self {
            let row = |h: usize, slot: usize, side: usize| {
                (0..Q8_FA2_DIM)
                    .map(|d| {
                        ((h * 131 + slot * 17 + side * 977 + d * 13) % 2003) as f32 / 1001.0 - 1.0
                    })
                    .collect::<Vec<_>>()
            };
            let mut k = Vec::with_capacity(Q8_FA2_KV_HEADS);
            let mut v = Vec::with_capacity(Q8_FA2_KV_HEADS);
            for h in 0..Q8_FA2_KV_HEADS {
                let mut kb = Vec::with_capacity(rows * Q8_FA2_ROW_BYTES);
                let mut vb = Vec::with_capacity(rows * Q8_FA2_ROW_BYTES);
                for slot in 0..rows {
                    kb.extend(q8_quantize_row_f32(&row(h, slot, 0)));
                    vb.extend(q8_quantize_row_f32(&row(h, slot, 1)));
                }
                k.push(
                    upload_pooled(gpu, &kb, &[kb.len()], DType::Raw, "Q8 FA2 K plane")
                        .expect("Q8 FA2 K plane"),
                );
                v.push(
                    upload_pooled(gpu, &vb, &[vb.len()], DType::Raw, "Q8 FA2 V plane")
                        .expect("Q8 FA2 V plane"),
                );
            }
            Self { k, v }
        }

        fn free(self, gpu: &mut Gpu) {
            for t in self.k.into_iter().chain(self.v) {
                gpu.free_tensor(t).expect("free Q8 FA2 plane");
            }
        }
    }

    struct Q8Fa2Scratch {
        lse: GpuTensor,
        oacc: GpuTensor,
        out: GpuTensor,
    }

    impl Q8Fa2Scratch {
        fn new(gpu: &mut Gpu) -> Self {
            Self {
                lse: gpu
                    .alloc_tensor(&[Q8_FA2_MAX_SPLITS * Q8_FA2_HEADS], DType::F32)
                    .unwrap(),
                oacc: gpu
                    .alloc_tensor(&[Q8_FA2_MAX_SPLITS * Q8_FA2_HEADS * Q8_FA2_DIM], DType::F32)
                    .unwrap(),
                out: gpu
                    .alloc_tensor(&[Q8_FA2_HEADS, Q8_FA2_DIM], DType::F32)
                    .unwrap(),
            }
        }

        fn poison(&self, gpu: &Gpu, tag: u32) -> (Vec<f32>, Vec<f32>) {
            let poison = |len: usize, salt: u32| {
                (0..len)
                    .map(|i| {
                        f32::from_bits(
                            0x7fc0_0000u32
                                | ((i as u32).wrapping_mul(2_654_435_761) ^ tag ^ salt)
                                    & 0x003f_ffff,
                        )
                    })
                    .collect::<Vec<_>>()
            };
            let lse = poison(Q8_FA2_MAX_SPLITS * Q8_FA2_HEADS, 0x5555_5555);
            let oacc = poison(Q8_FA2_MAX_SPLITS * Q8_FA2_HEADS * Q8_FA2_DIM, 0xaaaa_aaaa);
            put_f32(gpu, &self.lse, &lse);
            put_f32(gpu, &self.oacc, &oacc);
            (lse, oacc)
        }

        fn free(self, gpu: &mut Gpu) {
            for t in [self.lse, self.oacc, self.out] {
                gpu.free_tensor(t).expect("free Q8 FA2 scratch");
            }
        }
    }

    fn q8_fa2_bias(
        gpu: &mut Gpu,
        rel: &GpuTensor,
        table: &GpuTensor,
        sink: &GpuTensor,
        dists: &GpuTensor,
        n: usize,
    ) -> GpuTensor {
        let bias = gpu
            .alloc_tensor(&[Q8_FA2_HEADS, n], DType::F32)
            .expect("alloc Q8 FA2 bias");
        gpu.inkling2_rel_bias_gather_f32(
            rel,
            table,
            sink,
            dists,
            &bias,
            Q8_FA2_NREL,
            Q8_FA2_HEADS,
            Q8_FA2_EXTENT,
            n,
        )
        .expect("gather Q8 FA2 bias");
        bias
    }

    fn q8_fa2_scalar(
        gpu: &mut Gpu,
        planes: &Q8Fa2Planes,
        q: &GpuTensor,
        bias: &GpuTensor,
        slots: &GpuTensor,
        out: &GpuTensor,
        n: usize,
    ) -> Vec<f32> {
        launch_attn(
            gpu,
            q,
            &planes.k,
            &planes.v,
            bias,
            slots,
            out,
            n,
            Q8_FA2_HEADS,
            Q8_FA2_DIM,
            Inkling2KvMode::Q8,
        )
        .expect("scalar Q8 attention");
        get_f32(gpu, out)
    }

    fn q8_fa2_rows(
        gpu: &mut Gpu,
        planes: &Q8Fa2Planes,
        q: &GpuTensor,
        bias: &GpuTensor,
        slots: &GpuTensor,
        scratch: &Q8Fa2Scratch,
        n: usize,
        splits: usize,
        tag: u32,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        use rdna_compute::inkling2_attention::Fa2Bias;

        scratch.poison(gpu, tag);
        gpu.inkling2_attn_decode_fa2_q8_kt64(
            q,
            &planes.k,
            &planes.v,
            Fa2Bias::Rows(bias),
            slots,
            &scratch.lse,
            &scratch.oacc,
            &scratch.out,
            n,
            splits,
        )
        .expect("Q8 KT64 Rows");
        let lse = get_f32(gpu, &scratch.lse);
        let oacc = get_f32(gpu, &scratch.oacc);
        (
            get_f32(gpu, &scratch.out),
            lse[..splits * Q8_FA2_HEADS].to_vec(),
            oacc[..splits * Q8_FA2_HEADS * Q8_FA2_DIM].to_vec(),
        )
    }

    fn q8_fa2_relb(
        gpu: &mut Gpu,
        planes: &Q8Fa2Planes,
        q: &GpuTensor,
        rel: &GpuTensor,
        table: &GpuTensor,
        sink: &GpuTensor,
        dists: &GpuTensor,
        slots: &GpuTensor,
        scratch: &Q8Fa2Scratch,
        n: usize,
        splits: usize,
        tag: u32,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        use rdna_compute::inkling2_attention::Fa2Bias;

        scratch.poison(gpu, tag);
        gpu.inkling2_attn_decode_fa2_q8_kt64(
            q,
            &planes.k,
            &planes.v,
            Fa2Bias::Rel {
                rel,
                table,
                sink,
                dists,
                n_rel: Q8_FA2_NREL,
                n_extent: Q8_FA2_EXTENT,
            },
            slots,
            &scratch.lse,
            &scratch.oacc,
            &scratch.out,
            n,
            splits,
        )
        .expect("Q8 KT64 RELB");
        let lse = get_f32(gpu, &scratch.lse);
        let oacc = get_f32(gpu, &scratch.oacc);
        (
            get_f32(gpu, &scratch.out),
            lse[..splits * Q8_FA2_HEADS].to_vec(),
            oacc[..splits * Q8_FA2_HEADS * Q8_FA2_DIM].to_vec(),
        )
    }

    fn q8_fa2_pos(
        gpu: &mut Gpu,
        planes: &Q8Fa2Planes,
        q: &GpuTensor,
        rel: &GpuTensor,
        table: &GpuTensor,
        sink: &GpuTensor,
        pos: &GpuTensor,
        scratch: &Q8Fa2Scratch,
        cap: usize,
        tag: u32,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        use rdna_compute::inkling2_attention::Inkling2Fa2DecodePos;
        use rdna_compute::inkling2_fuse_post::Inkling2DecodeAddr;

        let poison = scratch.poison(gpu, tag);
        gpu.inkling2_attn_decode_fa2_q8_kt64_pos(&Inkling2Fa2DecodePos {
            q,
            k_cache: &planes.k,
            v_cache: &planes.v,
            rel,
            table,
            sink,
            lse: &scratch.lse,
            oacc: &scratch.oacc,
            out: &scratch.out,
            addr: Inkling2DecodeAddr {
                pos,
                ring_rows: 1024u32,
            },
            n_rel: Q8_FA2_NREL,
            n_extent: Q8_FA2_EXTENT,
            split_cap: cap,
        })
        .expect("Q8 KT64 POS");
        (
            get_f32(gpu, &scratch.out),
            get_f32(gpu, &scratch.lse),
            get_f32(gpu, &scratch.oacc),
            poison.0,
            poison.1,
        )
    }

    fn q8_fa2_assert_close(what: &str, got: &[f32], scalar: &[f32]) -> f32 {
        assert_eq!(got.len(), scalar.len(), "{what}: length");
        assert!(got.iter().all(|v| v.is_finite()), "{what}: FA2 non-finite");
        assert!(
            scalar.iter().all(|v| v.is_finite()),
            "{what}: scalar Q8 non-finite"
        );
        let worst = got
            .iter()
            .zip(scalar)
            .map(|(g, s)| (g - s).abs())
            .fold(0.0f32, f32::max);
        assert!(
            worst <= Q8_FA2_BAR,
            "{what}: max |FA2-scalar Q8| {worst:.3e}"
        );
        worst
    }

    fn q8_fa2_check_neutral_record(what: &str, split: usize, lse: &[f32], oacc: &[f32]) {
        for h in 0..Q8_FA2_HEADS {
            let rec = split * Q8_FA2_HEADS + h;
            assert_eq!(lse[rec], f32::NEG_INFINITY, "{what}: split {split} h {h}");
            let row = &oacc[rec * Q8_FA2_DIM..(rec + 1) * Q8_FA2_DIM];
            assert!(row.iter().all(|&v| v == 0.0), "{what}: split {split} h {h}");
        }
    }

    fn q8_fa2_check_empty_splits(what: &str, n: usize, splits: usize, lse: &[f32], oacc: &[f32]) {
        let tiles = n.div_ceil(64);
        let per = tiles.div_ceil(splits);
        for split in 0..splits {
            if split * per < tiles {
                continue;
            }
            q8_fa2_check_neutral_record(what, split, lse, oacc);
        }
    }

    #[test]
    #[ignore = "requires exact gfx1100 and the HIP toolchain"]
    fn gpu_q8_fa2_kt64_matches_scalar_q8_maps_wrap_bad_slots_and_empty_splits() {
        use rdna_compute::inkling2_attention::inkling2_attn_fa2_splits;

        let mut gpu = Gpu::init().expect("GPU required");
        assert!(
            gpu.arch.as_str() == "gfx1100",
            "Q8 FA2 oracle requires exact gfx1100, got {}",
            gpu.arch
        );
        ensure_q8_kernels(&mut gpu).expect("scalar Q8 kernels");
        let planes = Q8Fa2Planes::new(&mut gpu, 1024);
        let scratch = Q8Fa2Scratch::new(&mut gpu);
        let scalar_out = gpu
            .alloc_tensor(&[Q8_FA2_HEADS, Q8_FA2_DIM], DType::F32)
            .unwrap();
        let host_q = (0..Q8_FA2_HEADS * Q8_FA2_DIM)
            .map(|i| ((i * 613 + 31) % 1021) as f32 / 510.5 - 1.0)
            .collect::<Vec<_>>();
        let host_rel = (0..Q8_FA2_HEADS * Q8_FA2_NREL)
            .map(|i| ((i * 37 + 11) % 101) as f32 / 50.0 - 1.0)
            .collect::<Vec<_>>();
        let host_table = (0..Q8_FA2_NREL * Q8_FA2_EXTENT)
            .map(|i| ((i * 17 + 7) % 127) as f32 / 127.0 - 0.5)
            .collect::<Vec<_>>();
        let host_sink = (0..Q8_FA2_HEADS)
            .map(|h| ((h * 29 + 3) % 101) as f32 / 50.0 - 1.0)
            .collect::<Vec<_>>();
        let q = gpu
            .upload_f32(&host_q, &[Q8_FA2_HEADS, Q8_FA2_DIM])
            .unwrap();
        let rel = gpu
            .upload_f32(&host_rel, &[Q8_FA2_HEADS, Q8_FA2_NREL])
            .unwrap();
        let table = gpu
            .upload_f32(&host_table, &[Q8_FA2_NREL, Q8_FA2_EXTENT])
            .unwrap();
        let sink = gpu.upload_f32(&host_sink, &[Q8_FA2_HEADS]).unwrap();

        let mut cases = vec![
            (
                "kt-tail",
                65usize,
                2usize,
                (0..65).map(|v| v as i32).collect::<Vec<_>>(),
            ),
            (
                "reversed",
                257,
                8,
                (0..257).rev().map(|v| v as i32).collect::<Vec<_>>(),
            ),
            (
                "pre-wrap-1023",
                1023,
                8,
                (0..1023).map(|v| v as i32).collect::<Vec<_>>(),
            ),
            (
                "wrap-1024",
                1024,
                8,
                (0..1024).map(|v| v as i32).collect::<Vec<_>>(),
            ),
            (
                "post-wrap-1024",
                1024,
                8,
                (1..=1024).map(|v| (v % 1024) as i32).collect::<Vec<_>>(),
            ),
        ];
        let mut bad = (0..65).map(|v| v as i32).collect::<Vec<_>>();
        bad[0] = -1;
        bad[31] = 1024;
        bad[32] = i32::MAX;
        bad[64] = -7;
        cases.push(("bad-slots", 65, 2, bad));
        cases.push(("all-invalid", 33, 2, vec![-1; 33]));
        cases.push(("empty-splits", 1, 32, vec![0]));

        let mut worst = 0.0f32;
        for (i, (name, n, splits, slots)) in cases.iter().enumerate() {
            let dists = (0..*n).rev().map(|v| v as i32).collect::<Vec<_>>();
            let d_slots = raw_i32(&gpu, slots);
            let d_dists = raw_i32(&gpu, &dists);
            let bias = q8_fa2_bias(&mut gpu, &rel, &table, &sink, &d_dists, *n);
            let scalar = q8_fa2_scalar(&mut gpu, &planes, &q, &bias, &d_slots, &scalar_out, *n);
            let rows = q8_fa2_rows(
                &mut gpu,
                &planes,
                &q,
                &bias,
                &d_slots,
                &scratch,
                *n,
                *splits,
                0x9400_0000 + i as u32 * 2,
            );
            let relb = q8_fa2_relb(
                &mut gpu,
                &planes,
                &q,
                &rel,
                &table,
                &sink,
                &d_dists,
                &d_slots,
                &scratch,
                *n,
                *splits,
                0x9400_0001 + i as u32 * 2,
            );
            assert_eq!(rows.0, relb.0, "{name}: Rows vs RELB out");
            assert_eq!(rows.1, relb.1, "{name}: Rows vs RELB lse");
            assert_eq!(rows.2, relb.2, "{name}: Rows vs RELB oacc");
            let case_worst = q8_fa2_assert_close(name, &rows.0, &scalar);
            worst = worst.max(case_worst);
            q8_fa2_check_empty_splits(name, *n, *splits, &rows.1, &rows.2);
            if *name == "bad-slots" {
                q8_fa2_check_neutral_record("bad-slot all-invalid partition", 1, &rows.1, &rows.2);
            }
            if *name == "all-invalid" {
                q8_fa2_check_neutral_record("all-invalid live partition", 0, &rows.1, &rows.2);
                assert!(rows.0.iter().all(|&v| v == 0.0), "all-invalid sink");
            }
            eprintln!("Q8 FA2 map {name}: n={n} splits={splits} worst={case_worst:.3e}");
            for t in [d_slots, d_dists, bias] {
                gpu.free_tensor(t).unwrap();
            }
        }

        for pos_value in [1022usize, 1023, 1024, 2047] {
            let n = (pos_value + 1).min(1024);
            let start = pos_value + 1 - n;
            let slots = (0..n)
                .map(|j| ((start + j) % 1024) as i32)
                .collect::<Vec<_>>();
            let dists = (0..n).rev().map(|v| v as i32).collect::<Vec<_>>();
            let d_slots = raw_i32(&gpu, &slots);
            let d_dists = raw_i32(&gpu, &dists);
            let bias = q8_fa2_bias(&mut gpu, &rel, &table, &sink, &d_dists, n);
            let scalar = q8_fa2_scalar(&mut gpu, &planes, &q, &bias, &d_slots, &scalar_out, n);
            let mut pos_bytes = vec![0xabu8; 16];
            pos_bytes[..4].copy_from_slice(&(pos_value as u32).to_le_bytes());
            let d_pos = gpu.upload_raw(&pos_bytes, &[pos_bytes.len()]).unwrap();
            let cap = Q8_FA2_MAX_SPLITS;
            let pos = q8_fa2_pos(
                &mut gpu,
                &planes,
                &q,
                &rel,
                &table,
                &sink,
                &d_pos,
                &scratch,
                cap,
                0x9500_0000 + pos_value as u32,
            );
            let case_worst = q8_fa2_assert_close("POS", &pos.0, &scalar);
            worst = worst.max(case_worst);
            let live = inkling2_attn_fa2_splits(n);
            assert_eq!(
                pos.1[live * Q8_FA2_HEADS..]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                pos.3[live * Q8_FA2_HEADS..]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                pos.2[live * Q8_FA2_HEADS * Q8_FA2_DIM..]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                pos.4[live * Q8_FA2_HEADS * Q8_FA2_DIM..]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
            eprintln!("Q8 FA2 POS pos={pos_value} n={n} live={live} worst={case_worst:.3e}");
            for t in [d_slots, d_dists, bias, d_pos] {
                gpu.free_tensor(t).unwrap();
            }
        }
        eprintln!("Q8 FA2 vs scalar Q8: PASS worst={worst:.3e} bar={Q8_FA2_BAR:.3e}");

        for t in [scalar_out, q, rel, table, sink] {
            gpu.free_tensor(t).unwrap();
        }
        scratch.free(&mut gpu);
        planes.free(&mut gpu);
    }

    fn q4_fa2_median_us(samples: &[f64]) -> f64 {
        let mut sorted = samples.to_vec();
        sorted.sort_by(f64::total_cmp);
        let mid = sorted.len() / 2;
        if sorted.len().is_multiple_of(2) {
            (sorted[mid - 1] + sorted[mid]) / 2.0
        } else {
            sorted[mid]
        }
    }

    fn q4_fa2_dequant_row_f16(row: &[u8]) -> [f32; Q4_FA2_DIM] {
        assert_eq!(row.len(), Q4_FA2_ROW_BYTES);
        let scale = f32::from_le_bytes(row[..4].try_into().unwrap());
        let zero = f32::from_le_bytes(row[4..8].try_into().unwrap());
        let mut out = [0.0f32; Q4_FA2_DIM];
        for d in 0..Q4_FA2_DIM {
            let packed = row[8 + d / 2];
            let code = if d & 1 == 0 {
                packed & 0xF
            } else {
                packed >> 4
            };
            out[d] = half::f16::from_f32(scale * code as f32 + zero).to_f32();
        }
        out
    }

    fn q4_fa2_f16_planes(gpu: &mut Gpu, packed: &[GpuTensor], rows: usize) -> Vec<GpuTensor> {
        let mut planes = Vec::with_capacity(packed.len());
        for t in packed {
            let bytes = gpu.download_raw_bytes(t).expect("download Q4 plane");
            assert_eq!(bytes.len(), rows * Q4_FA2_ROW_BYTES);
            let mut f16_bytes = Vec::with_capacity(rows * Q4_FA2_DIM * 2);
            for row in bytes.chunks_exact(Q4_FA2_ROW_BYTES) {
                for v in q4_fa2_dequant_row_f16(row) {
                    f16_bytes.extend(half::f16::from_f32(v).to_bits().to_le_bytes());
                }
            }
            planes.push(
                upload_pooled(
                    gpu,
                    &f16_bytes,
                    &[rows, Q4_FA2_DIM],
                    DType::F16,
                    "Q4-derived F16 plane",
                )
                .expect("upload Q4-derived F16 plane"),
            );
        }
        planes
    }

    fn q4_fa2_time_route(
        gpu: &mut Gpu,
        route: &mut dyn FnMut(&mut Gpu) -> Result<(), String>,
    ) -> f64 {
        let start = std::time::Instant::now();
        route(gpu).expect("timed route");
        gpu.hip.device_synchronize().expect("timing sync");
        start.elapsed().as_secs_f64() * 1e6
    }

    fn q4_fa2_snapshot_route(
        gpu: &mut Gpu,
        route: &mut dyn FnMut(&mut Gpu) -> Result<(), String>,
        out: &GpuTensor,
    ) -> Vec<f32> {
        route(gpu).expect("correctness snapshot route");
        get_f32(gpu, out)
    }

    fn q4_fa2_raw_us(samples: &[f64]) -> String {
        samples
            .iter()
            .map(|v| format!("{v:.3}"))
            .collect::<Vec<_>>()
            .join(",")
    }

    #[test]
    #[ignore = "requires gfx1100 or gfx1151 and the HIP toolchain (diagnostic timing)"]
    fn gpu_q4_fa2_fill_dequant_timing() {
        use rdna_compute::inkling2_attention::{
            INKLING2_ATTN_FA2_Q4_KT64_GFX11_FILL_BENCH,
            INKLING2_ATTN_FA2_Q4_KT64_GFX11_FILL_BENCH_HIP_SRC,
            INKLING2_ATTN_FA2_Q4_KT64_GFX11_FILL_BENCH_MODULE,
        };

        let mut gpu = Gpu::init().expect("GPU required");
        assert!(
            matches!(gpu.arch.as_str(), "gfx1100" | "gfx1151"),
            "Q4 fill timing requires gfx1100/gfx1151, got {}",
            gpu.arch
        );
        gpu.ensure_kernel_public(
            INKLING2_ATTN_FA2_Q4_KT64_GFX11_FILL_BENCH_MODULE,
            INKLING2_ATTN_FA2_Q4_KT64_GFX11_FILL_BENCH_HIP_SRC,
            INKLING2_ATTN_FA2_Q4_KT64_GFX11_FILL_BENCH,
        )
        .expect("Q4 fill bench kernel");
        let rows = 4096usize;
        let planes = Q4Fa2Planes::new(&mut gpu, rows);
        for n in [256usize, 512, 1024, 4096] {
            let tiles = n.div_ceil(64);
            let out_len = tiles * Q4_FA2_KV_HEADS * 128;
            let out = gpu.alloc_tensor(&[out_len], DType::F32).unwrap();
            let launch = |gpu: &mut Gpu| {
                let mut b = hip_bridge::KernargBlob::new();
                for t in planes.k.iter().chain(planes.v.iter()) {
                    b.push_ptr(t.buf.as_ptr());
                }
                b.push_ptr(out.buf.as_ptr());
                b.push_i32(n as i32);
                b.push_i32(rows as i32);
                b.pad_to(16);
                gpu.launch_kernel_blob(
                    INKLING2_ATTN_FA2_Q4_KT64_GFX11_FILL_BENCH,
                    [tiles as u32, Q4_FA2_KV_HEADS as u32, 1],
                    [128, 1, 1],
                    0,
                    b.as_mut_slice(),
                )
                .expect("Q4 fill bench launch");
            };
            for _ in 0..5 {
                launch(&mut gpu);
            }
            gpu.hip.device_synchronize().expect("warmup sync");
            let mut samples = Vec::with_capacity(32);
            for _ in 0..32 {
                let start = std::time::Instant::now();
                launch(&mut gpu);
                gpu.hip.device_synchronize().expect("timing sync");
                samples.push(start.elapsed().as_secs_f64() * 1e6);
            }
            let median = q4_fa2_median_us(&samples);
            let min = samples.iter().copied().fold(f64::INFINITY, f64::min);
            let max = samples.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let raw = samples
                .iter()
                .map(|v| format!("{v:.3}"))
                .collect::<Vec<_>>()
                .join(",");
            eprintln!(
                "q4_fill_dequant arch={} n_kv={n} tiles={tiles} timing=fill+lds+consume+one_sync warmup=5 samples=32 median_us={median:.3} min_us={min:.3} max_us={max:.3} raw=[{raw}]",
                gpu.arch
            );
            gpu.free_tensor(out).unwrap();
        }
        planes.free(&mut gpu);
    }

    #[test]
    #[ignore = "requires gfx1100 or gfx1151 and the HIP toolchain (diagnostic timing)"]
    fn gpu_q4_fa2_three_arm_direct_timing() {
        use rdna_compute::inkling2_attention::{inkling2_attn_fa2_splits, Fa2Bias};

        let mut gpu = Gpu::init().expect("GPU required");
        assert!(
            matches!(gpu.arch.as_str(), "gfx1100" | "gfx1151"),
            "Q4 FA2 three-arm timing requires gfx1100/gfx1151, got {}",
            gpu.arch
        );
        ensure_q4_kernels(&mut gpu).expect("scalar Q4 kernels");
        let rows = 4096usize;
        let planes = Q4Fa2Planes::new(&mut gpu, rows);
        let f16_k = q4_fa2_f16_planes(&mut gpu, &planes.k, rows);
        let f16_v = q4_fa2_f16_planes(&mut gpu, &planes.v, rows);
        let scratch = Q4Fa2Scratch::new(&mut gpu);
        let host_q = (0..Q4_FA2_HEADS * Q4_FA2_DIM)
            .map(|i| ((i * 613 + 31) % 1021) as f32 / 510.5 - 1.0)
            .collect::<Vec<_>>();
        let q = gpu
            .upload_f32(&host_q, &[Q4_FA2_HEADS, Q4_FA2_DIM])
            .unwrap();

        for n in [256usize, 512, 1024, 4096] {
            let splits = inkling2_attn_fa2_splits(n);
            let slots = raw_i32(&gpu, &(0..n).map(|v| v as i32).collect::<Vec<_>>());
            let host_bias = (0..Q4_FA2_HEADS * n)
                .map(|i| ((i * 17 + 7) % 101) as f32 / 50.0 - 1.0)
                .collect::<Vec<_>>();
            let bias = gpu.upload_f32(&host_bias, &[Q4_FA2_HEADS, n]).unwrap();
            let mut routes: Vec<Box<dyn FnMut(&mut Gpu) -> Result<(), String> + '_>> = vec![
                Box::new(|g: &mut Gpu| {
                    g.inkling2_attn_decode_fa2_q4_kt64(
                        &q,
                        &planes.k,
                        &planes.v,
                        Fa2Bias::Rows(&bias),
                        &slots,
                        &scratch.lse,
                        &scratch.oacc,
                        &scratch.out,
                        n,
                        splits,
                    )
                    .map_err(|e| format!("{e:?}"))
                }),
                Box::new(|g: &mut Gpu| {
                    launch_attn(
                        g,
                        &q,
                        &planes.k,
                        &planes.v,
                        &bias,
                        &slots,
                        &scratch.out,
                        n,
                        Q4_FA2_HEADS,
                        Q4_FA2_DIM,
                        Inkling2KvMode::Q4,
                    )
                }),
                Box::new(|g: &mut Gpu| {
                    g.inkling2_attn_decode_fa2(
                        &q,
                        &f16_k,
                        &f16_v,
                        Fa2Bias::Rows(&bias),
                        &slots,
                        &scratch.lse,
                        &scratch.oacc,
                        &scratch.out,
                        n,
                        splits,
                    )
                    .map_err(|e| format!("{e:?}"))
                }),
            ];

            let scalar_snapshot = q4_fa2_snapshot_route(&mut gpu, routes[1].as_mut(), &scratch.out);
            let q4_err = q4_fa2_assert_close(
                "timing Q4 FA2",
                &q4_fa2_snapshot_route(&mut gpu, routes[0].as_mut(), &scratch.out),
                &scalar_snapshot,
            );
            let f16_err = q4_fa2_assert_close(
                "timing F16 FA2",
                &q4_fa2_snapshot_route(&mut gpu, routes[2].as_mut(), &scratch.out),
                &scalar_snapshot,
            );

            for route in routes.iter_mut() {
                for _ in 0..5 {
                    q4_fa2_time_route(&mut gpu, route.as_mut());
                }
            }
            let mut samples: [Vec<f64>; 3] = std::array::from_fn(|_| Vec::with_capacity(32));
            // Three-arm ABBA analog: each permutation and its reverse, twice per arm.
            let permutations = [[0usize, 1, 2], [1, 2, 0], [2, 0, 1]];
            for round in 0..16 {
                let p = permutations[round % permutations.len()];
                let order = [p[0], p[1], p[2], p[2], p[1], p[0]];
                for arm in order {
                    samples[arm].push(q4_fa2_time_route(&mut gpu, routes[arm].as_mut()));
                }
            }
            for arm in samples.iter() {
                assert_eq!(arm.len(), 32, "samples per arm");
            }
            let medians: [f64; 3] = std::array::from_fn(|i| q4_fa2_median_us(&samples[i]));
            let mins: [f64; 3] =
                std::array::from_fn(|i| samples[i].iter().copied().fold(f64::INFINITY, f64::min));
            let maxs: [f64; 3] = std::array::from_fn(|i| {
                samples[i].iter().copied().fold(f64::NEG_INFINITY, f64::max)
            });
            for (arm, name) in ["q4_fa2", "scalar_q4", "f16_fa2"].into_iter().enumerate() {
                eprintln!(
                    "q4_fa2_three_arm arch={} n_kv={n} splits={splits} arm={name} timing=host_launcher+route_kernels+one_sync warmup=5 abba_rounds=16 samples=32 median_us={:.3} min_us={:.3} max_us={:.3} raw=[{}]",
                    gpu.arch,
                    medians[arm],
                    mins[arm],
                    maxs[arm],
                    q4_fa2_raw_us(&samples[arm])
                );
            }
            eprintln!(
                "q4_fa2_three_arm arch={} n_kv={n} splits={splits} routes=q4_fa2:partial+merge,scalar_q4:decode,f16_fa2:partial+merge order=mirrored_ABCCBA q4_fa2_over_scalar={:.4} q4_fa2_over_f16={:.4} scalar_over_f16={:.4} correctness_q4_fa2_max_abs={q4_err:.3e} correctness_f16_fa2_max_abs={f16_err:.3e}",
                gpu.arch,
                medians[0] / medians[1],
                medians[0] / medians[2],
                medians[1] / medians[2]
            );
            drop(routes);
            for t in [slots, bias] {
                gpu.free_tensor(t).unwrap();
            }
        }

        gpu.free_tensor(q).unwrap();
        scratch.free(&mut gpu);
        for t in f16_k.into_iter().chain(f16_v) {
            gpu.free_tensor(t).unwrap();
        }
        planes.free(&mut gpu);
    }

    #[test]
    #[ignore = "requires gfx1100 and the HIP toolchain"]
    fn gpu_q8_rows_writer_matches_reference_and_preserves_canaries() {
        let mut gpu = Gpu::init().expect("GPU required");
        assert_eq!(gpu.arch, "gfx1100");
        ensure_q8_kernels(&mut gpu).expect("q8 kernels");

        let rows = 37usize;
        let row_bytes = 136usize;
        let mut k_src = vec![0.0f32; rows * 8 * 128];
        let mut v_src = vec![0.0f32; rows * 8 * 128];
        for r in 0..rows {
            for i in 0..8 * 128 {
                k_src[r * 8 * 128 + i] =
                    (((r * 8 * 128 + i) * 7919 + 17) % 2003) as f32 / 1001.0 - 1.0;
                v_src[r * 8 * 128 + i] =
                    (((r * 8 * 128 + i) * 3571 + 29) % 2017) as f32 / 1008.5 - 1.0;
            }
        }
        let kb = gpu.upload_f32(&k_src, &[rows, 8 * 128]).unwrap();
        let vb = gpu.upload_f32(&v_src, &[rows, 8 * 128]).unwrap();
        let mut k_stage = Vec::new();
        let mut v_stage = Vec::new();
        for _ in 0..8 {
            let poison = vec![0xa5u8; (rows + 1) * row_bytes];
            k_stage.push(gpu.upload_raw(&poison, &[poison.len()]).unwrap());
            v_stage.push(gpu.upload_raw(&poison, &[poison.len()]).unwrap());
        }
        // upload_raw is Raw; the writer validates the packed dtype.
        for t in k_stage.iter_mut().chain(v_stage.iter_mut()) {
            t.dtype = DType::Q8_0;
        }
        launch_kv_write_q8_rows(&mut gpu, &kb, &vb, &k_stage, &v_stage, rows, row_bytes)
            .expect("multi-row q8 writer");
        for h in 0..8 {
            let kout = gpu.download_raw_bytes(&k_stage[h]).unwrap();
            let vout = gpu.download_raw_bytes(&v_stage[h]).unwrap();
            for r in 0..rows {
                let ke = q8_quantize_row_f32(&k_src[(r * 8 + h) * 128..(r * 8 + h + 1) * 128]);
                let ve = q8_quantize_row_f32(&v_src[(r * 8 + h) * 128..(r * 8 + h + 1) * 128]);
                assert_eq!(
                    &kout[r * row_bytes..(r + 1) * row_bytes],
                    ke,
                    "Q8 K head {h} row {r}"
                );
                assert_eq!(
                    &vout[r * row_bytes..(r + 1) * row_bytes],
                    ve,
                    "Q8 V head {h} row {r}"
                );
            }
            assert!(kout[rows * row_bytes..].iter().all(|&b| b == 0xa5));
            assert!(vout[rows * row_bytes..].iter().all(|&b| b == 0xa5));
        }
        for t in [kb, vb].into_iter().chain(k_stage).chain(v_stage) {
            gpu.free_tensor(t).unwrap();
        }
    }

    #[test]
    #[ignore = "requires gfx1100 and the HIP toolchain"]
    fn gpu_q4_rows_writer_matches_reference_and_preserves_canaries() {
        let mut gpu = Gpu::init().expect("GPU required");
        assert_eq!(gpu.arch, "gfx1100");
        ensure_q4_kernels(&mut gpu).expect("q4 kernels");

        let rows = 37usize;
        let row_bytes = 72usize;
        let mut k_src = vec![0.0f32; rows * 8 * 128];
        let mut v_src = vec![0.0f32; rows * 8 * 128];
        for h in 0..8 {
            for i in 0..128 {
                // Row 1 is constant; row 0 stays zero.
                k_src[(8 + h) * 128 + i] = 2.5;
                v_src[(8 + h) * 128 + i] = -1.25;
            }
        }
        for r in 2..rows {
            for i in 0..8 * 128 {
                k_src[r * 8 * 128 + i] =
                    (((r * 8 * 128 + i) * 7919 + 17) % 2003) as f32 / 1001.0 - 1.0;
                v_src[r * 8 * 128 + i] =
                    (((r * 8 * 128 + i) * 3571 + 29) % 2017) as f32 / 1008.5 - 1.0;
            }
        }
        let kb = gpu.upload_f32(&k_src, &[rows, 8 * 128]).unwrap();
        let vb = gpu.upload_f32(&v_src, &[rows, 8 * 128]).unwrap();
        let mut k_stage = Vec::new();
        let mut v_stage = Vec::new();
        for _ in 0..8 {
            let poison = vec![0xa5u8; (rows + 1) * row_bytes];
            k_stage.push(gpu.upload_raw(&poison, &[poison.len()]).unwrap());
            v_stage.push(gpu.upload_raw(&poison, &[poison.len()]).unwrap());
        }
        // upload_raw is Raw; the writer validates the packed dtype.
        for t in k_stage.iter_mut().chain(v_stage.iter_mut()) {
            t.dtype = DType::Raw;
        }
        launch_kv_write_q4_rows(&mut gpu, &kb, &vb, &k_stage, &v_stage, rows, row_bytes)
            .expect("multi-row q4 writer");
        for h in 0..8 {
            let kout = gpu.download_raw_bytes(&k_stage[h]).unwrap();
            let vout = gpu.download_raw_bytes(&v_stage[h]).unwrap();
            for r in 0..rows {
                let ke = q4_quantize_row_f32(&k_src[(r * 8 + h) * 128..(r * 8 + h + 1) * 128]);
                let ve = q4_quantize_row_f32(&v_src[(r * 8 + h) * 128..(r * 8 + h + 1) * 128]);
                assert_eq!(
                    &kout[r * row_bytes..(r + 1) * row_bytes],
                    ke,
                    "Q4 K head {h} row {r}"
                );
                assert_eq!(
                    &vout[r * row_bytes..(r + 1) * row_bytes],
                    ve,
                    "Q4 V head {h} row {r}"
                );
            }
            assert!(kout[rows * row_bytes..].iter().all(|&b| b == 0xa5));
            assert!(vout[rows * row_bytes..].iter().all(|&b| b == 0xa5));
        }
        for t in [kb, vb].into_iter().chain(k_stage).chain(v_stage) {
            gpu.free_tensor(t).unwrap();
        }
    }

    #[test]
    #[ignore = "requires gfx1100 and the HIP toolchain"]
    fn gpu_fwht4_rows_writer_matches_reference_and_preserves_canaries() {
        let mut gpu = Gpu::init().expect("GPU required");
        assert_eq!(gpu.arch, "gfx1100");
        ensure_fwht4_lloyd4_kernels(&mut gpu).expect("fwht4 kernels");

        let rows = 37usize;
        let row_bytes = 68usize;
        let mut k_src = vec![0.0f32; rows * 8 * 128];
        let mut v_src = vec![0.0f32; rows * 8 * 128];
        for h in 0..8 {
            for i in 0..128 {
                // Row 1 is constant; row 0 stays zero.
                k_src[(8 + h) * 128 + i] = 2.5;
                v_src[(8 + h) * 128 + i] = -1.25;
            }
        }
        for r in 2..rows {
            for i in 0..8 * 128 {
                k_src[r * 8 * 128 + i] =
                    (((r * 8 * 128 + i) * 7919 + 17) % 2003) as f32 / 1001.0 - 1.0;
                v_src[r * 8 * 128 + i] =
                    (((r * 8 * 128 + i) * 3571 + 29) % 2017) as f32 / 1008.5 - 1.0;
            }
        }
        let kb = gpu.upload_f32(&k_src, &[rows, 8 * 128]).unwrap();
        let vb = gpu.upload_f32(&v_src, &[rows, 8 * 128]).unwrap();
        let mut k_stage = Vec::new();
        let mut v_stage = Vec::new();
        for _ in 0..8 {
            let poison = vec![0xa5u8; (rows + 1) * row_bytes];
            k_stage.push(gpu.upload_raw(&poison, &[poison.len()]).unwrap());
            v_stage.push(gpu.upload_raw(&poison, &[poison.len()]).unwrap());
        }
        // upload_raw is Raw; the writer validates the packed dtype.
        for t in k_stage.iter_mut().chain(v_stage.iter_mut()) {
            t.dtype = DType::Raw;
        }
        launch_kv_write_fwht4_lloyd4_rows(&mut gpu, &kb, &vb, &k_stage, &v_stage, rows, row_bytes)
            .expect("multi-row fwht4 writer");
        for h in 0..8 {
            let kout = gpu.download_raw_bytes(&k_stage[h]).unwrap();
            let vout = gpu.download_raw_bytes(&v_stage[h]).unwrap();
            // GPU warp reduction reassociates F32 norm additions relative to
            // the independent CPU reference. Codes stay byte-exact; cnorm
            // gets a few ulps (same contract as the singleton writer).
            for r in 0..rows {
                let ke =
                    fwht4_lloyd4_quantize_row_f32(&k_src[(r * 8 + h) * 128..(r * 8 + h + 1) * 128]);
                let ve =
                    fwht4_lloyd4_quantize_row_f32(&v_src[(r * 8 + h) * 128..(r * 8 + h + 1) * 128]);
                for (got, expected, side) in [(&kout, &ke, "K"), (&vout, &ve, "V")] {
                    let at = r * row_bytes;
                    assert_eq!(
                        &got[at + 4..at + row_bytes],
                        &expected[4..],
                        "fwht4 {side} head {h} row {r} payload"
                    );
                    let got_cnorm = f32::from_le_bytes(got[at..at + 4].try_into().unwrap());
                    let expected_cnorm = f32::from_le_bytes(expected[..4].try_into().unwrap());
                    assert!(got_cnorm.is_finite() && expected_cnorm.is_finite());
                    let tolerance = 2e-6 * expected_cnorm.abs().max(1.0);
                    assert!(
                        (got_cnorm - expected_cnorm).abs() <= tolerance,
                        "fwht4 {side} head {h} row {r} cnorm: got {got_cnorm:?}, \
                         expected {expected_cnorm:?}, tolerance {tolerance:?}"
                    );
                }
            }
            assert!(kout[rows * row_bytes..].iter().all(|&b| b == 0xa5));
            assert!(vout[rows * row_bytes..].iter().all(|&b| b == 0xa5));
        }
        for t in [kb, vb].into_iter().chain(k_stage).chain(v_stage) {
            gpu.free_tensor(t).unwrap();
        }
    }

    #[test]
    #[ignore = "requires gfx1100 and the HIP toolchain"]
    fn gpu_fwht_q_preconvert_matches_cpu_and_roundtrips() {
        let mut gpu = Gpu::init().expect("GPU required");
        assert_eq!(gpu.arch, "gfx1100");
        ensure_fwht4_lloyd4_kernels(&mut gpu).expect("fwht4 kernels");

        // Odd row count with a zero row and a constant row (edge norms).
        let rows = 37usize;
        let mut host = vec![0.0f32; rows * 24 * 128];
        for h in 0..24 {
            for i in 0..128 {
                host[(8 * 24 + h) * 128 + i] = 2.5;
            }
        }
        for r in 2..rows {
            for i in 0..24 * 128 {
                host[r * 24 * 128 + i] =
                    (((r * 24 * 128 + i) * 7919 + 17) % 2003) as f32 / 1001.0 - 1.0;
            }
        }
        let buf = gpu.upload_f32(&host, &[rows, 24 * 128]).unwrap();
        launch_fwht_q_preconvert(&mut gpu, &buf, rows).expect("q preconvert");
        let got = gpu.download_f32(&buf).expect("download rotated");
        // Device rotation matches the canonical D128 FWHT per 128-row.
        let signs1 = rdna_compute::gen_fwht_signs(42, 128);
        let signs2 = rdna_compute::gen_fwht_signs(1042, 128);
        let mut worst = 0.0f32;
        for r in 0..rows {
            for h in 0..24 {
                let mut want = [0.0f32; 128];
                want.copy_from_slice(&host[(r * 24 + h) * 128..(r * 24 + h + 1) * 128]);
                fwht128_cpu(&mut want, &signs1, &signs2, false);
                for d in 0..128 {
                    worst = worst.max((got[(r * 24 + h) * 128 + d] - want[d]).abs());
                }
            }
        }
        eprintln!("fwht q preconvert vs cpu: max|d| {worst:.3e}");
        assert!(worst <= 1e-5, "preconvert drift {worst:.3e}");
        // Inverse rotation recovers the input (the forward/inverse pair
        // applies the shared 1/128 scale exactly once each).
        launch_fwht_o_postinvert(&mut gpu, &buf, rows).expect("o postinvert");
        let back = gpu.download_f32(&buf).expect("download roundtrip");
        let mut rt = 0.0f32;
        for (x, y) in back.iter().zip(host.iter()) {
            rt = rt.max((x - y).abs());
        }
        eprintln!("fwht pre/post roundtrip: max|d| {rt:.3e}");
        assert!(rt <= 1e-5, "roundtrip drift {rt:.3e}");
        gpu.free_tensor(buf).unwrap();
    }

    #[test]
    #[ignore = "requires gfx1100 and the HIP toolchain"]
    fn gpu_q8_codec_and_scalar_attention_match_reference() {
        let mut gpu = Gpu::init().expect("GPU required");
        assert_eq!(gpu.arch, "gfx1100");
        ensure_q8_kernels(&mut gpu).expect("q8 kernels");

        let rows = 2usize;
        let row_bytes = 136usize;
        let mut k_src = vec![0.0f32; 8 * 128];
        let mut v_src = vec![0.0f32; 8 * 128];
        for h in 0..8 {
            for d in 0..128 {
                let i = h * 128 + d;
                k_src[i] = if h == 0 {
                    0.0
                } else {
                    (((i * 7919 + 17) % 2003) as f32 / 1001.0) - 1.0
                };
                v_src[i] = if h == 1 {
                    2.5
                } else {
                    (((i * 3571 + 29) % 2017) as f32 / 1008.5) - 1.0
                };
            }
        }
        let mut k_src2 = vec![0.0f32; 8 * 128];
        let mut v_src2 = vec![0.0f32; 8 * 128];
        for h in 0..8 {
            for d in 0..128 {
                let i = h * 128 + d;
                k_src2[i] = (((i * 4441 + 103) % 2029) as f32 / 1014.5) - 1.0;
                v_src2[i] = (((i * 6151 + 107) % 2039) as f32 / 1019.5) - 1.0;
            }
        }
        let k_bank = gpu.upload_f32(&k_src, &[8 * 128]).unwrap();
        let v_bank = gpu.upload_f32(&v_src, &[8 * 128]).unwrap();
        let k_bank2 = gpu.upload_f32(&k_src2, &[8 * 128]).unwrap();
        let v_bank2 = gpu.upload_f32(&v_src2, &[8 * 128]).unwrap();
        let mut k_cache = Vec::new();
        let mut v_cache = Vec::new();
        for _ in 0..8 {
            k_cache.push(gpu.alloc_tensor(&[rows * row_bytes], DType::Q8_0).unwrap());
            v_cache.push(gpu.alloc_tensor(&[rows * row_bytes], DType::Q8_0).unwrap());
        }
        assert_eq!(packed_cache_rows(&k_cache, &v_cache, row_bytes), Some(rows));
        for (wpos, (kb, vb)) in [(&k_bank, &v_bank), (&k_bank2, &v_bank2)]
            .into_iter()
            .enumerate()
        {
            launch_kv_write_q8_batched(&mut gpu, kb, vb, &k_cache, &v_cache, wpos, row_bytes)
                .unwrap();
        }
        for h in 0..8 {
            let kb = gpu.download_raw_bytes(&k_cache[h]).unwrap();
            let vb = gpu.download_raw_bytes(&v_cache[h]).unwrap();
            let ke = [
                q8_quantize_row_f32(&k_src[h * 128..(h + 1) * 128]),
                q8_quantize_row_f32(&k_src2[h * 128..(h + 1) * 128]),
            ];
            let ve = [
                q8_quantize_row_f32(&v_src[h * 128..(h + 1) * 128]),
                q8_quantize_row_f32(&v_src2[h * 128..(h + 1) * 128]),
            ];
            for p in 0..rows {
                assert_eq!(
                    &kb[p * row_bytes..(p + 1) * row_bytes],
                    &ke[p],
                    "Q8 K head {h} row {p}"
                );
                assert_eq!(
                    &vb[p * row_bytes..(p + 1) * row_bytes],
                    &ve[p],
                    "Q8 V head {h} row {p}"
                );
            }
        }

        // Interleave valid rows with every bad-slot class. The kernel must not
        // read K/V for -1, cache_rows, or i32::MAX; each has zero softmax weight.
        let physical = [Some(1usize), None, Some(0), None, None];
        let slot_values = [1i32, -1, 0, rows as i32, i32::MAX];
        let n_slots = slot_values.len();
        let mut q = vec![0.0f32; 24 * 128];
        let mut bias = vec![0.0f32; 24 * n_slots];
        for h in 0..24 {
            for d in 0..128 {
                q[h * 128 + d] = (((h * 128 + d) * 613 + 31) % 1021) as f32 / 510.5 - 1.0;
            }
            for k in 0..n_slots {
                bias[h * n_slots + k] = (((h * 17 + k * 13) % 101) as f32 / 50.0) - 1.0;
            }
        }
        let q_dev = gpu.upload_f32(&q, &[24 * 128]).unwrap();
        let bias_dev = gpu.upload_f32(&bias, &[24 * n_slots]).unwrap();
        let slot_bytes: Vec<u8> = slot_values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let slots = gpu.upload_raw(&slot_bytes, &[slot_bytes.len()]).unwrap();
        let out = gpu.alloc_tensor(&[24 * 128], DType::F32).unwrap();
        launch_attn(
            &mut gpu,
            &q_dev,
            &k_cache,
            &v_cache,
            &bias_dev,
            &slots,
            &out,
            n_slots,
            24,
            128,
            Inkling2KvMode::Q8,
        )
        .unwrap();
        let got = gpu.download_f32(&out).unwrap();

        let mut want = vec![0.0f32; 24 * 128];
        let inv_sqrt_d = 1.0f32 / 128.0f32.sqrt();
        for h in 0..24 {
            let kvh = h / 3;
            let krows = [
                q8_dequantize_row(
                    &q8_quantize_row_f32(&k_src[kvh * 128..(kvh + 1) * 128]),
                    128,
                ),
                q8_dequantize_row(
                    &q8_quantize_row_f32(&k_src2[kvh * 128..(kvh + 1) * 128]),
                    128,
                ),
            ];
            let vrows = [
                q8_dequantize_row(
                    &q8_quantize_row_f32(&v_src[kvh * 128..(kvh + 1) * 128]),
                    128,
                ),
                q8_dequantize_row(
                    &q8_quantize_row_f32(&v_src2[kvh * 128..(kvh + 1) * 128]),
                    128,
                ),
            ];
            for d in 0..128 {
                let mut m = 0.0f32;
                let mut l = 1.0f32;
                let mut o = 0.0f32;
                for k in 0..n_slots {
                    // Absent keys leave the online-softmax sink state unchanged.
                    let Some(row) = physical[k] else {
                        continue;
                    };
                    let mut sh = [0.0f32; 128];
                    for dim in 0..128 {
                        sh[dim] = q[h * 128 + dim] * krows[row][dim];
                    }
                    for s in [64, 32, 16, 8, 4, 2, 1] {
                        for dim in 0..s {
                            sh[dim] += sh[dim + s];
                        }
                    }
                    let score = sh[0] * inv_sqrt_d + bias[h * n_slots + k];
                    let m_new = m.max(score);
                    let a = (m - m_new).exp();
                    let e = (score - m_new).exp();
                    l = l * a + e;
                    o = o * a + e * vrows[row][d];
                    m = m_new;
                }
                want[h * 128 + d] = o / l;
            }
        }
        let mut max_diff = 0.0f32;
        for (g, w) in got.iter().zip(&want) {
            assert!(g.is_finite());
            max_diff = max_diff.max((g - w).abs());
        }
        assert!(max_diff <= 1e-4, "q8 scalar attention max diff {max_diff}");
        eprintln!("q8 codec + scalar attention + bad slots: PASS max_diff={max_diff:.3e}");

        for t in [
            k_bank, v_bank, k_bank2, v_bank2, q_dev, bias_dev, slots, out,
        ]
        .into_iter()
        .chain(k_cache)
        .chain(v_cache)
        {
            gpu.free_tensor(t).unwrap();
        }
    }

    #[test]
    #[ignore = "requires gfx1100 and the HIP toolchain"]
    fn gpu_q4_codec_allocation_and_scalar_attention_match_reference() {
        let mut gpu = Gpu::init().expect("GPU required");
        assert_eq!(gpu.arch, "gfx1100");
        ensure_q4_kernels(&mut gpu).expect("q4 kernels");
        let cfg = crate::config::Inkling2Config::from_metadata_json(crate::TEST_METADATA).unwrap();
        let state =
            Inkling2GpuState::new_with_max_seq_and_mode(&mut gpu, &cfg, 2, Inkling2KvMode::Q4)
                .unwrap();
        assert_eq!(state.kv_mode, Inkling2KvMode::Q4);
        // Exact-gfx1100 Q4 loads admit the KT64 one-row decode FA2 route.
        assert!(state.attn_fa2);
        let rows = 2usize;
        let row_bytes = 72usize;
        assert_eq!(
            state.kv_bytes,
            cfg.loop_cfg.n_slot() as u64
                * cfg.n_head_kv as u64
                * 2
                * rows as u64
                * row_bytes as u64
        );
        for t in state.k_cache[0].iter().chain(state.v_cache[0].iter()) {
            assert_eq!(t.dtype, DType::Raw);
            assert_eq!(t.shape, vec![rows * row_bytes]);
            assert_eq!(t.byte_size(), rows * row_bytes);
            assert!(t.buf.size() >= rows * row_bytes);
        }
        assert_eq!(
            packed_cache_rows(&state.k_cache[0], &state.v_cache[0], row_bytes),
            Some(rows)
        );

        let mut k_src = vec![0.0f32; 8 * 128];
        let mut v_src = vec![0.0f32; 8 * 128];
        for h in 0..8 {
            for d in 0..128 {
                let i = h * 128 + d;
                k_src[i] = if h == 0 {
                    0.0
                } else {
                    (((i * 7919 + 17) % 2003) as f32 / 1001.0) - 1.0
                };
                v_src[i] = if h == 1 {
                    2.5
                } else {
                    (((i * 3571 + 29) % 2017) as f32 / 1008.5) - 1.0
                };
            }
        }
        let mut k_src2 = vec![0.0f32; 8 * 128];
        let mut v_src2 = vec![0.0f32; 8 * 128];
        for h in 0..8 {
            for d in 0..128 {
                let i = h * 128 + d;
                k_src2[i] = (((i * 4441 + 103) % 2029) as f32 / 1014.5) - 1.0;
                v_src2[i] = (((i * 6151 + 107) % 2039) as f32 / 1019.5) - 1.0;
            }
        }
        let k_bank = gpu.upload_f32(&k_src, &[8 * 128]).unwrap();
        let v_bank = gpu.upload_f32(&v_src, &[8 * 128]).unwrap();
        let k_bank2 = gpu.upload_f32(&k_src2, &[8 * 128]).unwrap();
        let v_bank2 = gpu.upload_f32(&v_src2, &[8 * 128]).unwrap();
        for (wpos, (kb, vb)) in [(&k_bank, &v_bank), (&k_bank2, &v_bank2)]
            .into_iter()
            .enumerate()
        {
            launch_kv_write_q4_batched(
                &mut gpu,
                kb,
                vb,
                &state.k_cache[0],
                &state.v_cache[0],
                wpos,
                row_bytes,
            )
            .unwrap();
        }
        for h in 0..8 {
            let kb = gpu.download_raw_bytes(&state.k_cache[0][h]).unwrap();
            let vb = gpu.download_raw_bytes(&state.v_cache[0][h]).unwrap();
            let ke = [
                q4_quantize_row_f32(&k_src[h * 128..(h + 1) * 128]),
                q4_quantize_row_f32(&k_src2[h * 128..(h + 1) * 128]),
            ];
            let ve = [
                q4_quantize_row_f32(&v_src[h * 128..(h + 1) * 128]),
                q4_quantize_row_f32(&v_src2[h * 128..(h + 1) * 128]),
            ];
            for p in 0..rows {
                assert_eq!(
                    &kb[p * row_bytes..(p + 1) * row_bytes],
                    &ke[p],
                    "Q4 K head {h} row {p}"
                );
                assert_eq!(
                    &vb[p * row_bytes..(p + 1) * row_bytes],
                    &ve[p],
                    "Q4 V head {h} row {p}"
                );
            }
        }

        // Interleave valid rows with every bad-slot class. The kernel must not
        // read K/V for -1, cache_rows, or i32::MAX; each has zero softmax weight.
        let physical = [Some(1usize), None, Some(0), None, None];
        let slot_values = [1i32, -1, 0, rows as i32, i32::MAX];
        let n_slots = slot_values.len();
        let mut q = vec![0.0f32; 24 * 128];
        let mut bias = vec![0.0f32; 24 * n_slots];
        for h in 0..24 {
            for d in 0..128 {
                q[h * 128 + d] = (((h * 128 + d) * 613 + 31) % 1021) as f32 / 510.5 - 1.0;
            }
            for k in 0..n_slots {
                bias[h * n_slots + k] = (((h * 17 + k * 13) % 101) as f32 / 50.0) - 1.0;
            }
        }
        let q_dev = gpu.upload_f32(&q, &[24 * 128]).unwrap();
        let bias_dev = gpu.upload_f32(&bias, &[24 * n_slots]).unwrap();
        let slot_bytes: Vec<u8> = slot_values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let slots = gpu.upload_raw(&slot_bytes, &[slot_bytes.len()]).unwrap();
        let out = gpu.alloc_tensor(&[24 * 128], DType::F32).unwrap();
        launch_attn(
            &mut gpu,
            &q_dev,
            &state.k_cache[0],
            &state.v_cache[0],
            &bias_dev,
            &slots,
            &out,
            n_slots,
            24,
            128,
            Inkling2KvMode::Q4,
        )
        .unwrap();
        let got = gpu.download_f32(&out).unwrap();

        let f16_row = |row: Vec<f32>| {
            row.into_iter()
                .map(|v| half::f16::from_f32(v).to_f32())
                .collect::<Vec<_>>()
        };
        let mut want = vec![0.0f32; 24 * 128];
        let inv_sqrt_d = 1.0f32 / 128.0f32.sqrt();
        for h in 0..24 {
            let kvh = h / 3;
            let krows = [
                f16_row(q4_decode(
                    7,
                    &q4_quantize_row_f32(&k_src[kvh * 128..(kvh + 1) * 128]),
                    128,
                )),
                f16_row(q4_decode(
                    7,
                    &q4_quantize_row_f32(&k_src2[kvh * 128..(kvh + 1) * 128]),
                    128,
                )),
            ];
            let vrows = [
                f16_row(q4_decode(
                    7,
                    &q4_quantize_row_f32(&v_src[kvh * 128..(kvh + 1) * 128]),
                    128,
                )),
                f16_row(q4_decode(
                    7,
                    &q4_quantize_row_f32(&v_src2[kvh * 128..(kvh + 1) * 128]),
                    128,
                )),
            ];
            for d in 0..128 {
                let mut m = 0.0f32;
                let mut l = 1.0f32;
                let mut o = 0.0f32;
                for k in 0..n_slots {
                    // Absent keys leave the online-softmax sink state unchanged.
                    let Some(row) = physical[k] else {
                        continue;
                    };
                    let mut sh = [0.0f32; 128];
                    for dim in 0..128 {
                        sh[dim] = q[h * 128 + dim] * krows[row][dim];
                    }
                    for s in [64, 32, 16, 8, 4, 2, 1] {
                        for dim in 0..s {
                            sh[dim] += sh[dim + s];
                        }
                    }
                    let score = sh[0] * inv_sqrt_d + bias[h * n_slots + k];
                    let m_new = m.max(score);
                    let a = (m - m_new).exp();
                    let e = (score - m_new).exp();
                    l = l * a + e;
                    o = o * a + e * vrows[row][d];
                    m = m_new;
                }
                want[h * 128 + d] = o / l;
            }
        }
        let mut max_diff = 0.0f32;
        for (g, w) in got.iter().zip(&want) {
            assert!(g.is_finite());
            max_diff = max_diff.max((g - w).abs());
        }
        assert!(max_diff <= 1e-4, "q4 scalar attention max diff {max_diff}");
        eprintln!(
            "q4 allocation + codec + scalar attention + bad slots: PASS max_diff={max_diff:.3e}"
        );

        for t in [
            k_bank, v_bank, k_bank2, v_bank2, q_dev, bias_dev, slots, out,
        ] {
            gpu.free_tensor(t).unwrap();
        }
        state.free_gpu(&mut gpu);
    }

    fn run_fwht_lloyd_hardware_oracle(bits: usize) {
        let (mode, row_bytes) = match bits {
            4 => (Inkling2KvMode::Fwht4Lloyd4, 68),
            3 => (Inkling2KvMode::Fwht3Lloyd3, 52),
            2 => (Inkling2KvMode::Fwht2Lloyd2, 36),
            _ => panic!("unsupported hardware oracle width {bits}"),
        };
        let label = format!("fwht{bits}/lloyd{bits}");
        let mut gpu = Gpu::init().expect("GPU required");
        assert_eq!(gpu.arch, "gfx1100");
        match bits {
            4 => ensure_fwht4_lloyd4_kernels(&mut gpu).expect("fwht4/lloyd4 kernels"),
            3 => ensure_fwht3_lloyd3_kernels(&mut gpu).expect("fwht3/lloyd3 kernels"),
            2 => ensure_fwht2_lloyd2_kernels(&mut gpu).expect("fwht2/lloyd2 kernels"),
            _ => unreachable!(),
        }
        let cfg = crate::config::Inkling2Config::from_metadata_json(crate::TEST_METADATA).unwrap();
        let mut state =
            Inkling2GpuState::new_with_max_seq_and_mode(&mut gpu, &cfg, 1025, mode).unwrap();
        assert_eq!(state.kv_mode, mode);
        assert!(!state.attn_fa2);
        let full_visit = (0..cfg.loop_cfg.n_slot())
            .find(|&visit| !cfg.swa_layers[cfg.loop_cfg.layer_phys(visit)])
            .unwrap();
        assert_eq!(state.visit_rows[full_visit], 1025);
        let swa_visit = (0..cfg.loop_cfg.n_slot())
            .find(|&visit| cfg.swa_layers[cfg.loop_cfg.layer_phys(visit)])
            .unwrap();
        assert_eq!(state.visit_rows[swa_visit], 1024);
        let embed_row_bytes = cfg.n_embd / 256 * 136;
        let frozen_err =
            crate::decode_step::DecodeArena::new(&mut gpu, &cfg, &state, embed_row_bytes)
                .err()
                .expect("packed KV must refuse the frozen body");
        assert!(frozen_err.contains("requires F16 KV"));

        // GPU warp reduction reassociates F32 norm additions relative to the
        // independent CPU reference. Codes stay byte-exact; cnorm gets a few ulps.
        let assert_record = |got: &[u8], expected: &[u8], record_label: &str| {
            assert_eq!(got.len(), row_bytes);
            assert_eq!(expected.len(), row_bytes);
            assert_eq!(&got[4..], &expected[4..], "{record_label} payload");
            let got_cnorm = f32::from_le_bytes(got[..4].try_into().unwrap());
            let expected_cnorm = f32::from_le_bytes(expected[..4].try_into().unwrap());
            assert!(got_cnorm.is_finite() && expected_cnorm.is_finite());
            let tolerance = 2e-6 * expected_cnorm.abs().max(1.0);
            assert!(
                (got_cnorm - expected_cnorm).abs() <= tolerance,
                "{record_label} cnorm: got {got_cnorm:?}, expected {expected_cnorm:?}, tolerance {tolerance:?}"
            );
        };
        for t in state.k_cache[full_visit]
            .iter()
            .chain(state.v_cache[full_visit].iter())
        {
            assert_eq!(t.dtype, DType::Raw);
            assert_eq!(t.shape, vec![1025 * row_bytes]);
            assert_eq!(t.byte_size(), 1025 * row_bytes);
        }
        assert_eq!(
            packed_cache_rows(
                &state.k_cache[full_visit],
                &state.v_cache[full_visit],
                row_bytes,
            ),
            Some(1025)
        );

        let mut k_src = Vec::new();
        let mut v_src = Vec::new();
        for bank in 0..3 {
            let mut k = vec![0.0f32; 8 * 128];
            let mut v = vec![0.0f32; 8 * 128];
            for h in 0..8 {
                for d in 0..128 {
                    let i = h * 128 + d;
                    k[i] = if h == 0 && bank != 1 {
                        0.0
                    } else if h == 1 && bank == 1 {
                        -1.5
                    } else {
                        (((i * 7919 + bank * 101 + 17) % 2003) as f32 / 1001.0) - 1.0
                    };
                    v[i] = if h == 1 && bank != 2 {
                        2.5
                    } else if h == 0 && bank == 2 {
                        0.0
                    } else {
                        (((i * 3571 + bank * 211 + 29) % 2017) as f32 / 1008.5) - 1.0
                    };
                }
            }
            k_src.push(k);
            v_src.push(v);
        }
        let mut banks = Vec::new();
        for bank in 0..3 {
            banks.push((
                gpu.upload_f32(&k_src[bank], &[8 * 128]).unwrap(),
                gpu.upload_f32(&v_src[bank], &[8 * 128]).unwrap(),
            ));
        }
        let encode = |x: &[f32]| {
            if bits == 4 {
                fwht4_lloyd4_quantize_row_f32(x)
            } else {
                fwht_lloyd_quantize_row_f32(x, bits)
            }
        };
        for (bank, wpos) in [0usize, 1023, 1024].into_iter().enumerate() {
            if bits == 4 {
                launch_kv_write_fwht4_lloyd4_batched(
                    &mut gpu,
                    &banks[bank].0,
                    &banks[bank].1,
                    &state.k_cache[full_visit],
                    &state.v_cache[full_visit],
                    wpos,
                    row_bytes,
                )
            } else {
                launch_kv_write_fwht_lloyd_batched(
                    &mut gpu,
                    &banks[bank].0,
                    &banks[bank].1,
                    &state.k_cache[full_visit],
                    &state.v_cache[full_visit],
                    wpos,
                    row_bytes,
                    bits,
                )
            }
            .unwrap();
        }

        let mut k_full = vec![Vec::new(); 8];
        let mut v_full = vec![Vec::new(); 8];
        for h in 0..8 {
            let mut k = vec![0u8; 1025 * row_bytes];
            let mut v = vec![0u8; 1025 * row_bytes];
            for (bank, wpos) in [0usize, 1023, 1024].into_iter().enumerate() {
                let ke = encode(&k_src[bank][h * 128..(h + 1) * 128]);
                let ve = encode(&v_src[bank][h * 128..(h + 1) * 128]);
                k[wpos * row_bytes..(wpos + 1) * row_bytes].copy_from_slice(&ke);
                v[wpos * row_bytes..(wpos + 1) * row_bytes].copy_from_slice(&ve);
            }
            let k_dev = gpu
                .download_raw_bytes(&state.k_cache[full_visit][h])
                .unwrap();
            let v_dev = gpu
                .download_raw_bytes(&state.v_cache[full_visit][h])
                .unwrap();
            for wpos in [0usize, 1023, 1024] {
                let at = wpos * row_bytes;
                assert_record(
                    &k_dev[at..at + row_bytes],
                    &k[at..at + row_bytes],
                    &format!("fwht{bits} K head {h} slot {wpos}"),
                );
                assert_record(
                    &v_dev[at..at + row_bytes],
                    &v[at..at + row_bytes],
                    &format!("lloyd{bits} V head {h} slot {wpos}"),
                );
            }
            k_full[h] = k;
            v_full[h] = v;
        }

        // SWA wrap: logical position 1024 replaces physical slot 0. The other
        // edge slot 1023 retains logical position 1023.
        for (bank, wpos) in [(0, 0usize), (1, 1023), (2, 0)] {
            if bits == 4 {
                launch_kv_write_fwht4_lloyd4_batched(
                    &mut gpu,
                    &banks[bank].0,
                    &banks[bank].1,
                    &state.k_cache[swa_visit],
                    &state.v_cache[swa_visit],
                    wpos,
                    row_bytes,
                )
            } else {
                launch_kv_write_fwht_lloyd_batched(
                    &mut gpu,
                    &banks[bank].0,
                    &banks[bank].1,
                    &state.k_cache[swa_visit],
                    &state.v_cache[swa_visit],
                    wpos,
                    row_bytes,
                    bits,
                )
            }
            .unwrap();
        }
        let swa_rows = state.visit_rows[swa_visit];
        for pos in 1..=1024 {
            state.visit_pos_tags[swa_visit][swa_slot(pos, swa_rows)] = pos as u32;
        }
        let (wrap_slots, wrap_dists) =
            swa_gather_map(&state.visit_pos_tags[swa_visit], 1024, swa_rows).unwrap();
        assert_eq!(wrap_slots.last(), Some(&0));
        assert_eq!(wrap_dists.last(), Some(&0));
        let mut k_wrap = vec![Vec::new(); 8];
        let mut v_wrap = vec![Vec::new(); 8];
        for h in 0..8 {
            let mut k = vec![0u8; swa_rows * row_bytes];
            let mut v = vec![0u8; swa_rows * row_bytes];
            for (bank, wpos) in [(1, 1023usize), (2, 0)] {
                let ke = encode(&k_src[bank][h * 128..(h + 1) * 128]);
                let ve = encode(&v_src[bank][h * 128..(h + 1) * 128]);
                k[wpos * row_bytes..(wpos + 1) * row_bytes].copy_from_slice(&ke);
                v[wpos * row_bytes..(wpos + 1) * row_bytes].copy_from_slice(&ve);
            }
            let k_dev = gpu
                .download_raw_bytes(&state.k_cache[swa_visit][h])
                .unwrap();
            let v_dev = gpu
                .download_raw_bytes(&state.v_cache[swa_visit][h])
                .unwrap();
            for wpos in [0usize, 1023] {
                let at = wpos * row_bytes;
                assert_record(
                    &k_dev[at..at + row_bytes],
                    &k[at..at + row_bytes],
                    &format!("fwht{bits} wrap K head {h} slot {wpos}"),
                );
                assert_record(
                    &v_dev[at..at + row_bytes],
                    &v[at..at + row_bytes],
                    &format!("lloyd{bits} wrap V head {h} slot {wpos}"),
                );
            }
            k_wrap[h] = k;
            v_wrap[h] = v;
        }

        let mut check_attn = |visit: usize,
                              slot_values: &[i32],
                              k_ref: &[Vec<u8>],
                              v_ref: &[Vec<u8>]| {
            let cache_rows = state.visit_rows[visit];
            let n_slots = slot_values.len();
            let mut q = vec![0.0f32; 24 * 128];
            let mut bias = vec![0.0f32; 24 * n_slots];
            for h in 0..24 {
                for d in 0..128 {
                    q[h * 128 + d] = (((h * 128 + d) * 613 + 31) % 1021) as f32 / 510.5 - 1.0;
                }
                for k in 0..n_slots {
                    bias[h * n_slots + k] = (((h * 17 + k * 13) % 101) as f32 / 50.0) - 1.0;
                }
            }
            let q_dev = gpu.upload_f32(&q, &[24 * 128]).unwrap();
            let bias_dev = gpu.upload_f32(&bias, &[24 * n_slots]).unwrap();
            let slot_bytes: Vec<u8> = slot_values.iter().flat_map(|v| v.to_le_bytes()).collect();
            let slots = gpu.upload_raw(&slot_bytes, &[slot_bytes.len()]).unwrap();
            let out = gpu.alloc_tensor(&[24 * 128], DType::F32).unwrap();
            launch_attn(
                &mut gpu,
                &q_dev,
                &state.k_cache[visit],
                &state.v_cache[visit],
                &bias_dev,
                &slots,
                &out,
                n_slots,
                24,
                128,
                mode,
            )
            .unwrap();
            let got = gpu.download_f32(&out).unwrap();
            let want = if bits == 4 {
                fwht4_lloyd4_attention_reference(&q, k_ref, v_ref, &bias, slot_values, cache_rows)
            } else {
                fwht_lloyd_attention_reference(
                    &q,
                    k_ref,
                    v_ref,
                    &bias,
                    slot_values,
                    cache_rows,
                    row_bytes,
                    bits,
                )
            };
            let mut max_diff = 0.0f32;
            for (g, w) in got.iter().zip(&want) {
                assert!(g.is_finite());
                max_diff = max_diff.max((g - w).abs());
            }
            assert!(max_diff <= 1e-4, "{label} attention max diff {max_diff}");
            for t in [q_dev, bias_dev, slots, out] {
                gpu.free_tensor(t).unwrap();
            }
            max_diff
        };
        let full_diff = check_attn(
            full_visit,
            &[1024, 1023, 0, -1, 1025, i32::MAX],
            &k_full,
            &v_full,
        );
        let wrap_diff = check_attn(swa_visit, &[0, 1023, 1024, -1, i32::MAX], &k_wrap, &v_wrap);

        state.reset_session_state(&mut gpu).unwrap();
        assert_eq!(state.seq_pos, 0);
        assert!(state.visit_cap.iter().all(|&n| n == 0));
        assert!(
            state
                .visit_pos_tags
                .iter()
                .flat_map(|tags| tags.iter())
                .all(|&tag| tag == 0)
        );
        assert_eq!(state.kv_mode, mode);
        assert!(!state.attn_fa2);
        eprintln!(
            "{label} codec + reversed/wrap/bad slots + reset: PASS full_diff={full_diff:.3e} wrap_diff={wrap_diff:.3e}"
        );

        for (k, v) in banks {
            gpu.free_tensor(k).unwrap();
            gpu.free_tensor(v).unwrap();
        }
        state.free_gpu(&mut gpu);
        let swapped = Inkling2GpuState::new_with_max_seq_and_mode(&mut gpu, &cfg, 2, mode).unwrap();
        assert_eq!(swapped.kv_mode, mode);
        assert!(!swapped.attn_fa2);
        assert_eq!(swapped.k_cache[0][0].shape, vec![2 * row_bytes]);
        swapped.free_gpu(&mut gpu);
    }

    #[test]
    #[ignore = "requires gfx1100 and the HIP toolchain; run the fwht4/lloyd4 hardware oracle explicitly"]
    fn gpu_fwht4_lloyd4_codec_attention_and_state_match_reference() {
        run_fwht_lloyd_hardware_oracle(4);
    }

    #[test]
    #[ignore = "requires gfx1100 and the HIP toolchain; run the fwht3/lloyd3 hardware oracle explicitly"]
    fn gpu_fwht3_lloyd3_codec_attention_and_state_match_reference() {
        run_fwht_lloyd_hardware_oracle(3);
    }

    #[test]
    #[ignore = "requires gfx1100 and the HIP toolchain; run the fwht2/lloyd2 hardware oracle explicitly"]
    fn gpu_fwht2_lloyd2_codec_attention_and_state_match_reference() {
        run_fwht_lloyd_hardware_oracle(2);
    }

    #[test]
    fn head_view_short_buffer_fails_closed() {
        // [8, 128] F32 head bank = 4096 B; head 7 needs [3584, 4096).
        let backing = vec![0u8; 4096];
        let bank = fake_tensor(&backing, vec![1024], DType::F32);
        let v = head_view(&bank, 7, 128).expect("exact head must view");
        assert_eq!(v.shape, vec![128]);
        assert_eq!(v.buf.size(), 512);
        // Head past the end, and a truncated bank: Err, never a panic.
        assert!(head_view(&bank, 8, 128).is_err());
        let short = fake_tensor(&backing[..4000], vec![1000], DType::F32);
        assert!(head_view(&short, 7, 128).is_err());
        // Oversized pool buffer takes the logical prefix.
        let big = vec![0u8; 5000];
        let big_bank = fake_tensor(&big, vec![1250], DType::F32);
        assert_eq!(head_view(&big_bank, 0, 128).unwrap().buf.size(), 512);
        // Wrong dtype fails closed.
        let f16 = fake_tensor(&backing, vec![1024], DType::F16);
        assert!(head_view(&f16, 0, 128).is_err());
    }
}
