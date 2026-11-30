// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Bandwidth-bound kernels of the Inkling-2-Mini DSpark draft (8 block rows
//! through three pre-norm layers, the committed-row ingest, the Markov head),
//! each bit-identical to the launch chain it replaces in
//! `hipfire-arch-inkling2::dspark_body`:
//!
//! * [`Gpu::dspark_gemm`] / [`Gpu::dspark_gemm_ex`]: `Y[n, m] = X[n, K] · W[m, K]ᵀ`
//!   for `n <= 8` rows, BF16 weight, F32 activation, with the per-output
//!   arithmetic of `gemm_bf16_xf32_batched` (lane-strided FMA over k, width-32
//!   shuffle tree, so also of `gemm_f32_batched` on the widened weight). Only
//!   the register layout differs: a wave owns `os` outputs and keeps `os × 8`
//!   accumulators, every weight element is read once for all rows, `ur` k steps
//!   of loads are issued ahead of their FMAs. It optionally rounds the
//!   activation to BF16 on load and the result to BF16 on store (the
//!   `ffn_round_bf16_f32` launches the chain runs around every projection),
//!   splits the output rows over up to three destination buffers so that fused
//!   weights (`q;k;v`, `gate;up`, `k_ctx;v_ctx`) land in the buffers the
//!   chain's consumers read, adds a per-output bias, and can read the
//!   activation as two sources (`[x_row | shared]`).
//! * [`Gpu::dspark_qk_post`]: per-head RMSNorm, BF16 round, NeoX RoPE and BF16
//!   round of Q and K (the chain's `rmsnorm_batched`, `ffn_round_bf16_f32`,
//!   `rope_batched_f32`, `ffn_round_bf16_f32`), K and V written to the
//!   context-cache slots.
//! * [`Gpu::dspark_add_norm`]: residual add, BF16 residual store, RMSNorm of the
//!   F32 sum and BF16 round (the chain's `add_f32`, copy, round, `rmsnorm_batched`,
//!   round).
//! * [`Gpu::dspark_mix_norm`]: the tap mix `Σ_t α_t · bf16(tap_t)` (scale, copy,
//!   add chain), RMSNorm and BF16 round.
//! * [`Gpu::dspark_tap_ring`]: rounded tap rows into the f_rnn ring.
//! * [`Gpu::dspark_markov_step`]: one step of the Markov head's recurrence (state,
//!   previous-id embedding, `rnn_proj` recurrent GEMV, gates, state update).
//! * [`Gpu::dspark_fold`]: the folded `hidden_out` GEMV with the logit epilogue
//!   (bias, base logits, softcap, three BF16 roundings).

use std::ffi::c_void;

use crate::dispatch::{launch_params_blob, DType, Gpu, GpuTensor};
use hip_bridge::{HipError, HipResult};

/// Runtime module name of [`DSPARK_TOWER_HIP_SRC`].
pub const DSPARK_TOWER_MODULE: &str = "dspark_tower";

/// Activation rows of [`Gpu::dspark_gemm`] (the draft block).
pub const DSPARK_GEMM_ROWS: usize = 8;

/// Register layout of one [`Gpu::dspark_gemm`] launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DsparkGemmCfg {
    /// Outputs per wave (8 waves per CTA): 1, 2, 4 or 8.
    pub os: usize,
    /// k steps of loads ahead of their FMAs: 4, 8 or 16 (`k % (32 * ur) == 0`).
    pub ur: usize,
    /// Round the F32 activation to BF16 (RNE) as it is loaded.
    pub round_x: bool,
    /// Round each result to BF16 (RNE) as it is stored.
    pub round_out: bool,
}

impl DsparkGemmCfg {
    /// `(os, ur)` pairs that have a compiled kernel (an 8-output wave at 16 k
    /// steps would not fit the register file).
    pub const LAYOUTS: [(usize, usize); 11] = [
        (1, 4),
        (1, 8),
        (1, 16),
        (2, 4),
        (2, 8),
        (2, 16),
        (4, 4),
        (4, 8),
        (4, 16),
        (8, 4),
        (8, 8),
    ];

    fn symbol(self) -> String {
        format!(
            "dspark_gemm_o{}_u{}_x{}",
            self.os, self.ur, self.round_x as u8
        )
    }
}

/// Optional operands of [`Gpu::dspark_gemm_ex`].
#[derive(Clone, Copy, Default)]
pub struct DsparkGemmIo<'a> {
    /// Row stride of `x` in elements (`0`: `k`, dense rows).
    pub x_stride: usize,
    /// A second activation shared by every row and the first column it serves:
    /// `x'[n, kk] = kk < split ? x[n, kk] : shared[kk - split]`.
    pub x_shared: Option<(&'a GpuTensor, usize)>,
    /// `[m]` F32 added to every output before the result rounding.
    pub bias: Option<&'a GpuTensor>,
}

/// One kernel per (outputs per wave, k unroll, activation rounding); the result
/// rounding is a runtime flag (the epilogue).
pub const DSPARK_TOWER_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>

static __device__ __forceinline__ float dt_rne(float x) {
    unsigned int u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return x;  // NaN passes through
    u += 0x7fffu + ((u >> 16) & 1u);
    u &= 0xffff0000u;
    return __uint_as_float(u);
}

static __device__ __forceinline__ float dt_b2f(unsigned short v) {
    return __uint_as_float(((unsigned int)v) << 16);
}

// Y[n, m] = sum_k float(A[m, k]) * x'[n, k], n < N <= 8. Per output the
// arithmetic is gemm_bf16_xf32_batched: lane l accumulates `sum += a * x` over
// k = l, l + 32, ... ascending, then the width-32 shfl_down tree 16..1.
// x'[n, k] = k < ksplit ? X[n * xstride + k] : X2[k - ksplit].
// Wave g of the CTA owns outputs m0 + g + 8 * i, i < OS (m0 = blockIdx.x * 8 * OS).
// Output m (+ bias[m] when given) goes to Y0 (row stride m1) when m < m1, to Y1
// (row stride m2 - m1) when m < m2, else to Y2 (row stride M - m2).
// K must be a multiple of 32 * UR.
template <int OS, int UR, int RX>
__device__ __forceinline__ void dt_gemm_body(
    const unsigned short* __restrict__ A,
    const float* __restrict__ X,
    const float* __restrict__ X2,
    float* __restrict__ Y0,
    float* __restrict__ Y1,
    float* __restrict__ Y2,
    const float* __restrict__ bias,
    int M, int K, int N, int m1, int m2, int ro, int xstride, int ksplit
) {
    constexpr int NT = 8;
    constexpr int NW = 8;
    const int lane = threadIdx.x & 31;
    const int grp = threadIdx.x >> 5;
    const int m0 = blockIdx.x * (NW * OS);

    const unsigned short* wp[OS];
#pragma unroll
    for (int i = 0; i < OS; ++i) {
        int m = m0 + grp + NW * i;
        m = m < M ? m : M - 1;
        wp[i] = A + (size_t)m * K;
    }
    size_t xo[NT];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        const int n = j < N ? j : N - 1;
        xo[j] = (size_t)n * xstride;
    }

    float sum[OS][NT];
#pragma unroll
    for (int i = 0; i < OS; ++i) {
#pragma unroll
        for (int j = 0; j < NT; ++j) sum[i][j] = 0.0f;
    }

    for (int k0 = lane; k0 < K; k0 += 32 * UR) {
        float x[UR][NT];
        unsigned short w[UR][OS];
#pragma unroll
        for (int u = 0; u < UR; ++u) {
            const int k = k0 + 32 * u;
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const float v = k < ksplit ? X[xo[j] + k] : X2[k - ksplit];
                x[u][j] = RX ? dt_rne(v) : v;
            }
#pragma unroll
            for (int i = 0; i < OS; ++i) w[u][i] = wp[i][k];
        }
#pragma unroll
        for (int u = 0; u < UR; ++u) {
#pragma unroll
            for (int i = 0; i < OS; ++i) {
                const float a = dt_b2f(w[u][i]);
#pragma unroll
                for (int j = 0; j < NT; ++j) sum[i][j] += a * x[u][j];
            }
        }
    }

#pragma unroll
    for (int i = 0; i < OS; ++i) {
        const int m = m0 + grp + NW * i;
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            float v = sum[i][j];
            for (int offset = 16; offset > 0; offset >>= 1)
                v += __shfl_down(v, offset, 32);
            if (lane == 0 && m < M && j < N) {
                if (bias != nullptr) v = __fadd_rn(v, bias[m]);
                if (ro) v = dt_rne(v);
                if (m < m1) Y0[(size_t)j * m1 + m] = v;
                else if (m < m2) Y1[(size_t)j * (m2 - m1) + (m - m1)] = v;
                else Y2[(size_t)j * (M - m2) + (m - m2)] = v;
            }
        }
    }
}

#define DT_GEMM(OS, UR, RX)                                                                   \
    extern "C" __launch_bounds__(256) __global__ void dspark_gemm_o##OS##_u##UR##_x##RX(      \
        const unsigned short* __restrict__ A, const float* __restrict__ X,                    \
        const float* __restrict__ X2,                                                         \
        float* __restrict__ Y0, float* __restrict__ Y1, float* __restrict__ Y2,               \
        const float* __restrict__ bias,                                                       \
        int M, int K, int N, int m1, int m2, int ro, int xstride, int ksplit) {               \
        dt_gemm_body<OS, UR, RX>(A, X, X2, Y0, Y1, Y2, bias, M, K, N, m1, m2, ro, xstride,    \
                                 ksplit);                                                     \
    }

DT_GEMM(1, 4, 0)  DT_GEMM(1, 4, 1)
DT_GEMM(1, 8, 0)  DT_GEMM(1, 8, 1)
DT_GEMM(1, 16, 0) DT_GEMM(1, 16, 1)
DT_GEMM(2, 4, 0)  DT_GEMM(2, 4, 1)
DT_GEMM(2, 8, 0)  DT_GEMM(2, 8, 1)
DT_GEMM(2, 16, 0) DT_GEMM(2, 16, 1)
DT_GEMM(4, 4, 0)  DT_GEMM(4, 4, 1)
DT_GEMM(4, 8, 0)  DT_GEMM(4, 8, 1)
DT_GEMM(4, 16, 0) DT_GEMM(4, 16, 1)
DT_GEMM(8, 4, 0)  DT_GEMM(8, 4, 1)
DT_GEMM(8, 8, 0)  DT_GEMM(8, 8, 1)

// Post-projection of one draft layer, one block per (head, row), 128 threads
// (HEAD_DIM). Heads 0..NQ are Q (normalized with qw, rotated in place), the next
// NKV are K (normalized with kw, rotated, written to kdst row b), the last NKV
// copy V to vdst. q/k/v enter BF16-valued. Per element this is, in order:
// rmsnorm_f32 (blockDim 128: per-thread v*v, LDS tree 64..1, rsqrtf(sum / 128 + eps),
// x * w * rms), BF16 RNE, rope_batched_f32 (NeoX half split, powf/cosf/sinf of
// the position; the rotation's two products contract as the chain kernel's do:
// q0 * cos - q1 * sin = fma(q0, cos, -(q1 * sin)), q0 * sin + q1 * cos =
// fma(q0, sin, q1 * cos)), BF16 RNE.
extern "C" __launch_bounds__(128) __global__ void dspark_qk_post(
    float* __restrict__ q,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    float* __restrict__ k_dst,
    float* __restrict__ v_dst,
    const float* __restrict__ qw,
    const float* __restrict__ kw,
    const int* __restrict__ positions,
    int nq, int nkv, float eps, float freq_base
) {
    __shared__ float sd[128];
    __shared__ float rv[128];
    const int t = threadIdx.x;
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const float* src;
    float* dst;
    const float* w;
    if (h < nq) {
        const size_t o = (size_t)b * nq * 128 + (size_t)h * 128;
        src = q + o; dst = q + o; w = qw;
    } else if (h < nq + nkv) {
        const size_t o = (size_t)b * nkv * 128 + (size_t)(h - nq) * 128;
        src = k_in + o; dst = k_dst + o; w = kw;
    } else {
        const size_t o = (size_t)b * nkv * 128 + (size_t)(h - nq - nkv) * 128;
        v_dst[o + t] = v_in[o + t];
        return;
    }
    const float xv = src[t];
    sd[t] = xv * xv;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (t < s) sd[t] += sd[t + s];
        __syncthreads();
    }
    const float rms = rsqrtf(sd[0] / 128.0f + eps);
    rv[t] = dt_rne(xv * w[t] * rms);
    __syncthreads();
    if (t < 64) {
        const int pos = positions[b];
        const float freq = 1.0f / powf(freq_base, (float)(2 * t) / (float)128);
        const float val = (float)pos * freq;
        const float cos_val = cosf(val);
        const float sin_val = sinf(val);
        const float q0 = rv[t];
        const float q1 = rv[t + 64];
        dst[t]      = dt_rne(fmaf(q0, cos_val, -__fmul_rn(q1, sin_val)));
        dst[t + 64] = dt_rne(fmaf(q0, sin_val, __fmul_rn(q1, cos_val)));
    }
}

// One block per row, blockDim = min(256, n), n <= 16 * blockDim.
//   s = res + o            (o null: s = res)          F32 add
//   res_out = bf16(s)      (null: not stored)
//   out = bf16(rmsnorm(s) * w)
// rmsnorm exactly rmsnorm_f32: per-thread strided v*v, LDS tree, rsqrtf(sum / n + eps),
// s * w * rms.
extern "C" __launch_bounds__(256) __global__ void dspark_add_norm(
    const float* __restrict__ res,
    const float* __restrict__ o,
    float* __restrict__ res_out,
    const float* __restrict__ w,
    float* __restrict__ out,
    int n, float eps
) {
    __shared__ float sd[256];
    const int t = threadIdx.x;
    const size_t row = (size_t)blockIdx.x * n;
    float sv[16];
    float sum_sq = 0.0f;
#pragma unroll
    for (int c = 0; c < 16; ++c) {
        const int i = t + c * (int)blockDim.x;
        if (i < n) {
            float s = res[row + i];
            if (o != nullptr) s = __fadd_rn(s, o[row + i]);
            sv[c] = s;
            sum_sq += s * s;
        }
    }
    sd[t] = sum_sq;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (t < s) sd[t] += sd[t + s];
        __syncthreads();
    }
    const float rms = rsqrtf(sd[0] / (float)n + eps);
#pragma unroll
    for (int c = 0; c < 16; ++c) {
        const int i = t + c * (int)blockDim.x;
        if (i < n) {
            if (res_out != nullptr) res_out[row + i] = dt_rne(sv[c]);
            out[row + i] = dt_rne(sv[c] * w[i] * rms);
        }
    }
}

// One block per row r, blockDim = min(256, n), n <= 16 * blockDim.
//   s_i = ((a0 * x0 + a1 * x1) + a2 * x2) + a3 * x3,  x_t = bf16(src[r * row_stride + t * tap_stride + i])
//   out[r, i] = bf16(rmsnorm(s) * w)
// each product and sum rounded to F32 on its own (the chain's scale_f32 / add_inplace_f32
// launches), the norm exactly rmsnorm_f32 as in dspark_add_norm.
extern "C" __launch_bounds__(256) __global__ void dspark_mix_norm(
    const float* __restrict__ src,
    const float* __restrict__ w,
    float* __restrict__ out,
    float a0, float a1, float a2, float a3,
    int row_stride, int tap_stride, int n, float eps
) {
    __shared__ float sd[256];
    const int t = threadIdx.x;
    const float* p = src + (size_t)blockIdx.x * row_stride;
    const size_t orow = (size_t)blockIdx.x * n;
    float sv[16];
    float sum_sq = 0.0f;
#pragma unroll
    for (int c = 0; c < 16; ++c) {
        const int i = t + c * (int)blockDim.x;
        if (i < n) {
            float s = __fmul_rn(dt_rne(p[i]), a0);
            s = __fadd_rn(s, __fmul_rn(dt_rne(p[tap_stride + i]), a1));
            s = __fadd_rn(s, __fmul_rn(dt_rne(p[2 * tap_stride + i]), a2));
            s = __fadd_rn(s, __fmul_rn(dt_rne(p[3 * tap_stride + i]), a3));
            sv[c] = s;
            sum_sq += s * s;
        }
    }
    sd[t] = sum_sq;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (t < s) sd[t] += sd[t + s];
        __syncthreads();
    }
    const float rms = rsqrtf(sd[0] / (float)n + eps);
#pragma unroll
    for (int c = 0; c < 16; ++c) {
        const int i = t + c * (int)blockDim.x;
        if (i < n) out[orow + i] = dt_rne(sv[c] * w[i] * rms);
    }
}

// ring[(slot0 + b) % slots, :] = bf16(src[b, :]) for block b < count, rows of `len` floats.
extern "C" __launch_bounds__(256) __global__ void dspark_tap_ring(
    const float* __restrict__ src,
    float* __restrict__ ring,
    int slot0, int slots, int len
) {
    const size_t s = (size_t)blockIdx.x * len;
    const size_t d = (size_t)((slot0 + blockIdx.x) % slots) * len;
    for (int i = threadIdx.x; i < len; i += blockDim.x) ring[d + i] = dt_rne(src[s + i]);
}

// One step of the Markov recurrence. CTA c owns state indices 8c..8c+8, wave g index
// i = 8c + g and its three rnn_proj outputs (gate i, candidate 256 + i, output 512 + i):
// each is the lane-strided exact dot (K = 512, x = [state | w1[prev]]) plus ctx_row
// (BF16 round), then in chain order: sigmoid / tanh, BF16 round, keep = bf16(gate * state),
// omg = bf16(1 + (-gate)), upd = bf16(omg * cand), state' = bf16(keep + upd),
// latent = output.
extern "C" __launch_bounds__(256) __global__ void dspark_markov_step(
    const unsigned short* __restrict__ w1,
    const int* __restrict__ prev,
    const float* __restrict__ state_in,
    float* __restrict__ state_out,
    const unsigned short* __restrict__ wrec,
    const float* __restrict__ ctx_row,
    float* __restrict__ latent
) {
    const int lane = threadIdx.x & 31;
    const int i = blockIdx.x * 8 + (threadIdx.x >> 5);
    const unsigned short* w1row = w1 + (size_t)prev[0] * 256;
    float x[16];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        x[j] = state_in[lane + 32 * j];
        x[8 + j] = dt_b2f(w1row[lane + 32 * j]);
    }
    const unsigned short* r0 = wrec + (size_t)i * 512;
    const unsigned short* r1 = wrec + (size_t)(256 + i) * 512;
    const unsigned short* r2 = wrec + (size_t)(512 + i) * 512;
    unsigned short a0[16], a1[16], a2[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        a0[j] = r0[lane + 32 * j];
        a1[j] = r1[lane + 32 * j];
        a2[j] = r2[lane + 32 * j];
    }
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        s0 += dt_b2f(a0[j]) * x[j];
        s1 += dt_b2f(a1[j]) * x[j];
        s2 += dt_b2f(a2[j]) * x[j];
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        s0 += __shfl_down(s0, offset, 32);
        s1 += __shfl_down(s1, offset, 32);
        s2 += __shfl_down(s2, offset, 32);
    }
    if (lane == 0) {
        const float rg = dt_rne(__fadd_rn(ctx_row[i], s0));
        const float rc = dt_rne(__fadd_rn(ctx_row[256 + i], s1));
        const float ro = dt_rne(__fadd_rn(ctx_row[512 + i], s2));
        const float gate = dt_rne(1.0f / (1.0f + expf(-rg)));
        const float inv_cap = 1.0f / 1.0f;
        const float cand = dt_rne(__fmul_rn(tanhf(__fmul_rn(rc, inv_cap)), 1.0f));
        const float outv = dt_rne(__fmul_rn(tanhf(__fmul_rn(ro, inv_cap)), 1.0f));
        const float keep = dt_rne(__fmul_rn(gate, state_in[i]));
        const float omg = dt_rne(__fadd_rn(1.0f, __fmul_rn(gate, -1.0f)));
        const float upd = dt_rne(__fmul_rn(omg, cand));
        state_out[i] = dt_rne(__fadd_rn(keep, upd));
        latent[i] = outv;
    }
}

// logits[m] for m < M: the folded hidden_out dot (K = 256, lane-strided exact order,
// x = latent) then, in chain order: bias = bf16(dot + fold_b[m]), z = bf16(base[m] + bias),
// logit = bf16(tanhf(z * (1 / cap)) * cap). Wave g of the CTA owns m0 + g + 8 * i, i < OS.
template <int OS>
__device__ __forceinline__ void dt_fold_body(
    const unsigned short* __restrict__ W,
    const float* __restrict__ latent,
    const float* __restrict__ fold_b,
    const float* __restrict__ base,
    float* __restrict__ logits,
    int M, float cap
) {
    const int lane = threadIdx.x & 31;
    const int grp = threadIdx.x >> 5;
    const int m0 = blockIdx.x * (8 * OS);
    float x[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) x[j] = latent[lane + 32 * j];
    unsigned short w[OS][8];
#pragma unroll
    for (int i = 0; i < OS; ++i) {
        int m = m0 + grp + 8 * i;
        m = m < M ? m : M - 1;
        const unsigned short* row = W + (size_t)m * 256;
#pragma unroll
        for (int j = 0; j < 8; ++j) w[i][j] = row[lane + 32 * j];
    }
    float sum[OS];
#pragma unroll
    for (int i = 0; i < OS; ++i) {
        sum[i] = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) sum[i] += dt_b2f(w[i][j]) * x[j];
    }
    const float inv_cap = 1.0f / cap;
#pragma unroll
    for (int i = 0; i < OS; ++i) {
        float v = sum[i];
        for (int offset = 16; offset > 0; offset >>= 1)
            v += __shfl_down(v, offset, 32);
        const int m = m0 + grp + 8 * i;
        if (lane == 0 && m < M) {
            const float b = dt_rne(__fadd_rn(v, fold_b[m]));
            const float z = dt_rne(__fadd_rn(base[m], b));
            logits[m] = dt_rne(__fmul_rn(tanhf(__fmul_rn(z, inv_cap)), cap));
        }
    }
}

#define DT_FOLD(OS)                                                                           \
    extern "C" __launch_bounds__(256) __global__ void dspark_fold_o##OS(                      \
        const unsigned short* __restrict__ W, const float* __restrict__ latent,               \
        const float* __restrict__ fold_b, const float* __restrict__ base,                     \
        float* __restrict__ logits, int M, float cap) {                                       \
        dt_fold_body<OS>(W, latent, fold_b, base, logits, M, cap);                            \
    }

DT_FOLD(1) DT_FOLD(2) DT_FOLD(4) DT_FOLD(8)

// ---- Exact pick from a 4-bit bound of the fold GEMV ----------------------------------------
// The draft only proposes the first maximum of logit[v] = g(z_v), z_v = bf16(base[v] +
// bf16(dot_v + fold_b[v])), g(z) = bf16(tanh(z / cap) * cap), dot_v = fold_w[v] . latent.
// A 4-bit copy of fold_w (per 32 k a scale s = max|w| / 7 and codes q in 1..15, w ~ (q - 8) s,
// 160 B per id: 8 x 16 B of codes, then 8 x F32 scales) gives an approximate dot `a_v` and the
// radius R_v = sum_g (s_g / 2) * sum_{k in g} |latent_k| (widened 0.2% + 1e-4 for the F32
// evaluation of both dots): |dot_v - a_v| <= R_v. z and g are monotone, so with
//   z_lo[v] / z_hi[v] = z at dot = a_v -+ R_v, each widened by 1e-3 (1 + |z|) against the last
//   ulps of tanhf, and M = max_v g(z_lo[v]),
// M bounds the true maximum from below and g(z_hi[v]) bounds each id from above: an id with
// g(z_hi[v]) < M is strictly below the maximum logit and can neither win nor tie it. The
// survivors (g(z_hi[v]) >= M, ties kept) get the exact BF16 dot and epilogue of dspark_fold, and
// the first maximum (lowest index on a tie) over them is the pick of the full path. Reading
// the 4-bit copy (32 MB) replaces reading the BF16 fold (102 MB).
// Workspace `ws` (zero at rest, 4-byte words): [0, 128) per-block lower bounds, [128, 256)
// per-block best logit, [256, 384) per-block best index, 384 candidate count, 385 blocks done,
// 386 candidate count of the last pick, [512, 512 + PICK_CAP) candidate list. More than
// PICK_CAP survivors are still exact: the evaluation kernel then scans every id itself.
#define PICK_G 128
#define PICK_CAP 65536

static __device__ __forceinline__ float dt_cap_g(float z, float inv_cap, float cap) {
    return dt_rne(__fmul_rn(tanhf(__fmul_rn(z, inv_cap)), cap));
}

static __device__ __forceinline__ float dt_z_of(float base, float fb, float dot) {
    // z at a given dot: the epilogue's two roundings, monotone in the dot.
    return dt_rne(__fadd_rn(base, dt_rne(__fadd_rn(fb, dot))));
}

// W [M, 256] BF16 -> P [M, 160] bytes. One wave per id: lane l holds k = 8l .. 8l + 7, the four
// lanes of a group of 32 share its scale.
extern "C" __launch_bounds__(256) __global__ void dspark_fold_pack(
    const unsigned short* __restrict__ W, unsigned char* __restrict__ P, int M
) {
    const int lane = threadIdx.x & 31;
    const int m = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (m >= M) return;
    const uint4 raw = *(const uint4*)(W + (size_t)m * 256 + 8 * lane);
    float v[8];
    const unsigned int words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[2 * i] = __uint_as_float(words[i] << 16);
        v[2 * i + 1] = __uint_as_float(words[i] & 0xffff0000u);
    }
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    const float s = amax / 7.0f;
    const float inv = s > 0.0f ? 1.0f / s : 0.0f;
    unsigned int packed = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int q = (int)rintf(v[i] * inv) + 8;
        q = q < 1 ? 1 : (q > 15 ? 15 : q);
        packed |= (unsigned int)q << (4 * i);
    }
    *(unsigned int*)(P + (size_t)m * 160 + 4 * lane) = packed;
    if ((lane & 3) == 0) *(float*)(P + (size_t)m * 160 + 128 + 4 * (lane >> 2)) = s;
}

// Per id: the 4-bit dot and radius, the upper bound g(z_hi) to hi[v], and per block the maximum
// of g(z_lo) to ws[blockIdx.x].
extern "C" __launch_bounds__(256) __global__ void dspark_pick_bound(
    const unsigned char* __restrict__ P, const float* __restrict__ base,
    const float* __restrict__ fold_b, const float* __restrict__ latent,
    float* __restrict__ hi, float* __restrict__ ws, int M, float cap
) {
    __shared__ float lat[256];
    __shared__ float l1[8];
    __shared__ float sd[256];
    const int t = threadIdx.x;
    lat[t] = latent[t];
    __syncthreads();
    if (t < 8) {
        float s = 0.0f;
        for (int i = 0; i < 32; ++i) s += fabsf(lat[t * 32 + i]);
        l1[t] = s;
    }
    __syncthreads();
    const float inv_cap = 1.0f / cap;
    float best = __int_as_float(0xff800000);
    for (int v = blockIdx.x * 256 + t; v < M; v += PICK_G * 256) {
        const unsigned char* row = P + (size_t)v * 160;
        const uint4* codes = (const uint4*)row;
        const float4 sc0 = *(const float4*)(row + 128);
        const float4 sc1 = *(const float4*)(row + 144);
        const float sc[8] = {sc0.x, sc0.y, sc0.z, sc0.w, sc1.x, sc1.y, sc1.z, sc1.w};
        float acc = 0.0f, rad = 0.0f;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const uint4 q = codes[g];
            const unsigned int words[4] = {q.x, q.y, q.z, q.w};
            float a = 0.0f;
#pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    a += ((float)((words[wi] >> (4 * j)) & 15u) - 8.0f) * lat[g * 32 + wi * 8 + j];
                }
            }
            acc += sc[g] * a;
            rad += sc[g] * 0.5f * l1[g];
        }
        const float B = rad * 1.002f + 1e-4f;
        float zl = dt_z_of(base[v], fold_b[v], acc - B);
        zl = __fsub_rn(zl, __fmul_rn(1e-3f, __fadd_rn(1.0f, fabsf(zl))));
        float zh = dt_z_of(base[v], fold_b[v], acc + B);
        zh = __fadd_rn(zh, __fmul_rn(1e-3f, __fadd_rn(1.0f, fabsf(zh))));
        best = fmaxf(best, dt_cap_g(zl, inv_cap, cap));
        hi[v] = dt_cap_g(zh, inv_cap, cap);
    }
    sd[t] = best;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (t < s) sd[t] = fmaxf(sd[t], sd[t + s]);
        __syncthreads();
    }
    if (t == 0) ws[blockIdx.x] = sd[0];
}

// Threshold M of the survivors: the maximum of the per-block lower bounds.
static __device__ __forceinline__ float dt_pick_threshold(const float* __restrict__ ws, float* sd) {
    float mx = __int_as_float(0xff800000);
    for (int i = threadIdx.x; i < PICK_G; i += 256) mx = fmaxf(mx, ws[i]);
    sd[threadIdx.x] = mx;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) sd[threadIdx.x] = fmaxf(sd[threadIdx.x], sd[threadIdx.x + s]);
        __syncthreads();
    }
    const float r = sd[0];
    __syncthreads();
    return r;
}

extern "C" __launch_bounds__(256) __global__ void dspark_pick_cand(
    const float* __restrict__ hi, float* __restrict__ ws, int M
) {
    __shared__ float sd[256];
    const float thr = dt_pick_threshold(ws, sd);
    unsigned int* wsu = (unsigned int*)ws;
    for (int v = blockIdx.x * 256 + threadIdx.x; v < M; v += PICK_G * 256) {
        if (hi[v] >= thr) {
            const unsigned int slot = atomicAdd(&wsu[384], 1u);
            if (slot < PICK_CAP) wsu[512 + slot] = (unsigned int)v;
        }
    }
}

// Exact evaluation of the survivors and the first-maximum reduction; the last block to finish
// writes the pick and returns the workspace counters to zero. 8 waves per block, PICK_G blocks.
extern "C" __launch_bounds__(256) __global__ void dspark_pick_eval(
    const unsigned short* __restrict__ W, const float* __restrict__ latent,
    const float* __restrict__ fold_b, const float* __restrict__ base,
    const float* __restrict__ hi, float* __restrict__ ws, int* __restrict__ pick_out,
    int M, float cap
) {
    __shared__ float sd[256];
    __shared__ float s_val[8];
    __shared__ int s_idx[8];
    __shared__ float rv[128];
    __shared__ int ri[128];
    __shared__ int s_last;
    unsigned int* wsu = (unsigned int*)ws;
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const unsigned int cnt = wsu[384];
    const bool overflow = cnt > PICK_CAP;
    const float inv_cap = 1.0f / cap;
    float thr = 0.0f;
    if (overflow) thr = dt_pick_threshold(ws, sd);
    float x[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) x[j] = latent[lane + 32 * j];
    float best = __int_as_float(0xff800000);
    int besti = 0x7fffffff;
    const unsigned int gw = blockIdx.x * 8 + wave;
    const unsigned int nw = gridDim.x * 8;
    for (unsigned int i = gw;; i += nw) {
        int v;
        if (!overflow) {
            if (i >= cnt) break;
            v = (int)wsu[512 + i];
        } else {
            if (i >= (unsigned int)M) break;
            v = (int)i;
            if (!(hi[v] >= thr)) continue;
        }
        const unsigned short* row = W + (size_t)v * 256;
        unsigned short w[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) w[j] = row[lane + 32 * j];
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) s += dt_b2f(w[j]) * x[j];
        for (int offset = 16; offset > 0; offset >>= 1) s += __shfl_down(s, offset, 32);
        if (lane == 0) {
            const float b = dt_rne(__fadd_rn(s, fold_b[v]));
            const float z = dt_rne(__fadd_rn(base[v], b));
            const float val = dt_cap_g(z, inv_cap, cap);
            if (val > best || (val == best && v < besti)) {
                best = val;
                besti = v;
            }
        }
    }
    if (lane == 0) {
        s_val[wave] = best;
        s_idx[wave] = besti;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = s_val[0];
        int bi = s_idx[0];
        for (int w = 1; w < 8; ++w) {
            if (s_val[w] > bv || (s_val[w] == bv && s_idx[w] < bi)) {
                bv = s_val[w];
                bi = s_idx[w];
            }
        }
        ws[128 + blockIdx.x] = bv;
        ((int*)ws)[256 + blockIdx.x] = bi;
        __threadfence();
        const unsigned int prev = atomicAdd(&wsu[385], 1u);
        s_last = (prev == gridDim.x - 1) ? 1 : 0;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    if (threadIdx.x < 128) {
        rv[threadIdx.x] = *(volatile const float*)&ws[128 + threadIdx.x];
        ri[threadIdx.x] = *(volatile const int*)&((int*)ws)[256 + threadIdx.x];
    }
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            const float ov = rv[threadIdx.x + s];
            const int oi = ri[threadIdx.x + s];
            if (ov > rv[threadIdx.x] || (ov == rv[threadIdx.x] && oi < ri[threadIdx.x])) {
                rv[threadIdx.x] = ov;
                ri[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        pick_out[0] = ri[0];
        wsu[386] = cnt;
        wsu[384] = 0u;
        wsu[385] = 0u;
    }
}
"#;

fn bad<T>(what: &str, msg: String) -> HipResult<T> {
    Err(HipError::new(0, &format!("{what}: {msg}")))
}

fn f32_view<'a>(t: &'a GpuTensor, words: usize, what: &str) -> HipResult<&'a GpuTensor> {
    if t.dtype != DType::F32 || t.buf.size() < words * 4 {
        return bad(
            what,
            format!(
                "{:?} of {} bytes, need {words} F32 words",
                t.dtype,
                t.buf.size()
            ),
        );
    }
    Ok(t)
}

fn bf16_view<'a>(t: &'a GpuTensor, words: usize, what: &str) -> HipResult<&'a GpuTensor> {
    if !matches!(t.dtype, DType::BF16 | DType::Raw) || t.buf.size() < words * 2 {
        return bad(
            what,
            format!(
                "{:?} of {} bytes, need {words} BF16 words",
                t.dtype,
                t.buf.size()
            ),
        );
    }
    Ok(t)
}

impl Gpu {
    /// [`Self::dspark_gemm_ex`] with dense activation rows and no bias.
    #[allow(clippy::too_many_arguments)]
    pub fn dspark_gemm(
        &mut self,
        cfg: DsparkGemmCfg,
        w: &GpuTensor,
        x: &GpuTensor,
        y: [&GpuTensor; 3],
        m: usize,
        k: usize,
        n: usize,
        m1: usize,
        m2: usize,
    ) -> HipResult<()> {
        self.dspark_gemm_ex(cfg, DsparkGemmIo::default(), w, x, y, m, k, n, m1, m2)
    }

    /// `y[n, m] = x'[n, k] · w[m, k]ᵀ (+ bias[m])` for `n <= 8` rows (module docs). `w` is
    /// a `[m, k]` BF16 weight, `x` an `[n, k]` F32 activation (rows `io.x_stride` apart).
    /// Output row `m` lands in `y[0]` (row stride `m1`) when `m < m1`, in `y[1]` (stride
    /// `m2 - m1`) when `m < m2`, else in `y[2]` (stride `m - m2`); a plain GEMM passes
    /// `m1 = m2 = m` and any `y[1]`, `y[2]`.
    #[allow(clippy::too_many_arguments)]
    pub fn dspark_gemm_ex(
        &mut self,
        cfg: DsparkGemmCfg,
        io: DsparkGemmIo<'_>,
        w: &GpuTensor,
        x: &GpuTensor,
        y: [&GpuTensor; 3],
        m: usize,
        k: usize,
        n: usize,
        m1: usize,
        m2: usize,
    ) -> HipResult<()> {
        const WHAT: &str = "dspark_gemm";
        if !DsparkGemmCfg::LAYOUTS.contains(&(cfg.os, cfg.ur)) {
            return bad(WHAT, format!("no kernel for {cfg:?}"));
        }
        if m == 0 || n == 0 {
            return Ok(());
        }
        if n > DSPARK_GEMM_ROWS || k == 0 || k % (32 * cfg.ur) != 0 || m1 > m2 || m2 > m {
            return bad(
                WHAT,
                format!("n {n}, k {k}, split ({m1}, {m2}) of {m} outside {cfg:?}"),
            );
        }
        bf16_view(w, m * k, WHAT)?;
        let x_stride = if io.x_stride == 0 { k } else { io.x_stride };
        let (x2, ksplit) = match io.x_shared {
            Some((t, split)) => {
                if split == 0 || split > k {
                    return bad(WHAT, format!("shared activation split {split} of k {k}"));
                }
                f32_view(t, k - split, WHAT)?;
                (t, split)
            }
            None => (x, k),
        };
        f32_view(x, (n - 1) * x_stride + ksplit, WHAT)?;
        if let Some(b) = io.bias {
            f32_view(b, m, WHAT)?;
        }
        if m1 > 0 {
            f32_view(y[0], n * m1, WHAT)?;
        }
        if m2 > m1 {
            f32_view(y[1], n * (m2 - m1), WHAT)?;
        }
        if m > m2 {
            f32_view(y[2], n * (m - m2), WHAT)?;
        }
        self.bind_thread()?;
        let sym = cfg.symbol();
        self.ensure_kernel(DSPARK_TOWER_MODULE, DSPARK_TOWER_HIP_SRC, &sym)?;
        let mut wp = w.buf.as_ptr();
        let mut xp = x.buf.as_ptr();
        let mut x2p = x2.buf.as_ptr();
        let mut y0 = y[0].buf.as_ptr();
        let mut y1 = y[1].buf.as_ptr();
        let mut y2 = y[2].buf.as_ptr();
        let mut bp = io
            .bias
            .map_or(std::ptr::null_mut::<c_void>(), |b| b.buf.as_ptr());
        let (mut mi, mut ki, mut ni) = (m as i32, k as i32, n as i32);
        let (mut m1i, mut m2i, mut ro) = (m1 as i32, m2 as i32, cfg.round_out as i32);
        let (mut xs, mut ks) = (x_stride as i32, ksplit as i32);
        let mut params = [
            &mut wp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut x2p as *mut _ as *mut c_void,
            &mut y0 as *mut _ as *mut c_void,
            &mut y1 as *mut _ as *mut c_void,
            &mut y2 as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut m1i as *mut _ as *mut c_void,
            &mut m2i as *mut _ as *mut c_void,
            &mut ro as *mut _ as *mut c_void,
            &mut xs as *mut _ as *mut c_void,
            &mut ks as *mut _ as *mut c_void,
        ];
        launch_params_blob!(
            self,
            &sym,
            [m.div_ceil(8 * cfg.os) as u32, 1, 1],
            [256, 1, 1],
            0,
            params; wp, xp, x2p, y0, y1, y2, bp, mi, ki, ni, m1i, m2i, ro, xs, ks
        )
    }

    /// Post-projection of a draft layer over `rows` block rows (module docs):
    /// `q` `[rows, nq * 128]` (in place), `k_in` `[rows, nkv * 128]`, `v_in` likewise,
    /// results `k_dst` / `v_dst` `[rows, nkv * 128]`; `positions` is `[rows]` i32. With
    /// `nq == 0` it is the K/V post-projection of committed rows.
    #[allow(clippy::too_many_arguments)]
    pub fn dspark_qk_post(
        &mut self,
        q: &GpuTensor,
        k_in: &GpuTensor,
        v_in: &GpuTensor,
        k_dst: &GpuTensor,
        v_dst: &GpuTensor,
        qw: &GpuTensor,
        kw: &GpuTensor,
        positions: &GpuTensor,
        nq: usize,
        nkv: usize,
        rows: usize,
        eps: f32,
        freq_base: f32,
    ) -> HipResult<()> {
        const WHAT: &str = "dspark_qk_post";
        if rows == 0 {
            return Ok(());
        }
        f32_view(q, rows * nq * 128, WHAT)?;
        for t in [k_in, v_in, k_dst, v_dst] {
            f32_view(t, rows * nkv * 128, WHAT)?;
        }
        f32_view(qw, 128, WHAT)?;
        f32_view(kw, 128, WHAT)?;
        if positions.buf.size() < rows * 4 {
            return bad(WHAT, "positions shorter than the rows".into());
        }
        self.bind_thread()?;
        self.ensure_kernel(DSPARK_TOWER_MODULE, DSPARK_TOWER_HIP_SRC, "dspark_qk_post")?;
        let (mut qp, mut kp, mut vp, mut kd, mut vd) = (
            q.buf.as_ptr(),
            k_in.buf.as_ptr(),
            v_in.buf.as_ptr(),
            k_dst.buf.as_ptr(),
            v_dst.buf.as_ptr(),
        );
        let (mut qwp, mut kwp, mut pp) = (qw.buf.as_ptr(), kw.buf.as_ptr(), positions.buf.as_ptr());
        let (mut nqi, mut nkvi, mut e, mut fb) = (nq as i32, nkv as i32, eps, freq_base);
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut kd as *mut _ as *mut c_void,
            &mut vd as *mut _ as *mut c_void,
            &mut qwp as *mut _ as *mut c_void,
            &mut kwp as *mut _ as *mut c_void,
            &mut pp as *mut _ as *mut c_void,
            &mut nqi as *mut _ as *mut c_void,
            &mut nkvi as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
            &mut fb as *mut _ as *mut c_void,
        ];
        launch_params_blob!(
            self,
            "dspark_qk_post",
            [(nq + 2 * nkv) as u32, rows as u32, 1],
            [128, 1, 1],
            0,
            params; qp, kp, vp, kd, vd, qwp, kwp, pp, nqi, nkvi, e, fb
        )
    }

    /// `s = res + o` (`o` `None`: `s = res`), `res_out = bf16(s)` (`None`: not
    /// stored), `out = bf16(rmsnorm(s, w))`, over `rows` rows of `n <= 4096`
    /// (module docs). Each thread reads all its elements before it writes any, and
    /// owns the same elements of every operand, so `out` and `res_out` may alias
    /// `res`; they must not alias `o` or `w`.
    #[allow(clippy::too_many_arguments)]
    pub fn dspark_add_norm(
        &mut self,
        res: &GpuTensor,
        o: Option<&GpuTensor>,
        res_out: Option<&GpuTensor>,
        w: &GpuTensor,
        out: &GpuTensor,
        rows: usize,
        n: usize,
        eps: f32,
    ) -> HipResult<()> {
        const WHAT: &str = "dspark_add_norm";
        if rows == 0 {
            return Ok(());
        }
        if n == 0 || n > 4096 {
            return bad(WHAT, format!("n {n} outside 1..=4096"));
        }
        f32_view(res, rows * n, WHAT)?;
        f32_view(w, n, WHAT)?;
        f32_view(out, rows * n, WHAT)?;
        if let Some(t) = o {
            f32_view(t, rows * n, WHAT)?;
        }
        if let Some(t) = res_out {
            f32_view(t, rows * n, WHAT)?;
        }
        self.bind_thread()?;
        self.ensure_kernel(DSPARK_TOWER_MODULE, DSPARK_TOWER_HIP_SRC, "dspark_add_norm")?;
        let null = std::ptr::null_mut::<c_void>();
        let (mut rp, mut op, mut rop, mut wp, mut outp) = (
            res.buf.as_ptr(),
            o.map_or(null, |t| t.buf.as_ptr()),
            res_out.map_or(null, |t| t.buf.as_ptr()),
            w.buf.as_ptr(),
            out.buf.as_ptr(),
        );
        let (mut ni, mut e) = (n as i32, eps);
        let mut params = [
            &mut rp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut rop as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut outp as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
        ];
        let block = n.min(256) as u32;
        launch_params_blob!(
            self,
            "dspark_add_norm",
            [rows as u32, 1, 1],
            [block, 1, 1],
            0,
            params; rp, op, rop, wp, outp, ni, e
        )
    }

    /// The tap mix and its norm over `rows` rows of `n <= 4096` (module docs): row `r`
    /// reads tap `t` at `src[r * row_stride + t * tap_stride ..][..n]` (F32, rounded to
    /// BF16 on load) and mixes them with `alpha`; `out` is `[rows, n]`.
    #[allow(clippy::too_many_arguments)]
    pub fn dspark_mix_norm(
        &mut self,
        src: &GpuTensor,
        alpha: [f32; 4],
        row_stride: usize,
        tap_stride: usize,
        w: &GpuTensor,
        out: &GpuTensor,
        rows: usize,
        n: usize,
        eps: f32,
    ) -> HipResult<()> {
        const WHAT: &str = "dspark_mix_norm";
        if rows == 0 {
            return Ok(());
        }
        if n == 0 || n > 4096 {
            return bad(WHAT, format!("n {n} outside 1..=4096"));
        }
        f32_view(src, (rows - 1) * row_stride + 3 * tap_stride + n, WHAT)?;
        f32_view(w, n, WHAT)?;
        f32_view(out, rows * n, WHAT)?;
        self.bind_thread()?;
        self.ensure_kernel(DSPARK_TOWER_MODULE, DSPARK_TOWER_HIP_SRC, "dspark_mix_norm")?;
        let (mut sp, mut wp, mut op) = (src.buf.as_ptr(), w.buf.as_ptr(), out.buf.as_ptr());
        let (mut a0, mut a1, mut a2, mut a3) = (alpha[0], alpha[1], alpha[2], alpha[3]);
        let (mut rs, mut ts, mut ni, mut e) = (row_stride as i32, tap_stride as i32, n as i32, eps);
        let mut params = [
            &mut sp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut rs as *mut _ as *mut c_void,
            &mut ts as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
        ];
        let block = n.min(256) as u32;
        launch_params_blob!(
            self,
            "dspark_mix_norm",
            [rows as u32, 1, 1],
            [block, 1, 1],
            0,
            params; sp, wp, op, a0, a1, a2, a3, rs, ts, ni, e
        )
    }

    /// `ring[(slot0 + b) % slots] = bf16(src row b)` for `b < count`, rows of `len` F32.
    pub fn dspark_tap_ring(
        &mut self,
        src: &GpuTensor,
        ring: &GpuTensor,
        slot0: usize,
        slots: usize,
        count: usize,
        len: usize,
    ) -> HipResult<()> {
        const WHAT: &str = "dspark_tap_ring";
        if count == 0 {
            return Ok(());
        }
        f32_view(src, count * len, WHAT)?;
        f32_view(ring, slots * len, WHAT)?;
        if slot0 >= slots {
            return bad(WHAT, format!("slot {slot0} of {slots}"));
        }
        self.bind_thread()?;
        self.ensure_kernel(DSPARK_TOWER_MODULE, DSPARK_TOWER_HIP_SRC, "dspark_tap_ring")?;
        let (mut sp, mut rp) = (src.buf.as_ptr(), ring.buf.as_ptr());
        let (mut s0, mut sl, mut ln) = (slot0 as i32, slots as i32, len as i32);
        let mut params = [
            &mut sp as *mut _ as *mut c_void,
            &mut rp as *mut _ as *mut c_void,
            &mut s0 as *mut _ as *mut c_void,
            &mut sl as *mut _ as *mut c_void,
            &mut ln as *mut _ as *mut c_void,
        ];
        launch_params_blob!(
            self,
            "dspark_tap_ring",
            [count as u32, 1, 1],
            [256, 1, 1],
            0,
            params; sp, rp, s0, sl, ln
        )
    }

    /// One Markov step (module docs): `w1` `[vocab, 256]` BF16 (`markov_w1`), `prev` one
    /// i32 id, `state_in` / `state_out` `[256]` F32 (distinct), `wrec` `[768, 512]` BF16
    /// (the recurrent columns of `rnn_proj`), `ctx_row` `[768]` F32 (the per-row term with
    /// the bias), `latent` `[256]` F32 out.
    #[allow(clippy::too_many_arguments)]
    pub fn dspark_markov_step(
        &mut self,
        w1: &GpuTensor,
        prev: &GpuTensor,
        state_in: &GpuTensor,
        state_out: &GpuTensor,
        wrec: &GpuTensor,
        ctx_row: &GpuTensor,
        latent: &GpuTensor,
    ) -> HipResult<()> {
        const WHAT: &str = "dspark_markov_step";
        bf16_view(w1, 256, WHAT)?;
        bf16_view(wrec, 768 * 512, WHAT)?;
        for t in [state_in, state_out, latent] {
            f32_view(t, 256, WHAT)?;
        }
        f32_view(ctx_row, 768, WHAT)?;
        if prev.buf.size() < 4 {
            return bad(WHAT, "prev shorter than one id".into());
        }
        if state_in.buf.as_ptr() == state_out.buf.as_ptr() {
            return bad(WHAT, "state_in and state_out must differ".into());
        }
        self.bind_thread()?;
        self.ensure_kernel(
            DSPARK_TOWER_MODULE,
            DSPARK_TOWER_HIP_SRC,
            "dspark_markov_step",
        )?;
        let (mut w1p, mut pp, mut sip, mut sop, mut wrp, mut cp, mut lp) = (
            w1.buf.as_ptr(),
            prev.buf.as_ptr(),
            state_in.buf.as_ptr(),
            state_out.buf.as_ptr(),
            wrec.buf.as_ptr(),
            ctx_row.buf.as_ptr(),
            latent.buf.as_ptr(),
        );
        let mut params = [
            &mut w1p as *mut _ as *mut c_void,
            &mut pp as *mut _ as *mut c_void,
            &mut sip as *mut _ as *mut c_void,
            &mut sop as *mut _ as *mut c_void,
            &mut wrp as *mut _ as *mut c_void,
            &mut cp as *mut _ as *mut c_void,
            &mut lp as *mut _ as *mut c_void,
        ];
        launch_params_blob!(
            self,
            "dspark_markov_step",
            [32, 1, 1],
            [256, 1, 1],
            0,
            params; w1p, pp, sip, sop, wrp, cp, lp
        )
    }

    /// The folded `hidden_out` GEMV with the logit epilogue (module docs): `w` `[m, 256]`
    /// BF16, `latent` `[256]`, `fold_b` `[m]`, `base` `[m]` (BF16-valued), `logits` `[m]`
    /// out. `os` outputs per wave (1, 2, 4 or 8).
    #[allow(clippy::too_many_arguments)]
    pub fn dspark_fold(
        &mut self,
        os: usize,
        w: &GpuTensor,
        latent: &GpuTensor,
        fold_b: &GpuTensor,
        base: &GpuTensor,
        logits: &GpuTensor,
        m: usize,
        cap: f32,
    ) -> HipResult<()> {
        const WHAT: &str = "dspark_fold";
        if m == 0 {
            return Ok(());
        }
        if !matches!(os, 1 | 2 | 4 | 8) {
            return bad(WHAT, format!("os {os}"));
        }
        bf16_view(w, m * 256, WHAT)?;
        f32_view(latent, 256, WHAT)?;
        f32_view(fold_b, m, WHAT)?;
        f32_view(base, m, WHAT)?;
        f32_view(logits, m, WHAT)?;
        self.bind_thread()?;
        let sym = format!("dspark_fold_o{os}");
        self.ensure_kernel(DSPARK_TOWER_MODULE, DSPARK_TOWER_HIP_SRC, &sym)?;
        let (mut wp, mut lp, mut fp, mut bp, mut op) = (
            w.buf.as_ptr(),
            latent.buf.as_ptr(),
            fold_b.buf.as_ptr(),
            base.buf.as_ptr(),
            logits.buf.as_ptr(),
        );
        let (mut mi, mut c) = (m as i32, cap);
        let mut params = [
            &mut wp as *mut _ as *mut c_void,
            &mut lp as *mut _ as *mut c_void,
            &mut fp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
        ];
        launch_params_blob!(
            self,
            &sym,
            [m.div_ceil(8 * os) as u32, 1, 1],
            [256, 1, 1],
            0,
            params; wp, lp, fp, bp, op, mi, c
        )
    }

    /// Bytes per id of the 4-bit fold copy ([`Self::dspark_fold_pack`]).
    pub const DSPARK_FOLD_PACK_ROW_BYTES: usize = 160;

    /// Pack the `[m, 256]` BF16 fold weight into its 4-bit bound copy (`packed` Raw,
    /// `m * 160` bytes; module docs, "Exact pick").
    pub fn dspark_fold_pack(
        &mut self,
        w: &GpuTensor,
        packed: &GpuTensor,
        m: usize,
    ) -> HipResult<()> {
        const WHAT: &str = "dspark_fold_pack";
        if m == 0 {
            return Ok(());
        }
        bf16_view(w, m * 256, WHAT)?;
        if packed.buf.size() < m * Self::DSPARK_FOLD_PACK_ROW_BYTES {
            return bad(WHAT, "packed buffer shorter than m * 160 bytes".into());
        }
        if (w.buf.as_ptr() as usize) % 16 != 0 {
            return bad(WHAT, "weight not 16-byte aligned".into());
        }
        self.bind_thread()?;
        self.ensure_kernel(
            DSPARK_TOWER_MODULE,
            DSPARK_TOWER_HIP_SRC,
            "dspark_fold_pack",
        )?;
        let (mut wp, mut pp, mut mi) = (w.buf.as_ptr(), packed.buf.as_ptr(), m as i32);
        let mut params = [
            &mut wp as *mut _ as *mut c_void,
            &mut pp as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
        ];
        launch_params_blob!(
            self,
            "dspark_fold_pack",
            [m.div_ceil(8) as u32, 1, 1],
            [256, 1, 1],
            0,
            params; wp, pp, mi
        )
    }

    /// Words of the pruned pick's workspace ([`Self::dspark_pick_fold`]).
    pub const DSPARK_PICK_WS_WORDS: usize = 512 + 65536;

    /// The first maximum of the fold's logits without the full fold GEMV (module docs, "Exact
    /// pick"): `w` `[m, 256]` BF16, `packed` its 4-bit copy ([`Self::dspark_fold_pack`]),
    /// `latent` `[256]`, `fold_b` / `base` `[m]` (BF16-valued F32), `hi` an `[m]` F32 scratch,
    /// `ws` a Raw workspace of [`Self::DSPARK_PICK_WS_WORDS`] words, zero at rest (the kernels
    /// leave it zero), `pick_out` one i32. The pick equals the first maximum of `dspark_fold`'s
    /// `logits`.
    #[allow(clippy::too_many_arguments)]
    pub fn dspark_pick_fold(
        &mut self,
        w: &GpuTensor,
        packed: &GpuTensor,
        latent: &GpuTensor,
        fold_b: &GpuTensor,
        base: &GpuTensor,
        hi: &GpuTensor,
        ws: &GpuTensor,
        pick_out: &GpuTensor,
        m: usize,
        cap: f32,
    ) -> HipResult<()> {
        const WHAT: &str = "dspark_pick_fold";
        if m == 0 {
            return bad(WHAT, "no outputs".into());
        }
        bf16_view(w, m * 256, WHAT)?;
        for t in [fold_b, base, hi] {
            f32_view(t, m, WHAT)?;
        }
        f32_view(latent, 256, WHAT)?;
        if packed.buf.size() < m * Self::DSPARK_FOLD_PACK_ROW_BYTES {
            return bad(WHAT, "packed fold shorter than m * 160 bytes".into());
        }
        if ws.buf.size() < Self::DSPARK_PICK_WS_WORDS * 4 || pick_out.buf.size() < 4 {
            return bad(WHAT, "workspace or pick buffer too small".into());
        }
        self.bind_thread()?;
        for sym in ["dspark_pick_bound", "dspark_pick_cand", "dspark_pick_eval"] {
            self.ensure_kernel(DSPARK_TOWER_MODULE, DSPARK_TOWER_HIP_SRC, sym)?;
        }
        let (mut wp, mut pkp, mut lp, mut fp, mut bp, mut hp, mut wsp, mut pp) = (
            w.buf.as_ptr(),
            packed.buf.as_ptr(),
            latent.buf.as_ptr(),
            fold_b.buf.as_ptr(),
            base.buf.as_ptr(),
            hi.buf.as_ptr(),
            ws.buf.as_ptr(),
            pick_out.buf.as_ptr(),
        );
        let (mut mi, mut c) = (m as i32, cap);
        let mut bound = [
            &mut pkp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut fp as *mut _ as *mut c_void,
            &mut lp as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut wsp as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
        ];
        launch_params_blob!(
            self,
            "dspark_pick_bound",
            [128, 1, 1],
            [256, 1, 1],
            0,
            bound; pkp, bp, fp, lp, hp, wsp, mi, c
        )?;
        let mut cand = [
            &mut hp as *mut _ as *mut c_void,
            &mut wsp as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
        ];
        launch_params_blob!(
            self,
            "dspark_pick_cand",
            [128, 1, 1],
            [256, 1, 1],
            0,
            cand; hp, wsp, mi
        )?;
        let mut eval = [
            &mut wp as *mut _ as *mut c_void,
            &mut lp as *mut _ as *mut c_void,
            &mut fp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut wsp as *mut _ as *mut c_void,
            &mut pp as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
        ];
        launch_params_blob!(
            self,
            "dspark_pick_eval",
            [128, 1, 1],
            [256, 1, 1],
            0,
            eval; wp, lp, fp, bp, hp, wsp, pp, mi, c
        )
    }
}
