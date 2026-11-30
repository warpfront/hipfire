// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Inkling-2 blocked prefill: the dense AWQ+FWHT256 producers emitting the A8
//! activation sidecar (gfx1201).
//!
//! The blocked prefill's dense projections (Q, K, V, Rel, gate, O) run the A8
//! MQ4v2 GEMM (`gemm_mq4g256v2_residual_mmq_i8_full_*`), whose activation is a
//! `[K/128, rows]` array of 136-byte `block_i8_128` records. The producers of
//! [`crate::inkling2_fuse`] / [`crate::inkling2_fuse_post`] write the F32
//! FWHT rows, and the batched GEMM entry then zero-fills `y` and re-reads those
//! rows to quantize them (`quantize_int8_mmq_ds128`). The kernels here are
//! twins of the two producers that quantize the rotated values while they are
//! still in registers, bitwise the producer + standalone quantizer:
//!
//! * [`INKLING2_FZ_MIX_NORM_ROT_Q8`]: [`INKLING2_FZ_MIX_NORM_ROT`](crate::inkling2_fuse::INKLING2_FZ_MIX_NORM_ROT)
//!   with each rot target's `x_rot [rows, n]` replaced by its sidecar
//!   (operands are the same [`Inkling2FzMixNormRot`]; the second tensor of each
//!   `rots` pair is the sidecar, [`fz_q8_bytes`]`(rows, n)` bytes). The body is
//!   the F32 kernel's text up to the rotation stage, so the mix, norms and
//!   `raw` / `out` rows are unchanged.
//! * [`INKLING2_FZ_GATE_ROT_Q8`]: [`Gpu::inkling2_fz_gate_rot`](crate::inkling2_fuse_post)
//!   into the sidecar of the `wo` GEMM.
//!
//! The decode kernels keep their own symbols, source and kernarg ABI; nothing
//! here changes them (this module compiles separately).
//!
//! The matching consumer is [`Gpu::gemm_mq4g256v2_mmq_set_prequant_i8`], the
//! A8 GEMM with the `set` epilogue: its accumulators start at +0 and fold by
//! `fma`, so they are never -0 and `set` stores exactly what `+0 (memset) + acc`
//! (the `add` epilogue behind `gemm_mq4g256v2_batched_lmhead`) stores.
//! [`Gpu::inkling2_dense_a8_prequant_active`] is the admission of that route:
//! exactly the conditions under which the batched entry would run the A8 arm.

use std::ffi::c_void;

use crate::dispatch::{Gpu, GpuTensor, ReplayLaunchBindings};
use crate::inkling2_fuse::{
    Inkling2FzMixNormRot, FZ_ELEMS, FZ_QROWS, FZ_ROTS, FZ_STATES, FZ_TARGETS, FZ_THREADS,
};
use crate::inkling2_mix_pm::{MixPmRoute, Mode};
use hip_bridge::{HipError, HipResult, KernargBlob};

/// Module of the sidecar-emitting producers.
pub const INKLING2_FUSE_Q8_MODULE: &str = "inkling2_fuse_q8";

/// Mix + norms + AWQ/FWHT producers quantizing into A8 sidecars
/// ([`Gpu::inkling2_fz_mix_norm_rot_q8`]).
pub const INKLING2_FZ_MIX_NORM_ROT_Q8: &str = "inkling2_fz_mix_norm_rot_q8_f32";

/// Output-gate sigmoid·mul + AWQ/FWHT producer quantizing into the A8 sidecar
/// ([`Gpu::inkling2_fz_gate_rot_q8`]).
pub const INKLING2_FZ_GATE_ROT_Q8: &str = "inkling2_fz_gate_rot_q8_f32";

/// Bytes of one `block_i8_128` record (`d`, `s`, 128 `i8`).
pub const FZ_Q8_RECORD_BYTES: usize = 136;

/// Bytes of the A8 sidecar of `rows` rows of width `k`: `[k / 128, rows]` records.
pub const fn fz_q8_bytes(rows: usize, k: usize) -> usize {
    k / 128 * rows * FZ_Q8_RECORD_BYTES
}

/// Source of [`INKLING2_FUSE_Q8_MODULE`]: the F32-rot kernel's text with the
/// rotation stage quantizing (`fz_awq_fwht_q8`), and the gate producer twin.
pub const INKLING2_FUSE_Q8_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>

#define FZ_T 256
#define FZ_J 9
#define FZ_S 6
#define FZ_Q 4
#define FZ_NT 3
#define FZ_NR 5

struct FzStates { const float* p[FZ_S]; };
// block_i8_128 record (`block_i8_128_quant.hip` contract): d, s = sum(q), q[128].
struct block_i8_128 {
    float d;
    int s;
    signed char qs[128];
};
// 8-byte fields only, so the host blob's natural alignment is the C layout.
// Same layout (and size) as the F32-rot kernel's FzTarget: `q8[r]` replaces `rot[r]`.
struct FzTarget {
    const float* gamma;   // null: gamma-less norm
    float* out;           // normed row (nullable)
    long long out_ld;
    float eps; int pad;
    long long n_rot;
    const float* awq[FZ_NR];
    block_i8_128* q8[FZ_NR]; // [n/128, rows] records each
};
struct FzQRow {
    float* raw;           // mix output row (nullable)
    long long raw_ld;
    long long n_t;
    FzTarget t[FZ_NT];
};
struct FzQRows { FzQRow q[FZ_Q]; };

// `fz_awq_fwht` (inkling2_fuse.rs) with the final values quantized into the A8
// sidecar instead of stored: the lane's 8 results stay in registers. Lanes 0-15
// of the wave form 128-block 2*group, lanes 16-31 block 2*group + 1, record
// (2*group + half) * rows + row of the `[K/128, rows]` sidecar, byte-identical
// to `quantize_int8_mmq_ds128` over the F32 rows (d, s, qs in nibble-pair order:
// dword 2j = {q0,q2,q4,q6}, dword 2j+1 = {q1,q3,q5,q7}). amax (max) and s (integer
// sum) are order-free; d = RN(amax/127), q = clamp(rintf(RN(x/d)), +-127).
__device__ __forceinline__ void fz_awq_fwht_q8(
    const float (&x)[8], const float* __restrict__ awq_scale, block_i8_128* __restrict__ y,
    const float* __restrict__ signs1, const float* __restrict__ signs2,
    int group, int tid, int row, int rows)
{
    const int d0 = tid * 8;
    const int base = group * 256 + d0;
    float v0 = (x[0] / awq_scale[base    ]) * signs1[d0    ];
    float v1 = (x[1] / awq_scale[base + 1]) * signs1[d0 + 1];
    float v2 = (x[2] / awq_scale[base + 2]) * signs1[d0 + 2];
    float v3 = (x[3] / awq_scale[base + 3]) * signs1[d0 + 3];
    float v4 = (x[4] / awq_scale[base + 4]) * signs1[d0 + 4];
    float v5 = (x[5] / awq_scale[base + 5]) * signs1[d0 + 5];
    float v6 = (x[6] / awq_scale[base + 6]) * signs1[d0 + 6];
    float v7 = (x[7] / awq_scale[base + 7]) * signs1[d0 + 7];
    float t;
    t = v0; v0 = v0 + v1; v1 = t - v1;
    t = v2; v2 = v2 + v3; v3 = t - v3;
    t = v4; v4 = v4 + v5; v5 = t - v5;
    t = v6; v6 = v6 + v7; v7 = t - v7;
    t = v0; v0 = v0 + v2; v2 = t - v2;
    t = v1; v1 = v1 + v3; v3 = t - v3;
    t = v4; v4 = v4 + v6; v6 = t - v6;
    t = v5; v5 = v5 + v7; v7 = t - v7;
    t = v0; v0 = v0 + v4; v4 = t - v4;
    t = v1; v1 = v1 + v5; v5 = t - v5;
    t = v2; v2 = v2 + v6; v6 = t - v6;
    t = v3; v3 = v3 + v7; v7 = t - v7;
    #define HBFLY(v, pat, str) do { \
        float _p = __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (pat))); \
        if (tid & (str)) { (v) = _p - (v); } else { (v) = (v) + _p; } \
    } while(0)
    #define HBFLY8(pat, str) \
        HBFLY(v0,pat,str); HBFLY(v1,pat,str); HBFLY(v2,pat,str); HBFLY(v3,pat,str); \
        HBFLY(v4,pat,str); HBFLY(v5,pat,str); HBFLY(v6,pat,str); HBFLY(v7,pat,str)
    HBFLY8(0x041F, 1);
    HBFLY8(0x081F, 2);
    HBFLY8(0x101F, 4);
    HBFLY8(0x201F, 8);
    HBFLY8(0x401F, 16);
    #undef HBFLY8
    #undef HBFLY
    const float s = 0.0625f;
    v0 = v0 * s * signs2[d0    ];
    v1 = v1 * s * signs2[d0 + 1];
    v2 = v2 * s * signs2[d0 + 2];
    v3 = v3 * s * signs2[d0 + 3];
    v4 = v4 * s * signs2[d0 + 4];
    v5 = v5 * s * signs2[d0 + 5];
    v6 = v6 * s * signs2[d0 + 6];
    v7 = v7 * s * signs2[d0 + 7];
    const float r[8] = {v0, v1, v2, v3, v4, v5, v6, v7};
    float amax = fmaxf(fmaxf(fmaxf(fabsf(r[0]), fabsf(r[1])), fmaxf(fabsf(r[2]), fabsf(r[3]))),
                       fmaxf(fmaxf(fabsf(r[4]), fabsf(r[5])), fmaxf(fabsf(r[6]), fabsf(r[7]))));
    amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    const bool zero = amax == 0.0f;
    const float d = zero ? 0.0f : __fdiv_rn(amax, 127.0f);
    int q[8];
    int sq = 0;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float qf = zero ? 0.0f : fminf(fmaxf(rintf(__fdiv_rn(r[e], d)), -127.0f), 127.0f);
        q[e] = (int)qf;
        sq += q[e];
    }
    sq += __shfl_xor(sq, 8, 32);
    sq += __shfl_xor(sq, 4, 32);
    sq += __shfl_xor(sq, 2, 32);
    sq += __shfl_xor(sq, 1, 32);
    const unsigned lo = ((unsigned)q[0] & 255u) | (((unsigned)q[2] & 255u) << 8)
                      | (((unsigned)q[4] & 255u) << 16) | ((unsigned)q[6] << 24);
    const unsigned hi = ((unsigned)q[1] & 255u) | (((unsigned)q[3] & 255u) << 8)
                      | (((unsigned)q[5] & 255u) << 16) | ((unsigned)q[7] << 24);
    block_i8_128* out = y + (long long)(2 * group + (tid >> 4)) * rows + row;
    const int j = tid & 15;
    reinterpret_cast<uint2*>(out->qs)[j] = make_uint2(lo, hi);
    if (j == 0) {
        *reinterpret_cast<uint2*>(out) = make_uint2(__float_as_uint(d), (unsigned)sq);
    }
}

// `fz_awq_fwht_q8` of group `group` of the row `src` (LDS), row `row` of `rows`.
__device__ __forceinline__ void fz_rot_group_q8(
    const float* src, const float* __restrict__ awq_scale, block_i8_128* __restrict__ y,
    const float* __restrict__ signs1, const float* __restrict__ signs2,
    int group, int tid, int row, int rows)
{
    const int base = group * 256 + tid * 8;
    float x[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) x[k] = src[base + k];
    fz_awq_fwht_q8(x, awq_scale, y, signs1, signs2, group, tid, row, rows);
}


// Block (row b, query row q), 256 threads; thread t owns elements
// i = t + 256 j (the lane stride of every replaced reduction).
// n_states > 0: y = mix(st.p[0..n_states) row b, query row q), the singleton
//   `inkling2_rmsnorm_nogamma_f32` + `inkling2_mix_query_row_f32` arithmetic
//   (blockDim 256); n_states == 0: y = row b of st.p[q].
// Then: raw y (optional) and, for each target, the RMSNorm of y
// (gamma: (y * gamma) * rsqrtf(ss / n + eps); gamma-less: y * (1 / sqrtf(ss / n + eps)),
// ss the 256-lane tree of y*y) written to `out` and/or rotated per AWQ scale.
extern "C" __global__ __launch_bounds__(FZ_T)
void inkling2_fz_mix_norm_rot_q8_f32(
    FzStates st, int n_states,
    const float* __restrict__ query,
    FzQRows qs,
    const float* __restrict__ signs1,
    const float* __restrict__ signs2,
    int rows, int n, float inv_sqrt_n, float mix_eps)
{
    const int b = (int)blockIdx.x;
    const int q = (int)blockIdx.y;
    const int t = (int)threadIdx.x;
    if (b >= rows) return;
    __shared__ float sh[FZ_S][FZ_T];
    __shared__ float w[FZ_S];
    __shared__ float rowbuf[FZ_T * FZ_J];
    float y[FZ_J];
    if (n_states == 0) {
        const float* xr = st.p[q] + (size_t)b * n;
#pragma unroll
        for (int j = 0; j < FZ_J; ++j) {
            const int i = t + FZ_T * j;
            y[j] = i < n ? xr[i] : 0.0f;
        }
    } else {
        float x[FZ_S][FZ_J];
#pragma unroll
        for (int s = 0; s < FZ_S; ++s) {
            if (s < n_states) {
                const float* xr = st.p[s] + (size_t)b * n;
#pragma unroll
                for (int j = 0; j < FZ_J; ++j) {
                    const int i = t + FZ_T * j;
                    x[s][j] = i < n ? xr[i] : 0.0f;
                }
            }
        }
#pragma unroll
        for (int s = 0; s < FZ_S; ++s) {
            if (s < n_states) {
                float acc = 0.0f;
#pragma unroll
                for (int j = 0; j < FZ_J; ++j) {
                    if (t + FZ_T * j < n) {
                        const float v = x[s][j];
                        acc += v * v;
                    }
                }
                sh[s][t] = acc;
            }
        }
        __syncthreads();
        for (int s2 = FZ_T >> 1; s2 > 0; s2 >>= 1) {
            if (t < s2) {
#pragma unroll
                for (int s = 0; s < FZ_S; ++s) {
                    if (s < n_states) sh[s][t] += sh[s][t + s2];
                }
            }
            __syncthreads();
        }
        float inv[FZ_S];
#pragma unroll
        for (int s = 0; s < FZ_S; ++s) {
            inv[s] = 0.0f;
            if (s < n_states) inv[s] = 1.0f / sqrtf(sh[s][0] / (float)n + mix_eps);
        }
        __syncthreads();
        const float* qq = query + (size_t)q * n;
        float qv[FZ_J];
#pragma unroll
        for (int j = 0; j < FZ_J; ++j) {
            const int i = t + FZ_T * j;
            qv[j] = i < n ? qq[i] : 0.0f;
        }
#pragma unroll
        for (int s = 0; s < FZ_S; ++s) {
            if (s < n_states) {
                float acc = 0.0f;
#pragma unroll
                for (int j = 0; j < FZ_J; ++j) {
                    if (t + FZ_T * j < n) {
                        const float ns = x[s][j] * inv[s];
                        acc += ns * qv[j];
                    }
                }
                sh[s][t] = acc;
            }
        }
        __syncthreads();
        for (int s2 = FZ_T >> 1; s2 > 0; s2 >>= 1) {
            if (t < s2) {
#pragma unroll
                for (int s = 0; s < FZ_S; ++s) {
                    if (s < n_states) sh[s][t] += sh[s][t + s2];
                }
            }
            __syncthreads();
        }
        if (t == 0) {
            for (int s = 0; s < n_states; ++s) w[s] = sh[s][0] * inv_sqrt_n;
            float mx = w[0];
            for (int s = 1; s < n_states; ++s) {
                if (w[s] > mx) mx = w[s];
            }
            float sum = 0.0f;
            for (int s = 0; s < n_states; ++s) {
                w[s] = expf(w[s] - mx);
                sum += w[s];
            }
            for (int s = 0; s < n_states; ++s) w[s] /= sum;
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < FZ_J; ++j) {
            float acc = 0.0f;
#pragma unroll
            for (int s = 0; s < FZ_S; ++s) {
                if (s < n_states) {
                    const float ns = x[s][j] * inv[s];
                    acc += w[s] * ns;
                }
            }
            y[j] = acc;
        }
    }
    const FzQRow& oq = qs.q[q];
    if (oq.raw) {
        float* rr = oq.raw + (size_t)b * oq.raw_ld;
#pragma unroll
        for (int j = 0; j < FZ_J; ++j) {
            const int i = t + FZ_T * j;
            if (i < n) rr[i] = y[j];
        }
    }
    const int n_t = (int)oq.n_t;
    if (n_t == 0) return;
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < FZ_J; ++j) {
        if (t + FZ_T * j < n) {
            const float v = y[j];
            acc += v * v;
        }
    }
    __syncthreads();
    sh[0][t] = acc;
    __syncthreads();
    for (int s2 = FZ_T >> 1; s2 > 0; s2 >>= 1) {
        if (t < s2) sh[0][t] += sh[0][t + s2];
        __syncthreads();
    }
    const float ss = sh[0][0];
    const int lane = t & 31;
    const int wave = t >> 5;
    const int groups = n / 256;
    for (int k = 0; k < n_t; ++k) {
        const FzTarget& tg = oq.t[k];
        float z[FZ_J];
        if (tg.gamma) {
            const float rms = rsqrtf(ss / (float)n + tg.eps);
#pragma unroll
            for (int j = 0; j < FZ_J; ++j) {
                const int i = t + FZ_T * j;
                z[j] = i < n ? y[j] * tg.gamma[i] * rms : 0.0f;
            }
        } else {
            const float inv = 1.0f / sqrtf(ss / (float)n + tg.eps);
#pragma unroll
            for (int j = 0; j < FZ_J; ++j) z[j] = y[j] * inv;
        }
        if (tg.out) {
            float* orow = tg.out + (size_t)b * tg.out_ld;
#pragma unroll
            for (int j = 0; j < FZ_J; ++j) {
                const int i = t + FZ_T * j;
                if (i < n) orow[i] = z[j];
            }
        }
        const int n_rot = (int)tg.n_rot;
        if (n_rot > 0) {
#pragma unroll
            for (int j = 0; j < FZ_J; ++j) {
                const int i = t + FZ_T * j;
                if (i < n) rowbuf[i] = z[j];
            }
            __syncthreads();
            for (int r = 0; r < n_rot; ++r) {
                block_i8_128* y8 = tg.q8[r];
                for (int g = wave; g < groups; g += FZ_T / 32) {
                    fz_rot_group_q8(rowbuf, tg.awq[r], y8, signs1, signs2, g, lane, b, rows);
                }
            }
            __syncthreads();
        }
    }
}

// Output-gate producer (`inkling2_fz_gate_rot_f32`) quantizing straight into the
// A8 sidecar: attn * sigmoid(gate) per row, AWQ+FWHT256, block_i8_128 record
// (2*group + half) * rows + row. Folded 1-D grid [(K / 256) * rows], 32 threads.
extern "C" __launch_bounds__(32, 16)
__global__ void inkling2_fz_gate_rot_q8_f32(
    const float* __restrict__ attn, const float* __restrict__ gate,
    const float* __restrict__ awq_scale, block_i8_128* __restrict__ y,
    const float* __restrict__ signs1, const float* __restrict__ signs2, int K, int rows)
{
    const int tid = threadIdx.x;
    const int groups = K / 256;
    if (groups <= 0) return;
    const int group = (int)(blockIdx.x % (unsigned)groups);
    const long long row = (long long)(blockIdx.x / (unsigned)groups);
    const float* a = attn + row * K;
    const float* gt = gate + row * K;
    const int base = group * 256 + tid * 8;
    float x[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float s = 1.0f / (1.0f + expf(-gt[base + k]));
        x[k] = a[base + k] * s;
    }
    fz_awq_fwht_q8(x, awq_scale, y, signs1, signs2, group, tid, (int)row, rows);
}

"#;

impl Gpu {
    /// Whether the blocked dense route of `rows` rows of width `k` runs the A8
    /// GEMM that [`Self::gemm_mq4g256v2_batched_lmhead`] would pick (so the
    /// sidecar producers + `set` GEMM replace it bitwise): gfx1201 outside the
    /// FP8 verify scope, WMMA on and F16 not disabled (the conditions of its
    /// zero-fill + WMMA arm), `rows > 1`, and [`Self::a8_prefill_active`]
    /// (symmetric MQ4v2, no IU4 verify scope, no replay / capture, row
    /// admission, `k % 256 == 0`).
    pub fn inkling2_dense_a8_prequant_active(&self, rows: usize, k: usize) -> bool {
        rows > 1
            && self.arch_caps.is_gfx1201()
            && !self.fp8_verify_scope
            && (self.arch_caps.has_wmma_w32() || self.arch_caps.has_wmma_w32_gfx12())
            && !self.flags.fp16_disabled
            && self.a8_prefill_active(rows, k)
    }

    /// The dense A8 GEMM over a sidecar `xq` the q8 producers wrote
    /// (`[k/128, rows]` `block_i8_128` records), with the `set` epilogue:
    /// bitwise the batched entry's zero-fill + quantize + `add` arm (the
    /// accumulators fold from +0 by `fma` and are never -0, so `set` stores
    /// what `+0 + acc` does). Like that entry, it drops the shared F16
    /// activation cache first.
    pub fn inkling2_dense_a8_set(
        &mut self,
        w: &GpuTensor,
        xq: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        rows: usize,
    ) -> HipResult<()> {
        self.scratch.fp16_x_source_ptr = std::ptr::null_mut();
        self.gemm_mq4g256v2_mmq_set_prequant_i8(w, xq.buf.as_ptr(), y, m, k, rows)
    }

    /// [`Gpu::inkling2_fz_mix_norm_rot`](crate::inkling2_fuse) with each rot
    /// target's output being its A8 sidecar: `rots[i].1` holds
    /// [`fz_q8_bytes`]`(rows, n)` bytes of `block_i8_128` records, bitwise
    /// `quantize_int8_mmq_ds128` over the F32 `x_rot` rows the F32 kernel
    /// writes. Everything else (mix, norms, `raw`, `out`) is that kernel's.
    /// Needs `n % 256 == 0` and at least one rot (use the F32 launch otherwise).
    pub fn inkling2_fz_mix_norm_rot_q8(&mut self, a: &Inkling2FzMixNormRot<'_>) -> HipResult<()> {
        self.bind_thread()?;
        let bad = |m: String| {
            Err(HipError::new(
                0,
                &format!("inkling2_fz_mix_norm_rot_q8: {m}"),
            ))
        };
        let (n, rows) = (a.n, a.rows);
        if n == 0 || n > FZ_THREADS * FZ_ELEMS || rows == 0 || a.out.is_empty() {
            return bad(format!("n {n} rows {rows} out {}", a.out.len()));
        }
        if n % 256 != 0 {
            return bad(format!("rotation needs n % 256 == 0, n {n}"));
        }
        let qr = a.out.len();
        let f32_len = |t: &GpuTensor| t.buf.size() / 4;
        match a.query {
            Some(q) => {
                if !(1..=FZ_STATES).contains(&a.states.len()) || qr > FZ_QROWS {
                    return bad(format!("mix states {} / query rows {qr}", a.states.len()));
                }
                if f32_len(q) < qr * n {
                    return bad("query too small".into());
                }
            }
            None => {
                if a.states.len() != qr || qr > FZ_QROWS {
                    return bad(format!("inputs {} != rows out {qr}", a.states.len()));
                }
            }
        }
        if a.states.iter().any(|s| f32_len(s) < rows * n) {
            return bad("state/input too small".into());
        }
        let rows_ok = |t: &GpuTensor, ld: usize| ld >= n && f32_len(t) >= (rows - 1) * ld + n;
        let q8_bytes = fz_q8_bytes(rows, n);
        let mut any_rot = false;
        for o in a.out {
            if o.targets.len() > FZ_TARGETS {
                return bad(format!("{} targets", o.targets.len()));
            }
            if o.raw.is_some_and(|(t, ld)| !rows_ok(t, ld)) {
                return bad("raw out too small".into());
            }
            for tg in &o.targets {
                if tg.rots.len() > FZ_ROTS
                    || tg.gamma.is_some_and(|g| f32_len(g) < n)
                    || tg.out.is_some_and(|(t, ld)| !rows_ok(t, ld))
                    || tg
                        .rots
                        .iter()
                        .any(|(s, x)| f32_len(s) < n || x.buf.size() < q8_bytes)
                {
                    return bad("target operand".into());
                }
                any_rot |= !tg.rots.is_empty();
            }
        }
        if !any_rot {
            return bad("no rot target (the F32 launch covers norm-only rows)".into());
        }
        self.ensure_mq_signs()?;
        let (s1, s2) = match (
            self.scratch.mq_signs1.as_ref().map(|t| t.buf.as_ptr()),
            self.scratch.mq_signs2.as_ref().map(|t| t.buf.as_ptr()),
        ) {
            (Some(a), Some(b)) => (a as *const c_void, b as *const c_void),
            _ => return bad("no mq signs".into()),
        };
        // Exact-gfx1151 lab binding (frozen at load, default off): see `Gpu::inkling2_fz_mix_norm_rot`.
        let route = self.inkling2_mix_pm_route(Mode::Q8, a);
        if let MixPmRoute::Pm(idx) = route {
            self.inkling2_mix_pm_launch_entry(idx, Mode::Q8, a, s1, s2, 1)?;
            return self.inkling2_mix_finish(Mode::Q8, a, route);
        }
        self.ensure_kernel(
            INKLING2_FUSE_Q8_MODULE,
            INKLING2_FUSE_Q8_HIP_SRC,
            INKLING2_FZ_MIX_NORM_ROT_Q8,
        )?;
        let p = |t: &GpuTensor| t.buf.as_ptr() as *const c_void;
        let null = std::ptr::null::<c_void>();
        // Kernarg blob of the F32 kernel, field for field (`rot[r]` -> `q8[r]`).
        let mut b = KernargBlob::new();
        for i in 0..FZ_STATES {
            b.push_ptr(a.states.get(i).map_or(null, |t| p(t)));
        }
        b.push_i32(if a.query.is_some() {
            a.states.len() as i32
        } else {
            0
        });
        b.push_ptr(a.query.map_or(null, p));
        for qi in 0..FZ_QROWS {
            let o = a.out.get(qi);
            let raw = o.and_then(|o| o.raw);
            b.push_ptr(raw.map_or(null, |(t, _)| p(t)));
            b.push_u64(raw.map_or(0, |(_, ld)| ld as u64));
            b.push_u64(o.map_or(0, |o| o.targets.len() as u64));
            for ti in 0..FZ_TARGETS {
                let tg = o.and_then(|o| o.targets.get(ti));
                b.push_ptr(tg.and_then(|t| t.gamma).map_or(null, p));
                let out = tg.and_then(|t| t.out);
                b.push_ptr(out.map_or(null, |(t, _)| p(t)));
                b.push_u64(out.map_or(0, |(_, ld)| ld as u64));
                b.push_f32(tg.map_or(0.0, |t| t.eps));
                b.push_i32(0);
                b.push_u64(tg.map_or(0, |t| t.rots.len() as u64));
                for r in 0..FZ_ROTS {
                    b.push_ptr(tg.and_then(|t| t.rots.get(r)).map_or(null, |(s, _)| p(s)));
                }
                for r in 0..FZ_ROTS {
                    b.push_ptr(tg.and_then(|t| t.rots.get(r)).map_or(null, |(_, x)| p(x)));
                }
            }
        }
        b.push_ptr(s1);
        b.push_ptr(s2);
        b.push_i32(rows as i32);
        b.push_i32(n as i32);
        b.push_f32(1.0 / (n as f32).sqrt());
        b.push_f32(a.mix_eps);
        b.pad_to(16);
        let rows_u = u32::try_from(rows).map_err(|_| HipError::new(0, "rows exceed u32"))?;
        self.launch_blob_recorded(
            INKLING2_FZ_MIX_NORM_ROT_Q8,
            [rows_u, qr as u32, 1],
            [FZ_THREADS as u32, 1, 1],
            0,
            b.as_mut_slice(),
            ReplayLaunchBindings::NONE,
        )?;
        self.inkling2_mix_finish(Mode::Q8, a, route)
    }

    /// [`Gpu::inkling2_fz_gate_rot`](crate::inkling2_fuse_post) writing the A8
    /// sidecar (`[k / 128, rows]` records, [`fz_q8_bytes`]`(rows, k)` bytes)
    /// instead of the F32 `x_rot`: bitwise `quantize_int8_mmq_ds128` over it.
    pub fn inkling2_fz_gate_rot_q8(
        &mut self,
        attn: &GpuTensor,
        gate: &GpuTensor,
        awq_scale: &GpuTensor,
        y_q8: &GpuTensor,
        k: usize,
        rows: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let f32_len = |t: &GpuTensor| t.buf.size() / 4;
        if k == 0
            || k % 256 != 0
            || rows == 0
            || i32::try_from(rows).is_err()
            || f32_len(attn) < rows * k
            || f32_len(gate) < rows * k
            || y_q8.buf.size() < fz_q8_bytes(rows, k)
            || f32_len(awq_scale) < k
        {
            return Err(HipError::new(0, "inkling2_fz_gate_rot_q8: operand shape"));
        }
        self.ensure_mq_signs()?;
        let (s1, s2) = match (
            self.scratch.mq_signs1.as_ref().map(|t| t.buf.as_ptr()),
            self.scratch.mq_signs2.as_ref().map(|t| t.buf.as_ptr()),
        ) {
            (Some(a), Some(b)) => (a as *const c_void, b as *const c_void),
            _ => return Err(HipError::new(0, "inkling2_fz_gate_rot_q8: no mq signs")),
        };
        self.ensure_kernel(
            INKLING2_FUSE_Q8_MODULE,
            INKLING2_FUSE_Q8_HIP_SRC,
            INKLING2_FZ_GATE_ROT_Q8,
        )?;
        let mut b = KernargBlob::new();
        b.push_ptr(attn.buf.as_ptr() as *const c_void);
        b.push_ptr(gate.buf.as_ptr() as *const c_void);
        b.push_ptr(awq_scale.buf.as_ptr() as *const c_void);
        b.push_ptr(y_q8.buf.as_ptr() as *const c_void);
        b.push_ptr(s1);
        b.push_ptr(s2);
        b.push_i32(k as i32);
        b.push_i32(rows as i32);
        b.pad_to(16);
        let grid = u32::try_from((k / 256) * rows)
            .map_err(|_| HipError::new(0, "inkling2_fz_gate_rot_q8: grid exceeds u32"))?;
        self.launch_blob_recorded(
            INKLING2_FZ_GATE_ROT_Q8,
            [grid, 1, 1],
            [32, 1, 1],
            0,
            b.as_mut_slice(),
            ReplayLaunchBindings::NONE,
        )?;
        self.scratch.invalidate_x_caches_for(y_q8.buf.as_ptr());
        Ok(())
    }
}
