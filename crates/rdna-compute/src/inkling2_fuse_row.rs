// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Inkling-2 one-row (decode) fusions of the blocked body (gfx1201). As in
//! [`crate::inkling2_fuse`], each kernel's arithmetic is that of the launches
//! it replaces, in the same order, so outputs are bitwise theirs:
//!
//! * [`INKLING2_FZ_GEMV_SEGS`]: up to [`FZ_GEMV_SEGS`] one-row MQ4-G256-v2
//!   GEMVs over pre-rotated inputs (the visit's q, k, v, rel and gate
//!   projections), one launch. `grid.z` selects the segment; each segment runs
//!   the body of the lane-batched twin of `gemv_mq4g256v2_multirow_r2`
//!   (`kernels/src/gemv_mq4g256v2_multirow_r2_lanes.hip`), byte-identical to
//!   the singleton GEMV the one-row `weight_gemv_prerotated` launches.
//! * [`INKLING2_FZ_GEMV_CONV_RES`]: the decode visit's o projection (the same
//!   lanes body, so `y` is bitwise the singleton GEMV) with the attention post
//!   conv + residual of `inkling2_fz_conv_res_f32` (one row, history shift)
//!   done by the lane that stored each pair of channels: one launch for two.
//! * [`INKLING2_FZ_ROUTE_ROW`]: the routing of one row: sigmoid + bias top-k
//!   with renormalized weights (`ffn_moe_router_topk_f32`, kind 1), the
//!   grouped scatter tables (`moe_scatter_fused_k8`; one row routes to
//!   `top_k` distinct experts, so every bucket holds one slot and the tables
//!   are deterministic), and the per-slot AWQ+FWHT producer
//!   (`ink_pf_rotate_awq_slots`) quantized into the A8 MMQ sidecar
//!   (`quantize_int8_mmq_ds128`) the grouped gate/up GEMM reads.
//! * [`INKLING2_FZ_ROUTE_TOPK_OWN`] + [`INKLING2_FZ_ROUTE_PROD_OWN`]
//!   ([`Gpu::inkling2_fz_route_row_owned`], gfx1100 and gfx1201, and exact gfx1151): the same routing as two
//!   separately named launches so the AWQ-table reads of the producer are a
//!   certifiable sealed-table access (expert id by scalar load, bound
//!   `n_experts`); only the owned whole-step program launches them.
//! * [`INKLING2_FZ_ROUTE_ROW_FUSED_OWN`] ([`Gpu::inkling2_fz_route_row_owned_fused`], gfx1100 and
//!   gfx1201): the incumbent's one launch restructured (wave-uniform expert id, loop-free prefix,
//!   guarded table load) so its AWQ-table read is a certifiable sealed-table access; the failing
//!   guard arm writes nothing.

use std::ffi::c_void;

use crate::dispatch::{Gpu, GpuTensor, ReplayLaunchBindings};
use crate::inkling2_fuse::fz_awq_fwht_hip;
use crate::inkling2_fuse_post::fz_conv_hip;
use crate::scratch::{Int8MmqPrepared, Int8MmqReservation};
use hip_bridge::{HipError, HipResult, KernargBlob};

/// Module of the one-row fused kernels.
pub const INKLING2_FUSE_ROW_MODULE: &str = "inkling2_fuse_row";

/// Multi-segment one-row GEMV ([`Gpu::inkling2_fz_gemv_segs`]).
pub const INKLING2_FZ_GEMV_SEGS: &str = "inkling2_fz_gemv_mq4v2_segs";

/// One-row routing + slot producer + A8 sidecar ([`Gpu::inkling2_fz_route_row`]).
pub const INKLING2_FZ_ROUTE_ROW: &str = "inkling2_fz_route_row_f32";

/// One-row o projection + attention post conv + residual
/// ([`Gpu::inkling2_fz_gemv_conv_res`]).
pub const INKLING2_FZ_GEMV_CONV_RES: &str = "inkling2_fz_gemv_conv_res";

/// Segments per [`Gpu::inkling2_fz_gemv_segs`] launch.
pub const FZ_GEMV_SEGS: usize = 8;
/// Experts bound of [`Gpu::inkling2_fz_route_row`] (`ffn_moe_router_topk_f32`'s).
pub const FZ_ROUTE_MAX_E: usize = 1024;
/// Top-k bound of [`Gpu::inkling2_fz_route_row`] (`ffn_moe_router_topk_f32`'s).
pub const FZ_ROUTE_MAX_K: usize = 8;

macro_rules! fuse_row_src {
    ($($tail:expr),* $(,)?) => { concat!(
    "#define HIPFIRE_GFX12_WEIGHT_CACHE_ELIGIBLE 1\n",
    include_str!("../../../kernels/src/gfx12_weight_cache_policy.inc"),
    include_str!("../../../kernels/src/gemv_mq4g256v2_multirow_r2_lanes.hip"),
    "#define HIPFIRE_BLOCK_I8_128_QUANT_NO_STANDALONE 1\n",
    include_str!("../../../kernels/src/block_i8_128_quant.hip"),
    fz_awq_fwht_hip!(),
    fz_conv_hip!(),
    r#"

struct FzGemvSegs {
    const char* a[8];
    const float* x[8];
    float* y[8];
    int m[8];
};

// Grid [max ceil(m/2), 1, segments], block 32: segment z is the lanes twin's
// body on (a[z], x[z], y[z], m[z]); blocks past a short segment's rows return.
__launch_bounds__(32, 18)
extern "C" __global__ void inkling2_fz_gemv_mq4v2_segs(FzGemvSegs s, int K)
{
    const int z = (int)blockIdx.z;
    gemv_mq4g256v2_multirow_r2_lanes_body(s.a[z], s.x[z], s.y[z], s.m[z], K);
}

// Grid [ceil(m/2)], block 32: the o projection (the lanes twin's body, so
// `y` is bitwise the singleton GEMV's) and, by the lane that stored them, the
// attention post conv + residual of its two channels: `inkling2_fz_conv_res_f32`
// at one row with the history shift, the same `fz_conv` text.
__launch_bounds__(32, 18)
extern "C" __global__ void inkling2_fz_gemv_conv_res(
    const char* __restrict__ A, const float* __restrict__ x, float* __restrict__ y,
    int M, int K, const float* __restrict__ sw, float* state, int state_stride,
    int col_off, float inv_scale, const float* __restrict__ res, float* __restrict__ out)
{
    gemv_mq4g256v2_multirow_r2_lanes_body(A, x, y, M, K);
    const int row0 = (int)blockIdx.x << 1;
    if (threadIdx.x != 0 || row0 >= M) return;
    for (int ch = row0; ch < row0 + 2 && ch < M; ++ch) {
        float x1, x2, xc;
        const float c = fz_conv(y, M, sw, nullptr, 0, state, state_stride, col_off,
                                M, 1, inv_scale, 0, ch, x1, x2, xc);
        out[ch] = res ? res[ch] + c : c;
        fz_conv_shift(state, state_stride, col_off, ch, x1, x2, xc);
    }
}

#define FZR_THREADS 1024
#define FZR_WAVES (FZR_THREADS / 32)
#define FZR_MAX_E 1024
#define FZR_MAX_K 8
#define FZR_LOWEST (-3.4028234663852886e38f)  /* -FLT_MAX */

// (v, i) beats (mv, mi): higher selection score, the lower expert id on a tie.
// A total order, so any reduction tree picks `ffn_moe_router_topk_f32`'s winner.
__device__ __forceinline__ void fzr_best(float& v, int& i, float ov, int oi)
{
    if (ov > v || (ov == v && oi < i)) {
        v = ov;
        i = oi;
    }
}

__device__ __forceinline__ void fzr_wave_sync()
{
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}

// One row, block 1024 (32 waves). Phases:
//   1. `ffn_moe_router_topk_f32` kind 1: the same scores, per-thread strided
//      maxima and rank-order weights; each round's argmax is reduced per wave
//      then across waves (same winner, the order is total).
//   2. `moe_scatter_fused_k8` tables for top_k distinct experts: expert e's
//      padded count is block_m when chosen, its offset block_m times the number
//      of chosen experts below it; slot r lands at its expert's offset.
//   3. task (slot s, 256-group g), one wave each: the AWQ+FWHT group into the
//      wave's LDS row, then its two 128-blocks quantized to
//      `xq[(2g + b) * top_k + s]`.
extern "C" __global__ __launch_bounds__(FZR_THREADS) void inkling2_fz_route_row_f32(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int* __restrict__ idx_out,
    float* __restrict__ w_out,
    int* __restrict__ counts,
    int* __restrict__ offsets,
    int* __restrict__ sorted_slot,
    int* __restrict__ tile_ids,
    int* __restrict__ inverse_perm,
    const float* __restrict__ x_in,
    const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ signs1,
    const float* __restrict__ signs2,
    block_i8_128* __restrict__ xq,
    int n_experts,
    int top_k,
    float eps,
    float scale,
    int K,
    int m_total_max,
    int block_m)
{
    __shared__ float scores[FZR_MAX_E];
    __shared__ float sel[FZR_MAX_E];
    __shared__ float red_val[FZR_WAVES];
    __shared__ int red_idx[FZR_WAVES];
    __shared__ int chosen_idx[FZR_MAX_K];
    __shared__ float chosen_score[FZR_MAX_K];
    __shared__ float chosen_w[FZR_MAX_K];
    __shared__ float rot[FZR_WAVES][256];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    // ---- 1. top-k (ffn_moe_router_topk_f32, kind 1, row 0) ----
    for (int e = tid; e < n_experts; e += FZR_THREADS) {
        const float sg = 1.0f / (1.0f + expf(-logits[e]));
        scores[e] = sg;
        sel[e] = (bias != nullptr) ? (sg + bias[e]) : sg;
    }
    __syncthreads();
    for (int e = tid; e < n_experts; e += FZR_THREADS) {
        const float v = sel[e];
        sel[e] = (v >= FZR_LOWEST) ? v : FZR_LOWEST;
    }
    __syncthreads();
    for (int r = 0; r < top_k; ++r) {
        float best_v = -INFINITY;
        int best_i = 0x7fffffff;
        for (int e = tid; e < n_experts; e += FZR_THREADS) {
            const float v = sel[e];
            if (v > best_v) {
                best_v = v;
                best_i = e;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(best_v, off, 32);
            const int oi = __shfl_xor(best_i, off, 32);
            fzr_best(best_v, best_i, ov, oi);
        }
        if (lane == 0) {
            red_val[wave] = best_v;
            red_idx[wave] = best_i;
        }
        __syncthreads();
        if (wave == 0) {
            best_v = red_val[lane];
            best_i = red_idx[lane];
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor(best_v, off, 32);
                const int oi = __shfl_xor(best_i, off, 32);
                fzr_best(best_v, best_i, ov, oi);
            }
            if (lane == 0) {
                chosen_idx[r] = best_i;
                chosen_score[r] = scores[best_i];
                sel[best_i] = -INFINITY;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        float sum = 0.0f;
        for (int r = 0; r < top_k; ++r) sum += chosen_score[r];
        const float denom = sum + eps;
        for (int r = 0; r < top_k; ++r) chosen_w[r] = (chosen_score[r] / denom) * scale;
    }
    __syncthreads();
    // Grid [z]: every block computes the same top-k (same operations, same
    // winner); block 0 alone writes the routing outputs and tables, and the
    // phase-3 tasks are dealt over the blocks' waves (z == 1: the old order).
    const int zb = (int)blockIdx.x;
    const int zn = (int)gridDim.x;
    if (zb == 0 && tid < top_k) {
        idx_out[tid] = chosen_idx[tid];
        w_out[tid] = chosen_w[tid];
    }

    // ---- 2. scatter tables ----
    if (zb == 0) {
    for (int i = tid; i < m_total_max; i += FZR_THREADS) sorted_slot[i] = -1;
    for (int i = tid; i < m_total_max / block_m; i += FZR_THREADS) tile_ids[i] = -1;
    for (int e = tid; e < n_experts; e += FZR_THREADS) {
        int below = 0;
        bool hit = false;
        for (int r = 0; r < top_k; ++r) {
            below += chosen_idx[r] < e ? 1 : 0;
            hit = hit || chosen_idx[r] == e;
        }
        offsets[e] = below * block_m;
        counts[e] = hit ? block_m : 0;
    }
    if (tid == 0) offsets[n_experts] = top_k * block_m;
    __syncthreads();
    if (tid < top_k) {
        const int e = chosen_idx[tid];
        int rank = 0;
        for (int r = 0; r < top_k; ++r) rank += chosen_idx[r] < e ? 1 : 0;
        sorted_slot[rank * block_m] = tid;
        inverse_perm[tid] = rank * block_m;
        tile_ids[rank] = e;
    }
    }

    // ---- 3. slot producer + A8 sidecar ----
    const int groups = K / 256;
    for (int t = wave * zn + zb; t < top_k * groups; t += FZR_WAVES * zn) {
        const int s = t / groups;
        const int g = t - s * groups;
        const float* __restrict__ awq =
            reinterpret_cast<const float*>(scale_ptrs[chosen_idx[s]]);
        const float* xr = x_in + g * 256 + lane * 8;
        const float xv[8] = {xr[0], xr[1], xr[2], xr[3], xr[4], xr[5], xr[6], xr[7]};
        fz_awq_fwht(xv, awq + g * 256, rot[wave], signs1, signs2, 0, lane);
        fzr_wave_sync();
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const float* src = rot[wave] + b * 128 + lane * 4;
            const float qv[4] = {src[0], src[1], src[2], src[3]};
            quantize_block_i8_128_wave(qv, xq + (size_t)(2 * g + b) * top_k + s, lane);
        }
        fzr_wave_sync();
    }
}
"#,
    $($tail),*
    )
    };
}

pub const INKLING2_FUSE_ROW_HIP_SRC: &str = fuse_row_src!();

/// Module of the exact-gfx1151 / gfx1201 flat segs object ([`INKLING2_FZ_GEMV_SEGS_FLAT`]).
pub const INKLING2_FUSE_ROW_SEGS_FLAT_MODULE: &str = "inkling2_fuse_row_segs_flat_gfx11";

/// Owned (Halo) twin of [`INKLING2_FZ_GEMV_SEGS`] with the by-value segment table flattened into separate
/// kernel parameters.
pub const INKLING2_FZ_GEMV_SEGS_FLAT: &str = "inkling2_fz_gemv_mq4v2_segs_flat";

/// HIP source of [`INKLING2_FZ_GEMV_SEGS_FLAT`] (exact gfx1151 and gfx1201, owned whole-step program only).
///
/// The incumbent takes `FzGemvSegs {a[8], x[8], y[8], m[8]}` by value and indexes it with `blockIdx.z`,
/// which lowers to a kernarg load at a computed offset: every weight/input/output root of the launch is
/// then derived from a data-dependent kernarg read, which railgun-cert cannot bound (`Unknown`). Here
/// each root is its own kernel parameter at the incumbent's byte offset (`a` @0, `x` @64, `y` @128,
/// `m` @192, `K` @224; kernarg 228 B, identical bytes), so every root is a constant-offset kernarg load,
/// and `blockIdx.z` only selects among the already loaded scalars with a select chain. The compute is
/// the incumbent's, the same `gemv_mq4g256v2_multirow_r2_lanes_body` on the selected segment, with the
/// same prefix (global weight loads on gfx1151) and launch bounds. `ink_root8` / `ink_kv` (an empty `asm`
/// with a scalar-register constraint, the roots cast to the global address space first) keep the loaded
/// roots in SGPRs so the select chain stays scalar and every access stays a `global_load` /
/// `global_store` as in the incumbent; the program-order sequence of floating-point and memory opcodes
/// of the compiled kernel equals the incumbent's (`tests/inkling2_segs_flat_cert.rs`, receipt).
pub const INKLING2_FUSE_ROW_SEGS_FLAT_GFX11_HIP_SRC: &str = concat!(
    "#define HIPFIRE_GFX12_WEIGHT_CACHE_ELIGIBLE 1\n",
    include_str!("../../../kernels/src/gfx12_weight_cache_policy.inc"),
    include_str!("../../../kernels/src/gemv_mq4g256v2_multirow_r2_lanes.hip"),
    r#"

template <class T>
__device__ __forceinline__ T ink_kv(T v) { asm("" : "+s"(v)); return v; }
// Pointer roots stay in the global address space (the cast is what the compiler's kernel-argument
// promotion would do) through the scalar-register barrier, so the loads below remain `global_load`.
template <class T>
__device__ __forceinline__ T* ink_root8(T* p0, T* p1, T* p2, T* p3, T* p4, T* p5, T* p6, T* p7, int z)
{
    typedef __attribute__((address_space(1))) T* G;
    G g0 = (G)p0; G g1 = (G)p1; G g2 = (G)p2; G g3 = (G)p3;
    G g4 = (G)p4; G g5 = (G)p5; G g6 = (G)p6; G g7 = (G)p7;
    asm("" : "+s"(g0)); asm("" : "+s"(g1)); asm("" : "+s"(g2)); asm("" : "+s"(g3));
    asm("" : "+s"(g4)); asm("" : "+s"(g5)); asm("" : "+s"(g6)); asm("" : "+s"(g7));
    G r = g7;
    r = (z == 6) ? g6 : r; r = (z == 5) ? g5 : r; r = (z == 4) ? g4 : r; r = (z == 3) ? g3 : r;
    r = (z == 2) ? g2 : r; r = (z == 1) ? g1 : r; r = (z == 0) ? g0 : r;
    return (T*)r;
}
__device__ __forceinline__ int ink_pick8(int p0, int p1, int p2, int p3, int p4, int p5, int p6, int p7, int z)
{
    p0 = ink_kv(p0); p1 = ink_kv(p1); p2 = ink_kv(p2); p3 = ink_kv(p3);
    p4 = ink_kv(p4); p5 = ink_kv(p5); p6 = ink_kv(p6); p7 = ink_kv(p7);
    int r = p7;
    r = (z == 6) ? p6 : r; r = (z == 5) ? p5 : r; r = (z == 4) ? p4 : r; r = (z == 3) ? p3 : r;
    r = (z == 2) ? p2 : r; r = (z == 1) ? p1 : r; r = (z == 0) ? p0 : r;
    return r;
}

// Grid [max ceil(m/2), 1, segments], block 32: segment z is the lanes twin's body on (a[z], x[z], y[z],
// m[z]); blocks past a short segment's rows return.
__launch_bounds__(32, 18)
extern "C" __global__ void inkling2_fz_gemv_mq4v2_segs_flat(
    const char* a0, const char* a1, const char* a2, const char* a3, const char* a4, const char* a5, const char* a6, const char* a7,
    const float* x0, const float* x1, const float* x2, const float* x3, const float* x4, const float* x5, const float* x6, const float* x7,
    float* y0, float* y1, float* y2, float* y3, float* y4, float* y5, float* y6, float* y7,
    int m0, int m1, int m2, int m3, int m4, int m5, int m6, int m7, int K)
{
    const int z = (int)blockIdx.z;
    gemv_mq4g256v2_multirow_r2_lanes_body(
        ink_root8(a0, a1, a2, a3, a4, a5, a6, a7, z), ink_root8(x0, x1, x2, x3, x4, x5, x6, x7, z),
        ink_root8(y0, y1, y2, y3, y4, y5, y6, y7, z), ink_pick8(m0, m1, m2, m3, m4, m5, m6, m7, z), K);
}
"#
);

/// Module of the exact-gfx1201 flat segs object ([`INKLING2_FZ_GEMV_SEGS_FLAT`], R9700 coverage W6).
pub const INKLING2_FUSE_ROW_SEGS_FLAT_GFX12_MODULE: &str = "inkling2_fuse_row_segs_flat_gfx12";

/// HIP source of [`INKLING2_FZ_GEMV_SEGS_FLAT`] on exact gfx1201: the incumbent module's whole source
/// ([`INKLING2_FUSE_ROW_HIP_SRC`], unchanged) with the flat kernel appended, so the object is the
/// incumbent's code object plus one kernel and the incumbent's lanes body is the flat kernel's body. The
/// root selection is `ink_pick8` throughout (an empty `asm` with a scalar-register constraint keeps the
/// loaded kernarg values in SGPRs and the select chain scalar). Every root is a constant-offset kernarg load
/// at the incumbent's byte offset (`a` @0, `x` @64, `y` @128, `m` @192, `K` @224; 228 B, identical bytes).
pub const INKLING2_FUSE_ROW_SEGS_FLAT_GFX12_HIP_SRC: &str = fuse_row_src!(
    r#"
// ---- R9700 owned decode: by-value root flattening of the one-row segs GEMV ----
template <class T>
__device__ __forceinline__ T ink_kv(T v) { asm("" : "+s"(v)); return v; }
template <class T>
__device__ __forceinline__ T ink_pick8(T p0, T p1, T p2, T p3, T p4, T p5, T p6, T p7, int z)
{
    p0 = ink_kv(p0); p1 = ink_kv(p1); p2 = ink_kv(p2); p3 = ink_kv(p3);
    p4 = ink_kv(p4); p5 = ink_kv(p5); p6 = ink_kv(p6); p7 = ink_kv(p7);
    T r = p7;
    r = (z == 6) ? p6 : r; r = (z == 5) ? p5 : r; r = (z == 4) ? p4 : r; r = (z == 3) ? p3 : r;
    r = (z == 2) ? p2 : r; r = (z == 1) ? p1 : r; r = (z == 0) ? p0 : r;
    return r;
}
template <class T>
__device__ __forceinline__ T ink_pick4(T p0, T p1, T p2, T p3, int z)
{
    p0 = ink_kv(p0); p1 = ink_kv(p1); p2 = ink_kv(p2); p3 = ink_kv(p3);
    T r = p3;
    r = (z == 2) ? p2 : r; r = (z == 1) ? p1 : r; r = (z == 0) ? p0 : r;
    return r;
}

__launch_bounds__(32, 18)
extern "C" __global__ void inkling2_fz_gemv_mq4v2_segs_flat(
    const char* a0, const char* a1, const char* a2, const char* a3, const char* a4, const char* a5, const char* a6, const char* a7,
    const float* x0, const float* x1, const float* x2, const float* x3, const float* x4, const float* x5, const float* x6, const float* x7,
    float* y0, float* y1, float* y2, float* y3, float* y4, float* y5, float* y6, float* y7,
    int m0, int m1, int m2, int m3, int m4, int m5, int m6, int m7, int K)
{
    const int z = (int)blockIdx.z;
    gemv_mq4g256v2_multirow_r2_lanes_body(
        ink_pick8(a0, a1, a2, a3, a4, a5, a6, a7, z), ink_pick8(x0, x1, x2, x3, x4, x5, x6, x7, z),
        ink_pick8(y0, y1, y2, y3, y4, y5, y6, y7, z), ink_pick8(m0, m1, m2, m3, m4, m5, m6, m7, z), K);
}
"#
);

/// The kernarg image of a segs launch, shared by the incumbent and the flat twin (they differ only in
/// how the kernel declares it): `a[8]` @0, `x[8]` @64, `y[8]` @128 (null past `roots.len()`), `m[8]`
/// @192 (0 past), `K` @224, padded to 16.
fn fz_gemv_segs_kernarg(
    roots: &[(*const c_void, *const c_void, *const c_void, usize)],
    k: usize,
) -> KernargBlob {
    let null = std::ptr::null::<c_void>();
    let mut b = KernargBlob::new();
    for i in 0..FZ_GEMV_SEGS {
        b.push_ptr(roots.get(i).map_or(null, |r| r.0));
    }
    for i in 0..FZ_GEMV_SEGS {
        b.push_ptr(roots.get(i).map_or(null, |r| r.1));
    }
    for i in 0..FZ_GEMV_SEGS {
        b.push_ptr(roots.get(i).map_or(null, |r| r.2));
    }
    for i in 0..FZ_GEMV_SEGS {
        b.push_i32(roots.get(i).map_or(0, |r| r.3 as i32));
    }
    b.push_i32(k as i32);
    b.pad_to(16);
    b
}

/// Module of the exact-object owned route-row pair ([`Gpu::inkling2_fz_route_row_owned`]).
pub const INKLING2_FUSE_ROW_ROUTE_OWN_MODULE: &str = "inkling2_fuse_row_route_own_gfx11";

/// Owned route row, launch 1 of 2: sigmoid + bias top-k, renormalized weights, scatter tables.
pub const INKLING2_FZ_ROUTE_TOPK_OWN: &str = "inkling2_fz_route_topk_own_gfx11";

/// Owned route row, launch 2 of 2: per-slot AWQ + FWHT producer quantized into the A8 sidecar.
pub const INKLING2_FZ_ROUTE_PROD_OWN: &str = "inkling2_fz_route_prod_own_gfx11";

/// HIP source of the owned route-row pair (exact gfx1100 and gfx1151). The incumbent
/// [`INKLING2_FZ_ROUTE_ROW`] is one launch whose phase 3 takes the chosen expert ids from LDS;
/// railgun-cert's sealed-table analysis only accepts a table index that is a scalar load
/// (`s_load_b32`) or a kernarg scalar, so that kernel's AWQ-table reads stay `Unknown`. Here the
/// same arithmetic is two launches: [`INKLING2_FZ_ROUTE_TOPK_OWN`] (the incumbent's phases 1 and 2,
/// one block) writes the ids, and [`INKLING2_FZ_ROUTE_PROD_OWN`] (phase 3, one wave per
/// (slot, 256-group) task) reads them back with a uniform scalar load, guards `id < n_experts`
/// before the table entry load, and quantizes with the incumbent's own `fz_awq_fwht` and
/// `quantize_block_i8_128_wave`. An id outside `[0, n_experts)` (never produced by the top-k)
/// writes the all-zero A8 block instead of reading outside the table.
pub const INKLING2_FUSE_ROW_ROUTE_OWN_GFX11_HIP_SRC: &str = concat!(
    "#define HIPFIRE_BLOCK_I8_128_QUANT_NO_STANDALONE 1\n",
    include_str!("../../../kernels/src/block_i8_128_quant.hip"),
    fz_awq_fwht_hip!(),
    r#"

#define FZR_THREADS 1024
#define FZR_WAVES (FZR_THREADS / 32)
#define FZR_MAX_E 1024
#define FZR_MAX_K 8
#define FZR_LOWEST (-3.4028234663852886e38f)  /* -FLT_MAX */

// (v, i) beats (mv, mi): higher selection score, the lower expert id on a tie.
__device__ __forceinline__ void fzr_best(float& v, int& i, float ov, int oi)
{
    if (ov > v || (ov == v && oi < i)) {
        v = ov;
        i = oi;
    }
}

__device__ __forceinline__ void fzr_wave_sync()
{
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}

// Phases 1 and 2 of `inkling2_fz_route_row_f32`, one block of 1024: top-k with the incumbent's
// scores, tie order and non-finite repair, rank-order weights, the grouped scatter tables.
extern "C" __global__ __launch_bounds__(FZR_THREADS) void inkling2_fz_route_topk_own_gfx11(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int* __restrict__ idx_out,
    float* __restrict__ w_out,
    int* __restrict__ counts,
    int* __restrict__ offsets,
    int* __restrict__ sorted_slot,
    int* __restrict__ tile_ids,
    int* __restrict__ inverse_perm,
    int n_experts,
    int top_k,
    float eps,
    float scale,
    int m_total_max,
    int block_m)
{
    __shared__ float scores[FZR_MAX_E];
    __shared__ float sel[FZR_MAX_E];
    __shared__ float red_val[FZR_WAVES];
    __shared__ int red_idx[FZR_WAVES];
    __shared__ int chosen_idx[FZR_MAX_K];
    __shared__ float chosen_score[FZR_MAX_K];
    __shared__ float chosen_w[FZR_MAX_K];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    for (int e = tid; e < n_experts; e += FZR_THREADS) {
        const float sg = 1.0f / (1.0f + expf(-logits[e]));
        scores[e] = sg;
        sel[e] = (bias != nullptr) ? (sg + bias[e]) : sg;
    }
    __syncthreads();
    for (int e = tid; e < n_experts; e += FZR_THREADS) {
        const float v = sel[e];
        sel[e] = (v >= FZR_LOWEST) ? v : FZR_LOWEST;
    }
    __syncthreads();
    for (int r = 0; r < top_k; ++r) {
        float best_v = -INFINITY;
        int best_i = 0x7fffffff;
        for (int e = tid; e < n_experts; e += FZR_THREADS) {
            const float v = sel[e];
            if (v > best_v) {
                best_v = v;
                best_i = e;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(best_v, off, 32);
            const int oi = __shfl_xor(best_i, off, 32);
            fzr_best(best_v, best_i, ov, oi);
        }
        if (lane == 0) {
            red_val[wave] = best_v;
            red_idx[wave] = best_i;
        }
        __syncthreads();
        if (wave == 0) {
            best_v = red_val[lane];
            best_i = red_idx[lane];
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor(best_v, off, 32);
                const int oi = __shfl_xor(best_i, off, 32);
                fzr_best(best_v, best_i, ov, oi);
            }
            if (lane == 0) {
                chosen_idx[r] = best_i;
                chosen_score[r] = scores[best_i];
                sel[best_i] = -INFINITY;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        float sum = 0.0f;
        for (int r = 0; r < top_k; ++r) sum += chosen_score[r];
        const float denom = sum + eps;
        for (int r = 0; r < top_k; ++r) chosen_w[r] = (chosen_score[r] / denom) * scale;
    }
    __syncthreads();
    if (tid < top_k) {
        idx_out[tid] = chosen_idx[tid];
        w_out[tid] = chosen_w[tid];
    }

    for (int i = tid; i < m_total_max; i += FZR_THREADS) sorted_slot[i] = -1;
    for (int i = tid; i < m_total_max / block_m; i += FZR_THREADS) tile_ids[i] = -1;
    for (int e = tid; e < n_experts; e += FZR_THREADS) {
        int below = 0;
        bool hit = false;
        for (int r = 0; r < top_k; ++r) {
            below += chosen_idx[r] < e ? 1 : 0;
            hit = hit || chosen_idx[r] == e;
        }
        offsets[e] = below * block_m;
        counts[e] = hit ? block_m : 0;
    }
    if (tid == 0) offsets[n_experts] = top_k * block_m;
    __syncthreads();
    if (tid < top_k) {
        const int e = chosen_idx[tid];
        int rank = 0;
        for (int r = 0; r < top_k; ++r) rank += chosen_idx[r] < e ? 1 : 0;
        sorted_slot[rank * block_m] = tid;
        inverse_perm[tid] = rank * block_m;
        tile_ids[rank] = e;
    }
}

// Phase 3 of `inkling2_fz_route_row_f32`: block t is the task (slot s, 256-group g) of the
// incumbent's wave t. The expert id is a uniform scalar load of `expert_ids[s]`; the unsigned
// compare against `n_experts` dominates the table entry load, so the AWQ pointer is read only
// from `scale_ptrs[0, n_experts)`.
extern "C" __global__ __launch_bounds__(32) void inkling2_fz_route_prod_own_gfx11(
    const int* __restrict__ expert_ids,
    const float* __restrict__ x_in,
    const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ signs1,
    const float* __restrict__ signs2,
    block_i8_128* __restrict__ xq,
    int n_experts,
    int top_k,
    int K)
{
    __shared__ float rot[256];
    const int lane = threadIdx.x;
    const int groups = K / 256;
    const int t = (int)blockIdx.x;
    if (t >= top_k * groups) return;
    const int s = t / groups;
    const int g = t - s * groups;
    const int e = expert_ids[s];
    if ((unsigned)e < (unsigned)n_experts) {
        const float* __restrict__ awq = reinterpret_cast<const float*>(scale_ptrs[e]);
        const float* xr = x_in + g * 256 + lane * 8;
        const float xv[8] = {xr[0], xr[1], xr[2], xr[3], xr[4], xr[5], xr[6], xr[7]};
        fz_awq_fwht(xv, awq + g * 256, rot, signs1, signs2, 0, lane);
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) rot[lane * 8 + i] = 0.0f;
    }
    fzr_wave_sync();
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        const float* src = rot + b * 128 + lane * 4;
        const float qv[4] = {src[0], src[1], src[2], src[3]};
        quantize_block_i8_128_wave(qv, xq + (size_t)(2 * g + b) * top_k + s, lane);
    }
}
"#
);

/// One segment of [`Gpu::inkling2_fz_gemv_segs`]: `y [m] = W [m, k] . x_rot [k]`
/// for an MQ4-G256-v2 `w` and an already AWQ+FWHT-rotated `x_rot`.
pub struct FzGemvSeg<'a> {
    pub w: &'a GpuTensor,
    pub x_rot: &'a GpuTensor,
    pub y: &'a GpuTensor,
    pub m: usize,
}

/// Operands of [`Gpu::inkling2_fz_route_row`]. Integer outputs are i32.
pub struct Inkling2FzRouteRow<'a> {
    /// Router logits `[n_experts]`.
    pub logits: &'a GpuTensor,
    pub correction_bias: Option<&'a GpuTensor>,
    pub eps: f32,
    pub scale: f32,
    /// `[top_k]` expert ids / weights.
    pub topk_idx: &'a GpuTensor,
    pub topk_w: &'a GpuTensor,
    /// Scatter tables: counts `[n_experts]`, offsets `[n_experts + 1]`,
    /// sorted slots `[m_total_max]`, tile ids `[m_total_max / block_m]`,
    /// inverse permutation `[top_k]`.
    pub counts: &'a GpuTensor,
    pub offsets: &'a GpuTensor,
    pub sorted: &'a GpuTensor,
    pub tiles: &'a GpuTensor,
    pub inverse: &'a GpuTensor,
    /// Normed FFN input row `[k]`.
    pub x: &'a GpuTensor,
    /// `[n_experts]` u64 device pointers to the per-expert gate/up AWQ scales.
    pub awq_ptrs: &'a GpuTensor,
    pub n_experts: usize,
    pub top_k: usize,
    pub k: usize,
    pub m_total_max: usize,
    pub block_m: usize,
}

impl Gpu {
    fn fz_row_ensure(&mut self, sym: &str) -> HipResult<()> {
        self.ensure_kernel(INKLING2_FUSE_ROW_MODULE, INKLING2_FUSE_ROW_HIP_SRC, sym)
    }

    /// The one-row GEMVs `segs` (common `k`, a multiple of 256) in one launch,
    /// each bitwise the singleton `gemv_mq4g256v2_multirow_r2` on its input.
    pub fn inkling2_fz_gemv_segs(&mut self, segs: &[FzGemvSeg<'_>], k: usize) -> HipResult<()> {
        self.bind_thread()?;
        let shape_ok = |s: &FzGemvSeg<'_>| {
            s.m > 0
                && s.w.buf.size() >= s.m * (k / 256) * 136
                && s.m * (k / 256) * 136 <= u32::MAX as usize
                && s.x_rot.buf.size() >= k * 4
                && s.y.buf.size() >= s.m * 4
        };
        if segs.is_empty()
            || segs.len() > FZ_GEMV_SEGS
            || k == 0
            || k % 256 != 0
            || k > i32::MAX as usize
            || !segs.iter().all(shape_ok)
        {
            return Err(HipError::new(0, "inkling2_fz_gemv_segs: operand shape"));
        }
        if crate::owned_subst::active(crate::owned_subst::Subst::Segs) {
            let (module, src) = if self.arch_caps.is_gfx1201() {
                (
                    INKLING2_FUSE_ROW_SEGS_FLAT_GFX12_MODULE,
                    INKLING2_FUSE_ROW_SEGS_FLAT_GFX12_HIP_SRC,
                )
            } else {
                (
                    INKLING2_FUSE_ROW_SEGS_FLAT_MODULE,
                    INKLING2_FUSE_ROW_SEGS_FLAT_GFX11_HIP_SRC,
                )
            };
            self.ensure_kernel(module, src, INKLING2_FZ_GEMV_SEGS_FLAT)?;
        } else {
            self.fz_row_ensure(INKLING2_FZ_GEMV_SEGS)?;
        }
        let roots: Vec<_> = segs
            .iter()
            .map(|s| {
                (
                    s.w.buf.as_ptr() as *const c_void,
                    s.x_rot.buf.as_ptr() as *const c_void,
                    s.y.buf.as_ptr() as *const c_void,
                    s.m,
                )
            })
            .collect();
        let mut b = fz_gemv_segs_kernarg(&roots, k);
        let blocks = segs.iter().map(|s| s.m.div_ceil(2)).max().unwrap_or(0);
        let blocks =
            u32::try_from(blocks).map_err(|_| HipError::new(0, "inkling2_fz_gemv_segs: grid"))?;
        // Owned Halo / R9 scope: the by-value-flattened twin, same kernarg bytes, grid and block.
        let symbol = if crate::owned_subst::active(crate::owned_subst::Subst::Segs) {
            INKLING2_FZ_GEMV_SEGS_FLAT
        } else {
            INKLING2_FZ_GEMV_SEGS
        };
        self.launch_blob_recorded(
            symbol,
            [blocks, 1, segs.len() as u32],
            [32, 1, 1],
            0,
            b.as_mut_slice(),
            ReplayLaunchBindings::NONE,
        )
    }

    /// One row: `y [m] = W . x_rot` (bitwise the singleton
    /// `gemv_mq4g256v2_multirow_r2`) and, in the same launch,
    /// `out = res + conv(y)` with the history shift, bitwise
    /// [`Gpu::inkling2_fz_conv_res`] at `rows == 1, state_update`.
    #[allow(clippy::too_many_arguments)]
    pub fn inkling2_fz_gemv_conv_res(
        &mut self,
        w: &GpuTensor,
        m: usize,
        k: usize,
        x_rot: &GpuTensor,
        y: &GpuTensor,
        static_w: &GpuTensor,
        state: &GpuTensor,
        state_stride: usize,
        col_off: usize,
        inv_scale: f32,
        res: Option<&GpuTensor>,
        out: &GpuTensor,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let f32_len = |t: &GpuTensor| t.buf.size() / 4;
        if m == 0
            || m > i32::MAX as usize
            || k == 0
            || k % 256 != 0
            || k > i32::MAX as usize
            || w.buf.size() < m * (k / 256) * 136
            || m * (k / 256) * 136 > u32::MAX as usize
            || f32_len(x_rot) < k
            || f32_len(y) < m
            || f32_len(out) < m
            || res.is_some_and(|r| f32_len(r) < m)
            || f32_len(static_w) < 4 * m
            || f32_len(state) < 2 * state_stride + col_off + m
        {
            return Err(HipError::new(0, "inkling2_fz_gemv_conv_res: operand shape"));
        }
        self.fz_row_ensure(INKLING2_FZ_GEMV_CONV_RES)?;
        let p = |t: &GpuTensor| t.buf.as_ptr() as *const c_void;
        let mut b = KernargBlob::new();
        b.push_ptr(p(w));
        b.push_ptr(p(x_rot));
        b.push_ptr(p(y));
        b.push_i32(m as i32);
        b.push_i32(k as i32);
        b.push_ptr(p(static_w));
        b.push_ptr(p(state));
        b.push_i32(state_stride as i32);
        b.push_i32(col_off as i32);
        b.push_f32(inv_scale);
        b.push_ptr(res.map_or(std::ptr::null(), p));
        b.push_ptr(p(out));
        b.pad_to(16);
        self.launch_blob_recorded(
            INKLING2_FZ_GEMV_CONV_RES,
            [m.div_ceil(2) as u32, 1, 1],
            [32, 1, 1],
            0,
            b.as_mut_slice(),
            ReplayLaunchBindings::NONE,
        )
    }

    /// Cards the one-row routing fusion launches on: the exact cards of the Inkling-2 blocked body.
    /// gfx1201 is the certified one; gfx1100 / gfx1151 are the same HIP source recompiled for the
    /// exact target, gated by the byte micro-gate (`inkling_xts_routes gates`) and selected by the
    /// Inkling-2 blocked body on all three (`hipfire_arch_inkling2::gpu_prefill::one_row_glue`).
    pub fn inkling2_fz_route_row_arch_admitted(&self) -> bool {
        self.arch_caps.is_gfx1201() || self.arch_caps.is_gfx1100() || self.arch_caps.is_gfx1151()
    }

    /// One row's routing, scatter tables and gate/up A8 sidecar in one launch
    /// (module doc). Reserves the int8 MMQ sidecar for `top_k` rows of width
    /// `k` and returns it prepared; it stays valid until the next int8
    /// reservation or quantization.
    pub fn inkling2_fz_route_row(
        &mut self,
        a: &Inkling2FzRouteRow<'_>,
    ) -> HipResult<Int8MmqPrepared> {
        if crate::owned_subst::active(crate::owned_subst::Subst::RouteRow) {
            if route_row_fused_selected() {
                return self.inkling2_fz_route_row_owned_fused(a);
            }
            return self.inkling2_fz_route_row_owned(a);
        }
        self.bind_thread()?;
        if !self.inkling2_fz_route_row_arch_admitted() {
            return Err(HipError::new(
                0,
                "inkling2_fz_route_row: exact gfx1201 / gfx1100 / gfx1151 only",
            ));
        }
        let f32_len = |t: &GpuTensor| t.buf.size() / 4;
        let (ne, tk, k) = (a.n_experts, a.top_k, a.k);
        if ne == 0
            || ne > FZ_ROUTE_MAX_E
            || tk == 0
            || tk > FZ_ROUTE_MAX_K
            || tk > ne
            || k == 0
            || k % 256 != 0
            || a.block_m == 0
            || a.m_total_max < tk * a.block_m
            || a.m_total_max % a.block_m != 0
            || f32_len(a.logits) < ne
            || a.correction_bias.is_some_and(|b| f32_len(b) < ne)
            || f32_len(a.topk_idx) < tk
            || f32_len(a.topk_w) < tk
            || f32_len(a.counts) < ne
            || f32_len(a.offsets) < ne + 1
            || f32_len(a.sorted) < a.m_total_max
            || f32_len(a.tiles) < a.m_total_max / a.block_m
            || f32_len(a.inverse) < tk
            || f32_len(a.x) < k
            || a.awq_ptrs.buf.size() < ne * 8
        {
            return Err(HipError::new(0, "inkling2_fz_route_row: operand shape"));
        }
        self.ensure_mq_signs()?;
        let (s1, s2) = match (
            self.scratch.mq_signs1.as_ref(),
            self.scratch.mq_signs2.as_ref(),
        ) {
            (Some(x), Some(y)) => (
                x.buf.as_ptr() as *const c_void,
                y.buf.as_ptr() as *const c_void,
            ),
            _ => return Err(HipError::new(0, "inkling2_fz_route_row: no mq signs")),
        };
        let res: Int8MmqReservation = self.reserve_int8_mmq(k, tk)?;
        self.fz_row_ensure(INKLING2_FZ_ROUTE_ROW)?;
        let p = |t: &GpuTensor| t.buf.as_ptr() as *const c_void;
        let mut b = KernargBlob::new();
        b.push_ptr(p(a.logits));
        b.push_ptr(a.correction_bias.map_or(std::ptr::null(), p));
        b.push_ptr(p(a.topk_idx));
        b.push_ptr(p(a.topk_w));
        b.push_ptr(p(a.counts));
        b.push_ptr(p(a.offsets));
        b.push_ptr(p(a.sorted));
        b.push_ptr(p(a.tiles));
        b.push_ptr(p(a.inverse));
        b.push_ptr(p(a.x));
        b.push_ptr(p(a.awq_ptrs));
        b.push_ptr(s1);
        b.push_ptr(s2);
        b.push_ptr(res.ptr() as *const c_void);
        b.push_i32(ne as i32);
        b.push_i32(tk as i32);
        b.push_f32(a.eps);
        b.push_f32(a.scale);
        b.push_i32(k as i32);
        b.push_i32(a.m_total_max as i32);
        b.push_i32(a.block_m as i32);
        b.pad_to(16);
        // One phase-3 task per wave: ceil(top_k * groups / 32) blocks.
        let blocks = (tk * (k / 256)).div_ceil(32) as u32;
        self.launch_blob_recorded(
            INKLING2_FZ_ROUTE_ROW,
            [blocks, 1, 1],
            [1024, 1, 1],
            0,
            b.as_mut_slice(),
            ReplayLaunchBindings::NONE,
        )?;
        Ok(Int8MmqPrepared::from_reservation(res))
    }
}

impl Gpu {
    /// The exact cards of the owned route-row pair: gfx1100 (certified object), gfx1201 (the same
    /// HIP source recompiled for the exact target; hardware oracle and timing gate on the R9700) and
    /// gfx1151 ([`crate::owned_subst::OwnedArch`]).
    pub fn inkling2_fz_route_row_owned_arch_admitted(&self) -> bool {
        crate::owned_subst::OwnedArch::of(&self.arch_caps).is_some() || self.arch_caps.is_gfx1201()
    }

    /// [`Gpu::inkling2_fz_route_row`]'s operands and A8 sidecar through the owned pair
    /// ([`INKLING2_FUSE_ROW_ROUTE_OWN_GFX11_HIP_SRC`]): `topk` (one block: routing outputs and
    /// scatter tables) then `prod` (one wave per (slot, 256-group) task: AWQ + FWHT + A8 quantize,
    /// reading the ids `topk` wrote to `topk_idx`). Every output byte is the incumbent's.
    /// Reserves the sidecar exactly as the incumbent does and returns it prepared.
    pub fn inkling2_fz_route_row_owned(
        &mut self,
        a: &Inkling2FzRouteRow<'_>,
    ) -> HipResult<Int8MmqPrepared> {
        self.bind_thread()?;
        if !self.inkling2_fz_route_row_owned_arch_admitted() {
            return Err(HipError::new(
                0,
                "inkling2_fz_route_row_owned: exact gfx1100 / gfx1151 / gfx1201 only",
            ));
        }
        let f32_len = |t: &GpuTensor| t.buf.size() / 4;
        let (ne, tk, k) = (a.n_experts, a.top_k, a.k);
        if ne == 0
            || ne > FZ_ROUTE_MAX_E
            || tk == 0
            || tk > FZ_ROUTE_MAX_K
            || tk > ne
            || k == 0
            || k % 256 != 0
            || a.block_m == 0
            || a.m_total_max < tk * a.block_m
            || a.m_total_max % a.block_m != 0
            || f32_len(a.logits) < ne
            || a.correction_bias.is_some_and(|b| f32_len(b) < ne)
            || f32_len(a.topk_idx) < tk
            || f32_len(a.topk_w) < tk
            || f32_len(a.counts) < ne
            || f32_len(a.offsets) < ne + 1
            || f32_len(a.sorted) < a.m_total_max
            || f32_len(a.tiles) < a.m_total_max / a.block_m
            || f32_len(a.inverse) < tk
            || f32_len(a.x) < k
            || a.awq_ptrs.buf.size() < ne * 8
        {
            return Err(HipError::new(
                0,
                "inkling2_fz_route_row_owned: operand shape",
            ));
        }
        self.ensure_mq_signs()?;
        let (s1, s2) = match (
            self.scratch.mq_signs1.as_ref(),
            self.scratch.mq_signs2.as_ref(),
        ) {
            (Some(x), Some(y)) => (
                x.buf.as_ptr() as *const c_void,
                y.buf.as_ptr() as *const c_void,
            ),
            _ => return Err(HipError::new(0, "inkling2_fz_route_row_owned: no mq signs")),
        };
        let res: Int8MmqReservation = self.reserve_int8_mmq(k, tk)?;
        self.ensure_kernel(
            INKLING2_FUSE_ROW_ROUTE_OWN_MODULE,
            INKLING2_FUSE_ROW_ROUTE_OWN_GFX11_HIP_SRC,
            INKLING2_FZ_ROUTE_TOPK_OWN,
        )?;
        self.ensure_kernel(
            INKLING2_FUSE_ROW_ROUTE_OWN_MODULE,
            INKLING2_FUSE_ROW_ROUTE_OWN_GFX11_HIP_SRC,
            INKLING2_FZ_ROUTE_PROD_OWN,
        )?;
        let p = |t: &GpuTensor| t.buf.as_ptr() as *const c_void;
        let mut b = KernargBlob::new();
        b.push_ptr(p(a.logits));
        b.push_ptr(a.correction_bias.map_or(std::ptr::null(), p));
        b.push_ptr(p(a.topk_idx));
        b.push_ptr(p(a.topk_w));
        b.push_ptr(p(a.counts));
        b.push_ptr(p(a.offsets));
        b.push_ptr(p(a.sorted));
        b.push_ptr(p(a.tiles));
        b.push_ptr(p(a.inverse));
        b.push_i32(ne as i32);
        b.push_i32(tk as i32);
        b.push_f32(a.eps);
        b.push_f32(a.scale);
        b.push_i32(a.m_total_max as i32);
        b.push_i32(a.block_m as i32);
        b.pad_to(16);
        self.launch_blob_recorded(
            INKLING2_FZ_ROUTE_TOPK_OWN,
            [1, 1, 1],
            [1024, 1, 1],
            0,
            b.as_mut_slice(),
            ReplayLaunchBindings::NONE,
        )?;
        let mut b = KernargBlob::new();
        b.push_ptr(p(a.topk_idx));
        b.push_ptr(p(a.x));
        b.push_ptr(p(a.awq_ptrs));
        b.push_ptr(s1);
        b.push_ptr(s2);
        b.push_ptr(res.ptr() as *const c_void);
        b.push_i32(ne as i32);
        b.push_i32(tk as i32);
        b.push_i32(k as i32);
        b.pad_to(16);
        // One (slot, 256-group) task per block of one wave.
        let tasks = u32::try_from(tk * (k / 256))
            .map_err(|_| HipError::new(0, "inkling2_fz_route_row_owned: grid"))?;
        self.launch_blob_recorded(
            INKLING2_FZ_ROUTE_PROD_OWN,
            [tasks, 1, 1],
            [32, 1, 1],
            0,
            b.as_mut_slice(),
            ReplayLaunchBindings::NONE,
        )?;
        Ok(Int8MmqPrepared::from_reservation(res))
    }
}

/// Module of the guarded one-launch owned route row ([`Gpu::inkling2_fz_route_row_owned_fused`]).
pub const INKLING2_FUSE_ROW_ROUTE_FUSED_OWN_MODULE: &str = "inkling2_fuse_row_route_fused_own";

/// Guarded one-launch owned route row (gfx1100 / gfx1201): the incumbent's three phases in one
/// launch, with a wave-uniform expert id and an `id < n_experts` guard before the AWQ-table load.
pub const INKLING2_FZ_ROUTE_ROW_FUSED_OWN: &str = "inkling2_fz_route_row_f32_own_gfx11";

/// HIP source of the guarded fused route row. Same arithmetic and operands as
/// [`INKLING2_FZ_ROUTE_ROW`] (the 14-pointer ABI is identical), restructured so the AWQ-table
/// entry load is certifiable as a sealed-table access: the wave index and the chosen id are
/// `readfirstlane` values, every loop before the table load is unrolled or an `if` (the launcher
/// refuses `n_experts > 1024` and `top_k > 8`; it launches `ceil(top_k * groups / 32)` blocks, see
/// [`fz_route_row_fused_blocks`]), the scatter phase runs after the producer, and the table read
/// sits behind `(unsigned)e < (unsigned)n_experts`. The guard cannot fail for an admitted launch
/// (every selected id is in `[0, n_experts)`); the failing arm writes nothing.
pub const INKLING2_FUSE_ROW_ROUTE_FUSED_OWN_HIP_SRC: &str = concat!(
    "#define HIPFIRE_BLOCK_I8_128_QUANT_NO_STANDALONE 1\n",
    include_str!("../../../kernels/src/block_i8_128_quant.hip"),
    fz_awq_fwht_hip!(),
    r#"

#define FZR_THREADS 1024
#define FZR_WAVES (FZR_THREADS / 32)
#define FZR_MAX_E 1024
#define FZR_MAX_K 8
#define FZR_LOWEST (-3.4028234663852886e38f)  /* -FLT_MAX */

__device__ __forceinline__ void fzr_best(float& v, int& i, float ov, int oi)
{
    if (ov > v || (ov == v && oi < i)) {
        v = ov;
        i = oi;
    }
}

__device__ __forceinline__ void fzr_wave_sync()
{
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}

extern "C" __global__ __launch_bounds__(FZR_THREADS) void inkling2_fz_route_row_f32_own_gfx11(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int* __restrict__ idx_out,
    float* __restrict__ w_out,
    int* __restrict__ counts,
    int* __restrict__ offsets,
    int* __restrict__ sorted_slot,
    int* __restrict__ tile_ids,
    int* __restrict__ inverse_perm,
    const float* __restrict__ x_in,
    const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ signs1,
    const float* __restrict__ signs2,
    block_i8_128* __restrict__ xq,
    int n_experts,
    int top_k,
    float eps,
    float scale,
    int K,
    int m_total_max,
    int block_m)
{
    __shared__ float scores[FZR_MAX_E];
    __shared__ float sel[FZR_MAX_E];
    __shared__ float red_val[FZR_WAVES];
    __shared__ int red_idx[FZR_WAVES];
    __shared__ int chosen_idx[FZR_MAX_K];
    __shared__ float chosen_score[FZR_MAX_K];
    __shared__ float chosen_w[FZR_MAX_K];
    __shared__ float rot[FZR_WAVES][256];

    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;

    // ---- 1. top-k: every expert loop is one iteration (n_experts <= FZR_THREADS) ----
    if (tid < n_experts) {
        const float sg = 1.0f / (1.0f + expf(-logits[tid]));
        scores[tid] = sg;
        sel[tid] = (bias != nullptr) ? (sg + bias[tid]) : sg;
    }
    __syncthreads();
    if (tid < n_experts) {
        const float v = sel[tid];
        sel[tid] = (v >= FZR_LOWEST) ? v : FZR_LOWEST;
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < FZR_MAX_K; ++r) {
        if (r >= top_k) break;
        float best_v = -INFINITY;
        int best_i = 0x7fffffff;
        if (tid < n_experts) {
            const float v = sel[tid];
            if (v > best_v) {
                best_v = v;
                best_i = tid;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(best_v, off, 32);
            const int oi = __shfl_xor(best_i, off, 32);
            fzr_best(best_v, best_i, ov, oi);
        }
        if (lane == 0) {
            red_val[wave] = best_v;
            red_idx[wave] = best_i;
        }
        __syncthreads();
        if (wave == 0) {
            best_v = red_val[lane];
            best_i = red_idx[lane];
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor(best_v, off, 32);
                const int oi = __shfl_xor(best_i, off, 32);
                fzr_best(best_v, best_i, ov, oi);
            }
            if (lane == 0) {
                chosen_idx[r] = best_i;
                chosen_score[r] = scores[best_i];
                sel[best_i] = -INFINITY;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        float sum = 0.0f;
#pragma unroll
        for (int r = 0; r < FZR_MAX_K; ++r) {
            if (r >= top_k) break;
            sum += chosen_score[r];
        }
        const float denom = sum + eps;
#pragma unroll
        for (int r = 0; r < FZR_MAX_K; ++r) {
            if (r >= top_k) break;
            chosen_w[r] = (chosen_score[r] / denom) * scale;
        }
    }
    __syncthreads();
    const int zb = (int)blockIdx.x;
    const int zn = (int)gridDim.x;
    if (zb == 0 && tid < top_k) {
        idx_out[tid] = chosen_idx[tid];
        w_out[tid] = chosen_w[tid];
    }

    // ---- 3. slot producer + A8 sidecar (one task per wave at most) ----
    const int groups = K / 256;
    const int t = wave * zn + zb;
    if (t < top_k * groups) {
        const int s = t / groups;
        const int g = t - s * groups;
        const int e = __builtin_amdgcn_readfirstlane(chosen_idx[s]);
        if ((unsigned)e < (unsigned)n_experts) {
            const float* __restrict__ awq =
                reinterpret_cast<const float*>(scale_ptrs[e]);
            const float* xr = x_in + g * 256 + lane * 8;
            const float xv[8] = {xr[0], xr[1], xr[2], xr[3], xr[4], xr[5], xr[6], xr[7]};
            fz_awq_fwht(xv, awq + g * 256, rot[wave], signs1, signs2, 0, lane);
            fzr_wave_sync();
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const float* src = rot[wave] + b * 128 + lane * 4;
                const float qv[4] = {src[0], src[1], src[2], src[3]};
                quantize_block_i8_128_wave(qv, xq + (size_t)(2 * g + b) * top_k + s, lane);
            }
            fzr_wave_sync();
        }
    }

    // ---- 2. scatter tables (block 0) ----
    if (zb == 0) {
        for (int i = tid; i < m_total_max; i += FZR_THREADS) sorted_slot[i] = -1;
        for (int i = tid; i < m_total_max / block_m; i += FZR_THREADS) tile_ids[i] = -1;
        if (tid < n_experts) {
            int below = 0;
            bool hit = false;
#pragma unroll
            for (int r = 0; r < FZR_MAX_K; ++r) {
                if (r >= top_k) break;
                below += chosen_idx[r] < tid ? 1 : 0;
                hit = hit || chosen_idx[r] == tid;
            }
            offsets[tid] = below * block_m;
            counts[tid] = hit ? block_m : 0;
        }
        if (tid == 0) offsets[n_experts] = top_k * block_m;
        __syncthreads();
        if (tid < top_k) {
            const int e = chosen_idx[tid];
            int rank = 0;
#pragma unroll
            for (int r = 0; r < FZR_MAX_K; ++r) {
                if (r >= top_k) break;
                rank += chosen_idx[r] < e ? 1 : 0;
            }
            sorted_slot[rank * block_m] = tid;
            inverse_perm[tid] = rank * block_m;
            tile_ids[rank] = e;
        }
    }
}
"#
);

/// Lab A/B switch of the owned route-row seam: `HIPFIRE_LAB_INKLING2_ROUTE_ROW_FUSED=1` (default
/// off, read once per process) makes the owned scope's route-row seam launch the guarded fused
/// kernel ([`Gpu::inkling2_fz_route_row_owned_fused`]) instead of the owned pair
/// ([`Gpu::inkling2_fz_route_row_owned`]). Without it the seam is byte-for-byte the pair.
pub fn route_row_fused_selected() -> bool {
    static SELECTED: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        route_row_fused_flag(
            hipfire_config::developer_var("HIPFIRE_LAB_INKLING2_ROUTE_ROW_FUSED")
                .ok()
                .as_deref(),
        )
    });
    *SELECTED
}

fn route_row_fused_flag(v: Option<&str>) -> bool {
    v == Some("1")
}

static ROUTE_ROW_FUSED_LAUNCHES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Launches of [`Gpu::inkling2_fz_route_row_owned_fused`] issued by this process (a planned launch
/// counts when it is collected). Lab receipts read it to prove which arm ran.
pub fn inkling2_route_row_fused_launches() -> u64 {
    ROUTE_ROW_FUSED_LAUNCHES.load(std::sync::atomic::Ordering::Relaxed)
}

/// Grid of [`Gpu::inkling2_fz_route_row_owned_fused`]: one (slot, 256-group) task per wave, 32
/// waves per block. The kernel has no task loop, so a smaller grid silently drops tasks; the plan
/// pins this value.
pub fn fz_route_row_fused_blocks(top_k: usize, k: usize) -> u32 {
    (top_k * (k / 256)).div_ceil(32) as u32
}

impl Gpu {
    /// The cards of the guarded fused route row; each has its own pinned object.
    pub fn inkling2_fz_route_row_owned_fused_arch_admitted(&self) -> bool {
        self.arch_caps.is_gfx1100() || self.arch_caps.is_gfx1201()
    }

    /// Load the guarded fused route-row module the fused receipt-corpus program names, so the hot cache
    /// holds it before the corpus build. Split mode (switch unset): a no-op, nothing changes.
    pub fn inkling2_route_row_modules_for_corpus(&mut self) -> HipResult<()> {
        if !route_row_fused_selected() {
            return Ok(());
        }
        self.ensure_kernel_public(
            INKLING2_FUSE_ROW_ROUTE_FUSED_OWN_MODULE,
            INKLING2_FUSE_ROW_ROUTE_FUSED_OWN_HIP_SRC,
            INKLING2_FZ_ROUTE_ROW_FUSED_OWN,
        )
    }

    /// [`Gpu::inkling2_fz_route_row`]'s operands and A8 sidecar through the guarded one-launch
    /// owned kernel ([`INKLING2_FUSE_ROW_ROUTE_FUSED_OWN_HIP_SRC`]). Every output byte is the
    /// incumbent's. Reserves the sidecar exactly as the incumbent does and returns it prepared.
    pub fn inkling2_fz_route_row_owned_fused(
        &mut self,
        a: &Inkling2FzRouteRow<'_>,
    ) -> HipResult<Int8MmqPrepared> {
        self.bind_thread()?;
        if !self.inkling2_fz_route_row_owned_fused_arch_admitted() {
            return Err(HipError::new(
                0,
                "inkling2_fz_route_row_owned_fused: exact gfx1100 / gfx1201 only",
            ));
        }
        let f32_len = |t: &GpuTensor| t.buf.size() / 4;
        let (ne, tk, k) = (a.n_experts, a.top_k, a.k);
        if ne == 0
            || ne > FZ_ROUTE_MAX_E
            || tk == 0
            || tk > FZ_ROUTE_MAX_K
            || tk > ne
            || k == 0
            || k % 256 != 0
            || a.block_m == 0
            || a.m_total_max < tk * a.block_m
            || a.m_total_max % a.block_m != 0
            || f32_len(a.logits) < ne
            || a.correction_bias.is_some_and(|b| f32_len(b) < ne)
            || f32_len(a.topk_idx) < tk
            || f32_len(a.topk_w) < tk
            || f32_len(a.counts) < ne
            || f32_len(a.offsets) < ne + 1
            || f32_len(a.sorted) < a.m_total_max
            || f32_len(a.tiles) < a.m_total_max / a.block_m
            || f32_len(a.inverse) < tk
            || f32_len(a.x) < k
            || a.awq_ptrs.buf.size() < ne * 8
        {
            return Err(HipError::new(
                0,
                "inkling2_fz_route_row_owned_fused: operand shape",
            ));
        }
        self.ensure_mq_signs()?;
        let (s1, s2) = match (
            self.scratch.mq_signs1.as_ref(),
            self.scratch.mq_signs2.as_ref(),
        ) {
            (Some(x), Some(y)) => (
                x.buf.as_ptr() as *const c_void,
                y.buf.as_ptr() as *const c_void,
            ),
            _ => {
                return Err(HipError::new(
                    0,
                    "inkling2_fz_route_row_owned_fused: no mq signs",
                ))
            }
        };
        let res: Int8MmqReservation = self.reserve_int8_mmq(k, tk)?;
        self.ensure_kernel(
            INKLING2_FUSE_ROW_ROUTE_FUSED_OWN_MODULE,
            INKLING2_FUSE_ROW_ROUTE_FUSED_OWN_HIP_SRC,
            INKLING2_FZ_ROUTE_ROW_FUSED_OWN,
        )?;
        let p = |t: &GpuTensor| t.buf.as_ptr() as *const c_void;
        let mut b = KernargBlob::new();
        b.push_ptr(p(a.logits));
        b.push_ptr(a.correction_bias.map_or(std::ptr::null(), p));
        b.push_ptr(p(a.topk_idx));
        b.push_ptr(p(a.topk_w));
        b.push_ptr(p(a.counts));
        b.push_ptr(p(a.offsets));
        b.push_ptr(p(a.sorted));
        b.push_ptr(p(a.tiles));
        b.push_ptr(p(a.inverse));
        b.push_ptr(p(a.x));
        b.push_ptr(p(a.awq_ptrs));
        b.push_ptr(s1);
        b.push_ptr(s2);
        b.push_ptr(res.ptr() as *const c_void);
        b.push_i32(ne as i32);
        b.push_i32(tk as i32);
        b.push_f32(a.eps);
        b.push_f32(a.scale);
        b.push_i32(k as i32);
        b.push_i32(a.m_total_max as i32);
        b.push_i32(a.block_m as i32);
        b.pad_to(16);
        self.launch_blob_recorded(
            INKLING2_FZ_ROUTE_ROW_FUSED_OWN,
            [fz_route_row_fused_blocks(tk, k), 1, 1],
            [1024, 1, 1],
            0,
            b.as_mut_slice(),
            ReplayLaunchBindings::NONE,
        )?;
        ROUTE_ROW_FUSED_LAUNCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(Int8MmqPrepared::from_reservation(res))
    }
}

#[cfg(test)]
mod fused_grid_tests {
    use super::*;

    /// The lab flag selects the fused launcher only for the exact value `1`.
    #[test]
    fn route_row_fused_flag_is_exactly_one() {
        assert!(!route_row_fused_flag(None));
        assert!(!route_row_fused_flag(Some("")));
        assert!(!route_row_fused_flag(Some("0")));
        assert!(!route_row_fused_flag(Some("on")));
        assert!(route_row_fused_flag(Some("1")));
    }

    /// The kernel has no task loop: `32 * blocks` waves must cover every (slot, group) task over
    /// the parity sweep's shapes (`top_k` 1..=8, K in {256, 512, 2304} and the real widths).
    #[test]
    fn fused_grid_covers_every_task() {
        for tk in 1..=FZ_ROUTE_MAX_K {
            for k in [256usize, 512, 768, 2304, 4096, 7168, 8192] {
                let blocks = fz_route_row_fused_blocks(tk, k) as usize;
                assert!(blocks >= 1, "tk={tk} k={k}");
                assert!(32 * blocks >= tk * (k / 256), "tk={tk} k={k}");
                assert!(
                    32 * (blocks - 1) < tk * (k / 256),
                    "tk={tk} k={k}: not minimal"
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The by-value `FzGemvSegs {a[8], x[8], y[8], m[8]}` + `K` of the incumbent kernel, written the way the
    /// pre-flatten launcher wrote it: the reference the shared image builder must reproduce byte for byte.
    fn legacy_image(
        roots: &[(*const c_void, *const c_void, *const c_void, usize)],
        k: usize,
    ) -> Vec<u8> {
        let mut b = KernargBlob::new();
        for r in roots {
            b.push_ptr(r.0);
        }
        for _ in roots.len()..FZ_GEMV_SEGS {
            b.push_ptr(std::ptr::null());
        }
        for r in roots {
            b.push_ptr(r.1);
        }
        for _ in roots.len()..FZ_GEMV_SEGS {
            b.push_ptr(std::ptr::null());
        }
        for r in roots {
            b.push_ptr(r.2);
        }
        for _ in roots.len()..FZ_GEMV_SEGS {
            b.push_ptr(std::ptr::null());
        }
        for r in roots {
            b.push_i32(r.3 as i32);
        }
        for _ in roots.len()..FZ_GEMV_SEGS {
            b.push_i32(0);
        }
        b.push_i32(k as i32);
        b.pad_to(16);
        b.into_vec()
    }

    fn roots(n: usize) -> Vec<(*const c_void, *const c_void, *const c_void, usize)> {
        let rows = [3072usize, 1024, 1024, 384, 3072, 96, 64, 32];
        (0..n)
            .map(|i| {
                let p = |g: usize| {
                    (0x7000_0000_0000usize + (g * 8 + i) * 0x1000_0000 + 0x40) as *const c_void
                };
                (p(0), p(1), p(2), rows[i])
            })
            .collect()
    }

    /// The image both the incumbent and the flat kernel read: `a` @0, `x` @64, `y` @128, `m` @192, `K` @224,
    /// 240 B padded (the kernel's explicit arguments end at 228); a launch of fewer segments leaves the rest
    /// null / zero.
    #[test]
    fn segs_kernarg_image_is_the_incumbents_abi() {
        for n in 1..=FZ_GEMV_SEGS {
            let r = roots(n);
            let img = fz_gemv_segs_kernarg(&r, 2304);
            let bytes = img.as_bytes();
            assert_eq!(bytes, legacy_image(&r, 2304).as_slice(), "{n} segments");
            assert_eq!(bytes.len(), 240);
            let word = |at: usize| u64::from_ne_bytes(bytes[at..at + 8].try_into().unwrap());
            let int = |at: usize| i32::from_ne_bytes(bytes[at..at + 4].try_into().unwrap());
            for s in 0..FZ_GEMV_SEGS {
                let live = s < n;
                let want = |p: *const c_void| if live { p as u64 } else { 0 };
                let at = |g: usize| g * 64 + s * 8;
                assert_eq!(word(at(0)), r.get(s).map_or(0, |x| want(x.0)));
                assert_eq!(word(at(1)), r.get(s).map_or(0, |x| want(x.1)));
                assert_eq!(word(at(2)), r.get(s).map_or(0, |x| want(x.2)));
                assert_eq!(int(192 + s * 4), r.get(s).map_or(0, |x| x.3 as i32));
            }
            assert_eq!(int(224), 2304);
            assert!(bytes[228..].iter().all(|b| *b == 0));
        }
    }

    /// The flat object is a Halo-only owned object: its module is not the incumbent's, and its symbol is a
    /// different launch (the incumbent keeps the by-value kernel outside an owned scope).
    #[test]
    fn flat_segs_names_are_distinct_from_the_incumbent() {
        assert_ne!(INKLING2_FZ_GEMV_SEGS_FLAT, INKLING2_FZ_GEMV_SEGS);
        assert_ne!(INKLING2_FUSE_ROW_SEGS_FLAT_MODULE, INKLING2_FUSE_ROW_MODULE);
        assert!(INKLING2_FUSE_ROW_SEGS_FLAT_GFX11_HIP_SRC.contains(INKLING2_FZ_GEMV_SEGS_FLAT));
        assert!(!INKLING2_FUSE_ROW_HIP_SRC.contains(INKLING2_FZ_GEMV_SEGS_FLAT));
    }
}
