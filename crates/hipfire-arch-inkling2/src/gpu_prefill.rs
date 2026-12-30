// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Blocked (multi-row) prompt prefill for Inkling-2-Mini (arch 24).
//!
//! [`forward_prefill_gpu`] runs `B` consecutive prompt rows through all 48
//! visits per launch sequence instead of one row at a time
//! ([`crate::gpu_forward::forward_token_gpu`]). Per visit, in the scalar order:
//! AttnRes mixes over the row banks, loop controllers (pass > 0), norms, the
//! dense projections as one GEMM over the block, the four short-conv streams
//! with causal history across rows, clips, sinks, KV write + causal attention,
//! the gate, the output projection and its conv, the residual, the FFN mix,
//! router, top-8 and the routed experts as grouped GEMMs, the combine and the
//! MoE conv. The LM head runs on the rows the caller asks for
//! ([`PrefillLogits`]); the product asks for the final row only.
//!
//! **What is row-exact.** Every row-independent op runs on kernels whose
//! per-row arithmetic equals the singleton decode kernels (mix, controllers,
//! norms, clips, conv, sinks, router F16 WMMA, top-k, SiTU, AWQ producers,
//! combine), so [`PrefillMode::ROW_EXACT`] (per-row GEMV linears, the indexed
//! expert chain and the decode attention per row) reproduces the scalar loop
//! bit for bit, state included. [`PrefillMode::BLOCKED`] changes four named
//! arithmetic sites: the dense linears (weight-only WMMA GEMM, X rounded to
//! F16), the controller (compact F16 weights, widened in register, bitwise the F32 weights'), sink
//! and dynamic-tap projections (hi/lo-F16 WMMA GEMMs, `rdna_compute::inkling2_hilo`), the routed
//! experts (grouped
//! weight-only WMMA) and the attention (blocked causal FA2, hi/lo Q/P, no
//! partition merge). The router stays bitwise (the `mb8` chain per tile).
//! A one-row block (decode, [`forward_decode_gpu`]) commits its key/value
//! first and runs the split-KV FA2 decode attention of the scalar visit: the
//! prefill kernel tiles queries only, so one row would be one tile per head.
//!
//! **KV ring.** A block's keys/values are staged (F16 head planes, or for a Q8
//! load one Q8_0 plane of the block rows written by the shared batched
//! writer) and the attention reads pre-block keys from the cache and in-block
//! keys from the staging planes; the block is committed to the cache only
//! after the attention (a Q8 commit copies stage rows byte for byte, never
//! re-quantizing), so no early query loses a pre-block key to a later row's
//! ring write.
//!
//! **Cursors.** The KV rows and the conv history are written in place as the
//! visits run, but the position tags, the per-visit KV cursors and `seq_pos`
//! are published together, once, after the block succeeded and its head rows
//! are read back ([`Inkling2GpuState::commit_step_rows`]); the block's own
//! rows are staged in the gather maps, not read from the tags. A block that
//! fails after its first visit therefore moves no cursor, joins the device and
//! latches the state `NeedsReset` (`DecodeHealth`): no retry on a prefix the
//! failed step may have modified, a session reset re-admits it. The scalar
//! decode ([`crate::gpu_forward::forward_token_gpu`]) is transactional the same
//! way, and so is the frozen decode ([`crate::decode_step::finish_decode_step`]).
//!
//! **Routes.** Stage 1 executes the F16 dense route and the grouped
//! weight-only experts; [`PrefillRoutes`] names the activation tier of each
//! site. Typed-XTS loads on gfx1201, gfx1100 and gfx1151; anything else keeps the scalar loop.

use crate::arch_model::Inkling2Bundle;
use crate::config::Inkling2Config;
use crate::decode_replay::latch_after_stage_failure;
use crate::dspark_body::{TAP_ROW, TAP_VISITS};
use crate::gpu::{
    swa_gather_map, swa_slot, swa_window_len, Inkling2Controller, Inkling2GpuLayer,
    Inkling2GpuState, Inkling2GpuWeights, Inkling2KvCodec, INKLING2_CONV_WIDTH,
    INKLING2_Q8_ROW_BYTES,
};
use crate::gpu_forward::{ensure_kernels, fa2_decode, launch_attn, write_q8_row};
use hip_bridge::KernargBlob;
use hipfire_dispatch::context::DispatchCtx;
use hipfire_dispatch::families::gemm::{GemmFamily, GemmParams};
use hipfire_dispatch::families::gemv::WeightRef;
use hipfire_dispatch::families::moe::{grouped_moe_m_total_bound, MOE_GROUPED_BLOCK_M};
use hipfire_dispatch::pipeline::{
    grouped_mq4l_gemm_prepared, grouped_mq4l_gemm_tier, grouped_qt44_gemm_prepared,
    grouped_qt44_gemm_tier, mq4l_grouped_tier_admitted, run_uniform_moe_down_expanded,
    GroupedMq4lTables, GroupedQt44Tables, PrefillActTier,
};
use hipfire_dispatch::types::KernelKey;
use hipfire_runtime::llama::{weight_gemm, weight_gemv, weight_gemv_prerotated, WeightTensor};
use rdna_compute::ffn_activation::{
    CombineOrder, FfnActivation, FfnActivationGrouped, FfnActivationGroupedI8, FfnActivationRows,
    FfnAwq, MoeCombine, MoeRouterTopK, RouterKind,
};
use rdna_compute::inkling2_attention::{
    inkling2_attn_fa2_long_splits, inkling2_attn_fa2_splits, Fa2Bias, Inkling2Fa2DecodePos,
};
use rdna_compute::inkling2_attention_prefill::{Inkling2PrefillAttn, INKLING2_ATTN_PREFILL_REL};
use rdna_compute::inkling2_fuse::{FzRow, FzTarget, Inkling2FzMixNormRot};
use rdna_compute::inkling2_fuse_post::{FzKv16, Inkling2DecodeAddr, Inkling2FzAttnPost};
use rdna_compute::inkling2_fuse_q8::fz_q8_bytes;
use rdna_compute::inkling2_fuse_row::{FzGemvSeg, Inkling2FzRouteRow, FZ_ROUTE_MAX_K};
use rdna_compute::inkling2_hilo::{Inkling2HiloBlend, Inkling2HiloGemm};
use rdna_compute::{DType, Gpu, GpuTensor, Int8MmqPrepared};
use std::ffi::c_void;
use std::sync::{Arc, LazyLock};

mod window;
mod window_frozen;
mod window_plan;
pub(crate) use window::{forward_window_lanes, WindowLane};
pub use window::{
    forward_window_rows, forward_window_rows_traced, raw8_admission, raw8_stream_offset_bytes,
    window_argmax_strided, WindowDense, WindowHead, WindowHeadBuf, WindowJournal, WindowSites,
    RAW8_ROWS,
};
#[doc(hidden)]
pub use window::{head_faults, WINDOW_KERNELS_SRC};
pub use window_frozen::{
    enqueue_window_body, plan_window8, plant_head_decoys, stage_window8, window_picks_postlude,
    WindowArena8, WindowPlan8, WindowPlanError,
};
pub use window_plan::{
    admit_window8, window_end_spans, window_sites_bits, window_visit_split_cap, WindowAdmission,
    WindowBucket, WindowBuckets, WindowInput8, WindowKeyParts, WindowLayout, WindowRecipe,
    WindowRefusal, IO_ROWS_OFFSET, WINDOW_ABI_REV, WINDOW_BUCKET_CUTS, WINDOW_ROWS,
};

/// Renormalization epsilon of the sigmoid + bias router.
const INKLING2_ROUTE_EPS: f32 = 1e-20;

// ---------------------------------------------------------------------------
// Dedicated HIP (row-batched twins of the singleton kernels)
// ---------------------------------------------------------------------------

const INKLING2_PF_MODULE: &str = "inkling2_gpu_prefill";

const INKLING2_PF_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

// `gemv_f32` (y = A x, A [M, K] F32) for up to 8 activation rows per block:
// block (m, row group); every row keeps the singleton lane-strided K loop and
// shared-memory tree of blockDim = min(256, K), so each y is bitwise the
// singleton's. A is read once per 8 rows.
#define PF_GR 8
extern "C" __global__ void ink_pf_gemv_f32_rows(
    const float* __restrict__ A,
    const float* __restrict__ x, int x_ld,
    float* __restrict__ y, int y_ld,
    int M, int K, int rows)
{
    extern __shared__ float sdata[];
    const int m = blockIdx.x;
    const int r0 = blockIdx.y * PF_GR;
    const int t = threadIdx.x;
    const int bs = blockDim.x;
    if (m >= M) return;
    float sum[PF_GR];
#pragma unroll
    for (int rr = 0; rr < PF_GR; ++rr) sum[rr] = 0.0f;
    for (int k = t; k < K; k += bs) {
        const float a = A[m * K + k];
#pragma unroll
        for (int rr = 0; rr < PF_GR; ++rr) {
            if (r0 + rr < rows) sum[rr] += a * x[(size_t)(r0 + rr) * x_ld + k];
        }
    }
#pragma unroll
    for (int rr = 0; rr < PF_GR; ++rr) sdata[rr * bs + t] = sum[rr];
    __syncthreads();
    for (int s = bs / 2; s > 0; s >>= 1) {
        if (t < s) {
#pragma unroll
            for (int rr = 0; rr < PF_GR; ++rr) sdata[rr * bs + t] += sdata[rr * bs + t + s];
        }
        __syncthreads();
    }
    if (t < PF_GR && r0 + t < rows) y[(size_t)(r0 + t) * y_ld + m] = sdata[t * bs];
}

// `ink_pf_gemv_f32_rows` over the compact F16 controller weights: the weight is read as a half and
// widened in register (`(float)h` is exact), the same lane-strided K loop and shared-memory tree, so
// each y is bitwise the F32 kernel's over the widened weights.
extern "C" __global__ void ink_pf_gemv_h16w_rows(
    const _Float16* __restrict__ A,
    const float* __restrict__ x, int x_ld,
    float* __restrict__ y, int y_ld,
    int M, int K, int rows)
{
    extern __shared__ float sdata[];
    const int m = blockIdx.x;
    const int r0 = blockIdx.y * PF_GR;
    const int t = threadIdx.x;
    const int bs = blockDim.x;
    if (m >= M) return;
    float sum[PF_GR];
#pragma unroll
    for (int rr = 0; rr < PF_GR; ++rr) sum[rr] = 0.0f;
    for (int k = t; k < K; k += bs) {
        const float a = (float)A[m * K + k];
#pragma unroll
        for (int rr = 0; rr < PF_GR; ++rr) {
            if (r0 + rr < rows) sum[rr] += a * x[(size_t)(r0 + rr) * x_ld + k];
        }
    }
#pragma unroll
    for (int rr = 0; rr < PF_GR; ++rr) sdata[rr * bs + t] = sum[rr];
    __syncthreads();
    for (int s = bs / 2; s > 0; s >>= 1) {
        if (t < s) {
#pragma unroll
            for (int rr = 0; rr < PF_GR; ++rr) sdata[rr * bs + t] += sdata[rr * bs + t + s];
        }
        __syncthreads();
    }
    if (t < PF_GR && r0 + t < rows) y[(size_t)(r0 + t) * y_ld + m] = sdata[t * bs];
}

// Commit staged rows [first_row, rows) to the cache ring (slot = pos % ring).
struct Planes8 { unsigned short* p[8]; };
extern "C" __global__ void ink_pf_kv_commit_f16(
    const unsigned short* __restrict__ ks, const unsigned short* __restrict__ vs,
    Planes8 kc, Planes8 vc,
    int rows, int first_row, int pos0, int ring_rows)
{
    const int idx = (int)(blockIdx.x * 256 + threadIdx.x);
    if (idx >= (rows - first_row) * 1024) return;
    const int r = first_row + (idx >> 10);
    const int h = (idx >> 7) & 7;
    const int d = idx & 127;
    const size_t src = ((size_t)h * rows + r) * 128 + d;
    const size_t dst = (size_t)((pos0 + r) % ring_rows) * 128 + d;
    kc.p[h][dst] = ks[src];
    vc.p[h][dst] = vs[src];
}

struct Planes8Bytes { unsigned char* p[8]; };
// Byte-exact commit of staged rows `[first_row, rows)` to the cache ring
// (slot = `(pos0 + r) % ring`), K and V, all 8 head planes, for any packed
// row width (Q8_0's 136 B, HFQ4-G128's 72 B, fwht4/lloyd4's 68 B): the copy
// never interprets the record bytes.
__device__ __forceinline__ void ink_pf_kv_commit_packed_impl(
    const unsigned char* __restrict__ ks, const unsigned char* __restrict__ vs,
    Planes8Bytes kc, Planes8Bytes vc,
    int idx, int rows, int first_row, int pos0, int ring_rows, int row_bytes)
{
    const int plane_bytes = 8 * row_bytes;
    if (idx >= (rows - first_row) * plane_bytes) return;
    const int r = first_row + idx / plane_bytes;
    const int rem = idx - (r - first_row) * plane_bytes;
    const int h = rem / row_bytes;
    const int b = rem - h * row_bytes;
    const size_t src = ((size_t)h * rows + r) * row_bytes + b;
    const size_t dst = (size_t)((pos0 + r) % ring_rows) * row_bytes + b;
    kc.p[h][dst] = ks[src];
    vc.p[h][dst] = vs[src];
}
extern "C" __global__ void ink_pf_kv_commit_packed(
    const unsigned char* __restrict__ ks, const unsigned char* __restrict__ vs,
    Planes8Bytes kc, Planes8Bytes vc,
    int rows, int first_row, int pos0, int ring_rows, int row_bytes)
{
    ink_pf_kv_commit_packed_impl(ks, vs, kc, vc,
        (int)(blockIdx.x * 256 + threadIdx.x),
        rows, first_row, pos0, ring_rows, row_bytes);
}
// Alias of the packed commit kept for the Q8 callers.
extern "C" __global__ void ink_pf_kv_commit_q8(
    const unsigned char* __restrict__ ks, const unsigned char* __restrict__ vs,
    Planes8Bytes kc, Planes8Bytes vc,
    int rows, int first_row, int pos0, int ring_rows, int row_bytes)
{
    ink_pf_kv_commit_packed_impl(ks, vs, kc, vc,
        (int)(blockIdx.x * 256 + threadIdx.x),
        rows, first_row, pos0, ring_rows, row_bytes);
}

// `rotate_x_mq_awq_topk` over `slots` (token, rank) rows: row s reads token
// row s / top_k of x_in and expert ids[s]. Same arithmetic per row.
extern "C" __launch_bounds__(32, 16)
__global__ void ink_pf_rotate_awq_slots(
    const float* __restrict__ x_in,
    float* __restrict__ x_out,
    const unsigned long long* __restrict__ scale_ptrs,
    const int* __restrict__ expert_ids,
    const float* __restrict__ signs1,
    const float* __restrict__ signs2,
    int K, int n_exp, int top_k)
{
    const int tid = threadIdx.x;
    const int groups_total = K / 256;
    if (groups_total <= 0) return;
    const unsigned bx = blockIdx.x;
    const int slot = (int)(bx / (unsigned)groups_total);
    const int group = (int)(bx - (unsigned)slot * (unsigned)groups_total);
    const int expert_id = expert_ids[slot];
    const float* __restrict__ xr = x_in + (long long)(slot / top_k) * K;
    float* x_out_b = x_out + (long long)slot * K;
    const int d0 = tid * 8;
    const int base = group * 256 + d0;
    if (expert_id < 0 || expert_id >= n_exp) {
#pragma unroll
        for (int e = 0; e < 8; ++e) x_out_b[base + e] = 0.0f;
        return;
    }
    const float* __restrict__ awq_scale =
        reinterpret_cast<const float*>(scale_ptrs[expert_id]);
    float v0 = (xr[base    ] / awq_scale[base    ]) * signs1[d0    ];
    float v1 = (xr[base + 1] / awq_scale[base + 1]) * signs1[d0 + 1];
    float v2 = (xr[base + 2] / awq_scale[base + 2]) * signs1[d0 + 2];
    float v3 = (xr[base + 3] / awq_scale[base + 3]) * signs1[d0 + 3];
    float v4 = (xr[base + 4] / awq_scale[base + 4]) * signs1[d0 + 4];
    float v5 = (xr[base + 5] / awq_scale[base + 5]) * signs1[d0 + 5];
    float v6 = (xr[base + 6] / awq_scale[base + 6]) * signs1[d0 + 6];
    float v7 = (xr[base + 7] / awq_scale[base + 7]) * signs1[d0 + 7];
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
    x_out_b[base    ] = v0 * s * signs2[d0    ];
    x_out_b[base + 1] = v1 * s * signs2[d0 + 1];
    x_out_b[base + 2] = v2 * s * signs2[d0 + 2];
    x_out_b[base + 3] = v3 * s * signs2[d0 + 3];
    x_out_b[base + 4] = v4 * s * signs2[d0 + 4];
    x_out_b[base + 5] = v5 * s * signs2[d0 + 5];
    x_out_b[base + 6] = v6 * s * signs2[d0 + 6];
    x_out_b[base + 7] = v7 * s * signs2[d0 + 7];
}

// `ink_pf_rotate_awq_slots` fused with `quantize_int8_mmq_ds128`: the producer's
// final f32 values (lane tid owns 8p..8p+7 of the 256-group, p = tid) never leave
// registers. Lanes 0-15 form 128-block 2*group, lanes 16-31 block 2*group+1.
// Sidecar: block_i8_128 record (2*group + half) * n_slots + slot, byte-identical
// to the standalone quantizer's [K/128, rows] layout (d, s, qs in nibble-pair
// order: dword 2j = {q0,q2,q4,q6}, dword 2j+1 = {q1,q3,q5,q7}).
struct block_i8_128 {
    float d;
    int s;
    signed char qs[128];
};
extern "C" __launch_bounds__(32, 16)
__global__ void ink_pf_rotate_awq_slots_i8(
    const float* __restrict__ x_in,
    block_i8_128* __restrict__ y,
    const unsigned long long* __restrict__ scale_ptrs,
    const int* __restrict__ expert_ids,
    const float* __restrict__ signs1,
    const float* __restrict__ signs2,
    int K, int n_exp, int top_k, int n_slots)
{
    const int tid = threadIdx.x;
    const int groups_total = K / 256;
    if (groups_total <= 0) return;
    const unsigned bx = blockIdx.x;
    const int slot = (int)(bx / (unsigned)groups_total);
    const int group = (int)(bx - (unsigned)slot * (unsigned)groups_total);
    const int expert_id = expert_ids[slot];
    const float* __restrict__ xr = x_in + (long long)(slot / top_k) * K;
    const int d0 = tid * 8;
    const int base = group * 256 + d0;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f, v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
    // expert_id is wave-uniform; an invalid id leaves the zero row (zero block: d = 0, q = 0).
    if (expert_id >= 0 && expert_id < n_exp) {
        const float* __restrict__ awq_scale =
            reinterpret_cast<const float*>(scale_ptrs[expert_id]);
        v0 = (xr[base    ] / awq_scale[base    ]) * signs1[d0    ];
        v1 = (xr[base + 1] / awq_scale[base + 1]) * signs1[d0 + 1];
        v2 = (xr[base + 2] / awq_scale[base + 2]) * signs1[d0 + 2];
        v3 = (xr[base + 3] / awq_scale[base + 3]) * signs1[d0 + 3];
        v4 = (xr[base + 4] / awq_scale[base + 4]) * signs1[d0 + 4];
        v5 = (xr[base + 5] / awq_scale[base + 5]) * signs1[d0 + 5];
        v6 = (xr[base + 6] / awq_scale[base + 6]) * signs1[d0 + 6];
        v7 = (xr[base + 7] / awq_scale[base + 7]) * signs1[d0 + 7];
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
    }
    // block_i8_128 quantizer (block_i8_128_quant.hip contract): amax over the 16-lane
    // half (max is order-free), d = RN(amax/127), q = clamp(rintf(RN(x/d)), +-127).
    const float x[8] = {v0, v1, v2, v3, v4, v5, v6, v7};
    float amax = fmaxf(fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3]))),
                       fmaxf(fmaxf(fabsf(x[4]), fabsf(x[5])), fmaxf(fabsf(x[6]), fabsf(x[7]))));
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
        const float qf = zero ? 0.0f : fminf(fmaxf(rintf(__fdiv_rn(x[e], d)), -127.0f), 127.0f);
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
    block_i8_128* out = y + (long long)(2 * group + (tid >> 4)) * n_slots + slot;
    const int j = tid & 15;
    reinterpret_cast<uint2*>(out->qs)[j] = make_uint2(lo, hi);
    if (j == 0) {
        *reinterpret_cast<uint2*>(out) = make_uint2(__float_as_uint(d), (unsigned)sq);
    }
}

// `ink_pf_rotate_awq_slots` without the AWQ divide: per-slot FWHT256 rotation
// for Lloyd (qt52) experts, whose weights are stored FWHT-rotated with no
// per-column scale. Same grid math and the same bitwise rotation as the AWQ
// producer's (the divide is the only arithmetic difference), so rows are
// bitwise the scalar loop's `rotate_x_mq` rows. Invalid expert ids zero the
// row, as in the AWQ producer.
extern "C" __launch_bounds__(32, 16)
__global__ void ink_pf_rotate_lloyd_slots(
    const float* __restrict__ x_in,
    float* __restrict__ x_out,
    const int* __restrict__ expert_ids,
    const float* __restrict__ signs1,
    const float* __restrict__ signs2,
    int K, int n_exp, int top_k)
{
    const int tid = threadIdx.x;
    const int groups_total = K / 256;
    if (groups_total <= 0) return;
    const unsigned bx = blockIdx.x;
    const int slot = (int)(bx / (unsigned)groups_total);
    const int group = (int)(bx - (unsigned)slot * (unsigned)groups_total);
    const int expert_id = expert_ids[slot];
    const float* __restrict__ xr = x_in + (long long)(slot / top_k) * K;
    float* x_out_b = x_out + (long long)slot * K;
    const int d0 = tid * 8;
    const int base = group * 256 + d0;
    if (expert_id < 0 || expert_id >= n_exp) {
#pragma unroll
        for (int e = 0; e < 8; ++e) x_out_b[base + e] = 0.0f;
        return;
    }
    float v0 = xr[base    ] * signs1[d0    ];
    float v1 = xr[base + 1] * signs1[d0 + 1];
    float v2 = xr[base + 2] * signs1[d0 + 2];
    float v3 = xr[base + 3] * signs1[d0 + 3];
    float v4 = xr[base + 4] * signs1[d0 + 4];
    float v5 = xr[base + 5] * signs1[d0 + 5];
    float v6 = xr[base + 6] * signs1[d0 + 6];
    float v7 = xr[base + 7] * signs1[d0 + 7];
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
    x_out_b[base    ] = v0 * s * signs2[d0    ];
    x_out_b[base + 1] = v1 * s * signs2[d0 + 1];
    x_out_b[base + 2] = v2 * s * signs2[d0 + 2];
    x_out_b[base + 3] = v3 * s * signs2[d0 + 3];
    x_out_b[base + 4] = v4 * s * signs2[d0 + 4];
    x_out_b[base + 5] = v5 * s * signs2[d0 + 5];
    x_out_b[base + 6] = v6 * s * signs2[d0 + 6];
    x_out_b[base + 7] = v7 * s * signs2[d0 + 7];
}

// `ink_pf_rotate_awq_slots_i8` without the AWQ divide: per-slot FWHT256
// rotation for Lloyd (qt52) experts, fused with `quantize_int8_mmq_ds128`.
// The producer's final f32 values never leave registers; the sidecar layout
// is byte-identical to the AWQ twin's (block_i8_128 record
// (2*group + half) * n_slots + slot). Invalid expert ids zero the row, as in
// the AWQ producer.
extern "C" __launch_bounds__(32, 16)
__global__ void ink_pf_rotate_lloyd_slots_i8(
    const float* __restrict__ x_in,
    block_i8_128* __restrict__ y,
    const int* __restrict__ expert_ids,
    const float* __restrict__ signs1,
    const float* __restrict__ signs2,
    int K, int n_exp, int top_k, int n_slots)
{
    const int tid = threadIdx.x;
    const int groups_total = K / 256;
    if (groups_total <= 0) return;
    const unsigned bx = blockIdx.x;
    const int slot = (int)(bx / (unsigned)groups_total);
    const int group = (int)(bx - (unsigned)slot * (unsigned)groups_total);
    const int expert_id = expert_ids[slot];
    const float* __restrict__ xr = x_in + (long long)(slot / top_k) * K;
    const int d0 = tid * 8;
    const int base = group * 256 + d0;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f, v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
    // expert_id is wave-uniform; an invalid id leaves the zero row (zero block: d = 0, q = 0).
    // Lloyd weights carry no AWQ sidecar: the slot row is its token's FWHT256 row, bitwise the
    // scalar loop's `rotate_x_mq` rows.
    if (expert_id >= 0 && expert_id < n_exp) {
        v0 = xr[base    ] * signs1[d0    ];
        v1 = xr[base + 1] * signs1[d0 + 1];
        v2 = xr[base + 2] * signs1[d0 + 2];
        v3 = xr[base + 3] * signs1[d0 + 3];
        v4 = xr[base + 4] * signs1[d0 + 4];
        v5 = xr[base + 5] * signs1[d0 + 5];
        v6 = xr[base + 6] * signs1[d0 + 6];
        v7 = xr[base + 7] * signs1[d0 + 7];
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
    }
    // block_i8_128 quantizer (block_i8_128_quant.hip contract): amax over the 16-lane
    // half (max is order-free), d = RN(amax/127), q = clamp(rintf(RN(x/d)), +-127).
    const float x[8] = {v0, v1, v2, v3, v4, v5, v6, v7};
    float amax = fmaxf(fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3]))),
                       fmaxf(fmaxf(fabsf(x[4]), fabsf(x[5])), fmaxf(fabsf(x[6]), fabsf(x[7]))));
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
        const float qf = zero ? 0.0f : fminf(fmaxf(rintf(__fdiv_rn(x[e], d)), -127.0f), 127.0f);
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
    block_i8_128* out = y + (long long)(2 * group + (tid >> 4)) * n_slots + slot;
    const int j = tid & 15;
    reinterpret_cast<uint2*>(out->qs)[j] = make_uint2(lo, hi);
    if (j == 0) {
        *reinterpret_cast<uint2*>(out) = make_uint2(__float_as_uint(d), (unsigned)sq);
    }
}
"#;

const PF_SYMBOLS: [&str; 8] = [
    "ink_pf_gemv_f32_rows",
    "ink_pf_gemv_h16w_rows",
    "ink_pf_kv_commit_f16",
    "ink_pf_kv_commit_packed",
    "ink_pf_rotate_awq_slots",
    "ink_pf_rotate_awq_slots_i8",
    "ink_pf_rotate_lloyd_slots",
    "ink_pf_rotate_lloyd_slots_i8",
];

/// Prefill expert producers v2 (`kernels/src/inkling2_prefill_producers_gfx1201.hip`): gfx1201 twins of the gate/up producer
/// (`ink_pf_rotate_awq_slots_i8`) and of the grouped SiTU down producer
/// (`ffn_situ_grouped_rotate_i8_gfx1201`), byte-identical to them.
const INKLING2_PF_V2_MODULE: &str = "inkling2_gpu_prefill_producers";
const INKLING2_PF_V2_HIP_SRC: &str = rdna_compute::kernels::INKLING2_PREFILL_PRODUCERS_GFX1201_SRC;
const PF_V2_GU_SYMBOL: &str = "ink_pf_rotate_awq_sorted_i8_v2";
const PF_V2_DN_SYMBOL: &str = "ink_pf_situ_down_i8_v2";

/// `HIPFIRE_INK_PF_GU_V2` (developer, default on): blocked A8 gfx1201 prefill runs the v2 (expert-sorted) gate/up producer.
/// `=0` keeps `ink_pf_rotate_awq_slots_i8`.
static PRODUCER_GU_V2: LazyLock<bool> =
    LazyLock::new(|| hipfire_config::developer_bool("HIPFIRE_INK_PF_GU_V2", true));
/// `HIPFIRE_INK_PF_DN_V2` (developer, default on): blocked A8 gfx1201 prefill runs the v2 SiTU down producer
/// when the down shape admits it. `=0` keeps `ffn_situ_grouped_rotate_i8_gfx1201`.
static PRODUCER_DN_V2: LazyLock<bool> =
    LazyLock::new(|| hipfire_config::developer_bool("HIPFIRE_INK_PF_DN_V2", true));

fn pf_v2_enabled(gpu: &Gpu) -> bool {
    gpu.arch_caps.is_gfx1201() && (*PRODUCER_GU_V2 || *PRODUCER_DN_V2)
}

/// Whether this launch's grouped A8 SiTU down producer is the v2 twin [`PF_V2_DN_SYMBOL`]: the one predicate
/// the launch follows ([`situ_down_v2_for`] under this process's `HIPFIRE_INK_PF_DN_V2` and the thread's owned
/// substitution scope).
pub fn situ_down_v2(gpu: &Gpu, cfg: &crate::config::Inkling2Config) -> bool {
    situ_down_v2_for(
        gpu.arch_caps.is_gfx1201(),
        *PRODUCER_DN_V2,
        rdna_compute::owned_subst::scope_active(),
        cfg,
    )
}

/// [`situ_down_v2`] with its inputs explicit. Inside the owned decode scope (`owned_scope`) the producer is
/// always the grouped `ffn_situ_grouped_rotate_i8_gfx1201` (byte-identical output): railgun certifies it and
/// not the v2 twin, whose pointer-table reads are base-memory-derived, so the owned program, its census and
/// its corpus program name the grouped node whatever the switch. Elsewhere (prefill, retained and eager
/// decode) the v2 twin runs when the switch is on, the arch is exact gfx1201 and the down shape admits it
/// (last group half padding 1152 -> 1280, F32 betas the kernel's multiply-by-reciprocal / IEEE-divide pair
/// covers).
pub fn situ_down_v2_for(
    gfx1201: bool,
    switch: bool,
    owned_scope: bool,
    cfg: &crate::config::Inkling2Config,
) -> bool {
    let (inter, phys) = crate::weights::xts_down_dims(cfg);
    gfx1201
        && switch
        && !owned_scope
        && inter % 256 == 128
        && phys == inter + 128
        && MOE_GROUPED_BLOCK_M % 2 == 0
        && cfg.situ_beta.is_finite()
        && cfg.situ_beta != 0.0
        && cfg.situ_linear_beta.is_finite()
        && cfg.situ_linear_beta != 0.0
}

pub(crate) fn ensure_pf_kernels(gpu: &mut Gpu) -> Result<(), String> {
    for sym in PF_SYMBOLS {
        gpu.ensure_kernel_public(INKLING2_PF_MODULE, INKLING2_PF_HIP_SRC, sym)
            .map_err(|e| format!("inkling2 prefill: kernel {sym}: {e:?}"))?;
    }
    if pf_v2_enabled(gpu) {
        for sym in [PF_V2_GU_SYMBOL, PF_V2_DN_SYMBOL] {
            gpu.ensure_kernel_public(INKLING2_PF_V2_MODULE, INKLING2_PF_V2_HIP_SRC, sym)
                .map_err(|e| format!("inkling2 prefill: kernel {sym}: {e:?}"))?;
        }
    }
    Ok(())
}

fn launch(
    gpu: &mut Gpu,
    sym: &str,
    grid: [u32; 3],
    block: [u32; 3],
    shared: u32,
    mut blob: KernargBlob,
) -> Result<(), String> {
    blob.pad_to(16);
    gpu.launch_blob_recorded(
        sym,
        grid,
        block,
        shared,
        blob.as_mut_slice(),
        rdna_compute::ReplayLaunchBindings::NONE,
    )
    .map_err(|e| format!("inkling2 prefill: {sym}: {e:?}"))
}

fn hip<T>(r: Result<T, hip_bridge::HipError>, what: &str) -> Result<T, String> {
    r.map_err(|e| format!("inkling2 prefill: {what}: {e:?}"))
}

fn ptr(t: &GpuTensor) -> *const c_void {
    t.buf.as_ptr() as *const c_void
}

fn grid_u32(n: usize, what: &str) -> Result<u32, String> {
    u32::try_from(n).map_err(|_| format!("inkling2 prefill: {what} grid {n} exceeds u32"))
}

// ---------------------------------------------------------------------------
// Public contract
// ---------------------------------------------------------------------------

/// Prefill block rungs (rows per launch sequence through the 48 visits),
/// widest first. A load takes the widest rung its VRAM budget admits
/// ([`PrefillBlockPlan::choose`]); 512 is the floor.
pub const PREFILL_BLOCK_RUNGS: [usize; 3] = [2048, 1024, 512];

/// Free VRAM a load keeps beyond the chosen rung's scratch and working set:
/// decode transients, kernel/JIT state and allocator slack (the Qwen widened
/// prefill's admission margin).
pub const PREFILL_VRAM_HEADROOM_BYTES: u64 = 1 << 30;

/// Pooled transient working set of the blocked prefill: what the first prefill
/// leaves allocated beyond the [`PrefillScratch`]. The per-row part is the
/// block's residual streams (the running state, the AttnRes blocks and the
/// loop's saved copies) plus one visit's arena (attention, controller, router
/// and expert-producer rows); every such buffer is at most 64 MiB at 2048
/// rows, so the pool parks it and it stays resident between prompts. The fixed
/// part is row-independent (kernel modules a prefill loads, routing tables,
/// the head). Measured as the device-free drop over warm-up + 1 rep from a
/// drained pool (`inkling_kld bench`, `prefill_pool_bytes`; artifact C,
/// gfx1201, InkBlockPolicy j11511): 308 / 512 / 919 MB at 512 / 1024 / 2048
/// rows, the same 919 MB at pp8192 (context-independent), i.e. ~104 MB plus
/// 43.2 `[rows, n_embd]` F32 streams. The two constants below bound it with
/// 13-17% margin at every rung.
pub const PREFILL_WORKING_SET_FIXED_BYTES: u64 = 128 << 20;
/// Per-row part of the working set, in `[rows, n_embd]` F32 streams
/// ([`PREFILL_WORKING_SET_FIXED_BYTES`]).
pub const PREFILL_WORKING_SET_STREAMS: usize = 48;

/// The block size a load runs its blocked prefill at, and the VRAM accounting
/// behind the choice (printed in the load summary).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillBlockPlan {
    /// The chosen rung.
    pub rows: usize,
    /// Persistent scratch at `rows` ([`PrefillScratch::bytes_for`]).
    pub scratch_bytes: u64,
    /// Pooled working set at `rows` ([`prefill_working_set_bytes`]).
    pub working_set_bytes: u64,
    /// Device-free bytes the choice was made against (weights, KV and conv
    /// already resident; parked pool buffers count as free). `None` when the
    /// device could not report it.
    pub budget_bytes: Option<u64>,
    /// Widest rung the budget refused, if any (logged as a fallback).
    pub refused: Option<usize>,
}

/// Pooled working-set bytes of a `rows`-row block:
/// [`PREFILL_WORKING_SET_FIXED_BYTES`] plus [`PREFILL_WORKING_SET_STREAMS`]
/// streams of `[rows, n_embd]` F32.
pub fn prefill_working_set_bytes(cfg: &Inkling2Config, rows: usize) -> u64 {
    PREFILL_WORKING_SET_FIXED_BYTES + (PREFILL_WORKING_SET_STREAMS * rows * cfg.n_embd * 4) as u64
}

impl PrefillBlockPlan {
    /// Device bytes a rung needs on top of what is resident: its scratch, its
    /// working set and [`PREFILL_VRAM_HEADROOM_BYTES`].
    pub fn need_bytes(cfg: &Inkling2Config, rows: usize) -> u64 {
        PrefillScratch::bytes_for(cfg, rows)
            + prefill_working_set_bytes(cfg, rows)
            + PREFILL_VRAM_HEADROOM_BYTES
    }

    /// The widest of [`PREFILL_BLOCK_RUNGS`] whose [`Self::need_bytes`] fits
    /// `budget`. With no reading, or when not even the floor fits, the floor
    /// (512): its scratch allocation then decides the load as before.
    pub fn choose(cfg: &Inkling2Config, budget: Option<u64>) -> Self {
        let floor = PREFILL_BLOCK_RUNGS[PREFILL_BLOCK_RUNGS.len() - 1];
        let rows = budget
            .and_then(|b| {
                PREFILL_BLOCK_RUNGS
                    .iter()
                    .copied()
                    .find(|&r| Self::need_bytes(cfg, r) <= b)
            })
            .unwrap_or(floor);
        Self {
            rows,
            scratch_bytes: PrefillScratch::bytes_for(cfg, rows),
            working_set_bytes: prefill_working_set_bytes(cfg, rows),
            budget_bytes: budget,
            refused: (rows != PREFILL_BLOCK_RUNGS[0]).then_some(PREFILL_BLOCK_RUNGS[0]),
        }
    }

    /// The load-failure reason when a known budget admits no rung, not even
    /// the floor: the blocked prefill could not run its working set after the
    /// load. `None` when the floor fits or the device reported no free memory
    /// (the floor's scratch allocation then decides, see [`Self::choose`]).
    pub fn unfit(&self, cfg: &Inkling2Config) -> Option<String> {
        let budget = self.budget_bytes?;
        let need = Self::need_bytes(cfg, self.rows);
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        (need > budget).then(|| {
            format!(
                "inkling2 prefill: the {}-row floor needs {:.3} GiB (scratch {:.3} + working set {:.3} \
                 + headroom {:.3}), {:.3} GiB free after the load: no blocked-prefill rung fits; \
                 load refused (lower max_seq or free VRAM)",
                self.rows,
                gib(need),
                gib(self.scratch_bytes),
                gib(self.working_set_bytes),
                gib(PREFILL_VRAM_HEADROOM_BYTES),
                gib(budget)
            )
        })
    }

    /// One log line for a load that did not get the widest rung.
    pub fn fallback_line(&self, cfg: &Inkling2Config) -> Option<String> {
        let widest = self.refused?;
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        Some(match self.budget_bytes {
            Some(b) => format!(
                "inkling2 prefill: {widest}-row blocks need {:.3} GiB (scratch {:.3} + working set {:.3} \
                 + headroom {:.3}), {:.3} GiB free after the load: falling back to {}-row blocks",
                gib(Self::need_bytes(cfg, widest)),
                gib(PrefillScratch::bytes_for(cfg, widest)),
                gib(prefill_working_set_bytes(cfg, widest)),
                gib(PREFILL_VRAM_HEADROOM_BYTES),
                gib(b),
                self.rows
            ),
            None => format!(
                "inkling2 prefill: device free memory unavailable: falling back to {}-row blocks",
                self.rows
            ),
        })
    }
}

/// Which rows of a prefill call produce logits.
pub enum PrefillLogits<'a> {
    /// None (intermediate chunks).
    None,
    /// The final row only (the product; same head arithmetic as decode).
    Last(&'a mut Vec<f32>),
    /// Every row at position `>= from`, delivered in order as
    /// `(position, unpadded logits)`. Evidence only (scoring).
    Rows {
        from: usize,
        sink: &'a mut dyn FnMut(usize, &[f32]) -> Result<(), String>,
    },
}

/// Arithmetic of a prefill call, per site. Every other op is row-exact in both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillMode {
    /// Dense projections and the multi-row LM head: one GEMM per block, or the
    /// singleton GEMV per row.
    pub gemm: bool,
    /// Routed experts: grouped GEMMs, or the indexed decode chain over rows.
    pub grouped: bool,
    /// Attention: blocked causal FA2, or the decode attention per row.
    pub blocked_attn: bool,
}

impl PrefillMode {
    /// The product: GEMM linears, grouped experts, blocked FA2 attention.
    pub const BLOCKED: Self = Self {
        gemm: true,
        grouped: true,
        blocked_attn: true,
    };
    /// Row-batched glue with per-row GEMV linears, the indexed expert chain and
    /// the decode attention per row: bitwise the scalar loop (oracle mode).
    pub const ROW_EXACT: Self = Self {
        gemm: false,
        grouped: false,
        blocked_attn: false,
    };
}

/// Activation tier of each prefill GEMM site.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillRoutes {
    /// Q/K/V/Rel/gate/O projections.
    pub dense: PrefillActTier,
    /// Routed expert gate_up and down.
    pub experts: PrefillActTier,
}

impl PrefillRoutes {
    /// Stage 1: weight-only F16 everywhere.
    pub const F16: Self = Self {
        dense: PrefillActTier::F16,
        experts: PrefillActTier::F16,
    };

    /// Evidence spelling `dense=<tier>,experts=<tier>` with tiers `f16|fp8|a8|a4`
    /// (developer tools only; the product resolves routes from the Qwen knobs).
    pub fn parse(s: &str) -> Result<Self, String> {
        let tier = |v: &str| match v {
            "f16" => Ok(PrefillActTier::F16),
            "fp8" => Ok(PrefillActTier::Fp8),
            "a8" => Ok(PrefillActTier::A8),
            "a4" => Ok(PrefillActTier::A4),
            other => Err(format!(
                "prefill route tier {other}: expected f16|fp8|a8|a4"
            )),
        };
        let mut r = Self::F16;
        for kv in s.split(',').filter(|kv| !kv.is_empty()) {
            match kv.split_once('=') {
                Some(("dense", v)) => r.dense = tier(v)?,
                Some(("experts", v)) => r.experts = tier(v)?,
                _ => return Err(format!("prefill routes: bad entry {kv}")),
            }
        }
        Ok(r)
    }
}

/// Routes the blocked prefill runs on `arch` when no Qwen activation knob is set
/// ([`crate::gpu::resolve_prefill_routes`]). gfx1100/gfx1151 run dense A4 over
/// A8 experts: pp2048 ×1.025 (gfx1100) / ×1.045 (gfx1151) over A8/A8 at a KLD
/// cost inside the Qwen margin. gfx1201 keeps A8/A8: its dense A4 is slower
/// (×0.91). The gfx11 A8 opt-in (`kernel.gfx11_a8_prefill` /
/// `HIPFIRE_GFX11_A8_PREFILL`) restores A8/A8.
pub fn prefill_routes_default(arch: &str) -> PrefillRoutes {
    let dense = match arch {
        "gfx1100" | "gfx1151" => PrefillActTier::A4,
        _ => PrefillActTier::A8,
    };
    PrefillRoutes {
        dense,
        experts: PrefillActTier::A8,
    }
}

/// KV encodings admitted to the blocked prefill body. F16 and Q8 keep every
/// qualified route; the packed bring-up codecs are exact-gfx1100 only.
pub(crate) fn blocked_prefill_kv_supported(codec: Inkling2KvCodec, gpu: &Gpu) -> bool {
    match codec {
        Inkling2KvCodec::F16 | Inkling2KvCodec::Q8 => true,
        Inkling2KvCodec::Q4 | Inkling2KvCodec::Fwht4Lloyd4 => gpu.arch_caps.is_gfx1100(),
        _ => false,
    }
}

/// Per-layer weight dtypes behind [`mq4l_prefill_admitted`] (pure data so the
/// resolution is CPU-testable without a device).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Mq4lLayerDtypes {
    pub router: DType,
    pub gate_up: DType,
    pub down: DType,
}

/// Whether a certified MQ4L-experts file may run the blocked prefill on this
/// device (weight Lever 2 admission, pure and CPU-testable): the load-time
/// cert ([`Inkling2GpuWeights::mq4l_experts`]), exact gfx1100 (the only card
/// with the Lloyd grouped core), F16 KV, and per-layer F16 routers with
/// all-Lloyd experts. Fail closed on every other combo — in particular the
/// uniform file (qt13 experts), the symmetric XTS file, dense-Lloyd
/// experiments, and any non-gfx1100 card.
pub(crate) fn mq4l_prefill_admitted(
    mq4l_experts: bool,
    caps: &rdna_compute::arch_caps::ArchCaps,
    kv_codec: Inkling2KvCodec,
    layers: &[Mq4lLayerDtypes],
) -> bool {
    mq4l_experts
        && caps.is_gfx1100()
        && kv_codec == Inkling2KvCodec::F16
        && !layers.is_empty()
        && layers.iter().all(|l| {
            l.router == DType::F16
                && l.gate_up == DType::MQ4G256V2Lloyd
                && l.down == DType::MQ4G256V2Lloyd
        })
}

/// [`Mq4lLayerDtypes`] of a loaded layer (an expert-less layer reports F16
/// dtypes, which never admit).
pub(crate) fn mq4l_layer_dtypes(layer: &crate::gpu::Inkling2GpuLayer) -> Mq4lLayerDtypes {
    let (gate_up, down) = layer
        .experts
        .first()
        .map(|x| (x.gate_up.gpu_dtype, x.down.gpu_dtype))
        .unwrap_or((DType::F16, DType::F16));
    Mq4lLayerDtypes {
        router: layer.router.gpu_dtype,
        gate_up,
        down,
    }
}

/// Whether [`forward_prefill_gpu`] runs the blocked path for this load: a
/// qualified gfx11/gfx12 device, Mini geometry, an admitted KV encoding, the
/// load's [`PrefillScratch`], and either the typed-XTS layout or a certified
/// MQ4L-experts file on exact gfx1100 (weight Lever 2).
pub fn prefill_supported(bundle: &Inkling2Bundle, gpu: &Gpu) -> bool {
    let cfg = &bundle.config;
    let Some(gw) = bundle.gpu_weights.as_ref() else {
        return false;
    };
    let Some(gs) = bundle.gpu_state.as_ref() else {
        return false;
    };
    prefill_geometry_supported(cfg, gpu)
        && blocked_prefill_kv_supported(gs.kv_codec, gpu)
        && gs.prefill_scratch.is_some()
        && (gw.xts_routes.as_ref().is_some_and(|c| c.prefill.is_some())
            || mq4l_prefill_admitted(
                gw.mq4l_experts,
                &gpu.arch_caps,
                gs.kv_codec,
                &gw.layers.iter().map(mq4l_layer_dtypes).collect::<Vec<_>>(),
            ))
        && !gw.layers.is_empty()
        && gw
            .layers
            .iter()
            .all(|l| (l.xts.is_some() || gw.mq4l_experts) && l.router.gpu_dtype == DType::F16)
}

/// The device and model-geometry half of [`prefill_supported`] (what the load
/// checks before it sizes a [`PrefillScratch`]).
pub fn prefill_geometry_supported(cfg: &Inkling2Config, gpu: &Gpu) -> bool {
    blocked_prefill_arch(&gpu.arch_caps)
        && cfg.n_head == 24
        && cfg.n_head_kv == 8
        && cfg.head_dim == 128
        && cfg.n_rel == INKLING2_ATTN_PREFILL_REL
        && cfg.conv_kernel == 4
        && cfg.n_expert_used == 8
        && cfg.n_embd % 256 == 0
}

/// Devices the blocked prefill has a qualified kernel recipe for: exact
/// gfx1201, gfx1100 and gfx1151 (CARDS-PLAN section 2). Exact-card capability
/// bits, never an arch family.
pub fn blocked_prefill_arch(caps: &rdna_compute::arch_caps::ArchCaps) -> bool {
    caps.is_gfx1201() || caps.is_gfx1100() || caps.is_gfx1151()
}

/// The one-row (decode) glue fusions of the blocked body that an exact card
/// runs, a fact of the exact arch (never a family and never a knob):
///
/// * `route_row`: top-k, scatter, per-slot producer and gate/up A8
///   quantization as one launch ([`Gpu::inkling2_fz_route_row`]);
/// * `down_producer`: SiTU + down AWQ + pad + FWHT + A8 quantization as one
///   launch (`ffn_activation_grouped_rotate_i8_f32`), taken at one row;
/// * `segs`: q, k, v, rel and the output gate as one launch
///   ([`Gpu::inkling2_fz_gemv_segs`]);
/// * `conv_res`: the o GEMV folded with the post conv + residual
///   ([`Gpu::inkling2_fz_gemv_conv_res`], the frozen decode only).
///
/// gfx1201 runs all four. gfx1151 runs all four (bitwise the split chain,
/// PMRG glue sweep). gfx1100 runs `route_row` and `down_producer` only: its
/// fused `segs` and `conv_res` launches are not bitwise the split gfx11 leaf.
/// Every other card runs the split chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OneRowGlue {
    pub route_row: bool,
    pub down_producer: bool,
    pub segs: bool,
    pub conv_res: bool,
}

/// [`OneRowGlue`] of an exact card.
pub fn one_row_glue(caps: &rdna_compute::arch_caps::ArchCaps) -> OneRowGlue {
    let all = |on| OneRowGlue {
        route_row: on,
        down_producer: on,
        segs: on,
        conv_res: on,
    };
    if caps.is_gfx1201() || caps.is_gfx1151() {
        all(true)
    } else if caps.is_gfx1100() {
        OneRowGlue {
            segs: false,
            conv_res: false,
            ..all(true)
        }
    } else {
        all(false)
    }
}

/// Whether `routes` name activation tiers the blocked prefill executes on this
/// device, as a pure check (no state is touched): gfx1201 runs every tier; on
/// gfx1100/gfx1151 the dense projections run A8, A4 or F16 and the grouped
/// experts run W4A8 or F16 (generic grouped W4A4 and FP8 are gfx1201 only, and
/// dense FP8 is a gfx12 arm). Only the sites `mode` runs blocked are checked.
pub fn prefill_routes_executable(
    caps: &rdna_compute::arch_caps::ArchCaps,
    routes: PrefillRoutes,
    mode: PrefillMode,
) -> Result<(), String> {
    use PrefillActTier as T;
    if !blocked_prefill_arch(caps) {
        return Err("no blocked prefill on this device".to_string());
    }
    if caps.is_gfx1201() {
        return Ok(());
    }
    if mode.gemm && routes.dense == T::Fp8 {
        return Err("dense FP8 activations are a gfx12 arm (gfx11: a8, a4 or f16)".to_string());
    }
    if mode.grouped && matches!(routes.experts, T::A4 | T::Fp8) {
        return Err(format!(
            "grouped experts at {:?} have no gfx11 kernel (gfx11 grouped experts: a8 or f16)",
            routes.experts
        ));
    }
    Ok(())
}

/// Persistent per-load buffers of the blocked prefill, sized for `rows` block
/// rows: every per-visit buffer that outgrows the pool's parking limit
/// (`rdna_compute::pool::MAX_PARKED_BYTES`, 64 MiB) at 2048-row blocks, plus
/// the packed embed staging. Without it each visit would `hipMalloc` and
/// `hipFree` (which synchronizes) every such buffer. Visits run in order on
/// one stream, so one set serves all 48 visits and every block.
///
/// * `x_rot` `[rows * top_k, n_embd]`: the per-slot expert producer output. The
///   block's F32 embed rows pass through it before their norm, and the
///   unfused grouped down producer writes its SiTU rows there once the
///   gate_up GEMM has read it.
/// * `y_gu` `[m_total, 2 * inter]`: the grouped gate_up output; the unfused
///   grouped down producer writes its rotated rows there once SiTU has read it.
/// * `y_dn` `[m_total, n_embd]`: the grouped down output.
/// * `msg` `[4, rows, n_embd]`: the loop-message mix of a pass > 0 visit.
/// * `embed` `[rows, n_embd / 256 * 136]` bytes: the block's packed embed rows.
///
/// `m_total` is [`grouped_moe_m_total_bound`] of `rows * top_k` slots.
pub struct PrefillScratch {
    rows: usize,
    x_rot: GpuTensor,
    y_gu: GpuTensor,
    y_dn: GpuTensor,
    msg: GpuTensor,
    embed: GpuTensor,
}

impl PrefillScratch {
    /// `(x_rot, y_gu, y_dn, msg)` F32 element counts and the embed staging
    /// bytes for `rows` block rows.
    pub(crate) fn sizes(cfg: &Inkling2Config, rows: usize) -> ([usize; 4], usize) {
        let e = cfg.n_embd;
        let slots = rows * cfg.n_expert_used;
        let m_total = grouped_moe_m_total_bound(slots, cfg.n_experts);
        (
            [
                slots * e,
                m_total * 2 * cfg.inter,
                m_total * e,
                4 * rows * e,
            ],
            rows * (e / 256) * 136,
        )
    }

    /// Device bytes [`Self::new`] allocates for `rows` block rows.
    pub fn bytes_for(cfg: &Inkling2Config, rows: usize) -> u64 {
        let (f, embed) = Self::sizes(cfg, rows);
        (f.iter().sum::<usize>() * 4 + embed) as u64
    }

    pub fn new(gpu: &mut Gpu, cfg: &Inkling2Config, rows: usize) -> Result<Self, String> {
        if rows == 0 {
            return Err("inkling2 prefill scratch: rows must be > 0".into());
        }
        let (f, embed) = Self::sizes(cfg, rows);
        let mut got: Vec<GpuTensor> = Vec::with_capacity(5);
        let shapes = [
            (f[0], DType::F32, "x_rot"),
            (f[1], DType::F32, "y_gu"),
            (f[2], DType::F32, "y_dn"),
            (f[3], DType::F32, "msg"),
            (embed, DType::Raw, "embed staging"),
        ];
        for (n, dtype, what) in shapes {
            match gpu.alloc_tensor(&[n], dtype) {
                Ok(t) => got.push(t),
                Err(e) => {
                    for t in got {
                        let _ = gpu.free_tensor(t);
                    }
                    return Err(format!(
                        "inkling2 prefill scratch: alloc {what} ({rows} rows): {e:?}"
                    ));
                }
            }
        }
        let mut it = got.into_iter();
        let mut next = || it.next().expect("five scratch tensors");
        Ok(Self {
            rows,
            x_rot: next(),
            y_gu: next(),
            y_dn: next(),
            msg: next(),
            embed: next(),
        })
    }

    /// Block rows this scratch serves.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Overwrite every scratch buffer with `byte` (verification: a word the
    /// next call reads before writing cannot reproduce the unpoisoned result).
    pub fn poison(&self, gpu: &Gpu, byte: u8) -> Result<(), String> {
        for t in [&self.x_rot, &self.y_gu, &self.y_dn, &self.msg, &self.embed] {
            gpu.memset_stream_ordered(&t.buf, i32::from(byte), t.buf.size())
                .map_err(|e| format!("inkling2 prefill scratch: poison: {e:?}"))?;
        }
        Ok(())
    }

    /// Non-owning one-row scratch over caller-owned regions (the frozen decode
    /// arena's M=1 slices). Never passed to [`Self::free`]: the arena owns the
    /// allocation the views alias.
    pub(crate) fn decode_views(
        x_rot: GpuTensor,
        y_gu: GpuTensor,
        y_dn: GpuTensor,
        msg: GpuTensor,
        embed: GpuTensor,
    ) -> Self {
        Self {
            rows: 1,
            x_rot,
            y_gu,
            y_dn,
            msg,
            embed,
        }
    }

    /// Non-owning `rows`-row scratch over caller-owned regions (the window arena's
    /// N-row slices, sized by [`Self::sizes`]). Never passed to [`Self::free`].
    pub(crate) fn window_views(
        rows: usize,
        x_rot: GpuTensor,
        y_gu: GpuTensor,
        y_dn: GpuTensor,
        msg: GpuTensor,
        embed: GpuTensor,
    ) -> Self {
        Self {
            rows,
            x_rot,
            y_gu,
            y_dn,
            msg,
            embed,
        }
    }

    /// Device bytes held.
    pub fn bytes(&self) -> u64 {
        [&self.x_rot, &self.y_gu, &self.y_dn, &self.msg, &self.embed]
            .iter()
            .map(|t| t.buf.size() as u64)
            .sum()
    }

    pub fn free(self, gpu: &mut Gpu) {
        for t in [self.x_rot, self.y_gu, self.y_dn, self.msg, self.embed] {
            let _ = gpu.free_tensor(t);
        }
    }
}

impl Inkling2GpuState {
    /// Re-size this load's [`PrefillScratch`] for `rows` block rows (developer
    /// evidence: block sizes above the load's). The new scratch is allocated
    /// before the old one is freed, so a failure keeps the old one.
    pub fn resize_prefill_scratch(
        &mut self,
        gpu: &mut Gpu,
        cfg: &Inkling2Config,
        rows: usize,
    ) -> Result<(), String> {
        if self
            .prefill_scratch
            .as_ref()
            .is_some_and(|s| s.rows == rows)
        {
            return Ok(());
        }
        let new = PrefillScratch::new(gpu, cfg, rows)?;
        if let Some(old) = self.prefill_scratch.replace(new) {
            old.free(gpu);
        }
        Ok(())
    }
}

/// Rows per [`forward_prefill_gpu`] call a caller that chunks a prompt (abort
/// checks between chunks) should pass: the load's prefill block rows (the rung
/// its VRAM budget admitted, [`PrefillBlockPlan`]) when [`prefill_supported`],
/// otherwise 1 (the scalar loop).
pub fn prefill_chunk_rows(bundle: &Inkling2Bundle, gpu: &Gpu) -> usize {
    if !prefill_supported(bundle, gpu) {
        return 1;
    }
    bundle
        .gpu_state
        .as_ref()
        .and_then(|s| s.prefill_scratch.as_ref())
        .map_or(1, PrefillScratch::rows)
}

/// Prefill `ids` at positions `start_pos..start_pos + ids.len()` (must equal
/// the session cursor). Success advances every visit's KV/conv state and the
/// cursor by exactly `ids.len()`. Blocked path when [`prefill_supported`], in
/// blocks of the load's prefill block rows ([`prefill_chunk_rows`]); otherwise
/// the scalar loop (one [`crate::forward_token_gpu`] per row).
pub fn forward_prefill_gpu(
    bundle: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    ids: &[u32],
    start_pos: usize,
    logits: PrefillLogits<'_>,
) -> Result<(), String> {
    if !prefill_supported(bundle, gpu) {
        return scalar_prefill(bundle, gpu, ids, start_pos, logits);
    }
    let routes = bundle
        .gpu_state
        .as_ref()
        .map(|s| s.prefill_routes)
        .unwrap_or(PrefillRoutes::F16);
    let block_rows = prefill_chunk_rows(bundle, gpu);
    forward_prefill_gpu_with(
        bundle,
        gpu,
        ids,
        start_pos,
        logits,
        PrefillMode::BLOCKED,
        routes,
        block_rows,
        None,
    )
}

/// The scalar loop behind the same contract.
fn scalar_prefill(
    bundle: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    ids: &[u32],
    start_pos: usize,
    mut logits: PrefillLogits<'_>,
) -> Result<(), String> {
    for (i, &tok) in ids.iter().enumerate() {
        let pos = start_pos + i;
        let row = crate::gpu_forward::forward_token_gpu(bundle, gpu, tok, pos)?;
        match &mut logits {
            PrefillLogits::None => {}
            PrefillLogits::Last(out) => {
                if i + 1 == ids.len() {
                    **out = row;
                }
            }
            PrefillLogits::Rows { from, sink } => {
                if pos >= *from {
                    sink(pos, &row)?;
                }
            }
        }
    }
    Ok(())
}

/// The typed `max_seq` refusal of an eager one-row decode, the same one the
/// graph and PM4 routes give ([`crate::decode_step::plan_decode_step`]):
/// `pos + 1 <= max_seq`, checked before anything is submitted.
fn check_decode_pos(bundle: &Inkling2Bundle, pos: usize) -> Result<(), String> {
    if let Some(gs) = bundle.gpu_state.as_ref() {
        if pos + 1 > gs.max_seq {
            return Err(format!(
                "inkling2 decode: pos {pos} beyond max_seq {}",
                gs.max_seq
            ));
        }
    }
    Ok(())
}

/// [`forward_prefill_gpu`] that writes the last row's unpadded logits directly
/// into `dst` on the device (no D2H download and no H2D re-upload). Falls back
/// to the scalar loop plus one upload when the blocked prefill is unavailable.
pub(crate) fn forward_prefill_device_head(
    bundle: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    ids: &[u32],
    start_pos: usize,
    dst: &GpuTensor,
) -> Result<(), String> {
    if !prefill_supported(bundle, gpu) {
        let mut row = Vec::new();
        scalar_prefill(bundle, gpu, ids, start_pos, PrefillLogits::Last(&mut row))?;
        return crate::lanes::upload_row(gpu, &row, dst);
    }
    let routes = bundle
        .gpu_state
        .as_ref()
        .map(|s| s.prefill_routes)
        .unwrap_or(PrefillRoutes::F16);
    let block_rows = prefill_chunk_rows(bundle, gpu);
    prefill_impl(
        bundle,
        gpu,
        ids,
        start_pos,
        PrefillLogits::None,
        PrefillMode::BLOCKED,
        routes,
        block_rows,
        None,
        None,
        Some(dst),
    )
}

/// One decode step whose unpadded logits go directly into `dst` on the device.
pub(crate) fn forward_decode_device_head(
    bundle: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    token_id: u32,
    pos: usize,
    dst: &GpuTensor,
) -> Result<(), String> {
    check_decode_pos(bundle, pos)?;
    forward_prefill_device_head(bundle, gpu, &[token_id], pos, dst)
}

/// One decode step: `token_id` at `pos` (the session cursor), host logits of
/// the unpadded vocab. Runs the blocked body at one row when
/// [`prefill_supported`] (the load's prefill routes: dense GEMV at M=1, routed
/// experts as grouped GEMMs, blocked FA2 attention), otherwise
/// [`crate::forward_token_gpu`]. Exact-gfx1100 Q4/Q8/fwht4 are the packed modes
/// the one-row body admits (KT64 FA2 decode); every other packed mode keeps
/// the scalar loop. Row-exact or replay-identity callers use
/// [`crate::forward_token_gpu`] directly.
pub fn forward_decode_gpu(
    bundle: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    token_id: u32,
    pos: usize,
) -> Result<Vec<f32>, String> {
    check_decode_pos(bundle, pos)?;
    // Exact-gfx1100 Q4/fwht4 decode through the one-row blocked body
    // (their FA2 routes); a packed load without FA2 admission keeps
    // the scalar decode path. The frozen/graph routes stay F16-only.
    // (Q8 decode stays on the blocked body: its FA2 readers are the
    // native stack's.)
    let packed_fa2_decode = bundle.gpu_state.as_ref().is_some_and(|s| {
        matches!(
            s.kv_codec,
            Inkling2KvCodec::Q4 | Inkling2KvCodec::Fwht4Lloyd4
        ) && s.attn_fa2
    });
    let packed = bundle.gpu_state.as_ref().is_some_and(|s| {
        matches!(
            s.kv_codec,
            Inkling2KvCodec::Q4 | Inkling2KvCodec::Fwht4Lloyd4
        )
    });
    if packed && !packed_fa2_decode {
        // Packed KV keeps the scalar decode path even when multi-row prefill is
        // admitted. The blocked one-row body and frozen/graph routes are F16-only.
        return crate::gpu_forward::forward_token_gpu(bundle, gpu, token_id, pos);
    }
    let mut logits = Vec::new();
    forward_prefill_gpu(
        bundle,
        gpu,
        &[token_id],
        pos,
        PrefillLogits::Last(&mut logits),
    )?;
    Ok(logits)
}

/// [`forward_prefill_gpu`] that also captures the DSpark taps of every row of
/// the call into `taps` (`[ids.len(), 4, n_embd]` F32, row-major: the stream
/// entering visits 5, 23 and 41, then the final normalized hidden state that
/// feeds the LM head; [`TAP_VISITS`] / [`TAP_ROW`]). Same chunk partition,
/// routes and arithmetic as the untapped call, so logits and state are bit
/// equal to it. Blocked path only: errors where [`prefill_supported`] is false
/// (the scalar loop has no tap seam).
pub fn forward_prefill_gpu_taps(
    bundle: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    ids: &[u32],
    start_pos: usize,
    logits: PrefillLogits<'_>,
    taps: &GpuTensor,
) -> Result<(), String> {
    if !prefill_supported(bundle, gpu) {
        return Err(
            "inkling2 prefill taps: the blocked prefill is not available on this load".into(),
        );
    }
    if taps.dtype != DType::F32 || taps.buf.size() < ids.len() * TAP_ROW * 4 {
        return Err(format!(
            "inkling2 prefill taps: need an F32 buffer of {} rows x {TAP_ROW}",
            ids.len()
        ));
    }
    let routes = bundle
        .gpu_state
        .as_ref()
        .map(|s| s.prefill_routes)
        .unwrap_or(PrefillRoutes::F16);
    let block_rows = prefill_chunk_rows(bundle, gpu);
    prefill_impl(
        bundle,
        gpu,
        ids,
        start_pos,
        logits,
        PrefillMode::BLOCKED,
        routes,
        block_rows,
        None,
        Some(taps),
        None,
    )
}

/// [`forward_decode_gpu`] with the row's taps (`[4 * n_embd]` F32, see
/// [`forward_prefill_gpu_taps`]): the eager one-row decode.
pub fn forward_decode_gpu_taps(
    bundle: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    token_id: u32,
    pos: usize,
    taps: &GpuTensor,
) -> Result<Vec<f32>, String> {
    check_decode_pos(bundle, pos)?;
    let mut logits = Vec::new();
    forward_prefill_gpu_taps(
        bundle,
        gpu,
        &[token_id],
        pos,
        PrefillLogits::Last(&mut logits),
        taps,
    )?;
    Ok(logits)
}

/// Evidence entry: explicit mode, routes and block size; `trace` receives
/// every visit's `visit_out` rows (`[visit][row * n_embd]`, all rows of the call).
#[allow(clippy::too_many_arguments)]
pub fn forward_prefill_gpu_with(
    bundle: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    ids: &[u32],
    start_pos: usize,
    logits: PrefillLogits<'_>,
    mode: PrefillMode,
    routes: PrefillRoutes,
    block_rows: usize,
    trace: Option<&mut Vec<Vec<f32>>>,
) -> Result<(), String> {
    prefill_impl(
        bundle, gpu, ids, start_pos, logits, mode, routes, block_rows, trace, None, None,
    )
}

/// Shared body of the untapped and tapped prefill. `taps` is `None` on every
/// untapped caller, which then takes no tap branch anywhere below.
#[allow(clippy::too_many_arguments)]
fn prefill_impl(
    bundle: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    ids: &[u32],
    start_pos: usize,
    mut logits: PrefillLogits<'_>,
    mode: PrefillMode,
    routes: PrefillRoutes,
    block_rows: usize,
    mut trace: Option<&mut Vec<Vec<f32>>>,
    taps: Option<&GpuTensor>,
    device_head: Option<&GpuTensor>,
) -> Result<(), String> {
    if ids.is_empty() {
        return Ok(());
    }
    if block_rows == 0 {
        return Err("inkling2 prefill: block_rows must be > 0".into());
    }
    let packed = bundle
        .gpu_state
        .as_ref()
        .is_some_and(|s| !matches!(s.kv_codec, Inkling2KvCodec::F16 | Inkling2KvCodec::Q8));
    if packed && mode == PrefillMode::BLOCKED {
        // The blocked packed kernel is multi-row only. Keep singleton calls and
        // a one-row tail on the scalar packed path, including score sinks —
        // except exact-gfx1100 Q4/fwht4 decode on an FA2 load, which runs
        // the one-row blocked body (`attn_one_row` dispatches the KT64 kernel).
        let packed_fa2_decode = bundle.gpu_state.as_ref().is_some_and(|s| {
            matches!(
                s.kv_codec,
                Inkling2KvCodec::Q4 | Inkling2KvCodec::Fwht4Lloyd4
            ) && s.attn_fa2
        });
        if ids.len() == 1 && !packed_fa2_decode {
            return scalar_prefill(bundle, gpu, ids, start_pos, logits);
        }
        if ids.len() > block_rows && ids.len() % block_rows == 1 {
            if trace.is_some() {
                return Err(
                    "inkling2 prefill: packed tail peel cannot populate visit trace".into(),
                );
            }
            match &mut logits {
                PrefillLogits::Rows { from, sink } => {
                    scalar_prefill(
                        bundle,
                        gpu,
                        &ids[..1],
                        start_pos,
                        PrefillLogits::Rows {
                            from: *from,
                            sink: &mut |pos, row| sink(pos, row),
                        },
                    )?;
                }
                _ => scalar_prefill(bundle, gpu, &ids[..1], start_pos, PrefillLogits::None)?,
            }
            return forward_prefill_gpu_with(
                bundle,
                gpu,
                &ids[1..],
                start_pos + 1,
                logits,
                mode,
                routes,
                block_rows,
                trace,
            );
        }
    }
    if (mode.gemm || mode.grouped || mode.blocked_attn) && !blocked_prefill_arch(&gpu.arch_caps) {
        return Err(format!(
            "inkling2 prefill: blocked sites are not available on {}",
            gpu.arch
        ));
    }
    if mode.gemm || mode.grouped {
        prefill_routes_executable(&gpu.arch_caps, routes, mode)
            .map_err(|e| format!("inkling2 prefill: {} cannot run {routes:?}: {e}", gpu.arch))?;
    }
    let cfg = bundle.config.clone();
    let gw = bundle
        .gpu_weights
        .as_ref()
        .ok_or("inkling2 prefill: no gpu weights")?;
    let gs = bundle
        .gpu_state
        .as_mut()
        .ok_or("inkling2 prefill: no gpu state")?;
    if gs.verify_open {
        return Err("inkling2 prefill: a verify window is open on this state".into());
    }
    gs.check_decode_health()?;
    if !blocked_prefill_kv_supported(gs.kv_codec, gpu) {
        return Err(format!(
            "inkling2 prefill: blocked {} KV is not admitted on {}",
            gs.kv_codec.name(),
            gpu.arch
        ));
    }
    if gw.layers.iter().any(|l| l.xts.is_none())
        && !mq4l_prefill_admitted(
            gw.mq4l_experts,
            &gpu.arch_caps,
            gs.kv_codec,
            &gw.layers.iter().map(mq4l_layer_dtypes).collect::<Vec<_>>(),
        )
    {
        return Err("inkling2 prefill: needs the typed-XTS layout".into());
    }
    if start_pos != gs.seq_pos {
        return Err(format!(
            "inkling2 prefill: start_pos {start_pos} != seq_pos {} (out-of-order)",
            gs.seq_pos
        ));
    }
    let Some(scratch) = gs.prefill_scratch.take() else {
        return Err("inkling2 prefill: this load has no prefill scratch".into());
    };
    if block_rows.min(ids.len()) > scratch.rows {
        let rows = scratch.rows;
        gs.prefill_scratch = Some(scratch);
        return Err(format!(
            "inkling2 prefill: block_rows {block_rows} exceeds the load's prefill scratch \
             ({rows} rows; Inkling2GpuState::resize_prefill_scratch)"
        ));
    }
    if let Some(t) = trace.as_mut() {
        t.clear();
        t.resize(cfg.loop_cfg.n_slot(), Vec::new());
    }
    let r = (|| {
        ensure_kernels(gpu)?;
        if gs.kv_codec == Inkling2KvCodec::Q4 {
            crate::gpu_forward::ensure_q4_kernels(gpu)?;
        }
        if gs.kv_codec == Inkling2KvCodec::Fwht4Lloyd4 {
            crate::gpu_forward::ensure_fwht4_lloyd4_kernels(gpu)?;
        }
        ensure_pf_kernels(gpu)?;
        let saved = pin_dense_route(gpu, routes.dense);
        // Ordinary prefill intent: the quantized dense arms admit every block row
        // count (a 1..63-row tail keeps its route instead of falling to F16).
        let ordinary = gpu.ordinary_prefill_enter();
        let r = prefill_blocks(
            gpu,
            &cfg,
            gw,
            gs,
            &scratch,
            ids,
            start_pos,
            &mut logits,
            mode,
            routes,
            block_rows,
            trace,
            taps,
            device_head,
        );
        gpu.ordinary_prefill_exit(ordinary);
        gpu.flags = saved;
        r
    })();
    gs.prefill_scratch = Some(scratch);
    r
}

#[allow(clippy::too_many_arguments)]
fn prefill_blocks(
    gpu: &mut Gpu,
    cfg: &Inkling2Config,
    gw: &Inkling2GpuWeights,
    gs: &mut Inkling2GpuState,
    scratch: &PrefillScratch,
    ids: &[u32],
    start_pos: usize,
    logits: &mut PrefillLogits<'_>,
    mode: PrefillMode,
    routes: PrefillRoutes,
    block_rows: usize,
    mut trace: Option<&mut Vec<Vec<f32>>>,
    taps: Option<&GpuTensor>,
    device_head: Option<&GpuTensor>,
) -> Result<(), String> {
    let n = ids.len();
    let mut done = 0usize;
    while done < n {
        let take = block_rows.min(n - done);
        let block = &ids[done..done + take];
        let p = start_pos + done;
        let last_block = done + take == n;
        let blk_device_head = if last_block { device_head } else { None };
        let want = if blk_device_head.is_some() {
            HeadRows::Last
        } else {
            match &*logits {
                PrefillLogits::None => HeadRows::None,
                PrefillLogits::Last(_) if last_block => HeadRows::Last,
                PrefillLogits::Last(_) => HeadRows::None,
                PrefillLogits::Rows { from, .. } => {
                    if p + take > *from {
                        HeadRows::From(from.saturating_sub(p))
                    } else {
                        HeadRows::None
                    }
                }
            }
        };
        // A one-row blocked call (decode) attends through the decode kernels.
        let row_maps = if take == 1 && mode.blocked_attn {
            Some(RowMaps::upload(gpu, gs, p)?)
        } else {
            None
        };
        let blk_taps = match taps {
            Some(t) => Some(view(t, done * TAP_ROW, &[take * TAP_ROW])?),
            None => None,
        };
        let ctx = BlockCtx {
            cfg,
            gw,
            scratch,
            mode,
            routes,
            rows: take,
            p,
            row_maps: row_maps.as_ref(),
            frozen: None,
            taps: blk_taps.as_ref(),
            win: None,
            lanes: None,
            lane_win: None,
            device_head: blk_device_head,
        };
        let mut o = Owned::default();
        let r = drive_block(gpu, &ctx, gs, block, &mut o, want, trace.as_deref_mut());
        // A block that failed after its first visit began leaves KV rows and
        // conv state written in place and the host cursors at the block's
        // start: no retry on that prefix (B0). Join the device, then latch;
        // only a session reset re-admits.
        if o.touched {
            if let Err(e) = &r {
                latch_after_stage_failure(
                    gpu,
                    gs,
                    &format!("eager prefill block at pos {p} ({take} rows) failed: {e}"),
                );
            }
        }
        o.free(gpu);
        if let Some(m) = row_maps {
            m.free(gpu);
        }
        let heads = r?;
        match logits {
            PrefillLogits::None => {}
            PrefillLogits::Last(out) => {
                if let Some((_, row)) = heads.into_iter().last() {
                    **out = row;
                }
            }
            PrefillLogits::Rows { sink, .. } => {
                for (pos, row) in heads {
                    sink(pos, &row)?;
                }
            }
        }
        done += take;
    }
    Ok(())
}

/// Pin the dense activation arm of `dense` for the prefill: the qt44 GEMM
/// ladder picks it from `gpu.flags` (gfx1201: A8 > IU4 > FP8 > F16; gfx11: A8
/// (`gfx11_a8_prefill`) > IU4 > the Q8_1 / weight-only arms). Each arch sets
/// only the opt-in it owns: the gfx12 A8 bit has no authority on gfx11 and
/// `gfx11_a8_prefill` none on gfx1201. Returns the caller's flags, which the
/// prefill restores on every exit.
fn pin_dense_route(
    gpu: &mut Gpu,
    dense: PrefillActTier,
) -> Arc<rdna_compute::feature_flags::FeatureFlags> {
    let saved = gpu.flags.clone();
    let mut f = (*saved).clone();
    let gfx11 = gpu.arch_caps.is_gfx1100() || gpu.arch_caps.is_gfx1151();
    f.a8_prefill = dense == PrefillActTier::A8 && !gfx11;
    f.gfx11_a8_prefill = dense == PrefillActTier::A8 && gfx11;
    f.iu4_prefill = Some(dense == PrefillActTier::A4);
    f.gfx12_mq4v2_fp8_resid = dense == PrefillActTier::Fp8;
    gpu.flags = Arc::new(f);
    saved
}

// ---------------------------------------------------------------------------
// Arena: visit temporaries, freed on every path
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct T(usize);

#[derive(Default)]
struct Arena {
    ts: Vec<Option<GpuTensor>>,
    /// Frozen decode: temporaries are carved from a caller-owned slab instead
    /// of allocated (no HIP allocation, stable addresses per visit kind).
    bump: Option<Bump>,
}

/// Bump cursor over a caller-owned slab; 256 B aligned carves, range-checked.
struct Bump {
    slab: GpuTensor,
    off: usize,
    high: usize,
}

const BUMP_ALIGN: usize = 256;

impl Arena {
    /// Arena that carves every temporary from `slab` (never allocates).
    fn over_slab(slab: GpuTensor) -> Self {
        Self {
            ts: Vec::with_capacity(128),
            bump: Some(Bump {
                slab,
                off: 0,
                high: 0,
            }),
        }
    }
    /// Forget every temporary and restart the slab cursor (visit boundary).
    fn rewind(&mut self) {
        self.ts.clear();
        if let Some(b) = self.bump.as_mut() {
            b.off = 0;
        }
    }
    fn alloc(
        &mut self,
        gpu: &mut Gpu,
        shape: &[usize],
        dtype: DType,
        what: &str,
    ) -> Result<T, String> {
        let t = match self.bump.as_mut() {
            Some(b) => {
                let bytes = shape.iter().product::<usize>() * dtype.size();
                let end = b.off + bytes;
                if end > b.slab.buf.size() {
                    return Err(format!(
                        "inkling2 decode: arena slab exhausted carving {what} ({bytes} B at {} of {})",
                        b.off,
                        b.slab.buf.size()
                    ));
                }
                let t = GpuTensor {
                    buf: b.slab.buf.byte_view(b.off, bytes),
                    shape: shape.to_vec(),
                    dtype,
                };
                b.off = end.next_multiple_of(BUMP_ALIGN);
                b.high = b.high.max(b.off);
                t
            }
            None => gpu
                .alloc_tensor(shape, dtype)
                .map_err(|e| format!("inkling2 prefill: alloc {what}: {e:?}"))?,
        };
        self.ts.push(Some(t));
        Ok(T(self.ts.len() - 1))
    }
    fn f32(&mut self, gpu: &mut Gpu, n: usize, what: &str) -> Result<T, String> {
        self.alloc(gpu, &[n], DType::F32, what)
    }
    fn push(&mut self, t: GpuTensor) -> T {
        self.ts.push(Some(t));
        T(self.ts.len() - 1)
    }
    fn get(&self, i: T) -> &GpuTensor {
        self.ts[i.0]
            .as_ref()
            .expect("inkling2 prefill: arena slot taken")
    }
    fn take(&mut self, i: T) -> GpuTensor {
        self.ts[i.0]
            .take()
            .expect("inkling2 prefill: arena slot taken")
    }
    /// Frees every owned slot; borrowed views (scratch views) are dropped only.
    fn free(self, gpu: &mut Gpu) {
        for t in self.ts.into_iter().flatten() {
            if !t.buf.is_borrowed() {
                let _ = gpu.free_tensor(t);
            }
        }
    }
}

/// Non-owning F32 view `[off, off + len)` (elements) with `shape`.
fn view(t: &GpuTensor, off: usize, shape: &[usize]) -> Result<GpuTensor, String> {
    let len: usize = shape.iter().product();
    let (b0, bl) = (off * 4, len * 4);
    if b0 + bl > t.buf.size() {
        return Err(format!(
            "inkling2 prefill: view [{b0},{}) of {} bytes",
            b0 + bl,
            t.buf.size()
        ));
    }
    Ok(GpuTensor {
        buf: t.buf.byte_view(b0, bl),
        shape: shape.to_vec(),
        dtype: t.dtype,
    })
}

/// Fresh `[n]` copy of the first `n` words of `src`.
fn dup(gpu: &mut Gpu, src: &GpuTensor, n: usize, what: &str) -> Result<GpuTensor, String> {
    if src.buf.size() < n * 4 {
        return Err(format!("inkling2 prefill: dup {what}: short source"));
    }
    let out = hip(gpu.alloc_tensor(&[n], DType::F32), what)?;
    if let Err(e) = gpu.copy_rows_strided_f32(&view(src, 0, &[n])?, &out, 1, n, n, n, 0, None) {
        let _ = gpu.free_tensor(out);
        return Err(format!("inkling2 prefill: dup {what}: {e:?}"));
    }
    Ok(out)
}

/// `dup` into a caller-owned destination (the frozen decode banks): the same
/// copy kernel, no allocation.
fn dup_into(gpu: &mut Gpu, src: &GpuTensor, dst: &GpuTensor, n: usize) -> Result<(), String> {
    if src.buf.size() < n * 4 || dst.buf.size() < n * 4 {
        return Err("inkling2 decode: bank copy: short operand".into());
    }
    gpu.copy_rows_strided_f32(
        &view(src, 0, &[n])?,
        &view(dst, 0, &[n])?,
        1,
        n,
        n,
        n,
        0,
        None,
    )
    .map_err(|e| format!("inkling2 decode: bank copy: {e:?}"))
}

// ---------------------------------------------------------------------------
// Row-batched primitives
// ---------------------------------------------------------------------------

/// `y [rows, M] = x [rows, K] . A^T`, singleton `gemv_f32` arithmetic per row. `A` is F32, or the
/// compact F16 controller backing (widened in register by `ink_pf_gemv_h16w_rows`, bitwise the F32
/// kernel over the widened weight).
#[allow(clippy::too_many_arguments)]
fn gemv_rows(
    gpu: &mut Gpu,
    a: &GpuTensor,
    x: &GpuTensor,
    x_ld: usize,
    y: &GpuTensor,
    y_ld: usize,
    m: usize,
    k: usize,
    rows: usize,
) -> Result<(), String> {
    let (sym, elem_bytes) = match a.dtype {
        DType::F32 => ("ink_pf_gemv_f32_rows", 4),
        DType::F16 => ("ink_pf_gemv_h16w_rows", 2),
        other => {
            return Err(format!(
                "inkling2 prefill: gemv weight dtype {other:?} (F32 or compact F16 only)"
            ))
        }
    };
    if a.buf.size() < m * k * elem_bytes {
        return Err("inkling2 prefill: gemv weight too small".into());
    }
    let bs = 256usize.min(k);
    let mut b = KernargBlob::new();
    b.push_ptr(ptr(a));
    b.push_ptr(ptr(x));
    b.push_i32(x_ld as i32);
    b.push_ptr(ptr(y));
    b.push_i32(y_ld as i32);
    b.push_i32(m as i32);
    b.push_i32(k as i32);
    b.push_i32(rows as i32);
    launch(
        gpu,
        sym,
        [grid_u32(m, "gemv")?, grid_u32(rows.div_ceil(8), "gemv")?, 1],
        [bs as u32, 1, 1],
        (8 * bs * 4) as u32,
        b,
    )
}

/// `y [rows, m] = x [rows, k] . A^T` for every `(A, x, y)`: one hi/lo-F16
/// WMMA GEMM launch over all of them (blocked), or the singleton `gemv_f32`
/// arithmetic per row (row-exact).
fn proj_rows(
    gpu: &mut Gpu,
    ps: &[(&GpuTensor, &GpuTensor, &GpuTensor)],
    m: usize,
    k: usize,
    rows: usize,
    gemm: bool,
) -> Result<(), String> {
    if gemm {
        let probs: Vec<Inkling2HiloGemm<'_>> = ps
            .iter()
            .map(|&(w, x, y)| Inkling2HiloGemm { w, x, y })
            .collect();
        return hip(gpu.inkling2_gemm_hilo_f32(&probs, m, k, rows), "hilo gemm");
    }
    for &(a, x, y) in ps {
        gemv_rows(gpu, a, x, k, y, m, m, k, rows)?;
    }
    Ok(())
}

/// One controller input of [`control_rows`]: `(cur, msg, controller)`, rows `[rows, e]`.
type CtrlIn<'a> = (&'a GpuTensor, &'a GpuTensor, &'a Inkling2Controller);

/// Fused controller steps over `rows` rows, one `out [rows, e]` per input.
/// `gates[i]` is input i's gate input `[rows, 2e]`: the gamma-less RMSNorms
/// of cur | msg (`INKLING2_CONTROL_EPS`), written by the mix launch that
/// produces cur or msg ([`Gpu::inkling2_fz_mix_norm_rot`]).
/// Row-exact: the singleton `inkling2_control_f32_gpu` arithmetic per row.
/// Blocked (`gemm`): the down projections of every input in one hi/lo-F16
/// WMMA GEMM launch, then their gain/forget projections and blend in another.
#[allow(clippy::too_many_arguments)]
fn control_rows(
    gpu: &mut Gpu,
    ar: &mut Arena,
    ins: &[CtrlIn<'_>],
    gates: &[T],
    e: usize,
    rank: usize,
    rows: usize,
    gemm: bool,
) -> Result<Vec<T>, String> {
    if gates.len() != ins.len() {
        return Err("inkling2 prefill: one controller gate per input".into());
    }
    let mut gs = Vec::with_capacity(ins.len());
    let mut outs = Vec::with_capacity(ins.len());
    for _ in ins {
        gs.push(ar.f32(gpu, rows * rank, "ctrl_g")?);
        outs.push(ar.f32(gpu, rows * e, "ctrl_out")?);
    }
    let downs: Vec<_> = ins
        .iter()
        .zip(gates.iter().zip(&gs))
        .map(|(&(_, _, c), (&x, &y))| (&c.down, ar.get(x), ar.get(y)))
        .collect();
    proj_rows(gpu, &downs, rank, 2 * e, rows, gemm)?;
    if gemm {
        let blends: Vec<_> = ins
            .iter()
            .zip(gs.iter().zip(&outs))
            .map(|(&(cur, msg, c), (&g, &out))| Inkling2HiloBlend {
                gain_w: &c.gain,
                forget_w: &c.forget,
                g: ar.get(g),
                cur,
                msg,
                out: ar.get(out),
            })
            .collect();
        hip(
            gpu.inkling2_control_up_blend_hilo(&blends, e, rank, rows),
            "control up+blend",
        )?;
        return Ok(outs);
    }
    for (&(cur, msg, c), (&g, &out)) in ins.iter().zip(gs.iter().zip(&outs)) {
        let gain = ar.f32(gpu, rows * e, "ctrl_gain")?;
        let forget = ar.f32(gpu, rows * e, "ctrl_forget")?;
        gemv_rows(
            gpu,
            &c.gain,
            ar.get(g),
            rank,
            ar.get(gain),
            e,
            e,
            rank,
            rows,
        )?;
        gemv_rows(
            gpu,
            &c.forget,
            ar.get(g),
            rank,
            ar.get(forget),
            e,
            e,
            rank,
            rows,
        )?;
        hip(
            gpu.inkling2_control_blend_gpu_f32(
                cur,
                msg,
                ar.get(gain),
                ar.get(forget),
                ar.get(out),
                rows * e,
            ),
            "control blend",
        )?;
    }
    Ok(outs)
}

static GEMM_FAMILY: LazyLock<GemmFamily> = LazyLock::new(GemmFamily::new);

/// Dense F16 tier on gfx1100/gfx1151 (the prefill pins `iu4_prefill=Some(false)`
/// and no A8 opt-in): the qt44 batched entry would take its Q8_1 MMQ arm there
/// at every ordinary-prefill row count, which is not the F16-activation
/// control, so the F16 tier runs the weight-only WMMA GEMM directly.
fn gfx11_dense_f16(gpu: &Gpu) -> bool {
    (gpu.arch_caps.is_gfx1100() || gpu.arch_caps.is_gfx1151())
        && gpu.flags.iu4_prefill == Some(false)
        && !gpu.flags.gfx11_a8_prefill
}

/// `y = W x_rot` over pre-rotated F32 rows by the gfx11 weight-only F16 WMMA
/// residual GEMM on a zeroed `y` (F32 rows rounded to F16 once, F32 accumulate).
fn dense_f16_gfx11(
    gpu: &mut Gpu,
    w: &WeightTensor,
    x_rot: &GpuTensor,
    y: &GpuTensor,
    rows: usize,
) -> Result<(), String> {
    gpu.scratch.fp16_x_source_ptr = std::ptr::null_mut();
    hip(gpu.hip.memset(&y.buf, 0, rows * w.m * 4), "f16 dense zero")?;
    hip(
        gpu.gemm_mq4g256v2_residual_wmma_base(&w.buf, x_rot, y, w.m, w.k, rows),
        "f16 dense gemm",
    )
}

/// Dense qt44 projection over `rows` rows: one GEMM (blocked) or the singleton
/// GEMV per row (row-exact).
fn linear(
    gpu: &mut Gpu,
    w: &WeightTensor,
    x: &GpuTensor,
    y: &GpuTensor,
    rows: usize,
    gemm: bool,
) -> Result<(), String> {
    if gemm && rows > 1 && w.gpu_dtype == DType::MQ4G256V2 && gfx11_dense_f16(gpu) {
        hip(gpu.ensure_mq_signs(), "mq signs")?;
        let x_rot = hip(gpu.alloc_tensor(&[rows, w.k], DType::F32), "f16 rot alloc")?;
        let r = hip(
            hipfire_runtime::llama::rotate_x_mq_batched_for(gpu, w, x, &x_rot, w.k, rows),
            "f16 rotate",
        )
        .and_then(|()| dense_f16_gfx11(gpu, w, &x_rot, y, rows));
        hip(gpu.free_tensor(x_rot), "f16 rot free")?;
        return r;
    }
    if gemm && rows > 1 {
        return hip(weight_gemm(gpu, w, x, y, rows), "gemm");
    }
    for r in 0..rows {
        let xr = view(x, r * w.k, &[w.k])?;
        let yr = view(y, r * w.m, &[w.m])?;
        hip(weight_gemv(gpu, w, &xr, &yr), "gemv")?;
    }
    Ok(())
}

/// [`linear`] of a typed-XTS (MQ4G256V2 + AWQ) weight over rows whose AWQ
/// divide + FWHT256 producer already ran (`x_rot [rows, K]`): the GEMM /
/// GEMV `weight_gemm` / `weight_gemv` run after their own producer.
fn linear_rot(
    gpu: &mut Gpu,
    w: &WeightTensor,
    x_rot: &GpuTensor,
    y: &GpuTensor,
    rows: usize,
    gemm: bool,
) -> Result<(), String> {
    if w.gpu_dtype != DType::MQ4G256V2 || w.awq_scale.is_none() {
        return Err(format!(
            "inkling2 prefill: pre-rotated linear needs MQ4G256V2 + AWQ, got {:?}",
            w.gpu_dtype
        ));
    }
    if gemm && rows > 1 && gfx11_dense_f16(gpu) {
        return dense_f16_gfx11(gpu, w, x_rot, y, rows);
    }
    if gemm && rows > 1 {
        hip(gpu.ensure_mq_signs(), "mq signs")?;
        let ctx = DispatchCtx::new(gpu);
        let wr = WeightRef {
            buf: &w.buf,
            dtype: w.gpu_dtype,
            m: w.m,
            k: w.k,
            row_stride: 0,
            awq_scale: None,
            lloyd_lut_e4m3: None,
            lloyd_lut_f16: None,
            lloyd_lut_c16: None,
        };
        return GEMM_FAMILY
            .run_key(
                KernelKey::GemmMq4G256V2BatchedLmhead,
                &ctx,
                gpu,
                &GemmParams {
                    w: &wr,
                    x: x_rot,
                    y,
                    batch_size: rows,
                },
            )
            .map_err(|e| format!("inkling2 prefill: pre-rotated gemm: {e}"));
    }
    for r in 0..rows {
        let xr = view(x_rot, r * w.k, &[w.k])?;
        let yr = view(y, r * w.m, &[w.m])?;
        hip(weight_gemv_prerotated(gpu, w, &xr, Some(&xr), &yr), "gemv")?;
    }
    Ok(())
}

/// [`linear_rot`] of the blocked A8 dense route over rows whose producer
/// already quantized them into the `block_i8_128` sidecar `xq`
/// (`[K/128, rows]` records; [`dense_q8_route`]): the A8 GEMM with the `set`
/// epilogue, bitwise the batched entry's zero-fill + quantize + `add` GEMM
/// (the accumulators fold from +0 by `fma` and are never -0, so `set` stores
/// what `+0 + acc` does).
fn linear_q8(
    gpu: &mut Gpu,
    w: &WeightTensor,
    xq: &GpuTensor,
    y: &GpuTensor,
    rows: usize,
) -> Result<(), String> {
    hip(
        gpu.inkling2_dense_a8_set(&w.buf, xq, y, w.m, w.k, rows),
        "a8 prequant gemm",
    )
}

/// Whether this visit's dense projections run the A8 sidecar route
/// ([`Gpu::inkling2_fz_mix_norm_rot_q8`], [`Gpu::inkling2_fz_gate_rot_q8`],
/// [`linear_q8`]) instead of the F32 `x_rot` rows + [`linear_rot`]: a blocked
/// multi-row visit at the A8 dense tier on gfx1201 where the batched GEMM entry
/// would itself take its A8 arm at every dense width (`e` for Q/K/V/Rel/gate,
/// `eattn` for O), over typed-XTS (MQ4G256V2 + AWQ) weights. Every other
/// visit (F16/FP8/A4 route, row-exact, one row, frozen decode, other arch, or
/// an A8 arm the entry would not take) keeps the F32 producers.
fn dense_q8_route(
    gpu: &Gpu,
    c: &BlockCtx<'_>,
    layer: &Inkling2GpuLayer,
    n: usize,
    e: usize,
    eattn: usize,
) -> bool {
    let typed = |w: &WeightTensor, k: usize| {
        w.gpu_dtype == DType::MQ4G256V2 && w.awq_scale.is_some() && w.k == k
    };
    c.mode.gemm
        && c.win.is_none()
        && c.lanes.is_none()
        && n > 1
        && c.frozen.is_none()
        && c.routes.dense == PrefillActTier::A8
        && gpu.arch_caps.is_gfx1201()
        && gpu.inkling2_dense_a8_prequant_active(n, e)
        && gpu.inkling2_dense_a8_prequant_active(n, eattn)
        && [&layer.wq, &layer.wk, &layer.wv, &layer.wr, &layer.wgate]
            .into_iter()
            .all(|w| typed(w, e))
        && typed(&layer.wo, eattn)
}

/// One-row [`linear_rot`]s `(w, x_rot [k], y [m])` with a common `k` in one
/// launch ([`Gpu::inkling2_fz_gemv_segs`]): each segment is bitwise the
/// singleton gfx1201 `gemv_mq4g256v2_multirow_r2` that `weight_gemv_prerotated`
/// runs at one row.
fn gemv_one_row(
    gpu: &mut Gpu,
    ps: &[(&WeightTensor, &GpuTensor, &GpuTensor)],
) -> Result<(), String> {
    let k = ps.first().map_or(0, |p| p.0.k);
    if let Some(&(w, _, _)) = ps
        .iter()
        .find(|p| p.0.gpu_dtype != DType::MQ4G256V2 || p.0.awq_scale.is_none() || p.0.k != k)
    {
        return Err(format!(
            "inkling2 prefill: one-row projections need MQ4G256V2 + AWQ at k {k}, got {:?} k {}",
            w.gpu_dtype, w.k
        ));
    }
    let segs: Vec<FzGemvSeg<'_>> = ps
        .iter()
        .map(|&(w, x_rot, y)| FzGemvSeg {
            w: &w.buf,
            x_rot,
            y,
            m: w.m,
        })
        .collect();
    hip(gpu.inkling2_fz_gemv_segs(&segs, k), "one-row projections")
}

/// [`Gpu::inkling2_fz_mix_norm_rot`] over `n` rows of width `e`.
fn fz(
    gpu: &mut Gpu,
    states: &[&GpuTensor],
    query: Option<&GpuTensor>,
    out: &[FzRow<'_>],
    n: usize,
    e: usize,
    mix_eps: f32,
) -> Result<(), String> {
    hip(
        gpu.inkling2_fz_mix_norm_rot(&Inkling2FzMixNormRot {
            states,
            query,
            out,
            rows: n,
            n: e,
            mix_eps,
        }),
        "mix/norm/producer",
    )
}

/// [`fz`] of the attention-input launches (the ones with the dense producers):
/// `q8` writes each producer's output as its A8 sidecar
/// ([`Gpu::inkling2_fz_mix_norm_rot_q8`]) instead of the F32 `x_rot` rows.
#[allow(clippy::too_many_arguments)]
fn fz_roles(
    gpu: &mut Gpu,
    q8: bool,
    states: &[&GpuTensor],
    query: Option<&GpuTensor>,
    out: &[FzRow<'_>],
    n: usize,
    e: usize,
    mix_eps: f32,
) -> Result<(), String> {
    if !q8 {
        return fz(gpu, states, query, out, n, e, mix_eps);
    }
    hip(
        gpu.inkling2_fz_mix_norm_rot_q8(&Inkling2FzMixNormRot {
            states,
            query,
            out,
            rows: n,
            n: e,
            mix_eps,
        }),
        "mix/norm/producer a8",
    )
}

/// One attention input (q, k or v): its source row among the launch's rows,
/// norm gamma, normed output (if read later) and producers.
struct Role<'a> {
    src: usize,
    gamma: &'a GpuTensor,
    out: Option<&'a GpuTensor>,
    rots: Vec<(&'a GpuTensor, &'a GpuTensor)>,
}

/// Gamma-less norm target written at row stride `ld` (controller gate halves).
fn nogamma_target(out: &GpuTensor, eps: f32, ld: usize) -> FzTarget<'_> {
    FzTarget {
        gamma: None,
        eps,
        out: Some((out, ld)),
        rots: Vec::new(),
    }
}

/// Norm targets of `roles` over `n_src` launch rows: roles on the same row
/// with the same gamma share one norm (and so one normed output).
fn role_rows(n_src: usize, roles: Vec<Role<'_>>, e: usize, eps: f32) -> Vec<FzRow<'_>> {
    let mut rows: Vec<FzRow<'_>> = (0..n_src).map(|_| FzRow::default()).collect();
    for r in roles {
        let row = &mut rows[r.src];
        let gp = r.gamma.buf.as_ptr();
        let hit = row.targets.iter_mut().find(|t| {
            t.gamma.map(|g| g.buf.as_ptr()) == Some(gp) && (t.out.is_none() || r.out.is_none())
        });
        match hit {
            Some(t) => {
                if t.out.is_none() {
                    t.out = r.out.map(|o| (o, e));
                }
                t.rots.extend(r.rots);
            }
            None => row.targets.push(FzTarget {
                gamma: Some(r.gamma),
                eps,
                out: r.out.map(|o| (o, e)),
                rots: r.rots,
            }),
        }
    }
    rows
}

/// Attention-input buffers of one visit: normed inputs and producer outputs.
struct AttnIn<'a> {
    swa: bool,
    /// q, k, v input-norm gammas.
    gammas: [&'a GpuTensor; 3],
    qi: T,
    ki: T,
    vi: T,
    rot_q: T,
    rot_r: T,
    rot_g: T,
    rot_k: T,
    rot_v: T,
}

impl<'a> AttnIn<'a> {
    /// The q, k, v roles with source rows `src`.
    fn roles<'b>(
        &self,
        ar: &'b Arena,
        layer: &'b Inkling2GpuLayer,
        src: [usize; 3],
    ) -> Result<Vec<Role<'b>>, String>
    where
        'a: 'b,
    {
        let awq = |w: &'b WeightTensor, what: &str| {
            w.awq_scale
                .as_ref()
                .ok_or_else(|| format!("inkling2 prefill: {what} without its AWQ sidecar"))
        };
        let mut rots_q = vec![(awq(&layer.wq, "wq")?, ar.get(self.rot_q))];
        if !layer.qrg_awq_shared {
            rots_q.push((awq(&layer.wr, "wr")?, ar.get(self.rot_r)));
            rots_q.push((awq(&layer.wgate, "wgate")?, ar.get(self.rot_g)));
        }
        Ok(vec![
            Role {
                src: src[0],
                gamma: self.gammas[0],
                out: Some(ar.get(self.qi)),
                rots: rots_q,
            },
            Role {
                src: src[1],
                gamma: self.gammas[1],
                out: (!self.swa).then(|| ar.get(self.ki)),
                rots: vec![(awq(&layer.wk, "wk")?, ar.get(self.rot_k))],
            },
            Role {
                src: src[2],
                gamma: self.gammas[2],
                out: (!self.swa).then(|| ar.get(self.vi)),
                rots: vec![(awq(&layer.wv, "wv")?, ar.get(self.rot_v))],
            },
        ])
    }
}

/// F16 router `[n_experts, e]` over `rows` rows: the gfx12 F16 WMMA (`mb8`)
/// chain the singleton router runs, one column per row (bitwise per row), at
/// one wave per 16 x 16 tile (`GemmF16WmmaColsGfx12`: 256 waves at 512 rows).
fn router_rows(
    gpu: &mut Gpu,
    w: &WeightTensor,
    x: &GpuTensor,
    y: &GpuTensor,
    rows: usize,
    gemm: bool,
) -> Result<(), String> {
    if !gemm || w.gpu_dtype != DType::F16 {
        return linear(gpu, w, x, y, rows, false);
    }
    if gpu.arch_caps.is_gfx1100() || gpu.arch_caps.is_gfx1151() {
        // gfx11: the row-major F16 WMMA SET entry (bitwise the zero + ADD
        // batched entry; no memset node).
        return hip(
            gpu.inkling2_router_f16_set(&w.buf, x, y, w.m, w.k, rows),
            "router set",
        );
    }
    let ctx = DispatchCtx::new(gpu);
    let wr = WeightRef {
        buf: &w.buf,
        dtype: w.gpu_dtype,
        m: w.m,
        k: w.k,
        row_stride: 0,
        awq_scale: None,
        lloyd_lut_e4m3: None,
        lloyd_lut_f16: None,
        lloyd_lut_c16: None,
    };
    GEMM_FAMILY
        .run_key(
            KernelKey::GemmF16WmmaColsGfx12,
            &ctx,
            gpu,
            &GemmParams {
                w: &wr,
                x,
                y,
                batch_size: rows,
            },
        )
        .map_err(|e| format!("inkling2 prefill: router gemm: {e}"))
}

// ---------------------------------------------------------------------------
// One visit over a block of rows
// ---------------------------------------------------------------------------

/// State access of a visit: the live state (stock prefill/decode, which writes
/// KV rows and conv state in place but publishes tags and cursors only after
/// the whole block succeeded) or the frozen decode body, which only reads it.
enum Gs<'a, 'b> {
    Live(&'a mut Inkling2GpuState),
    Frozen(&'a Inkling2GpuState),
    Lanes(&'a mut [&'b mut Inkling2GpuState]),
}

impl std::ops::Deref for Gs<'_, '_> {
    type Target = Inkling2GpuState;
    fn deref(&self) -> &Inkling2GpuState {
        match self {
            Gs::Live(g) => g,
            Gs::Frozen(g) => g,
            Gs::Lanes(ls) => ls[0],
        }
    }
}

impl<'b> Gs<'_, 'b> {
    fn live(&mut self) -> Result<&mut Inkling2GpuState, String> {
        match self {
            Gs::Live(g) => Ok(&mut **g),
            Gs::Frozen(_) | Gs::Lanes(_) => {
                Err("inkling2 decode: cannot borrow single live state here".into())
            }
        }
    }

    fn lanes(&self) -> Result<&[&'b mut Inkling2GpuState], String> {
        match self {
            Gs::Lanes(ls) => Ok(ls),
            _ => Err("inkling2 lane decode: missing lane states".into()),
        }
    }

    fn check_eager_fault(&mut self, p: usize, rows: usize, visit: usize) -> Result<(), String> {
        match self {
            Gs::Live(g) => g.eager_fault_check(p, rows, visit),
            Gs::Lanes(ls) => {
                for lgs in ls.iter_mut() {
                    let pos = lgs.seq_pos;
                    lgs.eager_fault_check(pos, 1, visit)?;
                }
                Ok(())
            }
            Gs::Frozen(_) => Ok(()),
        }
    }
}

/// Frozen-body overlay of a one-row visit: the staged device position, the
/// visit's FA2 grid width and its fixed destinations (no allocation, no host
/// position, no tag mutation).
pub(crate) struct FrozenVisit<'a> {
    pub pos: &'a GpuTensor,
    pub split_cap: usize,
    /// `[n_embd]` F32 destination of the visit output.
    pub visit_out: &'a GpuTensor,
    /// `[n_embd]` F32 destination of the block push (first visit of a block).
    pub push_dst: Option<&'a GpuTensor>,
}

/// Pre-uploaded gather maps and Q8 positions for one shared multi-lane decode
/// forward ([`forward_lane_rows`]). Row `b` belongs to lane state `b` in
/// [`Gs::Lanes`].
struct LaneRowSet<'a> {
    maps: &'a [RowMaps],
    /// Pre-uploaded `[n]` i32 positions for Q8 KV writes (`None` on F16 KV).
    q8_pos: Option<&'a GpuTensor>,
}

struct BlockCtx<'a> {
    cfg: &'a Inkling2Config,
    gw: &'a Inkling2GpuWeights,
    scratch: &'a PrefillScratch,
    mode: PrefillMode,
    routes: PrefillRoutes,
    rows: usize,
    p: usize,
    /// One-row call: the decode gather maps its attention runs over.
    row_maps: Option<&'a RowMaps>,
    /// Frozen decode body (one row, device position); `None` on every stock path.
    frozen: Option<&'a FrozenVisit<'a>>,
    /// `[rows, 4, n_embd]` F32 tap destination of this block (tapped prefill
    /// only; `None` on every other path).
    taps: Option<&'a GpuTensor>,
    /// Exact verify window (N rows, per-site tile or per-row C1); `None` on
    /// every stock path.
    win: Option<&'a window::WindowCtx<'a>>,
    /// Shared multi-lane decode epoch: per-row states and gather maps; `None`
    /// on every single-sequence path.
    lanes: Option<&'a LaneRowSet<'a>>,
    /// Shared exact window over engine window lanes: each lane's row segment
    /// and journal ([`window::forward_window_lanes`]); `None` elsewhere.
    lane_win: Option<&'a window::LaneWindowSet<'a>>,
    /// Device destination for the last row's unpadded logits (`HeadRows::Last`
    /// only; avoids D2H + H2D round-trip on the engine loop).
    device_head: Option<&'a GpuTensor>,
}

struct VisitOut {
    visit_out: GpuTensor,
    push: Option<GpuTensor>,
}

pub(crate) type Msgs<'a> = (
    &'a [GpuTensor],
    &'a GpuTensor,
    &'a GpuTensor,
    &'a [Inkling2Controller; 4],
);

#[allow(clippy::too_many_arguments)]
fn run_visit_rows(
    gpu: &mut Gpu,
    c: &BlockCtx<'_>,
    layer: &Inkling2GpuLayer,
    x: &GpuTensor,
    blocks: &[GpuTensor],
    visit: usize,
    phys: usize,
    msgs: Option<Msgs<'_>>,
    g: &mut Gs<'_, '_>,
) -> Result<VisitOut, String> {
    let mut ar = Arena::default();
    match visit_body(gpu, c, layer, x, blocks, visit, phys, msgs, g, &mut ar) {
        Ok((vo, push)) => {
            let visit_out = ar.take(vo);
            let push = push.map(|p| ar.take(p));
            ar.free(gpu);
            Ok(VisitOut { visit_out, push })
        }
        Err(e) => {
            ar.free(gpu);
            Err(e)
        }
    }
}

/// Per-lane attention epilogue (K/V short conv + clip + V head-norm + Q/Rel
/// clip + τ scaling + KV cache write) for a shared multi-lane decode epoch.
#[allow(clippy::too_many_arguments)]
fn attn_post_lanes(
    gpu: &mut Gpu,
    cfg: &Inkling2Config,
    layer: &Inkling2GpuLayer,
    states: &[&mut Inkling2GpuState],
    lctx: &LaneRowSet<'_>,
    ar: &mut Arena,
    visit: usize,
    swa: bool,
    q: T,
    r: T,
    k_raw: T,
    v_raw: T,
    dyn_kv: Option<(T, T, usize)>,
) -> Result<(), String> {
    let n = states.len();
    let nh = cfg.n_head;
    let nkv = cfg.n_head_kv;
    let hd = cfg.head_dim;
    let ekv = nkv * hd;
    let eattn = nh * hd;
    let erel = nh * cfg.n_rel;
    let eps = cfg.rms_norm_eps;
    let kv_q8 = states[0].kv_codec.is_q8();
    if matches!(
        states[0].kv_codec,
        Inkling2KvCodec::Q4
            | Inkling2KvCodec::Fwht4Lloyd4
            | Inkling2KvCodec::Fwht3Lloyd3
            | Inkling2KvCodec::Fwht2Lloyd2
    ) {
        return Err("inkling2 lane decode: packed KV codecs are not admitted on lanes".into());
    }
    let kv_f32 = if kv_q8 {
        Some((
            ar.f32(gpu, ekv, "lane_k_conv")?,
            ar.f32(gpu, ekv, "lane_vc")?,
        ))
    } else {
        None
    };
    for b in 0..n {
        let lgs = &*states[b];
        let pos = lgs.seq_pos;
        let ring = lgs.visit_rows[visit];
        if !swa && pos + 1 > ring {
            return Err(format!(
                "inkling2 lane decode: visit {visit} KV overflow at pos {pos} (rows {ring})"
            ));
        }
        check_pre_block_tags(lgs, visit, swa, pos)?;
        let planes_short = if kv_q8 {
            [&lgs.k_cache[visit], &lgs.v_cache[visit]].iter().any(|pl| {
                pl.first()
                    .is_none_or(|t| t.buf.size() < ring * INKLING2_Q8_ROW_BYTES)
            })
        } else {
            (0..nkv).any(|h| {
                [&lgs.k_cache[visit], &lgs.v_cache[visit]]
                    .iter()
                    .any(|c| c.get(h).is_none_or(|t| t.buf.size() < ring * hd * 2))
            })
        };
        if planes_short {
            return Err(format!(
                "inkling2 lane decode: visit {visit} KV cache planes"
            ));
        }
        let qb = view(ar.get(q), b * eattn, &[eattn])?;
        let rb = view(ar.get(r), b * erel, &[erel])?;
        let kb = view(ar.get(k_raw), b * ekv, &[ekv])?;
        let vb = view(ar.get(v_raw), b * ekv, &[ekv])?;
        let dkb = dyn_kv
            .map(|(dk, _, dw)| view(ar.get(dk), b * dw, &[dw]))
            .transpose()?;
        let dvb = dyn_kv
            .map(|(_, dv, dw)| view(ar.get(dv), b * dw, &[dw]))
            .transpose()?;
        let kv16 = if kv_q8 {
            None
        } else {
            let slot = swa_slot(pos, ring);
            let at =
                |t: &GpuTensor| t.buf.as_ptr().wrapping_byte_add(slot * hd * 2) as *const c_void;
            Some(FzKv16 {
                k: std::array::from_fn(|h| lgs.k_cache[visit].get(h).map_or(std::ptr::null(), at)),
                v: std::array::from_fn(|h| lgs.v_cache[visit].get(h).map_or(std::ptr::null(), at)),
                row_ld: 0,
            })
        };
        let post = Inkling2FzAttnPost {
            q: &qb,
            q_scale: &layer.q_clip,
            qk_clip: cfg.qk_clip,
            rel: &rb,
            rel_scale: &layer.rel_clip,
            rel_clip: cfg.rel_clip,
            k_raw: &kb,
            v_raw: &vb,
            k_sw: &layer.k_conv,
            v_sw: &layer.v_conv,
            dyn_kv: match (dyn_kv, dkb.as_ref(), dvb.as_ref()) {
                (Some((_, _, dw)), Some(dk), Some(dv)) => Some((dk, dv, dw)),
                _ => None,
            },
            conv_scale: if swa { 1.0 / 5.0f32.sqrt() } else { 1.0 / 3.0 },
            state: &lgs.conv[visit],
            state_stride: INKLING2_CONV_WIDTH,
            k_off: 0,
            v_off: ekv,
            state_update: true,
            v_eps: eps,
            k_f32: kv_f32.map(|(k, _)| ar.get(k)),
            v_f32: kv_f32.map(|(_, v)| ar.get(v)),
            kv16,
            rows: 1,
            nh,
            nkv,
            tau: lgs.tau_operand(swa),
            pos0: pos,
        };
        hip(gpu.inkling2_fz_attn_post(&post), "lane attention epilogue")?;
        if let Some((k32, v32)) = kv_f32 {
            let pos_buf = lctx
                .q8_pos
                .ok_or("inkling2 lane decode: missing Q8 position buffer")?
                .buf
                .byte_view(b * 4, 4);
            for (src, planes) in [(k32, &lgs.k_cache[visit]), (v32, &lgs.v_cache[visit])] {
                write_q8_row(gpu, &planes[0], ar.get(src), &pos_buf, swa, ring, nkv, hd)?;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn visit_body(
    gpu: &mut Gpu,
    c: &BlockCtx<'_>,
    layer: &Inkling2GpuLayer,
    x: &GpuTensor,
    blocks: &[GpuTensor],
    visit: usize,
    phys: usize,
    msgs: Option<Msgs<'_>>,
    gs: &mut Gs<'_, '_>,
    ar: &mut Arena,
) -> Result<(T, Option<T>), String> {
    let cfg = c.cfg;
    let n = c.rows;
    let p = c.p;
    let e = cfg.n_embd;
    let nh = cfg.n_head;
    let nkv = cfg.n_head_kv;
    let hd = cfg.head_dim;
    let ekv = nkv * hd;
    let eattn = nh * hd;
    let erel = nh * cfg.n_rel;
    let eps = cfg.rms_norm_eps;
    let swa = cfg.swa_layers[phys];
    let ne = n * e;
    // Frozen window overlay (slice 1A): the visit's fixed destinations and grid capacity.
    let fwin = c.win.and_then(|w| w.frozen.as_ref());

    // --- attention inputs: AttnRes mix (visit 0 / phys 0 takes x itself),
    // loop controllers (pass > 0), input norms and the dense AWQ+FWHT
    // producers. Each norm/producer stage is one `inkling2_fz_mix_norm_rot`
    // launch, bitwise the unfused mix / norm / `rotate_x_mq_awq` chain.
    let gemm = c.mode.gemm;
    let ctrl_eps = rdna_compute::inkling2_control::INKLING2_CONTROL_EPS;
    // Norms: SWA applies attn_norm to all three inputs; full layers the three
    // input norms. Identical (input, gamma) pairs are normalized once.
    let (wq_n, wk_n, wv_n) = if swa {
        let an = layer
            .attn_norm
            .as_ref()
            .ok_or("inkling2 prefill: SWA layer missing attn_norm")?;
        (an, an, an)
    } else {
        match (
            &layer.q_input_norm,
            &layer.k_input_norm,
            &layer.v_input_norm,
        ) {
            (Some(a), Some(b), Some(cc)) => (a, b, cc),
            _ => return Err("inkling2 prefill: full layer missing input norms".into()),
        }
    };
    // Producer outputs: Q, shared with Rel and gate when their AWQ sidecars
    // match (`qrg_awq_shared`), K and V. Normed inputs: Q's feeds the sinks;
    // full layers' dynamic K/V taps read the normed K/V inputs. On the blocked
    // A8 dense route (`q8`) a producer output is its `block_i8_128` sidecar
    // (`[e/128, n]` records) rather than F32 rows: nothing else reads the F32
    // `x_rot` rows, so they are never written.
    let q8 = dense_q8_route(gpu, c, layer, n, e, eattn);
    let rot_len = if q8 { fz_q8_bytes(n, e) / 4 } else { ne };
    let shared = layer.qrg_awq_shared;
    let rot_q = ar.f32(gpu, rot_len, "rot_q")?;
    let qi = ar.f32(gpu, ne, "q_in")?;
    let ai = AttnIn {
        swa,
        gammas: [wq_n, wk_n, wv_n],
        qi,
        ki: if swa { qi } else { ar.f32(gpu, ne, "k_in")? },
        vi: if swa { qi } else { ar.f32(gpu, ne, "v_in")? },
        rot_q,
        rot_r: if shared {
            rot_q
        } else {
            ar.f32(gpu, rot_len, "rot_r")?
        },
        rot_g: if shared {
            rot_q
        } else {
            ar.f32(gpu, rot_len, "rot_gate")?
        },
        rot_k: ar.f32(gpu, rot_len, "rot_k")?,
        rot_v: ar.f32(gpu, rot_len, "rot_v")?,
    };
    let (ki, vi, rot_r, rot_g, rot_k, rot_v) =
        (ai.ki, ai.vi, ai.rot_r, ai.rot_g, ai.rot_k, ai.rot_v);
    // Pass > 0: controller gate inputs `[n, 2e]` (gamma-less normed cur | msg)
    // of the q, k, v and FFN controllers, written by the mixes below.
    let gates: Vec<T> = if msgs.is_some() {
        (0..4)
            .map(|_| ar.f32(gpu, n * 2 * e, "ctrl_gate"))
            .collect::<Result<_, _>>()?
    } else {
        Vec::new()
    };
    let (msg_buf, attn_mixed) = match (&msgs, phys) {
        (Some(_), 0) => return Err("inkling2 prefill: phys 0 has no base".into()),
        (Some(_), _) => (
            Some(ar.push(view(&c.scratch.msg, 0, &[4 * ne])?)),
            Some(ar.f32(gpu, 3 * ne, "attn_mix")?),
        ),
        (None, _) => (None, None),
    };
    let attn_query = if phys == 0 {
        None
    } else {
        let aq = layer.attn_query.as_ref().ok_or_else(|| {
            format!("inkling2 prefill: visit {visit} phys {phys} missing attn_query")
        })?;
        let total = aq.buf.size() / 4;
        if total % e != 0 {
            return Err(format!(
                "inkling2 prefill: attn_query len {total} not a multiple of {e}"
            ));
        }
        Some((aq, if total / e >= 3 { 3 } else { 1 }))
    };
    let states: Vec<&GpuTensor> = blocks.iter().chain(std::iter::once(x)).collect();
    match (&msgs, attn_query) {
        (None, None) => {
            let rows = role_rows(1, ai.roles(ar, layer, [0, 0, 0])?, e, eps);
            fz_roles(gpu, q8, &[x], None, &rows, n, e, eps)?
        }
        (None, Some((aq, qr))) => {
            let src = if qr >= 3 { [0, 1, 2] } else { [0, 0, 0] };
            let rows = role_rows(qr, ai.roles(ar, layer, src)?, e, eps);
            fz_roles(gpu, q8, &states, Some(aq), &rows, n, e, eps)?
        }
        (Some((bank, prev_out, cross, ctrls)), Some((aq, qr))) => {
            if cross.buf.size() / 4 < 4 * e {
                return Err(format!(
                    "inkling2 prefill: cross len {} < 4*{e}",
                    cross.buf.size() / 4
                ));
            }
            let (msg_buf, attn_mixed) = (msg_buf.unwrap(), attn_mixed.unwrap());
            let gate_half =
                |j: usize, half: usize| view(ar.get(gates[j]), half * e, &[n * 2 * e - e]);
            // Attention mix: raw bases (the blends' `cur`) + gamma-less norms
            // into the controllers' cur halves.
            let cur_halves = (0..3)
                .map(|j| gate_half(j, 0))
                .collect::<Result<Vec<_>, _>>()?;
            let bases = (0..qr)
                .map(|j| view(ar.get(attn_mixed), j * ne, &[n, e]))
                .collect::<Result<Vec<_>, _>>()?;
            let rows_a: Vec<FzRow<'_>> = (0..qr)
                .map(|j| FzRow {
                    raw: Some((&bases[j], e)),
                    targets: if qr >= 3 {
                        vec![nogamma_target(&cur_halves[j], ctrl_eps, 2 * e)]
                    } else {
                        cur_halves
                            .iter()
                            .map(|h| nogamma_target(h, ctrl_eps, 2 * e))
                            .collect()
                    },
                })
                .collect();
            fz(gpu, &states, Some(aq), &rows_a, n, e, eps)?;
            // Message mix: raw messages + norms into the msg halves (FFN's included).
            let msg_halves = (0..4)
                .map(|j| gate_half(j, 1))
                .collect::<Result<Vec<_>, _>>()?;
            let msgs_v = (0..4)
                .map(|j| view(ar.get(msg_buf), j * ne, &[n, e]))
                .collect::<Result<Vec<_>, _>>()?;
            let rows_m: Vec<FzRow<'_>> = (0..4)
                .map(|j| FzRow {
                    raw: Some((&msgs_v[j], e)),
                    targets: vec![nogamma_target(&msg_halves[j], ctrl_eps, 2 * e)],
                })
                .collect();
            let mstates: Vec<&GpuTensor> = bank.iter().chain(std::iter::once(*prev_out)).collect();
            fz(gpu, &mstates, Some(cross), &rows_m, n, e, eps)?;
            let rank = cfg.loop_cfg.gate_rank;
            let ins: Vec<CtrlIn<'_>> = (0..3)
                .map(|j| (&bases[if qr >= 3 { j } else { 0 }], &msgs_v[j], &ctrls[j]))
                .collect();
            let outs = control_rows(gpu, ar, &ins, &gates[..3], e, rank, n, gemm)?;
            let outs_v = outs
                .iter()
                .map(|&o| view(ar.get(o), 0, &[n, e]))
                .collect::<Result<Vec<_>, _>>()?;
            let srcs: Vec<&GpuTensor> = outs_v.iter().collect();
            let rows = role_rows(3, ai.roles(ar, layer, [0, 1, 2])?, e, eps);
            fz_roles(gpu, q8, &srcs, None, &rows, n, e, eps)?;
        }
        (Some(_), None) => return Err("inkling2 prefill: phys 0 has no base".into()),
    }
    // Projections. One row (gfx1201): q, k, v, rel and the output gate in one
    // launch, each bitwise its singleton GEMV.
    let q = ar.f32(gpu, n * eattn, "q")?;
    // The four raw conv producers (k, v, attention-out, MoE) are the journal's
    // `Raw8` payload when the window records it (`window::raw_stream`).
    let k_raw = window::raw_stream(gpu, c, ar, visit, 0, "k_raw")?;
    let v_raw = window::raw_stream(gpu, c, ar, visit, 1, "v_raw")?;
    let r = ar.f32(gpu, n * erel, "r")?;
    let gate = ar.f32(gpu, n * eattn, "gate")?;
    let projs = [
        (&layer.wq, rot_q, q),
        (&layer.wk, rot_k, k_raw),
        (&layer.wv, rot_v, v_raw),
        (&layer.wr, rot_r, r),
        (&layer.wgate, rot_g, gate),
    ];
    let one_row_proj = n == 1 && one_row_glue(&gpu.arch_caps).segs && c.win.is_none();
    if let Some(w) = c.win {
        let ps: Vec<_> = projs
            .iter()
            .map(|&(wt, x, y)| (wt, ar.get(x), ar.get(y)))
            .collect();
        window::dense_group(gpu, w.dense, w.sites.dense, &ps, n)?;
    } else if c.lanes.is_some() {
        let ps: Vec<_> = projs
            .iter()
            .map(|&(wt, x, y)| (wt, ar.get(x), ar.get(y)))
            .collect();
        window::dense_group(gpu, WindowDense::PmTile, true, &ps, n)?;
    } else if one_row_proj {
        let ps: Vec<_> = projs
            .iter()
            .map(|&(w, x, y)| (w, ar.get(x), ar.get(y)))
            .collect();
        gemv_one_row(gpu, &ps)?;
    } else {
        for &(w, x, y) in &projs[..4] {
            if q8 {
                linear_q8(gpu, w, ar.get(x), ar.get(y), n)?;
            } else {
                linear_rot(gpu, w, ar.get(x), ar.get(y), n, gemm)?;
            }
        }
    }
    // Dynamic conv taps (full layers).
    let dyn_kv = if swa {
        None
    } else {
        let (kp, vp) = match (&layer.k_proj, &layer.v_proj) {
            (Some(a), Some(b)) => (a, b),
            _ => return Err("inkling2 prefill: full layer missing k/v proj".into()),
        };
        let dw = nkv * cfg.conv_kernel;
        let dk = ar.f32(gpu, n * dw, "dyn_k")?;
        let dv = ar.f32(gpu, n * dw, "dyn_v")?;
        proj_rows(
            gpu,
            &[(kp, ar.get(ki), ar.get(dk)), (vp, ar.get(vi), ar.get(dv))],
            dw,
            e,
            n,
            gemm,
        )?;
        Some((dk, dv, dw))
    };
    // Sinks `[n, nh]`.
    let sinks = ar.f32(gpu, n * nh, "sinks")?;
    proj_rows(
        gpu,
        &[(&layer.sink, ar.get(qi), ar.get(sinks))],
        nh,
        e,
        n,
        gemm,
    )?;
    // Attention epilogue + attention.
    let attn_heads = ar.f32(gpu, n * eattn, "attn_heads")?;
    if let Some(lctx) = c.lanes {
        let lstates = gs.lanes()?;
        attn_post_lanes(
            gpu, cfg, layer, lstates, lctx, ar, visit, swa, q, r, k_raw, v_raw, dyn_kv,
        )?;
        for b in 0..n {
            attn_one_row(
                gpu,
                cfg,
                layer,
                lstates[b],
                ar,
                &lctx.maps[b],
                b,
                visit,
                q,
                r,
                sinks,
                attn_heads,
            )?;
        }
    } else if let Some(lw) = c.lane_win {
        window::attn_lanes(
            gpu,
            c,
            layer,
            gs.lanes()?,
            lw,
            ar,
            visit,
            swa,
            [q, r, k_raw, v_raw, sinks, attn_heads],
            dyn_kv,
        )?;
    } else {
        let ring = gs.visit_rows[visit];
        if c.frozen.is_none() && !swa && p + n > ring {
            return Err(format!(
                "inkling2 prefill: visit {visit} KV overflow at pos {} (rows {ring})",
                p + n - 1
            ));
        }
        // K/V convs (static on SWA; plus the dynamic taps on full layers), K clip,
        // V head-norm, the K/V stores and the Q / Rel clips: one launch. Where the
        // K/V land: the cache slot (one-row block, committed before its decode
        // attention), F16 staging planes (blocked attention, committed after it)
        // or F32 rows (row-exact attention writes them per row).
        let one_row = c.mode.blocked_attn && (c.row_maps.is_some() || c.frozen.is_some());
        if c.mode.blocked_attn && c.frozen.is_none() && fwin.is_none() {
            check_pre_block_tags(gs, visit, swa, p)?;
        }
        let kv_q8 = gs.kv_codec.is_q8();
        let kv_packed = matches!(
            gs.kv_codec,
            Inkling2KvCodec::Q4 | Inkling2KvCodec::Fwht4Lloyd4
        );
        let row_bytes = gs.kv_codec.kv_row_bytes(hd);
        let plane = nkv * n * hd;
        let staged = if c.mode.blocked_attn && !one_row {
            Some(if kv_q8 {
                // Q8 stage: the block rows as a Q8_0 plane (row i = block row i,
                // 1088 B each), written by the shared batched writer.
                (
                    ar.alloc(gpu, &[n * INKLING2_Q8_ROW_BYTES], DType::Raw, "k_stage")?,
                    ar.alloc(gpu, &[n * INKLING2_Q8_ROW_BYTES], DType::Raw, "v_stage")?,
                )
            } else if kv_packed {
                // Q4 stage: head-major packed planes in one Raw allocation,
                // quantized from the producer's F32 rows after the epilogue.
                (
                    ar.alloc(gpu, &[nkv * n * row_bytes], DType::Raw, "k_stage")?,
                    ar.alloc(gpu, &[nkv * n * row_bytes], DType::Raw, "v_stage")?,
                )
            } else {
                (
                    ar.alloc(gpu, &[plane], DType::F16, "k_stage")?,
                    ar.alloc(gpu, &[plane], DType::F16, "v_stage")?,
                )
            })
        } else {
            None
        };
        // F32 K/V rows: the row-exact attention writes them per row; a Q8 load's
        // blocked and one-row sites also take the producer's F32 rows to the
        // shared Q8_0 writers (one quantization of the F32 value, no F16 hop).
        let kv_f32 = if !c.mode.blocked_attn || kv_q8 || kv_packed {
            Some((ar.f32(gpu, n * ekv, "k_conv")?, ar.f32(gpu, n * ekv, "vc")?))
        } else {
            None
        };
        let kv16 = if kv_q8 || kv_packed {
            None
        } else if one_row {
            // Frozen decode passes the plane BASES: the device forms the slot.
            let slot = if c.frozen.is_some() {
                0
            } else {
                swa_slot(p, ring)
            };
            let at =
                |t: &GpuTensor| t.buf.as_ptr().wrapping_byte_add(slot * hd * 2) as *const c_void;
            Some(FzKv16 {
                k: std::array::from_fn(|h| gs.k_cache[visit].get(h).map_or(std::ptr::null(), at)),
                v: std::array::from_fn(|h| gs.v_cache[visit].get(h).map_or(std::ptr::null(), at)),
                row_ld: 0,
            })
        } else {
            staged.map(|(ks, vs)| {
                let at = |t: T, h: usize| {
                    ar.get(t).buf.as_ptr().wrapping_byte_add(h * n * hd * 2) as *const c_void
                };
                FzKv16 {
                    k: std::array::from_fn(|h| if h < nkv { at(ks, h) } else { std::ptr::null() }),
                    v: std::array::from_fn(|h| if h < nkv { at(vs, h) } else { std::ptr::null() }),
                    row_ld: hd,
                }
            })
        };
        let planes_short = one_row
            && if kv_q8 {
                [&gs.k_cache[visit], &gs.v_cache[visit]].iter().any(|pl| {
                    pl.first()
                        .is_none_or(|t| t.buf.size() < ring * INKLING2_Q8_ROW_BYTES)
                })
            } else if kv_packed {
                (0..nkv).any(|h| {
                    [&gs.k_cache[visit], &gs.v_cache[visit]]
                        .iter()
                        .any(|c| c.get(h).is_none_or(|t| t.buf.size() < ring * row_bytes))
                })
            } else {
                (0..nkv).any(|h| {
                    [&gs.k_cache[visit], &gs.v_cache[visit]]
                        .iter()
                        .any(|c| c.get(h).is_none_or(|t| t.buf.size() < ring * hd * 2))
                })
            };
        if planes_short {
            return Err(format!("inkling2 prefill: visit {visit} KV cache planes"));
        }
        let post = Inkling2FzAttnPost {
            q: ar.get(q),
            q_scale: &layer.q_clip,
            qk_clip: cfg.qk_clip,
            rel: ar.get(r),
            rel_scale: &layer.rel_clip,
            rel_clip: cfg.rel_clip,
            k_raw: ar.get(k_raw),
            v_raw: ar.get(v_raw),
            k_sw: &layer.k_conv,
            v_sw: &layer.v_conv,
            dyn_kv: dyn_kv.map(|(dk, dv, dw)| (ar.get(dk), ar.get(dv), dw)),
            conv_scale: if swa { 1.0 / 5.0f32.sqrt() } else { 1.0 / 3.0 },
            state: &gs.conv[visit],
            state_stride: INKLING2_CONV_WIDTH,
            k_off: 0,
            v_off: ekv,
            state_update: n == 1,
            v_eps: eps,
            k_f32: kv_f32.map(|(k, _)| ar.get(k)),
            v_f32: kv_f32.map(|(_, v)| ar.get(v)),
            kv16,
            rows: n,
            nh,
            nkv,
            // Full visits: clipped Q/Rel of row `p + b` (frozen decode: the
            // device position) times the load's τ table at and past the floor.
            tau: gs.tau_operand(swa),
            // The frozen window reads its rows' positions on the device (`pos[b]`).
            pos0: if fwin.is_some() { 0 } else { p },
        };
        hip(
            match (c.frozen, fwin) {
                (Some(f), _) => gpu.inkling2_fz_attn_post_decode(
                    &post,
                    Inkling2DecodeAddr {
                        pos: f.pos,
                        ring_rows: ring as u32,
                    },
                ),
                (None, Some(_)) => gpu.inkling2_fz_attn_post_window(
                    &post,
                    &c.win.expect("frozen window overlay without a window").pos,
                ),
                (None, None) => gpu.inkling2_fz_attn_post(&post),
            },
            "attention epilogue",
        )?;
        // Q8 KV: the producer left the F32 K/V rows; the shared writers quantize
        // them once into the cache slot (one-row block: the host position, or the
        // frozen body's device position) or the block's Q8 stage plane.
        if kv_q8 && c.mode.blocked_attn {
            let (k32, v32) = kv_f32.ok_or("inkling2 prefill: Q8 KV needs the F32 K/V rows")?;
            if let Some(f) = c.frozen {
                for (src, planes) in [(k32, &gs.k_cache[visit]), (v32, &gs.v_cache[visit])] {
                    write_q8_row(gpu, &planes[0], ar.get(src), &f.pos.buf, swa, ring, nkv, hd)?;
                }
            } else if one_row {
                let pos_t = ar.push(upload_pooled_raw(
                    gpu,
                    &(p as i32).to_le_bytes(),
                    "kv position",
                )?);
                for (src, planes) in [(k32, &gs.k_cache[visit]), (v32, &gs.v_cache[visit])] {
                    write_q8_row(
                        gpu,
                        &planes[0],
                        ar.get(src),
                        &ar.get(pos_t).buf,
                        swa,
                        ring,
                        nkv,
                        hd,
                    )?;
                }
            } else if let Some((ks, vs)) = staged {
                // The frozen window keeps the immutable `[0..N)` stage-row indices in its arena;
                // the eager window uploads them here.
                let uploaded;
                let idx: &GpuTensor = match fwin {
                    Some(f) => f.q8_rows,
                    None => {
                        let rows_idx: Vec<u8> =
                            (0..n as i32).flat_map(|i| i.to_le_bytes()).collect();
                        uploaded = ar.push(upload_pooled_raw(gpu, &rows_idx, "kv stage rows")?);
                        ar.get(uploaded)
                    }
                };
                for (src, dst) in [(k32, ks), (v32, vs)] {
                    hip(
                        gpu.kv_cache_write_q8_0_batched(ar.get(dst), ar.get(src), idx, nkv, hd, n),
                        "kv q8 stage write",
                    )?;
                }
            }
        }
        // Packed KV (Q4/fwht4): the producer left the F32 K/V rows; the packed
        // writer quantizes them into the cache slot (one-row block) or the
        // block's head-major stage planes (blocked attention, committed after).
        // The frozen decode route stays F16-only (its own admission refuses
        // packed codecs), so fail closed here rather than read unwritten rows.
        if kv_packed && c.mode.blocked_attn {
            if c.frozen.is_some() {
                return Err("inkling2 prefill: packed KV on the frozen decode route".into());
            }
            let (k32, v32) = kv_f32.ok_or("inkling2 prefill: packed KV needs the F32 K/V rows")?;
            if one_row {
                crate::gpu_forward::launch_kv_write_packed_batched(
                    gpu,
                    gs.kv_codec,
                    ar.get(k32),
                    ar.get(v32),
                    &gs.k_cache[visit],
                    &gs.v_cache[visit],
                    swa_slot(p, ring),
                    row_bytes,
                )?;
            } else if let Some((ks, vs)) = staged {
                let planes = |t: T| {
                    (0..nkv)
                        .map(|h| ar.get(t).sub_offset(h * n * row_bytes, n * row_bytes))
                        .collect::<Vec<_>>()
                };
                crate::gpu_forward::launch_kv_write_packed_rows(
                    gpu,
                    gs.kv_codec,
                    ar.get(k32),
                    ar.get(v32),
                    &planes(ks),
                    &planes(vs),
                    n,
                    row_bytes,
                )?;
            }
        }
        // Attention.
        if let Some(f) = c.frozen {
            attn_one_row_pos(gpu, cfg, layer, gs, f, visit, ar, q, r, sinks, attn_heads)?;
        } else {
            match (c.row_maps, staged, kv_f32) {
                (_, Some(st), _) if c.win.is_some() => window::attn_rows(
                    gpu,
                    cfg,
                    layer,
                    &**gs,
                    ar,
                    c.win.expect("window"),
                    &c.win.expect("window").pos,
                    visit,
                    p,
                    n,
                    q,
                    r,
                    sinks,
                    st,
                    attn_heads,
                )?,
                (Some(maps), _, _) if one_row => attn_one_row(
                    gpu, cfg, layer, gs, ar, maps, 0, visit, q, r, sinks, attn_heads,
                )?,
                (_, Some(st), _) => attn_blocked(
                    gpu,
                    cfg,
                    layer,
                    gs.live()?,
                    ar,
                    visit,
                    swa,
                    p,
                    n,
                    q,
                    r,
                    sinks,
                    st,
                    attn_heads,
                )?,
                (_, _, Some((k_conv, vc))) => attn_row_exact(
                    gpu,
                    cfg,
                    layer,
                    gs.live()?,
                    ar,
                    visit,
                    swa,
                    p,
                    n,
                    q,
                    r,
                    sinks,
                    k_conv,
                    vc,
                    attn_heads,
                )?,
                _ => return Err("inkling2 prefill: no attention route".into()),
            }
        }
    }
    // Output gate (sigmoid · mul folded into the `wo` producer), projection,
    // post conv + residual.
    if !one_row_proj && c.win.is_none() && c.lanes.is_none() {
        if q8 {
            linear_q8(gpu, &layer.wgate, ar.get(rot_g), ar.get(gate), n)?;
        } else {
            linear_rot(gpu, &layer.wgate, ar.get(rot_g), ar.get(gate), n, gemm)?;
        }
    }
    let rot_o = ar.f32(
        gpu,
        if q8 {
            fz_q8_bytes(n, eattn) / 4
        } else {
            n * eattn
        },
        "rot_o",
    )?;
    let wo_awq = layer
        .wo
        .awq_scale
        .as_ref()
        .ok_or("inkling2 prefill: wo without its AWQ sidecar")?;
    if q8 {
        hip(
            gpu.inkling2_fz_gate_rot_q8(
                ar.get(attn_heads),
                ar.get(gate),
                wo_awq,
                ar.get(rot_o),
                eattn,
                n,
            ),
            "gate producer a8",
        )?;
    } else {
        hip(
            gpu.inkling2_fz_gate_rot(
                ar.get(attn_heads),
                ar.get(gate),
                wo_awq,
                ar.get(rot_o),
                eattn,
                n,
            ),
            "gate producer",
        )?;
    }
    let wo_out = window::raw_stream(gpu, c, ar, visit, 2, "wo_out")?;
    // The frozen decode folds the post conv + residual into the o GEMV
    // (`inkling2_fz_gemv_conv_res`, bitwise the two launches below) on the
    // exact cards whose [`one_row_glue`] selects it.
    // `q8` needs n > 1 and no frozen state, so it never meets `fold_o`.
    let fold_o = c.frozen.is_some() && one_row_proj && one_row_glue(&gpu.arch_caps).conv_res;
    if q8 {
        linear_q8(gpu, &layer.wo, ar.get(rot_o), ar.get(wo_out), n)?;
    } else if let Some(w) = c.win {
        window::dense_single(
            gpu,
            w.dense,
            w.sites.dense,
            &layer.wo,
            ar.get(rot_o),
            ar.get(wo_out),
            n,
        )?;
    } else if c.lanes.is_some() {
        window::dense_single(
            gpu,
            WindowDense::PmTile,
            true,
            &layer.wo,
            ar.get(rot_o),
            ar.get(wo_out),
            n,
        )?;
    } else if !fold_o {
        linear_rot(gpu, &layer.wo, ar.get(rot_o), ar.get(wo_out), n, gemm)?;
    }
    // AttnRes bookkeeping: first visit of a block pushes x and takes the
    // conv output as cur; the others add it to x.
    let has_push = phys % cfg.attn_res_block == 0;
    let push = if has_push {
        match (c.frozen, fwin) {
            (Some(f), _) => {
                let dst = f
                    .push_dst
                    .ok_or("inkling2 decode: push visit without a bank destination")?;
                dup_into(gpu, x, dst, ne)?;
                Some(ar.push(view(dst, 0, &[ne])?))
            }
            (None, Some(f)) => {
                let dst = f
                    .push_dst
                    .ok_or("inkling2 window: push visit without a bank destination")?;
                dup_into(gpu, x, dst, ne)?;
                Some(ar.push(view(dst, 0, &[ne])?))
            }
            (None, None) => {
                let t = dup(gpu, x, ne, "block push")?;
                Some(ar.push(t))
            }
        }
    } else {
        None
    };
    let cur = ar.f32(gpu, ne, "cur")?;
    let res = if has_push { None } else { Some(x) };
    if c.lanes.is_some() {
        let lstates = gs.lanes()?;
        for b in 0..n {
            let wo_b = view(ar.get(wo_out), b * e, &[e])?;
            let res_b = res.map(|t| view(t, b * e, &[e])).transpose()?;
            let cur_b = view(ar.get(cur), b * e, &[e])?;
            hip(
                gpu.inkling2_fz_conv_res(
                    &wo_b,
                    &layer.attn_post_conv,
                    &lstates[b].conv[visit],
                    INKLING2_CONV_WIDTH,
                    2 * ekv,
                    e,
                    1.0 / 5.0f32.sqrt(),
                    res_b.as_ref(),
                    &cur_b,
                    1,
                    true,
                ),
                "attn post conv (lane)",
            )?;
        }
    } else if let Some(lw) = c.lane_win {
        window::conv_res_lanes(
            gpu,
            gs.lanes()?,
            lw,
            ar,
            visit,
            (wo_out, &layer.attn_post_conv, 2 * ekv),
            e,
            res,
            cur,
            "attn post conv (window lane)",
        )?;
    } else if fold_o {
        let wo = &layer.wo;
        if wo.gpu_dtype != DType::MQ4G256V2 || wo.awq_scale.is_none() || wo.m != e {
            return Err(format!(
                "inkling2 decode: folded o needs MQ4G256V2 + AWQ with m {e}, got {:?} m {}",
                wo.gpu_dtype, wo.m
            ));
        }
        hip(
            gpu.inkling2_fz_gemv_conv_res(
                &wo.buf,
                wo.m,
                wo.k,
                ar.get(rot_o),
                ar.get(wo_out),
                &layer.attn_post_conv,
                &gs.conv[visit],
                INKLING2_CONV_WIDTH,
                2 * ekv,
                1.0 / 5.0f32.sqrt(),
                res,
                ar.get(cur),
            ),
            "o projection + attn post conv",
        )?;
    } else {
        hip(
            gpu.inkling2_fz_conv_res(
                ar.get(wo_out),
                &layer.attn_post_conv,
                &gs.conv[visit],
                INKLING2_CONV_WIDTH,
                2 * ekv,
                e,
                1.0 / 5.0f32.sqrt(),
                res,
                ar.get(cur),
                n,
                n == 1,
            ),
            "attn post conv",
        )?;
    }
    // --- MoE: mix over blocks + push + cur, control (pass > 0), norm ---
    if layer.mlp_query.buf.size() / 4 != e {
        return Err(format!(
            "inkling2 prefill: mlp_query len {} != {e}",
            layer.mlp_query.buf.size() / 4
        ));
    }
    // Mix, then the FFN norm (no controller) or the gamma-less controller
    // input norm into the FFN controller's cur half (pass > 0), one launch.
    let ffn_normed = ar.f32(gpu, ne, "ffn_normed")?;
    let ffn_mixed = match msgs {
        Some(_) => Some(ar.f32(gpu, ne, "ffn_mix")?),
        None => None,
    };
    {
        let mut states: Vec<&GpuTensor> = blocks.iter().collect();
        if let Some(pi) = push {
            states.push(ar.get(pi));
        }
        states.push(ar.get(cur));
        let cur_half = match &ffn_mixed {
            Some(_) => Some(view(ar.get(gates[3]), 0, &[n * 2 * e - e])?),
            None => None,
        };
        let row = match (ffn_mixed, &cur_half) {
            (Some(fm), Some(h)) => FzRow {
                raw: Some((ar.get(fm), e)),
                targets: vec![FzTarget {
                    gamma: None,
                    eps: ctrl_eps,
                    out: Some((h, 2 * e)),
                    rots: Vec::new(),
                }],
            },
            _ => FzRow {
                raw: None,
                targets: vec![FzTarget {
                    gamma: Some(&layer.mlp_norm),
                    eps,
                    out: Some((ar.get(ffn_normed), e)),
                    rots: Vec::new(),
                }],
            },
        };
        fz(gpu, &states, Some(&layer.mlp_query), &[row], n, e, eps)?;
    }
    if let (Some((_, _, _, ctrls)), Some(m), Some(fm)) = (&msgs, msg_buf, ffn_mixed) {
        let m3 = view(ar.get(m), 3 * ne, &[n, e])?;
        let fmv = view(ar.get(fm), 0, &[n, e])?;
        let ins: [CtrlIn<'_>; 1] = [(&fmv, &m3, &ctrls[3])];
        let ffn_in = control_rows(
            gpu,
            ar,
            &ins,
            &gates[3..],
            e,
            cfg.loop_cfg.gate_rank,
            n,
            gemm,
        )?[0];
        let inp = view(ar.get(ffn_in), 0, &[n, e])?;
        let row = FzRow {
            raw: None,
            targets: vec![FzTarget {
                gamma: Some(&layer.mlp_norm),
                eps,
                out: Some((ar.get(ffn_normed), e)),
                rots: Vec::new(),
            }],
        };
        fz(gpu, &[&inp], None, &[row], n, e, eps)?;
    }
    // Router + top-8.
    let n_exp = cfg.n_experts;
    let k_top = cfg.n_expert_used;
    let router_logits = ar.f32(gpu, n * n_exp, "router_logits")?;
    // Fused exact chain (gfx1201 blocked A8 prefill, V2 change 13): the F16
    // projection, score, ordered top-8 and scatter maps come from one launch in
    // `experts_rows`; the logits are not produced.
    let fused = c.win.is_none()
        && c.frozen.is_none()
        && gemm
        && c.mode.grouped
        && c.routes.experts == PrefillActTier::A8
        && gpu.flags.gfx12_producer_quant_fused_enabled()
        && layer.router.gpu_dtype == DType::F16
        && layer.router.m == n_exp
        && layer.router.k == e
        && k_top == 8
        && layer.router_bias.is_some()
        && gpu.inkling2_router_prefill_fused_admitted(
            &layer.router.buf,
            ar.get(ffn_normed),
            n_exp,
            e,
            n,
            k_top,
        );
    if !fused {
        router_rows(
            gpu,
            &layer.router,
            &view(ar.get(ffn_normed), 0, &[n, e])?,
            ar.get(router_logits),
            n,
            gemm,
        )?;
    }
    let topk_idx = ar.f32(gpu, n * k_top, "topk_idx")?;
    let topk_w = ar.f32(gpu, n * k_top, "topk_w")?;
    let moe_raw = window::raw_stream(gpu, c, ar, visit, 3, "moe_raw")?;
    let route = Route {
        logits: router_logits,
        idx: topk_idx,
        w: topk_w,
        fused,
    };
    match c.win {
        Some(w) => window::experts(gpu, c, w, layer, ar, ffn_normed, route, moe_raw)?,
        None => experts_rows(gpu, c, layer, ar, ffn_normed, route, moe_raw)?,
    }
    let visit_out = match (c.frozen, fwin) {
        (Some(f), _) => ar.push(view(f.visit_out, 0, &[ne])?),
        (None, Some(f)) => ar.push(view(f.visit_out, 0, &[ne])?),
        (None, None) => ar.f32(gpu, ne, "visit_out")?,
    };
    if c.lanes.is_some() {
        let lstates = gs.lanes()?;
        for b in 0..n {
            let moe_b = view(ar.get(moe_raw), b * e, &[e])?;
            let cur_b = view(ar.get(cur), b * e, &[e])?;
            let vo_b = view(ar.get(visit_out), b * e, &[e])?;
            hip(
                gpu.inkling2_fz_conv_res(
                    &moe_b,
                    &layer.mlp_post_conv,
                    &lstates[b].conv[visit],
                    INKLING2_CONV_WIDTH,
                    2 * ekv + e,
                    e,
                    1.0 / 5.0f32.sqrt(),
                    Some(&cur_b),
                    &vo_b,
                    1,
                    true,
                ),
                "moe post conv (lane)",
            )?;
        }
    } else if let Some(lw) = c.lane_win {
        let lstates = gs.lanes()?;
        window::conv_res_lanes(
            gpu,
            lstates,
            lw,
            ar,
            visit,
            (moe_raw, &layer.mlp_post_conv, 2 * ekv + e),
            e,
            Some(ar.get(cur)),
            visit_out,
            "moe post conv (window lane)",
        )?;
        window::conv_history_lanes(
            gpu,
            lstates,
            lw,
            ar,
            visit,
            [
                (k_raw, 0, ekv),
                (v_raw, ekv, ekv),
                (wo_out, 2 * ekv, e),
                (moe_raw, 2 * ekv + e, e),
            ],
        )?;
    } else {
        hip(
            gpu.inkling2_fz_conv_res(
                ar.get(moe_raw),
                &layer.mlp_post_conv,
                &gs.conv[visit],
                INKLING2_CONV_WIDTH,
                2 * ekv + e,
                e,
                1.0 / 5.0f32.sqrt(),
                Some(ar.get(cur)),
                ar.get(visit_out),
                n,
                n == 1,
            ),
            "moe post conv",
        )?;
        // A multi-row visit advances its four conv histories once every conv has
        // read the old ones (a one-row visit shifted them in its conv launches).
        if n > 1 {
            hip(
                gpu.inkling2_fz_conv_state(
                    &[
                        (ar.get(k_raw), 0, ekv),
                        (ar.get(v_raw), ekv, ekv),
                        (ar.get(wo_out), 2 * ekv, e),
                        (ar.get(moe_raw), 2 * ekv + e, e),
                    ],
                    &gs.conv[visit],
                    INKLING2_CONV_WIDTH,
                    n,
                ),
                "conv history",
            )?;
            // `Snapshots` encoding only: `Raw8` keeps the producers' rows instead.
            if let Some(j) = c.win.and_then(|w| w.journal.as_ref()).filter(|j| !j.raw8) {
                window::journal_conv(
                    gpu,
                    j,
                    visit,
                    &[
                        (ar.get(k_raw), 0, ekv),
                        (ar.get(v_raw), ekv, ekv),
                        (ar.get(wo_out), 2 * ekv, e),
                        (ar.get(moe_raw), 2 * ekv + e, e),
                    ],
                    n,
                )?;
            }
        }
    }
    Ok((visit_out, push))
}

/// Row-exact attention: the singleton KV write, gather map, relative bias and
/// decode attention, one row at a time in position order.
#[allow(clippy::too_many_arguments)]
fn attn_row_exact(
    gpu: &mut Gpu,
    cfg: &Inkling2Config,
    layer: &Inkling2GpuLayer,
    gs: &mut Inkling2GpuState,
    ar: &mut Arena,
    visit: usize,
    swa: bool,
    p: usize,
    n: usize,
    q: T,
    r: T,
    sinks: T,
    k_conv: T,
    vc: T,
    attn_heads: T,
) -> Result<(), String> {
    let nh = cfg.n_head;
    let nkv = cfg.n_head_kv;
    let hd = cfg.head_dim;
    let ekv = nkv * hd;
    let eattn = nh * hd;
    let erel = nh * cfg.n_rel;
    let rows = gs.visit_rows[visit];
    for i in 0..n {
        let pos = p + i;
        let wpos = if swa { swa_slot(pos, rows) } else { pos };
        // Tags and cursors are published once per block (`drive_block`): the
        // block's own rows `p..` are staged, not read from the tags.
        let (slots, dists) = swa_gather_map(&gs.visit_pos_tags[visit], p, pos, rows)?;
        let n_kv = slots.len();
        let dist_bytes: Vec<u8> = dists.iter().flat_map(|d| d.to_le_bytes()).collect();
        let dist = hip(gpu.upload_raw(&dist_bytes, &[dist_bytes.len()]), "dist")?;
        let di = ar.push(dist);
        let slot_bytes: Vec<u8> = slots.iter().flat_map(|s| s.to_le_bytes()).collect();
        let slot_buf = hip(gpu.upload_raw(&slot_bytes, &[slot_bytes.len()]), "slots")?;
        let si = ar.push(slot_buf);
        let rel_bias = ar.alloc(gpu, &[nh, n_kv], DType::F32, "rel_bias")?;
        let rv = view(ar.get(r), i * erel, &[nh, cfg.n_rel])?;
        let sv = view(ar.get(sinks), i * nh, &[nh])?;
        hip(
            gpu.inkling2_rel_bias_gather_f32(
                &rv,
                &layer.rel_table,
                &sv,
                ar.get(di),
                ar.get(rel_bias),
                cfg.n_rel,
                nh,
                cfg.n_extent,
                n_kv,
            ),
            "rel_bias",
        )?;
        if gs.kv_codec.is_q8() {
            let pos_t = ar.push(upload_pooled_raw(
                gpu,
                &(pos as i32).to_le_bytes(),
                "kv position",
            )?);
            let src_k = view(ar.get(k_conv), i * ekv, &[ekv])?;
            write_q8_row(
                gpu,
                &gs.k_cache[visit][0],
                &src_k,
                &ar.get(pos_t).buf,
                swa,
                rows,
                nkv,
                hd,
            )?;
            let src_v = view(ar.get(vc), i * ekv, &[ekv])?;
            write_q8_row(
                gpu,
                &gs.v_cache[visit][0],
                &src_v,
                &ar.get(pos_t).buf,
                swa,
                rows,
                nkv,
                hd,
            )?;
        } else if matches!(
            gs.kv_codec,
            Inkling2KvCodec::Q4 | Inkling2KvCodec::Fwht4Lloyd4
        ) {
            let src_k = view(ar.get(k_conv), i * ekv, &[ekv])?;
            let src_v = view(ar.get(vc), i * ekv, &[ekv])?;
            crate::gpu_forward::launch_kv_write_packed_batched(
                gpu,
                gs.kv_codec,
                &src_k,
                &src_v,
                &gs.k_cache[visit],
                &gs.v_cache[visit],
                wpos,
                gs.kv_codec.kv_row_bytes(hd),
            )?;
        } else {
            for h in 0..nkv {
                let src_k = view(ar.get(k_conv), i * ekv + h * hd, &[hd])?;
                let dst_k = gs.k_cache[visit][h].sub_offset(wpos * hd, hd);
                hip(
                    gpu.convert_f32_to_f16_into(&src_k, &dst_k, hd),
                    "k cache write",
                )?;
                let src_v = view(ar.get(vc), i * ekv + h * hd, &[hd])?;
                let dst_v = gs.v_cache[visit][h].sub_offset(wpos * hd, hd);
                hip(
                    gpu.convert_f32_to_f16_into(&src_v, &dst_v, hd),
                    "v cache write",
                )?;
            }
        }
        let qv = view(ar.get(q), i * eattn, &[nh, hd])?;
        let out = view(ar.get(attn_heads), i * eattn, &[eattn])?;
        if gs.attn_fa2 && gs.kv_codec.supports_fa2() {
            // F16 only: Q4 keeps the scalar per-row kernel here (no
            // blocked-prefill change); its FA2 route is the one-row path.
            let splits =
                inkling2_attn_fa2_splits(n_kv, inkling2_attn_fa2_long_splits(&gpu.arch_caps));
            // The state's persistent partition scratch, as the decode visit uses it.
            hip(
                fa2_decode(
                    gpu,
                    gs.kv_codec,
                    &qv,
                    &gs.k_cache[visit],
                    &gs.v_cache[visit],
                    Fa2Bias::Rows(ar.get(rel_bias)),
                    ar.get(si),
                    &gs.fa2_lse,
                    &gs.fa2_oacc,
                    &out,
                    n_kv,
                    splits,
                ),
                "attn fa2",
            )?;
        } else {
            gs.kv_codec.refuse_scalar_attention()?;
            launch_attn(
                gpu,
                &qv,
                &gs.k_cache[visit],
                &gs.v_cache[visit],
                ar.get(rel_bias),
                ar.get(si),
                &out,
                n_kv,
                nh,
                hd,
                gs.kv_codec,
            )?;
        }
    }
    Ok(())
}

/// Fail closed unless every pre-block key the first query of a block at `p`
/// reads carries its true position tag.
pub(crate) fn check_pre_block_tags(
    gs: &Inkling2GpuState,
    visit: usize,
    swa: bool,
    p: usize,
) -> Result<(), String> {
    let ring = gs.visit_rows[visit];
    let lo = if swa { (p + 1).saturating_sub(ring) } else { 0 };
    let tags = &gs.visit_pos_tags[visit];
    for j in lo..p {
        let slot = swa_slot(j, ring);
        if tags[slot] as usize != j {
            return Err(format!(
                "inkling2 prefill: visit {visit} tag mismatch at slot {slot}: tag {} != key_pos {j}",
                tags[slot]
            ));
        }
    }
    Ok(())
}

/// Commit the staged block's rows to the cache ring: only the trailing `ring`
/// rows survive a block wider than the ring. The position tags and cursors
/// follow once the whole block succeeded (`drive_block`).
#[allow(clippy::too_many_arguments)]
fn kv_commit(
    gpu: &mut Gpu,
    cfg: &Inkling2Config,
    gs: &mut Inkling2GpuState,
    ar: &Arena,
    visit: usize,
    p: usize,
    n: usize,
    (ks, vs): (T, T),
) -> Result<(), String> {
    if gs.kv_codec.is_q8() {
        return kv_commit_q8(gpu, gs, ar, visit, p, n, (ks, vs));
    }
    if matches!(
        gs.kv_codec,
        Inkling2KvCodec::Q4 | Inkling2KvCodec::Fwht4Lloyd4
    ) {
        return kv_commit_packed(gpu, cfg, gs, ar, visit, p, n, (ks, vs));
    }
    let nkv = cfg.n_head_kv;
    let ring = gs.visit_rows[visit];
    let first = n.saturating_sub(ring);
    let mut b = KernargBlob::new();
    b.push_ptr(ptr(ar.get(ks)));
    b.push_ptr(ptr(ar.get(vs)));
    for h in 0..nkv {
        b.push_ptr(ptr(&gs.k_cache[visit][h]));
    }
    for h in 0..nkv {
        b.push_ptr(ptr(&gs.v_cache[visit][h]));
    }
    b.push_i32(n as i32);
    b.push_i32(first as i32);
    b.push_i32(p as i32);
    b.push_i32(ring as i32);
    launch(
        gpu,
        "ink_pf_kv_commit_f16",
        [
            grid_u32(
                ((n - first) * nkv * cfg.head_dim).div_ceil(256),
                "kv commit",
            )?,
            1,
            1,
        ],
        [256, 1, 1],
        0,
        b,
    )?;
    Ok(())
}

/// [`kv_commit`] of a Q8 load: the stage plane's rows `[first, n)` are copied
/// byte for byte to their ring slots `(p + row) % ring` (at most one wrap, so
/// two runs per side). No re-quantization: every key is read as the same Q8
/// bytes whatever the block schedule.
fn kv_commit_q8(
    gpu: &mut Gpu,
    gs: &mut Inkling2GpuState,
    ar: &Arena,
    visit: usize,
    p: usize,
    n: usize,
    (ks, vs): (T, T),
) -> Result<(), String> {
    let ring = gs.visit_rows[visit];
    let first = n.saturating_sub(ring);
    let count = n - first;
    let start = swa_slot(p + first, ring);
    let run1 = count.min(ring - start);
    let row = INKLING2_Q8_ROW_BYTES;
    for (stage, planes) in [(ks, &gs.k_cache[visit]), (vs, &gs.v_cache[visit])] {
        let src = &ar.get(stage).buf;
        let dst = &planes[0].buf;
        hip(
            gpu.memcpy_dtod_at_auto(dst, start * row, src, first * row, run1 * row),
            "kv q8 commit",
        )?;
        if count > run1 {
            hip(
                gpu.memcpy_dtod_at_auto(dst, 0, src, (first + run1) * row, (count - run1) * row),
                "kv q8 commit wrap",
            )?;
        }
    }
    Ok(())
}

/// [`kv_commit`] of a packed-Q4 load: staged 72-byte rows `[first, n)` are
/// copied byte-exact to their ring slots `(p + row) % ring`, K and V, all
/// eight head planes, by `ink_pf_kv_commit_packed`.
#[allow(clippy::too_many_arguments)]
fn kv_commit_packed(
    gpu: &mut Gpu,
    cfg: &Inkling2Config,
    gs: &mut Inkling2GpuState,
    ar: &Arena,
    visit: usize,
    p: usize,
    n: usize,
    (ks, vs): (T, T),
) -> Result<(), String> {
    let nkv = cfg.n_head_kv;
    let ring = gs.visit_rows[visit];
    let first = n.saturating_sub(ring);
    let row_bytes = gs.kv_codec.kv_row_bytes(cfg.head_dim);
    let mut b = KernargBlob::new();
    b.push_ptr(ptr(ar.get(ks)));
    b.push_ptr(ptr(ar.get(vs)));
    for h in 0..nkv {
        b.push_ptr(ptr(&gs.k_cache[visit][h]));
    }
    for h in 0..nkv {
        b.push_ptr(ptr(&gs.v_cache[visit][h]));
    }
    b.push_i32(n as i32);
    b.push_i32(first as i32);
    b.push_i32(p as i32);
    b.push_i32(ring as i32);
    b.push_i32(row_bytes as i32);
    launch(
        gpu,
        "ink_pf_kv_commit_packed",
        [
            grid_u32(
                (n - first) * nkv * row_bytes.div_ceil(256),
                "kv commit packed",
            )?,
            1,
            1,
        ],
        [256, 1, 1],
        0,
        b,
    )?;
    Ok(())
}

/// Host bytes into a pool-served buffer (a per-call upload must not grow the
/// device allocation with `Gpu::upload_raw`'s direct mallocs); free it with
/// the arena.
fn upload_pooled_raw(gpu: &mut Gpu, bytes: &[u8], what: &str) -> Result<GpuTensor, String> {
    let t = hip(gpu.alloc_tensor(&[bytes.len()], DType::Raw), what)?;
    if let Err(e) = gpu.memcpy_htod_auto(&t.buf, bytes) {
        let _ = gpu.free_tensor(t);
        return Err(format!("inkling2 prefill: {what}: {e:?}"));
    }
    Ok(t)
}

/// Blocked attention over the block's staged K/V (`[nkv, n, row_bytes]`,
/// F16 or packed): the causal FA2 prefill over cache (pre-block) + staging (in-block) keys, then
/// the block's commit to the cache ring and its position tags. The caller
/// checked the pre-block tags before staging.
///
/// The fwht4 arm rotates Q into FWHT space once before the FA2 and
/// inverse-rotates O once after (same stream, capture-safe launches): K/V
/// records hold rotated coefficients, so the FA2 body consumes and produces
/// rotated space.
#[allow(clippy::too_many_arguments)]
fn attn_blocked(
    gpu: &mut Gpu,
    cfg: &Inkling2Config,
    layer: &Inkling2GpuLayer,
    gs: &mut Inkling2GpuState,
    ar: &mut Arena,
    visit: usize,
    swa: bool,
    p: usize,
    n: usize,
    q: T,
    r: T,
    sinks: T,
    staged: (T, T),
    attn_heads: T,
) -> Result<(), String> {
    let ring = gs.visit_rows[visit];
    let window = if swa { ring } else { 0 };
    let attn = Inkling2PrefillAttn {
        q: ar.get(q),
        rel: ar.get(r),
        sinks: ar.get(sinks),
        table: &layer.rel_table,
        k_cache: &gs.k_cache[visit],
        v_cache: &gs.v_cache[visit],
        k_stage: ar.get(staged.0),
        v_stage: ar.get(staged.1),
        out: ar.get(attn_heads),
        rows: n,
        pos0: p,
        window,
        ring_rows: ring,
        n_extent: cfg.n_extent,
    };
    if gs.kv_codec.is_q8() {
        hip(gpu.inkling2_attn_prefill_fa2_q8(&attn), "attn prefill q8")?;
    } else if gs.kv_codec == Inkling2KvCodec::Q4 {
        hip(gpu.inkling2_attn_prefill_fa2_q4(&attn), "attn prefill q4")?;
    } else if gs.kv_codec == Inkling2KvCodec::Fwht4Lloyd4 {
        // FWHT4 K/V records hold rotated coefficients: rotate Q once before
        // the FA2, inverse-rotate O once after (same stream).
        crate::gpu_forward::launch_fwht_q_preconvert(gpu, ar.get(q), n)?;
        hip(
            gpu.inkling2_attn_prefill_fa2_fwht4(&attn),
            "attn prefill fwht4",
        )?;
        crate::gpu_forward::launch_fwht_o_postinvert(gpu, ar.get(attn_heads), n)?;
    } else {
        hip(gpu.inkling2_attn_prefill_fa2(&attn), "attn prefill")?;
    }
    kv_commit(gpu, cfg, gs, ar, visit, p, n, staged)
}

/// Decode gather maps of a one-row call at `pos`, one per distinct ring size
/// (SWA ring, full-layer rows): key slots oldest to newest, then relative
/// distances, the [`swa_gather_map`] of a ring whose tags hold their true
/// positions (each visit checks its tags before use). One pooled buffer and one
/// upload per call, before the call's first launch.
struct RowMaps {
    buf: GpuTensor,
    /// `(ring rows, n_kv, slots byte offset, dists byte offset)`.
    rings: Vec<(usize, usize, usize, usize)>,
}

impl RowMaps {
    fn upload(gpu: &mut Gpu, gs: &Inkling2GpuState, pos: usize) -> Result<Self, String> {
        let mut rings: Vec<(usize, usize, usize, usize)> = Vec::new();
        let mut bytes: Vec<u8> = Vec::new();
        for &ring in &gs.visit_rows {
            if rings.iter().any(|r| r.0 == ring) {
                continue;
            }
            let n_kv = swa_window_len(pos, ring);
            let start = pos + 1 - n_kv;
            let slots_off = bytes.len();
            for j in start..=pos {
                bytes.extend_from_slice(&(swa_slot(j, ring) as i32).to_le_bytes());
            }
            let dists_off = bytes.len();
            for j in start..=pos {
                bytes.extend_from_slice(&((pos - j) as i32).to_le_bytes());
            }
            rings.push((ring, n_kv, slots_off, dists_off));
        }
        let buf = hip(gpu.alloc_tensor(&[bytes.len()], DType::Raw), "row maps")?;
        if let Err(e) = gpu.memcpy_htod_auto(&buf.buf, &bytes) {
            let _ = gpu.free_tensor(buf);
            return Err(format!("inkling2 prefill: row maps upload: {e:?}"));
        }
        Ok(Self { buf, rings })
    }

    /// `(n_kv, slots, dists)` of the ring of `ring` rows.
    fn get(&self, ring: usize) -> Result<(usize, GpuTensor, GpuTensor), String> {
        let &(_, n_kv, s, d) = self
            .rings
            .iter()
            .find(|r| r.0 == ring)
            .ok_or_else(|| format!("inkling2 prefill: no row map for ring {ring}"))?;
        let part = |off: usize| GpuTensor {
            buf: self.buf.buf.byte_view(off, n_kv * 4),
            shape: vec![n_kv * 4],
            dtype: DType::Raw,
        };
        Ok((n_kv, part(s), part(d)))
    }

    fn free(self, gpu: &mut Gpu) {
        let _ = gpu.free_tensor(self.buf);
    }
}

/// Attention of a one-row block (decode), whose K/V the visit's attention
/// epilogue already stored in its cache slot: the split-KV FA2 decode
/// attention of the scalar decode visit over the call's [`RowMaps`] (the
/// Q4/Q8/fwht4 KT64 kernel on exact-gfx1100 admitted loads, the F16 kernel
/// otherwise). The
/// blocked FA2 prefill kernel tiles queries only, so one row would be one tile
/// per head over every key (8.2 ms per token at 2K context against 1.2 ms for
/// the decode kernels, `decode1-runs/runs/j1`).
#[allow(clippy::too_many_arguments)]
fn attn_one_row(
    gpu: &mut Gpu,
    cfg: &Inkling2Config,
    layer: &Inkling2GpuLayer,
    gs: &Inkling2GpuState,
    ar: &mut Arena,
    maps: &RowMaps,
    row: usize,
    visit: usize,
    q: T,
    r: T,
    sinks: T,
    attn_heads: T,
) -> Result<(), String> {
    let nh = cfg.n_head;
    let hd = cfg.head_dim;
    let (n_kv, slots, dists) = maps.get(gs.visit_rows[visit])?;
    let rel = view(ar.get(r), row * nh * cfg.n_rel, &[nh, cfg.n_rel])?;
    let sink = view(ar.get(sinks), row * nh, &[nh])?;
    let qv = view(ar.get(q), row * nh * hd, &[nh, hd])?;
    let out = view(ar.get(attn_heads), row * nh * hd, &[nh * hd])?;
    if gs.attn_fa2 {
        if gs.kv_codec == Inkling2KvCodec::Q4 {
            // Exact-gfx1100 Q4: the KT64 kernel, with the relative bias
            // computed inside the partial kernel exactly as the F16 arm below
            // (bitwise `inkling2_rel_bias_gather_f32`).
            return hip(
                gpu.inkling2_attn_decode_fa2_q4_kt64(
                    &qv,
                    &gs.k_cache[visit],
                    &gs.v_cache[visit],
                    Fa2Bias::Rel {
                        rel: &rel,
                        table: &layer.rel_table,
                        sink: &sink,
                        dists: &dists,
                        n_rel: cfg.n_rel,
                        n_extent: cfg.n_extent,
                    },
                    &slots,
                    &gs.fa2_lse,
                    &gs.fa2_oacc,
                    &out,
                    n_kv,
                    inkling2_attn_fa2_splits(n_kv, inkling2_attn_fa2_long_splits(&gpu.arch_caps)),
                ),
                "attn fa2 q4",
            );
        }
        if gs.kv_codec == Inkling2KvCodec::Fwht4Lloyd4 {
            // Exact-gfx1100 fwht4: K/V hold rotated coefficients — rotate Q
            // once, run the KT64 kernel in rotated space, inverse-rotate O
            // once (same stream). Lloyd4 rides free: its records share the
            // fwht4 rotated codec, so no second kernel exists.
            crate::gpu_forward::launch_fwht_q_preconvert(gpu, &qv, 1)?;
            let r = hip(
                gpu.inkling2_attn_decode_fa2_fwht4_kt64(
                    &qv,
                    &gs.k_cache[visit],
                    &gs.v_cache[visit],
                    Fa2Bias::Rel {
                        rel: &rel,
                        table: &layer.rel_table,
                        sink: &sink,
                        dists: &dists,
                        n_rel: cfg.n_rel,
                        n_extent: cfg.n_extent,
                    },
                    &slots,
                    &gs.fa2_lse,
                    &gs.fa2_oacc,
                    &out,
                    n_kv,
                    inkling2_attn_fa2_splits(n_kv, inkling2_attn_fa2_long_splits(&gpu.arch_caps)),
                ),
                "attn fa2 fwht4",
            );
            crate::gpu_forward::launch_fwht_o_postinvert(gpu, &out, 1)?;
            return r;
        }
        // The relative bias is computed inside the partial kernel (bitwise
        // `inkling2_rel_bias_gather_f32`).
        return hip(
            fa2_decode(
                gpu,
                gs.kv_codec,
                &qv,
                &gs.k_cache[visit],
                &gs.v_cache[visit],
                Fa2Bias::Rel {
                    rel: &rel,
                    table: &layer.rel_table,
                    sink: &sink,
                    dists: &dists,
                    n_rel: cfg.n_rel,
                    n_extent: cfg.n_extent,
                },
                &slots,
                &gs.fa2_lse,
                &gs.fa2_oacc,
                &out,
                n_kv,
                inkling2_attn_fa2_splits(n_kv, inkling2_attn_fa2_long_splits(&gpu.arch_caps)),
            ),
            "attn fa2",
        );
    }
    gs.kv_codec.refuse_scalar_attention()?;
    let rel_bias = ar.alloc(gpu, &[nh, n_kv], DType::F32, "rel_bias")?;
    hip(
        gpu.inkling2_rel_bias_gather_f32(
            &rel,
            &layer.rel_table,
            &sink,
            &dists,
            ar.get(rel_bias),
            cfg.n_rel,
            nh,
            cfg.n_extent,
            n_kv,
        ),
        "rel_bias",
    )?;
    launch_attn(
        gpu,
        &qv,
        &gs.k_cache[visit],
        &gs.v_cache[visit],
        ar.get(rel_bias),
        &slots,
        &out,
        n_kv,
        nh,
        hd,
        gs.kv_codec,
    )
}

/// Router outputs of one visit: the logits, and the top-k ids / weights the
/// experts consume (written by [`experts_rows`]).
struct Route {
    logits: T,
    idx: T,
    w: T,
    /// The fused router chain owns this visit's projection, top-k and scatter
    /// maps (`logits` is never written); only [`experts_rows`] honours it.
    fused: bool,
}

/// Device pointers of the two MQ sign tables (ensured).
pub(crate) fn mq_signs_ptrs(gpu: &mut Gpu) -> Result<(*const c_void, *const c_void), String> {
    hip(gpu.ensure_mq_signs(), "mq signs")?;
    match (
        gpu.scratch.mq_signs1.as_ref(),
        gpu.scratch.mq_signs2.as_ref(),
    ) {
        (Some(a), Some(b)) => Ok((
            a.buf.as_ptr() as *const c_void,
            b.buf.as_ptr() as *const c_void,
        )),
        _ => Err("inkling2 prefill: no mq signs".to_string()),
    }
}

/// Device `[n_experts]` u64 table of one expert table's buffers, built per
/// (visit, layer) call and freed with the visit arena. Lloyd layers carry no
/// load-time pointer tables, and the scalar loop builds the same transient
/// table per token ([`crate::gpu_forward`]), so the blocked path builds it
/// per block instead: ~1 KiB HToD per call, negligible beside a prefill.
fn transient_expert_ptrs(
    gpu: &mut Gpu,
    ar: &mut Arena,
    layer: &Inkling2GpuLayer,
    gate_up: bool,
    what: &str,
) -> Result<T, String> {
    let bytes: Vec<u8> = layer
        .experts
        .iter()
        .flat_map(|x| {
            let w = if gate_up { &x.gate_up } else { &x.down };
            (w.buf.buf.as_ptr() as u64).to_ne_bytes()
        })
        .collect();
    let t = ar.alloc(gpu, &[bytes.len()], DType::Raw, what)?;
    hip(
        gpu.hip.memcpy_htod(&ar.get(t).buf, &bytes),
        "inkling2 prefill: Lloyd expert table",
    )?;
    Ok(t)
}

/// Routed-expert section of [`experts_rows`] for Lloyd-experts (mq4l) layers:
/// same call skeleton (router top-k, per-slot producer, indexed or grouped
/// GEMMs, SiTU, rotate, rank-order combine) with the centered-codebook twins
/// of every weight-format-sensitive call and the scalar loop's single-LUT
/// convention (`experts[0]`'s codebook for every expert of the launch).
///
/// Only the F16 (weight-only, F32-activation) and A8 (int8-activation,
/// i8-MMQ Lloyd core, option A) grouped tiers exist: Lloyd experts have no
/// symmetric grid, so no other quantized grouped core admits them and any
/// other requested tier fails closed here. Dense runs the XTS dense path
/// over upload-attached unit sidecars, so the non-grouped arm is the
/// row-exact indexed path, bitwise the scalar loop.
#[allow(clippy::too_many_arguments)]
fn experts_rows_lloyd(
    gpu: &mut Gpu,
    c: &BlockCtx<'_>,
    layer: &Inkling2GpuLayer,
    ar: &mut Arena,
    ffn_normed: T,
    route: Route,
    moe_raw: T,
) -> Result<(), String> {
    let cfg = c.cfg;
    let n = c.rows;
    let e = cfg.n_embd;
    let inter = cfg.inter;
    let phys = crate::weights::xts_down_dims(cfg).1;
    let k_top = cfg.n_expert_used;
    let n_exp = cfg.n_experts;
    let slots = n * k_top;
    // C1: never run the grouped core on a small block. Its padded extent is
    // m_total = slots + n_exp * (block_m - 1) (241x at n = 1), which the F32
    // core cannot amortize; below n_exp * block_m / k_top rows (= 256 at
    // Mini's 128 experts, top-8, block 16) run the indexed chain instead.
    // Correctness-neutral: both arms are oracle-gated, and the indexed arm
    // is the row-exact bitwise anchor at any n.
    let use_grouped = c.mode.grouped && slots >= n_exp * MOE_GROUPED_BLOCK_M;
    let (topk_idx, topk_w) = (route.idx, route.w);
    // The one-row fused paths never fire for Lloyd (an exact-gfx1100-only
    // route: no gfx1201 route row, no fused A8 producer), so the router
    // top-k always runs and the slot producer below always takes its arm.
    hip(
        gpu.ffn_moe_router_topk_f32(&MoeRouterTopK {
            kind: RouterKind::SigmoidBiasRenorm {
                eps: INKLING2_ROUTE_EPS,
                scale: cfg.route_scale,
            },
            logits: ar.get(route.logits),
            correction_bias: layer.router_bias.as_ref(),
            topk_indices: ar.get(topk_idx),
            topk_weights: ar.get(topk_w),
            rows: n,
            n_experts: n_exp,
            top_k: k_top,
        }),
        "router topk",
    )?;
    let lut_gu = layer.experts[0].gate_up.lloyd_lut_f16;
    let lut_dn = layer.experts[0].down.lloyd_lut_f16;
    // Producer for the gate_up's x rows. The grouped core indexes x by sorted
    // slot, so it takes per-slot rows: row s = FWHT256(ffn_normed[s / 8]) — no
    // AWQ divide on this file, so a slot row is its token's row (bitwise the
    // scalar loop's `rotate_x_mq` rows). The indexed gate_up reads x per token
    // (`[N, K]`, like the scalar loop's single `rotate_x_mq_for` row), so the
    // row-exact arm rotates the n rows once instead of the n·k_top slots:
    // feeding it the per-slot buffer made every row after the first read row
    // `row / k_top`'s activations (row 0 clean, rows 1+ wrong).
    let x_rot = if use_grouped {
        let x_rot = ar.push(view(&c.scratch.x_rot, 0, &[slots, e])?);
        {
            let (s1, s2) = mq_signs_ptrs(gpu)?;
            let mut b = KernargBlob::new();
            b.push_ptr(ptr(ar.get(ffn_normed)));
            b.push_ptr(ptr(ar.get(x_rot)));
            b.push_ptr(ptr(ar.get(topk_idx)));
            b.push_ptr(s1);
            b.push_ptr(s2);
            b.push_i32(e as i32);
            b.push_i32(n_exp as i32);
            b.push_i32(k_top as i32);
            launch(
                gpu,
                "ink_pf_rotate_lloyd_slots",
                [grid_u32((e / 256) * slots, "lloyd slots")?, 1, 1],
                [32, 1, 1],
                0,
                b,
            )?;
        }
        x_rot
    } else {
        let x_rot = ar.push(view(&c.scratch.x_rot, 0, &[n, e])?);
        hip(
            gpu.rotate_x_mq_batched(ar.get(ffn_normed), ar.get(x_rot), e, n),
            "lloyd rotate rows",
        )?;
        x_rot
    };
    gpu.scratch
        .invalidate_x_caches_for(ar.get(x_rot).buf.as_ptr());
    let situ = FfnActivation::Situ {
        gate_beta: cfg.situ_beta,
        value_beta: cfg.situ_linear_beta,
    };
    match use_grouped {
        false => {
            let gate_b = ar.f32(gpu, slots * inter, "lloyd_gate_b")?;
            let up_b = ar.f32(gpu, slots * inter, "lloyd_up_b")?;
            let ptrs_gu = transient_expert_ptrs(gpu, ar, layer, true, "lloyd gu ptrs")?;
            hip(
                gpu.gemv_mq4g256v2l_moe_gate_up_k8_indexed_batched(
                    ar.get(ptrs_gu),
                    ar.get(topk_idx),
                    ar.get(x_rot),
                    ar.get(gate_b),
                    ar.get(up_b),
                    2 * inter,
                    e,
                    k_top,
                    n,
                    lut_gu,
                ),
                "lloyd gate_up",
            )?;
            let act = ar.f32(gpu, slots * phys, "lloyd_act")?;
            hip(
                gpu.ffn_activation_rows_f32(&FfnActivationRows {
                    activation: situ,
                    gate: ar.get(gate_b),
                    gate_offset: 0,
                    gate_ld: inter,
                    up: ar.get(up_b),
                    up_offset: 0,
                    up_ld: inter,
                    out: ar.get(act),
                    rows: slots,
                    logical_n: inter,
                    phys_n: phys,
                    round_inputs: false,
                    round_output: false,
                    awq: FfnAwq::None,
                }),
                "situ",
            )?;
            let rot = ar.f32(gpu, slots * phys, "lloyd_rot")?;
            hip(
                gpu.rotate_x_mq_batched(ar.get(act), ar.get(rot), phys, slots),
                "act rotate",
            )?;
            let down = ar.f32(gpu, slots * e, "lloyd_down")?;
            let ptrs_dn = transient_expert_ptrs(gpu, ar, layer, false, "lloyd dn ptrs")?;
            hip(
                gpu.gemv_mq4g256v2l_moe_down_k8_indexed_batched_expanded(
                    ar.get(ptrs_dn),
                    ar.get(topk_idx),
                    ar.get(rot),
                    ar.get(down),
                    e,
                    phys,
                    k_top,
                    n,
                    lut_dn,
                ),
                "lloyd down",
            )?;
            combine(gpu, cfg, ar, down, None, topk_idx, topk_w, moe_raw, n)
        }
        true => {
            if !mq4l_grouped_tier_admitted(c.routes.experts) {
                return Err(format!(
                    "inkling2 prefill: Lloyd experts have no grouped {:?} core (F16 or A8)",
                    c.routes.experts
                ));
            }
            if c.routes.experts == PrefillActTier::A8 {
                return experts_rows_lloyd_grouped_a8(
                    gpu, c, layer, ar, ffn_normed, route, moe_raw,
                );
            }
            let m_total = grouped_moe_m_total_bound(slots, n_exp);
            let counts = ar.f32(gpu, n_exp, "moe_counts")?;
            let offsets = ar.f32(gpu, n_exp + 1, "moe_offsets")?;
            let sorted = ar.f32(gpu, m_total, "moe_sorted")?;
            let tiles = ar.f32(gpu, m_total / MOE_GROUPED_BLOCK_M, "moe_tiles")?;
            let inv = ar.f32(gpu, slots, "moe_inv")?;
            let y_gu = ar.push(view(&c.scratch.y_gu, 0, &[m_total * 2 * inter])?);
            hip(
                gpu.moe_scatter_fused_k8(
                    ar.get(topk_idx),
                    ar.get(counts),
                    ar.get(offsets),
                    ar.get(sorted),
                    ar.get(tiles),
                    ar.get(inv),
                    slots,
                    n_exp,
                    m_total,
                    MOE_GROUPED_BLOCK_M,
                ),
                "moe scatter",
            )?;
            let ptrs_gu = transient_expert_ptrs(gpu, ar, layer, true, "lloyd gu ptrs")?;
            let gu_tables = GroupedMq4lTables {
                expert_weight_ptrs: ar.get(ptrs_gu),
                expert_tile_ids: ar.get(tiles),
                sorted_slot_index: ar.get(sorted),
                expert_offsets: Some(ar.get(offsets)),
            };
            grouped_mq4l_gemm_tier(
                gpu,
                PrefillActTier::F16,
                &gu_tables,
                ar.get(x_rot),
                ar.get(y_gu),
                2 * inter,
                e,
                1,
                m_total,
                lut_gu,
            )
            .map_err(|e2| format!("inkling2 prefill: grouped Lloyd gate_up: {e2}"))?;
            let y_dn = ar.push(view(&c.scratch.y_dn, 0, &[m_total * e])?);
            // Unfused planes only: no fused A8 producer exists for Lloyd (the
            // admitted tier is F16, and the fused flag is gfx1201-only).
            let act = ar.push(view(&c.scratch.x_rot, 0, &[slots, phys])?);
            let rot = ar.push(view(&c.scratch.y_gu, 0, &[slots, phys])?);
            let ptrs_dn = transient_expert_ptrs(gpu, ar, layer, false, "lloyd dn ptrs")?;
            let dn_tables = GroupedMq4lTables {
                expert_weight_ptrs: ar.get(ptrs_dn),
                expert_tile_ids: ar.get(tiles),
                sorted_slot_index: ar.get(sorted),
                expert_offsets: Some(ar.get(offsets)),
            };
            hip(
                gpu.ffn_activation_grouped_f32(&FfnActivationGrouped {
                    activation: situ,
                    y_grouped: ar.get(y_gu),
                    sorted_slot_index: ar.get(sorted),
                    expert_tile_ids: ar.get(tiles),
                    out: ar.get(act),
                    m_total,
                    block_m: MOE_GROUPED_BLOCK_M,
                    logical_n: inter,
                    phys_n: phys,
                    round_inputs: false,
                    round_output: false,
                    awq_table: None,
                    n_experts: n_exp,
                }),
                "grouped situ",
            )?;
            hip(
                gpu.rotate_x_mq_batched(ar.get(act), ar.get(rot), phys, slots),
                "act rotate",
            )?;
            gpu.scratch
                .invalidate_x_caches_for(ar.get(rot).buf.as_ptr());
            grouped_mq4l_gemm_tier(
                gpu,
                PrefillActTier::F16,
                &dn_tables,
                ar.get(rot),
                ar.get(y_dn),
                e,
                phys,
                1,
                m_total,
                lut_dn,
            )
            .map_err(|e2| format!("inkling2 prefill: grouped Lloyd down: {e2}"))?;
            combine(gpu, cfg, ar, y_dn, Some(inv), topk_idx, topk_w, moe_raw, n)
        }
    }
}

/// Routed Lloyd experts over the block at the A8 tier (option A): the grouped
/// i8-MMQ Lloyd core on the fused slot producer's `block_i8_128` rows.
/// Same call skeleton as the F16 grouped arm (router top-k, scatter,
/// grouped gate_up, SiTU, grouped down, rank-order combine) with integer
/// activations throughout: the gate_up rows come from
/// `ink_pf_rotate_lloyd_slots_i8` (per-slot FWHT, no AWQ divide, quantized
/// in-register), the down rows from the F32 SiTU output rotated and
/// re-quantized via the generic path. A8 on the expert input is a quality
/// change (KLD-gated), not a numerics-bar change; the envelope gate for it is
/// the small-block and blocked rungs, never a kernel-vs-scalar tolerance.
#[allow(clippy::too_many_arguments)]
fn experts_rows_lloyd_grouped_a8(
    gpu: &mut Gpu,
    c: &BlockCtx<'_>,
    layer: &Inkling2GpuLayer,
    ar: &mut Arena,
    ffn_normed: T,
    route: Route,
    moe_raw: T,
) -> Result<(), String> {
    let cfg = c.cfg;
    let n = c.rows;
    let e = cfg.n_embd;
    let inter = cfg.inter;
    let phys = crate::weights::xts_down_dims(cfg).1;
    let k_top = cfg.n_expert_used;
    let n_exp = cfg.n_experts;
    let slots = n * k_top;
    let (topk_idx, topk_w) = (route.idx, route.w);
    hip(
        gpu.ffn_moe_router_topk_f32(&MoeRouterTopK {
            kind: RouterKind::SigmoidBiasRenorm {
                eps: INKLING2_ROUTE_EPS,
                scale: cfg.route_scale,
            },
            logits: ar.get(route.logits),
            correction_bias: layer.router_bias.as_ref(),
            topk_indices: ar.get(topk_idx),
            topk_weights: ar.get(topk_w),
            rows: n,
            n_experts: n_exp,
            top_k: k_top,
        }),
        "router topk",
    )?;
    if !mq4l_grouped_tier_admitted(PrefillActTier::A8) {
        return Err("inkling2 prefill: grouped Lloyd A8 refused on this device".into());
    }
    let m_total = grouped_moe_m_total_bound(slots, n_exp);
    let counts = ar.f32(gpu, n_exp, "moe_counts")?;
    let offsets = ar.f32(gpu, n_exp + 1, "moe_offsets")?;
    let sorted = ar.f32(gpu, m_total, "moe_sorted")?;
    let tiles = ar.f32(gpu, m_total / MOE_GROUPED_BLOCK_M, "moe_tiles")?;
    let inv = ar.f32(gpu, slots, "moe_inv")?;
    hip(
        gpu.moe_scatter_fused_k8(
            ar.get(topk_idx),
            ar.get(counts),
            ar.get(offsets),
            ar.get(sorted),
            ar.get(tiles),
            ar.get(inv),
            slots,
            n_exp,
            m_total,
            MOE_GROUPED_BLOCK_M,
        ),
        "moe scatter",
    )?;
    let ptrs_gu = transient_expert_ptrs(gpu, ar, layer, true, "lloyd gu ptrs")?;
    let y_gu = ar.push(view(&c.scratch.y_gu, 0, &[m_total * 2 * inter])?);
    let gu_tables = GroupedMq4lTables {
        expert_weight_ptrs: ar.get(ptrs_gu),
        expert_tile_ids: ar.get(tiles),
        sorted_slot_index: ar.get(sorted),
        expert_offsets: Some(ar.get(offsets)),
    };
    let c16_gu = layer.experts[0].gate_up.lloyd_lut_c16.ok_or_else(|| {
        "inkling2 prefill: Lloyd gate_up arrived with no lloyd_lut_c16 (missing <weight>.lloyd_levels.weight sidecar?)".to_string()
    })?;
    let reservation = hip(gpu.reserve_int8_mmq(e, slots), "int8 reserve gu")?;
    {
        let (s1, s2) = mq_signs_ptrs(gpu)?;
        let mut b = KernargBlob::new();
        b.push_ptr(ptr(ar.get(ffn_normed)));
        b.push_ptr(reservation.ptr() as *const c_void);
        b.push_ptr(ptr(ar.get(topk_idx)));
        b.push_ptr(s1);
        b.push_ptr(s2);
        b.push_i32(e as i32);
        b.push_i32(n_exp as i32);
        b.push_i32(k_top as i32);
        b.push_i32(slots as i32);
        launch(
            gpu,
            "ink_pf_rotate_lloyd_slots_i8",
            [grid_u32((e / 256) * slots, "lloyd slots i8")?, 1, 1],
            [32, 1, 1],
            0,
            b,
        )?;
    }
    let prepared = Int8MmqPrepared::from_reservation(reservation);
    let xq_gu = hip(
        gpu.int8_mmq_prepared_ptr(&prepared, e, slots),
        "int8 prepared gu",
    )?;
    grouped_mq4l_gemm_prepared(
        gpu,
        PrefillActTier::A8,
        &gu_tables,
        xq_gu,
        ar.get(y_gu),
        2 * inter,
        e,
        1,
        m_total,
        slots,
        Some(c16_gu),
    )
    .map_err(|e2| format!("inkling2 prefill: grouped Lloyd A8 gate_up: {e2}"))?;
    let situ = FfnActivation::Situ {
        gate_beta: cfg.situ_beta,
        value_beta: cfg.situ_linear_beta,
    };
    let y_dn = ar.push(view(&c.scratch.y_dn, 0, &[m_total * e])?);
    let act = ar.f32(gpu, slots * phys, "lloyd_act")?;
    hip(
        gpu.ffn_activation_grouped_f32(&FfnActivationGrouped {
            activation: situ,
            y_grouped: ar.get(y_gu),
            sorted_slot_index: ar.get(sorted),
            expert_tile_ids: ar.get(tiles),
            out: ar.get(act),
            m_total,
            block_m: MOE_GROUPED_BLOCK_M,
            logical_n: inter,
            phys_n: phys,
            round_inputs: false,
            round_output: false,
            awq_table: None,
            n_experts: n_exp,
        }),
        "grouped situ",
    )?;
    let rot = ar.f32(gpu, slots * phys, "lloyd_rot")?;
    hip(
        gpu.rotate_x_mq_batched(ar.get(act), ar.get(rot), phys, slots),
        "act rotate",
    )?;
    gpu.scratch
        .invalidate_x_caches_for(ar.get(rot).buf.as_ptr());
    let xq_dn = hip(gpu.ensure_int8_mmq_x(ar.get(rot), slots, phys), "int8 down")?;
    let ptrs_dn = transient_expert_ptrs(gpu, ar, layer, false, "lloyd dn ptrs")?;
    let dn_tables = GroupedMq4lTables {
        expert_weight_ptrs: ar.get(ptrs_dn),
        expert_tile_ids: ar.get(tiles),
        sorted_slot_index: ar.get(sorted),
        expert_offsets: Some(ar.get(offsets)),
    };
    let c16_dn = layer.experts[0].down.lloyd_lut_c16.ok_or_else(|| {
        "inkling2 prefill: Lloyd down arrived with no lloyd_lut_c16 (missing <weight>.lloyd_levels.weight sidecar?)".to_string()
    })?;
    grouped_mq4l_gemm_prepared(
        gpu,
        PrefillActTier::A8,
        &dn_tables,
        xq_dn,
        ar.get(y_dn),
        e,
        phys,
        1,
        m_total,
        slots,
        Some(c16_dn),
    )
    .map_err(|e2| format!("inkling2 prefill: grouped Lloyd A8 down: {e2}"))?;
    combine(gpu, cfg, ar, y_dn, Some(inv), topk_idx, topk_w, moe_raw, n)
}

/// Routed experts over the block: top-k, per-slot AWQ+FWHT producer, then the
/// batched over rows (row-exact), SiTU with the per-expert down AWQ,
/// rank-order combine. A one-row grouped A8 visit on a card whose
/// [`one_row_glue`] selects it (gfx1201, gfx1100, gfx1151) runs top-k,
/// scatter, producer and gate/up quantization as one launch
/// ([`Gpu::inkling2_fz_route_row`]), bitwise the four launches. A blocked grouped
/// A8 visit with producer-quant fusion on runs top-k, scatter, then one launch
/// (`ink_pf_rotate_awq_slots_i8`) that produces the AWQ+FWHT rows and quantizes
/// them into the A8 sidecar, bitwise the producer + `quantize_int8_mmq_ds128`.
#[allow(clippy::too_many_arguments)]
fn experts_rows(
    gpu: &mut Gpu,
    c: &BlockCtx<'_>,
    layer: &Inkling2GpuLayer,
    ar: &mut Arena,
    ffn_normed: T,
    route: Route,
    moe_raw: T,
) -> Result<(), String> {
    // Lloyd-experts (mq4l) layers take the centered-codebook route below;
    // every other layer keeps the exact XTS body that follows. Bundle
    // admission (host cert + exact gfx1100 + F16 KV) ran in `prefill_impl`,
    // so a Lloyd layer here is always on a certified mq4l load — a Lloyd
    // layer anywhere else, or a non-Lloyd layer on an mq4l load, fails closed
    // without touching the XTS arithmetic.
    if layer
        .experts
        .first()
        .is_some_and(|x| x.gate_up.gpu_dtype == DType::MQ4G256V2Lloyd)
    {
        if !c.gw.mq4l_experts {
            return Err("inkling2 prefill: Lloyd experts without a certified mq4l load".into());
        }
        return experts_rows_lloyd(gpu, c, layer, ar, ffn_normed, route, moe_raw);
    }
    if c.gw.mq4l_experts {
        return Err("inkling2 prefill: mq4l load with non-Lloyd experts".into());
    }
    let cfg = c.cfg;
    let xl = layer
        .xts
        .as_ref()
        .ok_or("inkling2 prefill: layer without the typed-XTS tables")?;
    // qt49 (`MQ3G256V2`) gate_up runs the grouped W3A8 core only: the expanded indexed chain of the
    // row-exact mode and the grouped A4 / FP8 / F16 tiers have no qt49 kernel and are not product
    // routes for a 3-bit-GU artifact (the load refuses them: `gpu::qt49_routes_admitted`).
    if xl.gu_dtype == DType::MQ3G256V2
        && !(c.mode.grouped && c.routes.experts == PrefillActTier::A8)
    {
        return Err(format!(
            "inkling2 prefill: qt49 gate_up experts run only the grouped A8 core (mode grouped={}, experts tier {:?}); \
             the expanded indexed chain and the A4/FP8/F16 grouped tiers have no qt49 kernel",
            c.mode.grouped, c.routes.experts
        ));
    }
    let n = c.rows;
    let e = cfg.n_embd;
    let inter = cfg.inter;
    let phys = crate::weights::xts_down_dims(cfg).1;
    let k_top = cfg.n_expert_used;
    let n_exp = cfg.n_experts;
    let slots = n * k_top;
    let (topk_idx, topk_w) = (route.idx, route.w);
    let route_row = n == 1
        && c.mode.grouped
        && c.routes.experts == PrefillActTier::A8
        && one_row_glue(&gpu.arch_caps).route_row
        && k_top <= FZ_ROUTE_MAX_K;
    // Top-k, then (unless the producer fuses the A8 quantization) the f32 per-slot
    // producer: row s = FWHT256(ffn_normed[s / 8] / S_gu[ids[s]]).
    let fused_gu = !route_row
        && c.mode.grouped
        && c.routes.experts == PrefillActTier::A8
        && gpu.flags.gfx12_producer_quant_fused_enabled();
    // Fused router (`Route::fused`): the projection already ran inside this
    // launch's kernel, which also writes every scatter map.
    let fused_bufs = if route.fused {
        if !fused_gu || route_row {
            return Err("inkling2 prefill: fused router without the fused A8 producer".to_string());
        }
        let m_total = grouped_moe_m_total_bound(slots, n_exp);
        let bufs = (
            ar.f32(gpu, n_exp, "moe_counts")?,
            ar.f32(gpu, n_exp + 1, "moe_offsets")?,
            ar.f32(gpu, m_total, "moe_sorted")?,
            ar.f32(gpu, m_total / MOE_GROUPED_BLOCK_M, "moe_tiles")?,
            ar.f32(gpu, slots, "moe_inv")?,
        );
        let part = ar.f32(gpu, n / 32 * n_exp, "router_part")?;
        let bias = layer
            .router_bias
            .as_ref()
            .ok_or("inkling2 prefill: fused router without a correction bias")?;
        hip(
            gpu.inkling2_router_prefill_fused(
                &layer.router.buf,
                ar.get(ffn_normed),
                bias,
                ar.get(topk_idx),
                ar.get(topk_w),
                ar.get(part),
                ar.get(bufs.0),
                ar.get(bufs.1),
                ar.get(bufs.2),
                ar.get(bufs.3),
                ar.get(bufs.4),
                e,
                n,
                m_total,
                MOE_GROUPED_BLOCK_M,
                INKLING2_ROUTE_EPS,
                cfg.route_scale,
            ),
            "router fused",
        )?;
        Some(bufs)
    } else {
        None
    };
    if !route.fused && !route_row {
        hip(
            gpu.ffn_moe_router_topk_f32(&MoeRouterTopK {
                kind: RouterKind::SigmoidBiasRenorm {
                    eps: INKLING2_ROUTE_EPS,
                    scale: cfg.route_scale,
                },
                logits: ar.get(route.logits),
                correction_bias: layer.router_bias.as_ref(),
                topk_indices: ar.get(topk_idx),
                topk_weights: ar.get(topk_w),
                rows: n,
                n_experts: n_exp,
                top_k: k_top,
            }),
            "router topk",
        )?;
    }
    let x_rot = if route_row || fused_gu {
        None
    } else {
        let x_rot = ar.push(view(&c.scratch.x_rot, 0, &[slots, e])?);
        let (s1, s2) = mq_signs_ptrs(gpu)?;
        let mut b = KernargBlob::new();
        b.push_ptr(ptr(ar.get(ffn_normed)));
        b.push_ptr(ptr(ar.get(x_rot)));
        b.push_ptr(ptr(&xl.gu_awq_ptrs));
        b.push_ptr(ptr(ar.get(topk_idx)));
        b.push_ptr(s1);
        b.push_ptr(s2);
        b.push_i32(e as i32);
        b.push_i32(n_exp as i32);
        b.push_i32(k_top as i32);
        launch(
            gpu,
            "ink_pf_rotate_awq_slots",
            [grid_u32((e / 256) * slots, "awq slots")?, 1, 1],
            [32, 1, 1],
            0,
            b,
        )?;
        gpu.scratch
            .invalidate_x_caches_for(ar.get(x_rot).buf.as_ptr());
        Some(x_rot)
    };
    let situ = FfnActivation::Situ {
        gate_beta: cfg.situ_beta,
        value_beta: cfg.situ_linear_beta,
    };
    match c.mode.grouped {
        false => {
            let x_rot = x_rot.ok_or("inkling2 prefill: no slot producer")?;
            let gu = ar.f32(gpu, slots * 2 * inter, "xts_gate_up")?;
            run_uniform_moe_down_expanded(
                gpu,
                DType::MQ4G256V2,
                &xl.gu_ptrs,
                ar.get(topk_idx),
                ar.get(x_rot),
                ar.get(gu),
                2 * inter,
                e,
                k_top,
                n,
            )
            .map_err(|e2| format!("inkling2 prefill: indexed gate_up: {e2:?}"))?;
            let act = ar.f32(gpu, slots * phys, "xts_act")?;
            hip(
                gpu.ffn_activation_rows_f32(&FfnActivationRows {
                    activation: situ,
                    gate: ar.get(gu),
                    gate_offset: 0,
                    gate_ld: 2 * inter,
                    up: ar.get(gu),
                    up_offset: inter,
                    up_ld: 2 * inter,
                    out: ar.get(act),
                    rows: slots,
                    logical_n: inter,
                    phys_n: phys,
                    round_inputs: false,
                    round_output: false,
                    awq: FfnAwq::PerExpert {
                        table: &xl.down_awq_ptrs,
                        row_expert: ar.get(topk_idx),
                        n_experts: n_exp,
                    },
                }),
                "situ",
            )?;
            let rot = ar.f32(gpu, slots * phys, "xts_rot")?;
            hip(
                gpu.rotate_x_mq_batched(ar.get(act), ar.get(rot), phys, slots),
                "act rotate",
            )?;
            let down = ar.f32(gpu, slots * e, "xts_down")?;
            run_uniform_moe_down_expanded(
                gpu,
                DType::MQ4G256V2,
                &xl.down_ptrs,
                ar.get(topk_idx),
                ar.get(rot),
                ar.get(down),
                e,
                phys,
                k_top,
                n,
            )
            .map_err(|e2| format!("inkling2 prefill: indexed down: {e2:?}"))?;
            combine(gpu, cfg, ar, down, None, topk_idx, topk_w, moe_raw, n)
        }
        true => {
            let tier = c.routes.experts;
            let m_total = grouped_moe_m_total_bound(slots, n_exp);
            let (counts, offsets, sorted, tiles, inv) = match fused_bufs {
                Some(b) => b,
                None => (
                    ar.f32(gpu, n_exp, "moe_counts")?,
                    ar.f32(gpu, n_exp + 1, "moe_offsets")?,
                    ar.f32(gpu, m_total, "moe_sorted")?,
                    ar.f32(gpu, m_total / MOE_GROUPED_BLOCK_M, "moe_tiles")?,
                    ar.f32(gpu, slots, "moe_inv")?,
                ),
            };
            let y_gu = ar.push(view(&c.scratch.y_gu, 0, &[m_total * 2 * inter])?);
            let gu_tables = GroupedQt44Tables {
                expert_weight_ptrs: &xl.gu_ptrs,
                weight_dtype: xl.gu_dtype,
                expert_tile_ids: ar.get(tiles),
                expert_offsets: ar.get(offsets),
                sorted_slot_index: ar.get(sorted),
            };
            match x_rot {
                None => {
                    let prepared = if route_row {
                        hip(
                            gpu.inkling2_fz_route_row(&Inkling2FzRouteRow {
                                logits: ar.get(route.logits),
                                correction_bias: layer.router_bias.as_ref(),
                                eps: INKLING2_ROUTE_EPS,
                                scale: cfg.route_scale,
                                topk_idx: ar.get(topk_idx),
                                topk_w: ar.get(topk_w),
                                counts: ar.get(counts),
                                offsets: ar.get(offsets),
                                sorted: ar.get(sorted),
                                tiles: ar.get(tiles),
                                inverse: ar.get(inv),
                                x: ar.get(ffn_normed),
                                awq_ptrs: &xl.gu_awq_ptrs,
                                n_experts: n_exp,
                                top_k: k_top,
                                k: e,
                                m_total_max: m_total,
                                block_m: MOE_GROUPED_BLOCK_M,
                            }),
                            "route row",
                        )?
                    } else {
                        // Blocked A8 gfx1201: scatter, then the producer quantizes
                        // straight into the A8 sidecar (no f32 `x_rot` round trip).
                        // The fused router already ran the whole scatter.
                        if !route.fused {
                            hip(
                                gpu.moe_scatter_fused_k8(
                                    ar.get(topk_idx),
                                    ar.get(counts),
                                    ar.get(offsets),
                                    ar.get(sorted),
                                    ar.get(tiles),
                                    ar.get(inv),
                                    slots,
                                    n_exp,
                                    m_total,
                                    MOE_GROUPED_BLOCK_M,
                                ),
                                "moe scatter",
                            )?;
                        }
                        let reservation = hip(gpu.reserve_int8_mmq(e, slots), "int8 reserve")?;
                        let (s1, s2) = mq_signs_ptrs(gpu)?;
                        let mut b = KernargBlob::new();
                        // v2 (byte-identical twin): expert-sorted waves over the scatter tables.
                        let gu_v2 = gpu.arch_caps.is_gfx1201()
                            && *PRODUCER_GU_V2
                            && MOE_GROUPED_BLOCK_M > 0
                            && m_total % MOE_GROUPED_BLOCK_M == 0;
                        b.push_ptr(ptr(ar.get(ffn_normed)));
                        b.push_ptr(reservation.ptr() as *const c_void);
                        b.push_ptr(ptr(&xl.gu_awq_ptrs));
                        let grid = if gu_v2 {
                            b.push_ptr(ptr(ar.get(sorted)));
                            b.push_ptr(ptr(ar.get(tiles)));
                            b.push_ptr(ptr(ar.get(inv)));
                            b.push_ptr(s1);
                            b.push_ptr(s2);
                            b.push_i32(e as i32);
                            b.push_i32(n_exp as i32);
                            b.push_i32(k_top as i32);
                            b.push_i32(slots as i32);
                            b.push_i32(m_total as i32);
                            b.push_i32(MOE_GROUPED_BLOCK_M as i32);
                            // tile x group waves, then one wave per 32 slots for the unrouted-slot zero blocks
                            (m_total / MOE_GROUPED_BLOCK_M) * (e / 256) + slots.div_ceil(32)
                        } else {
                            b.push_ptr(ptr(ar.get(topk_idx)));
                            b.push_ptr(s1);
                            b.push_ptr(s2);
                            b.push_i32(e as i32);
                            b.push_i32(n_exp as i32);
                            b.push_i32(k_top as i32);
                            b.push_i32(slots as i32);
                            (e / 256) * slots
                        };
                        launch(
                            gpu,
                            if gu_v2 {
                                PF_V2_GU_SYMBOL
                            } else {
                                "ink_pf_rotate_awq_slots_i8"
                            },
                            [grid_u32(grid, "awq slots i8")?, 1, 1],
                            [32, 1, 1],
                            0,
                            b,
                        )?;
                        Int8MmqPrepared::from_reservation(reservation)
                    };
                    let xq = hip(
                        gpu.int8_mmq_prepared_ptr(&prepared, e, slots),
                        "int8 prepared",
                    )?;
                    grouped_qt44_gemm_prepared(
                        gpu,
                        tier,
                        &gu_tables,
                        xq,
                        ar.get(y_gu),
                        2 * inter,
                        e,
                        1,
                        m_total,
                        slots,
                    )
                }
                Some(x_rot) => {
                    hip(
                        gpu.moe_scatter_fused_k8(
                            ar.get(topk_idx),
                            ar.get(counts),
                            ar.get(offsets),
                            ar.get(sorted),
                            ar.get(tiles),
                            ar.get(inv),
                            slots,
                            n_exp,
                            m_total,
                            MOE_GROUPED_BLOCK_M,
                        ),
                        "moe scatter",
                    )?;
                    grouped_qt44_gemm_tier(
                        gpu,
                        tier,
                        &gu_tables,
                        ar.get(x_rot),
                        ar.get(y_gu),
                        2 * inter,
                        e,
                        1,
                        m_total,
                        slots,
                    )
                }
            }
            .map_err(|e2| format!("inkling2 prefill: grouped gate_up: {e2}"))?;
            let y_dn = ar.push(view(&c.scratch.y_dn, 0, &[m_total * e])?);
            let fused = tier == PrefillActTier::A8
                && (gpu.flags.gfx12_producer_quant_fused_enabled()
                    || (n == 1 && one_row_glue(&gpu.arch_caps).down_producer));
            let planes = if fused {
                None
            } else {
                // SiTU rows over `x_rot` (the gate_up GEMM has read it), rotated
                // rows over `y_gu` (SiTU reads it before the rotation writes).
                let act = ar.push(view(&c.scratch.x_rot, 0, &[slots, phys])?);
                let rot = ar.push(view(&c.scratch.y_gu, 0, &[slots, phys])?);
                Some((act, rot))
            };
            let dn_tables = GroupedQt44Tables {
                expert_weight_ptrs: &xl.down_ptrs,
                weight_dtype: DType::MQ4G256V2,
                expert_tile_ids: ar.get(tiles),
                expert_offsets: ar.get(offsets),
                sorted_slot_index: ar.get(sorted),
            };
            match planes {
                None => {
                    // SiTU + down AWQ + pad + FWHT + block_i8_128 in one launch (bitwise the
                    // three-stage chain + `ensure_int8_mmq_x`), straight into the A8 sidecar.
                    let reservation = hip(gpu.reserve_int8_mmq(phys, slots), "int8 reserve")?;
                    let (situ_beta, situ_linear_beta) = (cfg.situ_beta, cfg.situ_linear_beta);
                    // v2 twin (byte-identical) when [`situ_down_v2`] selects it for this launch; the grouped
                    // row count is a multiple of the (even) block, so even.
                    let dn_v2 = situ_down_v2(gpu, cfg) && m_total % 2 == 0;
                    let prepared = if dn_v2 {
                        let (s1, s2) = mq_signs_ptrs(gpu)?;
                        let mut b = KernargBlob::new();
                        b.push_ptr(ptr(ar.get(y_gu)));
                        b.push_ptr(ptr(ar.get(sorted)));
                        b.push_ptr(ptr(ar.get(tiles)));
                        b.push_ptr(ptr(&xl.down_awq_ptrs));
                        b.push_ptr(s1);
                        b.push_ptr(s2);
                        b.push_ptr(reservation.ptr() as *const c_void);
                        b.push_i32(m_total as i32);
                        b.push_i32(MOE_GROUPED_BLOCK_M as i32);
                        b.push_i32(inter as i32);
                        b.push_i32(n_exp as i32);
                        b.push_i32(slots as i32);
                        b.push_f32(situ_beta);
                        b.push_f32(situ_linear_beta);
                        launch(
                            gpu,
                            PF_V2_DN_SYMBOL,
                            [
                                grid_u32(m_total * (inter / 256) + m_total / 2, "situ down v2")?,
                                1,
                                1,
                            ],
                            [32, 1, 1],
                            0,
                            b,
                        )?;
                        Int8MmqPrepared::from_reservation(reservation)
                    } else {
                        hip(
                            gpu.ffn_activation_grouped_rotate_i8_f32(
                                &FfnActivationGroupedI8 {
                                    activation: situ,
                                    y_grouped: ar.get(y_gu),
                                    sorted_slot_index: ar.get(sorted),
                                    expert_tile_ids: ar.get(tiles),
                                    x_out: None,
                                    m_total,
                                    block_m: MOE_GROUPED_BLOCK_M,
                                    logical_n: inter,
                                    phys_n: phys,
                                    total_slots: slots,
                                    round_inputs: false,
                                    round_output: false,
                                    awq_table: Some(&xl.down_awq_ptrs),
                                    n_experts: n_exp,
                                },
                                reservation,
                            ),
                            "grouped situ i8",
                        )?
                    };
                    let xq = hip(
                        gpu.int8_mmq_prepared_ptr(&prepared, phys, slots),
                        "int8 prepared",
                    )?;
                    grouped_qt44_gemm_prepared(
                        gpu,
                        tier,
                        &dn_tables,
                        xq,
                        ar.get(y_dn),
                        e,
                        phys,
                        1,
                        m_total,
                        slots,
                    )
                    .map_err(|e2| format!("inkling2 prefill: grouped down: {e2}"))?;
                }
                Some((act, rot)) => {
                    hip(
                        gpu.ffn_activation_grouped_f32(&FfnActivationGrouped {
                            activation: situ,
                            y_grouped: ar.get(y_gu),
                            sorted_slot_index: ar.get(sorted),
                            expert_tile_ids: ar.get(tiles),
                            out: ar.get(act),
                            m_total,
                            block_m: MOE_GROUPED_BLOCK_M,
                            logical_n: inter,
                            phys_n: phys,
                            round_inputs: false,
                            round_output: false,
                            awq_table: Some(&xl.down_awq_ptrs),
                            n_experts: n_exp,
                        }),
                        "grouped situ",
                    )?;
                    // rot allocated above
                    hip(
                        gpu.rotate_x_mq_batched(ar.get(act), ar.get(rot), phys, slots),
                        "act rotate",
                    )?;
                    gpu.scratch
                        .invalidate_x_caches_for(ar.get(rot).buf.as_ptr());
                    grouped_qt44_gemm_tier(
                        gpu,
                        tier,
                        &dn_tables,
                        ar.get(rot),
                        ar.get(y_dn),
                        e,
                        phys,
                        1,
                        m_total,
                        slots,
                    )
                    .map_err(|e2| format!("inkling2 prefill: grouped down: {e2}"))?;
                }
            }
            combine(gpu, cfg, ar, y_dn, Some(inv), topk_idx, topk_w, moe_raw, n)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn combine(
    gpu: &mut Gpu,
    cfg: &Inkling2Config,
    ar: &mut Arena,
    down_rows: T,
    row_of_slot: Option<T>,
    topk_idx: T,
    topk_w: T,
    out: T,
    rows: usize,
) -> Result<(), String> {
    hip(
        gpu.ffn_moe_combine_f32(&MoeCombine {
            order: CombineOrder::Rank,
            round_expert_outputs: false,
            round_routed_sum: false,
            round_final: false,
            down_rows: ar.get(down_rows),
            row_of_slot: row_of_slot.map(|t| ar.get(t)),
            topk_indices: ar.get(topk_idx),
            topk_weights: ar.get(topk_w),
            shared: None,
            routed_out: None,
            out: ar.get(out),
            rows,
            hidden: cfg.n_embd,
            top_k: cfg.n_expert_used,
            n_experts: cfg.n_experts,
        }),
        "combine",
    )
}

// ---------------------------------------------------------------------------
// Block driver (mirrors gpu_forward::drive_body over [rows, e] streams)
// ---------------------------------------------------------------------------

#[derive(Default)]
struct Owned {
    x: Option<GpuTensor>,
    blocks: Vec<GpuTensor>,
    prelude_x: Option<GpuTensor>,
    prelude_blocks: Vec<GpuTensor>,
    prev_blocks: Vec<GpuTensor>,
    prev_out: Option<GpuTensor>,
    /// The first visit began: session state (conv, KV rows) may have been
    /// written in place, so a failed block latches the state.
    touched: bool,
}

impl Owned {
    fn free(self, gpu: &mut Gpu) {
        for t in self
            .x
            .into_iter()
            .chain(self.blocks)
            .chain(self.prelude_x)
            .chain(self.prelude_blocks)
            .chain(self.prev_blocks)
            .chain(self.prev_out)
        {
            let _ = gpu.free_tensor(t);
        }
    }
}

#[derive(Clone, Copy)]
enum HeadRows {
    None,
    Last,
    /// Rows `>= from` (block-relative).
    From(usize),
}

#[allow(clippy::too_many_arguments)]
fn step(
    gpu: &mut Gpu,
    c: &BlockCtx<'_>,
    gs: &mut Gs<'_, '_>,
    o: &mut Owned,
    visit: usize,
    core_i: Option<usize>,
    trace: &mut Option<&mut Vec<Vec<f32>>>,
) -> Result<(), String> {
    gs.check_eager_fault(c.p, c.rows, visit)?;
    let cfg = c.cfg;
    let gw = c.gw;
    let phys = cfg.loop_cfg.layer_phys(visit);
    if let (Some(taps), Some(t)) = (c.taps, TAP_VISITS[..3].iter().position(|&v| v == visit)) {
        let x = o.x.as_ref().ok_or("inkling2 prefill: missing x")?;
        tap_copy(gpu, x, taps, 0, c.rows, cfg.n_embd, t)?;
    }
    let x = o.x.take().ok_or("inkling2 prefill: missing x")?;
    let msgs = match core_i {
        Some(i) => {
            let skip = o.prelude_blocks.len() + 1;
            if o.prev_blocks.len() < skip {
                let _ = gpu.free_tensor(x);
                return Err(format!(
                    "inkling2 prefill: pass prev_blocks {} < skip {skip}",
                    o.prev_blocks.len()
                ));
            }
            let Some(ctrls) = gw.layers[phys].controllers.as_ref() else {
                let _ = gpu.free_tensor(x);
                return Err(format!(
                    "inkling2 prefill: core layer {phys} missing controllers"
                ));
            };
            Some((
                &o.prev_blocks[skip..],
                o.prev_out.as_ref().expect("prev_out"),
                &gw.cross_pass[i],
                ctrls,
            ))
        }
        None => None,
    };
    let vo = match run_visit_rows(
        gpu,
        c,
        &gw.layers[phys],
        &x,
        &o.blocks,
        visit,
        phys,
        msgs,
        gs,
    ) {
        Ok(v) => v,
        Err(e) => {
            let _ = gpu.free_tensor(x);
            return Err(e);
        }
    };
    let _ = gpu.free_tensor(x);
    if let Some(p) = vo.push {
        o.blocks.push(p);
    }
    if let Some(t) = trace.as_mut() {
        let row = hip(
            gpu.download_f32(&view(&vo.visit_out, 0, &[c.rows * cfg.n_embd])?),
            "trace",
        )?;
        t[visit].extend_from_slice(&row);
    }
    o.x = Some(vo.visit_out);
    Ok(())
}

/// Embed + all 48 visits for a block of `c.rows` rows (single sequence or
/// multi-lane decode epoch). Leaves `o.x` and `o.blocks` ready for the head.
fn drive_trunk(
    gpu: &mut Gpu,
    c: &BlockCtx<'_>,
    gs: &mut Gs<'_, '_>,
    ids: &[u32],
    o: &mut Owned,
    mut trace: Option<&mut Vec<Vec<f32>>>,
) -> Result<(), String> {
    let cfg = c.cfg;
    let gw = c.gw;
    let n = c.rows;
    let e = cfg.n_embd;
    let ne = n * e;
    if gw.layers.len() != cfg.n_phys {
        return Err(format!(
            "inkling2 prefill: {} layers != n_phys {}",
            gw.layers.len(),
            cfg.n_phys
        ));
    }
    let core_len = cfg.loop_cfg.core_end - cfg.loop_cfg.core_start;
    if gw.cross_pass.len() != core_len {
        return Err(format!(
            "inkling2 prefill: {} cross_pass != core_len {core_len}",
            gw.cross_pass.len()
        ));
    }
    // Embed: the rows' packed bytes gathered on the host (no host decode), one
    // upload into the scratch staging, the qt44 decode on the device (bitwise
    // the host decoder) into `x_rot`'s head, batched token RMSNorm.
    let mut packed = Vec::new();
    gw.embed_packed.gather_rows(ids, &mut packed)?;
    hip(
        gpu.upload_stream_ordered(&c.scratch.embed.buf, &packed),
        "embed upload",
    )?;
    let emb = view(&c.scratch.x_rot, 0, &[n, e])?;
    hip(
        gpu.inkling2_embed_qt44_rows(&c.scratch.embed, &emb, n, e),
        "embed decode",
    )?;
    let tok = hip(gpu.alloc_tensor(&[ne], DType::F32), "tok alloc")?;
    let r = gpu.rmsnorm_batched(&emb, &gw.embed_norm, &tok, n, e, cfg.rms_norm_eps);
    o.x = Some(tok);
    hip(r, "embed norm")?;
    // From here a visit may write KV rows and the conv state in place.
    o.touched = true;
    let mut visit = 0usize;
    for _ in 0..cfg.loop_cfg.core_start {
        step(gpu, c, gs, o, visit, None, &mut trace)?;
        visit += 1;
    }
    o.prelude_x = Some(dup(gpu, o.x.as_ref().expect("x"), ne, "prelude_x")?);
    for b in std::mem::take(&mut o.blocks) {
        let d = dup(gpu, &b, ne, "prelude_block");
        let _ = gpu.free_tensor(b);
        o.prelude_blocks.push(d?);
    }
    for i in 0..o.prelude_blocks.len() {
        let d = dup(gpu, &o.prelude_blocks[i], ne, "prev_block")?;
        o.prev_blocks.push(d);
    }
    o.prev_out = Some(dup(gpu, o.prelude_x.as_ref().expect("x"), ne, "prev_out")?);
    for pass in 0..cfg.loop_cfg.num_passes {
        if let Some(x) = o.x.take() {
            let _ = gpu.free_tensor(x);
        }
        for b in o.blocks.drain(..) {
            let _ = gpu.free_tensor(b);
        }
        o.x = Some(dup(gpu, o.prelude_x.as_ref().expect("x"), ne, "pass x")?);
        for i in 0..o.prelude_blocks.len() {
            let d = dup(gpu, &o.prelude_blocks[i], ne, "pass block")?;
            o.blocks.push(d);
        }
        for i in 0..core_len {
            let core_i = if pass > 0 { Some(i) } else { None };
            step(gpu, c, gs, o, visit, core_i, &mut trace)?;
            visit += 1;
        }
        if pass + 1 < cfg.loop_cfg.num_passes {
            for b in o.prev_blocks.drain(..) {
                let _ = gpu.free_tensor(b);
            }
            for i in 0..o.blocks.len() {
                let d = dup(gpu, &o.blocks[i], ne, "prev block")?;
                o.prev_blocks.push(d);
            }
            if let Some(p) = o.prev_out.take() {
                let _ = gpu.free_tensor(p);
            }
            o.prev_out = Some(dup(gpu, o.x.as_ref().expect("x"), ne, "prev out")?);
        }
    }
    for _ in cfg.loop_cfg.core_end..cfg.n_phys {
        step(gpu, c, gs, o, visit, None, &mut trace)?;
        visit += 1;
    }
    if visit != cfg.loop_cfg.n_slot() {
        return Err(format!(
            "inkling2 prefill: visit count {visit} != {}",
            cfg.loop_cfg.n_slot()
        ));
    }
    Ok(())
}

/// One block: embed, 48 visits, then the head on the requested rows. Returns
/// `(position, unpadded logits)` per head row; advances `gs.seq_pos`.
fn drive_block(
    gpu: &mut Gpu,
    c: &BlockCtx<'_>,
    gs: &mut Inkling2GpuState,
    ids: &[u32],
    o: &mut Owned,
    head: HeadRows,
    trace: Option<&mut Vec<Vec<f32>>>,
) -> Result<Vec<(usize, Vec<f32>)>, String> {
    let mut g = Gs::Live(gs);
    drive_trunk(gpu, c, &mut g, ids, o, trace)?;
    let gs = g.live()?;
    if let Some(taps) = c.taps {
        tap_final(gpu, c, o, head, taps)?;
    }
    let heads = head_rows(gpu, c, o, head)?;
    // Publish the cursors only now, after the head rows are read back: a failed
    // block moves none of them (the caller latches the state, see
    // `prefill_blocks`).
    gs.commit_step_rows(c.p, c.rows);
    Ok(heads)
}

/// Final mix over the block streams and the final norm: `states` are the
/// `[rows, e]` block views plus the last x; `hidden` receives `[rows, e]`.
fn head_hidden(
    gpu: &mut Gpu,
    cfg: &Inkling2Config,
    gw: &Inkling2GpuWeights,
    states: &[&GpuTensor],
    hidden: &GpuTensor,
    rows: usize,
) -> Result<(), String> {
    let e = cfg.n_embd;
    let row = FzRow {
        raw: None,
        targets: vec![FzTarget {
            gamma: Some(&gw.norm),
            eps: cfg.rms_norm_eps,
            out: Some((hidden, e)),
            rots: Vec::new(),
        }],
    };
    fz(
        gpu,
        states,
        Some(&gw.output_query),
        &[row],
        rows,
        e,
        cfg.rms_norm_eps,
    )
}

/// LM head and softcap over `take` hidden rows into `logits [take, vocab]`.
fn head_logits(
    gpu: &mut Gpu,
    cfg: &Inkling2Config,
    gw: &Inkling2GpuWeights,
    hidden: &GpuTensor,
    logits: &GpuTensor,
    take: usize,
    gemm: bool,
) -> Result<(), String> {
    linear(gpu, &gw.unembed, hidden, logits, take, gemm)?;
    hip(
        gpu.logit_softcap_f32(logits, take * cfg.vocab_size, cfg.softcap),
        "softcap",
    )
}

/// Copy `src [rows, e]` into tap slot `slot` of block rows `row0..row0 + rows`
/// of `taps` (`[block rows, 4, e]`): one strided device copy.
fn tap_copy(
    gpu: &mut Gpu,
    src: &GpuTensor,
    taps: &GpuTensor,
    row0: usize,
    rows: usize,
    e: usize,
    slot: usize,
) -> Result<(), String> {
    if TAP_ROW != 4 * e {
        return Err(format!("inkling2 prefill taps: n_embd {e} != tap width"));
    }
    let dst = view(taps, row0 * TAP_ROW, &[rows * TAP_ROW])?;
    gpu.copy_rows_strided_f32(
        &view(src, 0, &[rows * e])?,
        &dst,
        rows,
        e,
        e,
        TAP_ROW,
        slot * e,
        None,
    )
    .map_err(|er| format!("inkling2 prefill taps: copy: {er:?}"))
}

/// The fourth tap of every row of the block: the final normalized hidden state
/// that feeds the LM head, produced by the head's own mix + norm. The head rows
/// `r0..n` take the same `head_hidden` call (same row count, same inputs) that
/// [`head_rows`] runs for the logits; the rows before them, which the logits
/// path skips, take one call over `0..r0`.
fn tap_final(
    gpu: &mut Gpu,
    c: &BlockCtx<'_>,
    o: &Owned,
    head: HeadRows,
    taps: &GpuTensor,
) -> Result<(), String> {
    let cfg = c.cfg;
    let gw = c.gw;
    let n = c.rows;
    let e = cfg.n_embd;
    let r0 = match head {
        HeadRows::None => n,
        HeadRows::Last => n - 1,
        HeadRows::From(f) => f.min(n),
    };
    if gw.output_query.buf.size() / 4 != e {
        return Err(format!(
            "inkling2 prefill taps: output_query len {} != {e}",
            gw.output_query.buf.size() / 4
        ));
    }
    let x = o.x.as_ref().ok_or("inkling2 prefill taps: missing x")?;
    for (lo, hi) in [(0, r0), (r0, n)] {
        let rows = hi - lo;
        if rows == 0 {
            continue;
        }
        let mut states = Vec::with_capacity(o.blocks.len() + 1);
        for b in o.blocks.iter().chain(std::iter::once(x)) {
            states.push(view(b, lo * e, &[rows, e])?);
        }
        let refs: Vec<&GpuTensor> = states.iter().collect();
        let hidden = hip(gpu.alloc_tensor(&[rows * e], DType::F32), "tap hidden")?;
        let r = head_hidden(gpu, cfg, gw, &refs, &hidden, rows)
            .and_then(|()| tap_copy(gpu, &hidden, taps, lo, rows, e, 3));
        let _ = gpu.free_tensor(hidden);
        r?;
    }
    Ok(())
}

/// Final mix over the block streams, final norm, LM head + softcap on the
/// requested rows. `Last` runs the singleton head arithmetic on the last row.
fn head_rows(
    gpu: &mut Gpu,
    c: &BlockCtx<'_>,
    o: &Owned,
    head: HeadRows,
) -> Result<Vec<(usize, Vec<f32>)>, String> {
    if let Some(w) = c.win {
        return window::head_rows(gpu, c, w, o, head);
    }
    let cfg = c.cfg;
    let gw = c.gw;
    let n = c.rows;
    let e = cfg.n_embd;
    let r0 = match head {
        HeadRows::None => return Ok(Vec::new()),
        HeadRows::Last => n - 1,
        HeadRows::From(f) => f.min(n),
    };
    let rows = n - r0;
    if rows == 0 {
        return Ok(Vec::new());
    }
    if gw.output_query.buf.size() / 4 != e {
        return Err(format!(
            "inkling2 prefill: output_query len {} != {e}",
            gw.output_query.buf.size() / 4
        ));
    }
    let x = o.x.as_ref().ok_or("inkling2 prefill: missing x")?;
    let mut ar = Arena::default();
    let r = (|| -> Result<Vec<(usize, Vec<f32>)>, String> {
        let mut states = Vec::with_capacity(o.blocks.len() + 1);
        for b in o.blocks.iter().chain(std::iter::once(x)) {
            states.push(view(b, r0 * e, &[rows, e])?);
        }
        let refs: Vec<&GpuTensor> = states.iter().collect();
        let hidden = ar.f32(gpu, rows * e, "hidden")?;
        head_hidden(gpu, cfg, gw, &refs, ar.get(hidden), rows)?;
        let vocab = cfg.vocab_size;
        let mut out = Vec::with_capacity(rows);
        const HEAD_ROWS: usize = 64;
        // One logits buffer for every 64-row chunk: each chunk is downloaded
        // (synchronously) before the next overwrites it, so the scored head
        // holds 64 rows of logits, not the whole block's.
        let logits_buf = ar.f32(gpu, HEAD_ROWS.min(rows) * vocab, "logits")?;
        let mut done = 0;
        while done < rows {
            let take = HEAD_ROWS.min(rows - done);
            let logits = ar.push(view(ar.get(logits_buf), 0, &[take * vocab])?);
            let hv = view(ar.get(hidden), done * e, &[take, e])?;
            head_logits(gpu, cfg, gw, &hv, ar.get(logits), take, c.mode.gemm)?;
            if take == 1 {
                if let Some(dst) = c.device_head {
                    // Engine loop: copy the unpadded row directly into the
                    // runner's device head (no D2H / H2D round-trip).
                    hip(
                        gpu.memcpy_dtod_at_auto(
                            &dst.buf,
                            0,
                            &ar.get(logits).buf,
                            0,
                            cfg.unpadded_vocab_size * 4,
                        ),
                        "device logits copy",
                    )?;
                } else {
                    // One row (decode, `Last`): download the unpadded row itself.
                    let row = hip(
                        gpu.download_f32(&view(ar.get(logits), 0, &[cfg.unpadded_vocab_size])?),
                        "logits download",
                    )?;
                    out.push((c.p + r0 + done, row));
                }
            } else {
                let host = hip(
                    gpu.download_f32(&view(ar.get(logits), 0, &[take * vocab])?),
                    "logits download",
                )?;
                for i in 0..take {
                    let row = &host[i * vocab..i * vocab + cfg.unpadded_vocab_size];
                    out.push((c.p + r0 + done + i, row.to_vec()));
                }
            }
            done += take;
        }
        Ok(out)
    })();
    ar.free(gpu);
    r
}

/// Final mix, norm, LM head + softcap for one shared multi-lane decode epoch
/// (`c.rows` lanes, at most 64): row `b`'s unpadded logits into row `b` of
/// `head.logits` and, for a [`LanePick::Top1`] row, its argmax into slot `b`
/// of `head.top1` (the lane store reads both back).
fn lane_head_outs(
    gpu: &mut Gpu,
    c: &BlockCtx<'_>,
    o: &Owned,
    picks: &[hipfire_runtime::mesh_family::LanePick],
    head: hipfire_runtime::mesh_family::EpochHead<'_>,
) -> Result<(), String> {
    use hipfire_runtime::mesh_family::LanePick;
    let cfg = c.cfg;
    let gw = c.gw;
    let n = c.rows;
    let e = cfg.n_embd;
    let vocab = cfg.vocab_size;
    let unpadded = cfg.unpadded_vocab_size;
    if gw.output_query.buf.size() / 4 != e {
        return Err(format!(
            "inkling2 lane decode: output_query len {} != {e}",
            gw.output_query.buf.size() / 4
        ));
    }
    if head.logits.buf.size() < n * unpadded * 4 || head.top1.is_some_and(|t| t.buf.size() < n * 4)
    {
        return Err(format!(
            "inkling2 lane decode: the head buffers hold fewer than {n} rows"
        ));
    }
    let x = o.x.as_ref().ok_or("inkling2 lane decode: missing x")?;
    let mut ar = Arena::default();
    let r = (|| -> Result<(), String> {
        let mut states = Vec::with_capacity(o.blocks.len() + 1);
        for b in o.blocks.iter().chain(std::iter::once(x)) {
            states.push(view(b, 0, &[n, e])?);
        }
        let refs: Vec<&GpuTensor> = states.iter().collect();
        let hidden = ar.f32(gpu, n * e, "lane_hidden")?;
        head_hidden(gpu, cfg, gw, &refs, ar.get(hidden), n)?;
        let logits = ar.f32(gpu, n * vocab, "lane_logits")?;
        if gw.unembed.gpu_dtype == DType::MQ4G256V2 {
            hip(gpu.ensure_mq_signs(), "mq signs")?;
            let x_rot = ar.f32(gpu, n * gw.unembed.k, "lane_head_rot")?;
            hip(
                hipfire_runtime::llama::rotate_x_mq_batched_for(
                    gpu,
                    &gw.unembed,
                    ar.get(hidden),
                    ar.get(x_rot),
                    gw.unembed.k,
                    n,
                ),
                "lane head rotate",
            )?;
            window::dense_single(
                gpu,
                WindowDense::PmTile,
                true,
                &gw.unembed,
                ar.get(x_rot),
                ar.get(logits),
                n,
            )?;
            hip(
                gpu.logit_softcap_f32(ar.get(logits), n * vocab, cfg.softcap),
                "softcap",
            )?;
        } else {
            head_logits(gpu, cfg, gw, ar.get(hidden), ar.get(logits), n, c.mode.gemm)?;
        }
        let dst = view(head.logits, 0, &[n * unpadded])?;
        hip(
            gpu.copy_rows_strided_f32(
                &view(ar.get(logits), 0, &[n * vocab])?,
                &dst,
                n,
                unpadded,
                vocab,
                unpadded,
                0,
                None,
            ),
            "lane logits rows",
        )?;
        for (b, &pick) in picks.iter().enumerate() {
            if pick != LanePick::Top1 {
                continue;
            }
            let top1 = head.top1.ok_or("inkling2 lane row has no argmax slot")?;
            let slot = GpuTensor {
                buf: top1.buf.byte_view(b * 4, 4),
                shape: vec![4],
                dtype: DType::Raw,
            };
            hip(
                gpu.argmax_f32_batched(&view(&dst, b * unpadded, &[unpadded])?, &slot, unpadded, 1),
                "lane argmax",
            )?;
        }
        Ok(())
    })();
    ar.free(gpu);
    r
}

/// One shared decode epoch over `lanes.len() >= 2` independent lanes in a
/// single forward through all 48 visits and the LM head, reading the model
/// weights once. Each lane decodes `tokens[b]` at its own `seq_pos` against
/// its own KV planes and conv histories; row `b` writes the epoch head as
/// [`lane_head_outs`] says.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_lane_rows(
    cfg: &Inkling2Config,
    gw: &Inkling2GpuWeights,
    scratch: &PrefillScratch,
    routes: PrefillRoutes,
    gpu: &mut Gpu,
    lanes: &mut [&mut Inkling2GpuState],
    tokens: &[u32],
    picks: &[hipfire_runtime::mesh_family::LanePick],
    head: hipfire_runtime::mesh_family::EpochHead<'_>,
) -> Result<(), String> {
    let n = lanes.len();
    if n < 2 || n > 64 {
        return Err(format!(
            "inkling2 lane decode: row count {n} outside 2..=64"
        ));
    }
    if tokens.len() != n || picks.len() != n {
        return Err("inkling2 lane decode: mismatched lane row lengths".into());
    }
    if n > scratch.rows {
        return Err(format!(
            "inkling2 lane decode: {n} rows exceeds prefill scratch ({})",
            scratch.rows
        ));
    }
    if !blocked_prefill_arch(&gpu.arch_caps) {
        return Err(format!(
            "inkling2 lane decode: blocked sites are not available on {}",
            gpu.arch
        ));
    }
    if gw.layers.iter().any(|l| l.xts.is_none()) {
        return Err("inkling2 lane decode: needs the typed-XTS layout".into());
    }
    let mode = PrefillMode::BLOCKED;
    prefill_routes_executable(&gpu.arch_caps, routes, mode).map_err(|e| {
        format!(
            "inkling2 lane decode: {} cannot run {routes:?}: {e}",
            gpu.arch
        )
    })?;
    let codec0 = lanes[0].kv_codec;
    for (b, lgs) in lanes.iter().enumerate() {
        if lgs.verify_open {
            return Err(format!(
                "inkling2 lane decode: lane row {b} has an open verify window"
            ));
        }
        lgs.check_decode_health()?;
        if lgs.seq_pos + 1 > lgs.max_seq {
            return Err(format!(
                "inkling2 lane decode: lane row {b} pos {} beyond max_seq {}",
                lgs.seq_pos, lgs.max_seq
            ));
        }
        if lgs.kv_codec != codec0 {
            return Err("inkling2 lane decode: mixed KV codecs in one epoch".into());
        }
        if tokens[b] as usize >= cfg.unpadded_vocab_size {
            return Err("inkling2 lane decode: token outside vocabulary".into());
        }
    }
    ensure_kernels(gpu)?;
    ensure_pf_kernels(gpu)?;
    let mut maps = Vec::with_capacity(n);
    for lgs in lanes.iter() {
        match RowMaps::upload(gpu, lgs, lgs.seq_pos) {
            Ok(m) => maps.push(m),
            Err(e) => {
                for m in maps {
                    m.free(gpu);
                }
                return Err(e);
            }
        }
    }
    let q8_pos = if codec0.is_q8() {
        let pos_bytes: Vec<u8> = lanes
            .iter()
            .flat_map(|lgs| (lgs.seq_pos as i32).to_le_bytes())
            .collect();
        match upload_pooled_raw(gpu, &pos_bytes, "lane kv positions") {
            Ok(t) => Some(t),
            Err(e) => {
                for m in maps {
                    m.free(gpu);
                }
                return Err(e);
            }
        }
    } else {
        None
    };
    let saved = pin_dense_route(gpu, routes.dense);
    let mut o = Owned::default();
    let r = {
        let lctx = LaneRowSet {
            maps: &maps,
            q8_pos: q8_pos.as_ref(),
        };
        let ctx = BlockCtx {
            cfg,
            gw,
            scratch,
            mode,
            routes,
            rows: n,
            p: 0,
            row_maps: None,
            frozen: None,
            taps: None,
            win: None,
            lanes: Some(&lctx),
            lane_win: None,
            device_head: None,
        };
        let mut g = Gs::Lanes(lanes);
        drive_trunk(gpu, &ctx, &mut g, tokens, &mut o, None)
            .and_then(|()| lane_head_outs(gpu, &ctx, &o, picks, head))
    };
    gpu.flags = saved;
    if o.touched {
        if let Err(e) = &r {
            for lgs in lanes.iter_mut() {
                latch_after_stage_failure(
                    gpu,
                    lgs,
                    &format!("shared lane decode ({n} rows) failed: {e}"),
                );
            }
        }
    }
    o.free(gpu);
    if let Some(t) = q8_pos {
        let _ = gpu.free_tensor(t);
    }
    for m in maps {
        m.free(gpu);
    }
    r?;
    for lgs in lanes.iter_mut() {
        let pos = lgs.seq_pos;
        lgs.commit_step_rows(pos, 1);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Frozen decode seam (driven by `decode_step`): the one-row visit and head of
// this file over caller-owned memory, with no allocation and no state mutation.
// ---------------------------------------------------------------------------

/// Visit-temporary bump arena of the frozen body (host `Vec` capacity kept
/// across visits and steps).
pub(crate) struct FrozenScratch {
    ar: Arena,
}

impl FrozenScratch {
    pub(crate) fn over_slab(slab: GpuTensor) -> Self {
        Self {
            ar: Arena::over_slab(slab),
        }
    }

    /// Largest slab extent any visit has carved so far (bytes).
    pub(crate) fn high_water(&self) -> usize {
        self.ar.bump.as_ref().map_or(0, |b| b.high)
    }
}

/// The decode launch-selection scope of the stock one-row call: the dense
/// activation arm pinned to the load's routes and the ordinary-prefill intent.
pub(crate) struct FrozenScope {
    saved: Arc<rdna_compute::feature_flags::FeatureFlags>,
    ordinary: bool,
}

pub(crate) fn frozen_scope_enter(gpu: &mut Gpu, routes: PrefillRoutes) -> FrozenScope {
    let saved = pin_dense_route(gpu, routes.dense);
    let ordinary = gpu.ordinary_prefill_enter();
    FrozenScope { saved, ordinary }
}

/// Restores the caller's flags and intent; call on every exit.
pub(crate) fn frozen_scope_exit(gpu: &mut Gpu, scope: FrozenScope) {
    gpu.ordinary_prefill_exit(scope.ordinary);
    gpu.flags = scope.saved;
}

/// Copy `n` F32 words `src -> dst` with the stock bank-copy kernel.
pub(crate) fn frozen_copy(
    gpu: &mut Gpu,
    src: &GpuTensor,
    dst: &GpuTensor,
    n: usize,
) -> Result<(), String> {
    dup_into(gpu, src, dst, n)
}

/// One frozen visit `visit` (phys layer from the loop schedule) of the one-row
/// blocked body: input `x`, current blocks `blocks`, pass messages `msgs`;
/// writes `f.visit_out` (and `f.push_dst` on a block-push visit).
#[allow(clippy::too_many_arguments)]
pub(crate) fn frozen_visit(
    gpu: &mut Gpu,
    cfg: &Inkling2Config,
    gw: &Inkling2GpuWeights,
    gs: &Inkling2GpuState,
    scratch: &PrefillScratch,
    routes: PrefillRoutes,
    fs: &mut FrozenScratch,
    f: &FrozenVisit<'_>,
    x: &GpuTensor,
    blocks: &[GpuTensor],
    visit: usize,
    msgs: Option<Msgs<'_>>,
) -> Result<(), String> {
    let phys = cfg.loop_cfg.layer_phys(visit);
    fs.ar.rewind();
    let ctx = BlockCtx {
        cfg,
        gw,
        scratch,
        mode: PrefillMode::BLOCKED,
        routes,
        rows: 1,
        p: 0,
        row_maps: None,
        frozen: Some(f),
        taps: None,
        win: None,
        lanes: None,
        lane_win: None,
        device_head: None,
    };
    let mut g = Gs::Frozen(gs);
    visit_body(
        gpu,
        &ctx,
        &gw.layers[phys],
        x,
        blocks,
        visit,
        phys,
        msgs,
        &mut g,
        &mut fs.ar,
    )
    .map(|_| ())
}

/// Final mix, norm, LM head and softcap of the frozen body: `hidden [e]` and
/// `logits [vocab]` are caller-owned.
pub(crate) fn frozen_head(
    gpu: &mut Gpu,
    cfg: &Inkling2Config,
    gw: &Inkling2GpuWeights,
    blocks: &[GpuTensor],
    x: &GpuTensor,
    hidden: &GpuTensor,
    logits: &GpuTensor,
) -> Result<(), String> {
    let e = cfg.n_embd;
    if gw.output_query.buf.size() / 4 != e {
        return Err(format!(
            "inkling2 decode: output_query len {} != {e}",
            gw.output_query.buf.size() / 4
        ));
    }
    let views: Vec<GpuTensor> = blocks
        .iter()
        .chain(std::iter::once(x))
        .map(|b| view(b, 0, &[1, e]))
        .collect::<Result<_, _>>()?;
    let refs: Vec<&GpuTensor> = views.iter().collect();
    head_hidden(gpu, cfg, gw, &refs, hidden, 1)?;
    head_logits(gpu, cfg, gw, &view(hidden, 0, &[1, e])?, logits, 1, true)
}

/// Attention of a frozen one-row visit (its K/V already stored by the decode
/// epilogue): the device-position split-KV FA2 over the visit's constant ring.
#[allow(clippy::too_many_arguments)]
fn attn_one_row_pos(
    gpu: &mut Gpu,
    cfg: &Inkling2Config,
    layer: &Inkling2GpuLayer,
    gs: &Inkling2GpuState,
    f: &FrozenVisit<'_>,
    visit: usize,
    ar: &mut Arena,
    q: T,
    r: T,
    sinks: T,
    attn_heads: T,
) -> Result<(), String> {
    if !gs.attn_fa2 {
        return Err("inkling2 decode: the frozen body needs the FA2 decode attention".into());
    }
    let nh = cfg.n_head;
    let hd = cfg.head_dim;
    let rel = view(ar.get(r), 0, &[nh, cfg.n_rel])?;
    let sink = view(ar.get(sinks), 0, &[nh])?;
    let qv = view(ar.get(q), 0, &[nh, hd])?;
    let out = view(ar.get(attn_heads), 0, &[nh * hd])?;
    let a = Inkling2Fa2DecodePos {
        q: &qv,
        k_cache: &gs.k_cache[visit],
        v_cache: &gs.v_cache[visit],
        rel: &rel,
        table: &layer.rel_table,
        sink: &sink,
        lse: &gs.fa2_lse,
        oacc: &gs.fa2_oacc,
        out: &out,
        addr: Inkling2DecodeAddr {
            pos: f.pos,
            ring_rows: gs.visit_rows[visit] as u32,
        },
        n_rel: cfg.n_rel,
        n_extent: cfg.n_extent,
        split_cap: f.split_cap,
    };
    hip(
        if gs.kv_codec.is_q8() {
            gpu.inkling2_attn_decode_fa2_pos_q8(&a)
        } else {
            gpu.inkling2_attn_decode_fa2_pos(&a)
        },
        "attn fa2 pos",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mini() -> Inkling2Config {
        Inkling2Config::from_metadata_json(crate::TEST_METADATA).unwrap()
    }

    #[test]
    fn block_plan_takes_the_widest_rung_that_fits() {
        let cfg = mini();
        let need = |r| PrefillBlockPlan::need_bytes(&cfg, r);
        assert!(need(512) < need(1024) && need(1024) < need(2048));
        let pick = |b: Option<u64>| PrefillBlockPlan::choose(&cfg, b);
        assert_eq!(pick(Some(32 << 30)).rows, 2048);
        assert_eq!(pick(Some(32 << 30)).refused, None);
        assert_eq!(pick(Some(need(2048))).rows, 2048);
        let p = pick(Some(need(2048) - 1));
        assert_eq!((p.rows, p.refused), (1024, Some(2048)));
        assert_eq!(
            p.scratch_bytes + p.working_set_bytes + PREFILL_VRAM_HEADROOM_BYTES,
            need(1024)
        );
        assert_eq!(pick(Some(need(1024) - 1)).rows, 512);
        // Below the floor's need, and with no reading: the floor.
        assert_eq!(pick(Some(0)).rows, 512);
        let p = pick(None);
        assert_eq!((p.rows, p.refused), (512, Some(2048)));
        assert!(p.fallback_line(&cfg).unwrap().contains("512-row"));
        assert!(pick(Some(32 << 30)).fallback_line(&cfg).is_none());
        // A known budget below the floor's need is a load failure; an
        // unknown budget or a fitting floor is not.
        assert!(pick(Some(0)).unfit(&cfg).unwrap().contains("load refused"));
        assert!(pick(Some(need(512) - 1)).unfit(&cfg).is_some());
        assert!(pick(Some(need(512))).unfit(&cfg).is_none());
        assert!(pick(None).unfit(&cfg).is_none());
        assert!(pick(Some(32 << 30)).unfit(&cfg).is_none());
    }

    /// Weight Lever 2 admission ([`mq4l_prefill_admitted`]): the certified
    /// mq4l shape on exact gfx1100 with F16 KV admits; every other combo —
    /// uncertified file, any other card, any packed KV, router or expert
    /// dtype drift, empty layer list — refuses. The uniform file (qt13
    /// experts), the symmetric XTS file (qt44 experts) and dense-Lloyd
    /// experiments all land in the dtype-drift arms.
    #[test]
    fn mq4l_admission_is_exact_gfx1100_certified_f16() {
        use DType::{MQ4G256V2Lloyd, F16, MQ4G256, MQ4G256V2};
        let lloyd = Mq4lLayerDtypes {
            router: F16,
            gate_up: MQ4G256V2Lloyd,
            down: MQ4G256V2Lloyd,
        };
        let layers1 = [lloyd];
        let layers2 = [lloyd, lloyd];
        let admit = |cert: bool, arch: &str, kv: Inkling2KvCodec, layers: &[Mq4lLayerDtypes]| {
            use rdna_compute::arch_caps::ArchCaps;
            use rdna_compute::feature_flags::FeatureFlags;
            let caps = ArchCaps::new(arch, std::sync::Arc::new(FeatureFlags::for_test(arch)));
            mq4l_prefill_admitted(cert, &caps, kv, layers)
        };
        // The one admitted combo (one or many layers — all-Lloyd each).
        assert!(admit(true, "gfx1100", Inkling2KvCodec::F16, &layers1));
        assert!(admit(true, "gfx1100", Inkling2KvCodec::F16, &layers2));
        // Uncertified file never admits, even with Lloyd-looking dtypes.
        assert!(!admit(false, "gfx1100", Inkling2KvCodec::F16, &layers1));
        // Exact gfx1100 only: neither gfx1201, gfx1151, nor anything else.
        for arch in ["gfx1201", "gfx1151", "gfx942", "gfx1030", ""] {
            assert!(!admit(true, arch, Inkling2KvCodec::F16, &layers1), "{arch}");
        }
        // F16 KV only: every packed bring-up codec refuses.
        for kv in [
            Inkling2KvCodec::Q8,
            Inkling2KvCodec::Q4,
            Inkling2KvCodec::Fwht4Lloyd4,
            Inkling2KvCodec::Fwht3Lloyd3,
            Inkling2KvCodec::Fwht2Lloyd2,
        ] {
            assert!(!admit(true, "gfx1100", kv, &layers1));
        }
        // Router must stay F16.
        for router in [MQ4G256V2Lloyd, MQ4G256V2, MQ4G256] {
            assert!(!admit(
                true,
                "gfx1100",
                Inkling2KvCodec::F16,
                &[Mq4lLayerDtypes { router, ..lloyd }]
            ));
        }
        // Experts must both be qt52: symmetric-qt44 (XTS), uniform-qt13 and
        // dense-Lloyd shapes all refuse, and one bad layer poisons the load.
        for (gu, dn) in [
            (MQ4G256V2, MQ4G256V2Lloyd),
            (MQ4G256V2Lloyd, MQ4G256V2),
            (MQ4G256, MQ4G256),
            (F16, F16),
        ] {
            assert!(!admit(
                true,
                "gfx1100",
                Inkling2KvCodec::F16,
                &[Mq4lLayerDtypes {
                    router: F16,
                    gate_up: gu,
                    down: dn
                }]
            ));
        }
        assert!(!admit(
            true,
            "gfx1100",
            Inkling2KvCodec::F16,
            &[
                lloyd,
                Mq4lLayerDtypes {
                    router: F16,
                    gate_up: MQ4G256V2,
                    down: MQ4G256V2Lloyd,
                }
            ]
        ));
        // Empty layer list refuses.
        assert!(!admit(true, "gfx1100", Inkling2KvCodec::F16, &[]));
    }

    /// `ink_pf_kv_commit_packed` with 72-byte HFQ4-G128 rows against a host
    /// emulation: staged rows `[first_row, rows)` land at slot
    /// `(pos0 + r) % ring`, K and V, all 8 head planes, every other byte
    /// (including the canary row past each plane) untouched.
    #[test]
    #[ignore = "requires gfx1100 and the HIP toolchain"]
    fn gpu_packed_commit_matches_host_oracle_72b() {
        let mut gpu = Gpu::init().expect("GPU required");
        assert_eq!(gpu.arch, "gfx1100");
        ensure_pf_kernels(&mut gpu).expect("pf kernels");
        let row_bytes = 72usize;
        for (rows, first, pos0, ring) in [
            (1usize, 0usize, 0usize, 1024usize),
            (37, 0, 1000, 1024),
            (37, 5, 1000, 1024),
            (200, 136, 3, 64),
        ] {
            let mut ks_h = vec![0u8; 8 * rows * row_bytes];
            let mut vs_h = vec![0u8; 8 * rows * row_bytes];
            for (i, b) in ks_h.iter_mut().enumerate() {
                *b = ((i * 7919 + 17) % 251) as u8;
            }
            for (i, b) in vs_h.iter_mut().enumerate() {
                *b = ((i * 3571 + 29) % 251) as u8;
            }
            let ks = gpu
                .upload_raw(&ks_h, &[ks_h.len()])
                .expect("commit ks staging");
            let vs = gpu
                .upload_raw(&vs_h, &[vs_h.len()])
                .expect("commit vs staging");
            // One canary row past each plane.
            let init = vec![0xa5u8; (ring + 1) * row_bytes];
            let kc: Vec<GpuTensor> = (0..8)
                .map(|_| gpu.upload_raw(&init, &[init.len()]).expect("kc"))
                .collect();
            let vc: Vec<GpuTensor> = (0..8)
                .map(|_| gpu.upload_raw(&init, &[init.len()]).expect("vc"))
                .collect();
            let mut b = KernargBlob::new();
            b.push_ptr(ptr(&ks));
            b.push_ptr(ptr(&vs));
            for t in &kc {
                b.push_ptr(ptr(t));
            }
            for t in &vc {
                b.push_ptr(ptr(t));
            }
            b.push_i32(rows as i32);
            b.push_i32(first as i32);
            b.push_i32(pos0 as i32);
            b.push_i32(ring as i32);
            b.push_i32(row_bytes as i32);
            b.pad_to(16);
            let bytes = (rows - first) * 8 * row_bytes;
            gpu.launch_kernel_blob(
                "ink_pf_kv_commit_packed",
                [bytes.div_ceil(256) as u32, 1, 1],
                [256, 1, 1],
                0,
                b.as_mut_slice(),
            )
            .expect("packed commit launch");
            for h in 0..8 {
                let mut want_k = init.clone();
                let mut want_v = init.clone();
                for r in first..rows {
                    let slot = (pos0 + r) % ring;
                    want_k[slot * row_bytes..(slot + 1) * row_bytes].copy_from_slice(
                        &ks_h[(h * rows + r) * row_bytes..(h * rows + r + 1) * row_bytes],
                    );
                    want_v[slot * row_bytes..(slot + 1) * row_bytes].copy_from_slice(
                        &vs_h[(h * rows + r) * row_bytes..(h * rows + r + 1) * row_bytes],
                    );
                }
                assert_eq!(
                    gpu.download_raw_bytes(&kc[h]).expect("dl kc"),
                    want_k,
                    "commit K plane {h} rows={rows} first={first} pos0={pos0} ring={ring}"
                );
                assert_eq!(
                    gpu.download_raw_bytes(&vc[h]).expect("dl vc"),
                    want_v,
                    "commit V plane {h} rows={rows} first={first} pos0={pos0} ring={ring}"
                );
            }
            for t in kc.into_iter().chain(vc).chain([ks, vs]) {
                gpu.free_tensor(t).expect("free");
            }
        }
    }

    /// `ink_pf_kv_commit_packed` with 68-byte fwht4/lloyd4 rows against a host
    /// emulation: staged rows `[first_row, rows)` land at slot
    /// `(pos0 + r) % ring`, K and V, all 8 head planes, every other byte
    /// (including the canary row past each plane) untouched.
    #[test]
    #[ignore = "requires gfx1100 and the HIP toolchain"]
    fn gpu_packed_commit_matches_host_oracle_68b() {
        let mut gpu = Gpu::init().expect("GPU required");
        assert_eq!(gpu.arch, "gfx1100");
        ensure_pf_kernels(&mut gpu).expect("pf kernels");
        let row_bytes = 68usize;
        for (rows, first, pos0, ring) in [
            (1usize, 0usize, 0usize, 1024usize),
            (37, 0, 1000, 1024),
            (37, 5, 1000, 1024),
            (200, 136, 3, 64),
        ] {
            let mut ks_h = vec![0u8; 8 * rows * row_bytes];
            let mut vs_h = vec![0u8; 8 * rows * row_bytes];
            for (i, b) in ks_h.iter_mut().enumerate() {
                *b = ((i * 7919 + 17) % 251) as u8;
            }
            for (i, b) in vs_h.iter_mut().enumerate() {
                *b = ((i * 3571 + 29) % 251) as u8;
            }
            let ks = gpu
                .upload_raw(&ks_h, &[ks_h.len()])
                .expect("commit ks staging");
            let vs = gpu
                .upload_raw(&vs_h, &[vs_h.len()])
                .expect("commit vs staging");
            // One canary row past each plane.
            let init = vec![0xa5u8; (ring + 1) * row_bytes];
            let kc: Vec<GpuTensor> = (0..8)
                .map(|_| gpu.upload_raw(&init, &[init.len()]).expect("kc"))
                .collect();
            let vc: Vec<GpuTensor> = (0..8)
                .map(|_| gpu.upload_raw(&init, &[init.len()]).expect("vc"))
                .collect();
            let mut b = KernargBlob::new();
            b.push_ptr(ptr(&ks));
            b.push_ptr(ptr(&vs));
            for t in &kc {
                b.push_ptr(ptr(t));
            }
            for t in &vc {
                b.push_ptr(ptr(t));
            }
            b.push_i32(rows as i32);
            b.push_i32(first as i32);
            b.push_i32(pos0 as i32);
            b.push_i32(ring as i32);
            b.push_i32(row_bytes as i32);
            b.pad_to(16);
            let bytes = (rows - first) * 8 * row_bytes;
            gpu.launch_kernel_blob(
                "ink_pf_kv_commit_packed",
                [bytes.div_ceil(256) as u32, 1, 1],
                [256, 1, 1],
                0,
                b.as_mut_slice(),
            )
            .expect("packed commit launch");
            for h in 0..8 {
                let mut want_k = init.clone();
                let mut want_v = init.clone();
                for r in first..rows {
                    let slot = (pos0 + r) % ring;
                    want_k[slot * row_bytes..(slot + 1) * row_bytes].copy_from_slice(
                        &ks_h[(h * rows + r) * row_bytes..(h * rows + r + 1) * row_bytes],
                    );
                    want_v[slot * row_bytes..(slot + 1) * row_bytes].copy_from_slice(
                        &vs_h[(h * rows + r) * row_bytes..(h * rows + r + 1) * row_bytes],
                    );
                }
                assert_eq!(
                    gpu.download_raw_bytes(&kc[h]).expect("dl kc"),
                    want_k,
                    "commit K plane {h} rows={rows} first={first} pos0={pos0} ring={ring}"
                );
                assert_eq!(
                    gpu.download_raw_bytes(&vc[h]).expect("dl vc"),
                    want_v,
                    "commit V plane {h} rows={rows} first={first} pos0={pos0} ring={ring}"
                );
            }
            for t in kc.into_iter().chain(vc).chain([ks, vs]) {
                gpu.free_tensor(t).expect("free");
            }
        }
    }
}
