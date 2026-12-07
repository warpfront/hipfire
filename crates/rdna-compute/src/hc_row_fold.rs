// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! MoE row fold (`HIPFIRE_QWEN4_HC_ROW_FOLD`): the ten-row combine, the
//! shared-down fold, the HC write and the next HC read's norm + gate
//! projection in one launch per token (`kernels/src/hc_row_fold.hip`).
//!
//! idea from Gufo upstream (gufo-org/gufo @1071b361, MIT): row-level ownership
//! of the MoE/shared fold, the HC update and the next normalization.
//!
//! Bytewise the unfused chain `moe_down_combine_grouped_top10_bf16in_zinit` ->
//! `gemm_wmma_lds_128_256_32_64_k64_hcsd` -> `hyper_norm_gate_outputs`; the
//! shared-down GEMM becomes a plain BF16-bits store
//! ([`Gpu::gemm_bf16_xf32_f16_wmma_qwen4_bf16st`]).

use std::ffi::c_void;

use crate::dispatch::{DType, Gpu, GpuTensor};
use crate::kernels;
use hip_bridge::{HipError, HipResult, KernargBlob};

pub(crate) const SRC: &str = include_str!("../../../kernels/src/hc_row_fold.hip");
/// [`SRC`] built for the Qwen4-35B-A3B mixer tail (hidden 2048, 256 threads per row): only the
/// `hc_row_write_norm_gate_gfx1201` entry, renamed `hc_row_write_norm_gate_h2048_gfx1201` (the MoE
/// fold is top-10 / E512 only).
pub(crate) const SRC_H2048: &str = concat!(
    "#define HCF_H_DEF 2048\n",
    "#define HCF_MIXER_ONLY 1\n",
    "#define HCF_NAME_MIXER hc_row_write_norm_gate_h2048_gfx1201\n",
    include_str!("../../../kernels/src/hc_row_fold.hip")
);
/// [`SRC`] built for the Qwen4-35B-A3B MoE tail (hidden 2048, top-8 over E256, 256 threads per
/// row): only the `hc_row_fold_moe_k8_gfx1201` entry. Its combine is the A3B-recipe
/// `moe_down_combine_grouped_bf16in_v2_pm` (inverse permutation, F32 fma accumulation), not the
/// Flash-Next top-10 BF16-boundary combine.
pub(crate) const SRC_H2048_K8: &str = concat!(
    "#define HCF_H_DEF 2048\n",
    "#define HCF_MIXER_ONLY 1\n",
    "#define HCF_K8_ONLY 1\n",
    include_str!("../../../kernels/src/hc_row_fold.hip")
);
const ENTRY: &str = "hc_row_fold_norm_gate";

/// Operands of [`Gpu::hc_row_fold_norm_gate`].
pub struct HcRowFold<'a> {
    /// Grouped expert-down rows, BF16 bits `[grouped_rows, hidden]`.
    pub grouped_down: &'a GpuTensor,
    /// `moe_combine_order_top10` output, `rows * 10` `(row, weight)` pairs.
    pub order: &'a GpuTensor,
    /// Shared-down output, BF16 bits `[rows, hidden]`.
    pub shared_bf16: &'a GpuTensor,
    /// Per-token shared selector `[rows]` (F32).
    pub selector: &'a GpuTensor,
    /// HC streams, BF16 bits `[rows, 4 * hidden]`, rewritten in place.
    pub streams: &'a GpuTensor,
    /// This block's HC write gate logits `[rows, 4]` (F32), from its paired read.
    pub gates: &'a GpuTensor,
    /// The next HC read's norm weight (BF16 `[4 * hidden]`).
    pub norm_weight: &'a GpuTensor,
    /// The next HC read's paired write's gate weight (BF16 `[4, 4 * hidden]`).
    pub gate_weight: &'a GpuTensor,
    /// Receives that next write's gate logits `[rows, 4]` (F32).
    pub next_gates: &'a GpuTensor,
    /// Receives the next read's F16 normalized row `[rows, 4 * hidden]`.
    pub normalized_f16: &'a GpuTensor,
    pub rows: usize,
    pub hidden: usize,
}

/// The EP partial tile mask's owner table, for the owner-masked rank order
/// ([`Gpu::moe_combine_order_top10_owned`]): an i32 owner rank per expert and
/// this rank. A rank whose expert another rank owns gets grouped row `-1`.
#[derive(Clone, Copy)]
pub struct CombineOwners<'a> {
    pub table: &'a GpuTensor,
    pub rank: usize,
}

impl Gpu {
    /// `moe_combine_order_top10` alone: the per-token rank order (`order`, at
    /// least `tokens * 10 * 8` bytes) the BF16-row combine and the HC row fold
    /// both consume.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_combine_order_top10(
        &mut self,
        inverse_perm: &GpuTensor,
        topk_indices: &GpuTensor,
        topk_weights: &GpuTensor,
        order: &GpuTensor,
        grouped_rows: usize,
        tokens: usize,
        n_experts: usize,
    ) -> HipResult<()> {
        self.moe_combine_order_top10_owned(
            inverse_perm,
            topk_indices,
            topk_weights,
            order,
            grouped_rows,
            tokens,
            n_experts,
            None,
        )
    }

    /// [`Gpu::moe_combine_order_top10`], with `owners` (the EP partial tile mask,
    /// `HIPFIRE_QWEN4_EP_PMASK_IMPLICIT_ZERO`) the owner-masked symbol
    /// `moe_combine_order_top10_owned`: every rank whose expert another rank owns
    /// keeps its place and BF16 weight with grouped row `-1`, which every consumer
    /// reads as a +0 BF16 row. Bytewise the unmasked order over a grouped buffer
    /// whose foreign rows are +0, without reading those rows.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_combine_order_top10_owned(
        &mut self,
        inverse_perm: &GpuTensor,
        topk_indices: &GpuTensor,
        topk_weights: &GpuTensor,
        order: &GpuTensor,
        grouped_rows: usize,
        tokens: usize,
        n_experts: usize,
        owners: Option<CombineOwners<'_>>,
    ) -> HipResult<()> {
        self.bind_thread()?;
        if order.buf.size() < tokens * 10 * 8 {
            return Err(HipError::new(
                0,
                "moe_combine_order_top10: order scratch too small",
            ));
        }
        let ip = inverse_perm.buf.as_ptr();
        let tp = topk_indices.buf.as_ptr();
        let wp = topk_weights.buf.as_ptr();
        let op = order.buf.as_ptr();
        let gr = grouped_rows as i32;
        let tv = tokens as i32;
        let nx = n_experts as i32;
        let grid = [(tokens as u32).div_ceil(64), 1, 1];
        let Some(owners) = owners else {
            self.ensure_kernel(
                "moe_down_combine_grouped_top10",
                kernels::MOE_DOWN_COMBINE_GROUPED_TOP10_SRC,
                "moe_combine_order_top10",
            )?;
            let mut params = [
                &ip as *const _ as *mut c_void,
                &tp as *const _ as *mut c_void,
                &wp as *const _ as *mut c_void,
                &op as *const _ as *mut c_void,
                &gr as *const _ as *mut c_void,
                &tv as *const _ as *mut c_void,
                &nx as *const _ as *mut c_void,
            ];
            return self.launch_maybe_blob(
                "moe_combine_order_top10",
                grid,
                [64, 1, 1],
                0,
                &mut params,
                || {
                    let mut b = KernargBlob::new();
                    b.push_ptr(ip);
                    b.push_ptr(tp);
                    b.push_ptr(wp);
                    b.push_ptr(op);
                    b.push_i32(gr);
                    b.push_i32(tv);
                    b.push_i32(nx);
                    b
                },
            );
        };
        if owners.table.buf.size() < n_experts * 4 || owners.rank > i32::MAX as usize {
            return Err(HipError::new(
                0,
                "moe_combine_order_top10_owned: owner table holds fewer than n_experts i32 or rank exceeds i32",
            ));
        }
        self.ensure_kernel(
            "moe_combine_order_owned",
            kernels::MOE_COMBINE_ORDER_OWNED_SRC,
            "moe_combine_order_top10_owned",
        )?;
        let owner = owners.table.buf.as_ptr();
        let rank = owners.rank as i32;
        let mut params = [
            &ip as *const _ as *mut c_void,
            &tp as *const _ as *mut c_void,
            &wp as *const _ as *mut c_void,
            &op as *const _ as *mut c_void,
            &gr as *const _ as *mut c_void,
            &tv as *const _ as *mut c_void,
            &nx as *const _ as *mut c_void,
            &owner as *const _ as *mut c_void,
            &rank as *const _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            "moe_combine_order_top10_owned",
            grid,
            [64, 1, 1],
            0,
            &mut params,
            || {
                let mut b = KernargBlob::new();
                b.push_ptr(ip);
                b.push_ptr(tp);
                b.push_ptr(wp);
                b.push_ptr(op);
                b.push_i32(gr);
                b.push_i32(tv);
                b.push_i32(nx);
                b.push_ptr(owner);
                b.push_i32(rank);
                b
            },
        )
    }

    /// `moe_combine_order_k8` alone: the per-token rank order (`order`, at
    /// least `tokens * 8 * 8` bytes) the A3B live-k BF16-row combine consumes.
    /// The eight-slot twin of [`Gpu::moe_combine_order_top10`] at identical
    /// arithmetic; the ten-slot symbols are untouched.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_combine_order_k8(
        &mut self,
        inverse_perm: &GpuTensor,
        topk_indices: &GpuTensor,
        topk_weights: &GpuTensor,
        order: &GpuTensor,
        grouped_rows: usize,
        tokens: usize,
        n_experts: usize,
    ) -> HipResult<()> {
        self.moe_combine_order_k8_owned(
            inverse_perm,
            topk_indices,
            topk_weights,
            order,
            grouped_rows,
            tokens,
            n_experts,
            None,
        )
    }

    /// [`Gpu::moe_combine_order_k8`], with `owners` (the EP partial tile mask):
    /// the eight-slot twin of [`Gpu::moe_combine_order_top10_owned`].
    #[allow(clippy::too_many_arguments)]
    pub fn moe_combine_order_k8_owned(
        &mut self,
        inverse_perm: &GpuTensor,
        topk_indices: &GpuTensor,
        topk_weights: &GpuTensor,
        order: &GpuTensor,
        grouped_rows: usize,
        tokens: usize,
        n_experts: usize,
        owners: Option<CombineOwners<'_>>,
    ) -> HipResult<()> {
        self.bind_thread()?;
        if order.buf.size() < tokens * 8 * 8 {
            return Err(HipError::new(
                0,
                "moe_combine_order_k8: order scratch too small",
            ));
        }
        let ip = inverse_perm.buf.as_ptr();
        let tp = topk_indices.buf.as_ptr();
        let wp = topk_weights.buf.as_ptr();
        let op = order.buf.as_ptr();
        let gr = grouped_rows as i32;
        let tv = tokens as i32;
        let nx = n_experts as i32;
        let grid = [(tokens as u32).div_ceil(64), 1, 1];
        let Some(owners) = owners else {
            self.ensure_kernel(
                "moe_down_combine_grouped_k8_bf16in",
                kernels::MOE_DOWN_COMBINE_GROUPED_K8_BF16IN_SRC,
                "moe_combine_order_k8",
            )?;
            let mut params = [
                &ip as *const _ as *mut c_void,
                &tp as *const _ as *mut c_void,
                &wp as *const _ as *mut c_void,
                &op as *const _ as *mut c_void,
                &gr as *const _ as *mut c_void,
                &tv as *const _ as *mut c_void,
                &nx as *const _ as *mut c_void,
            ];
            return self.launch_maybe_blob(
                "moe_combine_order_k8",
                grid,
                [64, 1, 1],
                0,
                &mut params,
                || {
                    let mut b = KernargBlob::new();
                    b.push_ptr(ip);
                    b.push_ptr(tp);
                    b.push_ptr(wp);
                    b.push_ptr(op);
                    b.push_i32(gr);
                    b.push_i32(tv);
                    b.push_i32(nx);
                    b
                },
            );
        };
        if owners.table.buf.size() < n_experts * 4 || owners.rank > i32::MAX as usize {
            return Err(HipError::new(
                0,
                "moe_combine_order_k8_owned: owner table holds fewer than n_experts i32 or rank exceeds i32",
            ));
        }
        self.ensure_kernel(
            "moe_down_combine_grouped_k8_bf16in",
            kernels::MOE_DOWN_COMBINE_GROUPED_K8_BF16IN_SRC,
            "moe_combine_order_k8_owned",
        )?;
        let owner = owners.table.buf.as_ptr();
        let rank = owners.rank as i32;
        let mut params = [
            &ip as *const _ as *mut c_void,
            &tp as *const _ as *mut c_void,
            &wp as *const _ as *mut c_void,
            &op as *const _ as *mut c_void,
            &gr as *const _ as *mut c_void,
            &tv as *const _ as *mut c_void,
            &nx as *const _ as *mut c_void,
            &owner as *const _ as *mut c_void,
            &rank as *const _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            "moe_combine_order_k8_owned",
            grid,
            [64, 1, 1],
            0,
            &mut params,
            || {
                let mut b = KernargBlob::new();
                b.push_ptr(ip);
                b.push_ptr(tp);
                b.push_ptr(wp);
                b.push_ptr(op);
                b.push_i32(gr);
                b.push_i32(tv);
                b.push_i32(nx);
                b.push_ptr(owner);
                b.push_i32(rank);
                b
            },
        )
    }

    /// Whether [`Gpu::hc_row_fold_norm_gate`] takes `hidden` columns: exact
    /// gfx1151, four branches of `hidden == 2560` (the width the byte-identity
    /// harness covers; the LDS partition is sized for it).
    pub fn hc_row_fold_applies(&self, hidden: usize) -> bool {
        self.arch_caps.is_gfx1151()
            && hidden == 2560
            && !self.replay.is_recording()
            && !self.graphs.capture_mode
    }

    /// The combine + fold + HC write + next norm/gate row kernel.
    pub fn hc_row_fold_norm_gate(&mut self, p: &HcRowFold<'_>) -> HipResult<()> {
        let wide = 4 * p.hidden;
        if !self.hc_row_fold_applies(p.hidden)
            || p.rows == 0
            || p.norm_weight.dtype != DType::BF16
            || p.gate_weight.dtype != DType::BF16
            || p.norm_weight.numel() != wide
            || p.gate_weight.numel() < 4 * wide
            || p.order.buf.size() < p.rows * 10 * 8
            || p.shared_bf16.buf.size() < p.rows * p.hidden * 2
            || p.selector.numel() < p.rows
            || p.streams.buf.size() < p.rows * wide * 2
            || p.gates.numel() < p.rows * 4
            || p.next_gates.numel() < p.rows * 4
            || p.normalized_f16.buf.size() < p.rows * wide * 2
        {
            return Err(HipError::new(
                0,
                "hc_row_fold_norm_gate: route does not apply",
            ));
        }
        self.bind_thread()?;
        self.ensure_kernel("hc_row_fold", SRC, ENTRY)?;
        let gp = p.grouped_down.buf.as_ptr();
        let op = p.order.buf.as_ptr();
        let sp = p.shared_bf16.buf.as_ptr();
        let selp = p.selector.buf.as_ptr();
        let stp = p.streams.buf.as_ptr();
        let gtp = p.gates.buf.as_ptr();
        let nwp = p.norm_weight.buf.as_ptr();
        let gwp = p.gate_weight.buf.as_ptr();
        let ngp = p.next_gates.buf.as_ptr();
        let nop = p.normalized_f16.buf.as_ptr();
        let hv = p.hidden as i32;
        let lds = (p.hidden * 8 + 4 * 256 * 4 + p.hidden * 2 + 16) as u32;
        let mut params = [
            &gp as *const _ as *mut c_void,
            &op as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &selp as *const _ as *mut c_void,
            &stp as *const _ as *mut c_void,
            &gtp as *const _ as *mut c_void,
            &nwp as *const _ as *mut c_void,
            &gwp as *const _ as *mut c_void,
            &ngp as *const _ as *mut c_void,
            &nop as *const _ as *mut c_void,
            &hv as *const _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            ENTRY,
            [p.rows as u32, 1, 1],
            [256, 1, 1],
            lds,
            &mut params,
            || {
                let mut b = KernargBlob::new();
                b.push_ptr(gp);
                b.push_ptr(op);
                b.push_ptr(sp);
                b.push_ptr(selp);
                b.push_ptr(stp);
                b.push_ptr(gtp);
                b.push_ptr(nwp);
                b.push_ptr(gwp);
                b.push_ptr(ngp);
                b.push_ptr(nop);
                b.push_i32(hv);
                b
            },
        )
    }
}

const ENTRY_MOE_GFX1201: &str = "hc_row_fold_moe_gfx1201";
const ENTRY_MIXER_GFX1201: &str = "hc_row_write_norm_gate_gfx1201";
const ENTRY_MIXER_H2048_GFX1201: &str = "hc_row_write_norm_gate_h2048_gfx1201";
const ENTRY_MOE_K8_GFX1201: &str = "hc_row_fold_moe_k8_gfx1201";
/// Top-k of [`Gpu::hc_row_fold_moe_k8_gfx1201`].
pub const HC_ROW_FOLD_K8_TOP_K: usize = 8;

/// Operands of [`Gpu::hc_row_fold_moe_gfx1201`]: the MoE sublayer tail of the
/// gfx1201 prefill chain as one row kernel.  Bytewise `moe_down_combine_grouped_top10_bf16in_zinit`
/// -> `bf16_scaled_add_batched_f32` (the shared down's F32 rows) ->
/// `hyper_write_bf16x8_gfx1201` -> `hyper_norm_gate_outputs`.
pub struct HcRowFoldMoeGfx1201<'a> {
    /// Grouped expert-down rows, BF16 bits `[grouped_rows, hidden]`.
    pub grouped_down: &'a GpuTensor,
    /// `moe_combine_order_top10` output, `rows * 10` `(row, weight)` pairs.
    pub order: &'a GpuTensor,
    /// The shared-down GEMM's F32 output `[rows, hidden]`.
    pub shared_f32: &'a GpuTensor,
    /// Per-token shared selector `[rows]` (F32).
    pub selector: &'a GpuTensor,
    /// HC streams, BF16 bits `[rows, 4 * hidden]`, rewritten in place.
    pub streams: &'a GpuTensor,
    /// This block's HC write gate logits `[rows, 4]` (F32), from its paired read.
    pub gates: &'a GpuTensor,
    /// The next HC read's norm weight (BF16 `[4 * hidden]`).
    pub norm_weight: &'a GpuTensor,
    /// The next HC read's paired write's gate weight (BF16 `[4, 4 * hidden]`).
    pub gate_weight: &'a GpuTensor,
    /// Receives that next write's gate logits `[rows, 4]` (F32).
    pub next_gates: &'a GpuTensor,
    /// Receives the next read's F16 normalized row `[rows, 4 * hidden]`.
    pub normalized_f16: &'a GpuTensor,
    pub rows: usize,
    pub hidden: usize,
}

/// Operands of [`Gpu::hc_row_fold_moe_k8_gfx1201`]: the Qwen4-35B-A3B MoE sublayer tail as one row
/// kernel. Bytewise `moe_down_combine_grouped_bf16in_v2_pm` into a zeroed target ->
/// `bf16_scaled_add_batched_f32` (the shared down's F32 rows) -> the mixer tail
/// ([`HcRowWriteNormGateGfx1201`]) of the sum.
pub struct HcRowFoldMoeK8Gfx1201<'a> {
    /// Grouped expert-down rows, BF16 bits `[grouped_rows, hidden]`.
    pub grouped_down: &'a GpuTensor,
    /// The scatter's inverse permutation: flat slot `token * 8 + k` -> grouped row (I32, negative
    /// or `>= grouped_rows` = unrouted).
    pub inverse_perm: &'a GpuTensor,
    /// The routed weights `[rows * 8]` (F32), the combine's `topk_weights`.
    pub topk_weights: &'a GpuTensor,
    /// The shared-down GEMM's F32 output `[rows, hidden]`.
    pub shared_f32: &'a GpuTensor,
    /// Per-token shared selector `[rows]` (F32).
    pub selector: &'a GpuTensor,
    /// HC streams, BF16 bits `[rows, 4 * hidden]`, rewritten in place.
    pub streams: &'a GpuTensor,
    /// This block's HC write gate logits `[rows, 4]` (F32), from its paired read.
    pub gates: &'a GpuTensor,
    /// The next HC read's norm weight (BF16 `[4 * hidden]`).
    pub norm_weight: &'a GpuTensor,
    /// The next HC read's paired write's gate weight (BF16 `[4, 4 * hidden]`).
    pub gate_weight: &'a GpuTensor,
    /// Receives that next write's gate logits `[rows, 4]` (F32).
    pub next_gates: &'a GpuTensor,
    /// Receives the next read's F16 normalized row `[rows, 4 * hidden]`.
    pub normalized_f16: &'a GpuTensor,
    pub rows: usize,
    pub hidden: usize,
    pub grouped_rows: usize,
}

/// Operands of [`Gpu::hc_row_write_norm_gate_gfx1201`]: a mixer's HC write and
/// the next read's norm / gates.  Bytewise `hyper_write_bf16x8_gfx1201` of
/// `mixed` followed by `hyper_norm_gate_outputs`.
pub struct HcRowWriteNormGateGfx1201<'a> {
    /// The mixer output projection's F32 output `[rows, hidden]`.
    pub mixed: &'a GpuTensor,
    /// HC streams, BF16 bits `[rows, 4 * hidden]`, rewritten in place.
    pub streams: &'a GpuTensor,
    /// This write's gate logits `[rows, 4]` (F32), from its paired read.
    pub gates: &'a GpuTensor,
    /// The next HC read's norm weight (BF16 `[4 * hidden]`).
    pub norm_weight: &'a GpuTensor,
    /// The next HC read's paired write's gate weight (BF16 `[4, 4 * hidden]`).
    pub gate_weight: &'a GpuTensor,
    /// Receives that next write's gate logits `[rows, 4]` (F32).
    pub next_gates: &'a GpuTensor,
    /// Receives the next read's F16 normalized row `[rows, 4 * hidden]`.
    pub normalized_f16: &'a GpuTensor,
    pub rows: usize,
    pub hidden: usize,
}

impl Gpu {
    /// Whether the gfx1201 row folds ([`Gpu::hc_row_write_norm_gate_gfx1201`] at hidden 2560 or
    /// 2048, [`Gpu::hc_row_fold_moe_gfx1201`] at 2560 only, see
    /// [`Gpu::hc_row_fold_moe_gfx1201_applies`]) take this launch: exact gfx1201,
    /// four branches of `hidden == 2560` (Flash-Next) or `hidden == 2048` (the 35B mixer tail),
    /// and exactly the launches
    /// `hyper_write` gives `hyper_write_bf16x8_gfx1201` (`rows >= 16`, 16-byte
    /// aligned streams and `mixed`), so the fold replaces the same kernel the
    /// default chain runs.  `mixed` is the HC write's `mixed` tensor (for the
    /// MoE fold, the tensor the shared-down rows land in).  Never inside a
    /// recording or graph capture.
    pub fn hc_row_fold_gfx1201_applies(
        &self,
        rows: usize,
        hidden: usize,
        streams: &GpuTensor,
        mixed: &GpuTensor,
    ) -> bool {
        self.arch_caps.is_gfx1201()
            && matches!(hidden, 2560 | 2048)
            && rows >= 16
            && (streams.buf.as_ptr() as usize) % 16 == 0
            && (mixed.buf.as_ptr() as usize) % 16 == 0
            && !self.replay.is_recording()
            && !self.graphs.capture_mode
    }

    /// [`Gpu::hc_row_fold_gfx1201_applies`] for the MoE tail fold: its combine is top-10 over
    /// E512 rows of hidden 2560 only (no 2048 entry exists), so any other hidden never applies.
    pub fn hc_row_fold_moe_gfx1201_applies(
        &self,
        rows: usize,
        hidden: usize,
        streams: &GpuTensor,
        mixed: &GpuTensor,
    ) -> bool {
        hidden == 2560 && self.hc_row_fold_gfx1201_applies(rows, hidden, streams, mixed)
    }

    /// [`Gpu::hc_row_fold_gfx1201_applies`] for the 35B MoE tail fold
    /// ([`Gpu::hc_row_fold_moe_k8_gfx1201`]): hidden 2048 only (its combine is top-8 over E256 rows
    /// of the Qwen4-35B-A3B width).
    pub fn hc_row_fold_moe_k8_gfx1201_applies(
        &self,
        rows: usize,
        hidden: usize,
        streams: &GpuTensor,
        mixed: &GpuTensor,
    ) -> bool {
        hidden == 2048 && self.hc_row_fold_gfx1201_applies(rows, hidden, streams, mixed)
    }

    /// The shared tail of both gfx1201 launches' operand checks.
    #[allow(clippy::too_many_arguments)]
    fn hc_row_fold_gfx1201_tail_ok(
        &self,
        rows: usize,
        hidden: usize,
        streams: &GpuTensor,
        gates: &GpuTensor,
        norm_weight: &GpuTensor,
        gate_weight: &GpuTensor,
        next_gates: &GpuTensor,
        normalized_f16: &GpuTensor,
    ) -> bool {
        let wide = 4 * hidden;
        norm_weight.dtype == DType::BF16
            && gate_weight.dtype == DType::BF16
            && norm_weight.numel() == wide
            && gate_weight.numel() >= 4 * wide
            && streams.buf.size() >= rows * wide * 2
            && gates.numel() >= rows * 4
            && next_gates.numel() >= rows * 4
            && normalized_f16.buf.size() >= rows * wide * 2
    }

    /// The gfx1201 MoE tail row kernel (see [`HcRowFoldMoeGfx1201`]).
    pub fn hc_row_fold_moe_gfx1201(&mut self, p: &HcRowFoldMoeGfx1201<'_>) -> HipResult<()> {
        if !self.hc_row_fold_moe_gfx1201_applies(p.rows, p.hidden, p.streams, p.shared_f32)
            || p.shared_f32.dtype != DType::F32
            || p.shared_f32.numel() < p.rows * p.hidden
            || (p.grouped_down.buf.as_ptr() as usize) % 16 != 0
            || p.order.buf.size() < p.rows * 10 * 8
            || p.selector.numel() < p.rows
            || !self.hc_row_fold_gfx1201_tail_ok(
                p.rows,
                p.hidden,
                p.streams,
                p.gates,
                p.norm_weight,
                p.gate_weight,
                p.next_gates,
                p.normalized_f16,
            )
        {
            return Err(HipError::new(
                0,
                "hc_row_fold_moe_gfx1201: route does not apply",
            ));
        }
        self.bind_thread()?;
        self.ensure_kernel("hc_row_fold", SRC, ENTRY_MOE_GFX1201)?;
        let gp = p.grouped_down.buf.as_ptr();
        let op = p.order.buf.as_ptr();
        let sp = p.shared_f32.buf.as_ptr();
        let selp = p.selector.buf.as_ptr();
        let stp = p.streams.buf.as_ptr();
        let gtp = p.gates.buf.as_ptr();
        let nwp = p.norm_weight.buf.as_ptr();
        let gwp = p.gate_weight.buf.as_ptr();
        let ngp = p.next_gates.buf.as_ptr();
        let nop = p.normalized_f16.buf.as_ptr();
        let hv = p.hidden as i32;
        let lds = (p.hidden * 8 + 4 * 256 * 4 + 16) as u32;
        let mut params = [
            &gp as *const _ as *mut c_void,
            &op as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &selp as *const _ as *mut c_void,
            &stp as *const _ as *mut c_void,
            &gtp as *const _ as *mut c_void,
            &nwp as *const _ as *mut c_void,
            &gwp as *const _ as *mut c_void,
            &ngp as *const _ as *mut c_void,
            &nop as *const _ as *mut c_void,
            &hv as *const _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            ENTRY_MOE_GFX1201,
            [p.rows as u32, 1, 1],
            [320, 1, 1],
            lds,
            &mut params,
            || {
                let mut b = KernargBlob::new();
                b.push_ptr(gp);
                b.push_ptr(op);
                b.push_ptr(sp);
                b.push_ptr(selp);
                b.push_ptr(stp);
                b.push_ptr(gtp);
                b.push_ptr(nwp);
                b.push_ptr(gwp);
                b.push_ptr(ngp);
                b.push_ptr(nop);
                b.push_i32(hv);
                b
            },
        )
    }

    /// The gfx1201 mixer tail row kernel (see [`HcRowWriteNormGateGfx1201`]).
    pub fn hc_row_write_norm_gate_gfx1201(
        &mut self,
        p: &HcRowWriteNormGateGfx1201<'_>,
    ) -> HipResult<()> {
        if !self.hc_row_fold_gfx1201_applies(p.rows, p.hidden, p.streams, p.mixed)
            || p.mixed.dtype != DType::F32
            || p.mixed.numel() < p.rows * p.hidden
            || !self.hc_row_fold_gfx1201_tail_ok(
                p.rows,
                p.hidden,
                p.streams,
                p.gates,
                p.norm_weight,
                p.gate_weight,
                p.next_gates,
                p.normalized_f16,
            )
        {
            return Err(HipError::new(
                0,
                "hc_row_write_norm_gate_gfx1201: route does not apply",
            ));
        }
        self.bind_thread()?;
        // (module, source, entry, threads per row): one thread per eight columns.
        let (module, source, entry, threads) = if p.hidden == 2048 {
            (
                "hc_row_fold_h2048",
                SRC_H2048,
                ENTRY_MIXER_H2048_GFX1201,
                256u32,
            )
        } else {
            ("hc_row_fold", SRC, ENTRY_MIXER_GFX1201, 320u32)
        };
        self.ensure_kernel(module, source, entry)?;
        let mp = p.mixed.buf.as_ptr();
        let stp = p.streams.buf.as_ptr();
        let gtp = p.gates.buf.as_ptr();
        let nwp = p.norm_weight.buf.as_ptr();
        let gwp = p.gate_weight.buf.as_ptr();
        let ngp = p.next_gates.buf.as_ptr();
        let nop = p.normalized_f16.buf.as_ptr();
        let hv = p.hidden as i32;
        let lds = (p.hidden * 8 + 4 * 256 * 4 + 16) as u32;
        let mut params = [
            &mp as *const _ as *mut c_void,
            &stp as *const _ as *mut c_void,
            &gtp as *const _ as *mut c_void,
            &nwp as *const _ as *mut c_void,
            &gwp as *const _ as *mut c_void,
            &ngp as *const _ as *mut c_void,
            &nop as *const _ as *mut c_void,
            &hv as *const _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            entry,
            [p.rows as u32, 1, 1],
            [threads, 1, 1],
            lds,
            &mut params,
            || {
                let mut b = KernargBlob::new();
                b.push_ptr(mp);
                b.push_ptr(stp);
                b.push_ptr(gtp);
                b.push_ptr(nwp);
                b.push_ptr(gwp);
                b.push_ptr(ngp);
                b.push_ptr(nop);
                b.push_i32(hv);
                b
            },
        )
    }

    /// The gfx1201 35B MoE tail row kernel (see [`HcRowFoldMoeK8Gfx1201`]).
    pub fn hc_row_fold_moe_k8_gfx1201(&mut self, p: &HcRowFoldMoeK8Gfx1201<'_>) -> HipResult<()> {
        let routed_bytes = p.rows * HC_ROW_FOLD_K8_TOP_K * 4;
        if !self.hc_row_fold_moe_k8_gfx1201_applies(p.rows, p.hidden, p.streams, p.shared_f32)
            || p.shared_f32.dtype != DType::F32
            || p.shared_f32.numel() < p.rows * p.hidden
            || p.grouped_down.dtype != DType::BF16
            || p.grouped_down.buf.size() < p.grouped_rows * p.hidden * 2
            || (p.grouped_down.buf.as_ptr() as usize) % 16 != 0
            || p.inverse_perm.buf.size() < routed_bytes
            || p.topk_weights.dtype != DType::F32
            || p.topk_weights.buf.size() < routed_bytes
            || p.selector.dtype != DType::F32
            || p.selector.numel() < p.rows
            || !self.hc_row_fold_gfx1201_tail_ok(
                p.rows,
                p.hidden,
                p.streams,
                p.gates,
                p.norm_weight,
                p.gate_weight,
                p.next_gates,
                p.normalized_f16,
            )
        {
            return Err(HipError::new(
                0,
                "hc_row_fold_moe_k8_gfx1201: route does not apply",
            ));
        }
        self.bind_thread()?;
        self.ensure_kernel("hc_row_fold_h2048_k8", SRC_H2048_K8, ENTRY_MOE_K8_GFX1201)?;
        let gp = p.grouped_down.buf.as_ptr();
        let ip = p.inverse_perm.buf.as_ptr();
        let wp = p.topk_weights.buf.as_ptr();
        let sp = p.shared_f32.buf.as_ptr();
        let selp = p.selector.buf.as_ptr();
        let stp = p.streams.buf.as_ptr();
        let gtp = p.gates.buf.as_ptr();
        let nwp = p.norm_weight.buf.as_ptr();
        let gwp = p.gate_weight.buf.as_ptr();
        let ngp = p.next_gates.buf.as_ptr();
        let nop = p.normalized_f16.buf.as_ptr();
        let hv = p.hidden as i32;
        let grv = p.grouped_rows as i32;
        let lds = (p.hidden * 8 + 4 * 256 * 4 + 16) as u32;
        let mut params = [
            &gp as *const _ as *mut c_void,
            &ip as *const _ as *mut c_void,
            &wp as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &selp as *const _ as *mut c_void,
            &stp as *const _ as *mut c_void,
            &gtp as *const _ as *mut c_void,
            &nwp as *const _ as *mut c_void,
            &gwp as *const _ as *mut c_void,
            &ngp as *const _ as *mut c_void,
            &nop as *const _ as *mut c_void,
            &hv as *const _ as *mut c_void,
            &grv as *const _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            ENTRY_MOE_K8_GFX1201,
            [p.rows as u32, 1, 1],
            [256, 1, 1],
            lds,
            &mut params,
            || {
                let mut b = KernargBlob::new();
                b.push_ptr(gp);
                b.push_ptr(ip);
                b.push_ptr(wp);
                b.push_ptr(sp);
                b.push_ptr(selp);
                b.push_ptr(stp);
                b.push_ptr(gtp);
                b.push_ptr(nwp);
                b.push_ptr(gwp);
                b.push_ptr(ngp);
                b.push_ptr(nop);
                b.push_i32(hv);
                b.push_i32(grv);
                b
            },
        )
    }
}
