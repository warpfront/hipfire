// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! MoE scatter, permute, combine, and unscatter dispatch methods.

use std::ffi::c_void;

use crate::dispatch::{DType, Gpu, GpuTensor};
use crate::kernels;
use crate::norm::{nemo_expect_f32, nemo_f32_bytes, nemo_overlaps, nemo_tensor_len};
use hip_bridge::HipResult;

/// Rows the wide router + scatter fold ([`Gpu::moe_route_scatter_top10_wide_f32`]) serves: the g32
/// verify window's top.
pub const MOE_GLUE_FOLD_MAX_ROWS: usize = crate::prefill_invariant::WIDE_VERIFY_MAX_ROWS;

/// Router tokens per workgroup of the wide router + scatter launch: one wave32 per token, eight
/// waves (256 threads), the launch shape of `moe_router_softmax_top10_f32_fast`.
pub const MOE_GLUE_FOLD_ROUTER_TOKENS_PER_GROUP: usize = 8;

/// Words of the persistent arrival-counter buffer of the wide router + scatter launch (one counter
/// used; the allocation is padded).
pub const MOE_ROUTE_SYNC_WORDS: usize = 16;

/// The owner tile mask carried by the wave-3 glue-fold scatter launches
/// ([`Gpu::moe_scatter_fused_top10_pmask`], [`Gpu::moe_route_scatter_top10_wide_f32`]): the operands
/// of [`Gpu::ep_tile_mask`] (`tiles` tile ids copied to `tile_ids_owned`, `-1` where
/// `owner_table[id] != rank`).
#[derive(Clone, Copy)]
pub struct TileMaskFold<'a> {
    pub tile_ids_owned: &'a GpuTensor,
    pub owner_table: &'a GpuTensor,
    pub tiles: usize,
    pub rank: usize,
}

/// The shared expert's BF16 activation carried by a fused MoE launch: the
/// operands of [`Gpu::shared_expert_activation_bf16_f32`].
pub struct SharedExpertActivation<'a> {
    pub gate: &'a GpuTensor,
    pub up: &'a GpuTensor,
    pub out: &'a GpuTensor,
    pub selector: &'a GpuTensor,
    pub selectors: usize,
}

/// Physical-span guard shared by the launchers below and the IU4 launchers in
/// `gemm.rs`: `Err` unless `tensor`'s device buffer holds at least the product
/// of `dims` bytes (callers pass `[rows, width, ..., element_bytes]`).  It
/// reads the allocation, not the tensor's logical shape, so a short buffer is
/// refused before the launch rather than overrun by it.
pub(crate) fn require_span(tensor: &GpuTensor, dims: &[usize], what: &str) -> HipResult<()> {
    let need = dims
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
        .ok_or_else(|| hip_bridge::HipError::new(0, &format!("{what}: byte span overflows")))?;
    let have = tensor.buf.size();
    if have < need {
        return Err(hip_bridge::HipError::new(
            0,
            &format!("{what}: buffer holds {have} bytes, the launch needs {need}"),
        ));
    }
    Ok(())
}

fn nemo_expect_u32(t: &GpuTensor, expected: usize, what: &str) -> Result<(), String> {
    let actual = nemo_tensor_len(t).map_err(|error| format!("{what}: {error}"))?;
    if t.dtype != DType::Raw && t.dtype != DType::F32 {
        return Err(format!("{what} must be a 32-bit raw or F32 storage tensor"));
    }
    let bytes = expected
        .checked_mul(4)
        .ok_or_else(|| format!("{what}: byte extent overflows"))?;
    let raw_byte_shape = t.dtype == DType::Raw && actual == bytes;
    if actual != expected && !raw_byte_shape {
        return Err(format!(
            "{what} holds {actual} elements, expected {expected} 32-bit words"
        ));
    }
    if t.buf.size() < bytes {
        return Err(format!(
            "{what} buffer holds {} bytes, needs {bytes}",
            t.buf.size()
        ));
    }
    Ok(())
}

fn nemo_disjoint_bytes(
    op: &str,
    a: &GpuTensor,
    a_bytes: usize,
    b: &GpuTensor,
    b_bytes: usize,
    what: &str,
) -> Result<(), String> {
    if nemo_overlaps(a.buf.as_ptr(), a_bytes, b.buf.as_ptr(), b_bytes) {
        return Err(format!("{op}: {what} overlaps"));
    }
    Ok(())
}

/// Pure host validation for [`Gpu::nemochonk_router_top10`].
pub fn nemochonk_router_top10_check(
    logits: &GpuTensor,
    bias: &GpuTensor,
    ids: &GpuTensor,
    wts: &GpuTensor,
    n_tokens: usize,
) -> Result<(), String> {
    let experts = nemo_tensor_len(bias).map_err(|error| format!("bias: {error}"))?;
    if !(10..=512).contains(&experts) {
        return Err("nemochonk_router_top10: expert count must be in 10..=512".to_string());
    }
    if n_tokens > i32::MAX as usize {
        return Err("nemochonk_router_top10: T exceeds i32".to_string());
    }
    let logits_len = n_tokens
        .checked_mul(experts)
        .ok_or_else(|| "nemochonk_router_top10: T*experts overflows".to_string())?;
    let routes = n_tokens
        .checked_mul(10)
        .ok_or_else(|| "nemochonk_router_top10: T*10 overflows".to_string())?;
    nemo_expect_f32(logits, logits_len, "logits")?;
    nemo_expect_f32(bias, experts, "bias")?;
    nemo_expect_u32(ids, routes, "ids")?;
    nemo_expect_f32(wts, routes, "wts")?;
    if n_tokens == 0 {
        return Ok(());
    }

    let logits_bytes = nemo_f32_bytes(logits_len)?;
    let bias_bytes = nemo_f32_bytes(experts)?;
    let routes_bytes = nemo_f32_bytes(routes)?;
    for (input, input_bytes) in [(logits, logits_bytes), (bias, bias_bytes)] {
        nemo_disjoint_bytes(
            "nemochonk_router_top10",
            ids,
            routes_bytes,
            input,
            input_bytes,
            "ids and input",
        )?;
        nemo_disjoint_bytes(
            "nemochonk_router_top10",
            wts,
            routes_bytes,
            input,
            input_bytes,
            "weights and input",
        )?;
    }
    nemo_disjoint_bytes(
        "nemochonk_router_top10",
        ids,
        routes_bytes,
        wts,
        routes_bytes,
        "ids and weights",
    )?;
    Ok(())
}

/// Pure host validation for [`Gpu::nemochonk_comb_norm`].
pub fn nemochonk_comb_norm_check(
    dn: &GpuTensor,
    wts: &GpuTensor,
    latent_norm: &GpuTensor,
    out: &GpuTensor,
    routed_scale: f32,
    eps: f32,
    n_tokens: usize,
) -> Result<(), String> {
    if n_tokens == 0 {
        return Err("nemochonk_comb_norm: T=0".to_string());
    }
    if !routed_scale.is_finite() {
        return Err("nemochonk_comb_norm: routed_scale must be finite".to_string());
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err("nemochonk_comb_norm: eps must be finite and > 0".to_string());
    }
    let dim = nemo_tensor_len(latent_norm).map_err(|error| format!("latent_norm: {error}"))?;
    if dim == 0 {
        return Err("nemochonk_comb_norm: dim=0".to_string());
    }
    if n_tokens > i32::MAX as usize || dim > i32::MAX as usize {
        return Err("nemochonk_comb_norm: T or dim exceeds i32".to_string());
    }
    let routes = n_tokens
        .checked_mul(10)
        .ok_or_else(|| "nemochonk_comb_norm: T*10 overflows".to_string())?;
    let dn_len = routes
        .checked_mul(dim)
        .ok_or_else(|| "nemochonk_comb_norm: T*10*dim overflows".to_string())?;
    let out_len = n_tokens
        .checked_mul(dim)
        .ok_or_else(|| "nemochonk_comb_norm: T*dim overflows".to_string())?;
    let shared_bytes = dim
        .checked_add(1)
        .and_then(|value| value.checked_mul(4))
        .ok_or_else(|| "nemochonk_comb_norm: shared extent overflows".to_string())?;
    if shared_bytes > u32::MAX as usize {
        return Err("nemochonk_comb_norm: shared extent exceeds u32".to_string());
    }
    nemo_expect_f32(dn, dn_len, "dn")?;
    nemo_expect_f32(wts, routes, "wts")?;
    nemo_expect_f32(latent_norm, dim, "latent_norm")?;
    nemo_expect_f32(out, out_len, "out")?;

    let dn_bytes = nemo_f32_bytes(dn_len)?;
    let routes_bytes = nemo_f32_bytes(routes)?;
    let norm_bytes = nemo_f32_bytes(dim)?;
    let out_bytes = nemo_f32_bytes(out_len)?;
    for (input, input_bytes, what) in [
        (dn, dn_bytes, "dn"),
        (wts, routes_bytes, "wts"),
        (latent_norm, norm_bytes, "latent_norm"),
    ] {
        nemo_disjoint_bytes(
            "nemochonk_comb_norm",
            out,
            out_bytes,
            input,
            input_bytes,
            what,
        )?;
    }
    Ok(())
}

/// Kernel behind the Qwen4 grouped QT53 down launcher
/// ([`Gpu::gemm_mq4g128v2_moe_grouped_top10`]); all three are bitwise equal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MoeDownKernel {
    /// Portable generic kernel, one output row per workgroup.
    Multirow,
    /// gfx11+ exact-shape O8×R16 (one wave owns a 16-slot tile).
    O8R16,
    /// gfx1151 X-in-LDS twin of [`Self::O8R16`] (four waves share each
    /// group's X).
    XsTwin,
    /// DESIGN F1 drop-zero planar (`MQ4G128V2P`) twin of [`Self::O8R16`].
    PlanarO8R16,
}

impl Gpu {
    /// NemoChonk score-biased top-10 router with normalized sigmoid weights.
    pub fn nemochonk_router_top10(
        &mut self,
        logits: &GpuTensor,
        bias: &GpuTensor,
        ids: &GpuTensor,
        wts: &GpuTensor,
        n_tokens: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        nemochonk_router_top10_check(logits, bias, ids, wts, n_tokens)
            .map_err(|error| hip_bridge::HipError::new(1, &error))?;
        if n_tokens == 0 {
            return Ok(());
        }
        self.ensure_kernel(
            "nemochonk_router_top10",
            kernels::NEMOCHONK_ROUTER_TOP10_SRC,
            "nemochonk_router_top10",
        )?;

        let experts = bias.numel();
        let mut logits_ptr = logits.buf.as_ptr();
        let mut bias_ptr = bias.buf.as_ptr();
        let mut ids_ptr = ids.buf.as_ptr();
        let mut wts_ptr = wts.buf.as_ptr();
        let mut n_tokens_val = n_tokens as i32;
        let mut experts_val = experts as i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut logits_ptr as *mut _ as *mut c_void,
            &mut bias_ptr as *mut _ as *mut c_void,
            &mut ids_ptr as *mut _ as *mut c_void,
            &mut wts_ptr as *mut _ as *mut c_void,
            &mut n_tokens_val as *mut _ as *mut c_void,
            &mut experts_val as *mut _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            "nemochonk_router_top10",
            [n_tokens as u32, 1, 1],
            [256, 1, 1],
            0,
            &mut params,
            || {
                let mut blob = hip_bridge::KernargBlob::new();
                blob.push_ptr(logits_ptr);
                blob.push_ptr(bias_ptr);
                blob.push_ptr(ids_ptr);
                blob.push_ptr(wts_ptr);
                blob.push_i32(n_tokens_val);
                blob.push_i32(experts_val);
                blob
            },
        )
    }

    /// Route-order F32 combine, routed scale, and latent RMSNorm.
    #[allow(clippy::too_many_arguments)]
    pub fn nemochonk_comb_norm(
        &mut self,
        dn: &GpuTensor,
        wts: &GpuTensor,
        latent_norm: &GpuTensor,
        out: &GpuTensor,
        routed_scale: f32,
        eps: f32,
        n_tokens: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        nemochonk_comb_norm_check(dn, wts, latent_norm, out, routed_scale, eps, n_tokens)
            .map_err(|error| hip_bridge::HipError::new(1, &error))?;
        self.ensure_kernel(
            "nemochonk_comb_norm",
            kernels::NEMOCHONK_COMB_NORM_SRC,
            "nemochonk_comb_norm",
        )?;

        let dim = latent_norm.numel();
        let mut dn_ptr = dn.buf.as_ptr();
        let mut wts_ptr = wts.buf.as_ptr();
        let mut norm_ptr = latent_norm.buf.as_ptr();
        let mut out_ptr = out.buf.as_ptr();
        let mut n_tokens_val = n_tokens as i32;
        let mut dim_val = dim as i32;
        let mut routed_scale_val = routed_scale;
        let mut eps_val = eps;
        let mut params: Vec<*mut c_void> = vec![
            &mut dn_ptr as *mut _ as *mut c_void,
            &mut wts_ptr as *mut _ as *mut c_void,
            &mut norm_ptr as *mut _ as *mut c_void,
            &mut out_ptr as *mut _ as *mut c_void,
            &mut n_tokens_val as *mut _ as *mut c_void,
            &mut dim_val as *mut _ as *mut c_void,
            &mut routed_scale_val as *mut _ as *mut c_void,
            &mut eps_val as *mut _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            "nemochonk_comb_norm",
            [n_tokens as u32, 1, 1],
            [256, 1, 1],
            ((dim + 1) * 4) as u32,
            &mut params,
            || {
                let mut blob = hip_bridge::KernargBlob::new();
                blob.push_ptr(dn_ptr);
                blob.push_ptr(wts_ptr);
                blob.push_ptr(norm_ptr);
                blob.push_ptr(out_ptr);
                blob.push_i32(n_tokens_val);
                blob.push_i32(dim_val);
                blob.push_f32(routed_scale_val);
                blob.push_f32(eps_val);
                blob
            },
        )
    }

    /// Combine pass for the atomic-free MoE down path. Sums K_TOP expert
    /// outputs per (token, m) weighted by topk_weights, accumulates into
    /// the residual stream. No cross-token contention — each token writes
    /// to its own M-column slice.
    pub fn moe_down_combine_k8_batched(
        &mut self,
        expert_outputs: &GpuTensor, // [batch_size × k_top × m] f32
        topk_weights: &GpuTensor,   // [batch_size × k_top] f32
        x_residual: &GpuTensor,     // [batch_size × m] f32 in-place +=
        m: usize,
        k_top: usize,
        batch_size: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let use_vec4 = self.arch_caps.is_rdna3_dgpu()
            && self.flags.moe_down_combine_vec4
            && k_top == 8
            && m.is_multiple_of(4);
        let func_name = if use_vec4 {
            self.ensure_kernel(
                "moe_down_combine_k8_batched_vec4",
                kernels::MOE_DOWN_COMBINE_K8_BATCHED_VEC4_SRC,
                "moe_down_combine_k8_batched_vec4",
            )?;
            "moe_down_combine_k8_batched_vec4"
        } else {
            self.ensure_kernel(
                "moe_down_combine_k8_batched",
                kernels::MOE_DOWN_COMBINE_K8_BATCHED_SRC,
                "moe_down_combine_k8_batched",
            )?;
            "moe_down_combine_k8_batched"
        };
        let eop = expert_outputs.buf.as_ptr();
        let wp = topk_weights.buf.as_ptr();
        let xrp = x_residual.buf.as_ptr();
        let m_val = m as i32;
        let kt_val = k_top as i32;
        let mut params: Vec<*mut c_void> = vec![
            &eop as *const _ as *mut c_void,
            &wp as *const _ as *mut c_void,
            &xrp as *const _ as *mut c_void,
            &m_val as *const _ as *mut c_void,
            &kt_val as *const _ as *mut c_void,
        ];
        // BW: expert_outputs read N*K_TOP*M, topk_weights N*K_TOP, x_residual r+w 2*N*M.
        let bytes = (batch_size * k_top * m + batch_size * k_top + 2 * batch_size * m) * 4;
        let timer = crate::profile::begin_timer(
            &self.hip,
            "elementwise",
            "moe_down_combine_k8_batched",
            bytes,
        );
        let block_m: u32 = 256;
        let columns_per_thread = if use_vec4 { 4 } else { 1 };
        let grid_x = (m as u32).div_ceil(block_m * columns_per_thread);
        let result = self.launch_maybe_blob(
            func_name,
            [batch_size as u32, grid_x, 1],
            [block_m, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(eop);
                b.push_ptr(wp);
                b.push_ptr(xrp);
                b.push_i32(m_val);
                b.push_i32(kt_val);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Rank-ordered fold of one token's atomic-free MoE down outputs into its residual:
    /// `x_residual[c] = ((x_residual[c] + w[0]·e[0][c]) + w[1]·e[1][c]) + …`, each product
    /// rounded before its add. This is the arithmetic of the atomic residual GEMVs when their
    /// `k_top` adds land in rank order, fixed regardless of workgroup completion order;
    /// [`Self::moe_down_combine_k8_batched`] sums the products first and rounds differently.
    pub fn moe_down_add_scaled_rank_ordered(
        &mut self,
        expert_outputs: &GpuTensor, // [k_top × m] f32
        topk_weights: &GpuTensor,   // [k_top] f32
        x_residual: &GpuTensor,     // [m] f32 in-place +=
        m: usize,
        k_top: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        const FUNC: &str = "moe_down_add_scaled_rank_ordered";
        self.ensure_kernel(
            "moe_down_add_rank_ordered",
            kernels::MOE_DOWN_ADD_RANK_ORDERED_SRC,
            FUNC,
        )?;
        let eop = expert_outputs.buf.as_ptr();
        let wp = topk_weights.buf.as_ptr();
        let xrp = x_residual.buf.as_ptr();
        let m_val = m as i32;
        let kt_val = k_top as i32;
        let mut params: Vec<*mut c_void> = vec![
            &eop as *const _ as *mut c_void,
            &wp as *const _ as *mut c_void,
            &xrp as *const _ as *mut c_void,
            &m_val as *const _ as *mut c_void,
            &kt_val as *const _ as *mut c_void,
        ];
        // BW: expert_outputs read K_TOP*M, topk_weights K_TOP, x_residual r+w 2*M.
        let bytes = (k_top * m + k_top + 2 * m) * 4;
        let timer = crate::profile::begin_timer(&self.hip, "elementwise", FUNC, bytes);
        let block_m: u32 = 256;
        let result = self.launch_maybe_blob(
            FUNC,
            [(m as u32).div_ceil(block_m), 1, 1],
            [block_m, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(eop);
                b.push_ptr(wp);
                b.push_ptr(xrp);
                b.push_i32(m_val);
                b.push_i32(kt_val);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// gfx1100 decode experiment: finish one atomic-free routed-MoE row and
    /// immediately produce the following layer's RMS-normalized MQ rotation.
    /// This replaces `moe_down_combine_k8_batched` plus
    /// `fused_rmsnorm_mq_rotate_vecsum` while retaining the exact arithmetic
    /// order of both kernels.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_down_combine_rmsnorm_mq_rotate_vecsum_gfx1100(
        &mut self,
        expert_outputs: &GpuTensor,
        topk_weights: &GpuTensor,
        x_residual: &GpuTensor,
        norm_weight: &GpuTensor,
        x_rot: &GpuTensor,
        m: usize,
        k_top: usize,
        eps: f32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_mq_signs()?;
        let (module, src, kernel) = if self.arch_caps.is_gfx1151() {
            (
                "moe_down_combine_rmsnorm_mq_rotate_vecsum_gfx1151",
                kernels::MOE_DOWN_COMBINE_RMSNORM_MQ_ROTATE_VECSUM_GFX1151_SRC,
                "moe_down_combine_rmsnorm_mq_rotate_vecsum_gfx1151",
            )
        } else {
            (
                "moe_down_combine_rmsnorm_mq_rotate_vecsum_gfx1100",
                kernels::MOE_DOWN_COMBINE_RMSNORM_MQ_ROTATE_VECSUM_GFX1100_SRC,
                "moe_down_combine_rmsnorm_mq_rotate_vecsum",
            )
        };
        self.ensure_kernel(module, src, kernel)?;

        let eop = expert_outputs.buf.as_ptr();
        let twp = topk_weights.buf.as_ptr();
        let xrp = x_residual.buf.as_ptr();
        let nwp = norm_weight.buf.as_ptr();
        let s1p = self.scratch.mq_signs1.as_ref().unwrap().buf.as_ptr();
        let s2p = self.scratch.mq_signs2.as_ref().unwrap().buf.as_ptr();
        let xop = x_rot.buf.as_ptr();
        let mv = m as i32;
        let ktv = k_top as i32;
        let epsv = eps;
        let mut params: Vec<*mut c_void> = vec![
            &eop as *const _ as *mut c_void,
            &twp as *const _ as *mut c_void,
            &xrp as *const _ as *mut c_void,
            &nwp as *const _ as *mut c_void,
            &s1p as *const _ as *mut c_void,
            &s2p as *const _ as *mut c_void,
            &xop as *const _ as *mut c_void,
            &mv as *const _ as *mut c_void,
            &ktv as *const _ as *mut c_void,
            &epsv as *const _ as *mut c_void,
        ];

        let bytes = (k_top * m + k_top + 2 * m + m + 512 + m) * 4;
        let timer = crate::profile::begin_timer(&self.hip, "fused", kernel, bytes);
        let result = self.launch_maybe_blob(kernel, [1, 1, 1], [256, 1, 1], 0, &mut params, || {
            let mut b = hip_bridge::KernargBlob::new();
            b.push_ptr(eop);
            b.push_ptr(twp);
            b.push_ptr(xrp);
            b.push_ptr(nwp);
            b.push_ptr(s1p);
            b.push_ptr(s2p);
            b.push_ptr(xop);
            b.push_i32(mv);
            b.push_i32(ktv);
            b.push_f32(epsv);
            b
        });
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        self.scratch.invalidate_x_caches_for(xrp);
        self.scratch.invalidate_x_caches_for(xop);
        result
    }

    /// Slots per workgroup of the multi-workgroup scatter's chunks.
    const MOE_SCATTER_STABLE_CHUNK: usize = 1024;
    /// Most chunks (workgroups) of one multi-workgroup scatter.
    const MOE_SCATTER_STABLE_MAX_GROUPS: usize = 128;
    /// Largest expert count the multi-workgroup scatter's LDS arrays hold.
    const MOE_SCATTER_STABLE_MAX_EXPERTS: usize = 1024;

    /// Chunk count of the multi-workgroup scatter (`moe_scatter_stable_k8.hip`)
    /// for a launch, or `None` when the single-workgroup
    /// `moe_scatter_fused_k8` runs: exact gfx1201 only, at least four chunks of
    /// work, at most 1024 experts, and the per-chunk histograms
    /// (`groups * num_experts` words) must fit in `inverse_perm`
    /// (`total_slots` words), which holds them until its final launch.
    fn moe_scatter_stable_groups(&self, total_slots: usize, num_experts: usize) -> Option<usize> {
        if !self.arch_caps.is_gfx1201() || num_experts == 0 {
            return None;
        }
        if num_experts > Self::MOE_SCATTER_STABLE_MAX_EXPERTS {
            return None;
        }
        let groups = total_slots
            .div_ceil(Self::MOE_SCATTER_STABLE_CHUNK)
            .min(Self::MOE_SCATTER_STABLE_MAX_GROUPS);
        (groups >= 4 && groups * num_experts <= total_slots).then_some(groups)
    }

    /// Multi-workgroup scatter: histogram, offsets + stable placement,
    /// inverse permutation (three launches; same six outputs as the single
    /// workgroup kernel, ascending flat slot within each expert).
    #[allow(clippy::too_many_arguments)]
    fn moe_scatter_stable_k8_launch(
        &mut self,
        topk_indices: &GpuTensor,
        expert_token_counts: &GpuTensor,
        expert_offsets: &GpuTensor,
        sorted_slot_index: &GpuTensor,
        expert_tile_ids: &GpuTensor,
        inverse_perm: &GpuTensor,
        total_slots: usize,
        num_experts: usize,
        m_total_max: usize,
        block_m: usize,
        groups: usize,
    ) -> HipResult<()> {
        const MODULE: &str = "moe_scatter_stable_k8";
        for symbol in [
            "moe_scatter_stable_hist_k8",
            "moe_scatter_stable_place_k8",
            "moe_scatter_stable_inverse_k8",
        ] {
            self.ensure_kernel(MODULE, kernels::MOE_SCATTER_STABLE_K8_SRC, symbol)?;
        }
        let ip = topk_indices.buf.as_ptr();
        let cp = expert_token_counts.buf.as_ptr();
        let op = expert_offsets.buf.as_ptr();
        let sp = sorted_slot_index.buf.as_ptr();
        let tp = expert_tile_ids.buf.as_ptr();
        let invp = inverse_perm.buf.as_ptr();
        let ts_val = total_slots as i32;
        let ne_val = num_experts as i32;
        let mtm_val = m_total_max as i32;
        let bm_val = block_m as i32;
        let bytes = (total_slots + 2 * num_experts + 2 * total_slots + num_experts) * 4;
        let timer =
            crate::profile::begin_timer(&self.hip, "elementwise", "moe_scatter_stable_k8", bytes);

        // 1. Per-chunk histograms (into inverse_perm) + -1 fills.
        let mut params: Vec<*mut c_void> = vec![
            &ip as *const _ as *mut c_void,
            &invp as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &tp as *const _ as *mut c_void,
            &ts_val as *const _ as *mut c_void,
            &ne_val as *const _ as *mut c_void,
            &mtm_val as *const _ as *mut c_void,
            &bm_val as *const _ as *mut c_void,
        ];
        let mut result = self.launch_maybe_blob(
            "moe_scatter_stable_hist_k8",
            [groups as u32, 1, 1],
            [256, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(ip);
                b.push_ptr(invp);
                b.push_ptr(sp);
                b.push_ptr(tp);
                b.push_i32(ts_val);
                b.push_i32(ne_val);
                b.push_i32(mtm_val);
                b.push_i32(bm_val);
                b
            },
        );

        // 2. Offsets, counts, tile ids and stable placement.
        if result.is_ok() {
            let mut params: Vec<*mut c_void> = vec![
                &ip as *const _ as *mut c_void,
                &invp as *const _ as *mut c_void,
                &cp as *const _ as *mut c_void,
                &op as *const _ as *mut c_void,
                &sp as *const _ as *mut c_void,
                &tp as *const _ as *mut c_void,
                &ts_val as *const _ as *mut c_void,
                &ne_val as *const _ as *mut c_void,
                &bm_val as *const _ as *mut c_void,
            ];
            result = self.launch_maybe_blob(
                "moe_scatter_stable_place_k8",
                [groups as u32, 1, 1],
                [256, 1, 1],
                0,
                &mut params,
                || {
                    let mut b = hip_bridge::KernargBlob::new();
                    b.push_ptr(ip);
                    b.push_ptr(invp);
                    b.push_ptr(cp);
                    b.push_ptr(op);
                    b.push_ptr(sp);
                    b.push_ptr(tp);
                    b.push_i32(ts_val);
                    b.push_i32(ne_val);
                    b.push_i32(bm_val);
                    b
                },
            );
        }

        // 3. Inverse permutation (overwrites the histogram cells).
        if result.is_ok() {
            let mut params: Vec<*mut c_void> = vec![
                &ip as *const _ as *mut c_void,
                &sp as *const _ as *mut c_void,
                &invp as *const _ as *mut c_void,
                &ts_val as *const _ as *mut c_void,
                &ne_val as *const _ as *mut c_void,
                &mtm_val as *const _ as *mut c_void,
            ];
            let span = total_slots.max(m_total_max);
            result = self.launch_maybe_blob(
                "moe_scatter_stable_inverse_k8",
                [span.div_ceil(4 * 256) as u32, 1, 1],
                [256, 1, 1],
                0,
                &mut params,
                || {
                    let mut b = hip_bridge::KernargBlob::new();
                    b.push_ptr(ip);
                    b.push_ptr(sp);
                    b.push_ptr(invp);
                    b.push_i32(ts_val);
                    b.push_i32(ne_val);
                    b.push_i32(mtm_val);
                    b
                },
            );
        }
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Fused single-CTA scatter pipeline. Replaces histogram + offsets +
    /// permute with one launch — saves ~2 launches × ~75µs per MoE layer
    /// (≈2-3ms across 40 A3B layers). On exact gfx1201 with at least four
    /// 1024-slot chunks of work (see [`Self::moe_scatter_stable_groups`]) the
    /// same six outputs come from the three-launch multi-workgroup twin
    /// (`moe_scatter_stable_k8.hip`), which places slots in ascending flat-slot
    /// order within each expert instead of LDS-atomic arrival order.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_scatter_fused_k8(
        &mut self,
        topk_indices: &GpuTensor,        // [total_slots] i32
        expert_token_counts: &GpuTensor, // [E] i32, out: padded
        expert_offsets: &GpuTensor,      // [E+1] i32, out: exclusive scan
        sorted_slot_index: &GpuTensor,   // [m_total_max] i32, out
        expert_tile_ids: &GpuTensor,     // [m_total / block_m] i32, out
        inverse_perm: &GpuTensor,        // [total_slots] i32, out
        total_slots: usize,
        num_experts: usize,
        m_total_max: usize,
        block_m: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        if let Some(groups) = self.moe_scatter_stable_groups(total_slots, num_experts) {
            return self.moe_scatter_stable_k8_launch(
                topk_indices,
                expert_token_counts,
                expert_offsets,
                sorted_slot_index,
                expert_tile_ids,
                inverse_perm,
                total_slots,
                num_experts,
                m_total_max,
                block_m,
                groups,
            );
        }
        self.ensure_kernel(
            "moe_scatter_fused_k8",
            kernels::moe_scatter_fused_k8_src(self.arch_caps.is_gfx1151()),
            "moe_scatter_fused_k8",
        )?;
        let ip = topk_indices.buf.as_ptr();
        let cp = expert_token_counts.buf.as_ptr();
        let op = expert_offsets.buf.as_ptr();
        let sp = sorted_slot_index.buf.as_ptr();
        let tp = expert_tile_ids.buf.as_ptr();
        let invp = inverse_perm.buf.as_ptr();
        let ts_val = total_slots as i32;
        let ne_val = num_experts as i32;
        let mtm_val = m_total_max as i32;
        let bm_val = block_m as i32;
        let mut params: Vec<*mut c_void> = vec![
            &ip as *const _ as *mut c_void,
            &cp as *const _ as *mut c_void,
            &op as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &tp as *const _ as *mut c_void,
            &invp as *const _ as *mut c_void,
            &ts_val as *const _ as *mut c_void,
            &ne_val as *const _ as *mut c_void,
            &mtm_val as *const _ as *mut c_void,
            &bm_val as *const _ as *mut c_void,
        ];
        let lds_bytes = (num_experts * 4) as u32;
        let bytes = (total_slots + 2 * num_experts + 2 * total_slots + num_experts) * 4;
        let timer =
            crate::profile::begin_timer(&self.hip, "elementwise", "moe_scatter_fused_k8", bytes);
        let result = self.launch_maybe_blob(
            "moe_scatter_fused_k8",
            [1, 1, 1],
            [256, 1, 1],
            lds_bytes,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(ip);
                b.push_ptr(cp);
                b.push_ptr(op);
                b.push_ptr(sp);
                b.push_ptr(tp);
                b.push_ptr(invp);
                b.push_i32(ts_val);
                b.push_i32(ne_val);
                b.push_i32(mtm_val);
                b.push_i32(bm_val);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Admission of [`Self::inkling2_router_prefill_fused`]: exact gfx1201,
    /// 128 experts, top-8, 32-row token blocks (`n % 32 == 0`), `n >= 512` (the
    /// slot count at which `moe_scatter_fused_k8` itself takes the stable
    /// multi-workgroup form, so every map stays byte-equal to the incumbent's),
    /// `k % 128 == 0` (one 128-wide K chunk per pipeline stage) and 16-byte
    /// aligned operands.
    pub fn inkling2_router_prefill_fused_admitted(
        &self,
        w: &GpuTensor,
        x: &GpuTensor,
        m: usize,
        k: usize,
        n: usize,
        top_k: usize,
    ) -> bool {
        self.arch_caps.is_gfx1201()
            && m == 128
            && top_k == 8
            && k != 0
            && k % 128 == 0
            && n % 32 == 0
            && n >= 512
            && w.buf.size() >= m * k * 2
            && x.buf.size() >= n * k * 4
            && (w.buf.as_ptr() as usize).is_multiple_of(16)
            && (x.buf.as_ptr() as usize).is_multiple_of(16)
    }

    /// Inkling-2 blocked-prefill router as two launches: F16 projection
    /// (`gemm_f16_wmma_n16_gfx12`'s WMMA chain, logits kept in LDS), sigmoid +
    /// correction-bias score, ordered top-8 (smaller id on a tie),
    /// renormalised original scores, the per-block scatter histogram and the
    /// -1 fills (`inkling2_router_fused_gfx12`), then the stable placement that
    /// builds counts, offsets, tile ids, the sorted slots and the inverse map
    /// (`inkling2_route_place_gfx12`, ascending flat slot within each expert).
    /// Bitwise the outputs of `gemm_f16_wmma_cols_gfx12` +
    /// `ffn_moe_router_topk_f32` (`SigmoidBiasRenorm`) + `moe_scatter_fused_k8`
    /// for the same inputs; the logits tensor is not produced and no global
    /// atomic append order exists. `part` is `n / 32 * 128` words of scratch.
    /// See [`Self::inkling2_router_prefill_fused_admitted`].
    #[allow(clippy::too_many_arguments)]
    pub fn inkling2_router_prefill_fused(
        &mut self,
        w: &GpuTensor,                   // [128, k] F16
        x: &GpuTensor,                   // [n, k] F32
        correction_bias: &GpuTensor,     // [128] F32
        topk_indices: &GpuTensor,        // [n * 8] i32, out
        topk_weights: &GpuTensor,        // [n * 8] f32, out
        part: &GpuTensor,                // [n / 32 * 128] i32, scratch
        expert_token_counts: &GpuTensor, // [128] i32, out: padded
        expert_offsets: &GpuTensor,      // [129] i32, out
        sorted_slot_index: &GpuTensor,   // [m_total_max] i32, out
        expert_tile_ids: &GpuTensor,     // [m_total_max / block_m] i32, out
        inverse_perm: &GpuTensor,        // [n * 8] i32, out
        k: usize,
        n: usize,
        m_total_max: usize,
        block_m: usize,
        eps: f32,
        scale: f32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        const E: usize = 128;
        const TOPK: usize = 8;
        let refuse = |msg: String| {
            Err(hip_bridge::HipError::new(
                0,
                &format!("inkling2_router_prefill_fused: {msg}"),
            ))
        };
        if !self.inkling2_router_prefill_fused_admitted(w, x, E, k, n, TOPK) {
            return refuse(format!("shape k={k} n={n} not admitted on {}", self.arch));
        }
        let slots = n * TOPK;
        let groups = n / 32;
        if block_m == 0
            || m_total_max % block_m != 0
            || m_total_max < slots
            || i32::try_from(m_total_max.max(k).max(slots)).is_err()
            || correction_bias.buf.size() < E * 4
            || topk_indices.buf.size() < slots * 4
            || topk_weights.buf.size() < slots * 4
            || part.buf.size() < groups * E * 4
            || expert_token_counts.buf.size() < E * 4
            || expert_offsets.buf.size() < (E + 1) * 4
            || sorted_slot_index.buf.size() < m_total_max * 4
            || expert_tile_ids.buf.size() < (m_total_max / block_m) * 4
            || inverse_perm.buf.size() < slots * 4
            || !(correction_bias.buf.as_ptr() as usize).is_multiple_of(4)
        {
            return refuse(format!(
                "extents n={n} m_total_max={m_total_max} block_m={block_m}"
            ));
        }
        const MODULE: &str = "inkling2_router_fused_gfx12";
        for symbol in ["inkling2_router_fused_gfx12", "inkling2_route_place_gfx12"] {
            self.ensure_kernel(MODULE, kernels::INKLING2_ROUTER_FUSED_GFX12_SRC, symbol)?;
        }
        let wp = w.buf.as_ptr();
        let xp = x.buf.as_ptr();
        let bp = correction_bias.buf.as_ptr();
        let ip = topk_indices.buf.as_ptr();
        let tw = topk_weights.buf.as_ptr();
        let partp = part.buf.as_ptr();
        let cp = expert_token_counts.buf.as_ptr();
        let op = expert_offsets.buf.as_ptr();
        let sp = sorted_slot_index.buf.as_ptr();
        let tp = expert_tile_ids.buf.as_ptr();
        let invp = inverse_perm.buf.as_ptr();
        let (ki, ni, mtm, bm) = (k as i32, n as i32, m_total_max as i32, block_m as i32);
        let mut params: Vec<*mut c_void> = vec![
            &wp as *const _ as *mut c_void,
            &xp as *const _ as *mut c_void,
            &bp as *const _ as *mut c_void,
            &ip as *const _ as *mut c_void,
            &tw as *const _ as *mut c_void,
            &partp as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &tp as *const _ as *mut c_void,
            &ki as *const _ as *mut c_void,
            &ni as *const _ as *mut c_void,
            &mtm as *const _ as *mut c_void,
            &bm as *const _ as *mut c_void,
            &eps as *const _ as *mut c_void,
            &scale as *const _ as *mut c_void,
        ];
        let timer = crate::profile::begin_timer(
            &self.hip,
            "gemm",
            "inkling2_router_fused_gfx12",
            E * k * 2 + n * k * 4 + slots * 8,
        );
        let mut result = self.launch_maybe_blob(
            "inkling2_router_fused_gfx12",
            [groups as u32, 1, 1],
            [256, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(wp);
                b.push_ptr(xp);
                b.push_ptr(bp);
                b.push_ptr(ip);
                b.push_ptr(tw);
                b.push_ptr(partp);
                b.push_ptr(sp);
                b.push_ptr(tp);
                b.push_i32(ki);
                b.push_i32(ni);
                b.push_i32(mtm);
                b.push_i32(bm);
                b.push_f32(eps);
                b.push_f32(scale);
                b
            },
        );
        if result.is_ok() {
            let mut params: Vec<*mut c_void> = vec![
                &ip as *const _ as *mut c_void,
                &partp as *const _ as *mut c_void,
                &cp as *const _ as *mut c_void,
                &op as *const _ as *mut c_void,
                &sp as *const _ as *mut c_void,
                &tp as *const _ as *mut c_void,
                &invp as *const _ as *mut c_void,
                &bm as *const _ as *mut c_void,
            ];
            result = self.launch_maybe_blob(
                "inkling2_route_place_gfx12",
                [groups as u32, 1, 1],
                [256, 1, 1],
                0,
                &mut params,
                || {
                    let mut b = hip_bridge::KernargBlob::new();
                    b.push_ptr(ip);
                    b.push_ptr(partp);
                    b.push_ptr(cp);
                    b.push_ptr(op);
                    b.push_ptr(sp);
                    b.push_ptr(tp);
                    b.push_ptr(invp);
                    b.push_i32(bm);
                    b
                },
            );
        }
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Path 2 down combine. Per (token, m) iterates K_TOP slots via
    /// `inverse_perm[token*K_TOP + k]`, applies topk_weights, and += into
    /// `x_residual`. No atomic contention (each (token, m) is owned by
    /// one thread).
    pub fn moe_down_combine_grouped_k8(
        &mut self,
        y_down_grouped: &GpuTensor, // [m_total × dim] f32
        inverse_perm: &GpuTensor,   // [N*K_TOP] i32
        topk_weights: &GpuTensor,   // [N × K_TOP] f32
        x_residual: &GpuTensor,     // [N × dim] f32 in-place +=
        dim: usize,
        k_top: usize,
        n: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "moe_down_combine_grouped_k8",
            kernels::MOE_DOWN_COMBINE_GROUPED_K8_SRC,
            "moe_down_combine_grouped_k8",
        )?;
        let yp = y_down_grouped.buf.as_ptr();
        let ip = inverse_perm.buf.as_ptr();
        let wp = topk_weights.buf.as_ptr();
        let xrp = x_residual.buf.as_ptr();
        let dim_val = dim as i32;
        let kt_val = k_top as i32;
        let mut params: Vec<*mut c_void> = vec![
            &yp as *const _ as *mut c_void,
            &ip as *const _ as *mut c_void,
            &wp as *const _ as *mut c_void,
            &xrp as *const _ as *mut c_void,
            &dim_val as *const _ as *mut c_void,
            &kt_val as *const _ as *mut c_void,
        ];
        let block: u32 = 256;
        let grid_x = (dim as u32 + block - 1) / block;
        let bytes = (n * dim * 4 * 2 + n * k_top * 4 + n * k_top * 4) as usize;
        let timer = crate::profile::begin_timer(
            &self.hip,
            "elementwise",
            "moe_down_combine_grouped_k8",
            bytes,
        );
        let result = self.launch_maybe_blob(
            "moe_down_combine_grouped_k8",
            [n as u32, grid_x, 1],
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(yp);
                b.push_ptr(ip);
                b.push_ptr(wp);
                b.push_ptr(xrp);
                b.push_i32(dim_val);
                b.push_i32(kt_val);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Materialize grouped path-2 down rows in canonical flat
    /// `(token, k_rank)` slot order. `inverse_perm[flat_slot]` points to the
    /// grouped row produced by the rank-local atomic bucket order. This pass
    /// only copies live slots; the root applies top-k weights and combines
    /// them after cross-rank gathering.
    pub fn moe_down_unscatter_k8(
        &mut self,
        y_down_grouped: &GpuTensor, // [m_total × dim] f32
        inverse_perm: &GpuTensor,   // [total_slots] i32
        down_expanded: &GpuTensor,  // [capacity × dim] f32, written
        dim: usize,
        total_slots: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "moe_down_unscatter_k8",
            kernels::MOE_DOWN_UNSCATTER_K8_SRC,
            "moe_down_unscatter_k8",
        )?;
        let yp = y_down_grouped.buf.as_ptr();
        let ip = inverse_perm.buf.as_ptr();
        let ep = down_expanded.buf.as_ptr();
        let dim_val = dim as i32;
        let ts_val = total_slots as i32;
        let mut params: Vec<*mut c_void> = vec![
            &yp as *const _ as *mut c_void,
            &ip as *const _ as *mut c_void,
            &ep as *const _ as *mut c_void,
            &dim_val as *const _ as *mut c_void,
            &ts_val as *const _ as *mut c_void,
        ];
        let block: u32 = 256;
        let grid_y = (dim as u32).div_ceil(block);
        // Y_down_grouped read + down_expanded write + inverse_perm read.
        let bytes = (total_slots * dim * 4 * 2 + total_slots * 4) as usize;
        let timer =
            crate::profile::begin_timer(&self.hip, "elementwise", "moe_down_unscatter_k8", bytes);
        let result = self.launch_maybe_blob(
            "moe_down_unscatter_k8",
            // Keep total_slots in grid.x; grid.y is the column tile.
            [total_slots as u32, grid_y, 1],
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(yp);
                b.push_ptr(ip);
                b.push_ptr(ep);
                b.push_i32(dim_val);
                b.push_i32(ts_val);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Path 2 unscatter combine for gate_up. Reads Y_grouped[m_total ×
    /// 2*mi] and writes the gate half (rows 0..mi) into `y_gate[token,
    /// k_rank, :]` and the up half (rows mi..2*mi) into `y_up[token,
    /// k_rank, :]`, where (token, k_rank) is recovered from
    /// `sorted_slot_index[slot]`. Padding slots are skipped.
    pub fn moe_gate_up_unscatter_k8(
        &mut self,
        y_grouped: &GpuTensor,         // [m_total × (2*mi)] f32
        sorted_slot_index: &GpuTensor, // [m_total] i32
        y_gate: &GpuTensor,            // [N × K_TOP × mi] f32, written
        y_up: &GpuTensor,              // [N × K_TOP × mi] f32, written
        mi: usize,
        k_top: usize,
        m_total: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "moe_gate_up_unscatter_k8",
            kernels::MOE_GATE_UP_UNSCATTER_K8_SRC,
            "moe_gate_up_unscatter_k8",
        )?;
        let yp = y_grouped.buf.as_ptr();
        let sp = sorted_slot_index.buf.as_ptr();
        let gp = y_gate.buf.as_ptr();
        let up = y_up.buf.as_ptr();
        let mi_val = mi as i32;
        let kt_val = k_top as i32;
        let mt_val = m_total as i32;
        let mut params: Vec<*mut c_void> = vec![
            &yp as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &gp as *const _ as *mut c_void,
            &up as *const _ as *mut c_void,
            &mi_val as *const _ as *mut c_void,
            &kt_val as *const _ as *mut c_void,
            &mt_val as *const _ as *mut c_void,
        ];
        let block: u32 = 256;
        let grid_x = (mi as u32 + block - 1) / block;
        // BW: Y_grouped read (m_total*2*mi*4) + y_gate write (m_total*mi*4)
        //     + y_up write (m_total*mi*4) + sorted_slot_index (m_total*4).
        let bytes = (m_total * 2 * mi + m_total * 2 * mi + m_total) * 4;
        let timer = crate::profile::begin_timer(
            &self.hip,
            "elementwise",
            "moe_gate_up_unscatter_k8",
            bytes,
        );
        let result = self.launch_maybe_blob(
            "moe_gate_up_unscatter_k8",
            // m_total in grid.x (limit 2^31), mi-tile in grid.y — m_total exceeds
            // the 65535 grid.y limit past ~8k prefill tokens (m_total = N*K_TOP).
            [m_total as u32, grid_x, 1],
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(yp);
                b.push_ptr(sp);
                b.push_ptr(gp);
                b.push_ptr(up);
                b.push_i32(mi_val);
                b.push_i32(kt_val);
                b.push_i32(mt_val);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    pub fn moe_unscatter_silu_clamp_k8(
        &mut self,
        y_grouped: &GpuTensor,         // [m_total × (2*mi)] f32
        sorted_slot_index: &GpuTensor, // [m_total] i32
        moe_gate_batch: &GpuTensor,    // [N × K_TOP × mi] f32, written
        mi: usize,
        k_top: usize,
        m_total: usize,
        swiglu_limit: f32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "moe_unscatter_silu_clamp_k8",
            kernels::MOE_UNSCATTER_SILU_CLAMP_K8_SRC,
            "moe_unscatter_silu_clamp_k8",
        )?;
        let yp = y_grouped.buf.as_ptr();
        let sp = sorted_slot_index.buf.as_ptr();
        let gp = moe_gate_batch.buf.as_ptr();
        let mi_val = mi as i32;
        let kt_val = k_top as i32;
        let mt_val = m_total as i32;
        let mut swiglu_lim = swiglu_limit;
        let mut params: Vec<*mut c_void> = vec![
            &yp as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &gp as *const _ as *mut c_void,
            &mi_val as *const _ as *mut c_void,
            &kt_val as *const _ as *mut c_void,
            &mt_val as *const _ as *mut c_void,
            &mut swiglu_lim as *mut _ as *mut c_void,
        ];
        let block: u32 = 256;
        let grid_x = (mi as u32 + block - 1) / block;
        // BW: Y_grouped read (m_total*2*mi*4) + moe_gate_batch write
        // (m_total*mi*4) + sorted_slot_index (m_total*4).  Half the
        // write traffic vs the unfused path (no y_up output).
        let bytes = (m_total * 2 * mi + m_total * mi + m_total) * 4;
        let timer = crate::profile::begin_timer(
            &self.hip,
            "elementwise",
            "moe_unscatter_silu_clamp_k8",
            bytes,
        );
        let result = self.launch_maybe_blob(
            "moe_unscatter_silu_clamp_k8",
            // m_total on grid.x (limit 2^31); the mi tile stays on grid.y.
            // grid.y = m_total exceeds 65535 for top-8 chunks >= 8192 tokens.
            [m_total as u32, grid_x, 1],
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(yp);
                b.push_ptr(sp);
                b.push_ptr(gp);
                b.push_i32(mi_val);
                b.push_i32(kt_val);
                b.push_i32(mt_val);
                b.push_f32(swiglu_lim);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    pub fn hash_router_normalize_f32(
        &mut self,
        tid2eid: &GpuTensor,
        scores: &GpuTensor,
        topk_idx: &GpuTensor,
        topk_w: &GpuTensor,
        token_id: i32,
        n_exp: i32,
        k: i32,
        route_scale: f32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "hash_router_normalize_f32",
            kernels::HASH_ROUTER_NORMALIZE_SRC,
            "hash_router_normalize_f32",
        )?;
        let tp = tid2eid.buf.as_ptr();
        let sp = scores.buf.as_ptr();
        let ip = topk_idx.buf.as_ptr();
        let wp = topk_w.buf.as_ptr();
        let mut tid = token_id;
        let mut ne = n_exp;
        let mut kv = k;
        let mut rs = route_scale;
        let mut params: Vec<*mut c_void> = vec![
            &tp as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &ip as *const _ as *mut c_void,
            &wp as *const _ as *mut c_void,
            &mut tid as *mut _ as *mut c_void,
            &mut ne as *mut _ as *mut c_void,
            &mut kv as *mut _ as *mut c_void,
            &mut rs as *mut _ as *mut c_void,
        ];
        let blob_builder = || {
            let mut b = hip_bridge::KernargBlob::new();
            b.push_ptr(tp);
            b.push_ptr(sp);
            b.push_ptr(ip);
            b.push_ptr(wp);
            b.push_i32(tid);
            b.push_i32(ne);
            b.push_i32(kv);
            b.push_f32(rs);
            b
        };
        self.launch_maybe_blob(
            "hash_router_normalize_f32",
            [1, 1, 1],
            [1, 1, 1],
            0,
            &mut params,
            blob_builder,
        )
    }
    pub fn hash_router_normalize_f32_batched(
        &mut self,
        tid2eid: &GpuTensor,
        scores: &GpuTensor,
        token_ids: &GpuTensor,
        topk_idx: &GpuTensor,
        topk_w: &GpuTensor,
        n_exp: i32,
        k: i32,
        route_scale: f32,
        batch_size: i32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "hash_router_normalize_f32_batched",
            kernels::HASH_ROUTER_NORMALIZE_BATCHED_SRC,
            "hash_router_normalize_f32_batched",
        )?;
        let tp = tid2eid.buf.as_ptr();
        let sp = scores.buf.as_ptr();
        let tb = token_ids.buf.as_ptr();
        let ip = topk_idx.buf.as_ptr();
        let wp = topk_w.buf.as_ptr();
        let mut ne = n_exp;
        let mut kv = k;
        let mut rs = route_scale;
        let mut bs = batch_size;
        let mut params: Vec<*mut c_void> = vec![
            &tp as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &tb as *const _ as *mut c_void,
            &ip as *const _ as *mut c_void,
            &wp as *const _ as *mut c_void,
            &mut ne as *mut _ as *mut c_void,
            &mut kv as *mut _ as *mut c_void,
            &mut rs as *mut _ as *mut c_void,
            &mut bs as *mut _ as *mut c_void,
        ];
        let blob_builder = || {
            let mut b = hip_bridge::KernargBlob::new();
            b.push_ptr(tp);
            b.push_ptr(sp);
            b.push_ptr(tb);
            b.push_ptr(ip);
            b.push_ptr(wp);
            b.push_i32(ne);
            b.push_i32(kv);
            b.push_f32(rs);
            b.push_i32(bs);
            b
        };
        self.launch_maybe_blob(
            "hash_router_normalize_f32_batched",
            [batch_size as u32, 1, 1],
            [1, 1, 1],
            0,
            &mut params,
            blob_builder,
        )
    }
    pub fn hash_router_normalize_f32_buf(
        &mut self,
        tid2eid: &GpuTensor,
        scores: &GpuTensor,
        token_id_buf: &GpuTensor,
        topk_idx: &GpuTensor,
        topk_w: &GpuTensor,
        n_exp: i32,
        k: i32,
        route_scale: f32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "hash_router_normalize_f32_buf",
            kernels::HASH_ROUTER_NORMALIZE_BUF_SRC,
            "hash_router_normalize_f32_buf",
        )?;
        let tp = tid2eid.buf.as_ptr();
        let sp = scores.buf.as_ptr();
        let tb = token_id_buf.buf.as_ptr();
        let ip = topk_idx.buf.as_ptr();
        let wp = topk_w.buf.as_ptr();
        let mut ne = n_exp;
        let mut kv = k;
        let mut rs = route_scale;
        let mut params: Vec<*mut c_void> = vec![
            &tp as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &tb as *const _ as *mut c_void,
            &ip as *const _ as *mut c_void,
            &wp as *const _ as *mut c_void,
            &mut ne as *mut _ as *mut c_void,
            &mut kv as *mut _ as *mut c_void,
            &mut rs as *mut _ as *mut c_void,
        ];
        let blob_builder = || {
            let mut b = hip_bridge::KernargBlob::new();
            b.push_ptr(tp);
            b.push_ptr(sp);
            b.push_ptr(tb);
            b.push_ptr(ip);
            b.push_ptr(wp);
            b.push_i32(ne);
            b.push_i32(kv);
            b.push_f32(rs);
            b
        };
        self.launch_maybe_blob(
            "hash_router_normalize_f32_buf",
            [1, 1, 1],
            [1, 1, 1],
            0,
            &mut params,
            blob_builder,
        )
    }
    pub fn deepseek4_moe_topk_bias_aware_batched_f32(
        &mut self,
        scores: &GpuTensor,  // [B, n_exp]
        bias: &GpuTensor,    // [n_exp]
        indices: &GpuTensor, // [B, k_top]
        weights: &GpuTensor, // [B, k_top]
        n_exp: i32,
        k_top: i32,
        route_scale: f32,
        batch_size: i32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "deepseek4_moe_topk_bias_aware_batched",
            kernels::V4F_MOE_TOPK_BIAS_AWARE_BATCHED_SRC,
            "deepseek4_moe_topk_bias_aware_batched_f32",
        )?;
        let sp = scores.buf.as_ptr();
        let bp = bias.buf.as_ptr();
        let ip = indices.buf.as_ptr();
        let wp = weights.buf.as_ptr();
        let mut ne = n_exp;
        let mut kt = k_top;
        let mut rs = route_scale;
        let mut bs = batch_size;
        let mut params: Vec<*mut c_void> = vec![
            &sp as *const _ as *mut c_void,
            &bp as *const _ as *mut c_void,
            &ip as *const _ as *mut c_void,
            &wp as *const _ as *mut c_void,
            &mut ne as *mut _ as *mut c_void,
            &mut kt as *mut _ as *mut c_void,
            &mut rs as *mut _ as *mut c_void,
            &mut bs as *mut _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            "deepseek4_moe_topk_bias_aware_batched_f32",
            [batch_size as u32, 1, 1],
            [n_exp as u32, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(sp);
                b.push_ptr(bp);
                b.push_ptr(ip);
                b.push_ptr(wp);
                b.push_i32(ne);
                b.push_i32(kt);
                b.push_f32(rs);
                b.push_i32(bs);
                b
            },
        )
    }
    pub fn deepseek4_moe_topk_bias_aware_f32(
        &mut self,
        scores: &GpuTensor,  // [n_exp] fp32
        bias: &GpuTensor,    // [n_exp] fp32 (zero if hash-routed)
        indices: &GpuTensor, // [k_top] i32 (typed as F32; raw bytes)
        weights: &GpuTensor, // [k_top] fp32
        n_exp: i32,
        k_top: i32,
        route_scale: f32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "deepseek4_moe_topk_bias_aware",
            kernels::V4F_MOE_TOPK_BIAS_AWARE_SRC,
            "deepseek4_moe_topk_bias_aware_f32",
        )?;
        let sp = scores.buf.as_ptr();
        let bp = bias.buf.as_ptr();
        let ip = indices.buf.as_ptr();
        let wp = weights.buf.as_ptr();
        let mut ne = n_exp;
        let mut kt = k_top;
        let mut rs = route_scale;
        let mut params: Vec<*mut c_void> = vec![
            &sp as *const _ as *mut c_void,
            &bp as *const _ as *mut c_void,
            &ip as *const _ as *mut c_void,
            &wp as *const _ as *mut c_void,
            &mut ne as *mut _ as *mut c_void,
            &mut kt as *mut _ as *mut c_void,
            &mut rs as *mut _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            "deepseek4_moe_topk_bias_aware_f32",
            [1, 1, 1],
            [n_exp as u32, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(sp);
                b.push_ptr(bp);
                b.push_ptr(ip);
                b.push_ptr(wp);
                b.push_i32(ne);
                b.push_i32(kt);
                b.push_f32(rs);
                b
            },
        )
    }
    pub fn deepseek4_topk_kv_gather_batched_f32(
        &mut self,
        kv_cache: &GpuTensor, // [N_compressed, head_dim] shared
        topk_idx: &GpuTensor, // [B, K] i32
        out: &GpuTensor,      // [B, head_dim, out_stride]
        k_active: i32,
        head_dim: i32,
        n_compressed: i32,
        out_stride: i32,
        col_offset: i32,
        scale: f32,
        batch_size: i32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "deepseek4_topk_kv_gather_batched",
            kernels::V4F_TOPK_KV_GATHER_BATCHED_SRC,
            "deepseek4_topk_kv_gather_batched_f32",
        )?;
        let cp = kv_cache.buf.as_ptr();
        let ip = topk_idx.buf.as_ptr();
        let op = out.buf.as_ptr();
        let mut k = k_active;
        let mut hd = head_dim;
        let mut nc = n_compressed;
        let mut os = out_stride;
        let mut co = col_offset;
        let mut sc = scale;
        let mut bs = batch_size;
        let mut params: Vec<*mut c_void> = vec![
            &cp as *const _ as *mut c_void,
            &ip as *const _ as *mut c_void,
            &op as *const _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut nc as *mut _ as *mut c_void,
            &mut os as *mut _ as *mut c_void,
            &mut co as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut bs as *mut _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            "deepseek4_topk_kv_gather_batched_f32",
            [k_active as u32, batch_size as u32, 1],
            [head_dim as u32, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(cp);
                b.push_ptr(ip);
                b.push_ptr(op);
                b.push_i32(k);
                b.push_i32(hd);
                b.push_i32(nc);
                b.push_i32(os);
                b.push_i32(co);
                b.push_f32(sc);
                b.push_i32(bs);
                b
            },
        )
    }
    pub fn deepseek4_topk_kv_gather_batched_tiled_gfx1201(
        &mut self,
        kv_cache: &GpuTensor, // [N_compressed, head_dim] shared
        topk_idx: &GpuTensor, // [B, K] i32
        out: &GpuTensor,      // [B, head_dim, out_stride]
        k_active: i32,
        head_dim: i32,
        n_compressed: i32,
        out_stride: i32,
        col_offset: i32,
        scale: f32,
        batch_size: i32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        // Portable LDS-transpose gather. Named for the arch that first shipped
        // it, but there is no gfx12 ISA dependency: 32x33 LDS tile + an index
        // cache, no WMMA, no gfx12 builtins. Verified to compile clean for
        // gfx1151 (VGPR 14, occupancy 16, LDS 4352, zero spills).
        debug_assert!(
            self.arch.eq_ignore_ascii_case("gfx1201") || self.arch.eq_ignore_ascii_case("gfx1151")
        );
        let kernel_name = "deepseek4_topk_kv_gather_batched_tiled_gfx1201";
        self.ensure_kernel(
            kernel_name,
            kernels::V4F_TOPK_KV_GATHER_BATCHED_TILED_GFX1201_SRC,
            kernel_name,
        )?;
        let cp = kv_cache.buf.as_ptr();
        let ip = topk_idx.buf.as_ptr();
        let op = out.buf.as_ptr();
        let mut k = k_active;
        let mut hd = head_dim;
        let mut nc = n_compressed;
        let mut os = out_stride;
        let mut co = col_offset;
        let mut sc = scale;
        let mut bs = batch_size;
        let mut params: Vec<*mut c_void> = vec![
            &cp as *const _ as *mut c_void,
            &ip as *const _ as *mut c_void,
            &op as *const _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut nc as *mut _ as *mut c_void,
            &mut os as *mut _ as *mut c_void,
            &mut co as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut bs as *mut _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            kernel_name,
            [
                ((k_active + 31) / 32) as u32,
                ((head_dim + 31) / 32) as u32,
                batch_size as u32,
            ],
            [256, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(cp);
                b.push_ptr(ip);
                b.push_ptr(op);
                b.push_i32(k);
                b.push_i32(hd);
                b.push_i32(nc);
                b.push_i32(os);
                b.push_i32(co);
                b.push_f32(sc);
                b.push_i32(bs);
                b
            },
        )
    }
    pub fn deepseek4_topk_kv_gather_batched_tiled_sharded_gfx1201(
        &mut self,
        cache_ptrs: &[usize; 4],
        topk_idx: &GpuTensor,
        out: &GpuTensor,
        k_active: i32,
        head_dim: i32,
        n_compressed: i32,
        out_stride: i32,
        col_offset: i32,
        scale: f32,
        batch_size: i32,
        world: i32,
        block_rows: i32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert!(self.arch_caps.is_gfx1201());
        assert!(matches!(world, 3 | 4));
        let symbol = "deepseek4_topk_kv_gather_batched_tiled_sharded_gfx1201";
        self.ensure_kernel(
            symbol,
            kernels::V4F_TOPK_KV_GATHER_BATCHED_TILED_SHARDED_GFX1201_SRC,
            symbol,
        )?;
        let cp0 = cache_ptrs[0] as *mut c_void;
        let cp1 = cache_ptrs[1] as *mut c_void;
        let cp2 = cache_ptrs[2] as *mut c_void;
        let cp3 = cache_ptrs[3] as *mut c_void;
        let ip = topk_idx.buf.as_ptr();
        let op = out.buf.as_ptr();
        let mut k = k_active;
        let mut hd = head_dim;
        let mut nc = n_compressed;
        let mut os = out_stride;
        let mut co = col_offset;
        let mut sc = scale;
        let mut bs = batch_size;
        let mut ranks = world;
        let mut block = block_rows;
        let mut params: Vec<*mut c_void> = vec![
            &cp0 as *const _ as *mut c_void,
            &cp1 as *const _ as *mut c_void,
            &cp2 as *const _ as *mut c_void,
            &cp3 as *const _ as *mut c_void,
            &ip as *const _ as *mut c_void,
            &op as *const _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut nc as *mut _ as *mut c_void,
            &mut os as *mut _ as *mut c_void,
            &mut co as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut bs as *mut _ as *mut c_void,
            &mut ranks as *mut _ as *mut c_void,
            &mut block as *mut _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            symbol,
            [
                ((k_active + 31) / 32) as u32,
                ((head_dim + 31) / 32) as u32,
                batch_size as u32,
            ],
            [256, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(cp0);
                b.push_ptr(cp1);
                b.push_ptr(cp2);
                b.push_ptr(cp3);
                b.push_ptr(ip);
                b.push_ptr(op);
                b.push_i32(k);
                b.push_i32(hd);
                b.push_i32(nc);
                b.push_i32(os);
                b.push_i32(co);
                b.push_f32(sc);
                b.push_i32(bs);
                b.push_i32(ranks);
                b.push_i32(block);
                b
            },
        )
    }
    pub fn deepseek4_topk_kv_gather_f32_buf(
        &mut self,
        kv_cache: &GpuTensor,
        topk_idx: &GpuTensor,
        out: &GpuTensor,
        k_buf: &GpuTensor,
        n_compressed_buf: &GpuTensor,
        max_k: i32, // upper bound on K — sets the captured grid size
        head_dim: i32,
        out_stride: i32,
        col_offset: i32,
        scale: f32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "deepseek4_topk_kv_gather_f32_buf",
            kernels::V4F_TOPK_KV_GATHER_BUF_SRC,
            "deepseek4_topk_kv_gather_f32_buf",
        )?;
        let cp = kv_cache.buf.as_ptr();
        let ip = topk_idx.buf.as_ptr();
        let op = out.buf.as_ptr();
        let kbp = k_buf.buf.as_ptr();
        let ncp = n_compressed_buf.buf.as_ptr();
        let mut hd = head_dim;
        let mut os = out_stride;
        let mut co = col_offset;
        let mut sc = scale;
        let mut params: Vec<*mut c_void> = vec![
            &cp as *const _ as *mut c_void,
            &ip as *const _ as *mut c_void,
            &op as *const _ as *mut c_void,
            &kbp as *const _ as *mut c_void,
            &ncp as *const _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut os as *mut _ as *mut c_void,
            &mut co as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];
        let blob_builder = || {
            let mut b = hip_bridge::KernargBlob::new();
            b.push_ptr(cp);
            b.push_ptr(ip);
            b.push_ptr(op);
            b.push_ptr(kbp);
            b.push_ptr(ncp);
            b.push_i32(hd);
            b.push_i32(os);
            b.push_i32(co);
            b.push_f32(sc);
            b
        };
        self.launch_maybe_blob(
            "deepseek4_topk_kv_gather_f32_buf",
            [max_k as u32, 1, 1],
            [head_dim as u32, 1, 1],
            0,
            &mut params,
            blob_builder,
        )
    }
    pub fn deepseek4_topk_kv_gather_f32_buf_sharded_gfx1201(
        &mut self,
        cache_ptrs: &[usize; 4],
        topk_idx: &GpuTensor,
        out: &GpuTensor,
        k_buf: &GpuTensor,
        n_compressed_buf: &GpuTensor,
        max_k: i32,
        head_dim: i32,
        out_stride: i32,
        col_offset: i32,
        scale: f32,
        world: i32,
        block_rows: i32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert!(self.arch_caps.is_gfx1201());
        assert!(matches!(world, 3 | 4));
        let symbol = "deepseek4_topk_kv_gather_f32_buf_sharded_gfx1201";
        self.ensure_kernel(
            symbol,
            kernels::V4F_TOPK_KV_GATHER_BUF_SHARDED_GFX1201_SRC,
            symbol,
        )?;
        let cp0 = cache_ptrs[0] as *mut c_void;
        let cp1 = cache_ptrs[1] as *mut c_void;
        let cp2 = cache_ptrs[2] as *mut c_void;
        let cp3 = cache_ptrs[3] as *mut c_void;
        let ip = topk_idx.buf.as_ptr();
        let op = out.buf.as_ptr();
        let kbp = k_buf.buf.as_ptr();
        let ncp = n_compressed_buf.buf.as_ptr();
        let mut hd = head_dim;
        let mut os = out_stride;
        let mut co = col_offset;
        let mut sc = scale;
        let mut ranks = world;
        let mut block = block_rows;
        let mut params: Vec<*mut c_void> = vec![
            &cp0 as *const _ as *mut c_void,
            &cp1 as *const _ as *mut c_void,
            &cp2 as *const _ as *mut c_void,
            &cp3 as *const _ as *mut c_void,
            &ip as *const _ as *mut c_void,
            &op as *const _ as *mut c_void,
            &kbp as *const _ as *mut c_void,
            &ncp as *const _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut os as *mut _ as *mut c_void,
            &mut co as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut ranks as *mut _ as *mut c_void,
            &mut block as *mut _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            symbol,
            [max_k as u32, 1, 1],
            [head_dim as u32, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(cp0);
                b.push_ptr(cp1);
                b.push_ptr(cp2);
                b.push_ptr(cp3);
                b.push_ptr(ip);
                b.push_ptr(op);
                b.push_ptr(kbp);
                b.push_ptr(ncp);
                b.push_i32(hd);
                b.push_i32(os);
                b.push_i32(co);
                b.push_f32(sc);
                b.push_i32(ranks);
                b.push_i32(block);
                b
            },
        )
    }
    pub fn deepseek4_topk_kv_gather_identity_batched_f32(
        &mut self,
        kv_cache: &GpuTensor, // [N_compressed, head_dim] shared
        out: &GpuTensor,      // [B, head_dim, out_stride]
        k_active: i32,
        head_dim: i32,
        out_stride: i32,
        batch_size: i32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "deepseek4_topk_kv_gather_identity_batched",
            kernels::V4F_TOPK_KV_GATHER_IDENTITY_BATCHED_SRC,
            "deepseek4_topk_kv_gather_identity_batched_f32",
        )?;
        let cp = kv_cache.buf.as_ptr();
        let op = out.buf.as_ptr();
        let mut k = k_active;
        let mut hd = head_dim;
        let mut os = out_stride;
        let mut bs = batch_size;
        let mut params: Vec<*mut c_void> = vec![
            &cp as *const _ as *mut c_void,
            &op as *const _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut os as *mut _ as *mut c_void,
            &mut bs as *mut _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            "deepseek4_topk_kv_gather_identity_batched_f32",
            [k_active as u32, batch_size as u32, 1],
            [head_dim as u32, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(cp);
                b.push_ptr(op);
                b.push_i32(k);
                b.push_i32(hd);
                b.push_i32(os);
                b.push_i32(bs);
                b
            },
        )
    }
    pub fn deepseek4_topk_kv_gather_identity_batched_sharded_gfx1201(
        &mut self,
        cache_ptrs: &[usize; 4],
        out: &GpuTensor,
        k_active: i32,
        head_dim: i32,
        out_stride: i32,
        batch_size: i32,
        world: i32,
        block_rows: i32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert!(self.arch_caps.is_gfx1201());
        assert!(matches!(world, 3 | 4));
        let symbol = "deepseek4_topk_kv_gather_identity_batched_sharded_gfx1201";
        self.ensure_kernel(
            symbol,
            kernels::V4F_TOPK_KV_GATHER_IDENTITY_BATCHED_SHARDED_GFX1201_SRC,
            symbol,
        )?;
        let cp0 = cache_ptrs[0] as *mut c_void;
        let cp1 = cache_ptrs[1] as *mut c_void;
        let cp2 = cache_ptrs[2] as *mut c_void;
        let cp3 = cache_ptrs[3] as *mut c_void;
        let op = out.buf.as_ptr();
        let mut k = k_active;
        let mut hd = head_dim;
        let mut os = out_stride;
        let mut bs = batch_size;
        let mut ranks = world;
        let mut block = block_rows;
        let mut params: Vec<*mut c_void> = vec![
            &cp0 as *const _ as *mut c_void,
            &cp1 as *const _ as *mut c_void,
            &cp2 as *const _ as *mut c_void,
            &cp3 as *const _ as *mut c_void,
            &op as *const _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut os as *mut _ as *mut c_void,
            &mut bs as *mut _ as *mut c_void,
            &mut ranks as *mut _ as *mut c_void,
            &mut block as *mut _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            symbol,
            [k_active as u32, batch_size as u32, 1],
            [head_dim as u32, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(cp0);
                b.push_ptr(cp1);
                b.push_ptr(cp2);
                b.push_ptr(cp3);
                b.push_ptr(op);
                b.push_i32(k);
                b.push_i32(hd);
                b.push_i32(os);
                b.push_i32(bs);
                b.push_i32(ranks);
                b.push_i32(block);
                b
            },
        )
    }
    pub fn deepseek4_topk_kv_gather_identity_f32_buf(
        &mut self,
        kv_cache: &GpuTensor,
        out: &GpuTensor,
        k_buf: &GpuTensor,
        max_k: i32,
        head_dim: i32,
        out_stride: i32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "deepseek4_topk_kv_gather_identity_f32_buf",
            kernels::V4F_TOPK_KV_GATHER_IDENTITY_BUF_SRC,
            "deepseek4_topk_kv_gather_identity_f32_buf",
        )?;
        let cp = kv_cache.buf.as_ptr();
        let op = out.buf.as_ptr();
        let kbp = k_buf.buf.as_ptr();
        let mut hd = head_dim;
        let mut os = out_stride;
        let mut params: Vec<*mut c_void> = vec![
            &cp as *const _ as *mut c_void,
            &op as *const _ as *mut c_void,
            &kbp as *const _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut os as *mut _ as *mut c_void,
        ];
        let blob_builder = || {
            let mut b = hip_bridge::KernargBlob::new();
            b.push_ptr(cp);
            b.push_ptr(op);
            b.push_ptr(kbp);
            b.push_i32(hd);
            b.push_i32(os);
            b
        };
        self.launch_maybe_blob(
            "deepseek4_topk_kv_gather_identity_f32_buf",
            [max_k as u32, 1, 1],
            [head_dim as u32, 1, 1],
            0,
            &mut params,
            blob_builder,
        )
    }
    pub fn deepseek4_topk_kv_gather_identity_f32_buf_sharded_gfx1201(
        &mut self,
        cache_ptrs: &[usize; 4],
        out: &GpuTensor,
        k_buf: &GpuTensor,
        max_k: i32,
        head_dim: i32,
        out_stride: i32,
        world: i32,
        block_rows: i32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert!(self.arch_caps.is_gfx1201());
        assert!(matches!(world, 3 | 4));
        let symbol = "deepseek4_topk_kv_gather_identity_f32_buf_sharded_gfx1201";
        self.ensure_kernel(
            symbol,
            kernels::V4F_TOPK_KV_GATHER_IDENTITY_BUF_SHARDED_GFX1201_SRC,
            symbol,
        )?;
        let cp0 = cache_ptrs[0] as *mut c_void;
        let cp1 = cache_ptrs[1] as *mut c_void;
        let cp2 = cache_ptrs[2] as *mut c_void;
        let cp3 = cache_ptrs[3] as *mut c_void;
        let op = out.buf.as_ptr();
        let kbp = k_buf.buf.as_ptr();
        let mut hd = head_dim;
        let mut os = out_stride;
        let mut ranks = world;
        let mut block = block_rows;
        let mut params: Vec<*mut c_void> = vec![
            &cp0 as *const _ as *mut c_void,
            &cp1 as *const _ as *mut c_void,
            &cp2 as *const _ as *mut c_void,
            &cp3 as *const _ as *mut c_void,
            &op as *const _ as *mut c_void,
            &kbp as *const _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut os as *mut _ as *mut c_void,
            &mut ranks as *mut _ as *mut c_void,
            &mut block as *mut _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            symbol,
            [max_k as u32, 1, 1],
            [head_dim as u32, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(cp0);
                b.push_ptr(cp1);
                b.push_ptr(cp2);
                b.push_ptr(cp3);
                b.push_ptr(op);
                b.push_ptr(kbp);
                b.push_i32(hd);
                b.push_i32(os);
                b.push_i32(ranks);
                b.push_i32(block);
                b
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn deepseek4_topk_kv_gather_f16_buf(
        &mut self,
        cache: &GpuTensor,
        topk_idx: &GpuTensor,
        out: &GpuTensor,
        k_buf: &GpuTensor,
        n_compressed_buf: &GpuTensor,
        max_k: i32,
        head_dim: i32,
        out_stride: i32,
        col_offset: i32,
        scale: f32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert!(self.arch_caps.supports_ds4_f16_compressor_cache());
        assert_eq!(cache.dtype, DType::F16);
        let symbol = "deepseek4_topk_kv_gather_f16_buf";
        self.ensure_kernel(symbol, kernels::DEEPSEEK4_COMPRESSOR_CACHE_F16_SRC, symbol)?;
        let cp = cache.buf.as_ptr();
        let ip = topk_idx.buf.as_ptr();
        let op = out.buf.as_ptr();
        let kbp = k_buf.buf.as_ptr();
        let ncp = n_compressed_buf.buf.as_ptr();
        let mut hd = head_dim;
        let mut os = out_stride;
        let mut co = col_offset;
        let mut sc = scale;
        let mut params: Vec<*mut c_void> = vec![
            &cp as *const _ as *mut c_void,
            &ip as *const _ as *mut c_void,
            &op as *const _ as *mut c_void,
            &kbp as *const _ as *mut c_void,
            &ncp as *const _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut os as *mut _ as *mut c_void,
            &mut co as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            symbol,
            [max_k as u32, 1, 1],
            [head_dim as u32, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(cp);
                b.push_ptr(ip);
                b.push_ptr(op);
                b.push_ptr(kbp);
                b.push_ptr(ncp);
                b.push_i32(hd);
                b.push_i32(os);
                b.push_i32(co);
                b.push_f32(sc);
                b
            },
        )
    }

    pub fn deepseek4_topk_kv_gather_identity_f16_buf(
        &mut self,
        cache: &GpuTensor,
        out: &GpuTensor,
        k_buf: &GpuTensor,
        max_k: i32,
        head_dim: i32,
        out_stride: i32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert!(self.arch_caps.supports_ds4_f16_compressor_cache());
        assert_eq!(cache.dtype, DType::F16);
        let symbol = "deepseek4_topk_kv_gather_identity_f16_buf";
        self.ensure_kernel(symbol, kernels::DEEPSEEK4_COMPRESSOR_CACHE_F16_SRC, symbol)?;
        let cp = cache.buf.as_ptr();
        let op = out.buf.as_ptr();
        let kbp = k_buf.buf.as_ptr();
        let mut hd = head_dim;
        let mut os = out_stride;
        let mut params: Vec<*mut c_void> = vec![
            &cp as *const _ as *mut c_void,
            &op as *const _ as *mut c_void,
            &kbp as *const _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut os as *mut _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            symbol,
            [max_k as u32, 1, 1],
            [head_dim as u32, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(cp);
                b.push_ptr(op);
                b.push_ptr(kbp);
                b.push_i32(hd);
                b.push_i32(os);
                b
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn deepseek4_topk_kv_gather_batched_tiled_f16(
        &mut self,
        cache: &GpuTensor,
        topk_idx: &GpuTensor,
        out: &GpuTensor,
        k_active: i32,
        head_dim: i32,
        n_compressed: i32,
        out_stride: i32,
        col_offset: i32,
        scale: f32,
        batch_size: i32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert!(self.arch_caps.supports_ds4_f16_compressor_cache());
        assert_eq!(cache.dtype, DType::F16);
        let symbol = "deepseek4_topk_kv_gather_batched_tiled_f16";
        self.ensure_kernel(symbol, kernels::DEEPSEEK4_COMPRESSOR_CACHE_F16_SRC, symbol)?;
        let cp = cache.buf.as_ptr();
        let ip = topk_idx.buf.as_ptr();
        let op = out.buf.as_ptr();
        let mut k = k_active;
        let mut hd = head_dim;
        let mut nc = n_compressed;
        let mut os = out_stride;
        let mut co = col_offset;
        let mut sc = scale;
        let mut bs = batch_size;
        let mut params: Vec<*mut c_void> = vec![
            &cp as *const _ as *mut c_void,
            &ip as *const _ as *mut c_void,
            &op as *const _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut nc as *mut _ as *mut c_void,
            &mut os as *mut _ as *mut c_void,
            &mut co as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut bs as *mut _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            symbol,
            [
                (k_active as u32).div_ceil(32),
                (head_dim as u32).div_ceil(32),
                batch_size as u32,
            ],
            [256, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(cp);
                b.push_ptr(ip);
                b.push_ptr(op);
                b.push_i32(k);
                b.push_i32(hd);
                b.push_i32(nc);
                b.push_i32(os);
                b.push_i32(co);
                b.push_f32(sc);
                b.push_i32(bs);
                b
            },
        )
    }

    pub fn deepseek4_topk_kv_gather_identity_batched_f16(
        &mut self,
        cache: &GpuTensor,
        out: &GpuTensor,
        k_active: i32,
        head_dim: i32,
        out_stride: i32,
        batch_size: i32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert!(self.arch_caps.supports_ds4_f16_compressor_cache());
        assert_eq!(cache.dtype, DType::F16);
        let symbol = "deepseek4_topk_kv_gather_identity_batched_f16";
        self.ensure_kernel(symbol, kernels::DEEPSEEK4_COMPRESSOR_CACHE_F16_SRC, symbol)?;
        let cp = cache.buf.as_ptr();
        let op = out.buf.as_ptr();
        let mut k = k_active;
        let mut hd = head_dim;
        let mut os = out_stride;
        let mut bs = batch_size;
        let mut params: Vec<*mut c_void> = vec![
            &cp as *const _ as *mut c_void,
            &op as *const _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut os as *mut _ as *mut c_void,
            &mut bs as *mut _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            symbol,
            [k_active as u32, batch_size as u32, 1],
            [head_dim as u32, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(cp);
                b.push_ptr(op);
                b.push_i32(k);
                b.push_i32(hd);
                b.push_i32(os);
                b.push_i32(bs);
                b
            },
        )
    }
    /// Qwen4's fixed 512-way/top-10 GPU router.  The incumbent k=8 routers
    /// remain separate symbols and launchers.  `round_logits` (the BF16 recipe)
    /// reads the logits through [`Gpu::bf16_round_trip_f32`]'s rounding (the
    /// buffer is unchanged) and stores the weights through it too.
    ///
    /// Fail-closed: a row with any NaN or +/-Inf logit (after the optional
    /// rounding) gets expert id `-1` and weight `0` in all ten slots and is
    /// recorded as (`layer`, `row_base` + its row in this launch) in the
    /// device fault word ([`crate::router_fault`]); the host reports it at the
    /// next readback check ([`Gpu::take_device_wait_error`]). `layer` is the
    /// sealed call's layer index and `row_base` the global row of this launch's
    /// row 0 (the prefill chunk offset; 0 for decode). Finite rows are bitwise
    /// what they were before.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_router_softmax_top10_f32(
        &mut self,
        logits: &GpuTensor,
        topk_idx: &GpuTensor,
        topk_w: &GpuTensor,
        tokens: usize,
        normalize_topk_prob: bool,
        round_logits: bool,
        layer: usize,
        row_base: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        // `HIPFIRE_QWEN4_ROUTER_FAST` (exact gfx1151 / gfx1201): eager batched calls take
        // the wave-per-token kernel, bytewise the same outputs; decode (one
        // token), recording and graph capture keep the incumbent symbol.
        let fast = self.route_rows(tokens) > 1
            && self.flags.qwen4_router_fast_enabled()
            && !self.replay.blocks_eager_verify_routes()
            && !self.graphs.capture_mode;
        let func: &str = if fast {
            "moe_router_softmax_top10_f32_fast"
        } else {
            "moe_router_softmax_top10_f32"
        };
        let src = if fast {
            kernels::MOE_ROUTER_SOFTMAX_TOP10_F32_FAST_SRC
        } else {
            kernels::MOE_ROUTER_SOFTMAX_TOP10_F32_SRC
        };
        self.ensure_kernel(func, src, func)?;
        let lp = logits.buf.as_ptr();
        let ip = topk_idx.buf.as_ptr();
        let wp = topk_w.buf.as_ptr();
        let ne = 512i32;
        let kt = 10i32;
        let norm = i32::from(normalize_topk_prob);
        let round = i32::from(round_logits);
        let token_count = tokens as i32;
        // A non-finite row fails closed (ids -1, weights 0) and records
        // (`layer`, `row_base` + row) in the Gpu-lifetime fault word.
        let fault = self.router_fault_ptr();
        let layer_arg = layer as i32;
        let row_base_arg = row_base as i32;
        let mut params: Vec<*mut c_void> = vec![
            &lp as *const _ as *mut c_void,
            &ip as *const _ as *mut c_void,
            &wp as *const _ as *mut c_void,
            &ne as *const _ as *mut c_void,
            &kt as *const _ as *mut c_void,
            &norm as *const _ as *mut c_void,
            &round as *const _ as *mut c_void,
        ];
        if fast {
            params.push(&token_count as *const _ as *mut c_void);
        }
        params.push(&fault as *const _ as *mut c_void);
        params.push(&layer_arg as *const _ as *mut c_void);
        params.push(&row_base_arg as *const _ as *mut c_void);
        let bytes = (tokens * 512 + tokens * 10 * 2) * 4;
        let timer = crate::profile::begin_timer(&self.hip, "elementwise", func, bytes);
        let grid = if fast { tokens.div_ceil(8) } else { tokens } as u32;
        let result =
            self.launch_maybe_blob(func, [grid, 1, 1], [256, 1, 1], 0, &mut params, || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(lp);
                b.push_ptr(ip);
                b.push_ptr(wp);
                b.push_i32(ne);
                b.push_i32(kt);
                b.push_i32(norm);
                b.push_i32(round);
                if fast {
                    b.push_i32(token_count);
                }
                b.push_ptr(fault as *const c_void);
                b.push_i32(layer_arg);
                b.push_i32(row_base_arg);
                b
            });
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Fixed E512/top10 route with a load-owned 512-byte membership mask.
    /// `keep` must remain device-readable until this stream finishes.
    ///
    /// Same fail-closed fault ABI as [`Gpu::moe_router_softmax_top10_f32`]
    /// (`layer`, `row_base`, ids `-1` / weights `0`, the [`crate::router_fault`]
    /// word), except that excluded experts' logits are never read: they may be
    /// anything, including NaN/Inf, without faulting the row. A NaN or +/-Inf
    /// logit of a *kept* expert (after the optional rounding), or a failed
    /// softmax denominator, faults the row. Rows with finite kept logits are
    /// bitwise what they were before the fault ABI.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_router_softmax_top10_masked_f32(
        &mut self,
        logits: &GpuTensor,
        topk_idx: &GpuTensor,
        topk_w: &GpuTensor,
        tokens: usize,
        normalize_topk_prob: bool,
        keep: usize,
        round_logits: bool,
        layer: usize,
        row_base: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        // The kernel is fixed E512/top-10 and reads only the first 512 mask bytes.
        require_span(
            logits,
            &[tokens, 512, 4],
            "moe_router_softmax_top10_masked_f32 logits",
        )?;
        require_span(
            topk_idx,
            &[tokens, 10, 4],
            "moe_router_softmax_top10_masked_f32 ids",
        )?;
        require_span(
            topk_w,
            &[tokens, 10, 4],
            "moe_router_softmax_top10_masked_f32 weights",
        )?;
        if keep == 0 {
            return Err(hip_bridge::HipError::new(
                0,
                "moe_router_softmax_top10_masked_f32: null keep mask",
            ));
        }
        let func = "moe_router_softmax_top10_masked_f32";
        self.ensure_kernel(func, kernels::MOE_ROUTER_SOFTMAX_TOP10_MASKED_F32_SRC, func)?;
        let lp = logits.buf.as_ptr();
        let ip = topk_idx.buf.as_ptr();
        let wp = topk_w.buf.as_ptr();
        let kp = keep as *mut c_void;
        let round = i32::from(round_logits);
        let ne = 512i32;
        let kt = 10i32;
        let norm = i32::from(normalize_topk_prob);
        let fault = self.router_fault_ptr();
        let layer_arg = layer as i32;
        let row_base_arg = row_base as i32;
        let mut params = [
            &lp as *const _ as *mut c_void,
            &ip as *const _ as *mut c_void,
            &wp as *const _ as *mut c_void,
            &ne as *const _ as *mut c_void,
            &kt as *const _ as *mut c_void,
            &norm as *const _ as *mut c_void,
            &round as *const _ as *mut c_void,
            &kp as *const _ as *mut c_void,
            &fault as *const _ as *mut c_void,
            &layer_arg as *const _ as *mut c_void,
            &row_base_arg as *const _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            func,
            [tokens as u32, 1, 1],
            [256, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(lp);
                b.push_ptr(ip);
                b.push_ptr(wp);
                b.push_i32(ne);
                b.push_i32(kt);
                b.push_i32(norm);
                b.push_i32(round);
                b.push_ptr(kp);
                b.push_ptr(fault as *const c_void);
                b.push_i32(layer_arg);
                b.push_i32(row_base_arg);
                b
            },
        )
    }

    /// Qwen4 indexed combine.  `expert_outputs` stays unweighted until this
    /// source-ordered fixed-ten reduction.  The source implementation visits
    /// the selected experts in ascending expert-index order, while preserving
    /// each route slot's weight.
    pub fn moe_down_combine_top10_batched(
        &mut self,
        expert_outputs: &GpuTensor,
        topk_indices: &GpuTensor,
        topk_weights: &GpuTensor,
        residual: &GpuTensor,
        hidden: usize,
        tokens: usize,
        n_experts: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        require_span(
            expert_outputs,
            &[tokens, 10, hidden, 4],
            "moe_down_combine_top10_batched expert outputs",
        )?;
        const FUNC: &str = "moe_down_combine_top10_batched";
        self.ensure_kernel(FUNC, kernels::MOE_DOWN_COMBINE_TOP10_BATCHED_SRC, FUNC)?;
        let ep = expert_outputs.buf.as_ptr();
        let ip = topk_indices.buf.as_ptr();
        let wp = topk_weights.buf.as_ptr();
        let rp = residual.buf.as_ptr();
        let hv = hidden as i32;
        let tv = tokens as i32;
        let nx = n_experts as i32;
        let mut params = [
            &ep as *const _ as *mut c_void,
            &ip as *const _ as *mut c_void,
            &wp as *const _ as *mut c_void,
            &rp as *const _ as *mut c_void,
            &hv as *const _ as *mut c_void,
            &tv as *const _ as *mut c_void,
            &nx as *const _ as *mut c_void,
        ];
        // 64 threads: a decode row spreads over 40 CUs instead of 10.
        let block = 64u32;
        let grid_x = (hidden as u32).div_ceil(block);
        let bytes = (tokens * 10 * hidden + 2 * tokens * 10 + 2 * tokens * hidden) * 4;
        let timer = crate::profile::begin_timer(&self.hip, "elementwise", FUNC, bytes);
        let result = self.launch_maybe_blob(
            FUNC,
            [grid_x, tokens as u32, 1],
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(ep);
                b.push_ptr(ip);
                b.push_ptr(wp);
                b.push_ptr(rp);
                b.push_i32(hv);
                b.push_i32(tv);
                b.push_i32(nx);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// `moe_down_combine_top10_batched` with a fixed reduction partition: a
    /// live slot whose expert `e % ranks != rank` contributes +0.0 in place
    /// (its weight keeps its position; the zero term still folds in order).
    /// `expert_outputs` is only read.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_down_combine_top10_batched_partitioned(
        &mut self,
        expert_outputs: &GpuTensor,
        topk_indices: &GpuTensor,
        topk_weights: &GpuTensor,
        residual: &GpuTensor,
        hidden: usize,
        tokens: usize,
        n_experts: usize,
        rank: usize,
        ranks: usize,
    ) -> HipResult<()> {
        const FUNC: &str = "moe_down_combine_top10_batched_partitioned";
        if ranks == 0 || ranks > 4 || rank >= ranks {
            return Err(hip_bridge::HipError::new(
                0,
                &format!(
                    "{FUNC}: need 1 <= ranks <= 4 and rank < ranks (rank={rank} ranks={ranks})"
                ),
            ));
        }
        self.bind_thread()?;
        require_span(
            expert_outputs,
            &[tokens, 10, hidden, 4],
            "moe_down_combine_top10_batched_partitioned expert outputs",
        )?;
        self.ensure_kernel(
            FUNC,
            kernels::MOE_DOWN_COMBINE_TOP10_BATCHED_PARTITIONED_SRC,
            FUNC,
        )?;
        let ep = expert_outputs.buf.as_ptr();
        let ip = topk_indices.buf.as_ptr();
        let wp = topk_weights.buf.as_ptr();
        let rp = residual.buf.as_ptr();
        let hv = hidden as i32;
        let tv = tokens as i32;
        let nx = n_experts as i32;
        let rk = rank as i32;
        let rs = ranks as i32;
        let mut params = [
            &ep as *const _ as *mut c_void,
            &ip as *const _ as *mut c_void,
            &wp as *const _ as *mut c_void,
            &rp as *const _ as *mut c_void,
            &hv as *const _ as *mut c_void,
            &tv as *const _ as *mut c_void,
            &nx as *const _ as *mut c_void,
            &rk as *const _ as *mut c_void,
            &rs as *const _ as *mut c_void,
        ];
        let block = 64u32;
        let grid_x = (hidden as u32).div_ceil(block);
        let bytes = (tokens * 10 * hidden + 2 * tokens * 10 + 2 * tokens * hidden) * 4;
        let timer = crate::profile::begin_timer(&self.hip, "elementwise", FUNC, bytes);
        let result = self.launch_maybe_blob(
            FUNC,
            [grid_x, tokens as u32, 1],
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(ep);
                b.push_ptr(ip);
                b.push_ptr(wp);
                b.push_ptr(rp);
                b.push_i32(hv);
                b.push_i32(tv);
                b.push_i32(nx);
                b.push_i32(rk);
                b.push_i32(rs);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Qwen4 grouped combine.  `inverse_perm` is the sealed flat-to-grouped
    /// map and invalid rows are ignored by the bounds-safe kernel.  The
    /// top-k expert IDs are consumed to reproduce indexed BF16 expert order.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_down_combine_grouped_top10(
        &mut self,
        grouped_down: &GpuTensor,
        inverse_perm: &GpuTensor,
        topk_indices: &GpuTensor,
        topk_weights: &GpuTensor,
        residual: &GpuTensor,
        hidden: usize,
        grouped_rows: usize,
        tokens: usize,
        n_experts: usize,
    ) -> HipResult<()> {
        self.moe_down_combine_grouped_top10_impl(
            grouped_down,
            inverse_perm,
            topk_indices,
            topk_weights,
            residual,
            hidden,
            grouped_rows,
            tokens,
            n_experts,
        )
    }

    /// [`Gpu::moe_down_combine_grouped_top10`] reading the grouped rows as BF16 bits (written by a
    /// `*_bf16out` MoE GEMM).  The per-token rank order is resolved once into `order`
    /// (scratch of at least `tokens * 10 * 8` bytes) before the combine reads it.
    /// With `initial_zero` the combine starts from +0.0 instead of `residual`'s
    /// contents (bitwise the same as zero-filling `residual`'s `tokens * hidden`
    /// elements first).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_down_combine_grouped_top10_bf16in(
        &mut self,
        grouped_down: &GpuTensor,
        inverse_perm: &GpuTensor,
        topk_indices: &GpuTensor,
        topk_weights: &GpuTensor,
        residual: &GpuTensor,
        order: &GpuTensor,
        hidden: usize,
        grouped_rows: usize,
        tokens: usize,
        initial_zero: bool,
        n_experts: usize,
    ) -> HipResult<()> {
        self.moe_down_combine_grouped_top10_bf16in_owned(
            grouped_down,
            inverse_perm,
            topk_indices,
            topk_weights,
            residual,
            order,
            hidden,
            grouped_rows,
            tokens,
            initial_zero,
            n_experts,
            None,
        )
    }

    /// [`Gpu::moe_down_combine_grouped_top10_bf16in`] whose rank order is owner-masked
    /// ([`Gpu::moe_combine_order_top10_owned`]) when `owners` is given: the foreign
    /// experts' grouped rows are never read, each such rank adds a +0 BF16 row with its
    /// own weight and rounding in the ten-term order.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_down_combine_grouped_top10_bf16in_owned(
        &mut self,
        grouped_down: &GpuTensor,
        inverse_perm: &GpuTensor,
        topk_indices: &GpuTensor,
        topk_weights: &GpuTensor,
        residual: &GpuTensor,
        order: &GpuTensor,
        hidden: usize,
        grouped_rows: usize,
        tokens: usize,
        initial_zero: bool,
        n_experts: usize,
        owners: Option<crate::hc_row_fold::CombineOwners<'_>>,
    ) -> HipResult<()> {
        self.bind_thread()?;
        if hidden % 8 != 0 || order.buf.size() < tokens * 10 * 8 {
            return Err(hip_bridge::HipError::new(
                0,
                "moe_down_combine_grouped_top10_bf16in: hidden % 8 != 0 or order scratch too small",
            ));
        }
        require_span(
            grouped_down,
            &[grouped_rows, hidden, 2],
            "moe_down_combine_grouped_top10_bf16in grouped rows",
        )?;
        require_span(
            inverse_perm,
            &[tokens, 10, 4],
            "moe_down_combine_grouped_top10_bf16in inverse permutation",
        )?;
        require_span(
            residual,
            &[tokens, hidden, 4],
            "moe_down_combine_grouped_top10_bf16in target",
        )?;
        const MODULE: &str = "moe_down_combine_grouped_top10";
        // H8a (`HIPFIRE_QWEN4_MOE_COMBINE_ZINIT`): `residual` is written, not
        // accumulated into; the caller then owes no preceding zero fill.
        let combine: &'static str = if initial_zero {
            "moe_down_combine_grouped_top10_bf16in_zinit"
        } else {
            "moe_down_combine_grouped_top10_bf16in"
        };
        self.ensure_kernel(MODULE, kernels::MOE_DOWN_COMBINE_GROUPED_TOP10_SRC, combine)?;
        self.moe_combine_order_top10_owned(
            inverse_perm,
            topk_indices,
            topk_weights,
            order,
            grouped_rows,
            tokens,
            n_experts,
            owners,
        )?;
        let gp = grouped_down.buf.as_ptr();
        let rp = residual.buf.as_ptr();
        let op = order.buf.as_ptr();
        let hv = hidden as i32;
        let tv = tokens as i32;
        let mut params = [
            &gp as *const _ as *mut c_void,
            &op as *const _ as *mut c_void,
            &rp as *const _ as *mut c_void,
            &hv as *const _ as *mut c_void,
            &tv as *const _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            combine,
            [(hidden as u32 / 8).div_ceil(64), tokens as u32, 1],
            [64, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(gp);
                b.push_ptr(op);
                b.push_ptr(rp);
                b.push_i32(hv);
                b.push_i32(tv);
                b
            },
        )
    }

    /// [`Gpu::moe_down_combine_grouped_top10_bf16in_owned`] as ONE launch
    /// (`HIPFIRE_QWEN4_MOE_COMBINE_INLINE_ORDER`): the owner-masked rank order is resolved
    /// inside the combine (`moe_down_combine_grouped_top10_bf16in_ordered[_zinit]`), so no
    /// `order` scratch is written or read. Bytewise the two-launch `_owned` pair: the same ten
    /// route ranks in ascending expert id, a foreign expert's rank keeps its place and BF16
    /// weight but adds a +0 row (its grouped row is never read), the same multiply / add /
    /// BF16 rounding per column.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_down_combine_grouped_top10_bf16in_ordered(
        &mut self,
        grouped_down: &GpuTensor,
        inverse_perm: &GpuTensor,
        topk_indices: &GpuTensor,
        topk_weights: &GpuTensor,
        residual: &GpuTensor,
        hidden: usize,
        grouped_rows: usize,
        tokens: usize,
        initial_zero: bool,
        n_experts: usize,
        owners: crate::hc_row_fold::CombineOwners<'_>,
    ) -> HipResult<()> {
        self.bind_thread()?;
        if hidden % 8 != 0
            || owners.table.buf.size() < n_experts * 4
            || owners.rank > i32::MAX as usize
            || n_experts >= i32::MAX as usize
        {
            return Err(hip_bridge::HipError::new(
                0,
                "moe_down_combine_grouped_top10_bf16in_ordered: hidden % 8 != 0, owner table holds fewer than n_experts i32 or rank exceeds i32",
            ));
        }
        require_span(
            grouped_down,
            &[grouped_rows, hidden, 2],
            "moe_down_combine_grouped_top10_bf16in_ordered grouped rows",
        )?;
        require_span(
            inverse_perm,
            &[tokens, 10, 4],
            "moe_down_combine_grouped_top10_bf16in_ordered inverse permutation",
        )?;
        require_span(
            topk_indices,
            &[tokens, 10, 4],
            "moe_down_combine_grouped_top10_bf16in_ordered expert ids",
        )?;
        require_span(
            topk_weights,
            &[tokens, 10, 4],
            "moe_down_combine_grouped_top10_bf16in_ordered weights",
        )?;
        require_span(
            residual,
            &[tokens, hidden, 4],
            "moe_down_combine_grouped_top10_bf16in_ordered target",
        )?;
        let combine: &'static str = if initial_zero {
            "moe_down_combine_grouped_top10_bf16in_ordered_zinit"
        } else {
            "moe_down_combine_grouped_top10_bf16in_ordered"
        };
        self.ensure_kernel(
            "moe_combine_ordered",
            kernels::MOE_COMBINE_ORDERED_SRC,
            combine,
        )?;
        let gp = grouped_down.buf.as_ptr();
        let ip = inverse_perm.buf.as_ptr();
        let tp = topk_indices.buf.as_ptr();
        let wp = topk_weights.buf.as_ptr();
        let rp = residual.buf.as_ptr();
        let owner = owners.table.buf.as_ptr();
        let hv = hidden as i32;
        let gr = grouped_rows as i32;
        let tv = tokens as i32;
        let nx = n_experts as i32;
        let rank = owners.rank as i32;
        let mut params = [
            &gp as *const _ as *mut c_void,
            &ip as *const _ as *mut c_void,
            &tp as *const _ as *mut c_void,
            &wp as *const _ as *mut c_void,
            &rp as *const _ as *mut c_void,
            &owner as *const _ as *mut c_void,
            &hv as *const _ as *mut c_void,
            &gr as *const _ as *mut c_void,
            &tv as *const _ as *mut c_void,
            &nx as *const _ as *mut c_void,
            &rank as *const _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            combine,
            [(hidden as u32 / 8).div_ceil(64), tokens as u32, 1],
            [64, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(gp);
                b.push_ptr(ip);
                b.push_ptr(tp);
                b.push_ptr(wp);
                b.push_ptr(rp);
                b.push_ptr(owner);
                b.push_i32(hv);
                b.push_i32(gr);
                b.push_i32(tv);
                b.push_i32(nx);
                b.push_i32(rank);
                b
            },
        )
    }

    fn moe_down_combine_grouped_top10_impl(
        &mut self,
        grouped_down: &GpuTensor,
        inverse_perm: &GpuTensor,
        topk_indices: &GpuTensor,
        topk_weights: &GpuTensor,
        residual: &GpuTensor,
        hidden: usize,
        grouped_rows: usize,
        tokens: usize,
        n_experts: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        require_span(
            grouped_down,
            &[grouped_rows, hidden, 4],
            "moe_down_combine_grouped_top10 grouped rows",
        )?;
        require_span(
            inverse_perm,
            &[tokens, 10, 4],
            "moe_down_combine_grouped_top10 inverse permutation",
        )?;
        const FUNC: &str = "moe_down_combine_grouped_top10";
        self.ensure_kernel(FUNC, kernels::MOE_DOWN_COMBINE_GROUPED_TOP10_SRC, FUNC)?;
        let gp = grouped_down.buf.as_ptr();
        let ip = inverse_perm.buf.as_ptr();
        let tp = topk_indices.buf.as_ptr();
        let wp = topk_weights.buf.as_ptr();
        let rp = residual.buf.as_ptr();
        let hv = hidden as i32;
        let gr = grouped_rows as i32;
        let tv = tokens as i32;
        let nx = n_experts as i32;
        let mut params = [
            &gp as *const _ as *mut c_void,
            &ip as *const _ as *mut c_void,
            &tp as *const _ as *mut c_void,
            &wp as *const _ as *mut c_void,
            &rp as *const _ as *mut c_void,
            &hv as *const _ as *mut c_void,
            &gr as *const _ as *mut c_void,
            &tv as *const _ as *mut c_void,
            &nx as *const _ as *mut c_void,
        ];
        let (block, grid_x) = (256u32, (hidden as u32).div_ceil(256));
        let bytes = (grouped_rows * hidden + 3 * tokens * 10 + 2 * tokens * hidden) * 4;
        let timer = crate::profile::begin_timer(&self.hip, "elementwise", FUNC, bytes);
        let result = self.launch_maybe_blob(
            FUNC,
            [grid_x, tokens as u32, 1],
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(gp);
                b.push_ptr(ip);
                b.push_ptr(tp);
                b.push_ptr(wp);
                b.push_ptr(rp);
                b.push_i32(hv);
                b.push_i32(gr);
                b.push_i32(tv);
                b.push_i32(nx);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Qwen4's independent top-10 scatter entry.  The implementation shares
    /// the proven single-CTA body through a new symbol; no k=8 launch is
    /// widened.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_scatter_fused_top10(
        &mut self,
        topk_indices: &GpuTensor,
        expert_token_counts: &GpuTensor,
        expert_offsets: &GpuTensor,
        sorted_slot_index: &GpuTensor,
        expert_tile_ids: &GpuTensor,
        inverse_perm: &GpuTensor,
        total_slots: usize,
        num_experts: usize,
        grouped_rows: usize,
        block_m: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        // `HIPFIRE_QWEN4_MOE_SCATTER_SCAN=0` (exact gfx1201): the serial thread-0
        // prefix walk symbol of the same module; the default symbol scans
        // block-wide (bytewise the same counts, offsets, tile ids, sorted slots
        // and inverse).
        let func: &str = if self.flags.qwen4_moe_scatter_serial_walk() {
            "moe_scatter_fused_top10_serial"
        } else {
            "moe_scatter_fused_top10"
        };
        self.ensure_kernel(
            "moe_scatter_fused_top10",
            kernels::MOE_SCATTER_FUSED_TOP10_SRC,
            func,
        )?;
        let ip = topk_indices.buf.as_ptr();
        let cp = expert_token_counts.buf.as_ptr();
        let op = expert_offsets.buf.as_ptr();
        let sp = sorted_slot_index.buf.as_ptr();
        let tp = expert_tile_ids.buf.as_ptr();
        let invp = inverse_perm.buf.as_ptr();
        let ts = total_slots as i32;
        let ne = num_experts as i32;
        let gr = grouped_rows as i32;
        let bm = block_m as i32;
        let mut params = [
            &ip as *const _ as *mut c_void,
            &cp as *const _ as *mut c_void,
            &op as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &tp as *const _ as *mut c_void,
            &invp as *const _ as *mut c_void,
            &ts as *const _ as *mut c_void,
            &ne as *const _ as *mut c_void,
            &gr as *const _ as *mut c_void,
            &bm as *const _ as *mut c_void,
        ];
        let lds_bytes = (num_experts * 4) as u32;
        let bytes = (total_slots + 2 * num_experts + 2 * total_slots + num_experts) * 4;
        let timer = crate::profile::begin_timer(&self.hip, "elementwise", func, bytes);
        let result =
            self.launch_maybe_blob(func, [1, 1, 1], [256, 1, 1], lds_bytes, &mut params, || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(ip);
                b.push_ptr(cp);
                b.push_ptr(op);
                b.push_ptr(sp);
                b.push_ptr(tp);
                b.push_ptr(invp);
                b.push_i32(ts);
                b.push_i32(ne);
                b.push_i32(gr);
                b.push_i32(bm);
                b
            });
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// The fused route + scatter launch ([`Gpu::moe_route_scatter_top10_f32`]) is admitted for
    /// this call: exact gfx1201, the block-wide-scan scatter (not the `HIPFIRE_QWEN4_MOE_SCATTER_SCAN=0`
    /// serial walk), eager launch (not recording a replay, not capturing a graph), 1..=8 rows (one router
    /// workgroup) and the fixed E512/top-10 grammar. Pure: reads flags and device state only.
    pub fn moe_route_scatter_top10_admitted(
        &self,
        tokens: usize,
        n_experts: usize,
        k_top: usize,
    ) -> bool {
        self.arch_caps.is_gfx1201()
            && !self.flags.qwen4_moe_scatter_serial_walk()
            && !self.replay.is_recording()
            && !self.graphs.capture_mode
            && (1..=8).contains(&tokens)
            && n_experts == 512
            && k_top == 10
    }

    /// Qwen4's E512/top-10 router and grouped scatter as ONE launch (single CTA of 256
    /// threads: wave `w` routes token `w`, a workgroup barrier, then the scatter body over the
    /// `tokens * 10` slots). Outputs are byte for byte those of
    /// [`Gpu::moe_router_softmax_top10_f32`] followed by [`Gpu::moe_scatter_fused_top10`]
    /// (`topk_idx`, `topk_w`, the five scatter tables, the router fault word); the router arm
    /// is `moe_router_softmax_top10_f32_fast`'s. Returns `Ok(false)` and launches nothing when
    /// [`Gpu::moe_route_scatter_top10_admitted`] is false: the caller runs the two-launch chain.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_route_scatter_top10_f32(
        &mut self,
        logits: &GpuTensor,
        topk_idx: &GpuTensor,
        topk_w: &GpuTensor,
        tokens: usize,
        normalize_topk_prob: bool,
        round_logits: bool,
        layer: usize,
        row_base: usize,
        expert_token_counts: &GpuTensor,
        expert_offsets: &GpuTensor,
        sorted_slot_index: &GpuTensor,
        expert_tile_ids: &GpuTensor,
        inverse_perm: &GpuTensor,
        n_experts: usize,
        k_top: usize,
        grouped_rows: usize,
        block_m: usize,
    ) -> HipResult<bool> {
        if !self.moe_route_scatter_top10_admitted(tokens, n_experts, k_top) {
            return Ok(false);
        }
        self.bind_thread()?;
        let func = "moe_route_scatter_top10_f32";
        self.ensure_kernel(func, kernels::MOE_ROUTE_SCATTER_TOP10_F32_SRC, func)?;
        let lp = logits.buf.as_ptr();
        let ip = topk_idx.buf.as_ptr();
        let wp = topk_w.buf.as_ptr();
        let norm = i32::from(normalize_topk_prob);
        let round = i32::from(round_logits);
        let token_count = tokens as i32;
        // Same fault word and (layer, row_base) stamping as the router launcher.
        let fault = self.router_fault_ptr();
        let layer_arg = layer as i32;
        let row_base_arg = row_base as i32;
        let cp = expert_token_counts.buf.as_ptr();
        let op = expert_offsets.buf.as_ptr();
        let sp = sorted_slot_index.buf.as_ptr();
        let tp = expert_tile_ids.buf.as_ptr();
        let invp = inverse_perm.buf.as_ptr();
        let gr = grouped_rows as i32;
        let bm = block_m as i32;
        let mut params: Vec<*mut c_void> = vec![
            &lp as *const _ as *mut c_void,
            &ip as *const _ as *mut c_void,
            &wp as *const _ as *mut c_void,
            &norm as *const _ as *mut c_void,
            &round as *const _ as *mut c_void,
            &token_count as *const _ as *mut c_void,
            &fault as *const _ as *mut c_void,
            &layer_arg as *const _ as *mut c_void,
            &row_base_arg as *const _ as *mut c_void,
            &cp as *const _ as *mut c_void,
            &op as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &tp as *const _ as *mut c_void,
            &invp as *const _ as *mut c_void,
            &gr as *const _ as *mut c_void,
            &bm as *const _ as *mut c_void,
        ];
        // Scatter's dynamic histogram LDS (512 ints); the router rows are static LDS.
        let lds_bytes = (n_experts * 4) as u32;
        let bytes = (tokens * 512
            + tokens * 10 * 2
            + tokens * 10
            + 2 * n_experts
            + 2 * tokens * 10
            + n_experts)
            * 4;
        let timer = crate::profile::begin_timer(&self.hip, "elementwise", func, bytes);
        let result =
            self.launch_maybe_blob(func, [1, 1, 1], [256, 1, 1], lds_bytes, &mut params, || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(lp);
                b.push_ptr(ip);
                b.push_ptr(wp);
                b.push_i32(norm);
                b.push_i32(round);
                b.push_i32(token_count);
                b.push_ptr(fault as *const c_void);
                b.push_i32(layer_arg);
                b.push_i32(row_base_arg);
                b.push_ptr(cp);
                b.push_ptr(op);
                b.push_ptr(sp);
                b.push_ptr(tp);
                b.push_ptr(invp);
                b.push_i32(gr);
                b.push_i32(bm);
                b
            });
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result.map(|()| true)
    }

    /// The fused E256/top-8 router + scatter launch ([`Gpu::moe_route_scatter_k8_wave`]) is admitted for
    /// this call: exact gfx1201, the block-wide-scan scatter (not the `HIPFIRE_QWEN4_MOE_SCATTER_SCAN=0`
    /// serial walk), 1..=8 rows (one router workgroup), the fixed E256/top-8 grammar and a scatter that
    /// the single-workgroup kernel would take (not the stable multi-launch one). The launch has no
    /// cross-workgroup state, so it records and replays like any single-CTA kernel. Pure: reads flags
    /// and device state only.
    pub fn moe_route_scatter_k8_admitted(
        &self,
        rows: usize,
        n_experts: usize,
        k_top: usize,
    ) -> bool {
        self.arch_caps.is_gfx1201()
            && self.arch_caps.is_wave32()
            && !self.flags.qwen4_moe_scatter_serial_walk()
            && (1..=8).contains(&rows)
            && n_experts == 256
            && k_top == 8
            && self
                .moe_scatter_stable_groups(rows * k_top, n_experts)
                .is_none()
    }

    /// Qwen4 35B-A3B's E256/top-8 router and grouped scatter as ONE launch (single CTA of 256
    /// threads: wave `w` routes row `w`, a workgroup barrier, then the scatter body over the
    /// `rows * 8` slots). Outputs are byte for byte those of
    /// [`Gpu::moe_router_softmax_topk_k8_multirow_prefill`] followed by [`Gpu::moe_scatter_fused_k8`]
    /// (`topk_idx`, `topk_w`, the five scatter tables), the slots of one expert's bucket in ascending
    /// order. Returns `Ok(false)` and launches nothing when [`Gpu::moe_route_scatter_k8_admitted`] is
    /// false or the logits are not 16-byte aligned (the router's float4 loads): the caller runs the
    /// two-launch chain.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_route_scatter_k8_wave(
        &mut self,
        logits: &GpuTensor,
        topk_idx: &GpuTensor,
        topk_w: &GpuTensor,
        rows: usize,
        norm_topk: bool,
        expert_token_counts: &GpuTensor,
        expert_offsets: &GpuTensor,
        sorted_slot_index: &GpuTensor,
        expert_tile_ids: &GpuTensor,
        inverse_perm: &GpuTensor,
        n_experts: usize,
        k_top: usize,
        grouped_rows: usize,
        block_m: usize,
    ) -> HipResult<bool> {
        self.moe_route_scatter_k8_wave_impl(
            false,
            logits,
            topk_idx,
            topk_w,
            rows,
            norm_topk,
            expert_token_counts,
            expert_offsets,
            sorted_slot_index,
            expert_tile_ids,
            inverse_perm,
            n_experts,
            k_top,
            grouped_rows,
            block_m,
        )
    }

    /// [`Gpu::moe_route_scatter_k8_wave`] of the Qwen4 BF16 recipe
    /// (`moe_route_scatter_k8_wave_bf16rt`): the router phase rounds each logit through BF16 as it
    /// loads it and each stored top-k weight, so the launch is bitwise `bf16_round_trip_f32` over the
    /// logits rows, the plain fused launch, then `bf16_round_trip_f32` over the `rows * 8` weights.
    /// `logits` is left unrounded; the scatter tables are the plain launch's. Same admission, grid and
    /// kernarg ABI as the plain entry.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_route_scatter_k8_wave_bf16rt(
        &mut self,
        logits: &GpuTensor,
        topk_idx: &GpuTensor,
        topk_w: &GpuTensor,
        rows: usize,
        norm_topk: bool,
        expert_token_counts: &GpuTensor,
        expert_offsets: &GpuTensor,
        sorted_slot_index: &GpuTensor,
        expert_tile_ids: &GpuTensor,
        inverse_perm: &GpuTensor,
        n_experts: usize,
        k_top: usize,
        grouped_rows: usize,
        block_m: usize,
    ) -> HipResult<bool> {
        self.moe_route_scatter_k8_wave_impl(
            true,
            logits,
            topk_idx,
            topk_w,
            rows,
            norm_topk,
            expert_token_counts,
            expert_offsets,
            sorted_slot_index,
            expert_tile_ids,
            inverse_perm,
            n_experts,
            k_top,
            grouped_rows,
            block_m,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_route_scatter_k8_wave_impl(
        &mut self,
        bf16rt: bool,
        logits: &GpuTensor,
        topk_idx: &GpuTensor,
        topk_w: &GpuTensor,
        rows: usize,
        norm_topk: bool,
        expert_token_counts: &GpuTensor,
        expert_offsets: &GpuTensor,
        sorted_slot_index: &GpuTensor,
        expert_tile_ids: &GpuTensor,
        inverse_perm: &GpuTensor,
        n_experts: usize,
        k_top: usize,
        grouped_rows: usize,
        block_m: usize,
    ) -> HipResult<bool> {
        if !self.moe_route_scatter_k8_admitted(rows, n_experts, k_top)
            || !(logits.buf.as_ptr() as usize).is_multiple_of(16)
        {
            return Ok(false);
        }
        self.bind_thread()?;
        let func = if bf16rt {
            "moe_route_scatter_k8_wave_bf16rt"
        } else {
            "moe_route_scatter_k8_wave"
        };
        if bf16rt {
            self.ensure_kernel(
                "moe_route_scatter_k8_wave_bf16rt",
                kernels::moe_route_scatter_k8_wave_bf16rt_src(),
                "moe_route_scatter_k8_wave_bf16rt",
            )?;
        } else {
            self.ensure_kernel(
                "moe_route_scatter_k8_wave",
                kernels::moe_route_scatter_k8_wave_src(),
                "moe_route_scatter_k8_wave",
            )?;
        }
        let lp = logits.buf.as_ptr();
        let ip = topk_idx.buf.as_ptr();
        let wp = topk_w.buf.as_ptr();
        let n_rows = rows as i32;
        let norm = i32::from(norm_topk);
        let cp = expert_token_counts.buf.as_ptr();
        let op = expert_offsets.buf.as_ptr();
        let sp = sorted_slot_index.buf.as_ptr();
        let tp = expert_tile_ids.buf.as_ptr();
        let invp = inverse_perm.buf.as_ptr();
        let gr = grouped_rows as i32;
        let bm = block_m as i32;
        let mut params: Vec<*mut c_void> = vec![
            &lp as *const _ as *mut c_void,
            &ip as *const _ as *mut c_void,
            &wp as *const _ as *mut c_void,
            &n_rows as *const _ as *mut c_void,
            &norm as *const _ as *mut c_void,
            &cp as *const _ as *mut c_void,
            &op as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &tp as *const _ as *mut c_void,
            &invp as *const _ as *mut c_void,
            &gr as *const _ as *mut c_void,
            &bm as *const _ as *mut c_void,
        ];
        // The scatter's dynamic histogram LDS (256 ints); the router keeps its rows in registers.
        let lds_bytes = (n_experts * 4) as u32;
        let bytes = (rows * n_experts
            + rows * k_top * 2
            + rows * k_top
            + 2 * n_experts
            + 2 * rows * k_top
            + n_experts)
            * 4;
        let timer = crate::profile::begin_timer(&self.hip, "elementwise", func, bytes);
        let result =
            self.launch_maybe_blob(func, [1, 1, 1], [256, 1, 1], lds_bytes, &mut params, || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(lp);
                b.push_ptr(ip);
                b.push_ptr(wp);
                b.push_i32(n_rows);
                b.push_i32(norm);
                b.push_ptr(cp);
                b.push_ptr(op);
                b.push_ptr(sp);
                b.push_ptr(tp);
                b.push_ptr(invp);
                b.push_i32(gr);
                b.push_i32(bm);
                b
            });
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result.map(|()| true)
    }

    /// The fused E256/top-8 wave64 router + scatter launch ([`Gpu::moe_route_scatter_k8_wave64_exact`]) is
    /// admitted for this call: exact gfx1151, 1..=8 rows (one wave64 per row in one workgroup) and the
    /// fixed E256/top-8 grammar. The scatter is the single-workgroup kernel gfx1151 launches (the stable
    /// multi-launch twin is exact-gfx1201 only). The launch has no cross-workgroup state, so it records
    /// and replays like any single-CTA kernel. Pure: reads device state only.
    pub fn moe_route_scatter_k8_w64_admitted(
        &self,
        rows: usize,
        n_experts: usize,
        k_top: usize,
    ) -> bool {
        self.arch_caps.is_gfx1151() && (1..=8).contains(&rows) && n_experts == 256 && k_top == 8
    }

    /// Qwen4 35B-A3B's E256/top-8 router and grouped scatter as ONE launch on exact gfx1151 (single CTA
    /// of 512 threads: wave64 `w` routes row `w` with the body of
    /// `moe_router_softmax_topk_k8_wave64_exact`, a workgroup barrier, then the scatter body over the
    /// `rows * 8` slots). Outputs are byte for byte those of `rows` launches of
    /// [`Gpu::moe_router_softmax_topk_k8_wave64_exact`] followed by [`Gpu::moe_scatter_fused_k8`]
    /// (`topk_idx`, `topk_w`, the five scatter tables), the slots of one expert's bucket in ascending
    /// order. Returns `Ok(false)` and launches nothing when [`Gpu::moe_route_scatter_k8_w64_admitted`]
    /// is false: the caller runs the per-row chain.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_route_scatter_k8_wave64_exact(
        &mut self,
        logits: &GpuTensor,
        topk_idx: &GpuTensor,
        topk_w: &GpuTensor,
        rows: usize,
        norm_topk: bool,
        expert_token_counts: &GpuTensor,
        expert_offsets: &GpuTensor,
        sorted_slot_index: &GpuTensor,
        expert_tile_ids: &GpuTensor,
        inverse_perm: &GpuTensor,
        n_experts: usize,
        k_top: usize,
        grouped_rows: usize,
        block_m: usize,
    ) -> HipResult<bool> {
        self.moe_route_scatter_k8_wave64_exact_impl(
            false,
            logits,
            topk_idx,
            topk_w,
            rows,
            norm_topk,
            expert_token_counts,
            expert_offsets,
            sorted_slot_index,
            expert_tile_ids,
            inverse_perm,
            n_experts,
            k_top,
            grouped_rows,
            block_m,
        )
    }

    /// [`Gpu::moe_route_scatter_k8_wave64_exact`] of the Qwen4 BF16 recipe
    /// (`moe_route_scatter_k8_wave64_exact_bf16rt`): the router phase rounds each logit through BF16
    /// as it loads it and each stored top-k weight, so the launch is bitwise `bf16_round_trip_f32`
    /// over the logits rows, the plain fused launch, then `bf16_round_trip_f32` over the `rows * 8`
    /// weights. `logits` is left unrounded; the scatter tables are the plain launch's. Same
    /// admission, grid and kernarg ABI as the plain entry.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_route_scatter_k8_wave64_exact_bf16rt(
        &mut self,
        logits: &GpuTensor,
        topk_idx: &GpuTensor,
        topk_w: &GpuTensor,
        rows: usize,
        norm_topk: bool,
        expert_token_counts: &GpuTensor,
        expert_offsets: &GpuTensor,
        sorted_slot_index: &GpuTensor,
        expert_tile_ids: &GpuTensor,
        inverse_perm: &GpuTensor,
        n_experts: usize,
        k_top: usize,
        grouped_rows: usize,
        block_m: usize,
    ) -> HipResult<bool> {
        self.moe_route_scatter_k8_wave64_exact_impl(
            true,
            logits,
            topk_idx,
            topk_w,
            rows,
            norm_topk,
            expert_token_counts,
            expert_offsets,
            sorted_slot_index,
            expert_tile_ids,
            inverse_perm,
            n_experts,
            k_top,
            grouped_rows,
            block_m,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_route_scatter_k8_wave64_exact_impl(
        &mut self,
        bf16rt: bool,
        logits: &GpuTensor,
        topk_idx: &GpuTensor,
        topk_w: &GpuTensor,
        rows: usize,
        norm_topk: bool,
        expert_token_counts: &GpuTensor,
        expert_offsets: &GpuTensor,
        sorted_slot_index: &GpuTensor,
        expert_tile_ids: &GpuTensor,
        inverse_perm: &GpuTensor,
        n_experts: usize,
        k_top: usize,
        grouped_rows: usize,
        block_m: usize,
    ) -> HipResult<bool> {
        if !self.moe_route_scatter_k8_w64_admitted(rows, n_experts, k_top) {
            return Ok(false);
        }
        self.bind_thread()?;
        let func = if bf16rt {
            "moe_route_scatter_k8_wave64_exact_bf16rt"
        } else {
            "moe_route_scatter_k8_wave64_exact"
        };
        if bf16rt {
            self.ensure_kernel(
                "moe_route_scatter_k8_wave64_exact_bf16rt",
                kernels::moe_route_scatter_k8_wave64_exact_bf16rt_src(),
                "moe_route_scatter_k8_wave64_exact_bf16rt",
            )?;
        } else {
            self.ensure_kernel(
                "moe_route_scatter_k8_wave64_exact",
                kernels::moe_route_scatter_k8_wave64_exact_src(),
                "moe_route_scatter_k8_wave64_exact",
            )?;
        }
        let lp = logits.buf.as_ptr();
        let ip = topk_idx.buf.as_ptr();
        let wp = topk_w.buf.as_ptr();
        let n_rows = rows as i32;
        let norm = i32::from(norm_topk);
        let cp = expert_token_counts.buf.as_ptr();
        let op = expert_offsets.buf.as_ptr();
        let sp = sorted_slot_index.buf.as_ptr();
        let tp = expert_tile_ids.buf.as_ptr();
        let invp = inverse_perm.buf.as_ptr();
        let gr = grouped_rows as i32;
        let bm = block_m as i32;
        let mut params: Vec<*mut c_void> = vec![
            &lp as *const _ as *mut c_void,
            &ip as *const _ as *mut c_void,
            &wp as *const _ as *mut c_void,
            &n_rows as *const _ as *mut c_void,
            &norm as *const _ as *mut c_void,
            &cp as *const _ as *mut c_void,
            &op as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &tp as *const _ as *mut c_void,
            &invp as *const _ as *mut c_void,
            &gr as *const _ as *mut c_void,
            &bm as *const _ as *mut c_void,
        ];
        // The scatter's dynamic histogram LDS (256 ints); the router keeps its rows in registers.
        let lds_bytes = (n_experts * 4) as u32;
        let bytes = (rows * n_experts
            + rows * k_top * 2
            + rows * k_top
            + 2 * n_experts
            + 2 * rows * k_top
            + n_experts)
            * 4;
        let timer = crate::profile::begin_timer(&self.hip, "elementwise", func, bytes);
        let result =
            self.launch_maybe_blob(func, [1, 1, 1], [512, 1, 1], lds_bytes, &mut params, || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(lp);
                b.push_ptr(ip);
                b.push_ptr(wp);
                b.push_i32(n_rows);
                b.push_i32(norm);
                b.push_ptr(cp);
                b.push_ptr(op);
                b.push_ptr(sp);
                b.push_ptr(tp);
                b.push_ptr(invp);
                b.push_i32(gr);
                b.push_i32(bm);
                b
            });
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result.map(|()| true)
    }

    /// X8a: the scatter launch also writes the owner tile mask ([`Gpu::moe_scatter_fused_top10_pmask`]).
    /// Exact gfx1201, the block-wide-scan scatter (not the `HIPFIRE_QWEN4_MOE_SCATTER_SCAN=0` serial walk),
    /// eager launch. Pure: reads flags and device state only.
    pub fn moe_glue_fold_mask_admitted(&self) -> bool {
        self.arch_caps.is_gfx1201()
            && !self.flags.qwen4_moe_scatter_serial_walk()
            && !self.replay.is_recording()
            && !self.graphs.capture_mode
    }

    /// X8b: the 9..=64-row router + scatter (+ mask) launch ([`Gpu::moe_route_scatter_top10_wide_f32`]) is
    /// admitted for this call: exact gfx1201, the block-wide-scan scatter, eager launch, 9..=64 rows (1..=8
    /// rows keep the one-workgroup [`Gpu::moe_route_scatter_top10_f32`]) and the fixed E512/top-10 grammar.
    pub fn moe_glue_fold_route_admitted(
        &self,
        tokens: usize,
        n_experts: usize,
        k_top: usize,
    ) -> bool {
        self.arch_caps.is_gfx1201()
            && !self.flags.qwen4_moe_scatter_serial_walk()
            && !self.replay.is_recording()
            && !self.graphs.capture_mode
            && (9..=MOE_GLUE_FOLD_MAX_ROWS).contains(&tokens)
            && n_experts == 512
            && k_top == 10
    }

    /// The owner tile mask operands of the glue-fold scatter launches: the contract of
    /// [`Gpu::ep_tile_mask`] (`tile_ids_owned` is a COPY of the scatter's tile ids, never aliasing
    /// them; one owner rank per expert in `owner_table`).
    fn glue_fold_mask_check(
        mask: &TileMaskFold<'_>,
        tile_ids: &GpuTensor,
        n_experts: usize,
    ) -> HipResult<()> {
        let refuse = |what: &str| {
            Err(hip_bridge::HipError::new(
                0,
                &format!("moe glue fold tile mask: {what}"),
            ))
        };
        let word = std::mem::size_of::<i32>();
        if mask.tiles == 0
            || i32::try_from(mask.tiles).is_err()
            || i32::try_from(mask.rank).is_err()
        {
            return refuse("need 0 < tiles and tiles, rank within i32");
        }
        if tile_ids.buf.size() < mask.tiles * word
            || mask.tile_ids_owned.buf.size() < mask.tiles * word
        {
            return refuse("tile id buffers hold fewer than `tiles` words");
        }
        if mask.owner_table.buf.size() < n_experts * word {
            return refuse("owner table holds fewer than `n_experts` words");
        }
        if tile_ids.buf.as_ptr() == mask.tile_ids_owned.buf.as_ptr() {
            return refuse("the owned copy must not alias the source tile ids");
        }
        Ok(())
    }

    /// X8a: [`Gpu::moe_scatter_fused_top10`] followed by [`Gpu::ep_tile_mask`] in ONE launch
    /// (`moe_scatter_fused_top10_pmask`, module `moe_route_scatter_wide`): the same scatter tables
    /// (the unchanged scatter body) and `tile_ids_owned[t] = owner_table[id] == rank ? id : -1`
    /// over the final `expert_tile_ids` (`tiles = grouped_rows / 16`). Callers check
    /// [`Gpu::moe_glue_fold_mask_admitted`].
    #[allow(clippy::too_many_arguments)]
    pub fn moe_scatter_fused_top10_pmask(
        &mut self,
        topk_indices: &GpuTensor,
        expert_token_counts: &GpuTensor,
        expert_offsets: &GpuTensor,
        sorted_slot_index: &GpuTensor,
        expert_tile_ids: &GpuTensor,
        inverse_perm: &GpuTensor,
        total_slots: usize,
        num_experts: usize,
        grouped_rows: usize,
        block_m: usize,
        mask: TileMaskFold<'_>,
    ) -> HipResult<()> {
        self.bind_thread()?;
        Self::glue_fold_mask_check(&mask, expert_tile_ids, num_experts)?;
        let func = "moe_scatter_fused_top10_pmask";
        self.ensure_kernel(
            "moe_route_scatter_wide",
            kernels::MOE_ROUTE_SCATTER_WIDE_SRC,
            func,
        )?;
        let ip = topk_indices.buf.as_ptr();
        let cp = expert_token_counts.buf.as_ptr();
        let op = expert_offsets.buf.as_ptr();
        let sp = sorted_slot_index.buf.as_ptr();
        let tp = expert_tile_ids.buf.as_ptr();
        let invp = inverse_perm.buf.as_ptr();
        let owned = mask.tile_ids_owned.buf.as_ptr();
        let table = mask.owner_table.buf.as_ptr();
        let (ts, ne, gr, bm) = (
            total_slots as i32,
            num_experts as i32,
            grouped_rows as i32,
            block_m as i32,
        );
        let (tiles, rank) = (mask.tiles as i32, mask.rank as i32);
        let mut params = [
            &ip as *const _ as *mut c_void,
            &cp as *const _ as *mut c_void,
            &op as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &tp as *const _ as *mut c_void,
            &invp as *const _ as *mut c_void,
            &ts as *const _ as *mut c_void,
            &ne as *const _ as *mut c_void,
            &gr as *const _ as *mut c_void,
            &bm as *const _ as *mut c_void,
            &owned as *const _ as *mut c_void,
            &table as *const _ as *mut c_void,
            &tiles as *const _ as *mut c_void,
            &rank as *const _ as *mut c_void,
        ];
        let lds_bytes = (num_experts * 4) as u32;
        let bytes = (total_slots + 2 * num_experts + 2 * total_slots + num_experts) * 4
            + mask.tiles * 4 * 2;
        let timer = crate::profile::begin_timer(&self.hip, "elementwise", func, bytes);
        let result =
            self.launch_maybe_blob(func, [1, 1, 1], [256, 1, 1], lds_bytes, &mut params, || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(ip);
                b.push_ptr(cp);
                b.push_ptr(op);
                b.push_ptr(sp);
                b.push_ptr(tp);
                b.push_ptr(invp);
                b.push_i32(ts);
                b.push_i32(ne);
                b.push_i32(gr);
                b.push_i32(bm);
                b.push_ptr(owned);
                b.push_ptr(table);
                b.push_i32(tiles);
                b.push_i32(rank);
                b
            });
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// X8b: the E512/top-10 router, the grouped scatter and (with `mask`) the owner tile mask of
    /// 9..=[`MOE_GLUE_FOLD_MAX_ROWS`] rows as ONE launch (`moe_route_scatter_top10_wide_f32`, module
    /// `moe_route_scatter_wide`; `ceil(rows / 8)` workgroups of 256 threads, each routing eight tokens
    /// like the unfused router; the last workgroup to finish its rows, counted on the persistent
    /// [`Gpu::moe_route_sync`] word, runs the scatter and the mask). Outputs are byte for byte those of
    /// [`Gpu::moe_router_softmax_top10_f32`] + [`Gpu::moe_scatter_fused_top10`] (+
    /// [`Gpu::ep_tile_mask`]) up to the order of the slots inside one expert's bucket (the shipped
    /// scatter's atomic arrival race, unchanged). Returns `Ok(false)` and launches nothing when
    /// [`Gpu::moe_glue_fold_route_admitted`] is false.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_route_scatter_top10_wide_f32(
        &mut self,
        logits: &GpuTensor,
        topk_idx: &GpuTensor,
        topk_w: &GpuTensor,
        tokens: usize,
        normalize_topk_prob: bool,
        round_logits: bool,
        layer: usize,
        row_base: usize,
        expert_token_counts: &GpuTensor,
        expert_offsets: &GpuTensor,
        sorted_slot_index: &GpuTensor,
        expert_tile_ids: &GpuTensor,
        inverse_perm: &GpuTensor,
        n_experts: usize,
        k_top: usize,
        grouped_rows: usize,
        block_m: usize,
        mask: Option<TileMaskFold<'_>>,
    ) -> HipResult<bool> {
        if !self.moe_glue_fold_route_admitted(tokens, n_experts, k_top) {
            return Ok(false);
        }
        self.bind_thread()?;
        if let Some(mask) = mask.as_ref() {
            Self::glue_fold_mask_check(mask, expert_tile_ids, n_experts)?;
        }
        let func = "moe_route_scatter_top10_wide_f32";
        self.ensure_kernel(
            "moe_route_scatter_wide",
            kernels::MOE_ROUTE_SCATTER_WIDE_SRC,
            func,
        )?;
        let lp = logits.buf.as_ptr();
        let ip = topk_idx.buf.as_ptr();
        let wp = topk_w.buf.as_ptr();
        let norm = i32::from(normalize_topk_prob);
        let round = i32::from(round_logits);
        let token_count = tokens as i32;
        let fault = self.router_fault_ptr();
        let layer_arg = layer as i32;
        let row_base_arg = row_base as i32;
        let cp = expert_token_counts.buf.as_ptr();
        let op = expert_offsets.buf.as_ptr();
        let sp = sorted_slot_index.buf.as_ptr();
        let tp = expert_tile_ids.buf.as_ptr();
        let invp = inverse_perm.buf.as_ptr();
        let gr = grouped_rows as i32;
        let bm = block_m as i32;
        let null: *mut c_void = std::ptr::null_mut();
        let (owned, table, tiles, rank) = match mask.as_ref() {
            Some(m) => (
                m.tile_ids_owned.buf.as_ptr(),
                m.owner_table.buf.as_ptr(),
                m.tiles as i32,
                m.rank as i32,
            ),
            None => (null, null, 0, 0),
        };
        let mut params: Vec<*mut c_void> = vec![
            &lp as *const _ as *mut c_void,
            &ip as *const _ as *mut c_void,
            &wp as *const _ as *mut c_void,
            &norm as *const _ as *mut c_void,
            &round as *const _ as *mut c_void,
            &token_count as *const _ as *mut c_void,
            &fault as *const _ as *mut c_void,
            &layer_arg as *const _ as *mut c_void,
            &row_base_arg as *const _ as *mut c_void,
            &cp as *const _ as *mut c_void,
            &op as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &tp as *const _ as *mut c_void,
            &invp as *const _ as *mut c_void,
            &gr as *const _ as *mut c_void,
            &bm as *const _ as *mut c_void,
            &owned as *const _ as *mut c_void,
            &table as *const _ as *mut c_void,
            &tiles as *const _ as *mut c_void,
            &rank as *const _ as *mut c_void,
        ];
        // Arrival counter of the last-workgroup scatter: one persistent word, zero between
        // launches (the last workgroup resets it), zeroed once on first use.
        if self.moe_route_sync.is_none() {
            let sync = self.alloc_tensor(&[MOE_ROUTE_SYNC_WORDS], DType::F32)?;
            self.memset_stream_ordered(&sync.buf, 0, sync.buf.size())?;
            self.moe_route_sync = Some(sync);
        }
        let sync = self.moe_route_sync.as_ref().unwrap().buf.as_ptr();
        let lds_bytes = (n_experts * 4) as u32;
        let groups = tokens.div_ceil(MOE_GLUE_FOLD_ROUTER_TOKENS_PER_GROUP) as u32;
        let bytes = (tokens * 512
            + tokens * 10 * 2
            + tokens * 10
            + 2 * n_experts
            + 2 * tokens * 10
            + n_experts)
            * 4;
        let timer = crate::profile::begin_timer(&self.hip, "elementwise", func, bytes);
        params.push(&sync as *const _ as *mut c_void);
        let result = self.launch_maybe_blob(
            func,
            [groups, 1, 1],
            [256, 1, 1],
            lds_bytes,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(lp);
                b.push_ptr(ip);
                b.push_ptr(wp);
                b.push_i32(norm);
                b.push_i32(round);
                b.push_i32(token_count);
                b.push_ptr(fault as *const c_void);
                b.push_i32(layer_arg);
                b.push_i32(row_base_arg);
                b.push_ptr(cp);
                b.push_ptr(op);
                b.push_ptr(sp);
                b.push_ptr(tp);
                b.push_ptr(invp);
                b.push_i32(gr);
                b.push_i32(bm);
                b.push_ptr(owned);
                b.push_ptr(table);
                b.push_i32(tiles);
                b.push_i32(rank);
                b.push_ptr(sync);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result.map(|()| true)
    }

    /// Qwen4's independent top-10 gate/up unscatter entry.  The underlying
    /// permutation body has a dynamic K_TOP argument; this wrapper supplies
    /// the sealed value and uses a distinct symbol.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_gate_up_unscatter_top10(
        &mut self,
        grouped_gate_up: &GpuTensor,
        sorted_slot_index: &GpuTensor,
        gate: &GpuTensor,
        up: &GpuTensor,
        mi: usize,
        grouped_rows: usize,
        tokens: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        require_span(
            grouped_gate_up,
            &[grouped_rows, 2, mi, 4],
            "moe_gate_up_unscatter_top10 grouped rows",
        )?;
        require_span(
            gate,
            &[tokens, 10, mi, 4],
            "moe_gate_up_unscatter_top10 gate",
        )?;
        require_span(up, &[tokens, 10, mi, 4], "moe_gate_up_unscatter_top10 up")?;
        const FUNC: &str = "moe_gate_up_unscatter_top10";
        self.ensure_kernel(FUNC, kernels::MOE_GATE_UP_UNSCATTER_TOP10_SRC, FUNC)?;
        let yp = grouped_gate_up.buf.as_ptr();
        let sp = sorted_slot_index.buf.as_ptr();
        let gp = gate.buf.as_ptr();
        let up_ptr = up.buf.as_ptr();
        let mi_val = mi as i32;
        let kt_val = 10i32;
        let rows_val = grouped_rows as i32;
        let mut params = [
            &yp as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &gp as *const _ as *mut c_void,
            &up_ptr as *const _ as *mut c_void,
            &mi_val as *const _ as *mut c_void,
            &kt_val as *const _ as *mut c_void,
            &rows_val as *const _ as *mut c_void,
        ];
        let block = 256u32;
        let grid_y = (mi as u32).div_ceil(block);
        let bytes = (grouped_rows * 2 * mi + tokens * 10 * 2 * mi + grouped_rows) * 4;
        let timer = crate::profile::begin_timer(&self.hip, "elementwise", FUNC, bytes);
        let result = self.launch_maybe_blob(
            FUNC,
            [grouped_rows as u32, grid_y, 1],
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(yp);
                b.push_ptr(sp);
                b.push_ptr(gp);
                b.push_ptr(up_ptr);
                b.push_i32(mi_val);
                b.push_i32(kt_val);
                b.push_i32(rows_val);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Qwen4 top-10 grouped gate/up unscatter fused with SwiGLU: writes the
    /// activation `[tokens × 10 × mi]` directly (BF16 round trips around the
    /// SwiGLU when `bf16_round_trip`), bitwise the unfused sequence of
    /// `moe_gate_up_unscatter_top10`, `bf16_round_trip_f32` on gate/up,
    /// `silu_mul_f32` and `bf16_round_trip_f32` on the activation.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_gate_up_unscatter_silu_top10(
        &mut self,
        grouped_gate_up: &GpuTensor,
        sorted_slot_index: &GpuTensor,
        activation: &GpuTensor,
        mi: usize,
        grouped_rows: usize,
        bf16_round_trip: bool,
    ) -> HipResult<()> {
        self.moe_gate_up_unscatter_silu_top10_impl(
            grouped_gate_up,
            sorted_slot_index,
            activation,
            mi,
            grouped_rows,
            bf16_round_trip,
            false,
        )
    }

    /// Unscatter of the BF16 grouped SwiGLU activation (written by
    /// [`Gpu::gemm_mq4g256v2_moe_grouped_top10_silu_bf16out`]) fused with the
    /// 128-wide MQ4G128V2 rotation, written to the shared FP16 X scratch as
    /// the MoE down GEMM's input (`[grouped slots' flat rows x mi]`).  Bytes
    /// equal `moe_gate_up_unscatter_silu_top10_bf16in` -> `rotate_x_mq_128_v2_f16`.
    /// Valid until the next FP16 conversion.
    pub fn moe_unscatter_rotate128_f16(
        &mut self,
        grouped_act: &GpuTensor,
        sorted_slot_index: &GpuTensor,
        mi: usize,
        grouped_rows: usize,
        total_slots: usize,
    ) -> HipResult<GpuTensor> {
        if mi % 128 != 0 {
            return Err(hip_bridge::HipError::new(
                0,
                "fused unscatter/rotate needs mi % 128 == 0",
            ));
        }
        self.bind_thread()?;
        require_span(
            grouped_act,
            &[grouped_rows, mi, 2],
            "moe_unscatter_rotate128_f16 grouped rows",
        )?;
        const FUNC: &str = "moe_unscatter_rotate128_f16";
        self.ensure_kernel(
            "moe_gate_up_unscatter_silu_top10",
            kernels::MOE_GATE_UP_UNSCATTER_SILU_TOP10_SRC,
            FUNC,
        )?;
        self.ensure_mq_signs_128()?;
        let out = self.qwen4_f16_x_scratch(total_slots * mi)?;
        let yp = grouped_act.buf.as_ptr();
        let sp = sorted_slot_index.buf.as_ptr();
        let s1 = self.scratch.mq_signs1_128.as_ref().unwrap().buf.as_ptr();
        let s2 = self.scratch.mq_signs2_128.as_ref().unwrap().buf.as_ptr();
        let op = out.buf.as_ptr();
        let mi_val = mi as i32;
        let rows_val = grouped_rows as i32;
        let mut params = [
            &yp as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &s1 as *const _ as *mut c_void,
            &s2 as *const _ as *mut c_void,
            &op as *const _ as *mut c_void,
            &mi_val as *const _ as *mut c_void,
            &rows_val as *const _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            FUNC,
            [grouped_rows as u32, (mi / 128) as u32, 1],
            [32, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(yp);
                b.push_ptr(sp);
                b.push_ptr(s1);
                b.push_ptr(s2);
                b.push_ptr(op);
                b.push_i32(mi_val);
                b.push_i32(rows_val);
                b
            },
        )?;
        Ok(out)
    }

    /// [`Gpu::moe_gate_up_unscatter_silu_top10`] followed by the in-place
    /// [`Gpu::rotate_x_mq_128_v2`] of its activation rows, one launch (bitwise
    /// both): `rotated` receives the MoE down's F32 input.  With `shared`, the
    /// same launch also runs [`Gpu::shared_expert_activation_bf16_f32`].
    #[allow(clippy::too_many_arguments)]
    pub fn moe_gate_up_unscatter_silu_rotate128_top10(
        &mut self,
        grouped_gate_up: &GpuTensor,
        sorted_slot_index: &GpuTensor,
        rotated: &GpuTensor,
        mi: usize,
        grouped_rows: usize,
        bf16_round_trip: bool,
        shared: Option<&SharedExpertActivation<'_>>,
    ) -> HipResult<()> {
        if !mi.is_multiple_of(128) {
            return Err(hip_bridge::HipError::new(
                0,
                "fused unscatter/rotate needs mi % 128 == 0",
            ));
        }
        self.bind_thread()?;
        require_span(
            grouped_gate_up,
            &[grouped_rows, 2, mi, 4],
            "moe_gate_up_unscatter_silu_rotate128_top10 grouped rows",
        )?;
        const FUNC: &str = "moe_gate_up_unscatter_silu_rotate128_top10";
        self.ensure_kernel(
            "moe_gate_up_unscatter_silu_top10",
            kernels::MOE_GATE_UP_UNSCATTER_SILU_TOP10_SRC,
            FUNC,
        )?;
        self.ensure_mq_signs_128()?;
        let yp = grouped_gate_up.buf.as_ptr();
        let sp = sorted_slot_index.buf.as_ptr();
        let s1 = self.scratch.mq_signs1_128.as_ref().unwrap().buf.as_ptr();
        let s2 = self.scratch.mq_signs2_128.as_ref().unwrap().buf.as_ptr();
        let rp = rotated.buf.as_ptr();
        let mi_val = mi as i32;
        let rows_val = grouped_rows as i32;
        let rt_val = bf16_round_trip as i32;
        let null = std::ptr::null_mut::<c_void>();
        let (sgp, sup, sop, selp, shared_n, selectors) = match shared {
            Some(s) => (
                s.gate.buf.as_ptr(),
                s.up.buf.as_ptr(),
                s.out.buf.as_ptr(),
                s.selector.buf.as_ptr(),
                s.gate.numel(),
                s.selectors,
            ),
            None => (null, null, null, null, 0, 0),
        };
        let shared_blocks = shared_n.max(selectors).div_ceil(mi);
        let shared_n_val = shared_n as i32;
        let selectors_val = selectors as i32;
        let mut params = [
            &yp as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &s1 as *const _ as *mut c_void,
            &s2 as *const _ as *mut c_void,
            &rp as *const _ as *mut c_void,
            &mi_val as *const _ as *mut c_void,
            &rows_val as *const _ as *mut c_void,
            &rt_val as *const _ as *mut c_void,
            &sgp as *const _ as *mut c_void,
            &sup as *const _ as *mut c_void,
            &sop as *const _ as *mut c_void,
            &selp as *const _ as *mut c_void,
            &shared_n_val as *const _ as *mut c_void,
            &selectors_val as *const _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            FUNC,
            [(grouped_rows + shared_blocks) as u32, (mi / 128) as u32, 1],
            [32, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(yp);
                b.push_ptr(sp);
                b.push_ptr(s1);
                b.push_ptr(s2);
                b.push_ptr(rp);
                b.push_i32(mi_val);
                b.push_i32(rows_val);
                b.push_i32(rt_val);
                b.push_ptr(sgp);
                b.push_ptr(sup);
                b.push_ptr(sop);
                b.push_ptr(selp);
                b.push_i32(shared_n_val);
                b.push_i32(selectors_val);
                b
            },
        )?;
        self.invalidate_x_caches_for(rp);
        if !sop.is_null() {
            self.invalidate_x_caches_for(sop);
        }
        Ok(())
    }

    /// [`Gpu::moe_gate_up_unscatter_silu_top10`] reading the grouped rows as BF16 bits (written by a
    /// `*_bf16out` MoE GEMM).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_gate_up_unscatter_silu_top10_bf16in(
        &mut self,
        grouped_gate_up: &GpuTensor,
        sorted_slot_index: &GpuTensor,
        activation: &GpuTensor,
        mi: usize,
        grouped_rows: usize,
        bf16_round_trip: bool,
    ) -> HipResult<()> {
        self.moe_gate_up_unscatter_silu_top10_impl(
            grouped_gate_up,
            sorted_slot_index,
            activation,
            mi,
            grouped_rows,
            bf16_round_trip,
            true,
        )
    }

    fn moe_gate_up_unscatter_silu_top10_impl(
        &mut self,
        grouped_gate_up: &GpuTensor,
        sorted_slot_index: &GpuTensor,
        activation: &GpuTensor,
        mi: usize,
        grouped_rows: usize,
        bf16_round_trip: bool,
        grouped_bf16: bool,
    ) -> HipResult<()> {
        self.bind_thread()?;
        require_span(
            grouped_gate_up,
            &[grouped_rows, 2, mi, if grouped_bf16 { 2 } else { 4 }],
            "moe_gate_up_unscatter_silu_top10 grouped rows",
        )?;
        const FUNC: &str = "moe_gate_up_unscatter_silu_top10";
        let func = if grouped_bf16 {
            "moe_gate_up_unscatter_silu_top10_bf16in"
        } else {
            FUNC
        };
        self.ensure_kernel(FUNC, kernels::MOE_GATE_UP_UNSCATTER_SILU_TOP10_SRC, func)?;
        let yp = grouped_gate_up.buf.as_ptr();
        let sp = sorted_slot_index.buf.as_ptr();
        let ap = activation.buf.as_ptr();
        let mi_val = mi as i32;
        let rows_val = grouped_rows as i32;
        let rt_val = i32::from(bf16_round_trip);
        let mut params = [
            &yp as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &ap as *const _ as *mut c_void,
            &mi_val as *const _ as *mut c_void,
            &rows_val as *const _ as *mut c_void,
            &rt_val as *const _ as *mut c_void,
        ];
        let block = 256u32;
        let grid_y = (mi as u32).div_ceil(block);
        let bytes = (grouped_rows * 3 * mi + grouped_rows) * 4;
        let timer = crate::profile::begin_timer(&self.hip, "elementwise", func, bytes);
        let result = self.launch_maybe_blob(
            func,
            [grouped_rows as u32, grid_y, 1],
            [block, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(yp);
                b.push_ptr(sp);
                b.push_ptr(ap);
                b.push_i32(mi_val);
                b.push_i32(rows_val);
                b.push_i32(rt_val);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Qwen4 qt3/Q8F16 grouped down.  This correctness-first launcher keeps
    /// K=640 as-is rather than forcing it through a 256-wide MQ geometry.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_q8_0_moe_grouped_top10(
        &mut self,
        expert_ptrs: &GpuTensor,
        expert_tile_ids: &GpuTensor,
        sorted_slot_index: &GpuTensor,
        x_src: &GpuTensor,
        y_grouped: &GpuTensor,
        m: usize,
        k: usize,
        x_row_div: usize,
        grouped_rows: usize,
        x_src_rows: usize,
        n_exp: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        const FUNC: &str = "gemm_q8_0_moe_grouped_top10";
        self.ensure_kernel(FUNC, kernels::GEMM_Q8_0_MOE_GROUPED_TOP10_SRC, FUNC)?;
        let ep = expert_ptrs.buf.as_ptr();
        let tp = expert_tile_ids.buf.as_ptr();
        let sp = sorted_slot_index.buf.as_ptr();
        let xp = x_src.buf.as_ptr();
        let yp = y_grouped.buf.as_ptr();
        let mv = m as i32;
        let kv = k as i32;
        let rd = x_row_div as i32;
        let gr = grouped_rows as i32;
        let xr = x_src_rows as i32;
        let ne = n_exp as i32;
        let mut params = [
            &ep as *const _ as *mut c_void,
            &tp as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &xp as *const _ as *mut c_void,
            &yp as *const _ as *mut c_void,
            &mv as *const _ as *mut c_void,
            &kv as *const _ as *mut c_void,
            &rd as *const _ as *mut c_void,
            &gr as *const _ as *mut c_void,
            &xr as *const _ as *mut c_void,
            &ne as *const _ as *mut c_void,
        ];
        let bytes = grouped_rows * m * 4 + grouped_rows * k * 4;
        let timer = crate::profile::begin_timer(&self.hip, "gemm", FUNC, bytes);
        let result = self.launch_maybe_blob(
            FUNC,
            [m as u32, grouped_rows.div_ceil(16) as u32, 1],
            [256, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(ep);
                b.push_ptr(tp);
                b.push_ptr(sp);
                b.push_ptr(xp);
                b.push_ptr(yp);
                b.push_i32(mv);
                b.push_i32(kv);
                b.push_i32(rd);
                b.push_i32(gr);
                b.push_i32(xr);
                b.push_i32(ne);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// Qwen4 qt53 indexed down. The kernel emits unweighted expanded rows;
    /// `moe_down_combine_top10_batched` owns route weighting exactly once.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_mq4g128v2_moe_down_top10_indexed_batched_expanded(
        &mut self,
        expert_ptrs: &GpuTensor,
        topk_indices: &GpuTensor,
        hidden_batch: &GpuTensor,
        expert_outputs: &GpuTensor,
        m: usize,
        k: usize,
        batch_size: usize,
        n_exp: usize,
        k_top: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        if k_top == 0 || k_top > 16 {
            return Err(hip_bridge::HipError::new(
                0,
                "gemv_mq4g128v2_moe_down_top10_indexed_batched_expanded: k_top must be in 1..=16",
            ));
        }
        require_span(
            expert_outputs,
            &[batch_size, k_top, m, 4],
            "gemv_mq4g128v2_moe_down_top10_indexed_batched_expanded outputs",
        )?;
        require_span(
            hidden_batch,
            &[batch_size, k_top, k, 4],
            "gemv_mq4g128v2_moe_down_top10_indexed_batched_expanded activations",
        )?;
        require_span(
            topk_indices,
            &[batch_size, k_top, 4],
            "gemv_mq4g128v2_moe_down_top10_indexed_batched_expanded indices",
        )?;
        // Exact gfx1201 symmetric experts, 1..=48 tokens: the int8 A8 routed down (one fold for
        // every row count, bytewise equal to the grouped A8 entry); see qwen4_moe_down_a8.rs.
        if !self.expert_layout.is_wide()
            && self.qwen4_moe_down_a8_applies_indexed(m, k, batch_size, k_top)
        {
            require_span(
                expert_ptrs,
                &[n_exp, 8],
                "gemv_mq4g128v2_moe_down_top10_indexed_batched_expanded A8 pointer table",
            )?;
            return self.qwen4_moe_down_a8_indexed(
                expert_ptrs,
                topk_indices,
                hidden_batch,
                expert_outputs,
                m,
                k,
                batch_size,
                n_exp,
                k_top,
            );
        }
        // K = 640 on exact gfx1100 / gfx1151 / gfx1201, eager: four weight rows per wave reuse the
        // pick's x (bitwise the one-row kernel).
        let r4 = k == 640
            && self.flags.qwen4_moe_down_r4_enabled()
            && !self.replay.blocks_eager_verify_routes()
            && !self.graphs.capture_mode;
        // DESIGN F1: drop-zero planar experts bind the planar twin module (same ABI, grid and
        // arithmetic); the physical row-tile PM twin reads the shipped layout only.
        let planar = self.mq4_experts_planar();
        let (module, src, planar_func): (&'static str, &'static str, bool) = if planar {
            (
                "gemv_mq4g128v2p_moe_down_top10_indexed_batched_expanded",
                kernels::GEMV_MQ4G128V2P_MOE_DOWN_TOP10_INDEXED_BATCHED_EXPANDED_SRC,
                true,
            )
        } else {
            (
                "gemv_mq4g128v2_moe_down_top10_indexed_batched_expanded",
                kernels::GEMV_MQ4G128V2_MOE_DOWN_TOP10_INDEXED_BATCHED_EXPANDED_SRC,
                false,
            )
        };
        // dni (default on, Gpu::set_moe_down_dni): gfx1201 per-pick K = 640 down, <= 8 rows, eager: eight weight
        // rows per wave, four waves per block (32 rows), software-pipelined loads (bitwise the r4
        // kernel). Grid [M / 32, k_top, N], block 128.
        let dni = r4
            && self.moe_down_dni
            && self.arch_caps.is_gfx1201()
            && m % 32 == 0
            && k == 640
            && batch_size <= 8;
        let (module, src) = if dni {
            (
                "gemv_mq4g128v2_moe_down_top10_dni",
                kernels::GEMV_MQ4G128V2_MOE_DOWN_TOP10_DNI_GFX1201_SRC,
            )
        } else {
            (module, src)
        };
        let (func, rows_per_block, block_threads) = match (dni, r4, planar_func) {
            (true, _, true) => ("gemv_mq4g128v2p_moe_down_top10_dni_k640", 32, 128u32),
            (true, _, false) => ("gemv_mq4g128v2_moe_down_top10_dni_k640", 32, 128u32),
            (false, true, true) => (
                "gemv_mq4g128v2p_moe_down_top10_indexed_batched_expanded_k640_r4",
                4,
                32u32,
            ),
            (false, true, false) => (
                "gemv_mq4g128v2_moe_down_top10_indexed_batched_expanded_k640_r4",
                4,
                32u32,
            ),
            (false, false, _) => (module, 1, 32u32),
        };
        // Only the frozen eager admission selects the physical eight-row PM
        // tile. Narrow, capture and generic prefill keep their original ABI.
        let (module, src, func, rows_per_block, block_threads) = match self.expert_layout {
            crate::Qwen4ExpertLayout::W6 => (
                "gemv_w6_moe_k8_gfx12",
                kernels::GEMV_W6_MOE_K8_GFX12_SRC,
                "gemv_w6g128_moe_down_top10_indexed_batched_expanded_gfx1201",
                1usize,
                32u32,
            ),
            crate::Qwen4ExpertLayout::W5 => (
                "gemv_w5_moe_k8_gfx12",
                kernels::GEMV_W5_MOE_K8_GFX12_SRC,
                "gemv_w5g128_moe_down_top10_indexed_batched_expanded_gfx1201",
                1usize,
                32u32,
            ),
            crate::Qwen4ExpertLayout::Mq4 | crate::Qwen4ExpertLayout::Mq4Planar => {
                (module, src, func, rows_per_block, block_threads)
            }
        };
        if !self.expert_layout.is_wide()
            && batch_size > 8
            && !planar
            && self.row_tile_twin_enabled(crate::gemv::WideTwinFamily::Mq4, batch_size)
        {
            if m != 2560 || k != 640 || k_top != 10 {
                return Err(hip_bridge::HipError::new(
                    1,
                    "unsupported legacy MQ4 down row-tile shape",
                ));
            }
            let symbol = match self.arch.as_str() {
                "gfx1151" => "gemv_mq4g128v2_moe_down_top10_indexed_batched_expanded_t8_pm_gfx1151",
                "gfx1201" => "gemv_mq4g128v2_moe_down_top10_indexed_batched_expanded_t8_pm_gfx1201",
                _ => {
                    return Err(hip_bridge::HipError::new(
                        1,
                        "unsupported legacy MQ4 down row-tile architecture",
                    ))
                }
            };
            // The full-R output/hidden/indices spans above already hold; only
            // the pointer table and the signed device window remain to check.
            // Caller n_exp is authoritative (prefix table selection allowed):
            // never recomputed from allocation capacity.
            if n_exp == 0 {
                return Err(hip_bridge::HipError::new(
                    1,
                    "invalid MQ4 down pointer table",
                ));
            }
            let n_experts_val = i32::try_from(n_exp).map_err(|_| {
                hip_bridge::HipError::new(1, "MQ4 down pointer-table count exceeds i32")
            })?;
            require_span(expert_ptrs, &[n_exp, 8], "MQ4 down row-tile pointer table")?;
            crate::moe_entry_log::moe_entry_receipt("down", symbol, batch_size);
            let rows_val = i32::try_from(batch_size)
                .map_err(|_| hip_bridge::HipError::new(1, "MQ4 down row count exceeds i32"))?;
            // Device indexing is signed i32, including the complete window.
            if batch_size
                .checked_mul(k_top)
                .and_then(|n| n.checked_mul(k))
                .is_none_or(|n| n > i32::MAX as usize)
                || batch_size
                    .checked_mul(k_top)
                    .and_then(|n| n.checked_mul(m))
                    .is_none_or(|n| n > i32::MAX as usize)
            {
                return Err(hip_bridge::HipError::new(
                    1,
                    "MQ4 down device offset exceeds i32",
                ));
            }
            self.ensure_legacy_mq4_rowtile_pm_entry(symbol)?;
            let pp = expert_ptrs.buf.as_ptr();
            let ip = topk_indices.buf.as_ptr();
            let xp = hidden_batch.buf.as_ptr();
            let yp = expert_outputs.buf.as_ptr();
            let m_val = 2560i32;
            let k_val = 640i32;
            let total_r = rows_val;
            let kt_val = 10i32;
            let mut params = [
                &pp as *const _ as *mut c_void,
                &ip as *const _ as *mut c_void,
                &xp as *const _ as *mut c_void,
                &yp as *const _ as *mut c_void,
                &m_val as *const _ as *mut c_void,
                &k_val as *const _ as *mut c_void,
                &total_r as *const _ as *mut c_void,
                &n_experts_val as *const _ as *mut c_void,
                &kt_val as *const _ as *mut c_void,
            ];
            let bytes = batch_size.saturating_mul(k_top).saturating_mul(
                m.saturating_mul(k.div_ceil(128).saturating_mul(68))
                    .saturating_add(k.saturating_mul(4))
                    .saturating_add(m.saturating_mul(4)),
            );
            let timer = crate::profile::begin_timer(&self.hip, "gemv", symbol, bytes);
            let result = self.launch_maybe_blob(
                symbol,
                [m as u32, 10, batch_size.div_ceil(8) as u32],
                [32, 1, 1],
                0,
                &mut params,
                || {
                    // Down retains the original 52-byte ABI with total R already at N@40.
                    let mut b = hip_bridge::KernargBlob::with_capacity(52);
                    b.push_ptr(pp);
                    b.push_ptr(ip);
                    b.push_ptr(xp);
                    b.push_ptr(yp);
                    b.push_i32(m_val);
                    b.push_i32(k_val);
                    b.push_i32(total_r);
                    b.push_i32(n_experts_val);
                    b.push_i32(kt_val);
                    b
                },
            );
            if let Some(t) = timer {
                t.finish(&self.hip);
            }
            result?;
            #[cfg(feature = "lab")]
            self.lab_observe_g1(crate::dispatch::LabG1Witness::Down(
                crate::dispatch::LabG1DownBorrow {
                    expert_ptrs,
                    topk_indices,
                    hidden: hidden_batch,
                    expert_outputs,
                    m,
                    k,
                    rows: batch_size,
                    n_exp,
                    k_top,
                },
            ))?;
            return Ok(());
        }
        crate::moe_entry_log::moe_entry_receipt("down", func, batch_size);
        self.ensure_kernel(module, src, func)?;
        let pp = expert_ptrs.buf.as_ptr();
        let ip = topk_indices.buf.as_ptr();
        let xp = hidden_batch.buf.as_ptr();
        let yp = expert_outputs.buf.as_ptr();
        let mv = m as i32;
        let kv = k as i32;
        let nv = batch_size as i32;
        let nev = n_exp as i32;
        let ktv = k_top as i32;
        let mut params = [
            &pp as *const _ as *mut c_void,
            &ip as *const _ as *mut c_void,
            &xp as *const _ as *mut c_void,
            &yp as *const _ as *mut c_void,
            &mv as *const _ as *mut c_void,
            &kv as *const _ as *mut c_void,
            &nv as *const _ as *mut c_void,
            &nev as *const _ as *mut c_void,
            &ktv as *const _ as *mut c_void,
        ];
        let bytes = batch_size.saturating_mul(k_top).saturating_mul(
            m.saturating_mul(k.div_ceil(128).saturating_mul(68))
                .saturating_add(k.saturating_mul(4))
                .saturating_add(m.saturating_mul(4)),
        );
        let timer = crate::profile::begin_timer(&self.hip, "gemv", func, bytes);
        let result = self.launch_maybe_blob(
            func,
            [
                m.div_ceil(rows_per_block) as u32,
                k_top as u32,
                batch_size as u32,
            ],
            [block_threads, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(pp);
                b.push_ptr(ip);
                b.push_ptr(xp);
                b.push_ptr(yp);
                b.push_i32(mv);
                b.push_i32(kv);
                b.push_i32(nv);
                b.push_i32(nev);
                b.push_i32(ktv);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result?;
        #[cfg(feature = "lab")]
        self.lab_observe_g1(crate::dispatch::LabG1Witness::Down(
            crate::dispatch::LabG1DownBorrow {
                expert_ptrs,
                topk_indices,
                hidden: hidden_batch,
                expert_outputs,
                m,
                k,
                rows: batch_size,
                n_exp,
                k_top,
            },
        ))?;
        Ok(())
    }

    /// Qwen4 qt53 grouped prefill down. K is logical intermediate width and
    /// may be non-multiple-of-128; the F32 parity kernel uses the exact padded
    /// grouped capacity supplied by the sealed preflight.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_mq4g128v2_moe_grouped_top10(
        &mut self,
        expert_ptrs: &GpuTensor,
        expert_tile_ids: &GpuTensor,
        sorted_slot_index: &GpuTensor,
        x_src: &GpuTensor,
        y_grouped: &GpuTensor,
        m: usize,
        k: usize,
        x_row_div: usize,
        grouped_rows: usize,
        x_src_rows: usize,
        n_exp: usize,
    ) -> HipResult<()> {
        // Exact gfx1201 symmetric experts, one X row per pick, 1..=48 tokens: the int8 A8
        // grouped down with the incumbent Y contract; see qwen4_moe_down_a8.rs.
        if self.qwen4_moe_down_a8_applies_grouped(m, k, x_row_div, x_src_rows) {
            self.bind_thread()?;
            require_span(
                y_grouped,
                &[grouped_rows, m, 4],
                "gemm_mq4g128v2_moe_grouped_top10 A8 grouped rows",
            )?;
            require_span(
                x_src,
                &[x_src_rows, k, 4],
                "gemm_mq4g128v2_moe_grouped_top10 A8 activations",
            )?;
            return self.qwen4_moe_down_a8_grouped(
                expert_ptrs,
                expert_tile_ids,
                sorted_slot_index,
                x_src,
                y_grouped,
                m,
                k,
                x_row_div,
                grouped_rows,
                x_src_rows,
                n_exp,
            );
        }
        // gfx1151, >= 512 tokens (x_row_div == 1: one X row per top-10 slot):
        // F16 WMMA grouped down, 8.6 -> 5.4 ms at 1131 tokens.  Not
        // bit-exact (F16 dequant/inputs); gated by KLD against the BF16
        // source like the gate/up arm.
        if x_row_div == 1
            && (self.qwen4_moe_down_wmma_applies(m, k, x_src_rows)
                || crate::gemm::qwen4_moe_down_wmma_35b_applies(
                    self.arch_caps.has_wmma_w32(),
                    self.mq4_experts_planar(),
                    m,
                    k,
                    x_row_div,
                    self.route_rows(x_src_rows),
                ))
        {
            // Uncached: the activation buffer is reused with new contents per layer.
            let xp = self.convert_fp16_x_uncached(x_src, x_src_rows * k)?;
            return self.gemm_mq4g128v2_moe_grouped_wmma_gfx1151(
                expert_ptrs,
                expert_tile_ids,
                sorted_slot_index,
                xp,
                y_grouped,
                m,
                k,
                grouped_rows,
                false,
            );
        }
        let kernel = if crate::gemm::qwen4_moe_down_twin_applies(
            self.arch_caps.is_gfx1151(),
            m,
            k,
            x_row_div,
            x_src_rows,
        ) {
            MoeDownKernel::XsTwin
        } else if self.arch_caps.has_gfx11_plus_simt() && m == 2560 && k == 640 {
            MoeDownKernel::O8R16
        } else {
            MoeDownKernel::Multirow
        };
        self.gemm_mq4g128v2_moe_grouped_top10_with(
            expert_ptrs,
            expert_tile_ids,
            sorted_slot_index,
            x_src,
            y_grouped,
            m,
            k,
            x_row_div,
            grouped_rows,
            x_src_rows,
            n_exp,
            kernel,
        )
    }

    /// Whether the F16 WMMA grouped QT53 down applies (gfx11 WMMA, one X row per
    /// top-10 slot, >= QWEN4_F16_WMMA_MIN_TOKENS tokens, not opted out).
    pub fn qwen4_moe_down_wmma_applies(&self, m: usize, k: usize, x_src_rows: usize) -> bool {
        self.arch_caps.has_wmma_w32()
            // The WMMA down kernel reads the shipped layout only (DESIGN F1).
            && !self.mq4_experts_planar()
            && m == 2560
            && k == 640
            && self.route_rows(x_src_rows) >= 10 * crate::gemm::QWEN4_F16_WMMA_MIN_TOKENS
    }

    /// Whether the 35B-A3B grouped k8 prefill of `tokens` rows runs the F16 WMMA SwiGLU-epilogue
    /// chain ([`crate::gemm::qwen4_moe_wmma_chain_35b_shape`]) on this device: exact gfx1151 or
    /// exact gfx1100 with the BF16-input slot-ops combine object, eager (no Redline recording, no
    /// graph capture). The operand and policy half (dtypes, recipe, call shape, the typed developer
    /// key) is the dispatch decision's.
    pub fn qwen4_moe_wmma_chain_35b_applies(
        &self,
        gate_up: (usize, usize),
        down: (usize, usize),
        k_top: usize,
        tokens: usize,
    ) -> bool {
        crate::gemm::qwen4_moe_wmma_chain_35b_shape(
            crate::gemm::qwen4_moe_wmma_chain_arch(&self.arch_caps),
            self.arch_caps.has_wmma_w32(),
            self.mq4_experts_planar(),
            gate_up,
            down,
            k_top,
            self.route_rows(tokens),
        ) && self.moe_slot_ops_available()
            && !self.replay.is_recording()
            && !self.graphs.capture_mode
    }

    /// Whether a `rows`-row grouped Flash-Next MoE prefill takes the F16 WMMA arm end to
    /// end with SwiGLU in the gate/up epilogue and BF16 grouped down rows (gfx11 BF16-out
    /// entries): the gate/up and down predicates together, `mi % 128 == 0`. The EP
    /// owner-routed prefill on gfx1100 runs exactly this route.
    pub fn qwen4_moe_f16_wmma_grouped_applies(
        &self,
        rows: usize,
        mi: usize,
        hidden: usize,
    ) -> bool {
        self.arch_caps.has_wmma_w32()
            && mi % 128 == 0
            && self.qwen4_moe_gateup_wmma_applies(2 * mi, hidden, rows)
            && self.qwen4_moe_down_wmma_applies(hidden, mi, rows.saturating_mul(10))
    }

    /// [`Gpu::gemm_mq4g128v2_moe_grouped_top10`] on the F16 WMMA route with X
    /// already rotated to F16 (`rotate_x_mq_128_v2_f16`): the route's bytes
    /// without its conversion pass; `bf16_out` stores Y as BF16 bits (RNE) for
    /// the BF16-input combine.  Callers check
    /// [`Gpu::qwen4_moe_down_wmma_applies`].
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_mq4g128v2_moe_grouped_top10_xf16(
        &mut self,
        expert_ptrs: &GpuTensor,
        expert_tile_ids: &GpuTensor,
        sorted_slot_index: &GpuTensor,
        x_f16: &GpuTensor,
        y_grouped: &GpuTensor,
        m: usize,
        k: usize,
        grouped_rows: usize,
        bf16_out: bool,
    ) -> HipResult<()> {
        self.gemm_mq4g128v2_moe_grouped_wmma_gfx1151(
            expert_ptrs,
            expert_tile_ids,
            sorted_slot_index,
            x_f16.buf.as_ptr(),
            y_grouped,
            m,
            k,
            grouped_rows,
            bf16_out,
        )?;
        self.moe_route_census.f16_wmma_down += 1;
        Ok(())
    }

    /// F16 WMMA grouped QT53 down (gfx1151, K % 128 == 0) over F16 X
    /// (`x_f16`, one row per top-10 slot): one 16x16 output tile per wave.
    #[allow(clippy::too_many_arguments)]
    fn gemm_mq4g128v2_moe_grouped_wmma_gfx1151(
        &mut self,
        expert_ptrs: &GpuTensor,
        expert_tile_ids: &GpuTensor,
        sorted_slot_index: &GpuTensor,
        x_f16: *mut c_void,
        y_grouped: &GpuTensor,
        m: usize,
        k: usize,
        grouped_rows: usize,
        bf16_out: bool,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.require_shipped_mq4_experts("gemm_mq4g128v2_moe_grouped_wmma_gfx1151")?;
        require_span(
            y_grouped,
            &[grouped_rows, m, if bf16_out { 2 } else { 4 }],
            "gemm_mq4g128v2_moe_grouped_wmma_gfx1151 grouped rows",
        )?;
        // gfx1151: eight row tiles per workgroup share X through LDS (bitwise
        // the per-wave kernel); M % 128 == 0 on this route's shapes. This
        // launcher is the F16 WMMA MoE route's down GEMM: the Qwen4 prefill
        // dispatch reaches it only when the layer's symmetric IU4 arm is not
        // selected.
        let x8 = bf16_out
            && crate::gemm::qwen4_moe_x_lds_armed(self.arch_caps.is_gfx1151(), false)
            && m.is_multiple_of(128);
        let func = match (x8, bf16_out) {
            (true, _) => "gemm_mq4g128v2_moe_grouped_wmma_gfx1151_x8_bf16out",
            (false, true) => "gemm_mq4g128v2_moe_grouped_wmma_gfx1151_bf16out",
            (false, false) => "gemm_mq4g128v2_moe_grouped_wmma_gfx1151",
        };
        const FUNC: &str = "gemm_mq4g128v2_moe_grouped_wmma_gfx1151";
        self.ensure_kernel(
            FUNC,
            kernels::GEMM_MQ4G128V2_MOE_GROUPED_WMMA_GFX1151_SRC,
            func,
        )?;
        let xp = x_f16;
        let ep = expert_ptrs.buf.as_ptr();
        let tp = expert_tile_ids.buf.as_ptr();
        let sp = sorted_slot_index.buf.as_ptr();
        let yp = y_grouped.buf.as_ptr();
        let mv = m as i32;
        let kv = k as i32;
        let rd = 1i32;
        let gr = grouped_rows as i32;
        let ne = crate::gemm::moe_expert_table_len(expert_ptrs);
        let mut params = [
            &ep as *const _ as *mut c_void,
            &tp as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &xp as *const _ as *mut c_void,
            &yp as *const _ as *mut c_void,
            &mv as *const _ as *mut c_void,
            &kv as *const _ as *mut c_void,
            &rd as *const _ as *mut c_void,
            &gr as *const _ as *mut c_void,
            &ne as *const _ as *mut c_void,
        ];
        let bytes =
            grouped_rows.saturating_mul(m.saturating_mul(4).saturating_add(k.saturating_mul(2)));
        let timer = crate::profile::begin_timer(&self.hip, "gemm", func, bytes);
        let result = self.launch_maybe_blob(
            func,
            if x8 {
                [(m / 128) as u32, grouped_rows.div_ceil(16) as u32, 1]
            } else {
                [m.div_ceil(16) as u32, grouped_rows.div_ceil(16) as u32, 1]
            },
            [if x8 { 256 } else { 32 }, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(ep);
                b.push_ptr(tp);
                b.push_ptr(sp);
                b.push_ptr(xp);
                b.push_ptr(yp);
                b.push_i32(mv);
                b.push_i32(kv);
                b.push_i32(rd);
                b.push_i32(gr);
                b.push_i32(ne);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_mq4g128v2_moe_grouped_top10_with(
        &mut self,
        expert_ptrs: &GpuTensor,
        expert_tile_ids: &GpuTensor,
        sorted_slot_index: &GpuTensor,
        x_src: &GpuTensor,
        y_grouped: &GpuTensor,
        m: usize,
        k: usize,
        x_row_div: usize,
        grouped_rows: usize,
        x_src_rows: usize,
        n_exp: usize,
        kernel: MoeDownKernel,
    ) -> HipResult<()> {
        require_span(
            y_grouped,
            &[grouped_rows, m, 4],
            "gemm_mq4g128v2_moe_grouped_top10 grouped rows",
        )?;
        // DESIGN F1: drop-zero planar experts bind the planar O8R16 twin; the other down arms
        // (X-in-LDS twin, generic multirow) read the shipped layout only and refuse.
        let kernel =
            if self.mq4_experts_planar() {
                match kernel {
                    MoeDownKernel::O8R16 => MoeDownKernel::PlanarO8R16,
                    _ => return Err(hip_bridge::HipError::new(
                        1,
                        "gemm_mq4g128v2_moe_grouped_top10: this arm has no drop-zero planar twin \
                         (only the gfx11+/gfx12 O8R16 arm at M=2560, K=640)",
                    )),
                }
            } else {
                kernel
            };
        // HIPFIRE_QWEN4_MOE_DEAD_STORES (default: skip): the exact gfx1201 O8R16 arms (shipped and F1 planar) leave dead
        // rows (sentinel tiles, pad slots) unwritten; live rows are bitwise the production words.
        let nodz = !self.moe_dead_stores
            && self.arch_caps.is_gfx1201()
            && matches!(kernel, MoeDownKernel::O8R16 | MoeDownKernel::PlanarO8R16);
        self.moe_dead_poison_fill(y_grouped, grouped_rows.saturating_mul(m))?;
        let (func, module, source, grid_x, grid_z, block_x) = match kernel {
            MoeDownKernel::PlanarO8R16 => (
                "gemm_mq4g128v2p_moe_grouped_top10_o8_r16_gfx1201",
                "gemm_mq4g128v2p_moe_grouped_top10_o8_r16_gfx1201",
                kernels::GEMM_MQ4G128V2P_MOE_GROUPED_TOP10_O8_R16_GFX1201_SRC,
                m.div_ceil(8),
                1u32,
                32u32,
            ),
            MoeDownKernel::XsTwin => (
                "gemm_mq4g128v2_moe_grouped_top10_o8_r16_xs4_gfx1151",
                "gemm_mq4g128v2_moe_grouped_top10_o8_r16_xs",
                kernels::GEMM_MQ4G128V2_MOE_GROUPED_TOP10_O8_R16_XS_GFX1151_SRC,
                m.div_ceil(32),
                1u32,
                128u32,
            ),
            MoeDownKernel::O8R16 => (
                "gemm_mq4g128v2_moe_grouped_top10_o8_r16_gfx1151",
                "gemm_mq4g128v2_moe_grouped_top10_o8_r16_gfx1151",
                kernels::GEMM_MQ4G128V2_MOE_GROUPED_TOP10_O8_R16_GFX1151_SRC,
                m.div_ceil(8),
                1u32,
                32u32,
            ),
            MoeDownKernel::Multirow => (
                "gemm_mq4g128v2_moe_grouped_top10_multirow",
                "gemm_mq4g128v2_moe_grouped_top10_multirow",
                kernels::GEMM_MQ4G128V2_MOE_GROUPED_TOP10_MULTIROW_SRC,
                m,
                1u32,
                32u32,
            ),
        };
        let timer_name: &'static str = func;
        let (module_nodz, source_nodz, func_nodz);
        let (module, source, func): (&str, &str, &str) = if nodz {
            module_nodz = format!("{module}_nodz");
            func_nodz = format!("{func}_nodz");
            source_nodz = format!("#define HF_NODZ 1\n#define {func} {func_nodz}\n{source}");
            (&module_nodz, &source_nodz, &func_nodz)
        } else {
            (module, source, func)
        };
        crate::moe_entry_log::moe_entry_receipt("down", func, x_src_rows / 10);
        self.ensure_kernel(module, source, func)?;
        let ep = expert_ptrs.buf.as_ptr();
        let tp = expert_tile_ids.buf.as_ptr();
        let sp = sorted_slot_index.buf.as_ptr();
        let xp = x_src.buf.as_ptr();
        let yp = y_grouped.buf.as_ptr();
        let mv = m as i32;
        let kv = k as i32;
        let rd = x_row_div as i32;
        let gr = grouped_rows as i32;
        let xr = x_src_rows as i32;
        let ne = n_exp as i32;
        let mut params = [
            &ep as *const _ as *mut c_void,
            &tp as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &xp as *const _ as *mut c_void,
            &yp as *const _ as *mut c_void,
            &mv as *const _ as *mut c_void,
            &kv as *const _ as *mut c_void,
            &rd as *const _ as *mut c_void,
            &gr as *const _ as *mut c_void,
            &xr as *const _ as *mut c_void,
            &ne as *const _ as *mut c_void,
        ];
        let bytes =
            grouped_rows.saturating_mul(m.saturating_mul(4).saturating_add(k.saturating_mul(4)));
        let timer = crate::profile::begin_timer(&self.hip, "gemm", timer_name, bytes);
        let result = self.launch_maybe_blob(
            func,
            [grid_x as u32, grouped_rows.div_ceil(16) as u32, grid_z],
            [block_x, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(ep);
                b.push_ptr(tp);
                b.push_ptr(sp);
                b.push_ptr(xp);
                b.push_ptr(yp);
                b.push_i32(mv);
                b.push_i32(kv);
                b.push_i32(rd);
                b.push_i32(gr);
                b.push_i32(xr);
                b.push_i32(ne);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Flash-Next expert-parallel balanced ownership (one 512-thread workgroup;
    /// the certified builder kernel [`QWEN4_EP_OWNER_ASSIGN_PM_SYMBOL`], whose
    /// output bytes are [`qwen4_ep_owner_map`]'s). gfx1201 only: EP runs on
    /// gfx1201, any other device fails closed (there is no hipcc fallback).
    ///
    /// Reads the call's `slots` routed ids from `topk_indices` (i32 bit
    /// patterns, slot order) and rewrites all [`QWEN4_EP_OWNER_EXPERTS`] entries
    /// of the rank's live gate/up and down pointer tables
    /// ([`Qwen4EpOwnerTables`]) plus `slots` entries of `slot_owner`.
    /// Stream-ordered on the active stream; the next launcher reading the live
    /// tables must follow it on the same stream.
    pub fn qwen4_ep_owner_assign(
        &mut self,
        topk_indices: &GpuTensor,
        slots: usize,
        ranks: usize,
        self_rank: usize,
        tables: &Qwen4EpOwnerTables,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let refuse = |what: &str| {
            Err(hip_bridge::HipError::new(
                0,
                &format!("qwen4_ep_owner_assign: {what}"),
            ))
        };
        if !qwen4_ep_owner_assign_pm_arch(&self.arch) {
            return refuse(&format!(
                "the balanced-ownership kernel is a gfx1201 builder module (device is {}); no hipcc fallback",
                self.arch
            ));
        }
        if !(2..=QWEN4_EP_OWNER_ASSIGN_MAX_RANKS).contains(&ranks) || self_rank >= ranks {
            return refuse(&format!(
                "ranks must be 2..={QWEN4_EP_OWNER_ASSIGN_MAX_RANKS} and self_rank < ranks"
            ));
        }
        if slots == 0 || slots > QWEN4_EP_OWNER_EXPERTS {
            return refuse("slots must be 1..=512");
        }
        if topk_indices.buf.size() < slots * std::mem::size_of::<i32>() {
            return refuse("topk_indices holds fewer than `slots` ids");
        }
        if !tables.is_complete() {
            return refuse("a table address is null");
        }
        self.ensure_embedded_kernel(
            QWEN4_EP_OWNER_ASSIGN_PM_MODULE,
            kernels::QWEN4_EP_OWNER_ASSIGN_PM_GFX1201,
            QWEN4_EP_OWNER_ASSIGN_PM_SYMBOL,
        )?;
        let ids = topk_indices.buf.as_ptr();
        let full_gate_up = tables.full_gate_up as *mut c_void;
        let full_down = tables.full_down as *mut c_void;
        let live_gate_up = tables.live_gate_up as *mut c_void;
        let live_down = tables.live_down as *mut c_void;
        let slot_owner = tables.slot_owner as *mut c_void;
        let dummy_gate_up = tables.dummy_gate_up as u64;
        let dummy_down = tables.dummy_down as u64;
        let slots_i32 = slots as i32;
        let ranks_i32 = ranks as i32;
        let self_i32 = self_rank as i32;
        let mut params = [
            &ids as *const _ as *mut c_void,
            &full_gate_up as *const _ as *mut c_void,
            &full_down as *const _ as *mut c_void,
            &live_gate_up as *const _ as *mut c_void,
            &live_down as *const _ as *mut c_void,
            &slot_owner as *const _ as *mut c_void,
            &dummy_gate_up as *const _ as *mut c_void,
            &dummy_down as *const _ as *mut c_void,
            &slots_i32 as *const _ as *mut c_void,
            &ranks_i32 as *const _ as *mut c_void,
            &self_i32 as *const _ as *mut c_void,
        ];
        let bytes = QWEN4_EP_OWNER_EXPERTS * 8 * 4 + slots * 8;
        let timer = crate::profile::begin_timer(
            &self.hip,
            "elementwise",
            QWEN4_EP_OWNER_ASSIGN_PM_SYMBOL,
            bytes,
        );
        let result = self.launch_maybe_blob(
            QWEN4_EP_OWNER_ASSIGN_PM_SYMBOL,
            [1, 1, 1],
            [QWEN4_EP_OWNER_EXPERTS as u32, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(ids);
                b.push_ptr(full_gate_up);
                b.push_ptr(full_down);
                b.push_ptr(live_gate_up);
                b.push_ptr(live_down);
                b.push_ptr(slot_owner);
                b.push_u64(dummy_gate_up);
                b.push_u64(dummy_down);
                b.push_i32(slots_i32);
                b.push_i32(ranks_i32);
                b.push_i32(self_i32);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// Pinned-owner variant of [`Self::qwen4_ep_owner_assign`] (the certified builder kernel
    /// [`QWEN4_EP_OWNER_ASSIGN_PINNED_PM_SYMBOL`], whose output bytes are
    /// [`qwen4_ep_owner_map_pinned`]'s). gfx1201 only, like the unpinned launcher.
    ///
    /// `pins` is a device `u8[512]`: per expert the owner rank it is pinned to, or
    /// [`QWEN4_EP_OWNER_PIN_FREE`] (`0xFF`). A routed pinned expert is owned by its pin; the routed
    /// free experts are dealt `idx_free % ranks` in ascending id order (`idx_free` counts routed
    /// free experts only); `live_*` and `slot_owner` derive from those owners exactly as in the
    /// unpinned law. With all pins `0xFF` every output byte equals the unpinned launcher's.
    ///
    /// Pin validity (`0xFF` or `< ranks`, see [`qwen4_ep_owner_pins_check`]) is the caller's
    /// host-side check of its host copy: the launcher holds only the device tensor (reading it back
    /// would stall the stream). The kernel is safe on an unchecked table: a byte `>= ranks` other
    /// than `0xFF` is treated as free, never as an out-of-range owner.
    /// Stream-ordered on the active stream; the next launcher reading the live tables, and any
    /// later writer of `pins`, must follow it on the same stream.
    pub fn qwen4_ep_owner_assign_pinned(
        &mut self,
        topk_indices: &GpuTensor,
        slots: usize,
        ranks: usize,
        self_rank: usize,
        tables: &Qwen4EpOwnerTables,
        pins: &GpuTensor,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let refuse = |what: &str| {
            Err(hip_bridge::HipError::new(
                0,
                &format!("qwen4_ep_owner_assign_pinned: {what}"),
            ))
        };
        if !qwen4_ep_owner_assign_pm_arch(&self.arch) {
            return refuse(&format!(
                "the pinned-ownership kernel is a gfx1201 builder module (device is {}); no hipcc fallback",
                self.arch
            ));
        }
        if !(2..=QWEN4_EP_OWNER_ASSIGN_MAX_RANKS).contains(&ranks) || self_rank >= ranks {
            return refuse(&format!(
                "ranks must be 2..={QWEN4_EP_OWNER_ASSIGN_MAX_RANKS} and self_rank < ranks"
            ));
        }
        if slots == 0 || slots > QWEN4_EP_OWNER_EXPERTS {
            return refuse("slots must be 1..=512");
        }
        if topk_indices.buf.size() < slots * std::mem::size_of::<i32>() {
            return refuse("topk_indices holds fewer than `slots` ids");
        }
        if pins.buf.size() < QWEN4_EP_OWNER_EXPERTS {
            return refuse("pins holds fewer than 512 bytes");
        }
        if !tables.is_complete() {
            return refuse("a table address is null");
        }
        self.ensure_embedded_kernel(
            QWEN4_EP_OWNER_ASSIGN_PINNED_PM_MODULE,
            kernels::QWEN4_EP_OWNER_ASSIGN_PINNED_PM_GFX1201,
            QWEN4_EP_OWNER_ASSIGN_PINNED_PM_SYMBOL,
        )?;
        let ids = topk_indices.buf.as_ptr();
        let full_gate_up = tables.full_gate_up as *mut c_void;
        let full_down = tables.full_down as *mut c_void;
        let live_gate_up = tables.live_gate_up as *mut c_void;
        let live_down = tables.live_down as *mut c_void;
        let slot_owner = tables.slot_owner as *mut c_void;
        let dummy_gate_up = tables.dummy_gate_up as u64;
        let dummy_down = tables.dummy_down as u64;
        let pins_ptr = pins.buf.as_ptr();
        let slots_i32 = slots as i32;
        let ranks_i32 = ranks as i32;
        let self_i32 = self_rank as i32;
        let mut params = [
            &ids as *const _ as *mut c_void,
            &full_gate_up as *const _ as *mut c_void,
            &full_down as *const _ as *mut c_void,
            &live_gate_up as *const _ as *mut c_void,
            &live_down as *const _ as *mut c_void,
            &slot_owner as *const _ as *mut c_void,
            &dummy_gate_up as *const _ as *mut c_void,
            &dummy_down as *const _ as *mut c_void,
            &slots_i32 as *const _ as *mut c_void,
            &ranks_i32 as *const _ as *mut c_void,
            &self_i32 as *const _ as *mut c_void,
            &pins_ptr as *const _ as *mut c_void,
        ];
        let bytes = QWEN4_EP_OWNER_EXPERTS * 9 * 4 + slots * 8;
        let timer = crate::profile::begin_timer(
            &self.hip,
            "elementwise",
            QWEN4_EP_OWNER_ASSIGN_PINNED_PM_SYMBOL,
            bytes,
        );
        let result = self.launch_maybe_blob(
            QWEN4_EP_OWNER_ASSIGN_PINNED_PM_SYMBOL,
            [1, 1, 1],
            [QWEN4_EP_OWNER_EXPERTS as u32, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(ids);
                b.push_ptr(full_gate_up);
                b.push_ptr(full_down);
                b.push_ptr(live_gate_up);
                b.push_ptr(live_down);
                b.push_ptr(slot_owner);
                b.push_u64(dummy_gate_up);
                b.push_u64(dummy_down);
                b.push_i32(slots_i32);
                b.push_i32(ranks_i32);
                b.push_i32(self_i32);
                // `pins` is the 8-byte-aligned pointer at 80; the blob pads the 4 bytes at 76.
                b.push_ptr(pins_ptr);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
}

/// Experts per layer `qwen4_ep_owner_assign` handles (Flash-Next's 512; one
/// thread each).
pub const QWEN4_EP_OWNER_EXPERTS: usize = 512;

/// Module key of the embedded certified builder (PeaceMaker) image of
/// [`Gpu::qwen4_ep_owner_assign`] (`peacemaker-isa emit --kernel
/// qwen4_ep_owner_assign_pm --arch gfx1201`).
pub const QWEN4_EP_OWNER_ASSIGN_PM_MODULE: &str = "qwen4_ep_owner_assign_pm_gfx1201";
/// Device symbol of the builder kernel.
pub const QWEN4_EP_OWNER_ASSIGN_PM_SYMBOL: &str = "qwen4_ep_owner_assign_pm_gfx1201";
/// Module key of the embedded certified builder (PeaceMaker) image of
/// [`Gpu::qwen4_ep_owner_assign_pinned`] (`peacemaker-isa emit --kernel
/// qwen4_ep_owner_assign_pinned_pm --arch gfx1201`).
pub const QWEN4_EP_OWNER_ASSIGN_PINNED_PM_MODULE: &str = "qwen4_ep_owner_assign_pinned_pm_gfx1201";
/// Device symbol of the pinned builder kernel.
pub const QWEN4_EP_OWNER_ASSIGN_PINNED_PM_SYMBOL: &str = "qwen4_ep_owner_assign_pinned_pm_gfx1201";

/// The balanced-ownership kernel ships as a gfx1201 builder module only
/// (expert parallelism is a gfx1201 feature); every other device refuses.
pub fn qwen4_ep_owner_assign_pm_arch(arch: &str) -> bool {
    arch == "gfx1201"
}

/// Largest rank count the certified balanced-ownership kernel covers (its
/// contract is `2..=4` ranks); larger EP degrees run the exact static split.
pub const QWEN4_EP_OWNER_ASSIGN_MAX_RANKS: usize = 4;

/// Module key (and device symbol: the builder names both alike) of the embedded certified
/// builder (PeaceMaker) image of [`Gpu::ep_tile_mask`] (`peacemaker-isa emit --kernel
/// ep_tile_mask_pm --arch gfx1201|gfx1100`).
pub const EP_TILE_MASK_PM_GFX1201_SYMBOL: &str = "ep_tile_mask_pm_gfx1201";
pub const EP_TILE_MASK_PM_GFX1100_SYMBOL: &str = "ep_tile_mask_pm_gfx1100";
/// Module key / device symbol of the two-rank specialization of
/// [`Gpu::ep_gather_grouped_rows_by_tile_owner`] (`peacemaker-isa emit --kernel
/// ep_gather_grouped_rows_by_tile_owner_pm --arch gfx1201|gfx1100`; one peer base, 48-byte
/// kernarg).
pub const EP_TILE_PULL_PM_GFX1201_SYMBOL: &str = "ep_gather_grouped_rows_by_tile_owner_pm_gfx1201";
pub const EP_TILE_PULL_PM_GFX1100_SYMBOL: &str = "ep_gather_grouped_rows_by_tile_owner_pm_gfx1100";
/// Module key / device symbol of the rank-generic specialization of
/// [`Gpu::ep_gather_grouped_rows_by_tile_owner`] (`peacemaker-isa emit --kernel
/// ep_gather_grouped_rows_by_tile_owner_n8_pm --arch gfx1201|gfx1100`; eight source bases,
/// 104-byte kernarg).
pub const EP_TILE_PULL_N8_PM_GFX1201_SYMBOL: &str =
    "ep_gather_grouped_rows_by_tile_owner_n8_pm_gfx1201";
pub const EP_TILE_PULL_N8_PM_GFX1100_SYMBOL: &str =
    "ep_gather_grouped_rows_by_tile_owner_n8_pm_gfx1100";
/// Largest rank count of the tile pull (the N8 kernarg's source slots).
pub const EP_TILE_PULL_MAX_RANKS: usize = 8;

/// The tile mask/pull builder kernels exist for exactly gfx1100 and gfx1201. The balanced
/// owner assignment stays gfx1201-only ([`qwen4_ep_owner_assign_pm_arch`]).
pub fn ep_tile_pm_arch(arch: &str) -> bool {
    matches!(arch, "gfx1100" | "gfx1201")
}

/// Embedded image and device symbol (also the module key) of the tile mask for `arch`.
fn ep_tile_mask_kernel(arch: &str) -> Option<(&'static [u8], &'static str)> {
    match arch {
        "gfx1201" => Some((
            kernels::EP_TILE_MASK_PM_GFX1201,
            EP_TILE_MASK_PM_GFX1201_SYMBOL,
        )),
        "gfx1100" => Some((
            kernels::EP_TILE_MASK_PM_GFX1100,
            EP_TILE_MASK_PM_GFX1100_SYMBOL,
        )),
        _ => None,
    }
}

/// Embedded image and device symbol (also the module key) of the tile pull for `arch`:
/// the two-rank kernel for `ranks == 2`, the eight-slot rank-generic one for `3..=8`.
fn ep_tile_pull_kernel(arch: &str, ranks: usize) -> Option<(&'static [u8], &'static str)> {
    match (arch, ranks == 2) {
        ("gfx1201", true) => Some((
            kernels::EP_TILE_PULL_PM_GFX1201,
            EP_TILE_PULL_PM_GFX1201_SYMBOL,
        )),
        ("gfx1100", true) => Some((
            kernels::EP_TILE_PULL_PM_GFX1100,
            EP_TILE_PULL_PM_GFX1100_SYMBOL,
        )),
        ("gfx1201", false) => Some((
            kernels::EP_TILE_PULL_N8_PM_GFX1201,
            EP_TILE_PULL_N8_PM_GFX1201_SYMBOL,
        )),
        ("gfx1100", false) => Some((
            kernels::EP_TILE_PULL_N8_PM_GFX1100,
            EP_TILE_PULL_N8_PM_GFX1100_SYMBOL,
        )),
        _ => None,
    }
}

/// Grouped rows of one tile (the symmetric IU4 GEMMs' `m` tile).
pub const EP_TILE_ROWS: usize = 16;
/// Threads (tiles) per workgroup of the mask kernel.
const EP_TILE_MASK_BLOCK: u32 = 256;
/// uint4 moved per workgroup trip of the pull kernel; a tile is a multiple of it.
const EP_TILE_PULL_TRIP_U4: usize = 1024;

impl Gpu {
    /// Owner-routed chunk MoE tile mask: write a COPY of
    /// the grouped-GEMM tile ids, `tile_ids_owned[t] = tile_ids[t]` when the tile's expert is
    /// owned by `rank` (`owner_table[tile_ids[t]] == rank`, an i32 per expert) and `-1`
    /// otherwise (the padding sentinel included). `tile_ids` is never written. One thread per
    /// tile over `tiles`, the certified builder kernel ([`EP_TILE_MASK_PM_GFX1201_SYMBOL`] /
    /// [`EP_TILE_MASK_PM_GFX1100_SYMBOL`]); gfx1100 and gfx1201 only
    /// (there is no hipcc fallback). Stream-ordered on the active stream.
    pub fn ep_tile_mask(
        &mut self,
        tile_ids: &GpuTensor,
        tile_ids_owned: &GpuTensor,
        owner_table: &GpuTensor,
        tiles: usize,
        n_experts: usize,
        rank: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let refuse = |what: &str| {
            Err(hip_bridge::HipError::new(
                0,
                &format!("ep_tile_mask: {what}"),
            ))
        };
        let Some((mask_image, mask_symbol)) =
            ep_tile_mask_kernel(&self.arch).filter(|_| ep_tile_pm_arch(&self.arch))
        else {
            return refuse(&format!(
                "the tile mask is a gfx1100/gfx1201 builder module (device is {}); no hipcc fallback",
                self.arch
            ));
        };
        let word = std::mem::size_of::<i32>();
        if tiles == 0
            || i32::try_from(tiles).is_err()
            || n_experts == 0
            || i32::try_from(n_experts).is_err()
        {
            return refuse("need 0 < tiles and 0 < n_experts, both within i32");
        }
        if rank > i32::MAX as usize {
            return refuse("rank exceeds i32");
        }
        if tile_ids.buf.size() < tiles * word || tile_ids_owned.buf.size() < tiles * word {
            return refuse("tile id buffers hold fewer than `tiles` words");
        }
        if owner_table.buf.size() < n_experts * word {
            return refuse("owner table holds fewer than `n_experts` words");
        }
        if tile_ids.buf.as_ptr() == tile_ids_owned.buf.as_ptr() {
            return refuse("the owned copy must not alias the source tile ids");
        }
        self.ensure_embedded_kernel(mask_symbol, mask_image, mask_symbol)?;
        let ids = tile_ids.buf.as_ptr();
        let owned = tile_ids_owned.buf.as_ptr();
        let table = owner_table.buf.as_ptr();
        let (tiles_i32, experts_i32, rank_i32) = (tiles as i32, n_experts as i32, rank as i32);
        let mut params = [
            &ids as *const _ as *mut c_void,
            &owned as *const _ as *mut c_void,
            &table as *const _ as *mut c_void,
            &tiles_i32 as *const _ as *mut c_void,
            &experts_i32 as *const _ as *mut c_void,
            &rank_i32 as *const _ as *mut c_void,
        ];
        let timer =
            crate::profile::begin_timer(&self.hip, "elementwise", mask_symbol, tiles * word * 2);
        let result = self.launch_maybe_blob(
            mask_symbol,
            [(tiles as u32).div_ceil(EP_TILE_MASK_BLOCK), 1, 1],
            [EP_TILE_MASK_BLOCK, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(ids);
                b.push_ptr(owned);
                b.push_ptr(table);
                b.push_i32(tiles_i32);
                b.push_i32(experts_i32);
                b.push_i32(rank_i32);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Owner-routed chunk MoE tile pull: for every live tile whose expert another rank owns
    /// (`0 <= tile_ids[t] < n_experts` and `owner_table[tile_ids[t]] != rank`), copy the
    /// tile's [`EP_TILE_ROWS`] grouped rows (`row_u4` uint4 each) of the OWNER's grouped-rows
    /// buffer, the virtual address `sources[owner_table[tile_ids[t]]]` (peer-mapped device
    /// memory), onto the same rows of `dst`. `ranks` (2..=8, host validation only, not a
    /// kernel argument) bounds the slots in use; `sources[rank]` may be `dst`'s own address
    /// (the local slot is never read), every other slot below `ranks` must be a mapped peer
    /// base; slots from `ranks` up are passed as zero. Two certified specializations behind
    /// this one API, selected by `ranks` inside the launcher: `ranks == 2` launches the
    /// two-rank kernel ([`EP_TILE_PULL_PM_GFX1201_SYMBOL`] / [`EP_TILE_PULL_PM_GFX1100_SYMBOL`])
    /// with the one peer base `sources[1 - rank]` (the only other valid owner; 48-byte kernarg,
    /// no owner range check); `ranks` in `3..=8` launches the rank-generic kernel
    /// ([`EP_TILE_PULL_N8_PM_GFX1201_SYMBOL`] / [`EP_TILE_PULL_N8_PM_GFX1100_SYMBOL`], 104-byte
    /// kernarg) with all eight slots. Rows of owned tiles, of the padding
    /// tail and of workgroups past `tiles` are never written. Bit-exact uint4 copy, gfx1100
    /// and gfx1201 only. Stream-ordered on the active stream; the caller orders it after every
    /// peer's producer event.
    #[allow(clippy::too_many_arguments)]
    pub fn ep_gather_grouped_rows_by_tile_owner(
        &mut self,
        tile_ids: &GpuTensor,
        owner_table: &GpuTensor,
        sources: [usize; EP_TILE_PULL_MAX_RANKS],
        dst: &GpuTensor,
        tiles: usize,
        n_experts: usize,
        ranks: usize,
        rank: usize,
        row_u4: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let refuse = |what: &str| {
            Err(hip_bridge::HipError::new(
                0,
                &format!("ep_gather_grouped_rows_by_tile_owner: {what}"),
            ))
        };
        if !ep_tile_pm_arch(&self.arch) {
            return refuse(&format!(
                "the tile pull is a gfx1100/gfx1201 builder module (device is {}); no hipcc fallback",
                self.arch
            ));
        }
        let word = std::mem::size_of::<i32>();
        if !(2..=EP_TILE_PULL_MAX_RANKS).contains(&ranks) || rank >= ranks {
            return refuse("ranks must be 2..=8 and rank below ranks");
        }
        if tiles == 0
            || n_experts == 0
            || sources
                .iter()
                .enumerate()
                .any(|(r, &base)| r < ranks && r != rank && base == 0)
        {
            return refuse("need tiles > 0, n_experts > 0 and a base for every peer rank");
        }
        let tile_u4 = EP_TILE_ROWS.checked_mul(row_u4).unwrap_or(0);
        if tile_u4 == 0 || tile_u4 % EP_TILE_PULL_TRIP_U4 != 0 {
            return refuse("a tile must be a non-zero multiple of 1024 uint4");
        }
        let tile_bytes = tile_u4 * 16;
        let span = tiles
            .checked_mul(tile_bytes)
            .filter(|&span| span <= u32::MAX as usize);
        let Some(span) = span else {
            return refuse("tiles * tile bytes must fit 32 bits");
        };
        if i32::try_from(tiles).is_err()
            || i32::try_from(n_experts).is_err()
            || i32::try_from(tile_u4).is_err()
        {
            return refuse("an extent exceeds i32");
        }
        if tile_ids.buf.size() < tiles * word {
            return refuse("tile_ids holds fewer than `tiles` words");
        }
        if owner_table.buf.size() < n_experts * word {
            return refuse("owner table holds fewer than `n_experts` words");
        }
        if dst.buf.size() < span {
            return refuse("the destination holds fewer than `tiles` tiles");
        }
        for (r, &base) in sources.iter().enumerate().take(ranks) {
            if r != rank && base == dst.buf.as_ptr() as usize {
                return refuse("a peer source is this rank's own buffer");
            }
        }
        let Some((image, symbol)) = ep_tile_pull_kernel(&self.arch, ranks) else {
            return refuse("no tile pull kernel for this device");
        };
        self.ensure_embedded_kernel(symbol, image, symbol)?;
        let ids = tile_ids.buf.as_ptr();
        let table = owner_table.buf.as_ptr();
        // N8: slots past `ranks` are never named by a valid owner table: pass them as null.
        // EP2: the only other valid owner is the peer, `sources[1 - rank]`.
        let srcs: [*mut c_void; EP_TILE_PULL_MAX_RANKS] = std::array::from_fn(|r| {
            if r < ranks {
                sources[r] as *mut c_void
            } else {
                std::ptr::null_mut()
            }
        });
        let peer = srcs[rank ^ 1];
        let out = dst.buf.as_ptr();
        let (experts_i32, rank_i32, tile_u4_i32, tiles_i32) =
            (n_experts as i32, rank as i32, tile_u4 as i32, tiles as i32);
        // EP2 kernarg (48 B): ids, table, peer, dst, n_experts, rank, tile_u4, tiles (params[..8]).
        // N8 kernarg (104 B): ids@0, table@8, src0..src7@16..72, dst@80, n_experts@88, rank@92,
        // tile_u4@96, tiles@100 (params[..15]).
        let mut params = [std::ptr::null_mut::<c_void>(); 15];
        let used = if ranks == 2 {
            params[..8].copy_from_slice(&[
                &ids as *const _ as *mut c_void,
                &table as *const _ as *mut c_void,
                &peer as *const _ as *mut c_void,
                &out as *const _ as *mut c_void,
                &experts_i32 as *const _ as *mut c_void,
                &rank_i32 as *const _ as *mut c_void,
                &tile_u4_i32 as *const _ as *mut c_void,
                &tiles_i32 as *const _ as *mut c_void,
            ]);
            8
        } else {
            params[0] = &ids as *const _ as *mut c_void;
            params[1] = &table as *const _ as *mut c_void;
            for (slot, src) in params[2..10].iter_mut().zip(srcs.iter()) {
                *slot = src as *const _ as *mut c_void;
            }
            params[10] = &out as *const _ as *mut c_void;
            params[11] = &experts_i32 as *const _ as *mut c_void;
            params[12] = &rank_i32 as *const _ as *mut c_void;
            params[13] = &tile_u4_i32 as *const _ as *mut c_void;
            params[14] = &tiles_i32 as *const _ as *mut c_void;
            15
        };
        let timer = crate::profile::begin_timer(&self.hip, "elementwise", symbol, span);
        let result = self.launch_maybe_blob(
            symbol,
            [tiles as u32, 1, 1],
            [256, 1, 1],
            0,
            &mut params[..used],
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(ids);
                b.push_ptr(table);
                if ranks == 2 {
                    b.push_ptr(peer);
                } else {
                    for src in srcs {
                        b.push_ptr(src);
                    }
                }
                b.push_ptr(out);
                b.push_i32(experts_i32);
                b.push_i32(rank_i32);
                b.push_i32(tile_u4_i32);
                b.push_i32(tiles_i32);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
}

/// Device addresses [`Gpu::qwen4_ep_owner_assign`] reads and writes for one
/// layer of one rank. `full_*` are the layer's read-only full pointer tables
/// (512 `u64` each), `live_*` the rank's tables the routed producers read
/// (rewritten whole per call), `slot_owner` the i32 owner of each slot, and
/// `dummy_*` this rank's zero dummy expert (gate/up, down).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen4EpOwnerTables {
    pub full_gate_up: usize,
    pub full_down: usize,
    pub live_gate_up: usize,
    pub live_down: usize,
    pub slot_owner: usize,
    pub dummy_gate_up: usize,
    pub dummy_down: usize,
}

impl Qwen4EpOwnerTables {
    /// Every address is set (a null one would be dereferenced on the device).
    pub fn is_complete(&self) -> bool {
        [
            self.full_gate_up,
            self.full_down,
            self.live_gate_up,
            self.live_down,
            self.slot_owner,
            self.dummy_gate_up,
            self.dummy_down,
        ]
        .iter()
        .all(|&address| address != 0)
    }
}

/// Host reference of `qwen4_ep_owner_assign`: deal the call's distinct routed
/// experts to `ranks` alternately in ascending expert-id order.
///
/// Returns `(owner per expert, owner per slot)`: `owners[e]` is
/// `Some(idx(e) % ranks)` for a routed expert (`idx` = number of routed
/// experts with a smaller id) and `None` for an expert no slot routes to;
/// `slot_owners[s]` is the owner of `ids[s]`, `-1` for a negative or
/// out-of-range id. Pure integer arithmetic: the same on every rank for the
/// same replicated ids, and per-rank distinct-expert counts differ by at most
/// one.
pub fn qwen4_ep_owner_map(
    ids: &[i32],
    n_exp: usize,
    ranks: usize,
) -> (Vec<Option<usize>>, Vec<i32>) {
    assert!(ranks >= 1, "qwen4_ep_owner_map: ranks must be at least 1");
    let in_range = |id: i32| usize::try_from(id).ok().filter(|&expert| expert < n_exp);
    let mut routed = vec![false; n_exp];
    for &id in ids {
        if let Some(expert) = in_range(id) {
            routed[expert] = true;
        }
    }
    let mut owners = vec![None; n_exp];
    let mut dealt = 0usize;
    for (expert, &is_routed) in routed.iter().enumerate() {
        if is_routed {
            owners[expert] = Some(dealt % ranks);
            dealt += 1;
        }
    }
    let slot_owners = ids
        .iter()
        .map(|&id| {
            in_range(id)
                .and_then(|expert| owners[expert])
                .map_or(-1, |owner| owner as i32)
        })
        .collect();
    (owners, slot_owners)
}

/// Pin byte of an expert the pinned assignment may place freely.
pub const QWEN4_EP_OWNER_PIN_FREE: u8 = 0xFF;

/// Host-side validation of a pin table for [`Gpu::qwen4_ep_owner_assign_pinned`]: exactly
/// [`QWEN4_EP_OWNER_EXPERTS`] bytes, each [`QWEN4_EP_OWNER_PIN_FREE`] or an owner rank `< ranks`.
/// The device kernel never trusts a pin: a byte `>= ranks` that is not `0xFF` is treated as free,
/// so a table that fails this check cannot index out of range, but it is a caller bug and the
/// code that fills the device table from its host copy MUST refuse it here (the launcher holds
/// only the device tensor and cannot read it back without stalling the stream).
pub fn qwen4_ep_owner_pins_check(pins: &[u8], ranks: usize) -> Result<(), String> {
    if pins.len() != QWEN4_EP_OWNER_EXPERTS {
        return Err(format!(
            "pins hold {} bytes, expected {QWEN4_EP_OWNER_EXPERTS}",
            pins.len()
        ));
    }
    match pins
        .iter()
        .enumerate()
        .find(|&(_, &pin)| pin != QWEN4_EP_OWNER_PIN_FREE && usize::from(pin) >= ranks)
    {
        Some((expert, pin)) => Err(format!(
            "expert {expert} pinned to rank {pin}, but only {ranks} ranks (a free expert is 0xFF)"
        )),
        None => Ok(()),
    }
}

/// Host reference of `qwen4_ep_owner_assign_pinned` (the byte twin of the kernel): `owners[e]`
/// for a routed expert is its pin when `pins[e]` is a rank (`< ranks`, not `0xFF`), otherwise
/// `idx_free(e) % ranks` with `idx_free(e)` the number of routed FREE experts with a smaller id
/// (a pin byte `>= ranks` other than `0xFF` is treated as free, as on the device); `None` for an
/// expert no slot routes to. `slot_owners[s]` is the owner of `ids[s]`, `-1` for a negative or
/// out-of-range id. With every pin [`QWEN4_EP_OWNER_PIN_FREE`] the result equals
/// [`qwen4_ep_owner_map`]. `pins.len()` must equal `n_exp`.
pub fn qwen4_ep_owner_map_pinned(
    ids: &[i32],
    n_exp: usize,
    ranks: usize,
    pins: &[u8],
) -> (Vec<Option<usize>>, Vec<i32>) {
    assert!(
        ranks >= 1,
        "qwen4_ep_owner_map_pinned: ranks must be at least 1"
    );
    assert_eq!(
        pins.len(),
        n_exp,
        "qwen4_ep_owner_map_pinned: one pin byte per expert"
    );
    let in_range = |id: i32| usize::try_from(id).ok().filter(|&expert| expert < n_exp);
    let mut routed = vec![false; n_exp];
    for &id in ids {
        if let Some(expert) = in_range(id) {
            routed[expert] = true;
        }
    }
    let mut owners = vec![None; n_exp];
    let mut dealt = 0usize;
    for (expert, &is_routed) in routed.iter().enumerate() {
        if !is_routed {
            continue;
        }
        let pin = usize::from(pins[expert]);
        if pins[expert] != QWEN4_EP_OWNER_PIN_FREE && pin < ranks {
            owners[expert] = Some(pin);
        } else {
            owners[expert] = Some(dealt % ranks);
            dealt += 1;
        }
    }
    let slot_owners = ids
        .iter()
        .map(|&id| {
            in_range(id)
                .and_then(|expert| owners[expert])
                .map_or(-1, |owner| owner as i32)
        })
        .collect();
    (owners, slot_owners)
}

#[cfg(test)]
mod owner_map_tests {
    use super::*;

    const EXPERTS: usize = QWEN4_EP_OWNER_EXPERTS;

    fn distinct_per_rank(owners: &[Option<usize>], ranks: usize) -> Vec<usize> {
        let mut counts = vec![0usize; ranks];
        for owner in owners.iter().flatten() {
            counts[*owner] += 1;
        }
        counts
    }

    fn lcg(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        *state >> 33
    }

    #[test]
    fn decode_ten_slots_alternate_in_ascending_id_order() {
        // Routed ids sorted: 3, 17, 40, 41, 100, 200, 201, 300, 449, 511.
        let ids = [200, 3, 511, 41, 17, 449, 300, 40, 201, 100];
        let (owners, slots) = qwen4_ep_owner_map(&ids, EXPERTS, 2);
        let sorted = [3, 17, 40, 41, 100, 200, 201, 300, 449, 511];
        for (position, expert) in sorted.iter().enumerate() {
            assert_eq!(owners[*expert], Some(position % 2), "expert {expert}");
        }
        assert_eq!(owners.iter().flatten().count(), 10);
        assert_eq!(distinct_per_rank(&owners, 2), vec![5, 5]);
        for (slot, id) in ids.iter().enumerate() {
            assert_eq!(slots[slot], owners[*id as usize].unwrap() as i32);
        }
        // Four ranks: 3, 3, 2, 2.
        let (owners4, _) = qwen4_ep_owner_map(&ids, EXPERTS, 4);
        assert_eq!(distinct_per_rank(&owners4, 4), vec![3, 3, 2, 2]);
        for (position, expert) in sorted.iter().enumerate() {
            assert_eq!(owners4[*expert], Some(position % 4), "expert {expert}");
        }
    }

    #[test]
    fn static_modulo_would_skew_where_the_map_balances() {
        // Ten even experts: `e % 2` puts all ten on rank 0.
        let ids: Vec<i32> = (0..10).map(|j| 2 * j * 7).collect();
        let (owners, _) = qwen4_ep_owner_map(&ids, EXPERTS, 2);
        assert_eq!(distinct_per_rank(&owners, 2), vec![5, 5]);
    }

    #[test]
    fn verify_forty_slots_with_repeats_share_one_owner_per_expert() {
        // Four rows of ten slots; experts repeat across rows.
        let mut ids = Vec::new();
        for row in 0..4i32 {
            for j in 0..10i32 {
                ids.push((j * 37 + row * 11) % 90);
            }
        }
        for ranks in [2usize, 4] {
            let (owners, slots) = qwen4_ep_owner_map(&ids, EXPERTS, ranks);
            assert_eq!(slots.len(), ids.len());
            for (slot, id) in ids.iter().enumerate() {
                assert_eq!(slots[slot], owners[*id as usize].unwrap() as i32);
            }
            let counts = distinct_per_rank(&owners, ranks);
            let (lo, hi) = (counts.iter().min().unwrap(), counts.iter().max().unwrap());
            assert!(hi - lo <= 1, "ranks {ranks}: {counts:?}");
            assert_eq!(
                counts.iter().sum::<usize>(),
                owners.iter().flatten().count()
            );
            // Repeats across rows share one owner: fewer distinct experts than slots.
            assert!(
                owners.iter().flatten().count() < ids.len(),
                "the fixture must repeat experts"
            );
        }
    }

    #[test]
    fn negative_and_out_of_range_ids_are_unowned() {
        let ids = [-1, 5, -7, 9, 512, 5, i32::MIN, i32::MAX, 9];
        let (owners, slots) = qwen4_ep_owner_map(&ids, EXPERTS, 2);
        assert_eq!(owners.iter().flatten().count(), 2);
        assert_eq!(owners[5], Some(0));
        assert_eq!(owners[9], Some(1));
        assert_eq!(slots, vec![-1, 0, -1, 1, -1, 0, -1, -1, 1]);
    }

    #[test]
    fn no_routed_expert_means_no_owner() {
        let (owners, slots) = qwen4_ep_owner_map(&[-1, -1], EXPERTS, 4);
        assert!(owners.iter().all(Option::is_none));
        assert_eq!(slots, vec![-1, -1]);
    }

    #[test]
    fn per_rank_counts_differ_by_at_most_one_and_are_deterministic() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        for ranks in [2usize, 4] {
            for slots in [10usize, 20, 40, 80] {
                for _ in 0..200 {
                    let ids: Vec<i32> = (0..slots)
                        .map(|_| match lcg(&mut state) % 11 {
                            0 => -1,
                            _ => (lcg(&mut state) % EXPERTS as u64) as i32,
                        })
                        .collect();
                    let first = qwen4_ep_owner_map(&ids, EXPERTS, ranks);
                    assert_eq!(first, qwen4_ep_owner_map(&ids, EXPERTS, ranks));
                    let counts = distinct_per_rank(&first.0, ranks);
                    let (lo, hi) = (counts.iter().min().unwrap(), counts.iter().max().unwrap());
                    assert!(hi - lo <= 1, "ranks {ranks} slots {slots}: {counts:?}");
                    for (slot, id) in ids.iter().enumerate() {
                        let expected = usize::try_from(*id)
                            .ok()
                            .and_then(|expert| first.0[expert])
                            .map_or(-1, |owner| owner as i32);
                        assert_eq!(first.1[slot], expected);
                    }
                }
            }
        }
    }

    #[test]
    fn table_addresses_must_all_be_set() {
        let all = Qwen4EpOwnerTables {
            full_gate_up: 0x1000,
            full_down: 0x2000,
            live_gate_up: 0x3000,
            live_down: 0x4000,
            slot_owner: 0x5000,
            dummy_gate_up: 0x6000,
            dummy_down: 0x7000,
        };
        assert!(all.is_complete());
        assert!(!Qwen4EpOwnerTables {
            dummy_down: 0,
            ..all
        }
        .is_complete());
        assert!(!Qwen4EpOwnerTables {
            full_gate_up: 0,
            ..all
        }
        .is_complete());
    }

    #[test]
    fn the_builder_kernel_is_gfx1201_only() {
        assert!(qwen4_ep_owner_assign_pm_arch("gfx1201"));
        for arch in [
            "gfx1200",
            "gfx1100",
            "gfx1101",
            "gfx1150",
            "gfx1151",
            "gfx90a",
            "gfx1201:xnack-",
            "",
        ] {
            assert!(!qwen4_ep_owner_assign_pm_arch(arch), "{arch:?}");
        }
    }

    #[test]
    fn the_embedded_image_exports_the_launcher_symbol() {
        let image = kernels::QWEN4_EP_OWNER_ASSIGN_PM_GFX1201;
        let symbol = QWEN4_EP_OWNER_ASSIGN_PM_SYMBOL.as_bytes();
        assert!(
            image.windows(4).any(|w| w == b"\x7fELF"),
            "no device ELF in the bundle"
        );
        assert!(
            image.windows(symbol.len()).any(|w| w == symbol),
            "symbol missing from the image"
        );
        assert_eq!(
            QWEN4_EP_OWNER_ASSIGN_PM_MODULE,
            "qwen4_ep_owner_assign_pm_gfx1201"
        );
    }

    /// Device check of the production launcher (the embedded certified builder
    /// kernel) against the host reference: ranks 2 and 4, decode-, verify- and
    /// few-row-sized id sets plus awkward slot counts, repeats, negative and
    /// out-of-range ids. Needs a gfx1201 GPU; never run by the CPU-only gate.
    #[test]
    #[ignore = "requires a gfx1201 GPU and working HIP toolchain"]
    fn kernel_matches_the_host_reference() {
        let mut gpu = match crate::gpu_test::init() {
            Ok(gpu) if qwen4_ep_owner_assign_pm_arch(&gpu.arch) => gpu,
            _ => {
                eprintln!("skip: the balanced-ownership kernel is gfx1201 only");
                return;
            }
        };
        let to_bytes = |v: &[u64]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let full_gate_up: Vec<u64> = (0..EXPERTS as u64)
            .map(|e| 0x1_0000_0000 + e * 0x100)
            .collect();
        let full_down: Vec<u64> = (0..EXPERTS as u64)
            .map(|e| 0x2_0000_0000 + e * 0x80)
            .collect();
        let (dummy_gate_up, dummy_down) = (0xD000_0000u64, 0xE000_0000u64);
        let upload =
            |gpu: &mut Gpu, bytes: &[u8]| gpu.upload_raw(bytes, &[bytes.len()]).expect("upload");
        let full_gate_up_gpu = upload(&mut gpu, &to_bytes(&full_gate_up));
        let full_down_gpu = upload(&mut gpu, &to_bytes(&full_down));
        let live_gate_up_gpu = upload(&mut gpu, &vec![0xAAu8; EXPERTS * 8]);
        let live_down_gpu = upload(&mut gpu, &vec![0xAAu8; EXPERTS * 8]);
        let owners_gpu = upload(&mut gpu, &vec![0x55u8; EXPERTS * 4]);
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        for ranks in [2usize, 4] {
            for slots in [10usize, 40, 80, 1, 7, 33, 200, 512] {
                for _ in 0..16 {
                    let ids: Vec<i32> = (0..slots)
                        .map(|_| match lcg(&mut state) % 11 {
                            0 => -1,
                            1 => {
                                [512, 513, i32::MIN, i32::MAX, -513][(lcg(&mut state) % 5) as usize]
                            }
                            _ => (lcg(&mut state) % EXPERTS as u64) as i32,
                        })
                        .collect();
                    let id_bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
                    let ids_gpu = upload(&mut gpu, &id_bytes);
                    let (owners, slot_owners) = qwen4_ep_owner_map(&ids, EXPERTS, ranks);
                    for rank in 0..ranks {
                        let tables = Qwen4EpOwnerTables {
                            full_gate_up: full_gate_up_gpu.buf.as_ptr() as usize,
                            full_down: full_down_gpu.buf.as_ptr() as usize,
                            live_gate_up: live_gate_up_gpu.buf.as_ptr() as usize,
                            live_down: live_down_gpu.buf.as_ptr() as usize,
                            slot_owner: owners_gpu.buf.as_ptr() as usize,
                            dummy_gate_up: dummy_gate_up as usize,
                            dummy_down: dummy_down as usize,
                        };
                        // The kernel reads `full_*` through device pointers.
                        gpu.qwen4_ep_owner_assign(&ids_gpu, slots, ranks, rank, &tables)
                            .expect("assign launch");
                        gpu.hip.device_synchronize().expect("sync");
                        let mut raw = vec![0u8; EXPERTS * 8];
                        gpu.hip
                            .memcpy_dtoh(&mut raw, &live_gate_up_gpu.buf)
                            .expect("gate/up");
                        let live_gu: Vec<u64> = raw
                            .chunks_exact(8)
                            .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
                            .collect();
                        gpu.hip
                            .memcpy_dtoh(&mut raw, &live_down_gpu.buf)
                            .expect("down");
                        let live_dn: Vec<u64> = raw
                            .chunks_exact(8)
                            .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
                            .collect();
                        let mut owner_raw = vec![0u8; slots * 4];
                        gpu.hip
                            .memcpy_dtoh(&mut owner_raw, &owners_gpu.buf)
                            .expect("slot owners");
                        let device_slots: Vec<i32> = owner_raw
                            .chunks_exact(4)
                            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                            .collect();
                        assert_eq!(device_slots, slot_owners, "ranks {ranks} rank {rank}");
                        for expert in 0..EXPERTS {
                            let mine = owners[expert] == Some(rank);
                            assert_eq!(
                                live_gu[expert],
                                if mine {
                                    full_gate_up[expert]
                                } else {
                                    dummy_gate_up
                                }
                            );
                            assert_eq!(
                                live_dn[expert],
                                if mine { full_down[expert] } else { dummy_down }
                            );
                        }
                    }
                    gpu.free_tensor(ids_gpu).expect("free ids");
                }
            }
        }
    }
    fn pinned_pins(state: &mut u64, ranks: usize, kind: usize) -> Vec<u8> {
        (0..EXPERTS)
            .map(|_| {
                let r = lcg(state);
                let rank = ((r >> 8) % ranks as u64) as u8;
                match kind {
                    // Every expert free.
                    0 => QWEN4_EP_OWNER_PIN_FREE,
                    // Every expert pinned.
                    1 => rank,
                    // About half pinned.
                    2 => {
                        if r % 2 == 0 {
                            rank
                        } else {
                            QWEN4_EP_OWNER_PIN_FREE
                        }
                    }
                    // About one in ten pinned.
                    3 => {
                        if r % 10 == 0 {
                            rank
                        } else {
                            QWEN4_EP_OWNER_PIN_FREE
                        }
                    }
                    // Invalid pin bytes (`ranks..=254`) mixed in: the kernel treats them as free.
                    _ => match r % 4 {
                        0 => rank,
                        1 => ranks as u8 + ((r >> 16) % (255 - ranks as u64)) as u8,
                        _ => QWEN4_EP_OWNER_PIN_FREE,
                    },
                }
            })
            .collect()
    }

    fn pinned_ids(state: &mut u64, slots: usize, kind: usize) -> Vec<i32> {
        (0..slots)
            .map(|_| match (kind, lcg(state) % 11) {
                (_, 0) => -1,
                (_, 1) => [512, 513, i32::MIN, i32::MAX, -513][(lcg(state) % 5) as usize],
                // Uniform with repeats.
                (0, _) => (lcg(state) % EXPERTS as u64) as i32,
                // A narrow range: many duplicates.
                (1, _) => (lcg(state) % 24) as i32,
                // Wave boundaries.
                _ => ((lcg(state) % 16) * 32 + [0, 31][(lcg(state) % 2) as usize] as u64) as i32,
            })
            .collect()
    }

    #[test]
    fn pinned_reference_with_every_expert_free_equals_the_unpinned_reference() {
        let mut state = 0xA11F_AEE0_5EED_0001u64;
        let free = vec![QWEN4_EP_OWNER_PIN_FREE; EXPERTS];
        for ranks in [2usize, 3, 4] {
            for slots in [0usize, 1, 10, 40, 80, 200, 512] {
                for kind in 0..3 {
                    let ids = pinned_ids(&mut state, slots, kind);
                    assert_eq!(
                        qwen4_ep_owner_map_pinned(&ids, EXPERTS, ranks, &free),
                        qwen4_ep_owner_map(&ids, EXPERTS, ranks),
                        "ranks {ranks} slots {slots} kind {kind}"
                    );
                }
            }
        }
    }

    #[test]
    fn pinned_experts_keep_their_pin_and_free_experts_deal_among_the_free() {
        // Routed ids sorted: 3, 17, 40, 41, 100. Experts 17 and 41 pinned to rank 1 and rank 0.
        let ids = [100, 3, 41, 17, 40, 17, -1, 600];
        let mut pins = vec![QWEN4_EP_OWNER_PIN_FREE; EXPERTS];
        pins[17] = 1;
        pins[41] = 0;
        // A pin on an unrouted expert changes nothing.
        pins[250] = 1;
        let (owners, slots) = qwen4_ep_owner_map_pinned(&ids, EXPERTS, 2, &pins);
        // Free routed: 3, 40, 100 dealt 0, 1, 0.
        assert_eq!(owners[3], Some(0));
        assert_eq!(owners[17], Some(1));
        assert_eq!(owners[40], Some(1));
        assert_eq!(owners[41], Some(0));
        assert_eq!(owners[100], Some(0));
        assert_eq!(owners.iter().flatten().count(), 5);
        assert_eq!(owners[250], None);
        assert_eq!(slots, vec![0, 0, 0, 1, 1, 1, -1, -1]);
    }

    #[test]
    fn pinned_reference_all_pinned_follows_the_pins() {
        let mut state = 0xA11F_AEE0_5EED_0002u64;
        for ranks in [2usize, 3, 4] {
            let pins = pinned_pins(&mut state, ranks, 1);
            let ids = pinned_ids(&mut state, 80, 0);
            let (owners, slots) = qwen4_ep_owner_map_pinned(&ids, EXPERTS, ranks, &pins);
            for (expert, owner) in owners.iter().enumerate() {
                if let Some(owner) = owner {
                    assert_eq!(*owner, usize::from(pins[expert]));
                }
            }
            for (slot, id) in ids.iter().enumerate() {
                let expected = usize::try_from(*id)
                    .ok()
                    .filter(|&e| e < EXPERTS)
                    .map_or(-1, |e| i32::from(pins[e]));
                assert_eq!(slots[slot], expected);
            }
        }
    }

    #[test]
    fn pinned_reference_deals_the_free_experts_in_balance() {
        let mut state = 0xA11F_AEE0_5EED_0003u64;
        for ranks in [2usize, 3, 4] {
            for kind in [2usize, 3] {
                let pins = pinned_pins(&mut state, ranks, kind);
                let ids = pinned_ids(&mut state, 200, 0);
                let (owners, _) = qwen4_ep_owner_map_pinned(&ids, EXPERTS, ranks, &pins);
                let mut free = vec![0usize; ranks];
                for (expert, owner) in owners.iter().enumerate() {
                    if let (Some(owner), true) = (owner, pins[expert] == QWEN4_EP_OWNER_PIN_FREE) {
                        free[*owner] += 1;
                    }
                }
                let (lo, hi) = (free.iter().min().unwrap(), free.iter().max().unwrap());
                assert!(hi - lo <= 1, "ranks {ranks} kind {kind}: {free:?}");
            }
        }
    }

    #[test]
    fn pinned_reference_treats_out_of_range_pin_bytes_as_free() {
        let ids = [5, 9, 12];
        let mut pins = vec![QWEN4_EP_OWNER_PIN_FREE; EXPERTS];
        pins[9] = 2;
        let free =
            qwen4_ep_owner_map_pinned(&ids, EXPERTS, 2, &vec![QWEN4_EP_OWNER_PIN_FREE; EXPERTS]);
        assert_eq!(
            qwen4_ep_owner_map_pinned(&ids, EXPERTS, 2, &pins),
            free,
            "a pin >= n_ranks is free, never an out-of-range owner"
        );
        assert!(qwen4_ep_owner_pins_check(&pins, 2).is_err());
        assert!(qwen4_ep_owner_pins_check(&pins, 3).is_ok());
        assert!(qwen4_ep_owner_pins_check(&pins[..EXPERTS - 1], 3).is_err());
        assert!(qwen4_ep_owner_pins_check(&[QWEN4_EP_OWNER_PIN_FREE; EXPERTS], 2).is_ok());
    }

    #[test]
    fn the_pinned_image_exports_the_launcher_symbol() {
        let image = kernels::QWEN4_EP_OWNER_ASSIGN_PINNED_PM_GFX1201;
        let symbol = QWEN4_EP_OWNER_ASSIGN_PINNED_PM_SYMBOL.as_bytes();
        assert!(image.windows(4).any(|w| w == b"\x7fELF"), "no device ELF");
        assert!(
            image.windows(symbol.len()).any(|w| w == symbol),
            "symbol missing from the image"
        );
        assert_eq!(
            QWEN4_EP_OWNER_ASSIGN_PINNED_PM_MODULE,
            "qwen4_ep_owner_assign_pinned_pm_gfx1201"
        );
    }

    /// Device oracle of `Gpu::qwen4_ep_owner_assign_pinned` against the host reference
    /// `qwen4_ep_owner_map_pinned`: ranks 2, 3 and 4 (every self rank), every pin pattern (all free,
    /// all pinned, mixed, sparse, invalid bytes), uniform / duplicate-heavy / wave-boundary ids with
    /// negative and out-of-range ids, slot counts 1..=512. The all-free pattern is also compared
    /// byte for byte with the unpinned device kernel. Prints the mismatching-byte total (must be 0).
    /// Needs a gfx1201 GPU; never run by the CPU-only gate.
    #[test]
    #[ignore = "requires a gfx1201 GPU and working HIP toolchain"]
    fn pinned_kernel_matches_the_host_reference() {
        let mut gpu = match crate::gpu_test::init() {
            Ok(gpu) if qwen4_ep_owner_assign_pm_arch(&gpu.arch) => gpu,
            _ => panic!("pinned oracle: no gfx1201 device (the pinned kernel is gfx1201 only)"),
        };
        const TAIL: usize = 16;
        let to_bytes = |v: &[u64]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let full_gate_up: Vec<u64> = (0..EXPERTS as u64)
            .map(|e| 0x1_0000_0000 + e * 0x100)
            .collect();
        let full_down: Vec<u64> = (0..EXPERTS as u64)
            .map(|e| 0x2_0000_0000 + e * 0x80)
            .collect();
        let (dummy_gate_up, dummy_down) = (0xD000_0000u64, 0xE000_0000u64);
        let upload =
            |gpu: &mut Gpu, bytes: &[u8]| gpu.upload_raw(bytes, &[bytes.len()]).expect("upload");
        let download = |gpu: &mut Gpu, tensor: &GpuTensor, len: usize| {
            let mut raw = vec![0u8; len];
            gpu.hip
                .memcpy_dtoh(&mut raw, &tensor.buf)
                .expect("download");
            raw
        };
        let full_gate_up_gpu = upload(&mut gpu, &to_bytes(&full_gate_up));
        let full_down_gpu = upload(&mut gpu, &to_bytes(&full_down));
        let mut state = 0x7E57_0D18_91A5_C0DEu64;
        let (mut launches, mut mismatching_bytes, mut identity_launches) = (0usize, 0usize, 0usize);
        let differing = |a: &[u8], b: &[u8]| {
            a.iter().zip(b).filter(|(x, y)| x != y).count() + a.len().abs_diff(b.len())
        };
        for ranks in [2usize, 3, 4] {
            for slots in [10usize, 40, 80, 1, 7, 33, 200, 512] {
                for rep in 0..15usize {
                    let pin_kind = rep % 5;
                    let ids = pinned_ids(&mut state, slots, rep % 3);
                    let pins = pinned_pins(&mut state, ranks, pin_kind);
                    let id_bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
                    let ids_gpu = upload(&mut gpu, &id_bytes);
                    let pins_gpu = upload(&mut gpu, &pins);
                    let (owners, slot_owners) =
                        qwen4_ep_owner_map_pinned(&ids, EXPERTS, ranks, &pins);
                    let expected_slots: Vec<u8> = slot_owners
                        .iter()
                        .flat_map(|o| o.to_le_bytes())
                        .chain(std::iter::repeat(0x5Au8).take(4 * (EXPERTS - slots) + TAIL))
                        .collect();
                    for rank in 0..ranks {
                        // Fresh sentinel-filled outputs per launch: a missed write is a mismatch.
                        let live_gate_up_gpu = upload(&mut gpu, &vec![0xAAu8; EXPERTS * 8]);
                        let live_down_gpu = upload(&mut gpu, &vec![0xAAu8; EXPERTS * 8]);
                        let owners_gpu = upload(&mut gpu, &vec![0x5Au8; 4 * EXPERTS + TAIL]);
                        let tables = Qwen4EpOwnerTables {
                            full_gate_up: full_gate_up_gpu.buf.as_ptr() as usize,
                            full_down: full_down_gpu.buf.as_ptr() as usize,
                            live_gate_up: live_gate_up_gpu.buf.as_ptr() as usize,
                            live_down: live_down_gpu.buf.as_ptr() as usize,
                            slot_owner: owners_gpu.buf.as_ptr() as usize,
                            dummy_gate_up: dummy_gate_up as usize,
                            dummy_down: dummy_down as usize,
                        };
                        gpu.qwen4_ep_owner_assign_pinned(
                            &ids_gpu, slots, ranks, rank, &tables, &pins_gpu,
                        )
                        .expect("pinned launch");
                        gpu.hip.device_synchronize().expect("sync");
                        let live_gu = download(&mut gpu, &live_gate_up_gpu, EXPERTS * 8);
                        let live_dn = download(&mut gpu, &live_down_gpu, EXPERTS * 8);
                        let slot_raw = download(&mut gpu, &owners_gpu, 4 * EXPERTS + TAIL);
                        let expected_gu: Vec<u8> = (0..EXPERTS)
                            .flat_map(|e| {
                                let mine = owners[e] == Some(rank);
                                (if mine { full_gate_up[e] } else { dummy_gate_up }).to_le_bytes()
                            })
                            .collect();
                        let expected_dn: Vec<u8> = (0..EXPERTS)
                            .flat_map(|e| {
                                let mine = owners[e] == Some(rank);
                                (if mine { full_down[e] } else { dummy_down }).to_le_bytes()
                            })
                            .collect();
                        let bad = differing(&live_gu, &expected_gu)
                            + differing(&live_dn, &expected_dn)
                            + differing(&slot_raw, &expected_slots);
                        mismatching_bytes += bad;
                        assert_eq!(
                            bad, 0,
                            "ranks {ranks} rank {rank} slots {slots} rep {rep} pin kind {pin_kind}: {bad} mismatching bytes\nids {ids:?}\npins {pins:?}"
                        );
                        // All experts free: byte for byte the unpinned device kernel.
                        if pin_kind == 0 {
                            let old_live_gate_up = upload(&mut gpu, &vec![0xAAu8; EXPERTS * 8]);
                            let old_live_down = upload(&mut gpu, &vec![0xAAu8; EXPERTS * 8]);
                            let old_owners = upload(&mut gpu, &vec![0x5Au8; 4 * EXPERTS + TAIL]);
                            let old_tables = Qwen4EpOwnerTables {
                                live_gate_up: old_live_gate_up.buf.as_ptr() as usize,
                                live_down: old_live_down.buf.as_ptr() as usize,
                                slot_owner: old_owners.buf.as_ptr() as usize,
                                ..tables
                            };
                            gpu.qwen4_ep_owner_assign(&ids_gpu, slots, ranks, rank, &old_tables)
                                .expect("unpinned launch");
                            gpu.hip.device_synchronize().expect("sync");
                            let old_gu = download(&mut gpu, &old_live_gate_up, EXPERTS * 8);
                            let old_dn = download(&mut gpu, &old_live_down, EXPERTS * 8);
                            let old_slots = download(&mut gpu, &old_owners, 4 * EXPERTS + TAIL);
                            let bad_identity = differing(&live_gu, &old_gu)
                                + differing(&live_dn, &old_dn)
                                + differing(&slot_raw, &old_slots);
                            mismatching_bytes += bad_identity;
                            assert_eq!(
                                bad_identity, 0,
                                "all-free pinned kernel differs from the unpinned kernel: ranks {ranks} rank {rank} slots {slots} rep {rep}"
                            );
                            identity_launches += 1;
                            for t in [old_live_gate_up, old_live_down, old_owners] {
                                gpu.free_tensor(t).expect("free old");
                            }
                        }
                        launches += 1;
                        for t in [live_gate_up_gpu, live_down_gpu, owners_gpu] {
                            gpu.free_tensor(t).expect("free");
                        }
                    }
                    gpu.free_tensor(ids_gpu).expect("free ids");
                    gpu.free_tensor(pins_gpu).expect("free pins");
                }
            }
        }
        println!(
            "pinned oracle: {launches} launches ({identity_launches} also byte-identical to the unpinned kernel), {mismatching_bytes} mismatching bytes"
        );
        assert_eq!(mismatching_bytes, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The gfx1151 O8×R16 grouped QT53 down kernel must reproduce the generic
    /// multirow kernel bit for bit: two experts, dead (-1) slots, an all-dead
    /// tile, a sentinel expert tile and a partial final tile.
    #[test]
    #[ignore = "requires a gfx11/gfx12 GPU and working HIP toolchain"]
    fn down_o8_r16_is_bit_identical_to_multirow() {
        const M: usize = 2560;
        const K: usize = 640;
        const GROUPED: usize = 330;
        const SLOTS: usize = 400;
        let mut gpu = match crate::gpu_test::init() {
            Ok(gpu) if gpu.arch_caps.has_gfx11_plus_simt() => gpu,
            _ => {
                eprintln!("skip: needs a gfx11/gfx12 GPU");
                return;
            }
        };
        let row_bytes = K / 128 * 68;
        let expert = |seed: u32| -> Vec<u8> {
            let mut bytes = vec![0u8; M * row_bytes];
            let mut state = seed;
            for chunk in bytes.chunks_mut(68) {
                for byte in chunk.iter_mut() {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    *byte = (state >> 24) as u8;
                }
                let jitter = (chunk[10] & 0x3f) as u16;
                chunk[0..2].copy_from_slice(&(0x2c00u16 + jitter).to_le_bytes());
                chunk[2..4].copy_from_slice(&(0xb000u16 + jitter).to_le_bytes());
            }
            bytes
        };
        let experts: Vec<GpuTensor> = [expert(3), expert(4)]
            .iter()
            .map(|bytes| {
                gpu.upload_raw(bytes, &[bytes.len()])
                    .expect("expert upload")
            })
            .collect();
        let ptrs: Vec<u8> = experts
            .iter()
            .flat_map(|tensor| (tensor.buf.as_ptr() as u64).to_le_bytes())
            .collect();
        let ptrs_gpu = gpu.upload_raw(&ptrs, &[ptrs.len()]).expect("ptr upload");
        let tiles: Vec<i32> = (0..GROUPED.div_ceil(16))
            .map(|t| if t % 5 == 2 { -1 } else { (t % 2) as i32 })
            .collect();
        let slots: Vec<i32> = (0..GROUPED)
            .map(|s| match s % 23 {
                3 | 17 => -1,
                _ if (48..64).contains(&s) => -1,
                _ => ((s * 37) % SLOTS) as i32,
            })
            .collect();
        let to_bytes = |v: &[i32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let tiles_gpu = gpu
            .upload_raw(&to_bytes(&tiles), &[tiles.len() * 4])
            .expect("tiles");
        let slots_gpu = gpu
            .upload_raw(&to_bytes(&slots), &[slots.len() * 4])
            .expect("slots");
        let x: Vec<f32> = (0..SLOTS * K)
            .map(|i| ((i * 7919 % 4001) as f32 - 2000.0) / 1777.0)
            .collect();
        let x_gpu = gpu.upload_f32(&x, &[x.len()]).expect("x upload");
        let on_gfx1151 = gpu.arch_caps.is_gfx1151();
        let mut run = |kernel: MoeDownKernel| {
            let sentinel = vec![f32::from_bits(0x7fc0_1234); GROUPED * M];
            let y = gpu
                .upload_f32(&sentinel, &[sentinel.len()])
                .expect("y upload");
            gpu.gemm_mq4g128v2_moe_grouped_top10_with(
                &ptrs_gpu, &tiles_gpu, &slots_gpu, &x_gpu, &y, M, K, 1, GROUPED, SLOTS, 2, kernel,
            )
            .expect("down launch");
            let out = gpu.download_f32(&y).expect("y download");
            gpu.free_tensor(y).expect("free y");
            out
        };
        let reference = run(MoeDownKernel::Multirow);
        let candidate = run(MoeDownKernel::O8R16);
        assert!(reference.iter().any(|v| v.is_finite() && *v != 0.0));
        let differing = reference
            .iter()
            .zip(&candidate)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(
            differing, 0,
            "O8xR16 down differs from multirow in {differing} cells"
        );
        if on_gfx1151 {
            let twin = run(MoeDownKernel::XsTwin);
            let twin_differing = candidate
                .iter()
                .zip(&twin)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(
                twin_differing, 0,
                "X-in-LDS twin down differs from O8xR16 in {twin_differing} cells"
            );
        }
    }

    /// The fused grouped gate/up unscatter + SwiGLU must equal the unfused
    /// unscatter -> BF16 round trip (gate, up) -> silu_mul -> BF16 round trip
    /// sequence bit for bit, with padding slots interleaved in the groups.
    #[test]
    fn unscatter_silu_matches_unfused_sequence() {
        let mut gpu = match crate::gpu_test::init() {
            Ok(gpu) => gpu,
            Err(_) => {
                eprintln!("skip: no GPU");
                return;
            }
        };
        const MI: usize = 640;
        const TOKENS: usize = 13;
        let slots = TOKENS * 10;
        // Every flat slot appears once, spread over groups with -1 padding.
        let mut sorted = Vec::new();
        for flat in 0..slots {
            sorted.push(((flat * 37) % slots) as i32);
            if flat % 7 == 3 {
                sorted.push(-1);
            }
        }
        let grouped = sorted.len();
        let y: Vec<f32> = (0..grouped * 2 * MI)
            .map(|i| ((i.wrapping_mul(2_654_435_761) % 20011) as f32 - 10005.0) / 1777.0)
            .collect();
        let y_gpu = gpu.upload_f32(&y, &[y.len()]).expect("y");
        let bytes: Vec<u8> = sorted.iter().flat_map(|v| v.to_le_bytes()).collect();
        let sorted_gpu = gpu.upload_raw(&bytes, &[bytes.len()]).expect("sorted");
        let n = slots * MI;
        let gate = gpu.zeros(&[n], DType::F32).expect("gate");
        let up = gpu.zeros(&[n], DType::F32).expect("up");
        let reference = gpu.zeros(&[n], DType::F32).expect("reference");
        gpu.moe_gate_up_unscatter_top10(&y_gpu, &sorted_gpu, &gate, &up, MI, grouped, TOKENS)
            .expect("unscatter");
        gpu.bf16_round_trip_f32(&gate).expect("rt gate");
        gpu.bf16_round_trip_f32(&up).expect("rt up");
        gpu.silu_mul_f32(&gate, &up, &reference).expect("silu");
        gpu.bf16_round_trip_f32(&reference).expect("rt act");
        let fused = gpu.zeros(&[n], DType::F32).expect("fused");
        gpu.moe_gate_up_unscatter_silu_top10(&y_gpu, &sorted_gpu, &fused, MI, grouped, true)
            .expect("fused");
        let a = gpu.download_f32(&reference).expect("download");
        let b = gpu.download_f32(&fused).expect("download");
        assert!(a.iter().any(|v| *v != 0.0));
        let differing = a
            .iter()
            .zip(&b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
        assert_eq!(
            differing, 0,
            "fused unscatter+SwiGLU differs in {differing} cells"
        );
    }

    /// The two-matrix K = 2560 Q8 row launch must write each matrix's rows
    /// bitwise as its own `gemv_q8_0_staged_rows` launch does.
    #[test]
    fn q8_k2560_staged_rows_x2_is_bitwise_two_launches() {
        let Ok(mut gpu) = crate::gpu_test::init() else {
            eprintln!("skip: no GPU");
            return;
        };
        const K: usize = 2560;
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut matrix = |m: usize| {
            let mut bytes = vec![0u8; m * K / 32 * 34];
            for block in bytes.chunks_exact_mut(34) {
                let scale = 0x1C00u16 + (next() % 0x0800) as u16;
                block[..2].copy_from_slice(&scale.to_le_bytes());
                for b in &mut block[2..] {
                    *b = next() as u8;
                }
            }
            gpu.upload_raw(&bytes, &[bytes.len()]).expect("q8 matrix")
        };
        let (m0, m1) = (640usize, 640usize);
        let (a0, a1) = (matrix(m0), matrix(m1));
        if !gpu.gemv_q8_0_staged_rows_supported(K, 3) {
            eprintln!("skip: staged rows unsupported on this arch");
            return;
        }
        for rows in 2..=8usize {
            let x: Vec<f32> = (0..rows * K)
                .map(|i| ((i * 2_654_435_761) % 8191) as f32 / 4096.0 - 1.0)
                .collect();
            let x = gpu.upload_f32(&x, &[rows * K]).expect("x");
            let outs: Vec<GpuTensor> = (0..4)
                .map(|i| {
                    gpu.zeros(&[rows * if i % 2 == 0 { m0 } else { m1 }], DType::F32)
                        .expect("y")
                })
                .collect();
            gpu.gemv_q8_0_staged_rows(&a0, &x, &outs[0], m0, K, rows)
                .expect("single 0");
            gpu.gemv_q8_0_staged_rows(&a1, &x, &outs[1], m1, K, rows)
                .expect("single 1");
            gpu.gemv_q8_0_k2560_staged_rows_x2(&a0, &outs[2], m0, &a1, &outs[3], m1, &x, rows)
                .expect("x2");
            for (single, paired) in [(&outs[0], &outs[2]), (&outs[1], &outs[3])] {
                let a = gpu.download_f32(single).expect("download");
                let b = gpu.download_f32(paired).expect("download");
                assert!(a.iter().any(|v| *v != 0.0));
                let differing = a
                    .iter()
                    .zip(&b)
                    .filter(|(x, y)| x.to_bits() != y.to_bits())
                    .count();
                assert_eq!(differing, 0, "x2 differs in {differing} cells, rows={rows}");
            }
        }
    }

    /// H8a: the BF16-row combine started from +0.0 (`initial_zero`) must leave
    /// a dirty target bytewise as the zero-filled target the unchanged symbol
    /// accumulates into, with dead (-1) and duplicate routes and ragged tokens.
    #[test]
    fn combine_bf16in_zero_init_is_bytewise_the_zero_filled_accumulate() {
        let Ok(mut gpu) = crate::gpu_test::init() else {
            eprintln!("skip: no GPU");
            return;
        };
        const HIDDEN: usize = 2560;
        for tokens in [1usize, 37, 530] {
            let grouped_rows = tokens * 10 + 16;
            let wave = |seed: usize, n: usize| -> Vec<f32> {
                (0..n)
                    .map(|i| {
                        let h = i.wrapping_mul(2_654_435_761).wrapping_add(seed * 131) % 8191;
                        (h as f32 - 4095.0) / 1365.0
                    })
                    .collect()
            };
            let grouped: Vec<u8> = wave(1, grouped_rows * HIDDEN)
                .iter()
                .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                .collect();
            let inverse: Vec<i32> = (0..tokens * 10)
                .map(|i| {
                    if i % 13 == 5 {
                        -1
                    } else {
                        ((i * 7919) % grouped_rows) as i32
                    }
                })
                .collect();
            let experts: Vec<i32> = (0..tokens * 10).map(|i| ((i * 37) % 64) as i32).collect();
            let weights: Vec<f32> = wave(2, tokens * 10).iter().map(|v| v.abs() / 3.0).collect();
            let to_bytes = |v: &[i32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
            let grouped = gpu.upload_raw(&grouped, &[grouped.len()]).expect("grouped");
            let inverse = gpu
                .upload_raw(&to_bytes(&inverse), &[tokens * 40])
                .expect("inverse");
            let experts = gpu
                .upload_raw(&to_bytes(&experts), &[tokens * 40])
                .expect("experts");
            let weights = gpu.upload_f32(&weights, &[tokens * 10]).expect("weights");
            let order = gpu
                .upload_raw(&vec![0u8; tokens * 10 * 8], &[tokens * 80])
                .expect("order");
            let zero_filled = gpu.zeros(&[tokens * HIDDEN], DType::F32).expect("zeros");
            let dirty = gpu
                .upload_f32(&wave(3, tokens * HIDDEN), &[tokens * HIDDEN])
                .expect("dirty");
            for (target, initial_zero) in [(&zero_filled, false), (&dirty, true)] {
                gpu.moe_down_combine_grouped_top10_bf16in(
                    &grouped,
                    &inverse,
                    &experts,
                    &weights,
                    target,
                    &order,
                    HIDDEN,
                    grouped_rows,
                    tokens,
                    initial_zero,
                    64,
                )
                .expect("combine");
            }
            let a = gpu.download_f32(&zero_filled).expect("download");
            let b = gpu.download_f32(&dirty).expect("download");
            assert!(a.iter().any(|v| *v != 0.0));
            let differing = a
                .iter()
                .zip(&b)
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count();
            assert_eq!(
                differing, 0,
                "zero-init combine differs in {differing} cells, tokens={tokens}"
            );
        }
    }

    /// Owner-masked combine over poisoned (NaN) foreign/padding rows must be
    /// bytewise the unmasked combine over the same rows cleared to +0, and the
    /// masked order must equal the plain order with foreign rows -> -1.
    #[test]
    fn combine_bf16in_owned_is_bytewise_the_cleared_foreign_rows() {
        use std::io::Write;
        let Ok(mut gpu) = crate::gpu_test::init() else {
            eprintln!("skip: no GPU");
            return;
        };
        const HIDDEN: usize = 2560;
        const N_EXP: usize = 512;
        let to_bytes = |v: &[i32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let pairs = |b: &[u8]| -> Vec<(i32, u32)> {
            b.chunks_exact(8)
                .map(|c| {
                    (
                        i32::from_le_bytes(c[0..4].try_into().unwrap()),
                        u32::from_le_bytes(c[4..8].try_into().unwrap()),
                    )
                })
                .collect()
        };
        // (owner of expert, rank)
        let cases: [(&str, fn(usize) -> i32, usize); 5] = [
            ("mod2_r0", |e| (e % 2) as i32, 0),
            ("mod2_r1", |e| (e % 2) as i32, 1),
            ("mod5_r0", |e| if e % 5 == 0 { 0 } else { 1 }, 0),
            ("none_owned", |_| 1, 0),
            ("all_owned", |_| 0, 0),
        ];
        // 3 rows: the few-row verify; 9 / 47 / 48 / 64: the wide-verify int8 chain's rows
        // (`HIPFIRE_QWEN4_FFN_CLEAR_ABSORB`, the 9..=64-row owner-masked EP2 verify MoE).
        for tokens in [1usize, 3, 9, 37, 47, 48, 64, 530, 4096] {
            let slots = tokens * 10;
            let mut state = 0x9E37_79B9u64 ^ tokens as u64;
            let mut next = || {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (state >> 33) as usize
            };
            let mut experts = vec![-1i32; slots];
            for t in 0..tokens {
                for r in 0..10 {
                    let slot = t * 10 + r;
                    if slot % 17 == 0 {
                        continue;
                    }
                    loop {
                        let e = (next() % N_EXP) as i32;
                        if !experts[t * 10..slot].contains(&e) {
                            experts[slot] = e;
                            break;
                        }
                    }
                }
            }
            let weights: Vec<f32> = (0..slots)
                .map(|i| {
                    if i % 23 == 3 {
                        0.0
                    } else {
                        ((i.wrapping_mul(2_654_435_761) % 3001) as f32 - 1500.0) / 1000.0
                    }
                })
                .collect();
            // Grouped layout: experts ascending, rows padded to 16.
            let mut inverse = vec![-1i32; slots];
            let mut row_expert: Vec<i32> = Vec::new();
            for e in 0..N_EXP as i32 {
                let start = row_expert.len();
                for s in 0..slots {
                    if experts[s] == e {
                        inverse[s] = row_expert.len() as i32;
                        row_expert.push(e);
                    }
                }
                if row_expert.len() > start {
                    row_expert.resize(start + (row_expert.len() - start).div_ceil(16) * 16, -1);
                }
            }
            let grouped_rows = row_expert.len().max(16);
            row_expert.resize(grouped_rows, -1);
            let inverse_t = gpu
                .upload_raw(&to_bytes(&inverse), &[slots * 4])
                .expect("inverse");
            let experts_t = gpu
                .upload_raw(&to_bytes(&experts), &[slots * 4])
                .expect("experts");
            let weights_t = gpu.upload_f32(&weights, &[slots]).expect("weights");
            for (name, owner_of, rank) in cases {
                let table: Vec<i32> = (0..N_EXP).map(owner_of).collect();
                let owner_t = gpu
                    .upload_raw(&to_bytes(&table), &[N_EXP * 4])
                    .expect("owners");
                let foreign = |r: i32| r >= 0 && table[r as usize] != rank as i32;
                let build = |poison: bool| -> Vec<u8> {
                    let mut out = Vec::with_capacity(grouped_rows * HIDDEN * 2);
                    for (row, &e) in row_expert.iter().enumerate() {
                        for c in 0..HIDDEN {
                            let bits: u16 = if e >= 0 && table[e as usize] == rank as i32 {
                                let h = (row * 7919 + c * 31 + 1) % 4093;
                                let v =
                                    (h as f32 + 1.0) / 1024.0 * if h % 3 == 0 { -1.0 } else { 1.0 };
                                (v.to_bits() >> 16) as u16
                            } else if poison {
                                0xFFFF
                            } else {
                                0x0000
                            };
                            out.extend_from_slice(&bits.to_le_bytes());
                        }
                    }
                    out
                };
                let clean = build(false);
                let poison = build(true);
                let clean_t = gpu.upload_raw(&clean, &[clean.len()]).expect("clean");
                let poison_t = gpu.upload_raw(&poison, &[poison.len()]).expect("poison");
                for initial_zero in [false, true] {
                    let garbage: Vec<f32> = (0..tokens * HIDDEN)
                        .map(|i| (i % 977) as f32 / 61.0 - 7.0)
                        .collect();
                    let prep = |gpu: &mut Gpu| {
                        if initial_zero {
                            gpu.upload_f32(&garbage, &[tokens * HIDDEN])
                                .expect("garbage")
                        } else {
                            gpu.zeros(&[tokens * HIDDEN], DType::F32).expect("zeros")
                        }
                    };
                    let base_t = prep(&mut gpu);
                    let cand_t = prep(&mut gpu);
                    let order_base = gpu
                        .upload_raw(&vec![0u8; slots * 8], &[slots * 8])
                        .expect("order");
                    let order_cand = gpu
                        .upload_raw(&vec![0u8; slots * 8], &[slots * 8])
                        .expect("order");
                    gpu.moe_down_combine_grouped_top10_bf16in(
                        &clean_t,
                        &inverse_t,
                        &experts_t,
                        &weights_t,
                        &base_t,
                        &order_base,
                        HIDDEN,
                        grouped_rows,
                        tokens,
                        initial_zero,
                        N_EXP,
                    )
                    .expect("baseline combine");
                    gpu.moe_down_combine_grouped_top10_bf16in_owned(
                        &poison_t,
                        &inverse_t,
                        &experts_t,
                        &weights_t,
                        &cand_t,
                        &order_cand,
                        HIDDEN,
                        grouped_rows,
                        tokens,
                        initial_zero,
                        N_EXP,
                        Some(crate::hc_row_fold::CombineOwners {
                            table: &owner_t,
                            rank,
                        }),
                    )
                    .expect("owned combine");
                    let a = gpu.download_f32(&base_t).expect("download");
                    let b = gpu.download_f32(&cand_t).expect("download");
                    assert!(
                        !b.iter().any(|v| v.is_nan()),
                        "NaN leaked: {name} tokens={tokens}"
                    );
                    if initial_zero {
                        // The production route today: the FFN `zero_f32`, then the owned
                        // combine accumulating (`initial_zero = false`) over the same poisoned
                        // foreign rows. The absorbed arm (dirty target, `_zinit`) must store the
                        // very same words in every (token, column), owned or foreign.
                        let zeroed_t = gpu.zeros(&[tokens * HIDDEN], DType::F32).expect("zeros");
                        let order_prod = gpu
                            .upload_raw(&vec![0u8; slots * 8], &[slots * 8])
                            .expect("order");
                        gpu.moe_down_combine_grouped_top10_bf16in_owned(
                            &poison_t,
                            &inverse_t,
                            &experts_t,
                            &weights_t,
                            &zeroed_t,
                            &order_prod,
                            HIDDEN,
                            grouped_rows,
                            tokens,
                            false,
                            N_EXP,
                            Some(crate::hc_row_fold::CombineOwners {
                                table: &owner_t,
                                rank,
                            }),
                        )
                        .expect("production owned combine");
                        let prod = gpu.download_f32(&zeroed_t).expect("download");
                        let prod_differing = prod
                            .iter()
                            .zip(&b)
                            .filter(|(x, y)| x.to_bits() != y.to_bits())
                            .count();
                        assert_eq!(
                            prod_differing, 0,
                            "absorbed store differs from clear + accumulate in {prod_differing} of {} words: {name} tokens={tokens}",
                            prod.len()
                        );
                        if let Ok(path) = std::env::var("OWNED_COMBINE_RECEIPT") {
                            let mut f = std::fs::OpenOptions::new()
                                .create(true)
                                .append(true)
                                .open(path)
                                .expect("receipt");
                            writeln!(
                                f,
                                "tokens={tokens} case={name} absorbed_vs_clear_accumulate words={} mismatches=0",
                                prod.len()
                            )
                            .expect("receipt write");
                        }
                    }
                    if name != "none_owned" {
                        assert!(a.iter().any(|v| *v != 0.0), "baseline all zero: {name}");
                    }
                    let differing = a
                        .iter()
                        .zip(&b)
                        .filter(|(x, y)| x.to_bits() != y.to_bits())
                        .count();
                    assert_eq!(
                        differing, 0,
                        "owned combine differs in {differing} cells: {name} tokens={tokens} zinit={initial_zero}"
                    );
                    let ob = pairs(&gpu.download_raw_bytes(&order_base).expect("order"));
                    let oc = pairs(&gpu.download_raw_bytes(&order_cand).expect("order"));
                    assert_eq!(ob.len(), oc.len());
                    for (i, (x, y)) in ob.iter().zip(&oc).enumerate() {
                        assert_eq!(
                            x.1, y.1,
                            "weight bits differ at {i}: {name} tokens={tokens}"
                        );
                        let want = if x.0 >= 0 && foreign(row_expert[x.0 as usize]) {
                            -1
                        } else {
                            x.0
                        };
                        assert_eq!(y.0, want, "order row at {i}: {name} tokens={tokens}");
                    }
                    if let Ok(path) = std::env::var("OWNED_COMBINE_RECEIPT") {
                        let mut f = std::fs::OpenOptions::new()
                            .create(true)
                            .append(true)
                            .open(path)
                            .expect("receipt");
                        writeln!(
                            f,
                            "tokens={tokens} case={name} initial_zero={initial_zero} differing=0"
                        )
                        .expect("receipt write");
                    }
                }
            }
        }
    }

    /// Runs `moe_unscatter_silu_clamp_k8` over `tokens` top-8 tokens with
    /// interleaved -1 padding slots and checks (a) every output cell against
    /// an independent CPU SwiGLU-clamp evaluation and (b) byte identity with
    /// the same kernel run over three smaller slot chunks. Returns the
    /// grouped slot count (the launch's m_total).
    fn silu_clamp_k8_case(gpu: &mut Gpu, tokens: usize) -> usize {
        const MI: usize = 8;
        const K_TOP: usize = 8;
        const LIMIT: f32 = 7.0;
        let slots = tokens * K_TOP;
        let mut sorted = Vec::new();
        for i in 0..slots {
            // 37 is coprime with 8 * tokens for the sizes used: a permutation.
            sorted.push(((i * 37) % slots) as i32);
            if i % 97 == 96 {
                sorted.push(-1);
            }
        }
        let grouped = sorted.len();
        let y: Vec<f32> = (0..grouped * 2 * MI)
            .map(|i| ((i.wrapping_mul(2_654_435_761) % 20011) as f32 - 10005.0) / 1000.0)
            .collect();
        let to_bytes = |v: &[i32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();

        let y_gpu = gpu.upload_f32(&y, &[y.len()]).expect("y");
        let sorted_bytes = to_bytes(&sorted);
        let sorted_gpu = gpu
            .upload_raw(&sorted_bytes, &[sorted_bytes.len()])
            .expect("sorted");
        let big = gpu.zeros(&[slots * MI], DType::F32).expect("big");
        gpu.moe_unscatter_silu_clamp_k8(&y_gpu, &sorted_gpu, &big, MI, K_TOP, grouped, LIMIT)
            .expect("launch");
        let big_host = gpu.download_f32(&big).expect("download big");

        let mut expected = vec![0.0f32; slots * MI];
        for (slot, &flat) in sorted.iter().enumerate() {
            if flat < 0 {
                continue;
            }
            for c in 0..MI {
                let g = y[slot * 2 * MI + c].min(LIMIT);
                let u = y[slot * 2 * MI + MI + c].clamp(-LIMIT, LIMIT);
                expected[flat as usize * MI + c] = g / (1.0 + (-g).exp()) * u;
            }
        }
        for (i, (got, want)) in big_host.iter().zip(&expected).enumerate() {
            assert!(
                (got - want).abs() <= 1e-4 * want.abs().max(1.0),
                "cell {i} (tokens={tokens}): got {got}, want {want}"
            );
        }

        let chunked = gpu.zeros(&[slots * MI], DType::F32).expect("chunked");
        let step = grouped / 3 + 1;
        let mut start = 0usize;
        while start < grouped {
            let end = (start + step).min(grouped);
            let y_chunk = gpu
                .upload_f32(&y[start * 2 * MI..end * 2 * MI], &[(end - start) * 2 * MI])
                .expect("y chunk");
            let s_bytes = to_bytes(&sorted[start..end]);
            let s_chunk = gpu
                .upload_raw(&s_bytes, &[s_bytes.len()])
                .expect("sorted chunk");
            gpu.moe_unscatter_silu_clamp_k8(
                &y_chunk,
                &s_chunk,
                &chunked,
                MI,
                K_TOP,
                end - start,
                LIMIT,
            )
            .expect("chunk launch");
            start = end;
        }
        let chunk_host = gpu.download_f32(&chunked).expect("download chunked");
        let differing = big_host
            .iter()
            .zip(&chunk_host)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(
            differing, 0,
            "tokens={tokens}: launch differs from chunked in {differing} cells"
        );
        grouped
    }

    /// Small slot count and an 8200-token top-8 chunk (65600 slots + padding
    /// > 65535, the old grid.y limit) both match the CPU reference and the
    /// chunked run.
    #[test]
    fn unscatter_silu_clamp_k8_small_and_past_65535_slots() {
        let mut gpu = match crate::gpu_test::init() {
            Ok(gpu) => gpu,
            Err(_) => {
                eprintln!("skip: no GPU");
                return;
            }
        };
        assert!(silu_clamp_k8_case(&mut gpu, 100) < 65536);
        assert!(silu_clamp_k8_case(&mut gpu, 8200) > 65535);
    }

    /// Exactly representable inputs (small integers times {0.25..2}), so the
    /// GPU result must equal the sequential CPU fold bit for bit whether or
    /// not the compiler contracts multiply-add.
    fn combine_k8_case(gpu: &mut Gpu, n: usize, grouped: bool) {
        const M: usize = 8;
        const K: usize = 8;
        let slots = n * K;
        let weights: Vec<f32> = (0..slots)
            .map(|i| [0.5f32, 0.25, 1.0, 2.0][(i / K + i % K) % 4])
            .collect();
        let x0: Vec<f32> = (0..n * M).map(|i| ((i / M) % 13) as f32).collect();
        // Grouped: inverse_perm is a permutation (37 coprime with 8 * n here).
        let inv: Vec<i32> = (0..slots).map(|f| ((f * 37) % slots) as i32).collect();
        let src: Vec<f32> = if grouped {
            (0..slots * M)
                .map(|i| (((i / M) * 29 + (i % M) * 5) % 53) as f32 - 26.0)
                .collect()
        } else {
            (0..slots * M)
                .map(|i| ((i / M / K * 131 + (i / M % K) * 17 + (i % M) * 7) % 61) as f32 - 30.0)
                .collect()
        };
        let mut expected = x0.clone();
        for t in 0..n {
            for c in 0..M {
                let mut acc = 0.0f32;
                for k in 0..K {
                    let v = if grouped {
                        src[inv[t * K + k] as usize * M + c]
                    } else {
                        src[(t * K + k) * M + c]
                    };
                    acc += weights[t * K + k] * v;
                }
                expected[t * M + c] += acc;
            }
        }
        let src_gpu = gpu.upload_f32(&src, &[src.len()]).expect("src");
        let w_gpu = gpu.upload_f32(&weights, &[weights.len()]).expect("w");
        let x_gpu = gpu.upload_f32(&x0, &[x0.len()]).expect("x");
        if grouped {
            let inv_bytes: Vec<u8> = inv.iter().flat_map(|v| v.to_le_bytes()).collect();
            let inv_gpu = gpu.upload_raw(&inv_bytes, &[inv_bytes.len()]).expect("inv");
            gpu.moe_down_combine_grouped_k8(&src_gpu, &inv_gpu, &w_gpu, &x_gpu, M, K, n)
                .expect("grouped combine");
        } else {
            gpu.moe_down_combine_k8_batched(&src_gpu, &w_gpu, &x_gpu, M, K, n)
                .expect("batched combine");
        }
        let got = gpu.download_f32(&x_gpu).expect("download");
        let differing = got
            .iter()
            .zip(&expected)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(
            differing, 0,
            "n={n} grouped={grouped}: {differing} cells differ from CPU fold"
        );
    }

    /// Token axis on grid.x: 100 tokens (small) and 65600 tokens (> 65535,
    /// the old grid.y limit) for both k8 combine launchers.
    #[test]
    fn moe_down_combine_k8_small_and_past_65535_tokens() {
        let mut gpu = match crate::gpu_test::init() {
            Ok(gpu) => gpu,
            Err(_) => {
                eprintln!("skip: no GPU");
                return;
            }
        };
        for grouped in [false, true] {
            combine_k8_case(&mut gpu, 100, grouped);
            combine_k8_case(&mut gpu, 65_600, grouped);
        }
    }

    /// `HIPFIRE_QWEN4_ROUTER_FAST`: the wave-per-token router must store the
    /// incumbent's expert ids and weights byte for byte on every arch that
    /// admits it, including tied logits and a partial final workgroup, and both
    /// must fail a token with -inf / +inf / NaN logits closed (ids -1, weights 0)
    /// and record its (layer, row) in the router fault word.
    #[test]
    #[ignore = "requires a gfx1151/gfx1201 GPU and working HIP toolchain"]
    fn router_fast_is_bit_identical_to_incumbent() {
        const TOKENS: usize = 37;
        let mut gpu = match crate::gpu_test::init() {
            Ok(gpu) if matches!(gpu.arch.as_str(), "gfx1151" | "gfx1201") => gpu,
            _ => {
                eprintln!("skip: needs a gfx1151/gfx1201 GPU");
                return;
            }
        };
        let mut logits: Vec<f32> = (0..TOKENS * 512)
            .map(|i| ((i * 7919 % 4093) as f32 - 2046.0) / 311.0)
            .collect();
        for t in 0..TOKENS {
            let row = &mut logits[t * 512..(t + 1) * 512];
            match t % 6 {
                // Ten-way and wider ties at the top and across the cut.
                1 => row.iter_mut().step_by(37).for_each(|v| *v = 9.5),
                2 => row[100..140].iter_mut().for_each(|v| *v = -7.25),
                3 => row
                    .iter_mut()
                    .step_by(5)
                    .for_each(|v| *v = f32::NEG_INFINITY),
                4 => row[17] = f32::INFINITY,
                5 => row[300] = f32::NAN,
                _ => {}
            }
        }
        let logits_gpu = gpu.upload_f32(&logits, &[logits.len()]).expect("logits");
        const LAYER: usize = 11;
        const ROW_BASE: usize = 100;
        let faulting = |t: usize| matches!(t % 6, 3 | 4 | 5);
        for normalize in [false, true] {
            for round in [false, true] {
                let mut run = |fast: bool| {
                    std::sync::Arc::make_mut(&mut gpu.flags).qwen4_router_fast = fast;
                    gpu.clear_router_fault();
                    let ids = gpu
                        .upload_f32(
                            &vec![f32::from_bits(0x7fc0_4321); TOKENS * 10],
                            &[TOKENS * 10],
                        )
                        .expect("ids");
                    let weights = gpu
                        .upload_f32(
                            &vec![f32::from_bits(0x7fc0_1234); TOKENS * 10],
                            &[TOKENS * 10],
                        )
                        .expect("weights");
                    gpu.moe_router_softmax_top10_f32(
                        &logits_gpu,
                        &ids,
                        &weights,
                        TOKENS,
                        normalize,
                        round,
                        LAYER,
                        ROW_BASE,
                    )
                    .expect("router launch");
                    gpu.hip.device_synchronize().expect("sync");
                    // The non-finite rows are recorded (layer, global row); the check
                    // reports one of them and clears the word.
                    let fault = gpu
                        .take_router_fault()
                        .expect("non-finite rows are recorded");
                    assert_eq!(fault.layer as usize, LAYER);
                    assert!(
                        faulting(fault.row as usize - ROW_BASE),
                        "row {} is finite",
                        fault.row
                    );
                    assert!(gpu.take_router_fault().is_none(), "a take clears the word");
                    (
                        gpu.download_raw_bytes(&ids).expect("ids"),
                        gpu.download_raw_bytes(&weights).expect("weights"),
                    )
                };
                let incumbent = run(false);
                let fast = run(true);
                assert_eq!(
                    fast.0, incumbent.0,
                    "expert ids differ (normalize={normalize}, round={round})"
                );
                assert_eq!(
                    fast.1, incumbent.1,
                    "weights differ (normalize={normalize}, round={round})"
                );
                // Non-finite rows fail closed whole (ids -1, weights +0); finite rows
                // hold ten valid ids and positive weights.
                for t in 0..TOKENS {
                    let ids = &incumbent.0[t * 40..(t + 1) * 40];
                    let weights = &incumbent.1[t * 40..(t + 1) * 40];
                    if faulting(t) {
                        assert!(ids.iter().all(|&b| b == 0xff), "row {t} ids are not -1");
                        assert!(weights.iter().all(|&b| b == 0), "row {t} weights are not 0");
                    } else {
                        for slot in ids.chunks_exact(4) {
                            let id = i32::from_ne_bytes([slot[0], slot[1], slot[2], slot[3]]);
                            assert!((0..512).contains(&id), "finite row {t} id {id}");
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod span_guard_tests {
    use super::*;

    fn tensor(bytes: usize) -> GpuTensor {
        GpuTensor {
            buf: unsafe { hip_bridge::DeviceBuffer::from_raw(0x1000 as *mut c_void, bytes) },
            shape: vec![bytes / 4],
            dtype: DType::F32,
        }
    }

    #[test]
    fn exact_span_passes_and_one_word_short_is_refused() {
        let (rows, width, bf16) = (89_600usize, 640usize, 2usize);
        let need = rows * width * bf16;
        require_span(&tensor(need), &[rows, width, bf16], "grouped").unwrap();
        let err = require_span(&tensor(need - 4), &[rows, width, bf16], "grouped").unwrap_err();
        let message = format!("{err:?}");
        assert!(
            message.contains("grouped") && message.contains(&need.to_string()),
            "{message}"
        );
    }

    #[test]
    fn overflowing_span_is_refused() {
        assert!(require_span(&tensor(64), &[usize::MAX, 2], "huge").is_err());
    }
}

#[cfg(test)]
mod ep_tile_tests {
    use super::*;

    #[test]
    fn the_embedded_images_export_their_launcher_symbols() {
        for (image, symbol) in [
            (
                kernels::EP_TILE_MASK_PM_GFX1201,
                EP_TILE_MASK_PM_GFX1201_SYMBOL,
            ),
            (
                kernels::EP_TILE_MASK_PM_GFX1100,
                EP_TILE_MASK_PM_GFX1100_SYMBOL,
            ),
            (
                kernels::EP_TILE_PULL_PM_GFX1201,
                EP_TILE_PULL_PM_GFX1201_SYMBOL,
            ),
            (
                kernels::EP_TILE_PULL_PM_GFX1100,
                EP_TILE_PULL_PM_GFX1100_SYMBOL,
            ),
            (
                kernels::EP_TILE_PULL_N8_PM_GFX1201,
                EP_TILE_PULL_N8_PM_GFX1201_SYMBOL,
            ),
            (
                kernels::EP_TILE_PULL_N8_PM_GFX1100,
                EP_TILE_PULL_N8_PM_GFX1100_SYMBOL,
            ),
        ] {
            assert!(
                image.windows(4).any(|w| w == b"\x7fELF"),
                "no device ELF in the {symbol} bundle"
            );
            assert!(
                image.windows(symbol.len()).any(|w| w == symbol.as_bytes()),
                "{symbol} missing from its image"
            );
        }
    }

    #[test]
    fn arch_gate_and_kernel_selection() {
        assert!(ep_tile_pm_arch("gfx1100") && ep_tile_pm_arch("gfx1201"));
        for arch in ["gfx1200", "gfx1151", "gfx1101", "gfx942", "gfx11", ""] {
            assert!(!ep_tile_pm_arch(arch), "{arch:?}");
            assert!(
                ep_tile_mask_kernel(arch).is_none() && ep_tile_pull_kernel(arch, 2).is_none(),
                "{arch:?}"
            );
        }
        // The owner assignment stays gfx1201-only.
        assert!(
            qwen4_ep_owner_assign_pm_arch("gfx1201") && !qwen4_ep_owner_assign_pm_arch("gfx1100")
        );
        for (arch, mask, two, n8) in [
            (
                "gfx1201",
                EP_TILE_MASK_PM_GFX1201_SYMBOL,
                EP_TILE_PULL_PM_GFX1201_SYMBOL,
                EP_TILE_PULL_N8_PM_GFX1201_SYMBOL,
            ),
            (
                "gfx1100",
                EP_TILE_MASK_PM_GFX1100_SYMBOL,
                EP_TILE_PULL_PM_GFX1100_SYMBOL,
                EP_TILE_PULL_N8_PM_GFX1100_SYMBOL,
            ),
        ] {
            assert_eq!(ep_tile_mask_kernel(arch).unwrap().1, mask);
            assert_eq!(ep_tile_pull_kernel(arch, 2).unwrap().1, two);
            for ranks in 3..=EP_TILE_PULL_MAX_RANKS {
                assert_eq!(
                    ep_tile_pull_kernel(arch, ranks).unwrap().1,
                    n8,
                    "{arch} ranks {ranks}"
                );
            }
            assert!(two.ends_with(arch) && n8.ends_with(arch) && mask.ends_with(arch));
            assert_eq!(n8, two.replace("_pm_", "_n8_pm_"));
        }
    }

    /// Device check of the production launchers (the embedded certified builder kernels): the
    /// mask equals the host law, the source ids are untouched, and the pull copies exactly the
    /// non-owned live tiles of a second device buffer (standing in for the peer's) onto the
    /// destination. Needs a gfx1100 or gfx1201 GPU; never run by the CPU-only gate.
    #[test]
    #[ignore = "requires a gfx1100/gfx1201 GPU and working HIP toolchain"]
    fn mask_and_pull_match_the_host_reference() {
        let mut gpu = match crate::gpu_test::init() {
            Ok(gpu) if ep_tile_pm_arch(&gpu.arch) => gpu,
            _ => {
                eprintln!("skip: the tile kernels are gfx1100/gfx1201 only");
                return;
            }
        };
        const EXPERTS: usize = 512;
        const ROW_U4: usize = 320; // 2560 BF16
        let tile_bytes = EP_TILE_ROWS * ROW_U4 * 16;
        let upload =
            |gpu: &mut Gpu, bytes: &[u8]| gpu.upload_raw(bytes, &[bytes.len()]).expect("upload");
        let words = |v: &[i32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        // 2 ranks launch the two-rank specialization, 3..=8 the rank-generic one; every non-local
        // slot is the one stand-in peer buffer.
        for ranks in [2usize, 3, 4, 5, 6, 8] {
            let owner: Vec<i32> = (0..EXPERTS as i32).map(|e| e % ranks as i32).collect();
            let owner_gpu = upload(&mut gpu, &words(&owner));
            let mut state = 0x9E37_79B9_7F4A_7C15u64;
            let mut next = |bound: usize| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((state >> 33) as usize) % bound
            };
            for tiles in [1usize, 3, 255, 256, 257, 700] {
                let live = tiles - next(tiles / 3 + 1);
                let mut ids: Vec<i32> = (0..live).map(|_| next(EXPERTS) as i32).collect();
                ids.resize(tiles, -1);
                let peer: Vec<u8> = (0..tiles * tile_bytes)
                    .map(|i| (next(251) as u8) ^ (i as u8))
                    .collect();
                let ids_gpu = upload(&mut gpu, &words(&ids));
                let peer_gpu = upload(&mut gpu, &peer);
                for rank in 0..ranks {
                    let owned_gpu = upload(&mut gpu, &vec![0x5Au8; tiles * 4]);
                    let dst_gpu = upload(&mut gpu, &vec![0xC3u8; tiles * tile_bytes]);
                    gpu.ep_tile_mask(&ids_gpu, &owned_gpu, &owner_gpu, tiles, EXPERTS, rank)
                        .expect("mask");
                    // The local slot is this rank's destination, every other used slot the stand-in peer.
                    let mut sources = [0usize; EP_TILE_PULL_MAX_RANKS];
                    for slot in sources.iter_mut().take(ranks) {
                        *slot = peer_gpu.buf.as_ptr() as usize;
                    }
                    sources[rank] = dst_gpu.buf.as_ptr() as usize;
                    gpu.ep_gather_grouped_rows_by_tile_owner(
                        &ids_gpu, &owner_gpu, sources, &dst_gpu, tiles, EXPERTS, ranks, rank,
                        ROW_U4,
                    )
                    .expect("pull");
                    gpu.hip.device_synchronize().expect("sync");
                    let mut raw = vec![0u8; tiles * 4];
                    gpu.hip
                        .memcpy_dtoh(&mut raw, &owned_gpu.buf)
                        .expect("owned");
                    let device_owned: Vec<i32> = raw
                        .chunks_exact(4)
                        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                        .collect();
                    let want_owned: Vec<i32> = ids
                        .iter()
                        .map(|&id| {
                            if id >= 0 && owner[id as usize] == rank as i32 {
                                id
                            } else {
                                -1
                            }
                        })
                        .collect();
                    assert_eq!(
                        device_owned, want_owned,
                        "tiles {tiles} rank {rank}/{ranks}: mask"
                    );
                    gpu.hip.memcpy_dtoh(&mut raw, &ids_gpu.buf).expect("ids");
                    assert_eq!(
                        raw,
                        words(&ids),
                        "tiles {tiles}: the source ids were modified"
                    );
                    let mut dst = vec![0u8; tiles * tile_bytes];
                    gpu.hip.memcpy_dtoh(&mut dst, &dst_gpu.buf).expect("dst");
                    let mut want = vec![0xC3u8; tiles * tile_bytes];
                    for (t, &id) in ids.iter().enumerate() {
                        if id >= 0 && owner[id as usize] != rank as i32 {
                            want[t * tile_bytes..(t + 1) * tile_bytes]
                                .copy_from_slice(&peer[t * tile_bytes..(t + 1) * tile_bytes]);
                        }
                    }
                    assert!(dst == want, "tiles {tiles} rank {rank}/{ranks}: pull");
                    gpu.free_tensor(owned_gpu).expect("free owned");
                    gpu.free_tensor(dst_gpu).expect("free dst");
                }
                gpu.free_tensor(ids_gpu).expect("free ids");
                gpu.free_tensor(peer_gpu).expect("free peer");
            }
            gpu.free_tensor(owner_gpu).expect("free owner");
        }
    }
}
