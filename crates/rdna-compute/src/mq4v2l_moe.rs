// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! MQ4G256V2-Lloyd (qt=52) indexed MoE GEMV launchers (brief 13).
//!
//! Lloyd twins of the uniform V2 indexed kernels: same grid/ABI/output
//! contract, plus 8 LUT dwords carrying the per-tensor centered f16 codebook
//! (`lloyd_lut_f16`, staged to LDS in-kernel). New file so no shared hot
//! kernel or launcher is touched.
//!
//! Fail-closed: K must be a multiple of 256 (kernel indexes groups of 256),
//! the LUT must be `Some` (a Lloyd tensor without its sidecar must never
//! decode on the uniform grid), and planar-bound devices are refused (no
//! planar Lloyd twin exists). Generic K only — no exact-K twin (per the
//! brief + Strata synthesis: exact-K only on a measured win).

use crate::dispatch::{Gpu, GpuTensor};
use crate::gemv::grid_yz_chunks;
use crate::kernels;
use hip_bridge::{HipError, HipResult};
use std::ffi::c_void;

/// 88-byte kernarg ABI: V2 gate_up batched (5 ptr + 4 i32 = 56 B) + 8 LUT dwords.
pub const MQ4V2L_GATE_UP_ABI_BYTES: usize = 5 * 8 + 4 * 4 + 8 * 4;
/// 80-byte kernarg ABI: V2 down expanded (4 ptr + 4 i32 = 48 B) + 8 LUT dwords.
pub const MQ4V2L_DOWN_ABI_BYTES: usize = 4 * 8 + 4 * 4 + 8 * 4;

fn require_lloyd_lut(lut: Option<[u32; 8]>, what: &str) -> HipResult<[u32; 8]> {
    lut.ok_or_else(|| {
        HipError::new(
            0,
            &format!("{what}: MQ4G256V2Lloyd tensor arrived with no lloyd_lut_f16 (missing <weight>.lloyd_levels.weight sidecar?)"),
        )
    })
}

fn require_k256(k: usize, what: &str) -> HipResult<()> {
    if k % 256 != 0 {
        return Err(HipError::new(
            0,
            &format!("{what}: K divisible by 256 required (got {k})"),
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn push_lut(b: &mut hip_bridge::KernargBlob, lut: [u32; 8]) {
    for w in lut {
        b.push_u32(w);
    }
}

impl Gpu {
    /// N-batched indexed Lloyd-MoE gate_up. Mirrors
    /// [`Self::gemv_mq4g256v2_moe_gate_up_k8_indexed_batched`] grid/ABI/output
    /// contract; the nibble decode reads the centered per-tensor codebook.
    /// `x` is [N × K], `y_gate`/`y_up` are [N × K_TOP × MI] (MI = M / 2).
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_mq4g256v2l_moe_gate_up_k8_indexed_batched(
        &mut self,
        expert_ptrs: &GpuTensor,
        topk_indices: &GpuTensor,
        x: &GpuTensor,
        y_gate: &GpuTensor,
        y_up: &GpuTensor,
        m: usize,
        k: usize,
        k_top: usize,
        batch_size: usize,
        lut_f16: Option<[u32; 8]>,
    ) -> HipResult<()> {
        const WHAT: &str = "gemv_mq4g256v2l_moe_gate_up_k8_indexed_batched";
        self.require_shipped_mq4_experts(WHAT)?;
        require_k256(k, WHAT)?;
        let lut = require_lloyd_lut(lut_f16, WHAT)?;
        if batch_size > hip_bridge::GFX1201_MAX_GRID_YZ as usize {
            for (start, n) in grid_yz_chunks(batch_size) {
                self.gemv_mq4g256v2l_moe_gate_up_k8_indexed_batched(
                    expert_ptrs,
                    &topk_indices.sub_offset(start * k_top, n * k_top),
                    &x.sub_offset(start * k, n * k),
                    &y_gate.sub_offset(start * (k_top * (m / 2)), n * (k_top * (m / 2))),
                    &y_up.sub_offset(start * (k_top * (m / 2)), n * (k_top * (m / 2))),
                    m,
                    k,
                    k_top,
                    n,
                    Some(lut),
                )?;
            }
            return Ok(());
        }
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_mq4g256v2l_moe_gate_up_k8_indexed_batched",
            kernels::GEMV_MQ4G256V2L_MOE_GATE_UP_K8_INDEXED_BATCHED_SRC,
            "gemv_mq4g256v2l_moe_gate_up_k8_indexed_batched",
        )?;
        let pp = expert_ptrs.buf.as_ptr();
        let ip = topk_indices.buf.as_ptr();
        let xp = x.buf.as_ptr();
        let ygp = y_gate.buf.as_ptr();
        let yup = y_up.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        let kt_val = k_top as i32;
        let n_experts_val = (expert_ptrs.buf.size() / 8) as i32;
        let mut l = lut;
        let mut params: Vec<*mut c_void> = vec![
            &pp as *const _ as *mut c_void,
            &ip as *const _ as *mut c_void,
            &xp as *const _ as *mut c_void,
            &ygp as *const _ as *mut c_void,
            &yup as *const _ as *mut c_void,
            &m_val as *const _ as *mut c_void,
            &k_val as *const _ as *mut c_void,
            &kt_val as *const _ as *mut c_void,
            &n_experts_val as *const _ as *mut c_void,
            &mut l[0] as *mut _ as *mut c_void,
            &mut l[1] as *mut _ as *mut c_void,
            &mut l[2] as *mut _ as *mut c_void,
            &mut l[3] as *mut _ as *mut c_void,
            &mut l[4] as *mut _ as *mut c_void,
            &mut l[5] as *mut _ as *mut c_void,
            &mut l[6] as *mut _ as *mut c_void,
            &mut l[7] as *mut _ as *mut c_void,
        ];
        let bytes = batch_size * k_top * (crate::profile::gemv_hfq4g256_bytes(m, k) + m * 4);
        let timer = crate::profile::begin_timer(&self.hip, "gemv", WHAT, bytes);
        let result = self.launch_maybe_blob(
            "gemv_mq4g256v2l_moe_gate_up_k8_indexed_batched",
            [m as u32, k_top as u32, batch_size as u32],
            [32, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(pp);
                b.push_ptr(ip);
                b.push_ptr(xp);
                b.push_ptr(ygp);
                b.push_ptr(yup);
                b.push_i32(m_val);
                b.push_i32(k_val);
                b.push_i32(kt_val);
                b.push_i32(n_experts_val);
                push_lut(&mut b, lut);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// N-batched indexed Lloyd-MoE down (expanded, non-atomic). Mirrors
    /// [`Self::gemv_mq4g256v2_moe_down_k8_indexed_batched_expanded`];
    /// `rot_batch` is [N × K_TOP × K], `expert_outputs` [N × K_TOP × M].
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_mq4g256v2l_moe_down_k8_indexed_batched_expanded(
        &mut self,
        expert_ptrs: &GpuTensor,
        topk_indices: &GpuTensor,
        rot_batch: &GpuTensor,
        expert_outputs: &GpuTensor,
        m: usize,
        k: usize,
        k_top: usize,
        batch_size: usize,
        lut_f16: Option<[u32; 8]>,
    ) -> HipResult<()> {
        const WHAT: &str = "gemv_mq4g256v2l_moe_down_k8_indexed_batched_expanded";
        self.require_shipped_mq4_experts(WHAT)?;
        require_k256(k, WHAT)?;
        let lut = require_lloyd_lut(lut_f16, WHAT)?;
        if batch_size > hip_bridge::GFX1201_MAX_GRID_YZ as usize {
            for (start, n) in grid_yz_chunks(batch_size) {
                self.gemv_mq4g256v2l_moe_down_k8_indexed_batched_expanded(
                    expert_ptrs,
                    &topk_indices.sub_offset(start * k_top, n * k_top),
                    &rot_batch.sub_offset(start * (k_top * k), n * (k_top * k)),
                    &expert_outputs.sub_offset(start * (k_top * m), n * (k_top * m)),
                    m,
                    k,
                    k_top,
                    n,
                    Some(lut),
                )?;
            }
            return Ok(());
        }
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_mq4g256v2l_moe_down_k8_indexed_batched_expanded",
            kernels::GEMV_MQ4G256V2L_MOE_DOWN_K8_INDEXED_BATCHED_EXPANDED_SRC,
            "gemv_mq4g256v2l_moe_down_k8_indexed_batched_expanded",
        )?;
        let pp = expert_ptrs.buf.as_ptr();
        let ip = topk_indices.buf.as_ptr();
        let rbp = rot_batch.buf.as_ptr();
        let eop = expert_outputs.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        let kt_val = k_top as i32;
        let n_experts_val = (expert_ptrs.buf.size() / 8) as i32;
        let mut l = lut;
        let mut params: Vec<*mut c_void> = vec![
            &pp as *const _ as *mut c_void,
            &ip as *const _ as *mut c_void,
            &rbp as *const _ as *mut c_void,
            &eop as *const _ as *mut c_void,
            &m_val as *const _ as *mut c_void,
            &k_val as *const _ as *mut c_void,
            &kt_val as *const _ as *mut c_void,
            &n_experts_val as *const _ as *mut c_void,
            &mut l[0] as *mut _ as *mut c_void,
            &mut l[1] as *mut _ as *mut c_void,
            &mut l[2] as *mut _ as *mut c_void,
            &mut l[3] as *mut _ as *mut c_void,
            &mut l[4] as *mut _ as *mut c_void,
            &mut l[5] as *mut _ as *mut c_void,
            &mut l[6] as *mut _ as *mut c_void,
            &mut l[7] as *mut _ as *mut c_void,
        ];
        let bytes = batch_size * k_top * (crate::profile::gemv_hfq4g256_bytes(m, k) + m * 4);
        let timer = crate::profile::begin_timer(&self.hip, "gemv", WHAT, bytes);
        let tight =
            hipfire_config::developer_var("HIPFIRE_MQ4V2L_DOWN_TIGHT_GRID").as_deref() == Ok("1");
        let grid_x = if tight {
            (m as u32).div_ceil(4)
        } else {
            m as u32
        };
        let result = self.launch_maybe_blob(
            "gemv_mq4g256v2l_moe_down_k8_indexed_batched_expanded",
            [grid_x, k_top as u32, batch_size as u32],
            [32, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(pp);
                b.push_ptr(ip);
                b.push_ptr(rbp);
                b.push_ptr(eop);
                b.push_i32(m_val);
                b.push_i32(k_val);
                b.push_i32(kt_val);
                b.push_i32(n_experts_val);
                push_lut(&mut b, lut);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
}
