// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! MQ4G256V2-Lloyd (qt=52) grouped MoE GEMM launcher (weight Lever 2).
//!
//! Grouped sister of [`crate::mq4v2l_moe`]'s indexed Lloyd launchers: same
//! centered-codebook numerics (`w = sc*C[q] + zp'`, single per-launch LUT —
//! the scalar loop's convention, `layer.experts[0]`'s codebook), same
//! fail-closed contract (K divisible by 256, LUT `Some`, exact gfx1100), but
//! the grouped gather/tiling/output contract of
//! `gemm_mq4g256v2_moe_grouped_wmma_k2` so the blocked prefill's grouped
//! expert site runs Lloyd experts without falling back to per-slot GEMV.
//! New file so no shared hot kernel or launcher is touched.

use crate::dispatch::{Gpu, GpuTensor};
use crate::gemm::moe_expert_table_len;
use crate::kernels;
use hip_bridge::{HipError, HipResult};
use std::ffi::c_void;

/// 104-byte kernarg ABI: 5 ptr + 5 i32 (68 B) + 8 LUT dwords + 4 B blob pad.
pub const MQ4V2L_GROUPED_F32_ABI_BYTES: usize = 5 * 8 + 5 * 4 + 8 * 4 + 4;

fn require_lloyd_lut(lut: Option<[u32; 8]>, what: &str) -> HipResult<[u32; 8]> {
    lut.ok_or_else(|| {
        HipError::new(
            0,
            &format!("{what}: MQ4G256V2Lloyd tensor arrived with no lloyd_lut_f16 (missing <weight>.lloyd_levels.weight sidecar?)"),
        )
    })
}

fn require_lloyd_c16(c16: Option<[u32; 4]>, what: &str) -> HipResult<[u32; 4]> {
    c16.ok_or_else(|| {
        HipError::new(
            0,
            &format!("{what}: MQ4G256V2Lloyd tensor arrived with no lloyd_lut_c16 (missing <weight>.lloyd_levels.weight sidecar?)"),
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

impl Gpu {
    /// Grouped Lloyd-MoE GEMM over flat-slot-order F32 rows. Mirrors
    /// [`Self::gemv_mq4g256v2l_moe_gate_up_k8_indexed_batched`]'s decode and
    /// [`Self::gemm_mq4g256v2_moe_grouped_wmma_k2`]'s launch geometry:
    /// `expert_ptrs` [E] u64, `expert_tile_ids` [m_total/16] i32,
    /// `sorted_slot_index` [m_total] i32 (flat slot or -1), `x` F32
    /// [x_src_rows, K], `y_grouped` F32 [m_total, M]. `lut_f16` is the one
    /// per-launch centered codebook (the scalar loop's `experts[0]` LUT).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_mq4g256v2l_moe_grouped_f32(
        &mut self,
        expert_weight_ptrs: &GpuTensor,
        expert_tile_ids: &GpuTensor,
        sorted_slot_index: &GpuTensor,
        x: &GpuTensor,
        y_grouped: &GpuTensor,
        m: usize,
        k: usize,
        x_row_div: usize,
        m_total: usize,
        lut_f16: Option<[u32; 8]>,
    ) -> HipResult<()> {
        const WHAT: &str = "gemm_mq4g256v2l_moe_grouped_f32";
        const SYMBOL: &str = "gemm_mq4g256v2l_moe_grouped_f32";
        if !self.arch_caps.is_gfx1100() {
            return Err(HipError::new(
                0,
                &format!("{WHAT}: exact gfx1100 only (got {})", self.arch),
            ));
        }
        require_k256(k, WHAT)?;
        let lut = require_lloyd_lut(lut_f16, WHAT)?;
        self.bind_thread()?;
        self.ensure_kernel(SYMBOL, kernels::GEMM_MQ4G256V2L_MOE_GROUPED_F32_SRC, SYMBOL)?;
        let pp = expert_weight_ptrs.buf.as_ptr();
        let tp = expert_tile_ids.buf.as_ptr();
        let sp = sorted_slot_index.buf.as_ptr();
        let xp = x.buf.as_ptr();
        let yp = y_grouped.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        let xrd_val = x_row_div as i32;
        let mt_val = m_total as i32;
        let n_experts_val = moe_expert_table_len(expert_weight_ptrs);
        let mut l = lut;
        let mut params: Vec<*mut c_void> = vec![
            &pp as *const _ as *mut c_void,
            &tp as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &xp as *const _ as *mut c_void,
            &yp as *const _ as *mut c_void,
            &m_val as *const _ as *mut c_void,
            &k_val as *const _ as *mut c_void,
            &xrd_val as *const _ as *mut c_void,
            &mt_val as *const _ as *mut c_void,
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
        let bytes =
            m_total * k * 4 + (m_total * m) * 4 + (crate::profile::gemv_hfq4g256_bytes(m, k));
        let timer = crate::profile::begin_timer(&self.hip, "gemm", WHAT, bytes);
        let result = self.launch_maybe_blob(
            SYMBOL,
            [m.div_ceil(16) as u32, ((m_total + 15) / 16) as u32, 1],
            [32, 1, 1],
            0,
            &mut params,
            || {
                let mut b = hip_bridge::KernargBlob::new();
                b.push_ptr(pp);
                b.push_ptr(tp);
                b.push_ptr(sp);
                b.push_ptr(xp);
                b.push_ptr(yp);
                b.push_i32(m_val);
                b.push_i32(k_val);
                b.push_i32(xrd_val);
                b.push_i32(mt_val);
                b.push_i32(n_experts_val);
                for w in lut {
                    b.push_u32(w);
                }
                b.pad_to(16);
                b
            },
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Grouped Lloyd-MoE GEMM over the int8 `block_i8_128` sidecar (option A).
    /// Same gather/tiling/output contract and entry selection as the qt44 A8
    /// grouped core on gfx1100 (`select_entry_a8_gfx11`: nt2r2 iff
    /// m_total >= 4096 and m % 128 == 0, else nt2r1), same ABI plus one
    /// per-launch 4-word codebook (the scalar loop's `experts[0]` LUT as C16
    /// i8 codes). Exact gfx1100 only; K divisible by 256.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_mq4g256v2l_moe_grouped_mmq_i8(
        &mut self,
        expert_weight_ptrs: &GpuTensor,
        expert_tile_ids: &GpuTensor,
        expert_offsets: &GpuTensor,
        sorted_slot_index: &GpuTensor,
        xq: *mut c_void,
        y_grouped: &GpuTensor,
        m: usize,
        k: usize,
        x_row_div: usize,
        m_total: usize,
        x_src_rows: usize,
        c16: Option<[u32; 4]>,
    ) -> HipResult<()> {
        const WHAT: &str = "gemm_mq4g256v2l_moe_grouped_mmq_i8";
        const MODULE: &str = "gemm_mq4g256v2l_moe_grouped_mmq_i8";
        if !self.arch_caps.is_gfx1100() {
            return Err(HipError::new(
                0,
                &format!("{WHAT}: exact gfx1100 only (got {})", self.arch),
            ));
        }
        require_k256(k, WHAT)?;
        let [q0, q1, q2, q3] = require_lloyd_c16(c16, WHAT)?;
        self.bind_thread()?;
        let (nt, rf) = crate::moe_grouped_qt44_iu4::select_entry_a8_gfx11(&self.arch, m_total, m);
        let symbol = match (nt, rf) {
            (2, 1) => "gemm_mq4g256v2l_moe_grouped_mmq_i8_nt2r1",
            (2, 2) => "gemm_mq4g256v2l_moe_grouped_mmq_i8_nt2r2",
            _ => {
                return Err(HipError::new(
                    0,
                    &format!("{WHAT}: unbuilt A8 entry nt{nt}r{rf} (built: nt2r1, nt2r2)"),
                ));
            }
        };
        if m == 0
            || m % (64 * rf) != 0
            || k == 0
            || k % 256 != 0
            || m_total % 16 != 0
            || x_row_div == 0
        {
            return Err(HipError::new(
                0,
                &format!("{WHAT}: shape (M % 64*rf, K % 256, m_total % 16, x_row_div != 0)"),
            ));
        }
        self.ensure_kernel(
            MODULE,
            kernels::GEMM_MQ4G256V2L_MOE_GROUPED_MMQ_I8_SRC,
            symbol,
        )?;
        let ep = expert_weight_ptrs.buf.as_ptr();
        let tp = expert_tile_ids.buf.as_ptr();
        let op = expert_offsets.buf.as_ptr();
        let sp = sorted_slot_index.buf.as_ptr();
        let yp = y_grouped.buf.as_ptr();
        let (mv, kv, dv, mt, xs, nev) = (
            m as i32,
            k as i32,
            x_row_div as i32,
            m_total as i32,
            x_src_rows as i32,
            moe_expert_table_len(expert_weight_ptrs) as i32,
        );
        let mut params: Vec<*mut c_void> = vec![
            &ep as *const _ as *mut c_void,
            &tp as *const _ as *mut c_void,
            &op as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &xq as *const _ as *mut c_void,
            &yp as *const _ as *mut c_void,
            &mv as *const _ as *mut c_void,
            &kv as *const _ as *mut c_void,
            &dv as *const _ as *mut c_void,
            &mt as *const _ as *mut c_void,
            &xs as *const _ as *mut c_void,
            &nev as *const _ as *mut c_void,
            &q0 as *const _ as *mut c_void,
            &q1 as *const _ as *mut c_void,
            &q2 as *const _ as *mut c_void,
            &q3 as *const _ as *mut c_void,
        ];
        // Grid/block/LDS mirror the A8 launch.
        let grid = [(m / (64 * rf)) as u32, (m_total / 16) as u32, 1];
        let bytes = m_total * (k / 2 + m * 4);
        let timer = crate::profile::begin_timer(&self.hip, "gemm", symbol, bytes);
        let result = self.launch_maybe_blob(symbol, grid, [128, 1, 1], 0, &mut params, || {
            let mut b = hip_bridge::KernargBlob::new();
            b.push_ptr(ep);
            b.push_ptr(tp);
            b.push_ptr(op);
            b.push_ptr(sp);
            b.push_ptr(xq);
            b.push_ptr(yp);
            b.push_i32(mv);
            b.push_i32(kv);
            b.push_i32(dv);
            b.push_i32(mt);
            b.push_i32(xs);
            b.push_i32(nev);
            b.push_u32(q0);
            b.push_u32(q1);
            b.push_u32(q2);
            b.push_u32(q3);
            b
        });
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
}
