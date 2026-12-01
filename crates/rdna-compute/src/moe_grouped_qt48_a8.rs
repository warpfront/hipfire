// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Grouped symmetric MQ5G256V2 (qt48, 168 B) routed-expert GEMM x int8
//! activations (W4A8) for gfx1201
//! (`kernels/src/moe_grouped_qt48_a8_sym.gfx12.hip`).
//!
//! The 168 B-container twin of `moe_grouped_qt44_iu4`'s W4A8 core: same 12-arg
//! ABI, tile-run scheme, F32 output and fold arithmetic, with X the signed
//! `block_i8_128` sidecar. Weights are symmetric (`zp == -16 * sc`,
//! `w = sc * (u - 16)`); the 5-bit codes enter the WMMA as signed `u - 16`.
//!
//! Status: UNMEASURED. The entry set mirrors the qt44 A8 gfx12 set minus
//! `nt4r1` (higher VGPR pressure at 168 B groups) and `select_entry_a8_qt48`
//! stays on the safe `(2, 1)` default: the per-width node sweep (thresholds,
//! xlds analogue admission) has not run. Never reuse the qt44 4096-row or
//! 12288-row constants here. The gfx11 twin, A4/FP8 tiers, xlds analogue and
//! the EXPERT-M1 one-row twin are not written yet (each needs its
//! width-derived dataflow + on-hardware proof, not a copy).

use crate::dispatch::{Gpu, GpuTensor};
use crate::gemm::moe_expert_table_len;
use hip_bridge::HipResult;
use std::ffi::c_void;

pub const SRC: &str = include_str!("../../../kernels/src/moe_grouped_qt48_a8_sym.gfx12.hip");
pub const MODULE: &str = "moe_grouped_qt48_a8_sym_gfx12";

/// Built W4A8 `(nt, rf)` entries (`nt4r1` spills the VGPR file and is not built).
pub const ENTRIES: [(usize, usize); 4] = [(1, 1), (2, 1), (1, 2), (2, 2)];

/// Whether `arch` has the qt48 W4A8 module (gfx1201 only; the gfx11 twin is
/// not written, so gfx1100/gfx1151 stay on the slow path by construction).
pub fn supported(arch: &str) -> bool {
    arch == "gfx1201"
}

/// Symbol of the W4A8 `(nt, rf)` entry.
pub fn symbol(nt: usize, rf: usize) -> Option<&'static str> {
    Some(match (nt, rf) {
        (1, 1) => "moe_grouped_qt48_a8_sym_gfx1201_nt1r1",
        (2, 1) => "moe_grouped_qt48_a8_sym_gfx1201_nt2r1",
        (1, 2) => "moe_grouped_qt48_a8_sym_gfx1201_nt1r2",
        (2, 2) => "moe_grouped_qt48_a8_sym_gfx1201_nt2r2",
        _ => return None,
    })
}

/// Default W4A8 `(nt, rf)`: the safe `(2, 1)` until the per-width node sweep
/// picks entry thresholds (the qt44 4096-row constant must NOT be reused:
/// 168 B groups change the weight-stream balance point).
pub fn select_entry(_m_total: usize, _m: usize) -> (usize, usize) {
    (2, 1)
}

/// Unpack one LSB-first five-byte group (DOG5, shared with
/// `fused_qkv_mq5g256v2.hip`) into the 8 codes, then recenter to the symmetric
/// mid-16 grid. The CPU mirror of the kernel's `a8_expand_5`; the unit test
/// below pins it.
pub fn unpack5(b: [u8; 5]) -> [i32; 8] {
    let (b0, b1, b2, b3, b4) = (b[0] as u32, b[1] as u32, b[2] as u32, b[3] as u32, b[4] as u32);
    [
        (b0 & 0x1f) as i32 - 16,
        (((b0 >> 5) & 0x07) | ((b1 & 0x03) << 3)) as i32 - 16,
        ((b1 >> 2) & 0x1f) as i32 - 16,
        (((b1 >> 7) & 0x01) | ((b2 & 0x0f) << 1)) as i32 - 16,
        (((b2 >> 4) & 0x0f) | ((b3 & 0x01) << 4)) as i32 - 16,
        ((b3 >> 1) & 0x1f) as i32 - 16,
        (((b3 >> 6) & 0x03) | ((b4 & 0x07) << 2)) as i32 - 16,
        ((b4 >> 3) & 0x1f) as i32 - 16,
    ]
}

impl Gpu {
    /// Grouped symmetric qt48 expert GEMM over the int8 `block_i8_128` sidecar
    /// of [`Gpu::ensure_int8_mmq_x`] (W4A8, `wmma_i32_16x16x16_iu8`): same ABI,
    /// shapes and F32 output as the qt44 A8 core. `m % (64 * rf) == 0`,
    /// `k % 256 == 0`, `m_total % 16 == 0`. gfx1201 only.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_mq5g256v2_moe_grouped_a8_sym(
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
        nt: usize,
        rf: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.require_shipped_mq4_experts("grouped qt48 symmetric A8 launch")?;
        let err = |what: &str| hip_bridge::HipError::new(0, what);
        // The cores never read headers: the launch is admitted only while
        // every load on this device attested symmetric routed experts
        // (the inkling loader's sticky-AND `note_experts_symmetric`).
        if self.expert_m1_attested != Some(true) {
            return Err(err(
                "grouped qt48 symmetric GEMM: experts not attested symmetric",
            ));
        }
        if !supported(&self.arch) {
            return Err(err(
                "grouped qt48 symmetric GEMM: W4A8 on gfx1201 only (no gfx11 twin yet)",
            ));
        }
        let func = symbol(nt, rf)
            .ok_or_else(|| err("grouped qt48 symmetric GEMM: unbuilt (nt, rf)"))?;
        if m == 0
            || !m.is_multiple_of(64 * rf)
            || k == 0
            || !k.is_multiple_of(256)
            || !m_total.is_multiple_of(16)
            || x_row_div == 0
        {
            return Err(err(
                "grouped qt48 symmetric GEMM: shape (M % 64*rf, K % 256, m_total % 16)",
            ));
        }
        if m_total.max(x_src_rows).max(m) > (i32::MAX as usize) / 2 {
            return Err(err(
                "grouped qt48 symmetric GEMM: extent exceeds 32-bit slot indices",
            ));
        }
        self.ensure_kernel(MODULE, SRC, func)?;
        let ep = expert_weight_ptrs.buf.as_ptr();
        let tp = expert_tile_ids.buf.as_ptr();
        let op = expert_offsets.buf.as_ptr();
        let sp = sorted_slot_index.buf.as_ptr();
        let yp = y_grouped.buf.as_ptr();
        let (mv, kv, dv, mt, xs) = (
            m as i32,
            k as i32,
            x_row_div as i32,
            m_total as i32,
            x_src_rows as i32,
        );
        let nev = moe_expert_table_len(expert_weight_ptrs);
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
        ];
        let grid = [(m / (64 * rf)) as u32, (m_total / 16) as u32, 1];
        let bytes = m_total * (k / 2 + m * 4);
        let timer = crate::profile::begin_timer(&self.hip, "gemm", func, bytes);
        let result = self.launch_maybe_blob(func, grid, [128, 1, 1], 0, &mut params, || {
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
            b
        });
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::unpack5;

    /// The DOG5 pack is LSB-first 5-bit: pack 8 codes, unpack, expect identity
    /// (recentred). Exhaustive over boundary codes, sampled over the rest.
    fn pack5(v: [u32; 8]) -> [u8; 5] {
        let mut acc: u64 = 0;
        for (i, &c) in v.iter().enumerate() {
            acc |= (u64::from(c & 0x1f)) << (5 * i);
        }
        [
            acc as u8,
            (acc >> 8) as u8,
            (acc >> 16) as u8,
            (acc >> 24) as u8,
            (acc >> 32) as u8,
        ]
    }

    #[test]
    fn qt48_unpack5_roundtrips_all_codes() {
        for u in 0..32u32 {
            let got = unpack5(pack5([u; 8]));
            assert_eq!(got, [u as i32 - 16; 8], "code {u}");
        }
    }

    #[test]
    fn qt48_unpack5_mixed_lanes_match_bit_reader() {
        // A pseudo-random pattern checked against a naive bit reader.
        let v = [0u32, 31, 16, 1, 17, 30, 15, 2];
        let b = pack5(v);
        let mut bits: u64 = 0;
        for (i, &x) in b.iter().enumerate() {
            bits |= (u64::from(x)) << (8 * i);
        }
        let mut expect = [0i32; 8];
        for (i, e) in expect.iter_mut().enumerate() {
            *e = ((bits >> (5 * i)) & 0x1f) as i32 - 16;
        }
        assert_eq!(unpack5(b), expect);
        assert_eq!(v.map(|u| u as i32 - 16), expect);
    }

    /// Arch gate + safe-default entry (no node sweep has run: the sweep needs
    /// a gfx1201 card, and the qt44 4096/12288-row constants must NOT be
    /// reused — 168 B groups change the weight-stream balance point). Every
    /// width takes the safe `(2, 1)` until the on-hardware sweep re-pins the
    /// thresholds; any other arch refuses before any kernel is touched.
    #[test]
    fn qt48_grouped_gate_and_default_entry() {
        use super::{select_entry, supported, symbol, ENTRIES};
        assert!(supported("gfx1201"));
        for arch in ["gfx1100", "gfx1151", "gfx1101", "gfx1200", "gfx942"] {
            assert!(!supported(arch), "{arch} must not admit the qt48 core");
        }
        assert!(ENTRIES.iter().all(|&(nt, rf)| symbol(nt, rf).is_some()));
        for (m_total, m) in [(16, 64), (128, 2304), (4096, 2304), (12288, 2304)] {
            assert_eq!(select_entry(m_total, m), (2, 1), "m_total {m_total}, m {m}");
        }
    }
}
