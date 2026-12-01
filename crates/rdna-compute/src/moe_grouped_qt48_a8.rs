// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Grouped symmetric MQ5G256V2 (qt48, 168 B) routed-expert GEMM x int8
//! activations (W4A8) for gfx1201
//! (`kernels/src/moe_grouped_qt48_a8_sym.gfx12.hip`) and its gfx11 twin for
//! gfx1100 (`kernels/src/moe_grouped_qt48_a8_sym.gfx11.hip`).
//!
//! The 168 B-container twin of `moe_grouped_qt44_iu4`'s W4A8 core: same 12-arg
//! ABI, tile-run scheme, F32 output and fold arithmetic, with X the signed
//! `block_i8_128` sidecar. Weights are symmetric (`zp == -16 * sc`,
//! `w = sc * (u - 16)`); the 5-bit codes enter the WMMA as unsigned `u` with
//! the zero point in the `-16 * s` chain seed on gfx11, and as signed `u - 16`
//! on gfx1201. Both folds equal `sum (u - 16) * x` exactly.
//!
//! Status: the gfx11 twin's selector is MEASURED (`select_entry_a8_gfx11`,
//! receipt `receipts/selectors/qt48_gfx11_a8_default.json`) and the EXPERT-M1
//! one-row decode twin is admitted on exact gfx1100 (`expert_m1_qt48`, oracle
//! `moe_grouped_qt48_m1_oracle`, served decode A/B + harness); the gfx1201
//! selector, A4/FP8 tiers and the xlds analogue are not written yet (each
//! needs its width-derived dataflow + on-hardware proof, not a copy). The
//! fast grouped PREFILL stays opt-in (`HIPFIRE_INKLING2_QT48_GROUPED=1`)
//! until its own KLD + served A/B + harness land.

use crate::dispatch::{Gpu, GpuTensor};
use crate::gemm::moe_expert_table_len;
use hip_bridge::HipResult;
use std::ffi::c_void;

pub const SRC: &str = include_str!("../../../kernels/src/moe_grouped_qt48_a8_sym.gfx12.hip");
pub const MODULE: &str = "moe_grouped_qt48_a8_sym_gfx12";

/// Built W4A8 `(nt, rf)` entries (`nt4r1` spills the VGPR file and is not built).
pub const ENTRIES: [(usize, usize); 4] = [(1, 1), (2, 1), (1, 2), (2, 2)];

/// gfx11 (gfx1100) twin of the W4A8 module: RDNA3 K16 iu8 operand form, same
/// fold, so its output is bit-identical to the gfx1201 module's for equal
/// inputs. gfx1151 is not admitted (no card on this box to prove it).
pub const A8_GFX11_SRC: &str =
    include_str!("../../../kernels/src/moe_grouped_qt48_a8_sym.gfx11.hip");
pub const A8_GFX11_MODULE: &str = "moe_grouped_qt48_a8_sym_gfx11";
/// Built W4A8 `(nt, rf)` entries of the gfx11 module (`nt4r1` is not built:
/// no VGPR headroom proof and no oracle for it, not a new widening).
pub const A8_GFX11_ENTRIES: [(usize, usize); 4] = [(1, 1), (2, 1), (1, 2), (2, 2)];

/// Whether `arch` has the qt48 W4A8 module (gfx1201, or the gfx11 twin on
/// gfx1100; gfx1151 stays on the slow path by construction).
pub fn supported(arch: &str) -> bool {
    matches!(arch, "gfx1201" | "gfx1100")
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

/// Symbol of the gfx11 W4A8 `(nt, rf)` entry.
pub fn symbol_a8_gfx11(nt: usize, rf: usize) -> Option<&'static str> {
    Some(match (nt, rf) {
        (1, 1) => "moe_grouped_qt48_a8_sym_gfx11_nt1r1",
        (2, 1) => "moe_grouped_qt48_a8_sym_gfx11_nt2r1",
        (1, 2) => "moe_grouped_qt48_a8_sym_gfx11_nt1r2",
        (2, 2) => "moe_grouped_qt48_a8_sym_gfx11_nt2r2",
        _ => return None,
    })
}

/// Default W4A8 `(nt, rf)`: the safe `(2, 1)` until the per-width node sweep
/// picks entry thresholds (the qt44 4096-row constant must NOT be reused:
/// 168 B groups change the weight-stream balance point).
pub fn select_entry(_m_total: usize, _m: usize) -> (usize, usize) {
    (2, 1)
}

/// Default gfx11 W4A8 `(nt, rf)`: `(2, 1)` at every width, MEASURED on gfx1100
/// (RX 7900 XTX, `moe_grouped_qt48_gfx11_oracle`, E128/top6 routed shapes,
/// grouped-row bound 2032..13232): `nt2r1` wins outright at every bound
/// (gate/up -1%/-13%/-21%, down -4%/-12%/-23% vs `nt1r1` at 2032/4048/13232);
/// `nt2r2` (RF=2, direct weights) is 3.7-4.3x slower than `nt2r1` in every
/// cell, so RF=2 is never selected and no rf2 threshold exists at 168 B
/// groups (contrast qt44, where `nt2r2` wins >= 4096 rows). The qt44
/// 4096/12288-row constants are not reused: the balance point was re-measured
/// at this width. No xlds analogue is admitted (the wide-entry class has no
/// evidence basis here).
// selector-receipt: receipts/selectors/qt48_gfx11_a8_default.json
pub fn select_entry_a8_gfx11(_arch: &str, _m_total: usize, _m: usize) -> (usize, usize) {
    (2, 1)
}

/// Unpack one LSB-first five-byte group (DOG5, shared with
/// `fused_qkv_mq5g256v2.hip`) into the 8 codes, then recenter to the symmetric
/// mid-16 grid. The CPU mirror of the kernel's `a8_expand_5`; the unit test
/// below pins it.
pub fn unpack5(b: [u8; 5]) -> [i32; 8] {
    let (b0, b1, b2, b3, b4) = (
        b[0] as u32,
        b[1] as u32,
        b[2] as u32,
        b[3] as u32,
        b[4] as u32,
    );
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
    /// EXPERT-M1-qt48: run the one-row twin when the product selector admits
    /// this launch (exact gfx1100, symmetric-qt48 decode attested, registered
    /// decode tuple). `Ok(true)` = the twin ran; `Ok(false)` = not bound,
    /// the caller runs the incumbent entry.
    #[allow(clippy::too_many_arguments)]
    pub fn m1_qt48_bind(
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
    ) -> HipResult<bool> {
        if !expert_m1_qt48::product_binds(
            self.arch_caps.is_gfx1100(),
            self.expert_m1_qt48_attested == Some(true),
            (m, k, m_total, x_src_rows, x_row_div),
        ) {
            return Ok(false);
        }
        let sym = expert_m1_qt48::symbol(k, 0).expect("admitted K");
        self.ensure_kernel(expert_m1_qt48::MODULE, expert_m1_qt48::SRC, sym)?;
        expert_m1_qt48::count_bound(k);
        let ep = expert_weight_ptrs.buf.as_ptr();
        let tp = expert_tile_ids.buf.as_ptr();
        let op = expert_offsets.buf.as_ptr();
        let sp = sorted_slot_index.buf.as_ptr();
        let yp = y_grouped.buf.as_ptr();
        let nev = moe_expert_table_len(expert_weight_ptrs);
        let (mv, kv, dv, mt, xs) = (
            m as i32,
            k as i32,
            x_row_div as i32,
            m_total as i32,
            x_src_rows as i32,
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
        ];
        let grid = [(m / 16) as u32, (m_total / 16) as u32, 1];
        let bytes = m_total * (k / 2 + m * 4);
        let timer = crate::profile::begin_timer(&self.hip, "gemm", sym, bytes);
        let result = self.launch_maybe_blob(sym, grid, [128, 1, 1], 0, &mut params, || {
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
        result.map(|_| true)
    }

    /// Grouped symmetric qt48 expert GEMM over the int8 `block_i8_128` sidecar
    /// of [`Gpu::ensure_int8_mmq_x`] (W4A8, `wmma_i32_16x16x16_iu8`): same ABI,
    /// shapes and F32 output as the qt44 A8 core. `m % (64 * rf) == 0`,
    /// `k % 256 == 0`, `m_total % 16 == 0`. gfx1201 and gfx1100.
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
                "grouped qt48 symmetric GEMM: W4A8 on gfx1201/gfx1100 only (gfx1151 stays on the slow path)",
            ));
        }
        let gfx11 = self.arch.as_str() == "gfx1100";
        let (func, module, src) = if gfx11 {
            (symbol_a8_gfx11(nt, rf), A8_GFX11_MODULE, A8_GFX11_SRC)
        } else {
            (symbol(nt, rf), MODULE, SRC)
        };
        let func = func.ok_or_else(|| err("grouped qt48 symmetric GEMM: unbuilt (nt, rf)"))?;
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
        self.ensure_kernel(module, src, func)?;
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

/// EXPERT-M1 for qt48: the one-row decode expert twin
/// `moe_grouped_qt48_a8_sym_m1.hip` (same 72-byte ABI as the incumbent
/// `moe_grouped_qt48_a8_sym_gfx11` entry). Product-default on exact gfx1100:
/// binds the exact Inkling one-row decode shape `(M, K, m_total, x_src_rows,
/// x_row_div)` = `(2304, {2304 | 1280}, 128, 8, 1)` when the load attested
/// symmetric qt48 experts; every other shape runs the incumbent grouped entry.
/// Never reuse qt44/qt49 dequant/thresholds across widths; gfx1201 is out of scope
/// (its signed-code twin is not written).
pub mod expert_m1_qt48 {
    use std::sync::atomic::{AtomicU64, Ordering};

    pub const SRC: &str = include_str!("../../../kernels/src/moe_grouped_qt48_a8_sym_m1.hip");
    pub const MODULE: &str = "moe_grouped_qt48_a8_sym_m1";

    /// Symbol of the `K` (2304 gate/up, 1280 down) entry; `plant` 0 is the
    /// product twin, 1..=7 the planted defects of the kernel header (never
    /// launched by the product selector).
    pub fn symbol(k: usize, plant: u8) -> Option<&'static str> {
        const GU: [&str; 8] = [
            "moe_grouped_qt48_a8_sym_m1_gu",
            "moe_grouped_qt48_a8_sym_m1_gu_p1",
            "moe_grouped_qt48_a8_sym_m1_gu_p2",
            "moe_grouped_qt48_a8_sym_m1_gu_p3",
            "moe_grouped_qt48_a8_sym_m1_gu_p4",
            "moe_grouped_qt48_a8_sym_m1_gu_p5",
            "moe_grouped_qt48_a8_sym_m1_gu_p6",
            "moe_grouped_qt48_a8_sym_m1_gu_p7",
        ];
        const DN: [&str; 8] = [
            "moe_grouped_qt48_a8_sym_m1_down",
            "moe_grouped_qt48_a8_sym_m1_down_p1",
            "moe_grouped_qt48_a8_sym_m1_down_p2",
            "moe_grouped_qt48_a8_sym_m1_down_p3",
            "moe_grouped_qt48_a8_sym_m1_down_p4",
            "moe_grouped_qt48_a8_sym_m1_down_p5",
            "moe_grouped_qt48_a8_sym_m1_down_p6",
            "moe_grouped_qt48_a8_sym_m1_down_p7",
        ];
        match k {
            2304 => GU.get(plant as usize).copied(),
            1280 => DN.get(plant as usize).copied(),
            _ => None,
        }
    }

    /// The one registered tuple (width-free: the decode shape, not the group width).
    pub const fn bound_shape(t: (usize, usize, usize, usize, usize)) -> bool {
        let (m, k, m_total, x_src_rows, x_row_div) = t;
        m == 2304 && (k == 2304 || k == 1280) && m_total == 128 && x_src_rows == 8 && x_row_div == 1
    }

    static BOUND: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

    /// Product selector decision: exact gfx1100, symmetric-qt48 decode
    /// attested, registered tuple. Off-tuple the incumbent grouped entry runs
    /// everywhere (fail-closed by construction).
    pub(super) fn product_binds(
        exact_arch: bool,
        attested: bool,
        t: (usize, usize, usize, usize, usize),
    ) -> bool {
        exact_arch && attested && bound_shape(t)
    }

    pub(super) fn count_bound(k: usize) {
        BOUND[usize::from(k == 1280)].fetch_add(1, Ordering::Relaxed);
    }

    /// Launches the selector bound to the twin, `[gate/up, down]`, since the last [`reset_bound`].
    pub fn bound_counts() -> [u64; 2] {
        [
            BOUND[0].load(Ordering::Relaxed),
            BOUND[1].load(Ordering::Relaxed),
        ]
    }

    pub fn reset_bound() {
        BOUND[0].store(0, Ordering::Relaxed);
        BOUND[1].store(0, Ordering::Relaxed);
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
    /// a gfx1100/gfx1201 card, and the qt44 4096/12288-row constants must NOT
    /// be reused — 168 B groups change the weight-stream balance point). Every
    /// width takes the safe `(2, 1)` until the on-hardware sweep re-pins the
    /// thresholds; gfx1151 refuses before any kernel is touched. gfx1151 stays
    /// refused: unprovable on this box.
    #[test]
    fn qt48_m1_binds_only_the_decode_tuple() {
        use super::expert_m1_qt48::{bound_shape, symbol};
        assert!(bound_shape((2304, 2304, 128, 8, 1)));
        assert!(bound_shape((2304, 1280, 128, 8, 1)));
        for t in [
            (2304, 2304, 128, 8, 2),
            (2304, 2304, 128, 9, 1),
            (2304, 2304, 144, 8, 1),
            (2304, 2560, 128, 8, 1),
            (2176, 2560, 128, 8, 1),
        ] {
            assert!(!bound_shape(t), "{t:?} must not bind the twin");
        }
        assert_eq!(symbol(2304, 0), Some("moe_grouped_qt48_a8_sym_m1_gu"));
        assert_eq!(symbol(1280, 0), Some("moe_grouped_qt48_a8_sym_m1_down"));
        assert_eq!(symbol(2304, 7), Some("moe_grouped_qt48_a8_sym_m1_gu_p7"));
        assert_eq!(symbol(1280, 7), Some("moe_grouped_qt48_a8_sym_m1_down_p7"));
        assert_eq!(symbol(2560, 0), None);
    }

    #[test]
    fn qt48_grouped_gate_and_default_entry() {
        use super::{
            select_entry, select_entry_a8_gfx11, supported, symbol, symbol_a8_gfx11,
            A8_GFX11_ENTRIES, ENTRIES,
        };
        assert!(supported("gfx1201"));
        assert!(supported("gfx1100"));
        for arch in ["gfx1151", "gfx1101", "gfx1200", "gfx942"] {
            assert!(!supported(arch), "{arch} must not admit the qt48 core");
        }
        assert!(ENTRIES.iter().all(|&(nt, rf)| symbol(nt, rf).is_some()));
        assert!(A8_GFX11_ENTRIES
            .iter()
            .all(|&(nt, rf)| symbol_a8_gfx11(nt, rf).is_some()));
        assert_eq!(A8_GFX11_ENTRIES.len(), 4);
        for (m_total, m) in [(16, 64), (128, 2304), (4096, 2304), (12288, 2304)] {
            assert_eq!(select_entry(m_total, m), (2, 1), "m_total {m_total}, m {m}");
            assert_eq!(
                select_entry_a8_gfx11("gfx1100", m_total, m),
                (2, 1),
                "gfx1100 m_total {m_total}, m {m}"
            );
        }
    }
}
