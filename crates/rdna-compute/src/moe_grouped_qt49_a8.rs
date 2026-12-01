// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Grouped symmetric MQ3G256V2 (qt49, 104 B) routed-expert GEMM x int8
//! activations (W4A8) for gfx1201 (`kernels/src/moe_grouped_qt49_a8_sym.gfx12.hip`)
//! and its gfx11 twin for gfx1100
//! (`kernels/src/moe_grouped_qt49_a8_sym.gfx11.hip`).
//!
//! The 104 B-container twin of `moe_grouped_qt44_iu4`'s W4A8 core: same 12-arg
//! ABI, tile-run scheme, F32 output and fold arithmetic, with X the signed
//! `block_i8_128` sidecar. Weights are symmetric (`zp == -4 * sc`,
//! `w = sc * (u - 4)`); the 3-bit codes enter the WMMA as unsigned `u` with the
//! zero point in the `-4 * s` chain seed on gfx11, and as signed `u - 4` on
//! gfx1201. Both folds equal `sum (u - 4) * x` exactly.
//!
//! Status: the per-entry GPU oracle (`moe_grouped_qt49_gfx11_oracle`) bit-checks
//! every gfx11 entry against a CPU recompute on gfx1100, and the node sweep
//! pins the gfx11 selector at `(2, 1)` for every width
//! (`receipts/selectors/qt49_gfx11_a8_default.json`). The entry set mirrors
//! the qt44 A8 gfx12 set (no `nt4r1`: same grid discipline as qt44/qt48, not a
//! new width-derived widening) and the gfx1201 `select_entry` stays on the
//! safe `(2, 1)` default until the gfx1201 sweep runs. Never reuse the qt44
//! 4096-row or 12288-row constants here. The gfx1151 twin is not admitted
//! (unprovable on this box), A4/FP8 tiers, the xlds analogue and the EXPERT-M1
//! one-row twin are not written yet (each needs its width-derived dataflow +
//! on-hardware proof, not a copy).

use crate::dispatch::{Gpu, GpuTensor};
use crate::gemm::moe_expert_table_len;
use hip_bridge::HipResult;
use std::ffi::c_void;

pub const SRC: &str = include_str!("../../../kernels/src/moe_grouped_qt49_a8_sym.gfx12.hip");
pub const MODULE: &str = "moe_grouped_qt49_a8_sym_gfx12";

/// Built W4A8 `(nt, rf)` entries (`nt4r1` is not built: same grid discipline
/// as the qt44/qt48 A8 gfx12 sets, not a new width-derived widening).
pub const ENTRIES: [(usize, usize); 4] = [(1, 1), (2, 1), (1, 2), (2, 2)];

/// gfx11 (gfx1100) twin of the W4A8 module: RDNA3 K16 iu8 operand form, same
/// fold, so its output is bit-identical to the gfx1201 module's for equal
/// inputs. gfx1151 is not admitted (no card on this box to prove it).
pub const A8_GFX11_SRC: &str =
    include_str!("../../../kernels/src/moe_grouped_qt49_a8_sym.gfx11.hip");
pub const A8_GFX11_MODULE: &str = "moe_grouped_qt49_a8_sym_gfx11";
/// Built W4A8 `(nt, rf)` entries of the gfx11 module (`nt4r1` is not built:
/// no VGPR headroom proof and no oracle for it, not a new widening).
pub const A8_GFX11_ENTRIES: [(usize, usize); 4] = [(1, 1), (2, 1), (1, 2), (2, 2)];

/// Whether `arch` has the qt49 W4A8 module (gfx1201, or the gfx11 twin on
/// gfx1100; gfx1151 stays on the slow path by construction).
pub fn supported(arch: &str) -> bool {
    matches!(arch, "gfx1201" | "gfx1100")
}

/// Symbol of the W4A8 `(nt, rf)` entry.
pub fn symbol(nt: usize, rf: usize) -> Option<&'static str> {
    Some(match (nt, rf) {
        (1, 1) => "moe_grouped_qt49_a8_sym_gfx1201_nt1r1",
        (2, 1) => "moe_grouped_qt49_a8_sym_gfx1201_nt2r1",
        (1, 2) => "moe_grouped_qt49_a8_sym_gfx1201_nt1r2",
        (2, 2) => "moe_grouped_qt49_a8_sym_gfx1201_nt2r2",
        _ => return None,
    })
}

/// Symbol of the gfx11 W4A8 `(nt, rf)` entry.
pub fn symbol_a8_gfx11(nt: usize, rf: usize) -> Option<&'static str> {
    Some(match (nt, rf) {
        (1, 1) => "moe_grouped_qt49_a8_sym_gfx11_nt1r1",
        (2, 1) => "moe_grouped_qt49_a8_sym_gfx11_nt2r1",
        (1, 2) => "moe_grouped_qt49_a8_sym_gfx11_nt1r2",
        (2, 2) => "moe_grouped_qt49_a8_sym_gfx11_nt2r2",
        _ => return None,
    })
}

/// Default W4A8 `(nt, rf)`: the safe `(2, 1)` until the per-width node sweep
/// picks entry thresholds (the qt44 4096-row constant must NOT be reused:
/// 104 B groups change the weight-stream balance point).
pub fn select_entry(_m_total: usize, _m: usize) -> (usize, usize) {
    (2, 1)
}

/// Default gfx11 W4A8 `(nt, rf)`: `(2, 1)` at every width, MEASURED on gfx1100
/// (RX 7900 XTX, `moe_grouped_qt49_gfx11_oracle`, E128/top6 routed shapes,
/// grouped-row bound 2032..13232): `nt2r1` wins outright at bound >= 4048
/// (gate/up -14%/-21%, down -13%/-20% vs `nt1r1`) and is tied-best below;
/// `nt2r2` (RF=2, direct weights) is 2.1-2.8x slower than `nt2r1` in every
/// cell, so RF=2 is never selected and no rf2 threshold exists at 104 B
/// groups (contrast qt44, where `nt2r2` wins >= 4096 rows). The qt44
/// 4096/12288-row constants are not reused: the balance point was re-measured
/// at this width. No xlds analogue is admitted (the wide-entry class has no
/// evidence basis here).
// selector-receipt: receipts/selectors/qt49_gfx11_a8_default.json
pub fn select_entry_a8_gfx11(_arch: &str, _m_total: usize, _m: usize) -> (usize, usize) {
    (2, 1)
}

/// Unpack one LSB-first three-byte group (24-bit LE, shared with
/// `fused_gate_up_mq3g256v2.hip` DOG) into the 8 codes, then recenter to the
/// symmetric mid-4 grid. The CPU mirror of the kernel's `a8_expand_3`; the
/// unit test below pins it.
pub fn unpack3(b: [u8; 3]) -> [i32; 8] {
    let (b0, b1, b2) = (b[0] as u32, b[1] as u32, b[2] as u32);
    [
        (b0 & 0x07) as i32 - 4,
        ((b0 >> 3) & 0x07) as i32 - 4,
        (((b0 >> 6) & 0x03) | ((b1 & 0x01) << 2)) as i32 - 4,
        ((b1 >> 1) & 0x07) as i32 - 4,
        ((b1 >> 4) & 0x07) as i32 - 4,
        (((b1 >> 7) & 0x01) | ((b2 & 0x03) << 1)) as i32 - 4,
        ((b2 >> 2) & 0x07) as i32 - 4,
        ((b2 >> 5) & 0x07) as i32 - 4,
    ]
}

impl Gpu {
    /// Grouped symmetric qt49 expert GEMM over the int8 `block_i8_128` sidecar
    /// of [`Gpu::ensure_int8_mmq_x`] (W4A8, `wmma_i32_16x16x16_iu8`): same ABI,
    /// shapes and F32 output as the qt44 A8 core. `m % (64 * rf) == 0`,
    /// `k % 256 == 0`, `m_total % 16 == 0`. gfx1201 and gfx1100.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_mq3g256v2_moe_grouped_a8_sym(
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
        self.require_shipped_mq4_experts("grouped qt49 symmetric A8 launch")?;
        let err = |what: &str| hip_bridge::HipError::new(0, what);
        // The cores never read headers: the launch is admitted only while
        // every load on this device attested symmetric routed experts
        // (the inkling loader's sticky-AND `note_experts_symmetric`).
        if self.expert_m1_attested != Some(true) {
            return Err(err(
                "grouped qt49 symmetric GEMM: experts not attested symmetric",
            ));
        }
        if !supported(&self.arch) {
            return Err(err(
                "grouped qt49 symmetric GEMM: W4A8 on gfx1201/gfx1100 only (gfx1151 stays on the slow path)",
            ));
        }
        let gfx11 = self.arch.as_str() == "gfx1100";
        let (func, module, src) = if gfx11 {
            (symbol_a8_gfx11(nt, rf), A8_GFX11_MODULE, A8_GFX11_SRC)
        } else {
            (symbol(nt, rf), MODULE, SRC)
        };
        let func = func.ok_or_else(|| err("grouped qt49 symmetric GEMM: unbuilt (nt, rf)"))?;
        if m == 0
            || !m.is_multiple_of(64 * rf)
            || k == 0
            || !k.is_multiple_of(256)
            || !m_total.is_multiple_of(16)
            || x_row_div == 0
        {
            return Err(err(
                "grouped qt49 symmetric GEMM: shape (M % 64*rf, K % 256, m_total % 16)",
            ));
        }
        if m_total.max(x_src_rows).max(m) > (i32::MAX as usize) / 2 {
            return Err(err(
                "grouped qt49 symmetric GEMM: extent exceeds 32-bit slot indices",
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

#[cfg(test)]
mod tests {
    use super::unpack3;

    /// The 3-bit pack is LSB-first 24-bit: pack 8 codes, unpack, expect identity
    /// (recentred). Exhaustive over boundary codes, sampled over the rest.
    fn pack3(v: [u32; 8]) -> [u8; 3] {
        let mut acc: u32 = 0;
        for (i, &c) in v.iter().enumerate() {
            acc |= (c & 0x7) << (3 * i);
        }
        [acc as u8, (acc >> 8) as u8, (acc >> 16) as u8]
    }

    #[test]
    fn qt49_unpack3_roundtrips_all_codes() {
        for u in 0..8u32 {
            let got = unpack3(pack3([u; 8]));
            assert_eq!(got, [u as i32 - 4; 8], "code {u}");
        }
    }

    #[test]
    fn qt49_unpack3_mixed_lanes_match_bit_reader() {
        // A pseudo-random pattern checked against a naive bit reader.
        let v = [0u32, 7, 4, 1, 5, 6, 3, 2];
        let b = pack3(v);
        let mut bits: u32 = 0;
        for (i, &x) in b.iter().enumerate() {
            bits |= (u32::from(x)) << (8 * i);
        }
        let mut expect = [0i32; 8];
        for (i, e) in expect.iter_mut().enumerate() {
            *e = ((bits >> (3 * i)) & 0x7) as i32 - 4;
        }
        assert_eq!(unpack3(b), expect);
        assert_eq!(v.map(|u| u as i32 - 4), expect);
    }

    /// Arch gate + default entry: the gfx11 sweep pins `(2, 1)` at every width
    /// (`receipts/selectors/qt49_gfx11_a8_default.json`; the qt44 4096/12288-row
    /// constants are not reused — 104 B groups change the weight-stream balance
    /// point) and the gfx1201 arm keeps the safe `(2, 1)` until its sweep runs.
    /// Any other arch refuses before any kernel is touched. gfx1151 stays
    /// refused: unprovable on this box.
    #[test]
    fn qt49_grouped_gate_and_default_entry() {
        use super::{
            select_entry, select_entry_a8_gfx11, supported, symbol, symbol_a8_gfx11,
            A8_GFX11_ENTRIES, ENTRIES,
        };
        assert!(supported("gfx1201"));
        assert!(supported("gfx1100"));
        for arch in ["gfx1151", "gfx1101", "gfx1200", "gfx942"] {
            assert!(!supported(arch), "{arch} must not admit the qt49 core");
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
