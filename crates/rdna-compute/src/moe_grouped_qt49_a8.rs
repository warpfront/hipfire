// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Grouped W3A8 routed-expert GEMM over a symmetric qt49 (`DType::MQ3G256V2`, 104 B per 256 K) expert set:
//! the native 3-bit twin of [`crate::moe_grouped_qt44_iu4`]'s W4A8 path
//! (`kernels/src/moe_grouped_qt49_a8_sym{.gfx11,.gfx12,_m1}.hip`).
//!
//! Wire format of one K256 group: `[d0 z0 d1 z1]` f16 LE (8 B, symmetric: `z_h = f16(-4 d_h)`, `d_h >= +0`; a
//! `d_h == 0` half stores all codes 4), then 96 B of codes: code `i` of the 256-group at bit `3 i` of the
//! LSB-first bitstream (8 codes = 3 bytes; half `h` = bytes `8 + 48 h .. +48`). Value `(c3 - 4) * d_h`.
//!
//! Every kernel is the qt44 incumbent with ONLY the global weight load replaced: the codes are expanded in
//! registers to the qt44 nibble codes `c3 + 4` (the emulation artifact's `c44`, same `d`), so each entry's F32
//! output is BITWISE equal to the incumbent's on the emulation table. Same 72-byte kernarg ABI, same grouped
//! output, same `block_i8_128` activation sidecar (`Gpu::ensure_int8_mmq_x`) as
//! [`Gpu::gemm_mq4g256v2_moe_grouped_a8_sym`].
//!
//! The expert tensors and the row stride (`K / 256 * 104`) must be 8-byte aligned (every weight read is a b64 or
//! two dwords at an 8- / 4-aligned address; a 104 B block is 8 mod 16, so no b128 exists).

use crate::dispatch::{Gpu, GpuTensor};
use crate::gemm::moe_expert_table_len;
use crate::moe_grouped_qt44_iu4::{
    a8_supported, a8_xlds_admits, expert_m1 as qt44_m1, A8_XLDS_BLOCK, A8_XLDS_LDS,
};
use hip_bridge::HipResult;
use std::ffi::c_void;

/// Bytes of one K256 qt49 group.
pub const QT49_GROUP_BYTES: usize = 104;

pub const A8_GFX12_SRC: &str =
    include_str!("../../../kernels/src/moe_grouped_qt49_a8_sym.gfx12.hip");
pub const A8_GFX12_MODULE: &str = "moe_grouped_qt49_a8_sym_gfx12";
/// Entries of the gfx1201 W3A8 module (`nt4r1` spills the VGPR file in the incumbent and is not built).
pub const A8_GFX12_ENTRIES: [(usize, usize); 4] = [(1, 1), (2, 1), (1, 2), (2, 2)];

/// qt49 twin of the qt44 GEN-MOE M3 X-in-LDS body (`moe_grouped_qt49_a8_sym_xlds.gfx12.hip`, own module): the qt44 xlds
/// body with only the weight load replaced by this module's qt49 load + expansion. Taken under exactly the qt44 xlds
/// admission ([`a8_xlds_admits`]); block [`A8_XLDS_BLOCK`], dynamic LDS [`A8_XLDS_LDS`], grid `[M / 128, m_total / 16]`.
pub const A8_XLDS_SRC: &str =
    include_str!("../../../kernels/src/moe_grouped_qt49_a8_sym_xlds.gfx12.hip");
pub const A8_XLDS_MODULE: &str = "moe_grouped_qt49_a8_sym_xlds_gfx12";
pub const A8_XLDS_SYMBOL: &str = "moe_grouped_qt49_a8_sym_gfx1201_xlds_nt4r1w8";

pub const A8_GFX11_SRC: &str =
    include_str!("../../../kernels/src/moe_grouped_qt49_a8_sym.gfx11.hip");
pub const A8_GFX11_MODULE: &str = "moe_grouped_qt49_a8_sym_gfx11";
/// Entries of the gfx11 (gfx1100 / gfx1151) W3A8 module.
pub const A8_GFX11_ENTRIES: [(usize, usize); 5] = [(1, 1), (2, 1), (4, 1), (1, 2), (2, 2)];

/// Module of the one-row EXPERT-M1 qt49 twin ([`expert_m1_qt49`]); a uniquely named item so the registry coverage
/// scan resolves it (a path-qualified `MODULE` is ambiguous across the crate).
pub const EXPERT_M1_QT49_MODULE: &str = "moe_grouped_qt49_a8_sym_m1";

/// Built W3A8 `(nt, rf)` entries of `arch`'s module (empty when unsupported). Same set as the qt44 incumbent.
pub fn a8_entries(arch: &str) -> &'static [(usize, usize)] {
    match arch {
        "gfx1201" => &A8_GFX12_ENTRIES,
        "gfx1100" | "gfx1151" => &A8_GFX11_ENTRIES,
        _ => &[],
    }
}

/// Symbol of the gfx1201 W3A8 `(nt, rf)` entry.
pub fn symbol_a8(nt: usize, rf: usize) -> Option<&'static str> {
    Some(match (nt, rf) {
        (1, 1) => "moe_grouped_qt49_a8_sym_gfx1201_nt1r1",
        (2, 1) => "moe_grouped_qt49_a8_sym_gfx1201_nt2r1",
        (1, 2) => "moe_grouped_qt49_a8_sym_gfx1201_nt1r2",
        (2, 2) => "moe_grouped_qt49_a8_sym_gfx1201_nt2r2",
        _ => return None,
    })
}

/// Symbol of the gfx11 W3A8 `(nt, rf)` entry.
pub fn symbol_a8_gfx11(nt: usize, rf: usize) -> Option<&'static str> {
    Some(match (nt, rf) {
        (1, 1) => "moe_grouped_qt49_a8_sym_gfx11_nt1r1",
        (2, 1) => "moe_grouped_qt49_a8_sym_gfx11_nt2r1",
        (4, 1) => "moe_grouped_qt49_a8_sym_gfx11_nt4r1",
        (1, 2) => "moe_grouped_qt49_a8_sym_gfx11_nt1r2",
        (2, 2) => "moe_grouped_qt49_a8_sym_gfx11_nt2r2",
        _ => return None,
    })
}

/// EXPERT-M1 qt49 twin `moe_grouped_qt49_a8_sym_m1.hip`: the one-row decode gate/up entry over qt49 experts. Binds
/// under exactly the qt44 M1 predicate (`expert_m1::product_binds(arch_binds(..), attested, shape)`, so the same
/// `Gpu::note_experts_symmetric` attestation, the same exact-arch / owned-scope gate on gfx1151) for the one
/// registered tuple `(M, K, m_total, x_src_rows, x_row_div) = (2304, 2304, 128, 8, 1)`; K = 1280 (down) never binds
/// (down stays qt44). Every other launch runs the grouped `(nt, rf)` entry.
pub mod expert_m1_qt49 {
    use std::sync::atomic::{AtomicU64, Ordering};

    pub const SRC: &str = include_str!("../../../kernels/src/moe_grouped_qt49_a8_sym_m1.hip");
    pub const MODULE: &str = super::EXPERT_M1_QT49_MODULE;
    /// Product symbol of the gate/up (K = 2304) entry.
    pub const SYMBOL_GU: &str = "moe_grouped_qt49_a8_sym_m1_gu";

    /// Symbol of the gate/up entry; `plant` 0 is the product twin, 1..=10 the planted defects of the kernel header
    /// (1..=7 the qt44 twin's, 8 codes read MSB first, 9 lost +4, 10 lost odd-lane alignment shift; never launched
    /// by the product selector).
    pub fn symbol(plant: u8) -> Option<&'static str> {
        const GU: [&str; 11] = [
            SYMBOL_GU,
            "moe_grouped_qt49_a8_sym_m1_gu_p1",
            "moe_grouped_qt49_a8_sym_m1_gu_p2",
            "moe_grouped_qt49_a8_sym_m1_gu_p3",
            "moe_grouped_qt49_a8_sym_m1_gu_p4",
            "moe_grouped_qt49_a8_sym_m1_gu_p5",
            "moe_grouped_qt49_a8_sym_m1_gu_p6",
            "moe_grouped_qt49_a8_sym_m1_gu_p7",
            "moe_grouped_qt49_a8_sym_m1_gu_p8",
            "moe_grouped_qt49_a8_sym_m1_gu_p9",
            "moe_grouped_qt49_a8_sym_m1_gu_p10",
        ];
        GU.get(plant as usize).copied()
    }

    /// The one registered tuple.
    pub const fn bound_shape(t: (usize, usize, usize, usize, usize)) -> bool {
        let (_, k, _, _, _) = t;
        k == 2304 && crate::moe_grouped_qt44_iu4::expert_m1::bound_shape(t)
    }

    /// Whether the selector binds the twin: the qt44 predicate (`exact_arch`: [`crate::moe_grouped_qt44_iu4`]'s
    /// `arch_binds`; `attested`: the load's `experts_symmetric`) and the gate/up tuple.
    pub(crate) fn binds(
        exact_arch: bool,
        attested: bool,
        t: (usize, usize, usize, usize, usize),
    ) -> bool {
        bound_shape(t)
            && crate::moe_grouped_qt44_iu4::expert_m1::product_binds(exact_arch, attested, t)
    }

    static BOUND: AtomicU64 = AtomicU64::new(0);

    pub(super) fn count_bound() {
        BOUND.fetch_add(1, Ordering::Relaxed);
    }

    /// Launches the selector bound to the twin since the last [`reset_bound`].
    pub fn bound_count() -> u64 {
        BOUND.load(Ordering::Relaxed)
    }

    pub fn reset_bound() {
        BOUND.store(0, Ordering::Relaxed);
    }
}

impl Gpu {
    /// Grouped symmetric qt49 expert GEMM over the int8 `block_i8_128` sidecar of [`Gpu::ensure_int8_mmq_x`]
    /// (W3A8): same ABI, shapes, semantics and F32 `[m_total, m]` output as
    /// [`Gpu::gemm_mq4g256v2_moe_grouped_a8_sym`] (`m % (64 * rf) == 0`, `k % 256 == 0`, `m_total % 16 == 0`;
    /// `expert_weight_ptrs` points at qt49 tensors of `m` rows x `k / 256 * 104` bytes, 8-byte aligned; each
    /// expert's rows are symmetric, the load attests that). gfx1201 / gfx1100 / gfx1151. On gfx1201 the xlds twin
    /// ([`A8_XLDS_SYMBOL`]) replaces the `(nt, rf)` entry under the qt44 xlds admission ([`a8_xlds_admits`]), exactly as
    /// in the qt44 launcher. The caller picks `(nt, rf)` with the qt44 selectors
    /// (`select_entry_a8` / `select_entry_a8_gfx11`).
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
        let err = |what: &str| hip_bridge::HipError::new(0, what);
        let gfx11 = self.arch_caps.is_gfx1100() || self.arch_caps.is_gfx1151();
        if !a8_supported(&self.arch) {
            return Err(err(
                "grouped qt49 symmetric GEMM: W3A8 on gfx1201/gfx1100/gfx1151 only",
            ));
        }
        if m == 0
            || m % (64 * rf) != 0
            || k == 0
            || k % 256 != 0
            || m_total % 16 != 0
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
        let shape = (m, k, m_total, x_src_rows, x_row_div);
        let m1_bound = expert_m1_qt49::binds(
            qt44_m1::arch_binds(
                &self.arch_caps,
                crate::owned_subst::active(crate::owned_subst::Subst::Experts),
            ),
            self.expert_m1_attested == Some(true),
            shape,
        );
        let xlds = !m1_bound && a8_xlds_admits(&self.arch, m_total, m);
        let (func, module, src, grid_x, block, lds) = if m1_bound {
            (
                expert_m1_qt49::SYMBOL_GU,
                expert_m1_qt49::MODULE,
                expert_m1_qt49::SRC,
                m / 16,
                128,
                0,
            )
        } else if xlds {
            // 8 waves x 16 rows = 128 weight rows per CTA, 256 threads, dynamic LDS ring; same grid y.
            (
                A8_XLDS_SYMBOL,
                A8_XLDS_MODULE,
                A8_XLDS_SRC,
                m / 128,
                A8_XLDS_BLOCK,
                A8_XLDS_LDS,
            )
        } else {
            let (func, module, src) = if gfx11 {
                (symbol_a8_gfx11(nt, rf), A8_GFX11_MODULE, A8_GFX11_SRC)
            } else {
                (symbol_a8(nt, rf), A8_GFX12_MODULE, A8_GFX12_SRC)
            };
            let func = func.ok_or_else(|| err("grouped qt49 symmetric GEMM: unbuilt (nt, rf)"))?;
            (func, module, src, m / (64 * rf), 128, 0)
        };
        self.ensure_kernel(module, src, func)?;
        if m1_bound {
            expert_m1_qt49::count_bound();
        }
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
        let grid = [grid_x as u32, (m_total / 16) as u32, 1];
        let bytes = m_total * (k / 256 * QT49_GROUP_BYTES + m * 4);
        let timer = crate::profile::begin_timer(&self.hip, "gemm", func, bytes);
        let result = self.launch_maybe_blob(func, grid, [block, 1, 1], lds, &mut params, || {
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
    use super::*;
    use crate::moe_grouped_qt44_iu4::{
        select_entry_a8, select_entry_a8_gfx11, symbol_a8 as symbol_a8_qt44,
        symbol_a8_gfx11 as symbol_a8_gfx11_qt44, A8_ENTRIES as QT44_A8_ENTRIES,
        A8_GFX11_ENTRIES as QT44_A8_GFX11_ENTRIES,
    };

    /// The qt49 module serves exactly the qt44 incumbent's entries, so every selector result is built.
    #[test]
    fn entries_match_the_incumbent_and_have_symbols() {
        assert_eq!(A8_GFX12_ENTRIES, QT44_A8_ENTRIES);
        assert_eq!(A8_GFX11_ENTRIES, QT44_A8_GFX11_ENTRIES);
        for &(nt, rf) in &A8_GFX12_ENTRIES {
            let s = symbol_a8(nt, rf).expect("gfx12 entry");
            assert_eq!(
                s,
                symbol_a8_qt44(nt, rf).unwrap().replace("qt44", "qt49"),
                "nt{nt}r{rf}"
            );
            assert!(
                A8_GFX12_SRC.contains(&format!("A8_ENTRY({nt}, {rf})")),
                "{s}"
            );
        }
        for &(nt, rf) in &A8_GFX11_ENTRIES {
            let s = symbol_a8_gfx11(nt, rf).expect("gfx11 entry");
            assert_eq!(
                s,
                symbol_a8_gfx11_qt44(nt, rf)
                    .unwrap()
                    .replace("qt44", "qt49"),
                "nt{nt}r{rf}"
            );
        }
        assert!(A8_GFX11_SRC.contains("moe_grouped_qt49_a8_sym_gfx11_##NAME"));
        assert!(A8_GFX12_SRC.contains("moe_grouped_qt49_a8_sym_gfx1201_nt##NT##r##RF"));
        for (nt, rf) in [(1, 1), (2, 1), (4, 1), (1, 2), (2, 2)] {
            assert!(A8_GFX11_SRC.contains(&format!("A8G11_ENTRY(nt{nt}r{rf}, {nt}, {rf},")));
        }
        assert!(symbol_a8(4, 1).is_none() && symbol_a8(8, 1).is_none());
        assert!(symbol_a8_gfx11(8, 1).is_none());
        assert_eq!(a8_entries("gfx1201"), &A8_GFX12_ENTRIES);
        assert_eq!(a8_entries("gfx1100"), &A8_GFX11_ENTRIES);
        assert_eq!(a8_entries("gfx1151"), &A8_GFX11_ENTRIES);
        assert!(a8_entries("gfx1030").is_empty() && a8_entries("gfx942").is_empty());
    }

    /// The caller reuses the qt44 selectors; every pick must be a built qt49 entry.
    #[test]
    fn the_qt44_selectors_pick_built_qt49_entries() {
        for (m_total, m) in [
            (64, 2560),
            (128, 2304),
            (4048, 2176),
            (4096, 12032),
            (7152, 2176),
            (25552, 2560),
            (12288, 64),
        ] {
            let (nt, rf) = select_entry_a8(m_total, m);
            assert!(symbol_a8(nt, rf).is_some(), "gfx1201 {m_total} {m}");
            for arch in ["gfx1100", "gfx1151"] {
                let (nt, rf) = select_entry_a8_gfx11(arch, m_total, m);
                assert!(symbol_a8_gfx11(nt, rf).is_some(), "{arch} {m_total} {m}");
                assert!(a8_entries(arch).contains(&(nt, rf)));
            }
        }
    }

    #[test]
    fn m1_product_symbol_and_plants() {
        assert_eq!(expert_m1_qt49::symbol(0), Some(expert_m1_qt49::SYMBOL_GU));
        assert_eq!(expert_m1_qt49::SYMBOL_GU, "moe_grouped_qt49_a8_sym_m1_gu");
        assert_eq!(expert_m1_qt49::MODULE, "moe_grouped_qt49_a8_sym_m1");
        let mut seen = std::collections::HashSet::new();
        for plant in 0..=10u8 {
            let s = expert_m1_qt49::symbol(plant).expect("plant");
            assert!(seen.insert(s), "duplicate {s}");
            let ent = if plant == 0 {
                "M1_ENTRY(gu, 2304, 0)".to_string()
            } else {
                format!("M1_ENTRY(gu_p{plant}, 2304, {plant})")
            };
            assert!(expert_m1_qt49::SRC.contains(&ent), "{ent}");
        }
        assert!(expert_m1_qt49::symbol(11).is_none());
        assert!(expert_m1_qt49::SRC.contains("void moe_grouped_qt49_a8_sym_m1_##NAME("));
        // only the gate/up site exists: no down entry
        assert!(!expert_m1_qt49::SRC.contains("M1_ENTRY(down"));
    }

    /// The qt49 selector is the qt44 M1 predicate narrowed to gate/up (down stays qt44).
    #[test]
    fn m1_binds_exactly_where_the_qt44_twin_binds_for_gate_up() {
        use crate::arch_caps::ArchCaps;
        use crate::feature_flags::FeatureFlags;
        use std::sync::Arc;
        let caps = |a: &str| ArchCaps::new(a, Arc::new(FeatureFlags::for_test(a)));
        let gu = (2304, 2304, 128, 8, 1);
        for (arch, outside, inside) in [
            ("gfx1100", true, true),
            ("gfx1201", true, true),
            ("gfx1151", false, true),
            ("gfx1150", false, false),
            ("gfx1200", false, false),
            ("gfx942", false, false),
        ] {
            for (owned, want) in [(false, outside), (true, inside)] {
                let g = qt44_m1::arch_binds(&caps(arch), owned);
                assert_eq!(
                    expert_m1_qt49::binds(g, true, gu),
                    want,
                    "{arch} owned={owned}"
                );
                assert_eq!(
                    expert_m1_qt49::binds(g, true, gu),
                    qt44_m1::product_binds(g, true, gu)
                );
            }
        }
        let g = qt44_m1::arch_binds(&caps("gfx1100"), false);
        assert!(expert_m1_qt49::binds(g, true, gu));
        assert!(!expert_m1_qt49::binds(g, false, gu), "unattested");
        assert!(
            !expert_m1_qt49::binds(g, true, (2304, 1280, 128, 8, 1)),
            "down K"
        );
        assert!(
            !expert_m1_qt49::binds(g, true, (2304, 2304, 4096, 8, 1)),
            "prefill"
        );
        assert!(
            !expert_m1_qt49::binds(g, true, (2176, 2304, 128, 8, 1)),
            "M"
        );
        assert!(
            !expert_m1_qt49::binds(g, true, (2304, 2048, 128, 8, 1)),
            "K"
        );
        assert!(
            !expert_m1_qt49::binds(g, true, (2304, 2304, 128, 8, 2)),
            "x_row_div"
        );
        assert!(
            qt44_m1::bound_shape((2304, 1280, 128, 8, 1)),
            "qt44 still binds down"
        );
    }

    #[test]
    fn qt49_group_is_104_bytes() {
        // 8 B header + 2 halves x 128 codes x 3 bits = 96 B
        assert_eq!(QT49_GROUP_BYTES, 8 + 2 * 128 * 3 / 8);
    }

    /// The xlds twin shares the qt44 xlds launch geometry and changes only the weight load.
    #[test]
    fn xlds_twin_symbol_and_source() {
        use crate::moe_grouped_qt44_iu4::{A8_XLDS_SRC as Q44_SRC, A8_XLDS_SYMBOL as Q44_SYM};
        assert_eq!(A8_XLDS_SYMBOL, Q44_SYM.replace("qt44", "qt49"));
        assert!(A8_XLDS_SRC.contains(&format!("void {A8_XLDS_SYMBOL}(")));
        assert!(!A8_XLDS_SRC.contains(Q44_SYM));
        assert!(A8_XLDS_SRC.contains("#define A8_QBLOCK_BYTES 104"));
        assert_eq!(A8_XLDS_BLOCK, 256);
        assert_eq!(A8_XLDS_LDS as usize, 2 * 64 * (136 + 4));
        // everything from the epoch body on is the qt44 xlds body's, verbatim
        let tail = |s: &'static str| &s[s.find("struct mc_xregs").expect("body")..];
        let strip = |s: &str| s.replace("A8_QBLOCK_BYTES", "136").replace("qt49", "qt44");
        assert_eq!(strip(tail(A8_XLDS_SRC)), strip(tail(Q44_SRC)));
        assert!(!A8_GFX12_SRC.contains("xlds"));
    }
}
