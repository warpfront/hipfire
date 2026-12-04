// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Raon grouped W4A4 routed-expert GEMM for gfx1201 (`kernels/src/moe_grouped_qt44_iu4_sym.gfx12.hip`).
//!
//! One kernel family serves the gate/up (`M = 2 * 1088`, `K = 2560`) and the down
//! (`M = 2560`, `K = 1280`) projection of a symmetric qt44 (MQ4G256V2, `zp == -8 * sc`)
//! expert set against the `block_i4_128` activation sidecar of `Gpu::ensure_int4_mmq_x`
//! (epoch-major `[K / 128, x_src_rows]`). Output is F32 `[m_total, M]` in grouped order,
//! a drop-in for `gemm_mq4g256v2_moe_grouped_wmma_k2`'s output. See the kernel header for
//! the arithmetic and the leader/tile-run scheme.

use crate::dispatch::{Gpu, GpuTensor};
use crate::gemm::moe_expert_table_len;
use hip_bridge::HipResult;
use std::ffi::c_void;

pub const SRC: &str = include_str!("../../../kernels/src/moe_grouped_qt44_iu4_sym.gfx12.hip");
pub const MODULE: &str = "moe_grouped_qt44_iu4_sym_gfx12";
/// Module of the one-row EXPERT-M1 twin ([`expert_m1`]); a uniquely named item so the registry coverage scan
/// resolves it (a path-qualified `MODULE` is ambiguous across the crate).
pub const EXPERT_M1_MODULE: &str = "moe_grouped_qt44_a8_sym_m1";

/// Row fragments per wave and tile-run widths built into the module (`nt`, `rf`).
pub const ENTRIES: [(usize, usize); 5] = [(1, 1), (2, 1), (4, 1), (1, 2), (2, 2)];

pub const A8_SRC: &str = include_str!("../../../kernels/src/moe_grouped_qt44_a8_sym.gfx12.hip");
pub const A8_MODULE: &str = "moe_grouped_qt44_a8_sym_gfx12";
/// Entries of the W4A8 module (`nt4r1` spills the VGPR file and is not built).
pub const A8_ENTRIES: [(usize, usize); 4] = [(1, 1), (2, 1), (1, 2), (2, 2)];

/// GEN-MOE packet A winner M3 (`kernels/src/moe_grouped_qt44_a8_sym_xlds.gfx12.hip`): nt4 x rf1, 8 waves, the X epoch tile
/// of a 4-tile (64-slot) expert run staged once per CTA in a 2-stage LDS ring. Same 72-byte kernarg ABI and bit-identical output
/// as the `nt{1,2}r{1,2}` entries; own module, so the incumbent module's code is untouched.
pub const A8_XLDS_SRC: &str =
    include_str!("../../../kernels/src/moe_grouped_qt44_a8_sym_xlds.gfx12.hip");
pub const A8_XLDS_MODULE: &str = "moe_grouped_qt44_a8_sym_xlds_gfx12";
pub const A8_XLDS_SYMBOL: &str = "moe_grouped_qt44_a8_sym_gfx1201_xlds_nt4r1w8";
/// Threads per xlds CTA (8 waves, each one 16-row weight fragment: 128 weight rows per CTA).
pub const A8_XLDS_BLOCK: u32 = 256;
/// Dynamic LDS of the xlds body (2 stages x 64 rows x (136 B qs pitch + 4 B d)).
pub const A8_XLDS_LDS: u32 = 17920;
/// Smallest launch size routed to the xlds entry, in GROUPED rows (`m_total`, the sentinel-padded launch bound: the unit
/// `select_entry_a8` uses, grid y = `m_total / 16`), NOT tokens: the launcher never sees the token count. Receipt j6313
/// (`--row-key launch_rows`, Raon route histogram, vs the dispatched `nt2r1`/`nt2r2`): 1-16 tokens (`m_total` 96-1536)
/// are 1.00-1.16x, 32 tokens (2112) 0.994x, 64 tokens (2304) 0.99x, 4096 tokens (26496) 0.825x.
// selector-receipt: receipts/selectors/moe_a8_xlds_min_rows.json
pub(crate) const MOE_A8_XLDS_MIN_ROWS: usize = 2304;

/// Whether the xlds entry takes a W4A8 launch: exact gfx1201, `m_total >= MOE_A8_XLDS_MIN_ROWS` and
/// `m % 128 == 0` (8 waves x 16 weight rows per CTA; grid x = `m / 128`). Every other launch runs `select_entry_a8`'s entry.
pub(crate) fn a8_xlds_admits(arch: &str, m_total: usize, m: usize) -> bool {
    arch == "gfx1201" && m_total >= MOE_A8_XLDS_MIN_ROWS && m > 0 && m % 128 == 0
}

/// gfx11 (gfx1100 / gfx1151) twin of the W4A8 module: RDNA3 K16 iu8 operand form, same fold, so its
/// output is bit-identical to the gfx1201 module's for equal inputs.
pub const A8_GFX11_SRC: &str =
    include_str!("../../../kernels/src/moe_grouped_qt44_a8_sym.gfx11.hip");
pub const A8_GFX11_MODULE: &str = "moe_grouped_qt44_a8_sym_gfx11";
/// Entries of the gfx11 W4A8 module (`nt4r2` spills and is not built).
pub const A8_GFX11_ENTRIES: [(usize, usize); 5] = [(1, 1), (2, 1), (4, 1), (1, 2), (2, 2)];

/// Whether `arch` has a W4A8 module (gfx1201, or the gfx11 twin on gfx1100 / gfx1151).
pub fn a8_supported(arch: &str) -> bool {
    matches!(arch, "gfx1201" | "gfx1100" | "gfx1151")
}

/// Whether `arch` has the W4A4 and FP8 modules (gfx1201 only).
pub fn a4_fp8_supported(arch: &str) -> bool {
    arch == "gfx1201"
}

/// Built W4A8 `(nt, rf)` entries of `arch`'s module (empty when unsupported).
pub fn a8_entries(arch: &str) -> &'static [(usize, usize)] {
    match arch {
        "gfx1201" => &A8_ENTRIES,
        "gfx1100" | "gfx1151" => &A8_GFX11_ENTRIES,
        _ => &[],
    }
}

/// Symbol of the gfx11 W4A8 `(nt, rf)` entry.
pub fn symbol_a8_gfx11(nt: usize, rf: usize) -> Option<&'static str> {
    Some(match (nt, rf) {
        (1, 1) => "moe_grouped_qt44_a8_sym_gfx11_nt1r1",
        (2, 1) => "moe_grouped_qt44_a8_sym_gfx11_nt2r1",
        (4, 1) => "moe_grouped_qt44_a8_sym_gfx11_nt4r1",
        (1, 2) => "moe_grouped_qt44_a8_sym_gfx11_nt1r2",
        (2, 2) => "moe_grouped_qt44_a8_sym_gfx11_nt2r2",
        _ => return None,
    })
}

/// Default gfx11 W4A8 `(nt, rf)`; `m_total` is the launch's grouped-row bound (`grouped_moe_m_total_bound`).
/// gfx1100 (7900 XTX): `nt2r2` (direct weights, no half-row exchange) from `GFX1100_NT2R2_MIN_ROWS` grouped rows,
/// which covers the XTX's 512-row prefill chunks (bound 4992 at top-6: real route histograms, gate/up -11% and
/// down -7% against the former `nt2r1` there; 256 tokens, bound 3456, is 2-3% slower with `nt2r2`, so it stays
/// `nt2r1`). gfx1151 (Strix Halo, bandwidth bound): `nt2r2` at >= 12288 grouped rows (4096 tokens: 8.00 / 5.01 ms),
/// below it `nt4r1` (512 tokens: gate/up 2.12 ms, down 1.32 ms). `rf = 2` needs `m % 128 == 0`.
// selector-receipt: receipts/selectors/gfx1100_a8_nt2r2_min_rows.json
pub const GFX1100_NT2R2_MIN_ROWS: usize = 4_096;
pub fn select_entry_a8_gfx11(arch: &str, m_total: usize, m: usize) -> (usize, usize) {
    let rf2_from = if arch == "gfx1100" {
        GFX1100_NT2R2_MIN_ROWS
    } else {
        12_288
    };
    if m_total >= rf2_from && m % 128 == 0 {
        (2, 2)
    } else if arch == "gfx1151" {
        (4, 1)
    } else {
        (2, 1)
    }
}

/// Symbol of the W4A8 `(nt, rf)` entry.
pub fn symbol_a8(nt: usize, rf: usize) -> Option<&'static str> {
    Some(match (nt, rf) {
        (1, 1) => "moe_grouped_qt44_a8_sym_gfx1201_nt1r1",
        (2, 1) => "moe_grouped_qt44_a8_sym_gfx1201_nt2r1",
        (1, 2) => "moe_grouped_qt44_a8_sym_gfx1201_nt1r2",
        (2, 2) => "moe_grouped_qt44_a8_sym_gfx1201_nt2r2",
        _ => return None,
    })
}

/// Default W4A8 `(nt, rf)` from the node sweep (`bench_moe_grouped_qt44_iu4`, R9700, 64..8192 tokens,
/// uniform and skewed routing, `raon/pfx/ev/fp8/a8sel/`): from 4096 grouped rows the two-tile x
/// two-fragment entry wins (routed gate/up 0.95x of `nt2r1` at 640 tokens, 0.83x at 1024, 0.73x at
/// 4096; one-expert shared/dense at 4096 rows 0.89-0.94x); below it (weight-stream bound) `nt2r1`
/// ties or wins. Every entry gives bit-identical output.
pub fn select_entry_a8(m_total: usize, m: usize) -> (usize, usize) {
    if m_total >= 4096 && m % 128 == 0 {
        (2, 2)
    } else {
        (2, 1)
    }
}

pub const FP8_SRC: &str = include_str!("../../../kernels/src/moe_grouped_qt44_fp8_sym.gfx12.hip");
pub const FP8_MODULE: &str = "moe_grouped_qt44_fp8_sym_gfx12";
/// Entries of the W4FP8 module (the a8 set; `nt4r1` spills the VGPR file and is not built).
pub const FP8_ENTRIES: [(usize, usize); 4] = [(1, 1), (2, 1), (1, 2), (2, 2)];
/// e4m3 activation sidecar producer (`Gpu::ensure_fp8_mmq_x`, kernel `quantize_fp8_mmq_ds128`).
pub const FP8_X_SRC: &str = include_str!("../../../kernels/src/quantize_fp8_mmq_ds128.gfx12.hip");
pub const FP8_X_MODULE: &str = "quantize_fp8_mmq_ds128_gfx12";

/// Symbol of the W4FP8 `(nt, rf)` entry.
pub fn symbol_fp8(nt: usize, rf: usize) -> Option<&'static str> {
    Some(match (nt, rf) {
        (1, 1) => "moe_grouped_qt44_fp8_sym_gfx1201_nt1r1",
        (2, 1) => "moe_grouped_qt44_fp8_sym_gfx1201_nt2r1",
        (1, 2) => "moe_grouped_qt44_fp8_sym_gfx1201_nt1r2",
        (2, 2) => "moe_grouped_qt44_fp8_sym_gfx1201_nt2r2",
        _ => return None,
    })
}

/// Default W4FP8 `(nt, rf)` from the node sweep (`bench_moe_grouped_qt44_iu4 --sites routed,shared,dense`,
/// R9700, uniform routing, 512..4096 tokens): the two-tile x two-fragment entry (needs `m % 128 == 0`)
/// wins from about 4096 grouped rows (routed 1024 tokens, 7152 rows: 863 vs 1017 us gate/up; 4096-row
/// single-expert down/dense 6-11%); below it `nt2r1` ties or wins (routed 512 tokens, 4048 rows, is a
/// tie; dense gate/up at <= 2048 rows is 16% faster with `nt2r1`).
pub fn select_entry_fp8(m_total: usize, m: usize) -> (usize, usize) {
    if m_total >= 4096 && m % 128 == 0 {
        (2, 2)
    } else {
        (2, 1)
    }
}

/// Activation sidecar family of a grouped symmetric launch.
#[derive(Clone, Copy)]
enum SymAct {
    A4,
    A8,
    Fp8,
}

/// Symbol of the `(nt, rf)` entry.
pub fn symbol(nt: usize, rf: usize) -> Option<&'static str> {
    Some(match (nt, rf) {
        (1, 1) => "moe_grouped_qt44_iu4_sym_gfx1201_nt1r1",
        (2, 1) => "moe_grouped_qt44_iu4_sym_gfx1201_nt2r1",
        (4, 1) => "moe_grouped_qt44_iu4_sym_gfx1201_nt4r1",
        (1, 2) => "moe_grouped_qt44_iu4_sym_gfx1201_nt1r2",
        (2, 2) => "moe_grouped_qt44_iu4_sym_gfx1201_nt2r2",
        _ => return None,
    })
}

/// Default `(nt, rf)` entry of a launch with `m_total` grouped rows and `m` output rows, from the
/// node bench (`bench_moe_grouped_qt44_iu4`, R9700): at >= 12288 grouped rows (about 2048 tokens at
/// top-6) the two-tile x two-fragment entry is fastest (136 TOPS at 4096 tokens), below it the
/// four-tile x one-fragment entry (weight-stream bound at 512 tokens). `rf = 2` needs `m % 128 == 0`.
pub fn select_entry(m_total: usize, m: usize) -> (usize, usize) {
    if m_total >= 12288 && m % 128 == 0 {
        (2, 2)
    } else {
        (4, 1)
    }
}

impl Gpu {
    /// Grouped symmetric qt44 expert GEMM over a `block_i4_128` sidecar (`xq`, as returned by
    /// [`Gpu::ensure_int4_mmq_x`]); `y_grouped` is F32 `[m_total, m]`. `m % (64 * rf) == 0`,
    /// `k % 256 == 0`, `m_total % 16 == 0`. `expert_offsets` is the scatter's `[E + 1]` slot
    /// prefix (16-aligned). gfx1201 only.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_mq4g256v2_moe_grouped_iu4_sym(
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
        self.grouped_sym_launch(
            SymAct::A4,
            expert_weight_ptrs,
            expert_tile_ids,
            expert_offsets,
            sorted_slot_index,
            xq,
            y_grouped,
            m,
            k,
            x_row_div,
            m_total,
            x_src_rows,
            nt,
            rf,
        )
    }

    /// [`Gpu::gemm_mq4g256v2_moe_grouped_iu4_sym`] over the int8 `block_i8_128` sidecar of
    /// [`Gpu::ensure_int8_mmq_x`] (W4A8, `wmma_i32_16x16x16_iu8`): same ABI, shapes and F32 output.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_mq4g256v2_moe_grouped_a8_sym(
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
        self.grouped_sym_launch(
            SymAct::A8,
            expert_weight_ptrs,
            expert_tile_ids,
            expert_offsets,
            sorted_slot_index,
            xq,
            y_grouped,
            m,
            k,
            x_row_div,
            m_total,
            x_src_rows,
            nt,
            rf,
        )
    }

    /// [`Gpu::gemm_mq4g256v2_moe_grouped_iu4_sym`] over the e4m3 `block_fp8_128` sidecar of
    /// [`Gpu::ensure_fp8_mmq_x`] (W4FP8, `wmma_f32_16x16x16_fp8_fp8`): same ABI, shapes and F32
    /// output as [`Gpu::gemm_mq4g256v2_moe_grouped_a8_sym`].
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_mq4g256v2_moe_grouped_fp8_sym(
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
        self.grouped_sym_launch(
            SymAct::Fp8,
            expert_weight_ptrs,
            expert_tile_ids,
            expert_offsets,
            sorted_slot_index,
            xq,
            y_grouped,
            m,
            k,
            x_row_div,
            m_total,
            x_src_rows,
            nt,
            rf,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn grouped_sym_launch(
        &mut self,
        act: SymAct,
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
        self.require_shipped_mq4_experts("grouped qt44 symmetric IU4/A8/FP8 launch")?;
        let err = |what: &str| hip_bridge::HipError::new(0, what);
        let gfx11 = matches!(self.arch.as_str(), "gfx1100" | "gfx1151");
        let supported = match act {
            SymAct::A8 => a8_supported(&self.arch),
            SymAct::A4 | SymAct::Fp8 => a4_fp8_supported(&self.arch),
        };
        if !supported {
            return Err(err(
                "grouped qt44 symmetric GEMM: W4A8 on gfx1201/gfx1100/gfx1151, W4A4/FP8 on gfx1201 only",
            ));
        }
        let xlds = matches!(act, SymAct::A8) && a8_xlds_admits(&self.arch, m_total, m);
        let (func, module, src) = if xlds {
            (Some(A8_XLDS_SYMBOL), A8_XLDS_MODULE, A8_XLDS_SRC)
        } else {
            match act {
                SymAct::A4 => (symbol(nt, rf), MODULE, SRC),
                SymAct::A8 if gfx11 => (symbol_a8_gfx11(nt, rf), A8_GFX11_MODULE, A8_GFX11_SRC),
                SymAct::A8 => (symbol_a8(nt, rf), A8_MODULE, A8_SRC),
                SymAct::Fp8 => (symbol_fp8(nt, rf), FP8_MODULE, FP8_SRC),
            }
        };
        let func = func.ok_or_else(|| err("grouped qt44 symmetric GEMM: unbuilt (nt, rf)"))?;
        if m == 0
            || m % (64 * rf) != 0
            || k == 0
            || k % 256 != 0
            || m_total % 16 != 0
            || x_row_div == 0
        {
            return Err(err(
                "grouped qt44 symmetric GEMM: shape (M % 64*rf, K % 256, m_total % 16)",
            ));
        }
        if m_total.max(x_src_rows).max(m) > (i32::MAX as usize) / 2 {
            return Err(err(
                "grouped qt44 symmetric GEMM: extent exceeds 32-bit slot indices",
            ));
        }
        #[cfg(feature = "lab")]
        let lab_mode = if matches!(act, SymAct::A8) && (gfx11 || self.arch_caps.is_gfx1201()) {
            lab_m1::admit(m, k, m_total, x_src_rows, x_row_div)
        } else {
            None
        };
        // Product (exact gfx1100 / gfx1201, load attested `experts_symmetric`; on gfx1201 the owned scope names the
        // seam too and changes nothing), exact gfx1151 inside an owned-decode scope that substitutes the experts
        // seam, and lab `on` (any gfx11) bind the one-row twin; lab `shadow` keeps the incumbent in the real Y and
        // compares the twin beside it.
        let m1_bound = matches!(act, SymAct::A8)
            && expert_m1::product_binds(
                expert_m1::arch_binds(
                    &self.arch_caps,
                    crate::owned_subst::active(crate::owned_subst::Subst::Experts),
                ),
                self.expert_m1_attested == Some(true),
                (m, k, m_total, x_src_rows, x_row_div),
            );
        #[cfg(feature = "lab")]
        let m1_bound = (m1_bound && lab_mode != Some(lab_m1::Mode::Shadow))
            || lab_mode == Some(lab_m1::Mode::On);
        if m1_bound {
            let sym = expert_m1::symbol(k, 0).expect("admitted K");
            self.ensure_kernel(expert_m1::MODULE, expert_m1::SRC, sym)?;
            expert_m1::count_bound(k);
            return self.expert_m1_raw_launch(
                sym,
                [(m / 16) as u32, (m_total / 16) as u32, 1],
                128,
                0,
                [
                    expert_weight_ptrs.buf.as_ptr(),
                    expert_tile_ids.buf.as_ptr(),
                    expert_offsets.buf.as_ptr(),
                    sorted_slot_index.buf.as_ptr(),
                ],
                xq,
                y_grouped.buf.as_ptr(),
                [
                    m as i32,
                    k as i32,
                    x_row_div as i32,
                    m_total as i32,
                    x_src_rows as i32,
                    moe_expert_table_len(expert_weight_ptrs),
                ],
            );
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
        // xlds: 8 waves x 16 rows = 128 weight rows per CTA, 256 threads, dynamic LDS ring; same grid y.
        let (grid_x, block, lds) = if xlds {
            (m / 128, A8_XLDS_BLOCK, A8_XLDS_LDS)
        } else {
            (m / (64 * rf), 128, 0)
        };
        let grid = [grid_x as u32, (m_total / 16) as u32, 1];
        let bytes = m_total * (k / 2 + m * 4);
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
        #[cfg(feature = "lab")]
        if lab_mode == Some(lab_m1::Mode::Shadow) && result.is_ok() {
            self.lab_m1_shadow(
                expert_weight_ptrs,
                expert_tile_ids,
                expert_offsets,
                sorted_slot_index,
                xq,
                y_grouped,
                (m, k, x_row_div, m_total, x_src_rows),
                (func, grid, block, lds),
            )?;
        }
        result
    }

    /// EXPERT-M1: launch one kernel of the grouped-sym 12-argument ABI with an arbitrary `y`.
    #[allow(clippy::too_many_arguments)]
    fn expert_m1_raw_launch(
        &mut self,
        func: &'static str,
        grid: [u32; 3],
        block: u32,
        lds: u32,
        tabs: [*mut c_void; 4],
        xq: *mut c_void,
        yp: *mut c_void,
        ints: [i32; 6],
    ) -> HipResult<()> {
        let [ep, tp, op, sp] = tabs;
        let [mv, kv, dv, mt, xs, nev] = ints;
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
        let bytes = mt as usize * (kv as usize / 2 + mv as usize * 4);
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

/// EXPERT-M1: the one-row decode expert twin `moe_grouped_qt44_a8_sym_m1.hip` (same 72-byte ABI as the
/// incumbent `moe_grouped_qt44_a8_sym_gfx11_*` / `_gfx1201_*`). Product default on exact gfx1100 and exact gfx1201 when the load attested
/// `experts_symmetric` ([`Gpu::note_experts_symmetric`]); on exact gfx1151 it binds only inside an owned-decode
/// scope that substitutes [`crate::owned_subst::Subst::Experts`] (the product default there stays the eager `nt4r1`);
/// binds only the exact Inkling one-row decode shape
/// `(M, K, m_total, x_src_rows, x_row_div) = (2304, {2304 | 1280}, 128, 8, 1)` of the W4A8 gfx11 launch.
/// Every other arch and shape runs the incumbent.
pub mod expert_m1 {
    use crate::arch_caps::ArchCaps;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    pub const SRC: &str = include_str!("../../../kernels/src/moe_grouped_qt44_a8_sym_m1.hip");
    pub const MODULE: &str = super::EXPERT_M1_MODULE;
    /// Product symbols of the gate/up (K = 2304) and down (K = 1280) entries.
    pub const SYMBOL_GU: &str = "moe_grouped_qt44_a8_sym_m1_gu";
    pub const SYMBOL_DOWN: &str = "moe_grouped_qt44_a8_sym_m1_down";

    /// Symbol of the `K` (2304 gate/up, 1280 down) entry; `plant` 0 is the product twin, 1..=7 the planted
    /// defects of the kernel header (never launched by the product selector).
    pub fn symbol(k: usize, plant: u8) -> Option<&'static str> {
        const GU: [&str; 8] = [
            SYMBOL_GU,
            "moe_grouped_qt44_a8_sym_m1_gu_p1",
            "moe_grouped_qt44_a8_sym_m1_gu_p2",
            "moe_grouped_qt44_a8_sym_m1_gu_p3",
            "moe_grouped_qt44_a8_sym_m1_gu_p4",
            "moe_grouped_qt44_a8_sym_m1_gu_p5",
            "moe_grouped_qt44_a8_sym_m1_gu_p6",
            "moe_grouped_qt44_a8_sym_m1_gu_p7",
        ];
        const DN: [&str; 8] = [
            SYMBOL_DOWN,
            "moe_grouped_qt44_a8_sym_m1_down_p1",
            "moe_grouped_qt44_a8_sym_m1_down_p2",
            "moe_grouped_qt44_a8_sym_m1_down_p3",
            "moe_grouped_qt44_a8_sym_m1_down_p4",
            "moe_grouped_qt44_a8_sym_m1_down_p5",
            "moe_grouped_qt44_a8_sym_m1_down_p6",
            "moe_grouped_qt44_a8_sym_m1_down_p7",
        ];
        match k {
            2304 => GU.get(plant as usize).copied(),
            1280 => DN.get(plant as usize).copied(),
            _ => None,
        }
    }

    /// The one registered tuple.
    pub const fn bound_shape(t: (usize, usize, usize, usize, usize)) -> bool {
        let (m, k, m_total, x_src_rows, x_row_div) = t;
        m == 2304 && (k == 2304 || k == 1280) && m_total == 128 && x_src_rows == 8 && x_row_div == 1
    }

    static BOUND: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
    static FORCED_OFF: AtomicBool = AtomicBool::new(false);

    /// Arch gate of the selector. Exact gfx1100 and gfx1201: always, inside an owned scope (the gfx1201 R9 set
    /// names the experts seam) as outside it (the product default). Exact gfx1151: only while an owned-decode
    /// scope substitutes the experts seam (`owned_experts`); outside it gfx1151 keeps the incumbent. Every other
    /// arch: never.
    pub(crate) fn arch_binds(caps: &ArchCaps, owned_experts: bool) -> bool {
        caps.is_gfx1100() || caps.is_gfx1201() || (caps.is_gfx1151() && owned_experts)
    }

    /// Product selector decision: [`arch_binds`] passed, `experts_symmetric` attested, registered tuple, not
    /// forced off by the test hook.
    pub(crate) fn product_binds(
        exact_arch: bool,
        attested: bool,
        t: (usize, usize, usize, usize, usize),
    ) -> bool {
        exact_arch && attested && bound_shape(t) && !FORCED_OFF.load(Ordering::Relaxed)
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

    /// Test/lab hook: force the product selector off (the incumbent runs everywhere), to build an
    /// "old stock" arm from the same binary. Not an env knob; compiled only with `lab`.
    #[cfg(feature = "lab")]
    pub fn lab_force_off(off: bool) {
        FORCED_OFF.store(off, Ordering::Relaxed);
    }
}

/// EXPERT-M1 lab harness (feature `lab`): explicit arming (`on` binds on any gfx11, `shadow` compares the
/// twin beside the incumbent on exact gfx1100 / gfx1151) and its shadow-compare state.
#[cfg(feature = "lab")]
pub mod lab_m1 {
    use std::sync::Mutex;

    pub use super::expert_m1::{symbol, MODULE, SRC};

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub enum Mode {
        Off,
        /// The twin replaces the incumbent on bound launches.
        On,
        /// The incumbent runs; the twin also runs into a poisoned shadow Y and is compared bit for bit.
        Shadow,
    }

    #[derive(Default, Clone, Debug)]
    pub struct Counters {
        /// Bound launches `[gate/up, down]` (mode On).
        pub bound: [u64; 2],
        /// Admitted-mode launches whose shape was not the bound one.
        pub not_bound: u64,
        /// Shadow-compared launches `[gate/up, down]`.
        pub shadow: [u64; 2],
        pub contract_fail: u64,
        pub tiles_live: u64,
        pub tiles_allpad: u64,
        pub tiles_sentinel: u64,
        pub bad_launches: u64,
        pub words_compared: u64,
        pub mismatch_words: u64,
        pub pad_mismatch_words: u64,
        pub guard_violations: u64,
        pub sentinel_violations: u64,
        pub rerun_mismatch_words: u64,
        pub operand_changed: u64,
        pub first: Vec<String>,
    }

    pub(super) struct State {
        pub mode: Mode,
        pub symmetric: bool,
        pub plant: u8,
        pub c: Counters,
    }

    impl Default for State {
        fn default() -> Self {
            Self {
                mode: Mode::Off,
                symmetric: false,
                plant: 0,
                c: Counters::default(),
            }
        }
    }

    static STATE: Mutex<Option<State>> = Mutex::new(None);

    pub(super) fn with<R>(f: impl FnOnce(&mut State) -> R) -> R {
        let mut g = STATE.lock().unwrap();
        f(g.get_or_insert_with(State::default))
    }

    pub fn counters() -> Counters {
        with(|s| s.c.clone())
    }

    /// The mode a launch of this shape runs in: `None` unless armed with `experts_symmetric` attested and
    /// the shape is exactly the Inkling one-row decode shape.
    pub fn admit(
        m: usize,
        k: usize,
        m_total: usize,
        x_src_rows: usize,
        x_row_div: usize,
    ) -> Option<Mode> {
        with(|s| {
            if s.mode == Mode::Off || !s.symmetric {
                return None;
            }
            if !super::expert_m1::bound_shape((m, k, m_total, x_src_rows, x_row_div)) {
                s.c.not_bound += 1;
                return None;
            }
            if s.mode == Mode::On {
                s.c.bound[usize::from(k == 1280)] += 1;
            }
            Some(s.mode)
        })
    }

    pub fn plant() -> u8 {
        with(|s| s.plant)
    }

    pub fn report() -> String {
        with(|s| {
            let c = &s.c;
            format!(
                "lab_m1 mode={:?} plant={} bound(gu,down)={:?} not_bound={} shadow(gu,down)={:?} tiles(live,allpad,sentinel)=({},{},{}) \
                 contract_fail={} bad_launches={} words_compared={} mismatch_words={} pad_mismatch_words={} guard_violations={} \
                 sentinel_violations={} rerun_mismatch_words={} operand_changed={}\n{}",
                s.mode,
                s.plant,
                c.bound,
                c.not_bound,
                c.shadow,
                c.tiles_live,
                c.tiles_allpad,
                c.tiles_sentinel,
                c.contract_fail,
                c.bad_launches,
                c.words_compared,
                c.mismatch_words,
                c.pad_mismatch_words,
                c.guard_violations,
                c.sentinel_violations,
                c.rerun_mismatch_words,
                c.operand_changed,
                c.first.join("\n"),
            )
        })
    }

    /// Poisoned shadow outputs (guard slab + Y + guard slab, twice) and Xq snapshots.
    pub(super) struct Bufs {
        pub y_a: hip_bridge::DeviceBuffer,
        pub y_b: hip_bridge::DeviceBuffer,
        pub xq_pre: hip_bridge::DeviceBuffer,
        pub xq_post: hip_bridge::DeviceBuffer,
        pub ybytes: usize,
    }
    // The lab harness drives one GPU from one thread at a time.
    unsafe impl Send for Bufs {}
    pub(super) static BUFS: Mutex<Option<Bufs>> = Mutex::new(None);
    pub(super) const GUARD: usize = 1 << 20;
    pub(super) const POISON: u8 = 0xFF;
}

impl Gpu {
    /// Record one load's `experts_symmetric` attestation (every layer's routed-expert halves symmetric).
    /// Sticky AND across loads on this device: the EXPERT-M1 product selector binds only while every load
    /// noted so far attested.
    pub fn note_experts_symmetric(&mut self, all_layers_symmetric: bool) {
        self.expert_m1_attested =
            Some(self.expert_m1_attested.unwrap_or(true) && all_layers_symmetric);
    }

    /// Record one load's symmetric-qt48 decode eligibility (every layer's
    /// routed-expert halves symmetric at the qt48 width). Sticky AND across
    /// loads on this device: the EXPERT-M1-qt48 product selector binds only
    /// while every load noted so far was eligible.
    pub fn note_m1_qt48_decode(&mut self, eligible: bool) {
        self.expert_m1_qt48_attested =
            Some(self.expert_m1_qt48_attested.unwrap_or(true) && eligible);
    }

    /// Record one load's symmetric-qt47 decode eligibility (every layer's
    /// routed-expert halves symmetric at the qt47 width). Sticky AND across
    /// loads on this device: the EXPERT-M1-qt47 product selector binds only
    /// while every load noted so far was eligible.
    pub fn note_m1_qt47_decode(&mut self, eligible: bool) {
        self.expert_m1_qt47_attested =
            Some(self.expert_m1_qt47_attested.unwrap_or(true) && eligible);
    }
}

#[cfg(feature = "lab")]
impl Gpu {
    /// Arm the EXPERT-M1 lab selector. `experts_symmetric` must be the load's attested
    /// `XtsCertificate` result (every layer's experts symmetric); without it nothing binds. `plant` selects a
    /// planted-defect entry (0 = the twin) for the gate-3 controls. gfx1100 / gfx1151 / gfx1201 only.
    pub fn lab_expert_m1_arm(
        &mut self,
        mode: lab_m1::Mode,
        experts_symmetric: bool,
        plant: u8,
    ) -> HipResult<()> {
        if !(self.arch_caps.is_gfx1100()
            || self.arch_caps.is_gfx1151()
            || self.arch_caps.is_gfx1201())
        {
            return Err(hip_bridge::HipError::new(
                0,
                "lab_expert_m1_arm: gfx1100 / gfx1151 / gfx1201 only",
            ));
        }
        for k in [2304usize, 1280] {
            let sym = lab_m1::symbol(k, plant)
                .ok_or_else(|| hip_bridge::HipError::new(0, "lab_expert_m1_arm: bad plant"))?;
            self.ensure_kernel(lab_m1::MODULE, lab_m1::SRC, sym)?;
        }
        lab_m1::with(|s| {
            s.mode = mode;
            s.symmetric = experts_symmetric;
            s.plant = plant;
        });
        Ok(())
    }

    pub fn lab_expert_m1_report(&self) -> String {
        lab_m1::report()
    }

    /// Shadow compare of one admitted launch (the incumbent has just been enqueued into the real Y).
    #[allow(clippy::too_many_arguments)]
    fn lab_m1_shadow(
        &mut self,
        ptrs: &GpuTensor,
        tiles: &GpuTensor,
        offs: &GpuTensor,
        sorted: &GpuTensor,
        xq: *mut c_void,
        y: &GpuTensor,
        shape: (usize, usize, usize, usize, usize),
        inc: (&'static str, [u32; 3], u32, u32),
    ) -> HipResult<()> {
        use lab_m1::{BUFS, GUARD, POISON};
        let (m, k, x_row_div, m_total, x_src_rows) = shape;
        let err = |what: String| hip_bridge::HipError::new(0, &what);
        let kind = usize::from(k == 1280);
        let plant = lab_m1::plant();
        let sym = lab_m1::symbol(k, plant).expect("admitted K");
        let nev = moe_expert_table_len(ptrs);
        let nevu = nev as usize;
        let n_tiles = m_total / 16;
        let ybytes = m_total * m * 4;
        let xbytes = (k / 128) * x_src_rows * 136;
        self.hip.device_synchronize()?;

        let rd = |g: &Gpu, t: &GpuTensor, nbytes: usize| -> HipResult<Vec<u8>> {
            if t.buf.size() < nbytes {
                return Err(hip_bridge::HipError::new(
                    0,
                    "lab_m1_shadow: operand smaller than its contract",
                ));
            }
            let mut b = vec![0u8; nbytes];
            g.hip.memcpy_dtoh(&mut b, &t.buf)?;
            Ok(b)
        };
        let i32s = |b: &[u8]| -> Vec<i32> {
            b.chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        let pre_tiles = rd(self, tiles, n_tiles * 4)?;
        let pre_offs = rd(self, offs, nevu * 4)?;
        let pre_sorted = rd(self, sorted, m_total * 4)?;
        let pre_ptrs = rd(self, ptrs, nevu * 8)?;

        // Route contract, every launch.
        let (tl, of, so) = (i32s(&pre_tiles), i32s(&pre_offs), i32s(&pre_sorted));
        let mut valid = vec![false; n_tiles];
        let mut notes: Vec<String> = Vec::new();
        let (mut live, mut allpad, mut sentinel) = (0u64, 0u64, 0u64);
        let mut seen = std::collections::HashSet::new();
        for t in 0..n_tiles {
            let e = tl[t];
            if e < 0 || e as usize >= nevu {
                sentinel += 1;
                continue;
            }
            valid[t] = true;
            if !seen.insert(e) {
                notes.push(format!("contract: duplicate expert {e} at tile {t}"));
            }
            if of[e as usize] != (16 * t) as i32 {
                notes.push(format!(
                    "contract: offsets[{e}]={} != 16*{t}",
                    of[e as usize]
                ));
            }
            if so[16 * t + 1..16 * t + 16].iter().any(|&v| v != -1) {
                notes.push(format!("contract: sorted[16*{t}+1..+15] not all -1"));
            }
            let s0 = so[16 * t];
            if s0 < 0 {
                allpad += 1;
            } else if (s0 as usize) < x_src_rows {
                live += 1;
            } else {
                notes.push(format!("contract: tile {t} slot {s0} >= x_src_rows"));
            }
        }

        let mut guard = BUFS.lock().unwrap();
        if guard.is_none() {
            let tot = GUARD * 2 + ybytes;
            *guard = Some(lab_m1::Bufs {
                y_a: self.hip.malloc(tot)?,
                y_b: self.hip.malloc(tot)?,
                xq_pre: self.hip.malloc(1 << 16)?,
                xq_post: self.hip.malloc(1 << 16)?,
                ybytes,
            });
        }
        let bufs = guard.as_ref().unwrap();
        if bufs.ybytes != ybytes || xbytes > (1 << 16) {
            return Err(err(
                "lab_m1_shadow: shape differs from the first shadow launch".into(),
            ));
        }
        let tot = GUARD * 2 + ybytes;
        self.hip.memset(&bufs.y_a, POISON as i32, tot)?;
        self.hip.memset(&bufs.y_b, POISON as i32, tot)?;
        // SAFETY: both sizes are within the allocations and `xq` is the launch's live Xq of `xbytes`.
        unsafe {
            self.hip
                .memcpy_dtod_raw(bufs.xq_pre.as_ptr(), xq as *const c_void, xbytes)?;
        }
        let tabs = [
            ptrs.buf.as_ptr(),
            tiles.buf.as_ptr(),
            offs.buf.as_ptr(),
            sorted.buf.as_ptr(),
        ];
        let ints = [
            m as i32,
            k as i32,
            x_row_div as i32,
            m_total as i32,
            x_src_rows as i32,
            nev,
        ];
        let ya = (bufs.y_a.as_ptr() as *mut u8).wrapping_add(GUARD) as *mut c_void;
        let yb = (bufs.y_b.as_ptr() as *mut u8).wrapping_add(GUARD) as *mut c_void;
        let grid = [(m / 16) as u32, n_tiles as u32, 1];
        self.expert_m1_raw_launch(sym, grid, 128, 0, tabs, xq, ya, ints)?;
        self.expert_m1_raw_launch(inc.0, inc.1, inc.2, inc.3, tabs, xq, yb, ints)?;
        self.hip.device_synchronize()?;
        // SAFETY: as above.
        unsafe {
            self.hip
                .memcpy_dtod_raw(bufs.xq_post.as_ptr(), xq as *const c_void, xbytes)?;
        }

        let mut real = vec![0u8; ybytes];
        self.hip.memcpy_dtoh(&mut real, &y.buf)?;
        let mut sa = vec![0u8; GUARD * 2 + ybytes];
        let mut sb = vec![0u8; GUARD * 2 + ybytes];
        self.hip.memcpy_dtoh(&mut sa, &bufs.y_a)?;
        self.hip.memcpy_dtoh(&mut sb, &bufs.y_b)?;
        let mut xpre = vec![0u8; xbytes];
        let mut xpost = vec![0u8; xbytes];
        {
            let mut tmp = vec![0u8; 1 << 16];
            self.hip.memcpy_dtoh(&mut tmp, &bufs.xq_pre)?;
            xpre.copy_from_slice(&tmp[..xbytes]);
            self.hip.memcpy_dtoh(&mut tmp, &bufs.xq_post)?;
            xpost.copy_from_slice(&tmp[..xbytes]);
        }
        drop(guard);
        let post_tiles = rd(self, tiles, n_tiles * 4)?;
        let post_offs = rd(self, offs, nevu * 4)?;
        let post_sorted = rd(self, sorted, m_total * 4)?;
        let post_ptrs = rd(self, ptrs, nevu * 8)?;
        let operand_changed = pre_tiles != post_tiles
            || pre_offs != post_offs
            || pre_sorted != post_sorted
            || pre_ptrs != post_ptrs
            || xpre != xpost;

        let word = |b: &[u8], i: usize| {
            u32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]])
        };
        let (mut mism, mut pad_mism, mut rerun, mut sent_viol, mut compared) =
            (0u64, 0u64, 0u64, 0u64, 0u64);
        let mut first_mism: Option<String> = None;
        for pos in 0..m_total {
            for c in 0..m {
                let i = pos * m + c;
                let cand = word(&sa[GUARD..GUARD + ybytes], i);
                if !valid[pos / 16] {
                    if cand != 0xFFFF_FFFF {
                        sent_viol += 1;
                    }
                    if word(&sb[GUARD..GUARD + ybytes], i) != 0xFFFF_FFFF {
                        sent_viol += 1;
                    }
                    continue;
                }
                compared += 1;
                let inc_bits = word(&real, i);
                if cand != inc_bits {
                    mism += 1;
                    if pos % 16 != 0 {
                        pad_mism += 1;
                    }
                    if first_mism.is_none() {
                        first_mism = Some(format!(
                            "mismatch row {pos} (tile {} row {}) col {c}: twin {cand:#010x} incumbent {inc_bits:#010x}",
                            pos / 16,
                            pos % 16
                        ));
                    }
                }
                if word(&sb[GUARD..GUARD + ybytes], i) != inc_bits {
                    rerun += 1;
                }
            }
        }
        let mut guard_viol = 0u64;
        for buf in [&sa, &sb] {
            for off in [0, GUARD + ybytes] {
                guard_viol += buf[off..off + GUARD]
                    .iter()
                    .filter(|&&v| v != POISON)
                    .count() as u64;
            }
        }
        let bad = !notes.is_empty()
            || mism != 0
            || rerun != 0
            || sent_viol != 0
            || guard_viol != 0
            || operand_changed;
        lab_m1::with(|s| {
            let c = &mut s.c;
            c.shadow[kind] += 1;
            c.tiles_live += live;
            c.tiles_allpad += allpad;
            c.tiles_sentinel += sentinel;
            c.contract_fail += notes.len() as u64;
            c.words_compared += compared;
            c.mismatch_words += mism;
            c.pad_mismatch_words += pad_mism;
            c.guard_violations += guard_viol;
            c.sentinel_violations += sent_viol;
            c.rerun_mismatch_words += rerun;
            c.operand_changed += u64::from(operand_changed);
            if bad {
                c.bad_launches += 1;
                if c.first.len() < 12 {
                    let n = c.shadow[0] + c.shadow[1];
                    for s in notes.iter().take(2) {
                        c.first.push(format!("launch {n} K={k}: {s}"));
                    }
                    if let Some(f) = first_mism {
                        c.first.push(format!("launch {n} K={k}: {f}"));
                    }
                }
            }
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entries_have_symbols_and_the_default_is_built() {
        for (nt, rf) in ENTRIES {
            assert!(symbol(nt, rf).is_some(), "nt{nt}r{rf}");
        }
        assert!(symbol(8, 1).is_none());
        for (m_total, m) in [(4048, 2176), (25552, 2176), (25552, 2560), (12288, 64)] {
            let (nt, rf) = select_entry(m_total, m);
            assert!(ENTRIES.contains(&(nt, rf)));
            assert_eq!(m % (64 * rf), 0);
        }
        assert_eq!(select_entry(25552, 2176), (2, 2));
        assert_eq!(select_entry(4048, 2176), (4, 1));
        // rf = 2 needs m % 128 == 0
        assert_eq!(select_entry(25552, 192), (4, 1));
    }

    #[test]
    fn fp8_entries_have_symbols_and_the_selector_is_built() {
        for (nt, rf) in FP8_ENTRIES {
            assert!(symbol_fp8(nt, rf).is_some(), "nt{nt}r{rf}");
        }
        assert!(symbol_fp8(4, 1).is_none());
        for (m_total, m) in [
            (512, 1088),
            (4048, 2176),
            (7152, 2176),
            (25552, 2560),
            (4096, 12032),
        ] {
            let (nt, rf) = select_entry_fp8(m_total, m);
            assert!(FP8_ENTRIES.contains(&(nt, rf)));
            assert_eq!(m % (64 * rf), 0);
        }
        assert_eq!(select_entry_fp8(7152, 2176), (2, 2));
        assert_eq!(select_entry_fp8(4048, 2176), (2, 1));
        assert_eq!(select_entry_fp8(4096, 1088), (2, 1));
    }

    #[test]
    fn gfx11_a8_entries_have_symbols_and_the_default_is_built() {
        for arch in ["gfx1100", "gfx1151"] {
            assert!(a8_supported(arch) && !a4_fp8_supported(arch));
            for &(nt, rf) in a8_entries(arch) {
                assert!(symbol_a8_gfx11(nt, rf).is_some(), "{arch} nt{nt}r{rf}");
            }
            for (m_total, m) in [(4048, 2176), (25552, 2176), (25552, 2560), (12288, 64)] {
                let (nt, rf) = select_entry_a8_gfx11(arch, m_total, m);
                assert!(a8_entries(arch).contains(&(nt, rf)), "{arch} {m_total} {m}");
                assert_eq!(m % (64 * rf), 0);
            }
        }
        assert_eq!(select_entry_a8_gfx11("gfx1100", 4992, 2176), (2, 2));
        assert_eq!(select_entry_a8_gfx11("gfx1100", 3456, 2176), (2, 1));
        assert_eq!(select_entry_a8_gfx11("gfx1100", 4992, 1088), (2, 1));
        assert_eq!(select_entry_a8_gfx11("gfx1151", 4992, 2176), (4, 1));
        assert_eq!(select_entry_a8_gfx11("gfx1151", 4048, 2176), (4, 1));
        assert_eq!(select_entry_a8_gfx11("gfx1100", 25552, 2560), (2, 2));
        assert!(!a8_supported("gfx1030") && a8_entries("gfx942").is_empty());
    }

    #[test]
    fn a8_selector_switches_to_nt2r2_from_4096_grouped_rows() {
        for (m_total, m) in [
            (64, 2560),
            (4048, 2176),
            (4096, 12032),
            (7152, 2176),
            (25552, 2560),
        ] {
            let (nt, rf) = select_entry_a8(m_total, m);
            assert!(A8_ENTRIES.contains(&(nt, rf)));
            assert_eq!(m % (64 * rf), 0);
        }
        assert_eq!(select_entry_a8(4048, 2176), (2, 1));
        assert_eq!(select_entry_a8(7152, 2176), (2, 2));
        assert_eq!(select_entry_a8(4096, 2560), (2, 2));
        assert_eq!(select_entry_a8(4096, 1088), (2, 1));
    }

    #[test]
    fn a8_xlds_route_predicate() {
        let ok = |arch, m_total, m| a8_xlds_admits(arch, m_total, m);
        // gate/up (M 2176) and down (M 2560) of the Raon layer, routed launch bounds.
        for (m_total, m) in [(2304, 2176), (4992, 2560), (26496, 2560), (26496, 2176)] {
            assert!(ok("gfx1201", m_total, m), "{m_total} {m}");
        }
        // decode / verify launch bounds (1-16 tokens on the Raon route histogram) stay on the incumbent
        for m_total in [96, 768, 1536, 2112] {
            assert!(!ok("gfx1201", m_total, 2176), "{m_total}");
        }
        // the floor is inclusive and is in grouped rows (m_total)
        assert!(ok("gfx1201", MOE_A8_XLDS_MIN_ROWS, 2176));
        assert!(!ok("gfx1201", MOE_A8_XLDS_MIN_ROWS - 1, 2176));
        assert!(!ok("gfx1201", 0, 2176));
        // 128 weight rows per CTA: an M that is only a multiple of 64 stays on the incumbent
        assert!(!ok("gfx1201", 26496, 2112));
        assert!(!ok("gfx1201", 26496, 64));
        assert!(!ok("gfx1201", 26496, 0));
        // exact gfx1201 only
        for arch in ["gfx1100", "gfx1151", "gfx1200", "gfx942", "gfx1030", ""] {
            assert!(!ok(arch, 26496, 2176), "{arch}");
        }
        assert_eq!(MOE_A8_XLDS_MIN_ROWS, 2304);
    }

    #[test]
    fn a8_xlds_launch_constants_match_the_contract() {
        use hipfire_kernel_abi::families::generic_gemm;
        let abi = generic_gemm::ABIS
            .iter()
            .find(|a| a.id == "generic_gemm.moe_grouped_qt44_a8_sym_xlds_nt4r1w8")
            .expect("xlds contract");
        assert_eq!(abi.exports.len(), 1);
        let e = &abi.exports[0];
        assert_eq!(e.symbol, A8_XLDS_SYMBOL);
        assert_eq!(e.block, [A8_XLDS_BLOCK, 1, 1]);
        assert_eq!(e.dynamic_lds, A8_XLDS_LDS);
        // 2 stages x 64 rows x (136 B qs pitch + 4 B d)
        assert_eq!(A8_XLDS_LDS as usize, 2 * 64 * (136 + 4));
        assert_eq!(abi.explicit_bytes, 72);
        assert!(A8_XLDS_SRC.contains(A8_XLDS_SYMBOL));
        assert!(!A8_XLDS_SRC.contains("hip_loop"));
        // the incumbent module's source must not carry the new entry (separate module, code untouched)
        assert!(!A8_SRC.contains("xlds"));
    }

    /// The M1 selector's arch gate: gfx1100 / gfx1201 always (product default), gfx1151 only inside an owned
    /// scope that substitutes the experts seam, no other arch ever. Outside the scope gfx1151 stays on the
    /// incumbent `nt4r1`.
    #[test]
    fn m1_binds_on_gfx1151_only_inside_the_owned_experts_scope() {
        use crate::arch_caps::ArchCaps;
        use crate::feature_flags::FeatureFlags;
        use std::sync::Arc;
        let caps = |a: &str| ArchCaps::new(a, Arc::new(FeatureFlags::for_test(a)));
        for (arch, outside, inside) in [
            ("gfx1100", true, true),
            ("gfx1201", true, true),
            ("gfx1151", false, true),
            ("gfx1150", false, false),
            ("gfx1152", false, false),
            ("gfx1101", false, false),
            ("gfx1200", false, false),
            ("gfx942", false, false),
        ] {
            assert_eq!(expert_m1::arch_binds(&caps(arch), false), outside, "{arch}");
            assert_eq!(expert_m1::arch_binds(&caps(arch), true), inside, "{arch}");
        }
        // The full decision on the owned scope: attested, the one registered tuple, both K.
        let g = expert_m1::arch_binds(&caps("gfx1151"), true);
        for k in [2304usize, 1280] {
            assert!(
                expert_m1::product_binds(g, true, (2304, k, 128, 8, 1)),
                "K={k}"
            );
            assert!(
                !expert_m1::product_binds(g, false, (2304, k, 128, 8, 1)),
                "unattested K={k}"
            );
            assert!(
                !expert_m1::product_binds(g, true, (2304, k, 4096, 8, 1)),
                "prefill K={k}"
            );
            assert!(
                !expert_m1::product_binds(g, true, (2176, k, 128, 8, 1)),
                "M K={k}"
            );
        }
        assert!(!expert_m1::product_binds(g, true, (2304, 2048, 128, 8, 1)));
        // The incumbent the scope replaces on gfx1151 at the decode shape is nt4r1 (grid 36 x 8, 128 threads).
        assert_eq!(select_entry_a8_gfx11("gfx1151", 128, 2304), (4, 1));
        assert_eq!(
            symbol_a8_gfx11(4, 1),
            Some("moe_grouped_qt44_a8_sym_gfx11_nt4r1")
        );
    }

    #[test]
    fn m1_product_symbols_are_the_plant_zero_entries() {
        assert_eq!(expert_m1::symbol(2304, 0), Some(expert_m1::SYMBOL_GU));
        assert_eq!(expert_m1::symbol(1280, 0), Some(expert_m1::SYMBOL_DOWN));
        // The entries are pasted by `M1_ENTRY(gu, 2304, 0)` / `M1_ENTRY(down, 1280, 0)`.
        assert!(expert_m1::SRC.contains("M1_ENTRY(gu, 2304, 0)"));
        assert!(expert_m1::SRC.contains("M1_ENTRY(down, 1280, 0)"));
        assert!(expert_m1::SRC.contains("void moe_grouped_qt44_a8_sym_m1_##NAME("));
    }
}
