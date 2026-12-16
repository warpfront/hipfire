// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Grouped W3A8 routed-expert GEMM over a symmetric qt49 (`DType::MQ3G256V2`, 104 B per 256 K) expert set:
//! the native 3-bit twin of [`crate::moe_grouped_qt44_iu4`]'s W4A8 path
//! (`kernels/src/moe_grouped_qt49_a8_sym{.gfx11,.gfx12,_m1,_xlds.gfx12}.hip`).
//!
//! Wire format of one K256 group (on disk, `qt49-sym-v1`): `[d0 z0 d1 z1]` f16 LE (8 B, symmetric:
//! `z_h = f16(-4 d_h)`, `d_h >= +0`; a `d_h == 0` half stores all codes 4), then 96 B of codes: code `i` of the
//! 256-group at bit `3 i` of the LSB-first bitstream (8 codes = 3 bytes; half `h` = bytes `8 + 48 h .. +48`).
//! Value `(c3 - 4) * d_h`.
//!
//! In-memory (GPU) layout, "qt49p": the kernels read the wire table after [`repack_planes`], which keeps the 104 B
//! group, its 8 B header and the placement of each half (bytes `8 + 48 h .. +48`) and re-lays only the bits inside a
//! half (see [`repack_planes`]) as a 2-bit plane `L` and a 1-bit plane `H`, so every load is b64-contiguous and
//! a nibble dword expands in about four VALU ops. A wire table fed to a kernel computes garbage; the loader
//! uploads `repack_planes(wire)` and the on-disk bytes never change.
//!
//! Every kernel is the qt44 incumbent with ONLY the global weight load replaced: the codes are expanded in
//! registers to the qt44 nibble codes `c3 + 4` (the emulation artifact's `c44`, same `d`), so each entry's F32
//! output is BITWISE equal to the incumbent's on the emulation table. Same 72-byte kernarg ABI, same grouped
//! output, same `block_i8_128` activation sidecar (`Gpu::ensure_int8_mmq_x`) as
//! [`Gpu::gemm_mq4g256v2_moe_grouped_a8_sym`].
//!
//! The expert tensors and the row stride (`K / 256 * 104`) must be 8-byte aligned (every weight read is a b64 or a
//! b32 at an 8- / 4-aligned address; a 104 B block is 8 mod 16, so no b128 exists).

use crate::dispatch::{Gpu, GpuTensor};
use crate::gemm::moe_expert_table_len;
use crate::moe_grouped_qt44_iu4::{a8_supported, a8_xlds_admits, A8_XLDS_BLOCK, A8_XLDS_LDS};
use hip_bridge::HipResult;
use std::ffi::c_void;

/// Bytes of one K256 qt49 group.
pub const QT49_GROUP_BYTES: usize = 104;

/// Bytes of one K128 half's codes (128 codes x 3 bits) inside a group, at byte `8 + 48 h` of the 104 B group.
const QT49_HALF_BYTES: usize = 48;

/// Eight 3-bit codes (bits 0..23 of `x`, code `i` at bit `3 i`) -> one code per nibble (nibble `i` = code `i`).
#[inline]
fn spread3(x: u32) -> u32 {
    let y = (x & 0x000FFF) | ((x & 0xFFF000) << 4);
    let z = (y & 0x003F_003F) | ((y & 0x0FC0_0FC0) << 2);
    (z & 0x0707_0707) | ((z & 0x3838_3838) << 1)
}

/// Inverse of [`spread3`] (nibbles hold codes `<= 7`).
#[inline]
fn gather3(w: u32) -> u32 {
    let z = (w & 0x0707_0707) | ((w & 0x7070_7070) >> 1);
    let y = (z & 0x003F_003F) | ((z & 0x3F00_3F00) >> 2);
    (y & 0x0000_0FFF) | ((y & 0x0FFF_0000) >> 4)
}

fn rd32(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}

/// Re-lay the 48 B code payload of one K128 half from the wire bit stream into the qt49p planes.
fn repack_half(src: &[u8], dst: &mut [u8]) {
    let mut lo = [0u32; 16];
    let mut hi = [0u32; 16];
    for n in 0..16 {
        let x = src[3 * n] as u32 | (src[3 * n + 1] as u32) << 8 | (src[3 * n + 2] as u32) << 16;
        let w = spread3(x);
        lo[n] = w & 0x3333_3333;
        hi[n] = (w >> 2) & 0x1111_1111;
    }
    for p in 0..8 {
        let l = lo[2 * p] | lo[2 * p + 1] << 2;
        dst[4 * p..4 * p + 4].copy_from_slice(&l.to_le_bytes());
    }
    for r in 0..4 {
        let h = hi[4 * r] | hi[4 * r + 1] << 1 | hi[4 * r + 2] << 2 | hi[4 * r + 3] << 3;
        dst[32 + 4 * r..36 + 4 * r].copy_from_slice(&h.to_le_bytes());
    }
}

/// Inverse of [`repack_half`].
fn unpack_half(src: &[u8], dst: &mut [u8]) {
    for n in 0..16 {
        let w = nibble_codes(src, n);
        let x = gather3(w);
        dst[3 * n..3 * n + 3].copy_from_slice(&x.to_le_bytes()[..3]);
    }
}

/// The eight 3-bit codes `c3` of nibble dword `n` (0..16) of a qt49p half, one per nibble (no +4).
fn nibble_codes(half: &[u8], n: usize) -> u32 {
    let lo = (rd32(half, 4 * (n >> 1)) >> (2 * (n & 1))) & 0x3333_3333;
    let hi = (rd32(half, 32 + 4 * (n >> 2)) >> (n & 3)) & 0x1111_1111;
    lo | hi << 2
}

/// Nibble dword `n` (0..16, elements `8 n .. 8 n + 7` of the half) of a qt49p half (48 B at byte `8 + 48 h` of a
/// repacked group): the qt44 emulation dword (nibble `j` = `c3[8 n + j] + 4`). This is the expansion every qt49
/// kernel performs:
/// `lo = (L[n >> 1] >> 2 (n & 1)) & 0x33333333; hi = ((H[n >> 2] >> (n & 3)) << 2) & 0x44444444;
/// nib = lo + hi + 0x44444444`.
pub fn nibble_dword(half: &[u8], n: usize) -> u32 {
    assert!(half.len() >= QT49_HALF_BYTES && n < 16);
    let lo = (rd32(half, 4 * (n >> 1)) >> (2 * (n & 1))) & 0x3333_3333;
    let hi = ((rd32(half, 32 + 4 * (n >> 2)) >> (n & 3)) << 2) & 0x4444_4444;
    lo + hi + 0x4444_4444
}

/// Repack a qt49 wire table (`qt49-sym-v1`, a whole number of 104 B K256 groups) into the qt49p layout the GPU
/// kernels read; `out` has the same length. The 8 B header and the placement of each half (bytes `8 + 48 f ..
/// +48`) are unchanged; inside a half let nibble dword `n` (0..16) be the qt44 emulation dword of elements
/// `8 n .. 8 n + 7` (nibble `j` = `c3[8 n + j] + 4`). The 48 B hold
/// - bytes `0..32`: `L[p]`, `p` = 0..8, u32 LE: bits `4 j + 2 a .. +2` = `c3[8 (2 p + a) + j] & 3` (a = 0, 1);
/// - bytes `32..48`: `H[r]`, `r` = 0..4, u32 LE: bit `4 j + b` = `c3[8 (4 r + b) + j] >> 2` (b = 0..4).
///
/// Panics when the lengths differ or are not a multiple of 104.
pub fn repack_planes(wire: &[u8], out: &mut [u8]) {
    assert_eq!(wire.len(), out.len(), "repack_planes: length mismatch");
    assert_eq!(
        wire.len() % QT49_GROUP_BYTES,
        0,
        "repack_planes: not whole 104 B groups"
    );
    for (w, o) in wire
        .chunks_exact(QT49_GROUP_BYTES)
        .zip(out.chunks_exact_mut(QT49_GROUP_BYTES))
    {
        o[..8].copy_from_slice(&w[..8]);
        for f in 0..2 {
            let a = 8 + QT49_HALF_BYTES * f;
            repack_half(&w[a..a + QT49_HALF_BYTES], &mut o[a..a + QT49_HALF_BYTES]);
        }
    }
}

/// Inverse of [`repack_planes`] (host reference and tests).
pub fn unpack_planes(packed: &[u8], out: &mut [u8]) {
    assert_eq!(packed.len(), out.len(), "unpack_planes: length mismatch");
    assert_eq!(
        packed.len() % QT49_GROUP_BYTES,
        0,
        "unpack_planes: not whole 104 B groups"
    );
    for (p, o) in packed
        .chunks_exact(QT49_GROUP_BYTES)
        .zip(out.chunks_exact_mut(QT49_GROUP_BYTES))
    {
        o[..8].copy_from_slice(&p[..8]);
        for f in 0..2 {
            let a = 8 + QT49_HALF_BYTES * f;
            unpack_half(&p[a..a + QT49_HALF_BYTES], &mut o[a..a + QT49_HALF_BYTES]);
        }
    }
}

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
/// on exact gfx1100, gfx1201 and gfx1151 ([`arch_binds`](expert_m1_qt49::arch_binds): on gfx1151 as well outside
/// an owned-decode scope, i.e. on the eager product decode, unlike the qt44 twin, whose gfx1151 bind stays
/// owned-scope only) when the load attested `experts_symmetric` (`Gpu::note_experts_symmetric`, the qt44
/// predicate's `product_binds`), for the one registered tuple
/// `(M, K, m_total, x_src_rows, x_row_div) = (2304, 2304, 128, 8, 1)`; K = 1280 (down) never binds (down stays
/// qt44). Every other launch runs the grouped `(nt, rf)` entry.
pub mod expert_m1_qt49 {
    use std::sync::atomic::{AtomicU64, Ordering};

    pub const SRC: &str = include_str!("../../../kernels/src/moe_grouped_qt49_a8_sym_m1.hip");
    pub const MODULE: &str = super::EXPERT_M1_QT49_MODULE;
    /// Product symbol of the gate/up (K = 2304) entry.
    pub const SYMBOL_GU: &str = "moe_grouped_qt49_a8_sym_m1_gu";

    /// Symbol of the gate/up entry; `plant` 0 is the product twin, 1..=10 the planted defects of the kernel header
    /// (1..=7 the qt44 twin's, 8 the H-plane per-dword shift lost, 9 lost +4, 10 lanes 4..7 read half 0; never
    /// launched by the product selector).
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

    /// Arch gate of the selector: exact gfx1100, gfx1201 and gfx1151, inside an owned scope as outside it. gfx1151
    /// differs from the qt44 twin ([`crate::moe_grouped_qt44_iu4`]'s `expert_m1::arch_binds`, owned scope only):
    /// the eager product decode there launches the one-row twin for qt49 gate/up instead of the grouped gfx11
    /// `nt4r1` entry (which expands the 3-bit codes over 16x padded rows). Every other arch: never.
    pub(crate) fn arch_binds(caps: &crate::arch_caps::ArchCaps) -> bool {
        caps.is_gfx1100() || caps.is_gfx1201() || caps.is_gfx1151()
    }

    /// Whether the selector binds the twin: [`arch_binds`] passed (`exact_arch`), the load attested
    /// `experts_symmetric` (`attested`), the gate/up tuple, and the qt44 test hook not forcing M1 off.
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
    /// `expert_weight_ptrs` points at qt49p tensors ([`repack_planes`] of the wire) of `m` rows x `k / 256 * 104`
    /// bytes, 8-byte aligned (a wire table computes garbage); each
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
            expert_m1_qt49::arch_binds(&self.arch_caps),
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
    use crate::moe_grouped_qt44_iu4::expert_m1 as qt44_m1;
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

    /// The qt49 selector has its own arch gate (exact gfx1100 / gfx1201 / gfx1151, owned scope or not); the qt44
    /// twin's gfx1151 bind stays owned-scope only.
    #[test]
    fn m1_qt49_binds_on_exact_gfx1100_gfx1201_gfx1151_with_or_without_an_owned_scope() {
        use crate::arch_caps::ArchCaps;
        use crate::feature_flags::FeatureFlags;
        use std::sync::Arc;
        let caps = |a: &str| ArchCaps::new(a, Arc::new(FeatureFlags::for_test(a)));
        let gu = (2304, 2304, 128, 8, 1);
        for (arch, qt49, qt44_outside, qt44_inside) in [
            ("gfx1100", true, true, true),
            ("gfx1201", true, true, true),
            ("gfx1151", true, false, true),
            ("gfx1150", false, false, false),
            ("gfx1200", false, false, false),
            ("gfx942", false, false, false),
        ] {
            let c = caps(arch);
            let g = expert_m1_qt49::arch_binds(&c);
            assert_eq!(g, qt49, "{arch}");
            assert_eq!(expert_m1_qt49::binds(g, true, gu), qt49, "{arch}");
            // the qt44 gate is unchanged
            assert_eq!(
                qt44_m1::arch_binds(&c, false),
                qt44_outside,
                "{arch} outside"
            );
            assert_eq!(qt44_m1::arch_binds(&c, true), qt44_inside, "{arch} inside");
        }
        assert!(!expert_m1_qt49::binds(false, true, gu), "arch gate");
        let g = expert_m1_qt49::arch_binds(&caps("gfx1151"));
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

    // ---- qt49p repack (host oracles; the GPU oracle is `tests/moe_grouped_qt49_a8_hw.rs`) ----

    /// xorshift64* stream (no external RNG in this crate's tests).
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        fn code(&mut self) -> u8 {
            (self.next() >> 33) as u8 & 7
        }
    }

    /// Slow reference: the 128 codes of one half as the wire's LSB-first 3-bit stream (48 bytes).
    fn wire_half(codes: &[u8; 128]) -> [u8; 48] {
        let mut b = [0u8; 48];
        for (e, &c) in codes.iter().enumerate() {
            for k in 0..3 {
                if c >> k & 1 == 1 {
                    let bit = 3 * e + k;
                    b[bit / 8] |= 1 << (bit % 8);
                }
            }
        }
        b
    }

    /// Slow reference: code `e` of a wire half.
    fn wire_code(b: &[u8], e: usize) -> u8 {
        (0..3)
            .map(|k| (b[(3 * e + k) / 8] >> ((3 * e + k) % 8) & 1) << k)
            .sum()
    }

    /// Slow reference: the qt44 emulation nibble dword `n` of a half (nibble j = c3[8 n + j] + 4).
    fn emu_dword(codes: &[u8; 128], n: usize) -> u32 {
        (0..8).fold(0u32, |a, j| a | ((codes[8 * n + j] as u32 + 4) << (4 * j)))
    }

    /// A wire group from 256 codes and a header.
    fn wire_group(hdr: [u8; 8], c: &[u8; 256]) -> Vec<u8> {
        let mut g = hdr.to_vec();
        for f in 0..2 {
            let half: &[u8; 128] = c[128 * f..128 * f + 128].try_into().unwrap();
            g.extend_from_slice(&wire_half(half));
        }
        assert_eq!(g.len(), QT49_GROUP_BYTES);
        g
    }

    fn edge_groups() -> Vec<[u8; 256]> {
        let mut v = vec![[0u8; 256], [7u8; 256], [4u8; 256], [3u8; 256]];
        let mut alt = [0u8; 256];
        for (i, c) in alt.iter_mut().enumerate() {
            *c = if i % 2 == 0 { 7 } else { 0 };
        }
        v.push(alt);
        let mut ramp = [0u8; 256];
        for (i, c) in ramp.iter_mut().enumerate() {
            *c = (i % 8) as u8;
        }
        v.push(ramp);
        for p in [0usize, 7, 8, 127, 128, 129, 255] {
            for val in [1u8, 4, 7] {
                let mut one = [0u8; 256];
                one[p] = val;
                v.push(one);
            }
        }
        v
    }

    fn half_codes(c: &[u8; 256], f: usize) -> [u8; 128] {
        c[128 * f..128 * f + 128].try_into().unwrap()
    }

    #[test]
    fn repack_unpack_roundtrip_random_and_edge_groups() {
        let mut rng = Rng(0x1234_5678_9ABC_DEF1);
        let mut groups = edge_groups();
        for _ in 0..512 {
            let mut c = [0u8; 256];
            c.iter_mut().for_each(|x| *x = rng.code());
            groups.push(c);
        }
        let mut wire = Vec::new();
        for (i, c) in groups.iter().enumerate() {
            let mut hdr = [0u8; 8];
            hdr.iter_mut()
                .enumerate()
                .for_each(|(k, b)| *b = (rng.next() >> 40) as u8 ^ (i + k) as u8);
            wire.extend_from_slice(&wire_group(hdr, c));
        }
        let mut packed = vec![0u8; wire.len()];
        repack_planes(&wire, &mut packed);
        assert_ne!(packed, wire, "the repack moves bits");
        for (w, p) in wire.chunks(104).zip(packed.chunks(104)) {
            assert_eq!(&w[..8], &p[..8], "header bytes are copied");
        }
        let mut back = vec![0u8; wire.len()];
        unpack_planes(&packed, &mut back);
        assert_eq!(back, wire);
        // and the other way: unpack(random) then repack is the identity on every byte of a plane image
        let mut rnd = vec![0u8; 104 * 64];
        rnd.iter_mut().for_each(|b| *b = (rng.next() >> 24) as u8);
        let mut w2 = vec![0u8; rnd.len()];
        unpack_planes(&rnd, &mut w2);
        let mut p2 = vec![0u8; rnd.len()];
        repack_planes(&w2, &mut p2);
        assert_eq!(
            p2, rnd,
            "every 48 B plane image is a valid qt49p half (the transform is a bijection)"
        );
    }

    /// The layout table of the note, bit by bit against the slow wire reader.
    #[test]
    fn repack_layout_is_the_documented_plane_split() {
        let mut rng = Rng(0xDEAD_BEEF_0BAD_F00D);
        for _ in 0..64 {
            let mut c = [0u8; 128];
            c.iter_mut().for_each(|x| *x = rng.code());
            let wire = wire_half(&c);
            let mut packed = [0u8; 48];
            repack_half(&wire, &mut packed);
            for n in 0..16 {
                for j in 0..8 {
                    let code = wire_code(&wire, 8 * n + j);
                    assert_eq!(code, c[8 * n + j]);
                    let p = n >> 1;
                    let a = n & 1;
                    let l = rd32(&packed, 4 * p);
                    assert_eq!(
                        (l >> (4 * j + 2 * a)) & 3,
                        (code & 3) as u32,
                        "L n={n} j={j}"
                    );
                    let r = n >> 2;
                    let b = n & 3;
                    let h = rd32(&packed, 32 + 4 * r);
                    assert_eq!((h >> (4 * j + b)) & 1, (code >> 2) as u32, "H n={n} j={j}");
                }
            }
        }
    }

    /// For every nibble dword n, the §1 expansion of the repacked half equals the qt44 emulation dword
    /// (c3 + 4), exhaustively over the 8 code values at every (n, j) position against a random background.
    #[test]
    fn expansion_equals_the_qt44_emulation_dword_exhaustively() {
        let mut rng = Rng(0x0F0F_1234_ABCD_9876);
        for n in 0..16 {
            for j in 0..8 {
                for v in 0..8u8 {
                    let mut c = [0u8; 128];
                    c.iter_mut().for_each(|x| *x = rng.code());
                    c[8 * n + j] = v;
                    let mut packed = [0u8; 48];
                    repack_half(&wire_half(&c), &mut packed);
                    for m in 0..16 {
                        let got = nibble_dword(&packed, m);
                        assert_eq!(got, emu_dword(&c, m), "n={m} (probe n={n} j={j} v={v})");
                    }
                }
            }
        }
        // constant halves too: all 3-bit codes 0..7 in every position
        for v in 0..8u8 {
            let c = [v; 128];
            let mut packed = [0u8; 48];
            repack_half(&wire_half(&c), &mut packed);
            for m in 0..16 {
                assert_eq!(nibble_dword(&packed, m), u32::from(v + 4) * 0x1111_1111);
            }
        }
        // whole-table entry point: group halves f = 0, 1 are placed at 8 + 48 f
        let mut c = [0u8; 256];
        c.iter_mut().for_each(|x| *x = rng.code());
        let wire = wire_group([1, 2, 3, 4, 5, 6, 7, 8], &c);
        let mut packed = vec![0u8; 104];
        repack_planes(&wire, &mut packed);
        for f in 0..2 {
            let codes = half_codes(&c, f);
            for n in 0..16 {
                assert_eq!(
                    nibble_dword(&packed[8 + 48 * f..], n),
                    emu_dword(&codes, n),
                    "half {f} n {n}"
                );
            }
        }
    }

    #[test]
    #[should_panic(expected = "whole 104 B groups")]
    fn repack_refuses_a_partial_group() {
        let wire = vec![0u8; 100];
        let mut out = vec![0u8; 100];
        repack_planes(&wire, &mut out);
    }
}
