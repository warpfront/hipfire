// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Inkling-2 verify-window attention (`window_attn8`, gfx1201, gfx1100,
//! gfx1151): the N-row causal decode attention of one visit as two ordered
//! dispatches (`WINDOW-TAPE-DESIGN.md` §6, `WINDOW-TAPE-VERDICT.md` B1).
//!
//! * Partial8, grid `(split_cap, 8, N)`: the singleton device-position FA2
//!   partial ([`crate::inkling2_attention`]) per row, reading key `t < P` from
//!   the live ring slot `t % ring` and `P <= t <= p_i` from the staged rows.
//! * Merge_store8, grid `(24, N)`: the incumbent merge over `s_i` splits and,
//!   in the CTAs with `hq % 3 == 0`, the live store of row `i`'s staged K/V
//!   to slot `p_i % ring`.
//!
//! `pos [N]` u32 (`P + i`) is a device buffer. The kernels live in separate
//! modules and symbols (`kernels/src/inkling2_attn_fa2_window.*.hip`); the
//! incumbent `inkling2_attn_fa2_*` code objects are untouched.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};

use crate::dispatch::{Gpu, GpuTensor, ReplayLaunchBindings};
use crate::inkling2_attention::{
    inkling2_attn_fa2_splits, INKLING2_ATTN_HEADS, INKLING2_ATTN_HEAD_DIM, INKLING2_ATTN_KV_HEADS,
    INKLING2_ATTN_MAX_SPLITS, INKLING2_Q8_HEAD_BYTES, INKLING2_Q8_ROW_BYTES,
};
use hip_bridge::{HipError, HipResult};

const SRC_GFX12: &str = include_str!("../../../kernels/src/inkling2_attn_fa2_window.gfx1201.hip");
const SRC_GFX12_Q8: &str = concat!(
    "#define INK_KV_Q8 1\n",
    include_str!("../../../kernels/src/inkling2_attn_fa2_window.gfx1201.hip")
);
const SRC_GFX11: &str = include_str!("../../../kernels/src/inkling2_attn_fa2_window.gfx11.hip");
const SRC_GFX11_Q8: &str = concat!(
    "#define INK_KV_Q8 1\n",
    include_str!("../../../kernels/src/inkling2_attn_fa2_window.gfx11.hip")
);

struct WinTarget {
    module: &'static str,
    src: &'static str,
    partial: &'static str,
    merge: &'static str,
}

const WIN_GFX12: WinTarget = WinTarget {
    module: "inkling2_window_attn8_gfx1201",
    src: SRC_GFX12,
    partial: "inkling2_win_attn8_partial_gfx1201",
    merge: "inkling2_win_attn8_merge_store_gfx1201",
};
const WIN_GFX12_Q8: WinTarget = WinTarget {
    module: "inkling2_window_attn8_gfx1201_q8",
    src: SRC_GFX12_Q8,
    partial: "inkling2_win_attn8_partial_gfx1201_q8",
    merge: "inkling2_win_attn8_merge_store_gfx1201_q8",
};
const WIN_GFX11: WinTarget = WinTarget {
    module: "inkling2_window_attn8_gfx11",
    src: SRC_GFX11,
    partial: "inkling2_win_attn8_partial_gfx11",
    merge: "inkling2_win_attn8_merge_store_gfx11",
};
const WIN_GFX11_Q8: WinTarget = WinTarget {
    module: "inkling2_window_attn8_gfx11_q8",
    src: SRC_GFX11_Q8,
    partial: "inkling2_win_attn8_partial_gfx11_q8",
    merge: "inkling2_win_attn8_merge_store_gfx11_q8",
};

/// Test-only fault seam (VERDICT B5): a bit set in [`WINDOW_ATTN8_FAULT`]
/// plants one mechanism-level fault in the next `window_attn8` launches. Zero
/// (the only value any product path sets) is the exact kernel.
pub const WINDOW_FAULT_LIVE_READ_FROM_P: u32 = 1;
/// Stage read for `t < P`.
pub const WINDOW_FAULT_STAGE_READ_BELOW_P: u32 = 2;
/// Merge loops to the padded `split_cap` instead of `s_i`.
pub const WINDOW_FAULT_MERGE_PADDED: u32 = 8;
/// The live KV store runs before the partial dispatch.
pub const WINDOW_FAULT_STORE_BEFORE_PARTIAL: u32 = 16;

#[doc(hidden)]
pub static WINDOW_ATTN8_FAULT: AtomicU32 = AtomicU32::new(0);

const WINDOW_SPLIT_BREAKS: [usize; 10] = [128, 129, 192, 193, 2048, 2049, 4096, 4097, 8192, 8193];

/// Key-count cuts of the window's end buckets (inclusive upper bounds), the
/// decode tape's (`decode_step.rs` `BUCKET_CUTS`).
const WINDOW_BUCKET_CUTS: [usize; 5] = [128, 192, 2048, 4096, 8192];

/// Grid capacity of one visit's partial: the max of `splits(min(c, ring))`
/// over every key count `c` any row of a window of `n` rows can have inside
/// the end bucket `[lo, hi]` of `e = p + n` (cuts [`WINDOW_BUCKET_CUTS`]
/// clipped to `max_seq`, saturated `lo - (n - 1)`). `long` is the card's
/// [`crate::inkling2_attention::inkling2_attn_fa2_long_splits`]. Full visits
/// drop 16 -> 8 splits past 4096 keys, so `splits(hi)` alone is not a cap.
pub fn inkling2_window_split_cap(
    p: usize,
    n: usize,
    ring: usize,
    long: usize,
    max_seq: usize,
) -> usize {
    let e = p + n;
    let mut cuts: Vec<usize> = WINDOW_BUCKET_CUTS.iter().map(|&c| c.min(max_seq)).collect();
    cuts.push(max_seq.max(e));
    cuts.sort_unstable();
    cuts.dedup();
    let mut lo = 1usize;
    let mut bucket = (1, max_seq.max(e));
    for hi in cuts {
        if hi < lo {
            continue;
        }
        if e <= hi {
            bucket = (lo, hi);
            break;
        }
        lo = hi + 1;
    }
    let (lo, hi) = bucket;
    let a = lo.saturating_sub(n.saturating_sub(1)).max(1);
    let f = |c: usize| inkling2_attn_fa2_splits(c.min(ring), long);
    let mut cap = f(a).max(f(hi));
    for x in WINDOW_SPLIT_BREAKS.iter().copied().chain([ring]) {
        if x >= a && x <= hi {
            cap = cap.max(f(x));
        }
    }
    cap
}

/// Operands of [`Gpu::inkling2_window_attn8`].
pub struct WindowAttnArgs<'a> {
    /// `[rows, 24, 128]` F32 (clipped, scaled).
    pub q: &'a GpuTensor,
    /// `[rows, 24, n_rel]` F32 (clipped).
    pub rel: &'a GpuTensor,
    /// `[n_rel, n_extent]` F32.
    pub table: &'a GpuTensor,
    /// `[rows, 24]` F32.
    pub sink: &'a GpuTensor,
    /// `[rows]` u32: `P + i` (`pos[0]` is `P`).
    pub pos: &'a GpuTensor,
    /// Live ring planes: eight F16 `[ring, 128]` head planes each, or ONE Q8
    /// plane `[ring][1088 B]`.
    pub k_cache: &'a [GpuTensor],
    pub v_cache: &'a [GpuTensor],
    /// Staged K/V: F16 `[8, rows, 128]`, or Q8 `[rows][1088 B]`.
    pub stage_k: &'a GpuTensor,
    pub stage_v: &'a GpuTensor,
    /// Caller scratch: `rows * split_cap * 24` / `rows * split_cap * 24 * 128`
    /// F32.
    pub lse: &'a GpuTensor,
    pub oacc: &'a GpuTensor,
    /// `[rows, 24, 128]` F32.
    pub out: &'a GpuTensor,
    pub ring: usize,
    pub rows: usize,
    /// Grid capacity ([`inkling2_window_split_cap`]); every row's `s_i` must
    /// not exceed it.
    pub split_cap: usize,
    pub n_rel: usize,
    pub n_extent: usize,
    pub q8: bool,
}

impl Gpu {
    /// `window_attn8`: Partial8 then Merge_store8 ([`WindowAttnArgs`]). Row
    /// `i` is bitwise the singleton FA2 decode attention of position `P + i`
    /// over the ring after rows `0..=i` were committed, and the staged K/V of
    /// every row is committed to its ring slot. Fails closed off gfx1201,
    /// gfx1100 and gfx1151.
    pub fn inkling2_window_attn8(&mut self, a: &WindowAttnArgs<'_>) -> HipResult<()> {
        self.bind_thread()?;
        let bad = |m: String| Err(HipError::new(0, &format!("inkling2_window_attn8: {m}")));
        let (h, kvh, d) = (
            INKLING2_ATTN_HEADS,
            INKLING2_ATTN_KV_HEADS,
            INKLING2_ATTN_HEAD_DIM,
        );
        let gfx12 = self.arch_caps.is_gfx1201();
        if !gfx12 && !(self.arch_caps.is_gfx1100() || self.arch_caps.is_gfx1151()) {
            return bad(format!(
                "gfx1201, gfx1100 and gfx1151 only, not {}",
                self.arch
            ));
        }
        let t = match (gfx12, a.q8) {
            (true, false) => &WIN_GFX12,
            (true, true) => &WIN_GFX12_Q8,
            (false, false) => &WIN_GFX11,
            (false, true) => &WIN_GFX11_Q8,
        };
        let (rows, ring, cap) = (a.rows, a.ring, a.split_cap);
        if rows == 0 || rows > 8 || ring < rows || ring > i32::MAX as usize {
            return bad(format!(
                "rows {rows}, ring {ring} (need 1..=8 rows, ring >= rows)"
            ));
        }
        if cap == 0 || cap > INKLING2_ATTN_MAX_SPLITS {
            return bad(format!("split_cap {cap}"));
        }
        if a.n_rel == 0 || a.n_extent == 0 {
            return bad(format!("n_rel {}, n_extent {}", a.n_rel, a.n_extent));
        }
        let planes_ok = if a.q8 {
            a.k_cache.len() == 1 && a.v_cache.len() == 1
        } else {
            a.k_cache.len() == kvh && a.v_cache.len() == kvh
        };
        if !planes_ok {
            return bad("plane count".into());
        }
        let plane_bytes = if a.q8 {
            ring * INKLING2_Q8_ROW_BYTES
        } else {
            ring * d * 2
        };
        let stage_bytes = if a.q8 {
            rows * INKLING2_Q8_ROW_BYTES
        } else {
            kvh * rows * d * 2
        };
        let f32_len = |t: &GpuTensor| t.buf.size() / 4;
        if f32_len(a.q) < rows * h * d
            || f32_len(a.out) < rows * h * d
            || f32_len(a.rel) < rows * h * a.n_rel
            || f32_len(a.table) < a.n_rel * a.n_extent
            || f32_len(a.sink) < rows * h
            || a.pos.buf.size() < rows * 4
            || f32_len(a.lse) < rows * cap * h
            || f32_len(a.oacc) < rows * cap * h * d
            || a.stage_k.buf.size() < stage_bytes
            || a.stage_v.buf.size() < stage_bytes
            || a.k_cache
                .iter()
                .chain(a.v_cache)
                .any(|p| p.buf.size() < plane_bytes)
        {
            return bad("operand too small".into());
        }
        self.ensure_kernel(t.module, t.src, t.partial)?;
        self.ensure_kernel(t.module, t.src, t.merge)?;

        let fault = WINDOW_ATTN8_FAULT.load(Ordering::Relaxed);
        let p = |t: &GpuTensor| t.buf.as_ptr() as *const c_void;
        let planes = |set: &[GpuTensor]| -> [*const c_void; 8] {
            std::array::from_fn(|i| {
                if a.q8 {
                    let base = p(&set[0]) as *const u8;
                    unsafe { base.add(i * INKLING2_Q8_HEAD_BYTES) as *const c_void }
                } else {
                    p(&set[i])
                }
            })
        };
        let (kp, vp) = (planes(a.k_cache), planes(a.v_cache));
        let isd = 1.0f32 / (d as f32).sqrt();

        let merge = |this: &mut Gpu, mode: i32| -> HipResult<()> {
            let mut m = hip_bridge::KernargBlob::new();
            m.push_ptr(p(a.lse));
            m.push_ptr(p(a.oacc));
            m.push_ptr(p(a.out));
            for x in kp.iter().chain(vp.iter()) {
                m.push_ptr(*x);
            }
            m.push_ptr(p(a.stage_k));
            m.push_ptr(p(a.stage_v));
            m.push_ptr(p(a.pos));
            m.push_i32(ring as i32);
            m.push_i32(cap as i32);
            m.push_i32(rows as i32);
            m.push_i32(mode);
            m.push_i32(fault as i32);
            m.pad_to(16);
            this.launch_blob_recorded(
                t.merge,
                [h as u32, rows as u32, 1],
                [d as u32, 1, 1],
                0,
                m.as_mut_slice(),
                ReplayLaunchBindings::NONE,
            )
        };

        let store_first = fault & WINDOW_FAULT_STORE_BEFORE_PARTIAL != 0;
        if store_first {
            merge(self, 1)?;
        }
        let mut b = hip_bridge::KernargBlob::new();
        b.push_ptr(p(a.q));
        for x in kp.iter().chain(vp.iter()) {
            b.push_ptr(*x);
        }
        b.push_ptr(p(a.stage_k));
        b.push_ptr(p(a.stage_v));
        b.push_ptr(p(a.rel));
        b.push_ptr(p(a.table));
        b.push_ptr(p(a.sink));
        b.push_ptr(p(a.pos));
        b.push_ptr(p(a.lse));
        b.push_ptr(p(a.oacc));
        b.push_i32(ring as i32);
        b.push_i32(cap as i32);
        b.push_i32(rows as i32);
        b.push_i32(a.n_rel as i32);
        b.push_i32(a.n_extent as i32);
        b.push_f32(isd);
        b.push_i32(fault as i32);
        b.pad_to(16);
        self.launch_blob_recorded(
            t.partial,
            [cap as u32, kvh as u32, rows as u32],
            [128, 1, 1],
            0,
            b.as_mut_slice(),
            ReplayLaunchBindings::NONE,
        )?;
        merge(self, if store_first { 2 } else { 3 })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every row's split count fits the cap, and the cap is the exact max of
    /// the splits the bucket can need (not `splits(hi)`).
    #[test]
    fn split_cap_covers_every_row_and_drops_after_4096() {
        for &(long, max_seq, ring) in &[
            (8usize, 32768usize, 32768usize),
            (32, 32768, 32768),
            (8, 32768, 1024),
            (8, 8192, 8192),
        ] {
            for n in 1..=8usize {
                for p in 0..(max_seq.min(9000) + 40) {
                    if p + n > max_seq {
                        break;
                    }
                    let cap = inkling2_window_split_cap(p, n, ring, long, max_seq);
                    for i in 0..n {
                        let s = inkling2_attn_fa2_splits((p + i + 1).min(ring), long);
                        assert!(s <= cap, "p {p} n {n} ring {ring} row {i}: {s} > {cap}");
                    }
                }
            }
        }
        // The 16 -> 8 drop: P=4094, N=8 reaches 4101 keys; the first rows need 16.
        assert_eq!(inkling2_window_split_cap(4094, 8, 32768, 8, 32768), 16);
        assert_eq!(inkling2_window_split_cap(4090, 8, 32768, 8, 32768), 16);
        // End bucket 4097..8192 at P=4200: the saturated `lo - (n - 1)` puts
        // 4090 keys in the range, so the cap is 16 (conservative by design).
        assert_eq!(inkling2_window_split_cap(4200, 8, 32768, 8, 32768), 16);
    }
}
