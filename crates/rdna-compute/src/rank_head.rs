// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! DFlash2 ranked draft head launches (exact gfx1201, MQ6G256V2 head at hidden 2048).
//!
//! The kernels (`kernels/src/dflash2_rank_head.hip`, header) turn the approximate logits of an
//! MQ2 copy of the target head into the per-row top-K the DFlash2 candidate selector consumes:
//! the exact top-[`RANK_HEAD_CANDIDATES`] set of the approximate row, the exact MQ6 logit of
//! each candidate (bit-identical to the dense `gemm_mq6g256v2_f32_rows_split_*` logit of that
//! token), then the top-K of the candidates by (value desc, token asc) with
//! `topk_values_regrid_f32`'s tie contract (`top_idx[b*K] = -1` marks a row for the caller's
//! dense fallback). The orchestration (rotation, MQ2 GEMV, scratch) is the caller's.

use crate::dispatch::{Gpu, GpuTensor};
use hip_bridge::{HipResult, KernargBlob};
use std::ffi::c_void;

/// Kernel source of the ranked draft head.
pub const RANK_HEAD_SRC: &str = include_str!("../../../kernels/src/dflash2_rank_head.hip");
/// Compiled-module key of [`RANK_HEAD_SRC`].
pub const RANK_HEAD_MODULE: &str = "dflash2_rank_head";
/// The kernels of [`RANK_HEAD_SRC`].
pub const RANK_HEAD_SYMBOLS: [&str; 5] = [
    "rank_head_select_pass",
    "rank_head_select_collect",
    "rank_head_rescore_mq6g256v2_k2048",
    "rank_head_topk_merge_f32",
    "rank_head_project_mq2g256v2_k2048_wmma_gfx12",
];
/// Candidates per row: the size of the approximate top set that is rescored exactly.
pub const RANK_HEAD_CANDIDATES: usize = 4096;
/// Row slices of the selection kernels (blocks per row).
pub const RANK_HEAD_SLICES: usize = 32;
/// Hidden width of the rescore kernel (the Qwen4-35B-A3B head).
pub const RANK_HEAD_HIDDEN: usize = 2048;
/// Selection scratch words per row (state words and three 2048-bin histograms).
pub const RANK_HEAD_ROW_WORDS: usize = 8 + 3 * 2048;
const BLOCK: u32 = 256;
const MERGE_BLOCK: u32 = 256;

impl Gpu {
    /// Whether the ranked draft head's kernels run on this device: exact gfx1201 (the only arch
    /// whose dense head bytes the rescore was checked against) and no open Redline recording.
    pub fn rank_head_enabled(&self) -> bool {
        self.arch_caps.is_gfx1201() && !self.replay.is_recording()
    }

    /// The ranking projection of the ranked head: `approx` (`[rows, vocab]` F32) receives the
    /// MQ2 projection of the FWHT-rotated `rows` rows of `rotation` (`[rows, width]` F32) through
    /// the MQ2 copy `rank_copy` of the head. For `width == 2048` and `1..=16` rows on gfx1201,
    /// this runs the coalesced-LDS K-split WMMA kernel directly on F32 `rotation` (overwrite-only:
    /// no pre-zero pass, no F32->F16 conversion launch); other shapes fall back to the generic
    /// WMMA residual GEMM.
    pub fn rank_head_project(
        &mut self,
        rank_copy: &GpuTensor,
        rotation: &GpuTensor,
        approx: &GpuTensor,
        vocab: usize,
        width: usize,
        rows: usize,
    ) -> HipResult<()> {
        if width == RANK_HEAD_HIDDEN && (1..=16).contains(&rows) {
            const SYM: &str = "rank_head_project_mq2g256v2_k2048_wmma_gfx12";
            self.bind_thread()?;
            self.ensure_kernel(RANK_HEAD_MODULE, RANK_HEAD_SRC, SYM)?;
            let ap = rank_copy.buf.as_ptr();
            let xp = rotation.buf.as_ptr();
            let yp = approx.buf.as_ptr();
            let vm = vocab as i32;
            let nr = rows as i32;
            let mut params: Vec<*mut c_void> = vec![
                &ap as *const _ as *mut c_void,
                &xp as *const _ as *mut c_void,
                &yp as *const _ as *mut c_void,
                &vm as *const _ as *mut c_void,
                &nr as *const _ as *mut c_void,
            ];
            return self.launch_maybe_blob(
                SYM,
                [vocab.div_ceil(128) as u32, 1, 1],
                [256, 1, 1],
                0,
                &mut params,
                || {
                    let mut b = KernargBlob::new();
                    b.push_ptr(ap);
                    b.push_ptr(xp);
                    b.push_ptr(yp);
                    b.push_i32(vm);
                    b.push_i32(nr);
                    b
                },
            );
        }
        self.zero_f32(approx)?;
        self.gemm_mq2g256v2_residual_wmma_gfx12(rank_copy, rotation, approx, vocab, width, rows)
    }

    /// The exact top-[`RANK_HEAD_CANDIDATES`] token ids of each of `rows` rows of `logits`
    /// (`[rows, vocab]` F32) into `cand` (`[rows, RANK_HEAD_CANDIDATES]` i32 storage), as a set:
    /// every id whose logit is above the N-th largest, then the lowest ids among those equal to
    /// it. The order of the ids within a row is unspecified. `scratch` is
    /// `rows * RANK_HEAD_ROW_WORDS` words of F32-typed storage this call zeroes first.
    pub fn rank_head_select(
        &mut self,
        logits: &GpuTensor,
        scratch: &GpuTensor,
        cand: &GpuTensor,
        vocab: usize,
        rows: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let n = RANK_HEAD_CANDIDATES;
        if rows == 0
            || vocab < n
            || logits.numel() < rows * vocab
            || scratch.numel() < rows * RANK_HEAD_ROW_WORDS
            || cand.numel() < rows * n
        {
            return Err(hip_bridge::HipError::new(1, "rank_head_select shape"));
        }
        self.zero_f32(&scratch.sub_offset(0, rows * RANK_HEAD_ROW_WORDS))?;
        self.ensure_kernel(RANK_HEAD_MODULE, RANK_HEAD_SRC, "rank_head_select_pass")?;
        self.ensure_kernel(RANK_HEAD_MODULE, RANK_HEAD_SRC, "rank_head_select_collect")?;
        let lp = logits.buf.as_ptr();
        let sp = scratch.buf.as_ptr();
        let cp = cand.buf.as_ptr();
        let vs = vocab as i32;
        let no = n as i32;
        let grid = [RANK_HEAD_SLICES as u32, rows as u32, 1];
        for pass in 0..3i32 {
            let mut params: Vec<*mut c_void> = vec![
                &lp as *const _ as *mut c_void,
                &sp as *const _ as *mut c_void,
                &vs as *const _ as *mut c_void,
                &no as *const _ as *mut c_void,
                &pass as *const _ as *mut c_void,
            ];
            self.launch_maybe_blob(
                "rank_head_select_pass",
                grid,
                [BLOCK, 1, 1],
                0,
                &mut params,
                || {
                    let mut b = KernargBlob::new();
                    b.push_ptr(lp);
                    b.push_ptr(sp);
                    b.push_i32(vs);
                    b.push_i32(no);
                    b.push_i32(pass);
                    b
                },
            )?;
        }
        let mut params: Vec<*mut c_void> = vec![
            &lp as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &cp as *const _ as *mut c_void,
            &vs as *const _ as *mut c_void,
            &no as *const _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            "rank_head_select_collect",
            grid,
            [BLOCK, 1, 1],
            0,
            &mut params,
            || {
                let mut b = KernargBlob::new();
                b.push_ptr(lp);
                b.push_ptr(sp);
                b.push_ptr(cp);
                b.push_i32(vs);
                b.push_i32(no);
                b
            },
        )
    }

    /// The exact logit of every candidate of `cand` (`[rows, RANK_HEAD_CANDIDATES]`) against the
    /// MQ6G256V2 head `head` (`vocab` rows of 8 x 200 bytes), for the FWHT-rotated rows `x`
    /// (`[rows, 2048]` F32), into `exact` (same shape as `cand`, F32).
    pub fn rank_head_rescore(
        &mut self,
        head: &GpuTensor,
        x: &GpuTensor,
        cand: &GpuTensor,
        exact: &GpuTensor,
        rows: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let n = RANK_HEAD_CANDIDATES;
        if rows == 0
            || x.numel() < rows * RANK_HEAD_HIDDEN
            || cand.numel() < rows * n
            || exact.numel() < rows * n
        {
            return Err(hip_bridge::HipError::new(1, "rank_head_rescore shape"));
        }
        self.ensure_kernel(
            RANK_HEAD_MODULE,
            RANK_HEAD_SRC,
            "rank_head_rescore_mq6g256v2_k2048",
        )?;
        let hp = head.buf.as_ptr();
        let xp = x.buf.as_ptr();
        let cp = cand.buf.as_ptr();
        let ep = exact.buf.as_ptr();
        let no = n as i32;
        let mut params: Vec<*mut c_void> = vec![
            &hp as *const _ as *mut c_void,
            &xp as *const _ as *mut c_void,
            &cp as *const _ as *mut c_void,
            &ep as *const _ as *mut c_void,
            &no as *const _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            "rank_head_rescore_mq6g256v2_k2048",
            [(n / 8) as u32, rows as u32, 1],
            [BLOCK, 1, 1],
            0,
            &mut params,
            || {
                let mut b = KernargBlob::new();
                b.push_ptr(hp);
                b.push_ptr(xp);
                b.push_ptr(cp);
                b.push_ptr(ep);
                b.push_i32(no);
                b
            },
        )
    }

    /// The top-`k` (`1..=16`) of each row's exact candidates by (value desc, token asc) into
    /// `top_idx` / `top_val` (`[rows, k]`): the output contract of `topk_values_regrid_f32` for
    /// a row whose leading `k + 1` values are strictly descending; any other row only gets
    /// `top_idx[row * k] = -1`.
    pub fn rank_head_topk_merge(
        &mut self,
        exact: &GpuTensor,
        cand: &GpuTensor,
        top_idx: &GpuTensor,
        top_val: &GpuTensor,
        k: usize,
        rows: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let n = RANK_HEAD_CANDIDATES;
        if rows == 0
            || !(1..=16).contains(&k)
            || exact.numel() < rows * n
            || cand.numel() < rows * n
            || top_idx.numel() < rows * k
            || top_val.numel() < rows * k
        {
            return Err(hip_bridge::HipError::new(1, "rank_head_topk_merge shape"));
        }
        self.ensure_kernel(RANK_HEAD_MODULE, RANK_HEAD_SRC, "rank_head_topk_merge_f32")?;
        let ep = exact.buf.as_ptr();
        let cp = cand.buf.as_ptr();
        let ip = top_idx.buf.as_ptr();
        let vp = top_val.buf.as_ptr();
        let nc = n as i32;
        let kk = k as i32;
        let mut params: Vec<*mut c_void> = vec![
            &ep as *const _ as *mut c_void,
            &cp as *const _ as *mut c_void,
            &ip as *const _ as *mut c_void,
            &vp as *const _ as *mut c_void,
            &nc as *const _ as *mut c_void,
            &kk as *const _ as *mut c_void,
        ];
        self.launch_maybe_blob(
            "rank_head_topk_merge_f32",
            [rows as u32, 1, 1],
            [MERGE_BLOCK, 1, 1],
            0,
            &mut params,
            || {
                let mut b = KernargBlob::new();
                b.push_ptr(ep);
                b.push_ptr(cp);
                b.push_ptr(ip);
                b.push_ptr(vp);
                b.push_i32(nc);
                b.push_i32(kk);
                b
            },
        )
    }
}

/// The rows of `ids` (`[rows, k]`, the ranked head's top-K ids) that carry the dense-fallback
/// marker `-1` in their first slot: those rows' leading `k + 1` candidate values were not
/// strictly descending, so the ranked head cannot reproduce the dense kernel's tie order.
pub fn rank_head_marked_rows(ids: &[i32], k: usize) -> Vec<usize> {
    ids.chunks_exact(k)
        .enumerate()
        .filter_map(|(row, chunk)| (chunk[0] == -1).then_some(row))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marked_rows_are_the_rows_with_a_negative_first_slot() {
        let ids = [1, 2, 3, -1, 9, 9, 5, 6, 7, -1, 0, 0];
        assert_eq!(rank_head_marked_rows(&ids, 3), vec![1, 3]);
        assert!(rank_head_marked_rows(&[4, 5, 6, 7], 2).is_empty());
    }

    #[test]
    fn row_scratch_holds_the_state_words_and_three_histograms() {
        assert_eq!(RANK_HEAD_ROW_WORDS, 8 + 3 * 2048);
        assert!(RANK_HEAD_CANDIDATES % 8 == 0);
        // The merge kernel holds RK_MERGE_BLOCK (256) x RK_MERGE_ITEMS (16) candidates per row.
        assert!(RANK_HEAD_CANDIDATES <= 256 * 16);
        assert!(RANK_HEAD_SRC.contains("#define RK_MERGE_ITEMS 16"));
        assert!(RANK_HEAD_SRC.contains("#define RK_BINS 2048"));
        for symbol in RANK_HEAD_SYMBOLS {
            assert!(RANK_HEAD_SRC.contains(symbol), "{symbol}");
        }
    }
}
