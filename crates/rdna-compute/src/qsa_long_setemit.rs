// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Set-emit rank stage of long-prompt QSA prefill (gfx1201).
//!
//! Given a group of per-row block score rows, [`qsa_long_set_emit`] writes each row's selection as the
//! exact SET of winning blocks (the `min(budget, rbc)` highest scores, ties to the lower block id), each
//! expanded to `compress` tokens, followed by the unscored tail, in **ascending physical token id** and
//! `-1` padded to the row capacity. The set, the row length `L(v)` and the padding are identical to the
//! incumbent's ordered row (`indexed_attention_select_batch`); only the order inside the row differs. One
//! launch per row group, no scratch memory beyond the score rows. See `kernels/src/qsa_long_setemit.gfx1201.hip`.
//!
//! The persistent final row is not written by this stage: the both-arms route selects that one row again
//! with the existing one-row mirrored call (as the dense route does), so the persisted selection and the
//! mirror stay byte-identical to the incumbent's. [`qsa_long_set_select_lab`] is the standalone forced lab
//! launch: incumbent scorer into the dedicated score slot, one set-emit launch per group, then that
//! one-row mirrored call.

use std::ffi::c_void;

use hip_bridge::{HipError, HipResult, KernargBlob};

use crate::tensor_ops::{indexed_attention_select_batch_mirrored, IndexedAttentionSelectBatch};
use crate::{DType, Gpu, GpuTensor};

const MODULE: &str = "qsa_long_setemit_gfx1201";
const KERNEL: &str = "qsa_long_set_emit_gfx1201";
/// Source of the `qsa_long_setemit_gfx1201` module (registered for gfx1201 in the kernel registry).
pub const QSA_LONG_SETEMIT_GFX1201_SRC: &str =
    include_str!("../../../kernels/src/qsa_long_setemit.gfx1201.hip");

/// Block bitmap capacity of the kernel (`1024` words of 32 blocks): 131072 tokens at compression 4.
pub const QSA_LONG_SETEMIT_MAX_BLOCKS: usize = 32768;
/// Winner capacity of the kernel.
pub const QSA_LONG_SETEMIT_MAX_BUDGET: usize = 512;
/// Words of the optional statistics buffer: repaired rows, summed candidate counts, non-trivial rows.
pub const QSA_LONG_SETEMIT_STAT_WORDS: usize = 3;

/// One set-emit launch over `rows` consecutive query rows. Row `r` reads `rbc(r)` scores at
/// `scores + r * score_stride` (F32) and writes `capacity` i32 at `selected + r * capacity`.
#[derive(Clone, Copy, Debug)]
pub struct QsaLongSetEmit {
    pub scores: *mut c_void,
    pub selected: *mut c_void,
    /// Null, or [`QSA_LONG_SETEMIT_STAT_WORDS`] u32 the kernel adds to (labs; never recorded).
    pub stats: *mut c_void,
    pub score_stride: usize,
    pub rows: usize,
    pub block_count: usize,
    pub budget_blocks: usize,
    pub compress: usize,
    pub position_start: usize,
    pub capacity: usize,
}

fn wrong(what: &str) -> HipError {
    HipError::new(0, &format!("QSA long set emit: {what}"))
}

fn i32_of(value: usize, what: &str) -> HipResult<i32> {
    i32::try_from(value).map_err(|_| wrong(&format!("{what} exceeds i32")))
}

/// Static admission of one launch: `Err` names the first violated precondition.
pub fn qsa_long_set_emit_check(t: &QsaLongSetEmit) -> HipResult<()> {
    if t.scores.is_null() || t.selected.is_null() {
        return Err(wrong("null pointer"));
    }
    if t.rows == 0 || t.rows > u32::MAX as usize {
        return Err(wrong("rows"));
    }
    if t.compress == 0 {
        return Err(wrong("compress"));
    }
    if t.budget_blocks == 0 || t.budget_blocks > QSA_LONG_SETEMIT_MAX_BUDGET {
        return Err(wrong("budget outside 1..=512 blocks"));
    }
    if t.block_count > QSA_LONG_SETEMIT_MAX_BLOCKS {
        return Err(wrong("more than 32768 pooled blocks"));
    }
    // Winners are emitted in id order, so truncating the row would drop the wrong blocks.
    if t.budget_blocks
        .checked_mul(t.compress)
        .is_none_or(|w| w > t.capacity)
    {
        return Err(wrong("budget * compress exceeds the row capacity"));
    }
    if t.score_stride < t.block_count {
        return Err(wrong("score stride below the block count"));
    }
    // Last-row end of every extent the kernel indexes through i32 token ids.
    let end = t
        .position_start
        .checked_add(t.rows)
        .ok_or_else(|| wrong("position overflow"))?;
    i32_of(end, "position + rows")?;
    i32_of(t.capacity, "capacity")?;
    i32_of(t.score_stride, "score stride")?;
    Ok(())
}

/// Launch the set-emit kernel for one row group.
pub fn qsa_long_set_emit(gpu: &mut Gpu, t: &QsaLongSetEmit) -> HipResult<()> {
    qsa_long_set_emit_check(t)?;
    if !gpu.arch_caps.is_gfx1201() {
        return Err(wrong("exact gfx1201 only"));
    }
    gpu.ensure_kernel_public(MODULE, QSA_LONG_SETEMIT_GFX1201_SRC, KERNEL)?;
    let mut args = KernargBlob::new();
    args.push_ptr(t.scores);
    args.push_ptr(t.selected);
    args.push_ptr(t.stats);
    args.push_i32(i32_of(t.score_stride, "score stride")?);
    args.push_i32(i32_of(t.rows, "rows")?);
    args.push_i32(i32_of(t.block_count, "block count")?);
    args.push_i32(i32_of(t.budget_blocks, "budget")?);
    args.push_i32(i32_of(t.compress, "compress")?);
    args.push_i32(i32_of(t.position_start, "position")?);
    args.push_i32(i32_of(t.capacity, "capacity")?);
    args.pad_to(16);
    gpu.launch_blob_recorded(
        KERNEL,
        [t.rows as u32, 1, 1],
        [256, 1, 1],
        0,
        args.as_mut_slice(),
        crate::dispatch::ReplayLaunchBindings::NONE,
    )
}

const SCORE_MODULE: &str = "qsa_bf16_scores";
const SCORE_KERNEL: &str = "indexed_attention_select_scores_rows16_bf16";
const SCORE_ROWS: usize = 16;
/// The dedicated score slot the incumbent split route also uses.
const SCORE_SCRATCH_BYTES: usize = 64 << 20;

/// Which stages one [`qsa_long_set_select_lab`] call launches (labs time them separately).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QsaLongLabMode {
    /// Incumbent scorer, set emit per group, then the final one-row mirrored selection.
    Full,
    /// Scorer launches only.
    ScoreOnly,
    /// Set-emit launches only, over whatever the score slot holds from an earlier call.
    EmitOnly,
}

/// What one [`qsa_long_set_select_lab`] call launched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QsaLongSetSelectLab {
    /// Rows per group (score scratch limited).
    pub group_rows: usize,
    pub score_launches: usize,
    pub emit_launches: usize,
    /// Launches of the final one-row mirrored selection.
    pub final_launches: usize,
    /// Whether the one-row call wrote `mirror` itself (otherwise the caller copies `final_row`).
    pub mirror_persisted: bool,
}

/// Standalone forced lab launch of the set-emit arm on the incumbent scorer's scores.
///
/// `p.selected` receives every row in set form (`p.rows * p.capacity` i32). The final row is then selected
/// once more, in the incumbent's ordered form, by the existing one-row mirrored call into `final_row`
/// (`p.capacity` i32) and, on the parallel route, `mirror`. `stats` is null or
/// [`QSA_LONG_SETEMIT_STAT_WORDS`] u32 the emit kernel adds to.
pub fn qsa_long_set_select_lab(
    gpu: &mut Gpu,
    p: &IndexedAttentionSelectBatch<'_>,
    final_row: &GpuTensor,
    mirror: &GpuTensor,
    stats: Option<&GpuTensor>,
    mode: QsaLongLabMode,
) -> HipResult<QsaLongSetSelectLab> {
    if p.pooled.dtype != DType::BF16 || p.index_heads != 4 || p.index_dim != 128 {
        return Err(wrong("BF16 pooled keys, 4 index heads of 128 only"));
    }
    if p.selected.dtype != DType::Raw
        || p.rows == 0
        || p.selected.byte_size() < p.rows.saturating_mul(p.capacity).saturating_mul(4)
        || final_row.byte_size() < p.capacity * 4
        || mirror.byte_size() < p.capacity * 4
        || p.query_row_stride < 4 * 128
    {
        return Err(wrong("operand extents"));
    }
    let bound = p.block_count;
    let stride = bound.max(1).div_ceil(32) * 32;
    let group = (SCORE_SCRATCH_BYTES / (stride * 4) / SCORE_ROWS * SCORE_ROWS)
        .max(SCORE_ROWS)
        .min(p.rows);
    let probe = QsaLongSetEmit {
        scores: std::ptr::NonNull::dangling().as_ptr(),
        selected: std::ptr::NonNull::dangling().as_ptr(),
        stats: std::ptr::null_mut(),
        score_stride: stride,
        rows: group,
        block_count: p.block_count,
        budget_blocks: p.budget_blocks,
        compress: p.compress,
        position_start: p.position_start,
        capacity: p.capacity,
    };
    qsa_long_set_emit_check(&probe)?;
    let scores = gpu.qsa_select_scores(group * stride * 4)?;
    gpu.ensure_kernel_public(
        SCORE_MODULE,
        crate::kernels::QSA_BF16_SCORES_SRC,
        SCORE_KERNEL,
    )?;
    let mut out = QsaLongSetSelectLab {
        group_rows: group,
        score_launches: 0,
        emit_launches: 0,
        final_launches: 1,
        mirror_persisted: false,
    };
    let query_base = p.query.buf.as_ptr() as *mut f32;
    let selected_base = p.selected.buf.as_ptr() as *mut i32;
    let mut g0 = 0usize;
    while g0 < p.rows {
        let n = group.min(p.rows - g0);
        // SAFETY: the extents above bound `g0 * stride_q + n` rows of the query and `g0 * capacity` words.
        let (query, selected) = unsafe {
            (
                query_base.add(g0 * p.query_row_stride) as *mut c_void,
                selected_base.add(g0 * p.capacity) as *mut c_void,
            )
        };
        if bound > 0 && mode != QsaLongLabMode::EmitOnly {
            let mut args = KernargBlob::new();
            args.push_ptr(query);
            args.push_ptr(p.pooled.buf.as_ptr());
            args.push_ptr(scores);
            args.push_i32(i32_of(n, "rows")?);
            args.push_i32(i32_of(p.query_row_stride, "query stride")?);
            args.push_i32(i32_of(p.block_count, "block count")?);
            args.push_i32(i32_of(p.index_dim, "index dim")?);
            args.push_i32(i32_of(p.compress, "compress")?);
            args.push_i32(i32_of(p.position_start + g0, "position")?);
            args.push_i32(i32_of(stride, "score stride")?);
            args.pad_to(16);
            gpu.launch_blob_recorded(
                SCORE_KERNEL,
                [bound.div_ceil(256) as u32, n.div_ceil(SCORE_ROWS) as u32, 1],
                [256, 1, 1],
                0,
                args.as_mut_slice(),
                crate::dispatch::ReplayLaunchBindings::NONE,
            )?;
            out.score_launches += 1;
        }
        if mode == QsaLongLabMode::ScoreOnly {
            g0 += n;
            continue;
        }
        qsa_long_set_emit(
            gpu,
            &QsaLongSetEmit {
                scores,
                selected,
                stats: stats.map_or(std::ptr::null_mut(), |s| s.buf.as_ptr()),
                score_stride: stride,
                rows: n,
                block_count: p.block_count,
                budget_blocks: p.budget_blocks,
                compress: p.compress,
                position_start: p.position_start + g0,
                capacity: p.capacity,
            },
        )?;
        out.emit_launches += 1;
        g0 += n;
    }
    if mode != QsaLongLabMode::Full {
        out.final_launches = 0;
        return Ok(out);
    }
    // The persistent selection is the final row's, selected once more in the incumbent's ordered form.
    let last_query = p
        .query
        .sub_offset((p.rows - 1) * p.query_row_stride, p.query_row_stride);
    let one = IndexedAttentionSelectBatch {
        query: &last_query,
        pooled: p.pooled,
        pooled_bf16: p.pooled_bf16,
        pooled_bf16_valid_blocks: p.pooled_bf16_valid_blocks,
        selected: final_row,
        rows: 1,
        query_row_stride: p.query_row_stride,
        block_count: p.block_count,
        index_heads: p.index_heads,
        index_dim: p.index_dim,
        budget_blocks: p.budget_blocks,
        compress: p.compress,
        position_start: p.position_start + p.rows - 1,
        capacity: p.capacity,
        shape_blocks: p.shape_blocks,
    };
    out.mirror_persisted = indexed_attention_select_batch_mirrored(gpu, &one, mirror)?;
    Ok(out)
}
