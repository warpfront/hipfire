// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Long-prompt QSA block selection on gfx1201: a tiled exact scorer in front of the
//! existing exact filter trio.
//!
//! [`select_long`] has the external ABI of
//! [`IndexedAttentionSelectBatch`](crate::tensor_ops::IndexedAttentionSelectBatch) and
//! writes the same ordered `[rows, capacity]` selection, the same tail and `-1` fill and the
//! same final-row mirror as the production selectors. Only the score stage differs: the
//! `qsa_long_score` kernel (`kernels/src/qsa_long_select.gfx1201.hip`) writes every score word
//! bit-identically to the fused BF16 selector and to `indexed_attention_select_scores_rows16_bf16`
//! (one serial FMA chain per row, head and block; the contraction policy is pinned in the
//! source), at a multiple of their rate. The ranking and the emit are the unchanged
//! `qsa_filter_threshold` / `qsa_filter_compact` / `qsa_filter_finish` trio, so equal scores give
//! equal bytes.
//!
//! Scores and the filter scratch live in the dedicated selector slot
//! ([`Gpu::qsa_select_scores`]) inside the extent the production split route already
//! reserves; rows are processed in groups sized from it (about 1,600 rows at 4,608 pooled
//! blocks, 512 at 32,768), so a 4,096-row chunk at pp18432 costs 12 launches per layer.
//!
//! Eager launches only: a retained recording or a graph capture is refused (the route has no
//! replay declarations yet).

use std::ffi::c_void;

use hip_bridge::{HipError, HipResult, KernargBlob};

use crate::qsa_long_setemit::{qsa_long_set_emit, QsaLongSetEmit, QSA_LONG_SETEMIT_MAX_BLOCKS};
use crate::tensor_ops::{
    indexed_attention_select_batch, indexed_attention_select_batch_mirrored,
    qsa_bf16_split_capacity_bytes, qsa_long_select_validate, qsa_long_trio_launch,
    qsa_long_trio_plan, IndexedAttentionSelectBatch,
};
use crate::{DType, Gpu, GpuTensor};

const MODULE: &str = "qsa_long_select_gfx1201";
const SCORE: &str = "qsa_long_score";
/// Source of the `qsa_long_select_gfx1201` module (registered for gfx1201 in the kernel
/// registry).
pub const QSA_LONG_SELECT_GFX1201_SRC: &str =
    include_str!("../../../kernels/src/qsa_long_select.gfx1201.hip");

/// Query rows per wave and pooled blocks per lane of the shipped tile; they are the
/// `QSA_LONG_NR` / `QSA_LONG_NB` defaults of the source.
const NR: usize = 4;
const NB: usize = 4;
/// A workgroup is 8 waves: `8 * NR` rows over `NB * 32` blocks.
const ROWS_PER_WG: usize = 8 * NR;
const BLOCKS_PER_WG: usize = NB * 32;

const INDEX_HEADS: usize = 4;
const INDEX_DIM: usize = 128;
const MAX_BUDGET_BLOCKS: usize = 512;

fn i32_of(v: usize, what: &str) -> HipResult<i32> {
    i32::try_from(v)
        .map_err(|_| HipError::new(0, &format!("QSA long select {what} {v} exceeds i32")))
}

fn u32_of(v: usize, what: &str) -> HipResult<u32> {
    u32::try_from(v)
        .map_err(|_| HipError::new(0, &format!("QSA long select {what} {v} exceeds u32")))
}

/// Why [`select_long`] declines a call (`None` = admitted). Pure over the call's shape and the
/// operand pointers, so a router can ask before launching.
pub fn qsa_long_select_decline(
    gpu: &Gpu,
    p: &IndexedAttentionSelectBatch<'_>,
) -> Option<&'static str> {
    if !gpu.arch_caps.is_gfx1201() {
        return Some("not gfx1201");
    }
    if gpu.replay.is_recording() || gpu.graphs.capture_mode {
        return Some("recording or graph capture");
    }
    if p.pooled.dtype != DType::BF16 {
        return Some("pooled keys are not BF16");
    }
    if p.index_heads != INDEX_HEADS || p.index_dim != INDEX_DIM {
        return Some("index geometry is not 4 heads x 128");
    }
    if p.budget_blocks == 0 || p.budget_blocks > MAX_BUDGET_BLOCKS {
        return Some("block budget outside 1..=512");
    }
    if p.query_row_stride % 4 != 0 || (p.query.buf.as_ptr() as usize) % 16 != 0 {
        return Some("query rows are not 16-byte aligned");
    }
    if (p.pooled.buf.as_ptr() as usize) % 16 != 0 {
        return Some("pooled keys are not 16-byte aligned");
    }
    None
}

/// One score launch over `n` rows starting at row `g0` of the call: `scores` is the group's
/// `[n, stride]` score area (row `i` is call row `g0 + i`).
#[allow(clippy::too_many_arguments)]
fn launch_score(
    gpu: &mut Gpu,
    module: &str,
    kernel: &str,
    src: &str,
    tile: (usize, usize),
    p: &IndexedAttentionSelectBatch<'_>,
    g0: usize,
    n: usize,
    scores: *mut c_void,
    stride: usize,
) -> HipResult<()> {
    gpu.ensure_kernel_public(module, src, kernel)?;
    // SAFETY: `qsa_long_select_validate` bounded `(rows - 1) * query_row_stride` plus a row by
    // the query tensor's extent; `g0 + n <= rows`.
    let query =
        unsafe { (p.query.buf.as_ptr() as *mut f32).add(g0 * p.query_row_stride) as *mut c_void };
    let mut args = KernargBlob::new();
    args.push_ptr(query);
    args.push_ptr(p.pooled.buf.as_ptr());
    args.push_ptr(scores);
    args.push_i32(i32_of(n, "rows")?);
    args.push_i32(i32_of(p.query_row_stride, "query stride")?);
    args.push_i32(i32_of(p.block_count, "block count")?);
    args.push_i32(i32_of(p.compress, "compress")?);
    args.push_i32(i32_of(p.position_start + g0, "position")?);
    args.push_i32(i32_of(stride, "score stride")?);
    args.pad_to(16);
    gpu.launch_blob_recorded(
        kernel,
        [
            u32_of(p.block_count.div_ceil(tile.1), "block tiles")?,
            u32_of(n.div_ceil(tile.0), "row tiles")?,
            1,
        ],
        [256, 1, 1],
        0,
        args.as_mut_slice(),
        crate::dispatch::ReplayLaunchBindings {
            grid: None,
            kernargs: &[],
        },
    )
}

/// Score rows `[g0, g0 + n)` of the call into `scores` (`n * stride` F32 words, row `i` of the
/// area is call row `g0 + i`, `stride >= block_count`); words past a row's visible blocks are not
/// written. The score stage of [`select_long`] alone, for labs and the bit-identity gate.
pub fn qsa_long_score_group(
    gpu: &mut Gpu,
    p: &IndexedAttentionSelectBatch<'_>,
    g0: usize,
    n: usize,
    scores: &GpuTensor,
    stride: usize,
) -> HipResult<()> {
    qsa_long_select_validate(p)?;
    if let Some(why) = qsa_long_select_decline(gpu, p) {
        return Err(HipError::new(0, &format!("QSA long score declined: {why}")));
    }
    check_group(p, g0, n, scores, stride)?;
    if p.block_count == 0 || n == 0 {
        return Ok(());
    }
    launch_score(
        gpu,
        MODULE,
        SCORE,
        QSA_LONG_SELECT_GFX1201_SRC,
        (ROWS_PER_WG, BLOCKS_PER_WG),
        p,
        g0,
        n,
        scores.buf.as_ptr(),
        stride,
    )
}

/// [`qsa_long_score_group`] on a caller-supplied build of the kernel source (`src` defines
/// `qsa_long_score` with `nr` query rows per wave and `nb` pooled blocks per lane), for tuning
/// labs. The kernel is loaded under the name `qsa_long_score_<tag>` (the loader keys functions
/// by name, so every build needs its own); `tag` must change with the source.
#[allow(clippy::too_many_arguments)]
pub fn qsa_long_score_group_with(
    gpu: &mut Gpu,
    p: &IndexedAttentionSelectBatch<'_>,
    g0: usize,
    n: usize,
    scores: &GpuTensor,
    stride: usize,
    tag: &str,
    src: &str,
    nr: usize,
    nb: usize,
) -> HipResult<()> {
    qsa_long_select_validate(p)?;
    check_group(p, g0, n, scores, stride)?;
    if p.block_count == 0 || n == 0 {
        return Ok(());
    }
    let kernel = format!("{SCORE}_{tag}");
    let src = format!("#define {SCORE} {kernel}\n{src}");
    launch_score(
        gpu,
        &format!("{MODULE}_{tag}"),
        &kernel,
        &src,
        (8 * nr, 32 * nb),
        p,
        g0,
        n,
        scores.buf.as_ptr(),
        stride,
    )
}

fn check_group(
    p: &IndexedAttentionSelectBatch<'_>,
    g0: usize,
    n: usize,
    scores: &GpuTensor,
    stride: usize,
) -> HipResult<()> {
    g0.checked_add(n)
        .filter(|&end| end <= p.rows)
        .ok_or_else(|| HipError::new(0, "QSA long score rows outside the call"))?;
    let bytes = n
        .checked_mul(stride)
        .and_then(|words| words.checked_mul(std::mem::size_of::<f32>()));
    if stride < p.block_count || bytes.is_none_or(|b| b > scores.numel() * scores.dtype.size()) {
        return Err(HipError::new(
            0,
            "QSA long score area is smaller than rows * stride",
        ));
    }
    Ok(())
}

/// Ordered exact block selection with the production ABI: score every visible block with the
/// tiled scorer, then rank and emit with the exact filter trio. Selected ids, tails, `-1` fill
/// and the final-row `mirror` are byte-identical to
/// [`indexed_attention_select_batch_mirrored`](crate::tensor_ops::indexed_attention_select_batch_mirrored).
/// Returns whether `mirror` was written (a mirror smaller than `capacity` words is ignored, as
/// in the production route).
pub fn select_long(
    gpu: &mut Gpu,
    p: &IndexedAttentionSelectBatch<'_>,
    mirror: Option<&GpuTensor>,
) -> HipResult<bool> {
    qsa_long_select_validate(p)?;
    if let Some(why) = qsa_long_select_decline(gpu, p) {
        return Err(HipError::new(
            0,
            &format!("QSA long select declined: {why}"),
        ));
    }
    let bound = p.block_count;
    let plan = qsa_long_trio_plan(bound.max(1), p.rows)?;
    let base = gpu.qsa_select_scores(plan.total)? as *mut u8;
    // SAFETY: both offsets lie inside the `plan.total` bytes just requested.
    let (scores, cand, ctl) = unsafe {
        (
            base as *mut c_void,
            base.add(plan.cand_off) as *mut c_void,
            base.add(plan.ctl_off) as *mut c_void,
        )
    };
    let mirror =
        mirror.filter(|m| m.numel() * m.dtype.size() >= p.capacity * std::mem::size_of::<i32>());
    let mut g0 = 0usize;
    while g0 < p.rows {
        let n = plan.group.min(p.rows - g0);
        if bound > 0 {
            launch_score(
                gpu,
                MODULE,
                SCORE,
                QSA_LONG_SELECT_GFX1201_SRC,
                (ROWS_PER_WG, BLOCKS_PER_WG),
                p,
                g0,
                n,
                scores,
                bound,
            )?;
        }
        // SAFETY: `selected` holds `rows * capacity` words (validated); `g0 < rows`.
        let selected =
            unsafe { (p.selected.buf.as_ptr() as *mut i32).add(g0 * p.capacity) as *mut c_void };
        // The persistent selection is the final row's: the last group's.
        let mirror_ptr = mirror
            .filter(|_| g0 + n == p.rows)
            .map_or(std::ptr::null_mut(), |m| m.buf.as_ptr());
        qsa_long_trio_launch(
            gpu,
            scores,
            ctl,
            cand,
            selected,
            mirror_ptr,
            bound.max(1),
            n,
            p,
            p.position_start + g0,
        )?;
        g0 += n;
    }
    Ok(mirror.is_some())
}

/// Bytes of score rows one set-select group may use: the slot the split route reserves holds this
/// many (the set arm needs no candidate or control rows).
const SET_SCORE_BYTES: usize = 64 << 20;

/// Why [`select_long_set`] declines a call (`None` = admitted): the scorer's own conditions plus the
/// set-emit kernel's limits (at most 32768 pooled blocks, the whole budget fits a row).
pub fn qsa_long_set_select_decline(
    gpu: &Gpu,
    p: &IndexedAttentionSelectBatch<'_>,
) -> Option<&'static str> {
    if let Some(why) = qsa_long_select_decline(gpu, p) {
        return Some(why);
    }
    if p.block_count > QSA_LONG_SETEMIT_MAX_BLOCKS {
        return Some("more than 32768 pooled blocks (set emit bitmap)");
    }
    if p.budget_blocks
        .checked_mul(p.compress)
        .is_none_or(|w| w > p.capacity)
    {
        return Some("budget * compress exceeds the selected row capacity");
    }
    None
}

/// Score row stride (a multiple of 32 words) and rows per group of a set-select call over `bound`
/// pooled blocks and `rows` rows.
fn set_plan(bound: usize, rows: usize) -> HipResult<(usize, usize)> {
    let stride = bound.max(1).div_ceil(32) * 32;
    let budget = SET_SCORE_BYTES.min(qsa_bf16_split_capacity_bytes());
    let fit = budget / (stride * std::mem::size_of::<f32>());
    if fit == 0 {
        return Err(HipError::new(
            0,
            "QSA long set select: one score row exceeds the selector scratch",
        ));
    }
    let group = if fit >= 16 { fit / 16 * 16 } else { fit };
    Ok((stride, group.min(rows)))
}

/// Launches [`select_long_set`] issues for `rows` rows over `block_count` pooled blocks: a scorer
/// and a set-emit launch per group, plus the one-row final selection (at most 4 launches).
pub fn qsa_long_set_select_group_launches(rows: usize, block_count: usize) -> HipResult<usize> {
    let (_, group) = set_plan(block_count, rows)?;
    Ok(rows.div_ceil(group) * (if block_count > 0 { 2 } else { 1 }))
}

/// Set-form block selection: the tiled exact scorer, then the set-emit rank stage per group. Every
/// row of `p.selected` is the exact set of the incumbent's row (same winners, same tail, same `-1`
/// padded length) in ascending token id, which an order-independent consumer reads equally; only the
/// order inside a row differs. The final row is selected once more, in the incumbent's ordered form,
/// by the existing one-row mirrored call into the last row of `p.selected` and the persistent
/// `mirror`, so the persisted selection, the mirror and that row are byte-identical to the incumbent's.
/// Returns whether `mirror` was written.
pub fn select_long_set(
    gpu: &mut Gpu,
    p: &IndexedAttentionSelectBatch<'_>,
    mirror: Option<&GpuTensor>,
) -> HipResult<bool> {
    qsa_long_select_validate(p)?;
    if let Some(why) = qsa_long_set_select_decline(gpu, p) {
        return Err(HipError::new(
            0,
            &format!("QSA long set select declined: {why}"),
        ));
    }
    let bound = p.block_count;
    let (stride, group) = set_plan(bound, p.rows)?;
    let scores = gpu.qsa_select_scores(group * stride * std::mem::size_of::<f32>())?;
    let mut g0 = 0usize;
    while g0 < p.rows {
        let n = group.min(p.rows - g0);
        if bound > 0 {
            launch_score(
                gpu,
                MODULE,
                SCORE,
                QSA_LONG_SELECT_GFX1201_SRC,
                (ROWS_PER_WG, BLOCKS_PER_WG),
                p,
                g0,
                n,
                scores,
                stride,
            )?;
        }
        // SAFETY: `selected` holds `rows * capacity` words (validated); `g0 < rows`.
        let selected =
            unsafe { (p.selected.buf.as_ptr() as *mut i32).add(g0 * p.capacity) as *mut c_void };
        qsa_long_set_emit(
            gpu,
            &QsaLongSetEmit {
                scores,
                selected,
                stats: std::ptr::null_mut(),
                score_stride: stride,
                rows: n,
                block_count: p.block_count,
                budget_blocks: p.budget_blocks,
                compress: p.compress,
                position_start: p.position_start + g0,
                capacity: p.capacity,
            },
        )?;
        g0 += n;
    }
    let row_bytes = p.capacity * std::mem::size_of::<i32>();
    let last_query = p
        .query
        .sub_offset((p.rows - 1) * p.query_row_stride, p.query_row_stride);
    let last_selected = p.selected.sub_offset((p.rows - 1) * row_bytes, row_bytes);
    let one = IndexedAttentionSelectBatch {
        query: &last_query,
        pooled: p.pooled,
        pooled_bf16: p.pooled_bf16,
        pooled_bf16_valid_blocks: p.pooled_bf16_valid_blocks,
        selected: &last_selected,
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
    match mirror {
        Some(m) => indexed_attention_select_batch_mirrored(gpu, &one, m),
        None => indexed_attention_select_batch(gpu, &one).map(|()| false),
    }
}

/// Launches `select_long` would issue for a call of `rows` rows over `block_count` pooled blocks
/// (score + three filter kernels per group), for the launch budget.
pub fn qsa_long_select_launches(rows: usize, block_count: usize) -> HipResult<usize> {
    let plan = qsa_long_trio_plan(block_count.max(1), rows)?;
    Ok(rows.div_ceil(plan.group) * (if block_count > 0 { 4 } else { 3 }))
}
