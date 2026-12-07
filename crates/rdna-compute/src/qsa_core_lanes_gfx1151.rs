// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! Multi-lane QSA decode core on exact gfx1151 (q8 K/V, BF16 index keys, one-row AR lanes).
//!
//! A gfx1151 lane's QSA Core is six launches per layer (`execute_indexed_attention_hc_impl`,
//! eager): the one-launch decode prologue (`indexed_attention_decode_prologue_q8`), the
//! incremental pool (`indexed_attention_pool_rope_bf16`), the PM score / select pair of
//! `indexed_attention_select_batch_mirrored` and the q8 split-KV attention
//! (`qsa_decode_splitkv_partial_q8` + `qsa_decode_splitkv_merge_f32`). For 2..=
//! [`QSA_CORE_LANES_GFX1151_MAX`] lanes of one layer the plan runs five launches over every
//! lane: prologue, pool and select (`kernels/src/qsa_lanes.gfx1151.hip`), the split-KV partial
//! (`kernels/src/qsa_splitkv_q8_lanes.gfx1151.hip`), each the per-lane device code with the
//! lane on `blockIdx.z`, and the unchanged merge over the lanes' rows.
//!
//! The select lane kernel is the fused BF16 selector (`qsa_select_batched<bf16>`, the
//! incumbent `indexed_attention_select_bf16_batched`), not the PM pair the per-lane route
//! takes: the PM pair's selection and persistent mirror bytes equal the fused selector's (the
//! BF16 gate of `examples/qsa_select_pm_check.rs`), and only those bytes leave the select
//! (the scores are scratch). The admission takes a lane only where the per-lane route is that
//! PM pair without the filter trio.
//!
//! A child module of `tensor_ops` like `qsa_core_lanes` (the gfx1201 twin), so the admission
//! shares ONE definition of "which kernels would the per-lane call take" with the per-lane
//! path. Every refusal happens in [`qsa_core_lanes_gfx1151`] before anything launches:
//! `Ok(None)` means the set does not take this route (run the lanes one by one).

use super::qsa_core_lanes::{disjoint, pool_refusal, ptr, PoolExpect};
use super::{
    blocks, check_qsa_format, checked_i32, checked_u32, qsa_decode_attention_policy_for_row,
    qsa_decode_rows_admitted, qsa_decode_splitk_eager, qsa_decode_splitkv_q8_shape_fits,
    qsa_filter_production, qsa_select_batch_validate, qsa_select_pm_fits, select_forced_serial,
    QsaCoreLane, QsaDecodeAttentionPolicy, QsaKvFormat, QsaSelectPmArm,
    QSA_DECODE_SPLITKV_Q8_LDS_BYTES, QSA_DECODE_SPLITKV_Q8_MAX_SPLITS, QSA_DECODE_SPLITKV_Q8_MERGE,
    QSA_DECODE_SPLITKV_Q8_MERGE_RECORDS_PER_BLOCK, QSA_DECODE_SPLITKV_Q8_MERGE_THREADS,
    QSA_DECODE_SPLITKV_Q8_MODULE, QSA_DECODE_SPLITKV_Q8_PARTIAL_THREADS,
    QSA_DECODE_SPLITKV_Q8_RECORD_BYTES, QSA_DECODE_SPLITK_RESERVE_ROWS,
    QSA_SELECT_BATCHED_STATIC_LDS_BYTES, QSA_SELECT_DYNAMIC_LDS_LIMIT_BYTES,
    QSA_SELECT_FROM_SCORES_MAX_BUDGET, QSA_SELECT_PARALLEL_THREADS, QWEN4_QSA_SELECT_EXACT,
};
use crate::{DType, Gpu};
use hip_bridge::{HipError, HipResult, KernargBlob};

/// `tensor_ops.hip` plus the prologue / pool / select lane kernels: the lane kernels inline the
/// same device templates under the same flags, and the `tensor_ops` module's source stays
/// untouched.
pub(crate) const QSA_LANES_GFX1151_SRC: &str = concat!(
    include_str!("../../../kernels/src/mq_fwht256.h"),
    include_str!("../../../kernels/src/rope_yarn.h"),
    include_str!("../../../kernels/src/tensor_ops.hip"),
    include_str!("../../../kernels/src/qsa_lanes.gfx1151.hip")
);
/// Module key of [`QSA_LANES_GFX1151_SRC`].
pub const QSA_LANES_GFX1151_MODULE: &str = "qsa_lanes_gfx1151";
pub const QSA_LANES_GFX1151_PROLOGUE: &str = "qsa_lanes_decode_prologue_q8_gfx1151";
pub const QSA_LANES_GFX1151_POOL: &str = "qsa_lanes_pool_rope_bf16_gfx1151";
pub const QSA_LANES_GFX1151_SELECT: &str = "qsa_lanes_select_bf16_gfx1151";

/// `qsa_decode_splitkv_q8.hip` plus the partial lane kernel (same body, same flags).
pub(crate) const QSA_SPLITKV_Q8_LANES_SRC: &str = concat!(
    include_str!("../../../kernels/src/qsa_decode_splitkv_q8.hip"),
    include_str!("../../../kernels/src/qsa_splitkv_q8_lanes.gfx1151.hip")
);
/// Module key of [`QSA_SPLITKV_Q8_LANES_SRC`].
pub const QSA_SPLITKV_Q8_LANES_MODULE: &str = "qsa_decode_splitkv_q8_lanes";
pub const QSA_SPLITKV_Q8_LANES_PARTIAL: &str = "qsa_lanes_splitkv_partial_q8_gfx1151";

/// Most lanes one plan covers (`QSA_LANES_GFX1151_MAX` / `QSA_SKV_LANES_MAX`).
pub const QSA_CORE_LANES_GFX1151_MAX: usize = 8;
const MAXL: usize = QSA_CORE_LANES_GFX1151_MAX;

/// `#[repr(C)]`-order mirror of `struct QsaLanesGfx1151`: ten pointer arrays (`full_keys`,
/// `full_values`, `raw_idx`, `pooled`, `sel_persist`, `index_row`, `qgate`, `keys`, `values`,
/// `selected`), then `pos`, `blocks`, `first_block`; unused slots are zero.
#[derive(Clone, Debug, Default)]
struct LaneTable {
    ptrs: [[u64; MAXL]; 10],
    ints: [[i32; MAXL]; 3],
}

/// `#[repr(C)]`-order mirror of `struct QsaSkvLanes`: two pointer arrays, then `pos`,
/// `full_capacity`.
#[derive(Clone, Debug, Default)]
struct SkvTable {
    ptrs: [[u64; MAXL]; 2],
    ints: [[i32; MAXL]; 2],
}

fn push_table<const P: usize, const I: usize>(
    args: &mut KernargBlob,
    ptrs: &[[u64; MAXL]; P],
    ints: &[[i32; MAXL]; I],
) {
    for field in ptrs {
        for &p in field {
            args.push_u64(p);
        }
    }
    for field in ints {
        for &v in field {
            args.push_i32(v);
        }
    }
}

/// Launch arguments every admitted lane agrees on.
#[derive(Clone, Debug, PartialEq)]
struct Common {
    index_heads: usize,
    index_dim: usize,
    index_kv_width: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    budget_blocks: usize,
    compress: usize,
    capacity: usize,
    splits: usize,
    norms: [u64; 3],
    yarn: crate::rope::RopeYarn,
}

/// A validated, admitted set of lanes ready for [`QsaCoreLanesGfx1151Plan::launch`]; produced
/// only by [`qsa_core_lanes_gfx1151`]. Plain data: launch it before releasing the lanes.
pub struct QsaCoreLanesGfx1151Plan {
    lanes: usize,
    common: Common,
    table: LaneTable,
    skv: SkvTable,
    /// Pool norm pointer and yarn shared by every admitted lane (`blocks_l > 0` guarantees
    /// every lane pools).
    pool: (u64, crate::rope::RopeYarn),
    /// Dynamic LDS of the select launch: the widest lane's active block score row.
    select_lds: usize,
    /// Lane 0's q / selected / output rows: every lane's rows follow consecutively.
    q0: u64,
    sel0: u64,
    out0: u64,
}

#[derive(Clone, Copy, Debug)]
struct QsaLanesGfx1151GpuFacts {
    enabled: bool,
    is_gfx1151: bool,
    recording: bool,
    capture: bool,
    extent_check: bool,
    select_exact: bool,
    forced_serial: bool,
}

fn qsa_lanes_gfx1151_gpu_refusal(
    facts: &QsaLanesGfx1151GpuFacts,
    lanes: usize,
    min_lanes: usize,
) -> Option<&'static str> {
    if lanes < min_lanes.max(1) || lanes > MAXL {
        return Some("lane count outside admitted range");
    }
    if !facts.enabled {
        return Some("qwen4_qsa_lanes flag is off");
    }
    if !facts.is_gfx1151 {
        return Some("arch is not exact gfx1151");
    }
    if facts.recording {
        return Some("replay tape is recording");
    }
    if facts.capture {
        return Some("hipGraph capture is open");
    }
    if facts.extent_check {
        return Some("qwen4_qsa_extent_check is enabled");
    }
    if facts.select_exact {
        return Some("QWEN4_QSA_SELECT_EXACT is enabled");
    }
    if facts.forced_serial {
        return Some("QSA select is forced serial");
    }
    None
}

/// Dynamic LDS bytes for the fused BF16 select launch from one lane's active block count.
/// Eager-only: `qsa_select_batched` clamps `row_block_count <= blocks_l` and indexes
/// `scores_lds` only in `0..blocks_l`, so `shape_blocks` (`pooled_capacity`) may exceed
/// the LDS ceiling as long as `shape_blocks >= blocks_l` and `blocks_l` fits in LDS.
fn select_lds_bytes(blocks_l: usize, shape_blocks: usize) -> Option<usize> {
    if blocks_l == 0 || shape_blocks < blocks_l {
        return None;
    }
    let lds = blocks_l.checked_mul(4)?;
    if lds.checked_add(QSA_SELECT_BATCHED_STATIC_LDS_BYTES)? > QSA_SELECT_DYNAMIC_LDS_LIMIT_BYTES {
        return None;
    }
    Some(lds)
}

/// Checks whether lane `l`'s q, selected, and output rows sit consecutively at `l` rows after
/// lane 0 (`q0`, `sel0`, `out0`).
#[allow(clippy::too_many_arguments)]
fn scratch_rows_contiguous(
    l: usize,
    q0: u64,
    sel0: u64,
    out0: u64,
    q: u64,
    sel: u64,
    out: u64,
    q_width: usize,
    capacity: usize,
) -> bool {
    let Some(q_off) = l
        .checked_mul(2)
        .and_then(|v| v.checked_mul(q_width))
        .and_then(|v| v.checked_mul(4))
    else {
        return false;
    };
    let Some(sel_off) = l.checked_mul(capacity).and_then(|v| v.checked_mul(4)) else {
        return false;
    };
    let Some(out_off) = l.checked_mul(q_width).and_then(|v| v.checked_mul(4)) else {
        return false;
    };
    q0.checked_add(q_off as u64) == Some(q)
        && sel0.checked_add(sel_off as u64) == Some(sel)
        && out0.checked_add(out_off as u64) == Some(out)
}

fn lane_families_disjoint(families: Vec<Vec<(usize, usize)>>) -> bool {
    families.into_iter().all(disjoint)
}

/// Admission of the per-lane QSA Core launches of 2..=[`QSA_CORE_LANES_GFX1151_MAX`] one-row
/// lanes (see the module docs). Refuses unless `HIPFIRE_QWEN4_QSA_LANES` is on for an exact
/// gfx1151, no replay tape records, no hipGraph capture is open, the QSA extent check and the
/// opt-in exact selector are off, and every lane is a q8 Full decode row whose per-lane
/// launches would be the one-launch prologue, the incremental pool, the PM score / select pair
/// (no filter trio) and the q8 split-KV attention, with its q / selected / output rows directly
/// after the previous lane's.
pub fn qsa_core_lanes_gfx1151(
    gpu: &Gpu,
    lanes: &[QsaCoreLane<'_>],
) -> HipResult<Option<QsaCoreLanesGfx1151Plan>> {
    qsa_core_lanes_gfx1151_min(gpu, lanes, 2)
}

/// [`qsa_core_lanes_gfx1151`] admitting `min_lanes..=`[`QSA_CORE_LANES_GFX1151_MAX`] lanes.
#[doc(hidden)]
pub fn qsa_core_lanes_gfx1151_min(
    gpu: &Gpu,
    lanes: &[QsaCoreLane<'_>],
    min_lanes: usize,
) -> HipResult<Option<QsaCoreLanesGfx1151Plan>> {
    let facts = QsaLanesGfx1151GpuFacts {
        enabled: gpu.flags.qwen4_qsa_lanes_enabled(),
        is_gfx1151: gpu.arch_caps.is_gfx1151(),
        recording: gpu.replay.is_recording(),
        capture: gpu.graphs.capture_mode,
        extent_check: gpu.flags.qwen4_qsa_extent_check,
        select_exact: *QWEN4_QSA_SELECT_EXACT,
        forced_serial: select_forced_serial(),
    };
    if qsa_lanes_gfx1151_gpu_refusal(&facts, lanes.len(), min_lanes).is_some() {
        return Ok(None);
    }
    // Admission reads metadata only: a failing validator is the per-lane path's error to
    // raise, so it declines instead.
    Ok(admit(gpu, lanes).unwrap_or(None))
}

fn admit(gpu: &Gpu, lanes: &[QsaCoreLane<'_>]) -> HipResult<Option<QsaCoreLanesGfx1151Plan>> {
    let mut table = LaneTable::default();
    let mut skv = SkvTable::default();
    let mut common: Option<Common> = None;
    let mut pool: Option<(u64, crate::rope::RopeYarn)> = None;
    let mut select_lds = 0usize;
    let (mut q0, mut sel0, mut out0) = (0u64, 0u64, 0u64);
    // Per state / scratch family: the lane's [start, end) byte range.
    let mut families: Vec<Vec<(usize, usize)>> = vec![Vec::new(); 11];
    for (l, lane) in lanes.iter().enumerate() {
        let (p, s, a) = (&lane.prologue, &lane.select, &lane.attention);
        let position = p.position;
        let compress = a.compress;
        let blocks_l = (position + 1).checked_div(compress).unwrap_or(0);
        let kv_width = p.kv_heads * p.head_dim;
        let index_width = p.index_heads * p.index_dim + p.index_kv_width;
        let q_width = p.heads * p.head_dim;
        // -- The per-lane launches' own admission (same predicates). -----------------------
        if p.format != QsaKvFormat::Q8
            || a.format != QsaKvFormat::Q8
            || p.rows != 1
            || s.rows != 1
            || a.rows != 1
            || s.position_start != position
            || a.position_start != position
            || compress == 0
            || s.compress != compress
            || s.block_count != blocks_l
            // The PM pair needs a live block; a lane that completes none takes another select.
            || blocks_l == 0
            || position.checked_add(1).is_none_or(|e| e > i32::MAX as usize)
            || gpu.route_rows(1) > gpu.few_row_limit()
            || !qsa_decode_rows_admitted(gpu, 1)
            || !qsa_decode_splitk_eager(gpu)
            || p.head_dim > 256
            || p.index_dim > 256
            || s.pooled_bf16.is_some()
            || p.raw_index_keys.dtype != DType::BF16
            || s.pooled.dtype != DType::BF16
        {
            return Ok(None);
        }
        // Prologue validity (`indexed_attention_decode_prologue`).
        check_qsa_format(
            gpu,
            p.format,
            p.kv_heads,
            p.head_dim,
            [p.full_keys, p.full_values],
        )?;
        let row_units = p.format.kv_row_units(p.kv_heads, p.head_dim);
        let row_bytes = p.format.kv_row_bytes(p.kv_heads, p.head_dim);
        let end = position + 1;
        let bad = [p.index_q_norm, p.q_norm, p.k_norm]
            .iter()
            .any(|n| n.dtype != DType::BF16)
            || [p.index_row, p.qgate, p.keys, p.values]
                .iter()
                .any(|t| t.dtype != DType::F32)
            || p.index_heads == 0
            || p.heads == 0
            || p.kv_heads == 0
            || p.index_dim == 0
            || p.head_dim == 0
            || p.index_q_norm.numel() != p.index_dim
            || p.q_norm.numel() != p.head_dim
            || p.k_norm.numel() != p.head_dim
            || p.index_row.numel() < index_width
            || p.qgate.numel() < 2 * q_width
            || p.keys.numel() < kv_width
            || p.values.numel() < kv_width
            || p.full_keys.numel() < end * row_units
            || p.full_values.numel() < end * row_units
            || p.raw_index_keys.numel() < end * p.index_kv_width;
        if bad {
            return Ok(None);
        }
        // Select: the per-lane route is the PM score / select pair
        // (`indexed_attention_select_batch_impl` -> `indexed_attention_select_rows8` with
        // `QsaSelectPmArm::Both`, no filter trio), and the fused selector the lane kernel runs
        // keeps its active-block scores in LDS.
        qsa_select_batch_validate(s)?;
        let Some(lds) = select_lds_bytes(blocks_l, s.shape_blocks) else {
            return Ok(None);
        };
        if !gpu.arch_caps.has_qwen4_parallel_qsa_gdn()
            || s.shape_blocks == 0
            || !qsa_select_pm_fits(gpu, s)
            || p.index_heads != 4
            || p.index_dim % 4 != 0
            || p.index_dim > 128
            || s.budget_blocks > QSA_SELECT_FROM_SCORES_MAX_BUDGET
            || qsa_filter_production(gpu, s, QsaSelectPmArm::Both).is_some()
            || s.index_heads != p.index_heads
            || s.index_dim != p.index_dim
            || s.query.buf.as_ptr() != p.index_row.buf.as_ptr()
            || s.query_row_stride != index_width
            || s.capacity != a.capacity
            || s.budget_blocks != a.budget_blocks
            || s.pooled.buf.as_ptr() == p.raw_index_keys.buf.as_ptr()
            || lane.persistent_selection.dtype != DType::Raw
            || lane.persistent_selection.numel() < s.capacity * 4
        {
            return Ok(None);
        }
        select_lds = select_lds.max(lds);
        // Attention: the q8 split-KV route of the lane's one row
        // (`indexed_attention_attention_batch_arena` + `qsa_decode_splitkv_q8_launch_run`).
        let splits = match qsa_decode_attention_policy_for_row(gpu, a, 0) {
            QsaDecodeAttentionPolicy::SplitKvQ8 { splits } => splits,
            _ => return Ok(None),
        };
        check_qsa_format(
            gpu,
            a.format,
            a.n_kv_heads,
            a.head_dim,
            [a.full_keys, a.full_values],
        )?;
        let selected_bound = a.budget_blocks * compress + (compress - 1);
        let max_selected = end.min(a.capacity).min(selected_bound);
        if !qsa_decode_splitkv_q8_shape_fits(a)
            || splits == 0
            || splits > QSA_DECODE_SPLITKV_Q8_MAX_SPLITS
            || a.q_with_gate.dtype != DType::F32
            || a.output.dtype != DType::F32
            || a.selected.dtype != DType::Raw
            || a.n_heads != p.heads
            || a.n_kv_heads != p.kv_heads
            || a.head_dim != p.head_dim
            || a.capacity == 0
            || end > a.full_capacity
            || a.full_capacity > i32::MAX as usize
            || a.q_with_gate.numel() < 2 * q_width
            || a.output.numel() < q_width
            || a.full_keys.numel() < a.full_capacity * row_units
            || a.full_values.numel() < a.full_keys.numel()
            || a.selected.numel() < a.capacity * 4
            || a.shape_selected < max_selected
            || a.q_with_gate.buf.as_ptr() != p.qgate.buf.as_ptr()
            || a.full_keys.buf.as_ptr() != p.full_keys.buf.as_ptr()
            || a.full_values.buf.as_ptr() != p.full_values.buf.as_ptr()
            || a.selected.buf.as_ptr() != s.selected.buf.as_ptr()
        {
            return Ok(None);
        }
        // Pool: the incremental launch exactly when the lane completes a block.
        let expect = PoolExpect {
            position,
            rows: 1,
            compress,
            blocks: blocks_l,
            index_kv_width: p.index_kv_width,
            raw_keys: p.raw_index_keys.buf.as_ptr(),
            pooled: s.pooled.buf.as_ptr(),
            index_dtype: DType::BF16,
        };
        if pool_refusal(lane.pool.as_ref(), &expect).is_some() {
            return Ok(None);
        }
        if let Some(lp) = &lane.pool {
            let cfg = (lp.norm.map_or(0, ptr), lp.yarn);
            match &pool {
                None => pool = Some(cfg),
                Some(c) if *c == cfg => {}
                Some(_) => return Ok(None),
            }
        }
        // -- Lane-to-lane agreement. -----------------------------------------------------
        let lane_common = Common {
            index_heads: p.index_heads,
            index_dim: p.index_dim,
            index_kv_width: p.index_kv_width,
            heads: p.heads,
            kv_heads: p.kv_heads,
            head_dim: p.head_dim,
            budget_blocks: a.budget_blocks,
            compress,
            capacity: a.capacity,
            splits,
            norms: [ptr(p.index_q_norm), ptr(p.q_norm), ptr(p.k_norm)],
            yarn: p.yarn,
        };
        match &common {
            None => common = Some(lane_common),
            Some(c) if *c == lane_common => {}
            Some(_) => return Ok(None),
        }
        // The split-KV partial and merge address the lanes as rows `0..lanes` of lane 0's q /
        // selected / output rows: lane `l` must sit `l` rows after lane 0.
        let (q, sel, out) = (ptr(a.q_with_gate), ptr(a.selected), ptr(a.output));
        if l == 0 {
            (q0, sel0, out0) = (q, sel, out);
        } else if !scratch_rows_contiguous(l, q0, sel0, out0, q, sel, out, q_width, a.capacity) {
            return Ok(None);
        }
        // Table slots, in `struct QsaLanesGfx1151` order; the output joins only the overlap
        // check.
        let slot = [
            (ptr(p.full_keys), end * row_bytes),
            (ptr(p.full_values), end * row_bytes),
            (ptr(p.raw_index_keys), end * p.index_kv_width * 2),
            (ptr(s.pooled), blocks_l * p.index_kv_width * 2),
            (ptr(lane.persistent_selection), s.capacity * 4),
            (ptr(p.index_row), index_width * 4),
            (ptr(p.qgate), 2 * q_width * 4),
            (ptr(p.keys), kv_width * 4),
            (ptr(p.values), kv_width * 4),
            (sel, s.capacity * 4),
            (out, q_width * 4),
        ];
        for (i, &(base, _)) in slot[..10].iter().enumerate() {
            table.ptrs[i][l] = base;
        }
        table.ints[0][l] = checked_i32(position, "QSA lane position")?;
        table.ints[1][l] = checked_i32(blocks_l, "QSA lane blocks")?;
        table.ints[2][l] = checked_i32(position / compress, "QSA lane first block")?;
        skv.ptrs[0][l] = ptr(a.full_keys);
        skv.ptrs[1][l] = ptr(a.full_values);
        skv.ints[0][l] = checked_i32(position, "QSA lane position")?;
        skv.ints[1][l] = checked_i32(a.full_capacity, "QSA lane cache capacity")?;
        for (family, (base, len)) in families.iter_mut().zip(slot) {
            family.push((base as usize, base as usize + len));
        }
    }
    // Lanes never share a state tensor or a scratch row (their extents are disjoint).
    if !lane_families_disjoint(families) {
        return Ok(None);
    }
    let (Some(common), Some(pool)) = (common, pool) else {
        return Ok(None);
    };
    Ok(Some(QsaCoreLanesGfx1151Plan {
        lanes: lanes.len(),
        common,
        table,
        skv,
        pool,
        select_lds,
        q0,
        sel0,
        out0,
    }))
}

impl QsaCoreLanesGfx1151Plan {
    /// The admitted lanes' QSA Core as five launches over every lane: prologue, pool, select,
    /// split-KV partial, and the merge over the lanes' rows.
    pub fn launch(self, gpu: &mut Gpu) -> HipResult<()> {
        let c = &self.common;
        let n = checked_u32(self.lanes, "QSA gfx1151 lane grid")?;
        for kernel in [
            QSA_LANES_GFX1151_PROLOGUE,
            QSA_LANES_GFX1151_POOL,
            QSA_LANES_GFX1151_SELECT,
        ] {
            gpu.ensure_kernel_public(QSA_LANES_GFX1151_MODULE, QSA_LANES_GFX1151_SRC, kernel)?;
        }
        let mut args = KernargBlob::new();
        for p in c.norms {
            args.push_u64(p);
        }
        for (v, what) in [
            (c.index_heads, "QSA lane index heads"),
            (c.index_dim, "QSA lane index width"),
            (c.index_kv_width, "QSA lane index KV width"),
            (c.heads, "QSA lane heads"),
            (c.kv_heads, "QSA lane KV heads"),
            (c.head_dim, "QSA lane head width"),
        ] {
            args.push_i32(checked_i32(v, what)?);
        }
        c.yarn.push(&mut args);
        push_table(&mut args, &self.table.ptrs, &self.table.ints);
        args.pad_to(16);
        let prologue_x = checked_u32(
            c.index_heads + c.heads + c.kv_heads + 1,
            "QSA lane prologue grid",
        )?;
        gpu.launch_blob_recorded(
            QSA_LANES_GFX1151_PROLOGUE,
            [prologue_x, 1, n],
            [256, 1, 1],
            0,
            args.as_mut_slice(),
            crate::dispatch::ReplayLaunchBindings::NONE,
        )?;
        let (norm, yarn) = self.pool;
        {
            let mut args = KernargBlob::new();
            args.push_u64(norm);
            args.push_i32(checked_i32(c.compress, "QSA lane compression")?);
            args.push_i32(checked_i32(c.index_kv_width, "QSA lane pool width")?);
            yarn.push(&mut args);
            push_table(&mut args, &self.table.ptrs, &self.table.ints);
            args.pad_to(16);
            gpu.launch_blob_recorded(
                QSA_LANES_GFX1151_POOL,
                [1, blocks(c.index_kv_width)?, n],
                [256, 1, 1],
                0,
                args.as_mut_slice(),
                crate::dispatch::ReplayLaunchBindings::NONE,
            )?;
        }
        let mut args = KernargBlob::new();
        for (v, what) in [
            (
                c.index_heads * c.index_dim + c.index_kv_width,
                "QSA lane query stride",
            ),
            (c.index_heads, "QSA lane index heads"),
            (c.index_dim, "QSA lane index width"),
            (c.budget_blocks, "QSA lane budget"),
            (c.compress, "QSA lane compression"),
            (c.capacity, "QSA lane capacity"),
        ] {
            args.push_i32(checked_i32(v, what)?);
        }
        push_table(&mut args, &self.table.ptrs, &self.table.ints);
        args.pad_to(16);
        gpu.launch_blob_recorded(
            QSA_LANES_GFX1151_SELECT,
            [1, 1, n],
            [QSA_SELECT_PARALLEL_THREADS, 1, 1],
            checked_u32(self.select_lds, "QSA lane select LDS")?,
            args.as_mut_slice(),
            crate::dispatch::ReplayLaunchBindings::NONE,
        )?;
        // Split-KV attention: the partial over every lane, the merge over the lanes' rows.
        let records_bytes = |rows: usize, splits: usize| {
            rows.checked_mul(c.heads)
                .and_then(|v| v.checked_mul(splits))
                .and_then(|v| v.checked_mul(QSA_DECODE_SPLITKV_Q8_RECORD_BYTES))
                .ok_or_else(|| HipError::new(0, "QSA lane split-KV workspace size overflows"))
        };
        let workspace = gpu.qsa_gather_scratch(
            records_bytes(self.lanes, c.splits)?,
            records_bytes(
                QSA_DECODE_SPLITK_RESERVE_ROWS,
                QSA_DECODE_SPLITKV_Q8_MAX_SPLITS,
            )?,
        )?;
        gpu.ensure_kernel_public(
            QSA_SPLITKV_Q8_LANES_MODULE,
            QSA_SPLITKV_Q8_LANES_SRC,
            QSA_SPLITKV_Q8_LANES_PARTIAL,
        )?;
        gpu.ensure_kernel_public(
            QSA_DECODE_SPLITKV_Q8_MODULE,
            crate::kernels::QSA_DECODE_SPLITKV_Q8_SRC,
            QSA_DECODE_SPLITKV_Q8_MERGE,
        )?;
        let lanes_i = checked_i32(self.lanes, "QSA lane rows")?;
        let heads = checked_i32(c.heads, "QSA lane heads")?;
        let head_dim = checked_i32(c.head_dim, "QSA lane head width")?;
        let splits = checked_i32(c.splits, "QSA lane splits")?;
        let mut partial = KernargBlob::new();
        partial.push_u64(self.q0);
        partial.push_u64(self.sel0);
        partial.push_ptr(workspace);
        for v in [
            lanes_i,
            heads,
            checked_i32(c.kv_heads, "QSA lane KV heads")?,
            head_dim,
            checked_i32(c.budget_blocks, "QSA lane budget")?,
            checked_i32(c.compress, "QSA lane compression")?,
            checked_i32(c.capacity, "QSA lane capacity")?,
            splits,
        ] {
            partial.push_i32(v);
        }
        push_table(&mut partial, &self.skv.ptrs, &self.skv.ints);
        partial.pad_to(16);
        gpu.launch_blob_recorded(
            QSA_SPLITKV_Q8_LANES_PARTIAL,
            [
                checked_u32(c.kv_heads, "QSA lane KV head grid")?,
                checked_u32(c.splits, "QSA lane split grid")?,
                n,
            ],
            [QSA_DECODE_SPLITKV_Q8_PARTIAL_THREADS, 1, 1],
            QSA_DECODE_SPLITKV_Q8_LDS_BYTES as u32,
            partial.as_mut_slice(),
            crate::dispatch::ReplayLaunchBindings::NONE,
        )?;
        let mut merge = KernargBlob::new();
        merge.push_ptr(workspace);
        merge.push_u64(self.q0);
        merge.push_u64(self.out0);
        for v in [lanes_i, heads, head_dim, splits] {
            merge.push_i32(v);
        }
        merge.pad_to(16);
        gpu.launch_blob_recorded(
            QSA_DECODE_SPLITKV_Q8_MERGE,
            [
                checked_u32(
                    (self.lanes * c.heads).div_ceil(QSA_DECODE_SPLITKV_Q8_MERGE_RECORDS_PER_BLOCK),
                    "QSA lane merge grid",
                )?,
                1,
                1,
            ],
            [QSA_DECODE_SPLITKV_Q8_MERGE_THREADS, 1, 1],
            0,
            merge.as_mut_slice(),
            crate::dispatch::ReplayLaunchBindings::NONE,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn facts() -> QsaLanesGfx1151GpuFacts {
        QsaLanesGfx1151GpuFacts {
            enabled: true,
            is_gfx1151: true,
            recording: false,
            capture: false,
            extent_check: false,
            select_exact: false,
            forced_serial: false,
        }
    }

    #[test]
    fn gpu_and_flag_refusals() {
        assert_eq!(qsa_lanes_gfx1151_gpu_refusal(&facts(), 2, 2), None);
        assert_eq!(qsa_lanes_gfx1151_gpu_refusal(&facts(), MAXL, 2), None);
        assert_eq!(qsa_lanes_gfx1151_gpu_refusal(&facts(), 1, 1), None);
        assert!(qsa_lanes_gfx1151_gpu_refusal(&facts(), 0, 2).is_some());
        assert!(qsa_lanes_gfx1151_gpu_refusal(&facts(), 1, 2).is_some());
        assert!(qsa_lanes_gfx1151_gpu_refusal(&facts(), MAXL + 1, 2).is_some());

        for field in [
            "enabled",
            "is_gfx1151",
            "recording",
            "capture",
            "extent_check",
            "select_exact",
            "forced_serial",
        ] {
            let mut f = facts();
            match field {
                "enabled" => f.enabled = false,
                "is_gfx1151" => f.is_gfx1151 = false,
                "recording" => f.recording = true,
                "capture" => f.capture = true,
                "extent_check" => f.extent_check = true,
                "select_exact" => f.select_exact = true,
                _ => f.forced_serial = true,
            }
            assert!(qsa_lanes_gfx1151_gpu_refusal(&f, 4, 2).is_some(), "{field}");
        }
    }

    #[test]
    fn select_lds_budgets_from_active_blocks_not_shape_capacity() {
        // 256K max_seq (shape_blocks = 65536) must admit when active blocks fit in LDS.
        assert_eq!(select_lds_bytes(1, 65536), Some(4));
        assert_eq!(select_lds_bytes(128, 65536), Some(512));
        assert_eq!(select_lds_bytes(15360, 65536), Some(61440));
        // Refuses zero active blocks, active blocks above the LDS ceiling, and shape < active.
        assert_eq!(select_lds_bytes(0, 65536), None);
        assert_eq!(select_lds_bytes(15361, 65536), None);
        assert_eq!(select_lds_bytes(15361, 15361), None);
        assert_eq!(select_lds_bytes(128, 64), None);
    }

    #[test]
    fn scratch_row_contiguity_requires_consecutive_lane_order() {
        let q_width = 6144usize;
        let capacity = 2051usize;
        let q_stride = (2 * q_width * 4) as u64;
        let sel_stride = (capacity * 4) as u64;
        let out_stride = (q_width * 4) as u64;
        let (q0, sel0, out0) = (0x1000_0000, 0x2000_0000, 0x3000_0000);

        for l in 1..MAXL {
            assert!(scratch_rows_contiguous(
                l,
                q0,
                sel0,
                out0,
                q0 + l as u64 * q_stride,
                sel0 + l as u64 * sel_stride,
                out0 + l as u64 * out_stride,
                q_width,
                capacity,
            ));
        }
        // Misaligned q, selected, or output row declines.
        assert!(!scratch_rows_contiguous(
            1,
            q0,
            sel0,
            out0,
            q0 + 2 * q_stride,
            sel0 + sel_stride,
            out0 + out_stride,
            q_width,
            capacity,
        ));
        assert!(!scratch_rows_contiguous(
            1,
            q0,
            sel0,
            out0,
            q0 + q_stride,
            sel0 + 2 * sel_stride,
            out0 + out_stride,
            q_width,
            capacity,
        ));
        assert!(!scratch_rows_contiguous(
            1,
            q0,
            sel0,
            out0,
            q0 + q_stride,
            sel0 + sel_stride,
            out0 + 2 * out_stride,
            q_width,
            capacity,
        ));
        // Reversed lane order declines.
        assert!(!scratch_rows_contiguous(
            1,
            q0 + q_stride,
            sel0 + sel_stride,
            out0 + out_stride,
            q0,
            sel0,
            out0,
            q_width,
            capacity,
        ));
    }

    #[test]
    fn buffer_overlap_refusals() {
        assert!(lane_families_disjoint(vec![
            vec![(0x1000, 0x2000), (0x2000, 0x3000)],
            vec![(0x4000, 0x5000), (0x6000, 0x7000)],
        ]));
        // Identical state buffer across two lanes declines.
        assert!(!lane_families_disjoint(vec![
            vec![(0x1000, 0x2000), (0x1000, 0x2000)],
            vec![(0x4000, 0x5000), (0x6000, 0x7000)],
        ]));
        // Partial scratch overlap declines.
        assert!(!lane_families_disjoint(vec![
            vec![(0x1000, 0x2000), (0x2000, 0x3000)],
            vec![(0x4000, 0x5001), (0x5000, 0x6000)],
        ]));
    }

    #[test]
    fn gfx1151_q8_attention_policy_is_splitkv_q8() {
        let flags = std::sync::Arc::new(crate::feature_flags::FeatureFlags::for_test("gfx1151"));
        let caps = crate::arch_caps::ArchCaps::new("gfx1151", flags);
        assert!(matches!(
            super::super::qsa_decode_attention_policy_with(
                &caps,
                QsaKvFormat::Q8,
                256,
                24,
                2,
                2051,
                2051,
                true,
            ),
            QsaDecodeAttentionPolicy::SplitKvQ8 { splits } if splits > 0
        ));
    }

    #[test]
    fn table_layouts_match_kernel_structs() {
        let mut table = LaneTable::default();
        for f in 0..10 {
            for l in 0..MAXL {
                table.ptrs[f][l] = ((f as u64) << 8) | l as u64;
            }
        }
        for f in 0..3 {
            for l in 0..MAXL {
                table.ints[f][l] = (f * 16 + l) as i32;
            }
        }
        let mut args = KernargBlob::new();
        push_table(&mut args, &table.ptrs, &table.ints);
        assert_eq!(args.as_bytes().len(), 10 * MAXL * 8 + 3 * MAXL * 4);

        let mut skv = SkvTable::default();
        for f in 0..2 {
            for l in 0..MAXL {
                skv.ptrs[f][l] = ((f as u64) << 12) | l as u64;
            }
        }
        for f in 0..2 {
            for l in 0..MAXL {
                skv.ints[f][l] = (f * 32 + l) as i32;
            }
        }
        let mut args = KernargBlob::new();
        push_table(&mut args, &skv.ptrs, &skv.ints);
        assert_eq!(args.as_bytes().len(), 2 * MAXL * 8 + 2 * MAXL * 4);
    }
}
