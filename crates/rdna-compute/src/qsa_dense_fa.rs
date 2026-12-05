// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Dense native-fp8 FA2 attention for a QSA layer whose selection is the whole
//! causal prefix (gfx1201, fp8 K/V, 16 query / 2 KV heads of 256).
//!
//! # Equivalence
//!
//! Row `r` of a QSA prefill launch sees `visible = position_start + r + 1`
//! tokens. The selector keeps `count = min(visible / compress, block_count)`
//! complete pooled blocks, takes the top `min(budget_blocks, count)` of them
//! and appends the incomplete tail `[count * compress, visible)`; a selected
//! block contributes all of its `compress` tokens. There is no sink or local
//! window, no score bias and no per-block gate: the indexer scores only rank
//! blocks, and the attention itself is a plain softmax over the selected
//! tokens (scale `1 / sqrt(head_dim)`) followed by the output gate
//! `x * sigmoid(gate)`.
//!
//! So whenever `count <= budget_blocks` for every row of the launch, every
//! block and the tail are selected and the selected set is exactly
//! `[0, visible)`: QSA attention equals dense causal attention. The condition
//! is `end_position <= budget_blocks * compress + compress - 1` with
//! `end_position = position_start + rows` (the selected-row capacity of the
//! production geometry, 2051 for budget 2048 / compress 4, is that same bound).
//! Past it, the top-k drops blocks and the gathered route stays authoritative.
//!
//! The dense kernel reads the QSA cache rows as they are: QSA's fp8 row
//! (`kv_heads * 256` E4M3 codes, then `kv_heads` F16 scales) is the layout the
//! A3B kernel consumes. It differs from the gathered route numerically only in
//! quantising Q to E4M3 with a per-(row, head) scale and in accumulation order.
//!
//! The indexer state a later decode step needs is not touched by this route:
//! the caller still appends the index keys, pools the completed blocks and
//! persists the last row's selection.

use hip_bridge::{HipError, HipResult, KernargBlob};

use crate::tensor_ops::{IndexedAttentionAttentionBatch, QsaKvFormat};
use crate::{DType, Gpu};

const MODULE: &str = "qsa_dense_fa_gfx1201";
/// Source of the `qsa_dense_fa_gfx1201` module (registered for gfx1201 in the kernel registry).
pub const QSA_DENSE_FA_GFX1201_SRC: &str =
    include_str!("../../../kernels/src/qsa_dense_fa.gfx1201.hip");
const PACK: &str = "qsa_dense_fa_q_pack_gfx1201";
const GATE_MUL: &str = "qsa_dense_fa_gate_mul_gfx1201";

const HEADS: usize = 16;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 256;
/// Bytes of one row's Q codes plus F32 scales (`HEADS * (HEAD_DIM + 4)`).
const Q_ROW_BYTES: usize = HEADS * (HEAD_DIM + 4);
/// Alignment of the scratch regions.
const REGION_ALIGN: usize = 256;

/// Scratch regions inside the caller's selected-row scratch
/// (`rows * capacity * 4` bytes, which the gathered route also needs), laid
/// out as `[one selection row][Q codes + scales][positions]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QsaDenseFaLayout {
    /// Bytes of the leading region the caller may use for one row's selection.
    pub selection_bytes: usize,
    pub q_offset: usize,
    pub q_bytes: usize,
    pub positions_offset: usize,
    pub total: usize,
}

/// Region layout for `rows` rows and a selected-row `capacity`, `None` on overflow.
pub fn qsa_dense_fa_layout(rows: usize, capacity: usize) -> Option<QsaDenseFaLayout> {
    let align = |n: usize| {
        n.checked_add(REGION_ALIGN - 1)
            .map(|n| n / REGION_ALIGN * REGION_ALIGN)
    };
    let selection_bytes = align(capacity.checked_mul(4)?)?;
    let q_bytes = rows.checked_mul(Q_ROW_BYTES)?;
    let positions_offset = align(selection_bytes.checked_add(q_bytes)?)?;
    Some(QsaDenseFaLayout {
        selection_bytes,
        q_offset: selection_bytes,
        q_bytes,
        positions_offset,
        total: positions_offset.checked_add(rows.checked_mul(4)?)?,
    })
}

/// Everything admission reads, so the decision is a pure function.
#[derive(Clone, Copy, Debug)]
pub struct QsaDenseFaShape {
    pub gfx1201: bool,
    pub format: QsaKvFormat,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rows: usize,
    pub route_rows: usize,
    pub position_start: usize,
    pub budget_blocks: usize,
    pub compress: usize,
    pub capacity: usize,
    pub full_capacity: usize,
    pub scratch_bytes: usize,
    /// A retained-tape recording or a graph capture is open.
    pub recording: bool,
}

/// Whether every selected row is the whole causal prefix: the dense route's
/// equivalence condition (module docs).
pub fn qsa_selection_is_dense(
    position_start: usize,
    rows: usize,
    budget_blocks: usize,
    compress: usize,
    capacity: usize,
) -> bool {
    let Some(end) = position_start.checked_add(rows) else {
        return false;
    };
    compress > 0
        && budget_blocks
            .checked_mul(compress)
            .and_then(|b| b.checked_add(compress - 1))
            .is_some_and(|bound| end <= bound)
        && end <= capacity
}

/// Prefill chunks of at least this many routed rows take the dense route (the
/// gathered route's own floor).
pub const QSA_DENSE_FA_MIN_ROWS: usize = crate::gemm::QWEN4_F16_WMMA_MIN_TOKENS;

pub fn qsa_dense_fa_admits(s: &QsaDenseFaShape) -> bool {
    s.gfx1201
        && s.format == QsaKvFormat::Fp8
        && (s.n_heads, s.n_kv_heads, s.head_dim) == (HEADS, KV_HEADS, HEAD_DIM)
        && !s.recording
        && s.route_rows >= QSA_DENSE_FA_MIN_ROWS
        && s.rows <= 32768
        && s.position_start
            .checked_add(s.rows)
            .is_some_and(|end| end <= s.full_capacity && end <= i32::MAX as usize)
        && qsa_selection_is_dense(
            s.position_start,
            s.rows,
            s.budget_blocks,
            s.compress,
            s.capacity,
        )
        && qsa_dense_fa_layout(s.rows, s.capacity).is_some_and(|l| l.total <= s.scratch_bytes)
}

fn shape_of(gpu: &Gpu, p: &IndexedAttentionAttentionBatch<'_>) -> QsaDenseFaShape {
    QsaDenseFaShape {
        gfx1201: gpu.arch_caps.is_gfx1201(),
        format: p.format,
        n_heads: p.n_heads,
        n_kv_heads: p.n_kv_heads,
        head_dim: p.head_dim,
        rows: p.rows,
        route_rows: gpu.route_rows(p.rows),
        position_start: p.position_start,
        budget_blocks: p.budget_blocks,
        compress: p.compress,
        capacity: p.capacity,
        full_capacity: p.full_capacity,
        scratch_bytes: p.selected.buf.size(),
        recording: gpu.replay.is_recording() || gpu.graphs.capture_mode,
    }
}

/// Whether `p` (the gathered route's own batch description; `p.selected` is
/// the scratch the regions live in) takes the dense route.
pub fn qsa_dense_fa_applies(gpu: &Gpu, p: &IndexedAttentionAttentionBatch<'_>) -> bool {
    qsa_dense_fa_admits(&shape_of(gpu, p))
}

/// QSA attention for `p` as dense causal fp8 FA2 plus the output gate.
/// Requires [`qsa_dense_fa_applies`]; K/V are the caches `p` names, the query
/// rows are `p.q_with_gate` (already normalised and rotated), and the output
/// is `p.output` with the gate applied, as the gathered route writes it. The
/// scratch regions of [`qsa_dense_fa_layout`] other than the selection row are
/// overwritten.
pub fn indexed_attention_dense_fa(
    gpu: &mut Gpu,
    p: &IndexedAttentionAttentionBatch<'_>,
) -> HipResult<()> {
    if !qsa_dense_fa_applies(gpu, p) {
        return Err(HipError::new(
            0,
            "QSA dense fp8 FA: the launch is not admitted (selection is not the whole prefix)",
        ));
    }
    let wrong = |what: &str| HipError::new(0, &format!("QSA dense fp8 FA: {what}"));
    let layout =
        qsa_dense_fa_layout(p.rows, p.capacity).ok_or_else(|| wrong("scratch overflow"))?;
    if p.selected.dtype != DType::Raw
        || p.output.dtype != DType::F32
        || p.q_with_gate.dtype != DType::F32
        || p.output.numel() < p.rows * HEADS * HEAD_DIM
        || p.q_with_gate.numel() < p.rows * HEADS * HEAD_DIM * 2
    {
        return Err(wrong("operand dtype or extent"));
    }
    let end = p.position_start + p.rows;
    let q = p.selected.sub_offset(layout.q_offset, layout.q_bytes);
    let positions = p.selected.sub_offset(layout.positions_offset, p.rows * 4);
    gpu.ensure_kernel_public(MODULE, QSA_DENSE_FA_GFX1201_SRC, PACK)?;
    gpu.ensure_kernel_public(MODULE, QSA_DENSE_FA_GFX1201_SRC, GATE_MUL)?;
    let rows = i32::try_from(p.rows).map_err(|_| wrong("rows"))?;
    let position_start = i32::try_from(p.position_start).map_err(|_| wrong("position"))?;
    let mut args = KernargBlob::new();
    args.push_ptr(p.q_with_gate.buf.as_ptr());
    args.push_ptr(q.buf.as_ptr());
    // Scales follow every row's codes.
    args.push_ptr(
        unsafe { (q.buf.as_ptr() as *mut u8).add(p.rows * HEADS * HEAD_DIM) }
            as *const std::ffi::c_void,
    );
    args.push_ptr(positions.buf.as_ptr());
    args.push_i32(rows);
    args.push_i32(position_start);
    args.pad_to(16);
    gpu.launch_blob_recorded(
        PACK,
        [(p.rows * HEADS).div_ceil(8) as u32, 1, 1],
        [256, 1, 1],
        0,
        args.as_mut_slice(),
        crate::dispatch::ReplayLaunchBindings::NONE,
    )?;
    gpu.attention_fp8_e4m3_fa2_gqa_qresident_v2_q8_a3b_gfx1201(
        &q,
        p.full_keys,
        p.full_values,
        p.output,
        &positions,
        HEADS,
        KV_HEADS,
        HEAD_DIM,
        end,
        p.rows,
    )?;
    let quads = i32::try_from(p.rows * HEADS * HEAD_DIM / 4).map_err(|_| wrong("rows"))?;
    let mut args = KernargBlob::new();
    args.push_ptr(p.output.buf.as_ptr());
    args.push_ptr(p.q_with_gate.buf.as_ptr());
    args.push_i32(quads);
    args.pad_to(16);
    gpu.launch_blob_recorded(
        GATE_MUL,
        [(quads as u32).div_ceil(256), 1, 1],
        [256, 1, 1],
        0,
        args.as_mut_slice(),
        crate::dispatch::ReplayLaunchBindings::NONE,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape() -> QsaDenseFaShape {
        QsaDenseFaShape {
            gfx1201: true,
            format: QsaKvFormat::Fp8,
            n_heads: 16,
            n_kv_heads: 2,
            head_dim: 256,
            rows: 2048,
            route_rows: 2048,
            position_start: 0,
            budget_blocks: 512,
            compress: 4,
            capacity: 2051,
            full_capacity: 4096,
            scratch_bytes: 2048 * 2051 * 4,
            recording: false,
        }
    }

    #[test]
    fn whole_prompt_inside_the_budget_is_dense() {
        assert!(qsa_dense_fa_admits(&shape()));
        // The last position the selector still keeps whole: 2051 visible tokens.
        let mut s = shape();
        s.rows = 1539;
        s.position_start = 512;
        assert!(qsa_dense_fa_admits(&s));
        s.rows = 1540;
        assert!(!qsa_dense_fa_admits(&s), "2052 visible tokens drop a block");
    }

    #[test]
    fn a_chunk_ending_past_the_budget_keeps_the_gathered_route() {
        let mut s = shape();
        s.position_start = 4;
        assert!(!qsa_dense_fa_admits(&s));
        assert!(qsa_selection_is_dense(0, 2051, 512, 4, 2051));
        assert!(!qsa_selection_is_dense(0, 2052, 512, 4, 2051));
        // A capacity below the visible length truncates the selection.
        assert!(!qsa_selection_is_dense(0, 2048, 512, 4, 1024));
    }

    #[test]
    fn only_the_h16_kv2_fp8_gfx1201_prefill_shape_is_admitted() {
        let base = shape();
        let tweaks: [fn(&mut QsaDenseFaShape); 10] = [
            |s| s.gfx1201 = false,
            |s| s.format = QsaKvFormat::Q8,
            |s| s.format = QsaKvFormat::F32,
            |s| s.n_heads = 24,
            |s| s.n_kv_heads = 4,
            |s| s.head_dim = 128,
            |s| s.recording = true,
            |s| s.route_rows = QSA_DENSE_FA_MIN_ROWS - 1,
            |s| s.full_capacity = 1024,
            |s| s.scratch_bytes = 1 << 20,
        ];
        for tweak in tweaks {
            let mut s = base;
            tweak(&mut s);
            assert!(!qsa_dense_fa_admits(&s), "{s:?}");
        }
        // Decode and few-row verify never reach it.
        let mut s = base;
        s.rows = 1;
        s.route_rows = 1;
        assert!(!qsa_dense_fa_admits(&s));
    }

    #[test]
    fn scratch_regions_are_aligned_disjoint_and_fit_the_selected_scratch() {
        for (rows, capacity) in [(512usize, 2051usize), (2048, 2051), (3, 2051), (777, 2051)] {
            let l = qsa_dense_fa_layout(rows, capacity).unwrap();
            assert_eq!(l.q_offset % REGION_ALIGN, 0);
            assert_eq!(l.positions_offset % REGION_ALIGN, 0);
            assert!(l.selection_bytes >= capacity * 4);
            assert!(l.q_offset + l.q_bytes <= l.positions_offset);
            assert!(l.total <= rows * capacity * 4, "rows {rows}");
        }
    }
}
