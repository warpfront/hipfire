// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! Verify rollback of the GDN state of every lane in one step (HIPF-942, HIPF-917 K2).
//!
//! A lane that keeps `keep` of its `rows` verify rows re-runs the captured recurrence of the
//! kept rows from its pre-verify ring slot (the Qwen4 capture ring: for one lane
//! `gated_delta_rollback_layers`, or the residual restore and `gated_delta_rollback_layers_ef`
//! for Q8Ef) and repairs the rest of its state with region copies. [`execute_gdn_rollback`]
//! does this for every lane at once: one copy launch for each 64 regions of all lanes, one
//! BF16-rounding copy launch for each 64 rounded regions, then one recurrence launch for each
//! [`GDN_ROLLBACK_LANES_MAX`] lanes over every layer. The ring and residual bytes are those of
//! the per-lane calls.

use crate::types::DispatchError;
pub use rdna_compute::tensor_ops::GDN_ROLLBACK_LANES_MAX;
use rdna_compute::tensor_ops::{
    gated_delta_rollback_lanes, CopyRegion, GatedDeltaRollbackLane, GatedDeltaRollbackLanes,
    GdnStateFormat,
};
use rdna_compute::{Gpu, GpuTensor};

/// One lane of a [`GdnRollbackOp`].
pub struct GdnRollbackLane<'a> {
    /// The lane's recurrence replay: table, residual pointers (Q8Ef), rows, keep, slots and
    /// the position of the last kept row.
    pub recurrence: GatedDeltaRollbackLane<'a>,
    /// Byte copies that run before the recurrence: for Q8Ef the entry residual of each layer
    /// into its live plane (the replay starts from it), and every other state repair of the
    /// lane (convolution history from the snapshot, selections, ...). A copy must not write
    /// a captured recurrence input or a ring slot that the replay reads.
    pub copies: &'a [CopyRegion<'a>],
    /// F32 rows copied through BF16 rounding (`copy_regions_bf16`): the convolution history
    /// slots that the kept rows replace. The same rule as for `copies` applies.
    pub rounded: &'a [CopyRegion<'a>],
}

/// Lanes share geometry, format and the `discard` output. Each lane needs exclusive
/// writable scratch for `recurrence.table` and Q8Ef `recurrence.residuals`. These
/// tables must not overlap each other, layer state, `discard` or any copy range.
/// Lanes never share a ring, residual plane or copy destination.
pub struct GdnRollbackOp<'a> {
    pub lanes: &'a [GdnRollbackLane<'a>],
    /// Scratch for the gfx942 F32 fallback, at least `[max keep, value_heads * 128]` F32.
    pub discard: &'a GpuTensor,
    pub format: GdnStateFormat,
    pub layers: usize,
    pub qkv_width: usize,
    pub key_heads: usize,
    pub value_heads: usize,
}

/// Validates the recurrence, then runs the copies of every lane and the recurrence replay of
/// every lane and layer.
pub fn execute_gdn_rollback(gpu: &mut Gpu, op: &GdnRollbackOp<'_>) -> Result<(), DispatchError> {
    let hip = |what: &'static str| {
        move |e: hip_bridge::HipError| DispatchError::Hip(format!("gdn rollback {what}: {e}"))
    };
    let lanes: Vec<GatedDeltaRollbackLane<'_>> = op.lanes.iter().map(|l| l.recurrence).collect();
    let recurrence = GatedDeltaRollbackLanes {
        lanes: &lanes,
        discard: op.discard,
        format: op.format,
        layers: op.layers,
        qkv_width: op.qkv_width,
        key_heads: op.key_heads,
        value_heads: op.value_heads,
    };
    let copies: Vec<CopyRegion<'_>> = op.lanes.iter().flat_map(|l| l.copies).copied().collect();
    let rounded: Vec<CopyRegion<'_>> = op.lanes.iter().flat_map(|l| l.rounded).copied().collect();
    gated_delta_rollback_lanes(gpu, &recurrence, &copies, &rounded).map_err(hip("grouped replay"))
}
