// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! Two-launch replay of Qwen3.5's accepted GDN tape rows over lanes x layers.

use crate::pipeline::batched_deltanet::GdnTapeView;
use crate::types::DispatchError;
use rdna_compute::dflash_gdn_replay::{
    table_bytes, DflashReplayPreLayer, GdnLayerTable, GdnLayerTableFrom,
};
use rdna_compute::gdn_tape_lanes::{DflashReplayPreTapeLaneFrom, GdnLayerTapeLaneFrom};
use rdna_compute::{Gpu, GpuTensor};
use std::mem::{align_of, size_of};

const HEAD_DIM: usize = 128;
const MAX_KEEP: usize = rdna_compute::dflash_gdn_replay::DFLASH_GDN_REPLAY_MAX_STEPS;
const CONV_HISTORY: usize = 3;
const MAX_GRID_ROWS: usize = 65_535;

/// One lane's snapshot or live Q8 GDN state.
#[derive(Clone, Copy)]
pub struct GdnTapeRollbackState<'a> {
    pub conv_states: &'a [GpuTensor],
    pub s_q8: &'a [GpuTensor],
    pub s_scales: &'a [GpuTensor],
    /// Empty when the model does not use F16 error feedback; otherwise one tensor per layer.
    pub ef_residuals: &'a [GpuTensor],
}

/// The tape and entry/live state for one lane. Its state buffers must not alias
/// another lane's live state or convolution ring.
pub struct GdnTapeRollbackLane<'a> {
    pub tape: GdnTapeView<'a>,
    pub snapshot: GdnTapeRollbackState<'a>,
    pub live: GdnTapeRollbackState<'a>,
    pub keep: usize,
}

/// One rollback of all lanes and GDN layers. Table and scratch tensors are
/// caller-owned and must remain alive through both launches.
pub struct GdnTapeRollbackOp<'a> {
    pub lanes: &'a [GdnTapeRollbackLane<'a>],
    /// Shared convolution weights, one per GDN layer.
    pub conv_weights: &'a [GpuTensor],
    /// Four contiguous F32 regions: q, k, v and unused GDN output.
    pub scratch: &'a GpuTensor,
    pub pre_table: &'a GpuTensor,
    pub gdn_table: &'a GpuTensor,
    pub layers: usize,
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_head_dim: usize,
    pub value_head_dim: usize,
    pub norm_eps: f32,
}

#[derive(Clone, Copy)]
struct DeviceRange {
    start: usize,
    end: usize,
}

fn invalid(what: &'static str) -> DispatchError {
    DispatchError::Hip(format!("gdn tape rollback: {what}"))
}

fn device_range(
    t: &GpuTensor,
    bytes: usize,
    what: &'static str,
) -> Result<DeviceRange, DispatchError> {
    if bytes == 0 || bytes > t.buf.size() {
        return Err(invalid(what));
    }
    let start = t.buf.as_ptr() as usize;
    let end = start
        .checked_add(bytes)
        .ok_or_else(|| invalid("device range overflow"))?;
    if start == 0 {
        return Err(invalid("null device pointer"));
    }
    Ok(DeviceRange { start, end })
}

fn disjoint(ranges: &mut [DeviceRange]) -> Result<(), DispatchError> {
    ranges.sort_unstable_by_key(|r| r.start);
    for pair in ranges.windows(2) {
        if pair[0].end > pair[1].start {
            return Err(invalid("writable buffers overlap"));
        }
    }
    Ok(())
}

fn no_write_alias(writes: &[DeviceRange], reads: &mut [DeviceRange]) -> Result<(), DispatchError> {
    reads.sort_unstable_by_key(|r| r.start);
    let mut w = 0;
    for r in reads {
        while w < writes.len() && writes[w].end <= r.start {
            w += 1;
        }
        if w < writes.len() && writes[w].start < r.end {
            return Err(invalid("read and write buffers overlap"));
        }
    }
    Ok(())
}

fn checked_bytes(count: usize, width: usize, what: &'static str) -> Result<usize, DispatchError> {
    count.checked_mul(width).ok_or_else(|| invalid(what))
}

struct Tables {
    pre: Vec<DflashReplayPreTapeLaneFrom>,
    gdn: Vec<GdnLayerTapeLaneFrom>,
    total_frames: usize,
    max_keep: usize,
    key_dim: usize,
    value_dim: usize,
    qkv_dim: usize,
}

fn make_tables(op: &GdnTapeRollbackOp<'_>) -> Result<Tables, DispatchError> {
    let lanes = op.lanes.len();
    let layers = op.layers;
    if lanes == 0 || layers == 0 || op.conv_weights.len() != layers {
        return Err(invalid(
            "lane and layer counts must be nonzero and match weights",
        ));
    }
    if op.key_head_dim != HEAD_DIM || op.value_head_dim != HEAD_DIM {
        return Err(invalid("head dimensions must both be 128"));
    }
    if op.key_heads == 0 || op.value_heads == 0 || op.value_heads % op.key_heads != 0 {
        return Err(invalid("invalid GQA head counts"));
    }
    let key_dim = checked_bytes(op.key_heads, HEAD_DIM, "key dimension overflow")?;
    let value_dim = checked_bytes(op.value_heads, HEAD_DIM, "value dimension overflow")?;
    let qkv_dim = key_dim
        .checked_mul(2)
        .and_then(|n| n.checked_add(value_dim))
        .ok_or_else(|| invalid("QKV dimension overflow"))?;
    let row_count = lanes
        .checked_mul(layers)
        .ok_or_else(|| invalid("lane-layer row count overflow"))?;
    if row_count > MAX_GRID_ROWS
        || [lanes, layers, op.key_heads, op.value_heads, qkv_dim]
            .into_iter()
            .any(|n| n > i32::MAX as usize)
    {
        return Err(invalid(
            "lane-layer geometry exceeds kernel grid or scalar limits",
        ));
    }

    let max_keep = op.lanes.iter().map(|lane| lane.keep).max().unwrap_or(0);
    if !(1..=MAX_KEEP).contains(&max_keep) {
        return Err(invalid("keep must be in 1..=16"));
    }
    let mut total_keep = 0usize;
    for lane in op.lanes {
        if lane.tape.max_n == 0
            || lane.keep == 0
            || lane.keep > lane.tape.max_n
            || lane.keep > MAX_KEEP
        {
            return Err(invalid(
                "lane keep exceeds its tape rows or 16-step kernel limit",
            ));
        }
        if lane.tape.qkv_dim != qkv_dim
            || lane.tape.qkv_bufs.len() != layers
            || lane.tape.alpha_bufs.len() != layers
            || lane.tape.beta_bufs.len() != layers
            || lane.snapshot.conv_states.len() != layers
            || lane.snapshot.s_q8.len() != layers
            || lane.snapshot.s_scales.len() != layers
            || lane.live.conv_states.len() != layers
            || lane.live.s_q8.len() != layers
            || lane.live.s_scales.len() != layers
        {
            return Err(invalid("lane tape or state layer count does not match"));
        }
        if lane.snapshot.ef_residuals.len() != lane.live.ef_residuals.len()
            || !(lane.snapshot.ef_residuals.is_empty()
                || lane.snapshot.ef_residuals.len() == layers)
        {
            return Err(invalid(
                "snapshot and live EF planes must both be absent or have one row per layer",
            ));
        }
        total_keep = total_keep
            .checked_add(lane.keep)
            .ok_or_else(|| invalid("frame count overflow"))?;
    }
    let total_frames = checked_bytes(total_keep, layers, "frame count overflow")?;
    if total_frames > u32::MAX as usize {
        return Err(invalid("reserved frame count exceeds u32"));
    }

    let scratch_elems = checked_bytes(row_count, max_keep, "scratch extent overflow")?
        .checked_mul(value_dim)
        .ok_or_else(|| invalid("scratch extent overflow"))?;
    let region_bytes = checked_bytes(
        scratch_elems,
        size_of::<f32>(),
        "scratch byte extent overflow",
    )?;
    let scratch_bytes = checked_bytes(region_bytes, 4, "scratch byte extent overflow")?;
    let scratch_range = device_range(op.scratch, scratch_bytes, "scratch buffer is too small")?;
    if scratch_range.start % 16 != 0 {
        return Err(invalid(
            "scratch buffer must be 16-byte aligned for float4 accesses",
        ));
    }
    let pre_bytes = checked_bytes(
        row_count,
        size_of::<DflashReplayPreTapeLaneFrom>(),
        "preamble table extent overflow",
    )?;
    let gdn_bytes = checked_bytes(
        row_count,
        size_of::<GdnLayerTapeLaneFrom>(),
        "recurrence table extent overflow",
    )?;
    let pre_range = device_range(
        op.pre_table,
        pre_bytes,
        "preamble table buffer is too small",
    )?;
    let gdn_range = device_range(
        op.gdn_table,
        gdn_bytes,
        "recurrence table buffer is too small",
    )?;
    if pre_range.start % align_of::<DflashReplayPreTapeLaneFrom>() != 0
        || gdn_range.start % align_of::<GdnLayerTapeLaneFrom>() != 0
    {
        return Err(invalid("table buffers are misaligned"));
    }

    let mut writes = Vec::with_capacity(row_count * 3 + 3);
    writes.extend([scratch_range, pre_range, gdn_range]);
    let mut reads = Vec::with_capacity(row_count * 8);
    let conv_bytes = checked_bytes(
        qkv_dim,
        CONV_HISTORY * size_of::<f32>(),
        "convolution extent overflow",
    )?;
    let state_bytes = checked_bytes(value_dim, HEAD_DIM, "state extent overflow")?;
    let scales_bytes = checked_bytes(value_dim, size_of::<f32>(), "scale extent overflow")?;
    let ef_bytes = checked_bytes(state_bytes, size_of::<u16>(), "EF extent overflow")?;
    let weight_bytes = checked_bytes(
        qkv_dim,
        4 * size_of::<f32>(),
        "convolution weight extent overflow",
    )?;
    for weight in op.conv_weights {
        reads.push(device_range(
            weight,
            weight_bytes,
            "convolution weights are too small",
        )?);
    }
    for lane in op.lanes {
        let lane_qkv_bytes = checked_bytes(
            lane.tape.max_n,
            checked_bytes(qkv_dim, size_of::<f32>(), "QKV row extent overflow")?,
            "QKV tape extent overflow",
        )?;
        let lane_gate_bytes = checked_bytes(
            lane.tape.max_n,
            checked_bytes(op.value_heads, size_of::<f32>(), "gate row extent overflow")?,
            "gate tape extent overflow",
        )?;
        for layer in 0..layers {
            reads.push(device_range(
                &lane.tape.qkv_bufs[layer],
                lane_qkv_bytes,
                "QKV tape is too small",
            )?);
            reads.push(device_range(
                &lane.tape.alpha_bufs[layer],
                lane_gate_bytes,
                "alpha tape is too small",
            )?);
            reads.push(device_range(
                &lane.tape.beta_bufs[layer],
                lane_gate_bytes,
                "beta tape is too small",
            )?);
            reads.push(device_range(
                &lane.snapshot.conv_states[layer],
                conv_bytes,
                "snapshot convolution ring is too small",
            )?);
            reads.push(device_range(
                &lane.snapshot.s_q8[layer],
                state_bytes,
                "snapshot Q8 state is too small",
            )?);
            reads.push(device_range(
                &lane.snapshot.s_scales[layer],
                scales_bytes,
                "snapshot state scales are too small",
            )?);
            if !lane.snapshot.ef_residuals.is_empty() {
                reads.push(device_range(
                    &lane.snapshot.ef_residuals[layer],
                    ef_bytes,
                    "snapshot EF plane is too small",
                )?);
            }
            writes.push(device_range(
                &lane.live.conv_states[layer],
                conv_bytes,
                "live convolution ring is too small",
            )?);
            writes.push(device_range(
                &lane.live.s_q8[layer],
                state_bytes,
                "live Q8 state is too small",
            )?);
            writes.push(device_range(
                &lane.live.s_scales[layer],
                scales_bytes,
                "live state scales are too small",
            )?);
            if !lane.live.ef_residuals.is_empty() {
                writes.push(device_range(
                    &lane.live.ef_residuals[layer],
                    ef_bytes,
                    "live EF plane is too small",
                )?);
            }
        }
    }
    disjoint(&mut writes)?;
    no_write_alias(&writes, &mut reads)?;

    let mut pre = Vec::with_capacity(row_count);
    let mut gdn = Vec::with_capacity(row_count);
    let scratch_base = op.scratch.buf.as_ptr() as usize;
    let region_elems = scratch_elems;
    let mut frame_prefix = 0usize;
    for (lane_idx, lane) in op.lanes.iter().enumerate() {
        let lane_frames = checked_bytes(layers, lane.keep, "lane frame count overflow")?;
        for layer in 0..layers {
            let row = lane_idx * layers + layer;
            let row_offset = checked_bytes(row, max_keep, "scratch row offset overflow")?
                .checked_mul(value_dim)
                .ok_or_else(|| invalid("scratch row offset overflow"))?;
            let q = scratch_base
                .checked_add(row_offset * 4)
                .ok_or_else(|| invalid("scratch pointer overflow"))?;
            let k = scratch_base
                .checked_add(region_elems * 4 + row_offset * 4)
                .ok_or_else(|| invalid("scratch pointer overflow"))?;
            let v = scratch_base
                .checked_add(region_elems * 8 + row_offset * 4)
                .ok_or_else(|| invalid("scratch pointer overflow"))?;
            let output = scratch_base
                .checked_add(region_elems * 12 + row_offset * 4)
                .ok_or_else(|| invalid("scratch pointer overflow"))?;
            pre.push(DflashReplayPreTapeLaneFrom {
                base: DflashReplayPreLayer {
                    qkv_tape: lane.tape.qkv_bufs[layer].buf.as_ptr() as u64,
                    conv_w: op.conv_weights[layer].buf.as_ptr() as u64,
                    conv_state: lane.live.conv_states[layer].buf.as_ptr() as u64,
                    v_out: v as u64,
                    q_dst: q as u64,
                    k_dst: k as u64,
                },
                conv_state_src: lane.snapshot.conv_states[layer].buf.as_ptr() as u64,
                lane_steps: lane.keep as u32,
                lane_pad: 0,
            });
            gdn.push(GdnLayerTapeLaneFrom {
                base: GdnLayerTableFrom {
                    base: GdnLayerTable {
                        q: q as u64,
                        k: k as u64,
                        v: v as u64,
                        gate: lane.tape.alpha_bufs[layer].buf.as_ptr() as u64,
                        beta: lane.tape.beta_bufs[layer].buf.as_ptr() as u64,
                        s_q8: lane.live.s_q8[layer].buf.as_ptr() as u64,
                        s_scales: lane.live.s_scales[layer].buf.as_ptr() as u64,
                        output: output as u64,
                        ef: lane
                            .live
                            .ef_residuals
                            .get(layer)
                            .map_or(0, |t| t.buf.as_ptr() as u64),
                    },
                    s_q8_src: lane.snapshot.s_q8[layer].buf.as_ptr() as u64,
                    s_scales_src: lane.snapshot.s_scales[layer].buf.as_ptr() as u64,
                    ef_src: lane
                        .snapshot
                        .ef_residuals
                        .get(layer)
                        .map_or(0, |t| t.buf.as_ptr() as u64),
                },
                lane_tokens: lane.keep as u32,
                lane_frame_off: (frame_prefix + layer * lane.keep) as u32,
            });
        }
        frame_prefix += lane_frames;
    }
    Ok(Tables {
        pre,
        gdn,
        total_frames,
        max_keep,
        key_dim,
        value_dim,
        qkv_dim,
    })
}

/// Validate every table and extent before uploading pointers or mutating state,
/// then launch the tape preamble and Q8 recurrence once each.
pub fn execute_gdn_tape_rollback(
    gpu: &mut Gpu,
    op: &GdnTapeRollbackOp<'_>,
) -> Result<(), DispatchError> {
    let tables = make_tables(op)?;
    gpu.check_gdn_tape_rollback_context()
        .map_err(|e| DispatchError::Hip(format!("gdn tape rollback: admission: {e}")))?;
    let pre_bytes = table_bytes(&tables.pre);
    let gdn_bytes = table_bytes(&tables.gdn);
    gpu.ensure_gdn_tape_rollback_lanes()
        .map_err(|e| DispatchError::Hip(format!("gdn tape rollback: compile kernels: {e}")))?;
    gpu.upload_gdn_tape_rollback_tables(op.pre_table, pre_bytes, op.gdn_table, gdn_bytes)
        .map_err(|e| DispatchError::Hip(format!("gdn tape rollback: upload tables: {e}")))?;
    // SAFETY: make_tables checks row and frame limits, table and scratch
    // alignment, buffer extents, and writable aliases before any upload.
    unsafe {
        gpu.gdn_tape_rollback_lanes(
            op.pre_table.buf.as_ptr(),
            op.gdn_table.buf.as_ptr(),
            op.lanes.len(),
            op.layers,
            op.value_heads,
            op.key_heads,
            tables.key_dim,
            tables.value_dim,
            tables.qkv_dim,
            tables.max_keep,
            tables.total_frames,
            1.0 / (op.key_head_dim as f32).sqrt(),
            op.norm_eps,
        )
    }
    .map_err(|e| DispatchError::Hip(format!("gdn tape rollback: launch kernels: {e}")))
}
