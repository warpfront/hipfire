// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! Lane-addressed recurrent scan and rollback (HIPF-942 K2): the generic
//! gated delta rule with vector decay ([`crate::gated_delta_vector`]'s serial
//! kernel) and the depthwise causal short conv over the rows of several lanes
//! and layers in one launch each (`kernels/src/recurrent_lanes.hip`).
//!
//! A lane is one request. Its recurrent state is one slab tensor, and each
//! layer's state and conv history sit at the same byte offset in the slab of
//! every lane. Lane `i` owns rows `row0 .. row0 + rows` of the shared row
//! planes, reads its state from `src` and writes it to `dst`: in place for a
//! lane epoch scan, snapshot to live (with `rows = keep`) for the rollback of
//! a partial accept. Each lane is byte-identical to one launch of the
//! one-lane kernel over that lane's rows (after a restore copy, for a
//! rollback). The tables ride by value in the kernarg segment.

use crate::dispatch::ReplayLaunchBindings;
use crate::dispatch::{Gpu, GpuTensor};
use crate::gated_delta_vector::{
    i32_of, need, refuse, CAUSAL_CONV_ROWS_KMAX, GATED_DELTA_VECTOR_HEAD_DIM,
};
use crate::kernels::RECURRENT_LANES_SRC;
use crate::tensor_ops::{ranges_overlap, tensor_byte_range};
use hip_bridge::{HipResult, KernargBlob};

pub const RECURRENT_LANES_MODULE: &str = "recurrent_lanes";
pub const GATED_DELTA_VECTOR_LANES_SYMBOL: &str = "gated_delta_net_vector_lanes_f32";
pub const CAUSAL_CONV_LANES_SYMBOL: &str = "causal_conv_depthwise_rows_lanes_f32";
/// Lanes of one launch (`REC_LANES_MAX`); more lanes take more launches.
pub const REC_LANES_MAX: usize = 16;
/// Layers of one gated delta launch (`GDV_LAYERS_MAX`).
pub const GDV_LAYERS_MAX: usize = 24;
/// Entries (layer x plane) of one conv launch (`CCD_ENTRIES_MAX`).
pub const CONV_ENTRIES_MAX: usize = 64;

/// Value rows per gated delta workgroup (`GDV_TV`).
/// Eight rows keep 32 state floats per thread. More rows reuse each key
/// but increase register pressure and can reduce occupancy.
const GDV_TV: usize = 8;
/// Conv threads per workgroup.
const CONV_BLOCK: usize = 128;

/// One lane of a launch.
#[derive(Clone, Copy)]
pub struct RecLane<'a> {
    /// Slab the lane's state is read from.
    pub src: &'a GpuTensor,
    /// Slab the lane's state is written to (`src` for an in-place scan).
    pub dst: &'a GpuTensor,
    /// First row of the lane in the row planes.
    pub row0: usize,
    /// Rows of the lane (`keep` for a rollback), at least 1.
    pub rows: usize,
}

/// One layer of a [`GatedDeltaVectorLanes`] launch: row planes at row 0 (the
/// lane's `row0` selects its rows) and the byte offset of the layer's
/// `[H, V, K]` F32 state in each lane slab.
#[derive(Clone, Copy)]
pub struct GatedDeltaVectorLanesLayer<'a> {
    pub query: &'a GpuTensor,
    pub key: &'a GpuTensor,
    pub value: &'a GpuTensor,
    pub log_decay: &'a GpuTensor,
    pub beta: &'a GpuTensor,
    /// `None` writes no output (a rollback rebuilds only the state).
    pub output: Option<&'a GpuTensor>,
    pub state: usize,
}

/// Geometry and operands of the gated delta lanes launches. Strides in F32
/// elements, the same for every layer (see `GatedDeltaVectorLaunch`).
pub struct GatedDeltaVectorLanes<'a> {
    pub layers: &'a [GatedDeltaVectorLanesLayer<'a>],
    pub lanes: &'a [RecLane<'a>],
    pub n_heads: usize,
    pub qk_group: usize,
    pub head_dim: usize,
    pub decay_per_key: bool,
    pub round_out_bf16: bool,
    pub q_row_stride: usize,
    pub k_row_stride: usize,
    pub v_row_stride: usize,
    pub decay_row_stride: usize,
    pub beta_row_stride: usize,
    pub out_row_stride: usize,
    pub state_head_stride: usize,
    pub state_row_stride: usize,
}

/// One entry (a layer's plane) of a [`CausalConvLanes`] launch.
#[derive(Clone, Copy)]
pub struct CausalConvLanesEntry<'a> {
    /// Raw input rows at row 0 (the lane's `row0` selects its rows).
    pub input: &'a GpuTensor,
    /// `(output rows, weights)`; `None` writes only the history (rollback).
    pub output: Option<(&'a GpuTensor, &'a GpuTensor)>,
    /// Byte offset of the `[K-1, C]` raw history in each lane slab.
    pub hist: usize,
}

/// Geometry and operands of the conv lanes launches (F32 elements; see
/// `CausalConvRowsGeom`). Every entry has the same geometry.
pub struct CausalConvLanes<'a> {
    pub entries: &'a [CausalConvLanesEntry<'a>],
    pub lanes: &'a [RecLane<'a>],
    pub n_channels: usize,
    pub ksize: usize,
    pub in_row_stride: usize,
    pub out_row_stride: usize,
    pub w_ch_stride: usize,
    pub w_tap_stride: usize,
    pub hist_tap_stride: usize,
    pub apply_silu: bool,
    pub round_bf16: bool,
}

/// Lanes run concurrently: each lane has rows, and no lane writes a slab
/// another lane reads or writes, or (`outputs`) a row another lane writes.
pub fn check_lanes(what: &str, lanes: &[RecLane<'_>], outputs: bool) -> HipResult<()> {
    if lanes.is_empty() {
        return Err(refuse(format!("{what}: no lanes")));
    }
    let slab = |t: &GpuTensor| tensor_byte_range(t, t.buf.size());
    for (i, a) in lanes.iter().enumerate() {
        if a.rows == 0 {
            return Err(refuse(format!("{what}: lane {i} has no rows")));
        }
        let (src, dst) = (slab(a.src), slab(a.dst));
        if src != dst && ranges_overlap(src, dst) {
            return Err(refuse(format!("{what}: lane {i} slabs partially overlap")));
        }
        for (j, b) in lanes.iter().enumerate().skip(i + 1) {
            let other = slab(b.dst);
            if ranges_overlap(dst, other)
                || ranges_overlap(dst, slab(b.src))
                || ranges_overlap(other, src)
            {
                return Err(refuse(format!("{what}: lanes {i} and {j} share a slab")));
            }
            if outputs && a.row0 < b.row0 + b.rows && b.row0 < a.row0 + a.rows {
                return Err(refuse(format!(
                    "{what}: lanes {i} and {j} write the same rows"
                )));
            }
        }
    }
    Ok(())
}

/// Each slab of every lane holds `offset + bytes`.
fn check_slabs(what: &str, lanes: &[RecLane<'_>], offset: usize, bytes: usize) -> HipResult<()> {
    let end = offset
        .checked_add(bytes)
        .ok_or_else(|| refuse(format!("{what}: slab extent overflow")))?;
    for (i, lane) in lanes.iter().enumerate() {
        for slab in [lane.src, lane.dst] {
            if slab.buf.size() < end {
                return Err(refuse(format!(
                    "{what}: lane {i} slab holds {} B, needs {end} B",
                    slab.buf.size()
                )));
            }
        }
    }
    Ok(())
}

fn push_lanes(b: &mut KernargBlob, lanes: &[RecLane<'_>]) -> HipResult<()> {
    let ptr = |t: &GpuTensor| t.buf.as_ptr() as u64;
    for i in 0..REC_LANES_MAX {
        b.push_u64(lanes.get(i).map_or(0, |l| ptr(l.src)));
    }
    for i in 0..REC_LANES_MAX {
        b.push_u64(lanes.get(i).map_or(0, |l| ptr(l.dst)));
    }
    for i in 0..REC_LANES_MAX {
        b.push_i32(
            lanes
                .get(i)
                .map_or(Ok(0), |l| i32_of(l.row0, "lane row0"))?,
        );
    }
    for i in 0..REC_LANES_MAX {
        b.push_i32(
            lanes
                .get(i)
                .map_or(Ok(0), |l| i32_of(l.rows, "lane rows"))?,
        );
    }
    Ok(())
}

impl Gpu {
    /// Gated delta rule (vector decay, head_dim 128) over every layer x lane
    /// of `p`: at most [`GDV_LAYERS_MAX`] layers and [`REC_LANES_MAX`] lanes
    /// per launch. Grid `(n_heads, 16, lanes * layers)`, block 32.
    pub fn gated_delta_net_vector_lanes_f32(
        &mut self,
        p: &GatedDeltaVectorLanes<'_>,
    ) -> HipResult<()> {
        let what = "gated_delta_net_vector_lanes_f32";
        let d = GATED_DELTA_VECTOR_HEAD_DIM;
        if p.head_dim != d {
            return Err(refuse(format!(
                "{what}: head_dim {} unsupported (specialized for {d})",
                p.head_dim
            )));
        }
        if p.n_heads == 0 || p.qk_group == 0 || p.n_heads % p.qk_group != 0 {
            return Err(refuse(format!(
                "{what}: n_heads {} not divisible by qk_group {}",
                p.n_heads, p.qk_group
            )));
        }
        if p.state_row_stride < d || p.state_head_stride < d * p.state_row_stride {
            return Err(refuse(format!("{what}: state strides overlap rows/heads")));
        }
        if p.layers.is_empty() {
            return Err(refuse(format!("{what}: no layers")));
        }
        check_lanes(what, p.lanes, p.layers.iter().any(|l| l.output.is_some()))?;
        let rows = p.lanes.iter().map(|l| l.row0 + l.rows).max().unwrap_or(0);
        let hq = p.n_heads / p.qk_group;
        let decay_extent = if p.decay_per_key {
            p.n_heads * d
        } else {
            p.n_heads
        };
        let state_bytes =
            4 * ((p.n_heads - 1) * p.state_head_stride + (d - 1) * p.state_row_stride + d);
        for l in p.layers {
            need(l.query, "query", rows, p.q_row_stride, hq * d)?;
            need(l.key, "key", rows, p.k_row_stride, hq * d)?;
            need(l.value, "value", rows, p.v_row_stride, p.n_heads * d)?;
            need(
                l.log_decay,
                "log_decay",
                rows,
                p.decay_row_stride,
                decay_extent,
            )?;
            need(l.beta, "beta", rows, p.beta_row_stride, p.n_heads)?;
            if let Some(out) = l.output {
                need(out, "output", rows, p.out_row_stride, p.n_heads * d)?;
            }
            check_slabs(what, p.lanes, l.state, state_bytes)?;
        }
        let scalars = [
            i32_of(p.n_heads, "n_heads")?,
            i32_of(p.qk_group, "qk_group")?,
            p.decay_per_key as i32,
            p.round_out_bf16 as i32,
            i32_of(p.q_row_stride, "q_row_stride")?,
            i32_of(p.k_row_stride, "k_row_stride")?,
            i32_of(p.v_row_stride, "v_row_stride")?,
            i32_of(p.decay_row_stride, "decay_row_stride")?,
            i32_of(p.beta_row_stride, "beta_row_stride")?,
            i32_of(p.out_row_stride, "out_row_stride")?,
            i32_of(p.state_head_stride, "state_head_stride")?,
            i32_of(p.state_row_stride, "state_row_stride")?,
        ];
        self.bind_thread()?;
        self.ensure_kernel(
            RECURRENT_LANES_MODULE,
            RECURRENT_LANES_SRC,
            GATED_DELTA_VECTOR_LANES_SYMBOL,
        )?;
        let ptr = |t: &GpuTensor| t.buf.as_ptr() as u64;
        for layers in p.layers.chunks(GDV_LAYERS_MAX) {
            for lanes in p.lanes.chunks(REC_LANES_MAX) {
                let mut b = KernargBlob::with_capacity(1792);
                let planes: [&dyn Fn(&GatedDeltaVectorLanesLayer<'_>) -> u64; 7] = [
                    &|l| ptr(l.query),
                    &|l| ptr(l.key),
                    &|l| ptr(l.value),
                    &|l| ptr(l.log_decay),
                    &|l| ptr(l.beta),
                    &|l| l.output.map_or(0, ptr),
                    &|l| l.state as u64,
                ];
                for plane in planes {
                    for i in 0..GDV_LAYERS_MAX {
                        b.push_u64(layers.get(i).map_or(0, plane));
                    }
                }
                push_lanes(&mut b, lanes)?;
                b.push_i32(lanes.len() as i32);
                for v in scalars {
                    b.push_i32(v);
                }
                b.pad_to(8);
                let items = u32::try_from(lanes.len() * layers.len())
                    .map_err(|_| refuse(format!("{what}: grid z overflow")))?;
                self.launch_blob_recorded(
                    GATED_DELTA_VECTOR_LANES_SYMBOL,
                    [p.n_heads as u32, (d / GDV_TV) as u32, items],
                    [32, 1, 1],
                    0,
                    b.as_mut_slice(),
                    ReplayLaunchBindings::NONE,
                )?;
            }
        }
        Ok(())
    }

    /// Depthwise causal conv (optional SiLU and BF16 output rounding) over
    /// every entry x lane of `p`, one row chunk per lane: at most
    /// [`CONV_ENTRIES_MAX`] entries and [`REC_LANES_MAX`] lanes per launch.
    /// Grid `(ceil(C / 128), lanes, entries)`, block 128.
    pub fn causal_conv_depthwise_rows_lanes_f32(
        &mut self,
        p: &CausalConvLanes<'_>,
    ) -> HipResult<()> {
        let what = "causal_conv_depthwise_rows_lanes_f32";
        if p.ksize < 2 || p.ksize > CAUSAL_CONV_ROWS_KMAX {
            return Err(refuse(format!(
                "{what}: ksize {} outside 2..={CAUSAL_CONV_ROWS_KMAX}",
                p.ksize
            )));
        }
        if p.entries.is_empty() || p.n_channels == 0 {
            return Err(refuse(format!("{what}: no entries or channels")));
        }
        check_lanes(what, p.lanes, p.entries.iter().any(|e| e.output.is_some()))?;
        let rows = p.lanes.iter().map(|l| l.row0 + l.rows).max().unwrap_or(0);
        let km1 = p.ksize - 1;
        let hist_bytes = 4 * ((km1 - 1) * p.hist_tap_stride + p.n_channels);
        for e in p.entries {
            need(e.input, "conv input", rows, p.in_row_stride, p.n_channels)?;
            if let Some((out, weight)) = e.output {
                need(out, "conv output", rows, p.out_row_stride, p.n_channels)?;
                need(
                    weight,
                    "conv weight",
                    p.n_channels,
                    p.w_ch_stride,
                    km1 * p.w_tap_stride + 1,
                )?;
            }
            check_slabs(what, p.lanes, e.hist, hist_bytes)?;
        }
        let scalars = [
            i32_of(p.n_channels, "n_channels")?,
            i32_of(p.ksize, "ksize")?,
            i32_of(p.in_row_stride, "in_row_stride")?,
            i32_of(p.out_row_stride, "out_row_stride")?,
            i32_of(p.w_ch_stride, "w_ch_stride")?,
            i32_of(p.w_tap_stride, "w_tap_stride")?,
            i32_of(p.hist_tap_stride, "hist_tap_stride")?,
            p.apply_silu as i32,
            p.round_bf16 as i32,
        ];
        self.bind_thread()?;
        self.ensure_kernel(
            RECURRENT_LANES_MODULE,
            RECURRENT_LANES_SRC,
            CAUSAL_CONV_LANES_SYMBOL,
        )?;
        let ptr = |t: &GpuTensor| t.buf.as_ptr() as u64;
        let blocks = p.n_channels.div_ceil(CONV_BLOCK) as u32;
        for entries in p.entries.chunks(CONV_ENTRIES_MAX) {
            for lanes in p.lanes.chunks(REC_LANES_MAX) {
                let mut b = KernargBlob::with_capacity(2560);
                let planes: [&dyn Fn(&CausalConvLanesEntry<'_>) -> u64; 4] = [
                    &|e| ptr(e.input),
                    &|e| e.output.map_or(0, |(out, _)| ptr(out)),
                    &|e| e.output.map_or(0, |(_, weight)| ptr(weight)),
                    &|e| e.hist as u64,
                ];
                for plane in planes {
                    for i in 0..CONV_ENTRIES_MAX {
                        b.push_u64(entries.get(i).map_or(0, plane));
                    }
                }
                push_lanes(&mut b, lanes)?;
                for v in scalars {
                    b.push_i32(v);
                }
                b.pad_to(8);
                self.launch_blob_recorded(
                    CAUSAL_CONV_LANES_SYMBOL,
                    [blocks, lanes.len() as u32, entries.len() as u32],
                    [CONV_BLOCK as u32, 1, 1],
                    0,
                    b.as_mut_slice(),
                    ReplayLaunchBindings::NONE,
                )?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The table sizes the launchers write must be the kernel's: a drift
    /// moves every kernarg after the first table.
    #[test]
    fn table_sizes_match_the_kernel_source() {
        for (name, value) in [
            ("REC_LANES_MAX", REC_LANES_MAX),
            ("GDV_LAYERS_MAX", GDV_LAYERS_MAX),
            ("CCD_ENTRIES_MAX", CONV_ENTRIES_MAX),
            ("GDV_TV", GDV_TV),
        ] {
            let define = format!("#define {name} {value}\n");
            assert!(
                RECURRENT_LANES_SRC.contains(&define),
                "kernel lacks `{define}`"
            );
        }
    }
}
