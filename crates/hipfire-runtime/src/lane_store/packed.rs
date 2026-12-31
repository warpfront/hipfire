// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel

//! Compact descriptor lanes with per-window snapshots and a device head.

use super::{EpochRecipe, LaneCapture, LaneRows, LaneStateFamily, MeshFamily, Result};
use rdna_compute::tensor_ops::{argmax_f32, ArgmaxF32};
use rdna_compute::{DType, Gpu, GpuTensor};

/// Bindings for the target program. The store supplies the AR head; the
/// target supplies its verify head and owns the rollback tape.
pub trait PackedTarget: LaneStateFamily + MeshFamily {
    fn bind_rows(&mut self, rows: &LaneRows<'_>, n: usize) -> Result<()>;
    fn verify_buffers(&mut self, gpu: &mut Gpu, n: usize) -> Result<GpuTensor>;
    fn forward(&mut self, gpu: &mut Gpu, tokens: &[u32], hidden: Option<&GpuTensor>) -> Result<()>;
    fn readout(&mut self, gpu: &mut Gpu, n: usize, logits: &GpuTensor) -> Result<()>;
    fn picks(&mut self, gpu: &mut Gpu, n: usize) -> Result<Vec<u32>>;
    fn singleton(
        &mut self,
        gpu: &mut Gpu,
        lane: usize,
        token: u32,
        position: usize,
    ) -> Result<&GpuTensor>;
}

pub fn verify(
    target: &mut impl PackedTarget,
    gpu: &mut Gpu,
    tokens: &[u32],
    rows: &LaneRows<'_>,
) -> Result<Vec<u32>> {
    let LaneCapture::Hidden(hidden) = rows.capture else {
        return Err("packed verify requires feature capture".into());
    };
    let n = tokens.len();
    target.bind_rows(rows, n)?;
    let logits = target.verify_buffers(gpu, n)?;
    let row_slot = rows.row_slot.ok_or("packed verify requires slot indices")?;
    verify_rows(
        row_slot,
        (target, gpu),
        |(target, gpu), lane| target.prepare_window_lane(gpu, lane),
        |(target, gpu)| {
            target.forward(gpu, tokens, Some(hidden))?;
            target.readout(gpu, n, &logits)?;
            target.picks(gpu, n)
        },
    )
}

fn verify_rows<T>(
    row_slot: &[usize],
    mut ctx: T,
    mut prepare: impl FnMut(&mut T, usize) -> Result<()>,
    forward: impl FnOnce(T) -> Result<Vec<u32>>,
) -> Result<Vec<u32>> {
    for block in row_slot.chunk_by(|a, b| a == b) {
        prepare(&mut ctx, block[0])?;
    }
    forward(ctx)
}

pub fn decode(
    target: &mut impl PackedTarget,
    gpu: &mut Gpu,
    tokens: &[u32],
    rows: &LaneRows<'_>,
) -> Result<()> {
    let LaneCapture::Head { output, .. } = rows.capture else {
        return Err("packed decode requires a head".into());
    };
    let n = tokens.len();
    let vocab = target.vocab_size();
    let logits = output.logits.try_sub_offset(0, n * vocab)?;
    run_decode_recipe(
        rows.recipe,
        tokens,
        rows.positions,
        rows.row_slot,
        (target, &mut *gpu),
        |(target, gpu), row, lane, token, pos| {
            let src = target.singleton(gpu, lane, token, pos)?;
            let dst = logits.try_sub_offset(row * vocab, vocab)?;
            gpu.memcpy_dtod_auto(&dst.buf, &src.buf, vocab * 4)
                .map_err(|e| format!("lane logits: {e:?}"))
        },
        |(target, gpu)| {
            target.bind_rows(rows, n)?;
            target.forward(gpu, tokens, None)?;
            target.readout(gpu, n, &logits)?;
            Ok(())
        },
    )?;
    if let Some(top1) = output.top1 {
        let mut indices = top1.try_sub_offset(0, n)?;
        indices.dtype = DType::Raw;
        indices.shape[0] = n * 4;
        argmax_f32(
            gpu,
            &ArgmaxF32 {
                logits: &logits,
                indices: &indices,
                rows: n,
                vocab,
            },
        )
        .map_err(|e| format!("lane argmax: {e:?}"))?;
    }
    Ok(())
}

fn run_decode_recipe<T>(
    recipe: EpochRecipe,
    tokens: &[u32],
    positions: &[usize],
    slots: Option<&[usize]>,
    mut ctx: T,
    mut singleton: impl FnMut(&mut T, usize, usize, u32, usize) -> Result<()>,
    shared: impl FnOnce(T) -> Result<()>,
) -> Result<()> {
    match recipe {
        EpochRecipe::ExactLaneRows => hipfire_dispatch::pipeline::singleton::run(
            tokens,
            positions,
            slots,
            |row, lane, token, pos| singleton(&mut ctx, row, lane, token, pos),
        ),
        EpochRecipe::LaneRows => shared(ctx),
    }
}

#[cfg(test)]
mod tests {
    use super::{run_decode_recipe, verify_rows};
    use crate::mesh_family::EpochRecipe;

    #[derive(Default)]
    struct RecordingPackedTarget {
        singleton_calls: Vec<(usize, usize, u32, usize)>,
        forward_calls: usize,
        prepared_lanes: Vec<usize>,
    }

    /// Record target hooks without creating a GPU.
    #[test]
    fn exact_rows_run_singleton_per_row_without_forward() {
        let tokens = [5, 6, 7];
        let positions = [10, 4, 8];
        let slots = [2, 0, 3];
        let mut target = RecordingPackedTarget::default();

        run_decode_recipe(
            EpochRecipe::ExactLaneRows,
            &tokens,
            &positions,
            Some(&slots),
            &mut target,
            |target, row, lane, token, position| {
                target.singleton_calls.push((row, lane, token, position));
                Ok(())
            },
            |target| {
                target.forward_calls += 1;
                Ok(())
            },
        )
        .unwrap();

        assert_eq!(
            target.singleton_calls,
            [(0, 2, 5, 10), (1, 0, 6, 4), (2, 3, 7, 8)]
        );
        assert_eq!(target.forward_calls, 0);
    }

    #[test]
    fn verify_prepares_each_lane_once() {
        let mut target = RecordingPackedTarget::default();
        verify_rows(
            &[2, 2, 0, 3, 3],
            &mut target,
            |target, lane| {
                target.prepared_lanes.push(lane);
                Ok(())
            },
            |target| {
                assert_eq!(target.prepared_lanes, [2, 0, 3]);
                target.forward_calls += 1;
                Ok(vec![1; 5])
            },
        )
        .unwrap();
        assert_eq!(target.forward_calls, 1);
    }
}
