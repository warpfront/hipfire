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
    for block in rows
        .row_slot
        .ok_or("packed verify requires slot indices")?
        .chunk_by(|a, b| a == b)
    {
        target.prepare_window_lane(gpu, block[0])?;
    }
    target.forward(gpu, tokens, Some(hidden))?;
    target.readout(gpu, n, &logits)?;
    target.picks(gpu, n)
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
    match rows.recipe {
        EpochRecipe::ExactLaneRows => hipfire_dispatch::pipeline::singleton::run(
            tokens,
            rows.positions,
            rows.row_slot,
            |row, lane, token, pos| {
                let src = target.singleton(gpu, lane, token, pos)?;
                let dst = logits.try_sub_offset(row * vocab, vocab)?;
                gpu.memcpy_dtod_auto(&dst.buf, &src.buf, vocab * 4)
                    .map_err(|e| format!("lane logits: {e:?}"))
            },
        )?,
        EpochRecipe::LaneRows => {
            target.bind_rows(rows, n)?;
            target.forward(gpu, tokens, None)?;
            target.readout(gpu, n, &logits)?;
        }
    }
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
