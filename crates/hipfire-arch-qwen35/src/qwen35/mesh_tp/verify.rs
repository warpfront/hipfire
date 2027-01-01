// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

use super::*;
use crate::speculative::GdnTape;
use hipfire_runtime::multi_gpu::executor::require_local;
use rdna_compute::GpuTensor;
use std::ops::Range;

fn buffer_range(tensor: &GpuTensor) -> Range<usize> {
    let start = tensor.buf.as_ptr() as usize;
    start..start.saturating_add(tensor.buf.size())
}

fn overlaps(output: &Range<usize>, tape: Range<usize>) -> bool {
    output.start < tape.end && tape.start < output.end
}

pub(super) struct VerifyBuffers<'a> {
    pub post_norm: &'a GpuTensor,
    pub tapes: &'a [GdnTape],
}

impl VerifyBuffers<'_> {
    pub(super) fn validate(&self, ranks: &[Qwen35TpRank], rows: usize) -> Result<()> {
        let dim = ranks[0].config.dim;
        let fits = |buffer: &GpuTensor, elements: usize| {
            buffer.dtype == DType::F32 && buffer.buf.size() / size_of::<f32>() >= elements
        };
        if !fits(self.post_norm, rows * dim) {
            return Err("Qwen3.5 TP verify needs F32 post-norm storage for every row".into());
        }
        if !self.tapes.is_empty() && self.tapes.len() != ranks.len() {
            return Err("Qwen3.5 TP verify needs one tape for each rank or none".into());
        }
        for (rank, tape) in ranks.iter().zip(self.tapes) {
            let cfg = &rank.config;
            let keys = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
            let values = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
            let qkv = 2 * keys + values;
            let heads = cfg.linear_num_value_heads;
            let layers = rank.dn.s_matrices.len();
            if tape.max_n < rows
                || tape.qkv_dim != qkv
                || tape.n_v_heads != heads
                || [&tape.qkv_bufs, &tape.alpha_bufs, &tape.beta_bufs]
                    .into_iter()
                    .zip([qkv, heads, heads])
                    .any(|(bufs, width)| {
                        bufs.len() != layers || bufs.iter().any(|buf| !fits(buf, rows * width))
                    })
            {
                return Err(format!(
                    "Qwen3.5 TP verify tape does not fit rank {}",
                    rank.layout.rank
                ));
            }
        }
        Ok(())
    }
}

impl Qwen35TpProgram {
    /// Enqueue a batched verify epoch on the generic executor. Write every
    /// post-norm row to `post_norm` on rank 0. A nonempty `tapes` slice supplies
    /// one rank-local GDN tape per rank, in device order. The caller owns all
    /// capture storage. Drain the ticket before you reuse or free that storage.
    /// Keep `post_norm` disjoint from all tape buffers, including unused capacity.
    ///
    /// The epoch commits all tentative rows to KV, DeltaNet and the rank
    /// positions. It does not update logits. There is no partial rewind.
    /// If you reject any row, drain the ticket, reset every rank and replay
    /// the accepted prefix before the next epoch.
    #[allow(clippy::too_many_arguments)]
    pub fn run_verify_epoch(
        &self,
        gpus: &mut Gpus,
        ranks: &mut [Qwen35TpRank],
        plan: &SplitPlan,
        epoch: &ForwardEpoch,
        tokens: &[u32],
        post_norm: &GpuTensor,
        tapes: &[GdnTape],
    ) -> Result<MeshTicket> {
        if epoch.route != MeshRoute::Verify {
            return Err("Qwen3.5 TP verify buffers require a Verify epoch".into());
        }
        if gpus.devices.is_empty() || gpus.devices.len() != ranks.len() {
            return Err("Qwen3.5 TP verify needs one device per rank".into());
        }
        require_local(&gpus.devices[0], post_norm)?;
        let output = buffer_range(post_norm);
        for (gpu, tape) in gpus.devices.iter().zip(tapes) {
            for buffer in tape
                .qkv_bufs
                .iter()
                .chain(&tape.alpha_bufs)
                .chain(&tape.beta_bufs)
            {
                require_local(gpu, buffer)?;
                // The final RMS norm must not overwrite an earlier layer's capture.
                if overlaps(&output, buffer_range(buffer)) {
                    return Err("Qwen3.5 TP verify post_norm overlaps a GDN tape buffer".into());
                }
            }
        }
        let mut bindings = Qwen35TpBindings::new(self, ranks, plan);
        bindings.set_tokens(tokens);
        bindings.verify = Some(VerifyBuffers { post_norm, tapes });
        gpus.submit_mesh_epoch(plan, epoch, &mut bindings)
    }
}

#[test]
fn verify_overlap_uses_half_open_byte_ranges() {
    let output = 100..200;
    assert!(overlaps(&output, 50..101));
    assert!(overlaps(&output, 199..250));
    assert!(overlaps(&output, 125..175));
    assert!(overlaps(&output, 50..250));
    assert!(overlaps(&output, 100..200));
    assert!(!overlaps(&output, 50..100));
    assert!(!overlaps(&output, 200..250));
}

#[test]
fn verify_buffer_range_reads_raw_views_and_byte_sizes() {
    let raw_tensor = |addr: usize, bytes: usize| GpuTensor {
        // SAFETY: `buffer_range` reads only the address and byte length; it never dereferences.
        buf: unsafe { hip_bridge::DeviceBuffer::from_raw(addr as *mut std::ffi::c_void, bytes) },
        shape: vec![bytes / size_of::<f32>()],
        dtype: DType::F32,
    };
    let base = 0x1000usize;
    let first = raw_tensor(base, 64);
    let adjacent = raw_tensor(base + 64, 32);
    let shifted = raw_tensor(base + 4, 60);
    let tail = raw_tensor(base + 60, 4);
    let empty = raw_tensor(base + 16, 0);
    let saturated = raw_tensor(usize::MAX - 8, 32);

    assert_eq!(buffer_range(&first), base..(base + 64));
    assert_eq!(buffer_range(&adjacent), (base + 64)..(base + 96));
    assert_eq!(buffer_range(&shifted), (base + 4)..(base + 64));
    assert_eq!(buffer_range(&tail), (base + 60)..(base + 64));
    assert_eq!(buffer_range(&empty), (base + 16)..(base + 16));
    assert_eq!(buffer_range(&saturated), (usize::MAX - 8)..usize::MAX);

    assert!(!overlaps(&buffer_range(&first), buffer_range(&adjacent)));
    assert!(overlaps(&buffer_range(&first), buffer_range(&shifted)));
    assert!(overlaps(&buffer_range(&first), buffer_range(&tail)));
}
