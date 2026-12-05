// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

use super::*;
use crate::speculative::GdnTape;
use rdna_compute::GpuTensor;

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
    /// capture storage and must drain the returned ticket before reuse.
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
        let mut bindings = Qwen35TpBindings::new(self, ranks, plan);
        bindings.set_tokens(tokens);
        bindings.verify = Some(VerifyBuffers { post_norm, tapes });
        gpus.submit_mesh_epoch(plan, epoch, &mut bindings)
    }
}
