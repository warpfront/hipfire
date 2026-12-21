// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! Gemma 4 speculative decode on the engine seam: the arch-22 EAGLE draft
//! head as the runtime's [`EagleProgram`] (the runtime's [`EagleDrafter`]
//! drives its rounds and windows) and [`SpecTarget`] for [`Gemma4Bundle`].
//!
//! This module binds only: the declared draft step over the target's
//! resident caches or over the engine lane arenas (`crate::drafter`), and
//! the target forwards of a window (prefill, decode, forced advance and the
//! singleton verify `forward_batch_spec`).

use crate::bundle::Gemma4Bundle;
use crate::drafter::{
    begin_lane_round, draft_step, lane_draft_step, target_embedding_table, Gemma4DrafterConfig,
    Gemma4DrafterScratch, Gemma4DrafterWeights, LaneDraftRow, LaneDraftScratch, DRAFTER_ARCH_ID,
};
use crate::forward::{decode_step, forward_batch_spec};
use hipfire_runtime::hfq::HfqFile;
use hipfire_runtime::llama::argmax;
use hipfire_runtime::session_cache::SessionRoute;
use hipfire_runtime::spec::{SpecAdvance, SpecScratch, SpecTarget};
use hipfire_runtime::spec_eagle::{EagleDrafter, EagleKv, EagleProgram, EagleRow};
use rdna_compute::{Gpu, GpuTensor};

fn gemma4(target: &mut dyn SpecTarget) -> Result<&mut Gemma4Bundle, String> {
    target
        .as_any_mut()
        .downcast_mut::<Gemma4Bundle>()
        .ok_or_else(|| "gemma4 drafter: target is not a Gemma 4 bundle".to_string())
}

/// The arch-22 EAGLE draft head: weights, the one-row scratch of a resident
/// round, and the scratch of a round over the engine lanes.
struct Gemma4Eagle {
    config: Gemma4DrafterConfig,
    weights: Gemma4DrafterWeights,
    scratch: Gemma4DrafterScratch,
    lanes: Option<LaneDraftScratch>,
    /// The query position of the staged resident round.
    position: usize,
}

/// Load the arch-22 drafter at `path` for `target` as the runtime's EAGLE
/// drafter, drafting `draft_len` tokens per window (the loader admits
/// 1..=5). Also returns the drafter's config.
pub fn load_eagle(
    path: &str,
    draft_len: usize,
    target: &Gemma4Bundle,
    gpu: &mut Gpu,
) -> Result<(EagleDrafter, Gemma4DrafterConfig), String> {
    let hfq = HfqFile::open(std::path::Path::new(path))
        .map_err(|e| format!("open gemma4 drafter: {e}"))?;
    if hfq.arch_id != DRAFTER_ARCH_ID {
        return Err(format!(
            "gemma4 EAGLE drafter must be arch_id={DRAFTER_ARCH_ID} (gemma4_unified_assistant); got arch_id={} — a DFlash draft goes in params.draft on qwen3.5 targets, not params.drafter",
            hfq.arch_id
        ));
    }
    let config = Gemma4DrafterConfig::from_hfq(&hfq)?;
    let dim = target.config.dim;
    if config.backbone_hidden != dim {
        return Err(format!(
            "drafter backbone_hidden ({}) != target hidden ({dim}) — this drafter was trained against a different target width",
            config.backbone_hidden
        ));
    }
    if target_embedding_table(&target.weights).is_none() {
        return Err(format!(
            "gemma4 drafter: target embedding format {:?} has no batched lookup",
            target.weights.embd_format
        ));
    }
    let weights = Gemma4DrafterWeights::load(&hfq, &config, gpu)?;
    let scratch = match Gemma4DrafterScratch::new(gpu, &config, &weights) {
        Ok(scratch) => scratch,
        Err(e) => {
            weights.free_gpu(gpu);
            return Err(e);
        }
    };
    let head = Gemma4Eagle {
        config: config.clone(),
        weights,
        scratch,
        lanes: None,
        position: 0,
    };
    let drafter = EagleDrafter::new(
        gpu,
        Box::new(head),
        draft_len,
        target.state.max_seq,
        target.config.vocab_size,
    )?;
    Ok((drafter, config))
}

impl EagleProgram for Gemma4Eagle {
    fn conditioning_dim(&self) -> usize {
        self.config.backbone_hidden
    }

    fn begin(
        &mut self,
        gpu: &mut Gpu,
        _target: &mut dyn SpecTarget,
        kv: EagleKv<'_>,
        rows: &[EagleRow<'_>],
    ) -> Result<(), String> {
        match (kv, rows) {
            (EagleKv::Resident, [row]) => {
                self.position = row.position;
                self.scratch
                    .begin_round(gpu, row.hidden, row.position, row.row_cached)
            }
            (EagleKv::Resident, _) => Err("gemma4 drafter: a resident round has one row".into()),
            (EagleKv::Lanes(slots), rows) => {
                let rows: Vec<LaneDraftRow<'_>> = rows
                    .iter()
                    .map(|r| LaneDraftRow {
                        lane: r.lane,
                        position: r.position,
                        row_cached: r.row_cached,
                        hidden: r.hidden,
                    })
                    .collect();
                begin_lane_round(gpu, &self.config, &mut self.lanes, slots, &rows)
            }
        }
    }

    fn step(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        kv: EagleKv<'_>,
        prev: &[u32],
    ) -> Result<Vec<u32>, String> {
        let bundle = gemma4(target)?;
        match (kv, prev) {
            (EagleKv::Resident, &[token]) => Ok(vec![draft_step(
                gpu,
                &self.weights,
                &self.config,
                &mut self.scratch,
                &bundle.weights,
                &bundle.state,
                &bundle.config,
                token,
                self.position,
            )?]),
            (EagleKv::Resident, _) => Err("gemma4 drafter: a resident round has one row".into()),
            (EagleKv::Lanes(slots), prev) => lane_draft_step(
                gpu,
                &self.weights,
                &self.config,
                &mut self.scratch,
                self.lanes
                    .as_ref()
                    .ok_or("gemma4 drafter: no staged lane round")?,
                &bundle.weights,
                &bundle.state,
                &bundle.config,
                slots,
                prev,
            ),
        }
    }

    fn prefill(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        prompt: &[u32],
        start: usize,
        abort: &dyn Fn() -> bool,
    ) -> Result<Option<Vec<f32>>, String> {
        gemma4(target)?.prefill_abortable(gpu, prompt, start, SessionRoute::Mtp, abort)
    }

    fn decode(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        token: u32,
        position: usize,
    ) -> Result<Vec<f32>, String> {
        let bundle = gemma4(target)?;
        decode_step(
            &bundle.config,
            &bundle.weights,
            &mut bundle.state,
            gpu,
            token,
            position as u32,
        )
    }

    fn advance(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        tokens: &[u32],
        start: usize,
    ) -> Result<(), String> {
        gemma4(target)?.forward_rows(gpu, tokens, start).map(drop)
    }

    fn verify(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        block: &[u32],
        position: usize,
        hidden: &GpuTensor,
        picks: Option<&mut Vec<u32>>,
        rows: Option<&mut Vec<f32>>,
    ) -> Result<(), String> {
        let bundle = gemma4(target)?;
        forward_batch_spec(
            &bundle.config,
            &bundle.weights,
            &mut bundle.state,
            gpu,
            block,
            position,
            Some(hidden),
            picks,
            rows,
        )
    }

    fn target_hidden(
        &self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        dst: &GpuTensor,
    ) -> Result<(), String> {
        let bundle = gemma4(target)?;
        let bytes = bundle.config.dim * 4;
        gpu.hip
            .memcpy_dtod_at(&dst.buf, 0, &bundle.state.tmp.buf, 0, bytes)
            .map_err(|e| format!("gemma4 drafter: capture hidden: {e:?}"))
    }

    fn target_position(&self, target: &mut dyn SpecTarget) -> Result<usize, String> {
        Ok(gemma4(target)?.state.n_tokens)
    }

    fn truncate_target(&self, target: &mut dyn SpecTarget, rows: usize) -> Result<(), String> {
        gemma4(target)?.state.n_tokens = rows;
        Ok(())
    }

    fn free(self: Box<Self>, gpu: &mut Gpu) {
        let this = *self;
        if let Some(lanes) = this.lanes {
            lanes.free_gpu(gpu);
        }
        this.scratch.free_gpu(gpu);
        this.weights.free_gpu(gpu);
    }
}

/// Gemma 4 verify needs no scratch of its own: KV is position-indexed and
/// nothing is snapshotted before a verify.
struct NoScratch;

impl SpecScratch for NoScratch {
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
    fn free(self: Box<Self>, _gpu: &mut Gpu) {}
}

impl SpecTarget for Gemma4Bundle {
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn reset_recurrent(&mut self, gpu: &mut Gpu) -> Result<(), String> {
        hipfire_runtime::arch_model::ArchModel::reset_session_state(self, gpu)
    }

    fn new_spec_scratch(
        &mut self,
        _gpu: &mut Gpu,
        _block_size: usize,
    ) -> Result<Box<dyn SpecScratch>, String> {
        Ok(Box::new(NoScratch))
    }

    fn ngram_prefill(
        &mut self,
        gpu: &mut Gpu,
        prompt: &[u32],
        _suffix: &[u32],
        start: usize,
        _reset: bool,
        abort: &dyn Fn() -> bool,
    ) -> Result<SpecAdvance, String> {
        let Some(logits) = self.prefill_abortable(gpu, prompt, start, SessionRoute::Mtp, abort)?
        else {
            self.reset_recurrent(gpu)?;
            return Ok(SpecAdvance::Aborted);
        };
        Ok(SpecAdvance::Ready {
            last_argmax: argmax(&logits),
            last_logits: Some(logits),
        })
    }

    fn spec_advance(
        &mut self,
        gpu: &mut Gpu,
        tokens: &[u32],
        start_pos: usize,
        reset: bool,
        _abort: &dyn Fn() -> bool,
        _hidden_out: Option<&mut Vec<f32>>,
    ) -> Result<SpecAdvance, String> {
        if reset {
            self.state.reset();
        }
        if self.state.n_tokens != start_pos {
            return Err(format!(
                "gemma4 spec_advance from {start_pos} but the state is at {}",
                self.state.n_tokens
            ));
        }
        let logits = self.forward_rows(gpu, tokens, start_pos)?;
        Ok(SpecAdvance::Ready {
            last_argmax: argmax(&logits),
            last_logits: Some(logits),
        })
    }

    fn verify_block(
        &mut self,
        gpu: &mut Gpu,
        block: &[u32],
        position: usize,
        _scratch: &mut dyn SpecScratch,
        _hidden_out: Option<&mut Vec<f32>>,
    ) -> Result<Vec<u32>, String> {
        if let [token] = block {
            let logits = decode_step(
                &self.config,
                &self.weights,
                &mut self.state,
                gpu,
                *token,
                position as u32,
            )?;
            return Ok(vec![argmax(&logits)]);
        }
        let mut picks = Vec::with_capacity(block.len());
        forward_batch_spec(
            &self.config,
            &self.weights,
            &mut self.state,
            gpu,
            block,
            position,
            None,
            Some(&mut picks),
            None,
        )?;
        Ok(picks)
    }

    fn commit_prefix(
        &mut self,
        _gpu: &mut Gpu,
        _block: &[u32],
        accept_len: usize,
        position: usize,
        _scratch: &mut dyn SpecScratch,
    ) -> Result<(), String> {
        // Rows past the committed prefix are overwritten by the next verify.
        self.state.n_tokens = position + accept_len + 1;
        Ok(())
    }

    fn eos_token(&self) -> u32 {
        self.eos_tok
    }

    fn ctx_capacity(&self) -> usize {
        self.state.max_seq
    }
}
