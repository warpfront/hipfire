// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! MiniMax-M2 implementation of the arch-generic speculative-decode seam
//! (`hipfire_runtime::spec`).
//!
//! `impl SpecTarget for MiniMaxBundle` lets the model-free `NgramSpeculator`
//! drive a MiniMax-M2 target (arch_id=10) with no arch knowledge. Pure GQA
//! attention has no recurrent state; `commit_prefix` rewinds the KV cursor so
//! rejected verify rows are not committed, and terminal stops repair that
//! committed prefix. Same structural pattern as qwen2 (arch_id=7).
//!
//! [`MiniMaxBundle`] is defined here (in the arch crate) so that `SpecTarget`
//! can be implemented for it without orphan-rule violations — exactly the
//! pattern used by `Deepseek4Bundle` in `hipfire-arch-deepseek4`.
//!
//! VERIFY IS SEQUENTIAL: [`SpecTarget::verify_block`] runs one `forward::decode_step`
//! per candidate token. This is the correct byte-identical baseline; a batched
//! verify kernel is an explicit follow-up.

use crate::minimax::{MiniMaxConfig, MiniMaxState, MiniMaxWeights};
use hipfire_runtime::spec::{SpecAdvance, SpecScratch, SpecTarget};
use rdna_compute::Gpu;

/// Owned MiniMax-M2 model bundle — the `ModelState::Minimax` payload and the
/// spec-decode target. Bundles config + weights + state + eos so the daemon can
/// borrow it as `&mut dyn SpecTarget`.
pub struct MiniMaxBundle {
    pub config: MiniMaxConfig,
    pub weights: MiniMaxWeights,
    pub state: MiniMaxState,
    pub(crate) engine: crate::engine::MiniMaxEngineState,
    pub eos_tok: u32,
}

/// MiniMax verify scratch: pure attention has no recurrent model state to
/// snapshot. The lane drafter's window state is managed separately.
pub struct MiniMaxSpecScratch;

impl SpecScratch for MiniMaxSpecScratch {
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn free(self: Box<Self>, _gpu: &mut Gpu) {}
}

impl SpecTarget for MiniMaxBundle {
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn reset_recurrent(&mut self, _gpu: &mut Gpu) -> Result<(), String> {
        // Pure attention: no recurrent state to zero. Rewind the position cursor
        // so the next prefill writes from slot 0. Mirrors the daemon's
        // arch_id=10 reset handler.
        self.state.reset();
        Ok(())
    }

    fn new_spec_scratch(
        &mut self,
        _gpu: &mut Gpu,
        _block_size: usize,
    ) -> Result<Box<dyn SpecScratch>, String> {
        Ok(Box::new(MiniMaxSpecScratch))
    }

    fn spec_advance(
        &mut self,
        gpu: &mut Gpu,
        tokens: &[u32],
        start_pos: usize,
        reset: bool,
        abort: &dyn Fn() -> bool,
        _hidden_out: Option<&mut Vec<f32>>,
    ) -> Result<SpecAdvance, String> {
        // Pure attention: "reset" rewinds the position cursor; the prefill
        // then overwrites KV at the absolute positions it writes.
        if reset {
            self.state.reset();
        }
        self.engine.mark_reused(start_pos);
        self.state.n_tokens = start_pos;
        // The AR prompt's batched chunks (`MiniMaxEngineBindings`), not one
        // decode per token: a 74-token n-gram prompt took 2.6 s token by token.
        let batched = self.uses_batched_prefill();
        let step = if batched {
            crate::engine::MINIMAX_BATCH_PREFILL_CHUNK
        } else {
            1
        };
        for chunk in tokens.chunks(step) {
            if abort() {
                // The caller can still park the prefix that this advance did not overwrite.
                self.state.n_tokens = start_pos;
                return Ok(SpecAdvance::Aborted);
            }
            let position = self.state.n_tokens;
            let advanced = if batched {
                crate::forward::forward_rows(
                    &self.config,
                    &self.weights,
                    &mut self.state,
                    gpu,
                    chunk,
                    position,
                    None,
                )
            } else {
                crate::forward::decode_device(
                    &self.config,
                    &self.weights,
                    &mut self.state,
                    gpu,
                    chunk[0],
                    position as u32,
                )
            };
            advanced.map_err(|e| format!("{e:?}"))?;
        }
        // An empty advance keeps the old contract: no logits row.
        let last_logits = if tokens.is_empty() {
            Vec::new()
        } else {
            gpu.download_f32(&self.state.logits)
                .map_err(|e| format!("minimax spec_advance logits: {e:?}"))?
        };
        let last_argmax = last_logits
            .iter()
            .copied()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i as u32)
            .unwrap_or(0);
        Ok(SpecAdvance::Ready {
            last_argmax,
            last_logits: Some(last_logits),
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
        // Sequential verify: `decode_step(block[i])` predicts the token AFTER
        // block[i] (with block[0..i] already in the KV cache), which is exactly
        // `argmax[i]`. Position the cursor at `position` first so the writes land
        // at the right absolute slots (overwriting any rejected-tail KV from a
        // prior window).
        self.state.n_tokens = position;
        let mut out = Vec::with_capacity(block.len());
        for &tok in block {
            let pos = self.state.n_tokens as u32;
            let logits = crate::forward::decode_step(
                &self.config,
                &self.weights,
                &mut self.state,
                gpu,
                tok,
                pos,
            )
            .map_err(|e| format!("{e:?}"))?;
            // decode_step returns Vec<f32> (downloaded); argmax host-side.
            let argmax = logits
                .iter()
                .copied()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, _)| i as u32)
                .unwrap_or(0);
            out.push(argmax);
        }
        Ok(out)
    }

    fn commit_prefix(
        &mut self,
        _gpu: &mut Gpu,
        _block: &[u32],
        accept_len: usize,
        position: usize,
        _scratch: &mut dyn SpecScratch,
    ) -> Result<(), String> {
        self.state.n_tokens = position + accept_len + 1;
        Ok(())
    }

    fn repair_committed_prefix(
        &mut self,
        _gpu: &mut Gpu,
        _scratch: &mut dyn SpecScratch,
        position: usize,
        replay: &[u32],
    ) -> Result<bool, String> {
        let end = hipfire_runtime::spec::dense_terminal_repair(
            position,
            replay.len(),
            self.state.n_tokens.saturating_sub(1),
        );
        if let Some(end) = end {
            self.state.n_tokens = end;
        }
        Ok(end.is_some())
    }

    fn eos_token(&self) -> u32 {
        self.eos_tok
    }

    fn ctx_capacity(&self) -> usize {
        self.state.max_seq
    }
}
