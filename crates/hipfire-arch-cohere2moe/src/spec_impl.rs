// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Cohere2-MoE implementation of `SpecTarget` plus the bundle the engine loop
//! borrows. The runtime owns n-gram drafting and window scheduling; Cohere owns
//! the forward, KV state and accepted-prefix cursor.
//!
//! Shared n-gram windows use `LaneStateFamily::verify_lanes` in `engine.rs`,
//! which binds one batched typed forward for all window rows. Standalone
//! verification remains the legacy sequential decode, preserving its exact
//! sliding-window mask and serving as the parity reference.

use crate::cohere2moe::{Cohere2MoeState, Cohere2MoeWeights};
use crate::config::Cohere2MoeConfig;
use crate::forward;
use hipfire_runtime::spec::{dense_terminal_repair, SpecAdvance, SpecScratch, SpecTarget};
use rdna_compute::Gpu;

/// Arch-crate bundle for Cohere2-MoE. The arch crate owns both the model types
/// and `SpecTarget` implementation, keeping the implementation beside its
/// forward pass.
pub struct Cohere2MoeBundle {
    pub config: Cohere2MoeConfig,
    pub weights: Cohere2MoeWeights,
    pub state: Cohere2MoeState,
    pub(crate) engine: crate::engine::Cohere2MoeEngineState,
    pub eos_tok: u32,
}
impl Cohere2MoeBundle {
    pub fn new(
        config: Cohere2MoeConfig,
        weights: Cohere2MoeWeights,
        state: Cohere2MoeState,
        eos_tok: u32,
    ) -> Self {
        let engine = crate::engine::Cohere2MoeEngineState::new(&config, &weights);
        Self {
            config,
            weights,
            state,
            engine,
            eos_tok,
        }
    }
}

/// Verify scratch: pure attention has no recurrent state to snapshot.
pub struct Cohere2MoeSpecScratch;

impl SpecScratch for Cohere2MoeSpecScratch {
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn free(self: Box<Self>, _gpu: &mut Gpu) {}
}

impl SpecTarget for Cohere2MoeBundle {
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn session_begin(
        &mut self,
        _gpu: &mut Gpu,
        prompt: &[u32],
        reused: usize,
        route: hipfire_runtime::session_cache::SessionRoute,
    ) -> Result<bool, String> {
        if route != hipfire_runtime::session_cache::SessionRoute::Ar {
            return Ok(false);
        }
        self.engine.begin_prompt(&mut self.state, prompt, reused)?;
        Ok(true)
    }

    fn reset_recurrent(&mut self, gpu: &mut Gpu) -> Result<(), String> {
        self.state
            .reset(gpu)
            .map_err(|e| format!("cohere2moe reset_recurrent: {e}"))?;
        self.engine.reset_live();
        Ok(())
    }

    fn new_spec_scratch(
        &mut self,
        _gpu: &mut Gpu,
        _block_size: usize,
    ) -> Result<Box<dyn SpecScratch>, String> {
        Ok(Box::new(Cohere2MoeSpecScratch))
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
        if reset {
            self.state
                .reset(gpu)
                .map_err(|e| format!("cohere2moe spec_advance reset: {e}"))?;
            self.engine.reset_live();
        }
        self.engine.mark_reused(start_pos);
        self.state.n_tokens = start_pos;

        if tokens.len() > 1 && forward::forward_batch_supported(&self.weights) {
            let mut last_logits = Vec::new();
            for chunk in tokens.chunks(crate::engine::COHERE_BATCH_PREFILL_CHUNK) {
                if abort() {
                    if reset {
                        self.state
                            .reset(gpu)
                            .map_err(|e| format!("cohere2moe spec_advance abort reset: {e}"))?;
                        self.engine.reset_live();
                    } else {
                        self.state.n_tokens = start_pos;
                    }
                    return Ok(SpecAdvance::Aborted);
                }
                let position = self.state.n_tokens;
                last_logits = forward::forward_batch(
                    &self.config,
                    &self.weights,
                    &mut self.state,
                    gpu,
                    chunk,
                    position,
                )
                .map_err(|e| format!("{e:?}"))?;
            }
            let last_argmax = last_logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(idx, _)| idx as u32)
                .unwrap_or(0);
            return Ok(SpecAdvance::Ready {
                last_argmax,
                last_logits: Some(last_logits),
            });
        }

        for &token in tokens {
            if abort() {
                if reset {
                    self.state
                        .reset(gpu)
                        .map_err(|e| format!("cohere2moe spec_advance abort reset: {e}"))?;
                    self.engine.reset_live();
                } else {
                    self.state.n_tokens = start_pos;
                }
                return Ok(SpecAdvance::Aborted);
            }
            let position = self.state.n_tokens as u32;
            forward::decode_step(
                &self.config,
                &self.weights,
                &mut self.state,
                gpu,
                token,
                position,
            )
            .map_err(|e| format!("{e:?}"))?;
        }
        let last_argmax = gpu
            .argmax_f32(&self.state.logits, self.config.vocab_size)
            .map_err(|e| format!("{e:?}"))?;
        Ok(SpecAdvance::Ready {
            last_argmax,
            last_logits: None,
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
        self.state.n_tokens = position;
        let mut picks = Vec::with_capacity(block.len());
        for &token in block {
            let pos = self.state.n_tokens as u32;
            forward::decode_step(
                &self.config,
                &self.weights,
                &mut self.state,
                gpu,
                token,
                pos,
            )
            .map_err(|e| format!("{e:?}"))?;
            picks.push(
                gpu.argmax_f32(&self.state.logits, self.config.vocab_size)
                    .map_err(|e| format!("{e:?}"))?,
            );
        }
        Ok(picks)
    }

    fn commit_prefix(
        &mut self,
        _gpu: &mut Gpu,
        block: &[u32],
        accept_len: usize,
        position: usize,
        _scratch: &mut dyn SpecScratch,
    ) -> Result<(), String> {
        self.state.n_tokens = committed_prefix_position(block.len(), accept_len, position)?;
        Ok(())
    }

    fn repair_committed_prefix(
        &mut self,
        _gpu: &mut Gpu,
        _scratch: &mut dyn SpecScratch,
        position: usize,
        replay: &[u32],
    ) -> Result<bool, String> {
        let end = dense_terminal_repair(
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

fn committed_prefix_position(
    block_len: usize,
    accept_len: usize,
    position: usize,
) -> Result<usize, String> {
    if accept_len >= block_len {
        return Err(format!(
            "cohere2moe commit_prefix: accepted {accept_len} draft rows from block of {block_len}"
        ));
    }
    position
        .checked_add(accept_len)
        .and_then(|end| end.checked_add(1))
        .ok_or_else(|| "cohere2moe commit_prefix position overflow".into())
}

#[cfg(test)]
mod tests {
    use super::committed_prefix_position;

    #[test]
    fn partial_verify_rewinds_to_accepted_prefix() {
        assert_eq!(committed_prefix_position(8, 2, 20).unwrap(), 23);
        assert_eq!(committed_prefix_position(8, 7, 20).unwrap(), 28);
        assert!(committed_prefix_position(8, 8, 20).is_err());
    }
}
