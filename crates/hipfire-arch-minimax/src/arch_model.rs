// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

use hipfire_runtime::arch_model::ArchModel;
use hipfire_runtime::llama::KvCache;
use rdna_compute::Gpu;

use crate::spec_impl::MiniMaxBundle;

impl ArchModel for MiniMaxBundle {
    fn dim(&self) -> usize {
        self.config.hidden_size
    }

    fn n_layers(&self) -> usize {
        self.config.num_hidden_layers
    }

    fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    fn arch_key(&self) -> &'static str {
        "minimax"
    }

    fn eos_ids(&self) -> Vec<u32> {
        vec![self.eos_tok]
    }

    fn kv_cache_mut(&mut self) -> Option<&mut KvCache> {
        Some(&mut self.state.kv)
    }

    fn reset_session_state(&mut self, _gpu: &mut Gpu) -> Result<(), String> {
        self.state.reset();
        self.engine.reset_live();
        Ok(())
    }

    fn session_cache_attached(&self) -> bool {
        true
    }

    fn session_plan_capped(
        &self,
        prompt: &[u32],
        _route: hipfire_runtime::session_cache::SessionRoute,
        cap: usize,
    ) -> usize {
        self.engine
            .live_prefix_len(prompt, self.state.n_tokens, cap)
    }

    fn session_plan_is_live(
        &self,
        _prompt: &[u32],
        _route: hipfire_runtime::session_cache::SessionRoute,
        reused: usize,
    ) -> bool {
        reused > 0
    }

    fn session_commit_live(&mut self, consumed: &[u32]) {
        self.engine
            .commit_live_prefix(consumed, &mut self.state.n_tokens);
    }

    fn record_required(&self, prompt: &[u32]) -> Option<usize> {
        self.engine.record_required(prompt)
    }

    fn engine_lanes_sampled(&self) -> Option<bool> {
        MiniMaxBundle::engine_lanes_sampled(self)
    }

    fn engine_lanes_exact(
        &self,
        row_budget: usize,
    ) -> Option<hipfire_runtime::batch_exact::ExactAck> {
        MiniMaxBundle::engine_lanes_exact(self, row_budget)
    }

    fn stage_engine_lanes(
        &mut self,
        gpu: &mut Gpu,
        n: usize,
        sampled: bool,
        drafter: Option<&mut dyn hipfire_runtime::spec::Speculator>,
    ) -> Option<Result<(), String>> {
        Some(MiniMaxBundle::stage_engine_lanes(
            self, gpu, n, sampled, drafter,
        ))
    }

    fn mesh_family(&mut self) -> Option<&mut dyn hipfire_runtime::mesh_family::MeshFamily> {
        Some(self)
    }

    fn spec_target(&mut self) -> Option<&mut dyn hipfire_runtime::spec::SpecTarget> {
        Some(self)
    }

    fn free_gpu(self: Box<Self>, gpu: &mut Gpu) {
        let MiniMaxBundle {
            config: _,
            weights,
            state,
            eos_tok: _,
            engine,
        } = *self;
        engine.free_gpu(gpu);
        state.free_gpu(gpu);
        weights.free_gpu(gpu);
    }
}
