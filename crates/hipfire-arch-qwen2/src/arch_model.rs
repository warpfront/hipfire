// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

use hipfire_runtime::arch_model::ArchModel;
use hipfire_runtime::llama::KvCache;
use rdna_compute::Gpu;

use crate::carrier::Qwen2Bundle;

impl ArchModel for Qwen2Bundle {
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
        "qwen2"
    }

    fn eos_ids(&self) -> Vec<u32> {
        if self.config.eos_token_ids.is_empty() {
            vec![self.config.eos_token_id]
        } else {
            self.config.eos_token_ids.clone()
        }
    }

    fn kv_cache_mut(&mut self) -> Option<&mut KvCache> {
        None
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
            .live_prefix_len(prompt, None, self.state.next_pos, cap)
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
        let empty = hipfire_runtime::vision::MediaIdentity::empty();
        self.engine
            .commit_live_prefix(consumed, &empty, &mut self.state.next_pos);
    }

    fn engine_lanes_sampled(&self) -> Option<bool> {
        Qwen2Bundle::engine_lanes_sampled(self)
    }

    fn engine_lanes_exact(
        &self,
        row_budget: usize,
    ) -> Option<hipfire_runtime::batch_exact::ExactAck> {
        Qwen2Bundle::engine_lanes_exact(self, row_budget)
    }

    fn stage_engine_lanes(
        &mut self,
        gpu: &mut Gpu,
        n: usize,
        sampled: bool,
        drafter: Option<&mut dyn hipfire_runtime::spec::Speculator>,
    ) -> Option<Result<(), String>> {
        Some(Qwen2Bundle::stage_engine_lanes(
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
        let Qwen2Bundle {
            config: _,
            weights,
            state,
            engine,
        } = *self;
        engine.free_gpu(gpu);
        // Mirror unload_model ModelState::Qwen2 arm:
        //   b.state.free_gpu(gpu);
        //   b.weights.free_gpu(gpu);
        state.free_gpu(gpu);
        weights.free_gpu(gpu);
    }
}
