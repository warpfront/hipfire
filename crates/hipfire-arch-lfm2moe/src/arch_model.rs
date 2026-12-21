// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

use hipfire_runtime::arch_model::ArchModel;
use hipfire_runtime::llama::KvCache;
use rdna_compute::Gpu;

use crate::spec_impl::Lfm2MoeBundle;

impl ArchModel for Lfm2MoeBundle {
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
        "lfm2moe"
    }

    fn eos_ids(&self) -> Vec<u32> {
        self.stop_tokens.clone()
    }

    fn kv_cache_mut(&mut self) -> Option<&mut KvCache> {
        Some(&mut self.state.kv)
    }

    fn reset_session_state(&mut self, gpu: &mut Gpu) -> Result<(), String> {
        self.state.reset(gpu)?;
        self.state.kv.compact_offset = 0;
        if let Some(session) = self.engine.session.as_mut() {
            session.forget_live();
        }
        self.engine.spec_prompt.clear();
        Ok(())
    }

    fn session_cache_attached(&self) -> bool {
        self.session().is_some()
    }

    fn session_plan_capped(
        &self,
        prompt: &[u32],
        route: hipfire_runtime::session_cache::SessionRoute,
        cap: usize,
    ) -> usize {
        self.session()
            .map_or(0, |session| session.plan_capped(self, prompt, route, cap))
    }

    fn session_plan_is_live(
        &self,
        prompt: &[u32],
        route: hipfire_runtime::session_cache::SessionRoute,
        reused: usize,
    ) -> bool {
        self.session()
            .is_some_and(|session| session.plan_is_live(self, prompt, route, reused))
    }

    fn spec_session_reuse(&self) -> bool {
        self.session().is_some()
    }

    fn session_commit(&mut self) {
        if let Some(session) = self.engine.session.as_mut() {
            session.commit();
        }
    }

    fn session_commit_live(&mut self, consumed: &[u32]) {
        if consumed.is_empty() {
            if let Some(session) = self.engine.session.as_mut() {
                session.forget_live();
            }
            self.engine.spec_prompt.clear();
            return;
        }
        let _ = self.with_session(|session, bundle| session.commit_live(bundle, consumed));
        self.engine.spec_prompt.clear();
    }

    fn engine_lanes_sampled(&self) -> Option<bool> {
        Lfm2MoeBundle::engine_lanes_sampled(self)
    }

    fn engine_lanes_exact(
        &self,
        row_budget: usize,
    ) -> Option<hipfire_runtime::batch_exact::ExactAck> {
        Lfm2MoeBundle::engine_lanes_exact(self, row_budget)
    }

    fn stage_engine_lanes(
        &mut self,
        gpu: &mut Gpu,
        n: usize,
        sampled: bool,
        drafter: Option<&mut dyn hipfire_runtime::spec::Speculator>,
    ) -> Option<Result<(), String>> {
        Some(Lfm2MoeBundle::stage_engine_lanes(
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
        let Lfm2MoeBundle {
            config: _,
            weights,
            state,
            eos_tok: _,
            stop_tokens: _,
            vision_config: _,
            vision_weights,
            engine,
        } = *self;
        // Free engine lanes and session cache before resident state/weights.
        engine.free_gpu(gpu);
        // Vision FIRST so its buffers are returned before the big text-tower
        // pool drain reuses VRAM (pointer-keyed leak class; see docs/testing.md §2B).
        if let Some(vw) = vision_weights {
            vw.free_gpu(gpu);
        }
        state.free_gpu(gpu);
        weights.free_gpu(gpu);
    }
}
