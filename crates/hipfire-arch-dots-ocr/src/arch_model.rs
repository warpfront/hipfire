// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

use hipfire_runtime::arch_model::ArchModel;
use hipfire_runtime::llama::KvCache;
use hipfire_runtime::vision::{MediaIdentity, VisionEncoder};
use rdna_compute::Gpu;

use crate::spec_impl::DotsOcrBundle;

impl ArchModel for DotsOcrBundle {
    fn dim(&self) -> usize {
        self.config.text.hidden_size
    }

    fn n_layers(&self) -> usize {
        self.config.text.num_hidden_layers
    }

    fn vocab_size(&self) -> usize {
        self.config.text.vocab_size
    }

    fn arch_key(&self) -> &'static str {
        "dots_ocr"
    }

    fn eos_ids(&self) -> Vec<u32> {
        if self.config.text.eos_token_ids.is_empty() {
            vec![self.config.text.eos_token_id]
        } else {
            self.config.text.eos_token_ids.clone()
        }
    }

    fn kv_cache_mut(&mut self) -> Option<&mut KvCache> {
        None
    }

    fn reset_session_state(&mut self, gpu: &mut Gpu) -> Result<(), String> {
        self.state.reset();
        self.engine.reset_live();
        self.release_pending_media(gpu);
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

    fn session_plan_media_capped(
        &self,
        prompt: &[u32],
        _route: hipfire_runtime::session_cache::SessionRoute,
        media: Option<&MediaIdentity>,
        cap: usize,
    ) -> usize {
        self.engine
            .live_prefix_len(prompt, media, self.state.next_pos, cap)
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
        let media = self.engine.live_media.clone();
        self.engine
            .commit_live_prefix(consumed, &media, &mut self.state.next_pos);
    }

    fn engine_lanes_sampled(&self) -> Option<bool> {
        self.engine.engine_lanes_sampled()
    }

    fn engine_lanes_exact(
        &self,
        row_budget: usize,
    ) -> Option<hipfire_runtime::batch_exact::ExactAck> {
        self.engine.engine_lanes_exact(row_budget)
    }

    fn stage_engine_lanes(
        &mut self,
        gpu: &mut Gpu,
        n: usize,
        sampled: bool,
        drafter: Option<&mut dyn hipfire_runtime::spec::Speculator>,
    ) -> Option<Result<(), String>> {
        Some(DotsOcrBundle::stage_engine_lanes(
            self, gpu, n, sampled, drafter,
        ))
    }

    fn vision_encoder(&self) -> Option<&dyn VisionEncoder> {
        Some(self)
    }

    fn mesh_family(&mut self) -> Option<&mut dyn hipfire_runtime::mesh_family::MeshFamily> {
        Some(self)
    }

    fn spec_target(&mut self) -> Option<&mut dyn hipfire_runtime::spec::SpecTarget> {
        Some(self)
    }

    fn free_gpu(self: Box<Self>, gpu: &mut Gpu) {
        let DotsOcrBundle {
            config: _,
            weights,
            state,
            engine,
            pending_media,
        } = *self;
        if let Some(pm) = pending_media {
            pm.free_gpu(gpu);
        }
        engine.free_gpu(gpu);
        weights.free_gpu(gpu);
        state.free_gpu(gpu);
    }
}
