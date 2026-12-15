// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

use hipfire_runtime::arch_model::ArchModel;
use hipfire_runtime::llama::KvCache;
use rdna_compute::Gpu;

use crate::carrier::LlamaBundle;

impl ArchModel for LlamaBundle {
    fn dim(&self) -> usize {
        self.config.dim
    }

    fn n_layers(&self) -> usize {
        self.config.n_layers
    }

    fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    fn arch_key(&self) -> &'static str {
        "llama"
    }

    fn eos_ids(&self) -> Vec<u32> {
        vec![self.config.eos_token]
    }

    fn kv_cache_mut(&mut self) -> Option<&mut KvCache> {
        Some(&mut self.kv)
    }

    fn reset_session_state(&mut self, _gpu: &mut Gpu) -> Result<(), String> {
        self.kv.compact_offset = 0;
        self.n_tokens = 0;
        self.live_tokens.clear();
        self.resident_turn_start = 0;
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
        self.live_prefix_len(prompt, cap)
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
        self.commit_live_prefix(consumed);
    }

    fn engine_lanes_sampled(&self) -> Option<bool> {
        LlamaBundle::engine_lanes_sampled(self)
    }

    fn engine_lanes_exact(
        &self,
        row_budget: usize,
    ) -> Option<hipfire_runtime::batch_exact::ExactAck> {
        LlamaBundle::engine_lanes_exact(self, row_budget)
    }

    fn stage_engine_lanes(
        &mut self,
        gpu: &mut Gpu,
        n: usize,
        sampled: bool,
        drafter: Option<&mut dyn hipfire_runtime::spec::Speculator>,
    ) -> Option<Result<(), String>> {
        Some(LlamaBundle::stage_engine_lanes(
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
        let LlamaBundle {
            config: _,
            weights,
            scratch,
            kv,
            manifest_plan: _,
            weight_store,
            weight_origin: _,
            mesh: _,
            dflash_extract_layers: _,
            dspark_weights: _,
            dspark_assets: _,
            mesh_state: _,
            n_tokens: _,
            live_tokens: _,
            live_prompt_len: _,
            resident_turn_start: _,
            lanes,
            prefill_scratch,
        } = *self;
        if let Some(lanes) = lanes {
            lanes.free_gpu(gpu);
        }
        if let Some(pbs) = prefill_scratch {
            pbs.free_gpu(gpu);
        }
        // Mirror the existing unload ordering: scratch → store/weights → kv.
        // Single-owner truth: LlamaWeights owns every weight allocation and
        // frees it here; the attached store retains only validated
        // projection/alias provenance plus scratch/KV descriptors, so its
        // drain releases zero residents and frees nothing twice.
        scratch.free_gpu(gpu);
        if let Some(store) = weight_store {
            // Attachment already checked the complete origin and created this
            // owner capability. There is no mismatch branch to leak the model:
            // an attached store can only be drained by this consuming owner.
            if let Err(error) = store.drain(gpu) {
                eprintln!("llama: failed to release attached weight store: {error}");
            }
        }
        weights.free_gpu(gpu);
        let _ = kv.free_gpu(gpu);
    }
}
