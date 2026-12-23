// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! `ArchModel` implementation for `Qwen35Bundle`.

use crate::carrier::Qwen35Bundle;
use hipfire_runtime::arch_model::ArchModel;
use hipfire_runtime::batch_exact::ExactAck;
use hipfire_runtime::llama::KvCache;
use hipfire_runtime::mesh_family::{MeshFamily, MeshLanes};
use hipfire_runtime::multi_gpu::Gpus;
use hipfire_runtime::session_cache::SessionRoute;
use hipfire_runtime::spec::{SpecTarget, Speculator};
use hipfire_runtime::vision::{MediaIdentity, VisionEncoder};
use rdna_compute::Gpu;

impl ArchModel for Qwen35Bundle {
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
        "qwen35"
    }

    fn eos_ids(&self) -> Vec<u32> {
        vec![self.config.eos_token]
    }

    fn kv_cache_mut(&mut self) -> Option<&mut KvCache> {
        Some(&mut self.kv_cache)
    }

    fn reset_session_state(&mut self, gpu: &mut Gpu) -> Result<(), String> {
        // Mirrors speculative::ModelSlot::reset_state and
        // spec_impl::SpecTarget::reset_recurrent for qwen35:
        //   dn_state.reset(gpu)?  (zeroes s_matrices / s_scales / conv_states / s_ef_residual,
        //                          stream-aware) + kv compact_offset rewind.
        self.dn_state
            .reset(gpu)
            .map_err(|e| format!("qwen35 reset_session_state: {e}"))?;
        self.kv_cache.compact_offset = 0;
        self.engine.clear_checkpoints(gpu);
        self.engine.release_vl_prefill(gpu);
        self.engine.reset_host_live();
        Ok(())
    }

    fn session_cache_attached(&self) -> bool {
        true
    }

    fn session_plan_capped(&self, prompt: &[u32], _route: SessionRoute, cap: usize) -> usize {
        // A text prompt never continues an image conversation's 3D phases.
        if self.engine.live_has_media() {
            return 0;
        }
        let planned = self
            .engine
            .plan_ar_reuse(prompt, self.kv_cache.compact_offset);
        planned.min(cap)
    }

    fn session_plan_media_capped(
        &self,
        prompt: &[u32],
        route: SessionRoute,
        media: Option<&MediaIdentity>,
        cap: usize,
    ) -> usize {
        match media.filter(|m| !m.is_empty()) {
            None => self.session_plan_capped(prompt, route, cap),
            Some(media) => {
                let planned =
                    self.engine
                        .plan_media_reuse(prompt, media, self.kv_cache.compact_offset);
                // DeltaNet rows cannot rewind below the live end.
                if planned <= cap {
                    planned
                } else {
                    0
                }
            }
        }
    }

    fn vision_encoder(&self) -> Option<&dyn VisionEncoder> {
        (self.vision_config.is_some()
            && self.vision_weights.is_some()
            && self.engine.vision_tokens.is_some())
        .then_some(self as &dyn VisionEncoder)
    }

    fn session_commit_live(&mut self, consumed: &[u32]) {
        self.engine.commit_live(consumed);
    }

    fn session_commit_live_mesh(&mut self, _gpus: &mut Gpus, consumed: &[u32]) {
        self.engine.commit_live(consumed);
    }

    fn spec_target(&mut self) -> Option<&mut dyn SpecTarget> {
        Some(self)
    }

    fn spec_reuse_plan(
        &self,
        prompt: &[u32],
        drafter: &dyn Speculator,
    ) -> Option<(usize, Option<usize>)> {
        if self.engine.live_has_media() {
            return Some((0, None));
        }
        Some(
            self.engine
                .plan_spec_reuse(prompt, drafter, self.kv_cache.compact_offset),
        )
    }

    fn keeps_spec_abort_session(&self) -> bool {
        true
    }

    fn mesh_family(&mut self) -> Option<&mut dyn MeshFamily> {
        Some(self)
    }

    fn engine_lanes_sampled(&self) -> Option<bool> {
        Qwen35Bundle::engine_lanes_sampled(self)
    }

    fn engine_lanes_exact(&self, row_budget: usize) -> Option<ExactAck> {
        Qwen35Bundle::engine_lanes_exact(self, row_budget)
    }

    fn stage_engine_lanes(
        &mut self,
        gpu: &mut Gpu,
        n: usize,
        sampled: bool,
        drafter: Option<&mut dyn Speculator>,
    ) -> Option<Result<(), String>> {
        Some(Qwen35Bundle::stage_engine_lanes(
            self, gpu, n, sampled, drafter,
        ))
    }

    fn engine_lanes(&mut self) -> Option<&mut dyn MeshLanes> {
        <Self as MeshFamily>::mesh_lanes(self)
    }

    fn free_gpu(self: Box<Self>, gpu: &mut Gpu) {
        let Qwen35Bundle {
            config: _,
            weights,
            scratch,
            kv_cache,
            dn_state,
            kv_adaptive: _,
            pp_scratch_set,
            vision_config: _,
            vision_weights,
            qwen35_decode_batch,
            vmm_store,
            weight_lease: _,
            engine,
        } = *self;
        debug_assert!(
            pp_scratch_set.is_none(),
            "Qwen35Bundle::free_gpu: pp_scratch_set must be None on single-GPU free (pp>1 sets are freed via free_gpu_multi)"
        );
        let _ = pp_scratch_set;
        // Engine lanes/checkpoints and batch stores go first: they reference
        // no weights, and their VMM leases must not outlive the device.
        engine.free_gpu(gpu);
        if let Some(store) = vmm_store {
            let _ = store.free_gpu(gpu);
        }
        if let Some(batch) = qwen35_decode_batch {
            let _ = batch.free_gpu(gpu);
        }
        let _ = kv_cache.free_gpu(gpu);
        let _ = scratch.free_gpu(gpu);
        weights.free_gpu(gpu);
        dn_state.free_gpu(gpu);
        if let Some(vw) = vision_weights {
            vw.free_gpu(gpu);
        }
    }
}
