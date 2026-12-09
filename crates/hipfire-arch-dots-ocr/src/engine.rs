// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! dots-ocr (`arch_id = 8`) G12 engine-loop family ([`MeshFamily`]) and
//! multi-lane decode ([`MeshLanes`]), delegating the Qwen2 text decoder and
//! lane store to `hipfire_arch_qwen2::engine::Qwen2EngineState`.
//!
//! Image-conditioned prompts attach their spliced `[prompt_len × dim]` F32
//! embeddings and a 64-bit image hash before entering `engine::run::run`.
//! Multi-turn KV prefix reuse matches only when both the image hash and the
//! token prefix agree, preventing `<|imgpad|>` collisions across images.

use crate::spec_impl::DotsOcrBundle;
use hipfire_arch_qwen2::engine::{device, qwen2_step_graph};
use hipfire_dispatch::pipeline::step_graph::StepGraph;
use hipfire_runtime::mesh_family::{
    DecodeOut, EpochInput, LanePick, LaneTransferError, MeshFamily, MeshLanes,
};
use hipfire_runtime::multi_gpu::executor::{MeshRoute, MeshStepBindings, Result};
use hipfire_runtime::multi_gpu::Gpus;
use hipfire_runtime::spec::Speculator;
use hipfire_runtime::weight_manifest::{StateEntry, WeightEntry};
use rdna_compute::Gpu;

impl DotsOcrBundle {
    /// Attach spliced vision+text embeddings and an image identity hash for
    /// the next engine-loop request.
    pub fn set_pending_image_prefill(&mut self, image_hash: u64, embeds: Vec<f32>) {
        self.pending_image_hash = Some(image_hash);
        self.pending_embeds = Some(embeds);
    }

    /// Clear any unconsumed pending image prefill (e.g. on decline or error).
    pub fn clear_pending_image_prefill(&mut self) {
        self.pending_image_hash = None;
        self.pending_embeds = None;
    }

    pub fn stage_engine_lanes(
        &mut self,
        gpu: &mut Gpu,
        n: usize,
        sampled: bool,
        _drafter: Option<&mut dyn Speculator>,
    ) -> Result<()> {
        self.engine.stage_lanes(
            gpu,
            &self.config.text,
            &self.weights.text,
            &self.state,
            n,
            sampled,
        )
    }
}

impl MeshFamily for DotsOcrBundle {
    fn step_graph(&self, head: bool, top1: bool) -> Result<StepGraph> {
        qwen2_step_graph("dots-ocr", &self.config.text, head, top1)
    }

    fn manifest(&self) -> (&[WeightEntry], &[StateEntry]) {
        (&[], &self.engine.mesh_state)
    }

    fn n_layers(&self) -> usize {
        self.config.text.num_hidden_layers
    }

    fn vocab_size(&self) -> usize {
        self.config.text.vocab_size
    }

    fn admit(&self, gpus: &Gpus) -> Result<()> {
        match gpus.devices.len() {
            1 => Ok(()),
            n => Err(format!(
                "a dots-ocr load runs on a one-owner mesh, not {n} devices"
            )),
        }
    }

    fn position(&self) -> usize {
        self.state.next_pos
    }

    fn begin_prompt(&mut self, _gpus: &mut Gpus, prompt: &[u32], reused: usize) -> Result<()> {
        let res =
            self.engine
                .begin_prompt(&mut self.state, prompt, self.pending_image_hash, reused);
        if res.is_err() {
            self.clear_pending_image_prefill();
        }
        res
    }

    fn next_prompt_rows(
        &mut self,
        _gpus: &mut Gpus,
        prompt: &[u32],
        _limit: usize,
    ) -> Result<usize> {
        Ok(self.engine.next_prompt_rows(&self.state, prompt))
    }

    fn prompt_rows_done(&mut self, _gpus: &mut Gpus, prompt: &[u32], end: usize) -> Result<()> {
        if end >= prompt.len() {
            // Release spliced host embeddings once the prompt finishes.
            self.clear_pending_image_prefill();
        }
        Ok(())
    }

    fn prompt_epoch_drains(&self, _end: usize) -> bool {
        false
    }

    fn prepare_epoch(&mut self, _gpus: &mut Gpus, _route: MeshRoute, rows: usize) -> Result<usize> {
        Ok(rows)
    }

    fn with_bindings(
        &mut self,
        input: EpochInput<'_>,
        run: &mut dyn FnMut(&mut dyn MeshStepBindings) -> Result<()>,
    ) -> Result<()> {
        let res = self.engine.with_bindings(
            &self.config.text,
            &self.weights.text,
            &mut self.state,
            self.pending_embeds.as_deref(),
            input,
            run,
        );
        if res.is_err() {
            self.clear_pending_image_prefill();
        }
        res
    }

    fn mesh_lanes(&mut self) -> Option<&mut dyn MeshLanes> {
        self.engine
            .lanes
            .is_some()
            .then_some(self as &mut dyn MeshLanes)
    }
}

impl MeshLanes for DotsOcrBundle {
    fn lane_capacity(&self) -> usize {
        self.engine.lane_capacity()
    }

    fn free_lanes(&self) -> usize {
        self.engine.free_lanes()
    }

    fn lane_rows(&self) -> usize {
        self.lane_capacity()
    }

    /// Kept although off-mode lane rows drift from a cold turn's: with no host
    /// snapshot pool the record is the only multi-turn reuse, and
    /// `serve.batch_exact=off` accepts lane-row drift (exact modes stay row-exact).
    fn keeps_records(&self) -> bool {
        true
    }

    fn park(
        &mut self,
        _gpus: &mut Gpus,
        tag: u64,
        prompt: &[u32],
        ran: &[u32],
        _seed: u32,
        _remaining: usize,
    ) -> std::result::Result<(), LaneTransferError> {
        self.engine.park(&mut self.state, tag, prompt, ran)
    }

    fn unpark(
        &mut self,
        _gpus: &mut Gpus,
        tag: u64,
        tokens: &[u32],
        _drafter: Option<&mut dyn Speculator>,
    ) -> std::result::Result<(), LaneTransferError> {
        self.engine.unpark(&mut self.state, tag, tokens)
    }

    fn rewind_point(&self, tag: u64) -> Option<usize> {
        self.engine.rewind_point(tag)
    }

    fn mark_for(&self, ran: &[u32]) -> Option<usize> {
        self.engine.mark_for(ran)
    }

    fn step_lanes(
        &mut self,
        gpus: &mut Gpus,
        rows: &[(u64, u32, LanePick)],
    ) -> Result<Vec<DecodeOut>> {
        let gpu = device(gpus)?;
        self.engine.step_lanes(
            gpu,
            &self.config.text,
            &self.weights.text,
            &mut self.state,
            rows,
        )
    }

    fn free_lane(&mut self, tag: u64) {
        self.engine.free_lane(tag);
    }
}

#[cfg(test)]
mod tests {
    use hipfire_arch_qwen2::engine::{qwen2_state_manifest, qwen2_step_graph, Qwen2EngineState};
    use hipfire_arch_qwen2::qwen2::Qwen2Config;
    use hipfire_runtime::device_mesh::DeviceMesh;
    use hipfire_runtime::mesh_placement::BandPlacement;
    use hipfire_runtime::mesh_split::split_program;
    use hipfire_runtime::weight_manifest::plan_manifest;

    fn sample_cfg() -> Qwen2Config {
        Qwen2Config {
            hidden_size: 1536,
            num_hidden_layers: 28,
            num_attention_heads: 12,
            num_key_value_heads: 2,
            head_dim: 128,
            intermediate_size: 8960,
            vocab_size: 151936,
            max_position_embeddings: 131072,
            rope_theta: 1_000_000.0,
            rms_norm_eps: 1e-6,
            attention_bias: true,
            tie_word_embeddings: false,
            eos_token_id: 151673,
            eos_token_ids: vec![151643, 151673],
        }
    }

    #[test]
    fn step_program_plans_on_a_one_owner_mesh() {
        let cfg = sample_cfg();
        let mesh = DeviceMesh::single().unwrap();
        let placement = BandPlacement::uniform(&mesh, cfg.num_hidden_layers).unwrap();
        let state = qwen2_state_manifest(&cfg);
        let planned = plan_manifest(&[], &state, &mesh, cfg.num_hidden_layers, &placement).unwrap();
        for (head, top1) in [(false, false), (true, false), (true, true)] {
            let graph = qwen2_step_graph("dots-ocr", &cfg, head, top1).unwrap();
            split_program(&graph, &planned, &mesh).unwrap();
        }
    }

    #[test]
    fn image_hash_isolates_imgpad_prefix_reuse() {
        let cfg = sample_cfg();
        let mut eng = Qwen2EngineState::new(&cfg, true);
        let prompt = vec![10, 151665, 151665, 20, 30];
        eng.commit_live_prefix(&prompt, Some(0x1111), &mut prompt.len());
        // Same image reuses prefix up to prompt.len() - 1.
        assert_eq!(
            eng.live_prefix_len(&prompt, Some(0x1111), prompt.len(), 100),
            4
        );
        // Different image with identical <|imgpad|> token IDs reuses 0.
        assert_eq!(
            eng.live_prefix_len(&prompt, Some(0x2222), prompt.len(), 100),
            0
        );
        // Text-only turn after image turn reuses 0.
        assert_eq!(eng.live_prefix_len(&prompt, None, prompt.len(), 100), 0);
        // After reset_live (e.g., failed or aborted image turn), subsequent
        // text turn sees clean image hash and 0 stale reuse.
        eng.reset_live();
        assert_eq!(eng.live_image_hash, None);
        assert_eq!(
            eng.live_prefix_len(&prompt, Some(0x1111), prompt.len(), 100),
            0
        );
    }
}
