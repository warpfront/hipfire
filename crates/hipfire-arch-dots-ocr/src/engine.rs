// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! dots-ocr (`arch_id = 8`) G12 engine-loop family ([`MeshFamily`]),
//! multi-lane decode ([`MeshLanes`]), and shared vision seam ([`VisionEncoder`]).
//!
//! Text decoding and lane storage delegate to `hipfire_arch_qwen2::engine::Qwen2EngineState`.
//! Multimodal prompts arrive through `MeshFamily::begin_multimodal_prompt` with
//! device-resident visual embeddings, an [`EmbedSplicePlan`], and a content-addressed
//! [`MediaIdentity`] so `<|imgpad|>` positions splice on-device and never alias
//! across distinct images.

use crate::dots_ocr;
use crate::image as dots_image;
use crate::spec_impl::DotsOcrBundle;
use hipfire_arch_qwen2::engine::{device, qwen2_step_graph};
use hipfire_dispatch::pipeline::step_graph::StepGraph;
use hipfire_runtime::mesh_family::{
    adaptive_prompt_limit, DecodeOut, EpochInput, LanePick, LaneTransferError, MeshFamily,
    MeshLanes,
};
use hipfire_runtime::multi_gpu::executor::{MeshRoute, MeshStepBindings, Result};
use hipfire_runtime::multi_gpu::Gpus;
use hipfire_runtime::spec::Speculator;
use hipfire_runtime::tokenizer::Tokenizer;
use hipfire_runtime::vision::{
    expand_placeholders, ExpandedPrompt, ImageFingerprint, ImagePayload, PrefillMedia,
    VisionEncodeError, VisionEncoder, VisionGeometry, VisionPlaceholderSpec,
};
use hipfire_runtime::weight_manifest::{StateEntry, WeightEntry};
use rdna_compute::{Gpu, GpuTensor};

impl DotsOcrBundle {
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

    pub(crate) fn release_pending_media(&mut self, gpu: &mut Gpu) {
        if let Some(pm) = self.pending_media.take() {
            pm.free_gpu(gpu);
        }
    }
}

/// Preprocess raw image bytes for dots.ocr on CPU, classifying decode and
/// resize failures as [`VisionEncodeError::Validation`] so the engine preserves
/// live GPU/KV state instead of triggering a fail-closed rollback.
pub(crate) fn preprocess_dots_ocr_payload(
    payload: &ImagePayload,
) -> std::result::Result<dots_image::PreprocessedImage, VisionEncodeError> {
    dots_image::preprocess_image_bytes(&payload.bytes).map_err(|e| {
        VisionEncodeError::Validation(format!("dots.ocr image preprocess failed: {e}"))
    })
}

impl VisionEncoder for DotsOcrBundle {
    fn spec(&self) -> VisionPlaceholderSpec {
        VisionPlaceholderSpec::Framed {
            start_token: Some(dots_ocr::IMG_START_ID),
            pad_token: dots_ocr::IMGPAD_ID,
            end_token: Some(dots_ocr::IMG_END_ID),
        }
    }

    fn probe(&self, payload: &ImagePayload) -> std::result::Result<VisionGeometry, String> {
        let (resized_h, resized_w) =
            dots_image::smart_resize(payload.height as usize, payload.width as usize)?;
        let grid_h = resized_h / dots_image::PATCH_SIZE;
        let grid_w = resized_w / dots_image::PATCH_SIZE;
        let merge = dots_image::SPATIAL_MERGE_SIZE;
        let n_visual_tokens = (grid_h * grid_w) / (merge * merge);
        Ok(VisionGeometry {
            n_visual_tokens,
            grid_h,
            grid_w,
            tiles: None,
        })
    }

    fn encode(
        &self,
        gpu: &mut Gpu,
        payload: &ImagePayload,
        _sole_image: bool,
        abort: &dyn Fn() -> bool,
    ) -> std::result::Result<Option<GpuTensor>, VisionEncodeError> {
        let img = preprocess_dots_ocr_payload(payload)?;
        let n_patches = img.n_patches();
        let n_visual = img.n_visual_tokens();
        eprintln!(
            "[dots-ocr] grid {}x{}, {} patches -> {} visual tokens",
            img.grid_h, img.grid_w, n_patches, n_visual
        );
        if abort() {
            return Ok(None);
        }
        let patch_cols = img.patches.len() / n_patches;
        let patches_gpu = gpu
            .upload_f32(&img.patches, &[n_patches, patch_cols])
            .map_err(|e| {
                VisionEncodeError::Device(format!("dots.ocr patch upload failed: {e:?}"))
            })?;
        let encoded = dots_ocr::vision_forward(
            gpu,
            &self.weights.vision,
            &self.config.vision,
            &patches_gpu,
            img.grid_h,
            img.grid_w,
            abort,
        );
        let _ = gpu.free_tensor(patches_gpu);
        encoded.map_err(|e| {
            VisionEncodeError::Device(format!("dots.ocr vision_forward failed: {e:?}"))
        })
    }

    fn max_images(&self) -> usize {
        1
    }

    fn spatial_merge_size(&self) -> usize {
        dots_image::SPATIAL_MERGE_SIZE
    }

    fn render_image_prompt(
        &self,
        tokenizer: &Tokenizer,
        prompt: &str,
        geometries: &[VisionGeometry],
        fingerprints: &[ImageFingerprint],
    ) -> std::result::Result<Option<ExpandedPrompt>, String> {
        let prompt_toks = tokenizer.encode(prompt);
        const SLOT_SENTINEL: u32 = u32::MAX;
        let mut template = Vec::with_capacity(prompt_toks.len() + 3);
        template.push(220); // leading byte-BPE space before <|img|>
        template.push(SLOT_SENTINEL);
        template.extend_from_slice(&prompt_toks);
        template.push(dots_ocr::ASSISTANT_ID);
        expand_placeholders(
            &template,
            SLOT_SENTINEL,
            &self.spec(),
            geometries,
            fingerprints,
            |_, _| Err("dots-ocr does not use tiled markers".into()),
        )
        .map(Some)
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

    fn begin_prompt(&mut self, gpus: &mut Gpus, prompt: &[u32], reused: usize) -> Result<()> {
        self.begin_multimodal_prompt(gpus, prompt, reused, None)
    }

    fn begin_multimodal_prompt(
        &mut self,
        gpus: &mut Gpus,
        prompt: &[u32],
        reused: usize,
        media: Option<PrefillMedia>,
    ) -> Result<()> {
        if let Some(gpu) = gpus.devices.first_mut() {
            self.release_pending_media(gpu);
        }
        let media_id = media.as_ref().map(|m| &m.identity);
        let res = self
            .engine
            .begin_prompt(&mut self.state, prompt, media_id, reused);
        match res {
            Ok(()) => {
                self.pending_media = media;
                Ok(())
            }
            Err(err) => {
                if let (Some(pm), Some(gpu)) = (media, gpus.devices.first_mut()) {
                    pm.free_gpu(gpu);
                }
                Err(err)
            }
        }
    }

    fn next_prompt_rows(
        &mut self,
        _gpus: &mut Gpus,
        prompt: &[u32],
        limit: usize,
    ) -> Result<usize> {
        Ok(self
            .engine
            .next_prompt_rows(&self.state, prompt)
            .min(adaptive_prompt_limit(limit)))
    }

    fn prompt_rows_done(&mut self, gpus: &mut Gpus, prompt: &[u32], end: usize) -> Result<()> {
        if end >= prompt.len() {
            if let Some(gpu) = gpus.devices.first_mut() {
                self.release_pending_media(gpu);
            }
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
        self.engine.with_bindings(
            &self.config.text,
            &self.weights.text,
            &mut self.state,
            Some(&mut self.pending_media),
            input,
            run,
        )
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
    use hipfire_runtime::vision::{ImageFingerprint, MediaIdentity, MediaSlot};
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
    fn media_identity_isolates_imgpad_prefix_reuse() {
        let cfg = sample_cfg();
        let mut eng = Qwen2EngineState::new(&cfg, true);
        let prompt = vec![220, 151666, 151665, 151665, 151667, 20, 30];
        let media_a = MediaIdentity::new(vec![MediaSlot {
            fingerprint: ImageFingerprint::from_bytes(b"img-A"),
            slot_start: 2,
            len: 2,
        }]);
        let media_b = MediaIdentity::new(vec![MediaSlot {
            fingerprint: ImageFingerprint::from_bytes(b"img-B"),
            slot_start: 2,
            len: 2,
        }]);
        eng.commit_live_prefix(&prompt, &media_a, &mut prompt.len());
        // Same image reuses prefix up to prompt.len() - 1.
        assert_eq!(
            eng.live_prefix_len(&prompt, Some(&media_a), prompt.len(), 100),
            6
        );
        // Different image with identical <|imgpad|> token IDs reuses 0.
        assert_eq!(
            eng.live_prefix_len(&prompt, Some(&media_b), prompt.len(), 100),
            0
        );
        // Text-only turn after image turn reuses 0.
        assert_eq!(eng.live_prefix_len(&prompt, None, prompt.len(), 100), 0);
        // After reset_live (e.g., failed or aborted image turn), subsequent
        // turn sees clean media identity and 0 stale reuse.
        eng.reset_live();
        assert!(eng.live_media.is_empty());
        assert_eq!(
            eng.live_prefix_len(&prompt, Some(&media_a), prompt.len(), 100),
            0
        );
    }

    #[test]
    fn preprocess_dots_ocr_payload_classifies_corrupt_bytes_as_validation_and_decodes_valid_png() {
        use super::preprocess_dots_ocr_payload;
        use hipfire_runtime::vision::{ImagePayload, VisionEncodeError};
        use std::io::Cursor;

        // Corrupt bytes must classify as Validation, never Device.
        let bad = ImagePayload {
            bytes: b"not-a-valid-image".to_vec(),
            width: 28,
            height: 28,
            fingerprint: ImageFingerprint::from_bytes(b"not-a-valid-image"),
        };
        match preprocess_dots_ocr_payload(&bad) {
            Err(VisionEncodeError::Validation(msg)) => {
                assert!(
                    msg.contains("dots.ocr image preprocess failed"),
                    "unexpected message: {msg}"
                );
            }
            Err(e @ (VisionEncodeError::Device(_) | VisionEncodeError::TerminalSync(_))) => {
                panic!("corrupt image bytes misclassified as a device error: {e:?}");
            }
            Ok(_) => panic!("corrupt image bytes must fail preprocess"),
        }

        // Valid 56x56 PNG (MIN_PIXELS = 56*56) decodes cleanly to a 4x4 patch grid (4 visual tokens).
        let rgb = image::RgbImage::new(56, 56);
        let mut png_bytes = Vec::new();
        rgb.write_to(&mut Cursor::new(&mut png_bytes), image::ImageFormat::Png)
            .expect("encode 56x56 png");
        let good = ImagePayload {
            fingerprint: ImageFingerprint::from_bytes(&png_bytes),
            bytes: png_bytes,
            width: 56,
            height: 56,
        };
        let pre = preprocess_dots_ocr_payload(&good).expect("valid 56x56 png must preprocess");
        assert_eq!(pre.grid_h, 4);
        assert_eq!(pre.grid_w, 4);
        assert_eq!(pre.n_visual_tokens(), 4);
    }
}
