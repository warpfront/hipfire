// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// Copyright (c) 2026 HUSRCF
// hipfire — see LICENSE and NOTICE in the project root.

//! Per-request image embeddings and three-axis positions, and the Flash-Next
//! [`VisionEncoder`] of the shared engine vision seam. Image requests use
//! cold, eager AR and never publish a text-token-only prefix-cache entry.

use super::{BundleError, Qwen4Bundle};
use crate::gpu_forward::Qwen4GpuForwardError;
use crate::vision::{IMAGE_TOKEN_ID, VISION_END_TOKEN_ID, VISION_START_TOKEN_ID};
use hipfire_arch_qwen35_vl::mrope::{build_mrope_positions, MropePositions};
use hipfire_runtime::vision::{
    EmbedSplicePlan, ImagePayload, PrefillMedia, VisionEncodeError, VisionEncoder, VisionGeometry,
    VisionPlaceholderSpec, DEFAULT_MROPE_SECTION,
};
use rdna_compute::qsa_mrope::QsaMrope;
use rdna_compute::{Gpu, GpuTensor};

pub use hipfire_arch_qwen35_vl::mrope::ImageSpan;

pub(crate) struct ImageContext {
    prompt: Vec<u32>,
    /// First visual row and visual row count of the one image.
    start: usize,
    len: usize,
    positions: GpuTensor,
    visual: GpuTensor,
    delta: i32,
}

fn invalid(message: impl Into<String>) -> BundleError {
    BundleError::Forward(format!("qwen4 image: {}", message.into()))
}

/// Check that `prompt` holds exactly one framed image whose visual rows are
/// `[start, start + len)`, and no video token. Returns the image end.
fn check_framed_image(prompt: &[u32], start: usize, len: usize) -> Result<usize, BundleError> {
    let end = start
        .checked_add(len)
        .ok_or_else(|| invalid("image span overflows"))?;
    if prompt.len() > i32::MAX as usize / 12 || start == 0 || len == 0 || end >= prompt.len() {
        return Err(invalid("invalid image span or merged grid"));
    }
    if prompt[start - 1] != VISION_START_TOKEN_ID
        || prompt[end] != VISION_END_TOKEN_ID
        || prompt[start..end].iter().any(|&id| id != IMAGE_TOKEN_ID)
        || prompt[..start].contains(&IMAGE_TOKEN_ID)
        || prompt[end..].contains(&IMAGE_TOKEN_ID)
        || prompt.contains(&248057)
    {
        return Err(invalid(
            "expected exactly one framed image and no video tokens",
        ));
    }
    Ok(end)
}

fn positions_for_image(
    prompt: &[u32],
    span: ImageSpan,
    merge: usize,
) -> Result<MropePositions, BundleError> {
    let grid_tokens = span
        .grid_h
        .checked_mul(span.grid_w)
        .and_then(|n| merge.checked_mul(merge).filter(|&m| m > 0).map(|m| n / m));
    if merge == 0
        || span.grid_h == 0
        || span.grid_w == 0
        || span.grid_h % merge != 0
        || span.grid_w % merge != 0
        || grid_tokens != Some(span.len)
    {
        return Err(invalid("invalid image span or merged grid"));
    }
    check_framed_image(prompt, span.start, span.len)?;
    let positions = build_mrope_positions(prompt.len(), &[span], merge);
    if positions.positions.len() != prompt.len() {
        return Err(invalid("image position count differs from prompt tokens"));
    }
    Ok(positions)
}

/// The `(start, len)` visual rows of a cold engine image prompt: exactly one
/// framed image in a prompt of at most `max_seq_len` tokens, all of its
/// `visual_numel / hidden_size` embedding rows spliced at its slots, and a
/// whole-prompt three-axis position schedule.
fn image_rows_from_plan(
    prompt: &[u32],
    plan: &EmbedSplicePlan,
    visual_numel: usize,
    hidden_size: usize,
    max_seq_len: usize,
) -> Result<(usize, usize), BundleError> {
    if prompt.len() > max_seq_len || visual_numel % hidden_size != 0 {
        return Err(invalid(
            "visual embedding width or context length is invalid",
        ));
    }
    let [span] = plan.spans() else {
        return Err(invalid("expected exactly one image span"));
    };
    let mrope = plan
        .mrope()
        .ok_or_else(|| invalid("image prefill carries no three-axis positions"))?;
    if span.emb_row_start != 0
        || span.len != visual_numel / hidden_size
        || plan.prompt_start() != 0
        || plan.prompt_end() != prompt.len()
        || mrope.positions.len() != prompt.len()
        || mrope.section != DEFAULT_MROPE_SECTION
    {
        return Err(invalid(
            "image prefill must splice every visual row of a cold whole prompt",
        ));
    }
    check_framed_image(prompt, span.slot_start, span.len)?;
    Ok((span.slot_start, span.len))
}

impl ImageContext {
    pub(crate) fn mrope(&self) -> QsaMrope<'_> {
        QsaMrope {
            positions: &self.positions,
            prompt_rows: self.prompt.len(),
            delta: self.delta,
            section: DEFAULT_MROPE_SECTION,
        }
    }

    pub(crate) fn splice(
        &self,
        gpu: &mut Gpu,
        embeddings: &GpuTensor,
        position: usize,
        rows: usize,
        dim: usize,
    ) -> Result<(), Qwen4GpuForwardError> {
        let start = position.max(self.start);
        let end = (position + rows).min(self.start + self.len);
        if start < end {
            gpu.memcpy_dtod_at_auto(
                &embeddings.buf,
                (start - position) * dim * 4,
                &self.visual.buf,
                (start - self.start) * dim * 4,
                (end - start) * dim * 4,
            )?;
        }
        Ok(())
    }

    pub(crate) fn free(self, gpu: &mut Gpu) -> Result<(), hip_bridge::HipError> {
        let first = gpu.free_tensor(self.positions);
        let second = gpu.free_tensor(self.visual);
        first.and(second)
    }
}

impl Qwen4Bundle {
    /// Image state cannot enter prefix snapshots. A promotion moves it into
    /// the lane cell whole (positions, visual rows and delta), so the lane
    /// decodes with the same mRoPE the resident state used.
    pub fn image_context_active(&self) -> bool {
        self.image_context.is_some()
    }

    /// The preconditions of an image request on a freshly reset singleton:
    /// eager HIP and a resident tower as wide as the trunk. Returns the
    /// tower's spatial merge size.
    fn check_image_admission(&self, gpu: &Gpu) -> Result<usize, BundleError> {
        if self.state.position != 0 || self.image_context.is_some() {
            return Err(invalid("reset the request before preparing an image"));
        }
        if self.ep.is_some() || self.pp.is_some() {
            return Err(invalid("image requests require the singleton GPU route"));
        }
        if gpu.graphs.capture_mode || gpu.replay.is_recording() {
            return Err(invalid(
                "image requests require eager HIP outside graph capture",
            ));
        }
        let (vision, _) = self
            .vision
            .as_ref()
            .ok_or_else(|| invalid("vision sidecar is not loaded"))?;
        if self.config.hidden_size != vision.out_hidden_size {
            return Err(invalid("visual embedding width differs from the trunk"));
        }
        Ok(vision.spatial_merge_size)
    }

    /// Take ownership of the image's device rows and positions for the
    /// request. `visual` is freed on failure.
    fn attach_image(
        &mut self,
        gpu: &mut Gpu,
        prompt: &[u32],
        (start, len): (usize, usize),
        positions: &[[i32; 3]],
        delta: i32,
        visual: GpuTensor,
    ) -> Result<(), BundleError> {
        let bytes: Vec<u8> = positions
            .iter()
            .flat_map(|p| p.iter())
            .flat_map(|p| p.to_ne_bytes())
            .collect();
        let positions = match gpu.upload_raw(&bytes, &[bytes.len()]) {
            Ok(positions) => positions,
            Err(error) => {
                let _ = gpu.free_tensor(visual);
                return Err(BundleError::Hip(error));
            }
        };
        self.image_context = Some(ImageContext {
            prompt: prompt.to_vec(),
            start,
            len,
            positions,
            visual,
            delta,
        });
        // Reuse the existing per-request route override (also used by DFlash2
        // capture). A following reset starts a fresh NPU request normally.
        if let Some(forward) = self.execution.as_mut() {
            forward.npu_trunk_request_gpu_only("image embeddings and three-axis positions");
        }
        gpu.replay.set_forward_eligible(false);
        Ok(())
    }

    /// Attach one image to a freshly reset singleton. Neither cache admission
    /// nor state reset is implicit: a caller must cold-reset before preparing.
    pub fn prepare_image_context(
        &mut self,
        gpu: &mut Gpu,
        prompt: &[u32],
        visual_rows: &[f32],
        span: ImageSpan,
    ) -> Result<(), BundleError> {
        let merge = self.check_image_admission(gpu)?;
        if prompt.is_empty()
            || prompt.len() > self.state.max_seq_len
            || span.len.checked_mul(self.config.hidden_size) != Some(visual_rows.len())
            || visual_rows.iter().any(|v| !v.is_finite())
        {
            return Err(invalid(
                "visual embedding width, values or context length is invalid",
            ));
        }
        let built = positions_for_image(prompt, span, merge)?;
        let visual = gpu
            .upload_f32(visual_rows, &[span.len, self.config.hidden_size])
            .map_err(BundleError::Hip)?;
        self.attach_image(
            gpu,
            prompt,
            (span.start, span.len),
            &built.positions,
            built.rope_delta,
            visual,
        )
    }

    /// Prefill only the image-conditioned cold prompt, with final-row logits.
    /// No text prefix/session cache is consulted or populated.
    pub fn prefill_image_final(
        &mut self,
        gpu: &mut Gpu,
        prompt: &[u32],
        logits: &GpuTensor,
    ) -> Result<(), BundleError> {
        let image = self
            .image_context
            .as_ref()
            .ok_or_else(|| invalid("image context is not prepared"))?;
        if self.state.position != 0 || image.prompt != prompt {
            return Err(invalid("image prefill requires its exact cold prompt"));
        }
        self.forward_chunk_final_incumbent(gpu, prompt, logits, None)
    }

    /// Begin a cold engine image prompt (`MeshFamily::begin_multimodal_prompt`):
    /// the turn neither restores nor captures token-keyed session state, so
    /// its image-pad rows never alias a text prefix. `media` is consumed; its
    /// device rows are freed on failure.
    pub(crate) fn begin_image_prompt(
        &mut self,
        gpu: &mut Gpu,
        prompt: &[u32],
        media: PrefillMedia,
    ) -> Result<(), BundleError> {
        let PrefillMedia {
            plan,
            visual_embeds,
            ..
        } = media;
        let Some(visual) = visual_embeds else {
            return Err(invalid("image prefill carries no visual rows"));
        };
        let rows = match image_rows_from_plan(
            prompt,
            &plan,
            visual.numel(),
            self.config.hidden_size,
            self.state.max_seq_len,
        ) {
            Ok(rows) => rows,
            Err(error) => {
                let _ = gpu.free_tensor(visual);
                return Err(error);
            }
        };
        // Drop the previous turn's pending captures with the live state.
        if let Some(session) = self.session.as_mut() {
            session.abort(gpu);
        }
        let ready = self
            .reset(gpu)
            .and_then(|()| self.check_image_admission(gpu));
        if let Err(error) = ready {
            let _ = gpu.free_tensor(visual);
            return Err(error);
        }
        self.set_ple_lookahead(&[]);
        let mrope = plan
            .mrope()
            .expect("image_rows_from_plan checked the schedule");
        self.attach_image(
            gpu,
            prompt,
            rows,
            &mrope.positions,
            mrope.rope_delta,
            visual,
        )
    }

    pub(crate) fn clear_image_context(&mut self, gpu: &mut Gpu) -> Result<(), BundleError> {
        // free_tensor returns allocations to a reusable pool. A failed forward
        // may still have in-flight readers; retain ownership if the fence fails.
        if self.image_context.is_some() {
            gpu.hip.device_synchronize().map_err(BundleError::Hip)?;
        }
        if let Some(image) = self.image_context.take() {
            image.free(gpu).map_err(BundleError::Hip)?;
        }
        Ok(())
    }
}

/// Flash-Next renders one framed image per request through its resident
/// tower; the trunk splices the tower's rows and reads three-axis positions.
impl VisionEncoder for Qwen4Bundle {
    fn spec(&self) -> VisionPlaceholderSpec {
        VisionPlaceholderSpec::Framed {
            start_token: Some(VISION_START_TOKEN_ID),
            pad_token: IMAGE_TOKEN_ID,
            end_token: Some(VISION_END_TOKEN_ID),
        }
    }

    fn probe(&self, payload: &ImagePayload) -> Result<VisionGeometry, String> {
        let (config, _) = self
            .vision
            .as_ref()
            .ok_or("qwen4 vision tower is not loaded")?;
        let (height, width) = crate::image::admit_resized_grid(
            payload.height as usize,
            payload.width as usize,
            config.patch_size,
            config.spatial_merge_size,
        )?;
        let (grid_h, grid_w) = (height / config.patch_size, width / config.patch_size);
        let merge = config.spatial_merge_size;
        Ok(VisionGeometry {
            n_visual_tokens: (grid_h / merge) * (grid_w / merge),
            grid_h,
            grid_w,
            tiles: None,
        })
    }

    fn encode(
        &self,
        gpu: &mut Gpu,
        payload: &ImagePayload,
        _sole_image: bool, // Flash-Next renders one image per request.
        abort: &dyn Fn() -> bool,
    ) -> Result<Option<GpuTensor>, VisionEncodeError> {
        let (config, weights) = self
            .vision
            .as_ref()
            .ok_or_else(|| VisionEncodeError::Device("qwen4 vision tower is not loaded".into()))?;
        let (pixels, height, width) = crate::image::load_and_preprocess_from_bytes(
            &payload.bytes,
            config.patch_size,
            config.spatial_merge_size,
        )
        .map_err(VisionEncodeError::Validation)?;
        if abort() {
            return Ok(None);
        }
        let rows = crate::vision::encode(gpu, weights, config, &pixels, height, width)
            .map_err(|e| VisionEncodeError::Device(format!("qwen4 vision encode: {e}")))?;
        if rows.iter().any(|v| !v.is_finite()) {
            return Err(VisionEncodeError::Device(
                "qwen4 vision encode produced non-finite rows".into(),
            ));
        }
        let width = config.out_hidden_size;
        gpu.upload_f32(&rows, &[rows.len() / width, width])
            .map(Some)
            .map_err(|e| VisionEncodeError::Device(format!("qwen4 visual row upload: {e:?}")))
    }

    fn mrope_section(&self) -> Option<[usize; 3]> {
        Some(DEFAULT_MROPE_SECTION)
    }

    fn spatial_merge_size(&self) -> usize {
        self.vision
            .as_ref()
            .map_or(2, |(config, _)| config.spatial_merge_size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hipfire_runtime::vision::{MropeSchedule, SpliceSpan};

    fn fixture() -> (Vec<u32>, ImageSpan) {
        let mut prompt = vec![1, VISION_START_TOKEN_ID];
        prompt.extend([IMAGE_TOKEN_ID; 6]);
        prompt.extend([VISION_END_TOKEN_ID, 2, 3]);
        (
            prompt,
            ImageSpan {
                start: 2,
                len: 6,
                grid_h: 4,
                grid_w: 6,
            },
        )
    }

    fn plan_for(prompt: &[u32], spans: Vec<SpliceSpan>, mrope: bool) -> EmbedSplicePlan {
        let (_, span) = fixture();
        let schedule = mrope.then(|| {
            MropeSchedule::from_positions(
                0,
                build_mrope_positions(prompt.len(), &[span], 2),
                DEFAULT_MROPE_SECTION,
            )
        });
        EmbedSplicePlan::new(spans, 0, prompt.len(), schedule).unwrap()
    }

    fn whole_span() -> SpliceSpan {
        SpliceSpan {
            slot_start: 2,
            len: 6,
            emb_row_start: 0,
        }
    }

    const HIDDEN: usize = 4;

    /// [`image_rows_from_plan`] of `visual_rows` whole rows in a context the
    /// prompt fills.
    fn rows_of(
        prompt: &[u32],
        plan: &EmbedSplicePlan,
        visual_rows: usize,
    ) -> Result<(usize, usize), BundleError> {
        image_rows_from_plan(prompt, plan, visual_rows * HIDDEN, HIDDEN, prompt.len())
    }

    #[test]
    fn rectangular_image_positions_and_decode_cursor() {
        let (prompt, span) = fixture();
        let p = positions_for_image(&prompt, span, 2).unwrap();
        assert_eq!(
            &p.positions[2..8],
            &[
                [2, 2, 2],
                [2, 2, 3],
                [2, 2, 4],
                [2, 3, 2],
                [2, 3, 3],
                [2, 3, 4]
            ]
        );
        assert_eq!(&p.positions[8..], &[[5; 3], [6; 3], [7; 3]]);
        assert_eq!(p.rope_delta, -3);
        assert_eq!(prompt.len() as i32 + p.rope_delta, 8);
    }
    #[test]
    fn malformed_image_spans_fail_before_allocation() {
        let (prompt, span) = fixture();
        for bad in [
            ImageSpan { len: 5, ..span },
            ImageSpan { grid_h: 3, ..span },
            ImageSpan {
                start: usize::MAX,
                ..span
            },
            ImageSpan { start: 0, ..span },
        ] {
            assert!(positions_for_image(&prompt, bad, 2).is_err());
        }
        assert!(positions_for_image(&prompt, span, 0).is_err());
        let mut bad = prompt.clone();
        bad[4] = 7;
        assert!(positions_for_image(&bad, span, 2).is_err());
        let mut bad = prompt;
        bad[0] = 248057;
        assert!(positions_for_image(&bad, span, 2).is_err());
    }
    #[test]
    fn pooled_key_position_uses_original_block_start() {
        let (prompt, span) = fixture();
        let p = positions_for_image(&prompt, span, 2).unwrap();
        // A four-token group that begins within the picture uses its three
        // grid coordinates, even when later rows straddle the image boundary.
        assert_eq!(p.positions[4], [2, 2, 4]);
        assert_ne!(p.positions[4], [4; 3]);
        assert_eq!(p.positions[8], [5; 3]);
    }

    #[test]
    fn engine_plan_matches_legacy_positions() {
        let (prompt, span) = fixture();
        let plan = plan_for(&prompt, vec![whole_span()], true);
        assert_eq!(rows_of(&prompt, &plan, 6).unwrap(), (2, 6));
        let legacy = positions_for_image(&prompt, span, 2).unwrap();
        let mrope = plan.mrope().unwrap();
        assert_eq!(mrope.positions, legacy.positions);
        assert_eq!(mrope.rope_delta, legacy.rope_delta);
    }

    #[test]
    fn engine_plan_refuses_partial_or_unframed_media() {
        let (prompt, _) = fixture();
        // No three-axis schedule.
        let plan = plan_for(&prompt, vec![whole_span()], false);
        assert!(rows_of(&prompt, &plan, 6).is_err());
        // Rows covered by a reused prefix (offset embedding rows).
        let shifted = SpliceSpan {
            emb_row_start: 1,
            ..whole_span()
        };
        let plan = plan_for(&prompt, vec![shifted], true);
        assert!(rows_of(&prompt, &plan, 6).is_err());
        // Two runs for one image.
        let halves = vec![
            SpliceSpan {
                len: 3,
                ..whole_span()
            },
            SpliceSpan {
                slot_start: 5,
                len: 3,
                emb_row_start: 3,
            },
        ];
        let plan = plan_for(&prompt, halves, true);
        assert!(rows_of(&prompt, &plan, 6).is_err());
        // Fewer encoded rows than slots.
        let plan = plan_for(&prompt, vec![whole_span()], true);
        assert!(rows_of(&prompt, &plan, 5).is_err());
        // A second image-pad token outside the frame.
        let mut doubled = prompt.clone();
        doubled[10] = IMAGE_TOKEN_ID;
        let plan = plan_for(&doubled, vec![whole_span()], true);
        assert!(rows_of(&doubled, &plan, 6).is_err());
    }

    /// Each plan check alone refuses a plan the other checks would accept.
    #[test]
    fn engine_plan_checks_each_bound_alone() {
        let (prompt, span) = fixture();
        let schedule = |base: usize, n: usize, section: [usize; 3]| {
            MropeSchedule::from_positions(base, build_mrope_positions(n, &[span], 2), section)
        };
        let build = |spans: Vec<SpliceSpan>, start, len, mrope| {
            EmbedSplicePlan::new(spans, start, len, Some(mrope)).unwrap()
        };
        let n = prompt.len();
        // Two spans whose first span alone matches the encoded rows.
        let second = SpliceSpan {
            slot_start: 9,
            len: 1,
            emb_row_start: 6,
        };
        let plan = build(
            vec![whole_span(), second],
            0,
            n,
            schedule(0, n, DEFAULT_MROPE_SECTION),
        );
        assert!(rows_of(&prompt, &plan, 6).is_err());
        // A plan that starts after slot 0 (a reused prefix); it still ends at
        // the prompt end and its schedule still has a row per prompt token.
        let plan = build(
            vec![whole_span()],
            1,
            n - 1,
            schedule(1, n, DEFAULT_MROPE_SECTION),
        );
        assert!(rows_of(&prompt, &plan, 6).is_err());
        // A plan that ends before the prompt end.
        let plan = build(
            vec![whole_span()],
            0,
            n - 1,
            schedule(0, n, DEFAULT_MROPE_SECTION),
        );
        assert!(rows_of(&prompt, &plan, 6).is_err());
        // A position schedule shorter than the prompt.
        let plan = build(
            vec![whole_span()],
            0,
            n,
            schedule(0, n - 1, DEFAULT_MROPE_SECTION),
        );
        assert!(rows_of(&prompt, &plan, 6).is_err());
        // A section other than the one the QSA mRoPE kernels read.
        let plan = build(vec![whole_span()], 0, n, schedule(0, n, [16, 8, 8]));
        assert!(rows_of(&prompt, &plan, 6).is_err());
        // The same plan with every bound right is accepted.
        let plan = build(
            vec![whole_span()],
            0,
            n,
            schedule(0, n, DEFAULT_MROPE_SECTION),
        );
        assert_eq!(rows_of(&prompt, &plan, 6).unwrap(), (2, 6));
    }

    /// The context and row-width bounds of `begin_image_prompt` each refuse
    /// alone a plan that every other check accepts.
    #[test]
    fn engine_plan_checks_context_and_row_width() {
        let (prompt, _) = fixture();
        let plan = plan_for(&prompt, vec![whole_span()], true);
        let n = prompt.len();
        // A prompt one token longer than the context.
        assert!(image_rows_from_plan(&prompt, &plan, 6 * HIDDEN, HIDDEN, n - 1).is_err());
        // Six whole rows and a partial row: the whole-row count still matches.
        assert!(image_rows_from_plan(&prompt, &plan, 6 * HIDDEN + 1, HIDDEN, n).is_err());
        // A prompt that fails a bound and a plan check gets the bound error:
        // five whole rows for six slots, or no three-axis positions.
        for (numel, context, mrope) in [(5 * HIDDEN + 1, n, true), (6 * HIDDEN, n - 1, false)] {
            let plan = plan_for(&prompt, vec![whole_span()], mrope);
            let error = image_rows_from_plan(&prompt, &plan, numel, HIDDEN, context).unwrap_err();
            assert!(
                error.to_string().contains("context length is invalid"),
                "{error}"
            );
        }
        assert_eq!(
            image_rows_from_plan(&prompt, &plan, 6 * HIDDEN, HIDDEN, n).unwrap(),
            (2, 6)
        );
    }
}
