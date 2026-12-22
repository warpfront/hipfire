// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// Copyright (c) 2026 HUSRCF
// hipfire — see LICENSE and NOTICE in the project root.

//! Flash-Next single-image generation. Image turns are cold AR requests:
//! their image identity is never confused with a text-only prefix cache key.
//! On the engine loop the turn runs through the shared vision seam
//! (`engine::run::run_multimodal`); explicit `legacy` keeps the ordinary AR
//! producer, which owns sampling, typed emission and cancellation there.
//! Flash-Next tower admission is resident-only: `auto` and `on` use the same
//! resident backend as `resident`; `on` requires a tower at load.

use base64::Engine;
use hipfire_arch_qwen35_vl::mrope::ImageSpan;
use hipfire_arch_qwen4::image;
use hipfire_loader::LoadedModel;
use rdna_compute::Gpu;

use crate::ar::GenerationRoute;
use crate::engine::run::{MultimodalInput, Outcome};
use crate::vision::{GenerateVLParams, ImageSource};

/// Template stand-in for the one framed image before placeholder expansion.
const IMAGE_SLOT_SENTINEL: u32 = u32::MAX;

/// Standard AR request controls, kept separate from the legacy VL contract
/// so other architecture producers retain their existing API.
pub struct Qwen4VisionControls<'a> {
    pub top_k: Option<u32>,
    pub min_p: Option<f32>,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub stop: &'a [String],
    pub enable_thinking: bool,
    pub reasoning_effort: Option<&'a str>,
}

/// Index of the one framed image placeholder. Refuse ambiguous markers
/// instead of conditioning only part of a prompt on an image.
fn image_slot(tokens: &[u32], image_id: u32, start_id: u32, end_id: u32) -> Result<usize, String> {
    let mut markers = tokens.iter().enumerate().filter(|(_, id)| **id == image_id);
    let start = markers
        .next()
        .map(|(i, _)| i)
        .ok_or_else(|| "qwen4 vision: prompt has no image placeholder".to_string())?;
    if markers.next().is_some()
        || start == 0
        || tokens.get(start - 1) != Some(&start_id)
        || tokens.get(start + 1) != Some(&end_id)
    {
        return Err("qwen4 vision: expected one framed image placeholder".into());
    }
    Ok(start)
}

/// Expand exactly one framed image placeholder.
fn expand_image_placeholder(
    tokens: &[u32],
    image_id: u32,
    start_id: u32,
    end_id: u32,
    visual_tokens: usize,
) -> Result<(Vec<u32>, usize), String> {
    if visual_tokens == 0 {
        return Err("qwen4 vision: image has no visual tokens".into());
    }
    let start = image_slot(tokens, image_id, start_id, end_id)?;
    let capacity = tokens
        .len()
        .checked_add(visual_tokens - 1)
        .ok_or_else(|| "qwen4 vision: prompt length overflow".to_string())?;
    let mut expanded = Vec::with_capacity(capacity);
    expanded.extend_from_slice(&tokens[..start]);
    expanded.extend(std::iter::repeat_n(image_id, visual_tokens));
    expanded.extend_from_slice(&tokens[start + 1..]);
    Ok((expanded, start))
}

/// The rendered cold prompt with its one framed image (`start`, pad, `end`)
/// replaced by [`IMAGE_SLOT_SENTINEL`], the template the shared placeholder
/// expansion takes.
fn image_template(tokens: &[u32]) -> Result<Vec<u32>, String> {
    use hipfire_arch_qwen4::vision::{IMAGE_TOKEN_ID, VISION_END_TOKEN_ID, VISION_START_TOKEN_ID};
    let slot = image_slot(
        tokens,
        IMAGE_TOKEN_ID,
        VISION_START_TOKEN_ID,
        VISION_END_TOKEN_ID,
    )?;
    let mut template = Vec::with_capacity(tokens.len() - 2);
    template.extend_from_slice(&tokens[..slot - 1]);
    template.push(IMAGE_SLOT_SENTINEL);
    template.extend_from_slice(&tokens[slot + 2..]);
    Ok(template)
}

/// Serve the image turn on the engine loop through the shared vision seam:
/// the legacy cold render and framing, then the seam's encode, splice and
/// three-axis positions. `Declined`: nothing was emitted.
fn run_on_engine(
    model: &mut LoadedModel,
    gpu: &mut Gpu,
    stdout: &mut std::io::Stdout,
    params: &GenerateVLParams<'_>,
    controls: &Qwen4VisionControls<'_>,
) -> Outcome {
    let id = params.id;
    let (payloads, geometry, spec, eos) = {
        let Some(state) = model.state.as_deref() else {
            return Outcome::Declined("the model has no state".into());
        };
        let Some(encoder) = state.vision_encoder() else {
            return Outcome::Declined("qwen4 vision tower is not loaded".into());
        };
        let Some(&eos) = state.eos_ids().first() else {
            return Outcome::Declined("the model declares no end-of-turn token".into());
        };
        let payloads = match crate::engine::vision::decode_image_payloads(
            &params.image_sources,
            encoder.max_images(),
        ) {
            Ok(payloads) => payloads,
            Err(error) => {
                refuse(stdout, id, &error);
                return Outcome::Served;
            }
        };
        let geometry = match encoder.probe(&payloads[0]) {
            Ok(geometry) => geometry,
            Err(error) => {
                refuse(stdout, id, &error);
                return Outcome::Served;
            }
        };
        (payloads, geometry, encoder.spec(), eos)
    };
    let framed_prompt = format!(
        "<|vision_start|><|image_pad|><|vision_end|>{}",
        params.prompt
    );
    let (cold, started_in_think) = match crate::qwen::render_qwen4_prompt_cold(
        model,
        crate::qwen::Qwen4PromptRoute::Ar,
        params.system_prompt,
        &framed_prompt,
        params.assistant_prefix,
        None,
        None,
        controls.enable_thinking,
        controls.reasoning_effort,
    ) {
        Ok(value) => value,
        Err((error, _)) => {
            refuse(stdout, id, &error);
            return Outcome::Served;
        }
    };
    let expanded = image_template(&cold).and_then(|template| {
        hipfire_runtime::vision::expand_placeholders(
            &template,
            IMAGE_SLOT_SENTINEL,
            &spec,
            &[geometry],
            &[payloads[0].fingerprint],
            |_, _| Err("qwen4 vision uses framed image markers".into()),
        )
    });
    let expanded = match expanded {
        Ok(expanded) => expanded,
        Err(error) => {
            refuse(stdout, id, &error);
            return Outcome::Served;
        }
    };
    let protocol = crate::engine::chatml::ChatMl {
        started_in_think,
        tools: false, // No tool protocol on the image route.
        stop: controls.stop,
        min_tokens: 0, // Image requests currently require min_tokens == 0.
        max_think_tokens: params.max_think_tokens,
        eos: &[eos],
        skip_eos_commit: false, // As the Qwen4 text AR route.
    };
    let request = crate::engine::run::Request {
        sampler: hipfire_runtime::sampler::SamplerConfig {
            temperature: params.temp,
            top_p: params.top_p,
            repeat_penalty: params.repeat_penalty,
            repeat_window: params.repeat_window,
            presence_penalty: controls.presence_penalty,
            frequency_penalty: controls.frequency_penalty,
            blocked_tokens: Vec::new(),
            top_k: controls.top_k,
            min_p: controls.min_p,
        },
        max_tokens: params.max_tokens,
        seed: params.seed,
        opened: false,
        context_fit: false,
        spec: None,
        generated_only_penalties: false,
    };
    crate::engine::run::run_multimodal(
        model,
        gpu,
        stdout,
        id,
        GenerationRoute::Qwen4Ar,
        &expanded.tokens,
        &protocol,
        request,
        MultimodalInput {
            expanded: &expanded,
            payloads: &payloads,
        },
    )
}

fn refuse(stdout: &mut std::io::Stdout, id: &str, message: &str) {
    crate::ar::emit_active_route_error(stdout, Some(id), message, "validation", false, false);
}

pub fn generate_qwen4_vl(
    model: &mut LoadedModel,
    gpu: &mut Gpu,
    stdout: &mut std::io::Stdout,
    params: &GenerateVLParams<'_>,
    controls: &Qwen4VisionControls<'_>,
) {
    let id = params.id;
    hipfire_runtime::llama::reset_cpu_sampler_rng(params.seed);
    // G12: the engine loop serves the image turn through the shared vision
    // seam; a decline (nothing emitted) keeps the legacy AR producer below.
    let route = GenerationRoute::Qwen4Ar;
    if crate::engine::runs_on_engine(route) {
        let _route_scope = crate::ar::GenerationRouteScope::enter(route, id);
        match run_on_engine(model, gpu, stdout, params, controls) {
            Outcome::Served => return,
            Outcome::Declined(reason) => {
                crate::engine::fell_back(id, crate::engine::Fallback::EngineToLegacy, &reason);
            }
        }
    }
    let Some(bundle) = model.qwen4() else {
        refuse(stdout, id, "qwen4 vision requires a Flash-Next model");
        return;
    };
    let Some((vision, _)) = bundle.vision.as_ref() else {
        refuse(
            stdout,
            id,
            "qwen4 vision tower is not loaded; provide its sidecar and reload with vision_mode=resident",
        );
        return;
    };
    let vision = vision.clone();
    let vocab_size = bundle.config.vocab_size;
    let eos_token = bundle.config.eos_token_id;
    if params.max_tokens == 0 {
        refuse(stdout, id, "max_tokens must be > 0");
        return;
    }
    // Flash Next renders one image per request; more are refused like the
    // other single-image routes. Read file and base64 inputs through the
    // same dimension-checked decoder.
    let image_source = match params.single_image() {
        Ok(source) => source,
        Err(error) => {
            refuse(stdout, id, &error);
            return;
        }
    };
    let bytes = match image_source {
        ImageSource::Path(path) => std::fs::read(path).map_err(|e| e.to_string()),
        ImageSource::Base64(encoded) => base64::engine::general_purpose::STANDARD
            .decode(encoded)
            .map_err(|e| format!("invalid image base64: {e}")),
    };
    let prepared = bytes.and_then(|bytes| {
        image::load_and_preprocess_from_bytes(&bytes, vision.patch_size, vision.spatial_merge_size)
    });
    let (pixels, height, width) = match prepared {
        Ok(value) => value,
        Err(error) => {
            refuse(stdout, id, &error);
            return;
        }
    };
    let grid_h = height / vision.patch_size;
    let grid_w = width / vision.patch_size;
    let visual_tokens = (grid_h / vision.spatial_merge_size) * (grid_w / vision.spatial_merge_size);
    let framed_prompt = format!(
        "<|vision_start|><|image_pad|><|vision_end|>{}",
        params.prompt
    );
    let (cold, started_in_think) = match crate::qwen::render_qwen4_prompt_cold(
        model,
        crate::qwen::Qwen4PromptRoute::Ar,
        params.system_prompt,
        &framed_prompt,
        params.assistant_prefix,
        None,
        None,
        controls.enable_thinking,
        controls.reasoning_effort,
    ) {
        Ok(value) => value,
        Err((error, _)) => {
            refuse(stdout, id, &error);
            return;
        }
    };
    let (prompt, image_start) = match expand_image_placeholder(
        &cold,
        hipfire_arch_qwen4::vision::IMAGE_TOKEN_ID,
        hipfire_arch_qwen4::vision::VISION_START_TOKEN_ID,
        hipfire_arch_qwen4::vision::VISION_END_TOKEN_ID,
        visual_tokens,
    ) {
        Ok(value) => value,
        Err(error) => {
            refuse(stdout, id, &error);
            return;
        }
    };
    let max_tokens =
        crate::common::fit_max_tokens(params.max_tokens, prompt.len() + 1, model.max_seq);
    if prompt
        .len()
        .checked_add(max_tokens)
        .and_then(|n| n.checked_add(1))
        .is_none_or(|n| n > model.max_seq)
    {
        refuse(
            stdout,
            id,
            "qwen4 image and text exceed the configured context window",
        );
        return;
    }
    let reset = crate::common::production_fail_closed_rollback(model, gpu, None, None);
    if !reset.rolled_back {
        crate::common::emit_fail_closed_error(
            stdout,
            Some(id),
            "qwen4 vision reset failed",
            "gpu",
            false,
            &reset,
        );
        return;
    }
    if hipfire_engine::terminal::check_abort(id) {
        crate::common::emit_spec_cancel_after_rollback(stdout, id, 0, &reset);
        return;
    }
    let span = ImageSpan {
        start: image_start,
        len: visual_tokens,
        grid_h,
        grid_w,
    };
    crate::ar::generate_ar_with_forward(
        model,
        gpu,
        stdout,
        id,
        crate::ar::GenerationRoute::Qwen4Ar,
        &prompt,
        vocab_size,
        &[eos_token],
        params.temp,
        params.top_p,
        controls.top_k,
        controls.min_p,
        max_tokens,
        params.repeat_penalty,
        params.repeat_window,
        controls.presence_penalty,
        controls.frequency_penalty,
        params.max_think_tokens,
        started_in_think,
        controls.stop,
        0,     // Image requests currently require min_tokens == 0.
        false, // No tool protocol on the image route.
        0,     // Cold image prefill never restores a text cache entry.
        false,
        false,
        |model, gpu, prompt, logits| {
            let bundle = model.qwen4_mut().ok_or("qwen4 vision bundle disappeared")?;
            let (config, weights) = bundle
                .vision
                .as_ref()
                .ok_or("qwen4 vision tower disappeared")?;
            let rows =
                hipfire_arch_qwen4::vision::encode(gpu, weights, config, &pixels, height, width)
                    .map_err(|e| e.to_string())?;
            bundle
                .prepare_image_context(gpu, prompt, &rows, span)
                .map_err(|e| e.to_string())?;
            bundle
                .prefill_image_final(gpu, prompt, logits)
                .map_err(|e| e.to_string())
        },
        |model, gpu, token, logits| {
            model
                .qwen4_mut()
                .ok_or("qwen4 vision bundle disappeared")?
                .forward_token_or_argmax(gpu, token, logits)
                .map_err(|e| e.to_string())
        },
        // Images are not keyed by the text session cache. Never publish their
        // recurrent state/checkpoints under an image-placeholder token key.
        |_| {},
    );
    // A subsequent text turn must not inherit image mRoPE or recurrent state.
    // The generic producer has already emitted exactly one terminal here.
    let reset = crate::common::production_fail_closed_rollback(model, gpu, None, None);
    if !reset.rolled_back {
        eprintln!("qwen4 vision cleanup failed: {:?}", reset.context);
    }
}

#[cfg(test)]
mod tests {
    use super::{expand_image_placeholder, image_template, IMAGE_SLOT_SENTINEL};
    use hipfire_arch_qwen4::vision::{
        IMAGE_TOKEN_ID as PAD, VISION_END_TOKEN_ID as END, VISION_START_TOKEN_ID as START,
    };
    use hipfire_runtime::vision::{
        expand_placeholders, ImageFingerprint, VisionGeometry, VisionPlaceholderSpec,
    };

    #[test]
    fn expansion_preserves_framing_and_following_text() {
        let (tokens, start) = expand_image_placeholder(&[7, 10, 11, 12, 8], 11, 10, 12, 4).unwrap();
        assert_eq!(tokens, [7, 10, 11, 11, 11, 11, 12, 8]);
        assert_eq!(start, 2);
    }

    #[test]
    fn ambiguous_or_unframed_images_are_refused() {
        for tokens in [
            &[11][..],
            &[10, 11, 12, 10, 11, 12],
            &[10, 11, 9],
            &[10, 12],
        ] {
            assert!(expand_image_placeholder(tokens, 11, 10, 12, 2).is_err());
        }
        assert!(expand_image_placeholder(&[10, 11, 12], 11, 10, 12, 0).is_err());
    }

    #[test]
    fn engine_template_expands_to_the_legacy_prompt() {
        let cold = [7, START, PAD, END, 8, 9];
        let template = image_template(&cold).unwrap();
        assert_eq!(template, [7, IMAGE_SLOT_SENTINEL, 8, 9]);
        let spec = VisionPlaceholderSpec::Framed {
            start_token: Some(START),
            pad_token: PAD,
            end_token: Some(END),
        };
        let geometry = VisionGeometry {
            n_visual_tokens: 4,
            grid_h: 4,
            grid_w: 4,
            tiles: None,
        };
        let fingerprint = ImageFingerprint::from_bytes(b"image");
        let expanded = expand_placeholders(
            &template,
            IMAGE_SLOT_SENTINEL,
            &spec,
            &[geometry],
            &[fingerprint],
            |_, _| unreachable!(),
        )
        .unwrap();
        let (legacy, start) = expand_image_placeholder(&cold, PAD, START, END, 4).unwrap();
        assert_eq!(expanded.tokens, legacy);
        assert_eq!(expanded.image_spans[0].start, start);
        assert_eq!(expanded.media.slots()[0].slot_start, start);
        // Unframed or repeated markers are refused, as on the legacy route.
        assert!(image_template(&[7, PAD, END]).is_err());
        assert!(image_template(&[START, PAD, END, START, PAD, END]).is_err());
    }
}
