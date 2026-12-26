// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// Copyright (c) 2026 HUSRCF
// hipfire — see LICENSE and NOTICE in the project root.

//! Flash-Next single-image generation. Image turns are cold AR requests:
//! their image identity is never confused with a text-only prefix cache key.
//! The ordinary AR producer owns sampling, typed emission and cancellation.
//! Flash-Next tower admission is resident-only: `auto` and `on` use the same
//! resident backend as `resident`; `on` requires a tower at load.

use base64::Engine;
use hipfire_arch_qwen35_vl::mrope::ImageSpan;
use hipfire_arch_qwen4::image;
use hipfire_loader::LoadedModel;
use rdna_compute::Gpu;

use crate::vision::{GenerateVLParams, ImageSource};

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

const QWEN4_IMAGE_MARKER: &str = "<|vision_start|><|image_pad|><|vision_end|>";

/// Prepare conversation history for multi-image Qwen4 VL rendering.
/// If the gateway marked `num_images` `IMAGE_SLOT` placeholders, expand them in
/// place with Qwen4's framed image placeholder. If no slots are present (direct
/// daemon IPC with `image_base64` / `images_base64` + `messages`), prepend
/// `num_images` placeholders to the last user turn.
fn frame_qwen4_vision_messages(
    history: &[hipfire_runtime::prompt_frame::Message],
    num_images: usize,
) -> Result<Vec<hipfire_runtime::prompt_frame::Message>, String> {
    if num_images == 0 {
        return Err("qwen4 vision: expected at least one image".into());
    }
    let slots = hipfire_runtime::prompt_frame::count_image_slots(history);
    if slots == num_images {
        return Ok(hipfire_runtime::prompt_frame::expand_image_slots(
            history,
            QWEN4_IMAGE_MARKER,
        ));
    }
    if slots != 0 {
        return Err(format!(
            "qwen4 vision: message image slot count ({slots}) does not match image count ({num_images})"
        ));
    }
    let mut framed = history.to_vec();
    let Some(last_user) = framed
        .iter_mut()
        .rev()
        .find(|m| matches!(m.role, hipfire_runtime::prompt_frame::Role::User))
    else {
        return Err("qwen4 vision: message history has no user turn for image".into());
    };
    last_user.content = format!(
        "{}{}",
        QWEN4_IMAGE_MARKER.repeat(num_images),
        last_user.content
    );
    Ok(framed)
}

/// Expand `visual_token_counts.len()` framed image placeholders in prompt order.
fn expand_image_placeholders(
    tokens: &[u32],
    image_id: u32,
    start_id: u32,
    end_id: u32,
    visual_token_counts: &[usize],
) -> Result<(Vec<u32>, Vec<usize>), String> {
    if visual_token_counts.is_empty() || visual_token_counts.iter().any(|&n| n == 0) {
        return Err("qwen4 vision: image has no visual tokens".into());
    }
    let markers: Vec<usize> = tokens
        .iter()
        .enumerate()
        .filter_map(|(i, id)| (*id == image_id).then_some(i))
        .collect();
    if markers.len() != visual_token_counts.len() {
        return Err(format!(
            "qwen4 vision: prompt has {} image placeholder(s), expected {}",
            markers.len(),
            visual_token_counts.len()
        ));
    }
    for &pos in &markers {
        if pos == 0
            || tokens.get(pos - 1) != Some(&start_id)
            || tokens.get(pos + 1) != Some(&end_id)
        {
            return Err("qwen4 vision: expected framed image placeholder".into());
        }
    }
    let extra: usize = visual_token_counts
        .iter()
        .try_fold(0usize, |acc, &n| acc.checked_add(n - 1))
        .ok_or_else(|| "qwen4 vision: prompt length overflow".to_string())?;
    let capacity = tokens
        .len()
        .checked_add(extra)
        .ok_or_else(|| "qwen4 vision: prompt length overflow".to_string())?;
    let mut expanded = Vec::with_capacity(capacity);
    let mut starts = Vec::with_capacity(markers.len());
    let mut cursor = 0usize;
    for (&pos, &visual_tokens) in markers.iter().zip(visual_token_counts.iter()) {
        expanded.extend_from_slice(&tokens[cursor..pos]);
        starts.push(expanded.len());
        expanded.extend(std::iter::repeat_n(image_id, visual_tokens));
        cursor = pos + 1;
    }
    expanded.extend_from_slice(&tokens[cursor..]);
    Ok((expanded, starts))
}

#[cfg(test)]
fn expand_image_placeholder(
    tokens: &[u32],
    image_id: u32,
    start_id: u32,
    end_id: u32,
    visual_tokens: usize,
) -> Result<(Vec<u32>, usize), String> {
    let (expanded, starts) =
        expand_image_placeholders(tokens, image_id, start_id, end_id, &[visual_tokens])?;
    Ok((expanded, starts[0]))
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
    if params.image_sources.is_empty() {
        refuse(stdout, id, "qwen4 vision: no image provided");
        return;
    }
    struct DecodedImage {
        pixels: Vec<f32>,
        height: usize,
        width: usize,
        grid_h: usize,
        grid_w: usize,
        visual_tokens: usize,
    }
    let mut decoded_images = Vec::with_capacity(params.image_sources.len());
    for image_source in &params.image_sources {
        let bytes = match image_source {
            ImageSource::Path(path) => std::fs::read(path).map_err(|e| e.to_string()),
            ImageSource::Base64(encoded) => base64::engine::general_purpose::STANDARD
                .decode(encoded)
                .map_err(|e| format!("invalid image base64: {e}")),
        };
        let prepared = bytes.and_then(|bytes| {
            image::load_and_preprocess_from_bytes(
                &bytes,
                vision.patch_size,
                vision.spatial_merge_size,
            )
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
        let visual_tokens =
            (grid_h / vision.spatial_merge_size) * (grid_w / vision.spatial_merge_size);
        decoded_images.push(DecodedImage {
            pixels,
            height,
            width,
            grid_h,
            grid_w,
            visual_tokens,
        });
    }
    if params.tools.is_some() && model.chat_template.is_none() {
        refuse(stdout, id, "qwen4 vision: tools require a Jinja chat template");
        return;
    }
    let framed_history = if model.chat_template.is_some() {
        match params.messages_history {
            Some(history) => match frame_qwen4_vision_messages(history, decoded_images.len()) {
                Ok(framed) => Some(framed),
                Err(error) => {
                    refuse(stdout, id, &error);
                    return;
                }
            },
            None => None,
        }
    } else {
        None
    };
    let framed_prompt = format!(
        "{}{}",
        QWEN4_IMAGE_MARKER.repeat(decoded_images.len()),
        params.prompt
    );
    let (cold, started_in_think) = match crate::qwen::render_qwen4_prompt_cold(
        model,
        crate::qwen::Qwen4PromptRoute::Ar,
        params.system_prompt,
        &framed_prompt,
        params.assistant_prefix,
        params.tools,
        framed_history.as_deref(),
        controls.enable_thinking,
        controls.reasoning_effort,
    ) {
        Ok(value) => value,
        Err((error, _)) => {
            refuse(stdout, id, &error);
            return;
        }
    };
    let visual_counts: Vec<usize> = decoded_images.iter().map(|img| img.visual_tokens).collect();
    let (prompt, image_starts) = match expand_image_placeholders(
        &cold,
        hipfire_arch_qwen4::vision::IMAGE_TOKEN_ID,
        hipfire_arch_qwen4::vision::VISION_START_TOKEN_ID,
        hipfire_arch_qwen4::vision::VISION_END_TOKEN_ID,
        &visual_counts,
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
    let spans: Vec<ImageSpan> = decoded_images
        .iter()
        .zip(image_starts.iter())
        .map(|(img, &start)| ImageSpan {
            start,
            len: img.visual_tokens,
            grid_h: img.grid_h,
            grid_w: img.grid_w,
        })
        .collect();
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
        0,                      // Image requests currently require min_tokens == 0.
        params.tools.is_some(), // Match Qwen4 text AR `<tool_call>` routing predicate.
        0,                      // Cold image prefill never restores a text cache entry.
        false,
        false,
        |model, gpu, prompt, logits| {
            let bundle = model.qwen4_mut().ok_or("qwen4 vision bundle disappeared")?;
            let (config, weights) = bundle
                .vision
                .as_ref()
                .ok_or("qwen4 vision tower disappeared")?;
            let total_rows: usize = decoded_images.iter().map(|img| img.visual_tokens).sum();
            let mut all_rows = Vec::with_capacity(total_rows * config.out_hidden_size);
            for img in &decoded_images {
                let rows = hipfire_arch_qwen4::vision::encode(
                    gpu,
                    weights,
                    config,
                    &img.pixels,
                    img.height,
                    img.width,
                )
                .map_err(|e| e.to_string())?;
                all_rows.extend_from_slice(&rows);
            }
            bundle
                .prepare_images_context(gpu, prompt, &all_rows, &spans)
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
    use super::{
        expand_image_placeholder, expand_image_placeholders, frame_qwen4_vision_messages,
        QWEN4_IMAGE_MARKER,
    };
    use hipfire_runtime::prompt_frame::{Message, Role, IMAGE_SLOT};

    fn msg(role: Role, content: &str) -> Message {
        Message {
            role,
            content: content.to_string(),
            reasoning_content: None,
            name: None,
            rendered_name: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_plan: String::new(),
        }
    }

    #[test]
    fn expansion_preserves_framing_and_following_text() {
        let (tokens, start) = expand_image_placeholder(&[7, 10, 11, 12, 8], 11, 10, 12, 4).unwrap();
        assert_eq!(tokens, [7, 10, 11, 11, 11, 11, 12, 8]);
        assert_eq!(start, 2);
    }

    #[test]
    fn expansion_supports_multiple_images_in_order() {
        let (tokens, starts) =
            expand_image_placeholders(&[7, 10, 11, 12, 8, 10, 11, 12, 9], 11, 10, 12, &[3, 2])
                .unwrap();
        assert_eq!(tokens, [7, 10, 11, 11, 11, 12, 8, 10, 11, 11, 12, 9]);
        assert_eq!(starts, [2, 8]);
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
    fn frame_messages_expands_slots_in_place() {
        let history = vec![
            msg(Role::System, "Be helpful."),
            msg(Role::User, &format!("First:\n{IMAGE_SLOT}\nCheck it.")),
            msg(Role::Assistant, "Checking..."),
            msg(Role::Tool, &format!("Second:\n{IMAGE_SLOT}")),
        ];
        let framed = frame_qwen4_vision_messages(&history, 2).unwrap();
        assert_eq!(
            framed[1].content,
            format!("First:\n{QWEN4_IMAGE_MARKER}\nCheck it.")
        );
        assert_eq!(framed[3].content, format!("Second:\n{QWEN4_IMAGE_MARKER}"));
    }

    #[test]
    fn frame_messages_prepends_to_last_user_when_no_slot() {
        let history = vec![
            msg(Role::User, "first"),
            msg(Role::Assistant, "reply"),
            msg(Role::User, "second"),
        ];
        let framed = frame_qwen4_vision_messages(&history, 2).unwrap();
        assert_eq!(framed[0].content, "first");
        assert_eq!(
            framed[2].content,
            format!("{QWEN4_IMAGE_MARKER}{QWEN4_IMAGE_MARKER}second")
        );
    }

    #[test]
    fn frame_messages_refuses_slot_count_mismatch() {
        let history = vec![
            msg(Role::User, &format!("{IMAGE_SLOT} one")),
            msg(Role::User, &format!("{IMAGE_SLOT} two")),
        ];
        assert!(frame_qwen4_vision_messages(&history, 1).is_err());
        assert!(frame_qwen4_vision_messages(&history, 3).is_err());
    }
}
