// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! Shared G12 engine-loop vision driver (`engine::vision::run_vision`).
//!
//! One model-family-agnostic pipeline for every multimodal model that declares
//! [`ArchModel::vision_encoder`] and [`MeshFamily::begin_multimodal_prompt`]:
//!
//! 1. Decode image payloads with size caps, header-only dimension probing, and
//!    SHA-256 [`ImageFingerprint`].
//! 2. Probe visual token geometry on CPU (`VisionEncoder::probe`).
//! 3. Render the prompt and expand placeholders (`VisionPlaceholderSpec` +
//!    `expand_placeholders`).
//! 4. Check KV budget and admission before touching the GPU.
//! 5. Plan media-aware prefix reuse and encode ONLY unencoded images outside
//!    the token loop with abort polling.
//! 6. Build [`PrefillMedia`] and dispatch through `engine::run::run_multimodal`,
//!    with RAII GPU buffer cleanup on every exit path.
//!
//! Multimodal requests run on the singleton engine path
//! (`engine::run::run_multimodal`), and a family that opts in
//! ([`ArchModel::engine_lanes_take_images`]) also serves them on the engine
//! scheduler (`engine::serve`). A multimodal prompt continues a parked lane
//! record only with the same images in the reused prefix
//! (`serve::continued_record_media`).

use super::chatml::WireProtocol;
use super::run::{MultimodalInput, Outcome, Request};
use crate::ar::GenerationRoute;
use crate::vision::{GenerateVLParams, ImageSource as WireImageSource};
use hipfire_engine::emit::emit_active_attempt_error;
use hipfire_loader::LoadedModel;
use hipfire_runtime::arch_model::ArchModel;
use hipfire_runtime::prompt_frame::{JinjaChatFrame, IMAGE_SLOT};
use hipfire_runtime::vision::{
    build_mrope_positions, expand_placeholders_with_tokenizer, EmbedSplicePlan, ExpandedPrompt,
    ImagePayload, ImageSource, MropeSchedule, PrefillMedia, SpliceSpan, VisionEncodeError,
    VisionEncoder, MAX_BASE64_ENCODED_LEN, MAX_IMAGE_FILE_BYTES,
};
use rdna_compute::{DType, Gpu, GpuTensor};
use std::io::{Stdout, Write};

/// Sentinel token ID used during template tokenization before placeholder expansion.
const IMAGE_SLOT_SENTINEL: u32 = u32::MAX;

/// Outcome of encoding unencoded images into a [`PrefillMedia`] payload.
pub(super) enum MediaPrep {
    Ready(Box<PrefillMedia>),
    Aborted,
    /// CPU image decode or validation error; does not touch or reset GPU state.
    Validation(String),
    /// Device allocation, upload, or vision-forward failure.
    DeviceError(String),
}

/// Classify a [`VisionEncodeError`]: `Validation` preserves live GPU/KV state,
/// `Device` triggers fail-closed rollback, and `Err` (`TerminalSync`) means the
/// caller must exit.
pub(super) fn classify_encode_error(err: VisionEncodeError) -> Result<MediaPrep, String> {
    match err {
        VisionEncodeError::Validation(e) => Ok(MediaPrep::Validation(e)),
        VisionEncodeError::Device(e) => Ok(MediaPrep::DeviceError(e)),
        VisionEncodeError::TerminalSync(e) => Err(e),
    }
}

/// Validate that an encoded visual tensor has the exact expected element count
/// and at least the required backing byte size (pooled GPU buffers may exceed
/// `expected_elems * 4`, never be smaller).
pub(super) fn check_encoded_visual_shape(
    got_elems: usize,
    got_bytes: usize,
    img_rows: usize,
    dim: usize,
) -> Result<(), String> {
    let expected_elems = img_rows.checked_mul(dim).ok_or_else(|| {
        format!("vision encoder expected element count overflow ({img_rows} rows x {dim} dim)")
    })?;
    let expected_bytes = expected_elems
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| {
            format!("vision encoder expected byte size overflow ({expected_elems} values)")
        })?;
    if got_elems != expected_elems || got_bytes < expected_bytes {
        return Err(format!(
            "vision encoder produced {got_elems} values ({got_bytes} bytes), expected {expected_elems} values ({img_rows} rows x {dim} dim)"
        ));
    }
    Ok(())
}

/// Human-readable route label for vision KV-budget diagnostics.
///
/// Keeps `"dots.ocr"` consistent with the legacy dots-ocr error prefix.
pub(super) fn vision_route_label(route: GenerationRoute) -> &'static str {
    match route {
        GenerationRoute::DotsOcr => "dots.ocr",
        other => other.name(),
    }
}

/// Decode wire [`WireImageSource`] items into [`ImagePayload`]s on CPU (size
/// caps + header-only dimension probe + SHA-256 fingerprint).
pub fn decode_image_payloads(
    sources: &[WireImageSource<'_>],
    max_images: usize,
) -> Result<Vec<ImagePayload>, String> {
    if sources.is_empty() {
        return Err("vision request carries no image".to_owned());
    }
    if sources.len() > max_images {
        return Err(if max_images == 1 {
            format!(
                "this vision model renders one image per request, got {}",
                sources.len()
            )
        } else {
            format!(
                "this vision model renders at most {max_images} images per request, got {}",
                sources.len()
            )
        });
    }
    let mut payloads = Vec::with_capacity(sources.len());
    for src in sources {
        let (rt_src, cap) = match *src {
            WireImageSource::Path(p) => (ImageSource::Path(p), MAX_IMAGE_FILE_BYTES),
            WireImageSource::Base64(b) => {
                if b.starts_with("data:") {
                    (ImageSource::DataUrl(b), MAX_BASE64_ENCODED_LEN)
                } else {
                    (ImageSource::Base64(b), MAX_BASE64_ENCODED_LEN)
                }
            }
        };
        payloads.push(ImagePayload::decode(&rt_src, cap)?);
    }
    Ok(payloads)
}

/// Probe visual geometry and render + expand prompt placeholders on CPU.
/// The flag is true when the rendered template primed a think block
/// (`render_tail_opens_think`), for protocols that echo the opener.
pub fn render_vision_prompt(
    m: &LoadedModel,
    encoder: &dyn VisionEncoder,
    params: &GenerateVLParams<'_>,
    payloads: &[ImagePayload],
) -> Result<(ExpandedPrompt, bool), String> {
    let tokenizer = m
        .tokenizer
        .as_ref()
        .ok_or_else(|| "tokenizer not loaded".to_string())?;
    let mut geometries = Vec::with_capacity(payloads.len());
    let mut fingerprints = Vec::with_capacity(payloads.len());
    for payload in payloads {
        geometries.push(encoder.probe(payload)?);
        fingerprints.push(payload.fingerprint);
    }
    if let Some(expanded) =
        encoder.render_image_prompt(tokenizer, params.prompt, &geometries, &fingerprints)?
    {
        return Ok((expanded, false));
    }
    let (template_tokens, primed_think) = if m.lfm3_vision_config().is_some() {
        crate::lfm3::render_lfm3_vl_prompt(
            tokenizer,
            m.chat_template.as_deref(),
            params,
            vec![IMAGE_SLOT_SENTINEL],
        )
    } else {
        let (rendered, primed) = render_vision_template(
            tokenizer,
            m.chat_template.as_deref(),
            params,
            payloads.len(),
        )?;
        (tokenize_vision_template(tokenizer, &rendered), primed)
    };
    expand_placeholders_with_tokenizer(
        tokenizer,
        &template_tokens,
        IMAGE_SLOT_SENTINEL,
        &encoder.spec(),
        &geometries,
        &fingerprints,
    )
    .map(|expanded| (expanded, primed_think))
}
fn tokenize_vision_template(
    tokenizer: &hipfire_runtime::tokenizer::Tokenizer,
    rendered: &str,
) -> Vec<u32> {
    let bos = tokenizer.encode("");
    let mut tokens = Vec::new();
    for (i, chunk) in rendered.split(IMAGE_SLOT).enumerate() {
        if i > 0 {
            tokens.push(IMAGE_SLOT_SENTINEL);
        }
        if !chunk.is_empty() {
            let ids = tokenizer.encode(chunk);
            let ids = match ids.strip_prefix(&bos[..]) {
                Some(rest) if i > 0 => rest,
                _ => &ids[..],
            };
            tokens.extend_from_slice(ids);
        }
    }
    tokens
}

fn render_vision_template(
    tokenizer: &hipfire_runtime::tokenizer::Tokenizer,
    template: Option<&str>,
    params: &GenerateVLParams<'_>,
    image_count: usize,
) -> Result<(String, bool), String> {
    let rendered = if let Some(template) = template {
        let slotted;
        let user_with_slots = if params.messages_history.is_none()
            && !params.prompt.contains(IMAGE_SLOT)
        {
            let mut s =
                String::with_capacity(IMAGE_SLOT.len_utf8() * image_count + params.prompt.len());
            for _ in 0..image_count {
                s.push(IMAGE_SLOT);
            }
            s.push_str(params.prompt);
            slotted = s;
            &slotted
        } else {
            params.prompt
        };
        let frame = JinjaChatFrame {
            tokenizer,
            template,
            system: params.system_prompt,
            user: user_with_slots,
            enable_thinking: params.enable_thinking,
            bos_token: None,
            reasoning_strength: None,
            reasoning_effort: params.reasoning_effort,
        };
        match params.messages_history {
            Some(messages) => frame.render_messages(messages, params.tools, None)?,
            None => frame.render()?,
        }
    } else {
        // No Jinja template: assemble raw prompt text with leading IMAGE_SLOT
        // markers when the caller omitted explicit slots.
        let mut rendered = String::new();
        if let Some(system) = params.system_prompt {
            if !system.is_empty() {
                rendered.push_str(system);
                rendered.push('\n');
            }
        }
        if !params.prompt.contains(IMAGE_SLOT) {
            for _ in 0..image_count {
                rendered.push(IMAGE_SLOT);
            }
        }
        rendered.push_str(params.prompt);
        rendered
    };
    let primed_think =
        template.is_some() && hipfire_engine::emit::render_tail_opens_think(&rendered);
    Ok((rendered, primed_think))
}

/// Build the splice-span list for only the `unencoded` images, remapping
/// `emb_row_start` tightly into `[0, total_unencoded_rows)`.
pub(crate) fn remap_unencoded_spans(
    expanded: &ExpandedPrompt,
    unencoded: &[usize],
) -> (Vec<SpliceSpan>, usize) {
    let mut spans = Vec::new();
    let mut cursor = 0usize;
    for &img_idx in unencoded {
        if let Some(range) = expanded.image_span_ranges.get(img_idx) {
            for s in &expanded.splice_spans[range.clone()] {
                spans.push(SpliceSpan {
                    slot_start: s.slot_start,
                    len: s.len,
                    emb_row_start: cursor,
                });
                cursor += s.len;
            }
        }
    }
    (spans, cursor)
}

/// Encode only the images not covered by `reused`, with abort polling and
/// strict RAII cleanup of every intermediate GPU tensor.
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_prefill_media(
    state: &dyn ArchModel,
    gpu: &mut Gpu,
    stdout: &mut Stdout,
    expanded: &ExpandedPrompt,
    payloads: &[ImagePayload],
    reused: usize,
    id: &str,
    aborted: &dyn Fn() -> bool,
) -> MediaPrep {
    let Some(encoder) = state.vision_encoder() else {
        return MediaPrep::DeviceError("the model declares no vision encoder".into());
    };
    let dim = state.dim();
    let mrope = encoder.mrope_section().map(|section| {
        let positions = build_mrope_positions(
            expanded.tokens.len(),
            &expanded.image_spans,
            encoder.spatial_merge_size(),
        );
        MropeSchedule::from_positions(0, positions, section)
    });

    let unencoded = expanded.media.unencoded_indices(reused);
    if unencoded.is_empty() {
        let plan = match EmbedSplicePlan::new(Vec::new(), 0, expanded.tokens.len(), mrope) {
            Ok(p) => p,
            Err(e) => return MediaPrep::DeviceError(e),
        };
        return MediaPrep::Ready(Box::new(PrefillMedia {
            plan,
            visual_embeds: None,
            identity: expanded.media.clone(),
        }));
    }

    if let Err(e) = gpu.resume_eager() {
        return MediaPrep::DeviceError(format!("vision encode resume_eager failed: {e:?}"));
    }
    let (unencoded_spans, expected_rows) = remap_unencoded_spans(expanded, &unencoded);
    let mut encoded: Vec<(GpuTensor, usize)> = Vec::with_capacity(unencoded.len());

    let free_encoded = |gpu: &mut Gpu, list: Vec<(GpuTensor, usize)>| {
        for (t, _) in list {
            let _ = gpu.free_tensor(t);
        }
    };

    for &img_idx in &unencoded {
        if aborted() {
            free_encoded(gpu, encoded);
            return MediaPrep::Aborted;
        }
        let img_rows: usize = expanded
            .image_span_ranges
            .get(img_idx)
            .map(|r| expanded.splice_spans[r.clone()].iter().map(|s| s.len).sum())
            .unwrap_or(0);
        match encoder.encode(gpu, &payloads[img_idx], unencoded.len() == 1, aborted) {
            Ok(Some(tensor)) => {
                if let Err(err) =
                    check_encoded_visual_shape(tensor.numel(), tensor.buf.size(), img_rows, dim)
                {
                    let _ = gpu.free_tensor(tensor);
                    free_encoded(gpu, encoded);
                    return MediaPrep::DeviceError(err);
                }
                encoded.push((tensor, img_rows));
            }
            Ok(None) => {
                free_encoded(gpu, encoded);
                return MediaPrep::Aborted;
            }
            Err(err) => match classify_encode_error(err) {
                Ok(prep) => {
                    free_encoded(gpu, encoded);
                    return prep;
                }
                Err(msg) => {
                    // Outstanding, uncancelled GPU work: report, flush and exit
                    // WITHOUT GPU cleanup, as legacy; the supervisor restarts.
                    eprintln!("[engine/vl] {msg}");
                    emit_active_attempt_error(stdout, Some(id), &msg, "internal", false, false);
                    let _ = stdout.flush();
                    std::process::exit(1);
                }
            },
        }
    }

    let visual_embeds = if encoded.len() == 1 {
        encoded.pop().expect("len == 1").0
    } else {
        let combined = match gpu.alloc_tensor(&[expected_rows, dim], DType::F32) {
            Ok(t) => t,
            Err(e) => {
                free_encoded(gpu, encoded);
                return MediaPrep::DeviceError(format!("vision concat alloc failed: {e:?}"));
            }
        };
        let row_bytes = dim * std::mem::size_of::<f32>();
        let mut dst_row = 0usize;
        let mut copy_err = None;
        for (t, rows) in &encoded {
            if let Err(e) = gpu.memcpy_dtod_at_auto(
                &combined.buf,
                dst_row * row_bytes,
                &t.buf,
                0,
                rows * row_bytes,
            ) {
                copy_err = Some(format!("vision concat copy failed: {e:?}"));
                break;
            }
            dst_row += rows;
        }
        free_encoded(gpu, encoded);
        if let Some(err) = copy_err {
            let _ = gpu.free_tensor(combined);
            return MediaPrep::DeviceError(err);
        }
        combined
    };

    let plan = match EmbedSplicePlan::new(unencoded_spans, 0, expanded.tokens.len(), mrope) {
        Ok(p) => p,
        Err(e) => {
            let _ = gpu.free_tensor(visual_embeds);
            return MediaPrep::DeviceError(e);
        }
    };
    MediaPrep::Ready(Box::new(PrefillMedia {
        plan,
        visual_embeds: Some(visual_embeds),
        identity: expanded.media.clone(),
    }))
}

/// Serve a multimodal request through the G12 engine loop (`engine::run`).
///
/// Decodes payloads, probes geometry, renders the prompt, checks KV budget,
/// plans media-aware prefix reuse, encodes only unencoded images outside the
/// token loop with abort polling, and dispatches via `engine::run::run_multimodal`.
/// `protocol` builds the family's wire protocol once the prompt is rendered;
/// its argument says whether the template primed a think block.
#[allow(clippy::too_many_arguments)]
pub fn run_vision<'p>(
    m: &mut LoadedModel,
    gpu: &mut rdna_compute::Gpu,
    stdout: &mut Stdout,
    route: GenerationRoute,
    params: &GenerateVLParams<'_>,
    protocol: &dyn Fn(bool) -> Box<dyn WireProtocol + 'p>,
    request: Request,
) -> Outcome {
    let Some(max_images) = m
        .state
        .as_deref()
        .and_then(|s| s.vision_encoder())
        .map(|enc| enc.max_images())
    else {
        return Outcome::Declined("the model declares no vision encoder".into());
    };

    let payloads = match decode_image_payloads(&params.image_sources, max_images) {
        Ok(p) => p,
        Err(e) => {
            emit_active_attempt_error(stdout, Some(params.id), &e, "validation", false, false);
            return Outcome::Served;
        }
    };

    let (expanded, primed_think) = {
        let Some(encoder) = m.state.as_deref().and_then(|s| s.vision_encoder()) else {
            return Outcome::Declined("the model declares no vision encoder".into());
        };
        match render_vision_prompt(m, encoder, params, &payloads) {
            Ok(rendered) => rendered,
            Err(e) => {
                emit_active_attempt_error(stdout, Some(params.id), &e, "validation", false, false);
                return Outcome::Served;
            }
        }
    };

    let required = expanded.tokens.len().saturating_add(request.max_tokens);
    if required == m.max_seq && m.lfm3_vision_config().is_some() {
        // Legacy does not reserve the engine's extra trailer row.
        return Outcome::Declined("LFM3-VL exact fit needs the final context row".into());
    }
    if required > m.max_seq {
        emit_active_attempt_error(
            stdout,
            Some(params.id),
            &format!(
                "{} request ({} prompt + {} gen) exceeds KV budget ({}); reload with a larger --max-seq",
                vision_route_label(route),
                expanded.tokens.len(),
                request.max_tokens,
                m.max_seq
            ),
            "context_length",
            false,
            false,
        );
        return Outcome::Served;
    }

    super::run::run_multimodal(
        m,
        gpu,
        stdout,
        params.id,
        route,
        &expanded.tokens,
        &*protocol(primed_think),
        request,
        MultimodalInput {
            expanded: &expanded,
            payloads: &payloads,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use hipfire_runtime::vision::{
        expand_placeholders, ImageFingerprint, MediaSlot, TiledGeometry, VisionGeometry,
        VisionPlaceholderSpec,
    };

    #[test]
    fn decode_image_payloads_enforces_count_and_size_caps() {
        assert!(decode_image_payloads(&[], 1).is_err());
        let two = [WireImageSource::Base64("a"), WireImageSource::Base64("b")];
        let err = decode_image_payloads(&two, 1).unwrap_err();
        assert!(err.contains("one image per request"));
    }

    fn test_tokenizer() -> hipfire_runtime::tokenizer::Tokenizer {
        let json = serde_json::json!({
            "model": {
                "type": "BPE",
                "vocab": {"<unk>": 0, "\n": 1, "p": 2, "\u{fffc}": 3},
                "merges": []
            },
            "added_tokens": [
                {"id": 10, "content": "<|im_start|>", "special": true},
                {"id": 11, "content": "<|im_end|>", "special": true}
            ]
        });
        hipfire_runtime::tokenizer::Tokenizer::from_hf_json(&json.to_string())
            .expect("test tokenizer")
    }

    fn test_message(
        role: hipfire_runtime::prompt_frame::Role,
        content: &str,
    ) -> hipfire_runtime::prompt_frame::Message {
        hipfire_runtime::prompt_frame::Message {
            role,
            content: content.to_owned(),
            reasoning_content: None,
            name: None,
            rendered_name: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_plan: String::new(),
        }
    }

    fn test_params<'a>(
        prompt: &'a str,
        messages_history: Option<&'a [hipfire_runtime::prompt_frame::Message]>,
        tools: Option<&'a [serde_json::Value]>,
    ) -> GenerateVLParams<'a> {
        GenerateVLParams {
            id: "vision-render",
            prompt,
            system_prompt: None,
            image_sources: vec![crate::vision::ImageSource::Path("image.png")],
            messages_history,
            enable_thinking: true,
            reasoning_effort: None,
            temp: 0.0,
            top_p: 1.0,
            max_tokens: 8,
            repeat_penalty: 1.0,
            repeat_window: 0,
            max_think_tokens: 0,
            assistant_prefix: hipfire_runtime::prompt_frame::AssistantPrefix::Plain,
            seed: 1,
            tools,
        }
    }

    #[test]
    fn vision_prompt_adds_missing_slots_and_preserves_history_tools() {
        let tokenizer = test_tokenizer();
        let template = concat!(
            "{% for message in messages %}{{ message.role }}:{{ message.content }}|{% endfor %}",
            "{% if tools %}TOOLS_MARKER{% endif %}",
            "{% if enable_thinking %}<think>{% endif %}"
        );
        let tools = [serde_json::json!({"type":"function","function":{"name":"weather"}})];
        let plain = test_params("plain prompt", None, None);
        let (rendered, started) =
            render_vision_template(&tokenizer, Some(template), &plain, 1).unwrap();
        assert!(rendered.contains(&format!("{IMAGE_SLOT}plain prompt")));
        assert!(started);

        let history = [test_message(
            hipfire_runtime::prompt_frame::Role::User,
            &format!("before{IMAGE_SLOT}after"),
        )];
        let with_history = test_params("after", Some(&history), Some(&tools));
        let (rendered, _) =
            render_vision_template(&tokenizer, Some(template), &with_history, 1).unwrap();
        assert_eq!(rendered.matches(IMAGE_SLOT).count(), 1);
        assert!(rendered.contains(&format!("before{IMAGE_SLOT}after")));
        assert!(rendered.contains("TOOLS_MARKER"));

        let unmarked = test_params("plain prompt", None, None);
        let (rendered, _) = render_vision_template(&tokenizer, None, &unmarked, 1).unwrap();
        assert_eq!(rendered, format!("{IMAGE_SLOT}plain prompt"));
    }

    #[test]
    fn lfm3_gateway_and_unmarked_history_match_legacy_prompt_ids() {
        use hipfire_runtime::prompt_frame::Role;
        let tokenizer = test_tokenizer();
        assert_eq!(
            tokenizer.encode("\u{fffc}"),
            [3],
            "a retained marker must change the IDs"
        );
        let template = Some("{% for m in messages %}{{ m.content }}{% endfor %}");
        let spec = VisionPlaceholderSpec::Framed {
            start_token: Some(10),
            pad_token: 12,
            end_token: Some(11),
        };
        let geometry = VisionGeometry {
            n_visual_tokens: 2,
            grid_h: 2,
            grid_w: 4,
            tiles: None,
        };
        for (earlier, live, expected) in [
            ("", "\u{fffc}\np", &[1, 10, 12, 12, 11, 1, 2][..]),
            ("", "p\u{fffc}", &[10, 12, 12, 11, 1, 2]),
            ("\u{fffc}\np", "p", &[1, 2, 10, 12, 12, 11, 1, 2]),
            ("p", "p", &[2, 10, 12, 12, 11, 1, 2]),
        ] {
            let history = [
                test_message(Role::User, earlier),
                test_message(Role::User, live),
            ];
            let params = test_params("p", Some(&history), None);
            let render =
                |frame| crate::lfm3::render_lfm3_vl_prompt(&tokenizer, template, &params, frame).0;
            let legacy = render(vec![10, 12, 12, 11]);
            assert_eq!(legacy, expected);
            let expanded = expand_placeholders_with_tokenizer(
                &tokenizer,
                &render(vec![IMAGE_SLOT_SENTINEL]),
                IMAGE_SLOT_SENTINEL,
                &spec,
                &[geometry],
                &[ImageFingerprint::from_bytes(b"fixture")],
            )
            .unwrap();
            assert_eq!(expanded.tokens, legacy);
        }
    }

    #[test]
    fn remap_unencoded_spans_reindexes_only_second_image_on_multiturn_reuse() {
        let fp_a = ImageFingerprint::from_bytes(b"img-a");
        let fp_b = ImageFingerprint::from_bytes(b"img-b");
        let spec = VisionPlaceholderSpec::Framed {
            start_token: Some(10),
            pad_token: 11,
            end_token: Some(12),
        };
        let slot = 999u32;
        let g_a = VisionGeometry {
            n_visual_tokens: 4,
            grid_h: 4,
            grid_w: 4,
            tiles: None,
        };
        let g_b = VisionGeometry {
            n_visual_tokens: 6,
            grid_h: 4,
            grid_w: 6,
            tiles: None,
        };
        let expanded = expand_placeholders(
            &[1, slot, 2, 3, slot, 4],
            slot,
            &spec,
            &[g_a, g_b],
            &[fp_a, fp_b],
            |_, _| unreachable!(),
        )
        .unwrap();
        assert_eq!(
            expanded.media.slots,
            vec![
                MediaSlot {
                    fingerprint: fp_a,
                    slot_start: 2,
                    len: 4,
                },
                MediaSlot {
                    fingerprint: fp_b,
                    slot_start: 10,
                    len: 6,
                },
            ]
        );
        // Reusing 8 tokens covers image 0 (end=6 <= 8), leaving only image 1 unencoded.
        let unencoded = expanded.media.unencoded_indices(8);
        assert_eq!(unencoded, vec![1]);
        let (spans, total_rows) = remap_unencoded_spans(&expanded, &unencoded);
        assert_eq!(total_rows, 6);
        assert_eq!(
            spans,
            vec![SpliceSpan {
                slot_start: 10,
                len: 6,
                emb_row_start: 0,
            }]
        );
    }

    #[test]
    fn remap_unencoded_spans_advances_cursor_across_multiple_images_and_tiles() {
        let fp_a = ImageFingerprint::from_bytes(b"img-a");
        let fp_b = ImageFingerprint::from_bytes(b"img-b");
        let tiled = VisionPlaceholderSpec::Tiled {
            image_start: 10,
            image_end: 11,
            pad_token: 12,
            thumbnail_marker: Some(13),
        };
        let slot = 999u32;
        let g_a = VisionGeometry {
            n_visual_tokens: 4,
            grid_h: 0,
            grid_w: 0,
            tiles: Some(TiledGeometry {
                tile_rows: 1,
                tile_cols: 2,
                tokens_per_tile: 2,
                thumbnail_tokens: 0,
            }),
        };
        let g_b = VisionGeometry {
            n_visual_tokens: 5,
            grid_h: 0,
            grid_w: 0,
            tiles: Some(TiledGeometry {
                tile_rows: 1,
                tile_cols: 2,
                tokens_per_tile: 2,
                thumbnail_tokens: 1,
            }),
        };
        let expanded = expand_placeholders(
            &[1, slot, 2, slot, 3],
            slot,
            &tiled,
            &[g_a, g_b],
            &[fp_a, fp_b],
            |r, c| Ok(100 + (r * 10 + c) as u32),
        )
        .unwrap();

        // Both images unencoded: cursor advances across tiles and across images (kills M3).
        let (all_spans, all_rows) = remap_unencoded_spans(&expanded, &[0, 1]);
        assert_eq!(all_rows, 9);
        let starts: Vec<usize> = all_spans.iter().map(|s| s.emb_row_start).collect();
        assert_eq!(starts, vec![0, 2, 4, 6, 8]);

        // Only second tiled image unencoded: its 3 spans start at 0, 2, 4 (non-zero second span).
        let (b_spans, b_rows) = remap_unencoded_spans(&expanded, &[1]);
        assert_eq!(b_rows, 5);
        let b_starts: Vec<usize> = b_spans.iter().map(|s| s.emb_row_start).collect();
        assert_eq!(b_starts, vec![0, 2, 4]);
    }

    #[test]
    fn check_encoded_visual_shape_allows_pool_slack_and_rejects_elem_or_byte_mismatch() {
        let rows = 4usize;
        let dim = 16usize;
        let expected_elems = rows * dim;
        let expected_bytes = expected_elems * std::mem::size_of::<f32>();

        // Exact fit passes.
        assert!(check_encoded_visual_shape(expected_elems, expected_bytes, rows, dim).is_ok());
        // Larger GpuPool bucket passes when element count matches.
        assert!(
            check_encoded_visual_shape(expected_elems, expected_bytes + 4096, rows, dim).is_ok()
        );
        // Undersized backing buffer rejected even when numel matches.
        assert!(check_encoded_visual_shape(expected_elems, expected_bytes - 4, rows, dim).is_err());
        // Wrong element count rejected even when pooled backing buffer is large enough (kills L12).
        assert!(
            check_encoded_visual_shape(expected_elems - dim, expected_bytes + 4096, rows, dim)
                .is_err()
        );
        assert!(
            check_encoded_visual_shape(expected_elems + dim, expected_bytes + 4096, rows, dim)
                .is_err()
        );
        // Arithmetic overflows rejected with wrap-to-zero / equal-elem inputs (kills B7 and B8).
        assert!(check_encoded_visual_shape(0, usize::MAX, (usize::MAX / 2) + 1, 2).is_err());
        assert!(
            check_encoded_visual_shape((usize::MAX / 4) + 1, 0, (usize::MAX / 4) + 1, 1).is_err()
        );
    }

    #[test]
    fn vision_route_label_matches_legacy_dots_ocr_prefix() {
        assert_eq!(vision_route_label(GenerationRoute::DotsOcr), "dots.ocr");
        assert_eq!(vision_route_label(GenerationRoute::QwenAr), "qwen_ar");
    }

    #[test]
    fn classify_encode_error_preserves_validation_device_and_terminal_boundary() {
        let classify = |e| match classify_encode_error(e) {
            Ok(MediaPrep::Validation(m)) => format!("validation {m}"),
            Ok(MediaPrep::DeviceError(m)) => format!("device {m}"),
            Ok(_) => unreachable!(),
            Err(m) => format!("exit {m}"),
        };
        let v = VisionEncodeError::Validation("corrupt png".into());
        assert_eq!(classify(v), "validation corrupt png");
        let d = VisionEncodeError::Device("hip launch failed".into());
        assert_eq!(classify(d), "device hip launch failed");
        let t = VisionEncodeError::TerminalSync("sync timed out".into());
        assert_eq!(classify(t), "exit sync timed out");
    }

    /// Fake encoder: records the `sole_image` flag and the payload of each
    /// call, then answers with `reply`.
    struct RecordingEncoder {
        calls: std::sync::Mutex<Vec<(bool, ImageFingerprint)>>,
        reply: fn() -> Result<Option<GpuTensor>, VisionEncodeError>,
    }

    impl VisionEncoder for RecordingEncoder {
        fn spec(&self) -> VisionPlaceholderSpec {
            unreachable!()
        }
        fn probe(&self, _: &ImagePayload) -> Result<VisionGeometry, String> {
            unreachable!()
        }
        fn encode(
            &self,
            _: &mut Gpu,
            payload: &ImagePayload,
            sole_image: bool,
            _: &dyn Fn() -> bool,
        ) -> Result<Option<GpuTensor>, VisionEncodeError> {
            self.calls
                .lock()
                .unwrap()
                .push((sole_image, payload.fingerprint));
            (self.reply)()
        }
    }

    struct EncoderModel(RecordingEncoder);

    impl ArchModel for EncoderModel {
        fn dim(&self) -> usize {
            8
        }
        fn n_layers(&self) -> usize {
            1
        }
        fn vocab_size(&self) -> usize {
            16
        }
        fn arch_key(&self) -> &'static str {
            "qwen35"
        }
        fn eos_ids(&self) -> Vec<u32> {
            vec![1]
        }
        fn kv_cache_mut(&mut self) -> Option<&mut hipfire_runtime::llama::KvCache> {
            None
        }
        fn reset_session_state(&mut self, _: &mut Gpu) -> Result<(), String> {
            Ok(())
        }
        fn vision_encoder(&self) -> Option<&dyn VisionEncoder> {
            Some(&self.0)
        }
        fn free_gpu(self: Box<Self>, _: &mut Gpu) {}
    }

    /// Run `prepare_prefill_media` on a prompt with `images` 4-token images
    /// and `reused` cached tokens; returns the outcome and the `sole_image`
    /// flag of each encode call.
    fn prepare_with(
        gpu: &mut Gpu,
        images: usize,
        reused: usize,
        reply: fn() -> Result<Option<GpuTensor>, VisionEncodeError>,
    ) -> (MediaPrep, Vec<(bool, ImageFingerprint)>) {
        let slot = 999u32;
        let fps: Vec<_> = (0..images)
            .map(|i| ImageFingerprint::from_bytes(&[i as u8]))
            .collect();
        let geometry = VisionGeometry {
            n_visual_tokens: 4,
            grid_h: 4,
            grid_w: 4,
            tiles: None,
        };
        let expanded = expand_placeholders(
            &std::iter::once(1)
                .chain((0..images).flat_map(|_| [slot, 2]))
                .collect::<Vec<u32>>(),
            slot,
            &VisionPlaceholderSpec::Framed {
                start_token: Some(10),
                pad_token: 11,
                end_token: Some(12),
            },
            &vec![geometry; images],
            &fps,
            |_, _| unreachable!(),
        )
        .unwrap();
        let payloads: Vec<_> = fps
            .iter()
            .map(|&fingerprint| ImagePayload {
                bytes: Vec::new(),
                width: 1,
                height: 1,
                fingerprint,
            })
            .collect();
        let model = EncoderModel(RecordingEncoder {
            calls: Default::default(),
            reply,
        });
        let prep = prepare_prefill_media(
            &model,
            gpu,
            &mut std::io::stdout(),
            &expanded,
            &payloads,
            reused,
            "hipf-1701-sole-image",
            &|| false,
        );
        (prep, model.0.calls.into_inner().unwrap())
    }

    #[test]
    #[ignore = "requires a HIP device"]
    fn prepare_prefill_media_flags_the_sole_new_image_and_maps_encode_errors() {
        let mut gpu = Gpu::init().unwrap();
        // Image 0 fills slots 2..6 (after its start token), so 6 reused tokens cache it.
        for (images, reused, sole, image) in [(2, 0, false, 0u8), (2, 6, true, 1), (1, 0, true, 0)]
        {
            let (prep, calls) = prepare_with(&mut gpu, images, reused, || Ok(None));
            assert!(matches!(prep, MediaPrep::Aborted));
            let want = (sole, ImageFingerprint::from_bytes(&[image]));
            assert_eq!(calls, vec![want], "{images} images, {reused} reused");
        }
        let (prep, _) = prepare_with(&mut gpu, 1, 0, || {
            Err(VisionEncodeError::Validation("corrupt png".into()))
        });
        assert!(matches!(prep, MediaPrep::Validation(msg) if msg == "corrupt png"));
        let (prep, _) = prepare_with(&mut gpu, 1, 0, || {
            Err(VisionEncodeError::Device("hip launch failed".into()))
        });
        assert!(matches!(prep, MediaPrep::DeviceError(msg) if msg == "hip launch failed"));
    }
}
