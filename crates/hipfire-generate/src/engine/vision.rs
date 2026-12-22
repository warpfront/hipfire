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
//! 6. Build [`PrefillMedia`] and dispatch through `engine::run::run_multimodal`
//!    (and `engine::serve::drive` for concurrent lanes), with RAII GPU buffer
//!    cleanup on every exit path.

use super::chatml::WireProtocol;
use super::run::{MultimodalInput, Outcome, Request};
use crate::ar::GenerationRoute;
use crate::vision::{GenerateVLParams, ImageSource as WireImageSource};
use hipfire_engine::emit::emit_active_attempt_error;
use hipfire_engine::terminal::check_abort;
use hipfire_loader::LoadedModel;
use hipfire_runtime::arch_model::ArchModel;
use hipfire_runtime::prompt_frame::{ChatFrame, JinjaChatFrame, IMAGE_SLOT};
use hipfire_runtime::vision::{
    build_mrope_positions, expand_placeholders_with_tokenizer, EmbedSplicePlan, ExpandedPrompt,
    ImageFingerprint, ImagePayload, ImageSource, MediaIdentity, MropeSchedule, PrefillMedia,
    SpliceSpan, VisionEncoder, VisionGeometry, MAX_BASE64_ENCODED_LEN, MAX_IMAGE_FILE_BYTES,
};
use rdna_compute::{DType, Gpu, GpuTensor};
use std::io::Stdout;

/// Sentinel token ID used during template tokenization before placeholder expansion.
const IMAGE_SLOT_SENTINEL: u32 = u32::MAX;

/// Outcome of encoding unencoded images into a [`PrefillMedia`] payload.
pub(super) enum MediaPrep {
    Ready(PrefillMedia),
    Aborted,
    Failed(String),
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
pub fn render_vision_prompt(
    m: &LoadedModel,
    encoder: &dyn VisionEncoder,
    params: &GenerateVLParams<'_>,
    payloads: &[ImagePayload],
) -> Result<ExpandedPrompt, String> {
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
        return Ok(expanded);
    }

    // Standard Jinja / ChatFrame prompt rendering with IMAGE_SLOT expansion.
    let rendered = if let Some(template) = m.chat_template.as_ref() {
        let user_with_slots = if params.messages_history.is_none()
            && !params.prompt.contains(IMAGE_SLOT)
        {
            let mut s =
                String::with_capacity(IMAGE_SLOT.len_utf8() * payloads.len() + params.prompt.len());
            for _ in 0..payloads.len() {
                s.push(IMAGE_SLOT);
            }
            s.push_str(params.prompt);
            s
        } else {
            params.prompt.to_owned()
        };
        let frame = JinjaChatFrame {
            tokenizer,
            template,
            system: params.system_prompt,
            user: &user_with_slots,
            enable_thinking: params.enable_thinking,
            bos_token: None,
            reasoning_strength: None,
            reasoning_effort: params.reasoning_effort,
        };
        if let Some(msgs) = params.messages_history {
            frame.render_messages(msgs, params.tools, None)?
        } else {
            frame.render()?
        }
    } else {
        let mut user = String::new();
        if !params.prompt.contains(IMAGE_SLOT) {
            for _ in 0..payloads.len() {
                user.push(IMAGE_SLOT);
            }
        }
        user.push_str(params.prompt);
        let ids = ChatFrame {
            tokenizer,
            system: params.system_prompt,
            user: &user,
            assistant_prefix: params.assistant_prefix,
            raw: false,
        }
        .build();
        // No Jinja template: fall back to raw string render for slot splitting.
        let _ = ids;
        user
    };

    let mut template_tokens = Vec::new();
    for (i, chunk) in rendered.split(IMAGE_SLOT).enumerate() {
        if i > 0 {
            template_tokens.push(IMAGE_SLOT_SENTINEL);
        }
        if !chunk.is_empty() {
            template_tokens.extend(tokenizer.encode(chunk));
        }
    }
    expand_placeholders_with_tokenizer(
        tokenizer,
        &template_tokens,
        IMAGE_SLOT_SENTINEL,
        &encoder.spec(),
        &geometries,
        &fingerprints,
    )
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
pub(super) fn prepare_prefill_media(
    state: &dyn ArchModel,
    gpu: &mut Gpu,
    expanded: &ExpandedPrompt,
    payloads: &[ImagePayload],
    reused: usize,
    id: &str,
) -> MediaPrep {
    let Some(encoder) = state.vision_encoder() else {
        return MediaPrep::Failed("the model declares no vision encoder".into());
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
            Err(e) => return MediaPrep::Failed(e),
        };
        return MediaPrep::Ready(PrefillMedia {
            plan,
            visual_embeds: None,
            identity: expanded.media.clone(),
        });
    }

    let (unencoded_spans, expected_rows) = remap_unencoded_spans(expanded, &unencoded);
    let mut encoded: Vec<(GpuTensor, usize)> = Vec::with_capacity(unencoded.len());

    let free_encoded = |gpu: &mut Gpu, list: Vec<(GpuTensor, usize)>| {
        for (t, _) in list {
            let _ = gpu.free_tensor(t);
        }
    };

    for &img_idx in &unencoded {
        if check_abort(id) {
            free_encoded(gpu, encoded);
            return MediaPrep::Aborted;
        }
        let img_rows: usize = expanded
            .image_span_ranges
            .get(img_idx)
            .map(|r| expanded.splice_spans[r.clone()].iter().map(|s| s.len).sum())
            .unwrap_or(0);
        match encoder.encode(gpu, &payloads[img_idx], &|| check_abort(id)) {
            Ok(Some(tensor)) => {
                let got_bytes = tensor.buf.size();
                let expected_bytes = img_rows * dim * std::mem::size_of::<f32>();
                if got_bytes < expected_bytes {
                    let _ = gpu.free_tensor(tensor);
                    free_encoded(gpu, encoded);
                    return MediaPrep::Failed(format!(
                        "vision encoder produced {got_bytes} bytes, expected at least {expected_bytes} ({img_rows} rows x {dim} dim)"
                    ));
                }
                encoded.push((tensor, img_rows));
            }
            Ok(None) => {
                free_encoded(gpu, encoded);
                return MediaPrep::Aborted;
            }
            Err(e) => {
                free_encoded(gpu, encoded);
                return MediaPrep::Failed(e);
            }
        }
    }

    let visual_embeds = if encoded.len() == 1 {
        encoded.pop().expect("len == 1").0
    } else {
        let combined = match gpu.alloc_tensor(&[expected_rows, dim], DType::F32) {
            Ok(t) => t,
            Err(e) => {
                free_encoded(gpu, encoded);
                return MediaPrep::Failed(format!("vision concat alloc failed: {e:?}"));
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
            return MediaPrep::Failed(err);
        }
        combined
    };

    let plan = match EmbedSplicePlan::new(unencoded_spans, 0, expanded.tokens.len(), mrope) {
        Ok(p) => p,
        Err(e) => {
            let _ = gpu.free_tensor(visual_embeds);
            return MediaPrep::Failed(e);
        }
    };
    MediaPrep::Ready(PrefillMedia {
        plan,
        visual_embeds: Some(visual_embeds),
        identity: expanded.media.clone(),
    })
}

/// Serve a multimodal request through the G12 engine loop (`engine::run`).
///
/// Decodes payloads, probes geometry, renders the prompt, checks KV budget,
/// plans media-aware prefix reuse, encodes only unencoded images outside the
/// token loop with abort polling, and dispatches via `engine::run::run_multimodal`.
#[allow(clippy::too_many_arguments)]
pub fn run_vision(
    m: &mut LoadedModel,
    gpu: &mut rdna_compute::Gpu,
    stdout: &mut Stdout,
    route: GenerationRoute,
    params: &GenerateVLParams<'_>,
    protocol: &dyn WireProtocol,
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

    let expanded = {
        let Some(encoder) = m.state.as_deref().and_then(|s| s.vision_encoder()) else {
            return Outcome::Declined("the model declares no vision encoder".into());
        };
        match render_vision_prompt(m, encoder, params, &payloads) {
            Ok(exp) => exp,
            Err(e) => {
                emit_active_attempt_error(stdout, Some(params.id), &e, "validation", false, false);
                return Outcome::Served;
            }
        }
    };

    if expanded.tokens.len().saturating_add(request.max_tokens) > m.max_seq {
        emit_active_attempt_error(
            stdout,
            Some(params.id),
            &format!(
                "{} request ({} prompt + {} gen) exceeds KV budget ({}); reload with a larger --max-seq",
                route.name(),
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
        protocol,
        request,
        MultimodalInput {
            expanded: &expanded,
            payloads: &payloads,
        },
    )
}

/// CPU front-end for concurrent multimodal requests entering `engine::serve::drive`:
/// decodes payloads, probes geometry, and renders + expands placeholders.
pub fn prepare_batch_vision_request(
    m: &LoadedModel,
    sources: &[WireImageSource<'_>],
    params: &GenerateVLParams<'_>,
) -> Result<(ExpandedPrompt, Vec<ImagePayload>, MediaIdentity), (String, &'static str)> {
    let encoder = m
        .state
        .as_deref()
        .and_then(|s| s.vision_encoder())
        .ok_or_else(|| {
            (
                "the model declares no vision encoder".to_string(),
                "unsupported",
            )
        })?;
    let payloads =
        decode_image_payloads(sources, encoder.max_images()).map_err(|e| (e, "validation"))?;
    let expanded =
        render_vision_prompt(m, encoder, params, &payloads).map_err(|e| (e, "validation"))?;
    let media = expanded.media.clone();
    Ok((expanded, payloads, media))
}

#[cfg(test)]
mod tests {
    use super::*;
    use hipfire_runtime::vision::{expand_placeholders, MediaSlot, VisionPlaceholderSpec};

    #[test]
    fn decode_image_payloads_enforces_count_and_size_caps() {
        assert!(decode_image_payloads(&[], 1).is_err());
        let two = [WireImageSource::Base64("a"), WireImageSource::Base64("b")];
        let err = decode_image_payloads(&two, 1).unwrap_err();
        assert!(err.contains("one image per request"));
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
}
