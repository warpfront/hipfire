// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! `load_inkling2_bundle` entry point for the loader's `Carrier` impl.
//! HFQ-only: parse config, index/validate weights, upload the GPU bundle
//! (brief 01), resolve tokenizer, take eos from metadata. No forward, no
//! generation route — generate still fails closed downstream.

use crate::arch::Inkling2;
use crate::arch_model::{Inkling2Bundle, Inkling2State};
use hipfire_runtime::arch::Architecture;
use hipfire_runtime::loader_api::{LoadCtx, ModelSource};

/// Context of a load that omits `max_seq` (the loader's default). Not a cap:
/// an explicit `max_seq` up to [`INKLING2_NATIVE_CONTEXT`] is admitted when the
/// device holds its KV ([`crate::gpu::Inkling2GpuState::new_with_max_seq`]).
pub const INKLING2_MAX_CONTEXT: usize = 32768;

/// Native context of Inkling-2-Mini (`text_config.model_max_length` of the
/// pinned source, `mtp_config.max_position_embeddings`): the largest
/// `max_seq` a load may request.
pub const INKLING2_NATIVE_CONTEXT: usize = 1 << 20;

/// Build the Inkling-2-Mini bundle from an HFQ source.
pub fn load_inkling2_bundle(src: ModelSource, ctx: &mut LoadCtx) -> Result<Inkling2Bundle, String> {
    // Owned decode default (exact gfx1100, kill switch `HIPFIRE_INKLING2_OWNED_DECODE=0`): the allocation
    // registry (the ledger's provenance) must be recording before the first model allocation of this load.
    // A no-op off exact gfx1100, under the kill switch, and when no receipt corpus resolves and none can be
    // built on first load (the corpus tool is not locatable).
    crate::decode_serve::owned_registry_prelude(ctx.gpu)?;
    if ctx.pp > 1 {
        return Err(match &src {
            ModelSource::Hfq(_) => "inkling2: pipeline-parallel (pp>1) unsupported",
            ModelSource::Dir(_) => "inkling2: safetensors + pp>1 unsupported",
        }
        .into());
    }
    match src {
        ModelSource::Hfq(mut hfq_file) => {
            if ctx.max_seq == 0 || ctx.max_seq > INKLING2_NATIVE_CONTEXT {
                return Err(format!(
                    "inkling2: max_seq {} is outside the native context range 1..={INKLING2_NATIVE_CONTEXT}",
                    ctx.max_seq
                ));
            }
            // The KV codec of this load, refused by name before any weight is
            // read (default F16; `q8` is the shared Q8_0 plane).
            let kv_codec = crate::gpu::Inkling2KvCodec::from_kv_mode(ctx.kv_mode_override)?;
            if kv_codec.is_q8() && !crate::gpu_prefill::blocked_prefill_arch(&ctx.gpu.arch_caps) {
                return Err(format!(
                    "{} (device {})",
                    kv_codec.refuse_scalar_attention().unwrap_err(),
                    ctx.gpu.arch
                ));
            }
            let config = <Inkling2 as Architecture>::config_from_hfq(&hfq_file)?;
            let weights =
                <Inkling2 as Architecture>::load_weights(&mut hfq_file, &config, ctx.gpu)?;
            // Fail-closed: artifact must carry a tokenizer.
            let _tokenizer =
                hipfire_runtime::tokenizer::Tokenizer::from_hfq_metadata(&hfq_file.metadata_json)
                    .map_err(|e| format!("tokenizer not found: {e}"))?;
            // GPU bundle (brief 01): VRAM weights + per-visit state. The host
            // `weights` index is retained: `weights.rs` is owned by brief
            // 04/06 and has no drain API yet, so the ~13.9 GB host copy stays
            // mapped for this brief (no host-OOM on a desktop host, but a
            // known deviation from "drop after upload" — a `drain_after_upload`
            // on `Inkling2Weights` closes it).
            let free0 = ctx.gpu.device_mem_info().ok().map(|(f, _)| f);
            let (gpu_weights, gpu_state) =
                crate::gpu::upload(&weights, &config, ctx.gpu, ctx.max_seq, kv_codec)?;
            let summary = gpu_weights.summary.text();
            if let Some(f0) = free0 {
                if let Ok((f1, _)) = ctx.gpu.device_mem_info() {
                    eprintln!(
                        "  inkling2 measured VRAM delta: {} MiB (accounted {:.3} GiB)",
                        (f0 as i64 - f1 as i64) / (1 << 20),
                        gpu_weights.summary.total_bytes() as f64 / (1u64 << 30) as f64,
                    );
                }
            }
            eprintln!("  {summary}");
            if let Some(line) = gpu_weights
                .summary
                .prefill_plan
                .and_then(|p| p.fallback_line(&config))
            {
                eprintln!("  {line}");
            }
            // Typed XTS layout only: one capability line (legacy prints nothing new).
            if let Some(routes) = gpu_weights.xts_route_capability() {
                eprintln!("  {}", routes.load_line());
            }
            // MQ4L-experts only: one admission line (every other layout prints
            // nothing new). The blocked prefill runs the XTS dense producers
            // over upload-attached unit sidecars plus the Lloyd grouped experts.
            if gpu_weights.mq4l_experts {
                eprintln!(
                    "  inkling2 mq4l: Lloyd-experts load ({} layers, qt52 experts + F16 routers); \
                     executing: blocked prefill dense={:?} experts={:?}, scalar decode; \
                     retained serve stays refused (experts are non-symmetric)",
                    gpu_weights.layers.len(),
                    gpu_state.prefill_routes.dense,
                    gpu_state.prefill_routes.experts,
                );
            }
            Ok(Inkling2Bundle {
                eos_tok: config.eos_token,
                config,
                weights,
                state: Inkling2State { seq_pos: 0 },
                gpu_weights: Some(gpu_weights),
                gpu_state: Some(gpu_state),
            })
        }
        ModelSource::Dir(_) => Err(
            "inkling2: safetensors directory sources are not supported; load a single HFQ file"
                .into(),
        ),
    }
}
