// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Qwen3.5/3.6 family generation — extracted from daemon.rs (D3, wave 5).
//! Verbatim move of generate_multi, generate_ep, generate_spec, generate_dflash
//! plus their exclusive EP/cache helpers. No logic changes.

use base64::Engine;
use hipfire_arch_cohere2moe as cohere2moe;
use hipfire_arch_deepseek4 as deepseek4;
use hipfire_arch_dots_ocr::dots_ocr;
use hipfire_arch_gemma4 as gemma4;
use hipfire_arch_lfm2moe as lfm2moe;
use hipfire_arch_lfm2moe::batch::Lfm2DecodeBatchState;
use hipfire_arch_lfm2moe::forward_batch::{
    forward_decode_batch_lfm, forward_decode_batch_prepared_lfm, prepare_decode_batch_inputs_lfm,
};
use hipfire_arch_minimax as minimax;
use hipfire_arch_muse_glimmer as glimmer;
use hipfire_arch_qwen2::qwen2;
use hipfire_arch_qwen35::qwen35;
use hipfire_arch_qwen35::speculative;
use hipfire_arch_qwen35_vl::image;
use hipfire_arch_qwen35_vl::qwen35_vl;
use hipfire_runtime::emit_text::{
    currently_in_think, extract_tool_calls_from_text, ThinkOutputRouter, ThinkRouteEvent,
    ToolOutputRouter, ToolRouteError, ToolRouteEvent,
};
use hipfire_runtime::llama;
use hipfire_runtime::prompt_frame::ThinkMode;
use hipfire_runtime::sampler::{self, SamplerConfig};
use hipfire_runtime::session_cache::SessionRoute;
use hipfire_runtime::tokenizer::TokenTextStream;
use std::any::Any;
use std::io::{BufRead, Write};
use std::sync::{mpsc, Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use hipfire_engine::emit::*;
use hipfire_engine::prompt::*;
use hipfire_engine::redline::*;
use hipfire_engine::scheduler::*;
use hipfire_engine::terminal::*;
use hipfire_engine::turn_cache::*;
use hipfire_loader::bench_topology::EpKind;
use hipfire_loader::{AsstTurnCache, EpArch, EpState, LoadedModel};
use hipfire_runtime::spec::{
    ClientEvent, EmitOutcome, FinishSummary, PrefillOutcome, SpecAdvance, SpecEmit,
    SpecRequestConfig, SpecTarget, Speculator, StopReason,
};

use crate::common::*;
use hipfire_runtime::prompt_frame;
use rdna_compute;

/// Keep host/token publication behind a successful device mutation.
///
/// The PP decode/close/nudge/trailer paths all write recurrent/KV state before
/// exposing their synthetic token. Keeping this sequencing in one inline gate
/// makes the no-failure-publication contract explicit and testable without HIP.
#[inline]
fn publish_after_forward<E>(forward: Result<(), E>, publish: impl FnOnce()) -> Result<(), E> {
    forward?;
    publish();
    Ok(())
}

/// Expert-parallel streaming generate (task #26, ds4 first). Greedy AR via
/// `forward_ep` across the EP ranks; logits gathered on rank 0 and sampled on
/// the host. v1: greedy + basic token streaming (no grammar / tool-calls /
/// think-budget — absent on the EP path). The DeepSeek chat template
/// (`<｜User｜>…<｜Assistant｜>`) is applied here; the daemon's full prompt-frame
/// (multi-turn, messages_history) is a follow-up. See docs/plans/daemon-ep-wiring.md.
#[allow(clippy::too_many_arguments)]
/// Resolved sampling config for the EP (multi-GPU) decode loops. Carries the
/// single-GPU handler's request>rec_*>arch-default resolution (computed at the
/// `generate` call site) into `ep_serve_ds4` / `ep_serve_minimax`, which apply
/// it host-side over the downloaded f32 logits via `llama::sample_full_dist`.
/// The penalty fields are applied only by the Qwen3.5 dense-TP and MoE-EP
/// servers ([`qwen_ep_sample`]); the daemon refuses a non-neutral penalty for
/// every other EP arch (`request_guards::ep_refusal`).
#[derive(Clone, Copy)]
pub struct EpSampling {
    pub request_seed: u32,
    pub temp: f32,
    pub top_p: f32,
    pub top_k: Option<u32>,
    pub min_p: Option<f32>,
    pub repeat_penalty: f32,
    pub repeat_window: usize,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
}

impl EpSampling {
    /// The request's sampler policy as a [`SamplerConfig`], so EP penalizes
    /// with the single-GPU Qwen AR producer's arithmetic
    /// ([`sampler::apply_logit_policy_cpu`], the penalty stage of
    /// `sampler::sample_cpu`). The window is the single-GPU one: the request's
    /// `repeat_window` (at least 1) bounded by the 2048-token repeat buffer.
    pub(crate) fn policy(&self) -> SamplerConfig {
        SamplerConfig {
            temperature: self.temp,
            top_p: self.top_p,
            repeat_penalty: self.repeat_penalty,
            repeat_window: self
                .repeat_window
                .max(1)
                .min(hipfire_arch_qwen35::mtp_spec::PENALTY_REPEAT_CAP),
            presence_penalty: self.presence_penalty,
            frequency_penalty: self.frequency_penalty,
            blocked_tokens: Vec::new(),
            top_k: self.top_k,
            min_p: self.min_p,
        }
    }

    fn penalties_active(&self) -> bool {
        self.repeat_penalty != 1.0 || self.presence_penalty != 0.0 || self.frequency_penalty != 0.0
    }
}

/// Qwen3.5 EP (dense-TP and MoE) next token: rank 0's downloaded logits get
/// the request's repeat/presence/frequency penalties over `generated` (the
/// tokens this request has committed so far, never the prompt: the single-GPU
/// Qwen AR producer's `ngram_scope`) through
/// [`sampler::apply_logit_policy_cpu`], then the EP sampler runs. Sampling is
/// host-side over rank 0's logits (the LM head runs on rank 0 only), so this
/// is the one place EP can penalize.
fn qwen_ep_sample(logits: &mut [f32], generated: &[u32], sampling: &EpSampling) -> u32 {
    if sampling.penalties_active() {
        sampler::apply_logit_policy_cpu(logits, generated, &sampling.policy());
    }
    llama::sample_full_dist(
        logits,
        sampling.temp,
        sampling.top_p,
        sampling.top_k,
        sampling.min_p,
    )
}

/// Which EP serve body owns a loaded EP model. Pure so the dispatch contract
/// is unit-testable. Archs without an `EpArch` (LFM2, Cohere2, anything new)
/// must NOT reach a serve body: the old `_ => ep_serve_ds4` fallthrough ran
/// the DeepSeek4 EP protocol against foreign weights instead of refusing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EpServeTarget {
    Minimax,
    Qwen35Moe,
    Qwen35DenseTp,
    Deepseek4,
    UnsupportedArch(u32),
}

/// EP serve dispatch by the loaded EP state's kind. The loaded `EpArch` alone
/// selects the server (a dense-TP load and a MoE load of the same arch family
/// are different kinds). No loaded EP state is an explicit refusal naming
/// `arch_id`, never a wrong-server fallthrough.
pub fn ep_serve_target(ep: Option<&EpArch>, arch_id: u32) -> EpServeTarget {
    ep_serve_target_of(ep.map(EpArch::kind), arch_id)
}

/// Pure core of [`ep_serve_target`], keyed on the loaded [`EpKind`].
fn ep_serve_target_of(kind: Option<EpKind>, arch_id: u32) -> EpServeTarget {
    match kind {
        Some(EpKind::Ds4) => EpServeTarget::Deepseek4,
        Some(EpKind::Minimax) => EpServeTarget::Minimax,
        Some(EpKind::Qwen35Moe) => EpServeTarget::Qwen35Moe,
        Some(EpKind::Qwen35DenseTp) => EpServeTarget::Qwen35DenseTp,
        None => EpServeTarget::UnsupportedArch(arch_id),
    }
}

pub fn generate_ep(
    m: &mut LoadedModel,
    stdout: &mut std::io::Stdout,
    id: &str,
    prompt: &str,
    system_prompt: Option<&str>,
    max_tokens: usize,
    max_think_tokens: usize,
    think_mode: ThinkMode,
    tools: Option<&[serde_json::Value]>,
    messages_history: Option<&[hipfire_runtime::prompt_frame::Message]>,
    stop: &[String],
    sampling: EpSampling,
    enable_thinking: bool,
    reasoning_effort: Option<&str>,
) {
    // ── Canonical multi-turn render via the arch's trained chat_template
    // (ds4/minimax). Mirrors generate_minimax: `messages_history` (the full
    // conversation, live user last) → render_messages with `tools` threaded;
    // falls back to a synthesized [system?, user] turn when no history is
    // supplied. The trim_blocks/lstrip_blocks env (prompt_frame) keeps the
    // structural prefix history-invariant so the EP LCP cache below can hit.
    // `primed_think` records whether the render ended on the MiniMax `<think>`
    // generation primer (re-emitted display-only in ep_serve_minimax). ──
    let mut primed_think = false;
    let prompt_route = hipfire_loader::ep_prompt_route(m.ep.as_ref().map(|ep| &ep.inner));
    let prompt_ids: Vec<u32> = match prompt_route {
        hipfire_loader::EpPromptRoute::Dsml => {
            primed_think = false;
            let tokenizer = m.tokenizer.as_ref().unwrap();
            let eos_tok = m.deepseek4_eos_tok;
            build_deepseek4_dsml_prompt(
                tokenizer,
                system_prompt,
                tools,
                messages_history,
                prompt,
                think_mode,
                eos_tok,
                &mut m.asst_turn_cache,
            )
        }
        hipfire_loader::EpPromptRoute::Jinja => {
            let tokenizer = m.tokenizer.as_ref().unwrap();
            if let Some(template) = m.chat_template.as_ref() {
                let frame = hipfire_runtime::prompt_frame::JinjaChatFrame {
                    tokenizer,
                    template,
                    system: system_prompt,
                    user: prompt,
                    enable_thinking,
                    bos_token: None,
                    reasoning_strength: None,
                    reasoning_effort,
                };
                let render_result = if tools.is_some() || messages_history.is_some() {
                    let synthesized: Vec<hipfire_runtime::prompt_frame::Message>;
                    let messages_slice: &[hipfire_runtime::prompt_frame::Message] =
                        match messages_history {
                            Some(h) => h,
                            None => {
                                let mut v = Vec::new();
                                if let Some(sys) = system_prompt {
                                    v.push(hipfire_runtime::prompt_frame::Message {
                                        role: hipfire_runtime::prompt_frame::Role::System,
                                        content: sys.to_string(),
                                        reasoning_content: None,
                                        name: None,
                                        rendered_name: None,
                                        tool_calls: Vec::new(),
                                        tool_call_id: None,
                                        tool_plan: String::new(),
                                    });
                                }
                                v.push(hipfire_runtime::prompt_frame::Message {
                                    role: hipfire_runtime::prompt_frame::Role::User,
                                    content: prompt.to_string(),
                                    reasoning_content: None,
                                    name: None,
                                    rendered_name: None,
                                    tool_calls: Vec::new(),
                                    tool_call_id: None,
                                    tool_plan: String::new(),
                                });
                                synthesized = v;
                                &synthesized
                            }
                        };
                    frame.render_messages(messages_slice, tools, None)
                } else {
                    frame.render()
                };
                match render_result {
                    Ok(rendered) => {
                        primed_think = rendered.trim_end().ends_with("<think>");
                        tokenizer.encode(&rendered)
                    }
                    Err(e) => {
                        emit_active_attempt_error(
                            stdout,
                            Some(id),
                            &format!("EP jinja render: {}", format!("{e}").replace('"', "'")),
                            "validation",
                            false,
                            false,
                        );
                        let _ = stdout.flush();
                        return;
                    }
                }
            } else {
                // No embedded template — minimal ds4-style fallback (single-turn).
                let mut ids = Vec::new();
                if let Some(b) = tokenizer.special_token_id("<｜begin▁of▁sentence｜>") {
                    ids.push(b);
                }
                ids.extend(tokenizer.encode(&format!("<｜User｜>{prompt}<｜Assistant｜>")));
                ids
            }
        }
    };
    if hipfire_config::developer_var("HIPFIRE_DEEPSEEK4_DUMP_PROMPT")
        .ok()
        .as_deref()
        == Some("1")
    {
        let tk = m.tokenizer.as_ref().unwrap();
        eprintln!(
            "[ep prompt dump] arch={} {} tokens, decoded:\n>>>\n{}\n<<<",
            m.arch_id,
            prompt_ids.len(),
            tk.decode(&prompt_ids)
        );
    }
    if prompt_ids.is_empty() {
        emit_active_attempt_error(
            stdout,
            Some(id),
            "EP: empty prompt after render",
            "validation",
            false,
            false,
        );
        let _ = stdout.flush();
        return;
    }
    let eos_tok = match hipfire_loader::ep_eos_route(m.ep.as_ref().map(|ep| &ep.inner)) {
        hipfire_loader::EpEosRoute::Minimax => {
            // MiniMax EP state lives in `m.ep`, not `m.state`, so `minimax()` is
            // None here — read the EP eos carried on LoadedModel (set at load).
            m.minimax_eos_tok
        }
        hipfire_loader::EpEosRoute::Qwen35 => m.qwen35_eos_tok,
        hipfire_loader::EpEosRoute::Deepseek4 => m.deepseek4_eos_tok,
    };
    // Route by the loaded `EpArch` kind, never by arch_id: arch 5|6 covers
    // both the MoE server (`EpArch::Qwen35`) and the dense-TP server
    // (`EpArch::Qwen35DenseTp`), and a MoE model must never enter the
    // dense-TP server (nor vice versa).
    let serve_target = ep_serve_target(m.ep.as_ref().map(|ep| &ep.inner), m.arch_id);
    match serve_target {
        EpServeTarget::Minimax => ep_serve_minimax(
            m,
            stdout,
            id,
            &prompt_ids,
            eos_tok,
            max_tokens,
            primed_think,
            sampling,
        ),
        EpServeTarget::Qwen35Moe => ep_serve_qwen35_moe(
            m,
            stdout,
            id,
            &prompt_ids,
            eos_tok,
            max_tokens,
            max_think_tokens,
            stop,
            primed_think,
            sampling,
            tools.is_some_and(|tools| !tools.is_empty()),
        ),
        EpServeTarget::Qwen35DenseTp => ep_serve_qwen35_dense_tp(
            m,
            stdout,
            id,
            &prompt_ids,
            eos_tok,
            max_tokens,
            max_think_tokens,
            stop,
            primed_think,
            sampling,
            tools.is_some_and(|tools| !tools.is_empty()),
        ),
        EpServeTarget::Deepseek4 => ep_serve_ds4(
            m,
            stdout,
            id,
            &prompt_ids,
            eos_tok,
            max_tokens,
            think_mode,
            tools,
            sampling,
        ),
        EpServeTarget::UnsupportedArch(arch) => {
            // Fail closed: no EP state is loaded for this model (LFM2,
            // Cohere2, anything new), so there is no correct server to call.
            // Name the arch rather than running another arch's EP protocol
            // against foreign weights.
            emit_active_attempt_error(
                stdout,
                Some(id),
                &format!(
                    "EP generate not supported for arch_id={arch} \
                     (no loaded expert/tensor-parallel model)"
                ),
                "unsupported",
                false,
                false,
            );
            let _ = stdout.flush();
            return;
        }
    }
}

/// Stream one decoded text fragment as a token JSON event (empty fragments,
/// e.g. half a multi-byte character, are held by the caller's stream).
pub fn ep_emit_token(stdout: &mut std::io::Stdout, id: &str, piece: &str) {
    if piece.is_empty() {
        return;
    }
    let _ = writeln!(
        stdout,
        r#"{{"type":"token","id":"{}","text":{},"attempt_id":{}}}"#,
        id,
        serde_json::to_string(piece).unwrap_or_else(|_| "\"\"".to_string()),
        active_attempt_id()
    );
    let _ = stdout.flush();
}

// ── Shared mesh forward entrypoints ───────────────────────────────────────
// One definition of each expert-/tensor-parallel prefill and decode forward.
// The serve loops below and the daemon's synthetic `bench_prefill` /
// `bench_decode` probes (`crate::bench_topology`) both call these, so the
// benchmark times the forward `serve` runs and never a second copy of it.

/// Dense-TP prefill chunk length: the rank's prefill batch, not a fixed 32 (M=32
/// misses the MMQ batch floor and fires the per-layer collectives 16x more often
/// than the chunk the TP prefill re-chunks to internally).
pub fn dense_tp_prefill_chunk_len(m: &LoadedModel) -> Result<usize, String> {
    match m.ep.as_ref() {
        // The mesh route's prefill epochs are bounded by the rank batch scratch.
        Some(EpState {
            inner: EpArch::Qwen35MeshTp { ranks, .. },
            ..
        }) => ranks
            .first()
            .map(|rank| rank.max_batch())
            .ok_or_else(|| "dense TP mesh serve without ranks".to_string()),
        Some(EpState { gpus, .. }) => {
            Ok(qwen35::prefill_max_batch_tp(&gpus.devices[0], gpus.devices.len()).max(1))
        }
        None => Err("dense TP serve without EP state".to_string()),
    }
}

/// Rank 0's logits tensor of a dense-TP load, either route.
fn dense_tp_rank0_logits(inner: &EpArch) -> Option<&rdna_compute::GpuTensor> {
    match inner {
        EpArch::Qwen35DenseTp { scratches, .. } => scratches.first().map(|s| &s.logits),
        EpArch::Qwen35MeshTp { ranks, .. } => ranks.first().map(|rank| rank.logits()),
        _ => None,
    }
}

/// Drain every undrained mesh epoch of `pending` (oldest first) with ONE
/// `Gpus::drain_mesh_epochs`; leaves `pending` empty whatever the outcome.
fn dense_tp_mesh_drain(
    gpus: &mut hipfire_runtime::multi_gpu::Gpus,
    pending: &mut Vec<hipfire_runtime::multi_gpu::executor::MeshTicket>,
) -> Result<(), String> {
    if pending.is_empty() {
        return Ok(());
    }
    gpus.drain_mesh_epochs(std::mem::take(pending))
}

/// [`dense_tp_mesh_drain`] for whichever route `inner` is: a no-op off the
/// mesh route.
pub(crate) fn dense_tp_mesh_drain_inner(
    gpus: &mut hipfire_runtime::multi_gpu::Gpus,
    inner: &mut EpArch,
) -> Result<(), String> {
    match inner {
        EpArch::Qwen35MeshTp { pending, .. } => dense_tp_mesh_drain(gpus, pending),
        _ => Ok(()),
    }
}

/// One epoch of the mesh route: `tokens` as `route` at `start` on every rank.
/// `next_op` is the load's strictly increasing op id. The epoch runs through
/// `Qwen35TpProgram::run_epoch`, which only ENQUEUES it: the ticket of a
/// submitted epoch is pushed on `pending` (a replayed whole-token graph has
/// none) and drained at the serve loop's rank-0 logits read, at reset and
/// abort, at unload and by the bench sync, like the hand route's
/// enqueue-then-download.
#[allow(clippy::too_many_arguments)]
fn dense_tp_mesh_epoch(
    gpus: &mut hipfire_runtime::multi_gpu::Gpus,
    ranks: &mut [qwen35::mesh_tp::Qwen35TpRank],
    plan: &hipfire_runtime::mesh_split::SplitPlan,
    program: &qwen35::mesh_tp::Qwen35TpProgram,
    next_op: &mut u64,
    pending: &mut Vec<hipfire_runtime::multi_gpu::executor::MeshTicket>,
    route: hipfire_runtime::multi_gpu::executor::MeshRoute,
    tokens: &[u32],
    start: usize,
) -> Result<(), String> {
    *next_op += 1;
    let epoch = hipfire_runtime::multi_gpu::executor::ForwardEpoch {
        mesh_epoch: gpus.mesh.epoch(),
        load_id: 1,
        request_id: 1,
        op_id: *next_op,
        route,
        start_position: start,
        actual_rows: tokens.len(),
        route_rows: tokens.len(),
        policy_id: 1,
    };
    pending.extend(program.run_epoch(gpus, ranks, plan, &epoch, tokens)?);
    Ok(())
}

/// The single prefill→decode seal of a TP/EP prompt: every rank's DeltaNet
/// stream transitions to Sealed at `position`. Mesh-TP ranks own their state
/// behind the mesh program and are not reached here.
pub(crate) fn seal_ep_dn_states(m: &mut LoadedModel, position: usize) -> Result<(), String> {
    let Some(EpState { gpus, inner }) = m.ep.as_mut() else {
        return Ok(());
    };
    let dn_states = match inner {
        EpArch::Qwen35DenseTp { dn_states, .. } | EpArch::Qwen35 { dn_states, .. } => dn_states,
        _ => return Ok(()),
    };
    for (rank, dn) in dn_states.iter_mut().enumerate() {
        dn.seal_streams(&mut gpus.devices[rank], position)
            .map_err(|e| format!("GDN stream seal rank {rank}: {e}"))?;
    }
    Ok(())
}

/// One dense-TP prefill chunk written at absolute position `start_pos`.
pub fn dense_tp_prefill_chunk(
    m: &mut LoadedModel,
    chunk: &[u32],
    start_pos: usize,
) -> Result<(), String> {
    let Some(EpState { gpus, inner }) = m.ep.as_mut() else {
        return Err("dense TP prefill without EP state".to_string());
    };
    match inner {
        EpArch::Qwen35DenseTp {
            shard,
            configs,
            weights,
            kv_caches,
            dn_states,
            scratches,
        } => qwen35::forward_prefill_dense_tp(
            gpus, shard, weights, configs, chunk, start_pos, kv_caches, dn_states, scratches,
        )
        .map_err(|e| format!("dense TP prefill: {e:?}")),
        EpArch::Qwen35MeshTp {
            ranks,
            plan,
            program,
            next_op,
            pending,
            ..
        } => dense_tp_mesh_epoch(
            gpus,
            ranks,
            plan,
            program,
            next_op,
            pending,
            hipfire_runtime::multi_gpu::executor::MeshRoute::Prefill,
            chunk,
            start_pos,
        )
        .map_err(|e| format!("dense TP mesh prefill: {e}")),
        _ => Err("EP arch mismatch (expected dense Qwen TP)".to_string()),
    }
}

/// One dense-TP single-token decode forward at KV position `pos`.
pub fn dense_tp_decode_forward(m: &mut LoadedModel, token: u32, pos: usize) -> Result<(), String> {
    let Some(EpState { gpus, inner }) = m.ep.as_mut() else {
        return Err("dense TP decode without EP state".to_string());
    };
    match inner {
        EpArch::Qwen35DenseTp {
            shard,
            configs,
            weights,
            kv_caches,
            dn_states,
            scratches,
        } => qwen35::forward_scratch_dense_tp(
            gpus, shard, weights, configs, token, pos, kv_caches, dn_states, scratches,
        )
        .map_err(|e| format!("dense TP decode: {e:?}")),
        EpArch::Qwen35MeshTp {
            ranks,
            plan,
            program,
            next_op,
            pending,
            ..
        } => dense_tp_mesh_epoch(
            gpus,
            ranks,
            plan,
            program,
            next_op,
            pending,
            hipfire_runtime::multi_gpu::executor::MeshRoute::Decode,
            std::slice::from_ref(&token),
            pos,
        )
        .map_err(|e| format!("dense TP mesh decode: {e}")),
        _ => Err("EP arch mismatch (expected dense Qwen TP)".to_string()),
    }
}

/// One batched Qwen3.5-MoE EP prefill window starting at `off` into
/// `prompt_ids`; returns the end offset. Windows are `<=` the common prefill
/// scratch `max_batch`; the absolute `start_pos` is the window offset (the
/// caller reset KV/DN). Scratch source: load-owned `prefill_pbs` /
/// `prefill_partials` when `batch` is `None`; when a batch owner is staged the
/// loader drains those and the sequential fallthrough reuses the batch seed
/// scratch via `sequential_prefill_scratch_mut`. Missing or empty scratch
/// fails closed before any GPU mutation. No token fallback.
pub fn qwen35_moe_ep_prefill_window(
    m: &mut LoadedModel,
    prompt_ids: &[u32],
    off: usize,
) -> Result<usize, String> {
    let prompt_n = prompt_ids.len();
    let Some(EpState { gpus, inner }) = m.ep.as_mut() else {
        return Err("qwen35 MoE EP prefill without EP state".to_string());
    };
    let EpArch::Qwen35 {
        config,
        weights,
        kv_caches,
        dn_states,
        scratches,
        batch,
        prefill_pbs,
        prefill_partials,
        ..
    } = inner
    else {
        return Err("EP arch mismatch (expected qwen35 MoE EP)".to_string());
    };
    let n_rank = gpus.devices.len();
    // Select prefill scratch once per window: seed when batch staged, else
    // load-owned sequential buffers.
    if let Some(batch_state) = batch.as_mut() {
        // Disjoint borrow from the concrete batch owner: seed scratch plus the
        // SAME live lease `prefill_lane`/`forward_tick` reduce under, so the MoE
        // partial sum uses the leased rooted API the lease guard requires. No
        // new pool, no re-acquire, no release.
        let (pbs, parts, peer_lease) = batch_state.sequential_prefill_scratch_mut();
        if pbs.is_empty() || parts.is_empty() || pbs.len() != n_rank || parts.len() != n_rank {
            Err("qwen35 MoE EP prefill missing batch seed scratch".to_string())
        } else {
            let max_batch = pbs[0].max_batch;
            if max_batch == 0 {
                Err("qwen35 MoE EP prefill seed max_batch is zero".to_string())
            } else {
                let end = (off + max_batch).min(prompt_n);
                let start_pos = off;
                qwen35::forward_prefill_batch_ep(
                    gpus,
                    weights,
                    config,
                    &prompt_ids[start_pos..end],
                    start_pos,
                    kv_caches,
                    dn_states,
                    scratches,
                    pbs,
                    parts,
                    peer_lease,
                )
                .map(|_| end)
                .map_err(|e| format!("qwen35 MoE EP prefill: {e:?}"))
            }
        }
    } else if prefill_pbs.is_empty()
        || prefill_partials.is_empty()
        || prefill_pbs.len() != n_rank
        || prefill_partials.len() != n_rank
    {
        Err("qwen35 MoE EP prefill missing load-owned prefill scratch".to_string())
    } else {
        let max_batch = prefill_pbs[0].max_batch;
        if max_batch == 0 {
            Err("qwen35 MoE EP prefill scratch max_batch is zero".to_string())
        } else {
            let end = (off + max_batch).min(prompt_n);
            let start_pos = off;
            // Plain sequential without batch: no live lease, so the unleased
            // selection inside is unchanged.
            qwen35::forward_prefill_batch_ep(
                gpus,
                weights,
                config,
                &prompt_ids[start_pos..end],
                start_pos,
                kv_caches,
                dn_states,
                scratches,
                prefill_pbs,
                prefill_partials,
                None,
            )
            .map(|_| end)
            .map_err(|e| format!("qwen35 MoE EP prefill: {e:?}"))
        }
    }
}

/// One Qwen3.5-MoE EP single-token decode forward at KV position `pos`.
pub fn qwen35_moe_ep_decode_forward(
    m: &mut LoadedModel,
    token: u32,
    pos: usize,
) -> Result<(), String> {
    let Some(EpState { gpus, inner }) = m.ep.as_mut() else {
        return Err("qwen35 MoE EP decode without EP state".to_string());
    };
    let EpArch::Qwen35 {
        config,
        weights,
        kv_caches,
        dn_states,
        scratches,
        partials,
        batch,
        ..
    } = inner
    else {
        return Err("EP arch mismatch (expected qwen35 MoE EP)".to_string());
    };
    // Batch-staged sequential fallback borrows the SAME live lease the batch
    // owner reduces under; ordinary sequential keeps None.
    let peer_lease = batch.as_ref().and_then(|b| b.peer_reduce_lease());
    qwen35::forward_ep(
        gpus, weights, config, token, pos, kv_caches, dn_states, scratches, partials, peer_lease,
    )
    .map_err(|e| format!("qwen35 MoE EP decode: {e:?}"))
}

/// DeepSeek4 EP prompt prefill from position 0: the batched chunked route when
/// the load staged its prefill scratch, else the token-at-a-time `forward_ep`.
/// `aborted` is polled before a batched prefill and before every token of the
/// token loop; `Ok(true)` means it fired (nothing further ran). `Err` carries
/// the wire message, already quote-sanitized.
pub fn ds4_ep_prefill(
    m: &mut LoadedModel,
    prompt_ids: &[u32],
    mut aborted: impl FnMut() -> bool,
) -> Result<bool, String> {
    let Some(EpState { gpus, inner }) = m.ep.as_mut() else {
        return Err("EP arch mismatch (expected ds4)".to_string());
    };
    let EpArch::Ds4 {
        config,
        weights,
        state,
        partials,
        prefill,
    } = inner
    else {
        return Err("EP arch mismatch (expected ds4)".to_string());
    };
    if !prefill.is_empty() {
        if aborted() {
            return Ok(true);
        }
        deepseek4::forward::forward_ep_prefill_batch_chunked(
            gpus, weights, config, state, prefill, prompt_ids, 0,
        )
        .map_err(|e| {
            format!(
                "forward_ep batched prefill: {}",
                format!("{e}").replace('"', "'")
            )
        })?;
    } else {
        for (pos, &t) in prompt_ids.iter().enumerate() {
            if aborted() {
                return Ok(true);
            }
            deepseek4::forward::forward_ep(gpus, weights, config, state, partials, t, pos as u32)
                .map_err(|e| format!("forward_ep prefill: {}", format!("{e}").replace('"', "'")))?;
        }
    }
    Ok(false)
}

/// Dense Qwen TP2..TP5 serving loop with batched tensor-parallel prefill and
/// Qwen contract-v2 semantic streaming.
#[allow(clippy::too_many_arguments)]
pub fn ep_serve_qwen35_dense_tp(
    m: &mut LoadedModel,
    stdout: &mut std::io::Stdout,
    id: &str,
    prompt_ids: &[u32],
    eos_tok: u32,
    max_tokens: usize,
    max_think_tokens: usize,
    stop: &[String],
    primed_think: bool,
    sampling: EpSampling,
    tools_enabled: bool,
) {
    let prompt_n = prompt_ids.len();
    let max_tokens = crate::common::fit_max_tokens(max_tokens, prompt_n, m.physical_cap);
    if prompt_n.saturating_add(max_tokens) > m.physical_cap {
        emit_active_attempt_error(
            stdout,
            Some(id),
            &format!(
                "prompt exceeds context capacity: prompt={prompt_n} + max_tokens={max_tokens} > capacity={}",
                m.physical_cap
            ),
            "context_length",
            false,
            false,
        );
        let _ = stdout.flush();
        return;
    }

    // This route replays the complete rendered conversation each request.
    // Any pre-request reset failure is terminal too: the EP epilogue below
    // re-runs the reset and attests every rank before exposing the error.
    let reset_error = {
        let mut error = None;
        if let Some(EpState { gpus, inner }) = m.ep.as_mut() {
            match inner {
                EpArch::Qwen35DenseTp { dn_states, .. } => {
                    for (rank, state) in dn_states.iter_mut().enumerate() {
                        let gpu = &mut gpus.devices[rank];
                        if let Err(e) = gpu.bind_thread() {
                            error = Some(format!("dense TP bind_thread rank {rank}: {e:?}"));
                            break;
                        }
                        if let Err(e) = state.reset(gpu) {
                            error = Some(format!("dense TP state reset rank {rank}: {e:?}"));
                            break;
                        }
                        gpu.invalidate_graph_state();
                    }
                }
                EpArch::Qwen35MeshTp { ranks, pending, .. } => {
                    if let Err(e) = dense_tp_mesh_drain(gpus, pending) {
                        error = Some(format!("dense TP mesh pending drain: {e}"));
                    }
                    for (rank, state) in ranks.iter_mut().enumerate() {
                        let Some(gpu) = gpus.devices.get_mut(rank) else {
                            error = Some(format!("dense TP mesh rank {rank} has no device"));
                            break;
                        };
                        if let Err(e) = state.reset(gpu) {
                            error = Some(format!("dense TP mesh state reset rank {rank}: {e}"));
                            break;
                        }
                        gpu.invalidate_graph_state();
                    }
                }
                _ => {}
            }
        }
        error
    };
    if let Some(error) = reset_error {
        dense_tp_fail_closed_error(m, stdout, id, &error, "validation", false);
        let _ = stdout.flush();
        return;
    }
    m.seq_pos = 0;
    m.conversation_tokens.clear();
    // `primed_think` preserves Jinja enable_thinking semantics (render ended on
    // an open `<think>` primer). Tool requests fail closed before this route.
    crate::ar::emit_generation_start(
        crate::ar::active_generation_route().unwrap_or(crate::ar::GenerationRoute::QwenAr),
        stdout,
        id,
        primed_think,
    );

    let t_prefill = Instant::now();
    // Chunk at the rank's prefill batch, not a fixed 32: M=32 misses the MMQ
    // batch floor (128) and fires the per-layer collectives 16x more often
    // than the chunk the TP prefill re-chunks to internally (8k prompt on
    // 2x gfx1100: 72.1 -> 54.7 s wall).
    let tp_prefill_chunk = match dense_tp_prefill_chunk_len(m) {
        Ok(chunk) => chunk,
        Err(message) => {
            dense_tp_fail_closed_error(m, stdout, id, &message, "validation", false);
            let _ = stdout.flush();
            return;
        }
    };
    for (chunk_index, chunk) in prompt_ids.chunks(tp_prefill_chunk).enumerate() {
        if check_abort(id) {
            ep_emit_abort(
                crate::ar::active_generation_route().unwrap_or(crate::ar::GenerationRoute::QwenAr),
                stdout,
                id,
                m,
                0,
            );
            return;
        }
        if let Err(message) = dense_tp_prefill_chunk(m, chunk, chunk_index * tp_prefill_chunk) {
            dense_tp_fail_closed_error(m, stdout, id, &message, "validation", false);
            let _ = stdout.flush();
            return;
        }
        crate::common::emit_prefill_progress(
            stdout,
            id,
            Some(active_attempt_id()),
            chunk_index * tp_prefill_chunk + chunk.len(),
            prompt_ids.len(),
        );
    }
    // Bookkeeping matches the fully replayed prompt so decode commits extend
    // the same conversation/stream positions the single-GPU path would.
    if let Err(message) = seal_ep_dn_states(m, prompt_n) {
        dense_tp_fail_closed_error(m, stdout, id, &message, "validation", false);
        let _ = stdout.flush();
        return;
    }
    m.conversation_tokens.extend_from_slice(prompt_ids);
    m.seq_pos = prompt_n;
    let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
    let logits_result: Result<Vec<f32>, String> = (|| {
        let Some(EpState { gpus, inner }) = m.ep.as_mut() else {
            return Err("dense TP first-logits without EP state".to_string());
        };
        let Some(logits_tensor) = dense_tp_rank0_logits(inner) else {
            return Err("EP arch mismatch (expected dense Qwen TP)".to_string());
        };
        if let Err(e) = gpus.devices[0].bind_thread() {
            return Err(format!("dense TP first-logits bind_thread: {e:?}"));
        }
        let logits = gpus.devices[0]
            .download_f32(logits_tensor)
            .map_err(|e| format!("dense TP first-logits download: {e:?}"));
        // Rank 0's download synchronized rank 0; the drain synchronizes the
        // other ranks and surfaces executor errors for the enqueued epochs.
        let drained = dense_tp_mesh_drain_inner(gpus, inner)
            .map_err(|e| format!("dense TP first-logits mesh drain: {e}"));
        // Whole-token TP2 graphs use bounded device barriers; rank 0's download
        // checks only rank 0. Check (and clear) every rank whatever the download
        // returned, so no rank's timeout leaks into the next request.
        let waits = gpus
            .take_device_wait_errors()
            .map_err(|e| format!("dense TP first-logits: {e}"));
        let logits = logits?;
        drained?;
        waits?;
        Ok(logits)
    })();
    let mut logits = match logits_result {
        Ok(logits) => logits,
        Err(message) => {
            dense_tp_fail_closed_error(m, stdout, id, &message, "validation", false);
            let _ = stdout.flush();
            return;
        }
    };

    let t_decode = Instant::now();
    let mut semantic =
        crate::ar::QwenArSemanticProducer::new_with_tool_protocol(id, primed_think, tools_enabled);
    let mut streamed_tokens: Vec<u32> = Vec::new();
    let mut bytes_fed_to_filter = 0usize;
    let mut generated = 0usize;
    let mut think_count = 0usize;
    // User stop sequences gate the answer channel before it is emitted.
    semantic.stop = hipfire_runtime::stop_sequence::StopMatcher::new(stop);
    while generated < max_tokens {
        if check_abort(id) {
            ep_emit_abort(
                crate::ar::active_generation_route().unwrap_or(crate::ar::GenerationRoute::QwenAr),
                stdout,
                id,
                m,
                generated,
            );
            return;
        }
        let next = qwen_ep_sample(&mut logits, &m.conversation_tokens[prompt_n..], &sampling);

        // KV write before any client-visible classify/emit (same contract as AR).
        let write_pos = m.seq_pos;
        let forward_result: Result<(), String> = dense_tp_decode_forward(m, next, write_pos);
        if let Err(message) = forward_result {
            dense_tp_fail_closed_error(m, stdout, id, &message, "validation", false);
            return;
        }

        let prev_fed = bytes_fed_to_filter;
        let elapsed_ms = t_decode.elapsed().as_millis() as u64;
        let filter_stop = match semantic.commit_and_classify(
            stdout,
            next,
            || {
                let pos = crate::ar::qwen_ar_raw_commit_token(
                    &mut m.conversation_tokens,
                    &mut streamed_tokens,
                    &mut m.seq_pos,
                    next,
                    crate::ar::QwenArRawCommitDisposition::ClassifiedVisible,
                );
                let all_bytes = m.tokenizer.as_ref().unwrap().decode_bytes(&streamed_tokens);
                let new_bytes = all_bytes[prev_fed.min(all_bytes.len())..].to_vec();
                bytes_fed_to_filter = all_bytes.len();
                (pos, new_bytes)
            },
            |pos, out| {
                emit_committed_event(out, id, next, pos, elapsed_ms);
            },
        ) {
            Ok(stop) => stop,
            Err(err) => {
                dense_tp_fail_closed_error(
                    m,
                    stdout,
                    id,
                    &format!("dense TP semantic classify: {err}"),
                    "validation",
                    false,
                );
                return;
            }
        };
        generated += 1;

        // Conservative think-budget: count tokens while the router is inside a
        // think span. Exceeding a nonzero cap fails closed — no force-close
        // splice and no partial semantic done.
        if max_think_tokens > 0 {
            if semantic.think_router.in_think() {
                think_count = think_count.saturating_add(1);
                if think_count >= max_think_tokens {
                    let ep = ep_reset_after_abort(m);
                    emit_fail_closed_error(
                        stdout,
                        Some(id),
                        "think token budget exceeded (validation)",
                        "validation",
                        false,
                        &ep,
                    );
                    return;
                }
            } else {
                think_count = 0;
            }
        }

        if filter_stop || next == eos_tok || generated >= max_tokens {
            break;
        }

        let logits_result: Result<Vec<f32>, String> = (|| {
            let Some(EpState { gpus, inner }) = m.ep.as_mut() else {
                return Err("dense TP decode logits without EP state".to_string());
            };
            let Some(logits_tensor) = dense_tp_rank0_logits(inner) else {
                return Err("EP arch mismatch (expected dense Qwen TP)".to_string());
            };
            if let Err(e) = gpus.devices[0].bind_thread() {
                return Err(format!("dense TP decode logits bind_thread: {e:?}"));
            }
            let logits = gpus.devices[0]
                .download_f32(logits_tensor)
                .map_err(|e| format!("dense TP decode logits download: {e:?}"));
            // Rank 0's download synchronized rank 0; the drain synchronizes the
            // other ranks and surfaces executor errors for the enqueued epochs.
            let drained = dense_tp_mesh_drain_inner(gpus, inner)
                .map_err(|e| format!("dense TP decode mesh drain: {e}"));
            let waits = gpus
                .take_device_wait_errors()
                .map_err(|e| format!("dense TP decode: {e}"));
            let logits = logits?;
            drained?;
            waits?;
            Ok(logits)
        })();
        logits = match logits_result {
            Ok(logits) => logits,
            Err(message) => {
                dense_tp_fail_closed_error(m, stdout, id, &message, "validation", false);
                return;
            }
        };
    }

    // A stop sequence resolves ahead of length inside `finish`.
    let hit_length_cap = generated >= max_tokens;
    let (finish, _visible) = match semantic.finish(stdout, hit_length_cap) {
        Ok(pair) => pair,
        Err(err) => {
            dense_tp_fail_closed_error(
                m,
                stdout,
                id,
                &format!("dense TP semantic finish: {err}"),
                "validation",
                false,
            );
            return;
        }
    };
    let finish_reason = match finish.finish_reason {
        "length" => "length",
        "tool_calls" => "tool_calls",
        _ => "stop",
    };
    ep_emit_done(
        crate::ar::active_generation_route().unwrap_or(crate::ar::GenerationRoute::QwenAr),
        stdout,
        id,
        m,
        generated,
        prompt_n,
        prefill_ms,
        t_decode.elapsed().as_secs_f64() * 1000.0,
        finish_reason,
        &finish.wire_tool_calls,
    );
}

/// Reset MoE-EP sequential state on every rank before publishing one
/// fail-closed error. Same attested all-rank epilogue as the dense-TP path
/// (via the shared mesh reset, which owns `ep_reset_after_abort`), without
/// requiring a separate daemon GPU handle.
fn qwen35_moe_fail_closed_error(
    m: &mut LoadedModel,
    stdout: &mut std::io::Stdout,
    id: &str,
    message: &str,
    class: &str,
    retryable: bool,
) {
    let ep = crate::common::reset_mesh_request_state(m, None);
    emit_fail_closed_error(stdout, Some(id), message, class, retryable, &ep);
}

/// Qwen3.5-MoE sequential expert-parallel serving loop (tp=2|4).
///
/// Greedy/sampled AR via the canonical `qwen35::forward_ep` across the EP
/// ranks (per-token prefill replayed from position 0 every turn, exactly as
/// the ds4 EP server does); logits gathered on rank 0 and sampled host-side
/// with the request-resolved `EpSampling`. Qwen contract-v2 semantic
/// streaming matches the dense-TP server, so think/stop/EOS handling is
/// identical and only the forward + state types differ.
#[allow(clippy::too_many_arguments)]
pub fn ep_serve_qwen35_moe(
    m: &mut LoadedModel,
    stdout: &mut std::io::Stdout,
    id: &str,
    prompt_ids: &[u32],
    eos_tok: u32,
    max_tokens: usize,
    max_think_tokens: usize,
    stop: &[String],
    primed_think: bool,
    sampling: EpSampling,
    tools_enabled: bool,
) {
    let prompt_n = prompt_ids.len();
    let max_tokens = crate::common::fit_max_tokens(max_tokens, prompt_n, m.physical_cap);
    if prompt_n.saturating_add(max_tokens) > m.physical_cap {
        emit_active_attempt_error(
            stdout,
            Some(id),
            &format!(
                "prompt exceeds context capacity: prompt={prompt_n} + max_tokens={max_tokens} > capacity={}",
                m.physical_cap
            ),
            "context_length",
            false,
            false,
        );
        let _ = stdout.flush();
        return;
    }

    // This route replays the complete rendered conversation each request, so
    // no per-rank state is reusable across turns: reset DeltaNet + clear KV
    // on every rank (on its own device) before prefill. Any pre-request
    // reset failure is terminal via the attested EP epilogue below.
    let reset_error = {
        let mut error = None;
        if let Some(EpState { gpus, inner }) = m.ep.as_mut() {
            if let EpArch::Qwen35 {
                kv_caches,
                dn_states,
                ..
            } = inner
            {
                let rank_count = gpus.devices.len();
                if kv_caches.len() != rank_count || dn_states.len() != rank_count {
                    error = Some(format!(
                        "qwen35 MoE EP state rank mismatch: kv={} dn={} ranks={rank_count}",
                        kv_caches.len(),
                        dn_states.len()
                    ));
                } else {
                    for rank in 0..rank_count {
                        let gpu = &mut gpus.devices[rank];
                        if let Err(e) = gpu.bind_thread() {
                            error = Some(format!("qwen35 MoE EP bind_thread rank {rank}: {e:?}"));
                            break;
                        }
                        if let Err(e) = dn_states[rank].reset(gpu) {
                            error = Some(format!("qwen35 MoE EP state reset rank {rank}: {e:?}"));
                            break;
                        }
                        if let Err(e) = kv_caches[rank].clear_gpu(gpu) {
                            error = Some(format!("qwen35 MoE EP KV clear rank {rank}: {e:?}"));
                            break;
                        }
                        gpu.invalidate_graph_state();
                    }
                }
            }
        }
        error
    };
    if let Some(error) = reset_error {
        qwen35_moe_fail_closed_error(m, stdout, id, &error, "validation", false);
        let _ = stdout.flush();
        return;
    }
    m.seq_pos = 0;
    m.conversation_tokens.clear();
    // `primed_think` preserves Jinja enable_thinking semantics (render ended on
    // an open `<think>` primer). Tool requests fail closed before this route.
    crate::ar::emit_generation_start(
        crate::ar::active_generation_route().unwrap_or(crate::ar::GenerationRoute::QwenAr),
        stdout,
        id,
        primed_think,
    );

    if max_tokens > 0 && crate::engine::ep::admits(m, crate::ar::GenerationRoute::QwenAr, false) {
        return crate::engine::ep::run(
            m,
            stdout,
            id,
            prompt_ids,
            0,
            eos_tok,
            max_tokens,
            sampling,
            primed_think,
            Some((max_think_tokens, stop, tools_enabled)),
        );
    }

    let t_prefill = Instant::now();
    let mut aborted_in_prefill = false;
    // Batched EP prefill: windows of <= common prefill scratch max_batch.
    // Absolute start_pos is the chunk offset (request already reset KV/DN above).
    // Scratch source: load-owned prefill_pbs/prefill_partials when batch is
    // None; when batch is staged the loader drains those and sequential
    // fallthrough (daemon !ep_batch_eligible) reuses batch seed scratch via
    // sequential_prefill_scratch_mut. Missing/empty scratch fails closed
    // before GPU mutation. No token fallback.
    let mut off = 0usize;
    while off < prompt_n {
        if check_abort(id) {
            aborted_in_prefill = true;
            break;
        }
        let result = qwen35_moe_ep_prefill_window(m, prompt_ids, off);
        match result {
            Ok(end) => {
                off = end;
                crate::common::emit_prefill_progress(
                    stdout,
                    id,
                    Some(active_attempt_id()),
                    off,
                    prompt_n,
                );
            }
            Err(message) => {
                qwen35_moe_fail_closed_error(m, stdout, id, &message, "validation", false);
                let _ = stdout.flush();
                return;
            }
        }
    }
    if aborted_in_prefill || check_abort(id) {
        ep_emit_abort(
            crate::ar::active_generation_route().unwrap_or(crate::ar::GenerationRoute::QwenAr),
            stdout,
            id,
            m,
            0,
        );
        return;
    }
    // Bookkeeping matches the fully replayed prompt so decode commits extend
    // the same conversation/stream positions the single-GPU path would.
    if let Err(message) = seal_ep_dn_states(m, prompt_n) {
        qwen35_moe_fail_closed_error(m, stdout, id, &message, "validation", false);
        let _ = stdout.flush();
        return;
    }
    m.conversation_tokens.extend_from_slice(prompt_ids);
    m.seq_pos = prompt_n;
    let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
    let logits_result: Result<Vec<f32>, String> = (|| {
        let Some(EpState { gpus, inner }) = m.ep.as_mut() else {
            return Err("qwen35 MoE EP first-logits without EP state".to_string());
        };
        let EpArch::Qwen35 { scratches, .. } = inner else {
            return Err("EP arch mismatch (expected qwen35 MoE EP)".to_string());
        };
        if let Err(e) = gpus.devices[0].bind_thread() {
            return Err(format!("qwen35 MoE EP first-logits bind_thread: {e:?}"));
        }
        gpus.devices[0]
            .download_f32(&scratches[0].logits)
            .map_err(|e| format!("qwen35 MoE EP first-logits download: {e:?}"))
    })();
    let mut logits = match logits_result {
        Ok(logits) => logits,
        Err(message) => {
            qwen35_moe_fail_closed_error(m, stdout, id, &message, "validation", false);
            let _ = stdout.flush();
            return;
        }
    };

    let t_decode = Instant::now();
    let mut semantic =
        crate::ar::QwenArSemanticProducer::new_with_tool_protocol(id, primed_think, tools_enabled);
    let mut streamed_tokens: Vec<u32> = Vec::new();
    let mut bytes_fed_to_filter = 0usize;
    let mut generated = 0usize;
    let mut think_count = 0usize;
    // User stop sequences gate the answer channel before it is emitted.
    semantic.stop = hipfire_runtime::stop_sequence::StopMatcher::new(stop);
    while generated < max_tokens {
        if check_abort(id) {
            ep_emit_abort(
                crate::ar::active_generation_route().unwrap_or(crate::ar::GenerationRoute::QwenAr),
                stdout,
                id,
                m,
                generated,
            );
            return;
        }
        let next = qwen_ep_sample(&mut logits, &m.conversation_tokens[prompt_n..], &sampling);

        // KV write before any client-visible classify/emit (same contract as AR).
        let write_pos = m.seq_pos;
        let forward_result: Result<(), String> = qwen35_moe_ep_decode_forward(m, next, write_pos);
        if let Err(message) = forward_result {
            qwen35_moe_fail_closed_error(m, stdout, id, &message, "validation", false);
            return;
        }

        let prev_fed = bytes_fed_to_filter;
        let elapsed_ms = t_decode.elapsed().as_millis() as u64;
        let filter_stop = match semantic.commit_and_classify(
            stdout,
            next,
            || {
                let pos = crate::ar::qwen_ar_raw_commit_token(
                    &mut m.conversation_tokens,
                    &mut streamed_tokens,
                    &mut m.seq_pos,
                    next,
                    crate::ar::QwenArRawCommitDisposition::ClassifiedVisible,
                );
                let all_bytes = m.tokenizer.as_ref().unwrap().decode_bytes(&streamed_tokens);
                let new_bytes = all_bytes[prev_fed.min(all_bytes.len())..].to_vec();
                bytes_fed_to_filter = all_bytes.len();
                (pos, new_bytes)
            },
            |pos, out| {
                emit_committed_event(out, id, next, pos, elapsed_ms);
            },
        ) {
            Ok(stop) => stop,
            Err(err) => {
                qwen35_moe_fail_closed_error(
                    m,
                    stdout,
                    id,
                    &format!("qwen35 MoE EP semantic classify: {err}"),
                    "validation",
                    false,
                );
                return;
            }
        };
        generated += 1;

        // Conservative think-budget: count tokens while the router is inside a
        // think span. Exceeding a nonzero cap fails closed — no force-close
        // splice and no partial semantic done.
        if max_think_tokens > 0 {
            if semantic.think_router.in_think() {
                think_count = think_count.saturating_add(1);
                if think_count >= max_think_tokens {
                    let ep = ep_reset_after_abort(m);
                    emit_fail_closed_error(
                        stdout,
                        Some(id),
                        "think token budget exceeded (validation)",
                        "validation",
                        false,
                        &ep,
                    );
                    return;
                }
            } else {
                think_count = 0;
            }
        }

        if filter_stop || next == eos_tok || generated >= max_tokens {
            break;
        }

        let logits_result: Result<Vec<f32>, String> = (|| {
            let Some(EpState { gpus, inner }) = m.ep.as_mut() else {
                return Err("qwen35 MoE EP decode logits without EP state".to_string());
            };
            let EpArch::Qwen35 { scratches, .. } = inner else {
                return Err("EP arch mismatch (expected qwen35 MoE EP)".to_string());
            };
            if let Err(e) = gpus.devices[0].bind_thread() {
                return Err(format!("qwen35 MoE EP decode logits bind_thread: {e:?}"));
            }
            gpus.devices[0]
                .download_f32(&scratches[0].logits)
                .map_err(|e| format!("qwen35 MoE EP decode logits download: {e:?}"))
        })();
        logits = match logits_result {
            Ok(logits) => logits,
            Err(message) => {
                qwen35_moe_fail_closed_error(m, stdout, id, &message, "validation", false);
                return;
            }
        };
    }

    // A stop sequence resolves ahead of length inside `finish`.
    let hit_length_cap = generated >= max_tokens;
    let (finish, _visible) = match semantic.finish(stdout, hit_length_cap) {
        Ok(pair) => pair,
        Err(err) => {
            qwen35_moe_fail_closed_error(
                m,
                stdout,
                id,
                &format!("qwen35 MoE EP semantic finish: {err}"),
                "validation",
                false,
            );
            return;
        }
    };
    let finish_reason = match finish.finish_reason {
        "length" => "length",
        "tool_calls" => "tool_calls",
        _ => "stop",
    };
    ep_emit_done(
        crate::ar::active_generation_route().unwrap_or(crate::ar::GenerationRoute::QwenAr),
        stdout,
        id,
        m,
        generated,
        prompt_n,
        prefill_ms,
        t_decode.elapsed().as_secs_f64() * 1000.0,
        finish_reason,
        &finish.wire_tool_calls,
    );
}

pub fn ep_emit_done(
    route: crate::ar::GenerationRoute,
    stdout: &mut std::io::Stdout,
    id: &str,
    m: &mut LoadedModel,
    generated: usize,
    prompt_n: usize,
    prefill_ms: f64,
    decode_ms: f64,
    finish_reason: &str,
    tool_calls: &[hipfire_runtime::prompt_frame::ToolCall],
) {
    let decode_tok_s = if decode_ms > 0.0 {
        generated as f64 / (decode_ms / 1000.0)
    } else {
        0.0
    };
    let prefill_tok_s = if prefill_ms > 0.0 {
        prompt_n as f64 / (prefill_ms / 1000.0)
    } else {
        0.0
    };
    tracing::info!(
        request_id = id,
        generated_tokens = generated,
        prompt_tokens = prompt_n,
        prefill_ms,
        decode_ms,
        decode_tok_s,
        finish_reason,
        "expert-parallel generation completed"
    );
    eprintln!("[daemon] EP generate done: {generated} tok, {decode_tok_s:.1} tok/s");
    let mut pending_done = serde_json::json!({
        "type": "done",
        "id": id,
        "tokens": generated,
        "tok_s": (decode_tok_s * 10.0).round() / 10.0,
        "prefill_tokens": prompt_n,
        "prefill_ms": (prefill_ms * 10.0).round() / 10.0,
        "prefill_tok_s": (prefill_tok_s * 10.0).round() / 10.0,
        "decode_tok_s": (decode_tok_s * 10.0).round() / 10.0,
        "decode_ms": (decode_ms * 10.0).round() / 10.0,
        "ttft_ms": (prefill_ms * 10.0).round() / 10.0,
        "finish_reason": finish_reason,
        "attempt_id": active_attempt_id(),
    });
    if crate::engine::ep::admits(m, route, false) {
        pending_done["loop"] = "engine".into();
    }
    // Canonical calls ride the staged terminal, as on the single-GPU Qwen AR.
    hipfire_engine::emit::stage_terminal_tool_calls(&mut pending_done, finish_reason, tool_calls);
    match await_client_terminal_commit(stdout, id, &pending_done) {
        ClientTerminalDecision::Commit => {
            crate::ar::emit_generation_done_value(route, stdout, &pending_done);
        }
        ClientTerminalDecision::Abort => ep_emit_abort(route, stdout, id, m, generated),
    }
}

/// Full EP route-complete abort reset: per-rank bind + cursor reset + KV/DeltaNet
/// cache zero + graph invalidate, then device_synchronize on every rank.
/// `rolled_back` is true only when every bind/reset/clear and synchronize succeeds.
pub fn ep_reset_after_abort(m: &mut LoadedModel) -> RollbackEpilogue {
    let mut first_err: Option<String> = None;
    if let Some(ep) = m.ep.as_mut() {
        let EpState { gpus, inner } = ep;
        match inner {
            EpArch::Ds4 { state, .. } => {
                for (rank, s) in state.iter_mut().enumerate() {
                    let g = &mut gpus.devices[rank];
                    if let Err(e) = g.bind_thread() {
                        push_reset_err(&mut first_err, &format!("ep rank{rank} bind_thread"), e);
                    }
                    s.reset();
                    s.zero_decode_caches(g);
                    g.invalidate_graph_state();
                }
            }
            EpArch::Minimax { state, .. } => {
                for (rank, s) in state.iter_mut().enumerate() {
                    let g = &mut gpus.devices[rank];
                    if let Err(e) = g.bind_thread() {
                        push_reset_err(&mut first_err, &format!("ep rank{rank} bind_thread"), e);
                    }
                    s.reset();
                    g.invalidate_graph_state();
                }
            }
            EpArch::Qwen35 {
                kv_caches,
                dn_states,
                batch,
                ..
            } => {
                if let Some(batch) = batch.as_mut() {
                    if let Err(e) = batch.reset_all(gpus) {
                        push_reset_err(&mut first_err, "qwen35 ep batch reset_all", e);
                    }
                }
                // Sequential per-rank decode state: reset DeltaNet + clear KV
                // on each owning device so the next request replays from a
                // cold cursor (cancel/reuse correctness). Mirrors the dense-TP
                // arm with the MoE-EP field names.
                let rank_count = gpus.devices.len();
                if dn_states.len() != rank_count {
                    push_reset_err(
                        &mut first_err,
                        "qwen35 MoE EP DN state rank count",
                        format!("got {}, expected {rank_count}", dn_states.len()),
                    );
                }
                if kv_caches.len() != rank_count {
                    push_reset_err(
                        &mut first_err,
                        "qwen35 MoE EP KV cache rank count",
                        format!("got {}, expected {rank_count}", kv_caches.len()),
                    );
                }
                for rank in 0..rank_count {
                    let gpu = &mut gpus.devices[rank];
                    if let Err(e) = gpu.bind_thread() {
                        push_reset_err(
                            &mut first_err,
                            &format!("qwen35 MoE EP rank{rank} bind_thread"),
                            e,
                        );
                    }
                    if let Some(state) = dn_states.get_mut(rank) {
                        if let Err(e) = state.reset(gpu) {
                            push_reset_err(
                                &mut first_err,
                                &format!("qwen35 MoE EP rank{rank} state reset"),
                                e,
                            );
                        }
                    } else {
                        push_reset_err(
                            &mut first_err,
                            &format!("qwen35 MoE EP rank{rank} state"),
                            "missing",
                        );
                    }
                    if let Some(kv) = kv_caches.get_mut(rank) {
                        if let Err(e) = kv.clear_gpu(gpu) {
                            push_reset_err(
                                &mut first_err,
                                &format!("qwen35 MoE EP rank{rank} KV clear"),
                                e,
                            );
                        }
                    } else {
                        push_reset_err(
                            &mut first_err,
                            &format!("qwen35 MoE EP rank{rank} KV cache"),
                            "missing",
                        );
                    }
                    gpu.invalidate_graph_state();
                }
            }
            EpArch::Qwen35DenseTp {
                dn_states,
                kv_caches,
                ..
            } => {
                let rank_count = gpus.devices.len();
                if dn_states.len() != rank_count {
                    push_reset_err(
                        &mut first_err,
                        "dense qwen TP DN state rank count",
                        format!("got {}, expected {rank_count}", dn_states.len()),
                    );
                }
                if kv_caches.len() != rank_count {
                    push_reset_err(
                        &mut first_err,
                        "dense qwen TP KV cache rank count",
                        format!("got {}, expected {rank_count}", kv_caches.len()),
                    );
                }
                for rank in 0..rank_count {
                    let gpu = &mut gpus.devices[rank];
                    if let Err(e) = gpu.bind_thread() {
                        push_reset_err(
                            &mut first_err,
                            &format!("dense qwen TP rank{rank} bind_thread"),
                            e,
                        );
                    }
                    if let Some(state) = dn_states.get_mut(rank) {
                        if let Err(e) = state.reset(gpu) {
                            push_reset_err(
                                &mut first_err,
                                &format!("dense qwen TP rank{rank} state reset"),
                                e,
                            );
                        }
                    } else {
                        push_reset_err(
                            &mut first_err,
                            &format!("dense qwen TP rank{rank} state"),
                            "missing",
                        );
                    }
                    if let Some(kv) = kv_caches.get_mut(rank) {
                        if let Err(e) = kv.clear_gpu(gpu) {
                            push_reset_err(
                                &mut first_err,
                                &format!("dense qwen TP rank{rank} KV clear"),
                                e,
                            );
                        }
                    } else {
                        push_reset_err(
                            &mut first_err,
                            &format!("dense qwen TP rank{rank} KV cache"),
                            "missing",
                        );
                    }
                    gpu.invalidate_graph_state();
                }
            }
            EpArch::Qwen35MeshTp { ranks, pending, .. } => {
                // Retire every undrained epoch first.
                if let Err(e) = dense_tp_mesh_drain(gpus, pending) {
                    push_reset_err(&mut first_err, "dense qwen TP mesh pending drain", e);
                }
                let rank_count = gpus.devices.len();
                if ranks.len() != rank_count {
                    push_reset_err(
                        &mut first_err,
                        "dense qwen TP mesh rank count",
                        format!("got {}, expected {rank_count}", ranks.len()),
                    );
                }
                for (rank, state) in ranks.iter_mut().enumerate() {
                    let Some(gpu) = gpus.devices.get_mut(rank) else {
                        push_reset_err(
                            &mut first_err,
                            &format!("dense qwen TP mesh rank{rank} device"),
                            "missing",
                        );
                        continue;
                    };
                    if let Err(e) = gpu.bind_thread() {
                        push_reset_err(
                            &mut first_err,
                            &format!("dense qwen TP mesh rank{rank} bind_thread"),
                            e,
                        );
                    }
                    if let Err(e) = state.reset(gpu) {
                        push_reset_err(
                            &mut first_err,
                            &format!("dense qwen TP mesh rank{rank} state reset"),
                            e,
                        );
                    }
                    if let Err(e) = state.clear_kv(gpu) {
                        push_reset_err(
                            &mut first_err,
                            &format!("dense qwen TP mesh rank{rank} KV clear"),
                            e,
                        );
                    }
                    gpu.invalidate_graph_state();
                }
            }
        }
        for (rank, dev) in gpus.devices.iter_mut().enumerate() {
            if let Err(e) = dev.bind_thread() {
                push_reset_err(
                    &mut first_err,
                    &format!("ep rank{rank} sync bind_thread"),
                    e,
                );
            }
            if let Err(e) = dev.hip.device_synchronize() {
                push_reset_err(
                    &mut first_err,
                    &format!("ep rank{rank} device_synchronize"),
                    e,
                );
            }
        }
    }
    m.seq_pos = 0;
    m.conversation_tokens.clear();
    if first_err.is_none() {
        RollbackEpilogue {
            rolled_back: true,
            context: None,
        }
    } else {
        RollbackEpilogue {
            rolled_back: false,
            context: first_err.or_else(|| Some("EP abort reset could not be attested".into())),
        }
    }
}

/// Reset dense-TP state on every rank before publishing one fail-closed error.
/// The common dispatcher selects the EP all-rank epilogue without requiring a
/// separate daemon GPU handle.
fn dense_tp_fail_closed_error(
    m: &mut LoadedModel,
    stdout: &mut std::io::Stdout,
    id: &str,
    message: &str,
    class: &str,
    retryable: bool,
) {
    let ep = crate::common::reset_mesh_request_state(m, None);
    emit_fail_closed_error(stdout, Some(id), message, class, retryable, &ep);
}

/// EP cancel terminal: reset/sync first, then emit attempt-correlated
/// `aborted`+`done(aborted)` only when rollback is attested. Unattested →
/// one fail-closed error, no done.
pub fn ep_emit_abort(
    route: crate::ar::GenerationRoute,
    stdout: &mut std::io::Stdout,
    id: &str,
    m: &mut LoadedModel,
    completion_tokens: usize,
) {
    let epilogue = ep_reset_after_abort(m);
    if crate::engine::ep::admits(m, route, false) {
        crate::engine::emit_mesh_cancel(route, stdout, id, completion_tokens, &epilogue);
    } else {
        emit_cancel_after_rollback_for_route(route, stdout, id, completion_tokens, &epilogue);
    }
}

/// ds4 EP prefill + greedy decode.
pub fn ep_serve_ds4(
    m: &mut LoadedModel,
    stdout: &mut std::io::Stdout,
    id: &str,
    prompt_ids: &[u32],
    eos_tok: u32,
    max_tokens: usize,
    think_mode: ThinkMode,
    tools: Option<&[serde_json::Value]>,
    sampling: EpSampling,
) {
    use hipfire_arch_deepseek4::dsml::StreamEvent;
    use std::time::Instant;

    let prompt_n = prompt_ids.len();

    // O2b-2 capacity guard (ds4 EP): this path replays the full prompt from
    // position 0 every turn (no LCP reuse), so the absolute KV span is
    // prompt_n + max_tokens. The EP state KV was allocated
    // for `m.physical_cap` (== max_seq at load). Overrunning it drives
    // forward_ep past the KV buffer → corruption/panic (serve-wide crash).
    // Emit a clean error and return BEFORE prefill — mirror the qwen35 guard.
    // saturating_add: an adversarially huge max_tokens must not wrap usize and
    // slip under the cap.
    let max_tokens = crate::common::fit_max_tokens(max_tokens, prompt_n, m.physical_cap);
    if prompt_n.saturating_add(max_tokens) > m.physical_cap {
        emit_active_attempt_error(
            stdout,
            Some(id),
            &format!("prompt exceeds context capacity: prompt={} + max_tokens={} > capacity={} — reload model with a larger max_seq", prompt_n, max_tokens, m.physical_cap),
            "context_length",
            false,
            false
        );
        let _ = stdout.flush();
        return;
    }

    // ── Cross-conversation reset (FIX: ds4 EP turn-to-turn contamination) ──
    // ds4 EP replays the full prompt from position 0 every turn (no LCP reuse —
    // see the capacity-guard comment above), so a CONTINUING conversation
    // re-prefills its whole history straight from the prompt; nothing in the EP
    // state is reusable across turns, so we reset unconditionally here. This is
    // the EP analogue of the single-GPU cache-miss reset in generate_deepseek4:
    // `reset()` alone only rewinds n_tokens — the position-indexed decode caches
    // (SWA ring, compressed/full KV, indexer scratch) retain the PRIOR turn's
    // residue and bleed into the next conversation (observed: turn 2 echoing
    // turn 1's answer) unless explicitly zeroed. Do it per rank on its own
    // device. Without this, ep_serve_ds4 only ever reset on abort (and even that
    // path, ep_reset_after_abort, omitted zero_decode_caches).
    if let Some(ep) = m.ep.as_mut() {
        let EpState { gpus, inner } = ep;
        if let EpArch::Ds4 { state, .. } = inner {
            for (rank, s) in state.iter_mut().enumerate() {
                let g = &mut gpus.devices[rank];
                let _ = g.bind_thread();
                s.reset();
                s.zero_decode_caches(g);
                g.invalidate_graph_state();
            }
        }
    }
    m.seq_pos = 0;
    m.conversation_tokens.clear();

    let mut parser = match think_mode {
        ThinkMode::Low | ThinkMode::High | ThinkMode::Max => {
            deepseek4::dsml::StreamParser::new_in_think()
        }
        ThinkMode::NonThink => deepseek4::dsml::StreamParser::new(),
    };
    let tool_schemas: Vec<deepseek4::grammar::ToolSchema> = tools
        .map(|arr| {
            arr.iter()
                .map(|t| {
                    let func = t.get("function").unwrap_or(t);
                    let name = func
                        .get("name")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    let parameters = func.get("parameters");
                    let params: Vec<String> = parameters
                        .and_then(|p| p.get("properties"))
                        .and_then(|p| p.as_object())
                        .map(|m| m.keys().cloned().collect())
                        .unwrap_or_default();
                    let required: Vec<String> = parameters
                        .and_then(|p| p.get("required"))
                        .and_then(|r| r.as_array())
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|v| v.as_str().map(String::from))
                                .collect()
                        })
                        .unwrap_or_default();
                    deepseek4::grammar::ToolSchema {
                        name,
                        params,
                        required,
                    }
                })
                .filter(|s: &deepseek4::grammar::ToolSchema| !s.name.is_empty())
                .collect()
        })
        .unwrap_or_default();
    let grammar_active = !tool_schemas.is_empty();
    let mut matcher = deepseek4::grammar::Matcher::new(tool_schemas);
    let decoded_vocab_arc: Option<std::sync::Arc<Vec<String>>> = if grammar_active {
        if m.decoded_vocab.is_none() {
            let tokenizer = m.tokenizer.as_ref().unwrap();
            let n = tokenizer.vocab_size();
            let v: Vec<String> = (0..n).map(|id| tokenizer.decode(&[id as u32])).collect();
            m.decoded_vocab = Some(std::sync::Arc::new(v));
        }
        m.decoded_vocab.clone()
    } else {
        None
    };
    let empty_vocab: Vec<String> = Vec::new();
    let decoded_vocab: &[String] = decoded_vocab_arc
        .as_deref()
        .map(|v| v.as_slice())
        .unwrap_or(&empty_vocab);
    let mut grammar_mask: Vec<bool> = vec![true; decoded_vocab.len()];
    if max_tokens > 0
        && crate::engine::ep::admits(m, crate::ar::GenerationRoute::Deepseek4Ep, false)
    {
        return ep_serve_ds4_engine(
            m,
            stdout,
            id,
            prompt_ids,
            eos_tok,
            max_tokens,
            think_mode,
            parser,
            matcher,
            grammar_active,
            decoded_vocab,
            grammar_mask,
            sampling,
        );
    }

    let mut emit_text_buf = String::new();
    let mut emit_tool_calls_buf: Vec<hipfire_runtime::prompt_frame::ToolCall> = Vec::new();
    let mut dsml_malformed: Option<String> = None;
    // ToolCalls stay buffered turn-wide; only Token/Reasoning go live on the wire.
    let mut absorb_event = |ev: &StreamEvent| {
        ds4_absorb_stream_event(
            ev,
            &mut emit_text_buf,
            &mut emit_tool_calls_buf,
            &mut dsml_malformed,
        );
    };

    // The HTTP stream contract rejects any token before `gen_start`.  EP has
    // a bespoke decode loop, so unlike the single-device AR/spec paths it does
    // not inherit their emitter-side latch.  Open it after all early request
    // validation but before prefill/decode can produce a client event.
    crate::ar::emit_generation_start(
        crate::ar::GenerationRoute::Deepseek4Ep,
        stdout,
        id,
        !matches!(think_mode, ThinkMode::NonThink),
    );

    let t_prefill = Instant::now();
    // FIX #1 (ep-prefill-abort): the shared prefill checks the cancel signal at
    // the top of every prefill iteration (and once before a batched prefill),
    // not just after it; `aborted_in_prefill` is consumed by the post-prefill
    // abort guard below once the `gpus`/`state` borrow is dropped.
    let aborted_in_prefill = match ds4_ep_prefill(m, prompt_ids, || check_abort(id)) {
        Ok(aborted) => aborted,
        Err(message) => {
            crate::ar::emit_generation_error(
                crate::ar::GenerationRoute::Deepseek4Ep,
                stdout,
                Some(id),
                &message,
                "validation",
                false,
                false,
            );
            let _ = stdout.flush();
            return;
        }
    };
    // FIX #1 / FIX #3 (ep-no-abort): a client cancel during the (potentially
    // long) prefill should stop here instead of running the whole decode loop.
    // `aborted_in_prefill` is set when check_abort fired mid-loop (it already
    // consumed the signal, so we don't re-call check_abort); the post-loop
    // check_abort catches a cancel that arrived after the final iteration.
    // Mirror the single-GPU paths: emit aborted+done and reset every rank's KV
    // cursor.
    if aborted_in_prefill || check_abort(id) {
        ep_emit_abort(crate::ar::GenerationRoute::Deepseek4Ep, stdout, id, m, 0);
        return;
    }
    let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
    let mut logits = {
        let EpState { gpus, inner } = m.ep.as_mut().unwrap();
        let EpArch::Ds4 { state, .. } = inner else {
            crate::ar::emit_generation_error(
                crate::ar::GenerationRoute::Deepseek4Ep,
                stdout,
                Some(id),
                "EP arch mismatch (expected ds4)",
                "validation",
                false,
                false,
            );
            let _ = stdout.flush();
            return;
        };
        let _ = gpus.devices[0].bind_thread();
        match state[0].logits.as_ref() {
            // FIX #4 (ep-download-swallow): on a download failure, emit a JSON
            // error and STOP — never `unwrap_or_default()` into an all-zero
            // logits vec (argmax → token 0, an undetectable corruption).
            Some(l) => match gpus.devices[0].download_f32(l) {
                Ok(v) => v,
                Err(e) => {
                    crate::ar::emit_generation_error(
                        crate::ar::GenerationRoute::Deepseek4Ep,
                        stdout,
                        Some(id),
                        &format!(
                            "EP first-logits download failed: {}",
                            format!("{e:?}").replace('"', "'")
                        ),
                        "validation",
                        false,
                        false,
                    );
                    let _ = stdout.flush();
                    return;
                }
            },
            None => {
                crate::ar::emit_generation_error(
                    crate::ar::GenerationRoute::Deepseek4Ep,
                    stdout,
                    Some(id),
                    "EP logits unset after prefill",
                    "validation",
                    false,
                    false,
                );
                let _ = stdout.flush();
                return;
            }
        }
    };

    let t_decode = Instant::now();
    let mut generated = 0usize;
    let mut pos = prompt_n;
    let mut text_stream = TokenTextStream::new();
    let mut local_emitted_ids: Vec<u32> = Vec::new();
    while generated < max_tokens {
        // FIX #3 (ep-no-abort): client cancel mid-decode → emit aborted+done,
        // reset EP cursors, stop. Without this a Pi/CLI cancel leaves the EP
        // decode loop running for the full max_tokens of wasted multi-GPU work.
        if check_abort(id) {
            ep_emit_abort(
                crate::ar::GenerationRoute::Deepseek4Ep,
                stdout,
                id,
                m,
                generated,
            );
            return;
        }
        if grammar_active && !matcher.is_free() {
            matcher.token_mask(decoded_vocab, &mut grammar_mask);
            deepseek4::grammar::Matcher::apply_mask_to_logits(&grammar_mask, &mut logits);
        }
        // Host-side sampler over the downloaded f32 logits (temp → top_k →
        // top_p → min_p → seeded draw, temp<=1e-6 = argmax). RNG seeded once
        // per request via reset_cpu_sampler_rng(request_seed) in generate().
        let next = hipfire_runtime::llama::sample_full_dist(
            &logits,
            sampling.temp,
            sampling.top_p,
            sampling.top_k,
            sampling.min_p,
        );
        if next == eos_tok {
            break;
        }
        let piece = text_stream.push(m.tokenizer.as_ref().unwrap(), next);
        for ev in parser.feed(&piece) {
            absorb_event(&ev);
            emit_stream_event(stdout, id, ev);
        }
        emit_committed_event(
            stdout,
            id,
            next,
            generated,
            t_decode.elapsed().as_millis() as u64,
        );
        let _ = stdout.flush();
        if grammar_active {
            // Grammar masks come from per-token decoded text; advance on the same.
            matcher.advance(&m.tokenizer.as_ref().unwrap().decode(&[next]));
        }
        local_emitted_ids.push(next);
        generated += 1;
        let EpState { gpus, inner } = m.ep.as_mut().unwrap();
        let EpArch::Ds4 {
            config,
            weights,
            state,
            partials,
            ..
        } = inner
        else {
            break;
        };
        if let Err(e) =
            deepseek4::forward::forward_ep(gpus, weights, config, state, partials, next, pos as u32)
        {
            crate::ar::emit_generation_error(
                crate::ar::GenerationRoute::Deepseek4Ep,
                stdout,
                Some(id),
                &format!("forward_ep decode: {}", format!("{e}").replace('"', "'")),
                "validation",
                false,
                false,
            );
            return;
        }
        pos += 1;
        let _ = gpus.devices[0].bind_thread();
        // FIX #4 (ep-download-swallow): explicit error handling on the per-token
        // logits download — emit a JSON error and stop, never feed a zeroed
        // (token-0) logits vec.
        logits = match state[0].logits.as_ref() {
            Some(l) => match gpus.devices[0].download_f32(l) {
                Ok(v) => v,
                Err(e) => {
                    crate::ar::emit_generation_error(
                        crate::ar::GenerationRoute::Deepseek4Ep,
                        stdout,
                        Some(id),
                        &format!(
                            "EP decode logits download failed: {}",
                            format!("{e:?}").replace('"', "'")
                        ),
                        "validation",
                        false,
                        false,
                    );
                    let _ = stdout.flush();
                    return;
                }
            },
            None => break,
        };
    }
    for ev in parser
        .feed(&text_stream.flush())
        .into_iter()
        .chain(parser.finish())
    {
        absorb_event(&ev);
        emit_stream_event(stdout, id, ev);
    }
    let _ = stdout.flush();
    drop(absorb_event);

    ds4_ep_finish(
        m,
        stdout,
        id,
        prompt_n,
        generated,
        max_tokens,
        prefill_ms,
        t_decode.elapsed().as_secs_f64() * 1000.0,
        emit_text_buf,
        emit_tool_calls_buf,
        dsml_malformed,
        local_emitted_ids,
    );
}

/// DeepSeek4 EP engine loop. Keep the legacy body as the fallback for auto and
/// legacy selection, and share its grammar, DSML terminal, and cache rules.
#[allow(clippy::too_many_arguments)]
fn ep_serve_ds4_engine(
    m: &mut LoadedModel,
    stdout: &mut std::io::Stdout,
    id: &str,
    prompt_ids: &[u32],
    eos_tok: u32,
    max_tokens: usize,
    think_mode: ThinkMode,
    mut parser: deepseek4::dsml::StreamParser,
    mut matcher: deepseek4::grammar::Matcher,
    grammar_active: bool,
    decoded_vocab: &[String],
    mut grammar_mask: Vec<bool>,
    sampling: EpSampling,
) {
    use crate::engine::{Next, RequestRun, Verdict, Work};
    use std::time::Instant;

    let prompt_n = prompt_ids.len();
    let route = crate::ar::GenerationRoute::Deepseek4Ep;
    crate::ar::emit_generation_start(
        route,
        stdout,
        id,
        !matches!(think_mode, ThinkMode::NonThink),
    );
    let mut request = RequestRun::new_ep(prompt_n, 0, max_tokens, &sampling);
    let fail = |out: &mut std::io::Stdout, model: &mut LoadedModel, message: &str| {
        let rollback = ep_reset_after_abort(model);
        crate::common::emit_fail_closed_error(
            out,
            Some(id),
            message,
            "validation",
            false,
            &rollback,
        );
        let _ = out.flush();
    };

    if prompt_n == 0 || !matches!(request.next_work(), Work::Prefill { .. }) {
        fail(stdout, m, "EP logits unset after prefill");
        return;
    }
    let t_prefill = Instant::now();
    let aborted_in_prefill = match ds4_ep_prefill(m, prompt_ids, || check_abort(id)) {
        Ok(aborted) => aborted,
        Err(message) => {
            fail(stdout, m, &message);
            return;
        }
    };
    if aborted_in_prefill || check_abort(id) {
        ep_emit_abort(route, stdout, id, m, 0);
        return;
    }
    let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
    let mut logits = match ds4_ep_engine_logits(m, "EP first-logits download failed") {
        Ok(logits) => logits,
        Err(message) => {
            fail(stdout, m, &message);
            return;
        }
    };
    if grammar_active && !matcher.is_free() {
        matcher.token_mask(decoded_vocab, &mut grammar_mask);
        deepseek4::grammar::Matcher::apply_mask_to_logits(&grammar_mask, &mut logits);
    }
    let t_decode = Instant::now();
    if let Err(message) = request.apply_prefill(prompt_n, Some(logits), &[]) {
        fail(stdout, m, &message);
        return;
    }

    let mut pos = prompt_n;
    let mut text_stream = TokenTextStream::new();
    let mut local_emitted_ids = Vec::new();
    let mut emit_text_buf = String::new();
    let mut emit_tool_calls_buf = Vec::new();
    let mut dsml_malformed = None;
    let exit = crate::engine::drive_steps(
        &mut request,
        m,
        |_| check_abort(id),
        |request, m| {
            let Work::Decode { token: Some(token) } = request.next_work() else {
                return Err("DeepSeek4 EP engine request has no sampled token".into());
            };
            if token == eos_tok {
                request.apply_decode(Next::Device, Verdict::Eos, &[], &[]);
                return Ok(());
            }

            let piece = text_stream.push(m.tokenizer.as_ref().unwrap(), token);
            for event in parser.feed(&piece) {
                ds4_absorb_stream_event(
                    &event,
                    &mut emit_text_buf,
                    &mut emit_tool_calls_buf,
                    &mut dsml_malformed,
                );
                emit_stream_event(stdout, id, event);
            }
            emit_committed_event(
                stdout,
                id,
                token,
                request.generated(),
                t_decode.elapsed().as_millis() as u64,
            );
            let _ = stdout.flush();
            if grammar_active {
                matcher.advance(&m.tokenizer.as_ref().unwrap().decode(&[token]));
            }
            local_emitted_ids.push(token);
            ds4_ep_engine_forward(m, token, pos)?;
            pos += 1;

            let next = if request.remaining() > 1 {
                let mut row = ds4_ep_engine_logits(m, "EP decode logits download failed")?;
                if grammar_active && !matcher.is_free() {
                    matcher.token_mask(decoded_vocab, &mut grammar_mask);
                    deepseek4::grammar::Matcher::apply_mask_to_logits(&grammar_mask, &mut row);
                }
                Next::Logits(row)
            } else {
                Next::Device
            };
            request.apply_decode(next, Verdict::Continue, &[], &[]);
            Ok(())
        },
    );
    match exit {
        crate::engine::Exit::Aborted => {
            return ep_emit_abort(route, stdout, id, m, request.generated())
        }
        crate::engine::Exit::Failed(message) => return fail(stdout, m, &message),
        crate::engine::Exit::Finished(_) => {}
    }

    for event in parser
        .feed(&text_stream.flush())
        .into_iter()
        .chain(parser.finish())
    {
        ds4_absorb_stream_event(
            &event,
            &mut emit_text_buf,
            &mut emit_tool_calls_buf,
            &mut dsml_malformed,
        );
        emit_stream_event(stdout, id, event);
    }
    let _ = stdout.flush();

    ds4_ep_finish(
        m,
        stdout,
        id,
        prompt_n,
        request.generated(),
        max_tokens,
        prefill_ms,
        t_decode.elapsed().as_secs_f64() * 1000.0,
        emit_text_buf,
        emit_tool_calls_buf,
        dsml_malformed,
        local_emitted_ids,
    );
}

fn ds4_ep_engine_logits(m: &mut LoadedModel, phase: &str) -> Result<Vec<f32>, String> {
    let Some(EpState { gpus, inner }) = m.ep.as_mut() else {
        return Err("EP arch mismatch (expected ds4)".into());
    };
    let EpArch::Ds4 { state, .. } = inner else {
        return Err("EP arch mismatch (expected ds4)".into());
    };
    let Some(gpu) = gpus.devices.first_mut() else {
        return Err("EP rank 0 device missing".into());
    };
    gpu.bind_thread()
        .map_err(|e| format!("EP rank 0 bind_thread: {e:?}"))?;
    let Some(row) = state.first().and_then(|state| state.logits.as_ref()) else {
        return Err("EP logits unset after forward".into());
    };
    gpu.download_f32(row)
        .map_err(|e| format!("{phase}: {}", format!("{e:?}").replace('"', "'")))
}

fn ds4_ep_engine_forward(m: &mut LoadedModel, token: u32, pos: usize) -> Result<(), String> {
    let Some(EpState { gpus, inner }) = m.ep.as_mut() else {
        return Err("EP arch mismatch (expected ds4)".into());
    };
    let EpArch::Ds4 {
        config,
        weights,
        state,
        partials,
        ..
    } = inner
    else {
        return Err("EP arch mismatch (expected ds4)".into());
    };
    deepseek4::forward::forward_ep(gpus, weights, config, state, partials, token, pos as u32)
        .map_err(|e| format!("forward_ep decode: {}", format!("{e}").replace('"', "'")))
}

#[allow(clippy::too_many_arguments)]
fn ds4_ep_finish(
    m: &mut LoadedModel,
    stdout: &mut std::io::Stdout,
    id: &str,
    prompt_n: usize,
    generated: usize,
    max_tokens: usize,
    prefill_ms: f64,
    decode_ms: f64,
    emit_text_buf: String,
    emit_tool_calls_buf: Vec<hipfire_runtime::prompt_frame::ToolCall>,
    dsml_malformed: Option<String>,
    local_emitted_ids: Vec<u32>,
) {
    let terminal =
        ds4_ar_ep_finish_route(dsml_malformed, emit_tool_calls_buf, generated >= max_tokens);
    let (finish_reason, wire_tool_calls, store_cache) = match &terminal {
        Ds4ArEpRouteTerminal::Malformed(action) => {
            emit_ds4_malformed_action(stdout, id, action);
            return;
        }
        Ds4ArEpRouteTerminal::Safe {
            finish_reason,
            wire_tool_calls,
            store_cache,
        } => (*finish_reason, wire_tool_calls.clone(), *store_cache),
    };
    let decode_tok_s = if decode_ms > 0.0 {
        generated as f64 / (decode_ms / 1000.0)
    } else {
        0.0
    };
    let prefill_tok_s = if prefill_ms > 0.0 {
        prompt_n as f64 / (prefill_ms / 1000.0)
    } else {
        0.0
    };
    eprintln!("[daemon] EP generate done: {generated} tok, {decode_tok_s:.1} tok/s");
    let mut pending_done = serde_json::json!({
        "type": "done",
        "id": id,
        "tokens": generated,
        "tok_s": decode_tok_s,
        "prefill_tokens": prompt_n,
        "prefill_ms": prefill_ms,
        "prefill_tok_s": prefill_tok_s,
        "decode_tok_s": decode_tok_s,
        "decode_ms": (decode_ms * 10.0).round() / 10.0,
        "ttft_ms": prefill_ms,
        "finish_reason": finish_reason,
        "attempt_id": active_attempt_id(),
    });
    stage_terminal_tool_calls(&mut pending_done, finish_reason, &wire_tool_calls);
    let route = crate::ar::GenerationRoute::Deepseek4Ep;
    if max_tokens > 0 && crate::engine::ep::admits(m, route, false) {
        pending_done["loop"] = "engine".into();
    }
    let decision = await_client_terminal_commit(stdout, id, &pending_done);
    let effects = decision.commit_effects(finish_reason == "tool_calls", store_cache);
    if !effects.emit_done {
        ep_emit_abort(route, stdout, id, m, generated);
        return;
    }
    let mut action = ds4_ar_ep_cache_action(&terminal, &emit_text_buf);
    if !effects.store_cache {
        action.store = false;
    }
    if action.store && generated > 0 {
        if hipfire_config::developer_var("HIPFIRE_DEEPSEEK4_CACHE_TRACE")
            .ok()
            .as_deref()
            == Some("1")
        {
            eprintln!(
                "[asst-cache store] content.len={} tool_calls={} tokens={}",
                emit_text_buf.len(),
                wire_tool_calls.len(),
                local_emitted_ids.len(),
            );
        }
        let _ = apply_turn_cache_action(
            |fp, seq| {
                if hipfire_config::developer_var("HIPFIRE_DEEPSEEK4_CACHE_TRACE")
                    .ok()
                    .as_deref()
                    == Some("1")
                {
                    eprintln!("[asst-cache store] fp={fp:#018x} tokens={}", seq.len());
                }
                m.asst_turn_cache.insert(
                    fp,
                    hipfire_runtime::prompt_frame::CachedAssistantTurn {
                        reasoning: None,
                        tools: Vec::new(),
                        content: Some(hipfire_runtime::prompt_frame::CachedAssistantBody {
                            token_ids: seq,
                            text: String::new(),
                        }),
                    },
                );
            },
            &action,
            local_emitted_ids,
        );
    }
    crate::ar::emit_generation_done_value(route, stdout, &pending_done);
    let _ = stdout.flush();
}

/// MiniMax-M2 EP prefill + greedy decode (mirror of ep_serve_ds4, MiniMax types).
/// Carries the single-GPU prefix cache to EP: an LCP over the shared
/// `conversation_tokens` rewinds every rank's KV cursor to the common prefix
/// and re-prefills only the divergent suffix (interleaved-thinking partial
/// reuse — see generate_minimax for the full rationale). `primed_think`
/// re-emits the MiniMax `<think>\n` opener display-only for a well-formed turn.
#[allow(clippy::too_many_arguments)]
pub fn ep_serve_minimax(
    m: &mut LoadedModel,
    stdout: &mut std::io::Stdout,
    id: &str,
    prompt_ids: &[u32],
    eos_tok: u32,
    max_tokens: usize,
    primed_think: bool,
    sampling: EpSampling,
) {
    use std::time::Instant;
    let prompt_n = prompt_ids.len();
    crate::ar::emit_generation_start(
        crate::ar::GenerationRoute::MiniMaxEp,
        stdout,
        id,
        primed_think,
    );

    // O2b-2 capacity guard (minimax EP): even with LCP reuse the KV ends up
    // holding [0, prompt_n) after prefill, then decode appends max_tokens, so
    // the absolute span is prompt_n + max_tokens. The EP state KV was allocated
    // for `m.physical_cap` (== max_seq at load); overrunning it writes past the
    // per-rank KV buffer → corruption/panic (serve-wide crash). Emit a clean
    // error and return BEFORE any state mutation — mirror the qwen35 guard.
    // saturating_add: an adversarially huge max_tokens must not wrap usize and
    // slip under the cap.
    let max_tokens = crate::common::fit_max_tokens(max_tokens, prompt_n, m.physical_cap);
    if prompt_n.saturating_add(max_tokens) > m.physical_cap {
        crate::ar::emit_generation_error(
            crate::ar::GenerationRoute::MiniMaxEp,
            stdout,
            Some(id),
            &format!(
                "prompt exceeds context capacity: prompt={} + max_tokens={} > capacity={} — reload model with a larger max_seq",
                prompt_n, max_tokens, m.physical_cap
            ),
            "context_length",
            false,
            false,
        );
        let _ = stdout.flush();
        return;
    }

    // ── LCP partial reuse. The per-rank KV holds [0, prior_total) from last
    // turn; `conversation_tokens` mirrors it. Rewind n_tokens to the common
    // prefix and re-prefill the (reasoning-free, shorter) suffix; MiniMax is
    // standard attention so KV ≥ lcp is overwritten and the stale tail is
    // never attended. lcp == 0 ⇒ cold prefill. ──
    let prefill_from: usize = {
        let prior_len = m.conversation_tokens.len();
        let max_match = prior_len.min(prompt_n);
        let mut lcp = 0usize;
        while lcp < max_match && m.conversation_tokens[lcp] == prompt_ids[lcp] {
            lcp += 1;
        }
        let cache_hit = lcp > 0 && lcp < prompt_n;
        if hipfire_config::developer_var("HIPFIRE_QWEN_CACHE_TRACE")
            .ok()
            .as_deref()
            == Some("1")
        {
            eprintln!(
                "[minimax-ep-cache] prior_len={} rendered_len={} lcp={} hit={} partial={}",
                prior_len,
                prompt_n,
                lcp,
                cache_hit,
                cache_hit && lcp < prior_len,
            );
        }
        if cache_hit {
            m.conversation_tokens.truncate(lcp);
            lcp
        } else {
            m.conversation_tokens.clear();
            0
        }
    };
    // Rewind every rank's KV cursor to the reuse point.
    {
        let EpState { inner, .. } = m.ep.as_mut().unwrap();
        if let EpArch::Minimax { state, .. } = inner {
            for s in state.iter_mut() {
                s.n_tokens = prefill_from;
            }
        }
    }

    if max_tokens > 0 && crate::engine::ep::admits(m, crate::ar::GenerationRoute::MiniMaxEp, false)
    {
        return crate::engine::ep::run(
            m,
            stdout,
            id,
            prompt_ids,
            prefill_from,
            eos_tok,
            max_tokens,
            sampling,
            primed_think,
            None,
        );
    }

    // ── Prefill the suffix [prefill_from, prompt_n) across ranks. ──
    let t_prefill = Instant::now();
    // FIX #1 (ep-prefill-abort): set when check_abort fires inside the prefill
    // loop. Declared outside the borrow scope so the abort guard below can read
    // it after the `gpus`/`state` borrow is dropped.
    let mut aborted_in_prefill = false;
    // Track how many suffix tokens were actually prefilled so that, on a
    // mid-prefill abort, we don't mirror un-prefilled tokens into
    // `conversation_tokens` (which would desync the cache from KV state).
    let mut prefilled_n = 0usize;
    {
        let EpState { gpus, inner } = m.ep.as_mut().unwrap();
        let EpArch::Minimax {
            config,
            weights,
            state,
            partials,
        } = inner
        else {
            crate::ar::emit_generation_error(
                crate::ar::GenerationRoute::MiniMaxEp,
                stdout,
                Some(id),
                "EP arch mismatch (expected minimax)",
                "validation",
                false,
                false,
            );
            let _ = stdout.flush();
            return;
        };
        for (i, &t) in prompt_ids[prefill_from..].iter().enumerate() {
            // FIX #1 (ep-prefill-abort): honor a client cancel at the TOP of
            // every prefill iteration, not just after the loop. Without this a
            // long prompt runs the full multi-GPU prefill before the post-loop
            // check fires. check_abort consumes the signal, so record it in a
            // flag and break; the borrow on `m.ep` is dropped before we call
            // ep_emit_abort below.
            if check_abort(id) {
                aborted_in_prefill = true;
                break;
            }
            let pos = (prefill_from + i) as u32;
            if let Err(e) =
                minimax::forward::forward_ep(gpus, weights, config, state, partials, t, pos)
            {
                crate::ar::emit_generation_error(
                    crate::ar::GenerationRoute::MiniMaxEp,
                    stdout,
                    Some(id),
                    &format!("forward_ep prefill: {}", format!("{e}").replace('"', "'")),
                    "validation",
                    false,
                    false,
                );
                let _ = stdout.flush();
                return;
            }
            prefilled_n = i + 1;
        }
    }
    // Mirror only the actually-prefilled suffix into conversation_tokens (the
    // prefix is kept). On a mid-prefill abort, ep_emit_abort resets every
    // rank's KV cursor, so leaving conversation_tokens at the prefix keeps the
    // cache consistent with KV state.
    for &t in &prompt_ids[prefill_from..prefill_from + prefilled_n] {
        m.conversation_tokens.push(t);
    }
    let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
    // FIX #1 / FIX #3 (ep-no-abort): client cancel during prefill → stop
    // cleanly. `aborted_in_prefill` already consumed the signal mid-loop; the
    // post-loop check_abort catches a cancel that arrived after the last token.
    if aborted_in_prefill || check_abort(id) {
        ep_emit_abort(crate::ar::GenerationRoute::MiniMaxEp, stdout, id, m, 0);
        return;
    }

    // MiniMax primes the assistant with `<think>\n`; re-emit display-only so the
    // assistant message is a well-formed think block (parity with single-GPU).
    if primed_think {
        let _ = writeln!(
            stdout,
            "{}",
            serde_json::json!({"type":"token","id":id,"text":"<think>\n", "attempt_id": active_attempt_id()})
        );
        let _ = stdout.flush();
    }

    let mut logits = {
        let EpState { gpus, inner } = m.ep.as_mut().unwrap();
        let EpArch::Minimax { state, .. } = inner else {
            crate::ar::emit_generation_error(
                crate::ar::GenerationRoute::MiniMaxEp,
                stdout,
                Some(id),
                "EP arch mismatch (expected minimax)",
                "validation",
                false,
                false,
            );
            return;
        };
        let _ = gpus.devices[0].bind_thread();
        // FIX #4 (ep-download-swallow): explicit error handling — never feed a
        // zeroed (token-0) logits vec on a download failure.
        match gpus.devices[0].download_f32(&state[0].logits) {
            Ok(v) => v,
            Err(e) => {
                crate::ar::emit_generation_error(
                    crate::ar::GenerationRoute::MiniMaxEp,
                    stdout,
                    Some(id),
                    &format!(
                        "EP first-logits download failed: {}",
                        format!("{e:?}").replace('"', "'")
                    ),
                    "validation",
                    false,
                    false,
                );
                let _ = stdout.flush();
                return;
            }
        }
    };
    let t_decode = Instant::now();
    let mut generated = 0usize;
    let mut pos = prompt_n;
    let mut text_stream = TokenTextStream::new();
    let mut natural_stop = false;
    while generated < max_tokens {
        // FIX #3 (ep-no-abort): client cancel mid-decode → emit aborted+done,
        // reset EP cursors, stop.
        if check_abort(id) {
            ep_emit_abort(
                crate::ar::GenerationRoute::MiniMaxEp,
                stdout,
                id,
                m,
                generated,
            );
            return;
        }
        // Host-side sampler over downloaded f32 logits (temp → top_k → top_p →
        // min_p → seeded draw, temp<=1e-6 = argmax). MiniMax's card carries
        // top_k=40, threaded here via sampling.top_k. RNG seeded per request in
        // generate() (reset_cpu_sampler_rng).
        let next = hipfire_runtime::llama::sample_full_dist(
            &logits,
            sampling.temp,
            sampling.top_p,
            sampling.top_k,
            sampling.min_p,
        );
        if next == eos_tok {
            natural_stop = true;
            break;
        }
        let piece = text_stream.push(m.tokenizer.as_ref().unwrap(), next);
        generated += 1;
        m.conversation_tokens.push(next);
        emit_committed_event(
            stdout,
            id,
            next,
            generated - 1,
            t_decode.elapsed().as_millis() as u64,
        );
        ep_emit_token(stdout, id, &piece);
        let EpState { gpus, inner } = m.ep.as_mut().unwrap();
        let EpArch::Minimax {
            config,
            weights,
            state,
            partials,
        } = inner
        else {
            break;
        };
        if let Err(e) =
            minimax::forward::forward_ep(gpus, weights, config, state, partials, next, pos as u32)
        {
            crate::ar::emit_generation_error(
                crate::ar::GenerationRoute::MiniMaxEp,
                stdout,
                Some(id),
                &format!("forward_ep decode: {}", format!("{e}").replace('"', "'")),
                "validation",
                false,
                false,
            );
            return;
        }
        pos += 1;
        let _ = gpus.devices[0].bind_thread();
        // FIX #4 (ep-download-swallow): explicit error handling on the per-token
        // download — emit a JSON error and stop, never feed a zeroed (token-0)
        // logits vec.
        logits = match gpus.devices[0].download_f32(&state[0].logits) {
            Ok(v) => v,
            Err(e) => {
                crate::ar::emit_generation_error(
                    crate::ar::GenerationRoute::MiniMaxEp,
                    stdout,
                    Some(id),
                    &format!(
                        "EP decode logits download failed: {}",
                        format!("{e:?}").replace('"', "'")
                    ),
                    "validation",
                    false,
                    false,
                );
                let _ = stdout.flush();
                return;
            }
        };
    }
    ep_emit_token(stdout, id, &text_stream.flush());
    let finish_reason = if !natural_stop && generated >= max_tokens {
        "length"
    } else {
        "stop"
    };
    ep_emit_done(
        crate::ar::GenerationRoute::MiniMaxEp,
        stdout,
        id,
        m,
        generated,
        prompt_n,
        prefill_ms,
        t_decode.elapsed().as_secs_f64() * 1000.0,
        finish_reason,
        &[],
    );
}

/// Format for re-rendering a historical assistant `tool_call` on a cache
/// MISS in the ChatScaffold path (model without a Jinja chat template).
/// Mirrors the CLI's per-model grammar gating: grammar OFF (the default
/// for native-XML Qwen3.5/3.6) => native XML; grammar ON (Hermes-format
/// models like carnice, or a user override) => Hermes JSON. Both
/// `build_cached_history` call sites (LCP planning in `plan_prompt_cache`
/// and the actual prompt render) read this so their token streams stay
/// byte-consistent — a mismatch would break the LCP forward-extension.
pub fn qwen_history_tool_render(model_path: &str) -> hipfire_runtime::prompt_frame::ToolCallRender {
    hipfire_runtime::prompt_frame::qwen35_history_render(
        hipfire_config::developer_var("HIPFIRE_QWEN35_GRAMMAR")
            .ok()
            .as_deref(),
        model_path,
    )
}

/// Where a Qwen4 session entry (plan, commit) runs, from whether the bundle's
/// pipeline-parallel mesh is active and whether the model owns its `Gpus`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Qwen4SessionTarget {
    /// The ordinary bundle entry (Single and expert-parallel).
    Root,
    /// The mesh entry, run against the model's `Gpus`.
    Mesh,
    /// An active mesh without `Gpus`: the root bundle must not act alone (it
    /// holds one band's cache only), so the entry is skipped.
    Unreachable,
}

fn qwen4_session_target(pp_mesh_active: bool, has_gpus: bool) -> Qwen4SessionTarget {
    match (pp_mesh_active, has_gpus) {
        (false, _) => Qwen4SessionTarget::Root,
        (true, true) => Qwen4SessionTarget::Mesh,
        (true, false) => Qwen4SessionTarget::Unreachable,
    }
}

/// The session reuse (tokens of `prompt` restored from the cache or the live
/// state) a Qwen4 request plans. A pipeline-parallel model plans through the
/// mesh with its `Gpus` for the AR route; native MTP never reuses a session
/// under a mesh, and a mesh without `Gpus` plans no reuse. Disjoint field
/// borrows, as [`qwen4_bundle_and_mesh`].
pub(crate) fn plan_qwen4_session(
    model: &mut LoadedModel,
    prompt: &[u32],
    route: SessionRoute,
) -> usize {
    let LoadedModel { state, pp_gpus, .. } = model;
    let Some(state) = state.as_deref_mut() else {
        return 0;
    };
    if let Some(bundle) =
        (&mut *state as &mut dyn Any).downcast_mut::<hipfire_arch_qwen4::bundle::Qwen4Bundle>()
    {
        if bundle.pp_mesh_active() {
            return match (
                qwen4_session_target(true, pp_gpus.is_some()),
                route,
                pp_gpus.as_mut(),
            ) {
                (Qwen4SessionTarget::Mesh, SessionRoute::Ar, Some(gpus)) => {
                    bundle.pp_session_plan(gpus, prompt, route)
                }
                _ => 0,
            };
        }
    }
    state.session_plan(prompt, route)
}

/// The session route a speculative request on `model` plans and begins on:
/// `None` unless the model's speculative target restores session reuse
/// points ([`ArchModel::spec_session_reuse`]) and the speculator names the
/// route it resumes on ([`Speculator::session_route`]).
///
/// [`ArchModel::spec_session_reuse`]: hipfire_runtime::arch_model::ArchModel::spec_session_reuse
/// [`Speculator::session_route`]: hipfire_runtime::spec::Speculator::session_route
pub(crate) fn spec_session_route(
    model: &dyn hipfire_runtime::arch_model::ArchModel,
    spec: &dyn hipfire_runtime::spec::Speculator,
) -> Option<SessionRoute> {
    spec.session_route().filter(|_| model.spec_session_reuse())
}

/// The session route ([`spec_session_route`]) and reuse start a speculative
/// request plans: the deepest reuse point the speculator can resume
/// ([`plan_resumable`]), 0 = cold. Host-only.
///
/// [`plan_resumable`]: hipfire_runtime::session_cache::plan_resumable
pub(crate) fn plan_spec_session(
    model: &dyn hipfire_runtime::arch_model::ArchModel,
    spec: &dyn hipfire_runtime::spec::Speculator,
    prompt: &[u32],
) -> Option<(SessionRoute, usize)> {
    let route = spec_session_route(model, spec)?;
    let start = hipfire_runtime::session_cache::plan_resumable(
        prompt.len(),
        |cap| model.session_plan_capped(prompt, route, cap),
        |start| spec.can_resume_at(prompt, start),
    );
    Some((route, start))
}

/// Publishes pending session snapshots after a committed terminal and keeps
/// the live state for an in-conversation continuation, for a model whose
/// speculative target keeps sessions ([`ArchModel::spec_session_reuse`]).
/// `conversation_tokens` is the consumed host history (prompt plus emitted
/// tokens, empty after an unrepaired terminal); the model validates it
/// against its device state. With the daemon's mesh `Gpus` the model commits
/// through [`ArchModel::session_commit_live_mesh`] (a pipeline-parallel model
/// publishes every band; its root alone publishes nothing). Takes the fields,
/// not the whole model, so the borrows stay disjoint. No-op for other models.
///
/// [`ArchModel::spec_session_reuse`]: hipfire_runtime::arch_model::ArchModel::spec_session_reuse
/// [`ArchModel::session_commit_live_mesh`]: hipfire_runtime::arch_model::ArchModel::session_commit_live_mesh
fn commit_session(model: &mut LoadedModel) {
    let LoadedModel {
        state,
        pp_gpus,
        conversation_tokens,
        ..
    } = model;
    let Some(state) = state.as_deref_mut().filter(|s| s.spec_session_reuse()) else {
        return;
    };
    match pp_gpus.as_mut() {
        Some(gpus) => state.session_commit_live_mesh(gpus, conversation_tokens),
        None => state.session_commit_live(conversation_tokens),
    }
}

/// `HIPFIRE_QWEN_CACHE_TRACE=1`: one `[qwen4-session]` line per Qwen4 request
/// with the reuse the session cache planned against the committed history
/// (`prior`, the previous turn's consumed tokens) and, on a divergent render,
/// the token ids around the first difference. `live` is the bundle's report
/// that the planned reuse restores live state rather than a snapshot.
/// Host-only; no device work.
fn trace_qwen4_session_plan(
    route: SessionRoute,
    prior: &[u32],
    prompt: &[u32],
    reused: usize,
    live: bool,
) {
    if hipfire_config::developer_var("HIPFIRE_QWEN_CACHE_TRACE")
        .ok()
        .as_deref()
        != Some("1")
    {
        return;
    }
    let lcp = prior.iter().zip(prompt).take_while(|(a, b)| a == b).count();
    let source = if reused == 0 {
        "cold"
    } else if live {
        "live"
    } else {
        "snapshot"
    };
    eprintln!(
        "[qwen4-session] route={route:?} prompt={} prior={} lcp={lcp} reused={reused} new={} source={source}",
        prompt.len(),
        prior.len(),
        prompt.len() - reused,
    );
    if lcp < prior.len() {
        let lo = lcp.saturating_sub(8);
        eprintln!(
            "[qwen4-session ids] prior[{lo}..]={:?} prompt[{lo}..]={:?}",
            &prior[lo..(lcp + 16).min(prior.len())],
            &prompt[lo..(lcp + 16).min(prompt.len())],
        );
    }
}

/// Pure LCP prompt-cache decision shared in spirit with the AR `generate`
/// path's inline block — but side-effect-free (touches no GPU/seq_pos state),
/// so the DFlash path can use it too. Renders the canonical conversation via
/// `build_cached_history` (verbatim assistant-turn replay through
/// `asst_turn_cache`, which is what makes the LCP byte-exact across turns), then
/// compares against `m.conversation_tokens`. Reports a HIT only on a strict
/// forward extension (`lcp == prior_len && lcp < rendered.len()`), which keeps
/// the recurrent DeltaNet state valid by construction (the prior turn left it at
/// exactly `prior_len`, so prefilling the suffix advances it correctly with no
/// rewind). The exact-match edge (`lcp == rendered.len()`) degrades to a miss to
/// avoid a 1-token DeltaNet over-advance, unless the speculator advertises a
/// prompt-end payload for exactly this prompt (`prompt_end`): then the plan
/// reuses the whole prompt with no rows to prefill and the route restores the
/// payload. Caller must be in the `messages_history.is_some()` case.
#[allow(clippy::too_many_arguments)]
pub fn plan_prompt_cache(
    tokenizer: &hipfire_runtime::tokenizer::Tokenizer,
    asst_turn_cache: &mut AsstTurnCache,
    conversation_tokens: &[u32],
    system_prompt: Option<&str>,
    prompt: &str,
    assistant_prefix: hipfire_runtime::prompt_frame::AssistantPrefix,
    tool_render: hipfire_runtime::prompt_frame::ToolCallRender,
    messages_history: &[hipfire_runtime::prompt_frame::Message],
    cache_disabled: bool,
    // Ascending DeltaNet checkpoint positions (from `m.dflash_checkpoints`). On a
    // divergence the plan picks the latest checkpoint `<= lcp && < rendered.len()`
    // to resume from.
    dflash_ckpt_positions: &[usize],
    // The speculator's prompt-end descriptor (`Speculator::prompt_end_checkpoint`):
    // the only way a whole-prompt exact retry is planned.
    prompt_end: Option<(usize, u64)>,
) -> PromptCachePlan {
    let q_tokens = tokenizer.encode(prompt);
    let rendered = hipfire_runtime::prompt_frame::build_cached_history(
        tokenizer,
        system_prompt,
        messages_history,
        &q_tokens,
        assistant_prefix,
        tool_render,
        |msg| {
            let stripped = strip_think_for_fingerprint(&msg.content);
            let normalized =
                hipfire_runtime::tokenizer::maybe_normalize_prompt(&stripped).into_owned();
            let fp = asst_turn_fingerprint(&normalized, &msg.tool_calls);
            crate::common::lookup_echoed_asst_turn(asst_turn_cache, fp, &normalized, msg)
                .and_then(|t| t.content.as_ref().map(|c| c.token_ids.clone()))
        },
    );
    let cache_eligible = !cache_disabled && !conversation_tokens.is_empty();
    plan_from_rendered(
        conversation_tokens,
        rendered,
        cache_eligible,
        dflash_ckpt_positions,
        prompt_end,
        "dflash",
    )
}

/// Whether the speculator's prompt-end descriptor `(len, fingerprint)`
/// authorises reusing the WHOLE `rendered` prompt (zero prefill rows): the
/// descriptor covers exactly this token stream (length and
/// [`prefix_fingerprint`](hipfire_runtime::checkpoint_pool::prefix_fingerprint))
/// and the retained conversation begins with it, so the resident target KV
/// prefix is this prompt's. A `None` descriptor, an ordinary DeltaNet
/// checkpoint at the same length, a different prompt or a conversation that
/// does not hold the prompt never qualifies.
pub fn prompt_end_exact(
    conversation_tokens: &[u32],
    rendered: &[u32],
    prompt_end: Option<(usize, u64)>,
) -> bool {
    let Some((len, fingerprint)) = prompt_end else {
        return false;
    };
    !rendered.is_empty()
        && len == rendered.len()
        && conversation_tokens.starts_with(rendered)
        && fingerprint == hipfire_runtime::checkpoint_pool::prefix_fingerprint(rendered)
}

/// LCP / hit / resume planner shared by the Plain canonical-render path
/// (`plan_prompt_cache`) and the jinja path (`generate_dflash` under
/// `try_jinja`, which renders through `build_cached_history_jinja` —
/// verbatim assistant-turn splice through the model's trained template,
/// mirroring generate()'s item-#37 cache). `rendered` is the full
/// canonical conversation stream for this turn; eligibility is the
/// caller's precomputed decision.
pub fn plan_from_rendered(
    conversation_tokens: &[u32],
    rendered: Vec<u32>,
    cache_eligible: bool,
    dflash_ckpt_positions: &[usize],
    // The speculator's prompt-end descriptor (`Speculator::prompt_end_checkpoint`).
    prompt_end: Option<(usize, u64)>,
    trace_tag: &str,
) -> PromptCachePlan {
    if cache_eligible {
        let prior_len = conversation_tokens.len();
        let max_match = prior_len.min(rendered.len());
        let mut lcp = 0usize;
        while lcp < max_match && conversation_tokens[lcp] == rendered[lcp] {
            lcp += 1;
        }
        if hipfire_config::developer_var("HIPFIRE_QWEN_CACHE_TRACE")
            .ok()
            .as_deref()
            == Some("1")
        {
            eprintln!(
                "[qwen-cache lcp {trace_tag}] prior_len={} rendered_len={} lcp={}",
                prior_len,
                rendered.len(),
                lcp
            );
            // Bounded token evidence around the first divergence: at most 24 ids
            // per side, enough to pin an envelope/span off-by-one without
            // dumping whole conversations.
            let lo = lcp.saturating_sub(8);
            let prior_hi = (lcp + 16).min(prior_len);
            let rend_hi = (lcp + 16).min(rendered.len());
            eprintln!(
                "[qwen-cache ids {trace_tag}] prior[{lo}..{prior_hi}]={:?} rendered[{lo}..{rend_hi}]={:?}",
                &conversation_tokens[lo..prior_hi],
                &rendered[lo..rend_hi],
            );
        }
        if prompt_end_exact(conversation_tokens, &rendered, prompt_end) {
            eprintln!(
                "[qwen-cache exact {trace_tag}] prompt-end payload covers the whole prompt (len={}, prior_len={prior_len}) — restoring it, no rows to prefill",
                rendered.len(),
            );
            return PromptCachePlan {
                new_tokens: Vec::new(),
                start_pos: rendered.len(),
                cached_tokens: rendered.len(),
                cache_hit: true,
                resume_from: None,
                rendered,
            };
        }
        if lcp == prior_len && lcp < rendered.len() && lcp > 0 {
            return PromptCachePlan {
                new_tokens: rendered[lcp..].to_vec(),
                start_pos: lcp,
                cached_tokens: lcp,
                cache_hit: true,
                resume_from: None,
                rendered,
            };
        }
        // Divergent render (lcp < prior_len, or the exact-match edge): not a
        // pure extension, so the recurrent state at the end is stale. Rewind to
        // the latest checkpoint at-or-before lcp that still leaves ≥1 token to
        // re-prefill, and resume from there instead of cold-prefilling the
        // whole conversation.
        if let Some(&ckpt) = dflash_ckpt_positions
            .iter()
            .filter(|&&p| p <= lcp && p < rendered.len())
            .max()
        {
            eprintln!(
                "[qwen-cache resume {trace_tag}] checkpoint pos={} (lcp={}, prior_len={}, rendered_len={}) — replaying {} tokens vs cold-prefilling {}",
                ckpt, lcp, prior_len, rendered.len(), rendered.len() - ckpt, rendered.len(),
            );
            return PromptCachePlan {
                new_tokens: rendered[ckpt..].to_vec(),
                start_pos: ckpt,
                cached_tokens: ckpt,
                cache_hit: true,
                resume_from: Some(ckpt),
                rendered,
            };
        }
        eprintln!(
            "[qwen-cache cold {trace_tag}] lcp={lcp} prior_len={prior_len} checkpoints={dflash_ckpt_positions:?}: none at or before lcp, cold-prefilling {} tokens",
            rendered.len(),
        );
    }
    PromptCachePlan {
        new_tokens: rendered.clone(),
        start_pos: 0,
        cached_tokens: 0,
        cache_hit: false,
        resume_from: None,
        rendered,
    }
}

/// Qwen jinja cache-lookup turn synthesis: fingerprint the message's normalized
/// content (+ tool identity), select the cached turn by the echoed
/// `reasoning_content` (exact when nonempty; with none, only a unique turn for
/// the fingerprint hits, and a message with no content, tools or reasoning
/// never does: see [`crate::common::lookup_echoed_asst_turn`]), and forward the
/// stored producer reasoning so rich
/// `reasoning_content` history satisfies the splice text check. Primer rule: a
/// whole-envelope turn (reasoning present) replays verbatim — the template
/// re-emits every marker around its slots, so prepending would duplicate the
/// think opener. A primer-less full body (no reasoning) gets the generation
/// primer prepended so the spliced stream byte-matches the end-of-turn bake on
/// bare-history templates. Returns `None` on fingerprint miss or a content-less
/// entry. Tool slots stay empty: a tool-call turn's stored body already holds
/// its `<tool_call>` blocks, so it splices only as a whole body
/// ([`ToolTurnSplice::WholeBody`](hipfire_runtime::prompt_frame::ToolTurnSplice));
/// otherwise the count check keeps the safe miss.
pub fn qwen_jinja_lookup_turn(
    cache: &mut AsstTurnCache,
    msg: &hipfire_runtime::prompt_frame::Message,
    primer: &[u32],
) -> Option<hipfire_runtime::prompt_frame::CachedAssistantTurn> {
    let normalized = normalize_asst_turn_for_fingerprint(&msg.content);
    let fp = asst_turn_fingerprint(&normalized, &msg.tool_calls);
    crate::common::lookup_echoed_asst_turn(cache, fp, &normalized, msg).and_then(|turn| {
        turn.content.as_ref().map(|c| {
            let mut v = if turn.reasoning.is_some() {
                Vec::new()
            } else {
                primer.to_vec()
            };
            v.extend_from_slice(&c.token_ids);
            hipfire_runtime::prompt_frame::CachedAssistantTurn {
                reasoning: turn.reasoning.clone(),
                tools: Vec::new(),
                content: Some(hipfire_runtime::prompt_frame::CachedAssistantBody {
                    token_ids: v,
                    text: msg.content.clone(),
                }),
            }
        })
    })
}

/// Reorder containers without changing any request value or array position.
fn qwen_reorder_json_like(
    current: &serde_json::Value,
    producer: &serde_json::Value,
) -> Option<serde_json::Value> {
    use serde_json::Value;
    match (current, producer) {
        (Value::Object(c), Value::Object(p)) => {
            if c.len() != p.len() {
                return None;
            }
            let mut ordered = serde_json::Map::new();
            for (key, value) in p {
                ordered.insert(key.clone(), qwen_reorder_json_like(c.get(key)?, value)?);
            }
            Some(Value::Object(ordered))
        }
        (Value::Array(c), Value::Array(p)) if c.len() == p.len() => c
            .iter()
            .zip(p)
            .map(|(c, p)| qwen_reorder_json_like(c, p))
            .collect::<Option<Vec<_>>>()
            .map(Value::Array),
        _ if current == producer => Some(current.clone()),
        _ => None,
    }
}

fn qwen_json_order_matches(current: &serde_json::Value, ordered: &serde_json::Value) -> bool {
    use serde_json::Value;
    match (current, ordered) {
        (Value::Object(c), Value::Object(o)) => {
            c.len() == o.len()
                && c.iter()
                    .zip(o)
                    .all(|((ck, cv), (ok, ov))| ck == ok && qwen_json_order_matches(cv, ov))
        }
        (Value::Array(c), Value::Array(o)) => {
            c.len() == o.len() && c.iter().zip(o).all(|(c, o)| qwen_json_order_matches(c, o))
        }
        _ => current == ordered,
    }
}

fn qwen_tool_argument_order_history(
    frame: &hipfire_runtime::prompt_frame::JinjaChatFrame,
    producer_prefix: &[u32],
    hist: &[hipfire_runtime::prompt_frame::Message],
) -> Option<Vec<hipfire_runtime::prompt_frame::Message>> {
    use hipfire_runtime::prompt_frame::Role;
    use hipfire_runtime::tool_call::{Qwen35XmlParser, ToolCallParser};
    use serde_json::Value;
    let index = hist.iter().rposition(|m| m.role == Role::Assistant)?;
    let echoed = &hist[index];
    if echoed.tool_calls.is_empty() {
        return None;
    }
    let tok = frame.tokenizer;
    let start = tok.special_token_id("<|im_start|>")?;
    let end = tok.special_token_id("<|im_end|>")?;
    let opener = tok.encode("<|im_start|>assistant\n");
    let envelope = producer_prefix.iter().rposition(|&id| id == start)?;
    let terminal = producer_prefix.iter().rposition(|&id| id == end)?;
    let trailer = &producer_prefix[terminal + 1..];
    if terminal < envelope + opener.len()
        || !producer_prefix[envelope..].starts_with(&opener)
        || (!trailer.is_empty() && trailer != tok.encode("\n"))
    {
        return None;
    }
    let body = tok.decode(&producer_prefix[envelope + opener.len()..terminal]);
    let body = strip_think_for_fingerprint(&body);
    // The shared parser is deliberately tolerant. Reject its incomplete,
    // duplicate-key and JSON-fallback shapes before trusting its traversal.
    let count = body.matches("<tool_call>").count();
    if count == 0
        || count != body.matches("</tool_call>").count()
        || count != body.matches("<function=").count()
        || count != body.matches("</function>").count()
        || body.matches("<parameter=").count() != body.matches("</parameter>").count()
    {
        return None;
    }
    let parsed = Qwen35XmlParser::new().parse(&body);
    if parsed.tool_calls.len() != echoed.tool_calls.len() || count != parsed.tool_calls.len() {
        return None;
    }
    let mut arguments = Vec::with_capacity(count);
    for ((original, call), block) in echoed
        .tool_calls
        .iter()
        .zip(&parsed.tool_calls)
        .zip(body.split("<tool_call>").skip(1))
    {
        if original.name != call.name || call.repaired {
            return None;
        }
        let current = original.arguments.as_object()?;
        let producer = call.arguments.as_object()?;
        if current.len() != producer.len()
            || block
                .split("</tool_call>")
                .next()?
                .matches("<parameter=")
                .count()
                != producer.len()
        {
            return None;
        }
        let mut ordered = serde_json::Map::new();
        for (key, captured) in producer {
            let value = current.get(key)?;
            let captured = captured.as_str()?;
            let reordered = match value {
                Value::Object(_) | Value::Array(_) => {
                    let structured: Value = serde_json::from_str(captured).ok()?;
                    qwen_reorder_json_like(value, &structured)?
                }
                // XML strings are not typed API values. Preserve them verbatim;
                // the final token-prefix check authorizes the render.
                _ => value.clone(),
            };
            ordered.insert(key.clone(), reordered);
        }
        arguments.push(Value::Object(ordered));
    }
    let changed = echoed
        .tool_calls
        .iter()
        .zip(&arguments)
        .any(|(c, a)| !qwen_json_order_matches(&c.arguments, a));
    if !changed {
        return None;
    }
    let mut repaired = hist.to_vec();
    for (call, args) in repaired[index].tool_calls.iter_mut().zip(arguments) {
        call.arguments = args;
    }
    Some(repaired)
}

fn qwen_accept_tool_argument_replay(
    frame: &hipfire_runtime::prompt_frame::JinjaChatFrame,
    hist: &[hipfire_runtime::prompt_frame::Message],
    prefix: &[u32],
    baseline: Vec<u32>,
    mut render: impl FnMut(&[hipfire_runtime::prompt_frame::Message]) -> Result<Vec<u32>, String>,
) -> Vec<u32> {
    if prefix.is_empty() || (baseline.len() > prefix.len() && baseline.starts_with(prefix)) {
        return baseline;
    }
    if let Some(history) = qwen_tool_argument_order_history(frame, prefix, hist) {
        if let Ok(candidate) = render(&history) {
            if candidate.len() > prefix.len() && candidate.starts_with(prefix) {
                return candidate;
            }
        }
    }
    baseline
}

/// Whether a whole-body tool-turn hit may replay its stored prose. The cache
/// key of a tool-call turn covers only the calls (name + canonical arguments),
/// because clients often echo such turns with empty content; a client that
/// echoes non-empty content must echo the producer's own visible prose (the
/// stored body with its reasoning stripped, up to the first `<tool_call>`),
/// else the turn misses rather than replaying prose the client replaced.
fn qwen_whole_body_prose_matches(
    tokenizer: &hipfire_runtime::tokenizer::Tokenizer,
    turn: &hipfire_runtime::prompt_frame::CachedAssistantTurn,
    echoed: &str,
) -> bool {
    let echoed = normalize_asst_turn_for_fingerprint(echoed);
    if echoed.trim().is_empty() {
        return true;
    }
    let Some(body) = turn.content.as_ref() else {
        return false;
    };
    let produced = normalize_asst_turn_for_fingerprint(&tokenizer.decode(&body.token_ids));
    let prose = produced.split("<tool_call>").next().unwrap_or("");
    prose.trim() == echoed.trim()
}

/// Render the multi-turn Jinja history with the verbatim assistant-turn token
/// splice (item-#37 machinery), shared by the MTP/DFlash route and the Qwen4
/// AR route so both build byte-identical turn-N prompts from one
/// `asst_turn_cache`.
///
/// `cold_prompt_tokens` is THIS turn's plain Jinja render; the assistant-opener
/// primer is everything after its last `<|im_start|>assistant\n`. The replay
/// prepends the primer only when the template does not already re-emit it on
/// history assistant turns (Qwen3.5 does not, Qwen3.8 does). `tool_turns`
/// selects whether tool-call turns replay their whole stored body
/// ([`ToolTurnSplice::WholeBody`](hipfire_runtime::prompt_frame::ToolTurnSplice))
/// or keep the template re-render.
#[allow(clippy::too_many_arguments)]
pub fn qwen_jinja_cached_history_tokens(
    frame: &hipfire_runtime::prompt_frame::JinjaChatFrame,
    asst_turn_cache: &mut AsstTurnCache,
    cold_prompt_tokens: &[u32],
    hist: &[hipfire_runtime::prompt_frame::Message],
    tools: Option<&[serde_json::Value]>,
    tool_turns: hipfire_runtime::prompt_frame::ToolTurnSplice,
    trace_label: &str,
    producer_prefix: Option<&[u32]>,
) -> Result<Vec<u32>, String> {
    let tok = frame.tokenizer;
    let im_start = tok.special_token_id("<|im_start|>");
    let opener_len = tok.encode("<|im_start|>assistant\n").len();
    let primer: Vec<u32> =
        match im_start.and_then(|id| cold_prompt_tokens.iter().rposition(|&t| t == id)) {
            Some(q) if q + opener_len <= cold_prompt_tokens.len() => {
                cold_prompt_tokens[q + opener_len..].to_vec()
            }
            _ => Vec::new(),
        };
    let primer: Vec<u32> =
        if hipfire_runtime::prompt_frame::template_emits_history_primer(frame, &primer) {
            Vec::new()
        } else {
            primer
        };
    let trace_cache = hipfire_config::developer_var("HIPFIRE_QWEN_CACHE_TRACE")
        .ok()
        .as_deref()
        == Some("1");
    let mut render = |history: &[hipfire_runtime::prompt_frame::Message]| {
        hipfire_runtime::prompt_frame::build_cached_history_jinja_with(
            frame,
            history,
            tools,
            tool_turns,
            |msg| {
                let hit =
                    qwen_jinja_lookup_turn(&mut *asst_turn_cache, msg, &primer).filter(|turn| {
                        tool_turns != hipfire_runtime::prompt_frame::ToolTurnSplice::WholeBody
                            || msg.tool_calls.is_empty()
                            || qwen_whole_body_prose_matches(tok, turn, &msg.content)
                    });
                if trace_cache {
                    let normalized = normalize_asst_turn_for_fingerprint(&msg.content);
                    let fp = asst_turn_fingerprint(&normalized, &msg.tool_calls);
                    eprintln!(
                "[qwen-cache jinja lookup {trace_label}] fp={:#018x} role={:?} primer={} hit={}",
                fp,
                msg.role,
                primer.len(),
                hit.is_some()
            );
                }
                hit
            },
        )
    };
    let baseline = render(hist)?;
    let Some(prefix) = producer_prefix.filter(|p| !p.is_empty()) else {
        return Ok(baseline);
    };
    Ok(qwen_accept_tool_argument_replay(
        frame, hist, prefix, baseline, render,
    ))
}

/// DFlash-powered greedy decode. Mirrors `generate`'s ChatML shape and
/// token-streaming output but replaces the AR sample loop with
/// `spec_step_dflash` cycles — each cycle drafts B tokens via the diffusion
/// model and verifies them in one target forward, committing accept_len+1
/// at a time.
///
/// Prompt cache: for `messages_history`-bearing chat requests this path now
/// reuses the target KV + DeltaNet prefix on a pure conversation extension
/// (via [`plan_prompt_cache`] + `seed_target_hidden_suffix_abortable`), and the
/// draft's cumulative `target_hidden` is extended by scattering only the suffix
/// rows — so DFlash keeps its decode speedup AND skips re-prefilling the cached
/// prefix. A divergent / first / raw-prompt turn full-resets and prefills the
/// whole conversation as before.
///
/// The arch-dispatched borrow of the spec-decode target as `&mut dyn SpecTarget`
/// now lives behind the loader's `spec_target_guard()` + the runtime
/// `SpecTargetGuard` trait — this fn only ever sees `&mut dyn SpecTarget` and
/// never learns which arch (qwen35 moved-bundle vs llama borrow-in-place) it drives.
#[allow(clippy::too_many_arguments)]
/// Render the [`ClientEvent`]s a [`SpecEmit`] step produced to the daemon's
/// JSONL wire format, byte-identical to `generate_dflash`'s old inline writes.
/// `t_ms` is the per-step timestamp the inline path attached to committed +
/// token frames (`t0.elapsed()`); tool_calls frames carry no timing.
///
/// `hold_tool_calls`: when true (terminal `finish` flush), skip rendering
/// `ClientEvent::ToolCalls` so the arch wrapper can classify length/malformed
/// before any executable release. Mid-loop begin/observe pass false.
pub fn render_client_events(
    stdout: &mut impl std::io::Write,
    id: &str,
    events: &[ClientEvent],
    t_ms: u64,
    hold_tool_calls: bool,
) {
    render_client_events_with_logprob(stdout, id, events, t_ms, hold_tool_calls, None);
}

/// [`render_client_events`] whose token events carry one committed token's
/// `logprob` / `top_logprobs` fields (`common::token_logprob_fields`).
fn render_client_events_with_logprob(
    stdout: &mut impl std::io::Write,
    id: &str,
    events: &[ClientEvent],
    t_ms: u64,
    hold_tool_calls: bool,
    logprob: Option<&(f64, serde_json::Value)>,
) {
    for ev in events {
        match ev {
            ClientEvent::Committed { id: tok_id, idx } => {
                emit_committed_event(stdout, id, *tok_id, *idx, t_ms);
            }
            ClientEvent::Token(text) => {
                let mut envelope = qwen_dflash_token_event_value(id, text, active_attempt_id());
                if let Some((lp, top)) = logprob {
                    envelope["logprob"] = serde_json::json!(lp);
                    envelope["top_logprobs"] = top.clone();
                }
                let _ = writeln!(stdout, "{}", envelope);
                let _ = stdout.flush();
            }
            ClientEvent::Reasoning(text) => {
                let envelope = qwen_dflash_reasoning_event_value(id, text, active_attempt_id());
                let _ = writeln!(stdout, "{}", envelope);
                let _ = stdout.flush();
            }
            ClientEvent::ToolCalls(calls) => {
                if hold_tool_calls {
                    continue;
                }
                emit_tool_calls_event(stdout, id, calls);
            }
        }
    }
}

pub fn generate_dflash(
    m: &mut LoadedModel,
    gpu: &mut rdna_compute::Gpu,
    stdout: &mut std::io::Stdout,
    id: &str,
    prompt: &str,
    system_prompt: Option<&str>,
    max_tokens: usize,
    max_think_tokens: usize,
    assistant_prefix: hipfire_runtime::prompt_frame::AssistantPrefix,
    tools: Option<&[serde_json::Value]>,
    messages_history: Option<&[hipfire_runtime::prompt_frame::Message]>,
    stop: &[String],
    min_tokens: usize,
    // Request-resolved sampling temperature. 0.0 → greedy/argmax-accept (the
    // historical DFlash posture). >0 → distribution-preserving spec decode.
    // MTP (name=="mtp") honors temp>0 including user-explicit sampling and min_p
    // via SpecRequestConfig; DFlash still ignores min_p (those requests stay AR).
    temp: f32,
    // Nucleus (top_p) cutoff for the chain rejection-sampling path, applied
    // IDENTICALLY to both draft + target softmaxes (lossless == AR at this top_p).
    // 1.0 (>= 0.999) disables it.
    top_p: f32,
    // Request top-k as sent (request/card recipe, e.g. qwen3.6 top_k=20).
    // Chain sampled verify cuts both draft + target softmax rows at it (absent
    // and 0 disable); sampled Qwen4 MTP resolves it as the AR sampler does
    // (absent = 20, 0 = 64).
    top_k: Option<u32>,
    // Min-p floor. 0.0 disables. Installed on SpecRequestConfig for MTP;
    // DFlash route selection still sends min_p requests to AR.
    min_p: f32,
    // Request token penalties, as resolved for AR (window 0 disables all
    // three). Installed on SpecRequestConfig: the MTP drafters penalize every
    // verify row against the full prompt + emitted history; drafters that do
    // not implement them are never routed a non-neutral request.
    repeat_penalty: f32,
    repeat_window: usize,
    presence_penalty: f32,
    frequency_penalty: f32,
    // Cactus-style acceptance bump. 0.0 → lossless (distribution-preserving).
    // >0 → deliberately lossy (KL-bounded τ-for-correctness tradeoff). The
    // daemon hardcodes 0.0; the param exists only so a future opt-in request
    // field can reach it without re-touching this signature.
    cactus_delta: f32,
    // Per-request sampler seed for the drafter's sampled-draw RNG (see
    // Speculator::set_request_seed). Derived by hipfire-engine's
    // request_seed_for: explicit wire `seed` wins, otherwise attempt-key +
    // counter entropy. Greedy requests never draw it.
    request_seed: u64,
    reasoning_effort: Option<&str>,
    enable_thinking: bool,
    // The caller's route is `Qwen4Spec`: the load is a Qwen4 model.
    is_qwen4: bool,
    // Returns false in exactly one case: the request does not fit the loaded
    // speculator's reported ctx capacity (draft-side structures are capped at
    // load — see DEFAULT_DFLASH_CTX_CAP) — and NO output/events were emitted,
    // so the caller must fall through to the arch's AR path. Every other exit
    // (success, abort, error) has already written its envelope → true.
) -> bool {
    // Zero-budget reject before Jinja/render, configure_request, gen_start, or any
    // GPU/host mutation. Handled (true) so the caller does not fall through to AR.
    // Inner generate_spec keeps the same guard as defense-in-depth.
    if max_tokens == 0 {
        emit_active_attempt_error(
            stdout,
            Some(id),
            "max_tokens must be > 0",
            "validation",
            false,
            false,
        );
        let _ = stdout.flush();
        return true;
    }

    let spec_name = m.speculator.as_ref().map(|s| s.name()).unwrap_or("");

    // Adaptive KV has no maybe_downshift on the generic spec path. Fail closed
    // rather than run DSpark/DFlash/ngram past floor-reserved capacity. The
    // error envelope is written here, so this counts as handled (true) — the
    // caller must NOT also emit an AR response.
    if m.kv_adaptive.is_some() {
        emit_active_attempt_error(
            stdout,
            Some(id),
            "kv_adaptive cannot use generic speculative decode (DFlash/DSpark/MTP/n-gram); use AR",
            "validation",
            false,
            false,
        );
        let _ = stdout.flush();
        return true;
    }

    // Qwen4 pipeline parallelism runs native MTP on the mesh only (greedy, or
    // sampled with the Leviathan verify and neutral penalties; no n-gram
    // takeover, DFlash/DSpark, naive sampled mode or penalties); anything
    // else is refused here, before the prompt plan or any state mutation.
    // Handled (true): the caller must not also emit an AR response.
    let pp_mesh = m
        .state
        .as_deref()
        .is_some_and(|state| state.pipeline_mesh());
    if pp_mesh {
        let native_naive = m
            .speculator
            .as_mut()
            .and_then(|s| s.drafter_any_mut())
            .and_then(|any| any.downcast_ref::<hipfire_arch_qwen4::mtp_spec::Qwen4MtpDrafter>())
            .map(|drafter| drafter.sampled_mode_is_naive());
        if let Some(refusal) = qwen4_pp_spec_refusal(
            spec_name,
            native_naive.is_some(),
            temp,
            native_naive.unwrap_or(false),
            repeat_penalty != 1.0 || presence_penalty != 0.0 || frequency_penalty != 0.0,
            m.pp_gpus.is_some(),
            false,
        ) {
            emit_active_attempt_error(stdout, Some(id), &refusal, "validation", false, false);
            let _ = stdout.flush();
            return true;
        }
    }

    // The spec-step dispatch, ModelSlot assembly, checkpoint ring, and
    // SpecStats that this function used to drive inline now live behind the
    // arch-generic `Speculator` trait (the loader's `DflashSpeculator`) and the
    // `Qwen35SlotGuard` RAII target borrow — see the prefill/step/
    // reset/rewind_to calls below.

    // Prompt build: same two-path branch as the AR-path generate() — when the
    // model carries a chat_template, render via `JinjaChatFrame` so structured
    // `tools` / `messages` can reach the upstream template's `{% if tools %}` /
    // multi-turn branches. Plain applies only when no embedded template
    // resolves. A configured-template render failure is fail-closed
    // (non-retryable validation, handled=true) — never silently changes prompt
    // semantics via Plain fallback.
    //
    // DFlash is single-turn by construction — `seq_pos` is reset to 0
    // below before seed_target_hidden_from_prompt runs — so we never
    // need to guard on `seq_pos == 0` here.
    // LFM2.5 (arch_id 11) REQUIRES its embedded Jinja chat_template — the
    // hand-rolled Plain ChatML path omits LFM2's `<|startoftext|>` BOS and
    // produces garbage (Plain only if the .hfq carries no template, e.g. an
    // older A1B convert). Template present + render Err ⇒ fail closed (see
    // match below).
    let try_jinja = m.chat_template.is_some();
    let mut started_in_think = matches!(
        assistant_prefix,
        hipfire_runtime::prompt_frame::AssistantPrefix::OpenThink
    );
    let prompt_tokens: Vec<u32> = if is_qwen4 {
        // The shared canonical Qwen4 render, cached history included.
        match render_qwen4_prompt(
            m,
            Qwen4PromptRoute::Mtp,
            system_prompt,
            prompt,
            assistant_prefix,
            tools,
            messages_history,
            enable_thinking,
            reasoning_effort,
        ) {
            Ok((tokens, opens_think)) => {
                started_in_think = opens_think;
                tokens
            }
            Err((message, kind)) => {
                emit_active_attempt_error(stdout, Some(id), &message, kind, false, false);
                let _ = stdout.flush();
                return true;
            }
        }
    } else if crate::ar::active_generation_route() == Some(crate::ar::GenerationRoute::LfmSpec) {
        // LFM2.5 spec shares the canonical LFM2 render so echoed assistant
        // turns splice cached verbatim token ids even with session_reuse on.
        match crate::engine::lfm2::render_lfm2_prompt(
            m,
            prompt,
            system_prompt,
            tools,
            messages_history,
            max_think_tokens,
        ) {
            Ok((tokens, opens_think)) => {
                started_in_think = opens_think;
                tokens
            }
            Err(message) => {
                emit_active_attempt_error(stdout, Some(id), &message, "validation", false, false);
                let _ = stdout.flush();
                return true;
            }
        }
    } else if try_jinja {
        let tokenizer = m.tokenizer.as_ref().unwrap();
        let template = m.chat_template.as_ref().unwrap();
        let frame = hipfire_runtime::prompt_frame::JinjaChatFrame {
            tokenizer,
            template,
            system: system_prompt,
            user: prompt,
            enable_thinking,
            bos_token: None,
            reasoning_strength: None,
            reasoning_effort,
        };
        let render_result = if tools.is_some() || messages_history.is_some() {
            let synthesized: Vec<hipfire_runtime::prompt_frame::Message>;
            let messages_slice: &[hipfire_runtime::prompt_frame::Message] = match messages_history {
                Some(m) => m,
                None => {
                    let mut v = Vec::new();
                    if let Some(sys) = system_prompt {
                        v.push(hipfire_runtime::prompt_frame::Message {
                            role: hipfire_runtime::prompt_frame::Role::System,
                            content: sys.to_string(),
                            reasoning_content: None,
                            name: None,
                            rendered_name: None,
                            tool_calls: Vec::new(),
                            tool_call_id: None,
                            tool_plan: String::new(),
                        });
                    }
                    v.push(hipfire_runtime::prompt_frame::Message {
                        role: hipfire_runtime::prompt_frame::Role::User,
                        content: prompt.to_string(),
                        reasoning_content: None,
                        name: None,
                        rendered_name: None,
                        tool_calls: Vec::new(),
                        tool_call_id: None,
                        tool_plan: String::new(),
                    });
                    synthesized = v;
                    &synthesized
                }
            };
            frame.render_messages(messages_slice, tools, None)
        } else {
            frame.render()
        };
        match render_result {
            Ok(rendered) => {
                started_in_think = render_tail_opens_think(&rendered);
                tokenizer.encode(&rendered)
            }
            Err(e) => {
                if reasoning_effort.is_some() {
                    emit_active_attempt_error(
                        stdout,
                        Some(id),
                        &format!("DFlash jinja render: {e}"),
                        "validation",
                        false,
                        false,
                    );
                    let _ = stdout.flush();
                    return true;
                }
                eprintln!("[daemon] jinja render failed ({e}) — falling back to Plain");
                hipfire_runtime::prompt_frame::ChatFrame {
                    tokenizer,
                    system: system_prompt,
                    user: prompt,
                    assistant_prefix,
                    raw: false,
                }
                .build()
            }
        }
    } else {
        let tokenizer = m.tokenizer.as_ref().unwrap();
        hipfire_runtime::prompt_frame::ChatFrame {
            tokenizer,
            system: system_prompt,
            user: prompt,
            assistant_prefix,
            raw: false,
        }
        .build()
    };
    let tokenizer = m.tokenizer.as_ref().unwrap();

    // `im_end_token` is still needed downstream for the EOS check and turn-cache
    // trailer trim; `special_token_id` handles tokenizers with `add_bos_token`
    // where `encode("<|im_end|>")` returns `[bos, im_end]`.
    let im_end_token = tokenizer.special_token_id("<|im_end|>").or_else(|| {
        let im_end = tokenizer.encode("<|im_end|>");
        (im_end.len() == 1).then(|| im_end[0])
    });

    // DFlash ctx-capacity downgrade. The draft's context-indexed structures
    // (target_hidden, per-layer K/V caches, hidden ring) are sized at load to
    // min(max_seq, DEFAULT_DFLASH_CTX_CAP (8192)) to bound draft-side VRAM on
    // large-max_seq serve loads. A request that outgrows the cap cannot run
    // spec — but DFlash is verify-gated, so AR produces the same tokens, just
    // slower. The check below emits a correlated info event and hands the
    // request back to the caller's AR fallthrough (handled=false: no
    // gen_start/done yet) once the final prompt is rendered. Mirrors the hard
    // guard in generate_spec (belt-and-suspenders last line).
    // The target's admitted context bounds every route: the speculator was
    // built before the measured post-load fit and can report the larger
    // pre-fit capacity, so on its own it would let a session grow the
    // target KV past the admitted context until the pool runs out.
    let admitted = m.physical_cap;
    let spec_ctx_capacity = m
        .speculator
        .as_ref()
        .map_or(usize::MAX, |s| s.ctx_capacity())
        .min(admitted);

    // Prompt-cache plan (native DFlash reuse). Decide whether this turn is a
    // pure extension of the cached conversation. On a HIT we reuse target KV
    // + DeltaNet[0..start_pos] and the draft's cumulative target_hidden,
    // prefilling only the suffix; on a MISS we full-reset and prefill the
    // whole conversation (legacy behaviour).
    //
    // Jinja mode renders through `build_cached_history_jinja` — the same
    // item-#37 machinery generate() uses: verbatim assistant-turn token
    // splice (fingerprint replay, no decode→encode drift) through the model's
    // trained template, with the assistant-opener primer prepended so the
    // spliced stream byte-matches the end-of-turn bake. Divergence (edited
    // history, roundtrip-unstable text) lands on the checkpoint-resume path —
    // worst case equals today's cold prefill, never wrong tokens.
    // A model whose speculative target keeps sessions renders here but plans
    // device reuse only through its session cache (`plan_spec_session`
    // below); every other model keeps the conversation/checkpoint plan.
    let session_reuse = m.state.as_deref().is_some_and(|s| s.spec_session_reuse());
    let cache_disabled = session_reuse;
    let (conversation_tokens, dflash_ckpt_positions): (&[u32], Vec<usize>) = if session_reuse {
        (&[][..], Vec::new())
    } else {
        (
            &m.conversation_tokens[..],
            attested_spec_checkpoint_positions(m.speculator.as_deref(), &m.conversation_tokens),
        )
    };
    // The speculator's prompt-end payload descriptor (`None` unless it holds a
    // complete one): the only authorisation for whole-prompt reuse.
    let prompt_end: Option<(usize, u64)> = if session_reuse {
        None
    } else {
        m.speculator
            .as_deref()
            .and_then(|spec| spec.prompt_end_checkpoint())
    };
    let cache_eligible =
        !cache_disabled && messages_history.is_some() && !conversation_tokens.is_empty();
    let cache_plan: Option<PromptCachePlan> = if session_reuse {
        None
    } else if try_jinja {
        if let Some(hist) = messages_history {
            let tok = m.tokenizer.as_ref().unwrap();
            let template = m.chat_template.as_ref().unwrap();
            let frame = hipfire_runtime::prompt_frame::JinjaChatFrame {
                tokenizer: tok,
                template,
                system: system_prompt,
                user: prompt,
                enable_thinking,
                bos_token: None,
                reasoning_strength: None,
                reasoning_effort,
            };
            let rendered = match qwen_jinja_cached_history_tokens(
                &frame,
                &mut m.asst_turn_cache,
                &prompt_tokens,
                hist,
                tools,
                hipfire_runtime::prompt_frame::ToolTurnSplice::WholeBody,
                "dflash",
                // Exact-prefix guarded: a non-extending repair falls back to the safe miss.
                Some(&m.conversation_tokens),
            ) {
                Ok(v) => v,
                Err(e) => {
                    if reasoning_effort.is_some() {
                        emit_active_attempt_error(
                            stdout,
                            Some(id),
                            &format!("DFlash qwen-cache jinja build: {e}"),
                            "validation",
                            false,
                            false,
                        );
                        let _ = stdout.flush();
                        return true;
                    }
                    eprintln!(
                        "[qwen-cache] DFlash jinja cached-history build failed ({e}) — cold render"
                    );
                    prompt_tokens.clone()
                }
            };
            Some(plan_from_rendered(
                conversation_tokens,
                rendered,
                cache_eligible,
                &dflash_ckpt_positions,
                prompt_end,
                if spec_name == "mtp" {
                    "mtp-jinja"
                } else {
                    "dflash-jinja"
                },
            ))
        } else {
            None
        }
    } else {
        messages_history.map(|hist| {
            let tok = m.tokenizer.as_ref().unwrap();
            plan_prompt_cache(
                tok,
                &mut m.asst_turn_cache,
                conversation_tokens,
                system_prompt,
                prompt,
                assistant_prefix,
                qwen_history_tool_render(&m.model_path),
                hist,
                cache_disabled,
                &dflash_ckpt_positions,
                prompt_end,
            )
        })
    };
    // `prompt_tokens` becomes the full canonical conversation when the cache
    // plan rendered it (keeps the end-of-turn `conversation_tokens` bake and the
    // next turn's LCP byte-consistent). Otherwise keep the jinja/ChatFrame build.
    let prompt_tokens: Vec<u32> = match &cache_plan {
        Some(p) => p.rendered.clone(),
        None => prompt_tokens,
    };
    // Every context-fit decision below runs on this final prompt: a spliced
    // history (the exact tokens earlier turns generated) can render longer
    // than the cold re-encode, and `generate_spec` guards the final prompt.
    // An omitted client max_tokens fits the target context first (the same
    // budget the AR fallback would use), then the draft capacity decides
    // spec vs AR.
    let max_tokens = crate::common::fit_max_tokens(max_tokens, prompt_tokens.len(), admitted);
    // A conversation (cached prefix included) that cannot fit the admitted
    // context is refused here, before any allocation or route choice.
    if let Some(message) =
        crate::common::context_length_refusal(prompt_tokens.len(), max_tokens, admitted)
    {
        emit_active_attempt_error(stdout, Some(id), &message, "context_length", false, false);
        let _ = stdout.flush();
        return true;
    }
    let sampler = SamplerConfig {
        temperature: temp,
        top_p,
        repeat_penalty,
        repeat_window,
        presence_penalty,
        frequency_penalty,
        blocked_tokens: Vec::new(),
        top_k,
        min_p: Some(min_p),
    };
    // `None` only without a speculator (the spec route requires one).
    let (spec_config, spec_block_size) = m.speculator.as_deref().map_or((None, 0), |drafter| {
        let config = qwen_spec_config(
            m.arch_id,
            pp_mesh,
            !is_qwen4 && m.raon().is_some(),
            drafter,
            &gpu.arch,
            &sampler,
            request_seed,
            !stop.is_empty(),
            cactus_delta,
        );
        let width = if is_qwen4 {
            drafter.request_block_size(&config)
        } else {
            drafter.block_size()
        };
        (Some(config), width)
    });
    // Shared margin with the `generate_spec` hard guard below: prompt +
    // budget + one draft block must fit, so any request the loop would refuse
    // falls back to AR here instead of erroring after `gen_start`.
    if !spec_ctx_request_fits(
        prompt_tokens.len(),
        max_tokens,
        spec_block_size,
        spec_ctx_capacity,
    ) {
        emit_qwen_ar_info(
            stdout,
            id,
            &format!(
                "prompt={} + max_tokens={} exceeds {} draft ctx capacity {} — falling back to AR (identical output, slower)",
                prompt_tokens.len(),
                max_tokens,
                if spec_name == "mtp" { "MTP" } else { "DFlash" },
                spec_ctx_capacity
            ),
        );
        crate::engine::fell_back(
            id,
            crate::engine::Fallback::SpecToAr,
            "prompt + budget + one draft block exceed the drafter's context",
        );
        // The AR body below continues the live state.
        settle_deferred_spec_seed(m, gpu);
        return false;
    }
    // Whole-prompt reuse: only an advertised prompt-end payload of exactly this
    // prompt, over a retained conversation that begins with it, authorises
    // `start_pos == prompt.len()`. A request without a rendered history plans
    // no prefix hit but may still take this exact edge.
    let whole_prompt_hit = match &cache_plan {
        Some(p) => p.reuses_whole_prompt(),
        None => {
            !cache_disabled && prompt_end_exact(conversation_tokens, &prompt_tokens, prompt_end)
        }
    };
    // G12: native Qwen4 MTP / DFlash2, Raon DFlash2, and LLaMA / Qwen2 spec
    // routes on the engine loop when the flag is set and the load admits it;
    // a decline (nothing emitted) keeps the loop below.
    let engine_route = if is_qwen4 {
        Some(crate::ar::GenerationRoute::Qwen4Spec)
    } else if m.qwen35().is_some() && m.pp <= 1 && m.ep.is_none() {
        Some(crate::ar::GenerationRoute::QwenDflash)
    } else if m.raon().is_some() {
        Some(crate::ar::GenerationRoute::RaonSpec)
    } else if m.llama().is_some() {
        Some(crate::ar::GenerationRoute::LlamaSpec)
    } else if let Some(
        route @ (crate::ar::GenerationRoute::Qwen2Spec
        | crate::ar::GenerationRoute::MiniMaxSpec
        | crate::ar::GenerationRoute::LfmSpec),
    ) = crate::ar::active_generation_route()
    {
        Some(route)
    } else {
        None
    }
    .filter(|&route| crate::engine::runs_on_engine(route));
    if let (Some(config), Some(route)) = (spec_config, engine_route) {
        if route == crate::ar::GenerationRoute::QwenDflash {
            // Settle or drop any deferred terminal seed from a prior legacy
            // turn before the engine loop plans reuse against resident state.
            let _ = settle_deferred_spec_seed(m, gpu);
            let turn_boundary = m.tokenizer.as_ref().and_then(|tok| {
                hipfire_runtime::prompt_frame::user_turn_resume_boundary(
                    tok,
                    messages_history,
                    &prompt_tokens,
                )
            });
            if let Some(spec) = m.speculator.as_mut() {
                spec.set_turn_boundary(turn_boundary);
            }
        }
        let keep_all_eos = matches!(
            route,
            crate::ar::GenerationRoute::RaonSpec
                | crate::ar::GenerationRoute::LlamaSpec
                | crate::ar::GenerationRoute::Qwen2Spec
                | crate::ar::GenerationRoute::MiniMaxSpec
                | crate::ar::GenerationRoute::QwenDflash
                | crate::ar::GenerationRoute::LfmSpec
        );
        let mut eos = m.state.as_deref().map_or_else(Vec::new, |s| s.eos_ids());
        if !keep_all_eos {
            eos = vec![eos.first().copied().unwrap_or(0)];
        } else {
            if let Some(im_end) = im_end_token {
                if !eos.contains(&im_end) {
                    eos.push(im_end);
                }
            }
            if route == crate::ar::GenerationRoute::QwenDflash {
                if let Some(tok) = m.tokenizer.as_ref() {
                    for id in tok.terminator_ids() {
                        if !eos.contains(&id) {
                            eos.push(id);
                        }
                    }
                }
            }
        }
        let protocol = crate::engine::chatml::ChatMl {
            started_in_think,
            tools: tools.is_some(),
            stop,
            min_tokens,
            max_think_tokens,
            eos: &eos,
            skip_eos_commit: route == crate::ar::GenerationRoute::LfmSpec,
        };
        let request = crate::engine::run::Request {
            sampler,
            max_tokens,
            seed: request_seed as u32,
            opened: false,
            context_fit: false,
            spec: Some(crate::engine::spec::SpecRequest {
                config,
                stamp: qwen_spec_engine_done,
            }),
            // The drafter samples a speculative request and applies
            // `SpecRequestConfig::penalty_generated_only` itself.
            generated_only_penalties: false,
        };
        match crate::engine::run::run(
            m,
            gpu,
            stdout,
            id,
            route,
            &prompt_tokens,
            &protocol,
            request,
        ) {
            crate::engine::run::Outcome::Served => return true,
            crate::engine::run::Outcome::Declined(reason) => {
                crate::engine::fell_back(id, crate::engine::Fallback::EngineToLegacy, &reason);
            }
        }
    }
    // The previous turn's deferred terminal seed (`LoadedModel::spec_deferred_seed`):
    // a cold prefill resets the state the seed extends, so it is dropped unfed
    // and this prefill never waits for its forward; every reuse of the live
    // state (prefix hit, checkpoint resume, session plan) feeds it first,
    // before this request configures the speculator. A failed feed resets the
    // live state, and the plan below then falls back to a cold prefill.
    let live_state_survived = if whole_prompt_hit {
        // The restored payload overwrites the target and drafter state, so a
        // deferred terminal seed (it belongs to the superseded answer) is
        // dropped unfed rather than fed first.
        drop_deferred_spec_seed(m);
        true
    } else if session_reuse || cache_plan.as_ref().is_some_and(|p| p.cache_hit) {
        settle_deferred_spec_seed(m, gpu)
    } else {
        drop_deferred_spec_seed(m);
        true
    };
    // The next user turn's re-render diverges right after this prompt's assistant
    // opener when the prompt is user-terminated: tell the speculator so its prefill
    // snapshots the recurrent state there (and keeps it through tool-result turns).
    if !is_qwen4 {
        let turn_boundary = m.tokenizer.as_ref().and_then(|tok| {
            hipfire_runtime::prompt_frame::user_turn_resume_boundary(
                tok,
                messages_history,
                &prompt_tokens,
            )
        });
        if let Some(spec) = m.speculator.as_mut() {
            spec.set_turn_boundary(turn_boundary);
        }
    }
    let (mut prefill_tokens, mut prefill_start, mut cache_hit, mut cached_tokens_dflash): (
        Vec<u32>,
        usize,
        bool,
        usize,
    ) = match &cache_plan {
        Some(p) => (
            p.new_tokens.clone(),
            p.start_pos,
            p.cache_hit,
            p.cached_tokens,
        ),
        None if whole_prompt_hit => (Vec::new(), prompt_tokens.len(), true, prompt_tokens.len()),
        None => (prompt_tokens.clone(), 0, false, 0),
    };
    // A speculator that resumes from the target's session cache plans against
    // the full canonical prompt: the deepest reuse point (live state of this
    // conversation's previous turn, or a cold-exact snapshot) it can resume.
    // None survives a failed seed feed.
    let spec_session = match (m.state.as_deref(), m.speculator.as_deref()) {
        (Some(model), Some(spec)) if live_state_survived => {
            plan_spec_session(model, spec, &prompt_tokens)
        }
        _ => None,
    };
    if let Some((route, start)) = spec_session {
        let start_is_live = m
            .state
            .as_deref()
            .is_some_and(|s| s.session_plan_is_live(&prompt_tokens, route, start));
        trace_qwen4_session_plan(
            route,
            &m.conversation_tokens,
            &prompt_tokens,
            start,
            start_is_live,
        );
        prefill_start = start;
        prefill_tokens = prompt_tokens[start..].to_vec();
        cache_hit = start > 0;
        cached_tokens_dflash = start;
        // Host mirrors match the reused prefix; the model owns device state.
        if start > 0 {
            m.seq_pos = start;
            m.conversation_tokens.clear();
            m.conversation_tokens
                .extend_from_slice(&prompt_tokens[..start]);
        }
    }
    // A session-planned prefill restores inside the model, not through the
    // generic `spec.rewind_to` hook.
    let resume_from: Option<usize> = if spec_session.is_some() {
        None
    } else {
        cache_plan.as_ref().and_then(|p| p.resume_from)
    };
    let SpecPrefillPlan {
        tokens: prefill_tokens,
        start: prefill_start,
        cache_hit,
        cached_tokens: cached_tokens_dflash,
        resume_from,
    } = SpecPrefillPlan {
        tokens: prefill_tokens,
        start: prefill_start,
        cache_hit,
        cached_tokens: cached_tokens_dflash,
        resume_from,
    }
    .unless_live_state_lost(live_state_survived, &prompt_tokens);

    // ── Grammar-guided decoding setup (dflash path) ─────────────
    //
    // qwen35 enforces tool-call grammar POST-acceptance inside the emitter
    // (`Qwen35Emit::observe`); the emitter now extracts its own `ToolSchema`
    // list from the raw tool JSON inside `make_spec_emitter`. This wrapper only
    // honors the `HIPFIRE_QWEN35_GRAMMAR=0` kill-switch by setting
    // `enable_grammar=false` (empty schema ⇒ matcher inactive). Tools still
    // reach SpecEmit so ToolOutputRouter parses native XML; withholding them
    // used to leak `<tool_call>` as assistant content (Hermes never executed).
    // Qwen4 native MTP keeps the grammar off unconditionally: its AR producer
    // (`generate_qwen4_ar`) has no tool-call grammar, and a post-acceptance
    // reject would end an MTP turn the AR route continues — tools on the two
    // routes must commit the same greedy stream.
    let grammar_enabled = m.qwen4().is_none()
        && hipfire_runtime::prompt_frame::qwen35_grammar_on(
            hipfire_config::developer_var("HIPFIRE_QWEN35_GRAMMAR")
                .ok()
                .as_deref(),
            &m.model_path,
        );
    let emit_tools: Option<Vec<serde_json::Value>> = tools.map(|t| t.to_vec());

    // The decode core (slot guard, prefill, accept-window loop, bake, finish) is
    // the arch-generic `generate_spec`. This wrapper owns the qwen35/llama-specific
    // prologue (jinja/Plain render + LCP cache plan), the emitter recipe
    // (`EmitSpec::Qwen35`), and the epilogue (asst-turn cache store + `done`
    // envelope). A future ds4 wrapper (Phase 4 T4c-2) builds its DSML render +
    // ds4 cache plan + `EmitSpec::Deepseek4` and writes its own ds4 `done`.
    // The request's sampling (`spec_config`) reaches the speculator here.
    if let (Some(spec), Some(config)) = (m.speculator.as_mut(), spec_config) {
        spec.configure_request(config);
    }
    let prefill_tokens_full = prefill_tokens.len();
    // The Jinja prompt can open `<think>` without emitting that token during
    // generation. Prime both the client channel router and the speculative
    // think-budget tracker from the rendered tail, exactly as the AR path does.
    // Advertise semantic-v2 only when this turn's arch has a correlated
    // router-backed DFlash producer (qwen35 / qwen35-vl). Other arches still
    // use whole-output tool extraction and stay on legacy contract.
    crate::ar::emit_generation_start(
        crate::ar::active_generation_route().unwrap_or(crate::ar::GenerationRoute::QwenDflash),
        stdout,
        id,
        started_in_think,
    );
    let run = match generate_spec(
        m,
        gpu,
        stdout,
        id,
        prompt_tokens,
        prefill_tokens,
        prefill_start,
        cache_hit,
        resume_from,
        max_tokens,
        SpecEmitRequest {
            im_end: im_end_token,
            tools: emit_tools,
            enable_grammar: grammar_enabled,
            stop: stop.to_vec(),
            min_tokens,
            max_think: max_think_tokens,
            assistant_prefix: spec_assistant_prefix(started_in_think),
            think_mode: ThinkMode::NonThink,
            decoded_vocab: None,
            logprobs_top_k: None,
        },
        temp,
    ) {
        Some(r) => r,
        // Abort / error early-exit already wrote its own done/error envelope.
        None => {
            return true;
        }
    };
    debug_assert_eq!(run.prefill_tokens_len, prefill_tokens_full);

    // ── parse tool_calls + populate asst_turn_cache ──────────────
    //
    // Qwen DFlash/spec: terminal ToolCalls are held by generate_spec; the
    // producer-authorized visible channel + router finish drive release,
    // finish_reason, and cache store. Length without decoded EOT never
    // releases calls, but a complete call-less body stores. Other arches
    // keep whole-output extract.
    let tokenizer = m.tokenizer.as_ref().unwrap();
    let qwen_semantic_v2 = hipfire_loader::carrier_for(m.arch_id)
        .map(|c| c.caps().semantic_contract_version == Some(2))
        .unwrap_or(false);

    // Trim the trailing `<|im_end|>` + newline trailer from streamed_tokens so
    // the cached body slots cleanly between the assistant_prefix and the
    // im_end+nl trailer that `build_cached_history` re-adds on replay
    // (mirrors qwen35 cache writer).
    //
    // Only strip it when it IS the trailer. A turn cut short by max_tokens never
    // emitted `im_end`, so if its last token happens to be a newline that
    // newline is BODY: popping it made the replayed body one token shorter than
    // what KV holds, the re-added `im_end` then landed on the newline's slot, and
    // the LCP stopped one token before `prior_len` — turning a clean hit into a
    // checkpoint resume (measured: 29 s of re-prefill on a 16.5K turn).
    let nl_token = tokenizer.encode("\n");
    let nl_set: std::collections::HashSet<u32> = nl_token.iter().copied().collect();
    let cached_seq: Vec<u32> = qwen_dflash_cache_seq(&run.streamed_tokens, im_end_token, &nl_set);

    let tok_s = if run.total_s > 0.0 {
        run.generated as f64 / run.total_s
    } else {
        0.0
    };
    let decode_tok_s = if run.decode_s > 0.0 {
        run.generated as f64 / run.decode_s
    } else {
        0.0
    };
    // New-token count (not full rendered length) so the prefill rate reflects
    // actual work on a cache HIT/resume — matches every other path's numerator.
    let prefill_tok_s = if run.prefill_s > 0.0 {
        run.prefill_tokens_len as f64 / run.prefill_s
    } else {
        0.0
    };
    let tau = if run.spec_cycles > 0 {
        run.spec_accepted as f64 / run.spec_cycles as f64
    } else {
        0.0
    };
    if qwen_semantic_v2 {
        let eos = m
            .tokenizer
            .as_ref()
            .and_then(|t| t.special_token_id("<|endoftext|>"))
            .unwrap_or(0);
        // Prefer emitter-authoritative decoded EOT (split byte markers included);
        // fall back to token-id scan only when the producer left the flag unset.
        // SpecRun.semantic_stop (StopSequence/EOS/ThinkCap) also beats length at
        // the budget boundary — independent of decoded_eot (user stop may not
        // set that flag).
        let decoded_eot = run.finish.decoded_eot
            || qwen_dflash_decoded_eot_from_tokens(
                tokenizer,
                &run.streamed_tokens,
                eos,
                im_end_token,
            );
        let semantic_stop = run.semantic_stop.is_some();
        // A ctx-exhausted mid-loop break is a length stop even when the token
        // budget is unspent; a complete call-less body is still splice-safe.
        let hit_length_cap = run.ctx_exhausted
            || qwen_dflash_hit_length_cap(run.generated, max_tokens, decoded_eot, semantic_stop);
        // Prefer producer-visible channel; fall back to finish Token events.
        let visible = if !run.finish.visible_text.is_empty() {
            run.finish.visible_text.clone()
        } else {
            qwen_dflash_visible_from_finish(&run.finish)
        };
        let rolled_back = run
            .fail_closed_rollback
            .as_ref()
            .map(|ep| ep.rolled_back)
            .unwrap_or(false);
        let mut terminal = qwen_dflash_wire_terminal(
            &run.finish,
            hit_length_cap,
            run.grammar_violated,
            &visible,
            rolled_back,
        );
        // A stop sequence trims the answer, but the KV holds the stop text the
        // client never saw: never prime the asst-turn cache from it.
        if run.semantic_stop == Some(StopReason::StopSequence) {
            if let QwenDflashWireTerminal::Done { store_cache, .. } = &mut terminal {
                *store_cache = false;
            }
        }
        if run.finish.open_think && !hit_length_cap {
            // Tells `<|im_end|>` from `<|endoftext|>` (both EOS) in captures.
            eprintln!(
                "[open-think] id={id} route=spec model ended the turn inside reasoning; terminal token {:?}",
                run.streamed_tokens.last()
            );
        }
        match &terminal {
            QwenDflashWireTerminal::Malformed {
                message,
                class,
                retryable,
                rolled_back: _,
            } => {
                // Prefer the live epilogue from generate_spec (truthful rolled_back
                // + optional sync-failure context). Fall back to a no-GPU attest.
                let fallback = RollbackEpilogue {
                    rolled_back: false,
                    context: None,
                };
                let ep = run.fail_closed_rollback.as_ref().unwrap_or(&fallback);
                // emit_fail_closed_error appends ep.context when !rolled_back.
                emit_qwen_dflash_malformed_terminal(stdout, id, message, class, *retryable, ep);
                // Fail-closed: no done, no cache, no tool release.
                let _ = apply_turn_cache_action(
                    |_fp, _seq| {},
                    &qwen_dflash_cache_action(&terminal),
                    cached_seq,
                );
                return true;
            }
            QwenDflashWireTerminal::Done {
                finish_reason,
                release_tool_calls,
                store_cache,
                fingerprint_text: _,
                wire_tool_calls,
            } => {
                // Successful classify → stage exact pending done, then client
                // terminal handshake before any tool release / cache / done.
                let mut pending_done = qwen_dflash_done_value(
                    id,
                    run.generated,
                    (tok_s * 10.0).round() / 10.0,
                    run.prefill_tokens_len,
                    (run.prefill_s * 1000.0 * 10.0).round() / 10.0,
                    (prefill_tok_s * 10.0).round() / 10.0,
                    (decode_tok_s * 10.0).round() / 10.0,
                    (run.decode_s * 1000.0 * 10.0).round() / 10.0,
                    (run.prefill_s * 1000.0 * 10.0).round() / 10.0,
                    (tau * 100.0).round() / 100.0,
                    run.spec_cycles,
                    cached_tokens_dflash,
                    finish_reason,
                    active_attempt_id(),
                );
                spec_retire_done_fields(&mut pending_done, &run);
                if spec_name == "mtp" {
                    qwen_mtp_done_fields(
                        &mut pending_done,
                        run.spec_accepted,
                        m.speculator.as_ref().map(|s| s.request_stats()),
                    );
                }
                if spec_name == "dflash2" {
                    dflash_lookup_done_fields(
                        &mut pending_done,
                        m.speculator.as_ref().map(|s| s.request_stats()),
                    );
                }
                // Stage canonical calls before handshake so pure-tool HTTP
                // terminals are complete at commit_ready. Final done is identical.
                stage_terminal_tool_calls(&mut pending_done, finish_reason, wire_tool_calls);
                let decision = await_client_terminal_commit(stdout, id, &pending_done);
                let effects = decision.commit_effects(
                    *release_tool_calls && !wire_tool_calls.is_empty(),
                    *store_cache,
                );
                if !effects.emit_done {
                    let ep = spec_terminal_cancel_epilogue(m, gpu);
                    emit_spec_cancel_after_rollback(stdout, id, run.generated, &ep);
                    return true;
                }
                commit_session(m);
                // No post-commit tool_calls event; calls live on staged terminal.
                let mut action = qwen_dflash_cache_action(&terminal);
                action.store = effects.store_cache && action.store;
                if action.store {
                    if hipfire_config::developer_var("HIPFIRE_QWEN_CACHE_TRACE")
                        .ok()
                        .as_deref()
                        == Some("1")
                    {
                        eprintln!(
                            "[qwen-cache store dflash] fp_text.len={} tool_calls={} preview={:?}",
                            action.fingerprint_text.len(),
                            action.tool_calls.len(),
                            action.fingerprint_text.chars().take(60).collect::<String>(),
                        );
                    }
                    // Shared AR/spec value contract (`qwen_cached_turn_entry`);
                    // primer stays lookup-side.
                    let tok = m.tokenizer.as_ref().unwrap();
                    let _ = apply_turn_cache_action(
                        |fp, seq| {
                            let entry = qwen_cached_turn_entry(tok, seq, started_in_think);
                            if hipfire_config::developer_var("HIPFIRE_QWEN_CACHE_TRACE")
                                .ok()
                                .as_deref()
                                == Some("1")
                            {
                                eprintln!(
                                    "[qwen-cache store dflash] fp={:#018x} cached_seq={} span={}",
                                    fp,
                                    entry.content.as_ref().map_or(0, |c| c.token_ids.len()),
                                    entry.reasoning.is_some(),
                                );
                            }
                            m.asst_turn_cache.insert(fp, entry);
                        },
                        &action,
                        cached_seq,
                    );
                }
                crate::ar::emit_active_route_done_value(stdout, &pending_done);
            }
        }
    } else {
        // Legacy non-qwen DFlash: grammar / malformed is error-only — never
        // whole-output extract, release held calls, store cache, or emit
        // done. Prefer generate_spec's production epilogue so rolled_back +
        // sync-failure context stay truthful.
        if run.fail_closed_rollback.is_some() || run.grammar_violated {
            let fallback = RollbackEpilogue {
                rolled_back: false,
                context: None,
            };
            let ep = run.fail_closed_rollback.as_ref().unwrap_or(&fallback);
            let message = if run.grammar_violated {
                "grammar violation during speculative decode"
            } else if matches!(
                run.finish.finish_reason,
                "malformed_protocol" | "truncated_tool_call"
            ) {
                "malformed tool protocol"
            } else {
                "fail-closed speculative decode"
            };
            // emit_fail_closed_error appends ep.context when !rolled_back.
            emit_fail_closed_error(stdout, Some(id), message, "validation", false, ep);
            return true;
        }
        // Legacy non-qwen DFlash: whole-output extract + cache only on a safe
        // completed terminal. Length still emits finish_reason=length but must
        // not release held tool calls or store asst_turn_cache (partial/truncated
        // turns are not safe to prime). Fail-closed already returned above. A
        // turn that ended inside `<think>` is a reasoning-only stop: no calls,
        // no cache.
        let open_think = run.finish.open_think;
        let decoded_full = tokenizer.decode(&run.streamed_tokens);
        let emit_tool_calls = if open_think {
            Vec::new()
        } else {
            extract_tool_calls_from_text(&decoded_full)
        };
        // Semantic stop / decoded_eot at the budget boundary is stop/tool_calls,
        // not length — same rule as the qwen_semantic_v2 path.
        let hit_length_cap = run.ctx_exhausted
            || qwen_dflash_hit_length_cap(
                run.generated,
                max_tokens,
                run.finish.decoded_eot,
                run.semantic_stop.is_some(),
            );
        let finish_reason = if hit_length_cap {
            "length"
        } else if !emit_tool_calls.is_empty() {
            "tool_calls"
        } else {
            "stop"
        };
        // Prefer held finish ToolCalls when present; whole-output extract is fallback.
        let wire_calls = {
            let held = finish_summary_held_tool_calls(&run.finish);
            if !held.is_empty() {
                held
            } else {
                emit_tool_calls
            }
        };
        let mut pending_done = serde_json::json!({
            "type": "done",
            "id": id,
            "tokens": run.generated,
            "tok_s": (tok_s * 10.0).round() / 10.0,
            "prefill_tokens": run.prefill_tokens_len,
            "prefill_ms": ((run.prefill_s * 1000.0) * 10.0).round() / 10.0,
            "prefill_tok_s": (prefill_tok_s * 10.0).round() / 10.0,
            "decode_tok_s": (decode_tok_s * 10.0).round() / 10.0,
            "decode_ms": ((run.decode_s * 1000.0) * 10.0).round() / 10.0,
            "ttft_ms": ((run.prefill_s * 1000.0) * 10.0).round() / 10.0,
            "dflash": true,
            "tau": (tau * 100.0).round() / 100.0,
            "cycles": run.spec_cycles,
            "cached_tokens": cached_tokens_dflash,
            "finish_reason": finish_reason,
            "attempt_id": active_attempt_id(),
        });
        spec_retire_done_fields(&mut pending_done, &run);
        if spec_name == "mtp" {
            qwen_mtp_done_fields(
                &mut pending_done,
                run.spec_accepted,
                m.speculator.as_ref().map(|s| s.request_stats()),
            );
        }
        if spec_name == "dflash2" {
            dflash_lookup_done_fields(
                &mut pending_done,
                m.speculator.as_ref().map(|s| s.request_stats()),
            );
        }
        stage_terminal_tool_calls(&mut pending_done, finish_reason, &wire_calls);
        let decision = await_client_terminal_commit(stdout, id, &pending_done);
        let intended_release = finish_reason == "tool_calls" && !wire_calls.is_empty();
        let cache_action = legacy_asst_turn_action(
            hit_length_cap,
            open_think,
            started_in_think,
            &decoded_full,
            &wire_calls,
        );
        let intended_store = cache_action.store && !cached_seq.is_empty();
        let effects = decision.commit_effects(intended_release, intended_store);
        if !effects.emit_done {
            let ep = spec_terminal_cancel_epilogue(m, gpu);
            emit_spec_cancel_after_rollback(stdout, id, run.generated, &ep);
            return true;
        }
        commit_session(m);
        // Safe stop/tool_calls only (see legacy_asst_turn_action); Abort suppressed above.
        if effects.store_cache {
            store_legacy_asst_turn(m, &cache_action, cached_seq);
        }
        crate::ar::emit_active_route_done_value(stdout, &pending_done);
    }
    let _ = stdout.flush();
    // Per-request debug summary (stderr → serve.log): active drafter, τ, tok/s.
    let drafter = m.speculator.as_ref().map(|s| s.name()).unwrap_or("none");
    let retired = run
        .spec_retired_at
        .map(|at| format!(", retired to AR at {at} for {} tok", run.ar_steps))
        .unwrap_or_default();
    eprintln!(
        "[req {id}] drafter={drafter} tau={tau:.2} tok/s={decode_tok_s:.1} decode ({} tok, {} windows{retired})",
        run.generated, run.spec_cycles
    );
    true
}

/// Spec → AR retirement on the `done` envelope: `spec_retired` /
/// `spec_retired_at` (the first retirement) when the request retired,
/// `ar_tokens` (every AR token: calibration, probes and retired tokens) when
/// any ran, and the driver-owned floor's `floor` object. `cycles`/`tau` cover
/// the spec windows only.
fn spec_retire_done_fields(done: &mut serde_json::Value, run: &SpecRun) {
    if let Some(at) = run.spec_retired_at {
        done["spec_retired"] = serde_json::Value::Bool(true);
        done["spec_retired_at"] = serde_json::json!(at);
    }
    if run.spec_retired_at.is_some() || run.ar_steps > 0 {
        done["ar_tokens"] = serde_json::json!(run.ar_steps);
    }
    if let Some(floor) = &run.floor {
        done["floor"] = floor.clone();
    }
}

/// The Qwen speculator's request configuration: the request's sampler and
/// seed, installed once before the windows (greedy, temperature 0, is
/// unchanged). ngram-mod takeovers ride every native MTP request the
/// producer can verify when `speculation.mtp_ngram` (env HIPFIRE_MTP_NGRAM)
/// resolves on for this model and GPU (`auto`, the default, arms native
/// Qwen4 MTP on gfx1151/gfx1201 only), never under a pipeline mesh. A stop
/// sequence can end a native Qwen4 window strictly inside it: the drafter
/// then keeps its pre-window snapshots reopenable for
/// `repair_terminal_prefix`. Raon's AR producer penalizes generated tokens
/// only (`penalty_generated_only`); the speculative route follows. The Qwen
/// spec routes emit no logprobs. The caller names the load's facts
/// (`arch_id`, `pp_mesh`, `penalty_generated_only`), so the engine route
/// reaches no bundle downcast.
#[allow(clippy::too_many_arguments)]
pub(crate) fn qwen_spec_config(
    arch_id: u32,
    pp_mesh: bool,
    penalty_generated_only: bool,
    drafter: &dyn Speculator,
    gpu_arch: &str,
    sampler: &SamplerConfig,
    seed: u64,
    stop_sequences: bool,
    cactus_delta: f32,
) -> SpecRequestConfig {
    let mtp = drafter.name() == "mtp";
    SpecRequestConfig {
        temp: sampler.temperature,
        top_p: sampler.top_p,
        top_k: sampler.top_k,
        min_p: sampler.min_p.unwrap_or(0.0),
        cactus_delta,
        rng_seed: seed,
        allow_ngram_modifier: mtp
            && !pp_mesh
            && hipfire_config::mtp_ngram_enabled_for_arch(arch_id, gpu_arch),
        repeat_penalty: sampler.repeat_penalty,
        repeat_window: sampler.repeat_window,
        presence_penalty: sampler.presence_penalty,
        frequency_penalty: sampler.frequency_penalty,
        stop_sequences,
        logprobs: false,
        penalty_generated_only,
    }
}

/// The Qwen spec route's speculative `done` fields for an engine-loop
/// request, as the legacy wrapper writes them: `dflash`, `tau` (accepted
/// drafts per window), `cycles` (windows), the retirement fields and, for
/// native MTP, [`qwen_mtp_done_fields`].
pub(crate) fn qwen_spec_engine_done(
    done: &mut serde_json::Value,
    s: &crate::engine::spec::SpecDone,
) {
    let t = &s.tally;
    let tau = if t.windows > 0 {
        t.accepted as f64 / t.windows as f64
    } else {
        0.0
    };
    done["dflash"] = true.into();
    done["tau"] = ((tau * 100.0).round() / 100.0).into();
    done["cycles"] = t.windows.into();
    if let Some(at) = t.retired_at {
        done["spec_retired"] = true.into();
        done["spec_retired_at"] = at.into();
    }
    if t.retired_at.is_some() || t.ar_steps > 0 {
        done["ar_tokens"] = t.ar_steps.into();
    }
    if s.drafter == "mtp" {
        qwen_mtp_done_fields(done, t.accepted, s.stats);
    }
    if let Some(floor) = &s.floor {
        done["floor"] = floor.clone();
    }
}

/// Break-even line of the spec → AR retirement policy: `HIPFIRE_SPEC_RETIRE`
/// (`raw`) when set (see [`hipfire_runtime::spec_retire::parse_break_even`]),
/// else the drafter's measured line (`drafter`), else the shared default. A
/// malformed value turns retirement off and says so, rather than guessing a
/// line.
pub(crate) fn spec_retire_break_even(
    raw: Option<&str>,
    drafter: Option<hipfire_runtime::spec_retire::BreakEven>,
) -> Option<hipfire_runtime::spec_retire::BreakEven> {
    match hipfire_runtime::spec_retire::parse_break_even(raw) {
        Ok(parsed) => hipfire_runtime::spec_retire::resolve_break_even(parsed, drafter),
        Err(e) => {
            eprintln!("[spec-retire] {e}; retirement off");
            None
        }
    }
}

/// Who decides speculate-vs-AR, as the driver reads
/// [`hipfire_runtime::spec::FloorControl`] at request start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FloorOwner {
    Unsupported,
    Producer,
    Driver,
}

/// The speculate-vs-AR policy of one request (the `done` object's `policy`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum SpecFloorPolicy {
    /// Never retires.
    Off,
    /// The count-based [`hipfire_runtime::spec_retire::SpecRetire`] line.
    CountsLine(hipfire_runtime::spec_retire::BreakEven),
    /// The driver floor: token counts judged on the load's frozen snapshot
    /// (`counts-pinned`), from the request's first window. Wall time never
    /// reaches a decision.
    Floor(hipfire_runtime::spec_prices::PinnedPrices),
}

impl SpecFloorPolicy {
    pub(crate) fn name(&self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::CountsLine(_) => "counts-line",
            Self::Floor(_) => "counts-pinned",
        }
    }

    /// The driver-owned floor decides.
    pub(crate) fn driver(&self) -> bool {
        matches!(self, Self::Floor(_))
    }
}

/// Request-start policy (SPEC-AR-FLOOR §7.3 contract 7 as amended by §7.10
/// and §7.11). `armed`: the retire policy may arm at all (greedy, or a
/// sampled AR step, on a speculator with an AR step). `line`: the count line
/// ([`spec_retire_break_even`]; `None` never retires). `retire_env`:
/// `HIPFIRE_SPEC_RETIRE` is set (today's count path, verbatim). `snapshot`:
/// the driver floor's frozen load prices. A wire seed is not an input: a
/// seeded and an unseeded request take the same path in every load state.
pub(crate) fn select_spec_floor_policy(
    owner: FloorOwner,
    armed: bool,
    retire_env: bool,
    line: Option<hipfire_runtime::spec_retire::BreakEven>,
    snapshot: Option<hipfire_runtime::spec_prices::PinnedPrices>,
) -> SpecFloorPolicy {
    let counts = line.map_or(SpecFloorPolicy::Off, SpecFloorPolicy::CountsLine);
    match owner {
        // The producer decides inside its own step: no retire policy.
        FloorOwner::Producer => SpecFloorPolicy::Off,
        _ if !armed => SpecFloorPolicy::Off,
        FloorOwner::Unsupported => counts,
        FloorOwner::Driver if retire_env => counts,
        // A load without a snapshot (its calibration could not run or
        // failed) keeps the count line.
        FloorOwner::Driver => snapshot.map_or(counts, SpecFloorPolicy::Floor),
    }
}

/// The AR executor key of the coming request: the replay transport and the
/// controller's class (HIP route, fallen back, or the retained route at any
/// stage). The retained route's recording stages are one class, so its
/// first-request warmup does not clear the load's price cells.
pub(crate) fn spec_floor_route_key(
    gpu: &rdna_compute::Gpu,
) -> hipfire_runtime::spec_prices::ArRouteKey {
    use rdna_compute::replay::ReplayState;
    let class = match gpu.replay.state() {
        ReplayState::Hip => 0,
        ReplayState::Fallback => 1,
        ReplayState::Armed
        | ReplayState::RecordingWarmup
        | ReplayState::Captured
        | ReplayState::ShadowValidated
        | ReplayState::Ready => 2,
    };
    hipfire_runtime::spec_prices::ArRouteKey::new(class, gpu.replay.uses_pm4_transport())
}

/// AR tokens after a speculative window that are never a load price: they
/// still pay tape capture or HIP-graph re-capture (the second carried 2–4 ms
/// on the R9700 HIP-graph route, SPEC-AR-FLOOR §7.10 rule 6).
pub(crate) const SPEC_FLOOR_UNPRICED_AR: usize = 2;

/// Verified rows of a finished window for the driver floor and the load's
/// price cells (0 for an AR token). A `FloorControl::Driver` speculator
/// reports its verified rows as `SpecStep::proposed`: the qwen35 DFlash
/// step's `drafted` is `[seed, d1..d(B-1)]`, so a full block is `B` rows,
/// the `full_rows` its `DriverFloor` prices by.
pub(crate) fn spec_floor_rows(ar_step: bool, proposed: usize) -> usize {
    if ar_step {
        0
    } else {
        proposed
    }
}

/// One observed window's loop-to-loop wall time `us` into the load's price
/// cells: a speculative window of `rows` verified rows, or an AR token
/// (`rows == 0`) after `ar_run` earlier AR tokens of its run. The caller
/// passes only steady windows that paid no first-use cost; the first
/// [`SPEC_FLOOR_UNPRICED_AR`] AR tokens of a run are never a price.
pub(crate) fn spec_floor_record_price(
    df: &mut hipfire_runtime::spec::DriverFloor,
    rows: usize,
    ctx: usize,
    us: f32,
    ar_run: usize,
) {
    if rows > 0 {
        df.prices.record_window(rows, ctx, us);
    } else if ar_run >= SPEC_FLOOR_UNPRICED_AR {
        df.prices.record_ar(ctx, us);
    }
}

/// A finished window waiting for its wall time (the next loop mark).
#[derive(Clone, Copy, Debug)]
struct SpecFloorPending {
    obs: hipfire_runtime::spec_economics::FloorObservation,
    /// Position before the window (its price bucket).
    ctx: usize,
    /// Position after it.
    end: usize,
    /// No forced tokens, prefix repair or realign ran: a load price sample.
    steady: bool,
}

/// One request's driver-floor bookkeeping: loop-to-loop timing (load prices
/// for reports only), the pending observation, the think-close re-arm, the
/// schedule and the `done` counters. The floor and price cells live in the
/// speculator's [`DriverFloor`] (passed per call).
///
/// [`DriverFloor`]: hipfire_runtime::spec::DriverFloor
#[derive(Debug)]
pub(crate) struct SpecFloorRun {
    pub(crate) policy: SpecFloorPolicy,
    think_close: Option<u32>,
    rearm_due: bool,
    rearmed: bool,
    mark: Option<Instant>,
    /// The load's first-use marker at the last loop mark.
    first_use: Option<rdna_compute::FirstUseMarker>,
    pending: Option<SpecFloorPending>,
    /// AR tokens observed since the last speculative window.
    ar_run: usize,
    reentries: usize,
    retires: usize,
    rearms: usize,
    observed_windows: usize,
    cold_windows: usize,
    observed_wall_us: f64,
    observed_priced_us: f64,
    spec_wall_us: f64,
    spec_settled: usize,
    pub(crate) retired_at: Option<usize>,
    /// Planned actions, run-length: (speculative, count).
    schedule: Vec<(bool, usize)>,
    /// Judged checkpoints with the position after their window.
    checkpoints: Vec<(usize, hipfire_runtime::spec_economics::FixedCheckpoint)>,
}

impl SpecFloorRun {
    pub(crate) fn new(policy: SpecFloorPolicy, think_close: Option<u32>) -> Self {
        Self {
            policy,
            think_close,
            rearm_due: false,
            rearmed: false,
            mark: None,
            first_use: None,
            pending: None,
            ar_run: 0,
            reentries: 0,
            retires: 0,
            rearms: 0,
            observed_windows: 0,
            cold_windows: 0,
            observed_wall_us: 0.0,
            observed_priced_us: 0.0,
            spec_wall_us: 0.0,
            spec_settled: 0,
            retired_at: None,
            schedule: Vec::new(),
            checkpoints: Vec::new(),
        }
    }

    /// Request start: reset the floor and pin it from the load's frozen
    /// snapshot. The schedule and checkpoint storage is reserved here, never
    /// per token.
    pub(crate) fn start(&mut self, df: &mut hipfire_runtime::spec::DriverFloor) {
        let SpecFloorPolicy::Floor(pinned) = self.policy else {
            return;
        };
        df.floor.reset_fixed();
        df.floor.pin_fixed(&pinned);
        self.schedule.reserve(16);
        self.checkpoints.reserve(16);
    }

    /// The loop mark of the next window: observe the previous window, feed
    /// its loop-to-loop wall time to the load's price cells, then apply a
    /// think-close re-arm it carried. `first_use` is the load's marker now: a
    /// window across which it changed paid first-use cost (kernel bind or
    /// JIT, tape record or re-arm) and is never a load price, nor is the
    /// load's first window at its row count. Returns the position of a
    /// retirement this observation caused, and whether the speculator's
    /// epoch must re-arm.
    pub(crate) fn mark(
        &mut self,
        df: &mut hipfire_runtime::spec::DriverFloor,
        now: Instant,
        first_use: rdna_compute::FirstUseMarker,
    ) -> (Option<usize>, bool) {
        let previous = self.mark.replace(now);
        let paid = self
            .first_use
            .replace(first_use)
            .is_some_and(|before| before != first_use);
        let retired = match (self.pending.take(), previous) {
            (Some(pending), Some(at)) => {
                let us = now.saturating_duration_since(at).as_secs_f64() * 1e6;
                self.observe(df, pending, us as f32, paid)
            }
            _ => None,
        };
        let rearm = std::mem::take(&mut self.rearm_due);
        if rearm {
            df.floor.rearm_fixed();
            self.rearms += 1;
        }
        (retired, rearm)
    }

    /// The floor counts the window; its wall time `us` goes only to the
    /// load's price cells (reports) and the report.
    fn observe(
        &mut self,
        df: &mut hipfire_runtime::spec::DriverFloor,
        pending: SpecFloorPending,
        us: f32,
        paid: bool,
    ) -> Option<usize> {
        use hipfire_runtime::spec_economics::Action;
        let obs = pending.obs;
        let ar = matches!(obs.action, Action::ArSynced | Action::ArHeadFree);
        let cold = df.first_use(obs.rows) | paid;
        self.observed_windows += 1;
        self.cold_windows += usize::from(cold);
        self.observed_wall_us += f64::from(us);
        if !ar {
            self.spec_wall_us += f64::from(us);
            self.spec_settled += obs.settled;
        }
        if let SpecFloorPolicy::Floor(pinned) = self.policy {
            self.observed_priced_us += f64::from(if ar {
                pinned.ar_us
            } else {
                pinned.window(obs.rows)
            });
        }
        let was_retired = df.floor.retired();
        df.floor.observe_fixed(obs);
        self.checkpoints
            .extend(df.floor.fixed_checkpoints().map(|c| (pending.end, c)));
        if pending.steady && !cold {
            spec_floor_record_price(df, obs.rows, pending.ctx, us, self.ar_run);
        }
        self.ar_run = if ar { self.ar_run + 1 } else { 0 };
        let retired = df.floor.retired();
        self.reentries += usize::from(was_retired && !retired);
        (!was_retired && retired).then(|| {
            self.retires += 1;
            self.retired_at.get_or_insert(pending.end);
            pending.end
        })
    }

    /// The next window's action, extending the schedule.
    pub(crate) fn plan(
        &mut self,
        df: &mut hipfire_runtime::spec::DriverFloor,
        width: usize,
    ) -> hipfire_runtime::spec_economics::Action {
        use hipfire_runtime::spec_economics::Action;
        let action = df.floor.plan_fixed(width);
        let spec = matches!(action, Action::Native(_) | Action::Interleaved);
        match self.schedule.last_mut() {
            Some((kind, count)) if *kind == spec => *count += 1,
            _ => self.schedule.push((spec, 1)),
        }
        action
    }

    /// The window planned at the last mark finished: `settled` tokens
    /// consumed (after any repair) of `rows` verified rows, from `ctx` to
    /// `end`. A newly emitted think-close among the consumed tokens re-arms
    /// the floor once per request, after this window is observed.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn window_done(
        &mut self,
        action: hipfire_runtime::spec_economics::Action,
        settled: usize,
        rows: usize,
        ctx: usize,
        end: usize,
        steady: bool,
        consumed: &[u32],
    ) {
        self.pending = Some(SpecFloorPending {
            obs: hipfire_runtime::spec_economics::FloorObservation {
                action,
                settled,
                rows,
            },
            ctx,
            end,
            steady,
        });
        if !self.rearmed
            && self
                .think_close
                .is_some_and(|close| consumed.contains(&close))
        {
            self.rearmed = true;
            self.rearm_due = true;
        }
    }

    /// The planned actions run-length encoded: `s8,a6,s112` (speculative
    /// windows, AR tokens).
    fn schedule_string(&self) -> String {
        let mut out = String::new();
        for (i, &(spec, count)) in self.schedule.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push(if spec { 's' } else { 'a' });
            out.push_str(&count.to_string());
        }
        out
    }

    /// The `done` envelope's `floor` object, built once at request end. A
    /// driver-owned speculator's (`df`) also names where its load's prices
    /// came from: `load-calibrated`, `cache` (the install's snapshot store),
    /// or `count-line` for a load without a snapshot.
    pub(crate) fn report(
        &self,
        df: Option<&hipfire_runtime::spec::DriverFloor>,
    ) -> serde_json::Value {
        let mut report = serde_json::json!({ "policy": self.policy.name() });
        if let Some(df) = df {
            report["source"] = serde_json::json!(df
                .snapshot()
                .map_or("count-line", |(_, source)| source.name()));
        }
        let (SpecFloorPolicy::Floor(pinned), Some(df)) = (self.policy, df) else {
            return report;
        };
        let round = |value: f64, scale: f64| (value * scale).round() / scale;
        let checkpoints: Vec<serde_json::Value> = self
            .checkpoints
            .iter()
            .map(|&(position, c)| {
                serde_json::json!({
                    "position": position,
                    "windows": c.windows,
                    "block": c.block,
                    "settled": c.settled,
                    "break_even": c.priced.map(|(sum, _)| round(sum, 1000.0)),
                    "line": c.priced.map(|(_, line)| round(line, 1000.0)),
                    "decision": if c.retired {
                        "retire"
                    } else if c.fails {
                        "fail"
                    } else if c.priced.is_none() {
                        "unpriced"
                    } else {
                        "keep"
                    },
                })
            })
            .collect();
        report["ar_us"] = serde_json::json!(round(f64::from(pinned.ar_us), 10.0));
        report["break_even"] = serde_json::json!(df
            .floor
            .fixed_break_even(df.prices.full_rows())
            .map(|b| round(b, 1000.0)));
        report["spec_us_per_token"] = serde_json::json!((self.spec_settled > 0)
            .then(|| round(self.spec_wall_us / self.spec_settled as f64, 10.0)));
        report["reentries"] = serde_json::json!(self.reentries);
        report["retires"] = serde_json::json!(self.retires);
        report["rearms"] = serde_json::json!(self.rearms);
        report["observed_windows"] = serde_json::json!(self.observed_windows);
        report["cold_windows"] = serde_json::json!(self.cold_windows);
        report["observed_wall_us"] = serde_json::json!(round(self.observed_wall_us, 10.0));
        report["observed_priced_us"] = serde_json::json!(round(self.observed_priced_us, 10.0));
        report["schedule"] = serde_json::json!(self.schedule_string());
        report["checkpoints"] = serde_json::Value::Array(checkpoints);
        report
    }
}

#[cfg(test)]
mod spec_floor_driver_tests {
    use super::*;
    use hipfire_runtime::spec::DriverFloor;
    use hipfire_runtime::spec_economics::{Action, FixedFloor};
    use hipfire_runtime::spec_prices::{PinnedPrices, LOAD_PRICE_WINDOW_ROWS};
    use hipfire_runtime::spec_retire::DEFAULT_BREAK_EVEN;
    use std::time::Duration;

    /// 75 ms full block, 20 ms AR: b = 3.75.
    fn pinned() -> PinnedPrices {
        let mut window_us = [0.0; LOAD_PRICE_WINDOW_ROWS + 1];
        window_us[16] = 75_000.0;
        PinnedPrices {
            ar_us: 20_000.0,
            window_us,
            full_rows: 16,
        }
    }

    #[test]
    fn policy_selection_truth_table() {
        use FloorOwner::*;
        let line = Some(DEFAULT_BREAK_EVEN);
        let counts = SpecFloorPolicy::CountsLine(DEFAULT_BREAK_EVEN);
        let pin = SpecFloorPolicy::Floor(pinned());
        let off = SpecFloorPolicy::Off;
        let snap = Some(pinned());
        // (owner, armed, HIPFIRE_SPEC_RETIRE set, line, snapshot) -> policy.
        // No seed column: a seeded request takes the unseeded one's path.
        let table = [
            (Driver, true, false, line, snap, pin),
            // A load whose calibration could not run keeps the count line.
            (Driver, true, false, line, None, counts),
            (Driver, true, true, line, None, counts),
            (Driver, true, true, line, snap, counts),
            // HIPFIRE_SPEC_RETIRE=0 (or malformed): never retire.
            (Driver, true, true, None, snap, off),
            (Driver, true, false, None, None, off),
            (Driver, false, false, line, None, off),
            (Driver, false, false, None, snap, off),
            (Unsupported, true, false, line, None, counts),
            (Unsupported, true, false, line, snap, counts),
            (Unsupported, true, true, line, None, counts),
            (Unsupported, true, true, None, None, off),
            (Unsupported, false, false, line, None, off),
            (Producer, true, false, line, None, off),
            (Producer, true, true, line, snap, off),
            (Producer, false, false, line, None, off),
        ];
        for (owner, armed, env, line, snapshot, want) in table {
            let got = select_spec_floor_policy(owner, armed, env, line, snapshot);
            assert_eq!(got, want, "{owner:?} armed={armed} env={env} {snapshot:?}");
        }
        assert!(pin.driver());
        assert!(!counts.driver() && !off.driver());
        assert_eq!(
            (pin.name(), counts.name(), off.name()),
            ("counts-pinned", "counts-line", "off")
        );
    }

    thread_local! {
        static LOGGED: std::cell::RefCell<Vec<String>> = std::cell::RefCell::new(Vec::new());
    }

    fn capture(line: &str) {
        LOGGED.with(|lines| lines.borrow_mut().push(line.to_string()));
    }

    fn logged_driver() -> DriverFloor {
        LOGGED.with(|lines| lines.borrow_mut().clear());
        let mut df = DriverFloor::new(16, false);
        df.floor = FixedFloor::fixed().with_call_log_to("T", "driver-test", true, capture);
        df
    }

    fn observed_settled() -> Vec<String> {
        LOGGED.with(|lines| {
            lines
                .borrow()
                .iter()
                .filter(|line| line.contains("\"op\":\"observe_fixed\""))
                .map(|line| {
                    let at = line.find("\"settled\":").expect("settled field") + 10;
                    line[at..].split(',').next().unwrap().to_string()
                })
                .collect()
        })
    }

    /// A warm load's first-use marker (`kernels` bumped by a bind or JIT).
    fn marker(kernels: usize) -> rdna_compute::FirstUseMarker {
        rdna_compute::FirstUseMarker {
            kernels,
            recorded_launches: 0,
            graph_blobs: 0,
            replay_state: rdna_compute::replay::ReplayState::Ready,
        }
    }

    /// One scripted request on `df` from position 100: `loops` loop marks,
    /// speculative window `i` settling `settled(i)` of 16 rows, every action
    /// taking `ms(action, i)` of wall time (`i` counts that kind).
    fn scripted(
        df: &mut DriverFloor,
        policy: SpecFloorPolicy,
        loops: usize,
        settled: impl Fn(usize) -> usize,
        ms: impl Fn(bool, usize) -> f64,
    ) -> SpecFloorRun {
        let mut run = SpecFloorRun::new(policy, None);
        run.start(df);
        let mut now = Instant::now();
        let (mut spec, mut ar, mut position) = (0, 0, 100);
        for _ in 0..loops {
            run.mark(df, now, marker(0));
            let action = run.plan(df, 15);
            let is_spec = matches!(action, Action::Native(_));
            let i = if is_spec { spec } else { ar };
            now += Duration::from_secs_f64(ms(is_spec, i) / 1e3);
            let (tokens, rows) = if is_spec { (settled(spec), 16) } else { (1, 0) };
            if is_spec {
                spec += 1;
            } else {
                ar += 1;
            }
            run.window_done(
                action,
                tokens,
                rows,
                position,
                position + tokens,
                true,
                &[1],
            );
            position += tokens;
        }
        run
    }

    /// The 89 speculative windows of the X6 reasoning request (XTX
    /// `qwen3.8:27b-mq3-xt`, `humaneval_0_has_close_elements`, reasoning on),
    /// in order, from the arrival timeline of the S2a candidate `3cc6e0b22e`
    /// (`gates/reports/TL-xtx.md`, request `w1`).
    const X6_WINDOWS: [usize; 89] = [
        3, 2, 1, 3, 7, 2, 2, 4, 10, 12, 16, 16, 16, 13, 4, 2, 3, 2, 2, 6, 5, 2, 1, 8, 7, 5, 4, 1,
        2, 2, 2, 1, 2, 2, 2, 3, 2, 4, 1, 4, 3, 1, 11, 1, 1, 1, 6, 2, 4, 2, 14, 16, 13, 7, 1, 6, 3,
        4, 1, 2, 1, 1, 5, 1, 3, 2, 3, 4, 5, 7, 5, 1, 3, 5, 5, 10, 1, 7, 2, 1, 1, 2, 5, 3, 9, 14, 7,
        16, 1,
    ];

    /// The X6 shape on XTX `mq3-xt` PM4 prices (76 ms window, 17.45 ms AR):
    /// a 1022-token request whose speculative windows settle [`X6_WINDOWS`]
    /// in order (cycled), with the think-close among the tokens of the 9th
    /// window, every action taking `ms(speculative, i)`. Returns the
    /// schedule, the judged checkpoints and the first retirement.
    fn x6_like(
        ms: impl Fn(bool, usize) -> f64,
    ) -> (
        String,
        Vec<(usize, hipfire_runtime::spec_economics::FixedCheckpoint)>,
        Option<usize>,
        usize,
    ) {
        const CLOSE: u32 = 9;
        let mut window_us = [0.0; LOAD_PRICE_WINDOW_ROWS + 1];
        window_us[16] = 76_000.0;
        let pinned = PinnedPrices {
            ar_us: 17_450.0,
            window_us,
            full_rows: 16,
        };
        let mut df = logged_driver();
        let mut run = SpecFloorRun::new(SpecFloorPolicy::Floor(pinned), Some(CLOSE));
        run.start(&mut df);
        let mut now = Instant::now();
        let (mut spec, mut ar, mut generated) = (0, 0, 1);
        while generated < 1022 {
            run.mark(&mut df, now, marker(0));
            let action = run.plan(&mut df, 15);
            let is_spec = matches!(action, Action::Native(_));
            now += Duration::from_secs_f64(ms(is_spec, if is_spec { spec } else { ar }) / 1e3);
            let (tokens, rows) = if is_spec {
                (X6_WINDOWS[spec % X6_WINDOWS.len()], 16)
            } else {
                (1, 0)
            };
            let consumed: &[u32] = if is_spec && spec == 8 { &[CLOSE] } else { &[1] };
            if is_spec {
                spec += 1;
            } else {
                ar += 1;
            }
            let at = 174 + generated;
            run.window_done(action, tokens, rows, at, at + tokens, true, consumed);
            generated += tokens;
        }
        (
            run.schedule_string(),
            run.checkpoints.clone(),
            run.retired_at,
            run.rearms,
        )
    }

    #[test]
    fn an_x6_like_request_has_one_schedule_whatever_the_wall_clock() {
        // S2a-3 gave 2 of 16 X6 requests a third text: their schedule moved
        // with window wall times. On the count rule the recorded X6 counts
        // give one schedule for a fast, a slow and a jittered wall clock.
        let steady = x6_like(|spec, _| if spec { 77.0 } else { 17.5 });
        let slow = x6_like(|spec, _| if spec { 160.0 } else { 40.0 });
        let jitter = x6_like(|spec, i| {
            let wobble = ((i * 7919) % 13) as f64;
            if spec {
                60.0 + 3.0 * wobble
            } else {
                12.0 + wobble
            }
        });
        assert_eq!(steady, slow);
        assert_eq!(steady, jitter);
        assert_eq!(steady.3, 1, "the think-close re-arms once");
        assert!(!steady.1.is_empty(), "checkpoints were judged");
    }

    /// The incumbent's first 40 windows of the G19R requests on the R9700
    /// `qwen3.8:27b` (`prose_river_short` and `fiction_lighthouse`, gate 20).
    const G19R_RIVER: [usize; 40] = [
        1, 2, 2, 2, 2, 5, 2, 2, 3, 1, 2, 3, 2, 1, 2, 2, 2, 3, 2, 2, 3, 3, 3, 4, 2, 1, 1, 1, 2, 3,
        1, 5, 2, 1, 1, 1, 3, 2, 2, 1,
    ];
    const G19R_LIGHTHOUSE: [usize; 40] = [
        1, 2, 1, 4, 1, 2, 2, 3, 5, 1, 2, 2, 5, 1, 3, 3, 4, 1, 2, 1, 1, 1, 3, 2, 1, 2, 1, 3, 8, 8,
        5, 1, 1, 8, 8, 3, 4, 3, 1, 3,
    ];

    /// One request on a 16-row DFlash load, driven the way `generate_spec`
    /// drives it: route key and policy at request start, then per loop the
    /// mark, the plan and the window with the verified rows a DFlash step
    /// reports (`drafted = [seed, d1..d15]`: 16; every 9th window a 12-row
    /// lookup Tail). Windows take `window_ms` (6 ms less at 12 rows); AR
    /// tokens 23.4 ms, the first two after a window 26 ms.
    fn load_request(df: &mut DriverFloor, counts: &[usize], window_ms: f64) -> serde_json::Value {
        use hipfire_runtime::spec_prices::ArRouteKey;
        df.prices.set_route(ArRouteKey::new(2, true));
        let start = 100;
        let policy = select_spec_floor_policy(
            FloorOwner::Driver,
            true,
            false,
            Some(DEFAULT_BREAK_EVEN),
            df.snapshot().map(|(prices, _)| prices),
        );
        let mut run = SpecFloorRun::new(policy, None);
        run.start(df);
        let mut now = Instant::now();
        let (mut spec, mut position, mut ar_run) = (0, start, 0);
        while spec < counts.len() {
            run.mark(df, now, marker(0));
            let action = run.plan(df, 15);
            let ar_step = !matches!(action, Action::Native(_));
            let (tokens, proposed, ms) = if ar_step {
                ar_run += 1;
                (1, 0, if ar_run <= 2 { 26.0 } else { 23.4 })
            } else {
                ar_run = 0;
                spec += 1;
                let tail = spec % 9 == 0;
                (
                    counts[spec - 1],
                    if tail { 12 } else { 16 },
                    if tail { window_ms - 6.0 } else { window_ms },
                )
            };
            now += Duration::from_secs_f64(ms / 1e3);
            let rows = spec_floor_rows(ar_step, proposed);
            run.window_done(
                action,
                tokens,
                rows,
                position,
                position + tokens,
                true,
                &[1],
            );
            position += tokens;
        }
        run.report(Some(df))
    }

    /// R9700 `qwen3.8:27b`-like load snapshot: 39 ms full block, 23.4 ms AR.
    fn r9700_snapshot() -> PinnedPrices {
        let mut window_us = [0.0; LOAD_PRICE_WINDOW_ROWS + 1];
        window_us[16] = 39_000.0;
        PinnedPrices {
            ar_us: 23_400.0,
            window_us,
            full_rows: 16,
        }
    }

    #[test]
    fn a_load_snapshot_decides_every_request_from_the_first() {
        use hipfire_runtime::spec::FloorSnapshotSource;
        // A full DFlash block reports its 16 verified rows, the scale the
        // snapshot's full-block price is on.
        let mut df = DriverFloor::new(16, false);
        assert_eq!(spec_floor_rows(false, 16), df.prices.full_rows());
        assert_eq!(spec_floor_rows(true, 0), 0);
        assert!(df.freeze_snapshot(r9700_snapshot(), FloorSnapshotSource::LoadCalibrated));
        // G19R order on one load, the first request included: no AR token,
        // one schedule per prompt, checkpoints judged on the snapshot. The
        // requests' own wall times (25% slower windows) never move it.
        let orders = [&G19R_RIVER, &G19R_LIGHTHOUSE, &G19R_RIVER, &G19R_LIGHTHOUSE];
        let reports: Vec<_> = orders
            .iter()
            .map(|counts| load_request(&mut df, *counts, 48.75))
            .collect();
        for (i, report) in reports.iter().enumerate() {
            assert_eq!(report["policy"], "counts-pinned", "request {}", i + 1);
            assert_eq!(report["source"], "load-calibrated");
            assert_eq!(report["schedule"], "s40", "request {}", i + 1);
            assert_eq!(report["ar_us"], 23_400.0);
            assert_eq!(
                report["break_even"],
                (39.0f64 / 23.4 * 1000.0).round() / 1000.0
            );
            assert!(report["checkpoints"]
                .as_array()
                .unwrap()
                .iter()
                .all(|c| c["decision"] == "keep"));
        }
        assert_eq!(
            df.snapshot(),
            Some((r9700_snapshot(), FloorSnapshotSource::LoadCalibrated)),
            "the snapshot is frozen"
        );
        assert!(df
            .prices
            .window_price(16, 100)
            .is_some_and(|us| us > 39_000.0));
        // A second freeze is refused.
        let mut other = r9700_snapshot();
        other.ar_us = 11_700.0;
        assert!(!df.freeze_snapshot(other, FloorSnapshotSource::LoadCalibrated));
        assert_eq!(df.snapshot().unwrap().0, r9700_snapshot());
    }

    #[test]
    fn a_load_without_a_snapshot_runs_the_count_line() {
        let mut df = DriverFloor::new(16, false);
        let report = load_request(&mut df, &G19R_RIVER, 39.0);
        assert_eq!(report["policy"], "counts-line");
        assert_eq!(report["source"], "count-line");
        assert_eq!(report.as_object().unwrap().len(), 2, "{report}");
    }

    /// 2 tokens per window against b = 3.75: retired at window 8 (16 <
    /// 30 − 1.28 × sqrt(82.5) = 18.37), deficit 30 − 16 = 14, so 750 AR
    /// tokens before the next epoch.
    const X1_LIKE: usize = 2;

    #[test]
    fn one_clock_wall_time_never_changes_a_decision() {
        let policy = SpecFloorPolicy::Floor(pinned());
        // A fast and a slow, jittered wall clock: identical decisions.
        let fast = scripted(&mut logged_driver(), policy, 763, |_| X1_LIKE, |_, _| 3.0);
        let slow = scripted(
            &mut logged_driver(),
            policy,
            763,
            |_| X1_LIKE,
            |spec, i| if spec { 300.0 + i as f64 } else { 1.0 },
        );
        assert_eq!(fast.schedule, slow.schedule);
        assert_eq!(fast.checkpoints, slow.checkpoints);
        assert_eq!(fast.retired_at, slow.retired_at);
        assert_eq!(fast.observed_priced_us, slow.observed_priced_us);
        assert_ne!(fast.observed_wall_us, slow.observed_wall_us);
        let mut df = logged_driver();
        let run = scripted(&mut df, policy, 763, |_| X1_LIKE, |_, _| 3.0);
        let report = run.report(Some(&df));
        assert_eq!(report["policy"], "counts-pinned");
        assert_eq!(report["schedule"], "s8,a750,s5");
        assert_eq!(report["retires"], 1);
        assert_eq!(report["reentries"], 1);
        assert_eq!(report["break_even"], 3.75);
        assert_eq!(run.retired_at, Some(116));
        let decisions: Vec<_> = report["checkpoints"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| {
                (
                    c["windows"].as_u64().unwrap(),
                    c["decision"].as_str().unwrap(),
                )
            })
            .collect();
        assert_eq!(decisions, [(3, "keep"), (8, "retire"), (3, "keep")]);
        assert_eq!(report["checkpoints"][1]["position"], 116);
        assert_eq!(report["checkpoints"][1]["line"], 18.374);
        // Every observation priced on the pin: 8 + 4 windows, 750 AR tokens.
        assert!((run.observed_priced_us - (12.0 * 75_000.0 + 750.0 * 20_000.0)).abs() < 1.0);
        assert_eq!(fast.schedule_string(), "s8,a750,s5");
    }

    #[test]
    fn the_settled_count_after_repair_reaches_the_observation() {
        let mut df = logged_driver();
        let mut run = SpecFloorRun::new(SpecFloorPolicy::Floor(pinned()), None);
        run.start(&mut df);
        let t0 = Instant::now();
        let (retired, rearm) = run.mark(&mut df, t0, marker(0));
        assert_eq!((retired, rearm), (None, false), "nothing to observe yet");
        let action = run.plan(&mut df, 15);
        assert_eq!(action, Action::Native(15));
        run.window_done(action, 12, 16, 100, 112, true, &[7; 12]);
        run.mark(&mut df, t0 + Duration::from_millis(40), marker(0));
        // A window that committed 12 tokens of which a strict-prefix repair
        // kept 5: the observation settles 5, never the full tail.
        let action = run.plan(&mut df, 15);
        assert_eq!(action, Action::Native(15));
        run.window_done(action, 5, 16, 112, 117, false, &[1, 2, 3, 4, 5]);
        run.mark(&mut df, t0 + Duration::from_millis(120), marker(0));
        assert_eq!(observed_settled(), ["12", "5"]);
        assert_eq!(run.observed_windows, 2);
        assert!((run.observed_wall_us - 120_000.0).abs() < 1.0);
        assert_eq!(df.prices.ar_price(100), None);
        assert_eq!(run.report(Some(&df))["policy"], "counts-pinned");
    }

    #[test]
    fn the_first_two_ar_tokens_after_a_window_are_never_load_prices() {
        // 2 tokens per window against b = 3.75 retires at window 8; the AR
        // tokens then take 90, 60, 20, 22, 24, 26 ms (the 7th, the request's
        // last, is never observed). Only the last four price AR (for
        // reports): median 23 ms (24 with the second, 25 with both).
        let mut df = logged_driver();
        let ar_ms = [90.0, 60.0, 20.0, 22.0, 24.0, 26.0, 99.0];
        let run = scripted(
            &mut df,
            SpecFloorPolicy::Floor(pinned()),
            15,
            |_| 2,
            |spec, i| if spec { 75.0 } else { ar_ms[i] },
        );
        assert_eq!(run.schedule_string(), "s8,a7");
        let ar = df.prices.ar_price(100).expect("AR priced");
        assert!((ar - 23_000.0).abs() < 1.0, "{ar}");
    }

    #[test]
    fn first_use_windows_are_never_load_prices() {
        // R9700 R2 shape: the first windows pay binds and capture (the first
        // at its width, then two marker changes) at 1.3 s each, then run warm
        // at 40 ms: the window price is the warm one.
        let mut df = logged_driver();
        let mut run = SpecFloorRun::new(SpecFloorPolicy::Floor(pinned()), None);
        run.start(&mut df);
        let mut now = Instant::now();
        let mut kernels = 10;
        for i in 0..40 {
            let (retired, _) = run.mark(&mut df, now, marker(kernels));
            assert_eq!(retired, None);
            let cold = i < 3;
            if (1..3).contains(&i) {
                kernels += 1;
            }
            now += Duration::from_millis(if cold { 1_300 } else { 40 });
            assert_eq!(run.plan(&mut df, 15), Action::Native(15));
            run.window_done(Action::Native(15), 12, 16, 100, 112, true, &[1; 12]);
        }
        assert_eq!(run.cold_windows, 3);
        assert_eq!(df.prices.window_price(16, 100), Some(40_000.0));
    }

    #[test]
    fn a_newly_emitted_think_close_rearms_once_after_its_window() {
        let mut df = logged_driver();
        let mut run = SpecFloorRun::new(SpecFloorPolicy::Floor(pinned()), Some(3));
        run.start(&mut df);
        let t0 = Instant::now();
        let mut now = t0;
        let mut step = |run: &mut SpecFloorRun, df: &mut DriverFloor, consumed: &[u32]| {
            let (_, rearm) = run.mark(df, now, marker(0));
            now += Duration::from_millis(100);
            let action = run.plan(df, 15);
            run.window_done(action, consumed.len(), 16, 0, 0, true, consumed);
            rearm
        };
        assert!(!step(&mut run, &mut df, &[1, 2]));
        assert!(
            !step(&mut run, &mut df, &[3, 4]),
            "the close's window is observed first"
        );
        assert!(step(&mut run, &mut df, &[5]), "re-armed at the next mark");
        assert!(!step(&mut run, &mut df, &[3]), "once per request");
        assert!(!step(&mut run, &mut df, &[6]));
        assert_eq!(run.rearms, 1);
        let report = run.report(Some(&df));
        assert_eq!(report["policy"], "counts-pinned");
        assert_eq!(report["rearms"], 1);
        assert_eq!(report["observed_windows"], 4);
        assert_eq!(report["schedule"], "s5");
    }
}

/// Arch-generic spec-decode core extracted from `generate_dflash` (Phase 4 T4a).
/// Drives any `Speculator` (`m.speculator`) + `SpecTarget` (via `spec_target_guard`)
/// + `SpecEmit` through one prefill → accept-window loop → bake → done. The caller
/// (`generate_dflash` for qwen35/llama today) prepares the arch-specific inputs:
/// the already-rendered `prompt_tokens`, the LCP cache decision
/// (`prefill_tokens`/`prefill_start`/`cache_hit`/`resume_from`), and the emitter
/// recipe (`EmitSpec`). It returns a [`SpecRun`] summary from which the wrapper
/// writes its arch-specific `done` envelope + cache store; `None` on the
/// abort/error early-exits (which already wrote their own done/error).
/// T4c-2 adds the deepseek4 wrapper + `EmitSpec::Deepseek4` variant.
#[allow(clippy::too_many_arguments)]
pub fn generate_spec(
    m: &mut LoadedModel,
    gpu: &mut rdna_compute::Gpu,
    stdout: &mut std::io::Stdout,
    id: &str,
    prompt_tokens: Vec<u32>,
    prefill_tokens: Vec<u32>,
    prefill_start: usize,
    cache_hit: bool,
    resume_from: Option<usize>,
    max_tokens: usize,
    emit_req: SpecEmitRequest,
    // Request sampling temperature. >0 only reaches here for speculators that
    // report `supports_temp_verify()` (DFlash2 selector chain, target-generic
    // DFlash chain, sampled MTP), that sample through the chain route
    // (`requires_greedy() == false`: the qwen35 DFlash chain rejection
    // sampler) or that sample inside their own verify (Gemma4 EAGLE,
    // configured through `configure_request`); greedy drafters ignore it. The
    // daemon's routing gate enforces that invariant.
    temp: f32,
) -> Option<SpecRun> {
    // Zero-budget reject: no first token, no prefill/GPU/state/client mutation.
    // Correlated validation error only — wrapper sees None and skips done/cache.
    if max_tokens == 0 {
        crate::ar::emit_active_route_error(
            stdout,
            Some(id),
            "max_tokens must be > 0",
            "validation",
            false,
            false,
        );
        let _ = stdout.flush();
        return None;
    }

    // Adaptive KV has no maybe_downshift on the generic spec path. Fail closed
    // rather than run unsupported speculation past floor-reserved capacity.
    if m.kv_adaptive.is_some() {
        crate::ar::emit_active_route_error(
            stdout,
            Some(id),
            "kv_adaptive cannot use generic speculative decode (DFlash/DSpark/MTP/n-gram); use AR",
            "validation",
            false,
            false,
        );
        let _ = stdout.flush();
        return None;
    }

    // Feed any terminal seed the previous request deferred before this one
    // touches the live state (`generate_dflash` has already fed or dropped it
    // on its own route; this covers every other caller). A failed feed resets
    // the live state, so the request falls back to a cold prefill.
    let live_state_survived = settle_deferred_spec_seed(m, gpu);
    let SpecPrefillPlan {
        tokens: prefill_tokens,
        start: prefill_start,
        cache_hit,
        resume_from,
        ..
    } = SpecPrefillPlan {
        tokens: prefill_tokens,
        start: prefill_start,
        cache_hit,
        cached_tokens: prefill_start,
        resume_from,
    }
    .unless_live_state_lost(live_state_survived, &prompt_tokens);

    let tokenizer = m.tokenizer.as_ref().unwrap();

    // Acquire the target via the RAII slot guard — it restores the bundle into
    // m.state on EVERY exit path (return, `?`, panic), which structurally
    // eliminates the eight hand-written reconstruction sites that were the
    // #462 cross-request state-bleed class. `m.speculator`, `m.state`,
    // `m.seq_pos` and `m.conversation_tokens` are disjoint fields,
    // so the guard, the speculator borrow, and the bookkeeping below coexist.
    // `block_size` is the speculator's EFFECTIVE proposal width: the DFlash
    // trailing-τ controller reseeds it to full at request start
    // (`configure_request`) and only shrinks it after 8 observed cycles, so
    // the request-start capacity checks below see the full block while the
    // in-loop overflow guard re-reads the live value each cycle.
    // Never past the target's admitted context (`m.physical_cap`): a
    // speculator built before the measured post-load fit reports the
    // pre-fit capacity.
    let (block_size, ctx_capacity) = match m.speculator.as_ref() {
        Some(s) => (s.block_size(), s.ctx_capacity().min(m.physical_cap)),
        None => {
            crate::ar::emit_active_route_error(
                stdout,
                Some(id),
                "dflash path entered without a loaded speculator",
                "validation",
                false,
                false,
            );
            let _ = stdout.flush();
            return None;
        }
    };
    // Resolve the arch's carrier once — the single dispatch the spec path routes
    // through for BOTH the target borrow and the emitter (the daemon never
    // arch-matches for spec-decode). `&'static dyn Carrier` borrows nothing from
    // `m`, so it coexists with the `tokenizer`/`&mut m.state` borrows below.
    let arch_id = m.arch_id;
    // Read before the slot guard takes `m.state`.
    let qwen4_target = m.qwen4().is_some();
    // A resident single-card Qwen3.5 target defers the terminal pending-seed
    // forward to the next consumer of its state (`LoadedModel::spec_deferred_seed`).
    let defer_terminal_flush = m.pp <= 1 && m.qwen35().is_some();
    let carrier = match hipfire_loader::carrier_for(arch_id) {
        Some(c) => c,
        None => {
            crate::ar::emit_active_route_error(
                stdout,
                Some(id),
                &format!("no carrier for arch_id {}", arch_id),
                "validation",
                false,
                false,
            );
            let _ = stdout.flush();
            return None;
        }
    };
    // Qwen4 pipeline parallelism runs native MTP on the mesh only (greedy, or
    // sampled with the Leviathan verify and neutral penalties); every other
    // speculative request is refused before any state mutation.
    let pp_mesh = m.qwen4().is_some_and(|bundle| bundle.pp_mesh_active());
    if pp_mesh {
        let native = m
            .speculator
            .as_mut()
            .and_then(|s| s.drafter_any_mut())
            .and_then(|any| any.downcast_ref::<hipfire_arch_qwen4::mtp_spec::Qwen4MtpDrafter>())
            .map(|drafter| {
                (
                    drafter.sampled_mode_is_naive(),
                    drafter.request_has_nonneutral_penalties(),
                )
            });
        if let Some(refusal) = qwen4_pp_spec_refusal(
            m.speculator.as_ref().map_or("", |s| s.name()),
            native.is_some(),
            temp,
            native.is_some_and(|(naive, _)| naive),
            native.is_some_and(|(_, penalized)| penalized),
            m.pp_gpus.is_some(),
            resume_from.is_some(),
        ) {
            crate::ar::emit_active_route_error(
                stdout,
                Some(id),
                &refusal,
                "validation",
                false,
                false,
            );
            let _ = stdout.flush();
            return None;
        }
    }
    // The session route a speculative prefill begins on (the route
    // `plan_spec_session` planned), read before the guard borrows the target.
    let session_route = match (m.state.as_deref(), m.speculator.as_deref()) {
        (Some(model), Some(spec)) => spec_session_route(model, spec),
        _ => None,
    };
    // Arch-dispatched target borrow via `Carrier::spec_target_guard()`. qwen35
    // moves the bundle out (restored on Drop; the model file is never reopened);
    // the pure-attention arms borrow in place. The boxed `SpecTargetGuard` yields
    // `&mut dyn SpecTarget` either way. A dense-TP trunk lives in `m.ep`, not
    // `m.state`, and takes its own move-out guard.
    let mut guard = match if hipfire_loader::spec_build::is_qwen35_dense_tp(&m.ep) {
        hipfire_loader::spec_build::Qwen35DenseTpGuard::take(&mut m.ep)
            .map(|g| Box::new(g) as Box<dyn hipfire_runtime::spec::SpecTargetGuard + '_>)
    } else {
        carrier.spec_target_guard(&mut m.state)
    } {
        Ok(g) => g,
        Err(e) => {
            crate::ar::emit_active_route_error(
                stdout,
                Some(id),
                &format!("{}", e),
                "validation",
                false,
                false,
            );
            let _ = stdout.flush();
            return None;
        }
    };
    let spec = m.speculator.as_mut().unwrap();
    // The mesh's `Gpus` (disjoint from the target guard and the speculator),
    // present exactly when the request runs on the pipeline-parallel mesh.
    let mut pp: Option<&mut hipfire_runtime::multi_gpu::Gpus> =
        if pp_mesh { m.pp_gpus.as_mut() } else { None };

    // Divergent-render RESUME: restore the drafter-local + target recurrent
    // state to the latest checkpoint ≤ ckpt and drop the now-stale tail of the
    // checkpoint ring (`rewind_to` does both), then rewind the daemon's seq_pos
    // / conversation_tokens. The turn then proceeds exactly like a HIT with
    // start_pos == ckpt (the cache plan already set cache_hit=true).
    if let Some(ckpt) = resume_from {
        let slot = match guard.slot() {
            Ok(s) => s,
            Err(e) => {
                crate::ar::emit_active_route_error(
                    stdout,
                    Some(id),
                    &format!("{}", e),
                    "validation",
                    false,
                    false,
                );
                let _ = stdout.flush();
                return None;
            }
        };
        if let Err(e) = spec.rewind_to(gpu, slot, ckpt) {
            // Partial GPU restore must not continue with host checkpoint
            // coordinates. Fail-closed: live rollback + one correlated error.
            let msg = format!("rewind_to: {e}");
            let ep = spec_rollback_live(
                &mut m.seq_pos,
                &mut m.conversation_tokens,
                &mut m.prefill_checkpoints,
                &mut m.dflash_checkpoints,
                &mut m.asst_turn_cache,
                gpu,
                pp.as_deref_mut(),
                slot,
                spec.as_mut(),
            );
            emit_fail_closed_error(stdout, Some(id), &msg, "validation", false, &ep);
            return None;
        }
        m.seq_pos = ckpt;
        m.conversation_tokens.truncate(ckpt);
    }

    if !cache_hit {
        // Fresh target state — full prefill from position 0. The DeltaNet
        // recurrent state is zeroed by the prefill seed itself
        // (`seed_target_hidden_from_prompt_abortable` calls `target.reset_state`,
        // which also zeroes s_ef_residual — more complete than the memset loop
        // the old inline path ran here), so only the daemon-side position
        // bookkeeping remains.
        m.seq_pos = 0;
        m.conversation_tokens.clear();
    } else if hipfire_config::developer_var("HIPFIRE_QWEN_CACHE_TRACE")
        .ok()
        .as_deref()
        == Some("1")
    {
        eprintln!(
            "[qwen-cache HIT dflash] reuse prefix={} suffix={} (no reset)",
            prefill_start,
            prefill_tokens.len()
        );
    }

    let t0 = Instant::now();
    // Capacity checks. Error returns just `return` — the slot guard restores
    // the bundle into m.state on the way out.
    if prompt_tokens.len().saturating_add(block_size) > ctx_capacity {
        crate::ar::emit_active_route_error(
            stdout,
            Some(id),
            &format!(
                "prompt={} + block_size={} exceeds ctx_capacity {}",
                prompt_tokens.len(),
                block_size,
                ctx_capacity,
            ),
            "validation",
            false,
            false,
        );
        let _ = stdout.flush();
        return None;
    }
    // Shared margin with the `generate_dflash` entry fallback above (same
    // predicate): the entry already diverted these to AR, so this is
    // belt-and-suspenders for direct `generate_spec` callers.
    if !spec_ctx_request_fits(prompt_tokens.len(), max_tokens, block_size, ctx_capacity) {
        crate::ar::emit_active_route_error(
            stdout,
            Some(id),
            &format!(
                "prompt={} + max_tokens={} + block_size={} exceeds ctx_capacity {} (raise max_seq or shorten the request)",
                prompt_tokens.len(),
                max_tokens,
                block_size,
                ctx_capacity,
            ),
            "context_length",
            false,
            false,
        );
        let _ = stdout.flush();
        return None;
    }

    // Whole-prompt reuse (`prompt_end_exact`): the speculator restores its
    // prompt-end payload in its prefill instead of prefilling a row, and the
    // host record becomes exactly the prompt. Set after the capacity checks (a
    // refusal above leaves the record as it was) and before the prefill (a
    // failed restore rolls the record back with the live state).
    if cache_hit && prefill_tokens.is_empty() && prefill_start == prompt_tokens.len() {
        m.seq_pos = prompt_tokens.len();
        m.conversation_tokens.clear();
        m.conversation_tokens.extend_from_slice(&prompt_tokens);
    }

    // Prefill: the speculator seeds the target's hidden state (advancing its KV
    // + recurrent state), primes the drafter's cached target-hidden, snapshots
    // the divergent-render checkpoint ring, and returns the target's first
    // token. On a cache hit only the suffix is seeded; on a miss the seed
    // self-resets target state and the full prompt is seeded. Client cancel is
    // surfaced as `PrefillOutcome::Aborted`.
    let id_for_abort = id.to_string();
    let slot = match guard.slot() {
        Ok(s) => s,
        Err(e) => {
            crate::ar::emit_active_route_error(
                stdout,
                Some(id),
                &format!("{}", e),
                "validation",
                false,
                false,
            );
            let _ = stdout.flush();
            return None;
        }
    };
    // One-shot advisory for the session begin inside prefill: the request's
    // write end covers the prompt, up to max_tokens decode rows and one
    // speculative window past the last seed. Other arches ignore it. A mesh
    // prefill never begins a session, so it must not leave the advisory armed.
    if pp.is_none() {
        slot.session_request_write_limit(
            prompt_tokens
                .len()
                .saturating_add(max_tokens)
                .saturating_add(spec.block_size()),
        );
    }
    // Prompt phase: the speculators' prompt-prefill chunk loops report
    // `prefill_progress` only here, never from the mid-request realign,
    // forced-advance or repair re-prefills below.
    // Two-stage prefill (MTP): the speculator may leave the last outer chunk's
    // head fill owed so the first token returns first; settled right after its
    // bytes are flushed below. Opt-in per call; a pipeline mesh keeps its own.
    if pp.is_none() {
        spec.defer_prefill_tail(true);
    }
    let prefill_outcome = {
        let _prompt_phase = hipfire_runtime::prefill_progress::prompt_phase();
        spec_prefill(
            pp.as_deref_mut(),
            gpu,
            spec.as_mut(),
            slot,
            session_route,
            &prompt_tokens,
            &prefill_tokens,
            prefill_start,
            cache_hit,
            resume_from,
            &|| check_abort(&id_for_abort),
        )
    };
    if pp.is_none() {
        // One-shot: never leak the opt-in into a later (realign) prefill.
        spec.defer_prefill_tail(false);
    }
    let first_token = match classify_spec_prefill(prefill_outcome) {
        Ok(first_token) => first_token,
        Err(terminal) => {
            // A client cancel mid-prefill keeps the Qwen4 snapshots captured at
            // the prompt boundaries already prefilled (a failure drops them).
            if matches!(terminal, SpecPrefillTerminal::Cancelled) && pp.is_none() {
                if let Some(bundle) = slot
                    .as_any_mut()
                    .downcast_mut::<hipfire_arch_qwen4::bundle::Qwen4Bundle>()
                {
                    bundle.session_publish_captures();
                }
            }
            // Fail-closed: reset+sync first; the terminal follows attestation.
            let ep = spec_rollback_live(
                &mut m.seq_pos,
                &mut m.conversation_tokens,
                &mut m.prefill_checkpoints,
                &mut m.dflash_checkpoints,
                &mut m.asst_turn_cache,
                gpu,
                pp.as_deref_mut(),
                slot,
                spec.as_mut(),
            );
            emit_spec_prefill_terminal(stdout, id, &terminal, &ep);
            return None;
        }
    };

    // serve-fault-inject: fire after prefill mutated GPU/KV/recurrent and
    // before first_token begin / any visible event. Host fields only —
    // guard holds m.state; spec holds m.speculator. The hooks are qwen35
    // only (arch 5 | 6) and roll back on the daemon GPU, so a Qwen4 pipeline
    // mesh never takes them: its rollbacks all go through `spec_rollback_live`.
    #[cfg(feature = "serve-fault-inject")]
    if pp.is_none()
        && maybe_inject_fault_after_prefill_dflash(
            arch_id,
            &mut m.seq_pos,
            &mut m.conversation_tokens,
            &mut m.prefill_checkpoints,
            &mut m.dflash_checkpoints,
            &mut m.asst_turn_cache,
            gpu,
            stdout,
            id,
            slot,
            spec.as_mut(),
        )
    {
        drop(guard);
        return None;
    }
    // serve-fault-inject: after-first-decode fault on the spec route. Sits
    // with the prefill seam (not after the first spec.step): the prefill
    // already ran the first target decode and `begin` below makes the first
    // token wire-visible, so firing later would leak a `token` before the
    // fail-closed terminal. Consumes the same `test_fault_after_first_decode`
    // arm the AR loop consults at `ar.rs:4249` — no new mechanism.
    #[cfg(feature = "serve-fault-inject")]
    if pp.is_none()
        && maybe_inject_fault_after_first_decode_dflash(
            arch_id,
            &mut m.seq_pos,
            &mut m.conversation_tokens,
            &mut m.prefill_checkpoints,
            &mut m.dflash_checkpoints,
            &mut m.asst_turn_cache,
            gpu,
            stdout,
            id,
            slot,
            spec.as_mut(),
        )
    {
        drop(guard);
        return None;
    }

    // Once per request, after prefill and before the first decode window
    // (and any decode capture/record): map the target's context for the
    // whole `max_tokens` budget plus the widest window's draft rows.
    // `block_size()` is the speculator's live proposal ceiling (for Qwen4
    // MTP `proposal_capacity`: the n-gram `n_max` when `configure_request`
    // armed it, else the head's `max_k`), so copy/n-gram windows wider than
    // the configured MTP k are covered. Best effort; the target logs and
    // swallows a failure (on-demand growth at each forward's actual end).
    // A pipeline-parallel mesh maps its own per-band contexts.
    if pp.is_none() {
        slot.map_ahead_for_decode(gpu, prompt_tokens.len(), max_tokens, spec.block_size());
    }
    let t_prefill = Instant::now();

    // Per-token emission (EosFilter byte stream + grammar + think force-close +
    // stop-sequence match) lives behind the arch-generic `SpecEmit` seam. The
    // emitter is built HERE (not by the caller) because it needs `slot.eos_token()`
    // (only available after the slot guard) AND borrows the tokenizer (derived
    // from `m`). The wrapper supplies the model-independent recipe as an owned
    // `SpecEmitRequest`; the arch's carrier turns it into the concrete
    // `Box<dyn SpecEmit>` (extracting its own grammar schema from `tools`).
    // VMM promotion needs a request whose spec emitter state an AR producer
    // can reproduce: no tools/grammar, no stop strings, no `min_tokens`, no
    // think budget.
    let promo_shape_ok = emit_req.tools.is_none()
        && emit_req.stop.is_empty()
        && emit_req.min_tokens == 0
        && emit_req.max_think == 0;
    let logprobs_top_k = emit_req.logprobs_top_k;
    // Logprob fields of emission token `index` (`tok`), from the target row
    // the speculator kept for it.
    let token_logprob = |spec: &dyn Speculator, index: usize, tok: u32| {
        logprobs_top_k.and_then(|k| {
            let row = spec.token_logits(index)?;
            crate::common::token_logprob_fields(row, tok, Some(k), tokenizer)
        })
    };
    let promo_started_in_think = matches!(
        emit_req.assistant_prefix,
        hipfire_runtime::prompt_frame::AssistantPrefix::OpenThink
    );
    let emit_ctx = hipfire_runtime::spec::SpecEmitCtx {
        tokenizer,
        eos: slot.eos_token(),
        im_end: emit_req.im_end,
        tools: emit_req.tools.as_deref(),
        enable_grammar: emit_req.enable_grammar,
        stop: emit_req.stop,
        min_tokens: emit_req.min_tokens,
        max_think: emit_req.max_think,
        max_tokens,
        assistant_prefix: emit_req.assistant_prefix,
        think_mode: emit_req.think_mode,
        decoded_vocab: emit_req.decoded_vocab,
    };
    let mut emit: Box<dyn SpecEmit> = match carrier.make_spec_emitter(emit_ctx) {
        Ok(e) => e,
        Err(e) => {
            // Post-prefill failure: the target's KV/DeltaNet/drafter hidden
            // already advanced and host seq_pos/conversation_tokens were
            // cleared on a cold start. Fail closed like every other
            // post-prefill error exit (prefill/step Err, realign, forced
            // terminal): live rollback first, then one correlated error —
            // otherwise the next turn LCPs against a dirty GPU
            // (audit-Dflash Broken 4).
            let msg = format!("make_spec_emitter: {e}");
            let ep = spec_rollback_live(
                &mut m.seq_pos,
                &mut m.conversation_tokens,
                &mut m.prefill_checkpoints,
                &mut m.dflash_checkpoints,
                &mut m.asst_turn_cache,
                gpu,
                pp.as_deref_mut(),
                slot,
                spec.as_mut(),
            );
            emit_fail_closed_error(stdout, Some(id), &msg, "validation", false, &ep);
            return None;
        }
    };
    // Native Qwen4 MTP and Qwen4 DFlash2 commit a whole window before the
    // emitter observes it, so an emitter intervention (think-budget
    // force-close or think-cap stop) that lands strictly inside a window would
    // leave committed state past the intervention. Inside a think span (or
    // over a queued close) the loop clamps each window to the emitter's
    // `window_cap()` for these speculators so the intervention only ever falls
    // on a window's last token — no Realign re-prefill (whose numerics differ
    // from AR), no window repair. Outside a span the cap is `None` (thinking
    // off is `max_think_tokens == 1`, so capping there would stop
    // speculation): a span opened and tripped inside one window takes the
    // window repair below. Other speculators keep their own handling.
    let qwen4_window_capped = spec_qwen4_window_capped(
        qwen4_target,
        spec.name(),
        spec.drafter_any_mut()
            .is_some_and(|a| a.is::<hipfire_arch_qwen4::mtp_spec::Qwen4MtpDrafter>()),
    );

    // Decode loop — spec.step returns one acceptance window (SpecStep) per cycle.
    // `emitted` is the speculator's repeat / n-gram context (NOT emission state);
    // it stays in the loop and excludes any grammar-rejected token.
    // `raw_decode` is every position-advancing token after the prefill seed
    // (includes empty-event EOS observes). Used for mid-window prefix realign
    // so GPU state is replayed from the exact raw consumed sequence.
    // State-committable decode tokens only (excludes DS4 empty-event EOS).
    // Prefill first_token is pushed after `begin` if its outcome is event-bearing.
    let mut emitted: Vec<u32> = Vec::new();
    let mut raw_decode: Vec<u32> = Vec::new();
    let mut position = prompt_tokens.len();
    let mut seed_token = first_token;
    // τ accounting, inlined from the unified `SpecStep` (the old `SpecStats`
    // type took the arch-specific `SpecStepResult`, which the daemon no longer
    // sees): τ = accepted drafts / cycle.
    let mut spec_cycles = 0usize;
    let mut spec_accepted = 0usize;
    let mut generated = 0usize;
    // Set when the mid-loop `position + block_size >= ctx_capacity` break
    // fires: the draft's context-indexed structures cannot host another
    // full block, so the epilogue must report a length stop
    // (`finish_reason=length`) rather than a natural stop.
    let mut ctx_exhausted = false;

    // Emit the first token immediately so TTFT is the prefill time. `begin`
    // pushes + filters it, seeds the grammar matcher, and reports whether the
    // first token is itself a terminator (→ skip the spec loop entirely, so
    // spec_step_dflash never drafts a whole block seeded on a terminal token).
    let first_begin = emit.begin(first_token);
    render_client_events_with_logprob(
        stdout,
        id,
        &first_begin.events,
        t0.elapsed().as_millis() as u64,
        false,
        token_logprob(spec.as_ref(), 0, first_token).as_ref(),
    );
    // Head prompt fill the speculator left owed behind this first token
    // (`Speculator::defer_prefill_tail`): the token's bytes are on the wire
    // (flushed) before the work runs, and it runs before anything forced or
    // any window, so EOS-first, max_tokens=1 and suppressed first events cannot
    // skip it. A failure here is after an emitted token: fail closed.
    if pp.is_none() {
        let _ = stdout.flush();
        if let Err(msg) = spec.finish_prefill(gpu, slot) {
            let ep = spec_rollback_live(
                &mut m.seq_pos,
                &mut m.conversation_tokens,
                &mut m.prefill_checkpoints,
                &mut m.dflash_checkpoints,
                &mut m.asst_turn_cache,
                gpu,
                pp.as_deref_mut(),
                slot,
                spec.as_mut(),
            );
            emit_fail_closed_error(stdout, Some(id), &msg, "gpu", true, &ep);
            drop(guard);
            return None;
        }
    }

    // Count/bake the first token only when the emitter emitted it (same guard
    // as the accept loop). qwen35 always emits a `Committed`; the ds4 emitter
    // returns no events for an EOS-first prefill argmax — leave history at the
    // prompt and mark the pending seed non-committable so terminal flush skips.
    let mut pending_seed_committable = spec_outcome_seed_committable(&first_begin);
    if pending_seed_committable {
        emitted.push(first_token);
        generated += 1;
    }
    let mut first_token_is_eos = first_begin.stop.is_some();
    // Sticky semantic terminal from begin (StopSequence/EOS/ThinkCap). Carried
    // on SpecRun so wrappers classify stop/tool_calls over pure length when
    // generated == max_tokens (e.g. max_tokens=1 first-token user stop).
    let mut semantic_stop: Option<StopReason> = if spec_stop_is_semantic(first_begin.stop) {
        first_begin.stop
    } else {
        None
    };

    // Begin-triggered forced continuation (e.g. think-budget force-close on the
    // prefill first token). Must run before any speculative `spec.step` so
    // max_tokens=1 cannot spend its remaining budget on an extra model step.
    // Shares [`apply_spec_forced_pending_seed`] with the mid-window path.
    // Runs after first-seed emitted/pending_seed_committable init (DS4 empty-EOS).
    // Stopped also skips every subsequent speculative step.
    {
        let forced_begin = emit.take_forced();
        if !forced_begin.is_empty() {
            match apply_spec_forced_pending_seed(
                &forced_begin,
                &mut generated,
                max_tokens,
                &mut seed_token,
                &mut position,
                &mut raw_decode,
                &mut emitted,
                &mut pending_seed_committable,
                emit.as_mut(),
                gpu,
                pp.as_deref_mut(),
                slot,
                spec.as_mut(),
                stdout,
                id,
                t0,
                &mut m.seq_pos,
                &mut m.conversation_tokens,
                &mut m.prefill_checkpoints,
                &mut m.dflash_checkpoints,
                &mut m.asst_turn_cache,
                m.physical_cap,
            ) {
                SpecForcedApplyResult::Terminal => {
                    drop(guard);
                    return None;
                }
                SpecForcedApplyResult::Stopped(reason) => {
                    // Forced stop terminates the turn: no later force, no spec.step.
                    if semantic_stop.is_none() && spec_stop_is_semantic(Some(reason)) {
                        semantic_stop = Some(reason);
                    }
                    first_token_is_eos = true;
                }
                SpecForcedApplyResult::Applied | SpecForcedApplyResult::Skipped => {}
            }
        }
    }

    // (The DFlash RNG cell that used to live here is now resolved once at
    // build time and owned inside the speculator — see
    // `build_dflash_speculator`.)

    // Fast path exit conditions (mirrors the dflash_spec_demo outer loop).
    // `!first_token_is_eos` short-circuits the entire spec loop when the prefill's
    // first sampled token was already a terminator (see the guard above).
    let mut terminal_cache_invalidated = false;
    // The stopping window's repair, left for the next consumer of the live
    // state together with the deferred pending seed (`spec_defer_terminal_repair`).
    let mut deferred_repair: Option<hipfire_loader::DeferredWindowRepair> = None;
    // Spec → AR policy at request start (SPEC-AR-FLOOR §7.3 contract 7 as
    // amended by §7.10 and §7.11). The retire policy arms for greedy requests
    // on a speculator with an AR step, and sampled ones when that AR step
    // samples with the request's law.
    // - `HIPFIRE_SPEC_RETIRE` set, or a speculator without a driver-owned
    //   floor: the count-based `spec_retire` line (token and verified-row
    //   counts only), as before.
    // - A driver-owned floor (`FloorControl::Driver`): one clock for every
    //   request, seeded or not. The fixed-window floor decides on token
    //   counts and the load's frozen snapshot (calibrated at load, before
    //   the first request); wall time only feeds the load's price cells,
    //   for reports. A load without a snapshot keeps the count line.
    // - `FloorControl::Producer`: the speculator decides in its own step.
    let retire_raw = hipfire_config::developer_var("HIPFIRE_SPEC_RETIRE").ok();
    let retire_armed = (temp <= 1e-6 || spec.supports_sampled_ar_step()) && spec.supports_ar_step();
    let retire_line = retire_armed
        .then(|| spec_retire_break_even(retire_raw.as_deref(), spec.retire_break_even()))
        .flatten();
    let (floor_owner, floor_snapshot) = match spec.floor_control() {
        hipfire_runtime::spec::FloorControl::Driver(df) => {
            df.prices.set_route(spec_floor_route_key(gpu));
            (FloorOwner::Driver, df.snapshot().map(|(prices, _)| prices))
        }
        hipfire_runtime::spec::FloorControl::Producer => (FloorOwner::Producer, None),
        hipfire_runtime::spec::FloorControl::Unsupported => (FloorOwner::Unsupported, None),
    };
    let floor_policy = select_spec_floor_policy(
        floor_owner,
        retire_armed,
        retire_raw.is_some(),
        retire_line,
        floor_snapshot,
    );
    assert!(
        floor_owner != FloorOwner::Producer || floor_policy == SpecFloorPolicy::Off,
        "a producer-owned floor must never also get a driver retire policy"
    );
    let mut retire = hipfire_runtime::spec_retire::SpecRetire::new(match floor_policy {
        SpecFloorPolicy::CountsLine(line) => Some(line),
        _ => None,
    });
    let mut floor_run = SpecFloorRun::new(floor_policy, tokenizer.special_token_id("</think>"));
    if floor_policy.driver() {
        if let hipfire_runtime::spec::FloorControl::Driver(df) = spec.floor_control() {
            floor_run.start(df);
        }
    }
    let mut ar_steps = 0usize;
    while !first_token_is_eos && generated < max_tokens {
        // Decode-side abort (dflash path). See the matching block in
        // `generate()` for rationale. Without this, a Pi cancel
        // mid-decode leaves the spec-decode loop running for max_tokens
        // worth of wasted work.
        if check_abort(id) {
            // Mid-decode cancel at a committed cycle boundary (the pending seed
            // is emitted, not yet fed). A client cancel is not a failure: the
            // target KV / DeltaNet state is exactly the committed prefix, so
            // `spec_cancel_epilogue_live` keeps it for the next request (which
            // hits it or resumes from the latest attested checkpoint) and only
            // falls back to the full reset when the cursors cannot attest it.
            // The device is synchronized before the terminal either way.
            let ep = spec_cancel_epilogue_live(
                &mut m.seq_pos,
                &mut m.conversation_tokens,
                &mut m.prefill_checkpoints,
                &mut m.dflash_checkpoints,
                &mut m.asst_turn_cache,
                gpu,
                pp.as_deref_mut(),
                slot,
                spec.as_mut(),
                &prompt_tokens,
                &emitted,
                position,
                pending_seed_committable.then_some(seed_token),
            );
            emit_spec_cancel_after_rollback(stdout, id, generated, &ep);
            return None;
        }
        // VMM continuous batching: at this committed cycle boundary (the
        // pending seed is emitted, not yet fed), a serve-batched peer is
        // waiting and the daemon granted a permit: discard the draft state,
        // keep the seed, and continue this request as exact batched AR in
        // the VMM driver instead of making the peer wait. Greedy requests
        // only: this path reseeds and substitutes AR, which a sampled
        // speculative request must never undergo.
        // Pipeline parallelism never promotes: lanes and the VMM driver are
        // single-card owners.
        if promo_shape_ok && pp.is_none() && pending_seed_committable && semantic_stop.is_none() {
            // Qwen4 (Flash-Next): the running singleton moves into an exact
            // lane — trunk/head/draft states and the drafter's pending hidden
            // — and the daemon drives it in `drive_qwen4_lane_batch`.
            let qwen4_lanes = slot
                .as_any_mut()
                .downcast_mut::<hipfire_arch_qwen4::bundle::Qwen4Bundle>()
                .is_some_and(|b| b.lanes().is_some());
            if qwen4_lanes {
                if let Some(permit) = crate::batch::promotion_permit()
                    .filter(|p| p.sampling.temp <= 0.0 && crate::batch::promotion_wanted(generated))
                {
                    let promoted = {
                        let drafter = spec
                            .drafter_any_mut()
                            .and_then(|a| {
                                a.downcast_mut::<hipfire_arch_qwen4::mtp_spec::Qwen4MtpDrafter>()
                            })
                            .map(|d| &*d);
                        match slot
                            .as_any_mut()
                            .downcast_mut::<hipfire_arch_qwen4::bundle::Qwen4Bundle>()
                        {
                            Some(bundle) => crate::batch::promote_qwen4_singleton(
                                gpu,
                                bundle,
                                drafter,
                                crate::batch::Qwen4Boundary {
                                    id,
                                    permit,
                                    tokenizer,
                                    started_in_think: promo_started_in_think,
                                    prompt_tokens: &prompt_tokens,
                                    emitted: &emitted,
                                    position,
                                    seed_token,
                                    seed_emitted: true,
                                    max_tokens,
                                    created_at: t0,
                                    prefill_done_at: t_prefill,
                                },
                            ),
                            None => Err("spec target is not a qwen4 bundle".to_string()),
                        }
                    };
                    match promoted {
                        Ok(promoted) => {
                            // The resident state moved into the lane: host
                            // caches and the drafter's request state belong to
                            // it, so drop them (the guard restores the bundle).
                            m.seq_pos = 0;
                            m.conversation_tokens.clear();
                            m.asst_turn_cache.clear();
                            free_checkpoints(&mut m.prefill_checkpoints, gpu);
                            free_checkpoints(&mut m.dflash_checkpoints, gpu);
                            if let Err(e) = spec.reset(gpu) {
                                eprintln!(
                                    "[fn-lanes-promote] speculator reset after promotion: {e}"
                                );
                            }
                            crate::common::fail_closed_invalidate_graphs_and_replay(gpu);
                            gpu.replay.rearm_after_layout_growth();
                            eprintln!(
                                "[fn-lanes-promote] id={id} promoted at generated={generated} position={position}"
                            );
                            crate::batch::put_promoted_qwen4(promoted);
                            drop(guard);
                            return None;
                        }
                        Err(e) => eprintln!("[fn-lanes-promote] id={id} stays on spec: {e}"),
                    }
                }
            } else if let Some(permit) = crate::batch::promotion_permit()
                .filter(|p| p.sampling.temp <= 0.0 && crate::batch::promotion_wanted(generated))
            {
                let attempt = hipfire_engine::terminal::active_attempt_id();
                let rng_state = request_seed_for(&AttemptKey::new(id, attempt), permit.client_seed);
                let promoted = crate::batch::replay_ar_producer(id, promo_started_in_think, &permit.original_msg, tokenizer, &emitted)
                    .and_then(|(producer, bytes_fed)| {
                        let s = &permit.sampling;
                        let sampler = SamplerConfig {
                            temperature: s.temp,
                            top_p: s.top_p,
                            repeat_penalty: s.repeat_penalty,
                            repeat_window: s.repeat_window,
                            presence_penalty: s.presence_penalty,
                            frequency_penalty: s.frequency_penalty,
                            blocked_tokens: Vec::new(),
                            top_k: s.top_k,
                            min_p: s.min_p,
                        };
                        let ms = slot
                            .as_any_mut()
                            .downcast_mut::<speculative::ModelSlot>()
                            .ok_or("spec target is not a qwen35 ModelSlot")?;
                        // A DFlash drafter's lane (draft K/V, hidden ring,
                        // checkpoints, cursors) moves into the batch lane.
                        // Capture BEFORE the irreversible target transfer
                        // below; a refused promotion restores it. The
                        // singleton is left vacant (no replacement lane
                        // state is allocated; its next prefill rebuilds it).
                        let df_snap = if permit.dflash_lane {
                            match spec
                                .drafter_any_mut()
                                .and_then(|a| a.downcast_mut::<hipfire_arch_qwen35::dflash_spec::DflashSpeculator>())
                            {
                                Some(df) => match df.take_vmm_lane(gpu, position) {
                                    Ok(snap) => Some(snap),
                                    Err(e) => {
                                        eprintln!("[vmm-promote] id={id} no DFlash lane state ({e}); continues as AR");
                                        None
                                    }
                                },
                                None => None,
                            }
                        } else {
                            None
                        };
                        let mut conversation = Vec::with_capacity(prompt_tokens.len() + emitted.len());
                        conversation.extend_from_slice(&prompt_tokens);
                        conversation.extend_from_slice(&emitted);
                        let boundary = crate::batch::SingletonBoundary {
                            id,
                            permit: permit.clone(),
                            config: &ms.config,
                            kv: &mut ms.kv_cache,
                            dn: &mut ms.dn_state,
                            position,
                            pending_seed: seed_token,
                            sampler,
                            rng_state,
                            history: emitted.clone(),
                            prompt_len: prompt_tokens.len(),
                            conversation_tokens: conversation,
                            streamed_tokens: emitted.clone(),
                            bytes_fed_to_filter: bytes_fed,
                            created_at: t0,
                            prefill_done_at: t_prefill,
                            first_token_at: Some(t_prefill),
                            started_in_think: promo_started_in_think,
                        };
                        match crate::batch::promote_singleton(gpu, boundary) {
                            Ok(p) => Ok((p, producer, df_snap)),
                            Err(e) => {
                                if let Some(snap) = df_snap {
                                    let restored = spec
                                        .drafter_any_mut()
                                        .and_then(|a| a.downcast_mut::<hipfire_arch_qwen35::dflash_spec::DflashSpeculator>())
                                        .ok_or_else(|| {
                                            "speculator is not a DFlashSpeculator".to_string()
                                        });
                                    match restored {
                                        Ok(df) => {
                                            if let Err(re) = df.restore_vmm_lane(gpu, snap) {
                                                eprintln!("[vmm-promote] id={id} DFlash lane restore failed: {re}");
                                            }
                                        }
                                        Err(re) => {
                                            eprintln!("[vmm-promote] id={id} DFlash lane restore failed: {re}");
                                            snap.free_gpu(gpu);
                                        }
                                    }
                                }
                                Err(e)
                            }
                        }
                    });
                match promoted {
                    Ok(((pending, progress, state), producer, df_snap)) => {
                        // The target now holds fresh owners: host caches and
                        // the speculator's draft state belong to the moved
                        // KV/DN, so drop them (the guard restores the bundle).
                        m.seq_pos = 0;
                        m.conversation_tokens.clear();
                        m.asst_turn_cache.clear();
                        free_checkpoints(&mut m.prefill_checkpoints, gpu);
                        free_checkpoints(&mut m.dflash_checkpoints, gpu);
                        // A drafter's state continues in a spec lane: copy it
                        // out before the reset below drops it. DFlash's lane
                        // was already moved out before the transfer.
                        let kind = if let Some(snap) = df_snap {
                            crate::batch::PromotedDecode::Dflash(snap)
                        } else if permit.dflash_lane && spec.name() == "dflash" {
                            eprintln!("[vmm-promote] id={id} DFlash lane state unavailable; continues as AR");
                            crate::batch::PromotedDecode::Ar
                        } else {
                            match hipfire_arch_qwen35::forward_slots::vmm::spec::MtpLaneSnapshot::capture(
                                gpu,
                                &mut **spec,
                                position,
                            ) {
                                Ok(snap) => crate::batch::PromotedDecode::Mtp(snap),
                                Err(e) => {
                                    eprintln!("[vmm-promote] id={id} no MTP lane state ({e}); continues as AR");
                                    crate::batch::PromotedDecode::Ar
                                }
                            }
                        };
                        if let Err(e) = spec.reset(gpu) {
                            eprintln!("[vmm-promote] speculator reset after promotion: {e}");
                        }
                        crate::common::fail_closed_invalidate_graphs_and_replay(gpu);
                        gpu.replay.rearm_after_layout_growth();
                        eprintln!(
                            "[vmm-promote] id={id} promoted from spec singleton at generated={generated} position={position}"
                        );
                        crate::batch::put_promoted(crate::batch::PromotedRequest {
                            pending,
                            progress,
                            state,
                            producer,
                            loop_guard: hipfire_runtime::loop_guard::LoopGuard::from_config(
                                hipfire_runtime::config::get(),
                            ),
                            kind,
                            seed_emitted: true,
                            conv: Default::default(),
                        });
                        drop(guard);
                        return None;
                    }
                    Err(e) => eprintln!("[vmm-promote] id={id} stays on spec: {e}"),
                }
            }
        }
        // Overflow guard reads the CURRENT effective width each cycle — the
        // controller may have shrunk the proposal below the full block since
        // the request-start capacity checks above.
        if position.saturating_add(spec.block_size()) >= ctx_capacity {
            ctx_exhausted = true;
            break;
        }

        // One acceptance window. The speculator owns its verify dispatch
        // internally; the daemon just hands it the borrowed target and
        // the prior committed tokens (drafter repeat / n-gram context). The
        // in-step grammar mask comes from the emitter: qwen35 returns `None`
        // (post-hoc grammar in `observe`); a ds4 emitter returns its erased
        // matcher so the fused step constrains drafts in-place. `emit.grammar()`'s
        // borrow ends when `step` returns, before the per-token `emit.observe`.
        let max_emit = spec_window_emit_budget(
            max_tokens.saturating_sub(generated),
            qwen4_window_capped,
            emit.window_cap(),
        );
        let window_seed = seed_token;
        let mtp_outer_t0 = std::time::Instant::now();
        // The loop mark: the driver floor observes the previous window with
        // its loop-to-loop wall time (step, emission, repair, forced advance
        // and host work), applies a think-close re-arm, then plans this one
        // at the width the speculator will run. Count policies keep the
        // sticky `retire` verdict.
        let floor_action = if floor_policy.driver() {
            let (retired_at, rearm) = match spec.floor_control() {
                hipfire_runtime::spec::FloorControl::Driver(df) => {
                    floor_run.mark(df, mtp_outer_t0, gpu.first_use_marker())
                }
                _ => (None, false),
            };
            if rearm {
                spec.rearm_spec_epoch();
            }
            if let Some(at) = retired_at {
                eprintln!(
                    "[spec-retire] id={id} drafter={} retired to AR at position {at} (generated {generated}, {spec_cycles} cycles, tau {:.2}, policy {})",
                    spec.name(),
                    spec_accepted as f64 / spec_cycles.max(1) as f64,
                    floor_run.policy.name(),
                );
            }
            let width = spec.block_size().saturating_sub(1);
            match spec.floor_control() {
                hipfire_runtime::spec::FloorControl::Driver(df) => floor_run.plan(df, width),
                _ => hipfire_runtime::spec_economics::Action::Native(width),
            }
        } else if retire.is_retired() {
            hipfire_runtime::spec_economics::Action::ArHeadFree
        } else {
            hipfire_runtime::spec_economics::Action::Native(spec.block_size().saturating_sub(1))
        };
        let ar_step = matches!(
            floor_action,
            hipfire_runtime::spec_economics::Action::ArSynced
                | hipfire_runtime::spec_economics::Action::ArHeadFree
        );
        let step_result = if ar_step {
            spec.ar_step(gpu, slot, position, seed_token, &emitted)
                .map(|t| hipfire_runtime::spec::SpecStep::new([t], t, 0, 0))
        } else {
            // `spec_cycles` = 0-based window index; past warm-up a window must not submit to the
            // legacy null stream (`HIPFIRE_NULL_STREAM_LEDGER`).
            let _step = hip_bridge::null_stream::steady_step_after_warmup(
                spec_cycles,
                gpu.active_stream.is_some(),
            );
            spec_step(
                pp.as_deref_mut(),
                gpu,
                spec.as_mut(),
                slot,
                position,
                seed_token,
                &emitted,
                emit.grammar(),
                temp,
                max_emit,
            )
        };
        let step = match step_result {
            Ok(s) => s,
            Err(e) => {
                // Authoritative failure: reset+sync first, then one correlated
                // error; no finish/calls/cache/done (return None before epilogue).
                let ep = spec_rollback_live(
                    &mut m.seq_pos,
                    &mut m.conversation_tokens,
                    &mut m.prefill_checkpoints,
                    &mut m.dflash_checkpoints,
                    &mut m.asst_turn_cache,
                    gpu,
                    pp.as_deref_mut(),
                    slot,
                    spec.as_mut(),
                );
                emit_spec_failure_terminal(stdout, id, "spec_step", &e.to_string(), &ep);
                drop(guard);
                return None;
            }
        };
        if ar_step {
            ar_steps += 1;
        } else {
            spec_cycles += 1;
            spec_accepted += step.accepted;
        }
        // `emit` is already the committed tail with the seed re-echo stripped.
        let committed_tail = step.emit;
        // Absolute host cursor before this window's commit. Spec.step left
        // target/drafter advanced over the FULL emit; semantic observe may
        // stop on a strict prefix (EOT/stop/forced/budget) and must not keep
        // the unobserved tail in host or GPU state.
        let position_before = position;
        let mtp_phase_timing = hipfire_config::developer_var("HIPFIRE_MTP_PHASE_TIMING")
            .ok()
            .as_deref()
            == Some("1");
        if mtp_phase_timing {
            eprintln!(
                "QWEN35_MTP_STEP {{\"event\":\"mtp_step\",\"pos\":{position_before},\"emit\":{},\"proposed\":{},\"accepted\":{},\"step_us\":{}}}",
                committed_tail.len(),
                step.proposed,
                step.accepted,
                mtp_outer_t0.elapsed().as_micros() as u64,
            );
        }

        let mut hit_eos = false;
        let mut think_cap_hit = false;
        let mut forced_after: Vec<u32> = Vec::new();
        // Tokens of `committed_tail` the emitter actually observed (not
        // grammar-rejected, not past max_tokens). May be a strict prefix.
        let mut consumed = 0usize;
        for &tok in &committed_tail {
            if generated >= max_tokens {
                break;
            }
            // `emit.observe` runs the per-token emission policy: grammar
            // pre-check (reject → grammar violation, NO emit, post-loop forces a
            // full KV/DN reset to clear the polluted slots spec_step wrote), then
            // committed/token frames, EOS, user stop-sequence, and think
            // force-close. Loop state (emitted/generated) stays here; position
            // advances by `consumed` only after the loop (never by unobserved tail).
            emit.set_generated_hint(generated);
            let outcome = emit.observe(tok);
            if outcome.stop == Some(StopReason::GrammarViolation) {
                // Rejected before emit — not consumed, not added to the repeat
                // context, not streamed, not counted. Treat as EOS for this turn.
                render_client_events(
                    stdout,
                    id,
                    &outcome.events,
                    t0.elapsed().as_millis() as u64,
                    false,
                );
                hit_eos = true;
                break;
            }
            // Count/bake/render a committed token only when the emitter actually
            // emitted it (non-empty events). qwen35 always emits a `Committed`
            // event (even on EOS / held bytes), so this is a no-op there; the
            // deepseek4 emitter returns NO events for an accepted EOS, so that
            // terminator is neither counted into `generated` nor baked into
            // `conversation_tokens` — byte-matching the bespoke ds4 loop (which
            // broke on accepted-EOS before push/increment). Track whether the
            // observed token is state-committable: it becomes the window's
            // pending seed (bonus / last consumed), so empty-event EOS must not
            // terminal-flush or history-bake.
            pending_seed_committable = spec_outcome_seed_committable(&outcome);
            if pending_seed_committable {
                emitted.push(tok);
                render_client_events_with_logprob(
                    stdout,
                    id,
                    &outcome.events,
                    t0.elapsed().as_millis() as u64,
                    false,
                    token_logprob(spec.as_ref(), consumed, tok).as_ref(),
                );
                generated += 1;
            }
            // Observed (including empty-event EOS): counts toward the consumed
            // prefix and the position-advancing raw decode log.
            consumed += 1;
            raw_decode.push(tok);
            // Generation-intervention hook: the emitter may request tokens to
            // FORCE after this one, suppressing the step's terminator (cohere2moe
            // empty-turn guard / think-budget force-close). Default empty for
            // every other emitter ⇒ this branch never taken, loop byte-identical.
            // Forced advance runs only after host/GPU are aligned to the consumed
            // prefix (never from an ahead-of-history full-window cursor).
            let forced = emit.take_forced();
            if !forced.is_empty() {
                forced_after = forced;
                break;
            }
            match outcome.stop {
                Some(StopReason::Eos) | Some(StopReason::StopSequence) => {
                    if semantic_stop.is_none() {
                        semantic_stop = outcome.stop;
                    }
                    hit_eos = true;
                    break;
                }
                Some(StopReason::ThinkCap) => {
                    if semantic_stop.is_none() {
                        semantic_stop = outcome.stop;
                    }
                    think_cap_hit = true;
                    break;
                }
                Some(StopReason::GrammarViolation) => unreachable!("handled above"),
                None => {}
            }
        }
        // Host cursor: advance by the observed prefix only (C8 pure helper).
        // Inline emitted/generated already reflect event-nonempty tokens; the
        // helper is authoritative for position + next seed from `consumed`.
        // When consumed==0 the helper falls back to step.next_seed — override
        // with the pre-window seed so we never install an unobserved bonus.
        let host = spec_host_advance_after_step(
            position_before,
            0,
            Vec::new(),
            &committed_tail,
            step.next_seed,
            consumed,
        );
        position = host.position;
        seed_token = if consumed == 0 {
            // No new decode tokens observed (budget/grammar before first tok).
            raw_decode.last().copied().unwrap_or(first_token)
        } else {
            host.seed_token
        };
        // A window verifies its seed row plus the drafts it proposed.
        if !ar_step && retire.observe(committed_tail.len(), step.proposed + 1, position) {
            eprintln!(
                "[spec-retire] id={id} drafter={} retired to AR at position {position} (generated {generated}, {spec_cycles} cycles, tau {:.2})",
                spec.name(),
                spec_accepted as f64 / spec_cycles as f64,
            );
        }

        // Strict-prefix semantic stop: drop unobserved speculative tail from
        // target + drafter. Qwen4 MTP and Qwen4 DFlash2 first try a
        // window-local repair (restore the pre-window target, replay only the
        // consumed prefix)
        // for both a terminal strict prefix and a non-terminal one (a forced
        // intervention the window cap did not absorb), so neither pays a
        // full-history re-prefill nor drops live cache metadata. Other
        // speculators keep the terminal-only repair attempt. Unrepaired
        // continue-generation paths rebuild the exact KV-resident prefix;
        // unrepaired completed requests reset and invalidate cache metadata so
        // they do not pay a full-history replay before returning.
        // Full-window observe keeps the step's already-committed GPU state.
        //
        // Capacity-aware: admit BEFORE reset/prefill. Realign is full-history
        // replay after reset (compact_offset cleared) — never overrun
        // physical_cap/ctx_capacity and never silently reconstruct compacted
        // state from an invalid oversize history. Abort/prefill errors share
        // the single fail-closed terminal (no second done/error).
        let keep = consumed.min(committed_tail.len());
        let mut strict_prefix_action =
            spec_strict_prefix_action(keep, committed_tail.len(), hit_eos || think_cap_hit);
        // A load price sample only when no forced token, repair or realign ran.
        let window_steady =
            strict_prefix_action == SpecStrictPrefixAction::None && forced_after.is_empty();
        if spec_window_repair_attempt(strict_prefix_action, qwen4_window_capped, ar_step) {
            // Must run right after the window is observed and before any
            // further step / forced advance / prefill / reset on the
            // speculator: the retained pre-window snapshot is only valid until
            // then. `true` leaves target + drafter at the pre-window state plus
            // the replayed consumed prefix, with the last consumed token
            // pending for the normal terminal flush / forced advance — the
            // exact state a Realign or terminal reset would reconstruct.
            // A terminal DFlash window on a resident single-card Qwen3.5
            // target does not run its restore-and-replay forward here: it rides
            // the deferred pending seed, so `decode_ms` and the `done` event
            // stop at the last token. The next consumer of the live state runs
            // it first (`settle_deferred_spec_seed`); a cold prefill, `reset`,
            // `unload` and `load` drop it with the state it would repair.
            let defer_repair = spec_defer_terminal_repair(
                strict_prefix_action,
                defer_terminal_flush,
                pp.is_some(),
                spec.name(),
                forced_after.is_empty(),
                spec_should_flush_pending_seed(emit.grammar_violated(), pending_seed_committable),
            );
            if defer_repair {
                deferred_repair = Some(hipfire_loader::DeferredWindowRepair {
                    window_start: position_before,
                    window_seed,
                    consumed: committed_tail[..keep].to_vec(),
                });
            }
            let repair_result = if defer_repair {
                Ok(true)
            } else {
                spec_repair_terminal_prefix(
                    pp.as_deref_mut(),
                    gpu,
                    spec.as_mut(),
                    slot,
                    position_before,
                    window_seed,
                    &committed_tail[..keep],
                )
            };
            let repaired = match repair_result {
                Ok(repaired) => repaired,
                Err(e) => {
                    let ep = spec_rollback_live(
                        &mut m.seq_pos,
                        &mut m.conversation_tokens,
                        &mut m.prefill_checkpoints,
                        &mut m.dflash_checkpoints,
                        &mut m.asst_turn_cache,
                        gpu,
                        pp.as_deref_mut(),
                        slot,
                        spec.as_mut(),
                    );
                    emit_fail_closed_error(
                        stdout,
                        Some(id),
                        &format!("terminal prefix repair failed: {e}"),
                        "gpu",
                        true,
                        &ep,
                    );
                    drop(guard);
                    return None;
                }
            };
            if hipfire_config::developer_var("HIPFIRE_QWEN_CACHE_TRACE")
                .ok()
                .as_deref()
                == Some("1")
            {
                eprintln!(
                    "[qwen-cache window-repair] window_start={} consumed={} terminal={} repaired={} deferred={}",
                    position_before,
                    keep,
                    strict_prefix_action == SpecStrictPrefixAction::RepairForTerminal,
                    repaired,
                    defer_repair
                );
            }
            if repaired {
                strict_prefix_action = SpecStrictPrefixAction::None;
            }
        }
        if strict_prefix_action == SpecStrictPrefixAction::RepairForTerminal {
            // Unrepaired terminal: speculators without a repairable window drop
            // live state via the target's terminal reset and conversation-LCP
            // invalidation at turn end. Qwen4's durable session snapshots
            // remain available for the next request.
            let reset_error =
                spec_reset_for_realign(pp.as_deref_mut(), gpu, spec.as_mut(), slot, true);
            if let Some(msg) = reset_error {
                let ep = spec_rollback_live(
                    &mut m.seq_pos,
                    &mut m.conversation_tokens,
                    &mut m.prefill_checkpoints,
                    &mut m.dflash_checkpoints,
                    &mut m.asst_turn_cache,
                    gpu,
                    pp.as_deref_mut(),
                    slot,
                    spec.as_mut(),
                );
                emit_fail_closed_error(
                    stdout,
                    Some(id),
                    &format!("terminal prefix reset failed: {msg}"),
                    "gpu",
                    true,
                    &ep,
                );
                drop(guard);
                return None;
            }
            terminal_cache_invalidated = true;
            pending_seed_committable = false;
            position = 0;
        }
        if strict_prefix_action == SpecStrictPrefixAction::Realign {
            let plan = spec_prefix_realign_plan(&prompt_tokens, first_token, &raw_decode);
            if let Err(msg) = spec_prefix_realign_admit(&plan, m.physical_cap, ctx_capacity) {
                let ep = spec_rollback_live(
                    &mut m.seq_pos,
                    &mut m.conversation_tokens,
                    &mut m.prefill_checkpoints,
                    &mut m.dflash_checkpoints,
                    &mut m.asst_turn_cache,
                    gpu,
                    pp.as_deref_mut(),
                    slot,
                    spec.as_mut(),
                );
                emit_fail_closed_error(stdout, Some(id), &msg, "validation", false, &ep);
                drop(guard);
                return None;
            }
            let reset_error =
                spec_reset_for_realign(pp.as_deref_mut(), gpu, spec.as_mut(), slot, false);
            if let Some(msg) = reset_error {
                let ep = spec_rollback_live(
                    &mut m.seq_pos,
                    &mut m.conversation_tokens,
                    &mut m.prefill_checkpoints,
                    &mut m.dflash_checkpoints,
                    &mut m.asst_turn_cache,
                    gpu,
                    pp.as_deref_mut(),
                    slot,
                    spec.as_mut(),
                );
                emit_fail_closed_error(
                    stdout,
                    Some(id),
                    &format!("prefix realign reset failed: {msg}"),
                    "gpu",
                    true,
                    &ep,
                );
                drop(guard);
                return None;
            }
            let id_for_realign = id.to_string();
            let realign = spec_prefill(
                pp.as_deref_mut(),
                gpu,
                spec.as_mut(),
                slot,
                session_route,
                &plan.replay,
                &plan.replay,
                0,
                false,
                None,
                &|| check_abort(&id_for_realign),
            );
            match realign {
                Ok(PrefillOutcome::Ready { first_token: _ }) => {
                    // Prefill argmax is NOT history — host seed/position follow
                    // the pure plan (processed prefix + unwritten pending seed).
                    debug_assert_eq!(plan.replay.len(), plan.position);
                    position = plan.position;
                    seed_token = plan.seed_token;
                }
                Ok(PrefillOutcome::Aborted) => {
                    // One cancel terminal only — classified by rollback attestation.
                    let ep = spec_rollback_live(
                        &mut m.seq_pos,
                        &mut m.conversation_tokens,
                        &mut m.prefill_checkpoints,
                        &mut m.dflash_checkpoints,
                        &mut m.asst_turn_cache,
                        gpu,
                        pp.as_deref_mut(),
                        slot,
                        spec.as_mut(),
                    );
                    emit_spec_cancel_after_rollback(stdout, id, generated, &ep);
                    return None;
                }
                Err(e) => {
                    let msg = format!("spec_prefix_realign: {e}");
                    let ep = spec_rollback_live(
                        &mut m.seq_pos,
                        &mut m.conversation_tokens,
                        &mut m.prefill_checkpoints,
                        &mut m.dflash_checkpoints,
                        &mut m.asst_turn_cache,
                        gpu,
                        pp.as_deref_mut(),
                        slot,
                        spec.as_mut(),
                    );
                    emit_fail_closed_error(stdout, Some(id), &msg, "validation", false, &ep);
                    drop(guard);
                    return None;
                }
            }
        }

        // Forced-token injection (cohere2moe generation guards; no-op for every
        // other emitter — `take_forced` defaulted empty). Host/GPU are aligned
        // to the observed prefix (full window or realigned strict prefix).
        //
        // Pending-seed transaction via shared [`apply_spec_forced_pending_seed`]
        // (same path as begin-triggered force): hard budget clip, stop-prefix
        // stage/observe before GPU, trigger retained when committable, last
        // forced pending once, abort latch + exclusive terminal,
        // pending_seed_committable from each forced observe. Stopped returns
        // the terminal cause so we break without further force or spec.step.
        // Bounded by the emitter's re-entry guard (e.g. MAX_EOS_SUPPRESS).
        if !forced_after.is_empty() {
            let forced_all = std::mem::take(&mut forced_after);
            match apply_spec_forced_pending_seed(
                &forced_all,
                &mut generated,
                max_tokens,
                &mut seed_token,
                &mut position,
                &mut raw_decode,
                &mut emitted,
                &mut pending_seed_committable,
                emit.as_mut(),
                gpu,
                pp.as_deref_mut(),
                slot,
                spec.as_mut(),
                stdout,
                id,
                t0,
                &mut m.seq_pos,
                &mut m.conversation_tokens,
                &mut m.prefill_checkpoints,
                &mut m.dflash_checkpoints,
                &mut m.asst_turn_cache,
                m.physical_cap,
            ) {
                SpecForcedApplyResult::Terminal => {
                    drop(guard);
                    return None;
                }
                SpecForcedApplyResult::Stopped(reason) => {
                    if semantic_stop.is_none() && spec_stop_is_semantic(Some(reason)) {
                        semantic_stop = Some(reason);
                    }
                    match reason {
                        StopReason::ThinkCap => think_cap_hit = true,
                        StopReason::Eos
                        | StopReason::StopSequence
                        | StopReason::GrammarViolation => hit_eos = true,
                    }
                }
                SpecForcedApplyResult::Applied | SpecForcedApplyResult::Skipped => {}
            }
        }
        if floor_policy.driver() {
            floor_run.window_done(
                floor_action,
                keep,
                spec_floor_rows(ar_step, step.proposed),
                position_before,
                position,
                window_steady,
                &committed_tail[..keep],
            );
        }
        if hit_eos || think_cap_hit {
            break;
        }
        if mtp_phase_timing {
            eprintln!(
                "QWEN35_MTP_LOOP {{\"event\":\"mtp_loop\",\"pos\":{position_before},\"loop_us\":{}}}",
                mtp_outer_t0.elapsed().as_micros() as u64,
            );
        }
    }

    // The last window is never observed (no next mark). A stored snapshot
    // whose live prices drifted is deleted here, once per request end, never
    // per token; this load keeps deciding on it.
    let floor_report = (floor_owner == FloorOwner::Driver).then(|| match spec.floor_control() {
        hipfire_runtime::spec::FloorControl::Driver(df) => {
            df.retire_stale_snapshot();
            floor_run.report(Some(df))
        }
        _ => floor_run.report(None),
    });
    // Snapshot the emitter's state needed by the post-loop bookkeeping before
    // the terminal `finish` consumes it: the full streamed-token stream (for the
    // asst-turn cache) and whether a committed token tripped the grammar matcher.
    let streamed_tokens = emit.streamed_tokens().to_vec();
    let grammar_violated = emit.grammar_violated();

    // Safe-terminal pending-seed flush: every normal exit leaves one unprocessed
    // seed (see SpecPendingSeedTx). Forward it exactly once so KV/DeltaNet/
    // drafter-hidden end on the same logical token as conversation history.
    // Skip on grammar fail-closed (rollback wipes state) and when the pending
    // seed is intentionally non-committable (DS4 empty-event EOS — position
    // still reflects already-processed prior seeds/drafts; no GPU forward /
    // history bake of the terminator). Cancel/error already returned above.
    //
    // A resident single-card Qwen3.5 target defers that forward instead
    // (`LoadedModel::spec_deferred_seed`): the host record advances past the
    // seed as if it were fed, and the next consumer of the live state feeds it
    // (the same one-token forced advance at the same position) or, on a cold
    // prefill, drops it. Fed here, the forward was still running when the next
    // request arrived, and that request's prefill waited for it (~25 ms of
    // warm TTFT on a 27B target) even when it then reset the state.
    if spec_should_flush_pending_seed(grammar_violated, pending_seed_committable) {
        let tx = spec_terminal_pending_seed_tx(seed_token);
        if check_abort(id) {
            let _ = classify_forced_gpu_advance(true);
            // A repair left for the pending seed has not run: the kept prefix
            // below is only valid on the repaired state.
            if let Some(repair) = deferred_repair.take() {
                let repaired = spec_repair_terminal_prefix(
                    pp.as_deref_mut(),
                    gpu,
                    spec.as_mut(),
                    slot,
                    repair.window_start,
                    repair.window_seed,
                    &repair.consumed,
                );
                if !matches!(repaired, Ok(true)) {
                    let ep = spec_rollback_live(
                        &mut m.seq_pos,
                        &mut m.conversation_tokens,
                        &mut m.prefill_checkpoints,
                        &mut m.dflash_checkpoints,
                        &mut m.asst_turn_cache,
                        gpu,
                        pp.as_deref_mut(),
                        slot,
                        spec.as_mut(),
                    );
                    emit_spec_cancel_after_rollback(stdout, id, generated, &ep);
                    drop(guard);
                    return None;
                }
            }
            // The seed is emitted but not yet fed: same committed boundary as
            // the loop-top cancel.
            let ep = spec_cancel_epilogue_live(
                &mut m.seq_pos,
                &mut m.conversation_tokens,
                &mut m.prefill_checkpoints,
                &mut m.dflash_checkpoints,
                &mut m.asst_turn_cache,
                gpu,
                pp.as_deref_mut(),
                slot,
                spec.as_mut(),
                &prompt_tokens,
                &emitted,
                position,
                pending_seed_committable.then_some(seed_token),
            );
            emit_spec_cancel_after_rollback(stdout, id, generated, &ep);
            drop(guard);
            return None;
        }
        if defer_terminal_flush && pp.is_none() {
            m.spec_deferred_seed = Some(hipfire_loader::DeferredSpecSeed {
                token: seed_token,
                position,
                repair: deferred_repair.take(),
            });
        } else {
            debug_assert!(
                deferred_repair.is_none(),
                "a deferred window repair needs the deferred pending seed to carry it"
            );
            let abort_latched = std::cell::Cell::new(false);
            let abort_cb = || {
                if check_abort(id) {
                    abort_latched.set(true);
                    true
                } else {
                    false
                }
            };
            let flush_res = match spec_forced_advance(
                pp.as_deref_mut(),
                gpu,
                spec.as_mut(),
                slot,
                &tx.commit,
                position,
                &abort_cb,
            ) {
                Ok(true) => Ok(()),
                Ok(false) => {
                    match slot.spec_advance(gpu, &tx.commit, position, false, &abort_cb, None) {
                        Ok(SpecAdvance::Ready { .. }) => Ok(()),
                        Ok(SpecAdvance::Aborted) => {
                            abort_latched.set(true);
                            Ok(())
                        }
                        Err(e) => Err(e),
                    }
                }
                Err(e) => Err(e),
            };
            if let Err(e) = flush_res {
                let ep = spec_rollback_live(
                    &mut m.seq_pos,
                    &mut m.conversation_tokens,
                    &mut m.prefill_checkpoints,
                    &mut m.dflash_checkpoints,
                    &mut m.asst_turn_cache,
                    gpu,
                    pp.as_deref_mut(),
                    slot,
                    spec.as_mut(),
                );
                emit_spec_failure_terminal(stdout, id, "forced", &e.to_string(), &ep);
                drop(guard);
                return None;
            }
            let abort_observed = abort_latched.get() || check_abort(id);
            if matches!(
                classify_forced_gpu_advance(abort_observed),
                ForcedGpuAdvanceKind::Cancelled
            ) {
                let ep = spec_rollback_live(
                    &mut m.seq_pos,
                    &mut m.conversation_tokens,
                    &mut m.prefill_checkpoints,
                    &mut m.dflash_checkpoints,
                    &mut m.asst_turn_cache,
                    gpu,
                    pp.as_deref_mut(),
                    slot,
                    spec.as_mut(),
                );
                emit_spec_cancel_after_rollback(stdout, id, generated, &ep);
                drop(guard);
                return None;
            }
        }
        position = position.saturating_add(tx.position_delta);
        // seed_token remains the flushed token; no further unprocessed seed.
    }

    m.seq_pos = position;
    // Bake the FULL conversation (prefill + decode) into conversation_tokens
    // so subsequent turns can compute LCP against it. Previously this stored
    // only the decoded portion (`emitted`), making the next non-dflash turn
    // full-reset because no system/user prefix was present.
    // Host raw/conversation stay exact even when client events were held.
    // An unrepaired terminal invalidates only the live KV/recurrent state, so
    // only the KV mirrors (conversation LCP + checkpoints) drop. The
    // assistant-turn cache is keyed by emitted content, not KV state: its
    // verbatim IDs stay valid, and keeping them keeps this route's next-turn
    // splice identical to the AR route's (which never clears it per turn).
    m.conversation_tokens = if terminal_cache_invalidated {
        free_checkpoints(&mut m.prefill_checkpoints, gpu);
        free_checkpoints(&mut m.dflash_checkpoints, gpu);
        Vec::new()
    } else {
        let mut v = Vec::with_capacity(prompt_tokens.len() + emitted.len());
        v.extend_from_slice(&prompt_tokens);
        v.extend_from_slice(&emitted);
        v
    };

    // Grammar-violation cleanup: the speculator wrote KV + DN state for the
    // rejected token(s) before the post-acceptance grammar check saw them.
    // Those slots are now poisoned — force a full reset via the production
    // epilogue so the wrapper can attest truthful `rolled_back`.
    let mut fail_closed_rollback = None;
    if grammar_violated {
        eprintln!("[grammar-dflash] grammar violation — forcing full KV/DN reset for next turn");
        fail_closed_rollback = Some(spec_rollback_live(
            &mut m.seq_pos,
            &mut m.conversation_tokens,
            &mut m.prefill_checkpoints,
            &mut m.dflash_checkpoints,
            &mut m.asst_turn_cache,
            gpu,
            pp.as_deref_mut(),
            slot,
            spec.as_mut(),
        ));
    }

    // Restore the target bundle into m.state via the slot guard's Drop, before
    // the wrapper's end-of-turn cache bookkeeping (which no longer needs the slot).
    drop(guard);

    // Terminal `finish` flush — parses tool calls from the decoded text and
    // renders the `tool_calls` ClientEvent. The arch-specific epilogue (the
    // asst-turn cache store + the `done` envelope) is the WRAPPER's job: it
    // differs per arch (qwen35: `dflash`/`tau`/`cycles` + ChatML token-replay
    // cache; ds4: `spec_k`/`spec_windows`/`spec_accept_pct`), so this core
    // returns a `SpecRun` summary instead of writing them itself.
    let finish = emit.finish();
    // A malformed finish reason also needs a truthful rollback when grammar did
    // not already reset (state may still be baked), and so does an unfinished
    // tool call the model ended the turn inside. At a pure length exit that
    // call is an ordinary `length` terminal instead: state intact, same rule
    // as the wrapper's classifier and AR. A turn that ended inside `<think>`
    // keeps its state too: it is a reasoning-only `stop` (or `length`).
    let length_exit = ctx_exhausted
        || qwen_dflash_hit_length_cap(
            generated,
            max_tokens,
            finish.decoded_eot,
            semantic_stop.is_some(),
        );
    let truncated_call = finish.finish_reason == "truncated_tool_call";
    if fail_closed_rollback.is_none()
        && ((truncated_call && !length_exit) || finish.finish_reason == "malformed_protocol")
    {
        // Guard already dropped — reset via host-held bundle/speculator.
        fail_closed_rollback = Some(production_fail_closed_rollback(m, gpu, None, None));
    }
    // Safe Done paths must not release held tool_calls events on fail-closed.
    let release_events = fail_closed_rollback.is_none();
    if release_events {
        render_client_events(stdout, id, &finish.events, 0, true);
    }

    let t_end = Instant::now();
    Some(SpecRun {
        generated,
        spec_cycles,
        spec_accepted,
        spec_retired_at: if floor_policy.driver() {
            floor_run.retired_at
        } else {
            retire.retired_at()
        },
        ar_steps,
        floor: floor_report,
        streamed_tokens,
        prefill_tokens_len: prefill_tokens.len(),
        finish,
        grammar_violated,
        semantic_stop,
        ctx_exhausted,
        fail_closed_rollback,
        prefill_s: t_prefill.duration_since(t0).as_secs_f64(),
        total_s: t_end.duration_since(t0).as_secs_f64(),
        decode_s: t_end.duration_since(t_prefill).as_secs_f64(),
    })
}

/// Wire `kind` for one successful MTP decode window. Classified from the route
/// actually taken *before* the step (and before ngram acceptance can retire MTP).
pub fn mtp_window_timing_kind(
    used_ngram: bool,
    mtp_ngram: bool,
    mtp_retired: bool,
) -> &'static str {
    if used_ngram {
        "ngram"
    } else if mtp_ngram && mtp_retired {
        "ar"
    } else {
        "mtp"
    }
}

/// Build one `mtp_window_timings[]` record from already-measured microsecond deltas.
/// Pure: no clocks or launch counters. Field names match the wire schema exactly.
pub fn mtp_window_timing_record(
    kind: &str,
    wall_us: u64,
    draft_lookup_us: u64,
    launch_us: u64,
    h2d_us: u64,
    d2h_us: u64,
    d2d_us: u64,
    memset_us: u64,
    stream_sync_us: u64,
    event_sync_us: u64,
    device_sync_us: u64,
    graph_launch_us: u64,
) -> serde_json::Value {
    serde_json::json!({
        "kind": kind,
        "wall_us": wall_us,
        "draft_lookup_us": draft_lookup_us,
        "launch_us": launch_us,
        "h2d_us": h2d_us,
        "d2h_us": d2h_us,
        "d2d_us": d2d_us,
        "memset_us": memset_us,
        "stream_sync_us": stream_sync_us,
        "event_sync_us": event_sync_us,
        "device_sync_us": device_sync_us,
        "graph_launch_us": graph_launch_us,
    })
}

/// Attach `mtp_window_timings` to the staged `done` object only when host timing
/// is enabled. Disabled path leaves the field absent (not null).
pub fn attach_mtp_window_timings(
    pending_done: &mut serde_json::Value,
    host_timing: bool,
    timings: Vec<serde_json::Value>,
) {
    if host_timing {
        pending_done["mtp_window_timings"] = serde_json::Value::Array(timings);
    }
}

/// PP decode seam: classify one forward-committed token through the shared
/// Qwen AR semantic producer (`commit_and_classify`), exactly as single-card
/// does. The caller's `publish_after_forward` already advanced
/// conversation/stream/seq_pos, so the raw-commit closure only reports that
/// stream position and the token's new decoded bytes. Emits the optional
/// `committed` event, then reasoning/token events through the producer's
/// filter -> think router -> stop matcher -> tool router. Returns `true` when
/// the turn ended (decoded EOT or a stop-sequence match).
fn pp_classify_committed_token(
    semantic: &mut crate::ar::QwenArSemanticProducer,
    stdout: &mut impl std::io::Write,
    id: &str,
    token: u32,
    stream_pos: usize,
    new_bytes: &[u8],
    elapsed_ms: u64,
) -> Result<bool, ToolRouteError> {
    semantic.commit_and_classify(
        stdout,
        token,
        || (stream_pos, new_bytes),
        |pos, out| emit_committed_event(out, id, token, pos, elapsed_ms),
    )
}

/// Fail-closed terminal for a PP semantic classify/finish error: attested
/// mesh rollback, then one request-scoped validation error.
fn pp_semantic_fail_closed(
    m: &mut LoadedModel,
    gpu: &mut rdna_compute::Gpu,
    stdout: &mut std::io::Stdout,
    id: &str,
    phase: &str,
    err: &dyn std::fmt::Display,
) {
    let ep = crate::common::reset_mesh_request_state(m, Some(gpu));
    emit_fail_closed_error_for_route(
        crate::ar::GenerationRoute::PipelineParallel,
        stdout,
        Some(id),
        &format!("pipeline-parallel semantic {phase}: {err}"),
        "validation",
        false,
        &ep,
    );
    let _ = stdout.flush();
}

/// Multi-GPU pipeline-parallel AR decode (Stage 7 of #58). Mirrors the pp=1
/// `generate` Qwen3.5 branch feature-for-feature: ChatFrame ChatML wrap,
/// the shared `QwenArSemanticProducer` (EOT filter, reasoning/content split,
/// tool router, finish_reason), LoopGuard n-gram
/// detection, repeat penalty, attractor block on unclosed tool/think
/// openers, max_think_tokens force-close, budget-alert nudge, ChatML \n
/// trailer. Forward calls fan out to per-device tensors via
/// `gpus.devices[dev]` and `scratch_set.per_device[dev]`; the final
/// sample lives on `gpus.output_device`. DFlash, VL and
/// arch_id < 5 are refused upstream at load.

#[allow(clippy::too_many_arguments)]
pub fn generate_multi(
    m: &mut LoadedModel,
    gpu: &mut rdna_compute::Gpu,
    stdout: &mut std::io::Stdout,
    id: &str,
    prompt: &str,
    system_prompt: Option<&str>,
    temp: f32,
    top_p: f32,
    top_k: Option<u32>,
    min_p: Option<f32>,
    max_tokens: usize,
    repeat_penalty: f32,
    _repeat_window: usize,
    presence_penalty: f32,
    frequency_penalty: f32,
    budget_alert_at_tok: usize,
    budget_alert_text: &str,
    max_think_tokens: usize,
    assistant_prefix: hipfire_runtime::prompt_frame::AssistantPrefix,
    tools: Option<&[serde_json::Value]>,
    messages_history: Option<&[hipfire_runtime::prompt_frame::Message]>,
    reasoning_effort: Option<&str>,
    enable_thinking: bool,
    // Per-request sampler seed (see hipfire-engine::request_seed_for). Replaces
    // the historical fixed 0x13579BDF that made PP>1 same-prompt requests
    // byte-identical at temp>0.
    request_seed: u64,
) {
    // Borrow `tokenizer` per-use (never held across whole-`m` calls): the
    // pre-prefill resets below reborrow `m` through the canonical reset.
    let prompt_est = m.tokenizer.as_ref().unwrap().encode(prompt).len() + 20;
    // A full render (history through the chat template) cold-resets below anyway
    // and re-occupies the same positions, so a reset here could never create room.
    let full_render =
        crate::ar::full_render_path(messages_history.is_some(), m.chat_template.is_some());
    if crate::ar::context_full_resets(full_render, m.seq_pos, prompt_est, max_tokens, m.max_seq) {
        eprintln!(
            "[daemon] context full ({}/{}) — resetting conversation",
            m.seq_pos, m.max_seq
        );
        m.seq_pos = 0;
        m.conversation_tokens.clear();
        free_checkpoints(&mut m.prefill_checkpoints, gpu);
        free_checkpoints(&mut m.dflash_checkpoints, gpu);
        // Canonical recurrent reset (G4.7 E4): pp-aware, accumulates every
        // bind/memset error instead of swallowing them. KV compact_offset is
        // handled inside. On failure fail closed rather than serving over
        // dirty state (practically unreachable on healthy GPUs).
        if let Err(e) = crate::common::reset_qwen35_recurrent(m, gpu) {
            let ep = crate::common::reset_mesh_request_state(m, Some(gpu));
            let msg = format!("context reset failed: {e}");
            emit_fail_closed_error_for_route(
                crate::ar::GenerationRoute::PipelineParallel,
                stdout,
                Some(id),
                &msg,
                "gpu",
                true,
                &ep,
            );
            let _ = stdout.flush();
            return;
        }
        if let Some(ad) = m.kv_adaptive.as_mut() {
            if let Some(b) = m.state.as_mut().and_then(|s| {
                (s.as_mut() as &mut dyn Any).downcast_mut::<hipfire_arch_qwen35::Qwen35Bundle>()
            }) {
                ad.reset_with_cache(gpu, &mut b.kv_cache);
            } else {
                ad.reset();
            }
        }
    }
    let tokenizer = m.tokenizer.as_ref().unwrap();

    let im_end = tokenizer.encode("<|im_end|>");
    let nl = tokenizer.encode("\n");
    let q_tokens = tokenizer.encode(prompt);

    // ChatML framing, same shape as the single-GPU AR generate(): with a
    // chat_template render via JinjaChatFrame so structured tools/messages
    // reach the upstream template (q_tokens is unused; the rendered prompt
    // string is re-tokenized straight through); otherwise the hand-rolled
    // ChatFrame::Plain scaffold. LFM2.5 (arch_id 11) REQUIRES its embedded
    // Jinja chat_template — Plain omits LFM2's `<|startoftext|>` BOS.
    // hunt3 H-A: drop the `seq_pos == 0` gate (PR #389 removed it from generate()).
    // With the gate, turn 2+ fell through to the Plain scaffold, dropping the
    // system prompt and the full history replay that render_messages provides.
    // Now Jinja renders the full conversation every turn; the cold-reset block
    // below (guarded on seq_pos > 0) re-zeros recurrent state so the full render
    // writes from position 0 instead of appending to the prior turn's KV/DeltaNet.
    let try_jinja = m.chat_template.is_some();
    // Request flag seeds Plain fallback only. Successful Jinja owns the
    // generation suffix — derive initial think from the rendered tail.
    let mut started_in_think = matches!(
        assistant_prefix,
        hipfire_runtime::prompt_frame::AssistantPrefix::OpenThink
    );
    let new_tokens = if try_jinja {
        let template = m.chat_template.as_ref().unwrap();
        let frame = hipfire_runtime::prompt_frame::JinjaChatFrame {
            tokenizer,
            template,
            system: system_prompt,
            user: prompt,
            enable_thinking,
            bos_token: None,
            reasoning_strength: None,
            reasoning_effort,
        };
        let render_result = if tools.is_some() || messages_history.is_some() {
            let synthesized: Vec<hipfire_runtime::prompt_frame::Message>;
            let messages_slice: &[hipfire_runtime::prompt_frame::Message] = match messages_history {
                Some(m) => m,
                None => {
                    let mut v = Vec::new();
                    if let Some(sys) = system_prompt {
                        v.push(hipfire_runtime::prompt_frame::Message {
                            role: hipfire_runtime::prompt_frame::Role::System,
                            content: sys.to_string(),
                            reasoning_content: None,
                            name: None,
                            rendered_name: None,
                            tool_calls: Vec::new(),
                            tool_call_id: None,
                            tool_plan: String::new(),
                        });
                    }
                    v.push(hipfire_runtime::prompt_frame::Message {
                        role: hipfire_runtime::prompt_frame::Role::User,
                        content: prompt.to_string(),
                        reasoning_content: None,
                        name: None,
                        rendered_name: None,
                        tool_calls: Vec::new(),
                        tool_call_id: None,
                        tool_plan: String::new(),
                    });
                    synthesized = v;
                    &synthesized
                }
            };
            frame.render_messages(messages_slice, tools, None)
        } else {
            frame.render()
        };
        match render_result {
            Ok(rendered) => {
                started_in_think = render_tail_opens_think(&rendered);
                tokenizer.encode(&rendered)
            }
            Err(e) => {
                if reasoning_effort.is_some() {
                    emit_active_attempt_error(
                        stdout,
                        Some(id),
                        &format!("jinja render: {e}"),
                        "validation",
                        false,
                        false,
                    );
                    let _ = stdout.flush();
                    return;
                }
                eprintln!("[daemon] jinja render failed in pp path ({e}) — falling back to Plain");
                hipfire_runtime::prompt_frame::ChatFrame {
                    tokenizer,
                    system: if m.seq_pos == 0 { system_prompt } else { None },
                    user: "",
                    assistant_prefix,
                    raw: false,
                }
                .build_with_user_tokens(&q_tokens)
            }
        }
    } else {
        hipfire_runtime::prompt_frame::ChatFrame {
            tokenizer,
            system: if m.seq_pos == 0 { system_prompt } else { None },
            user: "",
            assistant_prefix,
            raw: false,
        }
        .build_with_user_tokens(&q_tokens)
    };

    // hunt3 H-A: under Jinja the full conversation (system + history) is
    // re-rendered every turn, so turn 2+ must cold-reset BEFORE the budget guard
    // + prefill — otherwise the full render appends to the prior turn's dirty
    // KV / DeltaNet / checkpoint state (stale recurrent state → drift; the
    // system prompt was also being silently dropped on turn 2+). DN/KV core
    // is the canonical `reset_qwen35_recurrent` (G4.7 E4); the `tokenizer`
    // rebind below keeps its loan from spanning the whole-`m` call. Same
    // shape as the context-full reset at the top of this fn and generate()'s
    // `jinja_active && seq_pos > 0` block.
    if try_jinja && m.seq_pos > 0 {
        m.seq_pos = 0;
        m.conversation_tokens.clear();
        free_checkpoints(&mut m.prefill_checkpoints, gpu);
        free_checkpoints(&mut m.dflash_checkpoints, gpu);
        // Canonical recurrent reset (G4.7 E4): pp-aware, accumulates every
        // bind/memset error instead of swallowing them. KV compact_offset is
        // handled inside. No m-derived loan spans this block (the `tokenizer`
        // borrow below starts after it), so the whole-`m` call compiles. On
        // failure fail closed rather than serving over dirty state
        // (practically unreachable on healthy GPUs).
        if let Err(e) = crate::common::reset_qwen35_recurrent(m, gpu) {
            let ep = crate::common::reset_mesh_request_state(m, Some(gpu));
            let msg = format!("prompt-cache reset failed: {e}");
            emit_fail_closed_error_for_route(
                crate::ar::GenerationRoute::PipelineParallel,
                stdout,
                Some(id),
                &msg,
                "gpu",
                true,
                &ep,
            );
            let _ = stdout.flush();
            return;
        }
        if let Some(b) = m.state.as_mut().and_then(|s| {
            (s.as_mut() as &mut dyn Any).downcast_mut::<hipfire_arch_llama::LlamaBundle>()
        }) {
            b.kv.compact_offset = 0;
        }
    }
    // Rebind `tokenizer` past the cold-reset above: the pre-reset borrow
    // ended at its last use, and this fresh borrow starts after the
    // whole-`m` canonical reset call, so no loan spans it.
    let tokenizer = m.tokenizer.as_ref().unwrap();

    let trailer = nl.len();
    let max_tokens = crate::common::fit_max_tokens(
        max_tokens,
        m.seq_pos + new_tokens.len() + trailer,
        m.physical_cap,
    );
    if m.seq_pos
        .saturating_add(new_tokens.len())
        .saturating_add(max_tokens)
        .saturating_add(trailer)
        > m.physical_cap
    {
        emit_active_attempt_error(
            stdout,
            Some(id),
            &format!("request exceeds loaded KV budget: seq_pos={} + prefill={} + max_tokens={} + trailer={} > physical_cap={} — reload model with a larger max_seq", m.seq_pos, new_tokens.len(), max_tokens, trailer, m.physical_cap),
            "context_length",
            false,
            false
        );
        let _ = stdout.flush();
        return;
    }

    let im_end_token = if im_end.len() == 1 {
        Some(im_end[0])
    } else {
        None
    };
    let tool_call_pair = match (
        tokenizer.special_token_id("<tool_call>"),
        tokenizer.special_token_id("</tool_call>"),
    ) {
        (Some(o), Some(c)) => Some((o, c)),
        _ => None,
    };
    let think_pair = match (
        tokenizer.special_token_id("<think>"),
        tokenizer.special_token_id("</think>"),
    ) {
        (Some(o), Some(c)) => Some((o, c)),
        _ => None,
    };

    let prefill_tokens = new_tokens.len();
    let cached_tokens = m.seq_pos;
    let t0 = Instant::now();
    if crate::engine::pp::run(
        m,
        gpu,
        stdout,
        crate::engine::pp::Request {
            id,
            prompt: &new_tokens,
            im_end: im_end_token,
            newline: &nl,
            started_in_think,
            temperature: temp,
            top_p,
            top_k,
            min_p,
            max_tokens,
            repeat_penalty,
            repeat_window: _repeat_window,
            presence_penalty,
            frequency_penalty,
            budget_alert_at_tok,
            budget_alert_text,
            max_think_tokens,
            tools,
            seed: request_seed as u32,
        },
    ) {
        return;
    }
    let tokenizer = m.tokenizer.as_ref().unwrap();

    let Some(b) = m.state.as_mut().and_then(|s| {
        (s.as_mut() as &mut dyn Any).downcast_mut::<hipfire_arch_qwen35::Qwen35Bundle>()
    }) else {
        unreachable!()
    };
    let config = &b.config;
    let weights = &b.weights;
    let scratch_set = b.pp_scratch_set.as_ref().unwrap();
    let kv = &mut b.kv_cache;
    let dn = &mut b.dn_state;
    let gpus = m.pp_gpus.as_mut().unwrap();

    let dev_last = gpus.output_device;
    let vocab_size = config.vocab_size;
    // Effective penalty window = request `_repeat_window` (default 128),
    // bounded by repeat_buf capacity (2048). Default stays 128; the wide buffer
    // only enables a larger window when a request explicitly sets one.
    let repeat_buf_cap =
        (scratch_set.per_device[dev_last].repeat_buf.buf.size() / 4).min(_repeat_window.max(1));

    // hunt3 M-C: grammar-guided decoding for pp>1 (mirrors generate() ~8168).
    // Without this, a pp>1 + tools request samples unconstrained once the model
    // commits to <tool_call>, reproducing the ChatML-noise-in-tool_call-body
    // attractor the single-GPU path masks via the qwen35 Matcher. The decoded
    // vocab is built into a request-local Vec rather than cached on `m`
    // (m.decoded_vocab) because `m` is already mutably borrowed here (kv/dn/gpus)
    // — pp>1 + tools is uncommon, so the per-request decode is acceptable.
    let grammar_enabled = hipfire_runtime::prompt_frame::qwen35_grammar_on(
        hipfire_config::developer_var("HIPFIRE_QWEN35_GRAMMAR")
            .ok()
            .as_deref(),
        &m.model_path,
    );
    let tool_schemas_qwen: Vec<hipfire_arch_qwen35::grammar::ToolSchema> = if grammar_enabled {
        tools
            .map(|arr| {
                arr.iter()
                    .filter_map(|t| {
                        let func = t.get("function").unwrap_or(t);
                        let name = func
                            .get("name")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.is_empty())?
                            .to_string();
                        let required: Vec<String> = func
                            .get("parameters")
                            .and_then(|p| p.get("required"))
                            .and_then(|r| r.as_array())
                            .map(|arr| {
                                arr.iter()
                                    .filter_map(|v| v.as_str().map(String::from))
                                    .collect()
                            })
                            .unwrap_or_default();
                        Some(hipfire_arch_qwen35::grammar::ToolSchema { name, required })
                    })
                    .collect()
            })
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let grammar_active = !tool_schemas_qwen.is_empty();
    let mut grammar_matcher = hipfire_arch_qwen35::grammar::Matcher::with_config(
        tool_schemas_qwen,
        hipfire_arch_qwen35::grammar_config::resolve_qwen35_grammar_config(),
    );
    let grammar_vocab: Vec<String> = if grammar_active {
        let n = tokenizer.vocab_size();
        (0..n).map(|id| tokenizer.decode(&[id as u32])).collect()
    } else {
        Vec::new()
    };
    let mut grammar_mask: Vec<bool> = vec![true; grammar_vocab.len()];

    crate::ar::emit_generation_start(
        crate::ar::GenerationRoute::PipelineParallel,
        stdout,
        id,
        started_in_think,
    );

    if let Err(e) = qwen35::forward_prefill_batch_multi(
        gpus,
        weights,
        config,
        &new_tokens,
        m.seq_pos,
        kv,
        dn,
        scratch_set,
    ) {
        // G4.7: attested PP rollback covers every device (DN/KV/host reset +
        // per-device graph invalidate + per-device sync). Terminal identical
        // except `rolled_back` is now attested.
        let ep = crate::common::reset_mesh_request_state(m, Some(gpu));
        emit_fail_closed_error_for_route(
            crate::ar::GenerationRoute::PipelineParallel,
            stdout,
            Some(id),
            &format!("forward_prefill_batch_multi: {}", e),
            "validation",
            false,
            &ep,
        );
        let _ = stdout.flush();
        return;
    }
    // The PP prompt ends ordinary prefill: one seal before decode.
    if let Err(e) = dn.seal_streams(&mut gpus.devices[0], m.seq_pos + new_tokens.len()) {
        let ep = crate::common::reset_mesh_request_state(m, Some(gpu));
        emit_fail_closed_error_for_route(
            crate::ar::GenerationRoute::PipelineParallel,
            stdout,
            Some(id),
            &format!("GDN stream seal: {e}"),
            "validation",
            false,
            &ep,
        );
        let _ = stdout.flush();
        return;
    }
    m.seq_pos += new_tokens.len();
    m.conversation_tokens.extend_from_slice(&new_tokens);
    // Test-only fault seam (G4.7, mirrors dense G4.10): fires after GPU/KV
    // mutation, before any token visibility. Armed alongside the
    // serve-fault-inject hook by `test_fault_after_prefill:true`; the daemon
    // guard disarms the leftover arm on request end.
    if crate::common::take_generation_fault_after_prefill() {
        let ep = crate::common::reset_mesh_request_state(m, Some(gpu));
        emit_fail_closed_error_for_route(
            crate::ar::GenerationRoute::PipelineParallel,
            stdout,
            Some(id),
            "injected fault after prefill",
            "gpu",
            true,
            &ep,
        );
        return;
    }

    if check_abort(id) {
        // G4.9: the mesh dispatcher resets recurrent state and attests
        // graph invalidation + synchronization on every PP device.
        let ep = crate::common::reset_mesh_request_state(m, Some(gpu));
        crate::common::emit_cancel_after_rollback_for_route(
            crate::ar::GenerationRoute::PipelineParallel,
            stdout,
            id,
            0,
            &ep,
        );
        return;
    }

    // ngram scope: generated tokens only (matches pp=1).
    let ngram_scope_start = m.conversation_tokens.len();

    let mut rng_state: u32 = request_seed as u32;

    let attractor_pairs: Vec<(u32, u32)> = tool_call_pair
        .into_iter()
        .chain(think_pair.into_iter())
        .collect();

    // First sample on the output device.
    let ngram_scope = &m.conversation_tokens[ngram_scope_start..];
    let mut blocked0: Vec<u32> = Vec::new();
    sampler::collect_unclosed_attractor_blocks(ngram_scope, &attractor_pairs, 20, 2, &mut blocked0);
    let cfg0 = SamplerConfig {
        temperature: temp,
        top_p,
        repeat_penalty,
        repeat_window: repeat_buf_cap,
        presence_penalty,
        frequency_penalty,
        blocked_tokens: blocked0,
        top_k,
        min_p,
    };
    // hunt3 M-C: grammar-gated first sample (GPU fast path when matcher free;
    // CPU mask-then-sample when constraining). Matches generate()'s tok0 site.
    let tok0 = {
        let s_last = &scratch_set.per_device[dev_last];
        let g_last = &mut gpus.devices[dev_last];
        if grammar_active && !grammar_matcher.is_free() {
            let _ = g_last.bind_thread();
            let mut logits = g_last
                .download_f32(&s_last.logits)
                .unwrap_or_else(|_| vec![0.0f32; vocab_size]);
            grammar_matcher.token_mask(&grammar_vocab, &mut grammar_mask);
            hipfire_arch_qwen35::grammar::Matcher::apply_mask_to_logits(&grammar_mask, &mut logits);
            sampler::sample_cpu(&mut logits, ngram_scope, &cfg0)
        } else {
            sampler::sample(
                g_last,
                &s_last.logits,
                &s_last.sample_buf,
                &s_last.repeat_buf,
                vocab_size,
                ngram_scope,
                &cfg0,
                &mut rng_state,
            )
        }
    };
    if grammar_active {
        grammar_matcher.advance(&tokenizer.decode(&[tok0]));
    }
    let t_prefill = Instant::now();
    let mut next_token = tok0;

    let mut generated = 0usize;
    let mut streamed_tokens: Vec<u32> = Vec::new();
    let mut bytes_fed_to_filter = 0usize;
    // Shared Qwen AR semantic producer (qwen35 EOT filter, think router, tool
    // router, stop matcher): the single-card route's sole wire authority. PP
    // refuses `stop` upstream (`supports_stop`), so the matcher stays empty.
    let mut semantic = crate::ar::QwenArSemanticProducer::new_with_tool_protocol(
        id,
        started_in_think,
        tools.is_some_and(|t| !t.is_empty()),
    );
    let mut alert_fired = false;
    let mut think_count: usize = 0;
    let mut prev_in_think: bool = false;
    let mut force_answer_latched = false;
    let think_open_tok = tokenizer.special_token_id("<think>");
    let max_total_think = hipfire_runtime::config::get().max_total_think_tokens;
    let mut total_think_tokens: usize = 0;
    // Post-latch answer bound. Once the think-cap latches we force-close <think>
    // and ask the model to answer; but `total_think_tokens` only advances
    // in-think, so a model that rambles a NON-think answer (or re-opens <think>
    // in a tight loop the force-close keeps re-closing) never trips the +256 EOS
    // and runs to max_tokens. Mark the latch position and hard-EOS once
    // generation runs this many tokens past it — generous for a real final
    // answer, bounded against runaway.
    let post_latch_answer_budget: usize =
        hipfire_config::developer_var("HIPFIRE_POST_LATCH_ANSWER_TOKENS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(768);
    let mut latch_gen_mark: Option<usize> = None;
    let loop_guard =
        hipfire_runtime::loop_guard::LoopGuard::from_config(hipfire_runtime::config::get());
    // A terminator ended the turn (vs. the budget running out).
    let mut decoded_eot = false;
    while generated < max_tokens {
        if check_abort(id) {
            // G4.9: the mesh dispatcher resets recurrent state and attests
            // graph invalidation + synchronization on every PP device.
            let ep = crate::common::reset_mesh_request_state(m, Some(gpu));
            crate::common::emit_cancel_after_rollback_for_route(
                crate::ar::GenerationRoute::PipelineParallel,
                stdout,
                id,
                generated,
                &ep,
            );
            return;
        }
        // Commit the sampled token only after its device/KV mutation succeeds.
        // A forward error therefore cannot publish a token before the
        // fail-closed terminal. The test seam is deliberately after the real
        // forward returns successfully, but still before any token visibility.
        if let Err(e) = publish_after_forward(
            qwen35::forward_scratch_multi(
                gpus,
                weights,
                config,
                next_token,
                m.seq_pos,
                kv,
                dn,
                scratch_set,
            ),
            || {
                m.seq_pos += 1;
                generated += 1;
                m.conversation_tokens.push(next_token);
                streamed_tokens.push(next_token);
            },
        ) {
            // G4.7: attested PP rollback covers every device (DN/KV/host reset +
            // per-device graph invalidate + per-device sync). Terminal identical
            // except `rolled_back` is now attested.
            let ep = crate::common::reset_mesh_request_state(m, Some(gpu));
            emit_fail_closed_error_for_route(
                crate::ar::GenerationRoute::PipelineParallel,
                stdout,
                Some(id),
                &format!("forward_scratch_multi decode: {}", e),
                "validation",
                false,
                &ep,
            );
            let _ = stdout.flush();
            return;
        }
        // Test-only fault seam (G4.7): fires after the first decode forward's
        // actual GPU/KV mutation, before any token visibility.
        if generated == 1 && crate::common::take_generation_fault_after_first_decode() {
            let ep = crate::common::reset_mesh_request_state(m, Some(gpu));
            emit_fail_closed_error_for_route(
                crate::ar::GenerationRoute::PipelineParallel,
                stdout,
                Some(id),
                "injected fault after first decode",
                "gpu",
                true,
                &ep,
            );
            return;
        }
        let all_bytes = tokenizer.decode_bytes(&streamed_tokens);
        let new_bytes = &all_bytes[bytes_fed_to_filter..];
        bytes_fed_to_filter = all_bytes.len();
        let filter_stop = match pp_classify_committed_token(
            &mut semantic,
            stdout,
            id,
            next_token,
            streamed_tokens.len() - 1,
            new_bytes,
            t0.elapsed().as_millis() as u64,
        ) {
            Ok(stop) => stop,
            Err(e) => {
                pp_semantic_fail_closed(m, gpu, stdout, id, "classify", &e);
                return;
            }
        };
        if filter_stop {
            decoded_eot = true;
            break;
        }

        if next_token == config.eos_token
            || im_end_token == Some(next_token)
            || tokenizer.is_terminator(next_token)
        {
            decoded_eot = true;
            break;
        }
        // max_think_tokens / force-answer enforcement: same decoded-text scan
        // as pp=1, but all recurrent-state writes route through *_multi.
        let force_answer_now = check_force_answer(id);
        if force_answer_now {
            force_answer_latched = true;
        }
        if max_think_tokens > 0 || force_answer_now || force_answer_latched || max_total_think > 0 {
            let raw_so_far = tokenizer.decode_bytes(&streamed_tokens);
            let raw_str = std::str::from_utf8(&raw_so_far).unwrap_or("");
            let in_think = currently_in_think(raw_str, started_in_think);
            if in_think {
                total_think_tokens += 1;
            }
            if max_total_think > 0 && total_think_tokens >= max_total_think {
                force_answer_latched = true;
            }
            if force_answer_latched && latch_gen_mark.is_none() {
                latch_gen_mark = Some(generated);
            }
            if max_total_think > 0 && in_think && total_think_tokens >= max_total_think + 256 {
                eprintln!("[think-cap] id={} — total think {} exceeded cap {}+256 while still thinking; forcing EOS", id, total_think_tokens, max_total_think);
                break;
            }
            if let Some(mark) = latch_gen_mark {
                if generated.saturating_sub(mark) >= post_latch_answer_budget {
                    eprintln!("[think-cap] id={} — {} tokens since think-cap latch without finishing; forcing EOS", id, generated.saturating_sub(mark));
                    break;
                }
            }
            if max_think_tokens > 0 {
                if in_think {
                    if !prev_in_think {
                        think_count = 1;
                    } else {
                        think_count += 1;
                    }
                } else {
                    think_count = 0;
                }
                prev_in_think = in_think;
            }
            let budget_hit = max_think_tokens > 0 && think_count >= max_think_tokens;
            let request_cap_latched_now = latch_request_think_cap(
                budget_hit,
                generated,
                &mut force_answer_latched,
                &mut latch_gen_mark,
            );

            if in_think && (budget_hit || force_answer_now || force_answer_latched) {
                if request_cap_latched_now {
                    eprintln!(
                        "[think-cap] id={} — per-request think cap {} reached; closing <think>",
                        id, max_think_tokens
                    );
                } else if force_answer_now {
                    eprintln!(
                        "[force-answer] id={} — closing <think> mid-turn to commit to the answer",
                        id
                    );
                }
                let close_tokens = tokenizer.encode(&think_continuation());
                let budget_left = max_tokens.saturating_sub(generated);
                let take = close_tokens.len().min(budget_left);
                for &t in &close_tokens[..take] {
                    if let Err(e) = publish_after_forward(
                        qwen35::forward_scratch_multi(
                            gpus,
                            weights,
                            config,
                            t,
                            m.seq_pos,
                            kv,
                            dn,
                            scratch_set,
                        ),
                        || {
                            m.seq_pos += 1;
                            m.conversation_tokens.push(t);
                            streamed_tokens.push(t);
                        },
                    ) {
                        let ep = crate::common::reset_mesh_request_state(m, Some(gpu));
                        emit_fail_closed_error_for_route(
                            crate::ar::GenerationRoute::PipelineParallel,
                            stdout,
                            Some(id),
                            &format!("max_think close forward_scratch_multi: {}", e),
                            "validation",
                            false,
                            &ep,
                        );
                        let _ = stdout.flush();
                        return;
                    }
                    // hunt3 M-C: keep the grammar matcher in sync over force-closed
                    // </think> tokens, exactly as generate() does (~8591). Without
                    // this a tools request that force-closes <think> leaves the
                    // matcher stale → malformed tool calls after the forced close.
                    if grammar_active {
                        grammar_matcher.advance(&tokenizer.decode(&[t]));
                    }
                    let all_bytes = tokenizer.decode_bytes(&streamed_tokens);
                    let new_bytes = &all_bytes[bytes_fed_to_filter..];
                    bytes_fed_to_filter = all_bytes.len();
                    let close_stop = match pp_classify_committed_token(
                        &mut semantic,
                        stdout,
                        id,
                        t,
                        streamed_tokens.len() - 1,
                        new_bytes,
                        t0.elapsed().as_millis() as u64,
                    ) {
                        Ok(stop) => stop,
                        Err(e) => {
                            pp_semantic_fail_closed(m, gpu, stdout, id, "think close classify", &e);
                            return;
                        }
                    };
                    generated += 1;
                    if close_stop {
                        decoded_eot = true;
                        break;
                    }
                }
                think_count = 0;
                prev_in_think = false;
                if decoded_eot || generated >= max_tokens {
                    break;
                }
            }
        }

        // N-gram loop detector (token-side, no GPU work).
        if let Some(hipfire_runtime::loop_guard::StopReason::NgramRepeat { count, .. }) =
            loop_guard.check(&streamed_tokens)
        {
            let window_len = loop_guard.window_len(streamed_tokens.len());
            let _ = writeln!(
                stdout,
                r#"{{"type":"info","id":"{}","message":"ngram loop detected (4gram repeated {}× in last {} tokens) — forcing EOS"}}"#,
                id, count, window_len
            );
            let _ = stdout.flush();
            break;
        }

        // Budget-alert injection: gated to inside an open <think> block.
        if !alert_fired
            && budget_alert_at_tok > 0
            && generated >= budget_alert_at_tok
            && !budget_alert_text.is_empty()
        {
            alert_fired = true;
            let raw_so_far = tokenizer.decode_bytes(&streamed_tokens);
            let raw_str = std::str::from_utf8(&raw_so_far).unwrap_or("");
            let in_think = currently_in_think(raw_str, started_in_think);
            if !in_think {
                let _ = writeln!(
                    stdout,
                    r#"{{"type":"info","id":"{}","message":"budget_alert skipped: not inside an open <think> block"}}"#,
                    id
                );
                let _ = stdout.flush();
                let ngram_scope = &m.conversation_tokens[ngram_scope_start..];
                let mut blocked: Vec<u32> = Vec::new();
                sampler::collect_unclosed_attractor_blocks(
                    ngram_scope,
                    &attractor_pairs,
                    20,
                    2,
                    &mut blocked,
                );
                if force_answer_latched {
                    if let Some(t) = think_open_tok {
                        blocked.push(t);
                    }
                }
                let cfg = SamplerConfig {
                    temperature: temp,
                    top_p,
                    repeat_penalty,
                    repeat_window: repeat_buf_cap,
                    presence_penalty,
                    frequency_penalty,
                    blocked_tokens: blocked,
                    top_k,
                    min_p,
                };
                // hunt3 M-C: grammar-gated budget-alert resample.
                next_token = {
                    let s_last = &scratch_set.per_device[dev_last];
                    let g_last = &mut gpus.devices[dev_last];
                    if grammar_active && !grammar_matcher.is_free() {
                        let _ = g_last.bind_thread();
                        let mut logits = g_last
                            .download_f32(&s_last.logits)
                            .unwrap_or_else(|_| vec![0.0f32; vocab_size]);
                        grammar_matcher.token_mask(&grammar_vocab, &mut grammar_mask);
                        hipfire_arch_qwen35::grammar::Matcher::apply_mask_to_logits(
                            &grammar_mask,
                            &mut logits,
                        );
                        sampler::sample_cpu(&mut logits, ngram_scope, &cfg)
                    } else {
                        sampler::sample(
                            g_last,
                            &s_last.logits,
                            &s_last.sample_buf,
                            &s_last.repeat_buf,
                            vocab_size,
                            ngram_scope,
                            &cfg,
                            &mut rng_state,
                        )
                    }
                };
                if grammar_active {
                    grammar_matcher.advance(&tokenizer.decode(&[next_token]));
                }
                continue;
            }
            let nudge_tokens = tokenizer.encode(budget_alert_text);
            let budget_left = max_tokens.saturating_sub(generated);
            let nudge_len = nudge_tokens.len().min(budget_left);
            let need_kv = m
                .seq_pos
                .saturating_add(nudge_len)
                .saturating_add(
                    max_tokens
                        .saturating_sub(generated)
                        .saturating_sub(nudge_len),
                )
                .saturating_add(nl.len());
            if nudge_len > 0 && need_kv <= m.physical_cap {
                for &tok in &nudge_tokens[..nudge_len] {
                    if let Err(e) = publish_after_forward(
                        qwen35::forward_scratch_multi(
                            gpus,
                            weights,
                            config,
                            tok,
                            m.seq_pos,
                            kv,
                            dn,
                            scratch_set,
                        ),
                        || {
                            m.seq_pos += 1;
                            m.conversation_tokens.push(tok);
                            streamed_tokens.push(tok);
                        },
                    ) {
                        let ep = crate::common::reset_mesh_request_state(m, Some(gpu));
                        emit_fail_closed_error_for_route(
                            crate::ar::GenerationRoute::PipelineParallel,
                            stdout,
                            Some(id),
                            &format!("budget_alert forward_scratch_multi: {}", e),
                            "validation",
                            false,
                            &ep,
                        );
                        let _ = stdout.flush();
                        return;
                    }
                    let all_bytes2 = tokenizer.decode_bytes(&streamed_tokens);
                    let new_bytes2 = &all_bytes2[bytes_fed_to_filter..];
                    bytes_fed_to_filter = all_bytes2.len();
                    let nudge_stop = match pp_classify_committed_token(
                        &mut semantic,
                        stdout,
                        id,
                        tok,
                        streamed_tokens.len() - 1,
                        new_bytes2,
                        t0.elapsed().as_millis() as u64,
                    ) {
                        Ok(stop) => stop,
                        Err(e) => {
                            pp_semantic_fail_closed(
                                m,
                                gpu,
                                stdout,
                                id,
                                "budget_alert classify",
                                &e,
                            );
                            return;
                        }
                    };
                    generated += 1;
                    if nudge_stop {
                        decoded_eot = true;
                        break;
                    }
                }
            } else if nudge_len < nudge_tokens.len() {
                let _ = writeln!(
                    stdout,
                    r#"{{"type":"info","id":"{}","message":"budget_alert clipped or skipped: nudge_len={} budget_left={}"}}"#,
                    id, nudge_len, budget_left
                );
                let _ = stdout.flush();
            } else {
                let _ = writeln!(
                    stdout,
                    r#"{{"type":"info","id":"{}","message":"budget_alert skipped: not enough KV headroom"}}"#,
                    id
                );
                let _ = stdout.flush();
            }
            if decoded_eot || generated >= max_tokens {
                break;
            }
        }

        // Steady-state sample.
        let ngram_scope = &m.conversation_tokens[ngram_scope_start..];
        let mut blocked: Vec<u32> = Vec::new();
        sampler::collect_unclosed_attractor_blocks(
            ngram_scope,
            &attractor_pairs,
            20,
            2,
            &mut blocked,
        );
        if force_answer_latched {
            if let Some(t) = think_open_tok {
                blocked.push(t);
            }
        }
        let cfg = SamplerConfig {
            temperature: temp,
            top_p,
            repeat_penalty,
            repeat_window: repeat_buf_cap,
            presence_penalty,
            frequency_penalty,
            blocked_tokens: blocked,
            top_k,
            min_p,
        };
        // hunt3 M-C: grammar-gated steady-state sample.
        next_token = {
            let s_last = &scratch_set.per_device[dev_last];
            let g_last = &mut gpus.devices[dev_last];
            if grammar_active && !grammar_matcher.is_free() {
                let _ = g_last.bind_thread();
                let mut logits = g_last
                    .download_f32(&s_last.logits)
                    .unwrap_or_else(|_| vec![0.0f32; vocab_size]);
                grammar_matcher.token_mask(&grammar_vocab, &mut grammar_mask);
                hipfire_arch_qwen35::grammar::Matcher::apply_mask_to_logits(
                    &grammar_mask,
                    &mut logits,
                );
                sampler::sample_cpu(&mut logits, ngram_scope, &cfg)
            } else {
                sampler::sample(
                    g_last,
                    &s_last.logits,
                    &s_last.sample_buf,
                    &s_last.repeat_buf,
                    vocab_size,
                    ngram_scope,
                    &cfg,
                    &mut rng_state,
                )
            }
        };
        if grammar_active {
            let was_detected = grammar_matcher.attractor_detected();
            grammar_matcher.advance(&tokenizer.decode(&[next_token]));
            if !was_detected && grammar_matcher.attractor_detected() {
                eprintln!(
                    "[grammar-ngram pp] attractor detected in tool_call args at gen={} — forcing close",
                    generated,
                );
            }
        }
    }

    // Shared end-of-stream semantic drain + terminal classification: the same
    // producer finish single-card uses. Releases text the filter / think
    // router / stop matcher held back (a trailing partial `<think>` marker, a
    // stop prefix) through the same reasoning/token routing as the loop, and
    // resolves finish_reason (EOT beats length; open think => stop).
    let hit_length_cap = generated >= max_tokens && !decoded_eot;
    let (finish, _visible_for_cache) = match semantic.finish(stdout, hit_length_cap) {
        Ok(pair) => pair,
        Err(e) => {
            pp_semantic_fail_closed(m, gpu, stdout, id, "finish", &e);
            return;
        }
    };

    // ChatML \n trailer so the next turn opens cleanly.
    if im_end_token == Some(*m.conversation_tokens.last().unwrap_or(&0)) && !nl.is_empty() {
        for &t in &nl {
            if let Err(e) = publish_after_forward(
                qwen35::forward_scratch_multi(
                    gpus,
                    weights,
                    config,
                    t,
                    m.seq_pos,
                    kv,
                    dn,
                    scratch_set,
                ),
                || {
                    m.seq_pos += 1;
                    m.conversation_tokens.push(t);
                },
            ) {
                let ep = crate::common::reset_mesh_request_state(m, Some(gpu));
                emit_fail_closed_error_for_route(
                    crate::ar::GenerationRoute::PipelineParallel,
                    stdout,
                    Some(id),
                    &format!("trailer forward_scratch_multi: {}", e),
                    "validation",
                    false,
                    &ep,
                );
                let _ = stdout.flush();
                return;
            }
        }
    }

    // Timing + pending done fixed before handshake so commit_ready carries
    // the exact eventual done payload. Abort rolls back + emits one
    // cancellation lifecycle (or fail-closed error if unattested).
    let t_end = Instant::now();
    let total_s = t_end.duration_since(t0).as_secs_f64();
    let prefill_s = t_prefill.duration_since(t0).as_secs_f64();
    let decode_s = t_end.duration_since(t_prefill).as_secs_f64();
    let tok_s = if total_s > 0.0 {
        generated as f64 / total_s
    } else {
        0.0
    };
    let prefill_tok_s = if prefill_s > 0.0 {
        prefill_tokens as f64 / prefill_s
    } else {
        0.0
    };
    let decode_tok_s = if decode_s > 0.0 {
        generated as f64 / decode_s
    } else {
        0.0
    };
    let mut pending_done = serde_json::json!({
        "type": "done",
        "id": id,
        "tokens": generated,
        "tok_s": (tok_s * 10.0).round() / 10.0,
        "prefill_tokens": prefill_tokens,
        "cached_tokens": cached_tokens,
        "prefill_ms": (prefill_s * 1000.0 * 10.0).round() / 10.0,
        "prefill_tok_s": (prefill_tok_s * 10.0).round() / 10.0,
        "decode_tok_s": (decode_tok_s * 10.0).round() / 10.0,
        "decode_ms": ((decode_s * 1000.0) * 10.0).round() / 10.0,
        "ttft_ms": (prefill_s * 1000.0 * 10.0).round() / 10.0,
        "attempt_id": active_attempt_id(),
        "finish_reason": finish.finish_reason,
    });
    stage_terminal_tool_calls(
        &mut pending_done,
        finish.finish_reason,
        &finish.wire_tool_calls,
    );
    let decision = await_client_terminal_commit(stdout, id, &pending_done);
    if decision != ClientTerminalDecision::Commit {
        // G4.9: the mesh dispatcher resets recurrent state and attests graph
        // invalidation + synchronization on every PP device.
        let ep = crate::common::reset_mesh_request_state(m, Some(gpu));
        crate::common::emit_cancel_after_rollback_for_route(
            crate::ar::GenerationRoute::PipelineParallel,
            stdout,
            id,
            generated,
            &ep,
        );
        return;
    }
    crate::ar::emit_generation_done_value(
        crate::ar::GenerationRoute::PipelineParallel,
        stdout,
        &pending_done,
    );
}
/// Mesh-carrier entry point for the existing pipeline-parallel Qwen route.
///
/// G4.9 deliberately keeps the proven `generate_multi` loop and its wire
/// behavior. This named carrier is the lifecycle boundary used by dispatch;
/// all reset/terminal ownership remains in the existing route implementation.
#[allow(clippy::too_many_arguments)]
pub fn generate_mesh_carrier(
    m: &mut LoadedModel,
    gpu: &mut rdna_compute::Gpu,
    stdout: &mut std::io::Stdout,
    id: &str,
    prompt: &str,
    system_prompt: Option<&str>,
    temp: f32,
    top_p: f32,
    top_k: Option<u32>,
    min_p: Option<f32>,
    max_tokens: usize,
    repeat_penalty: f32,
    repeat_window: usize,
    presence_penalty: f32,
    frequency_penalty: f32,
    budget_alert_at_tok: usize,
    budget_alert_text: &str,
    max_think_tokens: usize,
    assistant_prefix: hipfire_runtime::prompt_frame::AssistantPrefix,
    tools: Option<&[serde_json::Value]>,
    messages_history: Option<&[hipfire_runtime::prompt_frame::Message]>,
    reasoning_effort: Option<&str>,
    enable_thinking: bool,
    request_seed: u64,
) {
    generate_multi(
        m,
        gpu,
        stdout,
        id,
        prompt,
        system_prompt,
        temp,
        top_p,
        top_k,
        min_p,
        max_tokens,
        repeat_penalty,
        repeat_window,
        presence_penalty,
        frequency_penalty,
        budget_alert_at_tok,
        budget_alert_text,
        max_think_tokens,
        assistant_prefix,
        tools,
        messages_history,
        reasoning_effort,
        enable_thinking,
        request_seed,
    );
}

// --- Auto-appended shared helpers (shared-temp, dedup at merge) ---

/// Open the DS4 EP wire contract before prefill can eventually emit tokens.
///
/// EP owns its generation loop instead of routing through the single-device
/// AR/spec emitters, so it must establish the same contract latch explicitly.
pub fn emit_ds4_ep_gen_start(stdout: &mut impl std::io::Write, id: &str, think_mode: ThinkMode) {
    emit_gen_start(
        stdout,
        id,
        !matches!(think_mode, ThinkMode::NonThink),
        ds4_gen_start_contract_version(),
    );
}

/// Speculative wire terminal after `Qwen35Emit::finish` + length/EOT known.
/// Length without decoded EOT never releases calls, but stores a complete
/// call-less body; malformed is error XOR done. Final-budget EOT beats length.
#[derive(Debug, Clone)]
pub enum QwenDflashWireTerminal {
    Malformed {
        message: String,
        class: &'static str,
        retryable: bool,
        rolled_back: bool,
    },
    Done {
        finish_reason: &'static str,
        release_tool_calls: bool,
        store_cache: bool,
        /// Producer-authorized fingerprint text (visible only).
        fingerprint_text: String,
        wire_tool_calls: Vec<hipfire_runtime::prompt_frame::ToolCall>,
    },
}

/// Emitter stop reasons that are semantic terminals (not grammar fail-closed).
/// Survives into SpecRun so wrappers classify stop/tool_calls over length when
/// `generated == max_tokens`.
pub fn spec_stop_is_semantic(stop: Option<StopReason>) -> bool {
    matches!(
        stop,
        Some(StopReason::Eos) | Some(StopReason::StopSequence) | Some(StopReason::ThinkCap)
    )
}

/// Production terminal + cache decision for Qwen DFlash/spec epilogue.
/// Shared by `generate_dflash` and deterministic non-GPU tests.
pub fn qwen_dflash_wire_terminal(
    finish: &FinishSummary,
    hit_length_cap: bool,
    grammar_violated: bool,
    visible_for_cache: &str,
    // Truthful rollback attestation from the production epilogue.
    // Unit tests that do not drive GPU reset pass `false`.
    rolled_back: bool,
) -> QwenDflashWireTerminal {
    if finish.finish_reason == "malformed_protocol" {
        return QwenDflashWireTerminal::Malformed {
            message: "malformed tool protocol".to_string(),
            class: "validation",
            retryable: false,
            rolled_back,
        };
    }
    // An unfinished tool call is a nonretryable unsafe terminal (error XOR
    // done) when the model ended the turn inside it. Running out of budget
    // there is an ordinary length stop — no calls, no cache — exactly as AR
    // classifies it (`qwen_ar_finish_route`).
    if finish.finish_reason == "truncated_tool_call" && !hit_length_cap {
        return QwenDflashWireTerminal::Malformed {
            message: "malformed tool protocol".to_string(),
            class: "validation",
            retryable: false,
            rolled_back,
        };
    }
    // Grammar failure is error-only: no done/calls/cache.
    if grammar_violated {
        return QwenDflashWireTerminal::Malformed {
            message: "grammar violation during speculative decode".to_string(),
            class: "validation",
            retryable: false,
            rolled_back,
        };
    }
    if hit_length_cap {
        // Hidden calls cannot be described by the call-less client echo.
        // Truncated tool bodies also remain unstored.
        let call_in_body =
            !finish_summary_held_tool_calls(finish).is_empty() || finish.tool_calls > 0;
        let store_cache = finish.finish_reason != "truncated_tool_call" && !call_in_body;
        return QwenDflashWireTerminal::Done {
            finish_reason: "length",
            release_tool_calls: false,
            store_cache,
            // An unstored turn carries no fingerprint (nothing may key on it).
            fingerprint_text: if store_cache {
                normalize_asst_turn_for_fingerprint(visible_for_cache)
            } else {
                String::new()
            },
            wire_tool_calls: Vec::new(),
        };
    }
    // The model ended the turn inside `<think>`: the reasoning already
    // streamed and the turn stops with no answer and no calls on the wire.
    // The completed stop IS cacheable: the whole generated body is stored
    // verbatim in the content slot beside the router's reasoning text (the
    // shared `qwen_cached_turn_entry` contract), so history replays the
    // unclosed span as one body and never synthesizes a `</think>` inside it.
    // Visible prose before the span (if any) is the fingerprint text. A
    // completed call in the body is not described by that call-less
    // fingerprint, so such a turn stays uncached (as in
    // `qwen_ar_finish_route`). Same as AR's `QwenArTerminalCause::OpenThink`.
    if finish.open_think {
        let call_in_body =
            !finish_summary_held_tool_calls(finish).is_empty() || finish.tool_calls > 0;
        return QwenDflashWireTerminal::Done {
            finish_reason: "stop",
            release_tool_calls: false,
            store_cache: !call_in_body,
            fingerprint_text: normalize_asst_turn_for_fingerprint(visible_for_cache),
            wire_tool_calls: Vec::new(),
        };
    }
    let held = finish_summary_held_tool_calls(finish);
    let fingerprint_text = normalize_asst_turn_for_fingerprint(visible_for_cache);
    if !held.is_empty() || finish.tool_calls > 0 {
        QwenDflashWireTerminal::Done {
            finish_reason: "tool_calls",
            release_tool_calls: true,
            store_cache: true,
            fingerprint_text,
            wire_tool_calls: held,
        }
    } else {
        QwenDflashWireTerminal::Done {
            finish_reason: "stop",
            release_tool_calls: false,
            store_cache: true,
            fingerprint_text,
            wire_tool_calls: Vec::new(),
        }
    }
}

/// Store decision for the legacy (non-semantic-v2) assistant-turn cache,
/// shared by the DFlash/DSpark spec route and llama AR. The legacy entry is
/// keyed on the visible text only, so a body that carries a think span
/// (or started inside one) is never stored: its reasoning would splice into
/// another conversation with the same visible answer, or into a think-off
/// turn after the `<think></think>` primer (HIPF-227).
pub fn legacy_asst_turn_action(
    hit_length: bool,
    open_think: bool,
    started_in_think: bool,
    decoded_full: &str,
    wire_calls: &[hipfire_runtime::prompt_frame::ToolCall],
) -> TurnCacheAction {
    let has_think =
        started_in_think || decoded_full.contains("<think>") || decoded_full.contains("</think>");
    if hit_length || open_think || has_think {
        return TurnCacheAction::skip();
    }
    // Strips the literal `<|im_end|>` the client never echoes back.
    let visible = strip_think_for_fingerprint(decoded_full);
    TurnCacheAction {
        store: true,
        fingerprint_text: hipfire_runtime::tokenizer::maybe_normalize_prompt(&visible).into_owned(),
        tool_calls: wire_calls.to_vec(),
    }
}

/// Publish a legacy turn: content-only full body under the action's fingerprint.
pub fn store_legacy_asst_turn(m: &mut LoadedModel, action: &TurnCacheAction, cached_seq: Vec<u32>) {
    let _ = apply_turn_cache_action(
        |fp, seq| {
            if hipfire_config::developer_var("HIPFIRE_QWEN_CACHE_TRACE")
                .ok()
                .as_deref()
                == Some("1")
            {
                eprintln!(
                    "[qwen-cache store legacy] fp={:#018x} cached_seq={} tool_calls={}",
                    fp,
                    seq.len(),
                    action.tool_calls.len(),
                );
            }
            m.asst_turn_cache.insert(
                fp,
                hipfire_runtime::prompt_frame::CachedAssistantTurn {
                    reasoning: None,
                    tools: Vec::new(),
                    content: Some(hipfire_runtime::prompt_frame::CachedAssistantBody {
                        token_ids: seq,
                        text: String::new(),
                    }),
                },
            );
        },
        action,
        cached_seq,
    );
}

pub fn qwen_dflash_cache_action(terminal: &QwenDflashWireTerminal) -> TurnCacheAction {
    match terminal {
        QwenDflashWireTerminal::Malformed { .. } => TurnCacheAction::skip(),
        QwenDflashWireTerminal::Done {
            store_cache,
            fingerprint_text,
            wire_tool_calls,
            ..
        } => TurnCacheAction {
            store: *store_cache,
            fingerprint_text: fingerprint_text.clone(),
            tool_calls: wire_tool_calls.clone(),
        },
    }
}

/// The one `asst_turn_cache` value contract for an emitted Qwen assistant turn,
/// shared by the AR route and the spec (MTP/DFlash) route: the FULL generated
/// body verbatim plus, when the turn thought, the producer reasoning text.
/// The jinja lookup ([`qwen_jinja_lookup_turn`]) replays it identically for
/// either producer, so both routes splice byte-identical history.
///
/// The reasoning text is the router's SSE `reasoning` channel, which the client
/// echoes as `reasoning_content`; the EOS filter hides end-of-turn markers from
/// that channel. A body that kept a trailing terminator (`<|endoftext|>`, or an
/// `<|im_end|>` the trailer trim did not remove) must therefore not leak its
/// marker text into the reasoning identity. The stored body stays verbatim.
pub fn qwen_cached_turn_entry(
    tokenizer: &hipfire_runtime::tokenizer::Tokenizer,
    seq: Vec<u32>,
    started_in_think: bool,
) -> hipfire_runtime::prompt_frame::CachedAssistantTurn {
    let terminators = [
        tokenizer.special_token_id("<|im_end|>"),
        tokenizer.special_token_id("<|endoftext|>"),
    ];
    let mut producer_end = seq.len();
    while producer_end > 0 && terminators.contains(&Some(seq[producer_end - 1])) {
        producer_end -= 1;
    }
    let reasoning = hipfire_runtime::prompt_frame::cached_producer_reasoning_text(
        tokenizer,
        &seq[..producer_end],
        started_in_think,
    )
    .map(|text| hipfire_runtime::prompt_frame::CachedAssistantBody {
        token_ids: Vec::new(),
        text,
    });
    hipfire_runtime::prompt_frame::CachedAssistantTurn {
        reasoning,
        tools: Vec::new(),
        content: Some(hipfire_runtime::prompt_frame::CachedAssistantBody {
            token_ids: seq,
            text: String::new(),
        }),
    }
}

/// Decode whether the last streamed token is a terminator for EOT-vs-length.
pub fn qwen_dflash_decoded_eot_from_tokens(
    tokenizer: &hipfire_runtime::tokenizer::Tokenizer,
    streamed: &[u32],
    eos: u32,
    im_end: Option<u32>,
) -> bool {
    let Some(&last) = streamed.last() else {
        return false;
    };
    last == eos || im_end == Some(last) || tokenizer.is_terminator(last)
}

/// Visible fingerprint text from held finish events (Token channel only).
pub fn qwen_dflash_visible_from_finish(finish: &FinishSummary) -> String {
    let mut s = String::new();
    for ev in &finish.events {
        if let ClientEvent::Token(t) = ev {
            s.push_str(t);
        }
    }
    s
}

/// Production serde value for a correlated DFlash/spec token event.
pub fn qwen_dflash_token_event_value(id: &str, text: &str, attempt_id: u64) -> serde_json::Value {
    serde_json::json!({
        "type": "token",
        "id": id,
        "text": text,
        "attempt_id": attempt_id,
    })
}

/// Production serde value for a correlated DFlash/spec reasoning event.
pub fn qwen_dflash_reasoning_event_value(
    id: &str,
    text: &str,
    attempt_id: u64,
) -> serde_json::Value {
    serde_json::json!({
        "type": "reasoning",
        "id": id,
        "text": text,
        "attempt_id": attempt_id,
    })
}

/// Production done envelope core for Qwen DFlash epilogue + tests.
pub fn qwen_dflash_done_value(
    id: &str,
    generated: usize,
    tok_s: f64,
    prefill_tokens: usize,
    prefill_ms: f64,
    prefill_tok_s: f64,
    decode_tok_s: f64,
    decode_ms: f64,
    ttft_ms: f64,
    tau: f64,
    cycles: usize,
    cached_tokens: usize,
    finish_reason: &str,
    attempt_id: u64,
) -> serde_json::Value {
    serde_json::json!({
        "type": "done",
        "id": id,
        "tokens": generated,
        "tok_s": tok_s,
        "prefill_tokens": prefill_tokens,
        "prefill_ms": prefill_ms,
        "prefill_tok_s": prefill_tok_s,
        "decode_tok_s": decode_tok_s,
        "decode_ms": decode_ms,
        "ttft_ms": ttft_ms,
        "dflash": true,
        "tau": tau,
        "cycles": cycles,
        "cached_tokens": cached_tokens,
        "finish_reason": finish_reason,
        "attempt_id": attempt_id,
    })
}

/// The verbatim-copy lookup fields of a generic DFlash2 `done`
/// (`speculation.dflash_lookup`): the windows that verified copy candidates
/// in place of the neural draft, the candidates they offered and the ones
/// accepted. Absent when the lookup is not armed.
fn dflash_lookup_done_fields(
    done: &mut serde_json::Value,
    stats: Option<hipfire_runtime::spec::MtpRequestStats>,
) {
    let (Some(obj), Some(stats)) = (done.as_object_mut(), stats) else {
        return;
    };
    if !stats.mtp_ngram {
        return;
    }
    obj.insert(
        "dflash_lookup_windows".into(),
        serde_json::json!(stats.ngram_mod_windows),
    );
    obj.insert(
        "dflash_lookup_drafts".into(),
        serde_json::json!(stats.ngram_mod_drafts),
    );
    obj.insert(
        "dflash_lookup_accepted".into(),
        serde_json::json!(stats.ngram_mod_accepted),
    );
}

/// The native MTP fields of a spec-route `done` (`spec_name == "mtp"`):
/// `mtp: true` in place of `dflash`; `accepted`, the drafts accepted over
/// every window, so `tau = accepted / cycles` exactly; the n-gram-mod
/// counters when that composition was armed; and once any window ran, the
/// window split `mtp_windows` / `floor_ar_windows` / `ar_windows` /
/// `mtp_retired`. The AR floor's timed tokens (`floor_ar_windows`, part of
/// `mtp_windows`) and the windows after a sticky retirement (`ar_windows`)
/// draft nothing, so a client prices the drafting windows as
/// `accepted / (cycles - ar_windows - floor_ar_windows)` rather than
/// reading `tau`.
pub fn qwen_mtp_done_fields(
    done: &mut serde_json::Value,
    accepted: usize,
    stats: Option<hipfire_runtime::spec::MtpRequestStats>,
) {
    let Some(obj) = done.as_object_mut() else {
        return;
    };
    obj.remove("dflash");
    obj.insert("mtp".into(), serde_json::json!(true));
    obj.insert("accepted".into(), serde_json::json!(accepted));
    let Some(stats) = stats else {
        return;
    };
    if stats.mtp_ngram {
        obj.insert("mtp_ngram".into(), serde_json::json!(true));
        obj.insert(
            "ngram_mod_windows".into(),
            serde_json::json!(stats.ngram_mod_windows),
        );
        obj.insert(
            "ngram_mod_drafts".into(),
            serde_json::json!(stats.ngram_mod_drafts),
        );
        obj.insert(
            "ngram_mod_accepted".into(),
            serde_json::json!(stats.ngram_mod_accepted),
        );
        obj.insert(
            "ngram_mod_accept_rate".into(),
            serde_json::json!(stats.ngram_mod_accept_rate),
        );
    }
    if stats.mtp_ngram || stats.mtp_windows != 0 || stats.ar_windows != 0 || stats.mtp_retired {
        obj.insert("mtp_windows".into(), serde_json::json!(stats.mtp_windows));
        obj.insert(
            "floor_ar_windows".into(),
            serde_json::json!(stats.floor_ar_windows),
        );
        obj.insert("ar_windows".into(), serde_json::json!(stats.ar_windows));
        obj.insert("mtp_retired".into(), serde_json::json!(stats.mtp_retired));
    }
}

/// Write one Qwen DFlash Malformed terminal via the production fail-closed
/// error writer (same envelope as step/forced/grammar failures).
pub fn emit_qwen_dflash_malformed_terminal(
    stdout: &mut impl std::io::Write,
    id: &str,
    message: &str,
    class: &str,
    retryable: bool,
    epilogue: &RollbackEpilogue,
) {
    emit_fail_closed_error(stdout, Some(id), message, class, retryable, epilogue);
}

/// Spec-step / forced-advance failure terminal (production + tests).
/// Call only after [`production_fail_closed_rollback`] / `_live` (or with a
/// GPU-less attested epilogue in unit tests).
pub fn emit_spec_failure_terminal(
    stdout: &mut impl std::io::Write,
    id: &str,
    what: &str,
    err: &str,
    epilogue: &RollbackEpilogue,
) {
    let msg = spec_failure_message(what, err);
    emit_fail_closed_error(stdout, Some(id), &msg, "validation", false, epilogue);
}

/// Pure trailer trim for asst-turn cache sequence (production + tests).
///
/// Strips a trailing im_end + newline trailer only when im_end is present as
/// the true trailer. A length-capped body that ends on a newline is restored
/// verbatim so cached body length stays parity-equal with streamed tokens.
pub fn qwen_dflash_cache_seq(
    streamed: &[u32],
    im_end: Option<u32>,
    nl: &std::collections::HashSet<u32>,
) -> Vec<u32> {
    let mut cached_seq: Vec<u32> = streamed.to_vec();
    let body_len_before_trim = cached_seq.len();
    while let Some(&last) = cached_seq.last() {
        if nl.contains(&last) {
            cached_seq.pop();
        } else {
            break;
        }
    }
    match cached_seq.last() {
        Some(&last) if im_end == Some(last) => {
            cached_seq.pop();
        }
        // No im_end behind the newlines ⇒ they were never a trailer.
        _ => cached_seq = streamed[..body_len_before_trim].to_vec(),
    }
    cached_seq
}

pub fn spec_host_advance_after_step(
    mut position: usize,
    mut generated: usize,
    mut emitted: Vec<u32>,
    step_emit: &[u32],
    step_next_seed: u32,
    consumed: usize,
) -> SpecHostAdvance {
    let keep = consumed.min(step_emit.len());
    let prefix = &step_emit[..keep];
    emitted.extend_from_slice(prefix);
    generated = generated.saturating_add(prefix.len());
    position = position.saturating_add(prefix.len());
    let seed_token = prefix.last().copied().unwrap_or(step_next_seed);
    SpecHostAdvance {
        position,
        generated,
        emitted,
        seed_token,
    }
}

/// Terminal flush: forward the final pending seed exactly once.
///
/// After this commit, `position += 1` and model state ends on the same
/// logical token as conversation history (no lagging unwritten seed).
pub fn spec_terminal_pending_seed_tx(pending_seed: u32) -> SpecPendingSeedTx {
    SpecPendingSeedTx {
        commit: vec![pending_seed],
        pending_seed,
        position_delta: 1,
    }
}

/// Whether a [`SpecEmit`] outcome's pending seed is state-committable.
///
/// Event-bearing outcomes (including hidden/raw protocol `Committed` bytes)
/// stay committable so history/GPU flush keep them. DS4 empty-event EOS is a
/// model terminator only — not baked, not terminal-flushed.
pub fn spec_outcome_seed_committable(outcome: &EmitOutcome) -> bool {
    !outcome.events.is_empty()
}

/// Terminal pending-seed GPU flush gate.
///
/// Skip on grammar fail-closed (rollback wipes state) and when the current
/// pending seed is intentionally non-committable (DS4 empty-event EOS).
pub fn spec_should_flush_pending_seed(
    grammar_violated: bool,
    pending_seed_committable: bool,
) -> bool {
    !grammar_violated && pending_seed_committable
}

/// Whether the terminal strict-prefix window repair rides the deferred pending
/// seed ([`LoadedModel::spec_deferred_seed`]) instead of running before `done`.
///
/// The repair restores the pre-window snapshot and replays the consumed prefix
/// through the target; only the next consumer of the live state needs its
/// result, so a request that stopped inside a window does not hold its `done`
/// (or count it in `decode_ms`) for it. It defers exactly when the pending
/// seed does (a resident single-card Qwen3.5 target, a seed that is flushed),
/// for the qwen35 DFlash speculator whose repair always succeeds or errors,
/// and only when no forced token follows the window (a forced advance runs
/// on the repaired state).
pub fn spec_defer_terminal_repair(
    action: SpecStrictPrefixAction,
    defer_terminal_flush: bool,
    on_mesh: bool,
    spec_name: &str,
    forced_after_empty: bool,
    seed_flush_pending: bool,
) -> bool {
    action == SpecStrictPrefixAction::RepairForTerminal
        && defer_terminal_flush
        && !on_mesh
        && spec_name == "dflash"
        && forced_after_empty
        && seed_flush_pending
}

#[cfg(test)]
mod spec_defer_terminal_repair_tests {
    use super::{spec_defer_terminal_repair, SpecStrictPrefixAction};

    const TERMINAL: SpecStrictPrefixAction = SpecStrictPrefixAction::RepairForTerminal;

    #[test]
    fn defers_only_the_terminal_dflash_repair_that_rides_the_deferred_seed() {
        assert!(spec_defer_terminal_repair(
            TERMINAL, true, false, "dflash", true, true
        ));
        // Not a terminal repair.
        for action in [
            SpecStrictPrefixAction::None,
            SpecStrictPrefixAction::Realign,
        ] {
            assert!(!spec_defer_terminal_repair(
                action, true, false, "dflash", true, true
            ));
        }
        // The pending seed is not deferred (non-qwen35 or multi-GPU target).
        assert!(!spec_defer_terminal_repair(
            TERMINAL, false, false, "dflash", true, true
        ));
        assert!(!spec_defer_terminal_repair(
            TERMINAL, true, true, "dflash", true, true
        ));
        // The pending seed is not flushed (grammar fail-closed, DS4 empty EOS).
        assert!(!spec_defer_terminal_repair(
            TERMINAL, true, false, "dflash", true, false
        ));
        // A forced token follows the window: it advances the repaired state.
        assert!(!spec_defer_terminal_repair(
            TERMINAL, true, false, "dflash", false, true
        ));
        // Other speculators keep the immediate repair (MTP can answer `false`).
        for name in ["mtp", "dflash2", "ngram"] {
            assert!(!spec_defer_terminal_repair(
                TERMINAL, true, false, name, true, true
            ));
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpecStrictPrefixAction {
    None,
    Realign,
    RepairForTerminal,
}

/// Decide how to repair target and drafter state after observing only a strict
/// prefix of a speculative window. Terminal requests prefer a window-local
/// rollback; speculators without that capability fall back to a full reset.
pub fn spec_strict_prefix_action(
    consumed: usize,
    committed: usize,
    terminal: bool,
) -> SpecStrictPrefixAction {
    if consumed >= committed {
        SpecStrictPrefixAction::None
    } else if terminal {
        SpecStrictPrefixAction::RepairForTerminal
    } else {
        SpecStrictPrefixAction::Realign
    }
}

/// Whether to try [`Speculator::repair_terminal_prefix`] for a strict-prefix
/// window before any reset or re-prefill. A terminal strict prefix always
/// tries (the speculator answers `false` when it cannot repair); a
/// non-terminal one (`Realign`, a forced intervention inside the window) tries
/// only on a Qwen4 window-capped speculator ([`spec_qwen4_window_capped`]),
/// which restores its retained pre-window target state and replays the
/// consumed prefix instead of re-prefilling history.
///
/// A retired request's AR step is not a speculative window and leaves none
/// retained (DFlash clears it), so it never tries: asking would fail the
/// request as a retryable GPU error, where the reset path lets a grammar
/// violation on the AR token end as the validation error it is.
pub fn spec_window_repair_attempt(
    action: SpecStrictPrefixAction,
    qwen4_window_capped: bool,
    ar_step: bool,
) -> bool {
    if ar_step {
        return false;
    }
    match action {
        SpecStrictPrefixAction::None => false,
        SpecStrictPrefixAction::RepairForTerminal => true,
        SpecStrictPrefixAction::Realign => qwen4_window_capped,
    }
}

/// Output budget for the next speculative window. `remaining` is what
/// `max_tokens` still allows; a Qwen4 window-capped speculator
/// ([`spec_qwen4_window_capped`]) additionally clamps it to the emitter's
/// [`SpecEmit::window_cap`] (always `>= 1` when `Some`) so a think-budget
/// force-close or think-cap stop only lands on the window's last token. Other
/// speculators ignore the cap.
pub fn spec_window_emit_budget(
    remaining: usize,
    qwen4_window_capped: bool,
    cap: Option<usize>,
) -> usize {
    match cap {
        Some(cap) if qwen4_window_capped => remaining.min(cap.max(1)),
        _ => remaining,
    }
}

/// Speculators that commit a whole window on a Qwen4 target before the
/// emitter observes it: native Qwen4 MTP and DFlash2. Raon DFlash2 shares the
/// `dflash2` name but has no target-side committed-prefix repair, so it keeps
/// Realign.
pub fn spec_qwen4_window_capped(qwen4_target: bool, spec_name: &str, mtp_drafter: bool) -> bool {
    qwen4_target && (mtp_drafter || spec_name == "dflash2")
}

#[cfg(test)]
mod spec_window_repair_tests {
    use super::{
        spec_qwen4_window_capped, spec_strict_prefix_action, spec_window_emit_budget,
        spec_window_repair_attempt, SpecStrictPrefixAction,
    };

    #[test]
    fn window_cap_clamps_only_qwen4_capped_and_never_to_zero() {
        assert_eq!(spec_window_emit_budget(9, true, Some(3)), 3);
        assert_eq!(spec_window_emit_budget(2, true, Some(3)), 2);
        assert_eq!(spec_window_emit_budget(9, true, Some(0)), 1);
        assert_eq!(spec_window_emit_budget(9, true, None), 9);
        assert_eq!(spec_window_emit_budget(9, false, Some(3)), 9);
    }

    #[test]
    fn window_cap_covers_qwen4_mtp_and_dflash2_not_raon() {
        assert!(spec_qwen4_window_capped(true, "mtp", true));
        assert!(spec_qwen4_window_capped(true, "dflash2", false));
        assert!(!spec_qwen4_window_capped(false, "dflash2", false));
        assert!(!spec_qwen4_window_capped(true, "dflash", false));
    }

    #[test]
    fn window_repair_precedes_reset_and_realign_on_qwen4_capped() {
        // Full window: nothing to repair.
        let full = spec_strict_prefix_action(4, 4, true);
        assert!(!spec_window_repair_attempt(full, true, false));
        // Terminal strict prefix: every speculator is asked.
        let terminal = spec_strict_prefix_action(2, 4, true);
        assert_eq!(terminal, SpecStrictPrefixAction::RepairForTerminal);
        assert!(spec_window_repair_attempt(terminal, false, false));
        assert!(spec_window_repair_attempt(terminal, true, false));
        // Non-terminal strict prefix (forced intervention): only a Qwen4
        // window-capped speculator skips the full re-prefill; others keep Realign.
        let forced = spec_strict_prefix_action(2, 4, false);
        assert_eq!(forced, SpecStrictPrefixAction::Realign);
        assert!(spec_window_repair_attempt(forced, true, false));
        assert!(!spec_window_repair_attempt(forced, false, false));
    }

    #[test]
    fn retired_ar_step_never_attempts_window_repair() {
        // A grammar violation on a retired request's single AR token is a
        // terminal strict prefix (0 of 1 consumed); there is no speculative
        // window to repair, so the caller must take the reset path.
        let terminal = spec_strict_prefix_action(0, 1, true);
        assert_eq!(terminal, SpecStrictPrefixAction::RepairForTerminal);
        assert!(!spec_window_repair_attempt(terminal, false, true));
        assert!(!spec_window_repair_attempt(terminal, true, true));
        let forced = spec_strict_prefix_action(0, 1, false);
        assert!(!spec_window_repair_attempt(forced, true, true));
    }
}

pub fn spec_prefix_realign_plan(
    prompt: &[u32],
    first_token: u32,
    raw_decode: &[u32],
) -> SpecPrefixRealignPlan {
    if raw_decode.is_empty() {
        return SpecPrefixRealignPlan {
            replay: prompt.to_vec(),
            position: prompt.len(),
            seed_token: first_token,
        };
    }
    let mut replay = Vec::with_capacity(prompt.len() + raw_decode.len());
    replay.extend_from_slice(prompt);
    replay.push(first_token);
    replay.extend_from_slice(&raw_decode[..raw_decode.len() - 1]);
    let position = prompt.len() + raw_decode.len();
    debug_assert_eq!(
        replay.len(),
        position,
        "processed prefix length must equal next write slot"
    );
    SpecPrefixRealignPlan {
        position,
        seed_token: *raw_decode.last().unwrap(),
        replay,
    }
}

/// Prove a strict-prefix realign replay fits target physical + speculator caps.
///
/// Realign is reset + full-history prefill. It must never overrun
/// `physical_cap` / `ctx_capacity`. On `Err`, callers fail closed with one
/// rollback+error terminal (no reset/prefill). Capacity fit is the only proof;
/// oversized history fails closed.
pub fn spec_prefix_realign_admit(
    plan: &SpecPrefixRealignPlan,
    physical_cap: usize,
    ctx_capacity: usize,
) -> Result<(), String> {
    // Processed-prefix / pending-seed split: replay holds only processed tokens;
    // `position` is the next write slot for the unprocessed pending seed.
    if plan.replay.len() != plan.position {
        return Err(format!(
            "spec_prefix_realign: invariant broken: replay.len()={} != position={} (pending seed must stay unprocessed)",
            plan.replay.len(),
            plan.position
        ));
    }
    // Invariant holds ⇒ `position == processed`. Reset+prefill writes
    // `processed` rows at physical [0, processed). The pending seed is
    // unwritten but needs a legal next write slot at `position`.
    let processed = plan.replay.len();
    if plan.position >= physical_cap {
        return Err(format!(
            "spec_prefix_realign: replay len {processed} (pending seed slot {}) exceeds physical_cap {physical_cap}",
            plan.position
        ));
    }
    if plan.position >= ctx_capacity {
        return Err(format!(
            "spec_prefix_realign: replay len {processed} (pending seed slot {}) exceeds ctx_capacity {ctx_capacity}",
            plan.position
        ));
    }
    Ok(())
}

/// Outcome of a forced GPU advance after abort is observed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ForcedGpuAdvanceKind {
    /// Advance completed; token may be baked/emitted.
    Committed,
    /// Abort fired around the advance — rollback + cancelled terminal; do not bake.
    Cancelled,
}

/// Classify forced GPU advance after pre/mid/post abort observability.
pub fn classify_forced_gpu_advance(abort_observed: bool) -> ForcedGpuAdvanceKind {
    if abort_observed {
        ForcedGpuAdvanceKind::Cancelled
    } else {
        ForcedGpuAdvanceKind::Committed
    }
}

/// Outcome of [`apply_spec_forced_pending_seed`] (begin + mid-window share this).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecForcedApplyResult {
    /// Empty input or hard-budget clip left nothing to apply.
    Skipped,
    /// GPU/host advanced; last forced token is the new unprocessed pending seed.
    Applied,
    /// Forced suffix halted on a non-`None` stop after successful commit/render.
    /// Caller must skip remaining forcing and all subsequent `spec.step` work.
    Stopped(StopReason),
    /// Exclusive cancel or error terminal already written — caller returns `None`.
    /// Staged emitter outcomes were discarded (no client events).
    Terminal,
}

/// Apply a forced continuation with the single pending-seed transaction.
///
/// Shared by `generate_spec` immediately after `emit.begin(first_token)` and by
/// the mid-window observe path after prefix realign. Same hard budget, commit
/// ordering (trigger retained only when committable; last forced pending once),
/// physical-cap admission, abort latch, rollback
/// attestation, client observe/render, raw history, and pending-seed
/// committability rules — begin/mid-window cannot drift.
///
/// Ordering (commit-before-client-visible):
/// 1. Stage `emit.observe` over the budget-clipped forced list and stop at the
///    first non-`None` stop — later forced tokens are never observed.
/// 2. Build the exact pending+forced processed prefix; reject when the commit
///    slice cannot fit `physical_cap` (keeps a pending-seed slot).
/// 3. GPU-commit that exact prefix (`on_forced_advance` / `spec_advance`).
/// 4. Only after successful commit: set host position, push raw
///    history, render events, update `generated` / `pending_seed_committable`.
///
/// `forced_all` is the raw `take_forced()` payload (may be empty). On
/// [`SpecForcedApplyResult::Terminal`] the exclusive cancel/error envelope is
/// already on the wire; caller must `drop(guard); return None`. On
/// [`SpecForcedApplyResult::Stopped`] the terminal stop is returned so callers
/// skip remaining force and every subsequent speculative step.
///
/// Each forced `observe` updates `pending_seed_committable` via
/// [`spec_outcome_seed_committable`] so the final pending seed matches the last
/// kept forced token's event-bearing status (DS4 empty-event EOS stays unflushed).
#[allow(clippy::too_many_arguments)]
pub fn apply_spec_forced_pending_seed(
    forced_all: &[u32],
    generated: &mut usize,
    max_tokens: usize,
    seed_token: &mut u32,
    position: &mut usize,
    raw_decode: &mut Vec<u32>,
    emitted: &mut Vec<u32>,
    pending_seed_committable: &mut bool,
    emit: &mut dyn SpecEmit,
    gpu: &mut rdna_compute::Gpu,
    mut pp: Option<&mut hipfire_runtime::multi_gpu::Gpus>,
    slot: &mut dyn SpecTarget,
    spec: &mut dyn Speculator,
    stdout: &mut impl std::io::Write,
    id: &str,
    t0: Instant,
    seq_pos: &mut usize,
    conversation_tokens: &mut Vec<u32>,
    prefill_checkpoints: &mut Vec<(usize, speculative::DeltaNetSnapshot)>,
    dflash_checkpoints: &mut Vec<(usize, speculative::DeltaNetSnapshot)>,
    asst_turn_cache: &mut hipfire_loader::AsstTurnCache,
    physical_cap: usize,
) -> SpecForcedApplyResult {
    if forced_all.is_empty() {
        return SpecForcedApplyResult::Skipped;
    }
    let forced = spec_forced_tokens_within_budget(*generated, max_tokens, forced_all);
    if forced.is_empty() {
        return SpecForcedApplyResult::Skipped;
    }
    // Incoming seed committability gates whether the pre-forced pending seed is
    // prepended to the GPU commit (ForcedCommittableTx). Capture before staging
    // observes overwrite `pending_seed_committable` for the new seed.
    let incoming_seed_committable = *pending_seed_committable;

    // Stage observe outcomes before any GPU commit. Halt the forced suffix at
    // the first non-None stop so later forced tokens stay untouched.
    let mut staged: Vec<(u32, EmitOutcome)> = Vec::with_capacity(forced.len());
    let mut stop_reason: Option<StopReason> = None;
    let mut hint_generated = *generated;
    for &ft in forced {
        emit.set_generated_hint(hint_generated);
        let fo = emit.observe(ft);
        if !fo.events.is_empty() {
            hint_generated = hint_generated.saturating_add(1);
        }
        let stop = fo.stop;
        staged.push((ft, fo));
        if let Some(reason) = stop {
            stop_reason = Some(reason);
            break;
        }
    }
    debug_assert!(!staged.is_empty(), "budget-clipped forced is non-empty");
    let kept: Vec<u32> = staged.iter().map(|(t, _)| *t).collect();
    let tx = spec_forced_pending_seed_tx(*seed_token, &kept, incoming_seed_committable);

    // Physical-cap admission on the exact commit slice (actual tx.commit.len()).
    // Reject before any GPU write. Capacity failure is fail-closed ErrorOnly.
    if !spec_forced_commit_admits(*position, tx.commit.len(), physical_cap) {
        let ep = spec_rollback_live(
            seq_pos,
            conversation_tokens,
            prefill_checkpoints,
            dflash_checkpoints,
            asst_turn_cache,
            gpu,
            pp.as_deref_mut(),
            slot,
            spec,
        );
        emit_fail_closed_error(
            stdout,
            Some(id),
            &format!(
                "forced commit exceeds physical_cap: position={} commit_len={} physical_cap={}",
                *position,
                tx.commit.len(),
                physical_cap,
            ),
            "validation",
            false,
            &ep,
        );
        return SpecForcedApplyResult::Terminal;
    }

    // Abort observability around forced GPU advance: check before and after,
    // and latch any mid-advance callback fire. Cancel/error never bakes/emits
    // the staged forced tokens (fail-closed discards the whole turn).
    if check_abort(id) {
        let _ = classify_forced_gpu_advance(true);
        let ep = spec_rollback_live(
            seq_pos,
            conversation_tokens,
            prefill_checkpoints,
            dflash_checkpoints,
            asst_turn_cache,
            gpu,
            pp.as_deref_mut(),
            slot,
            spec,
        );
        emit_spec_cancel_after_rollback(stdout, id, *generated, &ep);
        return SpecForcedApplyResult::Terminal;
    }
    let abort_latched = std::cell::Cell::new(false);
    let abort_cb = || {
        if check_abort(id) {
            abort_latched.set(true);
            true
        } else {
            false
        }
    };
    // Speculator first refusal: drafters with per-position cached target-hidden
    // (DFlash) must advance themselves with hidden extraction. `false` ⇒ plain
    // KV+recurrent advance. Empty commit (non-committable seed + single forced)
    // skips GPU entirely — the forced token only replaces the pending seed.
    //
    // Note: DFlash/DSpark `on_forced_advance` currently returns Ok(true) even
    // when the underlying advance aborted (state is torn down by the caller).
    // Rely on the abort latch + post-check rather than SpecAdvance::Aborted
    // alone when handled.
    let forced_res = if tx.commit.is_empty() {
        Ok(())
    } else {
        match spec_forced_advance(
            pp.as_deref_mut(),
            gpu,
            spec,
            slot,
            &tx.commit,
            *position,
            &abort_cb,
        ) {
            Ok(true) => Ok(()),
            Ok(false) => {
                match slot.spec_advance(gpu, &tx.commit, *position, false, &abort_cb, None) {
                    Ok(SpecAdvance::Ready { .. }) => Ok(()),
                    Ok(SpecAdvance::Aborted) => {
                        abort_latched.set(true);
                        Ok(())
                    }
                    Err(e) => Err(e),
                }
            }
            Err(e) => Err(e),
        }
    };
    if let Err(e) = forced_res {
        // Authoritative failure: reset+sync first, then one correlated error;
        // no finish/calls/cache/done. Staged outcomes are discarded.
        let ep = spec_rollback_live(
            seq_pos,
            conversation_tokens,
            prefill_checkpoints,
            dflash_checkpoints,
            asst_turn_cache,
            gpu,
            pp.as_deref_mut(),
            slot,
            spec,
        );
        emit_spec_failure_terminal(stdout, id, "forced", &e.to_string(), &ep);
        return SpecForcedApplyResult::Terminal;
    }
    let abort_observed = abort_latched.get() || check_abort(id);
    if matches!(
        classify_forced_gpu_advance(abort_observed),
        ForcedGpuAdvanceKind::Cancelled
    ) {
        let ep = spec_rollback_live(
            seq_pos,
            conversation_tokens,
            prefill_checkpoints,
            dflash_checkpoints,
            asst_turn_cache,
            gpu,
            pp.as_deref_mut(),
            slot,
            spec,
        );
        emit_spec_cancel_after_rollback(stdout, id, *generated, &ep);
        return SpecForcedApplyResult::Terminal;
    }
    // GPU committed kept prefix (trigger only if committable + forced[..n-1]);
    // last kept forced is pending. position_delta tracks actual commit length.
    let post_position = position.saturating_add(tx.position_delta);

    *position = post_position;
    *seed_token = tx.pending_seed;
    // Post-commit host path only: raw history + client render for staged prefix.
    // Last kept observe owns pending_seed_committable for the new seed.
    for (ft, fo) in staged {
        raw_decode.push(ft);
        *pending_seed_committable = spec_outcome_seed_committable(&fo);
        if !fo.events.is_empty() {
            emitted.push(ft);
            render_client_events(
                stdout,
                id,
                &fo.events,
                t0.elapsed().as_millis() as u64,
                false,
            );
            *generated += 1;
        }
    }
    match stop_reason {
        Some(reason) => SpecForcedApplyResult::Stopped(reason),
        None => SpecForcedApplyResult::Applied,
    }
}

// --- iter appended ---

/// Host-side bookkeeping after one SpecStep is consumed by the semantic loop.
///
/// `consumed` is the number of step.emit tokens the emitter actually observed
/// (may be a strict prefix on EOT/stop/forced). Position and conversation must
/// advance by that prefix only — never by an unconsumed speculative tail.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecHostAdvance {
    pub position: usize,
    pub generated: usize,
    pub emitted: Vec<u32>,
    pub seed_token: u32,
}

/// GPU-side pending-seed transaction for `generate_spec`.
///
/// # Pending-seed invariant (single source of truth)
///
/// After every safe boundary in `generate_spec`:
/// - `position` is the next target **write** slot.
/// - `seed_token` is the **unprocessed** pending seed (not yet in KV /
///   DeltaNet / drafter-hidden). Never infer GPU progress from client-event
///   counts.
/// - `Speculator::step(position, seed)` leaves target/drafter advanced over
///   the prior pending seed plus accepted drafts; `step.emit` is those
///   accepted drafts plus the bonus; `step.next_seed` is emitted but
///   **unprocessed**.
/// - A forced suffix commits the current pending seed only when it is
///   committable, then every forced token except the last; the last forced
///   token becomes the new pending seed. Non-committable seeds (DS4 empty-
///   event EOS) are omitted so a forced token can occupy that same slot
///   (`position_delta == commit.len()`; last stays unwritten).
/// - Safe terminal completion flushes the final pending seed **exactly once**
///   before host cache / conversation bake.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecPendingSeedTx {
    /// Tokens to GPU-commit at `position`, in order. Length == `position_delta`.
    pub commit: Vec<u32>,
    /// Unprocessed pending seed after the commit (not present in `commit`).
    pub pending_seed: u32,
    /// How far to advance `position` (== `commit.len()`).
    pub position_delta: usize,
}

/// Build the forced-continuation GPU transaction.
///
/// `pending_seed` is the current unwritten seed (trigger / last consumed).
/// `forced` is the non-empty emitter continuation (already budget-clipped).
/// `pending_seed_committable` gates whether the current seed is prepended:
/// suppressed empty-event EOS must not be GPU-written; forced tokens then
/// occupy that same slot.
///
/// - if committable: `commit = [pending_seed] ++ forced[..n-1]`
/// - if not: `commit = forced[..n-1]` (may be empty when `forced.len() == 1`)
/// - new pending seed = `forced[n-1]`
/// - `position_delta = commit.len()`
///
/// The last forced token is never double-forwarded: it remains the next
/// window's unprocessed seed (or the terminal flush input).
pub fn spec_forced_pending_seed_tx(
    pending_seed: u32,
    forced: &[u32],
    pending_seed_committable: bool,
) -> SpecPendingSeedTx {
    debug_assert!(
        !forced.is_empty(),
        "forced continuation tx requires at least one forced token"
    );
    let mut commit = Vec::with_capacity(forced.len());
    if pending_seed_committable {
        commit.push(pending_seed);
    }
    if forced.len() > 1 {
        commit.extend_from_slice(&forced[..forced.len() - 1]);
    }
    SpecPendingSeedTx {
        pending_seed: *forced.last().expect("forced non-empty"),
        position_delta: commit.len(),
        commit,
    }
}

/// Hard `max_tokens` ceiling for forced tokens: no GPU commit for a token
/// that cannot fit. `generated` already includes the trigger when it produced
/// client events. Returns a (possibly empty) prefix of `forced`.
pub fn spec_forced_tokens_within_budget<'a>(
    generated: usize,
    max_tokens: usize,
    forced: &'a [u32],
) -> &'a [u32] {
    let room = max_tokens.saturating_sub(generated);
    let n = forced.len().min(room);
    &forced[..n]
}

/// Pure plan for mid-window GPU/drafter realign after a strict-prefix consume.
///
/// Prefill leaves `position = filled.len()` and the next `step` WRITES `seed` at
/// that slot. Therefore the last consumed token must remain the unwritten seed
/// and must NOT be included in the prefill replay.
///
/// `raw_decode` is every position-advancing token after the prefill `first_token`
/// (includes empty-event EOS observes; excludes the prefill seed itself).
/// - raw nonempty: replay = prompt + [first_token] + raw[..len-1],
///   position = prompt.len() + raw.len(), seed = raw.last()
/// - raw empty: replay = prompt, position = prompt.len(), seed = first_token
///
/// Invariant: `replay.len() == position` (processed prefix only). The pending
/// seed is host-side and unprocessed until the next commit. Callers MUST run
/// [`spec_prefix_realign_admit`] before any reset/prefill.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecPrefixRealignPlan {
    /// Tokens that will be GPU-prefilled (processed positions only).
    pub replay: Vec<u32>,
    /// Next target write slot (= `replay.len()`); pending seed is unwritten.
    pub position: usize,
    /// Pending unprocessed seed (not in `replay`).
    pub seed_token: u32,
}

/// Message text used by live spec-step / forced-advance failure branches.
pub fn spec_failure_message(what: &str, err: &str) -> String {
    match what {
        "forced" | "forced-token advance" => format!("forced-token advance: {err}"),
        _ => format!("spec_step: {err}"),
    }
}

/// Pure physical-cap admission for a forced pending-seed GPU commit slice.
///
/// `commit_len` is the exact transaction commit length (`tx.commit.len()`), not
/// the forced token count (non-committable seed may omit the trigger).
/// Admits iff `position + commit_len < physical_cap` so one legal write slot
/// remains for the unprocessed pending seed.
pub fn spec_forced_commit_admits(position: usize, commit_len: usize, physical_cap: usize) -> bool {
    position.saturating_add(commit_len) < physical_cap
}

/// Wire shape for fail-closed terminals on the Task 4 spec path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecFailClosedWire {
    /// Correlated error only — never done / calls / cache.
    ErrorOnly,
    /// Client cancel — aborted + done(finish_reason=aborted).
    Cancelled,
}

/// Outcome of the LCP prompt-cache decision (see [`plan_prompt_cache`]).
pub struct PromptCachePlan {
    /// Full canonical conversation tokens (system + history + live user +
    /// assistant prefix). Stored as `conversation_tokens` after generation so
    /// the next turn can LCP against it.
    pub rendered: Vec<u32>,
    /// Tokens to actually prefill: the suffix `rendered[start_pos..]` on a hit,
    /// the whole `rendered` on a miss.
    pub new_tokens: Vec<u32>,
    /// Absolute position the prefill starts at (the reused-prefix length on a
    /// hit, 0 on a miss).
    pub start_pos: usize,
    /// `cached_tokens` for OpenAI usage reporting (== start_pos).
    pub cached_tokens: usize,
    /// True ⇒ reuse existing KV/DeltaNet[0..start_pos]; prefill only the suffix.
    /// False ⇒ caller must full-reset and prefill the whole conversation.
    pub cache_hit: bool,
    /// `Some(ckpt)` ⇒ this is a divergent-render RESUME (not a pure extension):
    /// the caller must restore the DeltaNet recurrent state from the checkpoint
    /// at `ckpt`, rewind seq_pos/conversation_tokens to `ckpt`, then treat the
    /// turn like a HIT with `start_pos == ckpt` (re-prefill only the tail) and
    /// drop `draft_ctx_cached_rows` to `ckpt`. `None` on a normal hit/miss.
    pub resume_from: Option<usize>,
}

impl PromptCachePlan {
    /// Whole-prompt reuse ([`prompt_end_exact`]): nothing to prefill, the
    /// speculator restores its prompt-end payload.
    pub fn reuses_whole_prompt(&self) -> bool {
        self.cache_hit && self.new_tokens.is_empty() && self.start_pos == self.rendered.len()
    }
}

/// Opt-in per-window HIP host/API snapshot. Constructed only when
/// `HIPFIRE_HOST_TIMING=1`; the disabled path never reads clocks or counters.
pub struct MtpWindowTimingSnap {
    pub wall_start: Instant,
    pub l_start: u64,
    pub htod_start: u64,
    pub dtoh_start: u64,
    pub dtod_start: u64,
    pub memset_start: u64,
    pub ssync_start: u64,
    pub esync_start: u64,
    pub dsync_start: u64,
    pub glaunch_start: u64,
}

impl MtpWindowTimingSnap {
    pub fn take() -> Self {
        use hip_bridge::launch_counters as lc;
        Self {
            wall_start: Instant::now(),
            l_start: lc::launch_kernel::time_ns(),
            htod_start: lc::memcpy_htod::time_ns(),
            dtoh_start: lc::memcpy_dtoh::time_ns(),
            dtod_start: lc::memcpy_dtod::time_ns(),
            memset_start: lc::memset::time_ns(),
            ssync_start: lc::stream_sync::time_ns(),
            esync_start: lc::event_sync::time_ns(),
            dsync_start: lc::device_sync::time_ns(),
            glaunch_start: lc::graph_launch::time_ns(),
        }
    }

    /// Consume the snapshot after a successful step into one ordered wire record.
    pub fn into_record(self, kind: &str, draft_lookup_us: u64) -> serde_json::Value {
        use hip_bridge::launch_counters as lc;
        mtp_window_timing_record(
            kind,
            self.wall_start.elapsed().as_micros() as u64,
            draft_lookup_us,
            (lc::launch_kernel::time_ns() - self.l_start) / 1000,
            (lc::memcpy_htod::time_ns() - self.htod_start) / 1000,
            (lc::memcpy_dtoh::time_ns() - self.dtoh_start) / 1000,
            (lc::memcpy_dtod::time_ns() - self.dtod_start) / 1000,
            (lc::memset::time_ns() - self.memset_start) / 1000,
            (lc::stream_sync::time_ns() - self.ssync_start) / 1000,
            (lc::event_sync::time_ns() - self.esync_start) / 1000,
            (lc::device_sync::time_ns() - self.dsync_start) / 1000,
            (lc::graph_launch::time_ns() - self.glaunch_start) / 1000,
        )
    }
}

#[cfg(test)]
mod mtp_done_fields_tests {
    use super::{qwen_dflash_done_value, qwen_mtp_done_fields};
    use hipfire_runtime::spec::MtpRequestStats;

    fn done(tau: f64, cycles: usize) -> serde_json::Value {
        qwen_dflash_done_value(
            "r", 177, 3.7, 134, 9600.0, 13.9, 4.7, 37659.6, 9600.0, tau, cycles, 0, "length", 1,
        )
    }

    /// A request the AR floor retired (7900 XTX Flash-Next one-card offload,
    /// humaneval_0, 128 tokens: the calibration token, 16 native windows and
    /// 6 AR probes, then 82 retired AR tokens; tau 0.21): `accepted` is the
    /// exact numerator of `tau`, and the window split tells the drafting
    /// windows from the floor's timed AR tokens and the retired ones.
    #[test]
    fn retired_request_reports_exact_accepted_and_window_split() {
        let mut value = done(0.21, 105);
        let stats = MtpRequestStats {
            mtp_windows: 23,
            floor_ar_windows: 7,
            ar_windows: 82,
            mtp_retired: true,
            ..MtpRequestStats::default()
        };
        qwen_mtp_done_fields(&mut value, 22, Some(stats));
        assert!(value.get("dflash").is_none());
        assert_eq!(value["mtp"], true);
        assert_eq!(value["accepted"], 22);
        assert_eq!(value["mtp_windows"], 23);
        assert_eq!(value["floor_ar_windows"], 7);
        assert_eq!(value["ar_windows"], 82);
        assert_eq!(value["mtp_retired"], true);
        assert!(value.get("mtp_ngram").is_none());
        let tau = 22.0 / 105.0;
        assert_eq!(value["tau"], (tau * 100.0_f64).round() / 100.0);
    }

    #[test]
    fn accepted_is_reported_without_drafter_stats_and_ngram_counters_only_when_armed() {
        let mut bare = done(2.0, 3);
        qwen_mtp_done_fields(&mut bare, 6, None);
        assert_eq!(bare["accepted"], 6);
        assert!(bare.get("mtp_windows").is_none() && bare.get("ar_windows").is_none());

        let mut idle = done(0.0, 0);
        qwen_mtp_done_fields(&mut idle, 0, Some(MtpRequestStats::default()));
        assert_eq!(idle["accepted"], 0);
        assert!(idle.get("mtp_windows").is_none());

        let mut ngram = done(2.34, 53);
        let stats = MtpRequestStats {
            mtp_ngram: true,
            ngram_mod_windows: 26,
            ngram_mod_drafts: 70,
            ngram_mod_accepted: 60,
            ngram_mod_accept_rate: 0.857,
            mtp_windows: 27,
            ..MtpRequestStats::default()
        };
        qwen_mtp_done_fields(&mut ngram, 124, Some(stats));
        assert_eq!(ngram["mtp_ngram"], true);
        assert_eq!(ngram["ngram_mod_accepted"], 60);
        assert_eq!(ngram["mtp_windows"], 27);
        assert_eq!(ngram["ar_windows"], 0);
        assert_eq!(ngram["floor_ar_windows"], 0);
        assert_eq!(ngram["mtp_retired"], false);
        assert_eq!(ngram["accepted"], 124);
    }
}

#[cfg(test)]
mod deepseek4_reasoning_prefix_tests {
    use super::{
        deepseek4_reasoning_prefix, ThinkMode, DEEPSEEK4_REASONING_HIGH_PREFIX,
        DEEPSEEK4_REASONING_MAX_PREFIX,
    };

    #[test]
    fn parent_effort_prefixes_are_distinct_and_low_is_empty() {
        assert_eq!(deepseek4_reasoning_prefix(ThinkMode::NonThink), "");
        assert_eq!(deepseek4_reasoning_prefix(ThinkMode::Low), "");
        assert_eq!(
            deepseek4_reasoning_prefix(ThinkMode::High),
            DEEPSEEK4_REASONING_HIGH_PREFIX
        );
        assert_eq!(
            deepseek4_reasoning_prefix(ThinkMode::Max),
            DEEPSEEK4_REASONING_MAX_PREFIX
        );
        assert_ne!(
            DEEPSEEK4_REASONING_HIGH_PREFIX,
            DEEPSEEK4_REASONING_MAX_PREFIX
        );
        assert!(DEEPSEEK4_REASONING_HIGH_PREFIX.ends_with("\n\n"));
        assert!(DEEPSEEK4_REASONING_MAX_PREFIX.ends_with("\n\n"));
    }
}

// --- iter appended ---

#[cfg(test)]
mod ep_serve_target_tests {
    use super::{ep_serve_target_of, EpServeTarget};
    use hipfire_loader::bench_topology::EpKind;

    #[test]
    fn every_loaded_ep_kind_keeps_its_server() {
        // The loaded `EpKind` alone selects the server: a dense-TP load never
        // enters the MoE server (nor vice versa), whatever its arch_id.
        for (kind, target) in [
            (EpKind::Ds4, EpServeTarget::Deepseek4),
            (EpKind::Minimax, EpServeTarget::Minimax),
            (EpKind::Qwen35Moe, EpServeTarget::Qwen35Moe),
            (EpKind::Qwen35DenseTp, EpServeTarget::Qwen35DenseTp),
        ] {
            assert_eq!(ep_serve_target_of(Some(kind), 0), target, "{kind:?}");
            assert_eq!(ep_serve_target_of(Some(kind), 42), target, "{kind:?}");
        }
    }

    #[test]
    fn no_loaded_ep_state_refuses_naming_the_arch() {
        // Explicit refusal, never a wrong-server (the old DS4) fallthrough.
        for arch_id in [0, 11, 13, u32::MAX] {
            assert_eq!(
                ep_serve_target_of(None, arch_id),
                EpServeTarget::UnsupportedArch(arch_id)
            );
        }
    }
}

#[cfg(test)]
mod qwen_lookup_primer_tests {
    use super::qwen_jinja_lookup_turn;
    use crate::common::normalize_asst_turn_for_fingerprint;
    use hipfire_engine::turn_cache::asst_turn_fingerprint;
    use hipfire_loader::AsstTurnCache;

    fn assistant_msg(content: &str) -> hipfire_runtime::prompt_frame::Message {
        hipfire_runtime::prompt_frame::Message {
            role: hipfire_runtime::prompt_frame::Role::Assistant,
            content: content.to_string(),
            reasoning_content: None,
            name: None,
            rendered_name: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_plan: String::new(),
        }
    }

    fn insert(
        cache: &mut AsstTurnCache,
        content: &str,
        turn: hipfire_runtime::prompt_frame::CachedAssistantTurn,
    ) {
        let fp = asst_turn_fingerprint(&normalize_asst_turn_for_fingerprint(content), &[]);
        cache.insert(fp, turn);
    }

    fn body(ids: &[u32]) -> hipfire_runtime::prompt_frame::CachedAssistantBody {
        hipfire_runtime::prompt_frame::CachedAssistantBody {
            token_ids: ids.to_vec(),
            text: String::new(),
        }
    }

    #[test]
    fn span_turn_replays_verbatim_while_full_body_gets_primer() {
        let mut cache = AsstTurnCache::new_from_env();
        // Whole-envelope turn: text-only reasoning marker + verbatim full body;
        // the template re-emits every marker, so no primer allowed.
        insert(
            &mut cache,
            "answer B ",
            hipfire_runtime::prompt_frame::CachedAssistantTurn {
                reasoning: Some(hipfire_runtime::prompt_frame::CachedAssistantBody {
                    token_ids: Vec::new(),
                    text: "plan A\n".to_string(),
                }),
                tools: Vec::new(),
                content: Some(body(&[1, 2, 3])),
            },
        );
        // Full turn (no reasoning): primer prepended for bare-history replay.
        insert(
            &mut cache,
            "plain answer",
            hipfire_runtime::prompt_frame::CachedAssistantTurn {
                reasoning: None,
                tools: Vec::new(),
                content: Some(body(&[7, 8])),
            },
        );
        let span = qwen_jinja_lookup_turn(&mut cache, &assistant_msg("answer B "), &[90, 91])
            .expect("span hit");
        assert_eq!(
            span.content.expect("content").token_ids,
            vec![1, 2, 3],
            "envelope bodies must not gain the primer (duplicates the think opener)"
        );
        let rb = span.reasoning.expect("reasoning marker");
        assert!(
            rb.token_ids.is_empty(),
            "reasoning marker carries text only"
        );
        assert_eq!(rb.text, "plan A\n");
        let full = qwen_jinja_lookup_turn(&mut cache, &assistant_msg("plain answer"), &[90, 91])
            .expect("full hit");
        assert_eq!(
            full.content.expect("content").token_ids,
            vec![90, 91, 7, 8],
            "primer-less full bodies must regain the primer"
        );
        assert!(full.reasoning.is_none());
        assert!(qwen_jinja_lookup_turn(&mut cache, &assistant_msg("missing"), &[90]).is_none());
    }

    /// #1198: an assistant message with empty content, no tool calls and no
    /// `reasoning_content` carries nothing that names the turn it echoes, so it
    /// never renders as the cached span of the one stored reasoning-only turn
    /// (which shares its fingerprint). The stored turn still hits through its
    /// echoed reasoning, and a content-identified turn keeps the unique-entry
    /// fallback.
    #[test]
    fn empty_message_never_replays_another_reasoning_only_turn() {
        let mut cache = AsstTurnCache::new_from_env();
        insert(
            &mut cache,
            "",
            hipfire_runtime::prompt_frame::CachedAssistantTurn {
                reasoning: Some(hipfire_runtime::prompt_frame::CachedAssistantBody {
                    token_ids: Vec::new(),
                    text: "The user is asking about entry 4.\n".to_string(),
                }),
                tools: Vec::new(),
                content: Some(body(&[4, 5, 6])),
            },
        );
        insert(
            &mut cache,
            "answer C",
            hipfire_runtime::prompt_frame::CachedAssistantTurn {
                reasoning: Some(hipfire_runtime::prompt_frame::CachedAssistantBody {
                    token_ids: Vec::new(),
                    text: "plan C\n".to_string(),
                }),
                tools: Vec::new(),
                content: Some(body(&[7, 8, 9])),
            },
        );
        for content in ["", " \n", "<think>\nstill thinking\n</think>\n\n"] {
            assert!(
                qwen_jinja_lookup_turn(&mut cache, &assistant_msg(content), &[90]).is_none(),
                "empty message {content:?} must render from its text"
            );
            let mut empty_reasoning = assistant_msg(content);
            empty_reasoning.reasoning_content = Some(String::new());
            assert!(qwen_jinja_lookup_turn(&mut cache, &empty_reasoning, &[90]).is_none());
        }
        let mut echoed = assistant_msg("");
        echoed.reasoning_content = Some("The user is asking about entry 4.\n".to_string());
        let hit =
            qwen_jinja_lookup_turn(&mut cache, &echoed, &[90]).expect("echoed reasoning hits");
        assert_eq!(hit.content.expect("content").token_ids, vec![4, 5, 6]);
        echoed.reasoning_content = Some("another turn's reasoning\n".to_string());
        assert!(qwen_jinja_lookup_turn(&mut cache, &echoed, &[90]).is_none());
        let hit = qwen_jinja_lookup_turn(&mut cache, &assistant_msg("answer C"), &[90])
            .expect("content-identified turn keeps the unique fallback");
        assert_eq!(hit.content.expect("content").token_ids, vec![7, 8, 9]);
    }
}

/// Multi-turn history contract shared by the Qwen spec (MTP) and AR routes:
/// each route stores its emitted turn through its own terminal → cache-action
/// seam into the shared `qwen_cached_turn_entry`, and both render the next turn
/// through `qwen_jinja_cached_history_tokens`. Over a 5-turn chat every earlier
/// assistant turn must hit (splice its emitted IDs, not a re-encode) and both
/// routes must build byte-identical prompts.
#[cfg(test)]
mod qwen_history_chain_tests {
    use super::{
        qwen_cached_turn_entry, qwen_dflash_cache_action, qwen_dflash_cache_seq,
        qwen_dflash_wire_terminal, qwen_jinja_cached_history_tokens, qwen_jinja_lookup_turn,
    };
    use crate::ar::{qwen_ar_cache_action, QwenArRouteFinish, QwenArTerminalCause};
    use hipfire_engine::turn_cache::{apply_turn_cache_action, asst_turn_fingerprint};
    use hipfire_loader::AsstTurnCache;
    use hipfire_runtime::prompt_frame::{JinjaChatFrame, Message, Role};
    use hipfire_runtime::spec::FinishSummary;
    use hipfire_runtime::tokenizer::Tokenizer;

    const IM_END: u32 = 1;
    const BYTE_BASE: u32 = 100;

    fn byte_char(b: u8) -> char {
        let mut bs: Vec<u32> = ((b'!' as u32)..=(b'~' as u32)).collect();
        bs.extend(0xA1u32..=0xACu32);
        bs.extend(0xAEu32..=0xFFu32);
        let mut cs = bs.clone();
        let mut n = 0u32;
        for byte in 0u32..=255 {
            if !bs.contains(&byte) {
                bs.push(byte);
                cs.push(256 + n);
                n += 1;
            }
        }
        let i = bs.iter().position(|&x| x == b as u32).unwrap();
        char::from_u32(cs[i]).unwrap()
    }

    /// GPT-2 byte-level BPE with one merge (`h e`), so the canonical encode of
    /// "he" is one token while a producer may emit it as two byte tokens: a
    /// re-encoded (missed) history turn is then observably different from the
    /// spliced emitted IDs.
    fn tokenizer() -> Tokenizer {
        let mut entries = vec![
            r#""<|im_start|>": 0"#.to_string(),
            r#""<|im_end|>": 1"#.to_string(),
            r#""<think>": 2"#.to_string(),
            r#""</think>": 3"#.to_string(),
            r#""<|reserved_0|>": 4"#.to_string(),
            r#""<|reserved_1|>": 5"#.to_string(),
            r#""<|reserved_2|>": 6"#.to_string(),
            r#""<|endoftext|>": 7"#.to_string(),
            r#""he": 50"#.to_string(),
        ];
        for b in 0u32..=255 {
            let ch = byte_char(b as u8).to_string();
            let escaped = serde_json::to_string(&ch).unwrap();
            entries.push(format!("{escaped}: {}", BYTE_BASE + b));
        }
        let json = format!(
            r#"{{"model": {{"type": "BPE", "vocab": {{ {} }}, "merges": ["h e"]}},
                "added_tokens": [
                    {{"id": 0, "content": "<|im_start|>", "special": true}},
                    {{"id": 1, "content": "<|im_end|>", "special": true}},
                    {{"id": 2, "content": "<think>", "special": true}},
                    {{"id": 3, "content": "</think>", "special": true}},
                    {{"id": 4, "content": "<|reserved_0|>", "special": true}},
                    {{"id": 5, "content": "<|reserved_1|>", "special": true}},
                    {{"id": 6, "content": "<|reserved_2|>", "special": true}},
                    {{"id": 7, "content": "<|endoftext|>", "special": true}}
                ]}}"#,
            entries.join(", ")
        );
        Tokenizer::from_hf_json(&json).expect("test tokenizer")
    }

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
    fn tool_argument_reorder_nested_and_typed_values() {
        let current: serde_json::Value = serde_json::from_str(
            r#"{"b":[{"y":null,"x":true},7],"a":{"z":"{\"x\":1}\n雪","k":2}}"#,
        )
        .unwrap();
        let producer: serde_json::Value = serde_json::from_str(
            r#"{"a":{"k":2,"z":"{\"x\":1}\n雪"},"b":[{"x":true,"y":null},7]}"#,
        )
        .unwrap();
        let ordered = super::qwen_reorder_json_like(&current, &producer).unwrap();
        assert_eq!(current, ordered);
        assert_eq!(
            serde_json::to_string(&ordered).unwrap(),
            serde_json::to_string(&producer).unwrap()
        );
        assert_eq!(
            super::qwen_reorder_json_like(&producer, &producer),
            Some(producer.clone())
        );
        for bad in [
            r#"{"a":{"k":2},"b":[{"x":true,"y":null},7]}"#,
            r#"{"a":{"k":2,"z":"{\"x\":1}\n雪","extra":0},"b":[{"x":true,"y":null},7]}"#,
            r#"{"a":{"k":2,"z":"{\"x\":1}\n雪"}}"#,
            r#"{"a":{"k":2,"z":"{\"x\":1}\n雪"},"b":[7,{"x":true,"y":null}]}"#,
            r#"{"a":{"k":2,"z":"{\"x\":1}\n雪"},"b":[{"x":"true","y":null},7],"extra":0}"#,
        ] {
            let bad = serde_json::from_str(bad).unwrap();
            assert!(super::qwen_reorder_json_like(&current, &bad).is_none());
        }
    }

    #[test]
    fn tool_argument_history_fail_closed_and_exact_extension() {
        use hipfire_runtime::prompt_frame::ToolCall;
        let tok = tokenizer();
        let frame = JinjaChatFrame {
            tokenizer: &tok,
            template: "",
            system: None,
            user: "",
            enable_thinking: false,
            bos_token: None,
            reasoning_strength: None,
            reasoning_effort: None,
        };
        let body = "<|im_start|>assistant\n<tool_call><function=f><parameter=a>\ntrue\n</parameter><parameter=b>\n{\"x\":1,\"y\":null}\n</parameter></function></tool_call><|im_end|>";
        let prefix = tok.encode(body);
        let mut assistant = msg(Role::Assistant, "");
        assistant.tool_calls.push(ToolCall {
            id: None,
            name: "f".into(),
            arguments: serde_json::from_str(r#"{"b":{"y":null,"x":1},"a":true}"#).unwrap(),
            rendered_body: None,
        });
        let hist = vec![assistant.clone(), msg(Role::Tool, "ok")];
        let repaired = super::qwen_tool_argument_order_history(&frame, &prefix, &hist).unwrap();
        // Qwen4 commits the terminator; dense AR also consumes ChatML's newline.
        let dense_prefix = tok.encode(&format!("{body}\n"));
        let dense_repaired =
            super::qwen_tool_argument_order_history(&frame, &dense_prefix, &hist).unwrap();
        assert_eq!(
            serde_json::to_string(&dense_repaired[0].tool_calls[0].arguments).unwrap(),
            serde_json::to_string(&repaired[0].tool_calls[0].arguments).unwrap()
        );
        for (label, producer) in [("qwen4-ar", &prefix), ("dense-ar", &dense_prefix)] {
            let mut candidate = producer.clone();
            candidate.push(100);
            assert_eq!(
                super::qwen_accept_tool_argument_replay(&frame, &hist, producer, vec![99], |_| Ok(
                    candidate.clone()
                )),
                candidate,
                "{label}"
            );
        }
        assert_eq!(
            repaired[0].tool_calls[0].arguments,
            assistant.tool_calls[0].arguments
        );
        assert_eq!(
            serde_json::to_string(&repaired[0].tool_calls[0].arguments).unwrap(),
            r#"{"a":true,"b":{"x":1,"y":null}}"#
        );
        assert!(super::qwen_tool_argument_order_history(&frame, &prefix, &repaired).is_none());
        let baseline = vec![99, 98];
        let mut extension = prefix.clone();
        extension.push(100);
        let accept = |candidate: Result<Vec<u32>, String>| {
            super::qwen_accept_tool_argument_replay(
                &frame,
                &hist,
                &prefix,
                baseline.clone(),
                |_| candidate.clone(),
            )
        };
        assert_eq!(accept(Ok(extension.clone())), extension);
        assert_eq!(accept(Ok(prefix.clone())), baseline);
        assert_eq!(accept(Ok(vec![0; prefix.len() + 1])), baseline);
        assert_eq!(accept(Err("render doubt".into())), baseline);
        assert_eq!(
            super::qwen_accept_tool_argument_replay(
                &frame,
                &hist,
                &prefix,
                extension.clone(),
                |_| panic!("exact echoes must not render twice")
            ),
            extension
        );
        for arguments in [
            r#"{"a":true}"#,
            r#"{"a":true,"b":{"x":1}}"#,
            r#"{"a":true,"b":{"x":1,"y":null,"z":2}}"#,
            r#"{"a":true,"b":{"x":1,"y":null},"z":0}"#,
        ] {
            let mut bad = hist.clone();
            bad[0].tool_calls[0].arguments = serde_json::from_str(arguments).unwrap();
            assert!(super::qwen_tool_argument_order_history(&frame, &prefix, &bad).is_none());
        }
        for malformed in [
            body.replace("</parameter>", ""),
            body.replace("</function>", ""),
            body.replace("</tool_call>", ""),
            body.replace("<parameter=a>", "<parameter=b>"),
            body.replace("<function=f>", "<function=other>"),
        ] {
            assert!(super::qwen_tool_argument_order_history(
                &frame,
                &tok.encode(&malformed),
                &hist
            )
            .is_none());
        }
        let mut bad = hist.clone();
        bad[0].tool_calls.push(assistant.tool_calls[0].clone());
        assert!(super::qwen_tool_argument_order_history(&frame, &prefix, &bad).is_none());
        let mut two = hist.clone();
        let mut second = assistant.tool_calls[0].clone();
        second.name = "g".into();
        two[0].tool_calls.push(second);
        let pair = body.replace("</tool_call>", "</tool_call><tool_call><function=g><parameter=a>\ntrue\n</parameter><parameter=b>\n{\"x\":1,\"y\":null}\n</parameter></function></tool_call>");
        let pair_ids = tok.encode(&pair);
        assert!(super::qwen_tool_argument_order_history(&frame, &pair_ids, &two).is_some());
        two[0].tool_calls.swap(0, 1);
        assert!(super::qwen_tool_argument_order_history(&frame, &pair_ids, &two).is_none());
    }

    #[test]
    fn tool_argument_render_preserves_reasoning_and_content() {
        use hipfire_runtime::prompt_frame::ToolCall;
        let tok = tokenizer();
        let template = "{% for m in messages %}<|im_start|>{{ m.role }}\n{% if m.reasoning_content is defined %}<think>{{ m.reasoning_content }}</think>{% endif %}{{ m.content }}{% for c in m.tool_calls %}<tool_call><function={{ c.name }}>{% for k,v in c.arguments.items() %}<parameter={{ k }}>\n{{ v }}\n</parameter>{% endfor %}</function></tool_call>{% endfor %}<|im_end|>{% endfor %}<|im_start|>assistant\n";
        let frame = JinjaChatFrame {
            tokenizer: &tok,
            template,
            system: None,
            user: "",
            enable_thinking: false,
            bos_token: None,
            reasoning_strength: None,
            reasoning_effort: None,
        };
        let mut assistant = msg(Role::Assistant, "prose");
        assistant.reasoning_content = Some("reason".into());
        assistant.tool_calls.push(ToolCall {
            id: None,
            name: "f".into(),
            arguments: serde_json::from_str(r#"{"a":"雪\nline","b":"{\"x\":1}"}"#).unwrap(),
            rendered_body: None,
        });
        let prefix = tok.encode("<|im_start|>assistant\n<think>reason</think>prose<tool_call><function=f><parameter=a>\n雪\nline\n</parameter><parameter=b>\n{\"x\":1}\n</parameter></function></tool_call><|im_end|>");
        let mut hist = vec![assistant, msg(Role::Tool, "ok")];
        hist[0].tool_calls[0].arguments =
            serde_json::from_str(r#"{"b":"{\"x\":1}","a":"雪\nline"}"#).unwrap();
        let render = |h: &[Message]| frame.render_messages(h, None, None).map(|s| tok.encode(&s));
        let baseline = render(&hist).unwrap();
        let repaired = super::qwen_accept_tool_argument_replay(
            &frame,
            &hist,
            &prefix,
            baseline.clone(),
            render,
        );
        assert!(repaired.len() > prefix.len() && repaired.starts_with(&prefix));
        for reasoning in [false, true] {
            let mut edited = hist.clone();
            if reasoning {
                edited[0].reasoning_content = Some("edited".into());
            } else {
                edited[0].content = "edited".into();
            }
            let baseline = render(&edited).unwrap();
            assert_eq!(
                super::qwen_accept_tool_argument_replay(
                    &frame,
                    &edited,
                    &prefix,
                    baseline.clone(),
                    render
                ),
                baseline
            );
        }
    }

    #[derive(Clone, Copy, PartialEq, Debug)]
    enum Route {
        Mtp,
        Ar,
    }

    /// Store one emitted turn through the route's production terminal →
    /// cache-action seam into the shared value contract.
    fn store_turn(
        route: Route,
        tok: &Tokenizer,
        cache: &mut AsstTurnCache,
        visible: &str,
        streamed: &[u32],
    ) {
        let nl: std::collections::HashSet<u32> = tok.encode("\n").into_iter().collect();
        let cached_seq = qwen_dflash_cache_seq(streamed, Some(IM_END), &nl);
        let mut insert = |fp: u64, seq: Vec<u32>| {
            cache.insert(fp, qwen_cached_turn_entry(tok, seq, false));
        };
        let stored = match route {
            Route::Mtp => {
                let finish = FinishSummary {
                    finish_reason: "stop",
                    visible_text: visible.to_string(),
                    decoded_eot: true,
                    ..FinishSummary::default()
                };
                let terminal = qwen_dflash_wire_terminal(&finish, false, false, visible, false);
                apply_turn_cache_action(
                    &mut insert,
                    &qwen_dflash_cache_action(&terminal),
                    cached_seq,
                )
            }
            Route::Ar => {
                let finish = QwenArRouteFinish {
                    finish_reason: "stop",
                    wire_tool_calls: Vec::new(),
                    store_cache: true,
                    trailing_visible: Vec::new(),
                    cause: QwenArTerminalCause::DecodedEot,
                };
                apply_turn_cache_action(
                    &mut insert,
                    &qwen_ar_cache_action(&finish, visible),
                    cached_seq,
                )
            }
        };
        assert!(
            stored.is_some(),
            "{route:?}: a clean stop must store its turn"
        );
    }

    /// The reply as the producer emitted it: one byte-level token per byte.
    fn emitted_body(reply: &str) -> Vec<u32> {
        reply.bytes().map(|b| BYTE_BASE + b as u32).collect()
    }

    /// Run a 5-turn chat on one route; returns each turn's prompt IDs.
    fn run_chat(route: Route, tok: &Tokenizer, template: &str) -> Vec<Vec<u32>> {
        let frame = JinjaChatFrame {
            tokenizer: tok,
            template,
            system: None,
            user: "",
            enable_thinking: false,
            bos_token: Some(""),
            reasoning_strength: None,
            reasoning_effort: None,
        };
        let label = match route {
            Route::Mtp => "dflash",
            Route::Ar => "qwen4-ar",
        };
        let users = [
            "write code",
            "solve math",
            "explain seasons",
            "tell a story",
            "give tips",
        ];
        let replies = [
            "the helper merges them",
            "he drove; the sum is 210",
            "the tilt, hence the heat",
            "the keeper held the helm",
            "use the help; then rest",
        ];
        let mut cache = AsstTurnCache::new_from_env();
        let mut history = vec![msg(Role::System, "be helpful")];
        let mut prompts = Vec::new();
        for (turn, (user, reply)) in users.iter().zip(replies).enumerate() {
            history.push(msg(Role::User, user));
            let cold = tok.encode(&frame.render_messages(&history, None, None).unwrap());
            let prompt = qwen_jinja_cached_history_tokens(
                &frame,
                &mut cache,
                &cold,
                &history,
                None,
                hipfire_runtime::prompt_frame::ToolTurnSplice::Envelopes,
                label,
                None,
            )
            .unwrap();
            // Every earlier turn hits: its entry is still cached AND its
            // emitted byte-level IDs (absent from any canonical re-encode,
            // which merges `he`) appear verbatim in the prompt.
            for (earlier, emitted) in history
                .iter()
                .filter(|m| m.role == Role::Assistant)
                .zip(replies.iter().map(|r| emitted_body(r)))
            {
                assert!(
                    qwen_jinja_lookup_turn(&mut cache, earlier, &[]).is_some(),
                    "{route:?} turn {turn}: earlier assistant turn {:?} must stay cached",
                    earlier.content
                );
                assert!(
                    prompt.windows(emitted.len()).any(|w| w == emitted.as_slice()),
                    "{route:?} turn {turn}: earlier assistant turn {:?} must splice its emitted IDs",
                    earlier.content
                );
            }
            prompts.push(prompt);
            // The producer emitted the reply byte-by-byte (non-canonical vs the
            // `he` merge) and then `<|im_end|>`; the client echoes the text.
            let mut streamed = emitted_body(reply);
            streamed.push(IM_END);
            store_turn(route, tok, &mut cache, reply, &streamed);
            history.push(msg(Role::Assistant, reply));
        }
        prompts
    }

    #[test]
    fn five_turn_chat_mtp_and_ar_build_identical_prompts_and_every_turn_hits() {
        let tok = tokenizer();
        assert_eq!(
            tok.encode("he"),
            vec![50],
            "fixture: `he` must merge canonically"
        );
        // Qwen3.5-style (bare history turns: primer prepended at lookup) and
        // Qwen3.8-style (history turns re-emit the closed-think primer).
        let bare = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n<think>\n\n</think>\n\n{% endif %}";
        let primed = "{% for m in messages %}<|im_start|>{{ m.role }}\n{% if m.role == 'assistant' %}<think>\n\n</think>\n\n{% endif %}{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n<think>\n\n</think>\n\n{% endif %}";
        for template in [bare, primed] {
            let mtp = run_chat(Route::Mtp, &tok, template);
            let ar = run_chat(Route::Ar, &tok, template);
            assert_eq!(mtp.len(), 5);
            for (turn, (m, a)) in mtp.iter().zip(&ar).enumerate() {
                assert_eq!(
                    m, a,
                    "turn {turn}: MTP and AR prompts must be byte-identical"
                );
            }
        }
    }

    /// Qwen3.8-shaped inline tool-call template (closed-think history turns,
    /// `<tool_call>` blocks after the content, tool results in a user turn).
    const INLINE_TOOLS: &str = "{% for m in messages %}{% if m.role == 'assistant' %}<|im_start|>assistant\n<think>\n\n</think>\n\n{{ m.content }}{% for c in m.tool_calls %}<tool_call>\n<function={{ c.name }}>\n{% for k, v in c.arguments.items() %}<parameter={{ k }}>\n{{ v }}\n</parameter>\n{% endfor %}</function>\n</tool_call>{% endfor %}<|im_end|>\n{% elif m.role == 'tool' %}<|im_start|>user\n<tool_response>\n{{ m.content }}\n</tool_response><|im_end|>\n{% else %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endif %}{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n<think>\n\n</think>\n\n{% endif %}";

    fn call(name: &str, path: &str) -> hipfire_runtime::prompt_frame::ToolCall {
        hipfire_runtime::prompt_frame::ToolCall {
            id: Some("call_0".into()),
            name: name.into(),
            arguments: serde_json::json!({ "path": path }),
            rendered_body: None,
        }
    }

    /// A tool-call turn replays its emitted IDs under `WholeBody`, so the next
    /// turn strictly extends the committed conversation; the cache key covers
    /// the call's name and arguments (and echoed prose), so a client that edits
    /// any of them misses and never gets the stale emitted bytes.
    #[test]
    fn whole_body_tool_turn_replays_emitted_ids_and_edited_turns_miss() {
        use hipfire_runtime::prompt_frame::ToolTurnSplice;
        let tok = tokenizer();
        let frame = JinjaChatFrame {
            tokenizer: &tok,
            template: INLINE_TOOLS,
            system: None,
            user: "",
            enable_thinking: false,
            bos_token: Some(""),
            reasoning_strength: None,
            reasoning_effort: None,
        };
        let history = vec![msg(Role::System, "be helpful"), msg(Role::User, "read it")];
        let cold = tok.encode(&frame.render_messages(&history, None, None).unwrap());
        // The producer emits prose and the call byte by byte: `he` stays
        // unmerged, so any template re-encode of this turn differs from it.
        let prose = "he reads the file";
        let body = format!(
            "{prose}\n\n<tool_call>\n<function=read_file>\n<parameter=path>\nhe.txt\n</parameter>\n</function>\n</tool_call>"
        );
        let mut streamed = emitted_body(&body);
        streamed.push(IM_END);
        let mut consumed = cold.clone();
        consumed.extend_from_slice(&streamed);
        let nl: std::collections::HashSet<u32> = tok.encode("\n").into_iter().collect();
        let mut cache = AsstTurnCache::new_from_env();
        cache.insert(
            asst_turn_fingerprint(
                &crate::common::normalize_asst_turn_for_fingerprint(prose),
                &[call("read_file", "he.txt")],
            ),
            qwen_cached_turn_entry(
                &tok,
                qwen_dflash_cache_seq(&streamed, Some(IM_END), &nl),
                false,
            ),
        );
        let next = |content: &str, c: hipfire_runtime::prompt_frame::ToolCall| {
            let mut assistant = msg(Role::Assistant, content);
            assistant.tool_calls.push(c);
            let mut h = history.clone();
            h.push(assistant);
            h.push(msg(Role::Tool, "ok"));
            h
        };
        let mut render = |h: &[Message], mode: ToolTurnSplice| {
            let cold = tok.encode(&frame.render_messages(h, None, None).unwrap());
            qwen_jinja_cached_history_tokens(
                &frame,
                &mut cache,
                &cold,
                h,
                None,
                mode,
                "qwen4",
                Some(&consumed),
            )
            .unwrap()
        };
        let extends = |p: &[u32]| p.len() > consumed.len() && p.starts_with(&consumed);
        // Unedited echoes hit: with the producer's prose, and with the empty
        // content most clients send on tool-call turns.
        for echoed in [prose, ""] {
            let h = next(echoed, call("read_file", "he.txt"));
            assert!(
                extends(&render(&h, ToolTurnSplice::WholeBody)),
                "echo {echoed:?} must extend"
            );
            // The template re-render cannot reproduce the emitted bytes.
            assert!(
                !extends(&render(&h, ToolTurnSplice::Envelopes)),
                "Envelopes re-renders the call"
            );
        }
        // Edited arguments, edited name, edited prose: each misses, and the
        // render carries none of the stale emitted IDs.
        for (label, h) in [
            ("arguments", next(prose, call("read_file", "she.txt"))),
            ("name", next(prose, call("open_file", "he.txt"))),
            (
                "prose",
                next("she reads the file", call("read_file", "he.txt")),
            ),
        ] {
            let plain = tok.encode(&frame.render_messages(&h, None, None).unwrap());
            let rendered = render(&h, ToolTurnSplice::WholeBody);
            assert_eq!(
                rendered, plain,
                "edited {label}: must fall back to the template render"
            );
            assert!(
                !rendered
                    .windows(streamed.len() - 1)
                    .any(|w| w == &streamed[..streamed.len() - 1]),
                "edited {label}: the stale emitted body must not be replayed"
            );
        }
    }

    // ── Reasoning-keyed history: think-only / empty-content turns ─────────
    //
    // Several turns of one chat can share a content/tool fingerprint (every
    // think-only turn has empty content). The cache therefore keys each turn
    // by (fingerprint, producer reasoning); a client that echoes
    // `reasoning_content` selects its own turn exactly, and one that does not
    // hits only when exactly one cached turn matches.

    /// Qwen3.8-shaped history template: every assistant turn replays
    /// `<think>\n{reasoning|trim}\n</think>\n\n{content}`, and the generation
    /// prompt opens `<think>` (every turn generates after a primed `<think>\n`).
    const THINK_HISTORY: &str = "{% for m in messages %}{% if m.role == 'assistant' %}{% set rc = '' %}{% if m.reasoning_content is string %}{% set rc = m.reasoning_content %}{% endif %}{% set rc = rc|trim %}<|im_start|>assistant\n<think>\n{{ rc }}\n</think>\n\n{{ m.content }}<|im_end|>\n{% else %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endif %}{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n<think>\n{% endif %}";

    const EOS: u32 = 7;

    /// One scripted model turn: the text generated after the primed
    /// `<think>\n` (emitted byte by byte, so `he` stays unmerged and a
    /// re-encode is observably different), the token that ends it, and what the
    /// router must show the client.
    struct Gen {
        body: &'static str,
        end: u32,
        open_think: bool,
        reasoning: &'static str,
        content: &'static str,
    }

    /// Closed-think empty-content turns (0, 1, 4), an open-think turn ended by
    /// `<|im_end|>` (2) and by `<|endoftext|>` (5), and normal think + answer
    /// turns (3, 6).
    const SCRIPT: [Gen; 7] = [
        Gen {
            body: "plan he one\n</think>\n\n",
            end: IM_END,
            open_think: false,
            reasoning: "plan he one\n",
            content: "",
        },
        Gen {
            body: "plan he two\n</think>\n\n",
            end: IM_END,
            open_think: false,
            reasoning: "plan he two\n",
            content: "",
        },
        Gen {
            body: "still he thinking",
            end: IM_END,
            open_think: true,
            reasoning: "still he thinking",
            content: "",
        },
        Gen {
            body: "think he\n</think>\n\nthe answer he gave",
            end: IM_END,
            open_think: false,
            reasoning: "think he\n",
            content: "the answer he gave",
        },
        Gen {
            body: "plan he four\n</think>\n\n",
            end: IM_END,
            open_think: false,
            reasoning: "plan he four\n",
            content: "",
        },
        Gen {
            body: "he trails off",
            end: EOS,
            open_think: true,
            reasoning: "he trails off",
            content: "",
        },
        Gen {
            body: "weigh he\n</think>\n\nhe finished",
            end: IM_END,
            open_think: false,
            reasoning: "weigh he\n",
            content: "he finished",
        },
    ];

    struct Wire {
        reasoning: String,
        content: String,
    }

    fn contains(hay: &[u32], needle: &[u32]) -> bool {
        hay.windows(needle.len()).any(|w| w == needle)
    }

    /// Generate one scripted turn through the route's real producer (the AR
    /// semantic producer, or the native-MTP `Qwen35Emit`), classify the
    /// terminal through the route's real finish seam, and store it through the
    /// route's cache-action seam into the shared `qwen_cached_turn_entry`.
    /// Returns what the client observed on the wire.
    fn produce_turn(route: Route, tok: &Tokenizer, cache: &mut AsstTurnCache, step: &Gen) -> Wire {
        let mut ids = emitted_body(step.body);
        ids.push(step.end);
        produce_turn_ids(route, tok, cache, step, &ids, false)
    }

    fn produce_turn_ids(
        route: Route,
        tok: &Tokenizer,
        cache: &mut AsstTurnCache,
        step: &Gen,
        ids: &[u32],
        length: bool,
    ) -> Wire {
        use hipfire_arch_qwen35::spec_emit::Qwen35Emit;
        use hipfire_runtime::prompt_frame::{AssistantPrefix, ThinkMode};
        use hipfire_runtime::spec::{ClientEvent, SpecEmitCtx};

        let nl: std::collections::HashSet<u32> = tok.encode("\n").into_iter().collect();
        let mut insert = |fp: u64, seq: Vec<u32>| {
            cache.insert(fp, qwen_cached_turn_entry(tok, seq, true));
        };
        let (mut reasoning, mut content) = (String::new(), String::new());
        match route {
            Route::Mtp => {
                let mut emit = Qwen35Emit::from_ctx(SpecEmitCtx {
                    tokenizer: tok,
                    eos: EOS,
                    im_end: Some(IM_END),
                    tools: None,
                    enable_grammar: false,
                    stop: Vec::new(),
                    min_tokens: 0,
                    max_think: 0,
                    max_tokens: 4096,
                    assistant_prefix: AssistantPrefix::OpenThink,
                    think_mode: ThinkMode::NonThink,
                    decoded_vocab: None,
                });
                let mut route_event = |ev: &ClientEvent| match ev {
                    ClientEvent::Token(t) => content.push_str(t),
                    ClientEvent::Reasoning(t) => reasoning.push_str(t),
                    _ => {}
                };
                for (i, &id) in ids.iter().enumerate() {
                    let outcome = if i == 0 {
                        emit.begin(id)
                    } else {
                        emit.observe(id)
                    };
                    outcome.events.iter().for_each(&mut route_event);
                    if outcome.stop.is_some() {
                        break;
                    }
                }
                let streamed = emit.streamed_tokens().to_vec();
                let finish = emit.finish();
                finish.events.iter().for_each(&mut route_event);
                assert_eq!(
                    finish.open_think, step.open_think,
                    "spec emitter open_think"
                );
                let visible = if !finish.visible_text.is_empty() {
                    finish.visible_text.clone()
                } else {
                    super::qwen_dflash_visible_from_finish(&finish)
                };
                let terminal = qwen_dflash_wire_terminal(&finish, length, false, &visible, false);
                let stored = apply_turn_cache_action(
                    &mut insert,
                    &qwen_dflash_cache_action(&terminal),
                    qwen_dflash_cache_seq(&streamed, Some(IM_END), &nl),
                );
                assert!(
                    stored.is_some(),
                    "Mtp: a safe terminal must store {:?}",
                    step.body
                );
            }
            Route::Ar => {
                let mut producer = crate::ar::QwenArSemanticProducer::new("p", true);
                let (mut sink, mut conversation, mut streamed, mut seq_pos) =
                    (Vec::new(), Vec::new(), Vec::new(), 0usize);
                for &id in ids {
                    let mut bytes = Vec::new();
                    tok.decode_token_bytes_into(id, &mut bytes);
                    let stopped = producer
                        .commit_and_observe(
                            &mut sink,
                            &mut conversation,
                            &mut streamed,
                            &mut seq_pos,
                            id,
                            &bytes,
                        )
                        .expect("classify");
                    if stopped || id == EOS || tok.is_terminator(id) {
                        break;
                    }
                }
                let (finish, visible) = producer.finish(&mut sink, length).expect("finish");
                assert_eq!(
                    finish.cause,
                    if length {
                        QwenArTerminalCause::LengthCap
                    } else if step.open_think {
                        QwenArTerminalCause::OpenThink
                    } else {
                        QwenArTerminalCause::DecodedEot
                    },
                    "AR terminal cause"
                );
                let stored = apply_turn_cache_action(
                    &mut insert,
                    &qwen_ar_cache_action(&finish, &visible),
                    qwen_dflash_cache_seq(&streamed, Some(IM_END), &nl),
                );
                assert!(
                    stored.is_some(),
                    "Ar: a safe terminal must store {:?}",
                    step.body
                );
                for line in String::from_utf8(sink).unwrap().lines() {
                    let event: serde_json::Value = serde_json::from_str(line).unwrap();
                    match event["type"].as_str() {
                        Some("token") => content.push_str(event["text"].as_str().unwrap()),
                        Some("reasoning") => reasoning.push_str(event["text"].as_str().unwrap()),
                        _ => {}
                    }
                }
            }
        }
        assert_eq!(
            reasoning, step.reasoning,
            "{route:?}: router reasoning for {:?}",
            step.body
        );
        assert_eq!(
            content, step.content,
            "{route:?}: router content for {:?}",
            step.body
        );
        Wire { reasoning, content }
    }

    /// Run the scripted chat on one route. `echo` sends the router-produced
    /// `reasoning_content` back (a rich client); otherwise only the content.
    /// Returns each turn's prompt IDs.
    fn run_think_chain(route: Route, tok: &Tokenizer, echo: bool) -> Vec<Vec<u32>> {
        let frame = JinjaChatFrame {
            tokenizer: tok,
            template: THINK_HISTORY,
            system: None,
            user: "",
            enable_thinking: true,
            bos_token: Some(""),
            reasoning_strength: None,
            reasoning_effort: None,
        };
        let label = match route {
            Route::Mtp => "dflash",
            Route::Ar => "qwen4-ar",
        };
        let bodies: Vec<Vec<u32>> = SCRIPT.iter().map(|g| emitted_body(g.body)).collect();
        let nl = tok.encode("\n");
        let render = |cache: &mut AsstTurnCache, history: &[Message]| {
            let cold = tok.encode(&frame.render_messages(history, None, None).unwrap());
            qwen_jinja_cached_history_tokens(
                &frame,
                cache,
                &cold,
                history,
                None,
                hipfire_runtime::prompt_frame::ToolTurnSplice::Envelopes,
                label,
                None,
            )
            .unwrap()
        };
        let mut cache = AsstTurnCache::new_from_env();
        let mut history = vec![msg(Role::System, "be helpful")];
        let mut prompts: Vec<Vec<u32>> = Vec::new();
        let mut contents: Vec<String> = Vec::new();
        let mut consumed: Vec<u32> = Vec::new();
        for (turn, step) in SCRIPT.iter().enumerate() {
            history.push(msg(Role::User, &format!("question {turn}")));
            let prompt = render(&mut cache, &history);
            if echo {
                // Every turn: the new prompt extends everything the producer
                // consumed last turn, so the KV prefix is reused in full, and
                // every earlier turn replays its own emitted IDs.
                if turn > 0 {
                    assert!(
                        prompt.len() > consumed.len() && prompt.starts_with(&consumed),
                        "{route:?} turn {turn}: prompt must start with the consumed conversation"
                    );
                }
                for (k, body) in bodies[..turn].iter().enumerate() {
                    assert!(
                        contains(&prompt, body),
                        "{route:?} turn {turn}: earlier turn {k} must splice its own emitted IDs"
                    );
                }
            } else {
                // No echoed reasoning: a turn hits only when it is the sole
                // cached turn with its content and that content is not empty
                // (#1198: an empty message names no turn); anything else is a
                // plain miss. Never another turn's tokens.
                for k in 0..turn {
                    let sharing = contents[..turn]
                        .iter()
                        .filter(|c| **c == contents[k])
                        .count();
                    let anonymous =
                        crate::common::normalize_asst_turn_for_fingerprint(&contents[k])
                            .trim()
                            .is_empty();
                    assert_eq!(
                        contains(&prompt, &bodies[k]),
                        sharing == 1 && !anonymous,
                        "{route:?} turn {turn}: earlier turn {k} (shares its content with {sharing} turn(s), empty {anonymous})"
                    );
                }
            }
            let wire = produce_turn(route, tok, &mut cache, step);
            consumed = prompt.clone();
            consumed.extend_from_slice(&bodies[turn]);
            // The EOS terminator token is route-dependent (the trailer and
            // template `<|im_end|>` differ), so only an `<|im_end|>` turn also
            // consumes its terminator and ChatML newline.
            if step.end == IM_END {
                consumed.push(IM_END);
                consumed.extend_from_slice(&nl);
            }
            let mut assistant = msg(Role::Assistant, &wire.content);
            if echo {
                assistant.reasoning_content = Some(wire.reasoning.clone());
            }
            contents.push(wire.content);
            history.push(assistant);
            prompts.push(prompt);
        }
        if echo {
            // Edited echoed reasoning is exact-key: it must not splice the
            // stale emitted body, and untouched turns still hit.
            history.push(msg(Role::User, "question final"));
            history[4].reasoning_content = Some("edited reasoning".into());
            let edited = render(&mut cache, &history);
            for (k, body) in bodies.iter().enumerate() {
                assert_eq!(
                    contains(&edited, body),
                    k != 1,
                    "{route:?} edited-turn render: turn {k}"
                );
            }
        }
        prompts
    }

    #[test]
    fn think_only_chain_with_echoed_reasoning_hits_every_turn_on_mtp_and_ar() {
        let tok = tokenizer();
        let mtp = run_think_chain(Route::Mtp, &tok, true);
        let ar = run_think_chain(Route::Ar, &tok, true);
        assert_eq!(mtp.len(), SCRIPT.len());
        assert!(SCRIPT.len() >= 4);
        for (turn, (m, a)) in mtp.iter().zip(&ar).enumerate() {
            assert_eq!(
                m, a,
                "turn {turn}: MTP and AR prompts must be byte-identical"
            );
        }
    }

    #[test]
    fn think_only_chain_without_echo_never_splices_another_turns_tokens() {
        let tok = tokenizer();
        for route in [Route::Mtp, Route::Ar] {
            run_think_chain(route, &tok, false);
        }
    }

    fn run_length_chain(step: &Gen) {
        let tok = tokenizer();
        // Prose stays noncanonical byte IDs; think markers are actual special
        // IDs, like the R2 failure, rather than byte-spelled marker text.
        let mut body = Vec::new();
        let mut rest = step.body.as_bytes();
        while !rest.is_empty() {
            if let Some(tail) = rest.strip_prefix(b"<think>") {
                body.push(2);
                rest = tail;
            } else if let Some(tail) = rest.strip_prefix(b"</think>") {
                body.push(3);
                rest = tail;
            } else {
                body.push(BYTE_BASE + u32::from(rest[0]));
                rest = &rest[1..];
            }
        }
        let frame = JinjaChatFrame {
            tokenizer: &tok,
            template: THINK_HISTORY,
            system: None,
            user: "",
            enable_thinking: true,
            bos_token: Some(""),
            reasoning_strength: None,
            reasoning_effort: None,
        };
        let mut route_prompts = Vec::new();
        for route in [Route::Mtp, Route::Ar] {
            let mut cache = AsstTurnCache::new_from_env();
            let mut history = vec![msg(Role::System, "be helpful")];
            let mut committed = Vec::new();
            let mut prompts = Vec::new();
            for turn in 0..=3 {
                history.push(msg(Role::User, &format!("question {turn}")));
                let cold = tok.encode(&frame.render_messages(&history, None, None).unwrap());
                let prompt = qwen_jinja_cached_history_tokens(
                    &frame,
                    &mut cache,
                    &cold,
                    &history,
                    None,
                    hipfire_runtime::prompt_frame::ToolTurnSplice::Envelopes,
                    match route {
                        Route::Mtp => "dflash",
                        Route::Ar => "qwen4-ar",
                    },
                    Some(&committed),
                )
                .unwrap();
                if turn > 0 {
                    assert!(
                        prompt.len() > committed.len(),
                        "{route:?} turn {turn}: strict append"
                    );
                    assert_eq!(
                        prompt
                            .iter()
                            .zip(&committed)
                            .take_while(|(a, b)| a == b)
                            .count(),
                        committed.len(),
                        "{route:?} turn {turn}: full prefix reuse, zero old rows re-prefilled"
                    );
                }
                if turn == 2 {
                    assert!(
                        !cold.starts_with(&committed),
                        "fixture must diverge without splicing"
                    );
                    // Every history turn gets the template-owned EOT. No
                    // synthetic think close may appear before that marker.
                    let mut trailer = vec![IM_END];
                    trailer.extend(tok.encode("\n"));
                    assert!(prompt[committed.len()..].starts_with(&trailer));
                    assert!(contains(&prompt, &body), "special IDs replay verbatim");
                }
                prompts.push(prompt.clone());
                if turn == 3 {
                    break;
                }
                let (wire, generated) = if turn == 1 {
                    (
                        produce_turn_ids(route, &tok, &mut cache, step, &body, true),
                        body.clone(),
                    )
                } else {
                    let normal = &SCRIPT[3];
                    let wire = produce_turn(route, &tok, &mut cache, normal);
                    let mut generated = emitted_body(normal.body);
                    generated.push(IM_END);
                    generated.extend(tok.encode("\n"));
                    (wire, generated)
                };
                committed = prompt;
                committed.extend(generated);
                let mut assistant = msg(Role::Assistant, &wire.content);
                assistant.reasoning_content = Some(wire.reasoning);
                let cached =
                    qwen_jinja_lookup_turn(&mut cache, &assistant, &[]).expect("stored turn");
                if turn == 1 {
                    assert_eq!(
                        cached.content.unwrap().token_ids,
                        body,
                        "length body stays exact"
                    );
                }
                history.push(assistant);
            }
            route_prompts.push(prompts);
        }
        assert_eq!(
            route_prompts[0], route_prompts[1],
            "MTP and AR prompts stay identical"
        );
    }

    #[test]
    fn length_inside_open_think_chain_reuses_full_prefix_on_mtp_and_ar() {
        run_length_chain(&Gen {
            body: "still he thinking",
            end: 0, // Unused: length emits no terminator.
            open_think: true,
            reasoning: "still he thinking",
            content: "",
        });
    }

    #[test]
    fn length_with_literal_think_special_ids_chain_reuses_full_prefix_on_mtp_and_ar() {
        run_length_chain(&Gen {
            body: "plan he\n</think>\n\nquote <think>inner he</think>\n\nanswer he",
            end: 0,
            open_think: false,
            reasoning: "plan he\ninner he",
            content: "quote answer he",
        });
    }

    #[test]
    fn cached_turn_entry_reasoning_identity_ignores_trailing_terminators() {
        let tok = tokenizer();
        for (text, reasoning) in [
            ("plan he\n</think>\n\nanswer", "plan he\n"),
            ("still he thinking", "still he thinking"),
        ] {
            let body = emitted_body(text);
            let bare = qwen_cached_turn_entry(&tok, body.clone(), true);
            assert_eq!(
                bare.reasoning.as_ref().map(|r| r.text.as_str()),
                Some(reasoning)
            );
            for end in [IM_END, EOS] {
                let mut seq = body.clone();
                seq.push(end);
                let entry = qwen_cached_turn_entry(&tok, seq.clone(), true);
                assert_eq!(
                    entry.reasoning, bare.reasoning,
                    "terminator {end} must not enter the identity"
                );
                assert_eq!(
                    entry.content.expect("content").token_ids,
                    seq,
                    "body stays verbatim"
                );
            }
        }
    }

    #[test]
    fn open_think_and_length_store_only_without_a_call() {
        use hipfire_runtime::emit_text::ToolOutputRouter;
        let ar_store = |cause| {
            crate::ar::qwen_ar_finish_route(ToolOutputRouter::new(), cause, &mut String::new())
                .expect("finish")
                .store_cache
        };
        assert!(ar_store(QwenArTerminalCause::OpenThink));
        assert!(ar_store(QwenArTerminalCause::DecodedEot));
        assert!(ar_store(QwenArTerminalCause::LengthCap));
        assert!(!ar_store(QwenArTerminalCause::StopSequence));

        let open = |tool_calls: usize| FinishSummary {
            finish_reason: "open_think",
            open_think: true,
            decoded_eot: true,
            tool_calls,
            ..FinishSummary::default()
        };
        let spec_store =
            |finish: &FinishSummary, length: bool, grammar: bool| match qwen_dflash_wire_terminal(
                finish, length, grammar, "", false,
            ) {
                super::QwenDflashWireTerminal::Done { store_cache, .. } => store_cache,
                _ => false,
            };
        assert!(spec_store(&open(0), false, false));
        assert!(spec_store(&open(0), true, false), "length");
        assert!(!spec_store(&open(0), false, true), "grammar fail-closed");
        assert!(
            !spec_store(&open(1), false, false),
            "a completed call in the body"
        );
        assert!(
            !spec_store(&open(1), true, false),
            "length with a hidden completed call"
        );
        let truncated = FinishSummary {
            finish_reason: "truncated_tool_call",
            ..FinishSummary::default()
        };
        assert!(
            !spec_store(&truncated, true, false),
            "truncated length body"
        );
    }
}
#[cfg(test)]
mod pp_forward_order_tests {
    use super::publish_after_forward;

    #[test]
    fn failed_forward_publishes_neither_token_nor_done() {
        let mut events = Vec::new();
        let result = publish_after_forward::<&str>(Err("injected"), || {
            events.push("token");
            events.push("done");
        });

        assert_eq!(result, Err("injected"));
        assert!(
            events.is_empty(),
            "a failed forward must not publish token or done: {events:?}"
        );
    }

    #[test]
    fn successful_forward_publishes_once_after_mutation() {
        let mut events = Vec::new();
        let result = publish_after_forward::<&str>(Ok(()), || events.push("token"));

        assert_eq!(result, Ok(()));
        assert_eq!(events, vec!["token"]);
    }
}

/// CPU route test for PP reasoning/content splitting. The PP side drives the
/// production seam `generate_multi` calls per committed token
/// (`pp_classify_committed_token`) plus the shared producer `finish`; the
/// single-card side drives the producer the way `ar.rs` does. Both must equal
/// an independently written wire sequence, and a source guard pins that
/// `generate_multi` uses the seam instead of raw `token` writes.
#[cfg(test)]
mod pp_semantic_route_tests {
    use super::pp_classify_committed_token;
    use crate::ar::{qwen_ar_raw_commit_token, QwenArRawCommitDisposition, QwenArSemanticProducer};

    type Wire = Vec<(String, String)>;

    struct Script {
        name: &'static str,
        started_in_think: bool,
        /// Decoded bytes of each committed token, in order.
        chunks: &'static [&'static str],
        hit_length_cap: bool,
        /// Expected client wire: (event type, text), `reasoning`/`token` only.
        expected: &'static [(&'static str, &'static str)],
        finish_reason: &'static str,
        visible: &'static str,
    }

    const SCRIPTS: &[Script] = &[
        // Primed `<think>`: closer split across tokens, answer, a partial
        // `<th` marker head held by the think router until finalization, then
        // a decoded `<|im_end|>`.
        Script {
            name: "primed think, closer split across tokens, held marker head at EOT",
            started_in_think: true,
            chunks: &[
                "plan ",
                "it</th",
                "ink>\n\nthe ans",
                "wer <th",
                "<|im_end|>",
            ],
            hit_length_cap: false,
            expected: &[
                ("reasoning", "plan "),
                ("reasoning", "it"),
                ("token", "the ans"),
                ("token", "wer "),
                ("token", "<th"),
            ],
            finish_reason: "stop",
            visible: "the answer <th",
        },
        // Model-emitted `<think>` in the content stream, budget-spent turn:
        // a lone `<` is held by the EosFilter (stop-marker prefix) and then
        // the think router, and is released only by finalization.
        Script {
            name: "model-opened think, length cap, filter+router held tail",
            started_in_think: false,
            chunks: &["<think>rea", "son</think>\n\nhi", "!<"],
            hit_length_cap: true,
            expected: &[
                ("reasoning", "rea"),
                ("reasoning", "son"),
                ("token", "hi"),
                ("token", "!"),
                ("token", "<"),
            ],
            finish_reason: "length",
            visible: "hi!<",
        },
    ];

    fn parse_wire(sink: &[u8]) -> Wire {
        String::from_utf8(sink.to_vec())
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .filter_map(|ev| {
                let ty = ev["type"].as_str()?.to_owned();
                matches!(ty.as_str(), "reasoning" | "token")
                    .then(|| (ty, ev["text"].as_str().unwrap().to_owned()))
            })
            .collect()
    }

    /// Single-card AR: `generate_ar_with_forward`'s producer wiring.
    fn run_single_card(s: &Script) -> (Wire, &'static str, String) {
        let mut sink = Vec::new();
        let mut semantic =
            QwenArSemanticProducer::new_with_tool_protocol("r1", s.started_in_think, false)
                .with_stop(&[]);
        let (mut conversation, mut streamed, mut seq_pos) = (Vec::new(), Vec::new(), 0usize);
        for (i, chunk) in s.chunks.iter().enumerate() {
            let token = 1000 + i as u32;
            let stopped = semantic
                .commit_and_classify(
                    &mut sink,
                    token,
                    || {
                        let pos = qwen_ar_raw_commit_token(
                            &mut conversation,
                            &mut streamed,
                            &mut seq_pos,
                            token,
                            QwenArRawCommitDisposition::ClassifiedVisible,
                        );
                        (pos, chunk.as_bytes())
                    },
                    |pos, out| super::emit_committed_event(out, "r1", token, pos, 0),
                )
                .unwrap();
            if stopped {
                break;
            }
        }
        let (finish, visible) = semantic.finish(&mut sink, s.hit_length_cap).unwrap();
        (parse_wire(&sink), finish.finish_reason, visible)
    }

    /// PP: the per-token step `generate_multi` runs after `publish_after_forward`
    /// (stream push first, then the production seam), then the shared finish.
    fn run_pp(s: &Script) -> (Wire, &'static str, String) {
        let mut sink = Vec::new();
        let mut semantic =
            QwenArSemanticProducer::new_with_tool_protocol("r1", s.started_in_think, false);
        let mut streamed: Vec<u32> = Vec::new();
        for (i, chunk) in s.chunks.iter().enumerate() {
            let token = 1000 + i as u32;
            streamed.push(token);
            let stopped = pp_classify_committed_token(
                &mut semantic,
                &mut sink,
                "r1",
                token,
                streamed.len() - 1,
                chunk.as_bytes(),
                0,
            )
            .unwrap();
            if stopped {
                break;
            }
        }
        let (finish, visible) = semantic.finish(&mut sink, s.hit_length_cap).unwrap();
        (parse_wire(&sink), finish.finish_reason, visible)
    }

    #[test]
    fn pp_and_single_card_split_think_and_content_identically() {
        for s in SCRIPTS {
            let expected: Wire = s
                .expected
                .iter()
                .map(|(t, x)| ((*t).to_owned(), (*x).to_owned()))
                .collect();
            let (pp_wire, pp_reason, pp_visible) = run_pp(s);
            let (sc_wire, sc_reason, sc_visible) = run_single_card(s);
            assert_eq!(pp_wire, expected, "{}: PP wire", s.name);
            assert_eq!(sc_wire, expected, "{}: single-card wire", s.name);
            assert_eq!(pp_wire, sc_wire, "{}: PP vs single-card wire", s.name);
            assert_eq!(pp_reason, s.finish_reason, "{}: PP finish_reason", s.name);
            assert_eq!(
                sc_reason, s.finish_reason,
                "{}: single-card finish_reason",
                s.name
            );
            assert_eq!(pp_visible, s.visible, "{}: PP visible text", s.name);
            assert_eq!(
                sc_visible, s.visible,
                "{}: single-card visible text",
                s.name
            );
            // Think tags never reach the client as token text.
            assert!(
                !pp_wire.iter().any(|(_, text)| text.contains("think>")),
                "{}: think tag leaked into the PP wire: {pp_wire:?}",
                s.name
            );
        }
    }

    /// `generate_multi` must reach the wire only through the shared seam.
    #[test]
    fn generate_multi_uses_shared_producer_route() {
        let src = include_str!("qwen.rs");
        let start = src.find("pub fn generate_multi(").expect("generate_multi");
        let end = src.find("pub fn generate_mesh_carrier(").expect("carrier");
        let body = &src[start..end];
        assert_eq!(
            body.matches("pp_classify_committed_token(").count(),
            3,
            "decode, think force-close and budget-alert nudge must each classify through the seam"
        );
        assert!(body.contains("QwenArSemanticProducer::new_with_tool_protocol("));
        assert!(body.contains("semantic.finish("));
        assert!(body.contains("finish.finish_reason"));
        for raw in [
            r#""type":"token""#,
            "EosFilter",
            "FilterAction",
            "length_or_stop",
        ] {
            assert!(
                !body.contains(raw),
                "generate_multi must not hand-roll `{raw}` (shared producer owns it)"
            );
        }
    }
}

/// Which Qwen4 singleton route a prompt is rendered for. The two routes build
/// byte-identical prompts on success; they differ only in how a render or
/// cached-history failure is handled and reported.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Qwen4PromptRoute {
    /// `generate_qwen4_ar`: Jinja render failure is a fail-closed validation
    /// error; a cached-history build failure is an error only under
    /// `reasoning_effort`, else the cold render is used.
    Ar,
    /// Native Qwen4 MTP (`generate_dflash`): Jinja render failure falls back to
    /// the Plain `ChatFrame` unless `reasoning_effort` is set (then validation
    /// error); cached-history failure as for `Ar`.
    Mtp,
}

/// Stage 1 of the canonical Qwen4 singleton prompt: the cold render. Jinja
/// (`render_messages` when tools/history are present, else `render`) encoded to
/// ids, with `started_in_think` taken from the rendered tail; or the Plain
/// `ChatFrame` when Jinja is off / no template. Failure policy follows `route`
/// (see [`Qwen4PromptRoute`]). On the `Ar` route with Jinja off and history the
/// cold ids are empty because stage 2 plans the whole history render itself.
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_qwen4_prompt_cold(
    m: &LoadedModel,
    route: Qwen4PromptRoute,
    system_prompt: Option<&str>,
    prompt: &str,
    assistant_prefix: hipfire_runtime::prompt_frame::AssistantPrefix,
    tools: Option<&[serde_json::Value]>,
    messages_history: Option<&[hipfire_runtime::prompt_frame::Message]>,
    enable_thinking: bool,
    reasoning_effort: Option<&str>,
) -> Result<(Vec<u32>, bool), (String, &'static str)> {
    let mut started_in_think = matches!(
        assistant_prefix,
        hipfire_runtime::prompt_frame::AssistantPrefix::OpenThink
    );
    let tokenizer = m.tokenizer.as_ref().unwrap();
    let cold = if let Some(template) = m.chat_template.as_ref() {
        let frame = hipfire_runtime::prompt_frame::JinjaChatFrame {
            tokenizer,
            template,
            system: system_prompt,
            user: prompt,
            enable_thinking,
            bos_token: None,
            reasoning_strength: None,
            reasoning_effort,
        };
        let rendered = if tools.is_some() || messages_history.is_some() {
            let synthesized: Vec<hipfire_runtime::prompt_frame::Message>;
            let messages = match messages_history {
                Some(messages) => messages,
                None => {
                    let mut value = Vec::new();
                    if let Some(system) = system_prompt {
                        value.push(hipfire_runtime::prompt_frame::Message {
                            role: hipfire_runtime::prompt_frame::Role::System,
                            content: system.to_string(),
                            reasoning_content: None,
                            name: None,
                            rendered_name: None,
                            tool_calls: Vec::new(),
                            tool_call_id: None,
                            tool_plan: String::new(),
                        });
                    }
                    value.push(hipfire_runtime::prompt_frame::Message {
                        role: hipfire_runtime::prompt_frame::Role::User,
                        content: prompt.to_string(),
                        reasoning_content: None,
                        name: None,
                        rendered_name: None,
                        tool_calls: Vec::new(),
                        tool_call_id: None,
                        tool_plan: String::new(),
                    });
                    synthesized = value;
                    &synthesized
                }
            };
            frame.render_messages(messages, tools, None)
        } else {
            frame.render()
        };
        match rendered {
            Ok(rendered) => {
                started_in_think = render_tail_opens_think(&rendered);
                tokenizer.encode(&rendered)
            }
            Err(error) => match route {
                Qwen4PromptRoute::Ar => {
                    return Err((format!("qwen4 Jinja render failed: {error}"), "validation"));
                }
                Qwen4PromptRoute::Mtp => {
                    if reasoning_effort.is_some() {
                        return Err((format!("DFlash jinja render: {error}"), "validation"));
                    }
                    eprintln!("[daemon] jinja render failed ({error}) — falling back to Plain");
                    hipfire_runtime::prompt_frame::ChatFrame {
                        tokenizer,
                        system: system_prompt,
                        user: prompt,
                        assistant_prefix,
                        raw: false,
                    }
                    .build()
                }
            },
        }
    } else if route == Qwen4PromptRoute::Ar && messages_history.is_some() {
        Vec::new()
    } else {
        hipfire_runtime::prompt_frame::ChatFrame {
            tokenizer,
            system: system_prompt,
            user: prompt,
            assistant_prefix,
            raw: false,
        }
        .build()
    };
    Ok((cold, started_in_think))
}

/// Stage 2: the canonical conversation. Without history it is `cold` itself.
/// With history, Jinja splices the emitted assistant token ids
/// (`qwen_jinja_cached_history_tokens`, same machinery + cache for both routes)
/// instead of re-encoding decoded history text, so both Qwen4 modes build
/// byte-identical turn-N prompts; a splice failure is an error only under
/// `reasoning_effort`, else `cold` is kept. Without Jinja, history is planned
/// by `plan_prompt_cache` (cache disabled, empty conversation) and its
/// `rendered` stream is the prompt. Qwen4 never reuses the LCP conversation plan.
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_qwen4_prompt_history(
    m: &mut LoadedModel,
    route: Qwen4PromptRoute,
    system_prompt: Option<&str>,
    prompt: &str,
    assistant_prefix: hipfire_runtime::prompt_frame::AssistantPrefix,
    tools: Option<&[serde_json::Value]>,
    messages_history: Option<&[hipfire_runtime::prompt_frame::Message]>,
    enable_thinking: bool,
    reasoning_effort: Option<&str>,
    cold: Vec<u32>,
) -> Result<Vec<u32>, (String, &'static str)> {
    let Some(hist) = messages_history else {
        return Ok(cold);
    };
    let tokenizer = m.tokenizer.as_ref().unwrap();
    if let Some(template) = m.chat_template.as_ref() {
        let frame = hipfire_runtime::prompt_frame::JinjaChatFrame {
            tokenizer,
            template,
            system: system_prompt,
            user: prompt,
            enable_thinking,
            bos_token: None,
            reasoning_strength: None,
            reasoning_effort,
        };
        let (label, error_prefix, log_name) = match route {
            Qwen4PromptRoute::Ar => ("qwen4-ar", "qwen4 AR qwen-cache jinja build", "qwen4 AR"),
            Qwen4PromptRoute::Mtp => ("dflash", "DFlash qwen-cache jinja build", "DFlash"),
        };
        match qwen_jinja_cached_history_tokens(
            &frame,
            &mut m.asst_turn_cache,
            &cold,
            hist,
            tools,
            // The Qwen3.8 template renders tool calls inline after the content,
            // and every stored turn is the producer's whole body, so tool-call
            // history replays the emitted tokens and stays a strict extension
            // of the committed conversation.
            hipfire_runtime::prompt_frame::ToolTurnSplice::WholeBody,
            label,
            Some(&m.conversation_tokens),
        ) {
            Ok(spliced) => Ok(spliced),
            Err(e) => {
                if reasoning_effort.is_some() {
                    return Err((format!("{error_prefix}: {e}"), "validation"));
                }
                eprintln!(
                    "[qwen-cache] {log_name} jinja cached-history build failed ({e}) — cold render"
                );
                Ok(cold)
            }
        }
    } else {
        Ok(plan_prompt_cache(
            tokenizer,
            &mut m.asst_turn_cache,
            &[],
            system_prompt,
            prompt,
            assistant_prefix,
            qwen_history_tool_render(&m.model_path),
            hist,
            true,
            &[],
            None,
        )
        .rendered)
    }
}

/// Canonical Qwen4 singleton prompt for `generate_qwen4_ar`, native MTP
/// (`generate_dflash`) and the lane batch driver: [`render_qwen4_prompt_cold`]
/// then [`render_qwen4_prompt_history`]. Returns the full prompt ids and
/// `started_in_think`. The error pair is `(message, error_kind)` for
/// `emit_active_attempt_error` (always `"validation"`). An empty prompt is NOT
/// checked here.
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_qwen4_prompt(
    m: &mut LoadedModel,
    route: Qwen4PromptRoute,
    system_prompt: Option<&str>,
    prompt: &str,
    assistant_prefix: hipfire_runtime::prompt_frame::AssistantPrefix,
    tools: Option<&[serde_json::Value]>,
    messages_history: Option<&[hipfire_runtime::prompt_frame::Message]>,
    enable_thinking: bool,
    reasoning_effort: Option<&str>,
) -> Result<(Vec<u32>, bool), (String, &'static str)> {
    let (cold, started_in_think) = render_qwen4_prompt_cold(
        m,
        route,
        system_prompt,
        prompt,
        assistant_prefix,
        tools,
        messages_history,
        enable_thinking,
        reasoning_effort,
    )?;
    let tokens = render_qwen4_prompt_history(
        m,
        route,
        system_prompt,
        prompt,
        assistant_prefix,
        tools,
        messages_history,
        enable_thinking,
        reasoning_effort,
        cold,
    )?;
    Ok((tokens, started_in_think))
}

/// Single-GPU Qwen4 AR producer.
///
/// Qwen4 owns a hybrid GDN/QSA state machine rather than a Qwen3.5
/// `forward_scratch` bundle.  Keep this body behind the existing AR route
/// scheduler and semantic producer: the only architecture-specific operation
/// here is the carrier-owned [`Qwen4Bundle::forward_chunk`]/
/// [`Qwen4Bundle::forward_token`] call.  The prompt is planned by the shared
/// Qwen3.x planner (`plan_from_rendered`) against the bundle's committed
/// lineage and end-of-prompt checkpoint: the prefill continues the live
/// session, restores the checkpoint, or starts cold, and runs only the
/// suffix.
#[allow(clippy::too_many_arguments)]
pub fn generate_qwen4_ar(
    m: &mut LoadedModel,
    gpu: &mut rdna_compute::Gpu,
    stdout: &mut std::io::Stdout,
    id: &str,
    prompt: &str,
    system_prompt: Option<&str>,
    temp: f32,
    top_p: f32,
    top_k: Option<u32>,
    min_p: Option<f32>,
    max_tokens: usize,
    repeat_penalty: f32,
    repeat_window: usize,
    presence_penalty: f32,
    frequency_penalty: f32,
    max_think_tokens: usize,
    assistant_prefix: hipfire_runtime::prompt_frame::AssistantPrefix,
    tools: Option<&[serde_json::Value]>,
    messages_history: Option<&[hipfire_runtime::prompt_frame::Message]>,
    think_mode: ThinkMode,
    stop: &[String],
    min_tokens: usize,
    reasoning_effort: Option<&str>,
    enable_thinking: bool,
    request_seed: u32,
) {
    let route = crate::ar::GenerationRoute::Qwen4Ar;
    let Some((vocab_size, eos_token)) = m
        .state
        .as_deref()
        .and_then(|state| Some((state.vocab_size(), state.eos_ids().first().copied()?)))
    else {
        emit_active_attempt_error(
            stdout,
            Some(id),
            "qwen4 AR dispatch requires a loaded Qwen4 bundle",
            "internal",
            false,
            false,
        );
        return;
    };
    if max_tokens == 0 {
        emit_active_attempt_error(
            stdout,
            Some(id),
            "max_tokens must be > 0",
            "validation",
            false,
            false,
        );
        return;
    }

    // The Qwen4 carrier currently rejects speculative state, so these
    // inputs are intentionally consumed by the common AR contract rather than
    // silently selecting another producer.
    let _ = think_mode;

    let (prompt_tokens, started_in_think) = match render_qwen4_prompt(
        m,
        Qwen4PromptRoute::Ar,
        system_prompt,
        prompt,
        assistant_prefix,
        tools,
        messages_history,
        enable_thinking,
        reasoning_effort,
    ) {
        Ok(rendered) => rendered,
        Err((message, kind)) => {
            emit_active_attempt_error(stdout, Some(id), &message, kind, false, false);
            return;
        }
    };
    if prompt_tokens.is_empty() {
        emit_active_attempt_error(
            stdout,
            Some(id),
            "qwen4 AR prompt rendered to zero tokens",
            "validation",
            false,
            false,
        );
        return;
    }
    // G12: an allowlisted route runs on the engine loop when the model and
    // its devices admit it; a decline (nothing emitted) keeps the loop below.
    if crate::engine::runs_on_engine(route) {
        let protocol = crate::engine::chatml::ChatMl {
            started_in_think,
            tools: tools.is_some(),
            stop,
            min_tokens,
            max_think_tokens,
            eos: &[eos_token],
            skip_eos_commit: false,
        };
        let request = crate::engine::run::Request {
            sampler: hipfire_runtime::sampler::SamplerConfig {
                temperature: temp,
                top_p,
                repeat_penalty,
                repeat_window,
                presence_penalty,
                frequency_penalty,
                blocked_tokens: Vec::new(),
                top_k,
                min_p,
            },
            max_tokens,
            seed: request_seed,
            opened: false,
            context_fit: false,
            spec: None,
            generated_only_penalties: false,
        };
        match crate::engine::run::run(
            m,
            gpu,
            stdout,
            id,
            route,
            &prompt_tokens,
            &protocol,
            request,
        ) {
            crate::engine::run::Outcome::Served => return,
            crate::engine::run::Outcome::Declined(reason) => {
                crate::engine::fell_back(id, crate::engine::Fallback::EngineToLegacy, &reason);
            }
        }
    }
    let max_tokens = crate::common::fit_max_tokens(max_tokens, prompt_tokens.len() + 1, m.max_seq);
    let required = prompt_tokens
        .len()
        .checked_add(max_tokens)
        .and_then(|n| n.checked_add(1));
    if required.is_none_or(|n| n > m.max_seq) {
        emit_active_attempt_error(
            stdout,
            Some(id),
            &format!(
                "qwen4 request exceeds context window: prompt={} + max_tokens={} + trailer=1 > max_seq={}",
                prompt_tokens.len(),
                max_tokens,
                m.max_seq
            ),
            "context_length",
            false,
            false,
        );
        return;
    }

    // One-shot advisory for the session begin inside prefill: the request
    // writes at most the prompt, max_tokens decode rows and one trailer row.
    // (Planning below stays against the canonical render.)
    if let Some(state) = m.state.as_deref_mut() {
        state.session_request_write_limit(
            prompt_tokens
                .len()
                .saturating_add(max_tokens)
                .saturating_add(1),
        );
    }
    // Plan a durable whole-chunk session snapshot against the canonical render.
    // Prefill restores into the live buffers, then runs the remaining suffix.
    let reused = plan_qwen4_session(m, &prompt_tokens, SessionRoute::Ar);
    let reused_is_live = m
        .state
        .as_deref()
        .is_some_and(|s| s.session_plan_is_live(&prompt_tokens, SessionRoute::Ar, reused));
    trace_qwen4_session_plan(
        SessionRoute::Ar,
        &m.conversation_tokens,
        &prompt_tokens,
        reused,
        reused_is_live,
    );
    m.seq_pos = 0;
    m.conversation_tokens.clear();

    // A penalized greedy decode keeps the device argmax: the decode callback
    // first penalizes the logits that argmax reads with the GPU prepass (one
    // table row over the conversation, bit-identical to `sample_cpu`'s
    // penalty stage). `HIPFIRE_QWEN4_PENALTY_PREPASS=0` downloads the row and
    // samples on the host instead.
    let penalty_cfg = hipfire_runtime::sampler::SamplerConfig {
        temperature: temp,
        top_p,
        repeat_penalty,
        repeat_window,
        presence_penalty,
        frequency_penalty,
        blocked_tokens: Vec::new(),
        top_k,
        min_p,
    };
    let decode_penalizes = temp <= 0.0
        && hipfire_runtime::sampler::PenaltyTable::flags_for(&penalty_cfg) != 0
        && hipfire_arch_qwen4::bundle::penalty_prepass_enabled();
    let mut penalty_table = hipfire_runtime::sampler::PenaltyTable::default();

    crate::ar::generate_ar_with_forward(
        m,
        gpu,
        stdout,
        id,
        route,
        &prompt_tokens,
        vocab_size,
        &[eos_token],
        temp,
        top_p,
        top_k,
        min_p,
        max_tokens,
        repeat_penalty,
        repeat_window,
        presence_penalty,
        frequency_penalty,
        max_think_tokens,
        started_in_think,
        stop,
        min_tokens,
        // Same predicate as the native MTP emitter (`Qwen35Emit::from_ctx`
        // enables its tool router on `tools.is_some()`), so both Qwen4 routes
        // classify `<tool_call>` markup identically.
        tools.is_some(),
        reused,
        decode_penalizes,
        false,
        |model, device, tokens, logits| {
            // Prefill is never the retained body: the tape holds ordinary
            // single-token continuation only (docs/REDLINE.md §3). The Qwen4
            // forward declares that boundary itself and owns the whole
            // per-forward retained-body lifecycle (arm, route, close, prepare).
            let (bundle, gpus) = qwen4_bundle_and_mesh(model)
                .ok_or_else(|| "qwen4 AR bundle disappeared before prefill".to_string())?;
            // Pipeline parallelism: the bundle hides the mesh; `LoadedModel`
            // owns the `Gpus` (the daemon `device` is never a model GPU).
            if bundle.pp_mesh_active() {
                let gpus = gpus.ok_or_else(|| {
                    "qwen4 pipeline-parallel model has no Gpus before prefill".to_string()
                })?;
                return bundle
                    .pp_prefill_final(gpus, tokens, reused, logits)
                    .map_err(|error| error.to_string());
            }
            bundle
                .prefill_final(device, tokens, reused, logits)
                .map_err(|error| error.to_string())
        },
        |model, device, token, logits| {
            let penalize = token.is_none() && decode_penalizes;
            if penalize {
                penalty_table.reset(&penalty_cfg);
                penalty_table.push_row(&model.conversation_tokens, &penalty_cfg, vocab_size);
            }
            let (bundle, gpus) = qwen4_bundle_and_mesh(model)
                .ok_or_else(|| "qwen4 AR bundle disappeared during decode".to_string())?;
            if bundle.pp_mesh_active() {
                let gpus = gpus.ok_or_else(|| {
                    "qwen4 pipeline-parallel model has no Gpus during decode".to_string()
                })?;
                if penalize {
                    bundle
                        .pp_apply_penalty_table(gpus, logits, &penalty_table)
                        .map_err(|error| error.to_string())?;
                }
                return bundle
                    .pp_forward_token_or_argmax(gpus, token, logits)
                    .map_err(|error| error.to_string());
            }
            if penalize {
                bundle
                    .apply_penalty_table(device, logits, &penalty_table)
                    .map_err(|error| error.to_string())?;
            }
            bundle
                .forward_token_or_argmax(device, token, logits)
                .map_err(|error| error.to_string())
        },
        commit_session,
    );
}

/// Disjoint borrows of the Qwen4 bundle and the model's PP `Gpus` (`Some` only
/// for a pipeline-parallel load), so a mesh forward can run the bundle against
/// the `Gpus` without a second owner.
pub(crate) fn qwen4_bundle_and_mesh(
    model: &mut LoadedModel,
) -> Option<(
    &mut hipfire_arch_qwen4::bundle::Qwen4Bundle,
    Option<&mut hipfire_runtime::multi_gpu::Gpus>,
)> {
    let bundle = model.state.as_deref_mut().and_then(|state| {
        (state as &mut dyn Any).downcast_mut::<hipfire_arch_qwen4::bundle::Qwen4Bundle>()
    })?;
    Some((bundle, model.pp_gpus.as_mut()))
}

/// Why a Qwen4 speculative request cannot run on the pipeline-parallel mesh
/// (`None` = it can). Only native MTP reaches the mesh (greedy, or sampled
/// with the default Leviathan verify and neutral penalties), on the model's
/// own `Gpus`, without a divergent-render resume; everything else
/// is refused before any state mutation. `naive_sampled`: the drafter runs
/// `HIPFIRE_MTP_SAMPLED_MODE=naive` (process-wide sampler draws);
/// `penalized`: the request carries a non-neutral repeat / presence /
/// frequency penalty (the GPU penalty prepass refuses the mesh).
#[allow(clippy::too_many_arguments)]
fn qwen4_pp_spec_refusal(
    spec_name: &str,
    native_drafter: bool,
    temp: f32,
    naive_sampled: bool,
    penalized: bool,
    has_gpus: bool,
    resumes: bool,
) -> Option<String> {
    if spec_name != "mtp" || !native_drafter {
        return Some(format!(
            "qwen4 topology.pp supports native MTP speculation only; `{spec_name}` is refused"
        ));
    }
    if !temp.is_finite() {
        return Some(format!(
            "qwen4 topology.pp native MTP needs a finite temperature (got {temp})"
        ));
    }
    if temp > 1.0e-6 && naive_sampled {
        return Some(
            "qwen4 topology.pp native MTP does not support HIPFIRE_MTP_SAMPLED_MODE=naive for a \
             sampled request (its draws come from the process-wide AR sampler); use the default \
             leviathan mode"
                .to_string(),
        );
    }
    if penalized {
        return Some(
            "qwen4 topology.pp native MTP does not support repeat/presence/frequency penalties; \
             penalized requests decode AR"
                .to_string(),
        );
    }
    if !has_gpus {
        return Some("qwen4 topology.pp native MTP has no admitted Gpus owner".to_string());
    }
    if resumes {
        return Some(
            "qwen4 topology.pp native MTP does not support a checkpoint resume".to_string(),
        );
    }
    None
}

#[cfg(test)]
mod qwen4_pp_spec_refusal_tests {
    use super::qwen4_pp_spec_refusal;

    #[test]
    fn greedy_native_mtp_with_gpus_is_admitted() {
        assert_eq!(
            qwen4_pp_spec_refusal("mtp", true, 0.0, false, false, true, false),
            None
        );
    }

    #[test]
    fn other_speculators_and_foreign_drafters_are_refused() {
        for name in ["dflash", "dspark", "ngram", ""] {
            assert!(qwen4_pp_spec_refusal(name, true, 0.0, false, false, true, false).is_some());
        }
        assert!(qwen4_pp_spec_refusal("mtp", false, 0.0, false, false, true, false).is_some());
    }

    #[test]
    fn unpenalized_leviathan_sampled_requests_are_admitted() {
        for temp in [0.7, 1.0e-3, 1.0, 2.0] {
            assert_eq!(
                qwen4_pp_spec_refusal("mtp", true, temp, false, false, true, false),
                None,
                "temp {temp}"
            );
        }
    }

    #[test]
    fn non_finite_naive_and_penalized_requests_are_refused() {
        for temp in [f32::NAN, f32::INFINITY] {
            assert!(qwen4_pp_spec_refusal("mtp", true, temp, false, false, true, false).is_some());
        }
        // Naive sampled mode (process-wide sampler draws) stays refused ...
        assert!(qwen4_pp_spec_refusal("mtp", true, 0.7, true, false, true, false).is_some());
        // ... but a greedy request never draws, whatever the mode.
        assert_eq!(
            qwen4_pp_spec_refusal("mtp", true, 0.0, true, false, true, false),
            None
        );
        // Penalties are refused greedy or sampled.
        for temp in [0.0, 0.7] {
            assert!(qwen4_pp_spec_refusal("mtp", true, temp, false, true, true, false).is_some());
        }
    }

    #[test]
    fn missing_gpus_and_resume_are_refused() {
        assert!(qwen4_pp_spec_refusal("mtp", true, 0.0, false, false, false, false).is_some());
        assert!(qwen4_pp_spec_refusal("mtp", true, 0.0, false, false, true, true).is_some());
    }
}

/// The typed native-MTP drafter and the Qwen4 bundle behind the generic
/// speculator/target seams, for the mesh entries (`Gpus` is passed alongside).
fn qwen4_pp_mtp_parts<'a>(
    spec: &'a mut dyn Speculator,
    slot: &'a mut dyn SpecTarget,
) -> Result<
    (
        &'a mut hipfire_arch_qwen4::mtp_spec::Qwen4MtpDrafter,
        &'a mut hipfire_arch_qwen4::bundle::Qwen4Bundle,
    ),
    String,
> {
    let drafter = spec
        .drafter_any_mut()
        .and_then(|any| any.downcast_mut::<hipfire_arch_qwen4::mtp_spec::Qwen4MtpDrafter>())
        .ok_or_else(|| "qwen4 topology.pp speculator is not the native MTP drafter".to_string())?;
    let bundle = slot
        .as_any_mut()
        .downcast_mut::<hipfire_arch_qwen4::bundle::Qwen4Bundle>()
        .ok_or_else(|| "qwen4 topology.pp spec target is not a Qwen4 bundle".to_string())?;
    Ok((drafter, bundle))
}

/// How a spec prefill that did not produce a seed ends the request.
#[derive(Debug, PartialEq, Eq)]
pub enum SpecPrefillTerminal {
    /// The client aborted mid-prefill: a cancel, never a validation error.
    Cancelled,
    /// A real prefill failure: the fail-closed `validation` error (a device out-of-memory one
    /// answers a retryable `overload`, [`crate::common::fail_closed_wire`]).
    Failed(String),
}

/// Split a `Speculator::prefill` result into the seed or the request's terminal.
pub fn classify_spec_prefill(
    outcome: Result<PrefillOutcome, String>,
) -> Result<u32, SpecPrefillTerminal> {
    match outcome {
        Ok(PrefillOutcome::Ready { first_token }) => Ok(first_token),
        Ok(PrefillOutcome::Aborted) => Err(SpecPrefillTerminal::Cancelled),
        Err(e) => Err(SpecPrefillTerminal::Failed(format!("prefill: {e}"))),
    }
}

/// Emit the terminal of a spec prefill that ended without a seed, after the
/// rollback epilogue ran.
pub fn emit_spec_prefill_terminal(
    stdout: &mut impl std::io::Write,
    id: &str,
    terminal: &SpecPrefillTerminal,
    epilogue: &RollbackEpilogue,
) {
    match terminal {
        SpecPrefillTerminal::Cancelled => emit_spec_cancel_after_rollback(stdout, id, 0, epilogue),
        SpecPrefillTerminal::Failed(msg) => {
            emit_fail_closed_error(stdout, Some(id), msg, "validation", false, epilogue)
        }
    }
}

/// Resume-planner view of the speculator's DeltaNet checkpoint ring: only the
/// checkpoints whose stored prefix fingerprint proves they cover exactly
/// `conversation[..position]` (the stream the resident state describes). A
/// checkpoint that cannot prove it is excluded, so a divergence it would have
/// served prefills cold instead of restoring non-reversible state onto a
/// prefix it does not match.
fn attested_spec_checkpoint_positions(
    spec: Option<&dyn Speculator>,
    conversation: &[u32],
) -> Vec<usize> {
    let Some(spec) = spec else {
        return Vec::new();
    };
    let ring = spec.checkpoint_prefix_hashes();
    let attested = speculative::attested_checkpoint_positions(&ring, conversation);
    if attested.len() != ring.len() {
        eprintln!(
            "[qwen-cache resume] {} of {} checkpoint(s) rejected: prefix hash does not attest the conversation (kept {:?})",
            ring.len() - attested.len(),
            ring.len(),
            attested,
        );
    }
    attested
}

/// [`production_fail_closed_rollback_live`] for the spec loop: the mesh form
/// (all-band reset plus the drafter's) on a pipeline-parallel Qwen4 model, the
/// single-GPU form otherwise.
#[allow(clippy::too_many_arguments)]
fn spec_rollback_live(
    seq_pos: &mut usize,
    conversation_tokens: &mut Vec<u32>,
    prefill_checkpoints: &mut Vec<(usize, speculative::DeltaNetSnapshot)>,
    dflash_checkpoints: &mut Vec<(usize, speculative::DeltaNetSnapshot)>,
    asst_turn_cache: &mut AsstTurnCache,
    gpu: &mut rdna_compute::Gpu,
    pp: Option<&mut hipfire_runtime::multi_gpu::Gpus>,
    slot: &mut dyn SpecTarget,
    spec: &mut dyn Speculator,
) -> RollbackEpilogue {
    match pp {
        Some(gpus) => production_fail_closed_rollback_live_pp(
            seq_pos,
            conversation_tokens,
            prefill_checkpoints,
            dflash_checkpoints,
            asst_turn_cache,
            gpus,
            slot,
            spec,
        ),
        None => production_fail_closed_rollback_live(
            seq_pos,
            conversation_tokens,
            prefill_checkpoints,
            dflash_checkpoints,
            asst_turn_cache,
            gpu,
            slot,
            spec,
        ),
    }
}

/// Cancel epilogue of the spec loop at a committed boundary: the pending seed
/// is emitted to the client but not yet fed, so the target KV / DeltaNet state
/// is exactly `prompt_tokens` + the fed part of `emitted` (`position` tokens).
/// [`production_cancel_epilogue_live`] keeps that prefix as the conversation
/// when the cursors attest it; the validated configurations are a resident
/// single-GPU Qwen3.5-class target (`ModelSlot`, no KV compaction) on
/// the MTP or DFlash speculator, and a single-device Qwen4 target with a
/// session cache on a session-resuming speculator, whose kept prefix is then
/// committed like a finished turn ([`qwen4_settle_cancelled_session`]). A
/// pipeline-parallel mesh, every other target and every unattestable cursor
/// keep the full reset ([`spec_rollback_live`]).
#[allow(clippy::too_many_arguments)]
fn spec_cancel_epilogue_live(
    seq_pos: &mut usize,
    conversation_tokens: &mut Vec<u32>,
    prefill_checkpoints: &mut Vec<(usize, speculative::DeltaNetSnapshot)>,
    dflash_checkpoints: &mut Vec<(usize, speculative::DeltaNetSnapshot)>,
    asst_turn_cache: &mut AsstTurnCache,
    gpu: &mut rdna_compute::Gpu,
    pp: Option<&mut hipfire_runtime::multi_gpu::Gpus>,
    slot: &mut dyn SpecTarget,
    spec: &mut dyn Speculator,
    prompt_tokens: &[u32],
    emitted: &[u32],
    position: usize,
    pending_seed: Option<u32>,
) -> RollbackEpilogue {
    if pp.is_some() {
        return spec_rollback_live(
            seq_pos,
            conversation_tokens,
            prefill_checkpoints,
            dflash_checkpoints,
            asst_turn_cache,
            gpu,
            pp,
            slot,
            spec,
        );
    }
    let qwen4_session = spec.session_route().is_some()
        && slot
            .as_any_mut()
            .downcast_mut::<hipfire_arch_qwen4::bundle::Qwen4Bundle>()
            .is_some_and(|bundle| bundle.cancel_keeps_session());
    let eligible = qwen4_session
        || (matches!(spec.name(), "mtp" | "dflash")
            && slot
                .as_any_mut()
                .downcast_mut::<speculative::ModelSlot>()
                .is_some_and(|ms| ms.kv_cache.compact_offset == 0));
    let epilogue = production_cancel_epilogue_live(
        seq_pos,
        conversation_tokens,
        prefill_checkpoints,
        dflash_checkpoints,
        asst_turn_cache,
        gpu,
        slot,
        spec,
        CancelBoundary {
            eligible,
            fed: position,
            stream: spec_cancel_committed_stream(prompt_tokens, emitted, position, pending_seed),
        },
    );
    if qwen4_session {
        if let Some(bundle) = slot
            .as_any_mut()
            .downcast_mut::<hipfire_arch_qwen4::bundle::Qwen4Bundle>()
        {
            qwen4_settle_cancelled_session(bundle, &epilogue, conversation_tokens);
        }
    }
    epilogue
}

/// The session side of a client cancel on a Qwen4 target, after its epilogue.
/// A cancel is not a failure: when the epilogue kept the committed prefix
/// (`conversation` non-empty, device drained), commit it like a finished turn
/// (publish the turn's captures and residents, keep the live state when the
/// owners sit at its end), so the next request continues it or restores the
/// turn's start instead of an older snapshot. After a full reset only the pool
/// snapshots captured at prompt boundaries are published.
fn qwen4_settle_cancelled_session(
    bundle: &mut hipfire_arch_qwen4::bundle::Qwen4Bundle,
    epilogue: &RollbackEpilogue,
    conversation: &[u32],
) {
    if epilogue.rolled_back && !conversation.is_empty() {
        hipfire_runtime::arch_model::ArchModel::session_commit_live(bundle, conversation);
    } else {
        bundle.session_publish_captures();
    }
}

/// [`spec_cancel_keeps_committed_prefix`]'s Qwen4 arm: a single-device Qwen4
/// target with a session cache on a session-resuming speculator.
fn qwen4_cancel_keeps_session(m: &LoadedModel) -> bool {
    m.pp <= 1
        && m.speculator
            .as_ref()
            .is_some_and(|s| s.session_route().is_some())
        && m.qwen4().is_some_and(|b| b.cancel_keeps_session())
}

/// Cancel epilogue at the spec route's terminal commit handshake (the turn
/// finished, the client left before `done`): [`production_cancel_epilogue`]
/// under [`spec_cancel_keeps_committed_prefix`], then the Qwen4 session side
/// ([`qwen4_settle_cancelled_session`]).
fn spec_terminal_cancel_epilogue(
    m: &mut LoadedModel,
    gpu: &mut rdna_compute::Gpu,
) -> RollbackEpilogue {
    let qwen4_session = qwen4_cancel_keeps_session(m);
    let epilogue = production_cancel_epilogue(m, gpu, spec_cancel_keeps_committed_prefix(m));
    if qwen4_session {
        let LoadedModel {
            state,
            conversation_tokens,
            ..
        } = m;
        if let Some(bundle) = state.as_deref_mut().and_then(|s| {
            (s as &mut dyn Any).downcast_mut::<hipfire_arch_qwen4::bundle::Qwen4Bundle>()
        }) {
            qwen4_settle_cancelled_session(bundle, &epilogue, conversation_tokens);
        }
    }
    epilogue
}

/// Whether a client cancel at the terminal commit handshake of the spec route
/// (the turn finished, the client left before `done`) may keep the conversation
/// the turn already baked: the same validated configurations as
/// [`spec_cancel_epilogue_live`] (resident single-GPU Qwen3.5-class bundle on
/// the MTP or DFlash speculator, no KV compaction; single-device Qwen4 with a
/// session cache). Nothing was reverted, so the host record and device cursor
/// agree by construction; [`production_cancel_epilogue`] still checks that
/// they do.
fn spec_cancel_keeps_committed_prefix(m: &LoadedModel) -> bool {
    qwen4_cancel_keeps_session(m)
        || (m.pp <= 1
            && m.kv_adaptive.is_none()
            && m.speculator
                .as_ref()
                .is_some_and(|s| matches!(s.name(), "mtp" | "dflash"))
            && m.qwen35().is_some_and(|b| b.kv_cache.compact_offset == 0))
}

/// Run the stopping-window repair and feed the terminal pending seed the last
/// speculative request deferred ([`LoadedModel::spec_deferred_seed`]): the
/// restore-and-replay forward and the one-token forced advance its epilogue
/// would have run, in that order, at the same positions, so target and drafter
/// end exactly where an immediate repair and flush leave them. No-op without a
/// deferred seed. Every consumer of the live state other than a cold prefill
/// calls this first.
///
/// Returns whether the live state survived. A failed repair or advance takes
/// the fail-closed reset (target, drafter and host record back to position 0),
/// and this returns `false`: a caller that already planned to reuse the live
/// state must replan a cold prefill ([`SpecPrefillPlan::unless_live_state_lost`])
/// rather than prefill a suffix onto the reset state.
pub fn settle_deferred_spec_seed(m: &mut LoadedModel, gpu: &mut rdna_compute::Gpu) -> bool {
    let Some(seed) = m.spec_deferred_seed.take() else {
        return true;
    };
    if let Err(e) = feed_deferred_spec_seed(m, gpu, &seed) {
        eprintln!(
            "[spec-deferred-seed] feeding token {} at position {} (window repair {}) failed: {e}; resetting the conversation",
            seed.token,
            seed.position,
            seed.repair.is_some()
        );
        let _ = production_fail_closed_rollback(m, gpu, None, None);
        return false;
    }
    true
}

/// The prefill a speculative request plans against the live state: the tokens
/// to prefill from `start`, whether that reuses the live state, how many
/// prompt tokens it reuses, and the checkpoint it resumes from.
#[derive(Debug, PartialEq, Eq)]
struct SpecPrefillPlan {
    tokens: Vec<u32>,
    start: usize,
    cache_hit: bool,
    cached_tokens: usize,
    resume_from: Option<usize>,
}

impl SpecPrefillPlan {
    /// This plan when the live state it was planned against survived the
    /// deferred-seed settle; otherwise a cold prefill of the whole prompt.
    fn unless_live_state_lost(self, live_state_survived: bool, prompt_tokens: &[u32]) -> Self {
        if live_state_survived {
            return self;
        }
        Self {
            tokens: prompt_tokens.to_vec(),
            start: 0,
            cache_hit: false,
            cached_tokens: 0,
            resume_from: None,
        }
    }
}

fn feed_deferred_spec_seed(
    m: &mut LoadedModel,
    gpu: &mut rdna_compute::Gpu,
    seed: &hipfire_loader::DeferredSpecSeed,
) -> Result<(), String> {
    if m.seq_pos != seed.position + 1 {
        return Err(format!(
            "the host position {} does not follow the seed",
            m.seq_pos
        ));
    }
    let carrier = hipfire_loader::carrier_for(m.arch_id)
        .ok_or_else(|| format!("no carrier for arch_id {}", m.arch_id))?;
    let mut guard = carrier.spec_target_guard(&mut m.state)?;
    let spec = m
        .speculator
        .as_mut()
        .ok_or("the speculator is no longer loaded")?;
    let slot = guard.slot()?;
    // The stopping window first: the seed is the last consumed token, pending
    // on the repaired state.
    if let Some(repair) = &seed.repair {
        if !spec.repair_terminal_prefix(
            gpu,
            slot,
            repair.window_start,
            repair.window_seed,
            &repair.consumed,
        )? {
            return Err("the speculator could not repair the stopping window".into());
        }
    }
    let never = || false;
    if spec.on_forced_advance(gpu, slot, &[seed.token], seed.position, &never)? {
        return Ok(());
    }
    slot.spec_advance(gpu, &[seed.token], seed.position, false, &never, None)
        .map(|_| ())
}

/// Drop a deferred terminal seed unfed, ahead of anything that discards the
/// target and drafter state the seed would have extended: a cold prefill, or
/// the daemon's `reset`, `unload` and `load`. The host record is cleared with
/// it (as the cold prefill itself does), so no later plan can reuse a state
/// that lacks the seed even if this request stops before its prefill.
pub fn drop_deferred_spec_seed(m: &mut LoadedModel) {
    if m.spec_deferred_seed.take().is_some() {
        m.seq_pos = 0;
        m.conversation_tokens.clear();
    }
}

/// `Speculator::prefill` of the spec loop, on the mesh for a pipeline-parallel
/// Qwen4 model. The mesh form mirrors `MtpSpeculator::prefill`: a cache hit
/// fills the suffix from `prefill_start`, a miss fills the whole prompt.
#[allow(clippy::too_many_arguments)]
pub(crate) fn spec_prefill(
    pp: Option<&mut hipfire_runtime::multi_gpu::Gpus>,
    gpu: &mut rdna_compute::Gpu,
    spec: &mut dyn Speculator,
    slot: &mut dyn SpecTarget,
    session_route: Option<SessionRoute>,
    prompt_tokens: &[u32],
    prefill_tokens: &[u32],
    prefill_start: usize,
    cache_hit: bool,
    resume_from: Option<usize>,
    abort: &dyn Fn() -> bool,
) -> Result<PrefillOutcome, String> {
    let Some(gpus) = pp else {
        // A target-only (`Ar`) session route: the drafter does not begin the
        // session itself (an `Mtp` drafter does, in its prefill), so the
        // target's begin restores the planned prefix (or cold-starts) and
        // arms the snapshot boundaries the prefill publishes; the speculator
        // then continues the target in place rather than resetting it
        // (which would drop the turn).
        if session_route == Some(SessionRoute::Ar) {
            let start = if cache_hit { prefill_start } else { 0 };
            if !slot.session_begin(gpu, prompt_tokens, start, SessionRoute::Ar)? {
                return Err(
                    "speculative target declares session reuse but keeps no session".into(),
                );
            }
            return spec.prefill(
                gpu,
                slot,
                prompt_tokens,
                &prompt_tokens[start..],
                start,
                true,
                None,
                abort,
            );
        }
        return spec.prefill(
            gpu,
            slot,
            prompt_tokens,
            prefill_tokens,
            prefill_start,
            cache_hit,
            resume_from,
            abort,
        );
    };
    let (drafter, bundle) = qwen4_pp_mtp_parts(spec, slot)?;
    let (fill_tokens, start_pos): (&[u32], usize) = if cache_hit {
        (prefill_tokens, prefill_start)
    } else {
        (prompt_tokens, 0)
    };
    drafter.pp_mtp_prefill(
        gpus,
        bundle,
        prompt_tokens,
        fill_tokens,
        start_pos,
        cache_hit,
        abort,
    )
}

/// `Speculator::step` of the spec loop, on the mesh for a pipeline-parallel
/// Qwen4 model. The mesh form mirrors `MtpSpeculator::step`: the draft budget
/// is `min(proposal_capacity, max_emit - 1)`, the target's EOS bounds the
/// window and the window lowers through the same `window_to_spec_step`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn spec_step(
    pp: Option<&mut hipfire_runtime::multi_gpu::Gpus>,
    gpu: &mut rdna_compute::Gpu,
    spec: &mut dyn Speculator,
    slot: &mut dyn SpecTarget,
    position: usize,
    seed: u32,
    emitted: &[u32],
    grammar: Option<&mut dyn hipfire_runtime::spec::SpecGrammar>,
    temp: f32,
    max_emit: usize,
) -> Result<hipfire_runtime::spec::SpecStep, String> {
    let Some(gpus) = pp else {
        return spec.step(gpu, slot, position, seed, emitted, grammar, temp, max_emit);
    };
    if max_emit == 0 {
        return Err("MtpSpeculator: max_emit=0 (no remaining output budget)".to_string());
    }
    let eos = slot.eos_token();
    let (drafter, bundle) = qwen4_pp_mtp_parts(spec, slot)?;
    let k = max_emit
        .saturating_sub(1)
        .min(hipfire_runtime::spec::MtpDrafter::proposal_capacity(
            &*drafter,
        ));
    let window = drafter.pp_mtp_step(gpus, bundle, position, seed, emitted, k, eos)?;
    Ok(hipfire_arch_qwen4::mtp_spec::window_to_spec_step(window)?.cap_emit(max_emit))
}

/// `Speculator::on_forced_advance` of the spec loop, on the mesh for a
/// pipeline-parallel Qwen4 model. The mesh drafter always advances the target
/// itself: `Ok(false)` would send the caller to the single-card
/// `spec_advance`, which a mesh bundle cannot run, so it is an error here.
pub(crate) fn spec_forced_advance(
    pp: Option<&mut hipfire_runtime::multi_gpu::Gpus>,
    gpu: &mut rdna_compute::Gpu,
    spec: &mut dyn Speculator,
    slot: &mut dyn SpecTarget,
    tokens: &[u32],
    start_pos: usize,
    abort: &dyn Fn() -> bool,
) -> Result<bool, String> {
    let Some(gpus) = pp else {
        return spec.on_forced_advance(gpu, slot, tokens, start_pos, abort);
    };
    let (drafter, bundle) = qwen4_pp_mtp_parts(spec, slot)?;
    match drafter.pp_mtp_forced_advance(gpus, bundle, tokens, start_pos, abort)? {
        true => Ok(true),
        false => Err(
            "qwen4 topology.pp native MTP forced advance was not handled by the drafter"
                .to_string(),
        ),
    }
}

/// `Speculator::repair_terminal_prefix` of the spec loop, on the mesh for a
/// pipeline-parallel Qwen4 model (`Ok(false)` leaves the caller on its reset
/// or realign path).
pub(crate) fn spec_repair_terminal_prefix(
    pp: Option<&mut hipfire_runtime::multi_gpu::Gpus>,
    gpu: &mut rdna_compute::Gpu,
    spec: &mut dyn Speculator,
    slot: &mut dyn SpecTarget,
    window_start: usize,
    window_seed: u32,
    consumed: &[u32],
) -> Result<bool, String> {
    let Some(gpus) = pp else {
        return spec.repair_terminal_prefix(gpu, slot, window_start, window_seed, consumed);
    };
    let (drafter, bundle) = qwen4_pp_mtp_parts(spec, slot)?;
    drafter.pp_mtp_repair_terminal_prefix(gpus, bundle, window_start, window_seed, consumed)
}

/// The target reset plus the drafter's realign reset the spec loop runs after
/// an unrepaired terminal (`after_terminal`) or before a prefix-realign
/// replay; the first failure's message, if any. On the mesh both are the
/// all-band reset (a Qwen4 target's terminal reset is its ordinary reset).
pub(crate) fn spec_reset_for_realign(
    pp: Option<&mut hipfire_runtime::multi_gpu::Gpus>,
    gpu: &mut rdna_compute::Gpu,
    spec: &mut dyn Speculator,
    slot: &mut dyn SpecTarget,
    after_terminal: bool,
) -> Option<String> {
    let label = if after_terminal {
        "reset_after_unrepaired_terminal"
    } else {
        "reset_recurrent"
    };
    let Some(gpus) = pp else {
        let target = if after_terminal {
            slot.reset_after_unrepaired_terminal(gpu)
        } else {
            slot.reset_recurrent(gpu)
        };
        return target.err().map(|e| format!("{label}: {e}")).or_else(|| {
            spec.reset_for_realign(gpu)
                .err()
                .map(|e| format!("spec.reset_for_realign: {e}"))
        });
    };
    let (drafter, bundle) = match qwen4_pp_mtp_parts(spec, slot) {
        Ok(parts) => parts,
        Err(error) => return Some(error),
    };
    bundle
        .pp_reset(gpus)
        .err()
        .map(|e| format!("{label}: {e}"))
        .or_else(|| {
            drafter
                .pp_mtp_reset_for_realign(gpus, bundle)
                .err()
                .map(|e| format!("spec.reset_for_realign: {e}"))
        })
}

#[cfg(test)]
mod qwen4_session_target_tests {
    use super::{qwen4_session_target, Qwen4SessionTarget};

    #[test]
    fn single_and_ep_use_the_root_entry() {
        assert_eq!(qwen4_session_target(false, false), Qwen4SessionTarget::Root);
        assert_eq!(qwen4_session_target(false, true), Qwen4SessionTarget::Root);
    }

    #[test]
    fn an_active_mesh_reaches_the_mesh_entry_with_gpus() {
        assert_eq!(qwen4_session_target(true, true), Qwen4SessionTarget::Mesh);
    }

    #[test]
    fn an_active_mesh_without_gpus_never_acts_on_the_root_alone() {
        assert_eq!(
            qwen4_session_target(true, false),
            Qwen4SessionTarget::Unreachable
        );
    }
}

#[cfg(test)]
pub(crate) mod plan_spec_session_tests {
    use super::plan_spec_session;
    use hipfire_runtime::arch_model::ArchModel;
    use hipfire_runtime::llama::KvCache;
    use hipfire_runtime::session_cache::SessionRoute;
    use hipfire_runtime::spec::{PrefillOutcome, SpecGrammar, SpecStep, SpecTarget, Speculator};
    use rdna_compute::Gpu;

    /// `Ar` reuse points at 4096 and 8192 plus a live hit at 10000; `Mtp`
    /// keeps only the 4096 snapshot.
    pub(crate) struct Model {
        pub(crate) spec_reuse: bool,
    }

    impl ArchModel for Model {
        fn dim(&self) -> usize {
            8
        }
        fn n_layers(&self) -> usize {
            1
        }
        fn vocab_size(&self) -> usize {
            8
        }
        fn arch_key(&self) -> &'static str {
            "mock"
        }
        fn kv_cache_mut(&mut self) -> Option<&mut KvCache> {
            None
        }
        fn session_plan_capped(&self, prompt: &[u32], route: SessionRoute, cap: usize) -> usize {
            let top = cap.min(prompt.len() - 1);
            let points: &[usize] = match route {
                SessionRoute::Ar => &[10000, 8192, 4096],
                SessionRoute::Mtp => &[4096],
            };
            points.iter().copied().find(|&p| p <= top).unwrap_or(0)
        }
        fn spec_session_reuse(&self) -> bool {
            self.spec_reuse
        }
        fn free_gpu(self: Box<Self>, _gpu: &mut Gpu) {}
    }

    /// Resumes on `route` only with at least `window` rows left to prefill.
    struct Spec {
        route: Option<SessionRoute>,
        window: usize,
    }

    impl Speculator for Spec {
        fn prefill(
            &mut self,
            _: &mut Gpu,
            _: &mut dyn SpecTarget,
            _: &[u32],
            _: &[u32],
            _: usize,
            _: bool,
            _: Option<usize>,
            _: &dyn Fn() -> bool,
        ) -> Result<PrefillOutcome, String> {
            unreachable!()
        }
        fn step(
            &mut self,
            _: &mut Gpu,
            _: &mut dyn SpecTarget,
            _: usize,
            _: u32,
            _: &[u32],
            _: Option<&mut dyn SpecGrammar>,
            _: f32,
            _: usize,
        ) -> Result<SpecStep, String> {
            unreachable!()
        }
        fn reset(&mut self, _: &mut Gpu) -> Result<(), String> {
            unreachable!()
        }
        fn block_size(&self) -> usize {
            4
        }
        fn ctx_capacity(&self) -> usize {
            1 << 20
        }
        fn can_resume_at(&self, prompt: &[u32], start: usize) -> bool {
            prompt.len() - start >= self.window
        }
        fn session_route(&self) -> Option<SessionRoute> {
            self.route
        }
        fn free(self: Box<Self>, _: &mut Gpu) {}
    }

    #[test]
    fn a_speculative_request_plans_the_deepest_resumable_reuse_point() {
        let prompt = vec![0u32; 11_000];
        let model = Model { spec_reuse: true };
        let spec = |window| Spec {
            route: Some(SessionRoute::Ar),
            window,
        };
        // Top hit resumable: kept.
        assert_eq!(
            plan_spec_session(&model, &spec(0), &prompt),
            Some((SessionRoute::Ar, 10000))
        );
        // Top hit leaves fewer rows than a draft window: the next lower one.
        assert_eq!(
            plan_spec_session(&model, &spec(2048), &prompt),
            Some((SessionRoute::Ar, 8192))
        );
        // Nothing resumable: cold.
        assert_eq!(
            plan_spec_session(&model, &spec(20_000), &prompt),
            Some((SessionRoute::Ar, 0))
        );
        // The speculator's own route is the one planned.
        let mtp = Spec {
            route: Some(SessionRoute::Mtp),
            window: 0,
        };
        assert_eq!(
            plan_spec_session(&model, &mtp, &prompt),
            Some((SessionRoute::Mtp, 4096))
        );
    }

    #[test]
    fn no_session_plan_without_both_opt_ins() {
        let prompt = vec![0u32; 11_000];
        let ar = Spec {
            route: Some(SessionRoute::Ar),
            window: 0,
        };
        let none = Spec {
            route: None,
            window: 0,
        };
        assert_eq!(
            plan_spec_session(&Model { spec_reuse: false }, &ar, &prompt),
            None
        );
        assert_eq!(
            plan_spec_session(&Model { spec_reuse: true }, &none, &prompt),
            None
        );
    }
}

#[cfg(test)]
mod qwen_ep_sample_tests {
    use super::{qwen_ep_sample, EpSampling};
    use hipfire_runtime::sampler::{sample_cpu, SamplerConfig};

    fn greedy(repeat_penalty: f32, presence_penalty: f32, frequency_penalty: f32) -> EpSampling {
        EpSampling {
            request_seed: 1,
            temp: 0.0,
            top_p: 1.0,
            top_k: None,
            min_p: None,
            repeat_penalty,
            repeat_window: 128,
            presence_penalty,
            frequency_penalty,
        }
    }

    /// Greedy + penalty over the same history picks the token the single-GPU
    /// host producer (`sample_cpu`) picks, for every penalty kind.
    #[test]
    fn greedy_penalized_sample_matches_sample_cpu() {
        let history = [3u32, 3, 3, 7, 9, 3, 7];
        let base: Vec<f32> = (0..16)
            .map(|i| match i {
                3 => 5.0,
                7 => 4.6,
                9 => 4.4,
                _ => (i as f32) * 0.1,
            })
            .collect();
        for (rp, pp, fp) in [
            (1.0, 0.0, 0.0),
            (1.3, 0.0, 0.0),
            (1.0, 1.5, 0.0),
            (1.0, 0.0, 0.4),
            (1.1, 1.5, 0.2),
        ] {
            let sampling = greedy(rp, pp, fp);
            let cfg = SamplerConfig {
                temperature: 0.0,
                top_p: 1.0,
                repeat_penalty: rp,
                repeat_window: 128,
                presence_penalty: pp,
                frequency_penalty: fp,
                blocked_tokens: Vec::new(),
                top_k: None,
                min_p: None,
            };
            let mut a = base.clone();
            let mut b = base.clone();
            assert_eq!(
                qwen_ep_sample(&mut a, &history, &sampling),
                sample_cpu(&mut b, &history, &cfg),
                "rp={rp} pp={pp} fp={fp}"
            );
            assert_eq!(a, b, "penalized logits differ for rp={rp} pp={pp} fp={fp}");
        }
    }

    /// The penalty window is the single-GPU one: `repeat_window` of at least 1,
    /// bounded by the 2048-token repeat buffer.
    #[test]
    fn policy_window_matches_the_single_gpu_repeat_buffer_bound() {
        for (asked, effective) in [
            (0usize, 1usize),
            (1, 1),
            (128, 128),
            (2048, 2048),
            (5000, 2048),
        ] {
            let mut sampling = greedy(1.0, 1.5, 0.0);
            sampling.repeat_window = asked;
            assert_eq!(sampling.policy().repeat_window, effective, "asked {asked}");
        }
    }

    /// The penalty is not a no-op: a presence penalty flips the argmax off a
    /// token seen in the window.
    #[test]
    fn presence_penalty_moves_the_argmax() {
        let mut logits = vec![0.0f32; 8];
        logits[2] = 1.0;
        logits[5] = 0.5;
        assert_eq!(
            qwen_ep_sample(&mut logits.clone(), &[2], &greedy(1.0, 0.0, 0.0)),
            2
        );
        assert_eq!(qwen_ep_sample(&mut logits, &[2], &greedy(1.0, 1.0, 0.0)), 5);
    }
}

#[cfg(test)]
mod legacy_asst_turn_store_tests {
    use super::{legacy_asst_turn_action, TurnCacheAction};
    use hipfire_engine::turn_cache::apply_turn_cache_action;
    use std::collections::HashMap;

    fn action(hit_length: bool, open_think: bool, started: bool, body: &str) -> TurnCacheAction {
        legacy_asst_turn_action(hit_length, open_think, started, body, &[])
    }

    /// Publish through the production seam; returns the stored key.
    fn store(
        cache: &mut HashMap<u64, Vec<u32>>,
        a: &TurnCacheAction,
        seq: Vec<u32>,
    ) -> Option<u64> {
        apply_turn_cache_action(|fp, s| drop(cache.insert(fp, s)), a, seq)
    }

    #[test]
    fn same_visible_text_with_different_think_bodies_never_splices() {
        let mut cache = HashMap::new();
        let x = action(
            false,
            false,
            false,
            "<think>\nsecret is apple\n</think>\n\nOK",
        );
        let y = action(
            false,
            false,
            false,
            "<think>\nsecret is pear\n</think>\n\nOK",
        );
        assert!(store(&mut cache, &x, vec![1, 2]).is_none());
        assert!(store(&mut cache, &y, vec![3, 4]).is_none());
        // Body that started inside think (prompt ended with `<think>\n`).
        let z = action(false, false, true, "secret is plum\n</think>\n\nOK");
        assert!(store(&mut cache, &z, vec![5]).is_none());
        assert!(
            cache.is_empty(),
            "a think body must not be reachable by visible text"
        );
    }

    #[test]
    fn think_on_turn_cannot_be_spliced_after_a_think_off_primer() {
        let mut cache = HashMap::new();
        let on = action(false, false, false, "<think>\n17*3 is 51\n</think>\n\n51");
        assert!(store(&mut cache, &on, vec![9]).is_none());
        // Turn 2 (thinking off) looks up "51": nothing to prepend its primer to.
        let fp = hipfire_engine::turn_cache::asst_turn_fingerprint("51", &[]);
        assert!(!cache.contains_key(&fp));
    }

    #[test]
    fn thinking_off_stop_stores_under_the_visible_text() {
        let mut cache = HashMap::new();
        let a = action(false, false, false, "Hello there.<|im_end|>");
        assert!(a.store);
        assert_eq!(a.fingerprint_text, "Hello there.");
        let fp = store(&mut cache, &a, vec![7, 8]).expect("clean stop stores");
        assert_eq!(cache[&fp], vec![7, 8]);
        // A client echoing the visible text hits the same key.
        assert_eq!(
            fp,
            hipfire_engine::turn_cache::asst_turn_fingerprint("Hello there.", &[])
        );
    }

    #[test]
    fn length_and_open_think_skip() {
        assert!(!action(true, false, false, "Hello").store);
        assert!(!action(false, true, false, "Hello").store);
        assert!(!action(false, true, false, "<think>\nstill thinking").store);
    }

    #[test]
    fn ar_routing_splits_reasoning_from_content() {
        use hipfire_runtime::eos_filter::{EosFilter, EosFilterConfig};
        let mut out = Vec::new();
        let mut filter = EosFilter::new(EosFilterConfig::default());
        let mut think = hipfire_runtime::emit_text::ThinkOutputRouter::new(false);
        for piece in ["<think>", "\nplan", "\n</think>", "\n\nAnswer"] {
            crate::vision::vl_route_decode_text(
                &mut out,
                "r",
                &mut filter,
                &mut think,
                piece.as_bytes(),
            );
        }
        crate::vision::vl_finish_think_routing(&mut out, "r", &mut filter, &mut think);
        let (mut reasoning, mut content) = (String::new(), String::new());
        for line in String::from_utf8(out).unwrap().lines() {
            let v: serde_json::Value = serde_json::from_str(line).unwrap();
            let t = v["text"].as_str().unwrap();
            match v["type"].as_str().unwrap() {
                "reasoning" => reasoning.push_str(t),
                "token" => content.push_str(t),
                other => panic!("unexpected event {other}"),
            }
        }
        assert!(reasoning.contains("plan") && !reasoning.contains("Answer"));
        assert_eq!(content.trim(), "Answer");
        assert!(!think.in_think());
    }
}

#[cfg(test)]
mod spec_prefill_plan_tests {
    use super::SpecPrefillPlan;

    fn hit_plan() -> SpecPrefillPlan {
        SpecPrefillPlan {
            tokens: vec![40, 41],
            start: 3,
            cache_hit: true,
            cached_tokens: 3,
            resume_from: Some(2),
        }
    }

    #[test]
    fn a_surviving_live_state_keeps_the_hit_plan() {
        let prompt = [10, 11, 12, 40, 41];
        assert_eq!(hit_plan().unless_live_state_lost(true, &prompt), hit_plan());
    }

    /// An injected settle failure (the deferred-seed feed hitting a pool
    /// out-of-memory) resets the live state: the hit request must prefill the
    /// whole prompt cold, exactly as a cache miss would.
    #[test]
    fn a_failed_seed_settle_turns_a_hit_into_a_cold_prefill() {
        let prompt = [10, 11, 12, 40, 41];
        let miss = SpecPrefillPlan {
            tokens: prompt.to_vec(),
            start: 0,
            cache_hit: false,
            cached_tokens: 0,
            resume_from: None,
        };
        assert_eq!(hit_plan().unless_live_state_lost(false, &prompt), miss);
    }
}

#[cfg(test)]
mod spec_context_fit_order_tests {
    /// #1225: `generate_dflash` fits an omitted max_tokens and decides
    /// refusal / spec / AR on the final prompt (spliced cached history), the
    /// same prompt `generate_spec`'s hard guard checks. Fitting on the cold
    /// render let a cache-hit turn whose spliced history renders longer pass
    /// the entry and then be refused by `generate_spec`.
    #[test]
    fn generate_dflash_fits_the_context_on_the_final_prompt() {
        let src = include_str!("qwen.rs");
        let start = src
            .find("pub fn generate_dflash(")
            .expect("generate_dflash");
        let end = src.find("pub fn generate_spec(").expect("generate_spec");
        let body = &src[start..end];
        let final_prompt = body
            .find("let prompt_tokens: Vec<u32> = match &cache_plan {")
            .expect("final prompt");
        for check in [
            "crate::common::fit_max_tokens(",
            "crate::common::context_length_refusal(",
            "if !spec_ctx_request_fits(",
        ] {
            assert_eq!(body.matches(check).count(), 1, "one `{check}` call");
            assert!(
                body.find(check).unwrap() > final_prompt,
                "`{check}` must run on the final prompt"
            );
        }
    }
}
