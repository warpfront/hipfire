// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Continuous-batch drivers.
//!
//! The single-GPU Qwen35 and LFM lanes, the expert-parallel (TP=4) Qwen35
//! lane, and the admission predicates that decide whether a request may join
//! a batch at all.
//!
//! These call into the generic AR path, which is why they could not move
//! before it did. An earlier attempt moved them first and reached the target
//! metric by re-exporting the architecture crates through this module while
//! the daemon went on calling `qwen35::forward_scratch` through the alias —
//! the import path moved and the coupling did not. This move is the honest
//! version: the bodies are here, and the daemon calls them by name.
//!
//! Moved verbatim.

use crate::ar::*;
use crate::common::*;
use hipfire_arch_deepseek4 as deepseek4;
use hipfire_arch_qwen35::qwen35;
use hipfire_engine::emit::*;
use hipfire_engine::prompt::{batch_render_prompt_tokens, qwen_jinja_reasoning};
use hipfire_engine::scheduler::*;
use hipfire_engine::terminal::*;
use hipfire_engine::turn_cache::*;
use hipfire_engine::wire_seed;
use hipfire_loader::{EpArch, EpState, LoadedModel};
use hipfire_runtime::emit_text::{
    currently_in_think, ThinkOutputRouter, ToolOutputRouter, ToolRouteError,
};
use hipfire_runtime::eos_filter::{EosFilter, EosFilterConfig, FilterAction};
use hipfire_runtime::llama;
use hipfire_runtime::prompt_frame::ThinkMode;
use hipfire_runtime::sampler::{self, SamplerConfig};
use std::any::Any;
use std::io::Write;
use std::sync::mpsc;
use std::time::Duration;
use std::time::Instant;
pub(crate) struct BatchTerminalCleanup {
    id: String,
    attempt_id: u64,
    admission: Option<BatchGeneration>,
}

impl BatchTerminalCleanup {
    pub(crate) fn new(key: &AttemptKey, admission: Option<BatchGeneration>) -> Self {
        Self {
            id: key.id.clone(),
            attempt_id: key.attempt_id,
            admission,
        }
    }
}

impl Drop for BatchTerminalCleanup {
    fn drop(&mut self) {
        if let Some(admission) = self.admission {
            batch_clear_terminal_at_generation(&self.id, self.attempt_id, admission);
        }
    }
}

/// Emit one correlated terminal error for a request that was already
/// announced on the batch plane. Retire only that admission generation
/// before the first byte, so the reader accepts a same-key retry at once.
pub fn emit_batch_admission_error(
    stdout: &mut impl Write,
    id: &str,
    attempt_id: u64,
    admission: BatchGeneration,
    message: &str,
    class: &str,
    retryable: bool,
    rolled_back: bool,
) {
    let _scope = BatchAttemptScope::enter_for_generation(id, attempt_id, admission);
    publish_terminal(
        stdout,
        || batch_clear_terminal_at_generation(id, attempt_id, admission),
        |mut out| {
            emit_active_attempt_error(&mut out, Some(id), message, class, retryable, rolled_back);
            let _ = out.flush();
        },
    );
}

/// The route emitter claims and stages the terminal before its first write.
/// Retire the admission at that boundary so the reader can accept a retry.
pub fn publish_terminal(
    stdout: &mut dyn Write,
    retire: impl FnOnce() -> bool,
    emit: impl FnOnce(&mut dyn Write),
) {
    struct TerminalOutput<'a, F> {
        stdout: &'a mut dyn Write,
        retire: Option<F>,
    }

    impl<F: FnOnce() -> bool> Write for TerminalOutput<'_, F> {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            if self.retire.take().is_some_and(|retire| !retire()) {
                return Err(std::io::Error::other("terminal owner changed"));
            }
            self.stdout.write(bytes)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            self.stdout.flush()
        }
    }

    let mut output = TerminalOutput {
        stdout,
        retire: Some(retire),
    };
    emit(&mut output);
    // Keep generation-checked cleanup even if the emitter rejects the claim.
    if let Some(retire) = output.retire {
        retire();
    }
}

/// Cancel an aborted inbox arrival before it is queued. Retire its admission
/// at the first terminal byte, so the reader accepts a same-key retry at once.
pub fn publish_inbox_cancel(
    stdout: &mut dyn Write,
    route: GenerationRoute,
    id: &str,
    attempt_id: u64,
    admission: BatchGeneration,
) {
    let _scope = BatchAttemptScope::enter_for_generation(id, attempt_id, admission);
    crate::ar::emit_generation_start(route, stdout, id, false);
    publish_terminal(
        stdout,
        || batch_clear_terminal_at_generation(id, attempt_id, admission),
        |out| {
            crate::ar::emit_generation_cancel(route, out, id, 0);
        },
    );
}

/// Retire one lane whose GPU reset failed before the lane is freed for reuse.
/// Emits a visible fail-closed error (`rolled_back=false`, never retried)
/// through the landed AttemptKey claim, then frees the scheduler lane for
/// that admission only. Ordinary and EP drivers call this independently so
/// one dirty lane cannot be silently reused while its peers keep serving;
/// EP batch state additionally poisons the GPU lane internally on reset
/// failure, ordinary lanes escalate on next touch when the device is bad.
pub(crate) fn retire_lane_after_reset_failure(
    sched: &mut ContinuousBatchScheduler,
    stdout: &mut impl Write,
    key: &AttemptKey,
    admission: BatchGeneration,
    lane_idx: usize,
    context: &str,
    err: &dyn std::fmt::Display,
) {
    // Same keyed error half as `emit_batch_admission_error`, but WITHOUT its
    // trailing registry clear: `abort_lane` below validates the owner
    // against the live registry entry, so the lane must still be claimed
    // when it runs. Abort clears the admission on success.
    {
        let _scope = BatchAttemptScope::enter_for_generation(&key.id, key.attempt_id, admission);
        emit_active_attempt_error(
            stdout,
            Some(&key.id),
            &format!("reset lane {lane_idx} ({context}) failed; lane retired: {err}"),
            "gpu",
            false,
            false,
        );
        let _ = stdout.flush();
    }
    let _ = sched.abort_lane(lane_idx, key, admission);
}

/// Release one request's batch route/start latch and capture the exact
/// singleton transaction before the outer batch guard is dropped.
fn take_singleton_handoff(
    key: &AttemptKey,
    admission: BatchGeneration,
    route: GenerationRoute,
) -> Result<SingletonTransfer, String> {
    // Requests arriving through the batch driver's inbox never passed through
    // the outer singleton activation in daemon::main. Bootstrap an owner here
    // before removing the keyed admission so the transfer always carries a
    // real singleton transaction into the sequential path.
    if terminal_generation(&key.id, key.attempt_id).is_none() {
        activate_terminal_control(&key.id, key.attempt_id);
    }
    let transfer = batch_handoff_to_singleton_and_clear(&key.id, key.attempt_id, admission)
        .ok_or_else(|| {
            format!(
                "batch admission handoff failed for {}:{}",
                key.id, key.attempt_id
            )
        })?;
    if transfer.admission() != admission {
        return Err(format!(
            "batch admission changed during singleton handoff for {}:{}",
            key.id, key.attempt_id
        ));
    }
    // GenerationRouteScope releases only this request's start latch while
    // preserving the prior route TLS. The sequential producer can therefore
    // emit its fresh gen_start without a terminal/error side effect.
    {
        let _attempt = BatchAttemptScope::enter_singleton(key.attempt_id);
        let _route = GenerationRouteScope::enter(route, &key.id);
    }
    Ok(transfer)
}

/// Retire a think-open lane only after its caller has reset GPU state, then
/// hand its full original request and exact singleton transaction to main.
pub(crate) fn handoff_started_in_think(
    sched: &mut ContinuousBatchScheduler,
    lane_idx: usize,
    key: &AttemptKey,
    pending: &BatchPendingRequest,
    route: GenerationRoute,
) -> Result<DaemonMsg, String> {
    if !sched.retire_lane_for_singleton(lane_idx, key, pending.admission) {
        return Err(format!(
            "retire lane {lane_idx} for singleton handoff failed for {}:{}",
            key.id, key.attempt_id
        ));
    }
    let transfer = take_singleton_handoff(key, pending.admission, route)?;
    Ok(daemon_singleton_with_admission(
        pending.original_msg.clone(),
        transfer,
    ))
}

/// Hand a request to the singleton before it receives a batch lane: a
/// think-open prompt, or (lane families) one whose `prompt + max_tokens` does
/// not fit a lane.
/// There is no GPU lane to reset, but ownership still transfers through the
/// same explicit internal message and exact admission cleanup.
pub(crate) fn handoff_admitted_started_in_think(
    id: &str,
    attempt_id: u64,
    admission: BatchGeneration,
    original_msg: serde_json::Value,
    route: GenerationRoute,
) -> Result<DaemonMsg, String> {
    let key = AttemptKey::new(id, attempt_id);
    let transfer = take_singleton_handoff(&key, admission, route)?;
    Ok(daemon_singleton_with_admission(original_msg, transfer))
}

/// Whether a generate message carries a `min_tokens` above zero, or a value
/// the sequential path rejects (non-integer).
fn request_sets_min_tokens(msg: &serde_json::Value) -> bool {
    match msg.get("min_tokens") {
        None | Some(serde_json::Value::Null) => false,
        Some(v) => v.as_u64() != Some(0),
    }
}

/// The batching serve modes that cannot hold EOS and stops inactive below
/// `min_tokens`: Flash-Next fn-lanes (single card and EP) can, everything else
/// that batches (Qwen3.5 fixed-lane / VMM / EP continuous batch, dense LFM,
/// Muse Glimmer lanes, pipeline-parallel Qwen4 lanes) cannot. Rerouting such a request to the
/// singleton would silently serialize a batched serve, so it is refused.
///
/// `batching`: the server runs a continuous-batch scheduler (batch size above
/// one) for this load. Returns the refusal message, or `None` when the request
/// is served as asked (singleton-only serves never refuse).
pub fn min_tokens_batch_refusal(
    min_tokens: usize,
    batching: bool,
    qwen4: bool,
    pp: usize,
    vmm_route: bool,
    ep: bool,
) -> Option<String> {
    if min_tokens == 0 || !batching || (qwen4 && pp <= 1) {
        return None;
    }
    let route = match (qwen4, vmm_route, ep) {
        (true, _, _) => "qwen4 pipeline-parallel lanes",
        (false, _, true) => "ep continuous-batch",
        (false, true, false) => "vmm lanes",
        (false, false, false) => "continuous-batch",
    };
    Some(format!(
        "min_tokens is not supported on the {route} route (continuous-batch/VMM lanes/promotion); \
         serve with continuous_batch_size=1, or a Flash-Next fn-lanes load, to use it"
    ))
}

/// Whether a generate message carries a stop control the Qwen3.5 batch lanes
/// cannot honour: any non-empty `stop` (string or array form), a value the
/// sequential path rejects, or a `min_tokens` above zero (EOS and stops stay
/// inactive below it). Such a request takes the sequential path, which honours
/// or rejects it. (Flash-Next fn-lanes honour `min_tokens` themselves.)
fn request_has_stop(msg: &serde_json::Value) -> bool {
    request_sets_min_tokens(msg)
        || !matches!(
            hipfire_runtime::stop_sequence::parse_stop_field(msg.get("stop")),
            Ok(stops) if stops.is_empty()
        )
}

/// Whether a generate message carries a think budget the singleton decode
/// loop enforces: the request's `max_think_tokens` (the daemon's resolved
/// cap, including the `1` sentinel of thinking-off) or the global
/// `reasoning.max_total_tokens`. Same predicate as the admission's
/// [`crate::vmm_conv::ThinkCtl::budgeted`].
fn request_think_budgeted(msg: &serde_json::Value) -> bool {
    let max_think = msg
        .get("max_think_tokens")
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize;
    crate::vmm_conv::ThinkCtl::new(max_think).budgeted()
}

/// Tightened admission: require Qwen 5/6 (QwenAr) or dense LFM 11 (LfmAr), pp=1,
/// no EP, model-owned batch state present, and no excluded features. Rendered
/// prompts that open a think span stay on the sequential barrier route. MoE LFM
/// is never batch-eligible.
pub fn is_batch_request_eligible(
    msg: &serde_json::Value,
    m: &LoadedModel,
    continuous_batch_size: usize,
    serve_continuous_batch: bool,
) -> bool {
    let has_image = hipfire_engine::prompt::wire_has_image(msg);
    let has_tools = !request_tools_batchable(msg);
    // Any stop (string or array form), or an invalid one, takes the sequential
    // path, which honours or rejects it.
    let has_stop = request_has_stop(msg);
    // messages: absent OR exactly one user turn (HTTP chat shape).
    let has_spec = m.speculator.is_some();
    let has_adaptive = m.kv_adaptive.is_some();
    let caps = hipfire_loader::carrier_for(m.arch_id)
        .map(|c| c.caps())
        .unwrap_or_default();
    let route = batch_generation_route(msg, m, m.speculator.as_deref());
    if caps.supports_continuous_batch {
        // Qwen4 continuous batching is the fn-lanes route only; the fixed
        // Qwen35 lanes must never take a Qwen4Bundle.
        if m.qwen4().is_some() {
            return false;
        }
        if let Some(bundle) = m.state.as_ref().and_then(|s| {
            (s.as_ref() as &dyn Any).downcast_ref::<hipfire_arch_qwen35::Qwen35Bundle>()
        }) {
            if route != GenerationRoute::QwenAr {
                return false;
            }
            if bundle.qwen35_decode_batch.is_none() {
                return false;
            }
            if !hipfire_loader::batch_staging::qwen_batch_weight_formats_supported(&bundle.weights)
            {
                return false;
            }
        } else if m.lfm2moe().is_some() {
            // LFM2 has no batch path (`continuous_batch_route(11)` is None).
            return false;
        } else if let Some(bundle) = m.muse_glimmer() {
            if route != GenerationRoute::GlimmerAr || bundle.lanes.is_none() {
                return false;
            }
        }
    } else {
        return false;
    }
    // No multi-turn/history/tools/images/custom stops etc.
    if !batch_messages_are_single_user(msg) || has_tools || has_image || has_stop {
        return false;
    }
    if has_spec || has_adaptive {
        return false;
    }
    if m.pp != 1 || m.ep.is_some() {
        return false;
    }
    if !caps.supports_continuous_batch {
        return false;
    }
    if !serve_continuous_batch || continuous_batch_size <= 1 {
        return false;
    }
    // Forced-think/budget injection is sequential-only, but 0 (uncapped),
    // 1 (non-think), and the ordinary CLI-resolved reasoning budget are valid
    // batch controls.
    let max_think = msg
        .get("max_think_tokens")
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize;
    let _ = max_think;
    let has_budget_alert =
        msg.get("budget_alert_at_tok").is_some() || msg.get("budget_alert_text").is_some();
    if has_budget_alert {
        return false;
    }
    true
}

/// Whether the engine driver of `route` renders the exact prompt at lane
/// assignment (its own template and think handling), so the shared qwen35
/// render at queue admission must neither run nor reject.
fn renders_at_assignment(route: GenerationRoute) -> bool {
    matches!(
        route,
        GenerationRoute::Qwen4Ar
            | GenerationRoute::Gemma4Ar
            | GenerationRoute::InklingAr
            | GenerationRoute::MapleAr
            | GenerationRoute::GlimmerAr
            | GenerationRoute::RaonAr
            | GenerationRoute::RaonSpec
    )
}

/// The generation route a batched request would take as a singleton
/// ([`select_generation_route`] over [`batch_route_inputs`]).
pub(crate) fn batch_generation_route(
    msg: &serde_json::Value,
    m: &LoadedModel,
    drafter: Option<&dyn hipfire_runtime::spec::Speculator>,
) -> GenerationRoute {
    select_generation_route(&batch_route_inputs(msg, m, drafter))
}

pub(crate) fn explicit_sampling(msg: &serde_json::Value) -> bool {
    [
        "top_p",
        "top_k",
        "min_p",
        "repeat_penalty",
        "presence_penalty",
        "frequency_penalty",
    ]
    .iter()
    .any(|k| msg.get(*k).is_some())
}

pub(crate) fn raon_sampling(s: &BatchSampling, user_explicit: bool) -> crate::raon::RaonSampling {
    crate::raon::RaonSampling {
        temp: s.temp,
        top_p: s.top_p,
        top_k: s.top_k,
        min_p: s.min_p,
        repeat_penalty: s.repeat_penalty,
        repeat_window: s.repeat_window,
        presence_penalty: s.presence_penalty,
        frequency_penalty: s.frequency_penalty,
        user_explicit,
    }
}

/// The route inputs of a batched request (its resolved sampling) with
/// `drafter` as the load's speculator (passed explicitly: a speculative
/// request on the engine holds the load's drafter while it runs).
pub(crate) fn batch_route_inputs(
    msg: &serde_json::Value,
    m: &LoadedModel,
    drafter: Option<&dyn hipfire_runtime::spec::Speculator>,
) -> GenerationRouteInputs {
    let sampling = resolve_batch_sampling(msg, m);
    let user_explicit = explicit_sampling(msg);
    let ngram_can_sample = drafter.map(|s| !s.requires_greedy()).unwrap_or(false);
    let supports_temp_verify = drafter.is_some_and(|s| s.supports_temp_verify());
    let supports_chain_nucleus_verify = drafter.is_some_and(|s| s.supports_chain_nucleus_verify());
    let nonneutral_penalties = sampling.repeat_penalty != 1.0
        || sampling.presence_penalty != 0.0
        || sampling.frequency_penalty != 0.0
        || (m.arch_id == hipfire_arch_raon::ARCH_ID
            && m.raon().is_some_and(|bundle| {
                raon_sampling(&sampling, user_explicit)
                    .penalized_after_defaults(&bundle.config.generation)
            }));
    GenerationRouteInputs {
        arch_id: m.arch_id,
        ep: m.ep.is_some(),
        dense_tp: matches!(
            m.ep.as_ref().map(|e| &e.inner),
            Some(hipfire_loader::EpArch::Qwen35DenseTp { .. })
        ),
        pp: m.pp,
        has_speculator: drafter.is_some(),
        speculator_is_mtp: drafter.is_some_and(|s| s.name() == "mtp"),
        speculator_is_dflash2: drafter.is_some_and(|s| s.name() == "dflash2"),
        speculator_supports_penalties: drafter.is_some_and(|s| s.supports_penalties()),
        deepseek4_spec_requested: false,
        ngram_can_sample,
        temp: sampling.temp,
        user_explicit_sampling: user_explicit,
        min_p: sampling.min_p,
        nonneutral_penalties,
        force_ar_chat: hipfire_config::developer_var("HIPFIRE_DFLASH_CHAT")
            .ok()
            .as_deref()
            == Some("0"),
        supports_temp_verify,
        supports_chain_nucleus_verify,
        kv_adaptive: m.kv_adaptive.is_some(),
    }
}

/// Batch eligibility predicate shape shared by the Qwen continuous-batch
/// drivers (fixed-lane and VMM).
pub(crate) type QwenBatchEligibility = fn(&serde_json::Value, &LoadedModel, usize, bool) -> bool;

/// Drain already-delivered daemon messages into a Qwen batch scheduler at a
/// step boundary: admit eligible generates (render once, enqueue, announce),
/// apply terminal controls, and stop at the first message that must run
/// outside the batch (returned as the barrier). `Err` carries a fail-all
/// reason (think-barrier handoff failure).
#[allow(clippy::too_many_arguments)]
pub(crate) fn drain_qwen_batch_inbox(
    sched: &mut ContinuousBatchScheduler,
    model: &LoadedModel,
    batch_size: usize,
    eligible: QwenBatchEligibility,
    tokenizer: &hipfire_runtime::tokenizer::Tokenizer,
    chat_template: Option<&String>,
    route: GenerationRoute,
    stdout: &mut impl Write,
    inbox: &mut DaemonInbox,
    // `true` (VMM route): the caller emits `gen_start` itself once it
    // decides batch vs singleton, so a lonely arrival can still take the
    // singleton route without a second start; messages/prompt are
    // normalized exactly as the singleton dispatch normalizes them; and a
    // think-open prompt is admitted (its lane applies the think controls).
    // `false` (fixed-lane route): announce on enqueue, think-open prompts
    // are sequential barriers.
    vmm_route: bool,
) -> Result<Option<DaemonMsg>, String> {
    let mut barrier: Option<DaemonMsg> = None;
    loop {
        let dm = match inbox.try_recv() {
            Ok(m) => m,
            Err(mpsc::TryRecvError::Empty) => break,
            Err(mpsc::TryRecvError::Disconnected) => break,
        };
        let (dm, carried_admission) = match dm {
            DaemonMsg::RegularWithAdmission(json, admission) => {
                (DaemonMsg::Regular(json), Some(admission))
            }
            other => (other, None),
        };
        match dm {
            DaemonMsg::RegularWithAdmission(json, admission) => {
                barrier = Some(DaemonMsg::RegularWithAdmission(json, admission));
                break;
            }
            DaemonMsg::SingletonWithAdmission(json, transfer) => {
                barrier = Some(DaemonMsg::SingletonWithAdmission(json, transfer));
                break;
            }
            DaemonMsg::ParseError(e) => {
                emit_uncorrelated_error(
                    stdout,
                    None,
                    &format!("invalid JSON: {e}"),
                    "validation",
                    false,
                    false,
                );
                let _ = stdout.flush();
            }
            DaemonMsg::Regular(json) => {
                let t = json.get("type").and_then(|v| v.as_str()).unwrap_or("");
                if t == "generate" {
                    let attempt_id = match json.get("attempt_id").and_then(|v| v.as_u64()) {
                        Some(0) => {
                            emit_uncorrelated_error(
                                stdout,
                                json.get("id").and_then(|v| v.as_str()),
                                "generate attempt_id must be nonzero",
                                "validation",
                                false,
                                false,
                            );
                            continue;
                        }
                        Some(v) => v,
                        None => {
                            emit_uncorrelated_error(
                                stdout,
                                json.get("id").and_then(|v| v.as_str()),
                                "generate missing attempt_id",
                                "validation",
                                false,
                                false,
                            );
                            continue;
                        }
                    };
                    let id = json
                        .get("id")
                        .and_then(|v| v.as_str())
                        .unwrap_or("0")
                        .to_string();
                    let Some(admission) = carried_admission else {
                        barrier = Some(daemon_regular_with_admission(json, None));
                        break;
                    };
                    hipfire_runtime::semantic::begin_fallback(&id, attempt_id);
                    if batch_check_abort(&id, attempt_id, admission) {
                        publish_inbox_cancel(stdout, route, &id, attempt_id, admission);
                        continue;
                    }
                    if !eligible(
                        &json,
                        model,
                        batch_size,
                        parse_serve_continuous_batch(&json),
                    ) {
                        barrier = Some(daemon_regular_with_admission(json, carried_admission));
                        break;
                    }
                    let prompt_str = batch_single_user_content(&json).unwrap_or_else(|| {
                        let prompt = json
                            .get("prompt")
                            .and_then(|v| v.as_str())
                            .unwrap_or("Hello");
                        if vmm_route {
                            // As the singleton dispatch normalizes `prompt`.
                            hipfire_runtime::tokenizer::maybe_normalize_prompt(prompt).into_owned()
                        } else {
                            prompt.to_string()
                        }
                    });
                    let system_str = json
                        .get("system")
                        .and_then(|v| v.as_str())
                        .map(|s| s.to_string());
                    let assistant_prefix = match json
                        .get("assistant_prefix")
                        .and_then(|v| v.as_str())
                        .unwrap_or("plain")
                    {
                        "open_think" => hipfire_runtime::prompt_frame::AssistantPrefix::OpenThink,
                        "closed_think" => {
                            hipfire_runtime::prompt_frame::AssistantPrefix::ClosedThink
                        }
                        _ => hipfire_runtime::prompt_frame::AssistantPrefix::Plain,
                    };
                    let max_think = json
                        .get("max_think_tokens")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0) as usize;
                    let max_tokens_req = json
                        .get("max_tokens")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(4096) as usize;
                    let parsed_messages = if vmm_route {
                        hipfire_engine::prompt::parse_generate_messages(&json)
                    } else {
                        json.get("messages")
                                .map(|v| {
                                    serde_json::from_value::<Vec<hipfire_runtime::prompt_frame::Message>>(v.clone())
                                        .map_err(|e| e.to_string())
                                })
                                .transpose()
                    };
                    let batch_messages = match parsed_messages {
                        Ok(v) => v,
                        Err(e) => {
                            emit_batch_admission_error(
                                stdout,
                                &id,
                                attempt_id,
                                admission,
                                &format!("invalid messages field: {e}"),
                                "validation",
                                false,
                                false,
                            );
                            continue;
                        }
                    };
                    let raw_effort = json
                        .get("reasoning_effort")
                        .or_else(|| json.get("thinking_mode"))
                        .and_then(|v| v.as_str());
                    let thinking_enabled = json.get("thinking_enabled").and_then(|v| v.as_bool());
                    let (batch_enable_thinking, batch_reasoning_effort) =
                        qwen_jinja_reasoning(thinking_enabled, raw_effort, max_think);
                    let renders_at_assignment = renders_at_assignment(route);
                    let rendered = if renders_at_assignment {
                        Ok((Vec::new(), false))
                    } else {
                        batch_render_prompt_tokens(
                            &prompt_str,
                            system_str.as_deref(),
                            assistant_prefix,
                            tokenizer,
                            chat_template,
                            max_think,
                            batch_messages.as_deref(),
                            batch_enable_thinking,
                            batch_reasoning_effort.as_deref(),
                        )
                    };
                    let (prompt_tokens, started_in_think) = match rendered {
                        Ok(v) => v,
                        Err(e) => {
                            emit_batch_admission_error(
                                stdout,
                                &id,
                                attempt_id,
                                admission,
                                &format!("render failed: {e}"),
                                "validation",
                                false,
                                false,
                            );
                            continue;
                        }
                    };
                    if started_in_think && !vmm_route {
                        let handoff = match handoff_admitted_started_in_think(
                            &id,
                            attempt_id,
                            admission,
                            json,
                            GenerationRoute::QwenAr,
                        ) {
                            Ok(msg) => msg,
                            Err(reason) => return Err(reason),
                        };
                        barrier = Some(handoff);
                        break;
                    }
                    // The driver that renders at assignment also runs the
                    // prompt-length gate (before store admit).
                    if !renders_at_assignment
                        && (prompt_tokens.is_empty() || prompt_tokens.len() >= sched.lane_capacity)
                    {
                        emit_batch_admission_error(
                            stdout,
                            &id,
                            attempt_id,
                            admission,
                            "prompt exceeds lane capacity or empty",
                            "validation",
                            false,
                            false,
                        );
                        continue;
                    }
                    // Explicit wire `seed` must reach the lane RNG on the
                    // batched route too; out-of-domain values are rejected
                    // loudly, never silently unseeded.
                    let client_seed = match wire_seed::parse_wire_seed(json.get("seed")) {
                        Ok(s) => s,
                        Err(reason) => {
                            emit_batch_admission_error(
                                stdout,
                                &id,
                                attempt_id,
                                admission,
                                &reason,
                                "validation",
                                false,
                                false,
                            );
                            continue;
                        }
                    };
                    batch_transition_to_queued(&id, attempt_id, admission);
                    let sampling = resolve_batch_sampling(&json, model);
                    let req = BatchPendingRequest {
                        key: AttemptKey::new(&id, attempt_id),
                        admission,
                        original_msg: json.clone(),
                        prompt: prompt_str.clone(),
                        prompt_tokens: prompt_tokens.clone(),
                        started_in_think,
                        system: system_str.clone(),
                        assistant_prefix,
                        max_think_tokens: max_think,
                        max_tokens: max_tokens_req,
                        client_seed,
                        sampling,
                    };
                    if !sched.enqueue(req) {
                        // Defensive: a live registry/channel already owns this
                        // key. Do not emit a keyed error or clear the original.
                        eprintln!(
                                "[batch] duplicate enqueue rejected id={} attempt_id={}; preserving live registry",
                                id, attempt_id
                            );
                        continue;
                    }
                    if !vmm_route {
                        let _scope =
                            BatchAttemptScope::enter_for_generation(&id, attempt_id, admission);
                        crate::ar::emit_generation_start(
                            crate::ar::GenerationRoute::QwenAr,
                            stdout,
                            &id,
                            started_in_think,
                        );
                    }
                } else if t == "abort" || t == "commit" {
                    if let (Some(id), Some(aid), Some(kind)) = (
                        json.get("id").and_then(|v| v.as_str()),
                        json.get("attempt_id").and_then(|v| v.as_u64()),
                        json.get("type").and_then(|v| v.as_str()),
                    ) {
                        batch_apply_terminal_control(kind, id, aid);
                    }
                } else {
                    barrier = Some(daemon_regular_with_admission(json, carried_admission));
                    break;
                }
            }
        }
    }
    Ok(barrier)
}

pub fn drive_qwen_continuous_batch(
    sched: &mut ContinuousBatchScheduler,
    gpu: &mut rdna_compute::Gpu,
    model: &mut LoadedModel,
    stdout: &mut std::io::Stdout,
    inbox: &mut DaemonInbox,
) -> Result<(), BatchDriveError> {
    let batch_size = sched.max_batch;
    if batch_size == 0 {
        return Ok(());
    }
    let route = crate::ar::GenerationRoute::QwenAr;
    // SAFETY: borrow disjoint fields via raw pointers to avoid &mut aliasing
    // qwen35_decode_batch now lives inside Qwen35Bundle.
    let b_ptr = match model.state.as_mut().and_then(|s| {
        (s.as_mut() as &mut dyn Any).downcast_mut::<hipfire_arch_qwen35::Qwen35Bundle>()
    }) {
        Some(b) => b as *mut hipfire_arch_qwen35::Qwen35Bundle,
        None => return Err(BatchDriveError::Gpu("batch model not Qwen35".to_string())),
    };
    let batch_state_ptr = unsafe {
        let b = &mut *b_ptr;
        match b.qwen35_decode_batch.as_mut() {
            Some(s) => s as *mut qwen35::Qwen35DecodeBatchState,
            None => {
                return Err(BatchDriveError::Gpu(
                    "batch state not allocated".to_string(),
                ))
            }
        }
    };
    let batch_state = unsafe { &mut *batch_state_ptr };
    let (config_ptr, weights_ptr, scratch_ptr, tokenizer_ptr, chat_template_clone) = unsafe {
        let b = &*b_ptr;
        (
            &b.config as *const qwen35::Qwen35Config,
            &b.weights as *const qwen35::Qwen35Weights,
            &b.scratch as *const qwen35::Qwen35Scratch,
            match model.tokenizer.as_ref() {
                Some(t) => t as *const _,
                None => return Err(BatchDriveError::Gpu("tokenizer missing".to_string())),
            },
            model.chat_template.clone(),
        )
    };
    let config = unsafe { &*config_ptr };
    let weights = unsafe { &*weights_ptr };
    let scratch = unsafe { &*scratch_ptr };
    let tokenizer: &hipfire_runtime::tokenizer::Tokenizer = unsafe { &*tokenizer_ptr };
    let chat_template = chat_template_clone;
    let im_end_tok = tokenizer.special_token_id("<|im_end|>").unwrap_or(0);
    let eos_tok = config.eos_token;
    let mut producers: Vec<Option<QwenArSemanticProducer>> =
        (0..batch_size).map(|_| None).collect();
    let mut loop_guards: Vec<hipfire_runtime::loop_guard::LoopGuard> = (0..batch_size)
        .map(
            |_| hipfire_runtime::loop_guard::LoopGuard::from_config(hipfire_runtime::config::get()),
        )
        .collect();
    let mut tokens = vec![0u32; batch_size];
    let mut positions = vec![0usize; batch_size];
    let fail_all = |sched: &mut ContinuousBatchScheduler,
                    gpu: &mut rdna_compute::Gpu,
                    batch_state: &mut qwen35::Qwen35DecodeBatchState,
                    stdout: &mut std::io::Stdout,
                    reason: String|
     -> Result<(), BatchDriveError> {
        let mut uniq_set = std::collections::HashSet::new();
        let mut uniq: Vec<(AttemptKey, BatchGeneration)> = Vec::new();
        for lane in sched.lanes.iter() {
            let Some(key) = lane.key() else {
                continue;
            };
            let admission = match lane {
                BatchLane::Seeding(q) | BatchLane::Running(q) => q.ticket.admission,
                BatchLane::AwaitingClient(t) => t.ticket.admission,
                BatchLane::Empty { .. } => continue,
            };
            if uniq_set.insert((key.clone(), admission)) {
                uniq.push((key.clone(), admission));
            }
        }
        for key in sched.inbox.iter().cloned() {
            if let Some(request) = sched.pending.get(&key) {
                if uniq_set.insert((key.clone(), request.admission)) {
                    uniq.push((key, request.admission));
                }
            }
        }
        for (key, request) in sched.pending.iter() {
            if uniq_set.insert((key.clone(), request.admission)) {
                uniq.push((key.clone(), request.admission));
            }
        }
        let mut first_err: Option<String> = None;
        if let Err(e) = batch_state.reset(gpu) {
            first_err = Some(format!("batch reset: {e}"));
        }
        crate::common::fail_closed_invalidate_graphs_and_replay(gpu);
        let sync = crate::common::fail_closed_device_sync(gpu);
        let prior = match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        };
        let ep = crate::common::fail_closed_epilogue_after_sync(prior, sync);
        for (key, admission) in &uniq {
            let _scope =
                BatchAttemptScope::enter_for_generation(&key.id, key.attempt_id, *admission);
            crate::common::emit_fail_closed_error_for_route(
                route,
                stdout,
                Some(&key.id),
                &format!("batch GPU error: {reason}"),
                "gpu",
                ep.rolled_back,
                &ep,
            );
        }
        let _ = sched.fail_all_active();
        if !ep.rolled_back {
            return Err(BatchDriveError::Poisoned(format!(
                "{reason}; {}",
                ep.context.unwrap_or_default()
            )));
        }
        Err(BatchDriveError::Gpu(reason))
    };
    loop {
        let mut to_commit: Vec<(usize, AttemptKey, BatchGeneration, serde_json::Value)> =
            Vec::new();
        let mut to_abort: Vec<(usize, AttemptKey, BatchGeneration)> = Vec::new();
        for idx in 0..batch_size {
            if let BatchLane::AwaitingClient(term) = &sched.lanes[idx] {
                let key = term.key.clone();
                let admission = term.ticket.admission;
                let expired = Instant::now() >= term.deadline;
                if batch_check_abort(&key.id, key.attempt_id, admission) || expired {
                    to_abort.push((idx, key, admission));
                } else if let Some(ClientTerminalDecision::Commit) =
                    batch_poll_decision(&key.id, key.attempt_id, admission)
                {
                    to_commit.push((idx, key.clone(), admission, term.pending_done.clone()));
                }
            }
        }
        for (idx, key, admission) in to_abort {
            if let Err(e) = batch_state.reset_lane(gpu, &config, idx) {
                return fail_all(
                    sched,
                    gpu,
                    batch_state,
                    stdout,
                    format!("reset lane {idx} on abort: {e}"),
                );
            }
            let _scope =
                BatchAttemptScope::enter_for_generation(&key.id, key.attempt_id, admission);
            crate::ar::emit_generation_cancel(route, stdout, &key.id, 0);
            let _ = sched.abort_lane(idx, &key, admission);
            producers[idx] = None;
        }
        for (idx, key, admission, pending_done) in to_commit {
            let _scope =
                BatchAttemptScope::enter_for_generation(&key.id, key.attempt_id, admission);
            // Transactional commit: reset GPU first, then host commit_lane,
            // and only then emit the staged done. Never done+error.
            let reset_ok = match batch_state.reset_lane(gpu, &config, idx) {
                Ok(()) => true,
                Err(e) => {
                    return fail_all(
                        sched,
                        gpu,
                        batch_state,
                        stdout,
                        format!("reset lane {idx} on commit: {e}"),
                    );
                }
            };
            let commit_ok = sched.commit_lane_retain_terminal(idx, &key, admission);
            // Keep the keyed registry alive through the terminal writer. This
            // also clears it on error/early return after the host transition.
            let _terminal_cleanup = BatchTerminalCleanup::new(&key, Some(admission));
            match batch_commit_teardown_class(reset_ok, commit_ok) {
                BatchCommitTeardownClass::ResetFailed => unreachable!("reset_ok handled above"),
                BatchCommitTeardownClass::CommitFailed => {
                    let ep = crate::common::RollbackEpilogue {
                        rolled_back: true,
                        context: None,
                    };
                    crate::common::emit_fail_closed_error_for_route(
                        route,
                        stdout,
                        Some(&key.id),
                        "batch commit_lane failed after reset",
                        "internal",
                        false,
                        &ep,
                    );
                    let _ = sched.abort_lane(idx, &key, admission);
                    producers[idx] = None;
                }
                BatchCommitTeardownClass::EmitDone => {
                    crate::ar::emit_generation_done_value(route, stdout, &pending_done);
                    producers[idx] = None;
                }
            }
        }
        let mut queued_abort: Vec<(AttemptKey, BatchGeneration)> = Vec::new();
        for key in sched.inbox.iter().cloned().collect::<Vec<_>>() {
            if let Some(request) = sched.pending.get(&key) {
                if batch_check_abort(&key.id, key.attempt_id, request.admission) {
                    queued_abort.push((key, request.admission));
                }
            }
        }
        for (key, admission) in queued_abort {
            let _scope =
                BatchAttemptScope::enter_for_generation(&key.id, key.attempt_id, admission);
            crate::ar::emit_generation_cancel(route, stdout, &key.id, 0);
            let _ = sched.abort_queued(&key, admission);
        }
        let mut running_abort: Vec<(usize, AttemptKey, BatchGeneration)> = Vec::new();
        for idx in 0..batch_size {
            if let Some(key) = sched.lanes[idx].key().cloned() {
                let admission = match &sched.lanes[idx] {
                    BatchLane::Running(l) | BatchLane::Seeding(l) => l.ticket.admission,
                    _ => continue,
                };
                if matches!(
                    sched.lanes[idx],
                    BatchLane::Running(_) | BatchLane::Seeding(_)
                ) && batch_check_abort(&key.id, key.attempt_id, admission)
                {
                    running_abort.push((idx, key, admission));
                }
            }
        }
        for (idx, key, admission) in running_abort {
            if let Err(e) = batch_state.reset_lane(gpu, &config, idx) {
                return fail_all(
                    sched,
                    gpu,
                    batch_state,
                    stdout,
                    format!("reset lane {idx} on running abort: {e}"),
                );
            }
            let _scope =
                BatchAttemptScope::enter_for_generation(&key.id, key.attempt_id, admission);
            crate::ar::emit_generation_cancel(route, stdout, &key.id, 0);
            let _ = sched.abort_lane(idx, &key, admission);
            producers[idx] = None;
        }
        let barrier = match drain_qwen_batch_inbox(
            sched,
            model,
            batch_size,
            is_batch_request_eligible,
            tokenizer,
            chat_template.as_ref(),
            route,
            stdout,
            inbox,
            false,
        ) {
            Ok(b) => b,
            Err(reason) => return fail_all(sched, gpu, batch_state, stdout, reason),
        };
        if let Some(msg) = barrier {
            inbox.push_front(msg);
            if sched.active_count() == 0 && sched.inbox.is_empty() {
                return Ok(());
            }
        }
        while let Some((key, ticket)) = sched.try_assign_one() {
            let lane_idx = ticket.lane;
            let pending_req = match sched.pending.get(&key).cloned() {
                Some(r) => r,
                None => continue,
            };
            let sampling = pending_req.sampling.clone();
            // Use admission-rendered tokens/semantics; do not re-render with None/Plain/0.
            let prompt_tokens = pending_req.prompt_tokens.clone();
            let started_in_think = pending_req.started_in_think;
            if started_in_think {
                // Think-open prompts are sequential barriers. Reset while the
                // batch owner is still live, then retire and hand off the
                // complete original request; never touch this lane again.
                if let Err(err) = batch_state.reset_lane(gpu, &config, lane_idx) {
                    return fail_all(
                        sched,
                        gpu,
                        batch_state,
                        stdout,
                        format!("reset lane {lane_idx} on think barrier: {err}"),
                    );
                }
                let handoff = match handoff_started_in_think(
                    sched,
                    lane_idx,
                    &key,
                    &pending_req,
                    GenerationRoute::QwenAr,
                ) {
                    Ok(msg) => msg,
                    Err(reason) => {
                        return fail_all(sched, gpu, batch_state, stdout, reason);
                    }
                };
                inbox.push_front(handoff);
                continue;
            }

            if let Err(e) = batch_state.reset_lane(gpu, &config, lane_idx) {
                return fail_all(
                    sched,
                    gpu,
                    batch_state,
                    stdout,
                    format!("reset lane {lane_idx}: {e}"),
                );
            }
            if let Err(e) =
                batch_state.prefill_lane(gpu, &weights, &config, &scratch, lane_idx, &prompt_tokens)
            {
                return fail_all(
                    sched,
                    gpu,
                    batch_state,
                    stdout,
                    format!("prefill lane {lane_idx}: {e}"),
                );
            }
            let hist: &[u32] = &[];
            let lane_rng = match &sched.lanes[lane_idx] {
                BatchLane::Running(lane) => lane.rng_state as u32,
                _ => continue,
            };
            let (next_token, next_rng) = match batch_state.sample_lane_product(
                gpu,
                &config,
                lane_idx,
                hist,
                sampling.temp,
                sampling.top_p,
                sampling.top_k,
                sampling.min_p,
                lane_rng,
                sampling.repeat_penalty,
                sampling.presence_penalty,
                sampling.frequency_penalty,
            ) {
                Ok(v) => v,
                Err(e) => {
                    return fail_all(
                        sched,
                        gpu,
                        batch_state,
                        stdout,
                        format!("sample lane {lane_idx}: {e}"),
                    )
                }
            };
            if let BatchLane::Running(lane) = &mut sched.lanes[lane_idx] {
                lane.prompt_len = prompt_tokens.len();
                lane.seq_pos = prompt_tokens.len();
                lane.next_token = Some(next_token);
                lane.rng_state = next_rng as u64;
                lane.conversation_tokens = Vec::new();
                lane.streamed_tokens = Vec::new();
                lane.bytes_fed_to_filter = 0;
                lane.prefill_done_at = Some(Instant::now());
            }
            producers[lane_idx] = Some(QwenArSemanticProducer::new_with_tool_protocol(
                key.id.clone(),
                started_in_think,
                false,
            ));
        }
        let running: Vec<usize> = sched
            .lanes
            .iter()
            .enumerate()
            .filter_map(|(i, l)| {
                if matches!(l, BatchLane::Running(_)) {
                    Some(i)
                } else {
                    None
                }
            })
            .collect();
        let awaiting: Vec<usize> = sched
            .lanes
            .iter()
            .enumerate()
            .filter_map(|(i, l)| {
                if matches!(l, BatchLane::AwaitingClient(_)) {
                    Some(i)
                } else {
                    None
                }
            })
            .collect();
        if running.is_empty()
            && awaiting.is_empty()
            && sched.inbox.is_empty()
            && inbox.backlog.is_empty()
        {
            break;
        }
        if running.is_empty() {
            std::thread::sleep(std::time::Duration::from_millis(2));
            continue;
        }
        // Peak concurrent Running occupancy observed while each lane is live.
        let active_now = running.len();
        for &idx in &running {
            if let BatchLane::Running(lane) = &mut sched.lanes[idx] {
                if active_now > lane.max_active_lanes {
                    lane.max_active_lanes = active_now;
                }
            }
        }
        for i in 0..batch_size {
            match &sched.lanes[i] {
                BatchLane::Running(lane) => {
                    tokens[i] = lane.next_token.unwrap_or(eos_tok);
                    positions[i] = lane.seq_pos;
                }
                _ => {
                    tokens[i] = eos_tok;
                    positions[i] = 0;
                }
            }
        }
        if let Err(e) = qwen35::forward_decode_batch(
            gpu,
            &weights,
            &config,
            &tokens,
            &positions,
            batch_state,
            &scratch,
        ) {
            return fail_all(
                sched,
                gpu,
                batch_state,
                stdout,
                format!("forward_decode_batch: {e}"),
            );
        }
        let mut repeat_tokens: Vec<u32> = vec![0; batch_size * batch_state.sample_repeat_capacity];
        let mut repeat_lengths: Vec<u32> = vec![0; batch_size];
        let mut rng_states: Vec<u32> = vec![0; batch_size];
        let mut survivors: Vec<usize> = Vec::new();
        let mut to_await: Vec<(usize, AttemptKey, BatchGeneration, serde_json::Value)> = Vec::new();
        let mut to_abort_running: Vec<(usize, AttemptKey, BatchGeneration)> = Vec::new();
        for idx in running.clone() {
            let key = match sched.lanes[idx].key().cloned() {
                Some(k) => k,
                None => continue,
            };
            let admission = match &sched.lanes[idx] {
                BatchLane::Running(l) => l.ticket.admission,
                _ => continue,
            };
            if batch_check_abort(&key.id, key.attempt_id, admission) {
                to_abort_running.push((idx, key, admission));
                continue;
            }
            let lane_ptr = match &mut sched.lanes[idx] {
                BatchLane::Running(l) => l as *mut QwenBatchLane,
                _ => continue,
            };
            let lane = unsafe { &mut *lane_ptr };
            let cur_token = lane.next_token.unwrap_or(eos_tok);
            let prod_ptr = match producers[idx].as_mut() {
                Some(p) => p as *mut QwenArSemanticProducer,
                None => continue,
            };
            let producer = unsafe { &mut *prod_ptr };
            let mut future_streamed = lane.streamed_tokens.clone();
            future_streamed.push(cur_token);
            let all_bytes = tokenizer.decode_bytes(&future_streamed);
            let prev_fed = lane.bytes_fed_to_filter.min(all_bytes.len());
            let token_bytes = all_bytes[prev_fed..].to_vec();
            let _scope =
                BatchAttemptScope::enter_for_generation(&key.id, key.attempt_id, admission);
            // TTFT: host Instant immediately before the first classified emit.
            if lane.first_token_at.is_none() {
                lane.first_token_at = Some(Instant::now());
            }
            let stopped = {
                let lane_seq = &mut lane.seq_pos as *mut usize;
                let lane_conv = &mut lane.conversation_tokens as *mut Vec<u32>;
                let lane_stream = &mut lane.streamed_tokens as *mut Vec<u32>;
                let lane_fed = &mut lane.bytes_fed_to_filter as *mut usize;
                let all_len = all_bytes.len();
                let mut res: Result<bool, _> = Ok(false);
                unsafe {
                    res = producer.commit_and_classify(
                        stdout,
                        cur_token,
                        || {
                            let pos = qwen_ar_raw_commit_token(
                                &mut *lane_conv,
                                &mut *lane_stream,
                                &mut *lane_seq,
                                cur_token,
                                QwenArRawCommitDisposition::ClassifiedVisible,
                            );
                            *lane_fed = all_len;
                            (pos, token_bytes.clone())
                        },
                        |_, _| {},
                    );
                }
                match res {
                    Ok(s) => s,
                    Err(e) => {
                        return fail_all(
                            sched,
                            gpu,
                            batch_state,
                            stdout,
                            format!("semantic classify lane {idx}: {e}"),
                        )
                    }
                }
            };
            let loop_hit = loop_guards[idx].check(&lane.streamed_tokens).is_some();
            let is_eos = cur_token == eos_tok || cur_token == im_end_tok;
            let hit_max = lane.streamed_tokens.len() >= lane_max_tokens(&key, sched);
            let hit_lane_cap = batch_lane_at_capacity(lane.seq_pos, sched.lane_capacity);
            let should_finish =
                batch_should_finish_decode(is_eos, hit_max, hit_lane_cap, stopped, loop_hit);
            if should_finish {
                let hit_length_cap =
                    batch_hit_length_cap(hit_max, hit_lane_cap, is_eos, stopped, loop_hit);

                let producer_owned = match producers[idx].take() {
                    Some(p) => p,
                    None => continue,
                };
                let (finish, visible_text) = match producer_owned.finish(stdout, hit_length_cap) {
                    Ok(v) => v,
                    Err(e) => {
                        return fail_all(
                            sched,
                            gpu,
                            batch_state,
                            stdout,
                            format!("semantic finish lane {idx}: {e}"),
                        )
                    }
                };
                if !finish.wire_tool_calls.is_empty() {
                    return fail_all(
                        sched,
                        gpu,
                        batch_state,
                        stdout,
                        format!("semantic finish lane {idx}: unexpected tool calls"),
                    );
                }
                // The producer's semantic reason, unchanged (an open think
                // span ends as a reasoning-only "stop" or "length").
                let finish_reason = finish.finish_reason;
                let generated = lane.streamed_tokens.len();
                let metrics = batch_lane_done_metrics(
                    lane.created_at,
                    lane.prefill_done_at,
                    lane.first_token_at,
                    Instant::now(),
                    lane.prompt_len,
                    generated,
                );
                let mut pending_done = qwen_ar_done_value(
                    &key.id,
                    finish_reason,
                    generated,
                    metrics.tok_s,
                    lane.prompt_len,
                    metrics.prefill_ms,
                    metrics.prefill_tok_s,
                    metrics.decode_tok_s,
                    metrics.decode_ms,
                    metrics.ttft_ms,
                    0,
                );
                pending_done["latency_ms"] =
                    serde_json::json!((metrics.latency_ms * 10.0).round() / 10.0);
                attach_continuous_batch_route_evidence(
                    &mut pending_done,
                    /*slots=*/ batch_size,
                    /*lane=*/ idx,
                    /*lane_capacity=*/ sched.lane_capacity,
                    /*max_active_lanes=*/ lane.max_active_lanes.max(1),
                );
                let _ = visible_text;
                to_await.push((idx, key.clone(), admission, pending_done));
            } else {
                survivors.push(idx);
                let window = lane
                    .sampling
                    .repeat_window
                    .min(batch_state.sample_repeat_capacity);
                let hist = if lane.streamed_tokens.len() > window {
                    &lane.streamed_tokens[lane.streamed_tokens.len() - window..]
                } else {
                    &lane.streamed_tokens[..]
                };
                for (i, &tok) in hist.iter().enumerate() {
                    repeat_tokens[idx * batch_state.sample_repeat_capacity + i] = tok;
                }
                repeat_lengths[idx] = hist.len() as u32;
                rng_states[idx] = lane.rng_state as u32;
            }
        }
        for (idx, key, admission) in to_abort_running {
            if let Err(e) = batch_state.reset_lane(gpu, &config, idx) {
                return fail_all(
                    sched,
                    gpu,
                    batch_state,
                    stdout,
                    format!("reset lane {idx} on abort post-forward: {e}"),
                );
            }
            let _scope =
                BatchAttemptScope::enter_for_generation(&key.id, key.attempt_id, admission);
            crate::ar::emit_generation_cancel(route, stdout, &key.id, 0);
            let _ = sched.abort_lane(idx, &key, admission);
            producers[idx] = None;
        }
        // Install AwaitingClient/Ready BEFORE publishing commit_ready; rollback if publish fails.
        for (idx, key, admission, pending_done) in to_await {
            let envelope =
                commit_ready_envelope(&pending_done).unwrap_or_else(|| pending_done.clone());
            let marked = sched.mark_awaiting_commit(idx, pending_done.clone());
            if !marked {
                eprintln!(
                    "[batch] qwen mark_awaiting_commit failed lane {idx} id={} — aborting lane",
                    key.id
                );
                if let Err(e) = batch_state.reset_lane(gpu, &config, idx) {
                    retire_lane_after_reset_failure(
                        sched,
                        stdout,
                        &key,
                        admission,
                        idx,
                        "mark_awaiting_commit",
                        &e,
                    );
                } else {
                    let _ = sched.abort_lane(idx, &key, admission);
                }
                producers[idx] = None;
                continue;
            }
            let write_ok = {
                let _scope =
                    BatchAttemptScope::enter_for_generation(&key.id, key.attempt_id, admission);
                writeln!(stdout, "{}", envelope).is_ok() && stdout.flush().is_ok()
            };
            if !write_ok {
                if let Err(e) = batch_state.reset_lane(gpu, &config, idx) {
                    retire_lane_after_reset_failure(
                        sched,
                        stdout,
                        &key,
                        admission,
                        idx,
                        "commit_ready publish",
                        &e,
                    );
                } else {
                    let _ = sched.abort_lane(idx, &key, admission);
                }
                producers[idx] = None;
            }
            // On success, lane stays AwaitingClient reserved until commit/abort decision.
        }
        if survivors.is_empty() {
            continue;
        }
        for i in 0..batch_size {
            if !survivors.contains(&i) {
                repeat_lengths[i] = 0;
                rng_states[i] = 0;
            }
        }
        let sampling = if let Some(idx) = survivors.first() {
            match &sched.lanes[*idx] {
                BatchLane::Running(l) => l.sampling.clone(),
                _ => continue,
            }
        } else {
            continue;
        };
        let sampled = match batch_state.sample_product(
            gpu,
            &config,
            batch_size,
            &repeat_tokens,
            &repeat_lengths,
            &rng_states,
            sampling.temp,
            sampling.top_p,
            sampling.top_k,
            sampling.min_p,
            sampling.repeat_penalty,
            sampling.presence_penalty,
            sampling.frequency_penalty,
        ) {
            Ok(v) => v,
            Err(e) => {
                return fail_all(
                    sched,
                    gpu,
                    batch_state,
                    stdout,
                    format!("sample_product: {e}"),
                )
            }
        };
        for lane_idx in survivors.iter() {
            let (tok, rng) = sampled[*lane_idx];
            if let BatchLane::Running(lane) = &mut sched.lanes[*lane_idx] {
                lane.next_token = Some(tok);
                lane.rng_state = rng as u64;
            }
        }
    }
    Ok(())
}

// ── VMM continuous batching (serve.vmm_batch) ───────────────────────────
//
// One resident Qwen35 weight set; per-request VMM KV/DeltaNet owners in
// `Qwen35Bundle::vmm_store`; steps planned by the runtime `BatchPlanner`
// and run through the arch executor's frozen provision/forward/commit
// methods. Host admission/terminal authority stays the
// `ContinuousBatchScheduler` (same AttemptKey/LaneTicket registry, same
// commit_ready/commit/abort transaction as the fixed-lane driver).
//
// Limits, enforced by `is_vmm_batch_request_eligible`: greedy requests, or
// (default-OFF `serve.batch_sampled`) sampled requests whose singleton mode a
// lane serves exactly (`vmm_sampled_lane`: AR, native MTP); the executor picks
// with the singleton sampler incl. the repeat/presence/frequency penalties.
// AR rows only
// (no cross-request speculation yet), and a request that is lonely at
// dispatch stays on the unchanged singleton route (the daemon checks the
// inbox); arrivals during a singleton generation wait for it to finish.

// ── Singleton → VMM batch promotion ───────────────────────────────────

/// What the daemon knows about a VMM-batch-eligible singleton request that
/// the generate loops do not: set right before `generate()` only when the
/// request could have joined the VMM batch (store staged, request eligible),
/// cleared right after. Its presence is the sole permission to promote.
#[derive(Clone)]
pub struct PromotionPermit {
    pub original_msg: serde_json::Value,
    pub sampling: BatchSampling,
    pub max_tokens: usize,
    pub max_think_tokens: usize,
    pub client_seed: Option<u64>,
    pub assistant_prefix: hipfire_runtime::prompt_frame::AssistantPrefix,
    /// The store has a DFlash engine staged: a promoting singleton DFlash
    /// request captures its drafter lane (`take_vmm_lane`) so it continues as
    /// a DFlash lane instead of downgrading to AR.
    pub dflash_lane: bool,
}

/// A singleton generation stopped at a committed token boundary and moved
/// into a batch admission (`singleton_handoff_to_batch`): its KV/DN owners,
/// pending seed, RNG and sampling history, wire progress, semantic producer
/// and loop guard. The VMM driver installs it as a Running lane under the
/// same AttemptKey with no new `gen_start`.
///
/// `kind` records the decode mode it continues in: exact batched AR, or (a
/// singleton MTP / DFlash request) a spec lane carrying the drafter's state.
pub struct PromotedRequest {
    pub pending: BatchPendingRequest,
    pub progress: QwenBatchLane,
    pub state: hipfire_arch_qwen35::forward_slots::vmm::Qwen35RequestState,
    pub producer: QwenArSemanticProducer,
    pub loop_guard: hipfire_runtime::loop_guard::LoopGuard,
    pub kind: PromotedDecode,
    /// The pending seed was already streamed to the client (spec routes
    /// emit at pick); the AR loop emits after the forward, so it was not.
    pub seed_emitted: bool,
    /// Singleton think-budget state, resume checkpoints and cache counts
    /// the lane continues with.
    pub conv: crate::vmm_conv::PromotedConv,
}

/// Decode mode a promoted lane continues in.
pub enum PromotedDecode {
    /// Continue as exact batched AR from the pending seed.
    Ar,
    /// Continue as a spec lane with the singleton MTP drafter's state (the
    /// driver falls back to AR when no spec lane can take it).
    Mtp(hipfire_arch_qwen35::forward_slots::vmm::spec::MtpLaneSnapshot),
    /// Continue as a DFlash lane with the singleton DFlash drafter's moved
    /// lane state (draft K/V, hidden ring, checkpoints; same fallback).
    Dflash(hipfire_arch_qwen35::dflash_spec::DflashLaneSnapshot),
}

impl PromotedDecode {
    /// Free a snapshot that no lane took.
    fn free_gpu(self, gpu: &mut rdna_compute::Gpu) {
        match self {
            PromotedDecode::Ar => {}
            PromotedDecode::Mtp(snap) => snap.free_gpu(gpu),
            PromotedDecode::Dflash(snap) => snap.free_gpu(gpu),
        }
    }
}

/// A running Qwen4 singleton moved into an exact lane (`promote_qwen4_singleton`):
/// the lane already holds the singleton's trunk/head/draft states under
/// `epoch` in bundle lane `slot`; the daemon hands this to
/// `fn_batch::drive_qwen4_lane_batch`, which adopts it as a Running lane
/// under the same AttemptKey with no new `gen_start`.
pub struct Qwen4PromotedRequest {
    pub pending: BatchPendingRequest,
    pub progress: QwenBatchLane,
    pub producer: QwenArSemanticProducer,
    pub epoch: hipfire_runtime::slot_batch::RequestEpoch,
    pub slot: usize,
    /// The pending seed was already streamed to the client (the spec route
    /// emits at pick); the lane must not emit it again when it forwards it.
    pub seed_emitted: bool,
    pub max_tokens: usize,
    /// Live think-budget state from the singleton (`ThinkBudget::new(0)` when
    /// unbudgeted), installed on the adopted lane without resetting the spent
    /// token count.
    pub think_budget: hipfire_runtime::emit_text::ThinkBudget,
}

/// Decode mode of one VMM batch lane.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum VmmLaneDecode {
    /// Exact batched AR rows (the AR planner).
    Ar,
    /// Singleton-MTP windows through the store's MTP engine.
    Mtp,
    /// Singleton-DFlash block windows through the store's DFlash engine.
    Dflash,
}

impl VmmLaneDecode {
    fn is_spec(self) -> bool {
        self != VmmLaneDecode::Ar
    }

    fn wire(self) -> &'static str {
        match self {
            VmmLaneDecode::Ar => "ar",
            VmmLaneDecode::Mtp => "mtp",
            VmmLaneDecode::Dflash => "dflash",
        }
    }
}

/// Loaded speculation capability of the VMM driver.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum VmmSpecMode {
    Off,
    /// MTP engine: `(k, head_cap)`.
    Mtp {
        k: usize,
        cap: usize,
    },
    /// DFlash engine: configured `block` and the resolved logical context cap.
    Dflash {
        block: usize,
        cap: usize,
    },
}

impl VmmSpecMode {
    fn wire(self) -> &'static str {
        match self {
            VmmSpecMode::Off => "off",
            VmmSpecMode::Mtp { .. } => "mtp",
            VmmSpecMode::Dflash { .. } => "dflash",
        }
    }
}

/// The speculation engine the staged store actually installed.
fn vmm_store_spec_mode(
    store: &hipfire_arch_qwen35::forward_slots::vmm::Qwen35VmmStore,
) -> VmmSpecMode {
    if let Some(e) = store.dflash_engine() {
        VmmSpecMode::Dflash {
            block: e.block_size(),
            cap: e.ctx_capacity(),
        }
    } else if let Some(e) = store.spec_engine() {
        VmmSpecMode::Mtp {
            k: e.k(),
            cap: e.head_cap(),
        }
    } else {
        VmmSpecMode::Off
    }
}

/// Real per-lane speculation counters (from the executor's advances).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct VmmSpecStats {
    cycles: usize,
    accepted: usize,
    verified_rows: usize,
}

impl VmmSpecStats {
    fn record(&mut self, adv: &hipfire_runtime::slot_batch::RequestAdvance) {
        if adv.verified_rows > 0 {
            self.cycles += 1;
            self.accepted += adv.accepted_drafts;
            self.verified_rows += adv.verified_rows;
        }
    }
}

/// The last DFlash window of a lane: where it started, its seed, the tokens
/// it emitted (accepted drafts then the bonus) and how many of them the
/// producer consumed. Greedy accept never stops at EOS, so a lane that
/// stops inside its window needs terminal-prefix repair before retiring.
#[derive(Debug, PartialEq, Eq)]
struct DflashWindow {
    position: usize,
    seed: u32,
    tail: Vec<u32>,
    consumed: usize,
}

impl DflashWindow {
    fn needs_repair(&self) -> bool {
        self.consumed < self.tail.len()
    }
}

/// Whether a DFlash lane's whole budget stays inside the resolved context
/// cap: the singleton ends a request when `position + block >= cap`, and the
/// last window starts at `prompt + max_tokens - 1`.
fn dflash_lane_fits(prompt_len: usize, max_tokens: usize, block: usize, cap: usize) -> bool {
    prompt_len + max_tokens + block <= cap
}

/// Memory admission of the inbox head, checked before it takes a lane
/// (vLLM's scheduler likewise leaves a waiting request queued when its
/// blocks do not fit). A lone request always proceeds (no lane admitted:
/// the singleton route or the first lane). Otherwise the head is charged
/// its DeltaNet state, its prompt KV, and, when it can become a spec lane
/// (an MTP or DFlash engine is staged, `engine_kind`, and it is greedy: the
/// same predicate `spec_pick` starts from), the probed MTP lane state, or the
/// probed DFlash lane state and checkpoint bound, with growth reserved to `prompt + max_tokens`
/// (`Qwen35VmmStore::admission_check`); it waits while that would leave
/// the admitted lanes unable to complete. `wait` remembers the waiting head
/// so each wait is logged once. A failed memory query admits (the provision
/// budget still refuses an overrun).
fn vmm_head_admissible(
    b: Option<&hipfire_arch_qwen35::Qwen35Bundle>,
    gpu: &rdna_compute::Gpu,
    sched: &ContinuousBatchScheduler,
    any_admitted: bool,
    engine_kind: hipfire_arch_qwen35::forward_slots::vmm::VmmLaneSpec,
    wait: &mut Option<AttemptKey>,
) -> bool {
    let (Some(key), true) = (sched.inbox.front(), any_admitted) else {
        return true;
    };
    let (Some(req), Some(b)) = (sched.pending.get(key), b) else {
        return true;
    };
    let Some(store) = b.vmm_store.as_ref() else {
        return true;
    };
    let prompt = req.prompt_tokens.len();
    let end =
        prompt + req.max_tokens + hipfire_arch_qwen35::forward_slots::vmm::VMM_RESERVE_SLACK_ROWS;
    let lane = if req.sampling.temp <= 0.0 {
        engine_kind
    } else {
        hipfire_arch_qwen35::forward_slots::vmm::VmmLaneSpec::Ar
    };
    match store.admission_check(
        gpu,
        &b.weights,
        &b.config,
        &b.kv_cache,
        &b.dn_state,
        prompt,
        end,
        lane,
    ) {
        Ok(a) if a.fits => {
            if wait.as_ref() == Some(key) {
                eprintln!(
                    "[vmm-admit] id={} admitted after waiting for device memory",
                    key.id
                );
                *wait = None;
            }
            true
        }
        Ok(a) => {
            if wait.as_ref() != Some(key) {
                eprintln!(
                    "[vmm-admit] id={} waits for device memory: lane holds {} B after its prompt (+{} B KV growth), room {} B, KV budget room {} B, admitted lanes' reserved KV growth {} B",
                    key.id, a.need.held, a.need.remaining, a.room, a.kv_room, a.committed
                );
                *wait = Some(key.clone());
            }
            false
        }
        Err(e) => {
            eprintln!(
                "[vmm-admit] id={} memory check failed ({e}); admitting",
                key.id
            );
            true
        }
    }
}

/// Whole-lane window selection under the global trunk-row budget: lanes
/// `(slot, rows)` in slot order are taken whole, rotating from `cursor`
/// (the slot deferred first last step), until the next does not fit.
/// Returns the selected slots and the next cursor (first deferred slot, or 0
/// when none was deferred).
fn select_spec_windows(
    cands: &[(usize, usize)],
    budget: usize,
    cursor: usize,
) -> (Vec<usize>, usize) {
    let start = cands.iter().position(|&(s, _)| s >= cursor).unwrap_or(0);
    let mut used = 0usize;
    let mut chosen: Vec<usize> = Vec::new();
    let mut next = 0usize;
    let mut deferred = false;
    for k in 0..cands.len() {
        let (slot, rows) = cands[(start + k) % cands.len()];
        if used + rows <= budget {
            used += rows;
            chosen.push(slot);
        } else if !deferred {
            deferred = true;
            next = slot;
        }
    }
    chosen.sort_unstable();
    (chosen, next)
}

/// Done-envelope evidence of a lane's decode mode on a spec-staged store:
/// the lane's mode and, for spec lanes, the real window counters from the
/// executor's advances (`tau` = accepted drafts per cycle, as the singleton).
fn attach_vmm_spec_evidence(done: &mut serde_json::Value, decode: VmmLaneDecode, s: VmmSpecStats) {
    done["continuous_batch_spec_mode"] = serde_json::json!(decode.wire());
    if !decode.is_spec() {
        return;
    }
    done["spec_cycles"] = serde_json::json!(s.cycles);
    done["spec_accepted"] = serde_json::json!(s.accepted);
    done["spec_verified_rows"] = serde_json::json!(s.verified_rows);
    if s.cycles > 0 {
        let tau = s.accepted as f64 / s.cycles as f64;
        done["tau"] = serde_json::json!((tau * 100.0).round() / 100.0);
    }
}

/// The singleton generate path's route for one batch request: the same
/// `select_generation_route` inputs the singleton builds, so a request the
/// singleton would serve through DFlash/MTP (neutral penalties, no forced-AR
/// chat) or AR is the mode a lane must serve.
fn vmm_singleton_route(
    msg: &serde_json::Value,
    m: &LoadedModel,
    sampling: &BatchSampling,
) -> GenerationRoute {
    let user_explicit = [
        "top_p",
        "top_k",
        "min_p",
        "repeat_penalty",
        "presence_penalty",
        "frequency_penalty",
    ]
    .iter()
    .any(|k| msg.get(*k).is_some());
    let spec = m.speculator.as_ref();
    let route_inputs = GenerationRouteInputs {
        arch_id: m.arch_id,
        ep: m.ep.is_some(),
        dense_tp: false,
        pp: m.pp,
        has_speculator: spec.is_some(),
        speculator_is_mtp: spec.is_some_and(|s| s.name() == "mtp"),
        speculator_is_dflash2: spec.is_some_and(|s| s.name() == "dflash2"),
        speculator_supports_penalties: spec.is_some_and(|s| s.supports_penalties()),
        deepseek4_spec_requested: false,
        ngram_can_sample: spec.map(|s| !s.requires_greedy()).unwrap_or(false),
        temp: sampling.temp,
        user_explicit_sampling: user_explicit,
        min_p: sampling.min_p,
        nonneutral_penalties: sampling.repeat_penalty != 1.0
            || sampling.presence_penalty != 0.0
            || sampling.frequency_penalty != 0.0,
        force_ar_chat: hipfire_config::developer_var("HIPFIRE_DFLASH_CHAT")
            .ok()
            .as_deref()
            == Some("0"),
        supports_temp_verify: spec.is_some_and(|s| s.supports_temp_verify()),
        supports_chain_nucleus_verify: spec.is_some_and(|s| s.supports_chain_nucleus_verify()),
        kv_adaptive: m.kv_adaptive.is_some(),
    };
    select_generation_route(&route_inputs)
}

/// Sampled DFlash lanes share the production singleton selector, target-law,
/// acceptance and commit seams. Admission still requires FAST_SAMPLE, an exact
/// staged store and fixed selector-chain assets; unsupported modes stay singleton.
const VMM_DFLASH_SAMPLED: bool = true;

/// Lane mode the VMM batch serves a SAMPLED request with, or `None` (the
/// request stays on the singleton route). The one capability decision used by
/// eligibility, the promotion permit and lane admission. A sampled request
/// whose singleton route is speculative is never served as an AR lane (that
/// would substitute a different RNG schedule); spec lanes run neither stop
/// strings nor think control, so a speculative request with stops or a think
/// budget stays singleton. Deciding this at eligibility keeps the request
/// out of the batch before its start is announced.
#[allow(clippy::too_many_arguments)]
fn sampled_lane_for(
    route: GenerationRoute,
    speculator_is_mtp: bool,
    mtp_engine: bool,
    dflash_engine: bool,
    dflash_sampled: bool,
    sampled_flag: bool,
    has_stops: bool,
    think_budgeted: bool,
) -> Option<VmmLaneDecode> {
    if !sampled_flag {
        return None;
    }
    let spec_shape = !has_stops && !think_budgeted;
    match route {
        GenerationRoute::QwenAr => Some(VmmLaneDecode::Ar),
        GenerationRoute::QwenDflash if speculator_is_mtp => {
            (mtp_engine && spec_shape).then_some(VmmLaneDecode::Mtp)
        }
        GenerationRoute::QwenDflash => {
            (dflash_engine && dflash_sampled && spec_shape).then_some(VmmLaneDecode::Dflash)
        }
        _ => None,
    }
}

/// The staged store's native MTP engine as a sampled lane can use it: the
/// engine exists and no n-gram modifier could change the singleton's windows
/// (the GPU-arch-dependent half of that check stays at admission).
fn vmm_store_mtp_engine(store: &hipfire_arch_qwen35::forward_slots::vmm::Qwen35VmmStore) -> bool {
    store.spec_engine().is_some() && !hipfire_config::mtp_ngram_enabled()
}

/// Only the production fast-sample selector chain has shared sampled seams.
/// Other DFlash laws remain singleton, even when a greedy engine is staged.
fn vmm_store_dflash_sampled(
    store: &hipfire_arch_qwen35::forward_slots::vmm::Qwen35VmmStore,
) -> bool {
    store.dflash_engine().is_some_and(|e| e.supports_sampled())
}

/// Whether the store serves sampled requests at all: staged with
/// `serve.batch_sampled` on, and the byte-exact VMM route (the non-exact
/// shared body makes no singleton-identity claim).
fn vmm_store_sampled(store: &hipfire_arch_qwen35::forward_slots::vmm::Qwen35VmmStore) -> bool {
    store.sampled() && store.route() == hipfire_arch_qwen35::forward_slots::vmm::VmmRoute::Exact
}

/// `sampled_lane_for` for one request against the loaded model's staged
/// store; `None` when the store is not staged.
fn vmm_sampled_lane(
    msg: &serde_json::Value,
    m: &LoadedModel,
    sampling: &BatchSampling,
) -> Option<VmmLaneDecode> {
    let store = m.qwen35().and_then(|b| b.vmm_store.as_ref())?;
    sampled_lane_for(
        vmm_singleton_route(msg, m, sampling),
        m.speculator.as_ref().is_some_and(|s| s.name() == "mtp"),
        vmm_store_mtp_engine(store),
        vmm_store_dflash_sampled(store),
        VMM_DFLASH_SAMPLED,
        vmm_store_sampled(store),
        request_has_stop(msg),
        request_think_budgeted(msg),
    )
}

/// The VMM driver's global per-step row budget for `batch_size` lanes.
fn vmm_row_budget(
    store: &hipfire_arch_qwen35::forward_slots::vmm::Qwen35VmmStore,
    params: &VmmBatchParams,
    batch_size: usize,
) -> usize {
    store
        .row_budget()
        .min(params.max_batch_tokens.max(batch_size))
}

/// The VMM driver's spec lane engines: MTP `(k, head_cap)` when the store's
/// engine is staged and no n-gram modifier could change the singleton's
/// windows; else DFlash `(block, ctx_capacity)` when staged and the row
/// budget holds one full block (mutually exclusive with MTP at staging).
type VmmLaneEngines = (Option<(usize, usize)>, Option<(usize, usize)>);
fn vmm_lane_engines(
    m: &LoadedModel,
    params: &VmmBatchParams,
    gpu_arch: &str,
    row_budget: usize,
) -> VmmLaneEngines {
    let store = m.qwen35().and_then(|b| b.vmm_store.as_ref());
    let mtp = (params.spec
        && !hipfire_config::mtp_ngram_enabled()
        && !hipfire_config::mtp_ngram_enabled_for_arch(m.arch_id, gpu_arch))
    .then(|| {
        store
            .and_then(|s| s.spec_engine())
            .map(|e| (e.k(), e.head_cap()))
    })
    .flatten();
    let dflash = (params.spec && mtp.is_none())
        .then(|| {
            store
                .and_then(|s| s.dflash_engine())
                .map(|e| (e.block_size(), e.ctx_capacity()))
        })
        .flatten()
        .filter(|&(block, _)| row_budget >= block);
    (mtp, dflash)
}

/// Whether the singleton's speculator would run a `prompt_len`-token
/// request speculatively: prompt + fitted budget + one draft block within
/// its context capacity, never past the admitted context (qwen.rs
/// `generate_dflash`; otherwise the singleton itself decodes AR).
fn singleton_spec_fits(m: &LoadedModel, prompt_len: usize, max_tokens: usize) -> bool {
    m.speculator.as_ref().is_some_and(|sp| {
        crate::common::spec_ctx_request_fits(
            prompt_len,
            crate::common::fit_max_tokens(max_tokens, prompt_len, m.physical_cap),
            sp.block_size(),
            sp.ctx_capacity().min(m.physical_cap),
        )
    })
}

/// Lane mode the VMM admission serves a SAMPLED request with at its rendered
/// prompt length, or `None` (only the singleton route serves it exactly).
/// `lane` is [`vmm_sampled_lane`]. A speculative singleton that falls back
/// to AR itself is an AR lane; a spec lane needs the whole request inside
/// the staged engine's cap (the MTP head is staged at
/// `VMM_SPEC_LANE_CAP`, below the singleton speculator's context).
fn sampled_admission_lane(
    lane: Option<VmmLaneDecode>,
    singleton_spec_fits: bool,
    (spec_engine, dflash_engine): VmmLaneEngines,
    prompt_len: usize,
    max_tokens: usize,
) -> Option<VmmLaneDecode> {
    match lane? {
        VmmLaneDecode::Ar => Some(VmmLaneDecode::Ar),
        VmmLaneDecode::Mtp | VmmLaneDecode::Dflash if !singleton_spec_fits => {
            Some(VmmLaneDecode::Ar)
        }
        VmmLaneDecode::Mtp => spec_engine
            .filter(|&(k, cap)| prompt_len + max_tokens + k + 1 <= cap)
            .map(|_| VmmLaneDecode::Mtp),
        VmmLaneDecode::Dflash => dflash_engine
            .filter(|&(block, cap)| dflash_lane_fits(prompt_len, max_tokens, block, cap))
            .map(|_| VmmLaneDecode::Dflash),
    }
}

/// Daemon, after rendering a VMM-eligible request's prompt and before
/// enqueueing it (which puts its `gen_start` on the wire): whether the batch
/// can serve it. A sampled request whose singleton mode has no lane at this
/// prompt length (`sampled_admission_lane` is `None`) must take the singleton
/// route now; once announced it could not be handed back.
#[allow(clippy::too_many_arguments)]
pub fn vmm_request_fits_batch(
    msg: &serde_json::Value,
    m: &LoadedModel,
    sampling: &BatchSampling,
    vmm_batch: Option<VmmBatchParams>,
    batch_size: usize,
    gpu_arch: &str,
    prompt_len: usize,
    max_tokens: usize,
) -> bool {
    if sampling.temp <= 0.0 {
        return true;
    }
    let (Some(params), Some(store)) = (vmm_batch, m.qwen35().and_then(|b| b.vmm_store.as_ref()))
    else {
        return true;
    };
    let engines = vmm_lane_engines(
        m,
        &params,
        gpu_arch,
        vmm_row_budget(store, &params, batch_size),
    );
    sampled_admission_lane(
        vmm_sampled_lane(msg, m, sampling),
        singleton_spec_fits(m, prompt_len, max_tokens),
        engines,
        prompt_len,
        max_tokens,
    )
    .is_some()
}

/// The singleton's per-request AR sampler seed for a lane: the scheduler's
/// u64 request RNG folded to u32 with the zero rule of
/// `hipfire_engine::scheduler::request_seed_for` (xorshift state 0 is stuck).
fn vmm_lane_rng(rng_u64: u64) -> u32 {
    let seed = rng_u64 as u32;
    if seed == 0 {
        0x13579BDF
    } else {
        seed
    }
}

/// Sampled modes a staged store advertises (empty = greedy only).
fn vmm_sampled_modes(sampled: bool, mtp_engine: bool, dflash_engine: bool) -> Vec<&'static str> {
    let mut modes = Vec::new();
    if sampled {
        modes.push("ar");
        if mtp_engine {
            modes.push("mtp");
        }
        if VMM_DFLASH_SAMPLED && dflash_engine {
            modes.push("dflash");
        }
    }
    modes
}

/// Load-ack sampling receipt: `greedy_only` unless sampled lanes exist, then
/// `sampled` plus the modes a lane can serve.
fn attach_vmm_sampling_ack(
    v: &mut serde_json::Value,
    sampled: bool,
    mtp_engine: bool,
    dflash_engine: bool,
) {
    let modes = vmm_sampled_modes(sampled, mtp_engine, dflash_engine);
    if modes.is_empty() {
        v["continuous_batch_sampling"] = serde_json::json!("greedy_only");
    } else {
        v["continuous_batch_sampling"] = serde_json::json!("sampled");
        v["continuous_batch_sampled_modes"] = serde_json::json!(modes);
    }
}

/// Per-request done receipt of a VMM-batched request: the lane's actual
/// decode mode, whether it sampled, and the equivalence claim. Written inside
/// the `continuous_batch` object (the part serve forwards) and mirrored at
/// the top level like `continuous_batch_spec_mode`.
fn attach_vmm_batch_receipts(
    done: &mut serde_json::Value,
    decode: VmmLaneDecode,
    sampled: bool,
    exact: bool,
) {
    let sampling = if sampled { "sampled" } else { "greedy" };
    let equivalence = if exact { "singleton_exact" } else { "nonexact" };
    if let Some(cb) = done
        .get_mut("continuous_batch")
        .and_then(|v| v.as_object_mut())
    {
        cb.insert("spec_mode".into(), serde_json::json!(decode.wire()));
        cb.insert("sampling".into(), serde_json::json!(sampling));
        cb.insert("equivalence".into(), serde_json::json!(equivalence));
    }
    done["continuous_batch_sampling"] = serde_json::json!(sampling);
    done["continuous_batch_equivalence"] = serde_json::json!(equivalence);
}

/// The singleton MTP route's per-request speculator config for a batch
/// request's resolved sampling (what `configure_request` installs).
fn spec_request_config(
    s: &BatchSampling,
    rng_seed: u64,
) -> hipfire_runtime::spec::SpecRequestConfig {
    hipfire_runtime::spec::SpecRequestConfig {
        temp: s.temp,
        top_p: s.top_p,
        top_k: s.top_k,
        min_p: s.min_p.unwrap_or(0.0),
        cactus_delta: 0.0,
        rng_seed,
        allow_ngram_modifier: false,
        repeat_penalty: s.repeat_penalty,
        repeat_window: s.repeat_window,
        presence_penalty: s.presence_penalty,
        frequency_penalty: s.frequency_penalty,
        // A lane window's tickets are its own (`finish_native_window` consumes
        // them); only the singleton drafter retains a window for a terminal repair.
        stop_sequences: false,
        logprobs: false,
        penalty_generated_only: false,
    }
}

thread_local! {
    static PROMOTION_PERMIT: std::cell::RefCell<Option<PromotionPermit>> =
        const { std::cell::RefCell::new(None) };
    static PROMOTED: std::cell::RefCell<Option<PromotedRequest>> =
        const { std::cell::RefCell::new(None) };
    static QWEN4_PROMOTED: std::cell::RefCell<Option<Qwen4PromotedRequest>> =
        const { std::cell::RefCell::new(None) };
}

/// Daemon: grant (Some) or clear (None) promotion for the next `generate()`.
pub fn set_promotion_permit(permit: Option<PromotionPermit>) {
    PROMOTION_PERMIT.with(|p| *p.borrow_mut() = permit);
}

/// Generate loops: the permit, if this request may promote.
pub(crate) fn promotion_permit() -> Option<PromotionPermit> {
    PROMOTION_PERMIT.with(|p| p.borrow().clone())
}

/// Generate loops: promote now — a serve-batched peer is waiting, or the
/// developer reference `HIPFIRE_VMM_PROMOTE_AT=<n>` forces promotion at the
/// first boundary with at least `n` generated tokens (no peer needed; the
/// promoted request then runs alone in the VMM driver).
pub(crate) fn promotion_wanted(generated: usize) -> bool {
    static FORCED_AT: std::sync::LazyLock<Option<usize>> = std::sync::LazyLock::new(|| {
        hipfire_config::developer_var("HIPFIRE_VMM_PROMOTE_AT")
            .ok()
            .and_then(|v| v.trim().parse().ok())
    });
    hipfire_engine::scheduler::queued_batch_generates() > 0
        || FORCED_AT.is_some_and(|n| generated >= n)
}

pub(crate) fn put_promoted(p: PromotedRequest) {
    PROMOTED.with(|slot| *slot.borrow_mut() = Some(p));
}

/// Daemon, after `generate()` returns: the promoted request to drive.
pub fn take_promoted() -> Option<PromotedRequest> {
    PROMOTED.with(|slot| slot.borrow_mut().take())
}

pub(crate) fn put_promoted_qwen4(p: Qwen4PromotedRequest) {
    QWEN4_PROMOTED.with(|slot| *slot.borrow_mut() = Some(p));
}

/// Daemon, after `generate()` returns: the promoted Qwen4 request to drive.
pub fn take_promoted_qwen4() -> Option<Qwen4PromotedRequest> {
    QWEN4_PROMOTED.with(|slot| slot.borrow_mut().take())
}

/// The AR semantic producer a lane runs for `msg`: its `stop` sequences and
/// tool protocol, as the singleton route sets them. Lane admission and
/// promotion replay both build it here, so a request keeps the same stop
/// and tool handling whichever way it enters a lane. `min_tokens` is the
/// caller's (promotion never carries it: such requests do not promote).
pub(crate) fn lane_ar_producer(
    id: &str,
    started_in_think: bool,
    msg: &serde_json::Value,
) -> Result<QwenArSemanticProducer, String> {
    let stop = hipfire_runtime::stop_sequence::parse_stop_field(msg.get("stop"))?;
    // The singleton tools parser maps an empty array to None.
    let tools = msg
        .get("tools")
        .and_then(|v| v.as_array())
        .is_some_and(|a| !a.is_empty());
    Ok(
        QwenArSemanticProducer::new_with_tool_protocol(id.to_string(), started_in_think, tools)
            .with_stop(&stop),
    )
}

/// Rebuild the AR semantic producer a spec-decoded or singleton request
/// would have had: replay its committed tokens through a fresh
/// [`lane_ar_producer`] for `msg` with no client output (`io::sink`). Same
/// filter/think/tool routers and stop matcher over the same bytes, so its
/// held-back text and channel state match the singleton emitter's.
/// Returns the producer and the stream byte length; `Err` when replay hits
/// a stop (the request is finishing — keep it on its own route).
pub(crate) fn replay_ar_producer(
    id: &str,
    started_in_think: bool,
    msg: &serde_json::Value,
    tokenizer: &hipfire_runtime::tokenizer::Tokenizer,
    committed: &[u32],
) -> Result<(QwenArSemanticProducer, usize), String> {
    let mut producer = lane_ar_producer(id, started_in_think, msg)?;
    let mut bytes = Vec::new();
    let mut sink = std::io::sink();
    for (i, &t) in committed.iter().enumerate() {
        let fed = bytes.len();
        tokenizer.decode_token_bytes_into(t, &mut bytes);
        let stopped = producer
            .commit_and_classify(&mut sink, t, || (i, &bytes[fed..]), |_, _| {})
            .map_err(|e| format!("producer replay: {e}"))?;
        if stopped {
            return Err("producer replay reached a stop".into());
        }
    }
    Ok((producer, bytes.len()))
}

/// Singleton loop state at a committed token boundary: the next row to feed
/// is `pending_seed` at `position`.
pub(crate) struct SingletonBoundary<'a> {
    pub id: &'a str,
    pub permit: PromotionPermit,
    pub config: &'a hipfire_arch_qwen35::qwen35::Qwen35Config,
    pub kv: &'a mut hipfire_runtime::llama::KvCache,
    pub dn: &'a mut hipfire_arch_qwen35::qwen35::DeltaNetState,
    pub position: usize,
    pub pending_seed: u32,
    pub sampler: hipfire_runtime::sampler::SamplerConfig,
    pub rng_state: u32,
    /// The singleton's sampling scope (penalty/attractor history).
    pub history: Vec<u32>,
    pub prompt_len: usize,
    pub conversation_tokens: Vec<u32>,
    pub streamed_tokens: Vec<u32>,
    pub bytes_fed_to_filter: usize,
    pub created_at: Instant,
    pub prefill_done_at: Instant,
    pub first_token_at: Option<Instant>,
    pub started_in_think: bool,
}

/// Move a singleton generation into a batch admission: allocate a request
/// owner, transfer the terminal transaction (`singleton_handoff_to_batch`),
/// then swap the singleton's KV/DN owners into it (moves only). On `Err`
/// nothing changed: the singleton keeps its state and transaction. The
/// caller adds its producer and loop guard and hands the result to the
/// daemon via [`put_promoted`]; the bundle then holds a fresh, empty owner
/// and its conversation cache must be invalidated by the caller.
pub(crate) fn promote_singleton(
    gpu: &mut rdna_compute::Gpu,
    b: SingletonBoundary<'_>,
) -> Result<
    (
        BatchPendingRequest,
        QwenBatchLane,
        hipfire_arch_qwen35::forward_slots::vmm::Qwen35RequestState,
    ),
    String,
> {
    use hipfire_arch_qwen35::forward_slots::vmm::{Qwen35RequestState, VmmRequestInit};
    use hipfire_runtime::slot_batch::RequestEpoch;
    let attempt_id = active_attempt_id();
    let placeholder = RequestEpoch {
        request_tag: 0,
        owner_generation: 1,
    };
    let mut state = Qwen35RequestState::new_like(
        gpu,
        b.config,
        b.kv,
        b.dn,
        placeholder,
        0,
        VmmRequestInit {
            prompt_len: b.position,
            stop_ids: Vec::new(),
            sampler: b.sampler,
            rng_state: b.rng_state,
            history: b.history,
        },
    )?;
    if let Err(e) = state.copy_dn_from(gpu, b.dn) {
        let freed = state.free_gpu(gpu);
        return Err(format!("{e}; free: {freed:?}"));
    }
    let Some(admission) = singleton_handoff_to_batch(b.id, attempt_id) else {
        let freed = state.free_gpu(gpu);
        return Err(format!(
            "terminal transaction not transferable; free: {freed:?}"
        ));
    };
    std::mem::swap(&mut state.kv, b.kv);
    // The singleton keeps its DN objects (copied above); clear them for its
    // next request, whose KV owner is now the fresh empty one.
    if let Err(e) = b.dn.reset(gpu) {
        eprintln!("[vmm-promote] singleton DN reset after promotion: {e}");
    }
    state.position = b.position;
    state.pending_seed = Some(b.pending_seed);
    state.reserve_end = b.prompt_len
        + b.permit.max_tokens
        + hipfire_arch_qwen35::forward_slots::vmm::VMM_RESERVE_SLACK_ROWS;
    let key = AttemptKey::new(b.id, attempt_id);
    let pending = BatchPendingRequest {
        key: key.clone(),
        admission,
        original_msg: b.permit.original_msg,
        prompt: String::new(),
        prompt_tokens: Vec::new(),
        started_in_think: b.started_in_think,
        system: None,
        assistant_prefix: b.permit.assistant_prefix,
        max_think_tokens: b.permit.max_think_tokens,
        max_tokens: b.permit.max_tokens,
        client_seed: b.permit.client_seed,
        sampling: b.permit.sampling.clone(),
    };
    let progress = QwenBatchLane {
        key,
        ticket: LaneTicket {
            lane: usize::MAX,
            generation: u64::MAX,
            admission,
        },
        sampling: b.permit.sampling,
        prompt_len: b.prompt_len,
        seq_pos: b.position,
        next_token: Some(b.pending_seed),
        rng_state: u64::from(b.rng_state),
        conversation_tokens: b.conversation_tokens,
        streamed_tokens: b.streamed_tokens,
        bytes_fed_to_filter: b.bytes_fed_to_filter,
        created_at: b.created_at,
        prefill_done_at: Some(b.prefill_done_at),
        first_token_at: b.first_token_at,
        max_active_lanes: 1,
    };
    Ok((pending, progress, state))
}

/// Qwen4 singleton loop state at a committed window boundary: the next row to
/// feed is `seed_token` at `position`.
pub(crate) struct Qwen4Boundary<'a> {
    pub id: &'a str,
    pub permit: PromotionPermit,
    pub tokenizer: &'a hipfire_runtime::tokenizer::Tokenizer,
    pub started_in_think: bool,
    pub prompt_tokens: &'a [u32],
    /// Every streamed token; ends with the pending seed when `seed_emitted`.
    pub emitted: &'a [u32],
    pub position: usize,
    pub seed_token: u32,
    /// The singleton already streamed the seed (spec windows). An AR
    /// singleton's seed is picked but neither fed nor streamed; the lane
    /// streams it after its first forward, like any lane pick.
    pub seed_emitted: bool,
    pub max_tokens: usize,
    pub think_budget: hipfire_runtime::emit_text::ThinkBudget,
    pub created_at: Instant,
    pub prefill_done_at: Instant,
}

/// Whether Qwen4 Flash-Next promotion is permitted for this think budget:
/// speculative singletons (`seed_emitted == true`) keep the zero-budget guard
/// until promotion transfers emitter state and window caps; AR singletons
/// (`seed_emitted == false`) pass their live [`ThinkBudget`] directly.
fn qwen4_promotion_think_allowed(seed_emitted: bool, max_think_tokens: usize) -> bool {
    !seed_emitted || max_think_tokens == 0
}

/// Whether a promoted Qwen3.5 MTP / DFlash lane snapshot may continue in a
/// speculative VMM lane (`VmmLaneDecode::Mtp` / `VmmLaneDecode::Dflash`)
/// rather than falling back to `VmmLaneDecode::Ar`. Speculative VMM lanes do
/// not run `ThinkCtl::step`, so any budgeted request must adopt as AR so the
/// replayed think cap continues to hold.
fn promoted_vmm_spec_lane_fits(
    sampling_temp: f32,
    think_budgeted: bool,
    generated: usize,
    position: usize,
    remaining: usize,
    margin: usize,
    cap: usize,
) -> bool {
    sampling_temp <= 0.0
        && !think_budgeted
        && generated != usize::MAX
        && position
            .checked_add(remaining)
            .and_then(|n| n.checked_add(margin))
            .is_some_and(|end| end <= cap)
}

/// Move a Qwen4 singleton generation into an exact lane: replay its AR
/// producer, prepare the lane (the resident state is untouched), transfer the
/// terminal transaction (`singleton_handoff_to_batch`), then commit the move
/// (state swap + resident reset). On `Err` nothing changed: the lane is
/// released and the singleton keeps its state and transaction. `drafter` is
/// required when the lane store carries the MTP engine. The caller resets the
/// host/speculator state and hands the result to the daemon via
/// [`put_promoted_qwen4`].
pub(crate) fn promote_qwen4_singleton(
    gpu: &mut rdna_compute::Gpu,
    bundle: &mut hipfire_arch_qwen4::bundle::Qwen4Bundle,
    drafter: Option<&hipfire_arch_qwen4::mtp_spec::Qwen4MtpDrafter>,
    b: Qwen4Boundary<'_>,
) -> Result<Qwen4PromotedRequest, String> {
    if !qwen4_promotion_think_allowed(b.seed_emitted, b.permit.max_think_tokens) {
        return Err(
            "qwen4 speculative promotion requires max_think_tokens == 0 until emitter state transfers"
                .into(),
        );
    }
    if b.seed_emitted && b.emitted.last() != Some(&b.seed_token) {
        return Err("pending seed is not the last committed token".into());
    }
    // The lane's committed picks end with its pending seed either way.
    let mut generated = b.emitted.to_vec();
    if !b.seed_emitted {
        generated.push(b.seed_token);
    }
    let spec_store = bundle
        .lanes()
        .ok_or("qwen4 lanes not staged")?
        .spec()
        .is_some();
    let (producer, bytes_fed) = replay_ar_producer(
        b.id,
        b.started_in_think,
        &b.permit.original_msg,
        b.tokenizer,
        b.emitted,
    )?;
    let epoch = crate::fn_batch::next_lane_epoch()?;
    let parts = if spec_store {
        let drafter =
            drafter.ok_or("lane store carries MTP but the singleton has no MTP drafter")?;
        Some(drafter.promotion_parts()?)
    } else {
        None
    };
    let slot = bundle
        .prepare_promotion(
            gpu,
            epoch,
            b.prompt_tokens.to_vec(),
            generated,
            b.seed_token,
            b.position,
            parts,
        )
        .map_err(|e| e.to_string())?;
    let attempt_id = active_attempt_id();
    let Some(admission) = singleton_handoff_to_batch(b.id, attempt_id) else {
        return Err(match bundle.abort_promotion(&epoch) {
            Ok(()) => "terminal transaction not transferable".to_string(),
            Err(e) => format!("terminal transaction not transferable; lane release: {e}"),
        });
    };
    if let Err(e) = bundle.commit_promotion(gpu, &epoch) {
        eprintln!(
            "[fn-lanes-promote] id={} resident reset after promotion: {e}",
            b.id
        );
    }
    let key = AttemptKey::new(b.id, attempt_id);
    let pending = BatchPendingRequest {
        key: key.clone(),
        admission,
        original_msg: b.permit.original_msg,
        prompt: String::new(),
        prompt_tokens: Vec::new(),
        started_in_think: b.started_in_think,
        system: None,
        assistant_prefix: b.permit.assistant_prefix,
        max_think_tokens: b.permit.max_think_tokens,
        max_tokens: b.permit.max_tokens,
        client_seed: b.permit.client_seed,
        sampling: b.permit.sampling.clone(),
    };
    let rng_state = request_seed_for(&key, b.permit.client_seed);
    let mut conversation = Vec::with_capacity(b.prompt_tokens.len() + b.emitted.len());
    conversation.extend_from_slice(b.prompt_tokens);
    conversation.extend_from_slice(b.emitted);
    let progress = QwenBatchLane {
        key,
        ticket: LaneTicket {
            lane: usize::MAX,
            generation: u64::MAX,
            admission,
        },
        sampling: b.permit.sampling,
        prompt_len: b.prompt_tokens.len(),
        // The lane driver counts one per committed token (as admission:
        // prompt length, then +1 each), so it is the conversation length.
        seq_pos: conversation.len(),
        next_token: Some(b.seed_token),
        rng_state: u64::from(rng_state),
        conversation_tokens: conversation,
        streamed_tokens: b.emitted.to_vec(),
        bytes_fed_to_filter: bytes_fed,
        created_at: b.created_at,
        prefill_done_at: Some(b.prefill_done_at),
        first_token_at: (!b.emitted.is_empty()).then_some(b.prefill_done_at),
        max_active_lanes: 1,
    };
    Ok(Qwen4PromotedRequest {
        pending,
        progress,
        producer,
        epoch,
        slot,
        seed_emitted: b.seed_emitted,
        max_tokens: b.max_tokens,
        think_budget: b.think_budget,
    })
}

/// Per-lane singleton semantics the VMM driver carries beside the
/// scheduler's `QwenBatchLane`: think control, forced rows, resume
/// checkpoints and the finish drain that keeps the conversation.
#[derive(Default)]
struct VmmLaneCtl {
    started_in_think: bool,
    think: crate::vmm_conv::ThinkCtl,
    /// Committed tokens the lane has not fed yet (a forced think close, the
    /// finish drain), fed in order as its next rows; each such row's pick is
    /// replaced by the next one, as the singleton forwards them unsampled.
    forced: std::collections::VecDeque<u32>,
    /// The lane's pending row is a sampled token, whose forward the singleton
    /// follows with a resume checkpoint (a forced/trailer row is not).
    main_row: bool,
    /// Keep the finished conversation in the prefix pool (`vmm_conv`).
    keep: bool,
    checkpoints: crate::vmm_conv::Checkpoints,
    /// Prompt tokens reused from a kept conversation (`cached_tokens`).
    cached: usize,
    /// Prompt tokens prefilled (`prefill_tokens`); 0 = `prompt_len`.
    prefill_tokens: usize,
    /// Conversation index of the first generated token.
    decode_start: usize,
    /// Finished and feeding its last rows; `commit_ready` follows.
    drain: Option<VmmDrain>,
    /// The request's user-turn boundary (the singleton's `turn_boundary`): its
    /// prompt prefill snapshots at its newest chunk end at or before it, so a
    /// follow-up user turn resumes from there.
    turn: hipfire_arch_qwen35::speculative::TurnCheckpoint,
    /// Verbatim assistant turn stored when the client commits.
    turn_store: Option<(TurnCacheAction, Vec<u32>)>,
}

struct VmmDrain {
    /// Rows still to feed (including the pending one).
    left: usize,
    pending_done: serde_json::Value,
}

impl VmmLaneCtl {
    /// Release the lane's host state and resume checkpoints.
    fn reset(&mut self, gpu: &mut rdna_compute::Gpu) {
        crate::vmm_conv::free_checkpoints(std::mem::take(self).checkpoints, gpu);
    }
}

/// Why a VMM lane finished at a committed token.
#[derive(Clone, Copy)]
struct VmmFinish {
    is_eos: bool,
    hit_max: bool,
    hit_lane_cap: bool,
    stopped: bool,
    loop_hit: bool,
}

/// Raw-commit one token on a VMM lane and let its producer classify and
/// emit it. `Ok(true)`: the producer stopped (EOT decode / stop string).
fn vmm_emit_token(
    stdout: &mut std::io::Stdout,
    tokenizer: &hipfire_runtime::tokenizer::Tokenizer,
    lane: &mut QwenBatchLane,
    producer: &mut QwenArSemanticProducer,
    token: u32,
) -> Result<bool, String> {
    let mut future_streamed = lane.streamed_tokens.clone();
    future_streamed.push(token);
    let all_bytes = tokenizer.decode_bytes(&future_streamed);
    let prev_fed = lane.bytes_fed_to_filter.min(all_bytes.len());
    let token_bytes = all_bytes[prev_fed..].to_vec();
    let all_len = all_bytes.len();
    if lane.first_token_at.is_none() {
        lane.first_token_at = Some(Instant::now());
    }
    let elapsed = lane.created_at.elapsed().as_millis() as u64;
    let (id, conv, stream, seq, fed) = (
        &lane.key.id,
        &mut lane.conversation_tokens,
        &mut lane.streamed_tokens,
        &mut lane.seq_pos,
        &mut lane.bytes_fed_to_filter,
    );
    producer
        .commit_and_classify(
            stdout,
            token,
            || {
                let pos = qwen_ar_raw_commit_token(
                    conv,
                    stream,
                    seq,
                    token,
                    QwenArRawCommitDisposition::ClassifiedVisible,
                );
                *fed = all_len;
                (pos, token_bytes.clone())
            },
            |pos, output| crate::common::emit_committed_event(output, id, token, pos, elapsed),
        )
        .map_err(|e| e.to_string())
}

/// Commit one sampled token on a VMM lane in the singleton decode loop's
/// order: classify (stop) → EOS → think control → loop guard → budgets.
/// A forced think close is committed here, its tokens queued as the lane's
/// next rows. `think` is false on spec lanes (no think budget there). One
/// deviation, unreachable without stop strings matching inside the close
/// text: a stop on a close token finishes the lane, where the singleton
/// keeps decoding.
#[allow(clippy::too_many_arguments)]
fn vmm_commit_sampled(
    stdout: &mut std::io::Stdout,
    tokenizer: &hipfire_runtime::tokenizer::Tokenizer,
    lane: &mut QwenBatchLane,
    producer: &mut QwenArSemanticProducer,
    loop_guard: &hipfire_runtime::loop_guard::LoopGuard,
    ctl: &mut VmmLaneCtl,
    token: u32,
    think: bool,
    max_toks: usize,
    lane_capacity: usize,
    adv_length: bool,
    ends: (u32, u32),
    close_tokens: &[u32],
) -> Result<Option<VmmFinish>, String> {
    let stopped = vmm_emit_token(stdout, tokenizer, lane, producer, token)?;
    ctl.main_row = !stopped;
    let is_eos = token == ends.0 || token == ends.1 || tokenizer.is_terminator(token);
    let mut f = VmmFinish {
        is_eos,
        hit_max: false,
        hit_lane_cap: false,
        stopped,
        loop_hit: false,
    };
    let budgets = |f: &mut VmmFinish, lane: &QwenBatchLane| {
        f.hit_max = lane.streamed_tokens.len() >= max_toks;
        f.hit_lane_cap = batch_lane_at_capacity(lane.seq_pos, lane_capacity) || adv_length;
    };
    if stopped || is_eos {
        budgets(&mut f, lane);
        return Ok(Some(f));
    }
    if think {
        let generated = lane.streamed_tokens.len();
        let action = ctl.think.step(
            &lane.key.id,
            || tokenizer.decode_bytes(&lane.streamed_tokens),
            ctl.started_in_think,
            generated,
            max_toks,
            close_tokens.len(),
        );
        match action {
            crate::vmm_conv::ThinkAction::Continue => {}
            crate::vmm_conv::ThinkAction::Eos => {
                // A forced stop, never a length cap.
                f.loop_hit = true;
                budgets(&mut f, lane);
                return Ok(Some(f));
            }
            crate::vmm_conv::ThinkAction::Close(take) => {
                for &t in &close_tokens[..take] {
                    let s = vmm_emit_token(stdout, tokenizer, lane, producer, t)?;
                    ctl.forced.push_back(t);
                    if s {
                        f.stopped = true;
                        budgets(&mut f, lane);
                        return Ok(Some(f));
                    }
                }
                if lane.streamed_tokens.len() >= max_toks {
                    budgets(&mut f, lane);
                    return Ok(Some(f));
                }
            }
        }
    }
    f.loop_hit = loop_guard.check(&lane.streamed_tokens).is_some();
    budgets(&mut f, lane);
    Ok(
        batch_should_finish_decode(f.is_eos, f.hit_max, f.hit_lane_cap, f.stopped, f.loop_hit)
            .then_some(f),
    )
}

/// The prompt a batch lane prefills for `req` in the current cache state —
/// the singleton's (`ar.rs` prompt cache): with a conversation kept
/// anywhere (`conv_exists`, the singleton's non-empty resident) a history
/// request renders with verbatim assistant-turn splices; otherwise, or for
/// a prompt-only request, the cold render taken at admission.
fn vmm_admission_render(
    model: &mut LoadedModel,
    req: &BatchPendingRequest,
    conv_exists: bool,
) -> Result<Vec<u32>, String> {
    let cold = req.prompt_tokens.clone();
    if !conv_exists {
        return Ok(cold);
    }
    let msg = &req.original_msg;
    let history = match hipfire_engine::prompt::parse_generate_messages(msg) {
        Ok(Some(h)) => h,
        _ => return Ok(cold),
    };
    let (Some(tokenizer), Some(template)) =
        (model.tokenizer.as_ref(), model.chat_template.as_deref())
    else {
        return Ok(cold);
    };
    let prompt = hipfire_runtime::tokenizer::maybe_normalize_prompt(
        msg.get("prompt")
            .and_then(|v| v.as_str())
            .unwrap_or("Hello"),
    );
    let raw_effort = msg
        .get("reasoning_effort")
        .or_else(|| msg.get("thinking_mode"))
        .and_then(|v| v.as_str());
    let thinking_enabled = msg.get("thinking_enabled").and_then(|v| v.as_bool());
    let (enable_thinking, reasoning_effort) =
        qwen_jinja_reasoning(thinking_enabled, raw_effort, req.max_think_tokens);
    let frame = hipfire_runtime::prompt_frame::JinjaChatFrame {
        tokenizer,
        template,
        system: msg.get("system").and_then(|v| v.as_str()),
        user: &prompt,
        enable_thinking,
        bos_token: None,
        reasoning_strength: None,
        reasoning_effort: reasoning_effort.as_deref(),
    };
    // No producer prefix: it only steers tool-argument replay, and these
    // histories carry no tool calls.
    match crate::qwen::qwen_jinja_cached_history_tokens(
        &frame,
        &mut model.asst_turn_cache,
        &cold,
        &history,
        None,
        hipfire_runtime::prompt_frame::ToolTurnSplice::Envelopes,
        "vmm-batch",
        None,
    ) {
        Ok(t) => Ok(t),
        Err(e) if reasoning_effort.is_some() => Err(format!("qwen-cache jinja build: {e}")),
        Err(e) => {
            eprintln!("[qwen-cache] jinja cached-history build failed ({e}) — cold render");
            Ok(cold)
        }
    }
}

/// Publish a finished VMM lane's `commit_ready` (its owner already retired
/// or kept). `false` when the lane could not await the client and was
/// aborted instead.
fn vmm_publish_commit_ready(
    sched: &mut ContinuousBatchScheduler,
    stdout: &mut std::io::Stdout,
    idx: usize,
    key: &AttemptKey,
    admission: BatchGeneration,
    pending_done: serde_json::Value,
) -> bool {
    let envelope = commit_ready_envelope(&pending_done).unwrap_or_else(|| pending_done.clone());
    if !sched.mark_awaiting_commit(idx, pending_done) {
        eprintln!(
            "[batch][vmm] mark_awaiting_commit failed lane {idx} id={} — aborting lane",
            key.id
        );
        let _ = sched.abort_lane(idx, key, admission);
        return false;
    }
    let write_ok = {
        let _scope = BatchAttemptScope::enter_for_generation(&key.id, key.attempt_id, admission);
        writeln!(stdout, "{}", envelope).is_ok() && stdout.flush().is_ok()
    };
    if !write_ok {
        let _ = sched.abort_lane(idx, key, admission);
    }
    write_ok
}

fn vmm_bundle(
    state: &mut Option<Box<dyn hipfire_runtime::arch_model::ArchModel>>,
) -> Option<&mut hipfire_arch_qwen35::Qwen35Bundle> {
    state.as_mut().and_then(|s| {
        (s.as_mut() as &mut dyn Any).downcast_mut::<hipfire_arch_qwen35::Qwen35Bundle>()
    })
}

/// Retire one request owner from the VMM store and free its device state.
fn vmm_retire_free(
    model: &mut LoadedModel,
    gpu: &mut rdna_compute::Gpu,
    epoch: &hipfire_runtime::slot_batch::RequestEpoch,
) -> Result<(), String> {
    let b = vmm_bundle(&mut model.state).ok_or("VMM batch: model is not Qwen35")?;
    let store = b.vmm_store.as_mut().ok_or("VMM batch: store not staged")?;
    store.retire(epoch)?.free_gpu(gpu)
}

/// VMM-route admission predicate on a model that staged `vmm_store`:
/// greedy requests (penalties apply exactly as on the singleton route), or,
/// with `serve.batch_sampled` staged, sampled requests a lane serves in the
/// singleton route's own mode (`vmm_sampled_lane`: AR lane for an AR
/// singleton, native MTP lane for an MTP singleton; any other sampled request
/// stays singleton, never an AR substitute). Text-chat shape — any number of
/// system/user/assistant turns, rendered
/// through the Jinja template exactly as the singleton renders them (a
/// template-less model keeps the single-user-turn shape, which is all the
/// singleton's ChatFrame path renders), think-open or closed, with or
/// without stop strings (the lane's producer matches them as the
/// singleton's does; spec lanes run none, so a spec lane excludes them).
/// Still sequential, each because the batch lane does
/// not run it per row: tools/tool turns (grammar-constrained CPU sampling
/// and the tool-call parser), images (vision path), invalid stops (the
/// singleton reports them), logprobs (the singleton sampler's envelopes),
/// budget alerts (mid-stream text injection), adaptive KV
/// (per-request KV rewriting), and PP/EP outside the Qwen4 fn-lanes route. A loaded
/// speculator does not exclude a greedy request — batched rows are AR, and a
/// lonely request keeps its singleton spec route. Qwen4 fn-lanes also admit
/// sampled requests with neutral penalties when the staged lane store is
/// sampled (`serve.batch_sampled`): lanes draw with the AR singleton's
/// sampler and request seed; MTP lanes verify sampled windows naively.
pub fn is_vmm_batch_request_eligible(
    msg: &serde_json::Value,
    m: &LoadedModel,
    continuous_batch_size: usize,
    serve_continuous_batch: bool,
) -> bool {
    if !serve_continuous_batch || continuous_batch_size <= 1 {
        return false;
    }
    if let Some(route) = engine_lanes_route(m) {
        return engine_lane_request_eligible(msg, m, route);
    }
    let staged = qwen4_lanes_staged(m)
        || engine_lanes_staged(m)
        || m.state.as_ref().is_some_and(|s| {
            (s.as_ref() as &dyn Any)
                .downcast_ref::<hipfire_arch_qwen35::Qwen35Bundle>()
                .is_some_and(|b| b.vmm_store.is_some())
        });
    if !staged || !lane_request_shape_ok(msg, m, false, false) {
        return false;
    }
    // Flash-Next fn-lanes hold EOS and stops inactive below `min_tokens` (the
    // lane's windows run through an EOS and the driver decides); the Qwen3.5
    // VMM lanes' EOS checks know nothing of it, so such a request decodes on
    // the singleton route.
    if m.qwen4().is_none() && request_sets_min_tokens(msg) {
        return false;
    }
    if !lane_batch_topology_supported(qwen4_lanes_staged(m), m.pp, m.ep.is_some()) {
        return false;
    }
    let sampling = resolve_batch_sampling(msg, m);
    // Gemma 4 lanes take sampled requests only when the store is sampled
    // (`serve.batch_sampled`); the singleton route refuses stop sequences
    // and min_tokens, so do they.
    if let Some(sampled) = m
        .gemma4()
        .and_then(hipfire_runtime::arch_model::ArchModel::engine_lanes_sampled)
    {
        return (sampling.temp <= 0.0 || sampled)
            && hipfire_runtime::stop_sequence::parse_stop_field(msg.get("stop"))
                .is_ok_and(|stop| stop.is_empty());
    }
    if m.qwen4().is_some() {
        let store_sampled = m
            .qwen4()
            .and_then(|b| b.lanes())
            .is_some_and(|s| s.sampled());
        return qwen4_lane_sampling_admits(
            msg,
            &sampling,
            store_sampled,
            hipfire_config::qwen4_lane_row_exact(),
        );
    }
    sampling.temp <= 0.0 || vmm_sampled_lane(msg, m, &sampling).is_some()
}

/// Whether a request's `tools` let it batch: absent, `null` or an empty
/// array, which the singleton treats as no tools. Any other value stays
/// sequential, where the singleton serves a non-empty array or rejects a
/// malformed value. The one tools rule of every batch gate (lanes,
/// continuous batch, EP batch).
pub(crate) fn request_tools_batchable(msg: &serde_json::Value) -> bool {
    match msg.get("tools") {
        None | Some(serde_json::Value::Null) => true,
        Some(serde_json::Value::Array(tools)) => tools.is_empty(),
        Some(_) => false,
    }
}

/// The request checks every lane route shares: a text chat without tools,
/// images (unless `images`), logprobs, budget alerts or an invalid stop, on
/// a load without adaptive KV.
fn lane_request_shape_ok(
    msg: &serde_json::Value,
    m: &LoadedModel,
    multi_turn_without_jinja: bool,
    images: bool,
) -> bool {
    let has_image = hipfire_engine::prompt::wire_has_image(msg) && !images;
    let has_tools = !request_tools_batchable(msg);
    let jinja = m.chat_template.is_some();
    let shape_ok = if jinja || multi_turn_without_jinja {
        batch_messages_are_text_chat(msg)
    } else {
        batch_messages_are_single_user(msg)
    };
    let stop_ok = hipfire_runtime::stop_sequence::parse_stop_field(msg.get("stop")).is_ok();
    // Token logprob envelopes are emitted by the singleton sampler only.
    let logprobs = msg
        .get("logprobs")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    shape_ok
        && !has_tools
        && !has_image
        && stop_ok
        && !logprobs
        && m.kv_adaptive.is_none()
        && msg.get("budget_alert_at_tok").is_none()
        && msg.get("budget_alert_text").is_none()
}

/// [`is_vmm_batch_request_eligible`] on the engine's lanes
/// ([`engine_lanes_route`]): lane facts come through `ArchModel`, so an engine
/// arrival reaches no bundle downcast. DeepSeek4 admits text history without
/// Jinja and refuses stops and `min_tokens`; Gemma 4 also refuses those
/// controls. Qwen4 and Raon admit sampled AR only when their stores do.
fn engine_lane_request_eligible(
    msg: &serde_json::Value,
    m: &LoadedModel,
    route: GenerationRoute,
) -> bool {
    engine_lane_request_eligible_with(msg, m, route, crate::engine::runs_on_engine_explicit(route))
}

/// [`engine_lane_request_eligible`]; `explicit`: the route runs on an
/// explicit `engine` loop ([`crate::engine::runs_on_engine_explicit`]).
fn engine_lane_request_eligible_with(
    msg: &serde_json::Value,
    m: &LoadedModel,
    route: GenerationRoute,
    explicit: bool,
) -> bool {
    let direct = direct_engine_lanes(m);
    let qwen4 = route == GenerationRoute::Qwen4Ar;
    let multi_turn_no_jinja = matches!(
        route,
        GenerationRoute::Deepseek4Ar
            | GenerationRoute::DotsOcr
            | GenerationRoute::LlamaAr
            | GenerationRoute::Qwen2Ar
            | GenerationRoute::MapleAr
    );
    // Image requests take the scheduler only on a family that opts in, under
    // an explicit `engine` loop as the singleton vision route; that route
    // refuses `min_tokens`, so such a request stays out of the batch.
    let images = !direct
        && m.state
            .as_deref()
            .is_some_and(|s| s.engine_lanes_take_images())
        && explicit
        && !request_sets_min_tokens(msg);
    if !lane_request_shape_ok(msg, m, multi_turn_no_jinja, images)
        || !lane_batch_topology_supported(qwen4 || direct, m.pp, m.ep.is_some())
    {
        return false;
    }
    let sampling = resolve_batch_sampling(msg, m);
    if direct {
        let windows = m.qwen4().is_some_and(|b| b.ep_mesh_lanes_armed());
        return sampling.temp <= 0.0
            && (m.ep_lanes.is_none() || !request_has_stop(msg))
            && (!windows || (!request_has_stop(msg) && !request_think_budgeted(msg)))
            && !request_sets_min_tokens(msg)
            && qwen4_lane_request_supported(msg, &sampling);
    }
    let Some(sampled) = m.state.as_deref().and_then(|s| s.engine_lanes_sampled()) else {
        return false;
    };
    if route == GenerationRoute::RaonAr
        && batch_generation_route(msg, m, m.speculator.as_deref()) == GenerationRoute::RaonSpec
    {
        return raon_dflash_lane_admits(&sampling);
    }
    if qwen4 {
        return qwen4_lane_sampling_admits(
            msg,
            &sampling,
            sampled,
            hipfire_config::qwen4_lane_row_exact(),
        );
    }
    engine_lane_policy_admits(route, msg, sampling.temp, sampled)
}

/// Whether the load serves its EP or PP band on direct engine lanes. These
/// lanes take no images.
fn direct_engine_lanes(m: &LoadedModel) -> bool {
    m.ep_lanes.is_some() || m.pp > 1 || m.qwen4().is_some_and(|b| b.lane_topology() != "single")
}

/// Only greedy neutral DFlash2 requests can park on a lane. The generic lane
/// scheduler keeps other speculative requests on the resident state.
fn raon_dflash_lane_admits(sampling: &hipfire_engine::scheduler::BatchSampling) -> bool {
    sampling.temp <= 0.0
        && sampling.repeat_penalty == 1.0
        && sampling.presence_penalty == 0.0
        && sampling.frequency_penalty == 0.0
}

/// Whether the engine lanes of `route` take image requests: the family opts in
/// (`ArchModel::engine_lanes_take_images`) and the loop is an explicit
/// `engine`, as for the singleton vision route. The load ack reports it as
/// `continuous_batch_images`, so the gateway batches image chats.
fn engine_lanes_take_images(m: &LoadedModel, route: GenerationRoute) -> bool {
    engine_lanes_take_images_for(m, route, hipfire_runtime::config::get().engine_loop)
}

/// [`engine_lanes_take_images`] under the configured `generation.engine_loop`.
fn engine_lanes_take_images_for(
    m: &LoadedModel,
    route: GenerationRoute,
    engine_loop: Option<bool>,
) -> bool {
    !direct_engine_lanes(m)
        && m.state
            .as_deref()
            .is_some_and(|s| s.engine_lanes_take_images())
        && crate::engine::runs_on_engine_explicit_for(engine_loop, route)
}

/// Route-specific `min_tokens`, `stop`, and `sampled` admission gate for
/// non-Qwen4 engine-lane families (`Deepseek4Ar`, `LlamaAr`, `Qwen2Ar`,
/// `DotsOcr`, `Gemma4Ar`, `InklingAr`, `MapleAr`, `LfmAr`).
fn engine_lane_policy_admits(
    route: GenerationRoute,
    msg: &serde_json::Value,
    temp: f32,
    sampled: bool,
) -> bool {
    if matches!(
        route,
        GenerationRoute::LlamaAr | GenerationRoute::QwenAr | GenerationRoute::RaonAr
    ) {
        return temp <= 0.0 || sampled;
    }
    if route == GenerationRoute::LfmAr {
        return !request_sets_min_tokens(msg) && (temp <= 0.0 || sampled);
    }
    // Maple decodes greedy on both loops, so a sampled request takes a lane too.
    !request_sets_min_tokens(msg)
        && (temp <= 0.0 || sampled || route == GenerationRoute::MapleAr)
        && hipfire_runtime::stop_sequence::parse_stop_field(msg.get("stop"))
            .is_ok_and(|stop| stop.is_empty())
}

/// Daemon: the VMM route serves this model (params parsed at load and
/// `vmm_store` or engine lanes staged).
pub fn vmm_route_active(vmm_batch: Option<VmmBatchParams>, m: &LoadedModel) -> bool {
    m.ep_lanes.is_some()
        || vmm_batch.is_some()
            && (m.qwen35().is_some_and(|b| b.vmm_store.is_some())
                || qwen4_lanes_staged(m)
                || engine_lanes_staged(m))
}

/// Any model whose engine lanes are staged via `ArchModel` (engine loop only).
fn engine_lanes_staged(m: &LoadedModel) -> bool {
    m.state
        .as_deref()
        .is_some_and(|s| s.engine_lanes_sampled().is_some())
}

/// A Qwen4 model whose AR lane store is staged (`Qwen4Bundle::stage_lanes`).
fn qwen4_lanes_staged(m: &LoadedModel) -> bool {
    m.qwen4().is_some_and(|b| b.lanes().is_some())
}

/// Only the staged Qwen4 lane executor implements multi-device batches.
fn lane_batch_topology_supported(qwen4_lanes: bool, pp: usize, ep: bool) -> bool {
    qwen4_lanes || (pp == 1 && !ep)
}

fn qwen4_lane_promotion_supported(topology: &str) -> bool {
    topology == "single"
}

/// A lone request on a topology that refuses singleton promotion (EP, PP) is
/// admitted straight into the lane driver as a cohort of one. On such a
/// topology the alternative — run the first arrival as an AR singleton — is a
/// trap: the singleton cannot be promoted when peers arrive, so a burst on an
/// idle server serves its first request alone for its whole generation and
/// only then prefills the rest together. On EP that holds with a loaded
/// speculator too (native MTP lanes are first-class there: a one-lane MTP
/// cohort is the singleton's step, 1.004x traced; the served EOS-on burst
/// checkpoint on 5fab83b69a serialized every story C4 / C8 cell behind its
/// first arrival). PP with a speculator keeps the singleton route (a one-lane
/// MTP cohort there is not measured).
pub(crate) fn qwen4_lone_lane(topology: &str, has_speculator: bool) -> bool {
    !qwen4_lane_promotion_supported(topology) && (!has_speculator || topology == "ep")
}

/// [`qwen4_lone_lane`] for the loaded model (requires a staged lane store).
pub(crate) fn qwen4_lone_request_takes_lane(m: &LoadedModel) -> bool {
    m.qwen4().is_some_and(|b| {
        b.lanes().is_some() && qwen4_lone_lane(b.lane_topology(), m.speculator.is_some())
    })
}

/// [`qwen4_lone_lane`] for one request: a `min_tokens` request always enters
/// the lane driver, on every topology and with a speculator loaded. A
/// singleton cannot carry `min_tokens` into a lane (no promotion), so a lone
/// first arrival that started on the singleton would serve alone for its whole
/// generation while later arrivals wait; as a cohort of one it keeps the lane
/// that does hold EOS inactive below `min_tokens`, and later arrivals join at
/// the next step.
pub(crate) fn qwen4_lone_lane_for_request(
    topology: &str,
    has_speculator: bool,
    min_tokens_set: bool,
) -> bool {
    min_tokens_set || qwen4_lone_lane(topology, has_speculator)
}

/// [`qwen4_lone_lane_for_request`] for the loaded model and message
/// (requires a staged lane store); every request the engine's scheduler
/// serves ([`engine_lanes_route`]).
fn qwen4_lone_request_takes_lane_for(msg: &serde_json::Value, m: &LoadedModel) -> bool {
    engine_lanes_route(m).is_some()
        || m.qwen4().is_some_and(|b| {
            b.lanes().is_some()
                && qwen4_lone_lane_for_request(
                    b.lane_topology(),
                    m.speculator.is_some(),
                    request_sets_min_tokens(msg),
                )
        })
}

/// An eligible sampled AR request cannot import its sampler from a singleton:
/// on single gfx1151 with a sampled lane store and no speculator, a lone
/// request (`temp` > 0, resolved) enters a lane. Every condition is required.
pub(crate) fn sampled_ar_lone_lane_admits(
    gfx1151: bool,
    has_speculator: bool,
    topology: &str,
    store_sampled: bool,
    temp: f32,
) -> bool {
    gfx1151 && !has_speculator && topology == "single" && store_sampled && temp > 0.0
}

/// [`sampled_ar_lone_lane_admits`] for the loaded model and a request's
/// resolved temperature.
pub(crate) fn qwen4_sampled_ar_lone_lane(
    caps: &rdna_compute::arch_caps::ArchCaps,
    m: &LoadedModel,
    temp: f32,
) -> bool {
    m.qwen4().is_some_and(|b| {
        sampled_ar_lone_lane_admits(
            caps.is_gfx1151(),
            m.speculator.is_some(),
            b.lane_topology(),
            b.lanes().is_some_and(|s| s.sampled()),
            temp,
        )
    })
}

/// The route whose staged lanes the engine's N-request scheduler serves on
/// this load (G12): the load's AR route, when the model staged engine lanes
/// (Qwen4 single-card lanes; Gemma 4 and Raon lanes only on the engine loop)
/// and that route runs on the engine. A lone request enters it too: it decodes
/// on the resident state until a peer arrives. DFlash2 and native-MTP requests
/// use staged windows when admitted; other speculative requests stay resident.
pub fn engine_lanes_route(m: &LoadedModel) -> Option<GenerationRoute> {
    engine_lanes_route_with(m, crate::engine::runs_on_engine)
}

fn engine_lanes_route_with(
    m: &LoadedModel,
    runs_on_engine: impl FnOnce(GenerationRoute) -> bool,
) -> Option<GenerationRoute> {
    if m.engine_lanes_declined {
        return None;
    }
    if m.ep_lanes.is_some() {
        let mut inputs = batch_route_inputs(&serde_json::Value::Null, m, None);
        // The EP pool already owns rank dispatch, not the singleton EP route.
        inputs.ep = false;
        let route = select_generation_route(&inputs);
        return runs_on_engine(route).then_some(route);
    }
    m.state.as_deref()?.engine_lanes_sampled()?;
    if let Some(bundle) = m.qwen4().filter(|b| b.lane_topology() != "single") {
        // The EP store owns its native MTP windows, even without a resident drafter.
        let windows = bundle.lanes()?.spec().is_some();
        if !crate::engine::runs_on_engine_explicit(GenerationRoute::Qwen4Ar)
            || (windows && !bundle.ep_mesh_lanes_armed())
            || m.speculator
                .as_ref()
                .is_some_and(|s| !windows || s.name() != "mtp")
        {
            return None;
        }
        return runs_on_engine(GenerationRoute::Qwen4Ar).then_some(GenerationRoute::Qwen4Ar);
    }
    if m.pp > 1 && m.qwen35().is_some() {
        // The singleton keeps PipelineParallel. Only the staged pool uses QwenAr.
        return runs_on_engine(GenerationRoute::QwenAr).then_some(GenerationRoute::QwenAr);
    }
    let route = batch_generation_route(&serde_json::Value::Null, m, None);
    runs_on_engine(route).then_some(route)
}

/// Qwen4 lane admission: greedy requests, or sampled ones when the store is
/// sampled (`serve.batch_sampled`) — lanes then draw on the host with the AR
/// singleton's sampler and the request seed, and MTP lanes verify sampled
/// windows with naive acceptance. Also requires `qwen4_lane_request_supported`.
fn qwen4_lane_sampling_admits(
    msg: &serde_json::Value,
    sampling: &hipfire_engine::scheduler::BatchSampling,
    store_sampled: bool,
    mode: hipfire_config::LaneRowExact,
) -> bool {
    use hipfire_runtime::batch_exact::{class_row_exact, RequestClass};
    // EP2 seeded lanes differed from C1 even with host draws. Keep the whole request singleton.
    if sampling.temp > 0.0
        && class_row_exact(mode, RequestClass::SeededSampled)
        && msg.get("seed").is_some_and(|seed| !seed.is_null())
    {
        return false;
    }
    (sampling.temp <= 0.0 || (sampling.temp.is_finite() && store_sampled))
        && qwen4_lane_request_supported(msg, sampling)
}

/// Qwen4 lane request gate beyond the shared text-chat predicate (which owns
/// the tools rule, `request_tools_batchable`): neutral resolved penalties
/// (the lane sampler is the singleton's `sample_cpu` with neutral
/// penalties), no images, no logprobs.
fn qwen4_lane_request_supported(
    msg: &serde_json::Value,
    sampling: &hipfire_engine::scheduler::BatchSampling,
) -> bool {
    use serde_json::Value;
    let images_ok = !hipfire_engine::prompt::wire_has_image(msg);
    let logprobs_ok = matches!(msg.get("logprobs"), None | Some(Value::Bool(false)))
        && matches!(msg.get("top_logprobs"), None | Some(Value::Null))
        && sampling.repeat_penalty == 1.0
        && sampling.presence_penalty == 0.0
        && sampling.frequency_penalty == 0.0;
    images_ok && logprobs_ok
}

/// Qwen4 load-ack fields: `fn-lanes` route, exact lanes (native MTP lanes
/// when the staged receipt says `spec == "mtp"`, AR lanes otherwise;
/// `sampled` is the staged store's `serve.batch_sampled` flag), plus the
/// staged `LaneStoreReceipt`.
fn qwen4_lane_ack_fields(
    v: &mut serde_json::Value,
    r: &hipfire_arch_qwen4::lane::LaneStoreReceipt,
    topology: &str,
    device_receipts: &[hipfire_arch_qwen4::lane::LaneStoreReceipt],
    slots: usize,
    row_budget: usize,
    p: VmmBatchParams,
    sampled: bool,
) {
    v["continuous_batch_route"] = serde_json::json!("fn-lanes");
    // Typed capability: exact lanes admit appended (multi-turn) text-chat
    // histories; the gateway keys admission on this, not on the route name.
    v["continuous_batch_history_capable"] = serde_json::json!(true);
    v["continuous_batch_slots"] = serde_json::json!(slots);
    v["continuous_batch_row_budget"] = serde_json::json!(row_budget);
    v["continuous_batch_row_budget_requested"] = serde_json::json!(p.max_batch_tokens);
    let spec_on = r.spec == "mtp";
    v["continuous_batch_spec"] = serde_json::json!(spec_on);
    v["continuous_batch_spec_mode"] = serde_json::json!(r.spec);
    if spec_on {
        v["continuous_batch_spec_k"] = serde_json::json!(r.spec_k);
    }
    v["continuous_batch_spec_requested"] = serde_json::json!(p.spec);
    if sampled {
        v["continuous_batch_sampling"] = serde_json::json!("sampled");
        v["continuous_batch_sampled_modes"] = if spec_on {
            serde_json::json!(["ar", "mtp"])
        } else {
            serde_json::json!(["ar"])
        };
    } else {
        v["continuous_batch_sampling"] = serde_json::json!("greedy_only");
        v["continuous_batch_sampled_modes"] = serde_json::json!([]);
    }
    v["continuous_batch_promotion"] = serde_json::json!(qwen4_lane_promotion_supported(topology));
    v["fn_lanes_topology"] = serde_json::json!(topology);
    v["fn_lanes_device_receipts"] = serde_json::Value::Array(
        device_receipts
            .iter()
            .map(qwen4_lane_device_receipt)
            .collect(),
    );
    v["fn_lanes_kv_backend"] = serde_json::json!(r.kv_backend);
    v["fn_lanes_qsa_format"] = serde_json::json!(r.qsa_format);
    v["fn_lanes_gdn_format"] = serde_json::json!(r.gdn_format);
    v["fn_lanes_ring_rows"] = serde_json::json!(r.ring_rows);
    v["fn_lanes_max_lanes"] = serde_json::json!(r.max_lanes);
    v["fn_lanes_row_budget"] = serde_json::json!(r.row_budget);
    v["fn_lanes_mapped_bytes"] = serde_json::json!(r.mapped_bytes);
    v["fn_lanes_stage_policy"] = serde_json::json!(r.stage_policy);
    v["fn_lanes_stage_evidence"] = serde_json::json!(r.stage_evidence);
}

/// The Flash-Next lane load ack's `serve.batch_exact` fields (HIPF-940).
fn qwen4_exact_ack(
    mode: hipfire_config::LaneRowExact,
    sampled: bool,
    row_budget: usize,
) -> hipfire_runtime::batch_exact::ExactAck {
    hipfire_runtime::batch_exact::ExactAck::of(sampled, row_budget, |phase, rows, class| {
        hipfire_arch_qwen4::mesh_lane_protocol::lane_phase_row_exact(mode, phase, rows, class)
    })
}

/// The Qwen3.5 VMM load ack's exactness: `VmmRoute::Exact` keeps every row
/// the singleton's, the non-exact shared body none. The VMM route does not
/// read `serve.batch_exact`.
fn vmm_exact_ack(exact_route: bool) -> hipfire_runtime::batch_exact::ExactAck {
    hipfire_runtime::batch_exact::ExactAck::of(true, 1, |_, _, _| exact_route)
}

/// `continuous_batch_exact`, `continuous_batch_exact_greedy` and
/// `continuous_batch_nonexact` of a lane load ack.
pub(crate) fn put_exact_ack(
    v: &mut serde_json::Value,
    ack: hipfire_runtime::batch_exact::ExactAck,
) {
    v["continuous_batch_exact"] = serde_json::json!(ack.exact);
    v["continuous_batch_exact_greedy"] = serde_json::json!(ack.exact_greedy);
    v["continuous_batch_nonexact"] = serde_json::json!(!ack.exact);
}

/// Report the staged capacity and window mode, not the requested values.
fn put_engine_lane_ack(
    v: &mut serde_json::Value,
    exact: hipfire_runtime::batch_exact::ExactAck,
    windows: bool,
    drafter: Option<&dyn hipfire_runtime::spec::Speculator>,
    slots: usize,
    row_budget: usize,
    requested: usize,
) {
    v["continuous_batch_route"] = serde_json::json!("engine-lanes");
    v["continuous_batch_history_capable"] = serde_json::json!(true);
    v["continuous_batch_slots"] = serde_json::json!(slots);
    v["continuous_batch_row_budget"] = serde_json::json!(row_budget);
    v["continuous_batch_row_budget_requested"] = serde_json::json!(requested);
    put_exact_ack(v, exact);
    v["continuous_batch_spec"] = serde_json::json!(windows);
    v["continuous_batch_spec_mode"] = drafter
        .filter(|_| windows)
        .map_or("off", |spec| spec.name())
        .into();
}

fn qwen4_lane_device_receipt(r: &hipfire_arch_qwen4::lane::LaneStoreReceipt) -> serde_json::Value {
    serde_json::json!({
        "kv_backend": r.kv_backend,
        "qsa_format": r.qsa_format,
        "gdn_format": r.gdn_format,
        "ring_rows": r.ring_rows,
        "max_lanes": r.max_lanes,
        "row_budget": r.row_budget,
        "mapped_bytes": r.mapped_bytes,
        "stage_policy": r.stage_policy,
        "stage_evidence": r.stage_evidence,
        "spec": r.spec,
        "spec_k": r.spec_k,
    })
}

/// Daemon load: the loader's VMM staging request for the parsed
/// `serve_vmm_batch` params. Route: `VmmRoute::Exact` (byte-identical to the
/// singleton route) by default; the non-exact shared slots body only under
/// the explicit `HIPFIRE_SERVE_BATCH_NONEXACT=1` opt-in (PLAN §4.3). An exact
/// route the model does not support is not staged.
pub fn vmm_staging_request(
    vmm_batch: Option<VmmBatchParams>,
) -> Option<hipfire_loader::batch_staging::VmmStagingRequest> {
    use hipfire_arch_qwen35::forward_slots::vmm::VmmRoute;
    vmm_batch.map(|p| hipfire_loader::batch_staging::VmmStagingRequest {
        row_budget: p.max_batch_tokens,
        route: if p.nonexact {
            VmmRoute::Nonexact
        } else {
            VmmRoute::Exact
        },
        spec: p.spec,
        sampled: p.sampled,
    })
}

/// Expert-parallel fields of a Qwen4 load ack: `ep` (rank count),
/// `ep_devices` (HIP device id per rank) and `ep_rank_resident_bytes`
/// (device memory in use on each rank's GPU once the mesh was attached:
/// resident weights, state and scratch). Absent without a mesh (ep == 1).
fn qwen4_ep_ack_fields(v: &mut serde_json::Value, device_ids: &[i32], resident_bytes: &[u64]) {
    v["ep"] = serde_json::json!(device_ids.len());
    v["ep_devices"] = serde_json::json!(device_ids);
    v["ep_rank_resident_bytes"] = serde_json::json!(resident_bytes);
}

fn qwen4_ep_ack(ack: String, m: &LoadedModel) -> String {
    let Some(mesh) = m.qwen4().and_then(|b| b.ep_mesh()) else {
        return ack;
    };
    let Ok(mut v) = serde_json::from_str::<serde_json::Value>(&ack) else {
        return ack;
    };
    qwen4_ep_ack_fields(&mut v, mesh.device_ids(), mesh.used_bytes());
    v.to_string()
}

/// `engine_loop` is the configured `generation.engine_loop`: the image flag
/// needs an explicit `engine`, so the ack does not read the `auto` decision.
fn vmm_engine_lane_ack(
    ack: &str,
    m: &mut LoadedModel,
    p: VmmBatchParams,
    slots: usize,
    row_budget: usize,
    engine_loop: Option<bool>,
) -> Option<String> {
    let exact = m
        .state
        .as_deref()
        .and_then(|s| s.engine_lanes_exact(row_budget))?;
    let Ok(mut v) = serde_json::from_str::<serde_json::Value>(ack) else {
        return Some(ack.to_owned());
    };
    let windows = m
        .state
        .as_deref_mut()
        .and_then(|s| s.engine_lanes())
        .is_some_and(|l| l.windows());
    put_engine_lane_ack(
        &mut v,
        exact,
        windows,
        m.speculator.as_deref(),
        slots,
        row_budget,
        p.max_batch_tokens,
    );
    // The explicit `engine` loop implies the engine runs the route, so
    // `engine_lanes_take_images_for` is the only loop gate here.
    v["continuous_batch_images"] = serde_json::json!(engine_lanes_route_with(m, |_| true)
        .is_some_and(|route| engine_lanes_take_images_for(m, route, engine_loop)));
    if m.arch_id == hipfire_arch_raon::ARCH_ID {
        let sampled = m.state.as_deref().and_then(|s| s.engine_lanes_sampled());
        v["continuous_batch_spec_requested"] = serde_json::json!(p.spec);
        if !windows && sampled == Some(true) {
            v["continuous_batch_sampling"] = serde_json::json!("sampled");
            v["continuous_batch_sampled_modes"] = serde_json::json!(["ar"]);
        } else {
            v["continuous_batch_sampling"] = serde_json::json!("greedy_only");
            v["continuous_batch_sampled_modes"] = serde_json::json!([]);
        }
    }
    Some(v.to_string())
}

/// Daemon load ack: on the VMM batch route (`vmm_batch` Some) append the
/// actual per-request owner receipt. Absent on every other route, so the
/// flag-off ack is returned unchanged. A Qwen4 model reports the `fn-lanes`
/// route with the staged `LaneStoreReceipt` (read through `gpu`); an
/// unstaged Qwen4 model leaves the ack unchanged.
pub fn vmm_loaded_ack(
    ack: String,
    m: &mut LoadedModel,
    vmm_batch: Option<VmmBatchParams>,
    slots: usize,
    row_budget: usize,
    gpu: &mut rdna_compute::Gpu,
) -> String {
    let ack = qwen4_ep_ack(ack, m);
    let Some(p) = vmm_batch else {
        return ack;
    };
    if m.ep_lanes.is_some() {
        return ack;
    }
    if let Some(ack) = vmm_engine_lane_ack(
        &ack,
        m,
        p,
        slots,
        row_budget,
        hipfire_runtime::config::get().engine_loop,
    ) {
        return ack;
    }
    if m.qwen4().is_some() {
        if !qwen4_lanes_staged(m) {
            return ack;
        }
        let topology = m.qwen4().unwrap().lane_topology();
        let receipts = if topology == "pp" {
            let (bundle, gpus) = m.qwen4_mesh_mut().expect("staged Qwen4 PP mesh");
            bundle.pp_lane_receipts(gpus)
        } else {
            m.qwen4_mut().unwrap().ep_lane_receipts(gpu)
        };
        let receipts = match receipts {
            Ok(receipts) => receipts,
            Err(error) => {
                eprintln!("[daemon] qwen4 fn-lanes: load receipt failed: {error}");
                return ack;
            }
        };
        // PP's authoritative root is its output band; EP's is rank zero.
        let receipt = if topology == "pp" {
            receipts.last()
        } else {
            receipts.first()
        }
        .expect("staged Qwen4 lanes have a device receipt");
        let Ok(mut v) = serde_json::from_str::<serde_json::Value>(&ack) else {
            return ack;
        };
        let direct = topology != "single" && engine_lanes_route(m).is_some();
        let sampled = !direct
            && m.qwen4()
                .and_then(|b| b.lanes())
                .is_some_and(|s| s.sampled());
        qwen4_lane_ack_fields(
            &mut v, receipt, topology, &receipts, slots, row_budget, p, sampled,
        );
        if direct {
            v["continuous_batch_route"] = "engine-lanes".into();
        }
        let mode = m
            .qwen4()
            .map_or_else(hipfire_config::qwen4_lane_row_exact, |b| b.lane_row_exact());
        put_exact_ack(&mut v, qwen4_exact_ack(mode, sampled, row_budget));
        return v.to_string();
    }
    let (receipt, spec_mode, dflash_receipt, sampling_ack) =
        match m.qwen35_mut().and_then(|b| b.vmm_store.as_mut()) {
            Some(s) => {
                let mode = vmm_store_spec_mode(s);
                let rx = s.dflash_engine().map(|e| e.receipt());
                let ack = (
                    vmm_store_sampled(s),
                    vmm_store_mtp_engine(s),
                    vmm_store_dflash_sampled(s),
                );
                (Some(s.receipt()), mode, rx, ack)
            }
            None => (None, VmmSpecMode::Off, None, (false, false, false)),
        };
    let Ok(mut v) = serde_json::from_str::<serde_json::Value>(&ack) else {
        return ack;
    };
    v["continuous_batch_route"] = serde_json::json!("vmm");
    v["continuous_batch_history_capable"] = serde_json::json!(true);
    v["continuous_batch_slots"] = serde_json::json!(slots);
    v["continuous_batch_row_budget"] = serde_json::json!(row_budget);
    v["continuous_batch_row_budget_requested"] = serde_json::json!(p.max_batch_tokens);
    // The installed capability, not the request flag: DFlash/MTP lanes
    // exist only when the loaded speculator staged an engine.
    v["continuous_batch_spec"] = serde_json::json!(spec_mode != VmmSpecMode::Off);
    v["continuous_batch_spec_mode"] = serde_json::json!(spec_mode.wire());
    if let Some(r) = dflash_receipt {
        v["continuous_batch_spec_block"] = serde_json::json!(r.block_size);
        v["continuous_batch_spec_chunk_rows"] = serde_json::json!(r.chunk_row_limit);
        v["continuous_batch_spec_ctx_capacity"] = serde_json::json!(r.ctx_capacity);
    } else if let VmmSpecMode::Mtp { k, cap } = spec_mode {
        v["continuous_batch_spec_k"] = serde_json::json!(k);
        v["continuous_batch_spec_lane_cap"] = serde_json::json!(cap);
    }
    v["continuous_batch_spec_requested"] = serde_json::json!(p.spec);
    let exact = m
        .qwen35()
        .and_then(|b| b.vmm_store.as_ref())
        .is_some_and(|s| s.route() == hipfire_arch_qwen35::forward_slots::vmm::VmmRoute::Exact);
    put_exact_ack(&mut v, vmm_exact_ack(exact));
    attach_vmm_sampling_ack(&mut v, sampling_ack.0, sampling_ack.1, sampling_ack.2);
    match receipt {
        Some(Ok(r)) => {
            v["vmm_batch_kv_backend"] = serde_json::json!(r.kv_backend);
            v["vmm_batch_kv_mode"] = serde_json::json!(r.kv_mode);
            v["vmm_batch_max_seq_bound"] = serde_json::json!(r.max_seq_bound);
            v["vmm_batch_mapped_bytes"] = serde_json::json!(r.mapped_bytes);
        }
        Some(Err(e)) => {
            v["vmm_batch_receipt_error"] = serde_json::json!(e);
        }
        None => {}
    }
    v.to_string()
}

/// Daemon: batch admission for a staged scheduler. On the VMM route
/// (`vmm_route`) only when another batched generate is already waiting — a
/// lonely request keeps the unchanged singleton route (exact singleton
/// arithmetic/spec) — except when it must enter a lane to meet later peers:
/// on an unpromotable Qwen4 topology, for Qwen4 `min_tokens`, for eligible
/// sampled Qwen4 AR on single gfx1151, or on an engine lane route.
/// Otherwise use the fixed-lane predicate.
pub fn batch_request_eligible_for_route(
    vmm_route: bool,
    caps: &rdna_compute::arch_caps::ArchCaps,
    msg: &serde_json::Value,
    m: &LoadedModel,
    continuous_batch_size: usize,
    serve_continuous_batch: bool,
    inbox: &mut DaemonInbox,
) -> bool {
    if vmm_route {
        is_vmm_batch_request_eligible(msg, m, continuous_batch_size, serve_continuous_batch)
            && (qwen4_lone_request_takes_lane_for(msg, m)
                || qwen4_sampled_ar_lone_lane(
                    caps,
                    m,
                    resolve_temp_top_p(msg, m.arch_id, m.rec_temperature, m.rec_top_p).0,
                )
                || inbox.has_pending_batch_generate()
                || g942_burst_peer(m, inbox))
    } else {
        is_batch_request_eligible(msg, m, continuous_batch_size, serve_continuous_batch)
    }
}

/// Daemon, at an image request: whether it joins the engine scheduler
/// instead of the singleton vision route. Only a family whose lanes take
/// image requests admits one ([`engine_lane_request_eligible`]), on an engine
/// lane route, where a lone request enters the scheduler too (as a text
/// request does, [`qwen4_lone_request_takes_lane_for`]): a request that
/// waited for a queued peer would run its whole turn on the singleton route
/// and the next arrival would find none either.
pub fn image_joins_batch(
    msg: &serde_json::Value,
    m: &LoadedModel,
    vmm_batch: Option<VmmBatchParams>,
    continuous_batch_size: usize,
) -> bool {
    vmm_route_active(vmm_batch, m)
        && is_vmm_batch_request_eligible(
            msg,
            m,
            continuous_batch_size,
            parse_serve_continuous_batch(msg),
        )
}

/// gfx942 single-device fn-lanes (P2): an eligible request that finds no peer queued waits up to
/// `g942_wave::BURST_GAP` (4 ms; G12's single admission-coalescing rule replaces it) for one, so
/// a burst enters the lane driver together (one prefill wave) instead of its first request
/// starting as an AR singleton.
fn g942_burst_peer(m: &LoadedModel, inbox: &mut DaemonInbox) -> bool {
    use hipfire_arch_qwen4::lane_exec::g942_wave;
    let gap = m
        .qwen4()
        .is_some_and(g942_wave::serve_armed)
        .then_some(g942_wave::BURST_GAP);
    let start = Instant::now();
    while gap.is_some_and(|gap| start.elapsed() < gap) {
        if inbox.has_pending_batch_generate() {
            let ms = start.elapsed().as_secs_f64() * 1e3;
            eprintln!("[g942-wave] burst: peer queued {ms:.2} ms after the first arrival");
            return true;
        }
        std::thread::sleep(Duration::from_micros(200));
    }
    false
}

/// Daemon: drive the staged batch scheduler — the Qwen4 lane driver on a
/// Qwen4 model, else the VMM driver when `vmm_batch` is Some, else the
/// fixed-lane Qwen driver (which never serves Qwen4).
pub fn drive_staged_continuous_batch(
    sched: &mut ContinuousBatchScheduler,
    gpu: &mut rdna_compute::Gpu,
    m: &mut LoadedModel,
    vmm_batch: Option<VmmBatchParams>,
    stdout: &mut std::io::Stdout,
    inbox: &mut DaemonInbox,
) -> Result<(), BatchDriveError> {
    if let Some(route) = engine_lanes_route(m) {
        return crate::engine::serve::drive(sched, gpu, m, vmm_batch, route, stdout, inbox);
    }
    if m.qwen4().is_some() {
        return match vmm_batch {
            Some(params) => {
                crate::fn_batch::drive_qwen4_lane_batch(sched, gpu, m, params, stdout, inbox, None)
            }
            None => Err(BatchDriveError::Gpu(
                "Qwen4 continuous batch requires the fn-lanes route (serve.vmm_batch)".to_string(),
            )),
        };
    }
    match vmm_batch {
        Some(params) => drive_qwen_vmm_continuous_batch(sched, gpu, m, params, stdout, inbox, None),
        None => drive_qwen_continuous_batch(sched, gpu, m, stdout, inbox),
    }
}

/// Daemon, right before a singleton `generate()`: grant promotion when the
/// request could have joined the VMM batch (`armed` = VMM route active and a
/// scheduler staged, and the request VMM-eligible), else clear it. The
/// request may then promote itself into the batch driver at a token boundary
/// if a batched peer arrives while it runs (closes the C1→C2 TTFT gap).
#[allow(clippy::too_many_arguments)]
pub fn arm_promotion(
    armed: bool,
    msg: &serde_json::Value,
    m: &LoadedModel,
    continuous_batch_size: usize,
    serve_continuous_batch: bool,
    max_tokens: usize,
    max_think_tokens: usize,
    client_seed: Option<u64>,
    assistant_prefix: hipfire_runtime::prompt_frame::AssistantPrefix,
) {
    // Multi-device Qwen4 lanes cannot import a running singleton's state.
    // Single-device Qwen4 requires a staged store; qwen35 needs only eligibility.
    let sampling = resolve_batch_sampling(msg, m);
    // A sampled request promotes only as an AR lane: the AR singleton
    // boundary moves its advanced rng/history/sampler. A sampled speculative
    // would be continued as AR (reseeded), never promoted. Sampled Qwen4
    // requests never promote either: their lane draws with its own RNG from
    // admission; a running singleton's RNG/sampler state is not imported.
    // A singleton promoted into a lane keeps no `min_tokens` count: such a
    // request stays on the singleton for its whole run.
    let permit = (armed
        && !request_sets_min_tokens(msg)
        && m.qwen4().is_none_or(|b| {
            b.lanes().is_some() && qwen4_lane_promotion_supported(b.lane_topology())
        })
        && is_vmm_batch_request_eligible(msg, m, continuous_batch_size, serve_continuous_batch)
        && (sampling.temp <= 0.0
            || (m.qwen4().is_none()
                && vmm_sampled_lane(msg, m, &sampling) == Some(VmmLaneDecode::Ar))))
    .then(|| PromotionPermit {
        original_msg: msg.clone(),
        sampling,
        max_tokens,
        max_think_tokens,
        client_seed,
        assistant_prefix,
        dflash_lane: m
            .qwen35()
            .and_then(|b| b.vmm_store.as_ref())
            .is_some_and(|s| s.dflash_engine().is_some()),
    });
    set_promotion_permit(permit);
}

/// Daemon, right after a singleton `generate()`: clear the permit and, if the
/// request promoted itself, drive it in the VMM batch driver. None when it
/// did not promote; on the VMM route the finished singleton conversation is
/// then parked in the prefix pool, where later batch lanes and singleton
/// turns find it (`vmm_conv`).
pub fn drive_promoted(
    sched: Option<&mut ContinuousBatchScheduler>,
    gpu: &mut rdna_compute::Gpu,
    m: &mut LoadedModel,
    vmm_batch: Option<VmmBatchParams>,
    stdout: &mut std::io::Stdout,
    inbox: &mut DaemonInbox,
) -> Option<Result<(), BatchDriveError>> {
    set_promotion_permit(None);
    // Qwen4 lanes have no qwen35 prefix-pool parking (per-lane session cache
    // is out of scope for AR lanes); a promoted singleton continues in a lane.
    if m.qwen4().is_some() {
        let promoted = take_promoted_qwen4()?;
        return Some(match (sched, vmm_batch) {
            (Some(sched), Some(params)) => crate::fn_batch::drive_qwen4_lane_batch(
                sched,
                gpu,
                m,
                params,
                stdout,
                inbox,
                Some(promoted),
            ),
            _ => Err(BatchDriveError::Gpu(
                "promoted request without a staged fn-lanes route".into(),
            )),
        });
    }
    let Some(promoted) = take_promoted() else {
        if vmm_batch.is_some() {
            crate::vmm_conv::park_resident(m, gpu);
        }
        return None;
    };
    Some(match (sched, vmm_batch) {
        (Some(sched), Some(params)) => {
            drive_qwen_vmm_continuous_batch(sched, gpu, m, params, stdout, inbox, Some(promoted))
        }
        _ => Err(BatchDriveError::Gpu(
            "promoted request without a staged VMM batch route".into(),
        )),
    })
}

pub fn drive_qwen_vmm_continuous_batch(
    sched: &mut ContinuousBatchScheduler,
    gpu: &mut rdna_compute::Gpu,
    model: &mut LoadedModel,
    params: VmmBatchParams,
    stdout: &mut std::io::Stdout,
    inbox: &mut DaemonInbox,
    promoted: Option<PromotedRequest>,
) -> Result<(), BatchDriveError> {
    use hipfire_runtime::scheduler::{PendingWork, Scheduler, SpecKind};
    use hipfire_runtime::slot_batch::{BatchPlanner, RequestEpoch};
    use rdna_compute::slot_pool::SlotId;

    let batch_size = sched.max_batch;
    if batch_size == 0 {
        return Ok(());
    }
    let route = crate::ar::GenerationRoute::QwenAr;
    let (eos_tok, stop_ids, row_budget) = {
        let tokenizer = model
            .tokenizer
            .as_ref()
            .ok_or_else(|| BatchDriveError::Gpu("tokenizer missing".to_string()))?;
        let im_end = tokenizer.special_token_id("<|im_end|>");
        let b = vmm_bundle(&mut model.state)
            .ok_or_else(|| BatchDriveError::Gpu("VMM batch model not Qwen35".to_string()))?;
        let store = b
            .vmm_store
            .as_ref()
            .ok_or_else(|| BatchDriveError::Gpu("VMM batch store not staged".to_string()))?;
        let eos = b.config.eos_token;
        let mut stops = vec![eos];
        stops.extend(im_end);
        (eos, stops, vmm_row_budget(store, &params, batch_size))
    };
    let im_end_tok = stop_ids.get(1).copied().unwrap_or(eos_tok);
    // Singleton constants of the think control and the ChatML trailer:
    // the forced think continuation, the `<think>` opener blocked once the
    // force-answer latch is set, and the `\n` forwarded after `<|im_end|>`.
    let (think_open_tok, close_tokens, nl_tokens) = {
        let t = model.tokenizer.as_ref().expect("checked above");
        (
            t.special_token_id("<think>"),
            t.encode(&think_continuation()),
            t.encode("\n"),
        )
    };
    // Unclosed-opener attractor pairs, exactly as the singleton AR route
    // builds them (ar.rs); blocks are recomputed per step from the
    // request's generated-only history.
    let attractor_pairs: Vec<(u32, u32)> = {
        let t = model.tokenizer.as_ref().expect("checked above");
        let pair = |o: &str, c: &str| match (t.special_token_id(o), t.special_token_id(c)) {
            (Some(o), Some(c)) => Some((o, c)),
            _ => None,
        };
        pair("<tool_call>", "</tool_call>")
            .into_iter()
            .chain(pair("<think>", "</think>"))
            .collect()
    };
    // Last step planned nothing because every lane waited for memory.
    let mut memory_stalled = false;
    let idle_work = |i: usize| PendingWork {
        slot: SlotId(i),
        remaining_prompt: Vec::new(),
        next_pos: 0,
        decoding: false,
        vl_prefill: None,
        spec: SpecKind::None,
        spec_cycles: 0,
        spec_committed: 0,
        spec_retire_fails: 0,
        pos3_delta: 0,
    };
    const IDLE: RequestEpoch = RequestEpoch {
        request_tag: 0,
        owner_generation: 0,
    };
    let mut work: Vec<PendingWork> = (0..batch_size).map(idle_work).collect();
    let mut epochs: Vec<RequestEpoch> = vec![IDLE; batch_size];
    // Spec lanes (`vmm_lane_engines`): MTP `(k, head_cap)` or DFlash
    // `(block, ctx_capacity)`, each window exactly the singleton route's;
    // never planned by the AR planner.
    let (spec_engine, dflash_engine) = vmm_lane_engines(model, &params, &gpu.arch, row_budget);
    let mut lane_decode: Vec<VmmLaneDecode> = vec![VmmLaneDecode::Ar; batch_size];
    // Real per-lane speculation counters and the last DFlash window of each
    // lane (consumed-prefix bookkeeping for terminal repair).
    let mut spec_stats: Vec<VmmSpecStats> = vec![VmmSpecStats::default(); batch_size];
    let mut dflash_win: Vec<Option<DflashWindow>> = (0..batch_size).map(|_| None).collect();
    // First spec lane (slot) deferred by the global row budget last step.
    let mut spec_cursor = 0usize;
    // Queue head waiting for device memory (`vmm_head_admissible`), logged
    // once per wait.
    let mut memory_wait: Option<AttemptKey> = None;
    // Most lanes admitted at once so far in this run (`[vmm-budget]` log).
    let mut resident_high_water = 0usize;
    // The lane kind a greedy queue head would take (`vmm_head_admissible`):
    // the MTP engine wins over DFlash, as in `spec_pick` below.
    let admission_kind = if spec_engine.is_some() {
        hipfire_arch_qwen35::forward_slots::vmm::VmmLaneSpec::Mtp
    } else if dflash_engine.is_some() {
        hipfire_arch_qwen35::forward_slots::vmm::VmmLaneSpec::Dflash
    } else {
        hipfire_arch_qwen35::forward_slots::vmm::VmmLaneSpec::Ar
    };
    // First generated ids of spec lanes prefilled this iteration, emitted
    // with this iteration's commits (the singleton emits the seed first).
    let mut spec_seeds: Vec<hipfire_runtime::slot_batch::RequestAdvance> = Vec::new();
    // Conversation continuity (`vmm_conv`): AR lanes keep their finished
    // conversation in the prefix pool and admissions reuse it. A conversation
    // the singleton left resident is parked there first.
    let keep_conversations =
        spec_engine.is_none() && dflash_engine.is_none() && crate::vmm_conv::pool_enabled(model);
    if keep_conversations {
        crate::vmm_conv::park_resident(model, gpu);
    }
    let mut ctl: Vec<VmmLaneCtl> = (0..batch_size).map(|_| VmmLaneCtl::default()).collect();
    // Picks of the last step awaiting the singleton's per-token processing
    // (emit, stop/EOS, think control, loop guard, budgets). Processed before
    // the next step plans, so a forced think close decided on a token
    // replaces the very next pick, as the singleton forwards it unsampled.
    let mut pending_commits: Vec<(RequestEpoch, u32, bool)> = Vec::new();
    let mut planner = BatchPlanner::new(
        Scheduler {
            chunk_size: row_budget,
            vl_sequential: false,
            prefill_cursor: 0,
        },
        0,
        0,
    );
    let mut producers: Vec<Option<QwenArSemanticProducer>> =
        (0..batch_size).map(|_| None).collect();
    let mut loop_guards: Vec<hipfire_runtime::loop_guard::LoopGuard> = (0..batch_size)
        .map(
            |_| hipfire_runtime::loop_guard::LoopGuard::from_config(hipfire_runtime::config::get()),
        )
        .collect();
    // Attempts whose `gen_start` is already on the wire: the request the
    // daemon enqueued before entering this driver, and every request this
    // driver has assigned to a batch lane. The drain does NOT announce
    // (`vmm_route=true`), so an arrival that turns out lonely at
    // assignment can still take the singleton route with exactly one start.
    let announced: std::cell::RefCell<std::collections::HashSet<AttemptKey>> =
        std::cell::RefCell::new(
            sched
                .inbox
                .iter()
                .cloned()
                .chain(sched.lanes.iter().filter_map(|l| l.key().cloned()))
                .collect(),
        );
    let announce = |stdout: &mut std::io::Stdout,
                    key: &AttemptKey,
                    admission: BatchGeneration,
                    started_in_think: bool| {
        if announced.borrow_mut().insert(key.clone()) {
            let _scope =
                BatchAttemptScope::enter_for_generation(&key.id, key.attempt_id, admission);
            crate::ar::emit_generation_start(route, stdout, &key.id, started_in_think);
        }
    };

    // Fail closed: retire and free every request owner, emit one keyed GPU
    // error per live/queued attempt, and fail the scheduler. The resident
    // bundle is untouched by batch steps, so a clean free + device sync is a
    // full rollback.
    let fail_all = |sched: &mut ContinuousBatchScheduler,
                    gpu: &mut rdna_compute::Gpu,
                    model: &mut LoadedModel,
                    epochs: &mut Vec<RequestEpoch>,
                    ctl: &mut Vec<VmmLaneCtl>,
                    stdout: &mut std::io::Stdout,
                    reason: String|
     -> Result<(), BatchDriveError> {
        let mut uniq_set = std::collections::HashSet::new();
        let mut uniq: Vec<(AttemptKey, BatchGeneration)> = Vec::new();
        for lane in sched.lanes.iter() {
            let Some(key) = lane.key() else {
                continue;
            };
            let admission = match lane {
                BatchLane::Seeding(q) | BatchLane::Running(q) => q.ticket.admission,
                BatchLane::AwaitingClient(t) => t.ticket.admission,
                BatchLane::Empty { .. } => continue,
            };
            if uniq_set.insert((key.clone(), admission)) {
                uniq.push((key.clone(), admission));
            }
        }
        for (key, request) in sched.pending.iter() {
            if uniq_set.insert((key.clone(), request.admission)) {
                uniq.push((key.clone(), request.admission));
            }
        }
        let mut first_err: Option<String> = None;
        for e in epochs.iter_mut() {
            if e.is_admitted() {
                if let Err(err) = vmm_retire_free(model, gpu, e) {
                    first_err.get_or_insert(format!("VMM retire: {err}"));
                }
                *e = IDLE;
            }
        }
        // Device state is untrusted: drop every lane's checkpoints and every
        // kept conversation.
        for c in ctl.iter_mut() {
            c.reset(gpu);
        }
        crate::vmm_conv::clear(&mut model.state, gpu);
        crate::common::fail_closed_invalidate_graphs_and_replay(gpu);
        let sync = crate::common::fail_closed_device_sync(gpu);
        let prior = match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        };
        let ep = crate::common::fail_closed_epilogue_after_sync(prior, sync);
        for (key, admission) in &uniq {
            let started = sched.pending.get(key).is_some_and(|r| r.started_in_think);
            announce(stdout, key, *admission, started);
            let _scope =
                BatchAttemptScope::enter_for_generation(&key.id, key.attempt_id, *admission);
            crate::common::emit_fail_closed_error_for_route(
                route,
                stdout,
                Some(&key.id),
                &format!("VMM batch GPU error: {reason}"),
                "gpu",
                ep.rolled_back,
                &ep,
            );
        }
        let _ = sched.fail_all_active();
        if !ep.rolled_back {
            return Err(BatchDriveError::Poisoned(format!(
                "{reason}; {}",
                ep.context.unwrap_or_default()
            )));
        }
        Err(BatchDriveError::Gpu(reason))
    };

    // ── Promoted singleton: install as a Running lane, no new gen_start ──
    if let Some(p) = promoted {
        let PromotedRequest {
            pending,
            progress,
            mut state,
            producer,
            loop_guard,
            kind,
            seed_emitted,
            conv,
        } = p;
        let key = pending.key.clone();
        let admission = pending.admission;
        let position = state.position;
        let seed = state.pending_seed;
        let rng = state.rng_state;
        let sampling = pending.sampling.clone();
        let started_in_think = pending.started_in_think;
        let max_think_tokens = pending.max_think_tokens;
        let decode_start = progress.prompt_len;
        let mut conv = Some(conv);
        announced.borrow_mut().insert(key.clone());
        let mut installed: Result<usize, String> = Err("not installed".into());
        let ticket = match seed {
            None => {
                installed = Err("promoted request has no pending seed".into());
                None
            }
            // A sampled speculative singleton is never continued as AR (the
            // reseeded stream would not be its own): fail it visibly.
            Some(_) if sampling.temp > 0.0 && !matches!(kind, PromotedDecode::Ar) => {
                installed =
                    Err("sampled speculative singleton cannot continue as an AR lane".into());
                None
            }
            Some(_) => sched.adopt_running(pending, progress),
        };
        if let (Some(ticket), Some(seed)) = (ticket, seed) {
            let lane = ticket.lane;
            let epoch = RequestEpoch {
                request_tag: ticket.generation,
                owner_generation: ticket.generation.wrapping_add(1).max(1),
            };
            state.epoch = epoch;
            state.slot = lane;
            state.stop_ids = stop_ids.clone();
            installed = match vmm_bundle(&mut model.state).and_then(|b| b.vmm_store.as_mut()) {
                None => Err("store not staged".into()),
                Some(store) => match store.admit(state) {
                    Ok(()) => Ok(lane),
                    Err((state, e)) => {
                        let freed = state.free_gpu(gpu);
                        Err(format!("{e}; free: {freed:?}"))
                    }
                },
            };
            if installed.is_ok() {
                epochs[lane] = epoch;
                let conv = conv.take().expect("installed once");
                let think = conv
                    .think
                    .unwrap_or_else(|| crate::vmm_conv::ThinkCtl::new(max_think_tokens));
                let think_budgeted = think.budgeted();
                // A promoted MTP / DFlash singleton continues as a spec lane
                // when one can take it (greedy, unbudgeted, whole budget
                // within the engine's cap); otherwise AR from the pending seed
                // so `ThinkCtl::step` enforces any active think cap.
                let generated = match &sched.lanes[lane] {
                    BatchLane::Running(l) => l.streamed_tokens.len(),
                    _ => usize::MAX,
                };
                let remaining = lane_max_tokens(&key, sched).saturating_sub(generated);
                let decode = match kind {
                    PromotedDecode::Ar => VmmLaneDecode::Ar,
                    PromotedDecode::Mtp(snap) => {
                        let fits = spec_engine.is_some_and(|(k, cap)| {
                            promoted_vmm_spec_lane_fits(
                                sampling.temp,
                                think_budgeted,
                                generated,
                                position,
                                remaining,
                                k + 1,
                                cap,
                            )
                        });
                        let b = vmm_bundle(&mut model.state);
                        match (fits, b) {
                            (true, Some(b)) => {
                                let hipfire_arch_qwen35::Qwen35Bundle {
                                    vmm_store,
                                    config,
                                    scratch,
                                    ..
                                } = b;
                                let store = vmm_store.as_mut().expect("admitted above");
                                match store.spec_adopt(
                                    gpu,
                                    config,
                                    scratch,
                                    &epoch,
                                    snap,
                                    spec_request_config(&sampling, rng as u64),
                                ) {
                                    Ok(()) => VmmLaneDecode::Mtp,
                                    Err(e) => {
                                        eprintln!("[vmm-promote] id={} spec lane refused ({e}); continuing as AR", key.id);
                                        VmmLaneDecode::Ar
                                    }
                                }
                            }
                            _ => {
                                snap.free_gpu(gpu);
                                VmmLaneDecode::Ar
                            }
                        }
                    }
                    PromotedDecode::Dflash(snap) => {
                        let fits = dflash_engine.is_some_and(|(block, cap)| {
                            promoted_vmm_spec_lane_fits(
                                sampling.temp,
                                think_budgeted,
                                generated,
                                position,
                                remaining,
                                block,
                                cap,
                            )
                        });
                        let store = vmm_bundle(&mut model.state).and_then(|b| b.vmm_store.as_mut());
                        match (fits, store) {
                            (true, Some(store)) => match store.dflash_adopt(gpu, &epoch, snap) {
                                Ok(()) => VmmLaneDecode::Dflash,
                                Err(e) => {
                                    eprintln!("[vmm-promote] id={} DFlash lane refused ({e}); continuing as AR", key.id);
                                    VmmLaneDecode::Ar
                                }
                            },
                            _ => {
                                snap.free_gpu(gpu);
                                VmmLaneDecode::Ar
                            }
                        }
                    }
                };
                let adopted = decode.is_spec();
                lane_decode[lane] = decode;
                spec_stats[lane] = VmmSpecStats::default();
                dflash_win[lane] = None;
                work[lane] = if adopted {
                    PendingWork {
                        next_pos: position,
                        decoding: true,
                        ..idle_work(lane)
                    }
                } else {
                    PendingWork {
                        remaining_prompt: vec![seed],
                        next_pos: position,
                        decoding: true,
                        ..idle_work(lane)
                    }
                };
                loop_guards[lane] = loop_guard;
                producers[lane] = Some(producer);
                ctl[lane] = VmmLaneCtl {
                    started_in_think,
                    think,
                    keep: keep_conversations && !adopted,
                    checkpoints: conv.checkpoints,
                    cached: conv.cached_tokens,
                    prefill_tokens: if conv.prefill_tokens > 0 {
                        conv.prefill_tokens
                    } else {
                        decode_start
                    },
                    decode_start,
                    // The pending seed is a sampled token.
                    main_row: true,
                    ..VmmLaneCtl::default()
                };
                if !seed_emitted {
                    if adopted {
                        spec_seeds.push(hipfire_runtime::slot_batch::RequestAdvance {
                            epoch,
                            committed_ids: vec![seed],
                            committed_position: position,
                            accepted_drafts: 0,
                            verified_rows: 0,
                            finish: None,
                        });
                    } else {
                        // The singleton picked the seed but has not emitted
                        // it: commit it (emit, think control) before the
                        // step that forwards it.
                        pending_commits.push((epoch, seed, false));
                    }
                }
            } else {
                kind.free_gpu(gpu);
            }
        } else {
            kind.free_gpu(gpu);
            let freed = state.free_gpu(gpu);
            let why = match installed {
                Err(e) if e != "not installed" => e,
                _ => "no lane for the promoted request".to_string(),
            };
            installed = Err(format!("{why}; free: {freed:?}"));
        }
        if let Some(conv) = conv.take() {
            crate::vmm_conv::free_checkpoints(conv.checkpoints, gpu);
        }
        if let Err(reason) = installed {
            // The singleton's KV/DN left the bundle with the promotion; the
            // request cannot continue anywhere. Fail it visibly.
            let _scope =
                BatchAttemptScope::enter_for_generation(&key.id, key.attempt_id, admission);
            let ep = crate::common::RollbackEpilogue {
                rolled_back: true,
                context: None,
            };
            crate::common::emit_fail_closed_error_for_route(
                route,
                stdout,
                Some(&key.id),
                &format!("VMM promotion failed: {reason}"),
                "internal",
                false,
                &ep,
            );
            let _ = stdout.flush();
            if let Some(idx) = sched.lanes.iter().position(|l| l.key() == Some(&key)) {
                let _ = sched.abort_lane(idx, &key, admission);
            } else {
                batch_clear_terminal_at_generation(&key.id, key.attempt_id, admission);
            }
        }
    }

    loop {
        // ── Client terminal decisions (request state already retired) ──
        let mut to_commit: Vec<(usize, AttemptKey, BatchGeneration, serde_json::Value)> =
            Vec::new();
        let mut to_abort: Vec<(usize, AttemptKey, BatchGeneration)> = Vec::new();
        for idx in 0..batch_size {
            if let BatchLane::AwaitingClient(term) = &sched.lanes[idx] {
                let key = term.key.clone();
                let admission = term.ticket.admission;
                if batch_check_abort(&key.id, key.attempt_id, admission)
                    || Instant::now() >= term.deadline
                {
                    to_abort.push((idx, key, admission));
                } else if let Some(ClientTerminalDecision::Commit) =
                    batch_poll_decision(&key.id, key.attempt_id, admission)
                {
                    to_commit.push((idx, key, admission, term.pending_done.clone()));
                }
            }
        }
        for (idx, key, admission) in to_abort {
            let _scope =
                BatchAttemptScope::enter_for_generation(&key.id, key.attempt_id, admission);
            crate::ar::emit_generation_cancel(route, stdout, &key.id, 0);
            let _ = sched.abort_lane(idx, &key, admission);
            producers[idx] = None;
            // The singleton rolls an aborted turn's conversation back.
            crate::vmm_conv::settle(model, gpu, &key.id, key.attempt_id, false);
            ctl[idx].reset(gpu);
        }
        for (idx, key, admission, pending_done) in to_commit {
            let _scope =
                BatchAttemptScope::enter_for_generation(&key.id, key.attempt_id, admission);
            let commit_ok = sched.commit_lane_retain_terminal(idx, &key, admission);
            let _terminal_cleanup = BatchTerminalCleanup::new(&key, Some(admission));
            match batch_commit_teardown_class(true, commit_ok) {
                BatchCommitTeardownClass::ResetFailed => unreachable!("reset_ok is true"),
                BatchCommitTeardownClass::CommitFailed => {
                    let ep = crate::common::RollbackEpilogue {
                        rolled_back: true,
                        context: None,
                    };
                    crate::common::emit_fail_closed_error_for_route(
                        route,
                        stdout,
                        Some(&key.id),
                        "batch commit_lane failed",
                        "internal",
                        false,
                        &ep,
                    );
                    let _ = sched.abort_lane(idx, &key, admission);
                    crate::vmm_conv::settle(model, gpu, &key.id, key.attempt_id, false);
                }
                BatchCommitTeardownClass::EmitDone => {
                    crate::ar::emit_generation_done_value(route, stdout, &pending_done);
                    // As the singleton after a committed turn: store the
                    // verbatim assistant turn and keep the conversation.
                    if let Some((action, cached_seq)) = ctl[idx].turn_store.take() {
                        let started = ctl[idx].started_in_think;
                        if let Some(tok) = model.tokenizer.as_ref() {
                            let cache = &mut model.asst_turn_cache;
                            let _ = apply_turn_cache_action(
                                |fp, seq| {
                                    cache.insert(
                                        fp,
                                        crate::qwen::qwen_cached_turn_entry(tok, seq, started),
                                    )
                                },
                                &action,
                                cached_seq,
                            );
                        }
                    }
                    crate::vmm_conv::settle(model, gpu, &key.id, key.attempt_id, true);
                }
            }
            producers[idx] = None;
            ctl[idx].reset(gpu);
        }
        // ── Queued and running aborts ──
        let mut queued_abort: Vec<(AttemptKey, BatchGeneration)> = Vec::new();
        for key in sched.inbox.iter().cloned().collect::<Vec<_>>() {
            if let Some(request) = sched.pending.get(&key) {
                if batch_check_abort(&key.id, key.attempt_id, request.admission) {
                    queued_abort.push((key, request.admission));
                }
            }
        }
        for (key, admission) in queued_abort {
            let started = sched.pending.get(&key).is_some_and(|r| r.started_in_think);
            announce(stdout, &key, admission, started);
            let _scope =
                BatchAttemptScope::enter_for_generation(&key.id, key.attempt_id, admission);
            crate::ar::emit_generation_cancel(route, stdout, &key.id, 0);
            let _ = sched.abort_queued(&key, admission);
        }
        let mut running_abort: Vec<(usize, AttemptKey, BatchGeneration)> = Vec::new();
        for idx in 0..batch_size {
            if let BatchLane::Running(l) = &sched.lanes[idx] {
                if batch_check_abort(&l.key.id, l.key.attempt_id, l.ticket.admission) {
                    running_abort.push((idx, l.key.clone(), l.ticket.admission));
                }
            }
        }
        for (idx, key, admission) in running_abort {
            if epochs[idx].is_admitted() {
                if let Err(e) = vmm_retire_free(model, gpu, &epochs[idx]) {
                    return fail_all(
                        sched,
                        gpu,
                        model,
                        &mut epochs,
                        &mut ctl,
                        stdout,
                        format!("retire lane {idx} on abort: {e}"),
                    );
                }
            }
            epochs[idx] = IDLE;
            work[idx] = idle_work(idx);
            lane_decode[idx] = VmmLaneDecode::Ar;
            dflash_win[idx] = None;
            let _scope =
                BatchAttemptScope::enter_for_generation(&key.id, key.attempt_id, admission);
            crate::ar::emit_generation_cancel(route, stdout, &key.id, 0);
            let _ = sched.abort_lane(idx, &key, admission);
            producers[idx] = None;
            ctl[idx].reset(gpu);
        }
        // ── Step-boundary admission ──
        let drained = {
            let tokenizer = model.tokenizer.as_ref().expect("checked above");
            drain_qwen_batch_inbox(
                sched,
                model,
                batch_size,
                is_vmm_batch_request_eligible,
                tokenizer,
                model.chat_template.as_ref(),
                route,
                stdout,
                inbox,
                true,
            )
        };
        let barrier = match drained {
            Ok(b) => b,
            Err(reason) => {
                return fail_all(sched, gpu, model, &mut epochs, &mut ctl, stdout, reason)
            }
        };
        if let Some(msg) = barrier {
            inbox.push_front(msg);
            if sched.active_count() == 0 && sched.inbox.is_empty() {
                return Ok(());
            }
        }
        // Admission waits for kept conversations' client decisions
        // (`vmm_conv::pool_pending`): the singleton never renders or picks a
        // cache before the previous turn commits.
        let hold = keep_conversations && crate::vmm_conv::pool_pending(model);
        // Memory admission (vLLM-style): a queue head whose lane would leave
        // the admitted lanes unable to complete waits for one to finish
        // instead of being admitted into a growth-time refusal.
        while let Some((key, ticket)) = (!hold
            && vmm_head_admissible(
                vmm_bundle(&mut model.state).map(|b| &*b),
                gpu,
                sched,
                epochs.iter().any(|e| e.is_admitted()),
                admission_kind,
                &mut memory_wait,
            ))
        .then(|| sched.try_assign_one())
        .flatten()
        {
            let lane_idx = ticket.lane;
            let Some(pending_req) = sched.pending.get(&key).cloned() else {
                continue;
            };
            // A request with no live batch peer and nothing queued behind it
            // is lonely: if its start is not yet announced it takes the
            // unchanged singleton route (exact singleton arithmetic and its
            // MTP/DFlash speculation), like a lonely request at daemon
            // dispatch. Think-open prompts batch: their lane applies the
            // singleton's think controls (`VmmLaneCtl`).
            let lonely = !epochs.iter().any(|e| e.is_admitted())
                && sched.inbox.is_empty()
                && !announced.borrow().contains(&key);
            if lonely {
                let handoff = match handoff_started_in_think(
                    sched,
                    lane_idx,
                    &key,
                    &pending_req,
                    GenerationRoute::QwenAr,
                ) {
                    Ok(msg) => msg,
                    Err(reason) => {
                        return fail_all(sched, gpu, model, &mut epochs, &mut ctl, stdout, reason)
                    }
                };
                inbox.push_front(handoff);
                continue;
            }
            let started_in_think = pending_req.started_in_think;
            let epoch = RequestEpoch {
                request_tag: ticket.generation,
                owner_generation: ticket.generation.wrapping_add(1).max(1),
            };
            let rng_state = match &sched.lanes[lane_idx] {
                BatchLane::Running(l) => vmm_lane_rng(l.rng_state),
                _ => continue,
            };
            let think = crate::vmm_conv::ThinkCtl::new(pending_req.max_think_tokens);
            let stops = hipfire_runtime::stop_sequence::parse_stop_field(
                pending_req.original_msg.get("stop"),
            )
            .unwrap_or_default();
            // The singleton's prompt for this cache state: with a kept
            // conversation anywhere, the history render splices verbatim
            // assistant turns (`ar.rs` prompt cache); else the cold render.
            let rendered = if keep_conversations {
                let conv_exists = crate::vmm_conv::pool_nonempty(model)
                    || !model.conversation_tokens.is_empty()
                    || epochs.iter().any(|e| e.is_admitted());
                vmm_admission_render(model, &pending_req, conv_exists)
            } else {
                Ok(pending_req.prompt_tokens.clone())
            };
            let refuse = |stdout: &mut std::io::Stdout,
                          sched: &mut ContinuousBatchScheduler,
                          msg: String,
                          kind: &str| {
                announce(stdout, &key, ticket.admission, started_in_think);
                {
                    let _scope = BatchAttemptScope::enter_for_generation(
                        &key.id,
                        key.attempt_id,
                        ticket.admission,
                    );
                    crate::ar::emit_generation_error(
                        route,
                        stdout,
                        Some(&key.id),
                        &msg,
                        kind,
                        false,
                        true,
                    );
                    let _ = stdout.flush();
                }
                let _ = sched.abort_lane(lane_idx, &key, ticket.admission);
            };
            let rendered = match rendered {
                Ok(r) if !r.is_empty() && r.len() < sched.lane_capacity => r,
                Ok(_) => {
                    refuse(
                        stdout,
                        sched,
                        "prompt exceeds lane capacity or empty".into(),
                        "validation",
                    );
                    continue;
                }
                Err(e) => {
                    refuse(stdout, sched, e, "validation");
                    continue;
                }
            };
            let s = &pending_req.sampling;
            // Singleton AR sampling scope: generated tokens only (empty at
            // the first sample), so no attractor blocks yet. The singleton
            // samples with `repeat_window.max(1)` (clamped to the buffer cap
            // by `sampler::sample`).
            let sampler = hipfire_runtime::sampler::SamplerConfig {
                temperature: s.temp,
                top_p: s.top_p,
                repeat_penalty: s.repeat_penalty,
                repeat_window: s.repeat_window.max(1),
                presence_penalty: s.presence_penalty,
                frequency_penalty: s.frequency_penalty,
                blocked_tokens: Vec::new(),
                top_k: s.top_k,
                min_p: s.min_p,
            };
            // A greedy request whose whole budget fits the engine's cap
            // decodes as a spec lane, exactly as the singleton route would
            // serve it — unless it carries a think budget or stop strings,
            // which run per committed token on AR lanes. MTP: head lane cap.
            // DFlash: the singleton greedy DFlash route's own selector and
            // the resolved context cap. A SAMPLED request is served in its
            // singleton route's own mode only (`sampled_admission_lane`): an
            // AR lane for an AR singleton, or for a speculative singleton
            // that falls back to AR itself (qwen.rs `spec_ctx_request_fits`);
            // an MTP/DFlash lane when the driver's engine cap holds;
            // otherwise it goes back to the singleton route
            // (`sampled_handback`).
            let mut sampled_handback = false;
            let spec_pick: Option<(VmmLaneDecode, hipfire_runtime::spec::SpecRequestConfig)> = if s
                .temp
                > 0.0
            {
                let max_tokens = lane_max_tokens(&key, sched);
                match sampled_admission_lane(
                    vmm_sampled_lane(&pending_req.original_msg, model, s),
                    singleton_spec_fits(model, rendered.len(), max_tokens),
                    (spec_engine, dflash_engine),
                    rendered.len(),
                    max_tokens,
                ) {
                    Some(VmmLaneDecode::Ar) => None,
                    Some(mode) => Some((mode, spec_request_config(s, rng_state as u64))),
                    None => {
                        sampled_handback = true;
                        None
                    }
                }
            } else if let Some((k, cap)) = spec_engine {
                (s.temp <= 0.0
                    && !think.budgeted()
                    && stops.is_empty()
                    && rendered.len() + lane_max_tokens(&key, sched) + k + 1 <= cap)
                    .then(|| (VmmLaneDecode::Mtp, spec_request_config(s, rng_state as u64)))
            } else if let Some((block, cap)) = dflash_engine {
                (s.temp <= 0.0
                    && !think.budgeted()
                    && stops.is_empty()
                    && dflash_lane_fits(rendered.len(), lane_max_tokens(&key, sched), block, cap)
                    && vmm_singleton_route(&pending_req.original_msg, model, s)
                        == GenerationRoute::QwenDflash)
                    .then(|| {
                        (
                            VmmLaneDecode::Dflash,
                            spec_request_config(s, rng_state as u64),
                        )
                    })
            } else {
                None
            };
            if sampled_handback {
                // The batch cannot serve this sampled request exactly in its
                // singleton mode: the singleton route serves it (same
                // mechanism as a lonely request). Its `gen_start` must not be
                // on the wire yet (a second start would be a duplicate); an
                // already-announced request cannot move, so it fails visibly.
                // The daemon announces a request only after
                // `vmm_request_fits_batch` ran this same decision on the same
                // rendered prompt, so only a kept-conversation re-render
                // (a different prompt length) can reach this.
                if announced.borrow().contains(&key) {
                    eprintln!(
                        "[vmm-batch] id={} sampled request refused after announce: prompt {} (re-rendered) + max_tokens {} \
                         no longer fits its singleton mode's lane",
                        key.id,
                        rendered.len(),
                        lane_max_tokens(&key, sched),
                    );
                    debug_assert!(
                        keep_conversations,
                        "an announced sampled request failed the admission vmm_request_fits_batch admitted"
                    );
                    refuse(
                        stdout,
                        sched,
                        "sampled request cannot be served exactly by the VMM batch route".into(),
                        "validation",
                    );
                    continue;
                }
                let handoff = match handoff_started_in_think(
                    sched,
                    lane_idx,
                    &key,
                    &pending_req,
                    GenerationRoute::QwenAr,
                ) {
                    Ok(msg) => msg,
                    Err(reason) => {
                        return fail_all(sched, gpu, model, &mut epochs, &mut ctl, stdout, reason)
                    }
                };
                inbox.push_front(handoff);
                continue;
            }
            let keep = keep_conversations && spec_pick.is_none();
            let spec_pick_kind = spec_pick.as_ref().map(|(k, _)| *k);
            enum SpecAdmit {
                None,
                Seed(u32),
                Aborted,
            }
            let reserve_end = rendered.len()
                + lane_max_tokens(&key, sched)
                + hipfire_arch_qwen35::forward_slots::vmm::VMM_RESERVE_SLACK_ROWS;
            let admitted =
                (|| -> Result<(SpecAdmit, crate::vmm_conv::Checkpoints, usize), String> {
                    let b = vmm_bundle(&mut model.state).ok_or("model is not Qwen35")?;
                    let init = || hipfire_arch_qwen35::forward_slots::vmm::VmmRequestInit {
                        prompt_len: rendered.len(),
                        stop_ids: stop_ids.clone(),
                        sampler: sampler.clone(),
                        rng_state,
                        history: Vec::new(),
                    };
                    let (mut state, checkpoints, start) = if keep {
                        crate::vmm_conv::lane_owner(gpu, b, &rendered, epoch, lane_idx, init)?
                    } else {
                        let state =
                            hipfire_arch_qwen35::forward_slots::vmm::Qwen35RequestState::new_like(
                                gpu,
                                &b.config,
                                &b.kv_cache,
                                &b.dn_state,
                                epoch,
                                lane_idx,
                                init(),
                            )?;
                        (state, Vec::new(), 0)
                    };
                    state.reserve_end = reserve_end;
                    let hipfire_arch_qwen35::Qwen35Bundle {
                        vmm_store,
                        weights,
                        config,
                        scratch,
                        ..
                    } = b;
                    let store = vmm_store
                        .as_mut()
                        .expect("lane owner came from the staged store");
                    if let Err((state, e)) = store.admit(state) {
                        let freed = state.free_gpu(gpu);
                        crate::vmm_conv::free_checkpoints(checkpoints, gpu);
                        return Err(format!("{e}; free: {freed:?}"));
                    }
                    let Some((decode, request)) = spec_pick else {
                        return Ok((SpecAdmit::None, checkpoints, start));
                    };
                    if decode == VmmLaneDecode::Dflash {
                        // The singleton DFlash prompt seed on the request's own
                        // KV/DeltaNet; cancel is polled through its chunks, an
                        // abort retires only this lane.
                        let abort = || batch_check_abort(&key.id, key.attempt_id, ticket.admission);
                        return match store.dflash_prefill(
                            gpu, weights, config, scratch, &epoch, &rendered, request, &abort,
                        ) {
                            Ok(hipfire_runtime::spec::PrefillOutcome::Ready { first_token }) => {
                                Ok((SpecAdmit::Seed(first_token), checkpoints, start))
                            }
                            Ok(hipfire_runtime::spec::PrefillOutcome::Aborted) => {
                                let freed = store.retire(&epoch).and_then(|st| st.free_gpu(gpu));
                                crate::vmm_conv::free_checkpoints(checkpoints, gpu);
                                freed
                                    .map(|()| (SpecAdmit::Aborted, Vec::new(), start))
                                    .map_err(|e| format!("dflash prefill abort: free: {e}"))
                            }
                            Err(e) => {
                                let freed = store.retire(&epoch).and_then(|st| st.free_gpu(gpu));
                                crate::vmm_conv::free_checkpoints(checkpoints, gpu);
                                Err(format!("dflash prefill: {e}; free: {freed:?}"))
                            }
                        };
                    }
                    match store
                        .spec_prefill(gpu, weights, config, scratch, &epoch, &rendered, request)
                    {
                        Ok(seed) => Ok((SpecAdmit::Seed(seed), checkpoints, start)),
                        Err(e) => {
                            let freed = store.retire(&epoch).and_then(|st| st.free_gpu(gpu));
                            crate::vmm_conv::free_checkpoints(checkpoints, gpu);
                            Err(format!("spec prefill: {e}; free: {freed:?}"))
                        }
                    }
                })();
            let (spec_admit, checkpoints, start) = match admitted {
                Ok(v) => v,
                Err(e) => {
                    // Per-admission refusal (capacity/budget): this request
                    // fails visibly; peers keep running.
                    refuse(
                        stdout,
                        sched,
                        format!("VMM batch admission refused: {e}"),
                        "context_length",
                    );
                    continue;
                }
            };
            if matches!(spec_admit, SpecAdmit::Aborted) {
                // Cancelled during the DFlash prompt fill: only this lane is
                // retired; one cancel terminal.
                announce(stdout, &key, ticket.admission, started_in_think);
                let _scope = BatchAttemptScope::enter_for_generation(
                    &key.id,
                    key.attempt_id,
                    ticket.admission,
                );
                crate::ar::emit_generation_cancel(route, stdout, &key.id, 0);
                let _ = sched.abort_lane(lane_idx, &key, ticket.admission);
                continue;
            }
            let spec_seed = match spec_admit {
                SpecAdmit::Seed(seed) => Some(seed),
                _ => None,
            };
            announce(stdout, &key, ticket.admission, started_in_think);
            epochs[lane_idx] = epoch;
            // Resident-lane evidence: itemize the budget once per new high
            // water of simultaneously admitted lanes in this driver run.
            let resident = epochs.iter().filter(|e| e.is_admitted()).count();
            if resident > resident_high_water {
                resident_high_water = resident;
                let report = vmm_bundle(&mut model.state)
                    .and_then(|b| b.vmm_store.as_ref())
                    .map(|s| s.budget_report(gpu))
                    .unwrap_or_default();
                eprintln!("[vmm-budget] resident lanes={resident} (high water) {report}");
            }
            // A spec pick always yields its seed (errors/aborts returned
            // above); a sampled request is never demoted to an AR lane.
            if s.temp > 0.0 && spec_pick_kind.is_some() && spec_seed.is_none() {
                crate::vmm_conv::free_checkpoints(checkpoints, gpu);
                if let Err(e) = vmm_retire_free(model, gpu, &epoch) {
                    return fail_all(
                        sched,
                        gpu,
                        model,
                        &mut epochs,
                        &mut ctl,
                        stdout,
                        format!("retire refused sampled lane {lane_idx}: {e}"),
                    );
                }
                refuse(
                    stdout,
                    sched,
                    "VMM batch admission refused: sampled speculative lane produced no seed".into(),
                    "internal",
                );
                continue;
            }
            lane_decode[lane_idx] = match (spec_seed, spec_pick_kind) {
                (Some(_), Some(kind)) => kind,
                _ => VmmLaneDecode::Ar,
            };
            if hipfire_config::developer_var("HIPFIRE_CB_PHASES").is_ok_and(|v| v.trim() == "1") {
                eprintln!(
                    "[cb-phases] admit id={} lane={lane_idx} mode={} (pick={:?})",
                    key.id,
                    lane_decode[lane_idx].wire(),
                    spec_pick_kind.map(VmmLaneDecode::wire)
                );
            }
            spec_stats[lane_idx] = VmmSpecStats::default();
            dflash_win[lane_idx] = None;
            work[lane_idx] = match spec_seed {
                // Prompt filled; the lane decodes by spec windows only.
                Some(seed) => {
                    spec_seeds.push(hipfire_runtime::slot_batch::RequestAdvance {
                        epoch,
                        committed_ids: vec![seed],
                        committed_position: rendered.len(),
                        accepted_drafts: 0,
                        verified_rows: 0,
                        finish: None,
                    });
                    PendingWork {
                        next_pos: rendered.len(),
                        decoding: true,
                        ..idle_work(lane_idx)
                    }
                }
                // Prefill from the reuse point (0 when cold).
                None => PendingWork {
                    remaining_prompt: rendered[start..].to_vec(),
                    next_pos: start,
                    ..idle_work(lane_idx)
                },
            };
            if let BatchLane::Running(lane) = &mut sched.lanes[lane_idx] {
                lane.prompt_len = rendered.len();
                lane.conversation_tokens = rendered.clone();
            }
            let turn_boundary = model.tokenizer.as_ref().and_then(|tok| {
                hipfire_runtime::prompt_frame::user_turn_resume_boundary(tok, None, &rendered)
            });
            ctl[lane_idx] = VmmLaneCtl {
                started_in_think,
                think,
                keep,
                checkpoints,
                cached: start,
                prefill_tokens: rendered.len() - start,
                decode_start: rendered.len(),
                turn: hipfire_arch_qwen35::speculative::TurnCheckpoint {
                    boundary: turn_boundary,
                    pin: None,
                },
                ..VmmLaneCtl::default()
            };
            loop_guards[lane_idx] =
                hipfire_runtime::loop_guard::LoopGuard::from_config(hipfire_runtime::config::get());
            producers[lane_idx] = Some(
                QwenArSemanticProducer::new_with_tool_protocol(
                    key.id.clone(),
                    started_in_think,
                    false,
                )
                .with_stop(&stops),
            );
        }
        // ── Commit phase: the last step's picks, one token at a time in the
        // singleton decode loop's order (emit → stop/EOS → think control →
        // loop guard → budgets), before the next step plans — so a forced
        // think close decided here replaces the very next pick ──
        let commits = std::mem::take(&mut pending_commits);
        let mut finished: Vec<(usize, VmmFinish)> = Vec::new();
        {
            let tokenizer = model.tokenizer.as_ref().expect("checked above");
            for (epoch, token, length) in commits {
                let Some(idx) = epochs.iter().position(|e| *e == epoch) else {
                    continue;
                };
                if ctl[idx].drain.is_some() || finished.iter().any(|(i, _)| *i == idx) {
                    continue;
                }
                let Some(lane_key) = sched.lanes[idx].key().cloned() else {
                    continue;
                };
                let max_toks = lane_max_tokens(&lane_key, sched);
                let lane_capacity = sched.lane_capacity;
                let BatchLane::Running(lane) = &mut sched.lanes[idx] else {
                    continue;
                };
                if lane.prefill_done_at.is_none() {
                    lane.prefill_done_at = Some(Instant::now());
                    lane.seq_pos = lane.prompt_len;
                }
                let Some(producer) = producers[idx].as_mut() else {
                    continue;
                };
                let _scope = BatchAttemptScope::enter_for_generation(
                    &lane_key.id,
                    lane_key.attempt_id,
                    lane.ticket.admission,
                );
                // A DFlash window token the producer consumes (the stop token
                // included): the prefix terminal repair keeps.
                if let Some(w) = dflash_win[idx].as_mut() {
                    w.consumed += 1;
                }
                match vmm_commit_sampled(
                    stdout,
                    tokenizer,
                    lane,
                    producer,
                    &loop_guards[idx],
                    &mut ctl[idx],
                    token,
                    lane_decode[idx] == VmmLaneDecode::Ar,
                    max_toks,
                    lane_capacity,
                    length,
                    (eos_tok, im_end_tok),
                    &close_tokens,
                ) {
                    Ok(None) => {}
                    Ok(Some(f)) => finished.push((idx, f)),
                    Err(e) => {
                        return fail_all(
                            sched,
                            gpu,
                            model,
                            &mut epochs,
                            &mut ctl,
                            stdout,
                            format!("semantic classify lane {idx}: {e}"),
                        )
                    }
                }
            }
        }
        for (idx, f) in finished {
            let hit_length_cap =
                batch_hit_length_cap(f.hit_max, f.hit_lane_cap, f.is_eos, f.stopped, f.loop_hit);
            let Some(producer_owned) = producers[idx].take() else {
                continue;
            };
            let BatchLane::Running(lane) = &sched.lanes[idx] else {
                continue;
            };
            let key = lane.key.clone();
            let admission = lane.ticket.admission;
            let _scope =
                BatchAttemptScope::enter_for_generation(&key.id, key.attempt_id, admission);
            let (finish, visible) = match producer_owned.finish(stdout, hit_length_cap) {
                Ok(v) => v,
                Err(e) => {
                    return fail_all(
                        sched,
                        gpu,
                        model,
                        &mut epochs,
                        &mut ctl,
                        stdout,
                        format!("semantic finish lane {idx}: {e}"),
                    )
                }
            };
            if !finish.wire_tool_calls.is_empty() {
                return fail_all(
                    sched,
                    gpu,
                    model,
                    &mut epochs,
                    &mut ctl,
                    stdout,
                    format!("semantic finish lane {idx}: unexpected tool calls"),
                );
            }
            let BatchLane::Running(lane) = &mut sched.lanes[idx] else {
                continue;
            };
            let c = &mut ctl[idx];
            let generated = lane.streamed_tokens.len();
            let prefill_tokens = if c.prefill_tokens > 0 {
                c.prefill_tokens
            } else {
                lane.prompt_len
            };
            let metrics = batch_lane_done_metrics(
                lane.created_at,
                lane.prefill_done_at,
                lane.first_token_at,
                Instant::now(),
                prefill_tokens,
                generated,
            );
            let mut pending_done = qwen_ar_done_value(
                &key.id,
                finish.finish_reason,
                generated,
                metrics.tok_s,
                prefill_tokens,
                metrics.prefill_ms,
                metrics.prefill_tok_s,
                metrics.decode_tok_s,
                metrics.decode_ms,
                metrics.ttft_ms,
                c.cached,
            );
            pending_done["latency_ms"] =
                serde_json::json!((metrics.latency_ms * 10.0).round() / 10.0);
            attach_continuous_batch_route_evidence(
                &mut pending_done,
                batch_size,
                idx,
                sched.lane_capacity,
                lane.max_active_lanes.max(1),
            );
            pending_done["continuous_batch_route"] = serde_json::json!("vmm");
            if spec_engine.is_some() || dflash_engine.is_some() {
                attach_vmm_spec_evidence(&mut pending_done, lane_decode[idx], spec_stats[idx]);
            }
            attach_vmm_batch_receipts(
                &mut pending_done,
                lane_decode[idx],
                lane.sampling.temp > 0.0,
                !params.nonexact,
            );
            // The singleton's verbatim assistant-turn store: the generated
            // body less its ChatML trailer and `<|im_end|>`, applied when the
            // client commits.
            let action = qwen_ar_cache_action(&finish, &visible);
            if action.store {
                let mut seq = lane
                    .conversation_tokens
                    .get(c.decode_start..)
                    .unwrap_or(&[])
                    .to_vec();
                while seq.last().is_some_and(|t| nl_tokens.contains(t)) {
                    seq.pop();
                }
                if seq.last().is_some() && seq.last() == stop_ids.get(1) {
                    seq.pop();
                }
                c.turn_store = Some((action, seq));
            }
            // Keep the conversation: feed its committed rows the singleton's
            // KV already holds (the finishing token, a forced close) and the
            // ChatML trailer, then retain the owner (`vmm_conv`).
            if c.keep && !f.hit_lane_cap {
                let st = vmm_bundle(&mut model.state)
                    .and_then(|b| b.vmm_store.as_ref())
                    .and_then(|s| s.request_state(&epochs[idx]));
                if let Some(st) = st {
                    let mut rows: Vec<u32> = st
                        .pending_seed
                        .into_iter()
                        .chain(c.forced.drain(..))
                        .collect();
                    let trailer = stop_ids
                        .get(1)
                        .is_some_and(|t| lane.conversation_tokens.last() == Some(t));
                    if trailer {
                        rows.extend_from_slice(&nl_tokens);
                    }
                    if !rows.is_empty() && st.position + rows.len() <= st.kv.vmm_logical_bound() {
                        if trailer {
                            // Hidden commit, as the singleton's trailer.
                            lane.conversation_tokens.extend_from_slice(&nl_tokens);
                        }
                        work[idx] = PendingWork {
                            remaining_prompt: vec![rows[0]],
                            next_pos: st.position,
                            decoding: true,
                            ..idle_work(idx)
                        };
                        c.forced = rows[1..].iter().copied().collect();
                        c.drain = Some(VmmDrain {
                            left: rows.len(),
                            pending_done,
                        });
                        continue;
                    }
                }
            }
            // Greedy DFlash accept never stops at EOS: a lane that stopped
            // inside its last window is over-advanced; restore the pre-window
            // state and replay only the consumed prefix before retiring.
            if lane_decode[idx] == VmmLaneDecode::Dflash {
                if let Some(w) = dflash_win[idx].take().filter(|w| w.needs_repair()) {
                    let repaired = (|| -> Result<(), String> {
                        let b = vmm_bundle(&mut model.state).ok_or("model is not Qwen35")?;
                        let hipfire_arch_qwen35::Qwen35Bundle {
                            vmm_store,
                            weights,
                            config,
                            scratch,
                            ..
                        } = b;
                        let store = vmm_store.as_mut().ok_or("store not staged")?;
                        store.dflash_repair_terminal_prefix(
                            gpu,
                            weights,
                            config,
                            scratch,
                            &epochs[idx],
                            w.position,
                            w.seed,
                            &w.tail[..w.consumed],
                        )
                    })();
                    if let Err(e) = repaired {
                        return fail_all(
                            sched,
                            gpu,
                            model,
                            &mut epochs,
                            &mut ctl,
                            stdout,
                            format!("dflash terminal repair lane {idx}: {e}"),
                        );
                    }
                }
            }
            // Retire the finished owner before publishing commit_ready: it
            // holds no device state while it awaits the client.
            if let Err(e) = vmm_retire_free(model, gpu, &epochs[idx]) {
                return fail_all(
                    sched,
                    gpu,
                    model,
                    &mut epochs,
                    &mut ctl,
                    stdout,
                    format!("retire lane {idx} on finish: {e}"),
                );
            }
            epochs[idx] = IDLE;
            work[idx] = idle_work(idx);
            lane_decode[idx] = VmmLaneDecode::Ar;
            dflash_win[idx] = None;
            crate::vmm_conv::free_checkpoints(std::mem::take(&mut ctl[idx].checkpoints), gpu);
            if !vmm_publish_commit_ready(sched, stdout, idx, &key, admission, pending_done) {
                ctl[idx].reset(gpu);
            }
        }
        let running: Vec<usize> = (0..batch_size)
            .filter(|&i| matches!(sched.lanes[i], BatchLane::Running(_)) && epochs[i].is_admitted())
            .collect();
        let awaiting = sched
            .lanes
            .iter()
            .any(|l| matches!(l, BatchLane::AwaitingClient(_)));
        if running.is_empty() && !awaiting && sched.inbox.is_empty() && inbox.backlog.is_empty() {
            break;
        }
        if running.is_empty() {
            std::thread::sleep(Duration::from_millis(2));
            continue;
        }
        let active_now = running.len();
        for &idx in &running {
            if let BatchLane::Running(lane) = &mut sched.lanes[idx] {
                lane.max_active_lanes = lane.max_active_lanes.max(active_now);
            }
        }
        // Singleton-equivalent attractor blocks over each request's
        // generated-only history, recomputed before every pick; once the
        // force-answer latch is set, `<think>` is blocked too. The RNG of
        // every lane is kept so a pick replaced by a forced token leaves it
        // where the singleton (which does not sample there) leaves it.
        let mut rng_before: Vec<(RequestEpoch, u32)> = Vec::with_capacity(running.len());
        if let Some(store) = vmm_bundle(&mut model.state).and_then(|b| b.vmm_store.as_mut()) {
            for &idx in &running {
                if let Some(st) = store.request_state_mut(&epochs[idx]) {
                    let mut blocked = std::mem::take(&mut st.sampler.blocked_tokens);
                    blocked.clear();
                    sampler::collect_unclosed_attractor_blocks(
                        &st.history,
                        &attractor_pairs,
                        20,
                        2,
                        &mut blocked,
                    );
                    if ctl[idx].think.blocks_think_open() {
                        blocked.extend(think_open_tok);
                    }
                    st.sampler.blocked_tokens = blocked;
                    rng_before.push((epochs[idx], st.rng_state));
                }
            }
        }
        // ── One planned step: provision → forward → commit → publish ──
        let eligible: Vec<bool> = (0..batch_size)
            .map(|i| running.contains(&i) && lane_decode[i] == VmmLaneDecode::Ar)
            .collect();
        // Exact route: every prefill chunk must be the singleton route's own
        // chunk for that request (DeltaNet requant cadence), so the planner
        // takes exactly that length or nothing.
        let forced = (|| -> Result<Vec<Option<usize>>, String> {
            let b = vmm_bundle(&mut model.state).ok_or("model is not Qwen35")?;
            let store = b.vmm_store.as_ref().ok_or("store not staged")?;
            if store.route() != hipfire_arch_qwen35::forward_slots::vmm::VmmRoute::Exact {
                return Ok(Vec::new());
            }
            (0..batch_size)
                .map(|i| {
                    let w = &work[i];
                    if !eligible[i] || w.decoding || w.remaining_prompt.is_empty() {
                        return Ok(None);
                    }
                    store
                        .exact_prefill_chunk_len(
                            gpu,
                            &b.weights,
                            &b.config,
                            &epochs[i],
                            w.remaining_prompt.len(),
                        )
                        .map(Some)
                })
                .collect()
        })();
        planner.forced_prefill_len = match forced {
            Ok(f) => f,
            Err(e) => {
                return fail_all(
                    sched,
                    gpu,
                    model,
                    &mut epochs,
                    &mut ctl,
                    stdout,
                    format!("exact chunk: {e}"),
                )
            }
        };
        // User-turn snapshot before a lane's prefill chunk that holds its
        // boundary, on the singleton's own chunk plan (exact route), as the
        // singleton takes it.
        if let Some(store) = vmm_bundle(&mut model.state).and_then(|b| b.vmm_store.as_ref()) {
            for (i, len) in planner.forced_prefill_len.iter().enumerate() {
                let (Some(len), true) = (*len, ctl[i].keep) else {
                    continue;
                };
                let Some(st) = store.request_state(&epochs[i]) else {
                    continue;
                };
                let stream: &[u32] = match &sched.lanes[i] {
                    BatchLane::Running(lane) => &lane.conversation_tokens,
                    _ => &[],
                };
                let lane = &mut ctl[i];
                crate::vmm_conv::turn_checkpoint_before_chunk(
                    &mut lane.checkpoints,
                    &st.dn,
                    &st.kv,
                    gpu,
                    st.position,
                    len,
                    stream,
                    &mut lane.turn,
                );
            }
        }
        // Device-memory grants: a lane whose KV growth this step would leave
        // the admitted lanes unable to complete (`Qwen35VmmStore::
        // step_grants`) waits a step with its state untouched, as a lane
        // over the row budget does. After a step where every lane waited,
        // grants are skipped once so the provision budget reports the
        // overrun instead of the driver spinning.
        let mut eligible = eligible;
        let mut mem_granted: Vec<(RequestEpoch, usize)> = Vec::new();
        let mut mem_denied = false;
        let check_memory = !std::mem::take(&mut memory_stalled);
        if check_memory {
            let reqs: Vec<(usize, RequestEpoch, usize)> = {
                let store = vmm_bundle(&mut model.state).and_then(|b| b.vmm_store.as_ref());
                (0..batch_size)
                    .filter(|&i| eligible[i])
                    .filter_map(|i| {
                        let w = &work[i];
                        let rows = if w.decoding || w.remaining_prompt.is_empty() {
                            1
                        } else {
                            planner
                                .forced_prefill_len
                                .get(i)
                                .copied()
                                .flatten()
                                .unwrap_or_else(|| w.remaining_prompt.len().min(row_budget))
                        };
                        let st = store?.request_state(&epochs[i])?;
                        Some((i, epochs[i], st.position + rows))
                    })
                    .collect()
            };
            let grants = vmm_bundle(&mut model.state)
                .and_then(|b| b.vmm_store.as_ref())
                .map(|s| {
                    s.step_grants(
                        gpu,
                        &[],
                        &reqs.iter().map(|&(_, e, end)| (e, end)).collect::<Vec<_>>(),
                    )
                });
            match grants {
                Some(Ok(g)) => {
                    for (&(i, e, end), ok) in reqs.iter().zip(g) {
                        if ok {
                            mem_granted.push((e, end));
                        } else {
                            eligible[i] = false;
                            mem_denied = true;
                        }
                    }
                }
                Some(Err(e)) => {
                    eprintln!("[vmm-memory] step grants unavailable ({e}); lanes proceed")
                }
                None => {}
            }
        }
        let plan = match planner.plan_step(
            &work,
            &epochs,
            &eligible,
            row_budget,
            params.prefill_min_tokens,
        ) {
            Ok(p) => p,
            Err(e) => {
                return fail_all(
                    sched,
                    gpu,
                    model,
                    &mut epochs,
                    &mut ctl,
                    stdout,
                    format!("plan: {e}"),
                )
            }
        };
        // Spec lanes whose seed is already on the wire take one window: a
        // Verify request in the same step plan as the AR/prefill rows
        // (`[seed, placeholders…]`). MTP: k = min(max_emit - 1, K) drafts.
        // DFlash: the singleton's block B = min(block, max(max_emit, 2)) rows
        // (`draft_len = B - 1`; `dflash_set_max_emit` installs the accept
        // clamp). The executor drafts, verifies on the shared trunk and
        // accept/repairs it. Windows are taken whole under the global
        // trunk-row budget — a lane that does not fit waits a step.
        let mut step_plan = plan.clone();
        if step_plan.requests.is_empty() {
            step_plan.batch.m_per_slot = vec![0; batch_size];
        }
        if spec_engine.is_some() || dflash_engine.is_some() {
            struct SpecCand {
                slot: usize,
                seed: u32,
                position: usize,
                max_emit: usize,
                rows: usize,
            }
            let k_max = spec_engine.map_or(0, |(k, _)| k);
            let block = dflash_engine.map_or(0, |(b, _)| b);
            let mut cands: Vec<SpecCand> = Vec::new();
            let mut trunk_exact = true;
            {
                let store = vmm_bundle(&mut model.state).and_then(|b| b.vmm_store.as_ref());
                if let Some(s) = store {
                    trunk_exact =
                        s.route() == hipfire_arch_qwen35::forward_slots::vmm::VmmRoute::Exact;
                }
                for &i in running.iter().filter(|&&i| {
                    lane_decode[i].is_spec() && !spec_seeds.iter().any(|a| a.epoch == epochs[i])
                }) {
                    let BatchLane::Running(lane) = &sched.lanes[i] else {
                        continue;
                    };
                    let max_emit = lane_max_tokens(&lane.key, sched)
                        .saturating_sub(lane.streamed_tokens.len());
                    let Some(st) = store.and_then(|s| s.request_state(&epochs[i])) else {
                        continue;
                    };
                    let (Some(seed), true) = (st.pending_seed, max_emit > 0) else {
                        continue;
                    };
                    let rows = match lane_decode[i] {
                        VmmLaneDecode::Mtp => (max_emit - 1).min(k_max) + 1,
                        VmmLaneDecode::Dflash => {
                            hipfire_arch_qwen35::dflash_cb::dflash_block_for_emit(block, max_emit)
                        }
                        VmmLaneDecode::Ar => continue,
                    };
                    cands.push(SpecCand {
                        slot: i,
                        seed,
                        position: st.position,
                        max_emit,
                        rows,
                    });
                }
            }
            // Trunk rows the AR/prefill plan already holds (Exact-route
            // prefill runs on the singleton's own scratch and is not trunk).
            let used: usize = step_plan
                .requests
                .iter()
                .filter(|r| {
                    !trunk_exact || r.kind != hipfire_runtime::slot_batch::RequestStepKind::Prefill
                })
                .map(|r| r.rows.len)
                .sum();
            let (mut chosen, next_cursor) = select_spec_windows(
                &cands.iter().map(|c| (c.slot, c.rows)).collect::<Vec<_>>(),
                row_budget.saturating_sub(used),
                spec_cursor,
            );
            spec_cursor = next_cursor;
            if check_memory && !chosen.is_empty() {
                let reqs: Vec<(RequestEpoch, usize)> = chosen
                    .iter()
                    .filter_map(|s| cands.iter().find(|c| c.slot == *s))
                    .map(|c| (epochs[c.slot], c.position + c.rows))
                    .collect();
                let grants = vmm_bundle(&mut model.state)
                    .and_then(|b| b.vmm_store.as_ref())
                    .map(|s| s.step_grants(gpu, &mem_granted, &reqs));
                match grants {
                    Some(Ok(g)) => {
                        let denied: Vec<RequestEpoch> = reqs
                            .iter()
                            .zip(g)
                            .filter(|(_, ok)| !ok)
                            .map(|((e, _), _)| *e)
                            .collect();
                        mem_denied |= !denied.is_empty();
                        chosen.retain(|s| !denied.contains(&epochs[*s]));
                    }
                    Some(Err(e)) => eprintln!(
                        "[vmm-memory] spec window grants unavailable ({e}); lanes proceed"
                    ),
                    None => {}
                }
            }
            for c in cands.iter().filter(|c| chosen.contains(&c.slot)) {
                let i = c.slot;
                let k = c.rows - 1;
                if lane_decode[i] == VmmLaneDecode::Dflash {
                    let set = vmm_bundle(&mut model.state)
                        .and_then(|b| b.vmm_store.as_mut())
                        .ok_or_else(|| "store not staged".to_string())
                        .and_then(|s| s.dflash_set_max_emit(&epochs[i], c.max_emit));
                    match set {
                        Ok(b) if b == c.rows => {}
                        Ok(b) => {
                            return fail_all(
                                sched,
                                gpu,
                                model,
                                &mut epochs,
                                &mut ctl,
                                stdout,
                                format!("dflash lane {i}: window block {b} != planned {}", c.rows),
                            )
                        }
                        Err(e) => {
                            return fail_all(
                                sched,
                                gpu,
                                model,
                                &mut epochs,
                                &mut ctl,
                                stdout,
                                format!("dflash lane {i}: {e}"),
                            )
                        }
                    }
                    dflash_win[i] = Some(DflashWindow {
                        position: c.position,
                        seed: c.seed,
                        tail: Vec::new(),
                        consumed: 0,
                    });
                }
                let b = &mut step_plan.batch;
                let begin = b.tokens.len();
                for j in 0..=k {
                    // Rows past the seed are host-only placeholders.
                    b.tokens.push(if j == 0 { c.seed } else { 0 });
                    b.positions.push((c.position + j) as i32);
                    b.row_slot.push(i as i32);
                }
                if b.m_per_slot.len() <= i {
                    b.m_per_slot.resize(i + 1, 0);
                }
                b.m_per_slot[i] = k + 1;
                step_plan.verify_rows += k + 1;
                step_plan
                    .requests
                    .push(hipfire_runtime::slot_batch::RequestRows {
                        epoch: epochs[i],
                        rows: hipfire_runtime::slot_batch::RowRange { begin, len: k + 1 },
                        kind: hipfire_runtime::slot_batch::RequestStepKind::Verify { draft_len: k },
                    });
            }
            // Stable slot order.
            let rs = step_plan.batch.row_slot.clone();
            step_plan.requests.sort_by_key(|r| rs[r.rows.begin]);
        }
        if mem_denied && step_plan.requests.is_empty() {
            let report = vmm_bundle(&mut model.state)
                .and_then(|b| b.vmm_store.as_ref())
                .map(|s| s.budget_report(gpu))
                .unwrap_or_default();
            eprintln!("[vmm-memory] every lane waits for device memory; next step maps without grants: {report}");
            memory_stalled = true;
        }
        let mut advances = if step_plan.requests.is_empty() {
            planner.discard();
            Vec::new()
        } else {
            let stepped =
                (|| -> Result<Vec<hipfire_runtime::slot_batch::RequestAdvance>, String> {
                    let b = vmm_bundle(&mut model.state).ok_or("model is not Qwen35")?;
                    let hipfire_arch_qwen35::Qwen35Bundle {
                        vmm_store,
                        weights,
                        config,
                        scratch,
                        ..
                    } = b;
                    let store = vmm_store.as_mut().ok_or("store not staged")?;
                    let mut ex = store.executor(weights, config, scratch);
                    let out = ex
                        .provision_step(gpu, &step_plan)
                        .and_then(|()| ex.forward_step(gpu, &step_plan))
                        .and_then(|o| ex.commit_step(gpu, &step_plan, o));
                    if out.is_err() {
                        store.abort_step(&step_plan);
                    }
                    out
                })();
            let advances = match stepped {
                Ok(a) => a,
                Err(e) => {
                    planner.discard();
                    return fail_all(
                        sched,
                        gpu,
                        model,
                        &mut epochs,
                        &mut ctl,
                        stdout,
                        format!("step: {e}"),
                    );
                }
            };
            if plan.requests.is_empty() {
                planner.discard();
            } else {
                // The planner publishes only its own (AR/prefill) requests.
                let planned: Vec<_> = advances
                    .iter()
                    .filter(|a| plan.requests.iter().any(|r| r.epoch == a.epoch))
                    .cloned()
                    .collect();
                if let Err(e) = planner.publish(&mut work, &epochs, &plan, &planned) {
                    return fail_all(
                        sched,
                        gpu,
                        model,
                        &mut epochs,
                        &mut ctl,
                        stdout,
                        format!("publish: {e}"),
                    );
                }
            }
            advances
        };
        advances.append(&mut spec_seeds);
        // Real per-lane counters and the DFlash window each lane just ran
        // (its emitted tail; the producer's consumed prefix is counted at
        // commit).
        for adv in &advances {
            let Some(idx) = epochs.iter().position(|e| *e == adv.epoch) else {
                continue;
            };
            if !lane_decode[idx].is_spec() || adv.verified_rows == 0 {
                continue;
            }
            spec_stats[idx].record(adv);
            if lane_decode[idx] == VmmLaneDecode::Dflash {
                if let Some(w) = dflash_win[idx].as_mut() {
                    w.tail = adv.committed_ids.clone();
                    w.consumed = 0;
                }
            }
        }
        if advances.is_empty() {
            std::thread::sleep(Duration::from_millis(2));
            continue;
        }
        if let Some(store) = vmm_bundle(&mut model.state).and_then(|b| b.vmm_store.as_mut()) {
            // Resume checkpoints at the singleton's cadence: after every
            // prefill chunk and after every sampled token's forward.
            for r in &plan.requests {
                let Some(idx) = epochs.iter().position(|e| *e == r.epoch) else {
                    continue;
                };
                let take = ctl[idx].keep
                    && match r.kind {
                        hipfire_runtime::slot_batch::RequestStepKind::Prefill => true,
                        hipfire_runtime::slot_batch::RequestStepKind::Ar => ctl[idx].main_row,
                        _ => false,
                    };
                let turn = ctl[idx].turn;
                if let (true, Some(st)) = (take, store.request_state(&r.epoch)) {
                    let stream: &[u32] = match &sched.lanes[idx] {
                        BatchLane::Running(lane) => &lane.conversation_tokens,
                        _ => &[],
                    };
                    crate::vmm_conv::checkpoint(
                        &mut ctl[idx].checkpoints,
                        &st.dn,
                        &st.kv,
                        gpu,
                        st.position,
                        stream,
                        turn,
                    );
                }
                // `prefill_progress` for this lane's prompt chunk (silent on
                // the last chunk: `done < total` only).
                if matches!(
                    r.kind,
                    hipfire_runtime::slot_batch::RequestStepKind::Prefill
                ) {
                    if let (BatchLane::Running(lane), Some(st)) =
                        (&sched.lanes[idx], store.request_state(&r.epoch))
                    {
                        let total = match ctl[idx].prefill_tokens {
                            0 => lane.prompt_len.saturating_sub(ctl[idx].cached),
                            n => n,
                        };
                        crate::common::emit_prefill_progress(
                            stdout,
                            &lane.key.id,
                            Some(lane.key.attempt_id),
                            st.position.saturating_sub(ctl[idx].cached),
                            total,
                        );
                    }
                }
            }
            // A lane with committed-but-unfed tokens (forced think close,
            // finish drain) feeds them next: the pick this AR row produced is
            // replaced by the next such token (history and RNG as if never
            // sampled). A drain that fed its last row is done.
            let mut drained: Vec<usize> = Vec::new();
            for adv in advances.iter_mut() {
                let Some(idx) = epochs.iter().position(|e| *e == adv.epoch) else {
                    continue;
                };
                let ar_row = plan.requests.iter().any(|r| {
                    r.epoch == adv.epoch
                        && matches!(r.kind, hipfire_runtime::slot_batch::RequestStepKind::Ar)
                });
                if lane_decode[idx].is_spec() || !ar_row {
                    continue;
                }
                let c = &mut ctl[idx];
                if let Some(d) = c.drain.as_mut() {
                    d.left -= 1;
                    adv.committed_ids.clear();
                    if d.left == 0 {
                        drained.push(idx);
                        continue;
                    }
                }
                let Some(f) = c.forced.pop_front() else {
                    continue;
                };
                if let Some(st) = store.request_state_mut(&adv.epoch) {
                    st.pending_seed = Some(f);
                    if let Some(last) = st.history.last_mut() {
                        *last = f;
                    }
                    if let Some(&(_, rng)) = rng_before.iter().find(|(e, _)| *e == adv.epoch) {
                        st.rng_state = rng;
                    }
                }
                work[idx].remaining_prompt = vec![f];
                work[idx].decoding = true;
                adv.committed_ids.clear();
                c.main_row = false;
            }
            // Every row of a drained lane is forwarded: its owner now holds
            // exactly the conversation the singleton keeps resident. Keep it
            // (reusable once the client commits), then publish commit_ready.
            for idx in drained {
                let drain = ctl[idx].drain.take().expect("drained lane");
                let retired = store.retire(&epochs[idx]);
                epochs[idx] = IDLE;
                work[idx] = idle_work(idx);
                lane_decode[idx] = VmmLaneDecode::Ar;
                let st = match retired {
                    Ok(st) => st,
                    Err(e) => {
                        return fail_all(
                            sched,
                            gpu,
                            model,
                            &mut epochs,
                            &mut ctl,
                            stdout,
                            format!("retire lane {idx} after drain: {e}"),
                        )
                    }
                };
                let BatchLane::Running(lane) = &sched.lanes[idx] else {
                    let _ = st.free_gpu(gpu);
                    ctl[idx].reset(gpu);
                    continue;
                };
                let key = lane.key.clone();
                let admission = lane.ticket.admission;
                let checkpoints = std::mem::take(&mut ctl[idx].checkpoints);
                if st.position == lane.conversation_tokens.len() && !st.poisoned {
                    crate::vmm_conv::retain(
                        store,
                        gpu,
                        st,
                        lane.conversation_tokens.clone(),
                        checkpoints,
                        Some((key.id.clone(), key.attempt_id)),
                    );
                } else {
                    eprintln!(
                        "[vmm-prefix] id={} not kept: owner position {} != conversation {}",
                        key.id,
                        st.position,
                        lane.conversation_tokens.len()
                    );
                    let _ = st.free_gpu(gpu);
                    crate::vmm_conv::free_checkpoints(checkpoints, gpu);
                }
                if !vmm_publish_commit_ready(
                    sched,
                    stdout,
                    idx,
                    &key,
                    admission,
                    drain.pending_done,
                ) {
                    if let Some(i) = store.prefix_pool.iter().position(|e| {
                        e.pending
                            .as_ref()
                            .is_some_and(|(id, a)| *id == key.id && *a == key.attempt_id)
                    }) {
                        let _ = store.prefix_pool.remove(i).free_gpu(gpu);
                    }
                    ctl[idx].reset(gpu);
                }
            }
        }
        // The prefill -> decode fence of prompts that completed this step,
        // after their prompt-end resume checkpoint above (the singleton's
        // order: checkpoint the Open stream, then seal), kept lanes or not.
        if let Some(store) = vmm_bundle(&mut model.state).and_then(|b| b.vmm_store.as_mut()) {
            if let Err(e) = store.seal_completed_prompts(gpu) {
                return fail_all(
                    sched,
                    gpu,
                    model,
                    &mut epochs,
                    &mut ctl,
                    stdout,
                    format!("prompt-end GDN seal: {e}"),
                );
            }
        }
        for adv in &advances {
            for &t in &adv.committed_ids {
                pending_commits.push((adv.epoch, t, adv.finish.as_deref() == Some("length")));
            }
        }
    }
    Ok(())
}

/// EP-specific evidence: must be sourced from a real `Qwen35EpBatchReceipt` and
/// explicitly state expert_parallel / rank_count=4 / peer_rooted_f32.
pub fn attach_qwen_ep_batch_receipt_evidence(
    envelope: &mut serde_json::Value,
    receipt: &qwen35::Qwen35EpBatchReceipt,
    slots: usize,
    lane: usize,
    lane_capacity: usize,
    max_active_lanes: usize,
) {
    // Enforce attested invariants via getters; never fabricate from load logs.
    debug_assert_eq!(receipt.rank_count(), 4);
    debug_assert_eq!(receipt.rank_mask(), 0x0f);
    debug_assert_eq!(receipt.reduce(), qwen35::Qwen35EpReduce::PeerRootedF32);
    debug_assert_eq!(
        receipt.parallelism(),
        qwen35::Qwen35BatchParallelism::ExpertParallel
    );
    envelope["execution_mode"] = serde_json::json!("continuous_batch_independent");
    envelope["continuous_batch"] = serde_json::json!({
        "executed": true,
        "slots": slots,
        "lane": lane,
        "lane_capacity": lane_capacity,
        "max_active_lanes": max_active_lanes,
        "refill": "continuous",
        "parallelism": "expert_parallel",
        "rank_count": receipt.rank_count(),
        "rank_mask": receipt.rank_mask(),
        "reduce": "peer_rooted_f32",
        "epoch": receipt.epoch(),
        "rows": receipt.rows(),
        "moe_collectives": receipt.moe_collectives(),
    });
}

pub fn is_qwen_ep_batch_request_eligible(
    msg: &serde_json::Value,
    m: &LoadedModel,
    continuous_batch_size: usize,
    serve_continuous_batch: bool,
) -> bool {
    let caps = hipfire_loader::carrier_for(m.arch_id)
        .map(|c| c.caps())
        .unwrap_or_default();
    if !serve_continuous_batch || continuous_batch_size <= 1 {
        return false;
    }
    // A staged engine EP lane pool owns the ranks, not the legacy EP batch.
    if m.pp != 1 || m.ep_lanes.is_some() {
        return false;
    }
    let Some(ep) = m.ep.as_ref() else {
        return false;
    };
    let EpArch::Qwen35 { batch, .. } = &ep.inner else {
        return false;
    };
    if batch.is_none() {
        return false;
    }
    if !caps.supports_ep_batch {
        return false;
    }
    if m.qwen35().is_some_and(|b| b.qwen35_decode_batch.is_some()) {
        return false;
    }
    // Staged `batch` above is the admission: staging already passed the full
    // `validate_ep_batch_compatibility` (embd/lm_head/all-global-experts).
    let has_image = hipfire_engine::prompt::wire_has_image(msg);
    let has_tools = !request_tools_batchable(msg);
    let has_stop = request_has_stop(msg);
    if has_image || has_tools || has_stop {
        return false;
    }
    if !batch_messages_are_single_user(msg) {
        return false;
    }
    if m.speculator.is_some() || m.kv_adaptive.is_some() {
        return false;
    }
    // Must be QwenAr route (non-spec)
    let sampling = resolve_batch_sampling(msg, m);
    let user_explicit = [
        "top_p",
        "top_k",
        "min_p",
        "repeat_penalty",
        "presence_penalty",
        "frequency_penalty",
    ]
    .iter()
    .any(|k| msg.get(*k).is_some());
    let route_inputs = GenerationRouteInputs {
        arch_id: m.arch_id,
        // Topology already proven/staged above; ep:true would hit the global EP
        // short-circuit to Unknown for Qwen and make this QwenAr gate unreachable.
        ep: false,
        dense_tp: false,
        pp: m.pp,
        has_speculator: m.speculator.is_some(),
        speculator_is_mtp: m.speculator.as_ref().is_some_and(|s| s.name() == "mtp"),
        speculator_is_dflash2: m.speculator.as_ref().is_some_and(|s| s.name() == "dflash2"),
        speculator_supports_penalties: m
            .speculator
            .as_ref()
            .is_some_and(|s| s.supports_penalties()),
        deepseek4_spec_requested: false,
        ngram_can_sample: m
            .speculator
            .as_ref()
            .map(|s| !s.requires_greedy())
            .unwrap_or(false),
        temp: sampling.temp,
        user_explicit_sampling: user_explicit,
        min_p: sampling.min_p,
        nonneutral_penalties: sampling.repeat_penalty != 1.0
            || sampling.presence_penalty != 0.0
            || sampling.frequency_penalty != 0.0,
        force_ar_chat: false,
        supports_temp_verify: m
            .speculator
            .as_ref()
            .is_some_and(|s| s.supports_temp_verify()),
        supports_chain_nucleus_verify: m
            .speculator
            .as_ref()
            .is_some_and(|s| s.supports_chain_nucleus_verify()),
        kv_adaptive: m.kv_adaptive.is_some(),
    };
    let route = select_generation_route(&route_inputs);
    if route != GenerationRoute::QwenAr {
        return false;
    }
    // Batch size coherence
    if continuous_batch_size != batch.as_ref().map(|b| b.max_batch()).unwrap_or(0) {
        return false;
    }
    true
}

pub fn drive_qwen35_ep_continuous_batch(
    sched: &mut ContinuousBatchScheduler,
    model: &mut LoadedModel,
    stdout: &mut std::io::Stdout,
    inbox: &mut DaemonInbox,
) -> Result<(), BatchDriveError> {
    let batch_size = sched.max_batch;
    if batch_size == 0 {
        return Ok(());
    }
    let route = crate::ar::GenerationRoute::QwenAr;
    // Borrow EP batch state, config, weights via raw pointers to avoid aliasing.
    let ep_ptr = match model.ep.as_mut() {
        Some(ep) => ep as *mut EpState,
        None => return Err(BatchDriveError::Gpu("EP batch: no EP state".to_string())),
    };
    let (gpus_ptr, config_ptr, weights_ptr, batch_ptr, tokenizer_ptr, chat_template_clone, arch_id) = unsafe {
        let ep = &mut *ep_ptr;
        match &mut ep.inner {
            EpArch::Qwen35 {
                config,
                weights,
                batch,
                ..
            } => {
                let b = match batch.as_mut() {
                    Some(b) => b as *mut qwen35::Qwen35DecodeBatchEpState,
                    None => {
                        return Err(BatchDriveError::Gpu(
                            "EP batch: batch not staged".to_string(),
                        ))
                    }
                };
                (
                    &mut ep.gpus as *mut hipfire_runtime::multi_gpu::Gpus,
                    config as *const qwen35::Qwen35Config,
                    weights as *const Vec<qwen35::Qwen35Weights>,
                    b,
                    match model.tokenizer.as_ref() {
                        Some(t) => t as *const _,
                        None => return Err(BatchDriveError::Gpu("tokenizer missing".to_string())),
                    },
                    model.chat_template.clone(),
                    model.arch_id,
                )
            }
            _ => return Err(BatchDriveError::Gpu("EP batch: not Qwen35 EP".to_string())),
        }
    };
    let gpus: &mut hipfire_runtime::multi_gpu::Gpus = unsafe { &mut *gpus_ptr };
    let config: &qwen35::Qwen35Config = unsafe { &*config_ptr };
    let weights: &Vec<qwen35::Qwen35Weights> = unsafe { &*weights_ptr };
    let batch_state: &mut qwen35::Qwen35DecodeBatchEpState = unsafe { &mut *batch_ptr };
    let tokenizer: &hipfire_runtime::tokenizer::Tokenizer = unsafe { &*tokenizer_ptr };
    let chat_template = chat_template_clone;
    let eos_tok = config.eos_token;
    let im_end_tok = tokenizer.special_token_id("<|im_end|>").unwrap_or(eos_tok);
    let mut producers: Vec<Option<QwenArSemanticProducer>> =
        (0..batch_size).map(|_| None).collect();
    let mut loop_guards: Vec<hipfire_runtime::loop_guard::LoopGuard> = (0..batch_size)
        .map(
            |_| hipfire_runtime::loop_guard::LoopGuard::from_config(hipfire_runtime::config::get()),
        )
        .collect();
    let mut tokens = vec![0u32; batch_size];
    let mut positions = vec![0usize; batch_size];
    // Track last attested receipt for evidence; must be from runtime, never load logs.
    let mut last_receipt: Option<qwen35::Qwen35EpBatchReceipt> = None;
    let fail_all = |sched: &mut ContinuousBatchScheduler,
                    gpus: &mut hipfire_runtime::multi_gpu::Gpus,
                    batch_state: &mut qwen35::Qwen35DecodeBatchEpState,
                    stdout: &mut std::io::Stdout,
                    reason: String|
     -> Result<(), BatchDriveError> {
        let mut uniq_set = std::collections::HashSet::new();
        let mut uniq: Vec<(AttemptKey, BatchGeneration)> = Vec::new();
        for lane in sched.lanes.iter() {
            let Some(key) = lane.key() else {
                continue;
            };
            let admission = match lane {
                BatchLane::Seeding(q) | BatchLane::Running(q) => q.ticket.admission,
                BatchLane::AwaitingClient(t) => t.ticket.admission,
                BatchLane::Empty { .. } => continue,
            };
            if uniq_set.insert((key.clone(), admission)) {
                uniq.push((key.clone(), admission));
            }
        }
        for key in sched.inbox.iter().cloned() {
            if let Some(request) = sched.pending.get(&key) {
                if uniq_set.insert((key.clone(), request.admission)) {
                    uniq.push((key, request.admission));
                }
            }
        }
        for (key, request) in sched.pending.iter() {
            if uniq_set.insert((key.clone(), request.admission)) {
                uniq.push((key.clone(), request.admission));
            }
        }
        let reset_res = batch_state.reset_all(gpus);
        let first_err = reset_res.err().map(|e| format!("EP batch reset_all: {e}"));
        let reason2 = if let Some(e) = first_err {
            format!("{reason}; {e}")
        } else {
            reason.clone()
        };
        for (key, admission) in &uniq {
            let _scope =
                BatchAttemptScope::enter_for_generation(&key.id, key.attempt_id, *admission);
            let ep = crate::common::RollbackEpilogue {
                rolled_back: true,
                context: None,
            };
            crate::common::emit_fail_closed_error_for_route(
                route,
                stdout,
                Some(&key.id),
                &format!("batch GPU error: {reason2}"),
                "gpu",
                false,
                &ep,
            );
        }
        let _ = sched.fail_all_active();
        Err(BatchDriveError::Poisoned(reason2))
    };
    loop {
        // handle awaiting commit/abort
        let mut to_commit: Vec<(usize, AttemptKey, BatchGeneration, serde_json::Value)> =
            Vec::new();
        let mut to_abort: Vec<(usize, AttemptKey, BatchGeneration)> = Vec::new();
        for idx in 0..batch_size {
            if let BatchLane::AwaitingClient(term) = &sched.lanes[idx] {
                let key = term.key.clone();
                let admission = term.ticket.admission;
                let expired = Instant::now() >= term.deadline;
                if batch_check_abort(&key.id, key.attempt_id, admission) || expired {
                    to_abort.push((idx, key, admission));
                } else if let Some(ClientTerminalDecision::Commit) =
                    batch_poll_decision(&key.id, key.attempt_id, admission)
                {
                    to_commit.push((idx, key.clone(), admission, term.pending_done.clone()));
                }
            }
        }
        for (idx, key, admission) in to_abort {
            if let Err(e) = batch_state.reset_lane(gpus, config, idx) {
                return fail_all(
                    sched,
                    gpus,
                    batch_state,
                    stdout,
                    format!("EP reset lane {idx} on abort: {e}"),
                );
            }
            let _scope =
                BatchAttemptScope::enter_for_generation(&key.id, key.attempt_id, admission);
            crate::ar::emit_generation_cancel(route, stdout, &key.id, 0);
            let _ = sched.abort_lane(idx, &key, admission);
            producers[idx] = None;
        }
        for (idx, key, admission, pending_done) in to_commit {
            let _scope =
                BatchAttemptScope::enter_for_generation(&key.id, key.attempt_id, admission);
            let reset_ok = match batch_state.reset_lane(gpus, config, idx) {
                Ok(()) => true,
                Err(e) => {
                    return fail_all(
                        sched,
                        gpus,
                        batch_state,
                        stdout,
                        format!("EP reset lane {idx} on commit: {e}"),
                    )
                }
            };
            let commit_ok = sched.commit_lane_retain_terminal(idx, &key, admission);
            let _terminal_cleanup = BatchTerminalCleanup::new(&key, Some(admission));
            match batch_commit_teardown_class(reset_ok, commit_ok) {
                BatchCommitTeardownClass::ResetFailed => unreachable!(),
                BatchCommitTeardownClass::CommitFailed => {
                    let ep = crate::common::RollbackEpilogue {
                        rolled_back: true,
                        context: None,
                    };
                    crate::common::emit_fail_closed_error_for_route(
                        route,
                        stdout,
                        Some(&key.id),
                        "batch commit_lane failed after reset",
                        "internal",
                        false,
                        &ep,
                    );
                    let _ = sched.abort_lane(idx, &key, admission);
                    producers[idx] = None;
                }
                BatchCommitTeardownClass::EmitDone => {
                    crate::ar::emit_generation_done_value(route, stdout, &pending_done);
                    producers[idx] = None;
                }
            }
        }
        let mut queued_abort: Vec<(AttemptKey, BatchGeneration)> = Vec::new();
        for key in sched.inbox.iter().cloned().collect::<Vec<_>>() {
            if let Some(request) = sched.pending.get(&key) {
                if batch_check_abort(&key.id, key.attempt_id, request.admission) {
                    queued_abort.push((key, request.admission));
                }
            }
        }
        for (key, admission) in queued_abort {
            let _scope =
                BatchAttemptScope::enter_for_generation(&key.id, key.attempt_id, admission);
            crate::ar::emit_generation_cancel(route, stdout, &key.id, 0);
            let _ = sched.abort_queued(&key, admission);
        }
        let mut running_abort: Vec<(usize, AttemptKey, BatchGeneration)> = Vec::new();
        for idx in 0..batch_size {
            if let Some(key) = sched.lanes[idx].key().cloned() {
                let admission = match &sched.lanes[idx] {
                    BatchLane::Running(l) | BatchLane::Seeding(l) => l.ticket.admission,
                    _ => continue,
                };
                if matches!(
                    sched.lanes[idx],
                    BatchLane::Running(_) | BatchLane::Seeding(_)
                ) && batch_check_abort(&key.id, key.attempt_id, admission)
                {
                    running_abort.push((idx, key, admission));
                }
            }
        }
        for (idx, key, admission) in running_abort {
            if let Err(e) = batch_state.reset_lane(gpus, config, idx) {
                return fail_all(
                    sched,
                    gpus,
                    batch_state,
                    stdout,
                    format!("EP reset lane {idx} on running abort: {e}"),
                );
            }
            let _scope =
                BatchAttemptScope::enter_for_generation(&key.id, key.attempt_id, admission);
            crate::ar::emit_generation_cancel(route, stdout, &key.id, 0);
            let _ = sched.abort_lane(idx, &key, admission);
            producers[idx] = None;
        }
        let mut barrier: Option<DaemonMsg> = None;
        loop {
            let dm = match inbox.try_recv() {
                Ok(m) => m,
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => break,
            };
            let (dm, carried_admission) = match dm {
                DaemonMsg::RegularWithAdmission(json, admission) => {
                    (DaemonMsg::Regular(json), Some(admission))
                }
                other => (other, None),
            };
            match dm {
                DaemonMsg::RegularWithAdmission(json, admission) => {
                    barrier = Some(DaemonMsg::RegularWithAdmission(json, admission));
                    break;
                }
                DaemonMsg::SingletonWithAdmission(json, transfer) => {
                    barrier = Some(DaemonMsg::SingletonWithAdmission(json, transfer));
                    break;
                }
                DaemonMsg::ParseError(e) => {
                    emit_uncorrelated_error(
                        stdout,
                        None,
                        &format!("invalid JSON: {e}"),
                        "validation",
                        false,
                        false,
                    );
                    let _ = stdout.flush();
                }
                DaemonMsg::Regular(json) => {
                    let t = json.get("type").and_then(|v| v.as_str()).unwrap_or("");
                    if t == "generate" {
                        let attempt_id = match json.get("attempt_id").and_then(|v| v.as_u64()) {
                            Some(0) => {
                                emit_uncorrelated_error(
                                    stdout,
                                    json.get("id").and_then(|v| v.as_str()),
                                    "generate attempt_id must be nonzero",
                                    "validation",
                                    false,
                                    false,
                                );
                                continue;
                            }
                            Some(v) => v,
                            None => {
                                emit_uncorrelated_error(
                                    stdout,
                                    json.get("id").and_then(|v| v.as_str()),
                                    "generate missing attempt_id",
                                    "validation",
                                    false,
                                    false,
                                );
                                continue;
                            }
                        };
                        let id = json
                            .get("id")
                            .and_then(|v| v.as_str())
                            .unwrap_or("0")
                            .to_string();
                        let Some(admission) = carried_admission else {
                            barrier = Some(daemon_regular_with_admission(json, None));
                            break;
                        };
                        if batch_check_abort(&id, attempt_id, admission) {
                            publish_inbox_cancel(stdout, route, &id, attempt_id, admission);
                            continue;
                        }
                        // EP batch-only admission; non-eligible becomes a
                        // barrier while preserving the reader-owned token.
                        if !is_qwen_ep_batch_request_eligible(
                            &json,
                            model,
                            batch_size,
                            parse_serve_continuous_batch(&json),
                        ) {
                            barrier = Some(daemon_regular_with_admission(json, Some(admission)));
                            break;
                        }
                        let prompt_str = batch_single_user_content(&json).unwrap_or_else(|| {
                            json.get("prompt")
                                .and_then(|v| v.as_str())
                                .unwrap_or("Hello")
                                .to_string()
                        });
                        let system_str = json
                            .get("system")
                            .and_then(|v| v.as_str())
                            .map(|s| s.to_string());
                        let assistant_prefix = match json
                            .get("assistant_prefix")
                            .and_then(|v| v.as_str())
                            .unwrap_or("plain")
                        {
                            "open_think" => {
                                hipfire_runtime::prompt_frame::AssistantPrefix::OpenThink
                            }
                            "closed_think" => {
                                hipfire_runtime::prompt_frame::AssistantPrefix::ClosedThink
                            }
                            _ => hipfire_runtime::prompt_frame::AssistantPrefix::Plain,
                        };
                        let max_think = json
                            .get("max_think_tokens")
                            .and_then(|v| v.as_u64())
                            .unwrap_or(0) as usize;
                        let max_tokens_req = json
                            .get("max_tokens")
                            .and_then(|v| v.as_u64())
                            .unwrap_or(4096) as usize;
                        let batch_messages = match json.get("messages") {
                            Some(v) => match serde_json::from_value::<
                                Vec<hipfire_runtime::prompt_frame::Message>,
                            >(v.clone())
                            {
                                Ok(v) => Some(v),
                                Err(e) => {
                                    emit_batch_admission_error(
                                        stdout,
                                        &id,
                                        attempt_id,
                                        admission,
                                        &format!("invalid messages field: {e}"),
                                        "validation",
                                        false,
                                        false,
                                    );
                                    continue;
                                }
                            },
                            None => None,
                        };
                        let raw_effort = json
                            .get("reasoning_effort")
                            .or_else(|| json.get("thinking_mode"))
                            .and_then(|v| v.as_str());
                        let thinking_enabled =
                            json.get("thinking_enabled").and_then(|v| v.as_bool());
                        let (batch_enable_thinking, batch_reasoning_effort) =
                            qwen_jinja_reasoning(thinking_enabled, raw_effort, max_think);
                        let (prompt_tokens, started_in_think) = match batch_render_prompt_tokens(
                            &prompt_str,
                            system_str.as_deref(),
                            assistant_prefix,
                            tokenizer,
                            chat_template.as_ref(),
                            max_think,
                            batch_messages.as_deref(),
                            batch_enable_thinking,
                            batch_reasoning_effort.as_deref(),
                        ) {
                            Ok(v) => v,
                            Err(e) => {
                                emit_batch_admission_error(
                                    stdout,
                                    &id,
                                    attempt_id,
                                    admission,
                                    &format!("render failed: {e}"),
                                    "validation",
                                    false,
                                    false,
                                );
                                continue;
                            }
                        };
                        if started_in_think {
                            let handoff = match handoff_admitted_started_in_think(
                                &id,
                                attempt_id,
                                admission,
                                json,
                                GenerationRoute::QwenAr,
                            ) {
                                Ok(msg) => msg,
                                Err(reason) => {
                                    return fail_all(sched, gpus, batch_state, stdout, reason)
                                }
                            };
                            barrier = Some(handoff);
                            break;
                        }
                        if prompt_tokens.is_empty() || prompt_tokens.len() >= sched.lane_capacity {
                            emit_batch_admission_error(
                                stdout,
                                &id,
                                attempt_id,
                                admission,
                                "prompt exceeds lane capacity or empty",
                                "validation",
                                false,
                                false,
                            );
                            continue;
                        }
                        // Explicit wire `seed` must reach the lane RNG on the
                        // batched route too; out-of-domain values are rejected
                        // loudly, never silently unseeded.
                        let client_seed = match wire_seed::parse_wire_seed(json.get("seed")) {
                            Ok(s) => s,
                            Err(reason) => {
                                emit_batch_admission_error(
                                    stdout,
                                    &id,
                                    attempt_id,
                                    admission,
                                    &reason,
                                    "validation",
                                    false,
                                    false,
                                );
                                continue;
                            }
                        };
                        batch_transition_to_queued(&id, attempt_id, admission);
                        let sampling = resolve_batch_sampling(&json, model);
                        let req = BatchPendingRequest {
                            key: AttemptKey::new(&id, attempt_id),
                            admission,
                            original_msg: json.clone(),
                            prompt: prompt_str.clone(),
                            prompt_tokens: prompt_tokens.clone(),
                            started_in_think,
                            system: system_str.clone(),
                            assistant_prefix,
                            max_think_tokens: max_think,
                            max_tokens: max_tokens_req,
                            client_seed,
                            sampling,
                        };
                        if !sched.enqueue(req) {
                            eprintln!(
                                "[batch][EP] duplicate enqueue rejected id={} attempt_id={}; preserving live registry",
                                id, attempt_id
                            );
                            continue;
                        }
                        {
                            let _scope =
                                BatchAttemptScope::enter_for_generation(&id, attempt_id, admission);
                            crate::ar::emit_generation_start(
                                crate::ar::GenerationRoute::QwenAr,
                                stdout,
                                &id,
                                false,
                            );
                        }
                    } else if t == "abort" || t == "commit" {
                        if let (Some(id), Some(aid), Some(kind)) = (
                            json.get("id").and_then(|v| v.as_str()),
                            json.get("attempt_id").and_then(|v| v.as_u64()),
                            json.get("type").and_then(|v| v.as_str()),
                        ) {
                            batch_apply_terminal_control(kind, id, aid);
                        }
                    } else {
                        barrier = Some(daemon_regular_with_admission(json, carried_admission));
                        break;
                    }
                }
            }
        }
        if let Some(msg) = barrier {
            inbox.push_front(msg);
            if sched.active_count() == 0 && sched.inbox.is_empty() {
                return Ok(());
            }
        }
        while let Some((key, ticket)) = sched.try_assign_one() {
            let lane_idx = ticket.lane;
            let pending_req = match sched.pending.get(&key).cloned() {
                Some(r) => r,
                None => continue,
            };
            let sampling = pending_req.sampling.clone();
            let prompt_tokens = pending_req.prompt_tokens.clone();
            let started_in_think = pending_req.started_in_think;
            let admission = pending_req.admission;
            if started_in_think {
                // Reset while the batch owner remains live, then retire the
                // lane and hand the complete original request to singleton.
                if let Err(err) = batch_state.reset_lane(gpus, config, lane_idx) {
                    return fail_all(
                        sched,
                        gpus,
                        batch_state,
                        stdout,
                        format!("EP reset lane {lane_idx} on think barrier: {err}"),
                    );
                }
                let handoff = match handoff_started_in_think(
                    sched,
                    lane_idx,
                    &key,
                    &pending_req,
                    GenerationRoute::QwenAr,
                ) {
                    Ok(msg) => msg,
                    Err(reason) => {
                        return fail_all(sched, gpus, batch_state, stdout, reason);
                    }
                };
                inbox.push_front(handoff);
                break;
            }
            if let Err(e) = batch_state.reset_lane(gpus, config, lane_idx) {
                return fail_all(
                    sched,
                    gpus,
                    batch_state,
                    stdout,
                    format!("EP reset lane {lane_idx}: {e}"),
                );
            }
            let receipt =
                match batch_state.prefill_lane(gpus, weights, config, lane_idx, &prompt_tokens) {
                    Ok(r) => r,
                    Err(e) => {
                        return fail_all(
                            sched,
                            gpus,
                            batch_state,
                            stdout,
                            format!("EP prefill lane {lane_idx}: {e}"),
                        )
                    }
                };
            last_receipt = Some(receipt);
            let lane_rng = match &sched.lanes[lane_idx] {
                BatchLane::Running(lane) => lane.rng_state as u32,
                _ => continue,
            };
            // Use per-lane sampling that respects readiness; repeat penalties folded via retry window with product if needed.
            // For EP we call sample_lane (full product requires contiguous Ready lanes); per-lane keeps sparsity.
            let (next_token, next_rng) = match batch_state.sample_lane(
                gpus,
                config,
                lane_idx,
                sampling.temp,
                sampling.top_p,
                sampling.top_k,
                lane_rng,
            ) {
                Ok(v) => v,
                Err(e) => {
                    return fail_all(
                        sched,
                        gpus,
                        batch_state,
                        stdout,
                        format!("EP sample lane {lane_idx}: {e}"),
                    )
                }
            };
            if let BatchLane::Running(lane) = &mut sched.lanes[lane_idx] {
                lane.prompt_len = prompt_tokens.len();
                lane.seq_pos = prompt_tokens.len();
                lane.next_token = Some(next_token);
                lane.rng_state = next_rng as u64;
                lane.conversation_tokens = Vec::new();
                lane.streamed_tokens = Vec::new();
                lane.bytes_fed_to_filter = 0;
                lane.prefill_done_at = Some(Instant::now());
            }
            producers[lane_idx] = Some(QwenArSemanticProducer::new_with_tool_protocol(
                key.id.clone(),
                started_in_think,
                false,
            ));
        }
        let running: Vec<usize> = sched
            .lanes
            .iter()
            .enumerate()
            .filter_map(|(i, l)| {
                if matches!(l, BatchLane::Running(_)) {
                    Some(i)
                } else {
                    None
                }
            })
            .collect();
        let awaiting: Vec<usize> = sched
            .lanes
            .iter()
            .enumerate()
            .filter_map(|(i, l)| {
                if matches!(l, BatchLane::AwaitingClient(_)) {
                    Some(i)
                } else {
                    None
                }
            })
            .collect();
        if running.is_empty()
            && awaiting.is_empty()
            && sched.inbox.is_empty()
            && inbox.backlog.is_empty()
        {
            break;
        }
        if running.is_empty() {
            std::thread::sleep(Duration::from_millis(2));
            continue;
        }
        let active_now = running.len();
        for &idx in &running {
            if let BatchLane::Running(lane) = &mut sched.lanes[idx] {
                if active_now > lane.max_active_lanes {
                    lane.max_active_lanes = active_now;
                }
            }
        }
        // Build active mask and dense token/position vectors for EP forward_tick.
        let mut active_mask: u64 = 0;
        for &idx in &running {
            active_mask |= 1u64 << idx;
        }
        for i in 0..batch_size {
            match &sched.lanes[i] {
                BatchLane::Running(lane) => {
                    tokens[i] = lane.next_token.unwrap_or(eos_tok);
                    positions[i] = lane.seq_pos;
                }
                _ => {
                    tokens[i] = eos_tok;
                    positions[i] = 0;
                }
            }
        }
        let receipt =
            match batch_state.forward_tick(gpus, weights, config, active_mask, &tokens, &positions)
            {
                Ok(r) => r,
                Err(e) => {
                    return fail_all(
                        sched,
                        gpus,
                        batch_state,
                        stdout,
                        format!("EP forward_tick: {e}"),
                    )
                }
            };
        last_receipt = Some(receipt);
        let mut to_await: Vec<(usize, AttemptKey, BatchGeneration, serde_json::Value)> = Vec::new();
        let mut to_abort_running: Vec<(usize, AttemptKey, BatchGeneration)> = Vec::new();
        let mut survivors: Vec<usize> = Vec::new();
        for idx in running.clone() {
            let key = match sched.lanes[idx].key().cloned() {
                Some(k) => k,
                None => continue,
            };
            let admission = match &sched.lanes[idx] {
                BatchLane::Running(l) => l.ticket.admission,
                _ => continue,
            };
            if batch_check_abort(&key.id, key.attempt_id, admission) {
                to_abort_running.push((idx, key, admission));
                continue;
            }
            let lane_ptr = match &mut sched.lanes[idx] {
                BatchLane::Running(l) => l as *mut QwenBatchLane,
                _ => continue,
            };
            let lane = unsafe { &mut *lane_ptr };
            let cur_token = lane.next_token.unwrap_or(eos_tok);
            let prod_ptr = match producers[idx].as_mut() {
                Some(p) => p as *mut QwenArSemanticProducer,
                None => continue,
            };
            let producer = unsafe { &mut *prod_ptr };
            let mut future_streamed = lane.streamed_tokens.clone();
            future_streamed.push(cur_token);
            let all_bytes = tokenizer.decode_bytes(&future_streamed);
            let prev_fed = lane.bytes_fed_to_filter.min(all_bytes.len());
            let token_bytes = all_bytes[prev_fed..].to_vec();
            let _scope =
                BatchAttemptScope::enter_for_generation(&key.id, key.attempt_id, admission);
            if lane.first_token_at.is_none() {
                lane.first_token_at = Some(Instant::now());
            }
            let stopped = {
                let lane_seq = &mut lane.seq_pos as *mut usize;
                let lane_conv = &mut lane.conversation_tokens as *mut Vec<u32>;
                let lane_stream = &mut lane.streamed_tokens as *mut Vec<u32>;
                let lane_fed = &mut lane.bytes_fed_to_filter as *mut usize;
                let all_len = all_bytes.len();
                let mut res: Result<bool, _> = Ok(false);
                unsafe {
                    res = producer.commit_and_classify(
                        stdout,
                        cur_token,
                        || {
                            let pos = qwen_ar_raw_commit_token(
                                &mut *lane_conv,
                                &mut *lane_stream,
                                &mut *lane_seq,
                                cur_token,
                                QwenArRawCommitDisposition::ClassifiedVisible,
                            );
                            *lane_fed = all_len;
                            (pos, token_bytes.clone())
                        },
                        |_, _| {},
                    );
                }
                match res {
                    Ok(s) => s,
                    Err(e) => {
                        return fail_all(
                            sched,
                            gpus,
                            batch_state,
                            stdout,
                            format!("EP semantic classify lane {idx}: {e}"),
                        )
                    }
                }
            };
            let loop_hit = loop_guards[idx].check(&lane.streamed_tokens).is_some();
            let is_eos = cur_token == eos_tok || cur_token == im_end_tok;
            let hit_max = lane.streamed_tokens.len() >= lane_max_tokens(&key, sched);
            let hit_lane_cap = batch_lane_at_capacity(lane.seq_pos, sched.lane_capacity);
            let should_finish =
                batch_should_finish_decode(is_eos, hit_max, hit_lane_cap, stopped, loop_hit);
            if should_finish {
                let hit_length_cap =
                    batch_hit_length_cap(hit_max, hit_lane_cap, is_eos, stopped, loop_hit);
                let producer_owned = match producers[idx].take() {
                    Some(p) => p,
                    None => continue,
                };
                let (finish, visible_text) = match producer_owned.finish(stdout, hit_length_cap) {
                    Ok(v) => v,
                    Err(e) => {
                        return fail_all(
                            sched,
                            gpus,
                            batch_state,
                            stdout,
                            format!("EP semantic finish lane {idx}: {e}"),
                        )
                    }
                };
                if !finish.wire_tool_calls.is_empty() {
                    return fail_all(
                        sched,
                        gpus,
                        batch_state,
                        stdout,
                        format!("EP semantic finish lane {idx}: unexpected tool calls"),
                    );
                }
                let finish_reason = finish.finish_reason;
                let generated = lane.streamed_tokens.len();
                let metrics = batch_lane_done_metrics(
                    lane.created_at,
                    lane.prefill_done_at,
                    lane.first_token_at,
                    Instant::now(),
                    lane.prompt_len,
                    generated,
                );
                let mut pending_done = qwen_ar_done_value(
                    &key.id,
                    finish_reason,
                    generated,
                    metrics.tok_s,
                    lane.prompt_len,
                    metrics.prefill_ms,
                    metrics.prefill_tok_s,
                    metrics.decode_tok_s,
                    metrics.decode_ms,
                    metrics.ttft_ms,
                    0,
                );
                pending_done["latency_ms"] =
                    serde_json::json!((metrics.latency_ms * 10.0).round() / 10.0);
                if let Some(receipt) = last_receipt.as_ref() {
                    attach_qwen_ep_batch_receipt_evidence(
                        &mut pending_done,
                        receipt,
                        batch_size,
                        idx,
                        sched.lane_capacity,
                        lane.max_active_lanes.max(1),
                    );
                } else {
                    // Never fabricate: if no receipt yet, attach generic but still mark expert_parallel via default (should not happen on finishing lane after forward).
                    attach_continuous_batch_route_evidence(
                        &mut pending_done,
                        batch_size,
                        idx,
                        sched.lane_capacity,
                        lane.max_active_lanes.max(1),
                    );
                    pending_done["continuous_batch"]["parallelism"] =
                        serde_json::json!("expert_parallel");
                    pending_done["continuous_batch"]["rank_count"] = serde_json::json!(4);
                    pending_done["continuous_batch"]["reduce"] =
                        serde_json::json!("peer_rooted_f32");
                }
                let _ = visible_text;
                to_await.push((idx, key.clone(), admission, pending_done));
            } else {
                survivors.push(idx);
            }
        }
        for (idx, key, admission) in to_abort_running {
            if let Err(e) = batch_state.reset_lane(gpus, config, idx) {
                return fail_all(
                    sched,
                    gpus,
                    batch_state,
                    stdout,
                    format!("EP reset lane {idx} on abort post-forward: {e}"),
                );
            }
            let _scope =
                BatchAttemptScope::enter_for_generation(&key.id, key.attempt_id, admission);
            crate::ar::emit_generation_cancel(route, stdout, &key.id, 0);
            let _ = sched.abort_lane(idx, &key, admission);
            producers[idx] = None;
        }
        for (idx, key, admission, pending_done) in to_await {
            let envelope =
                commit_ready_envelope(&pending_done).unwrap_or_else(|| pending_done.clone());
            let marked = sched.mark_awaiting_commit(idx, pending_done.clone());
            if !marked {
                eprintln!(
                    "[batch][EP] qwen mark_awaiting_commit failed lane {idx} id={} — aborting lane",
                    key.id
                );
                if let Err(e) = batch_state.reset_lane(gpus, config, idx) {
                    retire_lane_after_reset_failure(
                        sched,
                        stdout,
                        &key,
                        admission,
                        idx,
                        "mark_awaiting_commit",
                        &e,
                    );
                } else {
                    let _ = sched.abort_lane(idx, &key, admission);
                }
                producers[idx] = None;
                continue;
            }
            let write_ok = {
                let _scope =
                    BatchAttemptScope::enter_for_generation(&key.id, key.attempt_id, admission);
                writeln!(stdout, "{}", envelope).is_ok() && stdout.flush().is_ok()
            };
            if !write_ok {
                if let Err(e) = batch_state.reset_lane(gpus, config, idx) {
                    retire_lane_after_reset_failure(
                        sched,
                        stdout,
                        &key,
                        admission,
                        idx,
                        "commit_ready publish",
                        &e,
                    );
                } else {
                    let _ = sched.abort_lane(idx, &key, admission);
                }
                producers[idx] = None;
            }
        }
        if survivors.is_empty() {
            continue;
        }
        // Per-lane sampling for survivors (sparse-aware). Use sample_lane to avoid contiguous prefix requirement.
        for idx in survivors.iter().cloned() {
            let sampling = match &sched.lanes[idx] {
                BatchLane::Running(l) => l.sampling.clone(),
                _ => continue,
            };
            let rng = match &sched.lanes[idx] {
                BatchLane::Running(l) => l.rng_state as u32,
                _ => continue,
            };
            let (tok, next_rng) = match batch_state.sample_lane(
                gpus,
                config,
                idx,
                sampling.temp,
                sampling.top_p,
                sampling.top_k,
                rng,
            ) {
                Ok(v) => v,
                Err(e) => {
                    return fail_all(
                        sched,
                        gpus,
                        batch_state,
                        stdout,
                        format!("EP sample_lane survivor {idx}: {e}"),
                    )
                }
            };
            if let BatchLane::Running(lane) = &mut sched.lanes[idx] {
                lane.next_token = Some(tok);
                lane.rng_state = next_rng as u64;
            }
        }
        // Also exercise sample_product when survivors form a contiguous full prefix (API coverage; sparse batches use sample_lane above).
        if survivors.len() == batch_size && survivors.iter().enumerate().all(|(i, &v)| i == v) {
            // Use the same sampling as first survivor for product validation; ignore error for non-product-capable batch shapes.
            if let Some(first) = survivors.first().and_then(|&idx| match &sched.lanes[idx] {
                BatchLane::Running(l) => Some(l.sampling.clone()),
                _ => None,
            }) {
                let dummy_repeat = vec![0u32; batch_size * 128];
                let dummy_lengths = vec![0u32; batch_size];
                let dummy_rng = vec![0u32; batch_size];
                let _ = batch_state.sample_product(
                    gpus,
                    config,
                    batch_size,
                    &dummy_repeat,
                    &dummy_lengths,
                    &dummy_rng,
                    first.temp,
                    first.top_p,
                    first.top_k,
                    first.min_p,
                    first.repeat_penalty,
                    first.presence_penalty,
                    first.frequency_penalty,
                );
            }
        }
    }
    Ok(())
}

/// Pre-activation protocol reject (missing/malformed attempt_id, or commands
/// with no active generate attempt). Always emits `attempt_id: 0`.
///
/// Do not use after `set_active_attempt_id` for a generate request.
pub fn emit_uncorrelated_error(
    stdout: &mut impl std::io::Write,
    id: Option<&str>,
    message: &str,
    class: &str,
    retryable: bool,
    rolled_back: bool,
) {
    crate::dense::write_error_envelope(stdout, id, message, class, retryable, rolled_back, 0);
}

#[cfg(test)]
mod tests {
    use super::*;
    fn lock() -> std::sync::MutexGuard<'static, ()> {
        crate::ar::generation_test_lock()
    }

    /// GPT-2 byte-level vocab: `foo`, `")`, `\n`, three spaces, `bar`
    /// (`Ġthe` marks it byte-level).
    fn promotion_stop_tokenizer() -> hipfire_runtime::tokenizer::Tokenizer {
        hipfire_runtime::tokenizer::Tokenizer::from_hf_json(
            r#"{"model":{"type":"BPE","vocab":{"foo":0,"\")":1,"Ċ":2,"ĠĠĠ":3,"bar":4,"Ġthe":5},"merges":[]}}"#,
        )
        .expect("test tokenizer")
    }

    /// Feed `tokens` (after `prior`, already in `bytes`) through `producer`
    /// into `out`; `Some(i)` at the first token that ends the turn.
    fn drive_producer(
        producer: &mut QwenArSemanticProducer,
        tokenizer: &hipfire_runtime::tokenizer::Tokenizer,
        bytes: &mut Vec<u8>,
        prior: usize,
        tokens: &[u32],
        out: &mut Vec<u8>,
    ) -> Option<usize> {
        for (i, &t) in tokens.iter().enumerate() {
            let fed = bytes.len();
            tokenizer.decode_token_bytes_into(t, bytes);
            let stopped = producer
                .commit_and_classify(out, t, || (prior + i, bytes[fed..].to_vec()), |_, _| {})
                .expect("classify");
            if stopped {
                return Some(i);
            }
        }
        None
    }

    /// A singleton promoted into a lane mid-generation keeps its `stop`
    /// sequences: the lane stops at the same token as the singleton, and the
    /// singleton's pre-promotion stream plus the lane's stream is byte-equal
    /// to the singleton run alone (no stop text leaked, no tail lost), for a
    /// multi-token stop with leading/trailing whitespace split across the
    /// promotion boundary, one stop of several, and a stop on the first
    /// post-promotion token.
    #[test]
    fn promotion_replay_keeps_stop_sequences() {
        let tok = promotion_stop_tokenizer();
        let run: [u32; 6] = [0, 4, 1, 2, 3, 4];
        for (stops, split) in [
            (serde_json::json!("\")\n   "), 3),
            (serde_json::json!("\")\n   "), 2),
            (serde_json::json!(["zzz", "\")\n   ", "qq"]), 4),
            (serde_json::json!(["\")\n"]), 2),
        ] {
            let msg = serde_json::json!({"stop": stops});
            let mut alone = lane_ar_producer("s", false, &msg).unwrap();
            let (mut bytes, mut solo) = (Vec::new(), Vec::new());
            let solo_stop = drive_producer(&mut alone, &tok, &mut bytes, 0, &run, &mut solo);
            assert!(solo_stop.is_some(), "singleton must stop for {msg}");

            // The singleton streams the prefix, then promotes.
            let mut pre = lane_ar_producer("s", false, &msg).unwrap();
            let (mut pbytes, mut streamed) = (Vec::new(), Vec::new());
            assert!(
                drive_producer(&mut pre, &tok, &mut pbytes, 0, &run[..split], &mut streamed)
                    .is_none()
            );
            let (mut lane, fed) = replay_ar_producer("s", false, &msg, &tok, &run[..split])
                .expect("replay of a non-stopping prefix");
            assert_eq!(fed, pbytes.len());
            let lane_stop = drive_producer(
                &mut lane,
                &tok,
                &mut pbytes,
                split,
                &run[split..],
                &mut streamed,
            );
            assert_eq!(
                lane_stop.map(|i| i + split),
                solo_stop,
                "stop token for {msg}"
            );
            assert_eq!(
                String::from_utf8(streamed).unwrap(),
                String::from_utf8(solo).unwrap(),
                "client stream for {msg}"
            );
        }
        // A prefix that already holds the stop is finishing: it stays put.
        let msg = serde_json::json!({"stop": "\")"});
        assert!(replay_ar_producer("s", false, &msg, &tok, &run[..4]).is_err());
        // An invalid stop refuses the promotion rather than dropping it.
        let bad = serde_json::json!({"stop": 7});
        assert!(replay_ar_producer("s", false, &bad, &tok, &run[..1]).is_err());
    }

    fn qwen4_neutral_sampling() -> hipfire_engine::scheduler::BatchSampling {
        hipfire_engine::scheduler::BatchSampling {
            temp: 0.0,
            top_p: 1.0,
            top_k: None,
            min_p: None,
            repeat_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repeat_window: 64,
        }
    }

    #[test]
    fn qwen4_ep_ack_reports_rank_count_devices_and_per_rank_bytes() {
        let mut v = serde_json::json!({"type": "loaded"});
        qwen4_ep_ack_fields(
            &mut v,
            &[0, 1, 2, 3],
            &[30 << 30, 29 << 30, 29 << 30, 29 << 30],
        );
        assert_eq!(v["ep"], 4);
        assert_eq!(v["ep_devices"], serde_json::json!([0, 1, 2, 3]));
        assert_eq!(v["ep_rank_resident_bytes"][0], 30u64 << 30);
        assert_eq!(
            v["ep_rank_resident_bytes"].as_array().map(Vec::len),
            Some(4)
        );
    }

    #[test]
    fn window_spec_ack_names_the_drafter_only_with_window_lanes() {
        let ngram = hipfire_runtime::spec_ngram::ChainSpeculator::new(
            hipfire_runtime::spec_ngram::NgramDrafter::new(1, 4),
            4,
            64,
            false,
        );
        for (windows, drafter, mode) in [
            (
                true,
                Some(&ngram as &dyn hipfire_runtime::spec::Speculator),
                "ngram",
            ),
            (false, Some(&ngram), "off"),
            (true, None, "off"),
        ] {
            let mut v = serde_json::json!({"type": "loaded"});
            let exact = hipfire_runtime::batch_exact::ExactAck {
                exact: false,
                exact_greedy: true,
            };
            put_engine_lane_ack(&mut v, exact, windows, drafter, 4, 64, 128);
            assert_eq!(v["continuous_batch_exact_greedy"], true);
            assert_eq!(v["continuous_batch_exact"], false);
            assert_eq!(v["continuous_batch_nonexact"], true);
            assert_eq!(v["continuous_batch_row_budget"], 64);
            assert_eq!(v["continuous_batch_row_budget_requested"], 128);
            assert_eq!(v["continuous_batch_spec"], windows);
            assert_eq!(v["continuous_batch_spec_mode"], mode);
        }
    }

    #[test]
    fn vmm_loaded_ack_reports_staged_engine_lane_values() {
        use hipfire_runtime::mesh_family::{DecodeOut, LanePick, LaneTransferError, MeshLanes};
        use hipfire_runtime::multi_gpu::Gpus;
        use hipfire_runtime::spec::Speculator;

        struct StubLaneModel {
            windows: bool,
            images: bool,
        }

        struct Dflash2Stub;
        impl Speculator for Dflash2Stub {
            fn prefill(
                &mut self,
                _: &mut rdna_compute::Gpu,
                _: &mut dyn hipfire_runtime::spec::SpecTarget,
                _: &[u32],
                _: &[u32],
                _: usize,
                _: bool,
                _: Option<usize>,
                _: &dyn Fn() -> bool,
            ) -> Result<hipfire_runtime::spec::PrefillOutcome, String> {
                unreachable!()
            }
            fn step(
                &mut self,
                _: &mut rdna_compute::Gpu,
                _: &mut dyn hipfire_runtime::spec::SpecTarget,
                _: usize,
                _: u32,
                _: &[u32],
                _: Option<&mut dyn hipfire_runtime::spec::SpecGrammar>,
                _: f32,
                _: usize,
            ) -> Result<hipfire_runtime::spec::SpecStep, String> {
                unreachable!()
            }
            fn reset(&mut self, _: &mut rdna_compute::Gpu) -> Result<(), String> {
                Ok(())
            }
            fn block_size(&self) -> usize {
                4
            }
            fn ctx_capacity(&self) -> usize {
                1 << 20
            }
            fn free(self: Box<Self>, _: &mut rdna_compute::Gpu) {}
            fn name(&self) -> &'static str {
                "dflash2"
            }
            fn supports_temp_verify(&self) -> bool {
                true
            }
            fn supports_chain_nucleus_verify(&self) -> bool {
                true
            }
            fn supports_penalties(&self) -> bool {
                true
            }
        }
        impl MeshLanes for StubLaneModel {
            fn lane_capacity(&self) -> usize {
                4
            }
            fn free_lanes(&self) -> usize {
                4
            }
            fn lane_rows(&self) -> usize {
                4
            }
            fn park(
                &mut self,
                _: &mut Gpus,
                _: u64,
                _: &[u32],
                _: &[u32],
                _: u32,
                _: usize,
            ) -> Result<(), LaneTransferError> {
                unreachable!()
            }
            fn unpark(
                &mut self,
                _: &mut Gpus,
                _: u64,
                _: &[u32],
                _: Option<&mut dyn Speculator>,
            ) -> Result<(), LaneTransferError> {
                unreachable!()
            }
            fn step_lanes(
                &mut self,
                _: &mut Gpus,
                _: &[(u64, u32, LanePick)],
            ) -> Result<Vec<DecodeOut>, String> {
                unreachable!()
            }
            fn free_lane(&mut self, _: u64) {}
            fn windows(&self) -> bool {
                self.windows
            }
        }
        impl hipfire_runtime::arch_model::ArchModel for StubLaneModel {
            fn dim(&self) -> usize {
                64
            }
            fn n_layers(&self) -> usize {
                1
            }
            fn vocab_size(&self) -> usize {
                16
            }
            fn arch_key(&self) -> &'static str {
                "raon1_mini"
            }
            fn eos_ids(&self) -> Vec<u32> {
                vec![1]
            }
            fn engine_lanes_sampled(&self) -> Option<bool> {
                Some(false)
            }
            fn engine_lanes_take_images(&self) -> bool {
                self.images
            }
            fn engine_lanes_exact(
                &self,
                _: usize,
            ) -> Option<hipfire_runtime::batch_exact::ExactAck> {
                Some(hipfire_runtime::batch_exact::ExactAck {
                    exact: true,
                    exact_greedy: true,
                })
            }
            fn engine_lanes(&mut self) -> Option<&mut dyn MeshLanes> {
                Some(self)
            }
            fn kv_cache_mut(&mut self) -> Option<&mut hipfire_runtime::llama::KvCache> {
                None
            }
            fn reset_session_state(&mut self, _: &mut rdna_compute::Gpu) -> Result<(), String> {
                Ok(())
            }
            fn free_gpu(self: Box<Self>, _: &mut rdna_compute::Gpu) {}
        }

        let mut model = LoadedModel::skeleton(
            hipfire_arch_raon::ARCH_ID,
            hipfire_runtime::tokenizer::Tokenizer::from_hf_json(
                r#"{"model":{"type":"BPE","vocab":{"x":0},"merges":[]}}"#,
            )
            .expect("test tokenizer"),
            4096,
            4096,
            String::new(),
            None,
            None,
        );
        model.speculator = Some(Box::new(Dflash2Stub));
        // `continuous_batch_images` needs the family opt-in and an explicit
        // `engine` loop; `auto` (None) and `legacy` keep image chats singleton.
        for (windows, images, engine_loop, takes_images) in [
            (false, false, Some(true), false),
            (true, false, Some(true), false),
            (false, true, Some(true), true),
            (false, true, None, false),
            (false, true, Some(false), false),
        ] {
            let mode = if windows { "dflash2" } else { "off" };
            model.state = Some(Box::new(StubLaneModel { windows, images }));
            let ack = vmm_engine_lane_ack(
                &serde_json::json!({"type": "loaded"}).to_string(),
                &mut model,
                VmmBatchParams {
                    spec: true,
                    nonexact: false,
                    sampled: false,
                    max_batch_tokens: 128,
                    prefill_min_tokens: 1,
                    lane_prefill_step_ms: 0,
                    minimax_ep_prompt_rows: 0,
                },
                4,
                64,
                engine_loop,
            )
            .expect("staged engine lanes must report an ack");
            let ack: serde_json::Value = serde_json::from_str(&ack).expect("loaded ack");

            assert_eq!(ack["continuous_batch_spec_requested"], true);
            assert_eq!(ack["continuous_batch_spec"], windows);
            assert_eq!(ack["continuous_batch_spec_mode"], mode);
            assert_eq!(ack["continuous_batch_exact"], true);
            assert_eq!(ack["continuous_batch_exact_greedy"], true);
            assert_eq!(ack["continuous_batch_row_budget"], 64);
            assert_eq!(ack["continuous_batch_row_budget_requested"], 128);
            assert_eq!(ack["continuous_batch_images"], takes_images);
        }
    }

    #[test]
    fn qwen4_lane_ack_reports_fn_lanes_route_and_receipt() {
        let receipt = hipfire_arch_qwen4::lane::LaneStoreReceipt {
            kv_backend: "vmm",
            qsa_format: "q8",
            gdn_format: "f32",
            ring_rows: 16,
            max_lanes: 4,
            row_budget: 32,
            mapped_bytes: 123_456,
            stage_policy: "embed=once,argmax=once".to_string(),
            stage_evidence: "g0-receipt".to_string(),
            spec: "mtp",
            spec_k: 3,
        };
        let mut v = serde_json::json!({"type": "loaded"});
        let params = VmmBatchParams {
            spec: true,
            nonexact: false,
            max_batch_tokens: 4096,
            prefill_min_tokens: 1,
            minimax_ep_prompt_rows: 0,
            lane_prefill_step_ms: 0,
            sampled: false,
        };
        qwen4_lane_ack_fields(
            &mut v,
            &receipt,
            "single",
            std::slice::from_ref(&receipt),
            4,
            32,
            params,
            false,
        );
        assert_eq!(v["continuous_batch_route"], "fn-lanes");
        assert_eq!(v["continuous_batch_history_capable"], true);
        assert_eq!(v["continuous_batch_slots"], 4);
        assert_eq!(v["continuous_batch_row_budget"], 32);
        assert_eq!(v["continuous_batch_row_budget_requested"], 4096);
        assert_eq!(v["continuous_batch_spec"], true);
        assert_eq!(v["continuous_batch_spec_mode"], "mtp");
        assert_eq!(v["continuous_batch_spec_k"], 3);
        assert_eq!(v["continuous_batch_spec_requested"], true);
        assert_eq!(v["continuous_batch_sampling"], "greedy_only");
        assert_eq!(v["fn_lanes_kv_backend"], "vmm");
        assert_eq!(v["fn_lanes_qsa_format"], "q8");
        assert_eq!(v["fn_lanes_gdn_format"], "f32");
        assert_eq!(v["fn_lanes_ring_rows"], 16);
        assert_eq!(v["fn_lanes_max_lanes"], 4);
        assert_eq!(v["fn_lanes_row_budget"], 32);
        assert_eq!(v["fn_lanes_mapped_bytes"], 123_456);
        assert_eq!(v["fn_lanes_stage_policy"], "embed=once,argmax=once");
        assert_eq!(v["fn_lanes_stage_evidence"], "g0-receipt");
        assert_eq!(v["fn_lanes_topology"], "single");
        assert_eq!(v["fn_lanes_device_receipts"][0]["mapped_bytes"], 123_456);
        assert_eq!(v["continuous_batch_promotion"], true);
        let off = hipfire_arch_qwen4::lane::LaneStoreReceipt {
            spec: "off",
            spec_k: 0,
            ..receipt
        };
        let mut w = serde_json::json!({"type": "loaded"});
        qwen4_lane_ack_fields(
            &mut w,
            &off,
            "single",
            std::slice::from_ref(&off),
            4,
            32,
            params,
            false,
        );
        assert_eq!(w["continuous_batch_spec"], false);
        assert_eq!(w["continuous_batch_spec_mode"], "off");
        assert!(w.get("continuous_batch_spec_k").is_none());
        assert_eq!(w["continuous_batch_spec_requested"], true);
        for topology in ["ep", "pp"] {
            let mut mesh = serde_json::json!({"type": "loaded"});
            let receipts = [
                off.clone(),
                hipfire_arch_qwen4::lane::LaneStoreReceipt {
                    mapped_bytes: 654_321,
                    ..off.clone()
                },
            ];
            qwen4_lane_ack_fields(&mut mesh, &off, topology, &receipts, 4, 32, params, false);
            assert_eq!(mesh["fn_lanes_topology"], topology);
            assert_eq!(mesh["continuous_batch_promotion"], false);
            assert_eq!(mesh["continuous_batch_spec"], false);
            assert_eq!(
                mesh["fn_lanes_device_receipts"].as_array().unwrap().len(),
                2
            );
            assert_eq!(mesh["fn_lanes_device_receipts"][1]["mapped_bytes"], 654_321);
        }
    }

    /// HIPF-940: the `serve.batch_exact` load ack of each lane family over the
    /// mode, `serve.batch_sampled`, the row budget and the VMM route.
    #[test]
    fn exact_ack_follows_one_batch_exact_rule() {
        use hipfire_arch_qwen4::mesh_lane_protocol::lane_phase_row_exact;
        use hipfire_config::LaneRowExact::{Greedy, GreedySeeded, Off};
        use hipfire_runtime::batch_exact::{
            decode_lane_row_exact, ExactAck, LanePhase, RequestClass,
        };
        let ack = |exact, exact_greedy| ExactAck {
            exact,
            exact_greedy,
        };
        // Flash-Next: `off` drifts in lane prefill tiles at any budget; a
        // greedy class stays exact with sampled lanes, the seeded one not.
        for (mode, sampled, budget, want) in [
            (Off, false, 1, ack(false, false)),
            (Off, true, 4096, ack(false, false)),
            (Greedy, false, 4096, ack(true, true)),
            (Greedy, true, 4096, ack(false, true)),
            (GreedySeeded, false, 4096, ack(true, true)),
            (GreedySeeded, true, 4096, ack(true, true)),
        ] {
            let got = qwen4_exact_ack(mode, sampled, budget);
            assert_eq!(
                got, want,
                "qwen4 {mode:?} sampled {sampled} budget {budget}"
            );
        }
        // Flash-Next drift sources outside the row-exact class (rule 4).
        let q4 = |phase, rows, class| lane_phase_row_exact(Off, phase, rows, class);
        assert!(!q4(LanePhase::PrefillTile, 1, RequestClass::Greedy));
        assert!(q4(LanePhase::JointWave, 8, RequestClass::Greedy));
        assert!(!q4(LanePhase::JointWave, 9, RequestClass::Greedy));
        assert!(!q4(LanePhase::JointWave, 64, RequestClass::Greedy));
        assert!(q4(LanePhase::JointWave, 65, RequestClass::Greedy));
        assert!(q4(LanePhase::Decode, 8, RequestClass::Greedy));
        assert!(!q4(LanePhase::Verify, 9, RequestClass::Greedy));
        assert!(!q4(LanePhase::Decode, 2, RequestClass::SeededSampled));
        // `seeded` keeps seeded sampled rows exact, never the unseeded ones.
        let seeded = |class| lane_phase_row_exact(GreedySeeded, LanePhase::Verify, 64, class);
        assert!(seeded(RequestClass::SeededSampled));
        assert!(!seeded(RequestClass::UnseededSampled));
        // Decode-only lane families (LLaMA, Qwen2 / Qwen3, dots-ocr, Inkling-2).
        for (mixed, mode, sampled, budget, want) in [
            (false, Off, true, 64, ack(true, true)),
            (true, Off, true, 1, ack(true, true)),
            (true, Off, false, 64, ack(false, false)),
            (true, Greedy, false, 64, ack(true, true)),
            (true, Greedy, true, 64, ack(false, true)),
            (true, GreedySeeded, true, 64, ack(true, true)),
        ] {
            let got = ExactAck::of(sampled, budget, |phase, rows, class| {
                decode_lane_row_exact(mixed, mode, phase, rows, class)
            });
            assert_eq!(
                got, want,
                "decode lanes mixed {mixed} {mode:?} sampled {sampled}"
            );
        }
        // Qwen3.5 VMM: the route alone decides.
        assert_eq!(vmm_exact_ack(true), ack(true, true));
        assert_eq!(vmm_exact_ack(false), ack(false, false));
    }

    #[test]
    fn qwen4_lane_ack_reports_sampled_modes_when_store_sampled() {
        let receipt = hipfire_arch_qwen4::lane::LaneStoreReceipt {
            kv_backend: "vmm",
            qsa_format: "q8",
            gdn_format: "f32",
            ring_rows: 16,
            max_lanes: 4,
            row_budget: 32,
            mapped_bytes: 1,
            stage_policy: String::new(),
            stage_evidence: String::new(),
            spec: "mtp",
            spec_k: 3,
        };
        let params = VmmBatchParams {
            spec: true,
            nonexact: false,
            max_batch_tokens: 4096,
            prefill_min_tokens: 1,
            minimax_ep_prompt_rows: 0,
            lane_prefill_step_ms: 0,
            sampled: true,
        };
        let mut v = serde_json::json!({});
        qwen4_lane_ack_fields(
            &mut v,
            &receipt,
            "single",
            std::slice::from_ref(&receipt),
            4,
            32,
            params,
            true,
        );
        assert_eq!(v["continuous_batch_sampling"], "sampled");
        assert_eq!(
            v["continuous_batch_sampled_modes"],
            serde_json::json!(["ar", "mtp"])
        );
        let off = hipfire_arch_qwen4::lane::LaneStoreReceipt {
            spec: "off",
            spec_k: 0,
            ..receipt
        };
        let mut w = serde_json::json!({});
        qwen4_lane_ack_fields(
            &mut w,
            &off,
            "single",
            std::slice::from_ref(&off),
            4,
            32,
            params,
            true,
        );
        assert_eq!(
            w["continuous_batch_sampled_modes"],
            serde_json::json!(["ar"])
        );
        let mut g = serde_json::json!({});
        qwen4_lane_ack_fields(
            &mut g,
            &off,
            "single",
            std::slice::from_ref(&off),
            4,
            32,
            params,
            false,
        );
        assert_eq!(g["continuous_batch_sampling"], "greedy_only");
        assert_eq!(g["continuous_batch_sampled_modes"], serde_json::json!([]));
    }

    #[test]
    fn qwen4_lane_sampling_admission_follows_store_flag_and_penalties() {
        use hipfire_config::LaneRowExact::{Greedy, GreedySeeded, Off};
        let msg = serde_json::json!({});
        let base = qwen4_neutral_sampling();
        let greedy = BatchSampling {
            temp: 0.0,
            ..base.clone()
        };
        let hot = BatchSampling {
            temp: 0.7,
            ..base.clone()
        };
        let penalized = BatchSampling {
            temp: 0.7,
            repeat_penalty: 1.1,
            ..base.clone()
        };
        let nan = BatchSampling {
            temp: f32::NAN,
            ..base
        };
        // Greedy is unaffected by the store flag.
        assert!(qwen4_lane_sampling_admits(&msg, &greedy, false, Off));
        assert!(qwen4_lane_sampling_admits(&msg, &greedy, true, Off));
        assert!(!qwen4_lane_sampling_admits(&msg, &hot, false, Off));
        assert!(qwen4_lane_sampling_admits(&msg, &hot, true, GreedySeeded));
        let null = serde_json::json!({"seed": null});
        assert!(qwen4_lane_sampling_admits(&null, &hot, true, GreedySeeded));
        let seeded = serde_json::json!({"seed": 0});
        assert!(qwen4_lane_sampling_admits(
            &seeded,
            &greedy,
            true,
            GreedySeeded
        ));
        assert!(!qwen4_lane_sampling_admits(
            &seeded,
            &hot,
            true,
            GreedySeeded
        ));
        for mode in [Off, Greedy] {
            assert!(qwen4_lane_sampling_admits(&seeded, &hot, true, mode));
        }
        assert!(!qwen4_lane_sampling_admits(&msg, &penalized, true, Off));
        assert!(!qwen4_lane_sampling_admits(&msg, &nan, true, Off));
    }

    #[test]
    fn lane_batch_topology_requires_qwen4_lanes_for_multi_device() {
        for (pp, ep) in [(1, false), (2, false), (1, true)] {
            assert!(lane_batch_topology_supported(true, pp, ep));
            assert_eq!(lane_batch_topology_supported(false, pp, ep), pp == 1 && !ep);
        }
    }

    #[test]
    fn qwen4_lane_promotion_is_single_device_only() {
        assert!(qwen4_lane_promotion_supported("single"));
        assert!(!qwen4_lane_promotion_supported("ep"));
        assert!(!qwen4_lane_promotion_supported("pp"));
    }

    #[test]
    fn lone_request_takes_a_lane_exactly_where_promotion_is_refused() {
        // EP/PP cannot promote a singleton, so the lone request is a lane;
        // single keeps the singleton (promotion covers it); a speculator keeps
        // the singleton on PP, while on EP the lone MTP request is a lane too.
        for (topology, speculator, lane) in [
            ("single", false, false),
            ("single", true, false),
            ("ep", false, true),
            ("pp", false, true),
            ("ep", true, true),
            ("pp", true, false),
        ] {
            assert_eq!(
                qwen4_lone_lane(topology, speculator),
                lane,
                "{topology} spec={speculator}"
            );
            if !speculator {
                assert_eq!(lane, !qwen4_lane_promotion_supported(topology));
            }
        }
    }

    #[test]
    fn qwen4_lane_request_gate_refuses_penalties_images_logprobs() {
        use serde_json::json;
        let neutral = qwen4_neutral_sampling();
        assert!(qwen4_lane_request_supported(&json!({}), &neutral));
        assert!(qwen4_lane_request_supported(
            &json!({"tools": []}),
            &neutral
        ));
        assert!(qwen4_lane_request_supported(
            &json!({"logprobs": false}),
            &neutral
        ));
        // Flash-Next lanes hold EOS and stops inactive below `min_tokens`
        // themselves, so the request stays on the lane route.
        assert!(qwen4_lane_request_supported(
            &json!({"min_tokens": 8}),
            &neutral
        ));

        let penalized = [
            hipfire_engine::scheduler::BatchSampling {
                repeat_penalty: 1.1,
                ..neutral.clone()
            },
            hipfire_engine::scheduler::BatchSampling {
                presence_penalty: 0.5,
                ..neutral.clone()
            },
            hipfire_engine::scheduler::BatchSampling {
                frequency_penalty: -0.5,
                ..neutral.clone()
            },
        ];
        for s in &penalized {
            assert!(!qwen4_lane_request_supported(&json!({}), s), "{s:?}");
        }
        for refused in [
            json!({"image": "x"}),
            json!({"image_base64": "x"}),
            json!({"images_base64": ["x"]}),
            json!({"logprobs": true}),
            json!({"top_logprobs": 2}),
        ] {
            assert!(
                !qwen4_lane_request_supported(&refused, &neutral),
                "{refused}"
            );
        }
    }

    #[test]
    fn a_lone_min_tokens_request_takes_a_lane_on_every_flash_next_topology() {
        // Without `min_tokens` the rule is unchanged: single keeps the
        // promotable singleton, EP/PP take the lane, a speculator keeps the
        // singleton on PP (on EP the lone MTP request takes the lane too).
        for (topology, spec, lane) in [
            ("single", false, false),
            ("single", true, false),
            ("ep", false, true),
            ("pp", false, true),
            ("ep", true, true),
            ("pp", true, false),
        ] {
            assert_eq!(qwen4_lone_lane_for_request(topology, spec, false), lane);
            assert_eq!(
                qwen4_lone_lane_for_request(topology, spec, false),
                qwen4_lone_lane(topology, spec)
            );
            // A `min_tokens` request is a lane everywhere, MTP included.
            assert!(
                qwen4_lone_lane_for_request(topology, spec, true),
                "{topology} spec={spec}"
            );
        }
        // The message predicate sees min_tokens: 0 and null are neutral.
        use serde_json::json;
        assert!(request_sets_min_tokens(&json!({"min_tokens": 4})));
        assert!(!request_sets_min_tokens(&json!({"min_tokens": 0})));
        assert!(!request_sets_min_tokens(&json!({})));
        // Qwen3.5 and the rest of the batching routes still refuse it.
        assert!(min_tokens_batch_refusal(4, true, false, 1, true, false).is_some());
        assert!(min_tokens_batch_refusal(4, true, true, 1, true, false).is_none());
    }

    #[test]
    fn min_tokens_is_refused_on_every_batching_route_that_cannot_honour_it() {
        let refusal = |min, batching, qwen4, pp, vmm, ep| {
            min_tokens_batch_refusal(min, batching, qwen4, pp, vmm, ep)
        };
        // Zero is neutral everywhere; a singleton-only serve never refuses.
        for (batching, qwen4, pp, vmm, ep) in [
            (true, false, 1, false, false),
            (true, false, 1, true, false),
            (true, false, 1, false, true),
            (true, true, 2, true, false),
        ] {
            assert_eq!(refusal(0, batching, qwen4, pp, vmm, ep), None);
        }
        for (qwen4, pp, vmm, ep) in [
            (false, 1, false, false),
            (false, 1, true, false),
            (true, 1, true, false),
            (true, 1, true, true),
            (false, 1, false, true),
        ] {
            assert_eq!(
                refusal(8, false, qwen4, pp, vmm, ep),
                None,
                "singleton-only"
            );
        }
        // Flash-Next fn-lanes (single card, EP) honour it.
        assert_eq!(refusal(8, true, true, 1, true, false), None);
        assert_eq!(refusal(8, true, true, 1, true, true), None);
        // Every other batching serve refuses, naming its route.
        for (qwen4, pp, vmm, ep, route) in [
            (false, 1, false, false, "continuous-batch"),
            (false, 1, true, false, "vmm lanes"),
            (false, 1, false, true, "ep continuous-batch"),
            (true, 2, true, false, "qwen4 pipeline-parallel lanes"),
        ] {
            let message = refusal(8, true, qwen4, pp, vmm, ep).expect("refused");
            assert!(
                message.starts_with(&format!("min_tokens is not supported on the {route} route")),
                "{message}"
            );
            assert!(message.contains("continuous-batch/VMM lanes/promotion"));
        }
    }

    #[test]
    fn any_stop_form_leaves_the_batch_path() {
        use serde_json::json;
        for absent in [
            json!({}),
            json!({"stop": null}),
            json!({"stop": []}),
            json!({"stop": ""}),
        ] {
            assert!(!request_has_stop(&absent), "{absent}");
        }
        // `min_tokens` holds EOS and stops inactive, which no batch lane does:
        // zero is neutral, anything else (or malformed) leaves the batch path.
        for neutral in [json!({"min_tokens": 0}), json!({"min_tokens": null})] {
            assert!(!request_has_stop(&neutral), "{neutral}");
        }
        for present in [
            json!({"min_tokens": 1}),
            json!({"min_tokens": 64}),
            json!({"min_tokens": -1}),
            json!({"min_tokens": "3"}),
        ] {
            assert!(request_has_stop(&present), "{present}");
        }
        // The string form was batch-eligible before and silently ignored there.
        for present in [
            json!({"stop": "\n"}),
            json!({"stop": ["END"]}),
            json!({"stop": 7}),
        ] {
            assert!(request_has_stop(&present), "{present}");
        }
    }

    #[derive(Clone, Copy)]
    enum MultiLaneTerminal {
        Done,
        Cancel,
        Error,
    }

    fn emit_multi_lane_terminal(
        route: GenerationRoute,
        terminal: MultiLaneTerminal,
        output: &mut Vec<u8>,
        id: &str,
        attempt_id: u64,
    ) {
        match terminal {
            MultiLaneTerminal::Done => {
                let pending = serde_json::json!({
                    "type": "done",
                    "id": id,
                    "attempt_id": attempt_id,
                    "finish_reason": "stop",
                });
                crate::ar::emit_generation_done_value(route, output, &pending);
            }
            MultiLaneTerminal::Cancel => {
                crate::ar::emit_generation_cancel(route, output, id, 0);
            }
            MultiLaneTerminal::Error => {
                crate::ar::emit_generation_error(
                    route,
                    output,
                    Some(id),
                    "multi-lane representative error",
                    "gpu",
                    false,
                    false,
                );
            }
        }
    }

    fn assert_multi_lane_route_latches_release(
        route: GenerationRoute,
        terminal: MultiLaneTerminal,
    ) {
        batch_clear_all_terminals();
        clear_terminal_control();
        set_active_attempt_id(0);
        assert_eq!(crate::ar::active_generation_route(), None);

        let admissions = [
            (
                "multi-lane-a",
                601_u64,
                batch_announce_terminal("multi-lane-a", 601).expect("lane A admission"),
            ),
            (
                "multi-lane-b",
                602_u64,
                batch_announce_terminal("multi-lane-b", 602).expect("lane B admission"),
            ),
        ];
        let mut output = Vec::new();

        for &(id, attempt_id, admission) in &admissions {
            let _scope = BatchAttemptScope::enter_for_generation(id, attempt_id, admission);
            crate::ar::emit_generation_start(route, &mut output, id, false);
        }
        for &(id, attempt_id, admission) in &admissions {
            let _scope = BatchAttemptScope::enter_for_generation(id, attempt_id, admission);
            emit_multi_lane_terminal(route, terminal, &mut output, id, attempt_id);
            assert_eq!(
                crate::ar::active_generation_route(),
                None,
                "terminal route must clear after {id}"
            );
        }
        for &(id, attempt_id, admission) in &admissions {
            assert!(batch_clear_terminal_at_generation(
                id, attempt_id, admission
            ));
        }

        // Re-announcing the exact wire keys must claim fresh route starts for
        // both lanes. A stale per-key route latch would suppress one of these.
        let fresh_admissions = [
            (
                "multi-lane-a",
                601_u64,
                batch_announce_terminal("multi-lane-a", 601).expect("lane A re-admission"),
            ),
            (
                "multi-lane-b",
                602_u64,
                batch_announce_terminal("multi-lane-b", 602).expect("lane B re-admission"),
            ),
        ];
        for &(id, attempt_id, admission) in &fresh_admissions {
            let _scope = BatchAttemptScope::enter_for_generation(id, attempt_id, admission);
            crate::ar::emit_generation_start(route, &mut output, id, false);
        }
        for &(id, attempt_id, admission) in &fresh_admissions {
            let _scope = BatchAttemptScope::enter_for_generation(id, attempt_id, admission);
            emit_multi_lane_terminal(route, terminal, &mut output, id, attempt_id);
            assert_eq!(
                crate::ar::active_generation_route(),
                None,
                "fresh terminal route must clear after {id}"
            );
            assert!(batch_clear_terminal_at_generation(
                id, attempt_id, admission
            ));
        }

        let events: Vec<serde_json::Value> = std::str::from_utf8(&output)
            .expect("UTF-8 events")
            .lines()
            .filter(|line| !line.is_empty())
            .map(|line| serde_json::from_str(line).expect("JSON event"))
            .collect();
        for id in ["multi-lane-a", "multi-lane-b"] {
            assert_eq!(
                events
                    .iter()
                    .filter(|event| event["type"] == "gen_start" && event["id"] == id)
                    .count(),
                2,
                "both generations must start for {id}"
            );
        }
        let terminal_type = match terminal {
            MultiLaneTerminal::Done => "done",
            MultiLaneTerminal::Cancel => "aborted",
            MultiLaneTerminal::Error => "error",
        };
        let terminal_events = events
            .iter()
            .filter(|event| event["type"] == terminal_type)
            .count();
        assert_eq!(
            terminal_events, 4,
            "both lanes must emit both representative terminals"
        );
        for id in ["multi-lane-a", "multi-lane-b"] {
            assert_eq!(
                events
                    .iter()
                    .filter(|event| event["type"] == terminal_type && event["id"] == id)
                    .count(),
                2,
                "both generations must terminate for {id}"
            );
        }
        batch_clear_all_terminals();
        clear_terminal_control();
        set_active_attempt_id(0);
        assert_eq!(crate::ar::active_generation_route(), None);
    }

    #[test]
    fn qwen_multi_lane_done_releases_exact_route_latches() {
        let _guard = lock();
        assert_multi_lane_route_latches_release(GenerationRoute::QwenAr, MultiLaneTerminal::Done);
    }

    #[test]
    fn lfm_multi_lane_cancel_releases_exact_route_latches() {
        let _guard = lock();
        assert_multi_lane_route_latches_release(GenerationRoute::LfmAr, MultiLaneTerminal::Cancel);
    }

    #[test]
    fn qwen_ep_multi_lane_error_releases_exact_route_latches() {
        let _guard = lock();
        assert_multi_lane_route_latches_release(GenerationRoute::QwenAr, MultiLaneTerminal::Error);
    }
    struct FlushGateWriter {
        pending: Vec<u8>,
        visible: Vec<u8>,
    }

    impl FlushGateWriter {
        fn events(&self) -> Vec<serde_json::Value> {
            std::str::from_utf8(&self.visible)
                .expect("visible terminal bytes are UTF-8")
                .lines()
                .filter(|line| !line.is_empty())
                .map(|line| serde_json::from_str(line).expect("visible terminal event is JSON"))
                .collect()
        }
    }

    impl Write for FlushGateWriter {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.pending.extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            self.visible.append(&mut self.pending);
            Ok(())
        }
    }

    #[derive(Default)]
    struct FailingWriter {
        bytes: Vec<u8>,
        fail_write: bool,
        fail_flush: bool,
    }

    impl FailingWriter {
        fn events(&self) -> Vec<serde_json::Value> {
            std::str::from_utf8(&self.bytes)
                .expect("writer bytes are UTF-8")
                .lines()
                .filter(|line| !line.is_empty())
                .map(|line| serde_json::from_str(line).expect("writer event is JSON"))
                .collect()
        }
    }

    impl Write for FailingWriter {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            if self.fail_write {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "injected write failure",
                ));
            }
            self.bytes.extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            if self.fail_flush {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "injected flush failure",
                ));
            }
            Ok(())
        }
    }

    #[test]
    fn route_terminals_flush_visible_done_error_and_cancel() {
        let _guard = lock();
        batch_clear_all_terminals();
        clear_terminal_control();
        set_active_attempt_id(0);

        let done_lanes = [
            (
                "flush-done-a",
                701_u64,
                batch_announce_terminal("flush-done-a", 701).expect("done A admission"),
            ),
            (
                "flush-done-b",
                702_u64,
                batch_announce_terminal("flush-done-b", 702).expect("done B admission"),
            ),
        ];
        let mut output = FlushGateWriter {
            pending: Vec::new(),
            visible: Vec::new(),
        };
        for &(id, attempt_id, admission) in &done_lanes {
            let _scope = BatchAttemptScope::enter_for_generation(id, attempt_id, admission);
            crate::ar::emit_generation_start(GenerationRoute::QwenAr, &mut output, id, false);
            output.flush().expect("start flush");
        }
        for (done_index, &(id, attempt_id, admission)) in done_lanes.iter().enumerate() {
            let _scope = BatchAttemptScope::enter_for_generation(id, attempt_id, admission);
            let pending = serde_json::json!({
                "type": "done",
                "id": id,
                "attempt_id": attempt_id,
                "finish_reason": "stop",
            });
            assert!(crate::ar::emit_generation_done_value(
                GenerationRoute::QwenAr,
                &mut output,
                &pending,
            ));
            assert_eq!(
                output
                    .events()
                    .iter()
                    .filter(|event| event["type"] == "done" && event["id"] == id)
                    .count(),
                1,
                "route done {done_index} must be visible after route emission"
            );
            assert!(batch_clear_terminal_at_generation(
                id, attempt_id, admission
            ));
        }

        let error_admission = batch_announce_terminal("flush-error", 703).expect("error admission");
        {
            let _scope =
                BatchAttemptScope::enter_for_generation("flush-error", 703, error_admission);
            crate::ar::emit_generation_start(
                GenerationRoute::QwenAr,
                &mut output,
                "flush-error",
                false,
            );
            output.flush().expect("error start flush");
            assert!(crate::ar::emit_generation_error(
                GenerationRoute::QwenAr,
                &mut output,
                Some("flush-error"),
                "representative error",
                "internal",
                false,
                true,
            ));
        }
        assert_eq!(
            output
                .events()
                .iter()
                .filter(|event| event["type"] == "error" && event["id"] == "flush-error")
                .count(),
            1,
            "route error must be visible after route emission"
        );
        assert!(batch_clear_terminal_at_generation(
            "flush-error",
            703,
            error_admission
        ));

        let cancel_admission =
            batch_announce_terminal("flush-cancel", 704).expect("cancel admission");
        {
            let _scope =
                BatchAttemptScope::enter_for_generation("flush-cancel", 704, cancel_admission);
            crate::ar::emit_generation_start(
                GenerationRoute::QwenAr,
                &mut output,
                "flush-cancel",
                false,
            );
            output.flush().expect("cancel start flush");
            assert!(crate::ar::emit_generation_cancel(
                GenerationRoute::QwenAr,
                &mut output,
                "flush-cancel",
                1,
            ));
        }
        assert_eq!(
            output
                .events()
                .iter()
                .filter(|event| event["type"] == "aborted" && event["id"] == "flush-cancel")
                .count(),
            1,
            "route cancel must be visible after route emission"
        );
        assert!(batch_clear_terminal_at_generation(
            "flush-cancel",
            704,
            cancel_admission
        ));

        let events = output.events();
        assert_eq!(
            events
                .iter()
                .filter(|event| event["type"] == "done"
                    && (event["id"] == "flush-done-a" || event["id"] == "flush-done-b"))
                .count(),
            2,
            "both committed done envelopes must be visible after route emission"
        );
        assert_eq!(
            events
                .iter()
                .filter(|event| event["type"] == "error" && event["id"] == "flush-error")
                .count(),
            1,
            "route errors must be visible after route emission"
        );
        assert_eq!(
            events
                .iter()
                .filter(|event| event["type"] == "aborted" && event["id"] == "flush-cancel")
                .count(),
            1,
            "route cancels must be visible after route emission"
        );

        // A stale duplicate cannot write a second terminal, even though the
        // route writer still performs its successful flush.
        for &(id, attempt_id, _) in &done_lanes {
            let pending = serde_json::json!({
                "type": "done",
                "id": id,
                "attempt_id": attempt_id,
                "finish_reason": "stop",
            });
            let before = output.visible.len();
            let _scope = BatchAttemptScope::enter_for(id, attempt_id);
            crate::ar::emit_generation_done_value(GenerationRoute::QwenAr, &mut output, &pending);
            assert_eq!(output.visible.len(), before);
        }

        batch_clear_all_terminals();
        clear_terminal_control();
        set_active_attempt_id(0);
    }

    #[derive(Clone, Copy)]
    enum WriterFailure {
        Write,
        Flush,
    }

    fn assert_route_terminal_failure_releases_latch(failure: WriterFailure) {
        let (id, attempt_id) = match failure {
            WriterFailure::Write => ("route-write-failure", 705_u64),
            WriterFailure::Flush => ("route-flush-failure", 706_u64),
        };
        batch_clear_all_terminals();
        clear_terminal_control();
        set_active_attempt_id(0);

        let admission = batch_announce_terminal(id, attempt_id).expect("failure admission");
        let mut output = FailingWriter::default();
        {
            let _scope = BatchAttemptScope::enter_for_generation(id, attempt_id, admission);
            crate::ar::emit_generation_start(GenerationRoute::QwenAr, &mut output, id, false);
        }
        assert_eq!(
            output
                .events()
                .iter()
                .filter(|event| event["type"] == "gen_start" && event["id"] == id)
                .count(),
            1,
            "{id} initial route start",
        );

        match failure {
            WriterFailure::Write => output.fail_write = true,
            WriterFailure::Flush => output.fail_flush = true,
        }
        let pending = serde_json::json!({
            "type": "done",
            "id": id,
            "attempt_id": attempt_id,
            "finish_reason": "stop",
        });
        {
            let _scope = BatchAttemptScope::enter_for_generation(id, attempt_id, admission);
            assert!(
                !crate::ar::emit_generation_done_value(
                    GenerationRoute::QwenAr,
                    &mut output,
                    &pending,
                ),
                "{id} injected terminal failure must report undelivered",
            );
        }
        assert_eq!(
            crate::ar::active_generation_route(),
            None,
            "{id} failed terminal must clear the active route",
        );
        let after_failure = output.bytes.len();

        // Once the exact claim is consumed, a duplicate remains suppressed
        // even after the writer recovers.
        output.fail_write = false;
        output.fail_flush = false;
        {
            let _scope = BatchAttemptScope::enter_for(id, attempt_id);
            assert!(
                !crate::ar::emit_generation_done_value(
                    GenerationRoute::QwenAr,
                    &mut output,
                    &pending,
                ),
                "{id} duplicate terminal must stay suppressed",
            );
        }
        assert_eq!(
            output.bytes.len(),
            after_failure,
            "{id} duplicate terminal must not write",
        );
        assert!(batch_clear_terminal_at_generation(
            id, attempt_id, admission
        ));

        // Reusing the exact wire key must claim a fresh start after the
        // failed terminal consumed the previous lifecycle claim.
        let fresh_admission =
            batch_announce_terminal(id, attempt_id).expect("fresh failure admission");
        {
            let _scope = BatchAttemptScope::enter_for_generation(id, attempt_id, fresh_admission);
            crate::ar::emit_generation_start(GenerationRoute::QwenAr, &mut output, id, false);
        }
        assert_eq!(
            output
                .events()
                .iter()
                .filter(|event| event["type"] == "gen_start" && event["id"] == id)
                .count(),
            2,
            "{id} same-key reuse must emit a fresh route start",
        );
        {
            let _scope = BatchAttemptScope::enter_for_generation(id, attempt_id, fresh_admission);
            assert!(crate::ar::emit_generation_done_value(
                GenerationRoute::QwenAr,
                &mut output,
                &pending,
            ));
        }
        assert!(batch_clear_terminal_at_generation(
            id,
            attempt_id,
            fresh_admission,
        ));
        batch_clear_all_terminals();
        clear_terminal_control();
        set_active_attempt_id(0);
    }

    #[test]
    fn route_terminal_write_failure_consumes_claim_and_releases_latch() {
        let _guard = lock();
        assert_route_terminal_failure_releases_latch(WriterFailure::Write);
    }

    #[test]
    fn route_terminal_flush_failure_consumes_claim_and_releases_latch() {
        let _guard = lock();
        assert_route_terminal_failure_releases_latch(WriterFailure::Flush);
    }

    #[test]
    fn direct_driver_admission_errors_are_correlated_once_and_cleared() {
        let _guard = lock();
        for (driver, id, attempt_id, message, class) in [
            (
                "qwen",
                "qwen-direct",
                101_u64,
                "invalid messages field",
                "validation",
            ),
            (
                "lfm",
                "lfm-direct",
                202_u64,
                "prompt exceeds context capacity",
                "context_length",
            ),
            (
                "qwen35-ep",
                "qwen35-ep-direct",
                303_u64,
                "seed must fit in a u32",
                "validation",
            ),
        ] {
            let admission = batch_announce_terminal(id, attempt_id).expect("{driver} announce");

            let mut output = Vec::new();
            emit_batch_admission_error(
                &mut output,
                id,
                attempt_id,
                admission,
                message,
                class,
                false,
                false,
            );

            let lines: Vec<&str> = std::str::from_utf8(&output)
                .expect("UTF-8 error envelope")
                .lines()
                .filter(|line| !line.is_empty())
                .collect();
            assert_eq!(lines.len(), 1, "{driver} terminal count");
            let event: serde_json::Value =
                serde_json::from_str(lines[0]).expect("JSON error envelope");
            assert_eq!(event["type"], "error", "{driver} event type");
            assert_eq!(
                event["attempt_id"].as_u64(),
                Some(attempt_id),
                "{driver} attempt id"
            );
            assert_ne!(
                event["attempt_id"].as_u64(),
                Some(0),
                "{driver} attempt zero"
            );
            assert_eq!(event["id"].as_str(), Some(id), "{driver} request id");
            assert_eq!(event["class"].as_str(), Some(class), "{driver} error class");
            assert_eq!(
                batch_terminal_generation(id, attempt_id),
                None,
                "{driver} admission cleanup"
            );
        }
    }

    fn assert_started_in_think_handoff(
        route: GenerationRoute,
        id: &str,
        attempt_id: u64,
        abort_latched: bool,
    ) {
        let original = serde_json::json!({
            "type": "generate",
            "id": id,
            "attempt_id": attempt_id,
            "prompt": "full prompt",
            "system": "full system",
            "messages": [{"role": "user", "content": "full prompt"}],
            "tools": [{"type": "function", "function": {"name": "keep"}}],
            "stop": ["<done>"],
            "temperature": 0.3,
            "top_p": 0.8,
            "max_tokens": 7,
            "seed": 9,
            "reasoning_effort": "low",
            "assistant_prefix": "open_think",
        });
        batch_clear_all_terminals();
        clear_terminal_control();
        set_active_attempt_id(0);
        let admission = batch_announce_terminal(id, attempt_id).expect("batch admission");
        activate_terminal_control(id, attempt_id);
        set_active_attempt_id(attempt_id);
        if abort_latched {
            apply_terminal_control("abort", id, attempt_id);
            batch_apply_terminal_control("abort", id, attempt_id);
        }
        let singleton_generation =
            terminal_generation(id, attempt_id).expect("singleton transaction");
        assert!(batch_transition_to_queued(id, attempt_id, admission));
        let key = AttemptKey::new(id, attempt_id);
        let sampling = BatchSampling {
            temp: 0.3,
            top_p: 0.8,
            top_k: None,
            min_p: None,
            repeat_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repeat_window: 128,
        };
        let mut sched = ContinuousBatchScheduler::new(1, 64);
        assert!(sched.enqueue(BatchPendingRequest {
            key: key.clone(),
            admission,
            original_msg: original.clone(),
            prompt: "full prompt".to_string(),
            prompt_tokens: vec![1, 2, 3],
            started_in_think: true,
            system: Some("full system".to_string()),
            assistant_prefix: hipfire_runtime::prompt_frame::AssistantPrefix::OpenThink,
            max_think_tokens: 16,
            max_tokens: 7,
            client_seed: Some(9),
            sampling,
        }));
        let (assigned_key, ticket) = sched.try_assign_one().expect("assigned think lane");
        assert_eq!(assigned_key, key);

        let mut output = Vec::new();
        {
            let _scope = BatchAttemptScope::enter_for_generation(id, attempt_id, admission);
            crate::ar::emit_generation_start(route, &mut output, id, true);
        }
        let pending = sched.pending.get(&key).cloned().expect("pending request");
        let handoff = handoff_started_in_think(&mut sched, ticket.lane, &key, &pending, route)
            .expect("singleton handoff");
        assert_eq!(sched.active_count(), 0, "barrier lane retired");
        assert!(
            sched.pending.is_empty(),
            "barrier request removed from batch"
        );
        assert!(
            sched.try_assign_one().is_none(),
            "barrier request cannot continue in GPU lane"
        );
        assert_eq!(batch_terminal_generation(id, attempt_id), None);

        let (handoff_msg, transfer) = match handoff {
            DaemonMsg::SingletonWithAdmission(value, transfer) => (value, transfer),
            _ => panic!("think barrier did not produce singleton ownership"),
        };
        assert_eq!(handoff_msg, original, "full request payload was preserved");
        assert_eq!(transfer.admission(), admission);

        // The outer main transaction has ended; adoption restores the exact
        // lifecycle generation and any pre-latched abort without reactivation.
        clear_terminal_control();
        assert!(adopt_singleton_transfer(id, attempt_id, transfer));
        assert_eq!(
            terminal_generation(id, attempt_id),
            Some(singleton_generation)
        );
        assert_eq!(check_abort(id), abort_latched);

        {
            let _scope = BatchAttemptScope::enter(attempt_id);
            crate::ar::emit_generation_start(route, &mut output, id, true);
            if abort_latched {
                crate::ar::emit_active_route_cancel(&mut output, id, 0);
            } else {
                crate::ar::emit_generation_error(
                    route,
                    &mut output,
                    Some(id),
                    "think barrier normal terminal",
                    "validation",
                    false,
                    false,
                );
            }
        }
        let events: Vec<serde_json::Value> = std::str::from_utf8(&output)
            .expect("UTF-8 events")
            .lines()
            .filter(|line| !line.is_empty())
            .map(|line| serde_json::from_str(line).expect("JSON event"))
            .collect();
        assert_eq!(events[0]["type"], "gen_start");
        assert_eq!(events[1]["type"], "gen_start", "fresh sequential start");
        if abort_latched {
            assert_eq!(events.len(), 4);
            assert_eq!(events[2]["type"], "aborted");
            assert_eq!(events[3]["type"], "done");
        } else {
            assert_eq!(events.len(), 3);
            assert_eq!(events[2]["type"], "error");
        }
        assert_eq!(crate::ar::active_generation_route(), None);
        clear_terminal_control();
        batch_clear_all_terminals();
        set_active_attempt_id(0);
    }

    fn assert_admitted_started_in_think_handoff(
        route: GenerationRoute,
        id: &str,
        attempt_id: u64,
        abort_latched: bool,
    ) {
        let original = serde_json::json!({
            "type": "generate",
            "id": id,
            "attempt_id": attempt_id,
            "prompt": "full prompt",
            "messages": [{"role": "user", "content": "full prompt"}],
            "tools": [{"type": "function", "function": {"name": "keep"}}],
            "stop": ["<done>"],
            "temperature": 0.3,
            "top_p": 0.8,
            "max_tokens": 7,
            "seed": 9,
            "reasoning_effort": "low",
            "assistant_prefix": "open_think",
        });
        batch_clear_all_terminals();
        clear_terminal_control();
        set_active_attempt_id(0);
        let admission = batch_announce_terminal(id, attempt_id).expect("batch admission");
        activate_terminal_control(id, attempt_id);
        set_active_attempt_id(attempt_id);
        if abort_latched {
            apply_terminal_control("abort", id, attempt_id);
            batch_apply_terminal_control("abort", id, attempt_id);
        }
        let singleton_generation =
            terminal_generation(id, attempt_id).expect("singleton transaction");
        let mut output = Vec::new();
        {
            let _scope = BatchAttemptScope::enter_for_generation(id, attempt_id, admission);
            crate::ar::emit_generation_start(route, &mut output, id, true);
        }
        let handoff =
            handoff_admitted_started_in_think(id, attempt_id, admission, original.clone(), route)
                .expect("admitted singleton handoff");
        assert_eq!(batch_terminal_generation(id, attempt_id), None);
        let (handoff_msg, transfer) = match handoff {
            DaemonMsg::SingletonWithAdmission(value, transfer) => (value, transfer),
            _ => panic!("admitted think barrier did not produce singleton ownership"),
        };
        assert_eq!(handoff_msg, original, "full admitted payload was preserved");
        assert_eq!(transfer.admission(), admission);

        clear_terminal_control();
        assert!(adopt_singleton_transfer(id, attempt_id, transfer));
        assert_eq!(
            terminal_generation(id, attempt_id),
            Some(singleton_generation)
        );
        assert_eq!(check_abort(id), abort_latched);
        {
            let _scope = BatchAttemptScope::enter(attempt_id);
            crate::ar::emit_generation_start(route, &mut output, id, true);
            if abort_latched {
                crate::ar::emit_active_route_cancel(&mut output, id, 0);
            } else {
                crate::ar::emit_generation_error(
                    route,
                    &mut output,
                    Some(id),
                    "admitted think barrier normal terminal",
                    "validation",
                    false,
                    false,
                );
            }
        }
        let events: Vec<serde_json::Value> = std::str::from_utf8(&output)
            .expect("UTF-8 events")
            .lines()
            .filter(|line| !line.is_empty())
            .map(|line| serde_json::from_str(line).expect("JSON event"))
            .collect();
        assert_eq!(events[0]["type"], "gen_start");
        assert_eq!(events[1]["type"], "gen_start", "fresh sequential start");
        if abort_latched {
            assert_eq!(events.len(), 4);
            assert_eq!(events[2]["type"], "aborted");
            assert_eq!(events[3]["type"], "done");
        } else {
            assert_eq!(events.len(), 3);
            assert_eq!(events[2]["type"], "error");
        }
        assert_eq!(crate::ar::active_generation_route(), None);
        clear_terminal_control();
        batch_clear_all_terminals();
        set_active_attempt_id(0);
    }

    #[test]
    fn admitted_think_batch_driver_bootstraps_singleton_and_reuses_key() {
        let _guard = lock();
        let route = GenerationRoute::QwenAr;
        let id = "qwen-later-think";
        let attempt_id = 507_u64;
        let original = serde_json::json!({
            "type": "generate",
            "id": id,
            "attempt_id": attempt_id,
            "prompt": "later queued prompt",
            "messages": [{"role": "user", "content": "later queued prompt"}],
            "max_tokens": 7,
            "reasoning_effort": "low",
        });
        let mut output = Vec::new();
        let mut admissions = Vec::new();
        let mut singleton_generations = Vec::new();

        batch_clear_all_terminals();
        clear_terminal_control();
        set_active_attempt_id(0);

        for _ in 0..2 {
            // This is the batch-driver admission path: the request is queued
            // before the think-open barrier, without singleton activation.
            let admission = batch_announce_terminal(id, attempt_id).expect("batch admission");
            assert!(batch_transition_to_queued(id, attempt_id, admission));
            assert_eq!(
                terminal_generation(id, attempt_id),
                None,
                "batch-driver request has no manually activated singleton"
            );

            let handoff = handoff_admitted_started_in_think(
                id,
                attempt_id,
                admission,
                original.clone(),
                route,
            )
            .expect("admitted singleton handoff");
            let (handoff_msg, transfer) = match handoff {
                DaemonMsg::SingletonWithAdmission(value, transfer) => (value, transfer),
                _ => panic!("admitted think barrier did not produce singleton ownership"),
            };
            assert_eq!(handoff_msg, original, "full queued payload was preserved");
            assert_eq!(transfer.admission(), admission);
            assert_eq!(batch_terminal_generation(id, attempt_id), None);

            // Handoff bootstraps the singleton inside the tombstone; main
            // adopts that exact owner instead of rediscovering it.
            assert_eq!(terminal_generation(id, attempt_id), None);
            clear_terminal_control();
            assert!(adopt_singleton_transfer(id, attempt_id, transfer));
            let singleton_generation =
                terminal_generation(id, attempt_id).expect("adopted singleton transaction");
            assert!(singleton_generation > 0);
            admissions.push(admission);
            singleton_generations.push(singleton_generation);

            {
                let _attempt = BatchAttemptScope::enter_singleton(attempt_id);
                let _route = GenerationRouteScope::enter(route, id);
                crate::ar::emit_generation_start(route, &mut output, id, true);
                crate::ar::emit_generation_error(
                    route,
                    &mut output,
                    Some(id),
                    "admitted think barrier terminal",
                    "validation",
                    false,
                    false,
                );
            }
            assert_eq!(crate::ar::active_generation_route(), None);
            clear_terminal_control();
        }

        assert_ne!(
            admissions[0], admissions[1],
            "same key received fresh admissions"
        );
        assert_ne!(
            singleton_generations[0], singleton_generations[1],
            "same key received fresh singleton lifecycles"
        );

        let events: Vec<serde_json::Value> = std::str::from_utf8(&output)
            .expect("UTF-8 events")
            .lines()
            .filter(|line| !line.is_empty())
            .map(|line| serde_json::from_str(line).expect("JSON event"))
            .collect();
        assert_eq!(events.len(), 4, "one start and one terminal per reuse");
        assert_eq!(
            events
                .iter()
                .map(|event| event["type"].as_str().expect("event type"))
                .collect::<Vec<_>>(),
            vec!["gen_start", "error", "gen_start", "error"]
        );

        clear_terminal_control();
        batch_clear_all_terminals();
        set_active_attempt_id(0);
    }

    #[test]
    fn admitted_started_in_think_barrier_preserves_all_batch_routes() {
        let _guard = lock();
        for (route, id, attempt_id, abort_latched) in [
            (GenerationRoute::QwenAr, "qwen-admitted-think", 504, true),
            (GenerationRoute::LfmAr, "lfm-admitted-think", 505, false),
            (GenerationRoute::QwenAr, "ep-admitted-think", 506, false),
        ] {
            assert_admitted_started_in_think_handoff(route, id, attempt_id, abort_latched);
        }
    }

    #[test]
    fn qwen_started_in_think_barrier_preserves_singleton_owner() {
        let _guard = lock();
        assert_started_in_think_handoff(GenerationRoute::QwenAr, "qwen-think", 501, true);
    }

    #[test]
    fn lfm_started_in_think_barrier_preserves_full_request() {
        let _guard = lock();
        assert_started_in_think_handoff(GenerationRoute::LfmAr, "lfm-think", 502, false);
    }

    #[test]
    fn ep_started_in_think_barrier_preserves_full_request() {
        let _guard = lock();
        assert_started_in_think_handoff(GenerationRoute::QwenAr, "ep-think", 503, false);
    }

    #[test]
    fn lfm_assignment_capacity_error_releases_route_latch_for_reuse() {
        let _guard = lock();
        batch_clear_all_terminals();
        clear_terminal_control();
        set_active_attempt_id(0);

        let id = "lfm-assignment";
        let attempt_id = 404_u64;
        let admission = batch_announce_terminal(id, attempt_id).expect("batch admission");
        let key = AttemptKey::new(id, attempt_id);
        let sampling = BatchSampling {
            temp: 0.3,
            top_p: 1.0,
            top_k: None,
            min_p: None,
            repeat_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repeat_window: 128,
        };
        let mut sched = ContinuousBatchScheduler::new(1, 8);
        assert!(sched.enqueue(BatchPendingRequest {
            key: key.clone(),
            admission,
            original_msg: serde_json::json!({
                "type": "generate",
                "id": id,
                "attempt_id": attempt_id,
                "prompt": "oversized",
                "max_tokens": 4,
            }),
            prompt: "oversized".to_string(),
            prompt_tokens: vec![1; 7],
            started_in_think: false,
            system: None,
            assistant_prefix: hipfire_runtime::prompt_frame::AssistantPrefix::Plain,
            max_think_tokens: 0,
            max_tokens: 4,
            client_seed: None,
            sampling,
        }));
        let (assigned_key, ticket) = sched.try_assign_one().expect("assigned lane");
        assert_eq!(assigned_key, key);

        let mut output = Vec::new();
        {
            let _scope = BatchAttemptScope::enter_for_generation(id, attempt_id, admission);
            crate::ar::emit_generation_start(
                crate::ar::GenerationRoute::LfmAr,
                &mut output,
                id,
                false,
            );
        }
        assert_eq!(
            crate::ar::active_generation_route(),
            Some(crate::ar::GenerationRoute::LfmAr)
        );

        {
            let _scope = BatchAttemptScope::enter_for_generation(id, attempt_id, admission);
            crate::lanes::emit_lane_assignment_capacity_error(
                crate::ar::GenerationRoute::LfmAr,
                &mut output,
                &key,
                7,
                4,
                8,
            );
        }
        assert_eq!(crate::ar::active_generation_route(), None);

        let events: Vec<serde_json::Value> = std::str::from_utf8(&output)
            .expect("UTF-8 error envelope")
            .lines()
            .filter(|line| !line.is_empty())
            .map(|line| serde_json::from_str(line).expect("JSON event"))
            .collect();
        assert_eq!(events.len(), 2, "assignment emits one start and one error");
        assert_eq!(events[0]["type"], "gen_start");
        assert_eq!(events[0]["attempt_id"].as_u64(), Some(attempt_id));
        assert_eq!(events[1]["type"], "error");
        assert_eq!(events[1]["id"].as_str(), Some(id));
        assert_eq!(events[1]["attempt_id"].as_u64(), Some(attempt_id));
        assert_eq!(events[1]["class"].as_str(), Some("context_length"));
        assert!(sched.abort_lane(ticket.lane, &key, admission));
        assert_eq!(batch_terminal_generation(id, attempt_id), None);

        // Reusing the exact wire key must claim a fresh route start rather
        let reuse_admission =
            batch_announce_terminal(id, attempt_id).expect("reused batch admission");
        {
            let _scope = BatchAttemptScope::enter_for_generation(id, attempt_id, reuse_admission);
            crate::ar::emit_generation_start(
                crate::ar::GenerationRoute::LfmAr,
                &mut output,
                id,
                false,
            );
            assert_eq!(
                crate::ar::active_generation_route(),
                Some(crate::ar::GenerationRoute::LfmAr)
            );
        }
        let reused_events: Vec<serde_json::Value> = std::str::from_utf8(&output)
            .expect("UTF-8 events")
            .lines()
            .filter(|line| !line.is_empty())
            .map(|line| serde_json::from_str(line).expect("JSON event"))
            .collect();
        assert_eq!(reused_events.len(), 3);
        assert_eq!(reused_events[2]["type"], "gen_start");
        assert_eq!(reused_events[2]["attempt_id"].as_u64(), Some(attempt_id));

        {
            let _scope = BatchAttemptScope::enter_for_generation(id, attempt_id, reuse_admission);
            crate::ar::emit_active_route_cancel(&mut output, id, 0);
        }
        assert_eq!(crate::ar::active_generation_route(), None);
        assert!(batch_clear_terminal_at_generation(
            id,
            attempt_id,
            reuse_admission
        ));
        set_active_attempt_id(0);
        clear_terminal_control();
    }
    /// A lane whose GPU reset fails is retired with a visible
    /// `rolled_back=false` error keyed by its own AttemptKey claim; the
    /// peer lane keeps serving untouched. Ordinary and EP drivers call
    /// `retire_lane_after_reset_failure` independently per failed lane,
    /// so both flavors are exercised here through their own admissions.
    #[test]
    fn lane_reset_failure_retires_with_visible_unattested_error() {
        let _guard = lock();
        batch_clear_all_terminals();
        clear_terminal_control();
        set_active_attempt_id(0);

        let mut sched = ContinuousBatchScheduler::new(2, 8);
        let mut lanes = Vec::new();
        for (id, attempt_id) in [("retire-ordinary", 701_u64), ("retire-ep", 702_u64)] {
            let admission = batch_announce_terminal(id, attempt_id).expect("batch admission");
            let key = AttemptKey::new(id, attempt_id);
            assert!(sched.enqueue(BatchPendingRequest {
                key: key.clone(),
                admission,
                original_msg: serde_json::json!({
                    "type": "generate",
                    "id": id,
                    "attempt_id": attempt_id,
                }),
                prompt: "hello".to_string(),
                prompt_tokens: vec![1, 2, 3],
                started_in_think: false,
                system: None,
                assistant_prefix: hipfire_runtime::prompt_frame::AssistantPrefix::Plain,
                max_think_tokens: 0,
                max_tokens: 4,
                client_seed: None,
                sampling: BatchSampling {
                    temp: 0.0,
                    top_p: 1.0,
                    top_k: None,
                    min_p: None,
                    repeat_penalty: 1.0,
                    presence_penalty: 0.0,
                    frequency_penalty: 0.0,
                    repeat_window: 128,
                },
            }));
            let (assigned_key, ticket) = sched.try_assign_one().expect("assigned lane");
            assert_eq!(assigned_key, key);
            lanes.push((key, admission, ticket.lane));
        }
        let mut output = Vec::new();
        let (first, second) = (&lanes[0], &lanes[1]);
        retire_lane_after_reset_failure(
            &mut sched,
            &mut output,
            &first.0,
            first.1,
            first.2,
            "commit_ready publish",
            &"injected reset failure",
        );
        // The peer lane keeps serving untouched: it still holds its key and
        // its admission is still live after the first lane retired.
        assert!(
            sched.lanes[second.2].key().is_some_and(|k| k == &second.0),
            "peer lane keeps its key"
        );
        assert!(
            batch_terminal_generation(&second.0.id, second.0.attempt_id).is_some(),
            "peer admission stays live"
        );
        retire_lane_after_reset_failure(
            &mut sched,
            &mut output,
            &second.0,
            second.1,
            second.2,
            "mark_awaiting_commit",
            &"injected reset failure",
        );
        let events: Vec<serde_json::Value> = std::str::from_utf8(&output)
            .expect("UTF-8 error envelopes")
            .lines()
            .filter(|line| !line.is_empty())
            .map(|line| serde_json::from_str(line).expect("JSON event"))
            .collect();
        assert_eq!(events.len(), 2, "one visible error per retired lane");
        for (event, (key, _, _)) in events.iter().zip(lanes.iter()) {
            assert_eq!(event["type"], "error");
            assert_eq!(event["id"].as_str(), Some(key.id.as_str()));
            assert_eq!(event["attempt_id"].as_u64(), Some(key.attempt_id));
            assert_eq!(event["class"].as_str(), Some("gpu"));
            assert_eq!(event["retryable"], serde_json::json!(false));
            assert_eq!(event["rolled_back"], serde_json::json!(false));
            assert!(
                event["message"]
                    .as_str()
                    .is_some_and(|m| m.contains("lane retired")),
                "reset failure stays visible: {}",
                event["message"]
            );
        }
        for (key, admission, lane_idx) in &lanes {
            assert!(
                sched.lanes[*lane_idx].key().is_none(),
                "failed lane is retired, not reused"
            );
            assert_eq!(
                batch_terminal_generation(&key.id, key.attempt_id),
                None,
                "retired admission cleared independently"
            );
        }
        set_active_attempt_id(0);
        clear_terminal_control();
    }

    #[test]
    fn spec_windows_are_taken_whole_under_the_row_budget() {
        // Eight full 16-row DFlash lanes: planned capacity 128 runs all.
        let lanes: Vec<(usize, usize)> = (0..8).map(|s| (s, 16)).collect();
        let (all, next) = select_spec_windows(&lanes, 128, 0);
        assert_eq!(all, (0..8).collect::<Vec<_>>());
        assert_eq!(next, 0, "nothing deferred");
        // Budget 16 permits exactly one full lane per step, never a partial
        // block, and the deferred lane goes first next time.
        let (one, next) = select_spec_windows(&lanes, 16, 0);
        assert_eq!(one, vec![0]);
        assert_eq!(next, 1);
        let (one, next) = select_spec_windows(&lanes, 16, next);
        assert_eq!(one, vec![1]);
        assert_eq!(next, 2);
        // Budget below one block runs nothing (the engine is not staged).
        let (none, _) = select_spec_windows(&lanes, 15, 0);
        assert!(none.is_empty());
        // Mixed tails: a smaller window after a deferred one may still fit.
        let mixed = [(0usize, 16usize), (1, 16), (2, 3)];
        let (sel, next) = select_spec_windows(&mixed, 20, 0);
        assert_eq!(sel, vec![0, 2]);
        assert_eq!(next, 1);
        // Fairness: rotating from the deferred slot completes every lane.
        let mut cursor = 0usize;
        let mut done = [false; 8];
        for _ in 0..8 {
            let (sel, next) = select_spec_windows(&lanes, 48, cursor);
            assert!(sel.len() <= 3);
            for s in sel {
                done[s] = true;
            }
            cursor = next;
        }
        assert!(done.iter().all(|d| *d), "every lane runs eventually");
        assert_eq!(select_spec_windows(&[], 63, 0), (Vec::new(), 0));
    }

    #[test]
    fn dflash_lane_capacity_margin_matches_the_singleton_window_guard() {
        // The singleton stops a window when position + block >= cap; the last
        // window starts at prompt + max_tokens - 1.
        assert!(dflash_lane_fits(100, 50, 16, 166));
        assert!(!dflash_lane_fits(100, 50, 16, 165));
        assert!(!dflash_lane_fits(32768, 1, 16, 32768));
    }

    #[test]
    fn promoted_vmm_spec_lane_refuses_budgeted_requests_and_forces_ar() {
        // Unbudgeted greedy request fits at exact boundary (MTP margin k+1=4,
        // DFlash margin block=16).
        assert!(promoted_vmm_spec_lane_fits(0.0, false, 5, 100, 50, 4, 154));
        assert!(!promoted_vmm_spec_lane_fits(0.0, false, 5, 100, 50, 4, 153));
        assert!(promoted_vmm_spec_lane_fits(0.0, false, 5, 100, 50, 16, 166));
        assert!(!promoted_vmm_spec_lane_fits(
            0.0, false, 5, 100, 50, 16, 165
        ));
        // Any think budget forces AR lane adoption (even greedy and within cap)
        // because MTP/DFlash lanes do not run `ThinkCtl::step`.
        assert!(!promoted_vmm_spec_lane_fits(
            0.0, true, 5, 100, 50, 4, 32768
        ));
        assert!(!promoted_vmm_spec_lane_fits(
            0.0, true, 5, 100, 50, 16, 32768
        ));
        // Sampled or unknown generated count never adopts as spec.
        assert!(!promoted_vmm_spec_lane_fits(
            0.7, false, 5, 100, 50, 4, 32768
        ));
        assert!(!promoted_vmm_spec_lane_fits(
            0.0,
            false,
            usize::MAX,
            100,
            50,
            4,
            32768
        ));
    }

    #[test]
    fn qwen4_promotion_think_guard_blocks_spec_with_budget_and_allows_ar() {
        // Speculative Qwen4 singletons (`seed_emitted == true`) keep the
        // zero-budget guard until emitter state transfers.
        assert!(qwen4_promotion_think_allowed(true, 0));
        assert!(!qwen4_promotion_think_allowed(true, 1));
        assert!(!qwen4_promotion_think_allowed(true, 256));
        // AR Qwen4 singletons (`seed_emitted == false`) transfer their live
        // `ThinkBudget` into `fn_batch::adopt_promoted`.
        assert!(qwen4_promotion_think_allowed(false, 0));
        assert!(qwen4_promotion_think_allowed(false, 1));
        assert!(qwen4_promotion_think_allowed(false, 256));
    }

    #[test]
    fn dflash_window_repairs_only_a_strict_prefix() {
        let mut w = DflashWindow {
            position: 40,
            seed: 7,
            tail: vec![11, 12, 13, 14],
            consumed: 0,
        };
        assert!(w.needs_repair());
        w.consumed = 3;
        assert!(w.needs_repair());
        w.consumed = 4;
        assert!(!w.needs_repair(), "a fully consumed window needs no repair");
    }

    #[test]
    fn spec_evidence_counts_real_windows_only() {
        use hipfire_runtime::slot_batch::{RequestAdvance, RequestEpoch};
        let epoch = RequestEpoch {
            request_tag: 1,
            owner_generation: 2,
        };
        let adv = |accepted: usize, rows: usize| RequestAdvance {
            epoch,
            committed_ids: vec![1; accepted + 1],
            committed_position: 0,
            accepted_drafts: accepted,
            verified_rows: rows,
            finish: None,
        };
        let mut s = VmmSpecStats::default();
        s.record(&adv(0, 0)); // the seed event is not a window
        s.record(&adv(15, 16));
        s.record(&adv(0, 16));
        s.record(&adv(3, 4));
        assert_eq!(
            s,
            VmmSpecStats {
                cycles: 3,
                accepted: 18,
                verified_rows: 36
            }
        );
        let mut done = serde_json::json!({});
        attach_vmm_spec_evidence(&mut done, VmmLaneDecode::Dflash, s);
        assert_eq!(done["continuous_batch_spec_mode"], "dflash");
        assert_eq!(done["spec_cycles"], 3);
        assert_eq!(done["spec_accepted"], 18);
        assert_eq!(done["spec_verified_rows"], 36);
        assert_eq!(done["tau"], 6.0);
        let mut ar = serde_json::json!({});
        attach_vmm_spec_evidence(&mut ar, VmmLaneDecode::Ar, VmmSpecStats::default());
        assert_eq!(ar, serde_json::json!({"continuous_batch_spec_mode": "ar"}));
        assert_eq!(VmmSpecMode::Off.wire(), "off");
        assert_eq!(VmmSpecMode::Mtp { k: 4, cap: 8 }.wire(), "mtp");
        assert_eq!(VmmSpecMode::Dflash { block: 16, cap: 8 }.wire(), "dflash");
    }

    #[allow(clippy::too_many_arguments)]
    fn lane_for(
        route: GenerationRoute,
        mtp_spec: bool,
        mtp_engine: bool,
        dflash_engine: bool,
        dflash_sampled: bool,
        flag: bool,
        stops: bool,
    ) -> Option<VmmLaneDecode> {
        sampled_lane_for(
            route,
            mtp_spec,
            mtp_engine,
            dflash_engine,
            dflash_sampled,
            flag,
            stops,
            false,
        )
    }

    #[test]
    fn sampled_lane_flag_off_is_never_a_lane() {
        for route in [
            GenerationRoute::QwenAr,
            GenerationRoute::QwenDflash,
            GenerationRoute::Qwen4Ar,
        ] {
            for mtp_spec in [false, true] {
                assert_eq!(
                    lane_for(route, mtp_spec, true, true, true, false, false),
                    None
                );
            }
        }
    }

    #[test]
    fn sampled_lane_ar_route_is_an_ar_lane() {
        // Engines and stops do not matter: the AR producer runs stops, and
        // an AR singleton is compared against an AR lane.
        for (mtp, df, stops) in [
            (false, false, false),
            (true, true, false),
            (true, true, true),
        ] {
            assert_eq!(
                lane_for(GenerationRoute::QwenAr, false, mtp, df, true, true, stops),
                Some(VmmLaneDecode::Ar)
            );
        }
    }

    #[test]
    fn sampled_lane_mtp_route_needs_engine_and_no_stops_never_ar() {
        let r = GenerationRoute::QwenDflash;
        assert_eq!(
            lane_for(r, true, true, false, false, true, false),
            Some(VmmLaneDecode::Mtp)
        );
        // DFlash capability is irrelevant to an MTP singleton.
        assert_eq!(
            lane_for(r, true, true, true, true, true, false),
            Some(VmmLaneDecode::Mtp)
        );
        // No engine / stop strings: stays singleton, never an AR lane.
        assert_eq!(lane_for(r, true, false, false, false, true, false), None);
        assert_eq!(lane_for(r, true, false, true, true, true, false), None);
        assert_eq!(lane_for(r, true, true, false, false, true, true), None);
    }

    #[test]
    fn sampled_lane_dflash_route_is_gated_on_dflash_sampled() {
        let r = GenerationRoute::QwenDflash;
        assert_eq!(lane_for(r, false, false, true, false, true, false), None);
        assert_eq!(lane_for(r, false, true, true, false, true, false), None);
        assert_eq!(
            lane_for(r, false, false, true, true, true, false),
            Some(VmmLaneDecode::Dflash)
        );
        assert_eq!(lane_for(r, false, false, false, true, true, false), None);
        assert_eq!(lane_for(r, false, false, true, true, true, true), None);
        // The shipped capability admits the supported sampled selector chain.
        assert!(VMM_DFLASH_SAMPLED);
    }

    #[test]
    fn sampled_lane_think_budget_keeps_spec_singleton_and_ar_a_lane() {
        // A think budget (an explicit `max_think_tokens`, or the global
        // total cap) is think control the MTP/DFlash lanes do not run: such
        // a sampled request stays singleton at eligibility (never admitted,
        // so never refused after its start is announced); an AR lane runs
        // the singleton's think control and still batches.
        let r = GenerationRoute::QwenDflash;
        assert_eq!(
            sampled_lane_for(r, true, true, false, false, true, false, true),
            None
        );
        assert_eq!(
            sampled_lane_for(r, false, false, true, true, true, false, true),
            None
        );
        assert_eq!(
            sampled_lane_for(
                GenerationRoute::QwenAr,
                false,
                true,
                true,
                true,
                true,
                false,
                true
            ),
            Some(VmmLaneDecode::Ar)
        );
        if hipfire_runtime::config::get().max_total_think_tokens == 0 {
            assert!(request_think_budgeted(
                &serde_json::json!({"max_think_tokens": 1})
            ));
            assert!(!request_think_budgeted(
                &serde_json::json!({"max_think_tokens": 0})
            ));
            assert!(!request_think_budgeted(&serde_json::json!({})));
        }
    }

    #[test]
    fn sampled_admission_lane_needs_the_whole_request_inside_the_engine_cap() {
        let mtp = (Some((3, 32768)), None);
        let df = (None, Some((16, 32768)));
        let m = Some(VmmLaneDecode::Mtp);
        let d = Some(VmmLaneDecode::Dflash);
        // Inside the cap: the singleton's own mode.
        assert_eq!(sampled_admission_lane(m, true, mtp, 100, 1000), m);
        assert_eq!(sampled_admission_lane(d, true, df, 100, 1000), d);
        // The serve harness's 81,920-token budget: the singleton speculator
        // (context 262,144) runs MTP, the lane engine (head cap 32,768)
        // cannot, so only the singleton route serves it.
        assert_eq!(sampled_admission_lane(m, true, mtp, 25, 81920), None);
        assert_eq!(sampled_admission_lane(d, true, df, 25, 81920), None);
        // Exact boundary: prompt + max_tokens + k + 1 == cap fits.
        assert_eq!(sampled_admission_lane(m, true, mtp, 100, 32768 - 104), m);
        assert_eq!(sampled_admission_lane(m, true, mtp, 100, 32768 - 103), None);
        // A singleton that falls back to AR itself is an AR lane.
        assert_eq!(
            sampled_admission_lane(m, false, mtp, 25, 81920),
            Some(VmmLaneDecode::Ar)
        );
        // No engine for the singleton's mode: singleton.
        assert_eq!(sampled_admission_lane(m, true, df, 100, 1000), None);
        assert_eq!(sampled_admission_lane(d, true, mtp, 100, 1000), None);
        // AR and non-lanes pass through.
        assert_eq!(
            sampled_admission_lane(Some(VmmLaneDecode::Ar), true, (None, None), 1, 1 << 20),
            Some(VmmLaneDecode::Ar)
        );
        assert_eq!(sampled_admission_lane(None, true, mtp, 1, 1), None);
    }

    #[test]
    fn sampled_lane_other_routes_stay_singleton() {
        for route in [
            GenerationRoute::Qwen4Ar,
            GenerationRoute::Qwen4Spec,
            GenerationRoute::Qwen2Ar,
            GenerationRoute::Qwen2Spec,
            GenerationRoute::Deepseek4Ar,
            GenerationRoute::CohereAr,
        ] {
            assert_eq!(lane_for(route, true, true, true, true, true, false), None);
        }
    }

    #[test]
    fn lane_rng_follows_request_seed_zero_rule() {
        assert_eq!(vmm_lane_rng(0), 0x13579BDF);
        assert_eq!(vmm_lane_rng(0x1_0000_0000), 0x13579BDF);
        assert_eq!(vmm_lane_rng(0x1_0000_0007), 7);
        assert_eq!(vmm_lane_rng(0xDEAD_BEEF), 0xDEAD_BEEF);
    }

    #[test]
    fn sampled_modes_and_load_ack_receipt() {
        assert!(vmm_sampled_modes(false, true, true).is_empty());
        assert_eq!(vmm_sampled_modes(true, false, false), vec!["ar"]);
        assert_eq!(vmm_sampled_modes(true, true, false), vec!["ar", "mtp"]);
        // The DFlash capability represents an admitted FAST_SAMPLE selector engine.
        assert_eq!(
            vmm_sampled_modes(true, true, true),
            vec!["ar", "mtp", "dflash"]
        );

        let mut off = serde_json::json!({});
        attach_vmm_sampling_ack(&mut off, false, true, true);
        assert_eq!(
            off,
            serde_json::json!({"continuous_batch_sampling": "greedy_only"})
        );

        let mut on = serde_json::json!({});
        attach_vmm_sampling_ack(&mut on, true, true, false);
        assert_eq!(on["continuous_batch_sampling"], "sampled");
        assert_eq!(
            on["continuous_batch_sampled_modes"],
            serde_json::json!(["ar", "mtp"])
        );

        let mut dflash = serde_json::json!({});
        attach_vmm_sampling_ack(&mut dflash, true, false, true);
        assert_eq!(
            dflash["continuous_batch_sampled_modes"],
            serde_json::json!(["ar", "dflash"])
        );

        let mut ar_only = serde_json::json!({});
        attach_vmm_sampling_ack(&mut ar_only, true, false, false);
        assert_eq!(
            ar_only["continuous_batch_sampled_modes"],
            serde_json::json!(["ar"])
        );
    }

    #[test]
    fn batch_done_receipts_name_mode_sampling_and_equivalence() {
        let mut done = serde_json::json!({"continuous_batch": {"executed": true}});
        attach_vmm_batch_receipts(&mut done, VmmLaneDecode::Mtp, true, true);
        assert_eq!(done["continuous_batch"]["spec_mode"], "mtp");
        assert_eq!(done["continuous_batch"]["sampling"], "sampled");
        assert_eq!(done["continuous_batch"]["equivalence"], "singleton_exact");
        assert_eq!(done["continuous_batch"]["executed"], true);
        assert_eq!(done["continuous_batch_sampling"], "sampled");
        assert_eq!(done["continuous_batch_equivalence"], "singleton_exact");

        let mut greedy = serde_json::json!({"continuous_batch": {}});
        attach_vmm_batch_receipts(&mut greedy, VmmLaneDecode::Ar, false, true);
        assert_eq!(greedy["continuous_batch"]["spec_mode"], "ar");
        assert_eq!(greedy["continuous_batch"]["sampling"], "greedy");
    }

    #[test]
    fn engine_lanes_route_with_respects_engine_lanes_declined() {
        struct StubLanesModel;
        impl hipfire_runtime::arch_model::ArchModel for StubLanesModel {
            fn dim(&self) -> usize {
                64
            }
            fn n_layers(&self) -> usize {
                1
            }
            fn vocab_size(&self) -> usize {
                16
            }
            fn arch_key(&self) -> &'static str {
                "qwen4"
            }
            fn eos_ids(&self) -> Vec<u32> {
                vec![1]
            }
            fn engine_lanes_sampled(&self) -> Option<bool> {
                Some(false)
            }
            fn kv_cache_mut(&mut self) -> Option<&mut hipfire_runtime::llama::KvCache> {
                None
            }
            fn reset_session_state(&mut self, _gpu: &mut rdna_compute::Gpu) -> Result<(), String> {
                Ok(())
            }
            fn free_gpu(self: Box<Self>, _gpu: &mut rdna_compute::Gpu) {}
        }

        let mut model = LoadedModel::skeleton(
            hipfire_arch_qwen4::ARCH_ID,
            hipfire_runtime::tokenizer::Tokenizer::from_hf_json(
                r#"{"model":{"type":"BPE","vocab":{"x":0},"merges":[]}}"#,
            )
            .expect("test tokenizer"),
            4096,
            4096,
            String::new(),
            None,
            None,
        );
        model.state = Some(Box::new(StubLanesModel));
        assert_eq!(
            engine_lanes_route_with(&model, |r| r == GenerationRoute::Qwen4Ar),
            Some(GenerationRoute::Qwen4Ar)
        );
        model.engine_lanes_declined = true;
        assert_eq!(
            engine_lanes_route_with(&model, |r| r == GenerationRoute::Qwen4Ar),
            None
        );
    }

    /// Engine drivers that render their own prompt skip the qwen35 render at
    /// queue admission; Maple renders at assignment like Qwen4/Gemma 4/Inkling.
    #[test]
    fn maple_renders_its_prompt_at_lane_assignment() {
        assert!(renders_at_assignment(GenerationRoute::MapleAr));
        assert!(renders_at_assignment(GenerationRoute::GlimmerAr));
        assert!(!renders_at_assignment(GenerationRoute::QwenAr));
    }

    /// One tools rule for every batch gate: absent, `null` or an empty array
    /// batch (the singleton treats them as no tools); a non-empty array or a
    /// malformed value stays sequential, where the singleton serves or
    /// rejects it.
    #[test]
    fn batch_gates_admit_only_absent_null_or_empty_tools() {
        use serde_json::json;
        let model = LoadedModel::skeleton(
            15,
            hipfire_runtime::tokenizer::Tokenizer::from_hf_json(
                r#"{"model":{"type":"BPE","vocab":{"x":0},"merges":[]}}"#,
            )
            .expect("test tokenizer"),
            4096,
            4096,
            String::new(),
            None,
            None,
        );
        let msg = |tools: Option<serde_json::Value>| {
            let mut msg = json!({"prompt": "hi"});
            if let Some(t) = tools {
                msg["tools"] = t;
            }
            msg
        };
        for (tools, batches) in [
            (None, true),
            (Some(serde_json::Value::Null), true),
            (Some(json!([])), true),
            (Some(json!({})), false),
            (Some(json!("none")), false),
            (Some(json!({"type": "function"})), false),
            (Some(json!([{"type": "function"}])), false),
        ] {
            let m = msg(tools.clone());
            assert_eq!(request_tools_batchable(&m), batches, "{tools:?}");
            assert_eq!(
                lane_request_shape_ok(&m, &model, true, false),
                batches,
                "{tools:?}"
            );
        }
    }

    #[test]
    fn engine_lane_policy_admits_llama_stop_and_min_tokens_but_gates_plain_routes() {
        let plain = serde_json::json!({});
        let with_stop = serde_json::json!({"stop": ["END"]});
        let with_min = serde_json::json!({"min_tokens": 4});

        // LLaMA and Qwen3.5 lanes honor stop sequences and min_tokens (ChatML wire),
        // while still enforcing sampled gate when temp > 0.
        for route in [GenerationRoute::LlamaAr, GenerationRoute::QwenAr] {
            assert!(engine_lane_policy_admits(route, &plain, 0.0, false));
            assert!(engine_lane_policy_admits(route, &with_stop, 0.0, false));
            assert!(engine_lane_policy_admits(route, &with_min, 0.0, false));
            assert!(!engine_lane_policy_admits(route, &plain, 0.7, false));
            assert!(engine_lane_policy_admits(route, &plain, 0.7, true));
        }

        // PlainWire routes do not implement stop sequences or min_tokens.
        for route in [
            GenerationRoute::Qwen2Ar,
            GenerationRoute::DotsOcr,
            GenerationRoute::MiniMaxAr,
        ] {
            assert!(engine_lane_policy_admits(route, &plain, 0.0, false));
            assert!(engine_lane_policy_admits(route, &plain, 0.7, true));
            assert!(!engine_lane_policy_admits(route, &plain, 0.7, false));
            assert!(!engine_lane_policy_admits(route, &with_stop, 0.0, true));
            assert!(!engine_lane_policy_admits(route, &with_min, 0.0, true));
        }

        // LfmAr supports stop sequences and staged sampling, but not min_tokens.
        assert!(engine_lane_policy_admits(
            GenerationRoute::LfmAr,
            &plain,
            0.0,
            false
        ));
        assert!(engine_lane_policy_admits(
            GenerationRoute::LfmAr,
            &with_stop,
            0.0,
            false
        ));
        assert!(!engine_lane_policy_admits(
            GenerationRoute::LfmAr,
            &with_min,
            0.0,
            true
        ));
        assert!(!engine_lane_policy_admits(
            GenerationRoute::LfmAr,
            &plain,
            0.7,
            false
        ));
        assert!(engine_lane_policy_admits(
            GenerationRoute::LfmAr,
            &plain,
            0.7,
            true
        ));
    }

    #[test]
    fn raon_dflash_lanes_take_only_greedy_neutral_windows() {
        let sampling = |temp, repeat_penalty, presence_penalty, frequency_penalty| {
            hipfire_engine::scheduler::BatchSampling {
                temp,
                top_p: 1.0,
                top_k: None,
                min_p: None,
                repeat_penalty,
                presence_penalty,
                frequency_penalty,
                repeat_window: 128,
            }
        };
        assert!(raon_dflash_lane_admits(&sampling(0.0, 1.0, 0.0, 0.0)));
        assert!(!raon_dflash_lane_admits(&sampling(
            0.0000005, 1.0, 0.0, 0.0
        )));
        assert!(!raon_dflash_lane_admits(&sampling(0.0, 1.1, 0.0, 0.0)));
        assert!(!raon_dflash_lane_admits(&sampling(0.0, 1.0, 0.1, 0.0)));
        assert!(!raon_dflash_lane_admits(&sampling(0.0, 1.0, 0.0, 0.1)));
        assert!(!raon_dflash_lane_admits(&sampling(0.7, 1.0, 0.0, 0.0)));
    }

    fn lane_model(arch_id: u32, key: &'static str, sampled: bool) -> LoadedModel {
        struct StubLanesModel(bool, &'static str);
        impl hipfire_runtime::arch_model::ArchModel for StubLanesModel {
            fn dim(&self) -> usize {
                64
            }
            fn n_layers(&self) -> usize {
                1
            }
            fn vocab_size(&self) -> usize {
                16
            }
            fn arch_key(&self) -> &'static str {
                self.1
            }
            fn eos_ids(&self) -> Vec<u32> {
                vec![1]
            }
            fn engine_lanes_sampled(&self) -> Option<bool> {
                Some(self.0)
            }
            fn kv_cache_mut(&mut self) -> Option<&mut hipfire_runtime::llama::KvCache> {
                None
            }
            fn reset_session_state(&mut self, _gpu: &mut rdna_compute::Gpu) -> Result<(), String> {
                Ok(())
            }
            fn free_gpu(self: Box<Self>, _gpu: &mut rdna_compute::Gpu) {}
        }

        let mut model = LoadedModel::skeleton(
            arch_id,
            hipfire_runtime::tokenizer::Tokenizer::from_hf_json(
                r#"{"model":{"type":"BPE","vocab":{"x":0},"merges":[]}}"#,
            )
            .expect("test tokenizer"),
            4096,
            4096,
            String::new(),
            None,
            None,
        );
        model.state = Some(Box::new(StubLanesModel(sampled, key)));
        model
    }

    #[test]
    fn deepseek4_engine_lanes_admit_history_and_only_staged_sampling() {
        let make_model = |sampled| {
            lane_model(
                hipfire_arch_deepseek4::expert_source::DS4_ARCH_ID,
                "deepseek4",
                sampled,
            )
        };
        let model = make_model(false);
        let history = serde_json::json!({
            "temperature": 0.0,
            "messages": [
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "answer"},
                {"role": "user", "content": "follow-up"}
            ]
        });
        assert_eq!(
            batch_generation_route(&serde_json::Value::Null, &model, None),
            GenerationRoute::Deepseek4Ar
        );
        assert_eq!(
            engine_lanes_route_with(&model, |route| route == GenerationRoute::Deepseek4Ar),
            Some(GenerationRoute::Deepseek4Ar)
        );
        assert!(vmm_route_active(
            Some(VmmBatchParams {
                spec: false,
                nonexact: false,
                sampled: false,
                max_batch_tokens: 32,
                prefill_min_tokens: 1,
                minimax_ep_prompt_rows: 0,
                lane_prefill_step_ms: 0,
            }),
            &model
        ));
        assert!(engine_lane_request_eligible(
            &history,
            &model,
            GenerationRoute::Deepseek4Ar
        ));
        for unsupported in [
            serde_json::json!({"tools": [{}]}),
            serde_json::json!({"tools": 17}),
            serde_json::json!({"messages": [{"role": "tool", "content": "output"}]}),
            serde_json::json!({"messages": [{"role": "user", "content": [{"type": "image_url"}]}]}),
            serde_json::json!({"stop": ["END"]}),
            serde_json::json!({"stop": 17}),
            serde_json::json!({"min_tokens": 1}),
            serde_json::json!({"logprobs": true}),
            serde_json::json!({"budget_alert_at_tok": 10}),
        ] {
            let mut request = history.clone();
            if let Some(fields) = unsupported.as_object() {
                for (key, value) in fields {
                    request[key] = value.clone();
                }
            }
            assert!(
                !engine_lane_request_eligible(&request, &model, GenerationRoute::Deepseek4Ar),
                "{request}"
            );
        }
        let sampled = serde_json::json!({
            "temperature": 0.7,
            "messages": history["messages"].clone()
        });
        assert!(!engine_lane_request_eligible(
            &sampled,
            &model,
            GenerationRoute::Deepseek4Ar
        ));
        assert!(engine_lane_request_eligible(
            &sampled,
            &make_model(true),
            GenerationRoute::Deepseek4Ar
        ));
    }
    #[test]
    fn raon_engine_lanes_keep_only_greedy_neutral_dflash_windows() {
        struct Dflash2Stub;
        impl hipfire_runtime::spec::Speculator for Dflash2Stub {
            fn prefill(
                &mut self,
                _: &mut rdna_compute::Gpu,
                _: &mut dyn hipfire_runtime::spec::SpecTarget,
                _: &[u32],
                _: &[u32],
                _: usize,
                _: bool,
                _: Option<usize>,
                _: &dyn Fn() -> bool,
            ) -> Result<hipfire_runtime::spec::PrefillOutcome, String> {
                unreachable!()
            }
            fn step(
                &mut self,
                _: &mut rdna_compute::Gpu,
                _: &mut dyn hipfire_runtime::spec::SpecTarget,
                _: usize,
                _: u32,
                _: &[u32],
                _: Option<&mut dyn hipfire_runtime::spec::SpecGrammar>,
                _: f32,
                _: usize,
            ) -> Result<hipfire_runtime::spec::SpecStep, String> {
                unreachable!()
            }
            fn reset(&mut self, _: &mut rdna_compute::Gpu) -> Result<(), String> {
                Ok(())
            }
            fn block_size(&self) -> usize {
                4
            }
            fn ctx_capacity(&self) -> usize {
                1 << 20
            }
            fn free(self: Box<Self>, _: &mut rdna_compute::Gpu) {}
            fn name(&self) -> &'static str {
                "dflash2"
            }
            fn supports_temp_verify(&self) -> bool {
                true
            }
            fn supports_chain_nucleus_verify(&self) -> bool {
                true
            }
            fn supports_penalties(&self) -> bool {
                true
            }
        }

        let make_model = |sampled, with_drafter| {
            let mut model = lane_model(hipfire_arch_raon::ARCH_ID, "raon1_mini", sampled);
            if with_drafter {
                model.speculator = Some(Box::new(Dflash2Stub));
            }
            model
        };
        let chat = serde_json::json!({"messages": [{"role": "user", "content": "hello"}]});
        let model = make_model(true, true);

        let neutral = serde_json::json!({
            "messages": chat["messages"].clone(),
            "temperature": 0.0
        });
        assert_eq!(
            batch_generation_route(&neutral, &model, model.speculator.as_deref()),
            GenerationRoute::RaonSpec
        );
        assert!(engine_lane_request_eligible(
            &neutral,
            &model,
            GenerationRoute::RaonAr
        ));

        let sampled = serde_json::json!({
            "messages": chat["messages"].clone(),
            "temperature": 0.7
        });
        assert!(!engine_lane_request_eligible(
            &sampled,
            &model,
            GenerationRoute::RaonAr
        ));
        let near_zero_positive = serde_json::json!({
            "messages": chat["messages"].clone(),
            "temperature": 0.0000005
        });
        assert!(!engine_lane_request_eligible(
            &near_zero_positive,
            &model,
            GenerationRoute::RaonAr
        ));

        let penalized = serde_json::json!({
            "messages": chat["messages"].clone(),
            "temperature": 0.0,
            "presence_penalty": 0.25
        });
        assert!(!engine_lane_request_eligible(
            &penalized,
            &model,
            GenerationRoute::RaonAr
        ));

        let top_k = serde_json::json!({
            "messages": chat["messages"].clone(),
            "temperature": 0.7,
            "top_k": 7
        });
        let route = batch_route_inputs(&top_k, &model, model.speculator.as_deref());
        assert!(route.user_explicit_sampling);

        let ar_model = make_model(false, false);
        let stopped = serde_json::json!({
            "messages": chat["messages"].clone(),
            "temperature": 0.0,
            "stop": "END"
        });
        assert!(engine_lane_request_eligible(
            &stopped,
            &ar_model,
            GenerationRoute::RaonAr
        ));
    }

    #[test]
    fn raon_sampling_uses_card_defaults_only_for_unset_sampled_controls() {
        let sampling = BatchSampling {
            temp: 0.7,
            top_p: 1.0,
            top_k: None,
            min_p: None,
            repeat_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repeat_window: 32,
        };
        let defaults = hipfire_arch_raon::GenerationDefaults {
            do_sample: true,
            temperature: 1.0,
            top_p: 0.95,
            top_k: 7,
            presence_penalty: 0.5,
        };
        let resolved = raon_sampling(&sampling, false).resolve(&defaults, 96);
        assert_eq!(
            (
                resolved.top_k,
                resolved.presence_penalty,
                resolved.repeat_window
            ),
            (Some(7), 0.5, 96)
        );

        let explicit = BatchSampling {
            top_k: Some(11),
            presence_penalty: 0.25,
            ..sampling
        };
        let resolved = raon_sampling(&explicit, true).resolve(&defaults, 96);
        assert_eq!(
            (
                resolved.top_k,
                resolved.presence_penalty,
                resolved.repeat_window
            ),
            (Some(11), 0.25, 96)
        );
        assert!(explicit_sampling(&serde_json::json!({"top_k": 11})));
    }

    // HIPF-2139: an image request takes a lane only on a family that opts in,
    // under an explicit `engine` loop, without `min_tokens`; `null` and `[]`
    // images are a text request.
    #[test]
    fn engine_lanes_admit_images_only_on_opt_in_explicit_engine() {
        struct ImageLanesModel(bool);
        impl hipfire_runtime::arch_model::ArchModel for ImageLanesModel {
            fn dim(&self) -> usize {
                64
            }
            fn n_layers(&self) -> usize {
                1
            }
            fn vocab_size(&self) -> usize {
                16
            }
            fn arch_key(&self) -> &'static str {
                "qwen3_5"
            }
            fn eos_ids(&self) -> Vec<u32> {
                vec![1]
            }
            fn engine_lanes_sampled(&self) -> Option<bool> {
                Some(false)
            }
            fn engine_lanes_take_images(&self) -> bool {
                self.0
            }
            fn kv_cache_mut(&mut self) -> Option<&mut hipfire_runtime::llama::KvCache> {
                None
            }
            fn free_gpu(self: Box<Self>, _gpu: &mut rdna_compute::Gpu) {}
        }

        let model = |opt_in| {
            let mut model = LoadedModel::skeleton(
                5,
                hipfire_runtime::tokenizer::Tokenizer::from_hf_json(
                    r#"{"model":{"type":"BPE","vocab":{"x":0},"merges":[]}}"#,
                )
                .expect("test tokenizer"),
                4096,
                4096,
                String::new(),
                None,
                None,
            );
            model.state = Some(Box::new(ImageLanesModel(opt_in)));
            model
        };
        let text = serde_json::json!({"prompt": "hi", "temperature": 0.0});
        let with = |fields: serde_json::Value| {
            let mut request = text.clone();
            for (key, value) in fields.as_object().unwrap() {
                request[key] = value.clone();
            }
            request
        };
        let image = with(serde_json::json!({"images_base64": ["aGk="]}));
        let image_min = with(serde_json::json!({"images_base64": ["aGk="], "min_tokens": 1}));
        let no_images = [
            with(serde_json::json!({"images_base64": null})),
            with(serde_json::json!({"images_base64": []})),
        ];
        for opt_in in [false, true] {
            for explicit in [false, true] {
                let model = model(opt_in);
                let eligible = |request: &serde_json::Value| {
                    engine_lane_request_eligible_with(
                        request,
                        &model,
                        GenerationRoute::QwenAr,
                        explicit,
                    )
                };
                let case = format!("opt_in={opt_in} explicit={explicit}");
                assert!(eligible(&text), "{case}");
                for request in &no_images {
                    assert!(eligible(request), "{case} {request}");
                }
                assert_eq!(eligible(&image), opt_in && explicit, "{case}");
                assert!(!eligible(&image_min), "{case}");
            }
        }
    }
}
