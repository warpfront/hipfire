// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Helpers shared by more than one generation family.
//!
//! Single owner for the tail that made the first three-way split fail.
//! Families depend on this module; they never copy from it and never
//! depend on each other.

use hipfire_arch_deepseek4 as deepseek4;
use hipfire_arch_qwen35::qwen35;
use hipfire_arch_qwen35::speculative;
use hipfire_engine::emit::*;
use hipfire_engine::prompt::*;
use hipfire_engine::redline::*;
use hipfire_engine::scheduler::*;
use hipfire_engine::terminal::*;
use hipfire_engine::turn_cache::*;
use hipfire_loader::{AsstTurnCache, LoadedModel};
use hipfire_runtime::prompt_frame::ThinkMode;
use hipfire_runtime::spec::{ClientEvent, FinishSummary, SpecTarget, Speculator, StopReason};
use std::any::Any;
use std::io::Write;

/// Permanently latch a per-request think cap once its numeric budget is hit.
///
/// The close-token injection alone is insufficient: a model may reopen
/// `<think>` or continue an unbounded visible answer. The latch blocks future
/// openers and activates the existing bounded answer tail.
pub(crate) fn latch_request_think_cap(
    budget_hit: bool,
    generated: usize,
    force_answer_latched: &mut bool,
    latch_gen_mark: &mut Option<usize>,
) -> bool {
    if !budget_hit {
        return false;
    }
    let newly_latched = !*force_answer_latched;
    *force_answer_latched = true;
    latch_gen_mark.get_or_insert(generated);
    newly_latched
}

/// Build the fingerprint-key string for an emitted assistant turn so
/// it matches `msg.content` as the CLI sends it back next turn.
/// Mirrors the *visible-content* transformation the bun CLI's HTTP
/// serve applies between SSE-relay and `messages[].content`:
///
///   1. Strip paired `<think>…</think>` blocks plus any trailing
///      whitespace (`cli/index.ts:1656-1658`).
///   2. Strip an unclosed `<think>…$` tail (same site).
///   3. Strip an orphan `</think>` opener — when the daemon's prompt
///      ends with `<think>\n` the model resumes inside think mode and
///      never emits an opening tag; the CLI's `inThink` state machine
///      (`cli/index.ts:2334-2365`) treats every token until `</think>`
///      as `reasoning_content` and only emits content from after the
///      close. We match that by stripping `text-up-to-and-including-
///      first-</think>` + trailing whitespace when no `<think>`
///      preceded it.
///   4. Strip the literal `<|im_end|>` substring (the CLI relay
///      removes it at `cli/index.ts:2366`).
///
/// Without (3) and (4) the fingerprint stored after turn N would
/// include reasoning + the ChatML terminator that the CLI strips
/// before sending back as `msg.content` on turn N+1, dropping the
/// cache hit rate to ~zero for thinking-on Qwen models.
pub fn strip_think_for_fingerprint(s: &str) -> String {
    let mut out = s.to_string();
    // (1) + (2): paired/unclosed `<think>` blocks.
    loop {
        let open = match out.find("<think>") {
            Some(i) => i,
            None => break,
        };
        match out[open..].find("</think>") {
            Some(close_rel) => {
                let close_end = open + close_rel + "</think>".len();
                let mut tail = close_end;
                let bytes = out.as_bytes();
                while tail < bytes.len() {
                    let c = bytes[tail];
                    if c == b' ' || c == b'\n' || c == b'\t' || c == b'\r' {
                        tail += 1;
                    } else {
                        break;
                    }
                }
                out.replace_range(open..tail, "");
            }
            None => {
                out.truncate(open);
                break;
            }
        }
    }
    // (3): orphan `</think>` closer with no preceding opener (model
    // resumed inside think mode from the prompt's `<think>\n` prefix).
    if let Some(close_idx) = out.find("</think>") {
        let after_close = close_idx + "</think>".len();
        let mut tail = after_close;
        let bytes = out.as_bytes();
        while tail < bytes.len() {
            let c = bytes[tail];
            if c == b' ' || c == b'\n' || c == b'\t' || c == b'\r' {
                tail += 1;
            } else {
                break;
            }
        }
        out.replace_range(0..tail, "");
    }
    // (4): strip the literal `<|im_end|>` substring (CLI relay strips
    // it from every chunk before forwarding as content).
    while let Some(idx) = out.find("<|im_end|>") {
        out.replace_range(idx..idx + "<|im_end|>".len(), "");
    }
    out
}

/// Apply the same visible-content transformation before every assistant-turn
/// cache lookup and store. Keeping this centralized prevents the model's raw
/// emission (which can contain thinking markers and prompt-normalized
/// whitespace) from hashing differently than the history content returned by
/// an OpenAI-compatible client on the next turn.
pub fn normalize_asst_turn_for_fingerprint(s: &str) -> String {
    let stripped = strip_think_for_fingerprint(s);
    hipfire_runtime::tokenizer::maybe_normalize_prompt(&stripped).into_owned()
}

/// The cached turn an echoed assistant message replays: the entry for its
/// content/tool fingerprint `fp`, selected by its echoed `reasoning_content`
/// ([`AsstTurnCache::get_for_reasoning`]). `normalized` is the message content
/// as fingerprinted. A message with no visible content, no tool calls and no
/// echoed reasoning never hits: every reasoning-only turn shares that
/// fingerprint, and the turn the client echoes (one stopped inside its
/// reasoning is never stored) need not be the one cached, so the unique-entry
/// fallback would splice another turn's reasoning in its place. Such a
/// message renders from its text.
pub fn lookup_echoed_asst_turn<'c>(
    cache: &'c mut AsstTurnCache,
    fp: u64,
    normalized: &str,
    msg: &hipfire_runtime::prompt_frame::Message,
) -> Option<&'c hipfire_runtime::prompt_frame::CachedAssistantTurn> {
    let reasoning = msg.reasoning_content.as_deref().filter(|r| !r.is_empty());
    if reasoning.is_none() && msg.tool_calls.is_empty() && normalized.trim().is_empty() {
        return None;
    }
    cache.get_for_reasoning(&fp, reasoning)
}

/// Error message of a client cancel whose fail-closed rollback was not attested.
pub const UNATTESTED_CANCEL_MESSAGE: &str =
    "client cancelled; fail-closed rollback could not be attested";

/// Cancel terminal after production fail-closed rollback attestation.
///
/// Attested rollback (`rolled_back`) keeps the fold-compatible
/// `aborted`+`done(finish_reason=aborted)` pair. Unattested rollback emits
/// exactly one correlated nonretryable fail-closed error (with epilogue
/// context) and **no** `done` — never a second terminal.
pub fn emit_spec_cancel_after_rollback(
    stdout: &mut impl std::io::Write,
    id: &str,
    completion_tokens: usize,
    epilogue: &RollbackEpilogue,
) {
    if epilogue.rolled_back {
        crate::ar::emit_active_route_cancel(stdout, id, completion_tokens);
        return;
    }
    emit_fail_closed_error(
        stdout,
        Some(id),
        UNATTESTED_CANCEL_MESSAGE,
        "validation",
        false,
        epilogue,
    );
}

/// [`emit_spec_cancel_after_rollback`] through an explicitly selected producer
/// route (EP and pipeline-parallel serve loops own their route).
pub fn emit_cancel_after_rollback_for_route(
    route: crate::ar::GenerationRoute,
    stdout: &mut impl std::io::Write,
    id: &str,
    completion_tokens: usize,
    epilogue: &RollbackEpilogue,
) {
    if epilogue.rolled_back {
        crate::ar::emit_generation_cancel(route, stdout, id, completion_tokens);
        return;
    }
    emit_fail_closed_error_for_route(
        route,
        stdout,
        Some(id),
        UNATTESTED_CANCEL_MESSAGE,
        "validation",
        false,
        epilogue,
    );
}

/// Outcome of the single production fail-closed rollback epilogue.
///
/// `rolled_back` is true only after every required host/target/spec/graph
/// reset AND a successful GPU `device_synchronize`. Callers must not claim
/// rollback before this struct is returned.
///
/// Fallible reset steps (`bind_thread`, `memset`, arch `reset` Results) are
/// accumulated. Synchronize is still attempted after an earlier failure so the
/// device is drained, but any reset or sync error keeps `rolled_back=false`.
#[derive(Debug, Clone)]
pub struct RollbackEpilogue {
    pub rolled_back: bool,
    /// Present when `rolled_back` is false (sync/reset could not be attested).
    pub context: Option<String>,
}

/// One production rollback epilogue for spec-step / forced-advance / grammar /
/// malformed / open-think / cancel failure paths.
///
/// Order (single epilogue — no caller-side duplicate):
/// 1. clear host cursors/history (`seq_pos`, `conversation_tokens`)
/// 2. reset target KV/recurrent/compact (slot or host bundle path)
/// 3. free host checkpoint rings; reset drafter/speculator
/// 4. invalidate captured HIP graphs + request-local replay observations
/// 5. `device_synchronize`
///
/// `rolled_back` is true only when every required reset and synchronize succeeds.
///
/// When the caller already holds a live `&mut dyn Speculator` derived from
/// `m.speculator`, prefer [`production_fail_closed_rollback_live`] so host
/// fields can be reborrowed disjointly without aliasing `m.speculator`.
pub fn production_fail_closed_rollback(
    m: &mut LoadedModel,
    gpu: &mut rdna_compute::Gpu,
    slot: Option<&mut dyn SpecTarget>,
    spec: Option<&mut dyn Speculator>,
) -> RollbackEpilogue {
    // The reset below discards the live state, so a deferred terminal seed
    // (`LoadedModel::spec_deferred_seed`) is dropped unfed.
    m.spec_deferred_seed = None;
    if slot.is_none() && spec.is_none() {
        if let Some(epilogue) = qwen4_pp_rollback(m) {
            return epilogue;
        }
    }
    // A pipeline-mesh model that owns its lifecycle (`ArchModel::
    // owns_mesh_lifecycle`) resets every rank through the PP epilogue.
    if slot.is_none()
        && spec.is_none()
        && m.pp > 1
        && m.state
            .as_deref()
            .is_some_and(|state| state.owns_mesh_lifecycle())
    {
        return production_pp_fail_closed_rollback(m, gpu);
    }
    m.seq_pos = 0;
    m.conversation_tokens.clear();
    // The full reset forgets every conversation, those the engine keeps in
    // lanes too.
    crate::engine::serve::forget_records(m);
    fail_closed_reset_target_and_spec(m, gpu, slot, spec)
}

/// Live-slot form used inside `generate_spec` while `spec` is borrowed from
/// `m.speculator` and `slot` from the RAII guard — host fields only.
///
/// Takes the host counters and checkpoint rings as disjoint reborrows so the
/// RAII target guard's `&mut m.state` can remain live without aliasing
/// `LoadedModel`. Same reset ordering as [`production_fail_closed_rollback`].
pub fn production_fail_closed_rollback_live(
    seq_pos: &mut usize,
    conversation_tokens: &mut Vec<u32>,
    prefill_checkpoints: &mut Vec<(usize, speculative::DeltaNetSnapshot)>,
    dflash_checkpoints: &mut Vec<(usize, speculative::DeltaNetSnapshot)>,
    asst_turn_cache: &mut hipfire_loader::AsstTurnCache,
    gpu: &mut rdna_compute::Gpu,
    slot: &mut dyn SpecTarget,
    spec: &mut dyn Speculator,
) -> RollbackEpilogue {
    *seq_pos = 0;
    conversation_tokens.clear();
    asst_turn_cache.clear();
    // Host-side AR/vestigial rings (speculator owns the live DFlash ring).
    free_checkpoints(prefill_checkpoints, gpu);
    free_checkpoints(dflash_checkpoints, gpu);
    let mut first_err: Option<String> = None;
    if let Err(e) = slot.reset_recurrent(gpu) {
        push_reset_err(&mut first_err, "reset_recurrent", e);
    }
    if let Err(e) = spec.reset(gpu) {
        push_reset_err(&mut first_err, "spec.reset", e);
    }
    fail_closed_invalidate_graphs_and_replay(gpu);
    let prior = match first_err {
        Some(e) => Err(e),
        None => Ok(()),
    };
    let epilogue = fail_closed_epilogue_after_sync(prior, fail_closed_device_sync(gpu));
    if epilogue.rolled_back {
        gpu.replay.begin_replay_observation_window();
    }
    epilogue
}

/// What a mid-decode client cancel does with the live conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CancelDisposition {
    /// The target KV / recurrent state is exactly the committed stream of
    /// `len` tokens (prompt + every decode token actually fed): the cancelled
    /// request is a committed turn prefix, so keep it for the next request.
    KeepCommitted { len: usize },
    /// The cursors cannot attest the boundary (or the route is outside the
    /// validated configuration): the full fail-closed reset.
    FullReset,
}

/// The one decision a mid-decode cancel makes (host-side, no device work).
///
/// `eligible` is the route/configuration gate the caller proves (single GPU,
/// resident Qwen3.5-class target, no KV compaction, no adaptive KV,
/// no stale drafter). `stream_len` is the length of the host record of the
/// committed token stream (`None` = it could not be reconstructed) and `fed`
/// the device cursor: how many tokens the target KV / DeltaNet state has
/// consumed. The boundary is attested only when both agree.
pub fn cancel_disposition(
    eligible: bool,
    stream_len: Option<usize>,
    fed: usize,
) -> CancelDisposition {
    match stream_len {
        Some(len) if eligible && fed > 0 && len == fed => {
            CancelDisposition::KeepCommitted { len: fed }
        }
        _ => CancelDisposition::FullReset,
    }
}

/// Committed stream of a speculative decode at a cycle boundary (the top of
/// the decode loop): `prompt` plus the decode tokens already fed into the
/// target, i.e. `emitted` without its pending seed (the seed is emitted to the
/// client but not yet fed). `None` unless the cursors agree: `position` is the
/// number of tokens fed, `emitted` holds exactly one pending seed beyond the
/// fed decode tokens (`pending_seed`, `None` when the last token is not
/// committable) and that seed is its last element.
pub fn spec_cancel_committed_stream(
    prompt: &[u32],
    emitted: &[u32],
    position: usize,
    pending_seed: Option<u32>,
) -> Option<Vec<u32>> {
    let fed_decode = position.checked_sub(prompt.len())?;
    if emitted.len() != fed_decode + usize::from(pending_seed.is_some()) {
        return None;
    }
    if let Some(seed) = pending_seed {
        if emitted.last() != Some(&seed) {
            return None;
        }
    }
    let mut stream = Vec::with_capacity(position);
    stream.extend_from_slice(prompt);
    stream.extend_from_slice(&emitted[..fed_decode]);
    Some(stream)
}

/// Free every checkpoint beyond the committed length (it would describe
/// tokens the kept conversation no longer contains).
fn free_checkpoints_past(
    cks: &mut Vec<(usize, speculative::DeltaNetSnapshot)>,
    committed_len: usize,
    gpu: &mut rdna_compute::Gpu,
) {
    let mut i = 0;
    while i < cks.len() {
        if cks[i].0 > committed_len {
            cks.remove(i).1.free_gpu(gpu);
        } else {
            i += 1;
        }
    }
}

/// Kept-prefix settlement: drop checkpoints past the kept length, drain the
/// device so the terminal follows an attested state. No graph or replay
/// invalidation: a cycle boundary is the state a normal end-of-turn leaves.
fn settle_kept_prefix(
    prefill_checkpoints: &mut Vec<(usize, speculative::DeltaNetSnapshot)>,
    dflash_checkpoints: &mut Vec<(usize, speculative::DeltaNetSnapshot)>,
    committed_len: usize,
    gpu: &mut rdna_compute::Gpu,
) -> RollbackEpilogue {
    free_checkpoints_past(prefill_checkpoints, committed_len, gpu);
    free_checkpoints_past(dflash_checkpoints, committed_len, gpu);
    let epilogue = fail_closed_epilogue_after_sync(Ok(()), fail_closed_device_sync(gpu));
    if epilogue.rolled_back {
        eprintln!("[qwen-cache cancel] kept committed prefix pos={committed_len}");
    }
    epilogue
}

/// Boundary evidence for [`production_cancel_epilogue_live`].
pub struct CancelBoundary {
    /// The route/configuration gate (see [`cancel_disposition`]).
    pub eligible: bool,
    /// Tokens the target KV / DeltaNet state has consumed.
    pub fed: usize,
    /// Host record of those tokens (see [`spec_cancel_committed_stream`]).
    pub stream: Option<Vec<u32>>,
}

/// Mid-decode cancel epilogue for the speculative route (live-slot form, the
/// sibling of [`production_fail_closed_rollback_live`]). A cancel at a
/// committed cycle boundary keeps the session: `seq_pos`/`conversation_tokens`
/// become the committed stream, the assistant-turn cache, checkpoint rings
/// (at or before the kept length) and drafter state are left as a normal turn
/// end leaves them, and the device is synchronized. Anything the cursors
/// cannot attest, or a failed synchronize, takes the full fail-closed reset.
#[allow(clippy::too_many_arguments)]
pub fn production_cancel_epilogue_live(
    seq_pos: &mut usize,
    conversation_tokens: &mut Vec<u32>,
    prefill_checkpoints: &mut Vec<(usize, speculative::DeltaNetSnapshot)>,
    dflash_checkpoints: &mut Vec<(usize, speculative::DeltaNetSnapshot)>,
    asst_turn_cache: &mut hipfire_loader::AsstTurnCache,
    gpu: &mut rdna_compute::Gpu,
    slot: &mut dyn SpecTarget,
    spec: &mut dyn Speculator,
    boundary: CancelBoundary,
) -> RollbackEpilogue {
    let CancelBoundary {
        eligible,
        fed,
        stream,
    } = boundary;
    if let (CancelDisposition::KeepCommitted { len }, Some(stream)) = (
        cancel_disposition(eligible, stream.as_ref().map(Vec::len), fed),
        stream,
    ) {
        *seq_pos = len;
        *conversation_tokens = stream;
        let epilogue = settle_kept_prefix(prefill_checkpoints, dflash_checkpoints, len, gpu);
        if epilogue.rolled_back {
            return epilogue;
        }
    }
    production_fail_closed_rollback_live(
        seq_pos,
        conversation_tokens,
        prefill_checkpoints,
        dflash_checkpoints,
        asst_turn_cache,
        gpu,
        slot,
        spec,
    )
}

/// Mid-decode cancel epilogue for the AR route: `seq_pos` and
/// `conversation_tokens` are already the committed stream (every fed token is
/// committed as it is forwarded), so a cancel at the top of the decode loop
/// keeps them when they agree and `eligible`, else the full reset
/// ([`production_fail_closed_rollback`]).
pub fn production_cancel_epilogue(
    m: &mut LoadedModel,
    gpu: &mut rdna_compute::Gpu,
    eligible: bool,
) -> RollbackEpilogue {
    // A kept prefix includes a deferred terminal seed: feed it first.
    crate::qwen::settle_deferred_spec_seed(m, gpu);
    if let CancelDisposition::KeepCommitted { len } =
        cancel_disposition(eligible, Some(m.conversation_tokens.len()), m.seq_pos)
    {
        let epilogue = settle_kept_prefix(
            &mut m.prefill_checkpoints,
            &mut m.dflash_checkpoints,
            len,
            gpu,
        );
        if epilogue.rolled_back {
            return epilogue;
        }
    }
    production_fail_closed_rollback(m, gpu, None, None)
}

fn qwen4_pp_owns_reset(pp: usize, active_qwen4_mesh: bool) -> bool {
    pp > 1 && active_qwen4_mesh
}

/// Only the admitted Qwen4 native drafter may participate in a mesh reset.
/// A speculator's display name is not an ownership proof.
fn qwen4_pp_reset_drafter(
    drafter: Option<&mut dyn Any>,
) -> Result<&mut hipfire_arch_qwen4::mtp_spec::Qwen4MtpDrafter, String> {
    drafter
        .and_then(|drafter| drafter.downcast_mut::<hipfire_arch_qwen4::mtp_spec::Qwen4MtpDrafter>())
        .ok_or_else(|| {
            "qwen4 topology.pp reset found a speculator other than native Qwen4 MTP".into()
        })
}

fn qwen4_pp_reset_owners(
    bundle: &mut hipfire_arch_qwen4::bundle::Qwen4Bundle,
    gpus: &mut hipfire_runtime::multi_gpu::Gpus,
    spec: Option<&mut dyn Speculator>,
    has_checkpoints: bool,
) -> Result<(), String> {
    if has_checkpoints {
        return Err("qwen4 topology.pp reset found checkpoint state excluded by admission".into());
    }
    // Resolve the drafter before any GPU operation; foreign speculative state
    // cannot be reset through the output owner's native-MTP entry.
    let drafter = match spec {
        Some(spec) => Some(qwen4_pp_reset_drafter(spec.drafter_any_mut())?),
        None => None,
    };
    bundle.pp_reset(gpus).map_err(|error| error.to_string())?;
    if let Some(drafter) = drafter {
        drafter.pp_mtp_reset(gpus, bundle)?;
    }
    Ok(())
}

/// Live-slot PP rollback: target and native drafter use the same admitted
/// hardware owner, never the daemon's otherwise unused control handle.
pub fn production_fail_closed_rollback_live_pp(
    seq_pos: &mut usize,
    conversation_tokens: &mut Vec<u32>,
    prefill_checkpoints: &mut Vec<(usize, speculative::DeltaNetSnapshot)>,
    dflash_checkpoints: &mut Vec<(usize, speculative::DeltaNetSnapshot)>,
    asst_turn_cache: &mut AsstTurnCache,
    gpus: &mut hipfire_runtime::multi_gpu::Gpus,
    slot: &mut dyn SpecTarget,
    spec: &mut dyn Speculator,
) -> RollbackEpilogue {
    *seq_pos = 0;
    conversation_tokens.clear();
    asst_turn_cache.clear();
    let result = match slot
        .as_any_mut()
        .downcast_mut::<hipfire_arch_qwen4::bundle::Qwen4Bundle>()
    {
        Some(bundle) if bundle.pp_mesh_active() => qwen4_pp_reset_owners(
            bundle,
            gpus,
            Some(spec),
            !prefill_checkpoints.is_empty() || !dflash_checkpoints.is_empty(),
        ),
        _ => Err("qwen4 topology.pp reset is missing its admitted target bundle".into()),
    };
    RollbackEpilogue {
        rolled_back: result.is_ok(),
        context: result.err(),
    }
}

/// Qwen4's band adapter resets every model GPU through the `LoadedModel`
/// hardware owner. Its all-band reset is already drained; neither a daemon
/// root reset nor the legacy Qwen3.5 DN reset applies to that route.
fn qwen4_pp_rollback(m: &mut LoadedModel) -> Option<RollbackEpilogue> {
    if !qwen4_pp_owns_reset(
        m.pp,
        m.qwen4().is_some_and(|bundle| bundle.pp_mesh_active()),
    ) {
        return None;
    }
    m.seq_pos = 0;
    m.conversation_tokens.clear();
    m.asst_turn_cache.clear();
    let has_checkpoints = !m.prefill_checkpoints.is_empty() || !m.dflash_checkpoints.is_empty();
    let result = match (
        m.state.as_deref_mut().and_then(|state| {
            (state as &mut dyn Any).downcast_mut::<hipfire_arch_qwen4::bundle::Qwen4Bundle>()
        }),
        m.pp_gpus.as_mut(),
    ) {
        (Some(bundle), Some(gpus)) => qwen4_pp_reset_owners(
            bundle,
            gpus,
            m.speculator
                .as_mut()
                .map(|spec| &mut **spec as &mut dyn Speculator),
            has_checkpoints,
        ),
        _ => Err("qwen4 topology.pp reset is missing its admitted Gpus owner".into()),
    };
    let context = result.err();
    Some(RollbackEpilogue {
        rolled_back: context.is_none(),
        context,
    })
}

/// Pipeline-parallel production fail-closed rollback (G4.7).
///
/// Extends [`production_fail_closed_rollback`] — host cursors, asst-turn
/// cache clear, pp-aware recurrent/DN reset via [`reset_qwen35_recurrent`]
/// (per-LA-device `bind_thread` + memset with error accumulation), llama KV
/// arm, checkpoint rings, spec reset, single-`gpu` graph invalidate + sync —
/// to the full PP device set: captured graphs are invalidated and the device
/// is synchronized on `gpu` AND every `m.pp_gpus` device, each under its own
/// `bind_thread`, with every failure accumulated via [`push_reset_err`].
/// `rolled_back` is true only when every reset and every per-device sync
/// succeeds.
///
/// `gpu` is the daemon's single handle (bound to the same physical device as
/// `pp_gpus.devices[0]`); the shared HIP heap does not imply shared graph
/// handles or drained streams, so per-device invalidate + sync is required
/// (precedent: `ep_reset_after_abort` in qwen.rs).
///
/// A missing `pp_gpus` with `pp > 1` is recorded as an attestation error
/// (fail-closed); with `pp <= 1` this degrades to the single-device rollback.
pub fn production_pp_fail_closed_rollback(
    m: &mut LoadedModel,
    gpu: &mut rdna_compute::Gpu,
) -> RollbackEpilogue {
    if let Some(epilogue) = qwen4_pp_rollback(m) {
        return epilogue;
    }
    m.seq_pos = 0;
    m.conversation_tokens.clear();
    let single = fail_closed_reset_target_and_spec(m, gpu, None, None);
    let mut first_err: Option<String> = single.context;
    if m.pp > 1 {
        match m.pp_gpus.as_mut() {
            Some(gpus) => {
                // The mesh-owning model resets its ranks first (drained), then
                // the per-device graph invalidation and sync below attest it.
                if let Some(state) = m
                    .state
                    .as_deref_mut()
                    .filter(|state| state.owns_mesh_lifecycle())
                {
                    if let Err(e) = state.reset_session_state_mesh(gpu, gpus) {
                        push_reset_err(&mut first_err, "pp mesh reset", e);
                    }
                }
                for (rank, dev) in gpus.devices.iter_mut().enumerate() {
                    if let Err(e) = dev.bind_thread() {
                        push_reset_err(
                            &mut first_err,
                            &format!("pp rank{rank} graph bind_thread"),
                            e,
                        );
                    }
                    dev.invalidate_graph_state();
                }
                for (rank, dev) in gpus.devices.iter_mut().enumerate() {
                    if let Err(e) = dev.bind_thread() {
                        push_reset_err(
                            &mut first_err,
                            &format!("pp rank{rank} sync bind_thread"),
                            e,
                        );
                    }
                    if let Err(e) = dev.hip.device_synchronize() {
                        push_reset_err(
                            &mut first_err,
                            &format!("pp rank{rank} device_synchronize"),
                            e,
                        );
                    }
                }
            }
            None => push_reset_err(&mut first_err, "pp_gpus", "pp>1 with no pp_gpus"),
        }
    }
    match first_err {
        None => RollbackEpilogue {
            rolled_back: true,
            context: None,
        },
        Some(e) => {
            // Unattested: no replay observation may survive a dirty turn.
            gpu.replay.invalidate_replay_observation_window();
            RollbackEpilogue {
                rolled_back: false,
                context: Some(e),
            }
        }
    }
}
/// Reset one mesh-backed request through the route's complete lifecycle owner.
///
/// PP owns a daemon `Gpu` handle in addition to its per-rank `Gpus`, so callers
/// pass `Some(gpu)` and this dispatches to the all-device PP epilogue. Dense TP
/// EP owns all device handles inside `LoadedModel::ep`, so it passes `None` and
/// reuses the EP all-rank reset. A missing handle is itself an unattested
/// failure; no caller may continue toward a normal terminal on that path.
pub fn reset_mesh_request_state(
    m: &mut LoadedModel,
    gpu: Option<&mut rdna_compute::Gpu>,
) -> RollbackEpilogue {
    if let Some(epilogue) = qwen4_pp_rollback(m) {
        return epilogue;
    }
    if m.pp > 1 {
        return match gpu {
            Some(gpu) => production_pp_fail_closed_rollback(m, gpu),
            None => {
                m.seq_pos = 0;
                m.conversation_tokens.clear();
                RollbackEpilogue {
                    rolled_back: false,
                    context: Some("PP reset missing daemon GPU handle".to_string()),
                }
            }
        };
    }
    if m.ep.is_some() {
        return crate::qwen::ep_reset_after_abort(m);
    }
    match gpu {
        Some(gpu) => production_fail_closed_rollback(m, gpu, None, None),
        None => {
            m.seq_pos = 0;
            m.conversation_tokens.clear();
            RollbackEpilogue {
                rolled_back: false,
                context: Some("mesh reset has no EP or daemon GPU handle".to_string()),
            }
        }
    }
}

fn emit_active_error_route_aware(
    stdout: &mut impl std::io::Write,
    id: Option<&str>,
    message: &str,
    class: &str,
    retryable: bool,
    rolled_back: bool,
) {
    if crate::ar::active_generation_route().is_some() {
        crate::ar::emit_active_route_error(stdout, id, message, class, retryable, rolled_back);
    } else {
        emit_active_attempt_error(stdout, id, message, class, retryable, rolled_back);
    }
}

/// The HIP runtime's out-of-memory text (`hipMalloc: out of memory`, `hipMemCreate: out of memory`).
pub(crate) const DEVICE_OUT_OF_MEMORY: &str = "out of memory";

/// The wire class and retryability of a fail-closed error. A device that ran out of memory is a
/// capacity condition, never the client's fault: `overload` + retryable (HTTP 503 with
/// `Retry-After`), whatever class the failing step names. Every other failure keeps its class.
pub(crate) fn fail_closed_wire<'a>(
    message: &str,
    class: &'a str,
    retryable: bool,
) -> (&'a str, bool) {
    if message.contains(DEVICE_OUT_OF_MEMORY) {
        ("overload", true)
    } else {
        (class, retryable)
    }
}

/// Emit one correlated fail-closed error (no done). Appends epilogue context
/// when rollback could not be attested.
pub fn emit_fail_closed_error(
    stdout: &mut impl std::io::Write,
    id: Option<&str>,
    message: &str,
    class: &str,
    retryable: bool,
    epilogue: &RollbackEpilogue,
) {
    let (class, retryable) = fail_closed_wire(message, class, retryable);
    emit_fail_closed_error_as(stdout, id, message, class, retryable, epilogue);
}

/// [`emit_fail_closed_error`] with the wire class as given: never reclassified
/// from the message, which for a protocol error quotes model output (a
/// malformed tool call may spell "out of memory").
pub fn emit_fail_closed_error_as(
    stdout: &mut impl std::io::Write,
    id: Option<&str>,
    message: &str,
    class: &str,
    retryable: bool,
    epilogue: &RollbackEpilogue,
) {
    let full = match &epilogue.context {
        Some(ctx) if !epilogue.rolled_back => format!("{message} ({ctx})"),
        _ => message.to_string(),
    };
    emit_active_error_route_aware(stdout, id, &full, class, retryable, epilogue.rolled_back);
    let _ = stdout.flush();
}

/// Emit a fail-closed error through an explicitly selected producer route.
/// Batch drivers use this variant so one lane cannot clear the global route
/// before another lane releases its own `(id, attempt_id)` start latch.
pub fn emit_fail_closed_error_for_route(
    route: crate::ar::GenerationRoute,
    stdout: &mut impl std::io::Write,
    id: Option<&str>,
    message: &str,
    class: &str,
    retryable: bool,
    epilogue: &RollbackEpilogue,
) {
    let full = match &epilogue.context {
        Some(ctx) if !epilogue.rolled_back => format!("{message} ({ctx})"),
        _ => message.to_string(),
    };
    let (class, retryable) = fail_closed_wire(message, class, retryable);
    crate::ar::emit_generation_error(
        route,
        stdout,
        id,
        &full,
        class,
        retryable,
        epilogue.rolled_back,
    );
    let _ = stdout.flush();
}

/// DS4 does not advertise semantic contract v2 (`gen_start.contract_version`).
/// Task 6 capability denial relies on this remaining unset until a later
/// producer registration proves full semantic-v2 shape.
///
/// Production gen_start selection MUST call [`gen_start_contract_version_for_arch`]
/// (or this DS4 helper) rather than a test-only constant.
pub fn ds4_gen_start_contract_version() -> Option<u32> {
    gen_start_contract_version_for_arch(9)
}

// helper gen_start_contract_version_for_arch 7104..7109
pub fn gen_start_contract_version_for_arch(arch_id: u32) -> Option<u32> {
    hipfire_loader::carrier_for(arch_id)
        .map(|c| c.caps().semantic_contract_version)
        .unwrap_or(None)
}

/// Pure terminal decision shared by DS4 AR, EP, and speculative DSML paths.
///
/// When DSML finishes with an unclosed/truncated tool protocol, production
/// paths must emit exactly one typed validation error, suppress `done`,
/// suppress assistant-cache store, and expose no tool calls.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ds4MalformedTerminalAction {
    /// Request-scoped error message (includes parser detail when available).
    pub message: String,
    /// Typed error class for retry gates.
    pub class: &'static str,
    /// Malformed model output is never automatically retried.
    pub retryable: bool,
    /// Fail-closed turns are not rolled back for retry.
    pub rolled_back: bool,
    /// Never emit `{type:"done",...}` after this action.
    pub emit_done: bool,
    /// Never write `asst_turn_cache` for this turn.
    pub store_cache: bool,
    /// Never release executable tool calls on the wire/fingerprint.
    pub expose_tool_calls: bool,
}

/// Build the shared fail-closed terminal action for malformed DSML.
///
/// `detail` is the parser/spec detail string (may be empty). Spec path may pass
/// a fixed detail when `FinishSummary` only carries the magic finish_reason.
pub fn ds4_malformed_terminal_action(detail: &str) -> Ds4MalformedTerminalAction {
    let message = if detail.is_empty() {
        "malformed DSML tool protocol".to_string()
    } else if detail.starts_with("malformed DSML tool protocol") {
        detail.to_string()
    } else {
        format!("malformed DSML tool protocol: {detail}")
    };
    Ds4MalformedTerminalAction {
        message,
        class: "validation",
        retryable: false,
        rolled_back: false,
        emit_done: false,
        store_cache: false,
        expose_tool_calls: false,
    }
}

/// Live wireability of a DSML stream event before the turn terminal.
/// Structured calls and malformed status are held turn-wide.
pub fn ds4_stream_event_wireable(ev: &hipfire_arch_deepseek4::dsml::StreamEvent) -> bool {
    use hipfire_arch_deepseek4::dsml::StreamEvent;
    matches!(ev, StreamEvent::Token(_) | StreamEvent::Reasoning(_))
}

/// Outcome of finishing a DS4 AR/EP DSML turn after turn-wide call buffering.
#[derive(Debug, Clone)]
pub enum Ds4ArEpRouteTerminal {
    /// Fail-closed: discard every buffered call; emit typed error; no done/cache.
    Malformed(Ds4MalformedTerminalAction),
    /// Tool-safe or plain terminal. `wire_tool_calls` is empty unless safe.
    Safe {
        finish_reason: &'static str,
        wire_tool_calls: Vec<hipfire_runtime::prompt_frame::ToolCall>,
        store_cache: bool,
    },
}

/// Absorb one DSML stream event into turn-local buffers.
/// `ToolCalls` are retained only; never released here.
pub fn ds4_absorb_stream_event(
    ev: &hipfire_arch_deepseek4::dsml::StreamEvent,
    text_buf: &mut String,
    tool_calls_buf: &mut Vec<hipfire_runtime::prompt_frame::ToolCall>,
    malformed: &mut Option<String>,
) {
    use hipfire_arch_deepseek4::dsml::StreamEvent;
    match ev {
        StreamEvent::Token(t) => text_buf.push_str(t),
        StreamEvent::Reasoning(_) => {}
        StreamEvent::ToolCalls(calls) => {
            for c in calls {
                tool_calls_buf.push(hipfire_runtime::prompt_frame::ToolCall {
                    id: None,
                    name: c.name.clone(),
                    arguments: c.arguments.clone(),
                    rendered_body: None,
                });
            }
        }
        StreamEvent::Malformed { detail } => {
            *malformed = Some(detail.clone());
        }
    }
}

// helper ds4_ar_ep_finish_route 7203..7232
pub fn ds4_ar_ep_finish_route(
    malformed: Option<String>,
    tool_calls_buf: Vec<hipfire_runtime::prompt_frame::ToolCall>,
    hit_length_cap: bool,
) -> Ds4ArEpRouteTerminal {
    if let Some(detail) = malformed {
        return Ds4ArEpRouteTerminal::Malformed(ds4_malformed_terminal_action(&detail));
    }
    if hit_length_cap {
        return Ds4ArEpRouteTerminal::Safe {
            finish_reason: "length",
            wire_tool_calls: Vec::new(),
            store_cache: false,
        };
    }
    if !tool_calls_buf.is_empty() {
        Ds4ArEpRouteTerminal::Safe {
            finish_reason: "tool_calls",
            wire_tool_calls: tool_calls_buf,
            store_cache: true,
        }
    } else {
        Ds4ArEpRouteTerminal::Safe {
            finish_reason: "stop",
            wire_tool_calls: Vec::new(),
            store_cache: true,
        }
    }
}

/// DS4 cache action for a safe terminal. Fingerprint text + wire tool_calls
/// match `build_deepseek4_dsml_prompt` lookup; the stored `cached_seq` is the
/// verbatim raw `streamed_tokens` body (no surround EOS/Assistant markers).
/// Empty trimmed content AND no tool_calls collides on the hash of
/// ("assistant", "") — such dead-weight empty turns never store.
pub fn ds4_turn_cache_action(
    store: bool,
    visible_for_cache: &str,
    tool_calls: Vec<hipfire_runtime::prompt_frame::ToolCall>,
) -> TurnCacheAction {
    let fingerprint_text = normalize_asst_turn_for_fingerprint(visible_for_cache);
    let replayable = !fingerprint_text.trim().is_empty() || !tool_calls.is_empty();
    TurnCacheAction {
        store: store && replayable,
        fingerprint_text,
        tool_calls,
    }
}

/// Derive cache action from the AR/EP pure route terminal.
pub fn ds4_ar_ep_cache_action(
    terminal: &Ds4ArEpRouteTerminal,
    visible_for_cache: &str,
) -> TurnCacheAction {
    match terminal {
        Ds4ArEpRouteTerminal::Malformed(_) => TurnCacheAction::skip(),
        Ds4ArEpRouteTerminal::Safe {
            store_cache,
            wire_tool_calls,
            ..
        } => ds4_turn_cache_action(*store_cache, visible_for_cache, wire_tool_calls.clone()),
    }
}

/// Pure EP abort wire shape (attempt-correlated aborted + done). Used by
/// production `ep_emit_abort` and no-GPU seam tests.
pub fn ds4_ep_abort_wire_events(
    id: &str,
    completion_tokens: usize,
    attempt_id: u64,
) -> (serde_json::Value, serde_json::Value) {
    (
        hipfire_runtime::semantic::wire_aborted(id, "client_cancelled", attempt_id),
        hipfire_runtime::semantic::wire_aborted_done(id, completion_tokens, attempt_id),
    )
}

/// Resolve whether a pure length-cap was hit (no semantic stop / decoded EOT).
/// Semantic stop (StopSequence / EOS / ThinkCap) or decoded EOT on the final
/// budget token is tool-safe stop/tool_calls, not length.
pub fn qwen_dflash_hit_length_cap(
    generated: usize,
    max_tokens: usize,
    decoded_eot: bool,
    semantic_stop: bool,
) -> bool {
    generated >= max_tokens && !decoded_eot && !semantic_stop
}

/// Wire `finish_reason` for a route without tool calls or stop sequences:
/// `"length"` when the budget ran out, `"stop"` otherwise. A decoded EOT on
/// the final budget token is a stop, not a length cap (AR parity).
pub fn length_or_stop(generated: usize, max_tokens: usize, decoded_eot: bool) -> &'static str {
    if generated >= max_tokens && !decoded_eot {
        "length"
    } else {
        "stop"
    }
}

/// Shared ctx-capacity margin for the spec entry guard (`generate_dflash`
/// AR fallback) and the in-loop guard (`generate_spec` hard error). A
/// request fits only when prompt + budget + one full draft block fits the
/// draft's context-indexed structures; the `+ block_size` margin is what the
/// mid-loop `position + block_size >= ctx_capacity` break enforces per
/// cycle. Both sites must use this so any request `generate_spec` would
/// refuse falls back to AR at entry instead of erroring after `gen_start`
/// (audit-DFlash Broken 5).
pub fn spec_ctx_request_fits(
    prompt_len: usize,
    max_tokens: usize,
    block_size: usize,
    ctx_capacity: usize,
) -> bool {
    prompt_len
        .saturating_add(max_tokens)
        .saturating_add(block_size)
        <= ctx_capacity
}

/// Refusal of a request that cannot fit the load's admitted context
/// (`LoadedModel::physical_cap`: `max_seq` after the measured post-load fit),
/// checked before anything is allocated. `prompt_len` is the whole rendered
/// conversation: a cached prefix occupies the same KV rows as a cold one.
/// `Some(message)` names the admitted limit; `None` admits.
pub fn context_length_refusal(
    prompt_len: usize,
    max_tokens: usize,
    admitted: usize,
) -> Option<String> {
    (prompt_len.saturating_add(max_tokens) > admitted).then(|| {
        format!(
            "context length exceeded: prompt ({prompt_len} tokens) + max_tokens ({max_tokens}) \
             exceeds the admitted context of {admitted} tokens (this load's max_seq); shorten \
             the conversation or lower max_tokens"
        )
    })
}

/// Room [`fit_max_tokens`] leaves below the context cap. Covers the
/// end-of-turn trailer and one speculative draft block, so a fitted request
/// passes both the AR budget guard and [`spec_ctx_request_fits`].
pub const FIT_MAX_TOKENS_MARGIN: usize = 64;

thread_local! {
    static FIT_MAX_TOKENS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Marks the generate request being handled on this thread as one whose
/// client omitted `max_tokens` (wire `max_tokens_fit: true`). Restores the
/// previous value on drop.
pub struct FitMaxTokensGuard {
    previous: bool,
}

impl FitMaxTokensGuard {
    pub fn set(fit: bool) -> Self {
        Self {
            previous: FIT_MAX_TOKENS.with(|cell| cell.replace(fit)),
        }
    }
}

impl Drop for FitMaxTokensGuard {
    fn drop(&mut self) {
        FIT_MAX_TOKENS.with(|cell| cell.set(self.previous));
    }
}

/// Generation budget for a context-length check.
///
/// An explicit client `max_tokens` is returned unchanged, so the caller's
/// `used + max_tokens > cap` check refuses it as before. When the client
/// omitted it ([`FitMaxTokensGuard`]), `max_tokens` is only a ceiling and is
/// clamped to the room left after the tokens already `used` (prompt, cached
/// prefix, trailer) minus [`FIT_MAX_TOKENS_MARGIN`]. With no room left the
/// value is returned unchanged so the prompt itself is refused.
pub fn fit_max_tokens(max_tokens: usize, used: usize, cap: usize) -> usize {
    fit_max_tokens_if(
        FIT_MAX_TOKENS.with(std::cell::Cell::get),
        max_tokens,
        used,
        cap,
    )
}

/// [`fit_max_tokens`] with the fit decision passed explicitly, for paths that
/// read it from a queued request instead of the handling thread.
pub fn fit_max_tokens_if(fit: bool, max_tokens: usize, used: usize, cap: usize) -> usize {
    if !fit {
        return max_tokens;
    }
    match cap
        .saturating_sub(used)
        .saturating_sub(FIT_MAX_TOKENS_MARGIN)
    {
        0 => max_tokens,
        room => max_tokens.min(room),
    }
}

/// Extract held ToolCalls from a FinishSummary (generate_spec holds them).
pub fn finish_summary_held_tool_calls(
    finish: &FinishSummary,
) -> Vec<hipfire_runtime::prompt_frame::ToolCall> {
    finish
        .events
        .iter()
        .find_map(|ev| match ev {
            ClientEvent::ToolCalls(c) => Some(c.clone()),
            _ => None,
        })
        .unwrap_or_default()
}

/// Apply a pre-built malformed action (shared AR/EP/spec decision path).
pub fn emit_ds4_malformed_action(
    stdout: &mut impl std::io::Write,
    id: &str,
    action: &Ds4MalformedTerminalAction,
) {
    debug_assert!(!action.emit_done);
    debug_assert!(!action.store_cache);
    debug_assert!(!action.expose_tool_calls);
    debug_assert!(!action.retryable);
    emit_active_error_route_aware(
        stdout,
        Some(id),
        &action.message,
        action.class,
        action.retryable,
        action.rolled_back,
    );
    let _ = stdout.flush();
}

/// Emit a parsed `deepseek4::dsml::StreamEvent` to the JSONL stream.
/// Maps:
///   - Token(text)        → `{type:"token",   id, text}`
///   - Reasoning(text)    → `{type:"reasoning", id, text}`
///   - ToolCalls(calls)   → **held** (return); staged onto commit_ready/done
///     via [`stage_terminal_tool_calls`] after a tool-safe terminal
///   - Malformed {..}     → no wire event (caller terminalizes with typed error)
///
/// The CLI / OpenAI HTTP layer translates these into the corresponding
/// SSE chunks (`content`, `reasoning_content`, `tool_calls.delta`).
pub fn emit_stream_event(
    stdout: &mut impl std::io::Write,
    id: &str,
    ev: hipfire_arch_deepseek4::dsml::StreamEvent,
) {
    use hipfire_arch_deepseek4::dsml::StreamEvent;
    // The request id is user-supplied. Build the envelope through
    // `serde_json` so any embedded `"` / `\` / control chars are
    // escaped — otherwise a malformed id corrupts every subsequent
    // line of the JSONL stream and the cli/serve loop dies with a
    // `JSON Parse error: Expected '}'`.
    if !ds4_stream_event_wireable(&ev) {
        // ToolCalls: buffered turn-wide. Malformed: terminalized by caller.
        return;
    }
    let attempt_id = active_attempt_id();
    let envelope = match ev {
        StreamEvent::Token(text) => serde_json::json!({
            "type": "token",
            "id": id,
            "text": text,
            "attempt_id": attempt_id,
        }),
        StreamEvent::Reasoning(text) => serde_json::json!({
            "type": "reasoning",
            "id": id,
            "text": text,
            "attempt_id": attempt_id,
        }),
        StreamEvent::ToolCalls(_) | StreamEvent::Malformed { .. } => return,
    };
    let _ = writeln!(stdout, "{}", envelope);
}

// helper emit_committed_event 8603..8630
pub fn emit_committed_event(
    stdout: &mut (impl std::io::Write + ?Sized),
    id: &str,
    tok_id: u32,
    pos: usize,
    t_ms: u64,
) {
    use std::sync::LazyLock;
    static ENABLED: LazyLock<bool> = LazyLock::new(|| {
        hipfire_config::developer_var("HIPFIRE_EMIT_TOKEN_IDS")
            .ok()
            .as_deref()
            == Some("1")
    });
    if !*ENABLED {
        return;
    }
    // Build through `serde_json::json!` for the same reason
    // `emit_error_with_id` does: `id` is user-supplied and a single `"`
    // or `\` in it would corrupt the line, breaking the client's JSONL
    // parser for every subsequent event on the same connection.
    let envelope = serde_json::json!({
        "type": "committed",
        "id": id,
        "tok_id": tok_id,
        "pos": pos,
        "t_ms": t_ms,
        "attempt_id": active_attempt_id(),
    });
    let _ = writeln!(stdout, "{}", envelope);
}

/// Emit one `prefill_progress` JSONL event after a prompt-prefill chunk.
///
/// `done`/`total` are prompt tokens this request prefills (a cache-hit prefix
/// is in neither). Writes nothing once `done >= total`, so single-chunk prompts
/// and the final chunk stay silent. Call it where the chunk loop already returned
/// control to the host (next to `check_abort`), with the same writer the
/// request's token events use. See [`hipfire_runtime::prefill_progress`].
pub fn emit_prefill_progress(
    stdout: &mut (impl std::io::Write + ?Sized),
    id: &str,
    attempt_id: Option<u64>,
    done: usize,
    total: usize,
) {
    hipfire_runtime::prefill_progress::emit_to(stdout, id, attempt_id, done, total);
}

/// Drain + free a DeltaNet checkpoint ring. `DeviceBuffer` has no `Drop`, so a
/// bare `Vec::clear()` orphans each snapshot's GPU buffers — the per-reset leak
/// that OOMs long-lived serves (hipMalloc-OOM after ~N independent requests).
/// Routes every drop through `DeltaNetSnapshot::free_gpu`.
pub fn free_checkpoints(
    cks: &mut Vec<(usize, speculative::DeltaNetSnapshot)>,
    gpu: &mut rdna_compute::Gpu,
) {
    for (_, snap) in cks.drain(..) {
        snap.free_gpu(gpu);
    }
}

/// Zero qwen3.5 (arch 5/6) recurrent DeltaNet + KV state IN PLACE for a fresh
/// turn. The state lives in the bundle (ModelState::Qwen35), NOT the always-None
/// direct fields m.dn_state/m.kv_cache — sourcing from the bundle (no hoist →
/// no double-free). Mirrors the per-LA-device memset for pp>1. No-op off qwen35.
///
/// Accumulates every `bind_thread` and HIP `memset` failure. Clears every
/// state family (`s_matrices`, `s_scales`, `conv_states`, `s_ef_residual` and
/// the persistent GDN carry) and the stream cursors on both multi-GPU and
/// single-GPU paths. Returns `Err` with the joined failures (still attempts
/// every surface — does not short-circuit).
pub fn reset_qwen35_recurrent(
    m: &mut LoadedModel,
    gpu: &mut rdna_compute::Gpu,
) -> Result<(), String> {
    let mut first_err: Option<String> = None;
    if m.pp > 1 {
        if let (Some(b), Some(gpus), Some(la)) = (
            m.state.as_mut().and_then(|s| {
                (s.as_mut() as &mut dyn Any).downcast_mut::<hipfire_arch_qwen35::Qwen35Bundle>()
            }),
            m.pp_gpus.as_mut(),
            m.pp_dn_la_to_device.as_ref(),
        ) {
            let dn = &b.dn_state;
            // Every family of `DeltaNetState::families`, each on its LA layer's
            // device. Multi-GPU currently leaves s_ef_residual and the carry
            // empty; those loops are no-ops then but keep single-GPU parity.
            const FAMILY_NAMES: [&str; 8] = [
                "s_matrices",
                "s_scales",
                "conv_states",
                "s_ef_residual",
                "carry tile_state",
                "carry tile_conv",
                "carry raw_qkv",
                "carry raw_ab",
            ];
            for (name, fam) in FAMILY_NAMES.iter().zip(dn.families()) {
                for (i, s) in fam.iter().enumerate() {
                    let g = &mut gpus.devices[la[i] as usize];
                    if let Err(e) = g.bind_thread() {
                        push_reset_err(&mut first_err, &format!("pp {name} bind_thread"), e);
                    }
                    if let Err(e) = g.hip.memset(&s.buf, 0, s.buf.size()) {
                        push_reset_err(&mut first_err, &format!("pp {name} memset"), e);
                    }
                }
            }
            b.dn_state.stream.reset_meta();
        }
    } else if let Some(b) = m.qwen35_mut() {
        // Owner reset: every family incl. the GDN carry, then the cursors.
        if let Err(e) = b.dn_state.reset(gpu) {
            push_reset_err(&mut first_err, "dn_state reset", e);
        }
    }
    if let Some(b) = m.qwen35_mut() {
        b.kv_cache.compact_offset = 0;
    }
    match first_err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Cold start that keeps the assistant-turn cache: the attested rollback
/// ([`production_fail_closed_rollback`], the one reset owner the daemon's
/// `reset` command uses, which clears the cache) with the cache moved out and
/// back. Entries are keyed by an assistant turn's content, not its position,
/// and map it to the exact tokens the model emitted, so they stay valid across
/// an ordinary cold start; dropping them would make the next turn's history
/// render diverge from the KV it has just written and every following turn
/// start cold. Used by the vision turn that cannot continue the resident
/// conversation and by the decide session's cold start.
pub fn cold_reset_keep_turn_cache(
    m: &mut LoadedModel,
    gpu: &mut rdna_compute::Gpu,
) -> RollbackEpilogue {
    let turns = std::mem::replace(
        &mut m.asst_turn_cache,
        hipfire_loader::AsstTurnCache::new_from_env(),
    );
    let epilogue = production_fail_closed_rollback(m, gpu, None, None);
    m.asst_turn_cache = turns;
    m.vl_image_fingerprints.clear();
    epilogue
}

/// Reset Qwen4's complete request owner (PLE epoch plus every recurrent/QSA/
/// hyper-connection buffer).  Unlike the legacy Qwen3.5 helper this delegates
/// to the bundle's fallible reset so PLE worker invalidation and GPU state
/// reset are attested together.  Non-Qwen4 models are a no-op.
pub fn reset_qwen4_recurrent(
    m: &mut LoadedModel,
    gpu: &mut rdna_compute::Gpu,
) -> Result<(), String> {
    if let Some(bundle) = m.qwen4_mut() {
        bundle.reset(gpu).map_err(|error| error.to_string())
    } else {
        Ok(())
    }
}

// helper deepseek4_reasoning_prefix 23525..23560
pub fn deepseek4_reasoning_prefix(mode: ThinkMode) -> &'static str {
    match mode {
        ThinkMode::High => DEEPSEEK4_REASONING_HIGH_PREFIX,
        ThinkMode::Max => DEEPSEEK4_REASONING_MAX_PREFIX,
        ThinkMode::NonThink | ThinkMode::Low => "",
    }
}

// helper build_deepseek4_dsml_prompt 23561..23820
pub fn build_deepseek4_dsml_prompt(
    tokenizer: &hipfire_runtime::tokenizer::Tokenizer,
    system_prompt: Option<&str>,
    tools: Option<&[serde_json::Value]>,
    messages_history: Option<&[hipfire_runtime::prompt_frame::Message]>,
    live_prompt: &str,
    think_mode: ThinkMode,
    deepseek4_eos_tok: u32,
    asst_turn_cache: &mut AsstTurnCache,
) -> Vec<u32> {
    // DeepSeek V4 non-thinking chat template (per HF encoding/README.md):
    //   <｜begin▁of▁sentence｜>{system?}<｜User｜>{msg}<｜Assistant｜></think>
    //
    // The `</think>` immediately after `<｜Assistant｜>` is REQUIRED in
    // non-thinking mode — it tells the model "skip the reasoning block,
    // go straight to the response." Without it the model is in
    // undefined-behavior territory. Raw prompts (no chat-template wrap)
    // also collapse to attractor garbage on this quantized instruct
    // model. Multi-turn / thinking-mode plumbing is a follow-up; this
    // emits a single non-thinking turn per /generate call.
    let lookup = |s: &str| -> Option<u32> {
        let ids = tokenizer.encode(s);
        if ids.len() == 1 {
            Some(ids[0])
        } else {
            None
        }
    };
    let bos_tok = lookup("<｜begin▁of▁sentence｜>");
    let user_tok = lookup("<｜User｜>");
    let asst_tok = lookup("<｜Assistant｜>");

    // Build the effective system message: optional user-supplied system
    // text + (if request has tools) the DSML "## Tools" preamble.
    //
    // HF reference render: the system role is rendered as `{content}`
    // (raw, no role prefix), then appended with `"\n\n" + render_tools`
    // when tools are present. For an empty system + tools this becomes
    // `"" + "\n\n" + tools_block` = `"\n\n" + tools_block` — the model
    // was trained to see two newlines BEFORE `## Tools` even with no
    // system content. Omitting them puts the model in off-distribution
    // territory; observed 2026-05-23 to drive the V4F MQ2-Lloyd
    // checkpoint into `<｜DSML｜tool_cin> / <｜DSML｜-cin>` attractor
    // loops on no-system + 4-tools requests. The leading `\n\n` is
    // load-bearing — do not drop.
    let tools_block: Option<String> = tools
        .filter(|t| !t.is_empty())
        .map(|t| deepseek4::dsml::tools_prompt_block(t));
    let effective_system: Option<String> = match (
        system_prompt.filter(|s| !s.is_empty()),
        tools_block.as_deref(),
    ) {
        (Some(sys), Some(tb)) => Some(format!("{sys}\n\n{tb}")),
        (Some(sys), None) => Some(sys.to_string()),
        (None, Some(tb)) => Some(format!("\n\n{tb}")),
        (None, None) => None,
    };

    let mut prompt_ids: Vec<u32> = Vec::new();
    if let Some(b) = bos_tok {
        prompt_ids.push(b);
    }
    let effort_prefix = deepseek4_reasoning_prefix(think_mode);
    if !effort_prefix.is_empty() {
        prompt_ids.extend(tokenizer.encode(effort_prefix));
    }
    if let Some(ref sys) = effective_system {
        prompt_ids.extend(tokenizer.encode(sys));
    }

    // Multi-turn history. Each prior message gets rendered as a turn:
    //   user → `<｜User｜>{content}{tool_results?}`
    //   assistant → `<｜Assistant｜>{content_or_dsml}<｜end▁of▁sentence｜>`
    // Tool result messages (role=tool) attach to the previous user turn
    // wrapped in `<tool_result>…</tool_result>` per HF encoding/README.md.
    // The CURRENT user prompt is appended last (outside this loop).
    if let Some(history) = messages_history {
        // Skip the leading system message (if any) — already handled.
        // Skip the trailing user prompt — we add it explicitly after, BUT only
        // when a non-empty `live_prompt` actually carries it. The OpenAI
        // messages API (no separate `prompt` field) puts the live user turn as
        // the LAST history message with `live_prompt == ""`; trimming it then
        // drops the user's question entirely (model greets instead of answering
        // — observed on ds4 EP tp4). So only trim when live_prompt is non-empty.
        use hipfire_runtime::prompt_frame::Role;
        let trim_end = if !live_prompt.is_empty()
            && matches!(history.last().map(|m| m.role), Some(Role::User))
        {
            1
        } else {
            0
        };
        let end = history.len().saturating_sub(trim_end);
        // Track whether the previous emission was already a tool_result
        // wrapped in a user turn — when YES, the next consecutive tool
        // message MUST NOT open a new `<｜User｜>` marker; instead it
        // stacks its `<tool_result>` body into the existing user turn.
        // Matches the reference imatrix dataset renderer in
        // `gguf-tools/imatrix/dataset/build_ds4_imatrix_dataset.py:196-201`
        // — OpenAI's parallel-tool-call flow produces consecutive tool
        // messages (one per parallel call), and a fresh `<｜User｜>`
        // between them isn't what V4F was trained on.
        let mut pending_tool_result = false;
        for msg in &history[..end] {
            match msg.role {
                Role::System => {
                    // Already handled via effective_system; skip.
                }
                Role::User => {
                    if let Some(u) = user_tok {
                        prompt_ids.push(u);
                    }
                    prompt_ids.extend(tokenizer.encode(&msg.content));
                    pending_tool_result = false;
                }
                Role::Tool => {
                    // Wrap as `<tool_result>{escaped}</tool_result>`. Open
                    // a new user turn ONLY if the prior message wasn't
                    // already a tool_result.
                    if !pending_tool_result {
                        if let Some(u) = user_tok {
                            prompt_ids.push(u);
                        }
                    }
                    prompt_ids.extend(
                        tokenizer.encode(&deepseek4::dsml::render_tool_result(&msg.content)),
                    );
                    pending_tool_result = true;
                }
                Role::Assistant => {
                    // Daemon-emitted surround tokens that bracket every
                    // assistant turn in V4F format:
                    //   <｜Assistant｜>{</think> when not in think-replay}
                    //     {turn body — content + tool_calls}
                    //   <｜end▁of▁sentence｜>
                    //
                    // The cache stores ONLY the inner turn body (the
                    // tokens the model itself emitted during decode).
                    // The surround tokens are deterministic functions
                    // of `msg.content` and `think_mode` and must be
                    // emitted IDENTICALLY on both hit and miss paths so
                    // the prompt-cache LCP can extend through every
                    // prior assistant turn.
                    if let Some(a) = asst_tok {
                        prompt_ids.push(a);
                    }
                    let starts_with_think_tag =
                        msg.content.starts_with("<think>") || msg.content.starts_with("</think>");
                    if !starts_with_think_tag {
                        prompt_ids.extend(tokenizer.encode("</think>"));
                    }

                    // Prefix-cache fast path: if we previously emitted
                    // this exact assistant turn, replay the model's
                    // verbatim token sequence instead of re-rendering
                    // via DSML + BPE encode (which is not bijective —
                    // multi-char DSML special tokens picked greedily
                    // during decode can come back out of
                    // `tokenizer.encode(render(...))` as a longer
                    // sequence with different boundaries, capping the
                    // LCP at the assistant-turn boundary).
                    // Match store-side stripping (see qwen35 path comment).
                    let stripped = strip_think_for_fingerprint(&msg.content);
                    let normalized =
                        hipfire_runtime::tokenizer::maybe_normalize_prompt(&stripped).into_owned();
                    let fp = asst_turn_fingerprint(&normalized, &msg.tool_calls);
                    if hipfire_config::developer_var("HIPFIRE_DEEPSEEK4_CACHE_TRACE")
                        .ok()
                        .as_deref()
                        == Some("1")
                    {
                        eprintln!(
                            "[asst-cache lookup] fp={:#018x} content.len={}/stripped.len={} tool_calls={} hit={}",
                            fp, msg.content.len(), normalized.len(),
                            msg.tool_calls.len(),
                            asst_turn_cache.contains_key(&fp),
                        );
                    }
                    // DSML builds a flat token stream; project the content slot out of the
                    // per-channel cache value (DeepSeek turns are content-only).
                    if let Some(cached) = asst_turn_cache.get(&fp).and_then(|t| t.content.as_ref())
                    {
                        prompt_ids.extend_from_slice(&cached.token_ids);
                    } else {
                        // Cache miss — render the turn the long way.
                        if !msg.content.is_empty() && msg.content != "null" {
                            prompt_ids.extend(tokenizer.encode(&msg.content));
                        }
                        if !msg.tool_calls.is_empty() {
                            let dsml_calls: Vec<hipfire_arch_deepseek4::dsml::ToolCall> = msg
                                .tool_calls
                                .iter()
                                .map(|c| hipfire_arch_deepseek4::dsml::ToolCall {
                                    name: c.name.clone(),
                                    arguments: c.arguments.clone(),
                                })
                                .collect();
                            let dsml = hipfire_arch_deepseek4::dsml::render_assistant_tool_calls(
                                &dsml_calls,
                            );
                            prompt_ids.extend(tokenizer.encode(&dsml));
                        }
                    }

                    // If the replayed turn body opened a `<think>` block but
                    // the model premature-stopped without closing it (EOS inside
                    // the think, no tool call), close it here with a `</think>`.
                    // Otherwise the dangling `<think>…<EOS>` drifts the next turn
                    // (more premature stops, a leaked `</think>`). This is a
                    // deterministic surround token — a pure function of
                    // msg.content, NOT part of the cached turn body or the
                    // asst_turn_fingerprint (which strips think anyway) — so it
                    // is emitted identically on hit and miss paths and the
                    // prefix-cache LCP + asst_turn_cache stay effective.
                    if msg.tool_calls.is_empty()
                        && msg.content.starts_with("<think>")
                        && !msg.content.contains("</think>")
                    {
                        prompt_ids.extend(tokenizer.encode("</think>"));
                    }

                    // Close the assistant turn with the EOS marker so
                    // the next turn starts cleanly.
                    prompt_ids.push(deepseek4_eos_tok);
                    pending_tool_result = false;
                }
            }
        }
    }

    // Append the live user turn ONLY when `prompt` carries one. When the
    // serve has handed us a structured `messages` history that already
    // ends in a tool result (mid-conversation, model is meant to continue
    // generating the next assistant turn) it sends `prompt=""` — in that
    // case we MUST NOT emit an empty `<｜User｜><｜Assistant｜>` wrapper,
    // because the empty-user turn is off-distribution and the V4F MQ2-
    // Lloyd checkpoint drifts into invented paths / repeated wrong tool
    // calls when fed one.
    if !live_prompt.is_empty() {
        if let Some(u) = user_tok {
            prompt_ids.push(u);
        }
        prompt_ids.extend(tokenizer.encode(live_prompt));
    }
    if let Some(a) = asst_tok {
        prompt_ids.push(a);
    }
    // Thinking-mode signal token immediately after `<｜Assistant｜>`:
    //   NonThink → `</think>`   (skip reasoning, respond directly)
    //   Low|High|Max → `<think>` (open a reasoning block)
    match think_mode {
        ThinkMode::NonThink => prompt_ids.extend(tokenizer.encode("</think>")),
        ThinkMode::Low | ThinkMode::High | ThinkMode::Max => {
            prompt_ids.extend(tokenizer.encode("<think>"));
        }
    }

    prompt_ids
}

// helper DEEPSEEK4_REASONING_HIGH_PREFIX 23514..23518
pub const DEEPSEEK4_REASONING_HIGH_PREFIX: &str = concat!(
    "Reasoning Effort: Absolute maximum with no shortcuts permitted.\n",
    "You MUST be very thorough in your thinking and comprehensively decompose the problem to resolve the root cause, rigorously stress-testing your logic against all potential paths, edge cases, and adversarial scenarios.\n",
    "Explicitly write out your entire deliberation process, documenting every intermediate step, considered alternative, and rejected hypothesis to ensure absolutely no assumption is left unchecked.\n\n",
);

// helper DEEPSEEK4_REASONING_MAX_PREFIX 23519..23524
pub const DEEPSEEK4_REASONING_MAX_PREFIX: &str = concat!(
    "Reasoning Effort: Beyond maximum — exhaustive, relentless, and uncompromising.\n",
    "You MUST reason with the utmost depth and rigor, leaving absolutely nothing to chance: exhaustively decompose the problem into its most fundamental components, trace every causal chain to its root, and resolve the underlying cause rather than any surface symptom.\n",
    "Do not stop reasoning until you have independently verified the solution from multiple angles and are certain that no assumption remains unchecked and no error remains undiscovered.\n\n",
);

/// The rollback epilogue of a decode state whose health is `Quarantined`
/// (`None` for every other health). The device may still be running work on
/// the state's owners, so the epilogue attests nothing: `rolled_back` is false
/// and the caller issues no HIP call.
pub fn quarantined_rollback_epilogue(
    health: hipfire_arch_inkling2::gpu::DecodeHealth,
) -> Option<RollbackEpilogue> {
    (health == hipfire_arch_inkling2::gpu::DecodeHealth::Quarantined).then(|| RollbackEpilogue {
        rolled_back: false,
        context: Some(
            "inkling2 decode state quarantined (retirement unproven): rollback not attempted, reload required"
                .into(),
        ),
    })
}

// helper fail_closed_reset_target_and_spec 6656..6759
pub fn fail_closed_reset_target_and_spec(
    m: &mut LoadedModel,
    gpu: &mut rdna_compute::Gpu,
    slot: Option<&mut dyn SpecTarget>,
    spec: Option<&mut dyn Speculator>,
) -> RollbackEpilogue {
    let mut first_err: Option<String> = None;
    // Host-only: the semantic cache is cleared whatever the device state is.
    m.asst_turn_cache.clear();
    // A quarantined Inkling decode state (retirement unproven) takes no HIP
    // call at all: no graph invalidation, no device sync, no reset.
    if let Some(ep) = m
        .inkling2()
        .and_then(|b| quarantined_rollback_epilogue(b.decode_health()))
    {
        return ep;
    }
    if let Some(slot) = slot {
        // Live SpecTarget path: arch hook owns KV/recurrent/compact (and
        // deepseek4's zero_decode_caches). Graph teardown is always daemon-side.
        if let Err(e) = slot.reset_recurrent(gpu) {
            push_reset_err(&mut first_err, "reset_recurrent", e);
        }
    } else {
        // Post-guard / AR paths: reset via the bundle still on `m`.
        if let Err(e) = reset_qwen4_recurrent(m, gpu) {
            push_reset_err(&mut first_err, "reset_qwen4_recurrent", e);
        }
        if let Err(e) = reset_qwen35_recurrent(m, gpu) {
            push_reset_err(&mut first_err, "reset_qwen35_recurrent", e);
        }
        // Authoritative cold reset also drops every conversation the VMM
        // batch route kept for prefix reuse.
        crate::vmm_conv::clear(&mut m.state, gpu);
        if let Some(b) = m.llama_mut() {
            b.kv.compact_offset = 0;
        }
        if let Some(b) = m.dots_ocr_mut() {
            b.state.reset();
        }
        if let Some(b) = m.qwen2_mut() {
            b.state.reset();
        }
        if let Some(b) = m.deepseek4_mut() {
            // Mirror generate_deepseek4 cache-miss teardown: cursor reset alone
            // leaves position-indexed SWA/full/compressed/indexer residue.
            b.state.reset();
            b.state.zero_decode_caches(gpu);
        }
        if let Some(b) = m.lfm2moe_mut() {
            if let Err(e) = b.state.reset(gpu) {
                push_reset_err(&mut first_err, "lfm2moe.reset", e);
            }
        }
        if let Some(b) = m.lfm3_mut() {
            // Zeroes the conv history and rewinds the token cursor, so a
            // cancel never leaves a half-prefilled turn behind (the LFM3
            // routes also cold-rebuild from position 0 on the next turn).
            if let Err(e) = b.state.reset(gpu) {
                push_reset_err(&mut first_err, "lfm3.reset", e);
            }
        }
        if let Some(b) = m.minimax_mut() {
            b.state.reset();
        }
        if let Some(b) = m.cohere2moe_mut() {
            if let Err(e) = b.state.reset(gpu) {
                push_reset_err(&mut first_err, "cohere2moe.reset", e);
            }
        }
        if let Some(b) = m.raon_mut() {
            // Zeroes RDA recurrent state + conv history and rewinds the MLA
            // latent cursor: a failed/aborted turn never leaves future-state
            // behind a truncated cache (PLAN 3.5).
            if let Err(e) = b.reset(gpu) {
                push_reset_err(&mut first_err, "raon.reset", e);
            }
        }
        if let Some(bundle) = m.gemma4_mut() {
            // Gemma4State::reset is cursor-only (n_tokens = 0); the
            // captured decode hipGraph stays valid across resets (position
            // is re-staged via pos_host on every replay and attention
            // geometry is sized for max_seq).
            bundle.state.reset();
        }
        if let Some(bundle) = m.muse_glimmer_mut() {
            bundle.reset_session_state();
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
        if let Some(b) = m.qwen35_mut() {
            if let Some(bs) = b.qwen35_decode_batch.as_mut() {
                if let Err(e) = bs.reset(gpu) {
                    push_reset_err(&mut first_err, "qwen35_decode_batch.reset", e);
                }
            }
        }
    }
    // Always free host checkpoint rings. When a Speculator is present its own
    // ring is freed by `reset` below; these are AR/vestigial rings on `m`.
    free_checkpoints(&mut m.prefill_checkpoints, gpu);
    free_checkpoints(&mut m.dflash_checkpoints, gpu);

    if let Some(spec) = spec {
        if let Err(e) = spec.reset(gpu) {
            push_reset_err(&mut first_err, "spec.reset", e);
        }
    } else if let Some(s) = m.speculator.as_mut() {
        if let Err(e) = s.reset(gpu) {
            push_reset_err(&mut first_err, "spec.reset", e);
        }
    }

    fail_closed_invalidate_graphs_and_replay(gpu);
    // Always attempt sync after resets; preserve aggregate reset failure.
    let prior = match first_err {
        Some(e) => Err(e),
        None => Ok(()),
    };
    let epilogue = fail_closed_epilogue_after_sync(prior, fail_closed_device_sync(gpu));
    if epilogue.rolled_back {
        gpu.replay.begin_replay_observation_window();
    }
    epilogue
}

// helper push_reset_err 6645..6655
pub fn push_reset_err(acc: &mut Option<String>, label: &str, err: impl std::fmt::Display) {
    let msg = format!("{label}: {err}");
    match acc {
        None => *acc = Some(msg),
        Some(prev) => {
            prev.push_str("; ");
            prev.push_str(&msg);
        }
    }
}

/// Drop captured HIP graphs and mark the request-local replay observation
/// window failed so a fail-closed turn cannot retain stale graph/replay state.
///
/// Infallible-by-contract (destroys host-side graph handles + sets a flag).
pub fn fail_closed_invalidate_graphs_and_replay(gpu: &mut rdna_compute::Gpu) {
    gpu.invalidate_graph_state();
    gpu.replay.invalidate_replay_observation_window();
}

// helper fail_closed_device_sync 6572..6584
pub fn fail_closed_device_sync(gpu: &mut rdna_compute::Gpu) -> RollbackEpilogue {
    match gpu.hip.device_synchronize() {
        Ok(()) => RollbackEpilogue {
            rolled_back: true,
            context: None,
        },
        Err(e) => RollbackEpilogue {
            rolled_back: false,
            context: Some(format!("device_synchronize failed: {e}")),
        },
    }
}

/// Merge a prior reset-step error with a device_synchronize result.
/// Sync is always attempted; attestation requires both prior Ok and sync Ok.
pub fn fail_closed_epilogue_after_sync(
    prior: Result<(), String>,
    sync: RollbackEpilogue,
) -> RollbackEpilogue {
    match (prior, sync.rolled_back, sync.context) {
        (Ok(()), true, _) => RollbackEpilogue {
            rolled_back: true,
            context: None,
        },
        (Ok(()), false, ctx) => RollbackEpilogue {
            rolled_back: false,
            context: ctx,
        },
        (Err(e), true, _) => RollbackEpilogue {
            rolled_back: false,
            context: Some(e),
        },
        (Err(e), false, Some(s)) => RollbackEpilogue {
            rolled_back: false,
            context: Some(format!("{e}; {s}")),
        },
        (Err(e), false, None) => RollbackEpilogue {
            rolled_back: false,
            context: Some(e),
        },
    }
}

/// Model-independent emitter recipe a `generate_spec` wrapper supplies so the
/// arch's carrier can build the matching [`SpecEmit`] *after* `generate_spec` has
/// acquired the slot (the emitter needs `slot.eos_token()` and the tokenizer,
/// both derived from `m` *inside* `generate_spec`). Every field is neutral —
/// tool definitions are the request's raw JSON, which each arch's emitter parses
/// into its own grammar schema; `generate_spec` builds a `SpecEmitCtx` from this
/// + the slot's eos + the tokenizer and calls `carrier.make_spec_emitter`.
pub struct SpecEmitRequest {
    pub im_end: Option<u32>,
    /// Raw tool definitions (OpenAI-shape JSON); `None` ⇒ no tool-call parser.
    pub tools: Option<Vec<serde_json::Value>>,
    /// Constrained tool grammar. False on XML-native Qwen3.5/3.8 (parser still
    /// runs when `tools` is `Some`).
    pub enable_grammar: bool,
    pub stop: Vec<String>,
    /// vLLM-compatible `min_tokens` (0 ⇒ none); see `SpecEmitCtx::min_tokens`.
    pub min_tokens: usize,
    pub max_think: usize,
    pub assistant_prefix: hipfire_runtime::prompt_frame::AssistantPrefix,
    /// Reasoning-effort level (consumed by the ds4 emitter; ignored by ChatML).
    pub think_mode: ThinkMode,
    /// Pre-decoded vocab for arches whose grammar masks per-token (ds4). The
    /// wrapper builds/caches the Arc so this struct carries no `LoadedModel` ref.
    pub decoded_vocab: Option<std::sync::Arc<Vec<String>>>,
    /// `Some(k)`: each emitted token event carries `logprob` and `k`
    /// `top_logprobs` from the row `Speculator::token_logits` kept for it.
    pub logprobs_top_k: Option<usize>,
}

/// Summary returned by `generate_spec` to its arch wrapper, which writes the
/// arch-specific `done` envelope and (qwen35/deepseek4) the asst-turn cache
/// store from it. `None` is returned on the abort/error early-exits, which
/// already wrote their own `done`/`error`; the wrapper then does nothing.
pub struct SpecRun {
    pub generated: usize,
    pub spec_cycles: usize,
    pub spec_accepted: usize,
    /// Context position of the request's first spec → AR retirement (the
    /// count line or the driver-owned floor); `None` while it never retired.
    pub spec_retired_at: Option<usize>,
    /// Every AR token the request decoded (not counted in `spec_cycles`).
    pub ar_steps: usize,
    /// The driver-owned floor's `done` object (`FloorControl::Driver`
    /// speculators only).
    pub floor: Option<serde_json::Value>,
    /// Full committed stream (from the emitter) for the wrapper's cache store.
    /// Empty for emitters that don't track it. Deepseek4 and qwen35 both expose
    /// streamed tokens for asst-turn cache replay on safe terminals.
    pub streamed_tokens: Vec<u32>,
    /// Newly-prefilled token count (the suffix actually fed through the model).
    pub prefill_tokens_len: usize,
    /// The terminal flush summary (tool-call count drives the wrapper's
    /// `finish_reason`; events were already rendered inside `generate_spec`).
    pub finish: FinishSummary,
    /// Emitter reported a grammar violation (wrapper may suppress cache/calls).
    pub grammar_violated: bool,
    /// Emitter semantic stop (Eos / StopSequence / ThinkCap) observed during
    /// begin, normal observe, or forced observe. Independent of
    /// `finish.decoded_eot` — wrappers OR both so stop-at-max_tokens wins over
    /// length. GrammarViolation is fail-closed, not carried here.
    pub semantic_stop: Option<StopReason>,
    /// The mid-loop `position + block_size >= ctx_capacity` break fired: the
    /// draft cannot host another full block. Wrappers OR this into the
    /// length-cap decision so the turn reports `finish_reason=length` with
    /// no cache store instead of a natural `stop`.
    pub ctx_exhausted: bool,
    /// Truthful rollback attestation when this turn ended fail-closed
    /// (grammar / open-think / malformed). `None` on safe Done paths.
    pub fail_closed_rollback: Option<RollbackEpilogue>,
    pub prefill_s: f64,
    pub total_s: f64,
    pub decode_s: f64,
}

/// Fire one-shot after-prefill fault on qwen AR (host LoadedModel path).
/// Returns true when the fault was taken (caller must return immediately).
///
/// Spec is reset via `crate::common::production_fail_closed_rollback(..., None)` which
/// reborrows `m.speculator` internally — do not pass both `m` and a
/// split `m.speculator` borrow.
#[cfg(feature = "serve-fault-inject")]
use crate::ar::take_fault_after_prefill;

#[cfg(feature = "serve-fault-inject")]
pub fn maybe_inject_fault_after_prefill_ar(
    m: &mut LoadedModel,
    gpu: &mut rdna_compute::Gpu,
    stdout: &mut impl std::io::Write,
    id: &str,
) -> bool {
    if !take_fault_after_prefill() {
        return false;
    }
    // Only qwen35 AR/DFlash are fault-inject eligible.
    if !matches!(m.arch_id, 5 | 6) {
        return false;
    }
    let ep = crate::common::production_fail_closed_rollback(m, gpu, None, None);
    crate::common::emit_fail_closed_error(
        stdout,
        Some(id),
        "injected fault after prefill",
        "gpu",
        true,
        &ep,
    );
    true
}

/// Fire one-shot after-prefill fault on qwen DFlash (live slot/spec path).
///
/// Takes host counters/rings as disjoint reborrows so the RAII target guard's
/// `&mut m.state` (via `slot`) and `m.speculator` (via `spec`) stay live —
/// same pattern as [`crate::common::production_fail_closed_rollback_live`].
/// Returns true when the fault was taken (caller must return immediately).
#[cfg(feature = "serve-fault-inject")]
pub fn maybe_inject_fault_after_prefill_dflash(
    arch_id: u32,
    seq_pos: &mut usize,
    conversation_tokens: &mut Vec<u32>,
    prefill_checkpoints: &mut Vec<(usize, speculative::DeltaNetSnapshot)>,
    dflash_checkpoints: &mut Vec<(usize, speculative::DeltaNetSnapshot)>,
    asst_turn_cache: &mut hipfire_loader::AsstTurnCache,
    gpu: &mut rdna_compute::Gpu,
    stdout: &mut impl std::io::Write,
    id: &str,
    slot: &mut dyn SpecTarget,
    spec: &mut dyn Speculator,
) -> bool {
    if !take_fault_after_prefill() {
        return false;
    }
    if !matches!(arch_id, 5 | 6) {
        return false;
    }
    let ep = crate::common::production_fail_closed_rollback_live(
        seq_pos,
        conversation_tokens,
        prefill_checkpoints,
        dflash_checkpoints,
        asst_turn_cache,
        gpu,
        slot,
        spec,
    );
    crate::common::emit_fail_closed_error(
        stdout,
        Some(id),
        "injected fault after prefill",
        "gpu",
        true,
        &ep,
    );
    true
}

/// Fire one-shot after-first-decode fault on qwen DFlash (live slot/spec path).
///
/// Sits with the prefill seam above, not after the first `spec.step`: the
/// prefill already ran the first target decode (KV/recurrent/drafter advanced,
/// `first_token` sampled), and the emitter's `begin` below makes that token
/// wire-visible — firing later would leak a `token` before the fail-closed
/// terminal the AR loop attests at `ar.rs:4249`. Consumes the same
/// `test_fault_after_first_decode` arm (`take_generation_fault_after_first_decode`,
/// armed by `RequestFaultGuard`; no new mechanism, no new wire field) and
/// produces the same single correlated `error` terminal. Returns true when
/// the fault was taken (caller must return immediately).
#[cfg(feature = "serve-fault-inject")]
pub fn maybe_inject_fault_after_first_decode_dflash(
    arch_id: u32,
    seq_pos: &mut usize,
    conversation_tokens: &mut Vec<u32>,
    prefill_checkpoints: &mut Vec<(usize, speculative::DeltaNetSnapshot)>,
    dflash_checkpoints: &mut Vec<(usize, speculative::DeltaNetSnapshot)>,
    asst_turn_cache: &mut hipfire_loader::AsstTurnCache,
    gpu: &mut rdna_compute::Gpu,
    stdout: &mut impl std::io::Write,
    id: &str,
    slot: &mut dyn SpecTarget,
    spec: &mut dyn Speculator,
) -> bool {
    if !take_generation_fault_after_first_decode() {
        return false;
    }
    if !matches!(arch_id, 5 | 6) {
        return false;
    }
    let ep = crate::common::production_fail_closed_rollback_live(
        seq_pos,
        conversation_tokens,
        prefill_checkpoints,
        dflash_checkpoints,
        asst_turn_cache,
        gpu,
        slot,
        spec,
    );
    crate::common::emit_fail_closed_error(
        stdout,
        Some(id),
        "injected fault after first decode",
        "gpu",
        true,
        &ep,
    );
    true
}

// ── G4.10 generation-fault hooks (test-only) ──

// Test-only fault points for the dense/AR generation loops.
//
// Always compiled (unlike the `serve-fault-inject` wire hook) so ignored GPU
// tests can arm faults without feature flags. Production never arms these;
// an unarmed `take_*` is one thread-local load with no behavior change.
// Both points are one-shot: taking an armed fault disarms it.
std::thread_local! {
    static GENERATION_FAULT_AFTER_PREFILL: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
    static GENERATION_FAULT_AFTER_FIRST_DECODE: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

// Test-only fault points for the vision (Qwen35-VL / dots.ocr) generation
// paths (G4.8 lifecycle evidence). Same contract as the dense points above:
// always compiled, never armed in production, one thread-local load when
// unarmed. Unlike the dense points these carry a *site* ("prefill",
// "decode", "argmax", "spec") because the vision matrix injects at several
// seams. Unlike the one-shot dense points these are STICKY: several
// generate entries share prefill helpers, so a consuming read at one entry
// would hide the site from the loop that owns it (dots.ocr's spec loop).
// The test clears them with `arm_*(None)` after each turn, exactly as it
// used to unset the env. Previously these were `HIPFIRE_*_FAULT`
// env reads, which violated the config-owned rule and could not be observed
// through the process snapshot once the test toggled them mid-run.
std::thread_local! {
    static VISION_FAULT: std::cell::RefCell<Option<&'static str>> =
        const { std::cell::RefCell::new(None) };
    static DOTS_FAULT: std::cell::RefCell<Option<&'static str>> =
        const { std::cell::RefCell::new(None) };
}

/// Arm (or clear with `None`) the Qwen35-VL fault at `site`.
#[doc(hidden)]
pub fn arm_vision_fault(site: Option<&'static str>) {
    VISION_FAULT.with(|c| *c.borrow_mut() = site);
}

/// Read the armed Qwen35-VL fault site without disarming it.
#[doc(hidden)]
pub fn peek_vision_fault() -> Option<&'static str> {
    VISION_FAULT.with(|c| *c.borrow())
}

/// Arm (or clear with `None`) the dots.ocr fault at `site`.
#[doc(hidden)]
pub fn arm_dots_fault(site: Option<&'static str>) {
    DOTS_FAULT.with(|c| *c.borrow_mut() = site);
}

/// Read the armed dots.ocr fault site without disarming it.
#[doc(hidden)]
pub fn peek_dots_fault() -> Option<&'static str> {
    DOTS_FAULT.with(|c| *c.borrow())
}

/// Arm (or disarm) the after-prefill fault.
#[doc(hidden)]
pub fn arm_generation_fault_after_prefill(armed: bool) {
    GENERATION_FAULT_AFTER_PREFILL.with(|c| c.set(armed));
}

/// Take the armed after-prefill fault, disarming it.
#[doc(hidden)]
pub fn take_generation_fault_after_prefill() -> bool {
    GENERATION_FAULT_AFTER_PREFILL.with(|c| c.replace(false))
}

/// Arm (or disarm) the after-first-decode fault.
#[doc(hidden)]
pub fn arm_generation_fault_after_first_decode(armed: bool) {
    GENERATION_FAULT_AFTER_FIRST_DECODE.with(|c| c.set(armed));
}

/// Take the armed after-first-decode fault, disarming it.
#[doc(hidden)]
pub fn take_generation_fault_after_first_decode() -> bool {
    GENERATION_FAULT_AFTER_FIRST_DECODE.with(|c| c.replace(false))
}

/// Arm the generation fault hooks from a daemon `generate` request carrying
/// `test_fault_after_prefill` / `test_fault_after_first_decode` booleans. Missing or non-boolean fields disarm.
/// Test-only wiring; the hooks are default-off and one-shot.
#[doc(hidden)]
pub fn arm_generation_faults_from_request(msg: &serde_json::Value) {
    let flag = |k: &str| msg.get(k).and_then(|v| v.as_bool()).unwrap_or(false);
    arm_generation_fault_after_prefill(flag("test_fault_after_prefill"));
    arm_generation_fault_after_first_decode(flag("test_fault_after_first_decode"));
    #[cfg(feature = "serve-fault-inject")]
    hipfire_dispatch::pipeline::sealed_moe::arm_fault_after_expert_mutation(flag(
        "test_fault_after_expert_mutation",
    ));
}

/// Disarm every generation fault hook on this thread.
#[doc(hidden)]
pub fn disarm_generation_faults() {
    arm_generation_fault_after_prefill(false);
    arm_generation_fault_after_first_decode(false);
    #[cfg(feature = "serve-fault-inject")]
    hipfire_dispatch::pipeline::sealed_moe::arm_fault_after_expert_mutation(false);
}

/// Test-only per-request fault arming for the daemon (`serve-fault-inject`):
/// arms the AR after-prefill hook and the generation hooks from the request's
/// `test_fault_*` booleans, and disarms all of them on drop so an unconsumed
/// arm cannot leak into the next request on this thread.
#[cfg(feature = "serve-fault-inject")]
#[doc(hidden)]
pub struct RequestFaultGuard;
#[cfg(feature = "serve-fault-inject")]
impl RequestFaultGuard {
    pub fn arm_from_request(msg: &serde_json::Value) -> Self {
        let want = msg
            .get("test_fault_after_prefill")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        crate::ar::arm_fault_after_prefill(want);
        arm_generation_faults_from_request(msg);
        Self
    }
}
#[cfg(feature = "serve-fault-inject")]
impl Drop for RequestFaultGuard {
    fn drop(&mut self) {
        crate::ar::arm_fault_after_prefill(false);
        disarm_generation_faults();
    }
}

/// Test-only: pool allocations to let through before the buffer pool's injected
/// out-of-memory fires, from a `generate` request's `test_fault_pool_oom_after`
/// (`rdna_compute::Gpu::inject_pool_oom`). `None` when the field is absent or not
/// a non-negative integer, so an unarmed request disarms.
#[cfg(feature = "serve-fault-inject")]
#[doc(hidden)]
pub fn pool_oom_after_from_request(msg: &serde_json::Value) -> Option<u32> {
    msg.get("test_fault_pool_oom_after")
        .and_then(|v| v.as_u64())
        .map(|n| u32::try_from(n).unwrap_or(u32::MAX))
}

// ── test-support helpers, moved with the daemon test modules ──

/// Pure attestation combiner for unit tests / failure injection: every required
/// reset class must succeed AND sync must succeed for `rolled_back=true`.
/// Sync is modeled as always attempted (callers pass its outcome regardless).
#[allow(dead_code)]
pub fn attest_rollback_steps(
    steps: &[(&str, Result<(), String>)],
    sync: Result<(), String>,
) -> crate::common::RollbackEpilogue {
    let mut errs: Vec<String> = Vec::new();
    for (name, r) in steps {
        if let Err(e) = r {
            errs.push(format!("{name}: {e}"));
        }
    }
    if let Err(e) = sync {
        errs.push(format!("device_synchronize failed: {e}"));
    }
    if errs.is_empty() {
        crate::common::RollbackEpilogue {
            rolled_back: true,
            context: None,
        }
    } else {
        crate::common::RollbackEpilogue {
            rolled_back: false,
            context: Some(errs.join("; ")),
        }
    }
}

/// Write one Qwen DFlash Done terminal via the production envelope builder.
pub fn emit_qwen_dflash_done_terminal(
    stdout: &mut impl std::io::Write,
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
) {
    let done_env = crate::qwen::qwen_dflash_done_value(
        id,
        generated,
        tok_s,
        prefill_tokens,
        prefill_ms,
        prefill_tok_s,
        decode_tok_s,
        decode_ms,
        ttft_ms,
        tau,
        cycles,
        cached_tokens,
        finish_reason,
        active_attempt_id(),
    );
    let _ = writeln!(stdout, "{}", done_env);
    let _ = stdout.flush();
}

/// Whether a crate::common::SpecRun None early-exit may enter the wrapper epilogue.
/// Production contract: None already wrote error/aborted; epilogue is skipped.
pub fn qwen_dflash_epilogue_after_spec_run(run_present: bool) -> bool {
    run_present
}

/// Pure speculative-route terminal decision after `Deepseek4Emit::finish`.
/// Returns `Some(action)` when the emitter reported malformed protocol.
pub fn ds4_spec_finish_route(
    finish_reason: &str,
    tool_calls: usize,
) -> Option<crate::common::Ds4MalformedTerminalAction> {
    if finish_reason == "malformed_protocol" {
        debug_assert_eq!(
            tool_calls, 0,
            "spec malformed must report tool_calls=0 (buffered calls discarded)"
        );
        Some(crate::common::ds4_malformed_terminal_action(
            "unclosed DSML tool_calls block at end of output",
        ))
    } else {
        None
    }
}

/// Apply [`crate::common::ds4_malformed_terminal_action`] to the active attempt writer.
/// Returns after writing the error envelope (caller must `return` from generate).
pub fn emit_ds4_malformed_terminal(stdout: &mut impl std::io::Write, id: &str, detail: &str) {
    let action = crate::common::ds4_malformed_terminal_action(detail);
    debug_assert!(!action.emit_done);
    debug_assert!(!action.store_cache);
    debug_assert!(!action.expose_tool_calls);
    debug_assert!(!action.retryable);
    crate::dense::emit_active_attempt_error(
        stdout,
        Some(id),
        &action.message,
        action.class,
        action.retryable,
        action.rolled_back,
    );
    let _ = stdout.flush();
}

/// The OpenAI logprobs that a request asks for: `Some(k)` candidates for each
/// token when `logprobs` is true and `top_logprobs` is 1 or more. The gateway
/// checks the range (0..=20, requires `logprobs: true`) and rejects an invalid
/// request rather than clamps it. The daemon singleton dispatch and the engine
/// serve spec-decline check use this rule. The lane admission gates
/// (`lane_request_shape_ok`, `qwen4_lane_request_supported`) and the VMM slot
/// parser (`slots.rs`) keep their own rules.
pub fn logprobs_top_k(msg: &serde_json::Value) -> Option<usize> {
    msg.get("logprobs")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false)
        .then(|| {
            msg.get("top_logprobs")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0) as usize
        })
        .filter(|k| *k > 0)
}

/// Build the `logprob` / `top_logprobs` fields for one token event.
///
/// Returns `None` when logprobs were not requested, so a caller can attach
/// nothing rather than attach nulls. The gateway omits the whole `logprobs`
/// object when no token carried one, and a null here would defeat that.
///
/// Cheap on the paths that call it: `logits` is already a host slice at sampling
/// time — `hipfire_arch_deepseek4::sampling::sample_token` takes `&[f32]` — so
/// this adds a log-sum-exp pass and a bounded top-K selection with no
/// device-to-host copy. Do not call it from a path that would have to download
/// logits for the purpose; a prior optimisation removed exactly that round-trip
/// from the decode loop.
///
/// `bytes` is emitted per OpenAI's schema so a client can reconstruct tokens that
/// are not valid UTF-8 on their own — a multi-byte character split across two
/// tokens renders as replacement characters in `token` but is exact in `bytes`.
pub fn token_logprob_fields(
    logits: &[f32],
    sampled: u32,
    top_k: Option<usize>,
    tokenizer: &hipfire_runtime::tokenizer::Tokenizer,
) -> Option<(f64, serde_json::Value)> {
    let k = top_k?;
    let sampled_lp = saddle_core::logprobs::logprob_of(logits, sampled)?;
    let top = saddle_core::logprobs::top_k_logprobs(logits, k)
        .into_iter()
        .map(|t| {
            let text = tokenizer.decode(&[t.token_id]);
            serde_json::json!({
                "token": text,
                "logprob": t.logprob,
                "bytes": tokenizer.decode_bytes(&[t.token_id]),
            })
        })
        .collect::<Vec<_>>();
    Some((f64::from(sampled_lp), serde_json::Value::Array(top)))
}

#[cfg(test)]
mod tests {
    #[test]
    fn qwen4_pp_reset_dispatch_accepts_only_the_native_drafter_type() {
        use hipfire_arch_qwen4::mtp_spec::Qwen4MtpDrafter;
        let mut native = Qwen4MtpDrafter::new(3, 128, None);
        assert!(super::qwen4_pp_reset_drafter(Some(&mut native)).is_ok());
        let mut foreign = String::from("mtp");
        assert!(super::qwen4_pp_reset_drafter(Some(&mut foreign)).is_err());
        assert!(super::qwen4_pp_reset_drafter(None).is_err());
    }

    #[test]
    fn qwen4_pp_reset_dispatch_excludes_legacy_and_single() {
        assert!(super::qwen4_pp_owns_reset(2, true));
        assert!(super::qwen4_pp_owns_reset(8, true));
        assert!(!super::qwen4_pp_owns_reset(1, true));
        assert!(!super::qwen4_pp_owns_reset(2, false));
        assert!(!super::qwen4_pp_owns_reset(1, false));
    }

    use super::{
        context_length_refusal, fit_max_tokens, latch_request_think_cap, spec_ctx_request_fits,
        FitMaxTokensGuard, FIT_MAX_TOKENS_MARGIN,
    };

    #[test]
    fn numeric_think_cap_latches_once_and_keeps_first_position() {
        let mut latched = false;
        let mut mark = None;

        assert!(!latch_request_think_cap(
            false,
            100,
            &mut latched,
            &mut mark
        ));
        assert!(!latched);
        assert_eq!(mark, None);

        assert!(latch_request_think_cap(true, 4096, &mut latched, &mut mark));
        assert!(latched);
        assert_eq!(mark, Some(4096));

        assert!(!latch_request_think_cap(
            true,
            5000,
            &mut latched,
            &mut mark
        ));
        assert!(latched);
        assert_eq!(mark, Some(4096));
    }

    #[test]
    fn omitted_max_tokens_fits_the_context_left_after_the_prompt() {
        // Explicit client budget: unchanged, so the caller refuses it.
        assert_eq!(fit_max_tokens(81_920, 1_000, 32_768), 81_920);
        {
            let _fit = FitMaxTokensGuard::set(true);
            let fitted = fit_max_tokens(81_920, 1_000, 32_768);
            assert_eq!(fitted, 32_768 - 1_000 - FIT_MAX_TOKENS_MARGIN);
            // The fitted budget passes the AR guard and a spec draft block.
            assert!(1_000 + fitted <= 32_768);
            assert!(spec_ctx_request_fits(1_000, fitted, 16, 32_768));
            // A default smaller than the room is kept.
            assert_eq!(fit_max_tokens(4_096, 1_000, 32_768), 4_096);
            // No room left: unchanged, so the prompt itself is refused.
            assert_eq!(fit_max_tokens(4_096, 32_768, 32_768), 4_096);
            assert_eq!(fit_max_tokens(4_096, 32_768 - 10, 32_768), 4_096);
            {
                let _explicit = FitMaxTokensGuard::set(false);
                assert_eq!(fit_max_tokens(81_920, 1_000, 32_768), 81_920);
            }
            // The inner request's guard restores the outer decision.
            assert_eq!(fit_max_tokens(81_920, 0, 1_064), 1_000);
        }
        assert_eq!(fit_max_tokens(81_920, 1_000, 32_768), 81_920);
    }

    /// #1225: the budget fitted for a spec request must come from the final
    /// (spliced-history) prompt, not the cold re-encode. Spliced assistant
    /// turns replay the exact generated tokens and can render longer than
    /// the cold prompt; a budget fitted on the cold length then fails the
    /// `generate_spec` guard once the spliced prompt is more than
    /// `FIT_MAX_TOKENS_MARGIN - block_size` tokens longer.
    #[test]
    fn omitted_max_tokens_fits_the_final_spec_prompt() {
        let _fit = FitMaxTokensGuard::set(true);
        let (cap, block, cold) = (131_072, 3, 51_950);
        let spliced = cold + 62;
        let fitted_cold = fit_max_tokens(393_216, cold, cap);
        assert!(spec_ctx_request_fits(cold, fitted_cold, block, cap));
        assert!(!spec_ctx_request_fits(spliced, fitted_cold, block, cap));
        let fitted = fit_max_tokens(393_216, spliced, cap);
        assert_eq!(fitted, cap - spliced - FIT_MAX_TOKENS_MARGIN);
        assert!(spec_ctx_request_fits(spliced, fitted, block, cap));
        assert_eq!(context_length_refusal(spliced, fitted, cap), None);
    }

    #[test]
    fn spec_ctx_request_fits_holds_one_block_margin() {
        // Sum is prompt + max_tokens + block_size vs ctx_capacity: exactly
        // at cap fits, cap+1 refuses, and a bare prompt+max_tokens == cap
        // still refuses once the block margin is added (the band the entry
        // guard used to admit and the loop guard then rejected).
        assert!(spec_ctx_request_fits(100, 900, 24, 1024));
        assert!(spec_ctx_request_fits(100, 899, 24, 1023));
        assert!(!spec_ctx_request_fits(100, 900, 24, 1023));
        assert!(!spec_ctx_request_fits(1000, 24, 24, 1024));
        assert!(!spec_ctx_request_fits(900, 100, 24, 1023));
        // Zero block degrades to the legacy prompt+max_tokens check.
        assert!(spec_ctx_request_fits(100, 900, 0, 1000));
        assert!(!spec_ctx_request_fits(100, 901, 0, 1000));
        // Saturating arithmetic: huge budgets clamp instead of panicking
        // (debug) or wrapping (release) into a false fit.
        assert!(spec_ctx_request_fits(usize::MAX, 1, 1, usize::MAX));
        assert!(!spec_ctx_request_fits(
            usize::MAX - 10,
            20,
            0,
            usize::MAX - 1
        ));
    }

    #[test]
    fn context_length_refusal_holds_the_admitted_context() {
        // Fit20GB: 20 GiB card, admitted 15,420 of a 61,768-token KV reserve.
        // The session chain's turns 1-3 fit with a 256-token budget; turn 4's
        // 17,724-token conversation (cached prefix 13,592 + new turn) does not.
        let admitted = 15_420;
        for prompt in [4_160, 8_851, 13_515] {
            assert_eq!(context_length_refusal(prompt, 256, admitted), None);
        }
        let refused = context_length_refusal(17_724, 256, admitted).expect("turn 4 refused");
        assert!(refused.contains("17724 tokens"), "{refused}");
        assert!(
            refused.contains("admitted context of 15420 tokens"),
            "{refused}"
        );
        // Exactly at the limit fits; one past it refuses.
        assert_eq!(context_length_refusal(15_164, 256, admitted), None);
        assert!(context_length_refusal(15_165, 256, admitted).is_some());
        assert!(context_length_refusal(15_421, 0, admitted).is_some());
        // A huge budget saturates instead of wrapping into a false fit.
        assert!(context_length_refusal(1, usize::MAX, admitted).is_some());
        // An omitted max_tokens is fitted to the room left, then admitted.
        let _fit = FitMaxTokensGuard::set(true);
        let fitted = fit_max_tokens(32_768, 13_515, admitted);
        assert_eq!(fitted, admitted - 13_515 - FIT_MAX_TOKENS_MARGIN);
        assert_eq!(context_length_refusal(13_515, fitted, admitted), None);
        // A prompt already at the limit leaves no room: still refused.
        let none_left = fit_max_tokens(32_768, admitted, admitted);
        assert!(context_length_refusal(admitted, none_left, admitted).is_some());
    }

    #[test]
    fn prefill_progress_emits_one_escaped_line_only_below_total() {
        let mut out: Vec<u8> = Vec::new();
        super::emit_prefill_progress(&mut out, "r\"1\\x", Some(4), 1024, 4096);
        let text = String::from_utf8(out).expect("utf8");
        assert_eq!(text.matches('\n').count(), 1);
        let v: serde_json::Value = serde_json::from_str(text.trim_end()).expect("json");
        assert_eq!(v["type"], "prefill_progress");
        assert_eq!(v["id"], "r\"1\\x");
        assert_eq!(v["attempt_id"], 4);
        assert_eq!(v["done"], 1024);
        assert_eq!(v["total"], 4096);

        let mut none: Vec<u8> = Vec::new();
        super::emit_prefill_progress(&mut none, "r1", Some(4), 4096, 4096);
        super::emit_prefill_progress(&mut none, "r1", Some(4), 512, 512);
        assert!(none.is_empty(), "no event at done == total");
    }

    #[test]
    fn device_out_of_memory_fails_closed_as_a_retryable_overload() {
        // cp9 j8160: a single-card singleton prefill that ran out of device memory reached the
        // client as HTTP 400 `invalid_request_error` (class `validation`).
        let oom = "prefill: Qwen4 bundle forward: Qwen4 GPU forward dispatch error: execute Qwen4 \
                   layer program: Hip(\"HipError(2): hipMalloc: out of memory\")";
        assert_eq!(
            super::fail_closed_wire(oom, "validation", false),
            ("overload", true)
        );
        assert_eq!(
            super::fail_closed_wire(
                "QSA context map failed: HipError(2): hipMemCreate: out of memory",
                "gpu",
                false
            ),
            ("overload", true)
        );
        // Every other failure keeps the class and retryability its call site names.
        assert_eq!(
            super::fail_closed_wire(
                "think token budget exceeded (validation)",
                "validation",
                false
            ),
            ("validation", false)
        );
        assert_eq!(
            super::fail_closed_wire("busy", "transient", true),
            ("transient", true)
        );
    }

    #[test]
    fn logprobs_top_k_requires_flag_and_positive_k() {
        use serde_json::json;
        assert_eq!(super::logprobs_top_k(&json!({})), None);
        assert_eq!(
            super::logprobs_top_k(&json!({"logprobs": false, "top_logprobs": 5})),
            None
        );
        assert_eq!(super::logprobs_top_k(&json!({"top_logprobs": 5})), None);
        assert_eq!(super::logprobs_top_k(&json!({"logprobs": true})), None);
        assert_eq!(
            super::logprobs_top_k(&json!({"logprobs": true, "top_logprobs": 0})),
            None
        );
        assert_eq!(
            super::logprobs_top_k(&json!({"logprobs": true, "top_logprobs": -1})),
            None
        );
        assert_eq!(
            super::logprobs_top_k(&json!({"logprobs": true, "top_logprobs": 1})),
            Some(1)
        );
        assert_eq!(
            super::logprobs_top_k(&json!({"logprobs": true, "top_logprobs": 5})),
            Some(5)
        );
        assert_eq!(
            super::logprobs_top_k(&json!({"logprobs": "true", "top_logprobs": 5})),
            None
        );
    }
}

#[cfg(test)]
mod quarantined_rollback_tests {
    use super::quarantined_rollback_epilogue;
    use hipfire_arch_inkling2::gpu::DecodeHealth;

    /// A Quarantined Inkling decode state attests no rollback and the
    /// rollback issues no HIP call (the helper is the whole decision: it takes
    /// no `Gpu`, and `fail_closed_reset_target_and_spec` returns its epilogue
    /// before graph invalidation, any reset and the device sync).
    #[test]
    fn quarantined_state_emits_rolled_back_false_without_a_device() {
        let fx0 = hip_bridge::memory_effects::snapshot();
        let ep = quarantined_rollback_epilogue(DecodeHealth::Quarantined)
            .expect("quarantined state has its own epilogue");
        assert!(!ep.rolled_back);
        assert!(ep
            .context
            .as_deref()
            .is_some_and(|c| c.contains("quarantined")));
        let fx = hip_bridge::memory_effects::snapshot().since(fx0);
        assert_eq!(fx.launches, 0);
        assert_eq!((fx.htod, fx.dtod, fx.dtoh, fx.memset), (0, 0, 0, 0));
    }

    /// Every other health keeps the ordinary rollback (the turn-start reset
    /// clears `NeedsReset`; rollback adds no Inkling reset).
    #[test]
    fn usable_and_needs_reset_states_keep_the_ordinary_rollback() {
        assert!(quarantined_rollback_epilogue(DecodeHealth::Usable).is_none());
        assert!(quarantined_rollback_epilogue(DecodeHealth::NeedsReset).is_none());
    }
}
