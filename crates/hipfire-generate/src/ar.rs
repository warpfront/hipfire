// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! The generic autoregressive generate path.
//!
//! `generate` is the fallback every model without a specialised route takes,
//! and it was the last large body of daemon code manipulating architecture
//! types directly. It moves here with its transitive closure — the
//! `GenerationRoute` selector, the `qwen_ar_*` commit/terminal/routing
//! helpers, `QwenArSemanticProducer`, and the checkpoint knobs — because
//! those are reachable from nothing else, and splitting them would strand a
//! helper tail shared across crates. That shared tail is exactly what made
//! three earlier parallel attempts at this move fail.
//!
//! Moved verbatim: identical branch order, identical GPU dispatch, identical
//! wire strings and `unwrap_or` defaults.

use crate::common::*;
use hipfire_arch_deepseek4 as deepseek4;
use hipfire_arch_lfm2moe as lfm2moe;
use hipfire_arch_qwen35::qwen35;
use hipfire_arch_qwen35::speculative;
use hipfire_engine::emit::*;
use hipfire_engine::redline::*;
use hipfire_engine::terminal::*;
use hipfire_engine::turn_cache::*;
use hipfire_loader::LoadedModel;
use hipfire_runtime::emit_text::{
    block_terminators_while_in_tool_call, currently_in_think, ThinkOutputRouter, ToolOutputRouter,
    ToolRouteError,
};
use hipfire_runtime::emit_text::{ThinkRouteEvent, ToolRouteEvent};
use hipfire_runtime::eos_filter::{EosFilter, EosFilterConfig, FilterAction};
use hipfire_runtime::llama;
use hipfire_runtime::prompt_frame::ThinkMode;
use hipfire_runtime::sampler::{self, SamplerConfig};
use hipfire_runtime::stop_sequence::{MinTokens, StopMatcher};
use std::any::Any;
use std::cell::{Cell, RefCell};
use std::collections::HashSet;
use std::io::Write;
use std::time::Instant;

#[cfg(feature = "serve-fault-inject")]
thread_local! {
    static FAULT_AFTER_PREFILL_ARMED: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

#[cfg(feature = "serve-fault-inject")]
pub fn arm_fault_after_prefill(armed: bool) {
    FAULT_AFTER_PREFILL_ARMED.with(|c| c.set(armed));
}

/// Route already-classified think/content events in order. Reasoning bypasses
/// tool parsing; answer content passes the user `stop` matcher, then
/// ToolOutputRouter. Once a stop sequence matches, nothing after it (content,
/// reasoning or tool markup) is routed.
pub fn qwen_ar_route_think_events(
    stdout: &mut impl std::io::Write,
    id: &str,
    router: &mut ToolOutputRouter,
    stop: &mut StopMatcher,
    channel_events: Vec<ThinkRouteEvent>,
    visible_acc: &mut String,
) -> Result<(), ToolRouteError> {
    for channel_event in channel_events {
        if stop.matched() {
            break;
        }
        match channel_event {
            ThinkRouteEvent::Reasoning(reasoning) => {
                emit_reasoning_token(stdout, id, &reasoning);
            }
            ThinkRouteEvent::Content(content) => {
                let content = stop.push(&content);
                qwen_ar_route_answer_content(stdout, id, router, &content, visible_acc)?;
            }
        }
    }
    Ok(())
}

/// Pass stop-gated answer content to the tool router and emit its visible prose.
fn qwen_ar_route_answer_content(
    stdout: &mut impl std::io::Write,
    id: &str,
    router: &mut ToolOutputRouter,
    content: &str,
    visible_acc: &mut String,
) -> Result<(), ToolRouteError> {
    if content.is_empty() {
        return Ok(());
    }
    for ev in router.push(content)? {
        match ev {
            ToolRouteEvent::VisibleText(vt) => {
                visible_acc.push_str(vt.as_str());
                emit_visible_token(stdout, id, vt.as_str());
            }
            ToolRouteEvent::ToolCall(_) => {
                // Retained in router.tool_calls(); safe terminal releases it.
            }
        }
    }
    Ok(())
}

/// Feed EosFilter-emitted UTF-8 through think-channel routing, then pass only
/// answer content to the tool router.
pub fn qwen_ar_route_filter_text(
    stdout: &mut impl std::io::Write,
    id: &str,
    think_router: &mut ThinkOutputRouter,
    router: &mut ToolOutputRouter,
    stop: &mut StopMatcher,
    text: &str,
    visible_acc: &mut String,
) -> Result<(), ToolRouteError> {
    let mut channel_events = Vec::new();
    think_router.push_into(text, &mut channel_events);
    qwen_ar_route_think_events(stdout, id, router, stop, channel_events, visible_acc)
}

/// Outcome of finishing the Qwen AR semantic router for one turn.
#[derive(Debug)]
pub struct QwenArRouteFinish {
    /// Daemon `done.finish_reason`.
    pub finish_reason: &'static str,
    /// Calls to put on the wire and into the asst-turn fingerprint.
    /// Empty when not tool-safe (length / stop without calls / suppressed).
    pub wire_tool_calls: Vec<hipfire_runtime::prompt_frame::ToolCall>,
    /// Whether `asst_turn_cache` may store this turn.
    pub store_cache: bool,
    /// Trailing visible prose flushed by `finish` (already appended to visible_acc
    /// by [`qwen_ar_finish_route`]); caller still emits token events for these.
    pub trailing_visible: Vec<String>,
    /// Explicit terminal cause (EOT beats length on the same budget token).
    pub cause: QwenArTerminalCause,
}

/// Explicit AR terminal cause. Decoded/filter EOT wins over
/// `generated == max_tokens` when both land on the same token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QwenArTerminalCause {
    /// Decoded stop marker (`<|im_end|>` / `<|endoftext|>`) via filter.
    DecodedEot,
    /// Hit the requested max_tokens budget without a decoded EOT. Includes a
    /// budget spent inside `<think>`: partial reasoning, no answer.
    LengthCap,
    /// Natural stop (no length, no EOT marker — model finished cleanly).
    NaturalStop,
    /// A user `stop` sequence matched in the answer; the text from the match
    /// on is not emitted, so the turn is never cached.
    StopSequence,
    /// The turn ended inside `<think>` without running out of budget (decoded
    /// EOT, or a natural stop, inside the span). A graceful `stop`: the
    /// reasoning already streamed, no answer and no tool calls. Completed
    /// whole-body turns may be cached alongside their producer reasoning text.
    OpenThink,
}

impl QwenArTerminalCause {
    /// Resolve cause. A matched stop sequence ends the answer, so it beats
    /// everything after it. Otherwise decoded EOT beats length on the same
    /// token. An open think span is a length stop when the budget ran out
    /// there, and an `OpenThink` stop when the model ended the turn there.
    pub fn resolve(
        stopped_by_filter: bool,
        stop_sequence: bool,
        hit_length_cap: bool,
        open_think: bool,
    ) -> Self {
        if stop_sequence {
            return Self::StopSequence;
        }
        if open_think && (stopped_by_filter || !hit_length_cap) {
            return Self::OpenThink;
        }
        if stopped_by_filter {
            return Self::DecodedEot;
        }
        if hit_length_cap {
            return Self::LengthCap;
        }
        Self::NaturalStop
    }
}

/// What the AR decode loop does after a committed token under an explicit
/// `max_think_tokens` budget.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QwenArThinkBudgetAction {
    Continue,
    /// Run these close tokens next, each through the normal decode body.
    Close(Vec<u32>),
    /// The model re-opened `<think>` after the forced close and spent the
    /// budget again: end the turn (a reasoning-only stop).
    Stop,
}

/// Count the token just appended to `stream_bytes` against `budget`. Uses the
/// raw-stream think scan and the template close the Qwen4 MTP emitter
/// (`Qwen35Emit::from_ctx_template_think_close`) uses, so both splice the same
/// tokens after the same token.
pub fn qwen_ar_think_budget_step(
    budget: &mut hipfire_runtime::emit_text::ThinkBudget,
    stream_bytes: &[u8],
    started_in_think: bool,
    tokenizer: &hipfire_runtime::tokenizer::Tokenizer,
) -> QwenArThinkBudgetAction {
    use hipfire_runtime::emit_text::{currently_in_think, ThinkBudgetStep};
    if !budget.enabled() {
        return QwenArThinkBudgetAction::Continue;
    }
    let in_think = currently_in_think(
        std::str::from_utf8(stream_bytes).unwrap_or(""),
        started_in_think,
    );
    match budget.observe(in_think) {
        ThinkBudgetStep::Continue => QwenArThinkBudgetAction::Continue,
        ThinkBudgetStep::ForceClose => {
            let close = tokenizer.encode(hipfire_runtime::emit_text::QWEN_TEMPLATE_THINK_CLOSE);
            budget.closing(close.len());
            QwenArThinkBudgetAction::Close(close)
        }
        ThinkBudgetStep::Exhausted => QwenArThinkBudgetAction::Stop,
    }
}

/// Finish the AR router. Length-cap (without EOT) never exposes tool_calls,
/// but a successful call-less length body (prose or open-think) IS cached: the
/// generated tokens are stored verbatim so the next turn splices the exact wire
/// IDs. Decoded EOT on the final budget token still classifies as
/// stop/tool_calls. Unclosed/malformed without length → Err.
/// A stop sequence keeps calls completed before it, drops a call it cut off,
/// and never primes asst_turn_cache (the KV holds the trimmed stop text).
/// Open think → `stop` with the reasoning only and no tool calls. A completed
/// open-think stop IS cached: the whole generated body is stored verbatim
/// beside its router reasoning text (`qwen_cached_turn_entry`), so history
/// replays the unclosed span as one body. Length and open-think stay uncached
/// when the tool router fails or finished a call the terminal would discard
/// (a call-less fingerprint would not describe that body).
pub fn qwen_ar_finish_route(
    router: ToolOutputRouter,
    cause: QwenArTerminalCause,
    visible_acc: &mut String,
) -> Result<QwenArRouteFinish, ToolRouteError> {
    let length_unsafe = matches!(cause, QwenArTerminalCause::LengthCap);
    let stop_sequence = matches!(cause, QwenArTerminalCause::StopSequence);
    let open_think = matches!(cause, QwenArTerminalCause::OpenThink);
    let buffered_before = router.tool_calls().to_vec();
    match router.finish() {
        Err(err) => {
            if length_unsafe || stop_sequence || open_think {
                // A truncated router (error) at length leaves no call and no
                // cache. A stop sequence that cut a call short leaves no call
                // either, and neither does a turn that ended inside `<think>`.
                Ok(QwenArRouteFinish {
                    finish_reason: if length_unsafe { "length" } else { "stop" },
                    wire_tool_calls: Vec::new(),
                    store_cache: false,
                    trailing_visible: Vec::new(),
                    cause,
                })
            } else {
                Err(err)
            }
        }
        Ok(events) => {
            let mut trailing_visible = Vec::new();
            let mut finished_calls = buffered_before;
            for ev in events {
                match ev {
                    ToolRouteEvent::VisibleText(vt) => {
                        visible_acc.push_str(vt.as_str());
                        trailing_visible.push(vt.into_string());
                    }
                    ToolRouteEvent::ToolCall(tc) => {
                        finished_calls.push(tc);
                    }
                }
            }
            if length_unsafe {
                // Length never releases a call, but a call-less successful
                // body (prose or open-think) is cache-safe. A completed hidden
                // call would not be described by the call-less fingerprint.
                Ok(QwenArRouteFinish {
                    finish_reason: "length",
                    wire_tool_calls: Vec::new(),
                    store_cache: finished_calls.is_empty(),
                    trailing_visible,
                    cause,
                })
            } else if open_think {
                // A turn that ended inside `<think>` stops with its reasoning
                // only: no calls on the wire. Its whole body is cache-safe
                // unless a completed call sits in that body, which a
                // call-less fingerprint would not describe.
                Ok(QwenArRouteFinish {
                    finish_reason: "stop",
                    wire_tool_calls: Vec::new(),
                    store_cache: finished_calls.is_empty(),
                    trailing_visible,
                    cause,
                })
            } else if !finished_calls.is_empty() {
                Ok(QwenArRouteFinish {
                    finish_reason: "tool_calls",
                    wire_tool_calls: finished_calls,
                    store_cache: !stop_sequence,
                    trailing_visible,
                    cause,
                })
            } else {
                Ok(QwenArRouteFinish {
                    finish_reason: "stop",
                    wire_tool_calls: Vec::new(),
                    store_cache: !stop_sequence,
                    trailing_visible,
                    cause,
                })
            }
        }
    }
}

/// Apply one filter observe step into the semantic router. Returns
/// `Ok(true)` when the filter signals Stop / EmitAndStop (decoded EOT)
/// so the caller can break the decode loop without emitting marker text.
/// A user stop-sequence match is reported by `stop.matched()`, not here.
/// After a `<function=NAME>` header, a spelled-out stop marker stays in
/// the tool text and does not end the turn.
pub fn qwen_ar_observe_and_route(
    stdout: &mut impl std::io::Write,
    id: &str,
    filter: &mut EosFilter,
    think_router: &mut ThinkOutputRouter,
    router: &mut ToolOutputRouter,
    stop: &mut StopMatcher,
    new_bytes: &[u8],
    visible_acc: &mut String,
) -> Result<bool, ToolRouteError> {
    let action = if router.masks_builtin_terminators() {
        filter.observe_suppressing_stops(new_bytes)
    } else {
        filter.observe(new_bytes)
    };
    let (text_bytes, filter_stop) = match action {
        FilterAction::Emit(text_bytes) => (text_bytes, false),
        FilterAction::EmitAndStop(text_bytes) => (text_bytes, true),
        FilterAction::Hold => return Ok(false),
        FilterAction::Stop => return Ok(true),
    };
    let text = std::str::from_utf8(&text_bytes).unwrap_or("");
    if !text.is_empty() {
        qwen_ar_route_filter_text(stdout, id, think_router, router, stop, text, visible_acc)?;
    }
    Ok(filter_stop)
}

/// Shared end-of-stream drain used by production decode and deterministic
/// tests. Flushes EOT-prefix prose through think routing, then classifies any
/// trailing partial think marker as ordinary text in its current channel, then
/// releases answer text the stop matcher held back as a possible stop prefix.
pub fn qwen_ar_drain_pending_into_router(
    stdout: &mut impl std::io::Write,
    id: &str,
    filter: &mut EosFilter,
    think_router: &mut ThinkOutputRouter,
    router: &mut ToolOutputRouter,
    stop: &mut StopMatcher,
    visible_acc: &mut String,
) -> Result<(), ToolRouteError> {
    let pending = filter.flush_pending();
    if !pending.is_empty() {
        let text = std::str::from_utf8(&pending).unwrap_or("");
        if !text.is_empty() {
            qwen_ar_route_filter_text(stdout, id, think_router, router, stop, text, visible_acc)?;
        }
    }

    let mut channel_events = Vec::new();
    think_router.finish_into(&mut channel_events);
    qwen_ar_route_think_events(stdout, id, router, stop, channel_events, visible_acc)?;
    let held = stop.finish();
    qwen_ar_route_answer_content(stdout, id, router, &held, visible_acc)
}

/// Raw-commit bookkeeping shared by production and tests. Advances
/// conversation/stream/seq_pos together before any fallible classify step.
/// Returns the stream position of the newly committed token.
/// Whether a raw-committed token is classified-visible (goes through the
/// client decode/filter path) or intentionally hidden (state-only, e.g. the
/// post-EOT ChatML `\n` trailer that must never become client-visible prose).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QwenArRawCommitDisposition {
    /// Token participates in streamed decode / classify.
    ClassifiedVisible,
    /// Token mutates conversation/KV bookkeeping only; not streamed.
    IntentionallyHidden,
}

/// Sole producer-owned raw commit for every state-mutating Qwen AR token.
///
/// `ClassifiedVisible` pushes conversation + streamed and advances `seq_pos`.
/// `IntentionallyHidden` pushes conversation only (no streamed bytes) and
/// advances `seq_pos` so trailer tokens stay client-invisible while still
/// going through the same bookkeeping entry as visible tokens.
pub fn qwen_ar_raw_commit_token(
    conversation_tokens: &mut Vec<u32>,
    streamed_tokens: &mut Vec<u32>,
    seq_pos: &mut usize,
    token: u32,
    disposition: QwenArRawCommitDisposition,
) -> usize {
    conversation_tokens.push(token);
    match disposition {
        QwenArRawCommitDisposition::ClassifiedVisible => {
            streamed_tokens.push(token);
            *seq_pos += 1;
            streamed_tokens.len() - 1
        }
        QwenArRawCommitDisposition::IntentionallyHidden => {
            // Hidden tokens still advance physical seq_pos (KV write already
            // happened or will); they do not join the client stream index.
            *seq_pos += 1;
            // Return conversation index so callers can assert exactly-once
            // mutation without inventing a streamed position.
            conversation_tokens.len() - 1
        }
    }
}

/// Cache-store action derived from a Qwen AR finish.
pub fn qwen_ar_cache_action(
    finish: &QwenArRouteFinish,
    visible_for_cache: &str,
) -> TurnCacheAction {
    TurnCacheAction {
        store: finish.store_cache,
        fingerprint_text: crate::common::normalize_asst_turn_for_fingerprint(visible_for_cache),
        tool_calls: finish.wire_tool_calls.clone(),
    }
}

/// Build the full Qwen AR `done` envelope (hostile-id safe). Used to stage
/// `commit_ready` then emit identical payload as `done` after Commit.
pub fn qwen_ar_done_value(
    id: &str,
    finish_reason: &str,
    generated: usize,
    tok_s: f64,
    prefill_tokens: usize,
    prefill_ms: f64,
    prefill_tok_s: f64,
    decode_tok_s: f64,
    decode_ms: f64,
    ttft_ms: f64,
    cached_tokens: usize,
) -> serde_json::Value {
    let envelope = serde_json::json!({
        "type": "done",
        "id": id,
        "tokens": generated,
        "tok_s": (tok_s * 10.0).round() / 10.0,
        "prefill_tokens": prefill_tokens,
        "prefill_ms": (prefill_ms * 10.0).round() / 10.0,
        "prefill_tok_s": (prefill_tok_s * 10.0).round() / 10.0,
        "decode_tok_s": (decode_tok_s * 10.0).round() / 10.0,
        "decode_ms": (decode_ms * 10.0).round() / 10.0,
        "ttft_ms": (ttft_ms * 10.0).round() / 10.0,
        "cached_tokens": cached_tokens,
        "finish_reason": finish_reason,
        "attempt_id": active_attempt_id(),
    });
    envelope
}

/// Deterministic Qwen AR semantic producer used by production finish
/// orchestration and unit tests. Owns filter + router state and emits only
/// through the same helpers the GPU path uses.
pub struct QwenArSemanticProducer {
    pub id: String,
    pub filter: EosFilter,
    pub think_router: ThinkOutputRouter,
    pub router: ToolOutputRouter,
    pub visible_acc: String,
    /// Tokens that completed raw-commit before classify for this producer.
    pub raw_committed: Vec<u32>,
    /// Stream positions recorded at each raw commit (testable ordering).
    pub raw_commit_positions: Vec<usize>,
    pub stopped_by_filter: bool,
    /// User `stop` sequences, matched on answer text before it is emitted.
    pub stop: StopMatcher,
    /// vLLM-compatible `min_tokens`: EOS ids, the filter's end-of-turn markers
    /// and `stop` sequences are inactive until this many completion tokens are
    /// committed (see [`MinTokens`]).
    pub min_tokens: MinTokens,
    /// Completion tokens committed before this producer took over (a request
    /// promoted from a singleton into a lane arrives with its stream already
    /// emitted).
    pub committed_base: usize,
    /// Whether the token last committed through [`Self::commit_raw`] was
    /// sampled with stops active. Decode loops gate their own EOS-id checks
    /// on it: below `min_tokens` an EOS id is an ordinary token.
    pub last_stops_active: bool,
}

impl QwenArSemanticProducer {
    pub fn new(id: impl Into<String>, started_in_think: bool) -> Self {
        Self::new_with_tool_protocol(id, started_in_think, true)
    }

    pub fn new_with_tool_protocol(
        id: impl Into<String>,
        started_in_think: bool,
        tool_protocol_enabled: bool,
    ) -> Self {
        Self {
            id: id.into(),
            filter: EosFilter::new(hipfire_runtime::eos_filter::qwen35_eos_filter_config()),
            think_router: ThinkOutputRouter::new(started_in_think),
            router: if tool_protocol_enabled {
                ToolOutputRouter::new()
            } else {
                ToolOutputRouter::disabled()
            },
            visible_acc: String::new(),
            raw_committed: Vec::new(),
            raw_commit_positions: Vec::new(),
            stopped_by_filter: false,
            stop: StopMatcher::default(),
            min_tokens: MinTokens::NONE,
            committed_base: 0,
            last_stops_active: true,
        }
    }

    /// Hold EOS, end-of-turn markers and `stop` sequences inactive until
    /// `min_tokens` completion tokens are committed (`already_committed` of
    /// them before this producer existed).
    pub fn with_min_tokens(mut self, min_tokens: usize, already_committed: usize) -> Self {
        self.min_tokens = MinTokens(min_tokens);
        self.committed_base = already_committed;
        self.last_stops_active = min_tokens <= already_committed;
        self
    }

    /// Gate this turn's answer text on the request's `stop` sequences.
    pub fn with_stop(mut self, stop: &[String]) -> Self {
        self.stop = StopMatcher::new(stop);
        self
    }

    /// Sole production/test raw-commit entry parameterized by disposition.
    ///
    /// `raw_commit` runs first and must return `(pos, new_bytes)`. It must not
    /// borrow the wire writer (avoids aliasing with classify). Producer
    /// bookkeeping (`raw_committed` / `raw_commit_positions`) is stamped
    /// atomically here and nowhere else.
    ///
    /// - [`ClassifiedVisible`](QwenArRawCommitDisposition::ClassifiedVisible):
    ///   `on_committed(pos, stdout)` then filter → router classify.
    /// - [`IntentionallyHidden`](QwenArRawCommitDisposition::IntentionallyHidden):
    ///   stamps only — no wire emit, no classify (ChatML trailer, etc.).
    pub fn commit_raw<F, B, E>(
        &mut self,
        stdout: &mut impl std::io::Write,
        token: u32,
        disposition: QwenArRawCommitDisposition,
        mut raw_commit: F,
        mut on_committed: E,
    ) -> Result<bool, ToolRouteError>
    where
        F: FnMut() -> (usize, B),
        B: AsRef<[u8]>,
        E: FnMut(usize, &mut dyn std::io::Write),
    {
        let committed_before = self.committed_base + self.raw_committed.len();
        let (pos, new_bytes) = raw_commit();
        self.raw_committed.push(token);
        self.raw_commit_positions.push(pos);
        match disposition {
            QwenArRawCommitDisposition::ClassifiedVisible => {
                on_committed(pos, stdout);
                // `min_tokens`: below it this token is ordinary content, so the
                // filter's end-of-turn markers and `stop` sequences are off.
                self.last_stops_active = self.min_tokens.stops_active(committed_before);
                self.filter.set_stops_suspended(!self.last_stops_active);
                self.stop.set_suspended(!self.last_stops_active);
                if self.stopped_by_filter || self.stop.matched() {
                    return Ok(true);
                }
                let filter_stop = qwen_ar_observe_and_route(
                    stdout,
                    &self.id,
                    &mut self.filter,
                    &mut self.think_router,
                    &mut self.router,
                    &mut self.stop,
                    new_bytes.as_ref(),
                    &mut self.visible_acc,
                )?;
                if filter_stop {
                    self.stopped_by_filter = true;
                }
                Ok(filter_stop || self.stop.matched())
            }
            QwenArRawCommitDisposition::IntentionallyHidden => {
                // Hidden: physical/state mutation only; never classify or emit.
                let _ = (new_bytes, &mut on_committed);
                Ok(self.stopped_by_filter || self.stop.matched())
            }
        }
    }

    /// Classified-visible commit-then-classify (production decode / inject).
    ///
    /// Thin wrapper over [`Self::commit_raw`] with
    /// [`ClassifiedVisible`](QwenArRawCommitDisposition::ClassifiedVisible).
    pub fn commit_and_classify<F, B, E>(
        &mut self,
        stdout: &mut impl std::io::Write,
        token: u32,
        raw_commit: F,
        on_committed: E,
    ) -> Result<bool, ToolRouteError>
    where
        F: FnMut() -> (usize, B),
        B: AsRef<[u8]>,
        E: FnMut(usize, &mut dyn std::io::Write),
    {
        self.commit_raw(
            stdout,
            token,
            QwenArRawCommitDisposition::ClassifiedVisible,
            raw_commit,
            on_committed,
        )
    }

    /// Convenience: raw-commit conversation/stream/seq_pos then classify.
    pub fn commit_and_observe(
        &mut self,
        stdout: &mut impl std::io::Write,
        conversation_tokens: &mut Vec<u32>,
        streamed_tokens: &mut Vec<u32>,
        seq_pos: &mut usize,
        token: u32,
        new_bytes: &[u8],
    ) -> Result<bool, ToolRouteError> {
        let owned = new_bytes.to_vec();
        self.commit_raw(
            stdout,
            token,
            QwenArRawCommitDisposition::ClassifiedVisible,
            || {
                let pos = qwen_ar_raw_commit_token(
                    conversation_tokens,
                    streamed_tokens,
                    seq_pos,
                    token,
                    QwenArRawCommitDisposition::ClassifiedVisible,
                );
                (pos, owned.clone())
            },
            |_pos, _out| {},
        )
    }

    /// Shared finish: drain pending, finalize think routing, then classify.
    /// Emits trailing visible prose only. Tool-call release is deferred to the
    /// caller until after a successful client terminal Commit decision.
    /// Returns `(route_finish, final_visible_text)`.
    pub fn finish(
        mut self,
        stdout: &mut impl std::io::Write,
        hit_length_cap: bool,
    ) -> Result<(QwenArRouteFinish, String), ToolRouteError> {
        qwen_ar_drain_pending_into_router(
            stdout,
            &self.id,
            &mut self.filter,
            &mut self.think_router,
            &mut self.router,
            &mut self.stop,
            &mut self.visible_acc,
        )?;
        let open_think = self.think_router.in_think();
        let cause = QwenArTerminalCause::resolve(
            self.stopped_by_filter,
            self.stop.matched(),
            hit_length_cap,
            open_think,
        );
        let finish = qwen_ar_finish_route(self.router, cause, &mut self.visible_acc)?;
        for trailing in &finish.trailing_visible {
            emit_visible_token(stdout, &self.id, trailing);
        }
        // Tool-call events stay deferred until Commit (see
        // `ClientTerminalDecision::commit_effects` / production finish orchestration).
        Ok((finish, self.visible_acc))
    }

    pub fn visible(&self) -> &str {
        &self.visible_acc
    }
}

#[cfg(feature = "serve-fault-inject")]
pub fn take_fault_after_prefill() -> bool {
    FAULT_AFTER_PREFILL_ARMED.with(|c| {
        let v = c.get();
        c.set(false);
        v
    })
}

/// Emit a single-line `{"type":"error","id":"...","message":"..."}` JSON
/// line on the IPC stream. Uses `serde_json` so user-controlled error
/// strings (image decoder messages, base64 errors) can't desync the
/// protocol by injecting embedded `"`, `\`, or newline bytes.
pub fn write_error(stdout: &mut impl std::io::Write, id: &str, message: &str) {
    // Active-attempt internal error (echoes TLS attempt_id).
    crate::dense::emit_active_attempt_error(stdout, Some(id), message, "internal", false, false);
}

/// Fail-closed policy for ordinary single-GPU Qwen35 AR when
/// `forward_prefill_batch` / `forward_scratch` returns `Err` (VMM map/growth,
/// allocation, or other HipResult failure). Injected map failure must never
/// panic the daemon or emit a token whose trunk KV write did not commit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QwenArForwardFailAction {
    /// Emit one request-scoped `{"type":"error",...}` and stop the request.
    pub emit_request_error: bool,
    /// Cold-reset uncommitted DN/KV/seq so unload + retry stay safe.
    pub reset_uncommitted_state: bool,
    /// Must stay false: never emit/commit the token whose KV write failed.
    pub emit_failed_token: bool,
    /// Adaptive poison is sticky across request failures.
    pub clear_adaptive_poison: bool,
}

pub fn qwen_ar_forward_fail_action() -> QwenArForwardFailAction {
    QwenArForwardFailAction {
        emit_request_error: true,
        reset_uncommitted_state: true,
        emit_failed_token: false,
        clear_adaptive_poison: false,
    }
}

pub fn qwen_ar_forward_fail_message(phase: &str, err: impl std::fmt::Display) -> String {
    format!("{phase}: {err}")
}

/// Whether a decode-phase cancel of the AR route may keep the live
/// conversation (`production_cancel_epilogue`): the validated configuration is
/// a resident single-GPU Qwen3.5-class bundle without KV compaction,
/// adaptive KV or a speculator (whose drafter state an AR turn does not
/// advance).
pub fn ar_cancel_keeps_committed_prefix(m: &LoadedModel) -> bool {
    m.pp <= 1
        && m.kv_adaptive.is_none()
        && m.speculator.is_none()
        && m.qwen35().is_some_and(|b| b.kv_cache.compact_offset == 0)
}

/// Whether the request renders the whole conversation through the chat template
/// (messages history + a template), as opposed to appending `prompt` to the
/// resident session.
pub(crate) fn full_render_path(has_history: bool, has_template: bool) -> bool {
    has_history && has_template
}

/// The context-full pre-check: reset the resident conversation to make room.
/// Only where a reset can create room: an append path (`prompt` is added to the
/// resident session). A full render holds the whole history in both `seq_pos` and
/// the prompt, so after a cold prefill it occupies the same positions and the
/// reset would only destroy the cache.
pub(crate) fn context_full_resets(
    full_render: bool,
    seq_pos: usize,
    prompt_est: usize,
    max_tokens: usize,
    max_seq: usize,
) -> bool {
    !full_render
        && seq_pos
            .saturating_add(prompt_est)
            .saturating_add(max_tokens)
            > max_seq
}

/// Generation budget clamped to the room left after `used` tokens; with no room
/// left it is returned unchanged so the caller's refusal reports the render that
/// itself does not fit.
pub(crate) fn clamp_generation_to_context(max_tokens: usize, used: usize, cap: usize) -> usize {
    match cap.saturating_sub(used) {
        0 => max_tokens,
        room => max_tokens.min(room),
    }
}

#[cfg(test)]
mod context_guard_tests {
    use super::*;

    #[test]
    fn full_render_never_resets_for_context_full() {
        // 20K-token session, 12K generation ask on a 32K context: the old check
        // wiped the conversation on every tool-result request.
        assert!(!context_full_resets(true, 20_173, 800, 12_288, 32_768));
        // The append path keeps its reset where it can create room.
        assert!(context_full_resets(false, 20_173, 800, 12_288, 32_768));
        // A request that fits never resets.
        assert!(!context_full_resets(false, 1_000, 800, 2_048, 32_768));
        assert!(full_render_path(true, true));
        assert!(!full_render_path(false, true));
        assert!(!full_render_path(true, false));
    }

    #[test]
    fn generation_is_clamped_to_the_remaining_context() {
        assert_eq!(clamp_generation_to_context(12_288, 23_000, 32_768), 9_768);
        assert_eq!(clamp_generation_to_context(2_048, 23_000, 32_768), 2_048);
        // No room: unchanged, so the render is refused through the existing path.
        assert_eq!(clamp_generation_to_context(2_048, 32_768, 32_768), 2_048);
        assert_eq!(clamp_generation_to_context(2_048, 40_000, 32_768), 2_048);
    }
}

pub fn ckpt_interval() -> usize {
    hipfire_config::developer_var("HIPFIRE_CACHE_CKPT_INTERVAL")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2048)
        .max(256)
}

fn qwen35_grammar_enabled(model_path: &str) -> bool {
    hipfire_runtime::prompt_frame::qwen35_grammar_on(
        hipfire_config::developer_var("HIPFIRE_QWEN35_GRAMMAR")
            .ok()
            .as_deref(),
        model_path,
    )
}
pub fn ckpt_max() -> usize {
    hipfire_config::developer_var("HIPFIRE_CACHE_CKPT_MAX")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8)
        .max(1)
}

/// Truncate a checkpoint ring to `keep` slots, freeing the dropped snapshots'
/// GPU buffers (a bare `Vec::truncate` would leak them).
pub fn truncate_checkpoints(
    cks: &mut Vec<(usize, speculative::DeltaNetSnapshot)>,
    keep: usize,
    gpu: &mut rdna_compute::Gpu,
) {
    while cks.len() > keep {
        if let Some((_, snap)) = cks.pop() {
            snap.free_gpu(gpu);
        }
    }
}

/// Exhaustive producer-route identity for one generate turn.
///
/// Selected once at the top of [`generate`] and is the sole authority for
/// dispatch branch choice and tools capability. Precedence matches production:
/// EP (Qwen 5|6 → QwenAr semantic AR over `generate_ep`, which refines MoE vs
/// dense-TP by loaded `EpArch`) / arch short-circuits (Qwen2, DeepSeek4, LFM,
/// Cohere, Maple, Gemma 4, MiniMax, dots) → pp>1 → Qwen/LLaMA DFlash/spec (MTP
/// uses the generic wrapper) → default AR/unknown.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GenerationRoute {
    QwenAr,
    Qwen4Ar,
    Qwen4Spec,
    QwenDflash,
    Qwen2Ar,
    Qwen2Spec,
    Deepseek4Ar,
    Deepseek4Ep,
    Deepseek4Spec,
    CohereAr,
    CohereSpec,
    MapleAr,
    Gemma4Ar,
    MiniMaxAr,
    MiniMaxEp,
    MiniMaxSpec,
    LfmAr,
    LfmSpec,
    RaonAr,
    RaonSpec,
    LlamaAr,
    LlamaSpec,
    GlimmerAr,
    GlimmerSpec,
    InklingAr,
    NemochonkAr,
    PipelineParallel,
    DotsOcr,
    Unknown,
}

impl GenerationRoute {
    /// Every variant — coverage guard for table-driven tests.
    #[allow(dead_code)]
    pub const ALL: &'static [Self] = &[
        Self::QwenAr,
        Self::Qwen4Ar,
        Self::Qwen4Spec,
        Self::QwenDflash,
        Self::Qwen2Ar,
        Self::Qwen2Spec,
        Self::Deepseek4Ar,
        Self::Deepseek4Ep,
        Self::Deepseek4Spec,
        Self::CohereAr,
        Self::CohereSpec,
        Self::MapleAr,
        Self::Gemma4Ar,
        Self::MiniMaxAr,
        Self::MiniMaxEp,
        Self::MiniMaxSpec,
        Self::LfmAr,
        Self::LfmSpec,
        Self::RaonAr,
        Self::RaonSpec,
        Self::LlamaAr,
        Self::LlamaSpec,
        Self::GlimmerAr,
        Self::GlimmerSpec,
        Self::InklingAr,
        Self::NemochonkAr,
        Self::PipelineParallel,
        Self::DotsOcr,
        Self::Unknown,
    ];

    /// Proven semantic-safe producers for non-empty tools.
    /// Exactly: Qwen AR, Qwen4 AR, Qwen4 native MTP, Qwen DFlash/spec, DS4 AR,
    /// DS4 EP, DS4 spec, Glimmer AR, Glimmer spec, Maple AR, Gemma 4, Raon AR
    /// and Raon spec (`generate_raon` / `generate_raon_spec`: the shared
    /// `QwenArSemanticProducer` XML tool router, and the same router over the
    /// committed tokens of the DFlash2 spec loop through the Raon carrier's
    /// `SpecEmit`, tool-call grammar off).
    ///
    /// `Qwen4Spec` runs the same `<tool_call>` router (`Qwen35Emit` via the
    /// Qwen4 carrier) over committed tokens that `Qwen4Ar` runs through
    /// `QwenArSemanticProducer`, with the tool-call grammar forced off so the
    /// greedy verify commits exactly the AR argmax stream (`generate_dflash`).
    ///
    /// `MapleAr` is admitted on the LEGACY contract, not semantic v2: its
    /// carrier keeps `semantic_contract_version: None` (no router-backed
    /// producer on arch 15, and the v2 fold appends token text verbatim, which
    /// would misfile Maple's `<think>` span as content instead of reasoning).
    /// Legacy is a first-class tool carrier — the client fold collects
    /// `{"type":"tool_calls"}` events and releases them on a
    /// `finish_reason == "tool_calls"` terminal. `generate_maple` emits exactly
    /// that, parsing calls with the SAME
    /// `emit_text::extract_tool_calls_from_text` used for `qwen_ar`, because
    /// Maple's vendor template emits the identical
    /// `<tool_call>{json}</tool_call>` shape.
    ///
    /// `Gemma4Ar` is admitted on the same legacy contract. `generate_gemma4`
    /// renders `tools` through the model's embedded template, withholds its
    /// native `<|tool_call>call:NAME{ARGS}<tool_call|>` blocks from the
    /// content stream (`GemmaToolSplitter`), and stages the parsed calls on a
    /// `finish_reason == "tool_calls"` terminal. A load whose template carries
    /// no tool format refuses tools by name instead. The developer-gated EAGLE
    /// branch never serves a tools request, so tools always decode AR.
    ///
    /// `InklingAr` (semantic v2) renders tools through the embedded template
    /// and parses the model's `<|content_invoke_tool_json|>` messages by
    /// token id (`MessageFrameRouter`): each call is validated against the
    /// declared tools when its message closes and released only on a
    /// `finish_reason == "tool_calls"` terminal; a malformed or truncated
    /// call fails the turn closed.
    ///
    /// `LfmAr` covers both LFM tool callers: LFM2.5-MoE (arch 11) and LFM3
    /// (arch 26). `generate_lfm2moe` withholds the `<|tool_call_start|>` span
    /// and parses Liquid's Pythonic body; `generate_lfm3` withholds the
    /// Qwen3-style `<tool_call><function=…>` span through the same strict
    /// `ToolOutputRouter` that `qwen_ar` uses (LFM3's vendor template emits
    /// exactly that shape). Both are LEGACY-contract routes
    /// (`semantic_contract_version: None`), so calls surface as a
    /// `{"type":"tool_calls"}` event plus a `finish_reason == "tool_calls"`
    /// terminal. `LfmSpec` (arch 11 with a loaded drafter) is deliberately NOT
    /// listed: its speculative producer is `generate_dflash`, whose tool path
    /// is only proven on the Qwen carriers.
    pub const fn supports_tools(self) -> bool {
        matches!(
            self,
            Self::QwenAr
                | Self::Qwen4Ar
                | Self::Qwen4Spec
                | Self::QwenDflash
                | Self::Deepseek4Ar
                | Self::Deepseek4Ep
                | Self::Deepseek4Spec
                | Self::GlimmerAr
                | Self::GlimmerSpec
                | Self::MapleAr
                | Self::RaonAr
                | Self::RaonSpec
                | Self::Gemma4Ar
                | Self::InklingAr
                | Self::LfmAr
        )
    }

    /// Routes that honour OpenAI `stop`: the Qwen3.5-family semantic producers
    /// (single-GPU AR, dense TP and MoE EP via `QwenArSemanticProducer`;
    /// DFlash/MTP via `Qwen35Emit`) and Qwen4 (AR via
    /// `generate_ar_with_forward`'s `QwenArSemanticProducer`, native MTP via
    /// `Qwen35Emit`). Each matches only the answer channel, holds a possible
    /// stop prefix back, and never emits the stop text. `RaonAr` rides the
    /// same `generate_ar_with_forward` producer as Qwen4 AR, and `RaonSpec`
    /// the `Qwen35Emit` matcher like `Qwen4Spec`. `LfmAr` (LFM3 arch 26 and
    /// LFM2.5-MoE arch 11) honours stop through the runtime `StopMatcher` fed
    /// in its host-side decode loop — same hold-back semantics: the stop text
    /// itself is never emitted, and a held partial tail is flushed as a final
    /// token event on a natural stop. Every other route would ignore `stop`
    /// or leak it, so `generate` refuses it.
    pub const fn supports_stop(self) -> bool {
        matches!(
            self,
            Self::QwenAr
                | Self::Qwen4Ar
                | Self::Qwen4Spec
                | Self::QwenDflash
                | Self::RaonAr
                | Self::RaonSpec
                | Self::LfmAr
                | Self::NemochonkAr
        )
    }

    /// Routes that honour the vLLM-compatible `min_tokens`: exactly the routes
    /// that honour `stop`, because both ride the same producers (the
    /// `QwenArSemanticProducer` of AR and the `Qwen35Emit` of speculative
    /// decode), whose EOS and stop sequences `min_tokens` holds inactive.
    /// Every other route would ignore it, so `generate` refuses it.
    pub const fn supports_min_tokens(self) -> bool {
        self.supports_stop()
    }

    /// Routes whose fall-through into `generate`'s generic AR body must take
    /// the Qwen3.5 branch (cumulative KV + DeltaNet state on a
    /// `Qwen35Bundle`). Both Qwen routes get there: `QwenAr`, and
    /// `QwenDflash` when `generate_dflash` declines the request (prompt +
    /// max_tokens over the drafter's ctx capacity) and falls back to AR. Only
    /// the Qwen3.5 carrier (arch 5|6) declares Qwen DFlash caps, so no other
    /// arch reaches these routes.
    pub const fn runs_qwen35_ar_body(self) -> bool {
        matches!(self, Self::QwenAr | Self::QwenDflash)
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::QwenAr => "qwen_ar",
            Self::Qwen4Ar => "qwen4_ar",
            Self::Qwen4Spec => "qwen4_spec",
            Self::QwenDflash => "qwen_dflash",
            Self::Qwen2Ar => "qwen2_ar",
            Self::Qwen2Spec => "qwen2_spec",
            Self::Deepseek4Ar => "deepseek4_ar",
            Self::Deepseek4Ep => "deepseek4_ep",
            Self::Deepseek4Spec => "deepseek4_spec",
            Self::CohereAr => "cohere_ar",
            Self::CohereSpec => "cohere_spec",
            Self::MapleAr => "maple_ar",
            Self::Gemma4Ar => "gemma4_ar",
            Self::MiniMaxAr => "minimax_ar",
            Self::MiniMaxEp => "minimax_ep",
            Self::MiniMaxSpec => "minimax_spec",
            Self::LfmAr => "lfm_ar",
            Self::LfmSpec => "lfm_spec",
            Self::LlamaAr => "llama_ar",
            Self::RaonAr => "raon_ar",
            Self::RaonSpec => "raon_spec",
            Self::LlamaSpec => "llama_spec",
            Self::GlimmerAr => "glimmer_ar",
            Self::GlimmerSpec => "glimmer_spec",
            Self::InklingAr => "inkling_ar",
            Self::NemochonkAr => "nemochonk_ar",
            Self::PipelineParallel => "pipeline_parallel",
            Self::DotsOcr => "dots_ocr",
            Self::Unknown => "unknown",
        }
    }
}

/// Parse a generate message's OpenAI `stop` field (string or array form).
/// An invalid value emits one correlated `validation` error and returns `None`;
/// the caller skips the request.
pub fn stop_or_reject(
    stdout: &mut impl Write,
    id: &str,
    msg: &serde_json::Value,
) -> Option<Vec<String>> {
    match hipfire_runtime::stop_sequence::parse_stop_field(msg.get("stop")) {
        Ok(stops) => Some(stops),
        Err(message) => {
            crate::dense::emit_active_attempt_error(
                stdout,
                Some(id),
                &message,
                "validation",
                false,
                false,
            );
            let _ = stdout.flush();
            None
        }
    }
}
/// Parse the request's vLLM-compatible `min_tokens` against `max_tokens`. An
/// invalid value (not a non-negative integer, or above `max_tokens`) emits one
/// correlated `validation` error and returns `None`; the caller skips the
/// request.
pub fn min_tokens_or_reject(
    stdout: &mut impl Write,
    id: &str,
    msg: &serde_json::Value,
    max_tokens: usize,
) -> Option<usize> {
    match hipfire_runtime::stop_sequence::parse_min_tokens_field(msg.get("min_tokens"), max_tokens)
    {
        Ok(min_tokens) => Some(min_tokens),
        Err(message) => {
            crate::dense::emit_active_attempt_error(
                stdout,
                Some(id),
                &message,
                "validation",
                false,
                false,
            );
            let _ = stdout.flush();
            None
        }
    }
}
/// Terminal kind used by the production route adapter registry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouteTerminal {
    Done,
    Error,
    Cancel,
}

/// Terminal payload accepted by every production route adapter. The borrowed
/// payload keeps the adapter seam allocation-free for normal done/error paths.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouteTerminalEvent<'a> {
    Done {
        pending: Option<&'a serde_json::Value>,
    },
    Error {
        id: Option<&'a str>,
        message: Option<&'a str>,
        class: &'a str,
        retryable: bool,
        rolled_back: bool,
    },
    Cancel {
        completion_tokens: usize,
        /// The G12 engine loop served the request (a declined one ran legacy).
        engine: bool,
    },
}

pub type RouteStartAdapter = fn(&mut dyn Write, &str, bool);
pub type RouteTerminalAdapter =
    for<'a> fn(&mut dyn Write, &str, u64, RouteTerminalEvent<'a>) -> TerminalEmitOutcome;

thread_local! {
    /// A route can fall through from speculative capacity checks into AR.
    /// Keep the start edge one-shot per `(id, attempt)` so a producer adapter
    /// can be installed at both boundaries without duplicating `gen_start`.
    static ROUTE_START_LATCH: RefCell<HashSet<(String, u64)>> = RefCell::new(HashSet::new());
    static ACTIVE_GENERATION_ROUTE: Cell<Option<GenerationRoute>> =
        const { Cell::new(None) };
}

fn claim_route_start(id: &str, attempt: u64) -> bool {
    ROUTE_START_LATCH.with(|latch| latch.borrow_mut().insert((id.to_owned(), attempt)))
}

fn release_route_start(id: &str, attempt: u64) {
    ROUTE_START_LATCH.with(|latch| {
        latch.borrow_mut().remove(&(id.to_owned(), attempt));
    });
}
/// Set the route used by route-aware production terminal wrappers for the
/// current generation thread.
pub fn set_generation_route(route: GenerationRoute) {
    ACTIVE_GENERATION_ROUTE.with(|active| active.set(Some(route)));
}

/// Clear the producer route after a terminal event. Batch drivers do not own
/// a [`GenerationRouteScope`], so terminal wrappers must release both the
/// active route and its per-request start latch themselves.
fn clear_generation_route() {
    ACTIVE_GENERATION_ROUTE.with(|active| active.set(None));
}

/// Request-owned route/latch guard.
///
/// The route is thread-local because producer helpers do not all receive the
/// selected route explicitly. Keep the previous value so nested producers and
/// standalone entry points cannot erase an outer request's route when they
/// return. The start latch is still keyed to the exact attempt captured on
/// entry; dropping one guard never clears another request's latch.
///
/// The scope also owns the request's `prefill_progress` target
/// ([`hipfire_runtime::prefill_progress::scope`]), so prompt-prefill loops in
/// crates without the request writer can `report` progress for this
/// `(id, attempt)`.
pub struct GenerationRouteScope {
    id: String,
    attempt: u64,
    previous_route: Option<GenerationRoute>,
    _prefill_progress: hipfire_runtime::prefill_progress::Scope,
}

impl GenerationRouteScope {
    pub fn enter(route: GenerationRoute, id: &str) -> Self {
        let previous_route = active_generation_route();
        set_generation_route(route);
        let attempt = active_attempt_id();
        Self {
            id: id.to_owned(),
            attempt,
            previous_route,
            _prefill_progress: hipfire_runtime::prefill_progress::scope(id, Some(attempt)),
        }
    }
}

impl Drop for GenerationRouteScope {
    fn drop(&mut self) {
        release_route_start(&self.id, self.attempt);
        ACTIVE_GENERATION_ROUTE.with(|active| active.set(self.previous_route));
    }
}

pub fn active_generation_route() -> Option<GenerationRoute> {
    ACTIVE_GENERATION_ROUTE.with(Cell::get)
}

/// Concrete start/terminal pair for one selected generation route.
#[derive(Clone, Copy)]
pub struct GenerationRouteAdapter {
    pub route: GenerationRoute,
    pub start: RouteStartAdapter,
    pub terminal: RouteTerminalAdapter,
}

impl GenerationRouteAdapter {
    /// Emit the default route start used by route-cardinality tests.
    pub fn emit_start(self, output: &mut dyn Write, id: &str) {
        self.emit_start_with(output, id, false);
    }

    /// Emit a route start from a real producer. The latch lives in the
    /// production adapter so fallback paths cannot write a second `gen_start`.
    pub fn emit_start_with(self, output: &mut dyn Write, id: &str, started_in_think: bool) {
        if claim_route_start(id, active_attempt_id()) {
            (self.start)(output, id, started_in_think);
        }
    }

    /// Compact route-only terminal used by the exhaustive barrier test.
    pub fn emit_terminal(
        self,
        output: &mut dyn Write,
        id: &str,
        attempt: u64,
        terminal: RouteTerminal,
    ) -> bool {
        let event = match terminal {
            RouteTerminal::Done => RouteTerminalEvent::Done { pending: None },
            RouteTerminal::Error => RouteTerminalEvent::Error {
                id: Some(id),
                message: None,
                class: "internal",
                retryable: false,
                rolled_back: true,
            },
            RouteTerminal::Cancel => RouteTerminalEvent::Cancel {
                completion_tokens: 0,
                engine: false,
            },
        };
        self.emit_terminal_event(output, id, attempt, event)
    }

    pub fn emit_done(
        self,
        output: &mut dyn Write,
        id: &str,
        attempt: u64,
        pending: &serde_json::Value,
    ) -> bool {
        self.emit_terminal_event(
            output,
            id,
            attempt,
            RouteTerminalEvent::Done {
                pending: Some(pending),
            },
        )
    }

    pub fn emit_error(
        self,
        output: &mut dyn Write,
        id: Option<&str>,
        attempt: u64,
        message: &str,
        class: &str,
        retryable: bool,
        rolled_back: bool,
    ) -> bool {
        self.emit_terminal_event(
            output,
            id.unwrap_or(""),
            attempt,
            RouteTerminalEvent::Error {
                id,
                message: Some(message),
                class,
                retryable,
                rolled_back,
            },
        )
    }

    pub fn emit_cancel(
        self,
        output: &mut dyn Write,
        id: &str,
        attempt: u64,
        completion_tokens: usize,
        engine: bool,
    ) -> bool {
        self.emit_terminal_event(
            output,
            id,
            attempt,
            RouteTerminalEvent::Cancel {
                completion_tokens,
                engine,
            },
        )
    }

    fn emit_terminal_event(
        self,
        output: &mut dyn Write,
        id: &str,
        attempt: u64,
        event: RouteTerminalEvent<'_>,
    ) -> bool {
        let outcome = (self.terminal)(output, id, attempt, event);
        if outcome.claimed() {
            release_route_start(id, attempt);
        }
        outcome.delivered()
    }
}

fn emit_route_terminal(
    output: &mut dyn Write,
    id: &str,
    _attempt: u64,
    event: RouteTerminalEvent<'_>,
    route: GenerationRoute,
) -> TerminalEmitOutcome {
    let mut buffer = Vec::new();
    let staged = match event {
        RouteTerminalEvent::Done {
            pending: Some(pending),
        } => emit_staged_terminal_done_outcome(&mut buffer, pending),
        RouteTerminalEvent::Done { pending: None } => {
            let pending = serde_json::json!({
                "type": "done",
                "id": id,
                "attempt_id": active_attempt_id(),
                "finish_reason": "stop",
            });
            emit_staged_terminal_done_outcome(&mut buffer, &pending)
        }
        RouteTerminalEvent::Error {
            id: event_id,
            message,
            class,
            retryable,
            rolled_back,
        } => {
            let fallback;
            let message = match message {
                Some(message) => message,
                None => {
                    fallback = format!("{} terminal error", route.name());
                    &fallback
                }
            };
            emit_active_attempt_error_outcome(
                &mut buffer,
                event_id,
                message,
                class,
                retryable,
                rolled_back,
            )
        }
        RouteTerminalEvent::Cancel {
            completion_tokens,
            engine,
        } => {
            let loop_name = if engine { "engine" } else { "legacy" };
            emit_qwen_ar_cancelled_outcome(&mut buffer, id, completion_tokens, loop_name)
        }
    };
    if !staged.delivered() {
        return staged;
    }
    if output.write_all(&buffer).is_err() {
        return staged.with_delivery(false);
    }
    staged.with_delivery(output.flush().is_ok())
}

macro_rules! define_route_start {
    ($name:ident, $arch:expr) => {
        fn $name(output: &mut dyn Write, id: &str, started_in_think: bool) {
            let mut buffer = Vec::new();
            emit_gen_start(
                &mut buffer,
                id,
                started_in_think,
                gen_start_contract_version_for_arch($arch),
            );
            let _ = output.write_all(&buffer);
            let _ = output.flush();
        }
    };
}

macro_rules! define_route_terminal {
    ($name:ident, $route:expr) => {
        fn $name(
            output: &mut dyn Write,
            id: &str,
            attempt: u64,
            event: RouteTerminalEvent<'_>,
        ) -> TerminalEmitOutcome {
            emit_route_terminal(output, id, attempt, event, $route)
        }
    };
}

define_route_start!(qwen_ar_route_start, 5);
define_route_start!(qwen4_ar_route_start, 16);
define_route_start!(qwen4_spec_route_start, 16);

define_route_start!(qwen_dflash_route_start, 5);
define_route_start!(qwen2_ar_route_start, 7);
define_route_start!(qwen2_spec_route_start, 7);
define_route_start!(deepseek4_ar_route_start, 9);
fn deepseek4_ep_route_start(output: &mut dyn Write, id: &str, started_in_think: bool) {
    let mut buffer = Vec::new();
    crate::qwen::emit_ds4_ep_gen_start(
        &mut buffer,
        id,
        if started_in_think {
            ThinkMode::Low
        } else {
            ThinkMode::NonThink
        },
    );
    let _ = output.write_all(&buffer);
    let _ = output.flush();
}
define_route_start!(deepseek4_spec_route_start, 9);
define_route_start!(cohere_ar_route_start, 12);
define_route_start!(cohere_spec_route_start, 12);
define_route_start!(maple_ar_route_start, 15);
define_route_start!(gemma4_ar_route_start, 13);
define_route_start!(minimax_ar_route_start, 10);
define_route_start!(minimax_ep_route_start, 10);
define_route_start!(minimax_spec_route_start, 10);
define_route_start!(lfm_ar_route_start, 11);
define_route_start!(lfm_spec_route_start, 11);
define_route_start!(raon_ar_route_start, 19);
define_route_start!(raon_spec_route_start, 19);
define_route_start!(llama_ar_route_start, 0);
define_route_start!(llama_spec_route_start, 0);
define_route_start!(glimmer_ar_route_start, 14);
define_route_start!(glimmer_spec_route_start, 14);
define_route_start!(inkling_ar_route_start, 24);
define_route_start!(nemochonk_ar_route_start, 27);
define_route_start!(pipeline_parallel_route_start, 5);
define_route_start!(dots_ocr_route_start, 8);
define_route_start!(unknown_route_start, 255);

define_route_terminal!(qwen_ar_route_terminal, GenerationRoute::QwenAr);
define_route_terminal!(qwen4_ar_route_terminal, GenerationRoute::Qwen4Ar);
define_route_terminal!(qwen4_spec_route_terminal, GenerationRoute::Qwen4Spec);

define_route_terminal!(qwen_dflash_route_terminal, GenerationRoute::QwenDflash);
define_route_terminal!(qwen2_ar_route_terminal, GenerationRoute::Qwen2Ar);
define_route_terminal!(qwen2_spec_route_terminal, GenerationRoute::Qwen2Spec);
define_route_terminal!(deepseek4_ar_route_terminal, GenerationRoute::Deepseek4Ar);
define_route_terminal!(deepseek4_ep_route_terminal, GenerationRoute::Deepseek4Ep);
define_route_terminal!(
    deepseek4_spec_route_terminal,
    GenerationRoute::Deepseek4Spec
);
define_route_terminal!(cohere_ar_route_terminal, GenerationRoute::CohereAr);
define_route_terminal!(cohere_spec_route_terminal, GenerationRoute::CohereSpec);
define_route_terminal!(maple_ar_route_terminal, GenerationRoute::MapleAr);
define_route_terminal!(gemma4_ar_route_terminal, GenerationRoute::Gemma4Ar);
define_route_terminal!(minimax_ar_route_terminal, GenerationRoute::MiniMaxAr);
define_route_terminal!(minimax_ep_route_terminal, GenerationRoute::MiniMaxEp);
define_route_terminal!(minimax_spec_route_terminal, GenerationRoute::MiniMaxSpec);
define_route_terminal!(lfm_ar_route_terminal, GenerationRoute::LfmAr);
define_route_terminal!(lfm_spec_route_terminal, GenerationRoute::LfmSpec);
define_route_terminal!(raon_ar_route_terminal, GenerationRoute::RaonAr);
define_route_terminal!(raon_spec_route_terminal, GenerationRoute::RaonSpec);
define_route_terminal!(llama_ar_route_terminal, GenerationRoute::LlamaAr);
define_route_terminal!(llama_spec_route_terminal, GenerationRoute::LlamaSpec);
define_route_terminal!(glimmer_ar_route_terminal, GenerationRoute::GlimmerAr);
define_route_terminal!(glimmer_spec_route_terminal, GenerationRoute::GlimmerSpec);
define_route_terminal!(inkling_ar_route_terminal, GenerationRoute::InklingAr);
define_route_terminal!(nemochonk_ar_route_terminal, GenerationRoute::NemochonkAr);
define_route_terminal!(
    pipeline_parallel_route_terminal,
    GenerationRoute::PipelineParallel
);
define_route_terminal!(dots_ocr_route_terminal, GenerationRoute::DotsOcr);
define_route_terminal!(unknown_route_terminal, GenerationRoute::Unknown);

/// Return the concrete lifecycle producer adapter for every route in
/// `GenerationRoute::ALL`. `None` is reserved for future variants.
pub fn generation_route_adapter(route: GenerationRoute) -> Option<GenerationRouteAdapter> {
    let adapter = match route {
        GenerationRoute::QwenAr => GenerationRouteAdapter {
            route,
            start: qwen_ar_route_start,
            terminal: qwen_ar_route_terminal,
        },
        GenerationRoute::Qwen4Ar => GenerationRouteAdapter {
            route,
            start: qwen4_ar_route_start,
            terminal: qwen4_ar_route_terminal,
        },
        GenerationRoute::Qwen4Spec => GenerationRouteAdapter {
            route,
            start: qwen4_spec_route_start,
            terminal: qwen4_spec_route_terminal,
        },

        GenerationRoute::QwenDflash => GenerationRouteAdapter {
            route,
            start: qwen_dflash_route_start,
            terminal: qwen_dflash_route_terminal,
        },
        GenerationRoute::Qwen2Ar => GenerationRouteAdapter {
            route,
            start: qwen2_ar_route_start,
            terminal: qwen2_ar_route_terminal,
        },
        GenerationRoute::Qwen2Spec => GenerationRouteAdapter {
            route,
            start: qwen2_spec_route_start,
            terminal: qwen2_spec_route_terminal,
        },
        GenerationRoute::Deepseek4Ar => GenerationRouteAdapter {
            route,
            start: deepseek4_ar_route_start,
            terminal: deepseek4_ar_route_terminal,
        },
        GenerationRoute::Deepseek4Ep => GenerationRouteAdapter {
            route,
            start: deepseek4_ep_route_start,
            terminal: deepseek4_ep_route_terminal,
        },
        GenerationRoute::Deepseek4Spec => GenerationRouteAdapter {
            route,
            start: deepseek4_spec_route_start,
            terminal: deepseek4_spec_route_terminal,
        },
        GenerationRoute::CohereAr => GenerationRouteAdapter {
            route,
            start: cohere_ar_route_start,
            terminal: cohere_ar_route_terminal,
        },
        GenerationRoute::CohereSpec => GenerationRouteAdapter {
            route,
            start: cohere_spec_route_start,
            terminal: cohere_spec_route_terminal,
        },
        GenerationRoute::Gemma4Ar => GenerationRouteAdapter {
            route,
            start: gemma4_ar_route_start,
            terminal: gemma4_ar_route_terminal,
        },
        GenerationRoute::MapleAr => GenerationRouteAdapter {
            route,
            start: maple_ar_route_start,
            terminal: maple_ar_route_terminal,
        },
        GenerationRoute::MiniMaxAr => GenerationRouteAdapter {
            route,
            start: minimax_ar_route_start,
            terminal: minimax_ar_route_terminal,
        },
        GenerationRoute::MiniMaxEp => GenerationRouteAdapter {
            route,
            start: minimax_ep_route_start,
            terminal: minimax_ep_route_terminal,
        },
        GenerationRoute::MiniMaxSpec => GenerationRouteAdapter {
            route,
            start: minimax_spec_route_start,
            terminal: minimax_spec_route_terminal,
        },
        GenerationRoute::LfmAr => GenerationRouteAdapter {
            route,
            start: lfm_ar_route_start,
            terminal: lfm_ar_route_terminal,
        },
        GenerationRoute::LfmSpec => GenerationRouteAdapter {
            route,
            start: lfm_spec_route_start,
            terminal: lfm_spec_route_terminal,
        },
        GenerationRoute::RaonAr => GenerationRouteAdapter {
            route,
            start: raon_ar_route_start,
            terminal: raon_ar_route_terminal,
        },
        GenerationRoute::RaonSpec => GenerationRouteAdapter {
            route,
            start: raon_spec_route_start,
            terminal: raon_spec_route_terminal,
        },
        GenerationRoute::LlamaAr => GenerationRouteAdapter {
            route,
            start: llama_ar_route_start,
            terminal: llama_ar_route_terminal,
        },
        GenerationRoute::LlamaSpec => GenerationRouteAdapter {
            route,
            start: llama_spec_route_start,
            terminal: llama_spec_route_terminal,
        },
        GenerationRoute::GlimmerAr => GenerationRouteAdapter {
            route,
            start: glimmer_ar_route_start,
            terminal: glimmer_ar_route_terminal,
        },
        GenerationRoute::GlimmerSpec => GenerationRouteAdapter {
            route,
            start: glimmer_spec_route_start,
            terminal: glimmer_spec_route_terminal,
        },
        GenerationRoute::InklingAr => GenerationRouteAdapter {
            route,
            start: inkling_ar_route_start,
            terminal: inkling_ar_route_terminal,
        },
        GenerationRoute::NemochonkAr => GenerationRouteAdapter {
            route,
            start: nemochonk_ar_route_start,
            terminal: nemochonk_ar_route_terminal,
        },
        GenerationRoute::PipelineParallel => GenerationRouteAdapter {
            route,
            start: pipeline_parallel_route_start,
            terminal: pipeline_parallel_route_terminal,
        },
        GenerationRoute::DotsOcr => GenerationRouteAdapter {
            route,
            start: dots_ocr_route_start,
            terminal: dots_ocr_route_terminal,
        },
        GenerationRoute::Unknown => GenerationRouteAdapter {
            route,
            start: unknown_route_start,
            terminal: unknown_route_terminal,
        },
    };
    Some(adapter)
}

fn production_route_adapter(route: GenerationRoute) -> GenerationRouteAdapter {
    generation_route_adapter(route)
        .unwrap_or_else(|| unreachable!("missing production adapter for {}", route.name()))
}

pub fn emit_generation_start(
    route: GenerationRoute,
    output: &mut dyn Write,
    id: &str,
    started_in_think: bool,
) {
    set_generation_route(route);
    production_route_adapter(route).emit_start_with(output, id, started_in_think);
}

pub fn emit_generation_done(
    route: GenerationRoute,
    output: &mut dyn Write,
    id: &str,
    pending: &serde_json::Value,
) -> bool {
    let delivered =
        production_route_adapter(route).emit_done(output, id, active_attempt_id(), pending);
    clear_generation_route();
    delivered
}
pub fn emit_generation_done_value(
    route: GenerationRoute,
    output: &mut dyn Write,
    pending: &serde_json::Value,
) -> bool {
    let id = pending
        .get("id")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    emit_generation_done(route, output, id, pending)
}

pub fn emit_generation_error(
    route: GenerationRoute,
    output: &mut dyn Write,
    id: Option<&str>,
    message: &str,
    class: &str,
    retryable: bool,
    rolled_back: bool,
) -> bool {
    let delivered = production_route_adapter(route).emit_error(
        output,
        id,
        active_attempt_id(),
        message,
        class,
        retryable,
        rolled_back,
    );
    clear_generation_route();
    delivered
}

pub fn emit_generation_cancel(
    route: GenerationRoute,
    output: &mut dyn Write,
    id: &str,
    completion_tokens: usize,
) -> bool {
    emit_route_cancel(route, output, id, completion_tokens, false)
}

/// [`emit_generation_cancel`] for a request the G12 engine loop served: its
/// aborted `done` says `loop: engine`.
pub fn emit_engine_cancel(
    route: GenerationRoute,
    output: &mut dyn Write,
    id: &str,
    completion_tokens: usize,
) -> bool {
    emit_route_cancel(route, output, id, completion_tokens, true)
}

fn emit_route_cancel(
    route: GenerationRoute,
    output: &mut dyn Write,
    id: &str,
    completion_tokens: usize,
    engine: bool,
) -> bool {
    let delivered = production_route_adapter(route).emit_cancel(
        output,
        id,
        active_attempt_id(),
        completion_tokens,
        engine,
    );
    clear_generation_route();
    delivered
}

pub fn emit_active_route_error(
    output: &mut dyn Write,
    id: Option<&str>,
    message: &str,
    class: &str,
    retryable: bool,
    rolled_back: bool,
) {
    if let Some(route) = active_generation_route() {
        emit_generation_error(route, output, id, message, class, retryable, rolled_back);
    } else {
        let mut buffer = Vec::new();
        hipfire_engine::emit::emit_active_attempt_error(
            &mut buffer,
            id,
            message,
            class,
            retryable,
            rolled_back,
        );
        let _ = output.write_all(&buffer);
    }
}

pub fn emit_active_route_done(output: &mut dyn Write, id: &str, pending: &serde_json::Value) {
    if let Some(route) = active_generation_route() {
        emit_generation_done(route, output, id, pending);
    } else {
        let mut buffer = Vec::new();
        emit_staged_terminal_done(&mut buffer, pending);
        let _ = output.write_all(&buffer);
    }
}
pub fn emit_active_route_done_value(output: &mut dyn Write, pending: &serde_json::Value) {
    let id = pending
        .get("id")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    emit_active_route_done(output, id, pending);
}

pub fn emit_active_route_cancel(output: &mut dyn Write, id: &str, completion_tokens: usize) {
    if let Some(route) = active_generation_route() {
        emit_generation_cancel(route, output, id, completion_tokens);
    } else {
        let mut buffer = Vec::new();
        emit_qwen_ar_cancelled(&mut buffer, id, completion_tokens);
        let _ = output.write_all(&buffer);
    }
}

/// Pure inputs for [`select_generation_route`]. No GPU/env side effects.
#[derive(Debug, Clone, Copy)]
pub struct GenerationRouteInputs {
    pub arch_id: u32,
    pub ep: bool,
    /// EP-shaped topology that is actually a dense tensor-parallel trunk
    /// (`EpArch::Qwen35DenseTp`), the one mesh route that carries a drafter.
    /// The generic mesh-executor route (`EpArch::Qwen35MeshTp`) carries none
    /// (no MTP/DFlash/n-gram), so it stays `false` and serves on the EP AR arm.
    pub dense_tp: bool,
    pub pp: usize,
    pub has_speculator: bool,
    pub speculator_is_mtp: bool,
    /// The loaded speculator is the shared DFlash2 drafter (`name() ==
    /// "dflash2"`), the one non-MTP speculator a Qwen4 load admits.
    pub speculator_is_dflash2: bool,
    /// The loaded speculator reproduces AR under non-neutral penalties
    /// ([`hipfire_runtime::spec::Speculator::supports_penalties`]). Only the
    /// Raon route reads it today: a penalized request stays on that arch's
    /// AR producer unless the speculator penalizes its verify rows.
    pub speculator_supports_penalties: bool,
    pub deepseek4_spec_requested: bool,
    pub ngram_can_sample: bool,
    pub temp: f32,
    pub user_explicit_sampling: bool,
    pub min_p: Option<f32>,
    /// At least one repeat/presence/frequency penalty is non-neutral. Native
    /// MTP verifiers apply them (Qwen4: sampled only; Qwen3.x: sampled and
    /// greedy); DFlash verifiers (greedy, sampled chain, selector chain) do not
    /// implement these controls and must use AR.
    pub nonneutral_penalties: bool,
    pub force_ar_chat: bool,
    /// The speculator's `supports_temp_verify()`: its verify is
    /// distribution-correct at temp>0. Alone (no chain nucleus) it marks a
    /// temperature-only verify (target-generic DFlash naive chain sampling),
    /// which refuses user-explicit non-temperature controls.
    pub supports_temp_verify: bool,
    /// Speculator applies faithful top_p/top_k on the sampled chain path
    /// (DFlash2 candidate-selector). When set, chain routing may engage even
    /// though [`Self::supports_temp_verify`] is also true.
    pub supports_chain_nucleus_verify: bool,
    pub kv_adaptive: bool,
}

/// Why a Qwen4 request (`i.arch_id` 16, not EP) decodes AR instead of
/// verifying drafts; `None`: it takes `Qwen4Spec`. One decision for the
/// route and the engine's `spec_to_ar` reason.
///
/// Qwen4 native MTP verifies greedy picks, and sampled requests too when the
/// drafter reports `supports_temp_verify`: speculative rejection sampling
/// against the AR sampler's own distribution (`llama::sample_top_k_p`:
/// temperature, the request's top_k and min_p, top_p; the verifier's target
/// applies the same cuts, so they do not demote the request). At temperature
/// 0 the AR producer reduces to argmax and ignores top_p/top_k/min_p (see
/// `greedy_on_gpu` in `generate_ar_with_forward`), so their presence on the
/// wire must not demote the request: serve forwards top_p/top_k whenever the
/// client or the registry sets one. Sampled verification applies the
/// request's penalties to every target row against the full prompt + emitted
/// history (`hipfire_runtime::spec_sampling::PenaltyHistory`), so a penalized
/// sampled request keeps the MTP route. A penalized greedy request, adaptive
/// KV, or a force-AR switch keeps the request on the ordinary Qwen4 producer
/// (penalize-then-argmax). Qwen4 PP uses the same native driver for greedy
/// requests and for unpenalized sampled Leviathan requests
/// (distribution-exact; `supports_temp_verify` is false under the Q8-EF state
/// gate and, under PP, for `HIPFIRE_MTP_SAMPLED_MODE=naive`, whose draws come
/// from the process-wide sampler: those stay on the PP AR producer).
/// Penalized requests stay on the PP AR producer too: the GPU penalty prepass
/// refuses the mesh. Neither enters the Qwen3.5-only PP route.
///
/// The other Qwen4 speculator is DFlash2 (`--spec dflash`, single card): it
/// verifies greedy picks, or sampled rows with the AR sampler's law
/// (temperature, top_k, top_p, min_p), and applies no token penalties, so a
/// penalized request keeps the AR producer. Any other speculator stays on AR.
pub(crate) fn qwen4_spec_declines(i: &GenerationRouteInputs) -> Option<&'static str> {
    if !i.has_speculator {
        return Some("no speculator is attached");
    }
    if i.force_ar_chat {
        return Some("HIPFIRE_DFLASH_CHAT=0 forces AR");
    }
    if i.kv_adaptive {
        return Some("adaptive KV decodes AR");
    }
    let sampled = i.temp > 1e-6;
    if sampled && !i.supports_temp_verify {
        return Some("the drafter cannot verify this sampled request");
    }
    if i.speculator_is_mtp {
        if i.nonneutral_penalties && i.pp > 1 {
            return Some("a penalized request on a pipeline mesh decodes AR");
        }
        if i.nonneutral_penalties && !sampled {
            return Some("a penalized greedy request decodes AR");
        }
        return None;
    }
    if i.speculator_is_dflash2 {
        if i.pp > 1 {
            return Some("DFlash2 runs on one card");
        }
        if i.nonneutral_penalties {
            return Some("DFlash2 applies no token penalties");
        }
        return None;
    }
    Some("the drafter is neither native MTP nor DFlash2")
}

/// Pure production route selector. Precedence is intentional and exhaustive.
pub fn select_generation_route(i: &GenerationRouteInputs) -> GenerationRoute {
    // 1. Expert-parallel first (before any arch short-circuit). Dense TP is the
    // one mesh topology that carries a speculator — its MTP drafter runs on the
    // replicated rank-0 head and verifies across ranks — so a request it can
    // serve takes the spec route; anything else stays on the EP AR arm, which
    // is the only loop that can drive a sharded trunk.
    if i.ep {
        let dense_tp_mtp = i.dense_tp
            && i.arch_id == 5
            && i.has_speculator
            && i.speculator_is_mtp
            && !i.force_ar_chat
            && !i.kv_adaptive
            && (i.temp <= 1e-6 || i.supports_temp_verify);
        if dense_tp_mtp {
            return GenerationRoute::QwenDflash;
        }
        return match i.arch_id {
            5 | 6 => GenerationRoute::QwenAr,
            9 => GenerationRoute::Deepseek4Ep,
            10 => GenerationRoute::MiniMaxEp,
            // EP on an unregistered arch — still EP-served, not tool-safe.
            _ => GenerationRoute::Unknown,
        };
    }

    // 2. Arch short-circuits (Qwen2, DeepSeek4, LFM, Cohere, MiniMax, dots).
    match i.arch_id {
        16 => {
            return if qwen4_spec_declines(i).is_none() {
                GenerationRoute::Qwen4Spec
            } else {
                GenerationRoute::Qwen4Ar
            };
        }

        7 => {
            let spec_ok = i.has_speculator && (i.temp <= 1e-6 || i.ngram_can_sample);
            return if spec_ok {
                GenerationRoute::Qwen2Spec
            } else {
                GenerationRoute::Qwen2Ar
            };
        }
        9 => {
            let spec_temp_ok = i.temp <= 1e-6 || i.ngram_can_sample;
            // deepseek4: ngram_can_sample mirrors !requires_greedy for ds4 drafters.
            let spec_mode = i.deepseek4_spec_requested && spec_temp_ok && i.has_speculator;
            return if spec_mode {
                GenerationRoute::Deepseek4Spec
            } else {
                GenerationRoute::Deepseek4Ar
            };
        }
        11 => {
            let spec_ok = i.has_speculator && (i.temp <= 1e-6 || i.ngram_can_sample);
            return if spec_ok {
                GenerationRoute::LfmSpec
            } else {
                GenerationRoute::LfmAr
            };
        }
        // LFM3 (arch 26): AR-only (no `SpecTarget` yet) → the LFM AR route.
        26 => {
            return GenerationRoute::LfmAr;
        }
        12 => {
            let spec_ok = i.has_speculator && (i.temp <= 1e-6 || i.ngram_can_sample);
            return if spec_ok {
                GenerationRoute::CohereSpec
            } else {
                GenerationRoute::CohereAr
            };
        }
        // Maple-Preview. No spec variant: `MapleCarrier::caps()` declares no
        // dflash and no MTP, and there is no maple verify path, so a
        // speculator built by the carrier must NOT change the route — an
        // arch-15 turn is always plain AR.
        15 => return GenerationRoute::MapleAr,
        // Raon-1-mini (arch 19). Single-GPU only (no PP/TP/EP, no continuous
        // batching), so the choice is the AR producer or the DFlash2 spec
        // route. The shared DFlash2 drafter (`--spec dflash`, opt-in) verifies
        // greedy picks, or sampled rows with the selector-chain nucleus law,
        // and penalizes every verify row with the generated-only history AR's
        // sampler sees (`Speculator::supports_penalties`), so a penalized
        // request keeps the spec route when the loaded speculator says so:
        // `nonneutral_penalties` counts the card's presence default that the
        // AR producer adds to an unset sampled request
        // (`RaonSampling::penalized_after_defaults`), which is nearly every
        // default request. A speculator without penalties keeps it on AR, as
        // does any other speculator.
        19 => {
            let dflash2_ok = i.speculator_is_dflash2
                && i.pp <= 1
                && (!i.nonneutral_penalties || i.speculator_supports_penalties)
                && (i.temp <= 1e-6 || (i.supports_temp_verify && i.supports_chain_nucleus_verify));
            let spec_ok = i.has_speculator && dflash2_ok && !i.force_ar_chat && !i.kv_adaptive;
            return if spec_ok {
                GenerationRoute::RaonSpec
            } else {
                GenerationRoute::RaonAr
            };
        }
        // Gemma 4. One route: the EAGLE speculator is a developer opt-in
        // (`HIPFIRE_GEMMA4_EAGLE=1`) decided inside `generate_gemma4` after
        // tokenization, and it never takes a tools request, so a tool turn is
        // always the AR producer this route names.
        13 => return GenerationRoute::Gemma4Ar,
        10 => {
            let spec_ok = i.has_speculator && (i.temp <= 1e-6 || i.ngram_can_sample);
            return if spec_ok {
                GenerationRoute::MiniMaxSpec
            } else {
                GenerationRoute::MiniMaxAr
            };
        }
        14 => {
            let dflash2_ok = i.speculator_is_dflash2
                && (i.temp <= 1e-6
                    || (i.supports_temp_verify
                        && i.supports_chain_nucleus_verify
                        && i.min_p.unwrap_or(0.0) <= 0.0));
            let spec_ok = i.has_speculator && (dflash2_ok || i.temp <= 1e-6 || i.ngram_can_sample);
            return if spec_ok {
                GenerationRoute::GlimmerSpec
            } else {
                GenerationRoute::GlimmerAr
            };
        }
        // Inkling-2-Mini (arch 24). One route: plain GPU AR over
        // `forward_decode_gpu`. No spec variant: the carrier admits no
        // drafter/MTP/n-gram, so a speculator must NOT change the route —
        // an arch-24 turn is always plain AR.
        24 => return GenerationRoute::InklingAr,
        // NemoChonk (arch 27). One route: plain AR, no spec variant; a
        // speculator never changes the route.
        27 => return GenerationRoute::NemochonkAr,
        8 => return GenerationRoute::DotsOcr,
        _ => {}
    }

    // 3. Pipeline-parallel.
    if i.pp > 1 {
        return GenerationRoute::PipelineParallel;
    }

    // 4. Qwen / LLaMA DFlash/spec (same gates as production generate body).
    // MTP (speculator.name()=="mtp") shares the generic QwenDflash wrapper.
    // Sampled MTP honors temp>0 including user-explicit sampling and min_p
    // when supports_temp_verify; DFlash keeps temperature-only vs chain gates.
    // A temperature-only verify (supports_temp_verify without chain nucleus:
    // target-generic DFlash naive sampling) refuses user-explicit controls.
    // Selector-chain nucleus shares supports_temp_verify but still takes the
    // sampled chain route (user-explicit top_p/top_k allowed; min_p>0 still
    // blocked — DFlash ignores min_p). A non-selector qwen35 DFlash draft
    // reports no temp verify and samples through the chain route too.
    // Token penalties: native MTP penalizes every verify row (sampled and
    // greedy) on the GPU against the emitted history, so it keeps the route;
    // DFlash verifiers (greedy, sampled chain, selector chain) implement none
    // and send a penalized request to AR instead of dropping the penalties.
    let caps = hipfire_loader::carrier_for(i.arch_id)
        .map(|c| c.caps())
        .unwrap_or_default();
    let dflash_min_p_present = i.min_p.map(|p| p > 0.0).unwrap_or(false);
    let temp_only_route = !i.speculator_is_mtp
        && i.temp > 1e-6
        && i.supports_temp_verify
        && !i.supports_chain_nucleus_verify
        && !i.user_explicit_sampling
        && !i.nonneutral_penalties;
    let chain_sample_route = !i.speculator_is_mtp
        && i.temp > 1e-6
        && (!i.supports_temp_verify || i.supports_chain_nucleus_verify)
        && i.ngram_can_sample
        && !dflash_min_p_present
        && !i.nonneutral_penalties;
    let mtp_sample_route = i.speculator_is_mtp && i.temp > 1e-6 && i.supports_temp_verify;
    let qwen_greedy_route = i.temp <= 1e-6 && (!i.nonneutral_penalties || i.speculator_is_mtp);
    let qwen_dflash_route = caps.is_qwen_dflash()
        && (qwen_greedy_route || temp_only_route || chain_sample_route || mtp_sample_route);
    let llama_dflash_route = caps.is_llama_dflash()
        && ((i.temp <= 1e-6 && !i.nonneutral_penalties) || temp_only_route || chain_sample_route);
    if i.has_speculator
        && !i.force_ar_chat
        && (qwen_dflash_route || llama_dflash_route)
        && !(i.kv_adaptive && caps.spec_excludes_adaptive)
    {
        return if caps.is_llama_dflash() {
            GenerationRoute::LlamaSpec
        } else {
            GenerationRoute::QwenDflash
        };
    }

    // 5. Default AR / unknown.
    if caps.is_qwen_dflash() {
        GenerationRoute::QwenAr
    } else if caps.is_llama_dflash() {
        GenerationRoute::LlamaAr
    } else {
        GenerationRoute::Unknown
    }
}

#[inline]
pub fn llama_prefill_sample_seed(mut seed: u32, token_count: usize, temperature: f32) -> u32 {
    // The legacy sequential prefill sampled after every prompt token. Sampling
    // at temperature=0 does not advance xorshift32; sampled generation advances
    // once per token. Batched prefill only samples the final logits, so advance
    // over the discarded intermediate draws to preserve the final draw + state.
    if temperature > 1e-6 {
        for _ in 1..token_count {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
        }
    }
    seed
}

/// Generic single-device AR body for routes whose architecture supplies only
/// the prefill/token forward callbacks.  Prompt framing and request admission
/// stay with the route selector; this body owns the invariant lifecycle:
/// allocate logits, mutate device state before publishing tokens, roll back on
/// every forward/semantic/terminal failure, and emit exactly one terminal.
#[allow(clippy::too_many_arguments)]
pub fn generate_ar_with_forward<Prefill, Decode, Commit>(
    m: &mut LoadedModel,
    gpu: &mut rdna_compute::Gpu,
    stdout: &mut std::io::Stdout,
    id: &str,
    route: GenerationRoute,
    prompt_tokens: &[u32],
    vocab_size: usize,
    // Ids that end the turn (`generation_config.eos_token_id`); any match
    // stops decode like the filter's `<|im_end|>`/`<|endoftext|>` markers.
    eos_tokens: &[u32],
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
    started_in_think: bool,
    stop: &[String],
    min_tokens: usize,
    tool_protocol_enabled: bool,
    // Prompt tokens the prefill restored rather than computed (reported as
    // `cached_tokens`; prefill tok/s counts only the computed rest).
    cached_tokens: usize,
    // The decode callback penalizes the logits it argmaxes (`None` token)
    // with the request's repeat/presence/frequency penalties over
    // `m.conversation_tokens`, bit-identical to `sampler::sample_cpu`'s
    // penalty stage: a penalized greedy request keeps the GPU argmax route.
    decode_penalizes: bool,
    // Presence/frequency/repeat penalties see only the tokens this request
    // generated (`streamed_tokens`), not the rendered prompt carried in
    // `m.conversation_tokens` (Raon's generation_config contract). `false`
    // keeps the prompt-inclusive history every other AR route uses.
    penalty_generated_only: bool,
    mut forward_chunk: Prefill,
    mut forward_token: Decode,
    // Runs once after the client committed the terminal, before `done`.
    on_commit: Commit,
) where
    Prefill: FnMut(
        &mut LoadedModel,
        &mut rdna_compute::Gpu,
        &[u32],
        &rdna_compute::GpuTensor,
    ) -> Result<(), String>,
    // Runs the token (`None`: the GPU argmax of the logits tensor, as the
    // previous decode left it, penalized first when `decode_penalizes`) and
    // returns it.
    Decode: FnMut(
        &mut LoadedModel,
        &mut rdna_compute::Gpu,
        Option<u32>,
        &rdna_compute::GpuTensor,
    ) -> Result<u32, String>,
    Commit: FnOnce(&mut LoadedModel),
{
    if vocab_size == 0 {
        emit_active_attempt_error(
            stdout,
            Some(id),
            "AR route has zero vocabulary",
            "validation",
            false,
            false,
        );
        return;
    }
    let prompt_logits = match gpu.zeros(&[vocab_size], rdna_compute::DType::F32) {
        Ok(logits) => logits,
        Err(error) => {
            emit_active_attempt_error(
                stdout,
                Some(id),
                &format!("AR prompt logits allocation failed: {error}"),
                "gpu",
                true,
                false,
            );
            return;
        }
    };
    let decode_logits = match gpu.zeros(&[vocab_size], rdna_compute::DType::F32) {
        Ok(logits) => logits,
        Err(error) => {
            let _ = gpu.free_tensor(prompt_logits);
            emit_active_attempt_error(
                stdout,
                Some(id),
                &format!("AR decode logits allocation failed: {error}"),
                "gpu",
                true,
                false,
            );
            return;
        }
    };

    emit_generation_start(route, stdout, id, started_in_think);
    let t0 = Instant::now();
    // The prompt prefill is the only call that may report `prefill_progress`
    // from the arch crates' chunk loops (Qwen4 tiles); the phase ends before
    // the first decode forward.
    let prefill_result = {
        let _prompt_phase = hipfire_runtime::prefill_progress::prompt_phase();
        forward_chunk(m, gpu, prompt_tokens, &prompt_logits)
    };
    if let Err(error) = prefill_result {
        let _ = gpu.free_tensor(prompt_logits);
        let _ = gpu.free_tensor(decode_logits);
        let ep = production_fail_closed_rollback(m, gpu, None, None);
        emit_fail_closed_error(
            stdout,
            Some(id),
            &format!("{} forward_chunk prefill failed: {error}", route.name()),
            "gpu",
            false,
            &ep,
        );
        return;
    }

    let first_logits = gpu.download_f32(&prompt_logits);
    let _ = gpu.free_tensor(prompt_logits);
    let mut logits = match first_logits {
        Ok(logits) => logits,
        Err(error) => {
            let _ = gpu.free_tensor(decode_logits);
            let ep = production_fail_closed_rollback(m, gpu, None, None);
            emit_fail_closed_error(
                stdout,
                Some(id),
                &format!("{} prefill logits download failed: {error}", route.name()),
                "gpu",
                false,
                &ep,
            );
            return;
        }
    };
    m.seq_pos = prompt_tokens.len();
    m.conversation_tokens.extend_from_slice(prompt_tokens);
    let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let t_prefill = Instant::now();
    // Once per request, after prefill and before the first decode forward
    // (and any decode capture/record): map context ahead for the whole
    // `max_tokens` budget (AR: no draft rows). Best effort; the model logs
    // and swallows a failure, leaving on-demand growth.
    match (m.state.as_deref_mut(), m.pp_gpus.as_mut()) {
        (Some(state), Some(gpus)) if state.owns_mesh_lifecycle() => {
            state.map_ahead_for_decode_mesh(gpu, gpus, prompt_tokens.len(), max_tokens, 0)
        }
        (Some(state), _) => state.map_ahead_for_decode(gpu, prompt_tokens.len(), max_tokens, 0),
        (None, _) => {}
    }
    let sampler_config = SamplerConfig {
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
    // The next token when the host already has it; otherwise the decode
    // forward takes it from the GPU argmax of `decode_logits`.
    let mut pending = Some(sampler::sample_cpu(
        &mut logits,
        if penalty_generated_only {
            &[][..]
        } else {
            &m.conversation_tokens[..]
        },
        &sampler_config,
    ));
    // `sample_cpu` reduces to `llama::argmax` here (after its penalty stage,
    // which the decode callback applies on the GPU when `decode_penalizes`):
    // take it on the GPU and read back one index instead of the logits row.
    let greedy_on_gpu = sampler_config.temperature <= 0.0
        && sampler_config.blocked_tokens.is_empty()
        && (decode_penalizes || sampler::PenaltyTable::flags_for(&sampler_config) == 0);
    // User stop sequences gate the answer channel before it is emitted: a
    // stop spanning a token boundary is held back, and the matched text and
    // everything after it never reach the client.
    // `min_tokens` keeps EOS and stops inactive until that many tokens are
    // committed; the decode loop starts empty, so nothing is committed yet.
    let mut semantic =
        QwenArSemanticProducer::new_with_tool_protocol(id, started_in_think, tool_protocol_enabled)
            .with_stop(stop)
            .with_min_tokens(min_tokens, 0);
    let mut streamed_tokens = Vec::new();
    let mut generated = 0usize;
    // Raw bytes of `streamed_tokens`, grown one token at a time.
    let mut stream_bytes: Vec<u8> = Vec::new();
    let mut natural_stop = false;
    // An explicit `max_think_tokens` budget force-closes the think span with
    // the template's own close, which the model then answers after. Same
    // accounting and close as the Qwen4 MTP emitter, so greedy AR and MTP
    // produce the same text.
    let mut think_budget = hipfire_runtime::emit_text::ThinkBudget::new(max_think_tokens);
    // Close tokens still to run; each goes through the decode body below
    // exactly like a sampled token (KV write, commit, classify, stops).
    let mut forced_close = std::collections::VecDeque::new();
    let t_decode = Instant::now();
    // One promotion attempt per request: a refusal (e.g. no free lane) keeps
    // it here for good rather than retrying every token.
    let mut promotion_tried = false;

    while generated < max_tokens {
        if check_abort(id) {
            let ep = production_fail_closed_rollback(m, gpu, None, None);
            let _ = gpu.free_tensor(decode_logits);
            emit_spec_cancel_after_rollback(stdout, id, generated, &ep);
            return;
        }
        // Qwen4 fn-lanes continuous batching: a serve-batched peer is waiting
        // and the daemon granted a permit. Here the next token is picked but
        // neither fed nor streamed, so the request moves into an exact lane
        // that feeds and streams it, instead of the peer waiting for this
        // whole generation. A refusal changes nothing: the same token is fed
        // below. Image contexts stay on the singleton because text-only lanes
        // cannot carry their per-token mRoPE positions.
        if !promotion_tried
            && forced_close.is_empty()
            && greedy_on_gpu
            && !decode_penalizes
            && m.qwen4()
                .is_some_and(|b| b.lanes().is_some() && !b.image_context_active())
        {
            if let Some(permit) = crate::batch::promotion_permit()
                .filter(|p| p.sampling.temp <= 0.0 && crate::batch::promotion_wanted(generated))
            {
                promotion_tried = true;
                // `sample_cpu` is the decode argmax here (greedy, no penalty).
                let seed = match pending {
                    Some(token) => Ok(token),
                    None => gpu.download_f32(&decode_logits).map(|mut row| {
                        sampler::sample_cpu(&mut row, &m.conversation_tokens, &sampler_config)
                    }),
                };
                if let Ok(seed) = seed {
                    pending = Some(seed);
                    let position = m.seq_pos;
                    let promoted = match (
                        m.tokenizer.as_ref(),
                        m.state.as_deref_mut().and_then(|s| {
                            (s as &mut dyn std::any::Any)
                                .downcast_mut::<hipfire_arch_qwen4::bundle::Qwen4Bundle>()
                        }),
                    ) {
                        (Some(tokenizer), Some(bundle)) => crate::batch::promote_qwen4_singleton(
                            gpu,
                            bundle,
                            None,
                            crate::batch::Qwen4Boundary {
                                id,
                                permit,
                                tokenizer,
                                started_in_think,
                                prompt_tokens,
                                emitted: &streamed_tokens,
                                position,
                                seed_token: seed,
                                seed_emitted: false,
                                max_tokens,
                                created_at: t0,
                                prefill_done_at: t_prefill,
                            },
                        ),
                        _ => Err("no qwen4 bundle or tokenizer".to_string()),
                    };
                    match promoted {
                        Ok(promoted) => {
                            // The resident state moved into the lane: drop the
                            // host caches that described it.
                            m.seq_pos = 0;
                            m.conversation_tokens.clear();
                            m.asst_turn_cache.clear();
                            crate::common::free_checkpoints(&mut m.prefill_checkpoints, gpu);
                            crate::common::free_checkpoints(&mut m.dflash_checkpoints, gpu);
                            crate::common::fail_closed_invalidate_graphs_and_replay(gpu);
                            gpu.replay.rearm_after_layout_growth();
                            eprintln!(
                                "[fn-lanes-promote] id={id} promoted from AR singleton at generated={generated} position={position}"
                            );
                            crate::batch::put_promoted_qwen4(promoted);
                            let _ = gpu.free_tensor(decode_logits);
                            return;
                        }
                        Err(e) => eprintln!("[fn-lanes-promote] id={id} stays on AR: {e}"),
                    }
                }
            }
        }
        if let Some(token) = forced_close.pop_front() {
            pending = Some(token);
        }
        let next_token = match forward_token(m, gpu, pending.take(), &decode_logits) {
            Ok(token) => token,
            Err(error) => {
                let _ = gpu.free_tensor(decode_logits);
                let ep = production_fail_closed_rollback(m, gpu, None, None);
                emit_fail_closed_error(
                    stdout,
                    Some(id),
                    &format!("{} forward_token decode failed: {error}", route.name()),
                    "gpu",
                    false,
                    &ep,
                );
                return;
            }
        };

        let elapsed_ms = t0.elapsed().as_millis() as u64;
        let classify = {
            let tokenizer = m.tokenizer.as_ref().unwrap();
            let fed = stream_bytes.len();
            tokenizer.decode_token_bytes_into(next_token, &mut stream_bytes);
            let new_bytes = &stream_bytes[fed..];
            semantic.commit_and_classify(
                stdout,
                next_token,
                || {
                    let position = qwen_ar_raw_commit_token(
                        &mut m.conversation_tokens,
                        &mut streamed_tokens,
                        &mut m.seq_pos,
                        next_token,
                        QwenArRawCommitDisposition::ClassifiedVisible,
                    );
                    (position, new_bytes)
                },
                |position, out| {
                    emit_committed_event(out, id, next_token, position, elapsed_ms);
                },
            )
        };
        let filter_stop = match classify {
            Ok(stop) => stop,
            Err(error) => {
                let _ = gpu.free_tensor(decode_logits);
                let ep = production_fail_closed_rollback(m, gpu, None, None);
                emit_fail_closed_error(
                    stdout,
                    Some(id),
                    &format!("{} semantic classify failed: {error}", route.name()),
                    "validation",
                    false,
                    &ep,
                );
                return;
            }
        };
        generated += 1;
        // `filter_stop` also latches on a user stop-sequence match. An EOS id
        // below `min_tokens` is an ordinary token (`last_stops_active`).
        if filter_stop
            || (semantic.last_stops_active
                && (eos_tokens.contains(&next_token)
                    || m.tokenizer
                        .as_ref()
                        .is_some_and(|tokenizer| tokenizer.is_terminator(next_token))))
        {
            natural_stop = true;
            break;
        }
        match qwen_ar_think_budget_step(
            &mut think_budget,
            &stream_bytes,
            started_in_think,
            m.tokenizer.as_ref().unwrap(),
        ) {
            QwenArThinkBudgetAction::Continue => {}
            QwenArThinkBudgetAction::Close(close) => {
                eprintln!(
                    "[think-cap] id={id} route={} think budget {max_think_tokens} reached at generated={generated}; closing with tokens {close:?}",
                    route.name()
                );
                forced_close.extend(close);
            }
            QwenArThinkBudgetAction::Stop => {
                eprintln!(
                    "[think-cap] id={id} route={} think budget {max_think_tokens} spent again after the forced close; stopping",
                    route.name()
                );
                natural_stop = true;
                break;
            }
        }
        if generated >= max_tokens {
            break;
        }
        if !forced_close.is_empty() {
            // The next forward runs the next close token instead of a sample.
            continue;
        }

        if greedy_on_gpu {
            // The next forward takes the argmax of `decode_logits` itself.
            continue;
        }
        let next_logits = match gpu.download_f32(&decode_logits) {
            Ok(logits) => logits,
            Err(error) => {
                let _ = gpu.free_tensor(decode_logits);
                let ep = production_fail_closed_rollback(m, gpu, None, None);
                emit_fail_closed_error(
                    stdout,
                    Some(id),
                    &format!("{} decode logits download failed: {error}", route.name()),
                    "gpu",
                    false,
                    &ep,
                );
                return;
            }
        };
        logits = next_logits;
        pending = Some(sampler::sample_cpu(
            &mut logits,
            if penalty_generated_only {
                &streamed_tokens[..]
            } else {
                &m.conversation_tokens[..]
            },
            &sampler_config,
        ));
    }

    let hit_length_cap = generated >= max_tokens && !natural_stop;
    let (finish, visible_for_cache) = match semantic.finish(stdout, hit_length_cap) {
        Ok(result) => result,
        Err(error) => {
            let _ = gpu.free_tensor(decode_logits);
            let ep = production_fail_closed_rollback(m, gpu, None, None);
            emit_fail_closed_error(
                stdout,
                Some(id),
                &format!("{} semantic finish failed: {error}", route.name()),
                "validation",
                false,
                &ep,
            );
            return;
        }
    };
    if finish.cause == QwenArTerminalCause::OpenThink {
        // Tells `<|im_end|>` from `<|endoftext|>` (both EOS) in captures.
        eprintln!(
            "[open-think] id={id} route={} model ended the turn inside reasoning; terminal token {:?}",
            route.name(),
            streamed_tokens.last()
        );
    }
    let t_end = Instant::now();
    let total_ms = t_end.duration_since(t0).as_secs_f64() * 1000.0;
    let decode_ms = t_end.duration_since(t_decode).as_secs_f64() * 1000.0;
    let tok_s = if total_ms > 0.0 {
        generated as f64 / (total_ms / 1000.0)
    } else {
        0.0
    };
    let prefill_tok_s = if prefill_ms > 0.0 {
        prompt_tokens.len().saturating_sub(cached_tokens) as f64 / (prefill_ms / 1000.0)
    } else {
        0.0
    };
    let decode_tok_s = if decode_ms > 0.0 {
        generated as f64 / (decode_ms / 1000.0)
    } else {
        0.0
    };
    let mut pending_done = qwen_ar_done_value(
        id,
        finish.finish_reason,
        generated,
        tok_s,
        // Computed prompt tokens; serve adds `cached_tokens` back for usage.
        prompt_tokens.len() - cached_tokens,
        prefill_ms,
        prefill_tok_s,
        decode_tok_s,
        decode_ms,
        prefill_ms,
        cached_tokens,
    );
    stage_terminal_tool_calls(
        &mut pending_done,
        finish.finish_reason,
        &finish.wire_tool_calls,
    );
    let decision = await_client_terminal_commit(stdout, id, &pending_done);
    if decision != ClientTerminalDecision::Commit {
        let ep = production_fail_closed_rollback(m, gpu, None, None);
        let _ = gpu.free_tensor(decode_logits);
        emit_spec_cancel_after_rollback(stdout, id, generated, &ep);
        return;
    }
    on_commit(m);
    // Store the verbatim emitted assistant token span under the same
    // fingerprint / trailer trim / value contract (`qwen_cached_turn_entry`) the
    // MTP route stores, so the next turn of EITHER route splices these exact
    // IDs instead of re-encoding the decoded text. `finish.store_cache` already
    // excludes stop-sequence and malformed terminals, truncated tool routers,
    // and completed calls hidden by length/open-think; length-capped call-less
    // bodies store. A client abort returned above.
    let cache_action = qwen_ar_cache_action(&finish, &visible_for_cache);
    if cache_action.store {
        let tok = m.tokenizer.as_ref().unwrap();
        let im_end = tok.encode("<|im_end|>");
        let im_end_token = if im_end.len() == 1 {
            Some(im_end[0])
        } else {
            None
        };
        let nl_set: std::collections::HashSet<u32> = tok.encode("\n").into_iter().collect();
        let cached_seq =
            crate::qwen::qwen_dflash_cache_seq(&streamed_tokens, im_end_token, &nl_set);
        let _ = apply_turn_cache_action(
            |fp, seq| {
                m.asst_turn_cache.insert(
                    fp,
                    crate::qwen::qwen_cached_turn_entry(tok, seq, started_in_think),
                );
            },
            &cache_action,
            cached_seq,
        );
    }
    let _ = gpu.free_tensor(decode_logits);
    emit_active_route_done_value(stdout, &pending_done);
}

#[allow(clippy::too_many_arguments)]
pub fn generate(
    m: &mut LoadedModel,
    gpu: &mut rdna_compute::Gpu,
    stdout: &mut std::io::Stdout,
    id: &str,
    prompt: &str,
    system_prompt: Option<&str>,
    // Whether the request EXPLICITLY set a non-temperature sampling control
    // (top_p/top_k/min_p/penalties). Gates temp>0 spec routing: explicit controls
    // force the AR sampler (a temperature-only spec verify can only honor temperature).
    user_explicit_sampling: bool,
    temp: f32,
    top_p: f32,
    top_k: Option<u32>,
    min_p: Option<f32>,
    // CACTUS acceptance-boost δ (0 = lossless). Request opt-in; applies only to a
    // CACTUS-capable sampled verify (deepseek4 DSpark / qwen35 DFlash).
    cactus_delta: f32,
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
    think_mode: ThinkMode,
    stop: &[String],
    min_tokens: usize,
    reasoning_effort: Option<&str>,
    enable_thinking: bool,
    // `Some(k)` emits OpenAI logprobs with k candidates per token. `None` is the
    // default and leaves every token envelope byte-identical to before.
    logprobs_top_k: Option<usize>,
    // Per-request sampler seed for both the GPU xorshift stream and the
    // process-global CPU fallback sampler. The caller derives it via
    // hipfire-engine::request_seed_for (explicit wire `seed` wins, else
    // attempt-key + counter entropy) so two requests with the same prompt
    // no longer replay the identical draw sequence at temp>0.
    request_seed: u32,
) {
    // Whole-request PLE serving guard (Qwen4 with PLE rows; `None` otherwise):
    // every route below (Qwen4 AR, native MTP, the spec-capacity fallthrough)
    // prefills and decodes under it, and it drops on every return, error and
    // unwind, so a caller outside the daemon is covered too.
    let _ple_serving = m.ple_serving_guard();
    // ── Producer-route authority (Task 6) ──────────────────────────────
    // Resolve the selected generation route BEFORE sampler RNG reset and
    // every stateful branch. Non-empty tools are denied for unsafe routes
    // with one correlated non-retryable unsupported error (no gen_start/
    // done/calls/cache). Tool-free requests bypass the gate unchanged.
    let ngram_can_sample = m
        .speculator
        .as_ref()
        .map(|s| !s.requires_greedy())
        .unwrap_or(false);
    // Under PP the native drafter's naive sampled mode (SpecInfer draws from the
    // process-wide AR sampler RNG, not band-deterministic) is refused by the
    // mesh driver, so it must not advertise sampled verification to the
    // selector: such requests decode on the PP AR producer instead.
    let pp_naive_sampled_mtp = m.pp > 1
        && m.speculator
            .as_mut()
            .and_then(|s| s.drafter_any_mut())
            .and_then(|any| any.downcast_ref::<hipfire_arch_qwen4::mtp_spec::Qwen4MtpDrafter>())
            .is_some_and(|drafter| drafter.sampled_mode_is_naive());
    let supports_temp_verify = !pp_naive_sampled_mtp
        && m.speculator
            .as_ref()
            .is_some_and(|s| s.supports_temp_verify());
    let supports_chain_nucleus_verify = m
        .speculator
        .as_ref()
        .is_some_and(|s| s.supports_chain_nucleus_verify());
    let route_inputs = GenerationRouteInputs {
        arch_id: m.arch_id,
        ep: m.ep.is_some(),
        dense_tp: matches!(
            m.ep.as_ref().map(|e| &e.inner),
            Some(hipfire_loader::EpArch::Qwen35DenseTp { .. })
        ),
        pp: m.pp,
        has_speculator: m.speculator.is_some(),
        speculator_is_mtp: m.speculator.as_ref().is_some_and(|s| s.name() == "mtp"),
        speculator_is_dflash2: m.speculator.as_ref().is_some_and(|s| s.name() == "dflash2"),
        speculator_supports_penalties: m
            .speculator
            .as_ref()
            .is_some_and(|s| s.supports_penalties()),
        deepseek4_spec_requested: deepseek4_spec_requested(m),
        ngram_can_sample,
        temp,
        user_explicit_sampling,
        min_p,
        // Raon: the AR producer adds the card's presence default to an unset
        // sampled request, so those are penalized as far as route selection
        // (which speculators may serve them) is concerned. The arch id gates
        // the bundle downcast, so other models' requests never reach it.
        nonneutral_penalties: repeat_penalty != 1.0
            || presence_penalty != 0.0
            || frequency_penalty != 0.0
            || (m.arch_id == hipfire_arch_raon::ARCH_ID
                && m.raon().is_some_and(|b| {
                    crate::raon::RaonSampling {
                        temp,
                        top_p,
                        top_k,
                        min_p,
                        repeat_penalty,
                        repeat_window,
                        presence_penalty,
                        frequency_penalty,
                        user_explicit: user_explicit_sampling,
                    }
                    .penalized_after_defaults(&b.config.generation)
                })),
        force_ar_chat: hipfire_config::developer_var("HIPFIRE_DFLASH_CHAT")
            .ok()
            .as_deref()
            == Some("0"),
        supports_temp_verify,
        supports_chain_nucleus_verify,
        kv_adaptive: m.kv_adaptive.is_some(),
    };
    let selected_route = select_generation_route(&route_inputs);
    if selected_route == GenerationRoute::Qwen4Ar
        && route_inputs.pp > 1
        && route_inputs.has_speculator
        && route_inputs.speculator_is_mtp
        && (route_inputs.temp > 1e-6 || route_inputs.nonneutral_penalties)
    {
        static QWEN4_PP_MTP_AR_LOGGED: std::sync::atomic::AtomicBool =
            std::sync::atomic::AtomicBool::new(false);
        if !QWEN4_PP_MTP_AR_LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            eprintln!(
                "[hipfire] PP native MTP: penalized requests, sampled requests with \
                 HIPFIRE_MTP_SAMPLED_MODE=naive \
                 decode AR (greedy and unpenalized sampled leviathan requests run MTP)"
            );
        }
    }
    // G12: a Qwen4 request the drafter does not verify says so on its
    // terminal. A route without an engine loop is the load's, declared on
    // its ack (`engine.ar`), not a fallback of the request.
    if selected_route == GenerationRoute::Qwen4Ar && route_inputs.has_speculator {
        if let Some(reason) = qwen4_spec_declines(&route_inputs) {
            crate::engine::fell_back(id, crate::engine::Fallback::SpecToAr, reason);
        }
    }
    let tools_nonempty = tools.map(|t| !t.is_empty()).unwrap_or(false);
    if tools_nonempty && !selected_route.supports_tools() {
        crate::dense::emit_active_attempt_error(
            stdout,
            Some(id),
            // Derived from `supports_tools`, not hand-listed: the previous
            // literal had already drifted (it omitted glimmer_ar/glimmer_spec,
            // which were tool-capable), so a refusal named routes that were in
            // fact supported. Deriving it keeps the message true by
            // construction as the whitelist grows.
            &format!(
                "tools are not supported on producer route {} (semantic-safe producers: {})",
                selected_route.name(),
                GenerationRoute::ALL
                    .iter()
                    .filter(|r| r.supports_tools())
                    .map(|r| r.name())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            "unsupported",
            false,
            false,
        );
        let _ = stdout.flush();
        return;
    }
    if !stop.is_empty() && !selected_route.supports_stop() {
        crate::dense::emit_active_attempt_error(
            stdout,
            Some(id),
            &format!(
                "stop sequences are not supported on producer route {} (routes with stop: {})",
                selected_route.name(),
                GenerationRoute::ALL
                    .iter()
                    .filter(|r| r.supports_stop())
                    .map(|r| r.name())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            "unsupported",
            false,
            false,
        );
        let _ = stdout.flush();
        return;
    }
    if min_tokens > 0 && !selected_route.supports_min_tokens() {
        crate::dense::emit_active_attempt_error(
            stdout,
            Some(id),
            &format!(
                "min_tokens is not supported on producer route {} (routes with min_tokens: {})",
                selected_route.name(),
                GenerationRoute::ALL
                    .iter()
                    .filter(|r| r.supports_min_tokens())
                    .map(|r| r.name())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            "unsupported",
            false,
            false,
        );
        let _ = stdout.flush();
        return;
    }
    let _route_scope = GenerationRouteScope::enter(selected_route, id);
    // A deferred terminal seed of the previous speculative request
    // (`LoadedModel::spec_deferred_seed`) is fed before any route reads the
    // live state. The Qwen spec arm leaves it to `generate_dflash`, which drops
    // it unfed when its cache plan prefills cold.
    if !matches!(
        selected_route,
        GenerationRoute::QwenDflash | GenerationRoute::LlamaSpec | GenerationRoute::GlimmerSpec
    ) {
        crate::qwen::settle_deferred_spec_seed(m, gpu);
    }

    match hipfire_loader::generation_early_route(m.arch_id) {
        Some(hipfire_loader::GenerationEarlyRoute::Gemma4) => {
            let _ = (
                budget_alert_at_tok,
                budget_alert_text,
                assistant_prefix,
                think_mode,
                user_explicit_sampling,
                cactus_delta,
            );
            crate::dense::generate_gemma4(
                m,
                gpu,
                stdout,
                id,
                prompt,
                system_prompt,
                SamplerConfig {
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
                request_seed,
                max_tokens,
                max_think_tokens,
                enable_thinking,
                tools,
                messages_history,
                logprobs_top_k,
            );
            return;
        }
        Some(hipfire_loader::GenerationEarlyRoute::MuseGlimmer) => {
            let _ = (
                budget_alert_at_tok,
                budget_alert_text,
                assistant_prefix,
                user_explicit_sampling,
                cactus_delta,
            );
            let _ = (
                repeat_penalty,
                repeat_window,
                presence_penalty,
                frequency_penalty,
            );
            crate::dense::generate_muse_glimmer(
                m,
                gpu,
                stdout,
                id,
                prompt,
                system_prompt,
                temp,
                top_p,
                top_k.map(|k| k as usize).unwrap_or(0),
                min_p,
                max_tokens,
                max_think_tokens,
                think_mode,
                reasoning_effort,
                tools,
                messages_history,
                request_seed,
            );
            return;
        }
        None => {}
    }

    // hunt3 M-E: seed the process-global CPU sampler RNG with this request's
    // seed so the grammar/CPU-fallback sample stream is isolated per request
    // and does not carry RNG state across requests. Matches the u32 the
    // sample path uses (request_seed, derived by hipfire-engine's
    // request_seed_for from the wire `seed` field or the attempt key + counter).
    hipfire_runtime::llama::reset_cpu_sampler_rng(request_seed);
    // Adaptive KV poison is sticky until unload/reload. Refuse generation so a
    // partial tier transition cannot continue writing into mixed-tier state.
    if let Some(ad) = m.kv_adaptive.as_ref() {
        if ad.is_poisoned() {
            let reason = ad
                .poison_reason()
                .unwrap_or("adaptive KV is poisoned; unload/reload required");
            write_error(stdout, id, reason);
            return;
        }
    }

    // Dispatch is structurally authoritative on `selected_route`. Spec-capacity
    // miss fallthrough (crate::qwen::generate_dflash → false) stays inside the Spec arm and
    // continues to that arch's AR producer — never an independent re-predicate.
    match selected_route {
        GenerationRoute::Qwen4Spec => {
            if crate::qwen::generate_dflash(
                m,
                gpu,
                stdout,
                id,
                prompt,
                system_prompt,
                max_tokens,
                max_think_tokens,
                assistant_prefix,
                tools,
                messages_history,
                stop,
                min_tokens,
                temp,
                top_p,
                top_k,
                min_p.unwrap_or(0.0),
                repeat_penalty,
                repeat_window,
                presence_penalty,
                frequency_penalty,
                cactus_delta,
                request_seed as u64,
                reasoning_effort,
                enable_thinking,
                true,
            ) {
                return;
            }
            // A speculative context-capacity miss is the sole unhandled
            // generic-spec result. Fall through to the normal Qwen4 AR
            // producer without re-predicating route eligibility.
            crate::qwen::generate_qwen4_ar(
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
                max_think_tokens,
                assistant_prefix,
                tools,
                messages_history,
                think_mode,
                stop,
                min_tokens,
                reasoning_effort,
                enable_thinking,
                request_seed,
            );
            return;
        }
        GenerationRoute::Qwen4Ar => {
            crate::qwen::generate_qwen4_ar(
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
                max_think_tokens,
                assistant_prefix,
                tools,
                messages_history,
                think_mode,
                stop,
                min_tokens,
                reasoning_effort,
                enable_thinking,
                request_seed,
            );
            return;
        }

        GenerationRoute::Deepseek4Ep | GenerationRoute::MiniMaxEp => {
            // EP serve (ds4/minimax): thread the SAME resolved sampling the
            // single-GPU handler computed (request field > m.rec_* > arch-default
            // ladder, all done at the call site above) into the EP decode loops.
            // Previously the EP path dropped these to a hardcoded greedy argmax,
            // which loops on ds4's quantized instruct model (card mandates
            // temp=1.0/top_p=1.0). reset_cpu_sampler_rng(request_seed) was already
            // called above, so the host-side draw in ep_serve_* is deterministic.
            let ep_sampling = crate::qwen::EpSampling {
                temp,
                top_p,
                top_k,
                min_p,
                repeat_penalty,
                repeat_window,
                presence_penalty,
                frequency_penalty,
            };
            crate::qwen::generate_ep(
                m,
                stdout,
                id,
                prompt,
                system_prompt,
                max_tokens,
                max_think_tokens,
                think_mode,
                tools,
                messages_history,
                stop,
                ep_sampling,
                enable_thinking,
                reasoning_effort,
            );
            return;
        }
        GenerationRoute::QwenAr | GenerationRoute::Unknown if m.ep.is_some() => {
            // Dense Qwen TP is a QwenAr semantic producer; unknown EP
            // architectures retain the historical tool-free EP fallback.
            let ep_sampling = crate::qwen::EpSampling {
                temp,
                top_p,
                top_k,
                min_p,
                repeat_penalty,
                repeat_window,
                presence_penalty,
                frequency_penalty,
            };
            crate::qwen::generate_ep(
                m,
                stdout,
                id,
                prompt,
                system_prompt,
                max_tokens,
                max_think_tokens,
                think_mode,
                tools,
                messages_history,
                stop,
                ep_sampling,
                enable_thinking,
                reasoning_effort,
            );
            return;
        }
        GenerationRoute::Qwen2Spec => {
            if crate::qwen::generate_dflash(
                m,
                gpu,
                stdout,
                id,
                prompt,
                system_prompt,
                max_tokens,
                max_think_tokens,
                assistant_prefix,
                tools,
                messages_history,
                stop,
                min_tokens,
                temp,
                top_p,
                top_k,
                min_p.unwrap_or(0.0),
                repeat_penalty,
                repeat_window,
                presence_penalty,
                frequency_penalty,
                cactus_delta,
                request_seed as u64,
                reasoning_effort,
                enable_thinking,
                false,
            ) {
                return;
            }
            // ctx-capacity miss: fall through to Qwen2 AR (same tokens, no spec).
            if logprobs_top_k.is_some() {
                if crate::engine::runs_on_engine(GenerationRoute::Qwen2Ar) {
                    crate::engine::fell_back(
                        id,
                        crate::engine::Fallback::NoAdmission,
                        "logprobs requested",
                    );
                }
            } else if crate::engine::plain::try_run_qwen2_engine(
                m,
                gpu,
                stdout,
                id,
                prompt,
                system_prompt,
                messages_history,
                hipfire_runtime::sampler::SamplerConfig {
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
                request_seed,
            ) {
                return;
            }
            let _ = (
                budget_alert_at_tok,
                budget_alert_text,
                max_think_tokens,
                assistant_prefix,
                tools,
                messages_history,
            );
            crate::dense::generate_qwen2(
                m,
                gpu,
                stdout,
                id,
                prompt,
                system_prompt,
                temp,
                top_p,
                max_tokens,
                repeat_penalty,
                repeat_window,
            );
            return;
        }
        GenerationRoute::Qwen2Ar => {
            if logprobs_top_k.is_some() {
                if crate::engine::runs_on_engine(GenerationRoute::Qwen2Ar) {
                    crate::engine::fell_back(
                        id,
                        crate::engine::Fallback::NoAdmission,
                        "logprobs requested",
                    );
                }
            } else if crate::engine::plain::try_run_qwen2_engine(
                m,
                gpu,
                stdout,
                id,
                prompt,
                system_prompt,
                messages_history,
                hipfire_runtime::sampler::SamplerConfig {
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
                request_seed,
            ) {
                return;
            }
            let _ = (
                budget_alert_at_tok,
                budget_alert_text,
                max_think_tokens,
                assistant_prefix,
                tools,
                messages_history,
            );
            crate::dense::generate_qwen2(
                m,
                gpu,
                stdout,
                id,
                prompt,
                system_prompt,
                temp,
                top_p,
                max_tokens,
                repeat_penalty,
                repeat_window,
            );
            return;
        }
        GenerationRoute::Gemma4Ar => {
            unreachable!("gemma4 dispatches through generation_early_route before this match")
        }
        GenerationRoute::InklingAr => {
            // Arch 24 (Inkling-2-Mini). Single-GPU AR over the 48-visit GPU
            // forward. No spec, no batch, no stop/min_tokens on this route
            // (refused upstream by the capability gates). Thinking is
            // controlled only through the template's `reasoning_effort`
            // (`MessageFrames` contract): no think-token cap or force-close.
            let _ = (
                budget_alert_at_tok,
                budget_alert_text,
                assistant_prefix,
                think_mode,
                cactus_delta,
                logprobs_top_k,
                max_think_tokens,
                user_explicit_sampling,
            );
            let _ = (stop, min_tokens);
            crate::dense::generate_inkling(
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
                hipfire_engine::prompt::message_frames_effort(enable_thinking, reasoning_effort),
                tools,
                messages_history,
                request_seed,
            );
            return;
        }
        GenerationRoute::NemochonkAr => {
            let _ = (
                budget_alert_at_tok,
                budget_alert_text,
                assistant_prefix,
                think_mode,
                cactus_delta,
                logprobs_top_k,
                min_tokens,
                user_explicit_sampling,
            );
            let _ = crate::engine::nemochonk::try_run_nemochonk_engine(
                m,
                gpu,
                stdout,
                id,
                prompt,
                system_prompt,
                tools,
                messages_history,
                max_think_tokens,
                hipfire_runtime::sampler::SamplerConfig {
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
                request_seed,
                stop,
                reasoning_effort,
                enable_thinking,
            );
            return;
        }
        GenerationRoute::MapleAr => {
            // Arch 15 DOES honour the
            // QwenJinja reasoning contract: `enable_thinking` (from
            // `thinking_enabled`), `assistant_prefix` (open/closed/plain) and
            // the explicit `max_think_tokens` cap are threaded into the
            // generate path so a user's `reasoning_effort:"none"` or cap is
            // not silently ignored.
            let _ = (budget_alert_at_tok, budget_alert_text);
            crate::dense::generate_maple(
                m,
                gpu,
                stdout,
                id,
                prompt,
                system_prompt,
                messages_history,
                tools,
                temp,
                top_p,
                max_tokens,
                max_think_tokens,
                assistant_prefix,
                enable_thinking,
                repeat_penalty,
                repeat_window,
            );
            return;
        }
        GenerationRoute::Deepseek4Spec => {
            let _ = (
                budget_alert_at_tok,
                budget_alert_text,
                max_think_tokens,
                assistant_prefix,
            );
            let _ = (repeat_penalty, repeat_window);
            crate::dense::generate_deepseek4_spec(
                m,
                gpu,
                stdout,
                id,
                prompt,
                system_prompt,
                max_tokens,
                temp,
                top_p,
                top_k.map(|k| k as usize).unwrap_or(0),
                cactus_delta,
                request_seed,
                think_mode,
                tools,
                messages_history,
            );
            return;
        }
        GenerationRoute::Deepseek4Ar => {
            let _ = (
                budget_alert_at_tok,
                budget_alert_text,
                max_think_tokens,
                assistant_prefix,
            );
            let _ = (repeat_penalty, repeat_window);
            crate::dense::generate_deepseek4(
                m,
                gpu,
                stdout,
                id,
                prompt,
                system_prompt,
                temp,
                top_p,
                max_tokens,
                request_seed,
                think_mode,
                tools,
                messages_history,
            );
            return;
        }
        GenerationRoute::RaonAr => {
            // Arch 19 (Raon-1-mini). Single-GPU AR over the shared
            // `generate_ar_with_forward` body (QwenArSemanticProducer: think
            // router, XML tool router, stop matcher, gen_start/terminal
            // lifecycle). No spec on this arch.
            let _ = (
                budget_alert_at_tok,
                budget_alert_text,
                assistant_prefix,
                think_mode,
                cactus_delta,
                logprobs_top_k,
                // The Raon template reads no `reasoning_effort`; thinking is the
                // typed `enable_thinking` + explicit `max_think_tokens` only.
                reasoning_effort,
            );
            crate::raon::generate_raon(
                m,
                gpu,
                stdout,
                id,
                prompt,
                system_prompt,
                messages_history,
                tools,
                crate::raon::RaonSampling {
                    temp,
                    top_p,
                    top_k,
                    min_p,
                    repeat_penalty,
                    repeat_window,
                    presence_penalty,
                    frequency_penalty,
                    user_explicit: user_explicit_sampling,
                },
                max_tokens,
                max_think_tokens,
                stop,
                min_tokens,
                enable_thinking,
                request_seed,
            );
            return;
        }
        GenerationRoute::RaonSpec => {
            // Arch 19 (Raon-1-mini) with the shared DFlash2 drafter. The
            // shared spec body drives the turn; the adapter renders the same
            // prompt and samples with the same resolved controls as
            // `RaonAr`, and a speculative capacity miss falls through to it.
            let _ = (
                budget_alert_at_tok,
                budget_alert_text,
                assistant_prefix,
                think_mode,
                logprobs_top_k,
                reasoning_effort,
            );
            crate::raon::generate_raon_spec(
                m,
                gpu,
                stdout,
                id,
                prompt,
                system_prompt,
                messages_history,
                tools,
                crate::raon::RaonSampling {
                    temp,
                    top_p,
                    top_k,
                    min_p,
                    repeat_penalty,
                    repeat_window,
                    presence_penalty,
                    frequency_penalty,
                    user_explicit: user_explicit_sampling,
                },
                cactus_delta,
                request_seed as u64,
                max_tokens,
                max_think_tokens,
                stop,
                min_tokens,
                enable_thinking,
            );
            return;
        }
        GenerationRoute::LfmSpec => {
            if crate::qwen::generate_dflash(
                m,
                gpu,
                stdout,
                id,
                prompt,
                system_prompt,
                max_tokens,
                max_think_tokens,
                assistant_prefix,
                tools,
                messages_history,
                stop,
                min_tokens,
                temp,
                top_p,
                top_k,
                min_p.unwrap_or(0.0),
                repeat_penalty,
                repeat_window,
                presence_penalty,
                frequency_penalty,
                cactus_delta,
                request_seed as u64,
                reasoning_effort,
                enable_thinking,
                false,
            ) {
                return;
            }
            // A drafter capacity miss (`spec_to_ar`) falls through to the
            // legacy loop, which writes KV/conv without the engine's record.
            if let Some(state) = m.state.as_deref_mut() {
                state.session_commit_live(&[]);
            }
            let _ = (
                budget_alert_at_tok,
                budget_alert_text,
                assistant_prefix,
                think_mode,
            );
            let _ = (repeat_penalty, repeat_window);
            crate::dense::generate_lfm2moe(
                m,
                gpu,
                stdout,
                id,
                prompt,
                system_prompt,
                temp,
                top_p,
                max_tokens,
                max_think_tokens,
                tools,
                messages_history,
                request_seed,
                stop,
            );
            return;
        }
        GenerationRoute::LfmAr => {
            if m.arch_id == 26 {
                if crate::engine::runs_on_engine_explicit(GenerationRoute::LfmAr) {
                    if logprobs_top_k.is_some() {
                        crate::engine::fell_back(
                            id,
                            crate::engine::Fallback::NoAdmission,
                            "logprobs requested",
                        );
                    } else if crate::engine::lfm3::try_run_lfm3_engine(
                        m,
                        gpu,
                        stdout,
                        id,
                        prompt,
                        system_prompt,
                        temp,
                        top_p,
                        max_tokens,
                        enable_thinking,
                        tools,
                        messages_history,
                        stop,
                        request_seed,
                    ) {
                        return;
                    }
                }
                crate::lfm3::generate_lfm3(
                    m,
                    gpu,
                    stdout,
                    id,
                    prompt,
                    system_prompt,
                    temp,
                    top_p,
                    max_tokens,
                    max_think_tokens,
                    enable_thinking,
                    tools,
                    messages_history,
                    stop,
                );
                return;
            }
            if logprobs_top_k.is_some() {
                if crate::engine::runs_on_engine(GenerationRoute::LfmAr) {
                    crate::engine::fell_back(
                        id,
                        crate::engine::Fallback::NoAdmission,
                        "logprobs requested",
                    );
                }
            } else if crate::engine::lfm2::try_run_lfm2_engine(
                m,
                gpu,
                stdout,
                id,
                prompt,
                system_prompt,
                tools,
                messages_history,
                max_think_tokens,
                hipfire_runtime::sampler::SamplerConfig {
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
                request_seed,
                stop,
            ) {
                return;
            }
            // Invalidate engine live state before falling through to legacy.
            if let Some(state) = m.state.as_deref_mut() {
                state.session_commit_live(&[]);
            }
            let _ = (
                budget_alert_at_tok,
                budget_alert_text,
                assistant_prefix,
                think_mode,
            );
            let _ = (repeat_penalty, repeat_window);
            crate::dense::generate_lfm2moe(
                m,
                gpu,
                stdout,
                id,
                prompt,
                system_prompt,
                temp,
                top_p,
                max_tokens,
                max_think_tokens,
                tools,
                messages_history,
                request_seed,
                stop,
            );
            return;
        }
        GenerationRoute::CohereSpec => {
            if crate::qwen::generate_dflash(
                m,
                gpu,
                stdout,
                id,
                prompt,
                system_prompt,
                max_tokens,
                max_think_tokens,
                assistant_prefix,
                tools,
                messages_history,
                stop,
                min_tokens,
                temp,
                top_p,
                top_k,
                min_p.unwrap_or(0.0),
                repeat_penalty,
                repeat_window,
                presence_penalty,
                frequency_penalty,
                cactus_delta,
                request_seed as u64,
                reasoning_effort,
                enable_thinking,
                false,
            ) {
                return;
            }
            let _ = (
                budget_alert_at_tok,
                budget_alert_text,
                assistant_prefix,
                think_mode,
            );
            let _ = (repeat_penalty, repeat_window);
            crate::dense::generate_cohere2moe(
                m,
                gpu,
                stdout,
                id,
                prompt,
                system_prompt,
                temp,
                top_p,
                max_tokens,
                max_think_tokens,
                tools,
                messages_history,
                request_seed,
            );
            return;
        }
        GenerationRoute::CohereAr => {
            let _ = (
                budget_alert_at_tok,
                budget_alert_text,
                assistant_prefix,
                think_mode,
            );
            let _ = (repeat_penalty, repeat_window);
            crate::dense::generate_cohere2moe(
                m,
                gpu,
                stdout,
                id,
                prompt,
                system_prompt,
                temp,
                top_p,
                max_tokens,
                max_think_tokens,
                tools,
                messages_history,
                request_seed,
            );
            return;
        }
        GenerationRoute::MiniMaxSpec => {
            if crate::qwen::generate_dflash(
                m,
                gpu,
                stdout,
                id,
                prompt,
                system_prompt,
                max_tokens,
                max_think_tokens,
                assistant_prefix,
                tools,
                messages_history,
                stop,
                min_tokens,
                temp,
                top_p,
                top_k,
                min_p.unwrap_or(0.0),
                repeat_penalty,
                repeat_window,
                presence_penalty,
                frequency_penalty,
                cactus_delta,
                request_seed as u64,
                reasoning_effort,
                enable_thinking,
                false,
            ) {
                return;
            }
            // A drafter capacity miss (`spec_to_ar`) falls through to the
            // legacy loop, which writes KV without the engine's record
            // (HIPF-1541 B1, as the MiniMaxAr arm below).
            if let Some(state) = m.state.as_deref_mut() {
                state.session_commit_live(&[]);
            }
            let _ = (
                budget_alert_at_tok,
                budget_alert_text,
                assistant_prefix,
                think_mode,
            );
            let _ = (repeat_penalty, repeat_window);
            crate::dense::generate_minimax(
                m,
                gpu,
                stdout,
                id,
                prompt,
                system_prompt,
                temp,
                top_p,
                max_tokens,
                max_think_tokens,
                tools,
                messages_history,
                request_seed,
            );
            return;
        }
        GenerationRoute::MiniMaxAr => {
            if logprobs_top_k.is_some() {
                if crate::engine::runs_on_engine(GenerationRoute::MiniMaxAr) {
                    crate::engine::fell_back(
                        id,
                        crate::engine::Fallback::NoAdmission,
                        "logprobs requested",
                    );
                }
            } else if crate::engine::plain::try_run_minimax_engine(
                m,
                gpu,
                stdout,
                id,
                prompt,
                system_prompt,
                tools,
                messages_history,
                max_think_tokens,
                hipfire_runtime::sampler::SamplerConfig {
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
                request_seed,
            ) {
                return;
            }
            // Legacy writes the resident KV without updating the engine's
            // token record (HIPF-1540 B1, as LLaMA in HIPF-1361).
            if let Some(state) = m.state.as_deref_mut() {
                state.session_commit_live(&[]);
            }
            let _ = (
                budget_alert_at_tok,
                budget_alert_text,
                assistant_prefix,
                think_mode,
            );
            crate::dense::generate_minimax(
                m,
                gpu,
                stdout,
                id,
                prompt,
                system_prompt,
                temp,
                top_p,
                max_tokens,
                max_think_tokens,
                tools,
                messages_history,
                request_seed,
            );
            return;
        }
        GenerationRoute::DotsOcr => {
            if logprobs_top_k.is_some() {
                if crate::engine::runs_on_engine(GenerationRoute::DotsOcr) {
                    crate::engine::fell_back(
                        id,
                        crate::engine::Fallback::NoAdmission,
                        "logprobs requested",
                    );
                }
            } else if crate::engine::plain::try_run_dots_text_engine(
                m,
                gpu,
                stdout,
                id,
                prompt,
                messages_history,
                hipfire_runtime::sampler::SamplerConfig {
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
                request_seed,
                false,
            ) {
                return;
            }
            let _ = (
                budget_alert_at_tok,
                budget_alert_text,
                max_think_tokens,
                assistant_prefix,
                tools,
                messages_history,
            );
            let _ = (repeat_penalty, repeat_window);
            let _ = (top_k, min_p, presence_penalty, frequency_penalty);
            crate::vision::generate_dots_ocr_text(
                m,
                gpu,
                stdout,
                id,
                prompt,
                system_prompt,
                temp,
                top_p,
                max_tokens,
            );
            return;
        }
        GenerationRoute::PipelineParallel => {
            crate::qwen::generate_mesh_carrier(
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
                request_seed as u64,
            );
            return;
        }
        GenerationRoute::QwenDflash | GenerationRoute::LlamaSpec | GenerationRoute::GlimmerSpec => {
            // Operator visibility: a temp>0 request on a DFlash-capable arch that
            // did NOT qualify is handled by the selector (falls to AR). When we
            // are on the DFlash arm, still warn once if min_p was requested.
            let minp_requested = min_p.map(|p| p > 0.0).unwrap_or(false);
            let spec_is_mtp = m.speculator.as_ref().is_some_and(|s| s.name() == "mtp");
            if temp > 1e-6 && minp_requested && !spec_is_mtp {
                static SPEC_MINP_WARNED: std::sync::atomic::AtomicBool =
                    std::sync::atomic::AtomicBool::new(false);
                if !SPEC_MINP_WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    let _ = writeln!(
                        stdout,
                        r#"{{"type":"warning","id":"{}","message":"DFlash spec-decode honors temp+top_p+top_k but ignores min_p; set HIPFIRE_DFLASH_CHAT=0 to route through AR for full min_p support"}}"#,
                        id,
                    );
                    let _ = stdout.flush();
                }
            }
            if crate::qwen::generate_dflash(
                m,
                gpu,
                stdout,
                id,
                prompt,
                system_prompt,
                max_tokens,
                max_think_tokens,
                assistant_prefix,
                tools,
                messages_history,
                stop,
                min_tokens,
                temp,
                top_p,
                top_k,
                min_p.unwrap_or(0.0),
                repeat_penalty,
                repeat_window,
                presence_penalty,
                frequency_penalty,
                cactus_delta,
                request_seed as u64,
                reasoning_effort,
                enable_thinking,
                false,
            ) {
                let _ = (budget_alert_at_tok, budget_alert_text);
                return;
            }
            // ctx-capacity miss → fall through to default AR body below.
        }
        GenerationRoute::QwenAr
        | GenerationRoute::LlamaAr
        | GenerationRoute::GlimmerAr
        | GenerationRoute::Unknown => {
            // Default AR / unknown body continues below.
            // temp>0 DFlash-disabled visibility (warning text only; route is AR).
            if temp > 1e-6
                && m.speculator.is_some()
                && hipfire_loader::carrier_for(m.arch_id)
                    .map(|c| c.caps().supports_dflash())
                    .unwrap_or(false)
                && !route_inputs.force_ar_chat
            {
                let reason = if min_p.map(|p| p > 0.0).unwrap_or(false) {
                    // Prefer min_p over temperature-only: selector-chain honors top_p/top_k
                    // but still falls to AR when min_p>0 (DFlash ignores min_p).
                    "request set min_p (sampled DFlash honors top_p/top_k only); AR applies it"
                } else if route_inputs.nonneutral_penalties {
                    "request set a non-neutral repeat/presence/frequency penalty; AR applies it"
                } else if route_inputs.supports_temp_verify
                    && !route_inputs.supports_chain_nucleus_verify
                    && user_explicit_sampling
                {
                    "request set an explicit top_p/top_k/min_p/penalty (the temperature-only sampled verify honors temperature only); AR applies them"
                } else if !ngram_can_sample {
                    "loaded drafter is greedy-only (MTP/n-gram); temp>0 runs AR"
                } else if route_inputs.supports_chain_nucleus_verify {
                    "sampled DFlash chain nucleus not engaged"
                } else {
                    "sampled DFlash chain verify not engaged"
                };
                eprintln!(
                    "[hipfire] id={id}: temp>0 DFlash spec disabled -> AR ({reason}). Temperature honored; spec speedup off."
                );
            }
            // Greedy + non-neutral penalty: DFlash verify implements no token
            // penalties (`select_generation_route`: `qwen_greedy_route`), so the
            // request is AR. A registry default (qwen3.5:9b general
            // presence_penalty 1.5, injected by `serve` at tp<=1) triggers this
            // on every request without the client ever sending a penalty.
            else if m.speculator.is_some()
                && route_inputs.nonneutral_penalties
                && hipfire_loader::carrier_for(m.arch_id)
                    .map(|c| c.caps().supports_dflash())
                    .unwrap_or(false)
                && !route_inputs.force_ar_chat
            {
                eprintln!(
                    "[hipfire] id={id}: DFlash spec disabled -> AR (non-neutral repeat/presence/frequency penalty \
                     repeat={repeat_penalty} presence={presence_penalty} frequency={frequency_penalty}; DFlash verify applies no penalties; \
                     the registry default or config generation.presence_penalty may set it, 0 re-enables DFlash). Penalties honored; spec speedup off."
                );
            }
        }
    }

    // G12: LLaMA AR (arch 0 and arch 1) runs on the engine loop when enabled;
    // a decline (nothing emitted) falls through to the legacy AR path below.
    if m.llama().is_some() {
        let no_admit_reason = if logprobs_top_k.is_some() {
            Some("logprobs requested")
        } else if m.kv_adaptive.is_some() {
            Some("kv_adaptive is active")
        } else if budget_alert_at_tok != 0 {
            Some("budget_alert is active")
        } else {
            None
        };
        if let Some(reason) = no_admit_reason {
            if crate::engine::runs_on_engine(GenerationRoute::LlamaAr) {
                crate::engine::fell_back(id, crate::engine::Fallback::NoAdmission, reason);
            }
        } else if crate::engine::plain::try_run_llama_engine(
            m,
            gpu,
            stdout,
            id,
            prompt,
            system_prompt,
            messages_history,
            tools,
            assistant_prefix,
            enable_thinking,
            reasoning_effort,
            stop,
            min_tokens,
            max_think_tokens,
            hipfire_runtime::sampler::SamplerConfig {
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
            request_seed,
        ) {
            return;
        }
        // Legacy writes the resident KV without updating the engine's token record.
        if let Some(state) = m.state.as_deref_mut() {
            state.session_commit_live(&[]);
        }
    }

    // G12: single-device Qwen3.5 text AR (arch 5 and arch 6) runs on the
    // engine loop when enabled; a decline (nothing emitted) keeps the legacy
    // AR path below.
    if m.qwen35().is_some()
        && m.pp <= 1
        && m.ep.is_none()
        && crate::engine::runs_on_engine(GenerationRoute::QwenAr)
    {
        let tool_grammar_active = tools.is_some_and(|t| {
            t.iter().any(|entry| {
                let func = entry.get("function").unwrap_or(entry);
                func.get("name")
                    .and_then(|v| v.as_str())
                    .is_some_and(|s| !s.is_empty())
            })
        }) && qwen35_grammar_enabled(&m.model_path);
        let no_admit_reason = if logprobs_top_k.is_some() {
            Some("logprobs requested")
        } else if budget_alert_at_tok != 0 {
            Some("budget_alert is active")
        } else if tool_grammar_active {
            Some("tool grammar is active")
        } else {
            None
        };
        if let Some(reason) = no_admit_reason {
            crate::engine::fell_back(id, crate::engine::Fallback::NoAdmission, reason);
        } else {
            let rendered = crate::qwen::render_qwen4_prompt(
                m,
                crate::qwen::Qwen4PromptRoute::Ar,
                system_prompt,
                prompt,
                assistant_prefix,
                tools,
                messages_history,
                enable_thinking,
                reasoning_effort,
            );
            match rendered {
                Err((message, class)) => {
                    crate::dense::emit_active_attempt_error(
                        stdout,
                        Some(id),
                        &message,
                        class,
                        false,
                        false,
                    );
                    let _ = stdout.flush();
                    return;
                }
                Ok((prompt_tokens, started_in_think)) => {
                    let turn_boundary = m.tokenizer.as_ref().and_then(|tok| {
                        hipfire_runtime::prompt_frame::user_turn_resume_boundary(
                            tok,
                            messages_history,
                            &prompt_tokens,
                        )
                    });
                    let mut eos = m.state.as_deref().map_or_else(Vec::new, |s| s.eos_ids());
                    if let Some(tok) = m.tokenizer.as_ref() {
                        let im_end = tok.encode("<|im_end|>");
                        if im_end.len() == 1 && !eos.contains(&im_end[0]) {
                            eos.push(im_end[0]);
                        }
                        for id in tok.terminator_ids() {
                            if !eos.contains(&id) {
                                eos.push(id);
                            }
                        }
                    }
                    let kv_adaptive = m.kv_adaptive.take();
                    if let Some(bundle) = m.qwen35_mut() {
                        bundle.engine.ckpt_interval = ckpt_interval();
                        bundle.engine.ckpt_max = ckpt_max();
                        bundle.set_engine_turn_boundary(turn_boundary);
                        bundle.engine.kv_adaptive = kv_adaptive;
                    }
                    let protocol = crate::engine::chatml::ChatMl {
                        started_in_think,
                        tools: tools.is_some(),
                        stop,
                        min_tokens,
                        max_think_tokens,
                        eos: &eos,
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
                    let outcome = crate::engine::run::run(
                        m,
                        gpu,
                        stdout,
                        id,
                        GenerationRoute::QwenAr,
                        &prompt_tokens,
                        &protocol,
                        request,
                    );
                    let restored_adaptive =
                        m.qwen35_mut().and_then(|b| b.engine.kv_adaptive.take());
                    m.kv_adaptive = restored_adaptive;
                    match outcome {
                        crate::engine::run::Outcome::Served => return,
                        crate::engine::run::Outcome::Declined(reason) => {
                            crate::engine::fell_back(
                                id,
                                crate::engine::Fallback::EngineToLegacy,
                                &reason,
                            );
                        }
                    }
                }
            }
        }
        // Legacy writes the resident KV/DN without updating the engine's token record.
        if let Some(state) = m.state.as_deref_mut() {
            state.session_commit_live(&[]);
        }
    }

    // Auto-reset on multi-turn rollover: physical grows up to max_seq; reset
    // when we'd overrun.
    // Borrow `tokenizer` per-use (never held across whole-`m` calls): the
    // context-full reset below reborrows `m` through the canonical reset.
    // Skip the full BPE encode when the prompt provably fits: every token
    // covers >= 1 byte, so byte length over-approximates the token count
    // and a byte-fit implies a token-fit. Near-boundary requests still
    // measure exactly, so reset decisions are unchanged.
    // The rendered conversation (messages history through the chat template)
    // already holds the whole cached history, so a reset could never create room:
    // the full render lands on the same absolute positions after a cold prefill.
    let full_render = full_render_path(messages_history.is_some(), m.chat_template.is_some());
    let prompt_est = if !full_render
        && m.seq_pos
            .saturating_add(prompt.len())
            .saturating_add(20)
            .saturating_add(max_tokens)
            > m.max_seq
    {
        m.tokenizer.as_ref().unwrap().encode(prompt).len() + 20
    } else {
        0
    };
    if hipfire_config::developer_var("HIPFIRE_QWEN_CACHE_TRACE")
        .ok()
        .as_deref()
        == Some("1")
    {
        eprintln!(
            "[qwen-cache GEN-ENTRY] conv_tok={} seq_pos={}",
            m.conversation_tokens.len(),
            m.seq_pos
        );
    }
    if context_full_resets(full_render, m.seq_pos, prompt_est, max_tokens, m.max_seq) {
        eprintln!(
            "[daemon] context full ({}/{}) — resetting conversation",
            m.seq_pos, m.max_seq
        );
        m.seq_pos = 0;
        m.conversation_tokens.clear();
        crate::common::free_checkpoints(&mut m.prefill_checkpoints, gpu);
        crate::common::free_checkpoints(&mut m.dflash_checkpoints, gpu);
        // Free the speculator's (relocated) checkpoint ring on reset — this AR
        // path is reachable by a DFlash-capable model (temp>0 / budgeted-think /
        // HIPFIRE_DFLASH_CHAT=0), so its drafter state must not survive here.
        if let Some(s) = m.speculator.as_mut() {
            if let Err(e) = s.reset(gpu) {
                // G4.7: attest the reset attempt (invalidate + sync) so the
                // terminal reports whether retry is safe.
                let ep = crate::common::production_fail_closed_rollback(m, gpu, None, None);
                crate::common::emit_fail_closed_error(
                    stdout,
                    Some(id),
                    &format!("context reset failed: {e}"),
                    "gpu",
                    true,
                    &ep,
                );
                return;
            }
        }
        // Zero DeltaNet state on reset. qwen35 recurrent state lives in the
        // bundle (ModelState::Qwen35), not the always-None m.dn_state/m.kv_cache.
        // Canonical reset (G4.7 E4): replaces `dn_state.reset` so all four
        // buffers (notably the Q8 error-feedback residual) accumulate errors
        // instead of short-circuiting; KV compact_offset is handled inside.
        // Single path only (pp>1 never reaches this route). Llama/adaptive
        // arms below are unchanged.
        if let Err(e) = crate::common::reset_qwen35_recurrent(m, gpu) {
            // G4.7: attest the reset attempt (invalidate + sync) so the
            // terminal reports whether retry is safe.
            let ep = crate::common::production_fail_closed_rollback(m, gpu, None, None);
            crate::common::emit_fail_closed_error(
                stdout,
                Some(id),
                &format!("context reset failed: {e}"),
                "gpu",
                true,
                &ep,
            );
            return;
        }
        if let Some(b) = m.state.as_mut().and_then(|s| {
            (s.as_mut() as &mut dyn Any).downcast_mut::<hipfire_arch_llama::LlamaBundle>()
        }) {
            b.kv.compact_offset = 0;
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

    // `nl` is needed for the trailer write after natural <|im_end|>
    // termination; `im_end` derives the EOS-check token id. Other
    // ChatML scaffolding tokens are now built inside hipfire_runtime::prompt_frame.
    let im_end = tokenizer.encode("<|im_end|>");
    let nl = tokenizer.encode("\n");
    let q_tokens = tokenizer.encode(prompt);

    // ChatML framing: when the model carries an embedded chat_template, render
    // through `JinjaChatFrame` against the upstream HF Jinja template (the byte
    // sequence the model was trained on); otherwise use the hand-rolled
    // `prompt_frame::ChatFrame::Plain` scaffold.
    //
    // Thinking-off interop with `assistant_prefix`: the CLI sets BOTH
    // `max_think_tokens = 1` AND `assistant_prefix = ClosedThink` when
    // the request asks for non-thinking. The Jinja path keys off
    // `max_think_tokens != 1` for `enable_thinking`; the Plain path
    // honors `assistant_prefix` directly (ClosedThink emits a closed
    // `<think></think>` block after the assistant prefix). Each path
    // picks up the signal it needs.
    // LFM2.5 (arch_id 11) REQUIRES its embedded Jinja chat_template — the
    // hand-rolled Plain ChatML path omits LFM2's `<|startoftext|>` BOS and
    // produces garbage (Plain only applies when the .hfq carries no template,
    // e.g. an older A1B convert).
    // Jinja renders the FULL conversation every turn (stateless full-render,
    // like crate::qwen::generate_dflash) — fire on every turn, not just `seq_pos == 0`.
    // `render_messages` below replays `messages_history` (all prior turns) and
    // includes the system prompt. The cold-reset further down
    // (`jinja_active && seq_pos > 0`) re-prefills this full render from position 0.
    let try_jinja = m.chat_template.is_some();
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
        // Phase 1 of Jinja-everywhere migration: when the caller supplies
        // either a `tools` array or a `messages` history (or both), route
        // through `render_messages` so the upstream template's
        // `{% if tools %}` / multi-turn branches fire. With neither
        // supplied, fall through to the single-turn `render()` convenience,
        // which is byte-identical to the synthesized [system?, user] path.
        let render_result = if tools.is_some() || messages_history.is_some() {
            // Synthesize [system?, user] when no explicit history was
            // provided. Tools-with-legacy-prompt is the natural OpenAI
            // function-calling shape (one turn + tool definitions).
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
                // Qwen3's bundled froggeric Jinja owns generation framing.
                // Its rendered tail, not the template-less ChatFrame prefix,
                // determines the initial response channel.
                started_in_think = render_tail_opens_think(&rendered);
                tokenizer.encode(&rendered)
            }
            Err(e) => {
                if reasoning_effort.is_some() {
                    crate::dense::emit_active_attempt_error(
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
                eprintln!("[daemon] jinja render failed ({e}) — falling back to Plain");
                hipfire_runtime::prompt_frame::ChatFrame {
                    tokenizer,
                    system: system_prompt,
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
            user: "", // unused: we pass tokens directly via build_with_user_tokens
            assistant_prefix,
            raw: false,
        }
        .build_with_user_tokens(&q_tokens)
    };

    // ── Prompt cache (LCP-based) — Qwen3.5/3.6 only ──────────────────────
    //
    // This is the Qwen3.5/3.6 AR body's own live-extension cache (DeltaNet
    // state continued from decode, session-exact). Other architectures reuse
    // prompts through the engine session cache contract
    // (`hipfire_runtime::session_cache::SessionState` + `SessionDriver`:
    // Qwen4, Gemma 4, Raon-1-mini), which an arch implements by describing its
    // cumulative state (fixed parts + append-only rows), its live position and
    // the cold-prefill boundaries where a snapshot is canonical.
    //
    // Mirrors V4F's prefix-cache (daemon.rs ~5390). Eligible when:
    //   - messages_history is provided (full-conversation context)
    //   - prior conversation_tokens non-empty (first turn = nothing to LCP)
    //
    // On HIT we set `m.seq_pos = LCP` and override `new_tokens` to the
    // suffix slice [LCP..] so the prefill below only writes new tokens.
    // DeltaNet state at position LCP is already correct (cumulative from
    // prior decode). On MISS (divergence in the middle) we full-reset
    // (seq_pos=0, conversation_tokens.clear(), zero DeltaNet, KV
    // compact_offset=0) and prefill the FULL rendered prompt — DeltaNet
    // is not reversible to position M<N so partial rollback is unsafe.
    // Jinja renders through the model's trained template when one is present;
    // the prompt-build below then splices cached assistant turns verbatim via
    // `build_cached_history_jinja` instead of the ChatScaffold
    // `build_cached_history`.
    let jinja_active = m.chat_template.is_some();
    // VMM batch route: conversations finished on batch lanes (or parked
    // between singleton turns) are kept in the store's prefix pool; one of
    // them may be this request's resident conversation.
    let vmm_pool = jinja_active && tools.is_none() && crate::vmm_conv::pool_active(m);
    let cache_eligible =
        messages_history.is_some() && (!m.conversation_tokens.is_empty() || vmm_pool);
    if hipfire_config::developer_var("HIPFIRE_QWEN_CACHE_TRACE")
        .ok()
        .as_deref()
        == Some("1")
    {
        eprintln!(
            "[qwen-cache eligible] eligible={} hist={} jinja={} conv_tok={}",
            cache_eligible,
            messages_history.is_some(),
            jinja_active,
            m.conversation_tokens.len(),
        );
    }
    let mut cached_tokens_count: usize = 0;
    // Position where the next user turn's re-render diverges (see
    // `prompt_frame::user_turn_resume_boundary`); the prefill below snapshots the
    // recurrent state at its newest chunk end at or before it.
    let mut turn_boundary: Option<usize> = None;
    let new_tokens: Vec<u32> = if cache_eligible {
        let history = messages_history.unwrap();
        let trace_cache = hipfire_config::developer_var("HIPFIRE_QWEN_CACHE_TRACE")
            .ok()
            .as_deref()
            == Some("1");
        // Build the canonical full-conversation token stream, replaying
        // any historical assistant turn whose fingerprint matches a
        // cached emission (BPE-bijective replacement).
        let rendered = if jinja_active {
            // Jinja cache (item #37): render the full conversation through the
            // model's trained template, splicing each cached assistant turn's
            // VERBATIM tokens in place of its content (sentinel substitution).
            // The store side (`asst_turn_cache`) holds the GENERATED body only
            // (post-primer). Whether the template re-emits the generation
            // primer (e.g. `<think>\n\n</think>\n\n`) on a HISTORY assistant
            // turn is template-specific: Qwen3.5 renders history turns bare,
            // Qwen3.8 re-emits the empty-think block. Prepend the primer THIS
            // turn's cold render emitted only when the template does not, so
            // the spliced stream byte-matches `conversation_tokens`.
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
            let built = crate::qwen::qwen_jinja_cached_history_tokens(
                &frame,
                &mut m.asst_turn_cache,
                &new_tokens,
                history,
                tools,
                hipfire_runtime::prompt_frame::ToolTurnSplice::WholeBody,
                "dense-ar",
                // Exact-prefix guarded: a non-extending repair falls back to the safe miss.
                Some(&m.conversation_tokens),
            );
            match built {
                Ok(t) => t,
                Err(e) => {
                    if reasoning_effort.is_some() {
                        crate::dense::emit_active_attempt_error(
                            stdout,
                            Some(id),
                            &format!("qwen-cache jinja build: {e}"),
                            "validation",
                            false,
                            false,
                        );
                        let _ = stdout.flush();
                        return;
                    }
                    eprintln!("[qwen-cache] jinja cached-history build failed ({e}) — cold render");
                    new_tokens.clone()
                }
            }
        } else {
            let cache_ref = &mut m.asst_turn_cache;
            hipfire_runtime::prompt_frame::build_cached_history(
                tokenizer,
                system_prompt,
                history,
                &q_tokens,
                assistant_prefix,
                crate::qwen::qwen_history_tool_render(&m.model_path),
                |msg| {
                    // Match the store side's stripping. The store applies
                    // `crate::common::strip_think_for_fingerprint` then `maybe_normalize_prompt`
                    // to the model's emitted text before hashing. The CLI
                    // is SUPPOSED to strip `<think>...</think>` from the
                    // visible content before forwarding to clients, but
                    // the inThink state machine only handles paired blocks;
                    // when non-thinking mode prefills `<think>\n\n</think>\n\n`
                    // the model often resumes by emitting another orphan
                    // `</think>\n\n` (training-distribution artifact),
                    // which leaks through to the client's msg.content
                    // verbatim. Apply the same strip here so the lookup
                    // hash matches the store hash regardless of whether
                    // the client preserved the orphan.
                    let stripped = crate::common::strip_think_for_fingerprint(&msg.content);
                    let normalized =
                        hipfire_runtime::tokenizer::maybe_normalize_prompt(&stripped).into_owned();
                    let fp = asst_turn_fingerprint(&normalized, &msg.tool_calls);
                    // `build_cached_history` (the non-Jinja ChatScaffold path) still splices a
                    // flat token vector, so project the content slot out of the per-channel
                    // cache value. Qwen turns are content-only, so nothing is dropped. The
                    // echoed `reasoning_content` selects the exact producer turn when several
                    // turns share this content/tool fingerprint (e.g. think-only turns); with no
                    // echo only a unique identity hits, and an empty message never does.
                    let hit =
                        crate::common::lookup_echoed_asst_turn(cache_ref, fp, &normalized, msg)
                            .and_then(|turn| turn.content.as_ref().map(|c| c.token_ids.clone()));
                    if trace_cache {
                        eprintln!(
                            "[qwen-cache lookup] fp={:#018x} role={:?} content.len={}/stripped.len={} tool_calls={} hit={}",
                            fp, msg.role, msg.content.len(), normalized.len(),
                            msg.tool_calls.len(), hit.is_some(),
                        );
                    }
                    hit
                },
            )
        };
        if vmm_pool {
            // Make the kept conversation this render reuses most resident
            // (parking the current one); the decision below is unchanged.
            crate::vmm_conv::singleton_adopt(
                &mut m.state,
                &mut m.seq_pos,
                &mut m.conversation_tokens,
                &mut m.prefill_checkpoints,
                &mut m.dflash_checkpoints,
                gpu,
                &rendered,
            );
        }
        turn_boundary = hipfire_runtime::prompt_frame::user_turn_resume_boundary(
            tokenizer,
            messages_history,
            &rendered,
        );
        // LCP detection vs m.conversation_tokens.
        let prior_len = m.conversation_tokens.len();
        let max_match = prior_len.min(rendered.len());
        let mut lcp = 0usize;
        while lcp < max_match && m.conversation_tokens[lcp] == rendered[lcp] {
            lcp += 1;
        }
        if trace_cache {
            eprintln!(
                "[qwen-cache lcp] prior_len={} rendered_len={} lcp={}",
                prior_len,
                rendered.len(),
                lcp,
            );
            if lcp < prior_len || lcp < rendered.len() {
                // Print full token-ID context on each side past lcp,
                // not just the symmetric overlap window. Lets us see
                // BPE drift cases (same decoded bytes, different ids)
                // and "one side ran out" cases (rendered_len == lcp).
                let pre = lcp.saturating_sub(6);
                let prior_post = (lcp + 16).min(prior_len);
                let rend_post = (lcp + 16).min(rendered.len());
                if lcp > pre {
                    eprintln!(
                        "  common[{}..{}] ids={:?} dec={:?}",
                        pre,
                        lcp,
                        &m.conversation_tokens[pre..lcp],
                        tokenizer.decode(&m.conversation_tokens[pre..lcp]),
                    );
                }
                if prior_post > lcp {
                    eprintln!(
                        "  prior_past[{}..{}] ids={:?} dec={:?}",
                        lcp,
                        prior_post,
                        &m.conversation_tokens[lcp..prior_post],
                        tokenizer.decode(&m.conversation_tokens[lcp..prior_post]),
                    );
                }
                if rend_post > lcp {
                    eprintln!(
                        "  rend_past[{}..{}] ids={:?} dec={:?}",
                        lcp,
                        rend_post,
                        &rendered[lcp..rend_post],
                        tokenizer.decode(&rendered[lcp..rend_post]),
                    );
                }
            }
        } else if lcp < prior_len && prior_len > 50 {
            // Production-visible cache-miss log. Only fires when LCP
            // detected a real divergence (not the first-turn or
            // small-context case). Helps diagnose Pi-style "single-turn
            // cache invalidation" patterns without requiring the
            // operator to reproduce with HIPFIRE_QWEN_CACHE_TRACE=1.
            // Cheap (one eprintln per miss, not per turn).
            //
            // Three windows printed (each clipped to 60 chars):
            //  - common@lcp-4..lcp  — shared tail before divergence
            //  - prior@lcp..lcp+12  — what prior had past lcp (empty if rendered is longer)
            //  - rendered@lcp..lcp+12 — what rendered had past lcp (empty if prior is longer)
            // Plus prior_tail / rendered_tail (last 4 tokens) so we
            // know what each side ends with.
            let pre = lcp.saturating_sub(4);
            let common_dec = if lcp > pre {
                tokenizer.decode(&m.conversation_tokens[pre..lcp])
            } else {
                String::new()
            };
            let prior_post = (lcp + 12).min(prior_len);
            let prior_past_dec = if prior_post > lcp {
                tokenizer.decode(&m.conversation_tokens[lcp..prior_post])
            } else {
                String::new()
            };
            let rend_post = (lcp + 12).min(rendered.len());
            let rend_past_dec = if rend_post > lcp {
                tokenizer.decode(&rendered[lcp..rend_post])
            } else {
                String::new()
            };
            let prior_tail = if prior_len >= 4 {
                tokenizer.decode(&m.conversation_tokens[prior_len - 4..])
            } else {
                tokenizer.decode(&m.conversation_tokens[..])
            };
            let rend_tail = if rendered.len() >= 4 {
                tokenizer.decode(&rendered[rendered.len() - 4..])
            } else {
                tokenizer.decode(&rendered[..])
            };
            eprintln!(
                "[qwen-cache miss] lcp={} prior_len={} rendered_len={}",
                lcp,
                prior_len,
                rendered.len(),
            );
            eprintln!(
                "  common@{}..{}={:?}",
                pre,
                lcp,
                common_dec.chars().take(60).collect::<String>(),
            );
            eprintln!(
                "  prior_past@{}..{}={:?} rendered_past@{}..{}={:?}",
                lcp,
                prior_post,
                prior_past_dec.chars().take(60).collect::<String>(),
                lcp,
                rend_post,
                rend_past_dec.chars().take(60).collect::<String>(),
            );
            eprintln!(
                "  prior_tail={:?} rendered_tail={:?}",
                prior_tail.chars().take(60).collect::<String>(),
                rend_tail.chars().take(60).collect::<String>(),
            );
        }
        if lcp < prior_len || lcp == rendered.len() {
            // Divergence OR exact full-match — NOT a pure forward extension.
            // `lcp == rendered.len()` (⇒ lcp == prior_len) means the request
            // re-renders byte-identically; re-prefilling the final token (the old
            // `lcp-1` over-advance in the else-branch) would re-apply its
            // NON-COMMUTATIVE DeltaNet recurrent update a second time, corrupting
            // S-matrix/conv_state (temp-0 non-determinism + BF16 divergence on
            // re-sent prompts). DeltaNet has no rewindable KV (unlike FullAttention),
            // so the exact-match edge MUST degrade to checkpoint-resume / cold reset —
            // the strict-`<` HIT predicate the sibling DFlash crate::qwen::plan_prompt_cache uses.
            //
            // Divergence: the client sent a non-extension render (it dropped or
            // edited earlier history, so the prior conversation is no longer a
            // prefix of this prompt). Rather than cold-prefill the whole thing,
            // try to RESUME from the latest prefill checkpoint at or before
            // `lcp`: restore the DeltaNet recurrent state captured there, rewind
            // seq_pos + the KV write head, and re-prefill only
            // [resume_pos..rendered.len()). KV for [0..resume_pos] is still
            // resident (positional, never overwritten). Gated to the single-GPU
            // case with a zero KV compact offset. `seq_pos < rendered.len()` on the
            // chosen checkpoint guarantees ≥1 token is re-prefilled.
            //
            // SAFETY INVARIANT: this restore-checkpoint-at-rpos + replay
            // rendered[rpos..] is exact iff the checkpoint at rpos reflects the
            // committed prefix rendered[..rpos]. That is ATTESTED, not assumed:
            //  (a) every checkpoint stores a fingerprint of the token stream
            //      [0..pos] it was taken over (`take_dn_checkpoint` `prefix`:
            //      the AR prefill/decode loops, the MTP/DFlash prompt seeds and
            //      the VMM lanes all pass the stream they forwarded), and a
            //      resume restores only a checkpoint whose fingerprint equals
            //      the fingerprint of `conversation_tokens[..pos]`
            //      (`checkpoint_prefix_attests`); an unattested or mismatching
            //      checkpoint is skipped and the render prefills from an
            //      earlier attested checkpoint or cold;
            //  (b) rpos <= lcp => rendered[..rpos] == conversation_tokens[..rpos]
            //      (lcp is their longest common prefix), so what is hashed is
            //      exactly what the restored state is about to be extended on;
            //  (c) a decode-phase client cancel keeps only the COMMITTED prefix
            //      (`conversation_tokens` / `seq_pos` = prompt + fed tokens,
            //      the sampled-but-unfed token excluded) through
            //      `production_cancel_epilogue` / `production_cancel_epilogue_live`
            //      (checkpoints past the kept length are freed); a boundary
            //      the cursors cannot attest, prefill aborts, errors, explicit
            //      resets and model swaps full-reset.
            // A path that lets conversation_tokens diverge from the forwarded
            // stream still cannot make a resume unsound: the fingerprints taken
            // from the forwarded stream no longer match, so the resume degrades
            // to a cold prefill.
            // Guarded by scripts/test-qwen35-abort-resume.sh.
            let resume_safe = m.pp <= 1
                && m.state.as_ref().map_or(true, |s| {
                    let am = s.as_ref();
                    if let Some(b) =
                        (am as &dyn Any).downcast_ref::<hipfire_arch_llama::LlamaBundle>()
                    {
                        b.kv.compact_offset == 0
                    } else if let Some(b) =
                        (am as &dyn Any).downcast_ref::<hipfire_arch_qwen35::Qwen35Bundle>()
                    {
                        // qwen35's KV compact_offset lives in the bundle, not the
                        // always-None m.kv_cache direct field.
                        b.kv_cache.compact_offset == 0
                    } else {
                        true
                    }
                });
            // Resume is only valid for qwen35 (the DeltaNet recurrent state in the
            // bundle). The gate used to read the always-None m.dn_state → resume
            // was silently disabled post-merge; gate on the bundle instead.
            let resume_idx = if resume_safe
                && m.state
                    .as_ref()
                    .map_or(false, |s| s.as_ref().arch_key() == "qwen35")
            {
                // Latest checkpoint at or before the LCP that leaves >=1 token to
                // prefill AND whose stored prefix fingerprint proves it covers
                // exactly `conversation_tokens[..pos]` (== `rendered[..pos]`,
                // since pos <= lcp). Newest first, so only the checkpoints that
                // are candidates get hashed.
                let mut rejected = 0usize;
                let live_identity = m
                    .state
                    .as_ref()
                    .and_then(|s| {
                        (s.as_ref() as &dyn Any).downcast_ref::<hipfire_arch_qwen35::Qwen35Bundle>()
                    })
                    .map(|b| b.dn_state.stream.identity());
                let found = m.prefill_checkpoints.iter().rposition(|(p, snap)| {
                    if *p > lcp || *p >= rendered.len() {
                        return false;
                    }
                    let attested = speculative::checkpoint_prefix_attests(
                        snap.prefix_hash,
                        *p,
                        &m.conversation_tokens,
                    ) && live_identity
                        .is_some_and(|id| snap.stream_identity() == id);
                    if !attested {
                        rejected += 1;
                    }
                    attested
                });
                if rejected > 0 {
                    eprintln!(
                        "[qwen-cache resume] {rejected} newer checkpoint(s) rejected: prefix hash does not attest the conversation (lcp={lcp})"
                    );
                }
                found
            } else {
                None
            };
            let resumed = if let Some(idx) = resume_idx {
                let rpos = m.prefill_checkpoints[idx].0;
                // RESTORE only (do NOT zero): roll the bundle's DeltaNet state
                // back to the checkpoint. Disjoint split: m.state and
                // m.prefill_checkpoints are different fields of `m`.
                let ok = if let (Some(b), Some(ck)) = (
                    m.state.as_mut().and_then(|s| {
                        (s.as_mut() as &mut dyn Any)
                            .downcast_mut::<hipfire_arch_qwen35::Qwen35Bundle>()
                    }),
                    m.prefill_checkpoints.get(idx),
                ) {
                    ck.1.restore_to(&mut b.dn_state, gpu).is_ok()
                } else {
                    false
                };
                if ok {
                    m.seq_pos = rpos;
                    // `resume_safe` guarantees compact_offset == 0, so setting
                    // seq_pos already points the KV write head at rpos — nothing
                    // to restore (checkpoints are only captured with offset 0).
                    m.conversation_tokens.truncate(rpos);
                    truncate_checkpoints(&mut m.prefill_checkpoints, idx + 1, gpu);
                    cached_tokens_count = rpos;
                    eprintln!(
                        "[qwen-cache resume] rewound to checkpoint pos={} (lcp={}, prior_len={}, rendered_len={}) — replaying {} tokens vs cold-prefilling {}",
                        rpos, lcp, prior_len, rendered.len(), rendered.len() - rpos, rendered.len(),
                    );
                    Some(rendered[rpos..].to_vec())
                } else {
                    None
                }
            } else {
                None
            };
            match resumed {
                Some(tail) => tail,
                None => {
                    // No usable checkpoint — full cold reset. DeltaNet recurrent
                    // state is non-reversible; treat as a miss. Inlined (not
                    // `full_reset_cold`) because a `&tokenizer` borrow of `m` is
                    // live here; these are disjoint field accesses. qwen35 state
                    // lives in the bundle (ModelState::Qwen35), not the always-None
                    // m.dn_state/m.kv_cache.
                    m.seq_pos = 0;
                    m.conversation_tokens.clear();
                    crate::common::free_checkpoints(&mut m.prefill_checkpoints, gpu);
                    if let Some(b) = m.state.as_mut().and_then(|s| {
                        (s.as_mut() as &mut dyn Any)
                            .downcast_mut::<hipfire_arch_qwen35::Qwen35Bundle>()
                    }) {
                        // Complete state reset (recurrence, scales, conv, EF, GDN
                        // carry and stream cursors): a cold restart must not let
                        // carry from the discarded prefix survive.
                        if let Err(e) = b.dn_state.reset(gpu) {
                            eprintln!("[qwen-cache] cold DeltaNet reset failed: {e}");
                        }
                    }
                    if let Some(b) = m.state.as_mut().and_then(|s| {
                        (s.as_mut() as &mut dyn Any)
                            .downcast_mut::<hipfire_arch_qwen35::Qwen35Bundle>()
                    }) {
                        b.kv_cache.compact_offset = 0;
                    }
                    if let Some(b) = m.state.as_mut().and_then(|s| {
                        (s.as_mut() as &mut dyn Any)
                            .downcast_mut::<hipfire_arch_llama::LlamaBundle>()
                    }) {
                        b.kv.compact_offset = 0;
                    }
                    rendered
                }
            }
        } else {
            // Pure forward extension: `lcp == prior_len && lcp < rendered.len()`.
            // The prior turn left the recurrent DeltaNet state at exactly
            // `prior_len`, so reusing KV/DeltaNet[0..lcp] and prefilling the new
            // suffix `rendered[lcp..]` (≥1 token, since lcp < rendered.len())
            // advances the state correctly with no rewind and no over-advance.
            // The exact-match edge (lcp == rendered.len()) no longer reaches here —
            // it degrades to checkpoint-resume / cold reset above.
            m.seq_pos = lcp;
            cached_tokens_count = lcp;
            rendered[lcp..].to_vec()
        }
    } else {
        turn_boundary = hipfire_runtime::prompt_frame::user_turn_resume_boundary(
            tokenizer,
            messages_history,
            &new_tokens,
        );
        new_tokens
    };

    // Jinja path renders the full conversation each turn. When the LCP cache
    // ran this turn (`cache_eligible`), it already managed seq_pos — set it to
    // the LCP on a forward-extension HIT, or full-reset on a MISS — so we must
    // NOT blanket-reset here (that would discard a valid cache hit and force a
    // cold re-prefill every turn). Only cold-reset when the cache did NOT run
    // (item #37): first turn (empty conversation) or no messages history. On turn 2+ in those
    // cases, reset BEFORE the budget guard + prefill so the full render writes
    // from position 0 rather than appending to the prior turn's dirty
    // DeltaNet/KV/checkpoint state. Uses `crate::common::free_checkpoints` (NOT a bare
    // `.clear()`) so the checkpoint GPU buffers are freed rather than leaked.
    if jinja_active && !cache_eligible && m.seq_pos > 0 {
        m.seq_pos = 0;
        m.conversation_tokens.clear();
        crate::common::free_checkpoints(&mut m.prefill_checkpoints, gpu);
        crate::common::free_checkpoints(&mut m.dflash_checkpoints, gpu);
        // Free the speculator's (relocated) checkpoint ring on reset — this AR
        // path is reachable by a DFlash-capable model.
        if let Some(s) = m.speculator.as_mut() {
            if let Err(e) = s.reset(gpu) {
                // G4.7: attest the reset attempt (invalidate + sync) so the
                // terminal reports whether retry is safe.
                let ep = crate::common::production_fail_closed_rollback(m, gpu, None, None);
                crate::common::emit_fail_closed_error(
                    stdout,
                    Some(id),
                    &format!("prompt-cache reset failed: {e}"),
                    "gpu",
                    true,
                    &ep,
                );
                return;
            }
        }
        // qwen35 recurrent state lives in the bundle (ModelState::Qwen35), not
        // the always-None m.dn_state/m.kv_cache. Canonical reset — no m-derived
        // loan spans this block (the `tokenizer` rebind below keeps later uses
        // on a fresh loan), so the whole-`m` call compiles. Error accumulation
        // replaces the swallowed memsets; on failure fail closed rather than
        // serving over dirty state.
        if let Err(e) = crate::common::reset_qwen35_recurrent(m, gpu) {
            let ep = crate::common::production_fail_closed_rollback(m, gpu, None, None);
            crate::common::emit_fail_closed_error(
                stdout,
                Some(id),
                &format!("prompt-cache reset failed: {e}"),
                "gpu",
                true,
                &ep,
            );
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
    // whole-`m` canonical reset call, so no loan spans it. Uses below
    // resolve to this binding; uses above resolved to the earlier one.
    let tokenizer = m.tokenizer.as_ref().unwrap();

    // KV-budget guard. The physical buffer is the hard cap; we must fit
    // prefill + generation + trailer in one allocation.
    let trailer = nl.len();
    // Full-render path: the generation budget is clamped to the room left in the
    // context (decode then ends with finish_reason "length" at the cap) instead of
    // wiping the session; only a render that itself does not fit (no room left)
    // reaches the refusal below.
    let max_tokens = if full_render {
        clamp_generation_to_context(
            max_tokens,
            m.seq_pos + new_tokens.len() + trailer,
            m.physical_cap,
        )
    } else {
        max_tokens
    };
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
        crate::dense::emit_active_attempt_error(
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
    // Special-token attractor blocking (#111). Resolve the token IDs once;
    // each pair is `Some` only when the tokenizer registers both opener
    // and closer as single special tokens (Qwen3+ vocabs). Older vocabs
    // return `None` and the block is silently skipped — no behavior
    // change.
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
    emit_generation_start(selected_route, stdout, id, started_in_think);
    let t0 = Instant::now();

    // The Qwen3.5 multi-turn branch: prefill only the NEW turn tokens,
    // continuing from `m.seq_pos` (KV cache + DeltaNet state are cumulative).
    //
    // Keyed on the ROUTE, not on `caps().has_deltanet`. The capability means
    // "has GatedDeltaNet state", which is now true of an arch that is NOT
    // Qwen35 — arch 17, the qwen3.5 multi-vector embedding encoder — so using
    // it as a proxy for "the state is a `Qwen35Bundle`" made this branch
    // downcast the wrong type and panic the daemon on a `generate` request.
    // `GenerationRoute::runs_qwen35_ar_body` names the routes that land here
    // with that bundle: `QwenAr`, and `QwenDflash` when the speculative arm
    // declines the request and falls back to AR.
    if selected_route.runs_qwen35_ar_body() {
        let b = m
            .state
            .as_mut()
            .and_then(|s| {
                (s.as_mut() as &mut dyn Any).downcast_mut::<hipfire_arch_qwen35::Qwen35Bundle>()
            })
            .unwrap();
        let config = &b.config;
        let weights = &b.weights;
        let scratch = &b.scratch;
        let kv = &mut b.kv_cache;
        let dn = &mut b.dn_state;
        // Cold-reset after uncommitted AR prefill/decode failure. Mirrors
        // multi-GPU `reset_pp_uncommitted_state!` and the prefill-abort path:
        // DN is non-reversible, so partial forward must not poison the next
        // turn. Adaptive poison stays sticky (`clear_adaptive_poison: false`).
        macro_rules! reset_ar_uncommitted_state {
            () => {{
                debug_assert!(qwen_ar_forward_fail_action().reset_uncommitted_state);
                debug_assert!(!qwen_ar_forward_fail_action().clear_adaptive_poison);
                // Complete owner reset (every family, GDN carry, cursors).
                let _ = dn.reset(gpu);
                kv.compact_offset = 0;
                if let Some(ad) = m.kv_adaptive.as_mut() {
                    if !ad.is_poisoned() {
                        ad.reset_with_cache(gpu, kv);
                    }
                }
                m.seq_pos = 0;
                m.conversation_tokens.clear();
                crate::common::free_checkpoints(&mut m.prefill_checkpoints, gpu);
            }};
        }

        // Prefill this turn's tokens via the batched prefill entry point.
        // On gfx11+ for MQ4/HFQ4/MQ6/HFQ6 weights this hits the WMMA GEMM
        // fast path; other archs fall back to dp2 / FP16-packed / scalar
        // variants. The one sequential hotspot inside is the gated_delta_net
        // Q8 state update (N sequential per-token calls per LA layer, byte-
        // exact with decode to keep the quality gate green).
        //
        // Note: forward_prefill_batch launches HIP kernels asynchronously.
        // The t_prefill mark below lives AFTER the first sample_top_p, whose
        // D2H readback of tok0 forces a device sync — that's the point at
        // which the first token is actually ready to stream. Placing the
        // mark earlier captures CPU-dispatch time, which under-reports
        // prefill by a large factor (prefill_tok_s ~5–10× too optimistic).
        //
        // Prefill loop with abort support. The CLI sends
        // `{type:"abort","id":"..."}` when the HTTP client closes the
        // connection (curl `-m` timeout, Pi/opencode response timer
        // fired, etc.); the stdin reader thread sets the abort flag
        // and the chunk loop below picks it up. The prefill
        // is manually chunked at the ordinary prefill outer bound so abort
        // latency is bounded to one chunk (~5 s on gfx1151 at 50 tps).
        //
        // On abort, DeltaNet's non-reversible state means we can't
        // rewind to the pre-prefill position — full reset (seq_pos=0,
        // conversation_tokens cleared, DN s/conv buffers zeroed,
        // KV compact_offset=0). Next request hits cache miss and
        // does a full re-prefill from scratch, which is the same cost
        // as letting the abandoned prefill drain — but the client
        // gets control back immediately instead of waiting.
        // The newest user-turn boundary stays pinned in the checkpoint ring
        // until the next user turn; a tool-result request keeps the previous one.
        // The snapshot sits on the newest existing chunk end at or before the
        // boundary: the chunk plan is untouched (numerics-neutral).
        let mut turn = speculative::TurnCheckpoint {
            boundary: turn_boundary,
            pin: m.user_turn_ckpt,
        };
        let mut prefill_aborted = false;
        // Manually chunk the prefill so the abort check fires
        // between batches. Outer chunks follow the admitted ordinary
        // ceiling (the same decision the forward below enforces) with the
        // serve tail rule (1025→1024+1); the inner forward re-admits per
        // chunk, so a smaller memory admission only narrows chunks, never
        // breaks them. At the 512 ceiling this is `min(remaining, 512),
        // identical to the legacy split.
        // Adaptive-KV keeps the hard `PREFILL_MAX_BATCH` (256) cap so the
        // controller's margin and maybe_downshift boundaries stay exact.
        let chunk_max = if m.kv_adaptive.is_some() {
            qwen35::PREFILL_MAX_BATCH
        } else {
            let deduction =
                qwen35::prefill::request_kv_growth_deduction(gpu, kv, m.seq_pos + new_tokens.len());
            match qwen35::prefill::ordinary_prefill_chunk_limit_deducting(
                gpu,
                weights,
                config,
                dn,
                kv,
                Some(scratch),
                deduction,
            ) {
                Ok(limit) => limit,
                Err(e) => {
                    eprintln!("ar prefill: chunk-limit query failed ({e}); keeping legacy ceiling");
                    qwen35::prefill_max_batch(gpu)
                }
            }
        };
        let mut start = 0usize;
        while start < new_tokens.len() {
            if check_abort(id) {
                prefill_aborted = true;
                break;
            }
            let remaining = new_tokens.len() - start;
            // The armed 27B NPU trunk doubles a full-bank chunk into one bank pair; `first` is
            // the chunk an unpaired prefill runs here, which places the user-turn snapshot.
            let first = qwen35::prefill::ordinary_serve_prefill_chunk_len(remaining, chunk_max)
                .unwrap_or(remaining.min(chunk_max).max(1));
            let ceiling = hipfire_arch_qwen35::npu_trunk::outer_chunk_rows(
                scratch, chunk_max, m.seq_pos, remaining,
            );
            let outer = qwen35::prefill::ordinary_serve_prefill_chunk_len(remaining, ceiling)
                .unwrap_or(remaining.min(ceiling).max(1));
            speculative::take_turn_checkpoint_before_chunk(
                &mut m.prefill_checkpoints,
                dn,
                kv,
                gpu,
                m.seq_pos,
                first,
                ckpt_max(),
                &mut turn,
                // Committed conversation + the chunks forwarded so far.
                (&m.conversation_tokens, &new_tokens[..start]),
            );
            m.user_turn_ckpt = turn.pin;
            let end = (start + outer).min(new_tokens.len());
            let chunk = &new_tokens[start..end];
            if let Err(e) = qwen35::forward_prefill_batch_ordinary(
                gpu, weights, config, chunk, m.seq_pos, kv, dn, scratch,
            ) {
                // G4.7 fail-closed: attested rollback + correlated error
                // (no done, no cache store). Terminal identical except
                // `rolled_back` is now attested.
                let _ = (kv, dn, weights, config, scratch);
                let ep = crate::common::production_fail_closed_rollback(m, gpu, None, None);
                crate::common::emit_fail_closed_error(
                    stdout,
                    Some(id),
                    &qwen_ar_forward_fail_message("forward_prefill_batch", e),
                    "internal",
                    false,
                    &ep,
                );
                return;
            }
            m.seq_pos += chunk.len();
            crate::common::emit_prefill_progress(
                stdout,
                id,
                Some(active_attempt_id()),
                end,
                new_tokens.len(),
            );
            // Adaptive KV: downshift BETWEEN prefill chunks the moment the
            // start-tier (q8/fwht4) buffer fills, so a long prompt can't
            // overflow the floor-sized buffer before decode begins. The
            // controller's margin (>= PREFILL_MAX_BATCH) guarantees the chunk
            // that trips a threshold still wrote in-bounds; this call then
            // re-quantizes [0, seq_pos) down a tier, freeing room for the next
            // chunk. `m.kv_adaptive` is disjoint from the live kv/dn borrows.
            if let Some(ad) = m.kv_adaptive.as_mut() {
                match ad.maybe_downshift(gpu, kv, m.seq_pos) {
                    Ok(steps) => {
                        for step in steps {
                            eprintln!(
                                "[adaptive-kv] downshift @ pos {} (prefill): {:?} (K={:?} V={:?})",
                                m.seq_pos, step, ad.cur_k, ad.cur_v
                            );
                        }
                    }
                    Err(e) => {
                        eprintln!(
                                "[adaptive-kv] maybe_downshift error @ pos {} (prefill): {:?} — poisoning model",
                                m.seq_pos, e
                            );
                        // G4.7 fail-closed: DN already advanced — full
                        // attested rollback. Keeps `transient`/retryable;
                        // only `rolled_back` is now attested.
                        // maybe_downshift already poisons on partial failure; surface hard.
                        let _ = (kv, dn, weights, config, scratch);
                        let ep = crate::common::production_fail_closed_rollback(m, gpu, None, None);
                        crate::common::emit_fail_closed_error(
                            stdout,
                            Some(id),
                            &format!("adaptive KV transition failed during prefill: {e}"),
                            "transient",
                            true,
                            &ep,
                        );
                        return;
                    }
                }
            }
            // Snapshot the recurrent state every ckpt_interval() tokens so a
            // later divergent render can resume here instead of cold. `dn`
            // (&mut m.dn_state) and &mut m.prefill_checkpoints are disjoint
            // fields, so this composes with the live kv/dn borrows.
            // The bank-boundary state of a pair first, then the stride snapshot that spares
            // the pinned user-turn snapshot.
            hipfire_arch_qwen35::npu_trunk::take_pair_checkpoint(
                scratch,
                &mut m.prefill_checkpoints,
                dn,
                kv,
                gpu,
                ckpt_interval(),
                ckpt_max(),
                &mut turn,
                m.seq_pos,
                (&m.conversation_tokens, &new_tokens[..end]),
            );
            m.user_turn_ckpt = turn.pin;
            speculative::take_turn_checkpoint(
                &mut m.prefill_checkpoints,
                dn,
                kv,
                gpu,
                m.seq_pos,
                ckpt_interval(),
                ckpt_max(),
                turn,
                // Committed conversation + the chunk forwarded so far.
                (&m.conversation_tokens, &new_tokens[..end]),
            );
            start = end;
        }
        if prefill_aborted {
            // Drop live bundle borrows (kv/dn) before production rollback, which
            // reborrows m.state for the authoritative fail-closed reset+sync.
            let _ = (kv, dn, weights, config, scratch);
            let ep = crate::common::production_fail_closed_rollback(m, gpu, None, None);
            crate::common::emit_spec_cancel_after_rollback(stdout, id, 0, &ep);
            return;
        }
        // Adaptive KV: after prefill, downshift any tiers whose threshold the
        // prefill already crossed (so the q8/start buffer never overflows before
        // decode starts). `kv` (=m.kv_cache) and m.kv_adaptive are distinct
        // fields → NLL splits the borrow.
        if let Some(ad) = m.kv_adaptive.as_mut() {
            match ad.maybe_downshift(gpu, kv, m.seq_pos) {
                Ok(applied) => {
                    for step in &applied {
                        eprintln!(
                            "[adaptive-kv] downshift @ pos {}: {:?} (K={:?} V={:?})",
                            m.seq_pos, step, ad.cur_k, ad.cur_v
                        );
                    }
                }
                Err(e) => {
                    eprintln!(
                        "[adaptive-kv] maybe_downshift error @ pos {} (post-prefill): {:?} — poisoning model",
                        m.seq_pos, e
                    );
                    // G4.7 fail-closed: DN already advanced — full attested
                    // rollback (this site previously had no reset; the next
                    // turn would prefill over drifted state). Keeps
                    // `transient`/retryable; only `rolled_back` attested.
                    let _ = (kv, dn, weights, config, scratch);
                    let ep = crate::common::production_fail_closed_rollback(m, gpu, None, None);
                    crate::common::emit_fail_closed_error(
                        stdout,
                        Some(id),
                        &format!("adaptive KV transition failed after prefill: {e}"),
                        "transient",
                        true,
                        &ep,
                    );
                    return;
                }
            }
        }
        // The single prefill→decode fence (never per chunk or checkpoint): the
        // GDN stream transitions to Sealed at the actual prompt end before
        // decode/verify may read its Q8/EF state.
        if let Err(e) = dn.seal_streams(gpu, m.seq_pos) {
            let _ = (kv, dn, weights, config, scratch);
            let ep = crate::common::production_fail_closed_rollback(m, gpu, None, None);
            crate::common::emit_fail_closed_error(
                stdout,
                Some(id),
                &format!("GDN stream seal failed after prefill: {e}"),
                "internal",
                false,
                &ep,
            );
            return;
        }
        m.conversation_tokens.extend_from_slice(&new_tokens);

        // serve-fault-inject: one-shot after GPU/KV/recurrent mutation, before
        // any token/reasoning/tool_calls/commit_ready visibility. Only drop
        // live bundle borrows when the fault actually fires (rollback needs
        // &mut m.state).
        #[cfg(feature = "serve-fault-inject")]
        if FAULT_AFTER_PREFILL_ARMED.with(|c| c.get()) && matches!(m.arch_id, 5 | 6) {
            let _ = take_fault_after_prefill();
            let _ = (kv, dn, weights, config, scratch);
            let ep = crate::common::production_fail_closed_rollback(m, gpu, None, None);
            crate::common::emit_fail_closed_error(
                stdout,
                Some(id),
                "injected fault after prefill",
                "gpu",
                true,
                &ep,
            );
            return;
        }

        // ngram scope for the repeat penalty: ONLY generated tokens (never the
        // prompt). Prior design included the user's prompt as an anti-loop
        // anchor, but that penalizes the very tokens we're asked to recall
        // (names, numbers, facts) under MQ4/MQ6 quantizations that are more
        // RP-sensitive than llama.cpp's Q4_K. First sample: empty scope (no
        // generated tokens yet); subsequent samples: generated-so-far only.
        let ngram_scope_start = m.conversation_tokens.len();
        // Boundary marker for the prompt-cache: the model's verbatim
        // emitted tokens start here. Used after the decode loop to
        // slice out cached_seq for `asst_turn_cache`. Equal to
        // ngram_scope_start by construction; aliased for readability.
        let decode_start_tokens_idx = ngram_scope_start;

        // Generate. GPU-side sampling eliminates per-token logits download +
        // CPU softmax + CPU repeat penalty. Closes the 2× gap between raw
        // bench throughput and daemon throughput.
        //
        // Kernel signature reads `repeat_tokens[0..repeat_window]`, so we
        // only need to upload the tokens that will actually be read — no
        // need to clear the buffer between calls. The upload is on the same
        // stream as the sample kernel launch, so the copy and compute pipeline
        // naturally.
        let vocab_size = config.vocab_size;
        let mut rng_state: u32 = request_seed;
        // Effective penalty window = request `repeat_window` (default 128),
        // bounded by the GPU repeat_buf capacity (2048). The buffer is sized
        // large so presence/frequency penalties CAN use a wider window when a
        // request asks for it, but the default stays at the historical 128 —
        // we do NOT widen the repeat-penalty window for all traffic.
        let repeat_buf_cap = (scratch.repeat_buf.buf.size() / 4).min(repeat_window.max(1));

        // Build the list of paired (open, close) attractor pairs once;
        // sampler::collect_unclosed_attractor_blocks decides per-call
        // which openers (if any) trip the depth threshold.
        let attractor_pairs: Vec<(u32, u32)> = tool_call_pair
            .into_iter()
            .chain(think_pair.into_iter())
            .collect();

        // ── Grammar-guided decoding setup ───────────────────────────
        //
        // When the request carries tools, build a qwen35 grammar matcher
        // and pin a vocab-sized decoded-text vector for mask construction.
        // The matcher constrains sample-time logits the moment the model
        // commits to `<tool_call>` — preventing the qwen3.6:27b "ChatML
        // noise as tool_call body" attractor observed in Pi turn 12 (the
        // model emitted `<|im_start|>assistant "..."}}` between the open
        // and close tags, breaking JSON parse → daemon emitted
        // `finish_reason: "stop"` with garbage content → Pi agent loop
        // terminated). See `crates/hipfire-arch-qwen35/src/grammar.rs`
        // for the state machine and the V4F path
        // (`crates/hipfire-arch-deepseek4/src/grammar.rs`) for the
        // structurally-similar DSML grammar.
        //
        // Disable with `HIPFIRE_QWEN35_GRAMMAR=0` for A/B comparison.
        let grammar_enabled = qwen35_grammar_enabled(&m.model_path);
        let tool_schemas_qwen: Vec<saddle_core::grammar::json::ToolSchema> = if grammar_enabled {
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
                            Some(saddle_core::grammar::json::ToolSchema { name, required })
                        })
                        .collect()
                })
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let grammar_active = !tool_schemas_qwen.is_empty();
        let mut grammar_matcher = saddle_core::grammar::json::Matcher::with_config(
            tool_schemas_qwen,
            hipfire_loader::carrier_for(m.arch_id)
                .map(|c| c.grammar_config())
                .unwrap_or_default(),
        );
        // One-time vocab decode for token mask construction. Reuses the
        // model-level cache so subsequent requests on the same model skip
        // the ~150k-entry decode.
        let qwen_grammar_vocab: Option<std::sync::Arc<Vec<String>>> = if grammar_active {
            if m.decoded_vocab.is_none() {
                let n = tokenizer.vocab_size();
                let v: Vec<String> = (0..n).map(|id| tokenizer.decode(&[id as u32])).collect();
                m.decoded_vocab = Some(std::sync::Arc::new(v));
            }
            m.decoded_vocab.clone()
        } else {
            None
        };
        let empty_vocab: Vec<String> = Vec::new();
        let grammar_vocab: &[String] = qwen_grammar_vocab
            .as_deref()
            .map(|v| v.as_slice())
            .unwrap_or(&empty_vocab);
        let mut grammar_mask: Vec<bool> = vec![true; grammar_vocab.len()];

        // First sample: use conversation so far as scope.
        let ngram_scope = &m.conversation_tokens[ngram_scope_start..];
        // #111 attractor block: empty `ngram_scope` on first sample (no
        // generated tokens yet), so the unclosed-depth is always 0 and
        // `blocked` is empty. Still call collect_* for symmetry with
        // the loop body, in case a future change moves this block into
        // a multi-step warmup.
        let mut blocked0: Vec<u32> = Vec::new();
        sampler::collect_unclosed_attractor_blocks(
            ngram_scope,
            &attractor_pairs,
            20,
            2,
            &mut blocked0,
        );
        let cfg0 = SamplerConfig {
            temperature: temp,
            top_p,
            repeat_penalty,
            // Window is bounded by the GPU repeat_buf capacity (sized
            // at 64 in ForwardScratch::new). Pre-PR3 code did this
            // bound by setting `scope_start = len - repeat_buf_cap`
            // and passing `scope.len()` to the kernel; we let
            // sampler::sample do the same `min(window, buf_cap)`
            // internally.
            repeat_window: repeat_buf_cap,
            presence_penalty,
            frequency_penalty,
            blocked_tokens: blocked0,
            top_k,
            min_p,
        };
        // Grammar-gated sample: GPU fast path when the matcher is free
        // (the common case — no tool_call mid-flight); CPU slow path when
        // the matcher is constraining, so we can apply the token mask to
        // the logits before sampling. See setup block above for rationale.
        let tok0 = if grammar_active && !grammar_matcher.is_free() {
            let mut logits = gpu
                .download_f32(&scratch.logits)
                .unwrap_or_else(|_| vec![0.0f32; vocab_size]);
            grammar_matcher.token_mask(grammar_vocab, &mut grammar_mask);
            saddle_core::grammar::json::Matcher::apply_mask_to_logits(&grammar_mask, &mut logits);
            sampler::sample_cpu(&mut logits, ngram_scope, &cfg0)
        } else {
            sampler::sample(
                gpu,
                &scratch.logits,
                &scratch.sample_buf,
                &scratch.repeat_buf,
                vocab_size,
                ngram_scope,
                &cfg0,
                &mut rng_state,
            )
        };
        if grammar_active {
            let text = tokenizer.decode(&[tok0]);
            grammar_matcher.advance(&text);
        }
        // First token is ready (sample_top_p's D2H forces GPU sync). This is
        // the user-observable "time to first token" boundary — prefill above,
        // decode loop below.
        let t_prefill = Instant::now();
        let mut next_token = tok0;

        let mut generated = 0;
        let mut streamed_tokens: Vec<u32> = Vec::new();
        // Raw bytes of `streamed_tokens`, grown one token at a time
        // (`decode_token_bytes_into`) instead of re-decoding the whole
        // history every token. Its length is the filter's fed offset.
        let mut stream_bytes: Vec<u8> = Vec::new();
        // Increment-A semantic producer: sole authority for client-visible text
        // and structured tool_calls on this AR path. Raw token commit stays
        // upstream via `commit_and_observe` (conversation_tokens / streamed /
        // seq_pos advance before classify).
        let mut semantic =
            QwenArSemanticProducer::new_with_tool_protocol(id, started_in_think, tools_nonempty)
                .with_stop(stop)
                .with_min_tokens(min_tokens, 0);
        let mut alert_fired = false;
        // max_think_tokens enforcement state. think_count increments only
        // while we observe ourselves to be inside a `<think>...</think>`
        // block via the same decoded-text scan budget_alert uses. When the
        // cap is hit we splice "</think>\n" into the stream (KV write +
        // stdout emit + advance generated), permanently latch force-answer
        // for any reopened span, and bound the answer tail below.
        let mut think_count: usize = 0;
        let mut prev_in_think: bool = false;
        // Force-answer is a ONE-SHOT signal (check_force_answer clears on read),
        // but 35b-a3b re-opens <think> after a forced close and then thinks
        // unbounded until the client times out. Latch it for the rest of the
        // turn: a re-opened <think> is re-closed, and (for single-token
        // think-open vocabs) the open token is blocked outright so the model
        // commits to its answer instead of looping back into thinking.
        let mut force_answer_latched = false;
        let think_open_tok = tokenizer.special_token_id("<think>");
        // Hard bound on TOTAL thinking across the turn (re-arm-proof, unlike the
        // per-block max_think_tokens which resets on each re-opened <think>).
        // 0 = off. At the cap we force-close + block <think> (best effort to make
        // the model answer); if it's STILL thinking a margin past the cap, we
        // force EOS so the turn can't run unbounded — 35b-a3b re-opens <think>
        // after the one-shot force-answer and out-thinks client timeouts.
        let max_total_think = hipfire_runtime::config::get().max_total_think_tokens;
        let mut total_think_tokens: usize = 0;
        // Post-latch answer bound (see the _multi decode path for rationale): the
        // +256 EOS below only counts in-think tokens, so a non-think ramble or a
        // re-open loop after the cap latches would run to max_tokens. Hard-EOS
        // once generation runs this many tokens past the latch.
        let post_latch_answer_budget: usize =
            hipfire_config::developer_var("HIPFIRE_POST_LATCH_ANSWER_TOKENS")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(768);
        let mut latch_gen_mark: Option<usize> = None;

        // N-gram loop detector: track 4-gram token sequences. When any
        // 4-gram repeats more than `ngram_loop_threshold` times in the
        // last `ngram_window` tokens, force EOS. This catches answer-phase
        // repetition loops that the think cap and repeat penalty miss.
        // Operates on token IDs (no decode overhead).
        // Implementation lives in `hipfire_runtime::loop_guard`; defaults read from
        // HIPFIRE_NGRAM_LOOP_THRESHOLD (default 8, 0 = disabled) and
        // HIPFIRE_NGRAM_WINDOW (default 256). See loop_guard.rs.
        let loop_guard =
            hipfire_runtime::loop_guard::LoopGuard::from_config(hipfire_runtime::config::get());

        // `while` instead of `for 0..max_tokens` so budget-alert injection
        // (which increments `generated` beyond the iteration count) can't
        // push generated past max_tokens: each loop start rechecks the cap.
        while generated < max_tokens {
            // Decode-side abort check. Client cancel (Pi 4-min idle
            // timeout firing while the CLI buffers tokens for tool-call
            // detection — wire shows zero output until `done`) sends
            // `{type:"abort","id":"..."}` over stdin; the reader thread
            // latches abort on the active terminal-control transaction and we bail at the next iteration.
            // Emit aborted+done so the CLI's drain loop terminates
            // cleanly without an extra max_tokens worth of wasted decode.
            if check_abort(id) {
                // Drop live bundle borrows before the epilogue. At this loop
                // top every fed token is already committed (`conversation_tokens`
                // / `seq_pos`), the sampled `next_token` is not yet fed: the
                // state is a committed prefix, kept for the next request when
                // the configuration is the validated one; else the full
                // fail-closed reset. Terminal is aborted+done only when attested.
                let _ = (kv, dn, weights, config, scratch);
                let eligible = ar_cancel_keeps_committed_prefix(m);
                let ep = crate::common::production_cancel_epilogue(m, gpu, eligible);
                crate::common::emit_spec_cancel_after_rollback(stdout, id, generated, &ep);
                return;
            }
            // VMM continuous batching: a serve-batched peer is waiting and
            // this request may join the batch (the daemon granted a permit).
            // Promote at this committed boundary — `next_token` is the
            // pending seed, not yet fed — instead of making the peer wait
            // for this whole generation. Features the batch lane does not
            // carry (grammar, budget alerts, logprobs, adaptive KV)
            // keep the request here; think budgets/latches continue per lane
            // (`vmm_conv::ThinkCtl`) and stop strings in the moved producer.
            if let Some(permit) = crate::batch::promotion_permit().filter(|_| {
                crate::batch::promotion_wanted(generated)
                    && !grammar_active
                    && budget_alert_at_tok == 0
                    && logprobs_top_k.is_none()
                    && m.kv_adaptive.is_none()
            }) {
                let boundary = crate::batch::SingletonBoundary {
                    id,
                    permit,
                    config,
                    kv: &mut *kv,
                    dn: &mut *dn,
                    position: m.seq_pos,
                    pending_seed: next_token,
                    sampler: SamplerConfig {
                        temperature: temp,
                        top_p,
                        repeat_penalty,
                        repeat_window: repeat_buf_cap,
                        presence_penalty,
                        frequency_penalty,
                        blocked_tokens: Vec::new(),
                        top_k,
                        min_p,
                    },
                    rng_state,
                    // The executor's history already holds the pending seed
                    // (pushed at its pick); the singleton pushes it when fed.
                    history: m.conversation_tokens[ngram_scope_start..]
                        .iter()
                        .copied()
                        .chain(std::iter::once(next_token))
                        .collect(),
                    prompt_len: ngram_scope_start,
                    conversation_tokens: m.conversation_tokens.clone(),
                    streamed_tokens: streamed_tokens.clone(),
                    bytes_fed_to_filter: stream_bytes.len(),
                    created_at: t0,
                    prefill_done_at: t_prefill,
                    first_token_at: (generated > 0).then_some(t_prefill),
                    started_in_think,
                };
                match crate::batch::promote_singleton(gpu, boundary) {
                    Ok((pending, progress, state)) => {
                        // The bundle now holds a fresh owner: its conversation
                        // (tokens + resume checkpoints) moves with the swapped
                        // KV/DN into the lane, which keeps it for the next turn.
                        // The assistant-turn cache is not tied to an owner.
                        m.seq_pos = 0;
                        m.conversation_tokens.clear();
                        let checkpoints = std::mem::take(&mut m.prefill_checkpoints);
                        crate::common::free_checkpoints(&mut m.dflash_checkpoints, gpu);
                        if let Some(spec) = m.speculator.as_mut() {
                            if let Err(e) = spec.reset(gpu) {
                                eprintln!("[vmm-promote] speculator reset after promotion: {e}");
                            }
                        }
                        crate::common::fail_closed_invalidate_graphs_and_replay(gpu);
                        // A prepared PM4/AQL replay route bakes the old KV/DN
                        // addresses (no per-call binding check): drop it so
                        // the next singleton forward re-records on the new
                        // owners.
                        gpu.replay.rearm_after_layout_growth();
                        eprintln!(
                            "[vmm-promote] id={id} promoted from AR singleton at generated={generated} position={}",
                            progress.seq_pos
                        );
                        crate::batch::put_promoted(crate::batch::PromotedRequest {
                            pending,
                            progress,
                            state,
                            producer: semantic,
                            loop_guard,
                            kind: crate::batch::PromotedDecode::Ar,
                            seed_emitted: false,
                            conv: crate::vmm_conv::PromotedConv {
                                think: Some(crate::vmm_conv::ThinkCtl {
                                    max_think_tokens,
                                    max_total_think,
                                    post_latch_budget: post_latch_answer_budget,
                                    think_count,
                                    prev_in_think,
                                    total_think_tokens,
                                    force_answer_latched,
                                    latch_gen_mark,
                                }),
                                checkpoints,
                                cached_tokens: cached_tokens_count,
                                prefill_tokens,
                            },
                        });
                        return;
                    }
                    Err(e) => eprintln!("[vmm-promote] id={id} stays singleton: {e}"),
                }
            }
            // Write this token's K/V to the cache BEFORE any client-visible
            // emit so a VMM map/growth failure cannot stream a token whose
            // trunk write never committed. Successful path still advances
            // conversation/stream state and emits with the same semantics as
            // before (generated++, push, committed, token text).
            // Past the warm-up this step is steady state: no legacy null-stream submission
            // until the iteration ends (`HIPFIRE_NULL_STREAM_LEDGER`).
            let _step = hip_bridge::null_stream::steady_step_after_warmup(
                generated,
                gpu.active_stream.is_some(),
            );
            if let Err(e) = qwen35::forward_scratch(
                gpu, weights, config, next_token, m.seq_pos, kv, dn, scratch,
            ) {
                // G4.7 fail-closed: attested rollback + correlated error
                // (no done, no cache store). Terminal identical except
                // `rolled_back` is now attested.
                let _ = (kv, dn, weights, config, scratch);
                let ep = crate::common::production_fail_closed_rollback(m, gpu, None, None);
                crate::common::emit_fail_closed_error(
                    stdout,
                    Some(id),
                    &qwen_ar_forward_fail_message("forward_scratch decode", e),
                    "internal",
                    false,
                    &ep,
                );
                return;
            }
            generated += 1;
            // Test-only fault seam (G4.7, mirrors dense G4.10): fires after the
            // first decode forward's GPU/KV mutation, before any token
            // visibility. Same fail-closed terminal as the prefill seam.
            if generated == 1 && crate::common::take_generation_fault_after_first_decode() {
                let _ = (kv, dn, weights, config, scratch);
                let ep = crate::common::production_fail_closed_rollback(m, gpu, None, None);
                crate::common::emit_fail_closed_error(
                    stdout,
                    Some(id),
                    "injected fault after first decode",
                    "gpu",
                    true,
                    &ep,
                );
                return;
            }
            // Incremental UTF-8 + filter routing via producer-owned
            // commit-then-classify. Raw commit (conversation/stream/seq_pos)
            // runs inside the closure before fallible classify; the token's
            // bytes are appended to the stream buffer and handed over as its
            // delta.
            let fed = stream_bytes.len();
            tokenizer.decode_token_bytes_into(next_token, &mut stream_bytes);
            let new_bytes = &stream_bytes[fed..];
            let elapsed_ms = t0.elapsed().as_millis() as u64;
            match semantic.commit_and_classify(
                stdout,
                next_token,
                || {
                    let pos = qwen_ar_raw_commit_token(
                        &mut m.conversation_tokens,
                        &mut streamed_tokens,
                        &mut m.seq_pos,
                        next_token,
                        QwenArRawCommitDisposition::ClassifiedVisible,
                    );
                    (pos, new_bytes)
                },
                |pos, out| {
                    crate::common::emit_committed_event(out, id, next_token, pos, elapsed_ms);
                },
            ) {
                // Decoded EOT or user stop sequence, neither emitted; stop generation.
                Ok(true) => break,
                Ok(false) => {}
                Err(err) => {
                    emit_error_with_id(stdout, id, &err.to_string());
                    return;
                }
            }
            // Checkpoint during decode too, so a long generated turn (e.g. a
            // big code emission) can be resumed mid-region if the NEXT turn's
            // render diverges within it — without replaying the whole
            // generation.
            speculative::take_dn_checkpoint_pinned(
                &mut m.prefill_checkpoints,
                dn,
                kv,
                gpu,
                m.seq_pos,
                ckpt_interval(),
                ckpt_max(),
                m.user_turn_ckpt,
                // `conversation_tokens` IS the forwarded stream here (each
                // token is committed as it is forwarded).
                (&m.conversation_tokens, &[]),
            );
            // Adaptive KV: downshift K/V precision as seq_pos crosses capacity
            // thresholds. `kv` (=m.kv_cache) and m.kv_adaptive are distinct
            // fields → NLL splits the borrow.
            if let Some(ad) = m.kv_adaptive.as_mut() {
                match ad.maybe_downshift(gpu, kv, m.seq_pos) {
                    Ok(applied) => {
                        for step in &applied {
                            eprintln!(
                                "[adaptive-kv] downshift @ pos {}: {:?} (K={:?} V={:?})",
                                m.seq_pos, step, ad.cur_k, ad.cur_v
                            );
                        }
                    }
                    Err(e) => {
                        eprintln!(
                            "[adaptive-kv] maybe_downshift error @ pos {} (decode): {:?} — poisoning model",
                            m.seq_pos, e
                        );
                        // G4.7 fail-closed: DN already advanced — full attested
                        // rollback (this site previously had no reset; the next
                        // turn would prefill over drifted state). Keeps
                        // `transient`/retryable; only `rolled_back` attested.
                        let _ = (kv, dn, weights, config, scratch);
                        let ep = crate::common::production_fail_closed_rollback(m, gpu, None, None);
                        crate::common::emit_fail_closed_error(
                            stdout,
                            Some(id),
                            &format!("adaptive KV transition failed during decode: {e}"),
                            "transient",
                            true,
                            &ep,
                        );
                        return;
                    }
                }
            }

            // Below `min_tokens` the sampled EOS is an ordinary token.
            // Once a tool span has a `<function=NAME>` header it keeps
            // going through EOS, <|im_end|>, and <|endoftext|>. A bare
            // `<tool_call>` still ends the turn. User stops return above;
            // the loop bound is the token budget.
            let end_on_terminator = semantic.last_stops_active
                && !semantic.router.masks_builtin_terminators()
                && (next_token == config.eos_token
                    || im_end_token == Some(next_token)
                    || tokenizer.is_terminator(next_token));
            if end_on_terminator {
                break;
            }

            // max_think_tokens enforcement. Track whether we're inside an
            // open <think>...</think> block and how many tokens we've
            // emitted there. When the cap is hit, splice "</think>\n" into
            // the stream (KV write + stdout emit + advance generated) so
            // the model commits to an answer with the remaining budget.
            // Same decoded-text scan budget_alert uses; counter is
            // incremented per-iteration only when we're still inside.
            // Force-close the <think> span when EITHER the max_think_tokens
            // budget is hit OR the CLI sent a `force_answer` signal (a turn
            // running long → make the model commit to its answer instead of
            // the client timing out mid-think and terminating the stream).
            let force_answer_now = check_force_answer(id);
            // Latch: the CLI's force_answer is one-shot, so remember it for the
            // rest of the turn to keep enforcing the commit on any <think> re-open.
            if force_answer_now {
                force_answer_latched = true;
            }
            if max_think_tokens > 0
                || force_answer_now
                || force_answer_latched
                || max_total_think > 0
            {
                let raw_str = std::str::from_utf8(&stream_bytes).unwrap_or("");
                let in_think = currently_in_think(raw_str, started_in_think);
                // Total-think bound (re-arm-proof). Count every think token; at the
                // cap, latch force-answer (force-close + block <think>); a margin
                // past the cap, hard-EOS so a model that keeps re-opening <think>
                // can't run the turn out to the client timeout.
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
                        eprintln!("[force-answer] id={} — closing <think> mid-turn to commit to the answer", id);
                    }
                    // Force-close. Encode the continuation and run each token
                    // through the KV write + emit path the same way a normally-
                    // sampled token does, so the model's next sample is
                    // conditioned on having "said" it (no hidden-state
                    // discontinuity). Respect max_tokens — clip if not enough
                    // room remains and bail.
                    let close_tokens = tokenizer.encode(&think_continuation());
                    let budget_left = max_tokens.saturating_sub(generated);
                    let take = close_tokens.len().min(budget_left);
                    for &t in &close_tokens[..take] {
                        // KV write before any emit — same contract as the main
                        // decode step (no token whose trunk write failed).
                        if let Err(e) = qwen35::forward_scratch(
                            gpu, weights, config, t, m.seq_pos, kv, dn, scratch,
                        ) {
                            let action = qwen_ar_forward_fail_action();
                            debug_assert!(!action.emit_failed_token);
                            if action.reset_uncommitted_state {
                                reset_ar_uncommitted_state!();
                            }
                            if action.emit_request_error {
                                write_error(
                                    stdout,
                                    id,
                                    &qwen_ar_forward_fail_message("forward_scratch think_close", e),
                                );
                            }
                            return;
                        }
                        // Keep the grammar matcher in sync over force-closed tokens,
                        // exactly as the normal sample path does. Without this, a
                        // tools request that force-closes <think> leaves the matcher
                        // in a stale state -> malformed/unparseable tool calls after
                        // the forced close.
                        if grammar_active {
                            grammar_matcher.advance(&tokenizer.decode(&[t]));
                        }
                        let fed = stream_bytes.len();
                        tokenizer.decode_token_bytes_into(t, &mut stream_bytes);
                        let new_bytes = &stream_bytes[fed..];
                        let elapsed_ms = t0.elapsed().as_millis() as u64;
                        let classified = semantic.commit_and_classify(
                            stdout,
                            t,
                            || {
                                let pos = qwen_ar_raw_commit_token(
                                    &mut m.conversation_tokens,
                                    &mut streamed_tokens,
                                    &mut m.seq_pos,
                                    t,
                                    QwenArRawCommitDisposition::ClassifiedVisible,
                                );
                                (pos, new_bytes)
                            },
                            |pos, out| {
                                crate::common::emit_committed_event(out, id, t, pos, elapsed_ms);
                            },
                        );
                        match classified {
                            Ok(true) => {
                                generated += 1;
                                break;
                            }
                            Ok(false) => {}
                            Err(err) => {
                                emit_error_with_id(stdout, id, &err.to_string());
                                return;
                            }
                        }
                        generated += 1;
                    }
                    think_count = 0;
                    prev_in_think = false;
                    if generated >= max_tokens {
                        break;
                    }
                }
            }

            // N-gram loop detector: check if any 4-gram in the recent window
            // repeats excessively. When detected, emit an info message and
            // force EOS to prevent wasting the remaining token budget on
            // repetitive output. Logic lives in `hipfire_runtime::loop_guard`.
            if let Some(hipfire_runtime::loop_guard::StopReason::NgramRepeat { count, .. }) =
                loop_guard.check(&streamed_tokens)
            {
                let window_len = loop_guard.window_len(streamed_tokens.len());
                emit_qwen_ar_info(
                    stdout,
                    id,
                    &format!(
                        "ngram loop detected (4gram repeated {}× in last {} tokens) — forcing EOS",
                        count, window_len
                    ),
                );
                break;
            }

            // Budget-alert injection: once we hit the configured token count,
            // splice the nudge text into the stream. Tokens are emitted to
            // stdout (so the client sees them) AND forward-fed through the KV
            // cache (so the model's next sample is conditioned on having
            // "said" them itself). Injected tokens count against `max_tokens`
            // — we never exceed the caller's requested budget — so we clip
            // the nudge if not enough room remains, and break out of the
            // outer loop if the budget is fully spent after injection.
            if !alert_fired
                && budget_alert_at_tok > 0
                && generated >= budget_alert_at_tok
                && !budget_alert_text.is_empty()
            {
                alert_fired = true;
                // Only inject while the model is inside an open <think> block.
                // The whole point of the feature is to nudge the model's
                // reasoning; firing past </think> just graffities the visible
                // answer with a system-alert string. Check the raw decoded
                // text rather than token IDs since <think> tokenizes as a
                // multi-token sequence in Qwen3.5's vocab.
                let raw_str = std::str::from_utf8(&stream_bytes).unwrap_or("");
                let in_think = currently_in_think(raw_str, started_in_think);
                if !in_think {
                    emit_qwen_ar_info(
                        stdout,
                        id,
                        "budget_alert skipped: not inside an open <think> block",
                    );
                    // Fall through — resample next token as normal
                    let ngram_scope = &m.conversation_tokens[ngram_scope_start..];
                    let mut blocked: Vec<u32> = Vec::new();
                    sampler::collect_unclosed_attractor_blocks(
                        ngram_scope,
                        &attractor_pairs,
                        20,
                        2,
                        &mut blocked,
                    );
                    block_terminators_while_in_tool_call(
                        &mut blocked,
                        semantic.router.masks_builtin_terminators(),
                        [config.eos_token, tokenizer.eos_id]
                            .into_iter()
                            .chain(im_end_token)
                            .chain(tokenizer.eot_id),
                    );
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
                    next_token = if grammar_active && !grammar_matcher.is_free() {
                        let mut logits = gpu
                            .download_f32(&scratch.logits)
                            .unwrap_or_else(|_| vec![0.0f32; vocab_size]);
                        grammar_matcher.token_mask(grammar_vocab, &mut grammar_mask);
                        saddle_core::grammar::json::Matcher::apply_mask_to_logits(
                            &grammar_mask,
                            &mut logits,
                        );
                        sampler::sample_cpu(&mut logits, ngram_scope, &cfg)
                    } else {
                        sampler::sample(
                            gpu,
                            &scratch.logits,
                            &scratch.sample_buf,
                            &scratch.repeat_buf,
                            vocab_size,
                            ngram_scope,
                            &cfg,
                            &mut rng_state,
                        )
                    };
                    if grammar_active {
                        let text = tokenizer.decode(&[next_token]);
                        grammar_matcher.advance(&text);
                    }
                    continue;
                }
                let nudge_tokens = tokenizer.encode(budget_alert_text);
                let budget_left = max_tokens.saturating_sub(generated);
                let nudge_len = nudge_tokens.len().min(budget_left);
                // KV headroom check — don't run past physical_cap. If we don't
                // have room for the clipped nudge, skip entirely rather than
                // emit a partial nudge that poisons the trajectory.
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
                        // KV before emit: budget-alert injection must not stream
                        // a token if trunk VMM/forward fails mid-nudge.
                        if let Err(e) = qwen35::forward_scratch(
                            gpu, weights, config, tok, m.seq_pos, kv, dn, scratch,
                        ) {
                            let action = qwen_ar_forward_fail_action();
                            debug_assert!(!action.emit_failed_token);
                            if action.reset_uncommitted_state {
                                reset_ar_uncommitted_state!();
                            }
                            if action.emit_request_error {
                                write_error(
                                    stdout,
                                    id,
                                    &qwen_ar_forward_fail_message(
                                        "forward_scratch budget_alert",
                                        e,
                                    ),
                                );
                            }
                            return;
                        }
                        let fed = stream_bytes.len();
                        tokenizer.decode_token_bytes_into(tok, &mut stream_bytes);
                        // Injected text still goes through producer filter/router
                        // so think markers never leak on the contract-v2 wire.
                        let new_bytes = &stream_bytes[fed..];
                        let elapsed_ms = t0.elapsed().as_millis() as u64;
                        let classified = semantic.commit_and_classify(
                            stdout,
                            tok,
                            || {
                                let pos = qwen_ar_raw_commit_token(
                                    &mut m.conversation_tokens,
                                    &mut streamed_tokens,
                                    &mut m.seq_pos,
                                    tok,
                                    QwenArRawCommitDisposition::ClassifiedVisible,
                                );
                                (pos, new_bytes)
                            },
                            |pos, out| {
                                crate::common::emit_committed_event(out, id, tok, pos, elapsed_ms);
                            },
                        );
                        match classified {
                            Ok(true) => {
                                generated += 1;
                                break;
                            }
                            Ok(false) => {}
                            Err(err) => {
                                emit_error_with_id(stdout, id, &err.to_string());
                                return;
                            }
                        }
                        generated += 1;
                    }
                } else if nudge_len < nudge_tokens.len() {
                    emit_qwen_ar_info(
                        stdout,
                        id,
                        &format!(
                            "budget_alert clipped or skipped: nudge_len={} budget_left={}",
                            nudge_len, budget_left
                        ),
                    );
                } else {
                    emit_qwen_ar_info(stdout, id, "budget_alert skipped: not enough KV headroom");
                }
                // Respect max_tokens: if injection used the remainder, bail
                // before sampling another model token.
                if generated >= max_tokens {
                    break;
                }
            }

            // Decide which paired-opener tokens (if any) trip the depth
            // threshold over a 20-token window. #111 attractor block —
            // cheap when not tripped, ~5 µs per blocked token when
            // tripped (single 4-byte H2D into the logits buffer
            // performed inside sampler::sample).
            let ngram_scope = &m.conversation_tokens[ngram_scope_start..];
            let mut blocked: Vec<u32> = Vec::new();
            sampler::collect_unclosed_attractor_blocks(
                ngram_scope,
                &attractor_pairs,
                20,
                2,
                &mut blocked,
            );
            // Once force-answer has latched, forbid re-opening <think> so the
            // model commits to its answer instead of thinking unbounded.
            if force_answer_latched {
                if let Some(t) = think_open_tok {
                    blocked.push(t);
                }
            }
            block_terminators_while_in_tool_call(
                &mut blocked,
                semantic.router.masks_builtin_terminators(),
                [config.eos_token, tokenizer.eos_id]
                    .into_iter()
                    .chain(im_end_token)
                    .chain(tokenizer.eot_id),
            );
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
            // Grammar-gated sample (see setup block + tok0 site above).
            // GPU sample is the fast path; CPU mask-then-sample is the
            // constrained slow path that prevents the Pi turn-12
            // ChatML-noise-in-tool_call-body attractor.
            next_token = if grammar_active && !grammar_matcher.is_free() {
                let mut logits = gpu
                    .download_f32(&scratch.logits)
                    .unwrap_or_else(|_| vec![0.0f32; vocab_size]);
                grammar_matcher.token_mask(grammar_vocab, &mut grammar_mask);
                saddle_core::grammar::json::Matcher::apply_mask_to_logits(
                    &grammar_mask,
                    &mut logits,
                );
                sampler::sample_cpu(&mut logits, ngram_scope, &cfg)
            } else {
                sampler::sample(
                    gpu,
                    &scratch.logits,
                    &scratch.sample_buf,
                    &scratch.repeat_buf,
                    vocab_size,
                    ngram_scope,
                    &cfg,
                    &mut rng_state,
                )
            };
            if grammar_active {
                let text = tokenizer.decode(&[next_token]);
                let was_detected = grammar_matcher.attractor_detected();
                grammar_matcher.advance(&text);
                if !was_detected && grammar_matcher.attractor_detected() {
                    eprintln!(
                        "[grammar-ngram] attractor detected in tool_call args at gen={} — forcing close",
                        generated,
                    );
                }
            }
        }
        // m.seq_pos is already the "next physical write slot" — advanced
        // per-token in the decode loop above. No post-loop fix-up needed.

        // ChatML requires \n after <|im_end|>. Run it through forward so KV cache
        // and DeltaNet state stay in sync with seq_pos. Trailer tokens use the same
        // producer-owned raw-commit entry as decode tokens, with intentionally-hidden
        // disposition so they never join streamed/client-visible classify.
        if im_end_token == Some(*m.conversation_tokens.last().unwrap_or(&0)) && !nl.is_empty() {
            for &t in &nl {
                if let Err(e) =
                    qwen35::forward_scratch(gpu, weights, config, t, m.seq_pos, kv, dn, scratch)
                {
                    let action = qwen_ar_forward_fail_action();
                    if action.reset_uncommitted_state {
                        reset_ar_uncommitted_state!();
                    }
                    if action.emit_request_error {
                        write_error(
                            stdout,
                            id,
                            &qwen_ar_forward_fail_message("forward_scratch trailer", e),
                        );
                    }
                    return;
                }
                // Producer-owned hidden commit: physical raw mutation + bookkeeping
                // once; no classify / no client-visible emit.
                let _ = semantic
                    .commit_raw(
                        stdout,
                        t,
                        QwenArRawCommitDisposition::IntentionallyHidden,
                        || {
                            let pos = qwen_ar_raw_commit_token(
                                &mut m.conversation_tokens,
                                &mut streamed_tokens,
                                &mut m.seq_pos,
                                t,
                                QwenArRawCommitDisposition::IntentionallyHidden,
                            );
                            (pos, Vec::<u8>::new())
                        },
                        |_pos, _out| {},
                    )
                    .expect("hidden commit never classifies");
            }
        }

        // ── semantic finish: tool_calls + cache + done ─────────────
        //
        // QwenArSemanticProducer is the sole wire authority for this AR path.
        // Raw streamed_tokens still hold full protocol bytes for KV replay;
        // client tokens were already stripped of markers during the loop.
        // Length-cap never exposes executable calls; malformed without
        // length fails closed (error, no tool_calls, no asst_turn_cache).
        // Decoded EOT on the final budget token beats length.
        // Open think → reasoning-only stop (no calls) via finish().
        // finish() shares the same drain + classify path as unit tests.
        let hit_length_cap = generated >= max_tokens;
        let (finish, visible_for_cache) = match semantic.finish(stdout, hit_length_cap) {
            Ok(pair) => pair,
            Err(err) => {
                emit_error_with_id(stdout, id, &err.to_string());
                return;
            }
        };
        //
        // Timing + pending done are fixed before handshake so commit_ready
        // carries the exact eventual done payload. Abort rolls back + emits
        // one cancellation lifecycle (or fail-closed error if unattested).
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
        let mut pending_done = qwen_ar_done_value(
            id,
            finish.finish_reason,
            generated,
            tok_s,
            prefill_tokens,
            prefill_s * 1000.0,
            prefill_tok_s,
            decode_tok_s,
            decode_s * 1000.0,
            prefill_s * 1000.0,
            cached_tokens_count,
        );
        // Stage canonical calls in commit_ready/done for tool-safe terminals.
        // No post-commit tool_calls event — engine drain sees only final done.
        stage_terminal_tool_calls(
            &mut pending_done,
            finish.finish_reason,
            &finish.wire_tool_calls,
        );
        let decision = await_client_terminal_commit(stdout, id, &pending_done);
        let intended_release =
            finish.finish_reason == "tool_calls" && !finish.wire_tool_calls.is_empty();
        let intended_store = finish.store_cache;
        let effects = decision.commit_effects(intended_release, intended_store);
        if !effects.emit_done {
            // The turn finished and every fed token is committed: the client
            // leaving before `done` keeps the prefix like a decode cancel.
            let eligible = ar_cancel_keeps_committed_prefix(m);
            let ep = crate::common::production_cancel_epilogue(m, gpu, eligible);
            crate::common::emit_spec_cancel_after_rollback(stdout, id, generated, &ep);
            return;
        }
        // Tool release side effects (cache fingerprint uses wire_tool_calls)
        // remain gated on Commit; wire delivery is via staged terminal only.
        //
        // Store the model's verbatim emitted token sequence under a
        // fingerprint over (visible stripped text, wire tool_calls) so the
        // next turn's prompt-cache renderer can replay the exact bytes
        // the model wrote into KV instead of re-encoding via
        // `tokenizer.encode(msg.content)` (BPE non-bijective).
        //
        // Suppressed on malformed / truncated-tool / hidden-call turns and on
        // client Abort (effects.store_cache == false). Call-less length and
        // completed open-think bodies store.
        let mut cache_action = qwen_ar_cache_action(&finish, &visible_for_cache);
        cache_action.store = effects.store_cache && cache_action.store;
        if cache_action.store {
            let mut cached_seq: Vec<u32> =
                m.conversation_tokens[decode_start_tokens_idx..].to_vec();
            // Trim trailing `\n` newline tokens from the forced trailer.
            while let Some(&last) = cached_seq.last() {
                if nl.contains(&last) {
                    cached_seq.pop();
                } else {
                    break;
                }
            }
            // Trim a single trailing `<|im_end|>` (if the tokenizer
            // registered it as one token id).
            if let Some(&last) = cached_seq.last() {
                if im_end_token == Some(last) {
                    cached_seq.pop();
                }
            }
            if hipfire_config::developer_var("HIPFIRE_QWEN_CACHE_TRACE")
                .ok()
                .as_deref()
                == Some("1")
            {
                eprintln!(
                    "[qwen-cache store] cached_seq={} emit_text.len={} tool_calls={} preview={:?}",
                    cached_seq.len(),
                    cache_action.fingerprint_text.len(),
                    cache_action.tool_calls.len(),
                    cache_action
                        .fingerprint_text
                        .chars()
                        .take(60)
                        .collect::<String>(),
                );
            }
            // Shared AR/spec value contract (`qwen_cached_turn_entry`): FULL
            // generated body verbatim plus the producer reasoning text.
            let tok = m.tokenizer.as_ref().unwrap();
            let _ = apply_turn_cache_action(
                |fp, seq| {
                    m.asst_turn_cache.insert(
                        fp,
                        crate::qwen::qwen_cached_turn_entry(tok, seq, started_in_think),
                    )
                },
                &cache_action,
                cached_seq,
            );
        }

        emit_active_route_done(stdout, id, &pending_done);
    } else {
        // LLaMA path -- multi-turn aware
        let b = m
            .state
            .as_mut()
            .and_then(|s| {
                (s.as_mut() as &mut dyn Any).downcast_mut::<hipfire_arch_llama::LlamaBundle>()
            })
            .unwrap();
        let config = &b.config;
        let weights = &b.weights;
        let scratch = &b.scratch;
        let kv = &mut b.kv;

        let mut rng_state = request_seed;
        let batched_prefill = llama::llama_batched_prefill_eligible(
            &gpu.arch,
            hipfire_runtime::config::get().prefill_batched,
            kv.quant_q8,
            new_tokens.len(),
        );
        let (mut next_token, sampled_rng) = if batched_prefill {
            if let Err(e) = llama::forward_prefill_batch(
                gpu,
                weights,
                config,
                &new_tokens,
                m.seq_pos,
                kv,
                scratch,
                None,
            ) {
                // Prefill wrote partial KV rows: full fail-closed rollback +
                // one correlated error (no `done`, no cache store).
                let _ = (config, weights, scratch, kv);
                crate::dense::dense_fail_closed_error(
                    m,
                    gpu,
                    stdout,
                    id,
                    &format!("llama prefill (forward_prefill_batch) failed: {e:?}"),
                );
                return;
            }
            let sample_seed = llama_prefill_sample_seed(rng_state, new_tokens.len(), temp);
            match gpu.sample_top_p(
                &scratch.logits,
                &scratch.sample_buf,
                &scratch.repeat_buf,
                config.vocab_size,
                temp,
                top_p,
                sample_seed,
                0,
                1.0,
            ) {
                Ok(sampled) => sampled,
                Err(e) => {
                    let _ = (config, weights, scratch, kv);
                    crate::dense::dense_fail_closed_error(
                        m,
                        gpu,
                        stdout,
                        id,
                        &format!("llama prefill (sample_top_p) failed: {e:?}"),
                    );
                    return;
                }
            }
        } else {
            for (i, &tok) in new_tokens.iter().enumerate() {
                let pos = m.seq_pos + i;
                match llama::forward_scratch(
                    gpu, weights, config, tok, pos, kv, scratch, temp, top_p, rng_state, 0, 1.0,
                ) {
                    Ok((_, rng)) => {
                        rng_state = rng;
                    }
                    Err(e) => {
                        let _ = (config, weights, scratch, kv);
                        crate::dense::dense_fail_closed_error(
                            m,
                            gpu,
                            stdout,
                            id,
                            &format!("llama prefill (forward_scratch) failed: {e:?}"),
                        );
                        return;
                    }
                }
            }
            let mut out_bytes = [0u8; 8];
            if let Err(e) = gpu
                .hip
                .memcpy_dtoh(&mut out_bytes, &scratch.sample_buf.buf)
                .and_then(|()| gpu.take_device_wait_error())
            {
                let _ = (config, weights, scratch, kv);
                crate::dense::dense_fail_closed_error(
                    m,
                    gpu,
                    stdout,
                    id,
                    &format!("llama prefill (sample download) failed: {e:?}"),
                );
                return;
            }
            (
                u32::from_ne_bytes([out_bytes[0], out_bytes[1], out_bytes[2], out_bytes[3]]),
                u32::from_ne_bytes([out_bytes[4], out_bytes[5], out_bytes[6], out_bytes[7]]),
            )
        };
        rng_state = sampled_rng;
        let this_turn_prompt_len_llama = new_tokens.len();
        m.seq_pos += new_tokens.len();
        m.conversation_tokens.extend_from_slice(&new_tokens);
        let ngram_scope_start_llama = m.conversation_tokens.len() - this_turn_prompt_len_llama;
        // Test-only fault seam (G4.10): fires after prefill GPU/KV mutation,
        // before any token visibility. Same production fail-closed terminal
        // as the dense family loops.
        if take_generation_fault_after_prefill() {
            let _ = (config, weights, scratch, kv);
            crate::dense::dense_fail_closed_error(
                m,
                gpu,
                stdout,
                id,
                "injected fault after prefill",
            );
            return;
        }
        // Prefill ends here: prompt is processed AND first token is ready (D2H
        // sync is the user-observable "time to first token" boundary). Decode
        // below measures the pure forward+sample steady-state.
        let t_prefill = Instant::now();

        let mut generated = 0;
        let mut streamed_tokens: Vec<u32> = Vec::new();
        // Raw bytes of `streamed_tokens`, grown one token at a time; each
        // token's delta goes to the filter, which owns UTF-8 boundary
        // buffering and any future arch quirks (Gemma 4 marker holdback,
        // strip-think, byte-level stop_at); see crates/engine/src/eos_filter.rs.
        let mut stream_bytes: Vec<u8> = Vec::new();
        let mut filter = EosFilter::new(EosFilterConfig::default());
        // Same reasoning/content split as the DFlash/DSpark emitter.
        let mut think = ThinkOutputRouter::new(started_in_think);

        let mut hit_stop = false;
        for _ in 0..max_tokens {
            // Decode-side abort check (mirrors the Qwen AR loop): a client
            // cancel bails at the next iteration with an attested
            // aborted+done pair instead of burning max_tokens of decode.
            if check_abort(id) {
                let _ = (config, weights, scratch, kv);
                let ep = production_fail_closed_rollback(m, gpu, None, None);
                emit_spec_cancel_after_rollback(stdout, id, generated, &ep);
                return;
            }
            generated += 1;
            m.conversation_tokens.push(next_token);
            streamed_tokens.push(next_token);
            crate::common::emit_committed_event(
                stdout,
                id,
                next_token,
                streamed_tokens.len() - 1,
                t0.elapsed().as_millis() as u64,
            );
            // The terminator is committed (KV + conversation) but never streamed
            // as text, matching the DFlash/DSpark routes.
            let is_stop = next_token == config.eos_token
                || im_end_token == Some(next_token)
                || tokenizer.is_terminator(next_token);
            let fed = stream_bytes.len();
            tokenizer.decode_token_bytes_into(next_token, &mut stream_bytes);
            if !is_stop {
                crate::vision::vl_route_decode_text(
                    stdout,
                    id,
                    &mut filter,
                    &mut think,
                    &stream_bytes[fed..],
                );
                let _ = stdout.flush();
            }

            // Scope repeat_buf to this turn's prompt + generated tokens
            // (same logic as the Qwen3.5 path: prompt anchor + current turn).
            let rw = repeat_window.min(64);
            let scope_start =
                ngram_scope_start_llama.max(m.conversation_tokens.len().saturating_sub(rw));
            let hist_slice = &m.conversation_tokens[scope_start..];
            let hist_bytes: Vec<u8> = hist_slice.iter().flat_map(|t| t.to_ne_bytes()).collect();
            if let Err(e) = gpu.hip.memcpy_htod(&scratch.repeat_buf.buf, &hist_bytes) {
                let _ = (config, weights, scratch, kv);
                crate::dense::dense_fail_closed_error(
                    m,
                    gpu,
                    stdout,
                    id,
                    &format!("llama decode (repeat upload) failed: {e:?}"),
                );
                return;
            }

            // Write K/V for this token FIRST so the next turn's context is
            // always fully populated. The sampled next_token from this call
            // is discarded when we break on im_end/eos — wasteful by one
            // launch but avoids a KV cache gap at the terminator.
            let pos = m.seq_pos + generated - 1;
            let (tok, rng) = match llama::forward_scratch(
                gpu,
                weights,
                config,
                next_token,
                pos,
                kv,
                scratch,
                temp,
                top_p,
                rng_state,
                hist_slice.len(),
                repeat_penalty,
            ) {
                Ok(sampled) => sampled,
                Err(e) => {
                    let _ = (config, weights, scratch, kv);
                    crate::dense::dense_fail_closed_error(
                        m,
                        gpu,
                        stdout,
                        id,
                        &format!("llama decode (forward_scratch) failed: {e:?}"),
                    );
                    return;
                }
            };

            if is_stop {
                hit_stop = true;
                break;
            }

            // Test-only fault seam (G4.10): fires after the first decode
            // step's GPU/KV mutation. Same production fail-closed terminal.
            if generated == 1 && take_generation_fault_after_first_decode() {
                let _ = (config, weights, scratch, kv);
                crate::dense::dense_fail_closed_error(
                    m,
                    gpu,
                    stdout,
                    id,
                    "injected fault after first decode",
                );
                return;
            }
            next_token = tok;
            rng_state = rng;
        }
        m.seq_pos += generated;
        crate::vision::vl_finish_think_routing(stdout, id, &mut filter, &mut think);
        let open_think = think.in_think();

        // ChatML \n boundary — run through forward to keep KV cache in sync
        if im_end_token == Some(*m.conversation_tokens.last().unwrap_or(&0)) && !nl.is_empty() {
            for &t in &nl {
                match llama::forward_scratch(
                    gpu, weights, config, t, m.seq_pos, kv, scratch, temp, top_p, rng_state, 0, 1.0,
                ) {
                    Ok((_, rng)) => {
                        rng_state = rng;
                    }
                    Err(e) => {
                        let _ = (config, weights, scratch, kv);
                        crate::dense::dense_fail_closed_error(
                            m,
                            gpu,
                            stdout,
                            id,
                            &format!("llama trailer (forward_scratch) failed: {e:?}"),
                        );
                        return;
                    }
                }
                m.seq_pos += 1;
                m.conversation_tokens.push(t);
            }
        }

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
            "prefill_ms": ((prefill_s * 1000.0) * 10.0).round() / 10.0,
            "prefill_tok_s": (prefill_tok_s * 10.0).round() / 10.0,
            "decode_tok_s": (decode_tok_s * 10.0).round() / 10.0,
            "decode_ms": ((decode_s * 1000.0) * 10.0).round() / 10.0,
            "ttft_ms": ((prefill_s * 1000.0) * 10.0).round() / 10.0,
            "cached_tokens": cached_tokens_count,
            "finish_reason": if hit_stop { "stop" } else { "length" },
            "attempt_id": active_attempt_id(),
        });
        match await_client_terminal_commit(stdout, id, &pending_done) {
            ClientTerminalDecision::Commit => {
                // Same store decision as the legacy spec route.
                let decoded_full = tokenizer.decode(&streamed_tokens);
                let action = crate::qwen::legacy_asst_turn_action(
                    !hit_stop,
                    open_think,
                    started_in_think,
                    &decoded_full,
                    &[],
                );
                if action.store {
                    let nl_set: std::collections::HashSet<u32> = nl.iter().copied().collect();
                    let cached_seq =
                        crate::qwen::qwen_dflash_cache_seq(&streamed_tokens, im_end_token, &nl_set);
                    crate::qwen::store_legacy_asst_turn(m, &action, cached_seq);
                }
                emit_active_route_done(stdout, id, &pending_done)
            }
            ClientTerminalDecision::Abort => {
                // Abort after commit: full fail-closed rollback first, then
                // the attested aborted+done pair (or a single unattested
                // error when rollback cannot be attested).
                let _ = (config, weights, scratch, kv);
                let ep = production_fail_closed_rollback(m, gpu, None, None);
                emit_spec_cancel_after_rollback(stdout, id, generated, &ep);
            }
        }
    }
}

/// Resolve whether DeepSeek4 spec-decode is requested from the installed
/// drafter and typed MTP policy.
///
/// DSpark is a distinct speculation selector, not an MTP mode.  The loader has
/// already applied the typed `dspark_mode` policy before installing the
/// speculator, so an installed DSpark drafter is authoritative here.  Falling
/// through to `mtp_mode` for DSpark made `speculation = "dspark"` load and build
/// the sidecar, then silently route the request through AR because that selector
/// correctly pins MTP off.
///
/// The native in-trunk MTP is gated by the producer capability
/// (`model_mtp_measured_ar_floor`, [`LoadedModel::mtp_measured_ar_floor`]): an
/// `auto` model mode needs weights present AND a declared measured AR floor, so
/// head presence alone never rearms `auto` (DeepSeek V4 declares none: `auto`
/// stays AR). An explicit `on` (process or model) still requests MTP.
pub fn deepseek4_spec_requested_from_policy(
    drafter_name: Option<&str>,
    process_mtp_mode: &str,
    model_mtp_mode: &str,
    model_mtp_weights_present: bool,
    model_mtp_measured_ar_floor: bool,
) -> bool {
    if drafter_name == Some("dspark") {
        return true;
    }
    match process_mtp_mode {
        "on" => true,
        "off" => false,
        _ => {
            model_mtp_mode == "on"
                || (model_mtp_mode == "auto"
                    && model_mtp_weights_present
                    && hipfire_config::mtp_mode_admits(
                        hipfire_config::MtpMode::Auto,
                        model_mtp_measured_ar_floor,
                    ))
        }
    }
}

pub fn deepseek4_spec_requested(m: &LoadedModel) -> bool {
    deepseek4_spec_requested_from_policy(
        m.speculator.as_ref().map(|s| s.name()),
        hipfire_runtime::config::get().mtp_mode.as_str(),
        &m.mtp_mode,
        m.mtp_weights_present,
        m.mtp_measured_ar_floor(),
    )
}

/// Emit the full Qwen AR `done` envelope via serde (hostile-id safe).
pub fn emit_qwen_ar_done(
    stdout: &mut impl std::io::Write,
    id: &str,
    finish_reason: &str,
    generated: usize,
    tok_s: f64,
    prefill_tokens: usize,
    prefill_ms: f64,
    prefill_tok_s: f64,
    decode_tok_s: f64,
    decode_ms: f64,
    ttft_ms: f64,
    cached_tokens: usize,
) {
    let envelope = qwen_ar_done_value(
        id,
        finish_reason,
        generated,
        tok_s,
        prefill_tokens,
        prefill_ms,
        prefill_tok_s,
        decode_tok_s,
        decode_ms,
        ttft_ms,
        cached_tokens,
    );
    emit_active_route_done(stdout, id, &envelope);
}

pub fn model_retry_reset_eligible(arch_id: u32) -> bool {
    hipfire_runtime::reset_core::is_retry_reset_eligible(reset_core_arch_key(arch_id))
}

/// Map LoadedModel.arch_id to reset_core inventory arch key.
pub fn reset_core_arch_key(arch_id: u32) -> &'static str {
    match arch_id {
        0 | 1 => "llama",
        5 | 6 => "qwen35",
        16 => "qwen4",
        7 => "qwen2",
        8 => "dots-ocr",
        9 => "deepseek4",
        10 => "minimax",
        11 => "lfm2moe",
        12 => "cohere2moe",
        13 => "gemma4",
        14 => "muse_glimmer",
        19 => "raon1_mini",
        27 => "nemochonk",
        _ => "unknown",
    }
}

#[cfg(test)]
pub(crate) fn generation_test_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::LazyLock<std::sync::Mutex<()>> =
        std::sync::LazyLock::new(|| std::sync::Mutex::new(()));
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod route_scope_tests {
    use super::*;
    use hipfire_engine::terminal::{
        activate_terminal_control, clear_terminal_control, set_active_attempt_id,
    };

    fn route_lock() -> std::sync::MutexGuard<'static, ()> {
        super::generation_test_lock()
    }
    fn parse_events(sink: &[u8]) -> Vec<serde_json::Value> {
        std::str::from_utf8(sink)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    #[test]
    fn vision_route_scope_restores_route_and_releases_same_key_start() {
        let _guard = route_lock();
        let id = "vision-route-scope";
        let attempt = 91_001;
        let mut sink = Vec::new();
        set_active_attempt_id(attempt);

        // A route owned by an outer producer must survive an inner vision
        // request that fails after its start event.
        set_generation_route(GenerationRoute::LfmAr);
        activate_terminal_control(id, attempt);
        {
            let _scope = GenerationRouteScope::enter(GenerationRoute::QwenAr, id);
            emit_generation_start(GenerationRoute::QwenAr, &mut sink, id, false);
            emit_active_route_error(
                &mut sink,
                Some(id),
                "vision failed after start",
                "gpu",
                true,
                false,
            );
        }
        assert_eq!(active_generation_route(), Some(GenerationRoute::LfmAr));

        // Reusing the same wire key for a different vision route must emit a
        // fresh start and advertise that route's own (legacy) contract.
        activate_terminal_control(id, attempt);
        {
            let _scope = GenerationRouteScope::enter(GenerationRoute::DotsOcr, id);
            emit_generation_start(GenerationRoute::DotsOcr, &mut sink, id, false);
        }
        assert_eq!(active_generation_route(), Some(GenerationRoute::LfmAr));

        // A second same-key scope must also be able to claim a fresh start;
        // the first scope's Drop released only its exact (id, attempt) latch.
        activate_terminal_control(id, attempt);
        {
            let _scope = GenerationRouteScope::enter(GenerationRoute::DotsOcr, id);
            emit_generation_start(GenerationRoute::DotsOcr, &mut sink, id, false);
            emit_generation_cancel(GenerationRoute::DotsOcr, &mut sink, id, 0);
        }

        let events: Vec<serde_json::Value> = std::str::from_utf8(&sink)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        let starts: Vec<&serde_json::Value> = events
            .iter()
            .filter(|event| event["type"] == "gen_start")
            .collect();
        assert_eq!(starts.len(), 3);
        assert_eq!(starts[0]["contract_version"], 2);
        assert!(starts[1].get("contract_version").is_none());
        assert!(starts[2].get("contract_version").is_none());
        assert_eq!(
            events
                .iter()
                .filter(|event| event["type"] == "error")
                .count(),
            1
        );

        clear_generation_route();
        clear_terminal_control();
        set_active_attempt_id(0);
    }

    #[test]
    fn standalone_dots_ocr_starts_before_error_and_deduplicates_nested_scope() {
        let _guard = route_lock();
        let id = "dots-ocr-standalone";
        let attempt = 91_101;
        let mut sink = Vec::new();

        clear_terminal_control();
        clear_generation_route();
        set_active_attempt_id(attempt);
        activate_terminal_control(id, attempt);
        {
            let _outer = GenerationRouteScope::enter(GenerationRoute::DotsOcr, id);
            {
                let _inner = GenerationRouteScope::enter(GenerationRoute::DotsOcr, id);
                emit_generation_start(GenerationRoute::DotsOcr, &mut sink, id, false);
            }
            emit_active_route_error(
                &mut sink,
                Some(id),
                "tokenizer not loaded",
                "validation",
                false,
                false,
            );
        }

        let first = parse_events(&sink);
        assert_eq!(first.len(), 2);
        assert_eq!(first[0]["type"], "gen_start");
        assert_eq!(first[1]["type"], "error");
        assert_eq!(
            first
                .iter()
                .filter(|event| event["type"] == "gen_start")
                .count(),
            1
        );
        assert_eq!(first[1]["attempt_id"], attempt);

        // A later request reusing the same wire key must get a fresh start;
        // dropping the nested/outer scopes released only the old latch.
        clear_terminal_control();
        activate_terminal_control(id, attempt);
        {
            let _scope = GenerationRouteScope::enter(GenerationRoute::DotsOcr, id);
            emit_generation_start(GenerationRoute::DotsOcr, &mut sink, id, false);
        }
        let reused = parse_events(&sink);
        assert_eq!(
            reused
                .iter()
                .filter(|event| event["type"] == "gen_start")
                .count(),
            2
        );
        assert_eq!(reused[2]["type"], "gen_start");

        clear_generation_route();
        clear_terminal_control();
        set_active_attempt_id(0);
    }

    #[test]
    fn lfm_vl_early_error_follows_generation_start() {
        let _guard = route_lock();
        let id = "lfm-vl-early-error";
        let attempt = 91_102;
        let mut sink = Vec::new();

        clear_terminal_control();
        clear_generation_route();
        set_active_attempt_id(attempt);
        activate_terminal_control(id, attempt);
        {
            let _scope = GenerationRouteScope::enter(GenerationRoute::LfmAr, id);
            emit_generation_start(GenerationRoute::LfmAr, &mut sink, id, false);
            emit_active_route_error(
                &mut sink,
                Some(id),
                "tokenizer not loaded",
                "validation",
                false,
                false,
            );
        }

        let events = parse_events(&sink);
        assert_eq!(events.len(), 2);
        assert_eq!(events[0]["type"], "gen_start");
        assert_eq!(events[1]["type"], "error");
        assert_eq!(events[1]["attempt_id"], attempt);
        assert_eq!(
            events
                .iter()
                .filter(|event| event["type"] == "gen_start")
                .count(),
            1
        );

        clear_generation_route();
        clear_terminal_control();
        set_active_attempt_id(0);
    }

    #[test]
    fn qwen_ar_same_key_reuse_after_error_reopens_latch() {
        let _guard = route_lock();
        let id = "qwen-ar-reuse";
        let attempt = 91_201;
        let mut sink = Vec::new();

        clear_generation_route();
        set_active_attempt_id(attempt);
        for n in 0..2 {
            clear_terminal_control();
            activate_terminal_control(id, attempt);
            let _scope = GenerationRouteScope::enter(GenerationRoute::QwenAr, id);
            emit_generation_start(GenerationRoute::QwenAr, &mut sink, id, false);
            emit_generation_error(
                GenerationRoute::QwenAr,
                &mut sink,
                Some(id),
                &format!("qwen ar failure {n}"),
                "validation",
                false,
                false,
            );
        }

        let events = parse_events(&sink);
        assert_eq!(
            events
                .iter()
                .filter(|event| event["type"] == "gen_start")
                .count(),
            2
        );
        assert_eq!(
            events
                .iter()
                .filter(|event| event["type"] == "error")
                .count(),
            2
        );

        clear_generation_route();
        clear_terminal_control();
        set_active_attempt_id(0);
    }

    #[test]
    fn speculative_routes_same_key_reuse_after_error_reopens_latch() {
        let _guard = route_lock();
        let attempt = 91_202;
        let mut sink = Vec::new();

        clear_generation_route();
        set_active_attempt_id(attempt);
        for (route, id) in [
            (GenerationRoute::QwenDflash, "qwen-dflash-reuse"),
            (GenerationRoute::Qwen2Spec, "qwen-spec-reuse"),
        ] {
            for n in 0..2 {
                clear_terminal_control();
                activate_terminal_control(id, attempt);
                let _scope = GenerationRouteScope::enter(route, id);
                emit_generation_start(route, &mut sink, id, false);
                emit_generation_error(
                    route,
                    &mut sink,
                    Some(id),
                    &format!("{} failure {n}", route.name()),
                    "validation",
                    false,
                    false,
                );
            }
        }

        let events = parse_events(&sink);
        assert_eq!(
            events
                .iter()
                .filter(|event| event["type"] == "gen_start")
                .count(),
            4
        );
        assert_eq!(
            events
                .iter()
                .filter(|event| event["type"] == "error")
                .count(),
            4
        );

        clear_generation_route();
        clear_terminal_control();
        set_active_attempt_id(0);
    }

    #[test]
    fn expert_parallel_error_and_cancel_reuse_same_key() {
        let _guard = route_lock();
        let attempt = 91_203;
        let mut sink = Vec::new();

        clear_generation_route();
        set_active_attempt_id(attempt);
        for (route, id) in [
            (GenerationRoute::Deepseek4Ep, "ds4-ep-reuse"),
            (GenerationRoute::MiniMaxEp, "minimax-ep-reuse"),
        ] {
            clear_terminal_control();
            activate_terminal_control(id, attempt);
            {
                let _scope = GenerationRouteScope::enter(route, id);
                emit_generation_start(route, &mut sink, id, false);
                emit_generation_error(
                    route,
                    &mut sink,
                    Some(id),
                    "EP failure",
                    "validation",
                    false,
                    false,
                );
            }
            clear_terminal_control();
            activate_terminal_control(id, attempt);
            let _scope = GenerationRouteScope::enter(route, id);
            emit_generation_start(route, &mut sink, id, false);
            emit_generation_cancel(route, &mut sink, id, 0);
        }

        let events = parse_events(&sink);
        assert_eq!(
            events
                .iter()
                .filter(|event| event["type"] == "gen_start")
                .count(),
            4
        );
        assert_eq!(
            events
                .iter()
                .filter(|event| event["type"] == "error")
                .count(),
            2
        );
        assert_eq!(
            events
                .iter()
                .filter(|event| event["type"] == "aborted")
                .count(),
            2
        );

        clear_generation_route();
        clear_terminal_control();
        set_active_attempt_id(0);
    }
    #[test]
    fn pipeline_parallel_start_precedes_token_and_done() {
        let _guard = route_lock();
        let id = "pipeline-order";
        let attempt = 91_301;
        let mut sink = Vec::new();

        clear_generation_route();
        clear_terminal_control();
        set_active_attempt_id(attempt);
        activate_terminal_control(id, attempt);
        {
            let _scope = GenerationRouteScope::enter(GenerationRoute::PipelineParallel, id);
            emit_generation_start(GenerationRoute::PipelineParallel, &mut sink, id, true);
            sink.extend_from_slice(
                serde_json::json!({
                    "type": "token",
                    "id": id,
                    "text": "answer",
                    "attempt_id": attempt,
                })
                .to_string()
                .as_bytes(),
            );
            sink.push(b'\n');
            let pending_done = serde_json::json!({
                "type": "done",
                "id": id,
                "tokens": 1,
                "finish_reason": "stop",
                "attempt_id": attempt,
            });
            emit_generation_done_value(GenerationRoute::PipelineParallel, &mut sink, &pending_done);
        }

        let events = parse_events(&sink);
        assert_eq!(events.len(), 3);
        assert_eq!(events[0]["type"], "gen_start");
        assert_eq!(events[0]["contract_version"], 2);
        assert_eq!(events[0]["started_in_think"], true);
        assert_eq!(events[1]["type"], "token");
        assert_eq!(events[2]["type"], "done");
        assert_eq!(events[2]["finish_reason"], "stop");

        clear_generation_route();
        clear_terminal_control();
        set_active_attempt_id(0);
    }

    #[test]
    fn pipeline_parallel_prefill_decode_terminals_release_same_key() {
        let _guard = route_lock();
        let id = "pipeline-reuse";
        let attempt = 91_302;
        let mut sink = Vec::new();

        clear_generation_route();
        set_active_attempt_id(attempt);
        for message in [
            "forward_prefill_batch_multi: injected",
            "forward_scratch_multi decode: injected",
        ] {
            clear_terminal_control();
            activate_terminal_control(id, attempt);
            let _scope = GenerationRouteScope::enter(GenerationRoute::PipelineParallel, id);
            emit_generation_start(GenerationRoute::PipelineParallel, &mut sink, id, false);
            emit_generation_error(
                GenerationRoute::PipelineParallel,
                &mut sink,
                Some(id),
                message,
                "validation",
                false,
                false,
            );
        }

        clear_terminal_control();
        activate_terminal_control(id, attempt);
        let _scope = GenerationRouteScope::enter(GenerationRoute::PipelineParallel, id);
        emit_generation_start(GenerationRoute::PipelineParallel, &mut sink, id, false);
        emit_generation_cancel(GenerationRoute::PipelineParallel, &mut sink, id, 2);

        let events = parse_events(&sink);
        assert_eq!(
            events
                .iter()
                .filter(|event| event["type"] == "gen_start")
                .count(),
            3
        );
        let errors: Vec<&serde_json::Value> = events
            .iter()
            .filter(|event| event["type"] == "error")
            .collect();
        assert_eq!(errors.len(), 2);
        assert!(errors
            .iter()
            .all(|event| event["class"] == "validation" && event["retryable"] == false));
        assert_eq!(
            events
                .iter()
                .filter(|event| event["type"] == "aborted")
                .count(),
            1
        );
        let aborted_done: Vec<&serde_json::Value> = events
            .iter()
            .filter(|event| event["type"] == "done")
            .collect();
        assert_eq!(aborted_done.len(), 1);
        assert_eq!(aborted_done[0]["finish_reason"], "aborted");

        clear_generation_route();
        clear_terminal_control();
        set_active_attempt_id(0);
    }

    #[test]
    fn cancel_stamps_the_loop_that_served() {
        let _guard = route_lock();
        let route = GenerationRoute::Qwen4Ar;
        for (engine, expected) in [(true, "engine"), (false, "legacy")] {
            let id = "loop-stamp";
            let mut sink = Vec::new();
            clear_generation_route();
            set_active_attempt_id(91_303);
            clear_terminal_control();
            activate_terminal_control(id, 91_303);
            let _scope = GenerationRouteScope::enter(route, id);
            emit_generation_start(route, &mut sink, id, false);
            if engine {
                emit_engine_cancel(route, &mut sink, id, 1);
            } else {
                emit_generation_cancel(route, &mut sink, id, 1);
            }
            let events = parse_events(&sink);
            let done = events.iter().find(|e| e["type"] == "done").expect("done");
            assert_eq!(done["loop"], expected);
        }
        clear_generation_route();
        clear_terminal_control();
        set_active_attempt_id(0);
    }

    #[test]
    fn nemochonk_arch_27_selects_its_route_and_arm_returns() {
        let _guard = route_lock();
        assert_eq!(
            GenerationRoute::ALL
                .iter()
                .filter(|&&r| r == GenerationRoute::NemochonkAr)
                .count(),
            1
        );
        let route = GenerationRoute::NemochonkAr;
        assert_eq!(route.name(), "nemochonk_ar");
        assert!(route.supports_stop());
        assert!(route.supports_min_tokens());
        assert!(!route.supports_tools());
        assert_eq!(reset_core_arch_key(27), "nemochonk");
        let adapter = generation_route_adapter(route).expect("nemochonk adapter");
        assert_eq!(adapter.route, GenerationRoute::NemochonkAr);

        let base = || GenerationRouteInputs {
            arch_id: 27,
            ep: false,
            dense_tp: false,
            pp: 1,
            has_speculator: false,
            speculator_is_mtp: false,
            speculator_is_dflash2: false,
            speculator_supports_penalties: false,
            deepseek4_spec_requested: false,
            ngram_can_sample: false,
            temp: 0.0,
            user_explicit_sampling: false,
            min_p: None,
            nonneutral_penalties: false,
            force_ar_chat: false,
            supports_temp_verify: false,
            supports_chain_nucleus_verify: false,
            kv_adaptive: false,
        };
        for has_speculator in [false, true] {
            let mut i = base();
            i.has_speculator = has_speculator;
            assert_eq!(select_generation_route(&i), GenerationRoute::NemochonkAr);
        }
        // EP keeps neighbour semantics: EP precedes the arch short-circuit,
        // and no EP producer serves arch 27, so an EP request stays unknown.
        for has_speculator in [false, true] {
            let mut i = base();
            i.ep = true;
            i.has_speculator = has_speculator;
            assert_eq!(select_generation_route(&i), GenerationRoute::Unknown);
        }

        let src = include_str!("ar.rs");
        let generate = &src[src.find("pub fn generate(").expect("generate")..];
        let arm = generate
            .find("GenerationRoute::NemochonkAr => {")
            .expect("nemochonk generate arm");
        let rest = &generate[arm..];
        let end = rest[1..]
            .find("\n        GenerationRoute::")
            .map_or(rest.len(), |offset| offset + 1);
        let body = &rest[..end];
        assert!(body.contains("try_run_nemochonk_engine"));
        assert!(body.contains("return;"));
    }
}

#[cfg(test)]
mod qwen4_pp_route_tests {
    use super::*;

    /// Source-level: the public `generate` holds the whole-request PLE guard
    /// before route selection, so no Qwen4 route runs unprotected.
    #[test]
    fn generate_holds_the_ple_serving_guard_before_route_selection() {
        let src = include_str!("ar.rs");
        let generate = src.find("pub fn generate(").expect("generate");
        let guard = src[generate..]
            .find("let _ple_serving = m.ple_serving_guard();")
            .expect("guard");
        let route = src[generate..]
            .find("let selected_route = select_generation_route")
            .expect("route selection");
        assert!(guard < route);
    }

    fn inputs(arch_id: u32, pp: usize) -> GenerationRouteInputs {
        GenerationRouteInputs {
            arch_id,
            ep: false,
            dense_tp: false,
            pp,
            has_speculator: false,
            speculator_is_mtp: false,
            speculator_is_dflash2: false,
            speculator_supports_penalties: false,
            deepseek4_spec_requested: false,
            ngram_can_sample: false,
            temp: 0.0,
            user_explicit_sampling: false,
            min_p: None,
            nonneutral_penalties: false,
            force_ar_chat: false,
            supports_temp_verify: false,
            supports_chain_nucleus_verify: false,
            kv_adaptive: false,
        }
    }

    /// `qwen4_spec_declines` gives a reason exactly when the route formula
    /// it replaced kept a Qwen4 request on AR.
    #[test]
    fn qwen4_spec_declines_matches_the_route_formula() {
        for bits in 0u32..1 << 9 {
            let b = |n: u32| bits & (1 << n) != 0;
            let mut i = inputs(16, if b(0) { 2 } else { 1 });
            i.has_speculator = b(1);
            i.speculator_is_mtp = b(2);
            i.speculator_is_dflash2 = b(3) && !b(2);
            i.temp = if b(4) { 0.7 } else { 0.0 };
            i.nonneutral_penalties = b(5);
            i.supports_temp_verify = b(6);
            i.force_ar_chat = b(7);
            i.kv_adaptive = b(8);
            let mtp_ok = i.speculator_is_mtp
                && (i.pp <= 1 || !i.nonneutral_penalties)
                && (i.temp <= 1e-6 || i.supports_temp_verify)
                && (!i.nonneutral_penalties || (i.temp > 1e-6 && i.supports_temp_verify));
            let dflash2_ok = i.speculator_is_dflash2
                && i.pp <= 1
                && !i.nonneutral_penalties
                && (i.temp <= 1e-6 || i.supports_temp_verify);
            let spec_ok =
                i.has_speculator && (mtp_ok || dflash2_ok) && !i.force_ar_chat && !i.kv_adaptive;
            assert_eq!(qwen4_spec_declines(&i).is_none(), spec_ok, "{i:?}");
        }
    }

    #[test]
    fn qwen4_pipeline_parallel_stays_on_the_qwen4_ar_route() {
        for pp in 1..=8 {
            for temp in [0.0f32, 0.7] {
                let mut i = inputs(16, pp);
                i.temp = temp;
                assert_eq!(
                    select_generation_route(&i),
                    GenerationRoute::Qwen4Ar,
                    "pp {pp}"
                );
                // Penalties, explicit sampling and chain verify flags never
                // reach the Qwen3.5 mesh route.
                i.nonneutral_penalties = true;
                i.user_explicit_sampling = true;
                i.supports_chain_nucleus_verify = true;
                assert_eq!(
                    select_generation_route(&i),
                    GenerationRoute::Qwen4Ar,
                    "pp {pp}"
                );
            }
        }
    }

    #[test]
    fn qwen4_native_mtp_uses_the_same_route_under_pp() {
        let mut single = inputs(16, 1);
        single.has_speculator = true;
        single.speculator_is_mtp = true;
        assert_eq!(select_generation_route(&single), GenerationRoute::Qwen4Spec);
        for pp in 2..=8 {
            let mut i = single;
            i.pp = pp;
            // Greedy, unpenalized: native MTP.
            assert_eq!(
                select_generation_route(&i),
                GenerationRoute::Qwen4Spec,
                "pp {pp}"
            );
            // Sampled without `supports_temp_verify` (PP +
            // `HIPFIRE_MTP_SAMPLED_MODE=naive`): the PP AR producer.
            i.temp = 0.7;
            assert_eq!(select_generation_route(&i), GenerationRoute::Qwen4Ar);
            // Sampled, unpenalized, sampled verification available (leviathan):
            // native MTP, exactly as on one card.
            i.supports_temp_verify = true;
            assert_eq!(
                select_generation_route(&i),
                GenerationRoute::Qwen4Spec,
                "pp {pp}"
            );
            // Explicit top_p/top_k/min_p do not demote a sampled request.
            i.user_explicit_sampling = true;
            i.min_p = Some(0.05);
            assert_eq!(
                select_generation_route(&i),
                GenerationRoute::Qwen4Spec,
                "pp {pp}"
            );
            i.user_explicit_sampling = false;
            i.min_p = None;
            // Penalized requests stay on the PP AR producer (the GPU penalty
            // prepass refuses the mesh), greedy or sampled.
            i.nonneutral_penalties = true;
            assert_eq!(select_generation_route(&i), GenerationRoute::Qwen4Ar);
            i.temp = 0.0;
            assert_eq!(select_generation_route(&i), GenerationRoute::Qwen4Ar);
        }
    }

    #[test]
    fn only_qwen35_pipeline_parallel_takes_the_mesh_route() {
        for arch_id in [5u32, 6] {
            assert_eq!(
                select_generation_route(&inputs(arch_id, 2)),
                GenerationRoute::PipelineParallel
            );
        }
        // Single, and every other arch short-circuit, is unchanged.
        assert_eq!(
            select_generation_route(&inputs(16, 1)),
            GenerationRoute::Qwen4Ar
        );
        assert_ne!(
            select_generation_route(&inputs(16, 6)),
            GenerationRoute::PipelineParallel
        );
    }
}
