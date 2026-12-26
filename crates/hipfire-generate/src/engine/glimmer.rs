// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! The Muse Glimmer wire protocol of the engine loop: the legacy route's
//! (`generate_muse_glimmer`) Harmony channel router, stop set, ATEM tool-call
//! terminal and assistant-turn cache, unchanged.

use super::chatml::{Host, ProtocolEmit, WireProtocol};
use super::{DoneMetrics, Emit, Verdict};
use crate::dense::{
    glimmer_store_cached_turn, parse_glimmer_atem, GlimmerChannelRecorder, GlimmerEmit,
    GlimmerHarmonyRouter,
};
use hipfire_engine::emit::{emit_reasoning_token, emit_visible_token};
use hipfire_engine::terminal::check_abort;
use hipfire_loader::AsstTurnCache;
use hipfire_runtime::prompt_frame::ToolCall;
use hipfire_runtime::sampler::SamplerConfig;
use hipfire_runtime::tokenizer::TokenTextStream;
use std::io::Stdout;

/// The legacy Glimmer AR sampler: temperature (greedy at or below 1e-6),
/// top-k and top-p; no penalty and no min_p.
pub fn sampler(temp: f32, top_p: f32, top_k: Option<u32>) -> SamplerConfig {
    SamplerConfig {
        temperature: if temp <= 1e-6 { 0.0 } else { temp },
        top_p,
        repeat_penalty: 1.0,
        repeat_window: 0,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        blocked_tokens: Vec::new(),
        top_k: top_k.filter(|&k| k > 0),
        min_p: None,
    }
}

/// The speculative request config of a Glimmer engine request: [`sampler`]'s
/// temperature, top-p and top-k, the seed and the request's CACTUS delta.
pub fn spec_config(
    sampler: &SamplerConfig,
    request_seed: u32,
    cactus_delta: f32,
) -> hipfire_runtime::spec::SpecRequestConfig {
    hipfire_runtime::spec::SpecRequestConfig {
        temp: sampler.temperature,
        top_p: sampler.top_p,
        top_k: sampler.top_k,
        rng_seed: request_seed as u64,
        ..Default::default()
    }
    .with_cactus_delta(cactus_delta)
}

/// Muse Glimmer as `generate_muse_glimmer` speaks it, for one request.
pub struct GlimmerWire {
    /// `glimmer_stop_set`: these ids end the turn uncommitted.
    pub stop_set: Vec<u32>,
    pub max_think_tokens: usize,
    /// Assistant turns in the request's history (the turn cache key).
    pub ordinal: usize,
}

impl WireProtocol for GlimmerWire {
    fn started_in_think(&self) -> bool {
        false
    }

    fn open<'a>(&'a self, host: Host<'a>) -> Box<dyn ProtocolEmit + 'a> {
        Box::new(GlimmerEmitter {
            stream: GlimmerStream::new(self),
            spec: self,
            host,
        })
    }

    /// The legacy terminal's usage fields: the wall time and `tok_s` as the
    /// decode rate.
    fn stamp_done(&self, done: &mut serde_json::Value, metrics: &DoneMetrics) {
        done["total_ms"] = ((metrics.total_ms * 10.0).round() / 10.0).into();
        done["tok_s"] = done["decode_tok_s"].clone();
    }
}

/// One request's Glimmer stream state, apart from the host state it commits
/// into.
pub struct GlimmerStream {
    text: TokenTextStream,
    router: GlimmerHarmonyRouter,
    /// Taken by the turn-cache store.
    recorder: Option<GlimmerChannelRecorder>,
    tool_acc: String,
    committed: usize,
    /// The terminal: whether it was a length cut, and its calls.
    finished: Option<(bool, Vec<ToolCall>)>,
}

impl GlimmerStream {
    pub fn new(spec: &GlimmerWire) -> Self {
        Self {
            text: TokenTextStream::new(),
            router: GlimmerHarmonyRouter::new(spec.max_think_tokens),
            recorder: Some(GlimmerChannelRecorder::new()),
            tool_acc: String::new(),
            committed: 0,
            finished: None,
        }
    }

    fn route(&mut self, out: &mut Stdout, id: &str, events: Vec<GlimmerEmit>) {
        for event in events {
            match event {
                GlimmerEmit::Reasoning(text) => emit_reasoning_token(out, id, &text),
                GlimmerEmit::Token(text) => emit_visible_token(out, id, &text),
                GlimmerEmit::Tool(text) => self.tool_acc.push_str(&text),
            }
        }
    }

    /// Route `token` through the channel router. A stop id or a stop the
    /// router reports ends the turn uncommitted (the legacy loop neither
    /// counts nor runs it); any other token is committed.
    pub fn emit(
        &mut self,
        spec: &GlimmerWire,
        host: &mut Host<'_>,
        token: u32,
    ) -> Result<(Verdict, Vec<u32>), String> {
        let frag = self.text.push(host.tokenizer, token);
        let (events, stop) = self.router.push(&frag);
        self.route(host.out, host.id, events);
        let recorder = self.recorder.as_mut().ok_or("the Glimmer turn is closed")?;
        if self.router.just_forced() {
            recorder.mark_forced_reasoning_close();
        }
        recorder.push(token, &frag);
        if stop || spec.stop_set.contains(&token) {
            return Ok((Verdict::Eos, Vec::new()));
        }
        self.committed += 1;
        crate::dense::emit_glimmer_committed(host.out, host.id, token, self.committed, host.t0);
        host.conversation.push(token);
        *host.seq_pos += 1;
        Ok((Verdict::Continue, Vec::new()))
    }

    /// Flush the text and router; the finish reason and the parsed calls (a
    /// malformed tool channel releases none).
    pub fn finish(
        &mut self,
        out: &mut Stdout,
        id: &str,
        length: bool,
    ) -> (&'static str, Vec<ToolCall>) {
        let tail = self.text.flush();
        let mut events = self.router.push(&tail).0;
        events.extend(self.router.flush());
        self.route(out, id, events);
        let calls = match parse_glimmer_atem(&self.tool_acc) {
            Ok(calls) => calls,
            Err(e) => {
                if !self.tool_acc.trim().is_empty() {
                    eprintln!(
                        "[glimmer-atem] tool channel produced {} bytes that failed to parse: {e:?}",
                        self.tool_acc.len()
                    );
                }
                Vec::new()
            }
        };
        let reason = if length {
            "length"
        } else if !calls.is_empty() {
            "tool_calls"
        } else {
            "stop"
        };
        self.finished = Some((length, calls.clone()));
        (reason, calls)
    }

    /// After the client committed the terminal: store a committed, uncut,
    /// nonempty turn for verbatim replay.
    pub fn commit_turn(&mut self, spec: &GlimmerWire, cache: &mut AsstTurnCache) {
        let (Some((false, calls)), Some(recorder)) = (self.finished.take(), self.recorder.take())
        else {
            return;
        };
        if self.committed > 0 {
            glimmer_store_cached_turn(cache, recorder, &calls, spec.ordinal);
        }
    }
}

struct GlimmerEmitter<'a> {
    spec: &'a GlimmerWire,
    host: Host<'a>,
    stream: GlimmerStream,
}

impl Emit for GlimmerEmitter<'_> {
    fn commit_prompt(&mut self) {
        *self.host.seq_pos = self.host.prompt.len();
        self.host.conversation.extend_from_slice(self.host.prompt);
    }

    fn emit(&mut self, token: u32) -> Result<(Verdict, Vec<u32>), String> {
        self.stream.emit(self.spec, &mut self.host, token)
    }

    fn history(&self) -> &[u32] {
        self.host.conversation
    }

    fn aborted(&self) -> bool {
        check_abort(self.host.id)
    }
}

impl ProtocolEmit for GlimmerEmitter<'_> {
    fn finish(&mut self, length: bool) -> Result<(&'static str, Vec<ToolCall>), String> {
        Ok(self.stream.finish(self.host.out, self.host.id, length))
    }

    fn out(&mut self) -> &mut Stdout {
        self.host.out
    }

    fn clear_history(&mut self) {
        *self.host.seq_pos = 0;
        self.host.conversation.clear();
    }

    fn commit_turn(&mut self, cache: &mut AsstTurnCache) {
        self.stream.commit_turn(self.spec, cache);
    }
}

/// A batched request's prompt ids, rendered as the singleton renders them
/// (`generate_muse_glimmer`, with its assistant-turn replay): tool-free chat
/// (lane admission excludes tools).
pub fn render_request(
    m: &mut hipfire_loader::LoadedModel,
    req: &hipfire_engine::scheduler::BatchPendingRequest,
) -> Result<Vec<u32>, (String, &'static str)> {
    if req.max_tokens == 0 {
        return Err(("max_tokens must be > 0".to_string(), "validation"));
    }
    let msg = &req.original_msg;
    let history = hipfire_engine::prompt::parse_generate_messages(msg)
        .map_err(|e| (format!("invalid messages field: {e}"), "validation"))?;
    let raw_effort = msg
        .get("reasoning_effort")
        .or_else(|| msg.get("thinking_mode"))
        .and_then(|v| v.as_str());
    let (_, effort) = hipfire_engine::prompt::qwen_jinja_reasoning(
        msg.get("thinking_enabled").and_then(|v| v.as_bool()),
        raw_effort,
        req.max_think_tokens,
    );
    let bos = m
        .muse_glimmer()
        .map(|b| b.config.bos_token)
        .ok_or(("muse_glimmer state missing".to_string(), "validation"))?;
    let tokenizer = m
        .tokenizer
        .as_ref()
        .ok_or(("tokenizer not loaded".to_string(), "validation"))?;
    let unused = std::cell::Cell::new(0);
    crate::dense::glimmer_prompt_ids(
        tokenizer,
        m.chat_template.as_ref(),
        &mut m.asst_turn_cache,
        bos,
        &hipfire_engine::prompt::generate_prompt(msg),
        msg.get("system").and_then(|v| v.as_str()),
        effort.as_deref(),
        req.max_think_tokens,
        None,
        history.as_deref(),
        &unused,
        &unused,
    )
    .map_err(|message| (message, "validation"))
}

/// The wire of a batched Glimmer request: the load's stop set, the request's
/// think budget and turn ordinal.
pub fn lane_wire(
    m: &hipfire_loader::LoadedModel,
    req: &hipfire_engine::scheduler::BatchPendingRequest,
) -> Result<GlimmerWire, String> {
    let tokenizer = m.tokenizer.as_ref().ok_or("tokenizer not loaded")?;
    let b = m.muse_glimmer().ok_or("muse_glimmer state missing")?;
    let history = hipfire_engine::prompt::parse_generate_messages(&req.original_msg)?;
    Ok(GlimmerWire {
        stop_set: crate::dense::glimmer_stop_set(tokenizer, b.config.eos_token, b.eos_tok),
        max_think_tokens: req.max_think_tokens,
        ordinal: crate::dense::glimmer_assistant_ordinal(history.as_deref()),
    })
}

/// A batched Glimmer request handed to the singleton, with the prompt the
/// lane rendered (its assistant-turn replay resolved then).
struct HandedOff {
    id: String,
    attempt_id: u64,
    /// The request's render inputs, so a later request with the same key
    /// and other content never takes this prompt.
    inputs: String,
    prompt: Vec<u32>,
}

/// The prompts of handed-off requests, until their singleton takes them.
static HANDED_OFF: std::sync::Mutex<Vec<HandedOff>> = std::sync::Mutex::new(Vec::new());

fn render_inputs(
    prompt: &str,
    system: Option<&str>,
    history: Option<&[hipfire_runtime::prompt_frame::Message]>,
) -> String {
    serde_json::json!([prompt, system, history]).to_string()
}

/// Keep `prompt` (rendered at lane assignment) for the singleton that serves
/// the handed-off request `key` (wire message `msg`): a peer that commits a
/// turn before the singleton runs can change or evict the cached reasoning
/// the prompt replayed.
pub fn note_handoff(
    key: &hipfire_engine::terminal::AttemptKey,
    msg: &serde_json::Value,
    prompt: &[u32],
) {
    let Ok(history) = hipfire_engine::prompt::parse_generate_messages(msg) else {
        return;
    };
    let inputs = render_inputs(
        &hipfire_engine::prompt::generate_prompt(msg),
        msg.get("system").and_then(|v| v.as_str()),
        history.as_deref(),
    );
    let mut handed = HANDED_OFF.lock().unwrap_or_else(|e| e.into_inner());
    handed.retain(|h| (h.id.as_str(), h.attempt_id) != (key.id.as_str(), key.attempt_id));
    handed.push(HandedOff {
        id: key.id.clone(),
        attempt_id: key.attempt_id,
        inputs,
        prompt: prompt.to_vec(),
    });
}

/// The prompt kept for this handed-off request, when its inputs are the
/// ones the lane rendered; the entry is consumed either way.
pub fn take_handoff(
    id: &str,
    attempt_id: u64,
    prompt: &str,
    system: Option<&str>,
    history: Option<&[hipfire_runtime::prompt_frame::Message]>,
) -> Option<Vec<u32>> {
    let mut handed = HANDED_OFF.lock().unwrap_or_else(|e| e.into_inner());
    let at = handed
        .iter()
        .position(|h| (h.id.as_str(), h.attempt_id) == (id, attempt_id))?;
    let h = handed.remove(at);
    (h.inputs == render_inputs(prompt, system, history)).then_some(h.prompt)
}

/// A new batch: no handed-off request of an earlier batch is still waiting
/// for its singleton (they run first, in order); drop entries of requests
/// that ended before it ran (an abort during the transfer).
pub fn clear_handoffs() {
    HANDED_OFF.lock().unwrap_or_else(|e| e.into_inner()).clear();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_handed_off_request_keeps_the_prompt_its_lane_rendered() {
        let msg = |prompt: &str| {
            serde_json::json!({"type": "generate", "id": "hipf1456-a", "attempt_id": 1,
                               "messages": [{"role": "user", "content": prompt}]})
        };
        let key = hipfire_engine::terminal::AttemptKey::new("hipf1456-a", 1);
        let take = |prompt: &str| {
            let m = msg(prompt);
            let history = hipfire_engine::prompt::parse_generate_messages(&m).unwrap();
            take_handoff(
                "hipf1456-a",
                1,
                &hipfire_engine::prompt::generate_prompt(&m),
                None,
                history.as_deref(),
            )
        };
        // The replayed render survives whatever the turn cache holds later.
        note_handoff(&key, &msg("follow-up"), &[1, 2, 3]);
        assert_eq!(take("follow-up"), Some(vec![1, 2, 3]));
        assert_eq!(take("follow-up"), None, "taken once");
        // A reused key with other content renders afresh.
        note_handoff(&key, &msg("follow-up"), &[1, 2, 3]);
        assert_eq!(take("another request"), None);
        assert_eq!(take("follow-up"), None, "the mismatch consumed it");
        note_handoff(&key, &msg("follow-up"), &[1, 2, 3]);
        clear_handoffs();
        assert_eq!(take("follow-up"), None);
    }
}
