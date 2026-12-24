// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! Plain incremental-UTF-8 wire protocol (`PlainWire` / `PlainStream`) for
//! Qwen2 (`arch_id = 7`) and dots-ocr (`arch_id = 8`), and LLaMA's ChatML
//! relative-position wire adapter (`LlamaWire`).

use super::chatml::{ChatMl, ChatMlStream, Host, ProtocolEmit, WireProtocol};
use super::{DoneMetrics, Emit, Fallback, Verdict};
use crate::ar::GenerationRoute;
use crate::dense::{emit_active_attempt_error, emit_dense_token_text};
use hipfire_engine::terminal::check_abort;
use hipfire_loader::{AsstTurnCache, LoadedModel};
use hipfire_runtime::prompt_frame::{
    AssistantPrefix, ChatFrame, JinjaChatFrame, Message, Role, ToolCall,
};
use hipfire_runtime::sampler::SamplerConfig;
use hipfire_runtime::tokenizer::{TokenTextStream, Tokenizer};
use std::io::{Stdout, Write};

/// Render MiniMax-M2's trained prompt frame for legacy and engine requests.
pub fn render_minimax_prompt(
    m: &LoadedModel,
    prompt: &str,
    system: Option<&str>,
    tools: Option<&[serde_json::Value]>,
    history: Option<&[Message]>,
    max_think_tokens: usize,
) -> Result<(Vec<u32>, bool), String> {
    let tokenizer = m.tokenizer.as_ref().ok_or("tokenizer not loaded")?;
    let Some(template) = m.chat_template.as_ref() else {
        return Ok((
            ChatFrame {
                tokenizer,
                system,
                user: prompt,
                assistant_prefix: AssistantPrefix::Plain,
                raw: false,
            }
            .build(),
            false,
        ));
    };
    let frame = JinjaChatFrame {
        tokenizer,
        template,
        system,
        user: prompt,
        enable_thinking: max_think_tokens != 1,
        bos_token: None,
        reasoning_strength: None,
        reasoning_effort: None,
    };
    let rendered = if tools.is_some() || history.is_some() {
        let synthesized: Vec<Message>;
        let messages = match history {
            Some(history) => history,
            None => {
                let mut messages = Vec::new();
                if let Some(system) = system {
                    messages.push(Message {
                        role: Role::System,
                        content: system.to_string(),
                        reasoning_content: None,
                        name: None,
                        rendered_name: None,
                        tool_calls: Vec::new(),
                        tool_call_id: None,
                        tool_plan: String::new(),
                    });
                }
                messages.push(Message {
                    role: Role::User,
                    content: prompt.to_string(),
                    reasoning_content: None,
                    name: None,
                    rendered_name: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                    tool_plan: String::new(),
                });
                synthesized = messages;
                &synthesized
            }
        };
        frame.render_messages(messages, tools, None)
    } else {
        frame.render()
    };
    match rendered {
        Ok(rendered) => {
            let primed_think = rendered.trim_end().ends_with("<think>");
            Ok((tokenizer.encode(&rendered), primed_think))
        }
        Err(error) => {
            eprintln!(
                "[daemon] jinja render failed in minimax path ({error}) — falling back to Plain"
            );
            Ok((
                ChatFrame {
                    tokenizer,
                    system,
                    user: prompt,
                    assistant_prefix: AssistantPrefix::Plain,
                    raw: false,
                }
                .build(),
                false,
            ))
        }
    }
}

/// Render Cohere2-MoE's exact trained Jinja prompt for legacy and engine AR.
/// A missing or broken template is a refusal; ChatML is off-distribution.
pub fn render_cohere_prompt(
    tokenizer: &Tokenizer,
    chat_template: Option<&str>,
    prompt: &str,
    system: Option<&str>,
    tools: Option<&[serde_json::Value]>,
    history: Option<&[Message]>,
    max_think_tokens: usize,
) -> Result<(Vec<u32>, bool), String> {
    let Some(template) = chat_template else {
        let why = "model .hfq carries no chat_template";
        eprintln!(
            "[daemon] cohere2moe cannot build a valid prompt frame ({why}) — refusing ChatML fallback"
        );
        return Err(format!(
            "cohere2moe requires its jinja chat template ({why})"
        ));
    };
    let frame = JinjaChatFrame {
        tokenizer,
        template,
        system,
        user: prompt,
        enable_thinking: max_think_tokens != 1,
        bos_token: None,
        reasoning_strength: None,
        reasoning_effort: None,
    };
    let rendered = if tools.is_some() || history.is_some() {
        let synthesized: Vec<Message>;
        let messages = match history {
            Some(history) => history,
            None => {
                let mut messages = Vec::new();
                if let Some(system) = system {
                    messages.push(Message {
                        role: Role::System,
                        content: system.to_string(),
                        reasoning_content: None,
                        name: None,
                        rendered_name: None,
                        tool_calls: Vec::new(),
                        tool_call_id: None,
                        tool_plan: String::new(),
                    });
                }
                messages.push(Message {
                    role: Role::User,
                    content: prompt.to_string(),
                    reasoning_content: None,
                    name: None,
                    rendered_name: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                    tool_plan: String::new(),
                });
                synthesized = messages;
                &synthesized
            }
        };
        frame.render_messages(messages, tools, None)
    } else {
        frame.render()
    };
    match rendered {
        Ok(rendered) => {
            let primed_think = rendered.trim_end().ends_with("<think>");
            if hipfire_config::developer_var("HIPFIRE_C2M_DUMP_PROMPT")
                .ok()
                .as_deref()
                == Some("1")
            {
                let ids = tokenizer.encode(&rendered);
                eprintln!(
                    "[c2m prompt dump] rendered chars={} tokens={}\n>>> HEAD(400):\n{}\n>>> TAIL(800):\n{}\n<<< end",
                    rendered.len(), ids.len(),
                    &rendered[..rendered.len().min(400)],
                    &rendered[rendered.len().saturating_sub(800)..],
                );
            }
            Ok((tokenizer.encode(&rendered), primed_think))
        }
        Err(error) => {
            eprintln!(
                "[daemon] cohere2moe jinja render failed ({error}) — refusing ChatML fallback"
            );
            Err(format!("cohere2moe jinja render failed: {error}"))
        }
    }
}

/// Render a batched MiniMax request as the singleton route does.
pub fn render_minimax_request(
    m: &LoadedModel,
    req: &hipfire_engine::scheduler::BatchPendingRequest,
) -> Result<(Vec<u32>, bool), (String, &'static str)> {
    if req.max_tokens == 0 {
        return Err(("max_tokens must be > 0".to_string(), "validation"));
    }
    let msg = &req.original_msg;
    let prompt = hipfire_runtime::tokenizer::maybe_normalize_prompt(
        msg.get("prompt")
            .and_then(|v| v.as_str())
            .unwrap_or("Hello"),
    );
    let history = hipfire_engine::prompt::parse_generate_messages(msg)
        .map_err(|e| (format!("invalid messages field: {e}"), "validation"))?;
    let tools = msg
        .get("tools")
        .and_then(|v| v.as_array())
        .map(|tools| tools.as_slice());
    render_minimax_prompt(
        m,
        &prompt,
        msg.get("system").and_then(|v| v.as_str()),
        tools,
        history.as_deref(),
        req.max_think_tokens,
    )
    .map_err(|error| (error, "validation"))
}

/// Render a Qwen2 request's prompt ids identically to `generate_qwen2` on
/// single-turn prompts, and through `build_cached_history_jinja` when a
/// `messages` history is present so echoed assistant turns splice verbatim
/// emitted token ids from `asst_turn_cache` without BPE boundary drift.
pub fn render_qwen2_prompt(
    m: &mut LoadedModel,
    prompt: &str,
    system: Option<&str>,
    history: Option<&[Message]>,
) -> Result<Vec<u32>, String> {
    let LoadedModel {
        tokenizer,
        chat_template,
        asst_turn_cache,
        ..
    } = m;
    let tokenizer = tokenizer.as_ref().ok_or("tokenizer not loaded")?;
    render_qwen2_prompt_with(
        tokenizer,
        chat_template.as_deref(),
        asst_turn_cache,
        prompt,
        system,
        history,
    )
}

fn render_qwen2_prompt_with(
    tokenizer: &Tokenizer,
    chat_template: Option<&str>,
    asst_turn_cache: &mut AsstTurnCache,
    prompt: &str,
    system: Option<&str>,
    history: Option<&[Message]>,
) -> Result<Vec<u32>, String> {
    let ids = if let Some(template) = chat_template {
        let frame = JinjaChatFrame {
            tokenizer,
            template,
            system,
            user: prompt,
            enable_thinking: true,
            bos_token: None,
            reasoning_strength: None,
            reasoning_effort: None,
        };
        let rendered = if let Some(msgs) = history {
            hipfire_runtime::prompt_frame::build_cached_history_jinja(&frame, msgs, None, |msg| {
                let normalized = crate::common::normalize_asst_turn_for_fingerprint(&msg.content);
                let fp =
                    hipfire_engine::turn_cache::asst_turn_fingerprint(&normalized, &msg.tool_calls);
                crate::common::lookup_echoed_asst_turn(asst_turn_cache, fp, &normalized, msg)
                    .cloned()
            })
        } else {
            frame.render().map(|text| tokenizer.encode(&text))
        };
        match rendered {
            Ok(tokens) => tokens,
            Err(e) => {
                eprintln!("[daemon] qwen2 jinja render failed ({e}) — falling back to raw encode");
                tokenizer.encode(prompt)
            }
        }
    } else {
        tokenizer.encode(prompt)
    };
    if ids.is_empty() {
        return Err("empty prompt after tokenize".into());
    }
    Ok(ids)
}

/// Render a batched Qwen2 request (`engine/serve.rs`).
pub fn render_qwen2_request(
    m: &mut LoadedModel,
    req: &hipfire_engine::scheduler::BatchPendingRequest,
) -> Result<Vec<u32>, (String, &'static str)> {
    if req.max_tokens == 0 {
        return Err(("max_tokens must be > 0".to_string(), "validation"));
    }
    let msg = &req.original_msg;
    let prompt = hipfire_runtime::tokenizer::maybe_normalize_prompt(
        msg.get("prompt")
            .and_then(|v| v.as_str())
            .unwrap_or("Hello"),
    );
    let history = hipfire_engine::prompt::parse_generate_messages(msg)
        .map_err(|e| (format!("invalid messages field: {e}"), "validation"))?;
    render_qwen2_prompt(
        m,
        &prompt,
        msg.get("system").and_then(|v| v.as_str()),
        history.as_deref(),
    )
    .map_err(|e| (e, "validation"))
}

/// Concatenate multi-turn content verbatim for template-less dots-ocr text
/// prompts so a single-message prompt matches raw `tokenizer.encode(prompt)`
/// byte-for-byte while multi-turn histories join messages with `\n`.
pub fn render_dots_messages(tokenizer: &Tokenizer, msgs: &[Message]) -> Vec<u32> {
    let mut s = String::new();
    for (i, m) in msgs.iter().enumerate() {
        match m.role {
            Role::System | Role::User | Role::Assistant | Role::Tool => {
                if i > 0 {
                    s.push('\n');
                }
                s.push_str(&m.content);
            }
        }
    }
    tokenizer.encode(&s)
}

/// Render a batched dots-ocr text request (`engine/serve.rs`).
pub fn render_dots_request(
    m: &LoadedModel,
    req: &hipfire_engine::scheduler::BatchPendingRequest,
) -> Result<Vec<u32>, (String, &'static str)> {
    if req.max_tokens == 0 {
        return Err(("max_tokens must be > 0".to_string(), "validation"));
    }
    let tokenizer = m
        .tokenizer
        .as_ref()
        .ok_or_else(|| ("tokenizer not loaded".to_string(), "validation"))?;
    let msg = &req.original_msg;
    let history = hipfire_engine::prompt::parse_generate_messages(msg)
        .map_err(|e| (format!("invalid messages field: {e}"), "validation"))?;
    let ids = if let Some(msgs) = history.as_deref().filter(|h| !h.is_empty()) {
        render_dots_messages(tokenizer, msgs)
    } else {
        let text = hipfire_runtime::tokenizer::maybe_normalize_prompt(
            msg.get("prompt")
                .and_then(|v| v.as_str())
                .unwrap_or("Hello"),
        );
        tokenizer.encode(&text)
    };
    if ids.is_empty() {
        return Err(("empty prompt after tokenize".to_string(), "validation"));
    }
    Ok(ids)
}

/// Plain incremental UTF-8 streaming protocol (Qwen2 and dots-ocr): stops on
/// `eos` without emitting or committing the EOS token, and stamps committed
/// events at decode-relative positions `0, 1, 2, ...`.
pub struct PlainWire<'a> {
    pub eos: &'a [u32],
    /// When `true`, stamps `total_ms` on the `done` envelope.
    pub include_total_ms: bool,
    /// When `true`, records the committed assistant turn in `asst_turn_cache`
    /// so subsequent multi-turn prompts splice the verbatim emitted token ids.
    pub cache_turn: bool,
}

impl WireProtocol for PlainWire<'_> {
    fn started_in_think(&self) -> bool {
        false
    }

    fn open<'a>(&'a self, host: Host<'a>) -> Box<dyn ProtocolEmit + 'a> {
        Box::new(PlainEmit {
            stream: if self.cache_turn {
                PlainStream::new_cached()
            } else {
                PlainStream::new()
            },
            eos: self.eos,
            host,
            streamed: Vec::new(),
        })
    }

    fn stamp_done(&self, done: &mut serde_json::Value, metrics: &DoneMetrics) {
        if self.include_total_ms {
            done["total_ms"] = ((metrics.total_ms * 10.0).round() / 10.0).into();
        }
    }
}

/// MiniMax-M2's raw UTF-8 stream, with its template-primed think opener.
pub struct MiniMaxWire<'a> {
    pub eos: &'a [u32],
    pub started_in_think: bool,
}

impl WireProtocol for MiniMaxWire<'_> {
    fn started_in_think(&self) -> bool {
        self.started_in_think
    }

    fn open<'a>(&'a self, host: Host<'a>) -> Box<dyn ProtocolEmit + 'a> {
        Box::new(PlainEmit {
            stream: PlainStream::new_minimax(self.started_in_think),
            eos: self.eos,
            host,
            streamed: Vec::new(),
        })
    }

    fn stamp_done(&self, done: &mut serde_json::Value, metrics: &DoneMetrics) {
        done["tok_s"] = done["decode_tok_s"].clone();
        done["total_ms"] = ((metrics.total_ms * 10.0).round() / 10.0).into();
    }
}

/// Per-request stream state for plain MiniMax, Qwen2 and dots-ocr text.
pub struct PlainStream {
    text: TokenTextStream,
    generated: usize,
    think_opener: bool,
    cache_turn: bool,
    visible: String,
    finished: bool,
}

impl PlainStream {
    pub fn new() -> Self {
        Self::new_minimax(false)
    }

    pub fn new_cached() -> Self {
        Self {
            text: TokenTextStream::new(),
            generated: 0,
            think_opener: false,
            cache_turn: true,
            visible: String::new(),
            finished: false,
        }
    }

    pub fn new_minimax(started_in_think: bool) -> Self {
        Self {
            text: TokenTextStream::new(),
            generated: 0,
            think_opener: started_in_think,
            cache_turn: false,
            visible: String::new(),
            finished: false,
        }
    }

    pub(crate) fn commit_prompt(&mut self, host: &mut Host<'_>) {
        *host.seq_pos = host.prompt.len();
        host.conversation.extend_from_slice(host.prompt);
        self.emit_think_opener(host);
    }

    pub(crate) fn emit_think_opener(&mut self, host: &mut Host<'_>) {
        if std::mem::take(&mut self.think_opener) {
            emit_dense_token_text(host.out, host.id, "<think>\n");
        }
    }

    pub fn emit(
        &mut self,
        eos: &[u32],
        host: &mut Host<'_>,
        token: u32,
    ) -> Result<(Verdict, Vec<u32>), String> {
        // Like ChatML, commit EOS so the final KV row matches the reusable prefix.
        host.conversation.push(token);
        *host.seq_pos += 1;
        if eos.contains(&token) {
            return Ok((Verdict::Eos, Vec::new()));
        }
        crate::common::emit_committed_event(
            host.out,
            host.id,
            token,
            self.generated,
            host.t0.elapsed().as_millis() as u64,
        );
        self.generated += 1;
        let frag = self.text.push(host.tokenizer, token);
        if !frag.is_empty() {
            if self.cache_turn {
                self.visible.push_str(&frag);
            }
            emit_dense_token_text(host.out, host.id, &frag);
            let _ = host.out.flush();
        }
        Ok((Verdict::Continue, Vec::new()))
    }

    pub fn finish(
        &mut self,
        out: &mut Stdout,
        id: &str,
        length: bool,
    ) -> Result<(&'static str, Vec<ToolCall>), String> {
        let tail = self.text.flush();
        if !tail.is_empty() {
            if self.cache_turn {
                self.visible.push_str(&tail);
            }
            emit_dense_token_text(out, id, &tail);
            let _ = out.flush();
        }
        self.finished = true;
        Ok((if length { "length" } else { "stop" }, Vec::new()))
    }

    /// Store the exact emitted token ids under the normalized visible text
    /// fingerprint when turn caching is enabled and the stream finished.
    pub fn commit_turn(&self, streamed: &[u32], cache: &mut AsstTurnCache) {
        if !self.cache_turn || !self.finished || streamed.is_empty() {
            return;
        }
        let normalized = crate::common::normalize_asst_turn_for_fingerprint(&self.visible);
        if normalized.trim().is_empty() {
            return;
        }
        let fp = hipfire_engine::turn_cache::asst_turn_fingerprint(&normalized, &[]);
        cache.insert(
            fp,
            hipfire_runtime::prompt_frame::CachedAssistantTurn {
                reasoning: None,
                tools: Vec::new(),
                content: Some(hipfire_runtime::prompt_frame::CachedAssistantBody {
                    token_ids: streamed.to_vec(),
                    text: String::new(),
                }),
            },
        );
    }
}

struct PlainEmit<'a> {
    eos: &'a [u32],
    host: Host<'a>,
    stream: PlainStream,
    streamed: Vec<u32>,
}

impl Emit for PlainEmit<'_> {
    fn commit_prompt(&mut self) {
        self.stream.commit_prompt(&mut self.host);
    }

    fn emit(&mut self, token: u32) -> Result<(Verdict, Vec<u32>), String> {
        let out = self.stream.emit(self.eos, &mut self.host, token)?;
        if out.0 != Verdict::Eos {
            self.streamed.push(token);
        }
        Ok(out)
    }

    fn history(&self) -> &[u32] {
        self.host.conversation
    }

    fn aborted(&self) -> bool {
        check_abort(self.host.id)
    }
}

impl ProtocolEmit for PlainEmit<'_> {
    fn finish(&mut self, length: bool) -> Result<(&'static str, Vec<ToolCall>), String> {
        self.stream.finish(self.host.out, self.host.id, length)
    }

    fn out(&mut self) -> &mut Stdout {
        self.host.out
    }

    fn clear_history(&mut self) {
        *self.host.seq_pos = 0;
        self.host.conversation.clear();
        self.streamed.clear();
    }

    fn commit_turn(&mut self, cache: &mut AsstTurnCache) {
        self.stream.commit_turn(&self.streamed, cache);
    }
}

/// LLaMA wire protocol: identical to [`ChatMl`] (`EosFilter` +
/// `ThinkOutputRouter`), but stamps `committed` events at decode-relative
/// positions (`0, 1, 2, ...`) to match legacy `ar.rs:6402`. It stores no
/// `asst_turn_cache` turn: history renders from text (see
/// `try_run_llama_engine`), and a stored body would make a legacy turn splice it.
pub struct LlamaWire<'a> {
    pub chatml: ChatMl<'a>,
}

impl WireProtocol for LlamaWire<'_> {
    fn started_in_think(&self) -> bool {
        self.chatml.started_in_think
    }

    fn open<'a>(&'a self, host: Host<'a>) -> Box<dyn ProtocolEmit + 'a> {
        Box::new(LlamaEmit {
            stream: ChatMlStream::new(&self.chatml, host.id),
            spec: &self.chatml,
            host,
            streamed: Vec::new(),
        })
    }
}

struct LlamaEmit<'a> {
    spec: &'a ChatMl<'a>,
    host: Host<'a>,
    stream: ChatMlStream,
    streamed: Vec<u32>,
}

impl Emit for LlamaEmit<'_> {
    fn commit_prompt(&mut self) {
        *self.host.seq_pos = self.host.prompt.len();
        self.host.conversation.extend_from_slice(self.host.prompt);
    }

    fn emit(&mut self, token: u32) -> Result<(Verdict, Vec<u32>), String> {
        self.stream
            .emit_with_pos(self.spec, &mut self.host, &mut self.streamed, token, true)
    }

    fn history(&self) -> &[u32] {
        self.host.conversation
    }

    fn aborted(&self) -> bool {
        check_abort(self.host.id)
    }

    fn window_cap(&self) -> Option<usize> {
        self.stream.window_cap(self.spec.started_in_think)
    }
}

impl ProtocolEmit for LlamaEmit<'_> {
    fn finish(&mut self, length: bool) -> Result<(&'static str, Vec<ToolCall>), String> {
        self.stream.finish(self.host.out, length)
    }

    fn out(&mut self) -> &mut Stdout {
        self.host.out
    }

    fn clear_history(&mut self) {
        *self.host.seq_pos = 0;
        self.host.conversation.clear();
        self.streamed.clear();
    }

    fn commit_turn(&mut self, _cache: &mut AsstTurnCache) {}
}

/// Run MiniMax AR on the engine loop when enabled, or fall back to legacy.
#[allow(clippy::too_many_arguments)]
pub fn try_run_minimax_engine(
    m: &mut LoadedModel,
    gpu: &mut rdna_compute::Gpu,
    stdout: &mut Stdout,
    id: &str,
    prompt: &str,
    system_prompt: Option<&str>,
    tools: Option<&[serde_json::Value]>,
    messages_history: Option<&[Message]>,
    max_think_tokens: usize,
    sampler: SamplerConfig,
    max_tokens: usize,
    request_seed: u32,
) -> bool {
    if !super::runs_on_engine(GenerationRoute::MiniMaxAr) {
        return false;
    }
    let (prompt_tokens, started_in_think) = match render_minimax_prompt(
        m,
        prompt,
        system_prompt,
        tools,
        messages_history,
        max_think_tokens,
    ) {
        Ok(rendered) => rendered,
        Err(message) => {
            emit_active_attempt_error(stdout, Some(id), &message, "validation", false, false);
            return true;
        }
    };
    if prompt_tokens.is_empty() {
        emit_active_attempt_error(
            stdout,
            Some(id),
            "empty prompt after tokenize",
            "validation",
            false,
            false,
        );
        return true;
    }
    let Some(state) = m.state.as_deref() else {
        return false;
    };
    let eos = state.eos_ids();
    let protocol = MiniMaxWire {
        eos: &eos,
        started_in_think,
    };
    let request = super::run::Request {
        sampler,
        max_tokens,
        seed: request_seed,
        opened: false,
        context_fit: false,
        spec: None,
        generated_only_penalties: false,
    };
    match super::run::run(
        m,
        gpu,
        stdout,
        id,
        GenerationRoute::MiniMaxAr,
        &prompt_tokens,
        &protocol,
        request,
    ) {
        super::run::Outcome::Served => true,
        super::run::Outcome::Declined(reason) => {
            super::fell_back(id, Fallback::EngineToLegacy, &reason);
            false
        }
    }
}
/// Run a Qwen2 AR request on the engine loop when enabled. Returns `true` if
/// the request reached a terminal (served or refused), or `false` when the
/// engine declined and the caller must fall through to legacy `generate_qwen2`.
#[allow(clippy::too_many_arguments)]
pub fn try_run_qwen2_engine(
    m: &mut LoadedModel,
    gpu: &mut rdna_compute::Gpu,
    stdout: &mut Stdout,
    id: &str,
    prompt: &str,
    system_prompt: Option<&str>,
    messages_history: Option<&[Message]>,
    sampler: SamplerConfig,
    max_tokens: usize,
    request_seed: u32,
) -> bool {
    if !super::runs_on_engine(GenerationRoute::Qwen2Ar) {
        return false;
    }
    let prompt_tokens = match render_qwen2_prompt(m, prompt, system_prompt, messages_history) {
        Ok(ids) => ids,
        Err(msg) => {
            emit_active_attempt_error(stdout, Some(id), &msg, "validation", false, false);
            return true;
        }
    };
    let eos = m
        .state
        .as_deref()
        .map_or_else(Vec::new, |state| state.eos_ids());
    let protocol = PlainWire {
        eos: &eos,
        include_total_ms: true,
        cache_turn: true,
    };
    let request = super::run::Request {
        sampler,
        max_tokens,
        seed: request_seed,
        opened: false,
        context_fit: false,
        spec: None,
        generated_only_penalties: false,
    };
    match super::run::run(
        m,
        gpu,
        stdout,
        id,
        GenerationRoute::Qwen2Ar,
        &prompt_tokens,
        &protocol,
        request,
    ) {
        super::run::Outcome::Served => true,
        super::run::Outcome::Declined(reason) => {
            super::fell_back(id, Fallback::EngineToLegacy, &reason);
            false
        }
    }
}

/// Run a dots-ocr text request on the engine loop when enabled. Returns `true`
/// if served or refused, or `false` to fall through to `generate_dots_ocr_text`.
#[allow(clippy::too_many_arguments)]
pub fn try_run_dots_text_engine(
    m: &mut LoadedModel,
    gpu: &mut rdna_compute::Gpu,
    stdout: &mut Stdout,
    id: &str,
    prompt: &str,
    messages_history: Option<&[Message]>,
    sampler: SamplerConfig,
    max_tokens: usize,
    request_seed: u32,
    opened: bool,
) -> bool {
    if !super::runs_on_engine(GenerationRoute::DotsOcr) {
        return false;
    }
    let Some(tokenizer) = m.tokenizer.as_ref() else {
        emit_active_attempt_error(
            stdout,
            Some(id),
            "tokenizer not loaded",
            "validation",
            false,
            false,
        );
        return true;
    };
    let prompt_tokens = if let Some(msgs) = messages_history.filter(|h| !h.is_empty()) {
        render_dots_messages(tokenizer, msgs)
    } else {
        tokenizer.encode(prompt)
    };
    if prompt_tokens.is_empty() {
        emit_active_attempt_error(
            stdout,
            Some(id),
            "empty prompt after tokenize",
            "validation",
            false,
            false,
        );
        return true;
    }
    let spec = m.speculator.as_deref().map(|drafter| {
        let config = crate::qwen::qwen_spec_config(
            m.arch_id,
            false,
            false,
            drafter,
            &gpu.arch,
            &sampler,
            u64::from(request_seed),
            false,
            0.0,
        );
        super::spec::SpecRequest {
            config,
            stamp: crate::qwen::qwen_spec_engine_done,
        }
    });
    let eos = m
        .state
        .as_deref()
        .map_or_else(Vec::new, |state| state.eos_ids());
    let protocol = PlainWire {
        eos: &eos,
        include_total_ms: false,
        cache_turn: false,
    };
    let request = super::run::Request {
        sampler,
        max_tokens,
        seed: request_seed,
        opened,
        context_fit: false,
        spec,
        generated_only_penalties: false,
    };
    match super::run::run(
        m,
        gpu,
        stdout,
        id,
        GenerationRoute::DotsOcr,
        &prompt_tokens,
        &protocol,
        request,
    ) {
        super::run::Outcome::Served => true,
        super::run::Outcome::Declined(reason) => {
            super::fell_back(id, Fallback::EngineToLegacy, &reason);
            false
        }
    }
}

/// A LLaMA lane request's prompt ([`render_llama_prompt`]) and whether
/// generation starts inside a think block, or its refusal and wire class.
pub fn render_llama_request(
    m: &LoadedModel,
    req: &hipfire_engine::scheduler::BatchPendingRequest,
) -> Result<(Vec<u32>, bool), (String, &'static str)> {
    if req.max_tokens == 0 {
        return Err(("max_tokens must be > 0".to_string(), "validation"));
    }
    let msg = &req.original_msg;
    let prompt = hipfire_runtime::tokenizer::maybe_normalize_prompt(
        msg.get("prompt")
            .and_then(|v| v.as_str())
            .unwrap_or("Hello"),
    );
    let history = hipfire_engine::prompt::parse_generate_messages(msg)
        .map_err(|e| (format!("invalid messages field: {e}"), "validation"))?;
    let tools = msg
        .get("tools")
        .and_then(|v| v.as_array())
        .filter(|a| !a.is_empty())
        .map(|a| a.as_slice());
    let raw_effort = msg
        .get("reasoning_effort")
        .or_else(|| msg.get("thinking_mode"))
        .and_then(|v| v.as_str());
    let (enabled, effort) = hipfire_engine::prompt::qwen_jinja_reasoning(
        msg.get("thinking_enabled").and_then(|v| v.as_bool()),
        raw_effort,
        req.max_think_tokens,
    );
    render_llama_prompt(
        m,
        &prompt,
        msg.get("system").and_then(|v| v.as_str()),
        history.as_deref(),
        tools,
        req.assistant_prefix,
        enabled,
        effort.as_deref(),
    )
    .map_err(|e| (e, "validation"))
}

/// The prompt of a LLaMA request on the engine loop (singleton and lanes) and
/// whether generation starts inside a think block. History turns render from
/// their text, never as a splice of generated ids from `asst_turn_cache`: a
/// stopped Qwen3 turn's ids hold an empty think block and the EOS that its text
/// does not, so a splice gave turn 2 another prompt than a cold daemon. A chat
/// template that fails to render falls back to the plain frame, unless the
/// request set a reasoning effort (`Err`).
#[allow(clippy::too_many_arguments)]
pub fn render_llama_prompt(
    m: &LoadedModel,
    prompt: &str,
    system_prompt: Option<&str>,
    messages_history: Option<&[Message]>,
    tools: Option<&[serde_json::Value]>,
    assistant_prefix: AssistantPrefix,
    enable_thinking: bool,
    reasoning_effort: Option<&str>,
) -> Result<(Vec<u32>, bool), String> {
    let tokenizer = m.tokenizer.as_ref().ok_or("llama engine: no tokenizer")?;
    let q_tokens = tokenizer.encode(prompt);
    let plain = || {
        ChatFrame {
            tokenizer,
            system: system_prompt,
            user: "",
            assistant_prefix,
            raw: false,
        }
        .build_with_user_tokens(&q_tokens)
    };
    let opens_think = matches!(assistant_prefix, AssistantPrefix::OpenThink);
    let Some(template) = m.chat_template.as_ref() else {
        let tokens = match messages_history {
            Some(history) => hipfire_runtime::prompt_frame::build_cached_history(
                tokenizer,
                system_prompt,
                history,
                &q_tokens,
                assistant_prefix,
                crate::qwen::qwen_history_tool_render(&m.model_path),
                |_| None,
            ),
            None => plain(),
        };
        return Ok((tokens, opens_think));
    };
    let frame = JinjaChatFrame {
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
        let synthesized: Vec<Message>;
        let slice: &[Message] = match messages_history {
            Some(h) => h,
            None => {
                let mut v = Vec::new();
                if let Some(sys) = system_prompt {
                    v.push(Message {
                        role: Role::System,
                        content: sys.to_string(),
                        reasoning_content: None,
                        name: None,
                        rendered_name: None,
                        tool_calls: Vec::new(),
                        tool_call_id: None,
                        tool_plan: String::new(),
                    });
                }
                v.push(Message {
                    role: Role::User,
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
        frame.render_messages(slice, tools, None)
    } else {
        frame.render()
    };
    match render_result {
        Ok(rendered) => Ok((
            tokenizer.encode(&rendered),
            hipfire_engine::emit::render_tail_opens_think(&rendered),
        )),
        Err(e) if reasoning_effort.is_some() => Err(format!("jinja render: {e}")),
        Err(e) => {
            eprintln!("[daemon] jinja render failed ({e}) — falling back to Plain");
            Ok((plain(), opens_think))
        }
    }
}

/// Run a LLaMA AR request (arch 0 or arch 1) on the engine loop when enabled.
/// Returns `true` if served or refused, or `false` to fall through to legacy.
#[allow(clippy::too_many_arguments)]
pub fn try_run_llama_engine(
    m: &mut LoadedModel,
    gpu: &mut rdna_compute::Gpu,
    stdout: &mut Stdout,
    id: &str,
    prompt: &str,
    system_prompt: Option<&str>,
    messages_history: Option<&[Message]>,
    tools: Option<&[serde_json::Value]>,
    assistant_prefix: AssistantPrefix,
    enable_thinking: bool,
    reasoning_effort: Option<&str>,
    stop: &[String],
    min_tokens: usize,
    max_think_tokens: usize,
    sampler: SamplerConfig,
    max_tokens: usize,
    request_seed: u32,
) -> bool {
    if !super::runs_on_engine(GenerationRoute::LlamaAr) || m.llama().is_none() {
        return false;
    }
    if m.tokenizer.is_none() {
        return false;
    }
    let (prompt_tokens, started_in_think) = match render_llama_prompt(
        m,
        prompt,
        system_prompt,
        messages_history,
        tools,
        assistant_prefix,
        enable_thinking,
        reasoning_effort,
    ) {
        Ok(rendered) => rendered,
        Err(message) => {
            emit_active_attempt_error(stdout, Some(id), &message, "validation", false, false);
            let _ = stdout.flush();
            return true;
        }
    };
    if prompt_tokens.is_empty() {
        emit_active_attempt_error(
            stdout,
            Some(id),
            "llama prompt rendered to zero tokens",
            "validation",
            false,
            false,
        );
        return true;
    }
    let mut eos = m
        .state
        .as_deref()
        .map_or_else(Vec::new, |state| state.eos_ids());
    if let Some(tok) = m.tokenizer.as_ref() {
        let im_end = tok.encode("<|im_end|>");
        if im_end.len() == 1 && !eos.contains(&im_end[0]) {
            eos.push(im_end[0]);
        }
    }
    let protocol = LlamaWire {
        chatml: ChatMl {
            started_in_think,
            tools: tools.is_some(),
            stop,
            min_tokens,
            max_think_tokens,
            eos: &eos,
            skip_eos_commit: false,
        },
    };
    let request = super::run::Request {
        sampler,
        max_tokens,
        seed: request_seed,
        opened: false,
        context_fit: false,
        spec: None,
        generated_only_penalties: false,
    };
    match super::run::run(
        m,
        gpu,
        stdout,
        id,
        GenerationRoute::LlamaAr,
        &prompt_tokens,
        &protocol,
        request,
    ) {
        super::run::Outcome::Served => true,
        super::run::Outcome::Declined(reason) => {
            super::fell_back(id, Fallback::EngineToLegacy, &reason);
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_tokenizer() -> Tokenizer {
        let json = serde_json::json!({
            "model": {
                "type": "BPE",
                "vocab": {
                    "<pad>": 0,
                    "H": 1, "e": 2, "l": 3, "o": 4,
                    " ": 5, "w": 6, "r": 7, "d": 8,
                    "\n": 9, "s": 10, "c": 11, "n": 12,
                    "t": 13, "u": 14, "<|im_end|>": 15
                },
                "merges": []
            },
            "added_tokens": [
                {"id": 15, "content": "<|im_end|>", "special": true}
            ]
        });
        Tokenizer::from_hf_json(&json.to_string()).expect("test tokenizer")
    }

    fn msg(role: &str, content: &str) -> Message {
        serde_json::from_value(serde_json::json!({"role": role, "content": content})).unwrap()
    }

    #[test]
    fn render_dots_messages_single_turn_matches_raw_encode_without_trailing_newline() {
        let tok = test_tokenizer();
        let msgs = vec![msg("user", "Hello world")];
        assert_eq!(render_dots_messages(&tok, &msgs), tok.encode("Hello world"));
    }

    #[test]
    fn render_dots_messages_joins_multiple_turns_with_inner_newlines_only() {
        let tok = test_tokenizer();
        let msgs = vec![
            msg("user", "Hello"),
            msg("assistant", "world"),
            msg("user", "second"),
        ];
        assert_eq!(
            render_dots_messages(&tok, &msgs),
            tok.encode("Hello\nworld\nsecond")
        );
    }

    #[test]
    fn cohere_prompt_requires_jinja_and_renders_the_authoritative_history() {
        let tokenizer = test_tokenizer();
        let error =
            render_cohere_prompt(&tokenizer, None, "Hello", None, None, None, 0).unwrap_err();
        assert!(error.contains("requires its jinja chat template"));

        let history = vec![msg("user", "Hello"), msg("assistant", "world")];
        let (tokens, primed_think) = render_cohere_prompt(
            &tokenizer,
            Some("{% for m in messages %}{{ m.content }}{% endfor %}"),
            "ignored",
            Some("ignored"),
            None,
            Some(&history),
            0,
        )
        .unwrap();
        assert_eq!(tokens, tokenizer.encode("Helloworld"));
        assert!(!primed_think);
    }

    #[test]
    fn plain_stream_eos_advances_conversation_and_seq_pos_in_lockstep_with_kv() {
        let tok = test_tokenizer();
        let mut out = std::io::stdout();
        let mut conversation = vec![1, 2, 3];
        let mut seq_pos = 3usize;
        let prompt = [1u32, 2, 3];
        let mut host = Host {
            id: "test-eos",
            out: &mut out,
            conversation: &mut conversation,
            seq_pos: &mut seq_pos,
            tokenizer: &tok,
            prompt: &prompt,
            t0: std::time::Instant::now(),
        };
        let mut stream = PlainStream::new();
        let (v1, forced1) = stream.emit(&[15], &mut host, 4).unwrap();
        assert_eq!(v1, Verdict::Continue);
        assert!(forced1.is_empty());
        assert_eq!(stream.generated, 1);
        assert_eq!(*host.seq_pos, 4);
        assert_eq!(host.conversation, &[1, 2, 3, 4]);

        // EOS advances conversation and seq_pos (matching the KV write from
        // Work::Decode) without incrementing emitted `generated` count.
        let (v2, forced2) = stream.emit(&[15], &mut host, 15).unwrap();
        assert_eq!(v2, Verdict::Eos);
        assert!(forced2.is_empty());
        assert_eq!(stream.generated, 1);
        assert_eq!(*host.seq_pos, 5);
        assert_eq!(host.conversation, &[1, 2, 3, 4, 15]);
    }

    #[test]
    fn plain_wire_stamps_total_ms_only_when_configured() {
        let metrics = DoneMetrics {
            prompt_tokens: 10,
            cached_tokens: 0,
            generated: 5,
            prefill_ms: 12.34,
            ttft_ms: 13.0,
            decode_ms: 45.67,
            total_ms: 58.04,
        };
        let mut qwen_done = serde_json::json!({});
        PlainWire {
            eos: &[15],
            include_total_ms: true,
            cache_turn: true,
        }
        .stamp_done(&mut qwen_done, &metrics);
        assert_eq!(qwen_done["total_ms"], serde_json::json!(58.0));

        let mut dots_done = serde_json::json!({});
        PlainWire {
            eos: &[15],
            include_total_ms: false,
            cache_turn: false,
        }
        .stamp_done(&mut dots_done, &metrics);
        assert!(dots_done.get("total_ms").is_none());
    }

    #[test]
    fn qwen2_plain_wire_caches_and_splices_emitted_tokens_across_bpe_boundary() {
        // Build a tokenizer with ChatML structural tokens, atomic reserved
        // sentinels for splice, and an alternative split ("LR" + "U" vs "LRU")
        // so plain re-tokenization diverges from the emitted tokens.
        let tok_json = serde_json::json!({
            "version": "1.0",
            "added_tokens": [
                {"id": 1, "content": "<|im_start|>", "special": true},
                {"id": 2, "content": "<|im_end|>", "special": true},
                {"id": 3, "content": "<|reserved_0|>", "special": true},
                {"id": 4, "content": "<|reserved_1|>", "special": true},
                {"id": 5, "content": "<|reserved_2|>", "special": true}
            ],
            "model": {
                "type": "BPE",
                "vocab": {
                    "<unk>": 0,
                    "<|im_start|>": 1,
                    "<|im_end|>": 2,
                    "<|reserved_0|>": 3,
                    "<|reserved_1|>": 4,
                    "<|reserved_2|>": 5,
                    "u": 6, "s": 7, "e": 8, "r": 9, "a": 10, "i": 11, "t": 12, "n": 13,
                    "\n": 14, "L": 15, "R": 16, "U": 17, "LR": 18, "LRU": 19,
                    "q": 20, "f": 21, " ": 22
                },
                "merges": ["L R", "LR U"]
            }
        });
        let tok = Tokenizer::from_hf_json(&tok_json.to_string()).expect("tokenizer");
        let template = "{%- for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor %}<|im_start|>assistant\n";

        // Turn 0 emits [L, R, U, " ", " "] (ids 15, 16, 17, 22, 22 -> "LRU  ") plus EOS 2.
        // Plain re-tokenization merges L+R+U into 19 ("LRU"), diverging from [15, 16, 17].
        let mut cache = AsstTurnCache::new_from_env();
        let mut out = std::io::stdout();
        let mut conv = Vec::new();
        let mut seq_pos = 0usize;
        let prompt0 = [1u32, 6, 14, 20, 2, 14, 1, 10, 14];
        let wire = PlainWire {
            eos: &[2],
            include_total_ms: true,
            cache_turn: true,
        };
        {
            let mut emit = wire.open(Host {
                id: "qwen2-cache-test",
                out: &mut out,
                conversation: &mut conv,
                seq_pos: &mut seq_pos,
                tokenizer: &tok,
                prompt: &prompt0,
                t0: std::time::Instant::now(),
            });
            emit.commit_prompt();
            for tok_id in [15u32, 16, 17, 22, 22] {
                let (v, _) = emit.emit(tok_id).unwrap();
                assert_eq!(v, Verdict::Continue);
            }
            // Before finish(), commit_turn must not store partial output.
            emit.commit_turn(&mut cache);
            assert!(cache.is_empty());

            let (v_eos, _) = emit.emit(2).unwrap();
            assert_eq!(v_eos, Verdict::Eos);
            let (reason, _) = emit.finish(false).unwrap();
            assert_eq!(reason, "stop");
            emit.commit_turn(&mut cache);
        }
        assert!(!cache.is_empty());

        // Turn 1 echoes "LRU  " as assistant content. Splicing must replay
        // verbatim [15, 16, 17, 22, 22] instead of merged [19, 22, 22].
        let msgs = vec![
            Message {
                role: Role::User,
                content: "q".into(),
                reasoning_content: None,
                name: None,
                rendered_name: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
                tool_plan: String::new(),
            },
            Message {
                role: Role::Assistant,
                content: "LRU  ".into(),
                reasoning_content: None,
                name: None,
                rendered_name: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
                tool_plan: String::new(),
            },
            Message {
                role: Role::User,
                content: "f".into(),
                reasoning_content: None,
                name: None,
                rendered_name: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
                tool_plan: String::new(),
            },
        ];
        let spliced =
            render_qwen2_prompt_with(&tok, Some(template), &mut cache, "f", None, Some(&msgs))
                .unwrap();
        let mut empty_cache = AsstTurnCache::new_from_env();
        let plain = render_qwen2_prompt_with(
            &tok,
            Some(template),
            &mut empty_cache,
            "f",
            None,
            Some(&msgs),
        )
        .unwrap();
        assert_ne!(
            spliced, plain,
            "plain render merges LRU while splice replays emitted ids"
        );
        assert!(
            spliced.windows(5).any(|w| w == [15, 16, 17, 22, 22]),
            "spliced prompt must preserve emitted [15, 16, 17, 22, 22]: {spliced:?}"
        );
        assert!(
            plain.contains(&19),
            "plain render must merge LRU into token 19: {plain:?}"
        );

        // Non-cached PlainWire (dots-ocr) must never populate asst_turn_cache.
        let mut dots_cache = AsstTurnCache::new_from_env();
        let dots_wire = PlainWire {
            eos: &[2],
            include_total_ms: false,
            cache_turn: false,
        };
        let mut dots_conv = Vec::new();
        let mut dots_pos = 0usize;
        {
            let mut emit = dots_wire.open(Host {
                id: "dots-no-cache",
                out: &mut out,
                conversation: &mut dots_conv,
                seq_pos: &mut dots_pos,
                tokenizer: &tok,
                prompt: &prompt0,
                t0: std::time::Instant::now(),
            });
            emit.commit_prompt();
            let _ = emit.emit(15).unwrap();
            let _ = emit.finish(true).unwrap();
            emit.commit_turn(&mut dots_cache);
        }
        assert!(dots_cache.is_empty());
    }
}
