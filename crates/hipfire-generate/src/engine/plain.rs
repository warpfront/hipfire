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
    AssistantPrefix, ChatFrame, JinjaChatFrame, Message, Role, ToolCall, ToolTurnSplice,
};
use hipfire_runtime::sampler::SamplerConfig;
use hipfire_runtime::tokenizer::{TokenTextStream, Tokenizer};
use std::io::{Stdout, Write};

/// Render a Qwen2 request's prompt ids identically to `generate_qwen2` on
/// single-turn prompts, and through `JinjaChatFrame::render_messages` when a
/// `messages` history is present.
pub fn render_qwen2_prompt(
    m: &LoadedModel,
    prompt: &str,
    system: Option<&str>,
    history: Option<&[Message]>,
) -> Result<Vec<u32>, String> {
    let tokenizer = m.tokenizer.as_ref().ok_or("tokenizer not loaded")?;
    let ids = if let Some(template) = m.chat_template.as_ref() {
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
            frame.render_messages(msgs, None, None)
        } else {
            frame.render()
        };
        match rendered {
            Ok(text) => tokenizer.encode(&text),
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
    m: &LoadedModel,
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

/// FNV-1a 64-bit fingerprint of a preprocessed dots-ocr image (grid dimensions
/// and patch floats) so multi-turn KV reuse isolates `<|imgpad|>` positions
/// across distinct images.
pub fn hash_dots_image(grid_h: usize, grid_w: usize, patches: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |h: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *h ^= u64::from(b);
            *h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    mix(&mut h, &(grid_h as u64).to_le_bytes());
    mix(&mut h, &(grid_w as u64).to_le_bytes());
    for &v in patches {
        mix(&mut h, &v.to_bits().to_le_bytes());
    }
    h
}

/// Plain incremental UTF-8 streaming protocol (Qwen2 and dots-ocr): stops on
/// `eos` without emitting or committing the EOS token, and stamps committed
/// events at decode-relative positions `0, 1, 2, ...`.
pub struct PlainWire<'a> {
    pub eos: &'a [u32],
    /// When `true`, omits `cached_tokens` on the `done` envelope only when zero
    /// is not needed; kept false so `done` carries full engine metrics.
    pub include_total_ms: bool,
}

impl WireProtocol for PlainWire<'_> {
    fn started_in_think(&self) -> bool {
        false
    }

    fn open<'a>(&'a self, host: Host<'a>) -> Box<dyn ProtocolEmit + 'a> {
        Box::new(PlainEmit {
            stream: PlainStream::new(),
            eos: self.eos,
            host,
        })
    }

    fn stamp_done(&self, done: &mut serde_json::Value, metrics: &DoneMetrics) {
        if self.include_total_ms {
            done["total_ms"] = ((metrics.total_ms * 10.0).round() / 10.0).into();
        }
    }
}

/// Per-request stream state for `PlainWire` (shared with `engine/serve.rs`).
pub struct PlainStream {
    text: TokenTextStream,
    generated: usize,
}

impl PlainStream {
    pub fn new() -> Self {
        Self {
            text: TokenTextStream::new(),
            generated: 0,
        }
    }

    pub fn emit(
        &mut self,
        eos: &[u32],
        host: &mut Host<'_>,
        token: u32,
    ) -> Result<(Verdict, Vec<u32>), String> {
        // `Work::Decode` already ran `token` through the trunk (advancing the
        // KV position by 1). Keep `host.conversation` and `*host.seq_pos` in
        // lockstep with the device KV on EOS too (matching `ChatMlStream`) so
        // multi-turn prefix reuse and resident-to-lane `park` see the exact
        // resident token count.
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
            emit_dense_token_text(out, id, &tail);
            let _ = out.flush();
        }
        Ok((if length { "length" } else { "stop" }, Vec::new()))
    }
}

struct PlainEmit<'a> {
    eos: &'a [u32],
    host: Host<'a>,
    stream: PlainStream,
}

impl Emit for PlainEmit<'_> {
    fn commit_prompt(&mut self) {
        *self.host.seq_pos = self.host.prompt.len();
        self.host.conversation.extend_from_slice(self.host.prompt);
    }

    fn emit(&mut self, token: u32) -> Result<(Verdict, Vec<u32>), String> {
        self.stream.emit(self.eos, &mut self.host, token)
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
    }

    fn commit_turn(&mut self, _cache: &mut AsstTurnCache) {}
}

/// LLaMA wire protocol: identical to [`ChatMl`] (`EosFilter` +
/// `ThinkOutputRouter` + `asst_turn_cache`), but stamps `committed` events at
/// decode-relative positions (`0, 1, 2, ...`) to match legacy `ar.rs:6402`.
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

    fn commit_turn(&mut self, cache: &mut AsstTurnCache) {
        self.stream
            .commit_turn(self.spec, self.host.tokenizer, &self.streamed, cache);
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
    let Some(tokenizer) = m.tokenizer.as_ref() else {
        return false;
    };
    let q_tokens = tokenizer.encode(prompt);
    let mut started_in_think = matches!(assistant_prefix, AssistantPrefix::OpenThink);
    let cold_tokens = if let Some(template) = m.chat_template.as_ref() {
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
            Ok(rendered) => {
                started_in_think = hipfire_engine::emit::render_tail_opens_think(&rendered);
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
                    return true;
                }
                eprintln!("[daemon] jinja render failed ({e}) — falling back to Plain");
                ChatFrame {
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
        ChatFrame {
            tokenizer,
            system: system_prompt,
            user: "",
            assistant_prefix,
            raw: false,
        }
        .build_with_user_tokens(&q_tokens)
    };
    let prompt_tokens = if let Some(history) = messages_history {
        if let Some(template) = m.chat_template.as_ref() {
            let tokenizer = m.tokenizer.as_ref().unwrap();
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
            match crate::qwen::qwen_jinja_cached_history_tokens(
                &frame,
                &mut m.asst_turn_cache,
                &cold_tokens,
                history,
                tools,
                ToolTurnSplice::WholeBody,
                "llama-engine",
                Some(&m.conversation_tokens),
            ) {
                Ok(tokens) => tokens,
                Err(e) => {
                    if reasoning_effort.is_some() {
                        emit_active_attempt_error(
                            stdout,
                            Some(id),
                            &format!("llama-engine jinja build: {e}"),
                            "validation",
                            false,
                            false,
                        );
                        let _ = stdout.flush();
                        return true;
                    }
                    cold_tokens
                }
            }
        } else {
            let tokenizer = m.tokenizer.as_ref().unwrap();
            let model_path = m.model_path.clone();
            let cache_ref = &mut m.asst_turn_cache;
            hipfire_runtime::prompt_frame::build_cached_history(
                tokenizer,
                system_prompt,
                history,
                &q_tokens,
                assistant_prefix,
                crate::qwen::qwen_history_tool_render(&model_path),
                |msg| {
                    let stripped = crate::common::strip_think_for_fingerprint(&msg.content);
                    let normalized =
                        hipfire_runtime::tokenizer::maybe_normalize_prompt(&stripped).into_owned();
                    let fp = hipfire_engine::turn_cache::asst_turn_fingerprint(
                        &normalized,
                        &msg.tool_calls,
                    );
                    crate::common::lookup_echoed_asst_turn(cache_ref, fp, &normalized, msg)
                        .and_then(|turn| turn.content.as_ref().map(|c| c.token_ids.clone()))
                },
            )
        }
    } else {
        cold_tokens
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
    fn hash_dots_image_distinguishes_grid_and_patch_contents() {
        let a = hash_dots_image(2, 4, &[0.1, 0.2, 0.3, 0.4]);
        let b = hash_dots_image(2, 4, &[0.1, 0.2, 0.3, 0.4]);
        let c = hash_dots_image(4, 2, &[0.1, 0.2, 0.3, 0.4]);
        let d = hash_dots_image(2, 4, &[0.1, 0.2, 0.3, 0.5]);
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_ne!(a, d);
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
            decode_ms: 45.67,
            total_ms: 58.04,
        };
        let mut qwen_done = serde_json::json!({});
        PlainWire {
            eos: &[15],
            include_total_ms: true,
        }
        .stamp_done(&mut qwen_done, &metrics);
        assert_eq!(qwen_done["total_ms"], serde_json::json!(58.0));

        let mut dots_done = serde_json::json!({});
        PlainWire {
            eos: &[15],
            include_total_ms: false,
        }
        .stamp_done(&mut dots_done, &metrics);
        assert!(dots_done.get("total_ms").is_none());
    }
}
