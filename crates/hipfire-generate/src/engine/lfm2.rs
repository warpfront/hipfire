// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! LFM2.5 dense and MoE wire protocol, prompt rendering and engine-loop entry
//! (`GenerationRoute::LfmAr`, arch_id 11).
//!
//! Preserves the wire contract of `crate::dense::generate_lfm2moe`:
//! - Jinja prompt rendering (`enable_thinking: max_think_tokens != 1`), with
//!   Plain fallback only when no template is loaded or rendering fails.
//! - Display-only `<think>` opener when the rendered prompt primed thinking.
//! - Multi-EOS stop IDs (`<|im_end|>`, `</s>`, `<|endoftext|>`) plus the
//!   string-level backstop for non-special marker encodings.
//! - `<|tool_call_start|> ... <|tool_call_end|>` suppression, body parsing via
//!   `parse_lfm_tool_call_body`, structured `tool_calls` event, and raw-text
//!   fallback for unclosed spans.
//! - Stop-sequence matching (`StopMatcher`) on visible text outside tool spans.

use super::chatml::{Host, ProtocolEmit, WireProtocol};
use super::{DoneMetrics, Emit, Fallback, Verdict};
use crate::ar::GenerationRoute;
use crate::dense::{emit_active_attempt_error, emit_dense_token_text};
use hipfire_engine::emit::emit_tool_calls_event;
use hipfire_engine::terminal::check_abort;
use hipfire_loader::{AsstTurnCache, LoadedModel};
use hipfire_runtime::prompt_frame::{ChatFrame, JinjaChatFrame, Message, Role, ToolCall};
use hipfire_runtime::sampler::SamplerConfig;
use hipfire_runtime::stop_sequence::StopMatcher;
use hipfire_runtime::tokenizer::TokenTextStream;
use std::io::{Stdout, Write};

const TOOL_CALL_START: &str = "<|tool_call_start|>";
const TOOL_CALL_END: &str = "<|tool_call_end|>";

/// Render LFM2's prompt tokens identically to legacy `generate_lfm2moe`.
/// Returns `(prompt_ids, primed_think)`.
pub fn render_lfm2_prompt(
    m: &LoadedModel,
    prompt: &str,
    system_prompt: Option<&str>,
    tools: Option<&[serde_json::Value]>,
    messages_history: Option<&[Message]>,
    max_think_tokens: usize,
) -> Result<(Vec<u32>, bool), String> {
    let tokenizer = m.tokenizer.as_ref().ok_or("tokenizer not loaded")?;
    let mut primed_think = false;
    let ids = if let Some(template) = m.chat_template.as_ref() {
        let frame = JinjaChatFrame {
            tokenizer,
            template,
            system: system_prompt,
            user: prompt,
            enable_thinking: max_think_tokens != 1,
            bos_token: None,
            reasoning_strength: None,
            reasoning_effort: None,
        };
        let render_result = if tools.is_some() || messages_history.is_some() {
            let synthesized: Vec<Message>;
            let messages_slice: &[Message] = match messages_history {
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
            frame.render_messages(messages_slice, tools, None)
        } else {
            frame.render()
        };
        match render_result {
            Ok(rendered) => {
                primed_think = hipfire_engine::emit::render_tail_opens_think(&rendered);
                tokenizer.encode(&rendered)
            }
            Err(e) => {
                eprintln!(
                    "[daemon] jinja render failed in lfm2moe path ({e}) — falling back to Plain"
                );
                ChatFrame {
                    tokenizer,
                    system: system_prompt,
                    user: prompt,
                    assistant_prefix: hipfire_runtime::prompt_frame::AssistantPrefix::Plain,
                    raw: false,
                }
                .build()
            }
        }
    } else {
        ChatFrame {
            tokenizer,
            system: system_prompt,
            user: prompt,
            assistant_prefix: hipfire_runtime::prompt_frame::AssistantPrefix::Plain,
            raw: false,
        }
        .build()
    };
    Ok((ids, primed_think))
}

/// Render a batched LFM2 request as the singleton route does.
pub fn render_lfm2_request(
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
    render_lfm2_prompt(
        m,
        &prompt,
        msg.get("system").and_then(|v| v.as_str()),
        tools,
        history.as_deref(),
        req.max_think_tokens,
    )
    .map_err(|error| (error, "validation"))
}

/// LFM2 AR wire protocol (singleton and engine lanes).
pub struct Lfm2Wire<'a> {
    pub eos: &'a [u32],
    pub stop: &'a [String],
    pub started_in_think: bool,
    pub tool_open_tok: Option<u32>,
    pub tool_close_tok: Option<u32>,
}

impl WireProtocol for Lfm2Wire<'_> {
    fn open<'a>(&'a self, host: Host<'a>) -> Box<dyn ProtocolEmit + 'a> {
        Box::new(Lfm2Emit {
            eos: self.eos,
            host,
            stream: Lfm2Stream::new(
                self.started_in_think,
                self.stop,
                self.tool_open_tok,
                self.tool_close_tok,
            ),
        })
    }

    fn started_in_think(&self) -> bool {
        // Legacy `generate_lfm2moe` passes `false` to `emit_generation_start`
        // and re-emits `"<think>"` display-only after prefill.
        false
    }

    fn stamp_done(&self, done: &mut serde_json::Value, metrics: &DoneMetrics) {
        done["tok_s"] = done["decode_tok_s"].clone();
        done["total_ms"] = ((metrics.total_ms * 10.0).round() / 10.0).into();
    }
}

/// Per-request LFM2 stream state: `<think>` opener, multi-EOS + string guard,
/// `<|tool_call_start|>...<|tool_call_end|>` parsing, and `StopMatcher`.
pub struct Lfm2Stream {
    text: TokenTextStream,
    stop_matcher: StopMatcher,
    generated: usize,
    think_opener: bool,
    tool_open_tok: Option<u32>,
    tool_close_tok: Option<u32>,
    in_tool_span: bool,
    tool_span_stream: TokenTextStream,
    tool_span_text: String,
    tool_body_stream: TokenTextStream,
    tool_body_text: String,
    tool_calls: Vec<ToolCall>,
}

impl Lfm2Stream {
    pub fn new(
        started_in_think: bool,
        stop: &[String],
        tool_open_tok: Option<u32>,
        tool_close_tok: Option<u32>,
    ) -> Self {
        Self {
            text: TokenTextStream::new(),
            stop_matcher: StopMatcher::new(stop),
            generated: 0,
            think_opener: started_in_think,
            tool_open_tok,
            tool_close_tok,
            in_tool_span: false,
            tool_span_stream: TokenTextStream::new(),
            tool_span_text: String::new(),
            tool_body_stream: TokenTextStream::new(),
            tool_body_text: String::new(),
            tool_calls: Vec::new(),
        }
    }

    pub(crate) fn commit_prompt(&mut self, host: &mut Host<'_>) {
        *host.seq_pos = host.prompt.len();
        host.conversation.extend_from_slice(host.prompt);
        self.emit_think_opener(host);
    }

    pub(crate) fn emit_think_opener(&mut self, host: &mut Host<'_>) {
        if std::mem::take(&mut self.think_opener) {
            emit_dense_token_text(host.out, host.id, "<think>");
        }
    }

    pub fn emit(
        &mut self,
        eos: &[u32],
        host: &mut Host<'_>,
        token: u32,
    ) -> Result<(Verdict, Vec<u32>), String> {
        // Push before checking EOS so `host.conversation` matches the KV/conv
        // state produced by the engine decode epoch (enabling live reuse).
        host.conversation.push(token);
        *host.seq_pos += 1;
        if eos.contains(&token) {
            return Ok((Verdict::Eos, Vec::new()));
        }
        if matches!(
            host.tokenizer.decode(&[token]).trim(),
            "<|endoftext|>" | "</s>" | "<|im_end|>"
        ) {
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

        if self.tool_open_tok.is_some_and(|t| token == t) && !self.in_tool_span {
            self.in_tool_span = true;
            self.tool_span_stream = TokenTextStream::new();
            self.tool_span_text.clear();
            self.tool_body_stream = TokenTextStream::new();
            self.tool_body_text.clear();
            let piece = self.tool_span_stream.push(host.tokenizer, token);
            self.tool_span_text.push_str(&piece);
            return Ok((Verdict::Continue, Vec::new()));
        }
        if self.in_tool_span {
            let span_piece = self.tool_span_stream.push(host.tokenizer, token);
            self.tool_span_text.push_str(&span_piece);
            if self.tool_close_tok.is_some_and(|t| token == t) {
                self.in_tool_span = false;
                let tail = self.tool_body_stream.flush();
                self.tool_body_text.push_str(&tail);
                self.tool_calls
                    .extend(hipfire_runtime::emit_text::parse_lfm_tool_call_body(
                        &self.tool_body_text,
                    ));
            } else {
                let body_piece = self.tool_body_stream.push(host.tokenizer, token);
                self.tool_body_text.push_str(&body_piece);
            }
            return Ok((Verdict::Continue, Vec::new()));
        }

        let piece = self.text.push(host.tokenizer, token);
        let visible = self.stop_matcher.push(&piece);
        if !visible.is_empty() {
            emit_dense_token_text(host.out, host.id, visible.as_ref());
            let _ = host.out.flush();
        }
        if self.stop_matcher.matched() {
            return Ok((Verdict::Stop, Vec::new()));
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
        let visible = self.stop_matcher.push(&tail);
        if !visible.is_empty() {
            emit_dense_token_text(out, id, visible.as_ref());
        }
        if !self.stop_matcher.matched() {
            let held = self.stop_matcher.finish();
            if !held.is_empty() {
                emit_dense_token_text(out, id, &held);
            }
        }
        if self.in_tool_span {
            let span_tail = self.tool_span_stream.flush();
            self.tool_span_text.push_str(&span_tail);
            if !self.tool_span_text.is_empty() {
                emit_dense_token_text(out, id, &self.tool_span_text);
            }
        }
        let tool_calls = std::mem::take(&mut self.tool_calls);
        let finish_reason = if length {
            "length"
        } else if !tool_calls.is_empty() {
            "tool_calls"
        } else {
            "stop"
        };
        emit_tool_calls_event(out, id, &tool_calls);
        let _ = out.flush();
        Ok((finish_reason, tool_calls))
    }
}

struct Lfm2Emit<'a> {
    eos: &'a [u32],
    host: Host<'a>,
    stream: Lfm2Stream,
}

impl Emit for Lfm2Emit<'_> {
    fn commit_prompt(&mut self) {
        self.stream.commit_prompt(&mut self.host);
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

impl ProtocolEmit for Lfm2Emit<'_> {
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

/// Run LFM2 AR (arch_id 11) on the engine loop when enabled, or decline to legacy.
#[allow(clippy::too_many_arguments)]
pub fn try_run_lfm2_engine(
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
    stop: &[String],
) -> bool {
    if !super::runs_on_engine(GenerationRoute::LfmAr) {
        return false;
    }
    let (prompt_tokens, started_in_think) = match render_lfm2_prompt(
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
    let (tool_open_tok, tool_close_tok) = m.tokenizer.as_ref().map_or((None, None), |tok| {
        (
            tok.special_token_id(TOOL_CALL_START),
            tok.special_token_id(TOOL_CALL_END),
        )
    });
    let protocol = Lfm2Wire {
        eos: &eos,
        stop,
        started_in_think,
        tool_open_tok,
        tool_close_tok,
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
        GenerationRoute::LfmAr,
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
    use hipfire_runtime::tokenizer::Tokenizer;
    use serde_json::json;
    use std::time::Instant;

    fn test_tokenizer() -> Tokenizer {
        let tok = json!({
            "model": {
                "type": "BPE",
                "vocab": {
                    "<unk>": 0,
                    "hello": 1,
                    " world": 2,
                    "STOP": 3,
                    "[get_weather(city=\"Paris\")]": 4,
                    "</s>": 5
                },
                "merges": []
            },
            "added_tokens": [
                {"id": 10, "content": "<|im_end|>", "special": true},
                {"id": 11, "content": "<|endoftext|>", "special": true},
                {"id": 12, "content": "<|tool_call_start|>", "special": true},
                {"id": 13, "content": "<|tool_call_end|>", "special": true}
            ]
        });
        let meta = json!({
            "architecture": "lfm2_moe",
            "tokenizer": tok.to_string(),
            "generation_config": {"eos_token_id": 10},
            "tokenizer_config": {}
        });
        Tokenizer::from_hfq_metadata(&meta.to_string()).expect("tokenizer")
    }

    #[test]
    fn stream_stops_on_eos_id_string_backstop_and_stop_sequence() {
        let tok = test_tokenizer();
        let eos = [10u32, 11];
        let mut out = std::io::stdout();
        let mut conv = Vec::new();
        let mut seq_pos = 0;
        let prompt = [1u32];
        let mut host = Host {
            id: "t1",
            out: &mut out,
            conversation: &mut conv,
            seq_pos: &mut seq_pos,
            tokenizer: &tok,
            prompt: &prompt,
            t0: Instant::now(),
        };

        // EOS id stops and still records token in conversation for live state alignment.
        let mut s = Lfm2Stream::new(false, &[], Some(12), Some(13));
        s.commit_prompt(&mut host);
        assert_eq!(s.emit(&eos, &mut host, 10).unwrap().0, Verdict::Eos);
        assert_eq!(*host.seq_pos, 2);

        // Non-special string backstop (`</s>`, id 5 not in `eos`).
        assert_eq!(s.emit(&eos, &mut host, 5).unwrap().0, Verdict::Eos);

        // Stop sequence triggers Verdict::Stop.
        let stops = vec!["STOP".to_string()];
        let mut s2 = Lfm2Stream::new(false, &stops, Some(12), Some(13));
        assert_eq!(s2.emit(&eos, &mut host, 1).unwrap().0, Verdict::Continue);
        assert_eq!(s2.emit(&eos, &mut host, 3).unwrap().0, Verdict::Stop);
    }

    #[test]
    fn stream_parses_closed_tool_call_and_preserves_unclosed() {
        let tok = test_tokenizer();
        let eos = [10u32];
        let mut out = std::io::stdout();
        let mut conv = Vec::new();
        let mut seq_pos = 0;
        let prompt = [1u32];
        let mut host = Host {
            id: "t2",
            out: &mut out,
            conversation: &mut conv,
            seq_pos: &mut seq_pos,
            tokenizer: &tok,
            prompt: &prompt,
            t0: Instant::now(),
        };

        // Closed tool span parses into tool_calls with finish_reason="tool_calls".
        let mut s = Lfm2Stream::new(false, &[], Some(12), Some(13));
        assert_eq!(s.emit(&eos, &mut host, 12).unwrap().0, Verdict::Continue);
        assert_eq!(s.emit(&eos, &mut host, 4).unwrap().0, Verdict::Continue);
        assert_eq!(s.emit(&eos, &mut host, 13).unwrap().0, Verdict::Continue);
        let (reason, calls) = s.finish(host.out, host.id, false).unwrap();
        assert_eq!(reason, "tool_calls");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");

        // Unclosed tool span produces zero tool calls and stops normally.
        let mut s2 = Lfm2Stream::new(false, &[], Some(12), Some(13));
        assert_eq!(s2.emit(&eos, &mut host, 12).unwrap().0, Verdict::Continue);
        assert_eq!(s2.emit(&eos, &mut host, 4).unwrap().0, Verdict::Continue);
        let (reason2, calls2) = s2.finish(host.out, host.id, true).unwrap();
        assert_eq!(reason2, "length");
        assert!(calls2.is_empty());
    }
}
