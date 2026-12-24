// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! Cohere2-MoE / North-Mini-Code engine AR wire protocol and singleton entry.

use super::chatml::{Host, ProtocolEmit, WireProtocol};
use super::{DoneMetrics, Emit, Fallback, Verdict};
use crate::ar::GenerationRoute;
use crate::common::emit_committed_event;
use crate::dense::{emit_active_attempt_error, emit_cohere_token, emit_dense_token_text};
use hipfire_arch_cohere2moe::spec_emit::Cohere2MoeStream;
use hipfire_engine::terminal::check_abort;
use hipfire_loader::{AsstTurnCache, LoadedModel};
use hipfire_runtime::prompt_frame::{Message, ToolCall};
use hipfire_runtime::sampler::SamplerConfig;
use hipfire_runtime::spec::{ClientEvent, StopReason};
use serde_json::Value;
use std::io::Stdout;

/// Cohere2-MoE's agentic-marker wire protocol for singleton engine AR.
pub struct CohereWire<'a> {
    pub eos: u32,
    pub started_in_think: bool,
    pub max_tokens: usize,
    pub max_think_tokens: usize,
    pub tools: Option<&'a [Value]>,
}

impl WireProtocol for CohereWire<'_> {
    fn started_in_think(&self) -> bool {
        self.started_in_think
    }

    fn open<'a>(&'a self, host: Host<'a>) -> Box<dyn ProtocolEmit + 'a> {
        Box::new(CohereEmit {
            stream: Some(Cohere2MoeStream::new_engine(
                host.tokenizer,
                self.eos,
                self.max_tokens,
                self.max_think_tokens,
                self.tools,
            )),
            host,
            started_in_think: self.started_in_think,
            held_tool_calls: Vec::new(),
        })
    }

    fn stamp_done(&self, done: &mut Value, metrics: &DoneMetrics) {
        done["tok_s"] = done["decode_tok_s"].clone();
        done["total_ms"] = ((metrics.total_ms * 10.0).round() / 10.0).into();
    }
}

struct CohereEmit<'a> {
    stream: Option<Cohere2MoeStream>,
    host: Host<'a>,
    started_in_think: bool,
    held_tool_calls: Vec<ToolCall>,
}

impl CohereEmit<'_> {
    fn render_events(&mut self, events: Vec<ClientEvent>) {
        for event in events {
            match event {
                ClientEvent::Token(text) => {
                    emit_cohere_token(self.host.out, self.host.id, &text, false);
                }
                ClientEvent::Reasoning(text) => {
                    emit_cohere_token(self.host.out, self.host.id, &text, true);
                }
                ClientEvent::ToolCalls(calls) => self.held_tool_calls.extend(calls),
                ClientEvent::Committed { id, idx } => {
                    self.host.conversation.push(id);
                    *self.host.seq_pos += 1;
                    emit_committed_event(
                        self.host.out,
                        self.host.id,
                        id,
                        idx,
                        self.host.t0.elapsed().as_millis() as u64,
                    );
                }
            }
        }
    }
}

impl Emit for CohereEmit<'_> {
    fn commit_prompt(&mut self) {
        *self.host.seq_pos = self.host.prompt.len();
        self.host.conversation.extend_from_slice(self.host.prompt);
        if self.started_in_think {
            emit_dense_token_text(self.host.out, self.host.id, "<think>\n");
        }
    }

    fn emit(&mut self, token: u32) -> Result<(Verdict, Vec<u32>), String> {
        let stream = self.stream.as_mut().expect("Cohere stream finishes once");
        let outcome = stream.observe(self.host.tokenizer, token);
        let forced = stream.take_forced();
        self.render_events(outcome.events);
        let verdict = match outcome.stop {
            Some(StopReason::Eos) => Verdict::Eos,
            Some(_) => Verdict::Stop,
            None => Verdict::Continue,
        };
        Ok((verdict, forced))
    }

    fn history(&self) -> &[u32] {
        self.host.conversation
    }

    fn aborted(&self) -> bool {
        check_abort(self.host.id)
    }
}

impl ProtocolEmit for CohereEmit<'_> {
    fn finish(&mut self, length: bool) -> Result<(&'static str, Vec<ToolCall>), String> {
        let summary = self
            .stream
            .take()
            .expect("Cohere stream finishes once")
            .finish();
        self.render_events(summary.events);
        let reason = if !self.held_tool_calls.is_empty() {
            "tool_calls"
        } else if length {
            "length"
        } else {
            "stop"
        };
        Ok((reason, std::mem::take(&mut self.held_tool_calls)))
    }

    fn out(&mut self) -> &mut Stdout {
        self.host.out
    }

    fn clear_history(&mut self) {
        *self.host.seq_pos = 0;
        self.host.conversation.clear();
        self.held_tool_calls.clear();
    }

    fn commit_turn(&mut self, _cache: &mut AsstTurnCache) {}
}

/// Run Cohere2-MoE AR on the engine loop when enabled, or fall back to legacy.
#[allow(clippy::too_many_arguments)]
pub fn try_run_cohere_engine(
    m: &mut LoadedModel,
    gpu: &mut rdna_compute::Gpu,
    stdout: &mut Stdout,
    id: &str,
    prompt: &str,
    system_prompt: Option<&str>,
    tools: Option<&[Value]>,
    messages_history: Option<&[Message]>,
    max_think_tokens: usize,
    sampler: SamplerConfig,
    max_tokens: usize,
    request_seed: u32,
) -> bool {
    if !super::runs_on_engine(GenerationRoute::CohereAr) {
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
    let (prompt_tokens, started_in_think) = match super::plain::render_cohere_prompt(
        tokenizer,
        m.chat_template.as_deref(),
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
    let Some(eos) = m.cohere2moe().map(|bundle| bundle.eos_tok) else {
        return false;
    };
    let effective_max_tokens = max_tokens.min(
        m.max_seq
            .saturating_sub(prompt_tokens.len().saturating_add(1)),
    );
    let protocol = CohereWire {
        eos,
        started_in_think,
        max_tokens: effective_max_tokens,
        max_think_tokens,
        tools,
    };
    let request = super::run::Request {
        sampler,
        max_tokens,
        seed: request_seed,
        opened: false,
        context_fit: true,
        spec: None,
        generated_only_penalties: false,
    };
    match super::run::run(
        m,
        gpu,
        stdout,
        id,
        GenerationRoute::CohereAr,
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
