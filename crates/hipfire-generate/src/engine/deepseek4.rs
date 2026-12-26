// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! DeepSeek V4's DSML prompt and stream on the engine route.

use super::chatml::Host;
use super::Verdict;
use hipfire_arch_deepseek4::dsml::{StreamEvent, StreamParser};
use hipfire_engine::scheduler::BatchPendingRequest;
use hipfire_engine::turn_cache::apply_turn_cache_action;
use hipfire_loader::{AsstTurnCache, LoadedModel};
use hipfire_runtime::prompt_frame::{CachedAssistantTurn, ThinkMode, ToolCall};
use hipfire_runtime::tokenizer::TokenTextStream;
use std::io::{Stdout, Write};

pub(super) fn eos(model: &LoadedModel) -> Option<u32> {
    model
        .deepseek4()
        .map(|bundle| bundle.eos_tok)
        .or_else(|| model.ep_lanes.as_ref().map(|_| model.deepseek4_eos_tok))
}

/// Render the singleton DSML prompt from the assigned request and its cache.
pub fn render_request(
    model: &mut LoadedModel,
    req: &BatchPendingRequest,
) -> Result<(Vec<u32>, bool), (String, &'static str)> {
    if req.max_tokens == 0 {
        return Err(("max_tokens must be > 0".to_string(), "validation"));
    }
    let tokenizer = model
        .tokenizer
        .as_ref()
        .ok_or_else(|| ("tokenizer missing".to_string(), "internal"))?;
    let eos_tok = eos(model).ok_or_else(|| {
        (
            "DeepSeek4 bundle missing on engine route".to_string(),
            "internal",
        )
    })?;
    let messages = hipfire_engine::prompt::parse_generate_messages(&req.original_msg)
        .map_err(|error| (format!("invalid messages field: {error}"), "validation"))?;
    let think_mode = req
        .original_msg
        .get("reasoning_effort")
        .or_else(|| req.original_msg.get("thinking_mode"))
        .and_then(|value| value.as_str())
        .map(ThinkMode::from_str)
        .unwrap_or(ThinkMode::NonThink);
    let prompt = hipfire_runtime::tokenizer::maybe_normalize_prompt(&req.prompt);
    let prompt = crate::common::build_deepseek4_dsml_prompt(
        tokenizer,
        req.system.as_deref(),
        None,
        messages.as_deref(),
        &prompt,
        think_mode,
        eos_tok,
        &mut model.asst_turn_cache,
    );
    Ok((prompt, think_mode != ThinkMode::NonThink))
}

/// One request's DSML parser, text decoder and commit-only cache data.
pub struct Deepseek4Stream {
    eos_tok: u32,
    parser: StreamParser,
    text: TokenTextStream,
    visible: String,
    tool_calls: Vec<ToolCall>,
    malformed: Option<String>,
    terminal: Option<crate::common::Ds4ArEpRouteTerminal>,
}

impl Deepseek4Stream {
    pub fn new(started_in_think: bool, eos_tok: u32) -> Self {
        let parser = if started_in_think {
            StreamParser::new_in_think()
        } else {
            StreamParser::new()
        };
        Self {
            eos_tok,
            parser,
            text: TokenTextStream::new(),
            visible: String::new(),
            tool_calls: Vec::new(),
            malformed: None,
            terminal: None,
        }
    }

    /// EOS is terminal and is never committed, counted or forwarded.
    pub fn emit(
        &mut self,
        host: &mut Host<'_>,
        streamed: &mut Vec<u32>,
        token: u32,
    ) -> Result<(Verdict, Vec<u32>), String> {
        if token == self.eos_tok {
            return Ok((Verdict::Eos, Vec::new()));
        }
        if self.terminal.is_some() {
            return Err("emit after finish".into());
        }
        let fragment = self.text.push(host.tokenizer, token);
        self.feed(host.out, host.id, &fragment);
        crate::common::emit_committed_event(
            host.out,
            host.id,
            token,
            streamed.len(),
            host.t0.elapsed().as_millis() as u64,
        );
        let _ = host.out.flush();
        host.conversation.push(token);
        *host.seq_pos += 1;
        streamed.push(token);
        Ok((Verdict::Continue, Vec::new()))
    }

    /// Flush text fragments and classify a safe or malformed turn.
    pub fn finish(
        &mut self,
        out: &mut Stdout,
        id: &str,
        length: bool,
    ) -> Result<(&'static str, Vec<ToolCall>), String> {
        if self.terminal.is_some() {
            return Err("one finish per request".into());
        }
        let remainder = self.text.flush();
        self.feed(out, id, &remainder);
        for event in std::mem::replace(&mut self.parser, StreamParser::new()).finish() {
            self.emit_event(out, id, event);
        }
        let _ = out.flush();
        let terminal = crate::common::ds4_ar_ep_finish_route(
            self.malformed.take(),
            std::mem::take(&mut self.tool_calls),
            length,
        );
        let result = match &terminal {
            crate::common::Ds4ArEpRouteTerminal::Malformed(action) => Err(action.message.clone()),
            crate::common::Ds4ArEpRouteTerminal::Safe {
                finish_reason,
                wire_tool_calls,
                ..
            } => Ok((*finish_reason, wire_tool_calls.clone())),
        };
        self.terminal = Some(terminal);
        result
    }

    pub fn malformed_action(&self) -> Option<&crate::common::Ds4MalformedTerminalAction> {
        match self.terminal.as_ref()? {
            crate::common::Ds4ArEpRouteTerminal::Malformed(action) => Some(action),
            crate::common::Ds4ArEpRouteTerminal::Safe { .. } => None,
        }
    }

    /// Store the exact emitted token ids only after the client commits.
    pub fn commit_turn(&self, streamed: &[u32], cache: &mut AsstTurnCache) {
        let Some(terminal) = self.terminal.as_ref() else {
            return;
        };
        let action = crate::common::ds4_ar_ep_cache_action(terminal, &self.visible);
        let _ = apply_turn_cache_action(
            |fingerprint, token_ids| {
                cache.insert(
                    fingerprint,
                    CachedAssistantTurn {
                        reasoning: None,
                        tools: Vec::new(),
                        content: Some(hipfire_runtime::prompt_frame::CachedAssistantBody {
                            token_ids,
                            text: String::new(),
                        }),
                    },
                );
            },
            &action,
            streamed.to_vec(),
        );
    }

    fn feed(&mut self, out: &mut Stdout, id: &str, text: &str) {
        for event in self.parser.feed(text) {
            self.emit_event(out, id, event);
        }
    }

    fn emit_event(&mut self, out: &mut Stdout, id: &str, event: StreamEvent) {
        crate::common::ds4_absorb_stream_event(
            &event,
            &mut self.visible,
            &mut self.tool_calls,
            &mut self.malformed,
        );
        crate::common::emit_stream_event(out, id, event);
    }
}
