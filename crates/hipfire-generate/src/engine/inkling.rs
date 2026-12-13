// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! The Inkling-2-Mini wire protocol of the engine loop: the legacy route's
//! EOS stop, message-frame router and tool-call terminal
//! (`generate_inkling`) unchanged.

use super::chatml::{Host, ProtocolEmit, WireProtocol};
use super::{DoneMetrics, Emit, Verdict};
use crate::dense::{inkling_terminal, inkling_tool_names};
use hipfire_engine::terminal::check_abort;
use hipfire_loader::AsstTurnCache;
use hipfire_runtime::emit_text::{MessageFrameMarkers, MessageFrameRouter, ThinkRouteEvent};
use hipfire_runtime::prompt_frame::ToolCall;
use std::io::Stdout;

/// Inkling-2-Mini as `generate_inkling` speaks it, for one request.
pub struct InklingWire<'a> {
    pub markers: MessageFrameMarkers,
    /// The request's tool declarations (`None` or empty: no tool protocol).
    pub tools: Option<&'a [serde_json::Value]>,
    /// The sampling-end token: it ends the turn uncommitted.
    pub eos: u32,
}

impl WireProtocol for InklingWire<'_> {
    fn started_in_think(&self) -> bool {
        false
    }

    fn open<'a>(&'a self, host: Host<'a>) -> Box<dyn ProtocolEmit + 'a> {
        Box::new(InklingEmit {
            stream: InklingStream::new(self),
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

/// One request's Inkling-2 stream state, apart from the host state it commits
/// into.
pub struct InklingStream {
    frames: MessageFrameRouter,
    events: Vec<ThinkRouteEvent>,
}

impl InklingStream {
    pub fn new(spec: &InklingWire<'_>) -> Self {
        let frames = match spec.tools.filter(|t| !t.is_empty()) {
            Some(t) => MessageFrameRouter::with_tools(spec.markers.clone(), inkling_tool_names(t)),
            None => MessageFrameRouter::new(spec.markers.clone()),
        };
        Self {
            frames,
            events: Vec::new(),
        }
    }

    /// The EOS id ends the turn uncommitted; any other token is committed and
    /// routed to the wire.
    pub fn emit(
        &mut self,
        spec: &InklingWire<'_>,
        host: &mut Host<'_>,
        token: u32,
    ) -> Result<(Verdict, Vec<u32>), String> {
        if token == spec.eos {
            return Ok((Verdict::Eos, Vec::new()));
        }
        crate::common::emit_committed_event(
            host.out,
            host.id,
            token,
            // Legacy stamps the decode index, not the conversation position.
            host.conversation.len().saturating_sub(host.prompt.len()),
            host.t0.elapsed().as_millis() as u64,
        );
        self.frames
            .push_token(host.tokenizer, token, &mut self.events);
        hipfire_engine::emit::emit_channel_events(host.out, host.id, &mut self.events);
        host.conversation.push(token);
        *host.seq_pos += 1;
        Ok((Verdict::Continue, Vec::new()))
    }

    /// Flush the router; a tool-protocol violation fails the turn, a length
    /// cut releases no call.
    pub fn finish(
        &mut self,
        out: &mut Stdout,
        id: &str,
        length: bool,
    ) -> Result<(&'static str, Vec<ToolCall>), String> {
        self.frames.finish_into(&mut self.events);
        hipfire_engine::emit::emit_channel_events(out, id, &mut self.events);
        let (reason, calls) = inkling_terminal(!length, &self.frames)
            .map_err(|reason| format!("malformed Inkling-2-Mini tool call: {reason}"))?;
        hipfire_engine::emit::emit_tool_calls_event(out, id, &calls);
        Ok((reason, calls))
    }
}

struct InklingEmit<'a> {
    spec: &'a InklingWire<'a>,
    host: Host<'a>,
    stream: InklingStream,
}

impl Emit for InklingEmit<'_> {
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

impl ProtocolEmit for InklingEmit<'_> {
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

    /// The Inkling-2 route keeps no assistant-turn cache.
    fn commit_turn(&mut self, _cache: &mut AsstTurnCache) {}
}

/// A batched request's prompt ids, rendered as the singleton renders them
/// (`generate_inkling`): tool-free text chat (lane admission excludes tools).
pub fn render_request(
    m: &hipfire_loader::LoadedModel,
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
    let raw_effort = msg
        .get("reasoning_effort")
        .or_else(|| msg.get("thinking_mode"))
        .and_then(|v| v.as_str());
    let (enable_thinking, effort) = hipfire_engine::prompt::qwen_jinja_reasoning(
        msg.get("thinking_enabled").and_then(|v| v.as_bool()),
        raw_effort,
        req.max_think_tokens,
    );
    let effort = hipfire_engine::prompt::message_frames_effort(enable_thinking, effort.as_deref());
    crate::dense::inkling_prompt_ids(
        m,
        &prompt,
        msg.get("system").and_then(|v| v.as_str()),
        effort,
        None,
        history.as_deref(),
    )
    .map_err(|message| (message, "validation"))
}

/// The wire of a batched Inkling-2 request: no tools (lane admission
/// excludes them), the load's frame markers and EOS.
pub fn lane_wire(m: &hipfire_loader::LoadedModel) -> Result<InklingWire<'static>, String> {
    let tokenizer = m.tokenizer.as_ref().ok_or("tokenizer not loaded")?;
    let markers = MessageFrameMarkers::from_tokenizer(tokenizer)
        .ok_or("inkling2 tokenizer lacks the message-frame protocol tokens")?;
    let eos = m
        .inkling2()
        .map(|b| b.eos_tok)
        .ok_or("inkling2 state missing")?;
    Ok(InklingWire {
        markers,
        tools: None,
        eos,
    })
}
