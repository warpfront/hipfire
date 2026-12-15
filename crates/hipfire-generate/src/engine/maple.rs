// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! The Maple-Preview wire protocol of the engine loop: `generate_maple`'s
//! incremental UTF-8 token text, think-cap router, EOS stop and tool-call
//! terminal on the legacy contract.

use super::chatml::{Host, ProtocolEmit, WireProtocol};
use super::{DoneMetrics, Emit, Verdict};
use crate::dense::MapleTokenText;
use hipfire_engine::terminal::check_abort;
use hipfire_loader::AsstTurnCache;
use hipfire_runtime::prompt_frame::ToolCall;
use std::io::{Stdout, Write};

/// Maple-Preview as `generate_maple` speaks it, for one request.
pub struct MapleWire {
    /// The rendered prompt left the model inside an open `<think>` span.
    pub started_in_think: bool,
    pub max_think_tokens: usize,
    /// Ids that end the turn uncommitted (`ArchModel::eos_ids`).
    pub eos: Vec<u32>,
}

impl WireProtocol for MapleWire {
    fn started_in_think(&self) -> bool {
        self.started_in_think
    }

    fn open<'a>(&'a self, host: Host<'a>) -> Box<dyn ProtocolEmit + 'a> {
        Box::new(MapleEmit {
            stream: MapleStream::new(self),
            spec: self,
            host,
        })
    }

    /// The legacy terminal's fields: the wall time, and no `cached_tokens`
    /// (every turn starts cold).
    fn stamp_done(&self, done: &mut serde_json::Value, metrics: &DoneMetrics) {
        done["total_ms"] = ((metrics.total_ms * 10.0).round() / 10.0).into();
        if let Some(done) = done.as_object_mut() {
            done.remove("cached_tokens");
        }
    }
}

/// One request's Maple stream state, apart from the host state it commits
/// into.
pub struct MapleStream {
    text: MapleTokenText,
    /// Decoded bytes of the committed tokens (the tool-call scan reads them).
    bytes: Vec<u8>,
    generated: usize,
}

impl MapleStream {
    pub fn new(spec: &MapleWire) -> Self {
        Self {
            text: MapleTokenText::new(spec.started_in_think, spec.max_think_tokens),
            bytes: Vec::new(),
            generated: 0,
        }
    }

    /// An EOS id ends the turn uncommitted; any other token is committed and
    /// its text emitted as on the legacy loop (`MapleTokenText`). A spent
    /// think cap emits a `</think>` text the model does not run.
    pub fn emit(
        &mut self,
        spec: &MapleWire,
        host: &mut Host<'_>,
        token: u32,
    ) -> Result<(Verdict, Vec<u32>), String> {
        if spec.eos.contains(&token) {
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
        host.conversation.push(token);
        *host.seq_pos += 1;
        let start = self.bytes.len();
        host.tokenizer
            .decode_token_bytes_into(token, &mut self.bytes);
        self.text.push(host.out, host.id, &self.bytes[start..]);
        Ok((Verdict::Continue, Vec::new()))
    }

    /// Flush a held partial code point; a turn that stopped on EOS releases
    /// the `<tool_call>` calls of its text, a length cut releases none.
    pub fn finish(
        &mut self,
        out: &mut Stdout,
        id: &str,
        length: bool,
    ) -> Result<(&'static str, Vec<ToolCall>), String> {
        self.text.flush(out, id);
        let calls = if length {
            Vec::new()
        } else {
            hipfire_runtime::emit_text::extract_tool_calls_from_text(&String::from_utf8_lossy(
                &self.bytes,
            ))
        };
        let reason = if length {
            "length"
        } else if calls.is_empty() {
            "stop"
        } else {
            "tool_calls"
        };
        // The legacy contract reads the calls from this event, before the
        // committed terminal.
        hipfire_engine::emit::emit_tool_calls_event(out, id, &calls);
        let _ = out.flush();
        Ok((reason, calls))
    }
}

struct MapleEmit<'a> {
    spec: &'a MapleWire,
    host: Host<'a>,
    stream: MapleStream,
}

impl Emit for MapleEmit<'_> {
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

impl ProtocolEmit for MapleEmit<'_> {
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

    /// Every Maple turn starts cold: no assistant-turn cache.
    fn commit_turn(&mut self, _cache: &mut AsstTurnCache) {}
}

/// A batched request's prompt ids and `started_in_think`, rendered as the
/// singleton renders them (`generate_maple`): tool-free text chat (lane
/// admission excludes tools).
pub fn render_request(
    m: &hipfire_loader::LoadedModel,
    req: &hipfire_engine::scheduler::BatchPendingRequest,
) -> Result<(Vec<u32>, bool), (String, &'static str)> {
    if req.max_tokens == 0 {
        return Err(("max_tokens must be > 0".to_string(), "validation"));
    }
    let tokenizer = m
        .tokenizer
        .as_ref()
        .ok_or_else(|| ("tokenizer not loaded".to_string(), "validation"))?;
    let msg = &req.original_msg;
    let prompt = hipfire_runtime::tokenizer::maybe_normalize_prompt(
        msg.get("prompt")
            .and_then(|v| v.as_str())
            .unwrap_or("Hello"),
    );
    let history = hipfire_engine::prompt::parse_generate_messages(msg)
        .map_err(|e| (format!("invalid messages field: {e}"), "validation"))?;
    crate::dense::maple_prompt_ids(
        tokenizer,
        m.chat_template.as_deref(),
        &prompt,
        msg.get("system").and_then(|v| v.as_str()),
        history.as_deref(),
        None,
        super::gemma::enable_thinking(req),
        req.assistant_prefix,
    )
    .map_err(|message| (message, "validation"))
}

/// The wire of a batched Maple request: no tools (lane admission excludes
/// them), the load's stop set.
pub fn lane_wire(
    m: &hipfire_loader::LoadedModel,
    req: &hipfire_engine::scheduler::BatchPendingRequest,
    started_in_think: bool,
) -> MapleWire {
    MapleWire {
        started_in_think,
        max_think_tokens: req.max_think_tokens,
        eos: m
            .state
            .as_deref()
            .map_or_else(Vec::new, |state| state.eos_ids()),
    }
}
