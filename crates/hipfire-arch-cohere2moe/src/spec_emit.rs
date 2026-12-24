// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Cohere2-MoE / North-Mini-Code per-token spec-decode emission (`SpecEmit`).
//!
//! Ports the agentic-marker state machine from the daemon's bespoke
//! `generate_cohere2moe` AR loop into the arch-generic `SpecEmit` seam so the
//! model-free n-gram spec loop can drive North without leaking markers. North
//! emits six structural markers (`<|START/END_THINKING|>`, `<|START/END_TEXT|>`,
//! `<|START/END_ACTION|>`): the markers themselves are never surfaced; thinking
//! content routes to the reasoning channel, text content to the visible answer,
//! and an `<|START_ACTION|>…<|END_ACTION|>` body parses into `tool_calls`.
//!
//! Two generation-side recoveries that a pure emitter cannot express on its own
//! ride the [`SpecEmit::take_forced`] hook (the loop force-injects the returned
//! tokens, advancing the target over them):
//! - **empty-turn guard**: when the model ends a turn (EOS) with no visible
//!   output, suppress the EOS and force `<|START_TEXT|>` (closing thinking first
//!   if still open) so it answers instead of returning reasoning-only.
//! - **think-budget force-close**: when thinking out-runs its token reserve,
//!   force `<|END_THINKING|><|START_TEXT|>` so the answer fits before the cap.
//! Both are bounded by
//! `MAX_EOS_SUPPRESS` / a one-shot `think_force_closed`, so forcing terminates.

use hipfire_runtime::prompt_frame::ToolCall;
use hipfire_runtime::spec::{
    ClientEvent, EmitOutcome, FinishSummary, SpecEmit, SpecEmitCtx, StopReason,
};
use hipfire_runtime::tokenizer::{TokenTextStream, Tokenizer};

const MAX_EOS_SUPPRESS: usize = 3;

#[derive(PartialEq, Clone, Copy)]
enum Sec {
    Pre,
    Think,
    Text,
    Action,
}

/// Check the token's own bytes: a stream fragment can start with the
/// completion of a preceding split character and hide a structural marker.
fn is_bracketed_marker_token(tokenizer: &Tokenizer, token: u32) -> bool {
    let bytes = tokenizer.decode_bytes(&[token]);
    let Ok(s) = std::str::from_utf8(&bytes) else {
        return false;
    };
    s.len() > 4
        && s.starts_with("<|")
        && s.ends_with("|>")
        && s[2..s.len() - 2]
            .chars()
            .all(|c| c.is_ascii_uppercase() || c == '_')
}

/// Cohere2-MoE's marker and tool-call stream state, shared by engine AR and
/// speculative emission.
pub struct Cohere2MoeStream {
    eos: u32,
    mk_think0: u32,
    mk_think1: u32,
    mk_text0: u32,
    mk_text1: u32,
    mk_act0: u32,
    mk_act1: u32,
    sec: Sec,
    action_buf: String,
    vis_buf: String,
    emitted_count: usize,
    emitted_visible: bool,
    eos_suppressions: usize,
    think_count: usize,
    think_budget: usize,
    think_force_closed: bool,
    known_tools: Vec<String>,
    tool_params: Vec<(String, Vec<String>)>,
    tool_calls_buf: Vec<ToolCall>,
    tool_calls_emitted: bool,
    forced: Vec<u32>,
    text_stream: TokenTextStream,
    eager_eos_recovery: bool,
}

/// Speculative adapter around the reusable Cohere2-MoE stream state.
pub struct Cohere2MoeEmit<'a> {
    tokenizer: &'a Tokenizer,
    stream: Cohere2MoeStream,
}

impl Cohere2MoeStream {
    /// Engine AR stream. On an empty-turn EOS, commit the first recovery marker
    /// immediately and leave only subsequent markers in `take_forced`.
    pub fn new_engine(
        tokenizer: &Tokenizer,
        eos: u32,
        max_tokens: usize,
        max_think: usize,
        tools: Option<&[serde_json::Value]>,
    ) -> Self {
        Self::new(tokenizer, eos, max_tokens, max_think, tools, true)
    }

    fn new(
        tokenizer: &Tokenizer,
        eos: u32,
        max_tokens: usize,
        max_think: usize,
        tools: Option<&[serde_json::Value]>,
        eager_eos_recovery: bool,
    ) -> Self {
        let mark = |s: &str, fb: u32| -> u32 { tokenizer.special_token_id(s).unwrap_or(fb) };
        let think_reserve = (max_tokens / 4).clamp(64, 512).min(max_tokens / 2);
        let think_budget = if max_think > 1 {
            max_think.min(max_tokens.saturating_sub(think_reserve))
        } else {
            max_tokens.saturating_sub(think_reserve)
        };
        let (known_tools, tool_params) = extract_tools(tools);
        Self {
            eos,
            mk_think0: mark("<|START_THINKING|>", 255010),
            mk_think1: mark("<|END_THINKING|>", 255011),
            mk_text0: mark("<|START_TEXT|>", 255012),
            mk_text1: mark("<|END_TEXT|>", 255013),
            mk_act0: mark("<|START_ACTION|>", 255014),
            mk_act1: mark("<|END_ACTION|>", 255015),
            sec: Sec::Pre,
            action_buf: String::new(),
            vis_buf: String::new(),
            emitted_count: 0,
            emitted_visible: false,
            eos_suppressions: 0,
            think_count: 0,
            think_budget,
            think_force_closed: false,
            known_tools,
            tool_params,
            tool_calls_buf: Vec::new(),
            tool_calls_emitted: false,
            forced: Vec::new(),
            text_stream: TokenTextStream::new(),
            eager_eos_recovery,
        }
    }

    pub fn begin(&mut self, tokenizer: &Tokenizer, first_token: u32) -> EmitOutcome {
        self.process(tokenizer, first_token)
    }

    pub fn observe(&mut self, tokenizer: &Tokenizer, token: u32) -> EmitOutcome {
        self.process(tokenizer, token)
    }

    pub fn take_forced(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.forced)
    }

    pub fn finish(mut self) -> FinishSummary {
        let mut events = Vec::new();
        let tail = self.text_stream.flush();
        if !tail.is_empty() {
            self.route(tail, &mut events);
        }
        if !self.tool_calls_emitted {
            let mut recovered = parse_cohere_action(&self.vis_buf);
            snap_call_names(&mut recovered, &self.known_tools, &self.tool_params);
            let converted = to_tool_calls(&recovered);
            if !converted.is_empty() {
                self.tool_calls_buf.extend(converted.iter().cloned());
                events.push(ClientEvent::ToolCalls(converted));
            }
        }
        let tool_calls = self.tool_calls_buf.len();
        FinishSummary {
            events,
            finish_reason: if tool_calls > 0 { "tool_calls" } else { "stop" },
            tool_calls,
            visible_text: String::new(),
            decoded_eot: false,
            open_think: false,
        }
    }

    fn process(&mut self, tokenizer: &Tokenizer, token: u32) -> EmitOutcome {
        if token == self.eos {
            if !self.emitted_visible && self.eos_suppressions < MAX_EOS_SUPPRESS {
                self.eos_suppressions += 1;
                if self.sec == Sec::Think {
                    self.forced.push(self.mk_think1);
                }
                self.forced.push(self.mk_text0);
                if self.eager_eos_recovery {
                    let replacement = self.forced.remove(0);
                    return self.process_committed(tokenizer, replacement);
                }
                return EmitOutcome::held();
            }
            return EmitOutcome {
                events: Vec::new(),
                stop: Some(StopReason::Eos),
            };
        }
        self.process_committed(tokenizer, token)
    }

    fn process_committed(&mut self, tokenizer: &Tokenizer, token: u32) -> EmitOutcome {
        let mut events = Vec::new();
        if token == self.mk_think0 {
            self.sec = Sec::Think;
            self.committed(token, &mut events);
        } else if token == self.mk_text0 {
            self.sec = Sec::Text;
            self.committed(token, &mut events);
        } else if token == self.mk_act0 {
            self.sec = Sec::Action;
            self.action_buf.clear();
            self.committed(token, &mut events);
        } else if token == self.mk_think1 || token == self.mk_text1 {
            self.sec = Sec::Pre;
            self.committed(token, &mut events);
        } else if token == self.mk_act1 {
            let mut calls = parse_cohere_action(&self.action_buf);
            snap_call_names(&mut calls, &self.known_tools, &self.tool_params);
            let converted = to_tool_calls(&calls);
            if !converted.is_empty() {
                self.tool_calls_buf.extend(converted.iter().cloned());
                events.push(ClientEvent::ToolCalls(converted));
                self.emitted_visible = true;
                self.tool_calls_emitted = true;
            }
            self.sec = Sec::Pre;
            self.committed(token, &mut events);
        } else {
            let frag = if is_bracketed_marker_token(tokenizer, token) {
                String::new()
            } else {
                self.text_stream.push(tokenizer, token)
            };
            if !frag.is_empty() {
                self.route(frag, &mut events);
            }
            self.committed(token, &mut events);
        }
        if !self.think_force_closed
            && !self.emitted_visible
            && self.sec == Sec::Think
            && self.think_count >= self.think_budget
        {
            self.forced.push(self.mk_think1);
            self.forced.push(self.mk_text0);
            self.think_force_closed = true;
        }
        EmitOutcome { events, stop: None }
    }

    fn committed(&mut self, token: u32, events: &mut Vec<ClientEvent>) {
        events.push(ClientEvent::Committed {
            id: token,
            idx: self.emitted_count,
        });
        self.emitted_count += 1;
    }

    fn route(&mut self, frag: String, events: &mut Vec<ClientEvent>) {
        match self.sec {
            Sec::Action => self.action_buf.push_str(&frag),
            Sec::Think => {
                events.push(ClientEvent::Reasoning(frag));
                self.think_count += 1;
            }
            Sec::Text | Sec::Pre => {
                self.vis_buf.push_str(&frag);
                events.push(ClientEvent::Token(frag));
                self.emitted_visible = true;
            }
        }
    }
}

impl<'a> Cohere2MoeEmit<'a> {
    pub fn from_ctx(ctx: SpecEmitCtx<'a>) -> Box<dyn SpecEmit + 'a> {
        let stream = Cohere2MoeStream::new(
            ctx.tokenizer,
            ctx.eos,
            ctx.max_tokens,
            ctx.max_think,
            ctx.tools,
            false,
        );
        Box::new(Self {
            tokenizer: ctx.tokenizer,
            stream,
        })
    }
}

impl<'a> SpecEmit for Cohere2MoeEmit<'a> {
    fn begin(&mut self, first_token: u32) -> EmitOutcome {
        self.stream.begin(self.tokenizer, first_token)
    }

    fn observe(&mut self, token: u32) -> EmitOutcome {
        self.stream.observe(self.tokenizer, token)
    }

    fn take_forced(&mut self) -> Vec<u32> {
        self.stream.take_forced()
    }

    fn finish(self: Box<Self>) -> FinishSummary {
        self.stream.finish()
    }
}

/// Convert `parse_cohere_action`'s `{"name","arguments"}` JSON values to `ToolCall`.
fn to_tool_calls(calls: &[serde_json::Value]) -> Vec<ToolCall> {
    calls
        .iter()
        .filter_map(|c| {
            let name = c.get("name").and_then(|v| v.as_str())?.to_string();
            let arguments = c
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| serde_json::json!({}));
            Some(ToolCall {
                id: None,
                name,
                arguments,
                rendered_body: None,
            })
        })
        .collect()
}

/// Extract `(known_tool_names, [(tool_name, param_names)])` from the request's
/// raw tool JSON (OpenAI `{function:{name,parameters}}` or flat `{name}`).
fn extract_tools(tools: Option<&[serde_json::Value]>) -> (Vec<String>, Vec<(String, Vec<String>)>) {
    let known: Vec<String> = tools
        .map(|ts| {
            ts.iter()
                .filter_map(|t| {
                    t.get("function")
                        .and_then(|f| f.get("name"))
                        .or_else(|| t.get("name"))
                        .and_then(|n| n.as_str())
                        .map(String::from)
                })
                .collect()
        })
        .unwrap_or_default();
    let params: Vec<(String, Vec<String>)> = tools
        .map(|ts| {
            ts.iter()
                .filter_map(|t| {
                    let f = t.get("function").unwrap_or(t);
                    let name = f.get("name").and_then(|n| n.as_str())?.to_string();
                    let p = f
                        .get("parameters")
                        .and_then(|p| p.get("properties"))
                        .and_then(|p| p.as_object())
                        .map(|o| o.keys().cloned().collect())
                        .unwrap_or_default();
                    Some((name, p))
                })
                .collect()
        })
        .unwrap_or_default();
    (known, params)
}

// ─── Tool-call parsing/snapping helpers (shared with the daemon AR path) ─────

/// Parse a Cohere `<|START_ACTION|>` … `<|END_ACTION|>` body — a JSON array of
/// `{tool_name, parameters}` — into `[{name, arguments}]`. The exact JSON the
/// model emits as the action body (or as TEXT when a non-Cohere harness primes
/// it with a generic tool-call format).
pub fn parse_cohere_action(buf: &str) -> Vec<serde_json::Value> {
    let t = buf.trim();
    let slice = match (t.find('['), t.rfind(']')) {
        (Some(s), Some(e)) if e > s => &t[s..=e],
        _ => return Vec::new(),
    };
    let parsed: serde_json::Value = match serde_json::from_str(slice) {
        Ok(v) => v,
        Err(_) => return Vec::new(),
    };
    let arr = match parsed.as_array() {
        Some(a) => a,
        None => return Vec::new(),
    };
    arr.iter()
        .filter_map(|tc| {
            let name = tc.get("tool_name").and_then(|v| v.as_str())?;
            let args = tc
                .get("parameters")
                .cloned()
                .unwrap_or_else(|| serde_json::json!({}));
            Some(serde_json::json!({"name": name, "arguments": args}))
        })
        .collect()
}

/// Snap a hallucinated/verbose tool name back to a real tool from the request
/// (e.g. `bash immediate return command` → `bash`): exact, then leading-token,
/// then any-token, preferring the longest known match; pass through unchanged.
pub fn snap_tool_name(name: &str, known: &[String]) -> String {
    if known.is_empty() || known.iter().any(|k| k == name) {
        return name.to_string();
    }
    let toks: Vec<&str> = name.split_whitespace().collect();
    let mut best: Option<&str> = None;
    for k in known {
        let hit = toks.first() == Some(&k.as_str()) || toks.iter().any(|t| *t == k.as_str());
        if hit && best.map_or(true, |b| k.len() > b.len()) {
            best = Some(k.as_str());
        }
    }
    best.map(String::from).unwrap_or_else(|| name.to_string())
}

/// Snap a glitched argument key (e.g. `path_`, `path_l`) to a real parameter:
/// exact, then prefix either way, preferring the longest valid parameter.
pub fn snap_param_name(key: &str, valid: &[String]) -> String {
    if valid.is_empty() || valid.iter().any(|v| v == key) {
        return key.to_string();
    }
    let mut best: Option<&str> = None;
    for v in valid {
        if (key.starts_with(v.as_str()) || v.starts_with(key))
            && best.map_or(true, |b| v.len() > b.len())
        {
            best = Some(v.as_str());
        }
    }
    best.map(String::from).unwrap_or_else(|| key.to_string())
}

/// Normalize each parsed tool_call against the request's tool schemas: snap the
/// `name` to a known tool, then snap each argument key to a real parameter.
pub fn snap_call_names(
    calls: &mut [serde_json::Value],
    known: &[String],
    tool_params: &[(String, Vec<String>)],
) {
    for c in calls.iter_mut() {
        let name = match c.get("name").and_then(|v| v.as_str()) {
            Some(n) => snap_tool_name(n, known),
            None => continue,
        };
        c["name"] = serde_json::Value::String(name.clone());
        if let Some((_, valid)) = tool_params.iter().find(|(tn, _)| *tn == name) {
            if !valid.is_empty() {
                if let Some(args) = c.get_mut("arguments").and_then(|a| a.as_object_mut()) {
                    for k in args.keys().cloned().collect::<Vec<_>>() {
                        let sk = snap_param_name(&k, valid);
                        if sk != k && !args.contains_key(&sk) {
                            if let Some(v) = args.remove(&k) {
                                args.insert(sk, v);
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        parse_cohere_action, snap_call_names, snap_param_name, snap_tool_name, Cohere2MoeEmit,
        Cohere2MoeStream,
    };
    use hipfire_runtime::prompt_frame::{AssistantPrefix, ThinkMode};
    use hipfire_runtime::spec::{ClientEvent, SpecEmitCtx, StopReason};
    use hipfire_runtime::tokenizer::Tokenizer;

    fn marker_tokenizer() -> Tokenizer {
        let json = serde_json::json!({
            "model": {
                "type": "BPE",
                "vocab": {"<unk>": 0, "x": 1},
                "merges": []
            },
            "added_tokens": [
                {"id": 10, "content": "<|START_THINKING|>", "special": true},
                {"id": 11, "content": "<|END_THINKING|>", "special": true},
                {"id": 12, "content": "<|START_TEXT|>", "special": true},
                {"id": 13, "content": "<|END_TEXT|>", "special": true},
                {"id": 14, "content": "<|START_ACTION|>", "special": true},
                {"id": 15, "content": "<|END_ACTION|>", "special": true}
            ]
        });
        Tokenizer::from_hf_json(&json.to_string()).expect("test tokenizer")
    }

    fn spec_ctx(tokenizer: &Tokenizer) -> SpecEmitCtx<'_> {
        SpecEmitCtx {
            tokenizer,
            eos: 99,
            im_end: None,
            tools: None,
            enable_grammar: false,
            stop: Vec::new(),
            min_tokens: 0,
            max_think: 0,
            max_tokens: 128,
            assistant_prefix: AssistantPrefix::Plain,
            think_mode: ThinkMode::NonThink,
            decoded_vocab: None,
        }
    }

    #[test]
    fn snaps_glitched_param_key() {
        let valid = ["path".to_string()];
        assert_eq!(snap_param_name("path_", &valid), "path");
        assert_eq!(snap_param_name("path_l", &valid), "path");
        assert_eq!(snap_param_name("path", &valid), "path");
        assert_eq!(snap_param_name("command", &valid), "command");
    }

    #[test]
    fn snaps_verbose_hallucinated_name() {
        let known = ["bash".to_string(), "read".to_string(), "write".to_string()];
        assert_eq!(
            snap_tool_name("bash immediate return command", &known),
            "bash"
        );
        assert_eq!(snap_tool_name("read", &known), "read");
        assert_eq!(snap_tool_name("please write the file", &known), "write");
        assert_eq!(snap_tool_name("frobnicate", &known), "frobnicate");
        let k2 = ["bash".to_string(), "bash_script".to_string()];
        assert_eq!(snap_tool_name("bash_script now", &k2), "bash_script");
    }

    #[test]
    fn parses_action_body() {
        let body = r#"[{"tool_name": "bash", "parameters": {"command": "ls"}}]"#;
        let calls = parse_cohere_action(body);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["name"], "bash");
        assert_eq!(calls[0]["arguments"]["command"], "ls");
        assert!(parse_cohere_action("just prose, no array").is_empty());
    }

    #[test]
    fn recovers_tool_call_written_as_text() {
        let text = r#"[
    {"tool_call_id": "12", "tool_name": "read", "parameters": {"path": "/home/nick/CLionProjects/tb/.idea/.gitignore"}}
]"#;
        let mut calls = parse_cohere_action(text);
        assert_eq!(calls.len(), 1);
        snap_call_names(
            &mut calls,
            &["read".to_string()],
            &[("read".to_string(), vec!["path".to_string()])],
        );
        assert_eq!(calls[0]["name"], "read");
        assert_eq!(
            calls[0]["arguments"]["path"],
            "/home/nick/CLionProjects/tb/.idea/.gitignore"
        );
        assert!(parse_cohere_action("I'll read the file now.").is_empty());
        assert!(parse_cohere_action("The result is [1, 2, 3].").is_empty());
    }

    #[test]
    fn snaps_name_inside_recovered_call() {
        let text =
            r#"[{"tool_name": "bash immediate return command", "parameters": {"command": "ls"}}]"#;
        let mut calls = parse_cohere_action(text);
        snap_call_names(
            &mut calls,
            &["bash".to_string()],
            &[("bash".to_string(), vec!["command".to_string()])],
        );
        assert_eq!(calls[0]["name"], "bash");
    }

    #[test]
    fn engine_empty_eos_commits_first_recovery_marker_and_forces_the_rest() {
        let tokenizer = marker_tokenizer();
        let mut stream = Cohere2MoeStream::new_engine(&tokenizer, 99, 128, 0, None);
        assert!(matches!(
            stream.begin(&tokenizer, 10).events.as_slice(),
            [ClientEvent::Committed { id: 10, .. }]
        ));
        let eos = stream.observe(&tokenizer, 99);
        assert_eq!(eos.stop, None);
        assert!(matches!(
            eos.events.as_slice(),
            [ClientEvent::Committed { id: 11, .. }]
        ));
        assert_eq!(stream.take_forced(), vec![12]);
    }

    #[test]
    fn think_budget_closes_reasoning_before_visible_text() {
        let tokenizer = marker_tokenizer();
        let mut stream = Cohere2MoeStream::new_engine(&tokenizer, 99, 32, 2, None);
        stream.begin(&tokenizer, 10);
        stream.observe(&tokenizer, 1);
        assert!(stream.take_forced().is_empty());
        let last = stream.observe(&tokenizer, 1);
        assert!(matches!(last.events.first(), Some(ClientEvent::Reasoning(s)) if s == "x"));
        let markers = stream.take_forced();
        assert_eq!(markers, [11, 12]);
        for marker in markers {
            stream.observe(&tokenizer, marker);
        }
        let visible = stream.observe(&tokenizer, 1);
        assert!(matches!(visible.events.first(), Some(ClientEvent::Token(s)) if s == "x"));
        assert!(stream.take_forced().is_empty());
    }

    #[test]
    fn spec_empty_eos_keeps_both_recovery_markers_for_the_loop() {
        let tokenizer = marker_tokenizer();
        let mut emit = Cohere2MoeEmit::from_ctx(spec_ctx(&tokenizer));
        let _ = emit.begin(10);
        let eos = emit.observe(99);
        assert!(eos.events.is_empty());
        assert_eq!(eos.stop, None);
        assert_eq!(emit.take_forced(), vec![11, 12]);
    }

    #[test]
    fn terminal_eos_is_never_committed() {
        let tokenizer = marker_tokenizer();
        let mut stream = Cohere2MoeStream::new_engine(&tokenizer, 99, 128, 0, None);
        let _ = stream.begin(&tokenizer, 12);
        let _ = stream.observe(&tokenizer, 1);
        let eos = stream.observe(&tokenizer, 99);
        assert!(eos.events.is_empty());
        assert_eq!(eos.stop, Some(StopReason::Eos));
    }
}
