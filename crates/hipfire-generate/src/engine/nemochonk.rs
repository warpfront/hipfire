// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 tibcsi0407
// hipfire — see LICENSE and NOTICE in the project root.

//! NemoChonk wire protocol, prompt rendering and engine-loop entry
//! (`GenerationRoute::NemochonkAr`, arch_id 27).

use super::chatml::{Finished, Host, ProtocolEmit, WireProtocol};
use super::run::Outcome;
use super::{DoneMetrics, Emit, Verdict};
use crate::ar::GenerationRoute;
use crate::dense::{emit_active_attempt_error, emit_dense_token_text};
use hipfire_engine::terminal::check_abort;
use hipfire_loader::{AsstTurnCache, LoadedModel};
use hipfire_runtime::prompt_frame::{JinjaChatFrame, Message, Role, ToolCall};
use hipfire_runtime::sampler::SamplerConfig;
use hipfire_runtime::stop_sequence::StopMatcher;
use hipfire_runtime::tokenizer::{TokenTextStream, Tokenizer};
use std::io::{Stdout, Write};

const THINK_OPEN_MARKER: &str = "<think>";
const THINK_CLOSE_MARKER: &str = "</think>";

/// Render the NemoChonk prompt through the model's embedded Jinja template.
pub(crate) fn render_nemochonk_prompt(
    m: &LoadedModel,
    prompt: &str,
    system_prompt: Option<&str>,
    messages_history: Option<&[Message]>,
    reasoning_effort: Option<&str>,
    enable_thinking: bool,
) -> Result<Vec<u32>, String> {
    let tokenizer = m.tokenizer.as_ref().ok_or("tokenizer not loaded")?;
    let template = m
        .chat_template
        .as_deref()
        .ok_or("nemochonk requires the model's chat template")?;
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
    let synthesized: Vec<Message>;
    let messages: &[Message] = match messages_history {
        Some(h) if !h.is_empty() => h,
        _ => {
            let mut v = Vec::new();
            if let Some(sys) = system_prompt {
                v.push(message(Role::System, sys));
            }
            v.push(message(Role::User, prompt));
            synthesized = v;
            &synthesized
        }
    };
    let rendered = frame.render_messages(messages, None, None)?;
    let ids = tokenizer.encode(&rendered);
    let bos = tokenizer.bos_id;
    if ids.first() != Some(&bos) || ids.get(1) == Some(&bos) {
        return Err("nemochonk prompt must begin with exactly one <s>".into());
    }
    Ok(ids)
}

fn message(role: Role, content: &str) -> Message {
    Message {
        role,
        content: content.to_string(),
        reasoning_content: None,
        name: None,
        rendered_name: None,
        tool_calls: Vec::new(),
        tool_call_id: None,
        tool_plan: String::new(),
    }
}

fn prompt_context_refusal(prompt_len: usize, max_seq: usize) -> Option<String> {
    if prompt_len.saturating_add(1) > max_seq {
        Some(format!(
            "nemochonk prompt is {prompt_len} tokens; prompt + 1 exceeds max_seq {max_seq}"
        ))
    } else {
        None
    }
}

/// NemoChonk as the engine loop speaks it, for one request.
pub struct NemochonkWire<'a> {
    /// The rendered prompt left the model inside an open think span.
    pub started_in_think: bool,
    pub max_think_tokens: usize,
    /// Ids that end the turn uncommitted (`ArchModel::eos_ids`).
    pub eos: Vec<u32>,
    pub stop: &'a [String],
    pub think_open: Option<u32>,
    pub think_close: Option<u32>,
}

impl WireProtocol for NemochonkWire<'_> {
    fn started_in_think(&self) -> bool {
        self.started_in_think
    }

    fn open<'a>(&'a self, host: Host<'a>) -> Box<dyn ProtocolEmit + 'a> {
        Box::new(NemochonkEmit {
            host,
            stream: NemochonkStream::new(self),
        })
    }

    /// The Maple-style terminal fields: wall time, and no `cached_tokens`
    /// (every turn starts cold).
    fn stamp_done(&self, done: &mut serde_json::Value, metrics: &DoneMetrics) {
        done["total_ms"] = ((metrics.total_ms * 10.0).round() / 10.0).into();
        if let Some(done) = done.as_object_mut() {
            done.remove("cached_tokens");
        }
    }
}

/// One request's NemoChonk stream state, apart from the host state it commits
/// into.
pub struct NemochonkStream {
    text: TokenTextStream,
    stop_matcher: StopMatcher,
    generated: usize,
    in_think: bool,
    started_in_think: bool,
    reasoning_tokens: usize,
    max_think_tokens: usize,
    eos: Vec<u32>,
    think_open: Option<u32>,
    think_close: Option<u32>,
}

impl NemochonkStream {
    pub fn new(spec: &NemochonkWire<'_>) -> Self {
        Self {
            text: TokenTextStream::new(),
            stop_matcher: StopMatcher::new(spec.stop),
            generated: 0,
            in_think: spec.started_in_think,
            started_in_think: spec.started_in_think,
            reasoning_tokens: 0,
            max_think_tokens: spec.max_think_tokens,
            eos: spec.eos.clone(),
            think_open: spec.think_open,
            think_close: spec.think_close,
        }
    }

    fn special_name(tokenizer: &Tokenizer, token: u32) -> Option<&str> {
        tokenizer
            .special_tokens()
            .iter()
            .find_map(|(name, id)| (*id == token).then_some(name.as_str()))
    }

    fn token_chunk(&mut self, tokenizer: &Tokenizer, token: u32) -> String {
        match Self::special_name(tokenizer, token) {
            Some(name) => self.text.push_bytes(name.as_bytes()),
            None => self.text.push(tokenizer, token),
        }
    }

    fn cap_close(&mut self) -> Vec<u32> {
        if self.in_think && self.max_think_tokens != 0 {
            self.reasoning_tokens += 1;
            if self.reasoning_tokens >= self.max_think_tokens {
                if let Some(close) = self.think_close {
                    return vec![close];
                }
            }
        }
        Vec::new()
    }

    /// Commit one token, emit its visible text, and return the loop verdict
    /// plus any forced close token. EOS ids end the turn uncommitted.
    pub fn emit(
        &mut self,
        tokenizer: &Tokenizer,
        out: &mut impl Write,
        id: &str,
        token: u32,
        elapsed_ms: u64,
        conversation: &mut Vec<u32>,
    ) -> Result<(Verdict, Vec<u32>), String> {
        if self.eos.contains(&token) {
            return Ok((Verdict::Eos, Vec::new()));
        }
        crate::common::emit_committed_event(out, id, token, self.generated, elapsed_ms);
        self.generated += 1;
        conversation.push(token);

        if self.think_close == Some(token) {
            self.in_think = false;
            let close = self.text.push_bytes(THINK_CLOSE_MARKER.as_bytes());
            emit_dense_token_text(out, id, &close);
            return Ok((Verdict::Continue, Vec::new()));
        }

        if self.think_open == Some(token) {
            if !self.in_think {
                let held = self.stop_matcher.finish();
                if !held.is_empty() {
                    emit_dense_token_text(out, id, &held);
                }
                self.reasoning_tokens = 0;
            }
            self.in_think = true;
            let open = self.text.push_bytes(THINK_OPEN_MARKER.as_bytes());
            emit_dense_token_text(out, id, &open);
            let close = self.cap_close();
            return Ok((Verdict::Continue, close));
        }

        if self.in_think {
            let piece = self.token_chunk(tokenizer, token);
            emit_dense_token_text(out, id, &piece);
            let close = self.cap_close();
            return Ok((Verdict::Continue, close));
        }

        let piece = self.token_chunk(tokenizer, token);
        if piece.is_empty() {
            return Ok((Verdict::Continue, Vec::new()));
        }
        let visible = self.stop_matcher.push(&piece);
        emit_dense_token_text(out, id, visible.as_ref());
        if self.stop_matcher.matched() {
            return Ok((Verdict::Stop, Vec::new()));
        }
        Ok((Verdict::Continue, Vec::new()))
    }

    /// Flush a held partial code point and any withheld stop-prefix tail.
    pub fn finish(
        &mut self,
        out: &mut impl Write,
        id: &str,
        length: bool,
    ) -> Result<(&'static str, Vec<ToolCall>), String> {
        let tail = self.text.flush();
        if self.in_think {
            if !tail.is_empty() {
                emit_dense_token_text(out, id, &tail);
            }
        } else {
            let mut released = String::new();
            if !tail.is_empty() {
                released.push_str(self.stop_matcher.push(&tail).as_ref());
            }
            released.push_str(&self.stop_matcher.finish());
            if !released.is_empty() {
                emit_dense_token_text(out, id, &released);
            }
        }
        let _ = out.flush();
        Ok((if length { "length" } else { "stop" }, Vec::new()))
    }
}

struct NemochonkEmit<'a> {
    host: Host<'a>,
    stream: NemochonkStream,
}

impl Emit for NemochonkEmit<'_> {
    fn commit_prompt(&mut self) {
        *self.host.seq_pos = self.host.prompt.len();
        self.host.conversation.extend_from_slice(self.host.prompt);
        if self.stream.started_in_think {
            emit_dense_token_text(self.host.out, self.host.id, THINK_OPEN_MARKER);
        }
    }

    fn emit(&mut self, token: u32) -> Result<(Verdict, Vec<u32>), String> {
        let elapsed_ms = self.host.t0.elapsed().as_millis() as u64;
        let result = self.stream.emit(
            self.host.tokenizer,
            self.host.out,
            self.host.id,
            token,
            elapsed_ms,
            self.host.conversation,
        )?;
        if result.0 != Verdict::Eos {
            *self.host.seq_pos += 1;
        }
        Ok(result)
    }

    fn history(&self) -> &[u32] {
        self.host.conversation
    }

    fn aborted(&self) -> bool {
        check_abort(self.host.id)
    }
}

impl ProtocolEmit for NemochonkEmit<'_> {
    fn finish(&mut self, length: bool) -> Finished {
        self.stream
            .finish(self.host.out, self.host.id, length)
            .map_err(|e| (e, "gpu"))
    }

    fn out(&mut self) -> &mut Stdout {
        self.host.out
    }

    fn clear_history(&mut self) {
        *self.host.seq_pos = 0;
        self.host.conversation.clear();
    }

    /// Every NemoChonk turn starts cold: no assistant-turn cache.
    fn commit_turn(&mut self, _cache: &mut AsstTurnCache) {}
}

/// Run NemoChonk AR (arch_id 27) on the engine loop. A disabled engine loop,
/// prompt failure, or engine decline terminates the request with one error and
/// never falls through to another route.
#[allow(clippy::too_many_arguments)]
pub fn try_run_nemochonk_engine(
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
    reasoning_effort: Option<&str>,
    enable_thinking: bool,
) -> Outcome {
    let _ = tools;
    if !super::runs_on_engine(GenerationRoute::NemochonkAr) {
        emit_active_attempt_error(
            stdout,
            Some(id),
            "nemochonk_ar runs only on the engine loop; set generation.engine_loop = engine",
            "unsupported",
            false,
            false,
        );
        let _ = stdout.flush();
        return Outcome::Served;
    }
    let prompt_tokens = match render_nemochonk_prompt(
        m,
        prompt,
        system_prompt,
        messages_history,
        reasoning_effort,
        enable_thinking,
    ) {
        Ok(tokens) => tokens,
        Err(message) => {
            emit_active_attempt_error(stdout, Some(id), &message, "validation", false, false);
            let _ = stdout.flush();
            return Outcome::Served;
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
        let _ = stdout.flush();
        return Outcome::Served;
    }
    if let Some(refusal) = prompt_context_refusal(prompt_tokens.len(), m.max_seq) {
        emit_active_attempt_error(stdout, Some(id), &refusal, "context_length", false, false);
        let _ = stdout.flush();
        return Outcome::Served;
    }
    let (eos, think_open, think_close) = {
        let Some(state) = m.state.as_deref() else {
            emit_active_attempt_error(
                stdout,
                Some(id),
                "nemochonk_ar cannot run on the engine loop: the model has no state",
                "unsupported",
                false,
                false,
            );
            let _ = stdout.flush();
            return Outcome::Served;
        };
        let tokenizer = m.tokenizer.as_ref().expect("render checked tokenizer");
        (
            state.eos_ids(),
            tokenizer.special_token_id("[THINK]"),
            tokenizer.special_token_id("[/THINK]"),
        )
    };
    let protocol = NemochonkWire {
        started_in_think: false,
        max_think_tokens,
        eos,
        stop,
        think_open,
        think_close,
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
        GenerationRoute::NemochonkAr,
        &prompt_tokens,
        &protocol,
        request,
    ) {
        Outcome::Served => Outcome::Served,
        Outcome::Declined(reason) => {
            emit_active_attempt_error(
                stdout,
                Some(id),
                &format!("nemochonk_ar cannot run on the engine loop: {reason}"),
                "unsupported",
                false,
                false,
            );
            let _ = stdout.flush();
            Outcome::Served
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    const NEMOCHONK_TEMPLATE: &str =
        include_str!("../../../hipfire-runtime/templates/nemochonk.jinja");
    const NEMOCHONK_MISSING_SPECIALS: [&str; 9] = [
        "[SYSTEM_PROMPT]",
        "[/SYSTEM_PROMPT]",
        "[AVAILABLE_TOOLS]",
        "[/AVAILABLE_TOOLS]",
        "[MODEL_SETTINGS]",
        "[/MODEL_SETTINGS]",
        "[ARGS]",
        "[TOOL_RESULTS]",
        "[/TOOL_RESULTS]",
    ];

    fn nemochonk_tokenizer() -> Tokenizer {
        let text =
            include_str!("../../../hipfire-runtime/tests/fixtures/tekken_tokenizer/tekken.json");
        let mut doc: Value = serde_json::from_str(text).expect("fixture json");
        let specials = doc["special_tokens"]
            .as_array_mut()
            .expect("fixture special_tokens");
        for (offset, name) in NEMOCHONK_MISSING_SPECIALS.iter().enumerate() {
            specials[8 + offset]["token_str"] = Value::String((*name).to_string());
        }
        Tokenizer::from_tekken_json(&doc.to_string()).expect("synthetic Tekken tokenizer")
    }

    fn nemochonk_model(max_seq: usize) -> LoadedModel {
        LoadedModel::skeleton(
            27,
            nemochonk_tokenizer(),
            max_seq,
            max_seq,
            String::new(),
            Some(NEMOCHONK_TEMPLATE.to_string()),
            None,
        )
    }

    fn special_id(tokenizer: &Tokenizer, name: &str) -> u32 {
        tokenizer
            .special_token_id(name)
            .unwrap_or_else(|| panic!("missing special token {name}"))
    }

    fn token_texts(sink: &[u8]) -> Vec<String> {
        String::from_utf8_lossy(sink)
            .lines()
            .filter_map(|line| serde_json::from_str::<Value>(line).ok())
            .filter(|event| event["type"] == "token")
            .filter_map(|event| event["text"].as_str().map(str::to_string))
            .collect()
    }

    fn text_tokens(tokenizer: &Tokenizer, text: &str) -> Vec<u32> {
        let mut ids = tokenizer.encode(text);
        if ids.first() == Some(&tokenizer.bos_id) {
            ids.remove(0);
        }
        ids
    }

    #[test]
    fn nemochonk_prompt_renders_template_with_effort_and_one_bos() {
        let m = nemochonk_model(128);
        let tokenizer = m.tokenizer.as_ref().unwrap();
        let ids = render_nemochonk_prompt(&m, "hi", None, None, Some("low"), true)
            .expect("prompt render");
        assert_eq!(
            tokenizer.decode(&ids),
            "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]hi[/INST]"
        );
        assert_eq!(ids.first(), Some(&tokenizer.bos_id));
        assert_eq!(ids.iter().filter(|&&id| id == tokenizer.bos_id).count(), 1);

        let ids = render_nemochonk_prompt(&m, "hi", None, None, None, true)
            .expect("default effort render");
        assert_eq!(
            tokenizer.decode(&ids),
            "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]hi[/INST]"
        );
    }

    #[test]
    fn nemochonk_prompt_uses_system_and_message_history() {
        let m = nemochonk_model(256);
        let tokenizer = m.tokenizer.as_ref().unwrap();
        let mut assistant = message(Role::Assistant, "ans");
        assistant.reasoning_content = Some("why".to_string());
        let history = vec![
            message(Role::System, "sys"),
            message(Role::User, "q1"),
            assistant,
            message(Role::User, "q2"),
        ];
        let ids = render_nemochonk_prompt(&m, "ignored", None, Some(&history), Some("low"), true)
            .expect("history render");
        assert_eq!(
            tokenizer.decode(&ids),
            "<s>[SYSTEM_PROMPT]sys[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]q1[/INST][THINK]why[/THINK]ans</s>[INST]q2[/INST]"
        );
        assert_eq!(ids.iter().filter(|&&id| id == tokenizer.bos_id).count(), 1);

        let ids = render_nemochonk_prompt(&m, "hi", Some("sys"), None, None, true)
            .expect("system render");
        assert_eq!(tokenizer.decode(&ids), "<s>[SYSTEM_PROMPT]sys[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]hi[/INST]");
    }

    #[test]
    fn nemochonk_refuses_missing_template_and_too_long_prompt() {
        let mut m = nemochonk_model(16);
        m.chat_template = None;
        assert!(render_nemochonk_prompt(&m, "hi", None, None, None, true).is_err());

        let m = nemochonk_model(4);
        let ids = render_nemochonk_prompt(&m, "hi", None, None, None, true).expect("prompt render");
        assert!(ids.len() + 1 > m.max_seq);
        let refusal = prompt_context_refusal(ids.len(), m.max_seq).expect("too long");
        assert!(refusal.contains(&ids.len().to_string()));
        assert!(refusal.contains(&m.max_seq.to_string()));
        assert!(prompt_context_refusal(3, 4).is_none());
        assert!(prompt_context_refusal(4, 4).is_some());
    }

    #[test]
    fn nemochonk_route_is_on_the_engine_loop_list() {
        assert!(super::super::ENGINE_ROUTES.contains(&GenerationRoute::NemochonkAr));
    }

    #[test]
    fn nemochonk_stream_releases_a_held_stop_prefix_at_the_end() {
        let tokenizer = nemochonk_tokenizer();
        let stops = vec!["hello!".to_string()];
        let spec = NemochonkWire {
            started_in_think: false,
            max_think_tokens: 0,
            eos: vec![tokenizer.eos_id],
            stop: &stops,
            think_open: None,
            think_close: None,
        };
        let mut stream = NemochonkStream::new(&spec);
        let mut out = Vec::new();
        let mut conversation = Vec::new();
        for token in text_tokens(&tokenizer, "hello") {
            stream
                .emit(&tokenizer, &mut out, "r", token, 0, &mut conversation)
                .expect("emit");
        }
        assert!(
            token_texts(&out).concat().len() < "hello".len(),
            "held back"
        );
        stream.finish(&mut out, "r", false).expect("finish");
        assert_eq!(token_texts(&out).concat(), "hello");
    }

    #[test]
    fn nemochonk_stream_eos_is_uncommitted() {
        let tokenizer = nemochonk_tokenizer();
        let stops = Vec::new();
        let spec = NemochonkWire {
            started_in_think: false,
            max_think_tokens: 0,
            eos: vec![tokenizer.eos_id],
            stop: &stops,
            think_open: Some(special_id(&tokenizer, "[THINK]")),
            think_close: Some(special_id(&tokenizer, "[/THINK]")),
        };
        let mut stream = NemochonkStream::new(&spec);
        let mut out = Vec::new();
        let mut conversation = Vec::new();
        let (verdict, forced) = stream
            .emit(
                &tokenizer,
                &mut out,
                "r",
                tokenizer.eos_id,
                0,
                &mut conversation,
            )
            .expect("eos emit");
        assert_eq!(verdict, Verdict::Eos);
        assert!(forced.is_empty());
        assert!(conversation.is_empty());
        assert!(out.is_empty());

        let token = text_tokens(&tokenizer, "hi")[0];
        let (verdict, forced) = stream
            .emit(&tokenizer, &mut out, "r", token, 1, &mut conversation)
            .expect("text emit");
        assert_eq!(verdict, Verdict::Continue);
        assert!(forced.is_empty());
        assert_eq!(conversation, vec![token]);
        assert!(!out.is_empty());
    }

    #[test]
    fn nemochonk_stream_shows_think_markers_and_special_names() {
        let tokenizer = nemochonk_tokenizer();
        let stops = Vec::new();
        let spec = NemochonkWire {
            started_in_think: false,
            max_think_tokens: 0,
            eos: vec![tokenizer.eos_id],
            stop: &stops,
            think_open: Some(special_id(&tokenizer, "[THINK]")),
            think_close: Some(special_id(&tokenizer, "[/THINK]")),
        };
        let mut stream = NemochonkStream::new(&spec);
        let mut out = Vec::new();
        let mut conversation = Vec::new();
        let mut emitted = Vec::new();
        for token in [
            special_id(&tokenizer, "[TOOL_CALLS]"),
            special_id(&tokenizer, "[THINK]"),
            special_id(&tokenizer, "[/THINK]"),
        ] {
            let before = out.len();
            let (verdict, forced) = stream
                .emit(&tokenizer, &mut out, "r", token, 0, &mut conversation)
                .expect("emit");
            assert_eq!(verdict, Verdict::Continue);
            assert!(forced.is_empty());
            emitted.push(token_texts(&out[before..]).iter().fold(
                String::new(),
                |mut acc, text| {
                    acc.push_str(text);
                    acc
                },
            ));
        }
        assert_eq!(
            emitted,
            ["[TOOL_CALLS]", THINK_OPEN_MARKER, THINK_CLOSE_MARKER]
        );
    }

    #[test]
    fn nemochonk_stream_stop_does_not_match_inside_thinking() {
        let tokenizer = nemochonk_tokenizer();
        let stops = vec!["STOP".to_string()];
        let spec = NemochonkWire {
            started_in_think: false,
            max_think_tokens: 0,
            eos: vec![tokenizer.eos_id],
            stop: &stops,
            think_open: Some(special_id(&tokenizer, "[THINK]")),
            think_close: Some(special_id(&tokenizer, "[/THINK]")),
        };
        let mut stream = NemochonkStream::new(&spec);
        let mut out = Vec::new();
        let mut conversation = Vec::new();

        let emit = |stream: &mut NemochonkStream,
                    out: &mut Vec<u8>,
                    conversation: &mut Vec<u32>,
                    token: u32| {
            stream
                .emit(&tokenizer, out, "r", token, 0, conversation)
                .expect("emit")
        };
        let (verdict, _) = emit(
            &mut stream,
            &mut out,
            &mut conversation,
            special_id(&tokenizer, "[THINK]"),
        );
        assert_eq!(verdict, Verdict::Continue);
        for token in text_tokens(&tokenizer, "thinking STOP here") {
            let (verdict, _) = emit(&mut stream, &mut out, &mut conversation, token);
            assert_eq!(verdict, Verdict::Continue);
        }
        let thinking_text = token_texts(&out)
            .iter()
            .fold(String::new(), |mut acc, text| {
                acc.push_str(text);
                acc
            });
        assert!(thinking_text.contains("STOP"), "{thinking_text:?}");

        let (verdict, _) = emit(
            &mut stream,
            &mut out,
            &mut conversation,
            special_id(&tokenizer, "[/THINK]"),
        );
        assert_eq!(verdict, Verdict::Continue);
        let answer_start = out.len();
        let mut stopped = false;
        for token in text_tokens(&tokenizer, "hello STOP world") {
            let (verdict, _) = emit(&mut stream, &mut out, &mut conversation, token);
            if verdict == Verdict::Stop {
                stopped = true;
                break;
            }
        }
        assert!(stopped, "answer stop sequence must end the turn");
        let answer =
            token_texts(&out[answer_start..])
                .iter()
                .fold(String::new(), |mut acc, text| {
                    acc.push_str(text);
                    acc
                });
        assert_eq!(answer.trim_end(), "hello", "{answer:?}");
        assert!(!answer.contains("STOP"), "{answer:?}");
    }

    #[test]
    fn nemochonk_stream_holds_split_utf8_character_across_tokens() {
        let tokenizer = Tokenizer::from_hf_json(
            r#"{"model":{"type":"BPE","vocab":{"a":1,"b":2,"<0xC3>":3,"<0xA9>":4},"merges":[]}}"#,
        )
        .expect("test tokenizer");
        let stops = Vec::new();
        let spec = NemochonkWire {
            started_in_think: false,
            max_think_tokens: 0,
            eos: Vec::new(),
            stop: &stops,
            think_open: None,
            think_close: None,
        };
        let mut stream = NemochonkStream::new(&spec);
        let mut out = Vec::new();
        let mut conversation = Vec::new();
        stream
            .emit(&tokenizer, &mut out, "r", 3, 0, &mut conversation)
            .expect("first byte");
        assert!(out.is_empty(), "split code point must be held");
        stream
            .emit(&tokenizer, &mut out, "r", 4, 1, &mut conversation)
            .expect("second byte");
        let texts = token_texts(&out);
        assert_eq!(texts, vec!["é".to_string()]);
    }

    #[test]
    fn nemochonk_stream_think_cap_forces_the_close_id() {
        let tokenizer = nemochonk_tokenizer();
        let stops = Vec::new();
        let close = special_id(&tokenizer, "[/THINK]");
        let spec = NemochonkWire {
            started_in_think: false,
            max_think_tokens: 2,
            eos: vec![tokenizer.eos_id],
            stop: &stops,
            think_open: Some(special_id(&tokenizer, "[THINK]")),
            think_close: Some(close),
        };
        let mut stream = NemochonkStream::new(&spec);
        let mut out = Vec::new();
        let mut conversation = Vec::new();
        let (verdict, forced) = stream
            .emit(
                &tokenizer,
                &mut out,
                "r",
                special_id(&tokenizer, "[THINK]"),
                0,
                &mut conversation,
            )
            .expect("open");
        assert_eq!(verdict, Verdict::Continue);
        assert!(forced.is_empty());
        let token = text_tokens(&tokenizer, "thinking")[0];
        let (verdict, forced) = stream
            .emit(&tokenizer, &mut out, "r", token, 1, &mut conversation)
            .expect("reasoning token");
        assert_eq!(verdict, Verdict::Continue);
        assert_eq!(forced, vec![close]);
        let (verdict, forced) = stream
            .emit(&tokenizer, &mut out, "r", close, 2, &mut conversation)
            .expect("forced close");
        assert_eq!(verdict, Verdict::Continue);
        assert!(forced.is_empty());
    }

    /// Serve one greedy request the way the daemon does and return the ids it
    /// generated. The terminal handshake needs a client: without one the
    /// engine aborts the turn and rolls the conversation back, so a second
    /// thread answers `commit_ready` here.
    fn serve_committed(
        m: &mut LoadedModel,
        gpu: &mut rdna_compute::Gpu,
        id: &str,
        prompt: &str,
    ) -> Vec<u32> {
        use hipfire_engine::terminal::{
            activate_terminal_control, apply_terminal_control, TerminalControlGuard,
        };
        use std::sync::atomic::{AtomicBool, Ordering};

        activate_terminal_control(id, 0);
        let _control = TerminalControlGuard;
        let done = std::sync::Arc::new(AtomicBool::new(false));
        let committer = {
            let done = done.clone();
            let id = id.to_string();
            std::thread::spawn(move || {
                while !done.load(Ordering::SeqCst) {
                    apply_terminal_control("commit", &id, 0);
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
            })
        };
        let outcome = try_run_nemochonk_engine(
            m,
            gpu,
            &mut std::io::stdout(),
            id,
            prompt,
            None,
            None,
            None,
            0,
            SamplerConfig::greedy(),
            200,
            0,
            &[],
            None,
            true,
        );
        done.store(true, Ordering::SeqCst);
        committer.join().expect("committer");
        assert_eq!(outcome, Outcome::Served);
        let prompt_len = render_nemochonk_prompt(m, prompt, None, None, None, true)
            .expect("prompt")
            .len();
        m.conversation_tokens
            .get(prompt_len..)
            .unwrap_or(&[])
            .to_vec()
    }

    #[test]
    #[ignore = "requires a gfx1151 GPU and the Nano HFQ (HIPFIRE_NEMOCHONK_HFQ)"]
    fn nemochonk_serves_a_prompt_gpu() {
        let path = std::env::var("HIPFIRE_NEMOCHONK_HFQ")
            .expect("HIPFIRE_NEMOCHONK_HFQ is not set; set it to the Nano HFQ path");
        let mut gpu = rdna_compute::Gpu::init().expect("Gpu::init");
        let mut m = hipfire_loader::load_model(
            &path,
            2048,
            None,
            None,
            None,
            None,
            1,
            hipfire_runtime::loader_api::SpecLoadCfg::default(),
            &mut gpu,
        )
        .expect("load nemochonk");
        hipfire_runtime::config::set_engine_loop_auto(true);
        let prompt = "What is the capital of France?";

        let generated = serve_committed(&mut m, &mut gpu, "nemochonk-gpu-1", prompt);
        assert!(!generated.is_empty(), "empty generated tokens");
        let text = m.tokenizer.as_ref().expect("tokenizer").decode(&generated);
        assert!(!text.trim().is_empty(), "empty decoded text: {text:?}");
        println!("nemochonk first response: {text}");

        let generated_again = serve_committed(&mut m, &mut gpu, "nemochonk-gpu-2", prompt);
        assert_eq!(
            generated, generated_again,
            "same request after reset must give same tokens"
        );
        let _ = hipfire_loader::unload_model(m, &mut gpu);
    }
}
