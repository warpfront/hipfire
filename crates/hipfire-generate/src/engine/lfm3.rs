// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

use super::chatml::{Finished, Host, ProtocolEmit, WireProtocol};
use super::{DoneMetrics, Emit, Fallback, Verdict};
use crate::ar::GenerationRoute;
use crate::lfm3::Lfm3ToolRoute;
use hipfire_engine::emit::emit_visible_token;
use hipfire_engine::terminal::check_abort;
use hipfire_loader::{AsstTurnCache, LoadedModel};
use hipfire_runtime::sampler::SamplerConfig;
use hipfire_runtime::stop_sequence::StopMatcher;
use hipfire_runtime::tokenizer::TokenTextStream;
use std::io::{Stdout, Write};

/// LFM3 text's legacy-contract wire behavior: the template owns think
/// framing, tools use the vendor XML router, and stops apply only to prose.
pub struct Lfm3Wire<'a> {
    pub eos: &'a [u32],
    pub stop: &'a [String],
    pub tools: bool,
    pub started_in_think: bool,
}

impl WireProtocol for Lfm3Wire<'_> {
    fn started_in_think(&self) -> bool {
        self.started_in_think
    }

    fn open<'a>(&'a self, host: Host<'a>) -> Box<dyn ProtocolEmit + 'a> {
        Box::new(Lfm3Emit {
            host,
            eos: self.eos,
            stream: Lfm3Stream::new(self.stop, self.tools),
        })
    }

    fn stamp_done(&self, done: &mut serde_json::Value, metrics: &DoneMetrics) {
        done["tok_s"] = done["decode_tok_s"].clone();
        done["total_ms"] = ((metrics.total_ms * 10.0).round() / 10.0).into();
    }
}

/// One LFM3 text response stream, shared with the engine's stop and terminal
/// state machine.
pub struct Lfm3Stream {
    text: TokenTextStream,
    stop: StopMatcher,
    tools: Option<Lfm3ToolRoute>,
    generated: usize,
}

impl Lfm3Stream {
    pub fn new(stop: &[String], tools: bool) -> Self {
        Self {
            text: TokenTextStream::new(),
            stop: StopMatcher::new(stop),
            tools: Some(Lfm3ToolRoute::new(tools)),
            generated: 0,
        }
    }

    fn emit_parts(&mut self, out: &mut Stdout, id: &str, parts: Vec<String>) -> bool {
        for part in parts {
            if self.stop.matched() {
                break;
            }
            let visible = self.stop.push(&part);
            if !visible.is_empty() {
                emit_visible_token(out, id, visible.as_ref());
            }
        }
        self.stop.matched()
    }

    /// EOS and stop tokens are not committed by the legacy LFM3 text loop.
    pub fn emit(
        &mut self,
        eos: &[u32],
        host: &mut Host<'_>,
        token: u32,
    ) -> Result<(Verdict, Vec<u32>), String> {
        if eos.contains(&token) {
            return Ok((Verdict::Eos, Vec::new()));
        }
        let raw = host.tokenizer.decode_bytes(&[token]);
        if matches!(raw.as_slice(), b"" | b"</s>" | b"<|im_end|>") {
            return Ok((Verdict::Eos, Vec::new()));
        }

        let fragment = self.text.push_bytes(&raw);
        let parts = match self
            .tools
            .as_mut()
            .expect("LFM3 stream finishes once")
            .push(&fragment)
        {
            Ok(parts) => parts,
            Err(()) => return Ok((Verdict::Eos, Vec::new())),
        };
        if self.emit_parts(host.out, host.id, parts) {
            return Ok((Verdict::Eos, Vec::new()));
        }

        host.conversation.push(token);
        *host.seq_pos += 1;
        crate::common::emit_committed_event(
            host.out,
            host.id,
            token,
            self.generated,
            host.t0.elapsed().as_millis() as u64,
        );
        self.generated += 1;
        Ok((Verdict::Continue, Vec::new()))
    }

    pub fn finish(&mut self, out: &mut Stdout, id: &str, length: bool) -> Finished {
        let mut tools = self.tools.take().expect("LFM3 stream finishes once");
        let tail = crate::lfm3::flush_text_stream(&mut self.text, &mut tools);
        self.emit_parts(out, id, tail);
        self.emit_parts(out, id, tools.finish());

        if !self.stop.matched() && tools.error().is_none() {
            let tail = self.stop.finish();
            if !tail.is_empty() {
                emit_visible_token(out, id, &tail);
            }
        }
        let (finish_reason, calls) = tools.terminal(length).map_err(|detail| {
            (
                format!("lfm_ar engine: malformed tool protocol: {detail}"),
                "validation",
            )
        })?;
        hipfire_engine::emit::emit_tool_calls_event(out, id, &calls);
        let _ = out.flush();
        Ok((finish_reason, calls))
    }
}

struct Lfm3Emit<'a> {
    host: Host<'a>,
    eos: &'a [u32],
    stream: Lfm3Stream,
}

impl Emit for Lfm3Emit<'_> {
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

impl ProtocolEmit for Lfm3Emit<'_> {
    fn finish(&mut self, length: bool) -> Finished {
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

/// Run LFM3 text AR on the engine only when `generation.engine_loop = engine`.
/// `false` leaves the request to the unchanged legacy text/VL/audio dispatch.
#[allow(clippy::too_many_arguments)]
pub fn try_run_lfm3_engine(
    m: &mut LoadedModel,
    gpu: &mut rdna_compute::Gpu,
    stdout: &mut Stdout,
    id: &str,
    prompt: &str,
    system_prompt: Option<&str>,
    temp: f32,
    top_p: f32,
    max_tokens: usize,
    enable_thinking: bool,
    tools: Option<&[serde_json::Value]>,
    messages_history: Option<&[hipfire_runtime::prompt_frame::Message]>,
    stop: &[String],
    request_seed: u32,
) -> bool {
    let Some(tokenizer) = m.tokenizer.as_ref() else {
        return false;
    };
    let (prompt_tokens, started_in_think) = crate::lfm3::render_lfm3_prompt(
        tokenizer,
        m.chat_template.as_deref(),
        prompt,
        system_prompt,
        enable_thinking,
        tools,
        messages_history,
    );
    if prompt_tokens.is_empty() {
        return false;
    }
    let Some(eos_tok) = m.lfm3().map(|bundle| bundle.eos_tok) else {
        return false;
    };
    let eos = crate::lfm3::text_eos(tokenizer, eos_tok);
    let protocol = Lfm3Wire {
        eos: &eos,
        stop,
        tools: tools.is_some_and(|tools| !tools.is_empty()),
        started_in_think,
    };
    let request = super::run::Request {
        sampler: SamplerConfig {
            temperature: temp,
            top_p,
            ..SamplerConfig::greedy()
        },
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

/// Render a batched LFM3 text request with the same template path as the
/// singleton route.
pub fn render_request(
    m: &LoadedModel,
    req: &hipfire_engine::scheduler::BatchPendingRequest,
) -> Result<(Vec<u32>, bool), (String, &'static str)> {
    if req.max_tokens == 0 {
        return Err(("max_tokens must be > 0".into(), "validation"));
    }
    let tokenizer = m
        .tokenizer
        .as_ref()
        .ok_or_else(|| ("tokenizer not loaded".into(), "validation"))?;
    let msg = &req.original_msg;
    let prompt = hipfire_runtime::tokenizer::maybe_normalize_prompt(
        msg.get("prompt")
            .and_then(|value| value.as_str())
            .unwrap_or("Hello"),
    );
    let history = hipfire_engine::prompt::parse_generate_messages(msg)
        .map_err(|error| (format!("invalid messages field: {error}"), "validation"))?;
    Ok(crate::lfm3::render_lfm3_prompt(
        tokenizer,
        m.chat_template.as_deref(),
        &prompt,
        msg.get("system").and_then(|value| value.as_str()),
        super::gemma::enable_thinking(req),
        None, // Requests with tools stay on the singleton route.
        history.as_deref(),
    ))
}

/// Build the LFM3 text lane's EOS and stream policy from its request.
pub fn lane_wire(
    m: &LoadedModel,
    req: &hipfire_engine::scheduler::BatchPendingRequest,
) -> Result<(Vec<u32>, Lfm3Stream), (String, &'static str)> {
    let tokenizer = m
        .tokenizer
        .as_ref()
        .ok_or_else(|| ("tokenizer not loaded".into(), "validation"))?;
    let eos_tok = m
        .lfm3()
        .map(|bundle| bundle.eos_tok)
        .ok_or_else(|| ("LFM3 bundle missing on engine lane".into(), "validation"))?;
    let stop = hipfire_runtime::stop_sequence::parse_stop_field(req.original_msg.get("stop"))
        .map_err(|error| (error.to_string(), "validation"))?;
    Ok((
        crate::lfm3::text_eos(tokenizer, eos_tok),
        Lfm3Stream::new(&stop, false),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use hipfire_runtime::tokenizer::Tokenizer;
    use serde_json::json;
    use std::time::Instant;

    fn test_tokenizer() -> Tokenizer {
        let tokenizer = json!({
            "model": {
                "type": "BPE",
                "vocab": {"<unk>": 0, "STOP": 1, "hello": 2},
                "merges": []
            },
            "added_tokens": [
                {"id": 10, "content": "<|im_end|>", "special": true},
                {"id": 11, "content": "<|im_start|>", "special": true}
            ]
        });
        Tokenizer::from_hf_json(&tokenizer.to_string()).expect("test tokenizer")
    }

    #[test]
    fn rendered_template_controls_think_and_synthesized_history() {
        let tokenizer = test_tokenizer();
        let template = concat!(
            "{% for message in messages %}<|im_start|>{{ message.role }}\n",
            "{{ message.content }}<|im_end|>\n{% endfor %}",
            "<|im_start|>assistant\n{% if enable_thinking %}<think>{% endif %}"
        );
        let (thinking, started) = crate::lfm3::render_lfm3_prompt(
            &tokenizer,
            Some(template),
            "hello",
            Some("system"),
            true,
            Some(&[]),
            None,
        );
        let history = [
            hipfire_runtime::prompt_frame::Message {
                role: hipfire_runtime::prompt_frame::Role::System,
                content: "system".to_string(),
                reasoning_content: None,
                name: None,
                rendered_name: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
                tool_plan: String::new(),
            },
            hipfire_runtime::prompt_frame::Message {
                role: hipfire_runtime::prompt_frame::Role::User,
                content: "hello".to_string(),
                reasoning_content: None,
                name: None,
                rendered_name: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
                tool_plan: String::new(),
            },
        ];
        let frame = hipfire_runtime::prompt_frame::JinjaChatFrame {
            tokenizer: &tokenizer,
            template,
            system: Some("system"),
            user: "hello",
            enable_thinking: true,
            bos_token: None,
            reasoning_strength: None,
            reasoning_effort: None,
        };
        let expected = frame
            .render_messages(&history, Some(&[]), None)
            .expect("render expected LFM3 template");
        assert_eq!(thinking, tokenizer.encode(&expected));
        assert_eq!(
            started,
            hipfire_engine::emit::render_tail_opens_think(&expected)
        );
        assert!(started);
        assert!(!thinking.is_empty());

        let (_, started_without_thinking) = crate::lfm3::render_lfm3_prompt(
            &tokenizer,
            Some(template),
            "hello",
            None,
            false,
            None,
            None,
        );
        assert!(!started_without_thinking);
    }

    #[test]
    fn lane_renderer_uses_the_singleton_lfm3_prompt_contract() {
        let _lock = crate::ar::generation_test_lock();
        let id = "lfm3-lane-render";
        let attempt_id = 98_105;
        let admission =
            hipfire_engine::terminal::batch_announce_terminal(id, attempt_id).expect("admission");
        let tokenizer = test_tokenizer();
        let template = concat!(
            "{% for message in messages %}<|im_start|>{{ message.role }}\n",
            "{{ message.content }}<|im_end|>\n{% endfor %}",
            "<|im_start|>assistant\n{% if enable_thinking %}<think>{% endif %}"
        );
        let model = LoadedModel::skeleton(
            26,
            tokenizer,
            4096,
            4096,
            String::new(),
            Some(template.to_string()),
            None,
        );
        let original_msg = json!({
            "prompt": "hello",
            "system": "fallback system",
            "thinking_enabled": true,
            "messages": [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "hello"}
            ]
        });
        let req = hipfire_engine::scheduler::BatchPendingRequest {
            key: hipfire_engine::terminal::AttemptKey::new(id, attempt_id),
            admission,
            original_msg: original_msg.clone(),
            prompt: "hello".to_string(),
            prompt_tokens: Vec::new(),
            started_in_think: false,
            system: Some("fallback system".to_string()),
            assistant_prefix: hipfire_runtime::prompt_frame::AssistantPrefix::Plain,
            max_think_tokens: 0,
            max_tokens: 4,
            client_seed: None,
            sampling: hipfire_engine::scheduler::BatchSampling {
                temp: 0.0,
                top_p: 1.0,
                top_k: None,
                min_p: None,
                repeat_penalty: 1.0,
                presence_penalty: 0.0,
                frequency_penalty: 0.0,
                repeat_window: 0,
            },
        };
        let history =
            hipfire_engine::prompt::parse_generate_messages(&original_msg).expect("valid messages");
        let expected = crate::lfm3::render_lfm3_prompt(
            model.tokenizer.as_ref().expect("tokenizer"),
            model.chat_template.as_deref(),
            "hello",
            Some("fallback system"),
            true,
            None,
            history.as_deref(),
        );
        assert_eq!(render_request(&model, &req).expect("lane render"), expected);
        assert!(expected.1);
        // A multi-turn history and a bare prompt with a `system` field keep
        // the singleton's distinct renders.
        let mut req = req;
        for msg in [
            json!({"prompt": "hello", "messages": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "hello"},
                {"role": "user", "content": "hello"}
            ]}),
            json!({"prompt": "hello", "system": "hello"}),
        ] {
            req.original_msg = msg;
            let msg = &req.original_msg;
            let history =
                hipfire_engine::prompt::parse_generate_messages(msg).expect("valid messages");
            let expected = crate::lfm3::render_lfm3_prompt(
                model.tokenizer.as_ref().expect("tokenizer"),
                model.chat_template.as_deref(),
                "hello",
                msg.get("system").and_then(|value| value.as_str()),
                super::super::gemma::enable_thinking(&req),
                None,
                history.as_deref(),
            );
            assert_eq!(render_request(&model, &req).expect("lane render"), expected);
        }
        hipfire_engine::terminal::batch_clear_terminal(id, attempt_id);
    }

    #[test]
    fn eos_and_stop_tokens_are_not_committed() {
        let tokenizer = test_tokenizer();
        let mut out = std::io::stdout();
        let mut conversation = Vec::new();
        let mut seq_pos = 0;
        let prompt = [];
        let mut host = Host {
            id: "lfm3-test",
            out: &mut out,
            conversation: &mut conversation,
            seq_pos: &mut seq_pos,
            tokenizer: &tokenizer,
            prompt: &prompt,
            t0: Instant::now(),
        };
        let stops = vec!["STOP".to_string()];
        let eos = [10];
        let mut stream = Lfm3Stream::new(&stops, false);

        assert_eq!(stream.emit(&eos, &mut host, 10).unwrap().0, Verdict::Eos);
        assert_eq!(stream.emit(&eos, &mut host, 1).unwrap().0, Verdict::Eos);
        assert!(host.conversation.is_empty());
        assert_eq!(*host.seq_pos, 0);
        assert_eq!(stream.finish(host.out, host.id, false).unwrap().0, "stop");
    }

    #[test]
    fn visible_token_is_committed_to_history() {
        let tokenizer = test_tokenizer();
        let mut out = std::io::stdout();
        let mut conversation = Vec::new();
        let mut seq_pos = 0;
        let prompt = [];
        let mut host = Host {
            id: "lfm3-visible",
            out: &mut out,
            conversation: &mut conversation,
            seq_pos: &mut seq_pos,
            tokenizer: &tokenizer,
            prompt: &prompt,
            t0: Instant::now(),
        };
        let mut stream = Lfm3Stream::new(&[], false);
        assert_eq!(stream.emit(&[], &mut host, 2).unwrap().0, Verdict::Continue);
        assert_eq!(host.conversation.as_slice(), &[2u32]);
        assert_eq!(*host.seq_pos, 1);
        assert_eq!(stream.finish(host.out, host.id, false).unwrap().0, "stop");
    }
}
