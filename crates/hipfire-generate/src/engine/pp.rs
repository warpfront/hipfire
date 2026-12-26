// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Explicit Qwen3.5 pipeline-parallel engine route.

use super::chatml::{ChatMl, ChatMlStream, Host};
use super::{drive, Emit, Exit, Finish, Forwards, Next, RequestRun, Verdict};
use crate::ar::GenerationRoute;
use hipfire_arch_qwen35::qwen35::{self, DeltaNetState, Qwen35ScratchSet, Qwen35Weights};
use hipfire_engine::emit::stage_terminal_tool_calls;
use hipfire_engine::terminal::{
    await_client_terminal_commit, check_abort, check_force_answer, think_continuation,
    ClientTerminalDecision,
};
use hipfire_loader::LoadedModel;
use hipfire_runtime::emit_text::currently_in_think;
use hipfire_runtime::llama::KvCache;
use hipfire_runtime::multi_gpu::Gpus;
use hipfire_runtime::sampler::{self, SamplerConfig};
use std::cell::{Cell, RefCell};
use std::io::{Stdout, Write};
use std::ops::Range;
use std::time::Instant;

pub(crate) struct Request<'a> {
    pub id: &'a str,
    pub prompt: &'a [u32],
    pub im_end: Option<u32>,
    pub newline: &'a [u32],
    pub started_in_think: bool,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: Option<u32>,
    pub min_p: Option<f32>,
    pub max_tokens: usize,
    pub repeat_penalty: f32,
    pub repeat_window: usize,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub budget_alert_at_tok: usize,
    pub budget_alert_text: &'a str,
    pub max_think_tokens: usize,
    pub tools: Option<&'a [serde_json::Value]>,
    pub seed: u32,
}

/// Run the opt-in route. `false` leaves the request on its existing PP loop.
pub(crate) fn run(
    model: &mut LoadedModel,
    gpu: &mut rdna_compute::Gpu,
    stdout: &mut Stdout,
    request: Request<'_>,
) -> bool {
    let config = hipfire_runtime::config::get();
    let bundle = model.qwen35();
    let qwen35_pp = model.pp > 1
        && model.ep.is_none()
        && model.speculator.is_none()
        && model.tokenizer.is_some()
        && bundle.is_some_and(|bundle| bundle.pp_scratch_set.is_some());
    let simple_request = !request.prompt.is_empty()
        && request.max_think_tokens == 0
        && !(request.budget_alert_at_tok > 0 && !request.budget_alert_text.is_empty())
        && config.max_total_think_tokens == 0
        && !request.tools.is_some_and(|tools| !tools.is_empty());
    let pp_devices = model.pp_gpus.as_ref().map_or(0, |gpus| gpus.devices.len());
    if !admits(
        config.engine_loop == Some(true),
        pp_devices,
        qwen35_pp,
        simple_request,
        request.max_tokens,
    ) {
        if config.engine_loop == Some(true) {
            let reason = if pp_devices <= 1 {
                "pipeline route requires multiple devices"
            } else if !qwen35_pp {
                "load lacks the supported Qwen3.5 pipeline state"
            } else if request.max_tokens == 0 {
                "max_tokens must be greater than zero"
            } else {
                "request uses features not admitted on the PP engine loop"
            };
            super::fell_back(request.id, super::Fallback::EngineToLegacy, reason);
        }
        return false;
    }

    let prompt_base = model.seq_pos;
    let started = Instant::now();
    let result = {
        let tokenizer = model
            .tokenizer
            .as_ref()
            .expect("admission checked tokenizer");
        let bundle = model
            .state
            .as_deref_mut()
            .and_then(|state| crate::common::qwen35_owner(state))
            .expect("admission checked Qwen3.5 state");
        let gpus = model.pp_gpus.as_mut().expect("admission checked PP mesh");
        let scratch = bundle
            .pp_scratch_set
            .as_ref()
            .expect("admission checked PP scratch");
        let output_device = gpus.output_device;
        let repeat_window = (scratch.per_device[output_device].repeat_buf.buf.size() / 4)
            .min(request.repeat_window.max(1));
        let prompt_len = prompt_base + request.prompt.len();
        let eos = [
            bundle.config.eos_token,
            request.im_end.unwrap_or(bundle.config.eos_token),
        ];
        let protocol = ChatMl {
            started_in_think: request.started_in_think,
            tools: false,
            stop: &[],
            min_tokens: 0,
            max_think_tokens: 0,
            eos: &eos,
            skip_eos_commit: false,
        };
        let backend = RefCell::new(PpBackend {
            gpus,
            weights: &bundle.weights,
            config: &bundle.config,
            kv: &mut bundle.kv_cache,
            dn: &mut bundle.dn_state,
            scratch,
            prompt: request.prompt,
            prompt_base,
            position: prompt_base,
            pending_token: None,
            prompt_done: None,
        });
        let streamed = RefCell::new(Vec::new());
        let force_answer_latched = Cell::new(false);
        let tool_call_pair = match (
            tokenizer.special_token_id("<tool_call>"),
            tokenizer.special_token_id("</tool_call>"),
        ) {
            (Some(open), Some(close)) => Some((open, close)),
            _ => None,
        };
        let think_pair = match (
            tokenizer.special_token_id("<think>"),
            tokenizer.special_token_id("</think>"),
        ) {
            (Some(open), Some(close)) => Some((open, close)),
            _ => None,
        };
        let attractor_pairs: Vec<(u32, u32)> =
            tool_call_pair.into_iter().chain(think_pair).collect();
        let think_open = tokenizer.special_token_id("<think>");
        let loop_guard = hipfire_runtime::loop_guard::LoopGuard::from_config(config);
        let sampler = SamplerConfig {
            temperature: request.temperature,
            top_p: request.top_p,
            repeat_penalty: request.repeat_penalty,
            repeat_window,
            presence_penalty: request.presence_penalty,
            frequency_penalty: request.frequency_penalty,
            blocked_tokens: Vec::new(),
            top_k: request.top_k,
            min_p: request.min_p,
        };
        let mut run = RequestRun::new(
            prompt_len,
            prompt_base,
            request.max_tokens,
            sampler,
            request.seed,
        )
        .with_generated_only_penalties(true);
        let stream = ChatMlStream::new(&protocol, request.id);
        let mut emitter = PpEmit {
            protocol,
            host: Host {
                id: request.id,
                out: stdout,
                conversation: &mut model.conversation_tokens,
                seq_pos: &mut model.seq_pos,
                tokenizer,
                prompt: request.prompt,
                t0: started,
            },
            stream,
            streamed: &streamed,
            backend: &backend,
            force_answer_latched: &force_answer_latched,
            force_close_queued: false,
            latch_gen_mark: None,
            post_latch_answer_budget: hipfire_config::developer_var(
                "HIPFIRE_POST_LATCH_ANSWER_TOKENS",
            )
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(768),
            loop_guard,
        };
        let mut forwards = PpForwards {
            backend: &backend,
            streamed: &streamed,
            force_answer_latched: &force_answer_latched,
            attractor_pairs: &attractor_pairs,
            think_open,
            vocab_size: bundle.config.vocab_size,
        };
        crate::ar::emit_generation_start(
            GenerationRoute::PipelineParallel,
            emitter.host.out,
            request.id,
            request.started_in_think,
        );
        let exit = drive(&mut run, &mut forwards, &mut emitter);
        // Legacy PP counts the committed EOT, unlike the usual engine metric.
        let generated = streamed.borrow().len();
        let prompt_done = backend.borrow().prompt_done;
        match exit {
            Exit::Finished(finish) => match emitter
                .stream
                .finish(emitter.host.out, finish == Finish::Length)
                .and_then(|terminal| {
                    if request.im_end.is_some()
                        && emitter.host.conversation.last().copied() == request.im_end
                    {
                        for &token in request.newline {
                            backend.borrow_mut().advance(token)?;
                            emitter.host.conversation.push(token);
                            *emitter.host.seq_pos += 1;
                        }
                    }
                    Ok(terminal)
                }) {
                Ok((finish_reason, tool_calls)) => {
                    let end = Instant::now();
                    let prefill_done = prompt_done.unwrap_or(end);
                    let prefill_ms = (prefill_done - started).as_secs_f64() * 1000.0;
                    let decode_ms = (end - prefill_done).as_secs_f64() * 1000.0;
                    let total_ms = (end - started).as_secs_f64() * 1000.0;
                    let rate = |tokens: usize, millis: f64| {
                        if millis > 0.0 {
                            tokens as f64 / (millis / 1000.0)
                        } else {
                            0.0
                        }
                    };
                    let mut done = crate::ar::qwen_ar_done_value(
                        request.id,
                        finish_reason,
                        generated,
                        rate(generated, total_ms),
                        request.prompt.len(),
                        prefill_ms,
                        rate(request.prompt.len(), prefill_ms),
                        rate(generated, decode_ms),
                        decode_ms,
                        prefill_ms,
                        0,
                    );
                    done["loop"] = "engine".into();
                    stage_terminal_tool_calls(&mut done, finish_reason, &tool_calls);
                    if await_client_terminal_commit(emitter.host.out, request.id, &done)
                        == ClientTerminalDecision::Commit
                    {
                        crate::ar::emit_generation_done_value(
                            GenerationRoute::PipelineParallel,
                            emitter.host.out,
                            &done,
                        );
                        LoopResult::Done
                    } else {
                        LoopResult::Cancelled(generated)
                    }
                }
                Err(error) => LoopResult::Failed(error),
            },
            Exit::Aborted => LoopResult::Cancelled(generated),
            Exit::Failed(error) => LoopResult::Failed(error),
        }
    };
    match result {
        LoopResult::Done => {}
        LoopResult::Cancelled(generated) => {
            let epilogue = crate::common::reset_mesh_request_state(model, Some(gpu));
            crate::common::emit_cancel_after_rollback_for_route(
                GenerationRoute::PipelineParallel,
                stdout,
                request.id,
                generated,
                &epilogue,
            );
        }
        LoopResult::Failed(error) => {
            let epilogue = crate::common::reset_mesh_request_state(model, Some(gpu));
            crate::common::emit_fail_closed_error_for_route(
                GenerationRoute::PipelineParallel,
                stdout,
                Some(request.id),
                &format!("pipeline-parallel engine: {error}"),
                "validation",
                false,
                &epilogue,
            );
            let _ = stdout.flush();
        }
    }
    true
}

enum LoopResult {
    Done,
    Cancelled(usize),
    Failed(String),
}

fn admits(
    explicit_engine: bool,
    pp_devices: usize,
    qwen35_pp: bool,
    supported_request: bool,
    max_tokens: usize,
) -> bool {
    explicit_engine && pp_devices > 1 && qwen35_pp && supported_request && max_tokens > 0
}

struct PpBackend<'a> {
    gpus: &'a mut Gpus,
    weights: &'a Qwen35Weights,
    config: &'a hipfire_arch_qwen35::qwen35::Qwen35Config,
    kv: &'a mut KvCache,
    dn: &'a mut DeltaNetState,
    scratch: &'a Qwen35ScratchSet,
    prompt: &'a [u32],
    prompt_base: usize,
    position: usize,
    pending_token: Option<u32>,
    prompt_done: Option<Instant>,
}

impl PpBackend<'_> {
    fn prefill(&mut self, rows: Range<usize>) -> Result<(usize, Vec<f32>), String> {
        if rows.start != self.position || rows.start < self.prompt_base {
            return Err(format!(
                "pipeline prompt epoch at {} but the model is at {}",
                rows.start, self.position
            ));
        }
        let start = rows.start - self.prompt_base;
        let end = rows.end - self.prompt_base;
        let tokens = self
            .prompt
            .get(start..end)
            .ok_or_else(|| "pipeline prompt epoch is outside the rendered prompt".to_string())?;
        qwen35::forward_prefill_batch_multi(
            self.gpus,
            self.weights,
            self.config,
            tokens,
            rows.start,
            self.kv,
            self.dn,
            self.scratch,
        )
        .map_err(|error| error.to_string())?;
        self.position = rows.end;
        self.prompt_done = Some(Instant::now());
        let output = self.gpus.output_device;
        let _ = self.gpus.devices[output].bind_thread();
        let logits = self.gpus.devices[output]
            .download_f32(&self.scratch.per_device[output].logits)
            .map_err(|error| error.to_string())?;
        Ok((rows.end, logits))
    }

    fn forward_token(&mut self, token: u32) -> Result<(), String> {
        if self.pending_token.is_some() {
            return Err("pipeline decode output was not consumed".into());
        }
        self.advance(token)?;
        self.pending_token = Some(token);
        Ok(())
    }

    fn advance(&mut self, token: u32) -> Result<(), String> {
        qwen35::forward_scratch_multi(
            self.gpus,
            self.weights,
            self.config,
            token,
            self.position,
            self.kv,
            self.dn,
            self.scratch,
        )
        .map_err(|error| error.to_string())?;
        self.position += 1;
        Ok(())
    }

    fn decode(&mut self, token: Option<u32>, top1: bool) -> Result<(u32, Next), String> {
        let ran = self
            .pending_token
            .take()
            .ok_or_else(|| "pipeline decode has no preceding forward".to_string())?;
        if token != Some(ran) {
            return Err("pipeline decode token differs from its forward".into());
        }
        let output = self.gpus.output_device;
        let _ = self.gpus.devices[output].bind_thread();
        if top1 {
            let next = self.gpus.devices[output]
                .argmax_f32(
                    &self.scratch.per_device[output].logits,
                    self.config.vocab_size,
                )
                .map_err(|error| error.to_string())?;
            return Ok((ran, Next::Top1(next)));
        }
        let logits = self.gpus.devices[output]
            .download_f32(&self.scratch.per_device[output].logits)
            .map_err(|error| error.to_string())?;
        Ok((ran, Next::Logits(logits)))
    }

    fn decode_with_blocks(
        &mut self,
        token: Option<u32>,
        top1: bool,
        blocked: &[u32],
    ) -> Result<(u32, Next), String> {
        if blocked.is_empty() {
            return self.decode(token, top1);
        }
        let ran = self
            .pending_token
            .take()
            .ok_or_else(|| "pipeline decode has no preceding forward".to_string())?;
        if token != Some(ran) {
            return Err("pipeline decode token differs from its forward".into());
        }
        let output = self.gpus.output_device;
        let _ = self.gpus.devices[output].bind_thread();
        let mut logits = self.gpus.devices[output]
            .download_f32(&self.scratch.per_device[output].logits)
            .map_err(|error| error.to_string())?;
        for &blocked in blocked {
            if let Some(logit) = logits.get_mut(blocked as usize) {
                *logit = f32::NEG_INFINITY;
            }
        }
        Ok((ran, Next::Logits(logits)))
    }
}

struct PpForwards<'a, 'b> {
    backend: &'a RefCell<PpBackend<'b>>,
    streamed: &'a RefCell<Vec<u32>>,
    force_answer_latched: &'a Cell<bool>,
    attractor_pairs: &'a [(u32, u32)],
    think_open: Option<u32>,
    vocab_size: usize,
}

impl Forwards for PpForwards<'_, '_> {
    fn prefill(&mut self, rows: Range<usize>) -> Result<(usize, Option<Vec<f32>>), String> {
        self.backend
            .borrow_mut()
            .prefill(rows)
            .map(|(end, logits)| (end, Some(logits)))
    }

    fn decode(&mut self, token: Option<u32>, top1: bool) -> Result<(u32, Next), String> {
        let history = self.streamed.borrow();
        let mut blocked = Vec::new();
        sampler::collect_unclosed_attractor_blocks(
            &history,
            self.attractor_pairs,
            20,
            2,
            &mut blocked,
        );
        if self.force_answer_latched.get() {
            if let Some(token) = self.think_open {
                blocked.push(token);
            }
        }
        let result = self
            .backend
            .borrow_mut()
            .decode_with_blocks(token, top1, &blocked);
        if let Ok((_, Next::Logits(logits))) = &result {
            debug_assert_eq!(logits.len(), self.vocab_size);
        }
        result
    }
}

struct PpEmit<'a, 'b> {
    protocol: ChatMl<'a>,
    host: Host<'a>,
    stream: ChatMlStream,
    streamed: &'b RefCell<Vec<u32>>,
    backend: &'b RefCell<PpBackend<'a>>,
    force_answer_latched: &'b Cell<bool>,
    force_close_queued: bool,
    latch_gen_mark: Option<usize>,
    post_latch_answer_budget: usize,
    loop_guard: hipfire_runtime::loop_guard::LoopGuard,
}

impl Emit for PpEmit<'_, '_> {
    fn commit_prompt(&mut self) {
        *self.host.seq_pos = self.host.prompt.len() + self.backend.borrow().prompt_base;
        self.host.conversation.extend_from_slice(self.host.prompt);
    }

    fn emit(&mut self, token: u32) -> Result<(Verdict, Vec<u32>), String> {
        // The PP route writes KV before it publishes a token. Keep that order
        // while the shared driver owns token classification and accounting.
        self.backend.borrow_mut().forward_token(token)?;
        let mut streamed = self.streamed.borrow_mut();
        let (verdict, mut close) = self.stream.emit_with_pos(
            &self.protocol,
            &mut self.host,
            &mut streamed,
            token,
            true,
        )?;
        if verdict != Verdict::Continue {
            return Ok((verdict, close));
        }
        if check_force_answer(self.host.id) {
            self.force_answer_latched.set(true);
            self.latch_gen_mark = Some(streamed.len());
        }
        if let Some(mark) = self.latch_gen_mark {
            if streamed.len().saturating_sub(mark) >= self.post_latch_answer_budget {
                return Ok((Verdict::Stop, Vec::new()));
            }
        }
        if self.force_answer_latched.get() {
            let raw = self.host.tokenizer.decode_bytes(&streamed);
            let in_think = currently_in_think(
                std::str::from_utf8(&raw).unwrap_or(""),
                self.protocol.started_in_think,
            );
            if in_think && !self.force_close_queued && close.is_empty() {
                close = self.host.tokenizer.encode(&think_continuation());
                self.force_close_queued = true;
            } else if !in_think {
                self.force_close_queued = false;
            }
        }
        if close.is_empty() {
            if let Some(hipfire_runtime::loop_guard::StopReason::NgramRepeat { count, .. }) =
                self.loop_guard.check(&streamed)
            {
                let window_len = self.loop_guard.window_len(streamed.len());
                let _ = writeln!(
                    self.host.out,
                    r#"{{"type":"info","id":"{}","message":"ngram loop detected (4gram repeated {}× in last {} tokens) — forcing EOS"}}"#,
                    self.host.id, count, window_len
                );
                let _ = self.host.out.flush();
                return Ok((Verdict::Stop, Vec::new()));
            }
        }
        Ok((verdict, close))
    }

    fn history(&self) -> &[u32] {
        self.host.conversation
    }

    fn aborted(&self) -> bool {
        check_abort(self.host.id)
    }

    fn window_cap(&self) -> Option<usize> {
        self.stream.window_cap(self.protocol.started_in_think)
    }
}

#[cfg(test)]
mod tests {
    use super::admits;

    #[test]
    fn pp_engine_requires_explicit_opt_in_and_supported_mesh_request() {
        assert!(admits(true, 2, true, true, 1));
        assert!(!admits(false, 2, true, true, 1));
        assert!(!admits(true, 1, true, true, 1));
        assert!(!admits(true, 2, false, true, 1));
        assert!(!admits(true, 2, true, false, 1));
        assert!(!admits(true, 2, true, true, 0));
    }
}
