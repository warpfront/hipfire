// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! RequestRun adapter for Raon's pipeline-parallel carrier forwards.

use crate::ar::{
    emit_active_route_done_value, emit_engine_cancel, emit_generation_start, GenerationRoute,
};
use crate::common::{emit_fail_closed_error, RollbackEpilogue, UNATTESTED_CANCEL_MESSAGE};
use crate::engine::chatml::{Host, ProtocolEmit, WireProtocol};
use crate::engine::run::{Outcome, Request};
use crate::engine::{
    admit_budget, drive, DoneMetrics, Emit, Exit, Finish, Forwards, Next, RequestRun, Verdict,
};
use hipfire_arch_raon::RaonMeshModel;
use hipfire_engine::emit::{emit_active_attempt_error, stage_terminal_tool_calls};
use hipfire_engine::terminal::{await_client_terminal_commit, ClientTerminalDecision};
use hipfire_loader::{AsstTurnCache, LoadedModel};
use hipfire_runtime::multi_gpu::Gpus;
use std::any::Any;
use std::io::Stdout;
use std::ops::Range;
use std::time::Instant;

pub(super) fn run_pp(
    loaded: &mut LoadedModel,
    stdout: &mut Stdout,
    id: &str,
    route: GenerationRoute,
    prompt: &[u32],
    protocol: &dyn WireProtocol,
    request: Request,
) -> Outcome {
    if route != GenerationRoute::RaonAr {
        return Outcome::Declined("Raon PP serves only its AR route".into());
    }
    if request.spec.is_some() {
        return Outcome::Declined("Raon PP keeps speculative requests on the legacy loop".into());
    }
    if loaded.speculator.is_some() {
        return Outcome::Declined("a speculator is attached".into());
    }
    if loaded.tokenizer.is_none() {
        return Outcome::Declined("the model has no tokenizer".into());
    }

    let context_fit = request.context_fit;
    let budget = match admit_budget(
        prompt.len(),
        request.max_tokens,
        loaded.max_seq,
        |n, used, cap| {
            if context_fit {
                n.min(cap.saturating_sub(used))
            } else {
                crate::common::fit_max_tokens(n, used, cap)
            }
        },
    ) {
        Ok(budget) => budget,
        Err(message) => {
            let class = if request.max_tokens == 0 {
                "validation"
            } else {
                "context_length"
            };
            emit_active_attempt_error(stdout, Some(id), &message, class, false, false);
            return Outcome::Served;
        }
    };

    let LoadedModel {
        state,
        pp_gpus,
        tokenizer,
        seq_pos,
        conversation_tokens,
        asst_turn_cache,
        ..
    } = loaded;
    let Some(mesh) = state
        .as_deref_mut()
        .and_then(|state| (state as &mut dyn Any).downcast_mut::<RaonMeshModel>())
    else {
        return Outcome::Declined("the model has no Raon pipeline mesh".into());
    };
    let Some(gpus) = pp_gpus.as_mut() else {
        return Outcome::Declined("the Raon pipeline mesh has no device owner".into());
    };
    let Some(tokenizer) = tokenizer.as_ref() else {
        unreachable!("tokenizer checked above");
    };
    let vocab = mesh.dims().2;

    let t0 = Instant::now();
    let mut emitter = TimedEmitter {
        inner: protocol.open(Host {
            id,
            out: stdout,
            conversation: conversation_tokens,
            seq_pos,
            tokenizer,
            prompt,
            t0,
        }),
        first_commit: None,
    };
    emitter.clear_history();
    if !request.opened {
        emit_generation_start(route, emitter.out(), id, protocol.started_in_think());
    }

    let mut run = RequestRun::new(prompt.len(), 0, budget, request.sampler, request.seed)
        .with_generated_only_penalties(request.generated_only_penalties);
    let (exit, prompt_done) = {
        let mut forwards = RaonPpForwards {
            mesh: &mut *mesh,
            gpus: &mut *gpus,
            prompt,
            vocab,
            reset: false,
            prompt_done: None,
        };
        let exit = drive(&mut run, &mut forwards, &mut emitter);
        (exit, forwards.prompt_done)
    };

    let finish = match exit {
        Exit::Finished(finish) => finish,
        Exit::Aborted => {
            rollback(
                mesh,
                gpus,
                asst_turn_cache,
                &mut emitter,
                route,
                id,
                run.generated(),
                None,
            );
            return Outcome::Served;
        }
        Exit::Failed(error) => {
            rollback(
                mesh,
                gpus,
                asst_turn_cache,
                &mut emitter,
                route,
                id,
                run.generated(),
                Some(error),
            );
            return Outcome::Served;
        }
    };
    let (finish_reason, tool_calls) = match emitter.finish(finish == Finish::Length) {
        Ok(terminal) => terminal,
        Err(error) => {
            rollback(
                mesh,
                gpus,
                asst_turn_cache,
                &mut emitter,
                route,
                id,
                run.generated(),
                Some(error),
            );
            return Outcome::Served;
        }
    };
    let end = Instant::now();
    let prompt_done = prompt_done.unwrap_or(end);
    let millis = |d: std::time::Duration| d.as_secs_f64() * 1000.0;
    let metrics = DoneMetrics {
        prompt_tokens: prompt.len(),
        cached_tokens: 0,
        generated: run.generated(),
        prefill_ms: millis(prompt_done - t0),
        ttft_ms: millis(emitter.first_commit.unwrap_or(prompt_done) - t0),
        decode_ms: millis(end - prompt_done),
        total_ms: millis(end - t0),
    };
    let mut done = metrics.done_value(id, finish_reason);
    protocol.stamp_done(&mut done, &metrics);
    stage_terminal_tool_calls(&mut done, finish_reason, &tool_calls);
    if await_client_terminal_commit(emitter.out(), id, &done) != ClientTerminalDecision::Commit {
        rollback(
            mesh,
            gpus,
            asst_turn_cache,
            &mut emitter,
            route,
            id,
            run.generated(),
            None,
        );
        return Outcome::Served;
    }
    emitter.commit_turn(asst_turn_cache);
    emit_active_route_done_value(emitter.out(), &done);
    Outcome::Served
}

struct RaonPpForwards<'a> {
    mesh: &'a mut RaonMeshModel,
    gpus: &'a mut Gpus,
    prompt: &'a [u32],
    vocab: usize,
    reset: bool,
    prompt_done: Option<Instant>,
}

impl RaonPpForwards<'_> {
    fn top1(&mut self) -> Result<u32, String> {
        let logits = self.mesh.logits();
        let gpu = self
            .gpus
            .devices
            .last_mut()
            .ok_or_else(|| "Raon PP has no output device".to_string())?;
        gpu.bind_thread().map_err(|error| error.to_string())?;
        rdna_compute::tensor_ops::argmax_f32_host_stream_ordered(
            gpu,
            &logits.sub_offset(0, self.vocab),
        )
        .map_err(|error| format!("raon logits argmax failed: {error}"))
    }
}

impl Forwards for RaonPpForwards<'_> {
    fn prefill(&mut self, rows: Range<usize>) -> Result<(usize, Option<Vec<f32>>), String> {
        if !self.reset {
            self.mesh.reset(self.gpus)?;
            self.reset = true;
        }
        let end = next_prefill_end(rows.start, rows.end, self.mesh.prefill_chunk_rows());
        if end == rows.start {
            return Err("Raon PP prefill chunk size must be > 0".into());
        }
        self.mesh
            .prefill(self.gpus, &self.prompt[rows.start..end])?;
        let logits = if end == self.prompt.len() {
            self.prompt_done = Some(Instant::now());
            Some(self.mesh.download_logits(self.gpus)?)
        } else {
            None
        };
        Ok((end, logits))
    }

    fn decode(&mut self, token: Option<u32>, top1: bool) -> Result<(u32, Next), String> {
        let token = match token {
            Some(token) => token,
            None => self.top1()?,
        };
        self.mesh.decode_step(self.gpus, token)?;
        let next = if top1 {
            Next::Top1(self.top1()?)
        } else {
            Next::Logits(self.mesh.download_logits(self.gpus)?)
        };
        Ok((token, next))
    }
}

fn next_prefill_end(start: usize, stop: usize, chunk_rows: usize) -> usize {
    start.saturating_add(chunk_rows).min(stop)
}

struct TimedEmitter<'a> {
    inner: Box<dyn ProtocolEmit + 'a>,
    first_commit: Option<Instant>,
}

impl Emit for TimedEmitter<'_> {
    fn commit_prompt(&mut self) {
        self.inner.commit_prompt();
    }

    fn emit(&mut self, token: u32) -> Result<(Verdict, Vec<u32>), String> {
        let (verdict, close) = self.inner.emit(token)?;
        if verdict != Verdict::Eos && self.first_commit.is_none() {
            self.first_commit = Some(Instant::now());
        }
        Ok((verdict, close))
    }

    fn history(&self) -> &[u32] {
        self.inner.history()
    }

    fn aborted(&self) -> bool {
        self.inner.aborted()
    }

    fn window_cap(&self) -> Option<usize> {
        self.inner.window_cap()
    }

    fn holds_first(&self) -> bool {
        self.inner.holds_first()
    }
}

impl ProtocolEmit for TimedEmitter<'_> {
    fn finish(
        &mut self,
        length: bool,
    ) -> Result<(&'static str, Vec<hipfire_runtime::prompt_frame::ToolCall>), String> {
        self.inner.finish(length)
    }

    fn out(&mut self) -> &mut Stdout {
        self.inner.out()
    }

    fn clear_history(&mut self) {
        self.inner.clear_history();
    }

    fn commit_turn(&mut self, cache: &mut AsstTurnCache) {
        self.inner.commit_turn(cache);
    }
}

fn rollback(
    mesh: &mut RaonMeshModel,
    gpus: &mut Gpus,
    cache: &mut AsstTurnCache,
    emitter: &mut dyn ProtocolEmit,
    route: GenerationRoute,
    id: &str,
    generated: usize,
    error: Option<String>,
) {
    emitter.clear_history();
    cache.clear();
    let epilogue = match mesh.reset(gpus) {
        Ok(()) => RollbackEpilogue {
            rolled_back: true,
            context: None,
        },
        Err(error) => RollbackEpilogue {
            rolled_back: false,
            context: Some(error),
        },
    };
    match error {
        Some(error) => emit_fail_closed_error(
            emitter.out(),
            Some(id),
            &format!("{} engine: {error}", route.name()),
            "gpu",
            false,
            &epilogue,
        ),
        None if epilogue.rolled_back => {
            emit_engine_cancel(route, emitter.out(), id, generated);
        }
        None => emit_fail_closed_error(
            emitter.out(),
            Some(id),
            UNATTESTED_CANCEL_MESSAGE,
            "validation",
            false,
            &epilogue,
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::{next_prefill_end, RequestRun};
    use crate::engine::{Finish, Next, Verdict, Work};
    use hipfire_runtime::sampler::SamplerConfig;

    #[test]
    fn request_run_steps_raon_pp_prefill_by_mesh_chunk() {
        let mut run = RequestRun::new(5, 0, 3, SamplerConfig::greedy(), 1);
        let Work::Prefill { rows } = run.next_work() else {
            panic!("request should start with prefill");
        };
        let end = next_prefill_end(rows.start, rows.end, 2);
        assert_eq!(end, 2);
        run.apply_prefill(end, None, &[]).expect("first chunk");

        let Work::Prefill { rows } = run.next_work() else {
            panic!("request should continue prefill");
        };
        let end = next_prefill_end(rows.start, rows.end, 2);
        assert_eq!(end, 4);
        run.apply_prefill(end, None, &[]).expect("second chunk");

        let Work::Prefill { rows } = run.next_work() else {
            panic!("request should finish prefill");
        };
        let end = next_prefill_end(rows.start, rows.end, 2);
        assert_eq!(end, 5);
        run.apply_prefill(end, Some(vec![0.0, 1.0]), &[])
            .expect("last chunk logits");
        assert_eq!(run.next_work(), Work::Decode { token: Some(1) });
        run.apply_decode(Next::Top1(0), Verdict::Continue, &[], &[]);
        assert_eq!(run.next_work(), Work::Decode { token: Some(0) });
        run.apply_decode(Next::Top1(0), Verdict::Continue, &[], &[]);
        run.apply_decode(Next::Top1(0), Verdict::Continue, &[], &[]);
        assert_eq!(run.next_work(), Work::Done(Finish::Length));
    }
}
