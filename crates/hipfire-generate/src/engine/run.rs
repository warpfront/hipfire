// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! One engine-loop request, for any model that declares a `MeshFamily` and
//! any device set: the load's mesh (`LoadedModel::pp_gpus`) or the daemon's
//! device as a one-owner mesh. Admission, budget, `gen_start`, the batch-of-one
//! [`drive`], metrics, the terminal and the one attested rollback live here.

use super::chatml::{Host, ProtocolEmit, WireProtocol};
use super::mesh::MeshForwards;
use super::spec::{DraftForwards, Plan, SpecDone, SpecRequest, SpecTargetAccess};
use super::vision::{prepare_prefill_media, MediaPrep};
use super::{admit_budget, drive, DoneMetrics, Exit, Finish, RequestRun};
use crate::ar::{
    emit_active_route_done_value, emit_engine_cancel, emit_generation_start, GenerationRoute,
};
use crate::common::{
    emit_fail_closed_error, emit_fail_closed_error_as, emit_spec_cancel_after_rollback,
    RollbackEpilogue,
};
use hipfire_engine::emit::{emit_active_attempt_error, stage_terminal_tool_calls};
use hipfire_engine::terminal::{await_client_terminal_commit, check_abort, ClientTerminalDecision};
use hipfire_loader::{AsstTurnCache, LoadedModel};
use hipfire_runtime::device_mesh::DeviceMesh;
use hipfire_runtime::mesh_family::{LaneRecord, LaneTransferError, MeshRunner};
use hipfire_runtime::multi_gpu::Gpus;
use hipfire_runtime::sampler::SamplerConfig;
use hipfire_runtime::spec::Speculator;
use hipfire_runtime::vision::{ExpandedPrompt, ImagePayload, MediaIdentity, PrefillMedia};
use std::io::Stdout;
use std::time::Instant;

/// What [`run`] did with a request.
#[derive(Debug, PartialEq, Eq)]
pub enum Outcome {
    /// It emitted the request's terminal (done, error or cancel).
    Served,
    /// Nothing was emitted: the model or its devices cannot run this request
    /// on the engine loop (the reason); the caller keeps its own loop.
    Declined(String),
}

/// The request's sampling and budget.
pub struct Request {
    pub sampler: SamplerConfig,
    pub max_tokens: usize,
    /// Seeds this request's sampler RNG.
    pub seed: u32,
    /// The route already emitted `gen_start` (before its prompt render).
    pub opened: bool,
    /// Clamp `max_tokens` to the
    /// context left (prompt + budget + 1 trailer row <= max_seq; legacy Gemma 4
    /// emits 2 more tokens at the cap) instead of refusing it.
    pub context_fit: bool,
    /// A speculative route: the request decodes in windows of the load's
    /// drafter, which it owns while it runs.
    pub spec: Option<SpecRequest>,
    /// Penalties see the generated tokens only, not the prompt (Raon).
    pub generated_only_penalties: bool,
}

/// Multimodal prompt inputs a vision route prepared (`engine::vision::run_vision`
/// or a family's own render) before [`run_multimodal`] encodes unencoded images.
#[derive(Clone, Copy)]
pub(crate) struct MultimodalInput<'a> {
    pub expanded: &'a ExpandedPrompt,
    pub payloads: &'a [ImagePayload],
}

/// Result of applying [`MediaPrep`] to the wire output before running prefill.
pub(super) enum MediaPrepStep {
    /// Encoded visual embeddings ready for `begin_multimodal_prompt`.
    Ready(Box<PrefillMedia>),
    /// Request terminated cleanly on the wire (`"validation"` error or cancel)
    /// without resetting live GPU/KV state.
    Terminated,
    /// Device fault routed into the engine's fail-closed rollback (`"gpu"`).
    Rollback(String),
}

/// Apply a [`MediaPrep`] result to the wire stream.
///
/// Shared by both AR (`Job::serve`) and speculative (`Job::serve_spec`) paths
/// so validation failures always emit `class = "validation"` without touching
/// live state and device faults always trigger fail-closed rollback.
pub(super) fn apply_media_prep(
    prep: MediaPrep,
    route: GenerationRoute,
    out: &mut impl std::io::Write,
    id: &str,
) -> MediaPrepStep {
    match prep {
        MediaPrep::Ready(pm) => MediaPrepStep::Ready(pm),
        MediaPrep::Validation(err) => {
            emit_active_attempt_error(out, Some(id), &err, "validation", false, false);
            MediaPrepStep::Terminated
        }
        MediaPrep::Aborted => {
            emit_engine_cancel(route, out, id, 0);
            MediaPrepStep::Terminated
        }
        MediaPrep::DeviceError(err) => MediaPrepStep::Rollback(err),
    }
}

#[derive(Default)]
struct ReuseMedia {
    reused_est: usize,
    prefill_media: Option<PrefillMedia>,
    pre_media_err: Option<String>,
}

impl ReuseMedia {
    // Validate before the planner can move a parked lane. Only a device
    // failure needs rollback; validation and cancellation end on the wire.
    fn plan<C, M>(
        &mut self,
        mut ctx: C,
        media: Option<M>,
        peek: impl FnOnce(&mut C) -> usize,
        prepare: impl FnOnce(&mut C, M, usize) -> MediaPrepStep,
        plan: impl FnOnce(C) -> Result<(usize, Option<usize>), LaneTransferError>,
    ) -> Result<Option<(usize, Option<usize>)>, LaneTransferError> {
        if let Some(mm) = media {
            self.reused_est = peek(&mut ctx);
            match prepare(&mut ctx, mm, self.reused_est) {
                MediaPrepStep::Ready(pm) => self.prefill_media = Some(*pm),
                MediaPrepStep::Terminated => return Ok(None),
                MediaPrepStep::Rollback(err) => {
                    self.pre_media_err = Some(err);
                    return Ok(Some((0, None)));
                }
            }
        }
        plan(ctx).map(Some)
    }
}

#[allow(clippy::too_many_arguments)]
fn prepare_reuse(
    model: &mut dyn hipfire_runtime::arch_model::ArchModel,
    runner: &mut MeshRunner,
    gpus: &mut Gpus,
    drafter: Option<&mut (dyn Speculator + 'static)>,
    prompt: &[u32],
    multimodal: Option<MultimodalInput<'_>>,
    route: GenerationRoute,
    stdout: &mut Stdout,
    id: &str,
) -> Result<(ReuseMedia, usize, Option<usize>), Outcome> {
    prepare_reuse_with(
        model,
        runner,
        gpus,
        drafter,
        prompt,
        multimodal,
        stdout,
        super::serve::peek_reuse_media,
        |model, gpus, mm, estimate, stdout| {
            apply_media_prep(
                prepare_prefill_media(
                    model,
                    super::serve::ReuseGpus::lead(gpus),
                    stdout,
                    mm.expanded,
                    mm.payloads,
                    estimate,
                    id,
                    &|| check_abort(id),
                ),
                route,
                stdout,
                id,
            )
        },
        |stdout, runner, gpus, error| unattested_record(stdout, id, runner, gpus, error),
    )
}

/// [`prepare_reuse`] with the media steps and the error report as arguments;
/// the planner is the live one, so a CPU test of this function pins its wiring.
#[allow(clippy::too_many_arguments)]
fn prepare_reuse_with<G: super::serve::ReuseGpus>(
    model: &mut dyn hipfire_runtime::arch_model::ArchModel,
    runner: &mut MeshRunner,
    gpus: &mut G,
    drafter: Option<&mut (dyn Speculator + 'static)>,
    prompt: &[u32],
    multimodal: Option<MultimodalInput<'_>>,
    stdout: &mut Stdout,
    peek: impl FnOnce(
        &dyn hipfire_runtime::arch_model::ArchModel,
        &[LaneRecord],
        &[u32],
        Option<&MediaIdentity>,
        Option<&dyn Speculator>,
    ) -> usize,
    prepare: impl FnOnce(
        &dyn hipfire_runtime::arch_model::ArchModel,
        &mut G,
        MultimodalInput<'_>,
        usize,
        &mut Stdout,
    ) -> MediaPrepStep,
    on_error: impl FnOnce(&mut Stdout, &mut MeshRunner, &G, LaneTransferError) -> Outcome,
) -> Result<(ReuseMedia, usize, Option<usize>), Outcome> {
    let media_id = multimodal.map(|mm| &mm.expanded.media);
    let mut media = ReuseMedia::default();
    let plan = media.plan(
        (model, &mut runner.records, &mut *gpus, drafter),
        multimodal,
        |(model, records, _, drafter)| peek(*model, records, prompt, media_id, drafter.as_deref()),
        |(model, _, gpus, _), mm, estimate| prepare(*model, gpus, mm, estimate, stdout),
        |(model, records, gpus, drafter)| {
            super::serve::plan_reuse_media_with_resume(
                model, records, gpus, prompt, media_id, drafter,
            )
        },
    );
    match plan {
        Ok(Some((reused, resume_from))) => Ok((media, reused, resume_from)),
        Ok(None) => Err(Outcome::Served),
        Err(error) => {
            if let Some(pm) = media.prefill_media {
                pm.free_gpu(gpus.lead());
            }
            Err(on_error(stdout, runner, gpus, error))
        }
    }
}

/// Serve `prompt` on the engine loop.
#[allow(clippy::too_many_arguments)]
pub fn run(
    m: &mut LoadedModel,
    gpu: &mut rdna_compute::Gpu,
    stdout: &mut Stdout,
    id: &str,
    route: GenerationRoute,
    prompt: &[u32],
    protocol: &dyn WireProtocol,
    request: Request,
) -> Outcome {
    run_inner(m, gpu, stdout, id, route, prompt, protocol, request, None)
}

/// Serve a multimodal `prompt` on the engine loop, encoding only images not
/// covered by media-aware prefix reuse.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_multimodal(
    m: &mut LoadedModel,
    gpu: &mut rdna_compute::Gpu,
    stdout: &mut Stdout,
    id: &str,
    route: GenerationRoute,
    prompt: &[u32],
    protocol: &dyn WireProtocol,
    request: Request,
    multimodal: MultimodalInput<'_>,
) -> Outcome {
    run_inner(
        m,
        gpu,
        stdout,
        id,
        route,
        prompt,
        protocol,
        request,
        Some(multimodal),
    )
}

#[allow(clippy::too_many_arguments)]
fn run_inner(
    m: &mut LoadedModel,
    gpu: &mut rdna_compute::Gpu,
    stdout: &mut Stdout,
    id: &str,
    route: GenerationRoute,
    prompt: &[u32],
    protocol: &dyn WireProtocol,
    request: Request,
    multimodal: Option<MultimodalInput<'_>>,
) -> Outcome {
    let Some(n_layers) = m
        .state
        .as_deref_mut()
        .and_then(|state| state.mesh_family())
        .map(|family| family.n_layers())
    else {
        return Outcome::Declined("the model declares no engine family".into());
    };
    let job = Job {
        stdout,
        id,
        route,
        prompt,
        protocol,
        request,
        multimodal,
    };
    on_load_mesh(m, gpu, n_layers, |m, runner, gpus| {
        job.serve(m, runner, gpus)
    })
    .unwrap_or_else(Outcome::Declined)
}

/// Whether this load serves an AR (`spec` false) or speculative request on
/// the engine before the request's own constraints, on the devices [`run`]
/// would use; `Err` is the decline [`run`] would give. For the load ack.
pub(super) fn load_admits(
    m: &mut LoadedModel,
    gpu: &mut rdna_compute::Gpu,
    spec: bool,
) -> Result<(), String> {
    let n_layers = m
        .state
        .as_deref_mut()
        .and_then(|state| state.mesh_family())
        .map(|family| family.n_layers())
        .ok_or("the model declares no engine family")?;
    if let Some(gpus) = m.pp_gpus.take() {
        let admits = load_declines(m, &gpus, spec);
        m.pp_gpus = Some(gpus);
        return admits;
    }
    let mesh = match m.engine.as_ref().map(MeshRunner::mesh) {
        Some(mesh) if mesh.n_devices() == 1 => mesh.clone(),
        _ => DeviceMesh::single().map_err(|error| format!("one-owner mesh: {error}"))?,
    };
    Gpus::lend_single(gpu, &mesh, n_layers, |gpus| load_declines(m, gpus, spec))
}

/// The load's part of engine admission, before the request's own
/// constraints: its drafter, model, family and devices. `Err` is the
/// decline reason.
fn load_declines(m: &mut LoadedModel, gpus: &Gpus, spec: bool) -> Result<(), String> {
    if spec {
        if gpus.devices.len() != 1 {
            return Err("a pipeline mesh keeps the legacy speculative loop".into());
        }
        if m.speculator.is_none() {
            return Err("no speculator is attached".into());
        }
    } else if m
        .speculator
        .as_deref()
        .is_some_and(|drafter| ar_speculator_declines(m.arch_id, drafter))
    {
        // Inkling's next speculative prefill is cold and resets its drafter body.
        // AR rollback only resets the target. MiniMax and LFM2's CPU n-gram
        // drafters have no target state and take no part in a sampled AR request.
        return Err("a speculator is attached".into());
    }
    let (Some(state), Some(_)) = (m.state.as_deref_mut(), m.tokenizer.as_ref()) else {
        return Err("the model has no state or tokenizer".into());
    };
    // A probe: `f` does nothing (a lent verifier is built and resolved idle).
    if spec && !state.with_spec_target(&mut |_| {}) {
        return Err("the model is no speculative target".into());
    }
    let family = state
        .mesh_family()
        .ok_or("the model declares no engine family")?;
    family.admit(gpus)
}

fn ar_speculator_declines(arch_id: u32, drafter: &dyn Speculator) -> bool {
    arch_id != hipfire_arch_inkling2::ARCH_ID
        && (!matches!(arch_id, 10 | 11) || drafter.name() != "ngram")
}

/// Use the load's band devices, or lend the daemon device to the root owner.
pub(super) fn on_load_mesh<R>(
    m: &mut LoadedModel,
    gpu: &mut rdna_compute::Gpu,
    n_layers: usize,
    body: impl FnOnce(&mut LoadedModel, &mut MeshRunner, &mut Gpus) -> R,
) -> Result<R, String> {
    if let Some(pool) = m.ep_lanes.as_deref_mut() {
        let mut ep = m.ep.take().expect("staged EP devices");
        pool.attach(ep.inner);
        let outcome = with_runner(m, &ep.gpus.mesh.clone(), |m, runner| {
            body(m, runner, &mut ep.gpus)
        });
        ep.inner = m.ep_lanes.as_deref_mut().expect("lent EP pool").detach();
        m.ep = Some(ep);
        return outcome;
    }
    if let Some(mut gpus) = m.pp_gpus.take() {
        let outcome = with_runner(m, &gpus.mesh.clone(), |m, runner| {
            body(m, runner, &mut gpus)
        });
        m.pp_gpus = Some(gpus);
        return outcome;
    }
    let mesh = match m.engine.as_ref().map(MeshRunner::mesh) {
        Some(mesh) if mesh.n_devices() == 1 => mesh.clone(),
        _ => DeviceMesh::single().map_err(|error| format!("one-owner mesh: {error}"))?,
    };
    Gpus::lend_single(gpu, &mesh, n_layers, |gpus| {
        with_runner(m, &mesh, |m, runner| body(m, runner, gpus))
    })
}

/// The load's runner on `mesh` (a new one when the mesh changed), lent out of
/// the model for `body`.
fn with_runner<R>(
    m: &mut LoadedModel,
    mesh: &DeviceMesh,
    body: impl FnOnce(&mut LoadedModel, &mut MeshRunner) -> R,
) -> Result<R, String> {
    let mut runner = match m.engine.take() {
        Some(runner) if runner.mesh().epoch() == mesh.epoch() => runner,
        _ => MeshRunner::new(mesh.clone())?,
    };
    let outcome = body(m, &mut runner);
    m.engine = Some(runner);
    Ok(outcome)
}

struct Job<'a> {
    stdout: &'a mut Stdout,
    id: &'a str,
    route: GenerationRoute,
    prompt: &'a [u32],
    protocol: &'a dyn WireProtocol,
    request: Request,
    multimodal: Option<MultimodalInput<'a>>,
}

fn settle_after_drain(
    exit: Exit,
    drained: Result<(), String>,
    aborted: impl FnOnce() -> bool,
) -> Exit {
    let exit = match (exit, drained) {
        (Exit::Finished(_) | Exit::Aborted, Err(error)) => {
            Exit::Failed(format!("drain failed: {error}"))
        }
        (exit, _) => exit,
    };
    match exit {
        Exit::Finished(_) if aborted() => Exit::Aborted,
        exit => exit,
    }
}

/// A finish or cancel is acknowledged only once its last epochs drain.
/// A late cancel takes precedence over protocol validation, but not a drain fault.
fn finish_after_drain(
    exit: Exit,
    drained: Result<(), String>,
    emitter: &mut dyn ProtocolEmit,
    rollback: impl FnOnce(&mut dyn ProtocolEmit, Option<(String, &'static str)>),
) -> Option<(&'static str, Vec<hipfire_runtime::prompt_frame::ToolCall>)> {
    let error = match settle_after_drain(exit, drained, || emitter.aborted()) {
        Exit::Aborted => None,
        Exit::Failed(error) => Some((error, "gpu")),
        Exit::Finished(finish) => match emitter.finish(finish == Finish::Length) {
            Ok(terminal) => return Some(terminal),
            Err(error) => Some(error),
        },
    };
    rollback(emitter, error);
    None
}

impl Job<'_> {
    fn serve(self, m: &mut LoadedModel, runner: &mut MeshRunner, gpus: &mut Gpus) -> Outcome {
        if self.request.spec.is_some() {
            return self.serve_spec(m, runner, gpus);
        }
        if let Err(reason) = load_declines(m, gpus, false) {
            return Outcome::Declined(reason);
        }
        let Job {
            stdout,
            id,
            route,
            prompt,
            protocol,
            request,
            multimodal,
        } = self;
        let LoadedModel {
            state,
            tokenizer,
            seq_pos,
            max_seq,
            conversation_tokens,
            asst_turn_cache,
            spec_deferred_seed,
            ..
        } = m;
        if let Some(message) = runner.quarantined() {
            emit_active_attempt_error(stdout, Some(id), message, "gpu", false, false);
            return Outcome::Served;
        }
        let (Some(state), Some(tokenizer)) = (state.as_deref_mut(), tokenizer.as_ref()) else {
            unreachable!("load_declines checked state and tokenizer");
        };
        let budget = match admit_budget(
            prompt.len(),
            request.max_tokens,
            *max_seq,
            |n, used, cap| {
                if request.context_fit {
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
        let media_t0 = multimodal.map(|_| Instant::now());
        let (media, reused, _) = match prepare_reuse(
            state, runner, gpus, None, prompt, multimodal, route, stdout, id,
        ) {
            Ok(start) => start,
            Err(outcome) => return outcome,
        };
        let ReuseMedia {
            reused_est,
            mut prefill_media,
            mut pre_media_err,
        } = media;
        if let Some(mm) = multimodal {
            if pre_media_err.is_none() && reused != reused_est {
                if let Some(pm) = prefill_media.take() {
                    pm.free_gpu(&mut gpus.devices[0]);
                }
                match apply_media_prep(
                    prepare_prefill_media(
                        &*state,
                        &mut gpus.devices[0],
                        stdout,
                        mm.expanded,
                        mm.payloads,
                        reused,
                        id,
                        &|| check_abort(id),
                    ),
                    route,
                    stdout,
                    id,
                ) {
                    MediaPrepStep::Ready(pm) => prefill_media = Some(*pm),
                    MediaPrepStep::Terminated => return Outcome::Served,
                    MediaPrepStep::Rollback(err) => pre_media_err = Some(err),
                }
            }
        }
        let t0 = media_t0.unwrap_or_else(Instant::now);
        state.session_request_write_limit(prompt.len().saturating_add(budget).saturating_add(1));
        let mut emitter = protocol.open(Host {
            id,
            out: stdout,
            conversation: conversation_tokens,
            seq_pos,
            tokenizer,
            prompt,
            t0,
        });
        emitter.clear_history();
        if !request.opened {
            emit_generation_start(route, emitter.out(), id, protocol.started_in_think());
        }
        let mut rollback = |emitter: &mut dyn ProtocolEmit,
                            state: &mut dyn hipfire_runtime::arch_model::ArchModel,
                            runner: &mut MeshRunner,
                            gpus: &mut Gpus,
                            error: Option<(String, &'static str)>,
                            generated: usize| {
            *spec_deferred_seed = None;
            emitter.clear_history();
            // A cancel the state rolls back to its turn's start keeps that
            // conversation live (and the turn cache, which the turn did not touch).
            if error.is_none() && keep_turn_start(state, gpus) {
                emit_engine_cancel(route, emitter.out(), id, generated);
                return;
            }
            asst_turn_cache.clear();
            // A client cancel keeps the snapshots the prompt already captured
            // (a failure drops them with the state), as the speculative one.
            if error.is_none() {
                state.session_commit_live_mesh(gpus, &[]);
            }
            let reset = match state.mesh_family() {
                Some(family) => runner.reset(family, gpus),
                None => Err("the model declares no engine family".into()),
            };
            let epilogue = match reset {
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
                None if epilogue.rolled_back => {
                    emit_engine_cancel(route, emitter.out(), id, generated);
                }
                None => emit_spec_cancel_after_rollback(emitter.out(), id, generated, &epilogue),
                Some(error) => emit_rollback_error(emitter.out(), id, route, error, &epilogue),
            }
        };
        if let Some(err) = pre_media_err {
            rollback(
                &mut *emitter,
                &mut *state,
                runner,
                gpus,
                Some((err, "gpu")),
                0,
            );
            return Outcome::Served;
        }
        let family = state
            .mesh_family()
            .expect("the family admitted this request above");
        let mesh_request = match runner.begin(&*family, gpus) {
            Ok(mesh_request) => mesh_request,
            Err(error) => {
                if let Some(pm) = prefill_media {
                    pm.free_gpu(&mut gpus.devices[0]);
                }
                rollback(
                    &mut *emitter,
                    &mut *state,
                    runner,
                    gpus,
                    Some((error, "gpu")),
                    0,
                );
                return Outcome::Served;
            }
        };
        let mut run = RequestRun::new(prompt.len(), reused, budget, request.sampler, request.seed)
            .with_route(route, request.seed)
            .with_generated_only_penalties(request.generated_only_penalties);
        let (exit, prompt_done) =
            match family.begin_multimodal_prompt(gpus, prompt, reused, prefill_media) {
                Err(error) => (Exit::Failed(error), None),
                Ok(()) => {
                    let mut forwards = MeshForwards {
                        runner,
                        request: &mesh_request,
                        family: &mut *family,
                        gpus: &mut *gpus,
                        prompt,
                        budget,
                        prompt_done: None,
                    };
                    let exit = drive(&mut run, &mut forwards, &mut *emitter);
                    (exit, forwards.prompt_done)
                }
            };
        let Some((finish_reason, tool_calls)) = finish_after_drain(
            exit,
            runner.end(mesh_request, gpus),
            &mut *emitter,
            |emitter, error| rollback(emitter, &mut *state, runner, gpus, error, run.generated()),
        ) else {
            return Outcome::Served;
        };
        let end = Instant::now();
        let prompt_done = prompt_done.unwrap_or(end);
        let millis = |d: std::time::Duration| d.as_secs_f64() * 1000.0;
        let metrics = DoneMetrics {
            prompt_tokens: prompt.len(),
            cached_tokens: reused,
            generated: run.generated(),
            prefill_ms: millis(prompt_done - t0),
            ttft_ms: millis(run.first_commit.unwrap_or(prompt_done) - t0),
            decode_ms: millis(end - prompt_done),
            total_ms: millis(end - t0),
        };
        let mut done = metrics.done_value(id, finish_reason);
        protocol.stamp_done(&mut done, &metrics);
        stage_terminal_tool_calls(&mut done, finish_reason, &tool_calls);
        if await_client_terminal_commit(emitter.out(), id, &done) != ClientTerminalDecision::Commit
        {
            rollback(
                &mut *emitter,
                &mut *state,
                runner,
                gpus,
                None,
                run.generated(),
            );
            return Outcome::Served;
        }
        state.session_commit_live_mesh(gpus, emitter.history());
        emitter.commit_turn(asst_turn_cache);
        emit_active_route_done_value(emitter.out(), &done);
        Outcome::Served
    }

    /// [`Self::serve`] of a speculative route: the load's drafter moves into
    /// the request's [`RequestRun`] and drives the target through the shared
    /// `Speculator` / `SpecTarget` seam on the one device; the session plan
    /// is the speculative one; a rollback also resets the drafter.
    fn serve_spec(self, m: &mut LoadedModel, runner: &mut MeshRunner, gpus: &mut Gpus) -> Outcome {
        if let Err(reason) = load_declines(m, gpus, true) {
            return Outcome::Declined(reason);
        }
        let Job {
            stdout,
            id,
            route,
            prompt,
            protocol,
            request,
            multimodal,
        } = self;
        let spec = request.spec.expect("a speculative route");
        let LoadedModel {
            state,
            tokenizer,
            seq_pos,
            max_seq,
            physical_cap,
            conversation_tokens,
            asst_turn_cache,
            spec_deferred_seed,
            speculator,
            ..
        } = m;
        let drafter = speculator
            .as_mut()
            .expect("load_declines checked the drafter");
        if let Some(message) = runner.quarantined() {
            emit_active_attempt_error(stdout, Some(id), message, "gpu", false, false);
            return Outcome::Served;
        }
        let (Some(model), Some(tokenizer)) = (state.as_deref_mut(), tokenizer.as_ref()) else {
            unreachable!("load_declines checked state and tokenizer");
        };
        let budget = match admit_budget(
            prompt.len(),
            request.max_tokens,
            *max_seq,
            |n, used, cap| {
                if matches!(
                    route,
                    GenerationRoute::QwenDflash
                        | GenerationRoute::Qwen4Spec
                        | GenerationRoute::RaonSpec
                        | GenerationRoute::LlamaSpec
                        | GenerationRoute::Qwen2Spec
                        | GenerationRoute::MiniMaxSpec
                        | GenerationRoute::LfmSpec
                        // `generate_inkling` fitted the budget and declines a
                        // request without room for the trailer row.
                        | GenerationRoute::InklingAr
                ) {
                    // The handler already fitted the final prompt.
                    n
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
        // The drafter's context bounds the request too (one window past the
        // budget); a request it cannot hold keeps the legacy AR fallback.
        let ctx_capacity = drafter.ctx_capacity().min(*physical_cap);
        if !crate::common::spec_ctx_request_fits(
            prompt.len(),
            budget,
            drafter.request_block_size(&spec.config),
            ctx_capacity,
        ) {
            return Outcome::Declined(format!(
                "prompt {} + budget {budget} + one window exceed the drafter's context {ctx_capacity}",
                prompt.len()
            ));
        }
        let media_t0 = multimodal.map(|_| Instant::now());
        let temperature = request.sampler.temperature;
        let (media, reused, resume_from) = match prepare_reuse(
            model,
            runner,
            gpus,
            Some(&mut **drafter),
            prompt,
            multimodal,
            route,
            stdout,
            id,
        ) {
            Ok(start) => start,
            Err(outcome) => return outcome,
        };
        let ReuseMedia {
            reused_est,
            mut prefill_media,
            mut pre_media_err,
        } = media;
        let think_close = tokenizer.special_token_id("</think>");
        let plan = match Plan::new(
            &mut **drafter,
            model,
            (reused, resume_from),
            &spec.config,
            temperature,
            gpus.devices.first(),
            think_close,
        ) {
            Ok(plan) => plan,
            Err(reason) => {
                if let Some(pm) = prefill_media.take() {
                    pm.free_gpu(&mut gpus.devices[0]);
                }
                return Outcome::Declined(reason);
            }
        };
        let reused = plan.reused;
        if let Some(mm) = multimodal {
            if pre_media_err.is_none() && reused != reused_est {
                if let Some(pm) = prefill_media.take() {
                    pm.free_gpu(&mut gpus.devices[0]);
                }
                match apply_media_prep(
                    prepare_prefill_media(
                        &*model,
                        &mut gpus.devices[0],
                        stdout,
                        mm.expanded,
                        mm.payloads,
                        reused,
                        id,
                        &|| check_abort(id),
                    ),
                    route,
                    stdout,
                    id,
                ) {
                    MediaPrepStep::Ready(pm) => prefill_media = Some(*pm),
                    MediaPrepStep::Terminated => return Outcome::Served,
                    MediaPrepStep::Rollback(err) => pre_media_err = Some(err),
                }
            }
        }
        let t0 = media_t0.unwrap_or_else(Instant::now);
        let mut emitter = protocol.open(Host {
            id,
            out: stdout,
            conversation: conversation_tokens,
            seq_pos,
            tokenizer,
            prompt,
            t0,
        });
        emitter.clear_history();
        if !request.opened {
            emit_generation_start(route, emitter.out(), id, protocol.started_in_think());
        }
        let drafter = speculator.take().expect("checked above");
        let mut run = RequestRun::new(prompt.len(), reused, budget, request.sampler, request.seed)
            .with_generated_only_penalties(request.generated_only_penalties)
            .with_drafting(plan.drafting(drafter));
        let mut prompt_done = None;
        let prefill_setup = if let Some(err) = pre_media_err {
            Err(err)
        } else if let Some(pm) = prefill_media {
            match model.mesh_family() {
                Some(family) => family.begin_multimodal_prompt(gpus, prompt, reused, Some(pm)),
                None => {
                    pm.free_gpu(&mut gpus.devices[0]);
                    Err("the model declares no engine family".into())
                }
            }
            .map(|()| None)
        } else {
            Ok(None)
        };
        let exit = match prefill_setup {
            Ok(Some(early_exit)) => early_exit,
            Err(err) => Exit::Failed(err),
            Ok(None) => {
                let mut exit = None;
                model.with_spec_target(&mut |target| {
                    exit = Some(drive(
                        &mut run,
                        &mut DraftForwards {
                            gpu: &mut gpus.devices[0],
                            target: SpecTargetAccess::Borrowed(target),
                            id,
                            prompt,
                            route: plan.route,
                            resume_from: plan.resume_from,
                            budget,
                            temperature,
                            prompt_done: &mut prompt_done,
                            batch_admission: None,
                        },
                        &mut *emitter,
                    ));
                });
                exit.expect("admitted above")
            }
        };
        let outcome = SpecEnd {
            route,
            id,
            prompt,
            reused,
            t0,
            prompt_done,
            stamp: spec.stamp,
            protocol,
        }
        .settle(
            exit,
            &mut run,
            &mut *emitter,
            model,
            runner,
            gpus,
            spec_deferred_seed,
            asst_turn_cache,
        );
        *speculator = run.into_drafting().map(|d| d.drafter);
        outcome
    }
}

/// A cancelled request's state rolls back to the live conversation its turn
/// continued ([`ArchModel::session_keep_turn_start`]), after the device
/// drained cleanly. `true`: no reset follows.
///
/// [`ArchModel::session_keep_turn_start`]: hipfire_runtime::arch_model::ArchModel::session_keep_turn_start
fn keep_turn_start(
    state: &mut dyn hipfire_runtime::arch_model::ArchModel,
    gpus: &mut Gpus,
) -> bool {
    crate::common::fail_closed_device_sync(&mut gpus.devices[0]).rolled_back
        && state.session_keep_turn_start()
}

/// A lane record's move onto the resident state left state unattested: the
/// load refuses all further engine work, as the batch driver's poison does.
fn unattested_record(
    stdout: &mut Stdout,
    id: &str,
    runner: &mut MeshRunner,
    gpus: &Gpus,
    error: hipfire_runtime::mesh_family::LaneTransferError,
) -> Outcome {
    runner.quarantine(gpus, format!("lane record transfer: {error}"));
    let message = runner.quarantined().unwrap_or_default();
    emit_active_attempt_error(stdout, Some(id), message, "gpu", false, false);
    Outcome::Served
}

/// A failed request's terminal after its rollback: an engine fault names its
/// route (a device OOM becomes `overload`); an error of another class (a
/// malformed tool call) goes out as is, its class never read from its text.
fn emit_rollback_error(
    out: &mut impl std::io::Write,
    id: &str,
    route: GenerationRoute,
    (message, class): (String, &'static str),
    epilogue: &RollbackEpilogue,
) {
    if class == "gpu" {
        let message = format!("{} engine: {message}", route.name());
        emit_fail_closed_error(out, Some(id), &message, class, false, epilogue);
    } else {
        emit_fail_closed_error_as(out, Some(id), &message, class, false, epilogue);
    }
}

/// How a speculative request ends: its terminal, the session commit or the
/// rollback that resets target and drafter.
struct SpecEnd<'a> {
    route: GenerationRoute,
    id: &'a str,
    prompt: &'a [u32],
    reused: usize,
    t0: Instant,
    prompt_done: Option<Instant>,
    stamp: fn(&mut serde_json::Value, &SpecDone),
    protocol: &'a dyn WireProtocol,
}

impl SpecEnd<'_> {
    #[allow(clippy::too_many_arguments)]
    fn settle(
        self,
        exit: Exit,
        run: &mut RequestRun,
        emitter: &mut dyn ProtocolEmit,
        state: &mut dyn hipfire_runtime::arch_model::ArchModel,
        runner: &mut MeshRunner,
        gpus: &mut Gpus,
        spec_deferred_seed: &mut Option<hipfire_loader::DeferredSpecSeed>,
        asst_turn_cache: &mut AsstTurnCache,
    ) -> Outcome {
        let SpecEnd {
            route,
            id,
            prompt,
            reused,
            t0,
            prompt_done,
            stamp,
            protocol,
        } = self;
        let generated = run.generated();
        let mut rollback = |emitter: &mut dyn ProtocolEmit,
                            run: &mut RequestRun,
                            error: Option<(String, &'static str)>| {
            // A client cancel past the prompt keeps what the target ran live
            // where it keeps sessions, as the legacy cancel does.
            if error.is_none()
                && super::spec::keep_fed(state, gpus, emitter.history(), run.position, prompt.len())
            {
                emit_engine_cancel(route, emitter.out(), id, generated);
                return;
            }
            *spec_deferred_seed = None;
            emitter.clear_history();
            if error.is_none() && keep_turn_start(state, gpus) {
                emit_engine_cancel(route, emitter.out(), id, generated);
                return;
            }
            asst_turn_cache.clear();
            // Else a client cancel keeps the snapshots the prompt already
            // captured (a failure drops them with the state).
            if error.is_none() {
                state.session_commit_live_mesh(gpus, &[]);
            }
            let gpu = &mut gpus.devices[0];
            let mut reset = state.reset_session_state(gpu);
            if let Some(d) = run.draft.as_mut() {
                reset = reset.and(d.drafter.reset(gpu));
            }
            // The runner's reset drains and attests the device.
            let reset = match (reset, state.mesh_family()) {
                (Ok(()), Some(family)) => runner.reset(family, gpus),
                (Ok(()), None) => Err("the model declares no engine family".into()),
                (Err(error), _) => Err(error),
            };
            let epilogue = match reset {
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
                None if epilogue.rolled_back => {
                    emit_engine_cancel(route, emitter.out(), id, generated);
                }
                None => emit_spec_cancel_after_rollback(emitter.out(), id, generated, &epilogue),
                Some(error) => emit_rollback_error(emitter.out(), id, route, error, &epilogue),
            }
        };
        let finish = match exit {
            Exit::Finished(finish) => finish,
            Exit::Aborted => {
                rollback(emitter, run, None);
                return Outcome::Served;
            }
            Exit::Failed(error) => {
                rollback(emitter, run, Some((error, "gpu")));
                return Outcome::Served;
            }
        };
        let (finish_reason, tool_calls) = match emitter.finish(finish == Finish::Length) {
            Ok(terminal) => terminal,
            Err(error) => {
                rollback(emitter, run, Some(error));
                return Outcome::Served;
            }
        };
        let end = Instant::now();
        let prompt_done = prompt_done.unwrap_or(end);
        let millis = |d: std::time::Duration| d.as_secs_f64() * 1000.0;
        let metrics = DoneMetrics {
            prompt_tokens: prompt.len(),
            cached_tokens: reused,
            generated,
            prefill_ms: millis(prompt_done - t0),
            ttft_ms: millis(prompt_done - t0),
            decode_ms: millis(end - prompt_done),
            total_ms: millis(end - t0),
        };
        let mut done = metrics.done_value(id, finish_reason);
        protocol.stamp_done(&mut done, &metrics);
        let d = run.draft.as_mut().expect("a speculative request");
        stamp(&mut done, &SpecDone::finish(d));
        let invalidated = d.invalidated;
        stage_terminal_tool_calls(&mut done, finish_reason, &tool_calls);
        if await_client_terminal_commit(emitter.out(), id, &done) != ClientTerminalDecision::Commit
        {
            rollback(emitter, run, None);
            return Outcome::Served;
        }
        // An unrepaired terminal window reset the live state: publish the
        // turn's snapshots only.
        let consumed: &[u32] = if invalidated { &[] } else { emitter.history() };
        state.session_commit_live_mesh(gpus, consumed);
        emitter.commit_turn(asst_turn_cache);
        emit_active_route_done_value(emitter.out(), &done);
        Outcome::Served
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hipfire_engine::terminal::{
        activate_terminal_control, clear_terminal_control, set_active_attempt_id,
    };
    use hipfire_runtime::vision::{EmbedSplicePlan, MediaIdentity};

    struct AttemptGuard;
    impl AttemptGuard {
        fn enter(id: &str, attempt: u64) -> Self {
            set_active_attempt_id(attempt);
            activate_terminal_control(id, attempt);
            Self
        }
    }
    impl Drop for AttemptGuard {
        fn drop(&mut self) {
            clear_terminal_control();
            set_active_attempt_id(0);
        }
    }

    #[test]
    fn load_declines_allows_inkling_ar_with_a_drafter_but_keeps_gemma_refusal() {
        let drafter = crate::engine::spec::NoDrafter;
        assert!(!ar_speculator_declines(
            hipfire_arch_inkling2::ARCH_ID,
            &drafter
        ));
        assert!(ar_speculator_declines(
            hipfire_arch_gemma4::ARCH_ID,
            &drafter
        ));
    }

    #[test]
    fn media_plans_text_and_ready_images_once_and_stops_before_mutation_on_errors() {
        for (input, expected, calls, error) in [
            (None, Some((7, Some(3))), (0, 1), None),
            (
                Some(MediaPrepStep::Ready(Box::new(empty_prefill_media()))),
                Some((7, Some(3))),
                (1, 1),
                None,
            ),
            (
                Some(MediaPrepStep::Rollback("OOM".into())),
                Some((0, None)),
                (1, 0),
                Some("OOM"),
            ),
            (Some(MediaPrepStep::Terminated), None, (1, 0), None),
        ] {
            let mut counts = (0, 0);
            let mut media = ReuseMedia::default();
            let result = media
                .plan(
                    &mut counts,
                    input,
                    |counts| {
                        counts.0 += 1;
                        5
                    },
                    |_, step, estimate| {
                        assert_eq!(estimate, 5);
                        step
                    },
                    |counts| {
                        counts.1 += 1;
                        Ok((7, Some(3)))
                    },
                )
                .unwrap();
            assert_eq!(result, expected);
            assert_eq!(counts, calls);
            assert_eq!(media.pre_media_err.as_deref(), error);
            assert_eq!(media.prefill_media.is_some(), calls == (1, 1));
            assert_eq!(media.reused_est, if calls.0 == 1 { 5 } else { 0 });
        }
    }

    #[test]
    fn transfer_error_leaves_ready_media_with_the_caller() {
        let mut media = ReuseMedia::default();
        let result = media.plan(
            (),
            Some(empty_prefill_media()),
            |_| 5,
            |_, pm, _| MediaPrepStep::Ready(Box::new(pm)),
            |_| Err(LaneTransferError::Transferred("unpark".into())),
        );
        assert!(matches!(result, Err(LaneTransferError::Transferred(msg)) if msg == "unpark"));
        assert!(media.prefill_media.is_some());
        assert!(media.pre_media_err.is_none());
    }

    /// Records the planner's device steps; `lead` is unreachable, so no CPU
    /// test prepares media on a device.
    #[derive(Default)]
    struct FakeReuseGpus {
        eager: usize,
        eager_fails: bool,
        /// For each unpark: the `resume_eager` count at the call, whether the
        /// drafter came along, the tag and the tokens.
        unparks: Vec<(usize, bool, u64, Vec<u32>)>,
    }

    impl super::super::serve::ReuseGpus for FakeReuseGpus {
        fn lead(&mut self) -> &mut rdna_compute::Gpu {
            unreachable!("no CPU test prepares media on a device")
        }
        fn resume_eager(&mut self) -> Result<(), LaneTransferError> {
            self.eager += 1;
            if self.eager_fails {
                return Err(LaneTransferError::Transferred("eager".into()));
            }
            Ok(())
        }
        fn unpark(
            &mut self,
            _: &mut dyn hipfire_runtime::mesh_family::MeshLanes,
            tag: u64,
            tokens: &[u32],
            drafter: Option<&mut dyn Speculator>,
        ) -> Result<(), LaneTransferError> {
            self.unparks
                .push((self.eager, drafter.is_some(), tag, tokens.to_vec()));
            Ok(())
        }
    }

    /// Plan the text prompt `[1, 2, 3, 4, 5]` with a drafter; `on_error`
    /// records the error.
    fn plan_text(
        model: &mut crate::engine::spec::tests::ReuseModel,
        runner: &mut MeshRunner,
        gpus: &mut FakeReuseGpus,
        error: &mut Option<String>,
    ) -> Result<(ReuseMedia, usize, Option<usize>), Outcome> {
        prepare_reuse_with(
            model,
            runner,
            gpus,
            Some(&mut super::super::spec::NoDrafter),
            &[1, 2, 3, 4, 5],
            None,
            &mut std::io::stdout(),
            |_, _, _, _, _| unreachable!("a text prompt skips the media preview"),
            |_, _, _, _, _| unreachable!("a text prompt prepares no media"),
            |_, _, _, e| {
                *error = Some(e.to_string());
                Outcome::Served
            },
        )
    }

    /// A record that `[1, 2, 3, 4, 5]` continues for 4 rows.
    fn continued_record() -> LaneRecord {
        LaneRecord {
            tag: 9,
            required: 4,
            tokens: vec![1, 2, 3, 4],
            prompt_len: 3,
            media: MediaIdentity::empty(),
        }
    }

    // The live planner wiring (HIPF-1838 S1): the drafter reaches the planner,
    // its checkpoint reaches the caller, and `resume_eager` runs first.
    #[test]
    fn text_reuse_plans_with_the_drafter_and_keeps_its_checkpoint() {
        use crate::engine::spec::tests::ReuseModel;
        let mut model = ReuseModel::new(Some((4, Some(2))), 7);
        let mut runner = MeshRunner::new(DeviceMesh::single().unwrap()).unwrap();
        let mut gpus = FakeReuseGpus::default();
        let mut error = None;
        let result = plan_text(&mut model, &mut runner, &mut gpus, &mut error);
        let Ok((media, reused, resume_from)) = result else {
            panic!("reuse planning ended the request: {error:?}");
        };
        assert_eq!((reused, resume_from), (4, Some(2)));
        assert_eq!(gpus.eager, 1);
        assert_eq!(model.spec_plan_calls.get(), 1);
        assert_eq!(model.media_plan_calls.get(), 0);
        assert!(media.prefill_media.is_none());
    }

    // HIPF-1920 O4/O5: the record moves after `resume_eager`,
    // and the request's drafter takes its draft state.
    #[test]
    fn continued_record_unparks_after_resume_eager_with_the_drafter() {
        use crate::engine::spec::tests::{ReuseModel, UnparkFailsLanes};
        let mut model = ReuseModel::new(Some((4, Some(2))), 7);
        model.lanes = Some(UnparkFailsLanes);
        let mut runner = MeshRunner::new(DeviceMesh::single().unwrap()).unwrap();
        runner.records.push(continued_record());
        let mut gpus = FakeReuseGpus::default();
        let mut error = None;
        let result = plan_text(&mut model, &mut runner, &mut gpus, &mut error);
        let Ok((_, reused, resume_from)) = result else {
            panic!("reuse planning ended the request: {error:?}");
        };
        assert_eq!((reused, resume_from), (4, Some(2)));
        assert_eq!(gpus.unparks, [(1, true, 9, vec![1, 2, 3, 4])]);
        assert!(runner.records.is_empty());
        assert_eq!(model.spec_plan_calls.get(), 2);
    }

    // HIPF-1920 O6: a failed resume_eager ends the request before the planner
    // reads or moves any state.
    #[test]
    fn resume_eager_failure_stops_before_the_planner() {
        use crate::engine::spec::tests::{ReuseModel, UnparkFailsLanes};
        let mut model = ReuseModel::new(Some((4, Some(2))), 7);
        model.lanes = Some(UnparkFailsLanes);
        let mut runner = MeshRunner::new(DeviceMesh::single().unwrap()).unwrap();
        runner.records.push(continued_record());
        let mut gpus = FakeReuseGpus {
            eager_fails: true,
            ..FakeReuseGpus::default()
        };
        let mut error = None;
        let result = plan_text(&mut model, &mut runner, &mut gpus, &mut error);
        assert!(matches!(result, Err(Outcome::Served)));
        assert_eq!(
            error,
            Some(LaneTransferError::Transferred("eager".into()).to_string())
        );
        assert_eq!(model.spec_plan_calls.get(), 0);
        assert!(gpus.unparks.is_empty());
        assert_eq!(runner.records.len(), 1);
    }

    /// Four tokens with one image row at slot 2.
    fn image_prompt() -> ExpandedPrompt {
        use hipfire_runtime::vision::{ImageFingerprint, MediaSlot, SpliceSpan};
        ExpandedPrompt {
            tokens: vec![1, 2, 3, 4],
            splice_spans: vec![SpliceSpan {
                slot_start: 2,
                len: 1,
                emb_row_start: 0,
            }],
            image_spans: vec![],
            media: MediaIdentity::new(vec![MediaSlot {
                fingerprint: ImageFingerprint::from_bytes(b"image"),
                slot_start: 2,
                len: 1,
            }]),
            image_span_ranges: vec![0..1],
        }
    }

    // HIPF-1920 O3: the planner sees the prompt's media identity.
    #[test]
    fn media_reuse_plans_with_the_prompt_media() {
        use crate::engine::spec::tests::ReuseModel;
        let mut model = ReuseModel::new(None, 3);
        let mut runner = MeshRunner::new(DeviceMesh::single().unwrap()).unwrap();
        let mut gpus = FakeReuseGpus::default();
        let expanded = image_prompt();
        let result = prepare_reuse_with(
            &mut model,
            &mut runner,
            &mut gpus,
            Some(&mut super::super::spec::NoDrafter),
            &expanded.tokens,
            Some(MultimodalInput {
                expanded: &expanded,
                payloads: &[],
            }),
            &mut std::io::stdout(),
            |_, _, _, identity, drafter| {
                assert_eq!(identity, Some(&expanded.media));
                assert!(drafter.is_some());
                2
            },
            |_, _, _, estimate, _| {
                assert_eq!(estimate, 2);
                MediaPrepStep::Ready(Box::new(empty_prefill_media()))
            },
            |_, _, _, error| panic!("reuse planning failed: {error}"),
        );
        let Ok((media, reused, resume_from)) = result else {
            panic!("reuse planning ended the request");
        };
        assert_eq!((reused, resume_from), (3, None));
        assert_eq!(media.reused_est, 2);
        assert!(media.prefill_media.is_some());
        assert_eq!(model.planned_media.borrow().as_ref(), Some(&expanded.media));
        assert_eq!(gpus.eager, 1);
    }

    #[test]
    #[ignore = "requires a HIP device"]
    fn ready_embeddings_survive_reuse_and_are_freed_before_transfer_failure() {
        use crate::engine::spec::tests::{ReuseModel, UnparkFailsLanes};

        let mut gpus = Gpus::single(rdna_compute::Gpu::init().unwrap(), 1);
        let mut runner = MeshRunner::new(DeviceMesh::single().unwrap()).unwrap();
        let expanded = image_prompt();
        let values = [1.25, -2.5];
        for fail in [false, true] {
            let mut model = ReuseModel::new(None, 2);
            model.lanes = Some(UnparkFailsLanes);
            if fail {
                // A record of the image turn: its move fails with a transfer error.
                runner.records.push(LaneRecord {
                    tag: 9,
                    required: 3,
                    tokens: vec![1, 2, 3],
                    prompt_len: 2,
                    media: expanded.media.clone(),
                });
            }
            let tensor = gpus.devices[0].upload_f32(&values, &[1, 2]).unwrap();
            let parked = gpus.devices[0].pool_parked_bytes();
            let mut reported = false;
            let result = prepare_reuse_with(
                &mut model,
                &mut runner,
                &mut gpus,
                Some(&mut super::super::spec::NoDrafter),
                &expanded.tokens,
                Some(MultimodalInput {
                    expanded: &expanded,
                    payloads: &[],
                }),
                &mut std::io::stdout(),
                |_, _, _, identity, drafter| {
                    assert_eq!(identity, Some(&expanded.media));
                    assert!(drafter.is_some());
                    2
                },
                |_, _, mm, estimate, _| {
                    assert_eq!(estimate, 2);
                    MediaPrepStep::Ready(Box::new(PrefillMedia {
                        plan: EmbedSplicePlan::new(mm.expanded.splice_spans.clone(), 0, 4, None)
                            .unwrap(),
                        visual_embeds: Some(tensor),
                        identity: mm.expanded.media.clone(),
                    }))
                },
                |_, _, gpus, error| {
                    assert!(
                        matches!(error, LaneTransferError::Transferred(msg) if msg == "unpark")
                    );
                    // The embeddings went back to the pool before the report.
                    assert!(gpus.devices[0].pool_parked_bytes() > parked);
                    reported = true;
                    Outcome::Served
                },
            );
            assert_eq!(reported, fail);
            if fail {
                assert!(matches!(result, Err(Outcome::Served)));
            } else {
                let (media, reused, resume) = result.unwrap();
                assert_eq!((reused, resume), (2, None));
                assert_eq!(model.planned_media.borrow().as_ref(), Some(&expanded.media));
                let pm = media.prefill_media.unwrap();
                assert_eq!(pm.identity, expanded.media);
                let embeds = pm.visual_embeds.as_ref().unwrap();
                assert_eq!(gpus.devices[0].download_f32(embeds).unwrap(), values);
                pm.free_gpu(&mut gpus.devices[0]);
            }
        }
    }

    fn empty_prefill_media() -> PrefillMedia {
        PrefillMedia {
            plan: EmbedSplicePlan::new(Vec::new(), 0, 4, None).unwrap(),
            visual_embeds: None,
            identity: MediaIdentity::empty(),
        }
    }

    #[test]
    fn apply_media_prep_emits_validation_class_and_routes_device_error_to_rollback() {
        let _lock = crate::ar::generation_test_lock();

        // Validation error emits class="validation", rolled_back=false and terminates
        // without routing into fail-closed rollback (kills L9 and L10).
        let mut sink = Vec::new();
        {
            let _attempt = AttemptGuard::enter("media-prep-val", 98_101);
            let step = apply_media_prep(
                MediaPrep::Validation("corrupt png".into()),
                GenerationRoute::DotsOcr,
                &mut sink,
                "media-prep-val",
            );
            assert!(matches!(step, MediaPrepStep::Terminated));
        }
        let val_json: serde_json::Value =
            serde_json::from_slice(&sink).expect("validation wire json");
        assert_eq!(val_json["type"], "error");
        assert_eq!(val_json["id"], "media-prep-val");
        assert_eq!(val_json["class"], "validation");
        assert_eq!(val_json["retryable"], false);
        assert_eq!(val_json["rolled_back"], false);
        assert_eq!(val_json["message"], "corrupt png");

        // Device error writes nothing to wire here and routes into fail-closed rollback.
        let mut dev_sink = Vec::new();
        {
            let _attempt = AttemptGuard::enter("media-prep-dev", 98_102);
            let step = apply_media_prep(
                MediaPrep::DeviceError("hip OOM".into()),
                GenerationRoute::DotsOcr,
                &mut dev_sink,
                "media-prep-dev",
            );
            match step {
                MediaPrepStep::Rollback(msg) => assert_eq!(msg, "hip OOM"),
                _ => panic!("DeviceError must route to MediaPrepStep::Rollback"),
            }
        }
        assert!(dev_sink.is_empty());

        // Abort emits engine cancel with 0 completion tokens and terminates.
        let mut abort_sink = Vec::new();
        {
            let _attempt = AttemptGuard::enter("media-prep-abort", 98_103);
            let step = apply_media_prep(
                MediaPrep::Aborted,
                GenerationRoute::DotsOcr,
                &mut abort_sink,
                "media-prep-abort",
            );
            assert!(matches!(step, MediaPrepStep::Terminated));
        }
        let abort_events: Vec<serde_json::Value> = std::str::from_utf8(&abort_sink)
            .expect("cancel utf8")
            .lines()
            .map(|line| serde_json::from_str(line).expect("cancel wire json"))
            .collect();
        let abort_done = abort_events.last().expect("cancel done event");
        assert_eq!(abort_done["finish_reason"], "aborted");
        assert_eq!(abort_done["completion_tokens"], 0);
        assert_eq!(abort_done["loop"], "engine");

        // Ready hands PrefillMedia straight through without emitting wire events.
        let mut ready_sink = Vec::new();
        let step = apply_media_prep(
            MediaPrep::Ready(Box::new(empty_prefill_media())),
            GenerationRoute::DotsOcr,
            &mut ready_sink,
            "media-prep-ready",
        );
        assert!(matches!(step, MediaPrepStep::Ready(_)));
        assert!(ready_sink.is_empty());
    }

    /// A malformed Inkling-2-Mini tool call fails the engine turn as a
    /// `validation` error with the legacy message; an engine fault stays
    /// `gpu` and names its route.
    #[test]
    fn a_malformed_inkling_tool_call_is_a_validation_error() {
        use super::super::inkling::InklingWire;
        use hipfire_runtime::emit_text::MessageFrameMarkers;
        let _lock = crate::ar::generation_test_lock();
        let tools = [serde_json::json!({"type": "function", "function": {"name": "get"}})];
        let wire = InklingWire {
            markers: MessageFrameMarkers {
                message_open: 1,
                message_close: 2,
                reasoning: 3,
                text: 4,
                protocol: Vec::new(),
                invoke_json: Some(5),
                invoke_text: Some(6),
            },
            tools: Some(&tools),
            eos: 7,
        };
        let tokenizer = hipfire_runtime::tokenizer::Tokenizer::from_hf_json(
            r#"{"model":{"type":"BPE","vocab":{"x":0},"merges":[]}}"#,
        )
        .unwrap();
        let (mut conversation, mut seq_pos, prompt) = (Vec::new(), 0, [0u32]);
        let mut stdout = std::io::stdout();
        let mut emitter = wire.open(Host {
            id: "inkling-malformed",
            out: &mut stdout,
            conversation: &mut conversation,
            seq_pos: &mut seq_pos,
            tokenizer: &tokenizer,
            prompt: &prompt,
            t0: Instant::now(),
        });
        emitter.commit_prompt();
        // A text tool invocation, which no template emits; the turn then
        // ends on EOS (not a length cut).
        for token in [1, 6, 2] {
            emitter.emit(token).unwrap();
        }
        let error = emitter.finish(false).unwrap_err();
        assert_eq!(error.1, "validation");
        let rolled_back = RollbackEpilogue {
            rolled_back: true,
            context: None,
        };
        let wire_error = |error: (String, &'static str)| {
            let mut sink = Vec::new();
            let _attempt = AttemptGuard::enter("inkling-malformed", 98_104);
            emit_rollback_error(
                &mut sink,
                "inkling-malformed",
                GenerationRoute::InklingAr,
                error,
                &rolled_back,
            );
            serde_json::from_slice::<serde_json::Value>(&sink).expect("error wire json")
        };
        let malformed = wire_error(error);
        assert_eq!(malformed["type"], "error");
        assert_eq!(malformed["class"], "validation");
        assert_eq!(malformed["retryable"], false);
        assert_eq!(malformed["rolled_back"], true);
        assert_eq!(
            malformed["message"],
            "malformed Inkling-2-Mini tool call: text tool invocation is not supported"
        );
        let fault = wire_error(("hip fault".into(), "gpu"));
        assert_eq!(fault["class"], "gpu");
        assert_eq!(
            fault["message"],
            format!("{} engine: hip fault", GenerationRoute::InklingAr.name())
        );
        // A device OOM is still a retryable `overload`.
        let oom = wire_error(("hipMalloc: out of memory".into(), "gpu"));
        assert_eq!(
            (oom["class"].as_str(), oom["retryable"].as_bool()),
            (Some("overload"), Some(true))
        );
    }

    /// A malformed Gemma 4 tool call whose text quotes "out of memory" stays
    /// a `validation` error after the rollback, never a retryable `overload`.
    #[test]
    fn a_malformed_tool_call_quoting_out_of_memory_stays_validation() {
        use super::super::gemma::Gemma4Wire;
        let _lock = crate::ar::generation_test_lock();
        let tokenizer = hipfire_runtime::tokenizer::Tokenizer::from_hf_json(
            r#"{"model":{"type":"BPE","vocab":{"<|tool_call>call:f{out of memory}":0},"merges":[]}}"#,
        )
        .unwrap();
        let wire = Gemma4Wire {
            enable_thinking: false,
            max_think_tokens: 0,
            tools: true,
            stop: &[1],
        };
        let (mut conversation, mut seq_pos) = (Vec::new(), 0);
        let mut stdout = std::io::stdout();
        let mut emitter = wire.open(Host {
            id: "gemma-oom-text",
            out: &mut stdout,
            conversation: &mut conversation,
            seq_pos: &mut seq_pos,
            tokenizer: &tokenizer,
            prompt: &[],
            t0: Instant::now(),
        });
        emitter.commit_prompt();
        emitter.emit(0).unwrap();
        emitter.emit(1).unwrap();
        let error = emitter.finish(false).unwrap_err();
        assert_eq!(error.1, "validation");
        let mut sink = Vec::new();
        {
            let _attempt = AttemptGuard::enter("gemma-oom-text", 98_105);
            emit_rollback_error(
                &mut sink,
                "gemma-oom-text",
                GenerationRoute::Gemma4Ar,
                error,
                &RollbackEpilogue {
                    rolled_back: true,
                    context: None,
                },
            );
        }
        let wire: serde_json::Value = serde_json::from_slice(&sink).expect("error wire json");
        assert_eq!(
            (wire["class"].as_str(), wire["retryable"].as_bool()),
            (Some("validation"), Some(false))
        );
    }

    #[test]
    fn unclosed_lfm3_tool_call_rolls_back_as_validation_unless_cancelled() {
        use super::super::lfm3::Lfm3Wire;
        use hipfire_engine::terminal::apply_terminal_control;
        use hipfire_runtime::tokenizer::Tokenizer;

        let _lock = crate::ar::generation_test_lock();
        let id = "lfm3-unclosed";
        let tokenizer = Tokenizer::from_hf_json(
            r#"{"model":{"type":"BPE","vocab":{"<tool_call>":0},"merges":[]}}"#,
        )
        .unwrap();
        let protocol = Lfm3Wire {
            eos: &[],
            stop: &[],
            tools: true,
            started_in_think: false,
        };
        for (attempt, cancel) in [(98_106, false), (98_107, true)] {
            let _attempt = AttemptGuard::enter(id, attempt);
            let mut stdout = std::io::stdout();
            let (mut conversation, mut seq_pos) = (Vec::new(), 0);
            let mut emitter = protocol.open(Host {
                id,
                out: &mut stdout,
                conversation: &mut conversation,
                seq_pos: &mut seq_pos,
                tokenizer: &tokenizer,
                prompt: &[],
                t0: Instant::now(),
            });
            emitter.emit(0).unwrap();
            if cancel {
                apply_terminal_control("abort", id, attempt);
            }
            let mut rollback = None;
            let terminal = finish_after_drain(
                Exit::Finished(Finish::Stop),
                Ok(()),
                &mut *emitter,
                |_, error| rollback = Some(error),
            );
            assert!(terminal.is_none());
            let error = rollback.expect("the request must roll back");
            if cancel {
                assert_eq!(error, None);
                continue;
            }
            let mut wire = Vec::new();
            emit_rollback_error(
                &mut wire,
                id,
                GenerationRoute::LfmAr,
                error.expect("unclosed tool call"),
                &RollbackEpilogue {
                    rolled_back: true,
                    context: None,
                },
            );
            let event: serde_json::Value = serde_json::from_slice(&wire).unwrap();
            assert_eq!(event["type"], "error");
            assert_eq!(event["id"], id);
            assert_eq!(event["class"], "validation");
            assert_eq!(event["retryable"], false);
            assert_eq!(event["rolled_back"], true);
            assert_eq!(
                event["message"],
                "lfm_ar engine: malformed tool protocol: unclosed <tool_call> span at end of output"
            );
        }
    }

    #[test]
    fn lfm3_finish_after_drain_keeps_drain_faults_and_clean_terminals() {
        use super::super::lfm3::Lfm3Wire;
        use hipfire_engine::terminal::apply_terminal_control;
        use hipfire_runtime::tokenizer::Tokenizer;

        let _lock = crate::ar::generation_test_lock();
        let id = "lfm3-drain";
        let tokenizer = Tokenizer::from_hf_json(
            r#"{"model":{"type":"BPE","vocab":{"<tool_call>":0},"merges":[]}}"#,
        )
        .unwrap();
        let protocol = Lfm3Wire {
            eos: &[],
            stop: &[],
            tools: true,
            started_in_think: false,
        };
        type Rolled = Option<Option<(String, &'static str)>>;
        let cases: [(
            u64,
            Exit,
            Result<(), String>,
            bool,
            bool,
            Option<&str>,
            Rolled,
        ); 3] = [
            // A drain fault beats a late cancel and keeps class gpu.
            (
                98_108,
                Exit::Finished(Finish::Stop),
                Err("sync".into()),
                true,
                true,
                None,
                Some(Some(("drain failed: sync".into(), "gpu"))),
            ),
            // A clean finish returns its terminal and does not roll back.
            (
                98_109,
                Exit::Finished(Finish::Stop),
                Ok(()),
                false,
                false,
                Some("stop"),
                None,
            ),
            // A length cap releases an unclosed span as a length terminal.
            (
                98_110,
                Exit::Finished(Finish::Length),
                Ok(()),
                true,
                false,
                Some("length"),
                None,
            ),
        ];
        for (attempt, exit, drained, tool, cancel, finish, rolled) in cases {
            let _attempt = AttemptGuard::enter(id, attempt);
            let mut stdout = std::io::stdout();
            let (mut conversation, mut seq_pos) = (Vec::new(), 0);
            let mut emitter = protocol.open(Host {
                id,
                out: &mut stdout,
                conversation: &mut conversation,
                seq_pos: &mut seq_pos,
                tokenizer: &tokenizer,
                prompt: &[],
                t0: Instant::now(),
            });
            if tool {
                emitter.emit(0).unwrap();
            }
            if cancel {
                apply_terminal_control("abort", id, attempt);
            }
            let mut rollback = None;
            let terminal = finish_after_drain(exit, drained, &mut *emitter, |_, error| {
                rollback = Some(error)
            });
            assert_eq!(
                terminal.map(|(reason, _)| reason),
                finish,
                "attempt {attempt}"
            );
            assert_eq!(rollback, rolled, "attempt {attempt}");
        }
    }

    #[test]
    fn cancellation_after_drain_precedes_finish_errors_but_not_drain_faults() {
        let mut checked_abort = false;
        let exit = settle_after_drain(Exit::Finished(Finish::Stop), Ok(()), || {
            checked_abort = true;
            true
        });
        assert_eq!(exit, Exit::Aborted);
        assert!(checked_abort);

        let mut checked_abort = false;
        let exit = settle_after_drain(
            Exit::Finished(Finish::Stop),
            Err("synchronize failed".into()),
            || {
                checked_abort = true;
                true
            },
        );
        assert_eq!(
            exit,
            Exit::Failed("drain failed: synchronize failed".into())
        );
        assert!(!checked_abort);
    }
}
