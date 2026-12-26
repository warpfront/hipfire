// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! One engine-loop request, for any model that declares a `MeshFamily` and
//! any device set: the load's mesh (`LoadedModel::pp_gpus`) or the daemon's
//! device as a one-owner mesh. Admission, budget, `gen_start`, the batch-of-one
//! [`drive`], metrics, the terminal and the one attested rollback live here.

use super::chatml::{Host, ProtocolEmit, WireProtocol};
use super::mesh::MeshForwards;
use super::spec::{DraftForwards, Plan, SpecDone, SpecRequest};
use super::vision::{prepare_prefill_media, MediaPrep};
use super::{admit_budget, drive, DoneMetrics, Exit, Finish, Forwards, Next, RequestRun};
use crate::ar::{
    emit_active_route_done_value, emit_engine_cancel, emit_generation_start, GenerationRoute,
};
use crate::common::{emit_fail_closed_error, emit_spec_cancel_after_rollback, RollbackEpilogue};
use hipfire_engine::emit::{emit_active_attempt_error, stage_terminal_tool_calls};
use hipfire_engine::terminal::{await_client_terminal_commit, ClientTerminalDecision};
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

/// Multimodal prompt inputs prepared by `engine::vision::run_vision` before
/// encoding unencoded images inside [`run_multimodal`].
#[derive(Clone, Copy)]
pub(super) struct MultimodalInput<'a> {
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
        |model, gpu, mm, estimate, stdout| {
            apply_media_prep(
                prepare_prefill_media(model, gpu, mm.expanded, mm.payloads, estimate, id),
                route,
                stdout,
                id,
            )
        },
        super::serve::plan_reuse_media_with_resume,
        |stdout, runner, gpus, error| unattested_record(stdout, id, runner, gpus, error),
    )
}

#[allow(clippy::too_many_arguments)]
fn prepare_reuse_with<M: ?Sized>(
    model: &mut M,
    runner: &mut MeshRunner,
    gpus: &mut Gpus,
    drafter: Option<&mut (dyn Speculator + 'static)>,
    prompt: &[u32],
    multimodal: Option<MultimodalInput<'_>>,
    stdout: &mut Stdout,
    peek: impl FnOnce(
        &M,
        &[LaneRecord],
        &[u32],
        Option<&MediaIdentity>,
        Option<&dyn Speculator>,
    ) -> usize,
    prepare: impl FnOnce(
        &M,
        &mut rdna_compute::Gpu,
        MultimodalInput<'_>,
        usize,
        &mut Stdout,
    ) -> MediaPrepStep,
    plan: impl FnOnce(
        &mut M,
        &mut Vec<LaneRecord>,
        &mut Gpus,
        &[u32],
        Option<&MediaIdentity>,
        Option<&mut (dyn Speculator + 'static)>,
    ) -> Result<(usize, Option<usize>), LaneTransferError>,
    on_error: impl FnOnce(&mut Stdout, &mut MeshRunner, &Gpus, LaneTransferError) -> Outcome,
) -> Result<(ReuseMedia, usize, Option<usize>), Outcome> {
    let media_id = multimodal.map(|mm| &mm.expanded.media);
    let mut media = ReuseMedia::default();
    let plan = media.plan(
        (model, &mut runner.records, &mut *gpus, drafter),
        multimodal,
        |(model, records, _, drafter)| peek(model, records, prompt, media_id, drafter.as_deref()),
        |(model, _, gpus, _), mm, estimate| {
            prepare(model, &mut gpus.devices[0], mm, estimate, stdout)
        },
        |(model, records, gpus, drafter)| plan(model, records, gpus, prompt, media_id, drafter),
    );
    match plan {
        Ok(Some((reused, resume_from))) => Ok((media, reused, resume_from)),
        Ok(None) => Err(Outcome::Served),
        Err(error) => {
            if let Some(pm) = media.prefill_media {
                pm.free_gpu(&mut gpus.devices[0]);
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
pub(super) fn run_multimodal(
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Qwen4ArTopology {
    Ep,
    Pp,
}

fn qwen4_ar_topology_for(
    topology: &str,
    has_pp_gpus: bool,
) -> Result<Option<Qwen4ArTopology>, String> {
    match (topology, has_pp_gpus) {
        ("single", false) => Ok(None),
        ("ep", false) => Ok(Some(Qwen4ArTopology::Ep)),
        ("pp", true) => Ok(Some(Qwen4ArTopology::Pp)),
        ("single", true) => Err("Qwen4 Single has an unexpected PP Gpus owner".into()),
        ("ep", true) => Err("Qwen4 EP must not use a PP Gpus owner".into()),
        ("pp", false) => Err("Qwen4 PP has no Gpus owner".into()),
        (other, _) => Err(format!("unsupported Qwen4 topology `{other}`")),
    }
}

pub(super) fn qwen4_ar_topology(
    bundle: &hipfire_arch_qwen4::bundle::Qwen4Bundle,
    has_pp_gpus: bool,
) -> Result<Option<Qwen4ArTopology>, String> {
    qwen4_ar_topology_for(bundle.lane_topology(), has_pp_gpus)
}
fn qwen4_ar_explicit_for(configured: Option<bool>) -> bool {
    super::runs_on_engine_explicit_for(configured, GenerationRoute::Qwen4Ar)
}

fn qwen4_ar_topology_admits(
    bundle: &hipfire_arch_qwen4::bundle::Qwen4Bundle,
    topology: Qwen4ArTopology,
    device_count: usize,
    has_tokenizer: bool,
    has_speculator: bool,
    has_checkpoints: bool,
) -> Result<(), String> {
    if !qwen4_ar_explicit_for(hipfire_runtime::config::get().engine_loop) {
        return Err("Qwen4 EP/PP AR needs an explicit engine request".into());
    }
    if has_speculator {
        return Err("a speculator is attached".into());
    }
    if !has_tokenizer {
        return Err("the model has no tokenizer".into());
    }
    if has_checkpoints {
        return Err("Qwen4 mesh AR cannot restore speculative checkpoints".into());
    }
    if !bundle.config.profile.is_flash_next() && !bundle.config.profile.is_moe_35b() {
        return Err(format!(
            "the Qwen4 engine does not run the {} profile on the AR route",
            bundle.config.profile.id()
        ));
    }
    let device_count_admitted = match topology {
        Qwen4ArTopology::Ep => device_count == 1,
        Qwen4ArTopology::Pp => (2..=8).contains(&device_count),
    };
    if !device_count_admitted {
        return Err(format!(
            "Qwen4 {topology:?} AR needs an admitted owner set, got {device_count} devices"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod qwen4_ar_topology_tests {
    use super::{qwen4_ar_explicit_for, qwen4_ar_topology_for, Qwen4ArTopology};

    #[test]
    fn qwen4_ar_topology_requires_the_matching_owner() {
        assert_eq!(qwen4_ar_topology_for("single", false), Ok(None));
        assert_eq!(
            qwen4_ar_topology_for("ep", false),
            Ok(Some(Qwen4ArTopology::Ep))
        );
        assert_eq!(
            qwen4_ar_topology_for("pp", true),
            Ok(Some(Qwen4ArTopology::Pp))
        );
        for (topology, has_pp_gpus) in [
            ("single", true),
            ("ep", true),
            ("pp", false),
            ("synthetic", false),
        ] {
            assert!(
                qwen4_ar_topology_for(topology, has_pp_gpus).is_err(),
                "{topology} with pp_gpus={has_pp_gpus}"
            );
        }
    }

    #[test]
    fn qwen4_mesh_ar_is_explicit_only() {
        assert!(qwen4_ar_explicit_for(Some(true)));
        assert!(!qwen4_ar_explicit_for(None));
        assert!(!qwen4_ar_explicit_for(Some(false)));
    }
}

fn qwen4_mesh_spec(m: &mut LoadedModel) -> Result<Option<usize>, String> {
    let Some(bundle) = m.qwen4() else {
        return Ok(None);
    };
    if qwen4_ar_topology(bundle, m.pp_gpus.is_some())?.is_none() {
        return Ok(None);
    }
    let layers = bundle.config.num_hidden_layers;
    if !super::runs_on_engine_explicit(GenerationRoute::Qwen4Spec) {
        return Err("Qwen4 mesh verification needs an explicit engine request".into());
    }
    if !m.prefill_checkpoints.is_empty() || !m.dflash_checkpoints.is_empty() {
        return Err("Qwen4 mesh verification cannot restore single-device checkpoints".into());
    }
    let native = m
        .speculator
        .as_deref_mut()
        .and_then(|d| d.drafter_any_mut())
        .is_some_and(|d| d.is::<hipfire_arch_qwen4::mtp_spec::Qwen4MtpDrafter>());
    if !native
        || m.tokenizer.is_none()
        || m.state
            .as_deref_mut()
            .and_then(|s| s.spec_target())
            .is_none()
    {
        return Err("Qwen4 mesh verification requires a native MTP target and drafter".into());
    }
    Ok(Some(layers))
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
    let mesh_layers = if request.spec.is_some() {
        match qwen4_mesh_spec(m) {
            Ok(layers) => layers,
            Err(reason) => return Outcome::Declined(reason),
        }
    } else if let Some(bundle) = m.qwen4() {
        match qwen4_ar_topology(bundle, m.pp_gpus.is_some()) {
            Ok(Some(_)) => Some(bundle.config.num_hidden_layers),
            Ok(None) => None,
            Err(reason) => return Outcome::Declined(reason),
        }
    } else {
        None
    };
    let Some(n_layers) = m
        .state
        .as_deref_mut()
        .and_then(|state| state.mesh_family())
        .map(|family| family.n_layers())
        .or(mesh_layers)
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
    if let Some(mut gpus) = m.pp_gpus.take() {
        let outcome = with_runner(m, &gpus.mesh.clone(), |m, runner| {
            if mesh_layers.is_some() && job.request.spec.is_some() {
                return job.serve_spec(m, runner, &mut gpus, Some(gpu));
            }
            job.serve(m, runner, &mut gpus)
        });
        m.pp_gpus = Some(gpus);
        return outcome.unwrap_or_else(Outcome::Declined);
    }
    on_one_owner(m, gpu, n_layers, |m, runner, gpus| {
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
    if spec && qwen4_mesh_spec(m)?.is_some() {
        return Ok(());
    }
    if !spec {
        let has_pp_gpus = m.pp_gpus.is_some();
        let device_count = m.pp_gpus.as_ref().map_or(1, |gpus| gpus.devices.len());
        let has_tokenizer = m.tokenizer.is_some();
        let has_speculator = m.speculator.is_some();
        let has_checkpoints = !m.prefill_checkpoints.is_empty() || !m.dflash_checkpoints.is_empty();
        if let Some(bundle) = m.qwen4() {
            if let Some(topology) = qwen4_ar_topology(bundle, has_pp_gpus)? {
                return qwen4_ar_topology_admits(
                    bundle,
                    topology,
                    device_count,
                    has_tokenizer,
                    has_speculator,
                    has_checkpoints,
                );
            }
        }
    }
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
        .is_some_and(|d| !matches!(m.arch_id, 10 | 11) || d.name() != "ngram")
    {
        // AR rollback only resets the target. MiniMax and LFM2's CPU n-gram
        // drafters have no target state and take no part in a sampled AR request.
        return Err("a speculator is attached".into());
    }
    let (Some(state), Some(_)) = (m.state.as_deref_mut(), m.tokenizer.as_ref()) else {
        return Err("the model has no state or tokenizer".into());
    };
    if spec && state.spec_target().is_none() {
        return Err("the model is no speculative target".into());
    }
    let family = state
        .mesh_family()
        .ok_or("the model declares no engine family")?;
    family.admit(gpus)
}

/// Run `body` on the daemon's device lent as the load's one-owner mesh, with
/// the load's runner on it. `Err`: no mesh or runner (nothing ran).
pub(super) fn on_one_owner<R>(
    m: &mut LoadedModel,
    gpu: &mut rdna_compute::Gpu,
    n_layers: usize,
    body: impl FnOnce(&mut LoadedModel, &mut MeshRunner, &mut Gpus) -> R,
) -> Result<R, String> {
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

impl Job<'_> {
    fn serve(self, m: &mut LoadedModel, runner: &mut MeshRunner, gpus: &mut Gpus) -> Outcome {
        if self.request.spec.is_some() {
            return self.serve_spec(m, runner, gpus, None);
        }
        if self.route == GenerationRoute::Qwen4Ar {
            let has_tokenizer = m.tokenizer.is_some();
            let has_speculator = m.speculator.is_some();
            let has_checkpoints =
                !m.prefill_checkpoints.is_empty() || !m.dflash_checkpoints.is_empty();
            let device_count = gpus.devices.len();
            let topology = if let Some(bundle) = m.qwen4() {
                match qwen4_ar_topology(bundle, device_count > 1) {
                    Ok(Some(topology)) => qwen4_ar_topology_admits(
                        bundle,
                        topology,
                        device_count,
                        has_tokenizer,
                        has_speculator,
                        has_checkpoints,
                    )
                    .map(|()| Some(topology)),
                    Ok(None) => Ok(None),
                    Err(reason) => Err(reason),
                }
            } else {
                Ok(None)
            };
            match topology {
                Ok(Some(topology)) => return self.serve_qwen4_topology(m, runner, gpus, topology),
                Ok(None) => {}
                Err(reason) => return Outcome::Declined(reason),
            }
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
                        mm.expanded,
                        mm.payloads,
                        reused,
                        id,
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
                            error: Option<String>,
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
                Some(message) => emit_fail_closed_error(
                    emitter.out(),
                    Some(id),
                    &format!("{} engine: {message}", route.name()),
                    "gpu",
                    false,
                    &epilogue,
                ),
            }
        };
        if let Some(err) = pre_media_err {
            rollback(&mut *emitter, &mut *state, runner, gpus, Some(err), 0);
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
                rollback(&mut *emitter, &mut *state, runner, gpus, Some(error), 0);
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
        // A finished or aborted request is acknowledged only once its last
        // epochs drained (greedy decode and the prompt leave them in flight);
        // a failed drain is a device failure, not a client cancel.
        let exit = match (exit, runner.end(mesh_request, gpus)) {
            (Exit::Finished(_) | Exit::Aborted, Err(error)) => {
                Exit::Failed(format!("drain failed: {error}"))
            }
            (exit, _) => exit,
        };
        let finish = match exit {
            Exit::Finished(finish) => finish,
            Exit::Aborted => {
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
            Exit::Failed(error) => {
                rollback(
                    &mut *emitter,
                    &mut *state,
                    runner,
                    gpus,
                    Some(error),
                    run.generated(),
                );
                return Outcome::Served;
            }
        };
        let (finish_reason, tool_calls) = match emitter.finish(finish == Finish::Length) {
            Ok(terminal) => terminal,
            Err(error) => {
                rollback(
                    &mut *emitter,
                    &mut *state,
                    runner,
                    gpus,
                    Some(error),
                    run.generated(),
                );
                return Outcome::Served;
            }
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
    /// `Speculator` / `SpecTarget` seam on the target's devices; the session plan
    /// is the speculative one; a rollback also resets the drafter.
    fn serve_spec(
        self,
        m: &mut LoadedModel,
        runner: &mut MeshRunner,
        gpus: &mut Gpus,
        control: Option<&mut rdna_compute::Gpu>,
    ) -> Outcome {
        // Mesh MTP was admitted before run_inner lent out the PP owner.
        if control.is_none() && !m.qwen4().is_some_and(|b| b.ep_mesh().is_some()) {
            if let Err(reason) = load_declines(m, gpus, true) {
                return Outcome::Declined(reason);
            }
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
                ) {
                    // The DFlash handler already fitted the final prompt.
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
                        mm.expanded,
                        mm.payloads,
                        reused,
                        id,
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
                let target = model.spec_target().expect("admitted above");
                let (gpu, pp) = match control {
                    Some(gpu) => (gpu, Some(&mut *gpus)),
                    None => (&mut gpus.devices[0], None),
                };
                drive(
                    &mut run,
                    &mut DraftForwards {
                        gpu,
                        pp,
                        target,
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
                )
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

impl Job<'_> {
    fn serve_qwen4_topology(
        self,
        m: &mut LoadedModel,
        runner: &mut MeshRunner,
        gpus: &mut Gpus,
        topology: Qwen4ArTopology,
    ) -> Outcome {
        if let Some(message) = runner.quarantined() {
            emit_active_attempt_error(self.stdout, Some(self.id), message, "gpu", false, false);
            return Outcome::Served;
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
        if multimodal.is_some() {
            return Outcome::Declined("Qwen4 EP/PP engine AR does not accept media".into());
        }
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
        let (Some(state), Some(tokenizer)) = (state.as_deref_mut(), tokenizer.as_ref()) else {
            return Outcome::Declined("the model has no state or tokenizer".into());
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
        state.session_request_write_limit(prompt.len().saturating_add(budget).saturating_add(1));
        let Some(bundle) = crate::common::qwen4_owner(state) else {
            return Outcome::Declined("the model has no Qwen4 bundle".into());
        };
        let logits = match qwen4_topology_output_gpu(gpus, topology).and_then(|gpu| {
            gpu.alloc_tensor(&[bundle.config.vocab_size], rdna_compute::DType::F32)
                .map_err(|error| format!("Qwen4 logits allocation: {error:?}"))
        }) {
            Ok(logits) => logits,
            Err(reason) => return Outcome::Declined(reason),
        };
        let reused = match topology {
            Qwen4ArTopology::Ep => hipfire_runtime::arch_model::ArchModel::session_plan(
                &*bundle,
                prompt,
                hipfire_runtime::session_cache::SessionRoute::Ar,
            ),
            Qwen4ArTopology::Pp => bundle.pp_session_plan(
                gpus,
                prompt,
                hipfire_runtime::session_cache::SessionRoute::Ar,
            ),
        };
        let t0 = Instant::now();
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
        let mut run = RequestRun::new(prompt.len(), reused, budget, request.sampler, request.seed)
            .with_generated_only_penalties(request.generated_only_penalties);
        let (mut exit, prompt_done) = {
            let mut forwards = Qwen4TopologyForwards {
                bundle,
                gpus,
                topology,
                prompt,
                reused,
                logits: &logits,
                prompt_done: None,
            };
            let exit = drive(&mut run, &mut forwards, &mut *emitter);
            (exit, forwards.prompt_done)
        };
        if let Err(error) = qwen4_topology_output_gpu(gpus, topology)
            .and_then(|gpu| gpu.free_tensor(logits).map_err(|error| error.to_string()))
        {
            exit = Exit::Failed(format!("Qwen4 logits cleanup: {error}"));
        }
        let mut rollback = |emitter: &mut dyn ProtocolEmit,
                            state: &mut dyn hipfire_runtime::arch_model::ArchModel,
                            gpus: &mut Gpus,
                            error: Option<String>,
                            generated: usize| {
            *spec_deferred_seed = None;
            emitter.clear_history();
            asst_turn_cache.clear();
            if error.is_none() {
                state.session_commit_live_mesh(gpus, &[]);
            }
            let reset = qwen4_topology_reset(state, gpus, topology);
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
                Some(message) => emit_fail_closed_error(
                    emitter.out(),
                    Some(id),
                    &format!("{} engine: {message}", route.name()),
                    "gpu",
                    false,
                    &epilogue,
                ),
            }
        };
        let finish = match exit {
            Exit::Finished(finish) => finish,
            Exit::Aborted => {
                rollback(&mut *emitter, &mut *state, gpus, None, run.generated());
                return Outcome::Served;
            }
            Exit::Failed(error) => {
                rollback(
                    &mut *emitter,
                    &mut *state,
                    gpus,
                    Some(error),
                    run.generated(),
                );
                return Outcome::Served;
            }
        };
        let (finish_reason, tool_calls) = match emitter.finish(finish == Finish::Length) {
            Ok(terminal) => terminal,
            Err(error) => {
                rollback(
                    &mut *emitter,
                    &mut *state,
                    gpus,
                    Some(error),
                    run.generated(),
                );
                return Outcome::Served;
            }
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
            rollback(&mut *emitter, &mut *state, gpus, None, run.generated());
            return Outcome::Served;
        }
        state.session_commit_live_mesh(gpus, emitter.history());
        emitter.commit_turn(asst_turn_cache);
        emit_active_route_done_value(emitter.out(), &done);
        Outcome::Served
    }
}

struct Qwen4TopologyForwards<'a> {
    bundle: &'a mut hipfire_arch_qwen4::bundle::Qwen4Bundle,
    gpus: &'a mut Gpus,
    topology: Qwen4ArTopology,
    prompt: &'a [u32],
    reused: usize,
    logits: &'a rdna_compute::GpuTensor,
    prompt_done: Option<Instant>,
}

impl Forwards for Qwen4TopologyForwards<'_> {
    fn prefill(
        &mut self,
        rows: std::ops::Range<usize>,
    ) -> Result<(usize, Option<Vec<f32>>), String> {
        if rows.start != self.reused || rows.end != self.prompt.len() {
            return Err(format!(
                "Qwen4 topology prefill expected {}..{}, got {}..{}",
                self.reused,
                self.prompt.len(),
                rows.start,
                rows.end
            ));
        }
        match self.topology {
            Qwen4ArTopology::Ep => self
                .bundle
                .prefill_final(
                    &mut self.gpus.devices[0],
                    self.prompt,
                    self.reused,
                    self.logits,
                )
                .map_err(|error| error.to_string())?,
            Qwen4ArTopology::Pp => self
                .bundle
                .pp_prefill_final(self.gpus, self.prompt, self.reused, self.logits)
                .map_err(|error| error.to_string())?,
        }
        let row = qwen4_topology_output_gpu(self.gpus, self.topology)?
            .download_f32(self.logits)
            .map_err(|error| format!("Qwen4 prefill logits: {error:?}"))?;
        self.prompt_done = Some(Instant::now());
        Ok((rows.end, Some(row)))
    }

    fn decode(&mut self, token: Option<u32>, top1: bool) -> Result<(u32, Next), String> {
        let ran = match self.topology {
            Qwen4ArTopology::Ep => self
                .bundle
                .forward_token_or_argmax(&mut self.gpus.devices[0], token, self.logits)
                .map_err(|error| error.to_string())?,
            Qwen4ArTopology::Pp => self
                .bundle
                .pp_forward_token_or_argmax(self.gpus, token, self.logits)
                .map_err(|error| error.to_string())?,
        };
        let next = if top1 {
            Next::Device
        } else {
            Next::Logits(
                qwen4_topology_output_gpu(self.gpus, self.topology)?
                    .download_f32(self.logits)
                    .map_err(|error| format!("Qwen4 decode logits: {error:?}"))?,
            )
        };
        Ok((ran, next))
    }
}

fn qwen4_topology_output_gpu(
    gpus: &mut Gpus,
    topology: Qwen4ArTopology,
) -> Result<&mut rdna_compute::Gpu, String> {
    let owner = match topology {
        Qwen4ArTopology::Ep => 0,
        Qwen4ArTopology::Pp => gpus
            .mesh_output_owner()
            .ok_or("Qwen4 PP mesh has no output owner")?,
    };
    let gpu = gpus
        .devices
        .get_mut(owner)
        .ok_or("Qwen4 topology output device is unavailable")?;
    gpu.bind_thread()
        .map_err(|error| format!("Qwen4 output device bind: {error:?}"))?;
    Ok(gpu)
}

fn qwen4_topology_reset(
    state: &mut dyn hipfire_runtime::arch_model::ArchModel,
    gpus: &mut Gpus,
    topology: Qwen4ArTopology,
) -> Result<(), String> {
    let bundle =
        crate::common::qwen4_owner(state).ok_or("Qwen4 topology reset found a non-Qwen4 state")?;
    if topology == Qwen4ArTopology::Pp {
        return crate::common::qwen4_pp_reset_owners(bundle, gpus, None, false);
    }
    let gpu = gpus
        .devices
        .first_mut()
        .ok_or("Qwen4 EP reset has no root GPU")?;
    let reset = bundle.reset(gpu).map_err(|error| error.to_string());
    let drain = bundle
        .ep_mesh()
        .ok_or("Qwen4 EP reset lost its mesh")?
        .drain_after_reset(gpu);
    match (reset, drain) {
        (Ok(()), Ok(())) => Ok(()),
        (Err(error), Ok(())) | (Ok(()), Err(error)) => Err(error),
        (Err(reset), Err(drain)) => Err(format!("{reset}; EP drain after reset: {drain}")),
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
                            error: Option<String>| {
            // A client cancel past the prompt keeps what the target ran live
            // where it keeps sessions, as the legacy cancel does.
            if !state.pipeline_mesh()
                && error.is_none()
                && super::spec::keep_fed(state, gpus, emitter.history(), run.position, prompt.len())
            {
                emit_engine_cancel(route, emitter.out(), id, generated);
                return;
            }
            *spec_deferred_seed = None;
            emitter.clear_history();
            if !state.pipeline_mesh() && error.is_none() && keep_turn_start(state, gpus) {
                emit_engine_cancel(route, emitter.out(), id, generated);
                return;
            }
            asst_turn_cache.clear();
            // Else a client cancel keeps the snapshots the prompt already
            // captured (a failure drops them with the state).
            if error.is_none() {
                state.session_commit_live_mesh(gpus, &[]);
            }
            let reset = if state.pipeline_mesh() {
                let bundle =
                    crate::common::qwen4_owner(state).expect("admitted Qwen4 pipeline target");
                let draft = run.draft.as_mut().expect("a speculative request");
                crate::common::qwen4_pp_reset_owners(bundle, gpus, Some(&mut *draft.drafter), false)
            } else {
                let gpu = &mut gpus.devices[0];
                let mut reset = state.reset_session_state(gpu);
                if let Some(d) = run.draft.as_mut() {
                    reset = reset.and(d.drafter.reset(gpu));
                }
                if let Some(mesh) = crate::common::qwen4_owner(state).and_then(|b| b.ep_mesh()) {
                    reset.and(mesh.drain_after_reset(gpu))
                } else {
                    // The runner's reset drains and attests the device.
                    match (reset, state.mesh_family()) {
                        (Ok(()), Some(family)) => runner.reset(family, gpus),
                        (Ok(()), None) => Err("the model declares no engine family".into()),
                        (Err(error), _) => Err(error),
                    }
                }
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
                Some(message) => emit_fail_closed_error(
                    emitter.out(),
                    Some(id),
                    &format!("{} engine: {message}", route.name()),
                    "gpu",
                    false,
                    &epilogue,
                ),
            }
        };
        let finish = match exit {
            Exit::Finished(finish) => finish,
            Exit::Aborted => {
                rollback(emitter, run, None);
                return Outcome::Served;
            }
            Exit::Failed(error) => {
                rollback(emitter, run, Some(error));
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

    #[test]
    #[ignore = "requires a HIP device"]
    fn ready_embeddings_survive_reuse_and_are_freed_before_transfer_failure() {
        use hipfire_runtime::vision::{ImageFingerprint, MediaSlot, SpliceSpan};

        let mut gpus = Gpus::single(rdna_compute::Gpu::init().unwrap(), 1);
        let mut runner = MeshRunner::new(DeviceMesh::single().unwrap()).unwrap();
        let expanded = ExpandedPrompt {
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
        };
        let values = [1.25, -2.5];
        for fail in [false, true] {
            let tensor = gpus.devices[0].upload_f32(&values, &[1, 2]).unwrap();
            let parked = gpus.devices[0].pool_parked_bytes();
            let mut reported = false;
            let result = prepare_reuse_with(
                &mut (),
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
                |_, _, _, _, identity, drafter| {
                    assert_eq!(identity, Some(&expanded.media));
                    assert!(drafter.is_some());
                    if fail {
                        Err(LaneTransferError::Transferred("unpark".into()))
                    } else {
                        Ok((2, Some(1)))
                    }
                },
                |_, _, gpus, error| {
                    assert!(
                        matches!(error, LaneTransferError::Transferred(msg) if msg == "unpark")
                    );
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
                assert_eq!((reused, resume), (2, Some(1)));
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
}
