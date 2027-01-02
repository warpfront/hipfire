// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! The daemon side of the engine's N-request scheduler: the staged
//! continuous-batch admissions (`ContinuousBatchScheduler`) feed
//! [`Scheduler`], whose ticks run on the load's one-owner mesh through its
//! resident forward and the family's lanes ([`MeshLanes`]). Every
//! request keeps the singleton engine route's contract: its own RNG, the
//! batch of one's prompt cadence and session restore on the resident state,
//! `loop: engine` on its terminal. Between ticks the driver settles client
//! terminals, aborts queued requests, drains the inbox and admits arrivals.
//!
//! A request that finished on the resident state keeps it until the client
//! commits its terminal: the commit then keeps its conversation live in the
//! session cache, as the singleton does, and moves it into a lane record. A
//! request that finished in a lane keeps that lane as its conversation's
//! record once committed ([`LaneRecord`]); a cancel frees it.

mod slices;

use self::slices::Slices;
use super::chatml::{ChatMl, ChatMlStream, Host, WireProtocol};
use super::gemma::{Gemma4Stream, Gemma4Wire};
use super::glimmer::{GlimmerStream, GlimmerWire};
use super::inkling::{InklingStream, InklingWire};
use super::maple::{MapleStream, MapleWire};
use super::plain::PlainStream;
use super::sched::{Batch, Ended, Place, PromptSlice, Scheduler};
use super::spec::{DraftForwards, Plan, SpecDone, SpecRequest};
use super::vision::{prepare_prefill_media, MediaPrep};
use super::{admit_budget, DoneMetrics, Exit, Fallback, Finish, Next, RequestRun, Verdict};
use crate::ar::*;
use crate::batch::{
    drain_qwen_batch_inbox, handoff_started_in_think, is_vmm_batch_request_eligible,
    publish_terminal,
};
use crate::common::{
    emit_fail_closed_error_for_route, fail_closed_wire, fit_max_tokens_if, RollbackEpilogue,
    UNATTESTED_CANCEL_MESSAGE,
};
use crate::dense::inkling_capacity;
use hipfire_engine::emit::*;
use hipfire_engine::scheduler::*;
use hipfire_engine::terminal::*;
use hipfire_loader::{AsstTurnCache, LoadedModel};
use hipfire_runtime::arch_model::ArchModel;
use hipfire_runtime::batch_exact::RequestClass;
use hipfire_runtime::mesh_family::{
    DecodeOut, LanePick, LaneRecord, LaneTransferError, MeshLanes, MeshRequest, MeshRunner,
};
use hipfire_runtime::multi_gpu::Gpus;
use hipfire_runtime::sampler::SamplerConfig;
use hipfire_runtime::session_cache::SessionRoute;
use hipfire_runtime::spec::Speculator;
use hipfire_runtime::tokenizer::Tokenizer;
use hipfire_runtime::vision::{ExpandedPrompt, ImagePayload, MediaIdentity, PrefillMedia};
use std::io::{Stdout, Write};
use std::ops::Range;
use std::time::{Duration, Instant};

/// Serve the staged continuous batch of `route` on
/// the engine loop until no request is queued or live. `Err`: a
/// driver-level failure; every request it held got its terminal.
pub fn drive(
    sched: &mut ContinuousBatchScheduler,
    gpu: &mut rdna_compute::Gpu,
    m: &mut LoadedModel,
    params: VmmBatchParams,
    route: GenerationRoute,
    stdout: &mut Stdout,
    inbox: &mut DaemonInbox,
) -> Result<(), BatchDriveError> {
    let _serving = m.ple_serving_guard();
    // Every RequestRun samples with its own config and RNG: no cohort gate.
    sched.per_lane_sampling = true;
    if route == GenerationRoute::GlimmerAr {
        super::glimmer::clear_handoffs();
    }
    let state = m
        .state
        .as_deref_mut()
        .ok_or_else(|| BatchDriveError::Gpu("missing model state".into()))?;
    let n_layers = if route == GenerationRoute::Deepseek4Ar {
        state.n_layers()
    } else {
        state
            .mesh_family()
            .ok_or_else(|| BatchDriveError::Gpu("the model declares no engine family".into()))?
            .n_layers()
    };
    let mut driver = Driver {
        lives: (0..sched.max_batch).map(|_| None).collect(),
        core: Scheduler::new(
            route == GenerationRoute::Qwen4Ar
                && m.speculator.as_ref().is_some_and(|d| d.name() == "mtp"),
        ),
        max_batch_tokens: params.max_batch_tokens,
        route,
        gpu_arch: gpu.arch.clone(),
        poisoned: false,
        handoffs: Vec::new(),
        sep_prefill_tick: None,
        slices: Slices::new(params.lane_prefill_step_ms),
    };
    let result = super::run::on_one_owner(m, gpu, n_layers, |m, runner, gpus| {
        let result = driver.serve(sched, m, runner, gpus, stdout, inbox);
        let result = result.and(driver.slices.release(&mut gpus.devices[0]));
        if let Err(error) = &result {
            driver.fail_all(sched, m, runner, gpus, stdout, error);
        }
        result
    })
    .and_then(|result| result);
    // Requests handed to the singleton at assignment, whatever the result:
    // each owns its singleton transfer.
    publish_handoffs(inbox, &mut driver.handoffs);
    // An unattested rollback poisons the batch: the daemon drops the scheduler.
    result.map_err(|error| match driver.poisoned {
        true => BatchDriveError::Poisoned(error),
        false => BatchDriveError::Gpu(error),
    })
}

/// The singleton serves the handed-off requests after the batch, first
/// handed off first: a later one (whose overflow reset clears the turn
/// cache) must not run before an earlier one renders its replay.
fn publish_handoffs(inbox: &mut DaemonInbox, handoffs: &mut Vec<DaemonMsg>) {
    for handoff in handoffs.drain(..).rev() {
        inbox.push_front(handoff);
    }
}

/// One admitted request's host side.
struct Live {
    key: AttemptKey,
    admission: BatchGeneration,
    prompt: Vec<u32>,
    budget: usize,
    sampler: SamplerConfig,
    seed: u32,
    /// The client sent a seed: a sampled request then has a deterministic
    /// reference (`serve.batch_exact = seeded`).
    client_seeded: bool,
    wire: Wire,
    /// Lane identity (unique per request).
    tag: u64,
    t0: Instant,
    reused: usize,
    prompt_done: Option<Instant>,
    /// Its outputs while it is on the resident state.
    request: Option<MeshRequest>,
    /// Finished, its state still where it ran (`Resident` or `Lane`) until
    /// the terminal settles.
    held: Option<Place>,
    /// The committed conversation and stream kept past `commit_ready`.
    history: Vec<u32>,
    streamed: Vec<u32>,
    /// A speculative request: its drafter's configuration and `done` fields.
    spec: Option<SpecRequest>,
    /// The session route its drafter resumes on.
    spec_route: Option<SessionRoute>,
    window_stops: WindowStops,
    /// An unrepaired terminal window has no reusable live state.
    invalidated: bool,
    /// A speculative request in a window lane: its drafter's `done` fields
    /// at the park, its lane windows counted on.
    lane_spec: Option<SpecDone>,
    /// The steps by which it left the route it asked for, once each.
    fallback: Vec<(Fallback, String)>,
    /// An image request: its prompt's images, encoded at its begin.
    media: Option<LiveMedia>,
    /// The image encode at its begin was cancelled ([`End::Aborted`]) or
    /// found an invalid image (a `"validation"` [`End::Failed`]): its
    /// terminal needs no rollback ([`Ctx::settle`]).
    media_end: Option<End>,
}

/// An image request's expanded prompt and decoded images.
struct LiveMedia {
    expanded: ExpandedPrompt,
    payloads: Vec<ImagePayload>,
}

impl Live {
    /// The images of its prompt (none for a text request).
    fn media_identity(&self) -> MediaIdentity {
        self.media
            .as_ref()
            .map_or_else(MediaIdentity::empty, |m| m.expanded.media.clone())
    }

    fn fell_back(&mut self, step: Fallback, reason: &str) {
        if self.fallback.iter().all(|(s, _)| *s != step) {
            eprintln!("[engine] {}: {} ({reason})", self.key.id, step.kind());
            self.fallback.push((step, reason.to_string()));
        }
    }

    fn fallback_steps(&self) -> Vec<serde_json::Value> {
        self.fallback
            .iter()
            .map(|(step, reason)| serde_json::json!({ "kind": step.kind(), "reason": reason }))
            .collect()
    }

    /// Its fallbacks on `done` (and so on its `commit_ready`).
    fn stamp_fallback(&self, done: &mut serde_json::Value) {
        if !self.fallback.is_empty() {
            done["fallback"] = self.fallback_steps().into();
        }
    }

    /// It is the thread's current request for terminal stamping, with
    /// exactly its fallbacks (a cancel's `done`, [`emit_engine_cancel`]).
    fn publish_fallback(&self) {
        hipfire_runtime::semantic::set_fallback(
            &self.key.id,
            self.key.attempt_id,
            self.fallback_steps(),
        );
    }
}

/// A request's wire protocol and its stream state, as its route declares it.
enum Wire {
    /// Qwen4 AR and LLaMA AR.
    ChatMl {
        started_in_think: bool,
        tools: bool,
        stop: Vec<String>,
        min_tokens: usize,
        max_think_tokens: usize,
        eos: Vec<u32>,
        relative_pos: bool,
        skip_eos_commit: bool,
        stream: Box<ChatMlStream>,
    },
    /// Gemma 4 AR.
    Gemma {
        enable_thinking: bool,
        max_think_tokens: usize,
        stop: Vec<u32>,
        stream: Gemma4Stream,
    },
    /// Inkling-2 AR.
    Inkling {
        spec: InklingWire<'static>,
        stream: InklingStream,
    },
    /// Qwen2 AR and dots-ocr text AR.
    Plain {
        eos: Vec<u32>,
        include_total_ms: bool,
        stream: PlainStream,
    },
    /// Maple AR.
    Maple {
        spec: MapleWire,
        stream: MapleStream,
    },
    /// DeepSeek V4 DSML.
    Deepseek4 {
        stream: super::deepseek4::Deepseek4Stream,
    },
    /// MiniMax-M2 AR and n-gram streams.
    MiniMax { eos: Vec<u32>, stream: PlainStream },
    /// Muse Glimmer AR (its Harmony router forces no token).
    Glimmer {
        spec: GlimmerWire,
        stream: GlimmerStream,
    },
    /// LFM2.5 dense and MoE AR streams.
    Lfm2 {
        eos: Vec<u32>,
        stream: super::lfm2::Lfm2Stream,
    },
}

impl Wire {
    fn window_stops(&self, route: GenerationRoute, drafter: &str, greedy: bool) -> WindowStops {
        match self {
            Wire::ChatMl {
                min_tokens,
                max_think_tokens,
                ..
            } => WindowStops::chatml(route, drafter, greedy, *min_tokens, *max_think_tokens),
            Wire::Gemma {
                max_think_tokens, ..
            } if *max_think_tokens > 0 => WindowStops::Resident,
            _ => WindowStops::Lane,
        }
    }

    fn emit(
        &mut self,
        host: &mut Host<'_>,
        streamed: &mut Vec<u32>,
        token: u32,
    ) -> Result<(Verdict, Vec<u32>), String> {
        match self {
            Wire::ChatMl {
                started_in_think,
                tools,
                stop,
                min_tokens,
                max_think_tokens,
                eos,
                relative_pos,
                skip_eos_commit,
                stream,
            } => {
                let spec = ChatMl {
                    started_in_think: *started_in_think,
                    tools: *tools,
                    stop,
                    min_tokens: *min_tokens,
                    max_think_tokens: *max_think_tokens,
                    eos,
                    skip_eos_commit: *skip_eos_commit,
                };
                stream.emit_with_pos(&spec, host, streamed, token, *relative_pos)
            }
            Wire::Gemma {
                enable_thinking,
                max_think_tokens,
                stop,
                stream,
            } => {
                let spec = Gemma4Wire {
                    enable_thinking: *enable_thinking,
                    max_think_tokens: *max_think_tokens,
                    tools: false,
                    stop,
                };
                let out = stream.emit(&spec, host, token)?;
                if out.0 != Verdict::Eos {
                    streamed.push(token);
                }
                Ok(out)
            }
            Wire::Inkling { spec, stream } => {
                let out = stream.emit(spec, host, token)?;
                if out.0 != Verdict::Eos {
                    streamed.push(token);
                }
                Ok(out)
            }
            Wire::Plain { eos, stream, .. } | Wire::MiniMax { eos, stream } => {
                let out = stream.emit(eos, host, token)?;
                if out.0 != Verdict::Eos {
                    streamed.push(token);
                }
                Ok(out)
            }
            Wire::Lfm2 { eos, stream } => {
                let out = stream.emit(eos, host, token)?;
                if out.0 != Verdict::Eos {
                    streamed.push(token);
                }
                Ok(out)
            }
            Wire::Maple { spec, stream } => {
                let out = stream.emit(spec, host, token)?;
                if out.0 != Verdict::Eos {
                    streamed.push(token);
                }
                Ok(out)
            }
            Wire::Deepseek4 { stream } => stream.emit(host, streamed, token),
            Wire::Glimmer { spec, stream } => {
                let out = stream.emit(spec, host, token)?;
                if out.0 != Verdict::Eos {
                    streamed.push(token);
                }
                Ok(out)
            }
        }
    }

    fn prompt_committed(&mut self, host: &mut Host<'_>) {
        match self {
            Wire::MiniMax { stream, .. } => stream.emit_think_opener(host),
            Wire::Lfm2 { stream, .. } => stream.emit_think_opener(host),
            _ => {}
        }
    }
    /// [`super::Emit::window_cap`] of the request's stream.
    fn window_cap(&self) -> Option<usize> {
        match self {
            Wire::ChatMl {
                started_in_think,
                stream,
                ..
            } => stream.window_cap(*started_in_think),
            Wire::Gemma { .. }
            | Wire::Inkling { .. }
            | Wire::Plain { .. }
            | Wire::Maple { .. }
            | Wire::Deepseek4 { .. }
            | Wire::MiniMax { .. }
            | Wire::Glimmer { .. }
            | Wire::Lfm2 { .. } => None,
        }
    }

    fn finish(&mut self, out: &mut Stdout, id: &str, length: bool) -> super::chatml::Finished {
        match self {
            Wire::ChatMl { stream, .. } => stream.finish(out, length),
            Wire::Gemma { stream, .. } => stream.finish(out, id, length),
            Wire::Inkling { stream, .. } => stream.finish(out, id, length),
            Wire::Plain { stream, .. } | Wire::MiniMax { stream, .. } => {
                stream.finish(out, id, length)
            }
            Wire::Lfm2 { stream, .. } => stream.finish(out, id, length),
            Wire::Maple { stream, .. } => stream.finish(out, id, length),
            Wire::Deepseek4 { stream } => stream.finish(out, id, length),
            Wire::Glimmer { stream, .. } => Ok(stream.finish(out, id, length)),
        }
    }

    /// After the client committed: store the turn for reuse (ChatML, DSML and
    /// Glimmer; not LLaMA's `relative_pos` wire, whose history renders from
    /// text, see [`super::plain::render_llama_prompt`]).
    fn commit_turn(&mut self, tokenizer: &Tokenizer, streamed: &[u32], cache: &mut AsstTurnCache) {
        match self {
            Wire::ChatMl {
                started_in_think,
                tools,
                stop,
                min_tokens,
                max_think_tokens,
                eos,
                skip_eos_commit,
                stream,
                relative_pos: false,
                ..
            } => {
                let spec = ChatMl {
                    started_in_think: *started_in_think,
                    tools: *tools,
                    stop,
                    min_tokens: *min_tokens,
                    max_think_tokens: *max_think_tokens,
                    eos,
                    skip_eos_commit: *skip_eos_commit,
                };
                stream.commit_turn(&spec, tokenizer, streamed, cache);
            }
            Wire::Glimmer { spec, stream } => stream.commit_turn(spec, cache),
            Wire::Plain { stream, .. } => stream.commit_turn(streamed, cache),
            Wire::Lfm2 { stream, .. } => stream.commit_turn(tokenizer, streamed, cache),
            _ => {}
        }
        if let Wire::Deepseek4 { stream } = self {
            stream.commit_turn(streamed, cache);
        }
    }

    fn stamp_done(&self, done: &mut serde_json::Value, metrics: &DoneMetrics) {
        match self {
            Wire::Inkling { spec, .. } => spec.stamp_done(done, metrics),
            Wire::Maple { spec, .. } => spec.stamp_done(done, metrics),
            Wire::Glimmer { spec, .. } => spec.stamp_done(done, metrics),
            Wire::Gemma {
                enable_thinking,
                max_think_tokens,
                stop,
                ..
            } => {
                Gemma4Wire {
                    enable_thinking: *enable_thinking,
                    max_think_tokens: *max_think_tokens,
                    tools: false,
                    stop,
                }
                .stamp_done(done, metrics);
            }
            Wire::Plain {
                include_total_ms: true,
                ..
            } => {
                done["total_ms"] = ((metrics.total_ms * 10.0).round() / 10.0).into();
            }
            Wire::Deepseek4 { .. } => {
                done["drafter"] = "ar".into();
            }
            Wire::MiniMax { .. } | Wire::Lfm2 { .. } => {
                done["tok_s"] = done["decode_tok_s"].clone();
                done["total_ms"] = ((metrics.total_ms * 10.0).round() / 10.0).into();
            }
            _ => {}
        }
    }
}

struct Driver {
    lives: Vec<Option<Live>>,
    core: Scheduler,
    max_batch_tokens: usize,
    route: GenerationRoute,
    /// The device's arch (a drafter's n-gram takeover is per GPU).
    gpu_arch: String,
    /// A rollback or drain failed: the scheduler must never serve again.
    poisoned: bool,
    /// Requests handed to the singleton at assignment, in assignment order;
    /// published to the inbox front when the batch drains ([`publish_handoffs`]).
    handoffs: Vec<DaemonMsg>,
    /// Total separate prompt rows and the first start time in this tick.
    sep_prefill_tick: Option<(usize, Instant)>,
    slices: Slices,
}

pub(super) trait TickBatch: Batch {
    fn check_epoch(&mut self) -> Result<(), String>;
    fn settle(&mut self, core: &mut Scheduler, ended: Ended) -> Result<(), String>;
}

/// Return true when the driver must poll arrivals before the lane epoch.
/// On a failed drain, leave `ended` intact for the driver's error path.
pub(super) fn checked_tick(
    core: &mut Scheduler,
    batch: &mut impl TickBatch,
    run_prompts: bool,
    ended: &mut Vec<Ended>,
) -> Result<bool, String> {
    if run_prompts {
        ended.extend(core.prompts(batch));
        batch.check_epoch()?;
        if core.takes_arrivals() {
            return Ok(true);
        }
    }
    ended.extend(core.lanes_step(batch));
    batch.check_epoch()?;
    let mut attested = Ok(());
    for request in ended.drain(..) {
        attested = attested.and(batch.settle(core, request));
    }
    attested.map(|()| false)
}

/// A direct forward has no mesh ticket. A failed drain must stop every
/// route on the lent device, not only the current load.
fn drain_forward(runner: &mut MeshRunner, gpus: &mut Gpus, site: &str) -> Result<(), String> {
    let result = gpus.devices[0]
        .hip
        .device_synchronize()
        .map_err(|error| format!("{site} drain: {error:?}"));
    #[cfg(all(test, feature = "serve-fault-inject"))]
    let result = result.and_then(|()| {
        if ENGINE_DRAIN_FAULT.swap(false, std::sync::atomic::Ordering::SeqCst) {
            Err(format!("{site} drain: injected failure"))
        } else {
            Ok(())
        }
    });
    let Err(reason) = result else {
        return Ok(());
    };
    gpus.devices[0].quarantine_retained_replay_owners(&reason);
    runner.quarantine(gpus, reason.clone());
    Err(reason)
}

/// One tick's view of the model, the devices and the requests.
struct Ctx<'a> {
    sched: &'a mut ContinuousBatchScheduler,
    lives: &'a mut [Option<Live>],
    runner: &'a mut MeshRunner,
    state: &'a mut dyn ArchModel,
    gpus: &'a mut Gpus,
    tokenizer: &'a Tokenizer,
    stdout: &'a mut Stdout,
    conversation: &'a mut Vec<u32>,
    seq_pos: &'a mut usize,
    spec_deferred_seed: &'a mut Option<hipfire_loader::DeferredSpecSeed>,
    /// The load's drafter, while no speculative request owns it.
    speculator: &'a mut Option<Box<dyn Speculator>>,
    max_batch_tokens: usize,
    route: GenerationRoute,
    /// Fusion is experimental: its lane logits differ from standalone decode.
    mixed_prefill_lanes_disabled: bool,
    /// State moved and its reset did not complete. Stop before the next epoch.
    transfer_failure: Option<String>,
    sep_prefill_tick: &'a mut Option<(usize, Instant)>,
    slices: &'a mut Slices,
}

static NEXT_TAG: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

struct PeerWait<'a> {
    records: &'a [LaneRecord],
    joint_rows: &'a dyn Fn(&dyn MeshLanes) -> usize,
    received: Option<DaemonMsg>,
}

impl PeerWait<'_> {
    fn requeue(self, inbox: &mut DaemonInbox) -> bool {
        if let Some(msg) = self.received {
            inbox.push_front(msg);
            true
        } else {
            false
        }
    }
}

fn cold_ar(state: &dyn ArchModel, records: &[LaneRecord], prompt: &[u32]) -> bool {
    continued_record(records, prompt).is_none() && state.session_plan(prompt, SessionRoute::Ar) == 0
}

fn wait_for_peer(
    inbox: &mut DaemonInbox,
    active: usize,
    prefers_lane_prefill: bool,
    ar_lanes: bool,
    joint_rows: usize,
    rows: usize,
    cold: impl FnOnce() -> bool,
) -> Option<DaemonMsg> {
    if active == 1 && prefers_lane_prefill && ar_lanes && rows <= joint_rows && cold() {
        inbox.recv_timeout(Duration::from_millis(1)).ok()
    } else {
        None
    }
}

impl Driver {
    fn serve(
        &mut self,
        sched: &mut ContinuousBatchScheduler,
        m: &mut LoadedModel,
        runner: &mut MeshRunner,
        gpus: &mut Gpus,
        stdout: &mut Stdout,
        inbox: &mut DaemonInbox,
    ) -> Result<(), String> {
        loop {
            if let Some(message) = runner.quarantined() {
                return Err(message.to_owned());
            }
            let window_lane_committed = self.settle_terminals(sched, m, runner, gpus, stdout)?;
            let mut peer = PeerWait {
                records: &runner.records,
                joint_rows: &|lanes| lanes.joint_prompt_rows(gpus),
                received: None,
            };
            self.arrivals(sched, m, stdout, inbox, Some(&mut peer))?;
            // A client can refill a freed slot before the next DFlash2 window.
            let wait_for_refill = window_lane_committed
                && self.core.waits_for_refill()
                && m.speculator.as_ref().is_some_and(|d| d.name() == "dflash2");
            if wait_for_refill && sched.inbox.is_empty() && sched.active_count() < sched.max_batch {
                peer.received = peer
                    .received
                    .or_else(|| inbox.recv_timeout(Duration::from_millis(1)).ok());
            }
            if peer.requeue(inbox) {
                self.arrivals(sched, m, stdout, inbox, None)?;
            }
            if sched.active_count() == 0 && sched.inbox.is_empty() {
                return Ok(());
            }
            if !self.core.busy() {
                // Only terminals awaiting their client are left.
                std::thread::sleep(Duration::from_millis(1));
                continue;
            }
            let mut ended = Vec::new();
            if let Err(error) = self.tick(sched, m, runner, gpus, stdout, inbox, &mut ended) {
                // Requests that ended before the error and were not settled
                // hand their drafter back here: `fail_all` only reaches live
                // runs.
                for drafting in ended.into_iter().filter_map(|ended| ended.drafting) {
                    m.speculator.get_or_insert(drafting.drafter);
                }
                return Err(error);
            }
        }
    }

    /// One tick: the prompt epochs, with requests that arrive while the
    /// resident state is free joining its burst, then the lane epoch; every
    /// request that ended is settled (and leaves `ended`).
    #[allow(clippy::too_many_arguments)]
    fn tick(
        &mut self,
        sched: &mut ContinuousBatchScheduler,
        m: &mut LoadedModel,
        runner: &mut MeshRunner,
        gpus: &mut Gpus,
        stdout: &mut Stdout,
        inbox: &mut DaemonInbox,
        ended: &mut Vec<Ended>,
    ) -> Result<(), String> {
        self.sep_prefill_tick = None;
        let mut run_prompts = true;
        loop {
            let mut ctx = Ctx::of(
                &mut self.lives,
                self.max_batch_tokens,
                self.route,
                sched,
                m,
                runner,
                gpus,
                stdout,
                &mut self.sep_prefill_tick,
                &mut self.slices,
            )?;
            if !checked_tick(&mut self.core, &mut ctx, run_prompts, ended)
                .inspect_err(|_| self.poisoned = true)?
            {
                return Ok(());
            }
            run_prompts = self.arrivals(sched, m, stdout, inbox, None)?;
        }
    }

    /// Cancel the queued requests the client aborted, drain the inbox and
    /// admit what the batch scheduler assigns. Whether it admitted any.
    fn arrivals(
        &mut self,
        sched: &mut ContinuousBatchScheduler,
        m: &mut LoadedModel,
        stdout: &mut impl Write,
        inbox: &mut DaemonInbox,
        mut peer: Option<&mut PeerWait<'_>>,
    ) -> Result<bool, String> {
        self.cancel_queued(sched, stdout);
        let tokenizer = m.tokenizer.as_ref().ok_or("tokenizer missing")?;
        let batch_size = sched.max_batch;
        // A pending handoff takes no new arrival behind it: the batch drains
        // and the singleton serves it first; the inbox keeps the arrivals.
        let barrier = if !self.handoffs.is_empty() {
            None
        } else {
            drain_qwen_batch_inbox(
                sched,
                m,
                batch_size,
                is_vmm_batch_request_eligible,
                tokenizer,
                m.chat_template.as_ref(),
                self.route,
                stdout,
                inbox,
                true,
            )?
        };
        if let Some(barrier) = barrier {
            inbox.push_front(barrier);
        }
        let mut admitted = false;
        while let Some((key, ticket)) = sched.try_assign_one() {
            // A refusal can leave the next request alone and eligible to wait.
            let wait = peer.as_deref_mut().filter(|_| {
                sched.inbox.is_empty() && sched.max_batch > 1 && inbox.backlog.is_empty()
            });
            self.admit(
                sched,
                m,
                stdout,
                key,
                ticket,
                wait.map(|p| (p, &mut *inbox)),
            )?;
            admitted = true;
        }
        // The handoffs wait in `self.handoffs` until the batch drains.
        Ok(admitted)
    }

    fn cancel_queued(&self, sched: &mut ContinuousBatchScheduler, stdout: &mut dyn Write) {
        for key in sched.inbox.iter().cloned().collect::<Vec<_>>() {
            let Some(admission) = sched.pending.get(&key).map(|req| req.admission) else {
                continue;
            };
            if batch_check_abort(&key.id, key.attempt_id, admission) {
                let _scope =
                    BatchAttemptScope::enter_for_generation(&key.id, key.attempt_id, admission);
                emit_generation_start(self.route, stdout, &key.id, false);
                // Never admitted: a pre-admission cancel is legacy, as at the
                // inbox drain, with no fallback (it left no route).
                hipfire_runtime::semantic::set_fallback(&key.id, key.attempt_id, Vec::new());
                publish_terminal(
                    stdout,
                    || sched.abort_queued(&key, admission),
                    |out| {
                        emit_generation_cancel(self.route, out, &key.id, 0);
                    },
                );
            }
        }
    }

    /// Render and admit `key` (its scheduler lane `ticket.lane` is Running);
    /// a refusal is its terminal.
    fn admit(
        &mut self,
        sched: &mut ContinuousBatchScheduler,
        m: &mut LoadedModel,
        stdout: &mut dyn Write,
        key: AttemptKey,
        ticket: LaneTicket,
        wait: Option<(&mut PeerWait<'_>, &mut DaemonInbox)>,
    ) -> Result<(), String> {
        let idx = ticket.lane;
        let req = sched
            .pending
            .get(&key)
            .cloned()
            .ok_or("assigned request missing")?;
        let _scope =
            BatchAttemptScope::enter_for_generation(&key.id, key.attempt_id, ticket.admission);
        let route = self.route;
        let refuse = |sched: &mut ContinuousBatchScheduler,
                      stdout: &mut dyn Write,
                      message: &str,
                      class: &str| {
            publish_terminal(
                stdout,
                || sched.abort_lane(idx, &key, ticket.admission),
                |out| {
                    emit_generation_error(route, out, Some(&key.id), message, class, false, true);
                },
            );
        };
        // An image request (eligible only on a family that opts in,
        // `ArchModel::engine_lanes_take_images`): the singleton vision render.
        let mut media = None;
        let rendered = match route {
            _ if hipfire_engine::prompt::wire_has_image(&req.original_msg) => {
                crate::vision::qwen_vl_lane_prompt(m, &req.original_msg, req.max_think_tokens)
                    .map(|vl| {
                        let ids = vl.expanded.tokens.clone();
                        media = Some(LiveMedia {
                            expanded: vl.expanded,
                            payloads: vl.payloads,
                        });
                        (ids, vl.started_in_think)
                    })
                    .map_err(|message| (message, "validation"))
            }
            GenerationRoute::RaonAr | GenerationRoute::RaonSpec => {
                crate::raon::render_engine_request(m, &req)
            }
            GenerationRoute::Gemma4Ar => {
                super::gemma::render_request(m, &req).map(|ids| (ids, false))
            }
            GenerationRoute::InklingAr => {
                super::inkling::render_request(m, &req).map(|ids| (ids, false))
            }
            GenerationRoute::MiniMaxAr | GenerationRoute::MiniMaxSpec => {
                super::plain::render_minimax_request(m, &req)
            }
            GenerationRoute::GlimmerAr => {
                super::glimmer::render_request(m, &req).map(|ids| (ids, false))
            }
            GenerationRoute::LfmAr | GenerationRoute::LfmSpec => {
                super::lfm2::render_lfm2_request(m, &req)
            }
            GenerationRoute::Qwen2Ar => {
                super::plain::render_qwen2_request(m, &req).map(|ids| (ids, false))
            }
            GenerationRoute::DotsOcr => {
                super::plain::render_dots_request(m, &req).map(|ids| (ids, false))
            }
            GenerationRoute::LlamaAr => super::plain::render_llama_request(m, &req),
            GenerationRoute::MapleAr => super::maple::render_request(m, &req),
            GenerationRoute::Deepseek4Ar => super::deepseek4::render_request(m, &req),
            _ => crate::fn_batch::render_request(m, &req),
        };
        let (prompt, started_in_think) = match rendered {
            Ok(rendered) => rendered,
            Err((message, class)) => {
                refuse(sched, stdout, &message, class);
                return Ok(());
            }
        };
        if prompt.is_empty() {
            let message = format!("{} prompt rendered to zero tokens", route.name());
            refuse(sched, stdout, &message, "validation");
            return Ok(());
        }
        // A Glimmer prompt (with its assistant-turn replay) that may reach the
        // last rows goes to the singleton, which serves it whole, as legacy
        // does: a lane would refuse it or cut its budget.
        if route == GenerationRoute::GlimmerAr
            && glimmer_near_cap(prompt.len(), req.max_tokens, m.max_seq)
        {
            drop(_scope);
            let handoff = handoff_started_in_think(sched, idx, &key, &req, route)?;
            // The singleton prefills this render: its replay is resolved now.
            super::glimmer::note_handoff(&key, &req.original_msg, &prompt);
            self.handoffs.push(handoff);
            return Ok(());
        }
        // A running speculative request holds the load's drafter.
        let drafter = m.speculator.as_deref().or(self.core.drafter());
        // An image request decodes AR, as the singleton vision route does.
        let qwen_inputs = (media.is_none() && routes_per_request(route) && drafter.is_some())
            .then(|| crate::batch::batch_route_inputs(&req.original_msg, m, drafter));
        let request_route = qwen_inputs.as_ref().map_or(route, select_generation_route);
        let fit = req
            .original_msg
            .get("max_tokens_fit")
            .and_then(|v| v.as_bool())
            == Some(true);
        let Some(budget) = lane_budget(
            request_route,
            m,
            self.core.drafter(),
            fit,
            prompt.len(),
            req.max_tokens,
        ) else {
            drop(_scope);
            let handoff = handoff_started_in_think(sched, idx, &key, &req, route)?;
            self.handoffs.push(handoff);
            return Ok(());
        };
        let budget = match budget {
            Ok(budget) => budget,
            Err(message) => {
                let class = if req.max_tokens == 0 {
                    "validation"
                } else {
                    "context_length"
                };
                refuse(sched, stdout, &message, class);
                return Ok(());
            }
        };
        let wire = if route == GenerationRoute::Deepseek4Ar {
            let Some(eos_tok) = m.deepseek4().map(|bundle| bundle.eos_tok) else {
                refuse(
                    sched,
                    stdout,
                    "DeepSeek4 bundle missing on engine route",
                    "internal",
                );
                return Ok(());
            };
            Wire::Deepseek4 {
                stream: super::deepseek4::Deepseek4Stream::new(started_in_think, eos_tok),
            }
        } else if route == GenerationRoute::GlimmerAr {
            let spec = match super::glimmer::lane_wire(m, &req) {
                Ok(spec) => spec,
                Err(message) => {
                    refuse(sched, stdout, &message, "validation");
                    return Ok(());
                }
            };
            Wire::Glimmer {
                stream: GlimmerStream::new(&spec),
                spec,
            }
        } else if route == GenerationRoute::InklingAr {
            let spec = match super::inkling::lane_wire(m) {
                Ok(spec) => spec,
                Err(message) => {
                    refuse(sched, stdout, &message, "validation");
                    return Ok(());
                }
            };
            Wire::Inkling {
                stream: InklingStream::new(&spec),
                spec,
            }
        } else if route == GenerationRoute::Gemma4Ar {
            let spec = Gemma4Wire {
                enable_thinking: super::gemma::enable_thinking(&req),
                max_think_tokens: req.max_think_tokens,
                tools: false,
                stop: &[],
            };
            Wire::Gemma {
                stream: Gemma4Stream::new(&spec),
                enable_thinking: spec.enable_thinking,
                max_think_tokens: spec.max_think_tokens,
                stop: crate::dense::gemma4_stop_set(m),
            }
        } else if route == GenerationRoute::MapleAr {
            let spec = super::maple::lane_wire(m, &req, started_in_think);
            Wire::Maple {
                stream: MapleStream::new(&spec),
                spec,
            }
        } else if request_route == GenerationRoute::MiniMaxAr {
            let Some(state) = m.state.as_deref() else {
                refuse(sched, stdout, "MiniMax bundle missing", "validation");
                return Ok(());
            };
            Wire::MiniMax {
                eos: state.eos_ids(),
                stream: PlainStream::new_minimax(started_in_think),
            }
        } else if request_route == GenerationRoute::LfmAr {
            let Some(state) = m.state.as_deref() else {
                refuse(sched, stdout, "LFM2 bundle missing", "validation");
                return Ok(());
            };
            let stop = match hipfire_runtime::stop_sequence::parse_stop_field(
                req.original_msg.get("stop"),
            ) {
                Ok(stop) => stop,
                Err(error) => {
                    refuse(sched, stdout, &error.to_string(), "validation");
                    return Ok(());
                }
            };
            let (tool_open_tok, tool_close_tok) =
                m.tokenizer.as_ref().map_or((None, None), |tok| {
                    (
                        tok.special_token_id("<|tool_call_start|>"),
                        tok.special_token_id("<|tool_call_end|>"),
                    )
                });
            Wire::Lfm2 {
                eos: state.eos_ids(),
                stream: super::lfm2::Lfm2Stream::new(
                    started_in_think,
                    &stop,
                    tool_open_tok,
                    tool_close_tok,
                ),
            }
        } else if matches!(route, GenerationRoute::Qwen2Ar | GenerationRoute::DotsOcr) {
            let eos = m
                .state
                .as_deref()
                .map_or_else(Vec::new, |state| state.eos_ids());
            Wire::Plain {
                eos,
                include_total_ms: route == GenerationRoute::Qwen2Ar,
                stream: if route == GenerationRoute::Qwen2Ar {
                    PlainStream::new_cached()
                } else {
                    PlainStream::new()
                },
            }
        } else {
            // The vision route caps an image turn's thinking at 256 tokens
            // when the client sets no cap.
            let max_think_tokens = match (&media, req.max_think_tokens) {
                (Some(_), 0) => 256,
                (_, cap) => cap,
            };
            let min_tokens = hipfire_runtime::stop_sequence::parse_min_tokens_field(
                req.original_msg.get("min_tokens"),
                req.max_tokens,
            );
            // An image request keeps the singleton vision route's wire: no
            // stop sequences.
            let stop = match &media {
                Some(_) => Ok(Vec::new()),
                None => {
                    hipfire_runtime::stop_sequence::parse_stop_field(req.original_msg.get("stop"))
                        .map_err(|e| e.to_string())
                }
            };
            let (min_tokens, stop) = match (min_tokens, stop) {
                (Ok(min_tokens), Ok(stop)) => (min_tokens, stop),
                (Err(message), _) | (_, Err(message)) => {
                    refuse(sched, stdout, &message, "validation");
                    return Ok(());
                }
            };
            let mut eos = m
                .state
                .as_deref()
                .map_or_else(Vec::new, |state| state.eos_ids());
            if eos.is_empty()
                && !matches!(
                    request_route,
                    GenerationRoute::MiniMaxSpec | GenerationRoute::LfmSpec
                )
            {
                return Err("engine lanes need a model that declares its eos".into());
            }
            let relative_pos = route == GenerationRoute::LlamaAr;
            if relative_pos
                || route == GenerationRoute::QwenAr
                || matches!(
                    request_route,
                    GenerationRoute::MiniMaxSpec
                        | GenerationRoute::LfmSpec
                        | GenerationRoute::RaonSpec
                )
            {
                if let Some(tok) = m.tokenizer.as_ref() {
                    let im_end = tok.special_token_id("<|im_end|>").or_else(|| {
                        let ids = tok.encode("<|im_end|>");
                        (ids.len() == 1).then(|| ids[0])
                    });
                    if let Some(id) = im_end {
                        if !eos.contains(&id) {
                            eos.push(id);
                        }
                    }
                    if route == GenerationRoute::QwenAr {
                        for id in tok.terminator_ids() {
                            if !eos.contains(&id) {
                                eos.push(id);
                            }
                        }
                    }
                }
            } else if !matches!(route, GenerationRoute::RaonAr | GenerationRoute::RaonSpec) {
                eos.truncate(1);
            }
            let tools = matches!(
                request_route,
                GenerationRoute::MiniMaxSpec | GenerationRoute::LfmSpec
            ) && req.original_msg.get("tools").is_some();
            let skip_eos_commit = request_route == GenerationRoute::LfmSpec;
            let stream = ChatMlStream::new(
                &ChatMl {
                    started_in_think,
                    tools,
                    stop: &stop,
                    min_tokens,
                    max_think_tokens,
                    eos: &eos,
                    skip_eos_commit,
                },
                &key.id,
            );
            Wire::ChatMl {
                started_in_think,
                tools,
                stop,
                min_tokens,
                max_think_tokens,
                eos,
                relative_pos,
                skip_eos_commit,
                stream: Box::new(stream),
            }
        };
        let raon_defaults = if route == GenerationRoute::RaonAr {
            m.raon().map(|bundle| &bundle.config.generation)
        } else {
            None
        };
        let Some(mut sampler) = admission_sampler(route, &req, raon_defaults, budget) else {
            refuse(
                sched,
                stdout,
                "Raon bundle missing on engine lane route",
                "internal",
            );
            return Ok(());
        };
        if media.is_some() {
            // The singleton vision route's sampler: no subtractive penalties,
            // top-k or min-p.
            sampler.presence_penalty = 0.0;
            sampler.frequency_penalty = 0.0;
            sampler.top_k = None;
            sampler.min_p = None;
        }
        let seed = request_seed_for(&key, req.client_seed);
        let client_seeded = req.client_seed.is_some();
        let stops = matches!(&wire, Wire::ChatMl { stop, .. } if !stop.is_empty());
        let logprobs = crate::common::logprobs_top_k(&req.original_msg).is_some();
        let spec = match &media {
            Some(_) => Err(None),
            None => speculative(
                m,
                request_route,
                qwen_inputs.as_ref(),
                &sampler,
                seed,
                prompt.len(),
                budget,
                stops,
                logprobs,
                &self.gpu_arch,
                drafter,
                req.original_msg
                    .get("cactus_delta")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0) as f32,
            ),
        };
        let (spec, declined) = match spec {
            Ok(spec) => (Some(spec), None),
            Err(declined) => (None, declined),
        };
        let window_stops = wire.window_stops(
            request_route,
            drafter.map_or("", |d| d.name()),
            sampler.temperature <= 0.0,
        );
        let tag = NEXT_TAG
            .fetch_update(
                std::sync::atomic::Ordering::Relaxed,
                std::sync::atomic::Ordering::Relaxed,
                |n| n.checked_add(1),
            )
            .map_err(|_| "engine lane tags are exhausted")?;
        let t0 = Instant::now();
        // A client can abort on gen_start. Do not leave the request queued
        // for the peer timeout after that signal.
        if let Some((peer, inbox)) = wait
            .filter(|_| spec.is_none() && media.is_none() && prompt.len() < self.max_batch_tokens)
        {
            if let Some(state) = m.state.as_deref_mut() {
                if let Some(lanes) = state.engine_lanes() {
                    let prefers = lanes.prefers_lane_prefill() && lanes.lane_capacity() >= 2;
                    let ar = lanes.ar_lanes();
                    let limit = (peer.joint_rows)(lanes);
                    peer.received = wait_for_peer(
                        inbox,
                        sched.active_count(),
                        prefers,
                        ar,
                        limit,
                        prompt.len(),
                        || {
                            cold_ar(state, peer.records, &prompt)
                                && !batch_check_abort_key(&key, ticket.admission)
                        },
                    );
                }
            }
        }
        emit_generation_start(route, stdout, &key.id, started_in_think);
        if let BatchLane::Running(lane) = &mut sched.lanes[idx] {
            lane.prompt_len = prompt.len();
        }
        let live = Live {
            seed,
            client_seeded,
            key,
            admission: ticket.admission,
            prompt,
            budget,
            sampler,
            wire,
            tag,
            t0,
            reused: 0,
            prompt_done: None,
            request: None,
            held: None,
            history: Vec::new(),
            streamed: Vec::new(),
            spec,
            spec_route: None,
            window_stops,
            invalidated: false,
            lane_spec: None,
            fallback: Vec::new(),
            media,
            media_end: None,
        };
        let live = self.lives[idx].insert(live);
        if let Some(reason) = declined {
            live.fell_back(Fallback::SpecToAr, &reason);
        }
        self.core.admit(idx);
        Ok(())
    }

    /// Settle every terminal awaiting its client: a commit emits `done` (and
    /// keeps a resident request's conversation live), an abort or a deadline
    /// cancels it.
    fn settle_terminals(
        &mut self,
        sched: &mut ContinuousBatchScheduler,
        m: &mut LoadedModel,
        runner: &mut MeshRunner,
        gpus: &mut Gpus,
        stdout: &mut Stdout,
    ) -> Result<bool, String> {
        let mut window_lane_committed = false;
        for idx in 0..sched.max_batch {
            let BatchLane::AwaitingClient(t) = &sched.lanes[idx] else {
                continue;
            };
            let (key, admission) = (t.key.clone(), t.ticket.admission);
            let commit = if batch_check_abort(&key.id, key.attempt_id, admission)
                || Instant::now() >= t.deadline
            {
                false
            } else if batch_poll_decision(&key.id, key.attempt_id, admission)
                == Some(ClientTerminalDecision::Commit)
            {
                true
            } else {
                continue;
            };
            let done = t.pending_done.clone();
            #[cfg(feature = "serve-fault-inject")]
            if commit {
                inject_before_commit(&key, admission);
            }
            // A cancellation that wins the commit check still owns its state.
            let commit = if commit && !sched.commit_lane_retain_terminal(idx, &key, admission) {
                if batch_poll_decision(&key.id, key.attempt_id, admission)
                    != Some(ClientTerminalDecision::Abort)
                {
                    self.poisoned = true;
                    return Err("engine commit lost its terminal owner".into());
                }
                false
            } else {
                commit
            };
            let mut live = self.lives[idx]
                .take()
                .ok_or("awaiting terminal has no request")?;
            // A cancel's `done` carries the request's fallbacks too.
            live.publish_fallback();
            let _scope =
                BatchAttemptScope::enter_for_generation(&key.id, key.attempt_id, admission);
            if !commit {
                let released = match live.held {
                    Some(Place::Resident) => {
                        log_resident_cancel(live.tag);
                        let LoadedModel {
                            state,
                            spec_deferred_seed,
                            speculator,
                            ..
                        } = &mut *m;
                        let state = state.as_deref_mut().ok_or("the model has no state")?;
                        // An unrepaired terminal window left no live state to keep.
                        let fed = if live.invalidated {
                            0
                        } else {
                            live.history.len()
                        };
                        release_cancelled(
                            state,
                            runner,
                            gpus,
                            spec_deferred_seed,
                            speculator,
                            live.spec.is_some(),
                            live.tag,
                            &live.prompt,
                            &live.media_identity(),
                            &live.history,
                            fed,
                            None,
                        )
                    }
                    _ => {
                        if let Some(lanes) = lanes_of(m) {
                            cancel_lane(
                                lanes,
                                &mut runner.records,
                                live.tag,
                                &live.prompt,
                                &live.media_identity(),
                            );
                        }
                        Ok(())
                    }
                };
                let generated = done.get("tokens").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                // An unattested state is never handed to the next request.
                cancel(self.route, stdout, &key.id, generated, released, || {
                    sched.abort_lane(idx, &key, admission)
                })
                .inspect_err(|_| self.poisoned = true)?;
                if live.held == Some(Place::Resident) {
                    self.core.release_resident();
                }
                continue;
            }
            let keeps_records = lanes_of(m).is_some_and(|lanes| lanes.keeps_records());
            let repeated = m
                .state
                .as_deref()
                .and_then(|state| state.record_required(&live.prompt));
            let record = committed_record(
                self.route,
                live.tag,
                live.prompt.len(),
                repeated,
                live.history,
                live.media
                    .as_ref()
                    .map_or_else(MediaIdentity::empty, |mm| mm.expanded.media.clone()),
            );
            match live.held {
                Some(Place::Resident) => {
                    // The singleton's commit, then the conversation moves into
                    // a lane record so another conversation's turn on the
                    // resident state does not drop it. An unrepaired terminal
                    // window left no live state: its snapshots only.
                    let kept: &[u32] = if live.invalidated {
                        &[]
                    } else {
                        &record.tokens
                    };
                    let LoadedModel {
                        state, speculator, ..
                    } = &mut *m;
                    let state = state.as_deref_mut().ok_or("the model has no state")?;
                    state.session_commit_live_mesh(gpus, kept);
                    if keeps_records && !live.invalidated {
                        if let Some(lanes) = state.engine_lanes() {
                            if let Err(error) = keep_record(
                                lanes,
                                runner,
                                gpus,
                                record,
                                speculator.as_deref_mut().filter(|_| live.spec.is_some()),
                            ) {
                                self.poisoned = true;
                                let error =
                                    format!("engine record park failed; reload required: {error}");
                                fail_terminal(self.route, stdout, &key, admission, &error);
                                return Err(error);
                            }
                        }
                    }
                    self.core.release_resident();
                }
                _ if keeps_records && !live.invalidated => runner.records.push(record),
                _ => {
                    if let Some(lanes) = lanes_of(m) {
                        lanes.free_lane(live.tag);
                    }
                }
            }
            let tokenizer = m.tokenizer.as_ref().ok_or("tokenizer disappeared")?;
            live.wire
                .commit_turn(tokenizer, &live.streamed, &mut m.asst_turn_cache);
            commit_terminal(self.route, stdout, &key, admission, &done);
            window_lane_committed |= live.held == Some(Place::Lane) && live.spec.is_some();
        }
        Ok(window_lane_committed)
    }

    /// A driver-level failure: every request it holds gets its terminal.
    fn fail_all(
        &mut self,
        sched: &mut ContinuousBatchScheduler,
        m: &mut LoadedModel,
        runner: &mut MeshRunner,
        gpus: &mut Gpus,
        stdout: &mut Stdout,
        error: &str,
    ) {
        // A speculative request's drafter goes back to the load.
        for drafting in self.core.take_drafting() {
            m.speculator.get_or_insert(drafting.drafter);
        }
        let mut held = Vec::new();
        for idx in 0..self.lives.len() {
            let Some(live) = self.lives[idx].take() else {
                continue;
            };
            if let Some(request) = live.request {
                let _ = runner.end(request, gpus);
            }
            if let Some(lanes) = lanes_of(m) {
                lanes.free_lane(live.tag);
            }
            held.push((live.key, live.admission));
        }
        fail_terminals(self.route, sched, stdout, held, error);
    }
}

/// Free every conversation the engine keeps in a lane (a full reset).
pub fn forget_records(m: &mut LoadedModel) {
    let Some(records) = m
        .engine
        .as_mut()
        .map(|runner| std::mem::take(&mut runner.records))
    else {
        return;
    };
    if let Some(lanes) = lanes_of(m) {
        for record in records {
            lanes.free_lane(record.tag);
        }
    }
}

/// The load's engine lanes, when its family staged them.
fn lanes_of(m: &mut LoadedModel) -> Option<&mut dyn MeshLanes> {
    m.state.as_deref_mut()?.engine_lanes()
}

fn g9(state: &mut dyn ArchModel) -> Result<&mut hipfire_arch_deepseek4::Deepseek4Bundle, String> {
    (state as &mut dyn std::any::Any)
        .downcast_mut()
        .ok_or_else(|| "missing single-device DeepSeek V4 state".into())
}

fn admit_lane_budget(
    route: GenerationRoute,
    fit: bool,
    prompt_len: usize,
    max_tokens: usize,
    max_seq: usize,
    physical_cap: usize,
) -> Result<usize, String> {
    // G9 omits EOS; it needs no trailer row.
    if route == GenerationRoute::Deepseek4Ar {
        let budget = fit_max_tokens_if(fit, max_tokens, prompt_len, physical_cap);
        if budget == 0 || budget > physical_cap.saturating_sub(prompt_len) {
            return Err(format!("DeepSeek V4 request exceeds capacity: prompt={prompt_len} + max_tokens={max_tokens} > {physical_cap}"));
        }
        return Ok(budget);
    }
    admit_budget(
        prompt_len,
        max_tokens,
        max_seq,
        |n, used, cap| match route {
            // Gemma 4 emits two fewer tokens than legacy at the cap.
            GenerationRoute::Gemma4Ar => n.min(cap.saturating_sub(used)),
            // Inkling-2 fits as its singleton does: `max_tokens_fit` on the
            // prompt, then the engine's context fit (`context_fit`).
            GenerationRoute::InklingAr => {
                fit_max_tokens_if(fit, n, prompt_len, cap).min(cap.saturating_sub(used))
            }
            // The singleton fits on the prompt alone; admission still checks the trailer.
            GenerationRoute::Qwen4Spec | GenerationRoute::RaonSpec => {
                fit_max_tokens_if(fit, n, prompt_len, physical_cap)
            }
            _ => fit_max_tokens_if(fit, n, used, cap),
        },
    )
}

/// The sampler of a lane request, as its singleton route samples.
fn lane_sampler(route: GenerationRoute, s: &BatchSampling) -> SamplerConfig {
    match route {
        // `generate_maple` ignores the sampling fields: greedy.
        GenerationRoute::MapleAr => SamplerConfig::greedy(),
        GenerationRoute::GlimmerAr => super::glimmer::sampler(s.temp, s.top_p, s.top_k),
        _ => SamplerConfig {
            temperature: s.temp,
            top_p: s.top_p,
            repeat_penalty: s.repeat_penalty,
            repeat_window: s.repeat_window,
            presence_penalty: s.presence_penalty,
            frequency_penalty: s.frequency_penalty,
            blocked_tokens: Vec::new(),
            top_k: s.top_k,
            min_p: s.min_p,
        },
    }
}

/// Build the sampler that an admitted lane request uses, including Raon's
/// generation-config defaults when the request leaves sampled controls unset.
fn admission_sampler(
    route: GenerationRoute,
    request: &BatchPendingRequest,
    raon_defaults: Option<&hipfire_arch_raon::GenerationDefaults>,
    budget: usize,
) -> Option<SamplerConfig> {
    let sampling = &request.sampling;
    let mut sampler = lane_sampler(route, sampling);
    if route == GenerationRoute::RaonAr {
        let resolved = crate::batch::raon_sampling(
            sampling,
            crate::batch::explicit_sampling(&request.original_msg),
        )
        .resolve(raon_defaults?, budget);
        sampler.repeat_window = resolved.repeat_window;
        sampler.presence_penalty = resolved.presence_penalty;
        sampler.top_k = resolved.top_k;
    }
    Some(sampler)
}

/// Build the resident request run with the singleton route's sampling rules.
/// Penalties see the generated tokens only on Raon and, as on the vision
/// route, for an image request (`media`).
fn request_run_for_route(
    route: GenerationRoute,
    prompt_len: usize,
    reused: usize,
    budget: usize,
    sampler: SamplerConfig,
    seed: u32,
    media: bool,
) -> RequestRun {
    RequestRun::new(prompt_len, reused, budget, sampler, seed)
        .with_route(route, seed)
        .with_generated_only_penalties(
            media || matches!(route, GenerationRoute::RaonAr | GenerationRoute::RaonSpec),
        )
}

#[cfg(test)]
mod caller_tests {
    use super::*;
    use crate::engine::Work;

    #[test]
    fn raon_admission_resolves_explicit_request_controls() {
        let _guard = crate::ar::generation_test_lock();
        let key = AttemptKey::new("raon-admission-controls", 1);
        let admission =
            batch_announce_terminal(&key.id, key.attempt_id).expect("Raon request admission");
        let sampling = BatchSampling {
            temp: 0.7,
            top_p: 0.85,
            top_k: None,
            min_p: None,
            repeat_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repeat_window: 2,
        };
        let mut request = BatchPendingRequest {
            key: key.clone(),
            admission,
            original_msg: serde_json::json!({}),
            prompt: String::new(),
            prompt_tokens: Vec::new(),
            started_in_think: false,
            system: None,
            assistant_prefix: hipfire_runtime::prompt_frame::AssistantPrefix::Plain,
            max_think_tokens: 0,
            max_tokens: 96,
            client_seed: None,
            sampling,
        };
        let defaults = hipfire_arch_raon::GenerationDefaults {
            do_sample: true,
            temperature: 0.9,
            top_p: 0.95,
            top_k: 23,
            presence_penalty: 0.4,
        };
        let resolved = admission_sampler(GenerationRoute::RaonAr, &request, Some(&defaults), 96)
            .expect("Raon admission has its loaded bundle defaults");

        assert_eq!(resolved.temperature, 0.7);
        assert_eq!(resolved.top_p, 0.85);
        assert_eq!(resolved.top_k, Some(23));
        assert_eq!(resolved.presence_penalty, 0.4);
        assert_eq!(resolved.repeat_window, 96);

        for control in [
            serde_json::json!({"top_k": null}),
            serde_json::json!({"top_p": 0.85}),
            serde_json::json!({"min_p": 0.1}),
            serde_json::json!({"repeat_penalty": 1.0}),
            serde_json::json!({"presence_penalty": 0.0}),
            serde_json::json!({"frequency_penalty": 0.0}),
        ] {
            request.original_msg = control;
            let resolved =
                admission_sampler(GenerationRoute::RaonAr, &request, Some(&defaults), 96)
                    .expect("Raon admission has its loaded bundle defaults");
            assert_eq!(resolved.top_k, None, "{}", request.original_msg);
            assert_eq!(resolved.presence_penalty, 0.0, "{}", request.original_msg);
        }
        assert!(batch_clear_terminal_at_generation(
            &key.id,
            key.attempt_id,
            admission
        ));
    }

    fn penalty_sampler() -> SamplerConfig {
        SamplerConfig {
            temperature: 0.0,
            top_p: 1.0,
            repeat_penalty: 100.0,
            repeat_window: 8,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            blocked_tokens: Vec::new(),
            top_k: None,
            min_p: None,
        }
    }

    fn logits() -> Vec<f32> {
        let mut row = vec![0.0; 4];
        row[3] = 0.9;
        row[2] = 0.8;
        row
    }

    #[test]
    fn resident_raon_and_image_runs_penalize_generated_tokens_not_prompt_tokens() {
        let mut run = request_run_for_route(
            GenerationRoute::RaonAr,
            1,
            0,
            4,
            penalty_sampler(),
            1,
            false,
        );
        run.apply_prefill(1, Some(logits()), &[3]).unwrap();
        assert_eq!(run.next_work(), Work::Decode { token: Some(3) });

        run.apply_decode(Next::Logits(logits()), Verdict::Continue, &[], &[3, 3]);
        assert_eq!(run.next_work(), Work::Decode { token: Some(2) });

        // The prompt token 3 is penalized (next 2) unless penalties see the
        // generated tokens only (next 3): Raon, and every image request.
        for (route, media, next) in [
            (GenerationRoute::Qwen4Ar, false, 2),
            (GenerationRoute::QwenAr, false, 2),
            (GenerationRoute::QwenAr, true, 3),
            (GenerationRoute::RaonAr, false, 3),
            (GenerationRoute::RaonSpec, false, 3),
        ] {
            let mut other = request_run_for_route(route, 1, 0, 4, penalty_sampler(), 1, media);
            other.apply_prefill(1, Some(logits()), &[3]).unwrap();
            assert_eq!(
                other.next_work(),
                Work::Decode { token: Some(next) },
                "{route:?} media={media}"
            );
        }
    }
}

/// A Glimmer lane cannot serve this prompt whole: with the trailer row and
/// the `max_tokens_fit` margin it may reach the last rows, where the legacy
/// loop admits the whole budget.
fn glimmer_near_cap(prompt_len: usize, max_tokens: usize, max_seq: usize) -> bool {
    prompt_len
        .saturating_add(max_tokens)
        .saturating_add(crate::common::FIT_MAX_TOKENS_MARGIN)
        >= max_seq
}

/// The lane budget of a request, or `None`: the request goes to the
/// singleton before lane fitting. On a draft-attached Inkling-2 load, a
/// request whose budget (fitted as the singleton fits it) may reach the last
/// context row goes there: the singleton serves the whole budget (legacy) or
/// refuses, and a lane would cut the budget by its trailer row. `running` is
/// the load's drafter while a speculative request holds it.
fn lane_budget(
    route: GenerationRoute,
    m: &LoadedModel,
    running: Option<&dyn Speculator>,
    fit: bool,
    prompt_len: usize,
    max_tokens: usize,
) -> Option<Result<usize, String>> {
    if route == GenerationRoute::InklingAr {
        let singleton = fit_max_tokens_if(fit, max_tokens, prompt_len, inkling_capacity(m));
        if !crate::dense::inkling_engine_turn_fits(m, running, prompt_len, singleton) {
            return None;
        }
    }
    Some(admit_lane_budget(
        route,
        fit,
        prompt_len,
        max_tokens,
        m.max_seq,
        m.physical_cap,
    ))
}

/// Greedy n-gram-only gate for speculative routes that have no sampled or
/// learned-draft verify implementation (`MiniMaxSpec`, `LfmSpec`).
fn ngram_only_spec_gate(
    route: GenerationRoute,
    drafter_name: &str,
    temperature: f32,
) -> Result<(), String> {
    if matches!(
        route,
        GenerationRoute::MiniMaxSpec | GenerationRoute::LfmSpec
    ) && (drafter_name != "ngram" || temperature > 1e-6)
    {
        let label = if route == GenerationRoute::LfmSpec {
            "LFM2"
        } else {
            "MiniMax"
        };
        return Err(format!(
            "{label} engine speculation supports greedy n-gram only"
        ));
    }
    Ok(())
}

/// The speculative route a batched request takes on this load, as its
/// singleton would: Inkling DSpark/DFlash, native Qwen4 MTP or DFlash2, or
/// Gemma 4 EAGLE or n-gram. `Err(Some(reason))`: it decodes AR; `Err(None)`: no drafter.
#[allow(clippy::too_many_arguments)]
fn speculative(
    m: &LoadedModel,
    route: GenerationRoute,
    qwen_inputs: Option<&GenerationRouteInputs>,
    sampler: &SamplerConfig,
    seed: u32,
    prompt_len: usize,
    budget: usize,
    stops: bool,
    logprobs: bool,
    gpu_arch: &str,
    drafter: Option<&dyn Speculator>,
    cactus_delta: f32,
) -> Result<SpecRequest, Option<String>> {
    // `Err(None)`: no drafter; `Err(Some(reason))`: the request decodes AR.
    let drafter = drafter.ok_or(None)?;
    if route == GenerationRoute::Gemma4Ar {
        // The Gemma 4 load sizes its state to `max_seq` (`load_gemma4_bundle`).
        let cache_cap = m.max_seq;
        if let Some(reason) = crate::dense::gemma4_spec_declines(
            Some(drafter),
            false,
            sampler,
            logprobs,
            prompt_len,
            budget,
            cache_cap,
        ) {
            return Err(Some(reason.to_string()));
        }
        let mut config = crate::dense::gemma4_spec_config(sampler, seed, false, cactus_delta);
        super::spec::admit_cactus(&mut config, drafter).map_err(Some)?;
        return Ok(SpecRequest {
            config,
            stamp: crate::dense::gemma4_spec_engine_done,
        });
    }
    if route == GenerationRoute::InklingAr {
        if let Some(reason) = crate::dense::inkling_spec_ar_reason(
            sampler.temperature,
            sampler.repeat_penalty,
            sampler.repeat_window,
            sampler.presence_penalty,
            sampler.frequency_penalty,
            !drafter.requires_greedy(),
        ) {
            return Err(Some(reason.to_owned()));
        }
        if !crate::dense::inkling_spec_engine_fits(prompt_len, budget, inkling_capacity(m)) {
            return Err(Some(
                "the speculative request may reach the last context row".into(),
            ));
        }
        let mut spec = crate::dense::inkling_spec_request(sampler, seed, cactus_delta);
        super::spec::admit_cactus(&mut spec.config, drafter).map_err(Some)?;
        return Ok(spec);
    }

    match route {
        GenerationRoute::Qwen4Spec
        | GenerationRoute::MiniMaxSpec
        | GenerationRoute::LfmSpec
        | GenerationRoute::QwenDflash
        | GenerationRoute::RaonSpec => {
            if let Err(reason) = ngram_only_spec_gate(route, drafter.name(), sampler.temperature) {
                return Err(Some(reason));
            }
            // Engine lanes stage on one card. Only Raon penalizes generated tokens alone.
            let mut config = crate::qwen::qwen_spec_config(
                m.arch_id,
                false,
                route == GenerationRoute::RaonSpec,
                drafter,
                gpu_arch,
                sampler,
                u64::from(seed),
                stops,
                cactus_delta,
            );
            super::spec::admit_cactus(&mut config, drafter).map_err(Some)?;
            if !crate::common::spec_ctx_request_fits(
                prompt_len,
                budget,
                drafter.request_block_size(&config),
                drafter.ctx_capacity().min(m.physical_cap),
            ) {
                return Err(Some(
                    "prompt + budget + one draft block exceed the drafter's context".into(),
                ));
            }
            Ok(SpecRequest {
                config,
                stamp: crate::qwen::qwen_spec_engine_done,
            })
        }
        other => Err(Some(qwen_inputs.and_then(qwen4_spec_declines).map_or_else(
            || format!("route {} does not verify drafts", other.name()),
            str::to_string,
        ))),
    }
}

/// Record index and the number of matching KV rows to move (text-only wrapper).
fn continued_record(records: &[LaneRecord], prompt: &[u32]) -> Option<(usize, usize)> {
    continued_record_media(records, prompt, None)
}

/// Media-aware record continuation: rejects records whose media identity differs
/// across the reused prefix or swaps text and multimodal turns.
fn continued_record_media(
    records: &[LaneRecord],
    prompt: &[u32],
    media: Option<&hipfire_runtime::vision::MediaIdentity>,
) -> Option<(usize, usize)> {
    let empty = hipfire_runtime::vision::MediaIdentity::empty();
    let prompt_media = media.unwrap_or(&empty);
    records
        .iter()
        .enumerate()
        .filter(|(_, r)| prompt.len() > r.prompt_len)
        .filter(|(_, r)| r.media.is_empty() == prompt_media.is_empty())
        .filter_map(|(at, r)| {
            let rows = hipfire_runtime::prefix::continuation(&r.tokens, r.required, prompt);
            if rows == 0 || !r.media.prefix_matches(prompt_media, rows) {
                return None;
            }
            if !prompt_media.is_empty() && !prompt_media.has_covered_slot(rows) {
                return None;
            }
            Some((at, rows))
        })
        .max_by_key(|&(_, rows)| rows)
}

/// A request outside the batch can continue a turn that ended in a G9 lane.
/// The singleton owns its live prefix in `conversation_tokens`, not the bundle.
pub(crate) fn resume_deepseek4_record(
    bundle: &mut hipfire_arch_deepseek4::Deepseek4Bundle,
    runner: &mut MeshRunner,
    gpu: &mut rdna_compute::Gpu,
    prompt: &[u32],
    conversation: &mut Vec<u32>,
) -> Result<(), String> {
    if let Some(error) = runner.quarantined() {
        return Err(error.to_owned());
    }
    if continued_record(&runner.records, prompt).is_none() {
        bundle.session_commit_live(&[]);
        return Ok(());
    }
    let mesh = runner.mesh().clone();
    Gpus::lend_single(gpu, &mesh, bundle.n_layers(), |gpus| {
        bundle.session_commit_live(conversation);
        let reused = plan_reuse(bundle, &mut runner.records, gpus, prompt, None);
        bundle.session_commit_live(&[]);
        conversation.clear();
        match reused {
            Ok(n) => {
                conversation.extend_from_slice(&prompt[..n]);
                Ok(())
            }
            Err(error) => {
                let message = format!("G9 lane record transfer: {error}");
                runner.quarantine(gpus, message.clone());
                Err(message)
            }
        }
    })
}

/// The prefix `prompt` reuses on the resident state. The longest record whose
/// conversation `prompt` continues moves onto the resident state first,
/// unless the resident state continues it further; a refused move frees the
/// record's lane. `drafter`: a speculative request's (its session plan).
/// `Err`: a move left state unattested.
pub(super) fn plan_reuse(
    state: &mut dyn ArchModel,
    records: &mut Vec<LaneRecord>,
    gpus: &mut Gpus,
    prompt: &[u32],
    drafter: Option<&mut (dyn Speculator + 'static)>,
) -> Result<usize, LaneTransferError> {
    plan_reuse_media_with_resume(state, records, gpus, prompt, None, drafter)
        .map(|(reused, _)| reused)
}

/// Read-only preview of [`plan_reuse_media_with_resume`]: compute the reuse
/// length from resident state and parked [`LaneRecord`]s without mutating any
/// GPU or lane state.
pub(super) fn peek_reuse_media(
    state: &dyn ArchModel,
    records: &[LaneRecord],
    prompt: &[u32],
    media: Option<&hipfire_runtime::vision::MediaIdentity>,
    drafter: Option<&dyn Speculator>,
) -> usize {
    let resident = match drafter {
        Some(drafter) => Plan::reuse_media(state, drafter, prompt, media),
        None => state.session_plan_media(prompt, SessionRoute::Ar, media),
    };
    match continued_record_media(records, prompt, media) {
        Some((_, rows)) if rows >= resident => rows,
        _ => resident,
    }
}

/// The device steps of the reuse planner: [`plan_reuse_media_with_resume`]
/// returns the device to eager launches, then may move a parked lane record
/// onto the resident state.
pub(super) trait ReuseGpus {
    /// The device that holds the resident state and the media embeddings.
    fn lead(&mut self) -> &mut rdna_compute::Gpu;
    /// Drain the phase stream and return to eager launches before the
    /// planner moves state on the device.
    fn resume_eager(&mut self) -> Result<(), LaneTransferError>;
    /// Move the lane record `tag` onto the resident state at `tokens`;
    /// `drafter`: the request's, which takes the record's draft state.
    fn unpark(
        &mut self,
        lanes: &mut dyn MeshLanes,
        tag: u64,
        tokens: &[u32],
        drafter: Option<&mut dyn Speculator>,
    ) -> Result<(), LaneTransferError>;
}

impl ReuseGpus for Gpus {
    fn lead(&mut self) -> &mut rdna_compute::Gpu {
        &mut self.devices[0]
    }

    fn resume_eager(&mut self) -> Result<(), LaneTransferError> {
        if let [gpu] = &mut self.devices[..] {
            gpu.resume_eager()
                .map_err(|e| LaneTransferError::Transferred(e.to_string()))?;
        }
        Ok(())
    }

    fn unpark(
        &mut self,
        lanes: &mut dyn MeshLanes,
        tag: u64,
        tokens: &[u32],
        drafter: Option<&mut dyn Speculator>,
    ) -> Result<(), LaneTransferError> {
        lanes.unpark(self, tag, tokens, drafter)
    }
}

/// Media-aware prefix reuse on the resident state, plus any divergent-render
/// checkpoint position `resume_from` that the drafter must rewind to before
/// suffix prefill.
pub(super) fn plan_reuse_media_with_resume(
    state: &mut dyn ArchModel,
    records: &mut Vec<LaneRecord>,
    gpus: &mut impl ReuseGpus,
    prompt: &[u32],
    media: Option<&hipfire_runtime::vision::MediaIdentity>,
    drafter: Option<&mut (dyn Speculator + 'static)>,
) -> Result<(usize, Option<usize>), LaneTransferError> {
    gpus.resume_eager()?;
    plan_resident_reuse(
        state,
        records,
        prompt,
        media,
        drafter,
        |lanes, tag, tokens, drafter| gpus.unpark(lanes, tag, tokens, drafter),
    )
}

fn plan_resident_reuse(
    state: &mut dyn ArchModel,
    records: &mut Vec<LaneRecord>,
    prompt: &[u32],
    media: Option<&hipfire_runtime::vision::MediaIdentity>,
    mut drafter: Option<&mut (dyn Speculator + 'static)>,
    unpark: impl FnOnce(
        &mut dyn MeshLanes,
        u64,
        &[u32],
        Option<&mut dyn Speculator>,
    ) -> Result<(), LaneTransferError>,
) -> Result<(usize, Option<usize>), LaneTransferError> {
    let plan = |state: &dyn ArchModel, drafter: Option<&dyn Speculator>| match drafter {
        Some(drafter) => Plan::reuse_with_resume_media(state, drafter, prompt, media),
        None => (
            state.session_plan_media(prompt, SessionRoute::Ar, media),
            None,
        ),
    };
    let (resident, resident_resume) = plan(&*state, drafter.as_deref());
    let Some((at, rows)) = continued_record_media(records, prompt, media) else {
        return Ok((resident, resident_resume));
    };
    // A parked lane must not displace a longer resident continuation.
    if resident > rows {
        return Ok((resident, resident_resume));
    }
    let record = records.remove(at);
    if let Some(lanes) = state.engine_lanes() {
        let unpark_drafter = drafter.as_deref_mut().map(|d| d as &mut dyn Speculator);
        match unpark(lanes, record.tag, &record.tokens[..rows], unpark_drafter) {
            Ok(()) => {}
            Err(LaneTransferError::Refused(error)) => {
                eprintln!("[engine] lane record {} not continued: {error}", record.tag);
                lanes.free_lane(record.tag);
            }
            Err(error) => return Err(error),
        }
    }
    Ok(plan(&*state, drafter.as_deref()))
}

/// An image prompt's reuse and the encode of the images it leaves, before
/// its state changes, as the singleton (`engine::run`) plans it: the estimate
/// picks the images to encode, then a record may move onto the resident
/// state; a move that changed the reuse encodes again. `encode` is the
/// encode step at a reuse length ([`prepare_prefill_media`] on the lead
/// device). A cancel or an invalid image sets `media_end` (its terminal needs
/// no rollback); `transfer_failed` holds a move that left state unattested.
#[allow(clippy::too_many_arguments)]
fn plan_media<G: ReuseGpus>(
    state: &mut dyn ArchModel,
    records: &mut Vec<LaneRecord>,
    gpus: &mut G,
    prompt: &[u32],
    identity: &MediaIdentity,
    media_end: &mut Option<End>,
    transfer_failed: &mut Option<String>,
    mut encode: impl FnMut(&dyn ArchModel, &mut G, usize) -> MediaPrep,
) -> Result<(usize, PrefillMedia), String> {
    let mut encode = |state: &dyn ArchModel, gpus: &mut G, reused| match encode(state, gpus, reused)
    {
        MediaPrep::Ready(media) => Ok(*media),
        MediaPrep::Aborted => {
            *media_end = Some(End::Aborted);
            Err("image encode cancelled".to_string())
        }
        MediaPrep::Validation(error) => {
            *media_end = Some(End::Failed(error.clone(), "validation"));
            Err(error)
        }
        MediaPrep::DeviceError(error) => Err(error),
    };
    // Only device embeddings need the device.
    let free = |gpus: &mut G, media: PrefillMedia| {
        if media.visual_embeds.is_some() {
            media.free_gpu(gpus.lead());
        }
    };
    let estimate = peek_reuse_media(&*state, records, prompt, Some(identity), None);
    let mut media = encode(&*state, gpus, estimate)?;
    let reused =
        match plan_reuse_media_with_resume(state, records, gpus, prompt, Some(identity), None) {
            Ok((reused, _)) => reused,
            Err(error) => {
                free(gpus, media);
                return Err(transfer_failure(transfer_failed, error));
            }
        };
    if reused != estimate {
        free(gpus, media);
        media = encode(&*state, gpus, reused)?;
    }
    Ok((reused, media))
}

/// A cancelled lane request: its lane rewinds to its turn start and stays its
/// conversation's record (with the images of the kept rows), as a resident
/// cancel rolls back to the prior turn; a lane that cannot rewind is freed.
fn cancel_lane(
    lanes: &mut dyn MeshLanes,
    records: &mut Vec<LaneRecord>,
    tag: u64,
    prompt: &[u32],
    media: &MediaIdentity,
) {
    match lanes.rewind_point(tag) {
        Some(at) if lanes.keeps_records() && at < prompt.len() => {
            records.push(cancelled_record(tag, &prompt[..at], media))
        }
        _ => lanes.free_lane(tag),
    }
}

/// The record a cancelled request's lane keeps: the rows `kept` and the
/// images among them.
fn cancelled_record(tag: u64, kept: &[u32], media: &MediaIdentity) -> LaneRecord {
    LaneRecord {
        tag,
        required: kept.len(),
        tokens: kept.to_vec(),
        prompt_len: 0,
        media: media.truncate_to(kept.len()),
    }
}

/// Free a lane for a park when none is free: the oldest record gives its
/// lane up. `false`: none is free and no record holds one.
fn make_room(lanes: &mut dyn MeshLanes, records: &mut Vec<LaneRecord>) -> bool {
    if lanes.free_lanes() > 0 {
        return true;
    }
    if records.is_empty() {
        return false;
    }
    lanes.free_lane(records.remove(0).tag);
    true
}

/// `repeated`: [`ArchModel::record_required`] of the turn's prompt.
fn committed_record(
    route: GenerationRoute,
    tag: u64,
    prompt_len: usize,
    repeated: Option<usize>,
    tokens: Vec<u32>,
    media: hipfire_runtime::vision::MediaIdentity,
) -> LaneRecord {
    let required = if route == GenerationRoute::LlamaAr {
        prompt_len
    } else {
        repeated.unwrap_or(tokens.len())
    };
    LaneRecord {
        tag,
        required,
        tokens,
        prompt_len,
        media,
    }
}

/// Keep the resident conversation that just committed as a
/// lane record; without room it stays the resident live state alone.
/// `drafter`: a speculative request's, whose state a window lane takes.
fn keep_record(
    lanes: &mut dyn MeshLanes,
    runner: &mut MeshRunner,
    gpus: &mut Gpus,
    record: LaneRecord,
    drafter: Option<&mut (dyn Speculator + 'static)>,
) -> Result<(), String> {
    if park_record(
        lanes,
        gpus,
        &mut runner.records,
        record.tag,
        &record.tokens,
        record.tokens.len(),
        drafter,
    )? {
        runner.records.push(record);
    }
    Ok(())
}

/// Move the drained resident state into a conversation record that keeps
/// its first `keep` tokens of `ran`. The record never decodes, so its seed is
/// never run. The caller must quarantine the load after an unattested
/// transfer or drafter reset.
fn park_record(
    lanes: &mut dyn MeshLanes,
    gpus: &mut Gpus,
    records: &mut Vec<LaneRecord>,
    tag: u64,
    ran: &[u32],
    keep: usize,
    mut drafter: Option<&mut (dyn Speculator + 'static)>,
) -> Result<bool, String> {
    if !lanes.can_park_record(ran.len(), keep, drafter.as_deref_mut()) || !make_room(lanes, records)
    {
        return Ok(false);
    }
    let parked = match drafter {
        Some(drafter) => lanes
            .park_window(gpus, tag, ran, &[0], &mut *drafter, 0, RequestClass::Greedy)
            .map(|()| Some(drafter)),
        None => lanes.park(gpus, tag, ran, &[], 0, 0).map(|()| None),
    };
    match parked {
        Ok(Some(drafter)) => {
            let rearm = !lanes.tapes_follow_states();
            reset_parked_drafter(&mut gpus.devices[0], drafter, rearm)
                .map(|()| true)
                .inspect_err(|_| lanes.free_lane(tag))
        }
        Ok(None) => Ok(true),
        Err(LaneTransferError::Refused(error)) => {
            eprintln!("[engine] conversation not kept in a lane: {error}");
            Ok(false)
        }
        Err(LaneTransferError::Transferred(error)) => Err(error),
    }
}

#[cfg(feature = "serve-fault-inject")]
static PARKED_DRAFTER_RESET_FAULT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
#[cfg(feature = "serve-fault-inject")]
static BEFORE_COMMIT_FAULT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Test-only stdin controls for one-shot faults in the engine driver or a lane transfer.
#[cfg(feature = "serve-fault-inject")]
#[doc(hidden)]
pub fn arm_test_faults(msg: &serde_json::Value) {
    use hipfire_runtime::mesh_family::{arm_lane_transfer_fault, LaneTransferFault};
    use std::sync::atomic::Ordering::Relaxed;
    if msg.get("test_fault_engine_reset").and_then(|v| v.as_bool()) == Some(true) {
        ENGINE_RESET_FAULT.store(true, Relaxed);
    }
    match msg.get("test_fault_engine").and_then(|v| v.as_str()) {
        Some("after_park") => arm_lane_transfer_fault(LaneTransferFault::Park),
        Some("after_unpark") => arm_lane_transfer_fault(LaneTransferFault::Unpark),
        Some("parked_drafter_reset") => PARKED_DRAFTER_RESET_FAULT.store(true, Relaxed),
        Some("late_abort") => BEFORE_COMMIT_FAULT.store(1, Relaxed),
        Some("late_deadline") => BEFORE_COMMIT_FAULT.store(2, Relaxed),
        _ => {}
    }
}

#[cfg(feature = "serve-fault-inject")]
fn inject_before_commit(key: &AttemptKey, admission: BatchGeneration) {
    match BEFORE_COMMIT_FAULT.swap(0, std::sync::atomic::Ordering::Relaxed) {
        1 => batch_apply_terminal_control("abort", &key.id, key.attempt_id),
        2 => {
            let deadline = batch_pending_deadline(&key.id, key.attempt_id, admission)
                .expect("ready terminal has a deadline");
            while Instant::now() < deadline {
                std::thread::sleep(deadline.saturating_duration_since(Instant::now()));
            }
        }
        _ => {}
    }
}

/// AR routes whose loaded drafter picks each request's route as the singleton
/// selector does: Qwen3.5 DFlash and MTP windows, and Raon DFlash2.
fn routes_per_request(route: GenerationRoute) -> bool {
    matches!(
        route,
        GenerationRoute::Qwen4Ar
            | GenerationRoute::MiniMaxAr
            | GenerationRoute::LfmAr
            | GenerationRoute::QwenAr
            | GenerationRoute::RaonAr
    )
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum WindowStops {
    #[default]
    Lane,
    Resident,
    /// Give ChatML sole control of EOS before the first lane window.
    DeferToChatMl,
    ChatMl,
}

impl WindowStops {
    fn chatml(
        route: GenerationRoute,
        drafter: &str,
        greedy: bool,
        min_tokens: usize,
        max_think_tokens: usize,
    ) -> Self {
        if max_think_tokens > 0 {
            Self::Resident
        } else if min_tokens == 0 {
            Self::Lane
        } else if route == GenerationRoute::Qwen4Spec && drafter == "mtp" && greedy {
            Self::DeferToChatMl
        } else {
            Self::Resident
        }
    }
}

/// What [`Batch::lane_takes`] weighs: the staged lanes and the request.
#[derive(Clone, Copy, Default)]
struct LaneFit {
    ar_lanes: bool,
    windows: bool,
    sampled_windows: bool,
    seeded_sampled_windows: bool,
    /// [`MeshLanes::windows_take`] of the request's speculative config.
    drafter_takes: bool,
    spec: bool,
    sampled: bool,
    seeded: bool,
    /// The request keeps a CACTUS delta ([`super::spec::admit_cactus`]).
    cactus: bool,
    penalties: bool,
    stops: WindowStops,
}

impl LaneFit {
    /// The fit of a request with speculative config `spec`, `sampler`, client
    /// seed flag `seeded` and `stops` on `lanes`, the staged lanes if any.
    fn of(
        lanes: Option<&dyn MeshLanes>,
        spec: Option<&hipfire_runtime::spec::SpecRequestConfig>,
        sampler: &SamplerConfig,
        seeded: bool,
        stops: WindowStops,
    ) -> Self {
        let mut fit = LaneFit {
            spec: spec.is_some(),
            sampled: sampler.temperature > 0.0,
            seeded,
            cactus: spec.is_some_and(|config| config.cactus_delta > 0.0),
            penalties: hipfire_runtime::sampler::PenaltyTable::flags_for(sampler) != 0,
            stops,
            ..LaneFit::default()
        };
        if let Some(lanes) = lanes {
            fit.ar_lanes = lanes.ar_lanes();
            fit.windows = lanes.windows();
            fit.sampled_windows = lanes.sampled_windows();
            fit.seeded_sampled_windows = lanes.seeded_sampled_windows();
            fit.drafter_takes = spec.is_some_and(|config| lanes.windows_take(config));
        }
        fit
    }

    /// Why the request stays resident; `None` when it parks.
    fn declined(self) -> Option<&'static str> {
        if !self.spec {
            return (!self.ar_lanes).then_some("the lanes take no AR requests");
        }
        if !self.windows {
            Some("the lanes run no speculative windows")
        } else if self.sampled && !self.sampled_windows {
            Some("the lanes do not continue a sampled window stream")
        } else if self.sampled && self.seeded && !self.seeded_sampled_windows {
            Some("the lanes do not continue a seeded sampled window stream")
        } else if self.cactus {
            // Lane windows run the greedy or the naive sampled accept: no draft law.
            Some("lane windows apply no CACTUS acceptance")
        } else if self.penalties {
            Some("lane windows apply no penalties")
        } else if self.stops == WindowStops::Resident {
            Some("lane windows do not support this minimum token count or think budget")
        } else if !self.drafter_takes {
            Some("the lane drafter does not serve this request's speculation")
        } else {
            None
        }
    }
}

/// Whether a cold speculative prompt may prefill in a joint window lane: the
/// load's drafter is home, and the request is one [`Batch::lane_takes`] would
/// park (greedy, no penalties, no forced tokens) with no record to continue
/// and no session prefix to reuse. The drafter-home rule guards the resident
/// spec hidden buffer the joint wave writes: a resident MTP request the floor
/// retired reads its `HeadLag` rows from it (`catch_up_head`).
fn spec_joins(
    drafter_home: bool,
    greedy: bool,
    penalties: bool,
    stops: WindowStops,
    record: bool,
    reused: usize,
) -> bool {
    drafter_home && greedy && !penalties && stops != WindowStops::Resident && !record && reused == 0
}

fn transfer_failure(failed: &mut Option<String>, error: LaneTransferError) -> String {
    match error {
        LaneTransferError::Refused(error) => error,
        LaneTransferError::Transferred(error) => {
            *failed = Some(error);
            "lane transfer left state unattested".into()
        }
    }
}

/// The drafter after its state moved into a lane: reset for the next
/// request, the resident graphs re-captured (the legacy promotion's release).
/// `rearm`: also drop the retained tape, unless the family's tapes follow
/// their states ([`MeshLanes::tapes_follow_states`]).
fn reset_parked_drafter(
    gpu: &mut rdna_compute::Gpu,
    drafter: &mut dyn Speculator,
    rearm: bool,
) -> Result<(), String> {
    #[cfg(feature = "serve-fault-inject")]
    if PARKED_DRAFTER_RESET_FAULT.swap(false, std::sync::atomic::Ordering::Relaxed) {
        return Err("injected parked drafter reset fault".into());
    }
    let reset = drafter.reset(gpu);
    crate::common::fail_closed_invalidate_graphs_and_replay(gpu);
    if rearm {
        gpu.replay.rearm_after_layout_growth();
    }
    reset.map_err(|error| format!("drafter reset after its park: {error}"))
}

/// `engine_loop_ab.py --batch` reads this line to prove which path a cancel
/// took (tag N = the N-th `gen_start`): a lane cancel logs nothing.
fn log_resident_cancel(tag: u64) {
    eprintln!("[engine] request {tag} cancelled on the resident state");
}

/// A resident request the client cancelled, while it ran or at its terminal:
/// one release for both, so the cancel keeps its own conversation at its
/// turn's mark where it can. `history`: the
/// tokens its turn committed (empty inside its prompt); `fed`: the rows its
/// state ran. The state rewinds in a lane ([`park_cancelled`]); else a
/// speculative target that keeps sessions keeps what it ran past the prompt
/// live, as the legacy cancel does; else the resident state rolls back.
/// After `keep_fed`, the next MTP request can run fewer AR-floor windows
/// without a change in reuse or token IDs (HIPF-687).
#[allow(clippy::too_many_arguments)]
fn release_cancelled(
    state: &mut dyn ArchModel,
    runner: &mut MeshRunner,
    gpus: &mut Gpus,
    spec_deferred_seed: &mut Option<hipfire_loader::DeferredSpecSeed>,
    speculator: &mut Option<Box<dyn Speculator>>,
    spec: bool,
    tag: u64,
    prompt: &[u32],
    media: &MediaIdentity,
    history: &[u32],
    fed: usize,
    mut request: Option<MeshRequest>,
) -> Result<(), String> {
    // Inside its prompt the state holds the prompt rows it ran. Past it, a
    // speculative state sits at its window's seed (`fed`); an AR run counts
    // no decode rows in `fed`, and its drained state holds its whole turn.
    let ran = match (history.len() >= prompt.len(), spec) {
        (true, true) => &history[..fed.min(history.len())],
        (true, false) => history,
        (false, _) => &prompt[..fed.min(prompt.len())],
    };
    let drafter = speculator.as_deref_mut().filter(|_| spec);
    let parked = state.engine_lanes().and_then(|lanes| {
        park_cancelled(
            lanes,
            runner,
            gpus,
            tag,
            prompt,
            media,
            ran,
            &mut request,
            drafter,
        )
    });
    if let Some(parked) = parked {
        return parked;
    }
    if spec {
        if super::spec::keep_fed(state, gpus, history, fed, prompt.len()) {
            return Ok(());
        }
        match speculator.as_deref_mut() {
            Some(drafter) => reset_drafting(state, gpus, drafter, true)?,
            None => return Err("the drafter did not come back".into()),
        }
    } else {
        // The turn's prompt snapshots stay published, as `reset_drafting`
        // keeps a speculative one's.
        state.session_commit_live_mesh(gpus, &[]);
    }
    rollback(state, runner, gpus, spec_deferred_seed, request)
}

// Only a shorter mark triggers a rewind. An equal mark needs the same grid
// as an unmarked prefix, but only the unmarked prefix needs a free lane.
fn cancelled_keep(lanes: &dyn MeshLanes, ran: &[u32]) -> Option<usize> {
    match lanes.mark_for(ran) {
        Some(mark) if mark < ran.len() => return Some(mark),
        None if lanes.free_lanes() == 0 => return None,
        _ => {}
    }
    ran.len()
        .is_multiple_of(lanes.cancelled_prompt_grid()?)
        .then_some(ran.len())
}

/// A resident request the client cancelled, its state drained after `ran`
/// (its prompt's rows so far, or its whole turn): the state (a speculative
/// request's with its `drafter`'s, [`park_record`]) moves into a lane, which
/// rewinds to its turn's mark as a cancelled lane request's does
/// ([`cancel_lane`]), so another conversation's turn on the resident state
/// does not drop it. `None`: the request did not move to a lane. The caller
/// tries `keep_fed` for speculative requests, then rolls back if it cannot
/// keep the state. If all lanes were full, a park refused after `make_room`
/// can still cost the oldest record; a cold prompt without a mark never
/// costs one (its prefix is worth less than a committed turn).
#[allow(clippy::too_many_arguments)]
fn park_cancelled(
    lanes: &mut dyn MeshLanes,
    runner: &mut MeshRunner,
    gpus: &mut Gpus,
    tag: u64,
    prompt: &[u32],
    media: &MediaIdentity,
    ran: &[u32],
    request: &mut Option<MeshRequest>,
    drafter: Option<&mut (dyn Speculator + 'static)>,
) -> Option<Result<(), String>> {
    let keep = cancelled_keep(lanes, ran)?;
    if !lanes.keeps_records() || ran.is_empty() || keep >= prompt.len() {
        return None;
    }
    match park_record(lanes, gpus, &mut runner.records, tag, ran, keep, drafter) {
        Ok(true) => {}
        Ok(false) => return None,
        Err(error) => return Some(Err(error)),
    }
    if let Some(request) = request.take() {
        if let Err(error) = runner.end(request, gpus) {
            lanes.free_lane(tag);
            return Some(Err(error));
        }
    }
    if lanes.rewind_point(tag).is_none() && ran.len() < prompt.len() {
        // Without a mark, keep only the prompt prefix that the park attested.
        runner.records.push(cancelled_record(tag, ran, media));
    } else {
        cancel_lane(lanes, &mut runner.records, tag, prompt, media);
    }
    Some(Ok(()))
}

fn commit_terminal(
    route: GenerationRoute,
    stdout: &mut dyn Write,
    key: &AttemptKey,
    admission: BatchGeneration,
    done: &serde_json::Value,
) {
    publish_terminal(
        stdout,
        || batch_clear_terminal_at_generation(&key.id, key.attempt_id, admission),
        |out| {
            emit_generation_done_value(route, out, done);
        },
    );
}

/// A driver failure's terminals: an error for every request the driver held
/// (`held`) or queued, then the scheduler drops them all.
pub fn fail_terminals(
    route: GenerationRoute,
    sched: &mut ContinuousBatchScheduler,
    stdout: &mut dyn Write,
    held: Vec<(AttemptKey, BatchGeneration)>,
    error: &str,
) {
    // An assigned request stays in `pending`: its admission already retired,
    // so `publish_terminal` writes no second line for it.
    let queued = sched
        .pending
        .iter()
        .map(|(key, req)| (key.clone(), req.admission))
        .collect::<Vec<_>>();
    for (key, admission) in held.into_iter().chain(queued) {
        fail_terminal(route, stdout, &key, admission, error);
    }
    sched.fail_all_active();
}

/// A driver error as `key`'s terminal. Its admission retires as the line
/// goes out, so the reader admits a same-key retry sent on that line.
fn fail_terminal(
    route: GenerationRoute,
    stdout: &mut dyn Write,
    key: &AttemptKey,
    admission: BatchGeneration,
    error: &str,
) {
    let _scope = BatchAttemptScope::enter_for_generation(&key.id, key.attempt_id, admission);
    publish_terminal(
        stdout,
        || batch_clear_terminal_at_generation(&key.id, key.attempt_id, admission),
        |out| {
            emit_generation_error(route, out, Some(&key.id), error, "gpu", false, false);
        },
    );
}

/// A cancel's terminal after its release: the engine `aborted` done when the
/// release was attested, else the singleton's fail-closed error
/// (`rolled_back: false`, no `done`) and `Err` so the driver stops serving
/// the unattested state.
fn cancel(
    route: GenerationRoute,
    stdout: &mut impl Write,
    id: &str,
    generated: usize,
    released: Result<(), String>,
    retire: impl FnOnce() -> bool,
) -> Result<(), String> {
    match released {
        Ok(()) => {
            publish_terminal(stdout, retire, |out| {
                emit_engine_cancel(route, out, id, generated);
            });
            Ok(())
        }
        Err(error) => {
            let epilogue = RollbackEpilogue {
                rolled_back: false,
                context: Some(error.clone()),
            };
            publish_terminal(stdout, retire, |mut out| {
                emit_fail_closed_error_for_route(
                    route,
                    &mut out,
                    Some(id),
                    UNATTESTED_CANCEL_MESSAGE,
                    "validation",
                    false,
                    &epilogue,
                );
            });
            Err(unattested(error))
        }
    }
}

/// A failed request's terminal: an engine fault (`gpu`) names its route (a
/// device OOM becomes a retryable `overload`, as on the singleton route); an
/// error of another class (a malformed tool call) goes out as is, its class
/// never read from its text.
fn fail_execution(
    route: GenerationRoute,
    stdout: &mut dyn Write,
    id: &str,
    error: &str,
    class: &'static str,
    released: Result<(), String>,
    retire: impl FnOnce() -> bool,
) -> Result<(), String> {
    let (message, class, retryable) = if class == "gpu" {
        let (class, retryable) = fail_closed_wire(error, class, false);
        (
            format!("{} engine: {error}", route.name()),
            class,
            retryable,
        )
    } else {
        (error.to_string(), class, false)
    };
    publish_terminal(stdout, retire, |out| {
        emit_generation_error(
            route,
            out,
            Some(id),
            &message,
            class,
            retryable,
            released.is_ok(),
        );
    });
    released.map_err(unattested)
}

/// How an ended request that did not commit settles: a client cancel, or a
/// failure with its wire class.
#[derive(Debug, PartialEq, Eq)]
enum End {
    Aborted,
    Failed(String, &'static str),
}

impl End {
    /// `exit` of a request; a finished one runs `finish` (its stream flush
    /// and staged `done`). `None`: it committed. A finish error carries its
    /// class (a malformed tool call is `validation`); every other failure is
    /// an engine fault (`gpu`).
    fn of(
        exit: Exit,
        finish: impl FnOnce(Finish) -> Result<(), (String, &'static str)>,
    ) -> Option<Self> {
        match exit {
            Exit::Finished(f) => finish(f)
                .err()
                .map(|(error, class)| Self::Failed(error, class)),
            Exit::Aborted => Some(Self::Aborted),
            Exit::Failed(error) => Some(Self::Failed(error, "gpu")),
        }
    }

    /// The terminal after the release: the cancel or the error.
    fn publish(
        self,
        route: GenerationRoute,
        stdout: &mut impl Write,
        id: &str,
        generated: usize,
        released: Result<(), String>,
        retire: impl FnOnce() -> bool,
    ) -> Result<(), String> {
        match self {
            Self::Aborted => cancel(route, stdout, id, generated, released, retire),
            Self::Failed(error, class) => {
                fail_execution(route, stdout, id, &error, class, released, retire)
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ResidentRelease {
    PartialTile,
    Cancelled,
    ResetSpeculator,
    Rollback,
}

fn resident_release(partial_tile: bool, end: &End, spec_reset: bool) -> ResidentRelease {
    if partial_tile {
        ResidentRelease::PartialTile
    } else if matches!(end, End::Aborted) {
        ResidentRelease::Cancelled
    } else if spec_reset {
        ResidentRelease::ResetSpeculator
    } else {
        ResidentRelease::Rollback
    }
}

fn unattested(error: String) -> String {
    format!("engine rollback not attested; process restart required: {error}")
}

/// The speculative half of a resident rollback, ahead of [`rollback`]: a
/// client `cancel` keeps the snapshots its prompt captured; the target's
/// session state and the drafter reset.
fn reset_drafting(
    state: &mut dyn ArchModel,
    gpus: &mut Gpus,
    drafter: &mut dyn Speculator,
    cancel: bool,
) -> Result<(), String> {
    if cancel {
        state.session_commit_live_mesh(gpus, &[]);
    }
    let gpu = &mut gpus.devices[0];
    state.reset_session_state(gpu)?;
    drafter.reset(gpu)
}

/// Test-only (`serve-fault-inject`): the next [`rollback`] fails before any
/// owner reset. Process-global and one-shot: the daemon's stdin reader arms
/// it from an `abort` carrying `test_fault_engine_reset: true`.
#[cfg(feature = "serve-fault-inject")]
static ENGINE_RESET_FAULT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[cfg(all(test, feature = "serve-fault-inject"))]
static ENGINE_DRAIN_FAULT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// The attested rollback of the resident state (the singleton's): the
/// request's outputs drained and freed, the deferred seed dropped, every
/// owner reset. The assistant-turn cache stays: a turn that rolls back
/// added nothing to it, and the prompts of other conversations render
/// through it.
fn rollback(
    state: &mut dyn ArchModel,
    runner: &mut MeshRunner,
    gpus: &mut Gpus,
    spec_deferred_seed: &mut Option<hipfire_loader::DeferredSpecSeed>,
    request: Option<MeshRequest>,
) -> Result<(), String> {
    if let Some(request) = request {
        let _ = runner.end(request, gpus);
    }
    *spec_deferred_seed = None;
    if (state as &dyn std::any::Any).is::<hipfire_arch_deepseek4::Deepseek4Bundle>() {
        let gpu = &mut gpus.devices[0];
        state.reset_session_state(gpu)?;
        return gpu
            .hip
            .device_synchronize()
            .map_err(|e| format!("G9 reset: {e:?}"));
    }
    let family = state
        .mesh_family()
        .ok_or("the model declares no engine family")?;
    #[cfg(feature = "serve-fault-inject")]
    if ENGINE_RESET_FAULT.swap(false, std::sync::atomic::Ordering::SeqCst) {
        return Err("injected engine reset fault".into());
    }
    runner.reset(family, gpus)
}

impl<'a> Ctx<'a> {
    #[allow(clippy::too_many_arguments)]
    fn of(
        lives: &'a mut [Option<Live>],
        max_batch_tokens: usize,
        route: GenerationRoute,
        sched: &'a mut ContinuousBatchScheduler,
        m: &'a mut LoadedModel,
        runner: &'a mut MeshRunner,
        gpus: &'a mut Gpus,
        stdout: &'a mut Stdout,
        sep_prefill_tick: &'a mut Option<(usize, Instant)>,
        slices: &'a mut Slices,
    ) -> Result<Self, String> {
        let LoadedModel {
            state,
            tokenizer,
            seq_pos,
            conversation_tokens,
            spec_deferred_seed,
            speculator,
            ..
        } = m;
        Ok(Self {
            sched,
            lives,
            runner,
            state: state.as_deref_mut().ok_or("the model has no state")?,
            gpus,
            tokenizer: tokenizer.as_ref().ok_or("tokenizer missing")?,
            stdout,
            conversation: conversation_tokens,
            seq_pos,
            spec_deferred_seed,
            speculator,
            max_batch_tokens,
            route,
            mixed_prefill_lanes_disabled: !mixed_prefill_enabled(
                hipfire_config::developer_var("HIPFIRE_MIXED_PREFILL_LANES")
                    .ok()
                    .as_deref(),
            ),
            transfer_failure: None,
            sep_prefill_tick,
            slices,
        })
    }

    fn lanes(&mut self) -> Result<&mut dyn MeshLanes, String> {
        self.state
            .engine_lanes()
            .ok_or_else(|| "the load staged no engine lanes".to_string())
    }

    fn trim_lane(&mut self, tag: u64, kept: usize) -> Result<(), String> {
        let trimmed = self
            .state
            .mesh_family()
            .and_then(|family| family.mesh_lanes())
            .ok_or("the load staged no engine lanes")?
            .trim_window(self.gpus, tag, kept);
        drain_raon_partial_submission(self.route, trimmed, self.runner, self.gpus, "trim")
    }

    fn live(&mut self, idx: usize) -> &mut Live {
        self.lives[idx]
            .as_mut()
            .expect("the scheduler names admitted requests")
    }

    /// [`rollback`] on this tick's borrows.
    fn rollback(&mut self, request: Option<MeshRequest>) -> Result<(), String> {
        rollback(
            &mut *self.state,
            self.runner,
            self.gpus,
            self.spec_deferred_seed,
            request,
        )
    }
}

impl TickBatch for Ctx<'_> {
    fn check_epoch(&mut self) -> Result<(), String> {
        match self
            .transfer_failure
            .take()
            .or_else(|| self.runner.quarantined().map(str::to_owned))
        {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    /// Give an ended request its terminal: release what its state held, then
    /// `commit_ready` (finished) or the cancel / error.
    /// `Err`: the resident rollback was not attested; the driver fails closed.
    fn settle(&mut self, core: &mut Scheduler, ended: Ended) -> Result<(), String> {
        let Ended {
            idx,
            place,
            exit,
            generated,
            first_commit,
            drafting,
            fed,
        } = ended;
        let (key, admission) = {
            let live = self.live(idx);
            (live.key.clone(), live.admission)
        };
        let _scope = BatchAttemptScope::enter_for_generation(&key.id, key.attempt_id, admission);
        // A speculative request's drafter goes back to the load, its windows
        // stamped on a finished request's `done`.
        let (done_spec, spec_reset) = match drafting {
            Some(mut drafting) => {
                let done_spec = (SpecDone::finish(&mut drafting), drafting.invalidated);
                *self.speculator = Some(drafting.drafter);
                (Some(done_spec), true)
            }
            // A window lane's drafter went back at its park.
            None => (self.live(idx).lane_spec.take().map(|s| (s, false)), false),
        };
        let Some(end) = End::of(exit, |finish| {
            self.finish(idx, place, finish, generated, first_commit, done_spec)
        }) else {
            return Ok(());
        };
        // An aborted resident request may leave epochs in flight; a failed
        // drain of them is a device failure, not a client cancel.
        let end = match end {
            End::Aborted if place == Place::Resident => match self.runner.settle(self.gpus) {
                Ok(()) => {
                    log_resident_cancel(self.live(idx).tag);
                    End::Aborted
                }
                Err(error) => End::Failed(format!("drain failed: {error}"), "gpu"),
            },
            end => end,
        };
        let mut live = self.lives[idx]
            .take()
            .expect("an ended request is admitted");
        live.publish_fallback();
        // The image encode at its begin ended it: no row of its prompt ran,
        // so the state needs no rollback (a record it moved stays live).
        if let Some(end) = live.media_end.take() {
            if place == Place::Resident {
                core.release_resident();
            }
            let retire = || self.sched.abort_lane(idx, &key, admission);
            return end.publish(self.route, self.stdout, &key.id, 0, Ok(()), retire);
        }
        let released = match place {
            Place::Resident => {
                match resident_release(self.slices.has_partial_tile(), &end, spec_reset) {
                    // Partial layers changed recurrent state but not the prompt position.
                    // Never park that state as a reusable prefix.
                    ResidentRelease::PartialTile => {
                        self.state.session_commit_live_mesh(self.gpus, &[]);
                        self.rollback(live.request)
                            .and(self.slices.release(&mut self.gpus.devices[0]))
                    }
                    ResidentRelease::Cancelled => {
                        let history = match &self.sched.lanes[idx] {
                            BatchLane::Running(lane) => lane.conversation_tokens.as_slice(),
                            _ => &[],
                        };
                        release_cancelled(
                            &mut *self.state,
                            self.runner,
                            self.gpus,
                            self.spec_deferred_seed,
                            self.speculator,
                            spec_reset,
                            live.tag,
                            &live.prompt,
                            &live.media_identity(),
                            history,
                            fed,
                            live.request,
                        )
                    }
                    // A failed speculative request: target and drafter reset.
                    ResidentRelease::ResetSpeculator => match self.speculator.as_deref_mut() {
                        Some(drafter) => {
                            reset_drafting(&mut *self.state, self.gpus, drafter, false)
                        }
                        None => Err("the drafter did not come back".into()),
                    }
                    .and_then(|()| self.rollback(live.request)),
                    ResidentRelease::Rollback => self.rollback(live.request),
                }
            }
            Place::Lane if matches!(end, End::Aborted) => match self.state.engine_lanes() {
                Some(lanes) => {
                    cancel_lane(
                        lanes,
                        &mut self.runner.records,
                        live.tag,
                        &live.prompt,
                        &live.media_identity(),
                    );
                    Ok(())
                }
                None => Err("the load staged no engine lanes".to_string()),
            },
            Place::Lane => match self.runner.quarantined() {
                Some(reason) => Err(reason.to_owned()),
                None => self.lanes().map(|lanes| lanes.free_lane(live.tag)),
            },
            Place::Queued => Ok(()),
        };
        // Rolled back (or kept): the next request may take the resident state.
        if place == Place::Resident {
            core.release_resident();
        }
        end.publish(
            self.route,
            self.stdout,
            &key.id,
            generated,
            released,
            || self.sched.abort_lane(idx, &key, admission),
        )
    }
}

impl Ctx<'_> {
    /// A finished request: its stream flushed, its state kept where it ran
    /// until the terminal settles (a lane then becomes its conversation's
    /// record), its `done` staged and `commit_ready` written.
    fn finish(
        &mut self,
        idx: usize,
        place: Place,
        finish: Finish,
        generated: usize,
        first_commit: Option<Instant>,
        spec: Option<(SpecDone, bool)>,
    ) -> Result<(), (String, &'static str)> {
        let gpu = |error: String| (error, "gpu");
        if place == Place::Resident {
            // Greedy decode leaves its last epochs in flight.
            if let Some(request) = self.live(idx).request.take() {
                self.runner
                    .end(request, self.gpus)
                    .map_err(|error| gpu(format!("drain failed: {error}")))?;
            }
        }
        let (slots, lane_capacity) = (self.sched.lanes.len(), self.sched.lane_capacity);
        let live = self.lives[idx]
            .as_mut()
            .ok_or_else(|| gpu("finished request missing".into()))?;
        let (finish_reason, tool_calls) =
            live.wire
                .finish(self.stdout, &live.key.id, finish == Finish::Length)?;
        let BatchLane::Running(lane) = &mut self.sched.lanes[idx] else {
            return Err(gpu("a finished request's lane is not running".into()));
        };
        let end = Instant::now();
        let prompt_done = live.prompt_done.unwrap_or(end);
        let millis = |d: Duration| d.as_secs_f64() * 1000.0;
        let metrics = DoneMetrics {
            prompt_tokens: live.prompt.len(),
            cached_tokens: live.reused,
            // The run's count (EOS excluded), as on a singleton: the lane's
            // stream also holds the EOS id.
            generated,
            prefill_ms: millis(prompt_done - live.t0),
            ttft_ms: millis(first_commit.unwrap_or(prompt_done) - live.t0),
            decode_ms: millis(end - prompt_done),
            total_ms: millis(end - live.t0),
        };
        let mut done = metrics.done_value(&live.key.id, finish_reason);
        live.wire.stamp_done(&mut done, &metrics);
        live.stamp_fallback(&mut done);
        live.publish_fallback();
        if let (Some((spec_done, invalidated)), Some(spec)) = (spec, live.spec.as_ref()) {
            (spec.stamp)(&mut done, &spec_done);
            live.invalidated |= invalidated;
        }
        stage_terminal_tool_calls(&mut done, finish_reason, &tool_calls);
        attach_continuous_batch_route_evidence(
            &mut done,
            slots,
            idx,
            lane_capacity,
            lane.max_active_lanes.max(1),
        );
        live.history = std::mem::take(&mut lane.conversation_tokens);
        live.streamed = std::mem::take(&mut lane.streamed_tokens);
        live.held = Some(place);
        let ready = commit_ready_envelope(&done)
            .ok_or_else(|| gpu("staged done is not an object".into()))?;
        if !self.sched.mark_awaiting_commit(idx, done) {
            return Err(gpu("mark_awaiting_commit failed".into()));
        }
        writeln!(self.stdout, "{ready}")
            .and_then(|()| self.stdout.flush())
            .map_err(|e| gpu(e.to_string()))
    }
}

impl Batch for Ctx<'_> {
    fn first_use_marker(&self) -> Option<rdna_compute::FirstUseMarker> {
        self.gpus.devices.first().map(|gpu| gpu.first_use_marker())
    }

    /// The lanes minus those finished requests hold until their terminal
    /// settles (records give their lane up on demand).
    fn lane_capacity(&mut self) -> usize {
        let held = self
            .lives
            .iter()
            .flatten()
            .filter(|live| live.held == Some(Place::Lane))
            .count();
        self.lanes()
            .map_or(0, |lanes| lanes.lane_capacity().saturating_sub(held))
    }

    fn lane_rows(&mut self) -> usize {
        let cap = self.max_batch_tokens;
        self.lanes().map_or(0, |lanes| lanes.lane_rows().min(cap))
    }

    fn note_active_lanes(&mut self, idx: usize, active: usize) {
        if let Some(BatchLane::Running(lane)) = self.sched.lanes.get_mut(idx) {
            lane.max_active_lanes = lane.max_active_lanes.max(active);
        }
    }

    fn row_budget(&mut self) -> usize {
        self.max_batch_tokens
    }

    fn prompt_grid_step(&mut self) -> usize {
        prompt_bounds(self.state, self.max_batch_tokens).0
    }

    fn prompt_row_budget(&mut self, active_lanes: usize, queued_prompts: usize) -> usize {
        prompt_row_budget_for_state(
            self.route,
            self.state,
            self.sched,
            self.max_batch_tokens,
            self.mixed_prefill_lanes_disabled,
            active_lanes,
            queued_prompts,
            hipfire_config::serve_target_itl_ms(),
            hipfire_config::qwen4_lane_row_exact(),
        )
    }

    fn supports_mixed_prefill_lanes(&mut self) -> bool {
        supports_mixed_for_state(self.route, self.state, self.mixed_prefill_lanes_disabled)
    }

    /// The singleton's request start on the resident state: the session plan
    /// picks the reused prefix (restore, live continuation or reset).
    fn begin(&mut self, idx: usize, concurrent: bool) -> Result<RequestRun, String> {
        if self.route == GenerationRoute::Deepseek4Ar && !self.conversation.is_empty() {
            // A singleton can leave a live prefix before the first peer arrives.
            self.state.session_commit_live(self.conversation);
        }
        self.conversation.clear();
        *self.seq_pos = 0;
        let live = self.lives[idx]
            .as_mut()
            .ok_or("begin of a missing request")?;
        let (prompt, budget) = (&live.prompt, live.budget);
        if live.spec.is_some() {
            // Speculative: the drafter's session plan; the request owns the
            // load's drafter until it ends ([`Ended::drafting`]). Refuse
            // before a record moves onto the resident state.
            if let Some(message) = self.runner.quarantined() {
                return Err(message.to_owned());
            }
            if self.speculator.is_none() {
                return Err("the load's drafter is held by another request".into());
            }
        }
        let drafter = match (&live.spec, self.speculator.as_mut()) {
            (Some(_), Some(drafter)) => Some(&mut **drafter),
            _ => None,
        };
        let (reused, prefill_media) = match &live.media {
            None => (
                plan_reuse(
                    &mut *self.state,
                    &mut self.runner.records,
                    self.gpus,
                    prompt,
                    drafter,
                )
                .map_err(|error| transfer_failure(&mut self.transfer_failure, error))?,
                None,
            ),
            Some(mm) => {
                let (key, admission) = (&live.key, live.admission);
                let (reused, media) = plan_media(
                    &mut *self.state,
                    &mut self.runner.records,
                    self.gpus,
                    prompt,
                    &mm.expanded.media,
                    &mut live.media_end,
                    &mut self.transfer_failure,
                    |state, gpus, reused| {
                        prepare_prefill_media(
                            state,
                            gpus.lead(),
                            self.stdout,
                            &mm.expanded,
                            &mm.payloads,
                            reused,
                            &key.id,
                            &|| batch_check_abort(&key.id, key.attempt_id, admission),
                        )
                    },
                )?;
                (reused, Some(media))
            }
        };
        if self.route == GenerationRoute::Deepseek4Ar {
            let gpu = &mut self.gpus.devices[0];
            let b = g9(self.state)?;
            hipfire_arch_deepseek4::forward::ensure_request_capacity(
                &b.config,
                &mut b.state,
                gpu,
                b.pbs.as_mut().ok_or("missing G9 prompt scratch")?,
                prompt.len() + budget,
            )?;
            if reused == 0 {
                b.reset_session_state(gpu)?;
            }
            live.reused = reused;
            let mut run = RequestRun::new(
                prompt.len(),
                reused,
                budget,
                live.sampler.clone(),
                live.seed,
            );
            run.deepseek4_rng = Some((
                hipfire_arch_deepseek4::sampling::Xorshift::new(live.seed.into()),
                crate::dense::deepseek4_top_k(),
            ));
            return Ok(run);
        }
        if let Some(spec) = live.spec.as_ref() {
            let drafter = self.speculator.as_deref_mut().expect("checked above");
            let think_close = self.tokenizer.special_token_id("</think>");
            let plan = Plan::new(
                drafter,
                self.state,
                (reused, None),
                &spec.config,
                live.sampler.temperature,
                self.gpus.devices.first(),
                think_close,
            )?;
            let drafter = self.speculator.take().expect("checked above");
            live.reused = plan.reused;
            live.spec_route = plan.route;
            return Ok(request_run_for_route(
                self.route,
                prompt.len(),
                plan.reused,
                budget,
                live.sampler.clone(),
                live.seed,
                live.media.is_some(),
            )
            .with_drafting(plan.drafting(drafter)));
        }
        // After the record move: an unpark's adopt_live clears the limit.
        self.state
            .session_request_write_limit(prompt.len().saturating_add(budget).saturating_add(1));
        let family = self
            .state
            .mesh_family()
            .ok_or("the model declares no engine family")?;
        // Kept from here on: a failed begin rolls back through it.
        let request = match self.runner.begin(&*family, self.gpus) {
            Ok(request) => request,
            Err(error) => {
                if let Some(media) = prefill_media {
                    media.free_gpu(&mut self.gpus.devices[0]);
                }
                return Err(error);
            }
        };
        live.request = Some(request);
        match prefill_media {
            Some(media) => {
                family.begin_multimodal_prompt(self.gpus, &live.prompt, reused, Some(media))?
            }
            None if concurrent => {
                family.begin_concurrent_prompt(self.gpus, &live.prompt, reused)?
            }
            None => family.begin_prompt(self.gpus, &live.prompt, reused)?,
        }
        live.reused = reused;
        Ok(request_run_for_route(
            self.route,
            live.prompt.len(),
            reused,
            budget,
            live.sampler.clone(),
            live.seed,
            live.media.is_some(),
        ))
    }

    fn prefill_slice(
        &mut self,
        idx: usize,
        rows: Range<usize>,
        peers: bool,
    ) -> Result<PromptSlice, String> {
        if self.route != GenerationRoute::Qwen4Ar || !self.slices.active(peers) {
            return Ok(PromptSlice::Whole);
        }
        let Some(bundle) = self
            .state
            .mesh_family()
            .and_then(|f| f.sliced_prompt(&self.gpus.devices[0]))
        else {
            return if self.slices.has_partial_tile() {
                Err("resident slice lost its forward".into())
            } else {
                Ok(PromptSlice::Whole)
            };
        };
        let live = self.lives[idx].as_mut().ok_or("missing resident prompt")?;
        self.slices
            .run(bundle, self.runner, self.gpus, live, rows, peers)
    }

    fn prefill(
        &mut self,
        idx: usize,
        rows: Range<usize>,
    ) -> Result<(usize, Option<Vec<f32>>), String> {
        let live = self.lives[idx]
            .as_mut()
            .ok_or("prefill of a missing request")?;
        let _progress =
            hipfire_runtime::prefill_progress::scope(&live.key.id, Some(live.key.attempt_id));
        let t0 = Instant::now();
        if self.route == GenerationRoute::Deepseek4Ar {
            let b = g9(self.state)?;
            let logits = hipfire_arch_deepseek4::forward::forward_prefill_batch_chunked(
                &b.config,
                &b.weights,
                &mut b.state,
                &mut self.gpus.devices[0],
                &live.prompt[rows.clone()],
                rows.start as u32,
                b.pbs.as_mut().ok_or("missing G9 prompt scratch")?,
            )?;
            record_prefill(self.sep_prefill_tick, rows.len(), t0);
            b.state.n_tokens = rows.end as u64;
            hipfire_runtime::prefill_progress::report(
                rows.end - live.reused,
                live.prompt.len() - live.reused,
            );
            let last = rows.end == live.prompt.len();
            if last {
                live.prompt_done = Some(Instant::now());
            }
            return Ok((rows.end, last.then_some(logits)));
        }
        let request = live
            .request
            .as_ref()
            .ok_or("prefill off the resident state")?;
        let family = self
            .state
            .mesh_family()
            .ok_or("the model declares no engine family")?;
        let prefill_start = rows.start;
        let done = {
            let mut forwards = super::mesh::MeshForwards {
                runner: &mut *self.runner,
                request,
                family,
                gpus: &mut *self.gpus,
                prompt: &live.prompt,
                budget: live.budget,
                prompt_done: None,
            };
            let out = super::Forwards::prefill(&mut forwards, rows);
            (out, forwards.prompt_done)
        };
        if done.1.is_some() {
            live.prompt_done = done.1;
        }
        // Reported here, inside this request's progress scope: `step` reports after this
        // returns, when no scope is installed (the batch thread serves many requests).
        if let Ok((end, _)) = &done.0 {
            let ran = end.saturating_sub(prefill_start);
            record_prefill(self.sep_prefill_tick, ran, t0);
            hipfire_runtime::prefill_progress::report(
                end.saturating_sub(live.reused),
                live.prompt.len().saturating_sub(live.reused),
            );
        }
        done.0
    }

    fn prefill_with_lanes(
        &mut self,
        idx: usize,
        rows: Range<usize>,
        lane_rows: &[(usize, u32, bool)],
    ) -> Result<Option<((usize, Option<Vec<f32>>), Vec<Next>)>, String> {
        if self.mixed_prefill_lanes_disabled || self.route == GenerationRoute::Deepseek4Ar {
            return Ok(None);
        }
        if let Some(reason) = self.runner.quarantined() {
            return Err(reason.to_owned());
        }
        let tagged: Vec<_> = lane_rows
            .iter()
            .map(|&(lidx, token, logits)| {
                let live = self.live(lidx);
                let pick = if !logits {
                    LanePick::Top1
                } else if live.sampler.temperature <= 0.0 {
                    LanePick::GreedyLogits
                } else if live.client_seeded {
                    LanePick::SeededLogits
                } else {
                    LanePick::SampledLogits
                };
                (live.tag, token, pick)
            })
            .collect();
        self.runner.settle(self.gpus)?;
        let (key_id, key_attempt, reused, prompt_len) = {
            let live = self.lives[idx]
                .as_ref()
                .ok_or("mixed prefill of a missing request")?;
            (
                live.key.id.clone(),
                live.key.attempt_id,
                live.reused,
                live.prompt.len(),
            )
        };
        let _progress = hipfire_runtime::prefill_progress::scope(&key_id, Some(key_attempt));
        let _phase = hipfire_runtime::prefill_progress::prompt_phase();
        let t0 = Instant::now();
        let out = {
            let live = self.lives[idx]
                .as_ref()
                .ok_or("mixed prefill of a missing request")?;
            let request = live
                .request
                .as_ref()
                .ok_or("mixed prefill off the resident state")?;
            let Some(lanes) = self
                .state
                .mesh_family()
                .and_then(|family| family.mesh_lanes())
            else {
                return Ok(None);
            };
            match lanes.step_lanes_with_prompt(
                self.gpus,
                request,
                &live.prompt,
                rows.len(),
                &tagged,
            ) {
                Ok(out) => out,
                Err(error) => {
                    // A partial mixed forward may have touched both resident
                    // and lane state after AR tokens already streamed; drain
                    // and quarantine on drain failure rather than re-running.
                    if let Err(drain_err) = self.gpus.drain_mesh_edges() {
                        self.runner.quarantine(
                            self.gpus,
                            format!("mixed prefill+lanes drain: {drain_err}"),
                        );
                    }
                    return Err(error);
                }
            }
        };
        let Some(((end, logits), lane_outs)) = out else {
            return Ok(None);
        };
        let ran = end.saturating_sub(rows.start);
        let (grid_step, _) = prompt_bounds(self.state, self.max_batch_tokens);
        self.sched.prompt_budget.observe_prefill(
            true,
            lane_rows.len(),
            ran,
            t0.elapsed().as_secs_f64() * 1000.0,
            grid_step,
        );
        if logits.is_some() {
            if let Some(live) = self.lives[idx].as_mut() {
                live.prompt_done = Some(Instant::now());
            }
        }
        hipfire_runtime::prefill_progress::report(
            end.saturating_sub(reused),
            prompt_len.saturating_sub(reused),
        );
        let nexts = lane_outs
            .into_iter()
            .map(|out| match out {
                DecodeOut::Top1(id) => Next::Top1(id),
                DecodeOut::Logits(row) => Next::Logits(row),
                DecodeOut::Device => unreachable!("lane rows come back to the host"),
            })
            .collect();
        Ok(Some(((end, logits), nexts)))
    }

    fn prefill_rerun(&mut self, idx: usize) -> Result<Option<usize>, String> {
        if self.route == GenerationRoute::Deepseek4Ar {
            return Ok(None);
        }
        let live = self.lives[idx]
            .as_mut()
            .ok_or("rerun of a missing request")?;
        let request = live
            .request
            .as_ref()
            .ok_or("rerun off the resident state")?;
        let family = self
            .state
            .mesh_family()
            .ok_or("the model declares no engine family")?;
        super::Forwards::prefill_rerun(&mut super::mesh::MeshForwards {
            runner: &mut *self.runner,
            request,
            family,
            gpus: &mut *self.gpus,
            prompt: &live.prompt,
            budget: live.budget,
            prompt_done: None,
        })
    }

    fn decode(
        &mut self,
        idx: usize,
        token: Option<u32>,
        top1: bool,
        keep: bool,
    ) -> Result<(u32, Next), String> {
        if self.route == GenerationRoute::Deepseek4Ar {
            let token = token.ok_or("G9 requires a host token")?;
            let b = g9(self.state)?;
            let pos = b.state.n_tokens as u32;
            let logits = hipfire_arch_deepseek4::forward::decode_step_with_graph(
                &b.config,
                &b.weights,
                &mut b.state,
                &mut self.gpus.devices[0],
                token,
                pos,
            )?;
            return Ok((token, Next::Logits(logits)));
        }
        let live = self.lives[idx]
            .as_mut()
            .ok_or("decode of a missing request")?;
        let request = live
            .request
            .as_ref()
            .ok_or("decode off the resident state")?;
        let family = self
            .state
            .mesh_family()
            .ok_or("the model declares no engine family")?;
        let (ran, out) = self
            .runner
            .decode_epoch(request, family, self.gpus, token, top1, keep)?;
        Ok((
            ran,
            match out {
                DecodeOut::Top1(id) => Next::Top1(id),
                DecodeOut::Logits(row) => Next::Logits(row),
                DecodeOut::Device => Next::Device,
            },
        ))
    }

    /// The resident epochs drain, the state moves into the request's lane,
    /// and its resident outputs are freed.
    fn park(&mut self, idx: usize, seed: u32, remaining: usize) -> Result<(), String> {
        self.runner.settle(self.gpus)?;
        let BatchLane::Running(lane) = &self.sched.lanes[idx] else {
            return Err("a parked request's lane is not running".into());
        };
        let live = self.lives[idx]
            .as_mut()
            .ok_or("park of a missing request")?;
        let lanes = self
            .state
            .engine_lanes()
            .ok_or("the load staged no engine lanes")?;
        make_room(lanes, &mut self.runner.records);
        if let Err(error) = lanes.park(
            self.gpus,
            live.tag,
            &live.prompt,
            &lane.streamed_tokens,
            seed,
            remaining,
        ) {
            return Err(transfer_failure(&mut self.transfer_failure, error));
        }
        if let Some(request) = live.request.take() {
            if let Err(error) = self.runner.end(request, self.gpus) {
                let error = LaneTransferError::Transferred(error);
                return Err(transfer_failure(&mut self.transfer_failure, error));
            }
        }
        Ok(())
    }

    /// A cold prompt (no session reuse, no record it continues) the lanes
    /// prefill whole: an AR one on lanes that take AR requests, a speculative
    /// one that [`Self::lane_takes`] would park on lanes that run windows,
    /// greedy only (the lane picks its first token by argmax), while the
    /// load's drafter is home (no resident request owns the drafter or the
    /// capture the joint wave writes).
    fn joins(&mut self, idx: usize) -> Option<usize> {
        // An image prompt prefills on the resident state (its images splice
        // into its rows there).
        let live = self.lives[idx]
            .as_ref()
            .filter(|live| live.media.is_none())?;
        let rows = live.prompt.len();
        let takes = match &live.spec {
            None => cold_ar(self.state, &self.runner.records, &live.prompt),
            Some(_) => {
                let home = self.speculator.as_deref();
                spec_joins(
                    home.is_some(),
                    live.sampler.temperature <= 0.0,
                    hipfire_runtime::sampler::PenaltyTable::flags_for(&live.sampler) != 0,
                    live.window_stops,
                    continued_record(&self.runner.records, &live.prompt).is_some(),
                    home.map_or(0, |drafter| {
                        Plan::reuse(&*self.state, drafter, &live.prompt)
                    }),
                )
            }
        };
        let lanes = self.state.engine_lanes()?;
        let route = match live.spec {
            None => lanes.ar_lanes(),
            Some(_) => lanes.windows(),
        };
        let fits = route && (1..=lanes.joint_prompt_rows(self.gpus)).contains(&rows);
        (takes && fits).then_some(rows)
    }

    fn joins_with_peers(&mut self, idx: usize) -> bool {
        let Some(live) = self.lives[idx].as_ref().filter(|live| live.media.is_none()) else {
            return false;
        };
        self.state.engine_lanes().is_some_and(|lanes| {
            let route = match live.spec {
                None => lanes.ar_lanes(),
                Some(_) => lanes.windows(),
            };
            route && lanes.prefers_lane_prefill()
        })
    }

    /// Records give their lanes up until every prompt has one (none when the
    /// free lanes and the records cannot hold them all: the refusal then keeps
    /// every record); the prompts' runs start cold, their prompts done. A
    /// window lane's run holds no drafter, as a parked one's: its `done`
    /// names the load's drafter and counts the lane's windows.
    fn prefill_joint(&mut self, idxs: &[usize]) -> Result<Option<Vec<(RequestRun, Next)>>, String> {
        if let [gpu] = &mut self.gpus.devices[..] {
            gpu.resume_eager().map_err(|e| {
                transfer_failure(
                    &mut self.transfer_failure,
                    LaneTransferError::Transferred(e.to_string()),
                )
            })?;
        }
        let drafter = self
            .speculator
            .as_deref()
            .map(|d| (d.name(), d.block_size()));
        let lanes = self
            .state
            .mesh_family()
            .and_then(|family| family.mesh_lanes())
            .ok_or("the load staged no engine lanes")?;
        if lanes.free_lanes() + self.runner.records.len() < idxs.len() {
            return Ok(None);
        }
        while lanes.free_lanes() < idxs.len() && !self.runner.records.is_empty() {
            lanes.free_lane(self.runner.records.remove(0).tag);
        }
        let prompts: Vec<(u64, &[u32], usize)> = idxs
            .iter()
            .map(|&idx| {
                let live = self.lives[idx]
                    .as_ref()
                    .expect("a queued request is admitted");
                (live.tag, live.prompt.as_slice(), live.budget)
            })
            .collect();
        let t0 = Instant::now();
        let outs = match lanes.prefill_joint(self.gpus, &prompts) {
            Ok(outs) => outs,
            Err(LaneTransferError::Refused(error)) => {
                eprintln!("[engine] joint prefill refused: {error}");
                return Ok(None);
            }
            Err(error) => return Err(transfer_failure(&mut self.transfer_failure, error)),
        };
        let done = Instant::now();
        let total: usize = prompts.iter().map(|(_, prompt, _)| prompt.len()).sum();
        record_prefill(self.sep_prefill_tick, total, t0);
        eprintln!(
            "[engine] joint prefill: {} prompts, {total} rows",
            idxs.len()
        );
        let mut runs = Vec::with_capacity(idxs.len());
        for (&idx, out) in idxs.iter().zip(outs) {
            let live = self.live(idx);
            live.reused = 0;
            live.prompt_done = Some(done);
            let first = match (out, live.spec.is_some(), drafter) {
                (DecodeOut::Logits(row), false, _) => Next::Logits(row),
                (DecodeOut::Top1(seed), true, Some((name, block))) => {
                    live.lane_spec = Some(SpecDone {
                        drafter: name,
                        tally: Default::default(),
                        block,
                        stats: None,
                        fields: None,
                        floor: None,
                    });
                    Next::Top1(seed)
                }
                _ => {
                    // The requests end still queued, so nothing else frees their lanes.
                    let tags: Vec<u64> = idxs.iter().map(|&idx| self.live(idx).tag).collect();
                    if let Ok(lanes) = self.lanes() {
                        tags.into_iter().for_each(|tag| lanes.free_lane(tag));
                    }
                    return Err("a joint lane's first token does not fit its route".into());
                }
            };
            let run = RequestRun::new(
                live.prompt.len(),
                0,
                live.budget,
                live.sampler.clone(),
                live.seed,
            );
            runs.push((run, first));
        }
        Ok(Some(runs))
    }

    /// Speculative requests on lanes that run windows (their windows are the
    /// singleton's greedy or naive sampled accept; sampled only on lanes that
    /// continue the seeded stream), AR ones on lanes that take AR requests.
    /// Only greedy native Qwen4 MTP lanes can defer EOS to ChatML.
    fn lane_takes(&mut self, idx: usize) -> bool {
        let live = self.lives[idx]
            .as_mut()
            .expect("the scheduler names admitted requests");
        let fit = LaneFit::of(
            self.state.engine_lanes().map(|lanes| &*lanes),
            live.spec.as_ref().map(|spec| &spec.config),
            &live.sampler,
            live.client_seeded,
            live.window_stops,
        );
        let declined = fit.declined();
        if let Some(reason) = declined {
            live.fell_back(Fallback::LaneToResident, reason);
        }
        declined.is_none()
    }

    /// The drafter's state moves into the lane with the resident state; the
    /// drafter, reset, goes back to the load for the next request (the
    /// legacy promotion's release: the resident graphs are re-captured).
    fn park_window(&mut self, idx: usize, run: &mut RequestRun) -> Result<(), String> {
        // Checked before the swap: a refused boundary leaves `run` unchanged.
        if !matches!(run.next_work(), super::Work::Verify { ar: false, .. }) {
            return Err("a parked speculative request was not at a window boundary".into());
        }
        let remaining = run.remaining();
        let live = self.lives[idx]
            .as_mut()
            .ok_or("park of a missing request")?;
        let d = run.draft.as_mut().ok_or("a window lane needs a drafter")?;
        let request_class = if live.sampler.temperature <= 0.0 {
            RequestClass::Greedy
        } else if live.client_seeded {
            RequestClass::SeededSampled
        } else {
            RequestClass::UnseededSampled
        };
        let lanes = self
            .state
            .mesh_family()
            .and_then(|family| family.mesh_lanes())
            .ok_or("the load staged no engine lanes")?;
        make_room(lanes, &mut self.runner.records);
        let rearm = !lanes.tapes_follow_states();
        if let Err(error) = lanes.park_window(
            self.gpus,
            live.tag,
            &live.prompt,
            &d.emitted,
            &mut *d.drafter,
            remaining,
            request_class,
        ) {
            return Err(transfer_failure(&mut self.transfer_failure, error));
        }
        let Some(mut d) = run.take_window_drafting() else {
            let error = LaneTransferError::Transferred("parked request lost its drafter".into());
            return Err(transfer_failure(&mut self.transfer_failure, error));
        };
        live.lane_spec = Some(SpecDone {
            stats: None,
            ..SpecDone::of(&d)
        });
        let reset = reset_parked_drafter(&mut self.gpus.devices[0], &mut *d.drafter, rearm);
        *self.speculator = Some(d.drafter);
        if let Err(error) = reset {
            let error = LaneTransferError::Transferred(error);
            return Err(transfer_failure(&mut self.transfer_failure, error));
        }
        Ok(())
    }

    fn step_lanes(&mut self, rows: &[(usize, u32, bool)]) -> Result<Vec<Next>, String> {
        let tagged: Vec<_> = rows
            .iter()
            .map(|&(idx, token, logits)| {
                let live = self.live(idx);
                let pick = if !logits {
                    LanePick::Top1
                } else if live.sampler.temperature <= 0.0 {
                    LanePick::GreedyLogits
                } else if live.client_seeded {
                    LanePick::SeededLogits
                } else {
                    LanePick::SampledLogits
                };
                (live.tag, token, pick)
            })
            .collect();
        let gpus = &mut *self.gpus;
        let t0 = Instant::now();
        let outs = self
            .state
            .engine_lanes()
            .ok_or("the load staged no engine lanes")?
            .step_lanes(gpus, &tagged);
        let outs = if matches!(
            self.route,
            GenerationRoute::Deepseek4Ar | GenerationRoute::Qwen4Ar
        ) {
            outs.inspect_err(|_| {
                let _ = drain_forward(self.runner, gpus, "lane");
            })
        } else {
            drain_raon_partial_submission(self.route, outs, self.runner, gpus, "lane")
        }?;
        if self.route == GenerationRoute::Qwen4Ar && self.slices.step_ms != 0 {
            self.slices.decode_ms = t0.elapsed().as_secs_f64() * 1000.0;
        }
        if let Some((pre_rows, pre_t0)) = self.sep_prefill_tick.take() {
            let (grid_step, _) = prompt_bounds(self.state, self.max_batch_tokens);
            self.sched.prompt_budget.observe_prefill(
                false,
                rows.len(),
                pre_rows,
                pre_t0.elapsed().as_secs_f64() * 1000.0,
                grid_step,
            );
        } else {
            self.sched
                .prompt_budget
                .observe_decode(rows.len(), t0.elapsed().as_secs_f64() * 1000.0);
        }
        Ok(outs
            .into_iter()
            .map(|out| match out {
                DecodeOut::Top1(id) => Next::Top1(id),
                DecodeOut::Logits(row) => Next::Logits(row),
                DecodeOut::Device => unreachable!("lane rows come back to the host"),
            })
            .collect())
    }

    fn step_windows(&mut self, rows: &[(usize, usize)]) -> Result<Vec<Vec<u32>>, String> {
        let lanes = self
            .state
            .mesh_family()
            .and_then(|family| family.mesh_lanes())
            .ok_or("the load staged no engine lanes")?;
        let mut tagged = Vec::with_capacity(rows.len());
        for &(idx, drafts) in rows {
            let live = self.lives[idx].as_mut().expect("admitted");
            if live.window_stops == WindowStops::DeferToChatMl {
                lanes.ignore_window_eos(live.tag)?;
                live.window_stops = WindowStops::ChatMl;
            }
            tagged.push((live.tag, drafts));
        }
        let windows = lanes.step_windows(self.gpus, &tagged);
        let windows =
            drain_raon_partial_submission(self.route, windows, self.runner, self.gpus, "window")?;
        Ok(rows
            .iter()
            .zip(windows)
            .map(|(&(idx, _), window)| {
                if let Some(spec) = self.live(idx).lane_spec.as_mut() {
                    if !window.ar {
                        spec.tally.windows += 1;
                        spec.tally.accepted += window.accepted;
                    } else {
                        spec.tally.ar_steps += 1;
                    }
                }
                window.committed
            })
            .collect())
    }

    fn trim_window(&mut self, idx: usize, kept: usize) -> Result<(), String> {
        let live = self.live(idx);
        // Native MTP cannot trim its head and trunk together. Keep the cancel
        // mark until the terminal settles, but never publish the extra rows.
        if live.window_stops == WindowStops::ChatMl {
            live.invalidated = true;
            return Ok(());
        }
        let tag = live.tag;
        self.trim_lane(tag, kept)
    }

    fn commit_prompt(&mut self, idx: usize) {
        let live = self.lives[idx].as_mut().expect("admitted");
        let BatchLane::Running(lane) = &mut self.sched.lanes[idx] else {
            return;
        };
        let prompt_len = live.prompt.len();
        lane.seq_pos = prompt_len;
        lane.conversation_tokens.extend_from_slice(&live.prompt);
        let _scope = BatchAttemptScope::enter_for_generation(
            &live.key.id,
            live.key.attempt_id,
            live.admission,
        );
        let QwenBatchLane {
            key,
            conversation_tokens,
            seq_pos,
            ..
        } = lane;
        live.wire.prompt_committed(&mut Host {
            id: &key.id,
            out: self.stdout,
            conversation: conversation_tokens,
            seq_pos,
            tokenizer: self.tokenizer,
            prompt: &live.prompt,
            t0: live.t0,
        });
    }

    fn emit(&mut self, idx: usize, token: u32) -> Result<(Verdict, Vec<u32>), String> {
        let BatchLane::Running(lane) = &mut self.sched.lanes[idx] else {
            return Err("an emitting request's lane is not running".into());
        };
        let live = self.lives[idx]
            .as_mut()
            .ok_or("emit of a missing request")?;
        let _scope = BatchAttemptScope::enter_for_generation(
            &live.key.id,
            live.key.attempt_id,
            live.admission,
        );
        let QwenBatchLane {
            key,
            conversation_tokens,
            streamed_tokens,
            seq_pos,
            ..
        } = lane;
        let mut host = Host {
            id: &key.id,
            out: self.stdout,
            conversation: conversation_tokens,
            seq_pos,
            tokenizer: self.tokenizer,
            prompt: &live.prompt,
            t0: live.t0,
        };
        live.wire.emit(&mut host, streamed_tokens, token)
    }

    fn history(&self, idx: usize) -> &[u32] {
        match &self.sched.lanes[idx] {
            BatchLane::Running(lane) => &lane.conversation_tokens,
            _ => &[],
        }
    }

    fn aborted(&self, idx: usize) -> bool {
        self.lives[idx].as_ref().is_some_and(|live| {
            batch_check_abort(&live.key.id, live.key.attempt_id, live.admission)
        })
    }

    fn window_cap(&self, idx: usize) -> Option<usize> {
        self.lives[idx]
            .as_ref()
            .and_then(|live| live.wire.window_cap())
    }

    type Draft<'b>
        = DraftForwards<'b>
    where
        Self: 'b;

    /// The resident speculative request's forwards on the one device.
    fn draft(&mut self, idx: usize) -> Result<DraftForwards<'_>, String> {
        let live = self.lives[idx]
            .as_mut()
            .ok_or("draft of a missing request")?;
        let target = if self.route == GenerationRoute::InklingAr {
            super::spec::SpecTargetAccess::WithModel(self.state)
        } else {
            super::spec::SpecTargetAccess::Borrowed(
                self.state
                    .spec_target()
                    .ok_or("the model is no speculative target")?,
            )
        };
        Ok(DraftForwards {
            gpu: &mut self.gpus.devices[0],
            target,
            id: &live.key.id,
            prompt: &live.prompt,
            route: live.spec_route,
            resume_from: None,
            budget: live.budget,
            temperature: live.sampler.temperature,
            prompt_done: &mut live.prompt_done,
            batch_admission: Some((&live.key, live.admission)),
        })
    }
}

fn finish_raon_submission<T, G>(
    route: GenerationRoute,
    result: Result<T, String>,
    gpus: &mut G,
    drain: impl FnOnce(&mut G) -> Result<(), String>,
    quarantine: impl FnOnce(&mut G, String),
) -> Result<T, String> {
    result.inspect_err(|_| {
        if matches!(route, GenerationRoute::RaonAr | GenerationRoute::RaonSpec) {
            if let Err(error) = drain(gpus) {
                quarantine(gpus, error);
            }
        }
    })
}

#[cfg(test)]
thread_local! {
    static LANE_SYNC_PROBE: std::cell::Cell<Option<Result<(), String>>> = const { std::cell::Cell::new(None) };
}

fn drain_raon_partial_submission<T>(
    route: GenerationRoute,
    result: Result<T, String>,
    runner: &mut MeshRunner,
    gpus: &mut Gpus,
    operation: &str,
) -> Result<T, String> {
    finish_raon_submission(
        route,
        result,
        gpus,
        |gpus| {
            // A resident prompt may still own the mesh. Draining its edges
            // would erase the peer's epoch and output owner.
            gpus.devices[0]
                .hip
                .device_synchronize()
                .map_err(|error| format!("{error:?}"))?;
            #[cfg(test)]
            if let Some(result) = LANE_SYNC_PROBE.take() {
                return result;
            }
            Ok(())
        },
        |gpus, error| {
            let reason = format!("Raon {operation} drain: {error}");
            gpus.devices[0].quarantine_retained_replay_owners(&reason);
            runner.quarantine(gpus, reason);
        },
    )
}

#[test]
fn raon_partial_drain_precedes_reuse_and_quarantines_only_on_sync_failure() {
    use GenerationRoute::*;
    for (route, result, sync_failed, expected) in [
        (RaonAr, Ok(()), false, vec![]),
        (RaonAr, Err("submit"), false, vec!["drain"]),
        (RaonSpec, Err("trim"), true, vec!["drain", "quarantine"]),
        (Qwen4Spec, Err("submit"), true, vec![]),
    ] {
        let mut events = Vec::new();
        let result = result.map_err(String::from);
        let actual = finish_raon_submission(
            route,
            result.clone(),
            &mut events,
            |events| {
                events.push("drain");
                if sync_failed {
                    Err("sync".into())
                } else {
                    Ok(())
                }
            },
            |events, error| {
                assert_eq!(error, "sync");
                events.push("quarantine");
            },
        );
        assert_eq!(actual, result);
        assert_eq!(events, expected);
    }
}

fn supports_mixed_for_state(
    route: GenerationRoute,
    state: &mut dyn ArchModel,
    mixed_disabled: bool,
) -> bool {
    if mixed_disabled || route == GenerationRoute::Deepseek4Ar {
        return false;
    }
    state.mesh_family().is_some_and(|family| {
        family.supports_mixed_prefill_lanes()
            && family
                .mesh_lanes()
                .is_some_and(|lanes| lanes.admits_mixed())
    })
}

fn mixed_prefill_enabled(value: Option<&str>) -> bool {
    value == Some("1")
}

fn record_prefill(tick: &mut Option<(usize, Instant)>, rows: usize, start: Instant) {
    tick.get_or_insert((0, start)).0 += rows;
}

fn prompt_bounds(state: &mut dyn ArchModel, operator_cap: usize) -> (usize, usize) {
    state
        .mesh_family()
        .and_then(|family| family.dynamic_prompt_chunk_bounds())
        .unwrap_or((1, operator_cap))
}

#[allow(clippy::too_many_arguments)]
fn prompt_row_budget_for_state(
    route: GenerationRoute,
    state: &mut dyn ArchModel,
    sched: &mut ContinuousBatchScheduler,
    max_batch_tokens: usize,
    mixed_disabled: bool,
    active_lanes: usize,
    queued_prompts: usize,
    target_itl_ms: u64,
    exact: hipfire_config::LaneRowExact,
) -> usize {
    // A changed prefill cut can change the singleton's tokens even if lane decode is exact.
    if exact != hipfire_config::LaneRowExact::Off || target_itl_ms == 0 {
        return max_batch_tokens;
    }
    let (grid_step, max_chunk) = prompt_bounds(state, max_batch_tokens);
    let mixed = supports_mixed_for_state(route, state, mixed_disabled);
    sched
        .prompt_budget
        .choose(hipfire_engine::budget::BudgetQuery {
            active_lanes,
            queued_prompts,
            mixed,
            target_itl_ms,
            operator_cap: max_batch_tokens,
            grid_step,
            max_chunk,
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::spec::tests::ReuseModel;
    use crate::engine::spec::NoDrafter;

    fn plan_no_lanes(
        model: &mut ReuseModel,
        records: &mut Vec<LaneRecord>,
        prompt: &[u32],
        media: Option<&hipfire_runtime::vision::MediaIdentity>,
        drafter: &mut NoDrafter,
    ) -> (usize, Option<usize>) {
        plan_resident_reuse(
            model,
            records,
            prompt,
            media,
            Some(drafter),
            |_, _, _, _| unreachable!("ReuseModel stages no engine lanes"),
        )
        .unwrap()
    }

    fn media_identity(bytes: &[u8]) -> hipfire_runtime::vision::MediaIdentity {
        use hipfire_runtime::vision::{ImageFingerprint, MediaIdentity, MediaSlot};
        MediaIdentity::new(vec![MediaSlot {
            fingerprint: ImageFingerprint::from_bytes(bytes),
            slot_start: 1,
            len: 1,
        }])
    }

    #[test]
    fn reuse_planning_preserves_resident_resume_and_filters_parked_media() {
        let prompt = [1, 2, 3, 4, 5];
        let mut drafter = NoDrafter;

        let mut model = ReuseModel::new(Some((5, Some(2))), 8);
        assert_eq!(
            plan_no_lanes(&mut model, &mut Vec::new(), &prompt, None, &mut drafter),
            (5, Some(2))
        );

        let mut model = ReuseModel::new(Some((5, Some(2))), 8);
        let mut records = vec![LaneRecord {
            tag: 1,
            tokens: prompt[..3].to_vec(),
            required: 3,
            prompt_len: 3,
            media: hipfire_runtime::vision::MediaIdentity::empty(),
        }];
        assert_eq!(
            plan_no_lanes(&mut model, &mut records, &prompt, None, &mut drafter),
            (5, Some(2))
        );
        assert_eq!(records.len(), 1, "shorter record stays parked");

        let request_media = media_identity(b"request");
        let parked_media = media_identity(b"parked");
        let mut model = ReuseModel::new(None, 2);
        let mut records = vec![LaneRecord {
            tag: 2,
            tokens: prompt[..3].to_vec(),
            required: 3,
            prompt_len: 3,
            media: parked_media,
        }];
        assert_eq!(
            plan_no_lanes(
                &mut model,
                &mut records,
                &prompt,
                Some(&request_media),
                &mut drafter
            ),
            (2, None)
        );
        assert_eq!(records.len(), 1, "swapped media record stays parked");
        let mut model = ReuseModel::new(None, 2);
        let mut records = vec![LaneRecord {
            tag: 3,
            tokens: prompt[..3].to_vec(),
            required: 3,
            prompt_len: 3,
            media: request_media.clone(),
        }];
        assert_eq!(
            plan_no_lanes(
                &mut model,
                &mut records,
                &prompt,
                Some(&request_media),
                &mut drafter
            ),
            (2, None)
        );
        assert!(records.is_empty(), "matching media record should continue");
    }

    #[test]
    fn reuse_preview_passes_media_to_the_speculative_session_plan() {
        let prompt = [1, 2, 3, 4, 5];
        let media = media_identity(b"preview");
        let model = ReuseModel::new(Some((2, Some(1))), 7);
        let drafter = NoDrafter;

        assert_eq!(
            peek_reuse_media(&model, &[], &prompt, Some(&media), Some(&drafter)),
            7
        );
        assert_eq!(model.spec_plan_calls.get(), 0);
        assert_eq!(model.media_plan_calls.get(), 1);
        assert_eq!(*model.planned_media.borrow(), Some(media));
    }

    #[test]
    fn only_a_lone_joinable_ar_prompt_takes_the_peer() {
        for (active, prefers, ar, limit, cold, expected) in [
            (1, true, true, 8, true, true),
            (2, true, true, 8, true, false),
            (1, false, true, 8, true, false),
            (1, true, false, 8, true, false),
            (1, true, true, 0, true, false),
            (1, true, true, 7, true, false),
            (1, true, true, 8, false, false),
        ] {
            let (tx, rx) = std::sync::mpsc::channel();
            tx.send(DaemonMsg::Regular(
                serde_json::json!({"type":"generate","id":"peer"}),
            ))
            .unwrap();
            let mut inbox = DaemonInbox::new(rx);
            let received = wait_for_peer(&mut inbox, active, prefers, ar, limit, 8, || cold);
            assert_eq!(received.is_some(), expected);
            assert_eq!(inbox.try_recv().is_ok(), !expected);
        }
    }

    #[test]
    fn llama_followup_reuses_only_the_matching_part_of_the_answer() {
        let record = |route, repeated| {
            committed_record(
                route,
                1,
                2,
                repeated,
                vec![10, 11, 12, 198, 198],
                hipfire_runtime::vision::MediaIdentity::empty(),
            )
        };
        // The text renderer encodes the two generated newlines as one token.
        let followup = [10, 11, 12, 1116, 20, 21];
        let records = [record(GenerationRoute::LlamaAr, None)];
        assert_eq!(continued_record(&records, &followup), Some((0, 3)));
        // A family whose follow-up repeats only the first token of the turn's
        // prompt (MiniMax's generation header) reuses the common prefix.
        let records = [record(GenerationRoute::MiniMaxAr, Some(1))];
        assert_eq!(continued_record(&records, &[10, 11, 99, 20]), Some((0, 2)));
        assert_eq!(continued_record(&records, &[99, 11, 12, 20]), None);
        // A twin conversation whose prompt equals the turn's prompt (2 rows)
        // is no follow-up: it does not take the record.
        assert_eq!(continued_record(&records, &[10, 11]), None);
        let records = [record(GenerationRoute::LlamaAr, None)];
        assert_eq!(continued_record(&records, &[10, 99, 12]), None);
        assert_eq!(continued_record(&records, &[10, 11]), None);
        let records = [record(GenerationRoute::Qwen2Ar, None)];
        assert_eq!(continued_record(&records, &followup), None);
        assert_eq!(
            continued_record(&records, &[10, 11, 12, 198, 198, 20]),
            Some((0, 5))
        );
    }

    #[test]
    fn continued_record_media_isolates_swapped_images_and_text_turns() {
        use hipfire_runtime::vision::{ImageFingerprint, MediaIdentity, MediaSlot};
        let fp_a = ImageFingerprint::from_bytes(b"img-A");
        let fp_b = ImageFingerprint::from_bytes(b"img-B");
        let media_a = MediaIdentity::new(vec![MediaSlot {
            fingerprint: fp_a,
            slot_start: 2,
            len: 3,
        }]);
        let media_b = MediaIdentity::new(vec![MediaSlot {
            fingerprint: fp_b,
            slot_start: 2,
            len: 3,
        }]);
        let records = [LaneRecord {
            tag: 7,
            tokens: vec![220, 151666, 151665, 151665, 151665, 151667, 42, 43],
            required: 6,
            prompt_len: 7,
            media: media_a.clone(),
        }];
        let followup = [220, 151666, 151665, 151665, 151665, 151667, 99, 100];
        // Same image matches across the visual span.
        assert_eq!(
            continued_record_media(&records, &followup, Some(&media_a)),
            Some((0, 6))
        );
        // Same-size swapped image must not reuse the record.
        assert_eq!(
            continued_record_media(&records, &followup, Some(&media_b)),
            None
        );
        // Text-only turn after image turn must not reuse the record.
        assert_eq!(continued_record_media(&records, &followup, None), None);
    }

    #[test]
    fn speculative_reuse_matches_prefill_on_both_engine_paths() {
        use crate::qwen::plan_spec_session_tests::Model;
        use hipfire_runtime::spec_ngram::{ChainSpeculator, NgramDrafter};

        let prompt = vec![0; 11_000];
        let mut ngram = ChainSpeculator::new(NgramDrafter::new(2, 4), 4, 12_000, false);
        let check = |spec_reuse, drafter: &mut (dyn Speculator + 'static), expected| {
            let mut model = Model { spec_reuse };
            let peek = peek_reuse_media(&model, &[], &prompt, None, Some(drafter));
            let reuse = plan_resident_reuse(
                &mut model,
                &mut vec![],
                &prompt,
                None,
                Some(drafter),
                |_, _, _, _| panic!("unexpected unpark"),
            )
            .unwrap();
            let plan =
                Plan::new(drafter, &model, reuse, &Default::default(), 0.0, None, None).unwrap();
            assert_eq!((plan.route, plan.reused), expected);
            assert_eq!(peek, plan.reused);
            assert_eq!(Plan::reuse(&model, drafter, &prompt), plan.reused);
        };
        // Gemma 4's own prefill can restore only the Mtp point, not the longer Ar hit.
        check(false, &mut ngram, (None, 4096));
        check(true, &mut ngram, (Some(SessionRoute::Ar), 10_000));
        check(true, &mut super::super::spec::NoDrafter, (None, 0));
    }

    #[test]
    fn peek_reuse_media_matches_resident_record_and_spec_paths() {
        use hipfire_runtime::llama::KvCache;
        use hipfire_runtime::vision::{ImageFingerprint, MediaIdentity, MediaSlot};
        use rdna_compute::Gpu;

        struct StubMediaModel {
            resident_media: MediaIdentity,
            resident_len: usize,
        }

        impl ArchModel for StubMediaModel {
            fn dim(&self) -> usize {
                16
            }
            fn n_layers(&self) -> usize {
                1
            }
            fn vocab_size(&self) -> usize {
                32
            }
            fn arch_key(&self) -> &'static str {
                "stub_media"
            }
            fn kv_cache_mut(&mut self) -> Option<&mut KvCache> {
                None
            }
            fn free_gpu(self: Box<Self>, _gpu: &mut Gpu) {}
            fn spec_session_reuse(&self) -> bool {
                true
            }
            fn spec_reuse_plan(
                &self,
                _prompt: &[u32],
                _drafter: &dyn Speculator,
            ) -> Option<(usize, Option<usize>)> {
                Some((5, Some(2)))
            }
            fn session_plan_media_capped(
                &self,
                _prompt: &[u32],
                _route: SessionRoute,
                media: Option<&MediaIdentity>,
                cap: usize,
            ) -> usize {
                let empty = MediaIdentity::empty();
                let incoming = media.unwrap_or(&empty);
                if self.resident_media.is_empty() != incoming.is_empty() {
                    return 0;
                }
                let n = self.resident_len.min(cap);
                if n > 0
                    && self.resident_media.prefix_matches(incoming, n)
                    && (incoming.is_empty() || incoming.has_covered_slot(n))
                {
                    n
                } else {
                    0
                }
            }
        }

        let fp_a = ImageFingerprint::from_bytes(b"img-A");
        let fp_b = ImageFingerprint::from_bytes(b"img-B");
        let media_a = MediaIdentity::new(vec![MediaSlot {
            fingerprint: fp_a,
            slot_start: 2,
            len: 3,
        }]);
        let media_b = MediaIdentity::new(vec![MediaSlot {
            fingerprint: fp_b,
            slot_start: 2,
            len: 3,
        }]);
        let prompt = [220, 151666, 151665, 151665, 151665, 151667, 99, 100];
        let model = StubMediaModel {
            resident_media: media_a.clone(),
            resident_len: 6,
        };

        // Resident AR hit returns the resident length (kills L11).
        assert_eq!(
            peek_reuse_media(&model, &[], &prompt, Some(&media_a), None),
            6
        );
        // Swapped image and text-only turn return 0.
        assert_eq!(
            peek_reuse_media(&model, &[], &prompt, Some(&media_b), None),
            0
        );
        assert_eq!(peek_reuse_media(&model, &[], &prompt, None, None), 0);

        // Speculative path (`drafter = Some`) delegates through Plan::reuse_media.
        let mut drafter = super::super::spec::NoDrafter;
        assert_eq!(
            peek_reuse_media(&model, &[], &prompt, Some(&media_a), Some(&drafter)),
            6
        );
        assert_eq!(
            peek_reuse_media(&model, &[], &prompt, Some(&media_b), Some(&drafter)),
            0
        );

        // Longer matching parked record wins over shorter resident prefix.
        let model_short = StubMediaModel {
            resident_media: media_a.clone(),
            resident_len: 5,
        };
        let records = [LaneRecord {
            tag: 9,
            tokens: vec![220, 151666, 151665, 151665, 151665, 151667, 99, 43],
            required: 6,
            prompt_len: 7,
            media: media_a.clone(),
        }];
        assert_eq!(
            peek_reuse_media(&model_short, &records, &prompt, Some(&media_a), None),
            7
        );
        // Longer resident prefix beats shorter parked record.
        let model_long = StubMediaModel {
            resident_media: media_a.clone(),
            resident_len: 8,
        };
        assert_eq!(
            peek_reuse_media(&model_long, &records, &prompt, Some(&media_a), None),
            8
        );

        // Text has a separate rewind point. Image prompts must use the
        // media-aware session instead, even with speculative reuse enabled.
        let mut model = model;
        let mut plan = |records: &mut Vec<LaneRecord>, media| {
            plan_resident_reuse(
                &mut model,
                records,
                &prompt,
                media,
                Some(&mut drafter),
                |_, _, _, _| panic!("unexpected unpark"),
            )
            .unwrap()
        };
        assert_eq!(plan(&mut vec![], None), (5, Some(2)));
        assert_eq!(plan(&mut vec![], Some(&media_a)), (6, None));
        let mut records = Vec::from(records);
        assert_eq!(plan(&mut records, Some(&media_b)), (0, None));
        assert_eq!(records.len(), 1);
        records[0].media = MediaIdentity::empty();
        assert_eq!(plan(&mut records, Some(&media_b)), (0, None));
        assert_eq!(records.len(), 1);
    }

    /// HIPF-1404 S1: handoffs of two assignment passes reach the singleton
    /// first handed off first, ahead of the inbox; while one is pending the
    /// driver takes no arrival behind it.
    #[test]
    fn singleton_handoffs_keep_their_order_across_passes() {
        let tag = |msg: &DaemonMsg| match msg {
            DaemonMsg::ParseError(tag) => tag.clone(),
            _ => "generate".into(),
        };
        let (tx, rx) = std::sync::mpsc::channel();
        let arrival = serde_json::json!({"type": "generate", "id": "later", "attempt_id": 1});
        tx.send(DaemonMsg::Regular(arrival)).unwrap();
        let mut inbox = DaemonInbox::new(rx);
        let tokenizer =
            Tokenizer::from_hf_json(r#"{"model":{"type":"BPE","vocab":{"x":0},"merges":[]}}"#)
                .unwrap();
        let mut model =
            LoadedModel::skeleton(0, tokenizer, 2, 2, String::new(), Some("x".into()), None);
        let mut sched = ContinuousBatchScheduler::new(2, 128);
        let mut driver = qwen_driver();
        let mut out = std::io::stdout();
        // Pass 1 handed A off; pass 2 (a slot freed) hands B off.
        driver.handoffs.push(DaemonMsg::ParseError("A".into()));
        driver.handoffs.push(DaemonMsg::ParseError("B".into()));
        assert!(!driver
            .arrivals(&mut sched, &mut model, &mut out, &mut inbox, None)
            .unwrap());
        assert!(
            sched.inbox.is_empty(),
            "an arrival was drained behind a handoff"
        );
        assert_eq!(
            driver.handoffs.len(),
            2,
            "handoffs publish when the batch drains"
        );
        publish_handoffs(&mut inbox, &mut driver.handoffs);
        let order: Vec<String> = std::iter::from_fn(|| inbox.try_recv().ok())
            .map(|msg| tag(&msg))
            .collect();
        assert_eq!(order, ["A", "B", "generate"]);
    }

    /// HIPF-1484 S1: each lane route samples as its singleton does: Maple
    /// greedy, Glimmer without penalties or min_p (zero top-k is none), every
    /// other route (DeepSeek4 included) with the request's full sampling.
    #[test]
    fn lane_sampler_follows_the_singleton_route() {
        let s = BatchSampling {
            temp: 0.7,
            top_p: 0.9,
            top_k: Some(0),
            min_p: Some(0.05),
            repeat_penalty: 1.3,
            presence_penalty: 0.4,
            frequency_penalty: 0.2,
            repeat_window: 64,
        };
        let view = |c: SamplerConfig| {
            (
                c.temperature,
                c.top_p,
                c.top_k,
                c.min_p,
                c.repeat_penalty,
                c.repeat_window,
                c.presence_penalty,
                c.frequency_penalty,
            )
        };
        assert_eq!(
            view(lane_sampler(GenerationRoute::MapleAr, &s)),
            (0.0, 1.0, None, None, 1.0, 0, 0.0, 0.0)
        );
        assert_eq!(
            view(lane_sampler(GenerationRoute::GlimmerAr, &s)),
            (0.7, 0.9, None, None, 1.0, 0, 0.0, 0.0)
        );
        let full = (0.7, 0.9, Some(0), Some(0.05), 1.3, 64, 0.4, 0.2);
        for route in [
            GenerationRoute::Deepseek4Ar,
            GenerationRoute::Qwen4Ar,
            GenerationRoute::Gemma4Ar,
            GenerationRoute::LlamaAr,
            GenerationRoute::RaonAr,
            GenerationRoute::RaonSpec,
        ] {
            assert_eq!(view(lane_sampler(route, &s)), full, "{route:?}");
        }
    }

    /// HIPF-1456 S2: while a handoff waits, the driver drains no arrival: an
    /// arrival the drain would consume (an invalid line) stays in the inbox,
    /// behind the handoff.
    #[test]
    fn drain_gate_keeps_arrivals_behind_a_pending_handoff() {
        let (tx, rx) = std::sync::mpsc::channel();
        tx.send(DaemonMsg::ParseError("later".into())).unwrap();
        let mut inbox = DaemonInbox::new(rx);
        let tokenizer =
            Tokenizer::from_hf_json(r#"{"model":{"type":"BPE","vocab":{"x":0},"merges":[]}}"#)
                .unwrap();
        let mut model =
            LoadedModel::skeleton(0, tokenizer, 2, 2, String::new(), Some("x".into()), None);
        let mut sched = ContinuousBatchScheduler::new(2, 128);
        let mut driver = qwen_driver();
        let mut out = std::io::stdout();
        let tags = |inbox: &mut DaemonInbox| -> Vec<String> {
            std::iter::from_fn(|| inbox.try_recv().ok())
                .map(|msg| match msg {
                    DaemonMsg::ParseError(tag) => tag,
                    _ => "other".into(),
                })
                .collect()
        };
        driver.handoffs.push(DaemonMsg::ParseError("A".into()));
        driver
            .arrivals(&mut sched, &mut model, &mut out, &mut inbox, None)
            .unwrap();
        publish_handoffs(&mut inbox, &mut driver.handoffs);
        assert_eq!(tags(&mut inbox), ["A", "later"]);
        // Without a pending handoff the drain consumes it (the gate is not inverted).
        tx.send(DaemonMsg::ParseError("later".into())).unwrap();
        driver
            .arrivals(&mut sched, &mut model, &mut out, &mut inbox, None)
            .unwrap();
        assert!(tags(&mut inbox).is_empty());
    }

    /// HIPF-1377 B1 / HIPF-1385: a Glimmer prompt (as rendered at
    /// assignment, with its replay) that stays on a lane gets its whole
    /// budget, fit or not (legacy admits it); one that may reach the last
    /// rows goes to the singleton instead of a `context_length` or a cut.
    #[test]
    fn glimmer_lanes_keep_only_requests_they_serve_whole() {
        let cap = 4096;
        let margin = crate::common::FIT_MAX_TOKENS_MARGIN;
        for prompt in [1, 53, 77, 163, 2000, 4000] {
            for max_tokens in 1..=cap {
                if glimmer_near_cap(prompt, max_tokens, cap) {
                    continue;
                }
                for fit in [false, true] {
                    assert_eq!(
                        admit_lane_budget(
                            GenerationRoute::GlimmerAr,
                            fit,
                            prompt,
                            max_tokens,
                            cap,
                            cap
                        ),
                        Ok(max_tokens),
                        "prompt {prompt} max_tokens {max_tokens} fit {fit}"
                    );
                }
            }
            // The threshold itself (not the render it is given: the GPU replay
            // receipt covers the call site): lanes keep everything below it.
            let last_lane = cap - prompt - margin - 1;
            assert!(!glimmer_near_cap(prompt, last_lane, cap), "prompt {prompt}");
            assert!(
                glimmer_near_cap(prompt, last_lane + 1, cap),
                "prompt {prompt}"
            );
            // The legacy boundary never stays on the lanes.
            assert!(glimmer_near_cap(prompt, cap - prompt, cap));
        }
        // Threshold at the HIPF-1385 repro lengths (replayed 163 rows, bare 82).
        assert!(!glimmer_near_cap(82, 3949, cap));
        assert!(glimmer_near_cap(163, 3949, cap));
        assert!(glimmer_near_cap(77, usize::MAX, cap));
    }

    #[test]
    fn chatml_window_counts_early_eos_and_stop_but_not_the_suffix() {
        let tok = Tokenizer::from_hf_json(
            r#"{"model":{"type":"BPE","vocab":{"x":0,"STOP":1,"e":2},"merges":[]}}"#,
        )
        .unwrap();
        let spec = ChatMl {
            started_in_think: false,
            tools: false,
            stop: &["STOP".into()],
            min_tokens: 2,
            max_think_tokens: 0,
            eos: &[2],
            skip_eos_commit: false,
        };
        for (end, verdict, generated) in [(2, Verdict::Eos, 2), (1, Verdict::Stop, 3)] {
            let mut run = RequestRun::new(1, 0, 8, SamplerConfig::default(), 1);
            let mut stream = ChatMlStream::new(&spec, "min-window");
            let mut streamed = Vec::new();
            let mut host = Host {
                id: "min-window",
                out: &mut std::io::stdout(),
                conversation: &mut vec![0],
                seq_pos: &mut 1,
                tokenizer: &tok,
                prompt: &[0],
                t0: Instant::now(),
            };
            for token in [2, 1, end, 0] {
                let (actual, close) = stream.emit(&spec, &mut host, &mut streamed, token).unwrap();
                assert!(close.is_empty());
                if !run.apply_window_token(token, actual) {
                    assert_eq!(actual, verdict);
                    break;
                }
            }
            assert_eq!(streamed, [2, 1, end]);
            assert_eq!(*host.conversation, [0, 2, 1, end]);
            assert_eq!(run.generated(), generated);
        }
    }

    #[test]
    fn only_greedy_native_qwen4_mtp_defers_eos_to_chatml() {
        use GenerationRoute::{Qwen4Spec, QwenDflash};
        use WindowStops::{DeferToChatMl, Lane, Resident};
        for (route, name, greedy, min, think, expected) in [
            (Qwen4Spec, "mtp", true, 1, 0, DeferToChatMl),
            (Qwen4Spec, "mtp", true, 0, 0, Lane),
            (Qwen4Spec, "mtp", true, 1, 1, Resident),
            (Qwen4Spec, "mtp", true, 0, 1, Resident),
            (Qwen4Spec, "mtp", false, 1, 0, Resident),
            (Qwen4Spec, "dflash2", true, 1, 0, Resident),
            (Qwen4Spec, "ngram", true, 1, 0, Resident),
            (QwenDflash, "mtp", true, 1, 0, Resident),
        ] {
            let stops = WindowStops::chatml(route, name, greedy, min, think);
            assert_eq!(stops, expected);
            let resident = stops == Resident;
            assert_eq!(spec_joins(true, greedy, false, stops, false, 0), !resident);
            let fit = LaneFit {
                spec: true,
                windows: true,
                drafter_takes: true,
                sampled: !greedy,
                sampled_windows: true,
                stops,
                ..LaneFit::default()
            };
            assert_eq!(fit.declined().is_some(), resident);
        }
    }

    /// HIPF-1034 S1: every rule of [`spec_joins`] alone refuses a joint
    /// window lane; the drafter-home rule guards the resident `HeadLag` rows.
    #[test]
    fn a_speculative_prompt_joins_only_when_every_rule_holds() {
        use WindowStops::{Lane, Resident};
        let join = |(home, greedy, penalties, stops, record, reused)| {
            spec_joins(home, greedy, penalties, stops, record, reused)
        };
        assert!(join((true, true, false, Lane, false, 0)));
        for (case, broken) in [
            ("drafter out", (false, true, false, Lane, false, 0)),
            ("sampled", (true, false, false, Lane, false, 0)),
            ("penalties", (true, true, true, Lane, false, 0)),
            ("forced tokens", (true, true, false, Resident, false, 0)),
            ("lane record", (true, true, false, Lane, true, 0)),
            ("session reuse", (true, true, false, Lane, false, 1)),
        ] {
            assert!(!join(broken), "{case}");
        }
    }

    /// HIPF-1597: each rule alone keeps a speculative request resident; an
    /// n-gram request the lane drafter declines or a CACTUS request (HIPF-1724)
    /// never reaches its park (where it would fail the request).
    #[test]
    fn a_speculative_request_parks_only_when_every_rule_holds() {
        let parks = LaneFit {
            windows: true,
            drafter_takes: true,
            spec: true,
            ..LaneFit::default()
        };
        assert_eq!(parks.declined(), None);
        let sampled = LaneFit {
            sampled: true,
            ..parks
        };
        assert_eq!(
            LaneFit {
                sampled_windows: true,
                ..sampled
            }
            .declined(),
            None
        );
        assert_eq!(
            LaneFit {
                sampled_windows: true,
                seeded_sampled_windows: true,
                seeded: true,
                ..sampled
            }
            .declined(),
            None
        );
        for (case, fit) in [
            (
                "no windows",
                LaneFit {
                    windows: false,
                    ..parks
                },
            ),
            ("sampled", sampled),
            (
                "seeded sampled without seeded windows",
                LaneFit {
                    sampled_windows: true,
                    seeded_sampled_windows: false,
                    seeded: true,
                    ..sampled
                },
            ),
            (
                "cactus on sampled windows",
                LaneFit {
                    sampled_windows: true,
                    cactus: true,
                    ..sampled
                },
            ),
            (
                "penalties",
                LaneFit {
                    penalties: true,
                    ..parks
                },
            ),
            (
                "forced tokens",
                LaneFit {
                    stops: WindowStops::Resident,
                    ..parks
                },
            ),
            (
                "drafter declines",
                LaneFit {
                    drafter_takes: false,
                    ..parks
                },
            ),
        ] {
            assert!(fit.declined().is_some(), "{case}");
        }
        let ar = LaneFit::default();
        assert!(ar.declined().is_some());
        assert_eq!(
            LaneFit {
                ar_lanes: true,
                ..ar
            }
            .declined(),
            None
        );
    }

    /// Window lanes whose hooks never run; `$extra` holds their overrides.
    macro_rules! window_lanes {
        ($name:ident { $($extra:tt)* }) => {
            window_lanes!($name, 2, { $($extra)* });
        };
        ($name:ident, $free:literal, { $($extra:tt)* }) => {
            impl MeshLanes for $name {
                $($extra)*
                fn windows(&self) -> bool {
                    true
                }
                fn lane_capacity(&self) -> usize {
                    2
                }
                fn free_lanes(&self) -> usize {
                    $free
                }
                fn lane_rows(&self) -> usize {
                    2
                }
                fn park(
                    &mut self,
                    _: &mut Gpus,
                    _: u64,
                    _: &[u32],
                    _: &[u32],
                    _: u32,
                    _: usize,
                ) -> Result<(), LaneTransferError> {
                    unreachable!()
                }
                fn unpark(
                    &mut self,
                    _: &mut Gpus,
                    _: u64,
                    _: &[u32],
                    _: Option<&mut dyn Speculator>,
                ) -> Result<(), LaneTransferError> {
                    unreachable!()
                }
                fn step_lanes(
                    &mut self,
                    _: &mut Gpus,
                    _: &[(u64, u32, LanePick)],
                ) -> Result<Vec<DecodeOut>, String> {
                    unreachable!()
                }
                fn free_lane(&mut self, _: u64) {}
            }
        };
    }

    /// Keeps the default `MeshLanes::windows_take`.
    struct TakingLanes;
    window_lanes!(TakingLanes {});

    #[test]
    fn cancelled_prompt_keeps_rewinds_and_complete_tiles_only() {
        let tokens = [0; 8192];
        let keep = |mark, grid, n| cancelled_keep(&CancelLanes(mark, grid), &tokens[..n]);
        assert_eq!(cancelled_keep(&TakingLanes, &tokens[..542]), Some(542));
        for ran in [8, 10, 380, 542, 1855, 3000, 4095, 4097] {
            assert_eq!(keep(None, Some(16), ran), None, "partial tile at {ran}");
        }
        for ran in [16, 544, 4096, 8192] {
            assert_eq!(keep(None, Some(16), ran), Some(ran));
        }
        assert_eq!(keep(None, Some(512), 544), None);
        assert_eq!(keep(None, Some(512), 1024), Some(1024));
        assert_eq!(keep(None, None, 4096), None);
        assert_eq!(keep(Some(51), Some(16), 4096), Some(51));
        assert_eq!(keep(Some(51), None, 542), Some(51));
    }

    struct CancelLanes(Option<usize>, Option<usize>);
    window_lanes!(CancelLanes {
        fn mark_for(&self, _: &[u32]) -> Option<usize> {
            self.0
        }
        fn cancelled_prompt_grid(&self) -> Option<usize> {
            self.1
        }
    });

    /// Its cancelled requests' lanes rewind to `.0`.
    struct RewindLanes(Option<usize>);
    window_lanes!(RewindLanes {
        fn rewind_point(&self, _: u64) -> Option<usize> {
            self.0
        }
    });

    /// One image row at each slot of `slots`.
    fn image_rows(slots: &[usize]) -> MediaIdentity {
        use hipfire_runtime::vision::{ImageFingerprint, MediaSlot};
        MediaIdentity::new(
            slots
                .iter()
                .map(|&slot_start| MediaSlot {
                    fingerprint: ImageFingerprint::from_bytes(&[slot_start as u8]),
                    slot_start,
                    len: 1,
                })
                .collect(),
        )
    }

    // HIPF-2139 item 2: a cancelled lane keeps only the images of its rows.
    #[test]
    fn cancelled_lane_record_keeps_the_images_of_its_rows() {
        let prompt = [1, 2, 3, 4, 5, 6];
        let media = image_rows(&[1, 4]);
        let mut records = Vec::new();
        cancel_lane(&mut RewindLanes(Some(3)), &mut records, 7, &prompt, &media);
        let [record] = &records[..] else {
            panic!("one record, not {}", records.len());
        };
        assert_eq!((record.tag, record.required), (7, 3));
        assert_eq!(record.tokens, [1, 2, 3]);
        assert_eq!(record.media, image_rows(&[1]));
        // `park_cancelled` keeps the attested prefix it ran.
        let record = cancelled_record(8, &prompt[..4], &media);
        assert_eq!((record.required, record.prompt_len), (4, 0));
        assert_eq!(record.media, image_rows(&[1]));
        for rewind in [None, Some(6)] {
            let mut records = Vec::new();
            cancel_lane(&mut RewindLanes(rewind), &mut records, 7, &prompt, &media);
            assert!(records.is_empty(), "{rewind:?}");
        }
    }

    /// The planner's device steps; each unpark fails: refused (the record
    /// stays where it was) or transferred (state left unattested).
    struct UnparkGpus {
        refuse: bool,
        unparks: usize,
    }

    impl ReuseGpus for UnparkGpus {
        fn lead(&mut self) -> &mut rdna_compute::Gpu {
            unreachable!("no CPU test frees device embeddings")
        }
        fn resume_eager(&mut self) -> Result<(), LaneTransferError> {
            Ok(())
        }
        fn unpark(
            &mut self,
            _: &mut dyn MeshLanes,
            _: u64,
            _: &[u32],
            _: Option<&mut dyn Speculator>,
        ) -> Result<(), LaneTransferError> {
            self.unparks += 1;
            Err(match self.refuse {
                true => LaneTransferError::Refused("no free lane".into()),
                false => LaneTransferError::Transferred("unpark".into()),
            })
        }
    }

    struct PlannedImage {
        result: Result<usize, String>,
        /// The reuse length of each encode.
        encodes: Vec<usize>,
        media_end: Option<End>,
        transfer_failed: Option<String>,
        unparks: usize,
        records: usize,
    }

    /// Plan `[1, 2, 3, 4]` (an image row at slot 2) on a resident state that
    /// reuses 2 rows, beside a record of the image turn that continues 3 rows;
    /// the encodes return `preps` in order.
    fn plan_image(refuse: bool, preps: Vec<MediaPrep>) -> PlannedImage {
        use crate::engine::spec::tests::UnparkFailsLanes;
        let media = image_rows(&[2]);
        let mut model = ReuseModel::new(None, 2);
        model.lanes = Some(UnparkFailsLanes);
        let mut records = vec![LaneRecord {
            tag: 9,
            required: 3,
            tokens: vec![1, 2, 3],
            prompt_len: 2,
            media: media.clone(),
        }];
        let mut gpus = UnparkGpus { refuse, unparks: 0 };
        let (mut media_end, mut transfer_failed) = (None, None);
        let mut preps = preps.into_iter();
        let mut encodes = Vec::new();
        let result = plan_media(
            &mut model,
            &mut records,
            &mut gpus,
            &[1, 2, 3, 4],
            &media,
            &mut media_end,
            &mut transfer_failed,
            |_, _, reused| {
                encodes.push(reused);
                preps.next().expect("an encode per prep")
            },
        );
        PlannedImage {
            result: result.map(|(reused, prepared)| {
                assert_eq!(prepared.identity, media);
                reused
            }),
            encodes,
            media_end,
            transfer_failed,
            unparks: gpus.unparks,
            records: records.len(),
        }
    }

    /// A ready encode of the image prompt.
    fn ready() -> MediaPrep {
        MediaPrep::Ready(Box::new(PrefillMedia {
            plan: hipfire_runtime::vision::EmbedSplicePlan::new(Vec::new(), 0, 4, None).unwrap(),
            visual_embeds: None,
            identity: image_rows(&[2]),
        }))
    }

    // HIPF-2139 item 2: the estimate takes the record's 3 rows; a refused move
    // leaves the resident 2, so the images encode again at 2.
    #[test]
    fn refused_record_move_encodes_again_at_the_new_reuse() {
        let planned = plan_image(true, vec![ready(), ready()]);
        assert_eq!(planned.result, Ok(2));
        assert_eq!(planned.encodes, [3, 2]);
        assert_eq!((planned.unparks, planned.records), (1, 0));
        assert!(planned.media_end.is_none() && planned.transfer_failed.is_none());
    }

    // A cancel or an invalid image sets the terminal that needs no rollback
    // (`Ctx::settle`); a device error and an unattested move do not.
    #[test]
    fn image_encode_ends_set_media_end() {
        let planned = plan_image(true, vec![MediaPrep::Aborted]);
        assert_eq!(planned.result, Err("image encode cancelled".into()));
        assert_eq!(planned.media_end, Some(End::Aborted));
        assert_eq!(
            (planned.encodes.len(), planned.unparks, planned.records),
            (1, 0, 1),
            "no record moves before the encode"
        );
        let planned = plan_image(true, vec![MediaPrep::Validation("bad image".into())]);
        assert_eq!(planned.result, Err("bad image".into()));
        assert_eq!(
            planned.media_end,
            Some(End::Failed("bad image".into(), "validation"))
        );
        assert_eq!((planned.unparks, planned.records), (0, 1));
        // The encode again after a refused move.
        let planned = plan_image(true, vec![ready(), MediaPrep::Aborted]);
        assert_eq!(planned.encodes, [3, 2]);
        assert_eq!(planned.media_end, Some(End::Aborted));
        let planned = plan_image(true, vec![MediaPrep::DeviceError("oom".into())]);
        assert_eq!(planned.result, Err("oom".into()));
        assert!(planned.media_end.is_none());
        let planned = plan_image(false, vec![ready()]);
        assert_eq!(
            planned.result,
            Err("lane transfer left state unattested".into())
        );
        assert_eq!(planned.transfer_failed.as_deref(), Some("unpark"));
        assert!(planned.media_end.is_none());
    }

    #[test]
    fn equal_mark_needs_the_seal_grid() {
        let tokens = [0; 2048];
        let keep = |mark, grid, n| cancelled_keep(&CancelLanes(Some(mark), grid), &tokens[..n]);
        assert_eq!(keep(1792, Some(512), 1792), None);
        assert_eq!(keep(1357, Some(16), 1357), None);
        assert_eq!(keep(1792, None, 1792), None);
        assert_eq!(keep(2048, Some(512), 2048), Some(2048));
        assert_eq!(keep(1792, Some(16), 1792), Some(1792));
        assert_eq!(keep(1792, Some(1), 1792), Some(1792));
        assert_eq!(keep(1792, Some(512), 2000), Some(1792));
    }

    #[test]
    fn full_lanes_refuse_unmarked_prefixes_only() {
        struct FullLanes(Option<usize>);
        window_lanes!(FullLanes, 0, {
            fn mark_for(&self, _: &[u32]) -> Option<usize> {
                self.0
            }
            fn cancelled_prompt_grid(&self) -> Option<usize> {
                Some(16)
            }
        });
        let tokens = [0; 4096];
        assert_eq!(cancelled_keep(&FullLanes(None), &tokens), None);
        assert_eq!(cancelled_keep(&FullLanes(Some(51)), &tokens), Some(51));
        assert_eq!(cancelled_keep(&FullLanes(Some(4096)), &tokens), Some(4096));
        assert_eq!(cancelled_keep(&FullLanes(Some(4095)), &tokens), Some(4095));
    }

    /// Its drafter declines every request.
    struct DecliningLanes;
    window_lanes!(DecliningLanes {
        fn windows_take(&self, _: &hipfire_runtime::spec::SpecRequestConfig) -> bool {
            false
        }
    });

    /// Its lanes take AR requests too.
    struct ArLanes;
    window_lanes!(ArLanes {
        fn ar_lanes(&self) -> bool {
            true
        }
    });

    /// Admits unseeded sampled windows, keeps seeded sampled resident (DFlash2).
    struct UnseededSampledLanes;
    window_lanes!(UnseededSampledLanes {
        fn sampled_windows(&self) -> bool {
            true
        }
        fn seeded_sampled_windows(&self) -> bool {
            false
        }
    });

    /// Admits both unseeded and seeded sampled windows (native MTP naive lanes).
    struct FullSampledLanes;
    window_lanes!(FullSampledLanes {
        fn sampled_windows(&self) -> bool {
            true
        }
    });

    /// HIPF-1724: `LaneFit::of` reads the admitted delta: a sampled request
    /// that otherwise parks on sampled lanes stays resident with a delta.
    #[test]
    fn lane_fit_keeps_a_cactus_request_resident() {
        let sampled = SamplerConfig {
            temperature: 0.7,
            repeat_window: 0,
            ..SamplerConfig::default()
        };
        let plain = hipfire_runtime::spec::SpecRequestConfig {
            temp: 0.7,
            ..Default::default()
        };
        let fit = LaneFit::of(
            Some(&FullSampledLanes),
            Some(&plain),
            &sampled,
            false,
            WindowStops::Lane,
        );
        assert_eq!(fit.declined(), None);
        let cactus = hipfire_runtime::spec::SpecRequestConfig {
            cactus_delta: 0.5,
            ..plain
        };
        let fit = LaneFit::of(
            Some(&FullSampledLanes),
            Some(&cactus),
            &sampled,
            false,
            WindowStops::Lane,
        );
        assert_eq!(
            fit.declined(),
            Some("lane windows apply no CACTUS acceptance")
        );
    }

    #[test]
    fn lane_fit_asks_the_staged_lanes_for_the_request() {
        let greedy = SamplerConfig {
            temperature: 0.0,
            repeat_window: 0,
            ..SamplerConfig::default()
        };
        let config = hipfire_runtime::spec::SpecRequestConfig::default();
        let parks = LaneFit::of(
            Some(&TakingLanes),
            Some(&config),
            &greedy,
            false,
            WindowStops::Lane,
        );
        assert!(parks.windows && parks.drafter_takes);
        assert_eq!(parks.declined(), None);
        let declined = LaneFit::of(
            Some(&DecliningLanes),
            Some(&config),
            &greedy,
            false,
            WindowStops::Lane,
        );
        assert!(declined.windows && !declined.drafter_takes);
        assert_eq!(
            declined.declined(),
            Some("the lane drafter does not serve this request's speculation")
        );
        assert!(
            LaneFit::of(None, Some(&config), &greedy, false, WindowStops::Lane)
                .declined()
                .is_some()
        );
        let ar = LaneFit::of(Some(&TakingLanes), None, &greedy, false, WindowStops::Lane);
        assert!(!ar.spec && !ar.drafter_takes);
        assert_eq!(ar.declined(), Some("the lanes take no AR requests"));
        let ar = LaneFit::of(Some(&ArLanes), None, &greedy, false, WindowStops::Lane);
        assert!(ar.ar_lanes);
        assert_eq!(ar.declined(), None);
        // The request's own facts: sampled, penalized or forced requests stay resident.
        let sampled = SamplerConfig {
            temperature: 0.7,
            ..greedy.clone()
        };
        let penalized = SamplerConfig {
            repeat_penalty: 1.05,
            repeat_window: 128,
            ..greedy.clone()
        };
        for (case, fit) in [
            (
                "sampled",
                LaneFit::of(
                    Some(&TakingLanes),
                    Some(&config),
                    &sampled,
                    false,
                    WindowStops::Lane,
                ),
            ),
            (
                "penalties",
                LaneFit::of(
                    Some(&TakingLanes),
                    Some(&config),
                    &penalized,
                    false,
                    WindowStops::Lane,
                ),
            ),
            (
                "forced tokens",
                LaneFit::of(
                    Some(&TakingLanes),
                    Some(&config),
                    &greedy,
                    false,
                    WindowStops::Resident,
                ),
            ),
        ] {
            assert!(fit.declined().is_some(), "{case}");
        }

        // Unseeded-only sampled window lanes (Qwen4 DFlash2): greedy (seeded or not)
        // and unseeded penalty-free sampled park; client-seeded sampled, penalized
        // sampled, and forced requests stay resident.
        assert_eq!(
            LaneFit::of(
                Some(&UnseededSampledLanes),
                Some(&config),
                &greedy,
                true,
                WindowStops::Lane,
            )
            .declined(),
            None
        );
        assert_eq!(
            LaneFit::of(
                Some(&UnseededSampledLanes),
                Some(&config),
                &sampled,
                false,
                WindowStops::Lane,
            )
            .declined(),
            None
        );
        assert_eq!(
            LaneFit::of(
                Some(&UnseededSampledLanes),
                Some(&config),
                &sampled,
                true,
                WindowStops::Lane,
            )
            .declined(),
            Some("the lanes do not continue a seeded sampled window stream")
        );
        let sampled_penalized = SamplerConfig {
            temperature: 0.7,
            ..penalized.clone()
        };
        assert_eq!(
            LaneFit::of(
                Some(&UnseededSampledLanes),
                Some(&config),
                &sampled_penalized,
                false,
                WindowStops::Lane,
            )
            .declined(),
            Some("lane windows apply no penalties")
        );
        assert!(LaneFit::of(
            Some(&UnseededSampledLanes),
            Some(&config),
            &sampled,
            false,
            WindowStops::Resident,
        )
        .declined()
        .is_some());

        // Full sampled window lanes (native MTP): both unseeded and seeded park.
        for seeded in [false, true] {
            assert_eq!(
                LaneFit::of(
                    Some(&FullSampledLanes),
                    Some(&config),
                    &sampled,
                    seeded,
                    WindowStops::Lane,
                )
                .declined(),
                None,
                "seeded={seeded}"
            );
        }
    }

    /// HIPF-1724: every scheduler route passes the request's CACTUS delta to
    /// `admit_cactus`: a greedy request clears it, a sampled one keeps it on a
    /// drafter with the shared rule and does not speculate (`spec_to_ar`) on
    /// one without it.
    #[test]
    fn every_scheduler_route_passes_its_cactus_delta_to_admit_cactus() {
        let model = LoadedModel::skeleton(
            5,
            Tokenizer::from_hf_json(r#"{"model":{"type":"BPE","vocab":{"x":0},"merges":[]}}"#)
                .expect("test tokenizer"),
            4096,
            4096,
            String::new(),
            None,
            None,
        );
        let sampler = |temperature: f32| SamplerConfig {
            temperature,
            repeat_window: 0,
            ..SamplerConfig::default()
        };
        let run = |route, temperature, drafter: &dyn Speculator| {
            speculative(
                &model,
                route,
                None,
                &sampler(temperature),
                7,
                8,
                16,
                false,
                false,
                "gfx1151",
                Some(drafter),
                0.1,
            )
        };
        use crate::engine::spec::{CactusDrafter, NoDrafter, SampledNgram, SampledNgramCactus};
        // Gemma 4 admits a sampled request only on a sampled `ngram` drafter
        // without `HIPFIRE_GEMMA4_EAGLE` (`gemma4_spec_declines`).
        // Inkling-2 admits a sampled request only on a draft that verifies sampled turns.
        let cases: [(GenerationRoute, &dyn Speculator, &dyn Speculator); 4] = [
            (GenerationRoute::QwenDflash, &NoDrafter, &CactusDrafter),
            (GenerationRoute::Qwen4Spec, &NoDrafter, &CactusDrafter),
            (
                GenerationRoute::Gemma4Ar,
                &SampledNgram,
                &SampledNgramCactus,
            ),
            (
                GenerationRoute::InklingAr,
                &SampledNgram,
                &SampledNgramCactus,
            ),
        ];
        for (route, plain, cactus) in cases {
            let greedy = run(route, 0.0, plain)
                .unwrap_or_else(|declined| panic!("{route:?} declined: {declined:?}"));
            assert_eq!(greedy.config.cactus_delta, 0.0, "{route:?}");
            let kept = run(route, 0.7, cactus)
                .unwrap_or_else(|declined| panic!("{route:?} declined: {declined:?}"));
            assert_eq!(kept.config.cactus_delta, 0.1, "{route:?}");
            let refused = run(route, 0.7, plain).err().flatten();
            assert!(
                refused
                    .as_deref()
                    .is_some_and(|r| r.contains("does not apply CACTUS")),
                "{route:?}: {refused:?}"
            );
        }
    }

    #[test]
    fn ar_routes_per_request_with_its_drafter() {
        for route in [
            GenerationRoute::QwenAr,
            GenerationRoute::Qwen4Ar,
            GenerationRoute::MiniMaxAr,
            GenerationRoute::LfmAr,
            GenerationRoute::RaonAr,
        ] {
            assert!(routes_per_request(route), "{route:?}");
        }
        for route in [GenerationRoute::Gemma4Ar, GenerationRoute::LlamaAr] {
            assert!(!routes_per_request(route), "{route:?}");
        }
    }

    #[test]
    fn deepseek4_can_use_the_last_physical_row_but_not_overrun_it() {
        let admit =
            |len, n| admit_lane_budget(GenerationRoute::Deepseek4Ar, false, len, n, 512, 512);
        assert_eq!(admit(511, 1), Ok(1));
        assert!(admit(511, 2).is_err());
        assert!(admit(512, 1).is_err());
    }

    #[test]
    fn spec_lane_budget_at_the_fit_margin() {
        for route in [GenerationRoute::Qwen4Spec, GenerationRoute::RaonSpec] {
            let admit = |prompt_len, ceiling, fit| {
                admit_lane_budget(route, fit, prompt_len, ceiling, 2048, 2048)
            };
            for (prompt, budget) in [(1920, 64), (1982, 2), (1983, 1)] {
                assert_eq!(
                    admit(prompt, 4096, true),
                    Ok(budget),
                    "{route:?} at {prompt}"
                );
            }
            assert_eq!(
                admit_lane_budget(route, true, 1983, 4096, 4096, 2048),
                Ok(1)
            );
            assert_eq!(admit(1983, 1, false), Ok(1));
            assert!(admit(1983, 4096, false).is_err());
            assert!(admit(2047, 1, false).is_err());
        }
    }

    struct RetryAtTerminal<'a> {
        key: &'a AttemptKey,
        wire: Vec<u8>,
        retry: Option<BatchGeneration>,
    }

    impl<'a> RetryAtTerminal<'a> {
        fn new(key: &'a AttemptKey) -> Self {
            Self {
                key,
                wire: Vec::new(),
                retry: None,
            }
        }

        fn assert_retry(&self, sched: &ContinuousBatchScheduler, admission: BatchGeneration) {
            let retry = self
                .retry
                .expect("the complete terminal line must permit an immediate retry");
            assert_ne!(retry, admission);
            assert!(sched.inbox.is_empty());
            assert!(sched.pending.is_empty());
            assert!(sched.lanes[0].is_empty());
            let key = self.key;
            assert!(!batch_clear_terminal_at_generation(
                &key.id,
                key.attempt_id,
                admission,
            ));
            assert!(batch_announce_terminal(&key.id, key.attempt_id).is_none());
            assert!(batch_clear_terminal_at_generation(
                &key.id,
                key.attempt_id,
                retry
            ));
        }
    }

    impl Write for RetryAtTerminal<'_> {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.wire.extend_from_slice(bytes);
            if self.wire.ends_with(b"\n")
                && lines(&self.wire)
                    .last()
                    .is_some_and(|event| matches!(event["type"].as_str(), Some("done" | "error")))
            {
                self.retry = batch_announce_terminal(&self.key.id, self.key.attempt_id);
            }
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn queued_attempt(id: &str) -> (ContinuousBatchScheduler, AttemptKey, BatchGeneration) {
        let key = AttemptKey::new(id, 1);
        let admission = batch_announce_terminal(&key.id, key.attempt_id).unwrap();
        let mut sched = ContinuousBatchScheduler::new(1, 128);
        assert!(sched.enqueue(BatchPendingRequest {
            key: key.clone(),
            admission,
            original_msg: serde_json::json!({}),
            prompt: String::new(),
            prompt_tokens: vec![1],
            started_in_think: false,
            system: None,
            assistant_prefix: hipfire_runtime::prompt_frame::AssistantPrefix::Plain,
            max_think_tokens: 0,
            max_tokens: 1,
            client_seed: None,
            sampling: BatchSampling {
                temp: 0.0,
                top_p: 1.0,
                top_k: None,
                min_p: None,
                repeat_penalty: 1.0,
                presence_penalty: 0.0,
                frequency_penalty: 0.0,
                repeat_window: 0,
            },
        }));
        assert!(batch_announce_terminal(&key.id, key.attempt_id).is_none());
        (sched, key, admission)
    }

    fn retry_after_done(aborted: bool) {
        let guard = crate::ar::generation_test_lock();
        let (mut sched, key, admission) = queued_attempt("hipf824-retry");
        let (_, ticket) = sched.try_assign_one().unwrap();
        let done = serde_json::json!({
            "type": "done", "loop": "engine", "id": key.id, "attempt_id": key.attempt_id,
            "tokens": 1, "finish_reason": "stop",
        });
        assert!(sched.mark_awaiting_commit(ticket.lane, done.clone()));
        assert!(batch_announce_terminal(&key.id, key.attempt_id).is_none());
        let route = GenerationRoute::Qwen4Ar;
        let _scope = BatchAttemptScope::enter_for_generation(&key.id, key.attempt_id, admission);
        let mut out = RetryAtTerminal::new(&key);
        if aborted {
            batch_apply_terminal_control("abort", &key.id, key.attempt_id);
            cancel(route, &mut out, &key.id, 1, Ok(()), || {
                sched.abort_lane(ticket.lane, &key, admission)
            })
            .unwrap();
        } else {
            batch_apply_terminal_control("commit", &key.id, key.attempt_id);
            assert!(sched.commit_lane_retain_terminal(ticket.lane, &key, admission));
            commit_terminal(route, &mut out, &key, admission, &done);
        }
        let wire = lines(&out.wire);
        assert_eq!(wire.len(), if aborted { 2 } else { 1 }, "{wire:?}");
        let terminal = wire.last().unwrap();
        assert_eq!(terminal["type"], "done");
        assert_eq!(terminal["id"], key.id);
        assert_eq!(terminal["attempt_id"], key.attempt_id);
        assert_eq!(terminal["loop"], "engine");
        assert_eq!(
            terminal["finish_reason"],
            if aborted { "aborted" } else { "stop" }
        );
        if let Some(retry) = out.retry {
            assert_ne!(retry, admission);
            assert!(sched.lanes[ticket.lane].is_empty());
            let mut stale = Vec::new();
            commit_terminal(route, &mut stale, &key, admission, &done);
            assert!(stale.is_empty());
            assert!(batch_clear_terminal_at_generation(
                &key.id,
                key.attempt_id,
                retry
            ));
        }
        drop(guard);
        assert!(
            out.retry.is_some(),
            "the complete done line must permit an immediate retry"
        );
    }

    #[test]
    fn committed_done_allows_same_key_retry() {
        retry_after_done(false);
    }

    #[test]
    fn cancelled_done_allows_same_key_retry() {
        retry_after_done(true);
    }

    fn qwen_driver() -> Driver {
        Driver {
            lives: vec![None],
            core: Scheduler::new(false),
            max_batch_tokens: 128,
            route: GenerationRoute::Qwen4Ar,
            gpu_arch: String::new(),
            poisoned: false,
            handoffs: Vec::new(),
            sep_prefill_tick: None,
            slices: Slices::default(),
        }
    }

    /// Drain one announced generate from the daemon inbox into `out`.
    fn drain_announced(
        out: &mut RetryAtTerminal,
        extra: serde_json::Value,
        abort: bool,
        eligible: crate::batch::QwenBatchEligibility,
        route: GenerationRoute,
    ) -> (ContinuousBatchScheduler, BatchGeneration) {
        let key = out.key;
        let admission = batch_announce_terminal(&key.id, key.attempt_id).unwrap();
        let mut msg = serde_json::json!({
            "type": "generate",
            "id": key.id,
            "attempt_id": key.attempt_id,
            "prompt": "x",
            "serve_continuous_batch": true,
        });
        msg.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let (tx, rx) = std::sync::mpsc::channel();
        tx.send(DaemonMsg::RegularWithAdmission(msg, admission))
            .unwrap();
        if abort {
            batch_apply_terminal_control("abort", &key.id, key.attempt_id);
        }
        let mut inbox = DaemonInbox::new(rx);
        let tokenizer =
            Tokenizer::from_hf_json(r#"{"model":{"type":"BPE","vocab":{"x":0},"merges":[]}}"#)
                .unwrap();
        let model =
            LoadedModel::skeleton(0, tokenizer, 2, 2, String::new(), Some("x".into()), None);
        let mut sched = ContinuousBatchScheduler::new(2, 128);
        assert!(drain_qwen_batch_inbox(
            &mut sched,
            &model,
            2,
            eligible,
            model.tokenizer.as_ref().unwrap(),
            None,
            route,
            out,
            &mut inbox,
            true,
        )
        .unwrap()
        .is_none());
        (sched, admission)
    }

    #[test]
    fn raon_inbox_keeps_the_prompt_when_messages_are_empty() {
        let _guard = crate::ar::generation_test_lock();
        let key = AttemptKey::new("raon-empty-messages", 1);
        let mut out = RetryAtTerminal::new(&key);
        let (mut sched, admission) = drain_announced(
            &mut out,
            serde_json::json!({"prompt": "hello", "messages": [], "temperature": 0.0}),
            false,
            |_, _, _, _| true,
            GenerationRoute::RaonAr,
        );
        let request = sched
            .pending
            .get(&key)
            .expect("Raon prompt must reach assignment");
        assert_eq!(request.prompt, "hello");
        assert!(
            request.prompt_tokens.is_empty(),
            "Raon renders at assignment"
        );
        let tokenizer = Tokenizer::from_hf_json(
            r#"{"model":{"type":"BPE","vocab":{"h":0,"e":1,"l":2,"o":3},"merges":[]}}"#,
        )
        .unwrap();
        let model = LoadedModel::skeleton(
            hipfire_arch_raon::ARCH_ID,
            tokenizer,
            128,
            128,
            String::new(),
            Some("{{ messages[-1].content }}".into()),
            None,
        );
        let (tokens, _) = crate::raon::render_engine_request(&model, request).unwrap();
        assert_eq!(tokens, [0, 1, 2, 2, 3]);
        batch_apply_terminal_control("abort", &key.id, key.attempt_id);
        assert!(sched.abort_queued(&key, admission));
    }

    #[test]
    fn inbox_cancel_at_first_terminal_line() {
        let _guard = crate::ar::generation_test_lock();
        let key = AttemptKey::new("hipf836-inbox-cancel", 1);
        let mut out = RetryAtTerminal::new(&key);
        let (sched, admission) = drain_announced(
            &mut out,
            serde_json::json!({}),
            true,
            is_vmm_batch_request_eligible,
            GenerationRoute::Qwen4Ar,
        );

        let wire = lines(&out.wire);
        assert_eq!(wire.len(), 3, "{wire:?}");
        assert_eq!(wire[0]["type"], "gen_start");
        assert_eq!(wire[1]["type"], "aborted");
        let done = &wire[2];
        assert_eq!(done["type"], "done");
        assert_eq!(done["id"], key.id);
        assert_eq!(done["attempt_id"], key.attempt_id);
        assert_eq!(done["loop"], "legacy");
        assert_eq!(done["finish_reason"], "aborted");
        assert_eq!(done["completion_tokens"], 0);
        assert!(done.get("fallback").is_none());
        out.assert_retry(&sched, admission);
    }

    #[test]
    fn inbox_refusal_at_first_terminal_line() {
        let _guard = crate::ar::generation_test_lock();
        let key = AttemptKey::new("hipf836-inbox-refusal", 1);
        let mut out = RetryAtTerminal::new(&key);
        let (sched, admission) = drain_announced(
            &mut out,
            serde_json::json!({"seed": -1}),
            false,
            |_, _, _, _| true,
            GenerationRoute::Qwen4Ar,
        );

        let wire = lines(&out.wire);
        assert_eq!(wire.len(), 1, "{wire:?}");
        assert_eq!(wire[0]["type"], "error");
        assert_eq!(wire[0]["id"], key.id);
        assert_eq!(wire[0]["class"], "validation");
        out.assert_retry(&sched, admission);
    }

    #[test]
    fn queued_cancel_allows_same_key_retry() {
        let _guard = crate::ar::generation_test_lock();
        let (mut sched, key, admission) = queued_attempt("hipf833-queued-cancel");
        batch_apply_terminal_control("abort", &key.id, key.attempt_id);
        let mut out = RetryAtTerminal::new(&key);
        qwen_driver().cancel_queued(&mut sched, &mut out);

        let wire = lines(&out.wire);
        assert_eq!(wire.len(), 3, "{wire:?}");
        assert_eq!(wire[0]["type"], "gen_start");
        assert_eq!(wire[1]["type"], "aborted");
        let done = &wire[2];
        assert_eq!(done["type"], "done");
        assert_eq!(done["id"], key.id);
        assert_eq!(done["attempt_id"], key.attempt_id);
        assert_eq!(done["loop"], "legacy");
        assert_eq!(done["finish_reason"], "aborted");
        assert_eq!(done["completion_tokens"], 0);
        assert!(done.get("fallback").is_none());
        out.assert_retry(&sched, admission);
    }

    #[test]
    fn capacity_refusal_allows_same_key_retry() {
        let _guard = crate::ar::generation_test_lock();
        let (mut sched, key, admission) = queued_attempt("hipf833-capacity");
        let (_, ticket) = sched.try_assign_one().unwrap();
        let tokenizer =
            Tokenizer::from_hf_json(r#"{"model":{"type":"BPE","vocab":{"x":0},"merges":[]}}"#)
                .unwrap();
        // One prompt row and one decode row fit, but the trailer does not.
        let mut model =
            LoadedModel::skeleton(0, tokenizer, 2, 2, String::new(), Some("x".into()), None);
        let mut out = RetryAtTerminal::new(&key);
        qwen_driver()
            .admit(&mut sched, &mut model, &mut out, key.clone(), ticket, None)
            .unwrap();

        assert_error(&out, "context_length", true);
        out.assert_retry(&sched, admission);
    }

    fn assert_error(out: &RetryAtTerminal<'_>, class: &str, rolled_back: bool) {
        let wire = lines(&out.wire);
        assert_eq!(wire.len(), 1, "{wire:?}");
        assert_eq!(wire[0]["type"], "error");
        assert_eq!(wire[0]["class"], class);
        assert_eq!(wire[0]["id"], out.key.id);
        assert_eq!(wire[0]["attempt_id"], out.key.attempt_id);
        assert_eq!(wire[0]["retryable"], false);
        assert_eq!(wire[0]["rolled_back"], rolled_back);
    }

    fn retry_after_failed_execution(released: Result<(), String>, class: &'static str) {
        let _guard = crate::ar::generation_test_lock();
        let (mut sched, key, admission) = queued_attempt("hipf833-execution");
        let (_, ticket) = sched.try_assign_one().unwrap();
        let _scope = BatchAttemptScope::enter_for_generation(&key.id, key.attempt_id, admission);
        let mut out = RetryAtTerminal::new(&key);
        let rolled_back = released.is_ok();
        // A finish error and its class, through the settle's own transfer.
        let end = End::of(Exit::Finished(Finish::Stop), |_| {
            Err(("execution failed".into(), class))
        })
        .expect("a failed finish does not commit");
        let result = end.publish(
            GenerationRoute::Qwen4Ar,
            &mut out,
            &key.id,
            0,
            released,
            || sched.abort_lane(ticket.lane, &key, admission),
        );
        if rolled_back {
            result.unwrap();
        } else {
            assert_eq!(
                result.unwrap_err(),
                "engine rollback not attested; process restart required: reset failed",
            );
        }
        assert_error(&out, class, rolled_back);
        let message = lines(&out.wire)[0]["message"].clone();
        if class == "gpu" {
            assert_eq!(
                message,
                format!(
                    "{} engine: execution failed",
                    GenerationRoute::Qwen4Ar.name()
                )
            );
        } else {
            assert_eq!(message, "execution failed");
        }
        out.assert_retry(&sched, admission);
    }

    #[test]
    fn execution_failure_allows_same_key_retry() {
        retry_after_failed_execution(Ok(()), "gpu");
    }

    /// A malformed tool call at the finish keeps its class and message.
    #[test]
    fn a_validation_finish_failure_keeps_its_class() {
        retry_after_failed_execution(Ok(()), "validation");
    }

    #[test]
    fn execution_and_rollback_failure_allows_same_key_retry_and_requires_restart() {
        retry_after_failed_execution(Err("reset failed".into()), "gpu");
    }

    /// `end` published after an attested release for a queued attempt that
    /// holds a lane: its wire, with the same key free to retry at once.
    fn publish_with_retry(id: &str, end: End) -> Vec<serde_json::Value> {
        let _guard = crate::ar::generation_test_lock();
        let (mut sched, key, admission) = queued_attempt(id);
        let (_, ticket) = sched.try_assign_one().unwrap();
        let _scope = BatchAttemptScope::enter_for_generation(&key.id, key.attempt_id, admission);
        let mut out = RetryAtTerminal::new(&key);
        end.publish(
            GenerationRoute::Qwen4Ar,
            &mut out,
            &key.id,
            3,
            Ok(()),
            || sched.abort_lane(ticket.lane, &key, admission),
        )
        .unwrap();
        out.assert_retry(&sched, admission);
        lines(&out.wire)
    }

    /// A cancel publishes the engine cancel, never an error.
    #[test]
    fn a_cancel_allows_same_key_retry() {
        let end = End::of(Exit::Aborted, |_| unreachable!()).expect("a cancel does not commit");
        let wire = publish_with_retry("hipf1983-cancel", end);
        assert!(wire.iter().all(|line| line["type"] != "error"), "{wire:?}");
        let done = wire.last().expect("a terminal");
        assert_eq!(done["type"], "done", "{wire:?}");
        assert_eq!(done["finish_reason"], "aborted");
        assert_eq!(done["loop"], "engine");
        assert_eq!(done["completion_tokens"], 3);
    }

    /// A device OOM in the batch is a retryable `overload`, as on the
    /// singleton route.
    #[test]
    fn a_batch_device_oom_is_a_retryable_overload() {
        let end = End::Failed("hipMalloc: out of memory".into(), "gpu");
        let wire = publish_with_retry("hipf1983-oom", end);
        assert_eq!(wire.len(), 1, "{wire:?}");
        assert_eq!(wire[0]["type"], "error");
        assert_eq!(wire[0]["class"], "overload");
        assert_eq!(wire[0]["retryable"], true);
        assert_eq!(wire[0]["rolled_back"], true);
    }

    /// A malformed tool call that quotes "out of memory" stays `validation`
    /// in the batch: its class is never read from its text.
    #[test]
    fn a_batch_validation_error_quoting_out_of_memory_keeps_its_class() {
        let end = End::Failed("malformed tool call: out of memory".into(), "validation");
        let wire = publish_with_retry("hipf1983-validation-oom", end);
        assert_eq!(wire.len(), 1, "{wire:?}");
        assert_eq!(wire[0]["class"], "validation");
        assert_eq!(wire[0]["retryable"], false);
        assert_eq!(wire[0]["message"], "malformed tool call: out of memory");
    }

    /// Every exit but a failed finish keeps its settle: a commit ends with
    /// nothing, a cancel cancels, a driver failure is an engine fault.
    #[test]
    fn only_a_finish_error_brings_its_own_class() {
        assert_eq!(End::of(Exit::Finished(Finish::Length), |_| Ok(())), None);
        assert_eq!(
            End::of(Exit::Aborted, |_| unreachable!()),
            Some(End::Aborted)
        );
        assert_eq!(
            End::of(Exit::Failed("x".into()), |_| unreachable!()),
            Some(End::Failed("x".into(), "gpu"))
        );
    }

    #[test]
    fn resident_release_prioritizes_partial_tile_rollback() {
        let finish_error = End::Failed("finish failed".into(), "validation");
        assert_eq!(End::of(Exit::Finished(Finish::Length), |_| Ok(())), None);
        assert_eq!(
            resident_release(true, &End::Aborted, false),
            ResidentRelease::PartialTile,
        );
        assert_eq!(
            resident_release(false, &End::Aborted, false),
            ResidentRelease::Cancelled,
        );
        assert_eq!(
            resident_release(false, &finish_error, false),
            ResidentRelease::Rollback,
        );
        assert_eq!(
            resident_release(false, &finish_error, true),
            ResidentRelease::ResetSpeculator,
        );
    }

    /// The finish classes of the batch wires: a malformed Gemma 4 or DSML
    /// tool call is `validation`; a second DSML finish is an engine fault.
    #[test]
    fn malformed_tool_calls_finish_as_validation_errors() {
        let tok = Tokenizer::from_hf_json(
            r#"{"model":{"type":"BPE","vocab":{"<|tool_call>call:f{a:":0,"<｜DSML｜tool_calls>":1},"merges":[]}}"#,
        )
        .unwrap();
        let mut out = std::io::stdout();
        let mut host = Host {
            id: "finish-classes",
            out: &mut out,
            conversation: &mut Vec::new(),
            seq_pos: &mut 0,
            tokenizer: &tok,
            prompt: &[],
            t0: Instant::now(),
        };
        let spec = Gemma4Wire {
            enable_thinking: false,
            max_think_tokens: 0,
            tools: true,
            stop: &[],
        };
        let mut gemma = Gemma4Stream::new(&spec);
        gemma.emit(&spec, &mut host, 0).unwrap();
        let gemma = gemma.finish(host.out, host.id, false).unwrap_err();
        let mut ds = super::super::deepseek4::Deepseek4Stream::new(false, 99);
        ds.emit(&mut host, &mut Vec::new(), 1).unwrap();
        let mut wire = Wire::Deepseek4 { stream: ds };
        let dsml = wire.finish(host.out, host.id, false).unwrap_err();
        let twice = wire.finish(host.out, host.id, false).unwrap_err();
        assert_eq!(
            (gemma.1, dsml.1, twice.1),
            ("validation", "validation", "gpu")
        );
    }

    fn retry_after_driver_failure(held: bool) {
        let _guard = crate::ar::generation_test_lock();
        let (mut sched, key, admission) = queued_attempt("hipf867-driver-failure");
        let held = match held {
            true => {
                sched.try_assign_one().unwrap();
                vec![(key.clone(), admission)]
            }
            false => Vec::new(),
        };
        let mut out = RetryAtTerminal::new(&key);
        fail_terminals(
            GenerationRoute::Qwen4Ar,
            &mut sched,
            &mut out,
            held,
            "failed",
        );
        assert_error(&out, "gpu", false);
        out.assert_retry(&sched, admission);
    }

    #[test]
    fn driver_failure_allows_same_key_retry_of_a_held_request() {
        retry_after_driver_failure(true);
    }

    #[test]
    fn driver_failure_allows_same_key_retry_of_a_queued_request() {
        retry_after_driver_failure(false);
    }

    #[test]
    fn record_park_failure_allows_same_key_retry() {
        let _guard = crate::ar::generation_test_lock();
        let (mut sched, key, admission) = queued_attempt("hipf867-park-failure");
        let (_, ticket) = sched.try_assign_one().unwrap();
        assert!(sched.mark_awaiting_commit(ticket.lane, serde_json::json!({"type": "done"})));
        batch_apply_terminal_control("commit", &key.id, key.attempt_id);
        assert!(sched.commit_lane_retain_terminal(ticket.lane, &key, admission));
        let mut out = RetryAtTerminal::new(&key);
        fail_terminal(
            GenerationRoute::Qwen4Ar,
            &mut out,
            &key,
            admission,
            "park failed",
        );
        assert_error(&out, "gpu", false);
        out.assert_retry(&sched, admission);
    }

    fn lines(out: &[u8]) -> Vec<serde_json::Value> {
        String::from_utf8_lossy(out)
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    /// Emit `id`'s start then its cancel after `released`, as the driver
    /// does inside an admitted attempt's scope; the wire after the start.
    fn cancelled(
        id: &str,
        attempt: u64,
        released: Result<(), String>,
    ) -> (Result<(), String>, Vec<serde_json::Value>) {
        let admission = batch_announce_terminal(id, attempt).expect("batch admission");
        let _scope = BatchAttemptScope::enter_for_generation(id, attempt, admission);
        let key = AttemptKey::new(id, attempt);
        let mut out = RetryAtTerminal {
            key: &key,
            wire: Vec::new(),
            retry: None,
        };
        emit_generation_start(GenerationRoute::Qwen4Ar, &mut out, id, false);
        let started = out.wire.len();
        let result = cancel(GenerationRoute::Qwen4Ar, &mut out, id, 3, released, || {
            batch_clear_terminal_at_generation(id, attempt, admission)
        });
        let wire = lines(&out.wire[started..]);
        let retry = out.retry.expect("a new admission at the terminal line");
        assert_ne!(retry, admission);
        assert!(batch_clear_terminal_at_generation(id, attempt, retry));
        (result, wire)
    }

    #[test]
    fn a_cancel_whose_rollback_fails_fails_closed_without_done() {
        let _guard = crate::ar::generation_test_lock();
        let (result, wire) = cancelled("hipf533-unattested", 5331, Err("reset failed".into()));
        let error = result.unwrap_err();
        assert!(error.contains("process restart required"), "{error}");
        assert_eq!(wire.len(), 1, "one terminal, no done: {wire:?}");
        assert_eq!(wire[0]["type"], "error", "{wire:?}");
        assert_eq!(wire[0]["rolled_back"], false, "{wire:?}");
        assert!(wire[0]["message"].as_str().is_some_and(|m| m
            .starts_with(UNATTESTED_CANCEL_MESSAGE)
            && m.contains("reset failed")));

        let (result, wire) = cancelled("hipf533-attested", 5332, Ok(()));
        result.unwrap();
        assert!(
            wire.iter().any(|line| line["finish_reason"] == "aborted"),
            "{wire:?}"
        );
    }

    #[test]
    fn fusion_requires_explicit_opt_in() {
        for value in [None, Some("0"), Some("invalid")] {
            assert!(!mixed_prefill_enabled(value));
        }
        assert!(mixed_prefill_enabled(Some("1")));
    }

    #[test]
    fn tick_feedback_counts_all_rows_from_the_first_prefill() {
        let start = Instant::now();
        let mut tick = None;
        record_prefill(&mut tick, 96, start);
        record_prefill(&mut tick, 32, start + std::time::Duration::from_millis(50));
        assert_eq!(tick, Some((128, start)));
    }

    mod lane_admission {
        use super::*;
        use hipfire_dispatch::pipeline::step_graph::StepGraph;
        use hipfire_runtime::arch_model::ArchModel;
        use hipfire_runtime::llama::KvCache;
        use hipfire_runtime::mesh_family::{EpochInput, LaneTransferError, MeshFamily, MeshLanes};
        use hipfire_runtime::multi_gpu::executor::{MeshRoute, MeshStepBindings};
        use hipfire_runtime::spec::Speculator;
        use hipfire_runtime::weight_manifest::{StateEntry, WeightEntry};

        pub(super) struct StubModel {
            pub(super) has_mesh: bool,
            pub(super) bounds: Option<(usize, usize)>,
            pub(super) supports_mixed: bool,
            pub(super) admits_mixed: bool,
        }

        impl MeshLanes for StubModel {
            fn lane_capacity(&self) -> usize {
                4
            }
            fn free_lanes(&self) -> usize {
                4
            }
            fn lane_rows(&self) -> usize {
                4
            }
            fn prefers_lane_prefill(&self) -> bool {
                true
            }
            fn admits_mixed(&self) -> bool {
                self.admits_mixed
            }
            fn park(
                &mut self,
                _: &mut Gpus,
                _: u64,
                _: &[u32],
                _: &[u32],
                _: u32,
                _: usize,
            ) -> std::result::Result<(), LaneTransferError> {
                // Allow a normal abort to publish its prefix through park_cancelled.
                Ok(())
            }
            fn unpark(
                &mut self,
                _: &mut Gpus,
                _: u64,
                _: &[u32],
                _: Option<&mut dyn Speculator>,
            ) -> std::result::Result<(), LaneTransferError> {
                unreachable!()
            }
            fn step_lanes(
                &mut self,
                _: &mut Gpus,
                _: &[(u64, u32, LanePick)],
            ) -> Result<Vec<DecodeOut>, String> {
                Err("lane submission".into())
            }
            fn trim_window(&mut self, _: &mut Gpus, _: u64, _: usize) -> Result<(), String> {
                Err("trim submission".into())
            }
            fn free_lane(&mut self, _: u64) {}
        }

        #[cfg(feature = "serve-fault-inject")]
        impl hipfire_runtime::mesh_family::SlicedPrompt for StubModel {
            fn slice_layout(&self, rows: usize) -> Option<(usize, usize)> {
                Some((1, rows * 4))
            }

            fn resident_prefill_slice(
                &mut self,
                _: &mut rdna_compute::Gpu,
                tokens: &[u32],
                layers: Range<usize>,
                _: &rdna_compute::GpuTensor,
                _: Option<&rdna_compute::GpuTensor>,
            ) -> Result<(), String> {
                assert_eq!(tokens, [2, 3], "resume must not recut the tile");
                assert!(layers == (0..1) || layers == (1..2));
                Ok(())
            }
        }

        impl MeshFamily for StubModel {
            #[cfg(feature = "serve-fault-inject")]
            fn sliced_prompt(
                &mut self,
                _: &rdna_compute::Gpu,
            ) -> Option<&mut dyn hipfire_runtime::mesh_family::SlicedPrompt> {
                Some(self)
            }
            fn step_graph(&self, _: bool, _: bool) -> Result<StepGraph, String> {
                Ok(StepGraph::new())
            }
            fn manifest(&self) -> (&[WeightEntry], &[StateEntry]) {
                (&[], &[])
            }
            fn n_layers(&self) -> usize {
                2
            }
            fn vocab_size(&self) -> usize {
                16
            }
            fn admit(&self, _: &Gpus) -> Result<(), String> {
                Ok(())
            }
            fn position(&self) -> usize {
                1
            }
            fn begin_prompt(&mut self, _: &mut Gpus, _: &[u32], _: usize) -> Result<(), String> {
                unreachable!()
            }
            fn next_prompt_rows(
                &mut self,
                _: &mut Gpus,
                _: &[u32],
                cap: usize,
            ) -> Result<usize, String> {
                Ok(cap)
            }
            fn prompt_rows_done(
                &mut self,
                _: &mut Gpus,
                _: &[u32],
                _: usize,
            ) -> Result<(), String> {
                unreachable!()
            }
            fn prepare_epoch(
                &mut self,
                _: &mut Gpus,
                _: MeshRoute,
                _: usize,
            ) -> Result<usize, String> {
                unreachable!()
            }
            fn with_bindings(
                &mut self,
                _: EpochInput<'_>,
                _: &mut dyn FnMut(&mut dyn MeshStepBindings) -> Result<(), String>,
            ) -> Result<(), String> {
                unreachable!()
            }
            fn mesh_lanes(&mut self) -> Option<&mut dyn MeshLanes> {
                Some(self)
            }
            fn supports_mixed_prefill_lanes(&self) -> bool {
                self.supports_mixed
            }
            fn dynamic_prompt_chunk_bounds(&self) -> Option<(usize, usize)> {
                self.bounds
            }
        }

        impl ArchModel for StubModel {
            fn dim(&self) -> usize {
                16
            }
            fn n_layers(&self) -> usize {
                2
            }
            fn vocab_size(&self) -> usize {
                16
            }
            fn arch_key(&self) -> &'static str {
                "stub"
            }
            fn kv_cache_mut(&mut self) -> Option<&mut KvCache> {
                None
            }
            fn mesh_family(&mut self) -> Option<&mut dyn MeshFamily> {
                self.has_mesh.then_some(self)
            }
            fn engine_lanes_sampled(&self) -> Option<bool> {
                Some(false)
            }
            fn eos_ids(&self) -> Vec<u32> {
                vec![1]
            }
            fn free_gpu(self: Box<Self>, _: &mut rdna_compute::Gpu) {}
        }

        fn stub_load() -> LoadedModel {
            let tokenizer =
                Tokenizer::from_hf_json(r#"{"model":{"type":"BPE","vocab":{"x":0},"merges":[]}}"#)
                    .unwrap();
            let mut model = LoadedModel::skeleton(
                0,
                tokenizer,
                128,
                128,
                String::new(),
                Some("xx".into()),
                None,
            );
            model.state = Some(Box::new(StubModel {
                has_mesh: true,
                bounds: None,
                supports_mixed: false,
                admits_mixed: false,
            }));
            model
        }

        fn generate(id: &str, attempt: u64, max_tokens: usize) -> DaemonMsg {
            let admission = batch_announce_terminal(id, attempt).unwrap();
            DaemonMsg::RegularWithAdmission(
                serde_json::json!({
                    "type": "generate", "id": id, "attempt_id": attempt, "prompt": "xx",
                    "serve_continuous_batch": true, "temperature": 0.0, "max_tokens": max_tokens,
                }),
                admission,
            )
        }

        #[cfg(feature = "serve-fault-inject")]
        mod direct_forwards {
            use super::*;
            use hipfire_runtime::device_mesh::DeviceMesh;
            use rdna_compute::{DType, Gpu};
            use std::sync::atomic::Ordering::SeqCst;

            fn with_request(id: &str, run: impl FnOnce(&mut Ctx<'_>, &mut Scheduler)) -> Gpu {
                let _guard = crate::ar::generation_test_lock();
                let mut model = stub_load();
                let mut driver = qwen_driver();
                driver.slices = Slices::new(350);
                let mut sched = ContinuousBatchScheduler::new(2, 128);
                let (_tx, rx) = std::sync::mpsc::channel();
                let mut inbox = DaemonInbox::new(rx);
                inbox.push_front(generate(id, 1, 1));
                let mut out = std::io::stdout();
                assert!(driver
                    .arrivals(&mut sched, &mut model, &mut out, &mut inbox, None)
                    .unwrap());
                let mut gpu = Gpu::init().unwrap();
                let mesh = DeviceMesh::single().unwrap();
                let mut runner = MeshRunner::new(mesh.clone()).unwrap();
                Gpus::lend_single(&mut gpu, &mesh, 2, |gpus| {
                    let mut ctx = Ctx::of(
                        &mut driver.lives,
                        driver.max_batch_tokens,
                        driver.route,
                        &mut sched,
                        &mut model,
                        &mut runner,
                        gpus,
                        &mut out,
                        &mut driver.sep_prefill_tick,
                        &mut driver.slices,
                    )
                    .unwrap();
                    run(&mut ctx, &mut driver.core);
                });
                if let Some(live) = &driver.lives[0] {
                    batch_clear_terminal_at_generation(id, 1, live.admission);
                }
                gpu
            }

            fn start_tile(ctx: &mut Ctx<'_>) {
                let request = ctx
                    .runner
                    .begin(ctx.state.mesh_family().unwrap(), ctx.gpus)
                    .unwrap();
                let live = ctx.live(0);
                live.prompt = vec![1, 2, 3, 4];
                live.request = Some(request);
                assert_eq!(
                    ctx.prefill_slice(0, 1..3, true).unwrap(),
                    PromptSlice::Pending
                );
                ctx.slices.assert_tile(Some((1..3, 1)));
            }

            fn assert_quarantine(ctx: &mut Ctx<'_>) {
                assert!(ctx
                    .runner
                    .quarantined()
                    .unwrap()
                    .contains("process restart required"));
                assert!(ctx
                    .check_epoch()
                    .unwrap_err()
                    .contains("process restart required"));
                assert!(ctx.runner.settle(ctx.gpus).is_err());
            }

            #[test]
            #[ignore = "needs a GPU; run in its own process"]
            fn failed_slice_drain_refuses_device_reuse() {
                let mut gpu = with_request("slice-drain", |ctx, _| {
                    start_tile(ctx);
                    ENGINE_DRAIN_FAULT.store(true, SeqCst);
                    // A narrower cap must not change the rows passed to the last layer.
                    assert_eq!(
                        ctx.prefill_slice(0, 1..2, false).unwrap_err(),
                        "resident slice drain: injected failure"
                    );
                    assert_quarantine(ctx);
                });
                assert!(gpu.quarantined().unwrap().contains("resident slice drain"));
                assert!(gpu.zeros(&[1], DType::F32).is_err());
            }

            #[test]
            #[ignore = "needs a GPU; run in its own process"]
            fn failed_lane_drain_refuses_device_reuse() {
                let mut gpu = with_request("lane-drain", |ctx, _| {
                    ENGINE_DRAIN_FAULT.store(true, SeqCst);
                    assert_eq!(
                        ctx.step_lanes(&[(0, 2, false)]).err().unwrap(),
                        "lane forward failed"
                    );
                    assert_quarantine(ctx);
                });
                assert!(gpu
                    .quarantined()
                    .unwrap()
                    .contains("lane drain: injected failure"));
                assert!(gpu.zeros(&[1], DType::F32).is_err());
            }

            #[test]
            #[ignore = "needs a GPU for the resident outputs and stash"]
            fn mid_tile_abort_releases_stash_even_if_rollback_fails() {
                with_request("tile-abort", |ctx, core| {
                    start_tile(ctx);
                    let stub = |ctx: &mut Ctx<'_>, available| {
                        (ctx.state as &mut dyn std::any::Any)
                            .downcast_mut::<StubModel>()
                            .unwrap()
                            .has_mesh = available;
                    };
                    stub(ctx, false);
                    assert_eq!(
                        ctx.prefill_slice(0, 1..2, false).unwrap_err(),
                        "resident slice lost its forward"
                    );
                    stub(ctx, true);
                    // A normal cancellation could park row 0. A partial tile must reset instead.
                    ENGINE_RESET_FAULT.store(true, SeqCst);
                    let result = ctx.settle(
                        core,
                        Ended {
                            idx: 0,
                            place: Place::Resident,
                            exit: Exit::Aborted,
                            generated: 0,
                            first_commit: None,
                            drafting: None,
                            fed: 1,
                        },
                    );
                    ctx.slices.assert_tile(None);
                    assert!(ctx.runner.records.is_empty());
                    let error = result.unwrap_err();
                    assert!(error.contains("injected engine reset fault"), "{error}");
                });
            }
        }

        #[test]
        #[ignore = "needs a GPU; injects a failed drain and quarantines the device"]
        fn live_prompt_survives_lane_drain() {
            use hipfire_runtime::mesh_placement::{AdmittedMesh, AdmittedRank, BandPlacement};
            use hipfire_runtime::multi_gpu::executor::ForwardEpoch;

            let mut gpus = Gpus::single(rdna_compute::Gpu::init().unwrap(), 1);
            let mesh = gpus.mesh.clone();
            let mut runner = MeshRunner::new(mesh.clone()).unwrap();
            let admitted = AdmittedMesh {
                mesh: mesh.clone(),
                ranks: vec![AdmittedRank {
                    logical: 0,
                    device_ordinal: gpus.devices[0].device_id,
                    pci_bus_id: None,
                    arch: gpus.devices[0].arch.clone(),
                }],
                edges: vec![],
                family: "raon".into(),
                numerical_policy: "one-owner".into(),
            };
            gpus.provision_mesh_edges(&admitted, &BandPlacement::uniform(&mesh, 1).unwrap(), 16)
                .unwrap();
            let mut peer = ForwardEpoch {
                mesh_epoch: mesh.epoch(),
                load_id: 1,
                request_id: 2,
                op_id: 3,
                route: MeshRoute::Prefill,
                start_position: 0,
                actual_rows: 1,
                route_rows: 1,
                policy_id: 4,
            };
            gpus.admit_mesh_epoch(&peer).unwrap();
            let tokenizer =
                Tokenizer::from_hf_json(r#"{"model":{"type":"BPE","vocab":{"x":0},"merges":[]}}"#)
                    .unwrap();
            let mut model = LoadedModel::skeleton(
                0,
                tokenizer,
                128,
                128,
                String::new(),
                Some("xx".into()),
                None,
            );
            model.state = Some(Box::new(StubModel {
                has_mesh: true,
                bounds: None,
                supports_mixed: false,
                admits_mixed: false,
            }));
            let mut sched = ContinuousBatchScheduler::new(2, 128);
            let mut stdout = std::io::stdout();
            let mut tick = None;
            let mut slices = Slices::default();
            let mut ctx = Ctx::of(
                &mut [],
                128,
                GenerationRoute::RaonAr,
                &mut sched,
                &mut model,
                &mut runner,
                &mut gpus,
                &mut stdout,
                &mut tick,
                &mut slices,
            )
            .unwrap();
            let mut poisoned = false;
            for operation in ["lane", "window", "trim"] {
                LANE_SYNC_PROBE.set(Some(Ok(())));
                match operation {
                    "lane" => assert!(ctx.step_lanes(&[]).is_err()),
                    "window" => {
                        ctx.route = GenerationRoute::RaonSpec;
                        assert!(ctx.step_windows(&[]).is_err());
                    }
                    _ => assert!(ctx.trim_lane(1, 1).is_err()),
                }
                assert!(
                    LANE_SYNC_PROBE.take().is_none(),
                    "{operation} never drained"
                );
                if let Some(error) = ctx.runner.quarantined() {
                    poisoned = true;
                    panic!("unexpected quarantine after {operation}: {error}");
                }
                peer.start_position += 1;
                peer.op_id += 1;
                ctx.gpus.admit_mesh_epoch(&peer).unwrap();
                assert_eq!(ctx.gpus.mesh_output_owner(), Some(0));
            }
            LANE_SYNC_PROBE.set(Some(Err("injected sync failure".into())));
            assert!(ctx.step_windows(&[]).is_err());
            if let Some(error) = ctx.runner.quarantined() {
                poisoned = true;
                let _ = error;
            } else {
                panic!("expected quarantine after injected sync failure");
            }
            assert!(poisoned);
            assert!(ctx.gpus.devices[0]
                .zeros(&[1], rdna_compute::DType::F32)
                .is_err());
        }

        #[test]
        fn peer_wait_after_budget_refusal_precedes_start_only_for_a_lone_cold_prompt() {
            use std::sync::mpsc::{sync_channel, SyncSender};

            struct RecordStart {
                wire: Vec<u8>,
                tx: SyncSender<DaemonMsg>,
                arrival: Option<DaemonMsg>,
                received_at_start: Option<bool>,
            }

            impl Write for RecordStart {
                fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                    self.wire.extend_from_slice(bytes);
                    if self.wire.ends_with(b"\n") {
                        let events = lines(&self.wire);
                        match events.last().unwrap()["type"].as_str() {
                            Some("error") => {
                                self.tx.try_send(self.arrival.take().unwrap()).unwrap()
                            }
                            Some("gen_start") if self.received_at_start.is_none() => {
                                // The one-slot channel has room only after the peer wait.
                                let probe =
                                    DaemonMsg::Regular(serde_json::json!({"type": "unload"}));
                                self.received_at_start = Some(self.tx.try_send(probe).is_ok());
                            }
                            _ => {}
                        }
                    }
                    Ok(bytes.len())
                }

                fn flush(&mut self) -> std::io::Result<()> {
                    Ok(())
                }
            }

            let _guard = crate::ar::generation_test_lock();
            for (attempt, warm, queued, waits) in [
                (1, false, false, true),
                (2, true, false, false),
                (3, false, true, false),
            ] {
                let mut model = stub_load();
                let mut driver = qwen_driver();
                driver.lives.push(None);
                let mut sched = ContinuousBatchScheduler::new(2, 128);
                let (tx, rx) = sync_channel(1);
                let mut inbox = DaemonInbox::new(rx);
                let request = |id: &str, max_tokens: usize| generate(id, attempt, max_tokens);
                if queued {
                    inbox.push_front(request("queued", 1));
                }
                inbox.push_front(request("second", 1));
                inbox.push_front(request("refused", 128));
                let mut out = RecordStart {
                    wire: Vec::new(),
                    tx,
                    arrival: Some(request("third", 1)),
                    received_at_start: None,
                };
                let records = [LaneRecord {
                    tag: 7,
                    tokens: vec![0],
                    required: 1,
                    prompt_len: 0,
                    media: hipfire_runtime::vision::MediaIdentity::empty(),
                }];
                let mut peer = PeerWait {
                    records: if warm { &records } else { &[] },
                    joint_rows: &|_| 128,
                    received: None,
                };
                driver
                    .arrivals(
                        &mut sched,
                        &mut model,
                        &mut out,
                        &mut inbox,
                        Some(&mut peer),
                    )
                    .unwrap();
                let events = lines(&out.wire);
                assert_eq!(events[0]["class"], "context_length", "{events:?}");
                assert_eq!(events[0]["id"], "refused");
                assert_eq!(
                    events.len(),
                    2 + usize::from(queued),
                    "attempt {attempt}: {events:?}, active={} queued={:?}",
                    sched.active_count(),
                    sched.inbox
                );
                assert_eq!(events[1]["id"], "second");
                assert_eq!(
                    out.received_at_start,
                    Some(waits),
                    "warm={warm} queued={queued}"
                );
                if waits {
                    // A later barrier must not block the peer that arrived first.
                    let later = inbox.try_recv().unwrap();
                    inbox.push_front(later);
                }
                assert_eq!(peer.requeue(&mut inbox), waits);
                if waits {
                    driver
                        .arrivals(&mut sched, &mut model, &mut out, &mut inbox, None)
                        .unwrap();
                    assert_eq!(driver.lives[1].as_ref().unwrap().key.id, "third");
                    assert!(matches!(
                        inbox.try_recv(),
                        Ok(DaemonMsg::Regular(msg)) if msg["type"] == "unload"
                    ));
                } else {
                    let DaemonMsg::RegularWithAdmission(_, admission) = inbox.try_recv().unwrap()
                    else {
                        panic!()
                    };
                    assert!(batch_clear_terminal_at_generation(
                        "third", attempt, admission
                    ));
                }
                assert_eq!(sched.active_count(), if warm { 1 } else { 2 });
                for (idx, live) in driver.lives.iter().enumerate() {
                    if let Some(live) = live {
                        assert!(sched.abort_lane(idx, &live.key, live.admission));
                    }
                }
            }
        }
    }

    #[test]
    fn dynamic_budget_does_not_require_mixed_lanes_or_a_family_grid() {
        use lane_admission::StubModel;

        let mut sched = ContinuousBatchScheduler::new(4, 4096);
        let mut opted = StubModel {
            has_mesh: true,
            bounds: Some((64, 256)),
            supports_mixed: true,
            admits_mixed: true,
        };
        assert!(supports_mixed_for_state(
            GenerationRoute::Gemma4Ar,
            &mut opted,
            false
        ));
        assert!(!supports_mixed_for_state(
            GenerationRoute::Gemma4Ar,
            &mut opted,
            true
        ));
        assert!(!supports_mixed_for_state(
            GenerationRoute::Deepseek4Ar,
            &mut opted,
            false
        ));

        // Only a family with this grid uses the 192-row probe.
        use hipfire_config::LaneRowExact::{Greedy, GreedySeeded, Off};
        for (mode, expected) in [(Off, 192), (Greedy, 4096), (GreedySeeded, 4096)] {
            assert_eq!(
                prompt_row_budget_for_state(
                    GenerationRoute::Gemma4Ar,
                    &mut opted,
                    &mut sched,
                    4096,
                    false,
                    4,
                    0,
                    220,
                    mode,
                ),
                expected,
                "{mode:?}"
            );
        }
        let mut non_opted = StubModel {
            has_mesh: true,
            bounds: None,
            supports_mixed: false,
            admits_mixed: true,
        };
        assert!(!supports_mixed_for_state(
            GenerationRoute::Qwen4Ar,
            &mut non_opted,
            false
        ));
        for route in [
            GenerationRoute::Qwen4Ar,
            GenerationRoute::Deepseek4Ar,
            GenerationRoute::MiniMaxAr,
        ] {
            non_opted.has_mesh = route != GenerationRoute::Deepseek4Ar;
            let mut sched = ContinuousBatchScheduler::new(4, 4096);
            let mut choose = |sched: &mut ContinuousBatchScheduler, target, exact| {
                prompt_row_budget_for_state(
                    route,
                    &mut non_opted,
                    sched,
                    4096,
                    false,
                    4,
                    0,
                    target,
                    exact,
                )
            };
            sched.prompt_budget.observe_decode(4, 20.0);
            sched
                .prompt_budget
                .observe_prefill(false, 4, 1024, 1049.0, 1);
            let slow = choose(&mut sched, 220, Off);
            assert!((1..256).contains(&slow), "{route:?}: {slow}");
            assert!(choose(&mut sched, 600, Off) > 256);
            let rows = choose(&mut sched, 1, Off);
            assert!((1..4096).contains(&rows), "{route:?}: {rows}");
            assert_eq!(choose(&mut sched, 0, Off), 4096);
            for mode in [Greedy, GreedySeeded] {
                for target in [20, 220] {
                    assert_eq!(choose(&mut sched, target, mode), 4096, "{route:?}");
                }
            }
        }
        // Exact / non-admitting lanes decline mixed execution.
        let mut exact_lanes = StubModel {
            has_mesh: true,
            bounds: Some((64, 256)),
            supports_mixed: true,
            admits_mixed: false,
        };
        assert!(!supports_mixed_for_state(
            GenerationRoute::Gemma4Ar,
            &mut exact_lanes,
            false
        ));
    }

    #[test]
    fn lfm2_and_minimax_spec_gate_allows_greedy_ngram_only() {
        for route in [GenerationRoute::LfmSpec, GenerationRoute::MiniMaxSpec] {
            assert!(ngram_only_spec_gate(route, "ngram", 0.0).is_ok());
            assert!(ngram_only_spec_gate(route, "ngram", 0.7).is_err());
            assert!(ngram_only_spec_gate(route, "dflash2", 0.0).is_err());
        }
        assert!(ngram_only_spec_gate(GenerationRoute::Qwen4Spec, "dflash2", 0.7).is_ok());
    }

    #[test]
    fn inkling_speculative_matches_singleton_admission_and_declines() {
        struct Drafter {
            requires_greedy: bool,
        }

        impl Speculator for Drafter {
            fn prefill(
                &mut self,
                _: &mut rdna_compute::Gpu,
                _: &mut dyn hipfire_runtime::spec::SpecTarget,
                _: &[u32],
                _: &[u32],
                _: usize,
                _: bool,
                _: Option<usize>,
                _: &dyn Fn() -> bool,
            ) -> Result<hipfire_runtime::spec::PrefillOutcome, String> {
                unreachable!()
            }

            fn step(
                &mut self,
                _: &mut rdna_compute::Gpu,
                _: &mut dyn hipfire_runtime::spec::SpecTarget,
                _: usize,
                _: u32,
                _: &[u32],
                _: Option<&mut dyn hipfire_runtime::spec::SpecGrammar>,
                _: f32,
                _: usize,
            ) -> Result<hipfire_runtime::spec::SpecStep, String> {
                unreachable!()
            }

            fn reset(&mut self, _: &mut rdna_compute::Gpu) -> Result<(), String> {
                unreachable!()
            }

            fn block_size(&self) -> usize {
                4
            }

            fn ctx_capacity(&self) -> usize {
                4096
            }

            fn name(&self) -> &'static str {
                "dspark"
            }

            fn requires_greedy(&self) -> bool {
                self.requires_greedy
            }

            fn free(self: Box<Self>, _: &mut rdna_compute::Gpu) {}
        }

        let model = LoadedModel::skeleton(
            hipfire_arch_inkling2::ARCH_ID,
            Tokenizer::from_hf_json(r#"{"model":{"type":"BPE","vocab":{"x":0},"merges":[]}}"#)
                .expect("test tokenizer"),
            4096,
            4096,
            String::new(),
            None,
            None,
        );
        let select = |sampler: &SamplerConfig,
                      prompt_len: usize,
                      budget: usize,
                      drafter: &dyn Speculator| {
            speculative(
                &model,
                GenerationRoute::InklingAr,
                None,
                sampler,
                17,
                prompt_len,
                budget,
                false,
                false,
                "gfx1151",
                Some(drafter),
                0.0,
            )
        };
        let dspark = Drafter {
            requires_greedy: false,
        };
        let neutral = SamplerConfig {
            repeat_window: 64,
            ..SamplerConfig::greedy()
        };
        let request = match select(&neutral, 8, 16, &dspark) {
            Ok(request) => request,
            Err(reason) => panic!("greedy Inkling DSpark declined: {reason:?}"),
        };
        assert_eq!(request.config.rng_seed, 17);

        let penalized = SamplerConfig {
            repeat_penalty: 1.2,
            repeat_window: 64,
            ..SamplerConfig::greedy()
        };
        assert_eq!(
            select(&penalized, 8, 16, &dspark)
                .err()
                .flatten()
                .as_deref(),
            Some(
                "repeat/presence/frequency penalties at temperature 0 (the greedy DSpark verify reproduces the unpenalized argmax only)"
            )
        );

        let greedy_drafter = Drafter {
            requires_greedy: true,
        };
        let sampled = SamplerConfig {
            temperature: 0.7,
            ..SamplerConfig::greedy()
        };
        assert_eq!(
            select(&sampled, 8, 16, &greedy_drafter)
                .err()
                .flatten()
                .as_deref(),
            Some("temperature > 0 (the attached draft does not verify sampled turns)")
        );
        assert_eq!(
            select(&neutral, 4000, 96, &dspark)
                .err()
                .flatten()
                .as_deref(),
            Some("the speculative request may reach the last context row")
        );
    }

    fn inkling_load(drafter: bool) -> LoadedModel {
        let tokenizer =
            Tokenizer::from_hf_json(r#"{"model":{"type":"BPE","vocab":{"x":0},"merges":[]}}"#)
                .unwrap();
        let mut m = LoadedModel::skeleton(0, tokenizer, 4096, 4096, String::new(), None, None);
        if drafter {
            m.speculator = Some(Box::new(NoDrafter));
        }
        m
    }

    fn inkling_lane_budget(
        m: &LoadedModel,
        running: Option<&dyn Speculator>,
        fit: bool,
        prompt: usize,
        requested: usize,
    ) -> Option<Result<usize, String>> {
        lane_budget(
            GenerationRoute::InklingAr,
            m,
            running,
            fit,
            prompt,
            requested,
        )
    }

    /// The lane admission of an Inkling-2 request serves exactly what its
    /// singleton serves. With a drafter (on the load, or held by a running
    /// speculative request), a request whose fitted budget may reach the last
    /// row goes to the singleton (legacy serves the whole budget or refuses);
    /// every other request keeps that budget in a lane. A load without a
    /// drafter keeps every request in a lane (the HIPF-574 context fit).
    #[test]
    fn inkling_lane_admission_serves_the_singleton_budget() {
        use crate::dense::{inkling_context_refusal, inkling_engine_turn_fits};
        let cap = 4096;
        let (attached, bare, held) = (inkling_load(true), inkling_load(false), NoDrafter);
        let held: Option<&dyn Speculator> = Some(&held);
        for fit in [false, true] {
            for (prompt, requested) in [
                (4000, 95),
                (4000, 96),
                (4000, 97),
                (4000, 4096),
                (4095, 1),
                (4095, 2),
                (3000, 96),
                (1, 4094),
                (1, 4095),
                (1, 4096),
                (100, 4096),
                // The fit's room boundary: no room left at cap - margin.
                (4031, 4096),
                (4032, 4096),
                (4032, 63),
                (4033, 4096),
            ] {
                // The singleton runs after the drain, with the drafter back on
                // the load: fit, refuse, then the engine or legacy.
                let budget = fit_max_tokens_if(fit, requested, prompt, cap);
                let refused = inkling_context_refusal(prompt, budget, cap).is_some();
                let engine = inkling_engine_turn_fits(&attached, None, prompt, budget);
                for (m, running) in [(&attached, None), (&bare, held)] {
                    let case = format!("fit={fit} {prompt}/{requested} held={}", running.is_some());
                    match inkling_lane_budget(m, running, fit, prompt, requested) {
                        None => assert!(refused || !engine, "{case}"),
                        Some(lane) => {
                            assert!(!refused && engine, "{case}");
                            assert_eq!(lane, Ok(budget), "{case}");
                        }
                    }
                }
                let lane =
                    admit_lane_budget(GenerationRoute::InklingAr, fit, prompt, requested, cap, cap);
                assert_eq!(
                    inkling_lane_budget(&bare, None, fit, prompt, requested),
                    Some(lane),
                    "fit={fit} {prompt}/{requested} without a drafter"
                );
            }
        }
        // The edge, pinned apart from the helpers above.
        assert!(inkling_engine_turn_fits(&attached, None, 4000, 95));
        assert!(!inkling_engine_turn_fits(&attached, None, 4000, 96));
        assert!(!inkling_engine_turn_fits(&bare, held, 4000, 96));
        assert!(inkling_engine_turn_fits(&bare, None, 4095, 1));
        assert_eq!(
            inkling_lane_budget(&attached, None, false, 4000, 95),
            Some(Ok(95))
        );
        for (m, running) in [(&attached, None), (&bare, held)] {
            for (prompt, requested) in [(4000, 96), (4000, 97), (4095, 1)] {
                assert_eq!(
                    inkling_lane_budget(m, running, false, prompt, requested),
                    None
                );
            }
        }
        // An omitted `max_tokens` (the default 4096, fitted) stays in a lane.
        let room = cap - 100 - crate::common::FIT_MAX_TOKENS_MARGIN;
        assert_eq!(
            inkling_lane_budget(&attached, None, true, 100, 4096),
            Some(Ok(room))
        );
        assert_eq!(inkling_lane_budget(&attached, None, false, 100, 4096), None);
        // Without a drafter, the lane cuts the budget to its context fit.
        assert_eq!(
            inkling_lane_budget(&bare, None, false, 4000, 97),
            Some(Ok(95))
        );
        // Only Inkling-2 hands off: another route fits in its lane.
        assert_eq!(
            lane_budget(GenerationRoute::Qwen4Ar, &attached, None, false, 4000, 96),
            Some(admit_lane_budget(
                GenerationRoute::Qwen4Ar,
                false,
                4000,
                96,
                cap,
                cap
            ))
        );
    }

    #[test]
    fn raon_spec_request_uses_generated_only_penalties() {
        let model = LoadedModel::skeleton(
            hipfire_arch_raon::ARCH_ID,
            Tokenizer::from_hf_json(r#"{"model":{"type":"BPE","vocab":{"x":0},"merges":[]}}"#)
                .expect("test tokenizer"),
            4096,
            4096,
            String::new(),
            None,
            None,
        );
        let sampler = SamplerConfig {
            temperature: 0.7,
            top_p: 0.9,
            repeat_penalty: 1.0,
            repeat_window: 64,
            presence_penalty: 0.25,
            frequency_penalty: 0.0,
            blocked_tokens: Vec::new(),
            top_k: Some(17),
            min_p: Some(0.05),
        };
        let drafter = NoDrafter;
        let spec = speculative(
            &model,
            GenerationRoute::RaonSpec,
            None,
            &sampler,
            7,
            8,
            16,
            false,
            false,
            "gfx1151",
            Some(&drafter),
            0.0,
        )
        .expect("Raon speculative route");

        assert_eq!(spec.config.top_k, Some(17));
        assert_eq!(spec.config.presence_penalty, 0.25);
        assert!(spec.config.penalty_generated_only);
    }
}
