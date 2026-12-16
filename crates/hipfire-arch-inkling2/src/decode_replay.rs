// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! HIP-graph ([`DecodeGraph`]) and retained-PM4 ([`DecodePm4`]) executors over
//! the frozen one-row decode body (dev ruler / oracle comparators; no product
//! wiring).
//!
//! [`DecodePm4`] drives the primary `gpu.replay` manually: a real eager warm
//! token, then one recording token (ordinary HIP while the recorder is open,
//! the whole 1,024-launch body in one tape, head and softcap included), seal,
//! `prepare_pm4_prefix` with the record count equal to the body count, and
//! every later matching step is stage (ordered, blocking), one
//! `replay_pm4_routed_checked` (waited to retirement), finish (D2H + commit).
//! No patching; default wait/acquire policy.
//!
//! The graph records [`crate::decode_step::enqueue_decode_body`] only, the
//! launch DAG between the one H2D staging copy and the one D2H logits read.
//! Staging, host validation and the commit (`finish_decode_step`) stay outside
//! it, so a replayed token is: plan, stage, `hipGraphLaunch`, finish.
//!
//! ```text
//! key == active key           plan, stage, graph launch, finish            (Replay)
//! otherwise                   destroy the old graph (quiesced first), run the
//!                             step eagerly (stage, body, finish: a real
//!                             token), then capture the body for this key
//!                             (capture executes nothing)                   (EagerCaptured)
//! capture refused / census    the step's logits and commit stand; sticky
//! mismatch                    eager fallback with a reason                 (Eager(CaptureFailed))
//! ```
//!
//! One active graph per executor (= per load): no per-bucket cache. The key is
//! [`DecodeStepKey`] plus a fingerprint of every address a kernarg blob bakes
//! (arena, FA2 partials, conv, K/V planes, the shared scratch the body
//! touches), so a moved pointee can never be replayed even when the epoch and
//! generation did not change. The kernarg blobs are graph-owned
//! (`GraphState::ar_forward_blobs`, moved out of the shared capture scratch at
//! `end_graph_capture`). Replay runs only on the owned stream and is refused
//! inside a foreign capture or an active retained recorder.
//!
//! Failure policy: a refusal before submission (validation, staging) leaves
//! everything untouched and keeps the graph. A capture that fails after the
//! eager warm token returns that token once and goes sticky-eager (not cleared
//! by a bucket change or a reset; only a new executor, i.e. a new load, clears
//! it). A failure after the graph launch began poisons the executor (sticky)
//! and is returned to the caller, which owns rollback; the same token is never
//! retried eagerly against partially changed state.

use crate::arch_model::Inkling2Bundle;
use crate::config::Inkling2Config;
use crate::decode_step::{
    check_taps_dst, copy_decode_taps_out, enqueue_decode_body, ensure_decode_arena,
    ensure_decode_taps, finish_decode_step, forward_decode_frozen, forward_decode_frozen_impl,
    plan_decode_step, plan_decode_step_with, stage_decode_input, DecodeArena, DecodeStepKey,
    DecodeStepPlan,
};
use crate::gpu::{DecodeHealth, Inkling2GpuState, Inkling2GpuWeights};
use crate::window_replay::{WindowExec, WindowExecOutcome, WindowKey};
use hip_bridge::memory_effects;
use rdna_compute::replay::{ReplayBackendRequest, ReplayQuiescence, ReplayState};
use rdna_compute::{Gpu, GpuTensor};
use std::collections::BTreeSet;
use std::time::Instant;

/// Why a step ran eagerly instead of through the graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EagerWhy {
    /// The executor was built disabled (the dev opt-in was not given).
    Disabled,
    /// An earlier capture/launch failed; the reason is the first failure.
    Sticky(String),
    /// This step's own capture failed or its census disagreed with the eager
    /// step's (the step itself is a valid eager token).
    CaptureFailed(String),
}

/// What one [`DecodeGraph::forward`] call executed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StepRoute {
    /// Frozen eager step, no graph involved.
    Eager(EagerWhy),
    /// Eager step (the real token of a new key), then the body was captured for
    /// the key; the next matching step replays.
    EagerCaptured,
    /// Stage, one graph launch, finish.
    Replay,
}

#[derive(Clone, Debug)]
pub struct StepReport {
    pub route: StepRoute,
    /// Wall time of the capture + instantiate, inside this call, after the
    /// eager token was committed (0 unless `route == EagerCaptured`).
    pub capture_ns: u64,
}

/// Cumulative executor counters (a new executor starts at zero).
#[derive(Clone, Debug, Default)]
pub struct GraphStats {
    pub eager_steps: u64,
    pub replays: u64,
    pub captures: u64,
    pub capture_failures: u64,
    /// Graphs destroyed on a key change / release.
    pub destroys: u64,
    pub total_capture_ns: u64,
    pub last_capture_ns: u64,
    /// Kernel nodes of the active (or last captured) graph = graph-owned
    /// kernarg blobs = launches observed while recording.
    pub nodes: usize,
    /// Body launches of the eager step that preceded the last capture.
    pub eager_launches: u64,
    /// `hipGraphLaunch` calls issued by this executor.
    pub graph_launches: u64,
}

struct Active {
    key: DecodeStepKey,
    layout: u64,
}

/// The single-active-graph executor of one load.
pub struct DecodeGraph {
    enabled: bool,
    active: Option<Active>,
    sticky: Option<String>,
    stats: GraphStats,
}

/// The dev opt-in of the ruler: an explicit `HIPFIRE_GRAPH=1` with the AR graph
/// not switched off (`HIPFIRE_AR_GRAPH`, default on). The executor itself never
/// reads the environment; the ruler passes this to [`DecodeGraph::new`].
pub fn graph_dev_opt_in(gpu: &Gpu) -> bool {
    gpu.flags.graph_forward == Some(true) && gpu.flags.graph_ar
}

impl DecodeGraph {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            active: None,
            sticky: None,
            stats: GraphStats::default(),
        }
    }

    pub fn stats(&self) -> &GraphStats {
        &self.stats
    }

    /// The first failure that made this executor eager for the rest of the load.
    pub fn sticky_reason(&self) -> Option<&str> {
        self.sticky.as_deref()
    }

    /// Key of the active graph, if one is held.
    pub fn active_key(&self) -> Option<&DecodeStepKey> {
        self.active.as_ref().map(|a| &a.key)
    }

    /// Quiesce the owned stream, then destroy the active graph and its blobs.
    /// If quiescence cannot be proven the graph is kept (never freed under
    /// possibly running work) and the executor goes sticky.
    pub fn release(&mut self, gpu: &mut Gpu) -> Result<(), String> {
        if self.active.is_none() {
            return Ok(());
        }
        if let Err(e) = quiesce(gpu) {
            self.go_sticky(format!("quiesce before destroy failed: {e}"));
            return Err(format!(
                "inkling2 graph: quiesce before destroy failed: {e}"
            ));
        }
        gpu.graphs.drop_captured_graph(&gpu.hip, gpu.device_id);
        self.active = None;
        self.stats.destroys += 1;
        Ok(())
    }

    fn go_sticky(&mut self, reason: String) {
        if self.sticky.is_none() {
            self.sticky = Some(reason);
        }
    }

    /// One decode step at `pos` for `token_id`; the logits land in `logits` and
    /// the host tags/cursors commit exactly as the frozen eager step does.
    pub fn forward(
        &mut self,
        bundle: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        token_id: u32,
        pos: usize,
        logits: &mut Vec<f32>,
    ) -> Result<StepReport, String> {
        bundle.check_decode_health()?;
        refuse_foreign(gpu)?;
        if let Some(why) = self.eager_reason() {
            forward_decode_frozen(bundle, gpu, token_id, pos, logits)?;
            self.stats.eager_steps += 1;
            return Ok(StepReport {
                route: StepRoute::Eager(why),
                capture_ns: 0,
            });
        }
        ensure_decode_arena(gpu, bundle)?;
        gpu.ensure_capture_stream()
            .map_err(|e| format!("inkling2 graph: owned stream: {e:?}"))?;
        let plan = plan_decode_step(bundle, gpu, pos)?;
        let layout = layout_fingerprint(bundle, gpu, false)?;
        // The Gpu-level graph can be dropped under the executor (fail-closed
        // rollback / daemon invalidation): a missing exec is a miss, never a
        // launch of a graph that no longer exists.
        let hit = self
            .active
            .as_ref()
            .map(|a| a.key == plan.key && a.layout == layout && gpu.graphs.graph_exec.is_some());
        let retained = match hit {
            Some(true) => true,
            Some(false) => {
                self.release(gpu)?;
                false
            }
            None => false,
        };
        if retained {
            return self.replay_step(bundle, gpu, token_id, pos, logits);
        }
        // New key: the real token runs eagerly (it also resolves every lazily
        // built module and scratch), then the body is captured for the key.
        let fx0 = memory_effects::snapshot();
        forward_decode_frozen(bundle, gpu, token_id, pos, logits)?;
        let eager_launches = memory_effects::snapshot().since(fx0).launches;
        self.stats.eager_steps += 1;
        let t0 = Instant::now();
        match self.capture(bundle, gpu, &plan.key, eager_launches) {
            Ok(()) => {
                let ns = t0.elapsed().as_nanos() as u64;
                self.stats.captures += 1;
                self.stats.last_capture_ns = ns;
                self.stats.total_capture_ns += ns;
                self.stats.eager_launches = eager_launches;
                self.active = Some(Active {
                    key: plan.key,
                    layout,
                });
                Ok(StepReport {
                    route: StepRoute::EagerCaptured,
                    capture_ns: ns,
                })
            }
            Err(reason) => {
                self.stats.capture_failures += 1;
                self.go_sticky(reason.clone());
                Ok(StepReport {
                    route: StepRoute::Eager(EagerWhy::CaptureFailed(reason)),
                    capture_ns: 0,
                })
            }
        }
    }

    fn eager_reason(&self) -> Option<EagerWhy> {
        if !self.enabled {
            Some(EagerWhy::Disabled)
        } else {
            self.sticky.clone().map(EagerWhy::Sticky)
        }
    }

    /// Stage (outside the graph), launch the retained graph, finish.
    fn replay_step(
        &mut self,
        bundle: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        token_id: u32,
        pos: usize,
        logits: &mut Vec<f32>,
    ) -> Result<StepReport, String> {
        let pos32 =
            u32::try_from(pos).map_err(|_| "inkling2 graph: pos exceeds u32".to_string())?;
        let gw = bundle
            .gpu_weights
            .as_ref()
            .ok_or("inkling2 graph: no gpu weights")?;
        // A token the stage would refuse on the host is a pre-stage refusal:
        // nothing has run and the state stays usable.
        gw.embed_packed.check_token(token_id)?;
        let gs = bundle
            .gpu_state
            .as_mut()
            .ok_or("inkling2 graph: no gpu state")?;
        let mut arena = gs
            .decode_arena
            .take()
            .ok_or("inkling2 graph: no decode arena")?;
        // Staging is a refusal point: nothing has been submitted if it fails.
        if let Err(e) = stage_decode_input(gpu, gw, &mut arena, token_id, pos32) {
            gs.decode_arena = Some(arena);
            latch_after_stage_failure(gpu, gs, &format!("graph stage failed: {e}"));
            return Err(e);
        }
        let launched = (|| {
            let stream = gpu
                .active_stream
                .as_ref()
                .ok_or("inkling2 graph: owned stream vanished")?;
            gpu.graphs
                .graph_launch(&gpu.hip, gpu.device_id, stream)
                .map_err(|e| format!("inkling2 graph: launch: {e:?}"))?;
            Ok::<(), String>(())
        })();
        let r = match launched {
            Ok(()) => {
                self.stats.graph_launches += 1;
                finish_decode_step(gpu, gs, &arena, pos, logits)
            }
            Err(e) => Err(e),
        };
        gs.decode_arena = Some(arena);
        match r {
            Ok(()) => {
                self.stats.replays += 1;
                Ok(StepReport {
                    route: StepRoute::Replay,
                    capture_ns: 0,
                })
            }
            Err(e) => {
                // Execution began: the turn is invalid, no eager retry. Drain
                // the stream, drop the graph, stay eager, and latch the state:
                // no second step may run on this prefix.
                let why = format!("graph replay failed: {e}");
                self.go_sticky(why.clone());
                match self.release(gpu) {
                    Ok(()) => gs.latch_decode_needs_reset(why),
                    Err(rel) => gs.latch_decode_quarantined(format!("{why}; {rel}")),
                }
                Err(e)
            }
        }
    }

    /// Record the body for `key`. Capture executes nothing, so the arena,
    /// state and host cursors are exactly as the eager token left them.
    fn capture(
        &mut self,
        bundle: &Inkling2Bundle,
        gpu: &mut Gpu,
        key: &DecodeStepKey,
        eager_launches: u64,
    ) -> Result<(), String> {
        let gw = bundle.gpu_weights.as_ref().ok_or("no gpu weights")?;
        let gs = bundle.gpu_state.as_ref().ok_or("no gpu state")?;
        let arena = gs.decode_arena.as_ref().ok_or("no decode arena")?;
        let plan = crate::decode_step::DecodeStepPlan { key: key.clone() };
        quiesce(gpu).map_err(|e| format!("quiesce before capture: {e}"))?;
        gpu.graphs.drop_captured_graph(&gpu.hip, gpu.device_id);
        {
            let stream = gpu.active_stream.as_ref().ok_or("no owned stream")?;
            gpu.graphs
                .begin_graph_capture(&gpu.hip, gpu.device_id, stream)
                .map_err(|e| format!("begin capture: {e:?}"))?;
        }
        let fx0 = memory_effects::snapshot();
        let body = enqueue_decode_body(gpu, &bundle.config, gw, gs, arena, &plan);
        let fx = memory_effects::snapshot().since(fx0);
        if let Err(e) = body {
            self.abort_capture(gpu);
            return Err(format!("recording the body: {e}"));
        }
        {
            let stream = gpu.active_stream.as_ref().ok_or("no owned stream")?;
            if let Err(e) = gpu
                .graphs
                .end_graph_capture(&gpu.hip, gpu.device_id, stream)
            {
                self.abort_capture(gpu);
                return Err(format!("end capture / instantiate: {e:?}"));
            }
        }
        let nodes = gpu.graphs.ar_forward_blobs.len();
        // Every node a kernel launch carrying graph-owned bytes; no copy, memset
        // or readback inside; the count equals the eager step's launches.
        let ok = fx.launches as usize == nodes
            && fx.launches == eager_launches
            && (fx.htod, fx.dtod, fx.dtoh, fx.memset) == (0, 0, 0, 0);
        self.stats.nodes = nodes;
        if !ok {
            gpu.graphs.drop_captured_graph(&gpu.hip, gpu.device_id);
            return Err(format!(
                "capture census: recorded launches {} / graph-owned blobs {nodes} / eager launches {eager_launches} / effects {fx:?}",
                fx.launches
            ));
        }
        Ok(())
    }

    fn abort_capture(&mut self, gpu: &mut Gpu) {
        if let Some(stream) = gpu.active_stream.as_ref() {
            gpu.graphs
                .abort_graph_capture(&gpu.hip, gpu.device_id, stream);
        }
        gpu.graphs.drop_captured_graph(&gpu.hip, gpu.device_id);
    }
}

/// Drain the owned stream (the quiesce a graph needs before it is destroyed or
/// re-recorded).
pub(crate) fn quiesce(gpu: &Gpu) -> Result<(), String> {
    match gpu.active_stream.as_ref() {
        Some(s) => gpu.hip.stream_synchronize(s).map_err(|e| format!("{e:?}")),
        None => gpu.hip.device_synchronize().map_err(|e| format!("{e:?}")),
    }
}

/// A step failed at or after its stage: join the device, then latch the state.
/// A clean join means no work of this step is still running (`NeedsReset`); a
/// failed join means the device is unproven (`Quarantined`).
pub(crate) fn latch_after_stage_failure(gpu: &Gpu, gs: &mut Inkling2GpuState, why: &str) {
    match quiesce(gpu) {
        Ok(()) => gs.latch_decode_needs_reset(why),
        Err(e) => gs.latch_decode_quarantined(format!("{why}; join failed: {e}")),
    }
}

/// The decode health a failed retained replay leaves, from R's own quiescence
/// verdict. Only `Proven` (retirement observed) is recoverable by a reset;
/// every unproven value (`Unknown`, which also carries `RetirementUnobserved`)
/// is `Quarantined`. Exhaustive on purpose: a new variant must be classified.
pub(crate) fn health_after_replay_failure(q: ReplayQuiescence) -> DecodeHealth {
    match q {
        ReplayQuiescence::Proven => DecodeHealth::NeedsReset,
        ReplayQuiescence::Unknown => DecodeHealth::Quarantined,
    }
}

/// Replay runs only on the owned stream and never inside somebody else's
/// capture or an active retained recorder/replay.
fn refuse_foreign(gpu: &Gpu) -> Result<(), String> {
    if gpu.graphs.capture_mode {
        return Err("inkling2 graph: refused inside a foreign graph capture".into());
    }
    if gpu.replay.is_recording() || gpu.replay.is_enabled() {
        return Err(
            "inkling2 graph: refused while the retained replay controller is active".into(),
        );
    }
    if let Some(s) = gpu.active_stream.as_ref() {
        if gpu
            .hip
            .stream_is_capturing(s)
            .map_err(|e| format!("inkling2 graph: capture status: {e:?}"))?
        {
            return Err("inkling2 graph: refused on a stream that is capturing".into());
        }
    }
    Ok(())
}

/// Fold of every address a recorded kernarg blob can name: the arena slab, the
/// FA2 partition scratch, every conv history and K/V plane, and the shared
/// scratch the body touches. A pointee that moved changes it.
fn layout_fingerprint(bundle: &Inkling2Bundle, gpu: &Gpu, tapped: bool) -> Result<u64, String> {
    let gs: &Inkling2GpuState = bundle
        .gpu_state
        .as_ref()
        .ok_or("inkling2 graph: no gpu state")?;
    let arena = gs
        .decode_arena
        .as_ref()
        .ok_or("inkling2 graph: no decode arena")?;
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut fold = |p: usize| {
        h = (h.rotate_left(5) ^ p as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
    };
    fold(arena.base_ptr());
    fold(gs.fa2_lse.buf.as_ptr() as usize);
    fold(gs.fa2_oacc.buf.as_ptr() as usize);
    for c in &gs.conv {
        fold(c.buf.as_ptr() as usize);
    }
    for (k, v) in gs.k_cache.iter().zip(&gs.v_cache) {
        for t in k.iter().chain(v) {
            fold(t.buf.as_ptr() as usize);
        }
    }
    if gs.kv_codec.is_q8() {
        // The Q8 body names a different plane shape (one byte plane per
        // visit and side); F16 loads keep their fingerprint unchanged.
        fold(0x5138_4b56);
    }
    fold_shared_scratch(gpu, &mut fold);
    if tapped {
        // The tapped tape also names the load's tap row.
        fold(arena.taps().map_or(0, |t| t.buf.as_ptr() as usize));
    }
    Ok(h)
}

/// Fold of the shared scratch every Inkling-2 body bakes (the INT8 MMQ
/// activation scratch, the MQ signs and rotation row, and on gfx1100 /
/// gfx1151 the F16 conversion scratch). Shared by the one-row key's layout
/// fingerprint and the window executor's gpu-side fingerprint, so the two
/// can never disagree about which scratch a recorded blob names.
pub(crate) fn fold_shared_scratch(gpu: &Gpu, fold: &mut impl FnMut(usize)) {
    let sc = &gpu.scratch;
    let buf = |o: &Option<hip_bridge::DeviceBuffer>| o.as_ref().map_or(0, |b| b.as_ptr() as usize);
    let ten =
        |o: &Option<rdna_compute::GpuTensor>| o.as_ref().map_or(0, |t| t.buf.as_ptr() as usize);
    fold(buf(&sc.int8_mmq_x_scratch));
    fold(buf(&sc.int8_mmq_down_x_scratch));
    fold(ten(&sc.mq_signs1));
    fold(ten(&sc.mq_signs2));
    fold(ten(&sc.mq_x_rot));
    // gfx1100 / gfx1151: the router's F16 SET entry bakes the shared F16
    // conversion scratch (`gpu_prefill::router_rows`); the gfx1201 body never
    // bakes it, so its fingerprint is unchanged.
    if gpu.arch_caps.is_gfx1100() || gpu.arch_caps.is_gfx1151() {
        fold(buf(&sc.fp16_x_scratch));
    }
}

// ---------------------------------------------------------------------------
// Retained PM4 executor (S4 kill measurement; dev ruler / oracle, no product
// wiring)
// ---------------------------------------------------------------------------

/// Route-identity key the PM4 tape latches (`ReplayController::note_route_identity`):
/// the identity string folds the decode key, the layout fingerprint and the
/// arch, so a tape recorded for another owner/bucket/layout can never be
/// selected by an equal-looking key.
pub const PM4_ROUTE_KEY: u64 = 0x494e_4b32_5043_3031;

/// The dev opt-in of the ruler: `HIPFIRE_REPLAY_BACKEND=redline` with the PM4
/// transport on a gfx1201 or gfx1100 card. The executor never reads the
/// environment; the ruler passes this to [`DecodePm4::new`]. PM4 runs for
/// Inkling-2 on exact gfx1201 and gfx1100 only (the product default there too,
/// see `retained_default_qualified`);
/// gfx1151 is never opted in (see [`pm4_refusal`]).
pub fn pm4_dev_opt_in(gpu: &Gpu) -> bool {
    (gpu.arch_caps.is_gfx1201() || gpu.arch_caps.is_gfx1100())
        && gpu.replay.request() == ReplayBackendRequest::Auto
        && gpu.replay.uses_pm4_transport()
}

/// The named refusal of an explicit retained-replay (PM4) request on a card
/// where PM4 is not qualified for Inkling-2 (gfx1151 today; any arch other
/// than gfx1201 / gfx1100). The served step then runs the HIP graph and
/// reports it as the graph.
pub fn pm4_refusal(gpu: &Gpu) -> String {
    format!(
        "retained PM4 (HIPFIRE_REPLAY_BACKEND=redline, transport {}) is not qualified for Inkling-2 on {} (gfx1201 and gfx1100 explicit only); request refused",
        gpu.replay.transport_name(),
        gpu.arch
    )
}

/// What one [`DecodePm4::forward`] call executed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Pm4Route {
    /// Frozen eager step, nothing recorded.
    Eager(EagerWhy),
    /// The load's first step: a real eager token that resolves every lazily
    /// built module. Nothing is recorded.
    Warm,
    /// A real token run through ordinary HIP while the primary recorder was
    /// open, then the tape was sealed and prepared (next matching step replays).
    Recorded,
    /// Stage, one retained PM4 submission waited to retirement, finish.
    Replay,
}

#[derive(Clone, Debug)]
pub struct Pm4StepReport {
    pub route: Pm4Route,
    /// begin_capture .. finish_capture + HIP quiesce (0 unless `Recorded`).
    pub record_ns: u64,
    /// `prepare_pm4_prefix` (0 unless `Recorded`).
    pub prepare_ns: u64,
}

/// Cumulative executor counters (a new executor starts at zero).
#[derive(Clone, Debug, Default)]
pub struct Pm4Stats {
    pub eager_steps: u64,
    pub warm_steps: u64,
    pub recordings: u64,
    pub record_failures: u64,
    /// Tapes released on a key change / release.
    pub releases: u64,
    pub replays: u64,
    /// Exact recorded-HIP-blob oracle steps (proof only).
    pub blob_replays: u64,
    /// Recorded launches of the active (or last) tape == dispatches prepared.
    pub nodes: usize,
    pub unique_symbols: usize,
    /// Body launches of the warm eager step.
    pub eager_launches: u64,
    /// Body launches of the tapped identity's warm eager step.
    pub tapped_eager_launches: u64,
    /// Tapped-identity recordings and replays (also counted in `recordings`
    /// / `replays`).
    pub tapped_recordings: u64,
    pub tapped_replays: u64,
    pub last_record_ns: u64,
    pub last_prepare_ns: u64,
    pub total_record_ns: u64,
    pub total_prepare_ns: u64,
    pub command_dwords: u32,
    pub queue_id: u64,
}

struct ActivePm4 {
    key: DecodeStepKey,
    layout: u64,
    identity: String,
    count: usize,
}

/// The single-active-tape PM4 executor of one load: the primary
/// `gpu.replay`, driven manually (`begin_capture` / `finish_capture` /
/// `prepare_pm4_prefix`), one complete body per tape (record count == body
/// count), default wait/acquire, no patching.
pub struct DecodePm4 {
    enabled: bool,
    /// Order staging/readback on the Gpu's owned stream (HIP side) instead of
    /// the blocking null-stream copies.
    stream_ordered: bool,
    active: Option<ActivePm4>,
    /// Per identity (`[untapped, tapped]`): the eager warm token ran.
    warmed: [bool; 2],
    sticky: Option<String>,
    quarantined: bool,
    stats: Pm4Stats,
    symbols: Vec<String>,
    /// Lab fault seam ([`Self::lab_plant_fault_after_stage`]).
    #[cfg(any(test, feature = "lab"))]
    planted_fault: Option<usize>,
}

impl DecodePm4 {
    pub fn new(enabled: bool, stream_ordered: bool) -> Self {
        Self {
            enabled,
            stream_ordered,
            active: None,
            warmed: [false; 2],
            sticky: None,
            quarantined: false,
            stats: Pm4Stats::default(),
            symbols: Vec::new(),
            #[cfg(any(test, feature = "lab"))]
            planted_fault: None,
        }
    }

    /// Lab fault seam: the next retained replay at `pos` fails after its input
    /// was staged (a wait error with `Proven` quiescence; nothing is
    /// submitted). One-shot. Not part of the product build.
    #[cfg(any(test, feature = "lab"))]
    pub fn lab_plant_fault_after_stage(&mut self, pos: usize) {
        self.planted_fault = Some(pos);
    }

    #[cfg(any(test, feature = "lab"))]
    fn take_planted_fault(&mut self, pos: usize) -> bool {
        if self.planted_fault == Some(pos) {
            self.planted_fault = None;
            true
        } else {
            false
        }
    }

    /// The load's eager warm token of this identity has run (`tapped`: the tapped identity): every lazily
    /// built module and scratch exists, so a plan can be collected without a module load.
    pub fn warmed(&self, tapped: bool) -> bool {
        self.warmed[usize::from(tapped)]
    }

    pub fn stats(&self) -> &Pm4Stats {
        &self.stats
    }

    pub fn sticky_reason(&self) -> Option<&str> {
        self.sticky.as_deref()
    }

    /// Retirement of a submission could not be proven: every owner the tape
    /// names must be treated as possibly in use; nothing is freed or reused.
    pub fn quarantined(&self) -> bool {
        self.quarantined
    }

    pub fn active_key(&self) -> Option<&DecodeStepKey> {
        self.active.as_ref().map(|a| &a.key)
    }

    /// Unique recorded kernel symbols of the active (or last) tape, sorted.
    pub fn recorded_symbols(&self) -> &[String] {
        &self.symbols
    }

    /// Prove the queue idle, then release the prepared route and re-arm the
    /// controller (same backend/transport). Quiescence that cannot be proven
    /// keeps the tape, quarantines the executor and returns `Err`.
    pub fn release(&mut self, gpu: &mut Gpu) -> Result<(), String> {
        if self.active.is_none() {
            return Ok(());
        }
        if let Err(e) = quiesce(gpu) {
            self.go_sticky(format!("quiesce before release failed: {e}"));
            self.quarantined = true;
            return Err(format!("inkling2 pm4: quiesce before release failed: {e}"));
        }
        if let Err(f) = gpu.replay.shutdown() {
            self.go_sticky(format!("shutdown failed: {}", f.error));
            if f.quiescence == ReplayQuiescence::Unknown {
                self.quarantined = true;
            }
            return Err(format!("inkling2 pm4: shutdown failed: {}", f.error));
        }
        gpu.replay.rearm_after_layout_growth();
        self.active = None;
        self.stats.releases += 1;
        Ok(())
    }

    fn go_sticky(&mut self, reason: String) {
        if self.sticky.is_none() {
            self.sticky = Some(reason);
        }
    }

    fn eager_reason(&self) -> Option<EagerWhy> {
        if !self.enabled {
            Some(EagerWhy::Disabled)
        } else {
            self.sticky.clone().map(EagerWhy::Sticky)
        }
    }

    fn hit(&self, gpu: &Gpu, key: &DecodeStepKey, layout: u64, identity: &str) -> Option<bool> {
        self.active.as_ref().map(|a| {
            a.key == *key
                && a.layout == layout
                && a.identity == identity
                && gpu.replay.state() == ReplayState::Ready
                && gpu.replay.prepared_pm4_plan_ready()
                && gpu.replay.route_identity(PM4_ROUTE_KEY) == Some(identity)
        })
    }

    fn preflight(&mut self, gpu: &mut Gpu) -> Result<(), String> {
        if self.quarantined {
            return Err("inkling2 pm4: executor quarantined (retirement unproven)".into());
        }
        if gpu.graphs.capture_mode {
            return Err("inkling2 pm4: refused inside a foreign graph capture".into());
        }
        if gpu.replay.is_recording() {
            return Err("inkling2 pm4: refused while a foreign recorder window is open".into());
        }
        if let Some(s) = gpu.active_stream.as_ref() {
            if gpu
                .hip
                .stream_is_capturing(s)
                .map_err(|e| format!("inkling2 pm4: capture status: {e:?}"))?
            {
                return Err("inkling2 pm4: refused on a stream that is capturing".into());
            }
        }
        if self.enabled && !pm4_dev_opt_in(gpu) {
            return Err(format!(
                "inkling2 pm4: needs HIPFIRE_REPLAY_BACKEND=redline HIPFIRE_REPLAY_TRANSPORT=pm4 on gfx1201 or gfx1100 (this device: {})",
                gpu.arch
            ));
        }
        if self.enabled && self.sticky.is_none() && gpu.replay.state() == ReplayState::Fallback {
            let why = gpu
                .replay
                .fallback_reason()
                .unwrap_or("unknown")
                .to_string();
            self.go_sticky(format!("replay controller poisoned: {why}"));
        }
        Ok(())
    }

    /// One decode step at `pos` for `token_id`; the logits land in `logits` and
    /// the host tags/cursors commit exactly as the frozen eager step does.
    pub fn forward(
        &mut self,
        bundle: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        token_id: u32,
        pos: usize,
        logits: &mut Vec<f32>,
    ) -> Result<Pm4StepReport, String> {
        self.forward_core(bundle, gpu, token_id, pos, logits, None)
    }

    /// [`Self::forward`] of the tapped identity: a separate retained tape
    /// (key `recipe.taps`, its own warm token and census) whose body also
    /// copies the DSpark taps into the load's tap row; `taps` (`[TAP_ROW]`
    /// F32) receives them after the step (outside the tape: its address is
    /// not stable). Logits and state are bitwise the untapped step's.
    pub fn forward_taps(
        &mut self,
        bundle: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        token_id: u32,
        pos: usize,
        logits: &mut Vec<f32>,
        taps: &GpuTensor,
    ) -> Result<Pm4StepReport, String> {
        self.forward_core(bundle, gpu, token_id, pos, logits, Some(taps))
    }

    fn forward_core(
        &mut self,
        bundle: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        token_id: u32,
        pos: usize,
        logits: &mut Vec<f32>,
        taps: Option<&GpuTensor>,
    ) -> Result<Pm4StepReport, String> {
        bundle.check_decode_health()?;
        if let Some(dst) = taps {
            check_taps_dst(dst)?;
        }
        let report = self.forward_step(bundle, gpu, token_id, pos, logits, taps.is_some())?;
        if let Some(dst) = taps {
            copy_decode_taps_out(gpu, bundle, dst)?;
        }
        Ok(report)
    }

    fn forward_step(
        &mut self,
        bundle: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        token_id: u32,
        pos: usize,
        logits: &mut Vec<f32>,
        tapped: bool,
    ) -> Result<Pm4StepReport, String> {
        self.preflight(gpu)?;
        if let Some(why) = self.eager_reason() {
            forward_decode_frozen_impl(bundle, gpu, token_id, pos, logits, tapped)?;
            self.stats.eager_steps += 1;
            return Ok(Pm4StepReport {
                route: Pm4Route::Eager(why),
                record_ns: 0,
                prepare_ns: 0,
            });
        }
        ensure_decode_arena(gpu, bundle)?;
        if tapped {
            ensure_decode_taps(gpu, bundle)?;
        }
        if self.stream_ordered {
            gpu.ensure_capture_stream()
                .map_err(|e| format!("inkling2 pm4: owned stream: {e:?}"))?;
        }
        let plan = plan_decode_step_with(bundle, gpu, pos, tapped)?;
        let layout = layout_fingerprint(bundle, gpu, tapped)?;
        let identity = route_identity(&plan.key, layout);
        match self.hit(gpu, &plan.key, layout, &identity) {
            Some(true) => return self.replay_step(bundle, gpu, token_id, pos, logits, false),
            Some(false) => self.release(gpu)?,
            None => {}
        }
        if !self.warmed[usize::from(tapped)] {
            // The first real token of this identity on a load runs eagerly (it
            // resolves every lazily built module and scratch) and is not
            // recorded; it also fixes this identity's launch census.
            let fx0 = memory_effects::snapshot();
            forward_decode_frozen_impl(bundle, gpu, token_id, pos, logits, tapped)?;
            let launches = memory_effects::snapshot().since(fx0).launches;
            if tapped {
                self.stats.tapped_eager_launches = launches;
            } else {
                self.stats.eager_launches = launches;
            }
            self.stats.eager_steps += 1;
            self.stats.warm_steps += 1;
            self.warmed[usize::from(tapped)] = true;
            return Ok(Pm4StepReport {
                route: Pm4Route::Warm,
                record_ns: 0,
                prepare_ns: 0,
            });
        }
        self.record_step(bundle, gpu, token_id, pos, logits, plan, layout, identity)
    }

    /// Proof arm: replay the exact recorded HIP launch blobs of the active
    /// tape (`replay_recorded_hip_prefix_at`), through the same stage and
    /// finish. Refuses unless a tape for this very key is held.
    pub fn forward_blob_oracle(
        &mut self,
        bundle: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        token_id: u32,
        pos: usize,
        logits: &mut Vec<f32>,
    ) -> Result<Pm4StepReport, String> {
        self.blob_oracle(bundle, gpu, token_id, pos, logits, None)
    }

    /// [`Self::forward_blob_oracle`] of the tapped tape (taps copied out of
    /// the load's tap row afterwards).
    pub fn forward_blob_oracle_taps(
        &mut self,
        bundle: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        token_id: u32,
        pos: usize,
        logits: &mut Vec<f32>,
        taps: &GpuTensor,
    ) -> Result<Pm4StepReport, String> {
        self.blob_oracle(bundle, gpu, token_id, pos, logits, Some(taps))
    }

    fn blob_oracle(
        &mut self,
        bundle: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        token_id: u32,
        pos: usize,
        logits: &mut Vec<f32>,
        taps: Option<&GpuTensor>,
    ) -> Result<Pm4StepReport, String> {
        bundle.check_decode_health()?;
        if let Some(dst) = taps {
            check_taps_dst(dst)?;
        }
        self.preflight(gpu)?;
        let tapped = taps.is_some();
        let plan = plan_decode_step_with(bundle, gpu, pos, tapped)?;
        let layout = layout_fingerprint(bundle, gpu, tapped)?;
        let identity = route_identity(&plan.key, layout);
        if self.hit(gpu, &plan.key, layout, &identity) != Some(true) {
            return Err("inkling2 pm4: the blob oracle needs a prepared tape for this key".into());
        }
        let report = self.replay_step(bundle, gpu, token_id, pos, logits, true)?;
        if let Some(dst) = taps {
            copy_decode_taps_out(gpu, bundle, dst)?;
        }
        Ok(report)
    }

    /// Stage, submit (PM4 queue waited to retirement, or the blob oracle on
    /// HIP), finish.
    fn replay_step(
        &mut self,
        bundle: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        token_id: u32,
        pos: usize,
        logits: &mut Vec<f32>,
        blob: bool,
    ) -> Result<Pm4StepReport, String> {
        let active = self.active.as_ref().ok_or("inkling2 pm4: no tape")?;
        let (count, tapped) = (active.count, active.key.recipe.taps);
        let pos32 = u32::try_from(pos).map_err(|_| "inkling2 pm4: pos exceeds u32".to_string())?;
        let gw = bundle
            .gpu_weights
            .as_ref()
            .ok_or("inkling2 pm4: no gpu weights")?;
        // A token the stage would refuse on the host is a pre-stage refusal:
        // nothing has run and the state stays usable.
        gw.embed_packed.check_token(token_id)?;
        let gs = bundle
            .gpu_state
            .as_mut()
            .ok_or("inkling2 pm4: no gpu state")?;
        let mut arena = gs
            .decode_arena
            .take()
            .ok_or("inkling2 pm4: no decode arena")?;
        // Staging is a refusal point: nothing has been submitted if it fails.
        if let Err(e) = stage_decode_input(gpu, gw, &mut arena, token_id, pos32) {
            gs.decode_arena = Some(arena);
            latch_after_stage_failure(gpu, gs, &format!("pm4 stage failed: {e}"));
            return Err(e);
        }
        // Verdict mechanism (c), host fault seam (compiled only under
        // `cfg(test)` / the `lab` feature; the product build has none): the
        // stage above ran and the replay fails as a wait error with `Proven`
        // quiescence, exactly as R reports a failed wait. Nothing is submitted.
        #[cfg(any(test, feature = "lab"))]
        let planted = self.take_planted_fault(pos);
        #[cfg(not(any(test, feature = "lab")))]
        let planted = false;
        let submitted: Result<(), (String, ReplayQuiescence)> = if planted {
            Err((
                format!("planted host fault after stage at pos {pos}"),
                ReplayQuiescence::Proven,
            ))
        } else if blob {
            gpu.replay_recorded_hip_prefix_at(count, pos).map_err(|e| {
                (
                    format!("recorded-blob replay: {e:?}"),
                    ReplayQuiescence::Unknown,
                )
            })
        } else {
            // SAFETY: the tape's allocations are owned by this load and the key,
            // layout fingerprint and route identity were just re-validated.
            unsafe { gpu.replay_pm4_routed_checked(pos) }.map_err(|f| (f.error, f.quiescence))
        };
        let r = match submitted {
            Ok(()) => match finish_decode_step(gpu, gs, &arena, pos, logits) {
                Ok(()) => Ok(()),
                Err(e) => {
                    // The wait succeeded; the readback (or the cursor check)
                    // failed: the state is written, nothing is committed.
                    latch_after_stage_failure(
                        gpu,
                        gs,
                        &format!("pm4 replay finish failed at pos {pos}: {e}"),
                    );
                    Err(e)
                }
            },
            Err((e, q)) => {
                // Execution may have begun: no commit, no retry. A blob failure
                // is only recoverable if the device drains.
                let q = if blob && quiesce(gpu).is_ok() {
                    ReplayQuiescence::Proven
                } else {
                    q
                };
                gpu.replay
                    .poison(format!("inkling2 pm4 replay failed: {e}"));
                self.go_sticky(format!("pm4 replay failed: {e}"));
                if q == ReplayQuiescence::Unknown {
                    self.quarantined = true;
                }
                let msg = format!("inkling2 pm4: replay at pos {pos} failed ({q:?}): {e}");
                // The state latches from R's `Quiescence` (that classification
                // is R's own and stays as it is): no second step may run on
                // this prefix. Unproven: no HIP call at all.
                match health_after_replay_failure(q) {
                    DecodeHealth::Quarantined => gs.latch_decode_quarantined(msg.clone()),
                    _ => latch_after_stage_failure(gpu, gs, &msg),
                }
                Err(msg)
            }
        };
        gs.decode_arena = Some(arena);
        match r {
            Ok(()) => {
                if blob {
                    self.stats.blob_replays += 1;
                } else {
                    self.stats.replays += 1;
                    if tapped {
                        self.stats.tapped_replays += 1;
                    }
                }
                Ok(Pm4StepReport {
                    route: Pm4Route::Replay,
                    record_ns: 0,
                    prepare_ns: 0,
                })
            }
            Err(e) => {
                self.go_sticky(format!("replay step failed: {e}"));
                Err(e)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn record_step(
        &mut self,
        bundle: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        token_id: u32,
        pos: usize,
        logits: &mut Vec<f32>,
        plan: DecodeStepPlan,
        layout: u64,
        identity: String,
    ) -> Result<Pm4StepReport, String> {
        let pos32 = u32::try_from(pos).map_err(|_| "inkling2 pm4: pos exceeds u32".to_string())?;
        let cfg = &bundle.config;
        let gw = bundle
            .gpu_weights
            .as_ref()
            .ok_or("inkling2 pm4: no gpu weights")?;
        let gs = bundle
            .gpu_state
            .as_mut()
            .ok_or("inkling2 pm4: no gpu state")?;
        let mut arena = gs
            .decode_arena
            .take()
            .ok_or("inkling2 pm4: no decode arena")?;
        let r = self.record_inner(
            gpu, cfg, gw, gs, &mut arena, token_id, pos, pos32, &plan, layout, identity, logits,
        );
        gs.decode_arena = Some(arena);
        r
    }

    #[allow(clippy::too_many_arguments)]
    fn record_inner(
        &mut self,
        gpu: &mut Gpu,
        cfg: &Inkling2Config,
        gw: &Inkling2GpuWeights,
        gs: &mut Inkling2GpuState,
        arena: &mut DecodeArena,
        token_id: u32,
        pos: usize,
        pos32: u32,
        plan: &DecodeStepPlan,
        layout: u64,
        identity: String,
        logits: &mut Vec<f32>,
    ) -> Result<Pm4StepReport, String> {
        // A token the stage would refuse on the host is a pre-stage refusal:
        // nothing has run and the state stays usable.
        gw.embed_packed.check_token(token_id)?;
        // Staging is outside the window (and a refusal point); a failure of its
        // H2D is after stage (the input record may be half written).
        if let Err(e) = stage_decode_input(gpu, gw, arena, token_id, pos32) {
            latch_after_stage_failure(gpu, gs, &format!("pm4 stage failed: {e}"));
            return Err(e);
        }
        let expected_launches = if plan.key.recipe.taps {
            self.stats.tapped_eager_launches
        } else {
            self.stats.eager_launches
        };
        let t0 = Instant::now();
        // Recorder refusals before the body ran: the step is still a valid
        // eager token; the route goes sticky eager.
        let open = gpu
            .replay
            .begin_capture()
            .map_err(|e| format!("begin_capture refused: {e}"))
            .and_then(|()| {
                gpu.replay.set_forward_eligible(true);
                gpu.replay.note_route_identity(PM4_ROUTE_KEY, &identity)
            });
        if let Err(reason) = open {
            gpu.replay.rearm_after_layout_growth();
            if let Err(e) = enqueue_decode_body(gpu, cfg, gw, gs, arena, plan) {
                latch_after_stage_failure(gpu, gs, &format!("pm4 eager body failed: {e}"));
                return Err(e);
            }
            if let Err(e) = finish_decode_step(gpu, gs, arena, pos, logits) {
                latch_after_stage_failure(gpu, gs, &format!("pm4 eager finish failed: {e}"));
                return Err(e);
            }
            return Ok(self.record_failed(reason));
        }
        // The recording token: ordinary HIP executes the body while the
        // launches are recorded.
        let fx0 = memory_effects::snapshot();
        let body = enqueue_decode_body(gpu, cfg, gw, gs, arena, plan);
        let fx = memory_effects::snapshot().since(fx0);
        if let Err(e) = body {
            gpu.replay.rearm_after_layout_growth();
            self.stats.record_failures += 1;
            self.go_sticky(format!("recording the body: {e}"));
            latch_after_stage_failure(gpu, gs, &format!("pm4 recording the body failed: {e}"));
            return Err(format!("inkling2 pm4: recording the body: {e}"));
        }
        let summary = gpu.replay.finish_capture();
        if let Err(e) = quiesce(gpu) {
            gpu.replay.rearm_after_layout_growth();
            self.stats.record_failures += 1;
            self.go_sticky(format!("quiesce after the recording token: {e}"));
            gs.latch_decode_quarantined(format!("pm4 quiesce after the recording token: {e}"));
            return Err(format!(
                "inkling2 pm4: quiesce after the recording token: {e}"
            ));
        }
        let record_ns = t0.elapsed().as_nanos() as u64;
        // The recording token is a real token: commit it whatever happens to
        // the tape.
        if let Err(e) = finish_decode_step(gpu, gs, arena, pos, logits) {
            gpu.replay.rearm_after_layout_growth();
            self.stats.record_failures += 1;
            self.go_sticky(format!("finish of the recording token: {e}"));
            latch_after_stage_failure(gpu, gs, &format!("pm4 recording-token finish failed: {e}"));
            return Err(e);
        }
        // Census, then prepare (both untimed in steady state).
        let t1 = Instant::now();
        let prepared = (|| -> Result<(usize, u32, u64), String> {
            let summary = summary.map_err(|e| format!("finish_capture: {e}"))?;
            let count = summary.launch_count;
            if count == 0
                || fx.launches as usize != count
                || gpu.replay.retained_body_launches() != count
                || count as u64 != expected_launches
                || (fx.htod, fx.dtod, fx.dtoh, fx.memset) != (0, 0, 0, 0)
                || !gpu.replay.capture_window_effects().replayable()
            {
                return Err(format!(
                    "capture census: recorded {count} / launches in window {} / body {} / warm eager {} / effects {fx:?}",
                    fx.launches,
                    gpu.replay.retained_body_launches(),
                    expected_launches
                ));
            }
            let (n, dwords, queue) = gpu
                .replay
                .prepare_pm4_prefix(gpu.device_id as usize, count)?;
            if n != count
                || gpu.replay.state() != ReplayState::Ready
                || gpu.replay.route_identity(PM4_ROUTE_KEY) != Some(identity.as_str())
            {
                return Err(format!(
                    "prepare: {n} dispatches of {count}, state {:?}",
                    gpu.replay.state()
                ));
            }
            Ok((count, dwords, queue))
        })();
        let prepare_ns = t1.elapsed().as_nanos() as u64;
        match prepared {
            Ok((count, dwords, queue)) => {
                let syms: BTreeSet<String> = gpu
                    .replay
                    .recorded_launches()
                    .iter()
                    .map(|l| l.kernel.clone())
                    .collect();
                self.symbols = syms.into_iter().collect();
                self.stats.recordings += 1;
                if plan.key.recipe.taps {
                    self.stats.tapped_recordings += 1;
                }
                self.stats.nodes = count;
                self.stats.unique_symbols = self.symbols.len();
                self.stats.command_dwords = dwords;
                self.stats.queue_id = queue;
                self.stats.last_record_ns = record_ns;
                self.stats.last_prepare_ns = prepare_ns;
                self.stats.total_record_ns += record_ns;
                self.stats.total_prepare_ns += prepare_ns;
                self.active = Some(ActivePm4 {
                    key: plan.key.clone(),
                    layout,
                    identity,
                    count,
                });
                Ok(Pm4StepReport {
                    route: Pm4Route::Recorded,
                    record_ns,
                    prepare_ns,
                })
            }
            Err(reason) => {
                gpu.replay.rearm_after_layout_growth();
                Ok(self.record_failed(reason))
            }
        }
    }

    fn record_failed(&mut self, reason: String) -> Pm4StepReport {
        self.stats.record_failures += 1;
        self.stats.eager_steps += 1;
        self.go_sticky(reason.clone());
        Pm4StepReport {
            route: Pm4Route::Eager(EagerWhy::CaptureFailed(reason)),
            record_ns: 0,
            prepare_ns: 0,
        }
    }
}

/// Which owner holds the load's one prepared indirect buffer (`gpu.replay`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SlotOwner {
    /// Nothing prepared or pending: the controller is armed.
    Idle,
    /// The one-row C1 tape ([`DecodePm4`]).
    C1,
    /// A fixed-eight window tape, or its pending calibration sample.
    Window8(WindowKey),
}

/// The load's single PM4 slot: the C1 one-row executor and the window
/// executor behind ONE exclusive active-owner discriminator ([`SlotOwner`]).
///
/// Both claim the primary `gpu.replay`, which holds one prepared IB. A claim by
/// the other owner hands over by proving the queue idle, shutting the prepared
/// route down, re-arming the controller and clearing the old identity first;
/// it is never `leave_pm4` (a sticky poison is a failure policy, not a
/// handoff). [`Self::active_key`] stays C1-only: it is `None` while a window
/// tape (or sample) is the owner. Every entry of the serving state (the plain
/// and tapped one-row step, the owned / graph selection, the teardown release)
/// consults this slot.
pub struct Pm4Slot {
    c1: DecodePm4,
    window: WindowExec,
}

impl Pm4Slot {
    pub fn new(enabled: bool, stream_ordered: bool) -> Self {
        Self {
            c1: DecodePm4::new(enabled, stream_ordered),
            window: WindowExec::new(),
        }
    }

    /// The exclusive active owner. Both executors never hold the controller at
    /// once (`debug_assert`: a handover always clears the old identity first).
    pub fn owner(&self) -> SlotOwner {
        match (self.c1.active_key().is_some(), self.window.owner_key()) {
            (false, None) => SlotOwner::Idle,
            (true, None) => SlotOwner::C1,
            (false, Some(k)) => SlotOwner::Window8(k.clone()),
            (true, Some(k)) => {
                debug_assert!(false, "both C1 and a window tape own the slot");
                SlotOwner::Window8(k.clone())
            }
        }
    }

    pub fn window(&self) -> &WindowExec {
        &self.window
    }

    pub fn window_mut(&mut self) -> &mut WindowExec {
        &mut self.window
    }

    pub fn warmed(&self, tapped: bool) -> bool {
        self.c1.warmed(tapped)
    }

    pub fn stats(&self) -> &Pm4Stats {
        self.c1.stats()
    }

    pub fn sticky_reason(&self) -> Option<&str> {
        self.c1.sticky_reason()
    }

    /// Retirement of a submission of either owner could not be proven.
    pub fn quarantined(&self) -> bool {
        self.c1.quarantined() || self.window.quarantined()
    }

    /// The active C1 tape's key (C1-only: `None` while a window owns the slot).
    pub fn active_key(&self) -> Option<&DecodeStepKey> {
        self.c1.active_key()
    }

    pub fn recorded_symbols(&self) -> &[String] {
        self.c1.recorded_symbols()
    }

    /// Window -> any other user of the controller (C1, the HIP graph, the owned
    /// route): prove idle, shut down, re-arm, forget the window identity.
    pub fn yield_window(&mut self, gpu: &mut Gpu) -> Result<(), String> {
        self.window.yield_controller(gpu)
    }

    /// Quiesce and release whichever owner holds the controller (teardown, an
    /// invalidated route). The first error is returned after both tried.
    pub fn release(&mut self, gpu: &mut Gpu) -> Result<(), String> {
        let w = self.window.release(gpu);
        let c = self.c1.release(gpu);
        w.and(c)
    }

    pub fn forward(
        &mut self,
        bundle: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        token_id: u32,
        pos: usize,
        logits: &mut Vec<f32>,
    ) -> Result<Pm4StepReport, String> {
        self.yield_window(gpu)?;
        self.c1.forward(bundle, gpu, token_id, pos, logits)
    }

    pub fn forward_taps(
        &mut self,
        bundle: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        token_id: u32,
        pos: usize,
        logits: &mut Vec<f32>,
        taps: &GpuTensor,
    ) -> Result<Pm4StepReport, String> {
        self.yield_window(gpu)?;
        self.c1
            .forward_taps(bundle, gpu, token_id, pos, logits, taps)
    }

    /// One fixed-eight window through the window executor (see
    /// [`crate::window_replay`]): stage once, then warm / record / hit.
    pub fn execute_window8<ES: std::fmt::Debug, EB: std::fmt::Debug>(
        &mut self,
        gpu: &mut Gpu,
        key: &WindowKey,
        pos: usize,
        stage: impl FnOnce(&mut Gpu) -> Result<(), ES>,
        body: impl FnMut(&mut Gpu) -> Result<(), EB>,
    ) -> WindowExecOutcome {
        self.window
            .execute(&mut self.c1, gpu, key, pos, stage, body)
    }

    /// A session reset: window calibration samples are invalid.
    pub(crate) fn reset_session(&mut self) {
        self.window.reset_session();
    }

    /// Lab fault seam of the C1 replay ([`DecodePm4::lab_plant_fault_after_stage`]).
    #[cfg(any(test, feature = "lab"))]
    pub fn lab_plant_fault_after_stage(&mut self, pos: usize) {
        self.c1.lab_plant_fault_after_stage(pos);
    }
}

/// Route identity string latched on the tape: the decode key, the layout
/// fingerprint and the arch.
fn route_identity(key: &DecodeStepKey, layout: u64) -> String {
    let taps = if key.recipe.taps { ";taps=1" } else { "" };
    // F16 keeps its identity string; a Q8 KV recording names its codec.
    let kv = if key.recipe.kv_f16 { "" } else { ";kv=q8" };
    format!(
        "ink2-c1-decode;gen={};epoch={};arch={}#{};bucket={}-{};sched={:016x};layout={layout:016x}{taps}{kv}",
        key.load_generation,
        key.layout_epoch,
        key.device.arch,
        key.device.device_id,
        key.bucket.lo,
        key.bucket.hi,
        key.schedule.digest(),
    )
}

/// SHA-256 (lowercase hex) of a retained tape's launch list: per launch the kernel symbol, grid, block,
/// dynamic LDS and the exact kernarg bytes. The Redline purity guard compares it, with the route identity and
/// the prepared IB's dword count, with the owned route off, on and after a decline.
pub fn tape_digest<'a>(
    rows: impl IntoIterator<Item = (&'a str, [u32; 3], [u32; 3], u32, &'a [u8])>,
) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    for (kernel, grid, block, lds, kernarg) in rows {
        h.update((kernel.len() as u64).to_le_bytes());
        h.update(kernel.as_bytes());
        for v in grid.into_iter().chain(block).chain([lds]) {
            h.update(v.to_le_bytes());
        }
        h.update((kernarg.len() as u64).to_le_bytes());
        h.update(kernarg);
    }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// [`tape_digest`] of the active retained recording of `gpu` (the launches the Redline tape was prepared
/// from).
pub fn recorded_tape_digest(gpu: &Gpu) -> String {
    tape_digest(gpu.replay.recorded_launches().iter().map(|l| {
        (
            l.kernel.as_str(),
            l.grid,
            l.block,
            l.shared_mem,
            l.kernarg.as_slice(),
        )
    }))
}

#[cfg(test)]
mod owned_purity_tests {
    use super::*;
    use rdna_compute::owned_pm_objects as pinned;
    use rdna_compute::owned_subst::is_m4b_owned_object;

    /// The 23 symbols of the incumbent F16 retained tape (M4B1 census; the compact-F16 controller down
    /// `inkling2_gemm_hilo_h16_r1_gfx11` beside the F32 sink / dynamic-tap `inkling2_gemm_hilo_f32_r1_gfx11`),
    /// the 2 Q8 writers and the qt49 gate/up M1 twin of a 3-bit-GU artifact (a stock hipcc symbol, never an
    /// owned object).
    const R_SYMBOLS: [&str; 26] = [
        "gemv_mq4g256v2",
        "inkling2_fz_mix_norm_rot_f32",
        "inkling2_gemm_hilo_f32_r1_gfx11",
        "inkling2_gemm_hilo_h16_r1_gfx11",
        "inkling2_fz_conv_res_f32",
        "convert_f32_to_f16",
        "ffn_moe_combine_f32",
        "ffn_situ_grouped_rotate_i8_gfx1201",
        "gemm_mw16_set_wmma",
        "inkling2_attn_fa2_merge_pos_gfx11",
        "inkling2_attn_fa2_partial_pos_gfx11",
        "inkling2_attn_fa2_partial_pos_gfx11_q8",
        "inkling2_control_up_blend_hilo_gfx11",
        "inkling2_fz_attn_post_decode_f32",
        "inkling2_fz_gate_rot_f32",
        "inkling2_fz_mix_norm_rot_split_f32",
        "inkling2_fz_route_row_f32",
        "moe_grouped_qt44_a8_sym_m1_down",
        "moe_grouped_qt44_a8_sym_m1_gu",
        "moe_grouped_qt49_a8_sym_m1_gu",
        "copy_rows_strided_f32",
        "inkling2_embed_qt44_rows",
        "logit_softcap_f32",
        "mq_rotate_x",
        "rmsnorm_f32",
        "kv_cache_write_q8_0_ring",
    ];

    /// The recorder's ingress predicate: every owned symbol and every pinned PM twin digest is refused, and
    /// not one symbol of the incumbent retained tape is (the default tape is byte-for-byte unaffected).
    #[test]
    fn recorder_rejects_m4b_twin_digest() {
        for s in [
            "inkling2_attn_fa2_partial_pos_own_gfx11",
            "inkling2_attn_fa2_partial_pos_own_gfx11_q8",
            "inkling2_fz_attn_post_decode_f32_own_gfx11",
            "inkling2_fz_route_topk_own_gfx11",
            "inkling2_fz_route_prod_own_gfx11",
            "inkling2_gemm_hilo_f32_r1_own_gfx11",
            "inkling2_hilo_down_pm_gfx1100",
            "inkling2_hilo_down_h_pm_gfx1100",
            "inkling2_hilo_blend_pm_gfx1100",
            "inkling2_router_f16_set_pm_gfx1100",
        ] {
            assert!(is_m4b_owned_object(s, None), "{s}");
        }
        for m in &pinned::MIX_GFX1100 {
            assert!(
                is_m4b_owned_object(m.object.symbol, None),
                "{}",
                m.object.symbol
            );
            // A renamed symbol over a pinned digest is still refused.
            assert!(
                is_m4b_owned_object("renamed", Some(m.object.sha256)),
                "{}",
                m.code
            );
        }
        for o in [
            &pinned::HILO_DOWN_GFX1100,
            &pinned::HILO_DOWN_H_GFX1100,
            &pinned::HILO_BLEND_GFX1100,
            &pinned::ROUTER_GFX1100,
        ] {
            assert!(is_m4b_owned_object("renamed", Some(o.sha256)));
        }
        // The router twin: refused by its exact `.co` digest (the pin the task names) and by symbol, while
        // the incumbent pair it replaces stays recordable (the default tape is unaffected).
        assert_eq!(
            pinned::ROUTER_GFX1100.sha256,
            "cf05b4d7add824df9f200c6d0f8043d9a04cd9ca0c6354aae7474fd1bb624505"
        );
        assert!(is_m4b_owned_object(
            "inkling2_router_f16_set_pm_gfx1100",
            None
        ));
        assert!(is_m4b_owned_object(
            "gemm_mw16_set_wmma",
            Some(pinned::ROUTER_GFX1100.sha256)
        ));
        assert!(!is_m4b_owned_object("convert_f32_to_f16", None));
        assert!(!is_m4b_owned_object("gemm_mw16_set_wmma", None));
        for s in R_SYMBOLS {
            assert!(!is_m4b_owned_object(s, None), "incumbent symbol {s}");
        }
        // A scope that is not entered leaves the recorder open.
        assert!(!rdna_compute::owned_subst::scope_active());
    }

    /// The tape digest is a pure function of the launch list: equal inputs, equal digest; any kernarg byte,
    /// grid or symbol change moves it. (The hardware guard compares the recorded tape of a real load with the
    /// owned route off, on and after a decline.)
    #[test]
    fn purity_digests_equal_policy_off_on_decline() {
        let rows = [
            ("a", [1, 1, 1], [64, 1, 1], 0u32, &[1u8, 2, 3][..]),
            ("b", [8, 1, 1], [128, 1, 1], 16, &[9u8; 16][..]),
        ];
        let off = tape_digest(rows);
        let on = tape_digest(rows);
        let after_decline = tape_digest(rows);
        assert_eq!(off, on);
        assert_eq!(on, after_decline);
        let mut moved = rows;
        moved[1].4 = &[9u8; 17][..];
        assert_ne!(off, tape_digest(moved));
        let mut other = rows;
        other[0].0 = "c";
        assert_ne!(off, tape_digest(other));
    }

    /// The Halo router twin never enters a Redline tape: the recorder's ingress predicate refuses it by symbol
    /// and by pinned digest (also under a renamed symbol), while the incumbent pair it replaces in the owned
    /// program (`convert_f32_to_f16` + `gemm_mw16_set_wmma`, both symbols of the incumbent retained tape) stays
    /// recordable, so the default tape is unchanged.
    #[test]
    fn recorder_rejects_halo_router_twin_digest() {
        use rdna_compute::owned_subst::is_redline_refused_object;
        let o = &pinned::ROUTER_GFX1151;
        assert!(is_redline_refused_object(o.symbol, None));
        assert!(is_redline_refused_object("renamed", Some(o.sha256)));
        assert!(
            !R_SYMBOLS.contains(&o.symbol),
            "the router twin is not a symbol of the incumbent retained tape"
        );
        for s in R_SYMBOLS {
            if s.starts_with("inkling2_fz_mix_norm_rot_") {
                continue;
            }
            assert!(
                !rdna_compute::owned_subst::is_halo_pinned_owned_object(s, None),
                "incumbent symbol {s}"
            );
        }
        assert!(R_SYMBOLS.contains(&"convert_f32_to_f16"));
        assert!(R_SYMBOLS.contains(&"gemm_mw16_set_wmma"));
        assert!(!is_redline_refused_object("convert_f32_to_f16", None));
        assert!(!is_redline_refused_object("gemm_mw16_set_wmma", None));
        assert!(!rdna_compute::owned_subst::scope_active());
    }

    /// The retained (Redline) tape of the router projection is the incumbent pair with the lever off, on and
    /// after a refusal: the owned route never records, so its digest is the same function of the same rows, and
    /// it differs from a tape that carried the twin (one launch in place of two) in any of the three arms.
    #[test]
    fn redline_router_rows_are_the_incumbent_pair_off_on_refusal() {
        type Row<'a> = (&'a str, [u32; 3], [u32; 3], u32, &'a [u8]);
        let conv = (
            "convert_f32_to_f16",
            [9, 1, 1],
            [256, 1, 1],
            0u32,
            &[7u8; 24][..],
        );
        let set = (
            "gemm_mw16_set_wmma",
            [8, 1, 1],
            [32, 1, 1],
            0u32,
            &[3u8; 40][..],
        );
        let twin = (
            pinned::ROUTER_GFX1151.symbol,
            [128, 1, 1],
            [32, 1, 1],
            0u32,
            &[5u8; 32][..],
        );
        let tape = |router: &[Row<'_>]| {
            let mut rows = vec![("rmsnorm_f32", [1, 1, 1], [256, 1, 1], 0u32, &[1u8; 16][..])];
            rows.extend_from_slice(router);
            rows.push((
                "ffn_moe_combine_f32",
                [4, 1, 1],
                [256, 1, 1],
                0u32,
                &[2u8; 16][..],
            ));
            tape_digest(rows)
        };
        let off = tape(&[conv, set]);
        let on = tape(&[conv, set]);
        let after_refusal = tape(&[conv, set]);
        assert_eq!(off, on);
        assert_eq!(on, after_refusal);
        assert_ne!(
            off,
            tape(&[twin]),
            "a tape holding the twin is distinguishable"
        );
        assert_ne!(
            off,
            tape(&[set, conv]),
            "launch order is part of the digest"
        );
    }
}

#[cfg(test)]
mod health_mapping_tests {
    use super::*;

    /// `Proven` (the completion signal was observed; R's own wait-failure
    /// classification, unchanged) stays a recoverable `NeedsReset`.
    #[test]
    fn a_proven_quiescence_latches_needs_reset() {
        assert_eq!(
            health_after_replay_failure(ReplayQuiescence::Proven),
            DecodeHealth::NeedsReset
        );
    }

    /// Every unproven quiescence latches `Quarantined`. R reports
    /// `ReplayError::RetirementUnobserved` (queues inactivated, completion
    /// signal never reached zero) as `Quiescence::Unknown`, which the
    /// rdna-compute boundary carries as `ReplayQuiescence::Unknown`: that is the
    /// value that reaches this mapping for both an unobserved wait failure and
    /// an unobserved `quiesce()`.
    #[test]
    fn unknown_quiescence_including_retirement_unobserved_latches_quarantined() {
        assert_eq!(
            health_after_replay_failure(ReplayQuiescence::Unknown),
            DecodeHealth::Quarantined
        );
        // The latch built from it is terminal and no reset clears it.
        let mut gs = Inkling2GpuState::cpu_stub();
        gs.latch_decode_quarantined(
            "queues inactivated but the completion signal did not reach zero",
        );
        gs.latch_decode_needs_reset("late");
        assert_eq!(gs.decode_health(), DecodeHealth::Quarantined);
        assert!(gs.check_decode_health().is_err());
    }
}
