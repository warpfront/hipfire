// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Serving entry of the one-row plain-AR decode of Inkling-2-Mini (arch 24).
//!
//! [`forward_plain_ar_gpu`] is the ONE function the generation loop and the
//! daemon's `bench_decode` call for a decode step. It selects between the
//! backends of the load ([`DecodeBackend`]):
//!
//! ```text
//! Pm4     the retained PM4 tape over the frozen C1 body
//!         ([`crate::decode_replay::DecodePm4`]): warm / record / replay. Taken
//!         when the load's replay controller is the PM4 route (the daemon's
//!         model default for the admitted row, [`PM4_DEFAULT_ON`], or an
//!         explicit HIPFIRE_REPLAY_BACKEND=redline)
//! Graph   the HIP-graph executor over the same body
//!         ([`crate::decode_replay::DecodeGraph`]): bucket arm / record /
//!         replay. The route under HIPFIRE_REPLAY_BACKEND=hip (NOT a default:
//!         gfx1201 / gfx1100 default to PM4, gfx1151 to eager), and the
//!         fail-closed fallback of PM4 (a refused record / prepare leaves the
//!         step's token committed, then the load stays on the graph)
//! Eager   the incumbent blocked one-row decode ([`crate::forward_decode_gpu`])
//! ```
//!
//! Admission (§4 of the redline plan): gfx1201, gfx1100 or gfx1151, the Mini
//! fixed 48-visit schedule over 24 physical layers, the typed-XTS certificate
//! (24/24 symmetric layers, symmetric unembed, F16 router, AWQ sidecars, padded
//! down), the A8 expert tier, F16 or Q8_0 KV (the load's codec; the frozen body
//! writes and reads whichever the load holds, and the codec is part of the
//! decode key), the FA2 decode attention, one device, and
//! no foreign capture / retained controller. gfx1201 additionally needs the
//! fused producer recipe (its checks are unchanged); gfx1100 / gfx1151 run the
//! exact-arch one-row glue of [`crate::gpu_prefill::one_row_glue`] (the fused
//! route row and down producer on both, plus the one-row projections and the
//! folded o GEMV on gfx1151) with their own HIP kernels, so the graph does not
//! require the gfx12 fusion flag there. The retained PM4 route runs on exact
//! gfx1201 or gfx1100 only, as the
//! product default or on an explicit request
//! (`HIPFIRE_REPLAY_BACKEND=redline HIPFIRE_REPLAY_TRANSPORT=pm4`); the product
//! default is PM4 on gfx1201 and gfx1100
//! (byte-exact and ~18% under the graph on the 7900 XTX) and eager on gfx1151.
//! On gfx1151 an explicit PM4 request is refused by name and
//! the load runs the HIP graph (never reported as PM4). Anything else runs the
//! incumbent eager decode with a typed reason ([`EagerReason`]); nothing is
//! truncated or approximated.
//!
//! gfx1151 default: no measured graph win, so an unpinned load (no
//! `HIPFIRE_REPLAY_BACKEND`, or `auto`) runs the incumbent eager decode with a
//! typed reason ([`gfx1151_unpinned_eager`]). Any explicit
//! `HIPFIRE_REPLAY_BACKEND` (`hip`, or the refused-by-name `redline`) keeps the
//! HIP graph exactly as on gfx1100.
//!
//! Kill switch: the existing graph switches. `HIPFIRE_GRAPH=0` or
//! `HIPFIRE_AR_GRAPH=0` (the process-config spelling `experimental.graph.*`)
//! make every step eager (PM4 included). `HIPFIRE_REPLAY_BACKEND=hip` keeps the
//! graph. There is no new flag; the default is ON for the admitted row.
//!
//! Failure policy (inherited from the executors): a step refused before
//! submission returns its error with the state untouched; a PM4 record /
//! prepare refusal after the eager warm token returns that token's logits once
//! and the load moves to the graph (its tape released, the controller
//! poisoned); a graph capture failure likewise leaves the load sticky-eager; a
//! failure after execution began returns the error (the caller owns rollback:
//! `dense_fail_closed_error`), with no same-token retry and no host tag /
//! `seq_pos` advance. A PM4 failure whose retirement could not be proven
//! quarantines the Gpu's retained owners (nothing is freed or reused, the
//! bundle free path leaks its owners) and every later step errors. Only a caller that never calls this
//! function inside a prompt prefill may use it: the prefill one-row tail goes
//! through `forward_prefill_gpu` and never selects a graph.
//!
//! The per-load state ([`DecodeServe`]) lives on the GPU state of the bundle
//! (`Inkling2GpuState::decode_serve`), so a new load starts a fresh executor
//! and [`DecodeServe::release`] quiesces and destroys the active tape / graph
//! before the weights, KV and arena they name are freed.

use crate::arch_model::Inkling2Bundle;
use crate::decode_replay::{
    pm4_dev_opt_in, pm4_refusal, DecodeGraph, DecodePm4, GraphStats, Pm4Route, Pm4Stats, StepRoute,
};
use crate::decode_step::ensure_decode_arena;
use crate::gpu::{DecodeHealth, DecodeHealthError, DOWN_K_PADDED};
use crate::gpu_prefill::{forward_decode_gpu, forward_decode_gpu_taps, prefill_supported};
use hipfire_dispatch::pipeline::PrefillActTier;
use rdna_compute::replay::{ReplayBackendRequest, ReplayState};
use rdna_compute::{Gpu, GpuTensor};

/// The single switch of the product default: `true` makes the retained PM4 tape
/// the default decode route of the admitted row (the daemon enables the load's
/// replay controller for it, `inkling2_retained_default`); `false` keeps the HIP
/// graph the default and leaves PM4 to an explicit `HIPFIRE_REPLAY_BACKEND=redline`.
pub const PM4_DEFAULT_ON: bool = true;

/// The single switch of the tapped one-row identity's coexistence with an
/// attached DSpark drafter: `true` keeps the retained PM4 default on a load
/// whose drafter attached ([`retained_tapped_qualified`], the typed
/// `Inkling2Retained::tapped_dspark` fact of `inkling2_redline_default`);
/// `false` withholds it (the tapped rows run eager) while plain AR keeps its
/// own tape. Plain-AR serving is independent of this switch.
pub const PM4_TAPPED_DEFAULT_ON: bool = true;

/// The decode backends of a load.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeBackend {
    Eager,
    Graph,
    Pm4,
}

/// Why a step ran the incumbent eager decode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EagerReason {
    /// `HIPFIRE_GRAPH=0` or `HIPFIRE_AR_GRAPH=0`.
    Killed,
    /// The load / device / context is outside the admitted row.
    Ineligible(String),
    /// The load's M=1 decode arena could not be created.
    ArenaRefused(String),
    /// An earlier capture or graph launch of this load failed.
    Sticky(String),
}

impl std::fmt::Display for EagerReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Killed => write!(f, "killed (HIPFIRE_GRAPH=0 / HIPFIRE_AR_GRAPH=0)"),
            Self::Ineligible(r) => write!(f, "not admitted: {r}"),
            Self::ArenaRefused(r) => write!(f, "decode arena refused: {r}"),
            Self::Sticky(r) => write!(f, "sticky eager: {r}"),
        }
    }
}

/// What one served step executed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ServeRoute {
    /// The incumbent blocked one-row decode ([`forward_decode_gpu`]).
    Eager(EagerReason),
    /// The graph executor's own report (replay, eager warm token + capture, or
    /// its in-executor eager step after a failed capture).
    Graph(StepRoute),
    /// The PM4 executor's own report (warm, record, replay, or its in-executor
    /// eager step after a refused record / prepare).
    Pm4(Pm4Route),
}

impl ServeRoute {
    /// The backend whose launches the step actually used.
    pub fn backend(&self) -> DecodeBackend {
        match self {
            Self::Graph(StepRoute::Replay) => DecodeBackend::Graph,
            Self::Pm4(Pm4Route::Replay) => DecodeBackend::Pm4,
            _ => DecodeBackend::Eager,
        }
    }
}

/// Cumulative per-load counters of the served steps.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ServeCounts {
    /// Steps that ran the incumbent eager decode (`forward_decode_gpu`).
    pub eager: u64,
    /// Steps that were one graph launch.
    pub graph_replays: u64,
    /// Steps that ran the eager warm token of a new key, then recorded it.
    pub graph_arm_steps: u64,
    /// Steps the executor ran eagerly after its capture failed.
    pub graph_capture_failed_steps: u64,
    /// Steps that were one retained PM4 submission.
    pub pm4_replays: u64,
    /// The load's first PM4 step (an eager warm token, nothing recorded).
    pub pm4_warm_steps: u64,
    /// Steps that were the recording token of a PM4 tape.
    pub pm4_record_steps: u64,
    /// Steps the PM4 executor ran eagerly after a refused record / prepare.
    pub pm4_failed_steps: u64,
    /// Tapped one-row steps (the explicit DSpark route's C1 rows), on any
    /// backend; also counted in the route counter that ran them.
    pub tapped_steps: u64,
}

/// A snapshot of the per-load serving state for logs, the bench ledger and the
/// tests.
#[derive(Clone, Debug)]
pub struct ServeStats {
    pub counts: ServeCounts,
    pub graph: GraphStats,
    pub pm4: Pm4Stats,
    pub last_route: Option<ServeRoute>,
    /// The graph executor's sticky reason.
    pub sticky: Option<String>,
    /// The PM4 executor's sticky reason (the load fell back to the graph).
    pub pm4_sticky: Option<String>,
    pub pm4_quarantined: bool,
    pub arena_refusal: Option<String>,
}

/// Why [`DecodeServe::pick`] chose no backend.
enum Pick {
    /// An eager step with a typed reason (unchanged).
    Eager(EagerReason),
    /// The PM4 tape could not be released: retirement unproven.
    Unproven(String),
}

impl From<EagerReason> for Pick {
    fn from(why: EagerReason) -> Self {
        Self::Eager(why)
    }
}

/// The per-load serving state (one graph executor and one PM4 executor per load).
pub struct DecodeServe {
    graph: DecodeGraph,
    pm4: DecodePm4,
    /// The PM4 route was left (sticky): its tape is released and the replay
    /// controller poisoned so the graph may run.
    pm4_left: bool,
    counts: ServeCounts,
    last: Option<ServeRoute>,
    arena_refusal: Option<String>,
    /// The first eager reason / graph arm was reported on stderr.
    announced: bool,
}

impl Default for DecodeServe {
    fn default() -> Self {
        Self::new()
    }
}

impl DecodeServe {
    pub fn new() -> Self {
        Self {
            graph: DecodeGraph::new(true),
            pm4: DecodePm4::new(true, false),
            pm4_left: false,
            counts: ServeCounts::default(),
            last: None,
            arena_refusal: None,
            announced: false,
        }
    }

    pub fn stats(&self) -> ServeStats {
        ServeStats {
            counts: self.counts.clone(),
            graph: self.graph.stats().clone(),
            pm4: self.pm4.stats().clone(),
            last_route: self.last.clone(),
            sticky: self.graph.sticky_reason().map(str::to_owned),
            pm4_sticky: self.pm4.sticky_reason().map(str::to_owned),
            pm4_quarantined: self.pm4.quarantined(),
            arena_refusal: self.arena_refusal.clone(),
        }
    }

    /// The active graph's key, if one is held.
    pub fn active_key(&self) -> Option<&crate::decode_step::DecodeStepKey> {
        self.graph.active_key()
    }

    /// The active PM4 tape's key, if one is held.
    pub fn pm4_active_key(&self) -> Option<&crate::decode_step::DecodeStepKey> {
        self.pm4.active_key()
    }

    /// Whether retirement of a PM4 submission could not be proven: the load's
    /// owners must not be freed or reused.
    pub fn quarantined(&self) -> bool {
        self.pm4.quarantined()
    }

    /// Quiesce, then destroy the active PM4 tape and graph. Called before
    /// anything they name (weights, KV, conv, arena, scratch) is freed. Returns
    /// `false` when retirement could not be proven: the Gpu's retained owners
    /// are quarantined and the caller must NOT free what the tape names. A graph
    /// whose quiesce fails has its handles invalidated (the memory is about to
    /// be released regardless).
    #[must_use]
    pub fn release(&mut self, gpu: &mut Gpu) -> bool {
        let mut safe = true;
        if let Err(e) = self.pm4.release(gpu) {
            eprintln!("[inkling2] decode pm4 release: {e}");
            if self.pm4.quarantined() {
                gpu.quarantine_retained_replay_owners(e);
                safe = false;
            }
        }
        if let Err(e) = self.graph.release(gpu) {
            eprintln!("[inkling2] decode graph release: {e}");
            gpu.invalidate_graph_state();
        }
        safe
    }

    /// Once per load: say which backend the first step took.
    fn announce(&mut self, what: &str) {
        if !self.announced {
            self.announced = true;
            eprintln!("[inkling2] decode backend: {what}");
        }
    }

    /// The static eligibility of this step, before the backend choice.
    fn eligibility(&self, bundle: &Inkling2Bundle, gpu: &Gpu) -> Result<(), EagerReason> {
        if !(gpu.flags.graph_ar && gpu.flags.graph_forward != Some(false)) {
            return Err(EagerReason::Killed);
        }
        if let Some(r) = &self.arena_refusal {
            return Err(EagerReason::ArenaRefused(r.clone()));
        }
        admit_row(bundle, gpu).map_err(EagerReason::Ineligible)?;
        if let Some(r) = gfx1151_unpinned_eager(gpu) {
            return Err(r);
        }
        // Foreign capture: never share the stream with it.
        if gpu.graphs.capture_mode {
            return Err(EagerReason::Ineligible(
                "inside a foreign graph capture".into(),
            ));
        }
        if let Some(s) = gpu.active_stream.as_ref() {
            if gpu.hip.stream_is_capturing(s).unwrap_or(true) {
                return Err(EagerReason::Ineligible(
                    "the owned stream is capturing".into(),
                ));
            }
        }
        Ok(())
    }

    /// Leave the PM4 route for good (sticky, not quarantined): release its tape
    /// (queue proven idle) and poison the replay controller, so the graph may
    /// run without the "retained controller active" refusal.
    fn leave_pm4(&mut self, gpu: &mut Gpu) -> Result<(), String> {
        if self.pm4_left {
            return Ok(());
        }
        let why = self
            .pm4
            .sticky_reason()
            .unwrap_or("pm4 route left")
            .to_owned();
        if let Err(e) = self.pm4.release(gpu) {
            if self.pm4.quarantined() {
                gpu.quarantine_retained_replay_owners(e.clone());
            }
            return Err(e);
        }
        if gpu.replay.state() != ReplayState::Fallback {
            gpu.replay.poison(format!("inkling2 pm4 route left: {why}"));
        }
        self.pm4_left = true;
        eprintln!(
            "[inkling2] decode backend: PM4 route left ({why}); falling back to the HIP graph"
        );
        Ok(())
    }

    /// The backend of this step.
    fn pick(&mut self, bundle: &Inkling2Bundle, gpu: &mut Gpu) -> Result<DecodeBackend, Pick> {
        self.eligibility(bundle, gpu)?;
        let pm4_wanted = pm4_dev_opt_in(gpu) && !self.pm4_left;
        if pm4_wanted && self.pm4.sticky_reason().is_none() {
            return Ok(DecodeBackend::Pm4);
        }
        if pm4_wanted {
            // Sticky PM4 (a refused record / prepare, a proven-quiescent failure).
            // A release that fails is a join / release error: the tape may
            // still be running, so this is no eager route (Quarantined).
            if let Err(e) = self.leave_pm4(gpu) {
                return Err(Pick::Unproven(format!(
                    "pm4 release before the graph fallback failed: {e}"
                )));
            }
        }
        let foreign_recorder = gpu.replay.is_recording();
        if foreign_recorder || gpu.replay.is_enabled() {
            if gpu.arch_caps.is_gfx1201() || foreign_recorder {
                return Err(EagerReason::Ineligible(
                    "the retained replay controller is active (not the PM4 route)".into(),
                )
                .into());
            }
            // Reached only where `pm4_dev_opt_in` is false (gfx1151, or a
            // gfx1100 / other-arch request whose transport is not PM4): the
            // retained route (PM4) is not qualified for Inkling here. An
            // explicit request for it is refused by name and the load stays on
            // the HIP graph: the idle controller is poisoned (never a foreign
            // active recorder) so the graph's own "no retained controller"
            // check holds.
            if gpu.replay.request() != ReplayBackendRequest::Auto {
                return Err(EagerReason::Ineligible(format!(
                    "a non-PM4 retained replay controller is active on {}",
                    gpu.arch
                ))
                .into());
            }
            let why = pm4_refusal(gpu);
            gpu.replay.poison(format!("inkling2: {why}"));
            eprintln!("[inkling2] decode backend: {why}; running the HIP graph");
        }
        if let Some(r) = self.graph.sticky_reason() {
            return Err(EagerReason::Sticky(r.to_owned()).into());
        }
        Ok(DecodeBackend::Graph)
    }

    /// A join or release failed under a step: the tape or graph may still be
    /// running, so the state is quarantined and the step refused. Never an
    /// eager route.
    fn unproven(bundle: &mut Inkling2Bundle, why: String) -> String {
        if let Some(gs) = bundle.gpu_state.as_mut() {
            gs.latch_decode_quarantined(why.clone());
        }
        DecodeHealthError {
            health: DecodeHealth::Quarantined,
            reason: why,
        }
        .into()
    }

    fn eager_step(
        &mut self,
        bundle: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        token_id: u32,
        pos: usize,
        logits: &mut Vec<f32>,
        why: EagerReason,
    ) -> Result<(), String> {
        self.announce(&format!("eager ({why})"));
        *logits = forward_decode_gpu(bundle, gpu, token_id, pos)?;
        self.counts.eager += 1;
        self.last = Some(ServeRoute::Eager(why));
        Ok(())
    }

    /// A tapped one-row step on the stock eager blocked decode (no graph or
    /// PM4 identity: gfx1151, a kill switch, an ineligible row, a left PM4
    /// route or the HIP-graph backend).
    #[allow(clippy::too_many_arguments)]
    fn eager_step_taps(
        &mut self,
        bundle: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        token_id: u32,
        pos: usize,
        logits: &mut Vec<f32>,
        taps: &GpuTensor,
        why: EagerReason,
    ) -> Result<(), String> {
        self.announce(&format!("eager ({why})"));
        *logits = forward_decode_gpu_taps(bundle, gpu, token_id, pos, taps)?;
        self.counts.eager += 1;
        self.counts.tapped_steps += 1;
        self.last = Some(ServeRoute::Eager(why));
        Ok(())
    }

    fn step(
        &mut self,
        bundle: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        token_id: u32,
        pos: usize,
        logits: &mut Vec<f32>,
    ) -> Result<(), String> {
        let backend = match self.pick(bundle, gpu) {
            Ok(b) => b,
            Err(Pick::Unproven(why)) => return Err(Self::unproven(bundle, why)),
            Err(Pick::Eager(why)) => {
                return self.eager_step(bundle, gpu, token_id, pos, logits, why)
            }
        };
        // Something else (a fail-closed rollback, the daemon) destroyed the
        // Gpu-level graph under the executor: drop its claim before it can
        // select a replay of a graph that no longer exists.
        if self.graph.active_key().is_some() && gpu.graphs.graph_exec.is_none() {
            if let Err(e) = self.graph.release(gpu) {
                return Err(Self::unproven(bundle, e));
            }
        }
        if let Err(e) = ensure_decode_arena(gpu, bundle) {
            self.arena_refusal = Some(e.clone());
            return self.eager_step(
                bundle,
                gpu,
                token_id,
                pos,
                logits,
                EagerReason::ArenaRefused(e),
            );
        }
        match backend {
            DecodeBackend::Pm4 => self.pm4_step(bundle, gpu, token_id, pos, logits, None),
            _ => self.graph_step(bundle, gpu, token_id, pos, logits),
        }
    }

    /// One tapped one-row step: the retained PM4 tapped tape when the load's
    /// backend is PM4, the stock eager tapped decode otherwise.
    fn step_taps(
        &mut self,
        bundle: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        token_id: u32,
        pos: usize,
        logits: &mut Vec<f32>,
        taps: &GpuTensor,
    ) -> Result<(), String> {
        match self.pick(bundle, gpu) {
            Ok(DecodeBackend::Pm4) => {}
            Ok(_) => {
                let why = EagerReason::Ineligible(
                    "tapped one-row decode has no HIP-graph identity".into(),
                );
                return self.eager_step_taps(bundle, gpu, token_id, pos, logits, taps, why);
            }
            Err(Pick::Unproven(why)) => return Err(Self::unproven(bundle, why)),
            Err(Pick::Eager(why)) => {
                return self.eager_step_taps(bundle, gpu, token_id, pos, logits, taps, why)
            }
        }
        if let Err(e) = ensure_decode_arena(gpu, bundle) {
            self.arena_refusal = Some(e.clone());
            let why = EagerReason::ArenaRefused(e);
            return self.eager_step_taps(bundle, gpu, token_id, pos, logits, taps, why);
        }
        self.pm4_step(bundle, gpu, token_id, pos, logits, Some(taps))
    }

    fn pm4_step(
        &mut self,
        bundle: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        token_id: u32,
        pos: usize,
        logits: &mut Vec<f32>,
        taps: Option<&GpuTensor>,
    ) -> Result<(), String> {
        let what = if taps.is_some() {
            "retained PM4 tapped"
        } else {
            "retained PM4"
        };
        let step = match taps {
            Some(t) => self.pm4.forward_taps(bundle, gpu, token_id, pos, logits, t),
            None => self.pm4.forward(bundle, gpu, token_id, pos, logits),
        };
        let report = match step {
            Ok(r) => r,
            Err(e) => {
                if self.pm4.quarantined() {
                    gpu.quarantine_retained_replay_owners(e.clone());
                }
                return Err(e);
            }
        };
        if taps.is_some() {
            self.counts.tapped_steps += 1;
        }
        match &report.route {
            Pm4Route::Replay => self.counts.pm4_replays += 1,
            Pm4Route::Warm => {
                self.counts.pm4_warm_steps += 1;
                self.announce(&format!("{what} (eager warm token)"));
            }
            Pm4Route::Recorded => {
                self.counts.pm4_record_steps += 1;
                self.announce(&format!("{what} (tape recorded)"));
            }
            Pm4Route::Eager(why) => {
                self.counts.pm4_failed_steps += 1;
                eprintln!("[inkling2] decode backend: PM4 record refused ({why:?}); this load moves to the HIP graph");
            }
        }
        self.last = Some(ServeRoute::Pm4(report.route));
        Ok(())
    }

    fn graph_step(
        &mut self,
        bundle: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        token_id: u32,
        pos: usize,
        logits: &mut Vec<f32>,
    ) -> Result<(), String> {
        let report = self.graph.forward(bundle, gpu, token_id, pos, logits)?;
        match &report.route {
            StepRoute::Replay => self.counts.graph_replays += 1,
            StepRoute::EagerCaptured => {
                self.counts.graph_arm_steps += 1;
                self.announce("graph (HIP graph, bucket armed)");
            }
            StepRoute::Eager(why) => {
                self.counts.graph_capture_failed_steps += 1;
                self.announce(&format!("eager (graph capture refused: {why:?})"));
            }
        }
        self.last = Some(ServeRoute::Graph(report.route));
        Ok(())
    }
}

/// The static admitted row: everything but the per-step flags and the
/// foreign-capture state.
pub fn admit_row(bundle: &Inkling2Bundle, gpu: &Gpu) -> Result<(), String> {
    let cfg = &bundle.config;
    let gfx1201 = gpu.arch_caps.is_gfx1201();
    if !(gfx1201 || gpu.arch_caps.is_gfx1100() || gpu.arch_caps.is_gfx1151()) {
        return Err(format!(
            "device {} is not gfx1201 / gfx1100 / gfx1151",
            gpu.arch
        ));
    }
    if cfg.loop_cfg.n_slot() != 48 || cfg.n_phys != 24 {
        return Err(format!(
            "not the Mini fixed schedule ({} visits over {} layers)",
            cfg.loop_cfg.n_slot(),
            cfg.n_phys
        ));
    }
    if !prefill_supported(bundle, gpu) {
        return Err("the blocked one-row body is unsupported on this load".into());
    }
    let (Some(gw), Some(gs)) = (bundle.gpu_weights.as_ref(), bundle.gpu_state.as_ref()) else {
        return Err("no gpu weights / state".into());
    };
    let Some(cap) = gw.xts_routes.as_ref() else {
        return Err("not a typed-XTS load".into());
    };
    if cap.n_layers != 24
        || cap.symmetric_layers != 24
        || !cap.unembed_symmetric
        || cap.awq_sidecars == 0
        || cap.down_k_physical != DOWN_K_PADDED
    {
        return Err(format!(
            "typed-XTS certificate not met (layers {}, symmetric {}, unembed {}, awq {}, down_k {})",
            cap.n_layers,
            cap.symmetric_layers,
            cap.unembed_symmetric,
            cap.awq_sidecars,
            cap.down_k_physical
        ));
    }
    if gs.prefill_routes.experts != PrefillActTier::A8 {
        return Err(format!(
            "expert tier {:?} is not A8",
            gs.prefill_routes.experts
        ));
    }
    if gfx1201 && !gpu.flags.gfx12_producer_quant_fused_enabled() {
        return Err("the fused producer recipe is off".into());
    }
    // The load's KV codec (F16 or Q8_0) is part of the decode key; both run
    // the frozen body, and a Q8 load without the FA2 attention is refused at
    // the load itself (`Inkling2GpuState::new_with_max_seq`).
    if !gs.attn_fa2 {
        return Err("the FA2 decode attention is off".into());
    }
    Ok(())
}

/// One plain sequential AR decode step: `token_id` at `pos` (the session
/// cursor), the unpadded-vocab logits in `logits`. Graph when admitted, the
/// incumbent eager decode otherwise (see the module docs for the policy).
pub fn forward_plain_ar_gpu(
    bundle: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    token_id: u32,
    pos: usize,
    logits: &mut Vec<f32>,
) -> Result<(), String> {
    // Before the first effect: a latched state takes no step at all.
    bundle.check_decode_health()?;
    if bundle.gpu_state.as_ref().is_some_and(|gs| gs.verify_open) {
        return Err("inkling2 decode: a verify window is open on this state".into());
    }
    let mut serve = match bundle.gpu_state.as_mut() {
        Some(gs) => gs.decode_serve.take().unwrap_or_default(),
        None => {
            *logits = forward_decode_gpu(bundle, gpu, token_id, pos)?;
            return Ok(());
        }
    };
    let r = serve.step(bundle, gpu, token_id, pos, logits);
    put_back_serve(bundle, serve);
    r
}

/// One tapped one-row step of the explicit DSpark route: the same as
/// [`forward_plain_ar_gpu`] (`token_id` at `pos`, the unpadded-vocab logits in
/// `logits`) with the row's DSpark taps (`[TAP_ROW]` F32: the streams entering
/// visits 5 / 23 / 41, then the final normalized hidden) written to `taps`. On
/// the PM4 backend (the product default on gfx1201 and gfx1100 when
/// `inkling2_redline_default` kept it for the attached drafter) it replays the
/// tapped identity, a separate retained tape from plain AR's; every other
/// backend (gfx1151, the kill switches, the HIP graph) runs the stock eager
/// tapped decode. Logits, state and taps are bitwise the stock tapped decode's.
pub fn forward_plain_ar_gpu_taps(
    bundle: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    token_id: u32,
    pos: usize,
    logits: &mut Vec<f32>,
    taps: &GpuTensor,
) -> Result<(), String> {
    bundle.check_decode_health()?;
    let mut serve = match bundle.gpu_state.as_mut() {
        Some(gs) => gs.decode_serve.take().unwrap_or_default(),
        None => {
            *logits = forward_decode_gpu_taps(bundle, gpu, token_id, pos, taps)?;
            return Ok(());
        }
    };
    let r = serve.step_taps(bundle, gpu, token_id, pos, logits, taps);
    put_back_serve(bundle, serve);
    r
}

/// Return the executor to the state after a step, latching `Quarantined` when
/// its PM4 route lost the retirement proof (the one place the executor's own
/// quarantine reaches the state's health).
fn put_back_serve(bundle: &mut Inkling2Bundle, serve: DecodeServe) {
    if let Some(gs) = bundle.gpu_state.as_mut() {
        if serve.quarantined() {
            gs.latch_decode_quarantined("retained PM4 retirement unproven");
        }
        gs.decode_serve = Some(serve);
    }
}

/// The serving counters of a load (`None` before its first served step).
pub fn serve_stats(bundle: &Inkling2Bundle) -> Option<ServeStats> {
    bundle
        .gpu_state
        .as_ref()
        .and_then(|gs| gs.decode_serve.as_ref())
        .map(DecodeServe::stats)
}

/// Quiesce and destroy the load's active PM4 tape and graph (idempotent).
/// Callers: the bundle's free path, and any caller about to change what a tape
/// names. `false` = retirement could not be proven and the Gpu's retained
/// owners are quarantined: the caller must not free what the tape names.
#[must_use]
pub fn release_decode_graph(bundle: &mut Inkling2Bundle, gpu: &mut Gpu) -> bool {
    if let Some(gs) = bundle.gpu_state.as_mut() {
        if let Some(mut serve) = gs.decode_serve.take() {
            let safe = serve.release(gpu);
            if !safe {
                gs.latch_decode_quarantined("retained PM4 retirement unproven at release");
            }
            return safe;
        }
    }
    true
}

/// Whether the daemon should enable the load's retained replay controller (PM4)
/// by default: the admitted row on exact gfx1201 or gfx1100, on one device,
/// with no drafter, and
/// [`PM4_DEFAULT_ON`]. A fact of the load's typed certificate and recipe
/// ([`admit_row`]), never of the model name, file name or weight-format label.
pub fn retained_default_qualified(bundle: &Inkling2Bundle, gpu: &Gpu) -> bool {
    PM4_DEFAULT_ON
        && (gpu.arch_caps.is_gfx1201() || gpu.arch_caps.is_gfx1100())
        && admit_row(bundle, gpu).is_ok()
}

/// Whether the tapped one-row identity (the explicit DSpark route's C1 rows on
/// a retained tape) is qualified on this load's card: exact gfx1201 or gfx1100
/// with the plain row qualified and [`PM4_TAPPED_DEFAULT_ON`]. gfx1151 is never
/// qualified (PM4 is refused there; its tapped rows run eager). A fact of the
/// load and the device, never of a model name.
pub fn retained_tapped_qualified(bundle: &Inkling2Bundle, gpu: &Gpu) -> bool {
    PM4_TAPPED_DEFAULT_ON
        && (gpu.arch_caps.is_gfx1201() || gpu.arch_caps.is_gfx1100())
        && retained_default_qualified(bundle, gpu)
}

/// The typed retained-PM4 facts of a load, as `inkling2_redline_default`
/// reads them.
pub fn retained_facts(
    bundle: &Inkling2Bundle,
    gpu: &Gpu,
) -> hipfire_runtime::config::Inkling2Retained {
    hipfire_runtime::config::Inkling2Retained {
        plain_ar: retained_default_qualified(bundle, gpu),
        tapped_dspark: retained_tapped_qualified(bundle, gpu),
    }
}

/// The named reason an unpinned load on exact gfx1151 runs the incumbent eager
/// decode: the HIP graph has no measured win there, so it is armed only by an
/// explicit `HIPFIRE_REPLAY_BACKEND` request (`hip`, or the refused-by-name
/// `redline`). The daemon's model default rewrites the controller's request to
/// `Hip` for a non-qualified load, so the explicit request is read from the
/// process config, not from `gpu.replay.request()`.
pub fn gfx1151_unpinned_eager(gpu: &Gpu) -> Option<EagerReason> {
    if !gpu.arch_caps.is_gfx1151() {
        return None;
    }
    let explicit = hipfire_config::process_value("HIPFIRE_REPLAY_BACKEND")
        .as_deref()
        .is_some_and(|v| v != "auto");
    if explicit {
        return None;
    }
    Some(EagerReason::Ineligible(
        "gfx1151: HIP graph not the default (no measured win; HIPFIRE_REPLAY_BACKEND=hip arms it)"
            .into(),
    ))
}

/// Lab fault seam of the served path ([`DecodePm4::lab_plant_fault_after_stage`]):
/// the next retained PM4 replay at `pos` of this load fails after its input was
/// staged. One-shot; creates the load's serving state if it has none. Compiled
/// only under `cfg(test)` / the `lab` feature.
#[cfg(any(test, feature = "lab"))]
pub fn lab_plant_pm4_fault_after_stage(bundle: &mut Inkling2Bundle, pos: usize) {
    if let Some(gs) = bundle.gpu_state.as_mut() {
        gs.decode_serve
            .get_or_insert_with(DecodeServe::new)
            .pm4
            .lab_plant_fault_after_stage(pos);
    }
}

#[cfg(test)]
mod health_tests {
    use super::*;
    use crate::config::Inkling2Config;
    use crate::gpu::{DecodeHealth, Inkling2GpuState};
    use crate::weights::xts_tests::weights_with;
    use std::collections::HashMap;

    fn bundle() -> Inkling2Bundle {
        Inkling2Bundle {
            config: Inkling2Config::from_metadata_json(crate::TEST_METADATA).unwrap(),
            weights: weights_with(HashMap::new(), None),
            state: Default::default(),
            eos_tok: 0,
            gpu_weights: None,
            gpu_state: Some(Inkling2GpuState::cpu_stub()),
        }
    }

    /// A failed R replay after stage latches `NeedsReset`; the second step at
    /// the same position is refused at the entry gate, before any effect, so
    /// it can reach neither the graph nor the eager step.
    #[test]
    fn a_second_step_after_a_failed_replay_is_refused_with_zero_launches() {
        let mut b = bundle();
        b.gpu_state.as_mut().unwrap().seq_pos = 7;
        let fx0 = hip_bridge::memory_effects::snapshot();
        b.gpu_state
            .as_mut()
            .unwrap()
            .latch_decode_needs_reset("inkling2 pm4: replay at pos 7 failed (Proven): wait");
        let e = b.check_decode_health().unwrap_err();
        assert_eq!(e.health, DecodeHealth::NeedsReset);
        let msg: String = e.into();
        assert!(msg.contains("needs a session reset"), "{msg}");
        assert_eq!(b.decode_health(), DecodeHealth::NeedsReset);
        let fx = hip_bridge::memory_effects::snapshot().since(fx0);
        assert_eq!(fx.launches, 0);
        assert_eq!((fx.htod, fx.dtod, fx.dtoh, fx.memset), (0, 0, 0, 0));
        assert_eq!(b.gpu_state.as_ref().unwrap().seq_pos, 7);
        assert!(b.gpu_state.as_ref().unwrap().decode_serve.is_none());
    }

    /// The executor's own PM4 quarantine reaches the state's health, and an
    /// unproven release is a `Quarantined` refusal, never an eager route.
    #[test]
    fn an_unproven_release_quarantines_the_state() {
        let mut b = bundle();
        let msg = DecodeServe::unproven(&mut b, "pm4 release failed".into());
        assert!(msg.contains("quarantined"), "{msg}");
        assert_eq!(b.decode_health(), DecodeHealth::Quarantined);
        assert!(b
            .check_decode_health()
            .is_err_and(|e| e.health == DecodeHealth::Quarantined));
    }
}
