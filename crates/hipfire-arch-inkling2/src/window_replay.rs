// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Retained executor of the fixed-eight target verify window: the key
//! ([`WindowKey`]), the outcome types and the single-slot controller
//! ([`WindowExec`]).
//!
//! A window is one forward of `N = 8` rows at committed count `P`. The executor
//! records that forward once per [`WindowKey`] and replays it as ONE checked PM4
//! submission on the load's single prepared indirect buffer. Everything around
//! the forward (the ticket, undo, verdict, publication, trim, ingestion) stays
//! with its owner: the executor sees only `stage` (outside capture) and `body`
//! (capture-clean, kernel dispatches only), both supplied by the caller.
//!
//! ```text
//! window          what runs                                          outcome
//! 1st of a key    stage, eager body (fixes the body-only census)     Completed{Warm}
//! 2nd             stage, body while the recorder is open (sample)    Completed{Record}
//! 3rd (P' > P)    stage, body while the recorder is open; both       Completed{Record}
//!                 recordings compared (symbol, owning object, grid,
//!                 block, LDS, padded kernarg bytes), ZERO position
//!                 bindings, calibrated prepare
//! later, same key stage, join, one checked retired submit, no HIP     Completed{Hit}
//!                 body launch
//! anything else   key / layout changed: release, start again          (miss)
//! ```
//!
//! Every warm and record window is a real window: its body ran on HIP, its
//! outputs are consumed. A recording that does not qualify (census, structure,
//! a position binding, prepare) only declines the *tape* after a successful
//! body: the window completes once, the recipe goes sticky-declined, and the
//! caller's existing eager engine takes every later window as a clean
//! [`PrebodyDecline`].
//!
//! Failure classes ([`WindowFailure`]): once `stage` began, any error is a
//! failure of that ticket and is never retried or re-forwarded. Retirement
//! proven (the device joined, or R reported `Proven`): the caller restores
//! entry state and latches `NeedsReset`. Retirement not proven: the executor is
//! quarantined, the Gpu's retained owners are quarantined and no GPU rollback
//! is legal (`Quarantined`).
//!
//! The executor never touches the C1 one-row tape: the load's PM4 slot
//! ([`crate::decode_replay::Pm4Slot`]) holds exactly one active owner, hands
//! over by proving the queue idle, shutting the prepared route down and
//! re-arming the controller (never `leave_pm4`), and clears the old identity
//! before the new owner claims the namespace.

use crate::decode_replay::{fold_shared_scratch, pm4_dev_opt_in, DecodePm4};
use crate::gpu::{DecodeHealth, Inkling2GpuState};
use hip_bridge::memory_effects::{self, MemoryEffects};
use rdna_compute::replay::{
    RecordedKernargSnapshot, ReplayCaptureSummary, ReplayQuiescence, ReplayState,
};
use rdna_compute::Gpu;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fmt::Debug;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Route-identity key a window tape latches on the controller. A window
/// namespace, never the C1 [`crate::decode_replay::PM4_ROUTE_KEY`].
pub const WINDOW_ROUTE_KEY: u64 = 0x494e_4b32_5744_3031;

static NEXT_WINDOW_GENERATION: AtomicU64 = AtomicU64::new(1);

/// A process-unique generation for [`WindowKey::load_generation`]: take a fresh
/// one at every load and every window-arena replacement, so no key can ever
/// equal one of a previous owner of the same addresses.
pub fn fresh_window_generation() -> u64 {
    NEXT_WINDOW_GENERATION.fetch_add(1, Ordering::Relaxed)
}

/// Device and queue owner of a window tape: the device ordinal and the owned
/// HIP stream (0 = none yet) the window's HIP side runs on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WindowOwner {
    pub device_id: i32,
    pub queue: u64,
}

impl WindowOwner {
    /// The owner the Gpu presents right now.
    pub fn of(gpu: &Gpu) -> Self {
        Self {
            device_id: gpu.device_id,
            queue: gpu
                .active_stream
                .as_ref()
                .map_or(0, |s| s.as_raw() as usize as u64),
        }
    }
}

/// Full-equality key of a retained window tape. Nothing that varies per window
/// (P, token ids, positions, the caller's tap or output addresses, the
/// ticket's generation) is part of it.
///
/// `layout_epoch` carries the layout fingerprint of the window arena (bases and
/// extents of every region the body bakes) folded with the scratch growth
/// epoch; the executor adds the fingerprint of everything the Gpu itself can
/// see ([`gpu_fingerprint`]) and re-checks both on every replay.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct WindowKey {
    pub load_generation: u64,
    pub layout_epoch: u64,
    pub owner: WindowOwner,
    pub schedule: u64,
    pub capacity: u64,
    pub recipe: u64,
    pub n: u8,
    pub sites_bits: u8,
    pub bucket: (u32, u32),
    pub taps: bool,
}

impl WindowKey {
    /// Identity string latched on the controller for this key and Gpu layout.
    fn identity(&self, gpu_layout: u64) -> String {
        format!(
            "ink2-win8;gen={};epoch={};dev={};queue={:x};sched={:016x};cap={:016x};recipe={:016x};n={};sites={:#04x};bucket={}-{};taps={};gpu={gpu_layout:016x}",
            self.load_generation,
            self.layout_epoch,
            self.owner.device_id,
            self.owner.queue,
            self.schedule,
            self.capacity,
            self.recipe,
            self.n,
            self.sites_bits,
            self.bucket.0,
            self.bucket.1,
            self.taps,
        )
    }

    /// The census identity: everything but the layout epoch (a window of the
    /// same bucket on a re-laid-out arena resolves no module the first one did
    /// not).
    fn census_id(&self) -> WindowKey {
        let mut k = self.clone();
        k.layout_epoch = 0;
        k
    }

    /// The decline identity: the recipe, whatever bucket it is in.
    fn sticky_id(&self) -> StickyId {
        StickyId {
            load_generation: self.load_generation,
            recipe: self.recipe,
            n: self.n,
            sites_bits: self.sites_bits,
            taps: self.taps,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct StickyId {
    load_generation: u64,
    recipe: u64,
    n: u8,
    sites_bits: u8,
    taps: bool,
}

/// Fold of everything a recorded window blob can name that the Gpu itself can
/// see: the device, the owned stream, the scratch growth epoch and the shared
/// scratch of every Inkling-2 body. A pointee that moved changes it.
pub fn gpu_fingerprint(gpu: &Gpu) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut fold = |p: usize| {
        h = (h.rotate_left(5) ^ p as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
    };
    let owner = WindowOwner::of(gpu);
    fold(owner.device_id as usize);
    fold(owner.queue as usize);
    fold(rdna_compute::scratch::scratch_growth_epoch() as usize);
    fold_shared_scratch(gpu, &mut fold);
    h
}

/// What kind of window a completed call was.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowKind {
    /// The body ran on HIP without a recording: the first window of a key (it
    /// fixes the census), a window at a position the calibration could not use,
    /// or a window whose recorder refused to open.
    Warm,
    /// The body ran on HIP while the recorder was open (a calibration sample,
    /// or the second sample that prepared the tape; a recording that failed its
    /// census still ran as a real window).
    Record,
    /// One checked retired PM4 submission, zero HIP body launches.
    Hit,
}

/// Why the executor took no part in this window before anything ran: the
/// caller still holds a valid ticket and takes its existing eager engine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PrebodyDecline {
    /// The load did not opt in.
    Disabled,
    /// Only the full eight-row window is retained.
    Width(u8),
    /// `HIPFIRE_GRAPH=0` / `HIPFIRE_AR_GRAPH=0`.
    GraphKilled,
    /// PM4 is not the retained transport of this device.
    NotPm4(String),
    /// Somebody else's capture, recorder or prepared route (never evicted).
    Foreign(String),
    /// The key names another device / queue owner than the Gpu presents.
    OwnerMismatch,
    /// An owned whole-step submission of the load was not proven retired (the
    /// owned route is quarantined). Resident owned programs alone never decline
    /// a window: each owned step blocks to retirement.
    OwnedUnretired,
    /// An earlier tape decline of this recipe and load generation.
    Sticky(String),
}

/// Whether the device is proven idle after a failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowProof {
    /// Retirement observed (a clean device join, or R's `Proven`): the caller
    /// may roll back on HIP, then latch `NeedsReset`.
    Proven,
    /// Retirement not observed: no GPU call at all, `Quarantined`.
    Unproven,
}

/// Where a failed window failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FailStage {
    Stage,
    Body,
    Join,
    Handoff,
    Replay,
    Quarantined,
}

/// A failure after the window's stage began: propagate, never re-forward.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowFailure {
    pub proof: WindowProof,
    pub stage: FailStage,
    pub reason: String,
}

impl WindowFailure {
    /// The decode health the failure leaves: `NeedsReset` once the caller has
    /// rolled back (proven), `Quarantined` (unproven).
    pub fn health(&self) -> DecodeHealth {
        match self.proof {
            WindowProof::Proven => DecodeHealth::NeedsReset,
            WindowProof::Unproven => DecodeHealth::Quarantined,
        }
    }

    /// Latch [`Self::health`] on the state. The caller calls it AFTER its
    /// rollback (proven) and instead of any rollback (unproven).
    pub fn latch(&self, gs: &mut Inkling2GpuState) {
        match self.health() {
            DecodeHealth::Quarantined => gs.latch_decode_quarantined(self.reason.clone()),
            _ => gs.latch_decode_needs_reset(self.reason.clone()),
        }
    }
}

/// The outcome of [`crate::decode_replay::Pm4Slot::execute_window8`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WindowExecOutcome {
    Completed { kind: WindowKind },
    PrebodyDecline(PrebodyDecline),
    Failed(WindowFailure),
}

/// Per-call evidence of the last executed window (tests and the ledger).
#[derive(Clone, Debug)]
pub struct WindowReport {
    pub kind: WindowKind,
    pub pos: usize,
    /// Kernel launches `body` issued on HIP in this call (0 on a hit).
    pub body_launches: u64,
    /// Memory operations inside the body bracket (the recorder bracket on a
    /// record window).
    pub body_effects: MemoryEffects,
    /// Recorded launches == prepared dispatches (0 until a recording closed).
    pub nodes: usize,
    /// The tape was declined after a successful body, and why.
    pub tape_declined: Option<String>,
    pub record_ns: u64,
    pub prepare_ns: u64,
    pub submit_ns: u64,
}

/// Cumulative counters of one load's window executor.
#[derive(Clone, Debug, Default)]
pub struct WindowStats {
    pub warm_windows: u64,
    pub record_windows: u64,
    pub hits: u64,
    /// A held tape or sample that the next key did not match.
    pub misses: u64,
    pub prebody_declines: u64,
    pub failures: u64,
    /// Tapes declined after a successful body.
    pub tape_declines: u64,
    /// Of those, refusals of a dynamic binding (position-tracking kernarg,
    /// declared kernarg / grid binding, GDN frame).
    pub dynamic_binding_refusals: u64,
    pub prepares: u64,
    pub releases: u64,
    /// C1 -> window and window -> C1 handovers of the slot.
    pub handoffs_in: u64,
    pub handoffs_out: u64,
    /// Sum of prepared dispatch counts over all hits.
    pub dispatched_nodes: u64,
    /// HIP kernel launches observed around checked submits (must stay 0).
    pub hit_hip_launches: u64,
    pub last_warm_launches: u64,
    pub nodes: usize,
    pub command_dwords: u32,
    pub queue_id: u64,
}

struct Calibrating {
    key: WindowKey,
    gpu_layout: u64,
    pos: usize,
    shape: String,
    full: String,
    snapshot: RecordedKernargSnapshot,
    /// Cleared by a session reset: the sample is discarded at the next call.
    valid: bool,
}

struct Ready {
    key: WindowKey,
    gpu_layout: u64,
    identity: String,
    count: usize,
    queue_id: u64,
}

enum Phase {
    Idle,
    Calibrating(Calibrating),
    Ready(Ready),
}

/// The window controller of one load (metadata only: arenas and journals stay
/// with their owners).
pub struct WindowExec {
    enabled: bool,
    /// Per census identity: the body-only launch count of its warm window.
    warm: HashMap<WindowKey, u64>,
    phase: Phase,
    sticky: HashMap<StickyId, String>,
    quarantined: bool,
    stats: WindowStats,
    last: Option<WindowReport>,
    symbols: Vec<String>,
    #[cfg(any(test, feature = "lab"))]
    planted_hit_fault: Option<ReplayQuiescence>,
}

struct Refusal {
    dynamic: bool,
    reason: String,
}

impl Refusal {
    fn new(reason: impl Into<String>) -> Self {
        Self {
            dynamic: false,
            reason: reason.into(),
        }
    }
    fn dynamic(reason: impl Into<String>) -> Self {
        Self {
            dynamic: true,
            reason: reason.into(),
        }
    }
}

fn is_gdn_symbol(kernel: &str) -> bool {
    kernel == "gated_delta_net_q8_fast"
        || kernel == "gated_delta_net_q8_fast_slots"
        || kernel.starts_with("gated_delta_net_q8_compact")
}

/// Why a recorded launch is dynamic, if it is: a declared grid binding, a
/// declared kernarg binding, or a GDN frame counter (the Q8 GDN kernels
/// reserve a requantization frame per replay). A window body names none.
fn dynamic_refusal(
    kernel: &str,
    grid_bound: bool,
    declared_kernargs: usize,
) -> Option<&'static str> {
    if grid_bound {
        Some("dynamic grid binding")
    } else if declared_kernargs > 0 {
        Some("declared dynamic kernarg binding")
    } else if is_gdn_symbol(kernel) {
        Some("GDN frame binding (this target has no recurrent matrix state)")
    } else {
        None
    }
}

/// SHA-256 over the recorded launches of `gpu`'s controller. `kernargs` folds
/// the padded kernarg bytes (the full digest); without it the digest names the
/// structure: symbol, owning code object, grid, block and LDS.
fn recording_digest(gpu: &Gpu, kernargs: bool) -> Result<String, Refusal> {
    let mut h = Sha256::new();
    for (i, l) in gpu.replay.recorded_launches().iter().enumerate() {
        let artifact = l.artifact.as_ref().ok_or_else(|| {
            Refusal::new(format!("launch {i} {}: no owning code object", l.kernel))
        })?;
        h.update((l.kernel.len() as u64).to_le_bytes());
        h.update(l.kernel.as_bytes());
        h.update(artifact.id().0);
        for v in l.grid.into_iter().chain(l.block).chain([l.shared_mem]) {
            h.update(v.to_le_bytes());
        }
        if kernargs {
            h.update((l.kernarg.len() as u64).to_le_bytes());
            h.update(&l.kernarg);
        }
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// Drain the device (every stream: the stage may have been issued on the null
/// stream, the previous window's exports on the owned one).
fn join(gpu: &Gpu) -> Result<(), String> {
    gpu.hip.device_synchronize().map_err(|e| format!("{e:?}"))
}

/// The host conversion caches key on a raw source pointer: an eager op between
/// windows (or a body that rewrote the source) must never find them valid.
fn invalidate_host_caches(gpu: &mut Gpu) {
    gpu.scratch.fp16_x_source_ptr = std::ptr::null_mut();
    gpu.scratch.fp8_x_source_ptr = std::ptr::null_mut();
}

impl WindowExec {
    pub fn new() -> Self {
        Self {
            enabled: false,
            warm: HashMap::new(),
            phase: Phase::Idle,
            sticky: HashMap::new(),
            quarantined: false,
            stats: WindowStats::default(),
            last: None,
            symbols: Vec::new(),
            #[cfg(any(test, feature = "lab"))]
            planted_hit_fault: None,
        }
    }

    /// Opt this load in or out. Admission (single Mini load, typed-XTS, FA2,
    /// tiers) is the caller's: [`crate::decode_serve::enable_window_tape`] is
    /// the checked path.
    pub fn set_enabled(&mut self, on: bool) {
        self.enabled = on;
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    pub fn stats(&self) -> &WindowStats {
        &self.stats
    }

    pub fn last_report(&self) -> Option<&WindowReport> {
        self.last.as_ref()
    }

    /// Unique recorded kernel symbols of the active tape, sorted.
    pub fn recorded_symbols(&self) -> &[String] {
        &self.symbols
    }

    /// Retirement of a window submission (or a device join under it) could not
    /// be proven: every owner the tape names is possibly in use.
    pub fn quarantined(&self) -> bool {
        self.quarantined
    }

    /// The key this executor holds the controller for (a calibration sample or a
    /// prepared tape).
    pub fn owner_key(&self) -> Option<&WindowKey> {
        match &self.phase {
            Phase::Idle => None,
            Phase::Calibrating(c) => Some(&c.key),
            Phase::Ready(r) => Some(&r.key),
        }
    }

    /// A prepared tape (not just a sample) is held.
    pub fn ready(&self) -> bool {
        matches!(self.phase, Phase::Ready(_))
    }

    /// The reason a recipe of this key was declined (sticky), if any.
    pub fn declined(&self, key: &WindowKey) -> Option<&str> {
        self.sticky.get(&key.sticky_id()).map(String::as_str)
    }

    /// A session reset: calibration samples are invalid. The controller holds
    /// the sample until the next call (or release) drops it; a prepared tape
    /// names only load-owned allocations and is revalidated on every hit.
    pub(crate) fn reset_session(&mut self) {
        if let Phase::Calibrating(c) = &mut self.phase {
            c.valid = false;
        }
    }

    /// Lab fault seam: the next hit fails after its stage and join, as a wait
    /// error with the given quiescence. Nothing is submitted. One-shot.
    #[cfg(any(test, feature = "lab"))]
    pub fn lab_plant_hit_fault(&mut self, quiescence: ReplayQuiescence) {
        self.planted_hit_fault = Some(quiescence);
    }

    fn quarantine(&mut self, gpu: &mut Gpu, reason: &str) {
        self.quarantined = true;
        gpu.quarantine_retained_replay_owners(reason.to_owned());
    }

    /// Prove the device idle, shut the prepared route down and re-arm the
    /// controller, then forget the held identity. Unproven quiescence keeps
    /// everything, quarantines the executor and returns `Err`.
    fn release_controller(&mut self, gpu: &mut Gpu) -> Result<(), String> {
        if matches!(self.phase, Phase::Idle) {
            return Ok(());
        }
        if let Err(e) = join(gpu) {
            let why = format!("inkling2 window: join before release failed: {e}");
            self.quarantine(gpu, &why);
            return Err(why);
        }
        if let Err(f) = gpu.replay.shutdown() {
            let why = format!("inkling2 window: shutdown failed: {}", f.error);
            if f.quiescence == ReplayQuiescence::Unknown {
                self.quarantine(gpu, &why);
            }
            return Err(why);
        }
        gpu.replay.rearm_after_layout_growth();
        self.phase = Phase::Idle;
        self.stats.releases += 1;
        Ok(())
    }

    /// Hand the controller back (the slot's window -> C1 / graph / owned
    /// handover, and the teardown release).
    pub(crate) fn yield_controller(&mut self, gpu: &mut Gpu) -> Result<(), String> {
        if matches!(self.phase, Phase::Idle) {
            return Ok(());
        }
        self.release_controller(gpu)?;
        self.stats.handoffs_out += 1;
        Ok(())
    }

    /// Teardown: same proof as a handover, no handover counted.
    pub(crate) fn release(&mut self, gpu: &mut Gpu) -> Result<(), String> {
        self.release_controller(gpu)
    }

    fn preflight(&self, gpu: &Gpu, c1: &DecodePm4, key: &WindowKey) -> Result<(), PrebodyDecline> {
        if !self.enabled {
            return Err(PrebodyDecline::Disabled);
        }
        if key.n != 8 {
            return Err(PrebodyDecline::Width(key.n));
        }
        if !(gpu.flags.graph_ar && gpu.flags.graph_forward != Some(false)) {
            return Err(PrebodyDecline::GraphKilled);
        }
        if !pm4_dev_opt_in(gpu) {
            return Err(PrebodyDecline::NotPm4(format!(
                "needs the redline PM4 transport on exact gfx1201 or gfx1100 (this device: {})",
                gpu.arch
            )));
        }
        if gpu.graphs.capture_mode {
            return Err(PrebodyDecline::Foreign(
                "inside a foreign graph capture".into(),
            ));
        }
        if gpu.replay.is_recording() {
            return Err(PrebodyDecline::Foreign(
                "a foreign recorder window is open".into(),
            ));
        }
        match gpu
            .active_stream
            .as_ref()
            .map(|s| gpu.hip.stream_is_capturing(s))
        {
            Some(Ok(false)) | None => {}
            Some(Ok(true)) => {
                return Err(PrebodyDecline::Foreign(
                    "the owned stream is capturing".into(),
                ))
            }
            Some(Err(e)) => return Err(PrebodyDecline::Foreign(format!("capture status: {e:?}"))),
        }
        if key.owner != WindowOwner::of(gpu) {
            return Err(PrebodyDecline::OwnerMismatch);
        }
        if let Some(why) = self.sticky.get(&key.sticky_id()) {
            return Err(PrebodyDecline::Sticky(why.clone()));
        }
        // An unknown owner of the controller is never evicted.
        let ours = c1.active_key().is_some() || !matches!(self.phase, Phase::Idle);
        let foreign = match gpu.replay.state() {
            ReplayState::Armed => None,
            ReplayState::Captured | ReplayState::Ready | ReplayState::ShadowValidated if ours => {
                None
            }
            s => Some(format!("the retained controller is {s:?} and not ours")),
        };
        if let Some(why) = foreign {
            return Err(PrebodyDecline::Foreign(why));
        }
        Ok(())
    }

    /// A failure at or after the stage: join the device and classify.
    fn fail(&mut self, gpu: &mut Gpu, stage: FailStage, reason: String) -> WindowExecOutcome {
        self.stats.failures += 1;
        let proof = match join(gpu) {
            Ok(()) => WindowProof::Proven,
            Err(e) => {
                let why = format!("{reason}; join failed: {e}");
                self.quarantine(gpu, &why);
                return WindowExecOutcome::Failed(WindowFailure {
                    proof: WindowProof::Unproven,
                    stage,
                    reason: why,
                });
            }
        };
        WindowExecOutcome::Failed(WindowFailure {
            proof,
            stage,
            reason,
        })
    }

    /// A failure whose device state is already known unproven.
    fn fail_unproven(
        &mut self,
        gpu: &mut Gpu,
        stage: FailStage,
        reason: String,
    ) -> WindowExecOutcome {
        self.stats.failures += 1;
        self.quarantine(gpu, &reason);
        WindowExecOutcome::Failed(WindowFailure {
            proof: WindowProof::Unproven,
            stage,
            reason,
        })
    }

    /// Decline the tape after a successful body: re-arm, forget, sticky.
    fn decline_tape(&mut self, gpu: &mut Gpu, key: &WindowKey, refusal: Refusal) -> String {
        gpu.replay.rearm_after_layout_growth();
        self.phase = Phase::Idle;
        self.stats.tape_declines += 1;
        if refusal.dynamic {
            self.stats.dynamic_binding_refusals += 1;
        }
        self.sticky
            .entry(key.sticky_id())
            .or_insert_with(|| refusal.reason.clone());
        refusal.reason
    }

    /// One window: see the module docs. `stage` (outside any capture: the host
    /// record, the ordered upload, the ticket's prepare copies) runs exactly
    /// once if the call gets past the pre-body checks, then `body` (kernel
    /// dispatches only) runs at most once, on HIP for a warm or record window
    /// and not at all for a hit. `pos` is the window's committed row count `P`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute<ES: Debug, EB: Debug>(
        &mut self,
        c1: &mut DecodePm4,
        gpu: &mut Gpu,
        key: &WindowKey,
        pos: usize,
        stage: impl FnOnce(&mut Gpu) -> Result<(), ES>,
        body: impl FnMut(&mut Gpu) -> Result<(), EB>,
    ) -> WindowExecOutcome {
        if self.quarantined {
            return WindowExecOutcome::Failed(WindowFailure {
                proof: WindowProof::Unproven,
                stage: FailStage::Quarantined,
                reason: "inkling2 window: executor quarantined (retirement unproven)".into(),
            });
        }
        if let Err(d) = self.preflight(gpu, c1, key) {
            self.stats.prebody_declines += 1;
            return WindowExecOutcome::PrebodyDecline(d);
        }
        // A window is a multi-row forward, never the one-row retained body.
        gpu.replay.enter_batched_forward();
        let gpu_layout = gpu_fingerprint(gpu);
        let outcome = self.route(c1, gpu, key, pos, gpu_layout, stage, body);
        invalidate_host_caches(gpu);
        outcome
    }

    #[allow(clippy::too_many_arguments)]
    fn route<ES: Debug, EB: Debug>(
        &mut self,
        c1: &mut DecodePm4,
        gpu: &mut Gpu,
        key: &WindowKey,
        pos: usize,
        gpu_layout: u64,
        stage: impl FnOnce(&mut Gpu) -> Result<(), ES>,
        body: impl FnMut(&mut Gpu) -> Result<(), EB>,
    ) -> WindowExecOutcome {
        // Evaluate what the slot holds against this window's key.
        match &self.phase {
            Phase::Ready(r) => {
                if r.key == *key && r.gpu_layout == gpu_layout && self.ready_ok(gpu, r) {
                    return self.hit(gpu, key, pos, stage, body);
                }
                self.stats.misses += 1;
                if let Err(e) = self.release_controller(gpu) {
                    return self.fail_unproven(gpu, FailStage::Handoff, e);
                }
            }
            Phase::Calibrating(c) => {
                if !c.valid || c.key != *key || c.gpu_layout != gpu_layout {
                    if c.key != *key || c.gpu_layout != gpu_layout {
                        self.stats.misses += 1;
                    }
                    if let Err(e) = self.release_controller(gpu) {
                        return self.fail_unproven(gpu, FailStage::Handoff, e);
                    }
                }
            }
            Phase::Idle => {}
        }
        let census_id = key.census_id();
        let Some(warm_launches) = self.warm.get(&census_id).copied() else {
            return self.warm_window(gpu, key, pos, stage, body);
        };
        self.record_window(c1, gpu, key, pos, warm_launches, stage, body)
    }

    fn ready_ok(&self, gpu: &Gpu, r: &Ready) -> bool {
        gpu.replay.state() == ReplayState::Ready
            && gpu.replay.prepared_pm4_plan_ready()
            && gpu.replay.route_identity(WINDOW_ROUTE_KEY) == Some(r.identity.as_str())
            && gpu
                .replay
                .prepared_route_identity()
                .is_some_and(|i| i.dispatch_count == r.count && i.queue_id == r.queue_id)
    }

    fn prune_warm(&mut self, generation: u64) {
        self.warm.retain(|k, _| k.load_generation == generation);
    }

    /// The first window of a census identity: stage, eager body.
    fn warm_window<ES: Debug, EB: Debug>(
        &mut self,
        gpu: &mut Gpu,
        key: &WindowKey,
        pos: usize,
        stage: impl FnOnce(&mut Gpu) -> Result<(), ES>,
        mut body: impl FnMut(&mut Gpu) -> Result<(), EB>,
    ) -> WindowExecOutcome {
        self.prune_warm(key.load_generation);
        if let Err(e) = stage(gpu) {
            return self.fail(
                gpu,
                FailStage::Stage,
                format!("inkling2 window: stage failed: {e:?}"),
            );
        }
        let fx0 = memory_effects::snapshot();
        let r = body(gpu);
        let fx = memory_effects::snapshot().since(fx0);
        if let Err(e) = r {
            return self.fail(
                gpu,
                FailStage::Body,
                format!("inkling2 window: warm body failed: {e:?}"),
            );
        }
        let mut declined = None;
        if fx.launches == 0 {
            declined = Some(self.decline_tape(
                gpu,
                key,
                Refusal::new("the warm body issued no kernel launch"),
            ));
        } else {
            self.warm.insert(key.census_id(), fx.launches);
            self.stats.last_warm_launches = fx.launches;
        }
        self.stats.warm_windows += 1;
        self.last = Some(WindowReport {
            kind: WindowKind::Warm,
            pos,
            body_launches: fx.launches,
            body_effects: fx,
            nodes: 0,
            tape_declined: declined,
            record_ns: 0,
            prepare_ns: 0,
            submit_ns: 0,
        });
        WindowExecOutcome::Completed {
            kind: WindowKind::Warm,
        }
    }

    /// Run the body on HIP with no recorder (the stage already ran): a window
    /// at a position the calibration cannot use, or a recorder that refused.
    fn eager_after_stage<EB: Debug>(
        &mut self,
        gpu: &mut Gpu,
        key: &WindowKey,
        pos: usize,
        mut body: impl FnMut(&mut Gpu) -> Result<(), EB>,
        declined: Option<Refusal>,
    ) -> WindowExecOutcome {
        gpu.replay.set_forward_eligible(false);
        let fx0 = memory_effects::snapshot();
        let r = body(gpu);
        let fx = memory_effects::snapshot().since(fx0);
        if let Err(e) = r {
            return self.fail(
                gpu,
                FailStage::Body,
                format!("inkling2 window: eager body failed: {e:?}"),
            );
        }
        let tape_declined = declined.map(|d| self.decline_tape(gpu, key, d));
        self.stats.warm_windows += 1;
        self.last = Some(WindowReport {
            kind: WindowKind::Warm,
            pos,
            body_launches: fx.launches,
            body_effects: fx,
            nodes: 0,
            tape_declined,
            record_ns: 0,
            prepare_ns: 0,
            submit_ns: 0,
        });
        WindowExecOutcome::Completed {
            kind: WindowKind::Warm,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn record_window<ES: Debug, EB: Debug>(
        &mut self,
        c1: &mut DecodePm4,
        gpu: &mut Gpu,
        key: &WindowKey,
        pos: usize,
        warm_launches: u64,
        stage: impl FnOnce(&mut Gpu) -> Result<(), ES>,
        mut body: impl FnMut(&mut Gpu) -> Result<(), EB>,
    ) -> WindowExecOutcome {
        // Claim the controller from the one-row tape: prove idle, shut down,
        // re-arm, clear its identity (never leave_pm4).
        if c1.active_key().is_some() {
            if let Err(e) = c1.release(gpu) {
                return self.fail_unproven(gpu, FailStage::Handoff, e);
            }
            self.stats.handoffs_in += 1;
        }
        let earlier_pos = match &self.phase {
            Phase::Calibrating(c) => Some(c.pos),
            _ => None,
        };
        if let Err(e) = stage(gpu) {
            return self.fail(
                gpu,
                FailStage::Stage,
                format!("inkling2 window: stage failed: {e:?}"),
            );
        }
        if earlier_pos.is_some_and(|p0| pos <= p0) {
            // The same (or an earlier) P: the sample cannot be differenced.
            // Consume the real window as frozen HIP and keep the sample.
            return self.eager_after_stage(gpu, key, pos, body, None);
        }
        // The stage may have grown or moved shared scratch: what the recording
        // bakes, and the identity it latches, is the layout AFTER the stage.
        let gpu_layout = gpu_fingerprint(gpu);
        let identity = key.identity(gpu_layout);
        let t0 = Instant::now();
        let opened = gpu
            .replay
            .begin_capture()
            .map_err(|e| format!("begin_capture refused: {e}"))
            .and_then(|()| {
                gpu.replay.set_forward_eligible(true);
                gpu.replay.note_route_identity(WINDOW_ROUTE_KEY, &identity)
            });
        if let Err(reason) = opened {
            // Nothing was recorded and the body has not run: this is a valid
            // window on plain HIP; the recipe is declined.
            gpu.replay.rearm_after_layout_growth();
            self.phase = Phase::Idle;
            return self.eager_after_stage(gpu, key, pos, body, Some(Refusal::new(reason)));
        }
        let fx0 = memory_effects::snapshot();
        let r = body(gpu);
        let fx = memory_effects::snapshot().since(fx0);
        if let Err(e) = r {
            gpu.replay.rearm_after_layout_growth();
            self.phase = Phase::Idle;
            return self.fail(
                gpu,
                FailStage::Body,
                format!("inkling2 window: recording body failed: {e:?}"),
            );
        }
        let summary = gpu.replay.finish_capture();
        gpu.replay.set_forward_eligible(false);
        if let Err(e) = join(gpu) {
            gpu.replay.rearm_after_layout_growth();
            self.phase = Phase::Idle;
            return self.fail_unproven(
                gpu,
                FailStage::Join,
                format!("inkling2 window: join after the recording failed: {e}"),
            );
        }
        let record_ns = t0.elapsed().as_nanos() as u64;
        self.stats.record_windows += 1;
        let t1 = Instant::now();
        let prior = match std::mem::replace(&mut self.phase, Phase::Idle) {
            Phase::Calibrating(c) => Some(c),
            _ => None,
        };
        let analysed = self.analyse(
            gpu,
            &fx,
            summary,
            warm_launches,
            &identity,
            prior.as_ref(),
            pos,
        );
        let mut nodes = 0;
        let mut tape_declined = None;
        match analysed {
            Ok(Analysed { count, shape, full }) => {
                nodes = count;
                match prior {
                    None => {
                        self.phase = Phase::Calibrating(Calibrating {
                            key: key.clone(),
                            gpu_layout,
                            pos,
                            shape,
                            full,
                            snapshot: gpu.replay.snapshot_recorded_kernargs(),
                            valid: true,
                        });
                    }
                    Some(_) => match self.prepare(gpu, count, &identity) {
                        Ok(r) => {
                            self.phase = Phase::Ready(Ready {
                                key: key.clone(),
                                gpu_layout,
                                identity,
                                count,
                                queue_id: r,
                            });
                        }
                        Err(refusal) => tape_declined = Some(self.decline_tape(gpu, key, refusal)),
                    },
                }
            }
            Err(refusal) => tape_declined = Some(self.decline_tape(gpu, key, refusal)),
        }
        let prepare_ns = t1.elapsed().as_nanos() as u64;
        self.last = Some(WindowReport {
            kind: WindowKind::Record,
            pos,
            body_launches: fx.launches,
            body_effects: fx,
            nodes,
            tape_declined,
            record_ns,
            prepare_ns,
            submit_ns: 0,
        });
        WindowExecOutcome::Completed {
            kind: WindowKind::Record,
        }
    }

    /// Census and cross-recording checks of the recording just closed.
    #[allow(clippy::too_many_arguments)]
    fn analyse(
        &mut self,
        gpu: &mut Gpu,
        fx: &MemoryEffects,
        summary: Result<ReplayCaptureSummary, &'static str>,
        warm_launches: u64,
        identity: &str,
        prior: Option<&Calibrating>,
        pos: usize,
    ) -> Result<Analysed, Refusal> {
        let summary = summary.map_err(|e| Refusal::new(format!("finish_capture: {e}")))?;
        let count = summary.launch_count;
        let body_launches = gpu.replay.retained_body_launches();
        if count == 0
            || fx.launches as usize != count
            || body_launches != count
            || count as u64 != warm_launches
        {
            return Err(Refusal::new(format!(
                "capture census: recorded {count} / body launches in the window {} / retained body {body_launches} / warm HIP body {warm_launches}",
                fx.launches
            )));
        }
        if (fx.htod, fx.dtod, fx.dtoh, fx.memset) != (0, 0, 0, 0)
            || !gpu.replay.capture_window_effects().replayable()
        {
            return Err(Refusal::new(format!(
                "capture bracket is not transfer-free: {fx:?}"
            )));
        }
        if gpu.replay.route_identity(WINDOW_ROUTE_KEY) != Some(identity) {
            return Err(Refusal::new("the window route identity was not latched"));
        }
        for (i, l) in gpu.replay.recorded_launches().iter().enumerate() {
            if let Some(why) = dynamic_refusal(
                &l.kernel,
                l.grid_binding.is_some(),
                l.declared_kernarg_bindings().len(),
            ) {
                return Err(Refusal::dynamic(format!("launch {i} {}: {why}", l.kernel)));
            }
        }
        let shape = recording_digest(gpu, false)?;
        let full = recording_digest(gpu, true)?;
        if let Some(c) = prior {
            if c.shape != shape {
                return Err(Refusal::new(
                    "the two recordings differ in symbol, owning object, grid, block or LDS",
                ));
            }
            match gpu
                .replay
                .synthesize_position_bindings(&c.snapshot, c.pos, pos)
            {
                Ok(0) => {}
                Ok(n) => {
                    return Err(Refusal::dynamic(format!(
                        "{n} position-tracking kernarg scalar(s) between the recordings"
                    )))
                }
                Err(e) => {
                    return Err(Refusal::dynamic(format!(
                        "kernargs differ between the recordings: {e}"
                    )))
                }
            }
            if c.full != full {
                return Err(Refusal::new(
                    "the two recordings differ in padded kernarg bytes",
                ));
            }
        }
        Ok(Analysed { count, shape, full })
    }

    /// Calibrated PM4 prepare of the second recording.
    fn prepare(&mut self, gpu: &mut Gpu, count: usize, identity: &str) -> Result<u64, Refusal> {
        let (n, dwords, queue) = gpu
            .replay
            .prepare_pm4_prefix_calibrated(gpu.device_id as usize, count)
            .map_err(|e| Refusal::new(format!("PM4 prepare: {e}")))?;
        if n != count
            || gpu.replay.state() != ReplayState::Ready
            || gpu.replay.route_identity(WINDOW_ROUTE_KEY) != Some(identity)
            || gpu
                .replay
                .prepared_route_identity()
                .is_none_or(|i| i.dispatch_count != count || i.queue_id != queue)
        {
            return Err(Refusal::new(format!(
                "prepare: {n} dispatches of {count}, state {:?}",
                gpu.replay.state()
            )));
        }
        let mut syms: Vec<String> = gpu
            .replay
            .recorded_launches()
            .iter()
            .map(|l| l.kernel.clone())
            .collect();
        syms.sort();
        syms.dedup();
        self.symbols = syms;
        self.stats.prepares += 1;
        self.stats.nodes = count;
        self.stats.command_dwords = dwords;
        self.stats.queue_id = queue;
        Ok(queue)
    }

    /// One checked submit: stage, join, submit, retire.
    fn hit<ES: Debug, EB: Debug>(
        &mut self,
        gpu: &mut Gpu,
        key: &WindowKey,
        pos: usize,
        stage: impl FnOnce(&mut Gpu) -> Result<(), ES>,
        body: impl FnMut(&mut Gpu) -> Result<(), EB>,
    ) -> WindowExecOutcome {
        let count = match &self.phase {
            Phase::Ready(r) => r.count,
            _ => unreachable!("hit without a prepared tape"),
        };
        if let Err(e) = stage(gpu) {
            return self.fail(
                gpu,
                FailStage::Stage,
                format!("inkling2 window: stage failed: {e:?}"),
            );
        }
        // The stage's copies (and every earlier export / restore / ingest on
        // any stream) must have completed before the independent PM4 queue may
        // read or write.
        if let Err(e) = join(gpu) {
            return self.fail_unproven(
                gpu,
                FailStage::Join,
                format!("inkling2 window: join before the submit failed: {e}"),
            );
        }
        invalidate_host_caches(gpu);
        // Re-evaluate immediately before the submit: a stage that grew or moved
        // shared scratch makes the held tape stale. The window is still a real
        // window: release the tape and run the body on HIP (a miss).
        let still_ready = match &self.phase {
            Phase::Ready(r) => r.gpu_layout == gpu_fingerprint(gpu) && self.ready_ok(gpu, r),
            _ => false,
        };
        if !still_ready {
            self.stats.misses += 1;
            if let Err(e) = self.release_controller(gpu) {
                return self.fail_unproven(gpu, FailStage::Handoff, e);
            }
            return self.eager_after_stage(gpu, key, pos, body, None);
        }
        #[cfg(any(test, feature = "lab"))]
        let planted = self.planted_hit_fault.take();
        #[cfg(not(any(test, feature = "lab")))]
        let planted: Option<ReplayQuiescence> = None;
        let fx0 = memory_effects::snapshot();
        let t0 = Instant::now();
        let submitted = match planted {
            Some(q) => Err((format!("planted host fault after stage at pos {pos}"), q)),
            // SAFETY: the key, the Gpu fingerprint, the route identity and the
            // prepared plan were re-validated just above; the caller's key
            // carries the arena layout fingerprint, and the tape names only
            // load-owned allocations.
            None => {
                unsafe { gpu.replay_pm4_routed_checked(pos) }.map_err(|f| (f.error, f.quiescence))
            }
        };
        let submit_ns = t0.elapsed().as_nanos() as u64;
        let fx = memory_effects::snapshot().since(fx0);
        self.stats.hit_hip_launches += fx.launches;
        match submitted {
            Ok(()) => {
                let dispatched = gpu
                    .replay
                    .prepared_route_identity()
                    .map_or(0, |i| i.dispatch_count);
                self.stats.hits += 1;
                self.stats.dispatched_nodes += dispatched as u64;
                self.last = Some(WindowReport {
                    kind: WindowKind::Hit,
                    pos,
                    body_launches: fx.launches,
                    body_effects: fx,
                    nodes: dispatched,
                    tape_declined: None,
                    record_ns: 0,
                    prepare_ns: 0,
                    submit_ns,
                });
                if dispatched != count {
                    // Cannot happen after ready_ok; if it does the submit ran
                    // the wrong plan and the window's outputs are not a body.
                    let why = format!(
                        "inkling2 window: prepared dispatches {dispatched} != tape {count}"
                    );
                    gpu.replay.poison(why.clone());
                    return self.fail(gpu, FailStage::Replay, why);
                }
                WindowExecOutcome::Completed {
                    kind: WindowKind::Hit,
                }
            }
            Err((e, q)) => {
                // Execution may have begun: no commit, no retry, this recipe
                // never replays again on this load generation.
                let why = format!("inkling2 window: replay at pos {pos} failed ({q:?}): {e}");
                gpu.replay.poison(why.clone());
                if let Phase::Ready(r) = &self.phase {
                    self.sticky
                        .entry(r.key.sticky_id())
                        .or_insert_with(|| why.clone());
                }
                self.stats.failures += 1;
                match q {
                    ReplayQuiescence::Proven => WindowExecOutcome::Failed(WindowFailure {
                        proof: WindowProof::Proven,
                        stage: FailStage::Replay,
                        reason: why,
                    }),
                    ReplayQuiescence::Unknown => {
                        self.quarantine(gpu, &why);
                        WindowExecOutcome::Failed(WindowFailure {
                            proof: WindowProof::Unproven,
                            stage: FailStage::Replay,
                            reason: why,
                        })
                    }
                }
            }
        }
    }
}

impl Default for WindowExec {
    fn default() -> Self {
        Self::new()
    }
}

struct Analysed {
    count: usize,
    shape: String,
    full: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key() -> WindowKey {
        WindowKey {
            load_generation: 3,
            layout_epoch: 5,
            owner: WindowOwner {
                device_id: 0,
                queue: 0x1000,
            },
            schedule: 7,
            capacity: 9,
            recipe: 11,
            n: 8,
            sites_bits: 7,
            bucket: (129, 192),
            taps: false,
        }
    }

    /// Every field is part of the key's full equality and of the identity the
    /// controller latches (an equal-looking key of another layout can never
    /// select a tape recorded for this one).
    #[test]
    fn every_field_discriminates_the_key_and_the_identity() {
        let k = key();
        let variants: Vec<(&str, WindowKey)> = vec![
            (
                "load_generation",
                WindowKey {
                    load_generation: 4,
                    ..k.clone()
                },
            ),
            (
                "layout_epoch",
                WindowKey {
                    layout_epoch: 6,
                    ..k.clone()
                },
            ),
            (
                "owner.device",
                WindowKey {
                    owner: WindowOwner {
                        device_id: 1,
                        ..k.owner
                    },
                    ..k.clone()
                },
            ),
            (
                "owner.queue",
                WindowKey {
                    owner: WindowOwner {
                        queue: 0x2000,
                        ..k.owner
                    },
                    ..k.clone()
                },
            ),
            (
                "schedule",
                WindowKey {
                    schedule: 8,
                    ..k.clone()
                },
            ),
            (
                "capacity",
                WindowKey {
                    capacity: 10,
                    ..k.clone()
                },
            ),
            (
                "recipe",
                WindowKey {
                    recipe: 12,
                    ..k.clone()
                },
            ),
            ("n", WindowKey { n: 7, ..k.clone() }),
            (
                "sites_bits",
                WindowKey {
                    sites_bits: 3,
                    ..k.clone()
                },
            ),
            (
                "bucket.lo",
                WindowKey {
                    bucket: (130, 192),
                    ..k.clone()
                },
            ),
            (
                "bucket.hi",
                WindowKey {
                    bucket: (129, 193),
                    ..k.clone()
                },
            ),
            (
                "taps",
                WindowKey {
                    taps: true,
                    ..k.clone()
                },
            ),
        ];
        for (what, v) in &variants {
            assert_ne!(*v, k, "{what}");
            assert_ne!(v.identity(1), k.identity(1), "{what}: identity");
        }
        assert_ne!(
            k.identity(1),
            k.identity(2),
            "the Gpu-side layout is in the identity"
        );
        assert_eq!(k.identity(1), key().identity(1));
    }

    /// The census identity drops only the layout epoch; the decline identity
    /// keeps the recipe, whatever bucket or layout it was recorded in.
    #[test]
    fn census_and_sticky_identities() {
        let k = key();
        let relaid = WindowKey {
            layout_epoch: 99,
            ..k.clone()
        };
        assert_eq!(k.census_id(), relaid.census_id());
        let other_bucket = WindowKey {
            bucket: (193, 2048),
            ..k.clone()
        };
        assert_ne!(k.census_id(), other_bucket.census_id());
        assert_eq!(k.sticky_id(), other_bucket.sticky_id());
        assert_ne!(
            k.sticky_id(),
            WindowKey {
                recipe: 12,
                ..k.clone()
            }
            .sticky_id()
        );
        assert_ne!(
            k.sticky_id(),
            WindowKey {
                load_generation: 4,
                ..k.clone()
            }
            .sticky_id()
        );
        assert_ne!(
            k.sticky_id(),
            WindowKey {
                taps: true,
                ..k.clone()
            }
            .sticky_id()
        );
    }

    #[test]
    fn failure_classes_map_to_health() {
        let proven = WindowFailure {
            proof: WindowProof::Proven,
            stage: FailStage::Replay,
            reason: "x".into(),
        };
        assert_eq!(proven.health(), DecodeHealth::NeedsReset);
        let unproven = WindowFailure {
            proof: WindowProof::Unproven,
            ..proven.clone()
        };
        assert_eq!(unproven.health(), DecodeHealth::Quarantined);
    }

    #[test]
    fn dynamic_launches_are_refused() {
        assert_eq!(dynamic_refusal("add_f32", false, 0), None);
        assert!(dynamic_refusal("add_f32", true, 0)
            .unwrap()
            .contains("grid"));
        assert!(dynamic_refusal("add_f32", false, 1)
            .unwrap()
            .contains("kernarg"));
        for gdn in [
            "gated_delta_net_q8_fast",
            "gated_delta_net_q8_fast_slots",
            "gated_delta_net_q8_compact_x",
        ] {
            assert!(
                dynamic_refusal(gdn, false, 0).unwrap().contains("GDN"),
                "{gdn}"
            );
        }
        assert_eq!(dynamic_refusal("gated_delta_net_q4", false, 0), None);
    }

    #[test]
    fn generations_are_fresh() {
        let a = fresh_window_generation();
        let b = fresh_window_generation();
        assert!(b > a);
    }
}
