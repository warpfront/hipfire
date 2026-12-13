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
//! Owned whole-step program (exact gfx1100 and exact gfx1201, the R9700): the default one-row step there is ONE certified railgun
//! program ([`crate::owned_program`], routed by [`crate::owned_route`], admitted per token by
//! [`crate::railgun_decode`]) in place of the retained PM4 tape, which stays the fail-closed fallback: every
//! refusal (a G4 table or live-stack drift, an allocation without registry provenance, an unadmitted codec or
//! bucket, a prepare error) routes the whole token to the retained PM4 route before anything is staged, sticky
//! per load or bucket and logged once. The policy is resolved once per load ([`owned_default_policy`]): exact
//! gfx1100 or exact gfx1201 by `ArchCaps`, and `HIPFIRE_INKLING2_OWNED_DECODE` not `0`. That one switch also gates the
//! allocation registry ([`owned_registry_prelude`]) the admission rests on; with it set to `0` the load takes
//! the retained PM4 route with no registry.
//!
//! The default requests an attempt, not the speedup on any card: the program attaches only under a G4
//! admission authority (`ExactOrigin`, the probed card; or `RedlineParity`, same arch and PCI device/revision
//! with a device join, hazard memory observed in VRAM, a served plan no weaker than Redline's census, Redline's
//! retained PM4 active and no local veto; never the veto). The first-load self-check and `hipfire qualify
//! --g4` can only veto, and the self-check cannot see scalar-cache invalidate failures. Pinned parity cells
//! are gfx1201 Q8 only; with no authority the load declines to the retained PM4/Redline route.
//!
//! The program's receipt corpus resolves explicit (lab) -> installed pack -> per-user directory
//! ([`crate::owned_program::resolve_corpus`]). With none, the first owned attempt (after the retained-PM4 warm
//! token has warmed the hot cache) builds the per-user one by running the shipped `railgun-jit-corpus
//! from-cache` for the load's codec program, then prepares on the same load; a missing tool, failure or timeout
//! is that load's sticky decline and the retained PM4 route serves. The registry follows: it is enabled only
//! when a corpus resolves or the tool is locatable ([`registry_enabled`]).
//!
//! Kill switch: the existing graph switches. `HIPFIRE_GRAPH=0` or
//! `HIPFIRE_AR_GRAPH=0` (the process-config spelling `experimental.graph.*`)
//! make every step eager (PM4 included). `HIPFIRE_REPLAY_BACKEND=hip` keeps the
//! graph. The default is ON for the admitted row; the owned program's own switch is described above.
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
    pm4_dev_opt_in, pm4_refusal, DecodeGraph, GraphStats, Pm4Route, Pm4Slot, Pm4Stats, SlotOwner,
    StepRoute,
};
use crate::decode_step::ensure_decode_arena;
use crate::gpu::{DecodeHealth, DecodeHealthError, DOWN_K_PADDED};
use crate::gpu_prefill::{forward_decode_gpu, forward_decode_gpu_taps, prefill_supported};
use crate::owned_load_report::{build_rows, OwnedLoadPrep, OwnedLoadReport, ScratchPregrow};
use crate::owned_route::{OwnedStep, Preload};
use crate::window_replay::{PrebodyDecline, WindowExecOutcome, WindowKey, WindowStats};
use hipfire_dispatch::pipeline::PrefillActTier;
use rdna_compute::arch_caps::ArchCaps;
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

/// The per-load route policy of the owned decode programs. Resolved once per load, at its first
/// served step ([`owned_default_policy`]: `TryQualifiedGfx1100` on exact gfx1100, `StrictGfx1151` on exact
/// gfx1151 and `TryQualifiedGfx1201` on exact gfx1201, with the kill switch [`OWNED_ENV`] not set to `0`), or
/// installed explicitly by a lab harness ([`install_owned_policy`]). `PM4_DEFAULT_ON` is unchanged: the owned
/// program is attempted where the retained PM4 route runs (gfx1100, gfx1201) or in place of the unpinned eager
/// return (gfx1151), and every refusal routes the token to the incumbent.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OwnedDecodePolicy {
    #[default]
    Incumbent,
    /// Exact gfx1100: the owned program through the retained PM4 route (G4-admitted): the default there
    /// ([`owned_default_policy`]), or installed by a lab harness.
    TryQualifiedGfx1100,
    /// Exact gfx1151 (Halo): the owned whole-step program on the I2 Halo window owner, strict
    /// `UnreceiptedSystem`, no G4 attach and no device identity: the default there ([`owned_default_policy`]),
    /// or installed by a lab harness. Nothing on Halo is qualified. On any other card it is the incumbent.
    StrictGfx1151,
    /// Exact gfx1201 (R9700): the owned program through the retained PM4 route like gfx1100, G4-admitted on
    /// the authenticated pinned gfx1201 table (`ExactOrigin` on the origin board, `RedlineParity` elsewhere),
    /// which keeps every System the plan derives: the default there ([`owned_default_policy`]), or installed
    /// by a lab harness. On any other card it is the incumbent.
    TryQualifiedGfx1201,
}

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
    /// Exact gfx1151 owned route: the frozen eager warm token of a bucket (committed normally). It
    /// resolves every lazily built module and scratch the plan sink needs before the first owned collection
    /// of the bucket; there is no PM4 tape and hence no R warm token on Halo.
    OwnedWarm,
}

impl std::fmt::Display for EagerReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Killed => write!(f, "killed (HIPFIRE_GRAPH=0 / HIPFIRE_AR_GRAPH=0)"),
            Self::Ineligible(r) => write!(f, "not admitted: {r}"),
            Self::ArenaRefused(r) => write!(f, "decode arena refused: {r}"),
            Self::Sticky(r) => write!(f, "sticky eager: {r}"),
            Self::OwnedWarm => write!(f, "halo owned route: frozen eager warm token"),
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
    /// The owned whole-step program: one admitted submit that retired and committed (gfx1100 G4-admitted;
    /// gfx1151 strict on the Halo window owner).
    Owned,
}

impl ServeRoute {
    /// The backend whose launches the step actually used.
    pub fn backend(&self) -> DecodeBackend {
        match self {
            Self::Graph(StepRoute::Replay) => DecodeBackend::Graph,
            Self::Pm4(Pm4Route::Replay) => DecodeBackend::Pm4,
            Self::Owned => DecodeBackend::Pm4,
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
    /// The exclusive active owner of the load's one PM4 slot.
    pub pm4_owner: SlotOwner,
    /// The window executor's counters (all zero while the option is off).
    pub window: WindowStats,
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

/// What a step does with the result of [`DecodeServe::pick`]. A `pick` error is the incumbent's routing: an
/// eager step with its typed reason (a foreign graph capture included), never a hard error; only an unproven
/// release refuses, and the health latch refuses before any of this runs.
#[derive(Debug, PartialEq, Eq)]
enum PickRoute {
    Backend(DecodeBackend),
    Eager(EagerReason),
    Refuse(String),
}

fn route_of_pick(p: Result<DecodeBackend, Pick>) -> PickRoute {
    match p {
        Ok(b) => PickRoute::Backend(b),
        Err(Pick::Unproven(why)) => PickRoute::Refuse(why),
        Err(Pick::Eager(why)) => PickRoute::Eager(why),
    }
}

/// The eager reason of somebody else's graph capture (the graph state, or the owned stream capturing; an
/// unreadable stream status counts as capturing). `capturing` is `None` when the Gpu has no owned stream.
fn foreign_capture(capture_mode: bool, capturing: Option<bool>) -> Option<EagerReason> {
    if capture_mode {
        return Some(EagerReason::Ineligible(
            "inside a foreign graph capture".into(),
        ));
    }
    if capturing == Some(true) {
        return Some(EagerReason::Ineligible(
            "the owned stream is capturing".into(),
        ));
    }
    None
}

/// The per-load serving state (one graph executor and one PM4 executor per load).
pub struct DecodeServe {
    graph: DecodeGraph,
    pm4: Pm4Slot,
    /// The PM4 route was left (sticky): its tape is released and the replay
    /// controller poisoned so the graph may run.
    pm4_left: bool,
    counts: ServeCounts,
    last: Option<ServeRoute>,
    arena_refusal: Option<String>,
    /// The first eager reason / graph arm was reported on stderr.
    announced: bool,
    /// The first committed owned step was reported on stderr (`announced` is first-wins and the first token of
    /// every load is the retained PM4 warm token, so it cannot carry this marker).
    owned_announced: bool,
    /// The per-load owned-route policy: `None` until the first served step resolves it (or a lab harness
    /// installs it), then immutable for the load.
    policy: Option<OwnedDecodePolicy>,
    /// The owned route's controller and registered objects.
    owned: owned_glue::OwnedRoute,
    /// Lab: the schedule asks R for these tokens (per-call bypass).
    #[cfg(feature = "lab")]
    lab_route_r: bool,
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
            pm4: Pm4Slot::new(true, false),
            pm4_left: false,
            counts: ServeCounts::default(),
            last: None,
            arena_refusal: None,
            announced: false,
            owned_announced: false,
            policy: None,
            owned: owned_glue::OwnedRoute::default(),
            #[cfg(feature = "lab")]
            lab_route_r: false,
        }
    }

    /// The owned route's snapshot.
    pub fn owned_stats(&self) -> owned_glue::OwnedStats {
        self.owned.stats()
    }

    /// The load's owned-route policy (immutable per load): `Incumbent` until the first served step resolves it.
    pub fn owned_policy(&self) -> OwnedDecodePolicy {
        self.policy.unwrap_or_default()
    }

    /// A fresh session (the decode state was reset): lifts the owned route's session-sticky decline and
    /// invalidates the window executor's calibration samples.
    pub(crate) fn reset_session(&mut self) {
        self.owned.reset_session();
        self.pm4.reset_session();
    }

    /// Release both executors (change 7): the owned program (idle: every owned step blocks to retirement;
    /// a quarantined program is retained, never dropped) and the dormant R tape. `false` = unproven.
    fn owned_release(&mut self, gpu: &mut Gpu) -> bool {
        let safe = self.owned.release(gpu);
        if !safe {
            gpu.quarantine_retained_replay_owners("the owned program's retirement is unproven");
        }
        safe
    }

    /// One token through the owned route (the PM4-eligible branch of [`Self::step`] only).
    fn owned_step(
        &mut self,
        bundle: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        token_id: u32,
        pos: usize,
        logits: &mut Vec<f32>,
    ) -> OwnedStep {
        let warmed = self.pm4.warmed(false);
        let declined_before = self.owned.first_decline_seen();
        let r = {
            let owned_glue::OwnedRoute {
                ctl,
                tables,
                selfcheck,
                ..
            } = &mut self.owned;
            let mut host = owned_glue::GpuHost {
                bundle: &mut *bundle,
                gpu: &mut *gpu,
                tables,
                selfcheck,
                warmed,
                vet_at_bucket_start: false,
            };
            ctl.step(&mut host, token_id, pos, logits)
        };
        if !declined_before {
            if let Some((scope, reason, bucket)) = self.owned.stats().first_decline {
                eprintln!(
                    "[inkling2] owned decode declined ({scope:?}, {reason:?}, bucket {bucket:?}); the token runs on retained PM4"
                );
            }
        }
        // The load is warm and its first owned step ran: prepare and vet the other bucket programs now.
        if self
            .owned
            .take_preload_due(matches!(r, OwnedStep::Committed))
        {
            self.owned_preload(bundle, gpu, false);
        }
        // Lab: the cumulative route ledger after every owned decision (`HIPFIRE_LAB_INKLING2_OWNED_LEDGER=1`),
        // so the daemon's serve log carries the final counters of a battery (STATUS gates 4 and 6).
        #[cfg(feature = "lab")]
        if owned_ledger_log() {
            let st = self.owned.stats();
            eprintln!(
                "[inkling2] owned ledger pos={pos} {:?} first_decline={:?} first_failure={:?} quarantined={}",
                st.counters, st.first_decline, st.first_failure, st.quarantined
            );
        }
        match r {
            OwnedStep::Failed { health, message } => {
                let message = if health == DecodeHealth::NeedsReset {
                    // Invalidate both executable identities: the dormant R tape goes too.
                    match self.pm4.release(gpu) {
                        Ok(()) => bundle
                            .check_decode_health()
                            .err()
                            .map_or(message, String::from),
                        Err(e) => {
                            if self.pm4.quarantined() {
                                gpu.quarantine_retained_replay_owners(e.clone());
                            }
                            Self::unproven(bundle, e)
                        }
                    }
                } else {
                    bundle
                        .check_decode_health()
                        .err()
                        .map_or(message, String::from)
                };
                OwnedStep::Failed { health, message }
            }
            other => other,
        }
    }

    /// The load's eager prepare of every other bucket program, run once right after the first committed owned
    /// step (the earliest point the load is warm: the plan sink collects a body only after the warm token): each
    /// program the controller can still keep resident is collected, authored, admitted, lowered, attached and
    /// vetted now, the self-check at the first position of its bucket, so no later bucket switch of the load
    /// prepares and no request pays a self-check that has a memo (a memo hit costs a file read). A decline or
    /// a failed prepare declines that bucket exactly as it would at its first token; it never refuses the load.
    /// On exact gfx1151 only a bucket whose frozen warm token already ran can be prepared, so the rest prepare
    /// at their first token.
    fn owned_preload(&mut self, bundle: &mut Inkling2Bundle, gpu: &mut Gpu, halo: bool) {
        let plans = match crate::decode_step::plan_decode_step_buckets(bundle, gpu) {
            Ok(p) => p,
            Err(e) => {
                eprintln!(
                    "[inkling2] owned resident programs: no bucket plan ({e}); each bucket prepares at its first token"
                );
                return;
            }
        };
        let declined_before = self.owned.first_decline_seen();
        let (prepares0, runs0, memo0) = (
            self.owned.counters().prepares,
            self.owned.selfcheck.runs,
            self.owned.selfcheck.memo_clean,
        );
        let started = std::time::Instant::now();
        let pm4_warm = self.pm4.warmed(false);
        for plan in plans {
            let bucket = owned_glue::bucket_of(&plan.key);
            let warmed = if halo {
                self.owned.warmed_for(&bucket)
            } else {
                pm4_warm
            };
            let r = {
                let owned_glue::OwnedRoute {
                    ctl,
                    tables,
                    selfcheck,
                    ..
                } = &mut self.owned;
                let mut host = owned_glue::GpuHost {
                    bundle: &mut *bundle,
                    gpu: &mut *gpu,
                    tables,
                    selfcheck,
                    warmed,
                    vet_at_bucket_start: true,
                };
                ctl.preload(&mut host, &plan.key, bucket, bucket.lo.saturating_sub(1))
            };
            if r == Preload::Failed {
                break;
            }
        }
        let st = self.owned.stats();
        let prepared = st.counters.prepares - prepares0;
        if prepared > 0 {
            eprintln!(
                "{}",
                preload_summary(
                    prepared,
                    st.selfcheck.runs - runs0,
                    st.selfcheck.memo_clean - memo0,
                    st.resident,
                    started.elapsed().as_secs_f64() * 1e3,
                )
            );
        }
        if !declined_before {
            if let Some((scope, reason, bucket)) = st.first_decline {
                eprintln!(
                    "[inkling2] owned decode declined ({scope:?}, {reason:?}, bucket {bucket:?}) while preparing the bucket programs ahead; that bucket runs on the incumbent route"
                );
            }
        }
    }

    /// One token of the exact-gfx1201 (R9700) owned route: the PM4-eligible branch of [`Self::step`] under
    /// [`OwnedDecodePolicy::TryQualifiedGfx1201`]. The route is [`Self::owned_step`] (R's own warm token is the
    /// load's warm path: the first token of the load is the incumbent's eager warm token, a bypass that counts
    /// nothing; a refusal runs the incumbent PM4 controller for the whole token before anything is staged) with
    /// the decline discipline of the Halo hook (shared with it) in front of it:
    ///
    /// * a session-sticky decline (an earlier state-inconsistency plan error) runs the incumbent for this token
    ///   without planning the owned route again, counted as a sticky hit, until a reset lifts it;
    /// * a step plan that fails is never silent: one log line, one `plan_declines` count (also a fallback
    ///   token). A stale visit cursor or tag latches the decline for the session; any other plan error (an
    ///   input the incumbent refuses with its own error) declines this token only.
    fn gfx1201_owned_step(
        &mut self,
        bundle: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        token_id: u32,
        pos: usize,
        logits: &mut Vec<f32>,
    ) -> OwnedStep {
        if self.owned.take_session_sticky_token() {
            return OwnedStep::ToR;
        }
        if let Err(e) = crate::decode_step::plan_decode_step_with(bundle, gpu, pos, false) {
            let session = crate::decode_step::visit_state_inconsistency(bundle, pos).is_some();
            self.owned.decline_plan(e.clone(), session);
            let lasts = if session {
                "the owned route stays declined until the session resets"
            } else {
                "this token only"
            };
            eprintln!(
                "[inkling2] gfx1201 owned decode declined (plan error: {e}); the token runs on retained PM4; {lasts}"
            );
            return OwnedStep::ToR;
        }
        self.owned_step(bundle, gpu, token_id, pos, logits)
    }

    /// One token on the Halo owned route: exact gfx1151 with [`OwnedDecodePolicy::StrictGfx1151`],
    /// reached from [`Self::step`] in place of the unpinned-Halo eager return. The controller
    /// ([`crate::owned_route::OwnedController::step`]) decides everything the XTX route's controller decides;
    /// this method only supplies the Halo halves of its host:
    ///
    /// * warm: there is no PM4 tape and no R warm token on Halo, so the first token of every bucket runs the
    ///   frozen eager step (committed normally; it resolves every lazily built module and scratch of the
    ///   frozen body the plan sink collects) and the controller sees `warmed == false` for it (a bypass:
    ///   nothing latched, no fallback counted);
    /// * refusal (`ToR`): the whole token runs the unchanged stock eager step with the PM mix still bound,
    ///   before anything is staged; the controller's sticky masks make a load or bucket refusal stick, with
    ///   `sticky_hits` / `fallback_tokens` counted;
    /// * failure at or after stage: the health is latched through the host and the error returned, never
    ///   retried on any backend.
    fn halo_owned_step(
        &mut self,
        bundle: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        token_id: u32,
        pos: usize,
        logits: &mut Vec<f32>,
        why: EagerReason,
    ) -> Result<(), String> {
        // The conflicts `eligibility` did not reach (it returns at the unpinned-gfx1151 reason before its
        // foreign-capture check): never share the stream with a capture or a recorder.
        let capturing = gpu
            .active_stream
            .as_ref()
            .map(|s| gpu.hip.stream_is_capturing(s).unwrap_or(true));
        if let Some(conflict) = foreign_capture(gpu.graphs.capture_mode, capturing) {
            return self.eager_step(bundle, gpu, token_id, pos, logits, conflict);
        }
        if gpu.replay.is_recording() || gpu.replay.is_g0_observing() {
            let conflict = EagerReason::Ineligible("a retained replay recorder is active".into());
            return self.eager_step(bundle, gpu, token_id, pos, logits, conflict);
        }
        if let Err(e) = ensure_decode_arena(gpu, bundle) {
            self.arena_refusal = Some(e.clone());
            let why = EagerReason::ArenaRefused(e);
            return self.eager_step(bundle, gpu, token_id, pos, logits, why);
        }
        // A session-sticky decline (an earlier state-inconsistency plan error): the incumbent runs the token
        // without planning the owned route again, until a reset lifts it.
        if self.owned.take_session_sticky_token() {
            return self.eager_step(bundle, gpu, token_id, pos, logits, why);
        }
        let bucket = match crate::decode_step::plan_decode_step_with(bundle, gpu, pos, false) {
            Ok(plan) => owned_glue::bucket_of(&plan.key),
            Err(e) => {
                // Never silent: one log line and one counter per plan error. A stale visit cursor or tag
                // latches the decline for the session (no token-by-token flapping); any other plan error
                // (an input the incumbent refuses with its own error) declines this token only.
                let session = crate::decode_step::visit_state_inconsistency(bundle, pos).is_some();
                self.owned.decline_plan(e.clone(), session);
                let lasts = if session {
                    "the owned route stays declined until the session resets"
                } else {
                    "this token only"
                };
                eprintln!(
                    "[inkling2] halo owned decode declined (plan error: {e}); the token runs on the eager path; {lasts}"
                );
                return self.eager_step(bundle, gpu, token_id, pos, logits, why);
            }
        };
        let warmed = self.owned.warmed_for(&bucket);
        let declined_before = self.owned.first_decline_seen();
        let r = {
            let owned_glue::OwnedRoute {
                ctl,
                tables,
                selfcheck,
                ..
            } = &mut self.owned;
            let mut host = owned_glue::GpuHost {
                bundle: &mut *bundle,
                gpu: &mut *gpu,
                tables,
                selfcheck,
                warmed,
                vet_at_bucket_start: false,
            };
            ctl.step(&mut host, token_id, pos, logits)
        };
        if !declined_before {
            if let Some((scope, reason, bucket)) = self.owned.stats().first_decline {
                eprintln!(
                    "[inkling2] halo owned decode declined ({scope:?}, {reason:?}, bucket {bucket:?}); the token runs on the eager path"
                );
            }
        }
        #[cfg(feature = "lab")]
        if owned_ledger_log() {
            let st = self.owned.stats();
            eprintln!(
                "[inkling2] halo owned ledger pos={pos} {:?} warm_steps={} first_decline={:?} first_failure={:?} quarantined={} router_twin={}",
                st.counters,
                st.warm_steps,
                st.first_decline,
                st.first_failure,
                st.quarantined,
                rdna_compute::owned_subst::halo_router_pm_selected()
            );
        }
        match r {
            OwnedStep::Committed => {
                if !self.owned_announced {
                    self.owned_announced = true;
                    eprintln!(
                        "[inkling2] decode backend: owned whole-step railgun program ({:?})",
                        OwnedDecodePolicy::StrictGfx1151
                    );
                }
                if self.owned.take_preload_due(true) {
                    self.owned_preload(bundle, gpu, true);
                }
                self.last = Some(ServeRoute::Owned);
                Ok(())
            }
            OwnedStep::ToR if !warmed => {
                self.announce(
                    "halo owned (frozen eager warm token; strict UnreceiptedSystem, no G4)",
                );
                crate::decode_step::forward_decode_frozen(bundle, gpu, token_id, pos, logits)?;
                self.owned.mark_warm(bucket);
                self.counts.eager += 1;
                self.last = Some(ServeRoute::Eager(EagerReason::OwnedWarm));
                Ok(())
            }
            OwnedStep::ToR => self.eager_step(bundle, gpu, token_id, pos, logits, why),
            OwnedStep::Failed { message, .. } => Err(bundle
                .check_decode_health()
                .err()
                .map_or(message, String::from)),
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
            pm4_owner: self.pm4.owner(),
            window: self.pm4.window().stats().clone(),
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

    /// The load's one PM4 slot (C1 and window owners).
    pub fn slot(&self) -> &Pm4Slot {
        &self.pm4
    }

    pub fn slot_mut(&mut self) -> &mut Pm4Slot {
        &mut self.pm4
    }

    /// One fixed-eight window through the load's PM4 slot (see
    /// [`crate::window_replay`]). The caller takes the serving state out of
    /// the bundle ([`take_decode_serve`]) so `stage` and `body` may borrow the
    /// bundle, and puts it back ([`restore_decode_serve`]). Resident owned
    /// whole-step programs do not stop it: every owned step blocks to
    /// retirement, so a resident program is idle between steps, exactly as when
    /// the one-row C1 tape takes a token beside it. Only an owned submission
    /// whose retirement was not proven (the owned route is quarantined) makes
    /// the window decline before any effect.
    pub fn execute_window8<ES: std::fmt::Debug, EB: std::fmt::Debug>(
        &mut self,
        gpu: &mut Gpu,
        key: &WindowKey,
        pos: usize,
        stage: impl FnOnce(&mut Gpu) -> Result<(), ES>,
        body: impl FnMut(&mut Gpu) -> Result<(), EB>,
    ) -> WindowExecOutcome {
        if self.owned.is_quarantined() {
            return WindowExecOutcome::PrebodyDecline(PrebodyDecline::OwnedUnretired);
        }
        self.pm4.execute_window8(gpu, key, pos, stage, body)
    }

    /// Whether retirement of a PM4 submission could not be proven: the load's
    /// owners must not be freed or reused.
    pub fn quarantined(&self) -> bool {
        if self.owned.is_quarantined() {
            return true;
        }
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
        if !self.owned_release(gpu) {
            safe = false;
        }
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
        let capturing = gpu
            .active_stream
            .as_ref()
            .map(|s| gpu.hip.stream_is_capturing(s).unwrap_or(true));
        if let Some(why) = foreign_capture(gpu.graphs.capture_mode, capturing) {
            return Err(why);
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
        // The window executor may hold the one prepared IB: the C1 tape, the
        // HIP graph and the owned route all take it back by proving it idle.
        if let Err(e) = self.pm4.yield_window(gpu) {
            return Err(Pick::Unproven(format!(
                "window tape release before the step failed: {e}"
            )));
        }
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

    fn step_device_head(
        &mut self,
        bundle: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        token_id: u32,
        pos: usize,
        dst: &GpuTensor,
        host_scratch: &mut Vec<f32>,
    ) -> Result<(), String> {
        let policy = *self
            .policy
            .get_or_insert_with(|| owned_default_policy(&gpu.arch_caps));
        #[cfg(feature = "lab")]
        let lab_route_r = self.lab_route_r;
        #[cfg(not(feature = "lab"))]
        let lab_route_r = false;
        match route_of_pick(self.pick(bundle, gpu)) {
            PickRoute::Refuse(why) => Err(Self::unproven(bundle, why)),
            PickRoute::Eager(why) => {
                if halo_owned_selected(
                    policy,
                    gpu.arch_caps.is_gfx1151(),
                    lab_route_r,
                    &why,
                    gfx1151_unpinned_eager(gpu).as_ref(),
                ) {
                    self.halo_owned_step(bundle, gpu, token_id, pos, host_scratch, why)?;
                    return crate::lanes::upload_row(gpu, host_scratch, dst);
                }
                self.announce(&format!("eager ({why})"));
                crate::gpu_prefill::forward_decode_device_head(bundle, gpu, token_id, pos, dst)?;
                self.counts.eager += 1;
                self.last = Some(ServeRoute::Eager(why));
                Ok(())
            }
            PickRoute::Backend(backend) => {
                self.step_picked_backend(
                    bundle,
                    gpu,
                    token_id,
                    pos,
                    host_scratch,
                    backend,
                    policy,
                    lab_route_r,
                )?;
                crate::lanes::upload_row(gpu, host_scratch, dst)
            }
        }
    }

    fn step(
        &mut self,
        bundle: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        token_id: u32,
        pos: usize,
        logits: &mut Vec<f32>,
    ) -> Result<(), String> {
        let policy = *self
            .policy
            .get_or_insert_with(|| owned_default_policy(&gpu.arch_caps));
        #[cfg(feature = "lab")]
        let lab_route_r = self.lab_route_r;
        #[cfg(not(feature = "lab"))]
        let lab_route_r = false;
        let backend = match route_of_pick(self.pick(bundle, gpu)) {
            PickRoute::Backend(b) => b,
            PickRoute::Refuse(why) => return Err(Self::unproven(bundle, why)),
            PickRoute::Eager(why) => {
                // Exact gfx1151 under the Halo policy: the owned program takes the token the unpinned-Halo
                // eager return would have taken (after the health, kill, arena, admitted-row and, below,
                // conflict checks; before that return).
                if halo_owned_selected(
                    policy,
                    gpu.arch_caps.is_gfx1151(),
                    lab_route_r,
                    &why,
                    gfx1151_unpinned_eager(gpu).as_ref(),
                ) {
                    return self.halo_owned_step(bundle, gpu, token_id, pos, logits, why);
                }
                return self.eager_step(bundle, gpu, token_id, pos, logits, why);
            }
        };
        self.step_picked_backend(
            bundle,
            gpu,
            token_id,
            pos,
            logits,
            backend,
            policy,
            lab_route_r,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn step_picked_backend(
        &mut self,
        bundle: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        token_id: u32,
        pos: usize,
        logits: &mut Vec<f32>,
        backend: DecodeBackend,
        policy: OwnedDecodePolicy,
        lab_route_r: bool,
    ) -> Result<(), String> {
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
        if let Some(hook) = owned_hook(backend, policy, lab_route_r, gpu.arch_caps.is_gfx1201()) {
            let r = match hook {
                OwnedHook::Gfx1100 => self.owned_step(bundle, gpu, token_id, pos, logits),
                OwnedHook::Gfx1201 => self.gfx1201_owned_step(bundle, gpu, token_id, pos, logits),
            };
            match r {
                OwnedStep::Committed => {
                    if !self.owned_announced {
                        self.owned_announced = true;
                        eprintln!(
                            "[inkling2] decode backend: owned whole-step railgun program ({policy:?})"
                        );
                    }
                    self.last = Some(ServeRoute::Owned);
                    return Ok(());
                }
                OwnedStep::ToR => {}
                OwnedStep::Failed { message, .. } => return Err(message),
            }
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

/// [`forward_plain_ar_gpu`] that writes the unpadded-vocab logits directly
/// into `dst` on the device when taking the eager decode path (no D2H / H2D
/// round-trip). Backend paths (owned, PM4, HIP graph) run [`forward_plain_ar_gpu`]
/// into `host_scratch` and upload once.
pub(crate) fn forward_plain_ar_device_gpu(
    bundle: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    token_id: u32,
    pos: usize,
    dst: &GpuTensor,
    host_scratch: &mut Vec<f32>,
) -> Result<(), String> {
    bundle.check_decode_health()?;
    if bundle.gpu_state.as_ref().is_some_and(|gs| gs.verify_open) {
        return Err("inkling2 decode: a verify window is open on this state".into());
    }
    let mut serve = match bundle.gpu_state.as_mut() {
        Some(gs) => gs.decode_serve.take().unwrap_or_default(),
        None => {
            return crate::gpu_prefill::forward_decode_device_head(bundle, gpu, token_id, pos, dst);
        }
    };
    let r = serve.step_device_head(bundle, gpu, token_id, pos, dst, host_scratch);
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

/// Take the load's serving state out of the bundle (a fresh one when the load
/// has none yet), so a caller whose closures borrow the bundle can drive
/// [`DecodeServe::execute_window8`]. Pair with [`restore_decode_serve`].
pub fn take_decode_serve(bundle: &mut Inkling2Bundle) -> Option<DecodeServe> {
    bundle
        .gpu_state
        .as_mut()
        .map(|gs| gs.decode_serve.take().unwrap_or_default())
}

/// Put the serving state back, latching `Quarantined` when a window or C1
/// submission lost its retirement proof.
pub fn restore_decode_serve(bundle: &mut Inkling2Bundle, serve: DecodeServe) {
    put_back_serve(bundle, serve);
}

/// Opt the load in to the retained fixed-eight window tape. Admission is the
/// one-row row's ([`admit_row`]: the Mini fixed schedule, typed-XTS, A8 tier,
/// FA2) on a PM4-enabled exact device. Disabled by default; plain AR, the C1
/// tape and default dispatch are unchanged either way.
pub fn enable_window_tape(bundle: &mut Inkling2Bundle, gpu: &Gpu) -> Result<(), String> {
    admit_row(bundle, gpu)?;
    if !pm4_dev_opt_in(gpu) {
        return Err(format!(
            "the window tape needs the redline PM4 transport on exact gfx1201 or gfx1100 (this device: {})",
            gpu.arch
        ));
    }
    let gs = bundle.gpu_state.as_mut().ok_or("no gpu state")?;
    gs.decode_serve
        .get_or_insert_with(DecodeServe::new)
        .pm4
        .window_mut()
        .set_enabled(true);
    Ok(())
}

/// The window executor's counters of a load (`None` before any serving state).
pub fn window_stats(bundle: &Inkling2Bundle) -> Option<WindowStats> {
    bundle
        .gpu_state
        .as_ref()
        .and_then(|gs| gs.decode_serve.as_ref())
        .map(|s| s.pm4.window().stats().clone())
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

/// Why the load's owned preparation ([`prepare_owned_at_load`]) does not apply to a load, `None` when it does:
/// the owned route must be the load's default on an exact gfx1100 or gfx1201 card (exact gfx1151 warms per
/// bucket with a committed token of the request, so it has no load-time warm token and no queue self-check),
/// the retained PM4 route must be the serve route (its eager warm token is the load's warm token), and the
/// load must not have served a token yet.
fn owned_load_prep_skip(
    policy: OwnedDecodePolicy,
    retained_pm4: bool,
    fresh: bool,
) -> Option<&'static str> {
    match policy {
        OwnedDecodePolicy::TryQualifiedGfx1100 | OwnedDecodePolicy::TryQualifiedGfx1201 => {}
        OwnedDecodePolicy::StrictGfx1151 => {
            return Some(
                "exact gfx1151 runs the strict Halo window: it has no queue program to self-check",
            );
        }
        _ => {
            return Some(
                "the owned route is not this load's default (it needs an exact gfx1100 or gfx1201 \
                 card and the owned route switched on)",
            );
        }
    }
    if !retained_pm4 {
        return Some("the retained PM4 route is not this load's serve route");
    }
    if !fresh {
        return Some("the load already served a token or is not usable");
    }
    None
}

/// One row per bucket of the load from what the preparation left behind: the load's bucket plan, each
/// bucket's recorded decline, and the self-check's decisions (`abandoned` is the reason the preparation ended
/// early, extended here when the plan itself cannot be built).
fn owned_load_report(
    bundle: &Inkling2Bundle,
    gpu: &Gpu,
    mut abandoned: Option<String>,
    pregrow: ScratchPregrow,
    ms: f64,
) -> OwnedLoadReport {
    let kv = bundle
        .gpu_state
        .as_ref()
        .map_or("f16", |gs| gs.kv_codec.name());
    let serve = bundle
        .gpu_state
        .as_ref()
        .and_then(|gs| gs.decode_serve.as_ref());
    let stats = owned_stats(bundle);
    let load_decline = stats
        .as_ref()
        .and_then(|s| s.load_sticky.as_ref())
        .map(|r| format!("the owned route was declined for the load: {r:?}"));
    let buckets: Vec<((u32, u32), Option<String>)> =
        match crate::decode_step::plan_decode_step_buckets(bundle, gpu) {
            Ok(plans) => plans
                .iter()
                .map(|p| {
                    let b = owned_glue::bucket_of(&p.key);
                    let declined = serve
                        .and_then(|s| s.owned.ctl.bucket_sticky(&b))
                        .map(|r| format!("the bucket was declined: {r:?}"))
                        .or_else(|| load_decline.clone());
                    ((b.lo, b.hi), declined)
                })
                .collect(),
            Err(e) => {
                abandoned.get_or_insert(format!("no bucket plan: {e}"));
                Vec::new()
            }
        };
    let events = stats.as_ref().map_or(&[][..], |s| &s.selfcheck.events[..]);
    OwnedLoadReport {
        kv,
        resident: stats.as_ref().map_or(0, |s| s.resident),
        ms,
        abandoned,
        pregrow,
        rows: build_rows(
            &buckets,
            events,
            "the bucket's program was not prepared at the load",
        ),
    }
}

/// How many rows the load's pre-grow of the shared prefill scratch prefills ([`prepare_owned_at_load`]), or
/// why it prefills none. A prefill chunk grows the shared scratch up to the size of the widest chunk the load
/// runs, its prefill block (`chunk_rows`: the rung the load's VRAM admission chose), capped at `max_seq`. It
/// runs only when that block's working set was admitted against the free memory the load measured
/// (`admitted`), so what it leaves allocated is memory the admission already reserved, and only when the
/// device still holds that working set plus the admission's headroom now (`fits_now`: whatever the daemon
/// allocated after the weights, e.g. a draft model or batch staging, is then already counted), so the
/// headroom every later allocation of the load relies on is still free after it.
fn pregrow_rows(
    chunk_rows: usize,
    max_seq: usize,
    admitted: bool,
    fits_now: bool,
) -> Result<usize, &'static str> {
    if chunk_rows <= 1 {
        return Err("the load has no blocked prefill");
    }
    if !admitted {
        return Err(
            "the prefill block's working set was not admitted against the load's measured free memory",
        );
    }
    if !fits_now {
        return Err(
            "the device's free memory now does not hold the prefill block's working set plus the load's headroom",
        );
    }
    Ok(chunk_rows.min(max_seq))
}

/// The load's pre-grow of the shared prefill scratch: one prefill of [`pregrow_rows`] synthetic tokens from
/// position 0 through the production prefill, then a session reset (the prefill wrote K/V rows and conv
/// histories no request may see). Every later prefill chunk of the load then fits the scratch as it is, so the
/// layout epoch the bucket programs are prepared at stays the load's. A failed prefill is reported as
/// skipped (its reason) and the preparation goes on. `Err` only when the reset failed.
fn pregrow_shared_scratch(
    bundle: &mut Inkling2Bundle,
    gpu: &mut Gpu,
) -> Result<ScratchPregrow, String> {
    let max_seq = bundle.gpu_state.as_ref().map_or(0, |gs| gs.max_seq);
    let plan = bundle
        .gpu_weights
        .as_ref()
        .and_then(|w| w.summary.prefill_plan);
    let admitted =
        plan.is_some_and(|p| p.budget_bytes.is_some() && p.unfit(&bundle.config).is_none());
    let chunk_rows = crate::gpu_prefill::prefill_chunk_rows(bundle, gpu);
    // Free now, parked pool buffers counted free (an allocation drains them first), as the rung choice does.
    let need_now =
        crate::gpu_prefill::prefill_working_set_bytes(&bundle.config, chunk_rows.min(max_seq))
            + crate::gpu_prefill::PREFILL_VRAM_HEADROOM_BYTES;
    let fits_now = gpu
        .device_mem_info()
        .is_ok_and(|(f, _)| (f + gpu.pool_parked_bytes()) as u64 >= need_now);
    let rows = match pregrow_rows(chunk_rows, max_seq, admitted, fits_now) {
        Ok(rows) => rows,
        Err(why) => return Ok(ScratchPregrow::Skipped(why.to_owned())),
    };
    let free = |gpu: &Gpu| gpu.device_mem_info().map_or(0, |(f, _)| f as u64);
    let (free0, epoch0) = (free(gpu), rdna_compute::scratch::scratch_growth_epoch());
    let started = std::time::Instant::now();
    let ids = crate::owned_selfcheck::check_tokens(rows, bundle.config.unpadded_vocab_size);
    let mut logits = Vec::new();
    let ran = crate::gpu_prefill::forward_prefill_gpu(
        bundle,
        gpu,
        &ids,
        0,
        crate::gpu_prefill::PrefillLogits::Last(&mut logits),
    );
    let ms = started.elapsed().as_secs_f64() * 1e3;
    let (free1, epoch1) = (free(gpu), rdna_compute::scratch::scratch_growth_epoch());
    hipfire_runtime::arch_model::ArchModel::reset_session_state(bundle, gpu).map_err(|e| {
        format!(
            "inkling2 owned load preparation: session reset after the scratch pre-grow failed: {e}"
        )
    })?;
    Ok(match ran {
        Ok(()) => ScratchPregrow::Grown {
            rows,
            ms,
            device_mib: free0.saturating_sub(free1) >> 20,
            admitted_mib: plan.map_or(0, |p| p.working_set_bytes >> 20),
            epoch: (epoch0, epoch1),
        },
        Err(e) => ScratchPregrow::Skipped(format!("the {rows}-row pre-grow prefill failed: {e}")),
    })
}

/// The one load-time line of the scratch pre-grow (the device MiB per card and codec is read from it).
fn pregrow_line(kv: &str, p: &ScratchPregrow) -> String {
    match p {
        ScratchPregrow::Grown {
            rows,
            ms,
            device_mib,
            admitted_mib,
            epoch,
        } => format!(
            "[inkling2] shared prefill scratch pre-grown at load (kv {kv}): one {rows}-row prefill in {ms:.0} ms, \
             {device_mib} MiB of device memory (admitted working set {admitted_mib} MiB), scratch epoch {} -> {}",
            epoch.0, epoch.1
        ),
        ScratchPregrow::Skipped(why) => format!(
            "[inkling2] shared prefill scratch not pre-grown at load (kv {kv}): {why}; a prefill that grows it \
             retires the programs prepared at the load"
        ),
    }
}

/// The load's owned preparation, run once after the load is built and before it is reported ready (the daemon
/// calls it where it finishes a load, beside the speculation floor's calibration). First the shared prefill
/// scratch is pre-grown ([`pregrow_shared_scratch`]) to the size the load's widest prefill chunk grows it to,
/// so a request's prefill no longer moves the layout epoch and retires the programs prepared here. Then two
/// synthetic tokens at positions 0 and 1 run through the same step the requests use (the first is the load's
/// retained-PM4 warm token, the second is its first owned step, which prepares the program of its bucket and
/// then, through the eager prepare, the program of every other bucket with its self-check at the first
/// position of the bucket), then the session state is reset, so the first request sees a fresh load. A fresh
/// install therefore pays its self-checks here (a memo makes each of them a file read) and no request pays one.
///
/// [`OwnedLoadPrep::NotApplicable`]: it does not apply to this load ([`owned_load_prep_skip`]). Otherwise
/// [`OwnedLoadPrep::Ran`] with one row per bucket of the load; a synthetic token that did not take the
/// expected route (logged; the state is reset and the load serves as it always did) is the report's
/// `abandoned` reason. `Err` only when the state could not be reset afterwards: its content is then unknown
/// and the load must not be published.
pub fn prepare_owned_at_load(
    bundle: &mut Inkling2Bundle,
    gpu: &mut Gpu,
) -> Result<OwnedLoadPrep, String> {
    let retained = retained_default_qualified(bundle, gpu) && pm4_dev_opt_in(gpu);
    let fresh = bundle.check_decode_health().is_ok()
        && bundle
            .gpu_state
            .as_ref()
            .is_some_and(|gs| gs.decode_serve.is_none() && gs.seq_pos == 0);
    if let Some(why) = owned_load_prep_skip(owned_default_policy(&gpu.arch_caps), retained, fresh) {
        return Ok(OwnedLoadPrep::NotApplicable(why.to_owned()));
    }
    let started = std::time::Instant::now();
    let mut abandoned = None;
    let pregrow = pregrow_shared_scratch(bundle, gpu)?;
    let kv = bundle
        .gpu_state
        .as_ref()
        .map_or("f16", |gs| gs.kv_codec.name());
    eprintln!("{}", pregrow_line(kv, &pregrow));
    if let Err(e) = ensure_decode_arena(gpu, bundle) {
        abandoned = Some(format!("the decode arena could not be built: {e}"));
    } else {
        let tokens = crate::owned_selfcheck::check_tokens(2, bundle.config.unpadded_vocab_size);
        let mut logits = Vec::new();
        for (pos, want) in [ServeRoute::Pm4(Pm4Route::Warm), ServeRoute::Owned]
            .into_iter()
            .enumerate()
        {
            if let Err(e) = forward_plain_ar_gpu(bundle, gpu, tokens[pos], pos, &mut logits) {
                abandoned = Some(format!("the synthetic token at position {pos} failed: {e}"));
                break;
            }
            let route = bundle
                .gpu_state
                .as_ref()
                .and_then(|gs| gs.decode_serve.as_ref())
                .and_then(|serve| serve.last.clone());
            if route.as_ref() != Some(&want) {
                abandoned = Some(format!(
                    "the synthetic token at position {pos} took {route:?}, not {want:?}"
                ));
                break;
            }
        }
    }
    // Read before the reset: it puts the session back but leaves the controller's records as they are.
    let ms = started.elapsed().as_secs_f64() * 1e3;
    let report = owned_load_report(bundle, gpu, abandoned.clone(), pregrow, ms);
    // Whatever happened, the session is put back to a fresh one: the synthetic tokens wrote K/V rows and
    // conv histories no request may see. A failed token's NeedsReset health is cleared by this reset.
    hipfire_runtime::arch_model::ArchModel::reset_session_state(bundle, gpu)
        .map_err(|e| format!("inkling2 owned load preparation: session reset failed: {e}"))?;
    if let Some(why) = abandoned {
        eprintln!("[inkling2] owned resident programs: not prepared at load ({why})");
    }
    Ok(OwnedLoadPrep::Ran(report))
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

/// The glue of the owned route: the device host the routing controller drives, and the per-load state.
pub mod owned_glue {
    use super::*;
    use crate::decode_step::{plan_decode_step_with, DecodeStepKey, DecodeStepPlan};
    use crate::owned_program::build_program;
    use crate::owned_route::{BucketKey, HostPrepared, OwnedController, OwnedFailure, OwnedHost};
    use crate::owned_selfcheck::{vet, veto_after_attach, SelfCheckStats};
    use crate::railgun_decode::{
        grant_current, prepare_owned, revalidate, run_admitted, AdmittedProgram, DeclineReason,
        DeclineScope, Declined, FailStep, FailureRecord, OwnedBindings, OwnedCounters, Phase,
        Prepared, RunOutcome,
    };
    use railgun::sealed_table::SealedTableRegistry;
    use rdna_compute::owned_subst::OwnedTables;
    use std::collections::BTreeSet;
    use std::sync::Arc;

    /// An admitted program with what its witness rests on: the sealed tables stay registered, and the PM
    /// objects stay registered, for the program's life. The order token is a device allocation the program
    /// owns: a `GpuTensor` has no `Drop`, so [`OwnedProgram::retire`] (not a plain drop) returns it.
    pub struct OwnedProgram {
        pub(super) admitted: AdmittedProgram,
        _registry: SealedTableRegistry,
        order_token: Option<GpuTensor>,
        _tables: Arc<OwnedTables>,
    }

    impl OwnedProgram {
        /// Tear the program down against the device: its queue first (idle: every owned step blocks to
        /// retirement), then the order token goes back to the pool.
        fn retire(self, gpu: &mut Gpu) {
            let OwnedProgram {
                admitted,
                _registry,
                order_token,
                _tables,
            } = self;
            drop(admitted);
            if let Some(token) = order_token {
                let _ = gpu.free_tensor(token);
            }
        }
    }

    /// The per-load owned route state: the controller and the registered PM objects. On exact gfx1151 it also
    /// holds the buckets whose frozen warm token has run (no PM4 tape, hence no R warm token, exists there).
    #[derive(Default)]
    pub struct OwnedRoute {
        pub(super) ctl: OwnedController<OwnedProgram, DecodeStepKey>,
        pub(super) tables: Option<Arc<OwnedTables>>,
        /// Halo: buckets whose frozen eager warm token has run.
        halo_warm: BTreeSet<BucketKey>,
        /// Halo: frozen eager warm tokens run (committed normally, never a fallback).
        halo_warm_steps: u64,
        /// Per-load counters of the self-check ([`crate::owned_selfcheck`]).
        pub(super) selfcheck: SelfCheckStats,
        /// The load's eager prepare of every bucket program is off (lab harnesses that count their own
        /// prepares and self-checks; the product route never turns it off).
        pub(super) preload_off: bool,
        /// The eager prepare of the other bucket programs ran (once per load).
        pub(super) preloaded: bool,
    }

    /// A snapshot of the owned route for logs, the bench ledger and the tests (verdict change 9).
    #[derive(Clone, Debug)]
    pub struct OwnedStats {
        pub counters: OwnedCounters,
        pub first_failure: Option<OwnedFailure>,
        pub first_decline: Option<(DeclineScope, DeclineReason, Option<BucketKey>)>,
        pub load_sticky: Option<DeclineReason>,
        /// A state-inconsistency plan error's decline, until the next session reset.
        pub session_sticky: Option<DeclineReason>,
        pub quarantined: bool,
        /// Exact gfx1151: frozen eager warm tokens run (0 on gfx1100, whose warm token is R's).
        pub warm_steps: u64,
        /// Prepared programs resident now (at most one per bucket of the load).
        pub resident: usize,
        /// The K-step bitwise self-check of the admitted plan (per load): runs, steps, memo decisions.
        pub selfcheck: SelfCheckStats,
    }

    /// The sticky-decline and counter granularity of a step key.
    pub(super) fn bucket_of(k: &DecodeStepKey) -> BucketKey {
        BucketKey {
            load_generation: k.load_generation,
            kv_f16: k.recipe.kv_f16,
            max_seq: k.capacity.max_seq,
            lo: k.bucket.lo,
            hi: k.bucket.hi,
        }
    }

    impl OwnedRoute {
        pub fn stats(&self) -> OwnedStats {
            OwnedStats {
                counters: self.ctl.counters(),
                first_failure: self.ctl.first_failure().cloned(),
                first_decline: self.ctl.first_decline().cloned(),
                load_sticky: self.ctl.load_sticky().cloned(),
                session_sticky: self.ctl.session_sticky().cloned(),
                quarantined: self.ctl.is_quarantined(),
                warm_steps: self.halo_warm_steps,
                resident: self.ctl.resident_len(),
                selfcheck: self.selfcheck.clone(),
            }
        }

        pub fn counters(&self) -> OwnedCounters {
            self.ctl.counters()
        }

        /// The visibility census of the plan the held program is served under, with the G4 attach it was admitted
        /// under (lab; `None` while no program is held).
        #[cfg(feature = "lab")]
        pub(super) fn served_plan_census(&self) -> Option<crate::railgun_decode::ServedPlanCensus> {
            self.ctl
                .program()
                .map(|p| crate::railgun_decode::ServedPlanCensus {
                    attach: p.admitted.attach().cloned(),
                    ..crate::railgun_decode::served_plan_census(p.admitted.plan())
                })
        }

        /// Lab: the held program's served IB, symbols and parity digest (`None` while no program is held).
        #[cfg(feature = "lab")]
        pub(super) fn served_ib(&self) -> Option<crate::railgun_decode::LabServedIb> {
            self.ctl.program().and_then(|p| p.admitted.lab_served_ib())
        }

        /// Release every resident program: each queue and order token (idle: every owned step blocks to
        /// retirement). `false` when a quarantined program is retained instead.
        pub(super) fn release(&mut self, gpu: &mut Gpu) -> bool {
            for program in self.ctl.take_programs() {
                program.retire(gpu);
            }
            self.halo_warm.clear();
            self.ctl.release()
        }

        pub(super) fn is_quarantined(&self) -> bool {
            self.ctl.is_quarantined()
        }

        /// A fresh session: the session-sticky decline is lifted.
        pub(super) fn reset_session(&mut self) {
            self.ctl.reset_session();
        }

        /// Gfx1201 and Halo hooks: a plan error met before the controller (see [`OwnedController::decline_plan`]).
        pub(super) fn decline_plan(&mut self, reason: String, session: bool) {
            self.ctl.decline_plan(reason, session);
        }

        /// Gfx1201 and Halo hooks: counts and reports a token under a session-sticky decline.
        pub(super) fn take_session_sticky_token(&mut self) -> bool {
            self.ctl.take_session_sticky_token()
        }

        pub(super) fn first_decline_seen(&self) -> bool {
            self.ctl.first_decline().is_some()
        }

        /// Halo: whether the controller may decide this bucket's token: its frozen warm token has run, or
        /// the load or the bucket is already declined (a sticky refusal is the controller's to count, and
        /// the eager fallback needs no warm body).
        pub(super) fn warmed_for(&self, bucket: &BucketKey) -> bool {
            self.halo_warm.contains(bucket)
                || self.ctl.load_sticky().is_some()
                || self.ctl.bucket_sticky(bucket).is_some()
        }

        /// Halo: the bucket's frozen eager warm token ran and committed.
        pub(super) fn mark_warm(&mut self, bucket: BucketKey) {
            self.halo_warm.insert(bucket);
            self.halo_warm_steps += 1;
        }

        /// Whether the eager prepare of the other bucket programs is due: the load runs it once, right after its
        /// first committed owned step (the earliest point the load is warm: the plan sink can collect a body only
        /// once the warm token ran), unless a lab harness turned it off.
        pub(super) fn take_preload_due(&mut self, committed: bool) -> bool {
            if !committed || self.preload_off || self.preloaded {
                return false;
            }
            self.preloaded = true;
            true
        }
    }

    /// The device half of the routing controller.
    pub(super) struct GpuHost<'a> {
        pub bundle: &'a mut Inkling2Bundle,
        pub gpu: &'a mut Gpu,
        pub tables: &'a mut Option<Arc<OwnedTables>>,
        pub selfcheck: &'a mut SelfCheckStats,
        pub warmed: bool,
        /// Run the self-check at the first position of the program's bucket instead of the live one: the load's
        /// eager prepare of the other buckets (no request is at their positions).
        pub vet_at_bucket_start: bool,
    }

    fn decline_load(why: String) -> HostPrepared<OwnedProgram> {
        HostPrepared::Declined(Declined {
            scope: DeclineScope::LoadSticky,
            reason: DeclineReason::Other(why),
        })
    }

    /// A refusal that is the load's condition, not one bucket's: no corpus anywhere, a pointer table that is
    /// not an allocation of its own (`bytes into its allocation`), or a pointer table or target that is not
    /// what the loader owns ([`crate::owned_program::WEIGHT_TABLES`]). Every bucket refuses it alike.
    pub(super) fn is_load_condition(why: &str) -> bool {
        why.starts_with("no receipt corpus")
            || why.contains("bytes into its allocation")
            || why.starts_with(crate::owned_program::WEIGHT_TABLES)
    }

    fn decline_bucket(why: String) -> HostPrepared<OwnedProgram> {
        if is_load_condition(&why) {
            return decline_load(why);
        }
        HostPrepared::Declined(Declined {
            scope: DeclineScope::BucketSticky,
            reason: DeclineReason::Other(why),
        })
    }

    fn pre_stage_failure(why: &str, pos: u32) -> RunOutcome {
        RunOutcome::Failed(FailureRecord {
            phase: Phase::PreStage,
            step: FailStep::Refusal,
            quiescence: None,
            reason: why.into(),
            position: pos,
        })
    }

    impl OwnedHost for GpuHost<'_> {
        type Program = OwnedProgram;
        type Key = DecodeStepKey;

        fn retire(&mut self, program: OwnedProgram) {
            program.retire(self.gpu);
        }

        /// One resident program per bucket of the load (at most `BUCKET_CUTS` plus the capacity cut). The
        /// programs share the load's arena, KV, conv, weights and tables, each owns its queue, kernarg and
        /// indirect buffers and order token, and they run one at a time, so they coexist (no lease or grant is
        /// exclusive: each program has its own registry generation stamp).
        fn resident_capacity(&self) -> usize {
            self.bundle
                .gpu_state
                .as_ref()
                .and_then(|gs| gs.decode_arena.as_ref())
                .map_or(1, |arena| arena.buckets().len().max(1))
        }

        /// A program names the load's arena and the shared scratch as of its key: a newer scratch growth epoch
        /// (a longer prefill grew a shared buffer, moving one kernel argument) or another load makes it unusable
        /// for any later key.
        fn stale(&self, held: &DecodeStepKey, new: &DecodeStepKey) -> bool {
            held.load_generation != new.load_generation || held.layout_epoch != new.layout_epoch
        }

        fn warmed(&self) -> bool {
            self.warmed
        }

        fn free_count(&self) -> u64 {
            hip_bridge::registry::free_count()
        }

        fn plan(&mut self, token: u32, pos: usize) -> Result<(DecodeStepKey, BucketKey), String> {
            let plan = plan_decode_step_with(self.bundle, self.gpu, pos, false)?;
            u32::try_from(pos).map_err(|_| "inkling2 owned: pos exceeds u32".to_string())?;
            self.bundle
                .gpu_weights
                .as_ref()
                .ok_or("inkling2 owned: no gpu weights")?
                .embed_packed
                .check_token(token)?;
            let bucket = bucket_of(&plan.key);
            Ok((plan.key, bucket))
        }

        fn admitted(&self, key: &DecodeStepKey) -> Result<(), Declined> {
            // Production admits both KV codecs and every bucket the approved census covers; a lab run may
            // narrow the set (gate-7 negatives). The codec is the load's, so its decline is load-sticky.
            #[cfg(feature = "lab")]
            {
                let set = crate::railgun_decode::lab::admitted_set();
                if set
                    .codec_f16_only
                    .is_some_and(|f16| f16 != key.recipe.kv_f16)
                {
                    return Err(Declined {
                        scope: DeclineScope::LoadSticky,
                        reason: DeclineReason::UnadmittedCodec,
                    });
                }
                if set
                    .buckets
                    .as_ref()
                    .is_some_and(|b| !b.contains(&(key.bucket.lo, key.bucket.hi)))
                {
                    return Err(Declined {
                        scope: DeclineScope::BucketSticky,
                        reason: DeclineReason::UnadmittedBucket,
                    });
                }
            }
            #[cfg(not(feature = "lab"))]
            let _ = key;
            Ok(())
        }

        fn prepare(&mut self, key: &DecodeStepKey) -> HostPrepared<OwnedProgram> {
            #[cfg(feature = "lab")]
            if crate::railgun_decode::lab::prepare_error() {
                return decline_bucket("lab-forced owned prepare error".into());
            }
            // With the allocation registry off (the load-start gate found no corpus and no tool) admission could
            // only decline `RegistryNotEnabled`: say that, once, before any corpus work that would decline with
            // a different, misleading reason.
            if let Some(d) = registry_declined(hip_bridge::registry::enabled()) {
                return HostPrepared::Declined(d);
            }
            if self.tables.is_none() {
                match self.gpu.owned_subst_register() {
                    Ok(t) => *self.tables = Some(t),
                    Err(e) => return decline_load(e),
                }
            }
            // Every owned attempt, before the plan-mode collection in `build_program`: every module the corpus
            // program names is compiled and loaded here (a fresh kernel cache with a corpus already present must
            // not first compile one inside plan mode), and with no corpus anywhere the per-user one is built,
            // once (`railgun-jit-corpus from-cache`). A failure, timeout or missing tool is this load's sticky
            // decline (logged once by the controller): retained PM4 serves.
            // The load's gate/up wire names the corpus program: a qt44 artifact keeps its program, a 3-bit-GU
            // artifact (native qt49 experts) builds the `-gu49-` one that carries the qt49 M1 object.
            let Some(gu_qt49) = self
                .bundle
                .gpu_weights
                .as_ref()
                .map(|gw| crate::owned_program::gu_qt49_load(&self.bundle.config, gw))
            else {
                return decline_load("inkling2 owned: no gpu weights".into());
            };
            if let Err(e) =
                crate::owned_program::ensure_corpus(self.gpu, key.recipe.kv_f16, gu_qt49)
            {
                return decline_load(e);
            }
            let tables = Arc::clone(self.tables.as_ref().expect("registered above"));
            let cfg = &self.bundle.config;
            let Some(gw) = self.bundle.gpu_weights.as_ref() else {
                return decline_load("inkling2 owned: no gpu weights".into());
            };
            let Some(gs) = self.bundle.gpu_state.as_mut() else {
                return decline_load("inkling2 owned: no gpu state".into());
            };
            let Some(mut arena) = gs.decode_arena.take() else {
                return decline_load("inkling2 owned: no decode arena".into());
            };
            let plan = DecodeStepPlan { key: key.clone() };
            let out = match build_program(self.gpu, cfg, gw, gs, &arena, &plan, &tables) {
                Err(e) => decline_bucket(e),
                Ok(mut authored) => {
                    let bindings = OwnedBindings {
                        weights: gw,
                        arena: &mut arena,
                        state: &*gs,
                        program: &authored.program,
                        order_token: authored.order_token.as_ref().map(|t| t.buf.as_ptr() as u64),
                    };
                    let attached = match prepare_owned(self.gpu, key, bindings) {
                        Prepared::Ready(admitted) => HostPrepared::Ready(OwnedProgram {
                            admitted,
                            _registry: authored.registry,
                            order_token: authored.order_token,
                            _tables: tables,
                        }),
                        Prepared::Declined(d) => {
                            // Nothing was submitted: the order token goes back to the pool.
                            if let Some(token) = authored.order_token.take() {
                                let _ = self.gpu.free_tensor(token);
                            }
                            HostPrepared::Declined(d)
                        }
                        Prepared::Fatal { reason } => HostPrepared::Fatal(reason),
                    };
                    // The veto authority: only a program some authority attached reaches it, after the attach
                    // and before the first owned token (the K-step bitwise self-check of the admitted plan
                    // against the strict plan of the same program, or a recorded veto / clean memo of this
                    // key). A decline of the attach is never turned into a program by a memo.
                    let events_before = self.selfcheck.events.len();
                    let (out, retire) = veto_after_attach(attached, |program| {
                        vet(
                            self.gpu,
                            cfg,
                            gw,
                            gs,
                            &mut arena,
                            &mut program.admitted,
                            self.selfcheck,
                            self.vet_at_bucket_start
                                .then(|| key.bucket.lo.saturating_sub(1) as usize),
                        )
                    });
                    self.selfcheck
                        .label_since(events_before, (key.bucket.lo, key.bucket.hi));
                    if let Some(program) = retire {
                        // Idle (every check step blocks to retirement): queue and order token go back.
                        program.retire(self.gpu);
                    }
                    out
                }
            };
            gs.decode_arena = Some(arena);
            out
        }

        fn current(&self, program: &OwnedProgram) -> bool {
            grant_current(&program.admitted)
        }

        fn revalidate(&mut self, program: &mut OwnedProgram) -> Result<(), Declined> {
            let (Some(gw), Some(gs)) = (
                self.bundle.gpu_weights.as_ref(),
                self.bundle.gpu_state.as_ref(),
            ) else {
                return Err(Declined {
                    scope: DeclineScope::LoadSticky,
                    reason: DeclineReason::Other("inkling2 owned: no gpu weights or state".into()),
                });
            };
            revalidate(self.gpu, gw, gs, &mut program.admitted)
        }

        fn run(
            &mut self,
            program: &mut OwnedProgram,
            token: u32,
            pos: u32,
            logits: &mut Vec<f32>,
        ) -> RunOutcome {
            let Some(gw) = self.bundle.gpu_weights.as_ref() else {
                return pre_stage_failure("inkling2 owned: no gpu weights", pos);
            };
            let Some(gs) = self.bundle.gpu_state.as_mut() else {
                return pre_stage_failure("inkling2 owned: no gpu state", pos);
            };
            let Some(mut arena) = gs.decode_arena.take() else {
                return pre_stage_failure("inkling2 owned: no decode arena", pos);
            };
            let r = run_admitted(
                self.gpu,
                gs,
                &mut program.admitted,
                &mut arena,
                gw,
                token,
                pos,
                logits,
            );
            gs.decode_arena = Some(arena);
            r
        }

        fn latch(&mut self, health: DecodeHealth, reason: &str) {
            if let Some(gs) = self.bundle.gpu_state.as_mut() {
                match health {
                    DecodeHealth::Usable => {}
                    DecodeHealth::NeedsReset => gs.latch_decode_needs_reset(reason),
                    DecodeHealth::Quarantined => gs.latch_decode_quarantined(reason),
                }
            }
            if health == DecodeHealth::Quarantined {
                self.gpu
                    .quarantine_retained_replay_owners(reason.to_string());
            }
        }
    }

    /// One row of the B3 inventory (lab): a bucket of the load, its per-visit FA2 split caps, and the exact
    /// gfx1201 profile of the program the owned host builds for it.
    #[cfg(feature = "lab")]
    #[derive(Clone, Debug)]
    pub struct BucketProfile {
        pub lo: u32,
        pub hi: u32,
        pub split_cap: Vec<u16>,
        pub profile: crate::railgun_decode::Gfx1201Profile,
    }

    /// Lab (the B3 inventory): the program of every bucket of this load, built on the device exactly as the
    /// owned host's prepare builds it (registered tables, the receipt corpus, [`build_program`] over the load's
    /// real weights, state and arena), and its exact gfx1201 profile. Nothing is lowered, attached, leased or
    /// submitted. The load must be an exact-gfx1201 one with the decode arena (`ensure_decode_arena`) and the
    /// allocation registry recording since before the first model allocation ([`owned_registry_prelude`]), and
    /// the retained-PM4 warm token must have run (it compiles what the corpus is built from). One bucket's
    /// failure is that row's `Err`; the rows after it are still built.
    #[cfg(feature = "lab")]
    pub fn capture_gfx1201_profiles(
        bundle: &mut Inkling2Bundle,
        gpu: &mut Gpu,
    ) -> Result<Vec<Result<BucketProfile, String>>, String> {
        if !hip_bridge::registry::enabled() {
            return Err(
                "the allocation registry is not recording (owned_registry_prelude before the load)"
                    .into(),
            );
        }
        let plans = crate::decode_step::plan_decode_step_buckets(bundle, gpu)?;
        let kv_f16 = plans
            .first()
            .ok_or("inkling2 decode: the load has no bucket")?
            .key
            .recipe
            .kv_f16;
        let tables = gpu.owned_subst_register()?;
        let gu_qt49 = crate::owned_program::gu_qt49_load(
            &bundle.config,
            bundle
                .gpu_weights
                .as_ref()
                .ok_or("inkling2 owned: no gpu weights")?,
        );
        crate::owned_program::ensure_corpus(gpu, kv_f16, gu_qt49)?;
        let cfg = &bundle.config;
        let gw = bundle
            .gpu_weights
            .as_ref()
            .ok_or("inkling2 owned: no gpu weights")?;
        let gs = bundle
            .gpu_state
            .as_mut()
            .ok_or("inkling2 owned: no gpu state")?;
        let arena = gs
            .decode_arena
            .take()
            .ok_or("inkling2 owned: no decode arena")?;
        let rows: Vec<Result<BucketProfile, String>> = plans
            .iter()
            .map(|plan| -> Result<BucketProfile, String> {
                let mut authored = build_program(gpu, cfg, gw, gs, &arena, plan, &tables)?;
                let profile = crate::railgun_decode::gfx1201_profile(&authored.program);
                if let Some(token) = authored.order_token.take() {
                    let _ = gpu.free_tensor(token);
                }
                Ok(BucketProfile {
                    lo: plan.key.bucket.lo,
                    hi: plan.key.bucket.hi,
                    split_cap: plan.key.bucket.split_cap.to_vec(),
                    profile: profile?,
                })
            })
            .collect();
        gs.decode_arena = Some(arena);
        Ok(rows)
    }
}

/// The kill switch of the owned decode default AND of its allocation registry (developer variable, read from
/// the process snapshot). `0` kills both: the load takes the retained PM4 route with no registry. `1` or unset is
/// the default. Any other spelling is refused at load by [`owned_registry_prelude`] (a mistyped kill must not
/// silently leave the route on) and reads as killed everywhere else.
pub const OWNED_ENV: &str = "HIPFIRE_INKLING2_OWNED_DECODE";

fn owned_env_value(v: Option<&str>) -> Result<bool, String> {
    match v {
        Some("1") | None => Ok(true),
        Some("0") => Ok(false),
        Some(other) => Err(format!("{OWNED_ENV}={other:?}: expected 0 (kill) or 1")),
    }
}

pub(crate) fn owned_env_enabled() -> Result<bool, String> {
    owned_env_value(hipfire_config::developer_var(OWNED_ENV).ok().as_deref())
}

/// Whether the owned route is the default on `caps`: exact gfx1100, exact gfx1151 or exact gfx1201.
fn owned_default_arch(caps: &ArchCaps) -> bool {
    caps.is_gfx1100() || caps.is_gfx1151() || caps.is_gfx1201()
}

/// The decision behind [`owned_default_policy`]: the owned route is the default only on exact gfx1100 (the
/// gfx1100 policy), exact gfx1151 (the strict Halo policy) and exact gfx1201 (the gfx1201 policy), and only
/// while the kill switch is off.
fn policy_for(caps: &ArchCaps, env_enabled: bool) -> OwnedDecodePolicy {
    if !env_enabled {
        OwnedDecodePolicy::Incumbent
    } else if caps.is_gfx1100() {
        OwnedDecodePolicy::TryQualifiedGfx1100
    } else if caps.is_gfx1151() {
        OwnedDecodePolicy::StrictGfx1151
    } else if caps.is_gfx1201() {
        OwnedDecodePolicy::TryQualifiedGfx1201
    } else {
        OwnedDecodePolicy::Incumbent
    }
}

/// The default policy of a load on `caps`: [`policy_for`]. The kill switch ([`OWNED_ENV`] `=0`) gives the
/// incumbent on every arch.
pub fn owned_default_policy(caps: &ArchCaps) -> OwnedDecodePolicy {
    policy_for(caps, owned_env_enabled() == Ok(true))
}

/// The allocation registry is wanted exactly while the owned default is active: exact gfx1100, exact gfx1151 or
/// exact gfx1201, kill switch off.
fn registry_wanted(caps: &ArchCaps, env_enabled: bool) -> bool {
    policy_for(caps, env_enabled) != OwnedDecodePolicy::Incumbent
}

/// The registry decision of a load: the owned default is active AND an owned load can succeed, i.e. a receipt
/// corpus resolves or the first load can build one (the corpus tool is locatable). Without either the owned
/// route would decline every load, so the registry would be a pure loss. `corpus` is only evaluated while the
/// default is active (the kill switch looks at nothing).
fn registry_enabled(
    caps: &ArchCaps,
    env_enabled: bool,
    corpus: impl FnOnce() -> crate::owned_program::CorpusSource,
) -> bool {
    registry_wanted(caps, env_enabled)
        && !matches!(corpus(), crate::owned_program::CorpusSource::Absent(_))
}

/// The decline of an owned attempt while the allocation registry is off: load-sticky `RegistryNotEnabled`.
/// Checked first in the host's prepare, before any corpus work, so that a load whose gate found no corpus and
/// no tool ([`registry_enabled`]) logs the registry as the reason instead of the corpus lookup's own message.
fn registry_declined(registry_on: bool) -> Option<crate::railgun_decode::Declined> {
    (!registry_on).then_some(crate::railgun_decode::Declined {
        scope: crate::railgun_decode::DeclineScope::LoadSticky,
        reason: crate::railgun_decode::DeclineReason::RegistryNotEnabled,
    })
}

/// The one log line of the load's eager prepare of the bucket programs: how many were prepared ahead of the
/// requests, how many of them ran the self-check on the device (the rest were decided by a clean memo), and how
/// many programs are resident now.
fn preload_summary(
    prepared: u64,
    vets_run: u64,
    memo_clean: u64,
    resident: usize,
    ms: f64,
) -> String {
    format!(
        "[inkling2] owned resident programs: {prepared} bucket program(s) prepared ahead in {ms:.0} ms \
         ({vets_run} self-check run(s) on the device, {memo_clean} clean memo hit(s)); {resident} resident"
    )
}

/// The one load-time line for a load whose owned route cannot run because no corpus resolves and none can be
/// built; `None` otherwise. The reason is the corpus resolution's own (tool missing, named directory invalid);
/// `fallback` names the route the load decodes on instead (retained PM4, or the eager route on exact gfx1151).
fn corpus_unavailable_notice(
    source: &crate::owned_program::CorpusSource,
    fallback: &str,
) -> Option<String> {
    match source {
        crate::owned_program::CorpusSource::Absent(why) => Some(format!(
            "[inkling2] owned decode unavailable: {why}; decoding on {fallback}"
        )),
        _ => None,
    }
}

/// The route a load whose owned program cannot run decodes on: exact gfx1151 has no PM4 tape, so its incumbent
/// is the eager step with the PM mix bound; gfx1100 and gfx1201 fall back to retained PM4.
fn owned_fallback_route(caps: &ArchCaps) -> &'static str {
    if caps.is_gfx1151() {
        "the eager route"
    } else {
        "retained PM4"
    }
}

/// The load-start half of the owned default: turn the allocation registry on (the ledger's provenance; it records
/// from this call on, so it runs before the first model allocation of the load). A no-op off exact gfx1100,
/// exact gfx1151 and exact gfx1201, under the kill switch, and when no receipt corpus resolves and none can be
/// built ([`registry_enabled`]); the owned route would decline every such load, so the registry would be a pure
/// loss. Idempotent. An unrecognised [`OWNED_ENV`] spelling on gfx1100, gfx1151 or gfx1201 refuses the load.
pub fn owned_registry_prelude(gpu: &Gpu) -> Result<(), String> {
    if !owned_default_arch(&gpu.arch_caps) {
        return Ok(());
    }
    let mut unavailable = None;
    let on = registry_enabled(&gpu.arch_caps, owned_env_enabled()?, || {
        let source = crate::owned_program::corpus_source(gpu, None, None);
        unavailable = corpus_unavailable_notice(&source, owned_fallback_route(&gpu.arch_caps));
        source
    });
    if let Some(line) = unavailable {
        eprintln!("{line}");
    }
    if on {
        hip_bridge::registry::enable_programmatic();
    }
    Ok(())
}

#[cfg(feature = "lab")]
fn owned_ledger_log() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        hipfire_config::developer_var("HIPFIRE_LAB_INKLING2_OWNED_LEDGER").as_deref() == Ok("1")
    });
    *ON
}

/// Whether the owned program of exact gfx1100 takes this token: the PM4-eligible branch of the step under
/// the gfx1100 policy, no lab bypass.
fn gfx1100_owned_applies(backend: DecodeBackend, policy: OwnedDecodePolicy, route_r: bool) -> bool {
    backend == DecodeBackend::Pm4 && policy == OwnedDecodePolicy::TryQualifiedGfx1100 && !route_r
}

/// Whether the owned program of exact gfx1201 takes this token: the PM4-eligible branch of the step under the
/// gfx1201 policy, no lab bypass (the caller adds the exact-device check).
fn gfx1201_owned_applies(backend: DecodeBackend, policy: OwnedDecodePolicy, route_r: bool) -> bool {
    backend == DecodeBackend::Pm4 && policy == OwnedDecodePolicy::TryQualifiedGfx1201 && !route_r
}

/// Which owned hook takes a PM4-eligible token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OwnedHook {
    /// Exact gfx1100: the product default (G4 attach on the pinned gfx1100 table).
    Gfx1100,
    /// Exact gfx1201: the product default (G4 attach on the pinned gfx1201 table), [`DecodeServe::gfx1201_owned_step`].
    Gfx1201,
}

/// The owned hook of this token, if any: the device decides which policy's hook is reachable, so a policy of
/// one exact arch never runs on another card's device (a gfx1201 policy on any other card, or a gfx1100 policy
/// on gfx1201, takes the incumbent PM4 route).
fn owned_hook(
    backend: DecodeBackend,
    policy: OwnedDecodePolicy,
    route_r: bool,
    exact_gfx1201: bool,
) -> Option<OwnedHook> {
    if exact_gfx1201 {
        return gfx1201_owned_applies(backend, policy, route_r).then_some(OwnedHook::Gfx1201);
    }
    gfx1100_owned_applies(backend, policy, route_r).then_some(OwnedHook::Gfx1100)
}

/// Whether the Halo owned program takes a token the step's pick routed to eager with `why`: the Halo policy
/// on exact gfx1151, no lab bypass, and `why` is exactly the unpinned-gfx1151 reason (`unpinned`, what
/// [`gfx1151_unpinned_eager`] answers), so the kill switch, a refused arena, an unadmitted row and every
/// other eager reason keep their eager route. The foreign-capture and recorder conflicts are checked by the
/// step itself, after this selection and before anything else.
fn halo_owned_selected(
    policy: OwnedDecodePolicy,
    exact_gfx1151: bool,
    route_r: bool,
    why: &EagerReason,
    unpinned: Option<&EagerReason>,
) -> bool {
    policy == OwnedDecodePolicy::StrictGfx1151 && exact_gfx1151 && !route_r && unpinned == Some(why)
}

/// Why [`install_owned_policy`] refuses `policy` under the kill switch, `None` when it may be installed:
/// `HIPFIRE_INKLING2_OWNED_DECODE=0` (or an unrecognised spelling, which reads as killed) leaves only the
/// incumbent, whoever asks for the owned route.
#[cfg(feature = "lab")]
fn install_refused(env_enabled: bool, policy: OwnedDecodePolicy) -> Option<String> {
    (!env_enabled && policy != OwnedDecodePolicy::Incumbent).then(|| {
        format!(
            "inkling2: {OWNED_ENV} disables the owned decode route; {policy:?} cannot be installed"
        )
    })
}

/// Install the lab owned-route policy of a load. Immutable per load: the policy is fixed when the load's
/// serving state is created, so this is refused once any step has run (or a policy was installed). The kill
/// switch [`OWNED_ENV`] refuses every policy but the incumbent.
#[cfg(feature = "lab")]
pub fn install_owned_policy(
    bundle: &mut Inkling2Bundle,
    policy: OwnedDecodePolicy,
) -> Result<(), String> {
    if let Some(why) = install_refused(owned_env_enabled() == Ok(true), policy) {
        return Err(why);
    }
    let gs = bundle
        .gpu_state
        .as_mut()
        .ok_or("inkling2: no gpu state to install a decode policy on")?;
    if gs.decode_serve.is_some() {
        return Err(
            "inkling2: the owned decode policy is immutable per load; the serving state already exists"
                .into(),
        );
    }
    let mut serve = DecodeServe::new();
    serve.policy = Some(policy);
    // The lab harnesses count their own prepares and self-checks: the eager prepare of the other buckets is
    // the product's, and a harness asks for it by name ([`set_lab_resident_preload`]).
    serve.owned.preload_off = true;
    gs.decode_serve = Some(serve);
    Ok(())
}

/// The owned route's counters of a load (`None` before its first served step or while the load is on the
/// incumbent policy).
pub fn owned_stats(bundle: &Inkling2Bundle) -> Option<owned_glue::OwnedStats> {
    bundle
        .gpu_state
        .as_ref()
        .and_then(|gs| gs.decode_serve.as_ref())
        .filter(|s| s.policy.is_some_and(|p| p != OwnedDecodePolicy::Incumbent))
        .map(|s| s.owned.stats())
}

/// Lab: the visibility census of the plan the load's held owned program is served under (`None` before its
/// first prepare, or while the load is on the incumbent policy).
#[cfg(feature = "lab")]
pub fn owned_served_plan(
    bundle: &Inkling2Bundle,
) -> Option<crate::railgun_decode::ServedPlanCensus> {
    bundle
        .gpu_state
        .as_ref()
        .and_then(|gs| gs.decode_serve.as_ref())
        .filter(|s| s.policy.is_some_and(|p| p != OwnedDecodePolicy::Incumbent))
        .and_then(|s| s.owned.served_plan_census())
}

/// Lab: the served IB (gfx11 dwords, kernarg addresses normalized), node symbols and parity digest of the load's
/// held owned program (`None` before its first prepare, while on the incumbent policy, or off exact gfx1100).
#[cfg(feature = "lab")]
pub fn owned_served_ib(bundle: &Inkling2Bundle) -> Option<crate::railgun_decode::LabServedIb> {
    bundle
        .gpu_state
        .as_ref()
        .and_then(|gs| gs.decode_serve.as_ref())
        .filter(|s| s.policy.is_some_and(|p| p != OwnedDecodePolicy::Incumbent))
        .and_then(|s| s.owned.served_ib())
}

/// Lab: ask R for the following tokens (`true`) or let the owned route take them again (`false`): the per-call
/// bypass of the taxonomy ("lab schedule asks R for this position"), never a failed attach, nothing latched and
/// no fallback counted. The serving state is created if the load has none yet (its policy then comes from the
/// process opt-in, exactly as at its first step).
#[cfg(feature = "lab")]
pub fn set_lab_route_to_r(bundle: &mut Inkling2Bundle, on: bool) -> Result<(), String> {
    if let Some(gs) = bundle.gpu_state.as_mut() {
        gs.decode_serve
            .get_or_insert_with(DecodeServe::new)
            .lab_route_r = on;
    }
    Ok(())
}

/// Lab: turn the load's eager prepare of the other bucket programs (and their self-check at the first position
/// of each bucket) on or off. The serving state is created if the load has none yet (its policy then comes from
/// the process default, exactly as at its first step). A lab-installed policy ([`install_owned_policy`]) starts
/// with it off; the product default route has it on. Refused once it has run.
#[cfg(feature = "lab")]
pub fn set_lab_resident_preload(bundle: &mut Inkling2Bundle, on: bool) -> Result<(), String> {
    let serve = bundle
        .gpu_state
        .as_mut()
        .map(|gs| gs.decode_serve.get_or_insert_with(DecodeServe::new))
        .ok_or("inkling2: no gpu state to set the resident preload on")?;
    if serve.owned.preloaded {
        return Err("inkling2: the resident preload already ran on this load".into());
    }
    serve.owned.preload_off = !on;
    Ok(())
}

/// The owned default's decision table: exact gfx1100 and exact gfx1201 only, and only while the kill switch is
/// off. Pure over `ArchCaps`; the card-bound behaviour is the hardware tests'.
#[cfg(test)]
mod owned_default_tests {
    use super::*;
    use rdna_compute::feature_flags::FeatureFlags;
    use std::sync::Arc;

    fn caps(arch: &str) -> ArchCaps {
        ArchCaps::new(arch, Arc::new(FeatureFlags::for_test(arch)))
    }

    #[test]
    fn owned_default_is_on_for_exact_gfx1100_gfx1151_and_gfx1201_only() {
        assert_eq!(
            policy_for(&caps("gfx1100"), true),
            OwnedDecodePolicy::TryQualifiedGfx1100
        );
        assert_eq!(
            policy_for(&caps("gfx1151"), true),
            OwnedDecodePolicy::StrictGfx1151
        );
        assert_eq!(
            policy_for(&caps("gfx1201"), true),
            OwnedDecodePolicy::TryQualifiedGfx1201
        );
        for arch in [
            "gfx1150", "gfx1152", "gfx1200", "gfx1101", "gfx1102", "gfx1103", "gfx942", "gfx1100x",
            "gfx1151x", "gfx1201x", "",
        ] {
            assert_eq!(
                policy_for(&caps(arch), true),
                OwnedDecodePolicy::Incumbent,
                "{arch:?} must never enable the owned default"
            );
            assert!(!registry_wanted(&caps(arch), true), "{arch:?}");
            assert!(!owned_default_arch(&caps(arch)), "{arch:?}");
        }
        for arch in ["gfx1100", "gfx1151", "gfx1201"] {
            assert!(owned_default_arch(&caps(arch)), "{arch:?}");
        }
    }

    #[test]
    fn kill_switch_disables_the_owned_default_and_its_registry() {
        for arch in ["gfx1100", "gfx1151", "gfx1201"] {
            let c = caps(arch);
            assert!(registry_wanted(&c, true), "{arch}");
            assert_eq!(
                policy_for(&c, false),
                OwnedDecodePolicy::Incumbent,
                "{arch}"
            );
            assert!(!registry_wanted(&c, false), "{arch}");
        }
    }

    /// The product default on each exact arch reaches its own hook on the PM4 backend and no other; the kill
    /// switch's policy (the incumbent) reaches none, so the load runs the retained PM4 route alone.
    #[test]
    fn the_default_policy_reaches_its_own_hook_and_the_killed_one_none() {
        for (arch, exact_gfx1201, hook) in [
            ("gfx1100", false, OwnedHook::Gfx1100),
            ("gfx1201", true, OwnedHook::Gfx1201),
        ] {
            let on = policy_for(&caps(arch), true);
            assert_eq!(
                owned_hook(DecodeBackend::Pm4, on, false, exact_gfx1201),
                Some(hook),
                "{arch}"
            );
            for backend in [DecodeBackend::Eager, DecodeBackend::Graph] {
                assert_eq!(
                    owned_hook(backend, on, false, exact_gfx1201),
                    None,
                    "{arch}"
                );
            }
            let killed = policy_for(&caps(arch), false);
            for backend in [
                DecodeBackend::Eager,
                DecodeBackend::Graph,
                DecodeBackend::Pm4,
            ] {
                assert_eq!(
                    owned_hook(backend, killed, false, exact_gfx1201),
                    None,
                    "{arch}"
                );
            }
        }
        // Halo's policy has no PM4 hook on any backend (it is taken in the step's eager return instead), and
        // the killed Halo load has none either.
        for backend in [
            DecodeBackend::Eager,
            DecodeBackend::Graph,
            DecodeBackend::Pm4,
        ] {
            for exact_gfx1201 in [false, true] {
                assert_eq!(
                    owned_hook(
                        backend,
                        policy_for(&caps("gfx1151"), true),
                        false,
                        exact_gfx1201
                    ),
                    None
                );
                assert_eq!(
                    owned_hook(
                        backend,
                        policy_for(&caps("gfx1151"), false),
                        false,
                        exact_gfx1201
                    ),
                    None
                );
            }
        }
        // A policy of one exact arch never runs on the other's device.
        let g1100 = OwnedDecodePolicy::TryQualifiedGfx1100;
        let g1201 = OwnedDecodePolicy::TryQualifiedGfx1201;
        assert_eq!(owned_hook(DecodeBackend::Pm4, g1100, false, true), None);
        assert_eq!(owned_hook(DecodeBackend::Pm4, g1201, false, false), None);
    }

    /// The registry gate: on only while the default is active AND a corpus resolves or can be built on first
    /// load; otherwise slab packing stays on. The kill switch decides before the corpus is looked at.
    #[test]
    fn the_registry_gate_follows_the_corpus_and_the_kill_switch() {
        use crate::owned_program::CorpusSource::{Absent, Found, Provisionable};
        let g = caps("gfx1100");
        // A corpus resolves.
        assert!(registry_enabled(&g, true, || Found("corpus".into())));
        // None resolves, but the first load can build one.
        assert!(registry_enabled(&g, true, || Provisionable));
        // Neither: slab packing stays on.
        assert!(!registry_enabled(&g, true, || Absent("none".into())));
        // The kill switch disables everything and never looks for a corpus.
        assert!(!registry_enabled(&g, false, || panic!(
            "the kill switch must not resolve a corpus"
        )));
        // The gfx1201 gate is the gfx1100 gate's: on exact gfx1201 it follows the corpus and the kill switch.
        assert!(registry_enabled(&caps("gfx1201"), true, || Provisionable));
        assert!(!registry_enabled(&caps("gfx1201"), true, || Absent(
            "none".into()
        )));
        assert!(!registry_enabled(&caps("gfx1201"), false, || panic!(
            "the kill switch must not resolve a corpus"
        )));
        // Exact gfx1151 follows the corpus like the others; another arch never enables it, whatever the corpus.
        assert!(registry_enabled(&caps("gfx1151"), true, || Provisionable));
        assert!(!registry_enabled(&caps("gfx1151"), true, || Absent(
            "none".into()
        )));
        assert!(!registry_enabled(&caps("gfx1151"), false, || panic!(
            "the kill switch must not resolve a corpus"
        )));
        assert!(!registry_enabled(&caps("gfx1151x"), true, || Found(
            "corpus".into()
        )));
    }

    /// The load-time notice names the cause: the corpus tool missing, or an invalid named directory; no notice
    /// when a corpus resolves or can be built. It names the route the load decodes on instead: retained PM4 on
    /// gfx1100 and gfx1201, the eager route on gfx1151 (no PM4 tape there).
    #[test]
    fn the_load_notice_names_the_missing_corpus_tool() {
        use crate::owned_program::{resolve_corpus, CorpusCandidates, CorpusSource};
        let none = std::path::PathBuf::from("local");
        let cand = |explicit, binary| CorpusCandidates {
            explicit,
            pack: None,
            local: std::slice::from_ref(&none),
            binary,
        };
        let pm4 = owned_fallback_route(&caps("gfx1201"));
        assert_eq!(pm4, "retained PM4");
        assert_eq!(owned_fallback_route(&caps("gfx1100")), "retained PM4");
        assert_eq!(owned_fallback_route(&caps("gfx1151")), "the eager route");
        let line = corpus_unavailable_notice(&resolve_corpus(&cand(None, false), &|_| false), pm4)
            .expect("no corpus and no tool: a notice");
        assert!(
            line.starts_with("[inkling2] owned decode unavailable: "),
            "{line}"
        );
        assert!(line.contains("railgun-jit-corpus"), "{line}");
        assert!(
            line.contains("$HIPFIRE_HOME/bin") && line.contains("PATH"),
            "{line}"
        );
        assert!(line.ends_with("decoding on retained PM4"), "{line}");
        let halo = corpus_unavailable_notice(
            &resolve_corpus(&cand(None, false), &|_| false),
            owned_fallback_route(&caps("gfx1151")),
        )
        .expect("no corpus and no tool on gfx1151: a notice");
        assert!(halo.ends_with("decoding on the eager route"), "{halo}");
        let bad = std::path::PathBuf::from("bad-dir");
        let line =
            corpus_unavailable_notice(&resolve_corpus(&cand(Some(&bad), true), &|_| false), pm4)
                .expect("an invalid named directory: a notice");
        assert!(line.contains("bad-dir"), "{line}");
        assert!(
            corpus_unavailable_notice(&resolve_corpus(&cand(None, true), &|_| false), pm4)
                .is_none()
        );
        assert!(corpus_unavailable_notice(&CorpusSource::Found("c".into()), pm4).is_none());
    }

    /// The absent-tool arm end to end over the pure halves: with no corpus and no tool the gate leaves the
    /// registry off, and the first owned attempt then declines `RegistryNotEnabled` (load-sticky) before any
    /// corpus work, never the corpus-absent reason. With the registry on nothing is declined here.
    #[test]
    fn an_absent_tool_with_no_corpus_declines_registry_not_enabled() {
        use crate::owned_program::{resolve_corpus, CorpusCandidates};
        let none = std::path::PathBuf::from("local");
        let source = || {
            resolve_corpus(
                &CorpusCandidates {
                    explicit: None,
                    pack: None,
                    local: std::slice::from_ref(&none),
                    binary: false,
                },
                &|_| false,
            )
        };
        let registry_on = registry_enabled(&caps("gfx1100"), true, source);
        assert!(
            !registry_on,
            "no corpus and no tool: the registry stays off"
        );
        let d = registry_declined(registry_on).expect("a registry-off prepare declines");
        assert_eq!(d.scope, crate::railgun_decode::DeclineScope::LoadSticky);
        assert_eq!(
            d.reason,
            crate::railgun_decode::DeclineReason::RegistryNotEnabled
        );
        // A locatable tool turns the registry on: no decline here, the corpus build follows.
        let with_tool = || {
            resolve_corpus(
                &CorpusCandidates {
                    explicit: None,
                    pack: None,
                    local: std::slice::from_ref(&none),
                    binary: true,
                },
                &|_| false,
            )
        };
        assert!(registry_declined(registry_enabled(&caps("gfx1100"), true, with_tool)).is_none());
    }

    #[test]
    fn kill_switch_spellings() {
        assert_eq!(owned_env_value(None), Ok(true));
        assert_eq!(owned_env_value(Some("1")), Ok(true));
        assert_eq!(owned_env_value(Some("0")), Ok(false));
        for bad in ["off", "false", "", "2", "01"] {
            assert!(owned_env_value(Some(bad)).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn a_fresh_serving_state_has_no_policy_until_the_first_step() {
        assert_eq!(
            DecodeServe::new().owned_policy(),
            OwnedDecodePolicy::Incumbent
        );
    }
}

/// The CPU transition matrix of the owned route (M4b slice 3, B1): every row of the change-1 table, the sticky
/// declines, the counters and the purity of the incumbent side, through the real controller over a mock host.
#[cfg(test)]
mod owned_tests {
    use super::*;
    use crate::owned_route::{
        BucketKey, HostPrepared, OwnedController, OwnedHost, OwnedStep, Preload,
    };
    use crate::railgun_decode::{
        DeclineReason, DeclineScope, Declined, FailStep, FailureRecord, OwnedCounters, Phase,
        RunOutcome,
    };
    use railgun::window::Quiescence;
    use std::cell::Cell;
    use std::collections::BTreeMap;
    use std::collections::VecDeque;
    use std::rc::Rc;

    /// A program that counts its drops: a quarantined program must never be dropped.
    struct Prog {
        drops: Rc<Cell<u32>>,
        /// The key the program was prepared for.
        id: u32,
    }

    impl Drop for Prog {
        fn drop(&mut self) {
            self.drops.set(self.drops.get() + 1);
        }
    }

    const FREE: u64 = 7;

    fn bucket(lo: u32, hi: u32) -> BucketKey {
        BucketKey {
            load_generation: 1,
            kv_f16: true,
            max_seq: 2053,
            lo,
            hi,
        }
    }

    struct Mock {
        warmed: bool,
        plan_err: bool,
        /// The key (== bucket id) the next `plan` returns.
        key: u32,
        buckets: BTreeMap<u32, BucketKey>,
        /// Scripted `prepare` results by call; `None` = Ready.
        prepare_declines: VecDeque<Option<Declined>>,
        prepares: u32,
        /// Scripted `run` results by call; `None` = Committed.
        script: VecDeque<Option<FailureRecord>>,
        /// Stage calls (a run that got past the pre-stage refusals).
        stages: u32,
        current: bool,
        revalidate: VecDeque<Result<(), Declined>>,
        revalidations: u32,
        latches: Vec<(DecodeHealth, String)>,
        drops: Rc<Cell<u32>>,
        /// What the incumbent side saw from the controller (it must stay 0: R is the caller's).
        r_touched: u32,
        /// `admitted` answers this for the keys listed (key -> decline).
        unadmitted: BTreeMap<u32, Declined>,
        /// How many programs the host lets the controller keep resident.
        capacity: usize,
        /// A key `epoch * 100 + bucket`: a program of another epoch is stale for a key of this one.
        stale_by_epoch: bool,
        /// The next `prepare` is a fatal setup error.
        prepare_fatal: bool,
        /// `prepare` and `retire` calls, in order (`"prepare 3"`, `"retire 3"`).
        events: Vec<String>,
        /// The key of every program the controller retired, in order.
        retired: Vec<u32>,
    }

    impl Mock {
        fn new() -> Self {
            let mut buckets = BTreeMap::new();
            buckets.insert(0, bucket(1, 128));
            buckets.insert(1, bucket(129, 192));
            buckets.insert(2, bucket(193, 2048));
            buckets.insert(3, bucket(2049, 4096));
            Self {
                warmed: true,
                plan_err: false,
                key: 0,
                buckets,
                prepare_declines: VecDeque::new(),
                prepares: 0,
                script: VecDeque::new(),
                stages: 0,
                current: true,
                revalidate: VecDeque::new(),
                revalidations: 0,
                latches: Vec::new(),
                drops: Rc::new(Cell::new(0)),
                r_touched: 0,
                unadmitted: BTreeMap::new(),
                capacity: 1,
                stale_by_epoch: false,
                prepare_fatal: false,
                events: Vec::new(),
                retired: Vec::new(),
            }
        }
    }

    impl OwnedHost for Mock {
        type Program = Prog;
        type Key = u32;

        fn warmed(&self) -> bool {
            self.warmed
        }
        fn free_count(&self) -> u64 {
            FREE
        }
        fn plan(&mut self, _token: u32, _pos: usize) -> Result<(u32, BucketKey), String> {
            if self.plan_err {
                return Err("invalid input".into());
            }
            Ok((self.key, self.buckets[&(self.key % 100)]))
        }
        fn admitted(&self, key: &u32) -> Result<(), Declined> {
            self.unadmitted.get(key).cloned().map_or(Ok(()), Err)
        }
        fn prepare(&mut self, key: &u32) -> HostPrepared<Prog> {
            self.prepares += 1;
            self.events.push(format!("prepare {key}"));
            if std::mem::take(&mut self.prepare_fatal) {
                return HostPrepared::Fatal("setup error".into());
            }
            match self.prepare_declines.pop_front().flatten() {
                Some(d) => HostPrepared::Declined(d),
                None => HostPrepared::Ready(Prog {
                    drops: Rc::clone(&self.drops),
                    id: *key,
                }),
            }
        }
        fn retire(&mut self, p: Prog) {
            self.events.push(format!("retire {}", p.id));
            self.retired.push(p.id);
        }
        fn resident_capacity(&self) -> usize {
            self.capacity
        }
        fn stale(&self, held: &u32, new: &u32) -> bool {
            self.stale_by_epoch && held / 100 != new / 100
        }
        fn current(&self, _p: &Prog) -> bool {
            self.current
        }
        fn revalidate(&mut self, _p: &mut Prog) -> Result<(), Declined> {
            self.revalidations += 1;
            self.revalidate.pop_front().unwrap_or(Ok(()))
        }
        fn run(
            &mut self,
            _p: &mut Prog,
            _token: u32,
            pos: u32,
            logits: &mut Vec<f32>,
        ) -> RunOutcome {
            match self.script.pop_front().flatten() {
                None => {
                    self.stages += 1;
                    logits.clear();
                    logits.push(pos as f32);
                    RunOutcome::Committed
                }
                Some(f) => {
                    if f.phase != Phase::PreStage {
                        self.stages += 1;
                    }
                    // The failed attempt may have left rows in the private vector.
                    logits.clear();
                    logits.push(-1.0);
                    RunOutcome::Failed(f)
                }
            }
        }
        fn latch(&mut self, health: DecodeHealth, reason: &str) {
            self.latches.push((health, reason.to_owned()));
        }
    }

    fn fail(phase: Phase, step: FailStep, q: Option<Quiescence>) -> Option<FailureRecord> {
        Some(FailureRecord {
            phase,
            step,
            quiescence: q,
            reason: format!("{step:?} failed"),
            position: 5,
        })
    }

    type Ctl = OwnedController<Prog, u32>;

    /// One failed token: returns the controller, the mock, the step result and the caller's untouched
    /// logits. `warm_steps` committed tokens run first (the program is prepared and held).
    fn run_failure(f: Option<FailureRecord>) -> (Ctl, Mock, OwnedStep, Vec<f32>) {
        let mut ctl = Ctl::default();
        let mut m = Mock::new();
        let mut logits = vec![42.0f32];
        assert_eq!(ctl.step(&mut m, 1, 4, &mut logits), OwnedStep::Committed);
        logits = vec![42.0];
        m.script.push_back(f);
        let r = ctl.step(&mut m, 1, 5, &mut logits);
        (ctl, m, r, logits)
    }

    /// The refusals that are the load's condition (not one bucket's) are the ones the host marks load-sticky;
    /// the control strings are bucket conditions.
    #[test]
    fn weight_table_and_corpus_refusals_are_load_conditions() {
        use crate::owned_program::WEIGHT_TABLES;
        for why in [
            "no receipt corpus: set one".to_string(),
            "node 3 x: table argument +0 points 64 bytes into its allocation".to_string(),
            format!("{WEIGHT_TABLES}: layer 0 gate_up pointers: entry 1 reads 0x2, the loader's owner is 0x1"),
            format!("{WEIGHT_TABLES}: table resource 0x1+8 is not a pointer table the loader owns"),
        ] {
            assert!(owned_glue::is_load_condition(&why), "{why}");
        }
        for why in [
            "bind: closure: a node writes a sealed pointee allocation",
            "node 3 x: no receipt record (missing)",
            "seal table 0x1: refused",
        ] {
            assert!(!owned_glue::is_load_condition(why), "{why}");
        }
    }

    #[test]
    fn transition_prestage_refusal() {
        // A decline before stage (the prepare says no): the token goes to R once, health stays Usable.
        let mut ctl = Ctl::default();
        let mut m = Mock::new();
        m.prepare_declines.push_back(Some(Declined {
            scope: DeclineScope::BucketSticky,
            reason: DeclineReason::UnadmittedBucket,
        }));
        let mut logits = vec![1.0];
        assert_eq!(ctl.step(&mut m, 1, 4, &mut logits), OwnedStep::ToR);
        assert!(m.latches.is_empty(), "health stays Usable");
        assert_eq!(m.stages, 0, "zero stage");
        assert_eq!(m.r_touched, 0);
        assert_eq!(logits, vec![1.0], "nothing exposed");
        let c = ctl.counters();
        assert_eq!((c.fallback_tokens, c.prepares), (1, 1));
        assert_eq!((c.owned_steps, c.submits, c.commits), (0, 0, 0));
        assert!(ctl.first_failure().is_none());
        // The stale-grant refusal inside the run is the same row (PreStage, Usable): R once, no stage.
        let (ctl, m, r, _) = run_failure(fail(Phase::PreStage, FailStep::Refusal, None));
        assert_eq!(r, OwnedStep::ToR);
        assert!(m.latches.is_empty());
        assert_eq!(m.stages, 1, "only the first committed token staged");
        let c = ctl.counters();
        assert_eq!((c.fallback_tokens, c.owned_steps, c.commits), (1, 1, 1));
        // An invalid input (plan error) is R's to refuse, nothing counted.
        let mut ctl = Ctl::default();
        let mut m = Mock::new();
        m.plan_err = true;
        assert_eq!(ctl.step(&mut m, 1, 4, &mut vec![]), OwnedStep::ToR);
        assert_eq!(ctl.counters(), OwnedCounters::default());
        // A cold load (no warm token yet) bypasses for this call only: a per-call bypass (taxonomy row 1),
        // not a failed attach, so no fallback is counted and nothing is latched.
        let mut m = Mock::new();
        m.warmed = false;
        assert_eq!(ctl.step(&mut m, 1, 0, &mut vec![]), OwnedStep::ToR);
        assert_eq!(ctl.counters(), OwnedCounters::default());
        assert!(ctl.load_sticky().is_none() && ctl.bucket_sticky(&bucket(1, 128)).is_none());
    }

    #[test]
    fn plan_error_is_counted_and_a_state_error_is_session_sticky() {
        let mut ctl = Ctl::default();
        let mut m = Mock::new();
        let mut logits = vec![];
        // A committed owned token first: a clean cell.
        assert_eq!(ctl.step(&mut m, 1, 4, &mut logits), OwnedStep::Committed);
        assert!(ctl.counters().is_clean());
        // A per-call plan error (an input the incumbent refuses): counted once, nothing latched.
        ctl.decline_plan(
            "inkling2 decode: pos 9 != seq_pos 4 (out-of-order)".into(),
            false,
        );
        let c = ctl.counters();
        assert_eq!(
            (c.plan_declines, c.fallback_tokens, c.sticky_hits),
            (1, 1, 0)
        );
        assert!(ctl.session_sticky().is_none());
        assert!(
            !ctl.take_session_sticky_token(),
            "a per-call decline does not stick"
        );
        assert!(
            !ctl.counters().is_clean(),
            "a declined token is not a clean owned cell"
        );
        // The first state-inconsistency plan error: one counter step, the session latches.
        ctl.decline_plan("inkling2 decode: visit 7 cursor 5 != pos 4".into(), true);
        assert_eq!(ctl.counters().plan_declines, 2);
        assert!(matches!(
            ctl.session_sticky(),
            Some(DeclineReason::Other(why)) if why.contains("visit 7 cursor")
        ));
        assert!(
            ctl.first_decline().is_none(),
            "a session decline is not the load's first decline"
        );
        // Later tokens: eager without re-planning (the caller never plans again), counted as sticky hits.
        let before = ctl.counters();
        for _ in 0..3 {
            assert!(ctl.take_session_sticky_token());
        }
        let after = ctl.counters();
        assert_eq!(
            after.plan_declines, before.plan_declines,
            "no new plan error while sticky"
        );
        assert_eq!(after.sticky_hits, before.sticky_hits + 3);
        assert_eq!(after.fallback_tokens, before.fallback_tokens + 3);
        assert_eq!(
            after.owned_steps, before.owned_steps,
            "declined tokens are never owned"
        );
        // The controller itself also refuses to stage while the session is declined.
        assert_eq!(ctl.step(&mut m, 1, 5, &mut logits), OwnedStep::ToR);
        assert_eq!(m.stages, 1, "only the first token ever staged");
        assert_eq!(ctl.counters().plan_declines, after.plan_declines);
        // A reset re-admits.
        ctl.reset_session();
        assert!(ctl.session_sticky().is_none());
        assert!(!ctl.take_session_sticky_token());
        assert_eq!(ctl.step(&mut m, 1, 4, &mut logits), OwnedStep::Committed);
        assert_eq!(m.stages, 2);
        // A state error after the reset latches again (a new episode).
        ctl.decline_plan("inkling2 decode: visit 3 cursor 9 != pos 4".into(), true);
        assert!(ctl.take_session_sticky_token());
    }

    #[test]
    fn unadmitted_codec_and_bucket_decline_before_any_prepare() {
        // Bucket 1 is outside the admitted set: bucket-sticky, the other bucket keeps running owned.
        let mut ctl = Ctl::default();
        let mut m = Mock::new();
        m.unadmitted.insert(
            1,
            Declined {
                scope: DeclineScope::BucketSticky,
                reason: DeclineReason::UnadmittedBucket,
            },
        );
        let mut l = vec![];
        assert_eq!(ctl.step(&mut m, 1, 4, &mut l), OwnedStep::Committed);
        m.key = 1;
        assert_eq!(ctl.step(&mut m, 1, 130, &mut l), OwnedStep::ToR);
        assert_eq!(ctl.step(&mut m, 1, 131, &mut l), OwnedStep::ToR);
        let c = ctl.counters();
        assert_eq!(
            (c.prepares, c.sticky_hits, c.fallback_tokens, m.prepares),
            (1, 1, 2, 1),
            "no prepare for the unadmitted bucket; the second token is a sticky hit"
        );
        assert!(matches!(
            ctl.first_decline(),
            Some((
                DeclineScope::BucketSticky,
                DeclineReason::UnadmittedBucket,
                Some(_)
            ))
        ));
        m.key = 0;
        assert_eq!(ctl.step(&mut m, 1, 5, &mut l), OwnedStep::Committed);
        // An unadmitted codec is the load's: every bucket is sticky-declined.
        let mut ctl = Ctl::default();
        let mut m = Mock::new();
        for k in [0, 1] {
            m.unadmitted.insert(
                k,
                Declined {
                    scope: DeclineScope::LoadSticky,
                    reason: DeclineReason::UnadmittedCodec,
                },
            );
        }
        assert_eq!(ctl.step(&mut m, 1, 4, &mut l), OwnedStep::ToR);
        m.key = 1;
        assert_eq!(ctl.step(&mut m, 1, 130, &mut l), OwnedStep::ToR);
        let c = ctl.counters();
        assert_eq!((c.prepares, c.sticky_hits, c.fallback_tokens), (0, 1, 2));
        assert_eq!(m.stages, 0);
    }

    fn assert_failed(r: &OwnedStep, want: DecodeHealth) {
        match r {
            OwnedStep::Failed { health, .. } => assert_eq!(*health, want),
            other => panic!("expected a terminal failure, got {other:?}"),
        }
    }

    #[test]
    fn transition_stage_h2d_error() {
        let (ctl, m, r, logits) = run_failure(fail(Phase::Staged, FailStep::StageH2d, None));
        assert_failed(&r, DecodeHealth::NeedsReset);
        assert_eq!(m.latches.len(), 1);
        assert_eq!(m.latches[0].0, DecodeHealth::NeedsReset);
        assert_eq!(ctl.first_failure().unwrap().record.phase, Phase::Staged);
        assert_eq!(logits, vec![42.0], "no row exposed");
        let c = ctl.counters();
        assert_eq!(
            (c.owned_steps, c.submits, c.retired, c.commits),
            (2, 1, 1, 1)
        );
        assert_eq!(c.fallback_tokens, 0, "never a second route");
        // Idle program dropped (NeedsReset invalidates the identity).
        assert_eq!(m.drops.get(), 1);
    }

    #[test]
    fn transition_submit_nowait_error() {
        let (ctl, m, r, _) = run_failure(fail(Phase::Staged, FailStep::Submit, None));
        assert_failed(&r, DecodeHealth::NeedsReset);
        assert_eq!(ctl.first_failure().unwrap().record.phase, Phase::Staged);
        let c = ctl.counters();
        // Two owned tokens, ONE publication (the first, committed one): the failed submit is not counted.
        assert_eq!(
            (c.owned_steps, c.submits, c.retired, c.commits),
            (2, 1, 1, 1)
        );
        assert_eq!(m.stages, 2);
    }

    #[test]
    fn transition_wait_error_proven() {
        // The kept plant: a timeout whose Quiescence is Proven from inactivation alone is Quarantined.
        let (mut ctl, m, r, logits) = run_failure(fail(
            Phase::Published,
            FailStep::Wait,
            Some(Quiescence::Proven),
        ));
        assert_failed(&r, DecodeHealth::Quarantined);
        assert_eq!(ctl.first_failure().unwrap().record.phase, Phase::Published);
        assert_eq!(m.latches[0].0, DecodeHealth::Quarantined);
        assert_eq!(logits, vec![42.0]);
        let c = ctl.counters();
        assert_eq!(
            (c.owned_steps, c.submits, c.retired, c.commits),
            (2, 2, 1, 1)
        );
        // The program is retained as a unit: neither a release nor the controller's drop runs its destructor.
        assert!(ctl.is_quarantined());
        assert!(!ctl.release());
        assert_eq!(m.drops.get(), 0);
        drop(ctl);
        assert_eq!(m.drops.get(), 0);
    }

    #[test]
    fn transition_wait_error_unknown() {
        let (mut ctl, m, r, _) = run_failure(fail(
            Phase::Published,
            FailStep::Wait,
            Some(Quiescence::Unknown),
        ));
        assert_failed(&r, DecodeHealth::Quarantined);
        assert_eq!(
            ctl.first_failure().unwrap().health,
            DecodeHealth::Quarantined
        );
        assert!(ctl.is_quarantined() && !ctl.release());
        assert_eq!(m.drops.get(), 0);
        // A later token is refused outright (no stage on any backend).
        let stages = m.stages;
        let mut m = m;
        let again = ctl.step(&mut m, 1, 5, &mut vec![]);
        assert_failed(&again, DecodeHealth::Quarantined);
        assert_eq!(m.stages, stages, "zero second stage");
    }

    #[test]
    fn transition_d2h_error_join_ok() {
        let (ctl, m, r, logits) = run_failure(fail(Phase::Published, FailStep::Readback, None));
        assert_failed(&r, DecodeHealth::NeedsReset);
        assert_eq!(ctl.first_failure().unwrap().record.phase, Phase::Published);
        assert_eq!(logits, vec![42.0], "no new logits row exposed");
        let c = ctl.counters();
        // Published and retired, but not committed.
        assert_eq!(
            (c.owned_steps, c.submits, c.retired, c.commits),
            (2, 2, 2, 1)
        );
        assert_eq!(m.stages, 2);
    }

    #[test]
    fn transition_hip_join_error() {
        let (mut ctl, m, r, _) = run_failure(fail(Phase::Staged, FailStep::HipJoin, None));
        assert_failed(&r, DecodeHealth::Quarantined);
        assert_eq!(
            ctl.first_failure().unwrap().health,
            DecodeHealth::Quarantined
        );
        assert!(ctl.is_quarantined() && !ctl.release());
        assert_eq!(m.drops.get(), 0);
    }

    #[test]
    fn transition_release_error() {
        let (mut ctl, m, r, _) = run_failure(fail(Phase::Published, FailStep::Release, None));
        assert_failed(&r, DecodeHealth::Quarantined);
        assert!(ctl.is_quarantined() && !ctl.release());
        assert_eq!(m.drops.get(), 0);
    }

    #[test]
    fn first_failure_is_preserved() {
        let (ctl, _, _, _) = run_failure(fail(Phase::Staged, FailStep::StageH2d, None));
        let first = ctl.first_failure().unwrap().clone();
        assert_eq!(first.record.step, FailStep::StageH2d);
        assert_eq!(first.record.position, 5);
    }

    #[test]
    fn sticky_bucket_decline_survives_return() {
        let mut ctl = Ctl::default();
        let mut m = Mock::new();
        let mut logits = vec![];
        // Bucket 0 declines at p (bucket-sticky): R this token.
        m.prepare_declines.push_back(Some(Declined {
            scope: DeclineScope::BucketSticky,
            reason: DeclineReason::TraceNotFullyDependent,
        }));
        assert_eq!(ctl.step(&mut m, 1, 4, &mut logits), OwnedStep::ToR);
        assert_eq!(ctl.counters().prepares, 1);
        // Leave the bucket for an admitted one: it prepares and runs owned.
        m.key = 1;
        assert_eq!(ctl.step(&mut m, 1, 128, &mut logits), OwnedStep::Committed);
        assert_eq!(ctl.counters().prepares, 2);
        // Return to bucket 0: no second prepare, one sticky hit, R once more.
        m.key = 0;
        let prepares = m.prepares;
        assert_eq!(ctl.step(&mut m, 1, 6, &mut logits), OwnedStep::ToR);
        assert_eq!(m.prepares, prepares, "no second prepare");
        let c = ctl.counters();
        assert_eq!((c.prepares, c.sticky_hits, c.fallback_tokens), (2, 1, 2));
        assert_eq!(c.owned_steps, 1);
        assert!(ctl.bucket_sticky(&bucket(1, 128)).is_some());
        assert!(ctl.bucket_sticky(&bucket(129, 192)).is_none());
    }

    #[test]
    fn sticky_load_decline_never_reenters() {
        let mut ctl = Ctl::default();
        let mut m = Mock::new();
        m.prepare_declines.push_back(Some(Declined {
            scope: DeclineScope::LoadSticky,
            reason: DeclineReason::MultipleHipDevices,
        }));
        assert_eq!(ctl.step(&mut m, 1, 4, &mut vec![]), OwnedStep::ToR);
        m.key = 1;
        assert_eq!(ctl.step(&mut m, 1, 128, &mut vec![]), OwnedStep::ToR);
        assert_eq!(m.prepares, 1, "a load-sticky decline never prepares again");
        assert_eq!(ctl.counters().sticky_hits, 1);
        // A per-call decline latches nothing.
        let mut ctl = Ctl::default();
        let mut m = Mock::new();
        m.prepare_declines.push_back(Some(Declined {
            scope: DeclineScope::PerCall,
            reason: DeclineReason::Other("bypass".into()),
        }));
        assert_eq!(ctl.step(&mut m, 1, 4, &mut vec![]), OwnedStep::ToR);
        assert_eq!(ctl.step(&mut m, 1, 4, &mut vec![]), OwnedStep::Committed);
        assert_eq!(ctl.counters().sticky_hits, 0);
    }

    #[test]
    fn sticky_bucket_reprepare_once_per_free_count() {
        // A clean cell: prepares == buckets entered (0 -> 1 -> 0 re-enters bucket 0 once more).
        let mut ctl = Ctl::default();
        let mut m = Mock::new();
        let mut logits = vec![];
        // Buckets entered: 0, then 1, then 0 again (the one active program is re-prepared on each entry).
        let entered = 3;
        for (i, key) in [0u32, 0, 1, 1, 0].into_iter().enumerate() {
            m.key = key;
            assert_eq!(
                ctl.step(&mut m, 1, 4 + i, &mut logits),
                OwnedStep::Committed
            );
        }
        let c = ctl.counters();
        assert_eq!(c.prepares, entered, "prepares == buckets entered: {c:?}");
        assert_eq!(c.owned_steps, 5);
        assert!(c.is_clean());
        // A stale grant revalidates once per free-counter value; a second failure at that value is a
        // bucket-sticky ReprepareDeclined, and the grant is never asked again.
        let mut ctl = Ctl::default();
        let mut m = Mock::new();
        assert_eq!(ctl.step(&mut m, 1, 4, &mut logits), OwnedStep::Committed);
        m.current = false;
        m.revalidate.push_back(Ok(()));
        assert_eq!(ctl.step(&mut m, 1, 5, &mut logits), OwnedStep::Committed);
        assert_eq!(m.revalidations, 1);
        m.revalidate.push_back(Err(Declined {
            scope: DeclineScope::BucketSticky,
            reason: DeclineReason::ReprepareDeclined,
        }));
        assert_eq!(ctl.step(&mut m, 1, 6, &mut logits), OwnedStep::ToR);
        assert_eq!(m.stages, 2, "the declined token never staged on O");
        assert!(matches!(
            ctl.bucket_sticky(&bucket(1, 128)),
            Some(DeclineReason::ReprepareDeclined)
        ));
        let prepares = m.prepares;
        assert_eq!(ctl.step(&mut m, 1, 6, &mut logits), OwnedStep::ToR);
        assert_eq!((m.prepares, m.revalidations), (prepares, 2));
        assert_eq!(ctl.counters().sticky_hits, 1);
    }

    #[test]
    fn counters_clean_cell() {
        let mut ctl = Ctl::default();
        let mut m = Mock::new();
        let mut logits = vec![];
        for p in 4..9 {
            assert_eq!(ctl.step(&mut m, 1, p, &mut logits), OwnedStep::Committed);
            // The committed row is the one the caller sees (swapped from the private vector).
            assert_eq!(logits, vec![p as f32]);
        }
        let c = ctl.counters();
        assert_eq!(
            (
                c.owned_steps,
                c.g4_admitted_steps,
                c.submits,
                c.retired,
                c.commits
            ),
            (5, 5, 5, 5, 5)
        );
        assert_eq!((c.fallback_tokens, c.prepares), (0, 1));
        assert!(c.is_clean());
        let mut dirty = c;
        dirty.fallback_tokens = 1;
        assert!(!dirty.is_clean());
        let mut torn = c;
        torn.retired -= 1;
        assert!(!torn.is_clean());
        // The incumbent side is the caller's: the controller never reaches it.
        assert_eq!(m.r_touched, 0);
    }

    /// The incumbent tape is untouched by the controller: with the route off (never called), on (committing)
    /// and after a decline (R runs), the host's incumbent-side counter stays zero and the controller's only
    /// effects are its own counters.
    #[test]
    fn purity_controller_never_touches_the_incumbent_side() {
        let mut m = Mock::new();
        let off = (m.r_touched, m.latches.len());
        let mut ctl = Ctl::default();
        let mut logits = vec![];
        assert_eq!(ctl.step(&mut m, 1, 4, &mut logits), OwnedStep::Committed);
        let on = (m.r_touched, m.latches.len());
        m.prepare_declines.push_back(Some(Declined {
            scope: DeclineScope::BucketSticky,
            reason: DeclineReason::UnadmittedCodec,
        }));
        m.key = 1;
        assert_eq!(ctl.step(&mut m, 1, 128, &mut logits), OwnedStep::ToR);
        let after_decline = (m.r_touched, m.latches.len());
        assert_eq!(off, on);
        assert_eq!(on, after_decline);
    }

    /// A foreign graph capture is the incumbent's eager route, never a hard error, whatever the policy.
    #[test]
    fn pick_error_still_routes_to_eager() {
        let why = foreign_capture(true, None).expect("capture_mode is a foreign capture");
        assert_eq!(
            route_of_pick(Err(Pick::from(why.clone()))),
            PickRoute::Eager(why)
        );
        let why = foreign_capture(false, Some(true)).expect("the owned stream is capturing");
        assert!(matches!(
            route_of_pick(Err(Pick::from(why))),
            PickRoute::Eager(EagerReason::Ineligible(_))
        ));
        // An unreadable stream status counts as capturing; no stream and no capture is no reason.
        assert!(foreign_capture(false, None).is_none());
        assert!(foreign_capture(false, Some(false)).is_none());
        // Only an unproven release refuses; a backend passes through.
        assert_eq!(
            route_of_pick(Err(Pick::Unproven("x".into()))),
            PickRoute::Refuse("x".into())
        );
        assert_eq!(
            route_of_pick(Ok(DecodeBackend::Pm4)),
            PickRoute::Backend(DecodeBackend::Pm4)
        );
    }

    /// The Halo route's refusal taxonomy through the real controller: wrong arch, unadmitted shape / codec /
    /// bucket, missing provenance and a prepare error each send the WHOLE token to eager before anything is
    /// staged (zero stage, health stays Usable, nothing exposed), once; a load condition then sticks for every
    /// bucket and a bucket condition for that bucket only, each later token counted as a sticky hit.
    #[test]
    fn halo_refusals_go_to_eager_before_stage_and_stick_per_load_or_bucket() {
        let load = |reason| Declined {
            scope: DeclineScope::LoadSticky,
            reason,
        };
        let bucket_decline = |reason| Declined {
            scope: DeclineScope::BucketSticky,
            reason,
        };
        let load_conditions = [
            load(DeclineReason::NotQualifiedDevice),
            load(DeclineReason::MultipleHipDevices),
            load(DeclineReason::RegistryNotEnabled),
            load(DeclineReason::LedgerMissingEntry),
            load(DeclineReason::WeightProvenance("open slab".into())),
            load(DeclineReason::HazardOnWeightSlab),
            load(DeclineReason::UnadmittedCodec),
        ];
        for d in load_conditions {
            let mut ctl = Ctl::default();
            let mut m = Mock::new();
            m.prepare_declines.push_back(Some(d.clone()));
            let mut logits = vec![1.0];
            assert_eq!(ctl.step(&mut m, 1, 4, &mut logits), OwnedStep::ToR, "{d:?}");
            assert!(m.latches.is_empty(), "health stays Usable: {d:?}");
            assert_eq!((m.stages, m.r_touched, m.prepares), (0, 0, 1), "{d:?}");
            assert_eq!(logits, vec![1.0], "nothing exposed");
            assert_eq!(ctl.load_sticky(), Some(&d.reason));
            // Every bucket of the load is refused alike, without another prepare.
            m.key = 1;
            assert_eq!(ctl.step(&mut m, 1, 130, &mut logits), OwnedStep::ToR);
            assert_eq!(m.prepares, 1, "no second prepare: {d:?}");
            let c = ctl.counters();
            assert_eq!((c.fallback_tokens, c.sticky_hits), (2, 1), "{d:?}");
            assert_eq!((c.owned_steps, c.submits, c.commits), (0, 0, 0));
            assert!(ctl.first_failure().is_none());
        }
        let bucket_conditions = [
            bucket_decline(DeclineReason::UnadmittedBucket),
            bucket_decline(DeclineReason::PartialAttach),
            bucket_decline(DeclineReason::Other(
                "gfx1151 strict plan: zero grid".into(),
            )),
            bucket_decline(DeclineReason::Other("halo window prepare: x".into())),
            // A prepare error (the lab-forced one) is the same row.
            bucket_decline(DeclineReason::Other(
                "lab-forced owned prepare error".into(),
            )),
        ];
        for d in bucket_conditions {
            let mut ctl = Ctl::default();
            let mut m = Mock::new();
            m.prepare_declines.push_back(Some(d.clone()));
            let mut logits = vec![1.0];
            assert_eq!(ctl.step(&mut m, 1, 4, &mut logits), OwnedStep::ToR, "{d:?}");
            assert!(m.latches.is_empty() && m.stages == 0, "{d:?}");
            assert!(ctl.load_sticky().is_none());
            assert_eq!(ctl.bucket_sticky(&bucket(1, 128)), Some(&d.reason));
            // The same bucket sticks; another bucket still prepares and runs owned.
            assert_eq!(ctl.step(&mut m, 1, 5, &mut logits), OwnedStep::ToR);
            assert_eq!(m.prepares, 1, "{d:?}");
            m.key = 1;
            assert_eq!(ctl.step(&mut m, 1, 130, &mut logits), OwnedStep::Committed);
            assert_eq!(m.prepares, 2);
            let c = ctl.counters();
            assert_eq!((c.fallback_tokens, c.sticky_hits, c.owned_steps), (2, 1, 1));
        }
    }

    /// A failure after the doorbell may have rung aborts: Failed, health latched, never `ToR`, never run
    /// again on any backend (the program is retained or retired, no second stage).
    #[test]
    fn a_halo_failure_after_publish_aborts_and_is_never_retried() {
        for (step, want) in [
            (FailStep::Wait, DecodeHealth::Quarantined),
            (FailStep::HipJoin, DecodeHealth::Quarantined),
            (FailStep::Readback, DecodeHealth::NeedsReset),
            (FailStep::Submit, DecodeHealth::NeedsReset),
            (FailStep::StageH2d, DecodeHealth::NeedsReset),
        ] {
            let phase = if matches!(
                step,
                FailStep::Wait | FailStep::HipJoin | FailStep::Readback
            ) {
                Phase::Published
            } else {
                Phase::Staged
            };
            let (mut ctl, mut m, r, logits) = run_failure(fail(phase, step, None));
            assert_failed(&r, want);
            assert_eq!(
                logits,
                vec![42.0],
                "no logits of a failed token are exposed"
            );
            assert_eq!(
                m.stages, 2,
                "{step:?}: one committed token and the failed one"
            );
            // The failed token is never retried and the load takes no further step on any backend
            // (quarantined: the controller refuses; reset: the next token would prepare anew).
            if want == DecodeHealth::Quarantined {
                assert!(ctl.is_quarantined());
                assert!(matches!(
                    ctl.step(&mut m, 1, 5, &mut vec![]),
                    OwnedStep::Failed {
                        health: DecodeHealth::Quarantined,
                        ..
                    }
                ));
                assert_eq!(m.stages, 2, "no second submit after a quarantine");
            }
            assert!(ctl.first_failure().is_some());
        }
    }

    /// A mock host that keeps up to `capacity` programs resident and ages them by epoch (keys are
    /// `epoch * 100 + bucket`).
    fn resident_mock(capacity: usize) -> Mock {
        let mut m = Mock::new();
        m.capacity = capacity;
        m.stale_by_epoch = true;
        m
    }

    fn step_key(ctl: &mut Ctl, m: &mut Mock, key: u32) -> OwnedStep {
        m.key = key;
        ctl.step(m, 1, 4, &mut vec![])
    }

    fn sorted(mut v: Vec<u32>) -> Vec<u32> {
        v.sort_unstable();
        v
    }

    #[test]
    fn a_switch_back_to_a_resident_bucket_does_no_prepare_and_retires_nothing() {
        let mut ctl = Ctl::default();
        let mut m = resident_mock(4);
        for key in [0u32, 0, 1, 1, 0, 1, 0] {
            assert_eq!(step_key(&mut ctl, &mut m, key), OwnedStep::Committed);
        }
        let c = ctl.counters();
        assert_eq!((c.prepares, c.resident_hits, c.owned_steps), (2, 3, 7));
        assert_eq!(m.prepares, 2, "the host prepared each bucket once");
        assert_eq!(
            m.events,
            ["prepare 0", "prepare 1"],
            "a switch back touches the device not at all"
        );
        assert!(m.retired.is_empty() && m.drops.get() == 0);
        assert_eq!(ctl.resident_len(), 2);
        assert!(ctl.is_resident(&0) && ctl.is_resident(&1));
        assert!(c.is_clean());
        assert_eq!(
            ctl.program().map(|p| p.id),
            Some(0),
            "the last step's program is the active one"
        );
    }

    #[test]
    fn a_resident_hit_revalidates_its_own_stale_grant() {
        let mut ctl = Ctl::default();
        let mut m = resident_mock(4);
        assert_eq!(step_key(&mut ctl, &mut m, 0), OwnedStep::Committed);
        assert_eq!(step_key(&mut ctl, &mut m, 1), OwnedStep::Committed);
        // The registry moved while bucket 0 was idle: its switch-back revalidates it, still without a prepare.
        m.current = false;
        assert_eq!(step_key(&mut ctl, &mut m, 0), OwnedStep::Committed);
        assert_eq!((m.revalidations, m.prepares), (1, 2));
        assert_eq!(ctl.counters().resident_hits, 1);
    }

    #[test]
    fn a_newer_epoch_evicts_every_older_program_and_retires_each_once() {
        let mut ctl = Ctl::default();
        let mut m = resident_mock(4);
        for key in [0u32, 1, 2] {
            assert_eq!(step_key(&mut ctl, &mut m, key), OwnedStep::Committed);
        }
        assert_eq!(ctl.resident_len(), 3);
        // A longer prefill grew the shared scratch: every key now carries epoch 1.
        assert_eq!(step_key(&mut ctl, &mut m, 101), OwnedStep::Committed);
        assert_eq!(
            sorted(m.retired.clone()),
            [0, 1, 2],
            "each stale program retired exactly once"
        );
        assert_eq!(m.drops.get(), 3);
        assert_eq!(
            m.events.last().map(String::as_str),
            Some("prepare 101"),
            "the stale programs went before the new one was prepared"
        );
        assert_eq!(ctl.resident_len(), 1);
        assert!(
            !ctl.is_resident(&1),
            "a stale key is never served from the map"
        );
        // Same epoch from here on: a second bucket prepares, a switch back is a hit, nothing else is retired.
        assert_eq!(step_key(&mut ctl, &mut m, 100), OwnedStep::Committed);
        assert_eq!(step_key(&mut ctl, &mut m, 101), OwnedStep::Committed);
        assert_eq!(m.retired.len(), 3);
        let c = ctl.counters();
        assert_eq!((c.prepares, c.resident_hits), (5, 1));
    }

    #[test]
    fn a_stale_program_goes_even_when_the_new_bucket_is_sticky_declined() {
        let mut ctl = Ctl::default();
        let mut m = resident_mock(4);
        assert_eq!(step_key(&mut ctl, &mut m, 0), OwnedStep::Committed);
        assert_eq!(step_key(&mut ctl, &mut m, 1), OwnedStep::Committed);
        m.prepare_declines.push_back(Some(Declined {
            scope: DeclineScope::BucketSticky,
            reason: DeclineReason::TraceNotFullyDependent,
        }));
        assert_eq!(step_key(&mut ctl, &mut m, 102), OwnedStep::ToR);
        assert_eq!(sorted(m.retired.clone()), [0, 1]);
        assert_eq!(ctl.resident_len(), 0);
        // The sticky bucket is declined in any epoch (the decline is the bucket's, not the key's).
        assert_eq!(step_key(&mut ctl, &mut m, 2), OwnedStep::ToR);
    }

    #[test]
    fn needs_reset_evicts_every_resident_program() {
        let mut ctl = Ctl::default();
        let mut m = resident_mock(4);
        assert_eq!(step_key(&mut ctl, &mut m, 0), OwnedStep::Committed);
        assert_eq!(step_key(&mut ctl, &mut m, 1), OwnedStep::Committed);
        assert_eq!(step_key(&mut ctl, &mut m, 2), OwnedStep::Committed);
        m.script
            .push_back(fail(Phase::Staged, FailStep::StageH2d, None));
        let r = step_key(&mut ctl, &mut m, 1);
        assert_failed(&r, DecodeHealth::NeedsReset);
        assert_eq!(
            sorted(m.retired.clone()),
            [0, 1, 2],
            "the failing program and the idle ones, once each"
        );
        assert_eq!(m.drops.get(), 3);
        assert_eq!(ctl.resident_len(), 0);
        assert!(!ctl.is_quarantined());
        // After the reset the load prepares anew.
        assert_eq!(step_key(&mut ctl, &mut m, 0), OwnedStep::Committed);
        assert_eq!(ctl.counters().prepares, 4);
    }

    #[test]
    fn a_quarantine_retains_the_failing_program_and_retires_the_others() {
        for failing_is_a_hit in [false, true] {
            let mut ctl = Ctl::default();
            let mut m = resident_mock(4);
            assert_eq!(step_key(&mut ctl, &mut m, 0), OwnedStep::Committed);
            assert_eq!(step_key(&mut ctl, &mut m, 1), OwnedStep::Committed);
            assert_eq!(step_key(&mut ctl, &mut m, 2), OwnedStep::Committed);
            let failing = if failing_is_a_hit { 0 } else { 2 };
            m.script.push_back(fail(
                Phase::Published,
                FailStep::Wait,
                Some(Quiescence::Unknown),
            ));
            let r = step_key(&mut ctl, &mut m, failing);
            assert_failed(&r, DecodeHealth::Quarantined);
            let want: Vec<u32> = (0..3).filter(|k| *k != failing).collect();
            assert_eq!(
                sorted(m.retired.clone()),
                want,
                "every other program retired once, idle"
            );
            assert_eq!(m.drops.get(), 2, "the failing program was never dropped");
            assert!(ctl.is_quarantined());
            assert_eq!(ctl.resident_len(), 0);
            assert!(!ctl.release());
            drop(ctl);
            assert_eq!(
                m.drops.get(),
                2,
                "neither a release nor the controller's drop runs its destructor"
            );
        }
    }

    #[test]
    fn a_declined_bucket_leaves_the_other_buckets_resident() {
        let mut ctl = Ctl::default();
        let mut m = resident_mock(4);
        assert_eq!(step_key(&mut ctl, &mut m, 0), OwnedStep::Committed);
        assert_eq!(step_key(&mut ctl, &mut m, 1), OwnedStep::Committed);
        m.prepare_declines.push_back(Some(Declined {
            scope: DeclineScope::BucketSticky,
            reason: DeclineReason::PartialAttach,
        }));
        assert_eq!(step_key(&mut ctl, &mut m, 2), OwnedStep::ToR);
        assert!(m.retired.is_empty(), "a bucket decline retires nothing");
        assert!(ctl.is_resident(&0) && ctl.is_resident(&1) && !ctl.is_resident(&2));
        // The others keep serving from the map; the declined bucket sticks without another prepare.
        assert_eq!(step_key(&mut ctl, &mut m, 0), OwnedStep::Committed);
        assert_eq!(step_key(&mut ctl, &mut m, 2), OwnedStep::ToR);
        assert_eq!(step_key(&mut ctl, &mut m, 1), OwnedStep::Committed);
        let c = ctl.counters();
        assert_eq!((c.prepares, c.resident_hits, c.sticky_hits), (3, 2, 1));
        assert_eq!(m.prepares, 3);
        // A load-sticky decline ends the owned route: the programs that can never run again go.
        let mut ctl = Ctl::default();
        let mut m = resident_mock(4);
        assert_eq!(step_key(&mut ctl, &mut m, 0), OwnedStep::Committed);
        assert_eq!(step_key(&mut ctl, &mut m, 1), OwnedStep::Committed);
        m.prepare_declines.push_back(Some(Declined {
            scope: DeclineScope::LoadSticky,
            reason: DeclineReason::SelfCheckVeto("planted".into()),
        }));
        assert_eq!(step_key(&mut ctl, &mut m, 2), OwnedStep::ToR);
        assert_eq!(sorted(m.retired.clone()), [0, 1]);
        assert_eq!(ctl.resident_len(), 0);
        assert_eq!(step_key(&mut ctl, &mut m, 0), OwnedStep::ToR);
        assert_eq!(m.prepares, 3, "a load-sticky decline never prepares again");
    }

    #[test]
    fn a_failed_revalidation_evicts_every_resident_program() {
        let mut ctl = Ctl::default();
        let mut m = resident_mock(4);
        assert_eq!(step_key(&mut ctl, &mut m, 0), OwnedStep::Committed);
        assert_eq!(step_key(&mut ctl, &mut m, 1), OwnedStep::Committed);
        m.current = false;
        m.revalidate.push_back(Err(Declined {
            scope: DeclineScope::BucketSticky,
            reason: DeclineReason::ReprepareDeclined,
        }));
        assert_eq!(step_key(&mut ctl, &mut m, 0), OwnedStep::ToR);
        assert_eq!(sorted(m.retired.clone()), [0, 1]);
        assert_eq!(ctl.resident_len(), 0);
        assert!(ctl.bucket_sticky(&bucket(1, 128)).is_some());
        assert!(ctl.bucket_sticky(&bucket(129, 192)).is_none());
        // The other bucket re-prepares and runs owned.
        m.current = true;
        assert_eq!(step_key(&mut ctl, &mut m, 1), OwnedStep::Committed);
    }

    #[test]
    fn the_resident_set_never_exceeds_the_host_capacity() {
        let mut ctl = Ctl::default();
        let mut m = resident_mock(2);
        for key in [0u32, 1, 2, 1, 3, 0] {
            assert_eq!(step_key(&mut ctl, &mut m, key), OwnedStep::Committed);
            assert!(
                ctl.resident_len() <= 2,
                "key {key}: {} resident",
                ctl.resident_len()
            );
        }
        // 0, 1 | 2 pushes out the least recently used (0) | 1 is a hit | 3 pushes out 2 | 0 pushes out 1.
        assert_eq!(m.retired, [0, 2, 1]);
        assert_eq!(
            m.events[..4],
            ["prepare 0", "prepare 1", "retire 0", "prepare 2"]
        );
        let c = ctl.counters();
        assert_eq!((c.prepares, c.resident_hits), (5, 1));
        // A host that answers 0 is read as 1.
        let mut ctl = Ctl::default();
        let mut m = resident_mock(0);
        assert_eq!(step_key(&mut ctl, &mut m, 0), OwnedStep::Committed);
        assert_eq!(step_key(&mut ctl, &mut m, 1), OwnedStep::Committed);
        assert_eq!(ctl.resident_len(), 1);
    }

    #[test]
    fn a_capacity_one_host_is_the_one_active_program_route() {
        let mut ctl = Ctl::default();
        let mut m = Mock::new();
        assert_eq!(m.capacity, 1);
        for key in [0u32, 1, 0] {
            assert_eq!(step_key(&mut ctl, &mut m, key), OwnedStep::Committed);
        }
        // Every key change is a prepare and the old program is retired BEFORE the new one exists.
        assert_eq!(
            m.events,
            [
                "prepare 0",
                "retire 0",
                "prepare 1",
                "retire 1",
                "prepare 0"
            ]
        );
        let c = ctl.counters();
        assert_eq!((c.prepares, c.resident_hits), (3, 0));
        assert_eq!(ctl.resident_len(), 1);
    }

    #[test]
    fn take_programs_hands_back_every_resident_program_once() {
        let mut ctl = Ctl::default();
        let mut m = resident_mock(4);
        for key in [0u32, 1, 2] {
            assert_eq!(step_key(&mut ctl, &mut m, key), OwnedStep::Committed);
        }
        assert!(ctl.holds_program());
        let taken = ctl.take_programs();
        assert_eq!(taken.iter().map(|p| p.id).collect::<Vec<_>>(), [2, 1, 0]);
        assert!(!ctl.holds_program() && ctl.take_programs().is_empty());
        assert!(ctl.release());
        assert_eq!(m.drops.get(), 0, "taking is not dropping");
        drop(taken);
        assert_eq!(m.drops.get(), 3);
    }

    #[test]
    fn preload_fills_free_capacity_and_leaves_the_active_program_alone() {
        let mut ctl = Ctl::default();
        let mut m = resident_mock(3);
        assert_eq!(step_key(&mut ctl, &mut m, 0), OwnedStep::Committed);
        let pre = |ctl: &mut Ctl, m: &mut Mock, key: u32| {
            let b = m.buckets[&(key % 100)];
            ctl.preload(m, &key, b, 0)
        };
        assert_eq!(pre(&mut ctl, &mut m, 0), Preload::Resident);
        assert_eq!(pre(&mut ctl, &mut m, 1), Preload::Prepared);
        assert_eq!(pre(&mut ctl, &mut m, 2), Preload::Prepared);
        assert_eq!(pre(&mut ctl, &mut m, 3), Preload::NoRoom);
        assert!(m.retired.is_empty(), "a preload never retires to make room");
        assert_eq!(
            ctl.program().map(|p| p.id),
            Some(0),
            "the active program stays the last step's"
        );
        let c = ctl.counters();
        assert_eq!(
            (
                c.prepares,
                c.resident_hits,
                c.owned_steps,
                c.fallback_tokens
            ),
            (3, 0, 1, 0)
        );
        // The first visit of a preloaded bucket is a resident hit: no prepare.
        assert_eq!(step_key(&mut ctl, &mut m, 1), OwnedStep::Committed);
        assert_eq!(step_key(&mut ctl, &mut m, 2), OwnedStep::Committed);
        assert_eq!(m.prepares, 3);
        assert_eq!(ctl.counters().resident_hits, 2);
    }

    #[test]
    fn preload_declines_one_bucket_only_and_respects_the_sticky_masks() {
        let mut ctl = Ctl::default();
        let mut m = resident_mock(4);
        assert_eq!(step_key(&mut ctl, &mut m, 0), OwnedStep::Committed);
        m.prepare_declines.push_back(Some(Declined {
            scope: DeclineScope::BucketSticky,
            reason: DeclineReason::SelfCheckUnavailable("planted".into()),
        }));
        let b1 = m.buckets[&1];
        assert_eq!(ctl.preload(&mut m, &1, b1, 0), Preload::Declined);
        assert!(
            ctl.bucket_sticky(&b1).is_some(),
            "the declined bucket is sticky as it is today"
        );
        assert_eq!(ctl.counters().fallback_tokens, 0, "a preload is no token");
        let b2 = m.buckets[&2];
        assert_eq!(ctl.preload(&mut m, &2, b2, 0), Preload::Prepared);
        assert_eq!(
            ctl.preload(&mut m, &1, b1, 0),
            Preload::Skipped,
            "a sticky bucket is never prepared again"
        );
        assert_eq!(m.prepares, 3);
        assert!(ctl.is_resident(&0) && ctl.is_resident(&2) && m.retired.is_empty());
        // The declined bucket's tokens go to R, the others keep running owned.
        assert_eq!(step_key(&mut ctl, &mut m, 1), OwnedStep::ToR);
        assert_eq!(step_key(&mut ctl, &mut m, 2), OwnedStep::Committed);
        // A cold load, an unadmitted bucket and a fatal setup error.
        m.warmed = false;
        let b3 = m.buckets[&3];
        assert_eq!(ctl.preload(&mut m, &3, b3, 0), Preload::Skipped);
        m.warmed = true;
        m.unadmitted.insert(
            3,
            Declined {
                scope: DeclineScope::BucketSticky,
                reason: DeclineReason::UnadmittedBucket,
            },
        );
        assert_eq!(ctl.preload(&mut m, &3, b3, 0), Preload::Declined);
        m.unadmitted.clear();
        let mut ctl = Ctl::default();
        let mut m = resident_mock(4);
        m.prepare_fatal = true;
        let b0 = m.buckets[&0];
        assert_eq!(ctl.preload(&mut m, &0, b0, 0), Preload::Failed);
        assert_eq!(m.latches.len(), 1);
        assert_eq!(m.latches[0].0, DecodeHealth::Quarantined);
        assert!(ctl.first_failure().is_some());
    }

    #[test]
    fn preload_follows_the_epoch_rule() {
        let mut ctl = Ctl::default();
        let mut m = resident_mock(4);
        assert_eq!(step_key(&mut ctl, &mut m, 0), OwnedStep::Committed);
        assert_eq!(step_key(&mut ctl, &mut m, 1), OwnedStep::Committed);
        let b = m.buckets[&2];
        assert_eq!(ctl.preload(&mut m, &102, b, 0), Preload::Prepared);
        assert_eq!(
            sorted(m.retired.clone()),
            [0, 1],
            "the stale programs are retired, the new one prepared"
        );
        assert_eq!(ctl.resident_len(), 1);
    }

    #[test]
    fn the_eager_prepare_is_due_once_after_the_first_committed_owned_step() {
        let mut route = owned_glue::OwnedRoute::default();
        assert!(
            !route.take_preload_due(false),
            "a warm-token bypass or a refusal is not a committed owned step"
        );
        assert!(route.take_preload_due(true));
        assert!(!route.take_preload_due(true), "once per load");
        // A harness that counts its own prepares keeps it off.
        let mut off = owned_glue::OwnedRoute::default();
        off.preload_off = true;
        assert!(!off.take_preload_due(true));
        assert!(!off.preloaded);
    }

    #[test]
    fn the_eager_prepare_summary_names_prepares_self_checks_and_memos() {
        assert_eq!(
            preload_summary(4, 3, 1, 5, 812.4),
            "[inkling2] owned resident programs: 4 bucket program(s) prepared ahead in 812 ms \
             (3 self-check run(s) on the device, 1 clean memo hit(s)); 5 resident"
        );
    }

    #[test]
    fn the_scratch_pregrow_runs_one_admitted_block_capped_at_max_seq() {
        // The load's widest admitted block, capped at max_seq (a prompt is never longer than the load).
        assert_eq!(pregrow_rows(2048, 8192, true, true), Ok(2048));
        assert_eq!(pregrow_rows(1024, 32768, true, true), Ok(1024));
        assert_eq!(pregrow_rows(2048, 1500, true, true), Ok(1500));
        // No blocked prefill (scalar loop: chunk 1), a block the measured free memory did not admit, and a
        // device that no longer holds the working set plus the headroom pre-grow nothing: each would hold memory
        // the load's admission never counted or eat the headroom later allocations rely on.
        assert!(pregrow_rows(1, 8192, true, true)
            .unwrap_err()
            .contains("no blocked prefill"));
        assert!(pregrow_rows(2048, 8192, false, true)
            .unwrap_err()
            .contains("not admitted"));
        assert!(pregrow_rows(2048, 8192, true, false)
            .unwrap_err()
            .contains("headroom"));
    }

    #[test]
    fn the_scratch_pregrow_line_names_rows_device_mib_and_the_admitted_working_set() {
        let grown = ScratchPregrow::Grown {
            rows: 2048,
            ms: 412.6,
            device_mib: 812,
            admitted_mib: 896,
            epoch: (1, 3),
        };
        assert_eq!(
            pregrow_line("q8", &grown),
            "[inkling2] shared prefill scratch pre-grown at load (kv q8): one 2048-row prefill in 413 ms, \
             812 MiB of device memory (admitted working set 896 MiB), scratch epoch 1 -> 3"
        );
        let skipped = pregrow_line("f16", &ScratchPregrow::Skipped("x".into()));
        assert!(
            skipped.contains("not pre-grown at load (kv f16): x"),
            "{skipped}"
        );
    }

    #[test]
    fn the_load_time_owned_preparation_applies_to_the_pm4_default_loads_only() {
        use OwnedDecodePolicy::*;
        for policy in [TryQualifiedGfx1100, TryQualifiedGfx1201] {
            assert_eq!(owned_load_prep_skip(policy, true, true), None, "{policy:?}");
            assert!(owned_load_prep_skip(policy, false, true).is_some());
            assert!(owned_load_prep_skip(policy, true, false).is_some());
        }
        // The kill switch (incumbent) and exact gfx1151 (a per-bucket warm token of the requests) skip it.
        for policy in [Incumbent, StrictGfx1151] {
            assert!(
                owned_load_prep_skip(policy, true, true).is_some(),
                "{policy:?}"
            );
        }
    }

    #[test]
    fn the_skip_reasons_name_what_the_user_can_act_on() {
        use OwnedDecodePolicy::*;
        let strict = owned_load_prep_skip(StrictGfx1151, true, true).unwrap();
        assert!(
            strict.contains("gfx1151") && strict.contains("no queue program"),
            "{strict}"
        );
        let off = owned_load_prep_skip(Incumbent, true, true).unwrap();
        assert!(
            off.contains("switched on") && off.contains("gfx1100"),
            "{off}"
        );
        assert!(owned_load_prep_skip(TryQualifiedGfx1201, false, true)
            .unwrap()
            .contains("PM4"));
        assert!(owned_load_prep_skip(TryQualifiedGfx1201, true, false)
            .unwrap()
            .contains("already served"));
    }
}

/// Lab fault seam of the served path ([`crate::decode_replay::DecodePm4::lab_plant_fault_after_stage`]):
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

/// The CPU decisions of the exact-gfx1151 (Halo) owned route's seam in [`DecodeServe::step`]: which tokens the
/// Halo hook takes, and that every other route stays the incumbent's.
#[cfg(test)]
mod halo_route_tests {
    use super::*;
    use crate::owned_route::BucketKey;

    const ALL_POLICIES: [OwnedDecodePolicy; 3] = [
        OwnedDecodePolicy::Incumbent,
        OwnedDecodePolicy::TryQualifiedGfx1100,
        OwnedDecodePolicy::StrictGfx1151,
    ];

    fn unpinned() -> EagerReason {
        EagerReason::Ineligible(
            "gfx1151: HIP graph not the default (no measured win; HIPFIRE_REPLAY_BACKEND=hip arms it)"
                .into(),
        )
    }

    fn caps(arch: &str) -> ArchCaps {
        ArchCaps::new(
            arch,
            std::sync::Arc::new(rdna_compute::feature_flags::FeatureFlags::for_test(arch)),
        )
    }

    /// The Halo policy is the default on exact gfx1151 and only there; the kill switch gives the incumbent, no
    /// registry and no hook.
    #[test]
    fn the_halo_default_policy_is_strict_on_exact_gfx1151_only() {
        assert_eq!(OwnedDecodePolicy::default(), OwnedDecodePolicy::Incumbent);
        let halo = caps("gfx1151");
        assert_eq!(policy_for(&halo, true), OwnedDecodePolicy::StrictGfx1151);
        assert!(registry_wanted(&halo, true));
        assert_eq!(policy_for(&halo, false), OwnedDecodePolicy::Incumbent);
        assert!(!registry_wanted(&halo, false));
        // gfx1100 and gfx1201 keep their defaults; killed they are the incumbent.
        for (arch, policy) in [
            ("gfx1100", OwnedDecodePolicy::TryQualifiedGfx1100),
            ("gfx1201", OwnedDecodePolicy::TryQualifiedGfx1201),
        ] {
            let c = caps(arch);
            assert_eq!(policy_for(&c, true), policy, "{arch}");
            assert_eq!(
                policy_for(&c, false),
                OwnedDecodePolicy::Incumbent,
                "{arch}"
            );
        }
        // Every other card is the incumbent.
        for arch in ["gfx1150", "gfx1152", "gfx1151x", "gfx1200", "gfx942", ""] {
            assert_eq!(
                policy_for(&caps(arch), true),
                OwnedDecodePolicy::Incumbent,
                "{arch:?}"
            );
        }
    }

    /// Opt-in off, or any other policy: Halo keeps the incumbent eager return exactly.
    #[test]
    fn only_the_halo_policy_on_exact_gfx1151_takes_the_unpinned_eager_token() {
        let u = unpinned();
        for policy in ALL_POLICIES {
            for exact in [false, true] {
                for route_r in [false, true] {
                    let want = policy == OwnedDecodePolicy::StrictGfx1151 && exact && !route_r;
                    assert_eq!(
                        halo_owned_selected(policy, exact, route_r, &u, Some(&u)),
                        want,
                        "{policy:?} exact_gfx1151 {exact} route_r {route_r}"
                    );
                }
            }
        }
        // The Halo policy on gfx1100 or any other card is the incumbent.
        assert!(!halo_owned_selected(
            OwnedDecodePolicy::StrictGfx1151,
            false,
            false,
            &u,
            None
        ));
    }

    /// Only the unpinned-gfx1151 reason is the Halo hook's: the kill switch, a refused arena, an unadmitted
    /// row, a sticky reason and an explicit `HIPFIRE_REPLAY_BACKEND` pin (no unpinned reason at all) keep
    /// their eager or graph route.
    #[test]
    fn every_other_eager_reason_keeps_its_route() {
        let u = unpinned();
        let halo = OwnedDecodePolicy::StrictGfx1151;
        for why in [
            EagerReason::Killed,
            EagerReason::ArenaRefused("no arena".into()),
            EagerReason::Sticky("capture failed".into()),
            EagerReason::Ineligible("inside a foreign graph capture".into()),
            EagerReason::Ineligible("the owned stream is capturing".into()),
            EagerReason::Ineligible("not admitted: wrong codec".into()),
        ] {
            assert!(
                !halo_owned_selected(halo, true, false, &why, Some(&u)),
                "{why:?}"
            );
        }
        // An explicit backend pin: the unpinned reason does not exist, so nothing is selected.
        assert!(!halo_owned_selected(halo, true, false, &u, None));
        assert!(halo_owned_selected(halo, true, false, &u, Some(&u)));
    }

    /// The exact gfx1100 hook is unchanged: the PM4-eligible branch under the gfx1100 policy, no bypass.
    #[test]
    fn the_gfx1100_hook_condition_is_unchanged_and_never_the_halo_policy() {
        for policy in ALL_POLICIES {
            for backend in [
                DecodeBackend::Eager,
                DecodeBackend::Graph,
                DecodeBackend::Pm4,
            ] {
                for route_r in [false, true] {
                    let want = backend == DecodeBackend::Pm4
                        && policy == OwnedDecodePolicy::TryQualifiedGfx1100
                        && !route_r;
                    assert_eq!(
                        gfx1100_owned_applies(backend, policy, route_r),
                        want,
                        "{backend:?} {policy:?} route_r {route_r}"
                    );
                }
            }
        }
        // The Halo policy never reaches the gfx1100 hook (a Halo load has no PM4 backend either).
        assert!(!gfx1100_owned_applies(
            DecodeBackend::Pm4,
            OwnedDecodePolicy::StrictGfx1151,
            false
        ));
    }

    /// `HIPFIRE_INKLING2_OWNED_DECODE=0` disables the owned route on EVERY arch, in the policy and in the
    /// registry (and, in a lab build, a policy install). The spelling rule is shared with the prelude: only `1`
    /// or unset leave the route on.
    #[test]
    fn the_kill_switch_overrides_every_owned_default() {
        let archs = [
            "gfx1100", "gfx1151", "gfx1201", "gfx1200", "gfx1150", "gfx942", "",
        ];
        for arch in archs {
            let c = caps(arch);
            assert_eq!(
                policy_for(&c, false),
                OwnedDecodePolicy::Incumbent,
                "{arch:?}: the kill switch gives the incumbent"
            );
            assert!(
                !registry_wanted(&c, false),
                "{arch:?}: the kill switch keeps the registry off"
            );
        }
        for (v, enabled) in [
            (None, true),
            (Some("1"), true),
            (Some("0"), false),
            (Some("off"), false),
        ] {
            assert_eq!(owned_env_value(v) == Ok(true), enabled, "{v:?}");
        }
        // A lab harness cannot install an owned policy over the switch; the incumbent is always installable.
        #[cfg(feature = "lab")]
        {
            for policy in [
                OwnedDecodePolicy::TryQualifiedGfx1100,
                OwnedDecodePolicy::StrictGfx1151,
                OwnedDecodePolicy::TryQualifiedGfx1201,
            ] {
                assert!(install_refused(false, policy).is_some(), "{policy:?}");
                assert!(install_refused(true, policy).is_none(), "{policy:?}");
            }
            assert!(install_refused(false, OwnedDecodePolicy::Incumbent).is_none());
        }
    }

    /// The gfx1201 hook is the PM4-eligible branch under the gfx1201 policy alone, no other policy reaches it,
    /// and neither the gfx1100 hook nor the Halo hook takes a gfx1201 token.
    #[test]
    fn the_gfx1201_hook_is_its_own() {
        for policy in ALL_POLICIES
            .into_iter()
            .chain([OwnedDecodePolicy::TryQualifiedGfx1201])
        {
            for backend in [
                DecodeBackend::Eager,
                DecodeBackend::Graph,
                DecodeBackend::Pm4,
            ] {
                for route_r in [false, true] {
                    let want = backend == DecodeBackend::Pm4
                        && policy == OwnedDecodePolicy::TryQualifiedGfx1201
                        && !route_r;
                    assert_eq!(gfx1201_owned_applies(backend, policy, route_r), want);
                }
            }
        }
        assert!(!gfx1100_owned_applies(
            DecodeBackend::Pm4,
            OwnedDecodePolicy::TryQualifiedGfx1201,
            false
        ));
        // The Halo hook never takes a gfx1201 token either.
        let u = unpinned();
        assert!(!halo_owned_selected(
            OwnedDecodePolicy::TryQualifiedGfx1201,
            true,
            false,
            &u,
            Some(&u)
        ));
    }

    /// The device and the policy together select the hook: the gfx1201 hook is reached only on exact gfx1201
    /// under its policy, on the PM4 backend, with no lab bypass; a wrong arch (the gfx1201 policy elsewhere, the
    /// gfx1100 policy on gfx1201), the incumbent policy and every non-PM4 backend take the incumbent route. The
    /// kill switch (`HIPFIRE_GRAPH=0`) is an eager pick that never reaches a hook.
    #[test]
    fn the_hook_is_selected_by_the_policy_and_the_exact_device() {
        for policy in ALL_POLICIES
            .into_iter()
            .chain([OwnedDecodePolicy::TryQualifiedGfx1201])
        {
            for backend in [
                DecodeBackend::Eager,
                DecodeBackend::Graph,
                DecodeBackend::Pm4,
            ] {
                for route_r in [false, true] {
                    for gfx1201 in [false, true] {
                        let want = if backend == DecodeBackend::Pm4 && !route_r {
                            match (policy, gfx1201) {
                                (OwnedDecodePolicy::TryQualifiedGfx1201, true) => {
                                    Some(OwnedHook::Gfx1201)
                                }
                                (OwnedDecodePolicy::TryQualifiedGfx1100, false) => {
                                    Some(OwnedHook::Gfx1100)
                                }
                                _ => None,
                            }
                        } else {
                            None
                        };
                        assert_eq!(
                            owned_hook(backend, policy, route_r, gfx1201),
                            want,
                            "{policy:?} {backend:?} route_r {route_r} gfx1201 {gfx1201}"
                        );
                    }
                }
            }
        }
        assert_eq!(
            route_of_pick(Err(Pick::from(EagerReason::Killed))),
            PickRoute::Eager(EagerReason::Killed)
        );
    }

    /// The gfx1201 hook's decline discipline (the Halo hook's, counters shared): a per-call plan error is
    /// counted once (a fallback token, never an owned step) and sticks nothing; a state-inconsistency error
    /// latches the session, every later token is a counted sticky hit without a plan, and a reset lifts it.
    #[test]
    fn the_gfx1201_hook_counts_plan_declines_and_sticks_a_state_error_per_session() {
        let mut route = owned_glue::OwnedRoute::default();
        assert!(!route.take_session_sticky_token());
        route.decline_plan("pos 9 != seq_pos 4 (out-of-order)".into(), false);
        let c = route.counters();
        assert_eq!(
            (
                c.plan_declines,
                c.fallback_tokens,
                c.sticky_hits,
                c.owned_steps
            ),
            (1, 1, 0, 0)
        );
        assert!(
            !route.take_session_sticky_token(),
            "a per-call decline does not stick"
        );
        route.decline_plan("visit 7 cursor 5 != pos 4".into(), true);
        assert!(route.stats().session_sticky.is_some());
        assert!(route.take_session_sticky_token());
        assert!(route.take_session_sticky_token());
        let c = route.counters();
        assert_eq!(
            (c.plan_declines, c.sticky_hits, c.fallback_tokens),
            (2, 2, 4)
        );
        assert!(!c.is_clean());
        route.reset_session();
        assert!(route.stats().session_sticky.is_none());
        assert!(
            !route.take_session_sticky_token(),
            "a reset re-admits the owned route"
        );
    }

    #[test]
    fn the_owned_route_serves_through_the_owned_and_the_warm_backend() {
        assert_eq!(ServeRoute::Owned.backend(), DecodeBackend::Pm4);
        assert_eq!(
            ServeRoute::Eager(EagerReason::OwnedWarm).backend(),
            DecodeBackend::Eager
        );
    }

    /// The Halo warm set is per bucket: a warm token marks its bucket only, is counted once, and every
    /// other bucket (another codec, capacity or key band) is still cold.
    #[test]
    fn the_halo_warm_set_is_per_bucket_and_counted() {
        let b = |lo, hi| BucketKey {
            load_generation: 1,
            kv_f16: true,
            max_seq: 2053,
            lo,
            hi,
        };
        let mut route = owned_glue::OwnedRoute::default();
        assert!(!route.warmed_for(&b(1, 128)));
        assert_eq!(route.stats().warm_steps, 0);
        route.mark_warm(b(1, 128));
        assert!(route.warmed_for(&b(1, 128)));
        assert!(!route.warmed_for(&b(129, 192)));
        assert!(!route.warmed_for(&BucketKey {
            kv_f16: false,
            ..b(1, 128)
        }));
        assert!(!route.warmed_for(&BucketKey {
            max_seq: 4100,
            ..b(1, 128)
        }));
        assert_eq!(route.stats().warm_steps, 1);
        // A warm token is a bypass, never a fallback or a prepare.
        assert_eq!(route.counters().fallback_tokens, 0);
        assert_eq!(route.counters().prepares, 0);
    }
}
