// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Host-only speculative-window transaction of the multicard (EP2 / PP2)
//! native-MTP lanes (`release-0.4.3/mgmtp/DESIGN.md` §3.2, §4).
//!
//! One authoritative root ([`MeshRoot`]) chooses route, depth, proposal
//! source and accepted prefix for every request; every other participant
//! ([`RankSession`], behind a [`LaneMeshExecutor`]) replays the root's
//! messages. Nothing in this module launches device work: topology owners
//! (S3 EP, S5 PP) implement [`LaneMeshExecutor`] and call the reducer in the
//! order [`run_mesh_step`] shows.
//!
//! ```text
//!  Idle ─plan_window→ Planned ─collect_ready→ Armed ─draft rounds→ Drafted
//!   ▲                                                                │ seal_verify
//!   │                                                                ▼ collect_verify
//!  Published ←publish_commit─ Prepared ←collect_prepared─ Decided ←decide_commit─ Verified
//!                         (Aborted is terminal and reachable from any phase)
//! ```
//!
//! Invariants enforced here:
//!
//! - **Root-only decisions.** Policy (route/depth/source), the per-request
//!   RNG, acceptance and `consumed_rows` exist only in [`MeshRoot`], which
//!   can only be built for the root/sampler rank. A follower result that
//!   carries proposals or sampler output aborts the step. A sampled lane may
//!   have its verify rows drawn on the sampler owner's device
//!   ([`DeviceSampleSpec`]): the root *lends* the lane's staged RNG state for
//!   that one verify and takes the advanced state back in [`DevicePick`]; the
//!   committed RNG still moves only at [`MeshRoot::publish_commit`].
//! - **Plan purity.** [`MeshRoot::plan_window`] reads only root-owned state
//!   and the *merged* evidence of the previous step; rank-local timings
//!   reach it solely through [`merge_evidence`].
//! - **Two-phase publish.** Every mutation of root state (generated IDs,
//!   RNG successor, floor/agreement, cost fit, copy history, positions) is
//!   staged inside the step and applied by [`MeshRoot::publish_commit`],
//!   which is infallible and reachable only from `Prepared`. An abort at
//!   any earlier phase drops the staged state: nothing was published.
//! - **Consumed rows.** A lane consumes `1 + target_commit_accept_len`
//!   rows of its verify block; the bonus/correction token is predicted but
//!   not consumed, and an accepted EOS draft stays the pending seed.
//! - **Identity.** Slot numbers never identify a request: every message is
//!   keyed by [`LaneWindowKey`] (full [`RequestEpoch`], lane generation,
//!   window sequence) inside a [`MeshStepKey`].
//! - **Head ownership (X2 draft split).** A lane's head is replicated on every
//!   EP head rank (`LanePlan::head_rank == None`: today's protocol) until the
//!   root's `plan_window` sees two or more live head lanes in one window and
//!   gives each an owner rank (`MeshRoot::set_draft_split`). An owned lane's
//!   head work (draft ops, catch-up, probe, head repair, tickets) belongs to
//!   its owner alone ([`heads_lane`]); each draft op is answered by its owner
//!   (the sampler owner for a replicated lane) and the root merges the answers
//!   in op order. Ownership is one-way and ends with the lane.

use crate::gpu_forward_lanes::{LaneAllRowsRule, StageName, LANE_MAX_ROWS};
use crate::lane::LabRoutes;
use crate::lane_exec::LaneRoute;
use crate::mesh_lane_copy::{
    head_outcome, CopyLane, CopyPool, CopyProposal, CopyShadow, HeadWindow,
};
use crate::mtp_lanes::{
    lane_cost_trace_enabled, step_trace_line, LaneCostModel, LaneCostProfile, LaneDepthCost,
    LaneSpecPolicy, LaneStepCost, RouteTraceCtx,
};
use crate::mtp_spec::{target_commit_accept_len, HeadLag, NGRAM_DEPTHS};
use crate::sampled_lane::{DraftRead, LaneRng, RowHandle};
use hipfire_runtime::batch_exact::{class_row_exact, RequestClass};
use hipfire_runtime::ngram_mod::NgramModConfig;
use hipfire_runtime::sampler::SamplerConfig;
use hipfire_runtime::slot_batch::RequestEpoch;
use hipfire_runtime::spec::{accept_greedy_prefix, GreedyAccept, MtpWindow};
use std::collections::{HashMap, HashSet};
use std::fmt;

// ---------------------------------------------------------------------------
// Digest
// ---------------------------------------------------------------------------

/// FNV-1a: deterministic across processes and toolchains (unlike
/// `DefaultHasher`), so root and ranks can compare plan digests.
struct Digest(u64);

impl Digest {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
    fn u64(&mut self, v: u64) -> &mut Self {
        for b in v.to_le_bytes() {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
        self
    }
    fn usize(&mut self, v: usize) -> &mut Self {
        self.u64(v as u64)
    }
    fn u32(&mut self, v: u32) -> &mut Self {
        self.u64(u64::from(v))
    }
    fn bool(&mut self, v: bool) -> &mut Self {
        self.u64(u64::from(v))
    }
    fn slice(&mut self, v: &[u32]) -> &mut Self {
        self.usize(v.len());
        for &t in v {
            self.u32(t);
        }
        self
    }
    fn lane_key(&mut self, k: &LaneWindowKey) -> &mut Self {
        self.u64(k.request_epoch.request_tag)
            .u64(k.request_epoch.owner_generation)
            .u64(k.lane_generation)
            .u64(k.window_seq)
    }
    fn finish(&self) -> u64 {
        self.0
    }
}

// ---------------------------------------------------------------------------
// Keys and phases
// ---------------------------------------------------------------------------

/// One lane's window identity. `request_epoch` is the full
/// (tag, owner generation); `lane_generation` is the root's monotonic
/// admission counter (so a re-admitted epoch can never match a stale
/// message); `window_seq` counts the lane's published windows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LaneWindowKey {
    pub request_epoch: RequestEpoch,
    pub lane_generation: u64,
    pub window_seq: u64,
}

/// One mesh step: topology generation, step sequence, the ordered lane keys
/// and the stage-policy digest. Every rank message echoes it.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MeshStepKey {
    pub topology_generation: u64,
    pub step_seq: u64,
    pub lanes: Vec<LaneWindowKey>,
    pub policy_digest: u64,
}

/// Where a step is. `Aborted` is terminal and reachable from every other
/// phase.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StepPhase {
    Idle,
    Planned,
    Armed,
    Drafted,
    Verified,
    Decided,
    Prepared,
    Published,
    Aborted,
}

/// Which topology a mesh is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeshKind {
    Ep,
    Pp,
    /// One rank that is root, target, head and sampler (the single-card
    /// lanes). No gathers, no pipeline edges.
    Single,
}

/// What a rank owns. Device ordinal and layer order are NOT identity:
/// `rank` indexes the mesh's ranks/bands, and the PP root is the *output*
/// band wherever it sits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RankOwnership {
    pub rank: usize,
    pub kind: MeshKind,
    /// Owns target state (every EP rank; every PP band for its layers).
    pub target: bool,
    /// Owns the MTP head operator and per-lane head state.
    pub head: bool,
    /// Returns target picks/probabilities to the root.
    pub sampler: bool,
    /// Runs the chooser, RNG and acceptance (exactly one per mesh).
    pub root: bool,
}

impl RankOwnership {
    /// EP: every rank owns the replicated target and a head share; rank 0 is
    /// the root and the only sampler.
    pub const fn ep(rank: usize) -> Self {
        Self {
            rank,
            kind: MeshKind::Ep,
            target: true,
            head: true,
            sampler: rank == 0,
            root: rank == 0,
        }
    }

    /// PP: every band owns target layers; only the output band owns the
    /// head, samples, and is the root.
    pub const fn pp(rank: usize, output_band: bool) -> Self {
        Self {
            rank,
            kind: MeshKind::Pp,
            target: true,
            head: output_band,
            sampler: output_band,
            root: output_band,
        }
    }
}

impl RankOwnership {
    /// Single card: the one rank owns target, head and sampling and is the
    /// root.
    pub const fn single() -> Self {
        Self {
            rank: 0,
            kind: MeshKind::Single,
            target: true,
            head: true,
            sampler: true,
            root: true,
        }
    }
}

fn validate_world(world: &[RankOwnership]) -> Result<RankOwnership, ProtocolError> {
    let bad = |m: &str| Err(ProtocolError::Config(m.to_string()));
    if world.is_empty() {
        return bad("empty rank set");
    }
    let mut seen = HashSet::new();
    if !world.iter().all(|r| seen.insert(r.rank)) {
        return bad("duplicate rank id");
    }
    if world.iter().any(|r| r.kind != world[0].kind) {
        return bad("mixed EP/PP ranks");
    }
    let roots: Vec<_> = world.iter().filter(|r| r.root).collect();
    if roots.len() != 1 {
        return bad("a mesh needs exactly one root rank");
    }
    let root = *roots[0];
    if !root.sampler || !root.head || !root.target {
        return bad("the root must own target, head and sampler");
    }
    if world.iter().filter(|r| r.sampler).count() != 1 {
        return bad("exactly one sampler owner");
    }
    if world.iter().any(|r| !r.target) {
        return bad("every rank owns target state");
    }
    if world[0].kind == MeshKind::Ep && world.iter().any(|r| !r.head) {
        return bad("EP: every rank runs the matched head calls");
    }
    if world[0].kind == MeshKind::Pp && world.iter().any(|r| r.head && !r.root) {
        return bad("PP: only the output band owns the head");
    }
    if world[0].kind == MeshKind::Single && world.len() != 1 {
        return bad("Single: exactly one rank");
    }
    Ok(root)
}

// ---------------------------------------------------------------------------
// Errors and abort record
// ---------------------------------------------------------------------------

/// The single failure record of an aborted step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AbortRecord {
    pub key: Option<MeshStepKey>,
    pub phase: StepPhase,
    pub rank: Option<usize>,
    pub reason: String,
}

impl fmt::Display for AbortRecord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "mesh step aborted in {:?}{}: {}",
            self.phase,
            self.rank
                .map(|r| format!(" (rank {r})"))
                .unwrap_or_default(),
            self.reason
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EvidenceError {
    /// The receipts belong to another step (or topology generation).
    Stale(String),
    /// A rank of the mesh sent no receipt (or an unknown rank did).
    Missing(String),
    /// Operation counts disagree between ranks or with the decision.
    Incoherent(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProtocolError {
    Config(String),
    /// A call out of phase order (a caller bug; state is unchanged).
    Phase {
        op: &'static str,
        actual: StepPhase,
    },
    /// The step was aborted (this call or earlier); the mesh is quarantined.
    Aborted(AbortRecord),
    UnknownLane(RequestEpoch),
    StaleEpoch(RequestEpoch),
    LaneNotLive(RequestEpoch),
    Budget(String),
    /// One or more ranks refused the plan before any device work.
    Preflight(Vec<(usize, String)>),
    StaleEvidence(String),
    Evidence(EvidenceError),
}

impl fmt::Display for ProtocolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(m) => write!(f, "mesh lane protocol config: {m}"),
            Self::Phase { op, actual } => write!(f, "{op}: wrong phase {actual:?}"),
            Self::Aborted(r) => write!(f, "{r}"),
            Self::UnknownLane(e) => write!(f, "unknown lane {e:?}"),
            Self::StaleEpoch(e) => write!(f, "stale request epoch {e:?}"),
            Self::LaneNotLive(e) => write!(f, "lane {e:?} is terminal/cancelled"),
            Self::Budget(m) => write!(f, "plan exceeds admitted budget: {m}"),
            Self::Preflight(v) => write!(f, "preflight rejected by {v:?}"),
            Self::StaleEvidence(m) => write!(f, "stale evidence: {m}"),
            Self::Evidence(e) => write!(f, "evidence: {e:?}"),
        }
    }
}

impl std::error::Error for ProtocolError {}

/// A rank-side failure (device error, ownership violation, bad message).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RankError {
    pub rank: usize,
    pub reason: String,
}

impl RankError {
    fn new(rank: usize, reason: impl Into<String>) -> Self {
        Self {
            rank,
            reason: reason.into(),
        }
    }
}

// ---------------------------------------------------------------------------
// Plan-side messages
// ---------------------------------------------------------------------------

/// How a lane's next token is produced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplingMode {
    Greedy,
    /// Same-seed naive lane sampling (existing AR contract); the draw
    /// authority is the root.
    NaiveSampled,
    /// Leviathan accept/residual (S4); root-only draws.
    Leviathan,
}

/// Where a window's proposals come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProposalSource {
    /// No proposals: an AR window (or forced rows).
    None,
    /// The native MTP head drafts (`Draft` ops in head rounds).
    Native,
    /// Root-known copy candidates (point-mass q); no head rounds.
    Copy,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LaneKind {
    Decode,
    /// Emitter-forced tokens: not proposals, no RNG, no policy, no
    /// acceptance. Rows are `[seed, f1..f_{n-1}]`; `f_n` becomes the seed.
    Forced(Vec<u32>),
}

/// The head's alignment with the target, root-known.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeadState {
    /// Head position equals target position.
    Aligned,
    /// Head lags the target from `from` (retired lane keeping copy).
    Lag { from: usize },
    /// Truly head-free (no copy future).
    Free,
}

/// Where the head ends after the commit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeadEnd {
    Aligned { end: usize },
    Lag { from: usize, to: usize },
    Free,
}

/// The owed head rows head owners append before a window's head work (the
/// plan's catch-up): token `from + i` is `tokens[i]`, paired with the target
/// hidden of `from + i - 1` (the head's pending hidden for the first).
/// Teacher-forced: no FFN, no head gather.
///
/// Rank contract: the catch-up is committed head work, run as the first head
/// operation of round 0 and **before** the lane's head ticket is taken: the
/// ticket (and so `prepare_commit`'s head restore) is the head right after
/// the catch-up, which leaves it `Aligned` at `from + tokens.len()`, the
/// lane's window position.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CatchUp {
    pub from: usize,
    pub tokens: Vec<u32>,
}

/// The teacher-forced head rows of `prepare_commit`, after the repair to the
/// head's ticket: `owed` lag rows first (a flush at capacity, or before a
/// copy takeover / forced realignment that has no plan catch-up), then the
/// window's `retained` consumed rows (token `p` with the target hidden of
/// `p - 1`). Both zero: the head is not touched (a retired AR token that
/// only owes its row, or a head-free lane).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HeadAppend {
    pub owed: usize,
    pub retained: usize,
}

impl HeadAppend {
    pub fn total(&self) -> usize {
        self.owed + self.retained
    }
}

/// What the first-candidate confirmation of a copy window decided.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfirmOutcome {
    /// Not a confirmed-copy plan (native, AR, forced, or an established
    /// copy source that omits the head's row-0 draft).
    NotAsked,
    /// The head's row-0 argmax equalled the first candidate: copy window.
    Confirmed,
    /// It did not: the window fell back to the native route (or AR).
    Missed,
}

/// A request's admission at the root (mirrored to ranks as [`LaneAdmit`]).
#[derive(Clone, Debug)]
pub struct LaneAdmission {
    pub epoch: RequestEpoch,
    /// Target position of the seed (prompt length after prefill).
    pub position: usize,
    pub seed: u32,
    pub eos: Option<u32>,
    pub rng_seed: u64,
    /// Full prompt (seeds the request's copy history).
    pub prompt: Vec<u32>,
    /// Draft capacity of the lane (`None`: a non-spec AR lane).
    pub spec_k: Option<usize>,
    pub head: HeadState,
    /// Arm the root copy lane for this request (a request-local context
    /// seeded from the full `prompt`). Inactive unless the root has a copy
    /// lane ([`MeshRoot::with_copy_lane`]) and the lane is a spec lane.
    pub copy: bool,
    /// The owed head tokens of an inherited `HeadState::Lag { from }`:
    /// `position - from` tokens at positions `from..position`; empty for every
    /// other head state. A lag without an armed copy lane is dropped (the
    /// lane is head-free).
    pub head_lag: Vec<u32>,
}

/// What a rank learns of an admission: identity only. No RNG, no policy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaneAdmit {
    pub epoch: RequestEpoch,
    pub lane_generation: u64,
    pub position: usize,
    pub spec: bool,
}

/// One lane's per-step request from the driver. The copy candidates are the
/// root's own (its request-local copy context), not the driver's.
#[derive(Clone, Debug)]
pub struct LaneRequest {
    pub epoch: RequestEpoch,
    /// Tokens the request may still emit (> 0).
    pub remaining: usize,
    /// Positions left before `max_seq_len` (rows this window may consume).
    pub context_left: usize,
    /// Forced control tokens (not proposals).
    pub forced: Option<Vec<u32>>,
    pub sampling: SamplingMode,
    /// The client sampling class, independent of wide-verify eligibility.
    pub request_class: RequestClass,
    /// Whether this lane may verify in the wide pass (unseeded sampled only).
    /// Effective only with `HIPFIRE_QWEN4_EP_SAMPLED_WIDE_VERIFY=1` (`lane_is_wide`).
    pub wide_verify: bool,
}

/// The admitted per-step limits (the `LaneSpecBudget` slice the protocol
/// needs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowBudgets {
    pub max_lanes: usize,
    /// `1 + max(native_k, armed_copy_take_cap)`, at most [`LANE_MAX_ROWS`].
    pub verify_rows_per_lane: usize,
    /// Total rows this step may carry (`lanes × verify_rows_per_lane` when
    /// capacity is sized per lane).
    pub max_rows: usize,
    /// Copy proposals' depth cap (`min(n_max, row-exact rows − 1)`).
    pub copy_take_cap: usize,
    pub lab: LabRoutes,
    /// PP: lanes per pipeline microbatch (`None`: one whole-step batch).
    pub pp_microbatch_lanes: Option<usize>,
    /// Fixed capacity of a retired lane's owed head rows
    /// (`LaneSpecBudget.head_lag_rows`, at least 1 is used): a full record is
    /// flushed.
    pub head_lag_rows: usize,
}

/// The stage policy every rank must agree on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StagePolicy {
    pub moe_layers: usize,
    /// EP `moe=once` (one exchange per layer per row group) vs per-lane.
    pub moe_once: bool,
    pub stream_bf16: bool,
    /// The load-constant facts of the one predicate that decides whether a verify step runs
    /// its routed MoE once over all rows ([`LaneAllRowsRule::moe_all_rows`]); the executor
    /// (`forward_lanes`) and this root's ledger ask the same rule. Roots that never run the
    /// EP all-rows MoE (PP, single, scripted) carry [`LaneAllRowsRule::never`].
    pub all_rows: LaneAllRowsRule,
}

/// Immutable root configuration.
#[derive(Clone, Copy, Debug)]
pub struct RootConfig {
    pub topology_generation: u64,
    pub stage: StagePolicy,
    pub floor_enabled: bool,
}

/// One lane of a [`WindowStart`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LanePlan {
    pub key: LaneWindowKey,
    pub kind: LaneKind,
    /// Absolute position of the seed (the window's first row).
    pub position: usize,
    pub seed: u32,
    /// The native chooser's route (floor accounting); `Ar` on non-spec and
    /// forced lanes. A copy window keeps the native route it overrides.
    pub route: LaneRoute,
    /// The planned source. A `Copy` plan with `copy_confirm` is only
    /// *planned* copy: the window stays a copy window unless the head's
    /// row-0 confirmation misses (then the native route, or AR); see
    /// [`SourceAccounting`] for the final source.
    pub source: ProposalSource,
    /// Most proposals this window verifies: the native depth, or the copy
    /// candidates kept (the larger of the two for a confirmed-copy plan,
    /// whose fallback is the native route); 0 for AR/forced.
    pub max_depth: usize,
    /// Copy candidates (only `ProposalSource::Copy`), chosen by the root's
    /// copy chooser (cut after the first EOS).
    pub copy_drafts: Vec<u32>,
    /// The copy source is not yet established: round 0 runs one head Draft
    /// for such a lane and the window stays a copy window only if its argmax
    /// equals `copy_drafts[0]`. An established source omits it: a copy window
    /// then runs no head round.
    pub copy_confirm: bool,
    /// The native route's depth (`Batched { k_max }`, clamped), else 0: the
    /// fallback of a missed confirmation.
    pub native_depth: usize,
    /// Owed head rows head owners append before any head work of this window
    /// (a lagging head the window must draft from).
    pub catch_up: Option<CatchUp>,
    pub sampling: SamplingMode,
    /// The client sampling class, independent of wide-verify eligibility.
    pub request_class: RequestClass,
    /// See [`LaneRequest::wide_verify`].
    pub wide_verify: bool,
    pub eos: Option<u32>,
    pub remaining: usize,
    /// The drafts budget the floor observes.
    pub budget: usize,
    /// The head's state at the window's start. A retired lane without a copy
    /// future is `Free`; `Lag` exists only while a copy future keeps the owed
    /// rows.
    pub head: HeadState,
    /// Which rank alone holds this lane's live head (`Some`; X2 draft split),
    /// or `None`: replicated, every head rank runs the lane's head work.
    /// Root-assigned ([`MeshRoot::plan_window`]), one-way (never back to
    /// `None`, never moves) and part of the plan digest.
    pub head_rank: Option<usize>,
}

impl LanePlan {
    /// Whether a head rank must copy out the head's candidate read for this
    /// lane's draft proposals (a Leviathan lane draws its tokens from `q`):
    /// a native window, and a copy window whose first-candidate confirmation
    /// can miss into a native one (`copy_confirm` with `native_depth > 0`: the
    /// proposal that fails the confirmation is the native draft 0, drawn from
    /// the same `q`). Decided from the root's plan alone, so every rank agrees.
    pub fn wants_candidate_read(&self) -> bool {
        self.sampling == SamplingMode::Leviathan
            && (self.source == ProposalSource::Native
                || (self.source == ProposalSource::Copy
                    && self.copy_confirm
                    && self.native_depth > 0))
    }

    /// Rows this lane's verify block carries at most (exact once drafting
    /// ends).
    pub fn max_rows(&self) -> usize {
        match &self.kind {
            LaneKind::Forced(t) => t.len(),
            LaneKind::Decode => 1 + self.max_depth,
        }
    }
}

/// The root's immutable plan of one step (`plan_window` output).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowStart {
    pub key: MeshStepKey,
    pub lanes: Vec<LanePlan>,
    pub budgets: WindowBudgets,
    pub stage: StagePolicy,
    pub digest: u64,
}

fn lane_plan_digest(d: &mut Digest, l: &LanePlan) {
    d.lane_key(&l.key).usize(l.position).u32(l.seed);
    match l.route {
        LaneRoute::Ar => d.usize(0),
        LaneRoute::ArSynced => d.usize(1),
        LaneRoute::ArRetired => d.usize(2),
        LaneRoute::Batched { k_max } => d.usize(3).usize(k_max),
    };
    d.usize(l.source as usize)
        .usize(l.max_depth)
        .slice(&l.copy_drafts)
        .bool(l.copy_confirm)
        .usize(l.native_depth)
        .usize(l.sampling as usize)
        .usize(l.remaining)
        .usize(l.budget);
    match &l.catch_up {
        None => d.usize(0),
        Some(c) => d.usize(1).usize(c.from).slice(&c.tokens),
    };
    match l.head {
        HeadState::Aligned => d.usize(0),
        HeadState::Lag { from } => d.usize(1).usize(from),
        HeadState::Free => d.usize(2),
    };
    match &l.kind {
        LaneKind::Decode => d.usize(0),
        LaneKind::Forced(t) => d.usize(1).slice(t),
    };
    d.u64(l.eos.map_or(u64::MAX, u64::from));
    // Replicated lanes (today's plans) add nothing: the digest of a plan
    // without owners is unchanged.
    if let Some(r) = l.head_rank {
        d.usize(1).usize(r);
    }
}

fn start_digest(key: &MeshStepKey, lanes: &[LanePlan], b: &WindowBudgets, s: &StagePolicy) -> u64 {
    let mut d = Digest::new();
    d.u64(key.topology_generation)
        .u64(key.step_seq)
        .u64(key.policy_digest)
        .usize(b.max_lanes)
        .usize(b.verify_rows_per_lane)
        .usize(b.max_rows)
        .usize(b.head_lag_rows)
        .usize(s.moe_layers);
    all_rows_rule_digest(&mut d, &s.all_rows);
    for l in lanes {
        lane_plan_digest(&mut d, l);
    }
    d.finish()
}

/// A rank's answer to `begin_window`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RankReady {
    pub key: MeshStepKey,
    pub rank: usize,
    /// The digest of the plan the rank validated.
    pub start_digest: u64,
    pub status: ReadyStatus,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReadyStatus {
    /// Capacity mapped; tickets reserved where owned.
    Ready {
        tickets: Vec<LaneTickets>,
    },
    Rejected {
        reason: String,
    },
}

/// Opaque rank-local ticket identities reserved at `begin_window`. A
/// prepared receipt must echo them lane by lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TicketId(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaneTickets {
    pub key: LaneWindowKey,
    pub target: Option<TicketId>,
    pub head: Option<TicketId>,
}

// ---------------------------------------------------------------------------
// Draft rounds
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftOpKind {
    /// Head Draft: runs the head FFN/expert gather and predicts.
    Draft,
}

/// One ordered head call. A replicated lane's op is executed by every EP
/// head rank; an owned lane's op (`LanePlan::head_rank`) only by its owner;
/// a PP output band alone executes all.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftOp {
    pub key: LaneWindowKey,
    pub position: usize,
    pub input: u32,
    pub kind: DraftOpKind,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftRound {
    pub key: MeshStepKey,
    pub round: u32,
    pub ops: Vec<DraftOp>,
    /// Round 0 only: the owed head rows each lagging lane's head owners
    /// append first (the plan's [`CatchUp`]s, in plan lane order), before any
    /// op of the round and before the lane's head ticket is taken.
    pub catch_up: Vec<(LaneWindowKey, CatchUp)>,
    /// The MQ2 draft head's ranked rows are split between the two EP ranks for every draft of
    /// this round (`HIPFIRE_QWEN4_EP_DRAFT_VOCAB_SHARD`): each rank projects and reduces its half
    /// of the partial blocks, the halves are exchanged and the unchanged exact re-score runs on
    /// both ranks. Decided by the root ([`draft_vocab_shard_decision`]) and refused by a rank
    /// that cannot run it ([`draft_vocab_shard_refusal`]).
    pub vocab_shard: bool,
}

/// Whether a head op runs on every head owner (the replicated EP head): only such a round can
/// split the draft head's rows between the ranks. An op of a lane one rank owns alone (X2's
/// `head_rank = Some(r)`) or of a lane outside `lanes` is not, and a round holding one never
/// shards.
fn draft_op_replicated(op: &DraftOp, lanes: &[LanePlan]) -> bool {
    lanes
        .iter()
        .find(|l| l.key == op.key)
        .is_some_and(|l| l.head_rank.is_none())
}

/// The root's vocabulary-shard decision for a head round: an EP mesh whose draft exchange
/// ([`MeshRoot::with_draft_vocab_shard_rows`], `armed_rows` rows of partial scratch) holds the
/// round's draft rows (one per op) and whose every op is replicated (`lanes`: the step's plan).
pub fn draft_vocab_shard_decision(
    kind: MeshKind,
    armed_rows: usize,
    ops: &[DraftOp],
    lanes: &[LanePlan],
) -> bool {
    kind == MeshKind::Ep
        && armed_rows > 0
        && !ops.is_empty()
        && ops.len() <= armed_rows
        && ops.iter().all(|op| draft_op_replicated(op, lanes))
}

/// Why a rank cannot run a head round that sets [`DraftRound::vocab_shard`] (`None`: it can, as
/// far as the round itself shows; the executor adds the exchange and the head).
pub fn draft_vocab_shard_refusal(
    kind: MeshKind,
    ops: &[DraftOp],
    lanes: &[LanePlan],
) -> Option<&'static str> {
    if kind != MeshKind::Ep {
        return Some("a vocabulary-sharded head round is an EP round");
    }
    if ops.is_empty() || !ops.iter().all(|op| draft_op_replicated(op, lanes)) {
        return Some("a vocabulary-sharded head round needs replicated draft ops");
    }
    None
}

/// What the sampler owner read for one op: the head's argmax and keep-going
/// hint, and (Leviathan lanes) the exact candidate logits `q` is built from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftProposal {
    pub key: LaneWindowKey,
    /// The head's argmax token. Greedy/naive lanes propose exactly this; a
    /// Leviathan lane's token is drawn by the root from `read`
    /// ([`AcceptRule::draft_token`]) and this value is only a hint.
    pub token: u32,
    /// The head's own hint that deeper drafting is worthwhile; the root
    /// combines it with depth/EOS and may still stop.
    pub keep_going: bool,
    /// The singleton rule: a token after the first whose prefix acceptance
    /// fell below the row worth was drafted (the head step ran and counts in
    /// the ledger) but is NOT kept; drafting ends. Never set on the first
    /// draft of a lane.
    pub drop_last: bool,
    /// The head's exact rescored candidate logits (or the full draft row),
    /// copied out before another lane's Draft overwrites the shared draft
    /// buffers. `Some` only for a Leviathan lane (S4); the root builds `q`
    /// from it under the lane's sampler. A dropped proposal still draws
    /// (the singleton draws before it prunes).
    pub read: Option<DraftRead>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RankDraftResult {
    pub key: MeshStepKey,
    pub round: u32,
    pub rank: usize,
    pub ops_executed: usize,
    /// Head gathers this rank crossed in the round (replicated ops only; an
    /// owned op runs lane-local with no crossing).
    pub head_gathers: usize,
    /// Owed head rows this rank appended (the round's catch-ups; no gather).
    pub catch_up_rows: usize,
    /// `Some` iff this rank answers at least one op of the round: exactly its
    /// answered ops in round order. An op is answered by its lane's owner, or
    /// (replicated lane) by the sampler owner.
    pub proposals: Option<Vec<DraftProposal>>,
}

// ---------------------------------------------------------------------------
// Verify
// ---------------------------------------------------------------------------

/// One lane's sealed verify block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifyLane {
    pub key: LaneWindowKey,
    pub position: usize,
    /// `[seed, drafts..]` (forced: `[seed, f1..f_{n-1}]`).
    pub rows: Vec<u32>,
    /// Arm the per-lane capture ring (a window with more than one row).
    pub capture: bool,
    /// The lane verifies in the wide pass (flag on and unseeded sampled, or the lab
    /// all-lanes override): its rows pack into wide groups (32 rows by default, see
    /// `HIPFIRE_QWEN4_EP_WIDE_VERIFY_ROWS`) with other wide lanes.
    pub wide: bool,
    /// Whether this request class is row-exact under `HIPFIRE_QWEN4_LANE_ROW_EXACT`.
    /// This class decision is independent of whether the lane uses wide verification.
    pub exact: bool,
}

/// The `serve.batch_exact` predicate of the Flash-Next lane load ack (HIPF-940): whether the
/// lanes keep `class` on the singleton's rows in `phase` at `rows` rows. A seeded sampled class
/// selected by `mode` uses singleton admission before lane admission; this predicate reports that
/// class as exact in the load ack. Other selected classes run lane phases under exact scopes.
/// Outside a selected class, a lane prefill tile takes the product routes
/// (`Qwen4GpuForward::enter_tile_scopes`), a lane of 9..=64 prompt rows joins the small-lane wave
/// (`ep_wave::SMALL_LANE_MIN_ROWS`), an all-rows step of 9..=64 rows is not bitwise its <=8-row
/// rows, and a sampled lane draws on the device (`FeatureFlags::qwen4_lane_device_sample`).
pub fn lane_phase_row_exact(
    mode: hipfire_config::LaneRowExact,
    phase: hipfire_runtime::batch_exact::LanePhase,
    rows: usize,
    class: RequestClass,
) -> bool {
    use hipfire_runtime::batch_exact::LanePhase;
    use rdna_compute::prefill_invariant::{FEW_ROW_ROUTE_ROWS, WIDE_VERIFY_MAX_ROWS};
    class_row_exact(mode, class)
        || match phase {
            LanePhase::PrefillTile => false,
            LanePhase::JointWave => {
                !(FEW_ROW_ROUTE_ROWS + 1..=WIDE_VERIFY_MAX_ROWS).contains(&rows)
            }
            LanePhase::Decode | LanePhase::Verify => {
                class == RequestClass::Greedy && rows <= FEW_ROW_ROUTE_ROWS
            }
        }
}

/// One packed once-over-all-rows group: consecutive whole lanes, at most
/// [`LANE_MAX_ROWS`] rows (row-exact class) or at most the wide cap (wide class).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowGroup {
    pub first_lane: usize,
    pub lanes: usize,
    pub rows: usize,
    /// A wide-class group (up to [`crate::gpu_forward::qwen4_ep_wide_group_cap`] rows:
    /// 32 by default); the row-exact groups hold at most [`LANE_MAX_ROWS`].
    pub wide: bool,
}

/// The expected per-rank operation ledger of a verify (counts only; no
/// timing).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OpLedger {
    /// Row groups, summed over microbatches.
    pub row_groups: usize,
    /// EP target row-gather exchanges (`layers × groups`, or per lane when
    /// the stage policy is per-lane MoE); zero on PP.
    pub target_exchanges: usize,
    /// PP pipeline microbatches (0 on EP).
    pub microbatches: usize,
    /// Head Draft invocations over the step's draft rounds (the step total).
    pub head_draft_calls: usize,
    /// Per rank id: the head Draft invocations that rank executes. Empty when
    /// no lane of the window is owned (every head rank then executes the
    /// whole `head_draft_calls`, as before the draft split).
    pub head_draft_calls_by_rank: Vec<usize>,
    /// Of `row_groups`, the wide-class groups (the ledger's greedy/seeded vs
    /// unseeded-sampled split; `row_groups - wide_groups` are row-exact).
    pub wide_groups: usize,
}

/// What the root lends the sampler owner to draw one sampled lane's verify
/// rows on its device (exact gfx1201): the lane's sampler
/// policy, the staged RNG state, the penalty-window source (the committed
/// tokens before row 0), each draft's distribution `q` as the root drew it and
/// the EOS rule. Only the sampler owner reads it; followers ignore it.
/// Equality compares the policy's `Debug` text (exact for the f32 fields), as
/// [`SamplerConfig`] is not `Eq`, and the `q` probabilities bitwise.
#[derive(Clone, Debug)]
pub struct DeviceSampleSpec {
    pub cfg: SamplerConfig,
    /// The lane's xorshift32 verify stream going into the window.
    pub rng_state: u32,
    /// Committed tokens before row 0 (the seed included); the sampler windows
    /// it with `cfg.repeat_window` exactly as the serial sampler does.
    pub history: Vec<u32>,
    /// Per draft, `(token, prob)` of the distribution it was drawn from; an
    /// empty entry is the point mass on the draft (a copy proposal).
    pub q: Vec<Vec<(u32, f32)>>,
    pub eos: Option<u32>,
}

impl PartialEq for DeviceSampleSpec {
    fn eq(&self, other: &Self) -> bool {
        self.rng_state == other.rng_state
            && self.eos == other.eos
            && self.history == other.history
            && self.q.len() == other.q.len()
            && self.q.iter().zip(&other.q).all(|(a, b)| {
                a.len() == b.len()
                    && a.iter()
                        .zip(b)
                        .all(|(x, y)| x.0 == y.0 && x.1.to_bits() == y.1.to_bits())
            })
            && format!("{:?}", self.cfg) == format!("{:?}", other.cfg)
    }
}

impl Eq for DeviceSampleSpec {}

/// The sampler owner's device draw of one lane window: the emitted tokens (the
/// accepted drafts then the draw that ended the window), the accepted-draft
/// count and the lane's advanced RNG state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DevicePick {
    pub tokens: Vec<u32>,
    pub accepted: usize,
    pub advanced_rng: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifyPlan {
    pub key: MeshStepKey,
    pub lanes: Vec<VerifyLane>,
    /// Row groups, packed per microbatch.
    pub groups: Vec<RowGroup>,
    /// Lanes per PP microbatch boundary (`[lanes]` for EP / unsplit).
    pub microbatches: Vec<usize>,
    pub ledger: OpLedger,
    /// Per lane (plan order): the device draw the sampler owner makes for the
    /// lane's rows (`None`: the lane is greedy or drawn on the host).
    pub samples: Vec<Option<DeviceSampleSpec>>,
    /// The target LM head and the sampled lanes' device draws are vocabulary-sharded across the
    /// two EP ranks (exact gfx1201 pair): each rank projects and scans its half of the
    /// head, and the sampler owner merges the halves into exactly the unsharded picks and draws
    /// (`argmax_f32_pair_merge`, `lane_leviathan_verify` select / merged modes). Decided by the
    /// root ([`vocab_shard_decision`]), part of the digest, refused by a rank that cannot run it
    /// ([`vocab_shard_refusal`]). A non-sampler rank's own picks are then shard-local.
    pub vocab_shard: bool,
    pub digest: u64,
}

impl VerifyPlan {
    pub fn total_rows(&self) -> usize {
        self.lanes.iter().map(|l| l.rows.len()).sum()
    }
}

/// Mixed into the plan digest of a vocabulary-sharded verify only.
const VOCAB_SHARD_DIGEST_TAG: u64 = 0x5648_4f43_5348_4152;

/// Whether a lane's verify draw is a device draw: a sampled decode lane (never a forced or a
/// greedy one; the rule [`MeshRoot::seal_verify_with`] asks [`AcceptRule::device_sample`] by).
fn lane_needs_device_sample(lane: &LanePlan) -> bool {
    !matches!(lane.kind, LaneKind::Forced(_)) && lane.sampling != SamplingMode::Greedy
}

/// The root's vocabulary-shard decision for a sealed verify: an EP mesh whose exchange (armed
/// through [`MeshRoot::with_vocab_shard_rows`], `exchange_rows` rows capacity) holds the step's
/// `total_rows`, and every sampled lane has a device sample (a lane the root draws on the host
/// needs full logits rows).
pub fn vocab_shard_decision(
    kind: MeshKind,
    exchange_rows: usize,
    total_rows: usize,
    sampled_without_spec: bool,
) -> bool {
    kind == MeshKind::Ep
        && exchange_rows > 0
        && total_rows > 0
        && total_rows <= exchange_rows
        && !sampled_without_spec
}

/// Why a rank cannot run a plan that sets [`VerifyPlan::vocab_shard`] (`None`: it can, as far as
/// the plan itself shows; the executor adds the exchange and the device).
pub fn vocab_shard_refusal(
    kind: MeshKind,
    lanes: &[LanePlan],
    samples: &[Option<DeviceSampleSpec>],
) -> Option<&'static str> {
    if kind != MeshKind::Ep {
        return Some("a vocabulary-sharded verify is an EP step");
    }
    if samples.len() != lanes.len() {
        return Some("a vocabulary-sharded verify names a device-sample entry per lane");
    }
    if lanes
        .iter()
        .zip(samples)
        .any(|(l, spec)| spec.is_none() && lane_needs_device_sample(l))
    {
        return Some("a vocabulary-sharded verify needs a device sample for every sampled lane");
    }
    None
}

/// Consecutive whole lanes packed into groups of at most `max_rows` rows
/// (a wider lane is its own group) — the same rule as
/// `gpu_forward_lanes::group_segments`.
pub fn pack_row_groups(rows: &[usize], max_rows: usize) -> Vec<RowGroup> {
    let mut groups: Vec<RowGroup> = Vec::new();
    for (lane, &r) in rows.iter().enumerate() {
        match groups.last_mut() {
            Some(g) if g.rows + r <= max_rows => {
                g.rows += r;
                g.lanes += 1;
            }
            _ => groups.push(RowGroup {
                first_lane: lane,
                lanes: 1,
                rows: r,
                wide: false,
            }),
        }
    }
    groups
}

/// [`pack_row_groups`] over lanes of two classes: consecutive whole lanes of the SAME
/// class pack together, row-exact lanes up to [`LANE_MAX_ROWS`] rows and wide lanes up
/// to [`crate::gpu_forward::qwen4_ep_wide_group_cap`] (32 by default;
/// `HIPFIRE_QWEN4_EP_WIDE_VERIFY_ROWS` widens it to at most the tightest stage limit,
/// [`crate::gpu_forward::ep_wide_stage_limits`]; a lane wider than its cap is its own
/// group). Classes never share a group, so a mixed step runs its greedy / seeded /
/// forced lanes row-exact and its unseeded sampled lanes wide, in lane order: only
/// CONSECUTIVE same-class lanes merge (`W W E W` is three groups: the lane order is the
/// row order of every per-lane output, so lanes are never reordered). An AR (1-row) lane
/// packs by its own class like any other: an unseeded sampled AR lane joins the wide
/// group, a greedy AR lane the row-exact one. With no wide lane this is exactly
/// [`pack_row_groups`] at [`LANE_MAX_ROWS`]. This is the single packing rule: the root's
/// `seal_verify`, every rank's lane forward (`classed_segments`) and the rank counts
/// (`row_group_count`) all call it, so the sealed ledger and the executed groups agree
/// (every rank must run with the same `HIPFIRE_QWEN4_EP_WIDE_VERIFY_ROWS`).
pub fn pack_classed_row_groups(rows: &[usize], wide: &[bool]) -> Vec<RowGroup> {
    pack_classed_row_groups_with_cap(rows, wide, crate::gpu_forward::qwen4_ep_wide_group_cap())
}

/// [`pack_classed_row_groups`] with an explicit wide-class cap `wide_cap` (rows).
pub fn pack_classed_row_groups_with_cap(
    rows: &[usize],
    wide: &[bool],
    wide_cap: usize,
) -> Vec<RowGroup> {
    debug_assert_eq!(rows.len(), wide.len());
    let mut groups: Vec<RowGroup> = Vec::new();
    for (lane, (&r, &w)) in rows.iter().zip(wide).enumerate() {
        let cap = if w { wide_cap } else { LANE_MAX_ROWS };
        match groups.last_mut() {
            Some(g) if g.wide == w && g.rows + r <= cap => {
                g.rows += r;
                g.lanes += 1;
            }
            _ => groups.push(RowGroup {
                first_lane: lane,
                lanes: 1,
                rows: r,
                wide: w,
            }),
        }
    }
    groups
}

/// The sealed `target_exchanges` of an EP verify step packed into `groups`: the routed-MoE
/// gather calls per rank. Under `moe=once` (`stage.moe_once`) the MoE is one call per gathered
/// layer over every row when the shared rule ([`LaneAllRowsRule::moe_all_rows`], the executor's
/// own `moe_all` predicate) takes the step, else one per row group; per lane otherwise.
/// `groups` are [`pack_classed_row_groups`] of the lanes, exactly the groups the executor's
/// `classed_segments` packs; `any_wide_lane` is its `lanes.iter().any(|lane| lane.wide)`.
pub(crate) fn planned_ep_target_exchanges(
    stage: &StagePolicy,
    groups: &[RowGroup],
    lanes: usize,
    any_wide_lane: bool,
) -> usize {
    if !stage.moe_once {
        return stage.moe_layers * lanes;
    }
    let group_rows: Vec<usize> = groups.iter().map(|g| g.rows).collect();
    let calls_per_layer = if stage.all_rows.moe_all_rows(&group_rows, any_wide_lane) {
        1
    } else {
        groups.len()
    };
    stage.moe_layers * calls_per_layer
}

/// Fold every fact of the all-rows rule into a plan digest.
fn all_rows_rule_digest(d: &mut Digest, r: &LaneAllRowsRule) {
    d.bool(r.hc_flag)
        .bool(r.stages_flag)
        .bool(r.exact_flag)
        .bool(r.moe_flag)
        .bool(r.gdn_qkv_bf16)
        .usize(r.wide_verify_rows)
        .bool(r.eager)
        .bool(r.cpu_splice)
        .usize(r.bf16_min_rows)
        .usize(r.gather_cap.map_or(0, |cap| cap + 1))
        .bool(r.trunk_ar_write)
        .usize(r.band_moe_calls);
    for stage in StageName::ALL {
        d.usize(r.policy.share(stage) as usize);
    }
}

/// The sampler owner's target output for the sealed rows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SamplerOutput {
    /// Per lane (plan order): the target's pick at every row.
    pub picks: Vec<(LaneWindowKey, Vec<u32>)>,
    /// Lazy access to the sampler owner's resident verify logits, for the
    /// root's sampled acceptance (S4). `None` on greedy-only steps and when
    /// every sampled lane was drawn on device.
    pub rows: Option<RowHandle>,
    /// Per lane (plan order): the device draw of a lane whose
    /// [`VerifyPlan::samples`] entry was set (the root decides from it, no
    /// row read); `None` elsewhere.
    pub device: Vec<Option<DevicePick>>,
}

impl SamplerOutput {
    /// Greedy picks only (no distribution rows, no device draws).
    pub fn picks_only(picks: Vec<(LaneWindowKey, Vec<u32>)>) -> Self {
        let device = vec![None; picks.len()];
        Self {
            picks,
            rows: None,
            device,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RankVerifyResult {
    pub key: MeshStepKey,
    pub rank: usize,
    pub plan_digest: u64,
    /// Transient target end position per lane (`position + rows`).
    pub lane_ends: Vec<(LaneWindowKey, usize)>,
    pub ledger: OpLedger,
    /// `Some` only from the sampler owner.
    pub sampler: Option<SamplerOutput>,
}

// ---------------------------------------------------------------------------
// Decision
// ---------------------------------------------------------------------------

/// Proposal accounting of a window (source-attributed).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceAccounting {
    pub source: ProposalSource,
    pub offered: usize,
    pub accepted: usize,
    /// The first-candidate confirmation's outcome (the final `source` is
    /// `Native`/`None` after a miss).
    pub confirm: ConfirmOutcome,
}

/// The root's decision for one lane.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaneDecision {
    pub key: LaneWindowKey,
    /// Accepted drafts then the bonus/correction (forced: the forced
    /// tokens). Never includes the seed.
    pub emitted: Vec<u32>,
    pub accepted: usize,
    pub hit_eos: bool,
    pub forced: bool,
    /// Rows of the verify block the target keeps:
    /// `1 + target_commit_accept_len`.
    pub consumed_rows: usize,
    /// The next pending seed: the last emitted token (not yet consumed).
    pub next_seed: u32,
    /// EOS or length termination; `next_seed` must not be consumed.
    pub terminal: bool,
    /// `position + consumed_rows`.
    pub target_end: usize,
    /// The row whose target hidden is the new pending hidden.
    pub pending_hidden_row: usize,
    pub head_end: HeadEnd,
    /// The teacher-forced head rows of `prepare_commit` (the lag the head
    /// owners flush ahead of the retained rows, and the retained rows).
    pub head_append: HeadAppend,
    pub source: SourceAccounting,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CommitDecision {
    pub key: MeshStepKey,
    pub lanes: Vec<LaneDecision>,
    pub digest: u64,
}

fn decision_digest(key: &MeshStepKey, lanes: &[LaneDecision]) -> u64 {
    let mut d = Digest::new();
    d.u64(key.topology_generation).u64(key.step_seq);
    for l in lanes {
        d.lane_key(&l.key)
            .slice(&l.emitted)
            .usize(l.accepted)
            .bool(l.hit_eos)
            .bool(l.forced)
            .usize(l.consumed_rows)
            .u32(l.next_seed)
            .bool(l.terminal)
            .usize(l.target_end)
            .usize(l.pending_hidden_row)
            .usize(l.head_append.owed)
            .usize(l.head_append.retained)
            .usize(l.source.source as usize)
            .usize(l.source.confirm as usize);
        match l.head_end {
            HeadEnd::Aligned { end } => d.usize(0).usize(end),
            HeadEnd::Lag { from, to } => d.usize(1).usize(from).usize(to),
            HeadEnd::Free => d.usize(2),
        };
    }
    d.finish()
}

/// The root-only acceptance rule (greedy, naive sampled, Leviathan). It
/// receives the lane's *staged* RNG; nothing else may draw.
pub trait AcceptRule {
    /// `drafts` are the verified proposals; `picks` the target's pick per
    /// verify row (`drafts.len() + 1` long). Returns the committed tail:
    /// accepted drafts then the bonus, unless an accepted draft was EOS.
    /// `Err` (a row could not be read, a distribution is missing) aborts the
    /// step; the staged RNG is then discarded.
    fn accept(
        &mut self,
        lane: &LanePlan,
        drafts: &[u32],
        picks: &[u32],
        rng: &mut LaneRng,
    ) -> Result<GreedyAccept, String>;

    /// The token of native proposal `index` of `lane` (`prior_drafts` are
    /// the `index` tokens already kept). Called by the root for every head
    /// proposal with the lane's staged RNG. The default keeps the head's
    /// argmax; a Leviathan rule draws from `q` here.
    fn draft_token(
        &mut self,
        _lane: &LanePlan,
        _index: usize,
        _prior_drafts: &[u32],
        proposal: &DraftProposal,
        _rng: &mut LaneRng,
    ) -> Result<u32, String> {
        Ok(proposal.token)
    }

    /// The sampler owner's verify output, before any `accept` of the step.
    fn observe_verify(&mut self, _out: &SamplerOutput) {}

    /// The sampler owner's device draw of `lane`'s sealed verify rows, if this
    /// rule wants one (`drafts` are the rows after the seed; `rng` the lane's
    /// *staged* RNG, lent to the sampler owner for this verify). `Some` makes
    /// the root decide the lane from the returned [`DevicePick`] instead of
    /// [`Self::accept`]. Never called for greedy-mode or forced lanes.
    fn device_sample(
        &mut self,
        _lane: &LanePlan,
        _drafts: &[u32],
        _rng: &LaneRng,
    ) -> Result<Option<DeviceSampleSpec>, String> {
        Ok(None)
    }

    /// The step published: fold its emitted tokens into rule-side history.
    fn on_publish(&mut self, _out: &StepOutput) {}
}

/// The shared greedy accept-prefix rule; never draws.
pub struct GreedyRule;

impl AcceptRule for GreedyRule {
    fn accept(
        &mut self,
        lane: &LanePlan,
        drafts: &[u32],
        picks: &[u32],
        _rng: &mut LaneRng,
    ) -> Result<GreedyAccept, String> {
        Ok(accept_greedy_prefix(drafts, picks, lane.eos))
    }
}

/// The root's decision of one lane window from the sampler owner's device draw
/// ([`DevicePick`], `hipfire_runtime::lane_draw`): accepted drafts, then the
/// token that ended the window (a rejected draft's residual replacement, which
/// never equals that draft, or the bonus), or an accepted EOS draft last;
/// validated against the root's own drafts instead of trusted. The count of
/// accepted drafts includes an accepted EOS draft (a draw reporting it either
/// way is taken), `hit_eos` is `eos == last token`, and the lane's staged verify
/// RNG becomes the device's advanced state.
pub(crate) fn device_accept(
    pick: &DevicePick,
    drafts: &[u32],
    eos: Option<u32>,
    rng: &mut LaneRng,
) -> Result<GreedyAccept, String> {
    let n = pick.tokens.len();
    if n == 0 || n > drafts.len() + 1 {
        return Err(format!(
            "device draw returned {n} tokens for a {}-draft window",
            drafts.len()
        ));
    }
    if pick.advanced_rng == 0 {
        return Err("device draw returned the stuck RNG state 0".to_string());
    }
    let last = n - 1;
    for j in 0..last {
        if pick.tokens[j] != drafts[j] || eos == Some(pick.tokens[j]) {
            return Err(format!(
                "device draw continued past row {j}, which ends the window"
            ));
        }
    }
    let tail_matches = last < drafts.len() && pick.tokens[last] == drafts[last];
    let tail_eos = eos == Some(pick.tokens[last]);
    if tail_matches && !tail_eos {
        return Err(format!(
            "device draw ended on accepted draft {last} that is not EOS"
        ));
    }
    let accepted = last + usize::from(tail_matches);
    if pick.accepted != accepted && !(tail_matches && pick.accepted + 1 == accepted) {
        return Err(format!(
            "device draw reports {} accepted drafts for tokens {:?} over drafts {drafts:?}",
            pick.accepted, pick.tokens
        ));
    }
    rng.set_naive_state(pick.advanced_rng);
    Ok(GreedyAccept {
        committed: pick.tokens.clone(),
        accepted,
        hit_eos: tail_eos,
    })
}

/// A rank's proof it repaired/truncated its owned state to the decision.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreparedLane {
    pub key: LaneWindowKey,
    /// `Some` on target owners.
    pub target_end: Option<usize>,
    /// `Some` on head owners.
    pub head_end: Option<HeadEnd>,
    /// `Some` on head owners with a head ticket: the teacher-forced rows the
    /// rank appended (must equal the decision's schedule).
    pub head_append: Option<HeadAppend>,
    pub tickets: LaneTickets,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreparedReceipt {
    pub key: MeshStepKey,
    pub rank: usize,
    pub decision_digest: u64,
    pub lanes: Vec<PreparedLane>,
    /// Head append rows run during repair (teacher-forced; no FFN gather).
    pub head_append_rows: usize,
}

/// A lane's published result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaneOutput {
    pub key: LaneWindowKey,
    /// Tokens to stream (empty for a cancelled lane).
    pub emitted: Vec<u32>,
    pub forced: bool,
    pub terminal: bool,
    pub cancelled: bool,
    pub consumed_rows: usize,
    pub next_seed: u32,
    pub source: SourceAccounting,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepOutput {
    pub key: MeshStepKey,
    pub lanes: Vec<LaneOutput>,
}

// ---------------------------------------------------------------------------
// Evidence
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TimedPhase {
    Draft,
    Verify,
    Prepare,
    /// Host coordination / transport wait, counted once (root).
    Coordination,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhaseTiming {
    pub phase: TimedPhase,
    pub us: f32,
    /// A synchronized (device-event) measurement; otherwise diagnostic.
    pub synchronized: bool,
}

/// One `(band, microbatch)` node of a PP wavefront, on the shared host
/// monotonic clock.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NodeSpan {
    pub band: usize,
    pub microbatch: usize,
    pub start_us: f64,
    pub end_us: f64,
}

/// Counts every rank must report (mandatory evidence).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OpCounts {
    pub target_exchanges: usize,
    pub gather_bytes: u64,
    pub head_draft_calls: usize,
    pub head_append_rows: usize,
    pub row_groups: usize,
    /// Of `row_groups`, the wide-class groups.
    pub wide_groups: usize,
    pub edge_count: usize,
    pub edge_bytes: u64,
    pub drafts_generated: usize,
    pub accepted: usize,
    pub consumed_rows: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RankCostEvidence {
    pub key: MeshStepKey,
    pub rank: usize,
    /// The last phase the rank completed successfully.
    pub completed: StepPhase,
    pub phases: Vec<PhaseTiming>,
    /// PP wavefront nodes of the verify (empty on EP).
    pub nodes: Vec<NodeSpan>,
    pub counts: OpCounts,
    /// A warm kernel bind or first-seen depth: stays unpriced.
    pub unpriced: bool,
}

/// Previous-window-start → next-plan interval measured by the controller:
/// the primary realized wall price.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ControllerInterval {
    pub wall_us: f64,
    /// A prefill tile ran in the interval (the wall is not a decode price).
    pub prefill_ran: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MergedCostEvidence {
    pub key: MeshStepKey,
    pub ranks: usize,
    pub counts: OpCounts,
    pub wall_us: f64,
    /// Diagnostic critical path of the device phases (EP: Σ phase
    /// max-over-ranks; PP: wavefront interval + non-pipeline phases).
    pub critical_path_us: f64,
    /// The slowest rank's `[draft, verify, prepare]` phase microseconds
    /// (diagnostic: the `QWEN4_LANE_COST_TRACE` step line).
    pub phase_us: [f64; 3],
    /// Every contributing phase timing was synchronized.
    pub synchronized: bool,
    /// Whether the controller wall may train the fit.
    pub priced: bool,
    /// Whether the floor may price this step's windows at the cost model's
    /// units. `false` (NaN units: probe budget spent unpriced) only when a
    /// rank did not complete or a warm bind ran; a prefill tile in the
    /// interval leaves it `true` while `priced` is `false`.
    pub units_valid: bool,
    pub unpriced_reason: Option<&'static str>,
}

/// What a published step promised; evidence is merged against it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvidenceExpectation {
    pub key: MeshStepKey,
    pub world: Vec<RankOwnership>,
    pub ledger: OpLedger,
    pub head_append_rows: usize,
    /// Per rank id: the head append rows that rank runs. Empty when no lane
    /// of the window is owned (head ranks then each run `head_append_rows`).
    pub head_append_rows_by_rank: Vec<usize>,
    pub drafts_generated: usize,
    pub accepted: usize,
    pub consumed_rows: usize,
    /// PP overlap (wavefront) vs the sequential kill-switch arm.
    pub overlap: bool,
    pub decode_lanes: usize,
}

/// Merge every rank's receipts with the controller interval.
///
/// Rejects stale keys, missing/duplicate/unknown ranks and incoherent
/// counts. A phase an incomplete rank never finished, a warm bind, a
/// prefill in the interval or an unusable wall only make the result
/// unpriced.
pub fn merge_evidence(
    expect: &EvidenceExpectation,
    receipts: &[RankCostEvidence],
    interval: ControllerInterval,
) -> Result<MergedCostEvidence, EvidenceError> {
    let mut by_rank: HashMap<usize, &RankCostEvidence> = HashMap::new();
    for r in receipts {
        if r.key != expect.key {
            return Err(EvidenceError::Stale(format!(
                "rank {} receipt is for step {} (gen {}), expected step {} (gen {})",
                r.rank,
                r.key.step_seq,
                r.key.topology_generation,
                expect.key.step_seq,
                expect.key.topology_generation
            )));
        }
        if !expect.world.iter().any(|w| w.rank == r.rank) {
            return Err(EvidenceError::Missing(format!(
                "receipt from unknown rank {}",
                r.rank
            )));
        }
        if by_rank.insert(r.rank, r).is_some() {
            return Err(EvidenceError::Incoherent(format!(
                "duplicate receipt from rank {}",
                r.rank
            )));
        }
    }
    for w in &expect.world {
        if !by_rank.contains_key(&w.rank) {
            return Err(EvidenceError::Missing(format!(
                "no receipt from rank {}",
                w.rank
            )));
        }
    }
    let kind = expect.world[0].kind;
    let bands = expect.world.len();
    let incoherent = |m: String| Err(EvidenceError::Incoherent(m));
    let mut edge = None::<(usize, u64)>;
    for w in &expect.world {
        let c = &by_rank[&w.rank].counts;
        let l = &expect.ledger;
        if c.row_groups != l.row_groups {
            return incoherent(format!(
                "rank {} row groups {} != expected {}",
                w.rank, c.row_groups, l.row_groups
            ));
        }
        if c.wide_groups != l.wide_groups {
            return incoherent(format!(
                "rank {} wide row groups {} != expected {}",
                w.rank, c.wide_groups, l.wide_groups
            ));
        }
        if c.target_exchanges != l.target_exchanges {
            return incoherent(format!(
                "rank {} target exchanges {} != expected {}",
                w.rank, c.target_exchanges, l.target_exchanges
            ));
        }
        let want_head = if w.head {
            rank_share(l.head_draft_calls, &l.head_draft_calls_by_rank, w.rank)
        } else {
            0
        };
        if c.head_draft_calls != want_head {
            return incoherent(format!(
                "rank {} head draft calls {} != expected {}",
                w.rank, c.head_draft_calls, want_head
            ));
        }
        let want_append = if w.head {
            rank_share(
                expect.head_append_rows,
                &expect.head_append_rows_by_rank,
                w.rank,
            )
        } else {
            0
        };
        if c.head_append_rows != want_append {
            return incoherent(format!(
                "rank {} head append rows {} != expected {}",
                w.rank, c.head_append_rows, want_append
            ));
        }
        if (c.drafts_generated, c.accepted, c.consumed_rows)
            != (
                expect.drafts_generated,
                expect.accepted,
                expect.consumed_rows,
            )
        {
            return incoherent(format!(
                "rank {} drafts/accepted/consumed {:?} != decision {:?}",
                w.rank,
                (c.drafts_generated, c.accepted, c.consumed_rows),
                (
                    expect.drafts_generated,
                    expect.accepted,
                    expect.consumed_rows
                )
            ));
        }
        match kind {
            MeshKind::Ep | MeshKind::Single => {
                if c.edge_count != 0 || c.edge_bytes != 0 {
                    return incoherent(format!("EP rank {} reports pipeline edges", w.rank));
                }
            }
            MeshKind::Pp => {
                if c.edge_count != l.microbatches * (bands - 1) {
                    return incoherent(format!(
                        "PP rank {} edge count {} != {} microbatches × {} boundaries",
                        w.rank,
                        c.edge_count,
                        l.microbatches,
                        bands - 1
                    ));
                }
                match edge {
                    None => edge = Some((c.edge_count, c.edge_bytes)),
                    Some(e) if e != (c.edge_count, c.edge_bytes) => {
                        return incoherent(format!("PP rank {} edge payload disagrees", w.rank))
                    }
                    _ => {}
                }
            }
        }
    }
    let counts = by_rank[&expect.world[0].rank].counts;
    let mut counts = OpCounts {
        // Head work is counted once at the head owners (they agree).
        head_draft_calls: expect.ledger.head_draft_calls,
        head_append_rows: expect.head_append_rows,
        ..counts
    };
    counts.gather_bytes = by_rank
        .values()
        .map(|r| r.counts.gather_bytes)
        .max()
        .unwrap_or(0);

    // Diagnostic critical path.
    let mut synchronized = true;
    let mut critical = 0.0f64;
    let mut phase_max: HashMap<TimedPhase, f64> = HashMap::new();
    let pipeline_nodes: Vec<&NodeSpan> = by_rank.values().flat_map(|r| r.nodes.iter()).collect();
    let use_nodes = kind == MeshKind::Pp && !pipeline_nodes.is_empty();
    for r in by_rank.values() {
        for p in &r.phases {
            if use_nodes && p.phase == TimedPhase::Verify {
                continue;
            }
            synchronized &= p.synchronized;
            let e = phase_max.entry(p.phase).or_insert(0.0);
            *e = e.max(f64::from(p.us));
        }
    }
    critical += phase_max.values().sum::<f64>();
    if use_nodes {
        let span = if expect.overlap {
            let lo = pipeline_nodes
                .iter()
                .map(|n| n.start_us)
                .fold(f64::INFINITY, f64::min);
            let hi = pipeline_nodes
                .iter()
                .map(|n| n.end_us)
                .fold(f64::NEG_INFINITY, f64::max);
            (hi - lo).max(0.0)
        } else {
            pipeline_nodes
                .iter()
                .map(|n| (n.end_us - n.start_us).max(0.0))
                .sum()
        };
        critical += span;
    }

    let mut reason = None;
    if by_rank.values().any(|r| r.completed < StepPhase::Prepared) {
        reason = Some("a rank did not complete the step");
    } else if by_rank.values().any(|r| r.unpriced) {
        reason = Some("warm bind or first-seen depth");
    } else if interval.prefill_ran {
        reason = Some("prefill ran in the interval");
    } else if !(interval.wall_us.is_finite() && interval.wall_us > 0.0) {
        reason = Some("unusable controller interval");
    }
    Ok(MergedCostEvidence {
        key: expect.key.clone(),
        ranks: bands,
        counts,
        wall_us: interval.wall_us,
        critical_path_us: critical,
        phase_us: [TimedPhase::Draft, TimedPhase::Verify, TimedPhase::Prepare]
            .map(|phase| phase_max.get(&phase).copied().unwrap_or(0.0)),
        synchronized,
        priced: reason.is_none(),
        // The floor's model units stay valid unless a rank is incomplete or
        // a warm bind polluted the step: a prefill tile or an unusable wall
        // only keeps the wall out of the fit (the singleton lane rule).
        units_valid: !matches!(
            reason,
            Some("a rank did not complete the step" | "warm bind or first-seen depth")
        ),
        unpriced_reason: reason,
    })
}

// ---------------------------------------------------------------------------
// Root
// ---------------------------------------------------------------------------

/// Epoch-scoped authoritative token history the copy chooser reads, as a
/// view of the request's copy context: `prompt ++ [admission seed] ++
/// retained output` (the singleton emitter's stream holds the first token
/// exactly once). Candidates and rejected tails never enter it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopyHistory<'a> {
    epoch: RequestEpoch,
    tokens: &'a [u32],
}

impl CopyHistory<'_> {
    pub fn epoch(&self) -> RequestEpoch {
        self.epoch
    }
    pub fn tokens(&self) -> &[u32] {
        self.tokens
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LaneStatus {
    Live,
    Terminal,
}

struct RootLane {
    epoch: RequestEpoch,
    lane_generation: u64,
    window_seq: u64,
    position: usize,
    seed: u32,
    eos: Option<u32>,
    rng: LaneRng,
    policy: Option<LaneSpecPolicy>,
    generated: Vec<u32>,
    /// The request's copy lane (`None`: copy not armed on this lane).
    copy: Option<CopyLane>,
    head: HeadState,
    /// The owed head rows while `head` is `Lag` (mirror of the singleton's
    /// `HeadLag`; the head owners hold the matching hidden rows).
    lag: HeadLag,
    status: LaneStatus,
    /// The rank that alone holds this lane's live head, `None` while
    /// replicated (every admission path). Set once by the draft-split
    /// promotion in `plan_window`; cleared only with the lane's release.
    head_rank: Option<usize>,
}

/// What a finished window leaves for the next step's price.
#[derive(Clone)]
struct PendingLaneObs {
    epoch: RequestEpoch,
    route: LaneRoute,
    /// The window's final source.
    source: ProposalSource,
    window: MtpWindow,
    budget: usize,
}

#[derive(Clone)]
struct PendingObservation {
    key: MeshStepKey,
    decode_lanes: usize,
    spill: usize,
    verified: usize,
    verify_windows: usize,
    lanes: Vec<PendingLaneObs>,
    expect: EvidenceExpectation,
}

#[derive(Clone)]
struct StagedLane {
    epoch: RequestEpoch,
    rng: LaneRng,
    policy: Option<LaneSpecPolicy>,
    window: Option<WindowUpdate>,
    /// The copy lane's mutable state, staged (`None`: copy not armed).
    copy: Option<CopyShadow>,
    /// This window's pool proposal and the chooser's decision.
    copy_prop: Option<CopyProposal>,
}

#[derive(Clone)]
struct WindowUpdate {
    emitted: Vec<u32>,
    position: usize,
    seed: u32,
    terminal: bool,
    head: HeadState,
    lag: HeadLag,
}

/// Mutable per-draft state of one lane inside a step.
#[derive(Clone)]
struct DraftLane {
    drafts: Vec<u32>,
    active: bool,
    /// The first-candidate confirmation's outcome (`None` until round 0
    /// answered it, or when the plan asks for none).
    confirm: Option<bool>,
}

struct StepState {
    start: WindowStart,
    phase: StepPhase,
    staged_cost: LaneCostModel,
    staged_depth_cost: LaneDepthCost,
    staged: Vec<StagedLane>,
    obs_applied: bool,
    obs_dropped: bool,
    tickets: HashMap<usize, Vec<LaneTickets>>,
    draft: Vec<DraftLane>,
    round: u32,
    head_calls: usize,
    /// Per rank id: head Draft ops the rank executes so far this step
    /// (grown on demand; empty until a round ran).
    head_calls_by_rank: Vec<usize>,
    verify: Option<VerifyPlan>,
    picks: Option<SamplerOutput>,
    decision: Option<CommitDecision>,
    cancelled: HashSet<RequestEpoch>,
    pending_obs: Option<PendingObservation>,
    /// The copy windows' warm-depth mask after this step's evidence.
    staged_copy_warm: u64,
}

/// Root counters (diagnostic).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RootCounters {
    pub steps_published: u64,
    pub observations_applied: u64,
    pub observations_dropped: u64,
}

/// The root coordinator: the only owner of policy, RNG, acceptance and
/// authoritative generated IDs.
pub struct MeshRoot {
    own: RankOwnership,
    world: Vec<RankOwnership>,
    cfg: RootConfig,
    lanes: HashMap<RequestEpoch, RootLane>,
    next_lane_generation: u64,
    step_seq: u64,
    cost: LaneCostModel,
    /// The store-pooled measured depth cost ([`LaneDepthCost`]) the gfx1201
    /// profile prices EP lane draft depths with; observed on every priced
    /// step beside `cost`.
    depth_cost: LaneDepthCost,
    /// Whether lane routes are priced by `depth_cost`
    /// ([`LaneCostProfile::measured_depth`], read once at [`Self::bind_cost_arch`]).
    measured_depth: bool,
    /// The lane cost profile of the loaded arch ([`Self::bind_cost_arch`]);
    /// every lane admitted afterwards carries it.
    profile: LaneCostProfile,
    profile_bound: bool,
    pending_obs: Option<PendingObservation>,
    step: Option<StepState>,
    phase: StepPhase,
    aborted: Option<AbortRecord>,
    counters: RootCounters,
    /// Single-card legacy: the driver owns request termination (see
    /// [`MeshRoot::set_driver_terminates`]).
    driver_terminates: bool,
    /// The root's copy lane (`None`: copy off on every lane).
    copy_pool: Option<CopyPool>,
    /// Steps with more lanes than this offer no copy windows (`usize::MAX`:
    /// every step may). Root-only and read at planning, so ranks agree.
    copy_max_lanes: usize,
    /// Bit `d`: this root already priced a copy takeover of `d` candidates
    /// (the first of a row count binds its specialised verify symbols and is
    /// observed unpriced, as the singleton's `ngram_warm_depths`).
    copy_warm: u64,
    /// X2: this root may give a window's head lanes owners
    /// ([`MeshRoot::set_draft_split`]); off = every lane stays replicated.
    draft_split: bool,
    /// Rows of the EP vocab-shard exchange ([`Self::with_vocab_shard_rows`]); `0`: never shard.
    vocab_shard_rows: usize,
    /// Draft rows per round the EP draft-shard partial scratch holds
    /// ([`Self::with_draft_vocab_shard_rows`]); `0`: never shard.
    draft_vocab_shard_rows: usize,
    /// Greedy lanes are row-exact whatever `serve.batch_exact` says
    /// ([`Self::pin_greedy_exact`]).
    greedy_exact_pinned: bool,
    /// The next planned step runs AR windows only ([`Self::set_ar_step`]).
    ar_step: bool,
}

impl MeshRoot {
    /// A root for the mesh `world`; `own` must be the world's root rank.
    /// A follower (or a PP non-output band) cannot construct one.
    pub fn new(
        own: RankOwnership,
        world: &[RankOwnership],
        cfg: RootConfig,
    ) -> Result<Self, ProtocolError> {
        let root = validate_world(world)?;
        if !own.root || own != root {
            return Err(ProtocolError::Config(format!(
                "rank {} is not the root: only the root chooses, draws and accepts",
                own.rank
            )));
        }
        Ok(Self {
            own,
            world: world.to_vec(),
            cfg,
            lanes: HashMap::new(),
            next_lane_generation: 1,
            step_seq: 0,
            cost: LaneCostModel::new(),
            depth_cost: LaneDepthCost::new(),
            measured_depth: false,
            profile: LaneCostProfile::LEGACY,
            profile_bound: false,
            pending_obs: None,
            step: None,
            phase: StepPhase::Idle,
            aborted: None,
            counters: RootCounters::default(),
            driver_terminates: false,
            copy_pool: None,
            copy_max_lanes: usize::MAX,
            copy_warm: 0,
            draft_split: false,
            vocab_shard_rows: 0,
            draft_vocab_shard_rows: 0,
            greedy_exact_pinned: false,
            ar_step: false,
        })
    }

    /// Seal every greedy lane in the row-exact class whatever `serve.batch_exact` says: the
    /// store of a load whose lanes always take the exact prompt recipe
    /// ([`crate::state::lanes_prompt_exact`]).
    pub(crate) fn pin_greedy_exact(&mut self) {
        self.greedy_exact_pinned = true;
    }

    /// Plan the next steps as AR-only steps (`true`) or by each lane's policy (`false`): the
    /// single-card step switch ([`crate::lane_switch::single_card_native`]). An AR-only step
    /// routes every policy lane `ArRetired` where the store holds owed head rows, so its head
    /// lags (no per-token head work) and catches up before the lane next drafts; the lane's
    /// policy is neither consulted nor observed, so it is not retired. Without owed-row storage
    /// the lane keeps its policy's route (a zero-draft budget routes `ArSynced`).
    pub(crate) fn set_ar_step(&mut self, on: bool) {
        self.ar_step = on;
    }

    /// The name of the lane cost profile lanes are admitted under.
    pub(crate) fn cost_profile_name(&self) -> &'static str {
        self.profile.name()
    }

    /// Bind the lane cost profile of `arch` (a `Gpu::arch` string) the first
    /// time it is called, before the first lane is admitted: lanes admitted
    /// from then on price their windows under it
    /// ([`LaneCostProfile::for_arch`]); a root never bound, or bound to an
    /// arch without a measured profile, keeps the gfx1151-prior pooled floor.
    /// Later calls change nothing (lanes already admitted keep their own).
    pub fn bind_cost_arch(&mut self, arch: &str) {
        if self.profile_bound {
            return;
        }
        self.profile_bound = true;
        self.profile = LaneCostProfile::for_arch(arch);
        self.measured_depth = self.profile.measured_depth();
        if self.step_seq == 0 && self.lanes.is_empty() {
            self.cost = LaneCostModel::with_prior(self.profile.prior_us());
            self.depth_cost = LaneDepthCost::new();
        }
    }

    /// Tell the root whether its store's lane step runs a step of more than one
    /// [`LANE_MAX_ROWS`](crate::gpu_forward_lanes::LANE_MAX_ROWS)-row group as one all-rows
    /// pass (`one_pass`). One that does not spills such a step into a second group, which
    /// runs every once-over-all-rows stage again; the bound profile then caps the step's
    /// rows where it says so ([`LaneCostProfile::capped_for_spill`]). Call it after
    /// [`Self::bind_cost_arch`].
    pub fn bind_row_groups(&mut self, one_pass: bool) {
        if !one_pass {
            self.profile = self.profile.capped_for_spill();
        }
    }

    /// The step-row cap in force as `(rows, fewest lanes, most lanes)` of a capped step.
    pub fn row_cap(&self) -> Option<(usize, usize, usize)> {
        self.profile.row_cap()
    }

    /// Price every lane admitted from now on by the store's measured lane step cost
    /// (`table`, [`LaneCostProfile::with_step_cost`]): with the floor on, each lane runs the
    /// count-priced floor, whose routes depend on token counts only, never on step walls.
    pub(crate) fn bind_lane_step_cost(&mut self, table: &'static LaneStepCost) {
        self.profile = self.profile.with_step_cost(table);
    }

    /// The name of the measured lane step cost lanes are priced by, if any.
    pub(crate) fn lane_step_cost_name(&self) -> Option<&'static str> {
        self.profile.step_cost().map(LaneStepCost::name)
    }

    /// Arm the root's vocabulary-sharded verify (exact gfx1201 pair): an EP step whose
    /// total rows fit the exchange's `rows` capacity and whose sampled lanes all carry a device
    /// sample seals [`VerifyPlan::vocab_shard`]. `0` rows never shards. The root
    /// decides, the plan carries it; a rank that cannot run it refuses the plan.
    pub fn with_vocab_shard_rows(mut self, rows: usize) -> Self {
        self.vocab_shard_rows = rows;
        self
    }

    /// Arm the root's vocabulary-sharded MQ2 draft head (`HIPFIRE_QWEN4_EP_DRAFT_VOCAB_SHARD`): an
    /// EP head round of at most `rows` ops, every op replicated, seals
    /// [`DraftRound::vocab_shard`]. `0` rows (the default) never shards.
    pub fn with_draft_vocab_shard_rows(mut self, rows: usize) -> Self {
        self.draft_vocab_shard_rows = rows;
        self
    }

    /// Give the root a copy lane: requests that arm it (`LaneAdmission.copy`)
    /// get a request-local [`MtpCopyContext`](hipfire_runtime::ngram_mod::MtpCopyContext)
    /// seeded from the full prompt, and the root proposes copy candidates for
    /// their windows. Without it copy is off on every lane (the default).
    /// Call before the first admission.
    pub fn with_copy_lane(mut self, config: NgramModConfig) -> Result<Self, ProtocolError> {
        if !self.lanes.is_empty() {
            return Err(ProtocolError::Config(
                "the copy lane must be configured before the first admission".to_string(),
            ));
        }
        self.copy_pool = Some(
            CopyPool::new(config)
                .map_err(|e| ProtocolError::Config(format!("copy lane config: {e}")))?,
        );
        Ok(self)
    }

    /// Offer copy windows only in steps of at most `lanes` lanes (the copy
    /// ring is a few lanes wide, and at higher occupancy a copy window costs
    /// more than it saves). Call before the first admission.
    pub fn with_copy_max_lanes(mut self, lanes: usize) -> Self {
        self.copy_max_lanes = lanes;
        self
    }

    /// The root rank's ownership (the only rank that chooses, draws, accepts).
    pub fn ownership(&self) -> RankOwnership {
        self.own
    }

    pub fn phase(&self) -> StepPhase {
        self.phase
    }

    pub fn world(&self) -> &[RankOwnership] {
        &self.world
    }

    pub fn counters(&self) -> RootCounters {
        self.counters
    }

    /// The abort record when the mesh is quarantined.
    pub fn quarantined(&self) -> Option<&AbortRecord> {
        self.aborted.as_ref()
    }

    /// The cost model's `(F, a, r, G)` fit, for tests and diagnostics.
    #[cfg(test)]
    pub(crate) fn cost_fit(&self) -> (f64, f64, f64, f64) {
        self.cost.fit()
    }

    /// A lane's own cost fit: steps it learned from and `(F, a, r, G)`
    /// (`None`: the lane prices from the pooled model).
    #[cfg(test)]
    pub(crate) fn test_lane_cost(
        &self,
        epoch: RequestEpoch,
    ) -> Option<(u64, (f64, f64, f64, f64))> {
        let cost = self.lanes.get(&epoch)?.policy.as_ref()?.own_cost()?;
        Some((cost.observed(), cost.fit()))
    }

    /// The measured depth cost's `(F, a, r, q)` fit, for tests.
    #[cfg(test)]
    pub(crate) fn depth_cost_fit(&self) -> (f64, f64, f64, f64) {
        self.depth_cost.fit()
    }

    /// Replace a lane's policy (tests: a promoted, floor-retired lane).
    #[cfg(test)]
    pub(crate) fn test_set_policy(&mut self, epoch: RequestEpoch, policy: LaneSpecPolicy) {
        self.lanes.get_mut(&epoch).expect("lane").policy = Some(policy);
    }

    fn check_live(&self) -> Result<(), ProtocolError> {
        match &self.aborted {
            Some(r) => Err(ProtocolError::Aborted(r.clone())),
            None => Ok(()),
        }
    }

    fn check_phase(&self, op: &'static str, want: StepPhase) -> Result<(), ProtocolError> {
        self.check_live()?;
        if self.phase != want {
            return Err(ProtocolError::Phase {
                op,
                actual: self.phase,
            });
        }
        Ok(())
    }

    fn fail(&mut self, rank: Option<usize>, reason: String) -> ProtocolError {
        let key = self.step.as_ref().map(|s| s.start.key.clone());
        let phase = self.phase;
        ProtocolError::Aborted(self.record_abort(key, phase, rank, reason))
    }

    fn record_abort(
        &mut self,
        key: Option<MeshStepKey>,
        phase: StepPhase,
        rank: Option<usize>,
        reason: String,
    ) -> AbortRecord {
        if let Some(r) = &self.aborted {
            return r.clone();
        }
        let record = AbortRecord {
            key,
            phase,
            rank,
            reason,
        };
        // Staged state is dropped: nothing of this step was published.
        self.step = None;
        self.pending_obs = None;
        self.phase = StepPhase::Aborted;
        self.aborted = Some(record.clone());
        record
    }

    /// `abort_step(key, phase, reason)`: idempotent terminal transition.
    /// The first record wins; later calls (any phase/reason) return it. A
    /// key that is neither the in-flight step's nor absent is stale and
    /// changes nothing.
    pub fn abort_step(
        &mut self,
        key: Option<&MeshStepKey>,
        phase: StepPhase,
        reason: &str,
    ) -> Result<AbortRecord, ProtocolError> {
        if let Some(r) = &self.aborted {
            return Ok(r.clone());
        }
        let in_flight = self.step.as_ref().map(|s| &s.start.key);
        if let (Some(k), Some(f)) = (key, in_flight) {
            if k != f {
                return Err(ProtocolError::StaleEvidence(format!(
                    "abort for step {} while step {} is in flight",
                    k.step_seq, f.step_seq
                )));
            }
        } else if key.is_some() && in_flight.is_none() {
            return Err(ProtocolError::StaleEvidence(
                "abort for a step that is not in flight".to_string(),
            ));
        }
        Ok(self.record_abort(key.cloned(), phase, None, reason.to_string()))
    }

    // ---- lifecycle ------------------------------------------------------

    /// Admit a request at Idle/Published. Returns what ranks mirror.
    pub fn admit_lane(&mut self, a: LaneAdmission) -> Result<LaneAdmit, ProtocolError> {
        self.admit_with(a, None)
    }

    fn admit_with(
        &mut self,
        a: LaneAdmission,
        policy_seed: Option<LaneSpecPolicy>,
    ) -> Result<LaneAdmit, ProtocolError> {
        self.check_live()?;
        if !matches!(self.phase, StepPhase::Idle | StepPhase::Published) {
            return Err(ProtocolError::Phase {
                op: "admit_lane",
                actual: self.phase,
            });
        }
        if !a.epoch.is_admitted() {
            return Err(ProtocolError::StaleEpoch(a.epoch));
        }
        if self.lanes.contains_key(&a.epoch) {
            return Err(ProtocolError::Config(format!(
                "epoch {:?} already admitted",
                a.epoch
            )));
        }
        // An older generation of the same tag is stale, never reused.
        if self
            .lanes
            .keys()
            .any(|e| e.request_tag == a.epoch.request_tag)
        {
            return Err(ProtocolError::Config(format!(
                "request {} still holds a live lane of another generation",
                a.epoch.request_tag
            )));
        }
        // Validate everything before any state changes.
        let armed = a.copy && a.spec_k.is_some() && self.copy_pool.is_some();
        let (head, lag) = if a.spec_k.is_none() {
            if !a.head_lag.is_empty() {
                return Err(ProtocolError::Config(
                    "a non-spec lane carries no owed head rows".to_string(),
                ));
            }
            (HeadState::Free, HeadLag::default())
        } else {
            match a.head {
                HeadState::Lag { from } => {
                    if from > a.position || a.head_lag.len() != a.position - from {
                        return Err(ProtocolError::Config(format!(
                            "inherited head lag from {from} needs {} owed tokens, got {}",
                            a.position.saturating_sub(from),
                            a.head_lag.len()
                        )));
                    }
                    if !armed {
                        // No copy future: the lane is truly head-free.
                        (HeadState::Free, HeadLag::default())
                    } else if from == a.position {
                        (HeadState::Aligned, HeadLag::default())
                    } else {
                        (
                            HeadState::Lag { from },
                            HeadLag {
                                start: from,
                                tokens: a.head_lag.clone(),
                            },
                        )
                    }
                }
                other => {
                    if !a.head_lag.is_empty() {
                        return Err(ProtocolError::Config(
                            "owed head tokens without a lagging head".to_string(),
                        ));
                    }
                    (other, HeadLag::default())
                }
            }
        };
        let copy = if armed {
            let pool = self.copy_pool.as_mut().expect("armed implies a pool");
            Some(
                pool.checkout(&a.prompt, a.seed)
                    .map_err(|e| ProtocolError::Config(format!("copy lane: {e}")))?,
            )
        } else {
            None
        };
        let generation = self.next_lane_generation;
        self.next_lane_generation += 1;
        let policy = policy_seed.or_else(|| {
            a.spec_k
                .map(|k| LaneSpecPolicy::with_profile(k, self.cfg.floor_enabled, &self.profile))
        });
        self.lanes.insert(
            a.epoch,
            RootLane {
                epoch: a.epoch,
                lane_generation: generation,
                window_seq: 0,
                position: a.position,
                seed: a.seed,
                eos: a.eos,
                rng: LaneRng::new(a.rng_seed),
                policy,
                generated: Vec::new(),
                copy,
                head,
                lag,
                status: LaneStatus::Live,
                head_rank: None,
            },
        );
        Ok(LaneAdmit {
            epoch: a.epoch,
            lane_generation: generation,
            position: a.position,
            spec: a.spec_k.is_some(),
        })
    }

    /// Remove a lane and return its copy context to the pool.
    fn drop_lane(&mut self, epoch: RequestEpoch) -> bool {
        match self.lanes.remove(&epoch) {
            Some(mut lane) => {
                if let (Some(copy), Some(pool)) = (lane.copy.take(), self.copy_pool.as_mut()) {
                    pool.recycle(copy);
                }
                true
            }
            None => false,
        }
    }

    /// Drop a lane (terminal, or cancelled while idle). Refused while a
    /// step is in flight over it.
    pub fn release_lane(&mut self, epoch: RequestEpoch) -> Result<(), ProtocolError> {
        self.check_live()?;
        if self.in_flight(epoch) {
            return Err(ProtocolError::Phase {
                op: "release_lane (in-flight step)",
                actual: self.phase,
            });
        }
        if self.drop_lane(epoch) {
            Ok(())
        } else {
            Err(ProtocolError::UnknownLane(epoch))
        }
    }

    fn in_flight(&self, epoch: RequestEpoch) -> bool {
        matches!(&self.step, Some(s) if s.start.lanes.iter().any(|l| l.key.request_epoch == epoch))
    }

    /// Cancel a request at the coordinated boundary. Between steps the lane
    /// is released at once; during a step it stays in the schedule (the
    /// ordered collectives are unchanged) and its output is withheld, its
    /// RNG/policy discarded, at publish. Immediate interruption is
    /// [`Self::abort_step`], not this.
    pub fn cancel_lane(&mut self, epoch: RequestEpoch) -> Result<CancelOutcome, ProtocolError> {
        self.check_live()?;
        if !self.lanes.contains_key(&epoch) {
            return Err(ProtocolError::UnknownLane(epoch));
        }
        if self.in_flight(epoch) {
            let phase = self.phase;
            if let Some(s) = self.step.as_mut() {
                s.cancelled.insert(epoch);
            }
            Ok(CancelOutcome::Deferred { phase })
        } else {
            self.drop_lane(epoch);
            Ok(CancelOutcome::Released)
        }
    }

    // ---- diagnostics ----------------------------------------------------

    /// The request's next RNG draw without advancing it (diagnostic).
    pub fn rng_probe(&self, epoch: RequestEpoch) -> Option<u64> {
        self.lanes.get(&epoch).map(|l| {
            let mut r = l.rng;
            r.next_u64()
        })
    }

    /// Both of the request's RNG streams as `(next Leviathan draw, naive
    /// xorshift32 state)`, without advancing them (diagnostic).
    pub fn rng_fingerprint(&self, epoch: RequestEpoch) -> Option<(u64, u32)> {
        self.lanes.get(&epoch).map(|l| l.rng.fingerprint())
    }

    pub fn generated(&self, epoch: RequestEpoch) -> Option<&[u32]> {
        self.lanes.get(&epoch).map(|l| l.generated.as_slice())
    }

    /// The request's copy history (`None`: copy not armed on the lane).
    pub fn copy_history(&self, epoch: RequestEpoch) -> Option<CopyHistory<'_>> {
        let lane = self.lanes.get(&epoch)?;
        lane.copy.as_ref().map(|c| CopyHistory {
            epoch,
            tokens: c.history(),
        })
    }

    /// The lane's committed copy shadow `(active, per-depth agreement,
    /// last first-candidate accepted)` (diagnostic).
    pub fn copy_shadow(&self, epoch: RequestEpoch) -> Option<(bool, Vec<(f32, f32)>, bool)> {
        let c = self.lanes.get(&epoch)?.copy.as_ref()?;
        Some((
            c.shadow.active,
            c.shadow.agreement.clone(),
            c.shadow.last_first_accepted,
        ))
    }

    /// The lane's head state and owed tokens (diagnostic): `Lag { from }`
    /// carries `position - from` owed tokens.
    pub fn head_state(&self, epoch: RequestEpoch) -> Option<(HeadState, &[u32])> {
        self.lanes
            .get(&epoch)
            .map(|l| (l.head, l.lag.tokens.as_slice()))
    }

    pub fn lane_position(&self, epoch: RequestEpoch) -> Option<(usize, u32)> {
        self.lanes.get(&epoch).map(|l| (l.position, l.seed))
    }

    pub fn lane_retired(&self, epoch: RequestEpoch) -> Option<bool> {
        self.lanes
            .get(&epoch)
            .map(|l| l.policy.as_ref().is_some_and(LaneSpecPolicy::retired))
    }

    /// The published step awaiting its price held a copy window: such a
    /// price settles through the next [`Self::plan_window`]'s prior evidence,
    /// never [`Self::settle_evidence`] (which refuses it).
    pub fn pending_prices_copy(&self) -> bool {
        self.pending_obs
            .as_ref()
            .is_some_and(|p| p.lanes.iter().any(|o| o.source == ProposalSource::Copy))
    }

    // ---- 1. plan_window -------------------------------------------------

    /// Root-only, pure host policy transition. `prior_evidence` is the
    /// merged evidence of the previous published step (or `None`: that
    /// step's price is dropped, spending probe budget unpriced). Stale
    /// evidence is refused and changes nothing. No GPU operation.
    pub fn plan_window(
        &mut self,
        prior_evidence: Option<&MergedCostEvidence>,
        requests: &[LaneRequest],
        budgets: &WindowBudgets,
    ) -> Result<WindowStart, ProtocolError> {
        self.plan_window_external(prior_evidence, requests, &[], budgets)
    }

    /// [`Self::plan_window`] with `external`: per request epoch, the point-mass
    /// drafts of an AR-store lane (greedy or unseeded naive-sampled, no policy,
    /// no forced rows), planned as one copy window whose proposals are exactly
    /// these; empty is one AR row. An epoch absent from `external` plans as
    /// usual. Over-long drafts are refused, never clamped.
    pub fn plan_window_external(
        &mut self,
        prior_evidence: Option<&MergedCostEvidence>,
        requests: &[LaneRequest],
        external: &[(RequestEpoch, Vec<u32>)],
        budgets: &WindowBudgets,
    ) -> Result<WindowStart, ProtocolError> {
        self.check_live()?;
        if !matches!(self.phase, StepPhase::Idle | StepPhase::Published) {
            return Err(ProtocolError::Phase {
                op: "plan_window",
                actual: self.phase,
            });
        }
        if budgets.verify_rows_per_lane == 0 || budgets.verify_rows_per_lane > LANE_MAX_ROWS {
            return Err(ProtocolError::Budget(format!(
                "verify_rows_per_lane {} outside 1..={LANE_MAX_ROWS} (row-exact width)",
                budgets.verify_rows_per_lane
            )));
        }
        if requests.is_empty() || requests.len() > budgets.max_lanes {
            return Err(ProtocolError::Budget(format!(
                "{} lanes outside 1..={}",
                requests.len(),
                budgets.max_lanes
            )));
        }
        // Evidence validity first: a stale object changes nothing.
        match (&self.pending_obs, prior_evidence) {
            (Some(p), Some(m)) if m.key != p.key => {
                return Err(ProtocolError::StaleEvidence(format!(
                    "evidence is for step {} (gen {}), pending is step {} (gen {})",
                    m.key.step_seq,
                    m.key.topology_generation,
                    p.key.step_seq,
                    p.key.topology_generation
                )))
            }
            (None, Some(m)) => {
                return Err(ProtocolError::StaleEvidence(format!(
                    "evidence for step {} but no step awaits a price",
                    m.key.step_seq
                )))
            }
            _ => {}
        }

        // Point-mass drafts of AR-store lanes, per epoch (see `plan_window_external`).
        let ext_of = |epoch: RequestEpoch| {
            external
                .iter()
                .find(|(e, _)| *e == epoch)
                .map(|(_, d)| d.as_slice())
        };

        // Resolve lanes in request order; duplicates and stale epochs fail.
        let mut seen = HashSet::new();
        for r in requests {
            if !seen.insert(r.epoch) {
                return Err(ProtocolError::Config(format!(
                    "epoch {:?} planned twice in one step",
                    r.epoch
                )));
            }
            let lane = match self.lanes.get(&r.epoch) {
                Some(l) => l,
                None if self
                    .lanes
                    .keys()
                    .any(|e| e.request_tag == r.epoch.request_tag) =>
                {
                    return Err(ProtocolError::StaleEpoch(r.epoch))
                }
                None => return Err(ProtocolError::UnknownLane(r.epoch)),
            };
            if lane.status != LaneStatus::Live {
                return Err(ProtocolError::LaneNotLive(r.epoch));
            }
            if r.remaining == 0 {
                return Err(ProtocolError::Budget(format!(
                    "{:?}: no tokens remaining",
                    r.epoch
                )));
            }
            if let Some(ext) = ext_of(r.epoch) {
                let sampling_ok = r.sampling == SamplingMode::Greedy
                    || (r.sampling == SamplingMode::NaiveSampled
                        && r.request_class == RequestClass::UnseededSampled);
                if lane.policy.is_some() || r.forced.is_some() || !sampling_ok {
                    return Err(ProtocolError::Config(format!(
                        "{:?}: external drafts need a greedy or unseeded naive-sampled lane with no policy and no forced rows",
                        r.epoch
                    )));
                }
                let room = (budgets.verify_rows_per_lane - 1)
                    .min(r.remaining.saturating_sub(1))
                    .min(r.context_left.saturating_sub(1));
                if ext.len() > room {
                    return Err(ProtocolError::Budget(format!(
                        "{:?}: {} external drafts exceed the window's {room}",
                        r.epoch,
                        ext.len()
                    )));
                }
            }
        }

        // Stage: evidence first, then routes (all on clones).
        let mut staged_cost = self.cost.clone();
        let mut staged_depth_cost = self.depth_cost.clone();
        let mut staged_warm = self.copy_warm;
        let mut staged: HashMap<RequestEpoch, StagedLane> = HashMap::new();
        for r in requests {
            let l = &self.lanes[&r.epoch];
            staged.insert(
                l.epoch,
                StagedLane {
                    epoch: l.epoch,
                    rng: l.rng,
                    policy: l.policy.clone(),
                    window: None,
                    // A crowded step runs no copy window: no shadow is staged
                    // (nothing to observe, nothing to publish).
                    copy: (requests.len() <= self.copy_max_lanes)
                        .then(|| l.copy.as_ref().map(|c| c.shadow.clone()))
                        .flatten(),
                    copy_prop: None,
                },
            );
        }
        let mut applied = false;
        let mut dropped = false;
        if let Some(p) = &self.pending_obs {
            match prior_evidence {
                Some(m) => {
                    applied = true;
                    apply_evidence(
                        &mut staged_cost,
                        &mut staged_depth_cost,
                        &mut staged,
                        &mut staged_warm,
                        p,
                        m,
                    );
                }
                None => dropped = true,
            }
        }

        // The window price of every depth at this step's lane count, once per
        // step (the lane loop reads it for each lane): only under the gfx1201
        // profile with the measured-depth switch on.
        let depth_costs = self
            .measured_depth
            .then(|| staged_depth_cost.window_costs(requests.len()));
        let depth_costs = depth_costs.as_ref().map(|c| c.as_slice());

        let mut plans: Vec<LanePlan> = Vec::with_capacity(requests.len());
        let mut total_rows = 0usize;
        let copy_step = requests.len() <= self.copy_max_lanes;
        let ar_step = self.ar_step;
        // A count-priced lane prices its drafts at the rows its other lanes carry: the lanes
        // before it as planned this step (`total_rows`), the lanes after it as they ran last
        // step (token counts only). `later_rows[i]`: the rows of the lanes after lane `i`.
        let mut later_rows = vec![0usize; requests.len()];
        for i in (1..requests.len()).rev() {
            let last = staged[&requests[i].epoch]
                .policy
                .as_ref()
                .map_or(1, LaneSpecPolicy::last_rows);
            later_rows[i - 1] = later_rows[i] + last;
        }
        for (lane_index, r) in requests.iter().enumerate() {
            // The copy context proposes from committed history only: asking
            // it touches scratch, never the state a window publishes.
            let lane = self.lanes.get_mut(&r.epoch).expect("validated above");
            let key = LaneWindowKey {
                request_epoch: lane.epoch,
                lane_generation: lane.lane_generation,
                window_seq: lane.window_seq,
            };
            let mut max_drafts = (budgets.verify_rows_per_lane - 1)
                .min(r.remaining.saturating_sub(1))
                .min(r.context_left.saturating_sub(1));
            // A profile that prices the second row group (`G`) splits one
            // row group evenly over the step's lanes (the first `rows % lanes`
            // lanes take the odd rows): a lane drafts at most its share minus
            // the seed row, so the step never spills while it has at most
            // that many lanes. A lane squeezed to a zero budget routes
            // `ArSynced` and observes nothing: it is never retired for being
            // capped. Request order is the only tie-break (root-only,
            // deterministic).
            if let (Some(group_rows), LabRoutes::Floor) =
                (self.profile.step_row_cap(requests.len()), budgets.lab)
            {
                let lanes = requests.len().max(1);
                let share = group_rows / lanes + usize::from(lane_index < group_rows % lanes);
                max_drafts = max_drafts.min(share.saturating_sub(1));
            }
            let mut plan = LanePlan {
                wide_verify: r.wide_verify,
                key,
                kind: LaneKind::Decode,
                position: lane.position,
                seed: lane.seed,
                route: LaneRoute::Ar,
                source: ProposalSource::None,
                max_depth: 0,
                copy_drafts: Vec::new(),
                copy_confirm: false,
                native_depth: 0,
                catch_up: None,
                sampling: r.sampling,
                request_class: r.request_class,
                eos: lane.eos,
                remaining: r.remaining,
                budget: 0,
                head: lane.head,
                head_rank: lane.head_rank,
            };
            let sl = staged.get_mut(&lane.epoch).expect("staged lane");
            // A crowded step runs no copy window. A retired lane still owes
            // its head rows where the store holds owed-row storage, so its
            // record continues live (HIPF-590).
            let copy_active = copy_step && sl.copy.as_ref().is_some_and(|c| c.active);
            let owes_rows = budgets.head_lag_rows > 0;
            if let Some(forced) = &r.forced {
                if forced.is_empty() || forced.len() > budgets.verify_rows_per_lane {
                    return Err(ProtocolError::Budget(format!(
                        "{:?}: {} forced tokens outside 1..={}",
                        lane.epoch,
                        forced.len(),
                        budgets.verify_rows_per_lane
                    )));
                }
                if forced.len() > r.context_left {
                    return Err(ProtocolError::Budget(format!(
                        "{:?}: forced rows exceed context",
                        lane.epoch
                    )));
                }
                plan.kind = LaneKind::Forced(forced.clone());
                // A forced advance realigns a lagging head (the owed rows
                // first); without owed-row storage there is nothing to realign.
                plan.head = match lane.head {
                    HeadState::Lag { .. } if !owes_rows => HeadState::Free,
                    h => h,
                };
            } else if let Some(ext) = ext_of(r.epoch).filter(|e| !e.is_empty()) {
                // External drafts are a point-mass copy window with no head
                // rounds, cut after the first EOS as the copy chooser does.
                let cut = match lane.eos.and_then(|eos| ext.iter().position(|&t| t == eos)) {
                    Some(i) => i + 1,
                    None => ext.len(),
                };
                plan.source = ProposalSource::Copy;
                plan.max_depth = cut;
                plan.copy_drafts = ext[..cut].to_vec();
            } else if let Some(policy) = sl.policy.as_mut() {
                let budget = max_drafts.min(policy.max_k());
                plan.budget = budget;
                let route = if ar_step && budgets.head_lag_rows > 0 {
                    LaneRoute::ArRetired
                } else if policy.counted_at(requests.len()) {
                    policy.route_counted(
                        max_drafts,
                        budgets.lab,
                        requests.len(),
                        total_rows + later_rows[lane_index],
                        owes_rows,
                    )
                } else {
                    policy.route(max_drafts, budgets.lab, depth_costs)
                };
                if lane_cost_trace_enabled() {
                    policy.trace_route(
                        &RouteTraceCtx {
                            request_tag: lane.epoch.request_tag,
                            owner_generation: lane.epoch.owner_generation,
                            window_seq: lane.window_seq,
                            step_seq: self.step_seq + 1,
                            lanes: requests.len(),
                        },
                        &self.cost,
                        &staged_depth_cost,
                        depth_costs,
                        max_drafts,
                        budgets.lab,
                        route,
                    );
                }
                plan.route = route;
                if let LaneRoute::Batched { k_max } = route {
                    plan.source = ProposalSource::Native;
                    plan.native_depth = k_max.min(max_drafts);
                    plan.max_depth = plan.native_depth;
                }
                // The head at the window's start. A retired lane owes its
                // head rows where the store holds owed-row storage (no
                // per-token head work, as the singleton's `head_lag`);
                // without it the lane is truly head-free.
                plan.head = match lane.head {
                    HeadState::Free => HeadState::Free,
                    HeadState::Aligned if matches!(route, LaneRoute::ArRetired) && !owes_rows => {
                        HeadState::Free
                    }
                    HeadState::Aligned => HeadState::Aligned,
                    HeadState::Lag { from } if owes_rows => HeadState::Lag { from },
                    HeadState::Lag { .. } => HeadState::Free,
                };
                // The copy source (its own chooser, apart from the native
                // one; the retired lane keeps it).
                let prop = match (copy_active, lane.copy.as_mut(), sl.copy.as_ref()) {
                    (true, Some(copy), Some(shadow)) if copy_step => copy.offer(
                        shadow,
                        policy,
                        budgets.lab,
                        budgets.copy_take_cap,
                        max_drafts,
                        lane.eos,
                    ),
                    _ => None,
                };
                if let Some(p) = &prop {
                    // A head-free lane has no head to confirm an unestablished
                    // source: only an established one may take the window.
                    let confirmable = p.decision.confirm && plan.head != HeadState::Free;
                    if !p.drafts.is_empty() && (!p.decision.confirm || confirmable) {
                        plan.source = ProposalSource::Copy;
                        plan.copy_drafts = p.drafts.clone();
                        plan.copy_confirm = p.decision.confirm;
                        plan.max_depth = if plan.copy_confirm {
                            p.drafts.len().max(plan.native_depth)
                        } else {
                            p.drafts.len()
                        };
                    }
                }
                sl.copy_prop = prop;
                // Head work before the window's own head rows: a lagging
                // head must be caught up before it drafts or confirms.
                if let HeadState::Lag { from } = plan.head {
                    if plan.source == ProposalSource::Native || plan.copy_confirm {
                        plan.catch_up = Some(CatchUp {
                            from,
                            tokens: lane.lag.tokens.clone(),
                        });
                    }
                }
            }
            total_rows += plan.max_rows();
            plans.push(plan);
        }
        if total_rows > budgets.max_rows {
            return Err(ProtocolError::Budget(format!(
                "{total_rows} rows exceed the admitted {}",
                budgets.max_rows
            )));
        }
        // X2 draft split: a window with two or more live heads gives every
        // replicated head lane an owner (the least-loaded head rank). Past the
        // last fallible point, so a rejected plan promotes nothing.
        if self.draft_split {
            let mut owners: Vec<usize> = self
                .world
                .iter()
                .filter(|w| w.head)
                .map(|w| w.rank)
                .collect();
            owners.sort_unstable();
            let mut owned: Vec<usize> = owners
                .iter()
                .map(|&r| {
                    self.lanes
                        .values()
                        .filter(|l| l.head_rank == Some(r))
                        .count()
                })
                .collect();
            promote_head_owners(&owners, &mut owned, &mut plans);
            for p in &plans {
                if let Some(l) = self.lanes.get_mut(&p.key.request_epoch) {
                    l.head_rank = p.head_rank;
                }
            }
        }

        // Commit the plan.
        self.step_seq += 1;
        let policy_digest = {
            let mut d = Digest::new();
            d.u64(self.cfg.topology_generation)
                .usize(self.cfg.stage.moe_layers)
                .bool(self.cfg.stage.moe_once)
                .bool(self.cfg.stage.stream_bf16);
            all_rows_rule_digest(&mut d, &self.cfg.stage.all_rows);
            d.bool(self.cfg.floor_enabled)
                .usize(budgets.max_lanes)
                .usize(budgets.verify_rows_per_lane)
                .usize(budgets.copy_take_cap)
                .usize(budgets.lab as usize)
                .usize(budgets.pp_microbatch_lanes.unwrap_or(0))
                .usize(budgets.head_lag_rows)
                .usize(self.world.len());
            d.finish()
        };
        let key = MeshStepKey {
            topology_generation: self.cfg.topology_generation,
            step_seq: self.step_seq,
            lanes: plans.iter().map(|p| p.key).collect(),
            policy_digest,
        };
        let digest = start_digest(&key, &plans, budgets, &self.cfg.stage);
        let start = WindowStart {
            key,
            lanes: plans,
            budgets: *budgets,
            stage: self.cfg.stage,
            digest,
        };
        // Counters move at publish, with the rest of the staged state.
        let draft = start
            .lanes
            .iter()
            .map(|l| DraftLane {
                drafts: Vec::new(),
                active: (l.source == ProposalSource::Native && l.max_depth > 0)
                    || (l.source == ProposalSource::Copy && l.copy_confirm),
                confirm: None,
            })
            .collect();
        let staged_vec: Vec<StagedLane> = start
            .lanes
            .iter()
            .map(|l| staged.remove(&l.key.request_epoch).expect("staged lane"))
            .collect();
        self.step = Some(StepState {
            start: start.clone(),
            phase: StepPhase::Planned,
            staged_cost,
            staged_depth_cost,
            staged: staged_vec,
            obs_applied: applied,
            obs_dropped: dropped,
            tickets: HashMap::new(),
            draft,
            round: 0,
            head_calls: 0,
            head_calls_by_rank: Vec::new(),
            verify: None,
            picks: None,
            decision: None,
            cancelled: HashSet::new(),
            pending_obs: None,
            staged_copy_warm: staged_warm,
        });
        self.phase = StepPhase::Planned;
        Ok(start)
    }

    fn step_ref(&self) -> &StepState {
        self.step.as_ref().expect("a phase past Idle holds a step")
    }

    fn step_mut(&mut self) -> &mut StepState {
        self.step.as_mut().expect("a phase past Idle holds a step")
    }

    // ---- 2. collect_ready ----------------------------------------------

    /// Aggregate every rank's `begin_window` answer before any device work.
    /// One rejection rejects the whole step: the root returns to Idle with
    /// nothing staged ([`ProtocolError::Preflight`]); the caller must tell
    /// the ready ranks (`reject_window`). A malformed answer (wrong key,
    /// digest, missing rank) aborts.
    pub fn collect_ready(&mut self, ready: &[RankReady]) -> Result<(), ProtocolError> {
        self.check_phase("collect_ready", StepPhase::Planned)?;
        let (key, digest) = {
            let s = self.step_ref();
            (s.start.key.clone(), s.start.digest)
        };
        let mut rejected = Vec::new();
        let mut by_rank: HashMap<usize, &RankReady> = HashMap::new();
        for r in ready {
            if r.key != key {
                return Err(self.fail(Some(r.rank), "begin_window answer for another step".into()));
            }
            if !self.world.iter().any(|w| w.rank == r.rank) {
                return Err(self.fail(
                    Some(r.rank),
                    "begin_window answer from an unknown rank".into(),
                ));
            }
            if by_rank.insert(r.rank, r).is_some() {
                return Err(self.fail(Some(r.rank), "duplicate begin_window answer".into()));
            }
            match &r.status {
                ReadyStatus::Rejected { reason } => rejected.push((r.rank, reason.clone())),
                ReadyStatus::Ready { .. } if r.start_digest != digest => {
                    return Err(self.fail(Some(r.rank), "rank validated a different plan".into()))
                }
                ReadyStatus::Ready { .. } => {}
            }
        }
        let missing: Vec<usize> = self
            .world
            .iter()
            .map(|w| w.rank)
            .filter(|rk| !by_rank.contains_key(rk))
            .collect();
        if !missing.is_empty() {
            return Err(self.fail(
                None,
                format!("no begin_window answer from ranks {missing:?}"),
            ));
        }
        if !rejected.is_empty() {
            // Preflight reject: no device work began; drop the staged plan.
            self.step = None;
            self.phase = StepPhase::Idle;
            return Err(ProtocolError::Preflight(rejected));
        }
        // Ticket coherence: lane keys echo the plan's; owners present.
        let lanes = self.step_ref().start.lanes.clone();
        let mut tickets = HashMap::new();
        for w in self.world.clone().iter() {
            let ReadyStatus::Ready { tickets: t } = &by_rank[&w.rank].status else {
                unreachable!("rejections returned above")
            };
            let ok = t.len() == lanes.len()
                && t.iter().zip(&lanes).all(|(t, l)| {
                    t.key == l.key
                        && t.target.is_some() == w.target
                        && t.head.is_some() == heads_lane(w, l)
                });
            if !ok {
                return Err(self.fail(
                    Some(w.rank),
                    "ticket reservation does not match ownership".into(),
                ));
            }
            tickets.insert(w.rank, t.clone());
        }
        // Tickets of different lanes on one rank must be distinct.
        for (rank, t) in &tickets {
            let mut ids = HashSet::new();
            for lt in t {
                for id in [lt.target, lt.head].into_iter().flatten() {
                    if !ids.insert(id) {
                        return Err(self.fail(Some(*rank), "ticket reused across lanes".into()));
                    }
                }
            }
        }
        let s = self.step_mut();
        s.tickets = tickets;
        s.phase = StepPhase::Armed;
        self.phase = StepPhase::Armed;
        Ok(())
    }

    // ---- 3. draft rounds ------------------------------------------------

    /// The next ordered head round, or `None` once drafting ended
    /// (Armed → Drafted). Rounds are built from root-owned draft state
    /// only; no rank-local early exit exists.
    pub fn next_draft_round(&mut self) -> Result<Option<DraftRound>, ProtocolError> {
        self.check_live()?;
        if !matches!(self.phase, StepPhase::Armed) {
            return Err(ProtocolError::Phase {
                op: "next_draft_round",
                actual: self.phase,
            });
        }
        let s = self.step_ref();
        let mut ops = Vec::new();
        for (i, l) in s.start.lanes.iter().enumerate() {
            let d = &s.draft[i];
            if !d.active {
                continue;
            }
            let j = d.drafts.len();
            ops.push(DraftOp {
                key: l.key,
                position: l.position + j,
                input: if j == 0 { l.seed } else { d.drafts[j - 1] },
                kind: DraftOpKind::Draft,
            });
        }
        // Round 0 carries the owed-row catch-ups of lagging lanes first.
        let catch_up: Vec<(LaneWindowKey, CatchUp)> = if s.round == 0 {
            s.start
                .lanes
                .iter()
                .filter_map(|l| l.catch_up.clone().map(|c| (l.key, c)))
                .collect()
        } else {
            Vec::new()
        };
        if ops.is_empty() && catch_up.is_empty() {
            let s = self.step_mut();
            s.phase = StepPhase::Drafted;
            self.phase = StepPhase::Drafted;
            return Ok(None);
        }
        // The vocabulary-sharded head round (`HIPFIRE_QWEN4_EP_DRAFT_VOCAB_SHARD`): a root-only
        // fact every rank must execute identically.
        let vocab_shard = draft_vocab_shard_decision(
            self.world[0].kind,
            self.draft_vocab_shard_rows,
            &ops,
            &s.start.lanes,
        );
        let round = DraftRound {
            key: s.start.key.clone(),
            round: s.round,
            ops,
            catch_up,
            vocab_shard,
        };
        Ok(Some(round))
    }

    /// Fold the head owners' answers to `round`. Every op is answered by its
    /// lane's owner rank, or by the sampler owner for a replicated lane; the
    /// root rebuilds the proposal list in round order. A rank answering an op
    /// it does not answer, a missing/duplicate answer or a count mismatch
    /// aborts.
    pub fn collect_draft(
        &mut self,
        round: &DraftRound,
        results: &[RankDraftResult],
    ) -> Result<(), ProtocolError> {
        self.collect_draft_with(round, results, &mut GreedyRule)
    }

    /// [`Self::collect_draft`] with the acceptance rule that draws sampled
    /// proposals: for every proposal the root asks `rule.draft_token` with the
    /// lane's *staged* RNG (a Leviathan lane's token is drawn from its `q`
    /// here; nothing else draws). A rule error aborts the step and the staged
    /// RNG is discarded with it.
    pub fn collect_draft_with(
        &mut self,
        round: &DraftRound,
        results: &[RankDraftResult],
        rule: &mut dyn AcceptRule,
    ) -> Result<(), ProtocolError> {
        self.check_phase("collect_draft", StepPhase::Armed)?;
        {
            let s = self.step_ref();
            if round.key != s.start.key || round.round != s.round {
                return Err(self.fail(None, "draft answer for a stale round".into()));
            }
        }
        let owners: Vec<RankOwnership> = self.world.iter().copied().filter(|w| w.head).collect();
        let sampler = *owners.iter().find(|w| w.sampler).expect("validated world");
        // Per op: the rank holding its lane's head (`None`: replicated); per
        // catch-up: its token count and lane head rank.
        let looked_up: Result<(Vec<Option<usize>>, Vec<(usize, Option<usize>)>), String> = {
            let lanes = &self.step_ref().start.lanes;
            let mut op_head = Vec::with_capacity(round.ops.len());
            let mut bad = None;
            for op in &round.ops {
                match lanes.iter().find(|l| l.key == op.key) {
                    Some(l) if lane_needs_head(l) => match l.head_rank {
                        Some(r) if !owners.iter().any(|w| w.rank == r) => {
                            bad = Some(format!("draft op owner rank {r} holds no head"));
                            break;
                        }
                        h => op_head.push(h),
                    },
                    _ => {
                        bad = Some("draft op for a lane without a live head".to_string());
                        break;
                    }
                }
            }
            let mut catch_head = Vec::with_capacity(round.catch_up.len());
            if bad.is_none() {
                for (key, c) in &round.catch_up {
                    match lanes.iter().find(|l| l.key == *key) {
                        Some(l) => catch_head.push((c.tokens.len(), l.head_rank)),
                        None => {
                            bad = Some("catch-up for a lane outside the plan".to_string());
                            break;
                        }
                    }
                }
            }
            match bad {
                Some(m) => Err(m),
                None => Ok((op_head, catch_head)),
            }
        };
        let (op_head, catch_head) = match looked_up {
            Ok(v) => v,
            Err(m) => return Err(self.fail(None, m)),
        };
        let replicated_ops = op_head.iter().filter(|h| h.is_none()).count();
        let mut by_rank: HashMap<usize, &RankDraftResult> = HashMap::new();
        for r in results {
            if r.key != round.key || r.round != round.round {
                return Err(self.fail(Some(r.rank), "draft answer for a stale key/round".into()));
            }
            if !owners.iter().any(|w| w.rank == r.rank) {
                return Err(self.fail(
                    Some(r.rank),
                    "draft answer from a rank without the head".into(),
                ));
            }
            if by_rank.insert(r.rank, r).is_some() {
                return Err(self.fail(Some(r.rank), "duplicate draft answer".into()));
            }
            // A rank executes the ops of the lanes it heads: every replicated
            // op, and its own lanes' ops.
            let want_ops = op_head
                .iter()
                .filter(|h| h.map_or(true, |o| o == r.rank))
                .count();
            // One row gather per replicated op, or (a batched head round,
            // HIPFIRE_QWEN4_MTP_DRAFT_ROUNDS) one per call of a round of two or more
            // replicated ops (`draft_round_slices`); every rank must have taken the same
            // shape. An owned op crosses nothing. A mesh is expert-parallel, and an
            // expert-parallel head's call carries at most `MTP_DRAFT_LANES_MAX` lanes (only an
            // exact single-device gfx942 load takes wider calls), the width every rank sliced by.
            let gathers_ok = r.head_gathers == replicated_ops
                || (replicated_ops >= 2
                    && r.head_gathers
                        == crate::mtp_lanes::draft_round_slices(
                            replicated_ops,
                            crate::mtp_gpu::MTP_DRAFT_LANES_MAX,
                        )
                        .count());
            let peer_gathers = by_rank
                .values()
                .map(|p| p.head_gathers)
                .find(|&g| g != r.head_gathers);
            if r.ops_executed != want_ops || !gathers_ok || peer_gathers.is_some() {
                return Err(self.fail(
                    Some(r.rank),
                    format!(
                        "executed {} ops/{} gathers (peer {:?}), scheduled {} ({} replicated)",
                        r.ops_executed, r.head_gathers, peer_gathers, want_ops, replicated_ops
                    ),
                ));
            }
            let want_catch_up: usize = catch_head
                .iter()
                .filter(|(_, h)| h.map_or(true, |o| o == r.rank))
                .map(|(n, _)| n)
                .sum();
            if r.catch_up_rows != want_catch_up {
                return Err(self.fail(
                    Some(r.rank),
                    format!(
                        "appended {} owed head rows, scheduled {want_catch_up}",
                        r.catch_up_rows
                    ),
                ));
            }
            // The ops this rank answers, in round order: its own lanes' ops
            // and, on the sampler owner, every replicated op.
            let answered: Vec<usize> = (0..op_head.len())
                .filter(|&i| match op_head[i] {
                    Some(o) => o == r.rank,
                    None => r.rank == sampler.rank,
                })
                .collect();
            match &r.proposals {
                None if answered.is_empty() => {}
                // A rank answering nothing may acknowledge with an empty list
                // (a round of owed-row catch-ups alone).
                Some(p) if answered.is_empty() && p.is_empty() => {}
                Some(_) if answered.is_empty() => {
                    return Err(self.fail(
                        Some(r.rank),
                        "a follower returned proposals for ops it does not answer: only a \
                         lane's owner (the sampler for a replicated lane) reads/samples q"
                            .to_string(),
                    ));
                }
                None => {
                    return Err(self.fail(
                        Some(r.rank),
                        format!(
                            "no proposals for the {} ops this rank answers",
                            answered.len()
                        ),
                    ));
                }
                Some(p) => {
                    if p.len() != answered.len()
                        || p.iter()
                            .zip(&answered)
                            .any(|(p, &i)| p.key != round.ops[i].key)
                    {
                        return Err(self.fail(
                            Some(r.rank),
                            "proposals do not match the ops this rank answers".into(),
                        ));
                    }
                }
            }
        }
        if let Some(rk) = owners
            .iter()
            .map(|w| w.rank)
            .find(|rk| !by_rank.contains_key(rk))
        {
            return Err(self.fail(Some(rk), "no draft answer".into()));
        }
        // Rebuild the round's proposals in op order from the answering ranks.
        let mut cursor: HashMap<usize, usize> = HashMap::new();
        let mut proposals: Vec<DraftProposal> = Vec::with_capacity(round.ops.len());
        for &h in &op_head {
            let answerer = h.unwrap_or(sampler.rank);
            let next = cursor.entry(answerer).or_insert(0);
            let p = by_rank[&answerer]
                .proposals
                .as_ref()
                .and_then(|p| p.get(*next))
                .cloned();
            *next += 1;
            match p {
                Some(p) => proposals.push(p),
                None => {
                    return Err(self.fail(
                        Some(answerer),
                        "proposals do not match the scheduled ops".into(),
                    ))
                }
            }
        }
        if proposals.len() != round.ops.len()
            || proposals
                .iter()
                .zip(&round.ops)
                .any(|(p, o)| p.key != o.key)
        {
            return Err(self.fail(
                Some(sampler.rank),
                "proposals do not match the scheduled ops".into(),
            ));
        }
        let first_dropped = proposals.iter().any(|p| {
            p.drop_last
                && self
                    .step_ref()
                    .start
                    .lanes
                    .iter()
                    .position(|l| l.key == p.key)
                    .is_some_and(|i| self.step_ref().draft[i].drafts.is_empty())
        });
        if first_dropped {
            return Err(self.fail(
                Some(sampler.rank),
                "the first draft of a lane cannot be dropped".into(),
            ));
        }
        let n_ops = round.ops.len();
        let driver_terminates = self.driver_terminates;
        let mut failure: Option<String> = None;
        {
            let s = self.step_mut();
            for p in &proposals {
                let i = s
                    .start
                    .lanes
                    .iter()
                    .position(|l| l.key == p.key)
                    .expect("keys checked against the round");
                let l = &s.start.lanes[i];
                let (source, copy_confirm, native_depth, max_depth, eos) =
                    (l.source, l.copy_confirm, l.native_depth, l.max_depth, l.eos);
                let first_candidate = l.copy_drafts.first().copied();
                if source == ProposalSource::Copy && copy_confirm && s.draft[i].confirm.is_none() {
                    // The first-candidate confirmation: the head's own row-0
                    // argmax (`p.token`, before any sampled draw: nothing is
                    // drawn for an abandoned draft). A hit abandons the
                    // head's draft (the window is a copy window); a miss
                    // falls back to the native route and draws as it would.
                    let hit = first_candidate == Some(p.token);
                    let d = &mut s.draft[i];
                    d.confirm = Some(hit);
                    if hit || native_depth == 0 {
                        d.active = false;
                        continue;
                    }
                }
                let index = s.draft[i].drafts.len();
                // After a missed confirmation the drafts are the native
                // route's: the rule sees the lane as a native window.
                let native_view;
                let lane_view: &LanePlan = if source == ProposalSource::Copy {
                    let mut v = s.start.lanes[i].clone();
                    v.source = ProposalSource::Native;
                    native_view = v;
                    &native_view
                } else {
                    &s.start.lanes[i]
                };
                let token = match rule.draft_token(
                    lane_view,
                    index,
                    &s.draft[i].drafts,
                    p,
                    &mut s.staged[i].rng,
                ) {
                    Ok(token) => token,
                    Err(e) => {
                        failure = Some(format!("proposal {index} of lane {i}: {e}"));
                        break;
                    }
                };
                let cap = if source == ProposalSource::Copy {
                    native_depth
                } else {
                    max_depth
                };
                let past_eos = driver_terminates;
                let d = &mut s.draft[i];
                if p.drop_last {
                    // A dropped token never enters the window.
                    d.active = false;
                } else {
                    d.drafts.push(token);
                    d.active =
                        p.keep_going && d.drafts.len() < cap && (past_eos || eos != Some(token));
                }
            }
            if failure.is_none() {
                s.round += 1;
                s.head_calls += n_ops;
                for &h in &op_head {
                    match h {
                        Some(r) => bump_rank(&mut s.head_calls_by_rank, r),
                        None => owners
                            .iter()
                            .for_each(|w| bump_rank(&mut s.head_calls_by_rank, w.rank)),
                    }
                }
            }
        }
        if let Some(reason) = failure {
            return Err(self.fail(None, reason));
        }
        Ok(())
    }

    // ---- 4. seal_verify -------------------------------------------------

    /// Seal the verify schedule after data-dependent draft truncation/EOS:
    /// final rows, row groups, the expected operation ledger and a digest.
    pub fn seal_verify(&mut self) -> Result<VerifyPlan, ProtocolError> {
        self.seal_verify_with(&mut GreedyRule)
    }

    /// [`Self::seal_verify`] asking `rule` for each sampled lane's device draw
    /// ([`AcceptRule::device_sample`]) while it seals the rows.
    pub fn seal_verify_with(
        &mut self,
        rule: &mut dyn AcceptRule,
    ) -> Result<VerifyPlan, ProtocolError> {
        let mode = crate::state::lane_row_exact_for(
            self.greedy_exact_pinned,
            hipfire_config::qwen4_lane_row_exact(),
        );
        self.seal_verify_with_mode(rule, mode)
    }

    fn seal_verify_with_mode(
        &mut self,
        rule: &mut dyn AcceptRule,
        exact_mode: hipfire_config::LaneRowExact,
    ) -> Result<VerifyPlan, ProtocolError> {
        self.check_phase("seal_verify", StepPhase::Drafted)?;
        let s = self.step_ref();
        let mut lanes = Vec::with_capacity(s.start.lanes.len());
        let mut samples: Vec<Option<DeviceSampleSpec>> = Vec::with_capacity(s.start.lanes.len());
        for (i, l) in s.start.lanes.iter().enumerate() {
            let rows: Vec<u32> = match &l.kind {
                LaneKind::Forced(t) => std::iter::once(l.seed)
                    .chain(t[..t.len() - 1].iter().copied())
                    .collect(),
                LaneKind::Decode => {
                    let drafts: &[u32] = match final_source(l, s.draft[i].confirm) {
                        ProposalSource::Native => &s.draft[i].drafts,
                        ProposalSource::Copy => &l.copy_drafts,
                        ProposalSource::None => &[],
                    };
                    std::iter::once(l.seed)
                        .chain(drafts.iter().copied())
                        .collect()
                }
            };
            let wide = !matches!(l.kind, LaneKind::Forced(_))
                && crate::gpu_forward_lanes::lane_is_wide(l.wide_verify);
            let spec =
                if matches!(l.kind, LaneKind::Forced(_)) || l.sampling == SamplingMode::Greedy {
                    None
                } else {
                    // The rule sees the window's final source, as `accept` does
                    // in `decide_commit` (point-mass q only for a window that
                    // stayed a copy window).
                    let mut eff = l.clone();
                    eff.source = final_source(l, s.draft[i].confirm);
                    match rule.device_sample(&eff, &rows[1..], &s.staged[i].rng) {
                        Ok(spec) => spec,
                        Err(e) => {
                            let reason = format!("device sample of lane {i}: {e}");
                            return Err(self.fail(None, reason));
                        }
                    }
                };
            samples.push(spec);
            lanes.push(VerifyLane {
                key: l.key,
                position: l.position,
                capture: rows.len() > 1,
                rows,
                wide,
                exact: class_row_exact(exact_mode, l.request_class),
            });
        }
        let b = &s.start.budgets;
        let mb_lanes = match (self.world[0].kind, b.pp_microbatch_lanes) {
            (MeshKind::Pp, Some(n)) if n > 0 => n,
            _ => lanes.len(),
        };
        let mut microbatches = Vec::new();
        let mut groups = Vec::new();
        let mut first = 0;
        while first < lanes.len() {
            let n = mb_lanes.min(lanes.len() - first);
            let rows: Vec<usize> = lanes[first..first + n]
                .iter()
                .map(|l| l.rows.len())
                .collect();
            let wide: Vec<bool> = lanes[first..first + n].iter().map(|l| l.wide).collect();
            for mut g in pack_classed_row_groups(&rows, &wide) {
                g.first_lane += first;
                groups.push(g);
            }
            microbatches.push(n);
            first += n;
        }
        let ledger = OpLedger {
            row_groups: groups.len(),
            wide_groups: groups.iter().filter(|g| g.wide).count(),
            target_exchanges: match self.world[0].kind {
                MeshKind::Pp | MeshKind::Single => 0,
                MeshKind::Ep => planned_ep_target_exchanges(
                    &s.start.stage,
                    &groups,
                    lanes.len(),
                    lanes.iter().any(|l| l.wide),
                ),
            },
            microbatches: match self.world[0].kind {
                MeshKind::Pp => microbatches.len(),
                MeshKind::Ep | MeshKind::Single => 0,
            },
            head_draft_calls: s.head_calls,
            head_draft_calls_by_rank: draft_calls_by_rank(
                &self.world,
                &s.start.lanes,
                &s.head_calls_by_rank,
            ),
        };
        let mut d = Digest::new();
        d.u64(s.start.key.step_seq)
            .usize(ledger.row_groups)
            .usize(ledger.target_exchanges);
        for l in &lanes {
            d.lane_key(&l.key)
                .usize(l.position)
                .slice(&l.rows)
                .bool(l.capture)
                .bool(l.wide);
        }
        // The row-exact bit is a root-only decision the ranks must execute identically: mixed in
        // only when some lane has it, so a plan without an exact lane keeps today's digest.
        if lanes.iter().any(|l| l.exact) {
            for l in &lanes {
                d.bool(l.exact);
            }
        }
        for g in &groups {
            d.usize(g.first_lane)
                .usize(g.lanes)
                .usize(g.rows)
                .bool(g.wide);
        }
        // The vocabulary-shard decision (a root-only fact the ranks must execute identically):
        // mixed into the digest only when set, so an unsharded plan's digest is today's.
        let total_rows: usize = lanes.iter().map(|l| l.rows.len()).sum();
        let sampled_without_spec = s
            .start
            .lanes
            .iter()
            .zip(&samples)
            .any(|(l, spec)| spec.is_none() && lane_needs_device_sample(l));
        let vocab_shard = vocab_shard_decision(
            self.world[0].kind,
            self.vocab_shard_rows,
            total_rows,
            sampled_without_spec,
        );
        if vocab_shard {
            d.u64(VOCAB_SHARD_DIGEST_TAG);
        }
        let plan = VerifyPlan {
            key: s.start.key.clone(),
            lanes,
            groups,
            microbatches,
            ledger,
            samples,
            vocab_shard,
            digest: d.finish(),
        };
        self.step_mut().verify = Some(plan.clone());
        Ok(plan)
    }

    // ---- 5. collect_verify ----------------------------------------------

    /// Fold every target owner's verify answer. Workers return state
    /// positions and the operation ledger; only the sampler owner returns
    /// picks. Any disagreement aborts.
    pub fn collect_verify(&mut self, results: &[RankVerifyResult]) -> Result<(), ProtocolError> {
        self.check_phase("collect_verify", StepPhase::Drafted)?;
        let plan = match self.step_ref().verify.clone() {
            Some(p) => p,
            None => {
                return Err(ProtocolError::Phase {
                    op: "collect_verify (verify not sealed)",
                    actual: self.phase,
                })
            }
        };
        let mut by_rank: HashMap<usize, &RankVerifyResult> = HashMap::new();
        let expected_ends: Vec<(LaneWindowKey, usize)> = plan
            .lanes
            .iter()
            .map(|l| (l.key, l.position + l.rows.len()))
            .collect();
        let owners: Vec<RankOwnership> = self.world.iter().copied().filter(|w| w.target).collect();
        for r in results {
            let Some(owner) = owners.iter().find(|w| w.rank == r.rank) else {
                return Err(self.fail(
                    Some(r.rank),
                    "verify answer from a rank without target state".into(),
                ));
            };
            if r.key != plan.key || r.plan_digest != plan.digest {
                return Err(self.fail(Some(r.rank), "verify answer for another plan".into()));
            }
            if by_rank.insert(r.rank, r).is_some() {
                return Err(self.fail(Some(r.rank), "duplicate verify answer".into()));
            }
            if r.lane_ends != expected_ends {
                return Err(self.fail(
                    Some(r.rank),
                    "target positions disagree with the sealed plan".into(),
                ));
            }
            if r.ledger.row_groups != plan.ledger.row_groups
                || r.ledger.wide_groups != plan.ledger.wide_groups
                || r.ledger.target_exchanges != plan.ledger.target_exchanges
                || r.ledger.microbatches != plan.ledger.microbatches
            {
                return Err(self.fail(
                    Some(r.rank),
                    format!(
                        "operation ledger {:?} differs from the sealed {:?}",
                        r.ledger, plan.ledger
                    ),
                ));
            }
            if r.sampler.is_some() != owner.sampler {
                return Err(self.fail(
                    Some(r.rank),
                    if owner.sampler {
                        "the sampler owner returned no target output".to_string()
                    } else {
                        "a non-sampler returned target output: only the root samples".to_string()
                    },
                ));
            }
        }
        if let Some(w) = owners.iter().find(|w| !by_rank.contains_key(&w.rank)) {
            return Err(self.fail(Some(w.rank), "no verify answer".into()));
        }
        let sampler = owners.iter().find(|w| w.sampler).expect("validated world");
        let out = by_rank[&sampler.rank]
            .sampler
            .clone()
            .expect("checked above");
        if out.picks.len() != plan.lanes.len()
            || out
                .picks
                .iter()
                .zip(&plan.lanes)
                .any(|((k, p), l)| *k != l.key || p.len() != l.rows.len())
        {
            return Err(self.fail(
                Some(sampler.rank),
                "picks do not cover the sealed rows".into(),
            ));
        }
        if out.device.len() != plan.lanes.len()
            || plan.samples.len() != plan.lanes.len()
            || out
                .device
                .iter()
                .zip(&plan.samples)
                .any(|(d, s)| d.is_some() != s.is_some())
        {
            return Err(self.fail(
                Some(sampler.rank),
                "device draws do not match the sealed device-sample lanes".into(),
            ));
        }
        let s = self.step_mut();
        s.picks = Some(out);
        s.phase = StepPhase::Verified;
        self.phase = StepPhase::Verified;
        Ok(())
    }

    // ---- 6. decide_commit -----------------------------------------------

    /// Root-only acceptance and RNG decision, once per lane. The RNG
    /// successor, policy successor and host-ID updates are *staged*.
    pub fn decide_commit(
        &mut self,
        rule: &mut dyn AcceptRule,
    ) -> Result<CommitDecision, ProtocolError> {
        self.check_phase("decide_commit", StepPhase::Verified)?;
        let (start, plan, picks) = {
            let s = self.step_ref();
            (
                s.start.clone(),
                s.verify.clone().expect("verified phase holds a plan"),
                s.picks.clone().expect("verified phase holds picks"),
            )
        };
        rule.observe_verify(&picks);
        let mut decisions = Vec::with_capacity(start.lanes.len());
        let mut updates: Vec<(usize, WindowUpdate, Option<MtpWindow>)> = Vec::new();
        let mut rng_out: Vec<LaneRng> = Vec::new();
        let mut shadows: Vec<Option<CopyShadow>> = Vec::new();
        let mut final_sources: Vec<ProposalSource> = Vec::new();
        for (i, l) in start.lanes.iter().enumerate() {
            let vl = &plan.lanes[i];
            let lane_picks = &picks.picks[i].1;
            let mut rng = self.step_ref().staged[i].rng;
            let confirm = self.step_ref().draft[i].confirm;
            let forced_lane = matches!(l.kind, LaneKind::Forced(_));
            // The window's final source (a missed confirmation fell back).
            let fsrc = if forced_lane {
                ProposalSource::None
            } else {
                final_source(l, confirm)
            };
            let (emitted, accepted, hit_eos, forced, consumed, offered) = match &l.kind {
                LaneKind::Forced(t) => (t.clone(), t.len() - 1, false, true, vl.rows.len(), 0),
                LaneKind::Decode => {
                    let drafts = &vl.rows[1..];
                    // The rule sees the window's final source (point-mass q
                    // only for a window that stayed a copy window).
                    let mut eff = l.clone();
                    eff.source = fsrc;
                    let window = match picks.device.get(i).and_then(Option::as_ref) {
                        Some(pick) => device_accept(pick, drafts, l.eos, &mut rng),
                        None => rule.accept(&eff, drafts, lane_picks, &mut rng),
                    };
                    let acc = match window {
                        Ok(acc) => acc,
                        Err(e) => {
                            return Err(
                                self.fail(None, format!("acceptance of lane {i} failed: {e}"))
                            )
                        }
                    };
                    let accepted_eos = acc.hit_eos && acc.committed.len() == acc.accepted;
                    let shape_ok = acc.accepted <= drafts.len()
                        && !acc.committed.is_empty()
                        && acc.committed.len() >= acc.accepted
                        && acc.committed.len() <= acc.accepted + 1
                        && acc.committed.len() == acc.accepted + usize::from(!accepted_eos)
                        && acc.committed[..acc.accepted] == drafts[..acc.accepted];
                    if !shape_ok {
                        return Err(self.fail(
                            None,
                            format!("acceptance of lane {i} violates the window shape: {acc:?}"),
                        ));
                    }
                    let consumed = 1 + target_commit_accept_len(&acc);
                    let n = drafts.len();
                    (
                        acc.committed.clone(),
                        acc.accepted,
                        acc.hit_eos,
                        false,
                        consumed,
                        n,
                    )
                }
            };
            debug_assert!(consumed >= 1 && consumed <= vl.rows.len());
            let target_end = l.position + consumed;
            let next_seed = *emitted.last().expect("non-empty emission");
            let terminal = hit_eos || emitted.len() >= l.remaining;
            // The head: a plan catch-up flushed the owed rows before the
            // window (the head starts it aligned); otherwise the lane's own
            // record decides what the head owners append and where it ends.
            let (win_head, win_lag) = if l.catch_up.is_some() {
                (HeadState::Aligned, HeadLag::default())
            } else {
                (l.head, self.lanes[&l.key.request_epoch].lag.clone())
            };
            let live = forced_lane
                || fsrc != ProposalSource::None
                || !matches!(l.route, LaneRoute::ArRetired);
            let ho = head_outcome(&HeadWindow {
                head: win_head,
                lag: &win_lag,
                position: l.position,
                seed: l.seed,
                consumed,
                live,
                capacity: start.budgets.head_lag_rows,
            });
            decisions.push(LaneDecision {
                key: l.key,
                emitted: emitted.clone(),
                accepted,
                hit_eos,
                forced,
                consumed_rows: consumed,
                next_seed,
                terminal,
                target_end,
                pending_hidden_row: consumed - 1,
                head_end: ho.end,
                head_append: ho.append,
                source: SourceAccounting {
                    source: fsrc,
                    offered,
                    accepted: if forced { 0 } else { accepted },
                    confirm: confirm_outcome(l, confirm, forced_lane),
                },
            });
            let window = (!forced).then(|| MtpWindow {
                committed: emitted.clone(),
                accepted,
                drafts_generated: offered,
            });
            // The copy shadow observes the window's proposal against the
            // committed tokens, whichever source ran the window.
            let st = &self.step_ref().staged[i];
            let shadow = st.copy.clone().map(|mut sh| {
                if let Some(p) = &st.copy_prop {
                    sh.observe(&p.proposal, &emitted);
                }
                sh
            });
            shadows.push(shadow);
            final_sources.push(fsrc);
            updates.push((
                i,
                WindowUpdate {
                    emitted,
                    position: target_end,
                    seed: next_seed,
                    terminal,
                    head: ho.head,
                    lag: ho.lag,
                },
                window,
            ));
            rng_out.push(rng);
        }
        let digest = decision_digest(&start.key, &decisions);
        let decision = CommitDecision {
            key: start.key.clone(),
            lanes: decisions,
            digest,
        };

        // Pending price observation for the next plan.
        let decode_lanes = start.lanes.len();
        let verified: usize = decision.lanes.iter().map(|d| d.source.offered).sum();
        let verify_windows = decision
            .lanes
            .iter()
            .filter(|d| d.source.offered > 0)
            .count();
        let spill = plan.ledger.row_groups.saturating_sub(1);
        let obs_lanes = start
            .lanes
            .iter()
            .zip(&updates)
            .zip(&final_sources)
            .filter_map(|((l, (_, _, w)), &fsrc)| {
                // A policy-less lane has no price to teach: an external
                // (AR-store) copy window settles nothing.
                if self.lanes[&l.key.request_epoch].policy.is_none() {
                    return None;
                }
                let w = w.clone()?;
                // Native windows and the synced/retired AR rows price the
                // native floor; a copy window prices the external (copy)
                // side of it.
                (fsrc == ProposalSource::Copy
                    || matches!(
                        l.route,
                        LaneRoute::Batched { .. } | LaneRoute::ArSynced | LaneRoute::ArRetired
                    ))
                .then_some(PendingLaneObs {
                    epoch: l.key.request_epoch,
                    route: l.route,
                    source: fsrc,
                    window: w,
                    budget: l.budget,
                })
            })
            .collect();
        let expect = EvidenceExpectation {
            key: start.key.clone(),
            world: self.world.clone(),
            ledger: plan.ledger.clone(),
            head_append_rows: decision
                .lanes
                .iter()
                .zip(&start.lanes)
                .filter(|(_, l)| l.head != HeadState::Free)
                .map(|(d, l)| {
                    l.catch_up.as_ref().map_or(0, |c| c.tokens.len()) + d.head_append.total()
                })
                .sum(),
            head_append_rows_by_rank: append_rows_by_rank(
                &self.world,
                &start.lanes,
                &decision
                    .lanes
                    .iter()
                    .zip(&start.lanes)
                    .map(|(d, l)| {
                        l.catch_up.as_ref().map_or(0, |c| c.tokens.len()) + d.head_append.total()
                    })
                    .collect::<Vec<usize>>(),
            ),
            drafts_generated: verified,
            accepted: decision.lanes.iter().map(|d| d.source.accepted).sum(),
            consumed_rows: decision.lanes.iter().map(|d| d.consumed_rows).sum(),
            overlap: start.budgets.pp_microbatch_lanes.is_some(),
            decode_lanes,
        };
        let s = self.step_mut();
        for (((i, up, _), rng), shadow) in updates.into_iter().zip(rng_out).zip(shadows) {
            s.staged[i].rng = rng;
            s.staged[i].window = Some(up);
            s.staged[i].copy = shadow;
        }
        s.pending_obs = Some(PendingObservation {
            key: start.key.clone(),
            decode_lanes,
            spill,
            verified,
            verify_windows,
            lanes: obs_lanes,
            expect,
        });
        s.decision = Some(decision.clone());
        s.phase = StepPhase::Decided;
        self.phase = StepPhase::Decided;
        Ok(decision)
    }

    // ---- 7. collect_prepared --------------------------------------------

    /// Every owner must prove it repaired to exactly the decision (target
    /// and head positions, the reserved ticket identities, the decision
    /// digest). Any failure or disagreement poisons the step/mesh.
    pub fn collect_prepared(&mut self, receipts: &[PreparedReceipt]) -> Result<(), ProtocolError> {
        self.check_phase("collect_prepared", StepPhase::Decided)?;
        let (decision, tickets) = {
            let s = self.step_ref();
            (s.decision.clone().expect("decided"), s.tickets.clone())
        };
        let lanes = self.step_ref().start.lanes.clone();
        let mut seen = HashSet::new();
        let world = self.world.clone();
        for r in receipts {
            let Some(w) = world.iter().find(|w| w.rank == r.rank) else {
                return Err(self.fail(Some(r.rank), "prepared receipt from an unknown rank".into()));
            };
            if !seen.insert(r.rank) {
                return Err(self.fail(Some(r.rank), "duplicate prepared receipt".into()));
            }
            if r.key != decision.key || r.decision_digest != decision.digest {
                return Err(self.fail(Some(r.rank), "prepared for a different decision".into()));
            }
            if r.lanes.len() != decision.lanes.len() {
                return Err(self.fail(Some(r.rank), "prepared lane count differs".into()));
            }
            let reserved = &tickets[&r.rank];
            for ((pl, d), (rt, plan)) in r
                .lanes
                .iter()
                .zip(&decision.lanes)
                .zip(reserved.iter().zip(&lanes))
            {
                if pl.key != d.key || pl.tickets != *rt {
                    return Err(self.fail(
                        Some(r.rank),
                        "ticket identity differs from the reservation".into(),
                    ));
                }
                let want_target = w.target.then_some(d.target_end);
                let want_head = heads_lane(w, plan).then_some(d.head_end);
                let want_append = heads_lane(w, plan).then_some(d.head_append);
                if pl.target_end != want_target
                    || pl.head_end != want_head
                    || pl.head_append != want_append
                {
                    return Err(self.fail(
                        Some(r.rank),
                        format!(
                            "positions {:?}/{:?} or head append {:?} differ from the decision {:?}/{:?}/{:?}",
                            pl.target_end,
                            pl.head_end,
                            pl.head_append,
                            want_target,
                            want_head,
                            want_append
                        ),
                    ));
                }
            }
        }
        if let Some(w) = world.iter().find(|w| !seen.contains(&w.rank)) {
            return Err(self.fail(Some(w.rank), "no prepared receipt".into()));
        }
        let s = self.step_mut();
        s.phase = StepPhase::Prepared;
        self.phase = StepPhase::Prepared;
        Ok(())
    }

    // ---- 8. publish_commit ----------------------------------------------

    /// Apply the staged successors and return the step's output. Reachable
    /// only from `Prepared`; no fallible operation remains, so it returns
    /// no error beyond the phase check. Cancelled lanes publish nothing and
    /// are released.
    pub fn publish_commit(&mut self) -> Result<StepOutput, ProtocolError> {
        self.check_phase("publish_commit", StepPhase::Prepared)?;
        let s = self.step.take().expect("prepared phase holds a step");
        let decision = s.decision.expect("prepared");
        let mut out = Vec::with_capacity(decision.lanes.len());
        self.cost = s.staged_cost;
        self.depth_cost = s.staged_depth_cost;
        self.copy_warm = s.staged_copy_warm;
        if s.obs_applied {
            self.counters.observations_applied += 1;
        }
        if s.obs_dropped {
            self.counters.observations_dropped += 1;
        }
        for (st, d) in s.staged.into_iter().zip(&decision.lanes) {
            let cancelled = s.cancelled.contains(&st.epoch);
            if cancelled {
                self.drop_lane(st.epoch);
            } else {
                let lane = self
                    .lanes
                    .get_mut(&st.epoch)
                    .expect("lane held through the step");
                let up = st.window.expect("decided lane");
                lane.rng = st.rng;
                lane.policy = st.policy;
                lane.window_seq += 1;
                lane.position = up.position;
                lane.seed = up.seed;
                lane.generated.extend_from_slice(&up.emitted);
                lane.head = up.head;
                lane.lag = up.lag;
                if let Some(copy) = lane.copy.as_mut() {
                    match st.copy {
                        Some(shadow) => {
                            copy.shadow = shadow;
                            copy.append(&up.emitted);
                        }
                        // A crowded step staged no shadow: keep the tokens,
                        // index them at the next copy offer.
                        None => copy.defer(&up.emitted),
                    }
                }
                if up.terminal && !self.driver_terminates {
                    lane.status = LaneStatus::Terminal;
                }
            }
            out.push(LaneOutput {
                key: d.key,
                emitted: if cancelled {
                    Vec::new()
                } else {
                    d.emitted.clone()
                },
                forced: d.forced,
                terminal: d.terminal && !cancelled,
                cancelled,
                consumed_rows: d.consumed_rows,
                next_seed: d.next_seed,
                source: d.source,
            });
        }
        self.pending_obs = s.pending_obs;
        self.counters.steps_published += 1;
        self.phase = StepPhase::Published;
        Ok(StepOutput {
            key: decision.key,
            lanes: out,
        })
    }

    /// What the published step promised, for [`merge_evidence`].
    pub fn evidence_expectation(&self) -> Option<&EvidenceExpectation> {
        self.pending_obs.as_ref().map(|p| &p.expect)
    }

    /// Merge the previous step's receipts (root convenience over
    /// [`merge_evidence`]); stale receipts are rejected.
    pub fn merge_evidence(
        &self,
        receipts: &[RankCostEvidence],
        interval: ControllerInterval,
    ) -> Result<MergedCostEvidence, EvidenceError> {
        let expect = self
            .evidence_expectation()
            .ok_or_else(|| EvidenceError::Stale("no published step awaits evidence".to_string()))?;
        merge_evidence(expect, receipts, interval)
    }
}

impl MeshRoot {
    /// Allow the X2 draft split: a window with two or more live head lanes
    /// then gives each an owner rank (see `plan_window`). The split exists
    /// only on an EP mesh of two or more head ranks; the caller sets it only
    /// when every rank's head can run lane-local. Returns the effective
    /// setting. Call before the first step.
    pub fn set_draft_split(&mut self, on: bool) -> bool {
        self.draft_split = on
            && self.world[0].kind == MeshKind::Ep
            && self.world.iter().filter(|w| w.head).count() >= 2;
        self.draft_split
    }

    /// Whether the draft split is on at this root.
    pub fn draft_split(&self) -> bool {
        self.draft_split
    }
}

/// The single-card route's additions (a [`MeshKind::Single`] root).
impl MeshRoot {
    /// The driver owns request termination and drafting rules of the
    /// singleton lane route: an EOS or length completion never closes a
    /// lane at the root (the driver releases it, and today still forwards
    /// an EOS pending seed once), and a native draft chain runs through an
    /// EOS draft (the verify truncates at it). Off by default (mesh
    /// topologies close lanes at the root and stop drafting at EOS).
    pub fn set_driver_terminates(&mut self, on: bool) {
        self.driver_terminates = on;
    }

    /// Whether `HIPFIRE_MTP_AR_FLOOR` is on for the lanes admitted from now
    /// on (the singleton lane route reads it at every admission).
    pub fn set_floor_enabled(&mut self, on: bool) {
        self.cfg.floor_enabled = on;
    }

    /// Whether the root holds `epoch`'s lane.
    pub fn has_lane(&self, epoch: RequestEpoch) -> bool {
        self.lanes.contains_key(&epoch)
    }

    /// Admit a promoted singleton as an already-decoding lane: its drafter's
    /// per-depth `agreement` seeds the lane policy (`retired` keeps it
    /// `ArRetired` for good). The floor is not reset.
    pub fn admit_promoted(
        &mut self,
        a: LaneAdmission,
        agreement: &[(f32, f32)],
        retired: bool,
    ) -> Result<LaneAdmit, ProtocolError> {
        let profile = self.profile;
        let policy = a.spec_k.map(|k| {
            LaneSpecPolicy::promoted_with_profile(
                k,
                agreement,
                retired,
                self.cfg.floor_enabled,
                &profile,
            )
        });
        self.admit_with(a, policy)
    }

    /// Replace a live lane's pending seed (the emitter's forced close
    /// tokens): not a proposal, no RNG draw, no policy observation; the
    /// generated IDs and the position are untouched.
    pub fn force_seed(&mut self, epoch: RequestEpoch, token: u32) -> Result<(), ProtocolError> {
        self.idle_lane(epoch, "force_seed (in-flight step)")?.seed = token;
        Ok(())
    }

    /// The driver checks EOS after each token, including inside the window.
    pub(crate) fn ignore_window_eos(&mut self, epoch: RequestEpoch) -> Result<(), ProtocolError> {
        self.idle_lane(epoch, "ignore_window_eos (in-flight step)")?
            .eos = None;
        Ok(())
    }

    fn idle_lane(
        &mut self,
        epoch: RequestEpoch,
        op: &'static str,
    ) -> Result<&mut RootLane, ProtocolError> {
        self.check_live()?;
        if self.in_flight(epoch) {
            return Err(ProtocolError::Phase {
                op,
                actual: self.phase,
            });
        }
        let lane = self
            .lanes
            .get_mut(&epoch)
            .ok_or(ProtocolError::UnknownLane(epoch))?;
        if lane.status != LaneStatus::Live {
            return Err(ProtocolError::LaneNotLive(epoch));
        }
        Ok(lane)
    }

    /// Apply the previous published step's price now, to the cost model and
    /// to every lane still held (not only the next step's lanes: a lane
    /// that skips the next step, or ends, is still observed exactly as the
    /// singleton lane route observes at the end of its forward). `None`
    /// drops the price (probe budget spent unpriced). Idle/Published only;
    /// stale evidence changes nothing.
    pub fn settle_evidence(
        &mut self,
        merged: Option<&MergedCostEvidence>,
    ) -> Result<(), ProtocolError> {
        self.check_live()?;
        if !matches!(self.phase, StepPhase::Idle | StepPhase::Published) {
            return Err(ProtocolError::Phase {
                op: "settle_evidence",
                actual: self.phase,
            });
        }
        match (&self.pending_obs, merged) {
            (None, None) => return Ok(()),
            (None, Some(m)) => {
                return Err(ProtocolError::StaleEvidence(format!(
                    "evidence for step {} but no step awaits a price",
                    m.key.step_seq
                )))
            }
            (Some(p), Some(m)) if m.key != p.key => {
                return Err(ProtocolError::StaleEvidence(format!(
                    "evidence is for step {} (gen {}), pending is step {} (gen {})",
                    m.key.step_seq,
                    m.key.topology_generation,
                    p.key.step_seq,
                    p.key.topology_generation
                )))
            }
            _ => {}
        }
        // Copy windows carry the staged copy shadow and its warm-depth
        // accounting: they settle through `plan_window`'s prior evidence.
        if self
            .pending_obs
            .as_ref()
            .is_some_and(|p| p.lanes.iter().any(|o| o.source == ProposalSource::Copy))
        {
            return Err(ProtocolError::Config(
                "settle_evidence: a copy window settles through plan_window".to_string(),
            ));
        }
        let p = self.pending_obs.take().expect("checked above");
        let Some(m) = merged else {
            self.counters.observations_dropped += 1;
            return Ok(());
        };
        if m.priced {
            self.cost
                .observe(p.decode_lanes, p.spill, p.verified, m.wall_us as f32);
            self.depth_cost
                .observe(p.decode_lanes, p.verified, m.wall_us as f32);
        }
        if lane_cost_trace_enabled() {
            eprintln!(
                "{}",
                step_trace_line(
                    p.key.step_seq,
                    p.decode_lanes,
                    p.spill,
                    p.verified,
                    m.wall_us,
                    m.priced,
                    m.phase_us
                )
            );
        }
        let spill_per_window = p.spill as f64 / p.verify_windows.max(1) as f64;
        for o in &p.lanes {
            let Some(policy) = self.lanes.get_mut(&o.epoch).and_then(|l| l.policy.as_mut()) else {
                continue; // released since: nothing to teach
            };
            if m.priced {
                policy.observe_step(p.decode_lanes, p.spill, p.verified, m.wall_us as f32);
            }
            observe_lane(&self.cost, policy, &p, o, m, spill_per_window);
        }
        self.counters.observations_applied += 1;
        Ok(())
    }

    /// Single-rank recovery from a step that failed (a device error, a
    /// cancelled participant): drop the in-flight step, its staged state and
    /// its pending price, forget `epochs` (the poisoned participants) and
    /// return to Idle. Other lanes keep their state: on one card nothing
    /// but the participants' own device state is uncertain, so the mesh-wide
    /// quarantine of [`Self::abort_step`] does not apply. Refused on a mesh
    /// topology (use `abort_step` and quarantine there).
    pub fn discard_step(&mut self, epochs: &[RequestEpoch]) -> Result<(), ProtocolError> {
        if self.own.kind != MeshKind::Single {
            return Err(ProtocolError::Config(
                "discard_step is the single-rank recovery; a mesh quarantines".to_string(),
            ));
        }
        self.step = None;
        self.pending_obs = None;
        self.aborted = None;
        self.phase = StepPhase::Idle;
        for e in epochs {
            self.lanes.remove(e);
        }
        Ok(())
    }
}

impl RankSession {
    /// Single-rank recovery: drop the in-flight step and clear quarantine
    /// (see [`MeshRoot::discard_step`]). Refused unless this rank is a
    /// [`MeshKind::Single`] rank.
    pub fn discard_step(&mut self) -> Result<(), RankError> {
        if self.own.kind != MeshKind::Single {
            return Err(RankError::new(
                self.own.rank,
                "discard_step is the single-rank recovery",
            ));
        }
        self.step = None;
        self.aborted = false;
        Ok(())
    }

    /// Forget a lane without the idle check (a lane poisoned mid-step).
    pub fn forget_lane(&mut self, epoch: &RequestEpoch) {
        self.live.remove(epoch);
    }
}

/// Whether a lane's window touches the head on head owners (a head-free
/// lane or non-spec lane allocates/uses none).
fn lane_needs_head(l: &LanePlan) -> bool {
    l.head != HeadState::Free
}

/// Whether rank `own` runs the head work of lane `l`: it owns a head, the
/// lane's window touches the head, and the lane is replicated or owned by this
/// rank. Every per-lane head check of the protocol and the executors goes
/// through this one rule.
pub(crate) fn heads_lane(own: &RankOwnership, l: &LanePlan) -> bool {
    own.head && lane_needs_head(l) && l.head_rank.map_or(true, |r| r == own.rank)
}

/// Per-rank slots (`max rank + 1`) of a world.
fn rank_slots(world: &[RankOwnership]) -> usize {
    world.iter().map(|w| w.rank + 1).max().unwrap_or(0)
}

fn bump_rank(counts: &mut Vec<usize>, rank: usize) {
    if counts.len() <= rank {
        counts.resize(rank + 1, 0);
    }
    counts[rank] += 1;
}

/// A rank's share of a per-step total: the whole total while no lane is owned
/// (`by_rank` empty), else its own slot.
fn rank_share(total: usize, by_rank: &[usize], rank: usize) -> usize {
    if by_rank.is_empty() {
        total
    } else {
        by_rank.get(rank).copied().unwrap_or(0)
    }
}

/// The ledger's per-rank head Draft calls: empty while no lane of the window
/// is owned, else `calls` (counted per op at the root) padded to every rank.
fn draft_calls_by_rank(world: &[RankOwnership], lanes: &[LanePlan], calls: &[usize]) -> Vec<usize> {
    if !lanes.iter().any(|l| l.head_rank.is_some()) {
        return Vec::new();
    }
    let mut by_rank = calls.to_vec();
    by_rank.resize(rank_slots(world).max(by_rank.len()), 0);
    by_rank
}

/// The per-rank head append rows of a step: `rows[i]` is lane `i`'s catch-up
/// plus decision rows, run by the rank(s) that head it. Empty while no lane is
/// owned.
fn append_rows_by_rank(world: &[RankOwnership], lanes: &[LanePlan], rows: &[usize]) -> Vec<usize> {
    if !lanes.iter().any(|l| l.head_rank.is_some()) {
        return Vec::new();
    }
    let mut by_rank = vec![0usize; rank_slots(world)];
    for w in world {
        by_rank[w.rank] = lanes
            .iter()
            .zip(rows)
            .filter(|(l, _)| heads_lane(w, l))
            .map(|(_, n)| *n)
            .sum();
    }
    by_rank
}

/// The draft-split promotion (pure): when the window has two or more lanes
/// whose head is live, every such lane still replicated gets an owner: the
/// rank (of `owners`, ascending rank ids) holding the fewest lanes, ties to
/// the lower rank, promoting in plan order. `owned[k]` is the number of live
/// lanes `owners[k]` already owns and is updated. A lane keeps its owner for
/// good: owned lanes are never touched.
fn promote_head_owners(owners: &[usize], owned: &mut [usize], plans: &mut [LanePlan]) {
    if owners.len() < 2 || plans.iter().filter(|p| lane_needs_head(p)).count() < 2 {
        return;
    }
    for p in plans.iter_mut() {
        if !lane_needs_head(&*p) || p.head_rank.is_some() {
            continue;
        }
        let k = (0..owners.len())
            .min_by_key(|&k| (owned[k], owners[k]))
            .expect("two or more owners");
        p.head_rank = Some(owners[k]);
        owned[k] += 1;
    }
}

/// A window's final source: a confirmed-copy plan whose first-candidate
/// confirmation missed falls back to the native route (`Native`, with the
/// head's own drafts) or, without a native route, to AR.
fn final_source(l: &LanePlan, confirm: Option<bool>) -> ProposalSource {
    match (&l.kind, l.source) {
        (LaneKind::Forced(_), _) => ProposalSource::None,
        (_, ProposalSource::Copy) if l.copy_confirm && confirm != Some(true) => {
            if l.native_depth > 0 {
                ProposalSource::Native
            } else {
                ProposalSource::None
            }
        }
        (_, source) => source,
    }
}

fn confirm_outcome(l: &LanePlan, confirm: Option<bool>, forced: bool) -> ConfirmOutcome {
    if forced || l.source != ProposalSource::Copy || !l.copy_confirm {
        ConfirmOutcome::NotAsked
    } else if confirm == Some(true) {
        ConfirmOutcome::Confirmed
    } else {
        ConfirmOutcome::Missed
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CancelOutcome {
    /// Released at once (no step in flight over the lane).
    Released,
    /// In a step: output withheld and the lane released at publish.
    Deferred { phase: StepPhase },
}

/// Fold merged evidence into the staged cost model and the lanes' policies.
/// An unpriced price spends probe budget without recording a cost.
///
/// A copy window prices the lane floor's external side
/// ([`LaneSpecPolicy::observe_external_copy`]): the first takeover of a
/// candidate count binds that row count's specialised verify symbols and is
/// observed unpriced (`warm`), exactly as the singleton's
/// `ngram_warm_depths`. A floor verdict that takeovers cost no less per
/// token than AR deactivates the lane's copy source; a retired lane stays
/// retired.
fn apply_evidence(
    cost: &mut LaneCostModel,
    depth_cost: &mut LaneDepthCost,
    staged: &mut HashMap<RequestEpoch, StagedLane>,
    warm: &mut u64,
    p: &PendingObservation,
    m: &MergedCostEvidence,
) {
    if m.priced {
        cost.observe(p.decode_lanes, p.spill, p.verified, m.wall_us as f32);
        depth_cost.observe(p.decode_lanes, p.verified, m.wall_us as f32);
    }
    if lane_cost_trace_enabled() {
        eprintln!(
            "{}",
            step_trace_line(
                p.key.step_seq,
                p.decode_lanes,
                p.spill,
                p.verified,
                m.wall_us,
                m.priced,
                m.phase_us
            )
        );
    }
    let spill_per_window = p.spill as f64 / p.verify_windows.max(1) as f64;
    for o in &p.lanes {
        let Some(sl) = staged.get_mut(&o.epoch) else {
            continue; // released/terminal since: nothing to teach
        };
        let Some(policy) = sl.policy.as_mut() else {
            continue;
        };
        if m.priced {
            policy.observe_step(p.decode_lanes, p.spill, p.verified, m.wall_us as f32);
        }
        if o.source == ProposalSource::Copy {
            let drafts = o.window.drafts_generated;
            let bit = 1u64 << drafts.min(NGRAM_DEPTHS);
            let first_use = *warm & bit == 0;
            *warm |= bit;
            let units = if m.priced && !first_use {
                policy.window_units(cost, p.decode_lanes, drafts, spill_per_window)
            } else {
                f32::NAN
            };
            if policy.observe_external_copy(o.window.committed.len(), units, drafts) {
                if let Some(copy) = sl.copy.as_mut() {
                    copy.active = false;
                }
            }
            continue;
        }
        observe_lane(cost, policy, p, o, m, spill_per_window);
    }
}

/// One lane's floor observation of a finished native or AR window, priced at
/// the cost model's units (NaN when the step's units are not valid).
fn observe_lane(
    cost: &LaneCostModel,
    policy: &mut LaneSpecPolicy,
    p: &PendingObservation,
    o: &PendingLaneObs,
    m: &MergedCostEvidence,
    spill_per_window: f64,
) {
    match o.route {
        LaneRoute::Batched { .. }
            if o.source == ProposalSource::Native && policy.counted_at(p.decode_lanes) =>
        {
            policy.observe_counted(&o.window, p.decode_lanes, p.decode_lanes + p.verified);
        }
        LaneRoute::Batched { k_max } if o.source == ProposalSource::Native => {
            let units = if m.units_valid {
                policy.window_units(
                    cost,
                    p.decode_lanes,
                    o.window.drafts_generated,
                    spill_per_window,
                )
            } else {
                f32::NAN
            };
            policy.observe_batched(&o.window, units, k_max, o.budget);
        }
        LaneRoute::ArSynced => policy.observe_ar_synced(&o.window, o.budget),
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// Rank side
// ---------------------------------------------------------------------------

/// The device-facing participant of one rank (EP rank / PP band). Topology
/// owners implement it over their real stores; the scripted executor in
/// [`scripted`] implements it for CPU tests. Every method is the rank's
/// replay of a root message: none chooses a route, depth, proposal,
/// acceptance or RNG draw.
pub trait LaneMeshExecutor {
    fn ownership(&self) -> RankOwnership;

    /// Mirror an admission (identity only).
    fn admit_lane(&mut self, admit: &LaneAdmit) -> Result<(), RankError>;
    fn release_lane(&mut self, epoch: &RequestEpoch) -> Result<(), RankError>;

    /// `begin_window`: validate keys/capacity/ownership, allocate/map and
    /// reserve tickets where owned, **before any collective**.
    fn begin_window(&mut self, start: &WindowStart) -> RankReady;
    /// Unwind a `begin_window` whose step the root rejected before any
    /// device work (another rank refused). Releases reservations; the rank
    /// stays usable.
    fn reject_window(&mut self, key: &MeshStepKey);

    /// Head owners only.
    fn run_draft_round(&mut self, round: &DraftRound) -> Result<RankDraftResult, RankError>;
    /// Every target owner.
    fn run_verify(&mut self, plan: &VerifyPlan) -> Result<RankVerifyResult, RankError>;
    /// Repair/truncate owned target and head state to the decision. Any
    /// error poisons the step.
    fn prepare_commit(&mut self, decision: &CommitDecision) -> Result<PreparedReceipt, RankError>;
    /// Consume validated tickets and mirror decision metadata. Infallible:
    /// no fallible GPU operation exists past the all-prepared boundary.
    fn publish_commit(&mut self, decision: &CommitDecision);
    /// Idempotent: wake every participant/barrier, quarantine.
    fn abort_step(&mut self, key: &MeshStepKey, phase: StepPhase, reason: &str);
    /// This rank's evidence for a finished step.
    fn evidence(&mut self, key: &MeshStepKey) -> Option<RankCostEvidence>;
}

/// The rank-side phase/ownership reducer. Executors embed it so the
/// validation of every root message (key, order, ownership, digests) is
/// written once.
pub struct RankSession {
    own: RankOwnership,
    live: HashMap<RequestEpoch, u64>,
    next_ticket: u64,
    step: Option<RankStep>,
    aborted: bool,
}

struct RankStep {
    start: WindowStart,
    phase: StepPhase,
    tickets: Vec<LaneTickets>,
    round: u32,
    next_pos: Vec<usize>,
    verify: Option<VerifyPlan>,
    decision: Option<CommitDecision>,
    head_calls: usize,
}

impl RankSession {
    pub fn new(own: RankOwnership) -> Self {
        Self {
            own,
            live: HashMap::new(),
            next_ticket: 1,
            step: None,
            aborted: false,
        }
    }

    pub fn ownership(&self) -> RankOwnership {
        self.own
    }

    pub fn phase(&self) -> StepPhase {
        if self.aborted {
            StepPhase::Aborted
        } else {
            self.step.as_ref().map_or(StepPhase::Idle, |s| s.phase)
        }
    }

    pub fn is_quarantined(&self) -> bool {
        self.aborted
    }

    pub fn admit(&mut self, a: &LaneAdmit) -> Result<(), RankError> {
        if self.aborted || self.step.is_some() {
            return Err(RankError::new(
                self.own.rank,
                "admit_lane: rank busy or quarantined",
            ));
        }
        if self.live.insert(a.epoch, a.lane_generation).is_some() {
            return Err(RankError::new(
                self.own.rank,
                "admit_lane: epoch already live",
            ));
        }
        Ok(())
    }

    pub fn release(&mut self, epoch: &RequestEpoch) -> Result<(), RankError> {
        if self.step.is_some() {
            return Err(RankError::new(
                self.own.rank,
                "release_lane: step in flight",
            ));
        }
        self.live
            .remove(epoch)
            .map(|_| ())
            .ok_or_else(|| RankError::new(self.own.rank, "release_lane: unknown epoch"))
    }

    /// Validate a window start. `capacity` is the rank's own preflight
    /// (mapping/allocation) outcome. On success reserves one ticket per
    /// owned slot of every lane.
    pub fn begin(&mut self, start: &WindowStart, capacity: Result<(), String>) -> RankReady {
        let rank = self.own.rank;
        let reject = |reason: String| RankReady {
            key: start.key.clone(),
            rank,
            start_digest: start.digest,
            status: ReadyStatus::Rejected { reason },
        };
        if self.aborted {
            return reject("rank is quarantined".into());
        }
        if self.step.is_some() {
            return reject("previous step not finished".into());
        }
        if start.key.lanes.len() != start.lanes.len()
            || start
                .lanes
                .iter()
                .zip(&start.key.lanes)
                .any(|(l, k)| l.key != *k)
        {
            return reject("plan lanes do not match the step key".into());
        }
        let digest = start_digest(&start.key, &start.lanes, &start.budgets, &start.stage);
        if digest != start.digest {
            return reject("plan digest mismatch".into());
        }
        for l in &start.lanes {
            match self.live.get(&l.key.request_epoch) {
                None => return reject(format!("stale or unknown epoch {:?}", l.key.request_epoch)),
                Some(g) if *g != l.key.lane_generation => {
                    return reject(format!(
                        "stale lane generation for {:?}",
                        l.key.request_epoch
                    ))
                }
                _ => {}
            }
            if l.max_rows() > start.budgets.verify_rows_per_lane {
                return reject("lane rows exceed the admitted verify width".into());
            }
            if l.head_rank.is_some() && self.own.kind != MeshKind::Ep {
                return reject("an owned head lane outside an EP mesh".into());
            }
        }
        if let Err(e) = capacity {
            return reject(e);
        }
        let mut tickets = Vec::with_capacity(start.lanes.len());
        for l in &start.lanes {
            let mut take = || {
                let t = TicketId(self.next_ticket);
                self.next_ticket += 1;
                t
            };
            tickets.push(LaneTickets {
                key: l.key,
                target: self.own.target.then(&mut take),
                head: heads_lane(&self.own, l).then(&mut take),
            });
        }
        let ready = RankReady {
            key: start.key.clone(),
            rank,
            start_digest: start.digest,
            status: ReadyStatus::Ready {
                tickets: tickets.clone(),
            },
        };
        self.step = Some(RankStep {
            next_pos: start.lanes.iter().map(|l| l.position).collect(),
            start: start.clone(),
            phase: StepPhase::Armed,
            tickets,
            round: 0,
            verify: None,
            decision: None,
            head_calls: 0,
        });
        ready
    }

    pub fn reject(&mut self, key: &MeshStepKey) {
        if matches!(&self.step, Some(s) if s.phase == StepPhase::Armed && s.start.key == *key) {
            self.step = None;
        }
    }

    fn step_for(
        &mut self,
        key: &MeshStepKey,
        want: StepPhase,
        op: &str,
    ) -> Result<&mut RankStep, RankError> {
        let rank = self.own.rank;
        if self.aborted {
            return Err(RankError::new(rank, format!("{op}: rank is quarantined")));
        }
        match self.step.as_mut() {
            Some(s) if s.start.key == *key && s.phase == want => Ok(s),
            Some(s) if s.start.key != *key => {
                Err(RankError::new(rank, format!("{op}: stale step key")))
            }
            Some(s) => Err(RankError::new(
                rank,
                format!("{op}: phase {:?}, expected {want:?}", s.phase),
            )),
            None => Err(RankError::new(rank, format!("{op}: no step begun"))),
        }
    }

    /// Validate a head round: the rank must own the head, rounds are
    /// consecutive, every op continues a lane at the next position. Returns
    /// the ack with `proposals: None`; a sampler owner attaches its own.
    pub fn on_draft_round(&mut self, round: &DraftRound) -> Result<RankDraftResult, RankError> {
        let rank = self.own.rank;
        let own = self.own;
        let own_kind = own.kind;
        if !self.own.head {
            return Err(RankError::new(
                rank,
                "draft round on a rank without the head",
            ));
        }
        let s = self.step_for(&round.key, StepPhase::Armed, "draft round")?;
        if round.round != s.round {
            return Err(RankError::new(rank, "draft round out of order"));
        }
        // The owed-row catch-ups are exactly the plan's, in round 0 only.
        let want_catch_up: Vec<(LaneWindowKey, CatchUp)> = if round.round == 0 {
            s.start
                .lanes
                .iter()
                .filter_map(|l| l.catch_up.clone().map(|c| (l.key, c)))
                .collect()
        } else {
            Vec::new()
        };
        if round.catch_up != want_catch_up {
            return Err(RankError::new(
                rank,
                "owed head rows differ from the planned catch-up",
            ));
        }
        if round.vocab_shard {
            if let Some(why) = draft_vocab_shard_refusal(own_kind, &round.ops, &s.start.lanes) {
                return Err(RankError::new(rank, why));
            }
        }
        // Every op is validated (the rank tracks the plan's positions for the
        // lanes it does not head too); only the ops of the lanes this rank
        // heads execute here: every replicated op and its own lanes' ops.
        let (mut executed, mut replicated, mut owned) = (0usize, 0usize, 0usize);
        for op in &round.ops {
            let Some(i) = s.start.lanes.iter().position(|l| l.key == op.key) else {
                return Err(RankError::new(rank, "draft op for a lane outside the plan"));
            };
            let l = &s.start.lanes[i];
            let drafts_head = l.source == ProposalSource::Native
                || (l.source == ProposalSource::Copy && l.copy_confirm);
            if !drafts_head || op.position != s.next_pos[i] {
                return Err(RankError::new(
                    rank,
                    "draft op position/source disagrees with the plan",
                ));
            }
            if op.position == l.position && op.input != l.seed {
                return Err(RankError::new(
                    rank,
                    "first draft input is not the planned seed",
                ));
            }
            if !lane_needs_head(l) {
                return Err(RankError::new(
                    rank,
                    "draft op for a lane without a live head",
                ));
            }
            if heads_lane(&own, l) {
                executed += 1;
                if l.head_rank.is_some() {
                    owned += 1;
                } else {
                    replicated += 1;
                }
            }
            s.next_pos[i] += 1;
        }
        if owned > 0 && replicated > 0 {
            return Err(RankError::new(
                rank,
                "a draft round mixes owned and replicated head lanes on one rank",
            ));
        }
        let catch_up_rows: usize = round
            .catch_up
            .iter()
            .filter(|(key, _)| {
                s.start
                    .lanes
                    .iter()
                    .find(|l| l.key == *key)
                    .is_some_and(|l| heads_lane(&own, l))
            })
            .map(|(_, c)| c.tokens.len())
            .sum();
        s.round += 1;
        s.head_calls += executed;
        Ok(RankDraftResult {
            key: round.key.clone(),
            round: round.round,
            rank,
            ops_executed: executed,
            head_gathers: replicated,
            catch_up_rows,
            proposals: None,
        })
    }

    /// Validate the sealed verify against the plan and this rank's
    /// ownership; returns the state-position/ledger receipt (no sampler
    /// output; a sampler owner attaches its own).
    pub fn on_verify(&mut self, plan: &VerifyPlan) -> Result<RankVerifyResult, RankError> {
        let rank = self.own.rank;
        if !self.own.target {
            return Err(RankError::new(
                rank,
                "verify on a rank without target state",
            ));
        }
        let own_head = self.own.head;
        let own_kind = self.own.kind;
        let s = self.step_for(&plan.key, StepPhase::Armed, "verify")?;
        if plan.lanes.len() != s.start.lanes.len()
            || plan.lanes.iter().zip(&s.start.lanes).any(|(v, l)| {
                v.key != l.key
                    || v.position != l.position
                    || v.rows.first() != Some(&l.seed)
                    || v.rows.len() > l.max_rows()
            })
        {
            return Err(RankError::new(
                rank,
                "verify plan departs from the window start",
            ));
        }
        if plan
            .lanes
            .iter()
            .any(|l| l.rows.is_empty() || l.rows.len() > LANE_MAX_ROWS)
        {
            return Err(RankError::new(
                rank,
                "verify lane outside the row-exact width",
            ));
        }
        if own_head
            && s.head_calls
                != rank_share(
                    plan.ledger.head_draft_calls,
                    &plan.ledger.head_draft_calls_by_rank,
                    rank,
                )
        {
            return Err(RankError::new(
                rank,
                "head call count differs from the ledger",
            ));
        }
        if plan.vocab_shard {
            if let Some(why) = vocab_shard_refusal(own_kind, &s.start.lanes, &plan.samples) {
                return Err(RankError::new(rank, why));
            }
        }
        s.verify = Some(plan.clone());
        s.phase = StepPhase::Verified;
        Ok(RankVerifyResult {
            key: plan.key.clone(),
            rank,
            plan_digest: plan.digest,
            lane_ends: plan
                .lanes
                .iter()
                .map(|l| (l.key, l.position + l.rows.len()))
                .collect(),
            ledger: plan.ledger.clone(),
            sampler: None,
        })
    }

    /// Validate a decision and produce the receipt: this rank restored its
    /// *own* state to the decision's positions under its reserved tickets.
    pub fn on_prepare(&mut self, decision: &CommitDecision) -> Result<PreparedReceipt, RankError> {
        let rank = self.own.rank;
        let own = self.own;
        let s = self.step_for(&decision.key, StepPhase::Verified, "prepare")?;
        if decision.lanes.len() != s.start.lanes.len()
            || decision_digest(&decision.key, &decision.lanes) != decision.digest
        {
            return Err(RankError::new(rank, "decision digest mismatch"));
        }
        let verify = s.verify.as_ref().expect("verified");
        let mut lanes = Vec::with_capacity(decision.lanes.len());
        for (((d, l), v), t) in decision
            .lanes
            .iter()
            .zip(&s.start.lanes)
            .zip(&verify.lanes)
            .zip(&s.tickets)
        {
            if d.key != l.key
                || d.consumed_rows == 0
                || d.consumed_rows > v.rows.len()
                || d.target_end != l.position + d.consumed_rows
                || d.pending_hidden_row + 1 != d.consumed_rows
            {
                return Err(RankError::new(
                    rank,
                    "decision departs from the sealed rows",
                ));
            }
            // The head schedule must be one the plan allows: nothing on a
            // head-free lane, no owed flush without a lagging head (or after
            // the plan's own catch-up), retained rows are all or none.
            let append = d.head_append;
            let lag_possible = matches!(l.head, HeadState::Lag { .. }) && l.catch_up.is_none();
            let schedule_ok = if l.head == HeadState::Free {
                append == HeadAppend::default() && d.head_end == HeadEnd::Free
            } else {
                (append.retained == 0 || append.retained == d.consumed_rows)
                    && (lag_possible || append.owed == 0)
            };
            if !schedule_ok {
                return Err(RankError::new(
                    rank,
                    "decision head schedule departs from the plan",
                ));
            }
            let heads = heads_lane(&own, l);
            lanes.push(PreparedLane {
                key: d.key,
                target_end: own.target.then_some(d.target_end),
                head_end: heads.then_some(d.head_end),
                head_append: heads.then_some(append),
                tickets: *t,
            });
        }
        let head_append_rows = decision
            .lanes
            .iter()
            .zip(&s.start.lanes)
            .filter(|(_, l)| heads_lane(&own, l))
            .map(|(d, l)| l.catch_up.as_ref().map_or(0, |c| c.tokens.len()) + d.head_append.total())
            .sum();
        s.decision = Some(decision.clone());
        s.phase = StepPhase::Prepared;
        Ok(PreparedReceipt {
            key: decision.key.clone(),
            rank,
            decision_digest: decision.digest,
            lanes,
            head_append_rows,
        })
    }

    /// Consume the tickets and mirror metadata; the step ends.
    pub fn on_publish(&mut self, decision: &CommitDecision) {
        if self.aborted {
            return;
        }
        if matches!(&self.step, Some(s) if s.phase == StepPhase::Prepared && s.decision.as_ref() == Some(decision))
        {
            self.step = None;
        }
    }

    /// Idempotent abort: the rank is quarantined and drops the step.
    pub fn on_abort(&mut self) {
        self.aborted = true;
        self.step = None;
    }

    /// The expected per-rank draft-call count of the begun step (for the
    /// executor's own ledger).
    pub fn head_calls(&self) -> usize {
        self.step.as_ref().map_or(0, |s| s.head_calls)
    }
}

// ---------------------------------------------------------------------------
// Reference driver
// ---------------------------------------------------------------------------

fn abort_all(
    root: &mut MeshRoot,
    ranks: &mut [&mut dyn LaneMeshExecutor],
    reason: &str,
) -> ProtocolError {
    let key = root.step.as_ref().map(|s| s.start.key.clone());
    let phase = root.phase;
    let record = match root.abort_step(key.as_ref(), phase, reason) {
        Ok(r) => r,
        Err(e) => return e,
    };
    let abort_key = record.key.clone().or(key);
    for r in ranks.iter_mut() {
        if let Some(k) = &abort_key {
            r.abort_step(k, record.phase, &record.reason);
        }
    }
    ProtocolError::Aborted(record)
}

/// Run one complete mesh step in the protocol's message order against
/// `ranks` (dispatched serially here; topology owners dispatch each phase to
/// all ranks concurrently, but in this order with the same messages).
///
/// Any rank error or reducer-detected violation aborts the root and every
/// rank (one record, quarantine); a preflight rejection unwinds without
/// quarantine.
pub fn run_mesh_step(
    root: &mut MeshRoot,
    ranks: &mut [&mut dyn LaneMeshExecutor],
    prior_evidence: Option<&MergedCostEvidence>,
    requests: &[LaneRequest],
    budgets: &WindowBudgets,
    rule: &mut dyn AcceptRule,
) -> Result<StepOutput, ProtocolError> {
    let start = root.plan_window(prior_evidence, requests, budgets)?;
    let ready: Vec<RankReady> = ranks.iter_mut().map(|r| r.begin_window(&start)).collect();
    match root.collect_ready(&ready) {
        Ok(()) => {}
        Err(ProtocolError::Preflight(v)) => {
            for r in ranks.iter_mut() {
                r.reject_window(&start.key);
            }
            return Err(ProtocolError::Preflight(v));
        }
        Err(e) => return Err(abort_all_after(root, ranks, e)),
    }
    loop {
        let round = match root.next_draft_round() {
            Ok(Some(r)) => r,
            Ok(None) => break,
            Err(e) => return Err(abort_all_after(root, ranks, e)),
        };
        let mut results = Vec::new();
        for r in ranks.iter_mut().filter(|r| r.ownership().head) {
            match r.run_draft_round(&round) {
                Ok(x) => results.push(x),
                Err(e) => {
                    return Err(abort_all(
                        root,
                        ranks,
                        &format!("rank {}: {}", e.rank, e.reason),
                    ))
                }
            }
        }
        if let Err(e) = root.collect_draft_with(&round, &results, rule) {
            return Err(abort_all_after(root, ranks, e));
        }
    }
    let plan = match root.seal_verify_with(rule) {
        Ok(p) => p,
        Err(e) => return Err(abort_all_after(root, ranks, e)),
    };
    let mut results = Vec::new();
    for r in ranks.iter_mut().filter(|r| r.ownership().target) {
        match r.run_verify(&plan) {
            Ok(x) => results.push(x),
            Err(e) => {
                return Err(abort_all(
                    root,
                    ranks,
                    &format!("rank {}: {}", e.rank, e.reason),
                ))
            }
        }
    }
    if let Err(e) = root.collect_verify(&results) {
        return Err(abort_all_after(root, ranks, e));
    }
    let decision = match root.decide_commit(rule) {
        Ok(d) => d,
        Err(e) => return Err(abort_all_after(root, ranks, e)),
    };
    let mut receipts = Vec::new();
    for r in ranks.iter_mut() {
        match r.prepare_commit(&decision) {
            Ok(x) => receipts.push(x),
            Err(e) => {
                return Err(abort_all(
                    root,
                    ranks,
                    &format!("rank {}: {}", e.rank, e.reason),
                ))
            }
        }
    }
    if let Err(e) = root.collect_prepared(&receipts) {
        return Err(abort_all_after(root, ranks, e));
    }
    let out = root.publish_commit()?;
    rule.on_publish(&out);
    for r in ranks.iter_mut() {
        r.publish_commit(&decision);
    }
    Ok(out)
}

/// The reducer already recorded the abort for rank-originated violations;
/// make the ranks follow. A pure caller-bug error is returned as is.
fn abort_all_after(
    root: &mut MeshRoot,
    ranks: &mut [&mut dyn LaneMeshExecutor],
    error: ProtocolError,
) -> ProtocolError {
    if let ProtocolError::Aborted(record) = &error {
        if let Some(k) = record.key.clone() {
            for r in ranks.iter_mut() {
                r.abort_step(&k, record.phase, &record.reason);
            }
        }
        return error;
    }
    let reason = error.to_string();
    abort_all(root, ranks, &reason)
}

// ---------------------------------------------------------------------------
// Scripted executor (CPU tests; reusable by S3/S5 tests)
// ---------------------------------------------------------------------------

#[cfg(test)]
pub(crate) mod scripted {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    /// What the model "does" for one lane window.
    #[derive(Clone, Debug, Default)]
    pub struct WindowScript {
        /// Head proposals in draft order (native source).
        pub drafts: Vec<u32>,
        /// Per-row target picks (`rows` long).
        pub picks: Vec<u32>,
        /// Head's `keep_going` per draft step (default `true`).
        pub keep_going: Vec<bool>,
        /// Head step `j` drafted a token that the singleton rule drops
        /// (default `false`).
        pub drop_last: Vec<bool>,
    }

    #[derive(Clone, Debug, Default)]
    pub struct Script {
        /// Keyed by `(request_tag, window_seq)`.
        pub windows: HashMap<(u64, u64), WindowScript>,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum FailAt {
        Begin,
        Draft(u32),
        Verify,
        Prepare,
    }

    /// One logged call, comparable across ranks.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub enum Call {
        Begin(u64),
        /// Owed head rows appended before the round's ops: `(lane, from, rows)`.
        CatchUp(Vec<(LaneWindowKey, usize, usize)>),
        Draft(u32, Vec<(LaneWindowKey, usize, u32)>),
        Verify(u64, Vec<Vec<u32>>, Vec<RowGroup>),
        Prepare(u64),
        /// A head owner's repair schedule: `(lane, head end, appended rows)`.
        HeadRepair(Vec<(LaneWindowKey, HeadEnd, HeadAppend)>),
        Publish(u64),
        Abort(String),
    }

    pub struct ScriptedExecutor {
        pub session: RankSession,
        pub script: Rc<RefCell<Script>>,
        pub calls: Vec<Call>,
        pub fail_at: Option<FailAt>,
        /// Differing local timing per rank (µs added to every phase).
        pub skew_us: f32,
        /// A misbehaving follower attempts to return proposals/picks.
        pub rogue_sampler_output: bool,
        pub counts: HashMap<MeshStepKey, OpCounts>,
        pub aborts: Vec<String>,
        pub published: Vec<u64>,
        pub capacity_error: Option<String>,
        draft_idx: HashMap<LaneWindowKey, usize>,
        pub evidence_unpriced: bool,
        /// The planned lanes of the begun window (for `device_reads`).
        plans: HashMap<LaneWindowKey, LanePlan>,
        /// Produce the proposals' candidate read exactly as a device rank
        /// does: `Some` iff [`LanePlan::wants_candidate_read`].
        pub device_reads: bool,
    }

    impl ScriptedExecutor {
        pub fn new(own: RankOwnership, script: Rc<RefCell<Script>>) -> Self {
            Self {
                session: RankSession::new(own),
                script,
                calls: Vec::new(),
                fail_at: None,
                skew_us: 0.0,
                rogue_sampler_output: false,
                counts: HashMap::new(),
                aborts: Vec::new(),
                published: Vec::new(),
                capacity_error: None,
                draft_idx: HashMap::new(),
                evidence_unpriced: false,
                plans: HashMap::new(),
                device_reads: false,
            }
        }

        fn window(&self, k: &LaneWindowKey) -> WindowScript {
            self.script
                .borrow()
                .windows
                .get(&(k.request_epoch.request_tag, k.window_seq))
                .cloned()
                .unwrap_or_default()
        }

        fn rank(&self) -> usize {
            self.session.ownership().rank
        }
    }

    impl LaneMeshExecutor for ScriptedExecutor {
        fn ownership(&self) -> RankOwnership {
            self.session.ownership()
        }

        fn admit_lane(&mut self, admit: &LaneAdmit) -> Result<(), RankError> {
            self.session.admit(admit)
        }

        fn release_lane(&mut self, epoch: &RequestEpoch) -> Result<(), RankError> {
            self.session.release(epoch)
        }

        fn begin_window(&mut self, start: &WindowStart) -> RankReady {
            self.calls.push(Call::Begin(start.key.step_seq));
            self.draft_idx.clear();
            self.plans = start.lanes.iter().map(|l| (l.key, l.clone())).collect();
            let cap = if self.fail_at == Some(FailAt::Begin) {
                Err("scripted capacity failure".to_string())
            } else {
                self.capacity_error.clone().map_or(Ok(()), Err)
            };
            self.session.begin(start, cap)
        }

        fn reject_window(&mut self, key: &MeshStepKey) {
            self.session.reject(key);
        }

        fn run_draft_round(&mut self, round: &DraftRound) -> Result<RankDraftResult, RankError> {
            let own = self.ownership();
            // This rank runs the catch-ups and ops of the lanes it heads.
            let heads = |plans: &HashMap<LaneWindowKey, LanePlan>, k: &LaneWindowKey| {
                plans.get(k).is_some_and(|l| heads_lane(&own, l))
            };
            let catch_up: Vec<(LaneWindowKey, usize, usize)> = round
                .catch_up
                .iter()
                .filter(|(k, _)| heads(&self.plans, k))
                .map(|(k, c)| (*k, c.from, c.tokens.len()))
                .collect();
            if !catch_up.is_empty() {
                self.calls.push(Call::CatchUp(catch_up));
            }
            self.calls.push(Call::Draft(
                round.round,
                round
                    .ops
                    .iter()
                    .filter(|o| heads(&self.plans, &o.key))
                    .map(|o| (o.key, o.position, o.input))
                    .collect(),
            ));
            if self.fail_at == Some(FailAt::Draft(round.round)) {
                return Err(RankError::new(self.rank(), "scripted head failure"));
            }
            let mut res = self.session.on_draft_round(round)?;
            let mut props = Vec::new();
            for op in &round.ops {
                // An op is answered by its lane's owner, or by the sampler
                // owner for a replicated lane (a rogue follower answers all).
                let answers = self.rogue_sampler_output
                    || match self.plans.get(&op.key).and_then(|l| l.head_rank) {
                        Some(r) => r == own.rank,
                        None => own.sampler,
                    };
                if !answers {
                    continue;
                }
                let w = self.window(&op.key);
                let j = *self
                    .draft_idx
                    .entry(op.key)
                    .and_modify(|j| *j += 1)
                    .or_insert(0);
                let token = *w
                    .drafts
                    .get(j)
                    .ok_or_else(|| RankError::new(self.rank(), "script exhausted"))?;
                props.push(DraftProposal {
                    key: op.key,
                    token,
                    keep_going: w.keep_going.get(j).copied().unwrap_or(true),
                    drop_last: w.drop_last.get(j).copied().unwrap_or(false),
                    read: (self.device_reads
                        && self
                            .plans
                            .get(&op.key)
                            .is_some_and(LanePlan::wants_candidate_read))
                    .then(|| crate::sampled_lane::DraftRead::Candidates(vec![(token, 0.0)])),
                });
            }
            if !props.is_empty() {
                res.proposals = Some(props);
            }
            let key = round.key.clone();
            let n = res.ops_executed;
            let e = self.counts.entry(key).or_default();
            e.head_draft_calls += n;
            Ok(res)
        }

        fn run_verify(&mut self, plan: &VerifyPlan) -> Result<RankVerifyResult, RankError> {
            self.calls.push(Call::Verify(
                plan.key.step_seq,
                plan.lanes.iter().map(|l| l.rows.clone()).collect(),
                plan.groups.clone(),
            ));
            if self.fail_at == Some(FailAt::Verify) {
                return Err(RankError::new(
                    self.rank(),
                    "scripted target/gather failure",
                ));
            }
            let mut res = self.session.on_verify(plan)?;
            let own = self.ownership();
            if own.sampler || self.rogue_sampler_output {
                let mut picks = Vec::new();
                for l in &plan.lanes {
                    let w = self.window(&l.key);
                    if w.picks.len() < l.rows.len() {
                        return Err(RankError::new(self.rank(), "script has too few picks"));
                    }
                    picks.push((l.key, w.picks[..l.rows.len()].to_vec()));
                }
                res.sampler = Some(SamplerOutput::picks_only(picks));
            }
            let c = self.counts.entry(plan.key.clone()).or_default();
            c.row_groups = plan.ledger.row_groups;
            c.wide_groups = plan.ledger.wide_groups;
            c.target_exchanges = plan.ledger.target_exchanges;
            if own.kind == MeshKind::Pp {
                // PP2: one boundary; F32 streams of width 10240.
                c.edge_count = plan.ledger.microbatches;
                c.edge_bytes = plan.total_rows() as u64 * 10240 * 4;
            }
            Ok(res)
        }

        fn prepare_commit(
            &mut self,
            decision: &CommitDecision,
        ) -> Result<PreparedReceipt, RankError> {
            self.calls.push(Call::Prepare(decision.key.step_seq));
            if self.fail_at == Some(FailAt::Prepare) {
                return Err(RankError::new(self.rank(), "scripted repair failure"));
            }
            let r = self.session.on_prepare(decision)?;
            let c = self.counts.entry(decision.key.clone()).or_default();
            c.head_append_rows = r.head_append_rows;
            c.drafts_generated = decision.lanes.iter().map(|l| l.source.offered).sum();
            c.accepted = decision.lanes.iter().map(|l| l.source.accepted).sum();
            c.consumed_rows = decision.lanes.iter().map(|l| l.consumed_rows).sum();
            if self.ownership().head {
                self.calls.push(Call::HeadRepair(
                    r.lanes
                        .iter()
                        .filter_map(|l| Some((l.key, l.head_end?, l.head_append?)))
                        .collect(),
                ));
            }
            Ok(r)
        }

        fn publish_commit(&mut self, decision: &CommitDecision) {
            self.calls.push(Call::Publish(decision.key.step_seq));
            self.published.push(decision.key.step_seq);
            self.session.on_publish(decision);
        }

        fn abort_step(&mut self, _key: &MeshStepKey, _phase: StepPhase, reason: &str) {
            if !self.session.is_quarantined() {
                self.calls.push(Call::Abort(reason.to_string()));
            }
            self.aborts.push(reason.to_string());
            self.session.on_abort();
        }

        fn evidence(&mut self, key: &MeshStepKey) -> Option<RankCostEvidence> {
            let counts = *self.counts.get(key)?;
            let skew = self.skew_us;
            Some(RankCostEvidence {
                key: key.clone(),
                rank: self.rank(),
                completed: StepPhase::Published,
                phases: vec![PhaseTiming {
                    phase: TimedPhase::Verify,
                    us: 1000.0 + skew,
                    synchronized: true,
                }],
                nodes: Vec::new(),
                counts,
                unpriced: self.evidence_unpriced,
            })
        }
    }
}

// ---------------------------------------------------------------------------
// Tests (DESIGN §10.1 bullets 1-4, 5 (host half), 7)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::scripted::*;
    use super::*;
    use crate::gpu_forward_lanes::row_group_count;
    use hipfire_runtime::spec_sampling::SpecRng;
    use std::cell::RefCell;
    use std::rc::Rc;
    /// Seeded and unseeded sampled requests can share wide eligibility but not row-exact class.
    #[test]
    fn verify_exactness_uses_request_class_not_wide_eligibility() {
        use hipfire_config::LaneRowExact::GreedySeeded;
        use hipfire_runtime::batch_exact::{LanePhase, RequestClass};

        let mut mesh = Mesh::new(MeshKind::Single, false);
        let seeded_epoch = mesh.admit(1, 10, 7, None, None);
        let unseeded_epoch = mesh.admit(2, 10, 7, None, None);
        let requests = [
            LaneRequest {
                epoch: seeded_epoch,
                remaining: 1,
                context_left: 1,
                forced: None,
                sampling: SamplingMode::NaiveSampled,
                request_class: RequestClass::SeededSampled,
                wide_verify: false,
            },
            LaneRequest {
                epoch: unseeded_epoch,
                remaining: 1,
                context_left: 1,
                forced: None,
                sampling: SamplingMode::NaiveSampled,
                request_class: RequestClass::UnseededSampled,
                wide_verify: false,
            },
        ];
        let budgets = budgets(LabRoutes::Batched, 3);
        mesh.s_plan(None, &requests, &budgets).unwrap();
        mesh.s_ready().unwrap();
        mesh.s_draft().unwrap();
        let verify = mesh
            .root
            .seal_verify_with_mode(&mut GreedyRule, GreedySeeded)
            .unwrap();
        assert_eq!(
            verify
                .lanes
                .iter()
                .map(|lane| lane.exact)
                .collect::<Vec<_>>(),
            vec![true, false]
        );
        assert!(lane_phase_row_exact(
            GreedySeeded,
            LanePhase::Verify,
            16,
            RequestClass::SeededSampled,
        ));
        assert!(!lane_phase_row_exact(
            GreedySeeded,
            LanePhase::Verify,
            16,
            RequestClass::UnseededSampled,
        ));
    }

    /// A C8 / C4 MTP burst of K = 1, 2, 3 (16 / 24 / 32 rows at 8 lanes, 8 / 12 / 16 at 4): the
    /// row-exact class runs `ceil(rows / 8)` serial <=8-row MoE group passes (today), the wide class
    /// ONE group over every lane row at the default 32-row cap, and the cap splits whole lanes
    /// above it (K = 7 at 8 lanes = 64 rows needs a 64 cap, which the owner-assign limit of 51 rows
    /// refuses: two groups at 51..=63).
    #[test]
    fn a_wide_k1_k2_k3_burst_is_one_moe_group_over_all_lane_rows() {
        for lanes in [4usize, 8] {
            for k in 1usize..=3 {
                let per_lane = k + 1;
                let rows = vec![per_lane; lanes];
                let total = lanes * per_lane;
                let exact = pack_classed_row_groups_with_cap(&rows, &vec![false; lanes], 32);
                // Whole lanes pack up to 8 rows per group: at least ceil(rows / 8) serial passes, and
                // more than one whenever the burst exceeds 8 rows.
                assert!(exact.len() >= total.div_ceil(LANE_MAX_ROWS));
                assert!(total <= LANE_MAX_ROWS || exact.len() > 1);
                assert!(exact.iter().all(|g| !g.wide && g.rows <= LANE_MAX_ROWS));
                assert_eq!(exact.iter().map(|g| g.rows).sum::<usize>(), total);
                let wide = pack_classed_row_groups_with_cap(&rows, &vec![true; lanes], 32);
                assert_eq!(wide.len(), 1, "K={k} lanes={lanes} rows={total}");
                assert!(wide[0].wide && wide[0].rows == total && wide[0].lanes == lanes);
            }
        }
        // 8 lanes x K = 5 (48 rows): one group at a 48..=51 cap, two at 32.
        let rows = vec![6usize; 8];
        assert_eq!(
            pack_classed_row_groups_with_cap(&rows, &[true; 8], 48).len(),
            1
        );
        assert_eq!(
            pack_classed_row_groups_with_cap(&rows, &[true; 8], 32).len(),
            2
        );
        // 8 lanes x K = 7 (64 rows) is one group only at a cap of 64.
        let rows = vec![8usize; 8];
        assert_eq!(
            pack_classed_row_groups_with_cap(&rows, &[true; 8], 64).len(),
            1
        );
        assert_eq!(
            pack_classed_row_groups_with_cap(&rows, &[true; 8], 51).len(),
            2
        );
    }

    fn epoch(tag: u64) -> RequestEpoch {
        RequestEpoch {
            request_tag: tag,
            owner_generation: 1,
        }
    }

    fn world(kind: MeshKind) -> Vec<RankOwnership> {
        match kind {
            MeshKind::Single => vec![RankOwnership::single()],
            MeshKind::Ep => vec![RankOwnership::ep(0), RankOwnership::ep(1)],
            // The output band (root) is rank 1 on purpose: device/layer
            // order is not identity.
            MeshKind::Pp => vec![RankOwnership::pp(0, false), RankOwnership::pp(1, true)],
        }
    }

    fn budgets(lab: LabRoutes, k: usize) -> WindowBudgets {
        WindowBudgets {
            max_lanes: 8,
            verify_rows_per_lane: k + 1,
            max_rows: 8 * (k + 1),
            copy_take_cap: 7,
            lab,
            pp_microbatch_lanes: None,
            head_lag_rows: 4,
        }
    }

    fn req(tag: u64, remaining: usize) -> LaneRequest {
        LaneRequest {
            wide_verify: false,
            epoch: epoch(tag),
            remaining,
            context_left: 10_000,
            forced: None,
            sampling: SamplingMode::Greedy,
            request_class: RequestClass::Greedy,
        }
    }

    fn interval() -> ControllerInterval {
        ControllerInterval {
            wall_us: 50_000.0,
            prefill_ran: false,
        }
    }

    struct Mesh {
        root: MeshRoot,
        ranks: Vec<ScriptedExecutor>,
        script: Rc<RefCell<Script>>,
        start: Option<WindowStart>,
        verify: Option<VerifyPlan>,
        decision: Option<CommitDecision>,
        ready: Vec<RankReady>,
        verify_results: Vec<RankVerifyResult>,
        receipts: Vec<PreparedReceipt>,
    }

    impl Mesh {
        fn new(kind: MeshKind, floor: bool) -> Self {
            Self::new_with(kind, floor, None)
        }

        fn new_with(kind: MeshKind, floor: bool, copy: Option<NgramModConfig>) -> Self {
            Self::new_staged(kind, floor, copy, 48, LaneAllRowsRule::never())
        }

        /// A mesh whose root plans `moe_layers` gathered layers per call under `all_rows`.
        fn new_staged(
            kind: MeshKind,
            floor: bool,
            copy: Option<NgramModConfig>,
            moe_layers: usize,
            all_rows: LaneAllRowsRule,
        ) -> Self {
            let w = world(kind);
            let script = Rc::new(RefCell::new(Script::default()));
            let own = *w.iter().find(|r| r.root).unwrap();
            let mut root = MeshRoot::new(
                own,
                &w,
                RootConfig {
                    topology_generation: 7,
                    stage: StagePolicy {
                        moe_layers,
                        moe_once: true,
                        stream_bf16: false,
                        all_rows,
                    },
                    floor_enabled: floor,
                },
            )
            .unwrap();
            if let Some(c) = copy {
                root = root.with_copy_lane(c).unwrap();
            }
            let ranks = w
                .iter()
                .map(|&o| ScriptedExecutor::new(o, script.clone()))
                .collect();
            Self {
                root,
                ranks,
                script,
                start: None,
                verify: None,
                decision: None,
                ready: Vec::new(),
                verify_results: Vec::new(),
                receipts: Vec::new(),
            }
        }

        fn admit(
            &mut self,
            tag: u64,
            position: usize,
            seed: u32,
            eos: Option<u32>,
            spec_k: Option<usize>,
        ) -> RequestEpoch {
            self.admit_with(
                tag,
                position,
                seed,
                eos,
                spec_k,
                vec![1, 2, 3, tag as u32],
                true,
            )
        }

        #[allow(clippy::too_many_arguments)]
        fn admit_with(
            &mut self,
            tag: u64,
            position: usize,
            seed: u32,
            eos: Option<u32>,
            spec_k: Option<usize>,
            prompt: Vec<u32>,
            copy: bool,
        ) -> RequestEpoch {
            let e = epoch(tag);
            let a = self
                .root
                .admit_lane(LaneAdmission {
                    epoch: e,
                    position,
                    seed,
                    eos,
                    rng_seed: 1000 + tag,
                    prompt,
                    spec_k,
                    head: HeadState::Aligned,
                    copy,
                    head_lag: Vec::new(),
                })
                .unwrap();
            for r in &mut self.ranks {
                r.admit_lane(&a).unwrap();
            }
            e
        }

        fn script_window(&self, tag: u64, seq: u64, drafts: &[u32], picks: &[u32]) {
            self.script.borrow_mut().windows.insert(
                (tag, seq),
                WindowScript {
                    drafts: drafts.to_vec(),
                    picks: picks.to_vec(),
                    keep_going: Vec::new(),
                    drop_last: Vec::new(),
                },
            );
        }

        fn run(
            &mut self,
            prior: Option<&MergedCostEvidence>,
            reqs: &[LaneRequest],
            b: &WindowBudgets,
            rule: &mut dyn AcceptRule,
        ) -> Result<StepOutput, ProtocolError> {
            let mut refs: Vec<&mut dyn LaneMeshExecutor> = self
                .ranks
                .iter_mut()
                .map(|r| r as &mut dyn LaneMeshExecutor)
                .collect();
            run_mesh_step(&mut self.root, &mut refs, prior, reqs, b, rule)
        }

        fn run_greedy(
            &mut self,
            reqs: &[LaneRequest],
            b: &WindowBudgets,
        ) -> Result<StepOutput, ProtocolError> {
            self.run(None, reqs, b, &mut GreedyRule)
        }

        // ---- manual stepping (success paths; tests tamper between phases)

        fn s_plan(
            &mut self,
            prior: Option<&MergedCostEvidence>,
            reqs: &[LaneRequest],
            b: &WindowBudgets,
        ) -> Result<WindowStart, ProtocolError> {
            let s = self.root.plan_window(prior, reqs, b)?;
            self.start = Some(s.clone());
            Ok(s)
        }

        fn s_plan_external(
            &mut self,
            prior: Option<&MergedCostEvidence>,
            reqs: &[LaneRequest],
            external: &[(RequestEpoch, Vec<u32>)],
            b: &WindowBudgets,
        ) -> Result<WindowStart, ProtocolError> {
            let s = self.root.plan_window_external(prior, reqs, external, b)?;
            self.start = Some(s.clone());
            Ok(s)
        }

        fn s_ready(&mut self) -> Result<(), ProtocolError> {
            let start = self.start.clone().unwrap();
            self.ready = self
                .ranks
                .iter_mut()
                .map(|r| r.begin_window(&start))
                .collect();
            self.root.collect_ready(&self.ready.clone())
        }

        fn s_draft(&mut self) -> Result<(), ProtocolError> {
            while let Some(round) = self.root.next_draft_round()? {
                let mut res = Vec::new();
                for r in self.ranks.iter_mut().filter(|r| r.ownership().head) {
                    res.push(r.run_draft_round(&round).expect("scripted draft"));
                }
                self.root.collect_draft(&round, &res)?;
            }
            Ok(())
        }

        fn s_verify(&mut self) -> Result<VerifyPlan, ProtocolError> {
            let plan = self.root.seal_verify()?;
            self.verify_results = self
                .ranks
                .iter_mut()
                .filter(|r| r.ownership().target)
                .map(|r| r.run_verify(&plan).expect("scripted verify"))
                .collect();
            self.root.collect_verify(&self.verify_results.clone())?;
            self.verify = Some(plan.clone());
            Ok(plan)
        }

        fn s_decide(&mut self, rule: &mut dyn AcceptRule) -> Result<CommitDecision, ProtocolError> {
            let d = self.root.decide_commit(rule)?;
            self.decision = Some(d.clone());
            Ok(d)
        }

        fn s_prepare(&mut self) -> Result<(), ProtocolError> {
            let d = self.decision.clone().unwrap();
            self.receipts = self
                .ranks
                .iter_mut()
                .map(|r| r.prepare_commit(&d).expect("scripted prepare"))
                .collect();
            self.root.collect_prepared(&self.receipts.clone())
        }

        fn s_publish(&mut self) -> StepOutput {
            let out = self.root.publish_commit().unwrap();
            let d = self.decision.clone().unwrap();
            for r in &mut self.ranks {
                r.publish_commit(&d);
            }
            out
        }

        /// Everything up to and including `Prepared`.
        fn s_through_prepared(
            &mut self,
            reqs: &[LaneRequest],
            b: &WindowBudgets,
            rule: &mut dyn AcceptRule,
        ) {
            self.s_plan(None, reqs, b).unwrap();
            self.s_ready().unwrap();
            self.s_draft().unwrap();
            self.s_verify().unwrap();
            self.s_decide(rule).unwrap();
            self.s_prepare().unwrap();
        }

        fn evidence(&mut self, key: &MeshStepKey) -> Vec<RankCostEvidence> {
            self.ranks
                .iter_mut()
                .filter_map(|r| r.evidence(key))
                .collect()
        }

        /// One complete step in protocol order (manual stepping), after the
        /// previous step's merged evidence `prior`.
        fn step_p(
            &mut self,
            prior: Option<&MergedCostEvidence>,
            reqs: &[LaneRequest],
            b: &WindowBudgets,
        ) -> (WindowStart, StepOutput) {
            let start = self.s_plan(prior, reqs, b).unwrap();
            self.s_ready().unwrap();
            self.s_draft().unwrap();
            self.s_verify().unwrap();
            self.s_decide(&mut GreedyRule).unwrap();
            self.s_prepare().unwrap();
            let out = self.s_publish();
            (start, out)
        }

        fn step(&mut self, reqs: &[LaneRequest], b: &WindowBudgets) -> (WindowStart, StepOutput) {
            self.step_p(None, reqs, b)
        }

        /// The merged evidence of a published step.
        fn merged(&mut self, out: &StepOutput) -> MergedCostEvidence {
            let ev = self.evidence(&out.key);
            self.root.merge_evidence(&ev, interval()).unwrap()
        }
    }

    /// Six-window script of one lane: all drafts `10..17`, picks match the
    /// drafts up to `matched`, then diverge.
    fn script_matching(m: &Mesh, tag: u64, seq: u64, matched: usize) {
        let drafts: Vec<u32> = (10..17).collect();
        let picks: Vec<u32> = (0..8)
            .map(|i| {
                if i < matched {
                    10 + i as u32
                } else {
                    900 + i as u32
                }
            })
            .collect();
        m.script_window(tag, seq, &drafts, &picks);
    }

    fn lane_out(out: &StepOutput, tag: u64) -> &LaneOutput {
        out.lanes
            .iter()
            .find(|l| l.key.request_epoch.request_tag == tag)
            .unwrap()
    }

    #[test]
    fn mesh_lane_protocol_external_row_room_rejects_without_consuming_step() {
        let mut m = Mesh::new(MeshKind::Ep, false);
        let e = m.admit(1, 100, 7, None, None);
        let mut context_limited = req(1, 99);
        context_limited.context_left = 2;
        let cases = [
            (req(1, 99), 2, vec![10, 11, 12]),
            (req(1, 2), 4, vec![10, 11]),
            (context_limited, 4, vec![10, 11]),
        ];
        for (request, k, drafts) in cases {
            let b = budgets(LabRoutes::Batched, k);
            let external = [(e, drafts)];
            assert!(matches!(
                m.s_plan_external(None, &[request], &external, &b),
                Err(ProtocolError::Budget(_))
            ));
            assert_eq!(m.root.phase(), StepPhase::Idle);
        }

        let b = budgets(LabRoutes::Batched, 2);
        let start = m
            .s_plan_external(None, &[req(1, 99)], &[(e, vec![10, 11])], &b)
            .unwrap();
        assert_eq!(start.key.step_seq, 1);
        assert_eq!(start.lanes[0].copy_drafts, [10, 11]);
    }

    #[test]
    fn mesh_lane_protocol_external_rejects_policy_forced_seeded_and_leviathan_requests() {
        let b = budgets(LabRoutes::Batched, 3);
        let mut policy_mesh = Mesh::new(MeshKind::Ep, false);
        let policy_epoch = policy_mesh.admit(1, 100, 7, None, Some(2));
        let policy_request = req(1, 99);
        assert!(matches!(
            policy_mesh.s_plan_external(
                None,
                &[policy_request.clone()],
                &[(policy_epoch, vec![10])],
                &b
            ),
            Err(ProtocolError::Config(_))
        ));
        assert_eq!(policy_mesh.root.phase(), StepPhase::Idle);
        let start = policy_mesh
            .root
            .plan_window(None, &[policy_request], &b)
            .unwrap();
        assert_eq!(start.key.step_seq, 1);

        let mut m = Mesh::new(MeshKind::Ep, false);
        let e = m.admit(2, 100, 7, None, None);
        let mut forced = req(2, 99);
        forced.forced = Some(vec![8]);
        assert!(matches!(
            m.s_plan_external(None, &[forced], &[(e, vec![10])], &b),
            Err(ProtocolError::Config(_))
        ));
        assert_eq!(m.root.phase(), StepPhase::Idle);

        for (case, sampling, request_class) in [
            (
                "naive sampled with greedy class",
                SamplingMode::NaiveSampled,
                RequestClass::Greedy,
            ),
            (
                "seeded naive sampled",
                SamplingMode::NaiveSampled,
                RequestClass::SeededSampled,
            ),
            (
                "unseeded leviathan",
                SamplingMode::Leviathan,
                RequestClass::UnseededSampled,
            ),
            (
                "seeded leviathan",
                SamplingMode::Leviathan,
                RequestClass::SeededSampled,
            ),
        ] {
            let mut sampled = req(2, 99);
            sampled.sampling = sampling;
            sampled.request_class = request_class;
            assert!(
                matches!(
                    m.s_plan_external(None, &[sampled], &[(e, vec![10])], &b),
                    Err(ProtocolError::Config(_))
                ),
                "{case} must be rejected"
            );
            assert_eq!(m.root.phase(), StepPhase::Idle, "{case}");
        }

        let start = m
            .s_plan_external(None, &[req(2, 99)], &[(e, vec![10])], &b)
            .unwrap();
        assert_eq!(start.key.step_seq, 1);
    }

    #[test]
    fn mesh_lane_protocol_external_admits_unseeded_naive_sampled_windows() {
        let mut m = Mesh::new(MeshKind::Single, false);
        let e1 = m.admit(1, 100, 7, Some(999), None);
        let e2 = m.admit(2, 50, 3, Some(999), None);
        let b = budgets(LabRoutes::Batched, 4);

        let mut r1 = req(1, 99);
        r1.sampling = SamplingMode::NaiveSampled;
        r1.request_class = RequestClass::UnseededSampled;
        let mut r2 = req(2, 99);
        r2.sampling = SamplingMode::NaiveSampled;
        r2.request_class = RequestClass::UnseededSampled;

        // First lane accepts 2 of 3 drafts then draws bonus 42; second lane rejects draft 0 and draws 19.
        m.script_window(1, 0, &[], &[10, 11, 42, 88]);
        m.script_window(2, 0, &[], &[19, 21, 22]);
        let external = [(e1, vec![10, 11, 12]), (e2, vec![20, 21])];

        let start = m.s_plan_external(None, &[r1, r2], &external, &b).unwrap();
        assert_eq!(start.lanes[0].source, ProposalSource::Copy);
        assert_eq!(start.lanes[0].sampling, SamplingMode::NaiveSampled);
        assert_eq!(start.lanes[0].request_class, RequestClass::UnseededSampled);
        assert_eq!(start.lanes[0].copy_drafts, [10, 11, 12]);
        assert_eq!(start.lanes[1].source, ProposalSource::Copy);
        assert_eq!(start.lanes[1].sampling, SamplingMode::NaiveSampled);
        assert_eq!(start.lanes[1].request_class, RequestClass::UnseededSampled);
        assert_eq!(start.lanes[1].copy_drafts, [20, 21]);

        m.s_ready().unwrap();
        m.s_draft().unwrap();
        let verify = m.s_verify().unwrap();
        assert_eq!(verify.lanes[0].rows, [7, 10, 11, 12]);
        assert_eq!(verify.lanes[1].rows, [3, 20, 21]);
        assert!(!verify.lanes[0].exact);
        assert!(!verify.lanes[1].exact);

        let decision = m.s_decide(&mut GreedyRule).unwrap();
        assert_eq!(decision.lanes[0].emitted, [10, 11, 42]);
        assert_eq!(decision.lanes[0].accepted, 2);
        assert_eq!(decision.lanes[0].consumed_rows, 3);
        assert_eq!(decision.lanes[0].next_seed, 42);
        assert_eq!(decision.lanes[1].emitted, [19]);
        assert_eq!(decision.lanes[1].accepted, 0);
        assert_eq!(decision.lanes[1].consumed_rows, 1);
        assert_eq!(decision.lanes[1].next_seed, 19);

        m.s_prepare().unwrap();
        let out = m.s_publish();
        assert_eq!(lane_out(&out, 1).emitted, [10, 11, 42]);
        assert_eq!(lane_out(&out, 2).emitted, [19]);
        assert_eq!(m.root.lane_position(e1), Some((103, 42)));
        assert_eq!(m.root.lane_position(e2), Some((51, 19)));
        assert_eq!(m.root.counters().observations_applied, 0);
    }

    #[test]
    fn mesh_lane_protocol_external_eos_truncates_and_commits_without_policy_observation() {
        let mut m = Mesh::new(MeshKind::Ep, false);
        let e = m.admit(1, 100, 7, Some(20), None);
        let b = budgets(LabRoutes::Batched, 4);
        let external = [(e, vec![10, 20, 30, 40])];
        m.script_window(1, 0, &[], &[10, 20, 30, 40, 50]);

        let start = m
            .s_plan_external(None, &[req(1, 99)], &external, &b)
            .unwrap();
        assert_eq!(start.lanes[0].source, ProposalSource::Copy);
        assert_eq!(start.lanes[0].copy_drafts, [10, 20]);
        assert_eq!(start.lanes[0].max_depth, 2);
        m.s_ready().unwrap();
        m.s_draft().unwrap();
        let verify = m.s_verify().unwrap();
        assert_eq!(verify.lanes[0].rows, [7, 10, 20]);

        let decision = m.s_decide(&mut GreedyRule).unwrap();
        assert_eq!(decision.lanes[0].emitted, [10, 20]);
        assert_eq!(decision.lanes[0].accepted, 2);
        assert!(decision.lanes[0].hit_eos);
        // EOS is the next seed, not a row in the committed target state.
        assert_eq!(decision.lanes[0].consumed_rows, 2);
        assert_eq!(decision.lanes[0].next_seed, 20);
        assert_eq!(decision.lanes[0].source.offered, 2);
        assert_eq!(decision.lanes[0].source.accepted, 2);
        m.s_prepare().unwrap();
        let out = m.s_publish();

        let lane = lane_out(&out, 1);
        assert_eq!(lane.emitted, [10, 20]);
        assert!(lane.terminal);
        assert_eq!(lane.consumed_rows, 2);
        assert_eq!(m.root.generated(e), Some(&[10, 20][..]));
        assert!(!m.root.pending_prices_copy());
        assert_eq!(m.root.counters().observations_applied, 0);
    }

    /// A rule that draws from the staged request RNG (test stand-in for the
    /// S4 sampled rules): accept each draft on a 3/4 draw, one more draw for
    /// the bonus.
    struct DrawRule;

    impl AcceptRule for DrawRule {
        fn accept(
            &mut self,
            _lane: &LanePlan,
            drafts: &[u32],
            picks: &[u32],
            rng: &mut LaneRng,
        ) -> Result<GreedyAccept, String> {
            let mut committed = Vec::new();
            let mut accepted = 0;
            for &d in drafts {
                if rng.next_u64().is_multiple_of(4) {
                    break;
                }
                committed.push(d);
                accepted += 1;
            }
            let _ = rng.next_u64();
            committed.push(picks[accepted]);
            Ok(GreedyAccept {
                committed,
                accepted,
                hit_eos: false,
            })
        }
    }

    // ---- the vocabulary-sharded verify (X1): root decision, digest, rank refusal --------------

    /// A rule that lends every sampled lane a device draw (or none), the root's decision input.
    struct ShardSampleRule {
        lend: bool,
    }

    impl AcceptRule for ShardSampleRule {
        fn accept(
            &mut self,
            lane: &LanePlan,
            drafts: &[u32],
            picks: &[u32],
            _rng: &mut LaneRng,
        ) -> Result<GreedyAccept, String> {
            Ok(accept_greedy_prefix(drafts, picks, lane.eos))
        }

        fn device_sample(
            &mut self,
            _lane: &LanePlan,
            _drafts: &[u32],
            _rng: &LaneRng,
        ) -> Result<Option<DeviceSampleSpec>, String> {
            Ok(self.lend.then(|| DeviceSampleSpec {
                cfg: SamplerConfig::default(),
                rng_state: 1,
                history: vec![1, 2, 3],
                q: Vec::new(),
                eos: None,
            }))
        }
    }

    /// One AR lane sealed on a `kind` mesh whose root is armed for `shard_rows` rows of vocab
    /// shard exchange; the lane is sampled (Leviathan) or greedy, and the rule lends its device
    /// draw or not. Returns the mesh (its ranks begun) and the sealed plan.
    fn sealed_shard_plan(
        kind: MeshKind,
        shard_rows: usize,
        sampled: bool,
        lend: bool,
    ) -> (Mesh, VerifyPlan) {
        let mut m = Mesh::new(kind, false);
        m.root = m.root.with_vocab_shard_rows(shard_rows);
        m.admit(1, 100, 7, None, None);
        let mut request = req(1, 99);
        if sampled {
            request.sampling = SamplingMode::Leviathan;
        }
        m.s_plan(None, &[request], &budgets(LabRoutes::Batched, 3))
            .unwrap();
        m.s_ready().unwrap();
        m.s_draft().unwrap();
        let plan = m
            .root
            .seal_verify_with(&mut ShardSampleRule { lend })
            .unwrap();
        (m, plan)
    }

    #[test]
    fn vocab_shard_decision_needs_ep_capacity_and_every_sampled_lane_device_drawn() {
        // The shipped shape: EP, the exchange holds the rows, nothing is drawn on the host.
        assert!(vocab_shard_decision(MeshKind::Ep, 64, 16, false));
        assert!(vocab_shard_decision(MeshKind::Ep, 64, 64, false));
        // Not armed (the switch is off or the exchange is not attached).
        assert!(!vocab_shard_decision(MeshKind::Ep, 0, 16, false));
        // More rows than the exchange's buffers hold.
        assert!(!vocab_shard_decision(MeshKind::Ep, 64, 65, false));
        assert!(!vocab_shard_decision(MeshKind::Ep, 64, 0, false));
        // A sampled lane the root draws on the host needs the full logits row.
        assert!(!vocab_shard_decision(MeshKind::Ep, 64, 16, true));
        // Only an EP mesh shards.
        assert!(!vocab_shard_decision(MeshKind::Pp, 64, 16, false));
        assert!(!vocab_shard_decision(MeshKind::Single, 64, 16, false));
    }

    #[test]
    fn vocab_shard_is_sealed_by_the_root_and_part_of_the_plan_digest() {
        let (_, off) = sealed_shard_plan(MeshKind::Ep, 0, false, false);
        assert!(!off.vocab_shard, "an unarmed root never shards");
        let (_, on) = sealed_shard_plan(MeshKind::Ep, 64, false, false);
        assert!(on.vocab_shard, "an armed EP root shards a greedy step");
        assert_ne!(on.digest, off.digest, "the decision is in the digest");
        assert_ne!(on, off, "and in the plan's equality");
        // The unsharded digest is today's: nothing was mixed in.
        let (_, again) = sealed_shard_plan(MeshKind::Ep, 0, false, false);
        assert_eq!(again.digest, off.digest);
        // Only an EP mesh shards, however it is armed.
        let (_, pp) = sealed_shard_plan(MeshKind::Pp, 64, false, false);
        assert!(!pp.vocab_shard);
    }

    #[test]
    fn a_sampled_lane_without_a_device_draw_keeps_the_full_head() {
        let (_, lent) = sealed_shard_plan(MeshKind::Ep, 64, true, true);
        assert!(lent.samples[0].is_some());
        assert!(lent.vocab_shard, "a lent device draw is sharded too");
        let (_, host) = sealed_shard_plan(MeshKind::Ep, 64, true, false);
        assert!(host.samples[0].is_none());
        assert!(
            !host.vocab_shard,
            "a host-drawn sampled lane needs the whole logits row"
        );
    }

    #[test]
    fn a_rank_refuses_a_vocab_shard_plan_it_cannot_run() {
        // A well-formed plan: the follower accepts it.
        let (mut m, plan) = sealed_shard_plan(MeshKind::Ep, 64, false, false);
        assert!(plan.vocab_shard);
        m.ranks[1].run_verify(&plan).expect("a runnable plan");

        // A sampled lane with no device draw: refused, never run on a half head.
        let (mut m, mut plan) = sealed_shard_plan(MeshKind::Ep, 64, true, false);
        assert!(!plan.vocab_shard);
        plan.vocab_shard = true;
        let error = m.ranks[1].run_verify(&plan).expect_err("no device draw");
        assert!(error.reason.contains("device sample"), "{}", error.reason);

        // A plan whose device-sample entries do not cover its lanes.
        let (mut m, mut plan) = sealed_shard_plan(MeshKind::Ep, 64, false, false);
        plan.samples.clear();
        let error = m.ranks[1].run_verify(&plan).expect_err("short samples");
        assert!(error.reason.contains("per lane"), "{}", error.reason);

        // A PP band has no vocabulary exchange.
        let (mut m, mut plan) = sealed_shard_plan(MeshKind::Pp, 64, false, false);
        assert!(!plan.vocab_shard);
        plan.vocab_shard = true;
        let error = m.ranks[0].run_verify(&plan).expect_err("a PP step");
        assert!(error.reason.contains("EP step"), "{}", error.reason);
    }

    /// The first head round of one native lane (`k` = 3) on a `kind` mesh whose root is armed
    /// for `draft_rows` rows of draft-shard partial scratch, and the step's lane plans.
    fn first_draft_round(kind: MeshKind, draft_rows: usize) -> (Mesh, DraftRound, Vec<LanePlan>) {
        let mut m = Mesh::new(kind, false);
        m.root = m.root.with_draft_vocab_shard_rows(draft_rows);
        m.admit(1, 101, 7, None, Some(3));
        script_matching(&m, 1, 0, 8);
        let lanes = m
            .s_plan(None, &[req(1, 99)], &budgets(LabRoutes::Batched, 3))
            .unwrap()
            .lanes;
        m.s_ready().unwrap();
        let round = m.root.next_draft_round().unwrap().expect("a head round");
        (m, round, lanes)
    }

    #[test]
    fn draft_vocab_shard_decision_needs_ep_capacity_and_replicated_ops() {
        let (_, round, lanes) = first_draft_round(MeshKind::Ep, 8);
        let ops = round.ops;
        assert_eq!(ops.len(), 1);
        assert!(draft_vocab_shard_decision(MeshKind::Ep, 8, &ops, &lanes));
        // Not armed.
        assert!(!draft_vocab_shard_decision(MeshKind::Ep, 0, &ops, &lanes));
        // More ops than the partial scratch holds rows.
        let many: Vec<DraftOp> = (0..9).map(|_| ops[0]).collect();
        assert!(draft_vocab_shard_decision(MeshKind::Ep, 9, &many, &lanes));
        assert!(!draft_vocab_shard_decision(MeshKind::Ep, 8, &many, &lanes));
        // Nothing to draft (a catch-up only round).
        assert!(!draft_vocab_shard_decision(MeshKind::Ep, 8, &[], &lanes));
        // Only an EP mesh shards.
        assert!(!draft_vocab_shard_decision(MeshKind::Pp, 8, &ops, &lanes));
        assert!(!draft_vocab_shard_decision(
            MeshKind::Single,
            8,
            &ops,
            &lanes
        ));
        // An op of a lane one rank owns alone (X2 draft split) is not replicated.
        for r in 0..2 {
            let mut owned = lanes.clone();
            owned[0].head_rank = Some(r);
            assert!(!draft_vocab_shard_decision(MeshKind::Ep, 8, &ops, &owned));
        }
        // An op of a lane outside the plan never shards.
        assert!(!draft_vocab_shard_decision(MeshKind::Ep, 8, &ops, &[]));
    }

    #[test]
    fn a_head_round_is_sealed_sharded_by_the_armed_ep_root_only() {
        let (_, on, _) = first_draft_round(MeshKind::Ep, 8);
        assert!(on.vocab_shard);
        let (_, off, _) = first_draft_round(MeshKind::Ep, 0);
        assert!(!off.vocab_shard, "an unarmed root never shards the head");
        let (_, pp, _) = first_draft_round(MeshKind::Pp, 8);
        assert!(!pp.vocab_shard, "a PP head is not replicated");
    }

    #[test]
    fn a_rank_refuses_a_sharded_head_round_it_cannot_run() {
        // A well-formed round: the follower acknowledges it.
        let (mut m, round, _) = first_draft_round(MeshKind::Ep, 8);
        assert!(round.vocab_shard);
        m.ranks[1]
            .run_draft_round(&round)
            .expect("a runnable round");

        // A PP head round marked sharded: refused, never run on half a head.
        let (mut m, mut round, _) = first_draft_round(MeshKind::Pp, 8);
        assert!(!round.vocab_shard);
        round.vocab_shard = true;
        let head_rank = m.ranks.iter().position(|r| r.ownership().head).unwrap();
        let error = m.ranks[head_rank]
            .run_draft_round(&round)
            .expect_err("a PP round");
        assert!(error.reason.contains("EP round"), "{}", error.reason);

        // A round with no op to split, and a round whose lane one rank owns alone.
        let (_, round, lanes) = first_draft_round(MeshKind::Ep, 8);
        let replicated = Some("a vocabulary-sharded head round needs replicated draft ops");
        assert_eq!(
            draft_vocab_shard_refusal(MeshKind::Ep, &[], &lanes),
            replicated
        );
        assert_eq!(
            draft_vocab_shard_refusal(MeshKind::Ep, &round.ops, &lanes),
            None
        );
        let mut owned = lanes.clone();
        owned[0].head_rank = Some(1);
        assert_eq!(
            draft_vocab_shard_refusal(MeshKind::Ep, &round.ops, &owned),
            replicated
        );
    }

    const BOTH: [MeshKind; 2] = [MeshKind::Ep, MeshKind::Pp];

    // ---- the sealed target exchanges follow the shared all-rows MoE rule -----------------

    /// An enabled all-rows rule as a default exact-gfx1201 EP load builds it: every flag on, an
    /// eager step, no CPU splice, the production stage shares, a 48-row gather and 48 band layers.
    fn all_rows_rule(gather_cap: Option<usize>, trunk_ar_write: bool) -> LaneAllRowsRule {
        LaneAllRowsRule {
            hc_flag: true,
            stages_flag: true,
            exact_flag: false,
            moe_flag: true,
            gdn_qkv_bf16: false,
            wide_verify_rows: 0,
            eager: true,
            cpu_splice: false,
            bf16_min_rows: 512,
            gather_cap,
            trunk_ar_write,
            band_moe_calls: 48,
            g942_single: false,
            policy: crate::gpu_forward_lanes::LaneStagePolicy::production(),
        }
    }

    /// What the executor does for these lanes (rows per lane, wide class): the packing
    /// `classed_segments` runs, then `forward_lanes`' own placement decision
    /// ([`LaneAllRowsRule::decide`]); the MoE gather calls it executes per gathered layer.
    fn executed_moe_calls_per_layer(
        rule: &LaneAllRowsRule,
        rows: &[usize],
        wide: &[bool],
        wide_cap: usize,
    ) -> usize {
        let groups = pack_classed_row_groups_with_cap(rows, wide, wide_cap);
        let group_rows: Vec<usize> = groups.iter().map(|g| g.rows).collect();
        if rule
            .decide(true, &group_rows, wide.iter().any(|&w| w), false)
            .moe_all
        {
            1
        } else {
            groups.len()
        }
    }

    /// `lanes` greedy lanes of `k + 1` rows each sealed on an EP root: its ledger's
    /// `(target_exchanges, row_groups)`.
    fn sealed_ep_ledger(
        lanes: u64,
        k: usize,
        moe_layers: usize,
        all_rows: LaneAllRowsRule,
    ) -> (usize, usize) {
        let mut m = Mesh::new_staged(MeshKind::Ep, false, None, moe_layers, all_rows);
        let mut reqs = Vec::new();
        for tag in 1..=lanes {
            m.admit(tag, 100 + tag as usize, 7, None, Some(k));
            script_matching(&m, tag, 0, 8);
            reqs.push(req(tag, 99));
        }
        m.s_plan(None, &reqs, &budgets(LabRoutes::Batched, k))
            .unwrap();
        m.s_ready().unwrap();
        m.s_draft().unwrap();
        let plan = m.s_verify().unwrap();
        (plan.ledger.target_exchanges, plan.ledger.row_groups)
    }

    /// The planned `target_exchanges` equal the gather calls the executor makes, for one group
    /// (C1), several groups without the all-rows MoE (rule off), several groups with it (C8,
    /// rows within the gather cap) and several groups it refuses (rows above the cap), on the
    /// trunk shard's balanced layer count (15 here, writer on) and the non-trunk MoE count (48).
    #[test]
    fn mesh_lane_protocol_ep_ledger_plans_the_executors_moe_calls() {
        for (moe_layers, trunk) in [(48usize, false), (15, true)] {
            let on = all_rows_rule(Some(48), trunk);
            let off = LaneAllRowsRule::never();
            // (lanes, k, rule, expected calls per layer, expected row groups)
            let cases: [(u64, usize, LaneAllRowsRule, usize, usize); 6] = [
                // C1: one lane of four rows is one group, whatever the rule.
                (1, 3, off, 1, 1),
                (1, 3, on, 1, 1),
                // Four lanes x four rows: two groups of eight rows; one MoE call per group
                // with the rule off, ONE call over all 16 rows with it on.
                (4, 3, off, 2, 2),
                (4, 3, on, 1, 2),
                // C8: eight lanes x six rows = 48 rows (<= the 48-row gather cap): eight groups,
                // one MoE call per layer.
                (8, 5, on, 1, 8),
                // Eight lanes x eight rows = 64 rows: above the gather cap, the eight groups stay.
                (8, 7, on, 8, 8),
            ];
            for (lanes, k, rule, calls, groups) in cases {
                let rows = vec![k + 1; lanes as usize];
                let wide = vec![false; lanes as usize];
                assert_eq!(
                    executed_moe_calls_per_layer(&rule, &rows, &wide, 32),
                    calls,
                    "executor model, {lanes} lanes x {} rows",
                    k + 1
                );
                let (planned, row_groups) = sealed_ep_ledger(lanes, k, moe_layers, rule);
                assert_eq!(row_groups, groups, "{lanes} lanes x {} rows", k + 1);
                assert_eq!(
                    planned,
                    moe_layers * calls,
                    "{lanes} lanes x {} rows, {moe_layers} layers, trunk {trunk}",
                    k + 1
                );
            }
        }
    }

    /// The pure planner against hand-computed expectations: refusals keep the per-group count
    /// (rows above the gather cap, a wide-class lane, a CPU splice, an odd layer count, the
    /// per-lane policy), applications take one call per layer.
    #[test]
    fn mesh_lane_protocol_planned_ep_exchanges_by_rule() {
        let stage = |rule: LaneAllRowsRule, moe_once: bool| StagePolicy {
            moe_layers: 48,
            moe_once,
            stream_bf16: false,
            all_rows: rule,
        };
        let groups_of =
            |rows: &[usize], wide: &[bool]| pack_classed_row_groups_with_cap(rows, wide, 32);
        let planned = |rule: LaneAllRowsRule, rows: &[usize], wide: &[bool]| {
            planned_ep_target_exchanges(
                &stage(rule, true),
                &groups_of(rows, wide),
                rows.len(),
                wide.iter().any(|&w| w),
            )
        };
        let on = all_rows_rule(Some(48), false);
        let eight = [6usize; 8];
        let greedy = [false; 8];
        // C8: 8 lanes x 6 rows = 48 rows, 8 groups, one call per layer.
        assert_eq!(planned(on, &eight, &greedy), 48);
        // The rule off (PP / single / scripted roots): one call per group.
        assert_eq!(planned(LaneAllRowsRule::never(), &eight, &greedy), 48 * 8);
        // Rows above the gather cap (a 32-row rank gather): the groups stay.
        assert_eq!(
            planned(all_rows_rule(Some(32), false), &eight, &greedy),
            48 * 8
        );
        // No EP gather installed: the groups stay.
        assert_eq!(planned(all_rows_rule(None, false), &eight, &greedy), 48 * 8);
        // A wide-class lane keeps its classed group; the step takes no all-rows MoE.
        let mut wide_mixed = [false; 8];
        wide_mixed[3] = true;
        let groups = groups_of(&eight, &wide_mixed);
        assert_eq!(planned(on, &eight, &wide_mixed), 48 * groups.len());
        // CPU-splice groups are CPU-window sized: no all-rows segment, no all-rows MoE.
        let mut cpu = on;
        cpu.cpu_splice = true;
        assert_eq!(planned(cpu, &eight, &greedy), 48 * 8);
        // An odd band layer count would reuse a gather buffer across steps.
        let mut odd = on;
        odd.band_moe_calls = 47;
        assert_eq!(planned(odd, &eight, &greedy), 48 * 8);
        // A flag off (LANE_ALLROWS_MOE, LANE_ALLROWS, LANE_HC_ALLROWS), a stateful scope or a
        // non-eager step.
        let edits: [fn(&mut LaneAllRowsRule); 6] = [
            |r| r.moe_flag = false,
            |r| r.stages_flag = false,
            |r| r.hc_flag = false,
            |r| r.gdn_qkv_bf16 = true,
            |r| r.wide_verify_rows = 8,
            |r| r.eager = false,
        ];
        for edit in edits {
            let mut rule = on;
            edit(&mut rule);
            assert_eq!(planned(rule, &eight, &greedy), 48 * 8);
        }
        // A single group (<= 8 rows) never takes the all-rows segment.
        assert_eq!(planned(on, &[4, 4], &[false; 2]), 48);
        assert_eq!(planned(on, &[8], &[false]), 48);
        // The trunk shard's writer carries the step up to the AR HC launch cap (256 rows).
        assert_eq!(planned(all_rows_rule(Some(48), true), &eight, &greedy), 48);
        // The per-lane stage policy keeps one exchange per lane.
        assert_eq!(
            planned_ep_target_exchanges(&stage(on, false), &groups_of(&eight, &greedy), 8, false),
            48 * 8
        );
    }

    /// The rule is part of what a root's plan digest covers: two roots whose rules differ in any
    /// load fact cannot seal the same `policy_digest` / start digest.
    #[test]
    fn mesh_lane_protocol_plan_digest_covers_the_all_rows_rule() {
        let digest_of = |rule: LaneAllRowsRule| {
            let mut m = Mesh::new_staged(MeshKind::Ep, false, None, 48, rule);
            m.admit(1, 101, 7, None, Some(3));
            let start = m
                .s_plan(None, &[req(1, 99)], &budgets(LabRoutes::Batched, 3))
                .unwrap();
            (start.key.policy_digest, start.digest)
        };
        let on = all_rows_rule(Some(48), false);
        assert_eq!(digest_of(on), digest_of(on));
        assert_ne!(digest_of(on), digest_of(LaneAllRowsRule::never()));
        let mut cap = on;
        cap.gather_cap = Some(32);
        assert_ne!(digest_of(on), digest_of(cap));
        let mut writer = on;
        writer.trunk_ar_write = true;
        assert_ne!(digest_of(on), digest_of(writer));
    }

    // ---- consumed_rows ----------------------------------------------------

    #[test]
    fn mesh_lane_protocol_consumed_rows_zero_partial_full_acceptance() {
        for kind in BOTH {
            let mut m = Mesh::new(kind, false);
            for tag in 1..=3 {
                m.admit(tag, 100 + tag as usize, 7, None, Some(3));
            }
            // lane 1: full (3 of 3), lane 2: partial (1), lane 3: zero.
            script_matching(&m, 1, 0, 8);
            script_matching(&m, 2, 0, 1);
            script_matching(&m, 3, 0, 0);
            let out = m
                .run_greedy(
                    &[req(1, 99), req(2, 99), req(3, 99)],
                    &budgets(LabRoutes::Batched, 3),
                )
                .unwrap();
            // Full: bonus is the 4th pick, rows consumed == r_i == 4.
            let l1 = lane_out(&out, 1);
            assert_eq!(l1.emitted, vec![10, 11, 12, 13]);
            assert_eq!(
                l1.consumed_rows, 4,
                "{kind:?} full acceptance consumes every row"
            );
            assert_eq!(l1.next_seed, *l1.emitted.last().unwrap());
            // Partial: j=1 accepted -> 1+1 rows; the correction is not consumed.
            let l2 = lane_out(&out, 2);
            assert_eq!(l2.emitted, vec![10, 901]);
            assert_eq!(l2.consumed_rows, 2);
            assert_eq!(l2.source.accepted, 1);
            // Zero: only the seed row.
            let l3 = lane_out(&out, 3);
            assert_eq!(l3.emitted, vec![900]);
            assert_eq!(l3.consumed_rows, 1);
            assert_eq!(l3.source.offered, 3);
            for (tag, consumed, next) in [(1u64, 4usize, 13u32), (2, 2, 901), (3, 1, 900)] {
                let (pos, seed) = m.root.lane_position(epoch(tag)).unwrap();
                assert_eq!(pos, 100 + tag as usize + consumed, "{kind:?} lane {tag}");
                assert_eq!(seed, next);
            }
        }
    }

    #[test]
    fn mesh_lane_protocol_consumed_rows_eos_accepted_and_bonus() {
        for kind in BOTH {
            let mut m = Mesh::new(kind, false);
            m.admit(1, 50, 7, Some(11), Some(3));
            m.admit(2, 60, 7, Some(903), Some(3));
            // lane 1: drafts [10, 11(EOS), 12] all match: the accepted EOS
            // draft stops the window and stays the pending seed.
            script_matching(&m, 1, 0, 8);
            // lane 2: all three accepted and the *bonus* is the EOS.
            script_matching(&m, 2, 0, 3);
            let out = m
                .run_greedy(&[req(1, 99), req(2, 99)], &budgets(LabRoutes::Batched, 3))
                .unwrap();
            let l1 = lane_out(&out, 1);
            assert_eq!(l1.emitted, vec![10, 11]);
            assert!(l1.terminal);
            // 1 + (accepted(2) - 1): the EOS row is not consumed.
            assert_eq!(l1.consumed_rows, 2);
            assert_eq!(l1.next_seed, 11);
            let l2 = lane_out(&out, 2);
            assert_eq!(l2.emitted, vec![10, 11, 12, 903]);
            assert!(l2.terminal);
            // Bonus EOS is predicted, not consumed: 1 + accepted.
            assert_eq!(l2.consumed_rows, 4);
            // Terminal lanes cannot be planned again.
            let again = m
                .root
                .plan_window(None, &[req(1, 99)], &budgets(LabRoutes::Batched, 3));
            assert_eq!(again.unwrap_err(), ProtocolError::LaneNotLive(epoch(1)));
        }
    }

    #[test]
    fn mesh_lane_protocol_length_termination_and_budget_clamp() {
        let mut m = Mesh::new(MeshKind::Ep, false);
        m.admit(1, 10, 7, None, Some(3));
        script_matching(&m, 1, 0, 8);
        // Two tokens left: at most one draft; the window ends the request.
        let start = m
            .root
            .plan_window(None, &[req(1, 2)], &budgets(LabRoutes::Batched, 3))
            .unwrap();
        assert_eq!(start.lanes[0].max_depth, 1);
        assert_eq!(start.lanes[0].max_rows(), 2);
        let mut m = Mesh::new(MeshKind::Ep, false);
        m.admit(1, 10, 7, None, Some(3));
        script_matching(&m, 1, 0, 8);
        let out = m
            .run_greedy(&[req(1, 2)], &budgets(LabRoutes::Batched, 3))
            .unwrap();
        let l = lane_out(&out, 1);
        assert_eq!(l.emitted, vec![10, 11]);
        assert!(
            l.terminal,
            "emission reached the request's remaining tokens"
        );
        // Context bound clamps drafts too.
        let mut m = Mesh::new(MeshKind::Ep, false);
        m.admit(1, 10, 7, None, Some(3));
        let mut r = req(1, 99);
        r.context_left = 3;
        let start = m
            .root
            .plan_window(None, &[r], &budgets(LabRoutes::Batched, 3))
            .unwrap();
        assert_eq!(start.lanes[0].max_depth, 2);
    }

    #[test]
    fn mesh_lane_protocol_forced_lane_consumes_rows_without_rng_or_policy() {
        for kind in BOTH {
            let mut m = Mesh::new(kind, false);
            m.admit(1, 20, 7, None, Some(3));
            m.admit(2, 30, 7, None, Some(3));
            script_matching(&m, 1, 0, 0);
            script_matching(&m, 2, 0, 2);
            let before = m.root.rng_probe(epoch(1)).unwrap();
            let mut forced = req(1, 99);
            forced.forced = Some(vec![41, 42, 43]);
            let out = m
                .run(
                    None,
                    &[forced, req(2, 99)],
                    &budgets(LabRoutes::Batched, 3),
                    &mut DrawRule,
                )
                .unwrap();
            let f = lane_out(&out, 1);
            assert!(f.forced);
            assert_eq!(f.emitted, vec![41, 42, 43]);
            // Rows [seed, 41, 42] consumed; 43 becomes the pending seed.
            assert_eq!(f.consumed_rows, 3);
            assert_eq!(f.next_seed, 43);
            assert_eq!(f.source.offered, 0);
            assert_eq!(m.root.lane_position(epoch(1)).unwrap(), (23, 43));
            assert_eq!(
                m.root.rng_probe(epoch(1)).unwrap(),
                before,
                "a forced token is not a proposal: no RNG draw"
            );
            // The sampled neighbour did draw.
            assert_ne!(m.root.rng_probe(epoch(2)).unwrap(), {
                let mut r = SpecRng::new(1002);
                r.next_u64()
            });
        }
    }

    // ---- ordered calls / row groups (bullet 2) ------------------------------

    #[test]
    fn mesh_lane_protocol_row_groups_match_gpu_packing_and_design_counts() {
        for rows in [
            vec![1usize; 8],
            vec![3; 8],
            vec![4; 8],
            vec![2, 8, 1, 7, 8, 1],
            vec![5, 4, 4, 5],
            vec![8],
        ] {
            assert_eq!(
                pack_row_groups(&rows, LANE_MAX_ROWS).len(),
                row_group_count(&rows, &vec![false; rows.len()]),
                "{rows:?}"
            );
        }
        // C8 uniform d = 1,2,3,4,7: G = 2,4,4,8,8 (DESIGN §2.4).
        for (d, g) in [(1usize, 2usize), (2, 4), (3, 4), (4, 8), (7, 8)] {
            assert_eq!(
                pack_row_groups(&[d + 1; 8], LANE_MAX_ROWS).len(),
                g,
                "d={d}"
            );
        }
    }

    /// Wide verify (flag on): unseeded sampled lanes pack into one wide group, greedy /
    /// seeded lanes stay row-exact; a mixed step splits its groups by class in lane
    /// order and the ledger and every rank's counts carry the same split. Flag off,
    /// or no unseeded lane, is the plain 8-row packing with no wide group.
    #[test]
    fn mesh_lane_protocol_wide_verify_routes_by_seed_and_splits_the_ledger() {
        use crate::gpu_forward_lanes::TEST_WIDE_VERIFY;
        // lane tag -> unseeded sampled (wide-eligible)
        let cases: [(&str, bool, [bool; 8], usize, usize); 5] = [
            // flag, eligible per lane, expected (groups, wide groups)
            ("off", false, [true; 8], 4, 0),
            ("all unseeded sampled", true, [true; 8], 1, 1),
            ("all greedy/seeded", true, [false; 8], 4, 0),
            (
                "mixed",
                true,
                [true, true, true, true, false, false, true, true],
                3,
                2,
            ),
            (
                "alternating",
                true,
                [true, false, true, false, true, false, true, false],
                8,
                4,
            ),
        ];
        for (name, flag, eligible, groups, wide_groups) in cases {
            TEST_WIDE_VERIFY.with(|c| c.set(Some((flag, false))));
            let mut m = Mesh::new(MeshKind::Ep, false);
            let reqs: Vec<LaneRequest> = (1..=8u64)
                .map(|t| {
                    let mut r = req(t, 1000);
                    r.wide_verify = eligible[t as usize - 1];
                    r
                })
                .collect();
            for t in 1..=8u64 {
                m.admit(t, 100, 7, None, Some(3));
                script_matching(&m, t, 0, 8);
            }
            let out = m
                .run_greedy(&reqs, &budgets(LabRoutes::Batched, 3))
                .unwrap();
            assert_eq!(out.lanes.len(), 8, "{name}");
            let (rows, packed) = m.ranks[0]
                .calls
                .iter()
                .find_map(|c| match c {
                    Call::Verify(_, rows, groups) => Some((rows.clone(), groups.clone())),
                    _ => None,
                })
                .unwrap();
            assert!(rows.iter().all(|r| r.len() == 4), "{name}");
            assert_eq!(packed.len(), groups, "{name}: groups");
            assert_eq!(
                packed.iter().filter(|g| g.wide).count(),
                wide_groups,
                "{name}: wide groups"
            );
            // classes never share a group; every group respects its cap
            for g in &packed {
                let cap = if g.wide { 32 } else { LANE_MAX_ROWS };
                assert!(g.rows <= cap, "{name}: {g:?}");
                let lanes = g.first_lane..g.first_lane + g.lanes;
                let expect = flag && eligible[g.first_lane];
                assert!(
                    lanes.clone().all(|l| (flag && eligible[l]) == expect),
                    "{name}"
                );
                assert_eq!(g.wide, expect, "{name}");
            }
            assert_eq!(packed.iter().map(|g| g.rows).sum::<usize>(), 32, "{name}");
            let ev = m.evidence(&out.key);
            for e in &ev {
                assert_eq!(e.counts.row_groups, groups, "{name}");
                assert_eq!(e.counts.wide_groups, wide_groups, "{name}");
            }
            TEST_WIDE_VERIFY.with(|c| c.set(None));
        }
        // The lab all-lanes override makes every lane wide even when greedy.
        TEST_WIDE_VERIFY.with(|c| c.set(Some((true, true))));
        let mut m = Mesh::new(MeshKind::Ep, false);
        let reqs: Vec<LaneRequest> = (1..=8).map(|t| req(t, 1000)).collect();
        for t in 1..=8u64 {
            m.admit(t, 100, 7, None, Some(3));
            script_matching(&m, t, 0, 8);
        }
        m.run_greedy(&reqs, &budgets(LabRoutes::Batched, 3))
            .unwrap();
        let packed = m.ranks[0]
            .calls
            .iter()
            .find_map(|c| match c {
                Call::Verify(_, _, groups) => Some(groups.clone()),
                _ => None,
            })
            .unwrap();
        assert_eq!(packed.len(), 1);
        assert!(packed[0].wide);
        TEST_WIDE_VERIFY.with(|c| c.set(None));
    }

    fn group_shape(groups: &[RowGroup]) -> Vec<(usize, usize, usize, bool)> {
        groups
            .iter()
            .map(|g| (g.first_lane, g.lanes, g.rows, g.wide))
            .collect()
    }

    /// `pack_classed_row_groups_with_cap` at the wide caps 32 / 48 / 64: the code-lane
    /// shapes of BEAT-PAITON (C8 K=5 = 8 lanes x 6 rows = 48; C4 K=5 = 24; C1 K=7 = 8),
    /// lanes wider than the cap, mixed classes and AR rows. The row-exact class never
    /// leaves its 8-row cap, whatever the wide cap.
    #[test]
    fn classed_row_groups_pack_at_wide_caps_32_48_64() {
        let all = |n: usize| vec![true; n];
        // 8 lanes x 6 rows (C8, K=5): 5+3 lanes at 32, one 48-row group at 48 / 64.
        let rows = [6usize; 8];
        assert_eq!(
            group_shape(&pack_classed_row_groups_with_cap(&rows, &all(8), 32)),
            vec![(0, 5, 30, true), (5, 3, 18, true)]
        );
        for cap in [48, 64] {
            assert_eq!(
                group_shape(&pack_classed_row_groups_with_cap(&rows, &all(8), cap)),
                vec![(0, 8, 48, true)],
                "cap {cap}"
            );
        }
        // C4 K=5 (24 rows) and C1 K=7 (8 rows): one wide group at every cap.
        for cap in [32, 48, 64] {
            assert_eq!(
                group_shape(&pack_classed_row_groups_with_cap(&[6; 4], &all(4), cap)),
                vec![(0, 4, 24, true)]
            );
            assert_eq!(
                group_shape(&pack_classed_row_groups_with_cap(&[8], &all(1), cap)),
                vec![(0, 1, 8, true)]
            );
        }
        // 8 lanes x 8 rows (K=7, 64 rows): 4+4 lanes at 32, 6+2 at 48, one group at 64.
        let rows = [8usize; 8];
        assert_eq!(
            group_shape(&pack_classed_row_groups_with_cap(&rows, &all(8), 32)),
            vec![(0, 4, 32, true), (4, 4, 32, true)]
        );
        assert_eq!(
            group_shape(&pack_classed_row_groups_with_cap(&rows, &all(8), 48)),
            vec![(0, 6, 48, true), (6, 2, 16, true)]
        );
        assert_eq!(
            group_shape(&pack_classed_row_groups_with_cap(&rows, &all(8), 64)),
            vec![(0, 8, 64, true)]
        );
        // The kernel-limit fallback: a 48-row request on a stage that serves only 42
        // rows (top-12: 512 owner slots / 12) splits into two wide groups of whole lanes.
        let (limited, binding) = crate::gpu_forward::ep_wide_group_cap_for(48, 12);
        assert_eq!(limited, 42);
        assert!(binding.is_some());
        assert_eq!(
            group_shape(&pack_classed_row_groups_with_cap(&[6; 8], &all(8), limited)),
            vec![(0, 7, 42, true), (7, 1, 6, true)]
        );
        // Lanes wider than the cap are their own group; a lane exactly filling the
        // cap closes it; a lane that does not fit starts the next group.
        assert_eq!(
            group_shape(&pack_classed_row_groups_with_cap(&[40, 8], &all(2), 32)),
            vec![(0, 1, 40, true), (1, 1, 8, true)]
        );
        assert_eq!(
            group_shape(&pack_classed_row_groups_with_cap(&[40, 8], &all(2), 48)),
            vec![(0, 2, 48, true)]
        );
        assert_eq!(
            group_shape(&pack_classed_row_groups_with_cap(&[40, 9], &all(2), 48)),
            vec![(0, 1, 40, true), (1, 1, 9, true)]
        );
        assert_eq!(
            group_shape(&pack_classed_row_groups_with_cap(&[3, 70, 3], &all(3), 64)),
            vec![(0, 1, 3, true), (1, 1, 70, true), (2, 1, 3, true)]
        );
        // Row-exact lanes ignore the wide cap: 4 lanes x 6 rows are four groups,
        // 4 x 4 are two, 8 x 1 is one.
        for cap in [32, 48, 64] {
            assert_eq!(
                pack_classed_row_groups_with_cap(&[6; 4], &[false; 4], cap).len(),
                4
            );
            assert_eq!(
                group_shape(&pack_classed_row_groups_with_cap(&[4; 4], &[false; 4], cap)),
                vec![(0, 2, 8, false), (2, 2, 8, false)]
            );
            assert_eq!(
                pack_classed_row_groups_with_cap(&[1; 8], &[false; 8], cap).len(),
                1
            );
        }
        // MIXED step, lane order, only consecutive same-class lanes merge: W W E W at
        // 6 rows is wide(12) / exact(6) / wide(6) at 48; greedy / seeded lanes
        // (`false`) and forced lanes stay row-exact.
        let wide = [true, true, false, true];
        assert_eq!(
            group_shape(&pack_classed_row_groups_with_cap(&[6; 4], &wide, 48)),
            vec![(0, 2, 12, true), (2, 1, 6, false), (3, 1, 6, true)]
        );
        // With AR (1-row) lanes in the step: an unseeded AR lane joins the wide group,
        // a greedy AR lane the row-exact one.
        let rows = [1usize, 6, 1, 6, 1, 1];
        let wide = [true, true, false, true, true, false];
        assert_eq!(
            group_shape(&pack_classed_row_groups_with_cap(&rows, &wide, 48)),
            vec![
                (0, 2, 7, true),
                (2, 1, 1, false),
                (3, 2, 7, true),
                (5, 1, 1, false)
            ]
        );
        // Greedy-only AR8 step: one row-exact group of eight rows.
        assert_eq!(
            group_shape(&pack_classed_row_groups_with_cap(&[1; 8], &[false; 8], 64)),
            vec![(0, 8, 8, false)]
        );
    }

    /// Invariants of the classed packing over every lane count 1..=8, row width 1..=8
    /// (uniform and ramped) and class mask: groups are consecutive whole lanes covering
    /// every lane and row once, of one class, within their class cap (or a single
    /// lane), and a wider wide cap never makes more groups.
    #[test]
    fn classed_row_groups_cover_and_respect_caps_for_every_shape() {
        for lanes in 1..=8usize {
            for width in 1..=8usize {
                for ramp in [false, true] {
                    let rows: Vec<usize> = (0..lanes)
                        .map(|lane| if ramp { 1 + (lane + width) % 8 } else { width })
                        .collect();
                    for mask in 0..(1u32 << lanes) {
                        let wide: Vec<bool> = (0..lanes).map(|l| mask >> l & 1 == 1).collect();
                        let mut counts = Vec::new();
                        for cap in [32usize, 48, 64] {
                            let groups = pack_classed_row_groups_with_cap(&rows, &wide, cap);
                            let mut next_lane = 0;
                            for g in &groups {
                                assert_eq!(g.first_lane, next_lane);
                                let members = &rows[g.first_lane..g.first_lane + g.lanes];
                                assert_eq!(g.rows, members.iter().sum::<usize>());
                                assert!(wide[g.first_lane..g.first_lane + g.lanes]
                                    .iter()
                                    .all(|&w| w == g.wide));
                                let class_cap = if g.wide { cap } else { LANE_MAX_ROWS };
                                assert!(g.rows <= class_cap || g.lanes == 1);
                                next_lane += g.lanes;
                            }
                            assert_eq!(next_lane, lanes);
                            assert_eq!(
                                groups.iter().map(|g| g.rows).sum::<usize>(),
                                rows.iter().sum::<usize>()
                            );
                            counts.push(groups.len());
                        }
                        assert!(
                            counts[0] >= counts[1] && counts[1] >= counts[2],
                            "{counts:?}"
                        );
                        // No wide lane: the plain 8-row packing at every cap.
                        if mask == 0 {
                            let plain = pack_row_groups(&rows, LANE_MAX_ROWS).len();
                            assert!(counts.iter().all(|&n| n == plain));
                        }
                    }
                }
            }
        }
        // The process default (no wide flag set in the test process) packs at 32.
        let rows = [6usize; 8];
        assert_eq!(
            pack_classed_row_groups(&rows, &[true; 8]),
            pack_classed_row_groups_with_cap(&rows, &[true; 8], 32)
        );
    }

    #[test]
    fn mesh_lane_protocol_c8_exchange_ledger_matches_design_totals() {
        // moe=once: 48G target + Σ head Draft invocations
        // = 104, 208, 216, 416, 440 for d = 1,2,3,4,7 (DESIGN §2.4).
        for (d, total) in [(1usize, 104usize), (2, 208), (3, 216), (4, 416), (7, 440)] {
            let mut m = Mesh::new(MeshKind::Ep, false);
            let reqs: Vec<LaneRequest> = (1..=8).map(|t| req(t, 1000)).collect();
            for t in 1..=8u64 {
                m.admit(t, 100, 7, None, Some(d));
                script_matching(&m, t, 0, 8);
            }
            let out = m
                .run_greedy(&reqs, &budgets(LabRoutes::Batched, d))
                .unwrap();
            assert_eq!(out.lanes.len(), 8);
            let verify = m.ranks[0]
                .calls
                .iter()
                .find_map(|c| match c {
                    Call::Verify(_, rows, groups) => Some((rows.clone(), groups.clone())),
                    _ => None,
                })
                .unwrap();
            assert!(verify.0.iter().all(|r| r.len() == d + 1));
            let key = out.key.clone();
            let ev = m.evidence(&key);
            let c = ev[0].counts;
            assert_eq!(c.target_exchanges + c.head_draft_calls, total, "d={d}");
            assert_eq!(c.head_draft_calls, 8 * d);
            assert_eq!(c.row_groups, verify.1.len());
        }
    }

    #[test]
    fn mesh_lane_protocol_ep_calls_identical_across_ranks_and_timings() {
        // Cycle routes (`Batched{K}`, `Batched{1}`, `ArSynced`, `Batched{2}`)
        // with EOS truncation, `keep_going` pruning, mixed lane acceptance.
        fn run(skew: f32) -> (Vec<Call>, Vec<Call>, Vec<Vec<u32>>) {
            let mut m = Mesh::new(MeshKind::Ep, false);
            m.ranks[1].skew_us = skew;
            m.ranks[0].skew_us = -skew * 0.5;
            for t in 1..=3u64 {
                m.admit(t, 40, 7, if t == 2 { Some(12) } else { None }, Some(3));
            }
            let mut emitted = Vec::new();
            for seq in 0..6u64 {
                for t in 1..=3u64 {
                    script_matching(&m, t, seq, ((seq * 3 + t) % 5) as usize);
                }
                if seq == 1 {
                    m.script
                        .borrow_mut()
                        .windows
                        .get_mut(&(3, seq))
                        .unwrap()
                        .keep_going = vec![false];
                }
                let reqs: Vec<LaneRequest> = (1..=3)
                    .filter(|t| m.root.lane_position(epoch(*t)).is_some())
                    .map(|t| req(t, 1000))
                    .collect();
                if let Ok(out) = m.run_greedy(&reqs, &budgets(LabRoutes::Cycle, 3)) {
                    for l in &out.lanes {
                        emitted.push(l.emitted.clone());
                    }
                    for l in out.lanes.iter().filter(|l| l.terminal) {
                        m.root.release_lane(l.key.request_epoch).unwrap();
                        for r in &mut m.ranks {
                            r.release_lane(&l.key.request_epoch).unwrap();
                        }
                    }
                }
            }
            (m.ranks[0].calls.clone(), m.ranks[1].calls.clone(), emitted)
        }
        let (a0, a1, ae) = run(0.0);
        assert_eq!(
            a0, a1,
            "every EP rank executes the identical ordered call list"
        );
        assert!(a0.iter().any(|c| matches!(c, Call::Draft(..))));
        // Different local timing changes nothing the ranks are asked to do.
        let (b0, b1, be) = run(7_000.0);
        assert_eq!(a0, b0);
        assert_eq!(a1, b1);
        assert_eq!(ae, be);
    }

    #[test]
    fn mesh_lane_protocol_draft_pruning_is_root_decided_and_replayed() {
        for kind in BOTH {
            let mut m = Mesh::new(kind, false);
            m.admit(1, 10, 7, None, Some(3));
            m.admit(2, 10, 7, Some(11), Some(3));
            m.admit(3, 10, 7, None, Some(3));
            for t in 1..=3 {
                script_matching(&m, t, 0, 8);
            }
            // lane 1: the head hints stop after the first draft; lane 2
            // drafts the EOS second; lane 3 runs to depth.
            m.script
                .borrow_mut()
                .windows
                .get_mut(&(1, 0))
                .unwrap()
                .keep_going = vec![false];
            let out = m
                .run_greedy(
                    &[req(1, 99), req(2, 99), req(3, 99)],
                    &budgets(LabRoutes::Batched, 3),
                )
                .unwrap();
            assert_eq!(lane_out(&out, 1).source.offered, 1);
            assert_eq!(lane_out(&out, 2).source.offered, 2);
            assert_eq!(lane_out(&out, 3).source.offered, 3);
            // Rounds shrink: [3 ops], [2 ops], [1 op].
            let head = m
                .ranks
                .iter()
                .find(|r| r.ownership().head && r.ownership().root)
                .unwrap();
            let sizes: Vec<usize> = head
                .calls
                .iter()
                .filter_map(|c| match c {
                    Call::Draft(_, ops) => Some(ops.len()),
                    _ => None,
                })
                .collect();
            assert_eq!(sizes, vec![3, 2, 1]);
            if kind == MeshKind::Pp {
                // The input band never sees head work.
                assert!(m.ranks[0]
                    .calls
                    .iter()
                    .all(|c| !matches!(c, Call::Draft(..))));
            } else {
                assert_eq!(m.ranks[0].calls, m.ranks[1].calls);
            }
        }
    }

    #[test]
    fn mesh_lane_protocol_dropped_draft_runs_its_head_step_but_is_not_kept() {
        for kind in BOTH {
            let mut m = Mesh::new(kind, false);
            m.admit(1, 10, 7, None, Some(3));
            script_matching(&m, 1, 0, 8);
            // Head step 2 drafts a token the singleton rule drops.
            m.script
                .borrow_mut()
                .windows
                .get_mut(&(1, 0))
                .unwrap()
                .drop_last = vec![false, false, true];
            let out = m
                .run_greedy(&[req(1, 99)], &budgets(LabRoutes::Batched, 3))
                .unwrap();
            let l = lane_out(&out, 1);
            assert_eq!(l.source.offered, 2, "{kind:?}: two kept drafts");
            let ev = m.evidence(&out.key);
            let head = ev.iter().find(|e| e.counts.head_draft_calls > 0).unwrap();
            assert_eq!(
                head.counts.head_draft_calls, 3,
                "the dropped step still ran"
            );
            // A drop on a lane's first draft is a protocol violation.
            let mut m = Mesh::new(kind, false);
            m.admit(1, 10, 7, None, Some(3));
            script_matching(&m, 1, 0, 8);
            m.script
                .borrow_mut()
                .windows
                .get_mut(&(1, 0))
                .unwrap()
                .drop_last = vec![true];
            let err = m
                .run_greedy(&[req(1, 99)], &budgets(LabRoutes::Batched, 3))
                .unwrap_err();
            assert!(
                matches!(&err, ProtocolError::Aborted(r) if r.reason.contains("cannot be dropped")),
                "{err:?}"
            );
        }
    }

    #[test]
    fn mesh_lane_protocol_pp_microbatches_sum_row_groups_per_microbatch() {
        let mut m = Mesh::new(MeshKind::Pp, false);
        for t in 1..=3u64 {
            m.admit(t, 10, 7, None, Some(3));
            script_matching(&m, t, 0, 8);
        }
        let mut b = budgets(LabRoutes::Batched, 3);
        b.pp_microbatch_lanes = Some(1);
        let out = m
            .run_greedy(&[req(1, 99), req(2, 99), req(3, 99)], &b)
            .unwrap();
        let plan_groups = m.ranks[1]
            .calls
            .iter()
            .find_map(|c| match c {
                Call::Verify(_, _, g) => Some(g.clone()),
                _ => None,
            })
            .unwrap();
        // Unsplit [4,4,4] would be 2 groups; three microbatches are 3.
        assert_eq!(pack_row_groups(&[4, 4, 4], LANE_MAX_ROWS).len(), 2);
        assert_eq!(plan_groups.len(), 3);
        let ev = m.evidence(&out.key);
        assert!(
            ev.iter().all(|e| e.counts.target_exchanges == 0),
            "PP has zero EP gathers"
        );
        assert!(
            ev.iter().all(|e| e.counts.edge_count == 3),
            "H edges across the one boundary"
        );
        // The head ran on the output band alone.
        assert_eq!(ev[0].counts.head_draft_calls, 0);
        assert_eq!(ev[1].counts.head_draft_calls, 9);
    }

    // ---- evidence / policy independence (bullet 1) ----------------------------

    #[test]
    fn mesh_lane_protocol_plan_independent_of_rank_local_timing() {
        fn two_steps(skew: f32, reversed: bool) -> (u64, (f64, f64, f64, f64), f64) {
            let mut m = Mesh::new(MeshKind::Ep, true);
            m.ranks[1].skew_us = skew;
            m.admit(1, 10, 7, None, Some(3));
            m.admit(2, 10, 7, None, Some(3));
            for t in 1..=2 {
                script_matching(&m, t, 0, 8);
                script_matching(&m, t, 1, 8);
            }
            let b = budgets(LabRoutes::Floor, 3);
            let out = m.run_greedy(&[req(1, 99), req(2, 99)], &b).unwrap();
            let mut ev = m.evidence(&out.key);
            if reversed {
                ev.reverse();
            }
            let merged = m.root.merge_evidence(&ev, interval()).unwrap();
            assert!(merged.priced, "{:?}", merged.unpriced_reason);
            let critical = merged.critical_path_us;
            let r = [req(1, 99), req(2, 99)];
            let next = m.s_plan(Some(&merged), &r, &b).unwrap();
            m.s_ready().unwrap();
            m.s_draft().unwrap();
            m.s_verify().unwrap();
            m.s_decide(&mut GreedyRule).unwrap();
            m.s_prepare().unwrap();
            m.s_publish();
            (next.digest, m.root.cost_fit(), critical)
        }
        let (d0, fit0, c0) = two_steps(0.0, false);
        let (d1, fit1, c1) = two_steps(9_000.0, true);
        assert_eq!(d0, d1, "one root plan whatever the ranks' local clocks");
        assert_eq!(
            fit0, fit1,
            "the fit trains on the controller interval, not rank clocks"
        );
        assert_eq!(c0, 1000.0);
        assert_eq!(
            c1, 10_000.0,
            "EP critical path is the slowest rank, not the sum"
        );
        // The merged price moved the fit away from the prior.
        let fresh = Mesh::new(MeshKind::Ep, true);
        assert_ne!(fresh.root.cost_fit(), fit0);
    }

    /// Drive `steps` priced steps of `tags` (every lane in each step), the
    /// last step's price settled; returns nothing, the root holds the fits.
    fn priced_steps(m: &mut Mesh, tags: &[u64], steps: usize, b: &WindowBudgets) {
        let reqs: Vec<LaneRequest> = tags.iter().map(|&t| req(t, 999)).collect();
        let mut prior: Option<MergedCostEvidence> = None;
        for _ in 0..steps {
            let (_, out) = m.step_p(prior.as_ref(), &reqs, b);
            prior = Some(m.merged(&out));
        }
        m.root.settle_evidence(prior.as_ref()).unwrap();
    }

    #[test]
    fn mesh_lane_protocol_gfx1201_lane_fit_is_per_request_and_born_at_admission() {
        let prior = LaneCostProfile::gfx1201().prior_us();
        let b = budgets(LabRoutes::Floor, 3);
        let mut m = Mesh::new(MeshKind::Ep, true);
        m.root.bind_cost_arch("gfx1201");
        let e1 = m.admit(1, 10, 7, None, Some(3));
        for s in 0..8 {
            script_matching(&m, 1, s, 8);
        }
        assert_eq!(
            m.root.test_lane_cost(e1),
            Some((0, (prior[0], prior[1], prior[2], prior[3])))
        );
        priced_steps(&mut m, &[1], 3, &b);
        let (seen, fit) = m.root.test_lane_cost(e1).expect("per-request fit");
        assert_eq!(seen, 3, "every priced step the lane took part in");
        assert_ne!(fit, (prior[0], prior[1], prior[2], prior[3]));
        // The request ends; its successor starts from the prior, not from
        // the pooled history of the store.
        m.root.release_lane(e1).unwrap();
        let e2 = m.admit(2, 10, 7, None, Some(3));
        assert_eq!(
            m.root.test_lane_cost(e2),
            Some((0, (prior[0], prior[1], prior[2], prior[3])))
        );
        assert!(m.root.cost_fit() != (prior[0], prior[1], prior[2], prior[3]));
    }

    #[test]
    fn mesh_lane_protocol_lanes_do_not_learn_from_steps_they_are_not_in() {
        let prior = LaneCostProfile::gfx1201().prior_us();
        let b = budgets(LabRoutes::Floor, 3);
        let mut m = Mesh::new(MeshKind::Ep, true);
        m.root.bind_cost_arch("gfx1201");
        let e1 = m.admit(1, 10, 7, None, Some(3));
        let e2 = m.admit(2, 10, 7, None, Some(3));
        for tag in [1, 2] {
            for s in 0..8 {
                script_matching(&m, tag, s, 8);
            }
        }
        priced_steps(&mut m, &[1], 3, &b);
        assert_eq!(m.root.test_lane_cost(e1).map(|c| c.0), Some(3));
        assert_eq!(
            m.root.test_lane_cost(e2),
            Some((0, (prior[0], prior[1], prior[2], prior[3]))),
            "the idle lane's fit is untouched"
        );
    }

    #[test]
    fn mesh_lane_protocol_gfx1201_floor_off_lanes_price_their_depth_by_the_measured_cost() {
        // a1 = a2 = ... = 0.5: the gfx1151 table prices every depth above its
        // AR row (an AR window); the measured R9700 cost drafts.
        let agreement = [(4.0f32, 8.0f32); 5];
        let route_of = |measured: bool, profile: &str| -> LaneRoute {
            let mut m = Mesh::new(MeshKind::Ep, false);
            m.root.bind_cost_arch(profile);
            m.root.measured_depth = measured;
            let e = m.admit(1, 10, 7, None, Some(5));
            m.root.test_set_policy(
                e,
                LaneSpecPolicy::promoted_with_profile(
                    5,
                    &agreement,
                    false,
                    false,
                    &LaneCostProfile::for_arch(profile),
                ),
            );
            let start = m
                .s_plan(None, &[req(1, 99)], &budgets(LabRoutes::Floor, 5))
                .unwrap();
            start.lanes[0].route
        };
        assert_eq!(route_of(false, "gfx1201"), LaneRoute::ArSynced);
        assert!(matches!(
            route_of(true, "gfx1201"),
            LaneRoute::Batched { .. }
        ));
        // The legacy profile never prices by the measured cost.
        let legacy = Mesh::new(MeshKind::Ep, false);
        assert!(!legacy.root.measured_depth);
        let mut bound = Mesh::new(MeshKind::Ep, false);
        bound.root.bind_cost_arch("gfx1151");
        assert!(!bound.root.measured_depth);
    }

    #[test]
    fn mesh_lane_protocol_depth_cost_trains_with_the_committed_step_only() {
        let b = budgets(LabRoutes::Floor, 3);
        let prior = crate::mtp_lanes::LaneDepthCost::new().fit();
        let mut m = Mesh::new(MeshKind::Ep, true);
        m.root.bind_cost_arch("gfx1201");
        m.admit(1, 10, 7, None, Some(3));
        for s in 0..8 {
            script_matching(&m, 1, s, 8);
        }
        let reqs = [req(1, 999)];
        let (_, out) = m.step_p(None, &reqs, &b);
        let evidence = m.merged(&out);
        assert_eq!(m.root.depth_cost_fit(), prior, "pending, not yet settled");
        // The next plan stages the evidence: nothing is trained until the
        // step commits.
        m.s_plan(Some(&evidence), &reqs, &b).unwrap();
        assert_eq!(m.root.depth_cost_fit(), prior, "staged only");
        m.s_ready().unwrap();
        m.s_draft().unwrap();
        m.s_verify().unwrap();
        m.s_decide(&mut GreedyRule).unwrap();
        m.s_prepare().unwrap();
        m.s_publish();
        assert_ne!(m.root.depth_cost_fit(), prior, "committed with the step");
        // The settle path trains it too.
        let mut settled = Mesh::new(MeshKind::Ep, true);
        settled.root.bind_cost_arch("gfx1201");
        settled.admit(1, 10, 7, None, Some(3));
        for s in 0..8 {
            script_matching(&settled, 1, s, 8);
        }
        priced_steps(&mut settled, &[1], 1, &b);
        assert_ne!(settled.root.depth_cost_fit(), prior);
    }

    #[test]
    fn mesh_lane_protocol_gfx1201_steps_draft_full_budgets_without_the_row_cap() {
        let rows = |arch: Option<&str>, lanes: u64, lab: LabRoutes| -> (usize, Vec<usize>) {
            let mut m = Mesh::new(MeshKind::Ep, true);
            if let Some(arch) = arch {
                m.root.bind_cost_arch(arch);
            }
            let tags: Vec<u64> = (1..=lanes).collect();
            for &t in &tags {
                m.admit(t, 10, 7, None, Some(3));
            }
            let reqs: Vec<LaneRequest> = tags.iter().map(|&t| req(t, 99)).collect();
            let start = m.s_plan(None, &reqs, &budgets(lab, 3)).unwrap();
            let per: Vec<usize> = start.lanes.iter().map(LanePlan::max_rows).collect();
            (per.iter().sum(), per)
        };
        // Unbound / gfx1151: every lane drafts its full budget (16 rows).
        assert_eq!(rows(None, 4, LabRoutes::Floor).0, 16);
        assert_eq!(rows(Some("gfx1151"), 4, LabRoutes::Floor).0, 16);
        // gfx1201 with the step-row cap off (the default since the all-rows lane
        // step, `HIPFIRE_QWEN4_LANE_ROW_CAP=1` restores the one-group split):
        // every lane drafts its own budget and the step runs as one pass.
        let (total, per) = rows(Some("gfx1201"), 4, LabRoutes::Floor);
        assert_eq!((total, per.as_slice()), (16, &[4, 4, 4, 4][..]));
        assert_eq!(rows(Some("gfx1201"), 8, LabRoutes::Floor).1, vec![4; 8]);
        assert_eq!(rows(Some("gfx1201"), 4, LabRoutes::Batched).0, 16);
    }

    #[test]
    fn mesh_lane_protocol_spilling_legacy_store_caps_three_and_four_lane_steps() {
        let rows = |arch: &str, one_pass: bool, lanes: u64, lab: LabRoutes| -> Vec<usize> {
            let mut m = Mesh::new(MeshKind::Ep, true);
            m.root.bind_cost_arch(arch);
            m.root.bind_row_groups(one_pass);
            let tags: Vec<u64> = (1..=lanes).collect();
            for &t in &tags {
                m.admit(t, 10, 7, None, Some(5));
            }
            let reqs: Vec<LaneRequest> = tags.iter().map(|&t| req(t, 99)).collect();
            let start = m.s_plan(None, &reqs, &budgets(lab, 5)).unwrap();
            start.lanes.iter().map(LanePlan::max_rows).collect()
        };
        // gfx1151 runs a >8-row step once per 8-row group: 3 and 4 lanes split one group
        // evenly (odd rows to the first lanes); one and two lanes keep their whole budgets.
        assert_eq!(rows("gfx1151", false, 1, LabRoutes::Floor), vec![6]);
        assert_eq!(rows("gfx1151", false, 2, LabRoutes::Floor), vec![6, 6]);
        assert_eq!(rows("gfx1151", false, 3, LabRoutes::Floor), vec![3, 3, 2]);
        assert_eq!(rows("gfx1151", false, 4, LabRoutes::Floor), vec![2; 4]);
        // Five or more lanes would leave a lane no draft row: the plan stays uncapped.
        assert_eq!(rows("gfx1151", false, 5, LabRoutes::Floor), vec![6; 5]);
        // A one-pass store, the lab route modes and the gfx1201 profile are not capped.
        assert_eq!(rows("gfx1151", true, 4, LabRoutes::Floor), vec![6; 4]);
        assert_eq!(rows("gfx1151", false, 4, LabRoutes::Batched), vec![6; 4]);
        assert_eq!(rows("gfx1201", false, 4, LabRoutes::Floor), vec![6; 4]);
    }

    #[test]
    fn mesh_lane_protocol_unbound_or_gfx1151_roots_keep_the_pooled_legacy_fit() {
        let b = budgets(LabRoutes::Floor, 3);
        for arch in [None, Some("gfx1151"), Some("gfx1100")] {
            let mut m = Mesh::new(MeshKind::Ep, true);
            if let Some(arch) = arch {
                m.root.bind_cost_arch(arch);
            }
            let e1 = m.admit(1, 10, 7, None, Some(3));
            for s in 0..8 {
                script_matching(&m, 1, s, 8);
            }
            priced_steps(&mut m, &[1], 3, &b);
            assert_eq!(
                m.root.test_lane_cost(e1),
                None,
                "{arch:?}: pooled legacy lane"
            );
            assert_ne!(
                m.root.cost_fit(),
                Mesh::new(MeshKind::Ep, true).root.cost_fit(),
                "{arch:?}: the store-pooled model trained"
            );
        }
        // The first bind wins: a later arch cannot change an admitted lane's world.
        let mut m = Mesh::new(MeshKind::Ep, true);
        m.root.bind_cost_arch("gfx1151");
        m.root.bind_cost_arch("gfx1201");
        let e1 = m.admit(1, 10, 7, None, Some(3));
        assert_eq!(m.root.test_lane_cost(e1), None);
    }

    #[test]
    fn mesh_lane_protocol_stale_missing_incoherent_evidence_cannot_update_policy() {
        let mut m = Mesh::new(MeshKind::Ep, true);
        m.admit(1, 10, 7, None, Some(3));
        for s in 0..3 {
            script_matching(&m, 1, s, 8);
        }
        let b = budgets(LabRoutes::Floor, 3);
        let out1 = m.run_greedy(&[req(1, 99)], &b).unwrap();
        let ev1 = m.evidence(&out1.key);

        // Missing rank.
        let missing = m.root.merge_evidence(&ev1[..1], interval()).unwrap_err();
        assert!(matches!(missing, EvidenceError::Missing(_)), "{missing:?}");
        // Duplicate rank.
        let dup = vec![ev1[0].clone(), ev1[0].clone()];
        assert!(matches!(
            m.root.merge_evidence(&dup, interval()).unwrap_err(),
            EvidenceError::Incoherent(_)
        ));
        // Incoherent counts: a rank crossed one extra exchange.
        let mut bad = ev1.clone();
        bad[1].counts.target_exchanges += 1;
        assert!(matches!(
            m.root.merge_evidence(&bad, interval()).unwrap_err(),
            EvidenceError::Incoherent(_)
        ));
        let mut bad = ev1.clone();
        bad[0].counts.row_groups += 1;
        assert!(matches!(
            m.root.merge_evidence(&bad, interval()).unwrap_err(),
            EvidenceError::Incoherent(_)
        ));
        // Counts that disagree with the decision.
        let mut bad = ev1.clone();
        bad[0].counts.consumed_rows += 1;
        assert!(matches!(
            m.root.merge_evidence(&bad, interval()).unwrap_err(),
            EvidenceError::Incoherent(_)
        ));
        // Stale key (other topology generation).
        let mut stale = ev1.clone();
        for e in &mut stale {
            e.key.topology_generation += 1;
        }
        assert!(matches!(
            m.root.merge_evidence(&stale, interval()).unwrap_err(),
            EvidenceError::Stale(_)
        ));

        // Good merge of step 1, then step 2 published: step-1 receipts are stale.
        let merged1 = m.root.merge_evidence(&ev1, interval()).unwrap();
        m.run(Some(&merged1), &[req(1, 99)], &b, &mut GreedyRule)
            .unwrap();
        assert_eq!(m.root.counters().observations_applied, 1);
        let stale_merge = m.root.merge_evidence(&ev1, interval()).unwrap_err();
        assert!(
            matches!(stale_merge, EvidenceError::Stale(_)),
            "{stale_merge:?}"
        );
        // A stale merged object is refused by plan_window and changes nothing.
        let fit = m.root.cost_fit();
        let before = m.root.counters();
        let err = m
            .root
            .plan_window(Some(&merged1), &[req(1, 99)], &b)
            .unwrap_err();
        assert!(matches!(err, ProtocolError::StaleEvidence(_)), "{err:?}");
        assert_eq!(m.root.cost_fit(), fit);
        assert_eq!(m.root.counters(), before);
        assert_eq!(
            m.root.phase(),
            StepPhase::Published,
            "refused plan leaves the root startable"
        );

        // Missing evidence: the price is dropped; the fit is untouched.
        let fit_pre = m.root.cost_fit();
        m.run(None, &[req(1, 99)], &b, &mut GreedyRule).unwrap();
        assert_eq!(m.root.counters().observations_dropped, 1);
        assert_eq!(m.root.cost_fit(), fit_pre);
    }

    #[test]
    fn mesh_lane_protocol_unpriced_evidence_spends_budget_without_training_fit() {
        let mut m = Mesh::new(MeshKind::Ep, true);
        m.admit(1, 10, 7, None, Some(3));
        script_matching(&m, 1, 0, 8);
        script_matching(&m, 1, 1, 8);
        let b = budgets(LabRoutes::Floor, 3);
        let out = m.run_greedy(&[req(1, 99)], &b).unwrap();
        let fit = m.root.cost_fit();
        for (case, iv, warm) in [
            (
                "prefill",
                ControllerInterval {
                    wall_us: 5e4,
                    prefill_ran: true,
                },
                false,
            ),
            (
                "nan wall",
                ControllerInterval {
                    wall_us: f64::NAN,
                    prefill_ran: false,
                },
                false,
            ),
            ("warm bind", interval(), true),
        ] {
            let mut ev = m.evidence(&out.key);
            ev[0].unpriced = warm;
            let merged = m.root.merge_evidence(&ev, iv).unwrap();
            assert!(!merged.priced, "{case}");
            assert!(merged.unpriced_reason.is_some());
        }
        // An incomplete rank is unpriced too.
        let mut ev = m.evidence(&out.key);
        ev[1].completed = StepPhase::Verified;
        let merged = m.root.merge_evidence(&ev, interval()).unwrap();
        assert!(!merged.priced);
        let out2 = m
            .run(Some(&merged), &[req(1, 99)], &b, &mut GreedyRule)
            .unwrap();
        assert_eq!(
            m.root.cost_fit(),
            fit,
            "an unpriced window cannot train the fit"
        );
        assert_eq!(m.root.counters().observations_applied, 1);
        // Contrast: a priced merge of the next step does move the fit.
        script_matching(&m, 1, 2, 8);
        let ev2 = m.evidence(&out2.key);
        let merged2 = m.root.merge_evidence(&ev2, interval()).unwrap();
        assert!(merged2.priced);
        m.run(Some(&merged2), &[req(1, 99)], &b, &mut GreedyRule)
            .unwrap();
        assert_ne!(m.root.cost_fit(), fit);
    }

    #[test]
    fn mesh_lane_protocol_pp_wavefront_critical_path_and_edge_coherence() {
        let mut m = Mesh::new(MeshKind::Pp, false);
        for t in 1..=2u64 {
            m.admit(t, 10, 7, None, Some(3));
            script_matching(&m, t, 0, 8);
        }
        let mut b = budgets(LabRoutes::Batched, 3);
        b.pp_microbatch_lanes = Some(1);
        let out = m.run_greedy(&[req(1, 99), req(2, 99)], &b).unwrap();
        let mut ev = m.evidence(&out.key);
        // band 0 (input) and band 1 (output): fill/drain wavefront.
        let node = |band, microbatch, s, e| NodeSpan {
            band,
            microbatch,
            start_us: s,
            end_us: e,
        };
        ev[0].nodes = vec![node(0, 0, 0.0, 100.0), node(0, 1, 100.0, 200.0)];
        ev[1].nodes = vec![node(1, 0, 100.0, 200.0), node(1, 1, 200.0, 300.0)];
        ev[1].phases.push(PhaseTiming {
            phase: TimedPhase::Draft,
            us: 50.0,
            synchronized: true,
        });
        let merged = m.root.merge_evidence(&ev, interval()).unwrap();
        // Wavefront interval 300 (not max band duration 200, not the sum 400),
        // plus the root-only head phase once.
        assert_eq!(merged.critical_path_us, 350.0);
        // The sequential kill-switch arm sums non-overlapping spans.
        let mut seq = Mesh::new(MeshKind::Pp, false);
        for t in 1..=2u64 {
            seq.admit(t, 10, 7, None, Some(3));
            script_matching(&seq, t, 0, 8);
        }
        let b = budgets(LabRoutes::Batched, 3);
        let out = seq.run_greedy(&[req(1, 99), req(2, 99)], &b).unwrap();
        let mut ev = seq.evidence(&out.key);
        ev[0].nodes = vec![node(0, 0, 0.0, 100.0)];
        ev[1].nodes = vec![node(1, 0, 100.0, 200.0)];
        let merged = seq.root.merge_evidence(&ev, interval()).unwrap();
        assert_eq!(merged.critical_path_us, 200.0);
        // Incoherent PP counts: head work on the non-output band; edge payload mismatch.
        let mut bad = ev.clone();
        bad[0].counts.head_draft_calls = 1;
        assert!(matches!(
            seq.root.merge_evidence(&bad, interval()).unwrap_err(),
            EvidenceError::Incoherent(_)
        ));
        let mut bad = ev.clone();
        bad[1].counts.edge_bytes += 1;
        assert!(matches!(
            seq.root.merge_evidence(&bad, interval()).unwrap_err(),
            EvidenceError::Incoherent(_)
        ));
        let mut bad = ev.clone();
        bad[0].counts.edge_count += 1;
        bad[1].counts.edge_count += 1;
        assert!(matches!(
            seq.root.merge_evidence(&bad, interval()).unwrap_err(),
            EvidenceError::Incoherent(_)
        ));
        // An EP gather on PP is incoherent too.
        let mut bad = ev.clone();
        bad[1].counts.target_exchanges = 48;
        assert!(matches!(
            seq.root.merge_evidence(&bad, interval()).unwrap_err(),
            EvidenceError::Incoherent(_)
        ));
    }

    // ---- identity, tickets, lifecycle (bullet 4) --------------------------------

    #[test]
    fn mesh_lane_protocol_stale_epoch_release_and_reuse() {
        let mut m = Mesh::new(MeshKind::Ep, false);
        let e1 = m.admit(5, 10, 7, None, Some(3));
        assert!(
            matches!(
                m.root.admit_lane(LaneAdmission {
                    epoch: RequestEpoch {
                        request_tag: 5,
                        owner_generation: 2
                    },
                    position: 0,
                    seed: 0,
                    eos: None,
                    rng_seed: 0,
                    prompt: vec![],
                    spec_k: None,
                    head: HeadState::Free,
                    copy: false,
                    head_lag: Vec::new(),
                }),
                Err(ProtocolError::Config(_))
            ),
            "a live request cannot hold two generations"
        );
        m.root.release_lane(e1).unwrap();
        for r in &mut m.ranks {
            r.release_lane(&e1).unwrap();
        }
        // Unknown after release.
        let err = m
            .root
            .plan_window(None, &[req(5, 9)], &budgets(LabRoutes::Batched, 3))
            .unwrap_err();
        assert_eq!(err, ProtocolError::UnknownLane(e1));
        // Re-admit the tag under a newer generation: the old epoch is stale.
        let e2 = RequestEpoch {
            request_tag: 5,
            owner_generation: 2,
        };
        let a = m
            .root
            .admit_lane(LaneAdmission {
                epoch: e2,
                position: 77,
                seed: 9,
                eos: None,
                rng_seed: 5,
                prompt: vec![8, 8],
                spec_k: Some(3),
                head: HeadState::Aligned,
                copy: false,
                head_lag: Vec::new(),
            })
            .unwrap();
        for r in &mut m.ranks {
            r.admit_lane(&a).unwrap();
        }
        assert!(
            a.lane_generation > 1,
            "lane generation is monotonic across reuse"
        );
        let err = m
            .root
            .plan_window(None, &[req(5, 9)], &budgets(LabRoutes::Batched, 3))
            .unwrap_err();
        assert_eq!(err, ProtocolError::StaleEpoch(e1));
        // Duplicate lane in one plan; unadmitted epoch generation 0.
        let mut dup = req(5, 9);
        dup.epoch = e2;
        assert!(matches!(
            m.root
                .plan_window(None, &[dup.clone(), dup], &budgets(LabRoutes::Batched, 3)),
            Err(ProtocolError::Config(_))
        ));
        // A rank holding a stale lane generation rejects the whole step in preflight.
        let mut m2 = Mesh::new(MeshKind::Ep, false);
        let e = epoch(9);
        let a = m2
            .root
            .admit_lane(LaneAdmission {
                epoch: e,
                position: 5,
                seed: 1,
                eos: None,
                rng_seed: 1,
                prompt: vec![],
                spec_k: Some(3),
                head: HeadState::Aligned,
                copy: false,
                head_lag: Vec::new(),
            })
            .unwrap();
        m2.ranks[0].admit_lane(&a).unwrap();
        let stale = LaneAdmit {
            lane_generation: a.lane_generation + 41,
            ..a.clone()
        };
        m2.ranks[1].admit_lane(&stale).unwrap();
        script_matching(&m2, 9, 0, 8);
        let err = m2
            .run_greedy(&[req(9, 9)], &budgets(LabRoutes::Batched, 3))
            .unwrap_err();
        match err {
            ProtocolError::Preflight(v) => {
                assert_eq!(v.len(), 1);
                assert_eq!(v[0].0, 1);
                assert!(v[0].1.contains("stale lane generation"), "{v:?}");
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn mesh_lane_protocol_preflight_rejection_rejects_whole_step_before_device_work() {
        let mut m = Mesh::new(MeshKind::Ep, false);
        m.admit(1, 10, 7, None, Some(3));
        m.admit(2, 10, 7, None, Some(3));
        for t in 1..=2 {
            script_matching(&m, t, 0, 8);
        }
        let before = (m.root.rng_probe(epoch(1)), m.root.lane_position(epoch(1)));
        m.ranks[1].capacity_error = Some("cannot map lane 2 arenas".to_string());
        let b = budgets(LabRoutes::Batched, 3);
        let err = m.run_greedy(&[req(1, 99), req(2, 99)], &b).unwrap_err();
        assert_eq!(
            err,
            ProtocolError::Preflight(vec![(1, "cannot map lane 2 arenas".to_string())])
        );
        // No collective ran anywhere, and nothing was quarantined or published.
        for r in &m.ranks {
            assert!(
                r.calls.iter().all(|c| matches!(c, Call::Begin(_))),
                "{:?}",
                r.calls
            );
            assert!(!r.session.is_quarantined());
        }
        assert!(m.root.quarantined().is_none());
        assert_eq!(m.root.phase(), StepPhase::Idle);
        assert_eq!(
            (m.root.rng_probe(epoch(1)), m.root.lane_position(epoch(1))),
            before
        );
        // The rank is usable again once capacity returns: same plan retried.
        m.ranks[1].capacity_error = None;
        let out = m.run_greedy(&[req(1, 99), req(2, 99)], &b).unwrap();
        assert_eq!(out.lanes.len(), 2);
    }

    #[test]
    fn mesh_lane_protocol_multiple_lane_tickets_are_distinct_and_checked() {
        let mut m = Mesh::new(MeshKind::Ep, false);
        for t in 1..=3u64 {
            m.admit(t, 10, 7, None, Some(3));
            script_matching(&m, t, 0, 8);
        }
        let reqs = [req(1, 99), req(2, 99), req(3, 99)];
        let b = budgets(LabRoutes::Batched, 3);
        m.s_plan(None, &reqs, &b).unwrap();
        m.s_ready().unwrap();
        for ready in &m.ready {
            let ReadyStatus::Ready { tickets } = &ready.status else {
                panic!()
            };
            assert_eq!(tickets.len(), 3);
            let ids: HashSet<_> = tickets
                .iter()
                .flat_map(|t| [t.target, t.head])
                .flatten()
                .collect();
            assert_eq!(
                ids.len(),
                6,
                "one target + one head ticket per lane, all distinct"
            );
        }
        m.s_draft().unwrap();
        m.s_verify().unwrap();
        m.s_decide(&mut GreedyRule).unwrap();
        let d = m.decision.clone().unwrap();
        let mut receipts: Vec<PreparedReceipt> = m
            .ranks
            .iter_mut()
            .map(|r| r.prepare_commit(&d).unwrap())
            .collect();
        // Swapped ticket identities between two lanes of one rank: refused.
        let t0 = receipts[0].lanes[0].tickets;
        receipts[0].lanes[0].tickets = receipts[0].lanes[1].tickets;
        receipts[0].lanes[1].tickets = t0;
        let err = m.root.collect_prepared(&receipts).unwrap_err();
        match err {
            ProtocolError::Aborted(rec) => {
                assert_eq!(rec.phase, StepPhase::Decided);
                assert_eq!(rec.rank, Some(0));
                assert!(rec.reason.contains("ticket identity"));
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn mesh_lane_protocol_ready_ticket_ownership_and_reuse_checked() {
        // A PP input band that reserves a head ticket violates ownership.
        let mut m = Mesh::new(MeshKind::Pp, false);
        m.admit(1, 10, 7, None, Some(3));
        script_matching(&m, 1, 0, 8);
        m.s_plan(None, &[req(1, 99)], &budgets(LabRoutes::Batched, 3))
            .unwrap();
        let start = m.start.clone().unwrap();
        let mut ready: Vec<RankReady> =
            m.ranks.iter_mut().map(|r| r.begin_window(&start)).collect();
        let ReadyStatus::Ready { tickets } = &ready[0].status else {
            panic!()
        };
        assert!(
            tickets[0].head.is_none(),
            "the input band holds no head ticket"
        );
        assert!(tickets[0].target.is_some());
        let ReadyStatus::Ready { tickets } = &mut ready[0].status else {
            panic!()
        };
        tickets[0].head = Some(TicketId(999));
        let err = m.root.collect_ready(&ready).unwrap_err();
        assert!(
            matches!(&err, ProtocolError::Aborted(r) if r.reason.contains("ownership")),
            "{err:?}"
        );
    }

    // ---- cancellation (bullet 4) ------------------------------------------------

    #[test]
    fn mesh_lane_protocol_cancel_before_and_after_verify() {
        for cancel_at in ["idle", "drafted", "verified", "decided"] {
            let mut m = Mesh::new(MeshKind::Ep, false);
            m.admit(1, 10, 7, None, Some(3));
            m.admit(2, 10, 7, None, Some(3));
            for t in 1..=2 {
                script_matching(&m, t, 0, 8);
            }
            let reqs = [req(1, 99), req(2, 99)];
            let b = budgets(LabRoutes::Batched, 3);
            if cancel_at == "idle" {
                // Between steps the lane leaves at once and never reaches a plan.
                assert_eq!(
                    m.root.cancel_lane(epoch(1)).unwrap(),
                    CancelOutcome::Released
                );
                assert!(m.root.generated(epoch(1)).is_none());
                assert!(matches!(
                    m.root.plan_window(None, &reqs, &b),
                    Err(ProtocolError::UnknownLane(_))
                ));
                continue;
            }
            m.s_plan(None, &reqs, &b).unwrap();
            m.s_ready().unwrap();
            m.s_draft().unwrap();
            let mut cancelled = false;
            let mut cancel = |m: &mut Mesh, phase: StepPhase| {
                assert_eq!(
                    m.root.cancel_lane(epoch(1)).unwrap(),
                    CancelOutcome::Deferred { phase }
                );
                cancelled = true;
            };
            if cancel_at == "drafted" {
                cancel(&mut m, StepPhase::Drafted);
            }
            m.s_verify().unwrap();
            if cancel_at == "verified" {
                cancel(&mut m, StepPhase::Verified);
            }
            m.s_decide(&mut GreedyRule).unwrap();
            if cancel_at == "decided" {
                cancel(&mut m, StepPhase::Decided);
            }
            assert!(cancelled);
            m.s_prepare().unwrap();
            let out = m.s_publish();
            // The schedule was untouched (both lanes ran every phase on every rank)...
            assert_eq!(out.lanes.len(), 2);
            assert!(m.ranks[0]
                .calls
                .iter()
                .any(|c| matches!(c, Call::Verify(_, rows, _) if rows.len() == 2)));
            // ...but the cancelled lane streams nothing and is gone with its RNG/policy.
            let l1 = lane_out(&out, 1);
            assert!(l1.cancelled && l1.emitted.is_empty() && !l1.terminal);
            assert!(m.root.generated(epoch(1)).is_none());
            assert!(m.root.rng_probe(epoch(1)).is_none());
            // The neighbour published normally.
            let l2 = lane_out(&out, 2);
            assert!(!l2.cancelled);
            assert_eq!(m.root.generated(epoch(2)).unwrap(), l2.emitted.as_slice());
            // A cancelled lane is already gone from the root.
            assert!(m.root.release_lane(epoch(1)).is_err());
        }
    }

    // ---- failure => no publication (bullet 4) -------------------------------------

    #[test]
    fn mesh_lane_protocol_failure_before_prepare_publishes_nothing() {
        for (kind, fail, rank, phase) in [
            (MeshKind::Ep, FailAt::Draft(0), 1usize, StepPhase::Armed),
            (MeshKind::Ep, FailAt::Draft(1), 0, StepPhase::Armed),
            (MeshKind::Ep, FailAt::Verify, 1, StepPhase::Drafted),
            (MeshKind::Ep, FailAt::Prepare, 1, StepPhase::Decided),
            (MeshKind::Ep, FailAt::Prepare, 0, StepPhase::Decided),
            (MeshKind::Pp, FailAt::Verify, 0, StepPhase::Drafted),
            (MeshKind::Pp, FailAt::Prepare, 0, StepPhase::Decided),
            (MeshKind::Pp, FailAt::Draft(0), 1, StepPhase::Armed),
        ] {
            let mut m = Mesh::new_with(kind, false, Some(copy_cfg()));
            for t in 1..=2 {
                m.admit(t, 30, 7, None, Some(3));
                script_matching(&m, t, 0, 8);
            }
            m.ranks[rank].fail_at = Some(fail);
            let pre: Vec<_> = (1..=2)
                .map(|t| (m.root.rng_probe(epoch(t)), m.root.lane_position(epoch(t))))
                .collect();
            let err = m
                .run(
                    None,
                    &[req(1, 99), req(2, 99)],
                    &budgets(LabRoutes::Batched, 3),
                    &mut DrawRule,
                )
                .unwrap_err();
            let ProtocolError::Aborted(rec) = err else {
                panic!("{kind:?} {fail:?}: {err:?}")
            };
            assert_eq!(rec.phase, phase, "{kind:?} {fail:?}");
            assert!(rec.reason.contains(&format!("rank {rank}")), "{rec:?}");
            // Quarantine: the root and every rank, no fallback.
            assert!(m.root.quarantined().is_some());
            assert!(
                m.ranks.iter().all(|r| r.session.is_quarantined()),
                "{kind:?} {fail:?}"
            );
            // Nothing published anywhere: no IDs, no RNG advance, no position/seed.
            assert!(m.ranks.iter().all(|r| r.published.is_empty()));
            let post: Vec<_> = (1..=2)
                .map(|t| (m.root.rng_probe(epoch(t)), m.root.lane_position(epoch(t))))
                .collect();
            assert_eq!(pre, post, "{kind:?} {fail:?}");
            assert!(m.root.generated(epoch(1)).unwrap().is_empty());
            assert_eq!(
                m.root.copy_history(epoch(1)).unwrap().tokens(),
                &[1, 2, 3, 1, 7]
            );
            // The mesh stays down.
            let again = m
                .root
                .plan_window(None, &[req(1, 99)], &budgets(LabRoutes::Batched, 3))
                .unwrap_err();
            assert_eq!(again, ProtocolError::Aborted(rec.clone()));
            // Idempotent abort: the first record wins, any phase/reason.
            let key = rec.key.clone();
            let second = m
                .root
                .abort_step(key.as_ref(), StepPhase::Prepared, "later reason")
                .unwrap();
            assert_eq!(second, rec);
            for r in &mut m.ranks {
                let n = r.aborts.len();
                r.abort_step(key.as_ref().unwrap(), StepPhase::Prepared, "again");
                assert_eq!(r.aborts.len(), n + 1);
                assert!(r.session.is_quarantined());
            }
        }
    }

    #[test]
    fn mesh_lane_protocol_nothing_published_until_all_prepared() {
        let mut m = Mesh::new_with(MeshKind::Ep, false, Some(copy_cfg()));
        m.admit(1, 10, 7, None, Some(3));
        script_matching(&m, 1, 0, 2);
        let e = epoch(1);
        let rng0 = m.root.rng_probe(e).unwrap();
        let reqs = [req(1, 99)];
        let b = budgets(LabRoutes::Batched, 3);
        m.s_plan(None, &reqs, &b).unwrap();
        let unchanged = |m: &Mesh| {
            m.root.generated(e).unwrap().is_empty()
                && m.root.lane_position(e) == Some((10, 7))
                && m.root.copy_history(e).unwrap().tokens() == &[1u32, 2, 3, 1, 7][..]
        };
        // Calling a later phase out of order is a caller error and changes nothing.
        assert_eq!(
            m.root.publish_commit().unwrap_err(),
            ProtocolError::Phase {
                op: "publish_commit",
                actual: StepPhase::Planned
            }
        );
        m.s_ready().unwrap();
        m.s_draft().unwrap();
        m.s_verify().unwrap();
        assert!(unchanged(&m));
        let d = m.s_decide(&mut DrawRule).unwrap();
        assert!(unchanged(&m), "a decision is staged, not published");
        assert_eq!(
            m.root.rng_probe(e).unwrap(),
            rng0,
            "the RNG successor is staged"
        );
        assert!(
            m.root.publish_commit().is_err(),
            "Decided is not publishable"
        );
        // One rank's receipt missing: not prepared, still nothing published.
        let partial: Vec<PreparedReceipt> = vec![m.ranks[0].prepare_commit(&d).unwrap()];
        let err = m.root.collect_prepared(&partial).unwrap_err();
        assert!(
            matches!(&err, ProtocolError::Aborted(r) if r.reason.contains("no prepared receipt")),
            "{err:?}"
        );
        assert!(unchanged(&m));
        assert!(m.root.publish_commit().is_err());
        assert!(m.ranks.iter().all(|r| r.published.is_empty()));
    }

    #[test]
    fn mesh_lane_protocol_publish_applies_all_staged_state_once() {
        let mut m = Mesh::new_with(MeshKind::Ep, false, Some(copy_cfg()));
        m.admit(1, 10, 7, None, Some(3));
        script_matching(&m, 1, 0, 2);
        let e = epoch(1);
        let rng0 = m.root.rng_probe(e).unwrap();
        m.s_through_prepared(
            &[req(1, 99)],
            &budgets(LabRoutes::Batched, 3),
            &mut DrawRule,
        );
        assert_eq!(m.root.phase(), StepPhase::Prepared);
        assert!(m.root.generated(e).unwrap().is_empty());
        let out = m.s_publish();
        let l = lane_out(&out, 1);
        assert_eq!(m.root.generated(e).unwrap(), l.emitted.as_slice());
        assert_eq!(
            m.root.copy_history(e).unwrap().tokens().len(),
            5 + l.emitted.len()
        );
        assert_eq!(
            m.root.lane_position(e).unwrap(),
            (10 + l.consumed_rows, l.next_seed)
        );
        assert_ne!(m.root.rng_probe(e).unwrap(), rng0);
        assert_eq!(m.root.counters().steps_published, 1);
        assert!(m
            .ranks
            .iter()
            .all(|r| r.published == vec![out.key.step_seq]));
        // Published twice is a phase error.
        assert!(m.root.publish_commit().is_err());
    }

    #[test]
    fn mesh_lane_protocol_abort_from_every_phase_is_idempotent_and_drops_staged_state() {
        for stop in 0..6 {
            let mut m = Mesh::new(MeshKind::Ep, false);
            m.admit(1, 10, 7, None, Some(3));
            script_matching(&m, 1, 0, 3);
            let e = epoch(1);
            let rng0 = m.root.rng_probe(e).unwrap();
            let reqs = [req(1, 99)];
            let b = budgets(LabRoutes::Batched, 3);
            let start = m.s_plan(None, &reqs, &b).unwrap();
            let mut phase = StepPhase::Planned;
            if stop >= 1 {
                m.s_ready().unwrap();
                phase = StepPhase::Armed;
            }
            if stop >= 2 {
                m.s_draft().unwrap();
                phase = StepPhase::Drafted;
            }
            if stop >= 3 {
                m.s_verify().unwrap();
                phase = StepPhase::Verified;
            }
            if stop >= 4 {
                m.s_decide(&mut DrawRule).unwrap();
                phase = StepPhase::Decided;
            }
            if stop >= 5 {
                m.s_prepare().unwrap();
                phase = StepPhase::Prepared;
            }
            assert_eq!(m.root.phase(), phase);
            let rec = m
                .root
                .abort_step(Some(&start.key), phase, "operator timeout")
                .unwrap();
            assert_eq!(rec.phase, phase);
            let rec2 = m
                .root
                .abort_step(Some(&start.key), StepPhase::Idle, "different")
                .unwrap();
            assert_eq!(rec, rec2);
            assert_eq!(m.root.phase(), StepPhase::Aborted);
            assert_eq!(m.root.rng_probe(e).unwrap(), rng0);
            assert!(m.root.generated(e).unwrap().is_empty());
            assert!(matches!(
                m.root.publish_commit(),
                Err(ProtocolError::Aborted(_))
            ));
            assert!(matches!(
                m.root.cancel_lane(e),
                Err(ProtocolError::Aborted(_))
            ));
            assert!(matches!(
                m.root.next_draft_round(),
                Err(ProtocolError::Aborted(_))
            ));
        }
        // A stale abort (other step's key) neither aborts nor quarantines.
        let mut m = Mesh::new(MeshKind::Ep, false);
        m.admit(1, 10, 7, None, Some(3));
        script_matching(&m, 1, 0, 3);
        let start = m
            .s_plan(None, &[req(1, 99)], &budgets(LabRoutes::Batched, 3))
            .unwrap();
        let mut other = start.key.clone();
        other.step_seq += 5;
        assert!(m
            .root
            .abort_step(Some(&other), StepPhase::Planned, "stale")
            .is_err());
        assert!(m.root.quarantined().is_none());
        assert_eq!(m.root.phase(), StepPhase::Planned);
    }

    // ---- followers cannot decide (bullet 5, host half) --------------------------

    #[test]
    fn mesh_lane_protocol_only_the_root_can_build_a_root() {
        let cfg = RootConfig {
            topology_generation: 1,
            stage: StagePolicy {
                moe_layers: 48,
                moe_once: true,
                stream_bf16: false,
                all_rows: LaneAllRowsRule::never(),
            },
            floor_enabled: false,
        };
        let ep = world(MeshKind::Ep);
        assert!(MeshRoot::new(ep[0], &ep, cfg).is_ok());
        assert!(
            matches!(
                MeshRoot::new(ep[1], &ep, cfg),
                Err(ProtocolError::Config(_))
            ),
            "EP follower"
        );
        let pp = world(MeshKind::Pp);
        assert!(
            matches!(
                MeshRoot::new(pp[0], &pp, cfg),
                Err(ProtocolError::Config(_))
            ),
            "PP non-output band"
        );
        assert!(
            MeshRoot::new(pp[1], &pp, cfg).is_ok(),
            "the PP root is the output band, rank 1 here"
        );
        // A rank claiming root that is not the world's root.
        assert!(MeshRoot::new(
            RankOwnership::ep(0),
            &[RankOwnership::ep(1), RankOwnership::ep(2)],
            cfg
        )
        .is_err());
        // Ill-formed worlds.
        let mut two_roots = ep.clone();
        two_roots[1].root = true;
        assert!(validate_world(&two_roots).is_err());
        let mut no_head = ep.clone();
        no_head[1].head = false;
        assert!(
            validate_world(&no_head).is_err(),
            "EP ranks all run the matched head calls"
        );
        let mut pp_head = pp.clone();
        pp_head[0].head = true;
        assert!(
            validate_world(&pp_head).is_err(),
            "PP head is output-band only"
        );
        assert!(validate_world(&[ep[0], pp[1]]).is_err(), "mixed topologies");
        assert!(validate_world(&[]).is_err());
        assert!(validate_world(&[ep[0], ep[0]]).is_err(), "duplicate rank");
    }

    #[test]
    fn mesh_lane_protocol_follower_proposals_or_sampler_output_abort_the_step() {
        for (kind, rogue, spec_k, expect, expect_rank) in [
            (
                MeshKind::Ep,
                1usize,
                Some(3usize),
                "follower returned proposals",
                1usize,
            ),
            (
                MeshKind::Ep,
                1,
                None,
                "non-sampler returned target output",
                1,
            ),
            (
                MeshKind::Pp,
                0,
                Some(3),
                "non-sampler returned target output",
                0,
            ),
        ] {
            let mut m = Mesh::new(kind, false);
            m.admit(1, 10, 7, None, spec_k);
            script_matching(&m, 1, 0, 8);
            m.ranks[rogue].rogue_sampler_output = true;
            let err = m
                .run_greedy(&[req(1, 99)], &budgets(LabRoutes::Batched, 3))
                .unwrap_err();
            let ProtocolError::Aborted(rec) = err else {
                panic!("{err:?}")
            };
            assert!(rec.reason.contains(expect), "{kind:?}: {rec:?}");
            assert_eq!(rec.rank, Some(expect_rank));
            // A PP input band is never dispatched head work and an AR lane has
            // no draft rounds: those rogue outputs surface at collect_verify.
            assert!(m
                .ranks
                .iter()
                .all(|r| r.published.is_empty() && r.session.is_quarantined()));
        }
    }

    // ---- X2: the draft split ----------------------------------------------------

    /// An EP mesh with `lanes` spec lanes admitted and scripted; the root's draft-split flag
    /// set directly.
    fn split_mesh(lanes: u64, split: bool) -> Mesh {
        let mut m = Mesh::new(MeshKind::Ep, false);
        m.root.draft_split = split;
        for tag in 1..=lanes {
            m.admit(tag, 10, 7, None, Some(3));
            script_matching(&m, tag, 0, 8);
        }
        m
    }

    fn split_reqs(lanes: u64) -> Vec<LaneRequest> {
        (1..=lanes).map(|t| req(t, 99)).collect()
    }

    fn plain_plans(lanes: u64) -> Vec<LanePlan> {
        let mut m = split_mesh(lanes, false);
        m.s_plan(None, &split_reqs(lanes), &budgets(LabRoutes::Batched, 3))
            .unwrap()
            .lanes
    }

    fn owners_of(plans: &[LanePlan]) -> Vec<Option<usize>> {
        plans.iter().map(|l| l.head_rank).collect()
    }

    #[test]
    fn mesh_lane_protocol_promotion_splits_head_lanes_evenly_in_plan_order() {
        let mut plans = plain_plans(8);
        assert!(plans.iter().all(|l| l.head_rank.is_none()));
        let mut owned = [0usize, 0];
        promote_head_owners(&[0, 1], &mut owned, &mut plans);
        let want: Vec<Option<usize>> = (0..8).map(|i| Some(i % 2)).collect();
        assert_eq!(owners_of(&plans), want);
        assert_eq!(owned, [4, 4]);
        // A second promotion changes nothing: owners are one-way and never move.
        promote_head_owners(&[0, 1], &mut owned, &mut plans);
        assert_eq!(owners_of(&plans), want);
        assert_eq!(owned, [4, 4]);
    }

    #[test]
    fn mesh_lane_protocol_promotion_fills_the_least_loaded_rank_and_ties_go_low() {
        let mut plans = plain_plans(8);
        for l in &mut plans[..3] {
            l.head_rank = Some(0);
        }
        let mut owned = [3usize, 0];
        promote_head_owners(&[0, 1], &mut owned, &mut plans);
        assert_eq!(
            owners_of(&plans),
            [0, 0, 0, 1, 1, 1, 0, 1].map(Some).to_vec()
        );
        assert_eq!(owned, [4, 4]);
    }

    #[test]
    fn mesh_lane_protocol_promotion_needs_two_live_heads_and_skips_free_lanes() {
        // One head lane in the window: it stays replicated.
        let mut plans = plain_plans(4);
        for l in &mut plans[1..] {
            l.head = HeadState::Free;
        }
        let mut owned = [0usize, 0];
        promote_head_owners(&[0, 1], &mut owned, &mut plans);
        assert!(plans.iter().all(|l| l.head_rank.is_none()));
        assert_eq!(owned, [0, 0]);
        // Two head lanes among four: the Free lanes keep `None`.
        let mut plans = plain_plans(4);
        plans[1].head = HeadState::Free;
        plans[3].head = HeadState::Free;
        promote_head_owners(&[0, 1], &mut owned, &mut plans);
        assert_eq!(owners_of(&plans), vec![Some(0), None, Some(1), None]);
        // A single head rank never splits.
        let mut plans = plain_plans(4);
        let mut one = [0usize];
        promote_head_owners(&[0], &mut one, &mut plans);
        assert!(plans.iter().all(|l| l.head_rank.is_none()));
    }

    #[test]
    fn mesh_lane_protocol_heads_lane_follows_ownership_and_the_plan_digest_carries_it() {
        let mut plans = plain_plans(2);
        let (r0, r1) = (RankOwnership::ep(0), RankOwnership::ep(1));
        assert!(heads_lane(&r0, &plans[0]) && heads_lane(&r1, &plans[0]));
        let replicated = {
            let mut d = Digest::new();
            lane_plan_digest(&mut d, &plans[0]);
            d.finish()
        };
        plans[0].head_rank = Some(1);
        assert!(!heads_lane(&r0, &plans[0]) && heads_lane(&r1, &plans[0]));
        let owned = {
            let mut d = Digest::new();
            lane_plan_digest(&mut d, &plans[0]);
            d.finish()
        };
        assert_ne!(replicated, owned);
        plans[0].head_rank = Some(0);
        let other = {
            let mut d = Digest::new();
            lane_plan_digest(&mut d, &plans[0]);
            d.finish()
        };
        assert_ne!(owned, other);
        // A head-free lane is headed by nobody, owned or not.
        plans[0].head = HeadState::Free;
        assert!(!heads_lane(&r0, &plans[0]) && !heads_lane(&r1, &plans[0]));
    }

    #[test]
    fn mesh_lane_protocol_draft_split_runs_each_lane_on_its_owner_with_no_gathers() {
        let b = budgets(LabRoutes::Batched, 3);
        let reqs = split_reqs(8);
        let mut m = split_mesh(8, true);
        let start = m.s_plan(None, &reqs, &b).unwrap();
        assert_eq!(
            owners_of(&start.lanes),
            (0..8).map(|i| Some(i % 2)).collect::<Vec<_>>()
        );
        m.s_ready().unwrap();
        for (r, rd) in m.ready.iter().enumerate() {
            let ReadyStatus::Ready { tickets } = &rd.status else {
                panic!("{rd:?}")
            };
            for (t, l) in tickets.iter().zip(&start.lanes) {
                assert!(t.target.is_some());
                assert_eq!(t.head.is_some(), l.head_rank == Some(r), "rank {r}");
            }
        }
        let mut rounds = 0usize;
        while let Some(round) = m.root.next_draft_round().unwrap() {
            assert_eq!(round.ops.len(), 8);
            let mut res = Vec::new();
            for r in m.ranks.iter_mut() {
                let x = r.run_draft_round(&round).unwrap();
                assert_eq!((x.ops_executed, x.head_gathers), (4, 0), "rank {}", x.rank);
                assert_eq!(x.proposals.as_ref().map(Vec::len), Some(4));
                res.push(x);
            }
            m.root.collect_draft(&round, &res).unwrap();
            rounds += 1;
        }
        assert!(rounds >= 1);
        let plan = m.s_verify().unwrap();
        assert_eq!(plan.ledger.head_draft_calls, 8 * rounds);
        assert_eq!(
            plan.ledger.head_draft_calls_by_rank,
            vec![4 * rounds, 4 * rounds]
        );
        m.s_decide(&mut GreedyRule).unwrap();
        m.s_prepare().unwrap();
        for (r, rc) in m.receipts.iter().enumerate() {
            for (pl, l) in rc.lanes.iter().zip(&start.lanes) {
                assert_eq!(pl.head_end.is_some(), l.head_rank == Some(r), "rank {r}");
                assert_eq!(pl.head_append.is_some(), l.head_rank == Some(r));
            }
        }
        let out = m.s_publish();
        // Each rank ran only its own lanes' ops, in round order.
        for (r, ex) in m.ranks.iter().enumerate() {
            let mut ops = 0;
            for c in &ex.calls {
                if let Call::Draft(_, o) = c {
                    ops += o.len();
                    assert!(o.iter().all(|(k, _, _)| start
                        .lanes
                        .iter()
                        .find(|l| l.key == *k)
                        .unwrap()
                        .head_rank
                        == Some(r)));
                }
            }
            assert_eq!(ops, 4 * rounds);
            assert_eq!(ex.counts[&out.key].head_draft_calls, 4 * rounds);
        }
        let merged = m.merged(&out);
        assert_eq!(merged.counts.head_draft_calls, 8 * rounds);
        // The served window is the replicated incumbent's, lane for lane.
        let mut base = split_mesh(8, false);
        let (base_start, base_out) = base.step(&reqs, &b);
        assert!(base_start.lanes.iter().all(|l| l.head_rank.is_none()));
        assert_eq!(out.lanes, base_out.lanes);
        assert_eq!(base.merged(&base_out).counts.head_draft_calls, 8 * rounds);
    }

    #[test]
    fn mesh_lane_protocol_draft_split_evidence_checks_each_rank_against_its_share() {
        let b = budgets(LabRoutes::Batched, 3);
        let mut m = split_mesh(4, true);
        let (_, out) = m.step(&split_reqs(4), &b);
        let ev = m.evidence(&out.key);
        assert!(m.root.merge_evidence(&ev, interval()).is_ok());
        for rank in 0..2 {
            let mut bad = ev.clone();
            bad[rank].counts.head_draft_calls += 1;
            assert!(m.root.merge_evidence(&bad, interval()).is_err());
            let mut bad = ev.clone();
            bad[rank].counts.head_append_rows += 1;
            assert!(m.root.merge_evidence(&bad, interval()).is_err());
        }
        // The replicated total on one rank is wrong for an owned window.
        let mut bad = ev.clone();
        bad[0].counts.head_draft_calls = ev[0].counts.head_draft_calls * 2;
        assert!(m.root.merge_evidence(&bad, interval()).is_err());
    }

    #[test]
    fn mesh_lane_protocol_a_lone_head_lane_stays_replicated() {
        let b = budgets(LabRoutes::Batched, 3);
        let mut m = split_mesh(1, true);
        let (start, out) = m.step(&split_reqs(1), &b);
        assert!(start.lanes.iter().all(|l| l.head_rank.is_none()));
        assert_eq!(m.ranks[0].calls, m.ranks[1].calls);
        let total = m.merged(&out).counts.head_draft_calls;
        assert!(total >= 1);
        for r in &m.ranks {
            assert_eq!(r.counts[&out.key].head_draft_calls, total);
        }
    }

    #[test]
    fn mesh_lane_protocol_kill_switch_off_replays_todays_ledger() {
        let b = budgets(LabRoutes::Batched, 3);
        let mut m = split_mesh(8, false);
        let start = m.s_plan(None, &split_reqs(8), &b).unwrap();
        assert!(start.lanes.iter().all(|l| l.head_rank.is_none()));
        m.s_ready().unwrap();
        m.s_draft().unwrap();
        let plan = m.s_verify().unwrap();
        assert!(plan.ledger.head_draft_calls > 0);
        assert!(plan.ledger.head_draft_calls_by_rank.is_empty());
        m.s_decide(&mut GreedyRule).unwrap();
        m.s_prepare().unwrap();
        let out = m.s_publish();
        assert_eq!(m.ranks[0].calls, m.ranks[1].calls);
        for r in &m.ranks {
            assert_eq!(
                r.counts[&out.key].head_draft_calls,
                plan.ledger.head_draft_calls
            );
        }
        assert!(m
            .root
            .evidence_expectation()
            .is_some_and(|e| e.head_append_rows_by_rank.is_empty()));
    }

    #[test]
    fn mesh_lane_protocol_draft_split_a_rank_answering_a_peers_op_aborts() {
        let mut m = split_mesh(8, true);
        m.ranks[1].rogue_sampler_output = true;
        let err = m
            .run_greedy(&split_reqs(8), &budgets(LabRoutes::Batched, 3))
            .unwrap_err();
        let ProtocolError::Aborted(rec) = err else {
            panic!("{err:?}")
        };
        assert!(
            rec.reason
                .contains("proposals do not match the ops this rank answers"),
            "{rec:?}"
        );
        assert_eq!(rec.rank, Some(1));
        assert!(m
            .ranks
            .iter()
            .all(|r| r.published.is_empty() && r.session.is_quarantined()));
    }

    #[test]
    fn mesh_lane_protocol_a_round_mixing_owned_and_replicated_lanes_is_refused_by_the_rank() {
        let mut m = split_mesh(2, true);
        let mut start = m
            .root
            .plan_window(None, &split_reqs(2), &budgets(LabRoutes::Batched, 3))
            .unwrap();
        assert_eq!(owners_of(&start.lanes), vec![Some(0), Some(1)]);
        // The promotion rule never produces this window: forge it (and its digest).
        start.lanes[1].head_rank = None;
        start.digest = start_digest(&start.key, &start.lanes, &start.budgets, &start.stage);
        let mut s = RankSession::new(RankOwnership::ep(0));
        for l in &start.lanes {
            s.admit(&LaneAdmit {
                epoch: l.key.request_epoch,
                lane_generation: l.key.lane_generation,
                position: l.position,
                spec: true,
            })
            .unwrap();
        }
        let ready = s.begin(&start, Ok(()));
        assert!(
            matches!(ready.status, ReadyStatus::Ready { .. }),
            "{ready:?}"
        );
        let round = DraftRound {
            key: start.key.clone(),
            round: 0,
            ops: start
                .lanes
                .iter()
                .map(|l| DraftOp {
                    key: l.key,
                    position: l.position,
                    input: l.seed,
                    kind: DraftOpKind::Draft,
                })
                .collect(),
            catch_up: Vec::new(),
            vocab_shard: false,
        };
        let err = s.on_draft_round(&round).unwrap_err();
        assert!(err.reason.contains("mixes owned and replicated"), "{err:?}");
    }

    #[test]
    fn mesh_lane_protocol_rank_session_refuses_head_work_off_the_output_band() {
        let mut m = Mesh::new(MeshKind::Pp, false);
        m.admit(1, 10, 7, None, Some(3));
        script_matching(&m, 1, 0, 8);
        m.s_plan(None, &[req(1, 99)], &budgets(LabRoutes::Batched, 3))
            .unwrap();
        m.s_ready().unwrap();
        let round = m.root.next_draft_round().unwrap().unwrap();
        // The input band (rank 0) must never be handed a head round.
        let err = m.ranks[0].session.on_draft_round(&round).unwrap_err();
        assert!(err.reason.contains("without the head"), "{err:?}");
        // Its tickets held no head slot (no head state to allocate or use).
        let ReadyStatus::Ready { tickets } = &m.ready[0].status else {
            panic!()
        };
        assert!(tickets.iter().all(|t| t.head.is_none()));
        // The output band replays it.
        let ok = m.ranks[1].session.on_draft_round(&round).unwrap();
        assert!(ok.proposals.is_none(), "RankSession itself never samples");
        // Out-of-order rounds and wrong positions are refused.
        let mut again = round.clone();
        again.round = 5;
        assert!(m.ranks[1].session.on_draft_round(&again).is_err());
    }

    // ---- RNG / copy history (bullet 7) ---------------------------------------------

    #[test]
    fn mesh_lane_protocol_root_rng_invariant_to_lane_scheduling() {
        type LaneSnapshot = (Vec<u32>, u64, (usize, u32));
        fn run(plan: &[&[u64]]) -> HashMap<u64, LaneSnapshot> {
            let mut m = Mesh::new(MeshKind::Ep, false);
            for t in 1..=3u64 {
                m.admit(t, 20 * t as usize, 7, None, Some(3));
                for seq in 0..4 {
                    script_matching(&m, t, seq, ((seq + t) % 4) as usize);
                }
            }
            let b = budgets(LabRoutes::Batched, 3);
            for step in plan {
                let reqs: Vec<LaneRequest> = step.iter().map(|&t| req(t, 1000)).collect();
                m.run(None, &reqs, &b, &mut DrawRule).unwrap();
            }
            (1..=3u64)
                .map(|t| {
                    (
                        t,
                        (
                            m.root.generated(epoch(t)).unwrap().to_vec(),
                            m.root.rng_probe(epoch(t)).unwrap(),
                            m.root.lane_position(epoch(t)).unwrap(),
                        ),
                    )
                })
                .collect()
        }
        // Four windows per lane in three different schedules.
        let a = run(&[&[1, 2, 3], &[1, 2, 3], &[1, 2, 3], &[1, 2, 3]]);
        let b = run(&[&[3, 1, 2], &[2, 3, 1], &[1, 3, 2], &[3, 2, 1]]);
        let sched: Vec<&[u64]> = vec![&[1], &[2, 3], &[1], &[2, 3], &[1], &[2, 3], &[1], &[2, 3]];
        let c = run(&sched);
        assert_eq!(
            a, b,
            "lane order inside a step cannot perturb a request's stream"
        );
        assert_eq!(a.keys().count(), 3);
        assert_eq!(
            a, c,
            "interleaving with other lanes cannot perturb a request"
        );
        // Distinct requests have distinct streams.
        assert_ne!(a[&1].1, a[&2].1);
    }

    // ---- copy lane + head lag (root state) ---------------------------------------------

    fn copy_cfg() -> NgramModConfig {
        NgramModConfig {
            capacity: 1 << 10,
            n_match: 3,
            n_min: 2,
            n_max: 7,
        }
    }

    /// `20..80` twice: after the seed `20` the history continues as
    /// `21, 22, ...` from an earlier occurrence, so a copy source proposes
    /// the next tokens of the cycle and a script that emits the cycle
    /// accepts them.
    fn cycle_prompt() -> Vec<u32> {
        (20..80).chain(20..80).collect()
    }

    /// Script one window of a lane whose pending seed is cycle value `v`: the
    /// head's drafts and the target's picks both continue the cycle.
    fn script_cycle(m: &Mesh, tag: u64, seq: u64, v: u32) {
        let drafts: Vec<u32> = (1..=7).map(|i| v + i).collect();
        let picks: Vec<u32> = (1..=8).map(|i| v + i).collect();
        m.script_window(tag, seq, &drafts, &picks);
    }

    fn admit_cycle(m: &mut Mesh, tag: u64, eos: Option<u32>) -> RequestEpoch {
        m.admit_with(tag, 120, 20, eos, Some(3), cycle_prompt(), true)
    }

    /// Native `K = 3` drafting with a copy depth cap of seven (eight rows).
    fn cycle_budgets() -> WindowBudgets {
        budgets(LabRoutes::Batched, 7)
    }

    fn retired_policy() -> LaneSpecPolicy {
        LaneSpecPolicy::promoted_with_floor(
            3,
            &[hipfire_runtime::spec_economics::AGREEMENT_PRIOR; 3],
            true,
            crate::mtp_lanes::floor_env_enabled(),
        )
    }

    /// A lane at prompt `1..=30`, seed 5 at position 30, floor-retired.
    fn admit_retired(m: &mut Mesh, copy: bool) -> RequestEpoch {
        let e = m.admit_with(1, 30, 5, None, Some(3), (1..=30).collect(), copy);
        m.root.test_set_policy(e, retired_policy());
        assert_eq!(m.root.lane_retired(e), Some(true));
        e
    }

    /// The single-card step switch: an AR-only step routes the lane `ArRetired` with a lagging
    /// head (no head round, its policy untouched), and the next native step catches the owed rows
    /// up before drafting (2 -> 3 -> 2 lanes).
    #[test]
    fn mesh_lane_protocol_ar_step_lags_the_head_and_the_next_native_window_catches_up() {
        let b = cycle_budgets();
        for kind in BOTH {
            let mut m = Mesh::new(kind, false);
            let e = m.admit_with(1, 120, 20, None, Some(3), cycle_prompt(), false);
            m.root.set_ar_step(true);
            for (seq, pick) in [21u32, 22].into_iter().enumerate() {
                m.script_window(1, seq as u64, &[], &[pick]);
                let (start, out) = m.step(&[req(1, 99)], &b);
                assert_eq!(start.lanes[0].route, LaneRoute::ArRetired, "{kind:?}");
                assert!(start.lanes[0].catch_up.is_none());
                assert_eq!(lane_out(&out, 1).source.source, ProposalSource::None);
            }
            let head_rank = m.ranks.iter().find(|r| r.ownership().head).unwrap();
            assert!(
                !head_rank.calls.iter().any(|c| matches!(c, Call::Draft(..))),
                "an AR step runs no head round"
            );
            let (head, owed) = m.root.head_state(e).unwrap();
            assert!(matches!(head, HeadState::Lag { .. }), "{kind:?}: {head:?}");
            assert_eq!(owed.len(), 2, "{kind:?}");
            assert_eq!(
                m.root.lane_retired(e),
                Some(false),
                "the policy is not retired"
            );
            m.root.set_ar_step(false);
            script_cycle(&m, 1, 2, 30);
            let start = m.s_plan(None, &[req(1, 99)], &b).unwrap();
            assert!(
                matches!(start.lanes[0].route, LaneRoute::Batched { .. }),
                "{kind:?}: {:?}",
                start.lanes[0].route
            );
            assert_eq!(
                start.lanes[0].catch_up.as_ref().map(|c| c.tokens.len()),
                Some(2)
            );
        }
    }

    #[test]
    fn mesh_lane_protocol_copy_is_off_without_a_root_copy_lane() {
        let mut m = Mesh::new(MeshKind::Ep, false);
        let e = m.admit_with(1, 120, 20, None, Some(3), cycle_prompt(), true);
        assert!(m.root.copy_history(e).is_none(), "no context was built");
        script_cycle(&m, 1, 0, 20);
        let (start, out) = m.step(&[req(1, 99)], &cycle_budgets());
        assert_ne!(start.lanes[0].source, ProposalSource::Copy);
        assert!(start.lanes[0].copy_drafts.is_empty());
        assert_ne!(lane_out(&out, 1).source.source, ProposalSource::Copy);
    }

    #[test]
    fn mesh_lane_protocol_copy_history_never_crosses_epochs_and_keeps_retained_output_only() {
        use hipfire_runtime::spec_economics::AGREEMENT_PRIOR;
        let mut m = Mesh::new_with(MeshKind::Ep, false, Some(copy_cfg()));
        let e1 = admit_cycle(&mut m, 1, None);
        let prompt = cycle_prompt();
        let mut want = prompt.clone();
        want.push(20);
        assert_eq!(
            m.root.copy_history(e1).unwrap().tokens(),
            want.as_slice(),
            "the FULL prompt plus the admission seed"
        );
        assert_eq!(m.root.copy_history(e1).unwrap().epoch(), e1);

        // Window 0: two candidates accepted, the third rejected (bonus 900).
        let drafts: Vec<u32> = (21..=27).collect();
        let mut picks: Vec<u32> = (21..=28).collect();
        picks[2] = 900;
        m.script_window(1, 0, &drafts, &picks);
        let (start, out) = m.step(&[req(1, 99)], &cycle_budgets());
        assert_eq!(start.lanes[0].source, ProposalSource::Copy);
        assert_eq!(start.lanes[0].copy_drafts, vec![21, 22, 23, 24, 25]);
        let l = lane_out(&out, 1);
        assert_eq!(l.emitted, vec![21, 22, 900]);
        assert_eq!(l.source.confirm, ConfirmOutcome::Confirmed);
        // Retained output only: the rejected candidates 23.. never enter.
        want.extend([21, 22, 900]);
        assert_eq!(
            m.root.copy_history(e1).unwrap().tokens(),
            want.as_slice(),
            "history grows only by the committed tokens, at publish"
        );
        // Low acceptance does not clear anything: the shadow decays, the
        // source stays active and the prompt stays indexed history.
        let (active, agreement, first) = m.root.copy_shadow(e1).unwrap();
        assert!(active && first);
        assert_ne!(agreement, vec![AGREEMENT_PRIOR; 7]);
        assert!(m
            .root
            .copy_history(e1)
            .unwrap()
            .tokens()
            .starts_with(&prompt));

        // Release and reuse the tag at a new owner generation: a new epoch
        // is a new context; nothing of epoch 1 crosses.
        m.root.release_lane(e1).unwrap();
        for r in &mut m.ranks {
            r.release_lane(&e1).unwrap();
        }
        assert!(m.root.copy_history(e1).is_none());
        let e2 = RequestEpoch {
            request_tag: 1,
            owner_generation: 2,
        };
        let b_prompt: Vec<u32> = (500..560).chain(500..560).collect();
        let a = m
            .root
            .admit_lane(LaneAdmission {
                epoch: e2,
                position: 120,
                seed: 500,
                eos: None,
                rng_seed: 77,
                prompt: b_prompt.clone(),
                spec_k: Some(3),
                head: HeadState::Aligned,
                copy: true,
                head_lag: Vec::new(),
            })
            .unwrap();
        for r in &mut m.ranks {
            r.admit_lane(&a).unwrap();
        }
        let mut want2 = b_prompt.clone();
        want2.push(500);
        assert_eq!(
            m.root.copy_history(e2).unwrap().tokens(),
            want2.as_slice(),
            "nothing of epoch 1 survives"
        );
        assert_eq!(m.root.copy_history(e2).unwrap().epoch(), e2);
        assert_eq!(
            m.root.copy_shadow(e2).unwrap(),
            (true, vec![AGREEMENT_PRIOR; 7], false),
            "a fresh shadow: no acceptance history crosses either"
        );
        assert!(a.lane_generation > out.lanes[0].key.lane_generation);
        assert_eq!(m.root.generated(e2).unwrap(), &[] as &[u32]);
        // The recycled context proposes from epoch 2's history alone.
        script_cycle(&m, 1, 0, 500);
        let mut r2 = req(1, 99);
        r2.epoch = e2;
        let (start2, out2) = m.step(&[r2], &cycle_budgets());
        let lane = &start2.lanes[0];
        assert_eq!(lane.source, ProposalSource::Copy);
        assert!(
            lane.copy_drafts.iter().all(|t| (501..560).contains(t)),
            "candidates come from epoch 2's prompt: {:?}",
            lane.copy_drafts
        );
        assert!(lane_out(&out2, 1).emitted.iter().all(|&t| t >= 500));
    }

    #[test]
    fn mesh_lane_protocol_copy_candidates_truncate_at_eos() {
        let mut m = Mesh::new_with(MeshKind::Ep, false, Some(copy_cfg()));
        admit_cycle(&mut m, 1, Some(23));
        script_cycle(&m, 1, 0, 20);
        let (start, out) = m.step(&[req(1, 99)], &cycle_budgets());
        let lane = &start.lanes[0];
        assert_eq!(lane.source, ProposalSource::Copy);
        assert_eq!(
            lane.copy_drafts,
            vec![21, 22, 23],
            "the take is cut after the first EOS"
        );
        assert_eq!(lane.max_depth, 3);
        assert_eq!(
            m.verify.as_ref().unwrap().lanes[0].rows,
            vec![20, 21, 22, 23]
        );
        let l = lane_out(&out, 1);
        assert_eq!(l.source.source, ProposalSource::Copy);
        assert_eq!(l.emitted, vec![21, 22, 23]);
        assert!(l.terminal);
        assert_eq!(l.consumed_rows, 3, "an accepted EOS stays the pending seed");
    }

    #[test]
    fn mesh_lane_protocol_established_copy_window_runs_no_head_rounds() {
        let mut m = Mesh::new_with(MeshKind::Ep, false, Some(copy_cfg()));
        admit_cycle(&mut m, 1, None);
        let b = cycle_budgets();
        let mut established = None;
        for seq in 0..12u64 {
            let (_, v) = m.root.lane_position(epoch(1)).unwrap();
            script_cycle(&m, 1, seq, v);
            let before = m.ranks[0].calls.len();
            let (start, out) = m.step(&[req(1, 1000)], &b);
            let lane = &start.lanes[0];
            assert_eq!(lane.source, ProposalSource::Copy, "window {seq}");
            let drafts = m.ranks[0].calls[before..]
                .iter()
                .filter(|c| matches!(c, Call::Draft(..)))
                .count();
            let l = lane_out(&out, 1);
            if lane.copy_confirm {
                assert_eq!(drafts, 1, "window {seq}: one confirmation head draft");
                assert_eq!(l.source.confirm, ConfirmOutcome::Confirmed);
            } else {
                assert_eq!(drafts, 0, "an established source runs no head round");
                assert_eq!(l.source.confirm, ConfirmOutcome::NotAsked);
                assert_eq!(m.verify.as_ref().unwrap().ledger.head_draft_calls, 0);
                assert!(lane.catch_up.is_none());
                established = Some(seq);
                break;
            }
        }
        let seq = established.expect("the source establishes within a few windows");
        assert!(
            seq >= 3,
            "not before the shadow evidence accumulated: {seq}"
        );
    }

    #[test]
    fn mesh_lane_protocol_unestablished_copy_needs_the_heads_first_draft_to_confirm() {
        let b = cycle_budgets();
        for kind in BOTH {
            // The head's row-0 draft equals the first candidate: a copy window.
            let mut m = Mesh::new_with(kind, false, Some(copy_cfg()));
            admit_cycle(&mut m, 1, None);
            script_cycle(&m, 1, 0, 20);
            let (start, out) = m.step(&[req(1, 99)], &b);
            let lane = &start.lanes[0];
            assert!(
                lane.copy_confirm,
                "an unestablished source must not skip the confirmation"
            );
            assert_eq!(lane.source, ProposalSource::Copy);
            let l = lane_out(&out, 1);
            assert_eq!(l.source.source, ProposalSource::Copy);
            assert_eq!(l.source.confirm, ConfirmOutcome::Confirmed);
            assert_eq!(l.source.offered, 5);
            let head_rank = m.ranks.iter().find(|r| r.ownership().head).unwrap();
            let rounds: Vec<&Call> = head_rank
                .calls
                .iter()
                .filter(|c| matches!(c, Call::Draft(..)))
                .collect();
            assert_eq!(rounds.len(), 1, "{kind:?}: exactly the confirmation round");
            assert!(matches!(rounds[0], Call::Draft(0, ops)
                if ops.len() == 1 && ops[0].1 == 120 && ops[0].2 == 20));
            assert_eq!(
                m.verify.as_ref().unwrap().lanes[0].rows,
                vec![20, 21, 22, 23, 24, 25],
                "the head's abandoned draft is not part of the copy window"
            );

            // A miss falls back to the native route, with the head's drafts.
            let mut m = Mesh::new_with(kind, false, Some(copy_cfg()));
            admit_cycle(&mut m, 1, None);
            m.script_window(1, 0, &[999, 998, 997], &[500, 501, 502, 503]);
            let (start, out) = m.step(&[req(1, 99)], &b);
            assert!(start.lanes[0].copy_confirm);
            let l = lane_out(&out, 1);
            assert_eq!(l.source.confirm, ConfirmOutcome::Missed);
            assert_eq!(l.source.source, ProposalSource::Native);
            assert_eq!(l.source.offered, 3);
            assert_eq!(
                m.verify.as_ref().unwrap().lanes[0].rows,
                vec![20, 999, 998, 997]
            );
            assert_eq!(l.emitted, vec![500]);
            let mut want = cycle_prompt();
            want.extend([20, 500]);
            assert_eq!(
                m.root.copy_history(epoch(1)).unwrap().tokens(),
                want.as_slice(),
                "neither the candidates nor the head's drafts are history"
            );
            // The copy shadow still observed the proposal (whichever source ran).
            let (_, _, first) = m.root.copy_shadow(epoch(1)).unwrap();
            assert!(
                !first,
                "the committed 500 is not the proposal's first token"
            );
        }
    }

    /// A sampler-like rule: a Leviathan lane's native proposal must carry the
    /// head's candidate read (`LaneSampler::draft_token`).
    struct NeedsReadRule;

    impl AcceptRule for NeedsReadRule {
        fn accept(
            &mut self,
            lane: &LanePlan,
            drafts: &[u32],
            picks: &[u32],
            _rng: &mut LaneRng,
        ) -> Result<GreedyAccept, String> {
            Ok(accept_greedy_prefix(drafts, picks, lane.eos))
        }

        fn draft_token(
            &mut self,
            lane: &LanePlan,
            _index: usize,
            _prior: &[u32],
            proposal: &DraftProposal,
            _rng: &mut LaneRng,
        ) -> Result<u32, String> {
            if lane.sampling == SamplingMode::Leviathan
                && lane.source == ProposalSource::Native
                && proposal.read.is_none()
            {
                return Err("Leviathan lane: the head proposal carries no candidate read".into());
            }
            Ok(proposal.token)
        }
    }

    /// A sampled (Leviathan) lane whose copy confirmation MISSES falls back to
    /// the native route with the head's own drafts: those drafts are drawn
    /// from `q`, so the very proposal that failed the confirmation must have
    /// carried the head's candidate read (a device rank decides that from the
    /// plan alone, [`LanePlan::wants_candidate_read`]). The poison this guards
    /// (copy lane on a sampled serve, `mesh quarantined, reload to recover`):
    /// a Copy plan produced no read, the miss turned it native, and the root
    /// had no `q` to draw from.
    #[test]
    fn mesh_lane_protocol_sampled_copy_confirm_miss_still_carries_the_candidate_read() {
        let b = cycle_budgets();
        for kind in BOTH {
            let mut m = Mesh::new_with(kind, false, Some(copy_cfg()));
            for r in &mut m.ranks {
                r.device_reads = true;
            }
            admit_cycle(&mut m, 1, None);
            // The head's first draft (999) misses the copy's first candidate.
            m.script_window(1, 0, &[999, 998, 997], &[500, 501, 502, 503]);
            let mut request = req(1, 99);
            request.sampling = SamplingMode::Leviathan;
            let out = m
                .run(None, &[request], &b, &mut NeedsReadRule)
                .unwrap_or_else(|e| panic!("{kind:?}: {e}"));
            let l = lane_out(&out, 1);
            assert_eq!(l.source.confirm, ConfirmOutcome::Missed, "{kind:?}");
            assert_eq!(l.source.source, ProposalSource::Native, "{kind:?}");
            assert_eq!(l.source.offered, 3, "{kind:?}");
            // A confirmed hit abandons the head's draft: no read needed.
            let mut m = Mesh::new_with(kind, false, Some(copy_cfg()));
            for r in &mut m.ranks {
                r.device_reads = true;
            }
            admit_cycle(&mut m, 1, None);
            script_cycle(&m, 1, 0, 20);
            let mut request = req(1, 99);
            request.sampling = SamplingMode::Leviathan;
            let out = m
                .run(None, &[request], &b, &mut NeedsReadRule)
                .unwrap_or_else(|e| panic!("{kind:?}: {e}"));
            assert_eq!(lane_out(&out, 1).source.confirm, ConfirmOutcome::Confirmed);
        }
    }

    #[test]
    fn mesh_lane_protocol_retired_lane_copy_takeover_stays_ar_retired_and_flushes_lag_first() {
        let b = cycle_budgets();
        for kind in BOTH {
            let mut m = Mesh::new_with(kind, false, Some(copy_cfg()));
            let e = admit_retired(&mut m, true);
            // Target-only AR tokens 6, 7, 8: the head owes a row per token.
            for (seq, pick) in [6u32, 7, 8].into_iter().enumerate() {
                m.script_window(1, seq as u64, &[], &[pick]);
                let (start, out) = m.step(&[req(1, 99)], &b);
                let lane = &start.lanes[0];
                assert_eq!(lane.route, LaneRoute::ArRetired);
                assert_eq!(lane.source, ProposalSource::None, "window {seq}");
                assert!(lane.catch_up.is_none());
                let head_rank = m.ranks.iter().find(|r| r.ownership().head).unwrap();
                assert!(
                    !head_rank.calls.iter().any(|c| matches!(c, Call::Draft(..))),
                    "a retired AR window runs no head round"
                );
                assert_eq!(lane_out(&out, 1).source.source, ProposalSource::None);
                let (head, owed) = m.root.head_state(e).unwrap();
                assert_eq!(head, HeadState::Lag { from: 30 }, "window {seq}");
                assert_eq!(owed, &[5u32, 6, 7][..=seq]);
            }
            let (_, _, first) = m.root.copy_shadow(e).unwrap();
            assert!(
                first,
                "the AR token 8 equalled the declined proposal's first token"
            );

            // Window 3: the source resumed. The native chooser stays retired.
            m.script_window(1, 3, &[9], &[9, 10, 11, 12, 13, 14, 15, 16]);
            let start = m.s_plan(None, &[req(1, 99)], &b).unwrap();
            let lane = start.lanes[0].clone();
            assert_eq!(lane.route, LaneRoute::ArRetired);
            assert_eq!(lane.source, ProposalSource::Copy);
            assert!(lane.copy_confirm);
            assert_eq!(lane.head, HeadState::Lag { from: 30 });
            assert_eq!(
                lane.catch_up,
                Some(CatchUp {
                    from: 30,
                    tokens: vec![5, 6, 7]
                }),
                "the owed rows are flushed before the takeover's head work"
            );
            m.s_ready().unwrap();
            let round = m.root.next_draft_round().unwrap().unwrap();
            assert_eq!(round.catch_up.len(), 1);
            // A rank refuses a catch-up that departs from the plan.
            let mut bad = round.clone();
            bad.catch_up[0].1.tokens.pop();
            let rank = m.ranks.iter_mut().find(|r| r.ownership().head).unwrap();
            let err = rank.run_draft_round(&bad).unwrap_err();
            assert!(err.reason.contains("catch-up"), "{err:?}");
            let mut res = Vec::new();
            for r in m.ranks.iter_mut().filter(|r| r.ownership().head) {
                res.push(r.run_draft_round(&round).unwrap());
            }
            assert!(res.iter().all(|r| r.catch_up_rows == 3));
            m.root.collect_draft(&round, &res).unwrap();
            m.s_draft().unwrap();
            m.s_verify().unwrap();
            let d = m.s_decide(&mut GreedyRule).unwrap();
            m.s_prepare().unwrap();
            let out = m.s_publish();
            let l = lane_out(&out, 1);
            assert_eq!(l.source.source, ProposalSource::Copy);
            assert_eq!(l.source.confirm, ConfirmOutcome::Confirmed);
            assert_eq!(l.consumed_rows, 1 + l.source.offered);
            // The head ended aligned: the catch-up flushed the lag ahead of
            // the window, the retained rows follow the takeover.
            assert_eq!(
                d.lanes[0].head_append,
                HeadAppend {
                    owed: 0,
                    retained: l.consumed_rows
                }
            );
            assert_eq!(
                d.lanes[0].head_end,
                HeadEnd::Aligned {
                    end: 33 + l.consumed_rows
                }
            );
            let (head, owed) = m.root.head_state(e).unwrap();
            assert_eq!((head, owed.len()), (HeadState::Aligned, 0));
            assert_eq!(m.root.lane_retired(e), Some(true), "copy never un-retires");
            let head_rank = m.ranks.iter().find(|r| r.ownership().head).unwrap();
            let tail: Vec<&Call> = head_rank
                .calls
                .iter()
                .filter(|c| matches!(c, Call::CatchUp(_) | Call::HeadRepair(_)))
                .rev()
                .take(2)
                .collect();
            assert!(matches!(tail[1], Call::CatchUp(c) if c[0].1 == 30 && c[0].2 == 3));
            // The evidence counts the catch-up and the retained rows.
            let merged = m.merged(&out);
            assert_eq!(merged.counts.head_append_rows, 3 + l.consumed_rows);

            // The next plan prices the copy window as an external window and
            // the lane stays retired.
            let (_, seed) = m.root.lane_position(e).unwrap();
            script_cycle(&m, 1, 4, seed);
            let (start, _) = m.step_p(Some(&merged), &[req(1, 99)], &b);
            assert_eq!(start.lanes[0].route, LaneRoute::ArRetired);
            assert_eq!(m.root.counters().observations_applied, 1);
            assert_eq!(m.root.lane_retired(e), Some(true));
        }
    }

    #[test]
    fn mesh_lane_protocol_missed_confirmation_on_a_retired_lane_owes_a_fresh_row() {
        let b = cycle_budgets();
        let mut m = Mesh::new_with(MeshKind::Ep, false, Some(copy_cfg()));
        let e = admit_retired(&mut m, true);
        for (seq, pick) in [6u32, 7, 8].into_iter().enumerate() {
            m.script_window(1, seq as u64, &[], &[pick]);
            m.step(&[req(1, 99)], &b);
        }
        // The head's row-0 draft (777) is not the first candidate (9): the
        // window is AR; the catch-up already ran, so the head sits at 33 and
        // owes only this window's row.
        m.script_window(1, 3, &[777], &[501, 502]);
        let (start, out) = m.step(&[req(1, 99)], &b);
        assert!(start.lanes[0].catch_up.is_some());
        let l = lane_out(&out, 1);
        assert_eq!(l.source.source, ProposalSource::None);
        assert_eq!(l.source.confirm, ConfirmOutcome::Missed);
        let d = m.decision.as_ref().unwrap();
        assert_eq!(d.lanes[0].head_append, HeadAppend::default());
        assert_eq!(d.lanes[0].head_end, HeadEnd::Lag { from: 33, to: 34 });
        let (head, owed) = m.root.head_state(e).unwrap();
        assert_eq!(head, HeadState::Lag { from: 33 });
        assert_eq!(owed, &[8u32]);
    }

    #[test]
    fn mesh_lane_protocol_retired_head_lag_grows_then_flushes_at_capacity() {
        let b = cycle_budgets(); // head_lag_rows = 4
        for kind in BOTH {
            let mut m = Mesh::new_with(kind, false, Some(copy_cfg()));
            let e = admit_retired(&mut m, true);
            for seq in 0..9u64 {
                // Never a repeated 3-gram: no copy proposal, pure lag growth.
                m.script_window(1, seq, &[], &[1000 + seq as u32]);
                let (start, out) = m.step(&[req(1, 99)], &b);
                let before = (seq % 4) as usize;
                let d = m.decision.as_ref().unwrap().lanes[0].clone();
                let l = lane_out(&out, 1);
                assert_eq!(l.source.source, ProposalSource::None);
                let (head, owed) = m.root.head_state(e).unwrap();
                let position = start.lanes[0].position;
                if before == 3 {
                    assert_eq!(
                        d.head_append,
                        HeadAppend {
                            owed: 3,
                            retained: 1
                        },
                        "window {seq}: the full record is flushed"
                    );
                    assert_eq!(d.head_end, HeadEnd::Aligned { end: position + 1 });
                    assert_eq!((head, owed.len()), (HeadState::Aligned, 0));
                    assert_eq!(m.merged(&out).counts.head_append_rows, 4);
                } else {
                    assert_eq!(d.head_append, HeadAppend::default(), "window {seq}");
                    let HeadEnd::Lag { from, to } = d.head_end else {
                        panic!("window {seq}: {:?}", d.head_end)
                    };
                    assert_eq!(to, position + 1);
                    assert_eq!(head, HeadState::Lag { from });
                    assert_eq!(owed.len(), before + 1);
                    assert_eq!(from + owed.len(), to);
                    assert_eq!(m.merged(&out).counts.head_append_rows, 0);
                }
            }
        }
    }

    #[test]
    fn mesh_lane_protocol_retired_lane_without_owed_row_storage_is_head_free() {
        let b = WindowBudgets {
            head_lag_rows: 0,
            ..cycle_budgets()
        };
        for kind in BOTH {
            let mut m = Mesh::new_with(kind, false, Some(copy_cfg()));
            let e = admit_retired(&mut m, false);
            for seq in 0..3u64 {
                m.script_window(1, seq, &[], &[1000 + seq as u32]);
                let (start, out) = m.step(&[req(1, 99)], &b);
                assert_eq!(start.lanes[0].route, LaneRoute::ArRetired);
                assert_eq!(start.lanes[0].head, HeadState::Free, "no lag hidden copies");
                for rd in &m.ready {
                    let ReadyStatus::Ready { tickets } = &rd.status else {
                        panic!("ready")
                    };
                    assert!(tickets[0].head.is_none(), "no head ticket is reserved");
                }
                let d = &m.decision.as_ref().unwrap().lanes[0];
                assert_eq!(d.head_end, HeadEnd::Free);
                assert_eq!(d.head_append, HeadAppend::default());
                assert_eq!(m.merged(&out).counts.head_append_rows, 0);
                assert_eq!(m.root.head_state(e).unwrap(), (HeadState::Free, &[][..]));
                assert!(m.root.copy_history(e).is_none());
            }
            assert!(m.ranks.iter().all(|r| !r
                .calls
                .iter()
                .any(|c| matches!(c, Call::HeadRepair(h) if !h.is_empty()))));
        }
    }

    /// With owed-row storage a retired lane owes its head rows also without
    /// a copy future, so its record continues live (HIPF-590).
    #[test]
    fn mesh_lane_protocol_retired_lane_owes_rows_without_copy_future() {
        let b = cycle_budgets(); // head_lag_rows = 4
        for kind in BOTH {
            let mut m = Mesh::new_with(kind, false, Some(copy_cfg()));
            let e = admit_retired(&mut m, false);
            m.script_window(1, 0, &[], &[1000]);
            let (start, _) = m.step(&[req(1, 99)], &b);
            assert_eq!(start.lanes[0].route, LaneRoute::ArRetired);
            let (head, owed) = m.root.head_state(e).unwrap();
            assert_eq!(head, HeadState::Lag { from: 30 }, "{kind:?}");
            assert_eq!(owed.len(), 1);
        }
    }

    #[test]
    fn mesh_lane_protocol_failure_before_prepare_leaves_lag_copy_and_rng_unpublished() {
        let b = cycle_budgets();
        let mut m = Mesh::new_with(MeshKind::Ep, false, Some(copy_cfg()));
        let e = admit_retired(&mut m, true);
        for (seq, pick) in [6u32, 7].into_iter().enumerate() {
            m.script_window(1, seq as u64, &[], &[pick]);
            m.step(&[req(1, 99)], &b);
        }
        let snap = |m: &Mesh| {
            let (head, owed) = m.root.head_state(e).unwrap();
            (
                m.root.copy_history(e).unwrap().tokens().to_vec(),
                m.root.copy_shadow(e).unwrap(),
                (head, owed.to_vec()),
                m.root.rng_probe(e).unwrap(),
                m.root.generated(e).unwrap().to_vec(),
                m.root.lane_position(e).unwrap(),
            )
        };
        let before = snap(&m);
        // Window 2 would observe the copy shadow, extend the lag and the
        // history: a repair failure on one rank publishes none of it.
        m.script_window(1, 2, &[], &[8]);
        m.ranks[1].fail_at = Some(FailAt::Prepare);
        let err = m.run_greedy(&[req(1, 99)], &b).unwrap_err();
        assert!(matches!(err, ProtocolError::Aborted(_)), "{err:?}");
        assert_eq!(snap(&m), before, "nothing was published");
    }

    #[test]
    fn mesh_lane_protocol_ep_calls_identical_across_ranks_with_copy_native_and_ar_lanes() {
        let mut m = Mesh::new_with(MeshKind::Ep, false, Some(copy_cfg()));
        m.admit(1, 10, 7, None, Some(3)); // native, no copy
        admit_cycle(&mut m, 2, None); // copy
        m.admit(3, 10, 7, None, None); // AR
        m.ranks[1].skew_us = 400.0;
        let b = cycle_budgets();
        let mut sources = HashSet::new();
        for seq in 0..6u64 {
            script_matching(&m, 1, seq, 8);
            let (_, v) = m.root.lane_position(epoch(2)).unwrap();
            script_cycle(&m, 2, seq, v);
            m.script_window(3, seq, &[], &[500 + seq as u32]);
            let (start, out) = m.step(&[req(1, 99), req(2, 99), req(3, 99)], &b);
            for l in &out.lanes {
                sources.insert(l.source.source as usize);
            }
            assert_eq!(start.lanes[2].source, ProposalSource::None);
        }
        assert_eq!(
            sources,
            HashSet::from([
                ProposalSource::None as usize,
                ProposalSource::Native as usize,
                ProposalSource::Copy as usize
            ]),
            "copy windows ran beside native and AR windows"
        );
        assert_eq!(
            m.ranks[0].calls, m.ranks[1].calls,
            "every rank saw the identical ordered calls"
        );
    }

    /// A step with more lanes than `copy_max_lanes` offers no copy window (the
    /// wide ring is a few lanes wide and copy loses at higher occupancy); a
    /// step within the cap still copies.
    #[test]
    fn mesh_lane_protocol_copy_is_offered_only_in_steps_within_the_lane_cap() {
        let b = cycle_budgets();
        for (lanes, copies) in [(2usize, true), (3, false)] {
            let mut m = Mesh::new_with(MeshKind::Ep, false, Some(copy_cfg()));
            m.root.copy_max_lanes = 2;
            let tags: Vec<u64> = (1..=lanes as u64).collect();
            for &t in &tags {
                admit_cycle(&mut m, t, None);
                script_cycle(&m, t, 0, 20);
            }
            let reqs: Vec<LaneRequest> = tags.iter().map(|&t| req(t, 99)).collect();
            let (start, _) = m.step(&reqs, &b);
            for l in &start.lanes {
                assert_eq!(
                    l.source == ProposalSource::Copy,
                    copies,
                    "{lanes} lanes: {:?}",
                    l.source
                );
            }
        }
    }

    /// The widest step the root plans (two lanes of full copy windows) fits
    /// the step rows the store allocates for its lane count
    /// ([`crate::mesh_rank_copy::copy_budget`]); a store of fewer lanes than
    /// the native step covers once sized its buffers for the native step alone
    /// and the ranks refused the takeover ("verify rows exceed the store's
    /// step rows").
    #[test]
    fn mesh_lane_protocol_widest_copy_step_fits_the_stores_step_rows() {
        let context = crate::kv_backend::Qwen4ContextCommit::legacy(64);
        let copy = crate::lane::LaneCopyConfig {
            ngram: copy_cfg(),
            head_lag_rows: 4,
            wide_lanes: 2,
        };
        // (store lanes, native K): 2 lanes at the serve's K=5; 2..=5 lanes at K=2.
        for (lanes, k) in [(2usize, 5usize), (2, 2), (3, 2), (4, 2), (5, 2), (8, 5)] {
            let budget =
                crate::mesh_rank_copy::copy_budget(lanes, k, &copy, 8, context, 1).unwrap();
            let mut b = cycle_budgets();
            b.max_lanes = lanes;
            b.max_rows = budget.step_rows();
            let mut m = Mesh::new_with(MeshKind::Ep, false, Some(copy_cfg()));
            m.root.copy_max_lanes = copy.wide_lanes;
            let tags = [1u64, 2];
            let epochs: Vec<RequestEpoch> = tags
                .iter()
                .map(|&t| {
                    let e = admit_cycle(&mut m, t, None);
                    script_cycle(&m, t, 0, 20);
                    e
                })
                .collect();
            let reqs: Vec<LaneRequest> = tags.iter().map(|&t| req(t, 99)).collect();
            // Steps of two copy lanes until a step plans the full window of
            // both (the take-length chooser lengthens a copy window as the
            // lane's acceptance accrues): every step stays inside the store.
            let mut widest = 0usize;
            for seq in 0..6u64 {
                if seq > 0 {
                    for (&t, &e) in tags.iter().zip(&epochs) {
                        let (_, seed) = m.root.lane_position(e).unwrap();
                        script_cycle(&m, t, seq, seed);
                    }
                }
                let (start, _) = m.step(&reqs, &b);
                let rows: usize = start.lanes.iter().map(LanePlan::max_rows).sum();
                assert!(
                    rows <= budget.step_rows(),
                    "lanes={lanes} k={k} step {seq}: {rows} planned rows exceed the store's {} step rows",
                    budget.step_rows()
                );
                widest = widest.max(rows);
            }
            assert!(
                widest > lanes.min(2) * (k + 1) || lanes * (k + 1) >= 16,
                "lanes={lanes} k={k}: the widest planned step ({widest} rows) never needed more \
                 than the native step the store once held"
            );
        }
    }

    /// Root CPU cost per phase of one scripted window (microseconds, median of
    /// 400 steps): the receipt of what the lane driver adds on the host between
    /// GPU phases. `cargo test --release -p hipfire-arch-qwen4 --lib
    /// root_cpu_cost_receipt -- --ignored --nocapture`.
    #[test]
    #[ignore = "receipt generator: prints the root's per-phase host cost"]
    fn root_cpu_cost_receipt() {
        use std::time::Instant;
        let b = budgets(LabRoutes::Floor, 7);
        for (lanes, copy) in [(1usize, false), (1, true), (8, false), (8, true)] {
            let mut m = Mesh::new_with(MeshKind::Ep, true, copy.then(copy_cfg));
            let tags: Vec<u64> = (1..=lanes as u64).collect();
            for &t in &tags {
                m.admit_with(t, 10, 7, None, Some(5), (1..=10).collect(), copy);
            }
            let reqs: Vec<LaneRequest> = tags.iter().map(|&t| req(t, 100_000)).collect();
            let mut phases: Vec<[f64; 7]> = Vec::new();
            let mut prior: Option<MergedCostEvidence> = None;
            for seq in 0..400u64 {
                for &t in &tags {
                    script_matching(&m, t, seq, 3);
                }
                let mut t = [0f64; 7];
                let mut lap = |i: usize, t0: &mut Instant| {
                    t[i] = t0.elapsed().as_secs_f64() * 1e6;
                    *t0 = Instant::now();
                };
                let mut t0 = Instant::now();
                let _ = m.s_plan(prior.as_ref(), &reqs, &b).unwrap();
                lap(0, &mut t0);
                m.s_ready().unwrap();
                lap(1, &mut t0);
                m.s_draft().unwrap();
                lap(2, &mut t0);
                m.s_verify().unwrap();
                lap(3, &mut t0);
                m.s_decide(&mut GreedyRule).unwrap();
                lap(4, &mut t0);
                m.s_prepare().unwrap();
                lap(5, &mut t0);
                let out = m.s_publish();
                lap(6, &mut t0);
                prior = Some(m.merged(&out));
                if seq >= 50 {
                    phases.push(t);
                }
            }
            let med = |i: usize| {
                let mut v: Vec<f64> = phases.iter().map(|p| p[i]).collect();
                v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                v[v.len() / 2]
            };
            println!(
                "lanes {lanes} copy {copy}: plan {:.1} ready {:.1} draft {:.1} verify {:.1} decide {:.1} prepare {:.1} publish {:.1} us",
                med(0), med(1), med(2), med(3), med(4), med(5), med(6)
            );
        }
    }

    /// A crowded step stages no copy shadow and indexes nothing, yet the next
    /// small step proposes from the full history (the pool catches up from the
    /// retained stream at the offer).
    #[test]
    fn mesh_lane_protocol_copy_catches_up_after_a_crowded_step() {
        let b = cycle_budgets();
        for kind in BOTH {
            let mut m = Mesh::new_with(kind, false, Some(copy_cfg()));
            m.root.copy_max_lanes = 1;
            let e = admit_cycle(&mut m, 1, None);
            m.admit(2, 10, 7, None, None);
            // Crowded (two lanes): a native window, no copy offered.
            script_cycle(&m, 1, 0, 20);
            m.script_window(2, 0, &[], &[600]);
            let (start, out) = m.step(&[req(1, 99), req(2, 99)], &b);
            assert_eq!(start.lanes[0].source, ProposalSource::Native, "{kind:?}");
            let emitted = lane_out(&out, 1).emitted.clone();
            assert!(!emitted.is_empty());
            let (_, seed) = m.root.lane_position(e).unwrap();
            // The history is not indexed yet, but a small step proposes the
            // cycle's continuation of the new seed.
            script_cycle(&m, 1, 1, seed);
            let (start, _) = m.step(&[req(1, 99)], &b);
            let lane = &start.lanes[0];
            assert_eq!(lane.source, ProposalSource::Copy, "{kind:?}");
            assert_eq!(lane.copy_drafts.first(), Some(&(seed + 1)), "{kind:?}");
        }
    }

    /// A crowded step (more lanes than the copy cap) runs no copy window, but
    /// a retired lane still owes its head rows (HIPF-590: its record
    /// continues live).
    #[test]
    fn mesh_lane_protocol_crowded_step_keeps_a_retired_lanes_owed_head_rows() {
        let b = cycle_budgets();
        for cap in [2usize, 1] {
            let mut m = Mesh::new_with(MeshKind::Ep, false, Some(copy_cfg()));
            m.root.copy_max_lanes = cap;
            let e = admit_retired(&mut m, true);
            m.admit(2, 10, 7, None, None);
            m.script_window(1, 0, &[], &[6]);
            m.script_window(2, 0, &[], &[600]);
            let (start, _) = m.step(&[req(1, 99), req(2, 99)], &b);
            assert_eq!(start.lanes[0].route, LaneRoute::ArRetired);
            let (head, owed) = m.root.head_state(e).unwrap();
            assert_eq!(head, HeadState::Lag { from: 30 }, "cap {cap}");
            assert_eq!(owed, &[5u32][..]);
        }
    }

    #[test]
    fn mesh_lane_protocol_inherited_head_lag_is_validated_and_dropped_without_copy() {
        let mut m = Mesh::new_with(MeshKind::Ep, false, Some(copy_cfg()));
        let admit = |m: &mut Mesh, tag: u64, copy: bool, head: HeadState, lag: Vec<u32>| {
            m.root.admit_lane(LaneAdmission {
                epoch: epoch(tag),
                position: 30,
                seed: 5,
                eos: None,
                rng_seed: tag,
                prompt: (1..=30).collect(),
                spec_k: Some(3),
                head,
                copy,
                head_lag: lag,
            })
        };
        let err = admit(&mut m, 1, true, HeadState::Lag { from: 28 }, vec![1]);
        assert!(matches!(err, Err(ProtocolError::Config(_))), "{err:?}");
        assert!(
            m.root.head_state(epoch(1)).is_none(),
            "nothing was admitted"
        );
        let err = admit(&mut m, 1, true, HeadState::Aligned, vec![1]);
        assert!(matches!(err, Err(ProtocolError::Config(_))), "{err:?}");
        admit(&mut m, 2, true, HeadState::Lag { from: 28 }, vec![27, 28]).unwrap();
        assert_eq!(
            m.root.head_state(epoch(2)).unwrap(),
            (HeadState::Lag { from: 28 }, &[27u32, 28][..])
        );
        admit(&mut m, 3, false, HeadState::Lag { from: 28 }, vec![27, 28]).unwrap();
        assert_eq!(
            m.root.head_state(epoch(3)).unwrap(),
            (HeadState::Free, &[][..]),
            "no copy future: truly head-free"
        );
    }

    // ---- plan limits ---------------------------------------------------------------

    #[test]
    fn mesh_lane_protocol_plan_limits_are_refused_before_any_state_change() {
        let mut m = Mesh::new(MeshKind::Ep, false);
        for t in 1..=3 {
            m.admit(t, 10, 7, None, Some(3));
        }
        let reqs = [req(1, 99), req(2, 99), req(3, 99)];
        let mut b = budgets(LabRoutes::Batched, 3);
        b.verify_rows_per_lane = LANE_MAX_ROWS + 1;
        assert!(
            matches!(
                m.root.plan_window(None, &reqs, &b),
                Err(ProtocolError::Budget(_))
            ),
            "row-exact guard"
        );
        let mut b = budgets(LabRoutes::Batched, 3);
        b.max_lanes = 2;
        assert!(matches!(
            m.root.plan_window(None, &reqs, &b),
            Err(ProtocolError::Budget(_))
        ));
        let mut b = budgets(LabRoutes::Batched, 3);
        b.max_rows = 11;
        assert!(
            matches!(
                m.root.plan_window(None, &reqs, &b),
                Err(ProtocolError::Budget(_))
            ),
            "12 rows > 11"
        );
        let b = budgets(LabRoutes::Batched, 3);
        assert!(matches!(
            m.root.plan_window(None, &[], &b),
            Err(ProtocolError::Budget(_))
        ));
        assert!(matches!(
            m.root.plan_window(None, &[req(1, 0)], &b),
            Err(ProtocolError::Budget(_))
        ));
        let mut f = req(1, 9);
        f.forced = Some(vec![1; 5]);
        assert!(matches!(
            m.root.plan_window(None, &[f], &b),
            Err(ProtocolError::Budget(_))
        ));
        // None of the refusals planned anything.
        assert_eq!(m.root.phase(), StepPhase::Idle);
        // Floor-calibrating windows of a spec lane are AR-class rows (single row).
        let ok = m.root.plan_window(None, &reqs, &b).unwrap();
        assert_eq!(ok.key.lanes.len(), 3);
        assert_eq!(ok.key.topology_generation, 7);
        // Two plans of the same history agree (deterministic), digest-for-digest.
        let mut m2 = Mesh::new(MeshKind::Ep, false);
        for t in 1..=3 {
            m2.admit(t, 10, 7, None, Some(3));
        }
        assert_eq!(m2.root.plan_window(None, &reqs, &b).unwrap(), ok);
    }

    #[test]
    fn mesh_lane_protocol_malformed_acceptance_aborts() {
        struct Bad;
        impl AcceptRule for Bad {
            fn accept(
                &mut self,
                _l: &LanePlan,
                d: &[u32],
                _p: &[u32],
                _r: &mut LaneRng,
            ) -> Result<GreedyAccept, String> {
                // Claims an accepted prefix that is not the drafts.
                Ok(GreedyAccept {
                    committed: vec![d[0] + 1, 5],
                    accepted: 1,
                    hit_eos: false,
                })
            }
        }
        let mut m = Mesh::new(MeshKind::Ep, false);
        m.admit(1, 10, 7, None, Some(3));
        script_matching(&m, 1, 0, 8);
        let err = m
            .run(
                None,
                &[req(1, 99)],
                &budgets(LabRoutes::Batched, 3),
                &mut Bad,
            )
            .unwrap_err();
        assert!(
            matches!(&err, ProtocolError::Aborted(r) if r.phase == StepPhase::Verified && r.reason.contains("window shape")),
            "{err:?}"
        );
        assert!(m
            .ranks
            .iter()
            .all(|r| r.published.is_empty() && r.session.is_quarantined()));
    }

    // ---- rank-side validation --------------------------------------------------------

    #[test]
    fn mesh_lane_protocol_rank_session_validates_window_start_and_phase_order() {
        let mut m = Mesh::new(MeshKind::Ep, false);
        m.admit(1, 10, 7, None, Some(3));
        let start = m
            .root
            .plan_window(None, &[req(1, 99)], &budgets(LabRoutes::Batched, 3))
            .unwrap();
        let mut s = RankSession::new(RankOwnership::ep(1));
        s.admit(&LaneAdmit {
            epoch: epoch(1),
            lane_generation: 1,
            position: 10,
            spec: true,
        })
        .unwrap();
        // Tampered plan (digest) is rejected.
        let mut bad = start.clone();
        bad.lanes[0].seed += 1;
        match s.begin(&bad, Ok(())).status {
            ReadyStatus::Rejected { reason } => assert!(reason.contains("digest")),
            other => panic!("{other:?}"),
        }
        // Unknown epoch is stale.
        let mut s2 = RankSession::new(RankOwnership::ep(1));
        match s2.begin(&start, Ok(())).status {
            ReadyStatus::Rejected { reason } => assert!(reason.contains("stale or unknown epoch")),
            other => panic!("{other:?}"),
        }
        // Good begin; a second begin before the step ends is refused.
        assert!(matches!(
            s.begin(&start, Ok(())).status,
            ReadyStatus::Ready { .. }
        ));
        assert!(matches!(
            s.begin(&start, Ok(())).status,
            ReadyStatus::Rejected { .. }
        ));
        // Verify before drafting finished is a different phase than the draft round expects.
        assert_eq!(s.phase(), StepPhase::Armed);
        // Release/admit refuse while a step is in flight.
        assert!(s.release(&epoch(1)).is_err());
        // reject_window unwinds a preflight.
        s.reject(&start.key);
        assert_eq!(s.phase(), StepPhase::Idle);
        assert!(s.release(&epoch(1)).is_ok());
        // Abort is idempotent and final.
        s.on_abort();
        s.on_abort();
        assert!(s.is_quarantined());
        assert!(matches!(
            s.begin(&start, Ok(())).status,
            ReadyStatus::Rejected { .. }
        ));
    }

    // ---- device draws -----------------------------------------------------

    fn pick(tokens: &[u32], accepted: usize, rng: u32) -> DevicePick {
        DevicePick {
            tokens: tokens.to_vec(),
            accepted,
            advanced_rng: rng,
        }
    }

    /// The root's decision from a device draw is `accept_naive_prefix`'s window
    /// (accepted drafts then the ending draw, EOS per the token rule) and takes
    /// the advanced RNG back; an inconsistent draw is an error, never trusted.
    #[test]
    fn device_accept_matches_the_naive_window_shapes() {
        let drafts = [5u32, 6, 7];
        let mut rng = LaneRng::new(1);
        let before = rng.fingerprint().1;
        // Every draft accepted plus the bonus.
        let acc = device_accept(&pick(&[5, 6, 7, 9], 3, 11), &drafts, None, &mut rng).unwrap();
        assert_eq!(
            (acc.committed, acc.accepted, acc.hit_eos),
            (vec![5, 6, 7, 9], 3, false)
        );
        assert_eq!(rng.fingerprint().1, 11);
        assert_ne!(before, 11);
        // First draft rejected: the draw replaces it.
        let acc = device_accept(&pick(&[4], 0, 12), &drafts, None, &mut rng).unwrap();
        assert_eq!((acc.committed, acc.accepted), (vec![4], 0));
        // A mid-window mismatch.
        let acc = device_accept(&pick(&[5, 8], 1, 13), &drafts, None, &mut rng).unwrap();
        assert_eq!((acc.committed, acc.accepted), (vec![5, 8], 1));
        // The correction is EOS: hit_eos by the token rule.
        let acc = device_accept(&pick(&[5, 2], 1, 14), &drafts, Some(2), &mut rng).unwrap();
        assert!(acc.hit_eos && acc.accepted == 1);
        // An accepted EOS draft ends the window with no bonus; the device's own
        // `accepted` excludes it, the root's count includes it (both accepted).
        for device_accepted in [1usize, 2] {
            let acc = device_accept(
                &pick(&[5, 6], device_accepted, 15),
                &drafts,
                Some(6),
                &mut rng,
            )
            .unwrap();
            assert_eq!(
                (acc.committed.clone(), acc.accepted, acc.hit_eos),
                (vec![5, 6], 2, true)
            );
            assert_eq!(target_commit_accept_len(&acc), 1);
        }
        // A one-row AR window: the bonus is the draw.
        let acc = device_accept(&pick(&[3], 0, 16), &[], None, &mut rng).unwrap();
        assert_eq!(
            (acc.committed, acc.accepted, acc.hit_eos),
            (vec![3], 0, false)
        );
        assert_eq!(rng.fingerprint().1, 16);
    }

    #[test]
    fn device_accept_refuses_inconsistent_draws_and_leaves_the_rng_alone() {
        let drafts = [5u32, 6];
        let mut rng = LaneRng::new(1);
        let before = rng.fingerprint();
        let bad = [
            // Nothing drawn / too many tokens.
            (pick(&[], 0, 9), None),
            (pick(&[5, 6, 7, 8], 2, 9), None),
            // Stuck RNG state.
            (pick(&[5, 6, 7], 2, 0), None),
            // Continued past a mismatch / past an EOS draft.
            (pick(&[4, 6, 7], 0, 9), None),
            (pick(&[5, 6, 7], 2, 9), Some(5)),
            // Ended on an accepted draft that is not EOS.
            (pick(&[5], 1, 9), None),
            // Wrong accepted count.
            (pick(&[5, 8], 0, 9), None),
            (pick(&[5, 6, 7], 1, 9), None),
        ];
        for (p, eos) in bad {
            assert!(
                device_accept(&p, &drafts, eos, &mut rng).is_err(),
                "{p:?} eos {eos:?}"
            );
            assert_eq!(rng.fingerprint(), before, "{p:?}");
        }
    }
}
