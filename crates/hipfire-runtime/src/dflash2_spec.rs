// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Target-generic DFlash2 speculator (`name() == "dflash2"`).
//!
//! DFlash2 (z-lab `dflash/model.py`, `DFlash2DraftModel`) drafts a block
//! `[seed, MASK × (B-1)]` in one non-causal sliding-window forward conditioned
//! on the target's features at its `target_layer_ids`, then a candidate
//! selector walks one path through the per-position top-K of the draft
//! logits (the TARGET head over the draft's final rows):
//! `score = unary + <pred_codebook[prev] ⊙ proj(h_t), succ_codebook[cand]>`.
//!
//! - Greedy: the selector's argmax walk; acceptance is the longest prefix
//!   equal to the target's per-row argmax, so the output is the AR stream.
//! - Sampled: the selector draws each row from `q = softmax(score / T)` over
//!   its candidates; a draft is accepted iff `u * q(x) < p(x)` and a rejection
//!   draws from the residual `(p - q)+` (`_rejection_sample` with
//!   `draft_indices`), with `p` the AR sampler's own truncated distribution
//!   ([`SparseDist::build_from_logits`]), so emitted tokens are distributed
//!   as AR's.
//! - Verify depth: a window verifies only the draft prefix whose running
//!   product of selector confidences (each row's top-candidate mass, fixed
//!   before that row's draw) stays at or above [`VERIFY_CONFIDENCE`] (at
//!   least one draft); the draft forward still proposes the whole block.
//!   Whether row `r` is verified depends on the drafts before it only, so a
//!   sampled verified row is still distributed as its `q` (a cut on the drawn
//!   token's own mass is not: see the target-law test below).
//!
//! The target is reached only through [`SpecTarget`]: it captures the feature
//! rows (`dflash_extract_layers`), embeds the noise block and applies its head
//! to the draft rows on the device ([`SpecTarget::lm_head_logits_device`]).
//! Chain only: there is no tree arm (the selector is the proposal).

use crate::copy_lane::CopyLane;
use crate::dflash::{
    draft_forward_based, draft_project_device_rows, propose_candidates_device_penalized,
    propose_candidates_selector_traced, DflashCandidateProposal, DflashConfig, DflashScratch,
    SelectorLogits, SelectorPenalty,
};
use crate::dflash::{DflashWeights, DFLASH_BLOCK_MAX};
use crate::hfq::HfqFile;
use crate::lane_store::{LaneDrafter, WindowCapture};
use crate::llama::argmax;
use crate::mesh_family::LaneWindow;
use crate::sampler::{apply_logit_policy_cpu, SamplerConfig};
use crate::spec::{
    accept_greedy_prefix, terminal_prefix_replay, PrefillOutcome, RowPick, SpecAdvance,
    SpecGrammar, SpecRequestConfig, SpecScratch, SpecStep, SpecTarget, Speculator, VerifyRows,
};
use crate::spec_lookup::{
    choose_lookup, LookupAcceptance, LookupAction, LookupBudget, LookupController, LookupCosts,
    LookupKind, LookupPolicy, WindowOutcome, LOOKUP_MAX_ROWS,
};
use crate::spec_sampling::{
    accept_sampled_prefix, PenaltyHistory, SampleSpec, SparseDist, SpecRng,
};
use rdna_compute::{Gpu, GpuTensor};
use std::path::Path;

/// One draft window as the oracle sees it: what the draft forward and the
/// selector produced before any verify ([`trace_windows_begin`]).
#[derive(Clone, Debug, PartialEq)]
pub struct DraftWindowTrace {
    pub position: usize,
    pub seed: u32,
    pub block: usize,
    /// The selector's drafted tokens (`block - 1`).
    pub tokens: Vec<u32>,
    /// Bit patterns of the selector's per-row confidences.
    pub confidence_bits: Vec<u32>,
    /// FNV-1a over the bit patterns of the draft's final hidden rows `1..block`.
    pub hidden_fnv: u64,
    /// Device-synced ms of the draft forward alone.
    pub draft_ms: f64,
    /// Device-synced ms of the target head + selector over the draft rows.
    pub selector_ms: f64,
}

static WINDOW_TRACE: std::sync::Mutex<Option<Vec<DraftWindowTrace>>> = std::sync::Mutex::new(None);
/// 0 = follow `HIPFIRE_DFLASH_DRAFT_GRAPH`, 1 = force off, 2 = force on.
static DRAFT_GRAPH_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
/// 0 = default (on), 1 = force off, 2 = force on.
static DRAFT_PENALTY_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Developer oracle hook: from now on every speculator window records a
/// [`DraftWindowTrace`] (and device-syncs around the draft forward to time
/// it). Process-wide; [`trace_windows_take`] ends it.
pub fn trace_windows_begin() {
    *WINDOW_TRACE.lock().unwrap() = Some(Vec::new());
}

/// The windows traced since [`trace_windows_begin`]; tracing stops.
pub fn trace_windows_take() -> Vec<DraftWindowTrace> {
    WINDOW_TRACE.lock().unwrap().take().unwrap_or_default()
}

fn tracing_windows() -> bool {
    WINDOW_TRACE.lock().unwrap().is_some()
}

/// GPU-resident DFlash2 input/projection fast path (`HIPFIRE_DFLASH2_GPU_RESIDENT`,
/// default on; `=0` falls back to the legacy host-copied embed/positions/capture path
/// for A/B comparison).
fn gpu_resident_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        hipfire_config::developer_var("HIPFIRE_DFLASH2_GPU_RESIDENT")
            .map(|v| v.trim() != "0")
            .unwrap_or(true)
    })
}

/// Pure gate for keeping verified capture features on-device and projecting
/// them straight into `scratch.target_hidden_proj`: neutral greedy requests
/// only, with `HIPFIRE_DFLASH2_GPU_RESIDENT` on, draft graph capture off, and
/// no projection gap (`max(fc_preprojected_rows, proj_cached_rows) == position`,
/// preventing stale K/V rows if a lookup copy window precedes the first draft
/// forward).
fn can_project_capture_on_device(
    sampled: bool,
    penalized: bool,
    gpu_resident: bool,
    draft_graph_enabled: bool,
    fc_ready_rows: usize,
    position: usize,
    within_proj_capacity: bool,
) -> bool {
    !sampled
        && !penalized
        && gpu_resident
        && !draft_graph_enabled
        && fc_ready_rows == position
        && within_proj_capacity
}

/// Developer oracle hook: force the graph-captured draft window on (`Some(true)`),
/// off (`Some(false)`), or back to `HIPFIRE_DFLASH_DRAFT_GRAPH` (`None`) for every
/// speculator built after this call.
pub fn set_draft_graph_override(on: Option<bool>) {
    let v = match on {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    DRAFT_GRAPH_OVERRIDE.store(v, std::sync::atomic::Ordering::Relaxed);
}

/// Developer oracle hook: force the draft-side penalty on (`Some(true)`), off
/// (`Some(false)`), or back to the default, on (`None`), for every
/// speculator built after this call.
pub fn set_draft_penalty_override(on: Option<bool>) {
    let v = match on {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    DRAFT_PENALTY_OVERRIDE.store(v, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the selector penalizes its candidate scores like the target
/// ([`SelectorPenalty`]): default on, [`set_draft_penalty_override`] wins.
fn draft_penalty_enabled() -> bool {
    DRAFT_PENALTY_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) != 1
}

fn fnv1a_f32_bits(v: &[f32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for x in v {
        for byte in x.to_bits().to_le_bytes() {
            h = (h ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
        }
    }
    h
}

/// Developer oracle hook ([`set_head_hook`]): called at every speculator window with the draft's
/// final rows `1..block` (`drafts_n` of them) before the target head runs.
pub type HeadHook =
    Box<dyn FnMut(&mut Gpu, &mut dyn SpecTarget, &GpuTensor, usize) -> Result<(), String> + Send>;

static HEAD_HOOK: std::sync::Mutex<Option<HeadHook>> = std::sync::Mutex::new(None);

/// Developer oracle hook: install (or, with `None`, remove) a callback run at every speculator
/// window right after the draft forward, with the draft's final hidden rows. The ranked-head
/// oracle compares the dense and ranked selector inputs there. Process-wide.
pub fn set_head_hook(hook: Option<HeadHook>) {
    *HEAD_HOOK.lock().unwrap() = hook;
}

fn run_head_hook(
    gpu: &mut Gpu,
    target: &mut dyn SpecTarget,
    hidden_rows: &GpuTensor,
    drafts_n: usize,
) -> Result<(), String> {
    match HEAD_HOOK.lock().unwrap().as_mut() {
        Some(hook) => hook(gpu, target, hidden_rows, drafts_n),
        None => Ok(()),
    }
}

/// The selector's proposal over the target head's draft rows: from the target's ranked head
/// when it has one ([`SpecTarget::lm_head_topk_ranked_device`]; the dense logits are computed
/// only for a window it cannot certify), else from the dense logits. `who` names the caller in
/// a selector error.
#[allow(clippy::too_many_arguments)]
fn propose_over_head(
    gpu: &mut Gpu,
    target: &mut dyn SpecTarget,
    who: &str,
    weights: &DflashWeights,
    scratch: &DflashScratch,
    hidden_rows: &GpuTensor,
    drafts_n: usize,
    anchor: u32,
    temperature: f32,
    uniforms: Option<&[f32]>,
    penalty: Option<&mut SelectorPenalty<'_>>,
) -> Result<DflashCandidateProposal, String> {
    let k = weights.selector_top_k.unwrap_or(16);
    let ranked = match (scratch.topk_ids.as_ref(), scratch.topk_vals.as_ref()) {
        (Some(ids), Some(vals)) if weights.has_candidate_selector() && (1..=16).contains(&k) => {
            target.lm_head_topk_ranked_device(
                gpu,
                hidden_rows,
                drafts_n,
                k,
                &ids.sub_offset(0, drafts_n * k),
                &vals.sub_offset(0, drafts_n * k),
            )?
        }
        _ => false,
    };
    if ranked {
        let mut dense = |gpu: &mut Gpu| {
            target
                .lm_head_logits_device(gpu, hidden_rows, drafts_n)
                .map_err(|e| hip_bridge::HipError::new(0, &e))
        };
        return propose_candidates_selector_traced(
            gpu,
            weights,
            scratch,
            hidden_rows,
            SelectorLogits::Ranked(&mut dense),
            drafts_n,
            anchor,
            temperature,
            uniforms,
            penalty,
            &mut |_| Ok(()),
            None,
        )
        .map_err(|e| format!("{who} selector: {e}"));
    }
    let logits = target.lm_head_logits_device(gpu, hidden_rows, drafts_n)?;
    propose_candidates_device_penalized(
        gpu,
        weights,
        scratch,
        hidden_rows,
        &logits,
        drafts_n,
        anchor,
        temperature,
        uniforms,
        penalty,
    )
    .map_err(|e| format!("{who} selector: {e}"))
}

/// Graph counters of the most recently freed speculator's scratch (oracle read-out).
static LAST_GRAPH_STATS: std::sync::Mutex<Option<crate::dflash::DraftGraphStats>> =
    std::sync::Mutex::new(None);

/// Draft-graph counters of the last speculator freed (see [`Speculator::free`]).
pub fn last_draft_graph_stats() -> Option<crate::dflash::DraftGraphStats> {
    LAST_GRAPH_STATS.lock().unwrap().clone()
}

/// Target-generic DFlash2 chain speculator. Owns the draft, its scratch, the
/// cumulative committed feature rows (`[rows × feature_width]` F32,
/// the draft's context) and the target-minted verify scratch.
pub struct Dflash2Speculator {
    /// Shared with the request contexts parked in lanes ([`Dflash2Lane`]).
    weights: std::sync::Arc<DflashWeights>,
    scratch: DflashScratch,
    config: DflashConfig,
    /// Feature rows of committed positions `host_base..`, in order: grows by
    /// exactly `accepted + 1` rows per window (the bonus row arrives as the
    /// next seed). With a windowed draft only the window is kept
    /// ([`trim_feature_rows`]); otherwise `host_base` stays 0.
    target_hidden_host: Vec<f32>,
    host_base: usize,
    /// Token of every committed position `0..host_end()`: tells a session
    /// reuse whether the rows below its restart belong to that prompt.
    host_tokens: Vec<u32>,
    /// Rows the draft reads (its declared sliding window); `None` keeps every
    /// row.
    feature_window: Option<usize>,
    verify_scratch: Option<Box<dyn SpecScratch>>,
    block_size: usize,
    ctx_capacity: usize,
    /// Embedding row of the mask token (the draft's noise), filled once.
    mask_row: Vec<f32>,
    request: SpecRequestConfig,
    rng: SpecRng,
    /// The request's penalty history (window 0 while its penalties are
    /// neutral): seeded at prefill, rebuilt from the loop's `emitted` at every
    /// window ([`PenaltyHistory`]).
    history: PenaltyHistory,
    /// The request's host sampler (`temperature`, `top_p`, `top_k`, `min_p`)
    /// and penalty policy ([`apply_logit_policy_cpu`]): the config AR's
    /// `sample_cpu` runs with.
    penalty_cfg: SamplerConfig,
    /// The selector scores its candidates after the request's penalties
    /// ([`SelectorPenalty`]); set at build from [`draft_penalty_enabled`].
    draft_penalty: bool,
    /// The target's measured break-even line for this draft
    /// ([`SpecTarget::dflash_retire_break_even`]); `Some` arms the AR step.
    retire: Option<crate::spec_retire::BreakEven>,
    /// The one-token window's target row, reused across tokens (a retired
    /// request decodes hundreds of them, each a vocabulary-wide row).
    logits_buf: Vec<f32>,
    /// The host sampler stream of one-token picks: AR's xorshift32 state, so a
    /// pick draws exactly what `sampler::sample_cpu` draws from that state.
    ar_state: u32,
    /// The request-local verbatim-copy lookup ([`DflashLookup`]); `None` = not
    /// armed (`speculation.dflash_lookup`): every window is the neural draft.
    lookup: Option<DflashLookup>,
}

/// The request-local verbatim-copy window source of the chain: a
/// [`CopyLane`] (the `MtpCopyContext` the Qwen4 MTP copy lane and the DSpark
/// route share, indexed from this request's own prompt and emitted tokens
/// only) gated by the shared [`LookupController`] tables. A window with a
/// copy proposal that the request's own measured acceptance says beats the
/// neural window verifies `[seed, candidates..]` in its place: the draft
/// forward and the selector do not run, greedy keeps
/// [`accept_greedy_prefix`] and a sampled request verifies the candidates
/// under the point mass δ(candidate) (`q = 1` on it), the rule the native
/// Qwen4 MTP n-gram takeover uses, so the emitted stream keeps AR's law.
struct DflashLookup {
    lane: CopyLane,
    /// Per-depth acceptance of the neural windows and of the copy source.
    ctl: LookupController,
    /// Length of the `emitted` stream the lane has indexed. The loop's stream
    /// only grows; one that shrinks stops proposing for the rest of the request.
    synced: usize,
    stalled: bool,
}

/// The copy decision's policy. A copy window and a neural window of the same
/// rows cost the same on the R9700 (file edit: 15.7 ms per all-copy window
/// against 15.3 ms per neural window), so the windows are priced equal
/// ([`COPY_WINDOW_PRICE`]) and the choice is the expected tokens per window:
/// a copy window is taken once the request's copy source has been observed
/// to accept its first candidate (`min_first_accept` over `min_evidence`
/// decayed windows, shadows of the neural windows included) and its
/// expected tokens beat the neural window's by `margin`.
const LOOKUP_POLICY: LookupPolicy = LookupPolicy {
    margin: 1.1,
    min_first_accept: 0.8,
    min_evidence: 3.0,
    n_min: 1,
    decay: 0.875,
};

/// Every window row count is priced the same (see [`LOOKUP_POLICY`]).
const COPY_WINDOW_PRICE: [Option<f64>; LOOKUP_MAX_ROWS + 1] = [Some(1.0); LOOKUP_MAX_ROWS + 1];

impl DflashLookup {
    fn new(lane: CopyLane) -> Self {
        Self {
            lane,
            ctl: LookupController::new(LOOKUP_POLICY, false),
            synced: 0,
            stalled: false,
        }
    }

    /// Request boundary: a fresh index over the request's full canonical
    /// prompt and fresh acceptance tables, never the previous request's.
    fn begin(&mut self, prompt: &[u32]) {
        self.lane.begin_request(prompt);
        self.ctl.begin_request();
        self.synced = 0;
        self.stalled = false;
    }

    /// The copy proposal for the window of `b` rows that follows `emitted`
    /// (at most `b - 1` candidates), or `None`. A window whose `emitted` does
    /// not end with its seed (a grammar-rejected token) has no proposal and no
    /// bookkeeping.
    fn proposal(&mut self, seed: u32, emitted: &[u32], b: usize) -> Option<Vec<u32>> {
        if self.stalled || emitted.last() != Some(&seed) {
            return None;
        }
        if emitted.len() < self.synced {
            self.stalled = true;
            return None;
        }
        self.synced = emitted.len();
        self.lane.propose(emitted, b - 1).map(<[u32]>::to_vec)
    }

    /// Candidates a copy window takes out of `offered` for a `b`-row window,
    /// or `None` (the neural window).
    fn plan(
        &self,
        offered: usize,
        b: usize,
        max_emit: usize,
        position: usize,
        ctx_capacity: usize,
    ) -> Option<usize> {
        let budget = LookupBudget {
            native_candidates: b - 1,
            model_drafts: 0,
            lookup_available: offered,
            max_rows: b,
            remaining_emit: max_emit,
            context_rows_left: ctx_capacity.saturating_sub(position).saturating_sub(1),
        };
        let costs = LookupCosts {
            native_us: Some(1.0),
            copy_us: &COPY_WINDOW_PRICE,
            tail_us: &COPY_WINDOW_PRICE,
        };
        let acceptance = LookupAcceptance {
            model: self.ctl.model(),
            lookup: self.ctl.lookup(),
        };
        match choose_lookup(budget, &costs, &acceptance, self.ctl.policy()) {
            LookupAction::Copy { take } => Some(take),
            _ => None,
        }
    }

    /// Learn from a finished copy window of `take` candidates.
    fn observe_copy(&mut self, take: usize, accepted: usize, position: usize) {
        self.lane.observe(take, accepted);
        self.ctl.observe(&WindowOutcome {
            kind: LookupKind::Copy,
            rows: 1 + take,
            model_drafts: 0,
            lookup_len: take,
            accepted,
            shadow: None,
            ctx: position,
            wall_us: 1.0,
        });
    }

    /// Learn from a finished neural window of `rows` rows whose committed
    /// tokens were `emit`; `proposal` is the copy proposal it passed over:
    /// the part of it that matches `emit` is the copy source's shadow
    /// observation.
    fn observe_neural(
        &mut self,
        rows: usize,
        accepted: usize,
        emit: &[u32],
        proposal: Option<&[u32]>,
        position: usize,
    ) {
        let shadow = proposal.filter(|p| !p.is_empty()).map(|p| {
            let matched = p.iter().zip(emit).take_while(|(a, b)| a == b).count();
            (matched, p.len())
        });
        self.ctl.observe(&WindowOutcome {
            kind: LookupKind::Native,
            rows,
            model_drafts: rows.saturating_sub(1),
            lookup_len: 0,
            accepted,
            shadow,
            ctx: position,
            wall_us: 1.0,
        });
    }
}

/// The draft laws of a copy window: the point mass on each candidate.
fn point_mass_q(drafts: &[u32]) -> Vec<SparseDist> {
    drafts
        .iter()
        .map(|&token| {
            let mut q = SparseDist::default();
            q.set_point_mass(token);
            q
        })
        .collect()
}

impl Dflash2Speculator {
    /// One window of `take` copy candidates: the shared verify with the
    /// point-mass draft law, then what the lane and the controller learn.
    fn lookup_window(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        position: usize,
        seed: u32,
        candidates: &[u32],
        max_emit: usize,
    ) -> Result<SpecStep, String> {
        let mut block = Vec::with_capacity(candidates.len() + 1);
        block.push(seed);
        block.extend_from_slice(candidates);
        let step = self.verify_window(gpu, target, position, &block, None, max_emit)?;
        if let Some(lookup) = self.lookup.as_mut() {
            lookup.observe_copy(step.proposed, step.accepted, position);
        }
        Ok(step)
    }
}

impl Dflash2Speculator {
    fn row_elems(&self) -> usize {
        self.config.feature_width()
    }

    pub fn sampled(&self) -> bool {
        self.request.temp > 1e-6
    }

    pub fn request_config(&self) -> &SpecRequestConfig {
        &self.request
    }

    /// The drafter's per-request AR xorshift32 RNG state (`configure_request`
    /// seeds it from `cfg.rng_seed`; DFlash2 does not update the global host
    /// sampler RNG).
    pub fn ar_rng_state(&self) -> u32 {
        self.ar_state
    }

    fn sample_spec(&self) -> SampleSpec {
        SampleSpec::cpu_ar(
            self.request.temp,
            self.request.top_p,
            self.request.top_k,
            self.request.min_p,
        )
    }

    /// The target row `logits` after the request's penalties over
    /// `self.history.row(0)` (a no-op for a neutral request), then AR's pick:
    /// the argmax when greedy, else a draw from the request's sampler stream.
    /// The same function `sampler::sample_cpu` computes, so for one row, one
    /// history and one stream state the token is AR's ([`ar_pick_token`]). The
    /// window ([`PenaltyHistory::begin_window`] / `set_prompt`) must be open.
    fn ar_pick(&mut self, logits: &mut [f32]) -> u32 {
        ar_pick_token(
            logits,
            self.history.row(0),
            &self.penalty_cfg,
            &mut self.ar_state,
        )
    }

    fn verify_scratch(&mut self) -> Result<&mut Box<dyn SpecScratch>, String> {
        self.verify_scratch
            .as_mut()
            .ok_or_else(|| "Dflash2Speculator: verify scratch already freed".to_string())
    }

    /// Committed positions the host rows end at.
    fn host_end(&self) -> usize {
        self.host_base + self.target_hidden_host.len() / self.row_elems()
    }

    fn check_host_rows(&self, position: usize) -> Result<(), String> {
        if self.target_hidden_host.len() % self.row_elems() == 0 && self.host_end() == position {
            Ok(())
        } else {
            Err(format!(
                "Dflash2Speculator: {} feature floats from row {}, expected rows up to {position}",
                self.target_hidden_host.len(),
                self.host_base
            ))
        }
    }

    /// After the target appended rows through position `end` (and may have
    /// trimmed leading rows itself): re-derive the base, then keep the window.
    fn rebase_host(&mut self, end: usize) -> Result<(), String> {
        let rows = self.target_hidden_host.len() / self.row_elems();
        self.host_base = end.checked_sub(rows).ok_or_else(|| {
            format!("Dflash2Speculator: {rows} feature rows end past position {end}")
        })?;
        self.trim_host();
        Ok(())
    }

    fn trim_host(&mut self) {
        if let Some(window) = self.feature_window {
            let row_elems = self.row_elems();
            self.host_base += trim_feature_rows(&mut self.target_hidden_host, row_elems, window);
        }
    }

    fn clear_host(&mut self) {
        self.target_hidden_host.clear();
        self.target_hidden_host.shrink_to_fit();
        self.host_base = 0;
        self.host_tokens.clear();
        self.scratch.reset_upload_tracking();
    }

    /// The target continues `prompt` at `start` (a session restore or a live
    /// continuation): keep the host rows below `start` or restart the draft
    /// context empty there ([`draft_resume_base`]). A hit the draft cannot
    /// resume fails; the caller asks [`Speculator::can_resume_at`] first.
    fn reuse_host(&mut self, prompt: &[u32], start: usize) -> Result<(), String> {
        let base = draft_resume_base(
            &self.host_tokens,
            self.host_base,
            self.feature_window,
            prompt,
            start,
        )
        .ok_or_else(|| {
            format!(
                "Dflash2Speculator: feature rows {}..{} cannot resume the draft at {start} of a {}-token prompt",
                self.host_base,
                self.host_end(),
                prompt.len()
            )
        })?;
        if base == start {
            self.target_hidden_host.clear();
            self.host_tokens.clear();
            self.host_tokens.extend_from_slice(&prompt[..start]);
        } else {
            self.target_hidden_host
                .truncate((start - base) * self.row_elems());
            self.host_tokens.truncate(start);
        }
        self.host_base = base;
        // Device copies of rows at or past `start` are stale now.
        self.scratch.reset_upload_tracking();
        Ok(())
    }

    /// A window that failed after its verify started must not leave the
    /// target holding the verify's rollback ticket (the next verify would
    /// refuse): roll the target back to the window's start.
    fn settle<T>(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        result: Result<T, String>,
    ) -> Result<T, String> {
        let Err(error) = result else {
            return result;
        };
        match self.verify_scratch.as_mut() {
            Some(vs) => match target.abandon_verify(gpu, vs.as_mut()) {
                Ok(()) => Err(error),
                Err(rollback) => Err(format!("{error}; target rollback failed: {rollback}")),
            },
            None => Err(error),
        }
    }

    /// One target token, no draft: the committed row `[seed]`
    /// ([`SpecTarget::commit_row`], no rollback snapshot needed) with its
    /// feature capture, then the greedy or sampled pick, over the penalized
    /// row when the request has penalties (history = the loop's `emitted`,
    /// seed last, which the caller opened with `begin_window`). A row read as
    /// logits goes into a buffer the speculator keeps, and the feature row
    /// lands directly in the draft's feature log, so a token allocates and
    /// copies nothing but the row itself.
    fn step_one_token(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        position: usize,
        seed: u32,
    ) -> Result<SpecStep, String> {
        let before = self.target_hidden_host.len();
        let result = self.commit_one_token(gpu, target, position, seed);
        let token = match result {
            Ok(token) => token,
            Err(error) => {
                self.target_hidden_host.truncate(before);
                return Err(error);
            }
        };
        let grown = self.target_hidden_host.len() - before;
        if grown != self.row_elems() {
            self.target_hidden_host.truncate(before);
            return Err(format!(
                "Dflash2Speculator: target captured {grown} feature floats, need {}",
                self.row_elems()
            ));
        }
        self.host_tokens.push(seed);
        self.trim_host();
        Ok(SpecStep::new(std::iter::once(token), token, 0, 0).cap_emit(1))
    }

    /// The target half of [`Self::step_one_token`]: commit `seed`, append its
    /// feature row to the host log, return the next token.
    fn commit_one_token(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        position: usize,
        seed: u32,
    ) -> Result<u32, String> {
        let sampled = self.sampled();
        let penalized = self.request.penalties_active();
        let vs = self
            .verify_scratch
            .as_mut()
            .ok_or("Dflash2Speculator: verify scratch already freed")?;
        if sampled || penalized {
            let mut logits = std::mem::take(&mut self.logits_buf);
            let read = target.commit_row_logits(
                gpu,
                seed,
                position,
                vs.as_mut(),
                Some(&mut self.target_hidden_host),
                &mut logits,
            );
            let read = read.map(|()| self.ar_pick(&mut logits));
            self.logits_buf = logits;
            let token = read?;
            Ok(token)
        } else {
            match target.commit_row(
                gpu,
                seed,
                position,
                vs.as_mut(),
                Some(&mut self.target_hidden_host),
                false,
            )? {
                RowPick::Argmax(token) => Ok(token),
                RowPick::Logits(_) => {
                    Err("commit_row returned logits for an argmax request".into())
                }
            }
        }
    }

    /// Append the feature rows of the committed `tokens`.
    fn append_rows(&mut self, rows: &[f32], tokens: &[u32]) -> Result<(), String> {
        let elems = tokens.len() * self.row_elems();
        if rows.len() < elems {
            return Err(format!(
                "Dflash2Speculator: target captured {} feature floats, need {elems}",
                rows.len()
            ));
        }
        self.target_hidden_host.extend_from_slice(&rows[..elems]);
        self.host_tokens.extend_from_slice(tokens);
        self.trim_host();
        Ok(())
    }
}

impl Speculator for Dflash2Speculator {
    fn drafter_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        Some(self)
    }

    fn fork_lane(&mut self, gpu: &mut Gpu) -> Option<Result<Box<dyn LaneDrafter>, String>> {
        Some(
            new_draft_scratch(
                gpu,
                &self.config,
                self.block_size,
                self.ctx_capacity,
                self.weights.has_mq,
            )
            .map(|scratch| {
                Box::new(Dflash2Lane {
                    weights: std::sync::Arc::clone(&self.weights),
                    config: self.config.clone(),
                    scratch,
                    verify_scratch: None,
                    rows: Vec::new(),
                    base: 0,
                    tokens: Vec::new(),
                    window: self.feature_window,
                    block: self.block_size,
                    mask_row: self.mask_row.clone(),
                    lookup_enabled: self.lookup.is_some(),
                    pending_block: Vec::new(),
                }) as Box<dyn LaneDrafter>
            }),
        )
    }

    fn name(&self) -> &'static str {
        "dflash2"
    }

    fn session_route(&self) -> Option<crate::session_cache::SessionRoute> {
        Some(crate::session_cache::SessionRoute::Ar)
    }

    fn prefill(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        prompt_tokens: &[u32],
        prefill_tokens: &[u32],
        prefill_start: usize,
        cache_hit: bool,
        _resume_from: Option<usize>,
        abort: &dyn Fn() -> bool,
    ) -> Result<PrefillOutcome, String> {
        // The penalty history of the request: the rendered prompt (the whole
        // prompt, not the cache-fill suffix) unless the request penalizes
        // generated tokens only; opens the window of the first token's row.
        self.history
            .set_prompt(if self.request.penalty_generated_only {
                &[]
            } else {
                prompt_tokens
            });
        if let Some(lookup) = self.lookup.as_mut() {
            lookup.begin(prompt_tokens);
        }
        // A cold prefill resets the target and a hit restores or continues
        // it: either way no verify ticket is outstanding.
        if let Some(vs) = self.verify_scratch.as_mut() {
            vs.clear();
        }
        // A long retry can prefill without the old rows, but an abort must
        // leave those rows available if the next retry is shorter.
        let mut saved_rows = None;
        if cache_hit && prefill_start > 0 {
            let first_read = self
                .feature_window
                .map_or(0, |window| prompt_tokens.len().saturating_sub(window));
            if prefill_start <= first_read
                && self.check_host_rows(self.host_tokens.len()).is_ok()
                && self.can_resume_at(&prompt_tokens[..prefill_start], prefill_start)
            {
                let old_base = self.host_base;
                if old_base <= prefill_start {
                    let mut rows = std::mem::take(&mut self.target_hidden_host);
                    rows.truncate((prefill_start - old_base) * self.row_elems());
                    saved_rows = Some((rows, old_base));
                }
            }
        }
        let (fill, start) = if cache_hit {
            self.reuse_host(prompt_tokens, prefill_start)?;
            (prefill_tokens, prefill_start)
        } else {
            self.clear_host();
            (prompt_tokens, 0)
        };
        self.check_host_rows(start)?;
        let prefix_len = self.target_hidden_host.len();
        let prefix_base = self.host_base;
        let advance = target.spec_advance(
            gpu,
            fill,
            start,
            !cache_hit,
            abort,
            Some(&mut self.target_hidden_host),
        );
        if cache_hit && start > 0 && !matches!(advance.as_ref(), Ok(SpecAdvance::Ready { .. })) {
            self.target_hidden_host.truncate(prefix_len);
            self.host_base = prefix_base;
            if let Some((rows, base)) = saved_rows.take() {
                self.target_hidden_host = rows;
                self.host_base = base;
            }
        }
        let (last_argmax, last_logits) = match advance? {
            SpecAdvance::Aborted => return Ok(PrefillOutcome::Aborted),
            SpecAdvance::Ready {
                last_argmax,
                last_logits,
            } => (last_argmax, last_logits),
        };
        drop(saved_rows);
        self.rebase_host(start + fill.len())?;
        self.host_tokens.extend_from_slice(fill);
        self.check_host_rows(start + fill.len())?;
        let penalized = self.request.penalties_active();
        let first_token = match last_logits {
            // The first token sees the history's prompt tail (empty when the
            // request penalizes generated tokens only): AR's own pick.
            Some(mut logits)
                if self.sampled() || (penalized && !self.history.row(0).is_empty()) =>
            {
                self.ar_pick(&mut logits)
            }
            None if self.sampled() => {
                return Err(
                    "Dflash2Speculator: a sampled prefill needs the target's final-row logits"
                        .into(),
                );
            }
            None if penalized && !self.history.row(0).is_empty() => {
                return Err(
                    "Dflash2Speculator: a penalized prefill needs the target's final-row logits"
                        .into(),
                );
            }
            _ => last_argmax,
        };
        Ok(PrefillOutcome::Ready { first_token })
    }

    fn step(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        position: usize,
        seed: u32,
        emitted: &[u32],
        _grammar: Option<&mut dyn SpecGrammar>,
        temp: f32,
        max_emit: usize,
    ) -> Result<SpecStep, String> {
        if max_emit == 0 {
            return Err("Dflash2Speculator: max_emit=0 (no remaining output budget)".into());
        }
        let penalized = self.request.penalties_active();
        if (temp > 1e-6) != self.sampled() {
            return Err(format!(
                "Dflash2Speculator: step temperature {temp} differs from the request's {}",
                self.request.temp
            ));
        }
        self.check_host_rows(position)?;
        if penalized {
            // Row 0 of this window sees `prompt ‖ emitted` (seed included).
            self.history.begin_window(emitted);
        }
        if max_emit == 1 {
            let result = self.step_one_token(gpu, target, position, seed);
            return self.settle(gpu, target, result);
        }
        // The target's verify rows for this request class: a load whose multi-row windows
        // cannot keep the AR model's output for it steps one row (the AR decode) at a time;
        // an exact one caps the block at its rows and runs the whole window (verify, rollback
        // replay) under its exact latch.
        let max_rows = match target.verify_rows(self.sampled()) {
            VerifyRows::Refused => {
                let result = self.step_one_token(gpu, target, position, seed);
                return self.settle(gpu, target, result);
            }
            VerifyRows::Exact { max_rows } => Some(max_rows),
            VerifyRows::Ordinary => None,
        };
        let prior = target.set_exact_rows(max_rows.is_some());
        let result = self.window_step(
            gpu,
            target,
            position,
            seed,
            emitted,
            temp,
            max_emit,
            max_rows.unwrap_or(usize::MAX),
        );
        target.set_exact_rows(prior);
        result
    }

    fn on_forced_advance(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        tokens: &[u32],
        start_pos: usize,
        abort: &dyn Fn() -> bool,
    ) -> Result<bool, String> {
        if tokens.is_empty() {
            return Ok(true);
        }
        // Forced tokens must land in the feature rows too, or the next draft
        // conditions on a short prefix.
        self.check_host_rows(start_pos)?;
        if let SpecAdvance::Ready { .. } = target.spec_advance(
            gpu,
            tokens,
            start_pos,
            false,
            abort,
            Some(&mut self.target_hidden_host),
        )? {
            self.rebase_host(start_pos + tokens.len())?;
            self.host_tokens.extend_from_slice(tokens);
            self.check_host_rows(start_pos + tokens.len())?;
        }
        Ok(true)
    }

    fn supports_ar_step(&self) -> bool {
        self.retire.is_some()
    }

    /// A one-row window: the target's verify of `[seed]` (its recorded
    /// one-row graph after the first use) with the feature capture, the
    /// greedy or sampled pick of [`Self::step_one_token`], and the committed
    /// row appended to the draft context, which therefore stays whole.
    fn ar_step(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        position: usize,
        seed: u32,
        emitted: &[u32],
    ) -> Result<u32, String> {
        if self.retire.is_none() {
            return Err("Dflash2Speculator: this target has no AR step".into());
        }
        self.check_host_rows(position)?;
        if self.request.penalties_active() {
            self.history.begin_window(emitted);
        }
        let result = self.step_one_token(gpu, target, position, seed);
        self.settle(gpu, target, result).map(|step| step.next_seed)
    }

    fn supports_sampled_ar_step(&self) -> bool {
        true
    }

    fn supports_penalties(&self) -> bool {
        true
    }

    fn retire_break_even(&self) -> Option<crate::spec_retire::BreakEven> {
        self.retire
    }

    fn request_stats(&self) -> crate::spec::MtpRequestStats {
        let Some(lookup) = self.lookup.as_ref() else {
            return crate::spec::MtpRequestStats::default();
        };
        let c = lookup.lane.stats();
        crate::spec::MtpRequestStats {
            mtp_ngram: true,
            ngram_mod_windows: c.windows,
            ngram_mod_drafts: c.drafts,
            ngram_mod_accepted: c.accepted,
            ngram_mod_accept_rate: if c.drafts > 0 {
                (c.accepted as f64 / c.drafts as f64 * 1000.0).round() / 1000.0
            } else {
                0.0
            },
            ..Default::default()
        }
    }

    fn reset(&mut self, _gpu: &mut Gpu) -> Result<(), String> {
        self.clear_host();
        if let Some(lookup) = self.lookup.as_mut() {
            lookup.lane.end_request();
        }
        // The target was reset with the drafter: drop a stale verify ticket.
        if let Some(vs) = self.verify_scratch.as_mut() {
            vs.clear();
        }
        Ok(())
    }

    fn repair_terminal_prefix(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        window_start: usize,
        window_seed: u32,
        consumed: &[u32],
    ) -> Result<bool, String> {
        let replay = terminal_prefix_replay(window_seed, consumed);
        let end = window_start + replay.len();
        // The replay re-runs committed rows only, so their feature rows stand.
        if replay.is_empty()
            || window_start < self.host_base
            || self.host_tokens.get(window_start..end) != Some(replay.as_slice())
        {
            return Ok(false);
        }
        // The replay re-runs rows of the request's last window: on the rows that window
        // verified on, so the kept state is the one those rows wrote.
        let exact = matches!(target.verify_rows(self.sampled()), VerifyRows::Exact { .. });
        let vs = self.verify_scratch()?;
        let prior = target.set_exact_rows(exact);
        let repaired = target.repair_committed_prefix(gpu, vs.as_mut(), window_start, &replay);
        target.set_exact_rows(prior);
        if !repaired? {
            return Ok(false);
        }
        let row_elems = self.row_elems();
        self.target_hidden_host
            .truncate((end - self.host_base) * row_elems);
        self.host_tokens.truncate(end);
        // Device copies of rows at or past `end` are stale now.
        self.scratch.reset_upload_tracking();
        Ok(true)
    }

    fn reset_state_evidence(&self) -> Option<crate::spec::SpecResetEvidence> {
        let th = &self.scratch.thlog;
        Some(crate::spec::SpecResetEvidence {
            drafter_reset: self.target_hidden_host.is_empty()
                && th.uploaded_rows() == 0
                && th.proj_cached_rows() == 0
                && th.full_cached_rows() == 0
                && self.scratch.fc_preprojected_rows == 0,
            checkpoint_empty: true,
        })
    }

    fn block_size(&self) -> usize {
        self.block_size
    }

    fn ctx_capacity(&self) -> usize {
        self.ctx_capacity
    }

    fn can_resume_at(&self, prompt: &[u32], start: usize) -> bool {
        draft_resume_base(
            &self.host_tokens,
            self.host_base,
            self.feature_window,
            prompt,
            start,
        )
        .is_some()
    }

    fn supports_temp_verify(&self) -> bool {
        true
    }

    fn supports_chain_nucleus_verify(&self) -> bool {
        true
    }

    fn requires_greedy(&self) -> bool {
        false
    }

    /// Every sampled window verifies through [`accept_sampled_prefix`].
    fn supports_cactus(&self) -> bool {
        true
    }

    fn configure_request(&mut self, cfg: SpecRequestConfig) {
        self.rng = SpecRng::new(cfg.rng_seed);
        // AR's own seeding of the host sampler stream (`sampler_rng_reset`):
        // the request seed, folded to 32 bits, never 0.
        self.ar_state = ((cfg.rng_seed >> 32) as u32 ^ cfg.rng_seed as u32).max(1);
        self.history = PenaltyHistory::new(cfg.penalty_window());
        self.penalty_cfg = SamplerConfig {
            temperature: if cfg.temp > 1e-6 { cfg.temp } else { 0.0 },
            top_p: cfg.top_p,
            top_k: cfg.top_k,
            min_p: (cfg.min_p > 0.0).then_some(cfg.min_p),
            repeat_penalty: cfg.repeat_penalty,
            repeat_window: cfg.repeat_window,
            presence_penalty: cfg.presence_penalty,
            frequency_penalty: cfg.frequency_penalty,
            ..SamplerConfig::greedy()
        };
        self.request = cfg;
    }

    fn free(self: Box<Self>, gpu: &mut Gpu) {
        let Dflash2Speculator {
            weights,
            scratch,
            verify_scratch,
            ..
        } = *self;
        if let Ok(weights) = std::sync::Arc::try_unwrap(weights) {
            weights.free_gpu(gpu);
        }
        let (ranked, dense) = crate::dflash::ranked_head_counts();
        if ranked > 0 {
            eprintln!("[dflash2] ranked head: {ranked} windows, {dense} on the dense head");
        }
        *LAST_GRAPH_STATS.lock().unwrap() = Some(scratch.draft_graph_stats());
        scratch.free_gpu(gpu);
        if let Some(vs) = verify_scratch {
            vs.free(gpu);
        }
    }
}

impl Dflash2Speculator {
    /// One multi-row window of [`Speculator::step`]: a copy window or a drafted block, of at
    /// most `max_rows` rows (the target's exact verify cap, `usize::MAX` without one).
    #[allow(clippy::too_many_arguments)]
    fn window_step(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        position: usize,
        seed: u32,
        emitted: &[u32],
        temp: f32,
        max_emit: usize,
        max_rows: usize,
    ) -> Result<SpecStep, String> {
        let penalized = self.request.penalties_active();
        // Block of b rows: b-1 drafts + bonus never exceed the budget or the
        // target's exact verify rows.
        let b = self.block_size.min(max_emit).min(max_rows).max(2);
        let copy_offer = match self.lookup.as_mut() {
            Some(lookup) => lookup.proposal(seed, emitted, b),
            None => None,
        };
        if let (Some(lookup), Some(offer)) = (self.lookup.as_ref(), copy_offer.as_deref()) {
            if let Some(take) = lookup.plan(offer.len(), b, max_emit, position, self.ctx_capacity) {
                let result =
                    self.lookup_window(gpu, target, position, seed, &offer[..take], max_emit);
                return self.settle(gpu, target, result);
            }
        }
        let h = self.config.hidden;
        let drafts_n = b - 1;
        let traced = tracing_windows();
        let t_draft = traced.then(|| {
            let _ = gpu.hip.device_synchronize();
            std::time::Instant::now()
        });
        draft_forward_block(
            gpu,
            target,
            &self.weights,
            &self.config,
            &mut self.scratch,
            &mut self.mask_row,
            &self.target_hidden_host,
            self.host_base,
            position,
            seed,
            b,
        )?;
        let draft_ms = t_draft.map(|t| {
            let _ = gpu.hip.device_synchronize();
            t.elapsed().as_secs_f64() * 1e3
        });
        let t_selector = traced.then(std::time::Instant::now);

        // Selector over the target head's logits of the draft rows 1..b.
        let hidden_rows = self.scratch.x.sub_offset(h, drafts_n * h);
        run_head_hook(gpu, target, &hidden_rows, drafts_n)?;
        let sampled = self.sampled();
        let uniforms: Vec<f32> = if sampled {
            (0..drafts_n).map(|_| self.rng.next_f32()).collect()
        } else {
            Vec::new()
        };
        // The selector walks the rows with the verify rows' penalty history
        // (base ‖ earlier selected drafts), so q follows the penalized p; a
        // neutral request (or the kill switch) walks the raw scores.
        let mut selector_penalty = (penalized && self.draft_penalty).then(|| SelectorPenalty {
            cfg: &self.penalty_cfg,
            history: &mut self.history,
        });
        let proposal = propose_over_head(
            gpu,
            target,
            "Dflash2Speculator",
            &self.weights,
            &self.scratch,
            &hidden_rows,
            drafts_n,
            seed,
            if sampled { temp } else { 0.0 },
            sampled.then_some(uniforms.as_slice()),
            selector_penalty.as_mut(),
        )?;
        if let (Some(draft_ms), Some(t_selector)) = (draft_ms, t_selector) {
            let selector_ms = t_selector.elapsed().as_secs_f64() * 1e3;
            let hidden = gpu
                .download_f32(&hidden_rows)
                .map_err(|e| format!("Dflash2Speculator trace download: {e}"))?;
            let trace = DraftWindowTrace {
                position,
                seed,
                block: b,
                tokens: proposal.tokens.clone(),
                confidence_bits: proposal.confidence.iter().map(|c| c.to_bits()).collect(),
                hidden_fnv: fnv1a_f32_bits(&hidden[..drafts_n * h]),
                draft_ms,
                selector_ms,
            };
            if let Some(log) = WINDOW_TRACE.lock().unwrap().as_mut() {
                log.push(trace);
            }
        }
        // Verify only the confident prefix of the drafts: an unconfident draft
        // rarely survives the verify but still costs its target row. The cut is
        // draft-side only, so greedy output stays AR's and sampled acceptance
        // keeps AR's law.
        let drafts = &proposal.tokens[..verify_depth(&proposal.confidence)];
        let mut block = Vec::with_capacity(drafts.len() + 1);
        block.push(seed);
        block.extend_from_slice(drafts);
        let result = self.verify_window(gpu, target, position, &block, Some(&proposal), max_emit);
        let step = self.settle(gpu, target, result)?;
        if let Some(lookup) = self.lookup.as_mut() {
            lookup.observe_neural(
                block.len(),
                step.accepted,
                &step.emit,
                copy_offer.as_deref(),
                position,
            );
        }
        Ok(step)
    }

    /// Verify `block` (`[seed, drafts…]`), accept, commit the kept prefix
    /// and append its feature rows.
    fn verify_window(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        position: usize,
        block: &[u32],
        proposal: Option<&crate::dflash::DflashCandidateProposal>,
        max_emit: usize,
    ) -> Result<SpecStep, String> {
        let drafts = &block[1..];
        let sampled = self.sampled();
        let penalized = self.request.penalties_active();
        let fc_ready_rows = self
            .scratch
            .thlog
            .proj_cached_rows()
            .max(self.scratch.fc_preprojected_rows);
        if can_project_capture_on_device(
            sampled,
            penalized,
            gpu_resident_enabled(),
            self.scratch.draft_graph.enabled,
            fc_ready_rows,
            position,
            self.scratch.can_preproject_end(position + block.len()),
        ) {
            let mut vs = self.verify_scratch.take().ok_or("verify scratch freed")?;
            let maybe_picks =
                target.verify_block_keep_capture_device(gpu, block, position, vs.as_mut());
            self.verify_scratch = Some(vs);
            if let Some(picks) = maybe_picks? {
                let verdict = accept_greedy_prefix(drafts, &picks, None);
                let accepted = verdict.accepted;
                let bonus = *verdict
                    .committed
                    .last()
                    .ok_or("Dflash2Speculator: empty verdict")?;
                target.commit_prefix(
                    gpu,
                    block,
                    accepted,
                    position,
                    self.verify_scratch()?.as_mut(),
                )?;
                let capture_gpu = target.dflash_capture_device().ok_or(
                    "Dflash2Speculator: verify_block_keep_capture_device had no capture tensor",
                )?;
                let keep = accepted + 1;
                draft_project_device_rows(
                    gpu,
                    &self.weights,
                    &self.config,
                    &mut self.scratch,
                    capture_gpu,
                    position,
                    keep,
                )
                .map_err(|e| format!("Dflash2Speculator draft_project_device_rows: {e}"))?;
                // Mirror the committed feature rows on host so session reuse,
                // terminal repair, lane parking, and re-uploads stay exact.
                let fw = self.config.feature_width();
                let mut rows = Vec::with_capacity(keep * fw);
                gpu.download_f32_into(&capture_gpu.sub_offset(0, keep * fw), &mut rows)
                    .map_err(|e| format!("Dflash2Speculator capture download: {e}"))?;
                self.append_rows(&rows, &block[..keep])?;
                let emit = drafts[..accepted]
                    .iter()
                    .copied()
                    .chain(std::iter::once(bonus));
                return Ok(SpecStep::new(emit, bonus, drafts.len(), accepted).cap_emit(max_emit));
            }
        }
        let mut rows = Vec::with_capacity(block.len() * self.row_elems());
        let mut vs = self.verify_scratch.take().ok_or("verify scratch freed")?;
        let verdict = if sampled || penalized {
            // Penalized rows come back as full logits for greedy too: the
            // device argmax cannot see the penalties. Neutral requests keep
            // their routes (sampled: logits; greedy: the device argmax).
            let vocab = self.config.vocab_size;
            target
                .verify_block_logits(gpu, block, position, vs.as_mut(), Some(&mut rows))
                .and_then(|mut logits| {
                    if penalized {
                        penalize_verify_rows(
                            &mut logits,
                            vocab,
                            drafts,
                            &mut self.history,
                            &self.penalty_cfg,
                        )?;
                    }
                    if sampled {
                        self.accept_sampled(proposal, drafts, &logits)
                    } else {
                        accept_greedy_rows(drafts, &logits, vocab)
                    }
                })
        } else {
            target
                .verify_block(gpu, block, position, vs.as_mut(), Some(&mut rows))
                .map(|picks| accept_greedy_prefix(drafts, &picks, None))
        };
        self.verify_scratch = Some(vs);
        let verdict = verdict?;
        let accepted = verdict.accepted;
        let bonus = *verdict
            .committed
            .last()
            .ok_or("Dflash2Speculator: empty verdict")?;
        target.commit_prefix(
            gpu,
            block,
            accepted,
            position,
            self.verify_scratch()?.as_mut(),
        )?;
        self.append_rows(&rows, &block[..=accepted])?;
        let emit = drafts[..accepted]
            .iter()
            .copied()
            .chain(std::iter::once(bonus));
        Ok(SpecStep::new(emit, bonus, drafts.len(), accepted).cap_emit(max_emit))
    }

    /// Sampled acceptance of one window against the verify's `logits`
    /// (`(drafts + 1) × vocab`): the selector's sparse `q` per draft row.
    fn accept_sampled(
        &mut self,
        proposal: Option<&crate::dflash::DflashCandidateProposal>,
        drafts: &[u32],
        logits: &[f32],
    ) -> Result<crate::spec::GreedyAccept, String> {
        let vocab = self.config.vocab_size;
        if logits.len() != (drafts.len() + 1) * vocab {
            return Err(format!(
                "Dflash2Speculator: verify returned {} logits for {} rows of {vocab}",
                logits.len(),
                drafts.len() + 1
            ));
        }
        let q = match proposal {
            Some(proposal) => selector_q(proposal, drafts.len())?,
            // A copied candidate is drawn from no distribution: its proposal
            // law is the point mass on it.
            None => point_mass_q(drafts),
        };
        let spec = self.sample_spec();
        let mut scratch = Vec::new();
        accept_sampled_prefix(
            drafts,
            &q,
            None,
            self.request.cactus_delta,
            &mut self.rng,
            &mut SparseDist::default(),
            |row, out| {
                out.build_from_logits(&logits[row * vocab..(row + 1) * vocab], spec, &mut scratch)
            },
        )
    }
}

/// AR's pick from one target row: [`apply_logit_policy_cpu`] over `history`
/// (repeat, presence / frequency, blocked), then [`crate::llama::sample_top_k_p_with_state`]
/// at `cfg`'s temperature, `top_p`, `top_k` and `min_p` against the xorshift32
/// `state`: exactly the two calls of [`crate::sampler::sample_cpu`], so for one
/// row, one history and one state the token and the advanced state are AR's.
/// Greedy (`temperature <= 0`) is the argmax of the penalized row and leaves
/// `state` alone. `state` must be nonzero.
pub(crate) fn ar_pick_token(
    logits: &mut [f32],
    history: &[u32],
    cfg: &SamplerConfig,
    state: &mut u32,
) -> u32 {
    apply_logit_policy_cpu(logits, history, cfg);
    crate::llama::sample_top_k_p_with_state(
        logits,
        cfg.temperature,
        cfg.top_p,
        cfg.top_k,
        cfg.min_p,
        state,
    )
}

/// Penalize every row of a verify window's `logits` (`(drafts + 1) × vocab`)
/// in place with AR's policy arithmetic ([`apply_logit_policy_cpu`]): row `r`
/// is the target's row after `drafts[..r]`, so it sees the window's base
/// history (`prompt ‖ emitted` or `emitted`, seed last) plus those drafts,
/// trailing `repeat_window` tokens. `history` must be at its window's start
/// ([`PenaltyHistory::begin_window`]) and is left there.
fn penalize_verify_rows(
    logits: &mut [f32],
    vocab: usize,
    drafts: &[u32],
    history: &mut PenaltyHistory,
    cfg: &SamplerConfig,
) -> Result<(), String> {
    if logits.len() != (drafts.len() + 1) * vocab {
        return Err(format!(
            "Dflash2Speculator: verify returned {} logits for {} rows of {vocab}",
            logits.len(),
            drafts.len() + 1
        ));
    }
    for (row, logit_row) in logits.chunks_exact_mut(vocab).enumerate() {
        apply_logit_policy_cpu(logit_row, history.row(row), cfg);
        if let Some(&draft) = drafts.get(row) {
            history.push_draft(draft);
        }
    }
    history.rewind_drafts();
    Ok(())
}

/// Greedy acceptance of one window against its target `logits` rows
/// (`(drafts + 1) × vocab`, penalized or not): the per-row argmax, the rule
/// AR's `sample_cpu` applies at temperature 0, then the shared accept-prefix
/// rule.
fn accept_greedy_rows(
    drafts: &[u32],
    logits: &[f32],
    vocab: usize,
) -> Result<crate::spec::GreedyAccept, String> {
    if logits.len() != (drafts.len() + 1) * vocab {
        return Err(format!(
            "Dflash2Speculator: verify returned {} logits for {} rows of {vocab}",
            logits.len(),
            drafts.len() + 1
        ));
    }
    let picks: Vec<u32> = logits.chunks_exact(vocab).map(argmax).collect();
    Ok(accept_greedy_prefix(drafts, &picks, None))
}

/// The selector's per-row draft distributions of the first `rows` rows: row
/// `r` puts its softmax probability on each of its top-K candidates
/// (`draft_indices` of the reference `_rejection_sample`).
fn selector_q(
    proposal: &crate::dflash::DflashCandidateProposal,
    rows: usize,
) -> Result<Vec<SparseDist>, String> {
    let k = proposal.top_k;
    let probs = proposal
        .probabilities
        .as_ref()
        .ok_or("Dflash2Speculator: sampled selector returned no q")?;
    if proposal.candidates.len() < rows * k || probs.len() < rows * k {
        return Err("Dflash2Speculator: selector q shape mismatch".into());
    }
    Ok((0..rows)
        .map(|r| {
            let mut q = SparseDist::default();
            q.set_entries(
                proposal.candidates[r * k..(r + 1) * k]
                    .iter()
                    .copied()
                    .zip(probs[r * k..(r + 1) * k].iter().copied()),
            );
            q
        })
        .collect())
}

/// Raw feature rows the draft projects per `fc` GEMM through its staging
/// buffer ([`DflashScratch::new_windowed_staged`]): every window's new rows
/// (`<= DFLASH_BLOCK_MAX + 1`) in one GEMM, a cold prompt's window in
/// `window / 128` of them. 128 Raon-1-mini feature rows (51200 F32) are 26 MB
/// where the raw window ring was 0.42 GB.
const FEATURE_STAGE_ROWS: usize = 128;

/// Selector-confidence product below which a window stops verifying drafts.
/// HIPF-135, Flash-Next on gfx1151 (verify ~36 ms + ~6 ms per row): over 6122
/// block-8 windows, products 0.3-0.5 maximize the simulated tok/s (+18% over
/// the best fixed depth).
const VERIFY_CONFIDENCE: f32 = 0.5;

/// Drafts a window verifies: the longest prefix whose running product of
/// selector confidences stays at or above [`VERIFY_CONFIDENCE`], at least one.
/// `confidence[r]` must not depend on row `r`'s own draw
/// ([`crate::dflash::selector_row_confidence`]): the cut is then a stopping
/// rule on the earlier drafts, which keeps sampled acceptance exact.
fn verify_depth(confidence: &[f32]) -> usize {
    let mut product = 1.0;
    let confident = confidence
        .iter()
        .take_while(|&&c| {
            product *= c;
            product >= VERIFY_CONFIDENCE
        })
        .count();
    confident.max(1).min(confidence.len())
}

/// The draft forward of the noise block `[seed, MASK × (b-1)]` at `position`
/// over the committed feature `rows` (from position `base`): the draft's
/// final rows land in `scratch.x`. Fills `mask_row` on first use.
#[allow(clippy::too_many_arguments)]
fn draft_forward_block(
    gpu: &mut Gpu,
    target: &mut dyn SpecTarget,
    weights: &DflashWeights,
    config: &DflashConfig,
    scratch: &mut DflashScratch,
    mask_row: &mut Vec<f32>,
    rows: &[f32],
    base: usize,
    position: usize,
    seed: u32,
    b: usize,
) -> Result<(), String> {
    let h = config.hidden;
    let use_gpu_resident = gpu_resident_enabled() && !scratch.draft_graph.enabled;
    // Noise block [seed, MASK × (b-1)]: prefer GPU-resident batched embedding directly into
    // `scratch.x` (zero DtoH sync, zero CPU assembly, zero 64 KB HtoD).
    let mut noise_buf = Vec::new();
    let embedded_on_device = if use_gpu_resident && b <= 32 {
        let mut token_ids = [config.mask_token_id; 32];
        token_ids[0] = seed;
        target.embed_rows_device(gpu, &token_ids[..b], &scratch.x)?
    } else {
        false
    };
    let noise_opt: Option<&[f32]> = if embedded_on_device {
        None
    } else {
        if mask_row.is_empty() {
            *mask_row = target.embed_row(gpu, config.mask_token_id)?;
        }
        let seed_row = target.embed_row(gpu, seed)?;
        if seed_row.len() != h || mask_row.len() != h {
            return Err(format!(
                "Dflash2Speculator: target embedding rows have {} floats, the draft needs {h}",
                seed_row.len()
            ));
        }
        noise_buf.reserve(b * h);
        noise_buf.extend_from_slice(&seed_row);
        for _ in 1..b {
            noise_buf.extend_from_slice(mask_row);
        }
        Some(&noise_buf)
    };
    let target_hidden_opt = if use_gpu_resident && scratch.fc_preprojected_rows >= position {
        None
    } else {
        Some(rows)
    };
    let (positions_q, positions_k): (Vec<i32>, Vec<i32>) = if use_gpu_resident {
        (Vec::new(), Vec::new())
    } else {
        // Context rows sit at their absolute positions, the block after them.
        (
            (position as i32..(position + b) as i32).collect(),
            (0..(position + b) as i32).collect(),
        )
    };
    draft_forward_based(
        gpu,
        weights,
        config,
        noise_opt,
        target_hidden_opt,
        base,
        &positions_q,
        &positions_k,
        b,
        position,
        scratch,
        false,
    )
    .map_err(|e| format!("Dflash2Speculator draft_forward: {e}"))
}

/// A greedy request's draft context parked in a target lane
/// ([`Dflash2Speculator::take_lane`]): its committed feature rows and its own
/// draft scratch (the uploaded rows and their projection), over the
/// speculator's shared weights. The lane drafts its windows
/// ([`Self::draft`]); the target verifies them in its own batched step and
/// hands the committed rows back ([`Self::commit`]).
pub struct Dflash2Lane {
    weights: std::sync::Arc<DflashWeights>,
    config: DflashConfig,
    scratch: DflashScratch,
    verify_scratch: Option<Box<dyn SpecScratch>>,
    rows: Vec<f32>,
    base: usize,
    tokens: Vec<u32>,
    window: Option<usize>,
    block: usize,
    mask_row: Vec<f32>,
    lookup_enabled: bool,
    /// The store commits emitted tokens, so keep the drafted input block for row mapping.
    pending_block: Vec<u32>,
}

// SAFETY: a lane and the speculator it shares its weights with live on the
// one thread that owns their GPU; the `Arc` only counts owners and is never
// used from two threads at once.
unsafe impl Send for Dflash2Lane {}

impl Dflash2Lane {
    fn row_elems(&self) -> usize {
        self.config.feature_width()
    }

    /// Committed positions the feature rows end at.
    pub fn position(&self) -> usize {
        self.base + self.rows.len() / self.row_elems()
    }

    /// The greedy window at `position` on `seed`: the selector's drafts cut
    /// to the confident prefix ([`verify_depth`]), at most `max_drafts` (0:
    /// an AR row, nothing drafted). Exactly the drafts the singleton's
    /// greedy window verifies for the same budget.
    pub fn draft(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        position: usize,
        seed: u32,
        max_drafts: usize,
    ) -> Result<Vec<u32>, String> {
        if !self.truncate(position) || self.tokens.len() != position {
            return Err(format!(
                "Dflash2Lane: feature rows end at {}, the window starts at {position}",
                self.position()
            ));
        }
        if max_drafts == 0 {
            return Ok(Vec::new());
        }
        // The singleton's block for `max_emit = max_drafts + 1`.
        let b = self.block.min(max_drafts.saturating_add(1));
        let drafts_n = b - 1;
        draft_forward_block(
            gpu,
            target,
            &self.weights,
            &self.config,
            &mut self.scratch,
            &mut self.mask_row,
            &self.rows,
            self.base,
            position,
            seed,
            b,
        )?;
        let h = self.config.hidden;
        let hidden_rows = self.scratch.x.sub_offset(h, drafts_n * h);
        let proposal = propose_over_head(
            gpu,
            target,
            "Dflash2Lane",
            &self.weights,
            &self.scratch,
            &hidden_rows,
            drafts_n,
            seed,
            0.0,
            None,
            None,
        )?;
        let depth = verify_depth(&proposal.confidence);
        Ok(proposal.tokens[..depth].to_vec())
    }

    /// The verify committed `tokens` (the window's seed and its accepted
    /// drafts) at the context's end; `rows` holds at least their feature
    /// rows, in order.
    pub fn commit(&mut self, rows: &[f32], tokens: &[u32]) -> Result<(), String> {
        let row_elems = self.row_elems();
        commit_lane_context(
            &mut self.rows,
            &mut self.base,
            &mut self.tokens,
            rows,
            tokens,
            row_elems,
            self.window,
        )
    }

    /// Whether the context holds every row through committed position `end`.
    pub fn holds(&self, end: usize) -> bool {
        (self.base..=self.position()).contains(&end)
    }

    /// Keep the context through committed position `end` (a cancelled lane
    /// rewound to it). Whether it holds every row through `end`.
    pub fn truncate(&mut self, end: usize) -> bool {
        let row_elems = self.row_elems();
        match truncate_lane_context(&mut self.rows, &mut self.tokens, self.base, row_elems, end) {
            Some(rewound) => {
                if rewound {
                    // Device copies of rows at or past `end` are stale now.
                    self.scratch.reset_upload_tracking();
                }
                true
            }
            None => false,
        }
    }

    /// Free the lane's draft scratch (the weights stay with the speculator).
    pub fn free(self, gpu: &mut Gpu) {
        self.scratch.free_gpu(gpu);
        if let Some(scratch) = self.verify_scratch {
            scratch.free(gpu);
        }
        if let Ok(weights) = std::sync::Arc::try_unwrap(self.weights) {
            weights.free_gpu(gpu);
        }
    }
}

impl Dflash2Speculator {
    /// Move a neutral (penalty-free) greedy or sampled request's draft context
    /// into a lane. The speculator takes the lane's scratch so it can continue
    /// with an empty context.
    pub fn take_lane(
        &mut self,
        gpu: &mut Gpu,
        position: usize,
        spare: Option<Dflash2Lane>,
    ) -> Result<Dflash2Lane, String> {
        let mut lane = match spare {
            Some(lane) => {
                if let Err(error) = self.check_lane_context(position) {
                    lane.free(gpu);
                    return Err(error);
                }
                lane
            }
            None => {
                self.check_lane_context(position)?;
                Dflash2Lane {
                    weights: std::sync::Arc::clone(&self.weights),
                    config: self.config.clone(),
                    scratch: new_draft_scratch(
                        gpu,
                        &self.config,
                        self.block_size,
                        self.ctx_capacity,
                        self.weights.has_mq,
                    )?,
                    verify_scratch: None,
                    rows: Vec::new(),
                    base: 0,
                    tokens: Vec::new(),
                    window: self.feature_window,
                    block: self.block_size,
                    mask_row: self.mask_row.clone(),
                    lookup_enabled: self.lookup.is_some(),
                    pending_block: Vec::new(),
                }
            }
        };
        if let Err(error) = self.take_lane_into(&mut lane) {
            lane.free(gpu);
            return Err(error);
        }
        Ok(lane)
    }

    fn check_lane_context(&self, position: usize) -> Result<(), String> {
        if self.request.penalties_active() {
            return Err("Dflash2Speculator: only a penalty-free request drafts in a lane".into());
        }
        self.check_host_rows(position)?;
        if self.host_tokens.len() != position {
            return Err(format!(
                "Dflash2Speculator: {} draft tokens, expected {position}",
                self.host_tokens.len()
            ));
        }
        Ok(())
    }

    fn take_lane_into(&mut self, lane: &mut Dflash2Lane) -> Result<(), String> {
        if !dflash2_lane_dimensions_match(
            self.row_elems(),
            self.block_size,
            lane.row_elems(),
            lane.block,
        ) {
            return Err("Dflash2Speculator: spare lane has incompatible draft dimensions".into());
        }
        lane.scratch.reset_upload_tracking();
        std::mem::swap(&mut self.scratch, &mut lane.scratch);
        lane.weights = std::sync::Arc::clone(&self.weights);
        lane.config = self.config.clone();
        lane.rows = std::mem::take(&mut self.target_hidden_host);
        lane.base = std::mem::take(&mut self.host_base);
        lane.tokens = std::mem::take(&mut self.host_tokens);
        lane.window = self.feature_window;
        lane.block = self.block_size;
        lane.mask_row.clone_from(&self.mask_row);
        lane.lookup_enabled = self.lookup.is_some();
        lane.pending_block.clear();
        if let Some(vs) = lane.verify_scratch.as_mut() {
            vs.clear();
        }
        if let Some(vs) = self.verify_scratch.as_mut() {
            vs.clear();
        }
        Ok(())
    }

    /// The reverse of [`Self::take_lane`]: the lane's context becomes this
    /// speculator's, and the lane receives the speculator's empty scratch.
    pub fn adopt_lane(&mut self, mut lane: Dflash2Lane) -> Dflash2Lane {
        self.adopt_lane_from(&mut lane);
        lane
    }

    fn adopt_lane_from(&mut self, lane: &mut Dflash2Lane) {
        std::mem::swap(&mut self.scratch, &mut lane.scratch);
        self.target_hidden_host = std::mem::take(&mut lane.rows);
        self.host_base = std::mem::take(&mut lane.base);
        self.host_tokens = std::mem::take(&mut lane.tokens);
        lane.pending_block.clear();
        if let Some(vs) = self.verify_scratch.as_mut() {
            vs.clear();
        }
    }
}

fn dflash2_drafter(spec: &mut dyn Speculator) -> Result<&mut Dflash2Speculator, String> {
    spec.drafter_any_mut()
        .and_then(|any| any.downcast_mut())
        .ok_or_else(|| "Dflash2Lane: expected a DFlash2 speculator".into())
}

impl LaneDrafter for Dflash2Lane {
    fn park(
        &mut self,
        _gpu: &mut Gpu,
        from: &mut dyn Speculator,
        _emitted: &[u32],
        position: usize,
    ) -> Result<(), String> {
        let from = dflash2_drafter(from)?;
        if !dflash2_lane_takes(from.lookup.is_some(), &from.request) {
            return Err(
                "Dflash2Lane: window lanes require neutral greedy requests without lookup".into(),
            );
        }
        from.check_lane_context(position)?;
        from.take_lane_into(self)
    }

    fn takes(&self, config: &SpecRequestConfig) -> bool {
        dflash2_lane_takes(self.lookup_enabled, config)
    }

    fn unpark(&mut self, _gpu: &mut Gpu, to: &mut dyn Speculator) -> Result<(), String> {
        dflash2_drafter(to)?.adopt_lane_from(self);
        Ok(())
    }

    fn capture(&self) -> WindowCapture {
        WindowCapture::Hidden {
            dim: self.row_elems(),
        }
    }

    fn max_drafts(&self) -> usize {
        self.block.saturating_sub(1)
    }

    fn draft(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        position: usize,
        seed: u32,
        k: usize,
    ) -> Result<Vec<u32>, String> {
        self.pending_block.clear();
        let drafts = Dflash2Lane::draft(self, gpu, target, position, seed, k)?;
        let mut block = Vec::with_capacity(drafts.len().saturating_add(1));
        block.push(seed);
        block.extend(drafts);
        self.pending_block.extend_from_slice(&block);
        Ok(block)
    }

    fn singleton(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        position: usize,
        seed: u32,
        k: usize,
    ) -> Result<LaneWindow, String> {
        let block = <Self as LaneDrafter>::draft(self, gpu, target, position, seed, k)?;
        if self.verify_scratch.is_none() {
            self.verify_scratch = match target.new_spec_scratch(gpu, self.block) {
                Ok(scratch) => Some(scratch),
                Err(error) => {
                    self.pending_block.clear();
                    return Err(error);
                }
            };
        }
        let row_elems = self.row_elems();
        let mut rows = Vec::with_capacity(block.len() * row_elems);
        let eos = target.eos_token();
        let verified = (|| {
            let scratch = self
                .verify_scratch
                .as_mut()
                .ok_or("Dflash2Lane: verify scratch was not allocated")?;
            let picks =
                target.verify_block(gpu, &block, position, scratch.as_mut(), Some(&mut rows))?;
            if picks.len() != block.len() {
                return Err(format!(
                    "Dflash2Lane: verify returned {} picks for {} rows",
                    picks.len(),
                    block.len()
                ));
            }
            commit_verified(&block, &picks, eos, &rows, row_elems, |accept_len| {
                target.commit_prefix(gpu, &block, accept_len, position, scratch.as_mut())
            })
        })();
        match verified {
            Ok((accept, inputs)) => {
                self.pending_block.clear();
                Dflash2Lane::commit(self, &rows, inputs)?;
                Ok(LaneWindow {
                    committed: accept.committed,
                    accepted: accept.accepted,
                    ar: false,
                })
            }
            Err(error) => {
                let rollback = self
                    .verify_scratch
                    .as_mut()
                    .and_then(|scratch| target.abandon_verify(gpu, scratch.as_mut()).err());
                self.pending_block.clear();
                Err(match rollback {
                    Some(rollback) => format!("{error}; target rollback failed: {rollback}"),
                    None => error,
                })
            }
        }
    }

    fn commit(
        &mut self,
        gpu: &mut Gpu,
        committed: &[u32],
        block_len: usize,
        hidden: Option<&GpuTensor>,
    ) -> Result<(), String> {
        let block = std::mem::take(&mut self.pending_block);
        if block.len() != block_len {
            return Err(format!(
                "Dflash2Lane: committed block length {block_len}, drafted {} rows",
                block.len()
            ));
        }
        let inputs = lane_committed_inputs(&block, committed)?;
        let input_elems = inputs
            .len()
            .checked_mul(self.row_elems())
            .ok_or("Dflash2Lane: captured feature size overflow")?;
        let hidden = hidden.ok_or("Dflash2Lane: shared verify omitted feature capture")?;
        let capture = hidden.try_sub_offset(0, input_elems)?;
        let rows = gpu
            .download_f32(&capture)
            .map_err(|error| format!("Dflash2Lane: download verify features: {error}"))?;
        Dflash2Lane::commit(self, &rows, inputs)
    }

    fn free(self: Box<Self>, gpu: &mut Gpu) {
        Dflash2Lane::free(*self, gpu);
    }
}

fn commit_verified<'a>(
    block: &'a [u32],
    picks: &[u32],
    eos: u32,
    rows: &[f32],
    row_elems: usize,
    commit_prefix: impl FnOnce(usize) -> Result<(), String>,
) -> Result<(crate::spec::GreedyAccept, &'a [u32]), String> {
    let accept = accept_greedy_prefix(&block[1..], picks, Some(eos));
    let inputs = lane_committed_inputs(block, &accept.committed)?;
    let input_elems = inputs
        .len()
        .checked_mul(row_elems)
        .ok_or("Dflash2Lane: captured feature size overflow")?;
    if rows.len() < input_elems {
        return Err(format!(
            "Dflash2Lane: target captured {} feature floats, need {input_elems}",
            rows.len()
        ));
    }
    // The store counts the emitted EOS, but the target must not consume it as input.
    commit_prefix(inputs.len() - 1)?;
    Ok((accept, inputs))
}

fn commit_lane_context(
    rows: &mut Vec<f32>,
    base: &mut usize,
    tokens: &mut Vec<u32>,
    captured: &[f32],
    inputs: &[u32],
    row_elems: usize,
    window: Option<usize>,
) -> Result<(), String> {
    let elems = inputs.len() * row_elems;
    if captured.len() < elems {
        return Err(format!(
            "Dflash2Lane: {} feature floats, the commit of {} tokens needs {elems}",
            captured.len(),
            inputs.len()
        ));
    }
    *base += append_lane_features(rows, &captured[..elems], row_elems, window);
    tokens.extend_from_slice(inputs);
    Ok(())
}

fn lane_committed_inputs<'a>(block: &'a [u32], committed: &[u32]) -> Result<&'a [u32], String> {
    if committed.is_empty() || committed.len() > block.len() {
        return Err("Dflash2Lane: invalid committed verify block".into());
    }
    Ok(&block[..committed.len()])
}

fn dflash2_lane_takes(lookup_enabled: bool, config: &SpecRequestConfig) -> bool {
    !lookup_enabled && config.temp <= 1e-6 && !config.penalties_active()
}

fn dflash2_lane_dimensions_match(
    spec_row_elems: usize,
    spec_block: usize,
    lane_row_elems: usize,
    lane_block: usize,
) -> bool {
    spec_row_elems == lane_row_elems && spec_block == lane_block
}

fn truncate_lane_context(
    rows: &mut Vec<f32>,
    tokens: &mut Vec<u32>,
    base: usize,
    row_elems: usize,
    end: usize,
) -> Option<bool> {
    if row_elems == 0 || rows.len() % row_elems != 0 {
        return None;
    }
    let position = base.checked_add(rows.len() / row_elems)?;
    if !(base..=position).contains(&end) {
        return None;
    }
    let rewound = end < position;
    if rewound {
        rows.truncate((end - base) * row_elems);
        tokens.truncate(end);
    }
    Some(rewound)
}

#[allow(clippy::too_many_arguments)]
fn lane_context_is_parkable(
    penalized: bool,
    row_elems: usize,
    rows_len: usize,
    host_base: usize,
    tokens_len: usize,
    position: usize,
    keep: usize,
) -> bool {
    !penalized
        && row_elems > 0
        && rows_len % row_elems == 0
        && host_base.checked_add(rows_len / row_elems) == Some(position)
        && tokens_len == position
        // The lane must still hold the rows through `keep` to rewind to it.
        && (host_base..=position).contains(&keep)
}

impl Dflash2Speculator {
    /// Whether this neutral (penalty-free) context is aligned for a lane at
    /// `position` that keeps (rewinds to) its first `keep` rows.
    pub fn can_park_lane(&self, position: usize, keep: usize) -> bool {
        lane_context_is_parkable(
            self.request.penalties_active(),
            self.row_elems(),
            self.target_hidden_host.len(),
            self.host_base,
            self.host_tokens.len(),
            position,
            keep,
        )
    }
}

/// The draft scratch [`build_dflash2_speculator`] runs on: an all-sliding
/// draft was trained over its declared window, so it reads its context
/// through the projected rows only and stages the raw feature rows from the
/// host ([`DflashScratch::new_windowed_staged`]) instead of keeping a
/// window-high raw ring on the device; a split draft keeps the raw window
/// (its full layer reads it); an unwindowed draft keeps every row. Running
/// the draft over any other span than its declared window is a
/// train/inference mask mismatch.
pub fn new_draft_scratch(
    gpu: &mut Gpu,
    config: &DflashConfig,
    block: usize,
    ctx_capacity: usize,
    has_mq: bool,
) -> Result<DflashScratch, String> {
    match config.declared_window {
        Some(w) if config.all_layers_sliding => DflashScratch::new_windowed_staged(
            gpu,
            config,
            block,
            w,
            ctx_capacity,
            has_mq,
            FEATURE_STAGE_ROWS,
        ),
        Some(w) => DflashScratch::new_windowed(gpu, config, block, w, w, ctx_capacity, has_mq),
        None => DflashScratch::new_with_mq(gpu, config, block, ctx_capacity, has_mq),
    }
    .map_err(|e| format!("{e}"))
}

/// Build a DFlash2 speculator for `target` from a converted draft HFQ
/// (`dflash_convert`, F16 or MQ). `block` is the runtime proposal width
/// (seed included), `2..=DFLASH_BLOCK_MAX`; the caller bounds it by the
/// target's exact verify rows. Refuses a draft without the candidate
/// selector (legacy DFlash).
pub fn build_dflash2_speculator(
    gpu: &mut Gpu,
    draft_hfq_path: &str,
    target: &mut dyn SpecTarget,
    ctx_capacity: usize,
    block: usize,
) -> Result<Box<dyn Speculator>, String> {
    build_dflash2_speculator_with_lookup(gpu, draft_hfq_path, target, ctx_capacity, block, None)
}

/// [`build_dflash2_speculator`] with the verbatim-copy lookup armed
/// (`speculation.dflash_lookup`): `lookup` is the request-local copy lane
/// ([`CopyLane::new_wide`], at most `block - 1` candidates per window) every
/// request this speculator serves takes copy windows from; `None` is the
/// neural-only chain.
pub fn build_dflash2_speculator_with_lookup(
    gpu: &mut Gpu,
    draft_hfq_path: &str,
    target: &mut dyn SpecTarget,
    ctx_capacity: usize,
    block: usize,
    lookup: Option<CopyLane>,
) -> Result<Box<dyn Speculator>, String> {
    let draft_hfq = HfqFile::open(Path::new(draft_hfq_path)).map_err(|e| format!("{e}"))?;
    let config = DflashConfig::from_hfq(&draft_hfq)
        .ok_or_else(|| "DFlash2 draft: missing or malformed `dflash` metadata".to_string())?;
    if config.selector_rank.is_none() || config.selector_top_k.is_none() {
        return Err(format!(
            "draft '{draft_hfq_path}' is a legacy DFlash draft (no candidate selector); \
             this target runs DFlash2 drafts only"
        ));
    }
    if !(2..=DFLASH_BLOCK_MAX).contains(&block) {
        return Err(format!(
            "DFlash2 block {block} is outside 2..={DFLASH_BLOCK_MAX}"
        ));
    }
    config.validate_causal_route()?;
    let target_streams = target.dflash_streams_per_layer();
    if target_streams != config.target_streams_per_layer {
        return Err(format!(
            "DFlash2 draft '{draft_hfq_path}' expects target_streams_per_layer {} but the target \
             captures {target_streams} stream(s) per extract layer",
            config.target_streams_per_layer
        ));
    }
    let weights = DflashWeights::load(gpu, &draft_hfq, &config).map_err(|e| format!("{e}"))?;
    if !weights.has_candidate_selector() {
        weights.free_gpu(gpu);
        return Err("DFlash2 draft: candidate selector tensors are missing".into());
    }
    let scratch = new_draft_scratch(gpu, &config, block, ctx_capacity, weights.has_mq);
    let mut scratch = match scratch {
        Ok(scratch) => scratch,
        Err(e) => {
            weights.free_gpu(gpu);
            return Err(e);
        }
    };
    match DRAFT_GRAPH_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => scratch.set_draft_graph(false),
        2 => scratch.set_draft_graph(true),
        _ => {}
    }
    // An all-sliding draft reads only its last `W` context rows: the host and
    // the target keep just those (a split draft's full layer reads them all).
    let feature_window = config.declared_window.filter(|_| config.all_layers_sliding);
    target.set_dflash_extract_layers(config.target_layer_ids.clone());
    if let Some(window) = feature_window {
        target.set_dflash_feature_window(window);
    }
    let retire = target.dflash_retire_break_even(gpu, weights.has_mq);
    let verify_scratch = match target.new_spec_scratch(gpu, block) {
        Ok(vs) => vs,
        Err(e) => {
            target.set_dflash_extract_layers(Vec::new());
            weights.free_gpu(gpu);
            scratch.free_gpu(gpu);
            return Err(e);
        }
    };
    Ok(Box::new(Dflash2Speculator {
        weights: std::sync::Arc::new(weights),
        scratch,
        config,
        target_hidden_host: Vec::new(),
        host_base: 0,
        host_tokens: Vec::new(),
        feature_window,
        verify_scratch: Some(verify_scratch),
        block_size: block,
        ctx_capacity,
        mask_row: Vec::new(),
        request: SpecRequestConfig::default(),
        rng: SpecRng::new(0),
        draft_penalty: draft_penalty_enabled(),
        history: PenaltyHistory::default(),
        penalty_cfg: SamplerConfig::greedy(),
        retire,
        logits_buf: Vec::new(),
        ar_state: 1,
        lookup: lookup.map(DflashLookup::new),
    }))
}

/// Where the draft context restarts when the target continues `prompt` at
/// `start` (a session restore or a live continuation). The host holds rows
/// `host_base..host_tokens.len()`, committed for `host_tokens`. The draft's
/// next forward reads rows `prompt.len() - window..` (`window` `None`: every
/// row) and needs all of them held; rows below `start` can only come from
/// the host, and only when committed for this prompt's prefix.
/// `Some(host_base)` keeps the host rows, `Some(start)` restarts empty at
/// `start` (the forward reads nothing below it) and `None` cannot resume.
fn draft_resume_base(
    host_tokens: &[u32],
    host_base: usize,
    window: Option<usize>,
    prompt: &[u32],
    start: usize,
) -> Option<usize> {
    let first_read = window.map_or(0, |w| prompt.len().saturating_sub(w));
    if start <= first_read {
        return Some(start);
    }
    let kept = host_base <= first_read
        && host_tokens
            .get(..start)
            .is_some_and(|held| prompt.get(..start) == Some(held));
    kept.then_some(host_base)
}

/// Keep the last `keep` rows of `rows_elems`-wide feature rows once the
/// buffer holds more than `2 * keep` rows (amortized one copy per `keep`
/// appended rows). Returns the rows dropped from the front.
pub fn trim_feature_rows(rows: &mut Vec<f32>, row_elems: usize, keep: usize) -> usize {
    let held = rows.len() / row_elems;
    if keep == 0 || held <= 2 * keep {
        return 0;
    }
    let drop = held - keep;
    rows.drain(..drop * row_elems);
    drop
}

/// Only the previous window is final. A stop can still undo all but the
/// seed of this commit, so evict old rows before appending the new ones.
fn append_lane_features(
    rows: &mut Vec<f32>,
    committed: &[f32],
    row_elems: usize,
    window: Option<usize>,
) -> usize {
    let dropped = window.map_or(0, |keep| trim_feature_rows(rows, row_elems, keep));
    rows.extend_from_slice(committed);
    dropped
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dflash::DflashCandidateProposal;

    /// The reference `_rejection_sample` with `draft_indices` (z-lab
    /// `dflash/model.py`): a draft `x ~ q` is accepted iff `u * q(x) < p(x)`,
    /// and a rejection draws from `(p - q)+` renormalized, `q` being the
    /// selector's mass on its candidates only. Then the first emitted token is
    /// distributed as `p`, the acceptance rate is `Σ min(p, q)`, and a
    /// rejection never lands where `q >= p`.
    #[test]
    fn selector_sparse_q_rejection_matches_the_reference_law() {
        // Candidates 4 and 5 are outside p's support; token 0 is outside q's.
        let proposal = DflashCandidateProposal {
            tokens: vec![1],
            candidates: vec![1, 2, 4, 5],
            probabilities: Some(vec![0.5, 0.2, 0.2, 0.1]),
            selected_probabilities: None,
            confidence: vec![0.5],
            top_k: 4,
        };
        let q = selector_q(&proposal, 1).unwrap();
        let p = [(0u32, 0.4f32), (1, 0.3), (2, 0.2), (3, 0.1)];
        let (mut target, mut rng) = (SparseDist::default(), SpecRng::new(7));
        let n = 400_000u64;
        let (mut first, mut accepted) = ([0u64; 8], 0u64);
        for _ in 0..n {
            let x = q[0].sample(rng.next_f32());
            let verdict =
                accept_sampled_prefix(&[x], &q, None, 0.0, &mut rng, &mut target, |row, out| {
                    match row {
                        0 => out.set_entries(p),
                        _ => out.set_point_mass(7),
                    }
                    Ok(())
                })
                .unwrap();
            first[verdict.committed[0] as usize] += 1;
            if verdict.accepted == 1 {
                accepted += 1;
                assert_eq!(
                    verdict.committed,
                    vec![x, 7],
                    "full accept takes the bonus row"
                );
            } else {
                // (p - q)+ = {0: 0.4, 3: 0.1}: tokens 1 and 2 have q >= p.
                assert!(matches!(verdict.committed[0], 0 | 3), "{verdict:?}");
            }
        }
        for (token, pt) in p {
            let freq = first[token as usize] as f64 / n as f64;
            assert!(
                (freq - pt as f64).abs() < 0.004,
                "token {token}: {freq} vs {pt}"
            );
        }
        assert_eq!(
            first[4] + first[5],
            0,
            "q-only candidates are never emitted"
        );
        let rate = accepted as f64 / n as f64;
        assert!(
            (rate - 0.5).abs() < 0.004,
            "acceptance {rate} vs Σ min(p, q) = 0.5"
        );
    }

    /// A copy window's candidates are drawn from no distribution; verified
    /// under the point mass δ(candidate) the committed pair keeps the
    /// target's law (`P(t1 = a) = 0.5`, `P(c | a) = 0.3`), whatever the
    /// candidates are.
    #[test]
    fn copy_window_point_mass_keeps_the_target_law() {
        let (a, b, c, d) = (1u32, 2u32, 3u32, 4u32);
        let dist = |e: &[(u32, f32)]| {
            let mut s = SparseDist::default();
            s.set_entries(e.iter().copied());
            s
        };
        let p1 = [(a, 0.5f32), (b, 0.5)];
        let p2 = |x: u32| {
            if x == a {
                [(c, 0.3f32), (d, 0.7)]
            } else {
                [(c, 0.5), (d, 0.5)]
            }
        };
        let drafts = [a, c];
        let q = point_mass_q(&drafts);
        assert_eq!(q.len(), 2);
        let mut rng = SpecRng::new(23);
        let mut target = SparseDist::default();
        let n = 400_000u64;
        let (mut first_a, mut ac, mut ad) = (0u64, 0u64, 0u64);
        for _ in 0..n {
            let verdict =
                accept_sampled_prefix(&drafts, &q, None, 0.0, &mut rng, &mut target, |row, out| {
                    match row {
                        0 => out.set_entries(p1),
                        _ => out.set_entries(p2(drafts[0])),
                    }
                    Ok(())
                })
                .unwrap();
            let t1 = verdict.committed[0];
            let t2 = match verdict.committed.get(1) {
                Some(&t) => t,
                None => dist(&p2(t1)).sample(rng.next_f32()),
            };
            if t1 == a {
                first_a += 1;
                if t2 == c {
                    ac += 1;
                } else if t2 == d {
                    ad += 1;
                }
            }
        }
        let p_a = first_a as f64 / n as f64;
        let p_c_given_a = ac as f64 / (ac + ad) as f64;
        assert!((p_a - 0.5).abs() < 0.005, "P(t1 = a) = {p_a}, target 0.5");
        assert!(
            (p_c_given_a - 0.3).abs() < 0.006,
            "P(c | a) = {p_c_given_a}, target 0.3"
        );
    }

    fn lookup_prompt() -> Vec<u32> {
        let span: Vec<u32> = (100..140).collect();
        let mut p: Vec<u32> = (1000..1010).collect();
        p.extend(&span);
        p.extend(2000..2010);
        p.extend(&span[..8]);
        p
    }

    #[test]
    fn lookup_windows_follow_the_emitted_stream_of_this_request_only() {
        let lane = CopyLane::new_wide((5, 1, 63), 16).unwrap();
        let mut lookup = DflashLookup::new(lane);
        // Before a request begins nothing proposes.
        assert_eq!(lookup.proposal(108, &[108], 16), None);
        lookup.begin(&lookup_prompt());
        // The prompt ends 8 tokens into a 40-token span; the seed 108 extends
        // the matched key, so the copy is the span's next tokens, capped by
        // the window (`b - 1` candidates).
        assert_eq!(
            lookup.proposal(108, &[108], 16),
            Some((109..124).collect::<Vec<u32>>())
        );
        assert_eq!(lookup.proposal(108, &[108], 4), Some(vec![109, 110, 111]));
        // A stream that does not end with the seed runs neural, untouched.
        assert_eq!(lookup.proposal(999, &[108], 16), None);
        assert_eq!(
            lookup.proposal(108, &[108], 3),
            Some(vec![109, 110]),
            "a skipped window leaves no trace"
        );
        // A stream that shrinks stops proposing until the next request.
        assert!(lookup.proposal(110, &[108, 109, 110], 16).is_some());
        assert_eq!(lookup.proposal(108, &[108], 16), None);
        assert_eq!(lookup.proposal(110, &[108, 109, 110], 16), None);
        lookup.begin(&lookup_prompt());
        assert!(lookup.proposal(108, &[108], 16).is_some());
        // A second request's prompt shares no history with the first.
        let other: Vec<u32> = [7000u32, 7001, 7002].into_iter().chain(100..105).collect();
        lookup.begin(&other);
        assert_eq!(lookup.proposal(105, &[105], 16), None);
    }

    /// The copy decision follows the request's own measured acceptance: no
    /// copy window before the source is observed to match, one once neural
    /// windows passed over proposals that kept matching, none after copy
    /// windows that accept nothing, and a new request starts cold again.
    #[test]
    fn the_copy_window_is_taken_only_on_the_requests_own_evidence() {
        let mut lookup = DflashLookup::new(CopyLane::new_wide((5, 1, 63), 8).unwrap());
        let (b, max_emit, ctx) = (8usize, 512usize, 1 << 16);
        let offer: Vec<u32> = (109..116).collect();
        lookup.begin(&lookup_prompt());
        let plan = |l: &DflashLookup| l.plan(offer.len(), b, max_emit, 4000, ctx);
        // Cold: the prior alone is never evidence.
        assert_eq!(plan(&lookup), None);
        // Neural windows (2 accepted of 7) passed over a proposal that matched
        // the whole committed run: the copy source is the better one.
        let committed: Vec<u32> = offer[..3].to_vec();
        lookup.observe_neural(b, 2, &committed, Some(&offer), 4000);
        assert_eq!(plan(&lookup), None, "one window is not enough evidence");
        lookup.observe_neural(b, 2, &committed, Some(&offer), 4000);
        assert_eq!(plan(&lookup), Some(7));
        // A one-candidate proposal cannot beat a full neural window; none
        // offered, none taken.
        assert_eq!(lookup.plan(1, b, max_emit, 4000, ctx), None);
        assert_eq!(lookup.plan(0, b, max_emit, 4000, ctx), None);
        // The window never exceeds the remaining output budget (accepted +
        // bonus) or the context.
        assert!(lookup.plan(3, 4, 4, 4000, ctx).is_none_or(|take| take <= 3));
        assert_eq!(lookup.plan(7, b, 1, 4000, ctx), None);
        assert!(lookup
            .plan(7, b, max_emit, 4000, 4000 + 3)
            .is_none_or(|take| take <= 2));
        // Copy windows that accept nothing close the gate.
        for _ in 0..3 {
            lookup.observe_copy(7, 0, 4000);
        }
        assert_eq!(plan(&lookup), None);
        // A neural window that kept accepting more than the proposal matched
        // keeps it closed: the copy source mismatches at its first candidate.
        let committed: Vec<u32> = vec![500, 501, 502, 503];
        for _ in 0..4 {
            lookup.observe_neural(b, 6, &committed, Some(&offer), 4000);
        }
        assert_eq!(plan(&lookup), None);
        // A new request starts from the prior again.
        lookup.begin(&lookup_prompt());
        assert_eq!(plan(&lookup), None);
        assert_eq!(lookup.lane.stats().windows, 0);
    }

    #[test]
    fn selector_q_keeps_each_rows_candidates() {
        let proposal = DflashCandidateProposal {
            tokens: vec![3, 9],
            candidates: vec![3, 4, 9, 8],
            probabilities: Some(vec![0.75, 0.25, 0.6, 0.4]),
            selected_probabilities: None,
            confidence: vec![0.75, 0.6],
            top_k: 2,
        };
        let q = selector_q(&proposal, 2).unwrap();
        assert_eq!(
            (q[0].prob(3), q[0].prob(4), q[0].prob(9)),
            (0.75, 0.25, 0.0)
        );
        assert_eq!((q[1].prob(9), q[1].prob(8), q[1].prob(3)), (0.6, 0.4, 0.0));
        assert_eq!(
            selector_q(&proposal, 1).unwrap().len(),
            1,
            "a verified prefix"
        );
        assert!(selector_q(&proposal, 3).is_err(), "shape is checked");
    }

    /// The host keeps at most `2 * keep` rows, and after a trim exactly the
    /// last `keep`, in order: the draft's window always survives.
    #[test]
    fn trimmed_feature_rows_keep_the_last_window_in_order() {
        let row = 3;
        let mut rows: Vec<f32> = Vec::new();
        let mut base = 0usize;
        for position in 0..100u32 {
            rows.extend((0..row).map(|i| (position * 10 + i as u32) as f32));
            base += trim_feature_rows(&mut rows, row, 8);
            let held = rows.len() / row;
            assert!(held <= 16, "position {position}: {held} rows");
            assert_eq!(base + held, position as usize + 1);
            // Row r of the buffer is position base + r.
            assert_eq!(rows[0], (base as u32 * 10) as f32);
            assert!(held >= 8.min(position as usize + 1));
        }
        assert_eq!(
            trim_feature_rows(&mut rows, row, 0),
            0,
            "keep 0 never trims"
        );
    }
    #[test]
    fn terminal_trim_preserves_live_draft_resume_after_full_lane_commit() {
        const WINDOW: usize = 2048;
        // Cross the eviction threshold, then repeat with eviction already due.
        for start in [4093, 4097] {
            let mut rows: Vec<_> = (0..start).map(|i| i as f32).collect();
            let block: [f32; 8] = std::array::from_fn(|i| (start + i) as f32);
            let base = append_lane_features(&mut rows, &block, 1, Some(WINDOW));
            // Keep the seed, flush the stop, and resume with one new token.
            rows.truncate(start + 1 - base);
            rows.push((start + 1) as f32);
            let end = start + 2;
            let prompt = vec![1; end + 1];
            assert_eq!(
                draft_resume_base(&prompt[..end], base, Some(WINDOW), &prompt, end),
                Some(base)
            );
            let first = prompt.len() - WINDOW;
            assert_eq!(rows[first - base], first as f32);
        }
    }

    #[test]
    fn lane_parking_requires_a_neutral_aligned_context() {
        assert!(lane_context_is_parkable(false, 4, 0, 20, 20, 20, 20));
        assert!(lane_context_is_parkable(false, 4, 12, 17, 20, 20, 20));
        assert!(!lane_context_is_parkable(true, 4, 12, 17, 20, 20, 20));
        assert!(!lane_context_is_parkable(false, 4, 11, 17, 20, 20, 20));
        assert!(!lane_context_is_parkable(false, 4, 12, 17, 19, 20, 20));
        // A record that keeps a mark below the trimmed rows' base cannot
        // rewind to it (HIPF-868).
        assert!(lane_context_is_parkable(false, 4, 12, 17, 20, 20, 17));
        assert!(!lane_context_is_parkable(false, 4, 12, 17, 20, 20, 16));
        assert!(!lane_context_is_parkable(false, 4, 12, 17, 20, 20, 21));
    }

    /// A session reuse keeps the host rows only when they were committed for
    /// this prompt and hold every row the draft's next forward reads; a
    /// suffix of at least one window needs no host rows. Anything else must
    /// prefill cold: restarting empty at `start` with a shorter suffix is
    /// the draft forward's `base <= ctx - window` assert (HIPF-188).
    #[test]
    fn draft_resume_keeps_this_prompts_rows_or_needs_a_window_suffix() {
        // 20-token prompt, window 4: the first draft forward reads rows 16..20.
        let prompt: Vec<u32> = (0..20).collect();
        let w = Some(4);
        let held = &prompt[..19];
        assert_eq!(draft_resume_base(held, 14, w, &prompt, 18), Some(14));
        assert_eq!(
            draft_resume_base(held, 16, w, &prompt, 19),
            Some(16),
            "live continuation"
        );
        let mut foreign = held.to_vec();
        foreign[3] = 99;
        assert_eq!(
            draft_resume_base(&foreign, 14, w, &prompt, 18),
            None,
            "rows of another prompt"
        );
        assert_eq!(
            draft_resume_base(held, 17, w, &prompt, 18),
            None,
            "rows 17.. miss row 16"
        );
        assert_eq!(
            draft_resume_base(held, 19, w, &prompt, 18),
            None,
            "start below a trimmed base"
        );
        assert_eq!(
            draft_resume_base(&[], 0, w, &prompt, 18),
            None,
            "rows cleared by a reset"
        );
        assert_eq!(
            draft_resume_base(&foreign, 17, w, &prompt, 16),
            Some(16),
            "a window-long suffix restarts empty"
        );
        assert_eq!(draft_resume_base(&foreign, 17, w, &prompt, 0), Some(0));
        // A draft that reads every row keeps rows from 0 or prefills cold.
        assert_eq!(draft_resume_base(held, 0, None, &prompt, 18), Some(0));
        assert_eq!(draft_resume_base(&[], 0, None, &prompt, 18), None);
        assert_eq!(draft_resume_base(&[], 0, None, &prompt, 0), Some(0));
    }

    #[test]
    fn verify_depth_keeps_the_confident_prefix() {
        // Running products 0.9, 0.72, 0.504 | 0.25: three drafts.
        assert_eq!(verify_depth(&[0.9, 0.8, 0.7, 0.5, 1.0]), 3);
        // A product exactly at the threshold is kept.
        assert_eq!(verify_depth(&[1.0, VERIFY_CONFIDENCE, 0.99]), 2);
        // An unconfident first draft is still verified, a later rise never revives the chain.
        assert_eq!(verify_depth(&[0.1, 1.0, 1.0]), 1);
        assert_eq!(verify_depth(&[1.0; 7]), 7);
    }

    /// Sampled target law across the verify-depth cut. Two-row chain: `x1 ~
    /// q1`, `x2 ~ q2(.|x1)` (the selector's predecessor dependence), depth by
    /// [`verify_depth`] on the row confidences, acceptance by
    /// [`accept_sampled_prefix`] against `p1` / `p2(.|t1)`; a window that ends
    /// after one token continues with an exact draw from `p2(.|t1)`. The
    /// emitted pair must follow `p1(t1) p2(t2|t1)`. With the production
    /// confidence (top-candidate mass, [`selector_row_confidence`]) it does;
    /// with the drawn token's own mass the second row is verified more often
    /// when its draw is the likely one, and `P(t2 = c | t1 = a)` rises from 0.3
    /// to 0.42 (`0.6 * 0.5 + 0.4 * 0.3`).
    #[test]
    fn sampled_verify_depth_keeps_the_target_law() {
        use crate::dflash::selector_row_confidence;
        let (a, b, c, d) = (1u32, 2u32, 3u32, 4u32);
        let dist = |e: &[(u32, f32)]| {
            let mut s = SparseDist::default();
            s.set_entries(e.iter().copied());
            s
        };
        let q1 = [(a, 0.9f32), (b, 0.1)];
        let q2 = |x: u32| {
            if x == a {
                [(c, 0.6f32), (d, 0.4)]
            } else {
                [(c, 0.5), (d, 0.5)]
            }
        };
        let p1 = [(a, 0.5f32), (b, 0.5)];
        let p2 = |x: u32| {
            if x == a {
                [(c, 0.3f32), (d, 0.7)]
            } else {
                [(c, 0.5), (d, 0.5)]
            }
        };
        let scores = |q: &[(u32, f32)]| q.iter().map(|&(_, p)| p.ln()).collect::<Vec<f32>>();
        let run = |drawn_mass: bool| {
            let mut rng = SpecRng::new(11);
            let mut target = SparseDist::default();
            let mut pairs = std::collections::HashMap::<(u32, u32), u64>::new();
            let n = 400_000u64;
            for _ in 0..n {
                let x1 = dist(&q1).sample(rng.next_f32());
                let x2 = dist(&q2(x1)).sample(rng.next_f32());
                let confidence = if drawn_mass {
                    vec![dist(&q1).prob(x1), dist(&q2(x1)).prob(x2)]
                } else {
                    vec![
                        selector_row_confidence(&scores(&q1)),
                        selector_row_confidence(&scores(&q2(x1))),
                    ]
                };
                let depth = verify_depth(&confidence);
                let drafts = &[x1, x2][..depth];
                let q: Vec<SparseDist> = [dist(&q1), dist(&q2(x1))][..depth].to_vec();
                let verdict = accept_sampled_prefix(
                    drafts,
                    &q,
                    None,
                    0.0,
                    &mut rng,
                    &mut target,
                    |row, out| {
                        match row {
                            0 => out.set_entries(p1),
                            _ => out.set_entries(p2(drafts[0])),
                        }
                        Ok(())
                    },
                )
                .unwrap();
                let t1 = verdict.committed[0];
                let t2 = match verdict.committed.get(1) {
                    Some(&t) => t,
                    None => dist(&p2(t1)).sample(rng.next_f32()),
                };
                *pairs.entry((t1, t2)).or_default() += 1;
            }
            let freq =
                |t1: u32, t2: u32| pairs.get(&(t1, t2)).copied().unwrap_or(0) as f64 / n as f64;
            freq(a, c) / (freq(a, c) + freq(a, d))
        };
        // P(t1 = a) = 0.5: the conditional is estimated on ~200k pairs.
        let exact = run(false);
        assert!(
            (exact - 0.3).abs() < 0.005,
            "P(c | a) = {exact}, target 0.3"
        );
        let biased = run(true);
        assert!(
            (biased - 0.42).abs() < 0.005,
            "the drawn-mass cut must show its bias: P(c | a) = {biased}"
        );
    }

    fn penalty_cfg(window: usize) -> SamplerConfig {
        SamplerConfig {
            repeat_penalty: 1.1,
            repeat_window: window,
            presence_penalty: 1.5,
            frequency_penalty: 0.25,
            ..SamplerConfig::greedy()
        }
    }

    /// The shared predicate and the generated-only switch: a neutral request
    /// has no history window, a penalized one keeps `repeat_window`, and the
    /// default penalizes the prompt too (existing MTP users are unchanged).
    #[test]
    fn penalty_request_defaults_keep_the_prompt_in_the_history() {
        let neutral = SpecRequestConfig::default();
        assert!(!neutral.penalty_generated_only);
        assert_eq!(neutral.penalty_window(), 0);
        let penalized = SpecRequestConfig {
            presence_penalty: 1.5,
            repeat_window: 64,
            ..SpecRequestConfig::default()
        };
        assert!(penalized.penalties_active());
        assert_eq!(penalized.penalty_window(), 64);
        assert!(!penalized.penalty_generated_only);
        // A window of 0 disables every penalty.
        assert!(!SpecRequestConfig {
            presence_penalty: 1.5,
            ..SpecRequestConfig::default()
        }
        .penalties_active());
    }

    /// Greedy verify of a penalized window: each row's pick is the argmax of
    /// the row `sample_cpu` would penalize against `suffix_W(base ‖
    /// drafts[..r])`, a row whose raw argmax was already emitted flips to the
    /// runner-up, and the accept rule keeps the draft prefix equal to those
    /// picks.
    #[test]
    fn penalized_greedy_verify_flips_emitted_argmax_like_sample_cpu() {
        use crate::sampler::sample_cpu;
        let vocab = 6usize;
        let seed = 2u32;
        let base = [4u32, 4, seed]; // emitted so far, pending seed last
        let raw: [[f32; 6]; 4] = [
            [0.1, 0.2, 3.0, 2.6, 0.0, 0.3], // raw argmax 2, the pending seed
            [0.0, 0.1, 0.2, 3.0, 2.9, 0.1], // raw argmax 3, row 0's draft
            [0.0, 0.0, 0.1, 0.2, 3.0, 2.9], // raw argmax 4, emitted twice
            [0.5, 2.0, 0.1, 0.2, 0.0, 0.3],
        ];
        for window in [2usize, 3, 8, 64] {
            let cfg = penalty_cfg(window);
            let mut logits: Vec<f32> = raw.iter().flatten().copied().collect();
            let drafts = [3u32, 4, 5];
            let mut history = PenaltyHistory::new(window);
            history.set_prompt(&[]);
            history.begin_window(&base);
            penalize_verify_rows(&mut logits, vocab, &drafts, &mut history, &cfg).unwrap();
            assert_eq!(
                history.tokens(),
                &base[base.len().saturating_sub(window)..],
                "drafts rewound to the window's base"
            );
            let mut reference = Vec::new();
            let mut picks = Vec::new();
            for (r, row) in raw.iter().enumerate() {
                let mut hist = base.to_vec();
                hist.extend_from_slice(&drafts[..r.min(drafts.len())]);
                let mut row = row.to_vec();
                picks.push(sample_cpu(&mut row, &hist, &cfg));
                reference.push(row);
            }
            for (r, row) in logits.chunks_exact(vocab).enumerate() {
                assert_eq!(row, &reference[r][..], "window {window} row {r}");
            }
            let verdict = accept_greedy_rows(&drafts, &logits, vocab).unwrap();
            // The expected window is rebuilt from `sample_cpu`'s own picks.
            assert_eq!(
                verdict.committed,
                {
                    let mut kept = Vec::new();
                    for (i, &d) in drafts.iter().enumerate() {
                        if picks[i] == d {
                            kept.push(d);
                        } else {
                            break;
                        }
                    }
                    kept.push(picks[kept.len()]);
                    kept
                },
                "window {window}"
            );
        }
        // With the full history the first row's raw argmax (the seed) is
        // penalized to the runner-up, which then matches a draft of it.
        let cfg = penalty_cfg(64);
        let mut logits: Vec<f32> = raw[..2].iter().flatten().copied().collect();
        let mut history = PenaltyHistory::new(64);
        history.set_prompt(&[]);
        history.begin_window(&base);
        penalize_verify_rows(&mut logits, vocab, &[3], &mut history, &cfg).unwrap();
        let verdict = accept_greedy_rows(&[3], &logits, vocab).unwrap();
        assert_eq!(verdict.accepted, 1, "the runner-up draft is accepted");
        // The raw argmax would have rejected it.
        let raw_flat: Vec<f32> = raw[..2].iter().flatten().copied().collect();
        assert_eq!(
            accept_greedy_rows(&[3], &raw_flat, vocab).unwrap().accepted,
            0
        );
        // A wrong-length buffer is refused.
        assert!(penalize_verify_rows(&mut logits[..5], vocab, &[3], &mut history, &cfg).is_err());
        assert!(accept_greedy_rows(&[3], &raw_flat[..5], vocab).is_err());
    }

    /// Sampled verify under presence + frequency + repeat penalties: the
    /// first two emitted tokens follow `p0(t1) · p1(t2 | t1)` with `p` the
    /// softmax of each row penalized against `emitted ‖ earlier drafts`; row 1
    /// is penalized against the window's earlier accepted draft. Leaving the
    /// drafts out of the history (the bug this guards) visibly breaks it.
    #[test]
    fn sampled_verify_follows_the_penalized_target_law() {
        let vocab = 4usize;
        let seed = 3u32;
        let cfg = SamplerConfig {
            repeat_penalty: 1.2,
            repeat_window: 6,
            presence_penalty: 1.5,
            frequency_penalty: 0.5,
            ..SamplerConfig::greedy()
        };
        let raw0 = [0.4f32, 0.1, 0.0, 1.2];
        let raw1 = |prev: u32| -> [f32; 4] {
            let mut r = [0.2f32, 0.5, 0.3, 0.1];
            r[prev as usize] += 1.5;
            r
        };
        // The target's raw row after `[.., seed, drafts[..r]]`.
        let raw_rows = |drafts: &[u32]| -> Vec<f32> {
            let mut rows = raw0.to_vec();
            for r in 1..=drafts.len() {
                rows.extend_from_slice(&raw1(drafts[r - 1]));
            }
            rows
        };
        let softmax = |row: &[f32]| -> Vec<f64> {
            let max = row.iter().copied().fold(f32::MIN, f32::max) as f64;
            let e: Vec<f64> = row.iter().map(|&v| (v as f64 - max).exp()).collect();
            let z: f64 = e.iter().sum();
            e.iter().map(|v| v / z).collect()
        };
        let penalized = |row: &[f32], history: &[u32]| -> Vec<f32> {
            let mut row = row.to_vec();
            apply_logit_policy_cpu(&mut row, history, &cfg);
            row
        };
        // Exact law of two emitted tokens after the pending seed.
        let p0 = softmax(&penalized(&raw0, &[seed]));
        let expected = |t1: u32, t2: u32| -> f64 {
            p0[t1 as usize] * softmax(&penalized(&raw1(t1), &[seed, t1]))[t2 as usize]
        };
        let dist = |e: &[(u32, f32)]| {
            let mut s = SparseDist::default();
            s.set_entries(e.iter().copied());
            s
        };
        let q1 = [(0u32, 0.4f32), (1, 0.3), (2, 0.2), (3, 0.1)];
        let q2 = |x: u32| -> [(u32, f32); 4] {
            let mut q = [(0u32, 0.25f32); 4];
            for (i, e) in q.iter_mut().enumerate() {
                *e = (i as u32, if i as u32 == (x + 1) % 4 { 0.55 } else { 0.15 });
            }
            q
        };
        let spec = SampleSpec::cpu_ar(1.0, 1.0, None, 0.0);
        let max_deviation = |with_drafts: bool| -> f64 {
            let mut rng = SpecRng::new(23);
            let mut history = PenaltyHistory::new(cfg.repeat_window);
            history.set_prompt(&[]);
            let (mut target, mut scratch) = (SparseDist::default(), Vec::new());
            let mut pairs = std::collections::HashMap::<(u32, u32), u64>::new();
            let n = 300_000u64;
            for _ in 0..n {
                let x1 = dist(&q1).sample(rng.next_f32());
                let x2 = dist(&q2(x1)).sample(rng.next_f32());
                // Depth by the earlier drafts only: a seed-equal first draft
                // is verified alone.
                let depth = if x1 == seed { 1 } else { 2 };
                let drafts = &[x1, x2][..depth];
                let q: Vec<SparseDist> = [dist(&q1), dist(&q2(x1))][..depth].to_vec();
                let mut logits = raw_rows(drafts);
                history.begin_window(&[seed]);
                if with_drafts {
                    penalize_verify_rows(&mut logits, vocab, drafts, &mut history, &cfg).unwrap();
                } else {
                    // The bug: every row sees the base history only.
                    for row in logits.chunks_exact_mut(vocab) {
                        apply_logit_policy_cpu(row, history.row(0), &cfg);
                    }
                }
                let verdict = accept_sampled_prefix(
                    drafts,
                    &q,
                    None,
                    0.0,
                    &mut rng,
                    &mut target,
                    |row, out| {
                        out.build_from_logits(
                            &logits[row * vocab..(row + 1) * vocab],
                            spec,
                            &mut scratch,
                        )
                    },
                )
                .unwrap();
                let t1 = verdict.committed[0];
                let t2 = match verdict.committed.get(1) {
                    Some(&t) => t,
                    None => {
                        // A one-token window continues as an AR step over
                        // `emitted = [seed, t1]`.
                        history.begin_window(&[seed, t1]);
                        let mut row = raw1(t1).to_vec();
                        apply_logit_policy_cpu(&mut row, history.row(0), &cfg);
                        let mut p = SparseDist::default();
                        p.build_from_logits(&row, spec, &mut scratch).unwrap();
                        p.sample(rng.next_f32())
                    }
                };
                *pairs.entry((t1, t2)).or_default() += 1;
            }
            let mut worst = 0.0f64;
            for t1 in 0..vocab as u32 {
                for t2 in 0..vocab as u32 {
                    let freq = pairs.get(&(t1, t2)).copied().unwrap_or(0) as f64 / n as f64;
                    worst = worst.max((freq - expected(t1, t2)).abs());
                }
            }
            worst
        };
        let exact = max_deviation(true);
        assert!(exact < 0.004, "penalized pair law deviates by {exact}");
        let without = max_deviation(false);
        assert!(
            without > 0.01,
            "a base-only history must show its bias, deviation {without}"
        );
    }

    /// The draft-side penalty: with a presence penalty a token already in the
    /// history loses rank in the selector's `q` (and the greedy walk), and row
    /// `r + 1` is penalized against the token row `r` selected; `q` stays a
    /// proper distribution over the row's candidates, the history is left at
    /// its base, and no penalty is the old walk bit for bit.
    #[test]
    fn draft_side_penalty_demotes_history_tokens_in_q() {
        use crate::dflash::{propose_inner_capture, SelectorCodebook, SelectorPenalty};
        let (vocab, rank, k, rows) = (8usize, 2usize, 4usize, 2usize);
        // Zero codebooks: a row's score is its unary, so the walk isolates the penalty.
        let book = || SelectorCodebook {
            vocab,
            rank,
            f16_data: None,
            f32_data: Some(vec![0.0; vocab * rank]),
        };
        let (pred, succ) = (book(), book());
        let proj = vec![0.0f32; rows * rank];
        // Row 0: token 1 is the raw favourite (2.0) over 2 (1.9); row 1: 5 over
        // 2 and 1 (raw 1.0 / 0.97 / 0.96 / 0.5).
        let ids = [1u32, 2, 3, 4, 5, 2, 1, 6];
        let vals = [2.0f32, 1.9, 1.0, 0.5, 1.0, 0.97, 0.96, 0.5];
        // 0.3 lands on token 1 raw (q 0.40) and on token 2 penalized (q 0.13 / 0.53).
        let uniforms = [0.3f32; 2];
        let cfg = SamplerConfig {
            presence_penalty: 1.5,
            repeat_window: 16,
            ..SamplerConfig::greedy()
        };
        let walk = |temp: f32, penalty: Option<&mut SelectorPenalty<'_>>| {
            propose_inner_capture(
                vocab,
                crate::dflash::SelectorScoring::Raw,
                &pred,
                &succ,
                &proj,
                &ids,
                &vals,
                rows,
                k,
                rank,
                0,
                temp,
                (temp > 0.0).then_some(&uniforms[..]),
                None,
                penalty,
            )
            .unwrap()
        };
        let raw_greedy = walk(0.0, None);
        assert_eq!(raw_greedy.tokens, vec![1, 5], "unpenalized walk");
        let mut history = PenaltyHistory::new(16);
        history.set_prompt(&[]);
        history.begin_window(&[7, 1]); // emitted: ... 1 (the pending seed)
        let penalized_greedy = walk(
            0.0,
            Some(&mut SelectorPenalty {
                cfg: &cfg,
                history: &mut history,
            }),
        );
        // Row 0: token 1 is in the history, 2 takes over; row 1 then sees 2
        // too, so 5 stays on top over the penalized 2 and 1.
        assert_eq!(penalized_greedy.tokens, vec![2, 5]);
        assert_eq!(
            history.tokens(),
            &[7, 1],
            "walk leaves the history at its base"
        );
        assert_eq!(raw_greedy.candidates, penalized_greedy.candidates);

        // Sampled q at temperature 1: token 1 ranks above 2 raw, below it penalized.
        let q_of = |p: &crate::dflash::DflashCandidateProposal, row: usize, token: u32| -> f32 {
            let probs = p.probabilities.as_ref().unwrap();
            let at = (0..k)
                .find(|&j| p.candidates[row * k + j] == token)
                .unwrap();
            probs[row * k + at]
        };
        let raw_q = walk(1.0, None);
        let pen_q = walk(
            1.0,
            Some(&mut SelectorPenalty {
                cfg: &cfg,
                history: &mut history,
            }),
        );
        assert!(q_of(&raw_q, 0, 1) > q_of(&raw_q, 0, 2));
        assert!(
            q_of(&pen_q, 0, 1) < q_of(&pen_q, 0, 2),
            "a history token loses rank in q"
        );
        // The selector's q mass of token 1 drops by the penalty's softmax factor.
        assert!(q_of(&pen_q, 0, 1) < 0.5 * q_of(&raw_q, 0, 1));
        for p in [&raw_q, &pen_q] {
            let probs = p.probabilities.as_ref().unwrap();
            for row in probs.chunks_exact(k) {
                assert!((row.iter().sum::<f32>() - 1.0).abs() < 1e-5, "{row:?}");
            }
        }
        // Row 1 follows the token row 0 SELECTED: with uniform 0 that is the
        // penalized walk's first candidate (token 1 raw, token 2 penalized).
        assert_eq!(raw_q.tokens[0], 1);
        assert_eq!(pen_q.tokens[0], 2);
        assert!(q_of(&pen_q, 1, 2) < q_of(&raw_q, 1, 2));
        assert!(q_of(&pen_q, 1, 5) > q_of(&raw_q, 1, 5));
        assert_eq!(history.tokens(), &[7, 1]);

        // Inactive penalties leave the walk untouched.
        let off = SamplerConfig::greedy();
        let same = walk(
            0.0,
            Some(&mut SelectorPenalty {
                cfg: &off,
                history: &mut history,
            }),
        );
        assert_eq!(same.tokens, raw_greedy.tokens);
        assert_eq!(same.confidence, raw_greedy.confidence);
    }

    /// A retired (or one-token) step draws AR's token: for recorded logits
    /// rows, a growing generated-only history and the request's seed, the
    /// stream of `ar_pick_token` (the speculator's pick, its own xorshift32
    /// state seeded as `configure_request` seeds it) is the stream of
    /// `sampler::sample_cpu` over the same rows against the process sampler
    /// state AR resets to the request seed, token for token and state for
    /// state, across greedy and sampled configs, penalties and truncations.
    #[test]
    fn one_token_pick_is_the_ar_sampler_stream() {
        use crate::llama::{sampler_rng_restore, sampler_rng_snapshot};
        use crate::sampler::sample_cpu;
        let vocab = 3000usize;
        let mut s = 0x2545_f491u32;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        // Recorded rows: a few strong candidates, many ties, a negative tail.
        let rows: Vec<Vec<f32>> = (0..48)
            .map(|_| {
                (0..vocab)
                    .map(|i| {
                        let jitter = (next() % 1000) as f32 / 250.0;
                        if i % 97 == 0 {
                            jitter + 5.0
                        } else {
                            jitter - 3.0
                        }
                    })
                    .collect()
            })
            .collect();
        let configs = [
            // (temp, top_p, top_k, min_p, repeat, presence, frequency, window)
            (
                1.0f32,
                0.95f32,
                Some(20u32),
                0.0f32,
                1.0f32,
                1.5f32,
                0.0f32,
                4096usize,
            ),
            (0.7, 0.9, Some(8), 0.05, 1.1, 0.5, 0.25, 32),
            (1.0, 1.0, None, 0.0, 1.0, 0.0, 0.0, 0),
            (1.3, 0.8, Some(0), 0.1, 1.2, 1.0, 0.0, 16),
            (0.0, 1.0, None, 0.0, 1.0, 1.5, 0.0, 4096),
        ];
        for (temp, top_p, top_k, min_p, repeat, presence, frequency, window) in configs {
            let request = SpecRequestConfig {
                temp,
                top_p,
                top_k,
                min_p,
                rng_seed: 0xdead_beef,
                repeat_penalty: repeat,
                repeat_window: window,
                presence_penalty: presence,
                frequency_penalty: frequency,
                ..SpecRequestConfig::default()
            };
            // The speculator's config and seeding (`configure_request`).
            let cfg = SamplerConfig {
                temperature: if temp > 1e-6 { temp } else { 0.0 },
                top_p,
                top_k,
                min_p: (min_p > 0.0).then_some(min_p),
                repeat_penalty: repeat,
                repeat_window: window,
                presence_penalty: presence,
                frequency_penalty: frequency,
                ..SamplerConfig::greedy()
            };
            let mut state = ((request.rng_seed >> 32) as u32 ^ request.rng_seed as u32).max(1);
            // AR: the request seed in the process sampler state.
            sampler_rng_restore(state);
            let (mut gen_ar, mut gen_df) = (vec![7u32], vec![7u32]);
            let mut history = PenaltyHistory::new(request.penalty_window());
            history.set_prompt(&[]);
            for row in &rows {
                let mut ar_row = row.clone();
                let ar = sample_cpu(&mut ar_row, &gen_ar, &cfg);
                gen_ar.push(ar);
                let mut df_row = row.clone();
                history.begin_window(&gen_df);
                let df = ar_pick_token(&mut df_row, history.row(0), &cfg, &mut state);
                gen_df.push(df);
                assert_eq!(df, ar, "config {temp}/{top_p}/{top_k:?}: token");
                assert_eq!(ar_row, df_row, "the penalized row is AR's");
                if temp > 0.0 {
                    assert_eq!(state, sampler_rng_snapshot(), "stream state");
                }
            }
            assert_eq!(gen_ar, gen_df);
        }
    }

    /// Host-side cost of one retired-AR token (Raon-1-mini shapes: vocab
    /// 259840, 51200-float feature row, presence 1.5, 256 generated tokens of
    /// history in a 4096 window, top_k 20 / top_p 0.95), the readbacks
    /// replaced by memcpy from a host source: the per-token allocations the
    /// speculator used to make (a fresh logits Vec, a feature-row Vec copied
    /// into the feature log, a `SparseDist` and its scratch) against the
    /// buffers it keeps now, and each host stage alone. Prints microseconds;
    /// run `cargo test --release -p hipfire-runtime --lib host_ar_path_costs
    /// -- --ignored --nocapture`.
    #[test]
    #[ignore = "timing printout, not an assertion"]
    fn host_ar_path_costs() {
        use std::hint::black_box;
        use std::time::Instant;
        let (vocab, row_elems, n) = (259_840usize, 51_200usize, 600usize);
        let mut state = 0x9e37_79b9u32;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        let src: Vec<f32> = (0..vocab)
            .map(|_| (next() % 20_000) as f32 / 1000.0 - 6.0)
            .collect();
        let feat_src: Vec<f32> = (0..row_elems).map(|i| i as f32).collect();
        let history: Vec<u32> = (0..256).map(|_| next() % 5000).collect();
        let cfg = SamplerConfig {
            presence_penalty: 1.5,
            repeat_window: 4096,
            ..SamplerConfig::greedy()
        };
        let spec = SampleSpec::cpu_ar(1.0, 0.95, Some(20), 0.0);
        let med = |mut v: Vec<f64>| {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };
        let us = |t: Instant| t.elapsed().as_secs_f64() * 1e6;
        let (warm, mut rng) = (20usize, SpecRng::new(7));

        // Before: everything allocated per token.
        let mut log: Vec<f32> = Vec::new();
        let mut old = Vec::new();
        for i in 0..n + warm {
            let t = Instant::now();
            let mut rows = Vec::with_capacity(row_elems);
            rows.resize(row_elems, 0.0f32);
            rows.copy_from_slice(&feat_src);
            let mut logits = vec![0.0f32; vocab];
            logits.copy_from_slice(&src);
            apply_logit_policy_cpu(&mut logits, &history, &cfg);
            let mut p = SparseDist::default();
            p.build_from_logits(&logits, spec, &mut Vec::new()).unwrap();
            let tok = p.sample(rng.next_f32());
            log.clear();
            log.extend_from_slice(&rows);
            black_box((tok, &log));
            if i >= warm {
                old.push(us(t));
            }
        }
        // After: kept buffers, the feature row written straight into the log.
        let mut logits: Vec<f32> = Vec::new();
        let (mut p, mut pool) = (SparseDist::default(), Vec::new());
        let mut new = Vec::new();
        for i in 0..n + warm {
            let t = Instant::now();
            log.clear();
            log.resize(row_elems, 0.0);
            log.copy_from_slice(&feat_src);
            logits.clear();
            logits.resize(vocab, 0.0);
            logits.copy_from_slice(&src);
            apply_logit_policy_cpu(&mut logits, &history, &cfg);
            p.build_from_logits(&logits, spec, &mut pool).unwrap();
            let tok = p.sample(rng.next_f32());
            black_box((tok, &log));
            if i >= warm {
                new.push(us(t));
            }
        }
        // Stages alone, on a kept row.
        let (mut pen, mut dist, mut hist_fill, mut scalar) = (vec![], vec![], vec![], vec![]);
        let mut row = src.clone();
        let mut tokens = Vec::new();
        let mut dst = PenaltyHistory::new(4096);
        dst.set_prompt(&[]);
        for i in 0..n + warm {
            row.copy_from_slice(&src);
            let t = Instant::now();
            apply_logit_policy_cpu(&mut row, &history, &cfg);
            let a = us(t);
            let t = Instant::now();
            p.build_from_logits(&row, spec, &mut pool).unwrap();
            let b = us(t);
            let t = Instant::now();
            dst.begin_window(&history);
            let c = us(t);
            let t = Instant::now();
            black_box(crate::llama::sample_top_k_p(
                &row,
                1.0,
                0.95,
                Some(20),
                None,
            ));
            let d = us(t);
            tokens.push(p.sample(0.5));
            if i >= warm {
                pen.push(a);
                dist.push(b);
                hist_fill.push(c);
                scalar.push(d);
            }
        }
        eprintln!(
            "host AR path per token (us, median of {n}): per-token allocation {:.1} -> kept buffers {:.1}\n  stages: penalty {:.1}  SparseDist build {:.1}  (llama::sample_top_k_p {:.1})  history refill {:.1}",
            med(old),
            med(new),
            med(pen),
            med(dist),
            med(scalar),
            med(hist_fill)
        );
    }

    #[test]
    fn can_project_capture_on_device_guards_lookup_gap_graph_and_sampling() {
        assert!(can_project_capture_on_device(
            false, false, true, false, 64, 64, true
        ));
        // Legacy target_hidden_proj capacity exceeded on final speculative window must fall back.
        assert!(!can_project_capture_on_device(
            false, false, true, false, 64, 64, false
        ));
        // Projection gap (e.g. lookup copy window before first draft forward) must fall back.
        assert!(!can_project_capture_on_device(
            false, false, true, false, 0, 64, true
        ));
        assert!(!can_project_capture_on_device(
            false, false, true, false, 60, 64, true
        ));
        // Sampled, penalized, kill-switch off, or draft graph enabled all fall back.
        assert!(!can_project_capture_on_device(
            true, false, true, false, 64, 64, true
        ));
        assert!(!can_project_capture_on_device(
            false, true, true, false, 64, 64, true
        ));
        assert!(!can_project_capture_on_device(
            false, false, false, false, 64, 64, true
        ));
        assert!(!can_project_capture_on_device(
            false, false, true, true, 64, 64, true
        ));
    }

    #[test]
    fn accepted_eos_is_output_not_a_second_input() {
        let block = [3, 9, 6];
        for (eos, picks, expected_committed, expected_inputs) in [
            (9, [9, 6, 8], &[9][..], &[3][..]),
            (7, [9, 7, 8], &[9, 7][..], &[3, 9][..]),
            (7, [9, 6, 8], &[9, 6, 8][..], &[3, 9, 6][..]),
        ] {
            let accept = accept_greedy_prefix(&block[1..], &picks, Some(eos));
            assert_eq!(accept.committed.as_slice(), expected_committed);
            assert_eq!(
                lane_committed_inputs(&block, &accept.committed).unwrap(),
                expected_inputs
            );
        }
        assert!(lane_committed_inputs(&[], &[1]).is_err());
        assert!(lane_committed_inputs(&[1, 2], &[]).is_err());
        assert!(lane_committed_inputs(&[1], &[1, 2]).is_err());
    }

    #[test]
    fn accepted_eos_commits_only_the_seed_to_target_and_drafter() {
        let block = [3, 9, 6];
        let mut target_end = 15;
        let (accept, inputs) =
            commit_verified(&block, &[9, 6, 8], 9, &[30.0, 90.0, 60.0], 1, |count| {
                target_end += count + 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(accept.committed, [9]);
        assert_eq!(target_end, 16);

        let (mut rows, mut base, mut tokens) = (Vec::new(), 15, Vec::new());
        commit_lane_context(&mut rows, &mut base, &mut tokens, &[30.0], inputs, 1, None).unwrap();
        assert_eq!(tokens, [3]);
        assert_eq!(base + rows.len(), 16);
    }

    #[test]
    fn dflash2_windows_require_neutral_greedy_requests_and_compatible_scratch() {
        let neutral = SpecRequestConfig::default();
        assert!(dflash2_lane_takes(false, &neutral));
        assert!(!dflash2_lane_takes(true, &neutral));
        let mut sampled = neutral;
        sampled.temp = 0.1;
        assert!(!dflash2_lane_takes(false, &sampled));
        let mut penalized = neutral;
        penalized.repeat_window = 8;
        penalized.presence_penalty = 0.1;
        assert!(!dflash2_lane_takes(false, &penalized));

        assert!(dflash2_lane_dimensions_match(4, 8, 4, 8));
        assert!(!dflash2_lane_dimensions_match(4, 8, 8, 8));
        assert!(!dflash2_lane_dimensions_match(4, 8, 4, 16));
    }

    #[test]
    fn dflash2_lane_draft_truncates_rows_and_tokens_to_the_store_position() {
        let (base, row_elems) = (4, 2);
        let mut rows: Vec<_> = (0..12).map(|value| value as f32).collect();
        let mut tokens: Vec<_> = (0..10).collect();
        assert_eq!(
            truncate_lane_context(&mut rows, &mut tokens, base, row_elems, 7),
            Some(true)
        );
        assert_eq!(rows.len(), 6);
        assert_eq!(tokens.len(), 7);
        assert_eq!(
            truncate_lane_context(&mut rows, &mut tokens, base, row_elems, 7),
            Some(false)
        );
        assert_eq!(
            truncate_lane_context(&mut rows, &mut tokens, base, row_elems, 3),
            None
        );
    }
}
