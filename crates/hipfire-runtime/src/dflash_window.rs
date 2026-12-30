// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! The shared DFlash window policy for a family whose drafter and capture
//! stay in its arch crate.
//!
//! [`DflashWindowPolicy`] sequences one window over a family's typed window
//! operations ([`DflashWindowSteps`]): the draft forward, the verify with
//! capture, the commit of the kept capture rows and the rewind. It owns:
//!
//! - the window sequence: draft `[seed, MASK…]`, verify `[seed, drafts]`,
//!   accept, commit the kept rows and rewind past them;
//! - the accept rule ([`WindowPick`]): the greedy prefix, `ChainSampled`
//!   ([`naive_sample_chain`]) seeded with the request seed, or the family's
//!   own sampled accept (Qwen3.5 `q`-rejection);
//! - the verify width and emit cap ([`EmitCap`]): verify the whole block and
//!   keep the emitted rows, or verify only `min(adaptive block, max_emit)`
//!   rows with the trailing-τ block controller ([`DflashAdaptiveBlock`]).
//!
//! The floor stays with the speculator. [`DflashWindow`] is the
//! [`Speculator`] of a family that has nothing else
//! ([`DflashWindowOps`]: prefill with capture, capture-aware AR step); it
//! adds the producer floor ([`FloorControl::Producer`]): the request-local
//! profit guard ([`DflashProfitGuard`]) observes each full window at the
//! next step, asks for its AR probe and retires the request to AR steps; a
//! window that would cross the cache decodes one greedy AR step instead.
//! Muse Glimmer's arch-23 drafter is on it. Qwen3.5's `DflashSpeculator`
//! keeps its driver floor ([`FloorControl::Driver`]) and its prompt-end,
//! checkpoint and lane surface, and runs its windows on the policy.

use crate::dflash_adaptive_block::DflashAdaptiveBlock;
use crate::spec::{
    accept_greedy_prefix, FloorControl, PrefillOutcome, SpecGrammar, SpecRequestConfig, SpecStep,
    SpecTarget, Speculator,
};
use crate::spec_sampling::naive_sample_chain;
use rdna_compute::Gpu;
use std::marker::PhantomData;
use std::time::Instant;

/// The pick of a capture-aware AR step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArPick {
    pub temp: f32,
    pub top_p: f32,
    pub top_k: Option<u32>,
}

impl ArPick {
    /// The target's argmax.
    pub const GREEDY: Self = Self {
        temp: 0.0,
        top_p: 1.0,
        top_k: None,
    };
}

/// The device of a [`DflashWindow`]: the GPU, or a host fake in the policy
/// tests (a `Gpu` needs a HIP device).
pub trait DflashDevice {
    /// Wait for the device's queued work.
    fn synchronize(&mut self) -> Result<(), String>;
}

impl DflashDevice for Gpu {
    fn synchronize(&mut self) -> Result<(), String> {
        self.hip.device_synchronize().map_err(|e| format!("{e:?}"))
    }
}

/// The window operations of a DFlash family, which [`DflashWindowPolicy`]
/// sequences. Each operation reaches its own model through `target` (a
/// downcast).
pub trait DflashWindowSteps<G = Gpu> {
    /// Draft after `seed` at `position` over the captured target rows: the
    /// verify block's tokens after the seed. `block` is the planned verify
    /// width; the drafter writes `block - 1` tokens unless the family
    /// changes the width itself (a lookup splice).
    fn draft(
        &mut self,
        gpu: &mut G,
        target: &mut dyn SpecTarget,
        seed: u32,
        position: usize,
        block: usize,
    ) -> Result<Vec<u32>, String>;

    /// Verify `block` at `position` with the drafter's capture: the target's
    /// pick of each row, and with `logits` its row-major logits
    /// (`block.len() × vocab`).
    fn verify(
        &mut self,
        gpu: &mut G,
        target: &mut dyn SpecTarget,
        block: &[u32],
        position: usize,
        logits: Option<&mut Vec<f32>>,
    ) -> Result<Vec<u32>, String>;

    /// Commit the first `keep` capture rows of the last verify.
    fn commit_capture(
        &mut self,
        gpu: &mut G,
        target: &mut dyn SpecTarget,
        keep: usize,
    ) -> Result<(), String>;

    /// Rewind the target and its capture to `position` rows.
    fn rewind(&mut self, target: &mut dyn SpecTarget, position: usize) -> Result<(), String>;

    /// The family's own accept of a sampled window ([`WindowPick::Family`])
    /// over the state its draft and verify staged: the accepted drafts (at
    /// most `max_accept`) and the bonus.
    fn accept_sampled(
        &mut self,
        _gpu: &mut G,
        _target: &mut dyn SpecTarget,
        _block: &[u32],
        _max_accept: usize,
    ) -> Result<(usize, u32), String> {
        Err("dflash-window: this family has no own sampled accept".into())
    }

    /// The accepted count of the last window measures the drafter, so the
    /// adaptive block learns from it. A family returns false for a window
    /// whose rows came from elsewhere (a lookup copy).
    fn feeds_adaptive_block(&self) -> bool {
        true
    }
}

/// The operations of a family whose whole speculator is [`DflashWindow`]:
/// its window steps, the prefill with capture and the capture-aware AR step.
pub trait DflashWindowOps<G = Gpu>: DflashWindowSteps<G> {
    /// Prefill `tokens` at `start` with the drafter's capture: continue the
    /// live state at `start` on a `cache_hit`, else start cold. Returns the
    /// last row's logits. On an error the operation undoes its own staging.
    fn prefill(
        &mut self,
        gpu: &mut G,
        target: &mut dyn SpecTarget,
        tokens: &[u32],
        start: usize,
        cache_hit: bool,
    ) -> Result<Vec<f32>, String>;

    /// The target's committed rows and its cache rows (`max_seq`).
    fn cache_rows(&mut self, target: &mut dyn SpecTarget) -> Result<(usize, usize), String>;

    /// Decode `token` at the cursor with the drafter's capture; the target's
    /// next token under `pick`.
    fn ar_step(
        &mut self,
        gpu: &mut G,
        target: &mut dyn SpecTarget,
        token: u32,
        pick: ArPick,
    ) -> Result<u32, String>;

    /// Drop the staged capture of a failed step.
    fn abort_step(&mut self, target: &mut dyn SpecTarget);

    /// The request's sampling (for the family's AR sampler state).
    fn configure_request(&mut self, _cfg: &SpecRequestConfig) {}
}

/// How a window picks its accepted drafts and its bonus.
pub enum WindowPick<'a> {
    /// The greedy prefix of the target's picks.
    Greedy,
    /// `ChainSampled` over the verify's row logits ([`naive_sample_chain`]).
    Chain {
        cfg: &'a SpecRequestConfig,
        rng: &'a mut u64,
    },
    /// The family's own sampled accept ([`DflashWindowSteps::accept_sampled`]).
    Family,
}

/// The verify width and the emit cap of a family's windows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmitCap {
    /// Verify the whole block (the drafter's width is fixed) and keep only
    /// the rows of what the window emits. The drafts are the proposed rows.
    WholeBlock,
    /// Verify `min(adaptive block, max_emit)` rows (at least 2) and accept at
    /// most `max_emit - 1` drafts. Every verify row, the seed included, is a
    /// proposed row: the Qwen3.5 driver floor prices those rows.
    Verify,
}

/// The greedy prefix of `picks` over `drafts`, at most `max_accept` drafts,
/// and the target's pick after it (the bonus).
pub fn accept_greedy_capped(drafts: &[u32], picks: &[u32], max_accept: usize) -> (usize, u32) {
    let a = accept_greedy_prefix(drafts, picks, None)
        .accepted
        .min(max_accept);
    (a, picks[a.min(picks.len() - 1)])
}

/// The window sequence of one load (see the module docs).
pub struct DflashWindowPolicy {
    block: usize,
    cap: EmitCap,
    adaptive: DflashAdaptiveBlock,
}

impl DflashWindowPolicy {
    /// Windows of at most `block` rows under `cap`; `adaptive`: the
    /// trailing-τ controller shrinks the [`EmitCap::Verify`] width.
    pub fn new(block: usize, cap: EmitCap, adaptive: bool) -> Self {
        Self {
            block,
            cap,
            adaptive: DflashAdaptiveBlock::new(block, adaptive),
        }
    }

    pub fn adaptive(&self) -> &DflashAdaptiveBlock {
        &self.adaptive
    }

    pub fn adaptive_mut(&mut self) -> &mut DflashAdaptiveBlock {
        &mut self.adaptive
    }

    /// The verify width of a window at `cur_pos` with `max_emit` tokens left,
    /// and its most accepted drafts.
    fn plan(&self, cur_pos: usize, max_emit: usize) -> (usize, usize) {
        match self.cap {
            EmitCap::WholeBlock => (self.block, usize::MAX),
            EmitCap::Verify => {
                let adaptive = self
                    .adaptive
                    .effective_at(cur_pos)
                    .max(2)
                    .min(self.block.max(2));
                (adaptive.min(max_emit.max(2)), max_emit.saturating_sub(1))
            }
        }
    }

    /// One speculative window on `seed` at `cur_pos`, at most `max_emit`
    /// tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn window<G, S: DflashWindowSteps<G> + ?Sized>(
        &mut self,
        steps: &mut S,
        gpu: &mut G,
        target: &mut dyn SpecTarget,
        cur_pos: usize,
        seed: u32,
        max_emit: usize,
        pick: WindowPick<'_>,
    ) -> Result<SpecStep, String> {
        let (width, max_accept) = self.plan(cur_pos, max_emit);
        let drafts = steps.draft(gpu, target, seed, cur_pos, width)?;
        let mut verify_block = Vec::with_capacity(drafts.len() + 1);
        verify_block.push(seed);
        verify_block.extend_from_slice(&drafts);
        let (accept, bonus) = match pick {
            WindowPick::Greedy => {
                let picks = steps.verify(gpu, target, &verify_block, cur_pos, None)?;
                accept_greedy_capped(&drafts, &picks, max_accept)
            }
            WindowPick::Chain { cfg, rng } => {
                let mut logits = Vec::new();
                steps.verify(gpu, target, &verify_block, cur_pos, Some(&mut logits))?;
                naive_sample_chain(
                    &logits,
                    &drafts,
                    logits.len() / verify_block.len(),
                    cfg.temp,
                    cfg.top_p,
                    cfg.top_k_cut(),
                    rng,
                )
            }
            WindowPick::Family => {
                steps.verify(gpu, target, &verify_block, cur_pos, None)?;
                steps.accept_sampled(gpu, target, &verify_block, max_accept)?
            }
        };
        let mut emit: Vec<u32> = drafts[..accept].to_vec();
        emit.push(bonus);
        emit.truncate(max_emit);
        let keep = emit.len();
        steps.commit_capture(gpu, target, keep)?;
        steps.rewind(target, cur_pos + keep)?;
        if steps.feeds_adaptive_block() {
            self.observe_adaptive(accept, cur_pos);
        }
        let proposed = match self.cap {
            EmitCap::WholeBlock => drafts.len(),
            EmitCap::Verify => verify_block.len(),
        };
        let next_seed = *emit.last().expect("a window emits its bonus");
        Ok(SpecStep::new(emit, next_seed, proposed, accept))
    }

    /// Feed a window's accepted drafts into the trailing-τ controller for the
    /// next window's width, and log a width change.
    fn observe_adaptive(&mut self, accepted: usize, position: usize) {
        let prev = self.adaptive.effective();
        let next = self.adaptive.observe(accepted);
        if next != prev {
            // Log with the gate state: below ADAPTIVE_CTX_GATE the internal
            // width follows τ̂ while effective_at() keeps returning the full
            // block, so a serve.log reader must not mistake a logged
            // "shrink" for an applied proposal width (this run's verify
            // width is the `applied` column).
            let applied = self.adaptive.effective_at(position);
            eprintln!(
                "[dflash] adaptive_b {}: internal {} -> {} (tau_hat {:.2} over last 8, full {}; applied {}, ctx {position}){}",
                if next < prev { "shrink" } else { "recover" },
                prev,
                next,
                self.adaptive.tau_hat().unwrap_or(0.0),
                self.adaptive.full(),
                applied,
                if applied != next {
                    " — gated below 2k ctx: internal follow only, verify holds full"
                } else {
                    ""
                },
            );
        }
    }
}

/// The DFlash window speculator of one load (see the module docs).
pub struct DflashWindow<F: DflashWindowOps<G>, G = Gpu> {
    ops: F,
    policy: DflashWindowPolicy,
    ctx_capacity: usize,
    /// The profit guard runs for this load's requests.
    guard_on: bool,
    cfg: SpecRequestConfig,
    /// The `ChainSampled` accept's RNG, seeded with the request seed.
    chain_rng: u64,
    guard: DflashProfitGuard,
    /// The last full window, not yet observed: its synchronized cost and kept
    /// rows. The guard observes it at the next step, so only when the request
    /// continues (a stop ends the request before it observes).
    unobserved: Option<(u128, usize)>,
    /// Verified windows and their accepted drafts (`cycles` and `tau`); AR
    /// steps (probe, retired, past the cache) are not windows.
    windows: usize,
    accepted: usize,
    device: PhantomData<fn(&mut G)>,
}

impl<F: DflashWindowOps<G>, G: DflashDevice> DflashWindow<F, G> {
    /// The speculator of a load whose drafter writes `block`-row windows over
    /// a target of `ctx_capacity` rows; `guard_on`: the profit guard runs.
    pub fn new(ops: F, block: usize, ctx_capacity: usize, guard_on: bool) -> Self {
        Self {
            ops,
            policy: DflashWindowPolicy::new(block, EmitCap::WholeBlock, false),
            ctx_capacity,
            guard_on,
            cfg: SpecRequestConfig::default(),
            chain_rng: 0,
            guard: DflashProfitGuard::new(false),
            unobserved: None,
            windows: 0,
            accepted: 0,
            device: PhantomData,
        }
    }

    fn greedy(&self) -> bool {
        self.cfg.temp <= 0.01
    }

    /// One capture-aware AR step on `token`: greedy when asked or in greedy
    /// mode, else the request's sampling.
    fn ar_step(
        &mut self,
        gpu: &mut G,
        target: &mut dyn SpecTarget,
        token: u32,
        greedy: bool,
    ) -> Result<u32, String> {
        let pick = if greedy || self.greedy() {
            ArPick::GREEDY
        } else {
            ArPick {
                temp: self.cfg.temp,
                top_p: self.cfg.top_p,
                top_k: self.cfg.top_k.filter(|&k| k > 0),
            }
        };
        self.ops.ar_step(gpu, target, token, pick)
    }

    /// One speculative window on `seed` at `cur_pos`, at most `max_emit`
    /// tokens, timed for the guard when it is eligible.
    fn window(
        &mut self,
        gpu: &mut G,
        target: &mut dyn SpecTarget,
        cur_pos: usize,
        seed: u32,
        max_emit: usize,
    ) -> Result<SpecStep, String> {
        let t0 = Instant::now();
        let pick = if self.greedy() {
            WindowPick::Greedy
        } else {
            WindowPick::Chain {
                cfg: &self.cfg,
                rng: &mut self.chain_rng,
            }
        };
        let step = self
            .policy
            .window(&mut self.ops, gpu, target, cur_pos, seed, max_emit, pick)?;
        // An eligible window emitted fewer than `max_emit` tokens, so the emit
        // cap kept every accepted draft and the bonus.
        let (rows, max_seq) = self.ops.cache_rows(target)?;
        let eligible = step.emit.len() < max_emit && rows < max_seq;
        let timed = eligible && self.guard.enabled() && !self.guard.is_retired();
        if timed {
            gpu.synchronize()
                .map_err(|e| format!("dflash profit guard sync: {e}"))?;
        }
        self.windowed(
            step.accepted,
            timed.then(|| (t0.elapsed().as_nanos(), step.emit.len())),
        );
        Ok(step)
    }

    /// A verified window kept `accept` drafts; `timed`: its synchronized
    /// cost and kept rows, for the guard to observe at the next step.
    /// `accepted` is the whole window's, as the legacy tau counts it.
    fn windowed(&mut self, accept: usize, timed: Option<(u128, usize)>) {
        self.windows += 1;
        self.accepted += accept;
        self.unobserved = timed;
    }

    /// What the step on `position` runs: the guard observes the last full
    /// window now that the request continues, and may ask for its probe; a
    /// window that would cross the cache, or a retired guard, decodes one AR
    /// step.
    fn next_step(&mut self, position: usize, max_seq: usize) -> NextStep {
        if let Some((spec_ns, keep)) = self.unobserved.take() {
            if self.guard.observe_full_window(spec_ns, keep) != DflashProfitProbeKind::None {
                return NextStep::Probe;
            }
        }
        let past_cap = position + self.policy.block > max_seq;
        if past_cap || self.guard.is_retired() {
            NextStep::Ar { greedy: past_cap }
        } else {
            NextStep::Window
        }
    }

    /// The request's sampling, its seeded RNGs, a fresh profit guard and
    /// window count.
    fn configure(&mut self, cfg: SpecRequestConfig) {
        self.cfg = cfg;
        self.chain_rng = cfg.rng_seed;
        self.ops.configure_request(&cfg);
        self.guard = DflashProfitGuard::new(self.guard_on);
        self.unobserved = None;
        self.windows = 0;
        self.accepted = 0;
    }

    /// The request ended: its last window is never observed.
    fn end_request(&mut self) {
        self.unobserved = None;
    }

    /// [`Speculator::step`] on any [`DflashDevice`].
    fn run_step(
        &mut self,
        gpu: &mut G,
        target: &mut dyn SpecTarget,
        position: usize,
        seed: u32,
        max_emit: usize,
    ) -> Result<SpecStep, String> {
        let max_seq = self.at(target, position, "window")?;
        let result = match self.next_step(position, max_seq) {
            NextStep::Probe => {
                let t_probe = Instant::now();
                self.ar_step(gpu, target, seed, true).and_then(|next| {
                    gpu.synchronize()
                        .map_err(|e| format!("dflash profit probe sync: {e}"))?;
                    self.guard.observe_probe(t_probe.elapsed().as_nanos());
                    Ok(SpecStep::new([next], next, 0, 0))
                })
            }
            NextStep::Ar { greedy } => self
                .ar_step(gpu, target, seed, greedy)
                .map(|next| SpecStep::new([next], next, 0, 0)),
            NextStep::Window => self.window(gpu, target, position, seed, max_emit),
        };
        if result.is_err() {
            self.ops.abort_step(target);
        }
        result
    }

    /// The target is at `position` rows.
    fn at(
        &mut self,
        target: &mut dyn SpecTarget,
        position: usize,
        what: &str,
    ) -> Result<usize, String> {
        let (rows, max_seq) = self.ops.cache_rows(target)?;
        if rows != position {
            return Err(format!(
                "dflash-window: {what} at {position}, target at {rows}"
            ));
        }
        Ok(max_seq)
    }
}

/// The work of one [`DflashWindow`] step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NextStep {
    /// The guard's probe: the last window's bonus once (greedy); the step
    /// emits the target's next pick.
    Probe,
    /// One capture-aware AR step (greedy past the cache, else the request's mode).
    Ar {
        greedy: bool,
    },
    Window,
}

/// The first index of the largest logit.
fn host_argmax(logits: &[f32]) -> u32 {
    let mut best = (0u32, f32::NEG_INFINITY);
    for (i, &v) in logits.iter().enumerate() {
        if v > best.1 {
            best = (i as u32, v);
        }
    }
    best.0
}

impl<F: DflashWindowOps + 'static> Speculator for DflashWindow<F> {
    fn name(&self) -> &'static str {
        "dflash"
    }

    /// Prefill with the drafter's capture and pick the first token greedily
    /// (both modes).
    fn prefill(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        _prompt_tokens: &[u32],
        prefill_tokens: &[u32],
        prefill_start: usize,
        cache_hit: bool,
        _resume_from: Option<usize>,
        _abort: &dyn Fn() -> bool,
    ) -> Result<PrefillOutcome, String> {
        let logits = self
            .ops
            .prefill(gpu, target, prefill_tokens, prefill_start, cache_hit)?;
        Ok(PrefillOutcome::Ready {
            first_token: host_argmax(&logits),
        })
    }

    fn step(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        position: usize,
        seed: u32,
        _emitted: &[u32],
        _grammar: Option<&mut dyn SpecGrammar>,
        _temp: f32,
        max_emit: usize,
    ) -> Result<SpecStep, String> {
        self.run_step(gpu, target, position, seed, max_emit)
    }

    /// Forced tokens and the terminal flush run through the capture-aware
    /// AR step, so the drafter's history keeps one row per position.
    fn on_forced_advance(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        tokens: &[u32],
        start_pos: usize,
        _abort: &dyn Fn() -> bool,
    ) -> Result<bool, String> {
        self.end_request();
        self.at(target, start_pos, "advance")?;
        for &token in tokens {
            self.ar_step(gpu, target, token, true)?;
        }
        Ok(true)
    }

    fn floor_control(&mut self) -> FloorControl<'_> {
        FloorControl::Producer
    }

    /// Keep the consumed prefix of the last window: its rows (seed and every
    /// consumed token but the last) are already written.
    fn repair_terminal_prefix(
        &mut self,
        _gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        window_start: usize,
        _window_seed: u32,
        consumed: &[u32],
    ) -> Result<bool, String> {
        self.end_request();
        self.ops.rewind(target, window_start + consumed.len())?;
        Ok(true)
    }

    /// The drafter's history lives on the target; the target's reset clears it.
    fn reset(&mut self, _gpu: &mut Gpu) -> Result<(), String> {
        Ok(())
    }

    fn block_size(&self) -> usize {
        self.policy.block
    }

    fn ctx_capacity(&self) -> usize {
        self.ctx_capacity
    }

    /// The drafter's weights and scratch belong to the target.
    fn free(self: Box<Self>, _gpu: &mut Gpu) {}

    fn requires_greedy(&self) -> bool {
        false
    }

    fn supports_temp_verify(&self) -> bool {
        true
    }

    fn supports_chain_nucleus_verify(&self) -> bool {
        true
    }

    fn configure_request(&mut self, cfg: SpecRequestConfig) {
        self.configure(cfg);
    }

    /// `cycles` and `tau` (with the free bonus token) over the verified
    /// windows, and the guard's fields.
    fn done_fields(&self) -> Option<serde_json::Value> {
        let mut fields = self.guard.done_fields();
        if self.windows > 0 {
            let tau = (self.accepted + self.windows) as f64 / self.windows as f64;
            fields["dflash"] = true.into();
            fields["cycles"] = self.windows.into();
            fields["tau"] = ((tau * 1000.0).round() / 1000.0).into();
        }
        Some(fields)
    }
}

/// Request-local profitability controller of DFlash speculative decode.
///
/// Pure integer state machine: no GPU, no allocation, no float in the decision path.
/// Caller feeds only eligible full windows (invalid/terminal/truncated already filtered).
/// First eligible window is an untimed warmup AR B=1; every subsequent disjoint group of
/// four eligible windows requests one measured B=1 probe. Retirement is sticky for this
/// object; the next request constructs a fresh controller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DflashProfitProbeKind {
    None,
    /// Untimed useful B=1 after the first eligible window; excluded from evaluation.
    Warmup,
    /// Timed B=1 after four measured eligible windows.
    Measured,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DflashProfitGuardStatus {
    Disabled,
    Warming,
    Monitoring,
    Retired,
}

/// Frozen policy constants (not knobs).
pub const DFLASH_PROFIT_WARMUP_WINDOWS: u32 = 1;
pub const DFLASH_PROFIT_WINDOWS_PER_EVAL: u32 = 4;
pub const DFLASH_PROFIT_BAD_NUM: u128 = 105; // ratio >= 1.05
pub const DFLASH_PROFIT_GOOD_NUM: u128 = 98; // ratio <= 0.98
pub const DFLASH_PROFIT_RATIO_DEN: u128 = 100;
pub const DFLASH_PROFIT_BAD_TO_RETIRE: u32 = 2;

#[derive(Debug, Clone)]
pub struct DflashProfitGuard {
    pub enabled: bool,
    pub retired: bool,
    pub warmup_done: bool,
    /// Eligible full windows observed (warmup + measured), excluding ignored zeros.
    pub eligible_windows: u32,
    /// Windows accumulated in the current post-warmup evaluation group (0..4).
    pub group_windows: u32,
    pub sum_spec_ns: u128,
    pub sum_productive: u128,
    pub pending_probe: DflashProfitProbeKind,
    /// Completed measured evaluations.
    pub evaluations: u32,
    pub bad_evaluations: u32,
    /// Last measured evaluation inputs (telemetry only).
    pub last_spec_ns: u128,
    pub last_productive: u128,
    pub last_ar_probe_ns: u128,
    /// Last ratio as milli-units S*1000/(A*P) when defined; else 0. Telemetry only.
    pub last_ratio_milli: u128,
    /// Evaluation index (1-based) at which retirement latched; 0 if not retired.
    pub retire_evaluation: u32,
    /// `eligible_windows` snapshot at retirement; 0 if not retired.
    pub retire_cycle: u32,
}

impl DflashProfitGuard {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            retired: false,
            warmup_done: false,
            eligible_windows: 0,
            group_windows: 0,
            sum_spec_ns: 0,
            sum_productive: 0,
            pending_probe: DflashProfitProbeKind::None,
            evaluations: 0,
            bad_evaluations: 0,
            last_spec_ns: 0,
            last_productive: 0,
            last_ar_probe_ns: 0,
            last_ratio_milli: 0,
            retire_evaluation: 0,
            retire_cycle: 0,
        }
    }

    pub fn status(&self) -> DflashProfitGuardStatus {
        if !self.enabled {
            DflashProfitGuardStatus::Disabled
        } else if self.retired {
            DflashProfitGuardStatus::Retired
        } else if !self.warmup_done {
            DflashProfitGuardStatus::Warming
        } else {
            DflashProfitGuardStatus::Monitoring
        }
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    pub fn is_retired(&self) -> bool {
        self.retired
    }

    pub fn evaluations(&self) -> u32 {
        self.evaluations
    }

    pub fn bad_evaluations(&self) -> u32 {
        self.bad_evaluations
    }

    pub fn eligible_windows(&self) -> u32 {
        self.eligible_windows
    }

    pub fn pending_probe(&self) -> DflashProfitProbeKind {
        self.pending_probe
    }

    pub fn last_spec_ns(&self) -> u128 {
        self.last_spec_ns
    }

    pub fn last_productive(&self) -> u128 {
        self.last_productive
    }

    pub fn last_ar_probe_ns(&self) -> u128 {
        self.last_ar_probe_ns
    }

    pub fn last_ratio_milli(&self) -> u128 {
        self.last_ratio_milli
    }

    pub fn retire_evaluation(&self) -> u32 {
        self.retire_evaluation
    }

    pub fn retire_cycle(&self) -> u32 {
        self.retire_cycle
    }

    /// The guard's fields of a speculative request's done event.
    pub fn done_fields(&self) -> serde_json::Value {
        let label = if !self.enabled {
            "disabled"
        } else if self.retired {
            "retired"
        } else if self.evaluations > 0 {
            "continue"
        } else if self.warmup_done {
            "monitoring"
        } else {
            "warming"
        };
        let mut v = serde_json::json!({
            "dflash_profit_guard": label,
            "dflash_retired": self.retired,
            "dflash_guard_evaluations": self.evaluations,
        });
        if self.evaluations > 0 {
            let ratio = self.last_ratio_milli as f64 / 1000.0;
            v["dflash_profit_ratio"] = ((ratio * 1000.0).round() / 1000.0).into();
            let ms = self.last_ar_probe_ns as f64 / 1_000_000.0;
            v["dflash_ar_b1_ms"] = ((ms * 1000.0).round() / 1000.0).into();
        }
        if self.retired {
            v["dflash_retire_cycle"] = self.retire_cycle.into();
        }
        v
    }

    /// Observe one eligible full speculative window.
    ///
    /// `spec_ns` is the synchronized draft+verify(+commit tail) cost; `productive_rows`
    /// is keep_rows (== accepted+1). Zero time or zero rows are ignored and never become
    /// evidence. While a probe is outstanding, further windows are ignored until
    /// `observe_probe` clears the latch.
    pub fn observe_full_window(
        &mut self,
        spec_ns: u128,
        productive_rows: usize,
    ) -> DflashProfitProbeKind {
        if !self.enabled || self.retired {
            return DflashProfitProbeKind::None;
        }
        if !matches!(self.pending_probe, DflashProfitProbeKind::None) {
            return DflashProfitProbeKind::None;
        }
        if spec_ns == 0 || productive_rows == 0 {
            return DflashProfitProbeKind::None;
        }

        self.eligible_windows = self.eligible_windows.saturating_add(1);

        if !self.warmup_done {
            // First eligible window: request untimed useful AR B=1; exclude from S/P.
            let _ = DFLASH_PROFIT_WARMUP_WINDOWS; // frozen = 1
            self.warmup_done = true;
            self.pending_probe = DflashProfitProbeKind::Warmup;
            return DflashProfitProbeKind::Warmup;
        }

        self.sum_spec_ns = self.sum_spec_ns.saturating_add(spec_ns);
        self.sum_productive = self.sum_productive.saturating_add(productive_rows as u128);
        self.group_windows = self.group_windows.saturating_add(1);

        if self.group_windows >= DFLASH_PROFIT_WINDOWS_PER_EVAL {
            self.pending_probe = DflashProfitProbeKind::Measured;
            return DflashProfitProbeKind::Measured;
        }
        DflashProfitProbeKind::None
    }

    /// Record the AR B=1 probe that followed a prior `observe_full_window` request.
    ///
    /// Warmup probes are discarded (no evaluation). Measured probes compare
    /// `S*100` against `A*P*{105,98}` with saturating/checked integer arithmetic only.
    /// Zero probe time or zero accumulated rows/time is not evidence.
    pub fn observe_probe(&mut self, ar_probe_ns: u128) {
        if !self.enabled || self.retired {
            return;
        }
        match self.pending_probe {
            DflashProfitProbeKind::None => {}
            DflashProfitProbeKind::Warmup => {
                self.pending_probe = DflashProfitProbeKind::None;
            }
            DflashProfitProbeKind::Measured => {
                self.pending_probe = DflashProfitProbeKind::None;
                let s = self.sum_spec_ns;
                let p = self.sum_productive;
                // Clear the group whether or not this sample is evidence so cadence
                // cannot stall on a zero probe.
                self.sum_spec_ns = 0;
                self.sum_productive = 0;
                self.group_windows = 0;

                if ar_probe_ns == 0 || p == 0 || s == 0 {
                    return;
                }

                self.last_spec_ns = s;
                self.last_productive = p;
                self.last_ar_probe_ns = ar_probe_ns;
                // Telemetry-only milli-ratio; never used for the decision.
                if let Some(den) = ar_probe_ns.checked_mul(p) {
                    if den > 0 {
                        self.last_ratio_milli = s.saturating_mul(1000) / den;
                    }
                }

                self.evaluations = self.evaluations.saturating_add(1);

                // bad iff S*100 >= A*P*105; good iff S*100 <= A*P*98; else deadband.
                let left = match s.checked_mul(DFLASH_PROFIT_RATIO_DEN) {
                    Some(v) => v,
                    None => u128::MAX, // overflow => treat as extremely unprofitable
                };
                let ap = match ar_probe_ns.checked_mul(p) {
                    Some(v) => v,
                    None => {
                        // Denominator overflow: cannot form a finite ratio safely; skip.
                        return;
                    }
                };
                let bad_right = match ap.checked_mul(DFLASH_PROFIT_BAD_NUM) {
                    Some(v) => v,
                    None => u128::MAX,
                };
                let good_right = match ap.checked_mul(DFLASH_PROFIT_GOOD_NUM) {
                    Some(v) => v,
                    None => u128::MAX,
                };

                if left >= bad_right {
                    self.bad_evaluations = self.bad_evaluations.saturating_add(1);
                    if self.bad_evaluations >= DFLASH_PROFIT_BAD_TO_RETIRE {
                        self.retired = true;
                        self.retire_evaluation = self.evaluations;
                        self.retire_cycle = self.eligible_windows;
                    }
                } else if left <= good_right {
                    self.bad_evaluations = 0;
                }
                // deadband: retain bad_evaluations
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Operations the step-policy test never reaches.
    struct NoOps;

    impl DflashWindowSteps for NoOps {
        fn draft(
            &mut self,
            _: &mut Gpu,
            _: &mut dyn SpecTarget,
            _: u32,
            _: usize,
            _: usize,
        ) -> Result<Vec<u32>, String> {
            unreachable!()
        }
        fn verify(
            &mut self,
            _: &mut Gpu,
            _: &mut dyn SpecTarget,
            _: &[u32],
            _: usize,
            _: Option<&mut Vec<f32>>,
        ) -> Result<Vec<u32>, String> {
            unreachable!()
        }
        fn commit_capture(
            &mut self,
            _: &mut Gpu,
            _: &mut dyn SpecTarget,
            _: usize,
        ) -> Result<(), String> {
            unreachable!()
        }
        fn rewind(&mut self, _: &mut dyn SpecTarget, _: usize) -> Result<(), String> {
            unreachable!()
        }
    }

    impl DflashWindowOps for NoOps {
        fn prefill(
            &mut self,
            _: &mut Gpu,
            _: &mut dyn SpecTarget,
            _: &[u32],
            _: usize,
            _: bool,
        ) -> Result<Vec<f32>, String> {
            unreachable!()
        }
        fn cache_rows(&mut self, _: &mut dyn SpecTarget) -> Result<(usize, usize), String> {
            unreachable!()
        }
        fn ar_step(
            &mut self,
            _: &mut Gpu,
            _: &mut dyn SpecTarget,
            _: u32,
            _: ArPick,
        ) -> Result<u32, String> {
            unreachable!()
        }
        fn abort_step(&mut self, _: &mut dyn SpecTarget) {}
    }

    /// A host device: the step tests run without a GPU.
    struct Host;

    impl DflashDevice for Host {
        fn synchronize(&mut self) -> Result<(), String> {
            Ok(())
        }
    }

    /// A device whose synchronize fails.
    struct Down;

    impl DflashDevice for Down {
        fn synchronize(&mut self) -> Result<(), String> {
            Err("lost".into())
        }
    }

    /// A target that [`Rec`] never reaches.
    struct Bare;

    impl SpecTarget for Bare {
        fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
            self
        }
        fn reset_recurrent(&mut self, _: &mut Gpu) -> Result<(), String> {
            unreachable!()
        }
        fn new_spec_scratch(
            &mut self,
            _: &mut Gpu,
            _: usize,
        ) -> Result<Box<dyn crate::spec::SpecScratch>, String> {
            unreachable!()
        }
        fn spec_advance(
            &mut self,
            _: &mut Gpu,
            _: &[u32],
            _: usize,
            _: bool,
            _: &dyn Fn() -> bool,
            _: Option<&mut Vec<f32>>,
        ) -> Result<crate::spec::SpecAdvance, String> {
            unreachable!()
        }
        fn verify_block(
            &mut self,
            _: &mut Gpu,
            _: &[u32],
            _: usize,
            _: &mut dyn crate::spec::SpecScratch,
            _: Option<&mut Vec<f32>>,
        ) -> Result<Vec<u32>, String> {
            unreachable!()
        }
        fn commit_prefix(
            &mut self,
            _: &mut Gpu,
            _: &[u32],
            _: usize,
            _: usize,
            _: &mut dyn crate::spec::SpecScratch,
        ) -> Result<(), String> {
            unreachable!()
        }
        fn eos_token(&self) -> u32 {
            0
        }
        fn ctx_capacity(&self) -> usize {
            0
        }
    }

    #[derive(Debug, Clone, PartialEq)]
    enum Call {
        CacheRows,
        Draft {
            seed: u32,
            position: usize,
        },
        Verify {
            block: Vec<u32>,
            position: usize,
            logits: bool,
        },
        Commit(usize),
        Rewind(usize),
        Ar(u32, ArPick),
        Abort,
        Configure(u64),
    }

    /// Operations that record each call over a host count of target rows.
    struct Rec {
        calls: Vec<Call>,
        rows: usize,
        drafts: Vec<u32>,
        /// The greedy verify's picks.
        picks: Vec<u32>,
        /// The sampled verify's logits.
        logits: Vec<f32>,
        fail_draft: bool,
        fail_verify: bool,
    }

    const AR_NEXT: u32 = 77;

    impl<G> DflashWindowSteps<G> for Rec {
        fn draft(
            &mut self,
            _: &mut G,
            _: &mut dyn SpecTarget,
            seed: u32,
            position: usize,
            _: usize,
        ) -> Result<Vec<u32>, String> {
            self.calls.push(Call::Draft { seed, position });
            if self.fail_draft {
                return Err("draft".into());
            }
            Ok(self.drafts.clone())
        }
        fn verify(
            &mut self,
            _: &mut G,
            _: &mut dyn SpecTarget,
            block: &[u32],
            position: usize,
            logits: Option<&mut Vec<f32>>,
        ) -> Result<Vec<u32>, String> {
            self.calls.push(Call::Verify {
                block: block.to_vec(),
                position,
                logits: logits.is_some(),
            });
            if self.fail_verify {
                return Err("verify".into());
            }
            self.rows = position + block.len();
            if let Some(out) = logits {
                out.clone_from(&self.logits);
            }
            Ok(self.picks.clone())
        }
        fn commit_capture(
            &mut self,
            _: &mut G,
            _: &mut dyn SpecTarget,
            keep: usize,
        ) -> Result<(), String> {
            self.calls.push(Call::Commit(keep));
            Ok(())
        }
        fn rewind(&mut self, _: &mut dyn SpecTarget, position: usize) -> Result<(), String> {
            self.calls.push(Call::Rewind(position));
            self.rows = position;
            Ok(())
        }
    }

    impl<G> DflashWindowOps<G> for Rec {
        fn prefill(
            &mut self,
            _: &mut G,
            _: &mut dyn SpecTarget,
            _: &[u32],
            _: usize,
            _: bool,
        ) -> Result<Vec<f32>, String> {
            unreachable!()
        }
        fn cache_rows(&mut self, _: &mut dyn SpecTarget) -> Result<(usize, usize), String> {
            self.calls.push(Call::CacheRows);
            Ok((self.rows, 4096))
        }
        fn ar_step(
            &mut self,
            _: &mut G,
            _: &mut dyn SpecTarget,
            token: u32,
            pick: ArPick,
        ) -> Result<u32, String> {
            self.calls.push(Call::Ar(token, pick));
            self.rows += 1;
            Ok(AR_NEXT)
        }
        fn abort_step(&mut self, _: &mut dyn SpecTarget) {
            self.calls.push(Call::Abort);
        }
        fn configure_request(&mut self, cfg: &SpecRequestConfig) {
            self.calls.push(Call::Configure(cfg.rng_seed));
        }
    }

    /// A configured 4-row window over a target at `rows`: drafts `11 12 13`,
    /// greedy picks `11 12 99 5` (two drafts accepted, bonus 99).
    fn rec_window<G: DflashDevice>(
        rows: usize,
        guard_on: bool,
        cfg: SpecRequestConfig,
    ) -> DflashWindow<Rec, G> {
        let ops = Rec {
            calls: Vec::new(),
            rows,
            drafts: vec![11, 12, 13],
            picks: vec![11, 12, 99, 5],
            logits: Vec::new(),
            fail_draft: false,
            fail_verify: false,
        };
        let mut d = DflashWindow::new(ops, 4, 4096, guard_on);
        d.configure(cfg);
        d
    }

    fn take<G: DflashDevice>(d: &mut DflashWindow<Rec, G>) -> Vec<Call> {
        std::mem::take(&mut d.ops.calls)
    }

    fn sampled(seed: u64) -> SpecRequestConfig {
        SpecRequestConfig {
            temp: 0.7,
            top_p: 0.9,
            top_k: Some(40),
            rng_seed: seed,
            ..SpecRequestConfig::default()
        }
    }

    /// A window drafts, verifies, commits the kept capture rows, rewinds past
    /// them and reads the cache; the emit cap shrinks only the kept rows.
    #[test]
    fn window_runs_draft_verify_commit_rewind() {
        let cfg = SpecRequestConfig {
            rng_seed: 5,
            ..SpecRequestConfig::default()
        };
        let mut d = rec_window(100, false, cfg);
        assert_eq!(take(&mut d), [Call::Configure(5)]);

        let step = d.run_step(&mut Host, &mut Bare, 100, 10, 16).unwrap();
        assert_eq!(step.emit.as_slice(), [11, 12, 99]);
        assert_eq!(
            take(&mut d),
            [
                Call::CacheRows,
                Call::Draft {
                    seed: 10,
                    position: 100
                },
                Call::Verify {
                    block: vec![10, 11, 12, 13],
                    position: 100,
                    logits: false
                },
                Call::Commit(3),
                Call::Rewind(103),
                Call::CacheRows,
            ]
        );

        let step = d.run_step(&mut Host, &mut Bare, 103, 99, 2).unwrap();
        assert_eq!(step.emit.as_slice(), [11, 12]);
        assert_eq!(
            &take(&mut d)[3..],
            [Call::Commit(2), Call::Rewind(105), Call::CacheRows]
        );
    }

    /// A failed draft or verify drops the staged capture one time.
    #[test]
    fn failed_step_aborts_once() {
        for fail_verify in [false, true] {
            let mut d = rec_window(100, false, SpecRequestConfig::default());
            d.ops.fail_draft = !fail_verify;
            d.ops.fail_verify = fail_verify;
            take(&mut d);
            assert!(d.run_step(&mut Host, &mut Bare, 100, 10, 16).is_err());
            let calls = take(&mut d);
            assert_eq!(calls.iter().filter(|&c| *c == Call::Abort).count(), 1);
            assert_eq!(calls.last(), Some(&Call::Abort));
        }
    }

    /// A sampled request's probe and its step past the cache pick greedily;
    /// its steps after the guard retires use the request's sampling.
    #[test]
    fn sampled_request_ar_picks() {
        let cfg = sampled(7);
        let request = ArPick {
            temp: 0.7,
            top_p: 0.9,
            top_k: Some(40),
        };
        let ar = |pick| vec![Call::CacheRows, Call::Ar(10, pick)];

        // The warmup probe after the first full window.
        let mut d = rec_window(100, true, cfg);
        d.windowed(1, Some((10_000, 2)));
        take(&mut d);
        let step = d.run_step(&mut Host, &mut Bare, 100, 10, 16).unwrap();
        assert_eq!(step.emit.as_slice(), [AR_NEXT]);
        assert_eq!(take(&mut d), ar(ArPick::GREEDY));

        // A window at 4094 would cross the 4096-row cache.
        let mut d = rec_window(4094, false, cfg);
        take(&mut d);
        d.run_step(&mut Host, &mut Bare, 4094, 10, 16).unwrap();
        assert_eq!(take(&mut d), ar(ArPick::GREEDY));

        // Unprofitable windows (ratio 5) retire the guard within the 40 steps
        // of the legacy test.
        let mut d = rec_window(100, true, cfg);
        for _ in 0..40 {
            if d.guard.is_retired() {
                break;
            }
            match d.next_step(100, 4096) {
                NextStep::Window => d.windowed(1, Some((10_000, 2))),
                NextStep::Probe => d.guard.observe_probe(1_000),
                NextStep::Ar { .. } => unreachable!("AR before retirement"),
            }
        }
        assert!(d.guard.is_retired());
        take(&mut d);
        d.run_step(&mut Host, &mut Bare, 100, 10, 16).unwrap();
        assert_eq!(take(&mut d), ar(request));
    }

    /// The chain accept draws from the request seed: two requests with the
    /// same seed accept the same tokens as a fresh `naive_sample_chain`.
    #[test]
    fn chain_accept_is_seeded_per_request() {
        const SEED: u64 = 0x9E37_79B9_7F4A_7C15;
        let drafts = [1u32, 2, 3];
        #[rustfmt::skip]
        let logits = vec![
            0.0, 1.5, 0.0, 0.0,
            0.0, 0.0, 1.5, 0.0,
            0.0, 0.0, 0.0, 1.5,
            0.5, 0.0, 0.3, 0.1,
        ];
        let reference = |mut rng: u64| {
            let (a, bonus) = naive_sample_chain(&logits, &drafts, 4, 0.7, 0.9, 40, &mut rng);
            let mut emit = drafts[..a].to_vec();
            emit.push(bonus);
            emit
        };
        // The fixture tells the request seed from an unseeded RNG.
        assert_ne!(reference(SEED), reference(0));

        let mut d = rec_window(100, false, sampled(SEED));
        d.ops.drafts = drafts.to_vec();
        d.ops.logits = logits.clone();
        let mut emits = Vec::new();
        for _ in 0..2 {
            d.ops.rows = 100;
            d.configure(sampled(SEED));
            take(&mut d);
            emits.push(
                d.run_step(&mut Host, &mut Bare, 100, 10, 16)
                    .unwrap()
                    .emit
                    .to_vec(),
            );
            assert!(take(&mut d).contains(&Call::Verify {
                block: vec![10, 1, 2, 3],
                position: 100,
                logits: true
            }));
        }
        assert_eq!(emits, [reference(SEED), reference(SEED)]);

        // The speculator's request config reaches the chain RNG.
        let mut d = DflashWindow::new(NoOps, 16, 4096, false);
        Speculator::configure_request(&mut d, sampled(SEED));
        assert_eq!(d.chain_rng, SEED);
    }

    /// A failed guard or probe sync fails the step with its prefix and drops
    /// the staged capture; a step off the target's rows refuses before any op.
    #[test]
    fn step_errors() {
        // A full window of a guarded request is timed: the guard sync.
        let mut d = rec_window(100, true, SpecRequestConfig::default());
        take(&mut d);
        let e = d.run_step(&mut Down, &mut Bare, 100, 10, 16).unwrap_err();
        assert_eq!(e, "dflash profit guard sync: lost");
        assert_eq!(
            take(&mut d),
            [
                Call::CacheRows,
                Call::Draft {
                    seed: 10,
                    position: 100
                },
                Call::Verify {
                    block: vec![10, 11, 12, 13],
                    position: 100,
                    logits: false
                },
                Call::Commit(3),
                Call::Rewind(103),
                Call::CacheRows,
                Call::Abort,
            ]
        );

        // The warmup probe: the probe sync.
        let mut d = rec_window(100, true, SpecRequestConfig::default());
        d.windowed(1, Some((10_000, 2)));
        take(&mut d);
        let e = d.run_step(&mut Down, &mut Bare, 100, 10, 16).unwrap_err();
        assert_eq!(e, "dflash profit probe sync: lost");
        assert_eq!(
            take(&mut d),
            [Call::CacheRows, Call::Ar(10, ArPick::GREEDY), Call::Abort]
        );

        let mut d = rec_window(100, false, SpecRequestConfig::default());
        take(&mut d);
        let e = d.run_step(&mut Host, &mut Bare, 101, 10, 16).unwrap_err();
        assert_eq!(e, "dflash-window: window at 101, target at 100");
        assert_eq!(take(&mut d), [Call::CacheRows]);
    }

    /// The guard sees the steps of `run_step`: a full window is timed with its
    /// kept rows, the next step probes and clears the latch, a window cut by
    /// the emit cap is not timed, and a new request drops the last window.
    #[test]
    fn run_step_feeds_the_guard() {
        let mut d = rec_window(100, true, SpecRequestConfig::default());
        d.run_step(&mut Host, &mut Bare, 100, 10, 16).unwrap();
        assert_eq!(d.unobserved.map(|(_, keep)| keep), Some(3));
        take(&mut d);
        d.run_step(&mut Host, &mut Bare, 103, 99, 16).unwrap();
        assert_eq!(
            take(&mut d),
            [Call::CacheRows, Call::Ar(99, ArPick::GREEDY)]
        );
        assert_eq!(d.guard.pending_probe(), DflashProfitProbeKind::None);

        d.run_step(&mut Host, &mut Bare, 104, AR_NEXT, 3).unwrap();
        assert_eq!(d.unobserved, None);
        d.run_step(&mut Host, &mut Bare, 107, 99, 16).unwrap();
        assert_eq!((d.windows, d.accepted), (3, 6));
        assert!(d.unobserved.is_some());

        d.configure(SpecRequestConfig::default());
        assert_eq!((d.windows, d.accepted), (0, 0));
        d.ops.rows = 100;
        take(&mut d);
        d.run_step(&mut Host, &mut Bare, 100, 10, 16).unwrap();
        assert!(matches!(take(&mut d)[1], Call::Draft { .. }));
    }

    /// The Qwen3.5 emit cap: the verify width follows the adaptive block and
    /// the budget (never under 2 rows), and the accept never emits past the
    /// budget; the whole block ignores both.
    #[test]
    fn verify_cap_bounds_width_and_accept() {
        let mut p = DflashWindowPolicy::new(16, EmitCap::Verify, true);
        assert_eq!(p.plan(4096, 64), (16, 63));
        assert_eq!(p.plan(4096, 5), (5, 4));
        assert_eq!(p.plan(4096, 1), (2, 0));
        for _ in 0..8 {
            p.adaptive_mut().observe(1);
        }
        assert_eq!(p.plan(4096, 64), (3, 63)); // tau 1 + headroom 2
        assert_eq!(p.plan(100, 64), (16, 63)); // below the context gate
        let whole = DflashWindowPolicy::new(16, EmitCap::WholeBlock, false);
        assert_eq!(whole.plan(4096, 1), (16, usize::MAX));

        // Drafts 7 8 9 all match: a budget of 2 keeps one draft and re-picks
        // the bonus at the cut.
        let picks = [7, 8, 9, 4];
        assert_eq!(accept_greedy_capped(&[7, 8, 9], &picks, usize::MAX), (3, 4));
        assert_eq!(accept_greedy_capped(&[7, 8, 9], &picks, 1), (1, 8));
        assert_eq!(accept_greedy_capped(&[7, 5, 9], &picks, usize::MAX), (1, 8));
    }

    /// Window steps whose own sampled accept takes every draft up to the cap
    /// it gets from the policy.
    struct TakeAll {
        drafts: Vec<u32>,
        cap: Option<usize>,
        calls: Vec<Call>,
    }

    impl DflashWindowSteps<Host> for TakeAll {
        fn draft(
            &mut self,
            _: &mut Host,
            _: &mut dyn SpecTarget,
            _: u32,
            _: usize,
            _: usize,
        ) -> Result<Vec<u32>, String> {
            Ok(self.drafts.clone())
        }
        fn verify(
            &mut self,
            _: &mut Host,
            _: &mut dyn SpecTarget,
            _: &[u32],
            _: usize,
            _: Option<&mut Vec<f32>>,
        ) -> Result<Vec<u32>, String> {
            Ok(Vec::new())
        }
        fn commit_capture(
            &mut self,
            _: &mut Host,
            _: &mut dyn SpecTarget,
            keep: usize,
        ) -> Result<(), String> {
            self.calls.push(Call::Commit(keep));
            Ok(())
        }
        fn rewind(&mut self, _: &mut dyn SpecTarget, position: usize) -> Result<(), String> {
            self.calls.push(Call::Rewind(position));
            Ok(())
        }
        fn accept_sampled(
            &mut self,
            _: &mut Host,
            _: &mut dyn SpecTarget,
            _: &[u32],
            max_accept: usize,
        ) -> Result<(usize, u32), String> {
            self.cap = Some(max_accept);
            Ok((self.drafts.len().min(max_accept), 42))
        }
    }

    /// A sampled `Verify` window with one token left whose drafts would all
    /// be accepted: the family accept gets cap 0, so the window emits only
    /// its bonus and commits one row.
    #[test]
    fn sampled_verify_window_caps_the_family_accept() {
        for (max_emit, cap, emit) in [
            (1, 0, vec![42]),
            (2, 1, vec![7, 42]),
            (16, 15, vec![7, 8, 9, 42]),
        ] {
            let mut p = DflashWindowPolicy::new(16, EmitCap::Verify, false);
            let mut s = TakeAll {
                drafts: vec![7, 8, 9],
                cap: None,
                calls: Vec::new(),
            };
            let step = p
                .window(
                    &mut s,
                    &mut Host,
                    &mut Bare,
                    100,
                    10,
                    max_emit,
                    WindowPick::Family,
                )
                .unwrap();
            assert_eq!(s.cap, Some(cap));
            assert_eq!(step.emit.as_slice(), emit.as_slice());
            assert_eq!(step.accepted, emit.len() - 1);
            assert_eq!(
                s.calls,
                [Call::Commit(emit.len()), Call::Rewind(100 + emit.len())]
            );
        }
    }

    /// The legacy sequence of a guarded request (HIPF-1373 S1/S2): the
    /// guard observes a window only at the next step, a probe and a retired
    /// AR step are not windows, and a terminal window is never observed.
    #[test]
    fn probes_and_retired_steps_are_not_windows() {
        let mut d = DflashWindow::new(NoOps, 16, 4096, true);
        d.configure_request(SpecRequestConfig::default());
        let (spec_ns, keep, probe_ns) = (10_000, 2, 1_000); // ratio 5: unprofitable
        let mut steps = Vec::new();
        for pos in (0..40).map(|i| 100 + i * 4) {
            let step = d.next_step(pos, 4096);
            steps.push(step);
            match step {
                NextStep::Window => d.windowed(1, Some((spec_ns, keep))),
                NextStep::Probe => d.guard.observe_probe(probe_ns),
                NextStep::Ar { greedy } => assert!(!greedy),
            }
        }
        let count = |s: NextStep| steps.iter().filter(|&&x| x == s).count();
        // Warmup after window 1, measured probes after windows 5 and 9; two
        // bad evaluations retire the guard, then every step is AR.
        assert_eq!((count(NextStep::Window), count(NextStep::Probe)), (9, 3));
        assert!(d.guard.is_retired());
        assert_eq!(d.guard.retire_cycle(), 9);
        let fields = d.done_fields().unwrap();
        assert_eq!(fields["cycles"], 9);
        assert_eq!(fields["tau"], 2.0);
        assert_eq!(fields["dflash_guard_evaluations"], 2);

        // A request whose fifth measured window is its last: never observed.
        let mut d = DflashWindow::new(NoOps, 16, 4096, true);
        d.configure_request(SpecRequestConfig::default());
        for _ in 0..5 {
            while d.next_step(100, 4096) == NextStep::Probe {
                d.guard.observe_probe(probe_ns);
            }
            d.windowed(1, Some((spec_ns, keep)));
        }
        d.end_request();
        assert_eq!(d.next_step(100, 4096), NextStep::Window);
        assert_eq!(d.guard.evaluations, 0);
        // Past the cache a step decodes one greedy AR step, not a window.
        assert_eq!(d.next_step(4090, 4096), NextStep::Ar { greedy: true });
        // A window that ends exactly at the cache still runs (legacy `>`).
        assert_eq!(d.next_step(4080, 4096), NextStep::Window);
        assert_eq!(d.done_fields().unwrap()["cycles"], 5);
    }
}
