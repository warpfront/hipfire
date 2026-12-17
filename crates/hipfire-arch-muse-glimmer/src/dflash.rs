// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! Muse Glimmer's inline DFlash (arch 23 drafter) behind the shared
//! [`Speculator`] seam, and the pieces the legacy loop
//! (`generate_muse_glimmer`) shares with it: the tap layers, the
//! capture-aware AR step and the request-local profit guard.
//!
//! The drafter stays on the bundle, as the legacy loop keeps it;
//! [`GlimmerDflash`] holds the request's policy (mode, sampling, RNG, profit
//! guard) and runs the legacy window on the target it gets as
//! [`SpecTarget`]: raw-embedding noise, the drafter forward over the
//! captured target hidden rows, the target head over the draft rows, one
//! verify of `[seed, drafts]` with capture, the greedy or `ChainSampled`
//! accept, and the commit of the kept rows. The profit guard decides inside
//! the step (a producer-owned floor): its probe runs the window's bonus and
//! emits the target's next pick, and once retired every step is one
//! capture-aware AR step.

use crate::bundle::MuseGlimmerBundle;
use hipfire_runtime::spec::{
    accept_greedy_prefix, FloorControl, PrefillOutcome, SpecGrammar, SpecRequestConfig, SpecStep,
    SpecTarget, Speculator,
};
use rdna_compute::Gpu;
use std::time::Instant;

/// Tap layers whose residual stream feeds the DFlash drafter's `encoder.fc`.
///
/// HF's `output_hidden_states` tuple is 1-indexed with entry 0 being the
/// EMBEDDING output, so a config `target_layer_ids = [1,13,25,37,49]` most
/// likely names `hidden_states[i]` — the output of decoder layers
/// `[0,12,24,36,48]`. We capture after `glimmer_layer_decode(l)`, where `l` is a
/// 0-based decoder index, so the two conventions differ by exactly one.
///
/// This is invisible in every check except the acceptance rate: a one-layer
/// shift still produces well-formed hidden states of the right magnitude, so
/// nothing errors and nothing looks wrong — the drafter simply never agrees.
/// `HIPFIRE_GLIMMER_TAP_LAYERS=0,12,24,36,48` selects the other convention so
/// the two can be compared on hardware instead of argued about.
pub fn glimmer_tap_layers(n_layers: usize) -> Vec<usize> {
    match hipfire_config::developer_var("HIPFIRE_GLIMMER_TAP_LAYERS") {
        Ok(v) if !v.trim().is_empty() => v
            .split(',')
            .filter_map(|t| t.trim().parse::<usize>().ok())
            .filter(|l| *l < n_layers)
            .collect(),
        _ => vec![1, 13, 25, 37, 49],
    }
}

/// Request-local profitability controller for Muse Glimmer speculative serve.
///
/// Pure integer state machine: no GPU, no allocation, no float in the decision path.
/// Caller feeds only eligible full windows (invalid/terminal/truncated already filtered).
/// First eligible window is an untimed warmup AR B=1; every subsequent disjoint group of
/// four eligible windows requests one measured B=1 probe. Retirement is sticky for this
/// object; the next request constructs a fresh controller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlimmerProfitProbeKind {
    None,
    /// Untimed useful B=1 after the first eligible window; excluded from evaluation.
    Warmup,
    /// Timed B=1 after four measured eligible windows.
    Measured,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlimmerProfitGuardStatus {
    Disabled,
    Warming,
    Monitoring,
    Retired,
}

/// Frozen policy constants (not knobs).
pub const GLIMMER_PROFIT_WARMUP_WINDOWS: u32 = 1;
pub const GLIMMER_PROFIT_WINDOWS_PER_EVAL: u32 = 4;
pub const GLIMMER_PROFIT_BAD_NUM: u128 = 105; // ratio >= 1.05
pub const GLIMMER_PROFIT_GOOD_NUM: u128 = 98; // ratio <= 0.98
pub const GLIMMER_PROFIT_RATIO_DEN: u128 = 100;
pub const GLIMMER_PROFIT_BAD_TO_RETIRE: u32 = 2;

#[derive(Debug, Clone)]
pub struct GlimmerSpecProfitGuard {
    pub enabled: bool,
    pub retired: bool,
    pub warmup_done: bool,
    /// Eligible full windows observed (warmup + measured), excluding ignored zeros.
    pub eligible_windows: u32,
    /// Windows accumulated in the current post-warmup evaluation group (0..4).
    pub group_windows: u32,
    pub sum_spec_ns: u128,
    pub sum_productive: u128,
    pub pending_probe: GlimmerProfitProbeKind,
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

impl GlimmerSpecProfitGuard {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            retired: false,
            warmup_done: false,
            eligible_windows: 0,
            group_windows: 0,
            sum_spec_ns: 0,
            sum_productive: 0,
            pending_probe: GlimmerProfitProbeKind::None,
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

    pub fn status(&self) -> GlimmerProfitGuardStatus {
        if !self.enabled {
            GlimmerProfitGuardStatus::Disabled
        } else if self.retired {
            GlimmerProfitGuardStatus::Retired
        } else if !self.warmup_done {
            GlimmerProfitGuardStatus::Warming
        } else {
            GlimmerProfitGuardStatus::Monitoring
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

    pub fn pending_probe(&self) -> GlimmerProfitProbeKind {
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
    ) -> GlimmerProfitProbeKind {
        if !self.enabled || self.retired {
            return GlimmerProfitProbeKind::None;
        }
        if !matches!(self.pending_probe, GlimmerProfitProbeKind::None) {
            return GlimmerProfitProbeKind::None;
        }
        if spec_ns == 0 || productive_rows == 0 {
            return GlimmerProfitProbeKind::None;
        }

        self.eligible_windows = self.eligible_windows.saturating_add(1);

        if !self.warmup_done {
            // First eligible window: request untimed useful AR B=1; exclude from S/P.
            let _ = GLIMMER_PROFIT_WARMUP_WINDOWS; // frozen = 1
            self.warmup_done = true;
            self.pending_probe = GlimmerProfitProbeKind::Warmup;
            return GlimmerProfitProbeKind::Warmup;
        }

        self.sum_spec_ns = self.sum_spec_ns.saturating_add(spec_ns);
        self.sum_productive = self.sum_productive.saturating_add(productive_rows as u128);
        self.group_windows = self.group_windows.saturating_add(1);

        if self.group_windows >= GLIMMER_PROFIT_WINDOWS_PER_EVAL {
            self.pending_probe = GlimmerProfitProbeKind::Measured;
            return GlimmerProfitProbeKind::Measured;
        }
        GlimmerProfitProbeKind::None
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
            GlimmerProfitProbeKind::None => {}
            GlimmerProfitProbeKind::Warmup => {
                self.pending_probe = GlimmerProfitProbeKind::None;
            }
            GlimmerProfitProbeKind::Measured => {
                self.pending_probe = GlimmerProfitProbeKind::None;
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
                let left = match s.checked_mul(GLIMMER_PROFIT_RATIO_DEN) {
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
                let bad_right = match ap.checked_mul(GLIMMER_PROFIT_BAD_NUM) {
                    Some(v) => v,
                    None => u128::MAX,
                };
                let good_right = match ap.checked_mul(GLIMMER_PROFIT_GOOD_NUM) {
                    Some(v) => v,
                    None => u128::MAX,
                };

                if left >= bad_right {
                    self.bad_evaluations = self.bad_evaluations.saturating_add(1);
                    if self.bad_evaluations >= GLIMMER_PROFIT_BAD_TO_RETIRE {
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

/// Capture-aware one-token target step used by AR, profit probes, and
/// `HIPFIRE_GLIMMER_SPEC_FALLBACK=1` recovery. Mutates only target KV/capture/logits
/// and RNG — never Harmony routing, mirrors, or generation counters.
pub fn glimmer_ar_forward_pending(
    bundle: &mut MuseGlimmerBundle,
    gpu: &mut rdna_compute::Gpu,
    token: u32,
    temp: f32,
    top_p: f32,
    top_k: Option<u32>,
    gpu_rng: u32,
) -> Result<(u32, u32), String> {
    let position = bundle.state.n_tokens as u32;
    let has_drafter = bundle.drafter.is_some();
    let device_capture = has_drafter && bundle.device_hidden_capture_enabled();
    if device_capture {
        crate::forward::decode_step_sampled_with_device_capture(
            &bundle.config,
            &bundle.weights,
            &mut bundle.state,
            gpu,
            token,
            position,
            temp,
            top_p,
            top_k,
            gpu_rng,
        )
    } else if has_drafter {
        let tap = glimmer_tap_layers(bundle.config.n_layers);
        crate::forward::decode_step_sampled_with_capture(
            &bundle.config,
            &bundle.weights,
            &mut bundle.state,
            gpu,
            token,
            position,
            &tap,
            &mut bundle.target_hidden_host,
            temp,
            top_p,
            top_k,
            gpu_rng,
        )
    } else {
        crate::forward::decode_step_sampled(
            &bundle.config,
            &bundle.weights,
            &mut bundle.state,
            gpu,
            token,
            position,
            temp,
            top_p,
            top_k,
            gpu_rng,
        )
    }
}

/// The engine's Glimmer DFlash speculator (see the module docs).
pub struct GlimmerDflash {
    block: usize,
    ctx_capacity: usize,
    /// `speculation.glimmer_spec_profit_guard` and no timing diagnostic.
    guard_on: bool,
    cfg: SpecRequestConfig,
    /// The `ChainSampled` accept's RNG, seeded with the request seed.
    chain_rng: u64,
    /// The sampled AR step's device RNG (the legacy derivation).
    gpu_rng: u32,
    guard: GlimmerSpecProfitGuard,
    /// The last full window, not yet observed: its synchronized cost and kept
    /// rows. The guard observes it at the next step, so only when the request
    /// continues (the legacy loop breaks on a stop before it observes).
    unobserved: Option<(u128, usize)>,
    /// Verified windows and their accepted drafts (the legacy `cycles` and
    /// `tau`); AR steps (probe, retired, past the cache) are not windows.
    windows: usize,
    accepted: usize,
}

impl GlimmerDflash {
    /// The speculator of a load whose drafter writes `block`-row windows over
    /// a target of `ctx_capacity` rows; `guard_on`: the profit guard runs.
    pub fn new(block: usize, ctx_capacity: usize, guard_on: bool) -> Self {
        Self {
            block,
            ctx_capacity,
            guard_on,
            cfg: SpecRequestConfig::default(),
            chain_rng: 0,
            gpu_rng: 1,
            guard: GlimmerSpecProfitGuard::new(false),
            unobserved: None,
            windows: 0,
            accepted: 0,
        }
    }
}

fn bundle(target: &mut dyn SpecTarget) -> Result<&mut MuseGlimmerBundle, String> {
    target
        .as_any_mut()
        .downcast_mut::<MuseGlimmerBundle>()
        .ok_or_else(|| "the Glimmer DFlash drafter needs a Muse Glimmer target".into())
}

/// The first index of the largest logit (the legacy prefill pick).
fn host_argmax(logits: &[f32]) -> u32 {
    let mut best = (0u32, f32::NEG_INFINITY);
    for (i, &v) in logits.iter().enumerate() {
        if v > best.1 {
            best = (i as u32, v);
        }
    }
    best.0
}

impl GlimmerDflash {
    fn greedy(&self) -> bool {
        self.cfg.temp <= 0.01
    }

    fn top_k(&self) -> usize {
        self.cfg.top_k.map_or(0, |k| k as usize)
    }

    /// One capture-aware decode of `token` at the cursor; the target's next
    /// pick: greedy in greedy mode, else the request's sampling.
    fn ar_forward(
        &mut self,
        gpu: &mut Gpu,
        b: &mut MuseGlimmerBundle,
        token: u32,
        greedy: bool,
    ) -> Result<u32, String> {
        let (temp, top_p, top_k) = if greedy || self.greedy() {
            (0.0, 1.0, None)
        } else {
            (
                self.cfg.temp,
                self.cfg.top_p,
                self.cfg.top_k.filter(|&k| k > 0),
            )
        };
        let (next, rng) =
            glimmer_ar_forward_pending(b, gpu, token, temp, top_p, top_k, self.gpu_rng)?;
        self.gpu_rng = rng;
        Ok(next)
    }

    /// The legacy draft: `[seed, MASK x (B-1)]` raw embeddings through the
    /// drafter over the captured target rows, then the target head over the
    /// drafter's rows `1..B`.
    fn draft(
        &mut self,
        gpu: &mut Gpu,
        b: &mut MuseGlimmerBundle,
        seed: u32,
        cur_pos: usize,
        block: usize,
    ) -> Result<Vec<u32>, String> {
        let (mask_id, hidden) = {
            let d = b.drafter.as_ref().ok_or("no Glimmer drafter")?;
            (d.config.mask_token_id, d.config.hidden)
        };
        let mut noise = vec![0f32; block * hidden];
        for i in 0..block {
            let t = if i == 0 { seed } else { mask_id };
            let row = crate::forward::embed_raw(&b.config, &b.weights, &mut b.state, gpu, t)?;
            noise[i * hidden..(i + 1) * hidden].copy_from_slice(&row[..hidden]);
        }
        let device = b.device_hidden_capture_enabled();
        let configured = hipfire_config::developer_var("HIPFIRE_GLIMMER_CTX_CAP")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|v| *v > 0)
            .unwrap_or(crate::drafter::GLIMMER_DRAFTER_CTX_CAP_DEFAULT);
        let mut ctx_cap = configured.min(b.drafter_ctx_capacity().unwrap_or(configured));
        let history_end = if device {
            if let Some(log) = b.state.target_hidden_log() {
                ctx_cap = ctx_cap.min(log.capacity_rows());
            }
            b.device_hidden_log_end()
        } else {
            b.host_capture_rows()
        };
        if history_end != Some(cur_pos) {
            return Err(format!(
                "glimmer-spec: target history end {history_end:?} != {cur_pos} (capture hole)"
            ));
        }
        let ctx_len = cur_pos.min(ctx_cap);
        let positions: Vec<i32> = ((cur_pos - ctx_len) as i32..(cur_pos + block) as i32).collect();
        let MuseGlimmerBundle {
            config,
            weights,
            state,
            drafter,
            target_hidden_host,
            ..
        } = b;
        let d = drafter.as_mut().ok_or("no Glimmer drafter")?;
        if device {
            let log = state
                .target_hidden_log()
                .ok_or("glimmer-spec: device hidden log missing")?;
            crate::drafter::glimmer_drafter_forward_device(
                gpu,
                &d.config,
                &d.weights,
                &mut d.scratch,
                &noise,
                log,
                &positions,
                block,
                ctx_len,
            )?;
        } else {
            let row = d.config.num_extract() * d.config.hidden;
            let rows = target_hidden_host.len() / row;
            let suffix = &target_hidden_host[(rows - ctx_len) * row..];
            crate::drafter::glimmer_drafter_forward(
                gpu,
                &d.config,
                &d.weights,
                &mut d.scratch,
                &noise,
                suffix,
                &positions,
                block,
                ctx_len,
            )?;
        }
        let n = (block - 1) * hidden;
        let rows = gpu
            .alloc_tensor(&[n], rdna_compute::DType::F32)
            .map_err(|e| format!("glimmer drafter hidden alloc: {e:?}"))?;
        let picks = gpu
            .hip
            .memcpy_dtod_at(&rows.buf, 0, &d.scratch.x.buf, hidden * 4, n * 4)
            .map_err(|e| format!("glimmer drafter hidden copy: {e:?}"))
            .and_then(|()| {
                crate::forward::glimmer_lm_head_picks(
                    gpu,
                    config,
                    weights,
                    &rows,
                    block - 1,
                    &state.logits,
                    &state.logits_batch,
                    &state.argmax_batch,
                    None,
                )
            });
        gpu.free_tensor(rows).ok();
        picks
    }

    /// Verify `block` at `cur_pos` with the drafter's capture; the target's
    /// per-row picks, and with `logits` its row-major rows.
    fn verify(
        &self,
        gpu: &mut Gpu,
        b: &mut MuseGlimmerBundle,
        block: &[u32],
        cur_pos: usize,
        logits: Option<&mut Vec<f32>>,
    ) -> Result<Vec<u32>, String> {
        let pos = cur_pos as u32;
        if b.device_hidden_capture_enabled() {
            crate::forward::verify_block_with_device_capture(
                &b.config,
                &b.weights,
                &mut b.state,
                gpu,
                block,
                pos,
                logits,
            )
        } else {
            let taps = glimmer_tap_layers(b.config.n_layers);
            crate::forward::verify_block_with_capture(
                &b.config,
                &b.weights,
                &mut b.state,
                gpu,
                block,
                pos,
                &taps,
                &mut b.target_hidden_host,
                logits,
            )
        }
    }

    /// One speculative window on `seed` at `cur_pos`, at most `max_emit`
    /// tokens.
    fn window(
        &mut self,
        gpu: &mut Gpu,
        b: &mut MuseGlimmerBundle,
        cur_pos: usize,
        seed: u32,
        max_emit: usize,
    ) -> Result<SpecStep, String> {
        let t0 = Instant::now();
        let block = self.block;
        let drafts = self.draft(gpu, b, seed, cur_pos, block)?;
        let mut verify_block = Vec::with_capacity(block);
        verify_block.push(seed);
        verify_block.extend_from_slice(&drafts);
        let (accept, bonus) = if self.greedy() {
            let picks = self.verify(gpu, b, &verify_block, cur_pos, None)?;
            let a = accept_greedy_prefix(&drafts, &picks, None).accepted;
            (a, picks[a.min(picks.len() - 1)])
        } else {
            let mut logits = Vec::new();
            self.verify(gpu, b, &verify_block, cur_pos, Some(&mut logits))?;
            hipfire_runtime::spec_sampling::naive_sample_chain(
                &logits,
                &drafts,
                b.config.vocab_size,
                self.cfg.temp,
                self.cfg.top_p,
                self.top_k(),
                &mut self.chain_rng,
            )
        };
        // As the legacy loop, a window past the emit cap verifies its whole
        // block (the drafter's width is fixed) and keeps only the rows of
        // what it emits; the rest of the provisional rows are dropped.
        let mut emit: Vec<u32> = drafts[..accept].to_vec();
        emit.push(bonus);
        let full = emit.len() <= max_emit;
        emit.truncate(max_emit);
        let keep = emit.len();
        if b.device_hidden_capture_enabled() {
            crate::forward::commit_device_verify_capture(&mut b.state, gpu, keep)?;
        }
        b.rewind_session_to(cur_pos + keep)?;
        let eligible = full && emit.len() < max_emit && b.state.n_tokens < b.state.max_seq;
        let timed = eligible && self.guard.enabled() && !self.guard.is_retired();
        if timed {
            gpu.hip
                .device_synchronize()
                .map_err(|e| format!("glimmer profit guard sync: {e:?}"))?;
        }
        self.windowed(accept, timed.then(|| (t0.elapsed().as_nanos(), keep)));
        let next_seed = *emit.last().expect("a window emits its bonus");
        Ok(SpecStep::new(emit, next_seed, drafts.len(), accept))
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
    /// window now that the request continues (the legacy loop breaks on a
    /// stop before it observes), and may ask for its probe; a window that
    /// would cross the cache, or a retired guard, decodes one AR step.
    fn next_step(&mut self, position: usize, max_seq: usize) -> NextStep {
        if let Some((spec_ns, keep)) = self.unobserved.take() {
            if self.guard.observe_full_window(spec_ns, keep) != GlimmerProfitProbeKind::None {
                return NextStep::Probe;
            }
        }
        let past_cap = position + self.block > max_seq;
        if past_cap || self.guard.is_retired() {
            NextStep::Ar { greedy: past_cap }
        } else {
            NextStep::Window
        }
    }

    /// The request ended: its last window is never observed.
    fn end_request(&mut self) {
        self.unobserved = None;
    }
}

/// The work of one [`GlimmerDflash`] step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NextStep {
    /// The guard's probe: the last window's bonus once (greedy, as the legacy
    /// probe); the step emits the target's next pick.
    Probe,
    /// One capture-aware AR step (greedy past the cache, else the request's mode).
    Ar {
        greedy: bool,
    },
    Window,
}

impl Speculator for GlimmerDflash {
    fn name(&self) -> &'static str {
        "dflash"
    }

    /// The legacy prefill: continue the live state at `prefill_start` or
    /// start cold, prefill with the drafter's capture, and pick the first
    /// token greedily (both modes).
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
        let b = bundle(target)?;
        b.begin_turn(if cache_hit { prefill_start } else { 0 })?;
        let start = prefill_start as u32;
        let logits = if b.device_hidden_capture_enabled() {
            crate::forward::prefill_with_device_capture(
                &b.config,
                &b.weights,
                &mut b.state,
                gpu,
                prefill_tokens,
                start,
            )
        } else {
            let taps = glimmer_tap_layers(b.config.n_layers);
            crate::forward::prefill_with_capture(
                &b.config,
                &b.weights,
                &mut b.state,
                gpu,
                prefill_tokens,
                start,
                &taps,
                &mut b.target_hidden_host,
            )
        };
        match logits {
            Ok(logits) => Ok(PrefillOutcome::Ready {
                first_token: host_argmax(&logits),
            }),
            Err(e) => {
                crate::forward::abort_device_capture_stage(&mut b.state);
                Err(format!("muse_glimmer prefill failed: {e}"))
            }
        }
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
        let b = bundle(target)?;
        if b.state.n_tokens != position {
            return Err(format!(
                "glimmer-spec: window at {position}, target at {}",
                b.state.n_tokens
            ));
        }
        let result = match self.next_step(position, b.state.max_seq) {
            NextStep::Probe => {
                let t_probe = Instant::now();
                self.ar_forward(gpu, b, seed, true).and_then(|next| {
                    gpu.hip
                        .device_synchronize()
                        .map_err(|e| format!("glimmer profit probe sync: {e:?}"))?;
                    self.guard.observe_probe(t_probe.elapsed().as_nanos());
                    Ok(SpecStep::new([next], next, 0, 0))
                })
            }
            NextStep::Ar { greedy } => self
                .ar_forward(gpu, b, seed, greedy)
                .map(|next| SpecStep::new([next], next, 0, 0)),
            NextStep::Window => self.window(gpu, b, position, seed, max_emit),
        };
        if result.is_err() {
            crate::forward::abort_device_capture_stage(&mut b.state);
        }
        result
    }

    /// Forced tokens and the terminal flush run through the capture-aware
    /// decode, so the drafter's history keeps one row per position.
    fn on_forced_advance(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        tokens: &[u32],
        start_pos: usize,
        _abort: &dyn Fn() -> bool,
    ) -> Result<bool, String> {
        self.end_request();
        let b = bundle(target)?;
        if b.state.n_tokens != start_pos {
            return Err(format!(
                "glimmer-spec: advance at {start_pos}, target at {}",
                b.state.n_tokens
            ));
        }
        for &token in tokens {
            self.ar_forward(gpu, b, token, true)?;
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
        bundle(target)?.rewind_session_to(window_start + consumed.len())?;
        Ok(true)
    }

    /// The drafter's history lives on the bundle; the target's reset clears it.
    fn reset(&mut self, _gpu: &mut Gpu) -> Result<(), String> {
        Ok(())
    }

    fn block_size(&self) -> usize {
        self.block
    }

    fn ctx_capacity(&self) -> usize {
        self.ctx_capacity
    }

    /// The drafter's weights and scratch belong to the bundle.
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

    /// The request's sampling, its seeded RNGs, a fresh profit guard and
    /// window count.
    fn configure_request(&mut self, cfg: SpecRequestConfig) {
        self.cfg = cfg;
        self.chain_rng = cfg.rng_seed;
        self.gpu_rng = (first_xorshift(cfg.rng_seed) as u32) | 1;
        self.guard = GlimmerSpecProfitGuard::new(self.guard_on);
        self.unobserved = None;
        self.windows = 0;
        self.accepted = 0;
    }

    /// The legacy speculation fields: `cycles` and `tau` (with the free
    /// bonus token) over the verified windows, and the guard's fields.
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

/// The first draw of the legacy loop's host RNG
/// (`deepseek4::sampling::Xorshift::new(seed).next_u64()`), which seeds its
/// device sampler.
fn first_xorshift(seed: u64) -> u64 {
    let mut x = if seed == 0 {
        0x9E37_79B9_7F4A_7C15
    } else {
        seed
    };
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The legacy sequence of a guarded request (HIPF-1373 S1/S2): the
    /// guard observes a window only at the next step, a probe and a retired
    /// AR step are not windows, and a terminal window is never observed.
    #[test]
    fn probes_and_retired_steps_are_not_windows() {
        let mut d = GlimmerDflash::new(16, 4096, true);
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
        let mut d = GlimmerDflash::new(16, 4096, true);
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
