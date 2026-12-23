// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Closed-loop dynamic prompt chunk budget controller for continuous batching.
//!
//! Two-layer controller that adapts prefill chunk width `P` to live workload
//! pressure (`k` active decode lanes vs `1 + Q` waiting prompts) and measured
//! GPU/model latency without hardware-specific tables:
//!
//! 1. **Online affine cost model**: every tick follows
//!    `T(P, k) ~= T_0(k) + c * P`, calibrated via EWMA from observed decode-only
//!    ticks (`observe_decode`) and prefill / mixed ticks (`observe_prefill`).
//! 2. **Workload-adaptive budget law**: computes decode-to-prefill pressure
//!    `rho = k / (1 + Q)`. When `rho <= 1.0`, returns `operator_cap` (respecting
//!    `serve.max_batch_tokens`). When `rho > 1.0`, interpolates an effective ITL
//!    limit `B_eff(rho) = B_slo + (B_max - B_slo) * ((4 / rho - 1) / 3).clamp(0, 1)`
//!    (giving `B_slo` at `rho >= 4` and `B_slo + (B_max - B_slo) / 3` at `rho = 2`),
//!    solves for `P` on the family's exact grid, enforces a roofline efficiency
//!    floor (`P >= ceil_grid(T_0 / c)`), applies `+/-10 ms` hysteresis, and
//!    always clamps to `operator_cap`.

const MAX_TRACKED_LANES: usize = 65;
const EWMA_ALPHA: f64 = 0.25;
const MIXED_T0_PRIOR_MULT: f64 = 1.35;
const SEP_T0_PRIOR_MULT: f64 = 1.25;
const MIN_SLOPE_MS_PER_ROW: f64 = 0.05;
const HYSTERESIS_MS: f64 = 10.0;
const COLD_PROBE_ROWS: usize = 192;

/// Live workload and capability query for one prefill tick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BudgetQuery {
    /// Active decode lanes competing with this prompt chunk.
    pub active_lanes: usize,
    /// Additional prompts waiting in the scheduler queue behind the resident one.
    pub queued_prompts: usize,
    /// Whether this tick will run prefill and lanes in one mixed forward.
    pub mixed: bool,
    /// Configured `serve.target_itl_ms` (`0` disables dynamic ITL capping).
    pub target_itl_ms: u64,
    /// Explicit upper bound (`serve.max_batch_tokens`).
    pub operator_cap: usize,
    /// Exact-grid alignment step declared by the model family (e.g. 64 rows).
    pub grid_step: usize,
    /// Natural uncapped chunk width declared by the model family (e.g. 256 rows).
    pub max_chunk: usize,
}

/// Online affine latency estimator and dynamic prompt chunk budget controller.
/// Lives on [`crate::scheduler::ContinuousBatchScheduler`] for one loaded model.
#[derive(Clone, Debug)]
pub struct PromptBudget {
    t_dec_ms: [Option<f64>; MAX_TRACKED_LANES],
    t0_mixed_ms: [Option<f64>; MAX_TRACKED_LANES],
    t0_sep_ms: [Option<f64>; MAX_TRACKED_LANES],
    c_ms_per_row: Option<f64>,
    last_sample: Option<(bool, usize, usize, f64)>,
    last_decision: Option<(usize, usize, bool, usize)>,
}

impl Default for PromptBudget {
    fn default() -> Self {
        Self::new()
    }
}

impl PromptBudget {
    pub fn new() -> Self {
        Self {
            t_dec_ms: [None; MAX_TRACKED_LANES],
            t0_mixed_ms: [None; MAX_TRACKED_LANES],
            t0_sep_ms: [None; MAX_TRACKED_LANES],
            c_ms_per_row: None,
            last_sample: None,
            last_decision: None,
        }
    }

    /// Record a decode-only lane step wall time (`k` active lanes, milliseconds).
    pub fn observe_decode(&mut self, active_lanes: usize, elapsed_ms: f64) {
        if active_lanes == 0 || !elapsed_ms.is_finite() || elapsed_ms <= 0.0 {
            return;
        }
        let slot = active_lanes.min(MAX_TRACKED_LANES - 1);
        ewma_update(&mut self.t_dec_ms[slot], elapsed_ms);
    }

    /// Record a prefill or mixed prefill+lanes chunk wall time.
    pub fn observe_prefill(
        &mut self,
        mixed: bool,
        active_lanes: usize,
        rows: usize,
        elapsed_ms: f64,
        grid_step: usize,
    ) {
        let step = grid_step.max(1);
        if rows < step || !elapsed_ms.is_finite() || elapsed_ms <= 0.0 {
            return;
        }
        let slot = active_lanes.min(MAX_TRACKED_LANES - 1);
        let t0_prior = self.t0_estimate(mixed, slot);

        // Two-point linear refinement when two distinct chunk widths ran at the
        // same `(mixed, active_lanes)`.
        if let Some((prev_mixed, prev_k, prev_rows, prev_ms)) = self.last_sample {
            if prev_mixed == mixed && prev_k == slot && rows.abs_diff(prev_rows) >= step {
                let d_rows = rows as f64 - prev_rows as f64;
                let slope = (elapsed_ms - prev_ms) / d_rows;
                let intercept = elapsed_ms - slope * rows as f64;
                let max_t0 = elapsed_ms.min(prev_ms) * 0.85;
                if slope >= MIN_SLOPE_MS_PER_ROW
                    && slope.is_finite()
                    && intercept >= 0.0
                    && intercept <= max_t0
                {
                    let target = if mixed {
                        &mut self.t0_mixed_ms[slot]
                    } else {
                        &mut self.t0_sep_ms[slot]
                    };
                    ewma_update(target, intercept);
                    ewma_update(&mut self.c_ms_per_row, slope);
                    self.last_sample = Some((mixed, slot, rows, elapsed_ms));
                    return;
                }
            }
        }

        let c_obs = ((elapsed_ms - t0_prior) / rows as f64).max(MIN_SLOPE_MS_PER_ROW);
        ewma_update(&mut self.c_ms_per_row, c_obs);
        self.last_sample = Some((mixed, slot, rows, elapsed_ms));
    }

    /// Choose the prompt row budget for this tick.
    pub fn choose(&mut self, q: BudgetQuery) -> usize {
        let op_cap = q.operator_cap.max(1);
        if q.target_itl_ms == 0 || q.active_lanes == 0 {
            self.last_decision = None;
            return op_cap;
        }
        let rho = q.active_lanes as f64 / (1 + q.queued_prompts) as f64;
        if rho <= 1.0 {
            self.last_decision = None;
            return op_cap;
        }

        let step = q.grid_step.max(1);
        let max_chunk = q.max_chunk.max(step);
        let ceiling = max_chunk.min(op_cap);
        if ceiling < step {
            self.last_decision = Some((q.active_lanes, q.queued_prompts, q.mixed, ceiling));
            return ceiling;
        }

        let Some(c) = self.c_ms_per_row else {
            // Generic routes use their full operator limit until calibrated;
            // Gemma keeps its conservative 192-row probe on the 64-row grid.
            let probe = if step == 1 {
                ceiling
            } else {
                snap_grid_floor(COLD_PROBE_ROWS.min(ceiling) as f64, step).min(ceiling)
            };
            self.last_decision = Some((q.active_lanes, q.queued_prompts, q.mixed, probe));
            return probe.max(1);
        };

        let slot = q.active_lanes.min(MAX_TRACKED_LANES - 1);
        let fixed_ms = self.effective_fixed_ms(q.mixed, slot);
        let b_slo = q.target_itl_ms as f64;
        let b_max = (b_slo + 100.0).max(320.0);
        // Smooth relaxation: exact `B_slo` at `rho >= 4`, rising toward `B_max`
        // as `rho -> 1` (e.g. `rho = 2` -> `B_slo + (B_max - B_slo) / 3`).
        let weight = ((4.0 / rho - 1.0) / 3.0).clamp(0.0, 1.0);
        let b_eff = b_slo + (b_max - b_slo) * weight;

        let p_raw = ((b_eff - fixed_ms) / c).max(0.0);
        let p_grid = snap_grid_floor(p_raw, step);
        // Roofline efficiency floor: keep linear prefill compute >= fixed
        // per-forward overhead (`c * P >= fixed_ms`), clamped to `max_chunk`.
        let p_floor = snap_grid_ceil(fixed_ms / c, step).min(max_chunk);
        let mut chosen = p_grid.max(p_floor).min(max_chunk);

        // Apply +/-10 ms hysteresis when workload `(k, Q, mixed)` is unchanged
        // so single-tick timing jitter does not chatter across adjacent steps.
        if let Some((prev_k, prev_q, prev_mixed, prev_p)) = self.last_decision {
            if prev_k == q.active_lanes
                && prev_q == q.queued_prompts
                && prev_mixed == q.mixed
                && prev_p != chosen
                && prev_p >= p_floor
                && prev_p <= max_chunk
            {
                let pred_prev = fixed_ms + c * prev_p as f64;
                // The largest fitting width nearly always touches the target
                // on a fine grid. Test headroom for the first step instead.
                let pred_next = pred_prev + c * step as f64;
                let keep_prev = (prev_p > chosen && pred_prev <= b_eff + HYSTERESIS_MS)
                    || (prev_p < chosen && pred_next > b_eff - HYSTERESIS_MS);
                if keep_prev {
                    chosen = prev_p;
                }
            }
        }

        let final_cap = chosen.min(op_cap).max(1);
        self.last_decision = Some((q.active_lanes, q.queued_prompts, q.mixed, final_cap));
        final_cap
    }

    /// Estimated per-row prefill slope (ms/row), if calibrated.
    pub fn slope_ms_per_row(&self) -> Option<f64> {
        self.c_ms_per_row
    }

    /// Estimated fixed tick overhead (ms) felt by `k` active lanes.
    /// Both `mixed == true` and `mixed == false` observe the full synchronous
    /// tick wall time (`prefill_with_lanes`, or `prefill` + `step_lanes`), so
    /// `t0_estimate` directly represents the tick intercept `T_0(k)`.
    pub fn effective_fixed_ms(&self, mixed: bool, k: usize) -> f64 {
        let slot = k.min(MAX_TRACKED_LANES - 1);
        self.t0_estimate(mixed, slot)
    }

    fn t_dec_estimate(&self, k: usize) -> f64 {
        if let Some(v) = self.t_dec_ms[k] {
            return v;
        }
        // Interpolate from the nearest measured lane count if available.
        let mut best: Option<(usize, f64)> = None;
        for (idx, val) in self.t_dec_ms.iter().enumerate().skip(1) {
            if let Some(v) = *val {
                if best.is_none_or(|(bi, _)| idx.abs_diff(k) < bi.abs_diff(k)) {
                    best = Some((idx, v));
                }
            }
        }
        if let Some((bi, bv)) = best {
            // Decode time is affine in active lanes (`~base + per_lane * k`).
            let scale = (1.0 + 0.25 * k as f64) / (1.0 + 0.25 * bi as f64);
            (bv * scale).max(5.0)
        } else {
            25.0 + 6.5 * k as f64
        }
    }

    fn t0_estimate(&self, mixed: bool, k: usize) -> f64 {
        if mixed {
            self.t0_mixed_ms[k].unwrap_or_else(|| self.t_dec_estimate(k) * MIXED_T0_PRIOR_MULT)
        } else {
            self.t0_sep_ms[k].unwrap_or_else(|| self.t_dec_estimate(k) * SEP_T0_PRIOR_MULT)
        }
    }
}

fn ewma_update(slot: &mut Option<f64>, sample: f64) {
    *slot = Some(match *slot {
        Some(prev) => prev * (1.0 - EWMA_ALPHA) + sample * EWMA_ALPHA,
        None => sample,
    });
}

fn snap_grid_floor(rows: f64, step: usize) -> usize {
    if rows <= 0.0 || !rows.is_finite() {
        return step;
    }
    let units = (rows / step as f64).floor() as usize;
    units.saturating_mul(step).max(step)
}

fn snap_grid_ceil(rows: f64, step: usize) -> usize {
    if rows <= 0.0 || !rows.is_finite() {
        return step;
    }
    let units = (rows / step as f64).ceil() as usize;
    units.saturating_mul(step).max(step)
}

#[cfg(test)]
mod tests {
    use super::{BudgetQuery, PromptBudget};

    fn query(k: usize, q: usize) -> BudgetQuery {
        BudgetQuery {
            active_lanes: k,
            queued_prompts: q,
            mixed: true,
            target_itl_ms: 220,
            operator_cap: 4096,
            grid_step: 64,
            max_chunk: 256,
        }
    }

    fn generic_query(operator_cap: usize) -> BudgetQuery {
        BudgetQuery {
            mixed: false,
            operator_cap,
            grid_step: 1,
            max_chunk: operator_cap,
            ..query(4, 0)
        }
    }

    #[test]
    fn tiny_generic_chunks_are_calibrated() {
        let mut b = PromptBudget::new();
        let q = generic_query(8);

        assert_eq!(b.choose(q), 8);
        b.observe_decode(4, 4.0);
        b.observe_prefill(false, 4, 8, 9.0, 1);
        assert_eq!(b.slope_ms_per_row(), Some(0.5));
    }

    #[test]
    fn wide_generic_chunks_use_operator_limit_and_grow_past_256() {
        let mut b = PromptBudget::new();
        let q = generic_query(1024);

        assert_eq!(b.choose(q), 1024);
        b.observe_prefill(false, 4, 512, 120.0, 1);
        assert_eq!(b.choose(q), 1024);
    }

    #[test]
    fn calibrates_halo_gemma4_and_adapts_across_workloads() {
        let mut b = PromptBudget::new();
        // Pre-arrival decode phase measures 4-lane decode at 51.0 ms.
        for _ in 0..8 {
            b.observe_decode(4, 51.0);
        }
        // Cold start probe runs 192 rows -> 244.4 ms.
        assert_eq!(b.choose(query(4, 0)), 192);
        b.observe_prefill(true, 4, 192, 244.4, 64);

        // Tick 2 at k=4, Q=0 (rho=4 -> B_eff=220 ms): drops cleanly to 128.
        assert_eq!(b.choose(query(4, 0)), 128);
        b.observe_prefill(true, 4, 128, 186.5, 64);

        // Two-point calibration locks onto ~0.905 ms/row and ~70.7 ms intercept.
        let slope = b.slope_ms_per_row().unwrap();
        assert!((slope - 0.91).abs() < 0.05, "slope={slope}");
        let fixed = b.effective_fixed_ms(true, 4);
        assert!((fixed - 70.0).abs() < 5.0, "fixed={fixed}");

        // Solo prompt (k=0) and 2-prompt burst P2 (k=1, Q=0) return operator_cap (4096).
        assert_eq!(b.choose(query(0, 0)), 4096);
        assert_eq!(b.choose(query(1, 0)), 4096);

        // Light decode (k=2, Q=0 -> rho=2, B_eff=253.3 ms) picks 192.
        b.observe_decode(2, 36.6);
        assert_eq!(b.choose(query(2, 0)), 192);

        // Heavy decode + 1 queued prompt (k=4, Q=1 -> rho=2, B_eff=253.3 ms)
        // widens back from 128 to 192.
        assert_eq!(b.choose(query(4, 1)), 192);

        // Heavy decode + 3 queued prompts (k=4, Q=3 -> rho=1) returns operator_cap.
        assert_eq!(b.choose(query(4, 3)), 4096);

        // Heavy decode alone (k=4, Q=0 -> rho=4, B_eff=220 ms) returns to 128.
        assert_eq!(b.choose(query(4, 0)), 128);
    }

    #[test]
    fn fast_model_stays_uncapped_at_256() {
        let mut b = PromptBudget::new();
        b.observe_decode(4, 15.0);
        b.observe_prefill(true, 4, 192, 77.6, 64); // T0~20, c~0.30
        assert_eq!(b.choose(query(4, 0)), 256);
        assert_eq!(b.choose(query(8, 0)), 256);
    }

    #[test]
    fn long_context_steps_down_respecting_roofline_floor() {
        let mut b = PromptBudget::new();
        // Long context (16k): T0=85 ms, c=1.35 ms/row (roofline floor = ceil_64(63.0) = 64).
        b.observe_decode(4, 63.0); // prior T0 = 85.05
        b.observe_prefill(true, 4, 192, 85.0 + 1.35 * 192.0, 64);
        assert_eq!(b.choose(query(2, 0)), 128);
        assert_eq!(b.choose(query(4, 0)), 64);

        // Short context with high fixed overhead (T0=95, c=0.95): roofline floor
        // ceil_64(100) = 128 prevents collapsing to 64 even with tight SLO.
        let mut b2 = PromptBudget::new();
        b2.observe_decode(4, 70.0); // prior T0 = 94.5
        b2.observe_prefill(true, 4, 192, 94.5 + 0.95 * 192.0, 64);
        let mut tight = query(4, 0);
        tight.target_itl_ms = 180;
        assert_eq!(b2.choose(tight), 128);
    }

    #[test]
    fn hysteresis_prevents_boundary_chatter_downward_and_upward() {
        let mut b = PromptBudget::new();
        // Downward hysteresis: T0=69, c=0.95 -> 192 rows predicts 251.4 ms (< 253.3 ms).
        b.observe_decode(4, 51.1);
        b.observe_prefill(true, 4, 192, 69.0 + 0.95 * 192.0, 64);
        assert_eq!(b.choose(query(4, 1)), 192);

        // Tiny +4 ms jitter raises predicted 192-row time to ~255 ms (< 253.3 + 10 ms):
        // hysteresis holds 192 instead of flapping down to 128.
        b.observe_prefill(true, 4, 192, 69.0 + 0.95 * 192.0 + 4.0, 64);
        assert_eq!(b.choose(query(4, 1)), 192);

        // Upward hysteresis (kills M5): start at 128 for (k=4, Q=1, B_eff=253.33 ms).
        let mut up = PromptBudget::new();
        up.observe_decode(4, 50.0); // prior T0 = 67.5 ms
        up.observe_prefill(true, 4, 128, 67.5 + 1.00 * 128.0, 64); // 192 -> 259.5 > 253.33
        assert_eq!(up.choose(query(4, 1)), 128);
        // Drop slope slightly so 192 rows predicts ~248.5 ms, which is under B_eff (253.33)
        // but above B_eff - 10 ms (243.33): upward hysteresis must hold 128.
        for _ in 0..8 {
            up.observe_prefill(true, 4, 128, 67.5 + 0.943 * 128.0, 64);
        }
        assert_eq!(up.choose(query(4, 1)), 128);
        // Drop slope further so 192 rows predicts ~230 ms (< B_eff - 10 ms): now widens to 192.
        for _ in 0..16 {
            up.observe_prefill(true, 4, 128, 67.5 + 0.84 * 128.0, 64);
        }
        assert_eq!(up.choose(query(4, 1)), 192);
    }

    #[test]
    fn two_point_calibration_shifts_intercept_away_from_prior() {
        let mut b = PromptBudget::new();
        // Prior T0 = 1.35 * 50.0 = 67.5 ms. True model: T(P) = 102.0 + 1.0 * P (+34.5 ms intercept).
        b.observe_decode(4, 50.0);
        b.observe_prefill(true, 4, 128, 102.0 + 1.0 * 128.0, 64);
        b.observe_prefill(true, 4, 256, 102.0 + 1.0 * 256.0, 64);
        let fixed = b.effective_fixed_ms(true, 4);
        assert!(
            fixed > 95.0,
            "two-point calibration must move intercept toward 102 ms, got {fixed}"
        );
        let slope = b.slope_ms_per_row().unwrap();
        assert!(
            (slope - 1.0).abs() < 0.25,
            "two-point calibration must refine slope toward 1.0, got {slope}"
        );
    }

    #[test]
    fn operator_cap_and_zero_target_itl_override_cleanly() {
        let mut b = PromptBudget::new();
        b.observe_decode(4, 15.0);
        b.observe_prefill(true, 4, 192, 77.6, 64);

        // Explicit max_batch_tokens=128 clamps fast model for every (k, Q),
        // including k=0, rho <= 1 (k=1, Q=0 and k=4, Q=3), and target_itl_ms=0.
        for (k, q, target) in [
            (0, 0, 220),
            (1, 0, 220),
            (1, 0, 0),
            (4, 3, 220),
            (4, 0, 220),
            (4, 0, 0),
        ] {
            let mut capped = query(k, q);
            capped.target_itl_ms = target;
            capped.operator_cap = 128;
            assert_eq!(
                b.choose(capped),
                128,
                "operator_cap=128 must apply for k={k}, Q={q}, target={target}"
            );
        }

        // target_itl_ms=0 disables dynamic ITL capping and honors operator_cap.
        let mut off = query(4, 0);
        off.target_itl_ms = 0;
        assert_eq!(b.choose(off), 4096);
    }

    #[test]
    fn cold_probe_never_exceeds_operator_cap_below_grid_step() {
        let mut b = PromptBudget::new();
        let mut q = query(4, 0);
        q.operator_cap = 32;
        q.grid_step = 64;
        assert_eq!(b.choose(q), 32);
    }
}
