// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! Hidden-conditioned speculative decode (EAGLE) on runtime draft rounds
//! (HIPF-917 F2b).
//!
//! A family declares its draft head as an [`EagleProgram`]: the step program
//! of one draft step over any number of rows, and the bindings of the target
//! forwards that a window uses. The runtime owns everything else in
//! [`EagleDrafter`]: the draft rounds, the window composition (draft,
//! singleton verify, accept, commit), the request's draft state and the
//! policy of a sampled request. One drafter is the request's [`MtpDrafter`]
//! (the singleton route of the legacy and the engine loop). Its forks are
//! the [`LaneDrafter`]s of the engine window lanes. In a shared window epoch,
//! [`draft_lanes`] drafts the blocks of all lanes in one round over the lane
//! arenas, so each draft step reads the head's weights once for all lanes.
//!
//! A window at `position` holds the pending seed (emitted, not yet in the
//! KV) and the target's post-norm hidden of `position - 1`, the hidden that
//! predicted it. The drafter drafts `k` tokens at the constant query
//! position `position`; one batched verify writes `[seed, drafts..]` at
//! `position..` and returns per-row argmax (greedy) or per-row logits
//! (sampled or penalized requests, logprobs) and post-norm hidden; the accept
//! rule commits the accepted drafts plus the bonus. The target KV is
//! position-indexed, so rejected rows need no rollback: the next verify
//! overwrites them.
//!
//! Sampled and penalized requests verify by SpecInfer naive sampling: drafts
//! stay the draft head's argmax, verify row `i` draws one token with the AR
//! producer's sampler (`sampler::sample_cpu` and its process-wide RNG,
//! penalized against `suffix_W(prompt ‖ emitted ‖ drafts[..i])`), and a
//! draft is accepted iff it equals its row's draw. Every emitted token is one
//! AR draw in AR's order, so the output follows the AR distribution.

use crate::lane_store::{LaneDrafter, WindowCapture};
use crate::llama::{argmax, reset_cpu_sampler_rng, sample_top_k_p};
use crate::mesh_family::{LaneSlots, LaneWindow};
use crate::sampler::{sample_cpu, SamplerConfig};
use crate::spec::{
    accept_greedy_prefix, MtpDrafter, MtpWindow, PrefillOutcome, SpecGrammar, SpecRequestConfig,
    SpecTarget, Speculator,
};
use crate::spec_sampling::{accept_naive_prefix, naive_target_sampler, PenaltyHistory};
use rdna_compute::{DType, Gpu, GpuTensor};
use std::sync::{Arc, Mutex};

/// The target KV that a draft round attends.
#[derive(Clone, Copy)]
pub enum EagleKv<'a> {
    /// The target's resident caches (one row).
    Resident,
    /// The engine lanes' lane-major arenas: row `r` attends the caches of
    /// lane `rows[r].lane`.
    Lanes(&'a LaneSlots),
}

/// One row of a draft round.
pub struct EagleRow<'a> {
    /// The lane whose caches the row attends under [`EagleKv::Lanes`].
    pub lane: usize,
    /// The round's constant query position: the pending seed's.
    pub position: usize,
    /// The target's last forward wrote the row at `position` (a verify row
    /// past the accepted prefix), so the round attends it. Otherwise that row
    /// is stale and the round attends through `position - 1`.
    pub row_cached: bool,
    /// The first step's conditioning hidden, `[conditioning_dim]` F32.
    pub hidden: &'a GpuTensor,
}

/// A family's EAGLE draft head as a declared program, and the target
/// bindings that a window uses. The family binds weights, scratch and
/// caches; the runtime ([`EagleDrafter`]) sequences the rounds and windows.
pub trait EagleProgram: Send {
    /// Width of the conditioning hidden: the target's post-norm hidden.
    fn conditioning_dim(&self) -> usize;
    /// Stage a draft round of `rows` on `kv`.
    fn begin(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        kv: EagleKv<'_>,
        rows: &[EagleRow<'_>],
    ) -> Result<(), String>;
    /// One draft step of the staged rows: row `r` drafts from `prev[r]`,
    /// and its next step reads the hidden this step leaves. Returns one
    /// draft token for each row.
    fn step(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        kv: EagleKv<'_>,
        prev: &[u32],
    ) -> Result<Vec<u32>, String>;
    /// Prefill `prompt` from `start` on the target. Returns the last row's
    /// logits, or `None` when `abort` stopped the prefill.
    fn prefill(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        prompt: &[u32],
        start: usize,
        abort: &dyn Fn() -> bool,
    ) -> Result<Option<Vec<f32>>, String>;
    /// One target decode row of `token` at `position`. Returns its logits.
    fn decode(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        token: u32,
        position: usize,
    ) -> Result<Vec<f32>, String>;
    /// Forward `tokens` from `start` on the target (a forced advance).
    fn advance(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        tokens: &[u32],
        start: usize,
    ) -> Result<(), String>;
    /// The singleton verify of `block` at `position`: the post-norm rows
    /// into `hidden`, the per-row argmax into `picks`, the per-row logits
    /// into `rows`.
    #[allow(clippy::too_many_arguments)]
    fn verify(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        block: &[u32],
        position: usize,
        hidden: &GpuTensor,
        picks: Option<&mut Vec<u32>>,
        rows: Option<&mut Vec<f32>>,
    ) -> Result<(), String>;
    /// Copy the target's post-norm hidden of its last forward row to `dst`.
    fn target_hidden(
        &self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        dst: &GpuTensor,
    ) -> Result<(), String>;
    /// The rows that the target's caches hold.
    fn target_position(&self, target: &mut dyn SpecTarget) -> Result<usize, String>;
    /// Keep the target's first `rows` rows. The next forward overwrites the
    /// rows after them.
    fn truncate_target(&self, target: &mut dyn SpecTarget, rows: usize) -> Result<(), String>;
    fn free(self: Box<Self>, gpu: &mut Gpu);
}

/// The target policy of a sampled or penalized request: the sampler that the
/// family's AR producer draws every token with, and the penalty history that
/// it sees there (prompt ‖ generated).
// ponytail: naive acceptance (argmax drafts); Leviathan with the draft head's
// distribution as `q` would accept more drafts at temp > 0.
struct TargetPolicy {
    sampler: SamplerConfig,
    history: PenaltyHistory,
    /// The request's prompt is in `history` (its first prefill sets it).
    prompt_set: bool,
    /// Penalized copy of the row being drawn.
    scratch: Vec<f32>,
}

impl TargetPolicy {
    fn new(cfg: &SpecRequestConfig) -> Self {
        // The AR producer's per-request seeding of the shared sampler RNG.
        reset_cpu_sampler_rng(cfg.rng_seed as u32);
        Self {
            sampler: naive_target_sampler(cfg),
            history: PenaltyHistory::new(cfg.penalty_window()),
            prompt_set: false,
            scratch: Vec::new(),
        }
    }

    /// One AR draw from `row` penalized by `history`.
    fn draw(sampler: &SamplerConfig, scratch: &mut Vec<f32>, row: &[f32], history: &[u32]) -> u32 {
        if history.is_empty() {
            // No penalty stage: `sample_cpu` would not touch the row.
            return sample_top_k_p(
                row,
                sampler.temperature,
                sampler.top_p,
                sampler.top_k,
                sampler.min_p,
            );
        }
        scratch.clear();
        scratch.extend_from_slice(row);
        sample_cpu(scratch, history, sampler)
    }

    /// The prefill's first token. `prompt` is the full rendered prompt (on a
    /// realign it also replays the emitted tokens, which AR's history holds).
    fn draw_prefill(&mut self, row: &[f32], prompt: &[u32]) -> u32 {
        if !self.prompt_set {
            self.history.set_prompt(prompt);
            self.prompt_set = true;
        }
        let tail = &prompt[prompt.len().saturating_sub(self.history.window())..];
        Self::draw(&self.sampler, &mut self.scratch, row, tail)
    }

    /// Verify row `index`'s token, penalized by history row `index`.
    fn draw_row(&mut self, row: &[f32], index: usize) -> u32 {
        Self::draw(
            &self.sampler,
            &mut self.scratch,
            row,
            self.history.row(index),
        )
    }
}

/// The program and the per-window buffers. Every round restages the
/// program's scratch, so the request drafter and the engine's window lanes
/// share one copy ([`EagleDrafter::fork`]); their rounds run one at a time.
struct EagleCore {
    program: Box<dyn EagleProgram>,
    /// Per-row post-norm hidden of a singleton verify block, `[(k + 1) · dim]`.
    verify_hidden: GpuTensor,
}

/// The runtime's EAGLE drafter: one request's draft state over a shared
/// [`EagleProgram`].
pub struct EagleDrafter {
    core: Arc<Mutex<EagleCore>>,
    dim: usize,
    /// Target post-norm hidden of the position before the pending seed.
    pending_hidden: GpuTensor,
    /// The target's last forward wrote the pending seed's row (a verify row
    /// past the accepted prefix), so the next round attends it.
    seed_row_cached: bool,
    k: usize,
    ctx_capacity: usize,
    vocab: usize,
    /// The request's target policy when it samples (`temp > 1e-6`) or
    /// penalizes; `None` verifies by greedy argmax.
    policy: Option<TargetPolicy>,
    /// The request asked for logprobs: `rows` backs `token_logits`.
    logprobs: bool,
    /// Host target logits `[n · vocab]` behind the last emission: the prefill
    /// row, a `k = 0` decode row, or a window's verify rows.
    rows: Vec<f32>,
}

fn lock(core: &Mutex<EagleCore>) -> Result<std::sync::MutexGuard<'_, EagleCore>, String> {
    core.lock()
        .map_err(|_| "eagle drafter: a panicked round poisoned the drafter".into())
}

/// One draft round: `k` steps from `seeds` over `rows`. Returns the block
/// `[seed, drafts..]` of each row.
fn draft_round(
    program: &mut dyn EagleProgram,
    gpu: &mut Gpu,
    target: &mut dyn SpecTarget,
    kv: EagleKv<'_>,
    rows: &[EagleRow<'_>],
    seeds: &[u32],
    k: usize,
) -> Result<Vec<Vec<u32>>, String> {
    program.begin(gpu, target, kv, rows)?;
    let mut blocks: Vec<Vec<u32>> = seeds
        .iter()
        .map(|&seed| {
            let mut block = Vec::with_capacity(k + 1);
            block.push(seed);
            block
        })
        .collect();
    let mut prev = seeds.to_vec();
    for _ in 0..k {
        prev = program.step(gpu, target, kv, &prev)?;
        if prev.len() != seeds.len() {
            return Err(format!(
                "eagle draft step returned {} tokens for {} rows",
                prev.len(),
                seeds.len()
            ));
        }
        for (block, &token) in blocks.iter_mut().zip(&prev) {
            block.push(token);
        }
    }
    Ok(blocks)
}

impl EagleDrafter {
    /// A drafter over `program`, drafting `draft_len` tokens per window, for
    /// a target of `ctx_capacity` rows and `vocab` logits. Frees `program`
    /// when it fails.
    pub fn new(
        gpu: &mut Gpu,
        program: Box<dyn EagleProgram>,
        draft_len: usize,
        ctx_capacity: usize,
        vocab: usize,
    ) -> Result<Self, String> {
        let dim = program.conditioning_dim();
        let hidden = gpu.zeros(&[dim], DType::F32).and_then(|pending| {
            match gpu.zeros(&[(draft_len + 1) * dim], DType::F32) {
                Ok(verify) => Ok((pending, verify)),
                Err(e) => {
                    let _ = gpu.free_tensor(pending);
                    Err(e)
                }
            }
        });
        let (pending_hidden, verify_hidden) = match hidden {
            Ok(v) => v,
            Err(e) => {
                program.free(gpu);
                return Err(format!("eagle drafter: hidden buffers: {e:?}"));
            }
        };
        Ok(Self {
            core: Arc::new(Mutex::new(EagleCore {
                program,
                verify_hidden,
            })),
            dim,
            pending_hidden,
            seed_row_cached: false,
            k: draft_len,
            ctx_capacity,
            vocab,
            policy: None,
            logprobs: false,
            rows: Vec::new(),
        })
    }

    /// A greedy drafter for one engine window lane: this drafter's program,
    /// a conditioning hidden of its own.
    pub fn fork(&self, gpu: &mut Gpu) -> Result<Self, String> {
        let pending_hidden = gpu
            .zeros(&[self.dim], DType::F32)
            .map_err(|e| format!("eagle drafter: lane hidden: {e:?}"))?;
        Ok(Self {
            core: Arc::clone(&self.core),
            dim: self.dim,
            pending_hidden,
            seed_row_cached: false,
            k: self.k,
            ctx_capacity: self.ctx_capacity,
            vocab: self.vocab,
            policy: None,
            logprobs: false,
            rows: Vec::new(),
        })
    }

    /// Take over `from`'s window state (the request moves into this fork's
    /// lane): its conditioning hidden and whether its seed row is cached.
    fn adopt_window(&mut self, gpu: &mut Gpu, from: &Self) -> Result<(), String> {
        if !Arc::ptr_eq(&self.core, &from.core) {
            return Err("eagle drafter: the lane forks another drafter".into());
        }
        if from.policy.is_some() || from.logprobs {
            return Err("eagle drafter: a window lane verifies greedy windows only".into());
        }
        self.seed_row_cached = from.seed_row_cached;
        gpu.hip
            .memcpy_dtod_at(
                &self.pending_hidden.buf,
                0,
                &from.pending_hidden.buf,
                0,
                self.dim * 4,
            )
            .map_err(|e| format!("eagle drafter: lane hidden copy: {e:?}"))
    }

    /// Free this drafter's buffers; the last fork frees the shared core.
    fn free_gpu(self, gpu: &mut Gpu) {
        let _ = gpu.free_tensor(self.pending_hidden);
        if let Some(core) = Arc::into_inner(self.core).and_then(|core| core.into_inner().ok()) {
            let _ = gpu.free_tensor(core.verify_hidden);
            core.program.free(gpu);
        }
    }

    /// The target's post-norm hidden of its last processed position becomes
    /// the pending seed's conditioning hidden; the seed's row is not cached.
    fn take_target_hidden(
        &mut self,
        gpu: &mut Gpu,
        program: &dyn EagleProgram,
        target: &mut dyn SpecTarget,
    ) -> Result<(), String> {
        self.seed_row_cached = false;
        program.target_hidden(gpu, target, &self.pending_hidden)
    }

    /// Keep a single-row emission's logits for `token_logits`.
    fn keep_row(&mut self, logits: Vec<f32>) {
        if self.logprobs {
            self.rows = logits;
        }
    }

    /// The round row of this drafter's pending window at `position`.
    fn row(&self, lane: usize, position: usize) -> EagleRow<'_> {
        EagleRow {
            lane,
            position,
            row_cached: self.seed_row_cached,
            hidden: &self.pending_hidden,
        }
    }
}

/// The window of one engine lane in a shared draft round.
pub struct EagleLane<'a> {
    pub drafter: &'a EagleDrafter,
    pub lane: usize,
    pub position: usize,
    pub seed: u32,
    pub k: usize,
}

/// Draft the blocks `[seed, drafts..]` of every lane in one round over the
/// lane arenas `slots` (K4). Each step reads the head's weights once for all
/// lanes; the rows differ from the lanes' singleton rounds only by batched
/// arithmetic. A lane with a smaller `k` drops its extra drafts.
pub fn draft_lanes(
    gpu: &mut Gpu,
    target: &mut dyn SpecTarget,
    slots: &LaneSlots,
    lanes: &[EagleLane<'_>],
) -> Result<Vec<Vec<u32>>, String> {
    plan_lane_round(
        lanes,
        |l| (&l.drafter.core, l.k),
        |k| {
            let rows: Vec<EagleRow<'_>> = lanes
                .iter()
                .map(|l| l.drafter.row(l.lane, l.position))
                .collect();
            let seeds: Vec<u32> = lanes.iter().map(|l| l.seed).collect();
            let mut core = lock(&lanes[0].drafter.core)?;
            draft_round(
                &mut *core.program,
                gpu,
                target,
                EagleKv::Lanes(slots),
                &rows,
                &seeds,
                k,
            )
        },
    )
}

/// The plan of a shared round over `lanes` (`lane` gives each lane's core
/// and `k`): every lane forks one core, `round` drafts the largest `k`, and
/// each block keeps its lane's `k + 1` tokens. `round` runs only for a
/// non-empty set of lanes.
fn plan_lane_round<L, C>(
    lanes: &[L],
    lane: impl Fn(&L) -> (&Arc<C>, usize),
    round: impl FnOnce(usize) -> Result<Vec<Vec<u32>>, String>,
) -> Result<Vec<Vec<u32>>, String> {
    let Some(first) = lanes.first() else {
        return Ok(Vec::new());
    };
    let core = lane(first).0;
    if lanes.iter().any(|l| !Arc::ptr_eq(lane(l).0, core)) {
        return Err("eagle drafter: the lanes fork different drafters".into());
    }
    let k = lanes.iter().map(|l| lane(l).1).max().unwrap_or(0);
    let mut blocks = round(k)?;
    for (block, l) in blocks.iter_mut().zip(lanes) {
        block.truncate(lane(l).1 + 1);
    }
    Ok(blocks)
}

/// The EAGLE drafter of `spec` (an `MtpSpeculator<EagleDrafter>`).
pub(crate) fn eagle(spec: &mut dyn Speculator) -> Result<&mut EagleDrafter, String> {
    spec.drafter_any_mut()
        .and_then(|any| any.downcast_mut())
        .ok_or_else(|| "expected an EAGLE drafter".into())
}

impl LaneDrafter for EagleDrafter {
    fn park(
        &mut self,
        gpu: &mut Gpu,
        from: &mut dyn Speculator,
        _emitted: &[u32],
        _position: usize,
    ) -> Result<(), String> {
        self.adopt_window(gpu, eagle(from)?)
    }

    fn unpark(&mut self, gpu: &mut Gpu, to: &mut dyn Speculator) -> Result<(), String> {
        eagle(to)?.adopt_window(gpu, self)
    }

    fn cached_seed(&self) -> bool {
        self.seed_row_cached
    }

    fn capture(&self) -> WindowCapture {
        WindowCapture::Hidden { dim: self.dim }
    }

    fn max_drafts(&self) -> usize {
        self.k
    }

    fn draft(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        position: usize,
        seed: u32,
        k: usize,
    ) -> Result<Vec<u32>, String> {
        let mut core = lock(&self.core)?;
        let row = self.row(0, position);
        let mut blocks = draft_round(
            &mut *core.program,
            gpu,
            target,
            EagleKv::Resident,
            &[row],
            &[seed],
            k,
        )?;
        blocks
            .pop()
            .ok_or_else(|| "eagle draft round lost its row".into())
    }

    fn singleton(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        position: usize,
        seed: u32,
        k: usize,
    ) -> Result<LaneWindow, String> {
        let eos = target.eos_token();
        let window = self.mtp_step(gpu, target, position, seed, &[], k, eos, None)?;
        Ok(LaneWindow {
            committed: window.committed,
            accepted: window.accepted,
            ar: false,
        })
    }

    fn free(self: Box<Self>, gpu: &mut Gpu) {
        self.free_gpu(gpu);
    }

    /// The last committed token stays pending, conditioned on the verify
    /// hidden of the row before it; its own row is cached when the block
    /// verified past it.
    fn commit(
        &mut self,
        gpu: &mut Gpu,
        tokens: &[u32],
        block_len: usize,
        hidden: Option<&GpuTensor>,
    ) -> Result<(), String> {
        let hidden = hidden.ok_or("EAGLE needs post-norm verify rows")?;
        let dim = self.dim;
        let committed = tokens.len();
        self.seed_row_cached = committed < block_len;
        let row = hidden.sub_offset((committed - 1) * dim, dim);
        gpu.hip
            .memcpy_dtod_at(&self.pending_hidden.buf, 0, &row.buf, 0, dim * 4)
            .map_err(|e| format!("eagle drafter: capture verify hidden: {e:?}"))
    }

    fn eagle(&self) -> Option<&EagleDrafter> {
        Some(self)
    }
}

impl MtpDrafter for EagleDrafter {
    fn mtp_prefill(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        prompt_tokens: &[u32],
        _fill_tokens: &[u32],
        start_pos: usize,
        _cache_hit: bool,
        abort: &dyn Fn() -> bool,
    ) -> Result<PrefillOutcome, String> {
        let core = Arc::clone(&self.core);
        let mut core = lock(&core)?;
        let Some(logits) = core
            .program
            .prefill(gpu, target, prompt_tokens, start_pos, abort)?
        else {
            // As every speculative target does on a cancelled prefill.
            target.reset_recurrent(gpu)?;
            return Ok(PrefillOutcome::Aborted);
        };
        self.take_target_hidden(gpu, &*core.program, target)?;
        let first_token = match self.policy.as_mut() {
            None => argmax(&logits),
            Some(policy) => policy.draw_prefill(&logits, prompt_tokens),
        };
        self.keep_row(logits);
        Ok(PrefillOutcome::Ready { first_token })
    }

    fn mtp_step(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        position: usize,
        seed: u32,
        emitted: &[u32],
        k: usize,
        eos: u32,
        _grammar: Option<&mut dyn SpecGrammar>,
    ) -> Result<MtpWindow, String> {
        let core = Arc::clone(&self.core);
        let mut core = lock(&core)?;
        let at = core.program.target_position(target)?;
        if at != position {
            return Err(format!(
                "eagle drafter: window at {position} but the target is at {at}"
            ));
        }
        if let Some(policy) = self.policy.as_mut() {
            policy.history.begin_window(emitted);
        }
        if k == 0 {
            // The seed alone: one ordinary decode step.
            let logits = core.program.decode(gpu, target, seed, position)?;
            self.take_target_hidden(gpu, &*core.program, target)?;
            let token = match self.policy.as_mut() {
                None => argmax(&logits),
                Some(policy) => policy.draw_row(&logits, 0),
            };
            self.keep_row(logits);
            return Ok(MtpWindow {
                committed: vec![token],
                accepted: 0,
                drafts_generated: 0,
            });
        }
        let k = k.min(self.k);
        let EagleCore {
            program,
            verify_hidden,
        } = &mut *core;
        let block = draft_round(
            &mut **program,
            gpu,
            target,
            EagleKv::Resident,
            &[self.row(0, position)],
            &[seed],
            k,
        )?
        .pop()
        .ok_or("eagle draft round lost its row")?;
        let hidden = verify_hidden.sub_offset(0, block.len() * self.dim);
        let mut picks = Vec::with_capacity(block.len());
        let greedy = self.policy.is_none();
        let want_rows = !greedy || self.logprobs;
        program.verify(
            gpu,
            target,
            &block,
            position,
            &hidden,
            greedy.then_some(&mut picks),
            want_rows.then_some(&mut self.rows),
        )?;
        let accept = match self.policy.as_mut() {
            None => accept_greedy_prefix(&block[1..], &picks, Some(eos)),
            Some(policy) => {
                for &draft in &block[1..] {
                    policy.history.push_draft(draft);
                }
                let (vocab, rows) = (self.vocab, &self.rows);
                accept_naive_prefix(&block[1..], Some(eos), |row| {
                    Ok(policy.draw_row(&rows[row * vocab..(row + 1) * vocab], row))
                })?
            }
        };
        // The seed and every committed token but the last are in the KV; the
        // last stays pending, conditioned on the hidden of the row before it.
        program.truncate_target(target, position + accept.committed.len())?;
        self.commit(gpu, &accept.committed, block.len(), Some(&hidden))?;
        Ok(MtpWindow {
            committed: accept.committed,
            accepted: accept.accepted,
            drafts_generated: k,
        })
    }

    fn mtp_forced_advance(
        &mut self,
        gpu: &mut Gpu,
        target: &mut dyn SpecTarget,
        tokens: &[u32],
        start_pos: usize,
        _abort: &dyn Fn() -> bool,
    ) -> Result<bool, String> {
        if !tokens.is_empty() {
            let core = Arc::clone(&self.core);
            let mut core = lock(&core)?;
            core.program.advance(gpu, target, tokens, start_pos)?;
            self.take_target_hidden(gpu, &*core.program, target)?;
        }
        Ok(true)
    }

    fn mtp_reset(&mut self, _gpu: &mut Gpu) -> Result<(), String> {
        // Stateless between windows: prefill restages the conditioning hidden.
        Ok(())
    }

    fn mtp_free(self: Box<Self>, gpu: &mut Gpu) {
        (*self).free_gpu(gpu);
    }

    fn k(&self) -> usize {
        self.k
    }

    fn ctx_capacity(&self) -> usize {
        self.ctx_capacity
    }

    fn requires_greedy(&self) -> bool {
        false
    }

    fn configure_request(&mut self, cfg: SpecRequestConfig) {
        self.logprobs = cfg.logprobs;
        self.policy = (cfg.temp > 1e-6 || cfg.penalties_active()).then(|| TargetPolicy::new(&cfg));
    }

    fn token_logits(&self, index: usize) -> Option<&[f32]> {
        if !self.logprobs {
            return None;
        }
        self.rows.get(index * self.vocab..(index + 1) * self.vocab)
    }

    fn name(&self) -> &'static str {
        "eagle"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Plan a round over `lanes` (core, `k`) with a round that drafts `k`
    /// tokens for every lane. Returns the round's `k` and each block's length.
    fn plan(lanes: &[(Arc<u8>, usize)]) -> Result<(usize, Vec<usize>), String> {
        let mut ran = None;
        let blocks = plan_lane_round(
            lanes,
            |l| (&l.0, l.1),
            |k| {
                ran = Some(k);
                Ok(vec![vec![0; k + 1]; lanes.len()])
            },
        )?;
        Ok((
            ran.expect("round ran"),
            blocks.iter().map(Vec::len).collect(),
        ))
    }

    // The GPU half of a shared round stays outside the CPU tests: whether the
    // lane store takes the shared round at all (`LaneStore::draft_all`
    // returns `None` for per-lane rounds, HIPF-1521 mutant R4) shows only in
    // the speed ABBA of the lane gate.
    #[test]
    fn a_lane_round_drafts_the_largest_k_and_trims_each_lane() {
        let core = Arc::new(0u8);
        let lanes = [(core.clone(), 1), (core.clone(), 3), (core, 0)];
        assert_eq!(plan(&lanes), Ok((3, vec![2, 4, 1])));
        let none: &[(Arc<u8>, usize)] = &[];
        let blocks = plan_lane_round(none, |l| (&l.0, l.1), |_| unreachable!("no round"));
        assert_eq!(blocks, Ok(Vec::new()));
    }

    #[test]
    fn a_lane_round_refuses_lanes_of_different_drafters() {
        let core = Arc::new(0u8);
        let lanes = [(core.clone(), 2), (core, 2), (Arc::new(0u8), 2)];
        let err = plan(&lanes).unwrap_err();
        assert!(err.contains("different drafters"), "{err}");
    }
}
