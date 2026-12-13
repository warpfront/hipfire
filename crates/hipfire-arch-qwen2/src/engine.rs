// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! Shared G12 engine-loop family ([`MeshFamily`]) and multi-lane decode
//! ([`MeshLanes`]) core for Qwen2-text architectures: Qwen2 (`arch_id = 7`) and
//! dots-ocr (`arch_id = 8`).
//!
//! `Qwen2State` owns F32 KV buffers (`Vec<GpuTensor>`) with no captured graph,
//! so `park`, `unpark` and exact one-row lane steps swap KV vectors in O(1)
//! without copying KV bytes. Shared multi-lane decode epochs run one batched
//! forward over all active lanes (`qwen2::forward_lane_rows`), reading every
//! linear weight once per epoch.

use crate::carrier::Qwen2Bundle;
use crate::qwen2::{self, Qwen2Config, Qwen2LaneScratch, Qwen2State, Qwen2Weights};
use hipfire_config::LaneRowExact;
use hipfire_dispatch::pipeline::step_graph::{OpId, StepGraph};
use hipfire_runtime::mesh_family::{
    dense_kv_step_graph, DecodeOut, EpochHead, EpochInput, LanePick, LaneTransferError, MeshFamily,
    MeshLanes,
};
use hipfire_runtime::mesh_split::PlannedCollective;
use hipfire_runtime::multi_gpu::executor::{
    BoundaryIo, ForwardEpoch, MeshCheckpointId, MeshCheckpointKey, MeshRoute, MeshStepBindings,
    Result,
};
use hipfire_runtime::multi_gpu::Gpus;
use hipfire_runtime::spec::Speculator;
use hipfire_runtime::weight_manifest::{StateEntry, StateKind, WeightEntry};
use rdna_compute::{DType, Gpu, GpuTensor};

/// Per-token prefill chunk size for sequential-prefill Qwen2 so client aborts
/// land promptly during long prompts without breaking parity with `forward_step`.
const QWEN2_SEQ_PREFILL_CHUNK: usize = 32;

/// The one band of a one-owner mesh: device 0.
pub fn device(gpus: &mut Gpus) -> Result<&mut Gpu> {
    match gpus.devices.as_mut_slice() {
        [gpu] => Ok(gpu),
        _ => Err("a Qwen2 engine load runs on a one-owner mesh".into()),
    }
}

/// Pure KV state manifest for a Qwen2 text decoder.
pub fn qwen2_state_manifest(cfg: &Qwen2Config) -> Vec<StateEntry> {
    (0..cfg.num_hidden_layers)
        .map(|layer| {
            StateEntry::new(
                StateKind::Kv {
                    quant: "f32".into(),
                },
                layer,
            )
        })
        .collect()
}

/// Declarative step graph for a Qwen2 text decoder.
pub fn qwen2_step_graph(
    label: &str,
    cfg: &Qwen2Config,
    head: bool,
    top1: bool,
) -> Result<StepGraph> {
    dense_kv_step_graph(
        label,
        cfg.num_hidden_layers,
        cfg.hidden_size,
        cfg.num_key_value_heads * cfg.head_dim,
        cfg.vocab_size,
        head,
        top1,
    )
}

struct Qwen2Lane {
    k_cache: Vec<GpuTensor>,
    v_cache: Vec<GpuTensor>,
    n_tokens: usize,
    live_tokens: Vec<u32>,
    live_image_hash: Option<u64>,
    turn_start: usize,
    tag: Option<u64>,
}

/// Staged engine lanes for Qwen2 / dots-ocr.
pub struct Qwen2Lanes {
    lanes: Vec<Qwen2Lane>,
    scratch: Qwen2LaneScratch,
    sampled: bool,
    mixed: bool,
    exact: LaneRowExact,
}

impl Qwen2Lanes {
    pub fn free_gpu(self, gpu: &mut Gpu) {
        for lane in self.lanes {
            for t in lane.k_cache {
                let _ = gpu.free_tensor(t);
            }
            for t in lane.v_cache {
                let _ = gpu.free_tensor(t);
            }
        }
        self.scratch.free_gpu(gpu);
    }
}

pub fn lanes_exact(mixed: bool, sampled: bool, exact: LaneRowExact) -> bool {
    !mixed || exact == LaneRowExact::GreedySeeded || (exact == LaneRowExact::Greedy && !sampled)
}

/// Shared engine state embedded by both [`Qwen2Bundle`] and `DotsOcrBundle`.
pub struct Qwen2EngineState {
    pub mesh_state: Vec<StateEntry>,
    pub live_tokens: Vec<u32>,
    pub live_image_hash: Option<u64>,
    /// Reused prefix length of the current resident turn, carried into
    /// `lane.turn_start` on `park` so a mid-decode cancel can rewind to the
    /// prior turn boundary.
    pub resident_turn_start: usize,
    pub lanes: Option<Qwen2Lanes>,
    /// True when prefill epochs use `forward_prefill_batch_embeds` (dots-ocr),
    /// false when prefill epochs use per-token `forward_step` (qwen2 parity).
    pub batched_prefill: bool,
}

impl Qwen2EngineState {
    pub fn new(cfg: &Qwen2Config, batched_prefill: bool) -> Self {
        Self {
            mesh_state: qwen2_state_manifest(cfg),
            live_tokens: Vec::new(),
            live_image_hash: None,
            resident_turn_start: 0,
            lanes: None,
            batched_prefill,
        }
    }

    pub fn reset_live(&mut self) {
        self.live_tokens.clear();
        self.live_image_hash = None;
        self.resident_turn_start = 0;
    }

    pub fn free_gpu(self, gpu: &mut Gpu) {
        if let Some(lanes) = self.lanes {
            lanes.free_gpu(gpu);
        }
    }

    pub fn engine_lanes_sampled(&self) -> Option<bool> {
        self.lanes.as_ref().map(|s| s.sampled)
    }

    pub fn engine_lanes_exact(&self) -> Option<bool> {
        self.lanes
            .as_ref()
            .map(|s| lanes_exact(s.mixed, s.sampled, s.exact))
    }

    pub fn lane_capacity(&self) -> usize {
        self.lanes.as_ref().map_or(0, |s| s.lanes.len())
    }

    pub fn free_lanes(&self) -> usize {
        self.lanes
            .as_ref()
            .map_or(0, |s| s.lanes.iter().filter(|l| l.tag.is_none()).count())
    }

    /// Live prefix reuse matching `SessionDriver::live_start`:
    /// - Plain text (`image_hash.is_none()`): strict extension of the full
    ///   committed conversation (never partial prefix reuse across unrelated
    ///   prompts).
    /// - Image-conditioned (`image_hash.is_some()`): longest common prefix when
    ///   the image hash matches, leaving at least one prompt row to compute so
    ///   same-image follow-up prompts reuse the visual `<|imgpad|>` KV.
    pub fn live_prefix_len(
        &self,
        prompt: &[u32],
        image_hash: Option<u64>,
        next_pos: usize,
        cap: usize,
    ) -> usize {
        if self.live_image_hash != image_hash || self.live_tokens.is_empty() || prompt.len() <= 1 {
            return 0;
        }
        if image_hash.is_some() {
            let max_reuse = cap.min(prompt.len() - 1).min(next_pos);
            return self
                .live_tokens
                .iter()
                .zip(prompt.iter())
                .take(max_reuse)
                .take_while(|(a, b)| a == b)
                .count();
        }
        let end = self.live_tokens.len();
        if end > 0
            && end < prompt.len()
            && end <= cap
            && next_pos == end
            && prompt[..end] == self.live_tokens[..]
        {
            end
        } else {
            0
        }
    }

    /// Commit `consumed` as the live history; `next_pos` rewinds to it when a
    /// speculative turn that ended on EOS inside an accepted window ran past it.
    pub fn commit_live_prefix(
        &mut self,
        consumed: &[u32],
        image_hash: Option<u64>,
        next_pos: &mut usize,
    ) {
        if consumed.is_empty() {
            self.reset_live();
            return;
        }
        let keep = consumed.len().min(*next_pos);
        *next_pos = keep;
        self.live_tokens.clear();
        self.live_tokens.extend_from_slice(&consumed[..keep]);
        self.live_image_hash = image_hash;
    }

    pub fn begin_prompt(
        &mut self,
        state: &mut Qwen2State,
        prompt: &[u32],
        image_hash: Option<u64>,
        reused: usize,
    ) -> Result<()> {
        if reused >= prompt.len() {
            return Err(format!(
                "qwen2 prefill: reusing {reused} of {} prompt tokens leaves nothing to compute",
                prompt.len()
            ));
        }
        if reused == 0 {
            state.reset();
            self.live_tokens.clear();
            self.live_image_hash = image_hash;
            self.resident_turn_start = 0;
            return Ok(());
        }
        if self.live_image_hash != image_hash
            || reused > self.live_tokens.len()
            || reused > state.next_pos
            || self.live_tokens[..reused] != prompt[..reused]
        {
            return Err(format!(
                "qwen2 prefill: cannot reuse {reused} tokens from live state at {}",
                state.next_pos
            ));
        }
        state.next_pos = reused;
        self.live_tokens.truncate(reused);
        self.resident_turn_start = reused;
        Ok(())
    }

    pub fn uses_batched_prefill(&self) -> bool {
        self.batched_prefill
            || self
                .lanes
                .as_ref()
                .is_some_and(|l| l.exact == LaneRowExact::Off)
    }

    pub fn next_prompt_rows(&self, state: &Qwen2State, prompt: &[u32]) -> usize {
        let rem = prompt.len().saturating_sub(state.next_pos);
        if self.uses_batched_prefill() {
            rem
        } else {
            rem.min(QWEN2_SEQ_PREFILL_CHUNK)
        }
    }

    pub fn stage_lanes(
        &mut self,
        gpu: &mut Gpu,
        cfg: &Qwen2Config,
        weights: &Qwen2Weights,
        state: &Qwen2State,
        n: usize,
        sampled: bool,
    ) -> Result<()> {
        if self.lanes.is_some() {
            return Err("qwen2 engine lanes are already staged".into());
        }
        if n < 2 || n > 64 {
            return Err(format!("qwen2 engine lanes: lane count {n} outside 2..=64"));
        }
        let scratch = Qwen2LaneScratch::new(gpu, cfg, weights, n)
            .map_err(|e| format!("qwen2 lane scratch: {e:?}"))?;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let mut lanes: Vec<Qwen2Lane> = Vec::with_capacity(n);
        for _ in 0..n {
            let mut k_cache = Vec::with_capacity(cfg.num_hidden_layers);
            let mut v_cache = Vec::with_capacity(cfg.num_hidden_layers);
            let alloc = (|| -> hip_bridge::HipResult<()> {
                for _ in 0..cfg.num_hidden_layers {
                    k_cache.push(gpu.zeros(&[state.max_seq * kv_dim], DType::F32)?);
                    v_cache.push(gpu.zeros(&[state.max_seq * kv_dim], DType::F32)?);
                }
                Ok(())
            })();
            if let Err(e) = alloc {
                for t in k_cache.into_iter().chain(v_cache) {
                    let _ = gpu.free_tensor(t);
                }
                for l in lanes {
                    for t in l.k_cache.into_iter().chain(l.v_cache) {
                        let _ = gpu.free_tensor(t);
                    }
                }
                scratch.free_gpu(gpu);
                return Err(format!("qwen2 lane KV alloc: {e:?}"));
            }
            lanes.push(Qwen2Lane {
                k_cache,
                v_cache,
                n_tokens: 0,
                live_tokens: Vec::new(),
                live_image_hash: None,
                turn_start: 0,
                tag: None,
            });
        }
        let mixed = (2..=64).contains(&n);
        self.lanes = Some(Qwen2Lanes {
            lanes,
            scratch,
            sampled,
            mixed,
            exact: hipfire_config::qwen4_lane_row_exact(),
        });
        Ok(())
    }

    pub fn park(
        &mut self,
        state: &mut Qwen2State,
        tag: u64,
        prompt: &[u32],
        ran: &[u32],
    ) -> std::result::Result<(), LaneTransferError> {
        let position = prompt.len() + ran.len();
        if state.next_pos != position {
            return Err(LaneTransferError::Refused(format!(
                "qwen2 park: resident state sits at {}, not after its {position} tokens",
                state.next_pos
            )));
        }
        let staged = self
            .lanes
            .as_mut()
            .ok_or_else(|| LaneTransferError::Refused("no qwen2 engine lanes staged".into()))?;
        let lane = staged
            .lanes
            .iter_mut()
            .find(|l| l.tag.is_none())
            .ok_or_else(|| LaneTransferError::Refused("no free qwen2 engine lane".into()))?;
        std::mem::swap(&mut state.k_cache, &mut lane.k_cache);
        std::mem::swap(&mut state.v_cache, &mut lane.v_cache);
        lane.n_tokens = position;
        lane.live_tokens.clear();
        lane.live_tokens.extend_from_slice(prompt);
        lane.live_tokens.extend_from_slice(ran);
        lane.live_image_hash = self.live_image_hash;
        lane.turn_start = self.resident_turn_start;
        lane.tag = Some(tag);
        state.reset();
        self.reset_live();
        Ok(())
    }

    pub fn unpark(
        &mut self,
        state: &mut Qwen2State,
        tag: u64,
        tokens: &[u32],
    ) -> std::result::Result<(), LaneTransferError> {
        let staged = self
            .lanes
            .as_mut()
            .ok_or_else(|| LaneTransferError::Refused("no qwen2 engine lanes staged".into()))?;
        let lane = staged
            .lanes
            .iter_mut()
            .find(|l| l.tag == Some(tag))
            .ok_or_else(|| LaneTransferError::Refused(format!("no qwen2 lane holds {tag}")))?;
        let keep = tokens.len().min(lane.n_tokens);
        if lane.live_tokens.len() < keep || lane.live_tokens[..keep] != tokens[..keep] {
            return Err(LaneTransferError::Refused(format!(
                "qwen2 unpark: lane {tag} tokens do not match requested prefix"
            )));
        }
        std::mem::swap(&mut state.k_cache, &mut lane.k_cache);
        std::mem::swap(&mut state.v_cache, &mut lane.v_cache);
        state.next_pos = keep;
        self.live_tokens.clear();
        self.live_tokens.extend_from_slice(&tokens[..keep]);
        self.live_image_hash = lane.live_image_hash;
        self.resident_turn_start = 0;
        lane.tag = None;
        lane.n_tokens = 0;
        lane.live_tokens.clear();
        lane.live_image_hash = None;
        lane.turn_start = 0;
        Ok(())
    }

    pub fn rewind_point(&self, tag: u64) -> Option<usize> {
        let lane = self
            .lanes
            .as_ref()?
            .lanes
            .iter()
            .find(|l| l.tag == Some(tag))?;
        (lane.turn_start > 0).then_some(lane.turn_start)
    }

    pub fn mark_for(&self, ran: &[u32]) -> Option<usize> {
        hipfire_runtime::mesh_family::dense_turn_mark(self.resident_turn_start, ran)
    }

    pub fn free_lane(&mut self, tag: u64) {
        if let Some(lane) = self
            .lanes
            .as_mut()
            .and_then(|s| s.lanes.iter_mut().find(|l| l.tag == Some(tag)))
        {
            lane.tag = None;
            lane.n_tokens = 0;
            lane.live_tokens.clear();
            lane.live_image_hash = None;
            lane.turn_start = 0;
        }
    }

    pub fn step_lanes(
        &mut self,
        gpu: &mut Gpu,
        cfg: &Qwen2Config,
        weights: &Qwen2Weights,
        state: &mut Qwen2State,
        rows: &[(u64, u32, LanePick)],
    ) -> Result<Vec<DecodeOut>> {
        let staged = self.lanes.as_mut().ok_or("no qwen2 engine lanes staged")?;
        let lane_of = rows
            .iter()
            .map(|&(tag, ..)| {
                staged
                    .lanes
                    .iter()
                    .position(|l| l.tag == Some(tag))
                    .ok_or_else(|| format!("no qwen2 lane holds request {tag}"))
            })
            .collect::<Result<Vec<_>>>()?;
        let mode = staged.exact;
        let is_exact = |pick| match mode {
            LaneRowExact::Off => false,
            LaneRowExact::Greedy => pick != LanePick::SampledLogits,
            LaneRowExact::GreedySeeded => true,
        };
        let shared: Vec<usize> = (0..rows.len()).filter(|&i| !is_exact(rows[i].2)).collect();
        let mut outs: Vec<Option<DecodeOut>> = (0..rows.len()).map(|_| None).collect();

        if staged.mixed && shared.len() >= 2 {
            let tokens: Vec<u32> = shared.iter().map(|&i| rows[i].1).collect();
            let positions: Vec<usize> = shared
                .iter()
                .map(|&i| staged.lanes[lane_of[i]].n_tokens)
                .collect();
            let want_logits: Vec<bool> = shared
                .iter()
                .map(|&i| rows[i].2 != LanePick::Top1)
                .collect();
            let lane_caches: Vec<(&[GpuTensor], &[GpuTensor])> = shared
                .iter()
                .map(|&i| {
                    let l = &staged.lanes[lane_of[i]];
                    (l.k_cache.as_slice(), l.v_cache.as_slice())
                })
                .collect();
            let mixed_out = qwen2::forward_lane_rows(
                gpu,
                weights,
                cfg,
                state,
                &staged.scratch,
                &tokens,
                &positions,
                &lane_caches,
                &want_logits,
            )
            .map_err(|e| format!("qwen2 lane forward: {e:?}"))?;
            for (&i, out) in shared.iter().zip(mixed_out) {
                let lane = &mut staged.lanes[lane_of[i]];
                lane.n_tokens += 1;
                lane.live_tokens.push(rows[i].1);
                outs[i] = Some(out);
            }
        }

        for (i, &(_, token, pick)) in rows.iter().enumerate() {
            if outs[i].is_some() {
                continue;
            }
            let lane = &mut staged.lanes[lane_of[i]];
            let resident_pos = state.next_pos;
            std::mem::swap(&mut state.k_cache, &mut lane.k_cache);
            std::mem::swap(&mut state.v_cache, &mut lane.v_cache);
            state.next_pos = lane.n_tokens;
            let res = qwen2::forward_step(gpu, weights, cfg, state, token).and_then(|()| {
                if pick != LanePick::Top1 {
                    gpu.download_f32(&state.logits).map(DecodeOut::Logits)
                } else {
                    gpu.argmax_f32(&state.logits, cfg.vocab_size)
                        .map(DecodeOut::Top1)
                }
            });
            let advanced = state.next_pos;
            std::mem::swap(&mut state.k_cache, &mut lane.k_cache);
            std::mem::swap(&mut state.v_cache, &mut lane.v_cache);
            state.next_pos = resident_pos;
            let out = res.map_err(|e| format!("qwen2 lane one-row decode: {e:?}"))?;
            lane.n_tokens = advanced;
            lane.live_tokens.push(token);
            outs[i] = Some(out);
        }

        Ok(outs.into_iter().flatten().collect())
    }

    /// Run `run` with one-owner mesh bindings for a Qwen2 text decoder.
    /// `pending_embeds`, when present, supplies pre-built `[total_prompt × dim]`
    /// F32 embeddings (used by dots-ocr image prefill); slices for
    /// `[epoch.start_position .. epoch.start_position + rows]` are consumed.
    #[allow(clippy::too_many_arguments)]
    pub fn with_bindings(
        &mut self,
        cfg: &Qwen2Config,
        weights: &Qwen2Weights,
        state: &mut Qwen2State,
        pending_embeds: Option<&[f32]>,
        input: EpochInput<'_>,
        run: &mut dyn FnMut(&mut dyn MeshStepBindings) -> Result<()>,
    ) -> Result<()> {
        if input.device_token.is_some() {
            return Err("a Qwen2 decode epoch takes its token from the host".into());
        }
        run(&mut Qwen2EngineBindings {
            cfg,
            weights,
            state,
            engine: self,
            pending_embeds,
            tokens: input.tokens,
            head: input.head,
            prepared: None,
            ran: false,
        })
    }
}

const NO_MESH: &str = "the Qwen2 one-owner mesh keeps its session and rollback on the bundle";

struct Qwen2EngineBindings<'a> {
    cfg: &'a Qwen2Config,
    weights: &'a Qwen2Weights,
    state: &'a mut Qwen2State,
    engine: &'a mut Qwen2EngineState,
    pending_embeds: Option<&'a [f32]>,
    tokens: &'a [u32],
    head: Option<EpochHead<'a>>,
    prepared: Option<ForwardEpoch>,
    ran: bool,
}

impl Qwen2EngineBindings<'_> {
    fn require_prepared(&self, epoch: &ForwardEpoch) -> Result<()> {
        if self.prepared != Some(*epoch) {
            return Err("Qwen2 mesh epoch has not been prepared".into());
        }
        Ok(())
    }
}

impl MeshStepBindings for Qwen2EngineBindings<'_> {
    fn prepare_epoch(&mut self, epoch: &ForwardEpoch) -> Result<()> {
        self.prepared = None;
        let rows = epoch.actual_rows;
        let at = self.state.next_pos;
        if rows == 0
            || epoch.route_rows != rows
            || self.tokens.len() != rows
            || epoch.route == MeshRoute::Verify
            || (epoch.route == MeshRoute::Decode && rows != 1)
            || epoch.start_position != at
            || at + rows > self.state.max_seq
        {
            return Err(format!(
                "invalid Qwen2 mesh epoch: {:?} of {rows} rows at {} (state at {at}, capacity {})",
                epoch.route, epoch.start_position, self.state.max_seq
            ));
        }
        if self
            .tokens
            .iter()
            .any(|&tok| tok as usize >= self.cfg.vocab_size)
        {
            return Err("Qwen2 mesh token is outside the vocabulary".into());
        }
        self.ran = false;
        self.prepared = Some(*epoch);
        Ok(())
    }

    fn run_ops(
        &mut self,
        owner: usize,
        gpu: &mut Gpu,
        epoch: &ForwardEpoch,
        _ops: &[OpId],
    ) -> Result<()> {
        self.require_prepared(epoch)?;
        if owner != 0 || self.ran {
            return Err("the Qwen2 trunk runs once, on owner 0".into());
        }
        self.ran = true;
        let pos = epoch.start_position;
        let dim = self.cfg.hidden_size;
        match (epoch.route, self.tokens) {
            (MeshRoute::Decode, &[token]) => {
                qwen2::forward_step(gpu, self.weights, self.cfg, self.state, token)
                    .map_err(|e| format!("qwen2 decode forward: {e:?}"))?;
            }
            (_, tokens) => {
                if let Some(all_embeds) = self.pending_embeds {
                    let start = pos * dim;
                    let end = (pos + tokens.len()) * dim;
                    if end > all_embeds.len() {
                        return Err(format!(
                            "qwen2 pending embeds too short: need {end}, have {}",
                            all_embeds.len()
                        ));
                    }
                    qwen2::forward_prefill_batch_embeds(
                        gpu,
                        self.weights,
                        self.cfg,
                        self.state,
                        &all_embeds[start..end],
                    )
                    .map_err(|e| format!("qwen2 prefill batch embeds: {e:?}"))?;
                } else if self.engine.uses_batched_prefill() {
                    let mut embeds = vec![0f32; tokens.len() * dim];
                    for (i, &tok) in tokens.iter().enumerate() {
                        let row =
                            qwen2::embed_token_row(gpu, self.weights, self.cfg, self.state, tok)
                                .map_err(|e| format!("qwen2 embed lookup: {e:?}"))?;
                        embeds[i * dim..(i + 1) * dim].copy_from_slice(&row);
                    }
                    qwen2::forward_prefill_batch_embeds(
                        gpu,
                        self.weights,
                        self.cfg,
                        self.state,
                        &embeds,
                    )
                    .map_err(|e| format!("qwen2 prefill batch: {e:?}"))?;
                } else {
                    for &tok in tokens {
                        qwen2::forward_step(gpu, self.weights, self.cfg, self.state, tok)
                            .map_err(|e| format!("qwen2 prefill step: {e:?}"))?;
                    }
                }
            }
        }
        if let Some(head) = self.head {
            let vocab = self.cfg.vocab_size;
            if let Some(top1) = head.top1 {
                gpu.argmax_f32_batched(&self.state.logits, top1, vocab, 1)
                    .map_err(|e| format!("qwen2 mesh head argmax: {e:?}"))?;
            } else {
                gpu.memcpy_dtod_auto(&head.logits.buf, &self.state.logits.buf, vocab * 4)
                    .map_err(|e| format!("qwen2 mesh head logits: {e:?}"))?;
            }
        }
        Ok(())
    }

    fn boundary(
        &self,
        _owner: usize,
        _collective: &PlannedCollective,
        _epoch: &ForwardEpoch,
    ) -> Result<BoundaryIo<'_>> {
        Err("a Qwen2 one-owner mesh has no band boundary".into())
    }

    fn apply_rank_marks(&mut self, owner: usize, epoch: &ForwardEpoch) -> Result<()> {
        self.require_prepared(epoch)?;
        if owner != 0 || !self.ran {
            return Err("Qwen2 mesh marks before its trunk ran".into());
        }
        if self.state.next_pos != epoch.start_position + epoch.actual_rows {
            return Err("Qwen2 mesh state did not advance by the epoch's rows".into());
        }
        Ok(())
    }

    fn admits_prefix_repair(&self) -> bool {
        false
    }

    fn repair_prefix_rank(
        &mut self,
        _owner: usize,
        _gpu: &mut Gpu,
        _epoch: &ForwardEpoch,
        _keep: usize,
        _tokens: &[u32],
    ) -> Result<()> {
        Err(format!("prefix repair: {NO_MESH}"))
    }

    fn capture_session_rank(
        &mut self,
        _owner: usize,
        _gpu: &mut Gpu,
        _epoch: &ForwardEpoch,
    ) -> Result<MeshCheckpointId> {
        Err(format!("session capture: {NO_MESH}"))
    }

    fn probe_session_rank(
        &mut self,
        _owner: usize,
        _epoch: &ForwardEpoch,
        _piece: MeshCheckpointId,
    ) -> Result<()> {
        Err(format!("session restore: {NO_MESH}"))
    }

    fn restore_session_rank(
        &mut self,
        _owner: usize,
        _gpu: &mut Gpu,
        _epoch: &ForwardEpoch,
        _checkpoint: MeshCheckpointId,
    ) -> Result<()> {
        Err(format!("session restore: {NO_MESH}"))
    }

    fn reset_rank(&mut self, owner: usize, _gpu: &mut Gpu, _epoch: &ForwardEpoch) -> Result<()> {
        if owner != 0 {
            return Err("unknown Qwen2 mesh rank".into());
        }
        self.prepared = None;
        self.state.reset();
        self.engine.reset_live();
        Ok(())
    }

    fn checkpoint_rank(
        &mut self,
        _owner: usize,
        _gpu: &mut Gpu,
        _key: &MeshCheckpointKey,
    ) -> Result<MeshCheckpointId> {
        Err(format!("checkpoint: {NO_MESH}"))
    }

    fn restore_rank(
        &mut self,
        _owner: usize,
        _gpu: &mut Gpu,
        _key: &MeshCheckpointKey,
        _ticket: MeshCheckpointId,
    ) -> Result<()> {
        Err(format!("checkpoint restore: {NO_MESH}"))
    }

    fn validate_finalize_rank(
        &mut self,
        _owner: usize,
        _key: &MeshCheckpointKey,
        _ticket: MeshCheckpointId,
    ) -> Result<()> {
        Err(format!("checkpoint finalize: {NO_MESH}"))
    }

    fn finalize_rank(
        &mut self,
        _owner: usize,
        _key: &MeshCheckpointKey,
        _ticket: MeshCheckpointId,
    ) {
    }
}

impl Qwen2Bundle {
    pub fn stage_engine_lanes(
        &mut self,
        gpu: &mut Gpu,
        n: usize,
        sampled: bool,
        _drafter: Option<&mut dyn Speculator>,
    ) -> Result<()> {
        self.engine
            .stage_lanes(gpu, &self.config, &self.weights, &self.state, n, sampled)
    }

    pub fn engine_lanes_sampled(&self) -> Option<bool> {
        self.engine.engine_lanes_sampled()
    }

    pub fn engine_lanes_exact(&self) -> Option<bool> {
        self.engine.engine_lanes_exact()
    }
}

impl MeshFamily for Qwen2Bundle {
    fn step_graph(&self, head: bool, top1: bool) -> Result<StepGraph> {
        qwen2_step_graph("Qwen2", &self.config, head, top1)
    }

    fn manifest(&self) -> (&[WeightEntry], &[StateEntry]) {
        (&[], &self.engine.mesh_state)
    }

    fn n_layers(&self) -> usize {
        self.config.num_hidden_layers
    }

    fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    fn admit(&self, gpus: &Gpus) -> Result<()> {
        match gpus.devices.len() {
            1 => Ok(()),
            n => Err(format!(
                "a Qwen2 load runs on a one-owner mesh, not {n} devices"
            )),
        }
    }

    fn position(&self) -> usize {
        self.state.next_pos
    }

    fn begin_prompt(&mut self, _gpus: &mut Gpus, prompt: &[u32], reused: usize) -> Result<()> {
        self.engine
            .begin_prompt(&mut self.state, prompt, None, reused)
    }

    fn next_prompt_rows(
        &mut self,
        _gpus: &mut Gpus,
        prompt: &[u32],
        _limit: usize,
    ) -> Result<usize> {
        Ok(self.engine.next_prompt_rows(&self.state, prompt))
    }

    fn prompt_rows_done(&mut self, _gpus: &mut Gpus, _prompt: &[u32], _end: usize) -> Result<()> {
        Ok(())
    }

    fn prompt_epoch_drains(&self, _end: usize) -> bool {
        false
    }

    fn prepare_epoch(&mut self, _gpus: &mut Gpus, _route: MeshRoute, rows: usize) -> Result<usize> {
        Ok(rows)
    }

    fn with_bindings(
        &mut self,
        input: EpochInput<'_>,
        run: &mut dyn FnMut(&mut dyn MeshStepBindings) -> Result<()>,
    ) -> Result<()> {
        self.engine.with_bindings(
            &self.config,
            &self.weights,
            &mut self.state,
            None,
            input,
            run,
        )
    }

    fn mesh_lanes(&mut self) -> Option<&mut dyn MeshLanes> {
        self.engine
            .lanes
            .is_some()
            .then_some(self as &mut dyn MeshLanes)
    }
}

impl MeshLanes for Qwen2Bundle {
    fn lane_capacity(&self) -> usize {
        self.engine.lane_capacity()
    }

    fn free_lanes(&self) -> usize {
        self.engine.free_lanes()
    }

    fn lane_rows(&self) -> usize {
        self.lane_capacity()
    }

    /// Kept although off-mode lane rows drift from a cold turn's: with no host
    /// snapshot pool the record is the only multi-turn reuse, and
    /// `serve.batch_exact=off` accepts lane-row drift (exact modes stay row-exact).
    fn keeps_records(&self) -> bool {
        true
    }

    fn park(
        &mut self,
        _gpus: &mut Gpus,
        tag: u64,
        prompt: &[u32],
        ran: &[u32],
        _seed: u32,
        _remaining: usize,
    ) -> std::result::Result<(), LaneTransferError> {
        self.engine.park(&mut self.state, tag, prompt, ran)
    }

    fn unpark(
        &mut self,
        _gpus: &mut Gpus,
        tag: u64,
        tokens: &[u32],
        _drafter: Option<&mut dyn Speculator>,
    ) -> std::result::Result<(), LaneTransferError> {
        self.engine.unpark(&mut self.state, tag, tokens)
    }

    fn rewind_point(&self, tag: u64) -> Option<usize> {
        self.engine.rewind_point(tag)
    }

    fn mark_for(&self, ran: &[u32]) -> Option<usize> {
        self.engine.mark_for(ran)
    }

    fn step_lanes(
        &mut self,
        gpus: &mut Gpus,
        rows: &[(u64, u32, LanePick)],
    ) -> Result<Vec<DecodeOut>> {
        let gpu = device(gpus)?;
        self.engine
            .step_lanes(gpu, &self.config, &self.weights, &mut self.state, rows)
    }

    fn free_lane(&mut self, tag: u64) {
        self.engine.free_lane(tag);
    }
}

#[cfg(test)]
mod tests {
    use super::{lanes_exact, qwen2_state_manifest, qwen2_step_graph};
    use crate::qwen2::Qwen2Config;
    use hipfire_config::LaneRowExact::{Greedy, GreedySeeded, Off};
    use hipfire_runtime::device_mesh::DeviceMesh;
    use hipfire_runtime::mesh_placement::BandPlacement;
    use hipfire_runtime::mesh_split::split_program;
    use hipfire_runtime::weight_manifest::plan_manifest;

    #[test]
    fn step_program_plans_on_a_one_owner_mesh() {
        let cfg = Qwen2Config {
            hidden_size: 896,
            num_hidden_layers: 24,
            num_attention_heads: 14,
            num_key_value_heads: 2,
            head_dim: 64,
            intermediate_size: 4864,
            vocab_size: 151936,
            max_position_embeddings: 32768,
            rope_theta: 1_000_000.0,
            rms_norm_eps: 1e-6,
            attention_bias: true,
            tie_word_embeddings: true,
            eos_token_id: 151645,
            eos_token_ids: vec![151645, 151643],
        };
        let mesh = DeviceMesh::single().unwrap();
        let placement = BandPlacement::uniform(&mesh, cfg.num_hidden_layers).unwrap();
        let state = qwen2_state_manifest(&cfg);
        let planned = plan_manifest(&[], &state, &mesh, cfg.num_hidden_layers, &placement).unwrap();
        for (head, top1) in [(false, false), (true, false), (true, true)] {
            let graph = qwen2_step_graph("Qwen2", &cfg, head, top1).unwrap();
            split_program(&graph, &planned, &mesh).unwrap();
        }
    }

    #[test]
    fn exactness_matches_serve_batch_exact_contract() {
        assert!(!lanes_exact(true, false, Off));
        assert!(lanes_exact(true, false, Greedy));
        assert!(!lanes_exact(true, true, Greedy));
        assert!(lanes_exact(true, true, GreedySeeded));
        assert!(lanes_exact(false, true, Off));
    }

    #[test]
    fn qwen2_live_prefix_enforces_strict_extension_and_eos_lockstep() {
        let cfg = Qwen2Config {
            hidden_size: 896,
            num_hidden_layers: 4,
            num_attention_heads: 14,
            num_key_value_heads: 2,
            head_dim: 64,
            intermediate_size: 2048,
            vocab_size: 1000,
            max_position_embeddings: 4096,
            rope_theta: 1_000_000.0,
            rms_norm_eps: 1e-6,
            attention_bias: true,
            tie_word_embeddings: true,
            eos_token_id: 99,
            eos_token_ids: vec![99],
        };
        let mut eng = super::Qwen2EngineState::new(&cfg, false);
        // Turn 1 committed prompt [1, 2, 3] + generated [4, 5] + EOS [99].
        let turn1 = vec![1, 2, 3, 4, 5, 99];
        let mut next_pos = turn1.len();
        eng.commit_live_prefix(&turn1, None, &mut next_pos);
        // Strict extension matches all 6 tokens (including EOS).
        let turn2 = vec![1, 2, 3, 4, 5, 99, 10, 11];
        assert_eq!(eng.live_prefix_len(&turn2, None, 6, 100), 6);
        // If device next_pos drifted ahead of committed history, strict reuse refuses.
        assert_eq!(eng.live_prefix_len(&turn2, None, 7, 100), 0);
        // A spec turn that ended on EOS inside an accepted window (rows past
        // the history) rewinds on commit, so the next turn still reuses it.
        let mut next_pos = turn1.len() + 2;
        eng.commit_live_prefix(&turn1, None, &mut next_pos);
        assert_eq!(next_pos, turn1.len());
        assert_eq!(eng.live_prefix_len(&turn2, None, next_pos, 100), 6);
        // Unrelated prompt sharing a partial prefix reuses 0 (no isolation leak).
        let unrelated = vec![1, 2, 88, 77];
        assert_eq!(eng.live_prefix_len(&unrelated, None, 6, 100), 0);
    }
}
