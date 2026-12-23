// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! Muse Glimmer's engine-loop family contract ([`MeshFamily`]) on a one-owner
//! mesh.
//!
//! Every epoch calls the forward the legacy loop (`generate_muse_glimmer`)
//! calls for those rows: a prompt epoch is one chunk of its prefill grid
//! ([`glimmer_prefill_chunk_size`] from the prompt's first unreused row), a
//! decode epoch its decode step. The logits stay on the device, and the
//! greedy pick is the legacy argmax kernel, so the engine's tokens are the
//! legacy loop's. A turn continues the live state when its prompt strictly
//! extends the committed conversation, as the legacy prefix reuse does.

use crate::bundle::MuseGlimmerBundle;
use crate::config::GlimmerConfig;
use crate::forward::{
    decode_step_device, decode_step_with_capture, embed_raw, glimmer_batched_logits_available,
    glimmer_lm_head_logits_device, glimmer_prefill_chunk_size, prefill_chunk, prefill_with_capture,
    rollback_to, verify_block_with_capture,
};
use crate::glimmer::GLIMMER_MAX_SPEC_BLOCK;
use crate::lanes::GlimmerLanes;
use hipfire_config::LaneRowExact;
use hipfire_dispatch::pipeline::step_graph::{OpId, OpKind, StepGraph};
use hipfire_runtime::batch_exact::{class_row_exact, decode_lane_row_exact, ExactAck};
use hipfire_runtime::llama::{argmax, KvCache};
use hipfire_runtime::mesh_family::{
    adaptive_prompt_limit, dense_kv_step_graph, DecodeOut, EpochHead, EpochInput, LanePick,
    LaneTransferError, MeshFamily, MeshLanes,
};
use hipfire_runtime::mesh_split::PlannedCollective;
use hipfire_runtime::multi_gpu::executor::{
    BoundaryIo, ForwardEpoch, MeshCheckpointId, MeshCheckpointKey, MeshRoute, MeshStepBindings,
    Result,
};
use hipfire_runtime::multi_gpu::Gpus;
use hipfire_runtime::session_cache::SessionRoute;
use hipfire_runtime::spec::{RowPick, SpecAdvance, SpecScratch, SpecTarget, Speculator};
use hipfire_runtime::weight_manifest::{StateEntry, StateKind, WeightEntry};
use rdna_compute::{Gpu, GpuTensor};

/// The engine state manifest: one Q8 KV per layer.
pub(crate) fn state_manifest(cfg: &GlimmerConfig) -> Vec<StateEntry> {
    (0..cfg.n_layers)
        .map(|layer| StateEntry::new(StateKind::Kv { quant: "q8".into() }, layer))
        .collect()
}

impl MuseGlimmerBundle {
    /// The legacy reuse rule: the whole live conversation, when the prompt
    /// strictly extends it and the state can land there; else 0.
    pub(crate) fn live_prefix_len(&self, prompt: &[u32], cap: usize) -> usize {
        let n = self.live_tokens.len();
        let reusable = n > 0
            && n < prompt.len()
            && n <= cap
            && prompt[..n] == self.live_tokens[..]
            && self.can_rewind_session_to(n);
        if reusable {
            n
        } else {
            0
        }
    }

    /// Keep the committed `consumed` history the state ran as the live
    /// conversation (a terminal token it never ran is not kept).
    pub(crate) fn commit_live(&mut self, consumed: &[u32]) {
        let keep = consumed.len().min(self.state.n_tokens);
        self.live_tokens.clear();
        self.live_tokens.extend_from_slice(&consumed[..keep]);
        self.turn_start.clear();
    }

    /// Continue the live conversation at `reused` rows (planned by
    /// `live_prefix_len`: all of it), or start cold at 0.
    pub(crate) fn begin_turn(&mut self, reused: usize) -> Result<()> {
        if reused == 0 {
            self.reset_session_state();
            return Ok(());
        }
        self.rewind_session_to(reused)?;
        let mut start = std::mem::take(&mut self.live_tokens);
        start.truncate(reused);
        self.turn_start = start;
        Ok(())
    }

    /// A cancelled turn: the state rewinds to the conversation the turn
    /// continued, which stays live. The turn wrote no row below it. A turn
    /// cancelled before it began on the state (a speculative one before its
    /// prefill) left the live conversation in place.
    pub(crate) fn keep_turn_start(&mut self) -> bool {
        if self.turn_start.is_empty() {
            let n = self.live_tokens.len();
            return n > 0 && self.rewind_session_to(n).is_ok();
        }
        let n = self.turn_start.len();
        if self.rewind_session_to(n).is_err() {
            return false;
        }
        self.live_tokens = std::mem::take(&mut self.turn_start);
        true
    }
}

impl MeshFamily for MuseGlimmerBundle {
    fn step_graph(&self, head: bool, top1: bool) -> Result<StepGraph> {
        let cfg = &self.config;
        dense_kv_step_graph(
            "Glimmer",
            cfg.n_layers,
            cfg.dim,
            cfg.n_kv_heads * cfg.head_dim,
            cfg.vocab_size,
            OpKind::GatedMlp,
            head,
            top1,
        )
    }

    /// The one-owner mesh places no weight (they stay where the load put
    /// them).
    fn manifest(&self) -> (&[WeightEntry], &[StateEntry]) {
        (&[], &self.mesh_state)
    }

    fn n_layers(&self) -> usize {
        self.config.n_layers
    }

    fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    fn admit(&self, gpus: &Gpus) -> Result<()> {
        match gpus.devices.len() {
            1 => Ok(()),
            n => Err(format!(
                "a Glimmer load runs on a one-owner mesh, not {n} devices"
            )),
        }
    }

    fn position(&self) -> usize {
        self.state.n_tokens
    }

    /// Continue the live conversation at `reused` (planned by
    /// `live_prefix_len`), or start cold.
    fn begin_prompt(&mut self, _gpus: &mut Gpus, prompt: &[u32], reused: usize) -> Result<()> {
        if reused > 0 && self.live_prefix_len(prompt, reused) != reused {
            return Err(format!(
                "glimmer: cannot reuse {reused} rows of the live conversation"
            ));
        }
        self.begin_turn(reused)?;
        self.prompt_start = reused;
        Ok(())
    }

    /// The legacy grid: chunks of [`glimmer_prefill_chunk_size`] of the
    /// prompt's unreused rows, from its first unreused row.
    fn next_prompt_rows(
        &mut self,
        _gpus: &mut Gpus,
        prompt: &[u32],
        limit: usize,
    ) -> Result<usize> {
        let chunk = glimmer_prefill_chunk_size(prompt.len() - self.prompt_start);
        Ok(chunk
            .min(prompt.len() - self.state.n_tokens)
            .min(adaptive_prompt_limit(limit)))
    }

    fn prompt_rows_done(&mut self, _gpus: &mut Gpus, _prompt: &[u32], _end: usize) -> Result<()> {
        Ok(())
    }

    fn prepare_epoch(&mut self, _gpus: &mut Gpus, _route: MeshRoute, rows: usize) -> Result<usize> {
        Ok(rows)
    }

    fn with_bindings(
        &mut self,
        input: EpochInput<'_>,
        run: &mut dyn FnMut(&mut dyn MeshStepBindings) -> Result<()>,
    ) -> Result<()> {
        if input.device_token.is_some() {
            return Err("a Glimmer decode epoch takes its token from the host".into());
        }
        run(&mut GlimmerEngineBindings {
            bundle: self,
            tokens: input.tokens,
            head: input.head,
            prepared: None,
            ran: false,
        })
    }

    fn mesh_lanes(&mut self) -> Option<&mut dyn MeshLanes> {
        self.engine_lanes
            .is_some()
            .then_some(self as &mut dyn MeshLanes)
    }
}

/// The engine's lanes over the staged [`GlimmerLanes`]: who holds each lane,
/// the rows it ran, and a view of each lane in the resident KV's shape for
/// the one-row decode.
pub struct EngineLanes {
    slots: Vec<LaneSlot>,
    views: Vec<(KvCache, KvCache)>,
    sampled: bool,
    /// `serve.batch_exact`: which rows keep the one-row decode.
    exact: LaneRowExact,
}

#[derive(Default)]
struct LaneSlot {
    tag: Option<u64>,
    /// The tokens the lane's rows ran, in order.
    ran: Vec<u32>,
}

impl MuseGlimmerBundle {
    /// Stage `n` engine lanes of the resident context. AR rows only: a DFlash
    /// load keeps its legacy loop.
    pub fn stage_engine_lanes(&mut self, gpu: &mut Gpu, n: usize, sampled: bool) -> Result<()> {
        if self.drafter.is_some() || !self.dflash_extract_layers.is_empty() {
            return Err("a Glimmer DFlash load stages no engine lanes".into());
        }
        if self.lanes.is_some() {
            return Err("glimmer lanes are already staged".into());
        }
        // A lane holds what the resident state holds, so a lane swaps into
        // it for the one-row decode.
        let lanes = GlimmerLanes::new(gpu, &self.config, n, self.state.max_seq)?;
        let views = (0..n)
            .map(|lane| lanes.lane_views(gpu, &self.config, lane))
            .collect::<Result<Vec<_>>>();
        let views = match views {
            Ok(views) => views,
            Err(e) => {
                lanes.free_gpu(gpu);
                return Err(e);
            }
        };
        self.lanes = Some(lanes);
        self.engine_lanes = Some(EngineLanes {
            slots: (0..n).map(|_| LaneSlot::default()).collect(),
            views,
            sampled,
            exact: hipfire_config::qwen4_lane_row_exact(),
        });
        Ok(())
    }

    pub fn engine_lanes_sampled(&self) -> Option<bool> {
        self.engine_lanes.as_ref().map(|l| l.sampled)
    }

    /// The `serve.batch_exact` ack: rows of the row-exact class and lone rows
    /// run the singleton decode on their lane.
    pub fn engine_lanes_exact(&self, row_budget: usize) -> Option<ExactAck> {
        let l = self.engine_lanes.as_ref()?;
        Some(ExactAck::of(l.sampled, row_budget, |phase, rows, class| {
            decode_lane_row_exact(true, l.exact, phase, rows, class)
        }))
    }

    fn lane_of(&self, tag: u64) -> Result<usize> {
        self.engine_lanes
            .as_ref()
            .and_then(|l| l.slots.iter().position(|s| s.tag == Some(tag)))
            .ok_or_else(|| format!("no glimmer lane holds request {tag}"))
    }

    /// The singleton decode of `token` on lane `lane`: its KV views swap into
    /// the resident state for one decode step (the resident cursor is kept).
    fn decode_lane_row(
        &mut self,
        gpu: &mut Gpu,
        lane: usize,
        token: u32,
        pick: LanePick,
    ) -> Result<DecodeOut> {
        let MuseGlimmerBundle {
            config,
            weights,
            state,
            engine_lanes,
            ..
        } = self;
        let book = engine_lanes.as_mut().ok_or("no glimmer engine lanes")?;
        let position = book.slots[lane].ran.len() as u32;
        let resident = state.n_tokens;
        let (sliding, full) = &mut book.views[lane];
        std::mem::swap(&mut state.kv_sliding, sliding);
        std::mem::swap(&mut state.kv_full, full);
        let out = decode_step_device(config, weights, state, gpu, token, position).and_then(|()| {
            match pick {
                LanePick::Top1 => gpu
                    .argmax_f32(&state.logits, config.vocab_size)
                    .map(DecodeOut::Top1),
                _ => gpu.download_f32(&state.logits).map(DecodeOut::Logits),
            }
            .map_err(|e| format!("glimmer lane head: {e:?}"))
        });
        std::mem::swap(&mut state.kv_sliding, sliding);
        std::mem::swap(&mut state.kv_full, full);
        state.n_tokens = resident;
        out
    }

    /// One shared forward over the `shared` rows' lanes ([`GlimmerLanes::decode`]).
    fn decode_shared_rows(
        &mut self,
        gpu: &mut Gpu,
        rows: &[(u64, u32, LanePick)],
        lane_of: &[usize],
        shared: &[usize],
        outs: &mut [Option<DecodeOut>],
    ) -> Result<()> {
        let MuseGlimmerBundle {
            config,
            weights,
            state,
            lanes,
            engine_lanes,
            ..
        } = self;
        let (lanes, book) = lanes
            .as_ref()
            .zip(engine_lanes.as_ref())
            .ok_or("no glimmer engine lanes")?;
        // Row `r` is lane `r`: run every lane up to the last shared one, the
        // others masked off.
        let b = 1 + shared.iter().map(|&i| lane_of[i]).max().unwrap_or(0);
        let (mut tokens, mut positions, mut mask) = (vec![0u32; b], vec![0usize; b], 0u64);
        for &i in shared {
            let lane = lane_of[i];
            tokens[lane] = rows[i].1;
            positions[lane] = book.slots[lane].ran.len();
            mask |= 1 << lane;
        }
        let mut logits = Vec::new();
        let need_logits = shared.iter().any(|&i| rows[i].2 != LanePick::Top1);
        let picks = lanes.decode(
            gpu,
            config,
            weights,
            state,
            &tokens,
            &positions,
            mask,
            need_logits.then_some(&mut logits),
        )?;
        let vocab = config.vocab_size;
        for &i in shared {
            let lane = lane_of[i];
            outs[i] = Some(match rows[i].2 {
                LanePick::Top1 => DecodeOut::Top1(picks[lane]),
                _ => DecodeOut::Logits(logits[lane * vocab..(lane + 1) * vocab].to_vec()),
            });
        }
        Ok(())
    }
}

impl MeshLanes for MuseGlimmerBundle {
    fn lane_capacity(&self) -> usize {
        self.engine_lanes.as_ref().map_or(0, |l| l.slots.len())
    }

    fn free_lanes(&self) -> usize {
        self.engine_lanes
            .as_ref()
            .map_or(0, |l| l.slots.iter().filter(|s| s.tag.is_none()).count())
    }

    fn lane_rows(&self) -> usize {
        self.lane_capacity()
    }

    fn park(
        &mut self,
        gpus: &mut Gpus,
        tag: u64,
        prompt: &[u32],
        ran: &[u32],
        _seed: u32,
        remaining: usize,
    ) -> std::result::Result<(), LaneTransferError> {
        let gpu = device(gpus)?;
        let rows = prompt.len() + ran.len();
        if self.state.n_tokens != rows {
            return Err(format!(
                "glimmer park: the resident state holds {} rows, not {rows}",
                self.state.n_tokens
            )
            .into());
        }
        let (lanes, book) = self
            .lanes
            .as_ref()
            .zip(self.engine_lanes.as_mut())
            .ok_or("no glimmer engine lanes")?;
        if rows + remaining > lanes.lane_capacity {
            return Err(format!(
                "glimmer park: {rows} rows and {remaining} more exceed a lane of {}",
                lanes.lane_capacity
            )
            .into());
        }
        let lane = book
            .slots
            .iter()
            .position(|s| s.tag.is_none())
            .ok_or("no free glimmer lane")?;
        // The lane is not taken until the copy succeeded.
        lanes.import(gpu, &self.config, &self.state, lane, rows)?;
        let slot = &mut book.slots[lane];
        slot.tag = Some(tag);
        slot.ran.clear();
        slot.ran.extend_from_slice(prompt);
        slot.ran.extend_from_slice(ran);
        self.reset_session_state();
        Ok(())
    }

    fn unpark(
        &mut self,
        gpus: &mut Gpus,
        tag: u64,
        tokens: &[u32],
        drafter: Option<&mut dyn Speculator>,
    ) -> std::result::Result<(), LaneTransferError> {
        if drafter.is_some() {
            return Err("glimmer lanes hold no draft state".into());
        }
        let gpu = device(gpus)?;
        let lane = self.lane_of(tag)?;
        let book = self
            .engine_lanes
            .as_ref()
            .ok_or("no glimmer engine lanes")?;
        let ran = &book.slots[lane].ran;
        let keep = ran.len().min(tokens.len());
        if ran[..keep] != tokens[..keep] {
            return Err(format!("glimmer lane {lane} does not hold this conversation").into());
        }
        self.reset_session_state();
        let lanes = self.lanes.as_ref().ok_or("no glimmer engine lanes")?;
        lanes
            .export(gpu, &self.config, &mut self.state, lane, keep)
            .map_err(LaneTransferError::Transferred)?;
        self.state.n_tokens = keep;
        self.live_tokens.extend_from_slice(&tokens[..keep]);
        self.free_lane(tag);
        Ok(())
    }

    fn step_lanes(
        &mut self,
        gpus: &mut Gpus,
        rows: &[(u64, u32, LanePick)],
    ) -> Result<Vec<DecodeOut>> {
        let gpu = device(gpus)?;
        let lane_of = rows
            .iter()
            .map(|&(tag, ..)| self.lane_of(tag))
            .collect::<Result<Vec<_>>>()?;
        let exact = self
            .engine_lanes
            .as_ref()
            .ok_or("no glimmer engine lanes")?
            .exact;
        // The shared head returns logit rows only from a Q8/F32/BF16 LM head.
        let batched_logits = glimmer_batched_logits_available(&self.config, &self.weights);
        let shared: Vec<usize> = (0..rows.len())
            .filter(|&i| !class_row_exact(exact, rows[i].2.class()))
            .filter(|&i| batched_logits || rows[i].2 == LanePick::Top1)
            .collect();
        let mut outs: Vec<Option<DecodeOut>> = rows.iter().map(|_| None).collect();
        if shared.len() >= 2 {
            self.decode_shared_rows(gpu, rows, &lane_of, &shared, &mut outs)?;
        }
        for (i, &(_, token, pick)) in rows.iter().enumerate() {
            if outs[i].is_none() {
                outs[i] = Some(self.decode_lane_row(gpu, lane_of[i], token, pick)?);
            }
        }
        let book = self
            .engine_lanes
            .as_mut()
            .ok_or("no glimmer engine lanes")?;
        for (&(_, token, _), &lane) in rows.iter().zip(&lane_of) {
            book.slots[lane].ran.push(token);
        }
        Ok(outs
            .into_iter()
            .map(|o| o.expect("every row ran"))
            .collect())
    }

    fn free_lane(&mut self, tag: u64) {
        if let Some(slot) = self
            .engine_lanes
            .as_mut()
            .and_then(|l| l.slots.iter_mut().find(|s| s.tag == Some(tag)))
        {
            *slot = LaneSlot::default();
        }
    }
}

/// Speculative verify scratch for [`MuseGlimmerBundle`]. Glimmer is pure
/// attention (no recurrent state to snapshot), so rollback only rewinds the
/// KV cursor to the armed verify ticket `(position, rows)`.
#[derive(Debug)]
struct GlimmerSpecScratch {
    block_size: usize,
    ticket: Option<(usize, usize)>,
}

impl SpecScratch for GlimmerSpecScratch {
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn free(self: Box<Self>, _gpu: &mut Gpu) {}

    fn clear(&mut self) {
        self.ticket = None;
    }
}

fn glimmer_spec_scratch<'a>(
    scratch: &'a mut dyn SpecScratch,
    who: &str,
) -> Result<&'a mut GlimmerSpecScratch> {
    scratch
        .as_any_mut()
        .downcast_mut::<GlimmerSpecScratch>()
        .ok_or_else(|| format!("glimmer {who}: scratch is not a GlimmerSpecScratch"))
}

fn trim_host_feature_rows(buf: &mut Vec<f32>, row_elems: usize, window: usize) {
    if row_elems == 0 || window == 0 {
        return;
    }
    let rows = buf.len() / row_elems;
    if rows > window {
        let drop_elems = (rows - window) * row_elems;
        buf.drain(..drop_elems);
    }
}

/// The target of both Muse Glimmer's arch-23 DFlash speculator (via
/// [`SpecTarget::as_any_mut`]) and the shared target-generic DFlash-2
/// speculator (`arch_id` 20, `hipfire_runtime::dflash2_spec`).
impl SpecTarget for MuseGlimmerBundle {
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn session_begin(
        &mut self,
        _gpu: &mut Gpu,
        prompt: &[u32],
        reused: usize,
        _route: SessionRoute,
    ) -> Result<bool> {
        if reused > 0 && self.live_prefix_len(prompt, reused) != reused {
            return Err(format!(
                "glimmer: cannot reuse {reused} rows of the live conversation"
            ));
        }
        self.begin_turn(reused)?;
        Ok(true)
    }

    fn reset_recurrent(&mut self, _gpu: &mut Gpu) -> Result<()> {
        self.reset_session_state();
        Ok(())
    }

    fn new_spec_scratch(
        &mut self,
        _gpu: &mut Gpu,
        block_size: usize,
    ) -> Result<Box<dyn SpecScratch>> {
        let block_size = block_size.max(2);
        if block_size > GLIMMER_MAX_SPEC_BLOCK {
            return Err(format!(
                "glimmer: speculation block {block_size} exceeds GLIMMER_MAX_SPEC_BLOCK {GLIMMER_MAX_SPEC_BLOCK}"
            ));
        }
        Ok(Box::new(GlimmerSpecScratch {
            block_size,
            ticket: None,
        }))
    }

    fn spec_advance(
        &mut self,
        gpu: &mut Gpu,
        tokens: &[u32],
        start_pos: usize,
        reset: bool,
        abort: &dyn Fn() -> bool,
        mut hidden_out: Option<&mut Vec<f32>>,
    ) -> Result<SpecAdvance> {
        if reset {
            self.reset_session_state();
        }
        if tokens.is_empty() {
            return Err("glimmer spec_advance: empty token slice".into());
        }
        if start_pos != self.state.n_tokens {
            return Err(format!(
                "glimmer spec_advance: start_pos {start_pos} != n_tokens {}",
                self.state.n_tokens
            ));
        }
        if start_pos + tokens.len() > self.state.max_seq {
            return Err(format!(
                "glimmer spec_advance: {start_pos} + {} exceeds max_seq {}",
                tokens.len(),
                self.state.max_seq
            ));
        }
        let chunk_size = glimmer_prefill_chunk_size(tokens.len());
        let capture_layers: Vec<usize> = if hidden_out.is_some() {
            self.dflash_extract_layers.clone()
        } else {
            Vec::new()
        };
        let row_elems = capture_layers.len() * self.config.dim;
        let window = self.dflash_feature_window;
        let mut offset = 0usize;
        let mut last_logits = Vec::new();
        while offset < tokens.len() {
            if abort() {
                self.reset_session_state();
                if let Some(out) = hidden_out.as_deref_mut() {
                    out.clear();
                }
                return Ok(SpecAdvance::Aborted);
            }
            let end = (offset + chunk_size).min(tokens.len());
            let chunk = &tokens[offset..end];
            let pos = (start_pos + offset) as u32;
            if let (Some(out), false) = (hidden_out.as_deref_mut(), capture_layers.is_empty()) {
                last_logits = prefill_with_capture(
                    &self.config,
                    &self.weights,
                    &mut self.state,
                    gpu,
                    chunk,
                    pos,
                    &capture_layers,
                    out,
                )?;
                if let Some(w) = window {
                    trim_host_feature_rows(out, row_elems, w);
                }
            } else {
                let is_last = end == tokens.len();
                prefill_chunk(
                    &self.config,
                    &self.weights,
                    &mut self.state,
                    gpu,
                    chunk,
                    pos,
                    is_last,
                )?;
                if is_last {
                    last_logits = gpu
                        .download_f32(&self.state.logits)
                        .map_err(|e| format!("glimmer spec_advance logits: {e:?}"))?;
                }
            }
            offset = end;
        }
        let last_argmax = argmax(&last_logits);
        Ok(SpecAdvance::Ready {
            last_argmax,
            last_logits: Some(last_logits),
        })
    }

    fn verify_block(
        &mut self,
        gpu: &mut Gpu,
        block: &[u32],
        position: usize,
        scratch: &mut dyn SpecScratch,
        hidden_out: Option<&mut Vec<f32>>,
    ) -> Result<Vec<u32>> {
        let ss = glimmer_spec_scratch(scratch, "verify_block")?;
        if block.is_empty() || block.len() > ss.block_size {
            return Err(format!(
                "glimmer verify_block: block len {} outside 1..={}",
                block.len(),
                ss.block_size
            ));
        }
        if position != self.state.n_tokens {
            return Err(format!(
                "glimmer verify_block: position {position} != n_tokens {}",
                self.state.n_tokens
            ));
        }
        let mut dummy = Vec::new();
        let (layers, sink) = match hidden_out {
            Some(out) if !self.dflash_extract_layers.is_empty() => {
                (self.dflash_extract_layers.as_slice(), out)
            }
            _ => (&[][..], &mut dummy),
        };
        let picks = verify_block_with_capture(
            &self.config,
            &self.weights,
            &mut self.state,
            gpu,
            block,
            position as u32,
            layers,
            sink,
            None,
        )?;
        ss.ticket = Some((position, block.len()));
        Ok(picks)
    }

    fn verify_block_logits(
        &mut self,
        gpu: &mut Gpu,
        block: &[u32],
        position: usize,
        scratch: &mut dyn SpecScratch,
        hidden_out: Option<&mut Vec<f32>>,
    ) -> Result<Vec<f32>> {
        let ss = glimmer_spec_scratch(scratch, "verify_block_logits")?;
        if block.is_empty() || block.len() > ss.block_size {
            return Err(format!(
                "glimmer verify_block_logits: block len {} outside 1..={}",
                block.len(),
                ss.block_size
            ));
        }
        if position != self.state.n_tokens {
            return Err(format!(
                "glimmer verify_block_logits: position {position} != n_tokens {}",
                self.state.n_tokens
            ));
        }
        let mut dummy = Vec::new();
        let (layers, sink) = match hidden_out {
            Some(out) if !self.dflash_extract_layers.is_empty() => {
                (self.dflash_extract_layers.as_slice(), out)
            }
            _ => (&[][..], &mut dummy),
        };
        let mut logits = Vec::new();
        let _picks = verify_block_with_capture(
            &self.config,
            &self.weights,
            &mut self.state,
            gpu,
            block,
            position as u32,
            layers,
            sink,
            Some(&mut logits),
        )?;
        ss.ticket = Some((position, block.len()));
        Ok(logits)
    }

    fn commit_row(
        &mut self,
        gpu: &mut Gpu,
        token: u32,
        position: usize,
        scratch: &mut dyn SpecScratch,
        hidden_out: Option<&mut Vec<f32>>,
        want_logits: bool,
    ) -> Result<RowPick> {
        let ss = glimmer_spec_scratch(scratch, "commit_row")?;
        ss.ticket = None;
        if position != self.state.n_tokens {
            return Err(format!(
                "glimmer commit_row: position {position} != n_tokens {}",
                self.state.n_tokens
            ));
        }
        let mut dummy = Vec::new();
        let (layers, sink) = match hidden_out {
            Some(out) if !self.dflash_extract_layers.is_empty() => {
                (self.dflash_extract_layers.as_slice(), out)
            }
            _ => (&[][..], &mut dummy),
        };
        let logits = decode_step_with_capture(
            &self.config,
            &self.weights,
            &mut self.state,
            gpu,
            token,
            position as u32,
            layers,
            sink,
        )?;
        Ok(if want_logits {
            RowPick::Logits(logits)
        } else {
            RowPick::Argmax(argmax(&logits))
        })
    }

    fn commit_row_logits(
        &mut self,
        gpu: &mut Gpu,
        token: u32,
        position: usize,
        scratch: &mut dyn SpecScratch,
        hidden_out: Option<&mut Vec<f32>>,
        logits_out: &mut Vec<f32>,
    ) -> Result<()> {
        match self.commit_row(gpu, token, position, scratch, hidden_out, true)? {
            RowPick::Logits(v) => {
                logits_out.clear();
                logits_out.extend_from_slice(&v);
                Ok(())
            }
            RowPick::Argmax(_) => unreachable!("want_logits was true"),
        }
    }

    fn commit_prefix(
        &mut self,
        _gpu: &mut Gpu,
        block: &[u32],
        accept_len: usize,
        position: usize,
        scratch: &mut dyn SpecScratch,
    ) -> Result<()> {
        let ss = glimmer_spec_scratch(scratch, "commit_prefix")?;
        let (ticket_pos, ticket_rows) = ss
            .ticket
            .take()
            .ok_or("glimmer commit_prefix: no verify ticket is armed")?;
        if ticket_pos != position || ticket_rows != block.len() {
            return Err(format!(
                "glimmer commit_prefix: block len {} at {position} != ticket ({ticket_rows} at {ticket_pos})",
                block.len()
            ));
        }
        if accept_len >= block.len() {
            return Err(format!(
                "glimmer commit_prefix: accept_len {accept_len} >= block len {}",
                block.len()
            ));
        }
        rollback_to(&mut self.state, position + accept_len + 1)
    }

    fn abandon_verify(&mut self, _gpu: &mut Gpu, scratch: &mut dyn SpecScratch) -> Result<()> {
        let ss = glimmer_spec_scratch(scratch, "abandon_verify")?;
        if let Some((pos, _)) = ss.ticket.take() {
            rollback_to(&mut self.state, pos)?;
        }
        Ok(())
    }

    fn repair_committed_prefix(
        &mut self,
        gpu: &mut Gpu,
        scratch: &mut dyn SpecScratch,
        position: usize,
        replay: &[u32],
    ) -> Result<bool> {
        let ss = glimmer_spec_scratch(scratch, "repair_committed_prefix")?;
        ss.ticket = None;
        if position > self.state.n_tokens {
            return Ok(false);
        }
        rollback_to(&mut self.state, position)?;
        if !replay.is_empty() {
            prefill_chunk(
                &self.config,
                &self.weights,
                &mut self.state,
                gpu,
                replay,
                position as u32,
                false,
            )?;
        }
        Ok(true)
    }

    fn eos_token(&self) -> u32 {
        self.eos_tok
    }

    fn ctx_capacity(&self) -> usize {
        self.state.max_seq
    }

    fn dflash_extract_layers(&self) -> Option<&[usize]> {
        (!self.dflash_extract_layers.is_empty()).then_some(&self.dflash_extract_layers)
    }

    fn set_dflash_extract_layers(&mut self, layers: Vec<usize>) {
        self.dflash_extract_layers = layers;
    }

    fn set_dflash_feature_window(&mut self, rows: usize) {
        self.dflash_feature_window = Some(rows);
    }

    fn embed_row(&mut self, gpu: &mut Gpu, token_id: u32) -> Result<Vec<f32>> {
        embed_raw(&self.config, &self.weights, &mut self.state, gpu, token_id)
    }

    fn lm_head_logits_device(
        &mut self,
        gpu: &mut Gpu,
        hidden_rows: &GpuTensor,
        n: usize,
    ) -> Result<GpuTensor> {
        glimmer_lm_head_logits_device(
            gpu,
            &self.config,
            &self.weights,
            &mut self.state,
            hidden_rows,
            n,
        )
    }
}

/// The one band of a one-owner mesh: device 0.
fn device(gpus: &mut Gpus) -> Result<&mut Gpu> {
    match gpus.devices.as_mut_slice() {
        [gpu] => Ok(gpu),
        _ => Err("a Glimmer engine load runs on a one-owner mesh".into()),
    }
}

const NO_MESH: &str = "the Glimmer one-owner mesh keeps its session and rollback on the bundle";

/// One epoch of a Glimmer load on its one-owner mesh.
struct GlimmerEngineBindings<'a> {
    bundle: &'a mut MuseGlimmerBundle,
    tokens: &'a [u32],
    head: Option<EpochHead<'a>>,
    prepared: Option<ForwardEpoch>,
    ran: bool,
}

impl GlimmerEngineBindings<'_> {
    fn require_prepared(&self, epoch: &ForwardEpoch) -> Result<()> {
        if self.prepared != Some(*epoch) {
            return Err("Glimmer mesh epoch has not been prepared".into());
        }
        Ok(())
    }
}

impl MeshStepBindings for GlimmerEngineBindings<'_> {
    fn prepare_epoch(&mut self, epoch: &ForwardEpoch) -> Result<()> {
        self.prepared = None;
        let rows = epoch.actual_rows;
        let at = self.bundle.state.n_tokens;
        let cap = self.bundle.state.max_seq;
        if rows == 0
            || epoch.route_rows != rows
            || self.tokens.len() != rows
            || epoch.route == MeshRoute::Verify
            || (epoch.route == MeshRoute::Decode && rows != 1)
            || epoch.start_position != at
            || at + rows > cap
        {
            return Err(format!(
                "invalid Glimmer mesh epoch: {:?} of {rows} rows at {} (state at {at}, capacity {cap})",
                epoch.route, epoch.start_position
            ));
        }
        let vocab = self.bundle.config.vocab_size;
        if self.tokens.iter().any(|&token| token as usize >= vocab) {
            return Err("Glimmer mesh token is outside the vocabulary".into());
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
            return Err("the Glimmer trunk runs once, on owner 0".into());
        }
        self.ran = true;
        let MuseGlimmerBundle {
            config,
            weights,
            state,
            ..
        } = &mut *self.bundle;
        let pos = epoch.start_position as u32;
        match (epoch.route, self.tokens) {
            (MeshRoute::Decode, &[token]) => {
                decode_step_device(config, weights, state, gpu, token, pos)?
            }
            (_, tokens) => prefill_chunk(
                config,
                weights,
                state,
                gpu,
                tokens,
                pos,
                self.head.is_some(),
            )?,
        }
        if let Some(head) = self.head {
            let vocab = config.vocab_size;
            gpu.memcpy_dtod_auto(&head.logits.buf, &state.logits.buf, vocab * 4)
                .map_err(|e| format!("glimmer mesh head logits: {e:?}"))?;
            if let Some(top1) = head.top1 {
                // The legacy greedy pick's kernel: argmax kernels break ties
                // differently.
                let pick = gpu
                    .argmax_f32(&state.logits, vocab)
                    .map_err(|e| format!("glimmer mesh argmax: {e:?}"))?;
                gpu.memcpy_htod_auto(&top1.buf, &pick.to_le_bytes())
                    .map_err(|e| format!("glimmer mesh argmax upload: {e:?}"))?;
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
        Err("a Glimmer one-owner mesh has no band boundary".into())
    }

    fn apply_rank_marks(&mut self, owner: usize, epoch: &ForwardEpoch) -> Result<()> {
        self.require_prepared(epoch)?;
        if owner != 0 || !self.ran {
            return Err("Glimmer mesh marks before its trunk ran".into());
        }
        if self.bundle.state.n_tokens != epoch.start_position + epoch.actual_rows {
            return Err("Glimmer mesh state did not advance by the epoch's rows".into());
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

    /// The rollback: drop the turn's rows and the live conversation, as
    /// `ArchModel::reset_session_state` does.
    fn reset_rank(&mut self, owner: usize, _gpu: &mut Gpu, _epoch: &ForwardEpoch) -> Result<()> {
        if owner != 0 {
            return Err("unknown Glimmer mesh rank".into());
        }
        self.prepared = None;
        self.bundle.reset_session_state();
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
        // Unreachable: `checkpoint_rank` never issues a ticket.
    }
}

#[cfg(test)]
mod spec_target_tests {
    use super::*;

    struct ForeignScratch;
    impl SpecScratch for ForeignScratch {
        fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
            self
        }
        fn free(self: Box<Self>, _gpu: &mut Gpu) {}
    }

    #[test]
    fn trim_host_feature_rows_keeps_tail_window() {
        let mut buf: Vec<f32> = (0..12).map(|v| v as f32).collect();
        // 4 rows of 3 elems; keep last 2 rows (6 elems).
        trim_host_feature_rows(&mut buf, 3, 2);
        assert_eq!(buf, vec![6.0, 7.0, 8.0, 9.0, 10.0, 11.0]);
        // Keeping >= current rows is a no-op.
        trim_host_feature_rows(&mut buf, 3, 2);
        assert_eq!(buf, vec![6.0, 7.0, 8.0, 9.0, 10.0, 11.0]);
        // Zero row_elems or zero window is a safe no-op.
        trim_host_feature_rows(&mut buf, 0, 2);
        trim_host_feature_rows(&mut buf, 3, 0);
        assert_eq!(buf.len(), 6);
    }

    #[test]
    fn glimmer_spec_scratch_rejects_foreign_type() {
        let mut mine = GlimmerSpecScratch {
            block_size: 16,
            ticket: Some((10, 4)),
        };
        let s = glimmer_spec_scratch(&mut mine, "verify_block").unwrap();
        assert_eq!(s.block_size, 16);
        assert_eq!(s.ticket, Some((10, 4)));

        let mut foreign = ForeignScratch;
        let err = glimmer_spec_scratch(&mut foreign, "verify_block").unwrap_err();
        assert!(err.contains("not a GlimmerSpecScratch"), "{err}");
    }
}
