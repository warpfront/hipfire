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
    glimmer_lm_head_device, glimmer_lm_head_logits_device, glimmer_prefill_chunk_size, htod_i32,
    prefill_chunk, prefill_with_capture, rollback_to, verify_block_with_capture, RowsScratch,
};
use crate::glimmer::{GlimmerState, GlimmerWeights, GLIMMER_MAX_SPEC_BLOCK};
use crate::lanes;
use crate::program::LaneKv;
use hipfire_config::LaneRowExact;
use hipfire_dispatch::pipeline::sandwich::RowLanes;
use hipfire_dispatch::pipeline::step_graph::{OpId, OpKind, StepGraph};
use hipfire_runtime::batch_exact::ExactAck;
use hipfire_runtime::lane_store::{LaneAlloc, LaneBackingPolicy, LaneStateFamily, LaneStore};
use hipfire_runtime::llama::{argmax, KvCache};
use hipfire_runtime::mesh_family::{
    adaptive_prompt_limit, dense_kv_step_graph, EpochHead, EpochInput, EpochRecipe, LaneCapture,
    LanePick, LaneRows, LaneSlots, LaneTransferError, MeshFamily, MeshLanes,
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
use rdna_compute::{DType, Gpu, GpuTensor};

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
            lanes: input.lanes,
            prepared: None,
            ran: false,
        })
    }

    fn mesh_lanes(&mut self) -> Option<&mut dyn MeshLanes> {
        self.lane_store
            .is_some()
            .then_some(self as &mut dyn MeshLanes)
    }
}

/// The family half of the engine lanes: the runtime's [`LaneStore`] holds
/// the lane table and the lane-major arenas (sliding, then full), which a
/// compact tile addresses by its row map
/// ([`LaneBackingPolicy::CompactArenaCopy`]).
pub struct EngineLanes {
    /// Each lane as KV caches of the resident state's shape (views of the
    /// store's arenas) for the one-row decode.
    views: Vec<(KvCache, KvCache)>,
    scratch: RowsScratch,
    /// `[lanes]` i32 lane of each row of a tile.
    row_lanes: GpuTensor,
}

impl EngineLanes {
    /// The views own nothing: the store frees the arenas.
    pub(crate) fn free_gpu(self, gpu: &mut Gpu) {
        self.scratch.free(gpu);
        let _ = gpu.free_tensor(self.row_lanes);
    }
}

impl MuseGlimmerBundle {
    /// Stage `n` engine lanes on the runtime lane store. AR rows only: a
    /// DFlash load keeps its legacy loop.
    pub fn stage_engine_lanes(&mut self, gpu: &mut Gpu, n: usize, sampled: bool) -> Result<()> {
        if self.drafter.is_some() || !self.dflash_extract_layers.is_empty() {
            return Err("a Glimmer DFlash load stages no engine lanes".into());
        }
        hipfire_runtime::lane_store::stage_lanes(self, gpu, n, sampled, None)
    }

    pub fn engine_lanes_sampled(&self) -> Option<bool> {
        self.lane_store.as_ref().map(LaneStore::sampled)
    }

    /// The `serve.batch_exact` ack: rows of the row-exact class and lone rows
    /// run the singleton decode on their lane.
    pub fn engine_lanes_exact(&self, row_budget: usize) -> Option<ExactAck> {
        self.lane_store
            .as_ref()
            .map(|store| store.rows_exact(row_budget))
    }
}

impl LaneStateFamily for MuseGlimmerBundle {
    /// A lane holds what the resident state holds, so a lane swaps into it
    /// for the one-row decode.
    fn lane_slots(&self, gpu: &mut Gpu, n: usize) -> Result<LaneSlots> {
        let cap = self.state.max_seq;
        let (sliding, full) = lanes::alloc_arenas(gpu, &self.config, n, cap)?;
        Ok(LaneSlots {
            arenas: vec![sliding, full],
            lane_capacity: cap,
        })
    }

    fn alloc_lane_state(
        &mut self,
        gpu: &mut Gpu,
        n: usize,
        slots: &LaneSlots,
        _exact: LaneRowExact,
    ) -> Result<LaneAlloc> {
        let [sliding, full] = slots.arenas.as_slice() else {
            return Err("glimmer lanes bind a sliding and a full Q8 KV arena".into());
        };
        let views = (0..n)
            .map(|lane| {
                lanes::lane_views(
                    gpu,
                    &self.config,
                    (sliding, full),
                    slots.lane_capacity,
                    lane,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let scratch = RowsScratch::alloc(gpu, &self.config, n)?;
        let row_lanes = match gpu.alloc_tensor(&[n], DType::F32) {
            Ok(t) => t,
            Err(e) => {
                scratch.free(gpu);
                return Err(format!("glimmer lane row map: {e:?}"));
            }
        };
        self.engine_lanes = Some(EngineLanes {
            views,
            scratch,
            row_lanes,
        });
        Ok(LaneAlloc {
            policy: LaneBackingPolicy::CompactArenaCopy,
            shared: true,
        })
    }

    fn free_lane_state(&mut self, gpu: &mut Gpu) {
        if let Some(staged) = self.engine_lanes.take() {
            staged.free_gpu(gpu);
        }
    }

    fn lane_store(&self) -> Option<&LaneStore> {
        self.lane_store.as_ref()
    }

    fn lane_store_mut(&mut self) -> &mut Option<LaneStore> {
        &mut self.lane_store
    }

    fn transfer_to_lane(
        &mut self,
        gpus: &mut Gpus,
        lane: usize,
        rows: usize,
        _prompt: &[u32],
        _ran: &[u32],
    ) -> std::result::Result<(), LaneTransferError> {
        let gpu = device(gpus)?;
        let store = self.lane_store.as_ref().ok_or("no glimmer engine lanes")?;
        let [sliding, full] = store.slots().arenas.as_slice() else {
            return Err("glimmer lanes bind a sliding and a full Q8 KV arena".into());
        };
        let cap = store.slots().lane_capacity;
        // The lane is not taken until the copy succeeded.
        lanes::copy_rows(
            gpu,
            &self.config,
            &self.state,
            (sliding, full),
            cap,
            lane,
            rows,
            true,
        )?;
        self.reset_session_state();
        Ok(())
    }

    fn keeps_records(&self) -> bool {
        true
    }

    /// The lane's committed rows become the live conversation.
    fn transfer_to_resident(
        &mut self,
        gpus: &mut Gpus,
        lane: usize,
        tokens: &[u32],
        drafter: Option<&mut dyn Speculator>,
    ) -> std::result::Result<(), LaneTransferError> {
        if drafter.is_some() {
            return Err("glimmer lanes hold no draft state".into());
        }
        let gpu = device(gpus)?;
        // Checked before the reset: a refusal leaves the resident state intact.
        let store = self.lane_store.as_ref().ok_or("no glimmer engine lanes")?;
        if store.slots().arenas.len() != 2 {
            return Err("glimmer lanes bind a sliding and a full Q8 KV arena".into());
        }
        let keep = tokens.len().min(store.position(lane));
        self.reset_session_state();
        let MuseGlimmerBundle {
            config,
            state,
            lane_store,
            live_tokens,
            ..
        } = self;
        let store = lane_store.as_ref().ok_or("no glimmer engine lanes")?;
        let [sliding, full] = store.slots().arenas.as_slice() else {
            return Err("glimmer lanes bind a sliding and a full Q8 KV arena".into());
        };
        // A failed copy can already have overwritten part of the resident KV.
        // The map is a no-op on the contiguous backend.
        for kv in [&mut state.kv_sliding, &mut state.kv_full] {
            kv.ensure_mapped_capacity(gpu, keep)
                .map_err(|e| LaneTransferError::Transferred(format!("glimmer lane map: {e:?}")))?;
        }
        lanes::copy_rows(
            gpu,
            config,
            state,
            (sliding, full),
            store.slots().lane_capacity,
            lane,
            keep,
            false,
        )
        .map_err(LaneTransferError::Transferred)?;
        state.n_tokens = keep;
        live_tokens.extend_from_slice(&tokens[..keep]);
        Ok(())
    }

    fn runs_windows(&self) -> bool {
        false
    }

    /// The lanes run no windows (`runs_windows`), so the store never calls this.
    fn swap_window_lane(&mut self, _lane: usize, _position: usize) -> &mut dyn SpecTarget {
        unreachable!("glimmer lanes run no speculative windows")
    }

    fn verify_lanes(
        &mut self,
        _gpu: &mut Gpu,
        _tokens: &[u32],
        _rows: &LaneRows<'_>,
        _picks: &mut Vec<u32>,
    ) -> Result<()> {
        Err("glimmer lanes run no speculative windows".into())
    }
}

/// One lane epoch; the resident state keeps its position. A
/// [`EpochRecipe::LaneRows`] epoch runs one shared forward
/// ([`lanes::forward_lane_rows`]) over its rows; a row that the shared head
/// cannot serve (logits from a head without batched logits), a lone row and
/// every [`EpochRecipe::ExactLaneRows`] row run the one-row decode on their
/// lane.
fn run_lane_epoch(
    bundle: &mut MuseGlimmerBundle,
    gpu: &mut Gpu,
    tokens: &[u32],
    rows: &LaneRows<'_>,
) -> Result<()> {
    let [sliding, full] = rows.slots.arenas.as_slice() else {
        return Err("glimmer lanes bind a sliding and a full Q8 KV arena".into());
    };
    let LaneCapture::Head { output, picks } = rows.capture else {
        return Err("glimmer lanes capture the one-row head".into());
    };
    let n = tokens.len();
    if picks.len() < n || rows.positions.len() != n {
        return Err("glimmer lane epoch needs one pick and position per row".into());
    }
    // The one-row decode writes the lane's view unchecked: a row past the
    // lane would write the next lane.
    if let Some(&p) = rows
        .positions
        .iter()
        .find(|&&p| p >= rows.slots.lane_capacity)
    {
        return Err(format!(
            "glimmer lane row at {p} past capacity {}",
            rows.slots.lane_capacity
        ));
    }
    let MuseGlimmerBundle {
        config,
        weights,
        state,
        engine_lanes,
        ..
    } = bundle;
    let staged = engine_lanes.as_mut().ok_or("no glimmer engine lanes")?;
    let lane = |r: usize| rows.row_slot.map_or(r, |slots| slots[r]);
    let (solo, mask) = split_lane_rows(
        rows.recipe == EpochRecipe::LaneRows,
        glimmer_batched_logits_available(config, weights),
        rows.active_mask,
        &picks[..n],
    );
    if mask != 0 {
        // An identity map binds no map: the full-mask, full-causal layers then
        // keep the unmapped lane attention kernel of the padded tile.
        let row_lanes = match rows.row_slot.filter(|slots| !is_identity(slots)) {
            Some(slots) => {
                let map = staged.row_lanes.try_sub_offset(0, n)?;
                htod_i32(gpu, &map, slots.iter().map(|&l| l as i32))?;
                Some(map)
            }
            None => None,
        };
        let lanes = LaneKv {
            sliding,
            full,
            lane_capacity: rows.slots.lane_capacity,
            active_mask: mask,
            row_lanes: row_lanes.as_ref().map(|map| RowLanes {
                map,
                lanes: staged.views.len(),
            }),
        };
        let s = lanes::forward_lane_rows(
            gpu,
            config,
            weights,
            state,
            &staged.scratch,
            staged.views.len(),
            lanes,
            tokens,
            rows.positions,
        )?;
        glimmer_lm_head_device(
            gpu,
            config,
            weights,
            &s.x,
            n,
            &state.logits,
            output.logits,
            output.top1.unwrap_or(&state.argmax_batch),
            None,
        )?;
    }
    for r in solo {
        let kv = staged
            .views
            .get_mut(lane(r))
            .ok_or_else(|| format!("glimmer lane {} is not staged", lane(r)))?;
        decode_lane_row(
            config,
            weights,
            state,
            gpu,
            kv,
            tokens[r],
            rows.positions[r],
            &output,
            r,
            picks[r],
        )?;
    }
    Ok(())
}

/// Row `r` holds lane `r` for every row.
fn is_identity(slots: &[usize]) -> bool {
    slots.iter().enumerate().all(|(row, &lane)| row == lane)
}

/// The live rows of a lane epoch that run the one-row decode, and the mask of
/// the shared forward over the others (0: no shared forward). A `shared`
/// epoch shares every row except a logits row when the LM head has no
/// batched logits; fewer than 2 shared rows run alone.
fn split_lane_rows(
    shared: bool,
    batched_logits: bool,
    active_mask: u64,
    picks: &[LanePick],
) -> (Vec<usize>, u64) {
    let live = |r: usize| active_mask >> r & 1 == 1;
    let solo: Vec<usize> = (0..picks.len())
        .filter(|&r| live(r) && (!shared || (!batched_logits && picks[r] != LanePick::Top1)))
        .collect();
    let mask = solo.iter().fold(active_mask, |m, &r| m & !(1 << r));
    if mask.count_ones() >= 2 {
        (solo, mask)
    } else {
        ((0..picks.len()).filter(|&r| live(r)).collect(), 0)
    }
}

/// `token` at `position` of a lane as the singleton decode, with the lane's
/// KV views swapped into the resident state for the step (the resident
/// cursor is kept). The requested output goes to row `row` of `head`.
#[allow(clippy::too_many_arguments)]
fn decode_lane_row(
    config: &GlimmerConfig,
    weights: &GlimmerWeights,
    state: &mut GlimmerState,
    gpu: &mut Gpu,
    (sliding, full): &mut (KvCache, KvCache),
    token: u32,
    position: usize,
    head: &EpochHead<'_>,
    row: usize,
    pick: LanePick,
) -> Result<()> {
    let resident = state.n_tokens;
    let vocab = config.vocab_size;
    std::mem::swap(&mut state.kv_sliding, sliding);
    std::mem::swap(&mut state.kv_full, full);
    let out =
        decode_step_device(config, weights, state, gpu, token, position as u32).and_then(|()| {
            if pick == LanePick::Top1 {
                let top1 = head.top1.ok_or("glimmer lane row has no argmax buffer")?;
                // The singleton's greedy kernel: argmax kernels break ties
                // differently.
                let pick = gpu
                    .argmax_f32(&state.logits, vocab)
                    .map_err(|e| format!("glimmer lane argmax: {e:?}"))?;
                gpu.memcpy_htod_auto(&top1.try_sub_offset(row, 1)?.buf, &pick.to_le_bytes())
                    .map_err(|e| format!("glimmer lane argmax upload: {e:?}"))
            } else {
                let logits = head.logits.try_sub_offset(row * vocab, vocab)?;
                gpu.memcpy_dtod_auto(&logits.buf, &state.logits.buf, vocab * 4)
                    .map_err(|e| format!("glimmer lane logits: {e:?}"))
            }
        });
    std::mem::swap(&mut state.kv_sliding, sliding);
    std::mem::swap(&mut state.kv_full, full);
    state.n_tokens = resident;
    out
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
    /// A lane epoch of the staged lanes; the resident state is not touched.
    lanes: Option<LaneRows<'a>>,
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
        let valid = match &self.lanes {
            Some(lanes) => {
                rows > 0
                    && epoch.route == MeshRoute::Decode
                    && epoch.route_rows == rows
                    && self.tokens.len() == rows
                    && lanes.positions.len() == rows
                    && lanes.row_slot.is_none_or(|slots| slots.len() == rows)
                    && self.head.is_none()
                    && self.bundle.engine_lanes.is_some()
            }
            None => {
                rows > 0
                    && epoch.route_rows == rows
                    && self.tokens.len() == rows
                    && epoch.route != MeshRoute::Verify
                    && (epoch.route != MeshRoute::Decode || rows == 1)
                    && epoch.start_position == at
                    && at + rows <= cap
            }
        };
        if !valid {
            return Err(format!(
                "invalid Glimmer mesh epoch: {:?} of {rows} rows at {} (state at {at}, capacity {cap}, lanes {})",
                epoch.route,
                epoch.start_position,
                self.lanes.is_some()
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
        if let Some(rows) = self.lanes {
            return run_lane_epoch(self.bundle, gpu, self.tokens, &rows);
        }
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

    #[test]
    fn lane_rows_share_unless_exact_or_unservable_logits() {
        use LanePick::{SampledLogits as S, Top1 as T};
        // Exact epochs and lone rows never share.
        assert_eq!(
            split_lane_rows(false, true, 0b111, &[T, T, T]),
            (vec![0, 1, 2], 0)
        );
        assert_eq!(split_lane_rows(true, true, 0b100, &[T, T, T]), (vec![2], 0));
        // A batched head serves logits rows in the shared forward.
        assert_eq!(
            split_lane_rows(true, true, 0b111, &[T, S, T]),
            (vec![], 0b111)
        );
        // Without batched logits a logits row runs alone, the rest share.
        assert_eq!(
            split_lane_rows(true, false, 0b111, &[T, S, T]),
            (vec![1], 0b101)
        );
        // ... unless fewer than 2 rows remain to share.
        assert_eq!(
            split_lane_rows(true, false, 0b111, &[S, S, T]),
            (vec![0, 1, 2], 0)
        );
        // Masked rows of a padded tile neither share nor run alone.
        assert_eq!(
            split_lane_rows(true, false, 0b1101, &[T, S, T, T]),
            (vec![], 0b1101)
        );
    }

    #[test]
    fn only_rows_on_their_own_lanes_skip_the_map() {
        assert!(is_identity(&[0, 1, 2]));
        assert!(!is_identity(&[1, 2]), "sparse");
        assert!(!is_identity(&[1, 0]), "permuted");
        assert!(!is_identity(&[0, 2]), "gap");
    }
}
