// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! MiniMax-M2 bindings for the shared engine loop and the runtime lane store
//! ([`hipfire_runtime::lane_store`], [`LaneStateFamily`]).
//!
//! The lanes' Q8 K/V live in one lane-major arena
//! ([`LaneBackingPolicy::ArenaCopy`]): lane `i` owns the `max_seq` rows from
//! row `i * max_seq`. A park copies the resident rows into the lane, so the
//! resident buffers never move. [`EpochRecipe::ExactLaneRows`] runs the
//! singleton-exact kernels of HIPF-1336 on up to 4 rows per forward; a load
//! without them runs each exact row as the one-row decode on its lane.
//! [`EpochRecipe::LaneRows`] runs one shared forward over every row
//! ([`forward::forward_lane_rows`]). A tile of up to 4 rows takes the exact
//! kernels too; a larger tile takes the batched kernels, whose rows can
//! drift. The tile spans the highest staged lane, so AR lanes match the
//! singleton only with `serve.continuous_batch_size` ≤ 4; a shared n-gram
//! verify of more than 4 rows can drift.
//!
//! A finished lane stays its conversation's record, and a park keeps the
//! resident turn's start as the lane's rewind mark. The runtime owns the
//! n-gram window drafters and the shared verify.

use crate::forward;
use crate::minimax::{MiniMaxConfig, MiniMaxState, MiniMaxWeights};
use crate::spec_impl::MiniMaxBundle;
use hipfire_config::LaneRowExact;
use hipfire_dispatch::pipeline::step_graph::{OpKind, StepGraph};
use hipfire_runtime::batch_exact::ExactAck;
use hipfire_runtime::lane_store::{LaneAlloc, LaneBackingPolicy, LaneStateFamily, LaneStore};
use hipfire_runtime::llama::KvCache;
use hipfire_runtime::mesh_family::{
    EpochHead, EpochInput, EpochRecipe, LaneCapture, LanePick, LaneRows, LaneSlots,
    LaneTransferError, MeshFamily, MeshLanes,
};
use hipfire_runtime::mesh_split::PlannedCollective;
use hipfire_runtime::multi_gpu::executor::{
    BoundaryIo, ForwardEpoch, MeshCheckpointId, MeshCheckpointKey, MeshRoute, MeshStepBindings,
    Result,
};
use hipfire_runtime::multi_gpu::Gpus;
use hipfire_runtime::spec::{SpecTarget, Speculator};
use hipfire_runtime::weight_manifest::{StateEntry, StateKind, WeightEntry};
use rdna_compute::{Gpu, GpuTensor};

pub(crate) const MINIMAX_BATCH_PREFILL_CHUNK: usize = 512;

/// Rows of one singleton-exact lane forward (the HIPF-1336 kernels' limit).
const EXACT_ROWS: usize = 4;

/// The one band of a one-owner MiniMax mesh: device 0.
pub fn device(gpus: &mut Gpus) -> Result<&mut Gpu> {
    match gpus.devices.as_mut_slice() {
        [gpu] => Ok(gpu),
        _ => Err("a MiniMax mesh runs on one owner".into()),
    }
}

/// Pure KV state manifest for the MiniMax-M2 decoder.
pub fn minimax_state_manifest(cfg: &MiniMaxConfig) -> Vec<StateEntry> {
    (0..cfg.num_hidden_layers)
        .map(|layer| StateEntry::new(StateKind::Kv { quant: "q8".into() }, layer))
        .collect()
}

/// Views of the store's arena, one per lane; never freed.
pub(crate) struct MiniMaxLanes {
    lanes: Vec<KvCache>,
    /// [`forward::lane_rows_exact_supported`] on this load.
    exact_rows: bool,
}

/// Shared engine state embedded in the MiniMax bundle.
pub struct MiniMaxEngineState {
    pub mesh_state: Vec<StateEntry>,
    live_tokens: Vec<u32>,
    /// The resident turn's reused prefix: a cancel rewinds there.
    resident_turn_start: usize,
    /// The token that opens each chat message; `None` without one.
    pub(crate) role_start: Option<u32>,
    lanes: Option<MiniMaxLanes>,
    lane_store: Option<LaneStore>,
    batched_prefill: bool,
}

impl MiniMaxEngineState {
    pub fn new(cfg: &MiniMaxConfig, weights: &MiniMaxWeights) -> Self {
        let batched_prefill = hipfire_config::developer_var_os("HIPFIRE_MINIMAX_BATCH_PREFILL")
            .is_none_or(|v| v != "0")
            && forward::forward_batch_supported(weights);
        Self {
            mesh_state: minimax_state_manifest(cfg),
            live_tokens: Vec::new(),
            resident_turn_start: 0,
            role_start: None,
            lanes: None,
            lane_store: None,
            batched_prefill,
        }
    }

    pub fn reset_live(&mut self) {
        self.live_tokens.clear();
        self.resident_turn_start = 0;
    }

    /// A forced advance can follow prefill. Neither the live tokens nor the
    /// cancel mark claim KV past the reused rows.
    pub(crate) fn mark_reused(&mut self, start: usize) {
        self.live_tokens.truncate(start);
        self.resident_turn_start = self.live_tokens.len();
    }

    pub fn free_gpu(self, gpu: &mut Gpu) {
        if let Some(store) = self.lane_store {
            store.free_gpu(gpu);
        }
    }

    /// The follow-up's render repeats a turn's prompt up to its generation
    /// header (`]~b]ai\n<think>\n` becomes `]~b]ai\n` + the visible answer):
    /// the start of the last message.
    pub fn record_required(&self, prompt: &[u32]) -> Option<usize> {
        let role = self.role_start?;
        prompt.iter().rposition(|&t| t == role).filter(|&at| at > 0)
    }

    /// Longest usable cached prefix, leaving one prompt row to produce logits.
    pub fn live_prefix_len(&self, prompt: &[u32], next_pos: usize, cap: usize) -> usize {
        let shared = hipfire_runtime::prefix::lcp(&self.live_tokens, prompt);
        if shared == 0 || shared >= prompt.len() {
            return 0;
        }
        shared.min(next_pos).min(cap)
    }

    pub fn commit_live_prefix(&mut self, consumed: &[u32], next_pos: &mut usize) {
        let keep = consumed.len().min(*next_pos);
        *next_pos = keep;
        self.live_tokens.clear();
        self.live_tokens.extend_from_slice(&consumed[..keep]);
    }

    pub fn begin_prompt(
        &mut self,
        state: &mut MiniMaxState,
        prompt: &[u32],
        reused: usize,
    ) -> Result<()> {
        if prompt.is_empty() || reused >= prompt.len() {
            return Err(format!(
                "minimax prefill: reusing {reused} of {} prompt tokens leaves nothing to compute",
                prompt.len()
            ));
        }
        if reused == 0 {
            state.reset();
            self.reset_live();
            return Ok(());
        }
        if reused > self.live_tokens.len()
            || reused > state.n_tokens
            || reused > state.max_seq
            || self.live_tokens[..reused] != prompt[..reused]
        {
            return Err(format!(
                "minimax prefill: cannot reuse {reused} tokens from live state at {}",
                state.n_tokens
            ));
        }
        state.n_tokens = reused;
        self.mark_reused(reused);
        Ok(())
    }

    pub fn next_prompt_rows(&self, state: &MiniMaxState, prompt: &[u32], limit: usize) -> usize {
        let remaining = prompt.len().saturating_sub(state.n_tokens);
        let chunk = if self.batched_prefill {
            MINIMAX_BATCH_PREFILL_CHUNK
        } else {
            1
        };
        remaining.min(limit).min(chunk)
    }

    pub fn with_bindings(
        &mut self,
        cfg: &MiniMaxConfig,
        weights: &MiniMaxWeights,
        state: &mut MiniMaxState,
        input: EpochInput<'_>,
        run: &mut dyn FnMut(&mut dyn MeshStepBindings) -> Result<()>,
    ) -> Result<()> {
        if input.device_token.is_some() {
            return Err("a MiniMax decode epoch takes its token from the host".into());
        }
        run(&mut MiniMaxEngineBindings {
            cfg,
            weights,
            state,
            engine: self,
            tokens: input.tokens,
            head: input.head,
            lanes: input.lanes,
            prepared: None,
            ran: false,
        })
    }
}

/// One lane epoch on the staged lanes; the resident state keeps its position.
fn run_lane_epoch(
    cfg: &MiniMaxConfig,
    weights: &MiniMaxWeights,
    state: &mut MiniMaxState,
    staged: &mut MiniMaxLanes,
    gpu: &mut Gpu,
    tokens: &[u32],
    rows: &LaneRows<'_>,
) -> Result<()> {
    let [arena] = rows.slots.arenas.as_slice() else {
        return Err("minimax lanes bind one Q8 KV arena".into());
    };
    if rows.slots.lane_capacity != state.max_seq {
        return Err("minimax lane capacity differs from the resident KV".into());
    }
    let LaneCapture::Head { output, picks } = rows.capture else {
        return Err("minimax lanes capture the one-row head".into());
    };
    let n = tokens.len();
    if picks.len() < n || rows.positions.len() != n {
        return Err("minimax lane epoch needs one pick and position per row".into());
    }
    let top1 = picks[..n]
        .contains(&LanePick::Top1)
        .then_some(output.top1)
        .flatten();
    match rows.recipe {
        EpochRecipe::LaneRows => forward::forward_lane_rows(
            cfg,
            weights,
            state,
            gpu,
            tokens,
            &forward::LaneRows {
                kv: arena,
                positions: rows.positions,
                row_lanes: rows.row_slot,
                active_mask: rows.active_mask,
                logits: output.logits,
                top1,
                // A tile within the exact kernels' rows costs about 2% more
                // and gives every live row the singleton's bits (no drift).
                exact: staged.exact_rows && tokens.len() <= EXACT_ROWS,
            },
        ),
        EpochRecipe::ExactLaneRows if staged.exact_rows => {
            let full = if n >= 64 { u64::MAX } else { (1u64 << n) - 1 };
            if rows.active_mask & full != full {
                return Err("minimax exact rows are compact: every row is live".into());
            }
            let slots = rows
                .row_slot
                .ok_or("minimax exact rows address each row by its lane")?;
            let vocab = cfg.vocab_size;
            // Each chunk is a byte-identical super-op of the one-row decode.
            for start in (0..n).step_by(EXACT_ROWS) {
                let end = (start + EXACT_ROWS).min(n);
                let logits = output
                    .logits
                    .try_sub_offset(start * vocab, (end - start) * vocab)?;
                let top1 = top1
                    .map(|top1| top1.try_sub_offset(start, end - start))
                    .transpose()?;
                forward::forward_lane_rows(
                    cfg,
                    weights,
                    state,
                    gpu,
                    &tokens[start..end],
                    &forward::LaneRows {
                        kv: arena,
                        positions: &rows.positions[start..end],
                        row_lanes: Some(&slots[start..end]),
                        active_mask: (1 << (end - start)) - 1,
                        logits: &logits,
                        top1: top1.as_ref(),
                        exact: true,
                    },
                )?;
            }
            Ok(())
        }
        EpochRecipe::ExactLaneRows => hipfire_dispatch::pipeline::singleton::run(
            tokens,
            rows.positions,
            rows.row_slot,
            |row, lane, token, position| {
                let kv = staged
                    .lanes
                    .get_mut(lane)
                    .ok_or_else(|| format!("minimax lane {lane} is not staged"))?;
                step_one(
                    cfg, weights, state, gpu, kv, token, position, &output, row, picks[row],
                )
            },
        ),
    }
}

/// `token` at `position` of a lane as its own one-row decode, with the lane's
/// KV swapped into the resident state for the step. The requested output goes
/// to row `row` of `head`.
#[allow(clippy::too_many_arguments)]
fn step_one(
    cfg: &MiniMaxConfig,
    weights: &MiniMaxWeights,
    state: &mut MiniMaxState,
    gpu: &mut Gpu,
    kv: &mut KvCache,
    token: u32,
    position: usize,
    head: &EpochHead<'_>,
    row: usize,
    pick: LanePick,
) -> Result<()> {
    let resident = state.n_tokens;
    let vocab = cfg.vocab_size;
    std::mem::swap(&mut state.kv, kv);
    let out =
        forward::decode_device(cfg, weights, state, gpu, token, position as u32).and_then(|()| {
            if pick == LanePick::Top1 {
                let top1 = head.top1.ok_or("minimax exact row has no argmax buffer")?;
                gpu.argmax_f32_batched(&state.logits, &top1.try_sub_offset(row, 1)?, vocab, 1)
                    .map_err(|e| format!("minimax lane argmax: {e:?}"))
            } else {
                let logits = head.logits.try_sub_offset(row * vocab, vocab)?;
                gpu.memcpy_dtod_auto(&logits.buf, &state.logits.buf, vocab * 4)
                    .map_err(|e| format!("minimax lane logits: {e:?}"))
            }
        });
    std::mem::swap(&mut state.kv, kv);
    state.n_tokens = resident;
    out
}

const NO_MESH: &str = "the MiniMax one-owner mesh keeps its session and rollback on the bundle";

struct MiniMaxEngineBindings<'a> {
    cfg: &'a MiniMaxConfig,
    weights: &'a MiniMaxWeights,
    state: &'a mut MiniMaxState,
    engine: &'a mut MiniMaxEngineState,
    tokens: &'a [u32],
    head: Option<EpochHead<'a>>,
    /// A lane epoch of the staged lanes; the resident state is not touched.
    lanes: Option<LaneRows<'a>>,
    prepared: Option<ForwardEpoch>,
    ran: bool,
}

impl MiniMaxEngineBindings<'_> {
    fn require_prepared(&self, epoch: &ForwardEpoch) -> Result<()> {
        if self.prepared != Some(*epoch) {
            return Err("MiniMax mesh epoch has not been prepared".into());
        }
        Ok(())
    }
}

impl MeshStepBindings for MiniMaxEngineBindings<'_> {
    fn prepare_epoch(&mut self, epoch: &ForwardEpoch) -> Result<()> {
        self.prepared = None;
        let rows = epoch.actual_rows;
        let at = self.state.n_tokens;
        let valid = match &self.lanes {
            Some(lanes) => {
                rows > 0
                    && epoch.route == MeshRoute::Decode
                    && epoch.route_rows == rows
                    && self.tokens.len() == rows
                    && lanes.positions.len() == rows
                    && lanes.row_slot.is_none_or(|slots| slots.len() == rows)
                    && self.head.is_none()
                    && self.engine.lanes.is_some()
            }
            None => {
                rows > 0
                    && epoch.route_rows == rows
                    && self.tokens.len() == rows
                    && epoch.route != MeshRoute::Verify
                    && (epoch.route != MeshRoute::Decode || rows == 1)
                    && epoch.start_position == at
                    && at
                        .checked_add(rows)
                        .is_some_and(|end| end <= self.state.max_seq)
            }
        };
        if !valid {
            return Err(format!(
                "invalid MiniMax mesh epoch: {:?} of {rows} rows at {} (state at {at}, capacity {}, lanes {})",
                epoch.route,
                epoch.start_position,
                self.state.max_seq,
                self.lanes.is_some()
            ));
        }
        if self
            .tokens
            .iter()
            .any(|&token| token as usize >= self.cfg.vocab_size)
        {
            return Err("MiniMax mesh token is outside the vocabulary".into());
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
        _ops: &[hipfire_dispatch::pipeline::step_graph::OpId],
    ) -> Result<()> {
        self.require_prepared(epoch)?;
        if owner != 0 || self.ran {
            return Err("the MiniMax trunk runs once, on owner 0".into());
        }
        self.ran = true;
        if let Some(rows) = &self.lanes {
            let staged = self
                .engine
                .lanes
                .as_mut()
                .ok_or("no MiniMax engine lanes staged")?;
            return run_lane_epoch(
                self.cfg,
                self.weights,
                self.state,
                staged,
                gpu,
                self.tokens,
                rows,
            );
        }
        match epoch.route {
            MeshRoute::Decode => {
                let token = self.tokens[0];
                forward::decode_graph_device(
                    self.cfg,
                    self.weights,
                    self.state,
                    gpu,
                    token,
                    epoch.start_position as u32,
                )
                .map_err(|e| format!("minimax decode forward: {e}"))?;
            }
            MeshRoute::Prefill if self.engine.batched_prefill => {
                let mut position = epoch.start_position;
                for chunk in self.tokens.chunks(MINIMAX_BATCH_PREFILL_CHUNK) {
                    forward::forward_rows(
                        self.cfg,
                        self.weights,
                        self.state,
                        gpu,
                        chunk,
                        position,
                        None,
                    )
                    .map_err(|e| format!("minimax batch prefill: {e}"))?;
                    position += chunk.len();
                }
            }
            MeshRoute::Prefill => {
                for (offset, &token) in self.tokens.iter().enumerate() {
                    forward::decode_device(
                        self.cfg,
                        self.weights,
                        self.state,
                        gpu,
                        token,
                        (epoch.start_position + offset) as u32,
                    )
                    .map_err(|e| format!("minimax prefill step: {e}"))?;
                }
            }
            MeshRoute::Verify => {
                return Err("MiniMax mesh bindings do not run verify epochs".into())
            }
        }
        if let Some(head) = self.head {
            if let Some(top1) = head.top1 {
                gpu.argmax_f32_batched(&self.state.logits, top1, self.cfg.vocab_size, 1)
                    .map_err(|e| format!("minimax mesh head argmax: {e:?}"))?;
            } else {
                gpu.memcpy_dtod_auto(
                    &head.logits.buf,
                    &self.state.logits.buf,
                    self.cfg.vocab_size * 4,
                )
                .map_err(|e| format!("minimax mesh head logits: {e:?}"))?;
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
        Err("a MiniMax one-owner mesh has no band boundary".into())
    }

    fn apply_rank_marks(&mut self, owner: usize, epoch: &ForwardEpoch) -> Result<()> {
        self.require_prepared(epoch)?;
        if owner != 0 || !self.ran {
            return Err("MiniMax mesh marks before its trunk ran".into());
        }
        if self.state.n_tokens != epoch.start_position + epoch.actual_rows {
            return Err("MiniMax mesh state did not advance by the epoch's rows".into());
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
            return Err("unknown MiniMax mesh rank".into());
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

impl MiniMaxBundle {
    pub fn uses_batched_prefill(&self) -> bool {
        self.engine.batched_prefill
    }

    /// Stage `n` lanes on the runtime lane store. `drafter` (n-gram only)
    /// makes them window lanes.
    pub fn stage_engine_lanes(
        &mut self,
        gpu: &mut Gpu,
        n: usize,
        sampled: bool,
        drafter: Option<&mut dyn Speculator>,
    ) -> Result<()> {
        hipfire_runtime::lane_store::stage_lanes(self, gpu, n, sampled, drafter)
    }

    pub fn engine_lanes_sampled(&self) -> Option<bool> {
        self.engine.lane_store.as_ref().map(LaneStore::sampled)
    }

    pub fn engine_lanes_exact(&self, row_budget: usize) -> Option<ExactAck> {
        self.engine
            .lane_store
            .as_ref()
            .map(|store| store.rows_exact(row_budget))
    }
}

impl LaneStateFamily for MiniMaxBundle {
    fn lane_slots(&self, gpu: &mut Gpu, n: usize) -> Result<LaneSlots> {
        let kv = &self.state.kv;
        if !kv.quant_q8 {
            return Err("minimax engine lanes require Q8 KV".into());
        }
        let rows = n
            .checked_mul(self.state.max_seq)
            .ok_or("minimax lane KV capacity overflow")?;
        let arena = KvCache::new_gpu_q8(gpu, kv.k_gpu.len(), kv.n_kv_heads, kv.head_dim, rows)
            .map_err(|e| format!("minimax lane KV arena: {e:?}"))?;
        Ok(LaneSlots {
            arenas: vec![arena],
            lane_capacity: self.state.max_seq,
        })
    }

    fn alloc_lane_state(
        &mut self,
        gpu: &mut Gpu,
        n: usize,
        slots: &LaneSlots,
        _exact: LaneRowExact,
    ) -> Result<LaneAlloc> {
        if !forward::forward_batch_supported(&self.weights) {
            return Err("MiniMax engine lanes need batched expert kernels".into());
        }
        if !(2..=64).contains(&n) {
            return Err(format!(
                "minimax engine lanes: lane count {n} outside 2..=64"
            ));
        }
        let [arena] = slots.arenas.as_slice() else {
            return Err("minimax lanes bind one Q8 KV arena".into());
        };
        let lanes = (0..n)
            .map(|lane| lane_view(gpu, arena, &self.state.kv, lane))
            .collect::<Result<Vec<_>>>()?;
        self.engine.lanes = Some(MiniMaxLanes {
            lanes,
            exact_rows: forward::lane_rows_exact_supported(
                gpu.arch_caps.is_gfx1151(),
                &self.config,
                &self.weights,
            ),
        });
        Ok(LaneAlloc {
            policy: LaneBackingPolicy::ArenaCopy,
            shared: true,
        })
    }

    fn free_lane_state(&mut self, _gpu: &mut Gpu) {
        self.engine.lanes = None;
    }

    fn lane_store(&self) -> Option<&LaneStore> {
        self.engine.lane_store.as_ref()
    }

    fn lane_store_mut(&mut self) -> &mut Option<LaneStore> {
        &mut self.engine.lane_store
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
        let staged = self
            .engine
            .lanes
            .as_ref()
            .ok_or("no MiniMax engine lanes staged")?;
        copy_rows(gpu, &staged.lanes[lane], &self.state.kv, rows)?;
        self.state.reset();
        self.engine.reset_live();
        Ok(())
    }

    fn keeps_records(&self) -> bool {
        true
    }

    fn turn_start(&self) -> usize {
        self.engine.resident_turn_start
    }

    /// The lane's committed rows (never a window's unrun last pick) become
    /// the live state. A window lane's n-gram state stays in the runtime's
    /// fork; the next request seeds the drafter from its prompt.
    fn transfer_to_resident(
        &mut self,
        gpus: &mut Gpus,
        lane: usize,
        tokens: &[u32],
        _drafter: Option<&mut dyn Speculator>,
    ) -> std::result::Result<(), LaneTransferError> {
        let gpu = device(gpus)?;
        let store = self
            .engine
            .lane_store
            .as_ref()
            .ok_or("no MiniMax engine lanes staged")?;
        let keep = tokens.len().min(store.position(lane));
        let staged = self
            .engine
            .lanes
            .as_ref()
            .ok_or("no MiniMax engine lanes staged")?;
        // A failed copy can already have overwritten part of the resident KV.
        copy_rows(gpu, &self.state.kv, &staged.lanes[lane], keep)
            .map_err(LaneTransferError::Transferred)?;
        self.state.n_tokens = keep;
        self.engine.live_tokens.clear();
        self.engine.live_tokens.extend_from_slice(&tokens[..keep]);
        self.engine.resident_turn_start = 0;
        Ok(())
    }

    fn swap_window_lane(&mut self, lane: usize, position: usize) -> &mut dyn SpecTarget {
        let kv = &mut self
            .engine
            .lanes
            .as_mut()
            .expect("staged window lanes")
            .lanes[lane];
        std::mem::swap(&mut self.state.kv, kv);
        self.state.n_tokens = position;
        self
    }

    fn verify_lanes(
        &mut self,
        gpu: &mut Gpu,
        tokens: &[u32],
        rows: &LaneRows<'_>,
        _picks: &mut Vec<u32>,
    ) -> Result<()> {
        let staged = self
            .engine
            .lanes
            .as_mut()
            .ok_or("no MiniMax engine lanes staged")?;
        run_lane_epoch(
            &self.config,
            &self.weights,
            &mut self.state,
            staged,
            gpu,
            tokens,
            rows,
        )
    }
}

impl MeshFamily for MiniMaxBundle {
    fn step_graph(&self, head: bool, top1: bool) -> Result<StepGraph> {
        hipfire_runtime::mesh_family::dense_kv_step_graph(
            "MiniMax",
            self.config.num_hidden_layers,
            self.config.hidden_size,
            self.config.kv_dim(),
            self.config.vocab_size,
            OpKind::Moe,
            head,
            top1,
        )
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
                "a MiniMax load runs on a one-owner mesh, not {n} devices"
            )),
        }
    }

    fn position(&self) -> usize {
        self.state.n_tokens
    }

    fn begin_prompt(&mut self, _gpus: &mut Gpus, prompt: &[u32], reused: usize) -> Result<()> {
        self.engine.begin_prompt(&mut self.state, prompt, reused)
    }

    fn next_prompt_rows(
        &mut self,
        _gpus: &mut Gpus,
        prompt: &[u32],
        limit: usize,
    ) -> Result<usize> {
        Ok(self.engine.next_prompt_rows(&self.state, prompt, limit))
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
        self.engine
            .with_bindings(&self.config, &self.weights, &mut self.state, input, run)
    }

    fn mesh_lanes(&mut self) -> Option<&mut dyn MeshLanes> {
        self.engine
            .lane_store
            .is_some()
            .then_some(self as &mut dyn MeshLanes)
    }
}

fn lane_view(gpu: &mut Gpu, arena: &KvCache, template: &KvCache, lane: usize) -> Result<KvCache> {
    let lane_bytes = template
        .max_seq
        .checked_mul(q8_row_bytes(template))
        .ok_or("MiniMax lane KV byte count overflow")?;
    if !lane_bytes.is_multiple_of(4) {
        return Err(format!(
            "MiniMax lane KV: {lane_bytes} lane bytes are not whole words"
        ));
    }
    let lane_words = lane_bytes / 4;
    let offset = lane
        .checked_mul(lane_words)
        .ok_or("MiniMax lane KV offset overflow")?;
    let views = |tensors: &[GpuTensor]| {
        tensors
            .iter()
            .map(|tensor| tensor.try_sub_offset(offset, lane_words))
            .collect::<std::result::Result<Vec<_>, String>>()
    };
    let mut view = KvCache::new_gpu_q8(
        gpu,
        0,
        template.n_kv_heads,
        template.head_dim,
        template.max_seq,
    )
    .map_err(|e| format!("MiniMax lane KV view: {e:?}"))?;
    view.k_gpu = views(&arena.k_gpu)?;
    view.v_gpu = views(&arena.v_gpu)?;
    Ok(view)
}

fn q8_row_bytes(kv: &KvCache) -> usize {
    kv.n_kv_heads * (kv.head_dim / 32) * 34
}

fn copy_rows(gpu: &mut Gpu, dst: &KvCache, src: &KvCache, rows: usize) -> Result<()> {
    if rows > dst.max_seq || rows > src.max_seq || dst.k_gpu.len() != src.k_gpu.len() {
        return Err("MiniMax lane KV copy has incompatible shapes".into());
    }
    let bytes = rows
        .checked_mul(q8_row_bytes(src))
        .ok_or("MiniMax lane KV copy size overflow")?;
    for (destination, source) in dst
        .k_gpu
        .iter()
        .chain(&dst.v_gpu)
        .zip(src.k_gpu.iter().chain(&src.v_gpu))
    {
        gpu.memcpy_dtod_at_auto(&destination.buf, 0, &source.buf, 0, bytes)
            .map_err(|e| format!("MiniMax lane KV copy: {e:?}"))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forced_advance_cannot_extend_the_reused_prefix() {
        let mut engine = MiniMaxEngineState {
            mesh_state: vec![],
            live_tokens: vec![1, 2, 3, 4, 5],
            resident_turn_start: 0,
            role_start: None,
            lanes: None,
            lane_store: None,
            batched_prefill: false,
        };
        engine.mark_reused(3);
        engine.mark_reused(6);
        let next = [1, 2, 3, 4, 5, 6, 7];
        assert_eq!(engine.live_prefix_len(&next, 6, 8), 3);
        // A cancel of this turn rewinds to the reused prefix, not past it.
        assert_eq!(
            hipfire_runtime::mesh_family::dense_turn_mark(engine.resident_turn_start, &next),
            Some(3)
        );
        engine.mark_reused(0);
        assert_eq!(engine.live_prefix_len(&next, 6, 8), 0);
        assert_eq!(engine.resident_turn_start, 0);
    }

    #[test]
    fn a_record_requires_the_prompt_before_its_generation_header() {
        let mut engine = MiniMaxEngineState {
            mesh_state: vec![],
            live_tokens: vec![],
            resident_turn_start: 0,
            role_start: Some(9),
            lanes: None,
            lane_store: None,
            batched_prefill: false,
        };
        // system, user, then the generation header `9 ai <think>`.
        assert_eq!(
            engine.record_required(&[9, 1, 2, 9, 3, 4, 9, 5, 6]),
            Some(6)
        );
        assert_eq!(engine.record_required(&[9, 1, 2]), None);
        engine.role_start = None;
        assert_eq!(engine.record_required(&[9, 1, 2, 9, 5]), None);
    }
}
