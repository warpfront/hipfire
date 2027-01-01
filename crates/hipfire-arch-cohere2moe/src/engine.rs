// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Cohere2-MoE bindings for the opt-in shared engine loop and lane store.

use crate::cohere2moe::{Cohere2MoeState, Cohere2MoeWeights};
use crate::config::Cohere2MoeConfig;
use crate::forward;
use crate::spec_impl::Cohere2MoeBundle;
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
use rdna_compute::kv_slots::KvSlotDesc;
use rdna_compute::{DType, Gpu, GpuTensor};

pub(crate) const COHERE_BATCH_PREFILL_CHUNK: usize = 256;
const MAX_LANE_ROWS: usize = 64;

/// The one-owner Cohere2 mesh: device 0.
pub(crate) fn device(gpus: &mut Gpus) -> Result<&mut Gpu> {
    match gpus.devices.as_mut_slice() {
        [gpu] => Ok(gpu),
        _ => Err("a Cohere2-MoE mesh runs on one owner".into()),
    }
}

fn cohere_state_manifest(cfg: &Cohere2MoeConfig) -> Vec<StateEntry> {
    (0..cfg.num_hidden_layers)
        .map(|layer| StateEntry::new(StateKind::Kv { quant: "q8".into() }, layer))
        .collect()
}

struct CohereLanes {
    views: Vec<KvCache>,
    exact_rows: bool,
    exact_windows: bool,
    positions: GpuTensor,
    slot_descs: GpuTensor,
    row_slots: GpuTensor,
    position_bytes: Vec<u8>,
    row_slot_bytes: Vec<u8>,
}

impl CohereLanes {
    fn free_gpu(self, gpu: &mut Gpu) {
        let _ = gpu.free_tensor(self.positions);
        let _ = gpu.free_tensor(self.slot_descs);
        let _ = gpu.free_tensor(self.row_slots);
    }

    fn upload_rows(
        &mut self,
        gpu: &mut Gpu,
        positions: &[usize],
        row_slots: Option<&[usize]>,
    ) -> Result<()> {
        if positions.len() > MAX_LANE_ROWS
            || row_slots.is_some_and(|slots| slots.len() != positions.len())
        {
            return Err(format!(
                "cohere2moe lane row scratch: {} positions, row slots {:?}, capacity {MAX_LANE_ROWS}",
                positions.len(),
                row_slots.map(<[usize]>::len)
            ));
        }
        self.position_bytes.clear();
        self.row_slot_bytes.clear();
        for (row, &position) in positions.iter().enumerate() {
            let position = i32::try_from(position)
                .map_err(|_| format!("cohere2moe lane position {position} exceeds i32"))?;
            self.position_bytes
                .extend_from_slice(&position.to_ne_bytes());
            let lane = row_slots.map_or(row, |slots| slots[row]);
            let lane = i32::try_from(lane)
                .map_err(|_| format!("cohere2moe lane slot {lane} exceeds i32"))?;
            self.row_slot_bytes.extend_from_slice(&lane.to_ne_bytes());
        }
        gpu.hip
            .memcpy_htod(&self.positions.buf, &self.position_bytes)
            .map_err(|e| format!("cohere2moe lane positions: {e:?}"))?;
        gpu.hip
            .memcpy_htod(&self.row_slots.buf, &self.row_slot_bytes)
            .map_err(|e| format!("cohere2moe lane row slots: {e:?}"))?;
        Ok(())
    }
}

/// State retained by the Cohere2-MoE engine family and its lane adapter.
pub(crate) struct Cohere2MoeEngineState {
    mesh_state: Vec<StateEntry>,
    live_tokens: Vec<u32>,
    resident_turn_start: usize,
    lanes: Option<CohereLanes>,
    lane_store: Option<LaneStore>,
    batched_prefill: bool,
}

impl Cohere2MoeEngineState {
    pub(crate) fn new(cfg: &Cohere2MoeConfig, weights: &Cohere2MoeWeights) -> Self {
        Self {
            mesh_state: cohere_state_manifest(cfg),
            live_tokens: Vec::new(),
            resident_turn_start: 0,
            lanes: None,
            lane_store: None,
            batched_prefill: forward::forward_batch_supported(weights),
        }
    }

    pub(crate) fn reset_live(&mut self) {
        self.live_tokens.clear();
        self.resident_turn_start = 0;
    }

    pub(crate) fn mark_reused(&mut self, start: usize) {
        self.live_tokens.truncate(start);
        self.resident_turn_start = self.live_tokens.len();
    }

    pub(crate) fn live_prefix_len(&self, prompt: &[u32], next_pos: usize, cap: usize) -> usize {
        live_prefix_len(&self.live_tokens, prompt, next_pos, cap)
    }

    pub(crate) fn commit_live_prefix(&mut self, consumed: &[u32], next_pos: &mut usize) {
        commit_live_prefix(&mut self.live_tokens, consumed, next_pos);
    }

    pub(crate) fn begin_prompt(
        &mut self,
        state: &mut Cohere2MoeState,
        prompt: &[u32],
        reused: usize,
    ) -> Result<()> {
        if prompt.is_empty() || reused >= prompt.len() {
            return Err(format!(
                "cohere2moe prefill: reusing {reused} of {} prompt tokens leaves nothing to compute",
                prompt.len()
            ));
        }
        if reused == 0 {
            state.n_tokens = 0;
            self.reset_live();
            return Ok(());
        }
        if reused > self.live_tokens.len()
            || reused > state.n_tokens
            || reused > state.max_seq
            || self.live_tokens[..reused] != prompt[..reused]
        {
            return Err(format!(
                "cohere2moe prefill: cannot reuse {reused} tokens from live state at {}",
                state.n_tokens
            ));
        }
        state.n_tokens = reused;
        self.mark_reused(reused);
        Ok(())
    }

    fn next_prompt_rows(&self, state: &Cohere2MoeState, prompt: &[u32], limit: usize) -> usize {
        prompt
            .len()
            .saturating_sub(state.n_tokens)
            .min(limit)
            .min(if self.batched_prefill {
                COHERE_BATCH_PREFILL_CHUNK
            } else {
                1
            })
    }

    fn with_bindings(
        &mut self,
        cfg: &Cohere2MoeConfig,
        weights: &Cohere2MoeWeights,
        state: &mut Cohere2MoeState,
        input: EpochInput<'_>,
        run: &mut dyn FnMut(&mut dyn MeshStepBindings) -> Result<()>,
    ) -> Result<()> {
        if input.device_token.is_some() {
            return Err("a Cohere2-MoE decode epoch takes its token from the host".into());
        }
        run(&mut Cohere2MoeEngineBindings {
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

    pub(crate) fn engine_lanes_sampled(&self) -> Option<bool> {
        self.lane_store.as_ref().map(LaneStore::sampled)
    }

    pub(crate) fn engine_lanes_exact(&self, row_budget: usize) -> Option<ExactAck> {
        self.lane_store
            .as_ref()
            .map(|store| store.rows_exact(row_budget))
    }

    pub(crate) fn free_gpu(self, gpu: &mut Gpu) {
        if let Some(lanes) = self.lanes {
            lanes.free_gpu(gpu);
        }
        if let Some(store) = self.lane_store {
            store.free_gpu(gpu);
        }
    }
}

fn live_prefix_len(live_tokens: &[u32], prompt: &[u32], next_pos: usize, cap: usize) -> usize {
    let shared = hipfire_runtime::prefix::lcp(live_tokens, prompt);
    if shared == 0 || shared >= prompt.len() {
        0
    } else {
        shared.min(next_pos).min(cap)
    }
}

fn commit_live_prefix(live_tokens: &mut Vec<u32>, consumed: &[u32], next_pos: &mut usize) {
    let keep = consumed.len().min(*next_pos);
    *next_pos = keep;
    live_tokens.clear();
    live_tokens.extend_from_slice(&consumed[..keep]);
}

const NO_MESH: &str = "the Cohere2-MoE one-owner mesh keeps its session and rollback on the bundle";

struct Cohere2MoeEngineBindings<'a> {
    cfg: &'a Cohere2MoeConfig,
    weights: &'a Cohere2MoeWeights,
    state: &'a mut Cohere2MoeState,
    engine: &'a mut Cohere2MoeEngineState,
    tokens: &'a [u32],
    head: Option<EpochHead<'a>>,
    lanes: Option<LaneRows<'a>>,
    prepared: Option<ForwardEpoch>,
    ran: bool,
}

impl Cohere2MoeEngineBindings<'_> {
    fn require_prepared(&self, epoch: &ForwardEpoch) -> Result<()> {
        if self.prepared != Some(*epoch) {
            return Err("Cohere2-MoE mesh epoch has not been prepared".into());
        }
        Ok(())
    }
}

impl MeshStepBindings for Cohere2MoeEngineBindings<'_> {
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
                "invalid Cohere2-MoE mesh epoch: {:?} of {rows} rows at {} (state at {at}, capacity {}, lanes {})",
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
            return Err("Cohere2-MoE mesh token is outside the vocabulary".into());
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
            return Err("the Cohere2-MoE trunk runs once, on owner 0".into());
        }
        self.ran = true;
        if let Some(rows) = &self.lanes {
            let staged = self
                .engine
                .lanes
                .as_mut()
                .ok_or("no Cohere2-MoE engine lanes staged")?;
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
            MeshRoute::Decode => forward::decode_device(
                self.cfg,
                self.weights,
                self.state,
                gpu,
                self.tokens[0],
                epoch.start_position as u32,
            )
            .map_err(|e| format!("cohere2moe decode forward: {e}"))?,
            MeshRoute::Prefill if self.engine.batched_prefill => {
                forward::forward_batch_device(
                    self.cfg,
                    self.weights,
                    self.state,
                    gpu,
                    self.tokens,
                    epoch.start_position,
                )
                .map_err(|e| format!("cohere2moe batch prefill: {e}"))?;
            }
            MeshRoute::Prefill if self.tokens.len() == 1 => forward::decode_device(
                self.cfg,
                self.weights,
                self.state,
                gpu,
                self.tokens[0],
                epoch.start_position as u32,
            )
            .map_err(|e| format!("cohere2moe prefill step: {e}"))?,
            MeshRoute::Prefill => {
                return Err(
                    "Cohere2-MoE prefill requires batched kernels for multi-row epochs".into(),
                )
            }
            MeshRoute::Verify => {
                return Err("Cohere2-MoE mesh bindings do not run verify epochs".into())
            }
        }
        if let Some(head) = self.head {
            gpu.memcpy_dtod_auto(
                &head.logits.buf,
                &self.state.logits.buf,
                self.cfg.vocab_size * std::mem::size_of::<f32>(),
            )
            .map_err(|e| format!("cohere2moe mesh head logits: {e:?}"))?;
            if let Some(top1) = head.top1 {
                gpu.argmax_f32_batched(&self.state.logits, top1, self.cfg.vocab_size, 1)
                    .map_err(|e| format!("cohere2moe mesh head argmax: {e:?}"))?;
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
        Err("a Cohere2-MoE one-owner mesh has no band boundary".into())
    }

    fn apply_rank_marks(&mut self, owner: usize, epoch: &ForwardEpoch) -> Result<()> {
        self.require_prepared(epoch)?;
        if owner != 0 || !self.ran {
            return Err("Cohere2-MoE mesh marks before its trunk ran".into());
        }
        if self.lanes.is_none() && self.state.n_tokens != epoch.start_position + epoch.actual_rows {
            return Err("Cohere2-MoE mesh state did not advance by the epoch's rows".into());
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
            return Err("unknown Cohere2-MoE mesh rank".into());
        }
        self.prepared = None;
        self.state.n_tokens = 0;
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

fn run_lane_epoch(
    cfg: &Cohere2MoeConfig,
    weights: &Cohere2MoeWeights,
    state: &mut Cohere2MoeState,
    staged: &mut CohereLanes,
    gpu: &mut Gpu,
    tokens: &[u32],
    rows: &LaneRows<'_>,
) -> Result<()> {
    let [_] = rows.slots.arenas.as_slice() else {
        return Err("cohere2moe lanes bind one Q8 KV arena".into());
    };
    if rows.slots.lane_capacity != state.max_seq || rows.positions.len() != tokens.len() {
        return Err("cohere2moe lane epoch has incompatible positions or capacity".into());
    }
    let shared = rows.recipe == EpochRecipe::LaneRows || (tokens.len() > 1 && staged.exact_rows);
    if shared {
        staged.upload_rows(gpu, rows.positions, rows.row_slot)?;
        forward::forward_lane_rows(
            cfg,
            weights,
            state,
            gpu,
            tokens,
            rows,
            &staged.positions.try_sub_offset(0, tokens.len())?,
            hipfire_dispatch::families::attention::AttnSlots {
                slot_descs: &staged.slot_descs,
                row_slot: &staged.row_slots.try_sub_offset(0, tokens.len())?,
            },
            staged.exact_rows,
        )
        .map_err(|e| format!("cohere2moe lane batch: {e}"))
    } else {
        let LaneCapture::Head { output, picks } = rows.capture else {
            return Err("cohere2moe exact rows need a head capture".into());
        };
        let n = tokens.len();
        if n == 0 || picks.len() < n || rows.positions.len() != n {
            return Err("cohere2moe exact rows need one pick and position per row".into());
        }
        let full = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        if rows.active_mask & full != full {
            return Err("cohere2moe exact rows are compact: every row is live".into());
        }
        hipfire_dispatch::pipeline::singleton::run(
            tokens,
            rows.positions,
            rows.row_slot,
            |row, lane, token, position| {
                let kv = staged
                    .views
                    .get_mut(lane)
                    .ok_or_else(|| format!("cohere2moe lane {lane} is not staged"))?;
                step_one(
                    cfg, weights, state, gpu, kv, token, position, &output, row, picks[row],
                )
            },
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn step_one(
    cfg: &Cohere2MoeConfig,
    weights: &Cohere2MoeWeights,
    state: &mut Cohere2MoeState,
    gpu: &mut Gpu,
    kv: &mut KvCache,
    token: u32,
    position: usize,
    head: &EpochHead<'_>,
    row: usize,
    pick: LanePick,
) -> Result<()> {
    let resident = state.n_tokens;
    std::mem::swap(&mut state.kv, kv);
    let out =
        forward::decode_device(cfg, weights, state, gpu, token, position as u32).and_then(|()| {
            if pick == LanePick::Top1 {
                let top1 = head
                    .top1
                    .ok_or("cohere2moe exact row has no argmax buffer")?
                    .try_sub_offset(row, 1)?;
                gpu.argmax_f32_batched(&state.logits, &top1, cfg.vocab_size, 1)
                    .map_err(|e| format!("cohere2moe lane argmax: {e:?}"))
            } else {
                let logits = head
                    .logits
                    .try_sub_offset(row * cfg.vocab_size, cfg.vocab_size)?;
                gpu.memcpy_dtod_auto(&logits.buf, &state.logits.buf, cfg.vocab_size * 4)
                    .map_err(|e| format!("cohere2moe lane logits: {e:?}"))
            }
        });
    std::mem::swap(&mut state.kv, kv);
    state.n_tokens = resident;
    out
}

impl Cohere2MoeBundle {
    pub(crate) fn stage_engine_lanes(
        &mut self,
        gpu: &mut Gpu,
        n: usize,
        sampled: bool,
        drafter: Option<&mut dyn Speculator>,
    ) -> Result<()> {
        hipfire_runtime::lane_store::stage_lanes(self, gpu, n, sampled, drafter)
    }

    pub(crate) fn engine_lanes_sampled(&self) -> Option<bool> {
        self.engine.engine_lanes_sampled()
    }

    pub(crate) fn engine_lanes_exact(&self, row_budget: usize) -> Option<ExactAck> {
        self.engine.engine_lanes_exact(row_budget)
    }
}

impl LaneStateFamily for Cohere2MoeBundle {
    fn lane_slots(&self, gpu: &mut Gpu, n: usize) -> Result<LaneSlots> {
        if !(2..=64).contains(&n) {
            return Err(format!(
                "cohere2moe engine lanes: lane count {n} outside 2..=64"
            ));
        }
        if !self.state.kv.quant_q8 {
            return Err("cohere2moe engine lanes require Q8 KV".into());
        }
        let rows = n
            .checked_mul(self.state.max_seq)
            .ok_or("cohere2moe lane KV capacity overflow")?;
        let arena = KvCache::new_gpu_q8(
            gpu,
            self.state.kv.k_gpu.len(),
            self.state.kv.n_kv_heads,
            self.state.kv.head_dim,
            rows,
        )
        .map_err(|e| format!("cohere2moe lane KV arena: {e:?}"))?;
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
        exact: LaneRowExact,
    ) -> Result<LaneAlloc> {
        if !forward::forward_batch_supported(&self.weights) {
            return Err("cohere2moe engine lanes need batched expert kernels".into());
        }
        let [arena] = slots.arenas.as_slice() else {
            return Err("cohere2moe lanes bind one Q8 KV arena".into());
        };
        let descs = crate::cohere2moe::q8_lane_slot_descs(
            n,
            self.state.max_seq,
            self.state.kv.n_kv_heads,
            self.state.kv.head_dim,
        )?;
        let views = descs
            .iter()
            .map(|desc| lane_view(gpu, arena, &self.state.kv, desc))
            .collect::<Result<Vec<_>>>()?;
        let descriptor_bytes = pack_slot_descs(&descs);
        let slot_descs = gpu
            .upload_raw(&descriptor_bytes, &[descs.len()])
            .map_err(|e| format!("cohere2moe lane descriptors: {e:?}"))?;
        let positions = match gpu.alloc_tensor(&[MAX_LANE_ROWS], DType::F32) {
            Ok(tensor) => tensor,
            Err(e) => {
                let _ = gpu.free_tensor(slot_descs);
                return Err(format!("cohere2moe lane positions: {e:?}"));
            }
        };
        let row_slots = match gpu.alloc_tensor(&[MAX_LANE_ROWS], DType::F32) {
            Ok(tensor) => tensor,
            Err(e) => {
                let _ = gpu.free_tensor(positions);
                let _ = gpu.free_tensor(slot_descs);
                return Err(format!("cohere2moe lane row slots: {e:?}"));
            }
        };
        let exact_rows = forward::exact_lane_rows(&self.weights, gpu, MAX_LANE_ROWS);
        self.engine.lanes = Some(CohereLanes {
            views,
            exact_rows,
            exact_windows: exact_rows && exact != LaneRowExact::Off,
            positions,
            slot_descs,
            row_slots,
            position_bytes: Vec::with_capacity(MAX_LANE_ROWS * 4),
            row_slot_bytes: Vec::with_capacity(MAX_LANE_ROWS * 4),
        });
        Ok(LaneAlloc {
            policy: LaneBackingPolicy::CompactArenaCopy,
            shared: true,
        })
    }

    fn free_lane_state(&mut self, gpu: &mut Gpu) {
        if let Some(lanes) = self.engine.lanes.take() {
            lanes.free_gpu(gpu);
        }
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
            .ok_or("no Cohere2-MoE engine lanes staged")?;
        let lane_kv = staged
            .views
            .get(lane)
            .ok_or_else(|| format!("cohere2moe lane {lane} is not staged"))?;
        copy_rows(gpu, lane_kv, &self.state.kv, rows)?;
        self.state.n_tokens = 0;
        self.engine.reset_live();
        Ok(())
    }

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
            .ok_or("no Cohere2-MoE engine lanes staged")?;
        let keep = tokens.len().min(store.position(lane));
        let staged = self
            .engine
            .lanes
            .as_ref()
            .ok_or("no Cohere2-MoE engine lanes staged")?;
        let lane_kv = staged
            .views
            .get(lane)
            .ok_or_else(|| format!("cohere2moe lane {lane} is not staged"))?;
        copy_rows(gpu, &self.state.kv, lane_kv, keep).map_err(LaneTransferError::Transferred)?;
        self.state.n_tokens = keep;
        self.engine.live_tokens.clear();
        self.engine.live_tokens.extend_from_slice(&tokens[..keep]);
        self.engine.resident_turn_start = 0;
        Ok(())
    }

    fn keeps_records(&self) -> bool {
        true
    }

    fn exact_window_verify(&self) -> bool {
        self.engine
            .lanes
            .as_ref()
            .is_some_and(|lanes| lanes.exact_windows)
    }

    fn turn_start(&self) -> usize {
        self.engine.resident_turn_start
    }

    fn swap_window_lane(&mut self, lane: usize, position: usize) -> &mut dyn SpecTarget {
        let kv = &mut self
            .engine
            .lanes
            .as_mut()
            .expect("staged Cohere2-MoE window lanes")
            .views[lane];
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
        if rows.recipe != EpochRecipe::LaneRows {
            return Err("cohere2moe shared window verify requires LaneRows".into());
        }
        let staged = self
            .engine
            .lanes
            .as_mut()
            .ok_or("no Cohere2-MoE engine lanes staged")?;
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

impl MeshFamily for Cohere2MoeBundle {
    fn step_graph(&self, head: bool, top1: bool) -> Result<StepGraph> {
        hipfire_runtime::mesh_family::dense_kv_step_graph(
            "Cohere2-MoE",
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
                "a Cohere2-MoE load runs on a one-owner mesh, not {n} devices"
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

fn pack_slot_descs(descs: &[KvSlotDesc]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(descs.len() * std::mem::size_of::<KvSlotDesc>());
    for desc in descs {
        bytes.extend_from_slice(&desc.block_table.to_ne_bytes());
        bytes.extend_from_slice(&desc.legacy_k_base.to_ne_bytes());
        bytes.extend_from_slice(&desc.legacy_v_base.to_ne_bytes());
        bytes.extend_from_slice(&desc.seq_len.to_ne_bytes());
        bytes.extend_from_slice(&desc.page_tokens.to_ne_bytes());
    }
    bytes
}

fn lane_view(
    gpu: &mut Gpu,
    arena: &KvCache,
    template: &KvCache,
    desc: &KvSlotDesc,
) -> Result<KvCache> {
    let lane_bytes = template
        .max_seq
        .checked_mul(q8_row_bytes(template))
        .ok_or("cohere2moe lane KV byte count overflow")?;
    if !lane_bytes.is_multiple_of(4)
        || !desc.legacy_k_base.is_multiple_of(4)
        || !desc.legacy_v_base.is_multiple_of(4)
        || desc.block_table != 0
        || desc.page_tokens != 0
    {
        return Err("cohere2moe lane descriptor is not legacy-aligned Q8 KV".into());
    }
    let lane_words = lane_bytes / 4;
    let k_offset = usize::try_from(desc.legacy_k_base / 4)
        .map_err(|_| "cohere2moe lane K offset exceeds usize")?;
    let v_offset = usize::try_from(desc.legacy_v_base / 4)
        .map_err(|_| "cohere2moe lane V offset exceeds usize")?;
    let views = |tensors: &[GpuTensor], offset| {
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
    .map_err(|e| format!("cohere2moe lane KV view: {e:?}"))?;
    view.k_gpu = views(&arena.k_gpu, k_offset)?;
    view.v_gpu = views(&arena.v_gpu, v_offset)?;
    Ok(view)
}

fn q8_row_bytes(kv: &KvCache) -> usize {
    kv.n_kv_heads * (kv.head_dim / 32) * 34
}

fn copy_rows(gpu: &mut Gpu, dst: &KvCache, src: &KvCache, rows: usize) -> Result<()> {
    if rows > dst.max_seq
        || rows > src.max_seq
        || dst.k_gpu.len() != src.k_gpu.len()
        || dst.v_gpu.len() != src.v_gpu.len()
    {
        return Err("cohere2moe lane KV copy has incompatible shapes".into());
    }
    let bytes = rows
        .checked_mul(q8_row_bytes(src))
        .ok_or("cohere2moe lane KV copy size overflow")?;
    for (destination, source) in dst
        .k_gpu
        .iter()
        .chain(&dst.v_gpu)
        .zip(src.k_gpu.iter().chain(&src.v_gpu))
    {
        gpu.memcpy_dtod_at_auto(&destination.buf, 0, &source.buf, 0, bytes)
            .map_err(|e| format!("cohere2moe lane KV copy: {e:?}"))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{commit_live_prefix, live_prefix_len};

    #[test]
    fn live_prefix_plan_and_rollback_are_bounded() {
        let live = vec![10, 11, 12, 13, 14];
        assert_eq!(live_prefix_len(&live, &[10, 11, 12, 20], 5, 3), 3);
        assert_eq!(live_prefix_len(&live, &[10, 11, 12, 20], 2, 8), 2);
        assert_eq!(live_prefix_len(&live, &[10, 11, 12, 13, 14], 5, 8), 0);
        assert_eq!(live_prefix_len(&live, &[9, 11, 12], 5, 8), 0);

        let mut next_pos = 5;
        let mut committed = live;
        commit_live_prefix(&mut committed, &[10, 11, 12, 20, 21], &mut next_pos);
        assert_eq!(next_pos, 5);
        assert_eq!(committed, [10, 11, 12, 20, 21]);
        commit_live_prefix(&mut committed, &[], &mut next_pos);
        assert_eq!(next_pos, 0);
        assert!(committed.is_empty());
    }
}
