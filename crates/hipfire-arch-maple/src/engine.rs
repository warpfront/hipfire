// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! Maple-Preview's engine-loop family contract ([`MeshFamily`]) and engine
//! lanes ([`MeshLanes`]) on a one-owner mesh.
//!
//! Every resident epoch calls the forward the legacy loop calls for those rows
//! (a `MAPLE_PREFILL_CHUNK` chunk of [`forward_batch_device`], one
//! [`decode_step_device`]) with the logits left on the device, so the engine's
//! tokens are the legacy loop's. Each turn starts cold, as the legacy loop
//! does: the rendered prompt carries the whole conversation.
//!
//! Engine lanes run on the runtime lane store
//! ([`hipfire_runtime::lane_store`], [`LaneStateFamily`]): a decoding request
//! moves into a lane of its own (a KV of the resident's shape, swapped with
//! the resident one). A shared lane epoch of two or more rows runs one
//! [`forward_lane_rows`](crate::forward::forward_lane_rows): where the
//! batched admission gate accepts the load (2..=`MAPLE_LANE_MAX_ROWS` rows
//! on gfx1151, uniform MQ2G256LloydU projections and experts, a BF16 router),
//! every projection and the routed decode MoE run over ALL rows in one launch
//! per stage and only RoPE and the attention stay per row (HIPF-1297);
//! otherwise each row runs the one-row decode trunk on its own lane. Either
//! way one LM head projection reads the head (the largest weight of a token)
//! once for all rows. A row-exact epoch
//! (`serve.batch_exact`) runs the same forward when it is row-exact (at most
//! [`FEW_ROW_ROUTE_ROWS`] rows on gfx1151 with a Q8_0 head); otherwise, and
//! for a lone row, each row runs the one-row [`decode_step_device`] on its
//! lane.

use crate::bundle::MapleBundle;
use crate::forward::{decode_step_device, forward_batch_device, forward_batch_supported};
use crate::maple::MapleState;
use hipfire_config::LaneRowExact;
use hipfire_dispatch::pipeline::step_graph::{OpId, OpKind, StepGraph};
use hipfire_runtime::batch_exact::{class_row_exact, ExactAck, LanePhase, RequestClass};
use hipfire_runtime::lane_store::{LaneAlloc, LaneBackingPolicy, LaneStateFamily, LaneStore};
use hipfire_runtime::llama::KvCache;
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
use hipfire_runtime::spec::SpecTarget;
use hipfire_runtime::weight_manifest::{StateEntry, StateKind, WeightEntry};
use rdna_compute::prefill_invariant::FEW_ROW_ROUTE_ROWS;
use rdna_compute::tensor_ops::{argmax_f32, ArgmaxF32};
use rdna_compute::{DType, Gpu, GpuTensor};

/// The engine state manifest: one KV per layer.
pub(crate) fn maple_state_manifest(state: &MapleState) -> Vec<StateEntry> {
    let quant = if state.kv.quant_q8 { "q8" } else { "bf16" };
    (0..state.kv.k_gpu.len())
        .map(|layer| {
            StateEntry::new(
                StateKind::Kv {
                    quant: quant.into(),
                },
                layer,
            )
        })
        .collect()
}

/// The legacy greedy pick's kernel over `rows` rows of `logits` into the
/// argmax slots `top1` from slot `first` (one u32 per row): BF16-rounded
/// logits tie often, and argmax kernels break ties differently.
fn argmax_rows(
    gpu: &mut Gpu,
    logits: &GpuTensor,
    top1: &GpuTensor,
    first: usize,
    rows: usize,
) -> Result<()> {
    let word = std::mem::size_of::<u32>();
    if (first + rows) * word > top1.buf.size() {
        return Err("maple argmax slots are short".into());
    }
    let indices = GpuTensor {
        buf: top1.buf.byte_view(first * word, rows * word),
        shape: vec![rows * word],
        dtype: DType::Raw,
    };
    argmax_f32(
        gpu,
        &ArgmaxF32 {
            logits,
            indices: &indices,
            rows,
            vocab: logits.numel() / rows,
        },
    )
    .map_err(|e| format!("maple argmax: {e:?}"))
}

/// Maple's lane state on the runtime lane store
/// ([`hipfire_runtime::lane_store`]): one KV per lane, shaped like the
/// resident one, and the row-exact width of the shared step.
pub struct MapleLanes {
    lanes: Vec<KvCache>,
    /// Rows up to which a shared step is row-exact on this load
    /// ([`shared_exact_rows`]).
    shared_rows: usize,
}

impl MapleLanes {
    pub(crate) fn free_gpu(self, gpu: &mut Gpu) {
        for kv in self.lanes {
            let _ = kv.free_gpu(gpu);
        }
    }
}

impl MapleBundle {
    /// Stage engine lanes on the runtime lane store: `n` requested, at most
    /// the row-exact width under an exact `serve.batch_exact` mode. AR only:
    /// Maple has no speculative route.
    pub fn stage_engine_lanes(&mut self, gpu: &mut Gpu, n: usize, sampled: bool) -> Result<()> {
        let head = self.weights.lm_head.gpu_dtype;
        let shared_rows = shared_exact_rows(gpu.arch_caps.is_gfx1151(), head);
        let exact = hipfire_config::qwen4_lane_row_exact();
        let n = exact_lane_count(n, exact, shared_rows).ok_or_else(|| {
            format!(
                "maple engine lanes: serve.batch_exact has no row-exact shared step on {} with a {head:?} head",
                gpu.arch
            )
        })?;
        hipfire_runtime::lane_store::stage_lanes(self, gpu, n, sampled, None)
    }

    pub fn engine_lanes_sampled(&self) -> Option<bool> {
        self.lane_store.as_ref().map(LaneStore::sampled)
    }

    /// A lane step runs at most one row per staged lane, so the ack folds
    /// rows up to that count, not the whole row budget.
    pub fn engine_lanes_exact(&self, row_budget: usize) -> Option<ExactAck> {
        let store = self.lane_store.as_ref()?;
        let shared_rows = self.lanes.as_ref()?.shared_rows;
        Some(lane_exact_ack(
            store.exact(),
            shared_rows,
            row_budget.min(store.capacity()),
        ))
    }
}

/// Rows up to which a shared lane step gives each row the singleton's bits on
/// this load. The shared step runs `forward_lane_rows`, whose batched trunk
/// (HIPF-1297) runs every projection and the routed decode MoE over all rows
/// in one launch per stage — bitwise the one-row decode stage's per row, so
/// each row still gets the singleton's bits; only RoPE and the attention stay
/// per row. The head takes the few-row projection. `maple_lane_parity` proved
/// rows 2 to 8
/// bitwise on gfx1151 with a Q8_0 head (bf16 and q8 KV). No other arch or head
/// has a receipt (the Q8 rows-exact GEMV exists only on gfx1100, gfx1151 and
/// gfx1201; the BF16 one is unproven for Maple), so there no shared step
/// counts as row-exact.
fn shared_exact_rows(gfx1151: bool, head: DType) -> usize {
    if gfx1151 && head == DType::Q8_0 {
        FEW_ROW_ROUTE_ROWS
    } else {
        1
    }
}

/// Lanes to stage for `requested`. Under `off` all of them. Under an exact
/// mode every Maple row is in the exact class (Maple decodes greedy), so at
/// most `shared_rows` lanes: every lane epoch then shares one row-exact
/// forward. `None`: an exact mode on a load without a row-exact shared step
/// (the requests stay sequential, which is exact).
fn exact_lane_count(requested: usize, mode: LaneRowExact, shared_rows: usize) -> Option<usize> {
    if !class_row_exact(mode, RequestClass::Greedy) {
        return Some(requested);
    }
    (shared_rows >= 2).then(|| requested.min(shared_rows))
}

/// The lanes' exactness ack. Maple forces greedy (`generate_maple` ignores
/// the sampling fields), so its lanes never hold a seeded sampled row,
/// whatever the staging's `sampled` says.
fn lane_exact_ack(mode: LaneRowExact, shared_rows: usize, row_budget: usize) -> ExactAck {
    ExactAck::of(false, row_budget, |phase, rows, class| {
        phase != LanePhase::Decode || rows <= shared_rows || class_row_exact(mode, class)
    })
}

impl LaneStateFamily for MapleBundle {
    /// Lanes own their KV ([`LaneBackingPolicy::DescriptorSwap`]): no
    /// slot-owned arena.
    fn lane_slots(&self, _gpu: &mut Gpu, _n: usize) -> Result<LaneSlots> {
        Ok(LaneSlots {
            arenas: Vec::new(),
            lane_capacity: self.state.max_seq,
        })
    }

    /// `n` KVs shaped like the resident one (BF16 or Q8). The shared step
    /// (`forward_lane_rows`) reads only a BF16 or Q8 LM head; any other head
    /// (a rotated overlay) refuses the lanes and keeps the singleton.
    fn alloc_lane_state(
        &mut self,
        gpu: &mut Gpu,
        n: usize,
        _slots: &LaneSlots,
        exact: LaneRowExact,
    ) -> Result<LaneAlloc> {
        if self.lanes.is_some() {
            return Err("maple engine lanes are already staged".into());
        }
        if !(2..=64).contains(&n) {
            return Err(format!("maple engine lanes: lane count {n} outside 2..=64"));
        }
        let head = self.weights.lm_head.gpu_dtype;
        if !matches!(head, DType::BF16 | DType::Q8_0) {
            return Err(format!(
                "maple engine lanes: head dtype {head:?} is not BF16 or Q8"
            ));
        }
        let shared_rows = shared_exact_rows(gpu.arch_caps.is_gfx1151(), head);
        if exact_lane_count(n, exact, shared_rows) != Some(n) {
            return Err(format!(
                "maple engine lanes: {n} exact lanes exceed the row-exact width {shared_rows}"
            ));
        }
        let kv = &self.state.kv;
        if !(kv.quant_bf16 || kv.quant_q8) {
            return Err("maple lanes need a BF16 or Q8 KV".into());
        }
        let (layers, heads, head_dim, max_seq) =
            (kv.k_gpu.len(), kv.n_kv_heads, kv.head_dim, kv.max_seq);
        let mut staged = MapleLanes {
            lanes: Vec::with_capacity(n),
            shared_rows,
        };
        for _ in 0..n {
            let lane = if kv.quant_q8 {
                KvCache::new_gpu_q8(gpu, layers, heads, head_dim, max_seq)
            } else {
                KvCache::new_gpu_bf16(gpu, layers, heads, head_dim, max_seq)
            };
            match lane {
                Ok(kv) => staged.lanes.push(kv),
                Err(e) => {
                    staged.free_gpu(gpu);
                    return Err(format!("maple lane KV: {e:?}"));
                }
            }
        }
        self.lanes = Some(staged);
        Ok(LaneAlloc {
            policy: LaneBackingPolicy::DescriptorSwap,
            shared: true,
        })
    }

    fn free_lane_state(&mut self, gpu: &mut Gpu) {
        if let Some(staged) = self.lanes.take() {
            staged.free_gpu(gpu);
        }
    }

    fn lane_store(&self) -> Option<&LaneStore> {
        self.lane_store.as_ref()
    }

    fn lane_store_mut(&mut self) -> &mut Option<LaneStore> {
        &mut self.lane_store
    }

    /// The resident KV and the free lane's KV swap owners, and the resident
    /// position resets: the next turn starts cold over the lane's old rows,
    /// which attention never reads past the position.
    fn transfer_to_lane(
        &mut self,
        _gpus: &mut Gpus,
        lane: usize,
        _position: usize,
        _prompt: &[u32],
        _ran: &[u32],
    ) -> std::result::Result<(), LaneTransferError> {
        let staged = self.lanes.as_mut().ok_or("no maple engine lanes staged")?;
        let kv = staged
            .lanes
            .get_mut(lane)
            .ok_or_else(|| format!("maple lane {lane} is not staged"))?;
        std::mem::swap(&mut self.state.kv, kv);
        self.state.n_tokens = 0;
        Ok(())
    }

    /// `stage_engine_lanes` stages no windows, so the store never calls this.
    fn swap_window_lane(&mut self, _lane: usize, _position: usize) -> &mut dyn SpecTarget {
        unreachable!("maple lanes run no speculative windows")
    }

    fn verify_lanes(
        &mut self,
        _gpu: &mut Gpu,
        _tokens: &[u32],
        _rows: &LaneRows<'_>,
        _picks: &mut Vec<u32>,
    ) -> Result<()> {
        Err("maple lanes run no speculative windows".into())
    }
}

/// One lane epoch on the staged lanes; the resident position is kept. A
/// [`EpochRecipe::LaneRows`] epoch, and an [`EpochRecipe::ExactLaneRows`]
/// epoch of 2 to `shared_rows` rows (its byte-identical super-op), run one
/// [`forward_lane_rows`](crate::forward::forward_lane_rows); other exact
/// rows run the one-row decode on their lane.
fn run_lane_epoch(
    bundle: &mut MapleBundle,
    gpu: &mut Gpu,
    tokens: &[u32],
    rows: &LaneRows<'_>,
) -> Result<()> {
    let MapleBundle {
        config,
        weights,
        state,
        lanes,
        ..
    } = bundle;
    let staged = lanes.as_mut().ok_or("no maple engine lanes staged")?;
    let LaneCapture::Head { output, picks } = rows.capture else {
        return Err("maple lanes capture the one-row head".into());
    };
    let slots = rows
        .row_slot
        .ok_or("maple lanes address each row by its lane")?;
    let n = tokens.len();
    if picks.len() < n || slots.len() != n || rows.positions.len() != n {
        return Err("maple lane epoch needs one pick, slot and position per row".into());
    }
    if slots.iter().any(|&lane| lane >= staged.lanes.len()) {
        return Err("maple lane epoch names an unstaged lane".into());
    }
    let vocab = config.vocab_size;
    let shared = n >= 2
        && match rows.recipe {
            EpochRecipe::LaneRows => true,
            EpochRecipe::ExactLaneRows => n <= staged.shared_rows,
        };
    if shared {
        let kvs: Vec<(&KvCache, usize)> = slots
            .iter()
            .zip(rows.positions)
            .map(|(&lane, &position)| (&staged.lanes[lane], position))
            .collect();
        let logits = output.logits.try_sub_offset(0, n * vocab)?;
        crate::forward::forward_lane_rows(config, weights, state, gpu, tokens, &kvs, &logits)?;
        if picks[..n].contains(&LanePick::Top1) {
            let top1 = output.top1.ok_or("maple lane epoch has no argmax rows")?;
            argmax_rows(gpu, &logits, top1, 0, n)?;
        }
        return Ok(());
    }
    // Each row as the one-row decode, its lane's KV swapped into the
    // resident state.
    hipfire_dispatch::pipeline::singleton::run(
        tokens,
        rows.positions,
        Some(slots),
        |row, lane, token, position| {
            let resident = state.n_tokens;
            std::mem::swap(&mut state.kv, &mut staged.lanes[lane]);
            let out = decode_step_device(config, weights, state, gpu, token, position as u32)
                .and_then(|()| {
                    let logits = output.logits.try_sub_offset(row * vocab, vocab)?;
                    gpu.memcpy_dtod_auto(&logits.buf, &state.logits.buf, vocab * 4)
                        .map_err(|e| format!("maple lane logits: {e:?}"))?;
                    match (picks[row], output.top1) {
                        (LanePick::Top1, Some(top1)) => {
                            argmax_rows(gpu, &state.logits, top1, row, 1)
                        }
                        (LanePick::Top1, None) => Err("maple lane row has no argmax slot".into()),
                        _ => Ok(()),
                    }
                });
            std::mem::swap(&mut state.kv, &mut staged.lanes[lane]);
            state.n_tokens = resident;
            out
        },
    )
}

impl MeshFamily for MapleBundle {
    fn step_graph(&self, head: bool, top1: bool) -> Result<StepGraph> {
        dense_kv_step_graph(
            "Maple",
            self.config.num_hidden_layers,
            self.config.hidden_size,
            self.config.kv_dim(),
            self.config.vocab_size,
            OpKind::Moe,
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
        self.config.num_hidden_layers
    }

    fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    fn admit(&self, gpus: &Gpus) -> Result<()> {
        match gpus.devices.as_slice() {
            // The ternary MoE kernels are WMMA (gfx11/gfx12); the legacy loop
            // reports the unsupported arch.
            [gpu] if gpu.arch_caps.has_wmma_w32() || gpu.arch_caps.has_wmma_w32_gfx12() => Ok(()),
            [gpu] => Err(format!("maple needs gfx11/gfx12 WMMA, not {}", gpu.arch)),
            devices => Err(format!(
                "a Maple load runs on a one-owner mesh, not {} devices",
                devices.len()
            )),
        }
    }

    fn position(&self) -> usize {
        self.state.n_tokens
    }

    /// Every turn starts cold, as `generate_maple` does: no committed row.
    /// The KV rows are not cleared (that costs 1.6 ms at `max_seq` 8192 on
    /// gfx1151 before the first token): attention reads only rows below the
    /// position, as on a lane, whose stale rows past its position stay too.
    fn begin_prompt(&mut self, _gpus: &mut Gpus, _prompt: &[u32], reused: usize) -> Result<()> {
        if reused != 0 {
            return Err(format!(
                "maple keeps no session to reuse {reused} rows from"
            ));
        }
        self.state.n_tokens = 0;
        Ok(())
    }

    /// The legacy cadence: `MAPLE_PREFILL_CHUNK` chunks from the prompt start,
    /// or one token at a time on a tier without the batched forward.
    fn next_prompt_rows(
        &mut self,
        _gpus: &mut Gpus,
        prompt: &[u32],
        limit: usize,
    ) -> Result<usize> {
        let rest = prompt.len().saturating_sub(self.state.n_tokens);
        let limit = adaptive_prompt_limit(limit);
        Ok(if forward_batch_supported(&self.weights) {
            rest.min(crate::batch::MAPLE_PREFILL_CHUNK).min(limit)
        } else {
            rest.min(1)
        })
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
            return Err("a Maple decode epoch takes its token from the host".into());
        }
        run(&mut MapleEngineBindings {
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

const NO_MESH: &str = "the Maple one-owner mesh keeps its state and rollback on the bundle";

/// One epoch of a Maple load on its one-owner mesh.
struct MapleEngineBindings<'a> {
    bundle: &'a mut MapleBundle,
    tokens: &'a [u32],
    head: Option<EpochHead<'a>>,
    /// A lane epoch of the staged lanes; the resident position is kept.
    lanes: Option<LaneRows<'a>>,
    prepared: Option<ForwardEpoch>,
    ran: bool,
}

impl MapleEngineBindings<'_> {
    fn require_prepared(&self, epoch: &ForwardEpoch) -> Result<()> {
        if self.prepared != Some(*epoch) {
            return Err("Maple mesh epoch has not been prepared".into());
        }
        Ok(())
    }
}

impl MeshStepBindings for MapleEngineBindings<'_> {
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
                    && lanes.row_slot.is_some_and(|slots| slots.len() == rows)
                    && lanes.positions.iter().all(|&position| position < cap)
                    && self.head.is_none()
                    && self.bundle.lanes.is_some()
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
                "invalid Maple mesh epoch: {:?} of {rows} rows at {} (state at {at}, capacity {cap}, lanes {})",
                epoch.route,
                epoch.start_position,
                self.lanes.is_some()
            ));
        }
        if self
            .tokens
            .iter()
            .any(|&token| token as usize >= self.bundle.config.vocab_size)
        {
            return Err("Maple mesh token is outside the vocabulary".into());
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
            return Err("the Maple trunk runs once, on owner 0".into());
        }
        self.ran = true;
        if let Some(rows) = &self.lanes {
            return run_lane_epoch(self.bundle, gpu, self.tokens, rows);
        }
        let MapleBundle {
            config,
            weights,
            state,
            ..
        } = &mut *self.bundle;
        let pos = epoch.start_position;
        match (epoch.route, self.tokens) {
            (MeshRoute::Prefill, tokens) if forward_batch_supported(weights) => {
                forward_batch_device(
                    config,
                    weights,
                    state,
                    gpu,
                    tokens,
                    pos,
                    self.head.is_some(),
                )?
            }
            (_, &[token]) => decode_step_device(config, weights, state, gpu, token, pos as u32)?,
            (route, tokens) => {
                return Err(format!(
                    "a Maple {route:?} epoch of {} rows has no forward",
                    tokens.len()
                ))
            }
        }
        if let Some(head) = self.head {
            let vocab = config.vocab_size;
            gpu.memcpy_dtod_auto(&head.logits.buf, &state.logits.buf, vocab * 4)
                .map_err(|e| format!("maple mesh head logits: {e:?}"))?;
            if let Some(top1) = head.top1 {
                argmax_rows(gpu, &state.logits, top1, 0, 1)?;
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
        Err("a Maple one-owner mesh has no band boundary".into())
    }

    fn apply_rank_marks(&mut self, owner: usize, epoch: &ForwardEpoch) -> Result<()> {
        self.require_prepared(epoch)?;
        if owner != 0 || !self.ran {
            return Err("Maple mesh marks before its trunk ran".into());
        }
        if self.bundle.state.n_tokens != epoch.start_position + epoch.actual_rows {
            return Err("Maple mesh state did not advance by the epoch's rows".into());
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

    /// The rollback: drop the turn's rows, as `ArchModel::reset_session_state`.
    fn reset_rank(&mut self, owner: usize, gpu: &mut Gpu, _epoch: &ForwardEpoch) -> Result<()> {
        if owner != 0 {
            return Err("unknown Maple mesh rank".into());
        }
        self.prepared = None;
        self.bundle.state.reset(gpu)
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
mod tests {
    use super::*;
    use hipfire_runtime::device_mesh::DeviceMesh;
    use hipfire_runtime::mesh_placement::BandPlacement;
    use hipfire_runtime::mesh_split::split_program;
    use hipfire_runtime::weight_manifest::plan_manifest;

    /// The shared step is row-exact only where the oracle proved it: gfx1151
    /// with a Q8_0 head.
    #[test]
    fn only_the_proven_route_has_a_row_exact_shared_step() {
        assert_eq!(shared_exact_rows(true, DType::Q8_0), FEW_ROW_ROUTE_ROWS);
        assert_eq!(shared_exact_rows(true, DType::BF16), 1);
        assert_eq!(shared_exact_rows(false, DType::Q8_0), 1);
    }

    /// Under an exact mode a lane epoch never exceeds the row-exact width:
    /// 9 requested lanes stage 8, 8 stage 8. `off` stages all. An exact mode
    /// without a row-exact step stages none (sequential).
    #[test]
    fn exact_modes_cap_the_lanes_at_the_row_exact_width() {
        use LaneRowExact::{Greedy, GreedySeeded, Off};
        let w = FEW_ROW_ROUTE_ROWS;
        assert_eq!(exact_lane_count(w + 1, Greedy, w), Some(w));
        assert_eq!(exact_lane_count(w, Greedy, w), Some(w));
        assert_eq!(exact_lane_count(4, Greedy, w), Some(4));
        assert_eq!(exact_lane_count(w + 1, GreedySeeded, w), Some(w));
        assert_eq!(exact_lane_count(w + 1, Off, w), Some(w + 1));
        assert_eq!(exact_lane_count(4, Greedy, 1), None);
        assert_eq!(exact_lane_count(4, Off, 1), Some(4));
    }

    /// The ack follows the row-exact width; Maple's rows are greedy, so it
    /// never waits on a seeded sampled class.
    #[test]
    fn lane_exact_ack_follows_the_row_exact_width_and_forced_greedy() {
        use LaneRowExact::{Greedy, GreedySeeded, Off};
        let w = FEW_ROW_ROUTE_ROWS;
        let ack = |mode, shared, budget| {
            let a = lane_exact_ack(mode, shared, budget);
            (a.exact, a.exact_greedy)
        };
        assert_eq!(ack(Off, w, w), (true, true));
        assert_eq!(ack(Off, w, w + 1), (false, false));
        assert_eq!(ack(Off, 1, 2), (false, false));
        assert_eq!(ack(Greedy, w, w + 1), (true, true));
        assert_eq!(ack(GreedySeeded, w, 64), (true, true));
    }

    /// Every output mode of the Maple program plans on a one-owner mesh (the
    /// engine's `MeshRunner::begin`) with the KV state manifest alone.
    #[test]
    fn step_program_plans_on_a_one_owner_mesh() {
        let layers = 24;
        let mesh = DeviceMesh::single().unwrap();
        let placement = BandPlacement::uniform(&mesh, layers).unwrap();
        let state: Vec<StateEntry> = (0..layers)
            .map(|layer| {
                StateEntry::new(
                    StateKind::Kv {
                        quant: "bf16".into(),
                    },
                    layer,
                )
            })
            .collect();
        let planned = plan_manifest(&[], &state, &mesh, layers, &placement).unwrap();
        for (head, top1) in [(false, false), (true, false), (true, true)] {
            let graph =
                dense_kv_step_graph("Maple", layers, 2048, 512, 151936, OpKind::Moe, head, top1)
                    .unwrap();
            split_program(&graph, &planned, &mesh).unwrap();
        }
    }
}
