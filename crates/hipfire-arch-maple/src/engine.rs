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
//! A decoding request moves into a lane of its own (a KV of the resident's
//! shape). An epoch of two or more shared lane rows runs one
//! [`forward_lane_rows`](crate::forward::forward_lane_rows): each row runs
//! the decode trunk on its own lane, and one LM head projection reads the
//! head (the largest weight of a token) once for all rows. Rows of the
//! `serve.batch_exact` class join it only when it is row-exact (at most
//! [`FEW_ROW_ROUTE_ROWS`] rows); they and lone rows run the one-row
//! [`decode_step_device`] on their lane otherwise.

use crate::bundle::MapleBundle;
use crate::forward::{decode_step_device, forward_batch_device, forward_batch_supported, view};
use crate::maple::MapleState;
use hipfire_config::LaneRowExact;
use hipfire_dispatch::pipeline::step_graph::{OpId, OpKind, StepGraph};
use hipfire_runtime::batch_exact::{class_row_exact, ExactAck, LanePhase, RequestClass};
use hipfire_runtime::llama::KvCache;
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
use rdna_compute::prefill_invariant::FEW_ROW_ROUTE_ROWS;
use rdna_compute::tensor_ops::{argmax_f32, ArgmaxF32};
use rdna_compute::{DType, Gpu, GpuTensor};

/// The one band of a one-owner mesh: device 0.
fn device(gpus: &mut Gpus) -> Result<&mut Gpu> {
    match gpus.devices.as_mut_slice() {
        [gpu] => Ok(gpu),
        _ => Err("a Maple engine load runs on a one-owner mesh".into()),
    }
}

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

/// Bytes of one position of one layer's K (or V) cache.
fn kv_row_bytes(kv: &KvCache) -> Result<usize> {
    if kv.quant_bf16 {
        Ok(kv.kv_dim * 2)
    } else if kv.quant_q8 {
        Ok(kv.n_kv_heads * (kv.head_dim / 32) * 34)
    } else {
        Err("maple lanes copy bf16 or q8 KV only".into())
    }
}

/// Copy positions `0..rows` of every layer's K and V from `src` to `dst`.
fn copy_kv_rows(gpu: &mut Gpu, dst: &KvCache, src: &KvCache, rows: usize) -> Result<()> {
    let bytes = rows * kv_row_bytes(src)?;
    for (d, s) in dst
        .k_gpu
        .iter()
        .chain(&dst.v_gpu)
        .zip(src.k_gpu.iter().chain(&src.v_gpu))
    {
        gpu.memcpy_dtod_at_auto(&d.buf, 0, &s.buf, 0, bytes)
            .map_err(|e| format!("maple lane KV copy: {e:?}"))?;
    }
    Ok(())
}

/// The first `rows` u32 of a device argmax slot buffer.
fn read_top1(gpu: &mut Gpu, top1: &GpuTensor, rows: usize) -> Result<Vec<u32>> {
    let bytes = gpu
        .download_raw_bytes(top1)
        .map_err(|e| format!("maple argmax readback: {e:?}"))?;
    if bytes.len() < rows * 4 {
        return Err("maple argmax readback is short".into());
    }
    Ok(bytes[..rows * 4]
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

/// The legacy greedy pick's kernel over `rows` rows of `logits`: BF16-rounded
/// logits tie often, and argmax kernels break ties differently.
fn argmax_rows(gpu: &mut Gpu, logits: &GpuTensor, top1: &GpuTensor, rows: usize) -> Result<()> {
    argmax_f32(
        gpu,
        &ArgmaxF32 {
            logits,
            indices: top1,
            rows,
            vocab: logits.numel() / rows,
        },
    )
    .map_err(|e| format!("maple argmax: {e:?}"))
}

struct MapleLane {
    kv: KvCache,
    n_tokens: usize,
    tag: Option<u64>,
}

/// Staged engine lanes and the shared step's outputs.
pub struct MapleLanes {
    lanes: Vec<MapleLane>,
    /// `[lanes, vocab]` logits of a shared step.
    logits: GpuTensor,
    /// `[lanes]` u32 argmax slots (raw bytes).
    top1: GpuTensor,
    sampled: bool,
    exact: LaneRowExact,
    /// Rows up to which a shared step is row-exact on this load
    /// ([`shared_exact_rows`]).
    shared_rows: usize,
}

impl MapleLanes {
    pub(crate) fn free_gpu(self, gpu: &mut Gpu) {
        for lane in self.lanes {
            let _ = lane.kv.free_gpu(gpu);
        }
        let _ = gpu.free_tensor(self.logits);
        let _ = gpu.free_tensor(self.top1);
    }
}

impl MapleBundle {
    /// Stage `n` engine lanes, each a KV shaped like the resident one. AR
    /// only: Maple has no speculative route.
    pub fn stage_engine_lanes(&mut self, gpu: &mut Gpu, n: usize, sampled: bool) -> Result<()> {
        if self.lanes.is_some() {
            return Err("maple engine lanes are already staged".into());
        }
        // Lane rows share one head step (`forward_lane_rows`), which reads
        // only a BF16 or Q8 head; any other head (a rotated overlay) keeps the
        // singleton.
        let head = self.weights.lm_head.gpu_dtype;
        if !matches!(head, DType::BF16 | DType::Q8_0) {
            return Err(format!(
                "maple engine lanes: head dtype {head:?} is not BF16 or Q8"
            ));
        }
        let exact = hipfire_config::qwen4_lane_row_exact();
        let shared_rows = shared_exact_rows(gpu.arch_caps.is_gfx1151(), head);
        let n = exact_lane_count(n, exact, shared_rows).ok_or_else(|| {
            format!(
                "maple engine lanes: serve.batch_exact has no row-exact shared step on {} with a {head:?} head",
                gpu.arch
            )
        })?;
        // The range applies to the staged count, after an exact mode's cap.
        if !(2..=64).contains(&n) {
            return Err(format!("maple engine lanes: lane count {n} outside 2..=64"));
        }
        let kv = &self.state.kv;
        kv_row_bytes(kv)?;
        let vocab = self.config.vocab_size;
        let logits = gpu
            .zeros(&[n * vocab], DType::F32)
            .map_err(|e| format!("maple lane logits: {e:?}"))?;
        let top1 = match gpu.zeros(&[n * std::mem::size_of::<u32>()], DType::Raw) {
            Ok(top1) => top1,
            Err(e) => {
                let _ = gpu.free_tensor(logits);
                return Err(format!("maple lane argmax slots: {e:?}"));
            }
        };
        let mut staged = MapleLanes {
            lanes: Vec::with_capacity(n),
            logits,
            top1,
            sampled,
            exact,
            shared_rows,
        };
        let (layers, heads, head_dim, max_seq) =
            (kv.k_gpu.len(), kv.n_kv_heads, kv.head_dim, kv.max_seq);
        for _ in 0..n {
            let lane = if kv.quant_q8 {
                KvCache::new_gpu_q8(gpu, layers, heads, head_dim, max_seq)
            } else {
                KvCache::new_gpu_bf16(gpu, layers, heads, head_dim, max_seq)
            };
            match lane {
                Ok(kv) => staged.lanes.push(MapleLane {
                    kv,
                    n_tokens: 0,
                    tag: None,
                }),
                Err(e) => {
                    staged.free_gpu(gpu);
                    return Err(format!("maple lane KV: {e:?}"));
                }
            }
        }
        self.lanes = Some(staged);
        Ok(())
    }

    pub fn engine_lanes_sampled(&self) -> Option<bool> {
        self.lanes.as_ref().map(|l| l.sampled)
    }

    /// A lane step runs at most one row per staged lane, so the ack folds
    /// rows up to that count, not the whole row budget.
    pub fn engine_lanes_exact(&self, row_budget: usize) -> Option<ExactAck> {
        self.lanes
            .as_ref()
            .map(|l| lane_exact_ack(l.exact, l.shared_rows, row_budget.min(l.lanes.len())))
    }
}

/// Rows up to which a shared lane step gives each row the singleton's bits on
/// this load. Each row runs the one-row decode kernels on its lane; the head
/// takes the few-row projection. `maple_lane_parity` proved rows 2 to 8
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
        _limit: usize,
    ) -> Result<usize> {
        let rest = prompt.len().saturating_sub(self.state.n_tokens);
        Ok(if forward_batch_supported(&self.weights) {
            rest.min(crate::batch::MAPLE_PREFILL_CHUNK)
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
            prepared: None,
            ran: false,
        })
    }

    fn mesh_lanes(&mut self) -> Option<&mut dyn MeshLanes> {
        self.lanes.is_some().then_some(self as &mut dyn MeshLanes)
    }
}

const NO_MESH: &str = "the Maple one-owner mesh keeps its state and rollback on the bundle";

/// One epoch of a Maple load on its one-owner mesh.
struct MapleEngineBindings<'a> {
    bundle: &'a mut MapleBundle,
    tokens: &'a [u32],
    head: Option<EpochHead<'a>>,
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
        if rows == 0
            || epoch.route_rows != rows
            || self.tokens.len() != rows
            || epoch.route == MeshRoute::Verify
            || (epoch.route == MeshRoute::Decode && rows != 1)
            || epoch.start_position != at
            || at + rows > cap
        {
            return Err(format!(
                "invalid Maple mesh epoch: {:?} of {rows} rows at {} (state at {at}, capacity {cap})",
                epoch.route, epoch.start_position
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
                argmax_rows(gpu, &state.logits, top1, 1)?;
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

impl MeshLanes for MapleBundle {
    fn lane_capacity(&self) -> usize {
        self.lanes.as_ref().map_or(0, |l| l.lanes.len())
    }

    fn free_lanes(&self) -> usize {
        self.lanes.as_ref().map_or(0, |l| {
            l.lanes.iter().filter(|lane| lane.tag.is_none()).count()
        })
    }

    fn lane_rows(&self) -> usize {
        self.lane_capacity()
    }

    /// A turn never continues a lane: every turn starts cold.
    fn keeps_records(&self) -> bool {
        false
    }

    fn park(
        &mut self,
        gpus: &mut Gpus,
        tag: u64,
        prompt: &[u32],
        ran: &[u32],
        _seed: u32,
        _remaining: usize,
    ) -> std::result::Result<(), LaneTransferError> {
        let position = prompt.len() + ran.len();
        if self.state.n_tokens != position {
            return Err(LaneTransferError::Refused(format!(
                "maple park: the resident state sits at {}, not after its {position} tokens",
                self.state.n_tokens
            )));
        }
        let gpu = device(gpus)?;
        let staged = self.lanes.as_mut().ok_or("no maple engine lanes staged")?;
        let lane = staged
            .lanes
            .iter_mut()
            .find(|lane| lane.tag.is_none())
            .ok_or("no free maple engine lane")?;
        // A failed copy leaves the lane free and the resident state intact.
        copy_kv_rows(gpu, &lane.kv, &self.state.kv, position)
            .map_err(LaneTransferError::Refused)?;
        lane.n_tokens = position;
        lane.tag = Some(tag);
        // The next turn's `begin_prompt` resets the resident position.
        self.state.n_tokens = 0;
        Ok(())
    }

    fn unpark(
        &mut self,
        _gpus: &mut Gpus,
        tag: u64,
        _tokens: &[u32],
        _drafter: Option<&mut dyn Speculator>,
    ) -> std::result::Result<(), LaneTransferError> {
        Err(LaneTransferError::Refused(format!(
            "maple lane {tag} is not a conversation record"
        )))
    }

    fn step_lanes(
        &mut self,
        gpus: &mut Gpus,
        rows: &[(u64, u32, LanePick)],
    ) -> Result<Vec<DecodeOut>> {
        let gpu = device(gpus)?;
        let MapleBundle {
            config,
            weights,
            state,
            lanes,
            ..
        } = self;
        let staged = lanes.as_mut().ok_or("no maple engine lanes staged")?;
        let lane_of = rows
            .iter()
            .map(|&(tag, ..)| {
                staged
                    .lanes
                    .iter()
                    .position(|lane| lane.tag == Some(tag))
                    .ok_or_else(|| format!("no maple lane holds request {tag}"))
            })
            .collect::<Result<Vec<_>>>()?;
        // An exact-class row joins the shared step only when that step is
        // row-exact; otherwise it runs the one-row decode below. Staging caps
        // an exact mode at `shared_rows` lanes, so today the fallback serves
        // only a lone row; the filter guards a load that changes that cap.
        let row_exact = rows.len() <= staged.shared_rows;
        let shared: Vec<usize> = (0..rows.len())
            .filter(|&i| row_exact || !class_row_exact(staged.exact, rows[i].2.class()))
            .collect();
        let vocab = config.vocab_size;
        let mut outs: Vec<Option<DecodeOut>> = rows.iter().map(|_| None).collect();

        if shared.len() >= 2 {
            let n = shared.len();
            let tokens: Vec<u32> = shared.iter().map(|&i| rows[i].1).collect();
            let kvs: Vec<(&KvCache, usize)> = shared
                .iter()
                .map(|&i| {
                    let lane = &staged.lanes[lane_of[i]];
                    (&lane.kv, lane.n_tokens)
                })
                .collect();
            let logits = view(&staged.logits, 0, &[n * vocab]);
            crate::forward::forward_lane_rows(config, weights, state, gpu, &tokens, &kvs, &logits)?;
            let top1 = if shared.iter().any(|&i| rows[i].2 == LanePick::Top1) {
                argmax_rows(gpu, &logits, &staged.top1, n)?;
                read_top1(gpu, &staged.top1, n)?
            } else {
                Vec::new()
            };
            let host = if shared.iter().any(|&i| rows[i].2 != LanePick::Top1) {
                gpu.download_f32(&logits)
                    .map_err(|e| format!("maple lane logits: {e:?}"))?
            } else {
                Vec::new()
            };
            for (r, &i) in shared.iter().enumerate() {
                staged.lanes[lane_of[i]].n_tokens += 1;
                outs[i] = Some(match rows[i].2 {
                    LanePick::Top1 => DecodeOut::Top1(top1[r]),
                    _ => DecodeOut::Logits(host[r * vocab..(r + 1) * vocab].to_vec()),
                });
            }
        }

        // Lone rows (and exact-class rows of a step wider than `shared_rows`,
        // which the staging cap rules out): the one-row decode on the lane's
        // KV, swapped into the resident state.
        for (i, &(_, token, pick)) in rows.iter().enumerate() {
            if outs[i].is_some() {
                continue;
            }
            let lane = &mut staged.lanes[lane_of[i]];
            let resident_at = state.n_tokens;
            std::mem::swap(&mut state.kv, &mut lane.kv);
            state.n_tokens = lane.n_tokens;
            let out = decode_step_device(config, weights, state, gpu, token, lane.n_tokens as u32)
                .and_then(|()| match pick {
                    LanePick::Top1 => argmax_rows(gpu, &state.logits, &staged.top1, 1)
                        .and_then(|()| read_top1(gpu, &staged.top1, 1))
                        .map(|ids| DecodeOut::Top1(ids[0])),
                    _ => gpu
                        .download_f32(&state.logits)
                        .map(DecodeOut::Logits)
                        .map_err(|e| format!("maple lane logits: {e:?}")),
                });
            std::mem::swap(&mut state.kv, &mut lane.kv);
            state.n_tokens = resident_at;
            outs[i] = Some(out?);
            lane.n_tokens += 1;
        }
        Ok(outs.into_iter().flatten().collect())
    }

    fn free_lane(&mut self, tag: u64) {
        if let Some(lane) = self
            .lanes
            .as_mut()
            .and_then(|l| l.lanes.iter_mut().find(|lane| lane.tag == Some(tag)))
        {
            lane.tag = None;
            lane.n_tokens = 0;
        }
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
