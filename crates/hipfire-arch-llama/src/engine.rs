// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! LLaMA / plain-Qwen3 (arch 0 and arch 1) G12 engine-loop family contract
//! ([`MeshFamily`]) and multi-lane decode ([`MeshLanes`]).
//!
//! All forward execution lives in `hipfire_runtime::llama`; this module binds
//! one-owner mesh epochs and lane-major Q8 KV arenas onto those shared entries.

use crate::carrier::LlamaBundle;
use hipfire_config::LaneRowExact;
use hipfire_dispatch::pipeline::step_graph::{OpId, OpKind, StepGraph};
use hipfire_runtime::batch_exact::{class_row_exact, decode_lane_row_exact, ExactAck};
use hipfire_runtime::llama::{self, KvCache, PrefillBatchScratch};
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
use hipfire_runtime::spec::Speculator;
use hipfire_runtime::weight_manifest::{StateEntry, WeightEntry};
use rdna_compute::{DType, Gpu, GpuTensor};

/// Maximum batched logits buffer size for shared lane LM head (64 MiB).
const MAX_LANE_LOGITS_BYTES: usize = 64 * 1024 * 1024;

/// The one band of a one-owner mesh: device 0.
fn device(gpus: &mut Gpus) -> Result<&mut Gpu> {
    match gpus.devices.as_mut_slice() {
        [gpu] => Ok(gpu),
        _ => Err("a LLaMA engine load runs on a one-owner mesh".into()),
    }
}

fn q8_row_bytes(kv: &KvCache) -> usize {
    kv.n_kv_heads * (kv.head_dim / 32) * 34
}

fn alloc_q8_arena(gpu: &mut Gpu, kv: &KvCache, n: usize) -> Result<KvCache> {
    let rows = n * kv.max_seq;
    KvCache::new_gpu_q8(gpu, kv.k_gpu.len(), kv.n_kv_heads, kv.head_dim, rows)
        .map_err(|e| format!("llama lane KV: {e:?}"))
}

fn q8_lane_view(gpu: &mut Gpu, arena: &KvCache, kv: &KvCache, lane: usize) -> Result<KvCache> {
    let lane_bytes = kv.max_seq * q8_row_bytes(kv);
    if !lane_bytes.is_multiple_of(4) {
        return Err(format!(
            "llama lane KV: {lane_bytes} lane bytes are not whole words"
        ));
    }
    let (offset, len) = (lane * lane_bytes / 4, lane_bytes / 4);
    let views = |tensors: &[GpuTensor]| {
        tensors
            .iter()
            .map(|t| t.try_sub_offset(offset, len))
            .collect::<std::result::Result<Vec<_>, String>>()
    };
    let mut view = KvCache::new_gpu_q8(gpu, 0, kv.n_kv_heads, kv.head_dim, kv.max_seq)
        .map_err(|e| format!("llama lane KV view: {e:?}"))?;
    view.k_gpu = views(&arena.k_gpu)?;
    view.v_gpu = views(&arena.v_gpu)?;
    Ok(view)
}

fn copy_q8_rows(gpu: &mut Gpu, dst: &KvCache, src: &KvCache, rows: usize) -> Result<()> {
    if rows == 0 {
        return Ok(());
    }
    let bytes = rows * q8_row_bytes(src);
    for (d, s) in dst
        .k_gpu
        .iter()
        .chain(&dst.v_gpu)
        .zip(src.k_gpu.iter().chain(&src.v_gpu))
    {
        gpu.memcpy_dtod_at_auto(&d.buf, 0, &s.buf, 0, bytes)
            .map_err(|e| format!("llama lane KV copy: {e:?}"))?;
    }
    Ok(())
}

struct LlamaLane {
    /// Non-owning view into `LlamaLanes::arena`; never freed independently.
    kv: KvCache,
    n_tokens: usize,
    live_tokens: Vec<u32>,
    /// Prompt length at turn start for cancel rewind.
    turn_start: usize,
    tag: Option<u64>,
}

/// Staged engine lanes for LLaMA (arch 0 and arch 1).
pub(crate) struct LlamaLanes {
    arena: KvCache,
    lanes: Vec<LlamaLane>,
    pbs: PrefillBatchScratch,
    row_lane_buf: GpuTensor,
    logits_batch: Option<GpuTensor>,
    top1_buf: GpuTensor,
    sampled: bool,
    mixed: bool,
    exact: LaneRowExact,
}

impl LlamaLanes {
    pub(crate) fn free_gpu(self, gpu: &mut Gpu) {
        let _ = self.arena.free_gpu(gpu);
        self.pbs.free_gpu(gpu);
        let _ = gpu.free_tensor(self.row_lane_buf);
        if let Some(logits) = self.logits_batch {
            let _ = gpu.free_tensor(logits);
        }
        let _ = gpu.free_tensor(self.top1_buf);
    }
}

impl LlamaBundle {
    /// Stage `n` engine lanes with a lane-major Q8 KV arena.
    pub fn stage_engine_lanes(
        &mut self,
        gpu: &mut Gpu,
        n: usize,
        sampled: bool,
        _drafter: Option<&mut dyn Speculator>,
    ) -> Result<()> {
        if self.lanes.is_some() {
            return Err("llama engine lanes are already staged".into());
        }
        if n < 2 || n > 64 {
            return Err(format!("llama engine lanes: lane count {n} outside 2..=64"));
        }
        if !self.kv.quant_q8 {
            return Err("llama engine lanes require Q8 KV cache".into());
        }
        let arena = alloc_q8_arena(gpu, &self.kv, n)?;
        let pbs = match PrefillBatchScratch::new(gpu, &self.config, n, self.kv.max_seq) {
            Ok(pbs) => pbs,
            Err(e) => {
                let _ = arena.free_gpu(gpu);
                return Err(format!("llama lane scratch: {e:?}"));
            }
        };
        let row_lane_buf = match gpu.alloc_tensor(&[n], DType::F32) {
            Ok(t) => t,
            Err(e) => {
                pbs.free_gpu(gpu);
                let _ = arena.free_gpu(gpu);
                return Err(format!("llama lane row_lane buf: {e:?}"));
            }
        };
        let top1_buf = match gpu.zeros(&[n * std::mem::size_of::<u32>()], DType::Raw) {
            Ok(t) => t,
            Err(e) => {
                let _ = gpu.free_tensor(row_lane_buf);
                pbs.free_gpu(gpu);
                let _ = arena.free_gpu(gpu);
                return Err(format!("llama lane top1 buf: {e:?}"));
            }
        };
        let logits_bytes = n.saturating_mul(self.config.vocab_size).saturating_mul(4);
        let logits_batch = if llama::llama_output_batchable(self.weights.output.gpu_dtype)
            && logits_bytes <= MAX_LANE_LOGITS_BYTES
        {
            gpu.alloc_tensor(&[n, self.config.vocab_size], DType::F32)
                .ok()
        } else {
            None
        };
        let mixed = llama::llama_lane_rows_eligible(gpu, &self.weights, &self.kv);
        let mut staged = LlamaLanes {
            arena,
            lanes: Vec::with_capacity(n),
            pbs,
            row_lane_buf,
            logits_batch,
            top1_buf,
            sampled,
            mixed,
            exact: hipfire_config::qwen4_lane_row_exact(),
        };
        for i in 0..n {
            match q8_lane_view(gpu, &staged.arena, &self.kv, i) {
                Ok(kv) => staged.lanes.push(LlamaLane {
                    kv,
                    n_tokens: 0,
                    live_tokens: Vec::new(),
                    turn_start: 0,
                    tag: None,
                }),
                Err(error) => {
                    staged.free_gpu(gpu);
                    return Err(error);
                }
            }
        }
        self.lanes = Some(staged);
        Ok(())
    }

    pub fn engine_lanes_sampled(&self) -> Option<bool> {
        self.lanes.as_ref().map(|s| s.sampled)
    }

    pub fn engine_lanes_exact(&self, row_budget: usize) -> Option<ExactAck> {
        self.lanes.as_ref().map(|s| {
            ExactAck::of(s.sampled, row_budget, |phase, rows, class| {
                decode_lane_row_exact(s.mixed, s.exact, phase, rows, class)
            })
        })
    }

    pub(crate) fn live_prefix_len(&self, prompt: &[u32], cap: usize) -> usize {
        if self.kv.compact_offset != 0 || self.n_tokens != self.live_tokens.len() {
            return 0;
        }
        let matched = hipfire_runtime::prefix::continuation(
            &self.live_tokens,
            self.live_prompt_len.min(self.live_tokens.len()),
            prompt,
        );
        if matched <= cap {
            matched
        } else {
            0
        }
    }

    pub(crate) fn commit_live_prefix(&mut self, consumed: &[u32]) {
        if consumed.is_empty() || self.kv.compact_offset != 0 {
            self.live_tokens.clear();
            return;
        }
        // A speculative turn that ended on EOS inside an accepted window ran
        // rows past the committed history: rewind to it so the next turn reuses.
        let keep = consumed.len().min(self.n_tokens);
        self.n_tokens = keep;
        self.live_tokens.clear();
        self.live_tokens.extend_from_slice(&consumed[..keep]);
    }
}

// Avoid cuts that force a sub-4-row prefill onto Llama's per-token fallback.
fn llama_prefill_rows(rem: usize, limit: usize) -> usize {
    let legacy_max = llama::PREFILL_MAX_BATCH;
    let legacy_rows = if rem > legacy_max && rem - legacy_max < 4 {
        legacy_max - 4
    } else {
        rem.min(legacy_max)
    };
    let rows = rem.min(legacy_max.min(limit));
    let tail = rem - rows;
    if rows < 4 && tail > 0 {
        return legacy_rows;
    }
    if tail == 0 || tail >= 4 {
        return rows;
    }
    if rows == legacy_max {
        return legacy_max - 4;
    }
    let adjusted = rows - (4 - tail);
    if adjusted >= 4 {
        adjusted
    } else {
        legacy_rows
    }
}

impl MeshFamily for LlamaBundle {
    fn step_graph(&self, head: bool, top1: bool) -> Result<StepGraph> {
        dense_kv_step_graph(
            "LLaMA",
            self.config.n_layers,
            self.config.dim,
            self.config.n_kv_heads * self.config.head_dim,
            self.config.vocab_size,
            OpKind::GatedMlp,
            head,
            top1,
        )
    }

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
                "a LLaMA load runs on a one-owner mesh, not {n} devices"
            )),
        }
    }

    fn position(&self) -> usize {
        self.n_tokens
    }

    fn begin_prompt(&mut self, _gpus: &mut Gpus, prompt: &[u32], reused: usize) -> Result<()> {
        if reused >= prompt.len() {
            return Err(format!(
                "llama prefill: reusing {reused} of {} prompt tokens leaves nothing to compute",
                prompt.len()
            ));
        }
        if reused == 0 {
            self.live_prompt_len = prompt.len();
            self.kv.compact_offset = 0;
            self.n_tokens = 0;
            self.live_tokens.clear();
            self.resident_turn_start = 0;
            return Ok(());
        }
        if self.kv.compact_offset != 0
            || reused > self.live_tokens.len()
            || reused > self.n_tokens
            || self.live_tokens[..reused] != prompt[..reused]
        {
            return Err(format!(
                "llama prefill: cannot reuse {reused} tokens from live state at {}",
                self.n_tokens
            ));
        }
        self.n_tokens = reused;
        self.live_tokens.truncate(reused);
        self.resident_turn_start = reused;
        self.live_prompt_len = prompt.len();
        Ok(())
    }

    fn next_prompt_rows(
        &mut self,
        _gpus: &mut Gpus,
        prompt: &[u32],
        limit: usize,
    ) -> Result<usize> {
        let rem = prompt.len().saturating_sub(self.n_tokens);
        Ok(llama_prefill_rows(rem, adaptive_prompt_limit(limit)))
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
        if input.device_token.is_some() {
            return Err("a LLaMA decode epoch takes its token from the host".into());
        }
        run(&mut LlamaEngineBindings {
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

const NO_MESH: &str = "the LLaMA one-owner mesh keeps its session and rollback on the bundle";

struct LlamaEngineBindings<'a> {
    bundle: &'a mut LlamaBundle,
    tokens: &'a [u32],
    head: Option<EpochHead<'a>>,
    prepared: Option<ForwardEpoch>,
    ran: bool,
}

impl LlamaEngineBindings<'_> {
    fn require_prepared(&self, epoch: &ForwardEpoch) -> Result<()> {
        if self.prepared != Some(*epoch) {
            return Err("LLaMA mesh epoch has not been prepared".into());
        }
        Ok(())
    }
}

impl MeshStepBindings for LlamaEngineBindings<'_> {
    fn prepare_epoch(&mut self, epoch: &ForwardEpoch) -> Result<()> {
        self.prepared = None;
        let rows = epoch.actual_rows;
        let at = self.bundle.n_tokens;
        if rows == 0
            || epoch.route_rows != rows
            || self.tokens.len() != rows
            || epoch.route == MeshRoute::Verify
            || (epoch.route == MeshRoute::Decode && rows != 1)
            || epoch.start_position != at
            || at + rows > self.bundle.kv.physical_cap
        {
            return Err(format!(
                "invalid LLaMA mesh epoch: {:?} of {rows} rows at {} (state at {at}, capacity {})",
                epoch.route, epoch.start_position, self.bundle.kv.physical_cap
            ));
        }
        if self
            .tokens
            .iter()
            .any(|&tok| tok as usize >= self.bundle.config.vocab_size)
        {
            return Err("LLaMA mesh token is outside the vocabulary".into());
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
            return Err("the LLaMA trunk runs once, on owner 0".into());
        }
        self.ran = true;
        let pos = epoch.start_position;
        match (epoch.route, self.tokens) {
            (MeshRoute::Decode, &[token]) => {
                llama::forward_scratch_embed(
                    gpu,
                    &self.bundle.weights,
                    &self.bundle.config,
                    token,
                    pos,
                    &self.bundle.scratch,
                )
                .and_then(|()| {
                    llama::forward_scratch_compute(
                        gpu,
                        &self.bundle.weights,
                        &self.bundle.config,
                        pos,
                        &mut self.bundle.kv,
                        &self.bundle.scratch,
                    )
                })
                .map_err(|e| format!("llama decode forward: {e:?}"))?;
                self.bundle.n_tokens = pos + 1;
            }
            (_, tokens) => {
                let batched = llama::llama_batched_prefill_eligible(
                    &gpu.arch,
                    hipfire_runtime::config::get().prefill_batched,
                    self.bundle.kv.quant_q8,
                    tokens.len(),
                ) && llama::layers_batchable(&self.bundle.weights, &gpu.arch);
                if batched {
                    if self.bundle.prefill_scratch.is_none() {
                        let pbs = PrefillBatchScratch::new(
                            gpu,
                            &self.bundle.config,
                            llama::PREFILL_MAX_BATCH,
                            self.bundle.kv.max_seq,
                        )
                        .map_err(|e| format!("llama prefill scratch: {e:?}"))?;
                        self.bundle.prefill_scratch = Some(pbs);
                    }
                    llama::forward_prefill_batch(
                        gpu,
                        &self.bundle.weights,
                        &self.bundle.config,
                        tokens,
                        pos,
                        &mut self.bundle.kv,
                        &self.bundle.scratch,
                        self.bundle.prefill_scratch.as_ref(),
                    )
                    .map_err(|e| format!("llama prefill batch: {e:?}"))?;
                } else {
                    for (i, &tok) in tokens.iter().enumerate() {
                        llama::forward_scratch_embed(
                            gpu,
                            &self.bundle.weights,
                            &self.bundle.config,
                            tok,
                            pos + i,
                            &self.bundle.scratch,
                        )
                        .and_then(|()| {
                            llama::forward_scratch_compute(
                                gpu,
                                &self.bundle.weights,
                                &self.bundle.config,
                                pos + i,
                                &mut self.bundle.kv,
                                &self.bundle.scratch,
                            )
                        })
                        .map_err(|e| format!("llama prefill token: {e:?}"))?;
                    }
                }
                self.bundle.n_tokens = pos + tokens.len();
            }
        }
        if let Some(head) = self.head {
            let vocab = self.bundle.config.vocab_size;
            if let Some(top1) = head.top1 {
                gpu.argmax_f32_batched(&self.bundle.scratch.logits, top1, vocab, 1)
                    .map_err(|e| format!("llama mesh head argmax: {e:?}"))?;
            } else {
                gpu.memcpy_dtod_auto(&head.logits.buf, &self.bundle.scratch.logits.buf, vocab * 4)
                    .map_err(|e| format!("llama mesh head logits: {e:?}"))?;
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
        Err("a LLaMA one-owner mesh has no band boundary".into())
    }

    fn apply_rank_marks(&mut self, owner: usize, epoch: &ForwardEpoch) -> Result<()> {
        self.require_prepared(epoch)?;
        if owner != 0 || !self.ran {
            return Err("LLaMA mesh marks before its trunk ran".into());
        }
        if self.bundle.n_tokens != epoch.start_position + epoch.actual_rows {
            return Err("LLaMA mesh state did not advance by the epoch's rows".into());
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
            return Err("unknown LLaMA mesh rank".into());
        }
        self.prepared = None;
        self.bundle.kv.compact_offset = 0;
        self.bundle.n_tokens = 0;
        self.bundle.live_tokens.clear();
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

impl MeshLanes for LlamaBundle {
    fn lane_capacity(&self) -> usize {
        self.lanes.as_ref().map_or(0, |s| s.lanes.len())
    }

    fn free_lanes(&self) -> usize {
        self.lanes
            .as_ref()
            .map_or(0, |s| s.lanes.iter().filter(|l| l.tag.is_none()).count())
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
        gpus: &mut Gpus,
        tag: u64,
        prompt: &[u32],
        ran: &[u32],
        _seed: u32,
        _remaining: usize,
    ) -> std::result::Result<(), LaneTransferError> {
        let position = prompt.len() + ran.len();
        if self.n_tokens != position {
            return Err(LaneTransferError::Refused(format!(
                "llama park: resident state sits at {}, not after its {position} tokens",
                self.n_tokens
            )));
        }
        let gpu = device(gpus).map_err(LaneTransferError::Refused)?;
        let staged = self
            .lanes
            .as_mut()
            .ok_or_else(|| LaneTransferError::Refused("no llama engine lanes staged".into()))?;
        let lane = staged
            .lanes
            .iter_mut()
            .find(|l| l.tag.is_none())
            .ok_or_else(|| LaneTransferError::Refused("no free llama engine lane".into()))?;
        copy_q8_rows(gpu, &lane.kv, &self.kv, position).map_err(LaneTransferError::Refused)?;
        lane.n_tokens = position;
        lane.live_tokens.clear();
        lane.live_tokens.extend_from_slice(prompt);
        lane.live_tokens.extend_from_slice(ran);
        lane.turn_start = self.resident_turn_start;
        lane.tag = Some(tag);
        self.kv.compact_offset = 0;
        self.n_tokens = 0;
        self.live_tokens.clear();
        self.resident_turn_start = 0;
        Ok(())
    }

    fn unpark(
        &mut self,
        gpus: &mut Gpus,
        tag: u64,
        tokens: &[u32],
        _drafter: Option<&mut dyn Speculator>,
    ) -> std::result::Result<(), LaneTransferError> {
        let gpu = device(gpus).map_err(LaneTransferError::Refused)?;
        let staged = self
            .lanes
            .as_mut()
            .ok_or_else(|| LaneTransferError::Refused("no llama engine lanes staged".into()))?;
        let lane = staged
            .lanes
            .iter_mut()
            .find(|l| l.tag == Some(tag))
            .ok_or_else(|| LaneTransferError::Refused(format!("no llama lane holds {tag}")))?;
        let keep = tokens.len().min(lane.n_tokens);
        if lane.live_tokens.len() < keep || lane.live_tokens[..keep] != tokens[..keep] {
            return Err(LaneTransferError::Refused(format!(
                "llama unpark: lane {tag} tokens do not match requested prefix"
            )));
        }
        copy_q8_rows(gpu, &self.kv, &lane.kv, keep).map_err(LaneTransferError::Transferred)?;
        self.kv.compact_offset = 0;
        self.n_tokens = keep;
        self.live_tokens.clear();
        self.live_tokens.extend_from_slice(&tokens[..keep]);
        self.resident_turn_start = 0;
        self.live_prompt_len = keep;
        lane.tag = None;
        lane.n_tokens = 0;
        lane.live_tokens.clear();
        lane.turn_start = 0;
        Ok(())
    }

    fn rewind_point(&self, tag: u64) -> Option<usize> {
        let lane = self
            .lanes
            .as_ref()?
            .lanes
            .iter()
            .find(|l| l.tag == Some(tag))?;
        (lane.turn_start > 0).then_some(lane.turn_start)
    }

    fn mark_for(&self, ran: &[u32]) -> Option<usize> {
        hipfire_runtime::mesh_family::dense_turn_mark(self.resident_turn_start, ran)
    }

    fn step_lanes(
        &mut self,
        gpus: &mut Gpus,
        rows: &[(u64, u32, LanePick)],
    ) -> Result<Vec<DecodeOut>> {
        let gpu = device(gpus)?;
        let LlamaBundle {
            config,
            weights,
            scratch,
            kv,
            lanes,
            ..
        } = self;
        let staged = lanes.as_mut().ok_or("no llama engine lanes staged")?;
        let lane_of = rows
            .iter()
            .map(|&(tag, ..)| {
                staged
                    .lanes
                    .iter()
                    .position(|l| l.tag == Some(tag))
                    .ok_or_else(|| format!("no llama lane holds request {tag}"))
            })
            .collect::<Result<Vec<_>>>()?;
        let mode = staged.exact;
        let shared: Vec<usize> = (0..rows.len())
            .filter(|&i| !class_row_exact(mode, rows[i].2.class()))
            .collect();
        let mut outs: Vec<Option<DecodeOut>> = (0..rows.len()).map(|_| None).collect();

        if staged.mixed && shared.len() >= 2 {
            let tokens: Vec<u32> = shared.iter().map(|&i| rows[i].1).collect();
            let positions: Vec<usize> = shared
                .iter()
                .map(|&i| staged.lanes[lane_of[i]].n_tokens)
                .collect();
            let row_lanes: Vec<usize> = shared.iter().map(|&i| lane_of[i]).collect();
            let want_logits: Vec<bool> = shared
                .iter()
                .map(|&i| rows[i].2 != LanePick::Top1)
                .collect();
            let lane_views: Vec<&KvCache> = staged.lanes.iter().map(|l| &l.kv).collect();
            let lane_cap = kv.max_seq;
            let mixed_out = llama::forward_lane_rows(
                gpu,
                weights,
                config,
                &tokens,
                &positions,
                &row_lanes,
                lane_cap,
                &mut staged.arena,
                &lane_views,
                scratch,
                &staged.pbs,
                &staged.row_lane_buf,
                staged.logits_batch.as_ref(),
                &staged.top1_buf,
                &want_logits,
            )
            .map_err(|e| format!("llama lane forward: {e:?}"))?;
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
            let pos = lane.n_tokens;
            std::mem::swap(kv, &mut lane.kv);
            let res = llama::forward_scratch_embed(gpu, weights, config, token, pos, scratch)
                .and_then(|()| {
                    llama::forward_scratch_compute(gpu, weights, config, pos, kv, scratch)
                })
                .and_then(|()| {
                    if pick != LanePick::Top1 {
                        gpu.download_f32(&scratch.logits).map(DecodeOut::Logits)
                    } else {
                        gpu.argmax_f32(&scratch.logits, config.vocab_size)
                            .map(DecodeOut::Top1)
                    }
                });
            std::mem::swap(kv, &mut lane.kv);
            let out = res.map_err(|e| format!("llama lane one-row decode: {e:?}"))?;
            lane.n_tokens += 1;
            lane.live_tokens.push(token);
            outs[i] = Some(out);
        }

        Ok(outs.into_iter().flatten().collect())
    }

    fn free_lane(&mut self, tag: u64) {
        if let Some(lane) = self
            .lanes
            .as_mut()
            .and_then(|s| s.lanes.iter_mut().find(|l| l.tag == Some(tag)))
        {
            lane.tag = None;
            lane.n_tokens = 0;
            lane.live_tokens.clear();
            lane.turn_start = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::Llama;
    use hipfire_runtime::device_mesh::DeviceMesh;
    use hipfire_runtime::llama::LlamaConfig;
    use hipfire_runtime::mesh_family::dense_kv_step_graph;
    use hipfire_runtime::mesh_placement::BandPlacement;
    use hipfire_runtime::mesh_split::split_program;
    use hipfire_runtime::weight_manifest::plan_manifest;

    #[test]
    fn step_program_plans_on_a_one_owner_mesh() {
        let cfg = LlamaConfig {
            dim: 960,
            hidden_dim: 2560,
            n_layers: 32,
            n_heads: 15,
            n_kv_heads: 5,
            vocab_size: 49152,
            head_dim: 64,
            norm_eps: 1e-5,
            rope_freq_base: 100_000.0,
            rope_llama3: rdna_compute::rope::RopeLlama3::OFF,
            max_seq_len: 2048,
            bos_token: 1,
            eos_token: 2,
            has_qk_norm: false,
            arch: hipfire_runtime::llama::ModelArch::Llama,
        };
        let mesh = DeviceMesh::single().unwrap();
        let placement = BandPlacement::uniform(&mesh, cfg.n_layers).unwrap();
        let state = Llama::state_manifest(&cfg);
        let planned = plan_manifest(&[], &state, &mesh, cfg.n_layers, &placement).unwrap();
        for (head, top1) in [(false, false), (true, false), (true, true)] {
            let graph = dense_kv_step_graph(
                "LLaMA",
                cfg.n_layers,
                cfg.dim,
                cfg.n_kv_heads * cfg.head_dim,
                cfg.vocab_size,
                hipfire_dispatch::pipeline::step_graph::OpKind::GatedMlp,
                head,
                top1,
            )
            .unwrap();
            split_program(&graph, &planned, &mesh).unwrap();
        }
    }

    #[test]
    fn adaptive_prefill_limit_preserves_llama_minimum_batch_tail() {
        let max = super::llama::PREFILL_MAX_BATCH;
        assert_eq!(super::llama_prefill_rows(max + 3, usize::MAX), max - 4);
        assert_eq!(super::llama_prefill_rows(max + 1, max - 1), max - 3);
        // A cap below MIN_BATCH cannot split safely, so retain the legacy chunk.
        assert_eq!(super::llama_prefill_rows(6, 5), 6);
        assert_eq!(super::llama_prefill_rows(10, 3), 10);
        assert_eq!(super::llama_prefill_rows(max + 1, 3), max - 4);
    }
}
