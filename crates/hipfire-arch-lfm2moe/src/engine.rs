// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! LFM2.5 dense and MoE bindings for the shared G12 engine loop and the runtime
//! lane store ([`hipfire_runtime::lane_store`], [`LaneStateFamily`]).
//!
//! Layout contract:
//! - Resident decode (`decode_step` / `decode_device`) keeps per-layer conv
//!   history in channel-major `[C, K - 1]` order (`state.conv_states[ci]`) so
//!   single-lane decode, hipGraph, Redline and `SpecTarget` stay byte-identical.
//! - Engine lanes keep per-lane conv slabs (`live_slabs[lane]` and
//!   `snap_slabs[lane]`) in tap-major `[K - 1, C]` order at offset
//!   `ci * (K - 1) * C * 4` so `Step::GatedShortConvLanes` and
//!   `execute_causal_conv_rollback_lanes` run multi-row scan and multi-layer
//!   partial-accept rollback across all active lanes in one launch each.
//! - Transfers between resident state and a lane (`transfer_to_lane`,
//!   `transfer_to_resident`, `step_one`, `prepare_window_lane`,
//!   `finish_window_lane`) transpose `[C, K - 1] <-> [K - 1, C]` on GPU via
//!   `gpu.transpose_f32`.

use crate::config::{Lfm2MoeConfig, MixerKind};
use crate::forward::{self, EngineLaneForward};
use crate::lfm2moe::{engine_lane_formats_supported, Lfm2MoeState, Lfm2MoeWeights};
use crate::spec_impl::Lfm2MoeBundle;
use hipfire_config::LaneRowExact;
use hipfire_dispatch::families::moe::MOE_GROUPED_BLOCK_M;
use hipfire_dispatch::pipeline::execute_causal_conv_rollback_lanes;
use hipfire_dispatch::pipeline::sealed_moe::checked_grouped_m_total_bound;
use hipfire_dispatch::pipeline::step_graph::{
    OpDecl, OpId, OpKind, ResourceClass, ResourceDecl, SplitRule, StateClass, StepGraph,
};
use hipfire_runtime::batch_exact::ExactAck;
use hipfire_runtime::lane_store::{LaneAlloc, LaneBackingPolicy, LaneStateFamily, LaneStore};
use hipfire_runtime::llama::KvCache;
use hipfire_runtime::mesh_family::{
    DecodeOut, EpochHead, EpochInput, EpochRecipe, LaneCapture, LanePick, LaneRows, LaneSlots,
    LaneTransferError, MeshFamily, MeshLanes,
};
use hipfire_runtime::mesh_split::PlannedCollective;
use hipfire_runtime::multi_gpu::executor::{
    BoundaryIo, ForwardEpoch, MeshCheckpointId, MeshCheckpointKey, MeshRoute, MeshStepBindings,
    Result,
};
use hipfire_runtime::multi_gpu::Gpus;
use hipfire_runtime::session_cache::{SessionDriver, SessionRoute};
use hipfire_runtime::spec::{SpecTarget, Speculator};
use hipfire_runtime::vision::{MediaIdentity, PrefillMedia};
use hipfire_runtime::weight_manifest::{StateEntry, StateKind, WeightEntry};
use rdna_compute::recurrent_lanes::{CausalConvLanesEntry, RecLane};
use rdna_compute::tensor_ops::{copy_regions, CopyRegion};
use rdna_compute::{DType, Gpu, GpuTensor};

/// Maximum rows of one shared lane or verify epoch (bounded by 64-bit active_mask).
const MAX_LANE_EPOCH_ROWS: usize = 64;

/// Prompt chunk size for singleton prefill epochs (allows abort checks and
/// snapshot boundary captures without extra per-token executor overhead).
const LFM2_PREFILL_CHUNK: usize = 64;

/// The one owner of a single-device LFM2 mesh: device 0.
pub(crate) fn device(gpus: &mut Gpus) -> Result<&mut Gpu> {
    match gpus.devices.as_mut_slice() {
        [gpu] => Ok(gpu),
        _ => Err("an LFM2 mesh runs on one owner".into()),
    }
}

/// Hybrid KV + conv state manifest for LFM2.
pub fn lfm2_state_manifest(cfg: &Lfm2MoeConfig) -> Vec<StateEntry> {
    cfg.layer_types
        .iter()
        .enumerate()
        .map(|(layer, kind)| match kind {
            MixerKind::Conv => StateEntry::new(StateKind::Conv, layer),
            MixerKind::Attention => StateEntry::new(StateKind::Kv { quant: "q8".into() }, layer),
        })
        .collect()
}

/// Declared step graph of one LFM2 forward pass (for the one-owner mesh planner).
pub fn lfm2_step_graph(cfg: &Lfm2MoeConfig, head: bool, top1: bool) -> Result<StepGraph> {
    if cfg.num_hidden_layers == 0 || cfg.layer_types.len() != cfg.num_hidden_layers {
        return Err("LFM2 step graph: invalid layer configuration".into());
    }
    if top1 && !head {
        return Err("LFM2 step graph: top-1 rows require the LM head".into());
    }
    let error = |e| format!("LFM2 step graph: {e}");
    let mut graph = StepGraph::new();
    let mut resource = |class: ResourceClass, shape: &[usize]| {
        graph
            .add_resource(ResourceDecl {
                class,
                shape: shape.to_vec(),
                alias: None,
            })
            .map_err(error)
    };
    let x = resource(ResourceClass::Activation, &[cfg.hidden_size])?;
    let tokens = resource(ResourceClass::Input, &[1])?;
    let logits = resource(ResourceClass::Output, &[cfg.vocab_size])?;
    let top1_rows = resource(ResourceClass::Output, &[1])?;
    let conv_width = cfg.hidden_size * cfg.conv_kernel_size.saturating_sub(1);
    let kv_width = cfg.kv_dim();

    let mut ops = Vec::new();
    let mut op = |kind, layer, reads: Vec<_>, writes: Vec<_>| {
        ops.push(OpDecl {
            kind,
            layer: Some(layer),
            rule: SplitRule::Opaque,
            reads,
            writes,
        });
    };
    op(OpKind::Embed, 0, vec![tokens], vec![x]);
    for (layer, kind) in cfg.layer_types.iter().enumerate() {
        match kind {
            MixerKind::Conv => {
                let s = resource(
                    ResourceClass::State {
                        class: StateClass::Conv,
                        layer,
                    },
                    &[conv_width],
                )?;
                op(OpKind::GatedShortConv, layer, vec![x, s], vec![x, s]);
            }
            MixerKind::Attention => {
                let s = resource(
                    ResourceClass::State {
                        class: StateClass::Kv,
                        layer,
                    },
                    &[kv_width],
                )?;
                op(OpKind::Attend, layer, vec![x, s], vec![x, s]);
            }
        }
        let ffn_kind = if cfg.num_experts > 0 && layer >= cfg.num_dense_layers {
            OpKind::Moe
        } else {
            OpKind::GatedMlp
        };
        op(ffn_kind, layer, vec![x], vec![x]);
    }
    if head {
        let last = cfg.num_hidden_layers - 1;
        op(OpKind::Gemv, last, vec![x], vec![logits]);
        if top1 {
            op(OpKind::Argmax, last, vec![logits], vec![top1_rows]);
        }
    }
    for decl in ops {
        graph.add_op(decl).map_err(error)?;
    }
    Ok(graph)
}

/// MoE scratch allocated for shared lane/verify epochs (`num_experts > 0`).
pub(crate) struct Lfm2MoeLaneScratch {
    pub x_rot: GpuTensor,
    pub router_logits: GpuTensor,
    pub topk_indices: GpuTensor,
    pub topk_weights: GpuTensor,
    pub gate: GpuTensor,
    pub up: GpuTensor,
    pub rot: GpuTensor,
    pub down_expanded: GpuTensor,
    pub expert_token_counts: GpuTensor,
    pub expert_offsets: GpuTensor,
    pub sorted_slot_index: GpuTensor,
    pub expert_tile_ids: GpuTensor,
    pub inverse_perm: GpuTensor,
    pub y_gate_up_grouped: GpuTensor,
    pub y_down_grouped: GpuTensor,
}

impl Lfm2MoeLaneScratch {
    fn new(gpu: &mut Gpu, cfg: &Lfm2MoeConfig, max_rows: usize) -> Result<Self> {
        let hidden = cfg.hidden_size;
        let n_exp = cfg.num_experts;
        let k_top = cfg.num_experts_per_tok;
        let mi = cfg.moe_intermediate_size;
        let total_slots = max_rows
            .checked_mul(k_top)
            .ok_or_else(|| "lfm2 moe lane scratch slot overflow".to_string())?;
        let m_total_max = checked_grouped_m_total_bound(total_slots, n_exp, MOE_GROUPED_BLOCK_M)
            .map_err(|e| format!("lfm2 moe lane scratch bound: {e:?}"))?;

        let mut owned: Vec<GpuTensor> = Vec::with_capacity(15);
        macro_rules! alloc_f32 {
            ($len:expr, $name:expr) => {{
                match gpu.zeros(&[$len], DType::F32) {
                    Ok(t) => owned.push(t),
                    Err(e) => {
                        for prev in owned {
                            let _ = gpu.free_tensor(prev);
                        }
                        return Err(format!("lfm2 moe lane scratch {}: {e:?}", $name));
                    }
                }
            }};
        }
        macro_rules! alloc_raw {
            ($bytes:expr, $name:expr) => {{
                match gpu.zeros(&[$bytes], DType::Raw) {
                    Ok(t) => owned.push(t),
                    Err(e) => {
                        for prev in owned {
                            let _ = gpu.free_tensor(prev);
                        }
                        return Err(format!("lfm2 moe lane scratch {}: {e:?}", $name));
                    }
                }
            }};
        }

        alloc_f32!(max_rows * hidden, "x_rot");
        alloc_f32!(max_rows * n_exp, "router_logits");
        alloc_f32!(total_slots, "topk_indices");
        alloc_f32!(total_slots, "topk_weights");
        alloc_f32!(total_slots * mi, "gate");
        alloc_f32!(total_slots * mi, "up");
        alloc_f32!(total_slots * mi, "rot");
        alloc_f32!(total_slots * hidden, "down_exp");
        alloc_raw!(n_exp * 4, "etc");
        alloc_raw!((n_exp + 1) * 4, "eoff");
        alloc_raw!(m_total_max * 4, "ssi");
        alloc_raw!((m_total_max / MOE_GROUPED_BLOCK_M) * 4, "etid");
        alloc_raw!(total_slots * 4, "iperm");
        alloc_f32!(m_total_max * 2 * mi, "ygu");
        alloc_f32!(m_total_max * hidden, "ydn");

        let mut iter = owned.into_iter();
        let mut next = || iter.next().expect("allocated moe lane scratch");
        Ok(Self {
            x_rot: next(),
            router_logits: next(),
            topk_indices: next(),
            topk_weights: next(),
            gate: next(),
            up: next(),
            rot: next(),
            down_expanded: next(),
            expert_token_counts: next(),
            expert_offsets: next(),
            sorted_slot_index: next(),
            expert_tile_ids: next(),
            inverse_perm: next(),
            y_gate_up_grouped: next(),
            y_down_grouped: next(),
        })
    }

    fn free_gpu(self, gpu: &mut Gpu) {
        for t in [
            self.x_rot,
            self.router_logits,
            self.topk_indices,
            self.topk_weights,
            self.gate,
            self.up,
            self.rot,
            self.down_expanded,
            self.expert_token_counts,
            self.expert_offsets,
            self.sorted_slot_index,
            self.expert_tile_ids,
            self.inverse_perm,
            self.y_gate_up_grouped,
            self.y_down_grouped,
        ] {
            let _ = gpu.free_tensor(t);
        }
    }
}

/// Reusable scratch for shared engine-lane and verify epochs (`1..=max_rows`).
pub(crate) struct Lfm2LaneScratch {
    pub max_rows: usize,
    pub tokens: GpuTensor,
    pub positions: GpuTensor,
    pub row_lanes: GpuTensor,
    pub h: GpuTensor,
    pub tmp: GpuTensor,
    pub ffn_in: GpuTensor,
    pub head_in: GpuTensor,
    pub conv_bcx: GpuTensor,
    pub conv_y: GpuTensor,
    pub conv_b: GpuTensor,
    pub conv_c: GpuTensor,
    pub conv_x: GpuTensor,
    pub conv_bx: GpuTensor,
    pub conv_out: GpuTensor,
    /// Per conv layer: `[max_rows * hidden]` F32 verify tape storing `B * x_in`.
    pub conv_tape: Vec<GpuTensor>,
    pub fa_q: GpuTensor,
    pub fa_k: GpuTensor,
    pub fa_v: GpuTensor,
    pub fa_attn_out: GpuTensor,
    pub dense_gate: GpuTensor,
    pub dense_up: GpuTensor,
    pub dense_act: GpuTensor,
    pub proj_rot: GpuTensor,
    pub lm_rot: GpuTensor,
    pub moe: Option<Lfm2MoeLaneScratch>,
}

impl Lfm2LaneScratch {
    fn new(gpu: &mut Gpu, cfg: &Lfm2MoeConfig, max_rows: usize) -> Result<Self> {
        let hidden = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let inter = cfg.intermediate_size.max(1);
        let rot_w = hidden.max(inter).max(q_dim);
        let n_conv = cfg.num_conv_layers();

        let z = |gpu: &mut Gpu, len: usize, name: &str| -> Result<GpuTensor> {
            gpu.zeros(&[len], DType::F32)
                .map_err(|e| format!("lfm2 lane scratch {name}: {e:?}"))
        };

        let mut owned: Vec<GpuTensor> = Vec::with_capacity(24 + n_conv);
        macro_rules! alloc {
            ($len:expr, $name:expr) => {{
                match z(gpu, $len, $name) {
                    Ok(t) => {
                        owned.push(t);
                        owned.len() - 1
                    }
                    Err(e) => {
                        for t in owned {
                            let _ = gpu.free_tensor(t);
                        }
                        return Err(e);
                    }
                }
            }};
        }

        let i_tokens = alloc!(max_rows, "tokens");
        let i_positions = alloc!(max_rows, "positions");
        let i_row_lanes = alloc!(max_rows, "row_lanes");
        let i_h = alloc!(max_rows * hidden, "h");
        let i_tmp = alloc!(max_rows * hidden, "tmp");
        let i_ffn_in = alloc!(max_rows * hidden, "ffn_in");
        let i_head_in = alloc!(max_rows * hidden, "head_in");
        let i_conv_bcx = alloc!(max_rows * 3 * hidden, "conv_bcx");
        let i_conv_y = alloc!(max_rows * hidden, "conv_y");
        let i_conv_b = alloc!(max_rows * hidden, "conv_b");
        let i_conv_c = alloc!(max_rows * hidden, "conv_c");
        let i_conv_x = alloc!(max_rows * hidden, "conv_x");
        let i_conv_bx = alloc!(max_rows * hidden, "conv_bx");
        let i_conv_out = alloc!(max_rows * hidden, "conv_out");
        let i_fa_q = alloc!(max_rows * q_dim, "fa_q");
        let i_fa_k = alloc!(max_rows * kv_dim, "fa_k");
        let i_fa_v = alloc!(max_rows * kv_dim, "fa_v");
        let i_fa_attn_out = alloc!(max_rows * q_dim, "fa_attn_out");
        let i_dense_gate = alloc!(max_rows * inter, "dense_gate");
        let i_dense_up = alloc!(max_rows * inter, "dense_up");
        let i_dense_act = alloc!(max_rows * inter, "dense_act");
        let i_proj_rot = alloc!(max_rows * rot_w, "proj_rot");
        let i_lm_rot = alloc!(max_rows * hidden, "lm_rot");
        let tape_start = owned.len();
        for ci in 0..n_conv {
            let _ = alloc!(max_rows * hidden, &format!("conv_tape_{ci}"));
        }

        let moe = if cfg.num_experts > 0 {
            match Lfm2MoeLaneScratch::new(gpu, cfg, max_rows) {
                Ok(m) => Some(m),
                Err(e) => {
                    for t in owned {
                        let _ = gpu.free_tensor(t);
                    }
                    return Err(e);
                }
            }
        } else {
            None
        };

        let mut iter = owned.into_iter();
        let mut next = || iter.next().expect("allocated scratch tensor");
        let _ = (
            i_tokens,
            i_positions,
            i_row_lanes,
            i_h,
            i_tmp,
            i_ffn_in,
            i_head_in,
            i_conv_bcx,
            i_conv_y,
            i_conv_b,
            i_conv_c,
            i_conv_x,
            i_conv_bx,
            i_conv_out,
            i_fa_q,
            i_fa_k,
            i_fa_v,
            i_fa_attn_out,
            i_dense_gate,
            i_dense_up,
            i_dense_act,
            i_proj_rot,
            i_lm_rot,
            tape_start,
        );
        let tokens = next();
        let positions = next();
        let row_lanes = next();
        let h = next();
        let tmp = next();
        let ffn_in = next();
        let head_in = next();
        let conv_bcx = next();
        let conv_y = next();
        let conv_b = next();
        let conv_c = next();
        let conv_x = next();
        let conv_bx = next();
        let conv_out = next();
        let fa_q = next();
        let fa_k = next();
        let fa_v = next();
        let fa_attn_out = next();
        let dense_gate = next();
        let dense_up = next();
        let dense_act = next();
        let proj_rot = next();
        let lm_rot = next();
        let conv_tape: Vec<GpuTensor> = iter.collect();
        debug_assert_eq!(conv_tape.len(), n_conv);

        Ok(Self {
            max_rows,
            tokens,
            positions,
            row_lanes,
            h,
            tmp,
            ffn_in,
            head_in,
            conv_bcx,
            conv_y,
            conv_b,
            conv_c,
            conv_x,
            conv_bx,
            conv_out,
            conv_tape,
            fa_q,
            fa_k,
            fa_v,
            fa_attn_out,
            dense_gate,
            dense_up,
            dense_act,
            proj_rot,
            lm_rot,
            moe,
        })
    }

    fn free_gpu(self, gpu: &mut Gpu) {
        if let Some(moe) = self.moe {
            moe.free_gpu(gpu);
        }
        for t in self.conv_tape {
            let _ = gpu.free_tensor(t);
        }
        for t in [
            self.tokens,
            self.positions,
            self.row_lanes,
            self.h,
            self.tmp,
            self.ffn_in,
            self.head_in,
            self.conv_bcx,
            self.conv_y,
            self.conv_b,
            self.conv_c,
            self.conv_x,
            self.conv_bx,
            self.conv_out,
            self.fa_q,
            self.fa_k,
            self.fa_v,
            self.fa_attn_out,
            self.dense_gate,
            self.dense_up,
            self.dense_act,
            self.proj_rot,
            self.lm_rot,
        ] {
            let _ = gpu.free_tensor(t);
        }
    }
}

/// Staged lane state owned by [`Lfm2EngineState`].
pub(crate) struct Lfm2Lanes {
    /// Non-owning views of the store's Q8 KV arena, one per lane.
    kv_lanes: Vec<KvCache>,
    /// Per-lane tap-major conv slabs: `[n_conv * (K - 1) * hidden]` F32 each.
    live_slabs: Vec<GpuTensor>,
    /// Per-lane pre-verify snapshot slabs (same geometry as `live_slabs`).
    snap_slabs: Vec<GpuTensor>,
    /// Per-lane turn-start conv rewind slabs (same geometry as `live_slabs`).
    mark_slabs: Vec<GpuTensor>,
    /// Per-lane turn-start rewind position (`0` when the lane has no mark).
    mark_pos: Vec<usize>,
    /// Resident turn-start conv slab captured in `save_resident_turn_mark`.
    resident_mark_slab: GpuTensor,
    /// Per-lane channel-major shadow conv buffers (`[hidden, K - 1]` per conv
    /// layer) for zero-copy swap with `state.conv_states` during `step_one`
    /// and singleton `swap_window_lane`.
    conv_cm: Vec<Vec<GpuTensor>>,
    /// Bytes per conv layer in each slab: `(K - 1) * hidden * 4`.
    conv_hist_bytes: usize,
    /// Shared scratch for multi-lane and verify epochs.
    scratch: Lfm2LaneScratch,
}

impl Lfm2Lanes {
    fn free_gpu(self, gpu: &mut Gpu) {
        // `kv_lanes` are non-owning views of `LaneStore`'s arena; never free them.
        drop(self.kv_lanes);
        for t in self.live_slabs {
            let _ = gpu.free_tensor(t);
        }
        for t in self.snap_slabs {
            let _ = gpu.free_tensor(t);
        }
        for t in self.mark_slabs {
            let _ = gpu.free_tensor(t);
        }
        let _ = gpu.free_tensor(self.resident_mark_slab);
        for lane_cm in self.conv_cm {
            for t in lane_cm {
                let _ = gpu.free_tensor(t);
            }
        }
        self.scratch.free_gpu(gpu);
    }
}

/// Lazy scratch for batched resident MoE prefill (`spec_advance`).
/// Reuses `Lfm2Lanes::scratch` when engine lanes are staged; allocates its own
/// scratch only on legacy/unslotted loads.
struct Lfm2ResidentPrefill {
    scratch: Option<Lfm2LaneScratch>,
    conv_slab: Option<GpuTensor>,
    conv_hist_bytes: usize,
}

impl Lfm2ResidentPrefill {
    fn free_gpu(self, gpu: &mut Gpu) {
        if let Some(scratch) = self.scratch {
            scratch.free_gpu(gpu);
        }
        if let Some(slab) = self.conv_slab {
            let _ = gpu.free_tensor(slab);
        }
    }
}

/// Shared engine-loop state embedded in [`Lfm2MoeBundle`].
pub struct Lfm2EngineState {
    pub mesh_state: Vec<StateEntry>,
    pub(crate) session: Option<SessionDriver>,
    /// Active prompt tokens stashed during `SpecTarget::session_begin` so
    /// `spec_advance` can capture snapshots at planned boundaries.
    pub(crate) spec_prompt: Vec<u32>,
    /// Reused prefix length of the current resident turn (`0` for a cold turn).
    pub(crate) resident_turn_start: usize,
    lanes: Option<Lfm2Lanes>,
    lane_store: Option<LaneStore>,
    resident_prefill: Option<Lfm2ResidentPrefill>,
    /// Media of the resident turn's prompt: the session keys its image spans
    /// with it ([`MediaIdentity::key_tokens`]).
    pub(crate) prompt_media: MediaIdentity,
    /// Visual rows of the prompt in prefill, released once the prompt is done.
    pending_media: Option<PrefillMedia>,
}

impl Lfm2EngineState {
    pub fn new(cfg: &Lfm2MoeConfig) -> Self {
        Self {
            mesh_state: lfm2_state_manifest(cfg),
            session: None,
            spec_prompt: Vec::new(),
            resident_turn_start: 0,
            lanes: None,
            lane_store: None,
            resident_prefill: None,
            prompt_media: MediaIdentity::empty(),
            pending_media: None,
        }
    }

    pub fn free_gpu(mut self, gpu: &mut Gpu) {
        if let Some(lanes) = self.lanes.take() {
            lanes.free_gpu(gpu);
        }
        if let Some(store) = self.lane_store.take() {
            store.free_gpu(gpu);
        }
        if let Some(prefill) = self.resident_prefill.take() {
            prefill.free_gpu(gpu);
        }
        if let Some(media) = self.pending_media.take() {
            media.free_gpu(gpu);
        }
        if let Some(mut session) = self.session.take() {
            session.clear(gpu);
        }
    }

    /// Drop the resident turn's media and free any visual rows still pending.
    pub(crate) fn forget_media(&mut self, gpu: &mut Gpu) {
        self.prompt_media = MediaIdentity::empty();
        if let Some(media) = self.pending_media.take() {
            media.free_gpu(gpu);
        }
    }
}

/// Group active rows into contiguous `(lane, row0, count)` spans for
/// `causal_conv_depthwise_rows_lanes_f32`. Rejects duplicate non-contiguous
/// appearances of the same lane (each slab may be bound once per launch).
pub(crate) fn build_conv_lane_spans(
    rows: usize,
    active_mask: u64,
    row_slot: Option<&[usize]>,
) -> Result<Vec<(usize, usize, usize)>> {
    if rows == 0 || rows > MAX_LANE_EPOCH_ROWS {
        return Err(format!(
            "lfm2 conv lane spans: row count {rows} outside 1..={MAX_LANE_EPOCH_ROWS}"
        ));
    }
    let mut spans: Vec<(usize, usize, usize)> = Vec::new();
    let mut seen_lanes: Vec<usize> = Vec::new();
    match row_slot {
        None => {
            for r in 0..rows {
                if (active_mask >> r) & 1 != 0 {
                    spans.push((r, r, 1));
                }
            }
        }
        Some(slots) => {
            if slots.len() != rows {
                return Err(format!(
                    "lfm2 conv lane spans: row_slot len {} != rows {rows}",
                    slots.len()
                ));
            }
            for (r, &lane) in slots.iter().enumerate() {
                if (active_mask >> r) & 1 == 0 {
                    continue;
                }
                if let Some(last) = spans.last_mut() {
                    if last.0 == lane && last.1 + last.2 == r {
                        last.2 += 1;
                        continue;
                    }
                }
                if seen_lanes.contains(&lane) {
                    return Err(format!(
                        "lfm2 conv lane spans: lane {lane} appears in non-contiguous rows"
                    ));
                }
                seen_lanes.push(lane);
                spans.push((lane, r, 1));
            }
        }
    }
    if spans.is_empty() {
        return Err("lfm2 conv lane spans: active_mask selects no rows".into());
    }
    Ok(spans)
}

/// Transpose channel-major `[C, K - 1]` conv states into a lane's tap-major
/// `[n_conv, K - 1, C]` slab.
fn transpose_cm_to_slab(
    gpu: &mut Gpu,
    cm: &[GpuTensor],
    slab: &GpuTensor,
    channels: usize,
    km1: usize,
) -> Result<()> {
    let elems = channels * km1;
    for (ci, src) in cm.iter().enumerate() {
        let dst = slab.try_sub_offset(ci * elems, elems)?;
        gpu.transpose_f32(src, &dst, channels, km1)
            .map_err(|e| format!("lfm2 conv transpose cm->slab L{ci}: {e:?}"))?;
    }
    Ok(())
}

/// Transpose a lane's tap-major `[n_conv, K - 1, C]` slab into channel-major
/// `[C, K - 1]` conv states.
fn transpose_slab_to_cm(
    gpu: &mut Gpu,
    slab: &GpuTensor,
    cm: &[GpuTensor],
    channels: usize,
    km1: usize,
) -> Result<()> {
    let elems = channels * km1;
    for (ci, dst) in cm.iter().enumerate() {
        let src = slab.try_sub_offset(ci * elems, elems)?;
        gpu.transpose_f32(&src, dst, km1, channels)
            .map_err(|e| format!("lfm2 conv transpose slab->cm L{ci}: {e:?}"))?;
    }
    Ok(())
}

fn q8_row_bytes(kv: &KvCache) -> usize {
    kv.n_kv_heads * (kv.head_dim / 32) * 34
}

/// Non-owning view of lane `lane`'s rows in `arena` (matches MiniMax's `lane_view`).
fn lane_view(gpu: &mut Gpu, arena: &KvCache, template: &KvCache, lane: usize) -> Result<KvCache> {
    let lane_bytes = template
        .max_seq
        .checked_mul(q8_row_bytes(template))
        .ok_or("lfm2 lane KV byte count overflow")?;
    if !lane_bytes.is_multiple_of(4) {
        return Err(format!(
            "lfm2 lane KV: {lane_bytes} lane bytes are not whole words"
        ));
    }
    let lane_words = lane_bytes / 4;
    let offset = lane
        .checked_mul(lane_words)
        .ok_or("lfm2 lane KV offset overflow")?;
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
    .map_err(|e| format!("lfm2 lane KV view: {e:?}"))?;
    view.k_gpu = views(&arena.k_gpu)?;
    view.v_gpu = views(&arena.v_gpu)?;
    Ok(view)
}

/// Copy `rows` of Q8 KV from `src` to `dst` across all attention layers.
fn copy_kv_rows(gpu: &mut Gpu, dst: &KvCache, src: &KvCache, rows: usize) -> Result<()> {
    if rows == 0 {
        return Ok(());
    }
    let mut regions = Vec::with_capacity(dst.k_gpu.len() * 2);
    for (d, s) in dst
        .k_gpu
        .iter()
        .chain(&dst.v_gpu)
        .zip(src.k_gpu.iter().chain(&src.v_gpu))
    {
        let row_bytes = s.buf.size() / src.physical_cap;
        let bytes = rows * row_bytes;
        if bytes > d.buf.size() || bytes > s.buf.size() {
            return Err("lfm2 KV row copy out of bounds".into());
        }
        regions.push(CopyRegion {
            dst: &d.buf,
            dst_offset: 0,
            src: &s.buf,
            src_offset: 0,
            bytes,
        });
    }
    copy_regions(gpu, &regions).map_err(|e| format!("lfm2 KV copy: {e:?}"))
}

/// One lane epoch on the staged lanes; the resident state keeps its position.
fn run_lane_epoch(
    cfg: &Lfm2MoeConfig,
    weights: &Lfm2MoeWeights,
    state: &mut Lfm2MoeState,
    staged: &mut Lfm2Lanes,
    gpu: &mut Gpu,
    tokens: &[u32],
    rows: &LaneRows<'_>,
    record_tape: bool,
) -> Result<()> {
    let [arena] = rows.slots.arenas.as_slice() else {
        return Err("lfm2 lanes bind one Q8 KV arena".into());
    };
    if rows.slots.lane_capacity != state.max_seq {
        return Err("lfm2 lane capacity differs from the resident KV".into());
    }
    let LaneCapture::Head { output, picks } = rows.capture else {
        return Err("lfm2 lanes capture the head".into());
    };
    let n = tokens.len();
    if picks.len() < n || rows.positions.len() != n {
        return Err("lfm2 lane epoch needs one pick and position per row".into());
    }
    let top1 = picks[..n]
        .contains(&LanePick::Top1)
        .then_some(output.top1)
        .flatten();

    match rows.recipe {
        EpochRecipe::LaneRows => {
            let spans = build_conv_lane_spans(n, rows.active_mask, rows.row_slot)?;
            let mut conv_lanes = Vec::with_capacity(spans.len());
            for &(lane, row0, count) in &spans {
                let slab = staged
                    .live_slabs
                    .get(lane)
                    .ok_or_else(|| format!("lfm2 lane {lane} slab missing"))?;
                conv_lanes.push(RecLane {
                    src: slab,
                    dst: slab,
                    row0,
                    rows: count,
                });
            }
            forward::forward_engine_lane_rows(
                cfg,
                weights,
                &staged.scratch,
                gpu,
                tokens,
                &EngineLaneForward {
                    kv: arena,
                    lane_capacity: rows.slots.lane_capacity,
                    positions: rows.positions,
                    row_lanes: rows.row_slot,
                    active_mask: rows.active_mask,
                    conv_lanes: &conv_lanes,
                    conv_hist_bytes: staged.conv_hist_bytes,
                    record_tape,
                    run_head: true,
                    logits: output.logits,
                    top1,
                },
            )
        }
        EpochRecipe::ExactLaneRows => hipfire_dispatch::pipeline::singleton::run(
            tokens,
            rows.positions,
            rows.row_slot,
            |row, lane, token, position| {
                step_one(
                    cfg, weights, state, staged, gpu, lane, token, position, &output, row,
                    picks[row],
                )
            },
        ),
    }
}

/// Run one exact singleton step on `lane` by transposing its conv slab to
/// channel-major, swapping its KV and conv buffers into `state`, running
/// `decode_device`, and swapping/transposing back.
#[allow(clippy::too_many_arguments)]
fn step_one(
    cfg: &Lfm2MoeConfig,
    weights: &Lfm2MoeWeights,
    state: &mut Lfm2MoeState,
    staged: &mut Lfm2Lanes,
    gpu: &mut Gpu,
    lane: usize,
    token: u32,
    position: usize,
    head: &EpochHead<'_>,
    row: usize,
    pick: LanePick,
) -> Result<()> {
    let km1 = cfg.conv_kernel_size - 1;
    let channels = cfg.hidden_size;
    let n_conv = cfg.num_conv_layers();
    if lane >= staged.kv_lanes.len() {
        return Err(format!("lfm2 lane {lane} is not staged"));
    }
    if n_conv > 0 {
        transpose_slab_to_cm(
            gpu,
            &staged.live_slabs[lane],
            &staged.conv_cm[lane],
            channels,
            km1,
        )?;
    }
    let resident = state.n_tokens;
    let vocab = cfg.vocab_size;
    std::mem::swap(&mut state.kv, &mut staged.kv_lanes[lane]);
    std::mem::swap(&mut state.conv_states, &mut staged.conv_cm[lane]);
    let out = forward::decode_device(cfg, weights, state, gpu, token, position as u32, true)
        .and_then(|()| {
            if pick == LanePick::Top1 {
                let top1 = head.top1.ok_or("lfm2 exact row has no argmax buffer")?;
                gpu.argmax_f32_batched(&state.logits, &top1.try_sub_offset(row, 1)?, vocab, 1)
                    .map_err(|e| format!("lfm2 lane argmax: {e:?}"))
            } else {
                let logits = head.logits.try_sub_offset(row * vocab, vocab)?;
                gpu.memcpy_dtod_auto(&logits.buf, &state.logits.buf, vocab * 4)
                    .map_err(|e| format!("lfm2 lane logits: {e:?}"))
            }
        });
    std::mem::swap(&mut state.conv_states, &mut staged.conv_cm[lane]);
    std::mem::swap(&mut state.kv, &mut staged.kv_lanes[lane]);
    state.n_tokens = resident;
    if out.is_ok() && n_conv > 0 {
        transpose_cm_to_slab(
            gpu,
            &staged.conv_cm[lane],
            &staged.live_slabs[lane],
            channels,
            km1,
        )?;
    }
    out
}

const NO_MESH: &str = "the LFM2 one-owner mesh keeps its session and rollback on the bundle";

struct Lfm2EngineBindings<'a> {
    cfg: &'a Lfm2MoeConfig,
    weights: &'a Lfm2MoeWeights,
    state: &'a mut Lfm2MoeState,
    engine: &'a mut Lfm2EngineState,
    tokens: &'a [u32],
    head: Option<EpochHead<'a>>,
    lanes: Option<LaneRows<'a>>,
    prepared: Option<ForwardEpoch>,
    ran: bool,
}

impl Lfm2EngineBindings<'_> {
    fn require_prepared(&self, epoch: &ForwardEpoch) -> Result<()> {
        if self.prepared != Some(*epoch) {
            return Err("LFM2 mesh epoch has not been prepared".into());
        }
        Ok(())
    }
}

impl MeshStepBindings for Lfm2EngineBindings<'_> {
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
                "invalid LFM2 mesh epoch: {:?} of {rows} rows at {} (state at {at}, capacity {}, lanes {})",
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
            return Err("LFM2 mesh token is outside the vocabulary".into());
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
            return Err("the LFM2 trunk runs once, on owner 0".into());
        }
        self.ran = true;
        if let Some(rows) = &self.lanes {
            let staged = self
                .engine
                .lanes
                .as_mut()
                .ok_or("no LFM2 engine lanes staged")?;
            return run_lane_epoch(
                self.cfg,
                self.weights,
                self.state,
                staged,
                gpu,
                self.tokens,
                rows,
                false,
            );
        }
        match epoch.route {
            MeshRoute::Decode => {
                let token = self.tokens[0];
                forward::decode_device(
                    self.cfg,
                    self.weights,
                    self.state,
                    gpu,
                    token,
                    epoch.start_position as u32,
                    self.head.is_some(),
                )
                .map_err(|e| format!("lfm2 decode forward: {e}"))?;
            }
            MeshRoute::Prefill => {
                let last = self.tokens.len() - 1;
                // A placeholder row takes its projected visual row from the
                // device embeddings in place of the token's embedding lookup.
                let media = self.engine.pending_media.as_ref().and_then(|pm| {
                    let embeds = pm.visual_embeds.as_ref()?;
                    Some((
                        pm.plan
                            .splice_ranges(epoch.start_position, self.tokens.len()),
                        embeds,
                    ))
                });
                for (offset, &token) in self.tokens.iter().enumerate() {
                    let run_head = self.head.is_some() && offset == last;
                    let position = (epoch.start_position + offset) as u32;
                    let visual = media.as_ref().and_then(|(ranges, embeds)| {
                        ranges
                            .iter()
                            .find(|r| (r.dst_row..r.dst_row + r.rows).contains(&offset))
                            .map(|r| (*embeds, r.emb_row + offset - r.dst_row))
                    });
                    match visual {
                        Some((embeds, row)) => forward::prefill_device_row(
                            self.cfg,
                            self.weights,
                            self.state,
                            gpu,
                            embeds,
                            row,
                            position,
                            run_head,
                        ),
                        None => forward::decode_device(
                            self.cfg,
                            self.weights,
                            self.state,
                            gpu,
                            token,
                            position,
                            run_head,
                        ),
                    }
                    .map_err(|e| format!("lfm2 prefill step: {e}"))?;
                }
            }
            MeshRoute::Verify => {
                return Err("LFM2 mesh bindings do not run verify epochs".into());
            }
        }
        if let Some(head) = self.head {
            if let Some(top1) = head.top1 {
                gpu.argmax_f32_batched(&self.state.logits, top1, self.cfg.vocab_size, 1)
                    .map_err(|e| format!("lfm2 mesh head argmax: {e:?}"))?;
            } else {
                gpu.memcpy_dtod_auto(
                    &head.logits.buf,
                    &self.state.logits.buf,
                    self.cfg.vocab_size * 4,
                )
                .map_err(|e| format!("lfm2 mesh head logits: {e:?}"))?;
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
        Err("an LFM2 one-owner mesh has no band boundary".into())
    }

    fn apply_rank_marks(&mut self, owner: usize, epoch: &ForwardEpoch) -> Result<()> {
        self.require_prepared(epoch)?;
        if owner != 0 || !self.ran {
            return Err("LFM2 mesh marks before its trunk ran".into());
        }
        if self.lanes.is_none() && self.state.n_tokens != epoch.start_position + epoch.actual_rows {
            return Err("LFM2 mesh state did not advance by the epoch's rows".into());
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

    fn reset_rank(&mut self, owner: usize, gpu: &mut Gpu, _epoch: &ForwardEpoch) -> Result<()> {
        if owner != 0 {
            return Err("unknown LFM2 mesh rank".into());
        }
        self.prepared = None;
        self.state.reset(gpu)?;
        self.state.kv.compact_offset = 0;
        if let Some(session) = self.engine.session.as_mut() {
            session.forget_live();
        }
        self.engine.forget_media(gpu);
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

impl Lfm2MoeBundle {
    /// Begin a resident turn on `prompt` (session-keyed tokens) that reuses
    /// `reused` rows of the live state or a snapshot.
    fn begin_resident(&mut self, gpu: &mut Gpu, prompt: &[u32], reused: usize) -> Result<()> {
        if prompt.is_empty() || reused >= prompt.len() {
            return Err(format!(
                "lfm2 prefill: reusing {reused} of {} prompt tokens leaves nothing to compute",
                prompt.len()
            ));
        }
        match self.with_session(|session, bundle| {
            session.begin(gpu, bundle, prompt, SessionRoute::Ar, reused, false)
        }) {
            Some(result) => result.map(drop)?,
            None if reused == 0 => {
                self.state.reset(gpu)?;
                self.state.kv.compact_offset = 0;
            }
            None => {
                return Err(format!(
                    "lfm2 session cache is not attached; cannot reuse {reused} tokens"
                ));
            }
        }
        self.save_resident_turn_mark(gpu, reused)
    }

    /// Stage `n` engine lanes on the runtime lane store (`drafter` = n-gram for
    /// speculative window lanes).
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

impl LaneStateFamily for Lfm2MoeBundle {
    fn lane_slots(&self, gpu: &mut Gpu, n: usize) -> Result<LaneSlots> {
        let kv = &self.state.kv;
        if !kv.quant_q8 {
            return Err("lfm2 engine lanes require Q8 KV".into());
        }
        let rows = n
            .checked_mul(self.state.max_seq)
            .ok_or("lfm2 lane KV capacity overflow")?;
        let arena = KvCache::new_gpu_q8(gpu, kv.k_gpu.len(), kv.n_kv_heads, kv.head_dim, rows)
            .map_err(|e| format!("lfm2 lane KV arena: {e:?}"))?;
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
        engine_lane_formats_supported(&self.config, &self.weights)?;
        if !(2..=MAX_LANE_EPOCH_ROWS).contains(&n) {
            return Err(format!(
                "lfm2 engine lanes: lane count {n} outside 2..={MAX_LANE_EPOCH_ROWS}"
            ));
        }
        gpu.ensure_attention_q8_0_kv_independent_lds(self.state.max_seq, self.config.head_dim)
            .map_err(|e| format!("lfm2 engine lanes LDS check: {e:?}"))?;
        let [arena] = slots.arenas.as_slice() else {
            return Err("lfm2 lanes bind one Q8 KV arena".into());
        };
        let kv_lanes = (0..n)
            .map(|lane| lane_view(gpu, arena, &self.state.kv, lane))
            .collect::<Result<Vec<_>>>()?;

        let n_conv = self.config.num_conv_layers();
        let km1 = self.config.conv_kernel_size - 1;
        let hidden = self.config.hidden_size;
        let hist_elems = km1 * hidden;
        let conv_hist_bytes = hist_elems * 4;
        let slab_elems = n_conv.max(1) * hist_elems;

        let mut live_slabs = Vec::with_capacity(n);
        let mut snap_slabs = Vec::with_capacity(n);
        let mut mark_slabs = Vec::with_capacity(n);
        let mut conv_cm: Vec<Vec<GpuTensor>> = Vec::with_capacity(n);
        let mut resident_mark_slab: Option<GpuTensor> = None;

        let alloc_result = (|| -> Result<Lfm2LaneScratch> {
            for lane in 0..n {
                live_slabs.push(
                    gpu.zeros(&[slab_elems], DType::F32)
                        .map_err(|e| format!("lfm2 lane {lane} live conv slab: {e:?}"))?,
                );
                snap_slabs.push(
                    gpu.zeros(&[slab_elems], DType::F32)
                        .map_err(|e| format!("lfm2 lane {lane} snap conv slab: {e:?}"))?,
                );
                mark_slabs.push(
                    gpu.zeros(&[slab_elems], DType::F32)
                        .map_err(|e| format!("lfm2 lane {lane} mark conv slab: {e:?}"))?,
                );
                let mut cm = Vec::with_capacity(n_conv);
                for ci in 0..n_conv {
                    cm.push(
                        gpu.zeros(&[hidden, km1], DType::F32)
                            .map_err(|e| format!("lfm2 lane {lane} conv_cm L{ci}: {e:?}"))?,
                    );
                }
                conv_cm.push(cm);
            }
            resident_mark_slab = Some(
                gpu.zeros(&[slab_elems], DType::F32)
                    .map_err(|e| format!("lfm2 resident mark conv slab: {e:?}"))?,
            );
            Lfm2LaneScratch::new(gpu, &self.config, MAX_LANE_EPOCH_ROWS)
        })();

        let scratch = match alloc_result {
            Ok(s) => s,
            Err(e) => {
                for t in live_slabs {
                    let _ = gpu.free_tensor(t);
                }
                for t in snap_slabs {
                    let _ = gpu.free_tensor(t);
                }
                for t in mark_slabs {
                    let _ = gpu.free_tensor(t);
                }
                if let Some(t) = resident_mark_slab {
                    let _ = gpu.free_tensor(t);
                }
                for lane_cm in conv_cm {
                    for t in lane_cm {
                        let _ = gpu.free_tensor(t);
                    }
                }
                return Err(e);
            }
        };

        self.engine.lanes = Some(Lfm2Lanes {
            kv_lanes,
            live_slabs,
            snap_slabs,
            mark_slabs,
            mark_pos: vec![0; n],
            resident_mark_slab: resident_mark_slab.expect("allocated resident mark slab"),
            conv_cm,
            conv_hist_bytes,
            scratch,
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
        let mark = self.engine.resident_turn_start;
        let staged = self
            .engine
            .lanes
            .as_mut()
            .ok_or("no LFM2 engine lanes staged")?;
        if lane >= staged.kv_lanes.len() {
            return Err(LaneTransferError::Refused(format!(
                "lfm2 lane {lane} is not staged"
            )));
        }
        copy_kv_rows(gpu, &staged.kv_lanes[lane], &self.state.kv, rows)?;
        if self.config.num_conv_layers() > 0 {
            transpose_cm_to_slab(
                gpu,
                &self.state.conv_states,
                &staged.live_slabs[lane],
                self.config.hidden_size,
                self.config.conv_kernel_size - 1,
            )?;
            if mark > 0 {
                gpu.memcpy_dtod_auto(
                    &staged.mark_slabs[lane].buf,
                    &staged.resident_mark_slab.buf,
                    staged.resident_mark_slab.buf.size(),
                )
                .map_err(|e| format!("lfm2 lane {lane} mark conv copy: {e:?}"))?;
            }
        }
        staged.mark_pos[lane] = mark;
        if let Some(session) = self.engine.session.as_mut() {
            session.publish_captures();
            session.forget_live();
        }
        self.state
            .reset(gpu)
            .map_err(LaneTransferError::Transferred)?;
        self.state.kv.compact_offset = 0;
        self.engine.resident_turn_start = 0;
        Ok(())
    }

    fn keeps_records(&self) -> bool {
        true
    }

    fn turn_start(&self) -> usize {
        self.engine.resident_turn_start
    }

    fn transfer_to_resident(
        &mut self,
        gpus: &mut Gpus,
        lane: usize,
        tokens: &[u32],
        drafter: Option<&mut dyn Speculator>,
    ) -> std::result::Result<(), LaneTransferError> {
        let gpu = device(gpus)?;
        let store = self
            .engine
            .lane_store
            .as_ref()
            .ok_or("no LFM2 engine lanes staged")?;
        let lane_pos = store.position(lane);
        let staged = self
            .engine
            .lanes
            .as_ref()
            .ok_or("no LFM2 engine lanes staged")?;
        let mark_pos = staged.mark_pos[lane];
        let (keep, use_mark) = if tokens.len() >= lane_pos {
            (lane_pos, false)
        } else if mark_pos > 0 && tokens.len() == mark_pos && mark_pos <= lane_pos {
            (mark_pos, true)
        } else {
            return Err(LaneTransferError::Refused(format!(
                "lfm2 lane {lane} at {lane_pos} (mark {mark_pos}) cannot rewind to {} tokens",
                tokens.len()
            )));
        };
        copy_kv_rows(gpu, &self.state.kv, &staged.kv_lanes[lane], keep)
            .map_err(LaneTransferError::Transferred)?;
        if self.config.num_conv_layers() > 0 {
            let slab = if use_mark {
                &staged.mark_slabs[lane]
            } else {
                &staged.live_slabs[lane]
            };
            transpose_slab_to_cm(
                gpu,
                slab,
                &self.state.conv_states,
                self.config.hidden_size,
                self.config.conv_kernel_size - 1,
            )
            .map_err(LaneTransferError::Transferred)?;
        }
        self.state.n_tokens = keep;
        self.state.kv.compact_offset = 0;
        // A finished window lane stops with its final emitted seed unrun
        // (`tokens.len() == lane_pos + 1`), whereas a resident turn's terminal
        // flush ran it. Advance that one token here so the restored record
        // continues at the same row a resident turn would.
        let mut adopted = keep;
        if !use_mark && tokens.len() == keep + 1 && keep < self.state.max_seq {
            forward::decode_device(
                &self.config,
                &self.weights,
                &mut self.state,
                gpu,
                tokens[keep],
                keep as u32,
                false,
            )
            .map_err(LaneTransferError::Transferred)?;
            adopted = tokens.len();
        }
        if let Some(session) = self.engine.session.as_mut() {
            let route = drafter
                .and_then(|d| d.session_route())
                .unwrap_or(SessionRoute::Ar);
            session.adopt_live(&tokens[..adopted], route);
        }
        Ok(())
    }

    fn prepare_window_lane(&mut self, gpu: &mut Gpu, lane: usize) -> Result<()> {
        if self.config.num_conv_layers() == 0 {
            return Ok(());
        }
        let staged = self
            .engine
            .lanes
            .as_ref()
            .ok_or("no LFM2 engine lanes staged")?;
        let live = &staged.live_slabs[lane];
        let snap = &staged.snap_slabs[lane];
        copy_regions(
            gpu,
            &[CopyRegion {
                dst: &snap.buf,
                dst_offset: 0,
                src: &live.buf,
                src_offset: 0,
                bytes: live.buf.size(),
            }],
        )
        .map_err(|e| format!("lfm2 singleton window conv snapshot: {e:?}"))?;
        transpose_slab_to_cm(
            gpu,
            live,
            &staged.conv_cm[lane],
            self.config.hidden_size,
            self.config.conv_kernel_size - 1,
        )
    }

    fn trim_singleton_window_lane(
        &mut self,
        gpu: &mut Gpu,
        lane: usize,
        start_pos: usize,
        kept_block: &[u32],
    ) -> Result<()> {
        let n_conv = self.config.num_conv_layers();
        if n_conv > 0 {
            let staged = self
                .engine
                .lanes
                .as_ref()
                .ok_or("no LFM2 engine lanes staged")?;
            transpose_slab_to_cm(
                gpu,
                &staged.snap_slabs[lane],
                &staged.conv_cm[lane],
                self.config.hidden_size,
                self.config.conv_kernel_size - 1,
            )?;
        }
        let resident = self.state.n_tokens;
        let _ = self.swap_window_lane(lane, start_pos);
        let replay = (|| -> Result<()> {
            for (i, &tok) in kept_block.iter().enumerate() {
                forward::decode_device(
                    &self.config,
                    &self.weights,
                    &mut self.state,
                    gpu,
                    tok,
                    (start_pos + i) as u32,
                    false,
                )?;
            }
            Ok(())
        })();
        let _ = self.swap_window_lane(lane, resident);
        replay?;
        self.finish_window_lane(gpu, lane)
    }

    fn finish_window_lane(&mut self, gpu: &mut Gpu, lane: usize) -> Result<()> {
        if self.config.num_conv_layers() == 0 {
            return Ok(());
        }
        let staged = self
            .engine
            .lanes
            .as_ref()
            .ok_or("no LFM2 engine lanes staged")?;
        transpose_cm_to_slab(
            gpu,
            &staged.conv_cm[lane],
            &staged.live_slabs[lane],
            self.config.hidden_size,
            self.config.conv_kernel_size - 1,
        )
    }

    fn swap_window_lane(&mut self, lane: usize, position: usize) -> &mut dyn SpecTarget {
        let staged = self.engine.lanes.as_mut().expect("staged window lanes");
        std::mem::swap(&mut self.state.kv, &mut staged.kv_lanes[lane]);
        std::mem::swap(&mut self.state.conv_states, &mut staged.conv_cm[lane]);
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
            .ok_or("no LFM2 engine lanes staged")?;
        // Snapshot every active lane's conv slab BEFORE the verify forward so
        // `commit_verify_lanes` can rebuild partial accepts in one launch.
        if self.config.num_conv_layers() > 0 {
            let spans = build_conv_lane_spans(tokens.len(), rows.active_mask, rows.row_slot)?;
            let mut copies = Vec::with_capacity(spans.len());
            for &(lane, _, _) in &spans {
                let src = &staged.live_slabs[lane];
                let dst = &staged.snap_slabs[lane];
                copies.push(CopyRegion {
                    dst: &dst.buf,
                    dst_offset: 0,
                    src: &src.buf,
                    src_offset: 0,
                    bytes: src.buf.size(),
                });
            }
            copy_regions(gpu, &copies).map_err(|e| format!("lfm2 verify conv snapshot: {e:?}"))?;
        }
        run_lane_epoch(
            &self.config,
            &self.weights,
            &mut self.state,
            staged,
            gpu,
            tokens,
            rows,
            true,
        )
    }

    fn commit_verify_lanes(
        &mut self,
        gpu: &mut Gpu,
        kept: &[(usize, usize, usize, usize)],
    ) -> Result<()> {
        let n_conv = self.config.num_conv_layers();
        if n_conv == 0 {
            return Ok(());
        }
        let staged = self
            .engine
            .lanes
            .as_ref()
            .ok_or("no LFM2 engine lanes staged")?;
        let mut restore_zero = Vec::new();
        let mut rollback_lanes = Vec::new();
        for &(lane, row0, block_len, keep) in kept {
            if keep >= block_len {
                continue;
            }
            if keep == 0 {
                let src = &staged.snap_slabs[lane];
                let dst = &staged.live_slabs[lane];
                restore_zero.push(CopyRegion {
                    dst: &dst.buf,
                    dst_offset: 0,
                    src: &src.buf,
                    src_offset: 0,
                    bytes: src.buf.size(),
                });
            } else {
                rollback_lanes.push(RecLane {
                    src: &staged.snap_slabs[lane],
                    dst: &staged.live_slabs[lane],
                    row0,
                    rows: keep,
                });
            }
        }
        if !restore_zero.is_empty() {
            copy_regions(gpu, &restore_zero)
                .map_err(|e| format!("lfm2 verify conv zero-keep restore: {e:?}"))?;
        }
        if !rollback_lanes.is_empty() {
            let entries: Vec<CausalConvLanesEntry<'_>> = (0..n_conv)
                .map(|ci| CausalConvLanesEntry {
                    input: &staged.scratch.conv_tape[ci],
                    output: None,
                    hist: ci * staged.conv_hist_bytes,
                })
                .collect();
            execute_causal_conv_rollback_lanes(
                gpu,
                &entries,
                &rollback_lanes,
                self.config.hidden_size,
                self.config.conv_kernel_size,
            )
            .map_err(|e| format!("lfm2 verify conv rollback: {e}"))?;
        }
        Ok(())
    }

    fn joint_prompt_rows(&self) -> usize {
        self.state.max_seq.saturating_sub(1)
    }

    fn prefers_lane_prefill(&self) -> bool {
        true
    }

    fn prefill_joint_lanes(
        &mut self,
        gpu: &mut Gpu,
        slots: &LaneSlots,
        lanes: &[(usize, &[u32])],
        top1: bool,
    ) -> std::result::Result<Vec<DecodeOut>, LaneTransferError> {
        let [arena] = slots.arenas.as_slice() else {
            return Err(LaneTransferError::Refused(
                "lfm2 joint prefill expects one Q8 KV arena".into(),
            ));
        };
        let staged = self
            .engine
            .lanes
            .as_ref()
            .ok_or_else(|| LaneTransferError::Refused("no LFM2 engine lanes staged".into()))?;
        let n_lanes = lanes.len();
        if n_lanes == 0 {
            return Err(LaneTransferError::Refused("empty joint prefill".into()));
        }
        // Validate every slot and token id before mutating GPU state.
        for &(slot, prompt) in lanes {
            if slot >= staged.live_slabs.len() {
                return Err(LaneTransferError::Refused(format!(
                    "lfm2 joint prefill slot {slot} out of range {}",
                    staged.live_slabs.len()
                )));
            }
            if prompt.is_empty() || prompt.len() > slots.lane_capacity {
                return Err(LaneTransferError::Refused(format!(
                    "lfm2 joint prefill prompt length {} outside 1..={}",
                    prompt.len(),
                    slots.lane_capacity
                )));
            }
            if prompt.iter().any(|&t| t as usize >= self.config.vocab_size) {
                return Err(LaneTransferError::Refused(
                    "lfm2 joint prefill token outside vocabulary".into(),
                ));
            }
        }
        // Zero each lane's tap-major conv slab and clear any prior rewind mark for a cold start.
        let staged = self
            .engine
            .lanes
            .as_mut()
            .ok_or_else(|| LaneTransferError::Refused("no LFM2 engine lanes staged".into()))?;
        for &(slot, _) in lanes {
            staged.mark_pos[slot] = 0;
        }
        let staged = self
            .engine
            .lanes
            .as_ref()
            .ok_or_else(|| LaneTransferError::Refused("no LFM2 engine lanes staged".into()))?;
        if self.config.num_conv_layers() > 0 {
            for &(slot, _) in lanes {
                let slab = &staged.live_slabs[slot];
                gpu.hip.memset(&slab.buf, 0, slab.buf.size()).map_err(|e| {
                    LaneTransferError::Transferred(format!(
                        "lfm2 joint prefill zero conv lane {slot}: {e:?}"
                    ))
                })?;
            }
        }

        let mut cursors = vec![0usize; n_lanes];
        let mut outs: Vec<Option<DecodeOut>> = (0..n_lanes).map(|_| None).collect();
        let mut tokens: Vec<u32> = Vec::with_capacity(MAX_LANE_EPOCH_ROWS);
        let mut positions: Vec<usize> = Vec::with_capacity(MAX_LANE_EPOCH_ROWS);
        let mut row_lanes: Vec<usize> = Vec::with_capacity(MAX_LANE_EPOCH_ROWS);
        let mut finished: Vec<(usize, usize)> = Vec::with_capacity(n_lanes);

        loop {
            let active_count = lanes
                .iter()
                .enumerate()
                .filter(|&(i, &(_, p))| cursors[i] < p.len())
                .count();
            if active_count == 0 {
                break;
            }
            let per_lane = (MAX_LANE_EPOCH_ROWS / active_count).max(1);
            tokens.clear();
            positions.clear();
            row_lanes.clear();
            finished.clear();

            for (i, &(slot, prompt)) in lanes.iter().enumerate() {
                let rem = prompt.len().saturating_sub(cursors[i]);
                if rem == 0 {
                    continue;
                }
                let budget_left = MAX_LANE_EPOCH_ROWS.saturating_sub(tokens.len());
                if budget_left == 0 {
                    break;
                }
                let take = rem.min(per_lane).min(budget_left);
                let start = cursors[i];
                for offset in 0..take {
                    tokens.push(prompt[start + offset]);
                    positions.push(start + offset);
                    row_lanes.push(slot);
                }
                cursors[i] += take;
                if cursors[i] == prompt.len() {
                    finished.push((i, tokens.len() - 1));
                }
            }

            let n_rows = tokens.len();
            let active_mask = if n_rows == 64 {
                u64::MAX
            } else {
                (1u64 << n_rows) - 1
            };
            let spans = build_conv_lane_spans(n_rows, active_mask, Some(&row_lanes))
                .map_err(LaneTransferError::Transferred)?;
            let conv_lanes: Vec<RecLane<'_>> = spans
                .iter()
                .map(|&(slot, row0, count)| {
                    let slab = &staged.live_slabs[slot];
                    RecLane {
                        src: slab,
                        dst: slab,
                        row0,
                        rows: count,
                    }
                })
                .collect();

            forward::forward_engine_lane_rows(
                &self.config,
                &self.weights,
                &staged.scratch,
                gpu,
                &tokens,
                &EngineLaneForward {
                    kv: arena,
                    lane_capacity: slots.lane_capacity,
                    positions: &positions,
                    row_lanes: Some(&row_lanes),
                    active_mask,
                    conv_lanes: &conv_lanes,
                    conv_hist_bytes: staged.conv_hist_bytes,
                    record_tape: false,
                    run_head: false,
                    logits: &self.state.logits,
                    top1: None,
                },
            )
            .map_err(LaneTransferError::Transferred)?;

            for &(lane_idx, row_idx) in &finished {
                forward::forward_engine_lane_row_head(
                    &self.config,
                    &self.weights,
                    &staged.scratch,
                    &self.state,
                    gpu,
                    row_idx,
                )
                .map_err(LaneTransferError::Transferred)?;
                let out = if top1 {
                    let tok = gpu
                        .argmax_f32(&self.state.logits, self.config.vocab_size)
                        .map_err(|e| {
                            LaneTransferError::Transferred(format!(
                                "lfm2 joint prefill argmax: {e:?}"
                            ))
                        })?;
                    DecodeOut::Top1(tok)
                } else {
                    let logits = gpu.download_f32(&self.state.logits).map_err(|e| {
                        LaneTransferError::Transferred(format!(
                            "lfm2 joint prefill logits dtoh: {e:?}"
                        ))
                    })?;
                    DecodeOut::Logits(logits)
                };
                outs[lane_idx] = Some(out);
            }
        }

        outs.into_iter()
            .map(|o| {
                o.ok_or_else(|| {
                    LaneTransferError::Transferred("lfm2 joint prefill missed lane output".into())
                })
            })
            .collect()
    }
}

impl Lfm2MoeBundle {
    /// Batched resident prefill for MoE `spec_advance` (`tokens.len() > 1`),
    /// chunked at [`MAX_LANE_EPOCH_ROWS`] and split at session snapshot
    /// boundaries. Runs the same [`forward::forward_engine_lane_rows`] path as
    /// `prefill_joint_lanes` so `k=1` and `k>1` prefill share identical MoE
    /// Path 2 numerics and throughput.
    pub(crate) fn prefill_resident_moe(
        &mut self,
        gpu: &mut Gpu,
        tokens: &[u32],
        start_pos: usize,
        reset: bool,
        abort: &dyn Fn() -> bool,
    ) -> Result<Option<Vec<f32>>> {
        if self.state.retained_state_poisoned {
            return Err("lfm2moe: resident state is poisoned".into());
        }
        if tokens.iter().any(|&t| t as usize >= self.config.vocab_size) {
            return Err("lfm2moe: spec_advance token outside vocabulary".into());
        }
        let n_conv = self.config.num_conv_layers();
        let km1 = self.config.conv_kernel_size.saturating_sub(1);
        let hidden = self.config.hidden_size;
        let conv_hist_bytes = km1 * hidden * std::mem::size_of::<f32>();

        // Ensure scratch (reusing staged lane scratch when available) and a
        // 1-lane tap-major conv slab.
        if self.engine.resident_prefill.is_none() {
            let conv_slab = if n_conv > 0 {
                let elems = n_conv * km1 * hidden;
                Some(
                    gpu.zeros(&[elems], DType::F32)
                        .map_err(|e| format!("lfm2moe resident prefill conv slab: {e:?}"))?,
                )
            } else {
                None
            };
            self.engine.resident_prefill = Some(Lfm2ResidentPrefill {
                scratch: None,
                conv_slab,
                conv_hist_bytes,
            });
        }
        if self.engine.lanes.is_none() {
            let rp = self
                .engine
                .resident_prefill
                .as_mut()
                .expect("resident_prefill initialized");
            if rp.scratch.is_none() {
                rp.scratch = Some(Lfm2LaneScratch::new(
                    gpu,
                    &self.config,
                    MAX_LANE_EPOCH_ROWS,
                )?);
            }
        }

        // Seed the tap-major conv slab once from resident channel-major state.
        if n_conv > 0 {
            let slab = self
                .engine
                .resident_prefill
                .as_ref()
                .and_then(|rp| rp.conv_slab.as_ref())
                .ok_or("lfm2moe resident prefill missing conv slab")?;
            if reset {
                gpu.hip
                    .memset(&slab.buf, 0, slab.buf.size())
                    .map_err(|e| format!("lfm2moe resident prefill zero conv: {e:?}"))?;
            } else {
                transpose_cm_to_slab(gpu, &self.state.conv_states, slab, hidden, km1)?;
            }
        }

        let mut offset = 0usize;
        let mut last_logits: Option<Vec<f32>> = None;
        let mut positions = Vec::with_capacity(MAX_LANE_EPOCH_ROWS);
        let mut row_lanes = Vec::with_capacity(MAX_LANE_EPOCH_ROWS);

        while offset < tokens.len() {
            if abort() {
                let _ = self.state.reset(gpu);
                self.state.kv.compact_offset = 0;
                if let Some(session) = self.engine.session.as_mut() {
                    session.commit();
                    session.forget_live();
                }
                self.engine.spec_prompt.clear();
                self.engine.resident_turn_start = 0;
                return Ok(None);
            }
            let chunk_start = start_pos + offset;
            let mut chunk_len = (tokens.len() - offset).min(MAX_LANE_EPOCH_ROWS);
            if let Some(boundary) = self.session().and_then(SessionDriver::next_boundary) {
                if boundary > chunk_start && boundary < chunk_start + chunk_len {
                    chunk_len = boundary - chunk_start;
                }
            }
            positions.clear();
            row_lanes.clear();
            for i in 0..chunk_len {
                positions.push(chunk_start + i);
                row_lanes.push(0);
            }
            let active_mask = if chunk_len == 64 {
                u64::MAX
            } else {
                (1u64 << chunk_len) - 1
            };
            let is_last = offset + chunk_len == tokens.len();

            {
                let rp = self
                    .engine
                    .resident_prefill
                    .as_ref()
                    .expect("resident_prefill initialized");
                let scratch = if let Some(staged) = self.engine.lanes.as_ref() {
                    &staged.scratch
                } else {
                    rp.scratch
                        .as_ref()
                        .expect("resident_prefill scratch initialized")
                };
                let conv_lanes: Vec<RecLane<'_>> = if let Some(slab) = rp.conv_slab.as_ref() {
                    vec![RecLane {
                        src: slab,
                        dst: slab,
                        row0: 0,
                        rows: chunk_len,
                    }]
                } else {
                    Vec::new()
                };
                forward::forward_engine_lane_rows(
                    &self.config,
                    &self.weights,
                    scratch,
                    gpu,
                    &tokens[offset..offset + chunk_len],
                    &EngineLaneForward {
                        kv: &self.state.kv,
                        lane_capacity: self.state.kv.physical_cap,
                        positions: &positions,
                        row_lanes: Some(&row_lanes),
                        active_mask,
                        conv_lanes: &conv_lanes,
                        conv_hist_bytes: rp.conv_hist_bytes,
                        record_tape: false,
                        run_head: false,
                        logits: &self.state.logits,
                        top1: None,
                    },
                )?;
                if is_last {
                    forward::forward_engine_lane_row_head(
                        &self.config,
                        &self.weights,
                        scratch,
                        &self.state,
                        gpu,
                        chunk_len - 1,
                    )?;
                }
            }

            offset += chunk_len;
            let end = start_pos + offset;
            self.state.n_tokens = end;

            let hit_boundary = self.session().and_then(SessionDriver::next_boundary) == Some(end)
                && self.engine.spec_prompt.len() >= end;
            if n_conv > 0 && (hit_boundary || is_last) {
                let slab = self
                    .engine
                    .resident_prefill
                    .as_ref()
                    .and_then(|rp| rp.conv_slab.as_ref())
                    .ok_or("lfm2moe resident prefill missing conv slab")?;
                transpose_slab_to_cm(gpu, slab, &self.state.conv_states, hidden, km1)?;
            }
            if hit_boundary {
                let prefix = self.engine.spec_prompt[..end].to_vec();
                if let Some(res) =
                    self.with_session(|session, bundle| session.at_boundary(gpu, bundle, &prefix))
                {
                    res?;
                }
            }
            if is_last {
                last_logits = Some(
                    gpu.download_f32(&self.state.logits)
                        .map_err(|e| format!("lfm2moe resident prefill logits dtoh: {e:?}"))?,
                );
            }
        }

        Ok(last_logits)
    }

    /// Save the resident turn-start position and conv state so a lane that later
    /// parks this turn can rewind to `reused` on client cancel.
    pub(crate) fn save_resident_turn_mark(&mut self, gpu: &mut Gpu, reused: usize) -> Result<()> {
        self.engine.resident_turn_start = reused;
        if reused > 0 && self.config.num_conv_layers() > 0 {
            if let Some(staged) = self.engine.lanes.as_ref() {
                transpose_cm_to_slab(
                    gpu,
                    &self.state.conv_states,
                    &staged.resident_mark_slab,
                    self.config.hidden_size,
                    self.config.conv_kernel_size - 1,
                )?;
            }
        }
        Ok(())
    }
}

impl MeshFamily for Lfm2MoeBundle {
    fn step_graph(&self, head: bool, top1: bool) -> Result<StepGraph> {
        lfm2_step_graph(&self.config, head, top1)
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
                "an LFM2 load runs on a one-owner mesh, not {n} devices"
            )),
        }
    }

    fn position(&self) -> usize {
        self.state.n_tokens
    }

    fn begin_prompt(&mut self, gpus: &mut Gpus, prompt: &[u32], reused: usize) -> Result<()> {
        self.begin_multimodal_prompt(gpus, prompt, reused, None)
    }

    fn begin_multimodal_prompt(
        &mut self,
        gpus: &mut Gpus,
        prompt: &[u32],
        reused: usize,
        media: Option<PrefillMedia>,
    ) -> Result<()> {
        let gpu = device(gpus)?;
        self.engine.forget_media(gpu);
        let identity = media
            .as_ref()
            .map_or_else(MediaIdentity::empty, |m| m.identity.clone());
        match self.begin_resident(gpu, &identity.key_tokens(prompt), reused) {
            Ok(()) => {
                self.engine.prompt_media = identity;
                self.engine.pending_media = media;
                Ok(())
            }
            Err(error) => {
                if let Some(media) = media {
                    media.free_gpu(gpu);
                }
                Err(error)
            }
        }
    }

    fn next_prompt_rows(
        &mut self,
        _gpus: &mut Gpus,
        prompt: &[u32],
        limit: usize,
    ) -> Result<usize> {
        let position = self.state.n_tokens;
        let stop = self
            .session()
            .and_then(SessionDriver::next_boundary)
            .unwrap_or(prompt.len())
            .min(prompt.len());
        Ok(LFM2_PREFILL_CHUNK
            .min(limit)
            .min(stop.saturating_sub(position)))
    }

    fn prompt_rows_done(&mut self, gpus: &mut Gpus, prompt: &[u32], end: usize) -> Result<()> {
        let gpu = device(gpus)?;
        if end >= prompt.len() {
            if let Some(media) = self.engine.pending_media.take() {
                media.free_gpu(gpu);
            }
        }
        if self.session().and_then(SessionDriver::next_boundary) != Some(end) {
            return Ok(());
        }
        let keyed = self.engine.prompt_media.key_tokens(&prompt[..end]);
        self.with_session(|session, bundle| session.at_boundary(gpu, bundle, &keyed))
            .unwrap_or(Ok(()))
    }

    fn prompt_epoch_drains(&self, end: usize) -> bool {
        self.session().and_then(SessionDriver::next_boundary) == Some(end)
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
            return Err("an LFM2 decode epoch takes its token from the host".into());
        }
        run(&mut Lfm2EngineBindings {
            cfg: &self.config,
            weights: &self.weights,
            state: &mut self.state,
            engine: &mut self.engine,
            tokens: input.tokens,
            head: input.head,
            lanes: input.lanes,
            prepared: None,
            ran: false,
        })
    }

    fn mesh_lanes(&mut self) -> Option<&mut dyn MeshLanes> {
        self.engine
            .lane_store
            .is_some()
            .then_some(self as &mut dyn MeshLanes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_cfg(num_experts: usize) -> Lfm2MoeConfig {
        Lfm2MoeConfig {
            hidden_size: 1024,
            num_hidden_layers: 4,
            num_attention_heads: 16,
            num_key_value_heads: 8,
            head_dim: 64,
            vocab_size: 65536,
            max_position_embeddings: 8192,
            rms_norm_eps: 1e-5,
            rope_theta: 1_000_000.0,
            conv_kernel_size: 3,
            layer_types: vec![
                MixerKind::Conv,
                MixerKind::Conv,
                MixerKind::Attention,
                MixerKind::Conv,
            ],
            intermediate_size: 4096,
            moe_intermediate_size: 1024,
            num_dense_layers: 1,
            num_experts,
            num_experts_per_tok: if num_experts > 0 { 4 } else { 0 },
            routed_scaling_factor: 1.0,
            norm_topk_prob: true,
            use_expert_bias: true,
            tie_word_embeddings: true,
            reap_keep: None,
        }
    }

    #[test]
    fn step_graph_matches_hybrid_manifest_dense_and_moe() {
        for n_exp in [0, 32] {
            let cfg = test_cfg(n_exp);
            let manifest = lfm2_state_manifest(&cfg);
            assert_eq!(manifest.len(), 4);
            assert_eq!(manifest[0].kind, StateKind::Conv);
            assert_eq!(manifest[2].kind, StateKind::Kv { quant: "q8".into() });

            let g = lfm2_step_graph(&cfg, true, true).expect("step graph");
            assert_eq!(g.ops()[0].kind, OpKind::Embed);
            assert_eq!(g.ops().last().unwrap().kind, OpKind::Argmax);
            let ffn_l1 = g.ops()[4].kind;
            assert_eq!(
                ffn_l1,
                if n_exp > 0 {
                    OpKind::Moe
                } else {
                    OpKind::GatedMlp
                }
            );
            assert!(lfm2_step_graph(&cfg, false, true).is_err());
        }
    }

    #[test]
    fn build_conv_lane_spans_handles_sparse_and_contiguous_verify() {
        // Sparse AR tile: lanes 0 and 2 live, lane 1 inactive.
        let sparse = build_conv_lane_spans(3, 0b101, None).unwrap();
        assert_eq!(sparse, vec![(0, 0, 1), (2, 2, 1)]);

        // Contiguous verify blocks: lane 3 gets rows 0..3, lane 1 gets rows 3..5.
        let verify = build_conv_lane_spans(5, 0b11111, Some(&[3, 3, 3, 1, 1])).unwrap();
        assert_eq!(verify, vec![(3, 0, 3), (1, 3, 2)]);

        // Compact plans mask row indices, then map active rows to physical
        // lanes. Slot zero is inactive in both sparse orders.
        let compact_forward = build_conv_lane_spans(3, 0b101, Some(&[3, 0, 2])).unwrap();
        assert_eq!(compact_forward, vec![(3, 0, 1), (2, 2, 1)]);
        let compact_reverse = build_conv_lane_spans(3, 0b101, Some(&[2, 0, 3])).unwrap();
        assert_eq!(compact_reverse, vec![(2, 0, 1), (3, 2, 1)]);

        // Non-contiguous lane must be rejected.
        assert!(build_conv_lane_spans(3, 0b111, Some(&[0, 1, 0])).is_err());
        // Empty mask rejected.
        assert!(build_conv_lane_spans(2, 0, None).is_err());
    }

    /// Hardware oracle (run under halo GPU lock): verifies slot-local short-conv
    /// multi-row scan (`Step::GatedShortConvLanes`), `[C, K-1] <-> [K-1, C]`
    /// transpose round-trip, and multi-layer partial-accept rollback
    /// (`execute_causal_conv_rollback_lanes`) across 4 lanes with mixed `keep`
    /// counts (`1, 2, 3, 4`) against independent single-lane `conv1d_gated_decode_f32`.
    #[test]
    #[ignore = "requires halo GPU under halo-gpu-run"]
    fn gpu_slot_local_conv_scan_and_rollback_oracle() {
        use hipfire_dispatch::context::DispatchCtx;
        use hipfire_dispatch::pipeline::{execute_steps, GatedShortConvLanesOp, Step};

        let mut gpu = Gpu::init_with_device(0).expect("open GPU 0");
        let channels = 1024usize;
        let ksize = 3usize;
        let km1 = ksize - 1;
        let n_conv = 4usize;
        let n_lanes = 4usize;
        let block_lens = [4usize, 4, 4, 4];
        let keeps = [1usize, 2, 3, 4];
        let total_rows: usize = block_lens.iter().sum();
        let hist_elems = km1 * channels;
        let hist_bytes = hist_elems * 4;
        let slab_elems = n_conv * hist_elems;

        // Deterministic synthetic weights, initial states, and BCx inputs.
        let val = |i: usize| -> f32 {
            (((i.wrapping_mul(1103515245).wrapping_add(12345)) >> 16) % 251) as f32 * 0.01 - 1.25
        };
        let mut weights = Vec::with_capacity(n_conv);
        for l in 0..n_conv {
            let w: Vec<f32> = (0..channels * ksize)
                .map(|i| val(l * 100_003 + i))
                .collect();
            weights.push(gpu.upload_f32(&w, &[channels, ksize]).unwrap());
        }

        // Initial channel-major conv states per (lane, layer): transposed into lane slabs.
        let mut ref_cm: Vec<Vec<GpuTensor>> = Vec::new();
        let mut ref_keep_cm: Vec<Vec<GpuTensor>> = Vec::new();
        let mut live_slabs = Vec::new();
        let mut snap_slabs = Vec::new();
        for lane in 0..n_lanes {
            let mut cm_full = Vec::new();
            let mut cm_keep = Vec::new();
            for l in 0..n_conv {
                let init: Vec<f32> = (0..hist_elems)
                    .map(|i| val(lane * 1_000_003 + l * 7919 + i))
                    .collect();
                cm_full.push(gpu.upload_f32(&init, &[channels, km1]).unwrap());
                cm_keep.push(gpu.upload_f32(&init, &[channels, km1]).unwrap());
            }
            let live = gpu.zeros(&[slab_elems], DType::F32).unwrap();
            let snap = gpu.zeros(&[slab_elems], DType::F32).unwrap();
            transpose_cm_to_slab(&mut gpu, &cm_full, &live, channels, km1).unwrap();
            copy_regions(
                &mut gpu,
                &[CopyRegion {
                    dst: &snap.buf,
                    dst_offset: 0,
                    src: &live.buf,
                    src_offset: 0,
                    bytes: live.buf.size(),
                }],
            )
            .unwrap();
            ref_cm.push(cm_full);
            ref_keep_cm.push(cm_keep);
            live_slabs.push(live);
            snap_slabs.push(snap);
        }

        // Scratch & tapes.
        let b_buf = gpu.zeros(&[total_rows * channels], DType::F32).unwrap();
        let c_buf = gpu.zeros(&[total_rows * channels], DType::F32).unwrap();
        let x_buf = gpu.zeros(&[total_rows * channels], DType::F32).unwrap();
        let conv_out = gpu.zeros(&[total_rows * channels], DType::F32).unwrap();
        let y_lanes = gpu.zeros(&[total_rows * channels], DType::F32).unwrap();
        let y_ref = gpu.zeros(&[channels], DType::F32).unwrap();
        let mut conv_tape = Vec::new();
        let mut bcx_layers = Vec::new();
        for l in 0..n_conv {
            conv_tape.push(gpu.zeros(&[total_rows * channels], DType::F32).unwrap());
            let bcx: Vec<f32> = (0..total_rows * 3 * channels)
                .map(|i| val(5_000_003 + l * 31_337 + i))
                .collect();
            bcx_layers.push(gpu.upload_f32(&bcx, &[total_rows, 3 * channels]).unwrap());
        }

        let ctx = DispatchCtx::new(&gpu);
        let mut row0 = 0usize;
        let mut rec_lanes = Vec::new();
        for lane in 0..n_lanes {
            rec_lanes.push(RecLane {
                src: &live_slabs[lane],
                dst: &live_slabs[lane],
                row0,
                rows: block_lens[lane],
            });
            row0 += block_lens[lane];
        }

        // 1. Run multi-row lane scan on all 4 layers and compare outputs vs single-row reference.
        let mut max_out_diff = 0.0f32;
        for l in 0..n_conv {
            execute_steps(
                &mut gpu,
                &ctx,
                &[Step::GatedShortConvLanes(GatedShortConvLanesOp {
                    bcx: &bcx_layers[l],
                    weight: &weights[l],
                    output: &y_lanes,
                    b_buf: &b_buf,
                    c_buf: &c_buf,
                    x_buf: &x_buf,
                    bx_buf: &conv_tape[l],
                    conv_out: &conv_out,
                    lanes: &rec_lanes,
                    hist_offset: l * hist_bytes,
                    rows: total_rows,
                    channels,
                    kernel_size: ksize,
                })],
            )
            .unwrap();
            let got_all = gpu.download_f32(&y_lanes).unwrap();

            let mut r = 0usize;
            for lane in 0..n_lanes {
                for step in 0..block_lens[lane] {
                    let row_bcx = bcx_layers[l]
                        .try_sub_offset(r * 3 * channels, 3 * channels)
                        .unwrap();
                    gpu.conv1d_gated_decode_f32(
                        &row_bcx,
                        &ref_cm[lane][l],
                        &weights[l],
                        &y_ref,
                        1,
                        channels,
                        ksize,
                    )
                    .unwrap();
                    if step < keeps[lane] {
                        gpu.conv1d_gated_decode_f32(
                            &row_bcx,
                            &ref_keep_cm[lane][l],
                            &weights[l],
                            &y_ref,
                            1,
                            channels,
                            ksize,
                        )
                        .unwrap();
                    }
                    let exp = gpu.download_f32(&y_ref).unwrap();
                    let got = &got_all[r * channels..(r + 1) * channels];
                    for (a, b) in got.iter().zip(exp.iter()) {
                        let d = (a - b).abs();
                        if d > max_out_diff {
                            max_out_diff = d;
                        }
                    }
                    r += 1;
                }
            }
        }
        // Single-row kernel may fuse FMA while lane kernel uses __fadd_rn(__fmul_rn); allow 1e-5.
        assert!(
            max_out_diff < 1e-5,
            "slot-local conv scan output mismatch: max_diff={max_out_diff}"
        );

        // 2. Roll back lanes with keep < block_len (lanes 0, 1, 2) in ONE launch; lane 3 keeps full state.
        let mut rollback_lanes = Vec::new();
        let mut r0 = 0usize;
        for lane in 0..n_lanes {
            if keeps[lane] < block_lens[lane] {
                rollback_lanes.push(RecLane {
                    src: &snap_slabs[lane],
                    dst: &live_slabs[lane],
                    row0: r0,
                    rows: keeps[lane],
                });
            }
            r0 += block_lens[lane];
        }
        let entries: Vec<CausalConvLanesEntry<'_>> = (0..n_conv)
            .map(|ci| CausalConvLanesEntry {
                input: &conv_tape[ci],
                output: None,
                hist: ci * hist_bytes,
            })
            .collect();
        execute_causal_conv_rollback_lanes(&mut gpu, &entries, &rollback_lanes, channels, ksize)
            .unwrap();

        // 3. Transpose every rolled-back lane slab back to [C, K-1] and assert BIT-EXACT conv state!
        let tmp_cm: Vec<GpuTensor> = (0..n_conv)
            .map(|_| gpu.zeros(&[channels, km1], DType::F32).unwrap())
            .collect();
        for lane in 0..n_lanes {
            transpose_slab_to_cm(&mut gpu, &live_slabs[lane], &tmp_cm, channels, km1).unwrap();
            for l in 0..n_conv {
                let got = gpu.download_f32(&tmp_cm[l]).unwrap();
                let exp = gpu.download_f32(&ref_keep_cm[lane][l]).unwrap();
                let mismatches = got
                    .iter()
                    .zip(exp.iter())
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                assert_eq!(
                    mismatches, 0,
                    "lane {lane} (keep={}) layer {l}: conv rollback state bit mismatch ({mismatches} elems)",
                    keeps[lane]
                );
            }
        }
        eprintln!(
            "PASS gpu_slot_local_conv_scan_and_rollback_oracle: 4 lanes (keep=1,2,3,4) x 4 layers, max_out_diff={max_out_diff:.3e}, conv_state_mismatches=0"
        );
    }
}
