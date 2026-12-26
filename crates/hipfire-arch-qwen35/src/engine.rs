// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! Qwen3.5 bindings for the G12 shared engine loop and runtime lane store
//! ([`hipfire_runtime::lane_store`], [`LaneStateFamily`]).
//!
//! Single-stream text AR drives [`qwen35::forward_prefill_batch_ordinary`] on
//! exact ordinary chunk boundaries (DeltaNet Q8 requant cadence depends on
//! chunk cuts) and [`qwen35::forward_scratch`] for decode, preserving DeltaNet
//! resume checkpoints and adaptive KV downshift.
//!
//! Concurrent AR lanes use [`LaneBackingPolicy::DescriptorSwap`]: each lane
//! owns its own VMM [`KvCache`] and [`DeltaNetState`]. Parking and unparking
//! swap owners with zero GPU copies and invalidate captured decode graphs.
//! Attached DFlash/MTP lanes keep their speculative state per lane and run
//! exact shared verify windows over those same lane owners.
//! [`EpochRecipe::LaneRows`] executes one shared [`run_layers_slots`] pass over
//! active AR rows (weights read once per epoch); [`EpochRecipe::ExactLaneRows`]
//! runs each AR row on its own swapped-in state through
//! [`qwen35::forward_scratch`] for singleton-exact bits.
//!
//! Qwen3.5-VL image prompts arrive through
//! [`MeshFamily::begin_multimodal_prompt`] with device visual embeddings, the
//! splice spans and 3D M-RoPE phases of the whole conversation. Batched prompt
//! chunks take the legacy VL cuts and splice and rotate through
//! [`vl_prefill::enter`], one scope per forward; other loads prefill per
//! token. Decode rotates at `slot + rope_delta` ([`qwen35::forward_scratch_mrope`]).
//! An image conversation continues only as a pure extension with the same
//! images ([`Qwen35EngineState::plan_media_reuse`]). It parks in a lane with
//! its phases and images: its lane rows rotate at `slot + rope_delta` through
//! the per-row M-RoPE phases of [`run_layers_slots`] (`SlotBatch::pos3`).

use crate::dflash_cb::{self, DflashCbScratch, DflashCbVerifyLane};
use crate::dflash_spec::DflashWindowMark;
use crate::lane_windows::{
    mtp_result_to_greedy, split_lane_blocks, DflashWindowDrafter, MtpWindowDrafter,
};
use crate::mtp_spec::cb::{self as mtp_cb, MtpCbScratch, MtpCbVerified, MtpCbVerifyLane};
use crate::speculative::{DflashTargetParts, DflashVerifyOutput};

use crate::carrier::Qwen35Bundle;
use crate::forward_slots::vmm::{
    mode_of, vmm_executor_supports_weights, vmm_format_of, vmm_map_room, VmmLayerKv,
};
use crate::forward_slots::{
    embed_lookup_slots, final_logits_per_slot, run_layers_slots, LayerKvAddr, SlotKvTier,
};
use crate::qwen35::vl_prefill::{self, VlPlan};
use crate::qwen35::MropeCtx;
use crate::qwen35::{
    self, DeltaNetState, LayerType, PrefillBatchScratch, Qwen35Config, Qwen35Scratch, Qwen35Weights,
};
use crate::speculative::{self, DeltaNetSnapshot, TurnCheckpoint};
use hipfire_arch_qwen35_vl::{image as vl_image, qwen35_vl};
use hipfire_config::LaneRowExact;
use hipfire_dispatch::pipeline::batched::q8_prefill_wmma_enabled;
use hipfire_dispatch::pipeline::step_graph::{OpKind, StepGraph};
use hipfire_runtime::batch_exact::ExactAck;
use hipfire_runtime::checkpoint_pool::prefix_fingerprint;
use hipfire_runtime::kv_adaptive::KvAdaptive;
use hipfire_runtime::kv_backend::KvBackend;
use hipfire_runtime::lane_store::{
    LaneAlloc, LaneBackingPolicy, LaneDrafter, LaneStateFamily, LaneStore,
};
use hipfire_runtime::llama::{KvCache, KvCacheExt, KvDims, KvLayers, KvTarget};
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
use hipfire_runtime::slot_batch::SlotBatch;
use hipfire_runtime::spec::{GreedyAccept, SpecTarget, Speculator};
use hipfire_runtime::vision::{
    ImagePayload, MediaIdentity, PrefillMedia, VisionEncodeError, VisionEncoder, VisionGeometry,
    VisionPlaceholderSpec,
};
use hipfire_runtime::weight_manifest::{StateEntry, StateKind, WeightEntry};
use rdna_compute::attention::VmmKvFormat;
use rdna_compute::kv_slots::{validate_vmm_rows, VmmKvSlotDesc};
use rdna_compute::{DType, Gpu, GpuTensor};

/// Device budget of the flash-decode partials buffer for shared lane steps.
const ENGINE_FLASH_PARTIALS_BYTES: usize = 256 << 20;

/// The one band of a one-owner Qwen3.5 mesh: device 0.
pub fn device(gpus: &mut Gpus) -> Result<&mut Gpu> {
    match gpus.devices.as_mut_slice() {
        [gpu] => Ok(gpu),
        _ => Err("a Qwen3.5 engine mesh runs on one device".into()),
    }
}

/// Hybrid KV + recurrent state manifest for a Qwen3.5 model.
pub fn qwen35_state_manifest(cfg: &Qwen35Config) -> Vec<StateEntry> {
    cfg.layer_types
        .iter()
        .enumerate()
        .map(|(layer, lt)| match lt {
            LayerType::FullAttention => {
                StateEntry::new(StateKind::Kv { quant: "q8".into() }, layer)
            }
            LayerType::LinearAttention => StateEntry::new(StateKind::Recurrent, layer),
        })
        .collect()
}

/// Default DeltaNet checkpoint stride (matches legacy `ar.rs`).
const DEFAULT_CKPT_INTERVAL: usize = 2048;

/// Default DeltaNet checkpoint ring cap (matches legacy `ar.rs`).
const DEFAULT_CKPT_MAX: usize = 8;

/// Per-lane owner for `DescriptorSwap` concurrent AR serving.
struct Qwen35LaneOwner {
    kv: KvCache,
    dn: DeltaNetState,
    checkpoints: Vec<(usize, DeltaNetSnapshot)>,
    user_turn_ckpt: Option<usize>,
    /// Dedicated turn-start DeltaNet snapshot so an aborted lane can always
    /// rewind to its `turn_start` prefix even after suffix prefill/decode.
    turn_start_ckpt: Option<(usize, DeltaNetSnapshot)>,
    /// 3D M-RoPE phases of an image conversation (its decode rows rotate at
    /// `slot + rope_delta`); `None` for a text conversation.
    mrope: Option<MropeCtx>,
    /// Images of the conversation the lane holds.
    media: MediaIdentity,
}

impl Qwen35LaneOwner {
    fn free_gpu(self, gpu: &mut Gpu) {
        if let Some((_, snap)) = self.turn_start_ckpt {
            snap.free_gpu(gpu);
        }
        for (_, snap) in self.checkpoints {
            snap.free_gpu(gpu);
        }
        let _ = self.kv.release_vmm_after(gpu, None);
        self.dn.free_gpu(gpu);
    }
}

/// Shared-step VMM scratch allocated only when `EpochRecipe::LaneRows` is
/// admitted on this load.
struct SharedLaneScratch {
    format: VmmKvFormat,
    kv_layer_ids: Vec<usize>,
    descs_dev: Vec<GpuTensor>,
    descs_host: Vec<VmmKvSlotDesc>,
    descs_uploaded: Vec<Option<Vec<u8>>>,
    row_slot_dev: GpuTensor,
    flash_partials: GpuTensor,
    model_max_seq: usize,
    pbs: PrefillBatchScratch,
    tokens_i32: Vec<i32>,
    positions_i32: Vec<i32>,
    row_slot_i32: Vec<i32>,
    row_gen: Vec<u64>,
}

impl SharedLaneScratch {
    fn new(
        gpu: &mut Gpu,
        config: &Qwen35Config,
        template_kv: &KvCache,
        max_slots: usize,
    ) -> Result<Self> {
        let format = vmm_format_of(template_kv)?;
        let kv_layer_ids: Vec<usize> = config
            .layer_types
            .iter()
            .enumerate()
            .filter(|(_, t)| **t == LayerType::FullAttention)
            .map(|(i, _)| i)
            .collect();
        let worst = gpu
            .vmm_flash_decode_plan_nonexact(
                format,
                config.n_heads,
                config.n_kv_heads,
                config.head_dim,
                template_kv.max_seq,
                template_kv.vmm_logical_bound(),
            )
            .map_err(|e| format!("qwen35 engine lanes flash plan: {e}"))?;
        let mut descs_dev = Vec::with_capacity(kv_layer_ids.len());
        for _ in &kv_layer_ids {
            match gpu.zeros(&[max_slots * 32], DType::Raw) {
                Ok(t) => descs_dev.push(t),
                Err(e) => {
                    for t in descs_dev {
                        let _ = gpu.free_tensor(t);
                    }
                    return Err(format!("qwen35 engine lanes descs: {e}"));
                }
            }
        }
        let row_slot_dev = match gpu.zeros(&[max_slots], DType::F32) {
            Ok(t) => t,
            Err(e) => {
                for t in descs_dev {
                    let _ = gpu.free_tensor(t);
                }
                return Err(format!("qwen35 engine lanes row_slot: {e}"));
            }
        };
        let floats = (ENGINE_FLASH_PARTIALS_BYTES / 4)
            .min(max_slots * worst.partial_floats_per_row)
            .max(worst.partial_floats_per_row);
        let flash_partials = match gpu.zeros(&[floats], DType::F32) {
            Ok(t) => t,
            Err(e) => {
                for t in descs_dev {
                    let _ = gpu.free_tensor(t);
                }
                let _ = gpu.free_tensor(row_slot_dev);
                return Err(format!("qwen35 engine lanes partials: {e}"));
            }
        };
        let pbs = match PrefillBatchScratch::new(gpu, config, max_slots) {
            Ok(p) => p,
            Err(e) => {
                for t in descs_dev {
                    let _ = gpu.free_tensor(t);
                }
                let _ = gpu.free_tensor(row_slot_dev);
                let _ = gpu.free_tensor(flash_partials);
                return Err(format!("qwen35 engine lanes pbs: {e}"));
            }
        };
        let n_kv = kv_layer_ids.len();
        Ok(Self {
            format,
            kv_layer_ids,
            descs_dev,
            descs_host: vec![VmmKvSlotDesc::MASKED; n_kv * max_slots],
            descs_uploaded: vec![None; n_kv],
            row_slot_dev,
            flash_partials,
            model_max_seq: template_kv.max_seq,
            pbs,
            tokens_i32: Vec::with_capacity(max_slots),
            positions_i32: Vec::with_capacity(max_slots),
            row_slot_i32: Vec::with_capacity(max_slots),
            row_gen: Vec::with_capacity(max_slots),
        })
    }

    fn free_gpu(self, gpu: &mut Gpu) {
        for t in self.descs_dev {
            let _ = gpu.free_tensor(t);
        }
        let _ = gpu.free_tensor(self.row_slot_dev);
        let _ = gpu.free_tensor(self.flash_partials);
        let _ = self.pbs.free_gpu(gpu);
    }
}

/// Staged Qwen3.5 lane owners for AR and own-state speculative windows.
struct Qwen35EngineLanes {
    lanes: Vec<Qwen35LaneOwner>,
    shared: Option<SharedLaneScratch>,
}

impl Qwen35EngineLanes {
    fn free_gpu(self, gpu: &mut Gpu) {
        for lane in self.lanes {
            lane.free_gpu(gpu);
        }
        if let Some(shared) = self.shared {
            shared.free_gpu(gpu);
        }
    }
}

/// Prefill inputs of one image prompt, from `begin_multimodal_prompt` until
/// its last rows ran.
struct VlPrefill {
    /// Splice spans and phases; moved into the epoch scope during one
    /// batched forward ([`vl_prefill::enter`]).
    plan: Option<VlPlan>,
    /// Device `[rows, dim]` F32 embeddings of the images this prompt encodes.
    embeds: Option<GpuTensor>,
    /// The per-token route's host copy of `embeds` (`None` = batched route).
    host: Option<Vec<f32>>,
}

impl VlPrefill {
    fn free_gpu(self, gpu: &mut Gpu) {
        if let Some(t) = self.embeds {
            let _ = gpu.free_tensor(t);
        }
    }

    /// Run one batched `forward` with the plan and embeddings installed
    /// ([`vl_prefill::enter`]); both come back to `self` on every return.
    fn in_scope(&mut self, dim: usize, forward: impl FnOnce() -> Result<()>) -> Result<()> {
        let plan = self.plan.take().ok_or("qwen35 image prefill has no plan")?;
        let scope = match vl_prefill::enter(plan, self.embeds.take(), dim) {
            Ok(scope) => scope,
            Err((error, plan, embeds)) => {
                self.plan = Some(plan);
                self.embeds = embeds;
                return Err(error);
            }
        };
        let res = forward();
        let (plan, embeds) = scope.exit();
        self.plan = Some(plan);
        self.embeds = embeds;
        res
    }
}

/// Slot-indexed DeltaNet view for `run_layers_slots`.
struct DnTable<'a>(Vec<Option<&'a DeltaNetState>>);

impl std::ops::Index<usize> for DnTable<'_> {
    type Output = DeltaNetState;
    fn index(&self, s: usize) -> &DeltaNetState {
        self.0[s].expect("qwen35 engine lanes: row addresses a slot with no DeltaNet state")
    }
}

/// Shared engine state embedded in [`Qwen35Bundle`].
pub struct Qwen35EngineState {
    pub mesh_state: Vec<StateEntry>,
    /// Current resident position (advances across prefill chunks and decode).
    pub position: usize,
    /// Live resident conversation tokens committed into KV + DeltaNet.
    pub live_tokens: Vec<u32>,
    /// Reused prefix of the active turn (0 if cold).
    pub resident_turn_start: usize,
    /// DeltaNet resume checkpoint ring for resident AR turns.
    pub checkpoints: Vec<(usize, DeltaNetSnapshot)>,
    /// Pinned user-turn checkpoint position in `checkpoints`.
    pub user_turn_ckpt: Option<usize>,
    /// Dedicated turn-start DeltaNet snapshot captured when a staged-lanes
    /// turn continues from `resident_turn_start > 0`, ensuring cancelled lane
    /// records can always rewind to their committed prior turn.
    pub turn_start_ckpt: Option<(usize, DeltaNetSnapshot)>,
    /// One-shot user-turn boundary for the upcoming AR prompt prefill.
    pub turn_boundary: Option<usize>,
    /// DeltaNet checkpoint interval and ring cap (configured from `ar.rs`).
    pub ckpt_interval: usize,
    pub ckpt_max: usize,
    /// Outer prefill chunk ceiling computed in `begin_prompt`.
    chunk_max: Option<usize>,
    /// Adaptive KV controller lent from `LoadedModel::kv_adaptive` during an
    /// engine AR run.
    pub kv_adaptive: Option<KvAdaptive>,
    /// DSpark residual-hidden extract layers (mirrors `ModelSlot`).
    pub dspark_extract_layers: Vec<usize>,
    pub(crate) dflash_window_scratch: Option<DflashCbScratch>,
    pub(crate) mtp_window_scratch: Option<MtpCbScratch>,
    lanes: Option<Qwen35EngineLanes>,
    lane_store: Option<LaneStore>,
    /// `<|vision_start|>`, `<|image_pad|>` and `<|vision_end|>` of the load's
    /// tokenizer; set by the loader on a load with a vision tower.
    pub vision_tokens: Option<[u32; 3]>,
    /// Images of the live conversation (`live_tokens`).
    live_media: MediaIdentity,
    /// 3D M-RoPE phases of the live conversation from slot 0; `None` keeps
    /// 1D RoPE (a text conversation).
    mrope: Option<MropeCtx>,
    vl_prefill: Option<VlPrefill>,
    pp_lanes: Option<crate::pp_lanes::Qwen35PpLanes>,
}

impl Qwen35EngineState {
    pub fn new(cfg: &Qwen35Config) -> Self {
        Self {
            mesh_state: qwen35_state_manifest(cfg),
            position: 0,
            live_tokens: Vec::new(),
            resident_turn_start: 0,
            checkpoints: Vec::new(),
            user_turn_ckpt: None,
            turn_start_ckpt: None,
            turn_boundary: None,
            ckpt_interval: DEFAULT_CKPT_INTERVAL,
            ckpt_max: DEFAULT_CKPT_MAX,
            chunk_max: None,
            kv_adaptive: None,
            dspark_extract_layers: Vec::new(),
            dflash_window_scratch: None,
            mtp_window_scratch: None,
            lanes: None,
            lane_store: None,
            vision_tokens: None,
            live_media: MediaIdentity::empty(),
            mrope: None,
            vl_prefill: None,
            pp_lanes: None,
        }
    }

    pub(crate) fn ensure_dflash_window_scratch(
        &mut self,
        gpu: &mut Gpu,
        weights: &Qwen35Weights,
        config: &Qwen35Config,
        rows_per_lane: usize,
    ) -> Result<()> {
        if self.dflash_window_scratch.is_none() {
            let lanes = self
                .lanes
                .as_ref()
                .ok_or("qwen35 DFlash window scratch without staged lanes")?
                .lanes
                .len();
            let planned_rows = lanes.saturating_mul(rows_per_lane);
            let scratch = DflashCbScratch::new(gpu, weights, config, planned_rows)
                .map_err(|e| format!("qwen35 DFlash window scratch: {e}"))?;
            self.dflash_window_scratch = Some(scratch);
        }
        Ok(())
    }

    pub(crate) fn ensure_mtp_window_scratch(
        &mut self,
        gpu: &mut Gpu,
        config: &Qwen35Config,
        rows_per_lane: usize,
    ) -> Result<()> {
        if self.mtp_window_scratch.is_none() {
            let lanes = self
                .lanes
                .as_ref()
                .ok_or("qwen35 MTP window scratch without staged lanes")?
                .lanes
                .len();
            self.mtp_window_scratch = Some(
                MtpCbScratch::new(gpu, config, lanes.saturating_mul(rows_per_lane))
                    .map_err(|e| format!("qwen35 MTP window scratch: {e}"))?,
            );
        }
        Ok(())
    }

    fn free_window_scratch(&mut self, gpu: &mut Gpu) {
        if let Some(scratch) = self.dflash_window_scratch.take() {
            let _ = scratch.free_gpu(gpu);
        }
        if let Some(scratch) = self.mtp_window_scratch.take() {
            let _ = scratch.free_gpu(gpu);
        }
    }

    pub fn has_lanes(&self) -> bool {
        self.lane_store.is_some()
    }

    pub fn clear_checkpoints(&mut self, gpu: &mut Gpu) {
        if let Some((_, snap)) = self.turn_start_ckpt.take() {
            snap.free_gpu(gpu);
        }
        for (_, snap) in self.checkpoints.drain(..) {
            snap.free_gpu(gpu);
        }
        self.user_turn_ckpt = None;
    }

    pub fn reset_host_live(&mut self) {
        self.position = 0;
        self.live_tokens.clear();
        self.live_media = MediaIdentity::empty();
        self.mrope = None;
        self.resident_turn_start = 0;
        self.chunk_max = None;
        self.turn_boundary = None;
    }

    /// Whether the live conversation holds images (3D M-RoPE rows).
    pub fn live_has_media(&self) -> bool {
        !self.live_media.is_empty()
    }

    /// Whether an image prompt's prefill inputs are still held.
    pub fn has_vl_prefill(&self) -> bool {
        self.vl_prefill.is_some()
    }

    /// Free the pending image prompt's device embeddings, if any.
    pub fn release_vl_prefill(&mut self, gpu: &mut Gpu) {
        if let Some(vl) = self.vl_prefill.take() {
            vl.free_gpu(gpu);
        }
    }

    /// Free every device owner held by the engine state (lanes, store,
    /// checkpoints and window scratch). Must run before resident KV/weights are freed.
    pub fn free_gpu(mut self, gpu: &mut Gpu) {
        debug_assert!(
            self.pp_lanes.is_none(),
            "Qwen35 PP lanes must be freed with Gpus before engine state"
        );
        self.clear_checkpoints(gpu);
        self.release_vl_prefill(gpu);
        if let Some(lanes) = self.lanes.take() {
            lanes.free_gpu(gpu);
        }
        if let Some(store) = self.lane_store.take() {
            store.free_gpu(gpu);
        }
        self.free_window_scratch(gpu);
    }

    /// Prefix an image prompt (`media`, non-empty) keeps of the live
    /// conversation: only a pure forward extension, as DeltaNet rows cannot
    /// rewind to an earlier image. The live images must sit at the same slots
    /// with the same content, and no image of the prompt may straddle the
    /// boundary. A text conversation (1D phases equal the 3D phases of rows
    /// before the first image) is a valid prefix too.
    pub fn plan_media_reuse(
        &self,
        prompt: &[u32],
        media: &MediaIdentity,
        kv_compact_offset: usize,
    ) -> usize {
        let live = self.live_tokens.len();
        if kv_compact_offset != 0
            || live == 0
            || live >= prompt.len()
            || live != self.position
            || prompt[..live] != self.live_tokens[..]
            || !self.live_media.prefix_matches(media, live)
            || media
                .slots()
                .iter()
                .any(|s| s.slot_start < live && s.slot_start + s.len > live)
        {
            return 0;
        }
        live
    }

    /// Plan AR prefix reuse for `prompt` against resident live state and
    /// DeltaNet resume checkpoints. Pure forward continuation returns `lcp`
    /// when `lcp == live_tokens.len() && lcp < prompt.len()`; a divergent
    /// render returns the highest verified checkpoint `<= lcp` (and `< prompt.len()`).
    /// A text prompt never continues an image conversation's 3D phases.
    pub fn plan_ar_reuse(&self, prompt: &[u32], kv_compact_offset: usize) -> usize {
        if prompt.is_empty()
            || kv_compact_offset != 0
            || self.live_tokens.is_empty()
            || self.live_has_media()
        {
            return 0;
        }
        let lcp = hipfire_runtime::prefix::lcp(&self.live_tokens, prompt);
        if lcp == 0 {
            return 0;
        }
        if lcp == self.live_tokens.len() && lcp < prompt.len() && lcp == self.position {
            return lcp;
        }
        let max_pos = lcp.min(prompt.len().saturating_sub(1));
        if max_pos == 0 {
            return 0;
        }
        self.find_resume_checkpoint(prompt, max_pos)
            .map(|idx| self.checkpoints[idx].0)
            .unwrap_or(0)
    }

    /// Highest checkpoint index in `self.checkpoints` with `pos <= max_pos`
    /// whose stored prefix fingerprint matches `prompt[..pos]`.
    fn find_resume_checkpoint(&self, prompt: &[u32], max_pos: usize) -> Option<usize> {
        let mut best: Option<usize> = None;
        for (i, (pos, snap)) in self.checkpoints.iter().enumerate() {
            if *pos == 0 || *pos > max_pos || *pos > prompt.len() {
                continue;
            }
            if snap.prefix_hash != 0 && snap.prefix_hash != prefix_fingerprint(&prompt[..*pos]) {
                continue;
            }
            if best.is_none_or(|b| *pos > self.checkpoints[b].0) {
                best = Some(i);
            }
        }
        best
    }

    /// Plan Qwen3.5 speculative reuse against `self.live_tokens` and the
    /// drafter's prompt-end payload / DeltaNet checkpoints.
    pub fn plan_spec_reuse(
        &self,
        prompt: &[u32],
        drafter: &dyn Speculator,
        kv_compact_offset: usize,
    ) -> (usize, Option<usize>) {
        if prompt.is_empty()
            || kv_compact_offset != 0
            || self.live_tokens.is_empty()
            || self.live_has_media()
        {
            return (0, None);
        }
        let live = &self.live_tokens;
        let lcp = hipfire_runtime::prefix::lcp(live, prompt);
        if lcp == 0 {
            return (0, None);
        }
        // Whole-prompt exact reuse (prompt-end payload matches this exact prompt).
        if lcp == prompt.len() {
            let fp = prefix_fingerprint(prompt);
            if drafter.prompt_end_checkpoint() == Some((prompt.len(), fp)) {
                return (prompt.len(), None);
            }
        }
        // Pure forward continuation: resident state sits at `live.len() < prompt.len()`.
        if lcp == live.len() && lcp < prompt.len() {
            return (lcp, None);
        }
        // Divergent render (or exact repeat without prompt-end payload): rewind to
        // the highest verified DeltaNet checkpoint strictly below `prompt.len()`.
        let max_pos = lcp.min(prompt.len().saturating_sub(1));
        if max_pos == 0 {
            return (0, None);
        }
        let mut best: Option<usize> = None;
        for (pos, hash) in drafter.checkpoint_prefix_hashes() {
            if pos == 0 || pos > max_pos || pos > prompt.len() {
                continue;
            }
            if hash != 0 && hash != prefix_fingerprint(&prompt[..pos]) {
                continue;
            }
            if best.is_none_or(|b| pos > b) {
                best = Some(pos);
            }
        }
        match best {
            Some(pos) => (pos, Some(pos)),
            None => (0, None),
        }
    }

    /// Commit live conversation tokens after a turn finishes (or clear when
    /// `consumed` is empty after a cancel/invalidation). Keeps checkpoints on
    /// empty commit so abort-resume can reuse prompt snapshots captured before
    /// the cancel.
    pub fn commit_live(&mut self, consumed: &[u32]) {
        self.live_tokens.clear();
        self.live_tokens.extend_from_slice(consumed);
        self.live_media = self.live_media.truncate_to(consumed.len());
        if consumed.is_empty() {
            self.mrope = None;
        }
        self.position = consumed.len();
        self.resident_turn_start = 0;
        self.chunk_max = None;
        self.turn_boundary = None;
    }
}

fn check_lane_drafter(config: &Qwen35Config, has_drafter: bool) -> Result<()> {
    // Both MTP and DFlash window verification require dense layers.
    if has_drafter && config.num_experts > 0 {
        return Err("qwen35 engine window lanes require a dense target".into());
    }
    Ok(())
}

impl Qwen35Bundle {
    /// Stage `n` concurrent Qwen3.5 lanes on the runtime lane store.
    /// Attached DFlash/MTP drafters use own-state speculative windows; a
    /// DFlash drafter's lookup is disarmed once the lanes are staged
    /// ([`crate::dflash_spec::DflashSpeculator::disarm_lookup`]).
    pub fn stage_engine_lanes(
        &mut self,
        gpu: &mut Gpu,
        n: usize,
        sampled: bool,
        mut drafter: Option<&mut dyn Speculator>,
    ) -> Result<()> {
        check_lane_drafter(&self.config, drafter.is_some())?;
        let forked = drafter.as_mut().map(|d| &mut **d as &mut dyn Speculator);
        hipfire_runtime::lane_store::stage_lanes(self, gpu, n, sampled, forked)?;
        if let Some(dflash) = drafter
            .and_then(|d| d.drafter_any_mut())
            .and_then(|d| d.downcast_mut::<crate::dflash_spec::DflashSpeculator>())
        {
            dflash.disarm_lookup("Qwen3.5 engine window lanes never run lookup");
        }
        Ok(())
    }

    pub fn stage_pp_lanes(
        &mut self,
        gpus: &mut Gpus,
        requested: usize,
        max_seq: usize,
    ) -> std::result::Result<(), String> {
        if self.engine.pp_lanes.is_some()
            || self.engine.lane_store.is_some()
            || self.engine.lanes.is_some()
        {
            return Err("qwen35 engine lanes are already staged".into());
        }
        let pp_scratch = self
            .pp_scratch_set
            .as_ref()
            .ok_or_else(|| "qwen35 PP direct lanes require a pipeline-parallel load".to_string())?;
        let lanes = crate::pp_lanes::Qwen35PpLanes::new(
            gpus,
            &self.config,
            &self.weights,
            pp_scratch,
            &self.kv_cache,
            &self.dn_state,
            requested,
            max_seq,
        )?;
        self.engine.pp_lanes = Some(lanes);
        Ok(())
    }

    pub fn free_pp_lanes(&mut self, gpus: &mut Gpus) -> std::result::Result<(), String> {
        match self.engine.pp_lanes.take() {
            Some(lanes) => lanes.free_gpu_multi(gpus),
            None => Ok(()),
        }
    }

    pub fn engine_lanes_sampled(&self) -> Option<bool> {
        if self.engine.pp_lanes.is_some() {
            Some(false)
        } else {
            self.engine.lane_store.as_ref().map(LaneStore::sampled)
        }
    }

    pub fn engine_lanes_exact(&self, row_budget: usize) -> Option<ExactAck> {
        if self.engine.pp_lanes.is_some() {
            Some(ExactAck::of(false, row_budget, |_, _, _| false))
        } else {
            self.engine
                .lane_store
                .as_ref()
                .map(|store| store.rows_exact(row_budget))
        }
    }

    /// Set the one-shot user-turn checkpoint boundary for the next engine AR
    /// prompt prefill.
    pub fn set_engine_turn_boundary(&mut self, boundary: Option<usize>) {
        self.engine.turn_boundary = boundary;
    }

    /// Sync live conversation state for an upcoming speculative reuse check.
    pub fn live_tokens(&self) -> &[u32] {
        &self.engine.live_tokens
    }
}

fn invalidate_resident_graphs(gpu: &mut Gpu) {
    gpu.invalidate_graph_state();
    gpu.replay.rearm_after_layout_growth();
}

fn provision_lane_kv(gpu: &mut Gpu, kv: &mut KvCache, end: usize) -> Result<()> {
    if !kv.uses_vmm_backend() {
        return Ok(());
    }
    let free = gpu
        .device_mem_info()
        .map_err(|e| format!("qwen35 engine lanes VRAM query: {e}"))?
        .0;
    let room = vmm_map_room(free, gpu.pool_parked_bytes());
    kv.provision_vmm_positions(gpu, end, room)
        .map(|_| ())
        .map_err(|e| format!("qwen35 engine lanes VMM provision to {end}: {e}"))
}

fn i32_slice_as_bytes(v: &[i32]) -> &[u8] {
    // SAFETY: `i32` has no padding and any bit pattern is valid as `u8`.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

fn descs_as_bytes(v: &[VmmKvSlotDesc]) -> &[u8] {
    // SAFETY: `VmmKvSlotDesc` is `#[repr(C)]` plain old data (32 bytes, no padding).
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UnparkRestore {
    None,
    TurnStart,
    Ring(usize),
}

fn select_unpark_restore(
    keep: usize,
    expected_hash: u64,
    turn_start: Option<(usize, u64)>,
    checkpoints: impl DoubleEndedIterator<Item = (usize, u64)> + ExactSizeIterator,
) -> Option<UnparkRestore> {
    if let Some((pos, hash)) = turn_start {
        if pos == keep && (hash == 0 || hash == expected_hash) {
            return Some(UnparkRestore::TurnStart);
        }
    }
    checkpoints
        .enumerate()
        .rev()
        .find_map(|(idx, (pos, hash))| {
            (pos == keep && (hash == 0 || hash == expected_hash))
                .then_some(UnparkRestore::Ring(idx))
        })
}

/// Per-row M-RoPE phases of a lane epoch: empty when every row is a text
/// conversation (the 1D kernel), else `[p, p, p]` for a text row (the same
/// angles) and the image conversation's decode phase for an image row.
fn lane_pos3(phases: &[Option<&MropeCtx>], positions: &[usize]) -> Vec<[i32; 3]> {
    if phases.iter().all(Option::is_none) {
        return Vec::new();
    }
    phases
        .iter()
        .zip(positions)
        .map(|(phase, &pos)| phase.map_or([pos as i32; 3], |m| m.pos3(pos)))
        .collect()
}

/// Run one lane epoch over the staged `DescriptorSwap` lanes.
fn run_lane_epoch(
    cfg: &Qwen35Config,
    weights: &Qwen35Weights,
    scratch: &Qwen35Scratch,
    resident_kv: &mut KvCache,
    resident_dn: &mut DeltaNetState,
    staged: &mut Qwen35EngineLanes,
    gpu: &mut Gpu,
    tokens: &[u32],
    rows: &LaneRows<'_>,
) -> Result<()> {
    let LaneCapture::Head { output, picks } = rows.capture else {
        return Err("qwen35 engine lanes capture the one-row head".into());
    };
    let n = tokens.len();
    if n == 0 || picks.len() < n || rows.positions.len() != n {
        return Err("qwen35 engine lane epoch needs one pick and position per row".into());
    }
    let slots = rows
        .row_slot
        .ok_or("qwen35 DescriptorSwap lane epoch requires row_slot")?;
    if slots.len() != n {
        return Err("qwen35 engine lane epoch row_slot length mismatch".into());
    }
    let top1 = picks[..n]
        .contains(&LanePick::Top1)
        .then_some(output.top1)
        .flatten();
    match rows.recipe {
        EpochRecipe::LaneRows => {
            let shared = staged
                .shared
                .as_mut()
                .ok_or("qwen35 shared lane scratch is not staged")?;
            let max_slots = staged.lanes.len();
            if n > max_slots {
                return Err(format!(
                    "qwen35 engine lane epoch rows {n} exceed staged lanes {max_slots}"
                ));
            }
            // Provision VMM positions for every active lane before launching.
            for (&lane_idx, &pos) in slots.iter().zip(rows.positions.iter()) {
                let lane = staged
                    .lanes
                    .get_mut(lane_idx)
                    .ok_or_else(|| format!("qwen35 lane {lane_idx} out of range"))?;
                provision_lane_kv(gpu, &mut lane.kv, pos + 1)?;
            }
            // Populate compact 0..n descriptors into `descs_host` (slot r -> active lane `slots[r]`).
            // This lets `final_logits_per_slot` write directly into `output.logits` in row order!
            for d in shared.descs_host.iter_mut() {
                *d = VmmKvSlotDesc::MASKED;
            }
            shared.row_gen.clear();
            shared.tokens_i32.clear();
            shared.positions_i32.clear();
            shared.row_slot_i32.clear();
            for (r, ((&lane_idx, &tok), &pos)) in slots
                .iter()
                .zip(tokens.iter())
                .zip(rows.positions.iter())
                .enumerate()
            {
                let lane = &staged.lanes[lane_idx];
                let generation = lane
                    .kv
                    .vmm_owner_generation(gpu)
                    .map_err(|e| format!("qwen35 lane {lane_idx} generation: {e}"))?;
                shared.row_gen.push(generation);
                shared.tokens_i32.push(tok as i32);
                shared.positions_i32.push(pos as i32);
                shared.row_slot_i32.push(r as i32);
                let descs = lane
                    .kv
                    .vmm_slot_descs(gpu)
                    .map_err(|e| format!("qwen35 lane {lane_idx} descs: {e}"))?;
                for (l, &layer_id) in shared.kv_layer_ids.iter().enumerate() {
                    shared.descs_host[l * max_slots + r] = descs[layer_id];
                }
            }
            for l in 0..shared.kv_layer_ids.len() {
                let table = &shared.descs_host[l * max_slots..(l + 1) * max_slots];
                validate_vmm_rows(
                    table,
                    &shared.row_slot_i32,
                    &shared.positions_i32,
                    &shared.row_gen,
                )
                .map_err(|e| {
                    format!(
                        "qwen35 lane epoch validate layer {}: {e}",
                        shared.kv_layer_ids[l]
                    )
                })?;
                let bytes = descs_as_bytes(table);
                let needs_upload = shared.descs_uploaded[l]
                    .as_deref()
                    .is_none_or(|prev| prev != bytes);
                if needs_upload {
                    shared.descs_uploaded[l] = None;
                    gpu.hip
                        .memcpy_htod(&shared.descs_dev[l].buf, bytes)
                        .map_err(|e| format!("qwen35 lane descs upload layer {l}: {e}"))?;
                    shared.descs_uploaded[l] = Some(bytes.to_vec());
                }
            }
            gpu.hip
                .memcpy_htod(
                    &shared.pbs.tokens.buf,
                    i32_slice_as_bytes(&shared.tokens_i32),
                )
                .map_err(|e| format!("qwen35 lane tokens upload: {e}"))?;
            gpu.hip
                .memcpy_htod(
                    &shared.pbs.positions.buf,
                    i32_slice_as_bytes(&shared.positions_i32),
                )
                .map_err(|e| format!("qwen35 lane positions upload: {e}"))?;
            gpu.hip
                .memcpy_htod(
                    &shared.row_slot_dev.buf,
                    i32_slice_as_bytes(&shared.row_slot_i32),
                )
                .map_err(|e| format!("qwen35 lane row_slot upload: {e}"))?;
            embed_lookup_slots(
                gpu,
                weights.embd_format,
                &weights.token_embd,
                &shared.pbs.x_batch,
                &shared.pbs.tokens,
                n,
                cfg.dim,
            )
            .map_err(|e| format!("qwen35 lane embed: {e}"))?;

            let mut dn_ptrs: Vec<Option<&DeltaNetState>> = Vec::with_capacity(n);
            for &lane_idx in slots {
                dn_ptrs.push(Some(&staged.lanes[lane_idx].dn));
            }
            let dn_table = DnTable(dn_ptrs);
            let phases: Vec<_> = slots
                .iter()
                .map(|&lane_idx| staged.lanes[lane_idx].mrope.as_ref())
                .collect();
            let pos3 = lane_pos3(&phases, rows.positions);
            let use_mrope = !pos3.is_empty();
            if use_mrope {
                let bytes: Vec<u8> = pos3
                    .iter()
                    .flatten()
                    .flat_map(|v| v.to_ne_bytes())
                    .collect();
                gpu.hip
                    .memcpy_htod(&shared.pbs.pos3.buf, &bytes)
                    .map_err(|e| format!("qwen35 lane pos3 upload: {e}"))?;
            }
            let batch = SlotBatch {
                m_per_slot: vec![1; n],
                tokens: tokens.to_vec(),
                positions: shared.positions_i32.clone(),
                row_slot: shared.row_slot_i32.clone(),
                pos3,
                ext_emb: Vec::new(),
            };
            let max_ctx_len = (rows.positions.iter().copied().max().unwrap_or(0) + 1).max(1);
            let format = shared.format;
            let flash = gpu
                .vmm_flash_decode_plan_nonexact(
                    format,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                    shared.model_max_seq,
                    max_ctx_len,
                )
                .map_err(|e| format!("qwen35 lane flash decode plan: {e}"))?;
            if flash.partial_floats_per_row > shared.flash_partials.numel() {
                return Err("qwen35 lane flash partials undersized for this step".into());
            }
            let tier = SlotKvTier {
                mode: mode_of(format),
                fwht_signs1: None,
                fwht_signs2: None,
            };
            let q8_wmma_arch = q8_prefill_wmma_enabled(gpu);
            {
                let partials = &shared.flash_partials;
                let descs_dev = &shared.descs_dev;
                let row_slot_dev = &shared.row_slot_dev;
                run_layers_slots(
                    gpu,
                    weights,
                    cfg,
                    &batch,
                    &dn_table,
                    |kv_layer_idx| {
                        LayerKvAddr::Vmm(VmmLayerKv {
                            format,
                            descs: &descs_dev[kv_layer_idx],
                            row_slot: row_slot_dev,
                            flash: &flash,
                            partials,
                        })
                    },
                    &tier,
                    &shared.pbs,
                    scratch,
                    q8_wmma_arch,
                    n,
                    max_ctx_len,
                    max_ctx_len,
                    use_mrope,
                    cfg.n_layers,
                    None,
                )
                .map_err(|e| format!("qwen35 lane run_layers_slots: {e}"))?;
            }
            let skip = vec![false; n];
            final_logits_per_slot(
                gpu,
                weights,
                cfg,
                &batch,
                &shared.pbs,
                scratch,
                output.logits,
                &skip,
            )
            .map_err(|e| format!("qwen35 lane final_logits: {e}"))?;
            if let Some(top1) = top1 {
                let logits_view = output
                    .logits
                    .try_sub_offset(0, n * cfg.vocab_size)
                    .map_err(|e| format!("qwen35 lane top1 view: {e}"))?;
                let top1_view = top1
                    .try_sub_offset(0, n)
                    .map_err(|e| format!("qwen35 lane top1 out: {e}"))?;
                gpu.argmax_f32_batched(&logits_view, &top1_view, cfg.vocab_size, n)
                    .map_err(|e| format!("qwen35 lane argmax: {e:?}"))?;
            }
            Ok(())
        }
        EpochRecipe::ExactLaneRows => hipfire_dispatch::pipeline::singleton::run(
            tokens,
            rows.positions,
            rows.row_slot,
            |row, lane_idx, token, position| {
                let lane = staged
                    .lanes
                    .get_mut(lane_idx)
                    .ok_or_else(|| format!("qwen35 lane {lane_idx} is not staged"))?;
                step_one_exact(
                    cfg,
                    weights,
                    scratch,
                    resident_kv,
                    resident_dn,
                    lane,
                    gpu,
                    token,
                    position,
                    &output,
                    row,
                    picks[row],
                )
            },
        ),
    }
}

/// Run one singleton-exact decode step on `lane` by swapping its owners into
/// the resident bundle for the duration of the call.
#[allow(clippy::too_many_arguments)]
fn step_one_exact(
    cfg: &Qwen35Config,
    weights: &Qwen35Weights,
    scratch: &Qwen35Scratch,
    resident_kv: &mut KvCache,
    resident_dn: &mut DeltaNetState,
    lane: &mut Qwen35LaneOwner,
    gpu: &mut Gpu,
    token: u32,
    position: usize,
    head: &EpochHead<'_>,
    row: usize,
    pick: LanePick,
) -> Result<()> {
    provision_lane_kv(gpu, &mut lane.kv, position + 1)?;
    let vocab = cfg.vocab_size;
    std::mem::swap(resident_kv, &mut lane.kv);
    std::mem::swap(resident_dn, &mut lane.dn);
    let prev_graph_eligible = gpu.graphs.ar_graph_eligible;
    gpu.graphs.ar_graph_eligible = false;
    // `None` (a text conversation) is the plain `forward_scratch`.
    let out = qwen35::forward_scratch_mrope(
        gpu,
        weights,
        cfg,
        token,
        position,
        resident_kv,
        resident_dn,
        scratch,
        lane.mrope.as_ref(),
    )
    .map_err(|e| format!("qwen35 exact lane decode: {e}"))
    .and_then(|()| {
        if pick == LanePick::Top1 {
            let top1 = head.top1.ok_or("qwen35 exact row has no argmax buffer")?;
            gpu.argmax_f32_batched(&scratch.logits, &top1.try_sub_offset(row, 1)?, vocab, 1)
                .map_err(|e| format!("qwen35 exact lane argmax: {e:?}"))
        } else {
            let logits = head.logits.try_sub_offset(row * vocab, vocab)?;
            gpu.memcpy_dtod_auto(&logits.buf, &scratch.logits.buf, vocab * 4)
                .map_err(|e| format!("qwen35 exact lane logits: {e:?}"))
        }
    });
    gpu.graphs.ar_graph_eligible = prev_graph_eligible;
    std::mem::swap(resident_kv, &mut lane.kv);
    std::mem::swap(resident_dn, &mut lane.dn);
    out
}

const NO_MESH: &str = "the Qwen3.5 one-owner mesh keeps its session and rollback on the bundle";

/// Adaptive KV: downshift the moment the start-tier buffer fills at `pos`.
fn adaptive_downshift(
    adaptive: &mut Option<KvAdaptive>,
    gpu: &mut Gpu,
    kv: &mut KvCache,
    pos: usize,
    site: &str,
) -> Result<()> {
    let Some(ad) = adaptive.as_mut() else {
        return Ok(());
    };
    let steps = ad
        .maybe_downshift(gpu, kv, pos)
        .map_err(|e| format!("adaptive KV transition failed during {site}: {e}"))?;
    for step in steps {
        eprintln!(
            "[adaptive-kv] downshift @ pos {pos} (engine {site}): {step:?} (K={:?} V={:?})",
            ad.cur_k, ad.cur_v
        );
    }
    Ok(())
}

struct Qwen35EngineBindings<'a> {
    cfg: &'a Qwen35Config,
    weights: &'a Qwen35Weights,
    scratch: &'a Qwen35Scratch,
    kv_cache: &'a mut KvCache,
    dn_state: &'a mut DeltaNetState,
    engine: &'a mut Qwen35EngineState,
    tokens: &'a [u32],
    head: Option<EpochHead<'a>>,
    lanes: Option<LaneRows<'a>>,
    prepared: Option<ForwardEpoch>,
    ran: bool,
}

impl Qwen35EngineBindings<'_> {
    fn require_prepared(&self, epoch: &ForwardEpoch) -> Result<()> {
        if self.prepared != Some(*epoch) {
            return Err("Qwen3.5 mesh epoch has not been prepared".into());
        }
        Ok(())
    }
}

impl MeshStepBindings for Qwen35EngineBindings<'_> {
    fn prepare_epoch(&mut self, epoch: &ForwardEpoch) -> Result<()> {
        self.prepared = None;
        let rows = epoch.actual_rows;
        let at = self.engine.position;
        let cap = self.kv_cache.context_capacity();
        let valid = match &self.lanes {
            Some(lanes) => {
                rows > 0
                    && epoch.route == MeshRoute::Decode
                    && epoch.route_rows == rows
                    && self.tokens.len() == rows
                    && lanes.positions.len() == rows
                    && lanes.row_slot.is_some_and(|slots| slots.len() == rows)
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
                    && at.checked_add(rows).is_some_and(|end| end <= cap)
            }
        };
        if !valid {
            return Err(format!(
                "invalid Qwen3.5 mesh epoch: {:?} of {rows} rows at {} (state at {at}, capacity {cap}, lanes {})",
                epoch.route,
                epoch.start_position,
                self.lanes.is_some()
            ));
        }
        if self
            .tokens
            .iter()
            .any(|&token| token as usize >= self.cfg.vocab_size)
        {
            return Err("Qwen3.5 mesh token is outside the vocabulary".into());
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
            return Err("the Qwen3.5 trunk runs once, on owner 0".into());
        }
        self.ran = true;
        if let Some(rows) = &self.lanes {
            let staged = self
                .engine
                .lanes
                .as_mut()
                .ok_or("no Qwen3.5 engine lanes staged")?;
            return run_lane_epoch(
                self.cfg,
                self.weights,
                self.scratch,
                self.kv_cache,
                self.dn_state,
                staged,
                gpu,
                self.tokens,
                rows,
            );
        }
        match epoch.route {
            MeshRoute::Decode => {
                let token = self.tokens[0];
                // `None` (a text conversation) is the plain `forward_scratch`.
                qwen35::forward_scratch_mrope(
                    gpu,
                    self.weights,
                    self.cfg,
                    token,
                    epoch.start_position,
                    self.kv_cache,
                    self.dn_state,
                    self.scratch,
                    self.engine.mrope.as_ref(),
                )
                .map_err(|e| format!("qwen35 decode forward: {e}"))?;
                self.engine.position = epoch.start_position + 1;
                adaptive_downshift(
                    &mut self.engine.kv_adaptive,
                    gpu,
                    self.kv_cache,
                    self.engine.position,
                    "decode",
                )?;
            }
            MeshRoute::Prefill => {
                let Qwen35EngineState {
                    vl_prefill,
                    mrope,
                    kv_adaptive,
                    position,
                    ..
                } = &mut *self.engine;
                match vl_prefill.as_mut() {
                    None => qwen35::forward_prefill_batch_ordinary(
                        gpu,
                        self.weights,
                        self.cfg,
                        self.tokens,
                        epoch.start_position,
                        self.kv_cache,
                        self.dn_state,
                        self.scratch,
                    )
                    .map_err(|e| format!("qwen35 batch prefill: {e}"))?,
                    // Per-token image prompt (MoE, a KV tier without batched
                    // attention, `HIPFIRE_VL_PREFILL=token`), as legacy.
                    Some(VlPrefill {
                        plan: Some(plan),
                        host: Some(host),
                        ..
                    }) => {
                        let dim = self.cfg.dim;
                        for (i, &token) in self.tokens.iter().enumerate() {
                            let pos = epoch.start_position + i;
                            let res = match plan.splice_ranges(pos, 1).first() {
                                Some(c) => qwen35::forward_scratch_embed_mrope(
                                    gpu,
                                    self.weights,
                                    self.cfg,
                                    &host[c.emb_row * dim..(c.emb_row + 1) * dim],
                                    pos,
                                    self.kv_cache,
                                    self.dn_state,
                                    self.scratch,
                                    mrope.as_ref(),
                                ),
                                None => qwen35::forward_scratch_mrope(
                                    gpu,
                                    self.weights,
                                    self.cfg,
                                    token,
                                    pos,
                                    self.kv_cache,
                                    self.dn_state,
                                    self.scratch,
                                    mrope.as_ref(),
                                ),
                            };
                            res.map_err(|e| format!("qwen35 image prefill row {pos}: {e}"))?;
                            *position = pos + 1;
                            adaptive_downshift(
                                kv_adaptive,
                                gpu,
                                self.kv_cache,
                                pos + 1,
                                "prefill",
                            )?;
                        }
                    }
                    // Batched image prompt: the plan and embeddings are in
                    // scope for exactly this forward.
                    Some(vl) => vl.in_scope(self.cfg.dim, || {
                        qwen35::forward_prefill_batch_ordinary(
                            gpu,
                            self.weights,
                            self.cfg,
                            self.tokens,
                            epoch.start_position,
                            self.kv_cache,
                            self.dn_state,
                            self.scratch,
                        )
                        .map_err(|e| format!("qwen35 batch image prefill: {e}"))
                    })?,
                }
                *position = epoch.start_position + self.tokens.len();
            }
            MeshRoute::Verify => {
                return Err("Qwen3.5 mesh bindings do not run verify epochs".into())
            }
        }
        if let Some(head) = self.head {
            if let Some(top1) = head.top1 {
                gpu.argmax_f32_batched(&self.scratch.logits, top1, self.cfg.vocab_size, 1)
                    .map_err(|e| format!("qwen35 mesh head argmax: {e:?}"))?;
            } else {
                gpu.memcpy_dtod_auto(
                    &head.logits.buf,
                    &self.scratch.logits.buf,
                    self.cfg.vocab_size * 4,
                )
                .map_err(|e| format!("qwen35 mesh head logits: {e:?}"))?;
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
        Err("a Qwen3.5 one-owner mesh has no band boundary".into())
    }

    fn apply_rank_marks(&mut self, owner: usize, epoch: &ForwardEpoch) -> Result<()> {
        self.require_prepared(epoch)?;
        if owner != 0 || !self.ran {
            return Err("Qwen3.5 mesh marks before its trunk ran".into());
        }
        if self.lanes.is_none() && self.engine.position != epoch.start_position + epoch.actual_rows
        {
            return Err("Qwen3.5 mesh state did not advance by the epoch's rows".into());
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
            return Err("unknown Qwen3.5 mesh rank".into());
        }
        self.prepared = None;
        self.dn_state
            .reset(gpu)
            .map_err(|e| format!("qwen35 reset_rank dn: {e}"))?;
        self.kv_cache.compact_offset = 0;
        if let Some(ad) = self.engine.kv_adaptive.as_mut() {
            if !ad.is_poisoned() {
                ad.reset_with_cache(gpu, self.kv_cache);
            }
        }
        self.engine.release_vl_prefill(gpu);
        self.engine.clear_checkpoints(gpu);
        self.engine.reset_host_live();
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

impl LaneStateFamily for Qwen35Bundle {
    fn direct_slots(&self) -> Option<&hipfire_runtime::lane_store::DirectSlots> {
        self.engine.pp_lanes.as_ref().map(|lanes| &lanes.slots)
    }

    fn direct_prefill(
        &mut self,
        gpus: &mut Gpus,
        prompts: &[(u64, &[u32], usize)],
    ) -> std::result::Result<Vec<hipfire_runtime::mesh_family::DecodeOut>, LaneTransferError> {
        let scratch = self
            .pp_scratch_set
            .as_ref()
            .ok_or_else(|| LaneTransferError::Refused("qwen35 PP scratch is unavailable".into()))?;
        let lanes = self.engine.pp_lanes.as_mut().ok_or_else(|| {
            LaneTransferError::Refused("qwen35 PP direct lanes are not staged".into())
        })?;
        lanes.prefill_joint(gpus, &self.config, &self.weights, scratch, prompts)
    }

    fn direct_step(
        &mut self,
        gpus: &mut Gpus,
        rows: &[(u64, u32, LanePick)],
    ) -> Result<Vec<hipfire_runtime::mesh_family::DecodeOut>> {
        let scratch = self
            .pp_scratch_set
            .as_ref()
            .ok_or("qwen35 PP scratch is unavailable")?;
        self.engine
            .pp_lanes
            .as_mut()
            .ok_or("qwen35 PP direct lanes are not staged")?
            .step(gpus, &self.config, &self.weights, scratch, rows)
    }

    fn direct_reset(&mut self, gpus: &mut Gpus, tag: u64) -> Result<()> {
        self.engine
            .pp_lanes
            .as_mut()
            .ok_or("qwen35 PP direct lanes are not staged")?
            .release(gpus, &self.config, tag)
    }

    fn lane_slots(&self, _gpu: &mut Gpu, _n: usize) -> Result<LaneSlots> {
        // DescriptorSwap: each lane allocates its own VMM KvCache and DeltaNetState.
        Ok(LaneSlots {
            arenas: Vec::new(),
            lane_capacity: self.kv_cache.context_capacity(),
        })
    }

    fn alloc_lane_state(
        &mut self,
        gpu: &mut Gpu,
        n: usize,
        _slots: &LaneSlots,
        _exact: LaneRowExact,
    ) -> Result<LaneAlloc> {
        if !(2..=64).contains(&n) {
            return Err(format!(
                "qwen35 engine lanes: lane count {n} outside 2..=64"
            ));
        }
        if self.pp_scratch_set.is_some() {
            return Err("qwen35 engine lanes require single-GPU loads".into());
        }
        if self.engine.kv_adaptive.is_some() || self.kv_adaptive.is_some() {
            return Err("qwen35 engine lanes do not support adaptive KV".into());
        }
        if self.weight_lease.is_some() {
            return Err("qwen35 engine lanes do not support shared weight leases".into());
        }
        if !self.kv_cache.uses_vmm_backend() {
            return Err("qwen35 engine lanes require VMM KV".into());
        }
        let format = vmm_format_of(&self.kv_cache)?;
        let shared_check = vmm_executor_supports_weights(gpu, &self.weights, &self.config)
            .and_then(|()| {
                gpu.vmm_flash_decode_plan_nonexact(
                    format,
                    self.config.n_heads,
                    self.config.n_kv_heads,
                    self.config.head_dim,
                    self.kv_cache.max_seq,
                    self.kv_cache.vmm_logical_bound(),
                )
                .map(drop)
                .map_err(|e| format!("VMM executor: {e}"))
            });
        let shared_supported = match shared_check {
            Ok(()) => true,
            Err(why) => {
                eprintln!(
                    "[daemon] qwen35 engine lanes shared epoch unsupported ({why}); exact-only"
                );
                false
            }
        };
        let is_kv_layer: Vec<bool> = self
            .config
            .layer_types
            .iter()
            .map(|t| *t == LayerType::FullAttention)
            .collect();
        let dims = KvDims {
            layers: KvLayers::Mask(is_kv_layer),
            n_kv_heads: self.config.n_kv_heads,
            head_dim: self.config.head_dim,
            max_seq: self.kv_cache.max_seq,
            physical_cap: Some(self.kv_cache.physical_cap),
        };
        let mut lanes: Vec<Qwen35LaneOwner> = Vec::with_capacity(n);
        for _ in 0..n {
            let mut kv = match <KvCache as KvCacheExt>::from_mode_with_backend(
                mode_of(format),
                KvBackend::Vmm,
                KvTarget::Single(gpu),
                &dims,
            ) {
                Ok(kv) => kv,
                Err(e) => {
                    for l in lanes {
                        l.free_gpu(gpu);
                    }
                    return Err(format!("qwen35 engine lane KV alloc: {e}"));
                }
            };
            kv.admitted_tokens = self.kv_cache.admitted_tokens;
            let dn = match DeltaNetState::new_batched_with_carry(
                gpu,
                &self.config,
                self.dn_state.quant,
                1,
                self.dn_state.stream.carry.as_ref().map(|c| c.geometry),
            ) {
                Ok(mut dn) => match dn.stream.bind_recipe(self.dn_state.stream.recipe_id) {
                    Ok(()) => dn,
                    Err(e) => {
                        dn.free_gpu(gpu);
                        let _ = kv.release_vmm_after(gpu, None);
                        for l in lanes {
                            l.free_gpu(gpu);
                        }
                        return Err(format!("qwen35 engine lane DeltaNet recipe: {e}"));
                    }
                },
                Err(e) => {
                    let _ = kv.release_vmm_after(gpu, None);
                    for l in lanes {
                        l.free_gpu(gpu);
                    }
                    return Err(format!("qwen35 engine lane DeltaNet alloc: {e}"));
                }
            };
            lanes.push(Qwen35LaneOwner {
                kv,
                dn,
                checkpoints: Vec::new(),
                user_turn_ckpt: None,
                turn_start_ckpt: None,
                mrope: None,
                media: MediaIdentity::empty(),
            });
        }
        let shared = if shared_supported {
            match SharedLaneScratch::new(gpu, &self.config, &self.kv_cache, n) {
                Ok(s) => Some(s),
                Err(e) => {
                    for l in lanes {
                        l.free_gpu(gpu);
                    }
                    return Err(e);
                }
            }
        } else {
            None
        };
        self.engine.lanes = Some(Qwen35EngineLanes { lanes, shared });
        Ok(LaneAlloc {
            policy: LaneBackingPolicy::DescriptorSwap,
            shared: shared_supported,
        })
    }

    fn free_lane_state(&mut self, gpu: &mut Gpu) {
        if let Some(lanes) = self.engine.lanes.take() {
            lanes.free_gpu(gpu);
        }
        self.engine.free_window_scratch(gpu);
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
        _rows: usize,
        _prompt: &[u32],
        _ran: &[u32],
    ) -> std::result::Result<(), LaneTransferError> {
        // An image conversation's rows past the prompt rotate at
        // `slot + rope_delta`: its phases move with it ([`lane_pos3`]).
        let gpu = device(gpus)?;
        let staged = self
            .engine
            .lanes
            .as_mut()
            .ok_or("no Qwen3.5 engine lanes staged")?;
        let target = staged
            .lanes
            .get_mut(lane)
            .ok_or_else(|| format!("qwen35 lane {lane} out of range"))?;
        // Drain resident work before swapping device owners.
        gpu.hip
            .device_synchronize()
            .map_err(|e| LaneTransferError::Refused(format!("qwen35 park sync: {e}")))?;
        // Free any stale checkpoints held by the free lane before swapping.
        if let Some((_, snap)) = target.turn_start_ckpt.take() {
            snap.free_gpu(gpu);
        }
        for (_, snap) in target.checkpoints.drain(..) {
            snap.free_gpu(gpu);
        }
        target.user_turn_ckpt = None;
        // Zero-copy swap of KV + DeltaNet owners between resident and lane.
        std::mem::swap(&mut self.kv_cache, &mut target.kv);
        std::mem::swap(&mut self.dn_state, &mut target.dn);
        target.checkpoints = std::mem::take(&mut self.engine.checkpoints);
        target.user_turn_ckpt = self.engine.user_turn_ckpt.take();
        target.turn_start_ckpt = self.engine.turn_start_ckpt.take();
        target.mrope = self.engine.mrope.take();
        target.media = std::mem::replace(&mut self.engine.live_media, MediaIdentity::empty());
        // Reset the newly resident (previously free lane's) state.
        self.kv_cache.compact_offset = 0;
        self.dn_state
            .reset(gpu)
            .map_err(|e| LaneTransferError::Transferred(format!("qwen35 park reset: {e}")))?;
        invalidate_resident_graphs(gpu);
        if let Some(shared) = staged.shared.as_mut() {
            for slot in &mut shared.descs_uploaded {
                *slot = None;
            }
        }
        self.engine.reset_host_live();
        Ok(())
    }

    fn keeps_records(&self) -> bool {
        !MeshLanes::windows(self)
    }

    fn runs_windows(&self) -> bool {
        true
    }

    fn exact_window_verify(&self) -> bool {
        true
    }

    fn window_park_position(&self) -> Option<usize> {
        None
    }

    fn turn_start(&self) -> usize {
        self.engine.resident_turn_start
    }

    fn transfer_to_resident(
        &mut self,
        gpus: &mut Gpus,
        lane: usize,
        tokens: &[u32],
        _drafter: Option<&mut dyn Speculator>,
    ) -> std::result::Result<(), LaneTransferError> {
        let gpu = device(gpus)?;
        let lane_pos = self
            .engine
            .lane_store
            .as_ref()
            .ok_or("no Qwen3.5 engine lanes staged")?
            .position(lane);
        let staged = self
            .engine
            .lanes
            .as_mut()
            .ok_or("no Qwen3.5 engine lanes staged")?;
        let src = staged
            .lanes
            .get_mut(lane)
            .ok_or_else(|| format!("qwen35 lane {lane} out of range"))?;
        if src.kv.compact_offset != 0 {
            return Err(LaneTransferError::Refused(
                "compacted lane KV cannot unpark".into(),
            ));
        }
        let keep = tokens.len().min(lane_pos);
        // DeltaNet is non-reversible: if the caller asks for fewer tokens than
        // the lane's committed position, we can only unpark if the lane has a
        // verified checkpoint at `keep`. Check BEFORE swapping so a refusal
        // leaves the resident state intact.
        let restore = if keep < lane_pos {
            let expected_hash = prefix_fingerprint(&tokens[..keep]);
            match select_unpark_restore(
                keep,
                expected_hash,
                src.turn_start_ckpt
                    .as_ref()
                    .map(|(pos, snap)| (*pos, snap.prefix_hash)),
                src.checkpoints
                    .iter()
                    .map(|(pos, snap)| (*pos, snap.prefix_hash)),
            ) {
                Some(restore) => restore,
                None => {
                    return Err(LaneTransferError::Refused(format!(
                        "qwen35 lane {lane} at {lane_pos} has no DeltaNet checkpoint at {keep}"
                    )));
                }
            }
        } else {
            UnparkRestore::None
        };
        gpu.hip
            .device_synchronize()
            .map_err(|e| LaneTransferError::Refused(format!("qwen35 unpark sync: {e}")))?;
        // Free resident checkpoints before swapping (disjoint field borrows from `src`).
        if let Some((_, snap)) = self.engine.turn_start_ckpt.take() {
            snap.free_gpu(gpu);
        }
        for (_, snap) in self.engine.checkpoints.drain(..) {
            snap.free_gpu(gpu);
        }
        self.engine.user_turn_ckpt = None;
        std::mem::swap(&mut self.kv_cache, &mut src.kv);
        std::mem::swap(&mut self.dn_state, &mut src.dn);
        self.engine.checkpoints = std::mem::take(&mut src.checkpoints);
        self.engine.user_turn_ckpt = src.user_turn_ckpt.take();
        self.engine.turn_start_ckpt = src.turn_start_ckpt.take();
        match restore {
            UnparkRestore::None => {}
            UnparkRestore::TurnStart => {
                if let Some((_, snap)) = self.engine.turn_start_ckpt.take() {
                    let res = snap.restore_to(&mut self.dn_state, gpu);
                    snap.free_gpu(gpu);
                    res.map_err(|e| {
                        LaneTransferError::Transferred(format!(
                            "qwen35 unpark turn-start checkpoint restore: {e}"
                        ))
                    })?;
                }
                let mut kept = Vec::new();
                for (pos, snap) in self.engine.checkpoints.drain(..) {
                    if pos <= keep {
                        kept.push((pos, snap));
                    } else {
                        snap.free_gpu(gpu);
                    }
                }
                self.engine.checkpoints = kept;
                if self
                    .engine
                    .user_turn_ckpt
                    .is_some_and(|pin| self.engine.checkpoints.iter().all(|(p, _)| *p != pin))
                {
                    self.engine.user_turn_ckpt = None;
                }
            }
            UnparkRestore::Ring(idx) => {
                self.engine.checkpoints[idx]
                    .1
                    .restore_to(&mut self.dn_state, gpu)
                    .map_err(|e| {
                        LaneTransferError::Transferred(format!(
                            "qwen35 unpark checkpoint restore: {e}"
                        ))
                    })?;
                for (_, snap) in self.engine.checkpoints.drain(idx + 1..) {
                    snap.free_gpu(gpu);
                }
                if let Some((_, snap)) = self.engine.turn_start_ckpt.take() {
                    snap.free_gpu(gpu);
                }
                if self
                    .engine
                    .user_turn_ckpt
                    .is_some_and(|pin| self.engine.checkpoints.iter().all(|(p, _)| *p != pin))
                {
                    self.engine.user_turn_ckpt = None;
                }
            }
        }
        // Reset the swapped-out lane so it is clean when freed.
        src.kv.compact_offset = 0;
        src.dn.reset(gpu).map_err(|e| {
            LaneTransferError::Transferred(format!("qwen35 unpark lane reset: {e}"))
        })?;
        self.engine.position = keep;
        self.engine.live_tokens.clear();
        self.engine.live_tokens.extend_from_slice(&tokens[..keep]);
        // The images of the kept rows: an image turn may continue them as a
        // pure extension, whose phases its prompt plans again.
        self.engine.live_media =
            std::mem::replace(&mut src.media, MediaIdentity::empty()).truncate_to(keep);
        src.mrope = None;
        self.engine.mrope = None;
        self.engine.resident_turn_start = 0;
        self.engine.chunk_max = None;
        invalidate_resident_graphs(gpu);
        if let Some(shared) = staged.shared.as_mut() {
            for slot in &mut shared.descs_uploaded {
                *slot = None;
            }
        }
        Ok(())
    }

    fn swap_window_lane(&mut self, _lane: usize, _position: usize) -> &mut dyn SpecTarget {
        // Drafts read shared weights and only mutate their own lane state.
        self
    }

    fn verify_lanes(
        &mut self,
        _gpu: &mut Gpu,
        _tokens: &[u32],
        _rows: &LaneRows<'_>,
        _picks: &mut Vec<u32>,
    ) -> Result<()> {
        Err("qwen35 window lanes require own-window verification".into())
    }
    fn verify_window_lanes(
        &mut self,
        gpu: &mut Gpu,
        tokens: &[u32],
        rows: &LaneRows<'_>,
        picks: &mut Vec<u32>,
        drafters: &mut [&mut dyn LaneDrafter],
    ) -> Result<()> {
        picks.clear();
        if !matches!(rows.capture, LaneCapture::Own) {
            return Err("qwen35 window lanes require own-state capture".into());
        }
        if tokens.len() != rows.positions.len() {
            return Err("qwen35 window token and position rows differ".into());
        }
        let row_slots = rows
            .row_slot
            .ok_or("qwen35 window rows have no lane slots")?;
        let blocks = split_lane_blocks(row_slots, rows.positions)?;
        if blocks.is_empty() || blocks.len() != drafters.len() {
            return Err(format!(
                "qwen35 window blocks ({}) differ from drafters ({})",
                blocks.len(),
                drafters.len()
            ));
        }
        let staged_lanes = self
            .engine
            .lanes
            .as_ref()
            .ok_or("qwen35 window verify without staged lanes")?
            .lanes
            .len();
        let mut seen = [false; 64];
        for block in &blocks {
            if block.lane >= staged_lanes || seen[block.lane] {
                return Err(format!(
                    "qwen35 window lane {} is invalid or repeated",
                    block.lane
                ));
            }
            seen[block.lane] = true;
        }

        let dflash_epoch = drafters.iter_mut().all(|drafter| {
            drafter
                .as_any_mut()
                .is_some_and(|any| any.is::<DflashWindowDrafter>())
        });
        let mtp_epoch = drafters.iter_mut().all(|drafter| {
            drafter
                .as_any_mut()
                .is_some_and(|any| any.is::<MtpWindowDrafter>())
        });
        if !dflash_epoch && !mtp_epoch {
            return Err("qwen35 window epoch mixes or contains unsupported drafter kinds".into());
        }

        let weights = &self.weights;
        let config = &self.config;
        let trunk_scratch = &self.scratch;
        if dflash_epoch {
            let mut typed = Vec::with_capacity(drafters.len());
            for drafter in drafters.iter_mut() {
                let any = drafter
                    .as_any_mut()
                    .ok_or("qwen35 DFlash window drafter has no Any view")?;
                typed.push(
                    any.downcast_mut::<DflashWindowDrafter>()
                        .ok_or("qwen35 window epoch mixes DFlash and MTP drafters")?,
                );
            }
            let rows_per_lane = typed
                .iter()
                .map(|drafter| drafter.max_drafts().saturating_add(1))
                .max()
                .unwrap_or(1);
            self.engine
                .ensure_dflash_window_scratch(gpu, weights, config, rows_per_lane)?;
            for (block, drafter) in blocks.iter().zip(&typed) {
                let state = drafter
                    .state
                    .as_ref()
                    .ok_or("qwen35 DFlash window lane is not parked")?;
                let draft = drafter
                    .draft
                    .as_ref()
                    .ok_or("qwen35 DFlash window has no draft")?;
                if state.position != block.position
                    || draft.position != block.position
                    || draft.verify_tokens.as_slice() != &tokens[block.start..block.end]
                {
                    return Err(format!(
                        "qwen35 DFlash lane {} verify block mismatch",
                        block.lane
                    ));
                }
            }
            let engine = &mut self.engine;
            let staged = engine
                .lanes
                .as_mut()
                .ok_or("qwen35 DFlash verify without staged lanes")?;
            let cb = engine
                .dflash_window_scratch
                .as_mut()
                .ok_or("qwen35 DFlash verify scratch was not initialized")?;
            let mut owners: Vec<_> = staged.lanes.iter_mut().map(Some).collect();
            let mut verify_lanes = Vec::with_capacity(blocks.len());
            for (block, drafter) in blocks.iter().zip(typed.iter_mut()) {
                let owner = owners
                    .get_mut(block.lane)
                    .and_then(Option::take)
                    .ok_or("qwen35 DFlash window lane owner is unavailable")?;
                let end = block
                    .position
                    .checked_add(block.end - block.start)
                    .ok_or("qwen35 DFlash window position overflow")?;
                provision_lane_kv(gpu, &mut owner.kv, end)?;
                let state = drafter
                    .state
                    .as_mut()
                    .ok_or("qwen35 DFlash window lane is not parked")?;
                let draft = drafter
                    .draft
                    .as_ref()
                    .ok_or("qwen35 DFlash window has no draft")?;
                verify_lanes.push(DflashCbVerifyLane {
                    kv_cache: &mut owner.kv,
                    dn_state: &mut owner.dn,
                    state,
                    draft,
                });
            }
            dflash_cb::dflash_cb_verify(gpu, weights, config, trunk_scratch, cb, &mut verify_lanes)
                .map_err(|e| format!("qwen35 DFlash window verify: {e}"))?;
            return Ok(());
        }

        let mut typed = Vec::with_capacity(drafters.len());
        for drafter in drafters.iter_mut() {
            let any = drafter
                .as_any_mut()
                .ok_or("qwen35 MTP window drafter has no Any view")?;
            typed.push(
                any.downcast_mut::<MtpWindowDrafter>()
                    .ok_or("qwen35 window epoch mixes DFlash and MTP drafters")?,
            );
        }
        let rows_per_lane = typed
            .iter()
            .map(|drafter| drafter.max_drafts().saturating_add(1))
            .max()
            .unwrap_or(1);
        self.engine
            .ensure_mtp_window_scratch(gpu, config, rows_per_lane)?;
        for (block, drafter) in blocks.iter().zip(&typed) {
            let state = drafter
                .state
                .as_ref()
                .ok_or("qwen35 MTP window lane is not parked")?;
            let draft = drafter
                .draft
                .as_ref()
                .ok_or("qwen35 MTP window has no draft")?;
            let actual = &tokens[block.start..block.end];
            if drafter.position != block.position
                || state.prev_hidden_pos != block.position.checked_sub(1)
                || actual.len() != draft.candidates.len().saturating_add(1)
                || actual.first() != Some(&draft.last_committed)
                || actual.get(1..) != Some(draft.candidates.as_slice())
            {
                return Err(format!(
                    "qwen35 MTP lane {} verify block mismatch",
                    block.lane
                ));
            }
        }
        let engine = &mut self.engine;
        let staged = engine
            .lanes
            .as_mut()
            .ok_or("qwen35 MTP verify without staged lanes")?;
        let cb = engine
            .mtp_window_scratch
            .as_ref()
            .ok_or("qwen35 MTP verify scratch was not initialized")?;
        let mut owners: Vec<_> = staged.lanes.iter_mut().map(Some).collect();
        let mut verify_lanes = Vec::with_capacity(blocks.len());
        for (block, drafter) in blocks.iter().zip(typed.iter_mut()) {
            let owner = owners
                .get_mut(block.lane)
                .and_then(Option::take)
                .ok_or("qwen35 MTP window lane owner is unavailable")?;
            let end = block
                .position
                .checked_add(block.end - block.start)
                .ok_or("qwen35 MTP window position overflow")?;
            provision_lane_kv(gpu, &mut owner.kv, end)?;
            let state = drafter
                .state
                .as_mut()
                .ok_or("qwen35 MTP window lane is not parked")?;
            let draft = drafter
                .draft
                .as_ref()
                .ok_or("qwen35 MTP window has no draft")?;
            verify_lanes.push(MtpCbVerifyLane {
                kv_cache: &mut owner.kv,
                dn_state: &mut owner.dn,
                state,
                draft,
                eos_token_id: config.eos_token,
            });
        }
        let verified =
            mtp_cb::mtp_cb_verify(gpu, weights, config, trunk_scratch, cb, &mut verify_lanes)
                .map_err(|e| format!("qwen35 MTP window verify: {e}"))?;
        drop(verify_lanes);
        if verified.len() != typed.len() {
            return Err("qwen35 MTP verify returned a different lane count".into());
        }
        for (drafter, result) in typed.into_iter().zip(verified) {
            drafter.verified = Some(result);
        }
        Ok(())
    }

    fn accept_window(
        &mut self,
        gpu: &mut Gpu,
        lane: usize,
        drafter: &mut dyn LaneDrafter,
        block: &[u32],
    ) -> Result<GreedyAccept> {
        if let Some(window) = drafter
            .as_any_mut()
            .and_then(|any| any.downcast_mut::<DflashWindowDrafter>())
        {
            let staged = self
                .engine
                .lanes
                .as_mut()
                .ok_or("qwen35 DFlash accept without staged lanes")?;
            let owner = staged
                .lanes
                .get_mut(lane)
                .ok_or_else(|| format!("qwen35 DFlash lane {lane} out of range"))?;
            let state = window
                .state
                .as_mut()
                .ok_or("qwen35 DFlash window lane is not parked")?;
            let draft = window
                .draft
                .take()
                .ok_or("qwen35 DFlash window has no draft")?;
            if draft.position != state.position
                || draft.verify_tokens.as_slice() != block
                || !state.verified
            {
                return Err("qwen35 DFlash accepted block differs from verified window".into());
            }
            let verified = DflashVerifyOutput {
                argmax_per_pos: std::mem::take(&mut state.picks),
                logits_per_pos: Vec::new(),
            };
            let result = {
                let mut target = DflashTargetParts {
                    weights: &self.weights,
                    config: &self.config,
                    kv_cache: &mut owner.kv,
                    dn_state: &mut owner.dn,
                    scratch: &self.scratch,
                };
                speculative::dflash_greedy_accept_commit_parts(
                    gpu,
                    &mut target,
                    &mut state.df,
                    &draft,
                    &verified,
                )
                .map_err(|e| format!("qwen35 DFlash window accept: {e}"))?
            };
            if result.committed.first() != Some(&draft.seed) {
                return Err("qwen35 DFlash accept did not retain the window seed".into());
            }
            let accepted = result.accepted;
            let committed: Vec<u32> = result.committed.into_iter().skip(1).collect();
            if committed.len() != accepted.saturating_add(1) {
                return Err("qwen35 DFlash commit length differs from accepted drafts".into());
            }
            let next_position = state
                .position
                .checked_add(committed.len())
                .ok_or("qwen35 DFlash committed position overflow")?;
            state.last_history_len = window.history.len();
            window.history.extend_from_slice(&committed);
            state.last_emit.clear();
            state.last_emit.extend_from_slice(&committed);
            state.last_window = Some(DflashWindowMark {
                position: draft.position,
                seed: draft.seed,
                target_hidden: draft.thlog_mark,
            });
            state.position = next_position;
            state.max_emit = 0;
            state.verified = false;
            state.picks.clear();
            return Ok(GreedyAccept {
                committed,
                accepted,
                hit_eos: false,
            });
        }
        let window = drafter
            .as_any_mut()
            .and_then(|any| any.downcast_mut::<MtpWindowDrafter>())
            .ok_or("qwen35 window accept received an unsupported drafter")?;
        let staged = self
            .engine
            .lanes
            .as_mut()
            .ok_or("qwen35 MTP accept without staged lanes")?;
        let owner = staged
            .lanes
            .get_mut(lane)
            .ok_or_else(|| format!("qwen35 MTP lane {lane} out of range"))?;
        let draft = window
            .draft
            .take()
            .ok_or("qwen35 MTP window has no draft")?;
        if draft.cur_pos != window.position
            || block.len() != draft.candidates.len().saturating_add(1)
            || block.first() != Some(&draft.last_committed)
            || block.get(1..) != Some(draft.candidates.as_slice())
        {
            return Err("qwen35 MTP accepted block differs from drafted window".into());
        }
        let verified = window
            .verified
            .take()
            .ok_or("qwen35 MTP window was not verified")?;
        let result = match verified {
            MtpCbVerified::Done(result) => result,
            MtpCbVerified::Pending => {
                let state = window
                    .state
                    .as_mut()
                    .ok_or("qwen35 MTP window lane is not parked")?;
                let mut lane = MtpCbVerifyLane {
                    kv_cache: &mut owner.kv,
                    dn_state: &mut owner.dn,
                    state,
                    draft: &draft,
                    eos_token_id: self.config.eos_token,
                };
                mtp_cb::mtp_cb_accept(gpu, &self.weights, &self.config, &self.scratch, &mut lane)
                    .map_err(|e| format!("qwen35 MTP window accept: {e}"))?
            }
        };
        let accepted = mtp_result_to_greedy(result)?;
        window.position = window
            .position
            .checked_add(accepted.committed.len())
            .ok_or("qwen35 MTP committed position overflow")?;
        window.history.extend_from_slice(&accepted.committed);
        Ok(accepted)
    }
}

fn qwen35_ffn_op_kind(num_experts: usize) -> OpKind {
    if num_experts > 0 {
        OpKind::Moe
    } else {
        OpKind::GatedMlp
    }
}

impl MeshFamily for Qwen35Bundle {
    fn step_graph(&self, head: bool, top1: bool) -> Result<StepGraph> {
        hipfire_runtime::mesh_family::dense_kv_step_graph(
            "Qwen35",
            self.config.n_layers,
            self.config.dim,
            self.config.n_kv_heads * self.config.head_dim,
            self.config.vocab_size,
            qwen35_ffn_op_kind(self.config.num_experts),
            head,
            top1,
        )
    }

    fn manifest(&self) -> (&[WeightEntry], &[StateEntry]) {
        (&[], &self.engine.mesh_state)
    }

    fn n_layers(&self) -> usize {
        self.config.n_layers
    }

    fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    fn admit(&self, gpus: &Gpus) -> Result<()> {
        if let Some(pp_scratch) = self.pp_scratch_set.as_ref() {
            if self.engine.pp_lanes.is_some() && gpus.devices.len() == pp_scratch.per_device.len() {
                return Ok(());
            }
            return Err("Qwen3.5 pipeline parallel keeps the legacy loop".into());
        }
        match gpus.devices.len() {
            1 => Ok(()),
            n => Err(format!(
                "a Qwen3.5 engine load runs on one device, not {n} devices"
            )),
        }
    }

    fn position(&self) -> usize {
        self.engine.position
    }

    fn begin_prompt(&mut self, gpus: &mut Gpus, prompt: &[u32], reused: usize) -> Result<()> {
        if reused > 0 && self.engine.live_has_media() {
            return Err(
                "qwen35 prefill: a text prompt cannot continue an image conversation".into(),
            );
        }
        self.engine.release_vl_prefill(device(gpus)?);
        self.begin_resident(gpus, prompt, reused)?;
        self.engine.live_media = MediaIdentity::empty();
        self.engine.mrope = None;
        Ok(())
    }

    fn begin_multimodal_prompt(
        &mut self,
        gpus: &mut Gpus,
        prompt: &[u32],
        reused: usize,
        media: Option<PrefillMedia>,
    ) -> Result<()> {
        let Some(media) = media else {
            return self.begin_prompt(gpus, prompt, reused);
        };
        match self.plan_image(gpus, prompt, reused, &media) {
            Ok(image) => {
                let PrefillMedia {
                    visual_embeds,
                    identity,
                    ..
                } = media;
                self.begin_image(gpus, prompt, reused, image, visual_embeds, identity)
            }
            Err(error) => {
                if let Some(gpu) = gpus.devices.first_mut() {
                    media.free_gpu(gpu);
                }
                Err(error)
            }
        }
    }

    fn next_prompt_rows(
        &mut self,
        gpus: &mut Gpus,
        prompt: &[u32],
        _limit: usize,
    ) -> Result<usize> {
        let gpu = device(gpus)?;
        let pos = self.engine.position;
        let remaining = prompt.len().saturating_sub(pos);
        if remaining == 0 {
            return Ok(0);
        }
        let chunk_max = self
            .engine
            .chunk_max
            .unwrap_or_else(|| qwen35::prefill_max_batch(gpu));
        // An image prompt cuts its chunks as legacy VL: the exact planner never
        // leaves the singleton tail the batched entry hands to the per-token
        // fallback; no DeltaNet checkpoints (an image turn only ever
        // continues as a pure extension). The per-token route runs one row
        // per epoch, so the driver polls a cancel before every row (legacy).
        if let Some(vl) = &self.engine.vl_prefill {
            return if vl.host.is_some() {
                Ok(1)
            } else {
                qwen35::prefill::next_exact_prefill_chunk_len(remaining, chunk_max).ok_or_else(
                    || {
                        format!(
                            "qwen35 image prefill: cannot split {remaining} rows under {chunk_max}"
                        )
                    },
                )
            };
        }
        // Ignore scheduler row limits: DeltaNet Q8 requant cadence depends on
        // the exact ordinary chunk cuts (same invariant as legacy `ar.rs`).
        let first = qwen35::prefill::ordinary_serve_prefill_chunk_len(remaining, chunk_max)
            .unwrap_or(remaining.min(chunk_max).max(1));
        let ceiling = crate::npu_trunk::outer_chunk_rows(&self.scratch, chunk_max, pos, remaining);
        let outer = qwen35::prefill::ordinary_serve_prefill_chunk_len(remaining, ceiling)
            .unwrap_or(remaining.min(ceiling).max(1));
        let mut turn = TurnCheckpoint {
            boundary: self.engine.turn_boundary,
            pin: self.engine.user_turn_ckpt,
        };
        let ckpt_max = self.engine.ckpt_max.max(1);
        speculative::take_turn_checkpoint_before_chunk(
            &mut self.engine.checkpoints,
            &self.dn_state,
            &self.kv_cache,
            gpu,
            pos,
            first,
            ckpt_max,
            &mut turn,
            (&prompt[..pos], &[][..]),
        );
        self.engine.user_turn_ckpt = turn.pin;
        Ok(outer)
    }

    fn prompt_rows_done(&mut self, gpus: &mut Gpus, prompt: &[u32], end: usize) -> Result<()> {
        let gpu = device(gpus)?;
        adaptive_downshift(
            &mut self.engine.kv_adaptive,
            gpu,
            &mut self.kv_cache,
            end,
            "prefill",
        )?;
        if let Some(vl) = &self.engine.vl_prefill {
            if end == prompt.len() {
                // The batched image prompt ends ordinary prefill with one
                // seal; the per-token route takes none (both as legacy).
                if vl.host.is_none() {
                    self.dn_state
                        .seal_streams(gpu, end)
                        .map_err(|e| format!("qwen35 engine image prefill seal: {e}"))?;
                }
                self.engine.release_vl_prefill(gpu);
                self.engine.chunk_max = None;
                self.engine.turn_boundary = None;
            }
            return Ok(());
        }
        let mut turn = TurnCheckpoint {
            boundary: self.engine.turn_boundary,
            pin: self.engine.user_turn_ckpt,
        };
        let ckpt_interval = self.engine.ckpt_interval.max(1);
        let ckpt_max = self.engine.ckpt_max.max(1);
        crate::npu_trunk::take_pair_checkpoint(
            &self.scratch,
            &mut self.engine.checkpoints,
            &self.dn_state,
            &self.kv_cache,
            gpu,
            ckpt_interval,
            ckpt_max,
            &mut turn,
            end,
            (&prompt[..end], &[][..]),
        );
        self.engine.user_turn_ckpt = turn.pin;
        speculative::take_turn_checkpoint(
            &mut self.engine.checkpoints,
            &self.dn_state,
            &self.kv_cache,
            gpu,
            end,
            ckpt_interval,
            ckpt_max,
            turn,
            (&prompt[..end], &[][..]),
        );
        if end == prompt.len() {
            // Single prefill -> decode fence at actual prompt end (never per chunk).
            self.dn_state
                .seal_streams(gpu, end)
                .map_err(|e| format!("qwen35 engine prefill seal: {e}"))?;
            self.engine.chunk_max = None;
            self.engine.turn_boundary = None;
        }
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
            return Err("a Qwen3.5 decode epoch takes its token from the host".into());
        }
        run(&mut Qwen35EngineBindings {
            cfg: &self.config,
            weights: &self.weights,
            scratch: &self.scratch,
            kv_cache: &mut self.kv_cache,
            dn_state: &mut self.dn_state,
            engine: &mut self.engine,
            tokens: input.tokens,
            head: input.head,
            lanes: input.lanes,
            prepared: None,
            ran: false,
        })
    }

    fn mesh_lanes(&mut self) -> Option<&mut dyn MeshLanes> {
        (self.engine.lane_store.is_some() || self.engine.pp_lanes.is_some())
            .then_some(self as &mut dyn MeshLanes)
    }
}

impl Qwen35Bundle {
    /// Resident half of a prompt begin, text or image: reset or continue KV
    /// and DeltaNet at `reused`, and plan the outer chunk ceiling.
    fn begin_resident(&mut self, gpus: &mut Gpus, prompt: &[u32], reused: usize) -> Result<()> {
        if prompt.is_empty() || reused >= prompt.len() {
            return Err(format!(
                "qwen35 prefill: reusing {reused} of {} prompt tokens leaves nothing to compute",
                prompt.len()
            ));
        }
        let gpu = device(gpus)?;
        if reused == 0 {
            self.dn_state
                .reset(gpu)
                .map_err(|e| format!("qwen35 cold DeltaNet reset: {e}"))?;
            self.kv_cache.compact_offset = 0;
            if let Some(ad) = self.engine.kv_adaptive.as_mut() {
                if !ad.is_poisoned() {
                    ad.reset_with_cache(gpu, &mut self.kv_cache);
                }
            }
            self.engine.clear_checkpoints(gpu);
            self.engine.position = 0;
            self.engine.live_tokens.clear();
            self.engine.resident_turn_start = 0;
        } else if self.kv_cache.compact_offset != 0 {
            return Err("qwen35 prefill: cannot reuse compacted KV".into());
        } else if reused == self.engine.live_tokens.len()
            && reused == self.engine.position
            && self.engine.live_tokens[..reused] == prompt[..reused]
        {
            self.engine.resident_turn_start = reused;
        } else if let Some(idx) = self.engine.checkpoints.iter().rposition(|(pos, snap)| {
            *pos == reused
                && (snap.prefix_hash == 0
                    || snap.prefix_hash == prefix_fingerprint(&prompt[..reused]))
        }) {
            self.engine.checkpoints[idx]
                .1
                .restore_to(&mut self.dn_state, gpu)
                .map_err(|e| format!("qwen35 checkpoint restore at {reused}: {e}"))?;
            for (_, snap) in self.engine.checkpoints.drain(idx + 1..) {
                snap.free_gpu(gpu);
            }
            if self
                .engine
                .user_turn_ckpt
                .is_some_and(|pin| self.engine.checkpoints.iter().all(|(p, _)| *p != pin))
            {
                self.engine.user_turn_ckpt = None;
            }
            self.engine.live_tokens.truncate(reused);
            self.engine.position = reused;
            self.engine.resident_turn_start = reused;
            eprintln!(
                "[qwen-cache resume] engine rewound to checkpoint pos={reused} (rendered_len={}) — replaying {} tokens",
                prompt.len(),
                prompt.len() - reused,
            );
        } else {
            return Err(format!(
                "qwen35 prefill: cannot reuse {reused} tokens from resident state at {}",
                self.engine.position
            ));
        }

        // When concurrent lanes are staged and this turn continues from a
        // committed prefix, snapshot DeltaNet at `resident_turn_start` before
        // advancing so a mid-prefill or mid-decode cancel can rewind cleanly
        // back to the prior turn when the lane record is unparked.
        if let Some((_, old)) = self.engine.turn_start_ckpt.take() {
            old.free_gpu(gpu);
        }
        if self.engine.lanes.is_some() && self.engine.resident_turn_start > 0 {
            let mark = self.engine.resident_turn_start;
            let mut snap = DeltaNetSnapshot::new_for(gpu, &self.dn_state)
                .map_err(|e| format!("qwen35 turn-start snapshot alloc at {mark}: {e}"))?;
            if let Err(e) = snap.save_from(&self.dn_state, gpu) {
                snap.free_gpu(gpu);
                return Err(format!("qwen35 turn-start snapshot save at {mark}: {e}"));
            }
            snap.prefix_hash = prefix_fingerprint(&prompt[..mark]);
            self.engine.turn_start_ckpt = Some((mark, snap));
        }

        // Compute the prompt's outer chunk ceiling once, identical to legacy `ar.rs`.
        let chunk_max = if self.engine.kv_adaptive.is_some() {
            qwen35::PREFILL_MAX_BATCH
        } else {
            let deduction =
                qwen35::prefill::request_kv_growth_deduction(gpu, &self.kv_cache, prompt.len());
            match qwen35::prefill::ordinary_prefill_chunk_limit_deducting(
                gpu,
                &self.weights,
                &self.config,
                &self.dn_state,
                &self.kv_cache,
                Some(&self.scratch),
                deduction,
            ) {
                Ok(limit) => limit,
                Err(e) => {
                    eprintln!(
                        "qwen35 engine prefill: chunk-limit query failed ({e}); keeping legacy ceiling"
                    );
                    qwen35::prefill_max_batch(gpu)
                }
            }
        };
        self.engine.chunk_max = Some(chunk_max);
        Ok(())
    }

    /// Check an image prompt and build its prefill plan, before any state
    /// changes: the reuse is a pure extension of the live conversation, the
    /// phases cover the whole prompt from slot 0, and the route is chosen
    /// (batched chunks as legacy, else per token).
    fn plan_image(
        &self,
        gpus: &mut Gpus,
        prompt: &[u32],
        reused: usize,
        media: &PrefillMedia,
    ) -> Result<ImagePlan> {
        if reused > 0
            && reused
                != self.engine.plan_media_reuse(
                    prompt,
                    &media.identity,
                    self.kv_cache.compact_offset,
                )
        {
            return Err(format!(
                "qwen35 image prefill: cannot reuse {reused} tokens of the live conversation"
            ));
        }
        let phases = media
            .plan
            .mrope()
            .ok_or("qwen35 image prefill: the prompt carries no M-RoPE phases")?;
        if media.plan.prompt_start() != 0
            || media.plan.prompt_end() != prompt.len()
            || phases.base != 0
            || phases.positions.len() != prompt.len()
            || phases.section != self.config.mrope_section
        {
            return Err(format!(
                "qwen35 image prefill: phases for {} rows (section {:?}) do not cover the {}-row prompt (section {:?})",
                phases.positions.len(),
                phases.section,
                prompt.len(),
                self.config.mrope_section
            ));
        }
        let mrope = MropeCtx::new(&self.config, 0, phases.positions.clone(), phases.rope_delta);
        let spans = media
            .plan
            .spans()
            .iter()
            .map(|s| vl_prefill::ImageSpan {
                slot_start: s.slot_start,
                len: s.len,
                emb_row_start: s.emb_row_start,
            })
            .collect();
        let plan = VlPlan::new(spans, 0, prompt.len(), Some(mrope.clone()))?;
        let rows = media
            .visual_embeds
            .as_ref()
            .map_or(0, |t| t.numel() / self.config.dim);
        if plan.embed_rows_needed() > rows {
            return Err(format!(
                "qwen35 image prefill: spans address {} embedding rows but {rows} exist",
                plan.embed_rows_needed()
            ));
        }
        let gpu = device(gpus)?;
        let token_forced = hipfire_config::developer_var("HIPFIRE_VL_PREFILL")
            .is_ok_and(|v| v.trim().eq_ignore_ascii_case("token"));
        let route = if token_forced {
            Err("HIPFIRE_VL_PREFILL=token".to_string())
        } else if prompt.len() - reused < 2 {
            Err("prompt below the 2-row batch minimum".to_string())
        } else {
            vl_prefill::vl_batched_prefill_admitted(
                gpu,
                &self.weights,
                &self.config,
                &self.kv_cache,
                &self.dn_state,
            )
        };
        match &route {
            Ok(()) => eprintln!("[engine/vl] prefill: batched"),
            Err(why) => eprintln!("[engine/vl] prefill: per-token ({why})"),
        }
        Ok(ImagePlan {
            plan,
            mrope,
            batched: route.is_ok(),
        })
    }

    /// Begin the resident state for a checked image prompt and keep its
    /// prefill inputs until its last rows ran. Frees `embeds` on error.
    fn begin_image(
        &mut self,
        gpus: &mut Gpus,
        prompt: &[u32],
        reused: usize,
        image: ImagePlan,
        embeds: Option<GpuTensor>,
        identity: MediaIdentity,
    ) -> Result<()> {
        let free = |gpus: &mut Gpus, embeds: Option<GpuTensor>| {
            if let (Some(t), Some(gpu)) = (embeds, gpus.devices.first_mut()) {
                let _ = gpu.free_tensor(t);
            }
        };
        if let Err(error) = device(gpus)
            .map(|gpu| self.engine.release_vl_prefill(gpu))
            .and_then(|()| self.begin_resident(gpus, prompt, reused))
        {
            free(gpus, embeds);
            return Err(error);
        }
        let (embeds, host) = if image.batched {
            (embeds, None)
        } else {
            let host = match embeds.as_ref().map(|t| gpus.devices[0].download_f32(t)) {
                None => Vec::new(),
                Some(Ok(rows)) => rows,
                Some(Err(e)) => {
                    free(gpus, embeds);
                    return Err(format!("qwen35 image prefill: embedding download: {e:?}"));
                }
            };
            free(gpus, embeds);
            (None, Some(host))
        };
        self.engine.vl_prefill = Some(VlPrefill {
            plan: Some(image.plan),
            embeds,
            host,
        });
        self.engine.live_media = identity;
        self.engine.mrope = Some(image.mrope);
        Ok(())
    }
}

/// A checked image prompt ([`Qwen35Bundle::plan_image`]).
struct ImagePlan {
    plan: VlPlan,
    mrope: MropeCtx,
    batched: bool,
}

/// Qwen3.5-VL (arch 5 and 6) on the shared vision seam: framed
/// `<|vision_start|><|image_pad|>…<|vision_end|>` images, 3D M-RoPE, and the
/// `hipfire-arch-qwen35-vl` tower (with the optional VCN decode).
impl VisionEncoder for Qwen35Bundle {
    fn spec(&self) -> VisionPlaceholderSpec {
        let [start, pad, end] = self
            .engine
            .vision_tokens
            .expect("vision_encoder() exists only with the vision tokens");
        VisionPlaceholderSpec::Framed {
            start_token: Some(start),
            pad_token: pad,
            end_token: Some(end),
        }
    }

    fn probe(&self, payload: &ImagePayload) -> std::result::Result<VisionGeometry, String> {
        let cfg = self.vision_config.as_ref().ok_or("no vision tower")?;
        let (img_h, img_w) = vl_image::preprocessed_dims(
            payload.height as usize,
            payload.width as usize,
            cfg.patch_size,
            cfg.spatial_merge_size,
        )?;
        let (grid_h, grid_w) = (img_h / cfg.patch_size, img_w / cfg.patch_size);
        let n_visual_tokens = grid_h * grid_w / (cfg.spatial_merge_size * cfg.spatial_merge_size);
        if n_visual_tokens == 0 {
            return Err("an image produced no visual tokens".into());
        }
        Ok(VisionGeometry {
            n_visual_tokens,
            grid_h,
            grid_w,
            tiles: None,
        })
    }

    fn encode(
        &self,
        gpu: &mut Gpu,
        payload: &ImagePayload,
        sole_image: bool,
        abort: &dyn Fn() -> bool,
    ) -> std::result::Result<Option<GpuTensor>, VisionEncodeError> {
        let (Some(cfg), Some(weights)) = (&self.vision_config, &self.vision_weights) else {
            return Err(VisionEncodeError::Device("no vision tower".into()));
        };
        let (img_h, img_w) = vl_image::preprocessed_dims(
            payload.height as usize,
            payload.width as usize,
            cfg.patch_size,
            cfg.spatial_merge_size,
        )
        .map_err(VisionEncodeError::Validation)?;
        // VCN decode only for the sole image a request encodes, as legacy.
        let rows = match qwen35_vl::encode_image(
            gpu,
            weights,
            cfg,
            &payload.bytes,
            img_h,
            img_w,
            sole_image,
            abort,
        ) {
            Ok(Some(rows)) => rows,
            Ok(None) => return Ok(None),
            Err(qwen35_vl::EncodeFail::Request(e)) => return Err(VisionEncodeError::Validation(e)),
            Err(qwen35_vl::EncodeFail::Forward(phase, e)) => {
                return Err(VisionEncodeError::Device(format!("{phase}: {e}")))
            }
            Err(qwen35_vl::EncodeFail::TerminalSync(msg)) => {
                return Err(VisionEncodeError::TerminalSync(msg))
            }
        };
        let dim = self.config.dim;
        gpu.upload_f32(&rows, &[rows.len() / dim, dim])
            .map(Some)
            .map_err(|e| VisionEncodeError::Device(format!("visual embedding upload: {e:?}")))
    }

    fn max_images(&self) -> usize {
        usize::MAX
    }

    fn mrope_section(&self) -> Option<[usize; 3]> {
        Some(self.config.mrope_section)
    }

    fn spatial_merge_size(&self) -> usize {
        self.vision_config
            .as_ref()
            .map_or(2, |cfg| cfg.spatial_merge_size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_config(is_moe: bool) -> Qwen35Config {
        Qwen35Config {
            dim: 1024,
            n_layers: 4,
            vocab_size: 151936,
            norm_eps: 1e-6,
            eos_token: 151645,
            n_heads: 8,
            n_kv_heads: 2,
            head_dim: 128,
            rope_theta: 10_000_000.0,
            partial_rotary_factor: 0.25,
            is_vl_text: false,
            mrope_interleaved: false,
            mrope_section: [0, 0, 0],
            linear_num_key_heads: 16,
            linear_num_value_heads: 16,
            linear_key_head_dim: 64,
            linear_value_head_dim: 64,
            conv_kernel_dim: 4,
            hidden_dim: 3584,
            num_experts: if is_moe { 64 } else { 0 },
            num_experts_per_tok: if is_moe { 8 } else { 0 },
            moe_intermediate_size: if is_moe { 512 } else { 0 },
            shared_expert_intermediate_size: if is_moe { 512 } else { 0 },
            has_shared_expert: is_moe,
            norm_topk_prob: true,
            paged_experts: false,
            vram_budget_bytes: u64::MAX,
            reap_keep: None,
            layer_types: vec![
                LayerType::LinearAttention,
                LayerType::LinearAttention,
                LayerType::LinearAttention,
                LayerType::FullAttention,
            ],
        }
    }

    #[derive(Default)]
    struct TestSpeculator {
        prompt_end: Option<(usize, u64)>,
        checkpoints: Vec<(usize, u64)>,
    }

    impl Speculator for TestSpeculator {
        fn prefill(
            &mut self,
            _: &mut Gpu,
            _: &mut dyn SpecTarget,
            _: &[u32],
            _: &[u32],
            _: usize,
            _: bool,
            _: Option<usize>,
            _: &dyn Fn() -> bool,
        ) -> std::result::Result<hipfire_runtime::spec::PrefillOutcome, String> {
            unreachable!()
        }

        fn step(
            &mut self,
            _: &mut Gpu,
            _: &mut dyn SpecTarget,
            _: usize,
            _: u32,
            _: &[u32],
            _: Option<&mut dyn hipfire_runtime::spec::SpecGrammar>,
            _: f32,
            _: usize,
        ) -> std::result::Result<hipfire_runtime::spec::SpecStep, String> {
            unreachable!()
        }

        fn reset(&mut self, _: &mut Gpu) -> std::result::Result<(), String> {
            Ok(())
        }

        fn block_size(&self) -> usize {
            1
        }

        fn ctx_capacity(&self) -> usize {
            usize::MAX
        }

        fn checkpoint_prefix_hashes(&self) -> Vec<(usize, u64)> {
            self.checkpoints.clone()
        }

        fn prompt_end_checkpoint(&self) -> Option<(usize, u64)> {
            self.prompt_end
        }

        fn free(self: Box<Self>, _: &mut Gpu) {}
    }

    #[test]
    fn moe_lanes_admit_ar_but_not_drafter_windows() {
        let moe = test_config(true);
        assert!(check_lane_drafter(&moe, true).is_err());
        assert!(check_lane_drafter(&moe, false).is_ok());
        assert!(check_lane_drafter(&test_config(false), true).is_ok());
    }

    #[test]
    fn state_manifest_matches_hybrid_layer_types() {
        let cfg = test_config(false);
        let manifest = qwen35_state_manifest(&cfg);
        assert_eq!(manifest.len(), 4);
        assert_eq!(manifest[0].kind, StateKind::Recurrent);
        assert_eq!(manifest[1].kind, StateKind::Recurrent);
        assert_eq!(manifest[2].kind, StateKind::Recurrent);
        assert_eq!(manifest[3].kind, StateKind::Kv { quant: "q8".into() });
    }

    #[test]
    fn ar_reuse_plan_distinguishes_continuation_from_cold_and_compacted() {
        let cfg = test_config(false);
        let mut engine = Qwen35EngineState::new(&cfg);
        engine.commit_live(&[10, 20, 30, 40]);

        // Pure forward continuation reuses the exact committed prefix.
        assert_eq!(engine.plan_ar_reuse(&[10, 20, 30, 40, 50, 60], 0), 4);
        // Exact same prompt leaves nothing to compute, so cold (no checkpoints).
        assert_eq!(engine.plan_ar_reuse(&[10, 20, 30, 40], 0), 0);
        // Divergent prompt without checkpoints falls back to cold.
        assert_eq!(engine.plan_ar_reuse(&[10, 20, 99, 100], 0), 0);
        // Compacted KV disables reuse.
        assert_eq!(engine.plan_ar_reuse(&[10, 20, 30, 40, 50], 1), 0);
    }

    #[test]
    fn spec_reuse_plans_whole_prompt_continuation_and_checkpoints() {
        let cfg = test_config(false);
        let mut engine = Qwen35EngineState::new(&cfg);
        let whole_prompt = [10, 20, 30, 40];
        engine.commit_live(&whole_prompt);
        let mut drafter = TestSpeculator {
            prompt_end: Some((whole_prompt.len(), prefix_fingerprint(&whole_prompt))),
            ..TestSpeculator::default()
        };
        assert_eq!(
            engine.plan_spec_reuse(&whole_prompt, &drafter, 0),
            (whole_prompt.len(), None)
        );
        drafter.prompt_end = None;
        assert_eq!(
            engine.plan_spec_reuse(&whole_prompt, &drafter, 0),
            (0, None)
        );

        let continuation = [10, 20, 30, 40, 50];
        assert_eq!(
            engine.plan_spec_reuse(&continuation, &drafter, 0),
            (whole_prompt.len(), None)
        );

        let divergent = [10, 20, 99, 40];
        let one_hash = prefix_fingerprint(&divergent[..1]);
        let two_hash = prefix_fingerprint(&divergent[..2]);
        let wrong_two_hash = if two_hash ^ 1 == 0 { 2 } else { two_hash ^ 1 };
        drafter.checkpoints = vec![(1, one_hash), (2, two_hash), (2, wrong_two_hash)];
        assert_eq!(
            engine.plan_spec_reuse(&divergent, &drafter, 0),
            (2, Some(2))
        );
    }

    #[test]
    fn unpark_restore_prefers_matching_turn_start_then_ring_or_refuses() {
        let hash = 0x1234;
        assert_eq!(
            select_unpark_restore(4, hash, Some((4, hash)), [(4, hash)].into_iter()),
            Some(UnparkRestore::TurnStart)
        );
        assert_eq!(
            select_unpark_restore(
                4,
                hash,
                Some((4, hash + 1)),
                [(4, hash), (4, hash)].into_iter()
            ),
            Some(UnparkRestore::Ring(1))
        );
        assert_eq!(
            select_unpark_restore(4, hash, None, [(4, hash + 1)].into_iter()),
            None
        );
    }

    #[test]
    fn lane_rows_rotate_image_conversations_at_their_rope_delta() {
        let cfg = test_config(false);
        let image = MropeCtx::new(&cfg, 0, vec![[0, 0, 0], [1, 1, 1], [1, 2, 3]], 2);
        // Text-only epochs keep the 1D kernel.
        assert!(lane_pos3(&[None, None], &[7, 9]).is_empty());
        // A text row keeps its 1D angles; an image row past its prompt runs
        // at `slot + rope_delta`, as the resident decode does.
        assert_eq!(
            lane_pos3(&[None, Some(&image)], &[7, 5]),
            vec![[7, 7, 7], [7, 7, 7]]
        );
        assert_eq!(lane_pos3(&[Some(&image)], &[3]), vec![[5, 5, 5]]);
    }

    #[test]
    fn media_reuse_is_a_pure_extension_with_the_same_images() {
        use hipfire_runtime::vision::{ImageFingerprint, MediaSlot};
        let slot = |fp: u8, slot_start: usize, len: usize| MediaSlot {
            fingerprint: ImageFingerprint([fp; 32]),
            slot_start,
            len,
        };
        let media = |slots: Vec<MediaSlot>| MediaIdentity::new(slots);
        let cfg = test_config(false);
        let mut engine = Qwen35EngineState::new(&cfg);
        // Live conversation: [1, 9, 9, 9, 2, 3] with image A on slots 1..4.
        engine.commit_live(&[1, 9, 9, 9, 2, 3]);
        engine.live_media = media(vec![slot(0xA, 1, 3)]);
        let live_a = media(vec![slot(0xA, 1, 3)]);
        let next = [1, 9, 9, 9, 2, 3, 4, 5];
        assert_eq!(engine.plan_media_reuse(&next, &live_a, 0), 6);
        // A new image after the live end is fine.
        let plus_b = media(vec![slot(0xA, 1, 3), slot(0xB, 6, 2)]);
        assert_eq!(
            engine.plan_media_reuse(&[1, 9, 9, 9, 2, 3, 9, 9], &plus_b, 0),
            6
        );
        // A text mismatch with the same images never reuses.
        assert_eq!(
            engine.plan_media_reuse(&[1, 9, 9, 9, 2, 7, 4, 5], &live_a, 0),
            0
        );
        // A replaced image with the same pad tokens never aliases.
        assert_eq!(
            engine.plan_media_reuse(&next, &media(vec![slot(0xB, 1, 3)]), 0),
            0
        );
        // Nothing left to compute, a cursor off the live end, compacted KV.
        assert_eq!(engine.plan_media_reuse(&next[..6], &live_a, 0), 0);
        assert_eq!(engine.plan_media_reuse(&next, &live_a, 1), 0);
        engine.position = 5;
        assert_eq!(engine.plan_media_reuse(&next, &live_a, 0), 0);
        // A text conversation is a prefix.
        engine.commit_live(&[1, 2, 3]);
        engine.live_media = MediaIdentity::empty();
        let after = media(vec![slot(0xA, 3, 2)]);
        assert_eq!(engine.plan_media_reuse(&[1, 2, 3, 9, 9, 4], &after, 0), 3);
        // An image may not straddle the live end, even with equal tokens and
        // images.
        engine.commit_live(&[1, 9, 9]);
        engine.live_media = live_a.clone();
        assert_eq!(engine.plan_media_reuse(&[1, 9, 9, 9, 5], &live_a, 0), 0);
        // A cancel clears the record and the phases with it.
        engine.live_media = live_a.clone();
        engine.mrope = Some(MropeCtx::new(&cfg, 0, vec![[0; 3]; 3], 0));
        engine.commit_live(&[]);
        assert!(!engine.live_has_media() && engine.mrope.is_none());
    }

    #[test]
    fn text_and_spec_reuse_never_continue_an_image_conversation() {
        use hipfire_runtime::spec_ngram::{ChainSpeculator, NgramDrafter};
        use hipfire_runtime::vision::{ImageFingerprint, MediaSlot};
        let cfg = test_config(false);
        let mut engine = Qwen35EngineState::new(&cfg);
        let drafter = ChainSpeculator::new(NgramDrafter::new(2, 4), 4, 64, false);
        let next = [1, 9, 9, 9, 2, 3, 4, 5];
        engine.commit_live(&next[..6]);
        // A text conversation continues on both routes.
        assert_eq!(engine.plan_ar_reuse(&next, 0), 6);
        assert_eq!(engine.plan_spec_reuse(&next, &drafter, 0), (6, None));
        engine.live_media = MediaIdentity::new(vec![MediaSlot {
            fingerprint: ImageFingerprint([0xA; 32]),
            slot_start: 1,
            len: 3,
        }]);
        assert_eq!(engine.plan_ar_reuse(&next, 0), 0);
        assert_eq!(engine.plan_spec_reuse(&next, &drafter, 0), (0, None));
    }

    #[test]
    fn image_prefill_scope_returns_the_plan_and_embeddings_on_every_exit() {
        // Metadata-only tensors: the scope moves them and never reads them.
        let fake = |addr: usize| GpuTensor {
            buf: unsafe { hip_bridge::DeviceBuffer::metadata_only(addr as *mut _, 32) },
            shape: vec![1, 8],
            dtype: rdna_compute::DType::F32,
        };
        let ptr = 0x1000 as *mut std::ffi::c_void;
        let mut vl = VlPrefill {
            plan: Some(VlPlan::new(Vec::new(), 0, 4, None).unwrap()),
            embeds: Some(fake(ptr as usize)),
            host: None,
        };
        let embeds_back = |vl: &VlPrefill| vl.embeds.as_ref().map(|t| t.buf.as_ptr()) == Some(ptr);
        // A forward error inside the scope. A second entry there is refused
        // and hands its own embeddings back.
        let err = vl.in_scope(8, || {
            assert!(vl_prefill::is_active());
            let plan = VlPlan::new(Vec::new(), 0, 4, None).unwrap();
            let Err((_, _, Some(t))) = vl_prefill::enter(plan, Some(fake(0x2000)), 8) else {
                panic!("a nested scope must be refused with its embeddings");
            };
            assert_eq!(t.buf.as_ptr() as usize, 0x2000);
            Err("forward failed".into())
        });
        assert_eq!(err, Err("forward failed".to_string()));
        assert!(vl.plan.is_some() && embeds_back(&vl) && !vl_prefill::is_active());
        // A refused entry (dim 0) hands the plan and the embeddings back too.
        assert!(vl.in_scope(0, || Ok(())).is_err());
        assert!(vl.plan.is_some() && embeds_back(&vl) && !vl_prefill::is_active());
        assert_eq!(vl.in_scope(8, || Ok(())), Ok(()));
        assert!(vl.plan.is_some() && embeds_back(&vl) && !vl_prefill::is_active());
    }

    #[test]
    fn step_graph_selects_gated_mlp_for_dense_and_moe_for_moe() {
        let dense = test_config(false);
        assert_eq!(qwen35_ffn_op_kind(dense.num_experts), OpKind::GatedMlp);

        let moe = test_config(true);
        assert_eq!(qwen35_ffn_op_kind(moe.num_experts), OpKind::Moe);
    }
}
