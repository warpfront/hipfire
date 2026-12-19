// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Native Qwen4 MTP GPU execution resources.
//!
//! This module is the only production MTP implementation for Qwen4.  It owns
//! one bound MTP MoE table, one reusable operator scratch set, and one bounded
//! device-side QSA state. The opt-in CPU/reference equations in
//! `reference_mtp` are parity fixtures, never called from this path.

use crate::config::Qwen4Config;
use crate::gpu_forward::{
    decode_copy, decode_copy_is_built, dense_ref, head_decode_q8_sources, hyper_desc,
    hyper_read_desc, program_dims, q8g_decode_slot_admits, qsa_desc, qwen4_head_decode_copies,
    seal_moe_decode, seal_moe_rows, MoeDecodeCopies, MtpEpGather, Qwen4EpDummyExpert,
    Qwen4GpuForwardError, Qwen4MoeLayerRuntime, Qwen4MoeScratch, Qwen4PeerLayerSource,
    HEAD_DECODE_Q8_SLOTS,
};
use crate::kv_backend::{Qwen4ContextCommit, Qwen4KvBackend};
use crate::lane_token_ring::LaneTokenRing;
use crate::program::{
    Qwen4FfnDims, Qwen4HyperReadWeights, Qwen4HyperWriteWeights, Qwen4QsaWeights,
    QWEN4_QSA_KERNEL_ROPE_THETA,
};
use crate::state::{meta_bytes, meta_words, whole_part};
use crate::weights::{Qwen4EpPlacement, Qwen4FfnWeights, Qwen4Weights, WeightError};
use hipfire_dispatch::context::DispatchCtx;
use hipfire_dispatch::families::gemv::WeightRef;
use hipfire_dispatch::families::moe::MoeRowGather;
use hipfire_dispatch::pipeline::gated_mlp::{
    Activation, GatedMlpOp, GatedMlpScratch, MlpLadder, MlpOutput, MlpStorage,
};
use hipfire_dispatch::pipeline::{
    execute_validated_steps, g942_bf16_few_rows_invariant, validate_steps, BroadcastAddOp, ClearOp,
    DraftHead, DraftHeadLayout, DraftHeadPolicy, DraftHeadRequestState, EmbeddingOp, HyperNormOp,
    HyperReadOp, HyperWriteOp, IndexedAttentionMode, IndexedAttentionOp, IndexedAttentionState,
    MixerPhase, ProjectLadder, ProjectOp, Step,
};
use hipfire_dispatch::types::DispatchError;
use hipfire_runtime::kv_backend::{
    KvChunkPlan, DEFAULT_KV_CHUNK_TOKENS, DEFAULT_VMM_PHYSICAL_CHUNK_BYTES,
};
use hipfire_runtime::session_cache::{RowStream, StateLayout};
use hipfire_runtime::spec::SpecGrammar;
use rdna_compute::tensor_ops::{
    copy_regions, hc_activation_fused_f32, hyper_norm, hyper_read_projected,
    indexed_attention_append_prologue, indexed_attention_pool_rope_incremental, CopyRegion,
    HcActivationFused, HyperNorm, HyperReadProjected, IndexedAttentionAppendPrologue,
    IndexedAttentionPoolRope, QsaKvFormat, QsaPositionBinding,
};
use rdna_compute::{DType, Gpu, GpuTensor, MemsetBatch};
use smallvec::SmallVec;
use std::fmt;

/// HC branches of the Flash-Next batched Append route
/// (`Qwen4MtpGpu::append_rows`); every other MTP path takes `config.hc_count`.
const MTP_APPEND_BRANCHES: usize = 4;
/// Hidden width of the batched Append route's staged Q8_0 projections (K = 2560).
const MTP_APPEND_HIDDEN: usize = 2560;
/// Hidden width the draft head's quantized ranking copy and exact re-score
/// kernels are built for (K = 2560).
const DRAFT_RANK_COPY_HIDDEN: usize = 2560;
/// The Qwen4-35B-A3B head's width, which has its own K = 2048 exact re-score.
const DRAFT_RANK_COPY_HIDDEN_35B: usize = 2048;
/// Rows of every MTP HC read and write: one token.
const MTP_HC_ROWS: usize = 1;
/// Most lanes one batched head round (`Qwen4MtpGpu::forward_rows_deferred`) carries in one
/// call by default: the EP row gather's capacity and the few-row route's limit
/// (`LANE_MAX_DRAFTS` is 7). Every load but exact single-device gfx942 keeps it
/// ([`load_draft_call_rows`]).
pub(crate) const MTP_DRAFT_LANES_MAX: usize = 8;

/// Most lanes one batched head call carries on an exact gfx942 single-device load
/// ([`load_draft_call_rows`]): the head's row stages (HC, dense projections, the grouped FP8
/// MoE call, glue) run once over up to 32 rows, so a 32-lane draft round is one call instead
/// of four. Each lane's bytes stay its serial one-row step's: the gfx942 routes the stages take
/// past 8 rows are row-invariant (ascending-K MFMA chains, the grouped FP8 MoE, the
/// x-batched lm-head launcher chunked at its 8-row kernel width).
pub(crate) const MTP_DRAFT_LANES_MAX_GFX942: usize = 32;

/// Rows the head's per-call buffers are sized for ([`MtpRowsScratch`], the head MoE grouping
/// reservation) and the widest call [`load_draft_call_rows`] can pick. The device byte census
/// (`MtpRowsScratch::device_bytes`, `Qwen4MtpGpu::device_bytes`) has no GPU, so it keys on the
/// profile: the stock-FP8 profile is admitted on exact single-device gfx942 only
/// (`Qwen4Admission`: `Fp8ExpertsUnsupported`, `Fp8SingleDeviceOnly`), every other profile is
/// sized for [`MTP_DRAFT_LANES_MAX`] rows. The allocation and the census use this one function,
/// so the load ledger is exact for every load.
pub(crate) fn draft_call_capacity(config: &Qwen4Config) -> usize {
    if config.profile.is_stock_fp8() {
        MTP_DRAFT_LANES_MAX_GFX942
    } else {
        MTP_DRAFT_LANES_MAX
    }
}

/// The widest batched head call of this load, decided once when the rows scratch is allocated:
/// the scratch's [`draft_call_capacity`] on exact gfx942 with the head not expert-parallel
/// (`ep_bound`; the sharded-MoE pass and the lane-local head exist under EP only), else
/// [`MTP_DRAFT_LANES_MAX`]. Never above the capacity the scratch was sized for.
pub(crate) fn load_draft_call_rows(gpu: &Gpu, config: &Qwen4Config, ep_bound: bool) -> usize {
    call_rows_for(
        draft_call_capacity(config),
        gpu.arch_caps.is_gfx942(),
        ep_bound,
    )
}

/// [`load_draft_call_rows`]' pure rule.
fn call_rows_for(capacity: usize, exact_gfx942: bool, ep_bound: bool) -> usize {
    if exact_gfx942 && !ep_bound {
        capacity
    } else {
        MTP_DRAFT_LANES_MAX
    }
}

/// With X2 active, a batched draft pass (two to eight ops in the root's round,
/// every op owned by a rank) keeps each rank's dense and attention work on its
/// owned rows but runs the head's MoE once over ALL the round's rows on both
/// ranks: each rank publishes its owner rows' MoE input, both all-gather it into
/// the root's op order, and the existing replicated EP MoE call (compact tables,
/// row-gather hook) runs over those rows; each rank keeps its own rows' FFN
/// output.
///
/// One sharded-MoE draft pass (S4), the same on every rank: `g` global rows
/// (the root's ops of the round, in order) of which row `s` is owned by rank
/// `(owners >> s) & 1` (two ranks). A rank's own rows are its ops in that order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct S4Round {
    pub(crate) g: usize,
    pub(crate) owners: u8,
    pub(crate) rank: usize,
}

impl S4Round {
    /// Global row indices of this rank's own rows, ascending.
    pub(crate) fn own_rows(&self) -> SmallVec<[usize; MTP_DRAFT_LANES_MAX]> {
        (0..self.g)
            .filter(|&s| usize::from((self.owners >> s) & 1) == self.rank)
            .collect()
    }
}

/// Env switch of the batched head rounds: `HIPFIRE_QWEN4_MTP_DRAFT_ROUNDS=1`.
/// Default off; unset, `0` or anything else leaves the head's scratch and
/// every code path exactly as without the feature. Read at load (the rows
/// scratch is allocated then) and at every batched call.
pub(crate) const MTP_DRAFT_ROUNDS_ENV: &str = "HIPFIRE_QWEN4_MTP_DRAFT_ROUNDS";

mod rows;
pub(crate) use rows::{DraftRow, MtpRowsScratch};
mod fp8_moe;
#[cfg(feature = "lab")]
pub use fp8_moe::LabHeadRouting;
pub(crate) use fp8_moe::MtpFp8MoeScratch;
#[cfg(feature = "lab")]
mod lab;
#[cfg(feature = "lab")]
mod lab_expert_trace;

/// The row gather of a lane-local head MoE call (an owned draft lane, see
/// [`Qwen4MtpGpu::set_lane_local`]). The lane-local head runtime's expert
/// table names every expert's bytes (this rank's compact tensors, the peer's
/// through UVA), so the rows a slot needs are computed on this rank and there
/// is nothing to exchange: `gather_rows` does no device work and no host
/// rendezvous. It stays an installed `row_gather` (`Some`) so the lowering
/// keeps every stage, kernel and buffer role of the EP head call (the unfused
/// shared down, the canonical slot-order combine).
///
/// The other answers are exactly `Qwen4EpRowGatherHook`'s (`ep.rs`) for a
/// head layer index (`num_hidden_layers + parity`, at or past the trunk
/// layers): the head is never a balanced layer (`assigns_owners` false) and
/// has no fixed reduction partition (`None`: its HC writes are local, the
/// combine folds every expert); `decode_step_end` and `release_gpu` are the
/// trait's no-ops, as the hook's tail is only ever driven by trunk windows.
pub(crate) struct LaneLocalRowGather<'a> {
    /// The forward's EP row gather this call stands in for: told about the call
    /// (`note_local_call`, the D2 tail's deferred-fill issue point) at the point
    /// its gather would run. `None` only in tests.
    pub(crate) ep: Option<&'a (dyn MoeRowGather + Send + Sync)>,
}

impl MoeRowGather for LaneLocalRowGather<'_> {
    fn gather_rows(
        &self,
        gpu: &mut Gpu,
        layer_idx: u16,
        slots: usize,
        _down_expanded: &GpuTensor,
        topk_indices: &GpuTensor,
    ) -> Result<(), String> {
        if let Some(ep) = self.ep {
            ep.note_local_call(gpu, layer_idx, slots, topk_indices);
        }
        Ok(())
    }

    fn assigns_owners(&self, _layer_idx: u16) -> bool {
        false
    }

    fn reduction_partition(&self, _layer_idx: u16) -> Option<(usize, usize)> {
        None
    }

    fn decode_step_end(&self, _gpu: &mut Gpu) {}

    fn release_gpu(&self, _gpu: &mut Gpu) {}
}

/// Metadata words of an MTP head session snapshot: the boundary-row word
/// (the boundary position plus one, or 0) and the state mark.
const MTP_SESSION_WORDS: usize = 7;
/// Bytes of [`Qwen4MtpGpu::session_parts`] metadata: the head's
/// [`MTP_SESSION_WORDS`] plus the two draft-policy words.
pub(crate) const MTP_SESSION_META_BYTES: usize = (MTP_SESSION_WORDS + 2) * 8;
/// Prompt rows one batched Append pass (`Qwen4MtpGpu::append_rows`) runs per
/// launch sequence on [`AppendRoute::Staged2560`]: the capacity of its [`MtpAppendScratch`].
pub(crate) const MTP_FILL_ROWS: usize = 1024;
/// [`MTP_FILL_ROWS`] of [`AppendRoute::DecodeCopiesQ8g`]: the most rows one Q8G256 or
/// Q8_0 rows-exact launcher call takes (`WIDE_VERIFY_MAX_ROWS`), so each projection of a pass is
/// one launcher call (four for the hidden FC's branch rows) on a scratch of about 12.5 MiB.
/// The projections run in groups of eight rows whatever the pass width, so a wider scratch
/// would only save the row-wise launches (norms, adds, QSA prologue) at 16 times the memory.
pub(crate) const MTP_FILL_ROWS_Q8G: usize = rdna_compute::prefill_invariant::WIDE_VERIFY_MAX_ROWS;

/// The projection kernels of a batched Append pass (`Qwen4MtpGpu::append_rows`). Each is the
/// row twin of the kernel the per-row Append (`forward_token`, [`MtpStep::Append`]) runs on the
/// same weight, so every row's bytes are the per-row step's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AppendRoute {
    /// The K = 2560 four-branch head (Flash-Next): BF16 FC and HC mixers (or the HC8 sidecar) on
    /// the multirow GEMVs, the K = 2560 staged Q8_0 QSA projections; DET on exact gfx1151.
    Staged2560,
    /// Exact gfx1201 or gfx1151 with the head's `Q8G256` decode copies built
    /// ([`Qwen4MtpGpu::decode_q8`], the Qwen4-35B-A3B head): the FC projections and the
    /// attention HC mixers on the Q8G256 rows GEMVs (`gemv_q8g_rows`,
    /// `gemv_q8g_hc_down_rows`) and the QSA projections on `gemv_q8_0_rows_exact`, which the
    /// per-row step runs at one row. Prompt fill only: a decode fill keeps its per-row Appends.
    DecodeCopiesQ8g,
}

impl AppendRoute {
    /// DET needs the staged head's BF16 sources. The 35B head must read the
    /// same Q8G256 copies as a one-row Append, even on Halo.
    pub(crate) fn prompt_det(self, machine_det: bool) -> bool {
        machine_det && self == Self::Staged2560
    }

    /// Row capacity of the route's [`MtpAppendScratch`] (a prompt chunk shorter than this caps
    /// it again).
    pub(crate) fn fill_rows(self) -> usize {
        match self {
            Self::Staged2560 => MTP_FILL_ROWS,
            Self::DecodeCopiesQ8g => MTP_FILL_ROWS_Q8G,
        }
    }

    /// Whether a [`MtpFillContext::DecodeFill`] pass (decode takeover, terminal repair, AR
    /// catch-up, lane commit fill) may take the route.
    pub(crate) fn decode_fill(self) -> bool {
        self == Self::Staged2560
    }
}

/// Which caller a batched Append pass (`Qwen4MtpGpu::append_rows`) serves. It
/// is stated by every caller and never inferred from the hidden row, the
/// scratch or any option: only [`Self::PromptFill`] can take the DET route.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MtpFillContext {
    /// `mtp_prefill` / lane prompt tiles: the head consumes prompt rows after
    /// the trunk's chunked forward.
    PromptFill,
    /// The decode takeover step's head fill of the accepted window rows. Always
    /// the incumbent kernels.
    DecodeFill,
}

/// Whether DET is in force on this GPU: exact gfx1151 only (gfx1150, gfx1152,
/// gfx1201 and every other arch never take it). This is the machine-level gate;
/// whether one Append pass takes the DET route also depends on its
/// [`MtpFillContext`] ([`append_rows_det`]).
pub(crate) fn mtp_append_det_enabled(gpu: &Gpu) -> bool {
    gpu.arch_caps.is_gfx1151()
}

/// Whether an Append pass of `context` takes the DET route when the machine
/// gate `det_enabled` is on: prompt fill only.
fn append_rows_det(context: MtpFillContext, det_enabled: bool) -> bool {
    det_enabled && context == MtpFillContext::PromptFill
}

/// Fewest rows one `append_rows` pass takes: the incumbent multirow
/// projections need two rows or more, the DET kernels take any `n >= 1`.
fn append_rows_min(det: bool) -> usize {
    if det {
        1
    } else {
        2
    }
}

/// Whether a prompt-fill sub-chunk of `rows` rows runs through
/// `append_rows` (and so its scratch): always under DET, where a lone row
/// takes the same kernels as every other row; otherwise only from two rows,
/// a lone row staying the per-row `append_token`.
pub(crate) fn prompt_fill_uses_rows(det: bool, rows: usize) -> bool {
    rows >= append_rows_min(det)
}

/// The DET dense kernel's shape limits (`gemm_bf16_xf32_mtp_dense_det_pm`):
/// `M % 16 == 0`, `K % 64 == 0`, `N >= 1`.
fn det_dense_shape_ok(m: usize, k: usize, n: usize) -> bool {
    m != 0 && m % 16 == 0 && k != 0 && k % 64 == 0 && n >= 1
}

/// Pinned slots of an MTP token ring. A head round uploads up to about nine
/// times between two host waits at the widest served shape, so the ring must
/// not wrap inside one step: a slot is reused only long after its copy ran.
const MTP_TOKEN_RING_SLOTS: usize = 16;

/// The token ring of a scratch uploading at most `capacity` bytes.
fn new_token_ring(capacity: usize) -> LaneTokenRing {
    LaneTokenRing::with_slots(capacity, MTP_TOKEN_RING_SLOTS)
}

/// Upload `bytes` (token ids) into `dst`. On the steady copy stream and outside graph
/// capture / replay recording, the copy stages through a pinned slot of `ring` and is
/// enqueued without a host synchronize (the slot is fenced by its own event). Every other
/// case keeps `Gpu::upload_stream_ordered`: a captured or recorded copy would bake the
/// host pointer, and with no steady copy stream the blocking copy is the ordering.
fn upload_token_ids(
    ring: &mut LaneTokenRing,
    gpu: &Gpu,
    dst: &hip_bridge::DeviceBuffer,
    bytes: &[u8],
) -> Result<(), MtpGpuError> {
    if gpu.steady_copy_stream().is_some() && !gpu.graphs.capture_mode && !gpu.replay.is_recording()
    {
        ring.stage(gpu, bytes.len())?.copy_from_slice(bytes);
        ring.upload(gpu, dst, bytes.len())?;
    } else {
        gpu.upload_stream_ordered(dst, bytes)?;
    }
    Ok(())
}

/// D2D copies `(source, destination, bytes)` between distinct, non-overlapping tensors. With
/// `HIPFIRE_QWEN4_DRAFT_GLUE_FOLD` the copies are ONE `copy_regions_u32` launch (a pure word
/// copy per region; a region that is not 4-byte aligned takes the plain copy), else one
/// `copy_d2d` launch each. The bytes written are the same either way.
fn copy_tensors(
    gpu: &mut Gpu,
    pairs: &[(&GpuTensor, &GpuTensor, usize)],
) -> Result<(), MtpGpuError> {
    if pairs.len() > 1 && gpu.flags.qwen4_draft_glue_fold_enabled() {
        let regions: SmallVec<[CopyRegion<'_>; MTP_DRAFT_LANES_MAX]> = pairs
            .iter()
            .map(|&(source, destination, bytes)| CopyRegion {
                dst: &destination.buf,
                dst_offset: 0,
                src: &source.buf,
                src_offset: 0,
                bytes,
            })
            .collect();
        copy_regions(gpu, &regions)?;
    } else {
        for &(source, destination, bytes) in pairs {
            gpu.copy_d2d(source, destination, bytes)?;
        }
    }
    Ok(())
}

use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_MTP_MODEL_ID: AtomicU64 = AtomicU64::new(1);

fn next_mtp_model_id() -> u64 {
    NEXT_MTP_MODEL_ID.fetch_add(1, Ordering::Relaxed).max(1)
}

fn invalid(message: impl Into<String>) -> MtpGpuError {
    MtpGpuError::Invalid(message.into())
}

/// The tensors the head's row stages read and write. [`MtpGpuScratch`] (one
/// row, [`MTP_HC_ROWS`]) and [`rows::MtpRowsScratch`] (up to the load's
/// [`load_draft_call_rows`] lanes) each lend one, so the stage sequences are
/// written once and take the row count as a parameter.
#[derive(Clone, Copy)]
struct HeadRowTensors<'a> {
    token_ids: &'a GpuTensor,
    embedding_rot: &'a GpuTensor,
    token_embedding: &'a GpuTensor,
    embedding_norm: &'a GpuTensor,
    hidden_norm: &'a GpuTensor,
    projected_embedding: &'a GpuTensor,
    projected_hidden: &'a GpuTensor,
    wide: &'a GpuTensor,
    hc_normalized: &'a GpuTensor,
    hc_low: &'a GpuTensor,
    hc_up: &'a GpuTensor,
    hc_mixed: &'a GpuTensor,
    hc_gates: &'a GpuTensor,
    rotation: &'a GpuTensor,
    ffn_output: &'a GpuTensor,
}

/// HC read of `rows` rows of the MTP streams into `hc_mixed`.
fn hc_read<'a>(
    read: &Qwen4HyperReadWeights<'a>,
    t: &HeadRowTensors<'a>,
    config: &Qwen4Config,
    rows: usize,
) -> HyperReadOp<'a> {
    HyperReadOp {
        state_bf16: false,
        input: t.wide,
        norm_weight: read.norm,
        input_mix_down: read.input_mix_down,
        input_mix_up: read.input_mix_up,
        normalized: t.hc_normalized,
        low: t.hc_low,
        up: t.hc_up,
        mixed: t.hc_mixed,
        rows,
        branches: config.hc_count,
        hidden: config.hidden_size,
        low_rank: config.hc_lowrank,
        rotation: t.rotation,
    }
}

/// HC write of `mixed` (`rows` rows) into the MTP streams, in place.
fn hc_write<'a>(
    write: &Qwen4HyperWriteWeights<'a>,
    mixed: &'a GpuTensor,
    t: &HeadRowTensors<'a>,
    config: &Qwen4Config,
    rows: usize,
) -> HyperWriteOp<'a> {
    HyperWriteOp {
        ar: None,
        state_bf16: false,
        input: t.wide,
        norm_weight: write.norm,
        block_inject: write.block_inject,
        normalized: t.hc_normalized,
        mixed,
        gates: t.hc_gates,
        output: t.wide,
        rows,
        branches: config.hc_count,
        hidden: config.hidden_size,
        rotation: t.rotation,
    }
}

/// Errors from native GPU MTP execution and resource management.
#[derive(Debug)]
pub enum MtpGpuError {
    Hip(hip_bridge::HipError),
    Weights(WeightError),
    Forward(Qwen4GpuForwardError),
    Invalid(String),
    Grammar(String),
}

impl fmt::Display for MtpGpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Hip(error) => write!(f, "Qwen4 MTP GPU HIP error: {error}"),
            Self::Weights(error) => write!(f, "Qwen4 MTP GPU weights error: {error}"),
            Self::Forward(error) => write!(f, "Qwen4 MTP GPU forward error: {error}"),
            Self::Invalid(error) => write!(f, "Qwen4 MTP GPU invalid input: {error}"),
            Self::Grammar(error) => write!(f, "Qwen4 MTP grammar error: {error}"),
        }
    }
}

impl std::error::Error for MtpGpuError {}

impl From<hip_bridge::HipError> for MtpGpuError {
    fn from(error: hip_bridge::HipError) -> Self {
        Self::Hip(error)
    }
}

impl From<WeightError> for MtpGpuError {
    fn from(error: WeightError) -> Self {
        Self::Weights(error)
    }
}

impl From<Qwen4GpuForwardError> for MtpGpuError {
    fn from(error: Qwen4GpuForwardError) -> Self {
        Self::Forward(error)
    }
}

impl From<DispatchError> for MtpGpuError {
    fn from(error: DispatchError) -> Self {
        Self::Forward(Qwen4GpuForwardError::Dispatch(error.to_string()))
    }
}

/// Fixed operator buffers for one MTP token.  Every field is allocated once
/// when the model's MTP capability is attached; calls only create subviews.
pub struct MtpGpuScratch {
    token_ids: GpuTensor,
    embedding_rot: GpuTensor,
    token_embedding: GpuTensor,
    embedding_norm: GpuTensor,
    hidden_norm: GpuTensor,
    projected_embedding: GpuTensor,
    projected_hidden: GpuTensor,
    wide: GpuTensor,
    backbone_hidden: GpuTensor,
    hc_normalized: GpuTensor,
    hc_low: GpuTensor,
    hc_up: GpuTensor,
    hc_mixed: GpuTensor,
    hc_gates: GpuTensor,
    /// BF16 scratch of the indexed attention.
    hc_bf16: GpuTensor,
    rotation: GpuTensor,
    index: GpuTensor,
    q_and_gate: GpuTensor,
    qsa_k: GpuTensor,
    qsa_v: GpuTensor,
    qsa_output: GpuTensor,
    /// Per-row selection of a fresh QSA select (mirrored into the state).
    qsa_selected: GpuTensor,
    router_logits: GpuTensor,
    moe_x_rot: GpuTensor,
    moe_gate_up: GpuTensor,
    moe_gate: GpuTensor,
    moe_up: GpuTensor,
    moe_hidden: GpuTensor,
    ffn_output: GpuTensor,
    moe_gate_batch: GpuTensor,
    moe_up_batch: GpuTensor,
    moe_rot_batch: GpuTensor,
    moe_topk_indices: GpuTensor,
    moe_topk_weights: GpuTensor,
    moe_down_expanded: GpuTensor,
    moe_scalar: GpuTensor,
    host_token_bytes: [u8; 4],
    /// Pinned, event-fenced staging of the head step's token upload
    /// ([`upload_token_ids`]).
    token_ring: LaneTokenRing,
}

impl MtpGpuScratch {
    /// The one-row head step's operand tensors (see [`HeadRowTensors`]).
    fn row_tensors(&self) -> HeadRowTensors<'_> {
        HeadRowTensors {
            token_ids: &self.token_ids,
            embedding_rot: &self.embedding_rot,
            token_embedding: &self.token_embedding,
            embedding_norm: &self.embedding_norm,
            hidden_norm: &self.hidden_norm,
            projected_embedding: &self.projected_embedding,
            projected_hidden: &self.projected_hidden,
            wide: &self.wide,
            hc_normalized: &self.hc_normalized,
            hc_low: &self.hc_low,
            hc_up: &self.hc_up,
            hc_mixed: &self.hc_mixed,
            hc_gates: &self.hc_gates,
            rotation: &self.rotation,
            ffn_output: &self.ffn_output,
        }
    }
}

/// Allocations of one [`MtpGpuScratch`], in field order.
const MTP_SCRATCH_TENSORS: usize = 36;

impl MtpGpuScratch {
    /// Element count and dtype of each scratch tensor, in field order.
    fn shapes(config: &Qwen4Config) -> Result<[(usize, DType); MTP_SCRATCH_TENSORS], MtpGpuError> {
        // The replicated head is sized under the GLOBAL geometry (a trunk-shard rank's local
        // config halves the q heads and the shared expert for the trunk only).
        let config = config.mtp_geometry();
        let hidden = config.hidden_size;
        let wide = config
            .hc_count
            .checked_mul(hidden)
            .ok_or_else(|| invalid("MTP wide dimension overflow"))?;
        let q_width = config
            .num_attention_heads
            .checked_mul(config.head_dim)
            .ok_or_else(|| invalid("MTP Q width overflow"))?;
        let kv_width = config
            .num_key_value_heads
            .checked_mul(config.head_dim)
            .ok_or_else(|| invalid("MTP KV width overflow"))?;
        let index_width = (config.indexer_n_heads + config.indexer_kv_heads)
            .checked_mul(config.indexer_head_dim)
            .ok_or_else(|| invalid("MTP index width overflow"))?;
        let hc_up = hc_up_elements(MTP_HC_ROWS, wide, config.hc_lowrank)
            .ok_or_else(|| invalid("MTP HC up scratch overflow"))?;
        // FFN extents come from the typed dims: a MoE profile's routed and
        // shared widths, or a dense profile's one intermediate width (MoE
        // extents are zero for dense, dense for MoE; every buffer is then
        // raised to one element below).
        let (num_experts, top_k, moe_intermediate, shared_intermediate, dense_intermediate) =
            match program_dims(config).ffn {
                Qwen4FfnDims::Moe {
                    num_experts,
                    experts_per_token,
                    intermediate,
                    shared_intermediate,
                } => (
                    num_experts,
                    experts_per_token,
                    intermediate,
                    shared_intermediate,
                    0,
                ),
                Qwen4FfnDims::Dense { intermediate } => (0, 0, 0, 0, intermediate),
            };
        let max_rotation = wide
            .max(hidden)
            .max(config.hc_lowrank)
            .max(q_width)
            .max(dense_intermediate);
        let routed = top_k * moe_intermediate;
        // One-token gate/up rows: routed slots * intermediate for MoE (the
        // per-token batch scratch), the dense intermediate otherwise.
        let ffn_batch = routed.max(dense_intermediate);
        let mut shapes = [
            (std::mem::size_of::<i32>(), DType::Raw),
            (hidden, DType::F32),
            (hidden, DType::F32),
            (hidden, DType::F32),
            (wide, DType::F32),
            (hidden, DType::F32),
            (wide, DType::F32),
            (wide, DType::F32),
            (wide, DType::F32),
            (wide, DType::F32),
            (config.hc_lowrank, DType::F32),
            (hc_up, DType::F32),
            (hidden, DType::F32),
            (config.hc_count, DType::F32),
            (
                hidden.max(config.hc_lowrank).max(q_width).max(kv_width),
                DType::BF16,
            ),
            (max_rotation, DType::F32),
            (index_width, DType::F32),
            (2 * q_width, DType::F32),
            (kv_width, DType::F32),
            (kv_width, DType::F32),
            (q_width, DType::F32),
            (
                config.qsa_selected_capacity() * std::mem::size_of::<i32>(),
                DType::Raw,
            ),
            (num_experts, DType::F32),
            (hidden, DType::F32),
            (2 * moe_intermediate, DType::F32),
            (moe_intermediate, DType::F32),
            (moe_intermediate, DType::F32),
            (moe_intermediate, DType::F32),
            (hidden, DType::F32),
            (ffn_batch, DType::F32),
            (ffn_batch, DType::F32),
            (routed, DType::F32),
            (top_k, DType::F32),
            (top_k, DType::F32),
            (top_k * hidden + hidden.div_ceil(4), DType::F32),
            (shared_intermediate, DType::F32),
        ];
        for shape in &mut shapes {
            // Every buffer holds at least one element.
            shape.0 = shape.0.max(1);
        }
        Ok(shapes)
    }

    /// Device bytes [`Self::new`] allocates.
    fn device_bytes(config: &Qwen4Config) -> Result<usize, MtpGpuError> {
        Ok(Self::shapes(config)?
            .iter()
            .map(|&(elements, dtype)| elements * dtype.size())
            .sum())
    }

    /// [`Self::device_bytes`] per allocation of [`Self::new`], in field
    /// order; `None` on overflow.
    pub(crate) fn allocation_sizes(config: &Qwen4Config) -> Option<Vec<u64>> {
        Self::shapes(config)
            .ok()?
            .iter()
            .map(|&(elements, dtype)| u64::try_from(elements.checked_mul(dtype.size())?).ok())
            .collect()
    }

    fn new(gpu: &mut Gpu, config: &Qwen4Config) -> Result<Self, MtpGpuError> {
        let shapes = Self::shapes(config)?;
        let mut allocated = Vec::with_capacity(MTP_SCRATCH_TENSORS);
        let result = (|| {
            for (elements, dtype) in shapes {
                allocated.push(gpu.zeros(&[elements], dtype)?);
            }
            Ok::<(), MtpGpuError>(())
        })();
        if let Err(error) = result {
            for tensor in allocated {
                let _ = gpu.free_tensor(tensor);
            }
            return Err(error);
        }
        let mut next = || allocated.remove(0);
        Ok(Self {
            token_ids: next(),
            embedding_rot: next(),
            token_embedding: next(),
            embedding_norm: next(),
            hidden_norm: next(),
            projected_embedding: next(),
            projected_hidden: next(),
            wide: next(),
            backbone_hidden: next(),
            hc_normalized: next(),
            hc_low: next(),
            hc_up: next(),
            hc_mixed: next(),
            hc_gates: next(),
            hc_bf16: next(),
            rotation: next(),
            index: next(),
            q_and_gate: next(),
            qsa_k: next(),
            qsa_v: next(),
            qsa_output: next(),
            qsa_selected: next(),
            router_logits: next(),
            moe_x_rot: next(),
            moe_gate_up: next(),
            moe_gate: next(),
            moe_up: next(),
            moe_hidden: next(),
            ffn_output: next(),
            moe_gate_batch: next(),
            moe_up_batch: next(),
            moe_rot_batch: next(),
            moe_topk_indices: next(),
            moe_topk_weights: next(),
            moe_down_expanded: next(),
            moe_scalar: next(),
            host_token_bytes: [0; 4],
            token_ring: new_token_ring(std::mem::size_of::<i32>()),
        })
    }

    fn free_gpu(self, gpu: &mut Gpu) -> Option<hip_bridge::HipError> {
        // The ring drains its pending copies before `token_ids` is freed.
        let ring_error = self.token_ring.free_gpu(gpu);
        let tensors = [
            self.token_ids,
            self.embedding_rot,
            self.token_embedding,
            self.embedding_norm,
            self.hidden_norm,
            self.projected_embedding,
            self.projected_hidden,
            self.wide,
            self.backbone_hidden,
            self.hc_normalized,
            self.hc_low,
            self.hc_up,
            self.hc_mixed,
            self.hc_gates,
            self.hc_bf16,
            self.rotation,
            self.index,
            self.q_and_gate,
            self.qsa_k,
            self.qsa_v,
            self.qsa_output,
            self.qsa_selected,
            self.router_logits,
            self.moe_x_rot,
            self.moe_gate_up,
            self.moe_gate,
            self.moe_up,
            self.moe_hidden,
            self.ffn_output,
            self.moe_gate_batch,
            self.moe_up_batch,
            self.moe_rot_batch,
            self.moe_topk_indices,
            self.moe_topk_weights,
            self.moe_down_expanded,
            self.moe_scalar,
        ];
        let mut first = ring_error;
        for tensor in tensors {
            if let Err(error) = gpu.free_tensor(tensor) {
                first.get_or_insert(error);
            }
        }
        first
    }
}

/// Row widths shared by [`MtpAppendScratch`] and `Qwen4MtpGpu::append_rows`.
#[derive(Clone, Copy)]
struct AppendWidths {
    hidden: usize,
    /// `hc_count * hidden`: one row of the HC streams.
    wide: usize,
    /// Index query heads then index key: `(indexer_n_heads + indexer_kv_heads) * indexer_head_dim`.
    index_width: usize,
    index_kv_width: usize,
    kv_width: usize,
}

impl AppendWidths {
    fn new(config: &Qwen4Config) -> Option<Self> {
        let index_kv_width = config
            .indexer_kv_heads
            .checked_mul(config.indexer_head_dim)?;
        Some(Self {
            hidden: config.hidden_size,
            wide: config.hc_count.checked_mul(config.hidden_size)?,
            index_width: config
                .indexer_n_heads
                .checked_mul(config.indexer_head_dim)?
                .checked_add(index_kv_width)?,
            index_kv_width,
            kv_width: config.num_key_value_heads.checked_mul(config.head_dim)?,
        })
    }
}

/// Allocations of one [`MtpAppendScratch`], in field order.
const MTP_APPEND_TENSORS: usize = 15;

/// Row-batched operator buffers of the prompt-fill Append pass
/// (`Qwen4MtpGpu::append_rows`): the per-row [`MtpGpuScratch`] tensors that an
/// Append step touches, each with `rows` rows. Never aliases the per-row scratch.
///
/// Also owns the prompt chunk's token ids ([`Self::upload_prompt_ids`]): the
/// whole target chunk uploads once, and each sub-chunk's `append_rows` reads
/// its rows in place through [`Self::prompt_ids_view`].
pub(crate) struct MtpAppendScratch {
    /// Row capacity.
    rows: usize,
    /// `rows` i32 token ids, as raw bytes.
    token_ids: GpuTensor,
    token_embedding: GpuTensor,
    embedding_norm: GpuTensor,
    projected_embedding: GpuTensor,
    hidden_norm: GpuTensor,
    projected_hidden: GpuTensor,
    wide: GpuTensor,
    hc_normalized: GpuTensor,
    hc_low: GpuTensor,
    hc_up: GpuTensor,
    hc_mixed: GpuTensor,
    index: GpuTensor,
    qsa_k: GpuTensor,
    qsa_v: GpuTensor,
    /// `id_rows` i32 token ids of one prompt chunk, as raw bytes.
    prompt_ids: GpuTensor,
    /// Token-id row capacity of `prompt_ids`.
    id_rows: usize,
    host_token_bytes: Vec<u8>,
    host_prompt_ids: Vec<u8>,
    /// The tensors are non-owning views of another scratch ([`Self::shared_view`]):
    /// [`Self::free_gpu`] frees nothing.
    borrowed: bool,
    /// Determines both decode-fill eligibility and the prompt's singleton handling.
    pub(crate) route: AppendRoute,
}

impl MtpAppendScratch {
    /// Row capacity: the most rows one `append_rows` call takes.
    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    /// Whether a [`MtpFillContext::DecodeFill`] pass may run on this scratch: its route's
    /// [`AppendRoute::decode_fill`]. A caller that is not a prompt fill checks it first and
    /// otherwise keeps its per-row Appends.
    pub(crate) fn decode_fill(&self) -> bool {
        self.route.decode_fill()
    }

    /// Token-id row capacity of [`Self::upload_prompt_ids`].
    pub(crate) fn prompt_id_rows(&self) -> usize {
        self.id_rows
    }

    /// Element count and dtype of each scratch tensor, in field order.
    fn shapes(
        config: &Qwen4Config,
        rows: usize,
        id_rows: usize,
    ) -> Option<[(usize, DType); MTP_APPEND_TENSORS]> {
        let w = AppendWidths::new(config)?;
        let per = |width: usize| rows.checked_mul(width);
        Some([
            (rows.checked_mul(std::mem::size_of::<i32>())?, DType::Raw),
            (per(w.hidden)?, DType::F32),
            (per(w.hidden)?, DType::F32),
            (per(w.hidden)?, DType::F32),
            (per(w.wide)?, DType::F32),
            (per(w.wide)?, DType::F32),
            (per(w.wide)?, DType::F32),
            (per(w.wide)?, DType::F32),
            (per(config.hc_lowrank)?, DType::F32),
            (per(w.wide)?, DType::F32),
            (per(w.hidden)?, DType::F32),
            (per(w.index_width)?, DType::F32),
            (per(w.kv_width)?, DType::F32),
            (per(w.kv_width)?, DType::F32),
            (id_rows.checked_mul(std::mem::size_of::<i32>())?, DType::Raw),
        ])
    }

    /// Device bytes [`Self::new`] allocates for `rows` rows and `id_rows`
    /// prompt-chunk token ids.
    pub(crate) fn device_bytes(config: &Qwen4Config, rows: usize, id_rows: usize) -> Option<usize> {
        Self::shapes(config, rows, id_rows)?
            .iter()
            .try_fold(0usize, |total, &(elements, dtype)| {
                total.checked_add(elements.checked_mul(dtype.size())?)
            })
    }

    /// [`Self::device_bytes`] per allocation of [`Self::new`], in field
    /// order; `None` on overflow.
    pub(crate) fn allocation_sizes(
        config: &Qwen4Config,
        rows: usize,
        id_rows: usize,
    ) -> Option<Vec<u64>> {
        Self::shapes(config, rows, id_rows)?
            .iter()
            .map(|&(elements, dtype)| u64::try_from(elements.checked_mul(dtype.size())?).ok())
            .collect()
    }

    /// Allocate `rows` rows and `id_rows` prompt-chunk ids for passes of `route`.
    pub(crate) fn new(
        gpu: &mut Gpu,
        config: &Qwen4Config,
        rows: usize,
        id_rows: usize,
        route: AppendRoute,
    ) -> Result<Self, MtpGpuError> {
        if rows == 0 || id_rows == 0 {
            return Err(invalid("MTP append scratch needs at least one row"));
        }
        let shapes = Self::shapes(config, rows, id_rows)
            .ok_or_else(|| invalid("MTP append scratch extent overflow"))?;
        let mut allocated = Vec::with_capacity(MTP_APPEND_TENSORS);
        for (elements, dtype) in shapes {
            match gpu.zeros(&[elements], dtype) {
                Ok(tensor) => allocated.push(tensor),
                Err(error) => {
                    for tensor in allocated {
                        let _ = gpu.free_tensor(tensor);
                    }
                    return Err(error.into());
                }
            }
        }
        let mut tensors = allocated.into_iter();
        let mut next = || tensors.next().expect("append scratch tensor count");
        Ok(Self {
            rows,
            token_ids: next(),
            token_embedding: next(),
            embedding_norm: next(),
            projected_embedding: next(),
            hidden_norm: next(),
            projected_hidden: next(),
            wide: next(),
            hc_normalized: next(),
            hc_low: next(),
            hc_up: next(),
            hc_mixed: next(),
            index: next(),
            qsa_k: next(),
            qsa_v: next(),
            prompt_ids: next(),
            id_rows,
            route,
            host_token_bytes: vec![0; rows * std::mem::size_of::<i32>()],
            host_prompt_ids: vec![0; id_rows * std::mem::size_of::<i32>()],
            borrowed: false,
        })
    }

    /// A second handle on this scratch's device buffers (the drafter's view of the lane store's):
    /// every tensor a non-owning alias of the owner's (`GpuTensor::shallow_clone`), with its
    /// own host staging vectors. The view is freed by dropping it (`free_gpu` is a no-op); the
    /// OWNER's `free_gpu` must outlive every use of the view. Safe to alternate with the owner
    /// because no scratch tensor carries state between two uses: every pass writes each
    /// `rows`-row view it reads (`append_rows`), and the prompt-id buffer is written by
    /// [`Self::upload_prompt_ids`] immediately before the sub-chunk passes that read it, with no
    /// other user of the scratch in between (one driver thread, one stream).
    pub(crate) fn shared_view(&self) -> Self {
        Self {
            rows: self.rows,
            token_ids: self.token_ids.shallow_clone(),
            token_embedding: self.token_embedding.shallow_clone(),
            embedding_norm: self.embedding_norm.shallow_clone(),
            projected_embedding: self.projected_embedding.shallow_clone(),
            hidden_norm: self.hidden_norm.shallow_clone(),
            projected_hidden: self.projected_hidden.shallow_clone(),
            wide: self.wide.shallow_clone(),
            hc_normalized: self.hc_normalized.shallow_clone(),
            hc_low: self.hc_low.shallow_clone(),
            hc_up: self.hc_up.shallow_clone(),
            hc_mixed: self.hc_mixed.shallow_clone(),
            index: self.index.shallow_clone(),
            qsa_k: self.qsa_k.shallow_clone(),
            qsa_v: self.qsa_v.shallow_clone(),
            prompt_ids: self.prompt_ids.shallow_clone(),
            id_rows: self.id_rows,
            route: self.route,
            host_token_bytes: vec![0; self.host_token_bytes.len()],
            host_prompt_ids: vec![0; self.host_prompt_ids.len()],
            borrowed: true,
        }
    }

    /// Upload `tokens` (at most the id-row capacity) as the prompt chunk's i32
    /// ids: the same bytes `append_rows` would upload per sub-chunk. The copy
    /// is a blocking `hipMemcpy`, so call it where the device is already idle
    /// (after the target forward's readback) and after every earlier
    /// `append_rows` that reads the previous chunk's ids has been enqueued.
    pub(crate) fn upload_prompt_ids(
        &mut self,
        gpu: &mut Gpu,
        tokens: &[u32],
    ) -> Result<(), MtpGpuError> {
        if tokens.is_empty() || tokens.len() > self.id_rows {
            return Err(invalid(format!(
                "MTP prompt ids of {} rows need 1..={}",
                tokens.len(),
                self.id_rows
            )));
        }
        for (bytes, &token) in self.host_prompt_ids.chunks_exact_mut(4).zip(tokens) {
            bytes.copy_from_slice(&(token as i32).to_ne_bytes());
        }
        gpu.upload_stream_ordered(
            &self.prompt_ids.buf,
            &self.host_prompt_ids[..tokens.len() * std::mem::size_of::<i32>()],
        )?;
        Ok(())
    }

    /// Non-owning view of `rows` prompt-chunk ids from row `first` of the
    /// last [`Self::upload_prompt_ids`] upload, for `append_rows`'s
    /// `device_ids`. The view must not be freed.
    pub(crate) fn prompt_ids_view(
        &self,
        first: usize,
        rows: usize,
    ) -> Result<GpuTensor, MtpGpuError> {
        match first.checked_add(rows) {
            Some(end) if end <= self.id_rows => Ok(self.prompt_ids.sub_offset(
                first * std::mem::size_of::<i32>(),
                rows * std::mem::size_of::<i32>(),
            )),
            _ => Err(invalid("MTP prompt id view is outside the id capacity")),
        }
    }

    pub(crate) fn free_gpu(self, gpu: &mut Gpu) -> Result<(), MtpGpuError> {
        if self.borrowed {
            return Ok(());
        }
        let tensors = [
            self.token_ids,
            self.token_embedding,
            self.embedding_norm,
            self.projected_embedding,
            self.hidden_norm,
            self.projected_hidden,
            self.wide,
            self.hc_normalized,
            self.hc_low,
            self.hc_up,
            self.hc_mixed,
            self.index,
            self.qsa_k,
            self.qsa_v,
            self.prompt_ids,
        ];
        let mut first = None;
        for tensor in tensors {
            if let Err(error) = gpu.free_tensor(tensor) {
                first.get_or_insert(error);
            }
        }
        first.map_or(Ok(()), |error| Err(error.into()))
    }
}

/// The MTP weights an Append step reads, resolved and shape-checked once for
/// the batched pass (the per-row path resolves the same handles through its
/// `Step` descriptors, `forward_token`).
struct AppendWeights<'a> {
    route: AppendRoute,
    embedding: &'a GpuTensor,
    norm_embedding: &'a GpuTensor,
    norm_hidden: &'a GpuTensor,
    fc_embedding: WeightRef<'a>,
    fc_hidden: WeightRef<'a>,
    /// Attention-side HC read: its norm, down (`wide -> hc_lowrank`) and up
    /// (`hc_lowrank -> wide`) projections.
    hc: Qwen4HyperReadWeights<'a>,
    qsa: Qwen4QsaWeights<'a>,
}

/// The bound native MTP head; a profile without one has no MTP executor.
fn bound_mtp(weights: &Qwen4Weights) -> Result<&crate::weights::Qwen4MtpWeights, MtpGpuError> {
    weights
        .mtp
        .as_ref()
        .ok_or_else(|| invalid("profile has no native MTP head"))
}

impl<'a> AppendWeights<'a> {
    /// `copies` is the head's [`Qwen4MtpGpu::decode_q8`].
    fn resolve(
        gpu: &Gpu,
        weights: &'a Qwen4Weights,
        copies: &'a [GpuTensor],
        config: &Qwen4Config,
        w: &AppendWidths,
    ) -> Result<Self, MtpGpuError> {
        // The geometry and the weights the per-row step binds pick the route
        // (the exact dtypes are checked below), never the profile name: the
        // K = 2560 staged Q8_0 four-branch family, or on gfx1201 and gfx1151 the head
        // whose one-row step runs its `Q8G256` decode copies (all or none are
        // built). Any other head takes the per-row route.
        let route = if w.hidden == MTP_APPEND_HIDDEN {
            AppendRoute::Staged2560
        } else if qwen4_head_decode_copies(&config.profile, &gpu.arch_caps)
            && copies.len() == HEAD_DECODE_Q8_SLOTS
            && copies.iter().all(decode_copy_is_built)
        {
            AppendRoute::DecodeCopiesQ8g
        } else {
            return Err(invalid(format!(
                "MTP batched append is the K = {MTP_APPEND_HIDDEN} staged Q8_0 route ({MTP_APPEND_BRANCHES} HC \
                 branches) or the gfx1201/gfx1151 Q8G256 decode-copy route; profile {} has hidden {} \
                 without decode copies and takes the per-row route",
                config.profile.id(),
                w.hidden
            )));
        };
        if config.hc_count != MTP_APPEND_BRANCHES {
            return Err(invalid("MTP batched append needs four HC branches"));
        }
        // The decode copy the one-row step binds for `slot` (`head_block`'s
        // `head_copy`): the FC projections 11 / 12, the attention HC down / up 0 / 1.
        let copy = |slot: usize, source: WeightRef<'a>| match route {
            AppendRoute::Staged2560 => source,
            AppendRoute::DecodeCopiesQ8g => decode_copy(copies, slot, 1, 1, source),
        };
        let fc_dtype = match route {
            AppendRoute::Staged2560 => DType::BF16,
            AppendRoute::DecodeCopiesQ8g => DType::Q8G256,
        };
        let check = |label: &str,
                     weight: &WeightRef<'_>,
                     dtype: DType,
                     m: usize,
                     k: usize|
         -> Result<(), MtpGpuError> {
            if weight.dtype != dtype || weight.m != m || weight.k != k {
                return Err(invalid(format!(
                    "MTP batched append {label} is {:?} [{}x{}], expected {dtype:?} [{m}x{k}]",
                    weight.dtype, weight.m, weight.k
                )));
            }
            Ok(())
        };
        let embedding = weights.resident(&weights.root.embedding)?;
        if embedding.dtype != DType::Q8_0 {
            return Err(invalid("MTP batched append needs a Q8_0 embedding table"));
        }
        let mtp = bound_mtp(weights)?;
        let fc_embedding = copy(11, dense_ref(weights, &mtp.fc_embedding)?);
        check("fc_embedding", &fc_embedding, fc_dtype, w.hidden, w.hidden)?;
        let fc_hidden = copy(12, dense_ref(weights, &mtp.fc_hidden)?);
        check("fc_hidden", &fc_hidden, fc_dtype, w.hidden, w.hidden)?;
        let mut hc = hyper_desc(weights, &mtp.attn_hyper)?.read;
        hc.input_mix_down = copy(0, hc.input_mix_down);
        hc.input_mix_up = copy(1, hc.input_mix_up);
        if !w.wide.is_multiple_of(32) {
            return Err(invalid("MTP batched append HC down needs K % 32 == 0"));
        }
        // The HC mixers are BF16, or the exact-gfx1201 HC8 sidecar weights (read by
        // `append_hc8_read`), or on the decode-copy route their Q8G256 copies.
        let hc_dtype = |weight: &WeightRef<'_>| match (route, weight.dtype) {
            (AppendRoute::DecodeCopiesQ8g, _) => DType::Q8G256,
            (AppendRoute::Staged2560, DType::HC8E4M3Row) => DType::HC8E4M3Row,
            (AppendRoute::Staged2560, _) => DType::BF16,
        };
        check(
            "HC down",
            &hc.input_mix_down,
            hc_dtype(&hc.input_mix_down),
            config.hc_lowrank,
            w.wide,
        )?;
        check(
            "HC up",
            &hc.input_mix_up,
            hc_dtype(&hc.input_mix_up),
            w.wide,
            config.hc_lowrank,
        )?;
        if hc.input_mix_down.dtype != hc.input_mix_up.dtype {
            return Err(invalid(
                "MTP batched append HC down and up must both be BF16, both HC8 or both Q8G256",
            ));
        }
        if route == AppendRoute::DecodeCopiesQ8g
            && !(Gpu::gemv_q8g_hc_down_admits(hc.input_mix_down.m, hc.input_mix_down.k, 1)
                && Gpu::gemv_q8g_rows_admits(hc.input_mix_up.m, hc.input_mix_up.k, 1)
                && Gpu::gemv_q8g_rows_admits(w.hidden, w.hidden, 1))
        {
            return Err(invalid(
                "MTP batched append: the Q8G256 rows GEMVs do not take the head's FC / HC shapes",
            ));
        }
        let qsa = qsa_desc(weights, &mtp.attention)?;
        // The tiled Q8_0 projection: the K = 2560 staged kernel ([`MTP_APPEND_HIDDEN`],
        // checked first above), or `gemv_q8_0_rows_exact` (the per-row step's `gemv_q8_0` with
        // a row loop), which needs a multi-row kernel for K on this arch.
        if route == AppendRoute::DecodeCopiesQ8g
            && rdna_compute::gemv::q8_0_rows_exact_route(&gpu.arch, w.hidden)
                == rdna_compute::gemv::Q8RowsExactRoute::PerRowSingleton
        {
            return Err(invalid(
                "MTP batched append: no row-exact Q8_0 kernel for the head's QSA K",
            ));
        }
        check(
            "indexer_qk",
            &qsa.indexer_qk,
            DType::Q8_0,
            w.index_width,
            w.hidden,
        )?;
        check("k_proj", &qsa.k, DType::Q8_0, w.kv_width, w.hidden)?;
        check("v_proj", &qsa.v, DType::Q8_0, w.kv_width, w.hidden)?;
        Ok(Self {
            route,
            embedding,
            norm_embedding: weights.resident(&mtp.pre_fc_norm_embedding)?,
            norm_hidden: weights.resident(&mtp.pre_fc_norm_hidden)?,
            fc_embedding,
            fc_hidden,
            hc,
            qsa,
        })
    }
}

/// One dense projection of `append_rows` over `rows` rows (`weight` is
/// `[m, k]`, `x` F32 `[rows, k]`, `y` F32 `[rows, m]`): a BF16 weight on the incumbent
/// `gemm_bf16_xf32_multirow` (G1), or with `det` the fixed-row F16 WMMA
/// `gemm_bf16_xf32_mtp_dense_det_pm`; a Q8G256 decode copy on
/// [`append_q8g_projection`].
fn append_dense_projection(
    gpu: &mut Gpu,
    det: bool,
    weight: &WeightRef<'_>,
    x: &GpuTensor,
    y: &GpuTensor,
    rows: usize,
) -> Result<(), MtpGpuError> {
    if weight.dtype == DType::Q8G256 {
        return append_q8g_projection(gpu, weight, x, y, rows, None);
    }
    if det {
        gpu.gemm_bf16_xf32_mtp_dense_det_pm(weight.buf, x, y, weight.m, weight.k, rows)?;
    } else {
        gpu.gemm_bf16_xf32_multirow(weight.buf, x, y, weight.m, weight.k, rows)?;
    }
    Ok(())
}

/// A Q8G256 decode-copy projection of `append_rows` ([`AppendRoute::DecodeCopiesQ8g`]) over
/// `rows` rows (`weight` `[m, k]`, `x` F32 `[rows, k]`, `y` F32 `[rows, m]`) in launcher calls of
/// at most [`MTP_FILL_ROWS_Q8G`] rows: `gemv_q8g_rows`, or with `hc_act` (the attention HC read
/// down's activation scale) the K-split `gemv_q8g_hc_down_rows`. Each launcher writes every row
/// bitwise its `rows == 1` launch on that row, which is the launch the per-row Append's
/// projection (`project_weight`) and HC read down make.
fn append_q8g_projection(
    gpu: &mut Gpu,
    weight: &WeightRef<'_>,
    x: &GpuTensor,
    y: &GpuTensor,
    rows: usize,
    hc_act: Option<f32>,
) -> Result<(), MtpGpuError> {
    let (m, k) = (weight.m, weight.k);
    if hc_act.is_none() && gpu.try_q8g_mtp_prompt_fc(weight.buf, x, y, m, k, rows)? {
        return Ok(());
    }
    let mut first = 0;
    while first < rows {
        let n = (rows - first).min(MTP_FILL_ROWS_Q8G);
        let xs = x.sub_offset(first * k, n * k);
        let ys = y.sub_offset(first * m, n * m);
        match hc_act {
            Some(scale) => gpu.gemv_q8g_hc_down_rows(weight.buf, &xs, &ys, m, k, Some(scale), n)?,
            None => gpu.gemv_q8g_rows(weight.buf, &xs, &ys, m, k, n)?,
        }
        first += n;
    }
    Ok(())
}

/// The batched append's HC read down + up projections on the HC8 sidecar weights: `rows` rows in
/// `hc8::MAX_ROWS` slices (the kernel is row-invariant, so a row's bytes do not depend on its
/// slice). Down applies hc_act (scale 1/branches) in its epilogue into `low`, up reads `low` into
/// `up`. The DET route is exact gfx1151 (F16 shadows of BF16 weights) and HC8 is exact gfx1201, so
/// the pair is refused by name rather than read as BF16.
#[allow(clippy::too_many_arguments)]
fn append_hc8_read(
    gpu: &mut Gpu,
    det: bool,
    hc: &Qwen4HyperReadWeights<'_>,
    normalized: &GpuTensor,
    low: &GpuTensor,
    up: &GpuTensor,
    rows: usize,
    branches: usize,
) -> Result<(), MtpGpuError> {
    if det {
        return Err(invalid(
            "MTP DET append reads BF16 HC mixers; the HC8 sidecar weights are exact gfx1201, DET is exact gfx1151",
        ));
    }
    let (down, upw) = (&hc.input_mix_down, &hc.input_mix_up);
    if down.dtype != DType::HC8E4M3Row || upw.dtype != DType::HC8E4M3Row {
        return Err(invalid("MTP HC8 append needs both HC mixers as HC8E4M3Row"));
    }
    let (wide, rank) = (down.k, down.m);
    let mut start = 0;
    while start < rows {
        let take = (rows - start).min(rdna_compute::hc8::MAX_ROWS);
        let x = normalized.sub_offset(start * wide, take * wide);
        let l = low.sub_offset(start * rank, take * rank);
        let u = up.sub_offset(start * wide, take * wide);
        gpu.hc8_gemm_tensor(
            down.buf,
            down.m,
            down.k,
            &x,
            &l,
            take,
            Some(1.0 / branches as f32),
        )?;
        gpu.hc8_gemm_tensor(upw.buf, upw.m, upw.k, &l, &u, take, None)?;
        start += take;
    }
    Ok(())
}

/// F32 elements of every subview the shared HC read takes from its `up`
/// buffer for `rows` rows: the F32 up projection (`rows × wide`), and on the
/// WMMA read route the packed BF16 `low`, staged as a `rows × rank` view of
/// the same F32 tensor before its dtype is relabelled (`layer_ops.rs`
/// `execute_hyper_read_inner`). The up weight itself is never staged here.
fn hc_up_elements(rows: usize, wide: usize, rank: usize) -> Option<usize> {
    Some(rows.checked_mul(wide)?.max(rows.checked_mul(rank)?))
}

/// Refuse an HC read whose `up` subviews exceed the allocated scratch.
fn require_hc_up(up: &GpuTensor, rows: usize, wide: usize, rank: usize) -> Result<(), MtpGpuError> {
    let needed =
        hc_up_elements(rows, wide, rank).ok_or_else(|| invalid("MTP HC up extent overflow"))?;
    let needed_bytes = needed
        .checked_mul(DType::F32.size())
        .ok_or_else(|| invalid("MTP HC up extent overflow"))?;
    if up.dtype != DType::F32 || up.numel() < needed || up.buf.size() < needed_bytes {
        return Err(invalid(format!(
            "MTP HC up scratch holds {} F32 elements; {rows} HC rows use {needed}",
            up.numel()
        )));
    }
    Ok(())
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MtpSnapshotDimensions {
    max_seq: usize,
    selected_capacity: usize,
    shape_hash: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MtpStateMark {
    full_len: usize,
    raw_len: usize,
    pooled_len: usize,
    selected_len: usize,
    position: usize,
    step_index: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MtpGpuStateSnapshot {
    model_id: u64,
    request_epoch: u64,
    state_generation: u64,
    arena_generation: u64,
    dimensions: MtpSnapshotDimensions,
}

/// Reusable model-owned MTP rollback storage.  Full KV, raw index, and pooled
/// arenas are append-only; only selected indices and the wide hidden carry are
/// copied because those buffers are overwritten by each forward.
struct MtpGpuStateSnapshotArena {
    selected_indices: GpuTensor,
    selected_len_out: GpuTensor,
    wide_hidden: GpuTensor,
    mark: MtpStateMark,
    model_id: u64,
    active: bool,
    /// The entry stays active after a committed window so the window can
    /// still be rolled back (`retain_validated`).
    retained: bool,
    generation: u64,
}

impl MtpGpuStateSnapshotArena {
    fn new(
        gpu: &mut Gpu,
        selected_indices: &GpuTensor,
        selected_len_out: &GpuTensor,
        wide_hidden: &GpuTensor,
        model_id: u64,
        mark: MtpStateMark,
    ) -> Result<Self, MtpGpuError> {
        let selected_backup = gpu.zeros(&[selected_indices.numel()], DType::Raw)?;
        let selected_len_backup = match gpu.zeros(&[selected_len_out.numel()], DType::Raw) {
            Ok(tensor) => tensor,
            Err(error) => {
                let _ = gpu.free_tensor(selected_backup);
                return Err(error.into());
            }
        };
        let wide_backup = match gpu.zeros(&[wide_hidden.numel()], DType::F32) {
            Ok(tensor) => tensor,
            Err(error) => {
                let _ = gpu.free_tensor(selected_backup);
                let _ = gpu.free_tensor(selected_len_backup);
                return Err(error.into());
            }
        };
        Ok(Self {
            selected_indices: selected_backup,
            selected_len_out: selected_len_backup,
            wide_hidden: wide_backup,
            mark,
            model_id,
            active: false,
            retained: false,
            generation: 0,
        })
    }

    fn dimensions(state: &MtpGpuState) -> MtpSnapshotDimensions {
        let mut hash = 0xcbf29ce484222325u64;
        let mut mix = |value: usize| {
            hash ^= value as u64;
            hash = hash.wrapping_mul(0x100000001b3);
        };
        mix(state.full_capacity);
        mix(state.raw_capacity);
        mix(state.pooled_capacity);
        mix(state.selected_capacity);
        mix(state.full_keys.numel());
        mix(state.full_values.numel());
        mix(state.raw_index_keys.numel());
        mix(state.pooled_keys.numel());
        mix(state.selected_indices.numel());
        mix(state.selected_indices.buf.size());
        mix(state.selected_len_out.numel());
        mix(state.selected_len_out.buf.size());
        mix(state.wide_hidden.numel());
        mix(state.wide_hidden.buf.size());
        MtpSnapshotDimensions {
            max_seq: state.full_capacity,
            selected_capacity: state.selected_capacity,
            shape_hash: hash,
        }
    }

    fn validate_layout(&self, state: &MtpGpuState) -> Result<(), MtpGpuError> {
        // Allocation capacities can differ for equal-shaped tensors.
        if self.selected_indices.numel() != state.selected_indices.numel()
            || self.selected_len_out.numel() != state.selected_len_out.numel()
            || self.wide_hidden.numel() != state.wide_hidden.numel()
        {
            return Err(invalid("MTP snapshot arena shape mismatch"));
        }
        Ok(())
    }

    fn validate_ticket(
        &self,
        state: &MtpGpuState,
        ticket: &MtpGpuStateSnapshot,
    ) -> Result<(), MtpGpuError> {
        if !self.active {
            return Err(invalid("MTP snapshot ticket is inactive or consumed"));
        }
        if ticket.model_id != self.model_id
            || ticket.model_id != state.model_id
            || ticket.request_epoch != state.request_epoch
            || ticket.state_generation != state.generation
            || ticket.arena_generation != self.generation
            || ticket.dimensions != Self::dimensions(state)
        {
            return Err(invalid("MTP snapshot ticket does not belong to this state"));
        }
        validate_mtp_mark(&self.mark, state)?;
        self.validate_layout(state)
    }

    fn invalidate(&mut self) {
        self.active = false;
        self.retained = false;
        self.generation = self.generation.wrapping_add(1);
    }

    fn free_gpu(self, gpu: &mut Gpu) -> Option<hip_bridge::HipError> {
        let mut first = None;
        for tensor in [
            self.selected_indices,
            self.selected_len_out,
            self.wide_hidden,
        ] {
            if let Err(error) = gpu.free_tensor(tensor) {
                first.get_or_insert(error);
            }
        }
        first
    }
}

fn validate_mtp_mark(mark: &MtpStateMark, state: &MtpGpuState) -> Result<(), MtpGpuError> {
    if mark.full_len > state.full_capacity
        || mark.raw_len > state.raw_capacity
        || mark.pooled_len > state.pooled_capacity
        || mark.selected_len > state.selected_capacity
        || mark.position > state.full_capacity
    {
        return Err(invalid("MTP snapshot mark exceeds state capacity"));
    }
    Ok(())
}

/// Word 0 of an MTP session capture at `position`: the position plus one when
/// the boundary row was saved for exactly that position, else 0 (the row is
/// stale and a restore refuses the snapshot).
fn boundary_word(saved: Option<usize>, position: usize) -> u64 {
    match saved {
        Some(saved) if saved == position => position as u64 + 1,
        _ => 0,
    }
}

/// Whether word 0 of a snapshot at `position` names a boundary row saved for
/// that position.
fn boundary_word_names(word: u64, position: usize) -> bool {
    word == position as u64 + 1
}

/// Map more of one VMM context arena so it covers `rows` rows of a
/// `capacity`-row tensor (byte stride = reserved size / capacity), by the
/// shared [`KvChunkPlan`] policy, and zero the newly mapped bytes.
fn grow_context_arena(
    gpu: &mut Gpu,
    tensor: &mut GpuTensor,
    capacity: usize,
    rows: usize,
) -> Result<(), MtpGpuError> {
    let mapped = gpu
        .vmm_mapped_bytes(tensor)
        .ok_or_else(|| invalid("MTP QSA arena is not a registered VMM owner"))?;
    let granularity = gpu
        .vmm_granularity(tensor)
        .ok_or_else(|| invalid("MTP QSA arena has no VMM granularity"))?;
    let plan = KvChunkPlan::new(
        tensor.byte_size() / capacity,
        capacity,
        DEFAULT_KV_CHUNK_TOKENS,
        granularity,
        DEFAULT_VMM_PHYSICAL_CHUNK_BYTES,
    )
    .map_err(|error| invalid(format!("MTP QSA chunk plan: {error}")))?;
    let Some(growth) = plan
        .growth(mapped, rows)
        .map_err(|error| invalid(format!("MTP QSA growth: {error}")))?
    else {
        return Ok(());
    };
    let device_id = gpu.device_id;
    gpu.grow_vmm_tensor(tensor, growth.size_bytes, &[device_id])?;
    // The accessible prefix stops at the logical size even when the last
    // page maps past it.
    let end = (growth.offset_bytes + growth.size_bytes).min(tensor.buf.size());
    if end > growth.offset_bytes {
        let element = tensor.dtype.size();
        let fresh = tensor.sub_offset(
            growth.offset_bytes / element,
            (end - growth.offset_bytes) / element,
        );
        gpu.memset_stream_ordered(&fresh.buf, 0, fresh.buf.size())?;
    }
    Ok(())
}

/// Device-resident bounded QSA state for the one MTP attention layer.
pub struct MtpGpuState {
    full_keys: GpuTensor,
    full_values: GpuTensor,
    raw_index_keys: GpuTensor,
    pooled_keys: GpuTensor,
    selected_indices: GpuTensor,
    selected_len_out: GpuTensor,
    wide_hidden: GpuTensor,
    /// The target's boundary hidden (row `position - 1`) kept for the
    /// session snapshot; no snapshot backup of its own.
    boundary_hidden: GpuTensor,
    full_capacity: usize,
    raw_capacity: usize,
    pooled_capacity: usize,
    selected_capacity: usize,
    /// Index compression ratio: one pooled row per `compress` tokens.
    compress: usize,
    backend: Qwen4KvBackend,
    /// Tokens every context arena's mapped prefix covers (the fast no-growth
    /// gate); legacy storage covers its full capacity.
    mapped_tokens: usize,
    position: usize,
    full_len: usize,
    raw_len: usize,
    pooled_len: usize,
    selected_len: usize,
    step_index: usize,
    request_epoch: u64,
    /// Position `boundary_hidden` was saved for ([`Self::save_boundary_hidden`]),
    /// or restored with at a session restore.
    boundary_saved: Option<usize>,
    /// Set by a session restore whose snapshot held a boundary row for its
    /// position, until [`Self::restore_boundary_hidden`] takes it.
    boundary_restored: Option<usize>,
    generation: u64,
    model_id: u64,
    snapshot_arena: MtpGpuStateSnapshotArena,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MtpStateParityMetadata {
    pub(crate) full_len: usize,
    pub(crate) raw_len: usize,
    pub(crate) pooled_len: usize,
    pub(crate) selected_len: usize,
    pub(crate) position: usize,
    pub(crate) step_index: usize,
}

pub(crate) struct MtpStateParityBuffers<'a> {
    pub(crate) full_keys: &'a GpuTensor,
    pub(crate) full_values: &'a GpuTensor,
    pub(crate) raw_index_keys: &'a GpuTensor,
    pub(crate) pooled_keys: &'a GpuTensor,
    pub(crate) selected_indices: &'a GpuTensor,
    pub(crate) selected_len_out: &'a GpuTensor,
    pub(crate) wide_hidden: &'a GpuTensor,
}

impl MtpStateParityMetadata {
    fn from_state(state: &MtpGpuState) -> Self {
        Self {
            full_len: state.full_len,
            raw_len: state.raw_len,
            pooled_len: state.pooled_len,
            selected_len: state.selected_len,
            position: state.position,
            step_index: state.step_index,
        }
    }
}

impl MtpGpuState {
    fn mark(&self) -> MtpStateMark {
        MtpStateMark {
            full_len: self.full_len,
            raw_len: self.raw_len,
            pooled_len: self.pooled_len,
            selected_len: self.selected_len,
            position: self.position,
            step_index: self.step_index,
        }
    }
    /// Device bytes [`Self::new_with_backend`] commits: the context-sized
    /// QSA arenas as `context` commits them (legacy: all of them; VMM: the
    /// first chunk's mapped pages, the rest being virtual until forwards
    /// map it), then the selection and wide-hidden carry, twice with their
    /// snapshot backups, and the one target boundary-hidden row.
    pub(crate) fn device_bytes(
        config: &Qwen4Config,
        context: &Qwen4ContextCommit,
    ) -> Option<usize> {
        let row = config
            .hc_count
            .checked_mul(config.hidden_size)?
            .checked_mul(std::mem::size_of::<f32>())?;
        let carry = config
            .qsa_selected_capacity()
            .checked_mul(std::mem::size_of::<i32>())?
            .checked_add(std::mem::size_of::<i32>())?
            .checked_add(row)?;
        context
            .committed_layer_bytes(config, QsaKvFormat::F32)?
            .checked_add(carry.checked_mul(2)?)?
            .checked_add(row)
    }

    /// [`Self::device_bytes`] per allocation of [`Self::new_with_backend`]
    /// and [`MtpGpuStateSnapshotArena::new`], in that order: the four context
    /// arenas as `context` commits them (legacy: whole; VMM: each arena's
    /// mapped pages, pooled keys by `ceil(tokens / compress)` rows), the
    /// selection, its length word and the wide hidden carry, the target
    /// boundary-hidden row, then the snapshot backups of the selection, the
    /// length word and the wide hidden. Zero-byte entries are omitted.
    pub(crate) fn allocation_sizes(
        config: &Qwen4Config,
        context: &Qwen4ContextCommit,
    ) -> Option<Vec<u64>> {
        let compress = config.indexer_compress_ratio;
        if compress == 0 {
            return None;
        }
        let f32_bytes = std::mem::size_of::<f32>();
        let row = config
            .hc_count
            .checked_mul(config.hidden_size)?
            .checked_mul(f32_bytes)?;
        let selected = config
            .qsa_selected_capacity()
            .checked_mul(std::mem::size_of::<i32>())?;
        let length = std::mem::size_of::<i32>();
        let kv_row = QsaKvFormat::F32.kv_row_bytes(config.num_key_value_heads, config.head_dim);
        let index_row = config
            .indexer_kv_heads
            .checked_mul(config.indexer_head_dim)?
            .checked_mul(QsaKvFormat::F32.index_dtype().size())?;
        let pooled_rows = context.max_seq.div_ceil(compress);
        let pooled_tokens = context.tokens.div_ceil(compress);
        let arena = |row_bytes: usize, rows: usize, tokens: usize| -> Option<usize> {
            match context.backend {
                Qwen4KvBackend::Legacy => row_bytes.checked_mul(rows),
                Qwen4KvBackend::Vmm => crate::state::vmm_context_arena_mapped_bytes(
                    row_bytes,
                    rows,
                    tokens,
                    context.granularity,
                ),
            }
        };
        let sizes = [
            arena(kv_row, context.max_seq, context.tokens)?,
            arena(kv_row, context.max_seq, context.tokens)?,
            arena(index_row, context.max_seq, context.tokens)?,
            arena(index_row, pooled_rows, pooled_tokens)?,
            selected,
            length,
            row,
            row,
            selected,
            length,
            row,
        ];
        sizes
            .into_iter()
            .filter(|&bytes| bytes > 0)
            .map(|bytes| u64::try_from(bytes).ok())
            .collect()
    }
    /// Legacy full-capacity state; see [`Self::new_with_backend`].
    pub(crate) fn new(
        gpu: &mut Gpu,
        config: &Qwen4Config,
        max_seq: usize,
    ) -> Result<Self, MtpGpuError> {
        Self::new_with_backend(gpu, config, max_seq, Qwen4KvBackend::Legacy)
    }

    /// State whose context arenas (full K/V, raw and pooled index keys) are
    /// `backend` storage of `max_seq` logical tokens: legacy arenas are full
    /// zeroed allocations; VMM arenas reserve that VA and map nothing until
    /// [`Self::ensure_mapped_capacity`]. The fixed carry is always allocated.
    pub(crate) fn new_with_backend(
        gpu: &mut Gpu,
        config: &Qwen4Config,
        max_seq: usize,
        backend: Qwen4KvBackend,
    ) -> Result<Self, MtpGpuError> {
        let full_width = config.num_key_value_heads * config.head_dim;
        let raw_width = config.indexer_kv_heads * config.indexer_head_dim;
        let compress = config.indexer_compress_ratio;
        let pooled_capacity = max_seq.div_ceil(compress);
        let selected_capacity = config.qsa_selected_capacity();
        let device_id = gpu.device_id;
        let shapes = [
            (max_seq * full_width, DType::F32, true),
            (max_seq * full_width, DType::F32, true),
            (max_seq * raw_width, DType::F32, true),
            (pooled_capacity * raw_width, DType::F32, true),
            (
                selected_capacity * std::mem::size_of::<i32>(),
                DType::Raw,
                false,
            ),
            (std::mem::size_of::<i32>(), DType::Raw, false),
            (config.hc_count * config.hidden_size, DType::F32, false),
            (config.hc_count * config.hidden_size, DType::F32, false),
        ];
        let mut allocated = Vec::with_capacity(shapes.len());
        for (elements, dtype, context) in shapes {
            let tensor = match (context, backend) {
                // SAFETY: every access to a VMM context arena is bounded by
                // `mapped_tokens`, which `ensure_mapped_capacity` raises only
                // after mapping and zeroing the covering pages.
                (true, Qwen4KvBackend::Vmm) => unsafe {
                    gpu.alloc_vmm_tensor(&[elements], dtype, 0, &[device_id])
                },
                _ => gpu.zeros(&[elements], dtype),
            };
            match tensor {
                Ok(tensor) => allocated.push(tensor),
                Err(error) => {
                    for tensor in allocated {
                        let _ = gpu.free_tensor(tensor);
                    }
                    return Err(error.into());
                }
            }
        }
        let mut tensors = allocated.into_iter();
        let mut next = || tensors.next().expect("one tensor per MTP state shape");
        let (full_keys, full_values, raw_index_keys, pooled_keys) =
            (next(), next(), next(), next());
        let (selected_indices, selected_len_out, wide_hidden, boundary_hidden) =
            (next(), next(), next(), next());
        let model_id = next_mtp_model_id();
        let snapshot_arena = match MtpGpuStateSnapshotArena::new(
            gpu,
            &selected_indices,
            &selected_len_out,
            &wide_hidden,
            model_id,
            MtpStateMark {
                full_len: 0,
                raw_len: 0,
                pooled_len: 0,
                selected_len: 0,
                position: 0,
                step_index: 0,
            },
        ) {
            Ok(arena) => arena,
            Err(error) => {
                for tensor in [
                    full_keys,
                    full_values,
                    raw_index_keys,
                    pooled_keys,
                    selected_indices,
                    selected_len_out,
                    wide_hidden,
                    boundary_hidden,
                ] {
                    let _ = gpu.free_tensor(tensor);
                }
                return Err(error);
            }
        };
        Ok(Self {
            full_keys,
            full_values,
            raw_index_keys,
            pooled_keys,
            selected_indices,
            selected_len_out,
            wide_hidden,
            boundary_hidden,
            full_capacity: max_seq,
            raw_capacity: max_seq,
            pooled_capacity,
            selected_capacity,
            compress,
            backend,
            mapped_tokens: match backend {
                Qwen4KvBackend::Legacy => max_seq,
                Qwen4KvBackend::Vmm => 0,
            },
            position: 0,
            full_len: 0,
            raw_len: 0,
            pooled_len: 0,
            selected_len: 0,
            step_index: 0,
            request_epoch: 0,
            generation: 0,
            model_id,
            snapshot_arena,
            boundary_saved: None,
            boundary_restored: None,
        })
    }

    /// Map (VMM) the context arenas to cover tokens `0..required_tokens`
    /// before any access to them: full K/V and raw index keys by token,
    /// pooled keys by `ceil(required_tokens / compress)` blocks, each with its
    /// own byte stride and the shared [`KvChunkPlan`] growth policy. Newly
    /// mapped pages are zeroed, as legacy arenas are. A request beyond the
    /// admitted capacity is refused before any mapping; legacy storage only
    /// checks that bound. Never maps during graph capture. After a failed
    /// map the completed arenas stay mapped and the coverage is unchanged.
    pub(crate) fn ensure_mapped_capacity(
        &mut self,
        gpu: &mut Gpu,
        required_tokens: usize,
    ) -> Result<(), MtpGpuError> {
        if required_tokens > self.full_capacity {
            return Err(invalid(format!(
                "MTP QSA requires {required_tokens} tokens; admitted capacity is {}",
                self.full_capacity
            )));
        }
        if required_tokens <= self.mapped_tokens {
            return Ok(());
        }
        // Legacy coverage is the full capacity, so only VMM reaches here.
        if gpu.graphs.capture_mode {
            return Err(invalid("MTP QSA growth requested during graph capture"));
        }
        let pooled_required = required_tokens.div_ceil(self.compress);
        let (full, raw, pooled) = (self.full_capacity, self.raw_capacity, self.pooled_capacity);
        for (tensor, capacity, rows) in [
            (&mut self.full_keys, full, required_tokens),
            (&mut self.full_values, full, required_tokens),
            (&mut self.raw_index_keys, raw, required_tokens),
            (&mut self.pooled_keys, pooled, pooled_required),
        ] {
            grow_context_arena(gpu, tensor, capacity, rows)?;
        }
        self.mapped_tokens = self.mapped_token_coverage(gpu)?;
        debug_assert!(self.mapped_tokens >= required_tokens);
        Ok(())
    }

    /// Admitted token capacity of the context arenas (the bound
    /// [`Self::ensure_mapped_capacity`] refuses above).
    pub(crate) fn context_capacity(&self) -> usize {
        self.full_capacity
    }

    /// Tokens every context arena's mapped prefix covers.
    fn mapped_token_coverage(&self, gpu: &Gpu) -> Result<usize, MtpGpuError> {
        let rows = |tensor: &GpuTensor, capacity: usize| -> Result<usize, MtpGpuError> {
            let mapped = gpu
                .vmm_mapped_bytes(tensor)
                .ok_or_else(|| invalid("MTP QSA arena is not a registered VMM owner"))?;
            Ok((mapped / (tensor.byte_size() / capacity)).min(capacity))
        };
        let full = rows(&self.full_keys, self.full_capacity)?
            .min(rows(&self.full_values, self.full_capacity)?)
            .min(rows(&self.raw_index_keys, self.raw_capacity)?);
        let pooled = rows(&self.pooled_keys, self.pooled_capacity)?
            .saturating_mul(self.compress)
            .min(self.full_capacity);
        Ok(full.min(pooled))
    }

    /// Physical bytes committed to the context arenas: the mapped prefixes
    /// (VMM), or the full allocations (legacy).
    pub(crate) fn mapped_context_bytes(&self, gpu: &Gpu) -> Result<usize, MtpGpuError> {
        let arenas = [
            &self.full_keys,
            &self.full_values,
            &self.raw_index_keys,
            &self.pooled_keys,
        ];
        let mut bytes = 0usize;
        for tensor in arenas {
            let committed = match self.backend {
                Qwen4KvBackend::Legacy => tensor.byte_size(),
                Qwen4KvBackend::Vmm => gpu
                    .vmm_mapped_bytes(tensor)
                    .ok_or_else(|| invalid("MTP QSA arena is not a registered VMM owner"))?,
            };
            bytes = bytes
                .checked_add(committed)
                .ok_or_else(|| invalid("MTP QSA mapped bytes overflow"))?;
        }
        Ok(bytes)
    }

    /// Tokens the context arenas may currently be accessed for.
    pub(crate) fn mapped_tokens(&self) -> usize {
        self.mapped_tokens
    }

    pub(crate) fn backend(&self) -> Qwen4KvBackend {
        self.backend
    }

    pub(crate) fn reset(&mut self, gpu: &mut Gpu) -> Result<(), MtpGpuError> {
        self.reset_synced(gpu, true)
    }

    /// [`Self::reset`] that only enqueues its zero-fills into `batch`: the caller owns
    /// the one wait ([`Gpu::memset_batch_sync`], also after a failed reset) and keeps
    /// the state alive until then.
    pub(crate) fn reset_into(
        &mut self,
        gpu: &mut Gpu,
        batch: &mut MemsetBatch,
    ) -> Result<(), MtpGpuError> {
        self.reset_inner(gpu, true, batch)
    }

    /// One reset with its own wait: every fill enqueued, then a single stream wait (paid
    /// even when the reset fails part-way).
    fn reset_synced(&mut self, gpu: &mut Gpu, clear_rows: bool) -> Result<(), MtpGpuError> {
        let mut batch = MemsetBatch::default();
        let reset = self.reset_inner(gpu, clear_rows, &mut batch);
        let synced = gpu.memset_batch_sync(&mut batch).map_err(MtpGpuError::from);
        reset.and(synced)
    }

    /// Cold reset of a side request: as [`Self::reset`] except the
    /// append-only row streams (full K/V, raw index keys, pooled keys) keep
    /// their bytes.
    pub(crate) fn reset_for_side(&mut self, gpu: &mut Gpu) -> Result<(), MtpGpuError> {
        self.reset_synced(gpu, false)
    }

    /// Per-stream row ends of a side request writing tokens `[0, through)`,
    /// in [`Self::session_layout`] stream order: full keys, full values, raw
    /// index keys, pooled keys.
    pub(crate) fn side_request_rows(&self, through: usize) -> Vec<usize> {
        vec![through, through, through, through.div_ceil(self.compress)]
    }

    fn reset_inner(
        &mut self,
        gpu: &mut Gpu,
        clear_rows: bool,
        batch: &mut MemsetBatch,
    ) -> Result<(), MtpGpuError> {
        self.snapshot_arena.invalidate();
        for (index, tensor) in [
            &self.full_keys,
            &self.full_values,
            &self.raw_index_keys,
            &self.pooled_keys,
            &self.selected_indices,
            &self.selected_len_out,
            &self.wide_hidden,
            &self.boundary_hidden,
        ]
        .into_iter()
        .enumerate()
        {
            // The first four are the append-only row streams.
            if !clear_rows && index < 4 {
                continue;
            }
            // An unmapped VMM arena has an empty accessible prefix.
            if tensor.buf.size() > 0 {
                gpu.memset_batched(batch, &tensor.buf, 0, tensor.buf.size())?;
            }
        }
        self.position = 0;
        self.full_len = 0;
        self.raw_len = 0;
        self.pooled_len = 0;
        self.selected_len = 0;
        self.step_index = 0;
        self.boundary_saved = None;
        self.boundary_restored = None;
        self.request_epoch = self.request_epoch.wrapping_add(1);
        self.generation = self.generation.wrapping_add(1);
        Ok(())
    }

    /// A snapshot ticket of this state's arena is outstanding.
    pub(crate) fn snapshot_active(&self) -> bool {
        self.snapshot_arena.active && !self.snapshot_arena.retained
    }

    pub(crate) fn snapshot(&mut self, gpu: &mut Gpu) -> Result<MtpGpuStateSnapshot, MtpGpuError> {
        // A retained entry belongs to a window already committed: the next
        // snapshot supersedes it (its tickets stop validating).
        self.release_retained();
        let dimensions = MtpGpuStateSnapshotArena::dimensions(self);
        let mark = self.mark();
        {
            let arena = &self.snapshot_arena;
            if arena.active {
                return Err(invalid("MTP snapshot arena is already active"));
            }
            if arena.model_id != self.model_id {
                return Err(invalid("MTP snapshot arena model mismatch"));
            }
            arena.validate_layout(self)?;
        }
        validate_mtp_mark(&mark, self)?;
        let arena_generation = self.snapshot_arena.generation;
        let result = (|| -> Result<(), MtpGpuError> {
            copy_tensors(
                gpu,
                &[
                    (
                        &self.selected_indices,
                        &self.snapshot_arena.selected_indices,
                        self.selected_indices.byte_size(),
                    ),
                    (
                        &self.selected_len_out,
                        &self.snapshot_arena.selected_len_out,
                        self.selected_len_out.byte_size(),
                    ),
                    (
                        &self.wide_hidden,
                        &self.snapshot_arena.wide_hidden,
                        self.wide_hidden.byte_size(),
                    ),
                ],
            )?;
            self.snapshot_arena.mark = mark;
            self.snapshot_arena.active = true;
            Ok(())
        })();
        if let Err(error) = result {
            self.snapshot_arena.invalidate();
            return Err(error);
        }
        Ok(MtpGpuStateSnapshot {
            model_id: self.model_id,
            request_epoch: self.request_epoch,
            state_generation: self.generation,
            arena_generation,
            dimensions,
        })
    }

    fn restore_impl(
        &mut self,
        gpu: &mut Gpu,
        snapshot: MtpGpuStateSnapshot,
        consume: bool,
    ) -> Result<(), MtpGpuError> {
        {
            let arena = &self.snapshot_arena;
            arena.validate_ticket(self, &snapshot)?;
        }
        let mark = self.snapshot_arena.mark;
        let result = (|| -> Result<(), MtpGpuError> {
            copy_tensors(
                gpu,
                &[
                    (
                        &self.snapshot_arena.selected_indices,
                        &self.selected_indices,
                        self.selected_indices.byte_size(),
                    ),
                    (
                        &self.snapshot_arena.selected_len_out,
                        &self.selected_len_out,
                        self.selected_len_out.byte_size(),
                    ),
                    (
                        &self.snapshot_arena.wide_hidden,
                        &self.wide_hidden,
                        self.wide_hidden.byte_size(),
                    ),
                ],
            )?;
            self.full_len = mark.full_len;
            self.raw_len = mark.raw_len;
            self.pooled_len = mark.pooled_len;
            self.selected_len = mark.selected_len;
            self.position = mark.position;
            self.step_index = mark.step_index;
            if consume {
                self.snapshot_arena.invalidate();
            }
            Ok(())
        })();
        if result.is_err() && consume {
            self.snapshot_arena.invalidate();
        }
        result
    }

    pub(crate) fn restore(
        &mut self,
        gpu: &mut Gpu,
        snapshot: MtpGpuStateSnapshot,
    ) -> Result<(), MtpGpuError> {
        self.restore_impl(gpu, snapshot, true)
    }

    pub(crate) fn restore_retain(
        &mut self,
        gpu: &mut Gpu,
        snapshot: MtpGpuStateSnapshot,
    ) -> Result<(), MtpGpuError> {
        self.restore_impl(gpu, snapshot, false)
    }

    /// Keep the first `keep` tokens consumed since the ticket's mark,
    /// retaining the ticket. The K/V, raw and pooled key arenas are append
    /// storage (later rows are invisible until overwritten; a block is
    /// re-pooled when its last row is appended again), and the selection and
    /// own hidden are rebuilt by the next window's first step, so only the
    /// marks move. The selection length is capped at the kept position: a
    /// selection never covers more rows than are visible.
    pub(crate) fn truncate_retain(
        &mut self,
        snapshot: MtpGpuStateSnapshot,
        keep: usize,
        compress: usize,
    ) -> Result<(), MtpGpuError> {
        self.snapshot_arena.validate_ticket(self, &snapshot)?;
        let mark = self.snapshot_arena.mark;
        let position = mark.position + keep;
        if position > self.position {
            return Err(invalid(format!(
                "MTP truncate to {position} is past the consumed end {}",
                self.position
            )));
        }
        self.position = position;
        self.full_len = position;
        self.raw_len = position;
        self.pooled_len = position / compress;
        self.selected_len = self.selected_len.min(position);
        self.step_index = mark.step_index.wrapping_add(keep);
        Ok(())
    }

    pub(crate) fn validate_commit(&self, snapshot: MtpGpuStateSnapshot) -> Result<(), MtpGpuError> {
        self.snapshot_arena.validate_ticket(self, &snapshot)
    }

    pub(crate) fn commit_validated(&mut self, _snapshot: MtpGpuStateSnapshot) {
        debug_assert!(
            self.snapshot_arena.active,
            "MTP commit_validated requires an active snapshot"
        );
        self.snapshot_arena.invalidate();
    }

    /// Keep a validated ticket's arena entry active after a committed
    /// window so a terminal stop inside it can still restore the head. The
    /// next [`Self::snapshot`], any reset or a session restore drops it.
    pub(crate) fn retain_validated(&mut self, _snapshot: MtpGpuStateSnapshot) {
        debug_assert!(
            self.snapshot_arena.active,
            "MTP retain_validated requires an active snapshot"
        );
        self.snapshot_arena.retained = true;
    }

    /// Drop the retained arena entry, if any (a no-op otherwise).
    pub(crate) fn release_retained(&mut self) {
        if self.snapshot_arena.retained {
            self.snapshot_arena.invalidate();
        }
    }
    #[cfg(test)]
    fn commit(&mut self, snapshot: MtpGpuStateSnapshot) -> Result<(), MtpGpuError> {
        self.validate_commit(snapshot)?;
        self.commit_validated(snapshot);
        Ok(())
    }

    pub(crate) fn position(&self) -> usize {
        self.position
    }

    pub(crate) fn parity_metadata(&self) -> MtpStateParityMetadata {
        MtpStateParityMetadata::from_state(self)
    }

    pub(crate) fn parity_buffers(&self) -> MtpStateParityBuffers<'_> {
        MtpStateParityBuffers {
            full_keys: &self.full_keys,
            full_values: &self.full_values,
            raw_index_keys: &self.raw_index_keys,
            pooled_keys: &self.pooled_keys,
            selected_indices: &self.selected_indices,
            selected_len_out: &self.selected_len_out,
            wide_hidden: &self.wide_hidden,
        }
    }

    pub(crate) fn parity_set_metadata(&mut self, metadata: MtpStateParityMetadata) {
        self.full_len = metadata.full_len;
        self.raw_len = metadata.raw_len;
        self.pooled_len = metadata.pooled_len;
        self.selected_len = metadata.selected_len;
        self.position = metadata.position;
        self.step_index = metadata.step_index;
    }

    /// Layout of the state at `mark`: full K/V, raw and pooled rows below it,
    /// then selection, device selected length, wide hidden and the target
    /// boundary hidden.
    fn session_layout(&self, mark: &MtpStateMark) -> StateLayout<'_> {
        StateLayout {
            fixed: vec![
                whole_part(&self.selected_indices),
                whole_part(&self.selected_len_out),
                whole_part(&self.wide_hidden),
                whole_part(&self.boundary_hidden),
            ],
            rows: [
                (&self.full_keys, self.full_capacity, mark.full_len),
                (&self.full_values, self.full_capacity, mark.full_len),
                (&self.raw_index_keys, self.raw_capacity, mark.raw_len),
                (&self.pooled_keys, self.pooled_capacity, mark.pooled_len),
            ]
            .into_iter()
            .map(|(tensor, capacity, rows)| RowStream {
                buf: &tensor.buf,
                row_bytes: tensor.byte_size() / capacity,
                rows,
            })
            .collect(),
        }
    }

    /// Session-cache capture: `MTP_SESSION_WORDS` metadata words and the
    /// device ranges of the live state. Word 0 is the boundary row's
    /// position plus one when [`Self::save_boundary_hidden`] saved it for
    /// exactly this position, else 0 (the row is then stale). A capture
    /// without the row is allowed (digest contexts read it only), but such a
    /// snapshot is refused by every restore ([`Self::parse_session_mark`]).
    fn session_parts(&self) -> Result<(Vec<u64>, StateLayout<'_>), MtpGpuError> {
        let mark = self.mark();
        validate_mtp_mark(&mark, self)?;
        let words = [
            mark.full_len,
            mark.raw_len,
            mark.pooled_len,
            mark.selected_len,
            mark.position,
            mark.step_index,
        ]
        .map(|value| value as u64);
        let boundary = boundary_word(self.boundary_saved, mark.position);
        Ok((
            [boundary].into_iter().chain(words).collect(),
            self.session_layout(&mark),
        ))
    }

    fn parse_session_mark(&self, words: &[u64]) -> Result<MtpStateMark, MtpGpuError> {
        if words.len() != MTP_SESSION_WORDS {
            return Err(invalid("MTP session snapshot shape mismatch"));
        }
        let mark = MtpStateMark {
            full_len: words[1] as usize,
            raw_len: words[2] as usize,
            pooled_len: words[3] as usize,
            selected_len: words[4] as usize,
            position: words[5] as usize,
            step_index: words[6] as usize,
        };
        validate_mtp_mark(&mark, self)?;
        // Word 0 is the boundary row's position plus one: a snapshot whose
        // row was not saved for its own position cannot be restored (the
        // row would be stale), so the cache entry is refused.
        if !boundary_word_names(words[0], mark.position) {
            return Err(invalid(format!(
                "MTP session snapshot at {} holds no boundary hidden for its position",
                mark.position
            )));
        }
        Ok(mark)
    }

    /// Map the context arenas to cover every row the snapshot holds and, like
    /// a reset, start a new request epoch that retires every speculative
    /// ticket. Live buffers stay in place: the caller copies into the
    /// returned destination layout.
    fn prepare_session_restore(
        &mut self,
        gpu: &mut Gpu,
        words: &[u64],
    ) -> Result<StateLayout<'_>, MtpGpuError> {
        let mark = self.parse_session_mark(words)?;
        let required = mark.position.max(mark.full_len).max(mark.raw_len).max(
            mark.pooled_len
                .saturating_mul(self.compress)
                .min(self.full_capacity),
        );
        self.ensure_mapped_capacity(gpu, required)?;
        self.snapshot_arena.invalidate();
        self.request_epoch = self.request_epoch.wrapping_add(1);
        self.generation = self.generation.wrapping_add(1);
        // The boundary row is overwritten by the copy this layout drives.
        self.boundary_saved = None;
        self.boundary_restored = None;
        Ok(self.session_layout(&mark))
    }

    fn finish_session_restore(&mut self, words: &[u64]) -> Result<(), MtpGpuError> {
        let mark = self.parse_session_mark(words)?;
        self.full_len = mark.full_len;
        self.raw_len = mark.raw_len;
        self.pooled_len = mark.pooled_len;
        self.selected_len = mark.selected_len;
        self.position = mark.position;
        self.step_index = mark.step_index;
        // `parse_session_mark` proved word 0 names this position: the row the
        // restore just copied in is the boundary hidden for it.
        self.boundary_saved = Some(mark.position);
        self.boundary_restored = Some(mark.position);
        Ok(())
    }

    /// Keep the target's boundary hidden for the position the head is at: the
    /// target hidden of row `position - 1`, which the caller holds in
    /// `pending` right after a prompt chunk's append and before the session
    /// capture at this boundary. Written into the head's own row so the
    /// capture carries it; a live `pending` is only read, never changed.
    pub(crate) fn save_boundary_hidden(
        &mut self,
        gpu: &mut Gpu,
        pending: &GpuTensor,
    ) -> Result<(), MtpGpuError> {
        self.boundary_row_matches(pending)?;
        self.boundary_saved = None;
        gpu.copy_d2d(
            pending,
            &self.boundary_hidden,
            self.boundary_hidden.byte_size(),
        )?;
        self.boundary_saved = Some(self.position);
        Ok(())
    }

    /// After an actual session restore (never a live continuation, which
    /// leaves `pending` as the live hidden), copy the restored boundary row
    /// into `pending` and report `true` (a restore refuses any snapshot
    /// without a boundary row for its position, so a restored head always
    /// holds one). `false`: no restore since, or the row was already taken;
    /// `pending` is then untouched.
    pub(crate) fn restore_boundary_hidden(
        &mut self,
        gpu: &mut Gpu,
        pending: &GpuTensor,
    ) -> Result<bool, MtpGpuError> {
        if self.boundary_restored != Some(self.position) {
            return Ok(false);
        }
        self.boundary_row_matches(pending)?;
        gpu.copy_d2d(
            &self.boundary_hidden,
            pending,
            self.boundary_hidden.byte_size(),
        )?;
        self.boundary_restored = None;
        Ok(true)
    }

    fn boundary_row_matches(&self, pending: &GpuTensor) -> Result<(), MtpGpuError> {
        if pending.dtype != DType::F32 || pending.numel() != self.boundary_hidden.numel() {
            return Err(invalid(format!(
                "MTP boundary hidden needs one F32 row of {} elements",
                self.boundary_hidden.numel()
            )));
        }
        Ok(())
    }

    /// Context-arena bytes still unmapped below `through` tokens (at most
    /// capacity; 0 for legacy), row-exact per arena like the target's
    /// ([`crate::state::context_arena_bytes_through`]).
    fn context_growth_bytes(&self, through: usize) -> u64 {
        if self.backend == Qwen4KvBackend::Legacy || self.full_capacity == 0 {
            return 0;
        }
        let through = through.min(self.full_capacity);
        [
            (&self.full_keys, self.full_capacity, 1),
            (&self.full_values, self.full_capacity, 1),
            (&self.raw_index_keys, self.raw_capacity, 1),
            (&self.pooled_keys, self.pooled_capacity, self.compress),
        ]
        .into_iter()
        .map(|(tensor, capacity, tokens_per_row)| {
            let bytes = |tokens| {
                crate::state::context_arena_bytes_through(
                    tensor,
                    capacity,
                    tokens_per_row,
                    false,
                    tokens,
                )
            };
            bytes(through).saturating_sub(bytes(self.mapped_tokens))
        })
        .sum()
    }

    pub(crate) fn free_gpu(self, gpu: &mut Gpu) -> Option<hip_bridge::HipError> {
        let Self {
            full_keys,
            full_values,
            raw_index_keys,
            pooled_keys,
            selected_indices,
            selected_len_out,
            wide_hidden,
            boundary_hidden,
            snapshot_arena,
            ..
        } = self;
        let mut first = snapshot_arena.free_gpu(gpu);
        for tensor in [
            full_keys,
            full_values,
            raw_index_keys,
            pooled_keys,
            selected_indices,
            selected_len_out,
            wide_hidden,
            boundary_hidden,
        ] {
            if let Err(error) = gpu.free_tensor(tensor) {
                first.get_or_insert(error);
            }
        }
        first
    }
}

/// Every byte family of a head state: full K/V and raw/pooled index rows
/// below their lengths, the selected indices up to `selected_len`, the
/// device selected length, the wide hidden, and the marks, position and step
/// index as little-endian u64s.
#[cfg(feature = "lab")]
pub fn lab_head_items(gpu: &Gpu, head: &MtpGpuState) -> Result<Vec<(String, Vec<u8>)>, String> {
    gpu.hip
        .device_synchronize()
        .map_err(|error| format!("Qwen4 MTP lab head sync: {error}"))?;
    let download = |tensor: &GpuTensor, bytes: usize| -> Result<Vec<u8>, String> {
        let mut out = vec![0u8; bytes];
        if bytes > 0 {
            if bytes > tensor.buf.size() {
                return Err(format!(
                    "Qwen4 MTP lab head read of {bytes} bytes exceeds the {} mapped",
                    tensor.buf.size()
                ));
            }
            gpu.hip
                .memcpy_dtoh(&mut out, &tensor.buf)
                .map_err(|error| format!("Qwen4 MTP lab head download: {error}"))?;
        }
        Ok(out)
    };
    let rows = |tensor: &GpuTensor, capacity: usize, len: usize| -> Result<Vec<u8>, String> {
        if len == 0 {
            return Ok(Vec::new());
        }
        let row_bytes = tensor
            .byte_size()
            .checked_div(capacity)
            .ok_or_else(|| "Qwen4 MTP lab head arena has no capacity".to_string())?;
        download(tensor, len * row_bytes)
    };
    let words = [
        head.full_len,
        head.raw_len,
        head.pooled_len,
        head.selected_len,
        head.position,
        head.step_index,
    ]
    .iter()
    .flat_map(|&word| (word as u64).to_le_bytes())
    .collect::<Vec<u8>>();
    Ok(vec![
        (
            "head.full_keys".to_string(),
            rows(&head.full_keys, head.full_capacity, head.full_len)?,
        ),
        (
            "head.full_values".to_string(),
            rows(&head.full_values, head.full_capacity, head.full_len)?,
        ),
        (
            "head.raw_index_keys".to_string(),
            rows(&head.raw_index_keys, head.raw_capacity, head.raw_len)?,
        ),
        (
            "head.pooled_keys".to_string(),
            rows(&head.pooled_keys, head.pooled_capacity, head.pooled_len)?,
        ),
        (
            "head.selected_indices".to_string(),
            download(
                &head.selected_indices,
                head.selected_len * std::mem::size_of::<i32>(),
            )?,
        ),
        (
            "head.selected_len_out".to_string(),
            download(&head.selected_len_out, head.selected_len_out.byte_size())?,
        ),
        (
            "head.wide_hidden".to_string(),
            download(&head.wide_hidden, head.wide_hidden.byte_size())?,
        ),
        ("head.marks".to_string(), words),
    ])
}

/// Model-owned native MTP operator and state.
pub struct Qwen4MtpGpu {
    pub(crate) scratch: MtpGpuScratch,
    pub(crate) state: MtpGpuState,
    /// The MTP layer's routed-expert runtime: `Some` exactly for a MoE FFN.
    pub(crate) moe: Option<Qwen4MoeLayerRuntime>,
    pub(crate) max_seq: usize,
    /// Draft ranking (`HIPFIRE_MTP_DRAFT_HEAD=mq2..mq6[r]`, default `mq2r`;
    /// anything else = the model's own head). On the shipped Q8_0 head an
    /// MQ2 copy with exact re-scoring of its top 8 drafts the Q8_0 head's own
    /// argmax at a quarter of its read; plain MQ3 loses acceptance.
    pub(crate) draft: DraftHead,
    /// The head's MoE runtime is an EP decode table (the rank-compact
    /// experts + the zero dummy expert): each MoE head step then exchanges
    /// its expanded rows through the forward's row gather.
    pub(crate) ep_bound: bool,
    /// MoE head steps sealed under EP so far: a monotonic invocation counter
    /// (never reset, never part of a state snapshot) whose parity picks the
    /// head's gather buffer `2 + j % 2`, so a probe-and-restore never reuses
    /// a buffer on two consecutive invocations.
    pub(crate) moe_steps: u64,
    /// The batched head rounds' scratch (`HIPFIRE_QWEN4_MTP_DRAFT_ROUNDS=1`,
    /// MoE head); `None` otherwise.
    pub(crate) rows: Option<MtpRowsScratch>,
    /// The head's MoE runtime over every expert (`Some` once
    /// [`Self::install_lane_local_moe`] ran, EP MoE head only): the same
    /// sealed expert group as [`Self::moe`], but owned experts name this
    /// rank's compact tensors and every other expert the peer's, so a head
    /// step reads all of them locally and crosses no rank.
    pub(crate) moe_full: Option<Qwen4MoeLayerRuntime>,
    /// Lane-local mode ([`Self::set_lane_local`]): every Predict-step MoE of
    /// this head runs on [`Self::moe_full`] with the no-op row gather and does
    /// not advance [`Self::moe_steps`]. Off = the incumbent EP head call.
    pub(crate) lane_local: bool,
    /// The sharded-MoE pass the next batched head call belongs to
    /// ([`Self::set_s4_round`]); `None` = every call is X2 / replicated as before.
    pub(crate) s4_round: Option<S4Round>,
    /// Device table of the sharded-MoE activation all-gather's slot owners:
    /// 256 owner masks x 8 `i32` (slot `s` of mask `m` holds `(m >> s) & 1`),
    /// read as the gather's `slot_experts` (expert `e` is owned by rank
    /// `e % 2`). `Some` only with two ranks, at [`Self::install_lane_local_moe`].
    pub(crate) s4_owners: Option<GpuTensor>,
    /// The grouped-route scratch of a stock-FP8 (qt=55) MoE head's one-row
    /// steps ([`MtpFp8MoeScratch`]); `None` for every other head.
    pub(crate) fp8_moe: Option<MtpFp8MoeScratch>,
    /// `Q8G256` decode copies of the head's BF16 GEMV weights, [`HEAD_DECODE_Q8_SLOTS`] of them
    /// in the slot order of [`head_decode_q8_sources`] (attn HC down / up, mlp HC down / up, shared
    /// gate / up / down, router, selector, final HC down / up, `fc_embedding`, `fc_hidden`), read
    /// by the one-row step and prompt fill. Empty when none are built (other arches, an EP head,
    /// a batched head round, a source that is not the shipped BF16 shape). The verify and the AR
    /// trunk never bind them.
    pub(crate) decode_q8: Vec<GpuTensor>,
}

/// Draft-head front: tokens below this id, plus EOS and the control ids
/// after it, covered every non-control token of the committed English/code
/// prompt set except rare multilingual ones and cut the draft head read 60%.
const DRAFT_FRONT: usize = 100_000;
/// Draft steps that rank the whole vocabulary after an input token outside
/// the front (non-English text keeps the full head).
const DRAFT_FULL_HOLD: u32 = 64;

/// What one MTP head step must produce.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum MtpStep {
    /// The full step and its argmax draft token.
    Predict,
    /// Only this position's K/V and index-key cache rows. For the last step
    /// of a chain: the next step brings its own backbone hidden and reselects
    /// (the head state and selection are left stale; a reuse is refused).
    Append,
}

/// Row-offset views of a multi-lane head step: the per-lane broadcast-add
/// operands and the chunks of the branch-row FC projection. Empty for one
/// row, where the whole tensors are the operands.
struct HeadRowViews {
    /// Per lane: (`projected_hidden` rows, `projected_embedding` row, `wide`
    /// rows).
    broadcast: SmallVec<[(GpuTensor, GpuTensor, GpuTensor); MTP_DRAFT_LANES_MAX]>,
    /// Chunks of the `rows * hc_count` branch rows of the hidden FC
    /// projection: (`hidden_norm` rows, `projected_hidden` rows, row count).
    /// No chunk is wider than the few-row route (`FEW_ROW_ROUTE_ROWS`) unless
    /// one lane's own `hc_count` rows are, so every projected row stays on the
    /// route whose per-row bytes are the one-row step's. With `one_launch`
    /// (`rows::fc_hidden_one_launch`: exact gfx1201 with
    /// `Gpu::bf16_rows_exact_one_launch(rows * hc_count)`, or a BF16 fc_hidden of a call wider
    /// than [`MTP_DRAFT_LANES_MAX`] on exact gfx942) there is ONE chunk over all
    /// `rows * hc_count` rows: it runs
    /// `ProjectLadder::TrunkRowExact`, whose all-rows arm is bitwise the singleton (gfx942: the
    /// MFMA chain per output element), so every projected row is still bitwise the one-row
    /// step's.
    fc_hidden: SmallVec<[(GpuTensor, GpuTensor, usize); 4]>,
}

impl HeadRowViews {
    fn new(t: &HeadRowTensors<'_>, config: &Qwen4Config, rows: usize, one_launch: bool) -> Self {
        let mut views = Self {
            broadcast: SmallVec::new(),
            fc_hidden: SmallVec::new(),
        };
        if rows <= 1 {
            return views;
        }
        let hidden = config.hidden_size;
        let hc = config.hc_count;
        let wide = hc * hidden;
        for row in 0..rows {
            views.broadcast.push((
                t.projected_hidden.sub_offset(row * wide, wide),
                t.projected_embedding.sub_offset(row * hidden, hidden),
                t.wide.sub_offset(row * wide, wide),
            ));
        }
        let total = rows * hc;
        let chunk = if one_launch {
            total
        } else {
            (rdna_compute::prefill_invariant::FEW_ROW_ROUTE_ROWS / hc).max(1) * hc
        };
        let mut first = 0;
        while first < total {
            let count = chunk.min(total - first);
            views.fc_hidden.push((
                t.hidden_norm.sub_offset(first * hidden, count * hidden),
                t.projected_hidden
                    .sub_offset(first * hidden, count * hidden),
                count,
            ));
            first += count;
        }
        views
    }
}

/// Head step stage 2a (row stage, rows-shaped): the token embedding, the two
/// pre-FC norms, both FC projections, their broadcast add and the attention
/// HC read, over `rows` lanes' rows at once. Every op here is row-local: a
/// batched round runs it once over all drafting lanes (`rows` up to the load's
/// [`load_draft_call_rows`]); `rows == 1` is the one-token step. `views` is
/// [`HeadRowViews::new`] for the same `t` and `rows`.
#[allow(clippy::too_many_arguments)]
fn push_head_rows_front<'a>(
    steps: &mut SmallVec<[Step<'a>; 16]>,
    weights: &'a Qwen4Weights,
    config: &Qwen4Config,
    mtp: &'a crate::weights::Qwen4MtpWeights,
    t: &HeadRowTensors<'a>,
    views: &'a HeadRowViews,
    rows: usize,
    fold_broadcast: bool,
    backbone_hidden: &'a GpuTensor,
    attn_read: &Qwen4HyperReadWeights<'a>,
    fc_embedding: WeightRef<'a>,
    fc_hidden: WeightRef<'a>,
) -> Result<(), MtpGpuError> {
    let hidden = config.hidden_size;
    steps.push(Step::Embed(EmbeddingOp {
        table: weights.resident(&weights.root.embedding)?,
        rotated: t.embedding_rot,
        token_ids: t.token_ids,
        output: t.token_embedding,
        rows,
        dim: hidden,
    }));
    steps.push(Step::HyperNorm(HyperNormOp {
        input: t.token_embedding,
        norm_weight: weights.resident(&mtp.pre_fc_norm_embedding)?,
        normalized: t.embedding_norm,
        branches: 1,
        hidden,
        state_bf16: false,
    }));
    steps.push(Step::Project(ProjectOp {
        weight: fc_embedding,
        input: t.embedding_norm,
        output: t.projected_embedding,
        rows,
        rotation: Some(t.rotation),
        ladder: ProjectLadder::Trunk,
        residual: None,
        grouped: None,
    }));
    steps.push(Step::HyperNorm(HyperNormOp {
        input: backbone_hidden,
        norm_weight: weights.resident(&mtp.pre_fc_norm_hidden)?,
        normalized: t.hidden_norm,
        branches: config.hc_count,
        hidden,
        state_bf16: false,
    }));
    if rows == 1 {
        // Both branch rows in one projection (each bitwise its own).
        steps.push(Step::Project(ProjectOp {
            weight: fc_hidden,
            input: t.hidden_norm,
            output: t.projected_hidden,
            rows: config.hc_count,
            rotation: Some(t.rotation),
            ladder: ProjectLadder::Trunk,
            residual: None,
            grouped: None,
        }));
        steps.push(Step::BroadcastAdd(BroadcastAddOp {
            rows_input: t.projected_hidden,
            row: t.projected_embedding,
            output: t.wide,
            rows: config.hc_count,
            width: hidden,
            lanes: 1,
        }));
    } else {
        for (input, output, count) in &views.fc_hidden {
            steps.push(Step::Project(ProjectOp {
                weight: fc_hidden,
                input,
                output,
                rows: *count,
                rotation: Some(t.rotation),
                ladder: ProjectLadder::TrunkRowExact,
                residual: None,
                grouped: None,
            }));
        }
        if fold_broadcast {
            // One launch over every lane's rows (`rows_input` / `output` hold `rows * hc_count`
            // branch rows, `row` one embedding row per lane): the per-lane ops below, bytewise.
            steps.push(Step::BroadcastAdd(BroadcastAddOp {
                rows_input: t.projected_hidden,
                row: t.projected_embedding,
                output: t.wide,
                rows: config.hc_count,
                width: hidden,
                lanes: rows,
            }));
        } else {
            for (rows_input, row, output) in &views.broadcast {
                steps.push(Step::BroadcastAdd(BroadcastAddOp {
                    rows_input,
                    row,
                    output,
                    rows: config.hc_count,
                    width: hidden,
                    lanes: 1,
                }));
            }
        }
    }
    steps.push(Step::HyperRead(hc_read(attn_read, t, config, rows)));
    Ok(())
}

/// Head step stage 3 (per lane): the lane's own indexed attention over its
/// head arena (`state`), one row: `input` is the lane's row of the attention
/// HC read, `attention_output` the row the attention writes. Stateful, never
/// shared across lanes.
fn head_attention_op<'a>(
    config: &Qwen4Config,
    scratch: &'a MtpGpuScratch,
    state: &'a MtpGpuState,
    qsa: Qwen4QsaWeights<'a>,
    mode: IndexedAttentionMode<'a>,
    input: &'a GpuTensor,
    attention_output: &'a GpuTensor,
) -> IndexedAttentionOp<'a> {
    let hidden = config.hidden_size;
    IndexedAttentionOp {
        sp_select: None,
        indexer_qk: qsa.indexer_qk,
        indexer_q_norm: qsa.indexer_q_norm,
        indexer_k_norm: qsa.indexer_k_norm,
        q: qsa.q,
        k: qsa.k,
        v: qsa.v,
        q_norm: qsa.q_norm,
        k_norm: qsa.k_norm,
        output: qsa.output,
        state: IndexedAttentionState {
            // The one MTP layer keeps the exact F32 QSA state.
            format: QsaKvFormat::F32,
            full_keys: &state.full_keys,
            full_values: &state.full_values,
            raw_index_keys: &state.raw_index_keys,
            pooled_keys: &state.pooled_keys,
            selected_indices: &state.selected_indices,
            f16_arena: None,
            pooled_bf16: None,
            full_capacity: state.full_capacity,
            raw_capacity: state.raw_capacity,
            pooled_capacity: state.pooled_capacity,
            selected_capacity: state.selected_capacity,
            position_capacity: state.full_capacity,
            full_len: state.full_len,
            raw_len: state.raw_len,
            pooled_len: state.pooled_len,
            selected_len: state.selected_len,
            position: state.position,
        },
        input,
        index_scratch: &scratch.index,
        qgate_scratch: &scratch.q_and_gate,
        k_scratch: &scratch.qsa_k,
        v_scratch: &scratch.qsa_v,
        qsa_output: &scratch.qsa_output,
        selected_scratch: &scratch.qsa_selected,
        attention_output,
        bf16_scratch: &scratch.hc_bf16,
        rows: 1,
        index_heads: config.indexer_n_heads,
        index_kv_heads: config.indexer_kv_heads,
        index_dim: config.indexer_head_dim,
        budget: config.indexer_budget,
        compress: config.indexer_compress_ratio,
        heads: config.num_attention_heads,
        kv_heads: config.num_key_value_heads,
        head_dim: config.head_dim,
        rotary_dim: config.rotary_dim(),
        rope: config.rope(),
        mrope: None,
        input_width: hidden,
        rotation: &scratch.rotation,
        mode,
        trunk_a4: 0,
        phase: MixerPhase::Whole,
    }
}

/// Head step stage 4 (row stage, rows-shaped): everything after the
/// attention: attention HC write, MLP HC read, the MoE or dense FFN,
/// MLP HC write and (Predict) the final HC read. `ffn` is `None` for an
/// Append step, which stops after the attention.
#[allow(clippy::too_many_arguments)]
fn push_head_rows_back<'a>(
    steps: &mut SmallVec<[Step<'a>; 16]>,
    config: &Qwen4Config,
    t: &HeadRowTensors<'a>,
    rows: usize,
    attn_write: &Qwen4HyperWriteWeights<'a>,
    mlp_read: &Qwen4HyperReadWeights<'a>,
    mlp_write: &Qwen4HyperWriteWeights<'a>,
    final_read: &Qwen4HyperReadWeights<'a>,
    ffn: Option<MtpFfnCall<'a>>,
    predict: bool,
) {
    let hidden = config.hidden_size;
    if let Some(ffn) = ffn {
        push_head_rows_pre_ffn(steps, config, t, rows, attn_write, mlp_read);
        match ffn {
            MtpFfnCall::Moe(moe) => {
                steps.push(Step::Clear(ClearOp {
                    tensor: t.ffn_output,
                    elements: rows * hidden,
                }));
                steps.push(Step::Moe(moe));
            }
            MtpFfnCall::Dense(dense) => steps.push(Step::GatedMlp(dense)),
        }
        push_head_rows_post_ffn(steps, config, t, rows, mlp_write, final_read, predict);
    }
}

/// The steps of [`push_head_rows_back`] before the FFN: the attention HC
/// write and the MLP HC read.
fn push_head_rows_pre_ffn<'a>(
    steps: &mut SmallVec<[Step<'a>; 16]>,
    config: &Qwen4Config,
    t: &HeadRowTensors<'a>,
    rows: usize,
    attn_write: &Qwen4HyperWriteWeights<'a>,
    mlp_read: &Qwen4HyperReadWeights<'a>,
) {
    steps.push(Step::HyperWrite(hc_write(
        attn_write,
        t.projected_embedding,
        t,
        config,
        rows,
    )));
    steps.push(Step::HyperRead(hc_read(mlp_read, t, config, rows)));
}

/// The steps of [`push_head_rows_back`] after the FFN: the MLP HC write and
/// (Predict) the final HC read.
fn push_head_rows_post_ffn<'a>(
    steps: &mut SmallVec<[Step<'a>; 16]>,
    config: &Qwen4Config,
    t: &HeadRowTensors<'a>,
    rows: usize,
    mlp_write: &Qwen4HyperWriteWeights<'a>,
    final_read: &Qwen4HyperReadWeights<'a>,
    predict: bool,
) {
    steps.push(Step::HyperWrite(hc_write(
        mlp_write,
        t.ffn_output,
        t,
        config,
        rows,
    )));
    if predict {
        steps.push(Step::HyperRead(hc_read(final_read, t, config, rows)));
    }
}

/// The FFN call of one non-Append MTP step, in the profile's FFN kind.
enum MtpFfnCall<'a> {
    Moe(hipfire_dispatch::pipeline::sealed_moe::SealedMoeCall<'a>),
    Dense(GatedMlpOp<'a>),
}

/// Draft ranking policy (`HIPFIRE_MTP_DRAFT_HEAD`, default `mq2r`) and row
/// layout of the MTP draft head. The head takes the quantized ranking copy
/// only when the geometry fits its kernels (the requant and
/// re-score kernels are K = [`DRAFT_RANK_COPY_HIDDEN`] / 256-group shaped, and
/// the MQ6G256V2 re-score also has a K = 2048 entry for the Qwen4-35B-A3B head);
/// any other width (a developer profile) ranks the model's own head.
fn draft_head_config(config: &Qwen4Config) -> (DraftHeadPolicy, DraftHeadLayout) {
    let policy = if config.hidden_size == DRAFT_RANK_COPY_HIDDEN
        || (config.profile.is_moe_35b() && config.hidden_size == DRAFT_RANK_COPY_HIDDEN_35B)
    {
        DraftHeadPolicy::parse(
            &hipfire_config::developer_var("HIPFIRE_MTP_DRAFT_HEAD")
                .unwrap_or_else(|_| "mq2r".to_string()),
        )
    } else {
        DraftHeadPolicy {
            copy: None,
            rescore: false,
        }
    };
    let layout = DraftHeadLayout {
        vocab: config.vocab_size,
        hidden: config.hidden_size,
        front: DRAFT_FRONT,
        special: config.eos_token_id as usize,
        full_hold: DRAFT_FULL_HOLD,
    };
    (policy, layout)
}

/// The config half of [`admit_mtp`]: the profile declares a head and its RoPE
/// base is the one the QSA kernels implement. Flash-Next keeps its pinned
/// `Qwen4MtpConfig::validate` contract unchanged.
fn admit_mtp_config(config: &Qwen4Config) -> Result<(), MtpGpuError> {
    let mtp = config
        .mtp
        .as_ref()
        .ok_or_else(|| invalid("profile has no native MTP head"))?;
    if config.profile.is_flash_next() {
        mtp.validate().map_err(MtpGpuError::Invalid)?;
    } else {
        mtp.validate_shape().map_err(MtpGpuError::Invalid)?;
        // The MTP QSA runs the trunk's RoPE kernels, which hard-code the base.
        if mtp.rope_theta != QWEN4_QSA_KERNEL_ROPE_THETA {
            return Err(invalid(format!(
                "profile {} MTP rope_theta {} differs from the {} base hard-coded in the QSA RoPE kernels",
                config.profile.id(),
                mtp.rope_theta,
                QWEN4_QSA_KERNEL_ROPE_THETA
            )));
        }
    }
    Ok(())
}

/// Admit the head before anything is allocated: the config contract of
/// [`admit_mtp_config`] and FFN weights of the profile's FFN kind and width.
fn admit_mtp(weights: &Qwen4Weights, config: &Qwen4Config) -> Result<(), MtpGpuError> {
    admit_mtp_config(config)?;
    let head = bound_mtp(weights)?;
    match (&config.ffn, &head.ffn) {
        (crate::config::Qwen4FfnConfig::Moe { .. }, Qwen4FfnWeights::Moe(_)) => Ok(()),
        (
            crate::config::Qwen4FfnConfig::Dense { intermediate_size },
            Qwen4FfnWeights::Dense(dense),
        ) => {
            let gate = dense_ref(weights, &dense.gate)?;
            let up = dense_ref(weights, &dense.up)?;
            let down = dense_ref(weights, &dense.down)?;
            if (gate.m, gate.k) != (*intermediate_size, config.hidden_size)
                || (up.m, up.k) != (*intermediate_size, config.hidden_size)
                || (down.m, down.k) != (config.hidden_size, *intermediate_size)
            {
                return Err(invalid(format!(
                    "MTP dense FFN is gate {}x{} / up {}x{} / down {}x{}, profile expects intermediate {intermediate_size} and hidden {}",
                    gate.m, gate.k, up.m, up.k, down.m, down.k, config.hidden_size
                )));
            }
            Ok(())
        }
        _ => Err(invalid(
            "MTP FFN weights are not of the profile's FFN kind (dense/MoE)",
        )),
    }
}

/// Rows of the head's D2 split executor: one draft token per call.
pub(crate) const HEAD_D2_ROWS: usize = 1;

/// Device bytes the head's rows=1 D2 executor adds when armed: its one device
/// allocation, the `masked_indices` table (4 B per routed slot). Zero when
/// unarmed.
fn head_d2_device_bytes(config: &Qwen4Config, head_d2: bool) -> Option<usize> {
    if !head_d2 {
        return Some(0);
    }
    let (_input, mask, _output) = hipfire_dispatch::cpu_split::CpuSplitExecutor::storage_bytes(
        HEAD_D2_ROWS,
        config.hidden_size,
        config.num_experts_per_tok,
    );
    (mask != usize::MAX).then_some(mask)
}

/// Why the native MTP head keeps its GPU expert route on this load.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HeadD2Off {
    /// The trunk's D2 split has no armed layer on this load (a fast-link card
    /// keeps the PCIe-read head).
    TrunkD2Off,
    /// Expert-parallel bundles never split the head.
    Ep,
    /// `HIPFIRE_QWEN4_MTP_HEAD_RESIDENT=1`: the head's routed experts are in
    /// VRAM, so there is no host copy for a CPU arm to read (and the GPU
    /// route needs no CPU help).
    Resident,
}

impl HeadD2Off {
    pub(crate) fn reason(self) -> &'static str {
        match self {
            Self::TrunkD2Off => "trunk D2 split is not armed on this load (the head follows it)",
            Self::Ep => "expert-parallel bundle",
            Self::Resident => {
                "HIPFIRE_QWEN4_MTP_HEAD_RESIDENT: the head's routed experts are VRAM-resident"
            }
        }
    }
}

/// Load-time verdict for arming the head's experts with a D2 executor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HeadD2Decision {
    Armed,
    Off(HeadD2Off),
}

/// Whether the bound head's routed experts sit in pinned host RAM (the layout
/// its rows=1 D2 CPU split reads) rather than VRAM
/// (`HIPFIRE_QWEN4_MTP_HEAD_RESIDENT`). `None` when the head has no stacked
/// expert tensor to inspect.
pub(crate) fn head_experts_host_mapped(weights: &Qwen4Weights) -> Option<bool> {
    let moe = weights.mtp.as_ref()?.ffn.moe()?;
    let down = weights.resident(&moe.experts_down).ok()?;
    Some(down.buf.is_host_mapped())
}

/// Pure decision behind `attach_mtp`: the head follows the trunk: armed when the
/// trunk's D2 split is armed on this load, the bundle is not EP and the head's
/// experts are host-placed (`head_resident` = VRAM-resident, never split).
pub(crate) fn head_d2_decision(
    trunk_split_layers_nonempty: bool,
    ep: bool,
    head_resident: bool,
) -> HeadD2Decision {
    if ep {
        HeadD2Decision::Off(HeadD2Off::Ep)
    } else if !trunk_split_layers_nonempty {
        HeadD2Decision::Off(HeadD2Off::TrunkD2Off)
    } else if head_resident {
        HeadD2Decision::Off(HeadD2Off::Resident)
    } else {
        HeadD2Decision::Armed
    }
}

/// The head's `Q8G256` decode copies ([`Qwen4MtpGpu::decode_q8`]): one requantization per source
/// of [`head_decode_q8_sources`], or none when a source is not the shipped BF16 shape (all or
/// nothing, as the trunk's). A failure frees what it built.
fn build_head_decode_copies(
    gpu: &mut Gpu,
    weights: &Qwen4Weights,
    head: &crate::weights::Qwen4MtpWeights,
) -> Result<Vec<GpuTensor>, MtpGpuError> {
    let Some(sources) = head_decode_q8_sources(head) else {
        return Ok(Vec::new());
    };
    let sources = sources
        .into_iter()
        .map(|source| dense_ref(weights, source))
        .collect::<Result<Vec<_>, _>>()?;
    let admitted = sources.iter().enumerate().all(|(slot, weight)| {
        weight.dtype == DType::BF16
            && weight.k % 256 == 0
            && q8g_decode_slot_admits(slot, weight.m, weight.k)
    });
    if !admitted {
        return Ok(Vec::new());
    }
    let mut built = Vec::with_capacity(sources.len());
    for weight in sources {
        match gpu.quantize_bf16_q8g256(weight.buf, weight.m, weight.k) {
            Ok(copy) => built.push(copy),
            Err(error) => {
                for copy in built {
                    let _ = gpu.free_tensor(copy);
                }
                return Err(error.into());
            }
        }
    }
    eprintln!(
        "  qwen4 mtp head: {} Q8G256 decode copies ({} bytes)",
        built.len(),
        built.iter().map(|copy| copy.buf.size()).sum::<usize>()
    );
    Ok(built)
}

impl Qwen4MtpGpu {
    /// `(resident, load scratch)` device bytes [`Self::new_with_backend`]
    /// commits for QSA context storage `context` and a language head stored
    /// as `head_dtype`: what the attached head keeps, and the draft head's
    /// build scratch on top of it (`DraftHead::device_bytes`), released
    /// before construction returns.
    pub(crate) fn device_bytes(
        config: &Qwen4Config,
        context: &Qwen4ContextCommit,
        head_dtype: DType,
        head_d2: bool,
    ) -> Option<(usize, usize)> {
        let config = config.mtp_geometry();
        let (policy, layout) = draft_head_config(config);
        let (draft, scratch) = DraftHead::device_bytes(head_dtype, layout, policy)?;
        let resident = MtpGpuScratch::device_bytes(config)
            .ok()?
            .checked_add(MtpGpuState::device_bytes(config, context)?)?
            .checked_add(Qwen4MoeLayerRuntime::device_bytes(config)?)?
            .checked_add(head_d2_device_bytes(config, head_d2)?)?
            .checked_add(draft)?
            .checked_add(MtpRowsScratch::device_bytes(config)?)?
            .checked_add(MtpFp8MoeScratch::device_bytes(config)?)?;
        Some((resident, scratch))
    }

    /// [`Self::device_bytes`] per allocation: `(resident, load scratch)`, one
    /// entry per device allocation [`Self::new_with_backend`] makes and keeps
    /// (operator scratch, QSA state with its snapshot mirrors, the MoE
    /// pointer tables, the draft head), and the draft head's build scratch
    /// released before construction returns. Each side sums to the matching
    /// `device_bytes` figure; `None` on overflow.
    pub(crate) fn allocation_sizes(
        config: &Qwen4Config,
        context: &Qwen4ContextCommit,
        head_dtype: DType,
        head_d2: bool,
    ) -> Option<(Vec<u64>, Vec<u64>)> {
        let config = config.mtp_geometry();
        let (policy, layout) = draft_head_config(config);
        let (draft, draft_scratch) = DraftHead::allocation_sizes(head_dtype, layout, policy)?;
        let widen = |sizes: Vec<usize>| -> Option<Vec<u64>> {
            sizes
                .into_iter()
                .map(|bytes| u64::try_from(bytes).ok())
                .collect()
        };
        let mut resident = MtpGpuScratch::allocation_sizes(config)?;
        resident.extend(MtpGpuState::allocation_sizes(config, context)?);
        resident.extend(Qwen4MoeLayerRuntime::allocation_sizes(config)?);
        if head_d2 {
            resident.push(u64::try_from(head_d2_device_bytes(config, true)?).ok()?);
        }
        resident.extend(widen(draft)?);
        resident.extend(MtpRowsScratch::allocation_sizes(config)?);
        resident.extend(MtpFp8MoeScratch::allocation_sizes(config)?);
        Some((resident, widen(draft_scratch)?))
    }

    /// MTP head whose QSA context arenas are `backend` storage (admission
    /// resolves it); see [`MtpGpuState::new_with_backend`]. Under expert
    /// parallelism `ep` is the rank's binding from its attached forward (the
    /// placement the weights were loaded with and the rank's zero dummy
    /// expert): the head's MoE runtime is then the rank's EP decode table.
    pub(crate) fn new_with_backend(
        gpu: &mut Gpu,
        weights: &Qwen4Weights,
        config: &Qwen4Config,
        max_seq: usize,
        backend: Qwen4KvBackend,
        ep: Option<(
            Qwen4EpPlacement,
            &Qwen4EpDummyExpert,
            &crate::ep_seal::Qwen4EpRankSeal,
        )>,
        head_d2: bool,
    ) -> Result<Self, MtpGpuError> {
        let config = config.mtp_geometry();
        admit_mtp(weights, config)?;
        if weights.ep_placement() != ep.map(|(placement, _, _)| placement) {
            return Err(invalid(
                "the MTP head's EP binding must be the forward's placement the weights were loaded with (EP weights are rank-compact)",
            ));
        }
        let ep_bound = ep.is_some();
        if max_seq == 0 || max_seq > config.context_limit() {
            return Err(invalid("MTP max_seq is outside model capacity"));
        }
        let head = bound_mtp(weights)?;
        let scratch = MtpGpuScratch::new(gpu, config)?;
        let state = match MtpGpuState::new_with_backend(gpu, config, max_seq, backend) {
            Ok(state) => state,
            Err(error) => {
                let _ = scratch.free_gpu(gpu);
                return Err(error);
            }
        };
        // The MTP head is never an expert-tier layer: its experts are the
        // separately loaded `mtp.` tensors (host-mapped by name), and its
        // runtime label 0 must never resolve trunk layer 0's tier view.
        // Tiers are single-device only, so an EP head cannot coexist with a
        // tier lease at all.
        if ep.is_some() && weights.expert_tiers().is_some() {
            let _ = state.free_gpu(gpu);
            let _ = scratch.free_gpu(gpu);
            return Err(invalid(
                "expert tiers are single-device: an EP MTP head cannot attach to tiered weights",
            ));
        }
        let moe = match head.ffn.moe() {
            Some(moe_weights) => {
                let built = match ep {
                    // The head's sealed expert group follows the trunk layers.
                    Some((placement, dummy, seal)) => Qwen4MoeLayerRuntime::from_moe_ep(
                        gpu,
                        weights,
                        moe_weights,
                        0,
                        config,
                        placement,
                        dummy,
                        seal,
                        config.num_hidden_layers,
                    ),
                    None => Qwen4MoeLayerRuntime::from_moe_untiered(
                        gpu,
                        weights,
                        moe_weights,
                        0,
                        config,
                        head_d2,
                    ),
                };
                match built {
                    Ok(moe) if moe.tier_lease().is_some() => {
                        let _ = moe.free_gpu(gpu);
                        let _ = state.free_gpu(gpu);
                        let _ = scratch.free_gpu(gpu);
                        return Err(invalid(
                            "the MTP head's MoE runtime must be untiered (its experts are the `mtp.` tensors)",
                        ));
                    }
                    Ok(moe) => Some(moe),
                    Err(error) => {
                        let _ = state.free_gpu(gpu);
                        let _ = scratch.free_gpu(gpu);
                        return Err(error.into());
                    }
                }
            }
            None => None,
        };
        let (policy, layout) = draft_head_config(config);
        let draft = weights
            .resident(&weights.root.lm_head)
            .map_err(MtpGpuError::from)
            .and_then(|head| DraftHead::new(gpu, head, layout, policy).map_err(MtpGpuError::from));
        let draft = match draft {
            Ok(draft) => draft,
            Err(error) => {
                let _ = moe.map(|moe| moe.free_gpu(gpu));
                let _ = state.free_gpu(gpu);
                let _ = scratch.free_gpu(gpu);
                return Err(error);
            }
        };
        // The batched head rounds' rows scratch: allocated last, only under
        // `HIPFIRE_QWEN4_MTP_DRAFT_ROUNDS=1` (otherwise nothing changes); it decides the
        // widest batched call of this load ([`load_draft_call_rows`]) once, here.
        let rows = match MtpRowsScratch::new(gpu, config, ep_bound) {
            Ok(rows) => rows,
            Err(error) => {
                let _ = draft.free_gpu(gpu);
                let _ = moe.map(|moe| moe.free_gpu(gpu));
                let _ = state.free_gpu(gpu);
                let _ = scratch.free_gpu(gpu);
                return Err(error);
            }
        };
        // A stock-FP8 (qt=55) MoE head has no indexed decode route: its one-row
        // steps run the grouped route, whose scratch is allocated here, after
        // the rows scratch (nothing for any other head).
        let fp8_moe = match moe.as_ref().filter(|moe| moe.is_fp8()) {
            Some(_) => MtpFp8MoeScratch::new(gpu, config),
            None => Ok(None),
        };
        let fp8_moe = match fp8_moe {
            Ok(fp8_moe) => fp8_moe,
            Err(error) => {
                let _ = rows.and_then(|rows| rows.free_gpu(gpu));
                let _ = draft.free_gpu(gpu);
                let _ = moe.map(|moe| moe.free_gpu(gpu));
                let _ = state.free_gpu(gpu);
                let _ = scratch.free_gpu(gpu);
                return Err(error);
            }
        };
        // The `Q8G256` decode copies of the head's BF16 GEMVs (gfx1201 and gfx1151:
        // an expert-parallel head and a batched head round keep the BF16 sources their row
        // stages are bitwise-tied to).
        let decode_q8 = if rows.is_none()
            && !ep_bound
            && qwen4_head_decode_copies(&config.profile, &gpu.arch_caps)
        {
            match build_head_decode_copies(gpu, weights, head) {
                Ok(copies) => copies,
                Err(error) => {
                    let _ = fp8_moe.and_then(|fp8_moe| fp8_moe.free_gpu(gpu));
                    let _ = draft.free_gpu(gpu);
                    let _ = moe.map(|moe| moe.free_gpu(gpu));
                    let _ = state.free_gpu(gpu);
                    let _ = scratch.free_gpu(gpu);
                    return Err(error);
                }
            }
        } else {
            Vec::new()
        };
        Ok(Self {
            scratch,
            state,
            moe,
            max_seq,
            draft,
            ep_bound,
            moe_steps: 0,
            moe_full: None,
            lane_local: false,
            s4_round: None,
            s4_owners: None,
            rows,
            fp8_moe,
            decode_q8,
        })
    }

    /// Lanes one batched head call carries on this load ([`load_draft_call_rows`], fixed when
    /// the rows scratch was allocated): [`MTP_DRAFT_LANES_MAX`] without the scratch.
    pub(crate) fn draft_call_rows(&self) -> usize {
        self.rows
            .as_ref()
            .map_or(MTP_DRAFT_LANES_MAX, MtpRowsScratch::call_rows)
    }

    fn head_d2_executor(&self) -> Option<&hipfire_dispatch::cpu_split::CpuSplitExecutor> {
        self.moe
            .as_ref()
            .and_then(Qwen4MoeLayerRuntime::cpu_split_storage_executor)
    }

    /// Host bytes the armed head executor owns: `(pinned, mapped)`, the three
    /// pinned transfer buffers (input, mask, output) and the mapped cold-return
    /// allocation of the `mapped` transport. `None` when unarmed or on
    /// overflow. Never part of the trunk census (`cpu_d2_storage_bytes`).
    pub(crate) fn head_d2_host_bytes(&self) -> Option<(usize, usize)> {
        use hipfire_dispatch::cpu_split::{CpuSplitExecutor, D2ReturnMode};
        let executor = self.head_d2_executor()?;
        let rows = executor.capacity_rows();
        let (input, mask, output) =
            CpuSplitExecutor::storage_bytes(rows, executor.dim(), executor.top_k());
        if input == usize::MAX || mask == usize::MAX || output == usize::MAX {
            return None;
        }
        let pinned = input.checked_add(mask)?.checked_add(output)?;
        let mapped = if executor.return_mode() == D2ReturnMode::Mapped {
            executor
                .dim()
                .checked_mul(rows.checked_mul(executor.top_k())?)?
                .checked_mul(4)?
        } else {
            0
        };
        Some((pinned, mapped))
    }

    /// One-line summary of the executor's selected transports for the load line.
    pub(crate) fn head_d2_modes(&self) -> Option<String> {
        let executor = self.head_d2_executor()?;
        Some(format!(
            "rows={}, return={:?} join={:?} ready={:?}",
            executor.capacity_rows(),
            executor.return_mode(),
            executor.join_mode(),
            executor.ready_mode(),
        ))
    }

    /// Whether lane-local head MoE calls can run: the head's MoE runtime is
    /// EP-bound and its full-table runtime was installed, or the head has no
    /// MoE at all (a dense profile has nothing to cross).
    pub(crate) fn lane_local_ready(&self) -> bool {
        match self.moe.as_ref() {
            None => true,
            Some(_) => self.ep_bound && self.moe_full.is_some(),
        }
    }

    /// Switch lane-local mode. On is refused for a MoE head without the
    /// full-table runtime.
    pub(crate) fn set_lane_local(&mut self, on: bool) -> Result<(), MtpGpuError> {
        if on && !self.lane_local_ready() {
            return Err(invalid(
                "lane-local MTP head MoE needs the EP full-table head runtime (not installed)",
            ));
        }
        self.lane_local = on;
        Ok(())
    }

    /// Whether sharded-MoE draft passes can run (S4): the switch was on at
    /// install and the head has the rows scratch, the EP MoE runtime and the
    /// lane-local runtime (X2 active), with the slot-owner table.
    pub(crate) fn s4_ready(&self) -> bool {
        self.s4_owners.is_some() && self.rows.is_some() && self.ep_bound && self.lane_local_ready()
    }

    /// Mark (or clear) the sharded-MoE pass the next batched / participant
    /// head calls belong to. Refused when [`Self::s4_ready`] is false, and
    /// while lane-local mode is on (the S4 MoE is the replicated call).
    pub(crate) fn set_s4_round(&mut self, round: Option<S4Round>) -> Result<(), MtpGpuError> {
        if round.is_some() && (!self.s4_ready() || self.lane_local) {
            return Err(invalid(
                "sharded draft MoE needs the S4 head tables and a non-lane-local head",
            ));
        }
        self.s4_round = round;
        Ok(())
    }

    /// Build the head's full-table MoE runtime for lane-local calls (EP attach,
    /// after every rank's head compact source is known): the head's own sealed
    /// expert group (`num_hidden_layers`, the one [`Self::new_with_backend`]
    /// binds for the decode table) and runtime label 0 over `peers`, one
    /// compact source per rank (this rank's is its own head tensors).
    pub(crate) fn install_lane_local_moe(
        &mut self,
        gpu: &mut Gpu,
        weights: &Qwen4Weights,
        config: &Qwen4Config,
        placement: Qwen4EpPlacement,
        peers: &[Qwen4PeerLayerSource],
        seal: &crate::ep_seal::Qwen4EpRankSeal,
    ) -> Result<(), MtpGpuError> {
        if !self.ep_bound || self.moe.is_none() {
            return Err(invalid(
                "a lane-local head MoE runtime needs an EP-bound MoE head",
            ));
        }
        if self.moe_full.is_some() {
            return Err(invalid(
                "the lane-local head MoE runtime is already installed",
            ));
        }
        let config = config.mtp_geometry();
        let head = bound_mtp(weights)?;
        let moe_weights = head
            .ffn
            .moe()
            .ok_or_else(|| invalid("a dense MTP head has no lane-local MoE runtime"))?;
        let full = Qwen4MoeLayerRuntime::from_moe_full_group(
            gpu,
            weights,
            moe_weights,
            0,
            config,
            placement,
            peers,
            seal,
            config.num_hidden_layers,
        )?;
        if full.tier_lease().is_some() {
            let _ = full.free_gpu(gpu);
            return Err(invalid(
                "the MTP head's lane-local MoE runtime must be untiered (its experts are the `mtp.` tensors)",
            ));
        }
        if placement.ranks == 2 && self.rows.is_some() {
            let mut table = Vec::with_capacity(256 * 8 * std::mem::size_of::<i32>());
            for mask in 0u32..256 {
                for slot in 0..8 {
                    table.extend_from_slice(&(((mask >> slot) & 1) as i32).to_ne_bytes());
                }
            }
            self.s4_owners = Some(gpu.upload_raw(&table, &[table.len()])?);
        }
        self.moe_full = Some(full);
        Ok(())
    }

    pub(crate) fn free_gpu(self, gpu: &mut Gpu) -> Result<(), MtpGpuError> {
        let Self {
            scratch,
            state,
            moe,
            moe_full,
            draft,
            rows,
            fp8_moe,
            s4_owners,
            decode_q8,
            ..
        } = self;
        let draft_error = draft.free_gpu(gpu);
        let scratch_error = scratch.free_gpu(gpu);
        let state_error = state.free_gpu(gpu);
        let moe_error = moe.and_then(|moe| moe.free_gpu(gpu));
        let moe_full_error = moe_full.and_then(|moe| moe.free_gpu(gpu));
        let rows_error = rows.and_then(|rows| rows.free_gpu(gpu));
        let fp8_moe_error = fp8_moe.and_then(|fp8_moe| fp8_moe.free_gpu(gpu));
        let s4_error = s4_owners.and_then(|table| gpu.free_tensor(table).err());
        let copies_error = decode_q8
            .into_iter()
            .filter_map(|copy| gpu.free_tensor(copy).err())
            .collect::<Vec<_>>()
            .into_iter()
            .next();
        draft_error
            .or(scratch_error)
            .or(state_error)
            .or(moe_error)
            .or(moe_full_error)
            .or(rows_error)
            .or(fp8_moe_error)
            .or(s4_error)
            .or(copies_error)
            .map_or(Ok(()), |error| Err(MtpGpuError::Hip(error)))
    }
    /// Deliberately dirty the reusable MoE buffers for the bounded profile
    /// regression.  The production caller still owns initialization: this
    /// helper only makes stale scratch/output reads observable in that mode.
    pub(crate) fn dirty_moe_reuse(&self, gpu: &mut Gpu) -> Result<(), MtpGpuError> {
        for tensor in [
            &self.scratch.router_logits,
            &self.scratch.moe_x_rot,
            &self.scratch.moe_gate_up,
            &self.scratch.moe_gate,
            &self.scratch.moe_up,
            &self.scratch.moe_hidden,
            &self.scratch.ffn_output,
            &self.scratch.moe_gate_batch,
            &self.scratch.moe_up_batch,
            &self.scratch.moe_rot_batch,
            &self.scratch.moe_topk_indices,
            &self.scratch.moe_topk_weights,
            &self.scratch.moe_down_expanded,
            &self.scratch.moe_scalar,
        ] {
            gpu.hip.memset(&tensor.buf, 0x3f, tensor.buf.size())?;
        }
        Ok(())
    }

    /// A cold request also starts the draft policy fresh: the full-vocabulary
    /// hold and margin are request-local, never inherited from the previous
    /// request.
    pub(crate) fn reset(&mut self, gpu: &mut Gpu) -> Result<(), MtpGpuError> {
        self.draft.reset_request_state();
        self.state.reset(gpu)
    }

    /// Side-request cold reset: fresh draft policy as [`Self::reset`], rows
    /// of the append-only streams untouched.
    pub(crate) fn reset_for_side(&mut self, gpu: &mut Gpu) -> Result<(), MtpGpuError> {
        self.draft.reset_request_state();
        self.state.reset_for_side(gpu)
    }

    /// See [`MtpGpuState::side_request_rows`].
    pub(crate) fn side_request_rows(&self, through: usize) -> Vec<usize> {
        self.state.side_request_rows(through)
    }

    /// See [`MtpGpuState::ensure_mapped_capacity`].
    pub(crate) fn ensure_mapped_capacity(
        &mut self,
        gpu: &mut Gpu,
        required_tokens: usize,
    ) -> Result<(), MtpGpuError> {
        self.state.ensure_mapped_capacity(gpu, required_tokens)
    }

    /// Admitted token capacity of the head's context arenas.
    pub(crate) fn context_capacity(&self) -> usize {
        self.state.context_capacity()
    }

    /// See [`MtpGpuState::mapped_context_bytes`].
    pub(crate) fn mapped_context_bytes(&self, gpu: &Gpu) -> Result<usize, MtpGpuError> {
        self.state.mapped_context_bytes(gpu)
    }

    /// Session-cache capture of the head state plus the draft policy.
    /// Prompt appends only `observe` (a qualifying input sets the full hold);
    /// drafts are the only decrement, so at a prompt boundary the policy is
    /// the canonical prompt summary.
    pub(crate) fn session_parts(&self) -> Result<(Vec<u8>, StateLayout<'_>), MtpGpuError> {
        let (mut words, parts) = self.state.session_parts()?;
        let policy = self.draft.request_state();
        words.extend([
            u64::from(policy.full_steps),
            u64::from(policy.margin.to_bits()),
        ]);
        Ok((meta_bytes(&words), parts))
    }

    fn session_words(meta: &[u8]) -> Result<Vec<u64>, MtpGpuError> {
        meta_words(meta)
            .filter(|words| words.len() == MTP_SESSION_WORDS + 2)
            .ok_or_else(|| invalid("MTP session snapshot shape mismatch"))
    }

    /// Validate a snapshot's head metadata (shape, mark, boundary row)
    /// without touching any state: a restore is refused here before any owner
    /// mutates.
    pub(crate) fn check_session_restore(&self, meta: &[u8]) -> Result<(), MtpGpuError> {
        let words = Self::session_words(meta)?;
        self.state
            .parse_session_mark(&words[..MTP_SESSION_WORDS])
            .map(|_| ())
    }

    pub(crate) fn prepare_session_restore(
        &mut self,
        gpu: &mut Gpu,
        meta: &[u8],
    ) -> Result<StateLayout<'_>, MtpGpuError> {
        let words = Self::session_words(meta)?;
        self.state
            .prepare_session_restore(gpu, &words[..MTP_SESSION_WORDS])
    }

    pub(crate) fn finish_session_restore(&mut self, meta: &[u8]) -> Result<(), MtpGpuError> {
        let words = Self::session_words(meta)?;
        self.state
            .finish_session_restore(&words[..MTP_SESSION_WORDS])?;
        let policy = &words[MTP_SESSION_WORDS..];
        self.draft.set_request_state(DraftHeadRequestState {
            full_steps: u32::try_from(policy[0])
                .map_err(|_| invalid("MTP session draft policy"))?,
            margin: f32::from_bits(
                u32::try_from(policy[1]).map_err(|_| invalid("MTP session draft policy"))?,
            ),
        });
        Ok(())
    }

    /// See [`MtpGpuState::context_growth_bytes`].
    pub(crate) fn context_growth_bytes(&self, through: usize) -> u64 {
        self.state.context_growth_bytes(through)
    }

    /// See [`MtpGpuState::save_boundary_hidden`].
    pub(crate) fn save_boundary_hidden(
        &mut self,
        gpu: &mut Gpu,
        pending: &GpuTensor,
    ) -> Result<(), MtpGpuError> {
        self.state.save_boundary_hidden(gpu, pending)
    }

    /// See [`MtpGpuState::restore_boundary_hidden`].
    pub(crate) fn restore_boundary_hidden(
        &mut self,
        gpu: &mut Gpu,
        pending: &GpuTensor,
    ) -> Result<bool, MtpGpuError> {
        self.state.restore_boundary_hidden(gpu, pending)
    }
    pub(crate) fn snapshot(&mut self, gpu: &mut Gpu) -> Result<MtpGpuStateSnapshot, MtpGpuError> {
        self.state.snapshot(gpu)
    }

    pub(crate) fn restore(
        &mut self,
        gpu: &mut Gpu,
        snapshot: MtpGpuStateSnapshot,
    ) -> Result<(), MtpGpuError> {
        self.state.restore(gpu, snapshot)
    }
    pub(crate) fn restore_retain(
        &mut self,
        gpu: &mut Gpu,
        snapshot: MtpGpuStateSnapshot,
    ) -> Result<(), MtpGpuError> {
        self.state.restore_retain(gpu, snapshot)
    }

    pub(crate) fn truncate_retain(
        &mut self,
        snapshot: MtpGpuStateSnapshot,
        keep: usize,
        compress: usize,
    ) -> Result<(), MtpGpuError> {
        self.state.truncate_retain(snapshot, keep, compress)
    }

    pub(crate) fn validate_commit(&self, snapshot: MtpGpuStateSnapshot) -> Result<(), MtpGpuError> {
        self.state.validate_commit(snapshot)
    }

    pub(crate) fn commit_validated(&mut self, snapshot: MtpGpuStateSnapshot) {
        self.state.commit_validated(snapshot);
    }

    pub(crate) fn retain_validated(&mut self, snapshot: MtpGpuStateSnapshot) {
        self.state.retain_validated(snapshot);
    }

    pub(crate) fn position(&self) -> usize {
        self.state.position()
    }

    pub(crate) fn parity_state(&self) -> &MtpGpuState {
        &self.state
    }

    /// The last head step's collapsed hidden (the final HC read feeding the
    /// draft) and wide 4H streams, downloaded as F32: the observables the CPU
    /// reference (`reference_mtp::mtp_forward_step`) is pinned against.
    pub(crate) fn download_head_outputs(
        &self,
        gpu: &Gpu,
    ) -> Result<(Vec<f32>, Vec<f32>), MtpGpuError> {
        if self.scratch.hc_mixed.dtype != DType::F32 || self.scratch.wide.dtype != DType::F32 {
            return Err(invalid("MTP head outputs are not F32"));
        }
        Ok((
            gpu.download_f32(&self.scratch.hc_mixed)?,
            gpu.download_f32(&self.scratch.wide)?,
        ))
    }

    /// The draft token the production draft head ranks from an arbitrary
    /// collapsed hidden row (F32, hidden-wide): the GPU lm_head applied to a
    /// caller-supplied row, e.g. the CPU reference's.
    pub(crate) fn draft_from_hidden(
        &mut self,
        gpu: &mut Gpu,
        weights: &Qwen4Weights,
        hidden: &GpuTensor,
    ) -> Result<u32, MtpGpuError> {
        let head = weights.resident(&weights.root.lm_head)?;
        Ok(self.draft.draft(gpu, head, hidden)?)
    }

    pub(crate) fn forward_token_with_logits(
        &mut self,
        gpu: &mut Gpu,
        weights: &Qwen4Weights,
        config: &Qwen4Config,
        token: u32,
        position: usize,
        fresh_qsa_selection: bool,
        logits: &GpuTensor,
        ep: Option<MtpEpGather<'_>>,
    ) -> Result<u32, MtpGpuError> {
        if logits.dtype != DType::F32 || logits.numel() != self.draft.logits().numel() {
            return Err(invalid("MTP logits destination shape mismatch"));
        }
        let next = self
            .forward_token(
                gpu,
                weights,
                config,
                token,
                None,
                position,
                fresh_qsa_selection,
                MtpStep::Predict,
                ep,
            )?
            .ok_or_else(|| invalid("MTP prediction requested but no token produced"))?;
        gpu.copy_d2d(self.draft.logits(), logits, logits.byte_size())?;
        Ok(next)
    }

    pub(crate) fn forward_token(
        &mut self,
        gpu: &mut Gpu,
        weights: &Qwen4Weights,
        config: &Qwen4Config,
        token: u32,
        backbone_hidden: Option<&GpuTensor>,
        position: usize,
        fresh_qsa_selection: bool,
        step: MtpStep,
        ep: Option<MtpEpGather<'_>>,
    ) -> Result<Option<u32>, MtpGpuError> {
        let lengths = self.head_block(
            gpu,
            weights,
            config,
            token,
            backbone_hidden,
            position,
            fresh_qsa_selection,
            step,
            ep,
        )?;
        let next_token = if step == MtpStep::Predict {
            let head = weights.resident(&weights.root.lm_head)?;
            Some(self.draft.draft(gpu, head, &self.scratch.hc_mixed)?)
        } else {
            None
        };
        self.finish_head_step(gpu, step, lengths)?;
        Ok(next_token)
    }

    /// [`Self::forward_token`] with [`MtpStep::Predict`] and the draft read
    /// deferred: the head block, the draft's device work into `top1_out`
    /// (Raw, at least `Gpu::TOPK8_OUT_BYTES`; parsed later by
    /// `self.draft.draft_finish`), the wide-hidden copy and the state
    /// bookkeeping, in `forward_token`'s order.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_token_deferred(
        &mut self,
        gpu: &mut Gpu,
        weights: &Qwen4Weights,
        config: &Qwen4Config,
        token: u32,
        backbone_hidden: Option<&GpuTensor>,
        position: usize,
        fresh_qsa_selection: bool,
        top1_out: &GpuTensor,
        ep: Option<MtpEpGather<'_>>,
    ) -> Result<(), MtpGpuError> {
        if top1_out.dtype != DType::Raw || top1_out.byte_size() < Gpu::TOPK8_OUT_BYTES {
            return Err(invalid(format!(
                "MTP deferred draft output must be Raw with at least {} bytes",
                Gpu::TOPK8_OUT_BYTES
            )));
        }
        let lengths = self.head_block(
            gpu,
            weights,
            config,
            token,
            backbone_hidden,
            position,
            fresh_qsa_selection,
            MtpStep::Predict,
            ep,
        )?;
        let head = weights.resident(&weights.root.lm_head)?;
        self.draft
            .draft_enqueue(gpu, head, &self.scratch.hc_mixed, top1_out)?;
        self.finish_head_step(gpu, MtpStep::Predict, lengths)
    }

    /// The tail of a head step the draft does not touch: the wide-hidden
    /// copy (every step but an append) and the state bookkeeping.
    fn finish_head_step(
        &mut self,
        gpu: &mut Gpu,
        step: MtpStep,
        lengths: (usize, usize, usize, usize, usize),
    ) -> Result<(), MtpGpuError> {
        if step != MtpStep::Append {
            gpu.copy_d2d(
                &self.scratch.wide,
                &self.state.wide_hidden,
                self.scratch.wide.byte_size(),
            )?;
        }
        self.state.commit_step(lengths);
        Ok(())
    }

    /// Head step stage 1 (per lane, host): the backbone-hidden staging, the
    /// I1 position guards, the draft history observation and the one-token
    /// H2D. Everything here is per-lane state; a batched round runs it once
    /// per drafting lane before the shared row stages.
    fn head_prologue(
        &mut self,
        gpu: &mut Gpu,
        config: &Qwen4Config,
        token: u32,
        backbone_hidden: Option<&GpuTensor>,
        position: usize,
    ) -> Result<(), MtpGpuError> {
        // The MTP head is never the plain-AR retained body. Eligibility is
        // stated per forward and otherwise left as the last trunk forward set
        // it, so a head step after an eligible spec AR token would run as if it
        // were being recorded or replayed (HIPF-294).
        gpu.replay.set_forward_eligible(false);
        let wide = config
            .hc_count
            .checked_mul(config.hidden_size)
            .ok_or_else(|| invalid("MTP wide dimension overflow"))?;
        if let Some(hidden) = backbone_hidden {
            if hidden.dtype != DType::F32 || hidden.numel() != wide {
                return Err(invalid(format!(
                    "MTP backbone hidden must be F32 with {wide} elements"
                )));
            }
        } else if !gpu.flags.qwen4_draft_glue_fold_enabled() {
            // `HIPFIRE_QWEN4_DRAFT_GLUE_FOLD` reads the head's own carried hidden in place
            // ([`Self::head_block`]): the stage-1 norm is its only reader and the step's
            // `wide_hidden` write (`finish_head_step`) is stream-ordered after it.
            gpu.copy_d2d(
                &self.state.wide_hidden,
                &self.scratch.backbone_hidden,
                self.state.wide_hidden.byte_size(),
            )?;
        }
        if position != self.state.position {
            return Err(invalid(format!(
                "MTP position mismatch: expected {}, got {position}",
                self.state.position
            )));
        }
        if position >= self.max_seq {
            return Err(invalid("MTP position exceeds QSA capacity"));
        }
        // Mapping is the caller's (`ensure_mapped_capacity`), never here.
        if position >= self.state.mapped_tokens {
            return Err(invalid(format!(
                "MTP position {position} is past the mapped QSA coverage of {} tokens",
                self.state.mapped_tokens
            )));
        }
        require_hc_up(&self.scratch.hc_up, MTP_HC_ROWS, wide, config.hc_lowrank)?;
        self.draft.observe(token);
        self.scratch
            .host_token_bytes
            .copy_from_slice(&(token as i32).to_ne_bytes());
        upload_token_ids(
            &mut self.scratch.token_ring,
            gpu,
            &self.scratch.token_ids.buf,
            &self.scratch.host_token_bytes,
        )?;
        Ok(())
    }

    /// The head step's checks and device work up to (not including) the
    /// draft: returns the lengths the step publishes in
    /// [`Self::finish_head_step`].
    #[allow(clippy::too_many_arguments)]
    fn head_block(
        &mut self,
        gpu: &mut Gpu,
        weights: &Qwen4Weights,
        config: &Qwen4Config,
        token: u32,
        backbone_hidden: Option<&GpuTensor>,
        position: usize,
        fresh_qsa_selection: bool,
        step: MtpStep,
        ep: Option<MtpEpGather<'_>>,
    ) -> Result<(usize, usize, usize, usize, usize), MtpGpuError> {
        let config = config.mtp_geometry();
        self.head_prologue(gpu, config, token, backbone_hidden, position)?;
        let mtp = bound_mtp(weights)?;
        let lengths = {
            let scratch = &self.scratch;
            let state = &self.state;
            let backbone_hidden =
                backbone_hidden.unwrap_or(if gpu.flags.qwen4_draft_glue_fold_enabled() {
                    &state.wide_hidden
                } else {
                    &scratch.backbone_hidden
                });
            let hidden = config.hidden_size;
            let ctx = DispatchCtx::new(gpu);
            // The head's `Q8G256` decode copies (none unless built, [`Qwen4MtpGpu::decode_q8`]):
            // the HC mixers, FC projections and the shared expert / router of this one-row step.
            let few_row_limit = gpu.few_row_limit();
            let copies: &[GpuTensor] = &self.decode_q8;
            let head_copy = |slot, source| decode_copy(copies, slot, 1, few_row_limit, source);
            let mut attn = hyper_desc(weights, &mtp.attn_hyper)?;
            let mut mlp = hyper_desc(weights, &mtp.mlp_hyper)?;
            let mut final_read = hyper_read_desc(weights, &mtp.final_hyper)?;
            attn.read.input_mix_down = head_copy(0, attn.read.input_mix_down);
            attn.read.input_mix_up = head_copy(1, attn.read.input_mix_up);
            mlp.read.input_mix_down = head_copy(2, mlp.read.input_mix_down);
            mlp.read.input_mix_up = head_copy(3, mlp.read.input_mix_up);
            final_read.input_mix_down = head_copy(9, final_read.input_mix_down);
            final_read.input_mix_up = head_copy(10, final_read.input_mix_up);
            let qsa = qsa_desc(weights, &mtp.attention)?;
            let mode = match (step, fresh_qsa_selection) {
                (MtpStep::Append, _) => IndexedAttentionMode::AppendOnly,
                (_, true) => IndexedAttentionMode::Full,
                (_, false) => IndexedAttentionMode::ReuseSelection {
                    selected_len_out: &state.selected_len_out,
                },
            };
            let row_tensors = scratch.row_tensors();
            let attention = head_attention_op(
                config,
                scratch,
                state,
                qsa,
                mode,
                &scratch.hc_mixed,
                &scratch.projected_embedding,
            );
            let lengths = attention.next_lengths()?;
            // Under EP a MoE head step exchanges its expanded rows through the
            // forward's row gather: gather buffer `2 + j % 2` and layer index
            // `trunk_layers + j % 2` for the head's monotonic MoE invocation
            // counter `j` (one increment per MoE head step, never rewound).
            // A lane-local step (`set_lane_local`: an owned draft lane) keeps
            // the same layer index and gather buffer (the lowering and every
            // buffer role are the EP call's) but runs on the full-table
            // runtime with the no-op row gather, and leaves `j` alone so the
            // replicated calls keep their parity in lockstep on every rank.
            let lane_local = self.lane_local && self.ep_bound;
            let mut local_hook: Option<LaneLocalRowGather<'_>> = None;
            let moe_ep: Option<(usize, &GpuTensor, &dyn MoeRowGather)> = if self.ep_bound
                && step != MtpStep::Append
                && matches!(&mtp.ffn, Qwen4FfnWeights::Moe(_))
            {
                let ep = ep
                    .ok_or_else(|| invalid("an EP MTP head step needs the forward's row gather"))?;
                let parity = (self.moe_steps % 2) as usize;
                let hook: &dyn MoeRowGather = if lane_local {
                    local_hook.insert(LaneLocalRowGather { ep: Some(ep.hook) })
                } else {
                    self.moe_steps = self.moe_steps.wrapping_add(1);
                    ep.hook as &dyn MoeRowGather
                };
                Some((
                    config.num_hidden_layers + parity,
                    ep.buffers[2 + parity],
                    hook,
                ))
            } else {
                None
            };
            let head_moe = if lane_local {
                self.moe_full.as_ref()
            } else {
                self.moe.as_ref()
            };
            // A stock-FP8 (qt=55) head has no indexed decode route: its one-row
            // step seals the grouped call (`seal_moe_rows` at one routing row),
            // over the grouped scratch allocated at attach and the one-row
            // scratch's HC rows and FFN output.
            let fp8_router = match (head_moe, self.fp8_moe.as_ref()) {
                (Some(runtime), Some(fp8)) if runtime.is_fp8() && step != MtpStep::Append => {
                    Some(fp8.router_view(config)?)
                }
                _ => None,
            };
            let fp8_layer = match (self.fp8_moe.as_ref(), fp8_router.as_ref()) {
                (Some(fp8), Some(router)) => Some(fp8.layer_scratch(scratch, router)),
                _ => None,
            };
            // The MTP layer's FFN is the trunk's kind (`attach` refuses a
            // head whose FFN weights disagree with the profile).
            let ffn = if step == MtpStep::Append {
                None
            } else {
                Some(match (&mtp.ffn, head_moe) {
                    (Qwen4FfnWeights::Moe(_), Some(runtime)) if runtime.is_fp8() => {
                        if moe_ep.is_some() {
                            return Err(invalid(
                                "stock-FP8 head experts run on one device; they take no EP row gather",
                            ));
                        }
                        let layer = fp8_layer.as_ref().ok_or_else(|| {
                            invalid(
                                "a stock-FP8 MTP head step needs the head's grouped MoE scratch",
                            )
                        })?;
                        MtpFfnCall::Moe(seal_moe_rows(&ctx, config, 0, runtime, 1, layer, None)?)
                    }
                    (Qwen4FfnWeights::Moe(_), Some(runtime)) => {
                        let own = runtime.own_decode_weights();
                        let moe_copies = (!self.decode_q8.is_empty()).then(|| MoeDecodeCopies {
                            router: head_copy(7, own.router),
                            selector: head_copy(8, own.selector),
                            gate: head_copy(4, own.gate),
                            up: head_copy(5, own.up),
                            down: head_copy(6, own.down),
                        });
                        MtpFfnCall::Moe(seal_moe_decode(
                            &ctx,
                            config,
                            moe_ep.map_or(0, |(layer, _, _)| layer),
                            runtime,
                            &scratch.hc_mixed,
                            &scratch.ffn_output,
                            Qwen4MoeScratch {
                                router_logits: &scratch.router_logits,
                                scalar_buf: &scratch.moe_scalar,
                                x_rot_local: &scratch.moe_x_rot,
                                gate_up_buf: &scratch.moe_gate_up,
                                gate_buf: &scratch.moe_gate,
                                up_buf: &scratch.moe_up,
                                ffn_hidden: &scratch.moe_hidden,
                                // The shared down projection must not
                                // overwrite the routed accumulator.
                                ffn_out: &scratch.projected_embedding,
                                gate_batch: &scratch.moe_gate_batch,
                                up_batch: &scratch.moe_up_batch,
                                rot_batch: &scratch.moe_rot_batch,
                                topk_indices: &scratch.moe_topk_indices,
                                topk_weights: &scratch.moe_topk_weights,
                                down_expanded: match moe_ep {
                                    Some((_, buffer, _)) => buffer,
                                    None => &scratch.moe_down_expanded,
                                },
                            },
                            moe_copies,
                            moe_ep.map(|(_, _, hook)| hook),
                        )?)
                    }
                    (Qwen4FfnWeights::Dense(dense), None) => {
                        let gate = dense_ref(weights, &dense.gate)?;
                        MtpFfnCall::Dense(GatedMlpOp {
                            rows: 1,
                            hidden,
                            intermediate: gate.m,
                            x: &scratch.hc_mixed,
                            pre_norm: None,
                            gate,
                            up: dense_ref(weights, &dense.up)?,
                            down: dense_ref(weights, &dense.down)?,
                            activation: Activation::Silu,
                            storage: MlpStorage::Bf16Source,
                            output: MlpOutput::Write(&scratch.ffn_output),
                            ladder: MlpLadder::Trunk,
                            // The MoE batch scratch, sized to the dense
                            // intermediate for a dense profile.
                            scratch: GatedMlpScratch {
                                gate: &scratch.moe_gate_batch,
                                up: &scratch.moe_up_batch,
                                act: &scratch.moe_gate_batch,
                                x_rot: &scratch.rotation,
                            },
                        })
                    }
                    _ => return Err(invalid("MTP FFN weights and runtime disagree")),
                })
            };
            let views = HeadRowViews::new(&row_tensors, config, MTP_HC_ROWS, false);
            let mut steps: SmallVec<[Step<'_>; 16]> = SmallVec::new();
            push_head_rows_front(
                &mut steps,
                weights,
                config,
                mtp,
                &row_tensors,
                &views,
                MTP_HC_ROWS,
                gpu.flags.qwen4_draft_glue_fold_enabled(),
                backbone_hidden,
                &attn.read,
                head_copy(11, dense_ref(weights, &mtp.fc_embedding)?),
                head_copy(12, dense_ref(weights, &mtp.fc_hidden)?),
            )?;
            steps.push(Step::IndexedAttention(attention));
            push_head_rows_back(
                &mut steps,
                config,
                &row_tensors,
                MTP_HC_ROWS,
                &attn.write,
                &mlp.read,
                &mlp.write,
                &final_read,
                ffn,
                step == MtpStep::Predict,
            );
            validate_steps(gpu, &steps)?;
            execute_validated_steps(gpu, &ctx, &steps)?;
            #[cfg(feature = "lab")]
            if moe_ep.is_some() {
                lab_expert_trace::record(
                    gpu,
                    &scratch.moe_topk_indices,
                    1,
                    config.num_experts_per_tok,
                    weights.ep_placement(),
                    lane_local,
                )?;
            }
            lengths
        };
        Ok(lengths)
    }

    /// The route [`Self::append_rows`] runs for this head on this GPU ([`AppendRoute`]), or
    /// `None` (the per-row route): exact gfx1151 or gfx1201 (where the tiled Q8_0 projection
    /// repeats the dot of the per-row Q8_0 GEMV: the K = 2560 staged GEMV on gfx1151,
    /// `gemv_q8_0` on gfx1201; other arches have no proven batched twin) and the shipped
    /// weight formats and shapes, or the head's built `Q8G256` decode copies on either arch.
    pub(crate) fn append_rows_route(
        &self,
        gpu: &Gpu,
        weights: &Qwen4Weights,
        config: &Qwen4Config,
    ) -> Option<AppendRoute> {
        let config = config.mtp_geometry();
        if !(gpu.arch_caps.is_gfx1151() || gpu.arch_caps.is_gfx1201()) {
            return None;
        }
        let w = AppendWidths::new(config)?;
        AppendWeights::resolve(gpu, weights, &self.decode_q8, config, &w)
            .ok()
            .map(|mw| mw.route)
            // With batched fill off only the staged DET route still needs scratch.
            .filter(|route| {
                route.prompt_det(mtp_append_det_enabled(gpu))
                    || crate::mtp_spec::mtp_batched_fill_enabled()
            })
    }

    /// [`MtpStep::Append`] for `tokens.len()` consecutive prompt rows starting
    /// at `position`, row `i` paired with `hidden` row `i` (the caller supplies
    /// the pairing: the token at position `p` pairs with the target hidden of
    /// position `p - 1`, prompt position 0 with its own hidden, as the per-row
    /// loop does). Runs the per-row `forward_token` Append
    /// op sequence once over all rows, calling the rdna-compute entry points
    /// directly (never the `Step` dispatcher or `project_weight`, whose
    /// multi-row routes change the arithmetic): each op is the single-row
    /// kernel with a rows grid, or a multi-row kernel whose per-row
    /// reduction order is the single-row kernel's.
    ///
    /// `hidden` holds at least `tokens.len()` rows of `hc_count * hidden`
    /// F32. Draft request state sees every token in order, as `forward_token`
    /// observes each; the QSA state commits `position + tokens.len()` rows.
    /// `wide_hidden`, the selection and its length are not touched (the
    /// per-row Append leaves them alone too).
    ///
    /// `context` names the caller. [`MtpFillContext::PromptFill`] takes the
    /// DET route (all seven projections through the fixed-row native kernels)
    /// on exact gfx1151, which also takes a lone row; [`MtpFillContext::DecodeFill`]
    /// always runs the incumbent kernels (at least two rows) and is refused on
    /// [`AppendRoute::DecodeCopiesQ8g`], which serves prompt fills only.
    ///
    /// `device_ids`, when given, holds `tokens` as `tokens.len()` device i32
    /// ids (at least that many bytes) that the embedding gather reads in place
    /// of the scratch upload: the trunk forward's uploaded rows, or the
    /// caller's once-per-chunk `MtpAppendScratch::upload_prompt_ids` rows.
    /// The backing allocation must remain live and any later writes must be
    /// ordered after the enqueued embedding gather; returning from this call
    /// does not imply device completion. With `device_ids` this call never
    /// blocks the host; without it the scratch upload is
    /// `Gpu::htod_stream_ordered`: enqueued on the active stream and waited
    /// on there (a blocking `hipMemcpy` only when no stream is active).
    pub(crate) fn append_rows(
        &mut self,
        gpu: &mut Gpu,
        weights: &Qwen4Weights,
        config: &Qwen4Config,
        context: MtpFillContext,
        scratch: &mut MtpAppendScratch,
        tokens: &[u32],
        hidden: &GpuTensor,
        device_ids: Option<&GpuTensor>,
        position: usize,
    ) -> Result<(), MtpGpuError> {
        // Never the plain-AR retained body (see `head_prologue`).
        gpu.replay.set_forward_eligible(false);
        let config = config.mtp_geometry();
        let rows = tokens.len();
        let w = AppendWidths::new(config).ok_or_else(|| invalid("MTP append width overflow"))?;
        let det = append_rows_det(
            context,
            scratch.route.prompt_det(mtp_append_det_enabled(gpu)),
        );
        let min_rows = append_rows_min(det);
        if rows < min_rows || rows > scratch.rows {
            return Err(invalid(format!(
                "MTP batched append of {rows} rows needs {min_rows}..={} (scratch capacity{})",
                scratch.rows,
                if det {
                    ""
                } else {
                    "; the incumbent multirow projections take two rows or more"
                }
            )));
        }
        let hidden_elements = rows
            .checked_mul(w.wide)
            .ok_or_else(|| invalid("MTP batched append hidden extent overflow"))?;
        if hidden.dtype != DType::F32 || hidden.numel() < hidden_elements {
            return Err(invalid(format!(
                "MTP batched append hidden must be F32 with at least {hidden_elements} elements"
            )));
        }
        if !(gpu.arch_caps.is_gfx1151() || gpu.arch_caps.is_gfx1201()) {
            return Err(invalid("MTP batched append needs exact gfx1151 or gfx1201"));
        }
        if position != self.state.position {
            return Err(invalid(format!(
                "MTP position mismatch: expected {}, got {position}",
                self.state.position
            )));
        }
        let end = position
            .checked_add(rows)
            .ok_or_else(|| invalid("MTP batched append position overflow"))?;
        if end > self.max_seq {
            return Err(invalid("MTP position exceeds QSA capacity"));
        }
        // Mapping is the caller's (`ensure_mapped_capacity`), never here.
        if end > self.state.mapped_tokens {
            return Err(invalid(format!(
                "MTP rows through position {} are past the mapped QSA coverage of {} tokens",
                end - 1,
                self.state.mapped_tokens
            )));
        }
        let ids_bytes = rows
            .checked_mul(std::mem::size_of::<i32>())
            .ok_or_else(|| invalid("MTP batched append token id extent overflow"))?;
        if let Some(ids) = device_ids {
            if ids.buf.size() < ids_bytes {
                return Err(invalid(format!(
                    "MTP batched append device token ids hold {} bytes, need {ids_bytes}",
                    ids.buf.size()
                )));
            }
        }
        let compress = config.indexer_compress_ratio;
        if compress == 0 {
            return Err(invalid("MTP indexer compress ratio is zero"));
        }
        let mw = AppendWeights::resolve(gpu, weights, &self.decode_q8, config, &w)?;
        if mw.route != scratch.route {
            return Err(invalid(
                "MTP append scratch belongs to a different head route",
            ));
        }
        if context == MtpFillContext::DecodeFill && !mw.route.decode_fill() {
            return Err(invalid(format!(
                "MTP batched append route {:?} serves prompt fills only",
                mw.route
            )));
        }
        if det {
            // Refused before the draft state observes anything: the DET dense
            // kernel's M / K limits against the seven projection weights.
            for (label, weight) in [
                ("fc_embedding", &mw.fc_embedding),
                ("fc_hidden", &mw.fc_hidden),
                ("HC down", &mw.hc.input_mix_down),
                ("HC up", &mw.hc.input_mix_up),
                ("indexer_qk", &mw.qsa.indexer_qk),
                ("k_proj", &mw.qsa.k),
                ("v_proj", &mw.qsa.v),
            ] {
                if !det_dense_shape_ok(weight.m, weight.k, rows) {
                    return Err(invalid(format!(
                        "MTP DET append {label} [{}x{}] is outside the DET kernel's limits (M % 16 == 0, K % 64 == 0)",
                        weight.m, weight.k
                    )));
                }
            }
        }
        for &token in tokens {
            self.draft.observe(token);
        }
        // Given device ids (the trunk's already uploaded rows or the prompt
        // chunk's one upload, same bytes as `tokens`) skip the host fill and
        // copy; otherwise the scratch uploads, ordered on the active stream
        // (a decode fill runs inside the steady step: no legacy null-stream copy).
        let token_ids = match device_ids {
            Some(ids) => ids,
            None => {
                for (bytes, &token) in scratch.host_token_bytes.chunks_exact_mut(4).zip(tokens) {
                    bytes.copy_from_slice(&(token as i32).to_ne_bytes());
                }
                gpu.htod_stream_ordered(
                    &scratch.token_ids.buf,
                    0,
                    &scratch.host_token_bytes[..rows * std::mem::size_of::<i32>()],
                )?;
                &scratch.token_ids
            }
        };

        // Exactly-`rows` views: HC norm and read derive their row count from
        // the tensor extent.
        let view = |tensor: &GpuTensor, width: usize| tensor.sub_offset(0, rows * width);
        let backbone = view(hidden, w.wide);
        let token_embedding = view(&scratch.token_embedding, w.hidden);
        let embedding_norm = view(&scratch.embedding_norm, w.hidden);
        let projected_embedding = view(&scratch.projected_embedding, w.hidden);
        let hidden_norm = view(&scratch.hidden_norm, w.wide);
        let projected_hidden = view(&scratch.projected_hidden, w.wide);
        let wide = view(&scratch.wide, w.wide);
        let hc_normalized = view(&scratch.hc_normalized, w.wide);
        let hc_low = view(&scratch.hc_low, config.hc_lowrank);
        let hc_up = view(&scratch.hc_up, w.wide);
        let hc_mixed = view(&scratch.hc_mixed, w.hidden);
        let index = view(&scratch.index, w.index_width);
        let qsa_k = view(&scratch.qsa_k, w.kv_width);
        let qsa_v = view(&scratch.qsa_v, w.kv_width);

        // Embed (`Step::Embed`): the Q8_0 table, one grid row per token.
        gpu.embedding_lookup_q8_batched(mw.embedding, &token_embedding, token_ids, rows, w.hidden)?;
        hyper_norm(
            gpu,
            &HyperNorm {
                input: &token_embedding,
                norm_weight: mw.norm_embedding,
                normalized: &embedding_norm,
                branches: 1,
                hidden: w.hidden,
                state_bf16: false,
            },
        )?;
        // Incumbent (the default, and every `DecodeFill`): G1 (byte identity vs
        // the per-row reference) governs every `gemm_bf16_xf32_multirow` and
        // tiled projection below; the reference
        // is the per-row kernel of each operator on the running arch:
        //   - fc_embedding and HC up: singleton `gemv_bf16_xf32` (gfx1201
        //     runs the shipped `gemv_bf16_xf32` kernel);
        //   - fc_hidden (four branch rows per token): on gfx1201
        //     `gemv_bf16_xf32_x4_rows_r4`, not four singleton GEMVs;
        //   - HC down: the K4 singleton (`gemv_bf16_xf32_k4`, scale 1/4);
        //   - QSA indexer_qk / K / V (Q8_0): on gfx1151 the K = 2560 staged
        //     `gemv_q8_0`, on gfx1201 the unstaged `gemv_q8_0` (the staged
        //     tiled kernel repeats the same dot arithmetic).
        // On gfx1151 `gemm.rs` selects by (m, k, batch): (2560, 2560) is on
        // the r16 allowlist for batch >= 64 (`r16w4t` / `r16w4` / `r16`,
        // documented bitwise to the four-row kernel) and the base four-row
        // kernel below that; (10240, 320) is not on the allowlist and
        // K = 320 takes the `pto2` tile (257..=512, LDS weights, also
        // documented bitwise to the four-row kernel). The same selector
        // runs on gfx1201 (the `r16*_gfx1151` names are not gfx1151-only).
        // If G1 shows any difference for a pair, replace that call
        // with a rows-grid twin of the single-row kernel (`blockIdx.y`
        // token tile over `gemv_bf16_xf32_rows_body`) before tuning
        // anything. Never route these through `project_weight` /
        // `gemm_bf16_xf32_f16_wmma_qwen4` (F16 WMMA from 512 rows).
        //
        // DET (`PromptFill` on exact gfx1151, `det` below): all seven projections run the
        // fixed-row native kernels instead (F16 WMMA, F32 accumulate, one ascending-K
        // chain per output, no split-K, no epilogue). That arithmetic is
        // deterministic and row-invariant (a row's bytes do not depend on its
        // batch or sub-chunk) but it is NOT G1: the operands are F16-narrowed
        // (BF16 weights through a model-lifetime F16 shadow, X rounded to F16
        // per call; a narrower exponent range than BF16/F32) and the
        // gfx11 WMMA's internal dot order is its own, so the outputs are not
        // byte-equal to the incumbent kernels or to the per-row reference.
        append_dense_projection(
            gpu,
            det,
            &mw.fc_embedding,
            &embedding_norm,
            &projected_embedding,
            rows,
        )?;
        hyper_norm(
            gpu,
            &HyperNorm {
                input: &backbone,
                norm_weight: mw.norm_hidden,
                normalized: &hidden_norm,
                branches: config.hc_count,
                hidden: w.hidden,
                state_bf16: false,
            },
        )?;
        // The four branch rows of a token are four projection rows
        // (per-row: `gemv_bf16_xf32_x4_rows` over rows = hc_count).
        append_dense_projection(
            gpu,
            det,
            &mw.fc_hidden,
            &hidden_norm,
            &projected_hidden,
            rows * config.hc_count,
        )?;
        gpu.broadcast_add_rows_f32(
            &projected_hidden,
            &projected_embedding,
            &wide,
            config.hc_count,
            w.hidden,
            rows,
        )?;

        // Attention-side HC read (`execute_hyper_read_inner`, rows = 1 route).
        hyper_norm(
            gpu,
            &HyperNorm {
                input: &wide,
                norm_weight: mw.hc.norm,
                normalized: &hc_normalized,
                branches: config.hc_count,
                hidden: w.hidden,
                state_bf16: false,
            },
        )?;
        if mw.hc.input_mix_down.dtype == DType::HC8E4M3Row {
            // HC8 sidecar mixers (exact gfx1201): down (+ hc_act) and up on the `hc8_gemm`
            // kernel, bitwise the per-row HC read's launches (the kernel is row-invariant).
            append_hc8_read(
                gpu,
                det,
                &mw.hc,
                &hc_normalized,
                &hc_low,
                &hc_up,
                rows,
                config.hc_count,
            )?;
        } else if det {
            // DET: the raw fixed-ascending-K F16 WMMA down projection, then the
            // HC read activation (`hc_activation_fused_f32`, scale 1/branches,
            // in place over the F32 `hc_low` rows) the incumbent fuses into the
            // K4 GEMV epilogue; the same SiLU expression, not a second one.
            gpu.gemm_bf16_xf32_mtp_dense_det_pm(
                mw.hc.input_mix_down.buf,
                &hc_normalized,
                &hc_low,
                mw.hc.input_mix_down.m,
                mw.hc.input_mix_down.k,
                rows,
            )?;
            hc_activation_fused_f32(
                gpu,
                &HcActivationFused {
                    values: &hc_low,
                    scale: 1.0 / config.hc_count as f32,
                    bf16_out: None,
                },
            )?;
        } else if mw.hc.input_mix_down.dtype == DType::Q8G256 {
            // The per-row HC read's decode down on the Q8G256 copy (K split, 1/branches
            // activation in its epilogue).
            append_q8g_projection(
                gpu,
                &mw.hc.input_mix_down,
                &hc_normalized,
                &hc_low,
                rows,
                Some(1.0 / config.hc_count as f32),
            )?;
        } else {
            // The long-K down projection keeps the K4 quarter fold and applies
            // the 1/branches activation in its epilogue, as the per-row route does.
            gpu.gemv_bf16_xf32_k4_rows_tiled(
                mw.hc.input_mix_down.buf,
                &hc_normalized,
                &hc_low,
                mw.hc.input_mix_down.m,
                mw.hc.input_mix_down.k,
                Some(1.0 / config.hc_count as f32),
                rows,
            )?;
        }
        if mw.hc.input_mix_up.dtype != DType::HC8E4M3Row {
            append_dense_projection(gpu, det, &mw.hc.input_mix_up, &hc_low, &hc_up, rows)?;
        }
        hyper_read_projected(
            gpu,
            &HyperReadProjected {
                input: &wide,
                norm_weight: mw.hc.norm,
                up: &hc_up,
                normalized: &hc_normalized,
                mixed: &hc_mixed,
                branches: config.hc_count,
                hidden: w.hidden,
            },
        )?;

        // QSA append-only: index, K and V projections of the mixed row.
        if det {
            // DET: the fixed-row Q8_0 projection (`mtp_q8_det_pm_launch`), not
            // the staged GEMV's arithmetic. The mixed row converts F32 -> F16
            // RNE once (the shared X scratch, same stream) for all three
            // projections; each launch reads it in place.
            let mixed16 = gpu.qwen4_convert_f16_x(&hc_mixed, rows * w.hidden)?;
            for (weight, output) in [
                (&mw.qsa.indexer_qk, &index),
                (&mw.qsa.k, &qsa_k),
                (&mw.qsa.v, &qsa_v),
            ] {
                gpu.mtp_q8_det_pm_launch(weight.buf, &mixed16, output, weight.m, weight.k, rows)?;
            }
        } else if mw.route == AppendRoute::DecodeCopiesQ8g {
            // The per-row step's `gemv_q8_0` (K = hidden), each row bitwise it.
            for (weight, output) in [
                (&mw.qsa.indexer_qk, &index),
                (&mw.qsa.k, &qsa_k),
                (&mw.qsa.v, &qsa_v),
            ] {
                gpu.gemv_q8_0_rows_exact(weight.buf, &hc_mixed, output, weight.m, w.hidden, rows)?;
            }
        } else {
            gpu.gemv_q8_0_k2560_staged_rows_tiled(
                mw.qsa.indexer_qk.buf,
                &hc_mixed,
                &index,
                mw.qsa.indexer_qk.m,
                rows,
            )?;
            gpu.gemv_q8_0_k2560_staged_rows_tiled(
                mw.qsa.k.buf,
                &hc_mixed,
                &qsa_k,
                mw.qsa.k.m,
                rows,
            )?;
            gpu.gemv_q8_0_k2560_staged_rows_tiled(
                mw.qsa.v.buf,
                &hc_mixed,
                &qsa_v,
                mw.qsa.v.m,
                rows,
            )?;
        }
        {
            let state = &self.state;
            indexed_attention_append_prologue(
                gpu,
                &IndexedAttentionAppendPrologue {
                    index_row: &index,
                    keys: &qsa_k,
                    values: &qsa_v,
                    full_keys: &state.full_keys,
                    full_values: &state.full_values,
                    raw_index_keys: &state.raw_index_keys,
                    index_q_norm: mw.qsa.indexer_q_norm,
                    k_norm: mw.qsa.k_norm,
                    index_heads: config.indexer_n_heads,
                    index_dim: config.indexer_head_dim,
                    index_kv_width: w.index_kv_width,
                    kv_heads: config.num_key_value_heads,
                    head_dim: config.head_dim,
                    position,
                    rows,
                    // The one MTP layer keeps the exact F32 QSA state.
                    format: QsaKvFormat::F32,
                    yarn: config.rope().yarn(config.head_dim.min(64)),
                },
            )?;
            // Pool exactly the blocks these rows complete, from raw keys the
            // prologue just wrote (a block straddling `end` waits for the next
            // call, whose first block is `position / compress`).
            let complete = end / compress;
            if complete > 0 {
                indexed_attention_pool_rope_incremental(
                    gpu,
                    &IndexedAttentionPoolRope {
                        raw_keys: &state.raw_index_keys,
                        pooled: &state.pooled_keys,
                        norm: Some(mw.qsa.indexer_k_norm),
                        block_count: complete,
                        compress,
                        index_dim: w.index_kv_width,
                        position: Some(QsaPositionBinding {
                            position_start: position,
                            rows,
                        }),
                        grid_bound: state.pooled_capacity,
                        yarn: config.rope().yarn(w.index_kv_width.min(64)),
                    },
                )?;
            }
        }

        let state = &mut self.state;
        state.position = end;
        state.full_len = end;
        state.raw_len = end;
        state.pooled_len = end / compress;
        state.selected_len = 0;
        state.step_index = state.step_index.wrapping_add(rows);
        Ok(())
    }
}

/// One developer-profile MTP head row read back to the host
/// ([`crate::bundle::Qwen4Bundle::mtp_dev_row`]).
#[cfg(feature = "qwen4-dev-profiles")]
pub struct MtpDevRow {
    /// The draft token the head ranked.
    pub draft_token: u32,
    /// Head logits over the vocabulary (the model's own LM head, token order).
    pub logits: Vec<f32>,
    /// The mixed `[hidden]` row the LM head reads (after the final HC read).
    pub sample_hidden: Vec<f32>,
    /// The `[hc_count * hidden]` streams after the layer's MLP HC write.
    pub multi_hidden: Vec<f32>,
}

#[cfg(feature = "qwen4-dev-profiles")]
impl crate::bundle::Qwen4Bundle {
    /// Developer-profile direct input of the native MTP head: one Predict
    /// step of `token` at `position` (the head's next position) conditioned
    /// on the caller's `[hc_count * hidden]` backbone streams `backbone`
    /// instead of the head's own previous hidden, with a fresh QSA
    /// selection. The step is the production `forward_token`; only the
    /// hidden source and the read-back are different. Refused for the
    /// pinned Flash-Next profile.
    pub fn mtp_dev_row(
        &mut self,
        gpu: &mut Gpu,
        token: u32,
        backbone: &[f32],
        position: usize,
    ) -> Result<MtpDevRow, crate::bundle::BundleError> {
        use crate::bundle::BundleError;
        let forward = |message: String| BundleError::Forward(message);
        if self.config.profile.is_flash_next() {
            return Err(forward(
                "the direct MTP row feed is for developer profiles only".into(),
            ));
        }
        let wide = self
            .config
            .hc_count
            .checked_mul(self.config.hidden_size)
            .ok_or_else(|| forward("MTP wide dimension overflow".into()))?;
        if backbone.len() != wide {
            return Err(forward(format!(
                "MTP backbone row has {} values, expected {wide}",
                backbone.len()
            )));
        }
        let mtp = self
            .mtp
            .as_mut()
            .ok_or_else(|| forward("Qwen4 MTP resources are not attached".into()))?;
        let required = position
            .checked_add(1)
            .ok_or_else(|| forward("Qwen4 MTP position overflows".into()))?;
        mtp.ensure_mapped_capacity(gpu, required)
            .map_err(|error| forward(error.to_string()))?;
        let input = gpu
            .upload_f32(backbone, &[wide])
            .map_err(BundleError::Hip)?;
        let step = mtp.forward_token(
            gpu,
            &self.weights,
            &self.config,
            token,
            Some(&input),
            position,
            true,
            MtpStep::Predict,
            // Developer profiles never run under EP.
            None,
        );
        let freed = gpu.free_tensor(input);
        let draft_token = step
            .map_err(|error| forward(error.to_string()))?
            .ok_or_else(|| forward("MTP prediction requested but no token produced".into()))?;
        freed.map_err(BundleError::Hip)?;
        gpu.hip.device_synchronize().map_err(BundleError::Hip)?;
        let mut row = MtpDevRow {
            draft_token,
            logits: Vec::new(),
            sample_hidden: Vec::new(),
            multi_hidden: Vec::new(),
        };
        for (tensor, out) in [
            (mtp.draft.logits(), &mut row.logits),
            (&mtp.scratch.hc_mixed, &mut row.sample_hidden),
            (&mtp.state.wide_hidden, &mut row.multi_hidden),
        ] {
            gpu.download_f32_into(tensor, out)
                .map_err(BundleError::Hip)?;
        }
        Ok(row)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::compact_test_config;
    use crate::state::Qwen4State;

    fn sum(sizes: &[u64]) -> u64 {
        sizes.iter().sum()
    }

    /// The batched head call is 32 rows on exact single-device gfx942 only, and the rows scratch
    /// (so the census, which shares [`MtpRowsScratch::shapes`]) holds 32 rows exactly where the
    /// stock-FP8 profile loads (admitted on single-device gfx942 only); every other profile
    /// keeps 8 rows.
    #[test]
    fn draft_call_width_is_32_on_single_device_gfx942_only() {
        assert_eq!(MTP_DRAFT_LANES_MAX, 8);
        assert_eq!(MTP_DRAFT_LANES_MAX_GFX942, 32);
        for (capacity, gfx942, ep, want) in [
            (32, true, false, 32),
            (32, true, true, 8),
            (32, false, false, 8),
            (32, false, true, 8),
            (8, true, false, 8),
            (8, true, true, 8),
            (8, false, false, 8),
        ] {
            assert_eq!(
                call_rows_for(capacity, gfx942, ep),
                want,
                "capacity {capacity}, gfx942 {gfx942}, ep {ep}"
            );
        }
        let packed = compact_test_config();
        let stock = packed.clone().into_stock_mtp().unwrap();
        assert_eq!(draft_call_capacity(&packed), MTP_DRAFT_LANES_MAX);
        assert_eq!(draft_call_capacity(&stock), MTP_DRAFT_LANES_MAX_GFX942);
        for (config, rows) in [(&packed, 8usize), (&stock, 32)] {
            let geometry = config.mtp_geometry();
            let shapes = MtpRowsScratch::shapes(config).unwrap().unwrap();
            // token ids (i32 per row), the draft ranking's logits and rotated rows, and the
            // attention output rows scale with the call width; the per-expert counters do not.
            assert_eq!(shapes[0], (rows * 4, DType::Raw));
            assert_eq!(shapes[1].0, rows * geometry.hidden_size);
            assert_eq!(shapes[37].0, rows * geometry.vocab_size);
            assert_eq!(shapes[38].0, rows * geometry.hidden_size);
            assert_eq!(
                shapes[43].0,
                rows * geometry.num_attention_heads * geometry.head_dim
            );
            assert_eq!(shapes[30].0, geometry.num_experts * 4);
        }
    }

    /// Operator and fill scratch inventories are their owners' own shape
    /// tables: one entry per tensor, summing to the byte queries, with the
    /// append scratch refusing overflow like its byte query.
    #[test]
    fn scratch_allocation_sizes_follow_the_shape_tables() {
        let config = compact_test_config();
        let sizes = MtpGpuScratch::allocation_sizes(&config).unwrap();
        assert_eq!(sizes.len(), MTP_SCRATCH_TENSORS);
        assert_eq!(
            Some(sum(&sizes) as usize),
            MtpGpuScratch::device_bytes(&config).ok()
        );
        for (rows, id_rows) in [(1usize, 1usize), (1, 1536), (256, 4096), (1024, 1536)] {
            let sizes = MtpAppendScratch::allocation_sizes(&config, rows, id_rows).unwrap();
            assert_eq!(sizes.len(), MTP_APPEND_TENSORS);
            assert_eq!(
                Some(sum(&sizes) as usize),
                MtpAppendScratch::device_bytes(&config, rows, id_rows)
            );
        }
        assert_eq!(
            MtpAppendScratch::allocation_sizes(&config, usize::MAX, 1),
            None
        );
        assert_eq!(
            MtpAppendScratch::allocation_sizes(&config, 1, usize::MAX),
            None
        );
        assert_eq!(MtpAppendScratch::device_bytes(&config, usize::MAX, 1), None);
    }

    /// The head state's inventory: four context arenas (legacy whole, VMM
    /// mapped pages), the carries, and exactly one snapshot backup per
    /// in-place carry; sums to `MtpGpuState::device_bytes`.
    #[test]
    fn state_allocation_sizes_charge_arenas_carries_and_backups_once() {
        use hipfire_runtime::kv_backend::{
            KvChunkPlan, DEFAULT_KV_CHUNK_TOKENS, DEFAULT_VMM_PHYSICAL_CHUNK_BYTES,
        };
        let config = compact_test_config();
        let row = (config.hc_count * config.hidden_size * 4) as u64;
        let selected = (config.qsa_selected_capacity() * 4) as u64;
        let granularity = 2 << 20;
        for context in [
            Qwen4ContextCommit::legacy(1024),
            Qwen4ContextCommit::legacy(262_144),
            Qwen4ContextCommit::new(Qwen4KvBackend::Vmm, 8193, 1025, granularity),
            Qwen4ContextCommit::new(Qwen4KvBackend::Vmm, 262_144, 1536, granularity),
            Qwen4ContextCommit::new(Qwen4KvBackend::Vmm, 100, 8192, granularity),
        ] {
            let sizes = MtpGpuState::allocation_sizes(&config, &context).unwrap();
            assert_eq!(
                Some(sum(&sizes) as usize),
                MtpGpuState::device_bytes(&config, &context),
                "{context:?}"
            );
            // Carries and backups follow the four arenas.
            assert_eq!(
                sizes[4..],
                [selected, 4, row, row, selected, 4, row],
                "{context:?}"
            );
            // The arenas against the owner's plan per stride.
            let mapped = |row_bytes: usize, rows: usize, tokens: usize| match context.backend {
                Qwen4KvBackend::Legacy => (row_bytes * rows) as u64,
                Qwen4KvBackend::Vmm => KvChunkPlan::new(
                    row_bytes,
                    rows,
                    DEFAULT_KV_CHUNK_TOKENS,
                    granularity,
                    DEFAULT_VMM_PHYSICAL_CHUNK_BYTES,
                )
                .unwrap()
                .mapped_bytes_for_tokens(tokens)
                .unwrap() as u64,
            };
            let kv = config.num_key_value_heads * config.head_dim * 4;
            let index = config.indexer_kv_heads * config.indexer_head_dim * 4;
            let pooled = context.max_seq.div_ceil(config.indexer_compress_ratio);
            let pooled_tokens = context.tokens.div_ceil(config.indexer_compress_ratio);
            assert_eq!(
                sizes[..4],
                [
                    mapped(kv, context.max_seq, context.tokens),
                    mapped(kv, context.max_seq, context.tokens),
                    mapped(index, context.max_seq, context.tokens),
                    mapped(index, pooled, pooled_tokens),
                ],
                "{context:?}"
            );
        }
        assert_eq!(
            MtpGpuState::allocation_sizes(&config, &Qwen4ContextCommit::legacy(usize::MAX)),
            None
        );
    }

    /// Resident and build-scratch inventories of the whole head are the
    /// operator scratch, state, MoE tables and draft head, and sum to
    /// `Qwen4MtpGpu::device_bytes` for every head dtype and context commit.
    #[test]
    fn head_allocation_sizes_sum_to_the_head_device_bytes() {
        let config = compact_test_config();
        for context in [
            Qwen4ContextCommit::legacy(4096),
            Qwen4ContextCommit::new(Qwen4KvBackend::Vmm, 262_144, 1536, 2 << 20),
        ] {
            for head in [
                DType::BF16,
                DType::Q8_0,
                DType::MQ6G256V2,
                DType::MQ5G256V2,
                DType::F32,
            ] {
                let (resident, scratch) =
                    Qwen4MtpGpu::allocation_sizes(&config, &context, head, false).unwrap();
                assert_eq!(
                    Some((sum(&resident) as usize, sum(&scratch) as usize)),
                    Qwen4MtpGpu::device_bytes(&config, &context, head, false),
                    "{head:?} {context:?}"
                );
                let mut parts = MtpGpuScratch::allocation_sizes(&config).unwrap();
                parts.extend(MtpGpuState::allocation_sizes(&config, &context).unwrap());
                parts.extend(Qwen4MoeLayerRuntime::allocation_sizes(&config).unwrap());
                assert_eq!(resident[..parts.len()], parts[..]);
                assert!(resident.iter().chain(&scratch).all(|&bytes| bytes > 0));
            }
        }
    }

    /// A capture carries a restorable boundary row only when the row was saved
    /// for exactly the captured position, at any position (a prefill chunk
    /// boundary such as 8192, or a live-position park such as 17051).
    #[test]
    fn boundary_word_is_restorable_only_for_the_position_it_was_saved_at() {
        for position in [1usize, 4096, 8192, 17051, 32767] {
            let word = boundary_word(Some(position), position);
            assert_eq!(word, position as u64 + 1);
            assert!(boundary_word_names(word, position));
            // Never saved: the capture is refused at restore.
            let unsaved = boundary_word(None, position);
            assert_eq!(unsaved, 0);
            assert!(!boundary_word_names(unsaved, position));
            // Saved for another position: stale, refused.
            for other in [0usize, position - 1, position + 1, 2 * position] {
                let stale = boundary_word(Some(other), position);
                assert_eq!(stale, 0, "saved {other}, captured {position}");
                assert!(!boundary_word_names(stale, position));
            }
            // A word carrying another position never names this one.
            assert!(!boundary_word_names(position as u64, position));
            assert!(!boundary_word_names(position as u64 + 2, position));
        }
    }

    #[test]
    fn append_det_is_exact_gfx1151_only() {
        // The machine gate is `mtp_append_det_enabled`, i.e. `ArchCaps::is_gfx1151`.
        use rdna_compute::arch_caps::ArchCaps;
        use rdna_compute::feature_flags::FeatureFlags;
        for arch in [
            "gfx1151", "gfx1150", "gfx1152", "gfx1100", "gfx1201", "gfx942",
        ] {
            let caps = ArchCaps::new(arch, std::sync::Arc::new(FeatureFlags::for_test(arch)));
            assert_eq!(caps.is_gfx1151(), arch == "gfx1151", "{arch}");
        }
    }

    #[test]
    fn only_prompt_fill_takes_the_det_route() {
        for enabled in [false, true] {
            // The decode takeover never takes DET, whatever the machine gate.
            assert!(!append_rows_det(MtpFillContext::DecodeFill, enabled));
        }
        assert!(append_rows_det(MtpFillContext::PromptFill, true));
        // Without the gate prompt fill keeps the incumbent route.
        assert!(!append_rows_det(MtpFillContext::PromptFill, false));
    }

    #[test]
    fn lone_prompt_row_takes_rows_only_under_det() {
        // Default: a lone row stays the per-row `append_token`.
        assert!(!prompt_fill_uses_rows(false, 1));
        assert!(!prompt_fill_uses_rows(false, 0));
        assert!(prompt_fill_uses_rows(false, 2));
        assert!(prompt_fill_uses_rows(false, 1024));
        // DET: one row is the same kernels; an empty pass is still no pass.
        assert!(prompt_fill_uses_rows(true, 1));
        assert!(prompt_fill_uses_rows(true, 2));
        assert!(!prompt_fill_uses_rows(true, 0));
        assert_eq!(append_rows_min(false), 2);
        assert_eq!(append_rows_min(true), 1);
    }

    #[test]
    fn head_d2_decision_table() {
        use HeadD2Decision::{Armed, Off};
        // The head follows the trunk's D2 verdict (non-EP only) for a host-placed head.
        assert_eq!(head_d2_decision(true, false, false), Armed);
        assert_eq!(
            head_d2_decision(false, false, false),
            Off(HeadD2Off::TrunkD2Off)
        );
        assert_eq!(head_d2_decision(true, true, false), Off(HeadD2Off::Ep));
        assert_eq!(head_d2_decision(false, true, false), Off(HeadD2Off::Ep));
        // A VRAM-resident head (HIPFIRE_QWEN4_MTP_HEAD_RESIDENT) never
        // splits: there is no host copy for the CPU arm.
        assert_eq!(
            head_d2_decision(true, false, true),
            Off(HeadD2Off::Resident)
        );
        assert_eq!(
            head_d2_decision(false, false, true),
            Off(HeadD2Off::TrunkD2Off)
        );
        assert_eq!(head_d2_decision(true, true, true), Off(HeadD2Off::Ep));
        for off in [HeadD2Off::TrunkD2Off, HeadD2Off::Ep, HeadD2Off::Resident] {
            assert!(!off.reason().is_empty());
        }
    }

    /// Arming adds exactly the executor's one device allocation (the rows=1
    /// masked-index table, 4 B per routed slot); unarmed is unchanged and the
    /// inventory keeps summing to the byte query.
    #[test]
    fn armed_head_adds_exactly_the_masked_index_allocation() {
        let config = compact_test_config();
        let extra = 4 * config.num_experts_per_tok;
        for context in [
            Qwen4ContextCommit::legacy(4096),
            Qwen4ContextCommit::new(Qwen4KvBackend::Vmm, 262_144, 1536, 2 << 20),
        ] {
            let sum = |v: &[u64]| v.iter().sum::<u64>() as usize;
            let (off, off_scratch) =
                Qwen4MtpGpu::allocation_sizes(&config, &context, DType::BF16, false).unwrap();
            let (on, on_scratch) =
                Qwen4MtpGpu::allocation_sizes(&config, &context, DType::BF16, true).unwrap();
            assert_eq!(on.len(), off.len() + 1);
            assert_eq!(sum(&on), sum(&off) + extra);
            assert_eq!(on_scratch, off_scratch);
            let (off_bytes, off_s) =
                Qwen4MtpGpu::device_bytes(&config, &context, DType::BF16, false).unwrap();
            let (on_bytes, on_s) =
                Qwen4MtpGpu::device_bytes(&config, &context, DType::BF16, true).unwrap();
            assert_eq!(on_bytes, off_bytes + extra);
            assert_eq!(on_s, off_s);
            assert_eq!(sum(&on), on_bytes);
            assert_eq!(sum(&off), off_bytes);
        }
        assert_eq!(head_d2_device_bytes(&config, false), Some(0));
    }

    #[test]
    fn det_dense_shape_limits_cover_the_append_projections() {
        // fc_embedding / fc_hidden, HC down (320 x 10240), HC up (10240 x 320)
        // and the Q8_0 projections' K = 2560, at one row and at a full pass.
        for (m, k) in [(2560, 2560), (320, 10240), (10240, 320)] {
            for n in [1, 2, 4096] {
                assert!(det_dense_shape_ok(m, k, n), "{m}x{k} n={n}");
            }
        }
        assert!(!det_dense_shape_ok(2560, 2560, 0));
        assert!(!det_dense_shape_ok(2568, 2560, 1));
        assert!(!det_dense_shape_ok(2560, 2592, 1));
        assert!(!det_dense_shape_ok(0, 2560, 1));
    }

    /// The MTP route predicates read the geometry, not the profile name: Flash-Next's
    /// 2560-wide head keeps the staged batched Append route and the quantized draft ranking
    /// copy; the Qwen4-35B-A3B head (hidden 2048, E256/top-8) takes the decode-copy Append
    /// route only where its Q8G256 decode copies are built (else the per-row route) and
    /// ranks its own head.
    #[test]
    fn mtp_route_predicates_key_on_geometry_not_the_profile_name() {
        const CONFIG_35B: &str = include_str!("../tests/fixtures/qwen4_35b_a3b_config.json");
        let flash = crate::config::compact_test_config();
        assert!(flash.profile.is_flash_next());
        let moe = Qwen4Config::from_nested_json(CONFIG_35B).expect("35B config");
        assert!(moe.profile.is_moe_35b() && moe.mtp.is_some());
        let append = |config: &Qwen4Config| AppendWidths::new(config).expect("widths").hidden;
        assert_eq!(append(&flash), MTP_APPEND_HIDDEN);
        assert_eq!(flash.hc_count, MTP_APPEND_BRANCHES);
        assert_ne!(append(&moe), MTP_APPEND_HIDDEN);
        let (flash_policy, flash_layout) = draft_head_config(&flash);
        assert_eq!(
            flash_policy,
            DraftHeadPolicy {
                copy: Some(DType::MQ2G256V2),
                rescore: true
            }
        );
        assert_eq!(flash_layout.hidden, DRAFT_RANK_COPY_HIDDEN);
        let (moe_policy, moe_layout) = draft_head_config(&moe);
        assert_eq!(
            moe_policy,
            DraftHeadPolicy {
                copy: Some(DType::MQ2G256V2),
                rescore: true
            }
        );
        assert_eq!(moe_layout.hidden, moe.hidden_size);
        // The head's admission follows the profile's contract: Flash-Next keeps the
        // pinned `validate`, the 35B the structural shape check.
        assert!(admit_mtp_config(&flash).is_ok());
        assert!(admit_mtp_config(&moe).is_ok());
    }

    /// The decode-copy Append route serves prompt fills only and sizes its scratch to one
    /// launcher call (64 rows, about 12.5 MiB for the 35B head), well inside the 1024-row
    /// scratch the native-MTP census charges for a batched-fill load; the staged route keeps
    /// its 1024 rows and its decode fills.
    #[test]
    fn decode_copy_append_route_is_prompt_fill_only_on_a_one_call_scratch() {
        const CONFIG_35B: &str = include_str!("../tests/fixtures/qwen4_35b_a3b_config.json");
        let moe = Qwen4Config::from_nested_json(CONFIG_35B).expect("35B config");
        assert_eq!(AppendRoute::Staged2560.fill_rows(), MTP_FILL_ROWS);
        assert!(AppendRoute::Staged2560.decode_fill());
        assert_eq!(
            AppendRoute::DecodeCopiesQ8g.fill_rows(),
            rdna_compute::prefill_invariant::WIDE_VERIFY_MAX_ROWS
        );
        assert!(!AppendRoute::DecodeCopiesQ8g.decode_fill());
        for halo in [false, true] {
            let det = AppendRoute::DecodeCopiesQ8g.prompt_det(halo);
            assert!(!det);
            assert!(!prompt_fill_uses_rows(det, 1));
            assert!(prompt_fill_uses_rows(det, 2));
            assert_eq!(AppendRoute::Staged2560.prompt_det(halo), halo);
        }
        let chunk = 4096;
        let q8g = MtpAppendScratch::device_bytes(&moe, MTP_FILL_ROWS_Q8G, chunk).unwrap();
        let charged = MtpAppendScratch::device_bytes(&moe, MTP_FILL_ROWS, chunk).unwrap();
        assert!(q8g <= 13 << 20, "{q8g}");
        assert!(q8g < charged);
    }

    fn try_gpu() -> Option<Gpu> {
        Gpu::init().ok().or_else(|| {
            eprintln!("skip: Qwen4 MTP arena tests require a GPU");
            None
        })
    }

    fn new_compact_mtp_state(gpu: &mut Gpu) -> MtpGpuState {
        let config = compact_test_config();
        MtpGpuState::new(gpu, &config, 8).expect("compact Qwen4 MTP state")
    }

    fn invalid_contains<T>(result: Result<T, MtpGpuError>, needle: &str) -> bool {
        matches!(result, Err(MtpGpuError::Invalid(message)) if message.contains(needle))
    }

    #[test]
    fn mtp_snapshot_arena_enforces_ticket_lifecycle_before_copy() {
        let Some(mut gpu) = try_gpu() else {
            return;
        };
        let mut state = new_compact_mtp_state(&mut gpu);
        state.position = 2;

        let ticket = state.snapshot(&mut gpu).expect("first snapshot");
        assert!(invalid_contains(state.snapshot(&mut gpu), "already active"));

        let mut stale_model = ticket;
        stale_model.model_id = stale_model.model_id.wrapping_add(1);
        assert!(invalid_contains(
            state.restore(&mut gpu, stale_model),
            "does not belong"
        ));
        assert_eq!(state.position, 2);
        state.snapshot_arena.invalidate();

        let ticket = state.snapshot(&mut gpu).expect("request snapshot");
        state.request_epoch = state.request_epoch.wrapping_add(1);
        assert!(invalid_contains(
            state.restore(&mut gpu, ticket),
            "does not belong"
        ));
        state.snapshot_arena.invalidate();

        let ticket = state.snapshot(&mut gpu).expect("generation snapshot");
        state.generation = state.generation.wrapping_add(1);
        assert!(invalid_contains(
            state.restore(&mut gpu, ticket),
            "does not belong"
        ));
        state.snapshot_arena.invalidate();

        let ticket = state.snapshot(&mut gpu).expect("arena generation snapshot");
        state.snapshot_arena.generation = state.snapshot_arena.generation.wrapping_add(1);
        assert!(invalid_contains(
            state.restore(&mut gpu, ticket),
            "does not belong"
        ));
        state.snapshot_arena.invalidate();

        let ticket = state.snapshot(&mut gpu).expect("shape snapshot");
        let mut stale_shape = ticket;
        stale_shape.dimensions.shape_hash ^= 1;
        assert!(invalid_contains(
            state.restore(&mut gpu, stale_shape),
            "does not belong"
        ));
        assert_eq!(state.position, 2);
        state.snapshot_arena.invalidate();

        let ticket = state.snapshot(&mut gpu).expect("restore-consume snapshot");
        state.restore(&mut gpu, ticket).expect("restore");
        assert!(invalid_contains(
            state.restore(&mut gpu, ticket),
            "inactive or consumed"
        ));

        let ticket = state.snapshot(&mut gpu).expect("commit snapshot");
        state.commit(ticket).expect("commit");
        assert!(invalid_contains(
            state.commit(ticket),
            "inactive or consumed"
        ));

        let ticket = state.snapshot(&mut gpu).expect("reset snapshot");
        state.reset(&mut gpu).expect("reset");
        assert!(invalid_contains(
            state.restore(&mut gpu, ticket),
            "inactive or consumed"
        ));
        if let Some(error) = state.free_gpu(&mut gpu) {
            panic!("free MTP state: {error:?}");
        }
    }

    #[test]
    fn dual_owner_rollback_restores_after_injected_replay_error() {
        let Some(mut gpu) = try_gpu() else {
            return;
        };
        let config = compact_test_config();
        let mut target = Qwen4State::new(&mut gpu, &config, 8, crate::state::Qwen4StateFormat::F32)
            .expect("compact target state");
        let mut mtp = MtpGpuState::new(&mut gpu, &config, 8).expect("compact MTP state");
        let target_recurrent_size = target.gdn[0].recurrent.byte_size();
        let mut target_bytes = vec![0u8; target_recurrent_size];
        target_bytes[..4].copy_from_slice(&1.25f32.to_ne_bytes());
        gpu.hip
            .memcpy_htod(&target.gdn[0].recurrent.buf, &target_bytes)
            .expect("upload target state");
        let selected_size = mtp.selected_indices.byte_size();
        let mut selected_bytes = vec![0u8; selected_size];
        selected_bytes[..4].copy_from_slice(&3i32.to_ne_bytes());
        selected_bytes[4..8].copy_from_slice(&5i32.to_ne_bytes());
        gpu.hip
            .memcpy_htod(&mtp.selected_indices.buf, &selected_bytes)
            .expect("upload MTP selection");
        gpu.hip
            .memcpy_htod(&mtp.selected_len_out.buf, &2i32.to_ne_bytes())
            .expect("upload MTP selection length");
        target.position = 1;
        mtp.position = 1;
        mtp.selected_len = 2;
        mtp.step_index = 1;

        let target_ticket = target.snapshot(&mut gpu).expect("target snapshot");
        let mtp_ticket = mtp.snapshot(&mut gpu).expect("MTP snapshot");

        gpu.hip
            .memset(
                &target.gdn[0].recurrent.buf,
                0,
                target.gdn[0].recurrent.buf.size(),
            )
            .expect("mutate target state");
        gpu.hip
            .memset(
                &mtp.selected_indices.buf,
                0,
                mtp.selected_indices.buf.size(),
            )
            .expect("mutate MTP selection");
        gpu.hip
            .memset(
                &mtp.selected_len_out.buf,
                0,
                mtp.selected_len_out.buf.size(),
            )
            .expect("mutate MTP selection length");
        target.position = 6;
        mtp.position = 6;
        mtp.selected_len = 0;
        mtp.step_index = 0;

        let replay: Result<(), &str> = Err("injected replay error");
        if let Err(error) = replay {
            target.restore(&mut gpu, target_ticket).expect(error);
            mtp.restore(&mut gpu, mtp_ticket).expect(error);
        }
        assert!(replay.is_err());
        assert_eq!(target.position, 1);
        assert_eq!(mtp.position, 1);
        assert_eq!(mtp.selected_len, 2);
        assert_eq!(mtp.step_index, 1);

        let mut restored_target = [0u8; 4];
        gpu.hip
            .memcpy_dtoh(&mut restored_target, &target.gdn[0].recurrent.buf)
            .expect("download target state");
        assert_eq!(restored_target, 1.25f32.to_ne_bytes());
        let mut restored_selection = [0u8; 8];
        gpu.hip
            .memcpy_dtoh(&mut restored_selection, &mtp.selected_indices.buf)
            .expect("download MTP selection");
        assert_eq!(&restored_selection[..4], &3i32.to_ne_bytes());
        assert_eq!(&restored_selection[4..8], &5i32.to_ne_bytes());
        let mut restored_len = [0u8; 4];
        gpu.hip
            .memcpy_dtoh(&mut restored_len, &mtp.selected_len_out.buf)
            .expect("download MTP selection length");
        assert_eq!(restored_len, 2i32.to_ne_bytes());
        target.free_gpu(&mut gpu).expect("free target state");
        if let Some(error) = mtp.free_gpu(&mut gpu) {
            panic!("free MTP state: {error:?}");
        }
    }

    /// Non-owning F32/BF16 descriptor of `elements` for host-side bound
    /// checks; never dereferenced.
    fn descriptor(elements: usize, dtype: DType) -> GpuTensor {
        GpuTensor {
            buf: unsafe {
                hip_bridge::DeviceBuffer::from_raw(
                    std::ptr::null_mut::<std::ffi::c_void>(),
                    elements * dtype.size(),
                )
            },
            shape: vec![elements],
            dtype,
        }
    }

    /// One-token scratch census at canonical geometry (H 2560, W 10240,
    /// rank 320): `hc_up` is one W-wide F32 row, the 36-tensor total is
    /// 659,824 bytes, and the shrink saves (W×320 − W)×4 = 13,066,240 bytes
    /// (12.4609375 MiB) from the former 13,726,064-byte (13.0902 MiB) set.
    #[test]
    fn mtp_scratch_hc_up_is_one_row_census() {
        let config = compact_test_config();
        let shapes = MtpGpuScratch::shapes(&config).expect("canonical scratch shapes");
        let wide = config.hc_count * config.hidden_size;
        assert_eq!(shapes[11], (wide, DType::F32), "hc_up is rows x W F32");
        let bytes = MtpGpuScratch::device_bytes(&config).expect("scratch bytes");
        assert_eq!(bytes, 659_824);
        let former = 13_726_064usize;
        assert_eq!(former - bytes, 13_066_240);
        assert_eq!((former - bytes) as f64 / (1u64 << 20) as f64, 12.4609375);
    }

    fn flash_next_mtp_plan_bytes(config: &Qwen4Config) -> usize {
        // The pre-profile-derived plan, written out from the MoE scalars: 36
        // tensors, F32 unless noted.
        let h = config.hidden_size;
        let w = config.hc_count * h;
        let q = config.num_attention_heads * config.head_dim;
        let kv = config.num_key_value_heads * config.head_dim;
        let index = (config.indexer_n_heads + config.indexer_kv_heads) * config.indexer_head_dim;
        let hc_up = hc_up_elements(1, w, config.hc_lowrank).unwrap();
        let rotation = w.max(h).max(config.hc_lowrank).max(q);
        let routed = config.num_experts_per_tok * config.moe_intermediate_size;
        let bf16 = h.max(config.hc_lowrank).max(q).max(kv);
        let raw = 4 + config.qsa_selected_capacity() * 4;
        let f32_elements = h
            + h
            + h
            + w
            + h
            + w
            + w
            + w
            + w
            + config.hc_lowrank
            + hc_up
            + h
            + config.hc_count
            + rotation
            + index
            + 2 * q
            + kv
            + kv
            + q
            + config.num_experts
            + h
            + 2 * config.moe_intermediate_size
            + 3 * config.moe_intermediate_size
            + h
            + 3 * routed
            + 2 * config.num_experts_per_tok
            + config.num_experts_per_tok * h
            + h.div_ceil(4)
            + config.shared_expert_intermediate_size;
        f32_elements * 4 + raw + bf16 * 2
    }

    #[test]
    fn flash_next_mtp_scratch_bytes_are_unchanged() {
        let config = compact_test_config();
        assert_eq!(
            MtpGpuScratch::device_bytes(&config).unwrap(),
            flash_next_mtp_plan_bytes(&config)
        );
    }

    /// A trunk-shard rank that KEEPS the head (lab): the replicated head is sized under the
    /// GLOBAL geometry (24 q heads, shared expert 640) although the rank's own config is the
    /// local one (12 q heads, 384 / 256). Every sizing entry the loader, census, lanes and
    /// `native_mtp_device_bytes` reach is byte-identical to the unsharded config's, and a config
    /// that lost its geometry view would size different (smaller) q/shared buffers.
    #[test]
    fn head_sizing_under_a_trunk_shard_rank_is_the_global_geometry() {
        let global = compact_test_config();
        let context = Qwen4ContextCommit::legacy(4096);
        let global_q = global.num_attention_heads * global.head_dim;
        let global_shapes = MtpGpuScratch::shapes(&global).unwrap();
        // pin the two shard-dependent tensors of the scratch plan: q-and-gate rows, shared
        assert_eq!(global_shapes[17], (2 * global_q, DType::F32));
        assert_eq!(
            global_shapes[35],
            (global.shared_expert_intermediate_size, DType::F32)
        );
        assert_eq!(global.shared_expert_intermediate_size, 640);
        for rank in 0..2 {
            let local = global.trunk_shard_local(rank, 2).unwrap();
            assert_eq!(local.num_attention_heads * 2, global.num_attention_heads);
            assert_eq!(MtpGpuScratch::shapes(&local).unwrap(), global_shapes);
            assert_eq!(
                MtpGpuScratch::allocation_sizes(&local),
                MtpGpuScratch::allocation_sizes(&global)
            );
            assert_eq!(
                MtpGpuScratch::device_bytes(&local).unwrap(),
                flash_next_mtp_plan_bytes(&global)
            );
            assert_eq!(
                MtpRowsScratch::device_bytes(&local),
                MtpRowsScratch::device_bytes(&global)
            );
            assert_eq!(
                MtpRowsScratch::allocation_sizes(&local),
                MtpRowsScratch::allocation_sizes(&global)
            );
            for head in [DType::BF16, DType::MQ6G256V2] {
                for head_d2 in [false, true] {
                    assert_eq!(
                        Qwen4MtpGpu::device_bytes(&local, &context, head, head_d2),
                        Qwen4MtpGpu::device_bytes(&global, &context, head, head_d2)
                    );
                    assert_eq!(
                        Qwen4MtpGpu::allocation_sizes(&local, &context, head, head_d2),
                        Qwen4MtpGpu::allocation_sizes(&global, &context, head, head_d2)
                    );
                }
                assert_eq!(
                    crate::mtp_spec::native_mtp_device_bytes(
                        &local, true, &context, 1536, 3, head, None, false
                    ),
                    crate::mtp_spec::native_mtp_device_bytes(
                        &global, true, &context, 1536, 3, head, None, false
                    )
                );
            }
            // without the view the rank-local geometry WOULD have been sized: smaller buffers
            let mut naive = local.clone();
            naive.mtp_head = None;
            assert_ne!(
                MtpGpuScratch::allocation_sizes(&naive),
                MtpGpuScratch::allocation_sizes(&global)
            );
            assert_eq!(MtpGpuScratch::shapes(&naive).unwrap()[17].0, global_q);
            assert_eq!(
                MtpGpuScratch::shapes(&naive).unwrap()[35].0,
                [384, 256][rank]
            );
        }
        // an AR-only shard has no head to size: the view is the plain config (identity)
        let ar_only = global
            .clone()
            .into_ar_only()
            .unwrap()
            .trunk_shard_local(1, 2)
            .unwrap();
        assert!(std::ptr::eq(ar_only.mtp_geometry(), &ar_only));
    }

    /// The hidden stream the head reads after the sharded trunk is the FULL replicated HC
    /// stream: the trunk-output taps (wide hidden capture, spec hidden rows, MTP wide hidden
    /// carry, lane pending hidden) size from `hc_count * hidden`, which the shard never cuts.
    #[test]
    fn trunk_output_taps_are_full_width_under_the_shard() {
        let global = compact_test_config();
        let dims = crate::gpu_forward::program_dims(&global);
        for rank in 0..2 {
            let local = global.trunk_shard_local(rank, 2).unwrap();
            let local_dims = crate::gpu_forward::program_dims(&local);
            assert_eq!(local_dims.wide(), dims.wide());
            assert_eq!(local_dims.wide(), global.hc_count * global.hidden_size);
            assert_eq!(local.hc_count * local.hidden_size, dims.wide());
            assert_eq!(local_dims.hidden, dims.hidden);
            assert_eq!(local_dims.hc_lowrank, dims.hc_lowrank);
            assert_eq!(
                crate::gpu_forward::router_columns(local_dims),
                crate::gpu_forward::router_columns(dims)
            );
            // what does shrink is the mixer / shared width, never the stream
            assert_eq!(local_dims.q_width() * 2, dims.q_width());
            assert_eq!(local_dims.gdn_value() * 2, dims.gdn_value());
            let head = crate::gpu_forward::program_dims(local.mtp_geometry());
            assert_eq!(head.wide(), local_dims.wide());
            assert_eq!(head.q_width(), dims.q_width());
        }
    }

    /// The head runs replicated on every rank: its HC writes are local, never the trunk shard's
    /// fused all-reduce (the trunk route's writers are built only for trunk layers, in
    /// `gpu_forward.rs` / `gpu_forward_lanes.rs`). Source guard: every HC write op the head
    /// builds names `ar: None`, and the head code never reads the trunk route.
    #[test]
    fn head_hc_writes_carry_no_all_reduce() {
        let ctor = ["HyperWrite", "Op {"].concat();
        let route = ["trunk", "_route"].concat();
        let mut seen = 0;
        for (name, source) in [
            ("mtp_gpu.rs", include_str!("mtp_gpu.rs")),
            ("mtp_gpu/rows.rs", include_str!("mtp_gpu/rows.rs")),
            ("mtp_gpu/lab.rs", include_str!("mtp_gpu/lab.rs")),
        ] {
            let production = source.split("mod tests {").next().unwrap();
            for (at, _) in production.match_indices(&ctor) {
                seen += 1;
                let next = production[at..].lines().nth(1).unwrap_or("").trim();
                assert_eq!(
                    next, "ar: None,",
                    "{name}: a head HC write must not all-reduce"
                );
            }
            assert!(
                !production.contains(&route),
                "{name}: the head never reads the trunk route"
            );
        }
        assert!(seen >= 1, "the head builds its HC writes in `hc_write`");
    }

    fn tiny_dense() -> Qwen4Config {
        crate::config::synthetic_test_config(
            crate::config::Qwen4FfnConfig::Dense {
                intermediate_size: 8,
            },
            16,
            4,
            true,
            true,
        )
    }

    #[test]
    fn dense_mtp_scratch_is_profile_derived_and_never_empty() {
        let config = tiny_dense();
        let shapes = MtpGpuScratch::shapes(&config).unwrap();
        assert!(shapes.iter().all(|&(elements, _)| elements >= 1));
        // Two HC branches, not the Flash-Next four.
        let wide = config.hc_count * config.hidden_size;
        assert_eq!(wide, 32);
        assert_eq!(shapes[7], (wide, DType::F32), "wide streams");
        assert_eq!(shapes[8], (wide, DType::F32), "backbone hidden");
        // Dense gate/up rows reuse the batch scratch at the intermediate width.
        assert_eq!(shapes[29], (8, DType::F32));
        assert_eq!(shapes[30], (8, DType::F32));
        // MoE-only buffers are the one-element floor.
        for index in [22, 24, 25, 26, 27, 31, 32, 33, 35] {
            assert_eq!(shapes[index].0, 1, "tensor {index}");
        }
        // The FWHT basis scratch covers the dense intermediate width.
        assert!(shapes[15].0 >= 8);
        assert!(MtpGpuScratch::device_bytes(&config).is_ok());
    }

    #[test]
    fn mtp_refuses_a_rope_base_the_qsa_kernels_do_not_implement() {
        let mut config = tiny_dense();
        let message = admit_mtp_config(&config).unwrap_err().to_string();
        assert!(
            message.contains("10000 ")
                && message.contains(&QWEN4_QSA_KERNEL_ROPE_THETA.to_string()),
            "{message}"
        );
        config.mtp.as_mut().unwrap().rope_theta = QWEN4_QSA_KERNEL_ROPE_THETA;
        admit_mtp_config(&config).expect("kernel base admitted");
        config.mtp = None;
        assert!(admit_mtp_config(&config)
            .unwrap_err()
            .to_string()
            .contains("no native MTP head"));
        admit_mtp_config(&compact_test_config()).expect("Flash-Next head admitted");
    }

    #[test]
    fn developer_profiles_rank_their_own_head() {
        let (policy, _) = draft_head_config(&tiny_dense());
        assert_eq!((policy.copy, policy.rescore), (None, false));
    }

    /// Every subview the shared HC read takes from `up` must fit the
    /// scratch: a second row (either the F32 projection or the BF16 packing
    /// view), a rank wider than the row, or a non-F32 buffer is refused.
    #[test]
    fn hc_up_subview_larger_than_scratch_is_rejected() {
        let config = compact_test_config();
        let wide = config.hc_count * config.hidden_size;
        let rank = config.hc_lowrank;
        let up = descriptor(
            hc_up_elements(MTP_HC_ROWS, wide, rank).expect("one-row extent"),
            DType::F32,
        );
        require_hc_up(&up, MTP_HC_ROWS, wide, rank).expect("one-row read fits");
        assert!(invalid_contains(
            require_hc_up(&up, 2, wide, rank),
            "2 HC rows use"
        ));
        // BF16 packing view (`rows × rank` of the F32 tensor) wider than a row.
        assert!(invalid_contains(
            require_hc_up(&up, 1, wide, wide + 1),
            "1 HC rows use"
        ));
        let short = descriptor(wide - 1, DType::F32);
        assert!(invalid_contains(
            require_hc_up(&short, 1, wide, rank),
            "HC rows use"
        ));
        let bf16 = descriptor(2 * wide, DType::BF16);
        assert!(invalid_contains(
            require_hc_up(&bf16, 1, wide, rank),
            "HC rows use"
        ));
        // The prior W×rank allocation is far above every one-row subview.
        assert!(hc_up_elements(MTP_HC_ROWS, wide, rank).unwrap() < wide * rank);
    }

    /// Readback census of the allocated one-token scratch on the device.
    #[test]
    fn mtp_scratch_allocation_matches_census() {
        let Some(mut gpu) = try_gpu() else {
            return;
        };
        let config = compact_test_config();
        let scratch = MtpGpuScratch::new(&mut gpu, &config).expect("canonical MTP scratch");
        let wide = config.hc_count * config.hidden_size;
        assert_eq!(scratch.hc_up.numel(), wide);
        assert_eq!(scratch.hc_up.buf.size(), wide * 4);
        let shapes = MtpGpuScratch::shapes(&config).expect("shapes");
        let tensors = [
            &scratch.token_ids,
            &scratch.embedding_rot,
            &scratch.token_embedding,
            &scratch.embedding_norm,
            &scratch.hidden_norm,
            &scratch.projected_embedding,
            &scratch.projected_hidden,
            &scratch.wide,
            &scratch.backbone_hidden,
            &scratch.hc_normalized,
            &scratch.hc_low,
            &scratch.hc_up,
            &scratch.hc_mixed,
            &scratch.hc_gates,
            &scratch.hc_bf16,
            &scratch.rotation,
            &scratch.index,
            &scratch.q_and_gate,
            &scratch.qsa_k,
            &scratch.qsa_v,
            &scratch.qsa_output,
            &scratch.qsa_selected,
            &scratch.router_logits,
            &scratch.moe_x_rot,
            &scratch.moe_gate_up,
            &scratch.moe_gate,
            &scratch.moe_up,
            &scratch.moe_hidden,
            &scratch.ffn_output,
            &scratch.moe_gate_batch,
            &scratch.moe_up_batch,
            &scratch.moe_rot_batch,
            &scratch.moe_topk_indices,
            &scratch.moe_topk_weights,
            &scratch.moe_down_expanded,
            &scratch.moe_scalar,
        ];
        let mut allocated = 0usize;
        for (tensor, (elements, dtype)) in tensors.iter().zip(shapes) {
            assert_eq!((tensor.numel(), tensor.dtype), (elements, dtype));
            assert!(tensor.buf.size() >= tensor.byte_size());
            allocated += tensor.byte_size();
        }
        assert_eq!(allocated, MtpGpuScratch::device_bytes(&config).unwrap());
        assert_eq!(allocated, 659_824);
        if let Some(error) = scratch.free_gpu(&mut gpu) {
            panic!("free MTP scratch: {error:?}");
        }
    }

    fn read_bytes(gpu: &mut Gpu, tensor: &GpuTensor, offset: usize, len: usize) -> Vec<u8> {
        let view = tensor.sub_offset(offset / tensor.dtype.size(), len / tensor.dtype.size());
        let mut bytes = vec![0u8; len];
        gpu.hip
            .memcpy_dtoh(&mut bytes, &view.buf)
            .expect("download");
        bytes
    }

    /// Legacy: full allocation, ensure is only the admitted-capacity bound.
    #[test]
    fn legacy_mtp_state_ensure_is_a_bounds_check() {
        let Some(mut gpu) = try_gpu() else {
            return;
        };
        let config = compact_test_config();
        let max_seq = 4096;
        let mut state =
            MtpGpuState::new_with_backend(&mut gpu, &config, max_seq, Qwen4KvBackend::Legacy)
                .expect("legacy MTP state");
        let full = config
            .qsa_context_arena_bytes(max_seq, QsaKvFormat::F32)
            .unwrap();
        assert_eq!(state.mapped_tokens(), max_seq);
        assert_eq!(state.mapped_context_bytes(&gpu).unwrap(), full);
        state
            .ensure_mapped_capacity(&mut gpu, max_seq)
            .expect("within capacity");
        assert!(invalid_contains(
            state.ensure_mapped_capacity(&mut gpu, max_seq + 1),
            "admitted capacity"
        ));
        assert_eq!(state.mapped_context_bytes(&gpu).unwrap(), full);
        if let Some(error) = state.free_gpu(&mut gpu) {
            panic!("free MTP state: {error:?}");
        }
    }

    /// VMM: nothing mapped at construction; each arena grows by its own
    /// stride (pooled by ceil(tokens / compress)) through the shared chunk
    /// plan, earlier rows survive growth, fresh pages read zero, and a
    /// request past the admitted capacity maps nothing.
    #[test]
    fn vmm_mtp_state_maps_on_demand() {
        let Some(mut gpu) = try_gpu() else {
            return;
        };
        if !crate::kv_backend::qwen4_vmm_supported(&gpu) {
            eprintln!("skip: Qwen4 VMM unsupported on {}", gpu.arch);
            return;
        }
        let config = compact_test_config();
        let max_seq = 16384;
        let mut state =
            MtpGpuState::new_with_backend(&mut gpu, &config, max_seq, Qwen4KvBackend::Vmm)
                .expect("VMM MTP state");
        assert_eq!(state.backend(), Qwen4KvBackend::Vmm);
        assert_eq!(state.mapped_tokens(), 0);
        assert_eq!(state.mapped_context_bytes(&gpu).unwrap(), 0);
        // Reset of an unmapped state touches no context page.
        state.reset(&mut gpu).expect("reset unmapped state");

        state
            .ensure_mapped_capacity(&mut gpu, 1)
            .expect("first token");
        let arenas = |state: &MtpGpuState| {
            [
                (&state.full_keys, state.full_capacity, 1usize),
                (&state.full_values, state.full_capacity, 1),
                (&state.raw_index_keys, state.raw_capacity, 1),
                (&state.pooled_keys, state.pooled_capacity, state.compress),
            ]
            .map(|(tensor, capacity, per_row)| {
                let plan = KvChunkPlan::new(
                    tensor.byte_size() / capacity,
                    capacity,
                    DEFAULT_KV_CHUNK_TOKENS,
                    gpu.vmm_granularity(tensor).expect("VMM granularity"),
                    DEFAULT_VMM_PHYSICAL_CHUNK_BYTES,
                )
                .expect("chunk plan");
                (plan, per_row, gpu.vmm_mapped_bytes(tensor).expect("mapped"))
            })
        };
        let first = arenas(&state);
        let mut sum = 0;
        let mut coverage = usize::MAX;
        for (plan, per_row, mapped) in first {
            let rows = 1usize.div_ceil(per_row);
            assert_eq!(mapped, plan.mapped_bytes_for_tokens(rows).unwrap());
            sum += mapped;
            coverage = coverage.min(plan.token_capacity(mapped) * per_row);
        }
        assert_eq!(state.mapped_tokens(), coverage.min(max_seq));
        assert_eq!(state.mapped_context_bytes(&gpu).unwrap(), sum);
        let full = config
            .qsa_context_arena_bytes(max_seq, QsaKvFormat::F32)
            .unwrap();
        assert!(
            sum < full,
            "first map {sum} must stay below the full {full}"
        );

        // A growth boundary: pattern the full-key rows below it, grow past it.
        let boundary = state.mapped_tokens();
        assert!(boundary < max_seq);
        let row = state.full_keys.byte_size() / state.full_capacity;
        let pattern: Vec<u8> = (0..boundary * row).map(|i| (i % 251) as u8 + 1).collect();
        gpu.hip
            .memcpy_htod(&state.full_keys.buf, &pattern)
            .expect("pattern mapped rows");
        let unchanged = state.mapped_context_bytes(&gpu).unwrap();
        assert!(invalid_contains(
            state.ensure_mapped_capacity(&mut gpu, max_seq + 1),
            "admitted capacity"
        ));
        assert_eq!(state.mapped_context_bytes(&gpu).unwrap(), unchanged);
        state
            .ensure_mapped_capacity(&mut gpu, boundary)
            .expect("no growth");
        assert_eq!(state.mapped_context_bytes(&gpu).unwrap(), unchanged);
        state
            .ensure_mapped_capacity(&mut gpu, boundary + 1)
            .expect("grow");
        assert!(state.mapped_tokens() > boundary);
        assert!(state.mapped_context_bytes(&gpu).unwrap() > unchanged);
        assert_eq!(
            read_bytes(&mut gpu, &state.full_keys, 0, pattern.len()),
            pattern
        );
        let fresh = read_bytes(&mut gpu, &state.full_keys, boundary * row, row);
        assert!(fresh.iter().all(|&byte| byte == 0), "fresh page is zeroed");

        // Reset zeroes the mapped prefix and keeps the mapping.
        let mapped = state.mapped_context_bytes(&gpu).unwrap();
        state.reset(&mut gpu).expect("reset mapped state");
        assert_eq!(state.mapped_context_bytes(&gpu).unwrap(), mapped);
        let cleared = read_bytes(&mut gpu, &state.full_keys, 0, pattern.len());
        assert!(cleared.iter().all(|&byte| byte == 0));

        state
            .ensure_mapped_capacity(&mut gpu, max_seq)
            .expect("full map");
        assert_eq!(state.mapped_tokens(), max_seq);
        let mapped_full = state.mapped_context_bytes(&gpu).unwrap();
        assert!(mapped_full >= full);
        if let Some(error) = state.free_gpu(&mut gpu) {
            panic!("free MTP state: {error:?}");
        }
        assert_eq!(gpu.vmm_allocation_count(), 0, "VMM owners released");
    }
}

// Keep the grammar import in this module's public dependency closure while the
// full acceptance adapter is assembled in `mtp_spec.rs`.
fn _grammar_marker(_: Option<&mut dyn SpecGrammar>) {}
