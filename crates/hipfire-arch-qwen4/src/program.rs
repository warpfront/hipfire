// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! Qwen4 typed program descriptors and shared MoE binding.
//!
//! The architecture crate binds resident weights, state tensors, and scratch
//! views into these descriptors.  The shared dispatch crate owns operation
//! lowering and execution; this module only supplies family-owned typed data
//! and the source-bound MoE sealer inputs.

use crate::config::{LayerType, Qwen4Config, Qwen4FfnConfig};
use crate::weights::Qwen4BandScope;
use hipfire_dispatch::families::gemv::WeightRef;
use hipfire_dispatch::families::moe::{
    MoeDtypes, MoeEpMode, MoeNormalization, MoeParams, MoePrefillParams, MoePrefillPrelude,
    MoeQ8RouterPolicy, MoeRecipe, MoeRouteCapability, MoeRoutePolicy, MoeSharedDecode,
    MoeSharedDtypes, MoeSharedPrefill, MoeSharedWeights, RoutedExpertWeights,
    NARROW_VERIFY_MAX_ROWS,
};
use hipfire_dispatch::pipeline::gated_mlp::MlpLadder;
use hipfire_dispatch::pipeline::sealed_moe::PrefillRouteMode;
use hipfire_dispatch::pipeline::step_graph::{
    OpDecl, OpId, OpKind, ResourceClass, ResourceDecl, ResourceId, SplitRule, StepGraph,
    StepGraphError,
};
use hipfire_dispatch::pipeline::{
    execute_final_hyper as execute_shared_final_hyper, project_weight, seal_decode, seal_prefill,
    BoundMoeExperts, ExpertBindingCache, ExpertTable, HyperReadOp,
};
use hipfire_dispatch::types::DispatchError;
use hipfire_runtime::multi_gpu::executor::MeshRoute;
use rdna_compute::{DType, Gpu, GpuTensor};

#[inline]
fn hip<T>(result: Result<T, hip_bridge::HipError>) -> Result<T, DispatchError> {
    result.map_err(|error| DispatchError::Hip(error.to_string()))
}

#[inline]
fn view(source: &GpuTensor, offset: usize, len: usize) -> GpuTensor {
    source.sub_offset(offset, len)
}

#[inline]
fn checked_mul(a: usize, b: usize, label: &'static str) -> Result<usize, DispatchError> {
    a.checked_mul(b)
        .ok_or_else(|| DispatchError::Hip(format!("Qwen4 {label} scratch overflows")))
}

/// FFN extents of a program: dense gated MLP or the shared-expert MoE.
#[derive(Clone, Copy, Debug)]
pub enum Qwen4FfnDims {
    Dense {
        intermediate: usize,
    },
    Moe {
        num_experts: usize,
        experts_per_token: usize,
        intermediate: usize,
        shared_intermediate: usize,
    },
}

/// RoPE base theta hard-coded by the QSA RoPE kernels (the `indexed_attention_*`
/// rotations in `kernels/src/tensor_ops.hip` and the NPU-trunk arena twin in
/// `kernels/src/npu_trunk_consumers.hip` use 10,000,000; YaRN scaling is a
/// separate kernel argument).  A profile whose `rope_theta` differs cannot run
/// full-attention layers on them.
pub const QWEN4_QSA_KERNEL_ROPE_THETA: f64 = 10_000_000.0;

/// Dimensions used by all Qwen4 layer-major operations.  The architecture
/// binds these from its validated config; no family-specific config type
/// crosses the dispatch boundary.
#[derive(Clone, Copy, Debug)]
pub struct Qwen4ProgramDims {
    pub hidden: usize,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub indexer_n_heads: usize,
    pub indexer_kv_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub ffn: Qwen4FfnDims,
    /// PLE short-convolution taps; 0 for a profile without PLE (the PLE
    /// operation validates its own extent when it runs).
    pub ple_conv_kernel_dim: usize,
    pub norm_eps: f32,
}

impl Qwen4ProgramDims {
    #[inline]
    pub fn wide(self) -> usize {
        self.hc_count * self.hidden
    }
    #[inline]
    pub fn q_width(self) -> usize {
        self.num_attention_heads * self.head_dim
    }
    #[inline]
    pub fn kv_width(self) -> usize {
        self.num_key_value_heads * self.head_dim
    }
    #[inline]
    pub fn gdn_qk(self) -> usize {
        self.linear_num_key_heads * self.linear_key_head_dim
    }
    #[inline]
    pub fn gdn_value(self) -> usize {
        self.linear_num_value_heads * self.linear_value_head_dim
    }
    #[inline]
    pub fn gdn_qkv(self) -> usize {
        2 * self.gdn_qk() + self.gdn_value()
    }
    #[inline]
    pub fn index_width(self) -> usize {
        (self.indexer_n_heads + self.indexer_kv_heads) * self.indexer_head_dim
    }
}
/// Central scratch geometry plan. Allocation remains family-owned, but every
/// extent used by the family binder comes from this checked plan.
#[derive(Clone, Copy, Debug)]
pub struct Qwen4ScratchLayout {
    pub rows: usize,
    pub hidden: usize,
    pub wide: usize,
    pub hc_low: usize,
    pub q_width: usize,
    pub kv_width: usize,
    pub index_width: usize,
    pub gdn_qkv: usize,
    pub gdn_value: usize,
    pub slots: usize,
    pub grouped_rows: usize,
    pub shared_rows: usize,
    pub routed_rows: usize,
    /// `rows * intermediate` of a dense FFN (zero for MoE).
    pub dense_rows: usize,
    pub expanded_rows: usize,
}

impl Qwen4ScratchLayout {
    pub fn for_rows(dims: Qwen4ProgramDims, rows: usize) -> Result<Self, DispatchError> {
        validate_dims(dims)?;
        if rows == 0 {
            return Err(DispatchError::Hip("Qwen4 scratch rows are zero".into()));
        }
        let wide = checked_mul(dims.hc_count, dims.hidden, "wide")?;
        // MoE extents are zero for a dense FFN; `dense_rows` is zero for MoE.
        let (slots, grouped_rows, shared_rows, routed_rows, dense_rows) = match dims.ffn {
            Qwen4FfnDims::Moe {
                num_experts,
                experts_per_token,
                intermediate,
                shared_intermediate,
            } => {
                let slots = checked_mul(rows, experts_per_token, "MoE slots")?;
                (
                    slots,
                    grouped_m_total_bound(slots, num_experts)?,
                    checked_mul(rows, shared_intermediate, "shared rows")?,
                    checked_mul(slots, intermediate, "routed rows")?,
                    0,
                )
            }
            Qwen4FfnDims::Dense { intermediate } => {
                (0, 0, 0, 0, checked_mul(rows, intermediate, "dense rows")?)
            }
        };
        Ok(Self {
            rows,
            hidden: dims.hidden,
            wide,
            hc_low: checked_mul(rows, dims.hc_lowrank, "HC low")?,
            q_width: checked_mul(dims.num_attention_heads, dims.head_dim, "Q width")?,
            kv_width: checked_mul(dims.num_key_value_heads, dims.head_dim, "KV width")?,
            index_width: dims.index_width(),
            gdn_qkv: dims.gdn_qkv(),
            gdn_value: dims.gdn_value(),
            slots,
            grouped_rows,
            shared_rows,
            routed_rows,
            dense_rows,
            expanded_rows: checked_mul(slots, dims.hidden, "expanded route")?,
        })
    }
}

/// Read-only hyper-connection operands used by HC read/final collapse.
///
/// The final trunk mixer has exactly this shape; it intentionally has no
/// block-inject operand because final HC is a read, not a write.
pub struct Qwen4HyperReadWeights<'a> {
    pub norm: &'a GpuTensor,
    pub input_mix_down: WeightRef<'a>,
    pub input_mix_up: WeightRef<'a>,
}

/// Write-side hyper-connection operands used by layer HC writes.
pub struct Qwen4HyperWriteWeights<'a> {
    pub norm: &'a GpuTensor,
    pub block_inject: WeightRef<'a>,
}

/// Complete per-layer hyper-connection descriptor.
pub struct Qwen4HyperWeights<'a> {
    pub read: Qwen4HyperReadWeights<'a>,
    pub write: Qwen4HyperWriteWeights<'a>,
}

pub struct Qwen4GdnWeights<'a> {
    pub qkv: WeightRef<'a>,
    pub conv: &'a GpuTensor,
    pub in_proj_a: WeightRef<'a>,
    pub in_proj_b: WeightRef<'a>,
    pub a_log: &'a GpuTensor,
    pub dt_bias: &'a GpuTensor,
    pub z: WeightRef<'a>,
    pub norm: &'a GpuTensor,
    pub output: WeightRef<'a>,
}

pub struct Qwen4QsaWeights<'a> {
    pub indexer_qk: WeightRef<'a>,
    pub indexer_q_norm: &'a GpuTensor,
    pub indexer_k_norm: &'a GpuTensor,
    pub q: WeightRef<'a>,
    pub k: WeightRef<'a>,
    pub v: WeightRef<'a>,
    pub q_norm: &'a GpuTensor,
    pub k_norm: &'a GpuTensor,
    pub output: WeightRef<'a>,
}

pub enum Qwen4AttentionWeights<'a> {
    Linear(Qwen4GdnWeights<'a>),
    Full(Qwen4QsaWeights<'a>),
}

pub struct Qwen4LayerDescription<'a> {
    pub attn_hyper: Qwen4HyperWeights<'a>,
    pub mlp_hyper: Qwen4HyperWeights<'a>,
    pub attention: Qwen4AttentionWeights<'a>,
    pub ffn: Qwen4FfnBinding<'a>,
}

/// Dense FFN projections, source-bound once by the family and consumed by
/// `Step::GatedMlp` on the trunk ladder.
#[derive(Clone, Copy)]
pub struct Qwen4DenseBinding<'a> {
    pub gate: WeightRef<'a>,
    pub up: WeightRef<'a>,
    pub down: WeightRef<'a>,
    pub intermediate: usize,
}

/// The FFN binding of one layer.
#[derive(Clone, Copy)]
pub enum Qwen4FfnBinding<'a> {
    Dense(Qwen4DenseBinding<'a>),
    Moe(Qwen4MoeBinding<'a>),
}

/// Widest window the CPU expert splice serves: single-token decode and a
/// speculative verify of at most this many rows. Anything wider keeps the PCIe
/// grouped read of the host-placed experts.
pub const QWEN4_CPU_SPLICE_MAX_ROWS: usize = NARROW_VERIFY_MAX_ROWS;

// The D2 tier split serves exactly the same narrow window as the D1 splice
// (AR decode, every admitted verify/replay width up to the cap), so the one
// speculative cap (`QWEN4_CPU_SPLICE_MAX_ROWS`, `spec_verify_rows_cap`) covers
// both CPU numerical modes.
const _: () = assert!(hipfire_dispatch::cpu_split::CPU_SPLIT_MAX_ROWS == QWEN4_CPU_SPLICE_MAX_ROWS);

/// MoE resources are source-bound once by the family and consumed by the
/// shared prefill sealer/lowering. The dispatch layer owns all route policy.
#[derive(Clone, Copy)]
pub struct Qwen4MoeBinding<'a> {
    pub table: &'a ExpertTable,
    pub cache: &'a ExpertBindingCache,
    pub routed_experts: &'a dyn RoutedExpertWeights,
    pub router: WeightRef<'a>,
    pub shared: MoeSharedWeights<'a>,
    /// The sealed fixed-shape grouped route's declaration, `None` for a routed-expert
    /// geometry those kernels were not built for (Qwen4-35B-A3B): the call then lowers
    /// through the generic route.
    pub route_policy: Option<MoeRoutePolicy>,
    pub experts_all_gate_up_mq4: bool,
    /// Expert-slab layers whose experts mix codecs: every expert's gate/up and
    /// down dtype, and the codec-tag tensor. `None` on every other layer (a
    /// slab layer of one codec carries no table; its dtype names the codec).
    pub expert_gate_up_dtypes: Option<&'a [DType]>,
    pub expert_down_dtypes: Option<&'a [DType]>,
    pub expert_codec_tags: Option<&'a GpuTensor>,
    pub expert_gate_up_ptrs: &'a GpuTensor,
    pub expert_down_ptrs: &'a GpuTensor,
    pub expert_stage_ptrs: Option<hipfire_dispatch::families::moe::MoeStageTables<'a>>,
    /// Host entries the pointer tables above were uploaded from, so dispatch can
    /// prove the table contents name the live experts (a retained body requires it).
    pub expert_gate_up_entries: &'a [usize],
    pub expert_down_entries: &'a [usize],
    pub layer_idx: u16,
    pub norm_topk_prob: bool,
    /// The layer's routed experts are armed for the CPU splice
    /// (`Qwen4MoeLayerRuntime::cpu_deferred_experts`, set at load). Layer-level
    /// flag only: [`seal_moe_for_layer`] narrows it per call to a decode or
    /// `<= QWEN4_CPU_SPLICE_MAX_ROWS`-row verify window.
    pub cpu_deferred_experts: bool,
    /// Expert-parallel row exchange (`None` outside EP): installed into the
    /// one-row decode MoE and the few-row grouped prefill MoE so non-owned
    /// expanded rows are filled from their owners.
    pub row_gather: Option<&'a dyn hipfire_dispatch::families::moe::MoeRowGather>,
    /// Few-row EP prefill only: where the unfused shared down writes its F32
    /// rows (the layer's `moe_down_expanded` is then a gather buffer). `None`
    /// everywhere else.
    pub shared_down_out: Option<&'a GpuTensor>,
    /// Owner-routed EP chunk exchange: installed
    /// into the chunk (prefill) MoE of a layer whose compact table runs the
    /// symmetric IU4 route on the owned tiles only. `None` everywhere else.
    pub tile_exchange: Option<hipfire_dispatch::families::moe::MoeTileExchangeParams<'a>>,
    /// The generic-route symmetric-IU4 routed-expert capability (the A3B-class grouped prefill,
    /// [`hipfire_dispatch::families::moe::MoePrefillParams::expert_iu4`]): `Some` only for a
    /// QT44/QT53 layer that declares no sealed [`Self::route_policy`] and whose headers were
    /// verified symmetric at load; the prefill MoE passes it through unchanged. `None` for the
    /// sealed Flash-Next route, which owns its own IU4 arm, and for every EP binding.
    pub expert_iu4: Option<(
        hipfire_dispatch::families::moe_expert_iu4::ExpertIu4Spec,
        bool,
    )>,
}

/// Family-owned reusable views into the central program's scratch layout.
/// Every field is a borrowed subview; this struct performs no allocation.
pub struct Qwen4LayerScratch<'a> {
    pub streams: &'a GpuTensor,
    pub hc_normalized: &'a GpuTensor,
    pub hc_low: &'a GpuTensor,
    pub hc_up: &'a GpuTensor,
    pub hc_mixed: &'a GpuTensor,
    pub hc_gates: &'a GpuTensor,
    pub rotation: &'a GpuTensor,
    pub projection: &'a GpuTensor,
    pub projection2: &'a GpuTensor,
    pub gdn_a: &'a GpuTensor,
    pub gdn_b: &'a GpuTensor,
    pub gdn_gate: &'a GpuTensor,
    pub gdn_beta: &'a GpuTensor,
    pub gdn_recurrent_output: &'a GpuTensor,
    pub gdn_z: &'a GpuTensor,
    pub gdn_output: &'a GpuTensor,
    pub qsa_index: &'a GpuTensor,
    pub qsa_qgate: &'a GpuTensor,
    pub qsa_k: &'a GpuTensor,
    pub qsa_v: &'a GpuTensor,
    pub qsa_output: &'a GpuTensor,
    pub attention_output: &'a GpuTensor,
    pub ffn_output: &'a GpuTensor,
    pub moe_shared_output: &'a GpuTensor,
    pub moe_router_logits: &'a GpuTensor,
    pub moe_x_rot: &'a GpuTensor,
    pub moe_gate_up: &'a GpuTensor,
    pub moe_scalar: &'a GpuTensor,
    pub moe_gate: &'a GpuTensor,
    pub moe_up: &'a GpuTensor,
    pub moe_hidden: &'a GpuTensor,
    pub moe_gate_batch: &'a GpuTensor,
    pub moe_up_batch: &'a GpuTensor,
    pub moe_rot_batch: &'a GpuTensor,
    pub moe_topk_indices: &'a GpuTensor,
    pub moe_topk_weights: &'a GpuTensor,
    pub moe_down_expanded: &'a GpuTensor,
    pub moe_expert_token_counts: &'a GpuTensor,
    pub moe_expert_offsets: &'a GpuTensor,
    pub moe_sorted_slot_index: &'a GpuTensor,
    pub moe_expert_tile_ids: &'a GpuTensor,
    pub moe_inverse_perm: &'a GpuTensor,
    pub moe_y_gate_up_grouped: &'a GpuTensor,
    pub moe_y_down_grouped: &'a GpuTensor,
}

pub struct Qwen4PleWeights<'a> {
    pub key: WeightRef<'a>,
    pub value: WeightRef<'a>,
    pub norm_key: &'a GpuTensor,
    pub norm_query: &'a GpuTensor,
    pub norm_conv: &'a GpuTensor,
    pub conv: &'a GpuTensor,
}

/// Return the tile-aligned grouped scratch bound for a bounded chunk.
pub fn grouped_m_total_bound(total_slots: usize, n_exp: usize) -> Result<usize, DispatchError> {
    let live = total_slots.min(n_exp);
    let padded = total_slots
        .checked_add(checked_mul(
            live,
            hipfire_dispatch::families::moe::MOE_GROUPED_BLOCK_M - 1,
            "grouped MoE",
        )?)
        .ok_or_else(|| DispatchError::Hip("Qwen4 grouped MoE scratch overflows".into()))?;
    Ok(
        padded.div_ceil(hipfire_dispatch::families::moe::MOE_GROUPED_BLOCK_M)
            * hipfire_dispatch::families::moe::MOE_GROUPED_BLOCK_M,
    )
}

pub fn execute_final_hyper(
    gpu: &mut Gpu,
    dims: Qwen4ProgramDims,
    weights: &Qwen4HyperReadWeights<'_>,
    streams: &GpuTensor,
    scratch: &Qwen4LayerScratch<'_>,
    rows: usize,
    state_bf16: bool,
) -> Result<(), DispatchError> {
    validate_final_hyper(dims, weights, streams, scratch, rows)?;
    let wide = checked_mul(rows, dims.wide(), "final hyper input")?;
    let low = checked_mul(rows, dims.hc_lowrank, "final hyper low")?;
    let hidden = checked_mul(rows, dims.hidden, "final hyper output")?;
    execute_shared_final_hyper(
        gpu,
        &HyperReadOp {
            state_bf16,
            rotation: scratch.rotation,
            input: &view(streams, 0, wide),
            norm_weight: weights.norm,
            input_mix_down: weights.input_mix_down,
            input_mix_up: weights.input_mix_up,
            normalized: &view(scratch.hc_normalized, 0, wide),
            low: &view(scratch.hc_low, 0, low),
            up: &view(scratch.hc_up, 0, wide),
            mixed: &view(scratch.hc_mixed, 0, hidden),
            rows,
            branches: dims.hc_count,
            hidden: dims.hidden,
            low_rank: dims.hc_lowrank,
        },
    )
}

/// Validate all final HC operands without launching a kernel.
///
/// Forward callers run this before constructing or executing mutable layer
/// steps so a missing final resource cannot surface after state mutation.
pub fn validate_final_hyper(
    dims: Qwen4ProgramDims,
    weights: &Qwen4HyperReadWeights<'_>,
    streams: &GpuTensor,
    scratch: &Qwen4LayerScratch<'_>,
    rows: usize,
) -> Result<(), DispatchError> {
    validate_dims(dims)?;
    if rows == 0 {
        return Err(DispatchError::Hip("Qwen4 final hyper rows are zero".into()));
    }
    let wide = dims.wide();
    let low = dims.hc_lowrank;
    let wide_rows = checked_mul(rows, wide, "final hyper input")?;
    let hidden = checked_mul(rows, dims.hidden, "final hyper output")?;
    require_tensor(weights.norm, wide, DType::BF16, "final HC norm")?;
    if weights.input_mix_down.dtype == DType::HC8E4M3Row
        || weights.input_mix_up.dtype == DType::HC8E4M3Row
    {
        // The HC8 sidecar mixers (exact gfx1201): `execute_hyper_read_inner` reads them through the
        // `hc8_gemm` decode route or expands them exactly to BF16.
        require_hc8_weight(
            &weights.input_mix_down,
            low,
            wide,
            "final HC input mix down",
        )?;
        require_hc8_weight(&weights.input_mix_up, wide, low, "final HC input mix up")?;
    } else {
        require_projection_weight(
            &weights.input_mix_down,
            low,
            wide,
            "final HC input mix down",
        )?;
        require_dense_weight(
            &weights.input_mix_up,
            wide,
            low,
            DType::BF16,
            "final HC input mix up",
        )?;
    }
    require_tensor(streams, wide_rows, DType::F32, "final hyper streams")?;
    require_tensor(scratch.hc_mixed, hidden, DType::F32, "final hyper mixed")
}

/// Validate the LM-head weight, hidden stream, and requested output before
/// any stateful layer program is launched.
pub fn validate_lm_head(
    weight: &WeightRef<'_>,
    hidden_batch: &GpuTensor,
    logits: &GpuTensor,
    rows: usize,
    requested_rows: usize,
) -> Result<(), DispatchError> {
    if rows == 0 || requested_rows == 0 || requested_rows > rows {
        return Err(DispatchError::Hip(
            "Qwen4 LM-head row request is invalid".into(),
        ));
    }
    if weight.m == 0 || weight.k == 0 {
        return Err(DispatchError::Hip("Qwen4 LM-head geometry is empty".into()));
    }
    // The head follows the trunk: a packed payload consumes the FWHT basis and
    // is validated by its own group geometry at the artifact boundary, while
    // F32 keeps the widened legacy layout.
    match weight.dtype {
        DType::BF16
        | DType::Q8_0
        | DType::MQ4G256V2
        | DType::MQ4G128V2
        | DType::MQ6G256V2
        | DType::MQ5G256V2
        | DType::MQ3G256V2
        | DType::MQ2G256V2
        | DType::MFP4G32E8SOA => require_weight(weight, weight.m, weight.k, "LM-head weight")?,
        DType::F32 => {
            require_dense_weight(weight, weight.m, weight.k, DType::F32, "LM-head weight")?
        }
        _ => {
            return Err(DispatchError::UnsupportedVariant {
                family: "qwen4-program",
                variant: "lm-head",
                arch: "",
                quant: "unsupported",
            })
        }
    }
    let hidden_elements = checked_mul(rows, weight.k, "LM-head hidden")?;
    require_tensor(hidden_batch, hidden_elements, DType::F32, "LM-head hidden")?;
    let output_elements = checked_mul(requested_rows, weight.m, "LM-head output")?;
    if requested_rows == rows && rows > 1 && weight.dtype != DType::F32 {
        // Refuse a vocabulary no single logits row of which fits the
        // projection output descriptor before any stateful program runs.
        lm_head_tile_rows(weight.m)?;
    }
    require_tensor(logits, output_elements, DType::F32, "LM-head output")?;
    Ok(())
}

/// Largest F32 `Y` extent, in bytes, one packed projection may write.  The
/// projection kernels address `Y` through a raw-buffer descriptor whose
/// num-records field is `i32::MAX` (the PM raw-buffer descriptor limit): a
/// store past it is silently dropped and a 32-bit byte offset past 4 GiB
/// wraps.  A tile's logical output stays within this bound (below 2^31 bytes).
const LM_HEAD_OUTPUT_LIMIT_BYTES: usize = i32::MAX as usize;

/// Row-tile granularity kept once the bound leaves room for it, so every
/// full tile is a whole number of the projection kernels' 256-row tiles.
const LM_HEAD_TILE_ALIGN: usize = 256;

/// Rows one all-row LM-head projection may cover for a vocabulary of `m`
/// logits: `i32::MAX / (m * 4)` rounded down to whole 256-row tiles when that
/// is at least 256, the exact bound otherwise.  A vocabulary whose single row
/// already reaches the bound has no admissible tile and is refused.
fn lm_head_tile_rows(m: usize) -> Result<usize, DispatchError> {
    let row_bytes = m
        .checked_mul(DType::F32.size())
        .ok_or_else(|| DispatchError::Hip("Qwen4 LM-head logits row width overflows".into()))?;
    let safe = LM_HEAD_OUTPUT_LIMIT_BYTES
        .checked_div(row_bytes)
        .unwrap_or(0);
    if safe == 0 {
        return Err(DispatchError::Hip(format!(
            "Qwen4 LM-head logits row of {m} F32 values exceeds the {LM_HEAD_OUTPUT_LIMIT_BYTES}-byte projection output limit"
        )));
    }
    Ok(if safe >= LM_HEAD_TILE_ALIGN {
        safe / LM_HEAD_TILE_ALIGN * LM_HEAD_TILE_ALIGN
    } else {
        safe
    })
}

/// Contiguous row tiles `(first_row, rows)` covering `0..rows` of an all-row
/// LM head, each below the projection output limit.  No allocation: the
/// plan is arithmetic over the tile size.
#[derive(Clone, Copy, Debug)]
struct LmHeadTiles {
    tile_rows: usize,
    rows: usize,
    next: usize,
}

impl LmHeadTiles {
    fn new(m: usize, rows: usize) -> Result<Self, DispatchError> {
        Ok(Self {
            tile_rows: lm_head_tile_rows(m)?,
            rows,
            next: 0,
        })
    }
}

impl Iterator for LmHeadTiles {
    type Item = (usize, usize);

    fn next(&mut self) -> Option<Self::Item> {
        if self.next >= self.rows {
            return None;
        }
        let row = self.next;
        let len = self.tile_rows.min(self.rows - row);
        self.next = row + len;
        Some((row, len))
    }
}

/// Element offsets of tile row `row` in the hidden batch (`row * k`) and the
/// logits (`row * m`), checked: the logits offset passes 2^32 elements at
/// realistic long contexts.
fn lm_head_tile_offsets(row: usize, k: usize, m: usize) -> Result<(usize, usize), DispatchError> {
    Ok((
        checked_mul(row, k, "LM-head tile hidden offset")?,
        checked_mul(row, m, "LM-head tile output offset")?,
    ))
}

/// Compute language logits for either every requested row or only the final
/// row of an already-batched hidden stream.  The ordinary public chunk path
/// passes `requested_rows == rows`, preserving its all-row capture contract;
/// a consumer that only needs the final AR row can pass `1` without a second
/// forward implementation.
pub fn execute_lm_head(
    gpu: &mut Gpu,
    weight: &WeightRef<'_>,
    hidden_batch: &GpuTensor,
    logits: &GpuTensor,
    rows: usize,
    requested_rows: usize,
    rotation: Option<&GpuTensor>,
) -> Result<(), DispatchError> {
    validate_lm_head(weight, hidden_batch, logits, rows, requested_rows)?;
    // Under the batch-invariant prefill profile a one-row head is the final-row
    // head (the GEMV, never the routed GEMM), so a one-row forward and a longer
    // forward's final row produce the same bytes.
    if requested_rows == rows && (rows > 1 || !gpu.prefill_invariant_scope) {
        if weight.dtype == DType::F32 {
            return hip(gpu.gemm_f32_batched(
                weight.buf,
                hidden_batch,
                logits,
                weight.m,
                weight.k,
                rows,
            ));
        }
        // One projection contract for the head and the trunk: packed payloads
        // rotate `rows * k` into the caller's basis scratch and decode through
        // the GEMV or batched GEMM launcher that matches the row count.
        //
        // The projection kernels address their F32 output through a raw-buffer
        // descriptor bounded by `i32::MAX` bytes (stores past it are dropped,
        // and byte offsets past 4 GiB wrap), so an all-row head whose logical
        // output reaches that extent projects whole row tiles below it.  Every
        // tile is the same projection over its own rows: same hidden rows,
        // same logits rows, same rotation scratch rows as the one-call form.
        let tiles = LmHeadTiles::new(weight.m, rows)?;
        if tiles.tile_rows >= rows {
            return project_weight(gpu, weight, hidden_batch, logits, rows, rotation);
        }
        if let Some(rotation) = rotation {
            let needed = checked_mul(rows, weight.k, "LM-head rotation")?;
            if rotation.numel() < needed {
                return Err(DispatchError::Hip(format!(
                    "Qwen4 LM-head rotation capacity too small: need {needed} elements, have {}",
                    rotation.numel()
                )));
            }
        }
        for (row, len) in tiles {
            let (input_offset, output_offset) = lm_head_tile_offsets(row, weight.k, weight.m)?;
            let input = view(
                hidden_batch,
                input_offset,
                checked_mul(len, weight.k, "LM-head tile hidden")?,
            );
            let output = view(
                logits,
                output_offset,
                checked_mul(len, weight.m, "LM-head tile output")?,
            );
            // The rotation scratch is read at the tile's own `row * k`, the
            // rows the one-call form would have rotated; bounded by
            // `rows * k`, validated above.
            let tile_rotation = rotation.map(|scratch| view(scratch, input_offset, len * weight.k));
            project_weight(gpu, weight, &input, &output, len, tile_rotation.as_ref())?;
        }
        return Ok(());
    } else if requested_rows == 1 {
        let input = view(
            hidden_batch,
            checked_mul(rows - 1, weight.k, "final LM-head row")?,
            weight.k,
        );
        if weight.dtype == DType::F32 {
            return hip(gpu.gemm_f32_batched(weight.buf, &input, logits, weight.m, weight.k, 1));
        }
        return project_weight(gpu, weight, &input, logits, 1, rotation);
    } else {
        Err(DispatchError::Hip(
            "Qwen4 LM-head supports all rows or final row only".into(),
        ))
    }
}

fn validate_dims(dims: Qwen4ProgramDims) -> Result<(), DispatchError> {
    let products = [
        (dims.hidden, dims.hc_count, "wide"),
        (dims.indexer_n_heads, dims.indexer_head_dim, "indexer Q"),
        (dims.indexer_kv_heads, dims.indexer_head_dim, "indexer K"),
        (dims.num_attention_heads, dims.head_dim, "Q width"),
        (dims.num_key_value_heads, dims.head_dim, "KV width"),
        (
            dims.linear_num_key_heads,
            dims.linear_key_head_dim,
            "GDN QK",
        ),
        (
            dims.linear_num_value_heads,
            dims.linear_value_head_dim,
            "GDN V",
        ),
    ];
    for (a, b, label) in products {
        checked_mul(a, b, label)?;
    }
    checked_mul(2, dims.gdn_qk(), "GDN QKV")?
        .checked_add(dims.gdn_value())
        .ok_or_else(|| DispatchError::Hip("Qwen4 GDN QKV overflows".into()))?;
    if dims.hc_count == 0
        || dims.hc_lowrank == 0
        || dims.indexer_compress_ratio == 0
        || dims.indexer_budget == 0
        || dims.norm_eps <= 0.0
    {
        return Err(DispatchError::Hip(
            "Qwen4 layer descriptor has invalid geometry".into(),
        ));
    }
    match dims.ffn {
        Qwen4FfnDims::Moe {
            num_experts,
            experts_per_token,
            intermediate,
            shared_intermediate,
        } => {
            if intermediate == 0
                || shared_intermediate == 0
                || num_experts == 0
                || experts_per_token == 0
            {
                return Err(DispatchError::Hip(
                    "Qwen4 layer descriptor has invalid geometry".into(),
                ));
            }
            if experts_per_token > num_experts {
                return Err(DispatchError::Hip(
                    "Qwen4 top-k exceeds expert capacity".into(),
                ));
            }
        }
        Qwen4FfnDims::Dense { intermediate } => {
            if intermediate == 0 {
                return Err(DispatchError::Hip(
                    "Qwen4 layer descriptor has invalid geometry".into(),
                ));
            }
        }
    }
    Ok(())
}

fn require_tensor(
    tensor: &GpuTensor,
    elements: usize,
    dtype: DType,
    name: &'static str,
) -> Result<(), DispatchError> {
    if tensor.dtype != dtype {
        return Err(DispatchError::Hip(format!(
            "Qwen4 {name} dtype mismatch: expected {dtype:?}, got {:?}",
            tensor.dtype
        )));
    }
    let bytes = elements
        .checked_mul(dtype.size())
        .ok_or_else(|| DispatchError::Hip(format!("Qwen4 {name} size overflows")))?;
    if tensor.numel() < elements || tensor.buf.size() < bytes {
        return Err(DispatchError::Hip(format!(
            "Qwen4 {name} capacity too small: need {elements} elements, have {}",
            tensor.numel()
        )));
    }
    Ok(())
}

/// Projection payloads the shared lowering can consume: source BF16, or either
/// Qwen4 matrix quantization whose FWHT basis the caller rotates in.  Packed
/// payloads are sized by their own group geometry, which the artifact boundary
/// validates at admission, so only the native layout carries an extent check.
fn require_projection_weight(
    weight: &WeightRef<'_>,
    m: usize,
    k: usize,
    name: &'static str,
) -> Result<(), DispatchError> {
    require_weight(weight, m, k, name)?;
    match weight.dtype {
        DType::BF16 => {
            let bytes = m
                .checked_mul(k)
                .and_then(|elements| elements.checked_mul(DType::BF16.size()))
                .ok_or_else(|| DispatchError::Hip(format!("Qwen4 {name} size overflows")))?;
            if weight.buf.buf.size() < bytes {
                return Err(DispatchError::Hip(format!(
                    "Qwen4 {name} capacity too small: need {bytes} bytes, have {}",
                    weight.buf.buf.size()
                )));
            }
            Ok(())
        }
        DType::MQ4G256V2
        | DType::MQ4G128V2
        | DType::MQ6G256V2
        | DType::MQ5G256V2
        | DType::MQ3G256V2
        | DType::MQ2G256V2
        | DType::MFP4G32E8SOA
        | DType::Q8_0 => Ok(()),
        dtype => Err(DispatchError::Hip(format!(
            "Qwen4 {name} dtype mismatch: expected BF16 or a Qwen4 matrix quantization, got {dtype:?}"
        ))),
    }
}

/// An HC mixer that is the HC8 sidecar's `[m, k]` E4M3 payload (`m * k + 4 * m` bytes) or plain BF16.
fn require_hc8_weight(
    weight: &WeightRef<'_>,
    m: usize,
    k: usize,
    name: &'static str,
) -> Result<(), DispatchError> {
    if weight.dtype == DType::BF16 {
        return require_dense_weight(weight, m, k, DType::BF16, name);
    }
    require_weight(weight, m, k, name)?;
    let bytes = rdna_compute::hc8_weight::hc8_payload_bytes(m, k)
        .filter(|_| weight.dtype == DType::HC8E4M3Row)
        .ok_or_else(|| {
            DispatchError::Hip(format!(
                "Qwen4 {name} dtype mismatch: expected BF16 or HC8E4M3Row [{m}x{k}], got {:?}",
                weight.dtype
            ))
        })?;
    if weight.buf.buf.size() < bytes {
        return Err(DispatchError::Hip(format!(
            "Qwen4 {name} capacity too small: need {bytes} bytes, have {}",
            weight.buf.buf.size()
        )));
    }
    Ok(())
}

fn require_weight(
    weight: &WeightRef<'_>,
    m: usize,
    k: usize,
    name: &'static str,
) -> Result<(), DispatchError> {
    if weight.m != m || weight.k != k {
        return Err(DispatchError::Hip(format!(
            "Qwen4 {name} geometry mismatch: expected {m}x{k}, got {}x{}",
            weight.m, weight.k
        )));
    }
    Ok(())
}

fn require_dense_weight(
    weight: &WeightRef<'_>,
    m: usize,
    k: usize,
    dtype: DType,
    name: &'static str,
) -> Result<(), DispatchError> {
    require_weight(weight, m, k, name)?;
    if weight.dtype != dtype {
        return Err(DispatchError::Hip(format!(
            "Qwen4 {name} dtype mismatch: expected {dtype:?}, got {:?}",
            weight.dtype
        )));
    }
    let bytes = m
        .checked_mul(k)
        .and_then(|elements| elements.checked_mul(dtype.size()))
        .ok_or_else(|| DispatchError::Hip(format!("Qwen4 {name} size overflows")))?;
    if weight.buf.buf.size() < bytes {
        return Err(DispatchError::Hip(format!(
            "Qwen4 {name} capacity too small: need {bytes} bytes, have {}",
            weight.buf.buf.size()
        )));
    }
    Ok(())
}

/// Seal the architecture-bound MoE call before any operation in the layer
/// step list can launch.  The returned call retains the shared sealed-MoE
/// ownership/lifecycle contract; the architecture owns the surrounding
/// operation order.  The decode-vs-prefill route is decided on `route_rows`
/// (`Gpu::route_rows(rows)`: the canonical chunk under the invariant prefill
/// profile, so a one-row prefill still seals the grouped prefill call);
/// `rows` sizes the call.  The one exception is the gfx942 qt=55 FP8 route
/// ([`hipfire_dispatch::families::moe::MoeRouteCapability::Fp8B128Grouped`]): it has no indexed decode, so it
/// always seals the grouped prefill call, one routing row included, over the
/// same preallocated grouping scratch every other row count uses.
pub fn seal_moe_for_layer<'a>(
    ctx: &'a hipfire_dispatch::context::DispatchCtx,
    dims: Qwen4ProgramDims,
    moe: Qwen4MoeBinding<'a>,
    scratch: &'a Qwen4LayerScratch<'a>,
    rows: usize,
    route_rows: usize,
) -> Result<hipfire_dispatch::pipeline::sealed_moe::SealedMoeCall<'a>, DispatchError> {
    if moe.routed_experts.tier_identity().is_some() {
        validate_tier_moe_binding(&moe, moe_dims(dims)?.num_experts)?;
    }
    let bound = BoundMoeExperts::from_cache(moe.table, moe.cache)
        .map_err(|error| DispatchError::Hip(format!("bound Qwen4 experts: {error:?}")))?;
    // Frozen per-call lab-wide verify width: the row-exact rows this GPU runs
    // (the existing `HIPFIRE_QWEN4_WIDE_VERIFY_ROWS` developer / runtime oracle
    // override, clamped `8..=64`). `8` (or below) is the default product route;
    // above 8 is an explicit lab-wide eager-verify scope that may ask for the
    // actual CPU-owned expert window. Ordinary prefill, lanes and the default
    // route never observe wider here: their `route_rows` is the canonical chunk
    // (a short tail keeps `rows != route_rows`) or their width exceeds the
    // qualified capacity below.
    let cpu_wide_verify_rows =
        rdna_compute::prefill_invariant::qwen4_row_exact_verify_rows(&ctx.arch.arch());
    // Per-call actual eager-verify scope: the forward's `cpu_wide_verify`
    // ctx flag (real verify call) AND the canonical override presence.
    // Global presence alone never arms: a whole 64-row ordinary prefill has
    // `rows == route_rows` too but its ctx flag stays false.
    let cpu_lab_present = ctx.cpu_wide_verify()
        && rdna_compute::prefill_invariant::qwen4_wide_verify_override_present(&ctx.arch.arch());
    let cpu_wide_scope = hipfire_dispatch::families::moe::CpuWideVerifyScope::from_lab_presence(
        cpu_lab_present,
        cpu_wide_verify_rows,
    );
    // An armed layer splices only a window whose routing rows are its real rows
    // (the invariant prefill profile pins `route_rows` to the canonical chunk, so
    // a short prefill there keeps the PCIe grouped read) and which is at most
    // the qualified width: the legacy 4-row gate by default, or the whole
    // logical 1..64-row window inside an explicit lab-wide eager-verify scope
    // with actual prewarmed host scratch (the admission owner's 64-row
    // reservation; `cpu_d1_prewarmed_scratch_rows` reports `0` until that
    // lands, so wide D1 stays refused — fail-closed, never a fake admission).
    // Every wider/unqualified window is unchanged (PCIe grouped read).
    let cpu_deferred = {
        let legacy = hipfire_dispatch::cpu_split::cpu_splice_window(
            moe.cpu_deferred_experts,
            rows,
            route_rows,
        );
        // Geometry-aware D1 capacity: this layer's expert dims + sealing
        // device; the source reads actual prewarmed rows (host scratch bound
        // by pinned-transfer stage rows), 0 until admission prewarms.
        let d1_geo = moe_dims(dims).ok();
        let (d1_mi, d1_top_k) = d1_geo
            .map(|m| (m.intermediate, m.experts_per_token))
            .unwrap_or((0, 0));
        let d1_rows = hipfire_dispatch::families::moe::cpu_d1_prewarmed_scratch_rows(
            dims.hidden,
            d1_mi,
            d1_top_k,
            ctx.device_id(),
        );
        legacy
            || hipfire_dispatch::families::moe::cpu_d1_wide_window_qualified(
                moe.cpu_deferred_experts,
                rows,
                route_rows,
                cpu_wide_scope,
                d1_rows,
            )
    };
    if cpu_deferred
        && (moe
            .route_policy
            .is_some_and(|policy| policy.capability.is_fp8_grouped())
            || moe.row_gather.is_some()
            || moe.tile_exchange.is_some()
            || moe.shared_down_out.is_some())
    {
        return Err(DispatchError::Hip(format!(
            "Qwen4 layer {}: the CPU expert splice cannot combine with stock FP8 or expert parallelism",
            moe.layer_idx
        )));
    }
    // An exact-cache (mutable residency) layer seals the same way: one row is the indexed
    // decode, an n-row verify/repair window or a short dirty prompt tile the grouped prefill
    // protocol, which dispatch admits under mutable residency only for a sealed QT44/QT53 call
    // of at least 2 rows (no stage tables, CPU or EP) whose published image is leased at the
    // current epoch.
    if route_rows == 1
        && !moe
            .route_policy
            .is_some_and(|policy| policy.capability.is_fp8_grouped())
    {
        let params = build_moe_decode(dims, moe, scratch.hc_mixed, scratch, cpu_deferred)?;
        seal_decode(bound, ctx, params)
            .map_err(|error| DispatchError::Hip(format!("seal Qwen4 decode MoE: {error:?}")))
    } else {
        let params = build_moe_prefill(
            dims,
            moe,
            scratch,
            scratch.moe_router_logits,
            rows,
            cpu_deferred,
        )?;
        // D2 wide qualification happens inside `select_prefill` (seal): the
        // forward loop threads this call's canonical route rows through the
        // dispatch context (`batch_size = route_rows`, so a short tail of a
        // long prefill keeps `rows != route_rows` and the GPU route) while
        // `params.batch_size` sizes the call. The frozen lab-wide scope is
        // measured there from the arch. No whole-forward chunking: one logical
        // 1..64-row window seals one forward with full-window state/capture.
        let _ = cpu_wide_scope;
        seal_prefill(bound, ctx, params)
            .map_err(|error| DispatchError::Hip(format!("seal Qwen4 prefill MoE: {error:?}")))
    }
}

/// Row `row` of a batched-rows window's routed scratch (`[topk ids, topk weights, gate rows,
/// up rows]` of `scratch`): each view starts at the row and runs to the tensor's end, so a row
/// call binds the capacity its singleton checks as row 0 binds the whole tensor. An error for
/// a dense FFN or a row past a tensor's end.
pub(crate) fn moe_routed_row_views(
    scratch: &Qwen4LayerScratch<'_>,
    dims: Qwen4ProgramDims,
    row: usize,
) -> Result<[GpuTensor; 4], String> {
    let Qwen4FfnDims::Moe {
        experts_per_token,
        intermediate,
        ..
    } = dims.ffn
    else {
        return Err("routed row views of a dense FFN".to_owned());
    };
    // `stride` is in 4-byte words whatever the element size (the top-k ids are raw bytes).
    let from_row = |t: &GpuTensor, stride: usize| {
        let start = row * stride * 4 / t.dtype.size();
        let len = t.numel().checked_sub(start).ok_or_else(|| {
            format!(
                "routed row {row} starts at element {start} of a {}-element tensor",
                t.numel()
            )
        })?;
        t.try_sub_offset(start, len)
    };
    let routed = experts_per_token * intermediate;
    Ok([
        from_row(scratch.moe_topk_indices, experts_per_token)?,
        from_row(scratch.moe_topk_weights, experts_per_token)?,
        from_row(scratch.moe_gate_batch, routed)?,
        from_row(scratch.moe_up_batch, routed)?,
    ])
}

/// The layer's MoE of a row-exact verify window as the batched-rows program
/// ([`SealedMoeCall::batched_rows`]): each of the window's rows sealed exactly as the AR forward
/// seals its one row (`seal_moe_for_layer(.., 1, 1)` on `row_scratches[row]`), then bound as one
/// call whose row-independent stages run once for all rows.
///
/// `row_scratches[row]` views row `row` of `x_norm` (the provided natural activation) and of
/// `x_residual` (the routed accumulator) and of every scratch the batched stages write (offset
/// `row` rows; row 0 binds those tensors whole, whose capacity the program reads), and shares the
/// rest of the layer scratch with the other rows. Refused unless every row is a singleton call
/// whose views are those of the all-row tensors; a refusal never falls back to another program.
pub fn seal_moe_batched_rows_for_layer<'a>(
    ctx: &'a hipfire_dispatch::context::DispatchCtx,
    dims: Qwen4ProgramDims,
    moe: Qwen4MoeBinding<'a>,
    row_scratches: &'a [Qwen4LayerScratch<'a>],
    x_norm: &'a GpuTensor,
    x_residual: &'a GpuTensor,
) -> Result<hipfire_dispatch::pipeline::sealed_moe::SealedMoeCall<'a>, DispatchError> {
    use hipfire_dispatch::pipeline::sealed_moe::{BatchedRowViews, SealedMoeCall};
    let first = row_scratches
        .first()
        .ok_or_else(|| DispatchError::Hip("Qwen4 batched MoE rows: no row scratch".into()))?;
    let mut calls = Vec::with_capacity(row_scratches.len());
    for row_scratch in row_scratches {
        let sealed = seal_moe_for_layer(ctx, dims, moe, row_scratch, 1, 1)?;
        #[cfg(feature = "lab")]
        crate::lab_route::record(usize::from(moe.layer_idx), 1, sealed.lab_route_label());
        calls.push(sealed);
    }
    SealedMoeCall::batched_rows(
        calls,
        BatchedRowViews {
            rows: row_scratches.len(),
            x_norm,
            x_rot: first.moe_x_rot,
            router_logits: first.moe_router_logits,
            scalar: first.moe_scalar,
            shared_gate: first.moe_gate,
            shared_up: first.moe_up,
            shared_hidden: first.moe_hidden,
            shared_out: first.moe_shared_output,
            x_residual,
            topk_indices: first.moe_topk_indices,
            topk_weights: first.moe_topk_weights,
            gate_batch: first.moe_gate_batch,
            up_batch: first.moe_up_batch,
            down_expanded: first.moe_down_expanded,
        },
    )
}

/// Constant-time per-seal proof that a tier layer's binding is the exact
/// incumbent aggregate-MQ4 single-device route and nothing else.
///
/// A tier layer's identity (`RoutedExpertWeights::tier_identity`: generation,
/// logical digest, per-expert placement and codec bytes, owner keepalive) is
/// built once by the runtime from the loader's `LayerExpertTierView`; the sealed
/// call retains it through the bound expert set. Its absolute pointer tables
/// (`expert_gate_up_ptrs`/`expert_down_ptrs` device views and the host
/// `expert_*_entries` mirrors) are the view's frozen tables, range-checked once
/// at build against both tier owners (`Qwen4MoeLayerRuntime::build`). Nothing
/// here derives placement from expert 0 or from an aggregate resident tensor.
///
/// Refused for a tier layer: EP (row gather / tile exchange), the sealed
/// expert-slab route and its codec tables (tier codecs are all MQ4 and the
/// route must stay the uniform MQ4 one, so no `expert_codec_tags` and no
/// per-expert dtype tables) and stock FP8. `expert_stage_ptrs` is allowed: the
/// tier staging path supplies dedicated host-only sparse stage tables, and dispatch
/// keeps validating those staged pointers as for any staged layer.
fn validate_tier_moe_binding(
    moe: &Qwen4MoeBinding<'_>,
    num_experts: usize,
) -> Result<(), DispatchError> {
    let refuse =
        |why: &str| DispatchError::Hip(format!("Qwen4 expert-tier layer {}: {why}", moe.layer_idx));
    if !matches!(
        moe.route_policy.map(|policy| policy.capability),
        Some(MoeRouteCapability::Qt44Qt53Grouped | MoeRouteCapability::Qt44Qt53GroupedSymmetric)
    ) {
        return Err(refuse(
            "tiers run only the aggregate MQ4 QT44/QT53 route (no FP8 or expert-slab capability)",
        ));
    }
    if moe.row_gather.is_some() || moe.tile_exchange.is_some() || moe.shared_down_out.is_some() {
        return Err(refuse("expert parallelism cannot use expert tiers"));
    }
    if moe.expert_codec_tags.is_some()
        || moe.expert_gate_up_dtypes.is_some()
        || moe.expert_down_dtypes.is_some()
    {
        return Err(refuse(
            "tier layers are uniform MQ4 and carry no codec tag or per-expert dtype tables",
        ));
    }
    if !moe.experts_all_gate_up_mq4 {
        return Err(refuse("tier layers require MQ4 gate/up experts"));
    }
    if moe.routed_experts.len() != num_experts
        || moe.expert_gate_up_entries.len() != num_experts
        || moe.expert_down_entries.len() != num_experts
    {
        return Err(refuse(
            "tier pointer entries and expert views must cover every expert of the layer",
        ));
    }
    Ok(())
}

/// MoE extents of a program whose FFN is MoE; a dense program has no MoE
/// route to seal or lower.
struct MoeDims {
    num_experts: usize,
    experts_per_token: usize,
    intermediate: usize,
    shared_intermediate: usize,
}

fn moe_dims(dims: Qwen4ProgramDims) -> Result<MoeDims, DispatchError> {
    match dims.ffn {
        Qwen4FfnDims::Moe {
            num_experts,
            experts_per_token,
            intermediate,
            shared_intermediate,
        } => Ok(MoeDims {
            num_experts,
            experts_per_token,
            intermediate,
            shared_intermediate,
        }),
        Qwen4FfnDims::Dense { .. } => Err(DispatchError::Hip(
            "Qwen4 dense FFN program has no MoE route to seal".into(),
        )),
    }
}

/// Build the indexed decode descriptor for a single-token layer invocation.
///
/// Rows-one execution of a QT44/QT53 layer deliberately keeps the old decode
/// contract: one normalized activation, GEMV-sized scratch, and
/// `seal_decode`'s exact indexed route.  Grouped prefill descriptors are
/// built for every multi-row tile and, for the qt=55 FP8 layer, for one row
/// too ([`seal_moe_for_layer`] never calls this for it).
fn build_moe_decode<'a>(
    dims: Qwen4ProgramDims,
    moe: Qwen4MoeBinding<'a>,
    input: &'a GpuTensor,
    scratch: &'a Qwen4LayerScratch<'a>,
    cpu_deferred_experts: bool,
) -> Result<MoeParams<'a>, DispatchError> {
    let moe_dims = moe_dims(dims)?;
    let (first_gate_up, first_down) = moe
        .routed_experts
        .get(0)
        .ok_or_else(|| DispatchError::Hip("Qwen4 routed expert table is empty".into()))?;
    let experts_all_gate_up_mq4 = moe.experts_all_gate_up_mq4;
    let dtypes = MoeDtypes {
        router: moe.router.dtype,
        shared: Some(MoeSharedDtypes {
            selector: moe.shared.selector.dtype,
            gate: moe.shared.gate.dtype,
            up: moe.shared.up.dtype,
            down: moe.shared.down.dtype,
        }),
        experts_all_gate_up_mq4,
        // DESIGN F1: route selection reads the shipped layout; the launchers branch on the
        // device-wide planar binding, not on the dtype.
        routed_gate_up: first_gate_up.dtype.shipped_layout(),
        routed_down: first_down.dtype.shipped_layout(),
        routed_has_mixed_experts: moe.expert_codec_tags.is_some(),
        per_expert_gate_up: moe.expert_gate_up_dtypes,
        per_expert_down: moe.expert_down_dtypes,
    };
    Ok(MoeParams {
        dtypes,
        mq2_lloyd: None,
        recipe: MoeRecipe::SoftmaxGatedShared {
            bf16_round_trip: true,
            shared_after_combine: true,
        },
        route_policy: moe.route_policy,
        normalization: MoeNormalization::Provided,
        batch_size: 1,
        hidden: dims.hidden,
        mi: moe_dims.intermediate,
        k: moe_dims.experts_per_token,
        n_exp: moe_dims.num_experts,
        norm_topk_prob: moe.norm_topk_prob,
        selection_bias: None,
        x_rot_prerotated: false,
        defer_routed_combine: false,
        cpu_deferred_experts,
        ep_mode: MoeEpMode::None,
        layer_idx: moe.layer_idx,
        x_norm: input,
        x_residual: scratch.ffn_output,
        routed_out: None,
        skip_shared: false,
        router: moe.router,
        shared: Some(MoeSharedDecode {
            weights: MoeSharedWeights {
                selector: moe.shared.selector,
                gate: moe.shared.gate,
                up: moe.shared.up,
                down: moe.shared.down,
            },
            intermediate: moe_dims.shared_intermediate,
            scalar: scratch.moe_scalar,
            gate_out: scratch.moe_gate,
            up_out: scratch.moe_up,
        }),
        expert_gate_up_ptrs: moe.expert_gate_up_ptrs,
        expert_down_ptrs: moe.expert_down_ptrs,
        expert_ptrs_host: Some(hipfire_dispatch::families::moe::MoePointerEntries {
            gate_up: moe.expert_gate_up_entries,
            down: moe.expert_down_entries,
        }),
        expert_down_awq_ptrs: None,
        expert_dtype_tags: moe.expert_codec_tags,
        routed_gate_up_k: dims.hidden,
        routed_down_m: dims.hidden,
        routed_down_k: moe_dims.intermediate,
        routed_experts: moe.routed_experts,
        router_logits: scratch.moe_router_logits,
        x_rot_local: scratch.moe_x_rot,
        gate_up_buf: scratch.moe_gate_up,
        ffn_hidden: scratch.moe_hidden,
        ffn_out: scratch.moe_shared_output,
        gate_batch: scratch.moe_gate_batch,
        up_batch: scratch.moe_up_batch,
        rot_batch: scratch.moe_rot_batch,
        topk_indices: scratch.moe_topk_indices,
        topk_weights: scratch.moe_topk_weights,
        down_expanded: scratch.moe_down_expanded,
        ep_row_gather: moe.row_gather,
    })
}

fn build_moe_prefill<'a>(
    dims: Qwen4ProgramDims,
    moe: Qwen4MoeBinding<'a>,
    scratch: &'a Qwen4LayerScratch<'a>,
    router_matrix: &'a GpuTensor,
    rows: usize,
    cpu_deferred_experts: bool,
) -> Result<MoePrefillParams<'a>, DispatchError> {
    let (first_gate_up, first_down) = moe
        .routed_experts
        .get(0)
        .ok_or_else(|| DispatchError::Hip("Qwen4 routed expert table is empty".into()))?;
    let moe_dims = moe_dims(dims)?;
    let slots = checked_mul(rows, moe_dims.experts_per_token, "MoE slots")?;
    let m_total_max = grouped_m_total_bound(slots, moe_dims.num_experts)?;
    let shared = MoeSharedPrefill {
        weights: MoeSharedWeights {
            selector: moe.shared.selector,
            gate: moe.shared.gate,
            up: moe.shared.up,
            down: moe.shared.down,
        },
        // The shared expert's own width: the rank-local K-slice under the trunk shard (384 /
        // 256 of 640), never the routed expert width the two coincide at on one card.
        intermediate: moe_dims.shared_intermediate,
        scalar: scratch.moe_scalar,
        gate_out: scratch.moe_gate,
        up_out: scratch.moe_up,
        rotated: scratch.moe_hidden,
    };
    let dtypes = MoeDtypes {
        router: moe.router.dtype,
        shared: Some(MoeSharedDtypes {
            selector: moe.shared.selector.dtype,
            gate: moe.shared.gate.dtype,
            up: moe.shared.up.dtype,
            down: moe.shared.down.dtype,
        }),
        experts_all_gate_up_mq4: moe.experts_all_gate_up_mq4,
        // DESIGN F1: route selection reads the shipped layout; the launchers branch on the
        // device-wide planar binding, not on the dtype.
        routed_gate_up: first_gate_up.dtype.shipped_layout(),
        routed_down: first_down.dtype.shipped_layout(),
        routed_has_mixed_experts: moe.expert_codec_tags.is_some(),
        per_expert_gate_up: moe.expert_gate_up_dtypes,
        per_expert_down: moe.expert_down_dtypes,
    };
    let prelude = MoePrefillPrelude {
        normalization: MoeNormalization::Provided,
        router: moe.router,
        router_logits: router_matrix,
        router_scores: router_matrix,
        norm_topk_prob: moe.norm_topk_prob,
        selection_bias: None,
        route: PrefillRouteMode::Replicated,
        shared: Some(shared),
        q8_router_policy: MoeQ8RouterPolicy::DispatcherEntry,
    };
    Ok(MoePrefillParams {
        dtypes,
        recipe: MoeRecipe::SoftmaxGatedShared {
            bf16_round_trip: true,
            shared_after_combine: true,
        },
        route_policy: moe.route_policy,
        prelude,
        batch_size: rows,
        mi: moe_dims.intermediate,
        down_m: dims.hidden,
        down_k: moe_dims.intermediate,
        gate_up_k: dims.hidden,
        k_top: moe_dims.experts_per_token,
        n_exp: moe_dims.num_experts,
        m_total_max,
        force_mq4_grouped_fp16: false,
        cpu_deferred_experts,
        topk_indices: scratch.moe_topk_indices,
        topk_weights: scratch.moe_topk_weights,
        x_batch: scratch.ffn_output,
        x_norm_batch: scratch.hc_mixed,
        x_rot_batch: scratch.moe_x_rot,
        expert_gate_up_ptrs: moe.expert_gate_up_ptrs,
        expert_down_ptrs: moe.expert_down_ptrs,
        // The published mirror of the tables above: dispatch reads it only for a
        // mutable-residency layer (an exact-cache verify window), never a frozen one.
        expert_ptrs_host: Some(hipfire_dispatch::families::moe::MoePointerEntries {
            gate_up: moe.expert_gate_up_entries,
            down: moe.expert_down_entries,
        }),
        expert_stage_ptrs: moe.expert_stage_ptrs,
        routed_experts: moe.routed_experts,
        expert_down_awq_ptrs: None,
        expert_dtype_tags: moe.expert_codec_tags,
        gate_batch: scratch.moe_gate_batch,
        up_batch: scratch.moe_up_batch,
        rot_batch: scratch.moe_rot_batch,
        down_expanded: scratch.moe_down_expanded,
        expert_token_counts: scratch.moe_expert_token_counts,
        expert_offsets: scratch.moe_expert_offsets,
        sorted_slot_index: scratch.moe_sorted_slot_index,
        expert_tile_ids: scratch.moe_expert_tile_ids,
        inverse_perm: scratch.moe_inverse_perm,
        y_gate_up_grouped: scratch.moe_y_gate_up_grouped,
        y_down_grouped: scratch.moe_y_down_grouped,
        down_awq_scale: None,
        routed_out: None,
        ep_row_gather: moe.row_gather,
        shared_down_out: moe.shared_down_out,
        ep_layer_idx: moe.layer_idx,
        ep_tile_exchange: moe.tile_exchange,
        // EP (row gather or tile exchange) keeps the full F32 route: the IU4 stages own the
        // combine and know nothing of a peer exchange.
        expert_iu4: moe
            .expert_iu4
            .filter(|_| moe.row_gather.is_none() && moe.tile_exchange.is_none()),
        mq2_lloyd: None,
    })
}

/// The HC streams: the only resource live across trunk layer boundaries, hence
/// the operand of every pipeline `BandXfer`. Always the first declared
/// resource of [`qwen4_step_graph_with_output`].
pub const QWEN4_STREAMS_RESOURCE: ResourceId = ResourceId(0);

/// The ladder of every Qwen4 dense FFN (`Step::GatedMlp` on the trunk), also
/// declared on its [`SplitRule::GatedMlp`] so the splitter admits its shards.
pub(crate) const QWEN4_DENSE_LADDER: MlpLadder = MlpLadder::Trunk;

/// The FFN output rows (`scratch.ffn_output`): on a TP mesh the operand of
/// every dense layer's `AllReduce`.
pub const QWEN4_FFN_OUTPUT_RESOURCE: ResourceId = ResourceId(4);

fn step_graph_error(error: StepGraphError) -> String {
    format!("Qwen4 step graph: {error}")
}

/// [`qwen4_step_graph_with_output`] for a forward that computes logits but no
/// top-1 rows.
pub fn qwen4_step_graph(config: &Qwen4Config, route: MeshRoute) -> Result<StepGraph, String> {
    qwen4_step_graph_with_output(config, route, true, false)
}

/// Pure declaration of the trunk program `forward_chunk_scoped` builds: one
/// [`OpDecl`] per `Step` it emits per layer (the op kind is the `OpKind` of
/// that `Step`), the input op (token embedding plus HC stream init: `Embed`)
/// and, when `head`, the head ops the builder runs after the trunk (final HC
/// read `HyperRead`, LM head `Project`, and with `top1` the `Argmax` of the
/// requested rows). `top1` requires `head`, as in the builder.
///
/// Every op carries `layer: Some(_)` so its pipeline stage never depends on
/// issue order: the input op is attributed to layer 0 and the head ops to the
/// last layer, hence the input pin is the band owning layer 0 and the output
/// pin the band owning the last layer. The wide-hidden capture is not an op:
/// the output band's `forward_mesh_chunk` copies the final streams after the
/// trunk ops. The graph is the same for every [`MeshRoute`]; row
/// counts are not part of it (shapes are per row).
///
/// Per layer, in order: `GroupedDepthwise` (PLE layer only), `HyperRead`,
/// `GatedDeltaNet` | `IndexedAttention`, `HyperWrite`, `HyperRead`, `Clear`
/// (MoE only), `Moe` | `GatedMlp`, `HyperWrite`.
///
/// Only [`QWEN4_STREAMS_RESOURCE`] is written in one layer and read in the
/// next. Scratch activations are written before they are read within one
/// layer, and the PLE rows are a host-fed input read only at the PLE layer
/// (input band). The only weight resources are a dense layer's FFN gate, up
/// and down (the manifest names, BF16 so unpacked): its
/// [`SplitRule::GatedMlp`] splits them on a TP mesh, whose partial output the
/// next `HyperWrite` reduces first. Every other op is replicated; the graph
/// declares no state resources.
pub fn qwen4_step_graph_with_output(
    config: &Qwen4Config,
    _route: MeshRoute,
    head: bool,
    top1: bool,
) -> Result<StepGraph, String> {
    let layers = config.num_hidden_layers;
    if layers == 0 || config.layer_types.len() != layers {
        return Err(format!(
            "Qwen4 step graph: {layers} layers with {} layer types",
            config.layer_types.len()
        ));
    }
    if top1 && !head {
        return Err("Qwen4 step graph: top-1 rows require the LM head".to_string());
    }
    let ple_layer = config.ple.as_ref().map(|ple| ple.layer);
    if ple_layer.is_some_and(|layer| layer >= layers) {
        return Err("Qwen4 step graph: PLE layer is outside the trunk".to_string());
    }
    let mut graph = StepGraph::new();
    let mut resource = |class: ResourceClass, shape: &[usize]| {
        graph
            .add_resource(ResourceDecl {
                class,
                shape: shape.to_vec(),
                alias: None,
            })
            .map_err(step_graph_error)
    };
    let streams = resource(
        ResourceClass::Activation,
        &[config.hc_count, config.hidden_size],
    )?;
    debug_assert_eq!(streams, QWEN4_STREAMS_RESOURCE);
    let tokens = resource(ResourceClass::Input, &[1])?;
    let mixed = resource(ResourceClass::Activation, &[config.hidden_size])?;
    let attention_output = resource(ResourceClass::Activation, &[config.hidden_size])?;
    let ffn_output = resource(ResourceClass::Activation, &[config.hidden_size])?;
    debug_assert_eq!(ffn_output, QWEN4_FFN_OUTPUT_RESOURCE);
    let ple_rows = match config.ple.as_ref() {
        Some(ple) => Some(resource(
            ResourceClass::Input,
            &[ple.head_count * ple.row_width],
        )?),
        None => None,
    };
    let logits = resource(ResourceClass::Output, &[config.vocab_size])?;
    let top1_rows = resource(ResourceClass::Output, &[1])?;

    let mut ops: Vec<OpDecl> = Vec::new();
    let mut op = |kind: OpKind,
                  layer: usize,
                  rule: SplitRule,
                  reads: &[ResourceId],
                  writes: &[ResourceId]| {
        ops.push(OpDecl {
            kind,
            layer: Some(layer),
            rule,
            reads: reads.to_vec(),
            writes: writes.to_vec(),
        });
    };
    op(OpKind::Embed, 0, SplitRule::Opaque, &[tokens], &[streams]);
    for (layer, kind) in config.layer_types.iter().copied().enumerate() {
        if let (Some(index), Some(rows)) = (ple_layer, ple_rows) {
            if index == layer {
                op(
                    OpKind::GroupedDepthwise,
                    layer,
                    SplitRule::Opaque,
                    &[streams, rows],
                    &[streams],
                );
            }
        }
        op(
            OpKind::HyperRead,
            layer,
            SplitRule::RowComplete,
            &[streams],
            &[mixed],
        );
        op(
            match kind {
                LayerType::LinearAttention => OpKind::GatedDeltaNet,
                LayerType::FullAttention => OpKind::IndexedAttention,
            },
            layer,
            SplitRule::Opaque,
            &[mixed],
            &[attention_output],
        );
        op(
            OpKind::HyperWrite,
            layer,
            SplitRule::RowComplete,
            &[streams, attention_output],
            &[streams],
        );
        op(
            OpKind::HyperRead,
            layer,
            SplitRule::RowComplete,
            &[streams],
            &[mixed],
        );
        match config.ffn {
            Qwen4FfnConfig::Moe { .. } => {
                op(
                    OpKind::Clear,
                    layer,
                    SplitRule::Pointwise,
                    &[],
                    &[ffn_output],
                );
                op(
                    OpKind::Moe,
                    layer,
                    SplitRule::Opaque,
                    &[mixed],
                    &[ffn_output],
                );
            }
            Qwen4FfnConfig::Dense {
                intermediate_size, ..
            } => {
                let hidden = config.hidden_size;
                let mlp = format!("model.language_model.layers.{layer}.mlp");
                let mut weight = |name: &str, shape: [usize; 2]| {
                    resource(
                        ResourceClass::Weight {
                            name: format!("{mlp}.{name}.weight"),
                            layer: Some(layer),
                            group: 1,
                        },
                        &shape,
                    )
                };
                let gate = weight("gate_proj", [intermediate_size, hidden])?;
                let up = weight("up_proj", [intermediate_size, hidden])?;
                let down = weight("down_proj", [hidden, intermediate_size])?;
                op(
                    OpKind::GatedMlp,
                    layer,
                    SplitRule::GatedMlp {
                        input: mixed,
                        gate,
                        up,
                        down,
                        output: ffn_output,
                        ladder: QWEN4_DENSE_LADDER,
                    },
                    &[mixed, gate, up, down],
                    &[ffn_output],
                );
            }
        }
        op(
            OpKind::HyperWrite,
            layer,
            SplitRule::RowComplete,
            &[streams, ffn_output],
            &[streams],
        );
    }
    if head {
        let last = layers - 1;
        op(
            OpKind::HyperRead,
            last,
            SplitRule::RowComplete,
            &[streams],
            &[mixed],
        );
        op(
            OpKind::Project,
            last,
            SplitRule::Opaque,
            &[mixed],
            &[logits],
        );
        if top1 {
            op(
                OpKind::Argmax,
                last,
                SplitRule::RowComplete,
                &[logits],
                &[top1_rows],
            );
        }
    }
    for decl in ops {
        graph.add_op(decl).map_err(step_graph_error)?;
    }
    Ok(graph)
}

/// Ops of `graph` (a [`qwen4_step_graph_with_output`] graph) that a rank owning
/// `scope` runs, in issue order: every op attributed to a layer of the band.
/// The input op (layer 0) is therefore only on the input band and the head ops
/// (last layer) only on the output band.
pub fn qwen4_rank_op_ids(graph: &StepGraph, scope: &Qwen4BandScope) -> Vec<OpId> {
    graph
        .ops()
        .iter()
        .enumerate()
        .filter(|(_, op)| op.layer.is_some_and(|layer| scope.band.contains(&layer)))
        .map(|(index, _)| OpId(index as u32))
        .collect()
}

#[cfg(test)]
mod step_graph_tests {
    use super::*;
    use crate::config::compact_test_config;
    use crate::weights::Qwen4Manifest;
    use hipfire_runtime::device_mesh::{DeviceMesh, DimKind};
    use hipfire_runtime::mesh_placement::BandPlacement;
    use hipfire_runtime::mesh_split::{split_program, CollectiveKind, RankItem, SplitPlan};
    use hipfire_runtime::weight_manifest::plan_manifest;

    fn expected_kinds(config: &Qwen4Config, head: bool, top1: bool) -> Vec<(OpKind, usize)> {
        let moe = matches!(config.ffn, Qwen4FfnConfig::Moe { .. });
        let mut out = vec![(OpKind::Embed, 0)];
        for (layer, kind) in config.layer_types.iter().copied().enumerate() {
            if config.ple.as_ref().is_some_and(|ple| ple.layer == layer) {
                out.push((OpKind::GroupedDepthwise, layer));
            }
            out.push((OpKind::HyperRead, layer));
            out.push((
                match kind {
                    LayerType::LinearAttention => OpKind::GatedDeltaNet,
                    LayerType::FullAttention => OpKind::IndexedAttention,
                },
                layer,
            ));
            out.push((OpKind::HyperWrite, layer));
            out.push((OpKind::HyperRead, layer));
            if moe {
                out.push((OpKind::Clear, layer));
                out.push((OpKind::Moe, layer));
            } else {
                out.push((OpKind::GatedMlp, layer));
            }
            out.push((OpKind::HyperWrite, layer));
        }
        let last = config.num_hidden_layers - 1;
        if head {
            out.push((OpKind::HyperRead, last));
            out.push((OpKind::Project, last));
        }
        if top1 {
            out.push((OpKind::Argmax, last));
        }
        out
    }

    fn kinds(graph: &StepGraph) -> Vec<(OpKind, usize)> {
        graph
            .ops()
            .iter()
            .map(|op| (op.kind, op.layer.expect("every op is layer-attributed")))
            .collect()
    }

    fn split(
        config: &Qwen4Config,
        counts: &[usize],
        head: bool,
        top1: bool,
    ) -> (StepGraph, SplitPlan, BandPlacement) {
        let graph = qwen4_step_graph_with_output(config, MeshRoute::Prefill, head, top1).unwrap();
        let mesh = DeviceMesh::rect(&[(DimKind::Pp, counts.len())]).unwrap();
        let placement = BandPlacement::from_counts(&mesh, config.num_hidden_layers, counts)
            .unwrap()
            .with_first_band_min(2)
            .unwrap();
        // The real declaration authority: the Qwen4 manifest's weights and
        // state (PLE conv state pinned to the input stage).
        let manifest = Qwen4Manifest::build(config).unwrap();
        let plan = plan_manifest(
            &manifest.weights,
            &manifest.state,
            &mesh,
            config.num_hidden_layers,
            &placement,
        )
        .unwrap();
        let split = split_program(&graph, &plan, &mesh).unwrap();
        (graph, split, placement)
    }

    #[test]
    fn graph_matches_the_trunk_builder_step_order() {
        let config = compact_test_config();
        for (head, top1) in [(true, false), (true, true), (false, false)] {
            let graph =
                qwen4_step_graph_with_output(&config, MeshRoute::Decode, head, top1).unwrap();
            assert_eq!(kinds(&graph), expected_kinds(&config, head, top1));
            // Identical for every route.
            for route in [MeshRoute::Prefill, MeshRoute::Verify] {
                assert_eq!(
                    qwen4_step_graph_with_output(&config, route, head, top1).unwrap(),
                    graph
                );
            }
        }
        assert_eq!(
            qwen4_step_graph(&config, MeshRoute::Decode).unwrap(),
            qwen4_step_graph_with_output(&config, MeshRoute::Decode, true, false).unwrap()
        );
        assert!(qwen4_step_graph_with_output(&config, MeshRoute::Decode, false, true).is_err());
        let graph = qwen4_step_graph(&config, MeshRoute::Decode).unwrap();
        assert_eq!(
            graph.resources()[QWEN4_STREAMS_RESOURCE.0 as usize].class,
            ResourceClass::Activation
        );
    }

    #[test]
    fn dense_and_no_ple_variants_follow_the_config() {
        let mut config = compact_test_config();
        config.ffn = Qwen4FfnConfig::Dense {
            intermediate_size: 1024,
        };
        config.ple = None;
        let graph = qwen4_step_graph(&config, MeshRoute::Decode).unwrap();
        assert_eq!(kinds(&graph), expected_kinds(&config, true, false));
        assert!(graph.ops().iter().all(|op| !matches!(
            op.kind,
            OpKind::GroupedDepthwise | OpKind::Clear | OpKind::Moe
        )));
    }

    #[test]
    fn bad_config_is_refused() {
        let mut config = compact_test_config();
        config.layer_types.pop();
        assert!(qwen4_step_graph(&config, MeshRoute::Decode).is_err());
    }

    fn assert_split(counts: &[usize], head: bool, top1: bool) {
        assert_split_config(&compact_test_config(), counts, head, top1);
    }

    fn assert_split_config(config: &Qwen4Config, counts: &[usize], head: bool, top1: bool) {
        assert_eq!(counts.iter().sum::<usize>(), config.num_hidden_layers);
        let (graph, plan, placement) = split(config, counts, head, top1);
        let stages = counts.len();
        assert_eq!(plan.ranks.len(), stages);

        // Every op runs on exactly one band: the one owning its layer (input
        // op on band 0, head ops on the output band).
        let mut owner = vec![None; graph.ops().len()];
        for rank in &plan.ranks {
            for item in &rank.items {
                if let RankItem::Op(op) = item {
                    assert!(
                        owner[op.0 as usize].replace(rank.device).is_none(),
                        "op {} placed twice",
                        op.0
                    );
                }
            }
        }
        for (index, decl) in graph.ops().iter().enumerate() {
            let stage = placement.stage_of_layer(decl.layer.unwrap());
            assert_eq!(owner[index], Some(stage), "op {index} {:?}", decl.kind);
        }
        assert_eq!(owner[0], Some(0), "input op on the input band");
        assert_eq!(
            owner[graph.ops().len() - 1],
            Some(stages - 1),
            "last op on the output band"
        );

        // Exactly one BandXfer of the streams per edge, nothing else.
        assert_eq!(plan.collectives.len(), stages - 1);
        for (edge, collective) in plan.collectives.iter().enumerate() {
            assert_eq!(
                collective.kind,
                CollectiveKind::BandXfer {
                    src: edge,
                    dst: edge + 1
                }
            );
            assert_eq!(collective.operand, QWEN4_STREAMS_RESOURCE);
            assert_eq!(collective.group, vec![edge, edge + 1]);
            let producer = &graph.ops()[collective.producer.0 as usize];
            assert_eq!(producer.kind, OpKind::HyperWrite);
            assert_eq!(producer.layer, Some(placement.band(edge).end - 1));
        }

        // Rank programs: receive, run the band's ops, publish.
        for rank in &plan.ranks {
            let stage = rank.device;
            let scope = Qwen4BandScope {
                band: placement.band(stage),
                input: stage == 0,
                output: stage + 1 == stages,
            };
            let ops: Vec<OpId> = rank
                .items
                .iter()
                .filter_map(|item| match item {
                    RankItem::Op(op) => Some(*op),
                    RankItem::Collective(_) => None,
                })
                .collect();
            assert_eq!(ops, qwen4_rank_op_ids(&graph, &scope), "stage {stage}");
            let collectives: Vec<usize> = rank
                .items
                .iter()
                .enumerate()
                .filter(|(_, item)| matches!(item, RankItem::Collective(_)))
                .map(|(position, _)| position)
                .collect();
            let expected = usize::from(stage > 0) + usize::from(stage + 1 < stages);
            assert_eq!(collectives.len(), expected, "stage {stage}");
            if stage > 0 {
                assert_eq!(collectives[0], 0, "receive precedes the band's ops");
            }
            if stage + 1 < stages {
                assert_eq!(
                    *collectives.last().unwrap(),
                    rank.items.len() - 1,
                    "publish follows the band's ops"
                );
            }
        }
    }

    #[test]
    fn pp2_even_split_places_every_op_once_with_one_streams_edge() {
        assert_split(&[24, 24], true, true);
        assert_split(&[24, 24], false, false);
    }

    #[test]
    fn pp6_uneven_split_places_every_op_once_with_streams_edges() {
        assert_split(&[9, 8, 8, 8, 8, 7], true, true);
        assert_split(&[9, 8, 8, 8, 8, 7], true, false);
        assert_split(&[9, 8, 8, 8, 8, 7], false, false);
    }

    /// A dense profile's PP stage is one TP part: its declared FFN weights run
    /// locally, so the streams transfers stay the only collectives.
    #[test]
    fn dense_pp_split_keeps_only_streams_edges() {
        let ffn = Qwen4FfnConfig::Dense {
            intermediate_size: 8,
        };
        let config = crate::config::synthetic_test_config(ffn, 16, 4, false, false);
        for (head, top1) in [(true, true), (false, false)] {
            assert_split_config(&config, &[2, 2], head, top1);
            assert_split_config(&config, &[2, 1, 1], head, top1);
        }
    }
}

#[cfg(test)]
mod expert_iu4_binding_tests {
    /// The prefill constructor binds the expert IU4 capability only from the layer's binding
    /// (`Qwen4MoeBinding::expert_iu4`, `Some` solely for a generic-route layer verified
    /// symmetric) and never for an EP binding; it never invents a capability of its own.
    #[test]
    fn moe_prefill_constructor_binds_expert_iu4_only_from_the_binding_and_never_under_ep() {
        let src = include_str!("program.rs");
        let production = src.split(concat!("#[cfg", "(test)]")).next().unwrap();
        assert_eq!(production.matches("MoePrefillParams {").count(), 1);
        assert_eq!(production.matches(" expert_iu4:").count(), 2);
        assert_eq!(production.matches(" expert_iu4: None").count(), 0);
        assert!(production.contains(
            "expert_iu4: moe\n            .expert_iu4\n            .filter(|_| moe.row_gather.is_none() && moe.tile_exchange.is_none()),"
        ));
    }

    /// The sealed MoE declares its shared expert at the config's own (rank-local, under the
    /// trunk shard 384 / 256) shared width in BOTH protocols: the decode and the grouped
    /// prefill constructors read it from the program dims, and no constructor reads the routed
    /// expert width (what `Qwen4MoeBinding::intermediate` carried) for the shared expert -- the
    /// two coincide at 640 on one card only, and a call that disagrees with its route policy's
    /// shared width selects no grouped route.
    #[test]
    fn decode_and_prefill_bind_the_shared_expert_at_the_dims_shared_width() {
        let src = include_str!("program.rs");
        let production = src.split(concat!("#[cfg", "(test)]")).next().unwrap();
        assert_eq!(
            production
                .matches("intermediate: moe_dims.shared_intermediate,")
                .count(),
            2
        );
        assert!(!production.contains("moe.intermediate"));
        assert!(!production.contains("pub intermediate: usize,\n    pub experts_all_gate_up_mq4"));
    }
}

#[cfg(test)]
mod lm_head_tile_tests {
    use super::*;

    /// Qwen4 vocabulary the long-context KLD product head projects.
    const VOCAB: usize = 248_320;
    const LIMIT: u128 = i32::MAX as u128;

    fn plan(m: usize, rows: usize) -> Vec<(usize, usize)> {
        LmHeadTiles::new(m, rows).expect("plan").collect()
    }

    /// Contiguous, exact, in-order coverage of `0..rows` whose every tile's
    /// logical F32 output stays below the descriptor limit.
    fn assert_exact_safe(m: usize, rows: usize) {
        let tiles = plan(m, rows);
        let mut next = 0usize;
        for &(row, len) in &tiles {
            assert_eq!(row, next, "m={m} rows={rows}: tiles must be contiguous");
            assert!(len > 0, "m={m} rows={rows}: empty tile");
            assert!(
                len as u128 * m as u128 * 4 <= LIMIT,
                "m={m} rows={rows}: tile at row {row} of {len} rows writes {} bytes",
                len as u128 * m as u128 * 4
            );
            next = row + len;
        }
        assert_eq!(next, rows, "m={m} rows={rows}: tiles must cover every row");
    }

    #[test]
    fn long_context_chunks_are_covered_below_the_output_limit() {
        for rows in [2048usize, 4096, 4608, 6144, 8192] {
            assert_exact_safe(VOCAB, rows);
        }
    }

    #[test]
    fn ragged_row_counts_are_covered_exactly() {
        for rows in [
            1usize, 2, 255, 257, 2047, 2049, 4097, 4607, 6145, 8191, 8193, 10_000,
        ] {
            assert_exact_safe(VOCAB, rows);
        }
    }

    #[test]
    fn vocab_248320_projects_four_2048_row_tiles_at_8192() {
        assert_eq!(lm_head_tile_rows(VOCAB).unwrap(), 2048);
        assert_eq!(
            plan(VOCAB, 8192),
            vec![(0, 2048), (2048, 2048), (4096, 2048), (6144, 2048)]
        );
        // 2048 rows is exactly one tile: the small path keeps its one call.
        assert_eq!(plan(VOCAB, 2048), vec![(0, 2048)]);
        assert_eq!(
            plan(VOCAB, 4608),
            vec![(0, 2048), (2048, 2048), (4096, 512)]
        );
        assert_eq!(
            plan(VOCAB, 6144),
            vec![(0, 2048), (2048, 2048), (4096, 2048)]
        );
    }

    #[test]
    fn short_batches_keep_the_single_call() {
        for rows in [1usize, 8, 9, 96, 512, 2047, 2048] {
            let tiles = LmHeadTiles::new(VOCAB, rows).unwrap();
            assert!(tiles.tile_rows >= rows, "rows={rows} must not be sliced");
        }
    }

    #[test]
    fn tile_size_rounds_to_whole_256_row_tiles_when_it_can() {
        // 1_000_000 columns: 4 MB per row, 536 safe rows -> 512.
        assert_eq!(lm_head_tile_rows(1_000_000).unwrap(), 512);
        // Tiny vocabulary: far above one tile, still a multiple of 256 and safe.
        let tile = lm_head_tile_rows(1024).unwrap();
        assert_eq!(tile % LM_HEAD_TILE_ALIGN, 0);
        assert!(tile as u128 * 1024 * 4 <= LIMIT);
        assert!((tile + LM_HEAD_TILE_ALIGN) as u128 * 1024 * 4 > LIMIT);
        // Wide enough that fewer than 256 rows fit: the exact bound, positive.
        assert_eq!(lm_head_tile_rows(3_000_000).unwrap(), 178);
        assert_exact_safe(3_000_000, 1000);
        // The widest admissible row is a one-row tile.
        let widest = i32::MAX as usize / 4;
        assert_eq!(lm_head_tile_rows(widest).unwrap(), 1);
        assert_exact_safe(widest, 5);
    }

    #[test]
    fn impossibly_wide_rows_are_refused() {
        // One row alone is past the descriptor bound.
        assert!(lm_head_tile_rows(i32::MAX as usize / 4 + 1).is_err());
        assert!(LmHeadTiles::new(i32::MAX as usize, 8).is_err());
        // Width in bytes overflows usize.
        let error = lm_head_tile_rows(usize::MAX / 2).unwrap_err();
        assert!(format!("{error:?}").contains("overflows"), "{error:?}");
        assert!(lm_head_tile_rows(usize::MAX).is_err());
        assert!(lm_head_tile_rows(0).is_err());
    }

    #[test]
    fn offsets_past_four_gib_do_not_overflow() {
        let k = 2048usize;
        for rows in [4608usize, 8192, 16_384] {
            for (row, len) in plan(VOCAB, rows) {
                let (input, output) = lm_head_tile_offsets(row, k, VOCAB).unwrap();
                assert_eq!(input as u128, row as u128 * k as u128);
                assert_eq!(output as u128, row as u128 * VOCAB as u128);
                // The tile's end byte is exact in 64 bits too.
                let end = (output as u128 + len as u128 * VOCAB as u128) * 4;
                assert_eq!(end, (row + len) as u128 * VOCAB as u128 * 4);
            }
        }
        // Row 8192 of a 248320-wide head starts at 8.14 GB: past 4 GiB.
        let (_, output) = lm_head_tile_offsets(8192, k, VOCAB).unwrap();
        assert!(output as u128 * 4 > 1u128 << 32);
    }

    #[test]
    fn offset_arithmetic_overflow_is_an_error() {
        assert!(lm_head_tile_offsets(usize::MAX / 2, 4, 1).is_err());
        assert!(lm_head_tile_offsets(usize::MAX / 2, 1, 4).is_err());
        assert!(lm_head_tile_offsets(usize::MAX, 2, 1).is_err());
    }
}
