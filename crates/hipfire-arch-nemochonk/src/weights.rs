// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 tibcsi0407
// hipfire — see LICENSE and NOTICE in the project root.

//! NemoChonk HFQ weights: a pure load plan plus its GPU execution.

use std::collections::{HashMap, HashSet};

use crate::config::{FfnKind, MixerKind, NemochonkConfig};
use hipfire_runtime::hfq::HfqFile;
use hipfire_runtime::llama::WeightTensor;
use rdna_compute::{DType, Gpu, GpuTensor};

/// `Gpu::upload_raw_host_mapped` appends this much zeroed host-mapped tail.
pub(crate) const HOST_TAIL_PAD_BYTES: u64 = 1024 * 1024;

/// Stored payload type as the converter writes it into HFQ.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StoredType {
    Hfp4g32,
    Q8F16,
    Bf16,
    F32,
}

impl StoredType {
    pub fn quant_type(self) -> u8 {
        match self {
            Self::Hfp4g32 => 21,
            Self::Q8F16 => 3,
            Self::Bf16 => 16,
            Self::F32 => 2,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Hfp4g32 => "HFP4G32",
            Self::Q8F16 => "Q8F16",
            Self::Bf16 => "BF16",
            Self::F32 => "F32",
        }
    }
}

/// Map a stored HFQ `quant_type` to its GPU dtype.
pub(crate) fn dtype_from_qt(qt: u8) -> Result<DType, String> {
    match qt {
        3 => Ok(DType::Q8_0),
        16 => Ok(DType::BF16),
        21 => Ok(DType::HFP4G32),
        2 => Ok(DType::F32),
        other => Err(format!("nemochonk: unsupported quant type {other}")),
    }
}

/// Where one loaded tensor belongs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorRole {
    Embedding,
    FinalNorm,
    OutputHead,
    ReadoutLogit,
    MixerNorm,
    MixerReadLogit,
    MixerWriteLogit,
    MixerRetentionLogit,
    GdpALog,
    GdpDtBias,
    GdpKConv,
    GdpQConv,
    GdpVConv,
    GdpONorm,
    GdpWBeta,
    GdpWDecay,
    GdpWq,
    GdpWk,
    GdpWv,
    GdpWo,
    GdpWoGate,
    DsaWq,
    DsaWk,
    DsaWv,
    DsaWo,
    IndexerWk,
    IndexerWqB,
    IndexerWeightsProj,
    IndexerKNormWeight,
    IndexerKNormBias,
    IndexerQNormWeight,
    IndexerQNormBias,
    FfnNorm,
    FfnReadLogit,
    FfnWriteLogit,
    FfnRetentionLogit,
    DenseW1,
    DenseW2,
    ShortcutReadLogit,
    ShortcutPreNorm,
    RouterGate,
    RouterBias,
    RoutedNorm,
    RoutedDown,
    RoutedUp,
    SharedW1,
    SharedW2,
}

/// How execution uploads one non-expert tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorAction {
    RawBf16Embedding,
    RawBf16Weight { m: usize, k: usize },
    Q8Weight { m: usize, k: usize },
    WidenF32,
    F32Vector,
}

/// The two routed expert projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExpertProjection {
    W1,
    W2,
}

impl ExpertProjection {
    pub fn label(self) -> &'static str {
        match self {
            Self::W1 => "w1",
            Self::W2 => "w2",
        }
    }
}

/// One loaded non-expert tensor in load order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedTensor {
    pub name: String,
    pub quant_type: u8,
    pub stored: StoredType,
    pub shape: Vec<usize>,
    pub payload_bytes: u64,
    pub block: Option<usize>,
    pub role: TensorRole,
    pub action: TensorAction,
}

/// One expert tensor inside a blob plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedExpert {
    pub name: String,
    pub expert: usize,
    pub quant_type: u8,
    pub shape: Vec<usize>,
    pub payload_bytes: u64,
}

/// All experts of one layer/projection, uploaded as a single host-mapped blob.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedExpertBlob {
    pub block: usize,
    pub layer: usize,
    pub projection: ExpertProjection,
    pub m: usize,
    pub k: usize,
    pub stride_bytes: u64,
    pub experts: Vec<PlannedExpert>,
}

/// A single upload in the plan's load order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlanItem {
    Tensor(PlannedTensor),
    ExpertBlob(PlannedExpertBlob),
}

/// Loaded tensor counts per stored type.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StoredCounts {
    pub hfp4g32: usize,
    pub q8f16: usize,
    pub bf16: usize,
    pub f32: usize,
}

/// Pure result of validating an HFQ tensor list against the config.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadPlan {
    pub loaded_tensors: usize,
    pub skipped_mtp: usize,
    pub device_bytes: u64,
    pub host_blobs: usize,
    pub host_pad_bytes: u64,
    pub pointer_entries: usize,
    pub counts: StoredCounts,
    pub items: Vec<PlanItem>,
}

/// One tensor from the HFQ index, as the planner sees it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanEntry {
    pub name: String,
    pub quant_type: u8,
    pub shape: Vec<usize>,
    pub byte_size: u64,
}

/// Payload byte size implied by the stored type and shape.
pub fn stored_payload_bytes(stored: StoredType, shape: &[usize]) -> Result<u64, String> {
    let elems = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| "shape element count overflows".to_string())?;
    let bytes: u64 = match stored {
        StoredType::Q8F16 => elems
            .div_ceil(32)
            .checked_mul(34)
            .ok_or_else(|| "Q8F16 payload size overflows".to_string())?
            as u64,
        StoredType::Bf16 => elems
            .checked_mul(2)
            .ok_or_else(|| "BF16 payload size overflows".to_string())?
            as u64,
        StoredType::F32 => elems
            .checked_mul(4)
            .ok_or_else(|| "F32 payload size overflows".to_string())?
            as u64,
        StoredType::Hfp4g32 => {
            if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 {
                return Err(format!(
                    "HFP4G32 expects a non-empty [rows, cols] shape, got {shape:?}"
                ));
            }
            let row_bytes = 16u64
                .checked_add(
                    17u64
                        .checked_mul(shape[1].div_ceil(32) as u64)
                        .ok_or_else(|| "HFP4G32 row size overflows".to_string())?,
                )
                .ok_or_else(|| "HFP4G32 row size overflows".to_string())?;
            (shape[0] as u64)
                .checked_mul(row_bytes)
                .ok_or_else(|| "HFP4G32 payload size overflows".to_string())?
        }
    };
    Ok(bytes)
}

struct ExpectedExpert {
    block: usize,
    layer: usize,
    projection: ExpertProjection,
    expert: usize,
    m: usize,
    k: usize,
}

enum ExpectedKind {
    Tensor {
        block: Option<usize>,
        role: TensorRole,
        action: TensorAction,
    },
    Expert(ExpectedExpert),
}

struct ExpectedTensor {
    name: String,
    stored: StoredType,
    shape: Vec<usize>,
    kind: ExpectedKind,
}

fn expected_tensor(
    out: &mut Vec<ExpectedTensor>,
    name: String,
    stored: StoredType,
    shape: Vec<usize>,
    block: Option<usize>,
    role: TensorRole,
    action: TensorAction,
) {
    out.push(ExpectedTensor {
        name,
        stored,
        shape,
        kind: ExpectedKind::Tensor {
            block,
            role,
            action,
        },
    });
}

#[allow(clippy::too_many_arguments)]
fn expected_expert(
    out: &mut Vec<ExpectedTensor>,
    name: String,
    shape: Vec<usize>,
    block: usize,
    layer: usize,
    projection: ExpertProjection,
    expert: usize,
    m: usize,
    k: usize,
) {
    out.push(ExpectedTensor {
        name,
        stored: StoredType::Hfp4g32,
        shape,
        kind: ExpectedKind::Expert(ExpectedExpert {
            block,
            layer,
            projection,
            expert,
            m,
            k,
        }),
    });
}

fn widen(
    out: &mut Vec<ExpectedTensor>,
    name: String,
    shape: Vec<usize>,
    block: Option<usize>,
    role: TensorRole,
) {
    expected_tensor(
        out,
        name,
        StoredType::Bf16,
        shape,
        block,
        role,
        TensorAction::WidenF32,
    );
}

fn q8_weight(
    out: &mut Vec<ExpectedTensor>,
    name: String,
    shape: Vec<usize>,
    block: Option<usize>,
    role: TensorRole,
    m: usize,
    k: usize,
) {
    expected_tensor(
        out,
        name,
        StoredType::Q8F16,
        shape,
        block,
        role,
        TensorAction::Q8Weight { m, k },
    );
}

fn bf16_weight(
    out: &mut Vec<ExpectedTensor>,
    name: String,
    shape: Vec<usize>,
    block: Option<usize>,
    role: TensorRole,
    m: usize,
    k: usize,
) {
    expected_tensor(
        out,
        name,
        StoredType::Bf16,
        shape,
        block,
        role,
        TensorAction::RawBf16Weight { m, k },
    );
}

fn nres(cfg: &NemochonkConfig) -> usize {
    cfg.residual
        .wide_residual
        .as_ref()
        .map(|w| w.num_residuals)
        .unwrap_or(0)
}

struct IndexerNames {
    wk: String,
    wq_b: String,
    weights_proj: String,
    k_norm_weight: String,
    k_norm_bias: String,
    q_norm_weight: String,
    q_norm_bias: String,
}

fn indexer_names(prefix: &str) -> IndexerNames {
    IndexerNames {
        wk: format!("{prefix}attention.indexer.wk.weight"),
        wq_b: format!("{prefix}attention.indexer.wq_b.weight"),
        weights_proj: format!("{prefix}attention.indexer.weights_proj.weight"),
        k_norm_weight: format!("{prefix}attention.indexer.k_norm.weight"),
        k_norm_bias: format!("{prefix}attention.indexer.k_norm.bias"),
        q_norm_weight: format!("{prefix}attention.indexer.q_input_norm.weight"),
        q_norm_bias: format!("{prefix}attention.indexer.q_input_norm.bias"),
    }
}

fn expected_tensors(cfg: &NemochonkConfig) -> Vec<ExpectedTensor> {
    let dim = cfg.dim;
    let heads = cfg.n_heads;
    let hd = cfg.head_dim;
    let kv = cfg.n_kv_heads;
    let qk = cfg.gdp.n_qk_heads;
    let vh = cfg.gdp.n_v_heads;
    let qd = cfg.gdp.qk_head_dim;
    let vd = cfg.gdp.v_head_dim;
    let conv = cfg.gdp.conv_kernel_size;
    let hh = cfg.gdp.num_householder;
    let ne = cfg.moe.num_experts;
    let ed = cfg.moe.expert_latent_dim;
    let eh = cfg.moe.expert_hidden_dim;
    let nres = nres(cfg);
    let mut out = Vec::new();

    expected_tensor(
        &mut out,
        "tok_embeddings.weight".into(),
        StoredType::Bf16,
        vec![cfg.vocab_size, dim],
        None,
        TensorRole::Embedding,
        TensorAction::RawBf16Embedding,
    );
    widen(
        &mut out,
        "norm.weight".into(),
        vec![dim],
        None,
        TensorRole::FinalNorm,
    );
    q8_weight(
        &mut out,
        "output.weight".into(),
        vec![cfg.vocab_size, dim],
        None,
        TensorRole::OutputHead,
        cfg.vocab_size,
        dim,
    );
    widen(
        &mut out,
        "wide_residual_readout.read_logit".into(),
        vec![nres],
        None,
        TensorRole::ReadoutLogit,
    );

    for (bi, block) in cfg.blocks.iter().enumerate() {
        let p = format!("layers.{}.", block.mix);
        match block.mixer {
            MixerKind::Gdp => {
                let q_ch = qk * qd;
                let k_ch = hh * qk * qd;
                let v_ch = hh * vh * vd;
                widen(
                    &mut out,
                    format!("{p}attention.decay.A_log"),
                    vec![qk],
                    Some(bi),
                    TensorRole::GdpALog,
                );
                widen(
                    &mut out,
                    format!("{p}attention.decay.dt_bias"),
                    vec![qk],
                    Some(bi),
                    TensorRole::GdpDtBias,
                );
                widen(
                    &mut out,
                    format!("{p}attention.k_conv1d.weight"),
                    vec![k_ch, conv],
                    Some(bi),
                    TensorRole::GdpKConv,
                );
                widen(
                    &mut out,
                    format!("{p}attention.q_conv1d.weight"),
                    vec![q_ch, conv],
                    Some(bi),
                    TensorRole::GdpQConv,
                );
                widen(
                    &mut out,
                    format!("{p}attention.v_conv1d.weight"),
                    vec![v_ch, conv],
                    Some(bi),
                    TensorRole::GdpVConv,
                );
                widen(
                    &mut out,
                    format!("{p}attention.o_norm.weight"),
                    vec![vh * vd],
                    Some(bi),
                    TensorRole::GdpONorm,
                );
                bf16_weight(
                    &mut out,
                    format!("{p}attention.w_beta.weight"),
                    vec![hh * qk, dim],
                    Some(bi),
                    TensorRole::GdpWBeta,
                    hh * qk,
                    dim,
                );
                bf16_weight(
                    &mut out,
                    format!("{p}attention.w_decay.weight"),
                    vec![qk, dim],
                    Some(bi),
                    TensorRole::GdpWDecay,
                    qk,
                    dim,
                );
                q8_weight(
                    &mut out,
                    format!("{p}attention.wq.weight"),
                    vec![q_ch, dim],
                    Some(bi),
                    TensorRole::GdpWq,
                    q_ch,
                    dim,
                );
                q8_weight(
                    &mut out,
                    format!("{p}attention.wk.weight"),
                    vec![k_ch, dim],
                    Some(bi),
                    TensorRole::GdpWk,
                    k_ch,
                    dim,
                );
                q8_weight(
                    &mut out,
                    format!("{p}attention.wv.weight"),
                    vec![v_ch, dim],
                    Some(bi),
                    TensorRole::GdpWv,
                    v_ch,
                    dim,
                );
                q8_weight(
                    &mut out,
                    format!("{p}attention.wo.weight"),
                    vec![dim, vh * vd],
                    Some(bi),
                    TensorRole::GdpWo,
                    dim,
                    vh * vd,
                );
                q8_weight(
                    &mut out,
                    format!("{p}attention.wo_gate.weight"),
                    vec![vh * vd, dim],
                    Some(bi),
                    TensorRole::GdpWoGate,
                    vh * vd,
                    dim,
                );
                widen(
                    &mut out,
                    format!("{p}attention_norm.weight"),
                    vec![dim],
                    Some(bi),
                    TensorRole::MixerNorm,
                );
                widen(
                    &mut out,
                    format!("{p}attention_connection.reader.read_logit"),
                    vec![nres],
                    Some(bi),
                    TensorRole::MixerReadLogit,
                );
                widen(
                    &mut out,
                    format!("{p}attention_connection.writer.write_logit"),
                    vec![nres],
                    Some(bi),
                    TensorRole::MixerWriteLogit,
                );
                widen(
                    &mut out,
                    format!("{p}attention_connection.writer.discount.retention_logit"),
                    vec![nres],
                    Some(bi),
                    TensorRole::MixerRetentionLogit,
                );
            }
            MixerKind::Dsa => {
                q8_weight(
                    &mut out,
                    format!("{p}attention.wq.weight"),
                    vec![heads * hd, dim],
                    Some(bi),
                    TensorRole::DsaWq,
                    heads * hd,
                    dim,
                );
                q8_weight(
                    &mut out,
                    format!("{p}attention.wk.weight"),
                    vec![kv * hd, dim],
                    Some(bi),
                    TensorRole::DsaWk,
                    kv * hd,
                    dim,
                );
                q8_weight(
                    &mut out,
                    format!("{p}attention.wv.weight"),
                    vec![kv * hd, dim],
                    Some(bi),
                    TensorRole::DsaWv,
                    kv * hd,
                    dim,
                );
                q8_weight(
                    &mut out,
                    format!("{p}attention.wo.weight"),
                    vec![dim, heads * hd],
                    Some(bi),
                    TensorRole::DsaWo,
                    dim,
                    heads * hd,
                );
                widen(
                    &mut out,
                    format!("{p}attention_norm.weight"),
                    vec![dim],
                    Some(bi),
                    TensorRole::MixerNorm,
                );
                widen(
                    &mut out,
                    format!("{p}attention_connection.reader.read_logit"),
                    vec![nres],
                    Some(bi),
                    TensorRole::MixerReadLogit,
                );
                widen(
                    &mut out,
                    format!("{p}attention_connection.writer.write_logit"),
                    vec![nres],
                    Some(bi),
                    TensorRole::MixerWriteLogit,
                );
                widen(
                    &mut out,
                    format!("{p}attention_connection.writer.discount.retention_logit"),
                    vec![nres],
                    Some(bi),
                    TensorRole::MixerRetentionLogit,
                );
            }
        }
        match block.ffn {
            Some(FfnKind::Dense) => {
                let f = format!("layers.{}.", block.ffn_at.unwrap_or(block.mix));
                q8_weight(
                    &mut out,
                    format!("{f}ffn.ffn.w1.weight"),
                    vec![cfg.hidden_dim, dim],
                    Some(bi),
                    TensorRole::DenseW1,
                    cfg.hidden_dim,
                    dim,
                );
                q8_weight(
                    &mut out,
                    format!("{f}ffn.ffn.w2.weight"),
                    vec![dim, cfg.hidden_dim],
                    Some(bi),
                    TensorRole::DenseW2,
                    dim,
                    cfg.hidden_dim,
                );
                widen(
                    &mut out,
                    format!("{f}ffn_norm.weight"),
                    vec![dim],
                    Some(bi),
                    TensorRole::FfnNorm,
                );
                widen(
                    &mut out,
                    format!("{f}ffn_connection.reader.read_logit"),
                    vec![nres],
                    Some(bi),
                    TensorRole::FfnReadLogit,
                );
                widen(
                    &mut out,
                    format!("{f}ffn_connection.writer.write_logit"),
                    vec![nres],
                    Some(bi),
                    TensorRole::FfnWriteLogit,
                );
                widen(
                    &mut out,
                    format!("{f}ffn_connection.writer.discount.retention_logit"),
                    vec![nres],
                    Some(bi),
                    TensorRole::FfnRetentionLogit,
                );
            }
            Some(FfnKind::Moe) => {
                bf16_weight(
                    &mut out,
                    format!("{p}gate.weight"),
                    vec![ne, dim],
                    Some(bi),
                    TensorRole::RouterGate,
                    ne,
                    dim,
                );
                expected_tensor(
                    &mut out,
                    format!("{p}router_biases"),
                    StoredType::F32,
                    vec![ne],
                    Some(bi),
                    TensorRole::RouterBias,
                    TensorAction::F32Vector,
                );
                q8_weight(
                    &mut out,
                    format!("{p}routed_expert_down_proj.weight"),
                    vec![ed, dim],
                    Some(bi),
                    TensorRole::RoutedDown,
                    ed,
                    dim,
                );
                widen(
                    &mut out,
                    format!("{p}routed_expert_norm.weight"),
                    vec![ed],
                    Some(bi),
                    TensorRole::RoutedNorm,
                );
                q8_weight(
                    &mut out,
                    format!("{p}routed_expert_up_proj.weight"),
                    vec![dim, ed],
                    Some(bi),
                    TensorRole::RoutedUp,
                    dim,
                    ed,
                );
                q8_weight(
                    &mut out,
                    format!("{p}shared_experts.w1.weight"),
                    vec![eh, dim],
                    Some(bi),
                    TensorRole::SharedW1,
                    eh,
                    dim,
                );
                q8_weight(
                    &mut out,
                    format!("{p}shared_experts.w2.weight"),
                    vec![dim, eh],
                    Some(bi),
                    TensorRole::SharedW2,
                    dim,
                    eh,
                );
                widen(
                    &mut out,
                    format!("{p}shortcut_moe_pre_norm.weight"),
                    vec![dim],
                    Some(bi),
                    TensorRole::ShortcutPreNorm,
                );
                for e in 0..ne {
                    expected_expert(
                        &mut out,
                        format!("{p}experts.{e}.w1.weight"),
                        vec![eh, ed],
                        bi,
                        block.mix,
                        ExpertProjection::W1,
                        e,
                        eh,
                        ed,
                    );
                    expected_expert(
                        &mut out,
                        format!("{p}experts.{e}.w2.weight"),
                        vec![ed, eh],
                        bi,
                        block.mix,
                        ExpertProjection::W2,
                        e,
                        ed,
                        eh,
                    );
                }
                widen(
                    &mut out,
                    format!("{p}ffn_norm.weight"),
                    vec![dim],
                    Some(bi),
                    TensorRole::FfnNorm,
                );
                widen(
                    &mut out,
                    format!("{p}ffn_connection.reader.read_logit"),
                    vec![nres],
                    Some(bi),
                    TensorRole::FfnReadLogit,
                );
                widen(
                    &mut out,
                    format!("{p}ffn_connection.writer.write_logit"),
                    vec![nres],
                    Some(bi),
                    TensorRole::FfnWriteLogit,
                );
                widen(
                    &mut out,
                    format!("{p}ffn_connection.writer.discount.retention_logit"),
                    vec![nres],
                    Some(bi),
                    TensorRole::FfnRetentionLogit,
                );
                widen(
                    &mut out,
                    format!("{p}shortcut_moe_reader.read_logit"),
                    vec![nres],
                    Some(bi),
                    TensorRole::ShortcutReadLogit,
                );
            }
            None => {}
        }
    }
    out
}

fn expected_indexer_tensors(cfg: &NemochonkConfig) -> Vec<ExpectedTensor> {
    let dim = cfg.dim;
    let ih = cfg.dsa.n_heads;
    let id = cfg.dsa.head_dim;
    let mut out = Vec::new();
    for (bi, block) in cfg.blocks.iter().enumerate() {
        if block.mixer != MixerKind::Dsa {
            continue;
        }
        let prefix = format!("layers.{}.", block.mix);
        let names = indexer_names(&prefix);
        bf16_weight(
            &mut out,
            names.wk,
            vec![id, dim],
            Some(bi),
            TensorRole::IndexerWk,
            id,
            dim,
        );
        bf16_weight(
            &mut out,
            names.wq_b,
            vec![ih * id, dim],
            Some(bi),
            TensorRole::IndexerWqB,
            ih * id,
            dim,
        );
        bf16_weight(
            &mut out,
            names.weights_proj,
            vec![ih, dim],
            Some(bi),
            TensorRole::IndexerWeightsProj,
            ih,
            dim,
        );
        widen(
            &mut out,
            names.k_norm_weight,
            vec![id],
            Some(bi),
            TensorRole::IndexerKNormWeight,
        );
        widen(
            &mut out,
            names.k_norm_bias,
            vec![id],
            Some(bi),
            TensorRole::IndexerKNormBias,
        );
        widen(
            &mut out,
            names.q_norm_weight,
            vec![dim],
            Some(bi),
            TensorRole::IndexerQNormWeight,
        );
        widen(
            &mut out,
            names.q_norm_bias,
            vec![dim],
            Some(bi),
            TensorRole::IndexerQNormBias,
        );
    }
    out
}

/// The MTP root tensors keep their flat source names in the converted file.
const MTP_ROOT_NAMES: [&str; 4] = [
    "mtp_linear.weight",
    "mtp_norm.weight",
    "mtp_norm_e.weight",
    "mtp_norm_h.weight",
];

fn is_mtp_name(name: &str) -> bool {
    name.starts_with("mtp_layers.") || MTP_ROOT_NAMES.contains(&name)
}

fn tensor_error(exp: &ExpectedTensor, detail: String) -> String {
    match &exp.kind {
        ExpectedKind::Expert(x) => format!(
            "nemochonk: layer {} expert {} tensor {}: {detail}",
            x.layer, x.expert, exp.name
        ),
        ExpectedKind::Tensor { .. } => format!("nemochonk: tensor {}: {detail}", exp.name),
    }
}

/// Validate an HFQ tensor list against the config and produce the load plan.
pub fn plan_load(cfg: &NemochonkConfig, entries: &[PlanEntry]) -> Result<LoadPlan, String> {
    let mut expected = expected_tensors(cfg);
    let indexer_expected = expected_indexer_tensors(cfg);
    let indexer_names: HashSet<&str> = indexer_expected.iter().map(|t| t.name.as_str()).collect();
    let mut skipped_mtp = 0usize;
    let mut present_indexer: HashSet<&str> = HashSet::new();
    for entry in entries {
        if is_mtp_name(&entry.name) {
            skipped_mtp += 1;
            continue;
        }
        if indexer_names.contains(entry.name.as_str()) {
            present_indexer.insert(entry.name.as_str());
        }
    }
    if !indexer_expected.is_empty() && !present_indexer.is_empty() {
        if present_indexer.len() != indexer_expected.len() {
            let missing = indexer_expected
                .iter()
                .find(|t| !present_indexer.contains(t.name.as_str()))
                .expect("partial indexer has a missing tensor");
            return Err(tensor_error(missing, "missing tensor".into()));
        }
        expected.extend(indexer_expected);
    }
    let expected_by_name: HashMap<&str, &ExpectedTensor> =
        expected.iter().map(|t| (t.name.as_str(), t)).collect();
    let mut by_name: HashMap<&str, &PlanEntry> = HashMap::with_capacity(entries.len());

    for entry in entries {
        if is_mtp_name(&entry.name) {
            continue;
        }
        let Some(exp) = expected_by_name.get(entry.name.as_str()).copied() else {
            return Err(format!("nemochonk: unknown tensor {}", entry.name));
        };
        if by_name.contains_key(entry.name.as_str()) {
            return Err(tensor_error(exp, "duplicate tensor name".into()));
        }
        let want_qt = exp.stored.quant_type();
        if entry.quant_type != want_qt {
            return Err(tensor_error(
                exp,
                format!(
                    "quant type {} (qt {want_qt} expected {})",
                    entry.quant_type,
                    exp.stored.label()
                ),
            ));
        }
        if entry.shape != exp.shape {
            return Err(tensor_error(
                exp,
                format!("shape {:?} != expected {:?}", entry.shape, exp.shape),
            ));
        }
        let want_bytes =
            stored_payload_bytes(exp.stored, &exp.shape).map_err(|e| tensor_error(exp, e))?;
        // A synthetic header-only file carries zero-length payloads.
        if entry.byte_size != 0 && entry.byte_size != want_bytes {
            return Err(tensor_error(
                exp,
                format!(
                    "payload {} bytes != expected {} bytes",
                    entry.byte_size, want_bytes
                ),
            ));
        }
        by_name.insert(entry.name.as_str(), entry);
    }

    for exp in &expected {
        if !by_name.contains_key(exp.name.as_str()) {
            return Err(tensor_error(exp, "missing tensor".into()));
        }
    }

    // Every expert in one layer/projection must share type and length.
    let group_key = |x: &ExpectedExpert| (x.block, x.layer, x.projection);
    let mut groups: HashMap<(usize, usize, ExpertProjection), Vec<&ExpectedTensor>> =
        HashMap::new();
    for exp in &expected {
        if let ExpectedKind::Expert(x) = &exp.kind {
            groups.entry(group_key(x)).or_default().push(exp);
        }
    }
    let mut group_order: Vec<(usize, usize, ExpertProjection)> = Vec::new();
    for exp in &expected {
        if let ExpectedKind::Expert(x) = &exp.kind {
            let key = group_key(x);
            if !group_order.contains(&key) {
                group_order.push(key);
                let list = &groups[&key];
                let first_entry = by_name[list[0].name.as_str()];
                for exp in list.iter().skip(1) {
                    let entry = by_name[exp.name.as_str()];
                    if entry.quant_type != first_entry.quant_type
                        || entry.byte_size != first_entry.byte_size
                    {
                        return Err(tensor_error(
                            exp,
                            format!(
                                "expert differs from expert 0 (qt {}/{}, length {}/{})",
                                entry.quant_type,
                                first_entry.quant_type,
                                entry.byte_size,
                                first_entry.byte_size
                            ),
                        ));
                    }
                }
            }
        }
    }

    let mut counts = StoredCounts::default();
    let mut loaded_tensors = 0usize;
    let mut payload_bytes = 0u64;
    for exp in &expected {
        loaded_tensors += 1;
        match exp.stored {
            StoredType::Hfp4g32 => counts.hfp4g32 += 1,
            StoredType::Q8F16 => counts.q8f16 += 1,
            StoredType::Bf16 => counts.bf16 += 1,
            StoredType::F32 => counts.f32 += 1,
        }
        payload_bytes +=
            stored_payload_bytes(exp.stored, &exp.shape).map_err(|e| tensor_error(exp, e))?;
    }

    let mut items = Vec::with_capacity(expected.len());
    let mut emitted_groups: Vec<(usize, usize, ExpertProjection)> = Vec::new();
    let mut host_blobs = 0usize;
    let mut pointer_entries = 0usize;
    for exp in &expected {
        match &exp.kind {
            ExpectedKind::Tensor {
                block,
                role,
                action,
            } => {
                let entry = by_name[exp.name.as_str()];
                items.push(PlanItem::Tensor(PlannedTensor {
                    name: exp.name.clone(),
                    quant_type: entry.quant_type,
                    stored: exp.stored,
                    shape: exp.shape.clone(),
                    payload_bytes: stored_payload_bytes(exp.stored, &exp.shape)
                        .map_err(|e| tensor_error(exp, e))?,
                    block: *block,
                    role: *role,
                    action: *action,
                }));
            }
            ExpectedKind::Expert(x) => {
                let key = group_key(x);
                if emitted_groups.contains(&key) {
                    continue;
                }
                emitted_groups.push(key);
                let list = &groups[&key];
                let stride_bytes = stored_payload_bytes(exp.stored, &exp.shape)
                    .map_err(|e| tensor_error(exp, e))?;
                let mut experts = Vec::with_capacity(list.len());
                for group_exp in list {
                    let ExpectedKind::Expert(g) = &group_exp.kind else {
                        unreachable!();
                    };
                    let entry = by_name[group_exp.name.as_str()];
                    experts.push(PlannedExpert {
                        name: group_exp.name.clone(),
                        expert: g.expert,
                        quant_type: entry.quant_type,
                        shape: group_exp.shape.clone(),
                        payload_bytes: stored_payload_bytes(group_exp.stored, &group_exp.shape)
                            .map_err(|e| tensor_error(group_exp, e))?,
                    });
                }
                host_blobs += 1;
                pointer_entries += experts.len();
                items.push(PlanItem::ExpertBlob(PlannedExpertBlob {
                    block: x.block,
                    layer: x.layer,
                    projection: x.projection,
                    m: x.m,
                    k: x.k,
                    stride_bytes,
                    experts,
                }));
            }
        }
    }

    let host_pad_bytes = host_blobs as u64 * HOST_TAIL_PAD_BYTES;
    Ok(LoadPlan {
        loaded_tensors,
        skipped_mtp,
        device_bytes: payload_bytes,
        host_blobs,
        host_pad_bytes,
        pointer_entries,
        counts,
        items,
    })
}

#[cfg(test)]
pub(crate) fn config_entries(cfg: &NemochonkConfig) -> Vec<PlanEntry> {
    let dim = cfg.dim;
    let heads = cfg.n_heads;
    let hd = cfg.head_dim;
    let kv = cfg.n_kv_heads;
    let ne = cfg.moe.num_experts;
    let ed = cfg.moe.expert_latent_dim;
    let eh = cfg.moe.expert_hidden_dim;
    let ih = cfg.dsa.n_heads;
    let idim = cfg.dsa.head_dim;

    let mut out = Vec::new();
    let mut add = |name: String, stored: StoredType, shape: Vec<usize>| {
        let byte_size = stored_payload_bytes(stored, &shape).expect("test payload size");
        out.push(PlanEntry {
            name,
            quant_type: stored.quant_type(),
            shape,
            byte_size,
        });
    };

    for exp in expected_tensors(cfg) {
        add(exp.name, exp.stored, exp.shape);
    }
    for exp in expected_indexer_tensors(cfg) {
        add(exp.name, exp.stored, exp.shape);
    }
    if let Some(mtp) = &cfg.mtp {
        for index in 0..mtp.n_layers {
            let p = format!("mtp_layers.{index}.");
            let n = indexer_names(&p);
            add(n.k_norm_bias, StoredType::Bf16, vec![idim]);
            add(n.k_norm_weight, StoredType::Bf16, vec![idim]);
            add(n.q_norm_bias, StoredType::Bf16, vec![dim]);
            add(n.q_norm_weight, StoredType::Bf16, vec![dim]);
            add(n.weights_proj, StoredType::Bf16, vec![ih, dim]);
            add(n.wk, StoredType::Bf16, vec![idim, dim]);
            add(n.wq_b, StoredType::Bf16, vec![ih * idim, dim]);
            add(
                format!("{p}attention.wq.weight"),
                StoredType::Q8F16,
                vec![heads * hd, dim],
            );
            add(
                format!("{p}attention.wk.weight"),
                StoredType::Q8F16,
                vec![kv * hd, dim],
            );
            add(
                format!("{p}attention.wv.weight"),
                StoredType::Q8F16,
                vec![kv * hd, dim],
            );
            add(
                format!("{p}attention.wo.weight"),
                StoredType::Q8F16,
                vec![dim, heads * hd],
            );
            add(
                format!("{p}attention_norm.weight"),
                StoredType::Bf16,
                vec![dim],
            );
            add(format!("{p}gate.weight"), StoredType::Bf16, vec![ne, dim]);
            add(format!("{p}router_biases"), StoredType::F32, vec![ne]);
            add(
                format!("{p}routed_expert_down_proj.weight"),
                StoredType::Q8F16,
                vec![ed, dim],
            );
            add(
                format!("{p}routed_expert_norm.weight"),
                StoredType::Bf16,
                vec![ed],
            );
            add(
                format!("{p}routed_expert_up_proj.weight"),
                StoredType::Q8F16,
                vec![dim, ed],
            );
            add(
                format!("{p}shared_experts.w1.weight"),
                StoredType::Q8F16,
                vec![eh, dim],
            );
            add(
                format!("{p}shared_experts.w2.weight"),
                StoredType::Q8F16,
                vec![dim, eh],
            );
            add(
                format!("{p}shortcut_moe_pre_norm.weight"),
                StoredType::Bf16,
                vec![dim],
            );
            for e in 0..ne {
                add(
                    format!("{p}experts.{e}.w1.weight"),
                    StoredType::Hfp4g32,
                    vec![eh, ed],
                );
                add(
                    format!("{p}experts.{e}.w2.weight"),
                    StoredType::Hfp4g32,
                    vec![ed, eh],
                );
            }
            add(format!("{p}ffn_norm.weight"), StoredType::Bf16, vec![dim]);
        }
        add(
            "mtp_linear.weight".into(),
            StoredType::Q8F16,
            vec![dim, 2 * dim],
        );
        add("mtp_norm.weight".into(), StoredType::Bf16, vec![dim]);
        add("mtp_norm_e.weight".into(), StoredType::Bf16, vec![dim]);
        add("mtp_norm_h.weight".into(), StoredType::Bf16, vec![dim]);
    }
    out
}

/// GDP linear-attention mixer weights.
pub struct GdpWeights {
    pub wq: WeightTensor,
    pub wk: WeightTensor,
    pub wv: WeightTensor,
    pub wo: WeightTensor,
    pub wo_gate: WeightTensor,
    pub w_decay: WeightTensor,
    pub w_beta: WeightTensor,
    pub q_conv: GpuTensor,
    pub k_conv: GpuTensor,
    pub v_conv: GpuTensor,
    pub a_log: GpuTensor,
    pub dt_bias: GpuTensor,
    pub o_norm: GpuTensor,
}

/// Sparse-attention indexer weights.
pub struct IndexerWeights {
    pub wk: WeightTensor,
    pub wq_b: WeightTensor,
    pub weights_proj: WeightTensor,
    pub k_norm_weight: GpuTensor,
    pub k_norm_bias: GpuTensor,
    pub q_norm_weight: GpuTensor,
    pub q_norm_bias: GpuTensor,
}

/// Dense MQA NoPE sparse-attention mixer weights.
pub struct DsaWeights {
    pub wq: WeightTensor,
    pub wk: WeightTensor,
    pub wv: WeightTensor,
    pub wo: WeightTensor,
    pub indexer: Option<IndexerWeights>,
}

// One value per layer; boxing would buy nothing.
#[allow(clippy::large_enum_variant)]
pub enum MixerWeights {
    Gdp(GdpWeights),
    Dsa(DsaWeights),
}

/// Three connection read/write/retention logits.
pub struct ConnectionLogits {
    pub read: GpuTensor,
    pub write: GpuTensor,
    pub retention: GpuTensor,
}

pub struct DenseFfnWeights {
    pub w1: WeightTensor,
    pub w2: WeightTensor,
}

/// Routed expert views into the host-mapped projection blobs.
pub struct RoutedExperts {
    pub w1: Vec<WeightTensor>,
    pub w2: Vec<WeightTensor>,
    pub w1_ptrs: GpuTensor,
    pub w2_ptrs: GpuTensor,
}

pub struct MoeFfnWeights {
    pub router_gate: WeightTensor,
    pub router_bias: GpuTensor,
    pub routed_norm: GpuTensor,
    pub routed_down: WeightTensor,
    pub routed_up: WeightTensor,
    pub shared_w1: WeightTensor,
    pub shared_w2: WeightTensor,
    pub experts: RoutedExperts,
}

#[allow(clippy::large_enum_variant)]
pub enum FfnWeights {
    Dense(DenseFfnWeights),
    Moe(MoeFfnWeights),
}

pub struct BlockWeights {
    pub mixer: MixerWeights,
    pub mixer_norm: GpuTensor,
    pub mixer_connection: ConnectionLogits,
    pub shortcut_read_logit: Option<GpuTensor>,
    pub shortcut_pre_norm: Option<GpuTensor>,
    pub ffn_norm: Option<GpuTensor>,
    pub ffn_connection: Option<ConnectionLogits>,
    pub ffn: Option<FfnWeights>,
}

/// All GPU-resident NemoChonk weights. Expert views borrow `host_blobs`.
pub struct NemochonkWeights {
    pub tok_embeddings: GpuTensor,
    pub final_norm: GpuTensor,
    pub output: WeightTensor,
    pub readout_logit: GpuTensor,
    pub blocks: Vec<BlockWeights>,
    pub host_blobs: Vec<GpuTensor>,
}

fn free_tensor(gpu: &mut rdna_compute::Gpu, tensor: GpuTensor) {
    let _ = gpu.free_tensor(tensor);
}

fn free_optional(gpu: &mut rdna_compute::Gpu, tensor: Option<GpuTensor>) {
    if let Some(tensor) = tensor {
        free_tensor(gpu, tensor);
    }
}

impl ConnectionLogits {
    pub fn free_gpu(self, gpu: &mut rdna_compute::Gpu) {
        free_tensor(gpu, self.read);
        free_tensor(gpu, self.write);
        free_tensor(gpu, self.retention);
    }
}

impl GdpWeights {
    pub fn free_gpu(self, gpu: &mut rdna_compute::Gpu) {
        for w in [
            self.wq,
            self.wk,
            self.wv,
            self.wo,
            self.wo_gate,
            self.w_decay,
            self.w_beta,
        ] {
            w.free_all(gpu);
        }
        for t in [
            self.q_conv,
            self.k_conv,
            self.v_conv,
            self.a_log,
            self.dt_bias,
            self.o_norm,
        ] {
            free_tensor(gpu, t);
        }
    }
}

impl DsaWeights {
    pub fn free_gpu(self, gpu: &mut rdna_compute::Gpu) {
        self.wq.free_all(gpu);
        self.wk.free_all(gpu);
        self.wv.free_all(gpu);
        self.wo.free_all(gpu);
        if let Some(indexer) = self.indexer {
            indexer.free_gpu(gpu);
        }
    }
}

impl IndexerWeights {
    pub fn free_gpu(self, gpu: &mut rdna_compute::Gpu) {
        for w in [self.wk, self.wq_b, self.weights_proj] {
            w.free_all(gpu);
        }
        for t in [
            self.k_norm_weight,
            self.k_norm_bias,
            self.q_norm_weight,
            self.q_norm_bias,
        ] {
            free_tensor(gpu, t);
        }
    }
}

impl MixerWeights {
    pub fn free_gpu(self, gpu: &mut rdna_compute::Gpu) {
        match self {
            Self::Gdp(w) => w.free_gpu(gpu),
            Self::Dsa(w) => w.free_gpu(gpu),
        }
    }
}

impl DenseFfnWeights {
    pub fn free_gpu(self, gpu: &mut rdna_compute::Gpu) {
        self.w1.free_all(gpu);
        self.w2.free_all(gpu);
    }
}

impl MoeFfnWeights {
    pub fn free_gpu(self, gpu: &mut rdna_compute::Gpu) {
        for w in [
            self.router_gate,
            self.routed_down,
            self.routed_up,
            self.shared_w1,
            self.shared_w2,
        ] {
            w.free_all(gpu);
        }
        free_tensor(gpu, self.router_bias);
        free_tensor(gpu, self.routed_norm);
        free_tensor(gpu, self.experts.w1_ptrs);
        free_tensor(gpu, self.experts.w2_ptrs);
        // Expert views are borrowed byte_views of host_blobs; only the blobs
        // are freed, by `NemochonkWeights::free_gpu`.
        drop(self.experts.w1);
        drop(self.experts.w2);
    }
}

impl FfnWeights {
    pub fn free_gpu(self, gpu: &mut rdna_compute::Gpu) {
        match self {
            Self::Dense(w) => w.free_gpu(gpu),
            Self::Moe(w) => w.free_gpu(gpu),
        }
    }
}

impl BlockWeights {
    pub fn free_gpu(self, gpu: &mut rdna_compute::Gpu) {
        self.mixer.free_gpu(gpu);
        free_tensor(gpu, self.mixer_norm);
        self.mixer_connection.free_gpu(gpu);
        free_optional(gpu, self.shortcut_read_logit);
        free_optional(gpu, self.shortcut_pre_norm);
        free_optional(gpu, self.ffn_norm);
        if let Some(c) = self.ffn_connection {
            c.free_gpu(gpu);
        }
        if let Some(ffn) = self.ffn {
            ffn.free_gpu(gpu);
        }
    }
}

impl NemochonkWeights {
    /// Whether the sparse-attention indexer weights were loaded.
    pub fn has_index(&self) -> bool {
        self.blocks.iter().any(|block| {
            matches!(
                &block.mixer,
                MixerWeights::Dsa(dsa) if dsa.indexer.is_some()
            )
        })
    }

    /// Execute the load plan against an HFQ file, producing GPU-resident
    /// weights. Every failure frees whatever was already uploaded.
    pub fn load(hfq: &mut HfqFile, cfg: &NemochonkConfig, gpu: &mut Gpu) -> Result<Self, String> {
        let entries: Vec<PlanEntry> = hfq
            .tensors()
            .iter()
            .map(|t| PlanEntry {
                name: t.name.clone(),
                quant_type: t.quant_type,
                shape: t.shape.iter().map(|&d| d as usize).collect(),
                byte_size: t.data_size as u64,
            })
            .collect();
        let plan = plan_load(cfg, &entries)?;
        let has_indexer = plan.items.iter().any(|item| {
            matches!(
                item,
                PlanItem::Tensor(t) if matches!(t.role, TensorRole::IndexerWk)
            )
        });
        let mut store = LoadedStore::default();
        if let Err(err) = execute_plan(hfq, gpu, &plan, &mut store) {
            store.free_gpu(gpu);
            return Err(err);
        }

        let tok_embeddings = store.take_raw("tok_embeddings.weight");
        let final_norm = store.take_f32("norm.weight");
        let output = store.take_weight("output.weight");
        let readout_logit = store.take_f32("wide_residual_readout.read_logit");

        let mut blocks = Vec::with_capacity(cfg.blocks.len());
        let mut host_blobs = Vec::with_capacity(plan.host_blobs);
        for (bi, block) in cfg.blocks.iter().enumerate() {
            let p = format!("layers.{}.", block.mix);
            let mixer = match block.mixer {
                MixerKind::Gdp => MixerWeights::Gdp(GdpWeights {
                    wq: store.take_weight(&format!("{p}attention.wq.weight")),
                    wk: store.take_weight(&format!("{p}attention.wk.weight")),
                    wv: store.take_weight(&format!("{p}attention.wv.weight")),
                    wo: store.take_weight(&format!("{p}attention.wo.weight")),
                    wo_gate: store.take_weight(&format!("{p}attention.wo_gate.weight")),
                    w_decay: store.take_weight(&format!("{p}attention.w_decay.weight")),
                    w_beta: store.take_weight(&format!("{p}attention.w_beta.weight")),
                    q_conv: store.take_f32(&format!("{p}attention.q_conv1d.weight")),
                    k_conv: store.take_f32(&format!("{p}attention.k_conv1d.weight")),
                    v_conv: store.take_f32(&format!("{p}attention.v_conv1d.weight")),
                    a_log: store.take_f32(&format!("{p}attention.decay.A_log")),
                    dt_bias: store.take_f32(&format!("{p}attention.decay.dt_bias")),
                    o_norm: store.take_f32(&format!("{p}attention.o_norm.weight")),
                }),
                MixerKind::Dsa => {
                    let names = indexer_names(&p);
                    let indexer = if has_indexer {
                        Some(IndexerWeights {
                            wk: store.take_weight(&names.wk),
                            wq_b: store.take_weight(&names.wq_b),
                            weights_proj: store.take_weight(&names.weights_proj),
                            k_norm_weight: store.take_f32(&names.k_norm_weight),
                            k_norm_bias: store.take_f32(&names.k_norm_bias),
                            q_norm_weight: store.take_f32(&names.q_norm_weight),
                            q_norm_bias: store.take_f32(&names.q_norm_bias),
                        })
                    } else {
                        None
                    };
                    MixerWeights::Dsa(DsaWeights {
                        wq: store.take_weight(&format!("{p}attention.wq.weight")),
                        wk: store.take_weight(&format!("{p}attention.wk.weight")),
                        wv: store.take_weight(&format!("{p}attention.wv.weight")),
                        wo: store.take_weight(&format!("{p}attention.wo.weight")),
                        indexer,
                    })
                }
            };
            let mixer_norm = store.take_f32(&format!("{p}attention_norm.weight"));
            let mixer_connection = ConnectionLogits {
                read: store.take_f32(&format!("{p}attention_connection.reader.read_logit")),
                write: store.take_f32(&format!("{p}attention_connection.writer.write_logit")),
                retention: store.take_f32(&format!(
                    "{p}attention_connection.writer.discount.retention_logit"
                )),
            };
            let (shortcut_read_logit, shortcut_pre_norm, ffn_norm, ffn_connection, ffn) =
                match block.ffn {
                    Some(FfnKind::Dense) => {
                        let f = format!("layers.{}.", block.ffn_at.unwrap_or(block.mix));
                        let ffn = FfnWeights::Dense(DenseFfnWeights {
                            w1: store.take_weight(&format!("{f}ffn.ffn.w1.weight")),
                            w2: store.take_weight(&format!("{f}ffn.ffn.w2.weight")),
                        });
                        let ffn_norm = Some(store.take_f32(&format!("{f}ffn_norm.weight")));
                        let ffn_connection = Some(ConnectionLogits {
                            read: store.take_f32(&format!("{f}ffn_connection.reader.read_logit")),
                            write: store.take_f32(&format!("{f}ffn_connection.writer.write_logit")),
                            retention: store.take_f32(&format!(
                                "{f}ffn_connection.writer.discount.retention_logit"
                            )),
                        });
                        (None, None, ffn_norm, ffn_connection, Some(ffn))
                    }
                    Some(FfnKind::Moe) => {
                        let w1_blob = store
                            .blobs
                            .remove(&(bi, ExpertProjection::W1))
                            .expect("nemochonk: planned W1 expert blob missing");
                        let w2_blob = store
                            .blobs
                            .remove(&(bi, ExpertProjection::W2))
                            .expect("nemochonk: planned W2 expert blob missing");
                        let experts = RoutedExperts {
                            w1: w1_blob.views,
                            w2: w2_blob.views,
                            w1_ptrs: w1_blob.ptrs,
                            w2_ptrs: w2_blob.ptrs,
                        };
                        host_blobs.push(w1_blob.owner);
                        host_blobs.push(w2_blob.owner);
                        let ffn = FfnWeights::Moe(MoeFfnWeights {
                            router_gate: store.take_weight(&format!("{p}gate.weight")),
                            router_bias: store.take_f32(&format!("{p}router_biases")),
                            routed_norm: store.take_f32(&format!("{p}routed_expert_norm.weight")),
                            routed_down: store
                                .take_weight(&format!("{p}routed_expert_down_proj.weight")),
                            routed_up: store
                                .take_weight(&format!("{p}routed_expert_up_proj.weight")),
                            shared_w1: store.take_weight(&format!("{p}shared_experts.w1.weight")),
                            shared_w2: store.take_weight(&format!("{p}shared_experts.w2.weight")),
                            experts,
                        });
                        let shortcut_pre_norm =
                            Some(store.take_f32(&format!("{p}shortcut_moe_pre_norm.weight")));
                        let shortcut_read_logit =
                            Some(store.take_f32(&format!("{p}shortcut_moe_reader.read_logit")));
                        let ffn_norm = Some(store.take_f32(&format!("{p}ffn_norm.weight")));
                        let ffn_connection = Some(ConnectionLogits {
                            read: store.take_f32(&format!("{p}ffn_connection.reader.read_logit")),
                            write: store.take_f32(&format!("{p}ffn_connection.writer.write_logit")),
                            retention: store.take_f32(&format!(
                                "{p}ffn_connection.writer.discount.retention_logit"
                            )),
                        });
                        (
                            shortcut_read_logit,
                            shortcut_pre_norm,
                            ffn_norm,
                            ffn_connection,
                            Some(ffn),
                        )
                    }
                    None => (None, None, None, None, None),
                };
            blocks.push(BlockWeights {
                mixer,
                mixer_norm,
                mixer_connection,
                shortcut_read_logit,
                shortcut_pre_norm,
                ffn_norm,
                ffn_connection,
                ffn,
            });
        }
        debug_assert!(store.tensors.is_empty());
        debug_assert!(store.blobs.is_empty());
        Ok(Self {
            tok_embeddings,
            final_norm,
            output,
            readout_logit,
            blocks,
            host_blobs,
        })
    }

    /// Free every owned buffer once. Expert views are borrowed and only the
    /// host-mapped blobs are freed.
    pub fn free_gpu(self, gpu: &mut rdna_compute::Gpu) {
        let Self {
            tok_embeddings,
            final_norm,
            output,
            readout_logit,
            blocks,
            host_blobs,
        } = self;
        free_tensor(gpu, tok_embeddings);
        free_tensor(gpu, final_norm);
        output.free_all(gpu);
        free_tensor(gpu, readout_logit);
        for block in blocks {
            block.free_gpu(gpu);
        }
        for blob in host_blobs {
            free_tensor(gpu, blob);
        }
    }
}

fn read_tensor(hfq: &HfqFile, name: &str) -> Result<(u8, Vec<u8>), String> {
    let (info, data) = hfq
        .tensor_data_vec(name)
        .ok_or_else(|| format!("nemochonk: tensor not found in HFQ: {name}"))?;
    Ok((info.quant_type, data))
}

fn weight_tensor(buf: GpuTensor, gpu_dtype: DType, m: usize, k: usize) -> WeightTensor {
    WeightTensor {
        buf,
        gpu_dtype,
        m,
        k,
        row_stride: 0,
        awq_scale: None,
        lloyd_lut_e4m3: None,
        lloyd_lut_f16: None,
        lloyd_lut_c16: None,
    }
}

fn expert_view(
    owner: &GpuTensor,
    offset: usize,
    stride: usize,
    m: usize,
    k: usize,
) -> WeightTensor {
    let view = owner.buf.byte_view(offset, stride);
    weight_tensor(
        GpuTensor {
            buf: view,
            shape: vec![stride],
            dtype: DType::Raw,
        },
        DType::HFP4G32,
        m,
        k,
    )
}

fn upload_ptr_table(gpu: &mut Gpu, views: &[WeightTensor]) -> Result<GpuTensor, String> {
    let mut bytes = Vec::with_capacity(views.len() * 8);
    for view in views {
        bytes.extend_from_slice(&(view.buf.buf.as_ptr() as u64).to_le_bytes());
    }
    let table = gpu
        .alloc_tensor(&[2 * views.len()], DType::F32)
        .map_err(|e| format!("nemochonk: alloc expert pointer table: {e:?}"))?;
    if let Err(e) = gpu.hip.memcpy_htod(&table.buf, &bytes) {
        let _ = gpu.free_tensor(table);
        return Err(format!("nemochonk: upload expert pointer table: {e:?}"));
    }
    Ok(table)
}

#[allow(clippy::large_enum_variant)]
enum LoadedTensor {
    F32(GpuTensor),
    Raw(GpuTensor),
    Weight(WeightTensor),
}

struct LoadedBlob {
    owner: GpuTensor,
    views: Vec<WeightTensor>,
    ptrs: GpuTensor,
}

#[derive(Default)]
struct LoadedStore {
    tensors: HashMap<String, LoadedTensor>,
    blobs: HashMap<(usize, ExpertProjection), LoadedBlob>,
}

impl LoadedStore {
    fn free_gpu(&mut self, gpu: &mut Gpu) {
        for (_, tensor) in self.tensors.drain() {
            match tensor {
                LoadedTensor::F32(t) | LoadedTensor::Raw(t) => {
                    let _ = gpu.free_tensor(t);
                }
                LoadedTensor::Weight(w) => w.free_all(gpu),
            }
        }
        for (_, blob) in self.blobs.drain() {
            let _ = gpu.free_tensor(blob.ptrs);
            drop(blob.views);
            let _ = gpu.free_tensor(blob.owner);
        }
    }

    fn take_f32(&mut self, name: &str) -> GpuTensor {
        match self.tensors.remove(name) {
            Some(LoadedTensor::F32(t)) => t,
            _ => panic!("nemochonk: plan missing F32 tensor {name}"),
        }
    }

    fn take_raw(&mut self, name: &str) -> GpuTensor {
        match self.tensors.remove(name) {
            Some(LoadedTensor::Raw(t)) => t,
            _ => panic!("nemochonk: plan missing raw tensor {name}"),
        }
    }

    fn take_weight(&mut self, name: &str) -> WeightTensor {
        match self.tensors.remove(name) {
            Some(LoadedTensor::Weight(w)) => w,
            _ => panic!("nemochonk: plan missing weight tensor {name}"),
        }
    }
}

fn upload_tensor(
    hfq: &HfqFile,
    gpu: &mut Gpu,
    item: &PlannedTensor,
) -> Result<LoadedTensor, String> {
    let (qt, data) = read_tensor(hfq, &item.name)?;
    if qt != item.quant_type {
        return Err(format!(
            "nemochonk: tensor {}: HFQ quant type {} != planned {}",
            item.name, qt, item.quant_type
        ));
    }
    if data.len() as u64 != item.payload_bytes {
        return Err(format!(
            "nemochonk: tensor {}: payload {} bytes != planned {}",
            item.name,
            data.len(),
            item.payload_bytes
        ));
    }
    let stored_dtype = dtype_from_qt(item.quant_type)?;
    let upload_err = |e: rdna_compute::HipError, what: &str| {
        format!("nemochonk: tensor {}: {what}: {e:?}", item.name)
    };
    match item.action {
        TensorAction::RawBf16Embedding => {
            let mut tensor = gpu
                .upload_raw(&data, &item.shape)
                .map_err(|e| upload_err(e, "upload embed"))?;
            tensor.dtype = stored_dtype;
            Ok(LoadedTensor::Raw(tensor))
        }
        TensorAction::RawBf16Weight { m, k } => {
            let buf = gpu
                .upload_raw(&data, &[data.len()])
                .map_err(|e| upload_err(e, "upload BF16 weight"))?;
            Ok(LoadedTensor::Weight(weight_tensor(buf, stored_dtype, m, k)))
        }
        TensorAction::Q8Weight { m, k } => {
            let buf = gpu
                .upload_raw(&data, &[data.len()])
                .map_err(|e| upload_err(e, "upload Q8 weight"))?;
            Ok(LoadedTensor::Weight(weight_tensor(buf, stored_dtype, m, k)))
        }
        TensorAction::WidenF32 => {
            if data.len() % 2 != 0 {
                return Err(format!(
                    "nemochonk: tensor {}: BF16 payload {} not 2-aligned",
                    item.name,
                    data.len()
                ));
            }
            let values: Vec<f32> = data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f32::from_bits((u16::from_le_bytes(*c) as u32) << 16))
                .collect();
            let tensor = gpu
                .upload_f32(&values, &item.shape)
                .map_err(|e| upload_err(e, "upload widened F32"))?;
            Ok(LoadedTensor::F32(tensor))
        }
        TensorAction::F32Vector => {
            if data.len() % 4 != 0 {
                return Err(format!(
                    "nemochonk: tensor {}: F32 payload {} not 4-aligned",
                    item.name,
                    data.len()
                ));
            }
            let values: Vec<f32> = data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            let tensor = gpu
                .upload_f32(&values, &item.shape)
                .map_err(|e| upload_err(e, "upload F32 vector"))?;
            Ok(LoadedTensor::F32(tensor))
        }
    }
}

fn upload_expert_blob(
    hfq: &HfqFile,
    gpu: &mut Gpu,
    blob: &PlannedExpertBlob,
) -> Result<LoadedBlob, String> {
    let stride = usize::try_from(blob.stride_bytes)
        .map_err(|_| format!("nemochonk: layer {} expert stride overflows", blob.layer))?;
    let capacity = stride
        .checked_mul(blob.experts.len())
        .ok_or_else(|| format!("nemochonk: layer {} expert blob size overflows", blob.layer))?;
    let mut payload = Vec::with_capacity(capacity);
    for (index, expert) in blob.experts.iter().enumerate() {
        if expert.expert != index {
            return Err(format!(
                "nemochonk: layer {} {}: expert order {} at index {index} ({})",
                blob.layer,
                blob.projection.label(),
                expert.expert,
                expert.name
            ));
        }
        let (qt, data) = read_tensor(hfq, &expert.name)?;
        if qt != expert.quant_type {
            return Err(format!(
                "nemochonk: layer {} expert {} tensor {}: HFQ quant type {} != planned {}",
                blob.layer, expert.expert, expert.name, qt, expert.quant_type
            ));
        }
        if data.len() as u64 != expert.payload_bytes {
            return Err(format!(
                "nemochonk: layer {} expert {} tensor {}: payload {} bytes != planned {}",
                blob.layer,
                expert.expert,
                expert.name,
                data.len(),
                expert.payload_bytes
            ));
        }
        payload.extend_from_slice(&data);
    }
    if payload.len() != capacity {
        return Err(format!(
            "nemochonk: layer {} {}: blob {} bytes != planned {}",
            blob.layer,
            blob.projection.label(),
            payload.len(),
            capacity
        ));
    }
    let owner = gpu
        .upload_raw_host_mapped(&payload, &[payload.len()])
        .map_err(|e| {
            format!(
                "nemochonk: layer {} {}: upload host-mapped experts: {e:?}",
                blob.layer,
                blob.projection.label()
            )
        })?;
    drop(payload);
    let mut views = Vec::with_capacity(blob.experts.len());
    for index in 0..blob.experts.len() {
        views.push(expert_view(&owner, index * stride, stride, blob.m, blob.k));
    }
    let ptrs = match upload_ptr_table(gpu, &views) {
        Ok(table) => table,
        Err(e) => {
            let _ = gpu.free_tensor(owner);
            return Err(format!(
                "nemochonk: layer {} {}: {e}",
                blob.layer,
                blob.projection.label()
            ));
        }
    };
    Ok(LoadedBlob { owner, views, ptrs })
}

fn execute_plan(
    hfq: &HfqFile,
    gpu: &mut Gpu,
    plan: &LoadPlan,
    store: &mut LoadedStore,
) -> Result<(), String> {
    for item in &plan.items {
        match item {
            PlanItem::Tensor(tensor) => {
                let loaded = upload_tensor(hfq, gpu, tensor)?;
                store.tensors.insert(tensor.name.clone(), loaded);
            }
            PlanItem::ExpertBlob(blob) => {
                let loaded = upload_expert_blob(hfq, gpu, blob)?;
                store.blobs.insert((blob.block, blob.projection), loaded);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indexer_name_to_field_mapping() {
        let layer = "layers.5.";
        let base = "layers.5.attention.indexer.";
        let names = indexer_names(layer);
        assert_eq!(names.wk, format!("{base}wk.weight"));
        assert_eq!(names.wq_b, format!("{base}wq_b.weight"));
        assert_eq!(names.weights_proj, format!("{base}weights_proj.weight"));
        assert_eq!(names.k_norm_weight, format!("{base}k_norm.weight"));
        assert_eq!(names.k_norm_bias, format!("{base}k_norm.bias"));
        assert_eq!(names.q_norm_weight, format!("{base}q_input_norm.weight"));
        assert_eq!(names.q_norm_bias, format!("{base}q_input_norm.bias"));
    }

    #[test]
    fn indexer_expected_roles_match_names() {
        let cfg =
            NemochonkConfig::from_json(crate::config::NANO_PARAMS_JSON).expect("Nano config parse");
        let expected = expected_indexer_tensors(&cfg);
        assert_eq!(expected.len(), 56);
        for t in &expected {
            let ExpectedKind::Tensor { role, .. } = t.kind else {
                panic!("indexer tensor is not a plain tensor")
            };
            match role {
                TensorRole::IndexerKNormWeight => assert!(t.name.ends_with(".k_norm.weight")),
                TensorRole::IndexerKNormBias => assert!(t.name.ends_with(".k_norm.bias")),
                TensorRole::IndexerQNormWeight => {
                    assert!(t.name.ends_with(".q_input_norm.weight"))
                }
                TensorRole::IndexerQNormBias => assert!(t.name.ends_with(".q_input_norm.bias")),
                _ => {}
            }
        }
    }
}
