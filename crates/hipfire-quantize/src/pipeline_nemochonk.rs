// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 tibcsi0407
// hipfire — see LICENSE and NOTICE in the project root.

//! NemoChonk safetensors to HFQ conversion (arch 27).
//!
//! The source stores routed experts as MXFP4 code/scale pairs. The converter
//! repacks those pairs exactly and applies the fixed name table to every other
//! tensor. A checkpoint must match the table completely.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use hipfire_quantize::float16::bf16_to_f32;
use hipfire_quantize::safetensors_file::{SafetensorsFile, TensorMeta};

use crate::hfq::{write_hfq, HfqTensor, QuantType, TensorSpill};
use crate::quant_hfp4::repack_mxfp4_to_hfp4g32;
use crate::quant_q4::quantize_q8f16;

pub(crate) const ARCH_ID_NEMOCHONK: u32 = 27;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum NemochonkTrunk {
    #[default]
    Q8F16,
    Bf16,
}

impl NemochonkTrunk {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Q8F16 => "q8f16",
            Self::Bf16 => "bf16",
        }
    }
}

impl FromStr for NemochonkTrunk {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "q8f16" => Ok(Self::Q8F16),
            "bf16" => Ok(Self::Bf16),
            _ => Err(format!(
                "unknown NemoChonk trunk quant '{value}' (expected q8f16|bf16)"
            )),
        }
    }
}

#[derive(Debug, Default, Clone)]
pub(crate) struct NemochonkConvertStats {
    pub trunk_quant: NemochonkTrunk,
    pub expert_tensors: usize,
    pub expert_weights: u64,
    pub expert_source_bytes: u64,
    pub expert_bytes: u64,
    pub trunk_tensors: usize,
    pub trunk_weights: u64,
    pub trunk_source_bytes: u64,
    pub trunk_bytes: u64,
    pub bf16_tensors: usize,
    pub bf16_bytes: u64,
    pub f32_tensors: usize,
    pub f32_bytes: u64,
    pub qscale_tensors: usize,
    pub qscale_bytes: u64,
    pub vision_tensors: usize,
    pub vision_bytes: u64,
    pub qscale_names: Vec<String>,
    pub vision_names: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Action {
    ExpertWeight,
    ExpertScale,
    Trunk,
    Bf16,
    F32,
    OmitQscale,
    OmitVision,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum TensorAction {
    Expert,
    Trunk,
    Bf16,
    F32,
    Omit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Place {
    M,
    Star,
    Dash,
    E,
    MtpLayer,
    Root,
    MtpRoot,
}

struct NameRow {
    place: Place,
    name: &'static str,
    action: TensorAction,
    shape: &'static str,
}

impl NameRow {
    fn dtype(&self) -> &'static str {
        match self.action {
            TensorAction::Expert => "U8",
            TensorAction::Trunk | TensorAction::Bf16 => "BF16",
            TensorAction::F32 | TensorAction::Omit => "F32",
        }
    }
}

const fn row(
    place: Place,
    name: &'static str,
    action: TensorAction,
    shape: &'static str,
) -> NameRow {
    NameRow {
        place,
        name,
        action,
        shape,
    }
}

#[rustfmt::skip]
const NAME_TABLE: &[NameRow] = &[
    row(Place::M, "attention.decay.A_log", TensorAction::Bf16, "qk"),
    row(Place::M, "attention.decay.dt_bias", TensorAction::Bf16, "qk"),
    row(Place::M, "attention.k_conv1d.weight", TensorAction::Bf16, "hh*qk*qd, conv"),
    row(Place::M, "attention.q_conv1d.weight", TensorAction::Bf16, "qk*qd, conv"),
    row(Place::M, "attention.v_conv1d.weight", TensorAction::Bf16, "hh*vh*vd, conv"),
    row(Place::M, "attention.o_norm.weight", TensorAction::Bf16, "vh*vd"),
    row(Place::M, "attention.w_beta.weight", TensorAction::Bf16, "hh*qk, dim"),
    row(Place::M, "attention.w_decay.weight", TensorAction::Bf16, "qk, dim"),
    row(Place::M, "attention.wq.weight", TensorAction::Trunk, "qk*qd, dim"),
    row(Place::M, "attention.wk.weight", TensorAction::Trunk, "hh*qk*qd, dim"),
    row(Place::M, "attention.wv.weight", TensorAction::Trunk, "hh*vh*vd, dim"),
    row(Place::M, "attention.wo.weight", TensorAction::Trunk, "dim, vh*vd"),
    row(Place::M, "attention.wo_gate.weight", TensorAction::Trunk, "vh*vd, dim"),
    row(Place::M, "attention_norm.weight", TensorAction::Bf16, "dim"),
    row(Place::M, "attention_connection.reader.read_logit", TensorAction::Bf16, "nres"),
    row(Place::M, "attention_connection.writer.discount.retention_logit", TensorAction::Bf16, "nres"),
    row(Place::M, "attention_connection.writer.write_logit", TensorAction::Bf16, "nres"),
    row(Place::Star, "attention.indexer.k_norm.bias", TensorAction::Bf16, "idim"),
    row(Place::Star, "attention.indexer.k_norm.weight", TensorAction::Bf16, "idim"),
    row(Place::Star, "attention.indexer.q_input_norm.bias", TensorAction::Bf16, "dim"),
    row(Place::Star, "attention.indexer.q_input_norm.weight", TensorAction::Bf16, "dim"),
    row(Place::Star, "attention.indexer.weights_proj.weight", TensorAction::Bf16, "ih, dim"),
    row(Place::Star, "attention.indexer.wk.weight", TensorAction::Bf16, "idim, dim"),
    row(Place::Star, "attention.indexer.wq_b.weight", TensorAction::Bf16, "ih*idim, dim"),
    row(Place::Star, "attention.indexer.wq_b.qscale_weight", TensorAction::Omit, "ih*idim, dim/32"),
    row(Place::Star, "attention.wq.weight", TensorAction::Trunk, "heads*hd, dim"),
    row(Place::Star, "attention.wk.weight", TensorAction::Trunk, "kv*hd, dim"),
    row(Place::Star, "attention.wv.weight", TensorAction::Trunk, "kv*hd, dim"),
    row(Place::Star, "attention.wo.weight", TensorAction::Trunk, "dim, heads*hd"),
    row(Place::Star, "attention.wq.qscale_weight", TensorAction::Omit, "heads*hd, dim/32"),
    row(Place::Star, "attention.wk.qscale_weight", TensorAction::Omit, "kv*hd, dim/32"),
    row(Place::Star, "attention.wv.qscale_weight", TensorAction::Omit, "kv*hd, dim/32"),
    row(Place::Star, "attention.wo.qscale_weight", TensorAction::Omit, "dim, heads*hd/32"),
    row(Place::Star, "attention_norm.weight", TensorAction::Bf16, "dim"),
    row(Place::Star, "attention_connection.reader.read_logit", TensorAction::Bf16, "nres"),
    row(Place::Star, "attention_connection.writer.discount.retention_logit", TensorAction::Bf16, "nres"),
    row(Place::Star, "attention_connection.writer.write_logit", TensorAction::Bf16, "nres"),
    row(Place::Dash, "ffn.ffn.w1.weight", TensorAction::Trunk, "hidden_dim, dim"),
    row(Place::Dash, "ffn.ffn.w1.qscale_weight", TensorAction::Omit, "hidden_dim, dim/32"),
    row(Place::Dash, "ffn.ffn.w2.weight", TensorAction::Trunk, "dim, hidden_dim"),
    row(Place::Dash, "ffn.ffn.w2.qscale_weight", TensorAction::Omit, "dim, hidden_dim/32"),
    row(Place::Dash, "ffn_norm.weight", TensorAction::Bf16, "dim"),
    row(Place::Dash, "ffn_connection.reader.read_logit", TensorAction::Bf16, "nres"),
    row(Place::Dash, "ffn_connection.writer.discount.retention_logit", TensorAction::Bf16, "nres"),
    row(Place::Dash, "ffn_connection.writer.write_logit", TensorAction::Bf16, "nres"),
    row(Place::E, "gate.weight", TensorAction::Bf16, "ne, dim"),
    row(Place::E, "router_biases", TensorAction::F32, "ne"),
    row(Place::E, "routed_expert_down_proj.weight", TensorAction::Trunk, "ed, dim"),
    row(Place::E, "routed_expert_norm.weight", TensorAction::Bf16, "ed"),
    row(Place::E, "routed_expert_up_proj.weight", TensorAction::Trunk, "dim, ed"),
    row(Place::E, "shared_experts.w1.weight", TensorAction::Trunk, "eh, dim"),
    row(Place::E, "shared_experts.w1.qscale_weight", TensorAction::Omit, "eh, dim/32"),
    row(Place::E, "shared_experts.w2.weight", TensorAction::Trunk, "dim, eh"),
    row(Place::E, "shared_experts.w2.qscale_weight", TensorAction::Omit, "dim, eh/32"),
    row(Place::E, "shortcut_moe_pre_norm.weight", TensorAction::Bf16, "dim"),
    row(Place::E, "experts.E.w1.weight", TensorAction::Expert, "eh, ed/2"),
    row(Place::E, "experts.E.w1.weight_scale", TensorAction::Expert, "eh, ed/32"),
    row(Place::E, "experts.E.w2.weight", TensorAction::Expert, "ed, eh/2"),
    row(Place::E, "experts.E.w2.weight_scale", TensorAction::Expert, "ed, eh/32"),
    row(Place::E, "ffn_norm.weight", TensorAction::Bf16, "dim"),
    row(Place::E, "ffn_connection.reader.read_logit", TensorAction::Bf16, "nres"),
    row(Place::E, "ffn_connection.writer.discount.retention_logit", TensorAction::Bf16, "nres"),
    row(Place::E, "ffn_connection.writer.write_logit", TensorAction::Bf16, "nres"),
    row(Place::E, "shortcut_moe_reader.read_logit", TensorAction::Bf16, "nres"),
    row(Place::Root, "tok_embeddings.weight", TensorAction::Bf16, "vocab, dim"),
    row(Place::Root, "norm.weight", TensorAction::Bf16, "dim"),
    row(Place::Root, "output.weight", TensorAction::Trunk, "vocab, dim"),
    row(Place::Root, "wide_residual_readout.read_logit", TensorAction::Bf16, "nres"),
    row(Place::MtpRoot, "mtp_linear.weight", TensorAction::Trunk, "dim, 2*dim"),
    row(Place::MtpRoot, "mtp_linear.qscale_weight", TensorAction::Omit, "dim, 2*dim/32"),
    row(Place::MtpRoot, "mtp_norm.weight", TensorAction::Bf16, "dim"),
    row(Place::MtpRoot, "mtp_norm_e.weight", TensorAction::Bf16, "dim"),
    row(Place::MtpRoot, "mtp_norm_h.weight", TensorAction::Bf16, "dim"),
];

#[derive(Debug, Clone)]
struct ExpectedTensor {
    dtype: &'static str,
    shape: Vec<usize>,
    action: TensorAction,
}

fn param_int(config: &serde_json::Value, path: &str) -> Result<u64, String> {
    let mut value = config;
    for key in path.split('.') {
        value = value
            .get(key)
            .ok_or_else(|| format!("params.json: missing key '{path}'"))?;
    }
    match value.as_u64() {
        Some(number) if number > 0 => Ok(number),
        _ => Err(format!(
            "params.json: key '{path}' must be a positive integer"
        )),
    }
}

fn shape_atom(config: &serde_json::Value, atom: &str) -> Result<u64, String> {
    if atom.bytes().all(|b| b.is_ascii_digit()) {
        if atom.is_empty() {
            return Err("shape expression has an empty atom".to_string());
        }
        let value = atom
            .parse::<u64>()
            .map_err(|_| format!("invalid shape literal '{atom}'"))?;
        if value == 0 {
            return Err(format!("shape literal '{atom}' must be positive"));
        }
        return Ok(value);
    }
    let path = match atom {
        "dim" => "dim",
        "hidden_dim" => "hidden_dim",
        "vocab" => "vocab_size",
        "heads" => "n_heads",
        "kv" => "n_kv_heads",
        "hd" => "head_dim",
        "qk" => "gdp.n_qk_heads",
        "vh" => "gdp.n_v_heads",
        "qd" => "gdp.qk_head_dim",
        "vd" => "gdp.v_head_dim",
        "conv" => "gdp.conv_kernel_size",
        "hh" => "gdp.num_householder",
        "ne" => "moe.num_experts",
        "ed" => "moe.expert_latent_dim",
        "eh" => "moe.expert_hidden_dim",
        "ih" => "dsa.n_heads",
        "idim" => "dsa.head_dim",
        "nres" => "residual.wide_residual.num_residuals",
        _ => return Err(format!("unknown shape symbol '{atom}'")),
    };
    param_int(config, path)
}

fn eval_shape_expr(config: &serde_json::Value, expr: &str) -> Result<u64, String> {
    let bytes = expr.as_bytes();
    let mut pos = 0usize;
    let mut acc: Option<u64> = None;
    let mut pending_op: Option<u8> = None;
    while pos < bytes.len() {
        let start = pos;
        while pos < bytes.len() && bytes[pos] != b'*' && bytes[pos] != b'/' {
            pos += 1;
        }
        let atom = expr[start..pos].trim();
        if atom.is_empty() {
            return Err(format!("bad shape expression '{expr}'"));
        }
        let value = shape_atom(config, atom)?;
        match pending_op {
            Some(b'*') => {
                acc = Some(
                    acc.expect("first atom handled")
                        .checked_mul(value)
                        .ok_or_else(|| format!("shape expression '{expr}' overflows"))?,
                );
            }
            Some(b'/') => {
                let numerator = acc.expect("first atom handled");
                if value == 0 || !numerator.is_multiple_of(value) {
                    return Err(format!("shape expression '{expr}' is not an integer"));
                }
                acc = Some(numerator / value);
            }
            Some(_) => return Err(format!("bad shape expression '{expr}'")),
            None => acc = Some(value),
        }
        if pos < bytes.len() {
            pending_op = Some(bytes[pos]);
            pos += 1;
            if pos == bytes.len() {
                return Err(format!("bad shape expression '{expr}'"));
            }
        }
    }
    acc.ok_or_else(|| format!("bad shape expression '{expr}'"))
}

fn eval_shape(config: &serde_json::Value, expr: &str) -> Result<Vec<usize>, String> {
    let mut shape = Vec::new();
    for part in expr.split(',') {
        let value = eval_shape_expr(config, part.trim())?;
        shape.push(
            usize::try_from(value)
                .map_err(|_| format!("shape value {value} does not fit this platform"))?,
        );
    }
    Ok(shape)
}

fn add_place(
    expected: &mut HashMap<String, ExpectedTensor>,
    config: &serde_json::Value,
    place: Place,
    prefix: &str,
) -> Result<(), String> {
    // MTP layers combine Star and E, but have no wide residual.
    let rows = NAME_TABLE.iter().filter(|row| {
        if place == Place::MtpLayer {
            matches!(row.place, Place::Star | Place::E) && row.shape != "nres"
        } else {
            row.place == place
        }
    });
    for row in rows {
        let shape = eval_shape(config, row.shape)?;
        if row.name.contains(".E.") {
            let experts = param_int(config, "moe.num_experts")?;
            for expert in 0..experts {
                let suffix = row.name.replace(".E.", &format!(".{expert}."));
                let name = format!("{prefix}{suffix}");
                if expected
                    .insert(
                        name.clone(),
                        ExpectedTensor {
                            dtype: row.dtype(),
                            shape: shape.clone(),
                            action: row.action,
                        },
                    )
                    .is_some()
                {
                    return Err(format!(
                        "params.json: expected tensor '{name}' is generated twice"
                    ));
                }
            }
        } else {
            let name = format!("{prefix}{}", row.name);
            if expected
                .insert(
                    name.clone(),
                    ExpectedTensor {
                        dtype: row.dtype(),
                        shape,
                        action: row.action,
                    },
                )
                .is_some()
            {
                return Err(format!(
                    "params.json: expected tensor '{name}' is generated twice"
                ));
            }
        }
    }
    Ok(())
}

fn build_expected_set(
    config: &serde_json::Value,
) -> Result<HashMap<String, ExpectedTensor>, String> {
    let pattern = config
        .get("hybrid_layer_pattern")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| "params.json: key 'hybrid_layer_pattern' must be a string".to_string())?;
    let chars: Vec<char> = pattern.chars().collect();
    for (position, &ch) in chars.iter().enumerate() {
        match ch {
            'M' | '*' | '-' => {}
            'E' => {
                if position == 0 || !matches!(chars[position - 1], 'M' | '*') {
                    return Err(format!(
                        "params.json: hybrid_layer_pattern has E at position {position} not behind M or *"
                    ));
                }
            }
            _ => {
                return Err(format!(
                    "params.json: hybrid_layer_pattern has unknown character '{ch}' at position {position}"
                ));
            }
        }
    }
    let mut expected = HashMap::new();
    for (position, &ch) in chars.iter().enumerate() {
        let (place, prefix) = match ch {
            'M' => (Place::M, format!("layers.{position}.")),
            '*' => (Place::Star, format!("layers.{position}.")),
            '-' => (Place::Dash, format!("layers.{position}.")),
            'E' => (Place::E, format!("layers.{}.", position - 1)),
            _ => unreachable!("validated pattern"),
        };
        add_place(&mut expected, config, place, &prefix)?;
    }
    add_place(&mut expected, config, Place::Root, "")?;
    match config.get("mtp") {
        None | Some(serde_json::Value::Null) => {}
        Some(serde_json::Value::Object(_)) => {
            let layers = param_int(config, "mtp.n_layers")?;
            for index in 0..layers {
                add_place(
                    &mut expected,
                    config,
                    Place::MtpLayer,
                    &format!("mtp_layers.{index}."),
                )?;
            }
            add_place(&mut expected, config, Place::MtpRoot, "")?;
        }
        Some(_) => return Err("params.json: key 'mtp' must be an object".to_string()),
    }
    Ok(expected)
}

fn is_vision_name(name: &str) -> bool {
    [
        "vision_encoder.",
        "patch_merger.",
        "pre_mm_projector_norm.",
        "vision_language_adapter.",
    ]
    .iter()
    .any(|prefix| name.starts_with(prefix))
}

fn shard_paths(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut shards: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| format!("read {}: {e}", dir.display()))?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.extension().is_some_and(|ext| ext == "safetensors"))
        .collect();
    if shards.is_empty() {
        return Err(format!(
            "no .safetensors files in {} — point --input at the NemoChonk directory",
            dir.display()
        ));
    }
    shards.sort();
    Ok(shards)
}

fn source_bytes(meta: &TensorMeta) -> u64 {
    (meta.data_offsets[1] - meta.data_offsets[0]) as u64
}

fn hfq_shape(name: &str, shape: &[usize]) -> Result<Vec<u32>, String> {
    shape
        .iter()
        .map(|&dim| {
            u32::try_from(dim).map_err(|_| format!("{name}: dimension {dim} does not fit u32"))
        })
        .collect()
}

fn bf16_blob_to_f32(name: &str, bytes: &[u8]) -> Result<Vec<f32>, String> {
    if !bytes.len().is_multiple_of(2) {
        return Err(format!("{name}: BF16 blob length {} is odd", bytes.len()));
    }
    Ok(bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|chunk| bf16_to_f32(u16::from_le_bytes(*chunk)))
        .collect())
}

fn validate_expert_pair(
    weight_name: &str,
    weight: &TensorMeta,
    scale_name: &str,
    scale: &TensorMeta,
) -> Result<(), String> {
    if weight.shape.len() != 2 {
        return Err(format!(
            "{weight_name}: expected rank-2 MXFP4 weight, got {:?}",
            weight.shape
        ));
    }
    let rows = weight.shape[0];
    let stored_cols = weight.shape[1];
    let logical_cols = stored_cols
        .checked_mul(2)
        .ok_or_else(|| format!("{weight_name}: logical column count overflows"))?;
    if !logical_cols.is_multiple_of(256) {
        return Err(format!(
            "{weight_name}: logical cols {logical_cols} is not a multiple of 256"
        ));
    }
    let blocks = logical_cols / 32;
    let expected_scale_shape = vec![rows, blocks];
    if scale.shape != expected_scale_shape {
        return Err(format!(
            "{scale_name}: expected scale shape {expected_scale_shape:?} for {weight_name}, got {:?}",
            scale.shape
        ));
    }
    let expected_weight_bytes = rows
        .checked_mul(stored_cols)
        .ok_or_else(|| format!("{weight_name}: weight byte count overflows"))?;
    let expected_scale_bytes = rows
        .checked_mul(blocks)
        .ok_or_else(|| format!("{scale_name}: scale byte count overflows"))?;
    if source_bytes(weight) as usize != expected_weight_bytes {
        return Err(format!(
            "{weight_name}: weight byte length {} does not match shape {:?}",
            source_bytes(weight),
            weight.shape
        ));
    }
    if source_bytes(scale) as usize != expected_scale_bytes {
        return Err(format!(
            "{scale_name}: scale byte length {} does not match shape {:?}",
            source_bytes(scale),
            scale.shape
        ));
    }
    Ok(())
}

fn spill_tensor(name: &str, tensor: &mut HfqTensor, spill: &mut TensorSpill) -> Result<(), String> {
    let len = tensor.data.len() as u64;
    spill
        .spill(&tensor.data)
        .map_err(|e| format!("{name}: spill: {e}"))?;
    tensor.data = Vec::new();
    tensor.spilled_len = len;
    Ok(())
}

fn metadata_inputs(input_dir: &Path) -> Result<(serde_json::Value, String), String> {
    let params_path = input_dir.join("params.json");
    let params = std::fs::read_to_string(&params_path)
        .map_err(|e| format!("read {}: {e}", params_path.display()))?;
    let config = serde_json::from_str(&params)
        .map_err(|e| format!("parse {}: {e}", params_path.display()))?;
    let tekken_path = input_dir.join("tekken.json");
    let tekken = std::fs::read_to_string(&tekken_path)
        .map_err(|e| format!("read {}: {e}", tekken_path.display()))?;
    serde_json::from_str::<serde_json::Value>(&tekken)
        .map_err(|e| format!("parse {}: {e}", tekken_path.display()))?;
    Ok((config, tekken))
}

fn validate_index(
    input_dir: &Path,
    shards: &[PathBuf],
    files: &[SafetensorsFile],
) -> Result<(), String> {
    let index_path = input_dir.join("consolidated.safetensors.index.json");
    if !index_path.exists() {
        eprintln!(
            "nemochonk: note: no {}; skipping index check",
            index_path.display()
        );
        return Ok(());
    }
    let text = std::fs::read_to_string(&index_path)
        .map_err(|e| format!("read {}: {e}", index_path.display()))?;
    let index: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("parse {}: {e}", index_path.display()))?;
    let weight_map = index
        .get("weight_map")
        .and_then(serde_json::Value::as_object)
        .ok_or_else(|| format!("{}: missing weight_map object", index_path.display()))?;
    let mut shard_by_file: HashMap<String, usize> = HashMap::new();
    for (shard_index, path) in shards.iter().enumerate() {
        if let Some(name) = path.file_name().and_then(|name| name.to_str()) {
            shard_by_file.insert(name.to_string(), shard_index);
        }
    }
    for (name, shard_value) in weight_map {
        let shard_ref = shard_value
            .as_str()
            .ok_or_else(|| format!("index entry {name}: shard path is not a string"))?;
        let shard_name = Path::new(shard_ref)
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or(shard_ref);
        let shard_index = shard_by_file
            .get(shard_name)
            .copied()
            .ok_or_else(|| format!("index entry {name}: shard {shard_ref} is missing"))?;
        if !files[shard_index].tensors.contains_key(name) {
            return Err(format!(
                "index entry {name}: tensor is not in named shard {shard_ref}"
            ));
        }
    }
    for (shard_index, file) in files.iter().enumerate() {
        for name in file.tensor_names() {
            if !weight_map.contains_key(name) {
                return Err(format!(
                    "tensor {name} in {} is not in the index",
                    shards[shard_index].display()
                ));
            }
        }
    }
    Ok(())
}

fn build_metadata(
    config: &serde_json::Value,
    tekken: &str,
    stats: &NemochonkConvertStats,
) -> Result<String, String> {
    let trunk = stats.trunk_quant.label();
    let metadata = serde_json::json!({
        "architecture": "nemochonk",
        "config": config,
        "tekken": tekken,
        "hipfire_nemochonk_provenance": {
            "trunk_quant": trunk,
            "expert_tensors": stats.expert_tensors,
            "expert_weights": stats.expert_weights,
            "expert_source_bytes": stats.expert_source_bytes,
            "expert_bytes": stats.expert_bytes,
            "trunk_tensors": stats.trunk_tensors,
            "trunk_weights": stats.trunk_weights,
            "trunk_source_bytes": stats.trunk_source_bytes,
            "trunk_bytes": stats.trunk_bytes,
            "bf16_tensors": stats.bf16_tensors,
            "bf16_bytes": stats.bf16_bytes,
            "f32_tensors": stats.f32_tensors,
            "f32_bytes": stats.f32_bytes,
            "qscale_tensors": stats.qscale_tensors,
            "qscale_bytes": stats.qscale_bytes,
            "vision_tensors": stats.vision_tensors,
            "vision_bytes": stats.vision_bytes,
            "left_out": {
                "qscale_weight": &stats.qscale_names,
                "vision": &stats.vision_names,
            },
            "experts_exact": true,
        },
    });
    serde_json::to_string(&metadata).map_err(|e| format!("serialize metadata: {e}"))
}

pub(crate) fn convert_nemochonk_safetensors(
    input_dir: &Path,
    output: &Path,
    trunk: NemochonkTrunk,
) -> Result<NemochonkConvertStats, String> {
    let shards = shard_paths(input_dir)?;
    let (config, tekken) = metadata_inputs(input_dir)?;
    let mut files = Vec::with_capacity(shards.len());
    let mut by_name: HashMap<String, usize> = HashMap::new();

    // The header pass is separate from conversion so a scale can be in any
    // shard, including one sorted after its weight.
    for (shard_index, path) in shards.iter().enumerate() {
        let file =
            SafetensorsFile::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        for name in file.tensor_names() {
            if by_name.insert(name.to_string(), shard_index).is_some() {
                return Err(format!("{name}: duplicate tensor across shards"));
            }
        }
        files.push(file);
    }

    validate_index(input_dir, &shards, &files)?;

    let expected = build_expected_set(&config)?;
    let mut all_names: Vec<String> = by_name.keys().cloned().collect();
    all_names.sort();
    let mut actions = HashMap::with_capacity(all_names.len());
    for name in &all_names {
        let shard = by_name[name];
        let meta = &files[shard].tensors[name];
        if let Some(planned) = expected.get(name) {
            if meta.dtype != planned.dtype {
                return Err(format!(
                    "{name}: dtype mismatch: found {}, expected {}",
                    meta.dtype, planned.dtype
                ));
            }
            if meta.shape != planned.shape {
                return Err(format!(
                    "{name}: shape mismatch: found {:?}, expected {:?}",
                    meta.shape, planned.shape
                ));
            }
            let action = match planned.action {
                TensorAction::Expert => {
                    if name.ends_with(".weight_scale") {
                        Action::ExpertScale
                    } else {
                        Action::ExpertWeight
                    }
                }
                TensorAction::Trunk => Action::Trunk,
                TensorAction::Bf16 => Action::Bf16,
                TensorAction::F32 => Action::F32,
                TensorAction::Omit => Action::OmitQscale,
            };
            actions.insert(name.clone(), action);
        } else if is_vision_name(name) {
            actions.insert(name.clone(), Action::OmitVision);
        } else {
            return Err(format!(
                "{name}: unexpected tensor; not in the NemoChonk name table"
            ));
        }
    }

    let mut missing: Vec<String> = expected
        .iter()
        .filter(|(name, planned)| {
            planned.action != TensorAction::Omit && !by_name.contains_key(name.as_str())
        })
        .map(|(name, _)| name.clone())
        .collect();
    if !missing.is_empty() {
        missing.sort();
        let first_five: Vec<&str> = missing.iter().take(5).map(String::as_str).collect();
        return Err(format!(
            "checkpoint is incomplete: {} expected tensor(s) missing; first: {}",
            missing.len(),
            first_five.join(", ")
        ));
    }

    let mut expert_count = 0usize;
    for name in &all_names {
        match actions[name] {
            Action::ExpertWeight => {
                expert_count += 1;
                let scale_name = format!("{name}_scale");
                let scale_shard = by_name
                    .get(&scale_name)
                    .ok_or_else(|| format!("{name}: missing MXFP4 scale tensor {scale_name}"))?;
                let scale_action = actions
                    .get(&scale_name)
                    .copied()
                    .ok_or_else(|| format!("{name}: missing MXFP4 scale tensor {scale_name}"))?;
                if scale_action != Action::ExpertScale {
                    return Err(format!("{scale_name}: is not an MXFP4 expert scale"));
                }
                validate_expert_pair(
                    name,
                    &files[by_name[name]].tensors[name],
                    &scale_name,
                    &files[*scale_shard].tensors[&scale_name],
                )?;
            }
            Action::ExpertScale => {
                let weight_name = name
                    .strip_suffix("_scale")
                    .ok_or_else(|| format!("{name}: invalid expert scale name"))?;
                if !by_name.contains_key(weight_name) {
                    return Err(format!(
                        "{name}: orphaned MXFP4 scale; weight {weight_name} is absent"
                    ));
                }
            }
            _ => {}
        }
    }
    if expert_count == 0 {
        return Err(
            "no experts found; expected layers.N.experts.E.w1/w2.weight with .weight_scale"
                .to_string(),
        );
    }

    let spill_dir = output
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut spill = TensorSpill::new(spill_dir)
        .map_err(|e| format!("create spill file in {}: {e}", spill_dir.display()))?;
    let mut tensors: Vec<HfqTensor> = Vec::new();
    let mut stats = NemochonkConvertStats {
        trunk_quant: trunk,
        ..Default::default()
    };

    // This order is also the spill order. Do not sort the output list later:
    // write_hfq consumes spilled payloads sequentially.
    for file in &files {
        for name in file.tensor_names() {
            let action = actions[name];
            let meta = &file.tensors[name];
            match action {
                Action::ExpertScale => {
                    file.drop_tensor_pages(name);
                    continue;
                }
                Action::OmitQscale => {
                    stats.qscale_tensors += 1;
                    stats.qscale_bytes += source_bytes(meta);
                    stats.qscale_names.push(name.to_string());
                    file.drop_tensor_pages(name);
                    continue;
                }
                Action::OmitVision => {
                    stats.vision_tensors += 1;
                    stats.vision_bytes += source_bytes(meta);
                    stats.vision_names.push(name.to_string());
                    file.drop_tensor_pages(name);
                    continue;
                }
                Action::ExpertWeight => {
                    let (_, weight_bytes) = file
                        .tensor_data(name)
                        .ok_or_else(|| format!("{name}: vanished from source shard"))?;
                    let scale_name = format!("{name}_scale");
                    let scale_shard = by_name[&scale_name];
                    let (_, scale_bytes) = files[scale_shard]
                        .tensor_data(&scale_name)
                        .ok_or_else(|| format!("{scale_name}: vanished from source shard"))?;
                    let rows = meta.shape[0];
                    let logical_cols = meta.shape[1] * 2;
                    let packed =
                        repack_mxfp4_to_hfp4g32(weight_bytes, scale_bytes, rows, logical_cols)
                            .map_err(|e| format!("{name} / {scale_name}: {e}"))?;
                    let tensor = HfqTensor {
                        name: name.to_string(),
                        quant_type: QuantType::HFP4G32,
                        shape: hfq_shape(name, &[rows, logical_cols])?,
                        group_size: 32,
                        data: packed,
                        spilled_len: 0,
                    };
                    stats.expert_tensors += 1;
                    stats.expert_weights += (rows * logical_cols) as u64;
                    stats.expert_source_bytes +=
                        source_bytes(meta) + source_bytes(&files[scale_shard].tensors[&scale_name]);
                    stats.expert_bytes += tensor.data.len() as u64;
                    let mut tensor = tensor;
                    spill_tensor(name, &mut tensor, &mut spill)?;
                    tensors.push(tensor);
                    file.drop_tensor_pages(name);
                    files[scale_shard].drop_tensor_pages(&scale_name);
                }
                Action::Trunk => {
                    let (_, bytes) = file
                        .tensor_data(name)
                        .ok_or_else(|| format!("{name}: vanished from source shard"))?;
                    let (data, quant_type, group_size) = match trunk {
                        NemochonkTrunk::Bf16 => (bytes.to_vec(), QuantType::BF16, 1),
                        NemochonkTrunk::Q8F16 => {
                            let values = bf16_blob_to_f32(name, bytes)?;
                            (quantize_q8f16(&values), QuantType::Q8F16, 32)
                        }
                    };
                    let weights = meta.shape.iter().product::<usize>() as u64;
                    let mut tensor = HfqTensor {
                        name: name.to_string(),
                        quant_type,
                        shape: hfq_shape(name, &meta.shape)?,
                        group_size,
                        data,
                        spilled_len: 0,
                    };
                    stats.trunk_tensors += 1;
                    stats.trunk_weights += weights;
                    stats.trunk_source_bytes += source_bytes(meta);
                    stats.trunk_bytes += tensor.data.len() as u64;
                    spill_tensor(name, &mut tensor, &mut spill)?;
                    tensors.push(tensor);
                    file.drop_tensor_pages(name);
                }
                Action::Bf16 | Action::F32 => {
                    let quant_type = if action == Action::Bf16 {
                        QuantType::BF16
                    } else {
                        QuantType::F32
                    };
                    let (_, bytes) = file
                        .tensor_data(name)
                        .ok_or_else(|| format!("{name}: vanished from source shard"))?;
                    let mut tensor = HfqTensor {
                        name: name.to_string(),
                        quant_type,
                        shape: hfq_shape(name, &meta.shape)?,
                        group_size: 1,
                        data: bytes.to_vec(),
                        spilled_len: 0,
                    };
                    if action == Action::Bf16 {
                        stats.bf16_tensors += 1;
                        stats.bf16_bytes += source_bytes(meta);
                    } else {
                        stats.f32_tensors += 1;
                        stats.f32_bytes += source_bytes(meta);
                    }
                    spill_tensor(name, &mut tensor, &mut spill)?;
                    tensors.push(tensor);
                    file.drop_tensor_pages(name);
                }
            }
        }
    }
    stats.qscale_names.sort();
    stats.vision_names.sort();
    spill.flush().map_err(|e| format!("flush spill: {e}"))?;
    let metadata = build_metadata(&config, &tekken, &stats)?;
    write_hfq(
        output,
        ARCH_ID_NEMOCHONK,
        &metadata,
        &tensors,
        Some(&mut spill),
    )
    .map_err(|e| format!("write {}: {e}", output.display()))?;
    spill.cleanup();
    eprintln!(
        "nemochonk: wrote {} ({} expert tensor(s), trunk={})",
        output.display(),
        stats.expert_tensors,
        trunk.label()
    );
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dequant::dequantize_e2m1_ue8m0_to_f32;
    use crate::quant_e8::dequant_hfp4g32_row;
    use hipfire_runtime::hfq::HfqFile;
    use safetensors::tensor::{serialize_to_file, Dtype, TensorView};
    use serde_json::{json, Value};
    use tempfile::tempdir;

    #[derive(Clone)]
    struct ToyTensor {
        name: String,
        dtype: Dtype,
        shape: Vec<usize>,
        data: Vec<u8>,
    }

    impl ToyTensor {
        fn new(name: impl Into<String>, dtype: Dtype, shape: Vec<usize>, data: Vec<u8>) -> Self {
            Self {
                name: name.into(),
                dtype,
                shape,
                data,
            }
        }
    }

    fn bf16_data(elements: usize, seed: usize) -> Vec<u8> {
        (0..elements)
            .flat_map(|i| {
                let value = (((i * 31 + seed * 17) % 97) as f32 - 48.0) * 0.01;
                ((value.to_bits() >> 16) as u16).to_le_bytes()
            })
            .collect()
    }

    fn f32_data(elements: usize, seed: usize) -> Vec<u8> {
        (0..elements)
            .flat_map(|i| {
                let value = (((i * 13 + seed * 7) % 89) as f32 - 44.0) * 0.02;
                value.to_le_bytes()
            })
            .collect()
    }

    fn add_bf16(tensors: &mut Vec<ToyTensor>, name: &str, shape: &[usize], seed: usize) {
        let elements = shape.iter().product::<usize>();
        tensors.push(ToyTensor::new(
            name,
            Dtype::BF16,
            shape.to_vec(),
            bf16_data(elements, seed),
        ));
    }

    fn seed_for(name: &str) -> usize {
        name.bytes().fold(7usize, |acc, byte| {
            acc.wrapping_mul(31).wrapping_add(byte as usize)
        }) % 997
    }

    const RELEASE_PARAMS_JSON: &str = r#"{
        "model_type": "nemochonk",
        "dim": 3072,
        "hidden_dim": 12288,
        "vocab_size": 262144,
        "n_heads": 32,
        "n_kv_heads": 2,
        "head_dim": 128,
        "hybrid_layer_pattern": "M*M-M*EMEMEMEMEMEMEMEMEMEMEMEMEMEMEMEMEMEMEMEMEMEMEMEMEMEMEMEMM******---",
        "gdp": {
            "n_qk_heads": 24,
            "n_v_heads": 12,
            "qk_head_dim": 128,
            "v_head_dim": 128,
            "conv_kernel_size": 4,
            "num_householder": 3
        },
        "moe": {
            "num_experts": 512,
            "expert_latent_dim": 768,
            "expert_hidden_dim": 4096
        },
        "dsa": {
            "n_heads": 4,
            "head_dim": 128
        },
        "residual": {
            "wide_residual": {
                "num_residuals": 3
            }
        },
        "mtp": {
            "n_layers": 1
        }
    }"#;

    fn toy_params() -> Value {
        json!({
            "model_type": "nemochonk",
            "dim": 256,
            "hidden_dim": 512,
            "vocab_size": 256,
            "n_heads": 4,
            "n_kv_heads": 2,
            "head_dim": 64,
            "hybrid_layer_pattern": "M-M*EME",
            "gdp": {
                "n_qk_heads": 2,
                "n_v_heads": 2,
                "qk_head_dim": 64,
                "v_head_dim": 64,
                "conv_kernel_size": 4,
                "num_householder": 1
            },
            "moe": {
                "num_experts": 3,
                "expert_latent_dim": 256,
                "expert_hidden_dim": 512
            },
            "dsa": {
                "n_heads": 2,
                "head_dim": 32
            },
            "residual": {
                "wide_residual": {
                    "num_residuals": 3
                }
            },
            "mtp": {
                "n_layers": 1
            }
        })
    }

    fn dtype_bytes(dtype: &str) -> u64 {
        match dtype {
            "BF16" => 2,
            "F32" => 4,
            "U8" => 1,
            other => panic!("unexpected dtype {other}"),
        }
    }

    fn tensor_bytes(exp: &ExpectedTensor) -> u64 {
        dtype_bytes(exp.dtype) * exp.shape.iter().product::<usize>() as u64
    }

    fn toy_tensors(params: &Value) -> Vec<ToyTensor> {
        let expected = build_expected_set(params).unwrap();
        let mut names: Vec<String> = expected.keys().cloned().collect();
        names.sort();
        names
            .into_iter()
            .map(|name| {
                let exp = &expected[&name];
                let elements = exp.shape.iter().product::<usize>();
                let seed = seed_for(&name);
                let (dtype, data) = match exp.dtype {
                    "BF16" => (Dtype::BF16, bf16_data(elements, seed)),
                    "F32" => (Dtype::F32, f32_data(elements, seed)),
                    "U8" if name.ends_with(".weight_scale") => (
                        Dtype::U8,
                        (0..elements)
                            .map(|i| (120 + (i + seed) % 100) as u8)
                            .collect(),
                    ),
                    "U8" => (
                        Dtype::U8,
                        (0..elements)
                            .map(|i| ((i * 37 + seed * 11) % 256) as u8)
                            .collect(),
                    ),
                    other => panic!("unexpected dtype {other}"),
                };
                ToyTensor::new(name, dtype, exp.shape.clone(), data)
            })
            .collect()
    }

    fn vision_tensor() -> ToyTensor {
        ToyTensor::new(
            "vision_encoder.layer.weight",
            Dtype::BF16,
            vec![4, 32],
            bf16_data(128, 999),
        )
    }

    fn write_shard(path: &Path, tensors: &[ToyTensor]) {
        let views: HashMap<String, TensorView> = tensors
            .iter()
            .map(|tensor| {
                (
                    tensor.name.clone(),
                    TensorView::new(tensor.dtype, tensor.shape.clone(), &tensor.data).unwrap(),
                )
            })
            .collect();
        serialize_to_file(&views, None, path).unwrap();
    }

    fn write_metadata(dir: &Path, params: &Value) {
        std::fs::write(
            dir.join("params.json"),
            serde_json::to_string(params).unwrap(),
        )
        .unwrap();
        std::fs::write(dir.join("tekken.json"), r#"{"tokenizer":"toy"}"#).unwrap();
    }

    fn write_toy_checkpoint(dir: &Path, params: &Value, tensors: &[ToyTensor]) {
        std::fs::create_dir_all(dir).unwrap();
        write_metadata(dir, params);
        let cross_shard_scale = "layers.3.experts.0.w1.weight_scale";
        let mut first = Vec::new();
        let mut second = Vec::new();
        let mid = tensors.len() / 2;
        for (index, tensor) in tensors.iter().enumerate() {
            if index >= mid || tensor.name == cross_shard_scale {
                second.push(tensor.clone());
            } else {
                first.push(tensor.clone());
            }
        }
        let first_name = "consolidated-00001-of-00002.safetensors";
        let second_name = "consolidated-00002-of-00002.safetensors";
        write_shard(&dir.join(first_name), &first);
        write_shard(&dir.join(second_name), &second);
        let mut weight_map = serde_json::Map::new();
        for tensor in &first {
            weight_map.insert(tensor.name.clone(), Value::String(first_name.to_string()));
        }
        for tensor in &second {
            weight_map.insert(tensor.name.clone(), Value::String(second_name.to_string()));
        }
        let total_size: u64 = tensors.iter().map(|t| t.data.len() as u64).sum();
        let index = json!({
            "metadata": {"total_size": total_size},
            "weight_map": weight_map,
        });
        std::fs::write(
            dir.join("consolidated.safetensors.index.json"),
            serde_json::to_string(&index).unwrap(),
        )
        .unwrap();
    }

    fn find<'a>(tensors: &'a [ToyTensor], name: &str) -> &'a ToyTensor {
        tensors
            .iter()
            .find(|tensor| tensor.name == name)
            .unwrap_or_else(|| panic!("missing toy tensor {name}"))
    }

    fn refused(input: &Path, output: &Path) -> String {
        let error =
            convert_nemochonk_safetensors(input, output, NemochonkTrunk::Q8F16).unwrap_err();
        assert!(!output.exists(), "failed conversion left an output file");
        error
    }

    fn refusal_case(build: impl FnOnce(&Path), expected_text: &str) {
        let tmp = tempdir().unwrap();
        let input = tmp.path().join("input");
        build(&input);
        let output = tmp.path().join("refused.hfq");
        let error = refused(&input, &output);
        assert!(error.contains(expected_text), "{error}");
    }

    #[test]
    fn refused_conversion_keeps_existing_output() {
        let tmp = tempdir().unwrap();
        let input = tmp.path().join("input");
        let params = toy_params();
        let mut tensors = toy_tensors(&params);
        tensors.push(vision_tensor());
        let incomplete: Vec<ToyTensor> = tensors
            .iter()
            .filter(|tensor| tensor.name != "output.weight")
            .cloned()
            .collect();
        write_toy_checkpoint(&input, &params, &incomplete);

        let output = tmp.path().join("existing.hfq");
        let original = b"known existing output bytes";
        std::fs::write(&output, original).unwrap();
        let error =
            convert_nemochonk_safetensors(&input, &output, NemochonkTrunk::Q8F16).unwrap_err();
        assert!(error.contains("output.weight"), "{error}");
        assert_eq!(std::fs::read(&output).unwrap(), original);

        write_toy_checkpoint(&input, &params, &tensors);
        convert_nemochonk_safetensors(&input, &output, NemochonkTrunk::Q8F16).unwrap();
        let hfq = HfqFile::open(&output).unwrap();
        assert_eq!(hfq.arch_id, ARCH_ID_NEMOCHONK);
        assert_ne!(std::fs::read(&output).unwrap(), original);
    }

    #[test]
    fn release_layout() {
        let config: Value = serde_json::from_str(RELEASE_PARAMS_JSON).unwrap();
        let expected = build_expected_set(&config).unwrap();
        assert_eq!(expected.len(), 60_585);

        let mut counts: HashMap<TensorAction, usize> = HashMap::new();
        let mut total_bytes = 0u64;
        for exp in expected.values() {
            *counts.entry(exp.action).or_insert(0) += 1;
            total_bytes += tensor_bytes(exp);
        }
        assert_eq!(total_bytes, 59_944_620_478);
        assert_eq!(counts[&TensorAction::Expert], 59_392);
        assert_eq!(counts[&TensorAction::Bf16], 730);
        assert_eq!(counts[&TensorAction::Trunk], 322);
        assert_eq!(counts[&TensorAction::Omit], 112);
        assert_eq!(counts[&TensorAction::F32], 29);

        let scale = &expected["layers.5.experts.511.w2.weight_scale"];
        assert_eq!(scale.dtype, "U8");
        assert_eq!(scale.shape, vec![768, 128]);
        assert_eq!(scale.action, TensorAction::Expert);

        let wq = &expected["layers.5.attention.wq.weight"];
        assert_eq!(wq.dtype, "BF16");
        assert_eq!(wq.shape, vec![4096, 3072]);
        assert_eq!(wq.action, TensorAction::Trunk);

        assert!(!expected.contains_key("layers.6.gate.weight"));
        for name in [
            "wide_residual_readout.read_logit",
            "mtp_norm.weight",
            "mtp_norm_e.weight",
            "mtp_norm_h.weight",
        ] {
            assert!(expected.contains_key(name), "{name}");
        }
    }

    #[test]
    fn expected_set_requires_positive_params() {
        let mut config = toy_params();
        config["gdp"].as_object_mut().unwrap().remove("n_qk_heads");
        let err = build_expected_set(&config).unwrap_err();
        assert!(err.contains("gdp.n_qk_heads"), "{err}");

        let mut config = toy_params();
        config["dim"] = json!(0);
        let err = build_expected_set(&config).unwrap_err();
        assert!(err.contains("dim"), "{err}");

        let mut config = toy_params();
        config["hybrid_layer_pattern"] = json!("E-M");
        let err = build_expected_set(&config).unwrap_err();
        assert!(err.contains("hybrid_layer_pattern"), "{err}");

        let mut config = toy_params();
        config.as_object_mut().unwrap().remove("mtp");
        let expected = build_expected_set(&config).unwrap();
        assert!(expected.keys().all(|name| !name.starts_with("mtp_")));
    }

    #[test]
    fn convert_toy_dir() {
        let tmp = tempdir().unwrap();
        let input = tmp.path().join("input");
        let params = toy_params();
        let expected = build_expected_set(&params).unwrap();
        let tensors = toy_tensors(&params);
        let mut all = tensors.clone();
        all.push(vision_tensor());
        write_toy_checkpoint(&input, &params, &all);

        let mut expected_output_names: Vec<String> = expected
            .iter()
            .filter(|(name, exp)| {
                exp.action != TensorAction::Omit
                    && !(exp.action == TensorAction::Expert && name.ends_with(".weight_scale"))
            })
            .map(|(name, _)| name.clone())
            .collect();
        expected_output_names.sort();

        for trunk in [NemochonkTrunk::Q8F16, NemochonkTrunk::Bf16] {
            let output = tmp.path().join(format!("toy-{}.hfq", trunk.label()));
            let stats = convert_nemochonk_safetensors(&input, &output, trunk).unwrap();
            assert_eq!(stats.expert_tensors, 18);
            assert_eq!(stats.qscale_tensors, 19);
            assert_eq!(stats.vision_tensors, 1);
            assert_eq!(stats.f32_tensors, 3);

            let hfq = HfqFile::open(&output).unwrap();
            assert_eq!(hfq.arch_id, ARCH_ID_NEMOCHONK);
            let metadata: Value = serde_json::from_str(&hfq.metadata_json).unwrap();
            assert_eq!(metadata["architecture"], "nemochonk");
            assert_eq!(metadata["config"]["model_type"], "nemochonk");
            assert_eq!(metadata["tekken"], r#"{"tokenizer":"toy"}"#);
            let provenance = &metadata["hipfire_nemochonk_provenance"];
            assert_eq!(provenance["trunk_quant"], trunk.label());
            assert_eq!(provenance["experts_exact"], true);
            assert!(provenance.get("trunk_type").is_none());
            assert!(provenance.get("qscale_names").is_none());
            assert!(provenance.get("vision_names").is_none());
            assert_eq!(
                provenance["expert_tensors"].as_u64().unwrap(),
                stats.expert_tensors as u64
            );
            assert_eq!(
                provenance["left_out"]["qscale_weight"]
                    .as_array()
                    .unwrap()
                    .len(),
                19
            );
            assert_eq!(
                provenance["left_out"]["vision"].as_array().unwrap().len(),
                1
            );

            let mut actual_names: Vec<String> = hfq
                .tensors()
                .iter()
                .map(|tensor| tensor.name.clone())
                .collect();
            actual_names.sort();
            assert_eq!(actual_names, expected_output_names);
            assert!(hfq
                .find_tensor_info("vision_encoder.layer.weight")
                .is_none());

            for source in &tensors {
                let exp = &expected[&source.name];
                if exp.action == TensorAction::Omit {
                    assert!(hfq.find_tensor_info(&source.name).is_none());
                    continue;
                }
                if exp.action == TensorAction::Expert && source.name.ends_with(".weight_scale") {
                    assert!(hfq.find_tensor_info(&source.name).is_none());
                    continue;
                }
                if exp.action == TensorAction::Expert {
                    let scale = find(&tensors, &format!("{}_scale", source.name));
                    let info = hfq.find_tensor_info(&source.name).unwrap();
                    assert_eq!(info.quant_type, QuantType::HFP4G32 as u8);
                    assert_eq!(info.group_size, 32);
                    assert_eq!(
                        info.shape,
                        vec![source.shape[0] as u32, (source.shape[1] * 2) as u32]
                    );
                    let (_, packed) = hfq.tensor_data_vec(&source.name).unwrap();
                    let expected_packed = repack_mxfp4_to_hfp4g32(
                        &source.data,
                        &scale.data,
                        source.shape[0],
                        source.shape[1] * 2,
                    )
                    .unwrap();
                    assert_eq!(packed, expected_packed);
                    let (expected_values, _) = dequantize_e2m1_ue8m0_to_f32(
                        &source.data,
                        &source.shape,
                        &scale.data,
                        &scale.shape,
                    );
                    let rows = source.shape[0];
                    let cols = source.shape[1] * 2;
                    let row_bytes = 16 + (cols / 32) * 17;
                    for row in 0..rows {
                        let actual = dequant_hfp4g32_row(
                            &packed[row * row_bytes..(row + 1) * row_bytes],
                            cols,
                        );
                        for col in 0..cols {
                            assert_eq!(
                                actual[col].to_bits(),
                                expected_values[row * cols + col].to_bits(),
                                "expert value mismatch in {}",
                                source.name
                            );
                        }
                    }
                    continue;
                }
                let info = hfq.find_tensor_info(&source.name).unwrap();
                let (_, actual) = hfq.tensor_data_vec(&source.name).unwrap();
                let expected_shape: Vec<u32> = source.shape.iter().map(|&d| d as u32).collect();
                assert_eq!(info.shape, expected_shape);
                match exp.action {
                    TensorAction::F32 => {
                        assert_eq!(info.quant_type, QuantType::F32 as u8);
                        assert_eq!(actual, source.data);
                    }
                    TensorAction::Trunk => match trunk {
                        NemochonkTrunk::Bf16 => {
                            assert_eq!(info.quant_type, QuantType::BF16 as u8);
                            assert_eq!(actual, source.data);
                        }
                        NemochonkTrunk::Q8F16 => {
                            assert_eq!(info.quant_type, QuantType::Q8F16 as u8);
                            let values: Vec<f32> = source
                                .data
                                .as_chunks::<2>()
                                .0
                                .iter()
                                .map(|chunk| bf16_to_f32(u16::from_le_bytes(*chunk)))
                                .collect();
                            assert_eq!(actual, quantize_q8f16(&values));
                        }
                    },
                    TensorAction::Bf16 => {
                        assert_eq!(info.quant_type, QuantType::BF16 as u8);
                        assert_eq!(actual, source.data);
                    }
                    TensorAction::Omit | TensorAction::Expert => unreachable!(),
                }
            }
        }
    }

    #[test]
    fn convert_refuses() {
        let params = toy_params();
        let base = {
            let mut tensors = toy_tensors(&params);
            tensors.push(vision_tensor());
            tensors
        };

        for removed in [
            "layers.3.experts.1.w1.weight",
            "layers.5.experts.2.w2.weight_scale",
            "output.weight",
            "layers.0.attention_norm.weight",
        ] {
            refusal_case(
                |input| {
                    let tensors: Vec<ToyTensor> = base
                        .iter()
                        .filter(|tensor| tensor.name != removed)
                        .cloned()
                        .collect();
                    write_toy_checkpoint(input, &params, &tensors);
                },
                removed,
            );
        }

        refusal_case(
            |input| {
                write_toy_checkpoint(input, &params, &base);
                std::fs::remove_file(input.join("consolidated-00002-of-00002.safetensors"))
                    .unwrap();
            },
            "consolidated-00002-of-00002.safetensors",
        );

        refusal_case(
            |input| {
                let mut tensors = base.clone();
                add_bf16(
                    &mut tensors,
                    "layers.0.attention.foo_norm.weight",
                    &[256],
                    77,
                );
                write_toy_checkpoint(input, &params, &tensors);
            },
            "layers.0.attention.foo_norm.weight",
        );

        refusal_case(
            |input| {
                std::fs::create_dir_all(input).unwrap();
                write_metadata(input, &params);
                let duplicate = base
                    .iter()
                    .find(|tensor| tensor.name == "output.weight")
                    .unwrap()
                    .clone();
                write_shard(&input.join("one.safetensors"), &base);
                write_shard(&input.join("two.safetensors"), &[duplicate]);
            },
            "output.weight",
        );

        refusal_case(
            |input| {
                let mut tensors = base.clone();
                let target = tensors
                    .iter_mut()
                    .find(|tensor| tensor.name == "layers.0.attention.wq.weight")
                    .unwrap();
                target.shape = vec![128, 128];
                target.data = bf16_data(128 * 128, 11);
                write_toy_checkpoint(input, &params, &tensors);
            },
            "layers.0.attention.wq.weight",
        );

        {
            let tmp = tempdir().unwrap();
            let input = tmp.path().join("input");
            let mut tensors = base.clone();
            let target = tensors
                .iter_mut()
                .find(|tensor| tensor.name == "layers.0.attention.wq.weight")
                .unwrap();
            target.shape = vec![128, 128];
            target.data = bf16_data(128 * 128, 11);
            write_toy_checkpoint(&input, &params, &tensors);
            let error = refused(&input, &tmp.path().join("out.hfq"));
            assert!(error.contains("layers.0.attention.wq.weight"), "{error}");
            assert!(error.contains("[128, 128]"), "{error}");
            assert!(error.contains("[128, 256]"), "{error}");
        }

        {
            let tmp = tempdir().unwrap();
            let input = tmp.path().join("input");
            let mut tensors = base.clone();
            let target = tensors
                .iter_mut()
                .find(|tensor| tensor.name == "layers.3.router_biases")
                .unwrap();
            target.dtype = Dtype::BF16;
            target.data = bf16_data(target.shape.iter().product::<usize>(), 12);
            write_toy_checkpoint(&input, &params, &tensors);
            let error = refused(&input, &tmp.path().join("out.hfq"));
            assert!(error.contains("layers.3.router_biases"), "{error}");
            assert!(error.contains("found BF16, expected F32"), "{error}");
        }

        refusal_case(
            |input| {
                write_toy_checkpoint(input, &params, &base);
                let index_path = input.join("consolidated.safetensors.index.json");
                let mut index: Value =
                    serde_json::from_str(&std::fs::read_to_string(&index_path).unwrap()).unwrap();
                index["weight_map"]["ghost.weight"] =
                    json!("consolidated-00001-of-00002.safetensors");
                std::fs::write(index_path, serde_json::to_string(&index).unwrap()).unwrap();
            },
            "ghost.weight",
        );

        refusal_case(
            |input| {
                write_toy_checkpoint(input, &params, &base);
                let index_path = input.join("consolidated.safetensors.index.json");
                let mut index: Value =
                    serde_json::from_str(&std::fs::read_to_string(&index_path).unwrap()).unwrap();
                index["weight_map"]
                    .as_object_mut()
                    .unwrap()
                    .remove("layers.0.attention.wq.weight");
                std::fs::write(index_path, serde_json::to_string(&index).unwrap()).unwrap();
            },
            "layers.0.attention.wq.weight",
        );

        refusal_case(
            |input| {
                write_toy_checkpoint(input, &params, &base);
                std::fs::remove_file(input.join("tekken.json")).unwrap();
            },
            "tekken.json",
        );

        refusal_case(
            |input| {
                write_toy_checkpoint(input, &params, &base);
                std::fs::write(input.join("tekken.json"), "not json").unwrap();
            },
            "tekken.json",
        );
    }

    #[test]
    fn convert_accepts_missing_omit() {
        let tmp = tempdir().unwrap();
        let input = tmp.path().join("input");
        let params = toy_params();
        let expected = build_expected_set(&params).unwrap();
        let mut tensors = toy_tensors(&params);
        tensors.retain(|tensor| {
            expected
                .get(&tensor.name)
                .is_none_or(|exp| exp.action != TensorAction::Omit)
        });
        tensors.push(vision_tensor());
        write_toy_checkpoint(&input, &params, &tensors);
        let output = tmp.path().join("ok.hfq");
        let stats = convert_nemochonk_safetensors(&input, &output, NemochonkTrunk::Q8F16).unwrap();
        assert_eq!(stats.qscale_tensors, 0);
        let hfq = HfqFile::open(&output).unwrap();
        assert!(hfq
            .tensors()
            .iter()
            .all(|tensor| !tensor.name.ends_with(".qscale_weight")));
    }
}
