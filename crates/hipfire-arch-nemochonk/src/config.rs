// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 tibcsi0407
// hipfire — see LICENSE and NOTICE in the project root.

//! Typed `params.json` parser for Nemochonk Nano.
//!
//! Source: our own NemoChonk engine, written with AI help (Copyright (c) 2026
//! tibcsi0407, the same holder as the file's copyright line above).
//!
//! The config checks follow Radiance 2.11.0 `mistrallarge5.cpp` (commit 127f1647, Apache-2.0, https://github.com/m-max/radiance-halo-egpu).
//! Conventions follow Crucible v0.50.0 `docs/NEMOCHONK_DESIGN.md` (Apache-2.0, https://github.com/jaedync/crucible-strix-halo).
//!
//! Missing blocks and sizes, and unsupported values, are errors; values are
//! never inferred silently.

use serde::Deserialize;
use serde_json::Value;

/// Primary HFQ architecture id for Nemochonk Nano.
pub const ARCH_ID: u32 = 27;
/// Stable architecture name used by the loader and reset inventory.
pub const ARCHITECTURE_NAME: &str = "nemochonk";
/// Stable source model type.
pub const MODEL_TYPE: &str = "nemochonk";

/// Mixer kind for one block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MixerKind {
    /// GDP linear-attention mixer (`M`).
    Gdp,
    /// DSA sparse-attention mixer (`*`).
    Dsa,
}

/// FFN kind attached to a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FfnKind {
    /// Dense squared-ReLU FFN (`-`).
    Dense,
    /// Shortcut MoE (`E`).
    Moe,
}

/// One mixer + optional FFN block parsed from `hybrid_layer_pattern`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Block {
    /// Mixer kind.
    pub mixer: MixerKind,
    /// Sublayer index of the mixer (its tensor index and KV binding).
    pub mix: usize,
    /// Optional FFN kind.
    pub ffn: Option<FfnKind>,
    /// Sublayer index naming the FFN tensors: `mix` for `E` (shortcut MoE
    /// tensors live under the mixer index), the FFN sublayer index for `-`.
    pub ffn_at: Option<usize>,
}

/// GDP linear-attention parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct GdpConfig {
    pub n_qk_heads: usize,
    pub n_v_heads: usize,
    pub qk_head_dim: usize,
    pub v_head_dim: usize,
    pub conv_kernel_size: usize,
    pub output_gate: String,
    pub decay_activation: String,
    pub decay_lower_bound: Option<f32>,
    pub num_householder: usize,
}

/// DSA sparse-attention parameters.
///
/// The fp8 flags are kept for the weights loader; the oracle uses `topk`,
/// the top-level and indexer attention geometry, `norm_eps`, the sparse
/// path switches (`match_nope`, `ssmax_scaling`, `rope_head_dim`) and
/// `sharing`.
#[derive(Debug, Clone, PartialEq)]
pub struct DsaConfig {
    pub topk: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub rope_head_dim: usize,
    pub match_nope: bool,
    pub ssmax_scaling: bool,
    pub norm_eps: f32,
    /// Per-sublayer sharing list (`full` / `off`), one entry per sublayer.
    pub sharing: Vec<String>,
    pub fp8_indexer: bool,
    pub fp8_kv_cache: bool,
}

/// Shortcut-MoE parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct MoeConfig {
    pub route_every_n: usize,
    pub first_k_dense_replace: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub routed_scale: f32,
    pub expert_hidden_dim: usize,
    pub num_shared_experts: usize,
    pub expert_latent_dim: usize,
    pub expert_latent_rms_norm: bool,
    pub shortcut_moe_pos1: bool,
    /// Kept for the weights loader: names the stored expert format.
    pub experts_fake_quant: String,
    pub renorm_strategy: String,
    pub use_load_balancing_bias: bool,
    pub router_bias_space: String,
}

/// Wide-residual parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct WideResidualConfig {
    pub num_residuals: usize,
    pub wide_embedding: bool,
    pub write_init_scale: f32,
    pub retention_init: f32,
    pub retention_max_forget: f32,
}

/// Residual-stream parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct ResidualConfig {
    pub residual_discount: Option<f32>,
    pub wide_residual: Option<WideResidualConfig>,
}

/// Quantization metadata carried by `params.json`.
///
/// Kept for the weights loader; the oracle uses plain f32 weights.
#[derive(Debug, Clone, PartialEq)]
pub struct QuantizationConfig {
    pub qscheme_act: String,
    pub qformat_weight: String,
    pub qdynamic_act: bool,
    pub qscheme_weight: String,
    pub use_ue8m0_for_qscales: bool,
    pub block_size_out: usize,
    pub block_size_in: usize,
    pub quantize_kv_a: bool,
    pub qformat_act: String,
    pub quantize_attn_projections: bool,
    pub quantize_indexer_q_projection: bool,
}

/// MTP sidecar block parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct MtpConfig {
    pub n_layers: usize,
    pub norm_strategy: String,
    pub is_moe: bool,
    pub shortcut_moe: bool,
    pub nope: String,
    pub depth: usize,
}

/// Parsed Nemochonk Nano configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct NemochonkConfig {
    pub dim: usize,
    pub n_layers: usize,
    pub head_dim: usize,
    pub hidden_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub rope_theta: f32,
    pub norm_eps: f32,
    pub vocab_size: usize,
    pub tied_embeddings: bool,
    pub max_pos: usize,
    pub nope: String,
    pub ffn_type: String,
    pub squared_relu_tanh_clamp_scale: f32,
    /// Kept for the weights loader: output projection precision flag.
    pub unemb_logits_in_fp32: bool,
    pub layer_naming_convention: Option<String>,
    pub hybrid_layer_pattern: String,
    pub blocks: Vec<Block>,
    pub gdp: GdpConfig,
    pub dsa: DsaConfig,
    pub moe: MoeConfig,
    pub residual: ResidualConfig,
    pub quantization: QuantizationConfig,
    /// Present only when `params.json` carries an `mtp` block.
    pub mtp: Option<MtpConfig>,

    /// Shared FFN width mirrors the routed expert width; params does not name it.
    pub moe_shared_mi: usize,
    /// Expert latent RMS norm epsilon; it equals the global `norm_eps`.
    pub moe_latent_norm_eps: f32,
    /// L2 normalization epsilon for GDP Q and each K head.
    pub gdp_l2_eps: f32,
    /// Maximum retention forget per write.
    pub wide_residual_max_forget: f32,
}

fn missing(key: &str, supported: &str) -> String {
    format!("nemochonk: missing {key} (found: missing; supported: {supported})")
}

fn unsupported<V: std::fmt::Display>(key: &str, found: V, supported: &str) -> String {
    format!("nemochonk: {key} = {found} is unsupported (found: {found}; supported: {supported})")
}

fn req_usize(v: Option<usize>, key: &str, supported: &str) -> Result<usize, String> {
    v.ok_or_else(|| missing(key, supported))
}

fn req_pos_usize(v: Option<usize>, key: &str) -> Result<usize, String> {
    let n = req_usize(v, key, "integer >= 1")?;
    if n == 0 {
        Err(unsupported(key, n, "integer >= 1"))
    } else {
        Ok(n)
    }
}

fn req_f32(v: Option<f32>, key: &str, supported: &str) -> Result<f32, String> {
    v.ok_or_else(|| missing(key, supported))
}

fn check_null_only(v: Option<&Value>, key: &str) -> Result<(), String> {
    if let Some(val) = v {
        if !val.is_null() {
            return Err(unsupported(key, val, "null or missing"));
        }
    }
    Ok(())
}

fn check_true(v: Option<bool>, key: &str, default: bool) -> Result<bool, String> {
    let b = v.unwrap_or(default);
    if !b {
        Err(unsupported(key, b, "true"))
    } else {
        Ok(b)
    }
}

impl NemochonkConfig {
    /// Parse a raw `params.json` string.
    pub fn from_json(json: &str) -> Result<Self, String> {
        let raw: RawParams = serde_json::from_str(json)
            .map_err(|e| format!("nemochonk: params.json parse error: {e}"))?;
        Self::from_raw(raw)
    }

    fn from_raw(raw: RawParams) -> Result<Self, String> {
        let dim = req_pos_usize(raw.dim, "dim")?;
        let n_layers = req_pos_usize(raw.n_layers, "n_layers")?;
        let head_dim = req_pos_usize(raw.head_dim, "head_dim")?;
        let hidden_dim = req_pos_usize(raw.hidden_dim, "hidden_dim")?;
        let n_heads = req_pos_usize(raw.n_heads, "n_heads")?;
        let n_kv_heads = req_usize(raw.n_kv_heads, "n_kv_heads", "1")?;
        if n_kv_heads != 1 {
            return Err(unsupported("n_kv_heads", n_kv_heads, "1"));
        }
        let rope_theta = req_f32(raw.rope_theta, "rope_theta", "finite positive number")?;
        if !(rope_theta.is_finite() && rope_theta > 0.0) {
            return Err(unsupported(
                "rope_theta",
                rope_theta,
                "finite positive number",
            ));
        }
        let norm_eps = req_f32(raw.norm_eps, "norm_eps", "finite positive number")?;
        if !(norm_eps.is_finite() && norm_eps > 0.0) {
            return Err(unsupported("norm_eps", norm_eps, "finite positive number"));
        }
        let vocab_size = req_pos_usize(raw.vocab_size, "vocab_size")?;
        let tied_embeddings = req_usize(
            raw.tied_embeddings.map(|b| b as usize),
            "tied_embeddings",
            "false",
        )? != 0;
        if tied_embeddings {
            return Err(unsupported("tied_embeddings", true, "false"));
        }
        let max_pos = req_pos_usize(raw.max_position_embeddings, "max_position_embeddings")?;

        if let Some(v) = raw.ssmax_scaling {
            if v {
                return Err(unsupported("ssmax_scaling", v, "false or missing"));
            }
        }
        if let Some(v) = raw.lerope {
            if v {
                return Err(unsupported("lerope", v, "false or missing"));
            }
        }

        let nope = raw.nope.unwrap_or_else(|| "nope".into());
        if nope != "nope" {
            return Err(unsupported("nope", &nope, "\"nope\""));
        }
        let ffn_type = raw.ffn_type.unwrap_or_else(|| "squared_relu".into());
        if ffn_type != "squared_relu" {
            return Err(unsupported("ffn_type", &ffn_type, "\"squared_relu\""));
        }
        let clamp_scale = req_f32(
            raw.squared_relu_tanh_clamp_scale,
            "squared_relu_tanh_clamp_scale",
            "finite positive number",
        )?;
        if !(clamp_scale.is_finite() && clamp_scale > 0.0) {
            return Err(unsupported(
                "squared_relu_tanh_clamp_scale",
                clamp_scale,
                "finite positive number",
            ));
        }
        let unemb_logits_in_fp32 = raw.unemb_logits_in_fp32.unwrap_or(true);
        if let Some(conv) = &raw.layer_naming_convention {
            if conv != "megatron" {
                return Err(unsupported(
                    "layer_naming_convention",
                    conv,
                    "\"megatron\" or missing",
                ));
            }
        }
        check_null_only(raw.ragged_attention.as_ref(), "ragged_attention")?;
        check_null_only(raw.softmax_tanh_gating.as_ref(), "softmax_tanh_gating")?;
        check_null_only(raw.yarn.as_ref(), "yarn")?;
        check_null_only(raw.kv_sharing.as_ref(), "kv_sharing")?;

        let pattern = raw
            .hybrid_layer_pattern
            .ok_or_else(|| missing("hybrid_layer_pattern", "non-empty M/*/-/E pattern"))?;
        let blocks = parse_pattern(&pattern)?;
        if n_layers != pattern.chars().count() {
            return Err(format!(
                "nemochonk: n_layers = {n_layers} != hybrid_layer_pattern length {} is unsupported (found: n_layers {n_layers}, pattern length {}; supported: equal lengths)",
                pattern.chars().count(),
                pattern.chars().count()
            ));
        }
        let uses_gdp = blocks.iter().any(|b| b.mixer == MixerKind::Gdp);
        let uses_dsa = blocks.iter().any(|b| b.mixer == MixerKind::Dsa);
        let uses_moe = blocks.iter().any(|b| b.ffn == Some(FfnKind::Moe));

        let gdp = match raw.gdp {
            Some(g) => parse_gdp(g)?,
            None if uses_gdp => {
                return Err(missing(
                    "gdp",
                    "block required when hybrid_layer_pattern uses M",
                ));
            }
            None => GdpConfig {
                n_qk_heads: 0,
                n_v_heads: 0,
                qk_head_dim: 0,
                v_head_dim: 0,
                conv_kernel_size: 0,
                output_gate: "mamba2".into(),
                decay_activation: "softplus".into(),
                decay_lower_bound: None,
                num_householder: 0,
            },
        };
        let require_dsa = uses_dsa || raw.mtp.is_some();
        let dsa = match raw.dsa {
            Some(d) => parse_dsa(d, &pattern, n_layers)?,
            None if require_dsa => {
                return Err(missing(
                    "dsa",
                    "block required when hybrid_layer_pattern uses * or an mtp block is present",
                ));
            }
            None => DsaConfig {
                topk: 0,
                n_heads: 0,
                head_dim: 0,
                rope_head_dim: 0,
                match_nope: true,
                ssmax_scaling: false,
                norm_eps: 0.0,
                sharing: Vec::new(),
                fp8_indexer: false,
                fp8_kv_cache: false,
            },
        };
        let moe = match raw.moe {
            Some(m) => parse_moe(m)?,
            None if uses_moe => {
                return Err(missing(
                    "moe",
                    "block required when hybrid_layer_pattern uses E",
                ));
            }
            None => MoeConfig {
                route_every_n: 1,
                first_k_dense_replace: 0,
                num_experts: 0,
                num_experts_per_tok: 0,
                routed_scale: 0.0,
                expert_hidden_dim: 0,
                num_shared_experts: 0,
                expert_latent_dim: 0,
                expert_latent_rms_norm: true,
                shortcut_moe_pos1: true,
                experts_fake_quant: "mxfp4".into(),
                renorm_strategy: "NORMALIZED_SIGMOID".into(),
                use_load_balancing_bias: true,
                router_bias_space: "score".into(),
            },
        };

        let residual_raw = raw.residual.unwrap_or_default();
        if let Some(discount) = residual_raw.residual_discount {
            return Err(unsupported(
                "residual.residual_discount",
                discount,
                "null or missing",
            ));
        }
        let wide_raw = residual_raw.wide_residual.ok_or_else(|| {
            missing(
                "residual.wide_residual",
                "block required with num_residuals 3",
            )
        })?;
        let num_residuals = req_usize(
            wide_raw.num_residuals,
            "residual.wide_residual.num_residuals",
            "3",
        )?;
        if num_residuals != 3 {
            return Err(unsupported(
                "residual.wide_residual.num_residuals",
                num_residuals,
                "3",
            ));
        }
        let wide_embedding = wide_raw.wide_embedding.unwrap_or(false);
        if wide_embedding {
            return Err(unsupported(
                "residual.wide_residual.wide_embedding",
                wide_embedding,
                "false or missing",
            ));
        }
        let write_init_scale = req_f32(
            wide_raw.write_init_scale,
            "residual.wide_residual.write_init_scale",
            "finite positive number",
        )?;
        if !(write_init_scale.is_finite() && write_init_scale > 0.0) {
            return Err(unsupported(
                "residual.wide_residual.write_init_scale",
                write_init_scale,
                "finite positive number",
            ));
        }
        let retention_raw = wide_raw.retention.ok_or_else(|| {
            missing(
                "residual.wide_residual.retention",
                "block with init and max_forget",
            )
        })?;
        let retention_init = req_f32(
            retention_raw.init,
            "residual.wide_residual.retention.init",
            "number in [0, 1]",
        )?;
        if !(retention_init.is_finite() && (0.0..=1.0).contains(&retention_init)) {
            return Err(unsupported(
                "residual.wide_residual.retention.init",
                retention_init,
                "number in [0, 1]",
            ));
        }
        let retention_max_forget = req_f32(
            retention_raw.max_forget,
            "residual.wide_residual.retention.max_forget",
            "number in [0, 1]",
        )?;
        if !(retention_max_forget.is_finite() && (0.0..=1.0).contains(&retention_max_forget)) {
            return Err(unsupported(
                "residual.wide_residual.retention.max_forget",
                retention_max_forget,
                "number in [0, 1]",
            ));
        }
        let wide_residual = Some(WideResidualConfig {
            num_residuals,
            wide_embedding,
            write_init_scale,
            retention_init,
            retention_max_forget,
        });

        let mtp = match raw.mtp {
            Some(m) => Some(parse_mtp(m)?),
            None => None,
        };

        let moe_shared_mi = moe.expert_hidden_dim;
        let moe_latent_norm_eps = norm_eps;
        let wide_residual_max_forget = retention_max_forget;

        Ok(Self {
            dim,
            n_layers,
            head_dim,
            hidden_dim,
            n_heads,
            n_kv_heads,
            rope_theta,
            norm_eps,
            vocab_size,
            tied_embeddings,
            max_pos,
            nope,
            ffn_type,
            squared_relu_tanh_clamp_scale: clamp_scale,
            unemb_logits_in_fp32,
            layer_naming_convention: raw.layer_naming_convention,
            hybrid_layer_pattern: pattern,
            blocks,
            gdp,
            dsa,
            moe,
            residual: ResidualConfig {
                residual_discount: None,
                wide_residual,
            },
            quantization: QuantizationConfig {
                qscheme_act: raw.quantization.qscheme_act,
                qformat_weight: raw.quantization.qformat_weight,
                qdynamic_act: raw.quantization.qdynamic_act,
                qscheme_weight: raw.quantization.qscheme_weight,
                use_ue8m0_for_qscales: raw.quantization.use_ue8m0_for_qscales,
                block_size_out: raw.quantization.block_size_out,
                block_size_in: raw.quantization.block_size_in,
                quantize_kv_a: raw.quantization.quantize_kv_a,
                qformat_act: raw.quantization.qformat_act,
                quantize_attn_projections: raw.quantization.quantize_attn_projections,
                quantize_indexer_q_projection: raw.quantization.quantize_indexer_q_projection,
            },
            mtp,
            moe_shared_mi,
            moe_latent_norm_eps,
            gdp_l2_eps: 1e-6,
            wide_residual_max_forget,
        })
    }

    /// Number of GDP mixer blocks.
    pub fn n_gdp(&self) -> usize {
        self.blocks
            .iter()
            .filter(|b| b.mixer == MixerKind::Gdp)
            .count()
    }

    /// Number of DSA mixer blocks.
    pub fn n_dsa(&self) -> usize {
        self.blocks
            .iter()
            .filter(|b| b.mixer == MixerKind::Dsa)
            .count()
    }

    /// Number of dense FFN blocks.
    pub fn n_dense(&self) -> usize {
        self.blocks
            .iter()
            .filter(|b| b.ffn == Some(FfnKind::Dense))
            .count()
    }

    /// Number of shortcut-MoE blocks.
    pub fn n_moe(&self) -> usize {
        self.blocks
            .iter()
            .filter(|b| b.ffn == Some(FfnKind::Moe))
            .count()
    }
}

fn parse_gdp(g: RawGdp) -> Result<GdpConfig, String> {
    let n_qk_heads = req_pos_usize(g.n_qk_heads, "gdp.n_qk_heads")?;
    let n_v_heads = req_pos_usize(g.n_v_heads, "gdp.n_v_heads")?;
    if n_qk_heads != n_v_heads {
        return Err(format!(
            "nemochonk: gdp.n_qk_heads = {n_qk_heads} != gdp.n_v_heads = {n_v_heads} is unsupported (found: {n_qk_heads} and {n_v_heads}; supported: equal values)"
        ));
    }
    let qk_head_dim = req_pos_usize(g.qk_head_dim, "gdp.qk_head_dim")?;
    let v_head_dim = req_pos_usize(g.v_head_dim, "gdp.v_head_dim")?;
    let conv_kernel_size = req_pos_usize(g.conv_kernel_size, "gdp.conv_kernel_size")?;
    let num_householder = req_pos_usize(g.num_householder, "gdp.num_householder")?;
    let output_gate = g.output_gate.unwrap_or_else(|| "mamba2".into());
    if output_gate != "mamba2" {
        return Err(unsupported("gdp.output_gate", &output_gate, "\"mamba2\""));
    }
    let decay = g.decay.unwrap_or_default();
    let decay_activation = decay.activation.unwrap_or_else(|| "softplus".into());
    if decay_activation != "softplus" {
        return Err(unsupported(
            "gdp.decay.activation",
            &decay_activation,
            "\"softplus\"",
        ));
    }
    if let Some(lower) = decay.lower_bound {
        return Err(unsupported(
            "gdp.decay.lower_bound",
            lower,
            "null or missing",
        ));
    }
    Ok(GdpConfig {
        n_qk_heads,
        n_v_heads,
        qk_head_dim,
        v_head_dim,
        conv_kernel_size,
        output_gate,
        decay_activation,
        decay_lower_bound: None,
        num_householder,
    })
}

fn parse_dsa(d: RawDsa, pattern: &str, n_layers: usize) -> Result<DsaConfig, String> {
    let topk = req_pos_usize(d.topk, "dsa.topk")?;
    let n_heads = req_pos_usize(d.n_heads, "dsa.n_heads")?;
    let head_dim = req_pos_usize(d.head_dim, "dsa.head_dim")?;
    let rope_head_dim = req_usize(d.rope_head_dim, "dsa.rope_head_dim", "integer >= 0")?;
    let match_nope = d.match_nope.unwrap_or(true);
    let ssmax_scaling = d.ssmax_scaling.unwrap_or(false);
    let norm_eps = req_f32(d.norm_eps, "dsa.norm_eps", "finite positive number")?;
    if !(norm_eps.is_finite() && norm_eps > 0.0) {
        return Err(unsupported(
            "dsa.norm_eps",
            norm_eps,
            "finite positive number",
        ));
    }
    let sharing_str = d.sharing.ok_or_else(|| {
        missing(
            "dsa.sharing",
            "one comma-separated string with one full/off entry per layer",
        )
    })?;
    let sharing: Vec<String> = sharing_str
        .split(',')
        .map(|s| s.trim().to_string())
        .collect();
    if sharing.len() != n_layers {
        return Err(unsupported(
            "dsa.sharing",
            format!("{} entries", sharing.len()),
            &format!("{n_layers} comma-separated entries"),
        ));
    }
    for (i, s) in sharing.iter().enumerate() {
        if s != "full" && s != "off" {
            return Err(unsupported(
                "dsa.sharing",
                format!("entry[{i}] = {s:?}"),
                "\"full\" or \"off\"",
            ));
        }
        let want = if pattern.chars().nth(i) == Some('*') {
            "full"
        } else {
            "off"
        };
        if s != want {
            return Err(unsupported(
                "dsa.sharing",
                format!("entry[{i}] = {s:?}"),
                &format!("\"{want}\" for hybrid_layer_pattern char {i}"),
            ));
        }
    }
    Ok(DsaConfig {
        topk,
        n_heads,
        head_dim,
        rope_head_dim,
        match_nope,
        ssmax_scaling,
        norm_eps,
        sharing,
        fp8_indexer: d.fp8_indexer.unwrap_or(false),
        fp8_kv_cache: d.fp8_kv_cache.unwrap_or(false),
    })
}

fn parse_moe(m: RawMoe) -> Result<MoeConfig, String> {
    let num_experts = req_pos_usize(m.num_experts, "moe.num_experts")?;
    let num_experts_per_tok = req_usize(
        m.num_experts_per_tok,
        "moe.num_experts_per_tok",
        &format!("integer in 1..={num_experts}"),
    )?;
    if num_experts_per_tok == 0 || num_experts_per_tok > num_experts {
        return Err(unsupported(
            "moe.num_experts_per_tok",
            num_experts_per_tok,
            &format!("integer in 1..={num_experts}"),
        ));
    }
    let routed_scale = req_f32(m.routed_scale, "moe.routed_scale", "finite positive number")?;
    if !(routed_scale.is_finite() && routed_scale > 0.0) {
        return Err(unsupported(
            "moe.routed_scale",
            routed_scale,
            "finite positive number",
        ));
    }
    let expert_hidden_dim = req_pos_usize(m.expert_hidden_dim, "moe.expert_hidden_dim")?;
    let expert_latent_dim = req_pos_usize(m.expert_latent_dim, "moe.expert_latent_dim")?;
    let num_shared_experts = req_usize(m.num_shared_experts, "moe.num_shared_experts", "1")?;
    if num_shared_experts != 1 {
        return Err(unsupported(
            "moe.num_shared_experts",
            num_shared_experts,
            "1",
        ));
    }
    let first_k_dense_replace =
        req_usize(m.first_k_dense_replace, "moe.first_k_dense_replace", "0")?;
    if first_k_dense_replace != 0 {
        return Err(unsupported(
            "moe.first_k_dense_replace",
            first_k_dense_replace,
            "0",
        ));
    }
    let route_every_n = req_usize(m.route_every_n, "moe.route_every_n", "1")?;
    if route_every_n != 1 {
        return Err(unsupported("moe.route_every_n", route_every_n, "1"));
    }
    let expert_latent_rms_norm =
        check_true(m.expert_latent_rms_norm, "moe.expert_latent_rms_norm", true)?;
    let shortcut_moe_pos1 = check_true(m.shortcut_moe_pos1, "moe.shortcut_moe_pos1", true)?;
    let use_load_balancing_bias = check_true(
        m.use_load_balancing_bias,
        "moe.use_load_balancing_bias",
        true,
    )?;
    let renorm_strategy = m
        .renorm_strategy
        .unwrap_or_else(|| "NORMALIZED_SIGMOID".into());
    if renorm_strategy != "NORMALIZED_SIGMOID" {
        return Err(unsupported(
            "moe.renorm_strategy",
            &renorm_strategy,
            "\"NORMALIZED_SIGMOID\"",
        ));
    }
    let router_bias_space = m.router_bias_space.unwrap_or_else(|| "score".into());
    if router_bias_space != "score" {
        return Err(unsupported(
            "moe.router_bias_space",
            &router_bias_space,
            "\"score\"",
        ));
    }
    let experts_fake_quant = m.experts_fake_quant.unwrap_or_else(|| "mxfp4".into());
    Ok(MoeConfig {
        route_every_n,
        first_k_dense_replace,
        num_experts,
        num_experts_per_tok,
        routed_scale,
        expert_hidden_dim,
        num_shared_experts,
        expert_latent_dim,
        expert_latent_rms_norm,
        shortcut_moe_pos1,
        experts_fake_quant,
        renorm_strategy,
        use_load_balancing_bias,
        router_bias_space,
    })
}

fn parse_mtp(m: RawMtp) -> Result<MtpConfig, String> {
    let n_layers = req_usize(m.n_layers, "mtp.n_layers", "1")?;
    if n_layers != 1 {
        return Err(unsupported("mtp.n_layers", n_layers, "1"));
    }
    let norm_strategy = m
        .norm_strategy
        .ok_or_else(|| missing("mtp.norm_strategy", "\"megatron\""))?;
    if norm_strategy != "megatron" {
        return Err(unsupported(
            "mtp.norm_strategy",
            &norm_strategy,
            "\"megatron\"",
        ));
    }
    let is_moe = m.is_moe.ok_or_else(|| missing("mtp.is_moe", "true"))?;
    if !is_moe {
        return Err(unsupported("mtp.is_moe", is_moe, "true"));
    }
    let shortcut_moe = m
        .shortcut_moe
        .ok_or_else(|| missing("mtp.shortcut_moe", "true"))?;
    if !shortcut_moe {
        return Err(unsupported("mtp.shortcut_moe", shortcut_moe, "true"));
    }
    let nope = m.nope.ok_or_else(|| missing("mtp.nope", "\"nope\""))?;
    if nope != "nope" {
        return Err(unsupported("mtp.nope", &nope, "\"nope\""));
    }
    let depth = req_usize(m.depth, "mtp.depth", "integer >= 0")?;
    Ok(MtpConfig {
        n_layers,
        norm_strategy,
        is_moe,
        shortcut_moe,
        nope,
        depth,
    })
}

fn parse_pattern(pattern: &str) -> Result<Vec<Block>, String> {
    let mut out: Vec<Block> = Vec::new();
    for (i, c) in pattern.chars().enumerate() {
        match c {
            'M' | '*' => {
                out.push(Block {
                    mixer: if c == 'M' {
                        MixerKind::Gdp
                    } else {
                        MixerKind::Dsa
                    },
                    mix: i,
                    ffn: None,
                    ffn_at: None,
                });
            }
            '-' | 'E' => {
                let Some(last) = out.last_mut() else {
                    return Err(format!(
                        "nemochonk: hybrid_layer_pattern = {pattern:?} is unsupported (found: FFN symbol {c:?} at {i} with no preceding mixer; supported: FFN symbol immediately after a mixer)"
                    ));
                };
                if last.ffn.is_some() || last.mix + 1 != i {
                    return Err(format!(
                        "nemochonk: hybrid_layer_pattern = {pattern:?} is unsupported (found: FFN symbol {c:?} at {i} not immediately after a mixer without FFN; supported: one FFN symbol immediately after each mixer)"
                    ));
                }
                let ffn = if c == '-' {
                    FfnKind::Dense
                } else {
                    FfnKind::Moe
                };
                last.ffn = Some(ffn);
                last.ffn_at = Some(if c == 'E' { last.mix } else { i });
            }
            _ => {
                return Err(format!(
                    "nemochonk: hybrid_layer_pattern = {pattern:?} is unsupported (found: char {c:?} at {i}; supported: M, *, -, E)"
                ));
            }
        }
    }
    if out.is_empty() {
        return Err(unsupported(
            "hybrid_layer_pattern",
            "\"\"",
            "non-empty M/*/-/E pattern",
        ));
    }
    Ok(out)
}

// ── Raw serde shapes ────────────────────────────────────────────────────

#[derive(Debug, Deserialize)]
struct RawParams {
    #[serde(default)]
    dim: Option<usize>,
    #[serde(default)]
    n_layers: Option<usize>,
    #[serde(default)]
    head_dim: Option<usize>,
    #[serde(default)]
    hidden_dim: Option<usize>,
    #[serde(default)]
    n_heads: Option<usize>,
    #[serde(default)]
    n_kv_heads: Option<usize>,
    #[serde(default)]
    rope_theta: Option<f32>,
    #[serde(default)]
    norm_eps: Option<f32>,
    #[serde(default)]
    vocab_size: Option<usize>,
    #[serde(default)]
    tied_embeddings: Option<bool>,
    #[serde(default)]
    max_position_embeddings: Option<usize>,
    #[serde(default)]
    nope: Option<String>,
    #[serde(default)]
    ssmax_scaling: Option<bool>,
    #[serde(default)]
    lerope: Option<bool>,
    #[serde(default)]
    hybrid_layer_pattern: Option<String>,
    #[serde(default)]
    layer_naming_convention: Option<String>,
    #[serde(default)]
    ffn_type: Option<String>,
    #[serde(default)]
    squared_relu_tanh_clamp_scale: Option<f32>,
    #[serde(default)]
    unemb_logits_in_fp32: Option<bool>,
    #[serde(default)]
    ragged_attention: Option<Value>,
    #[serde(default)]
    softmax_tanh_gating: Option<Value>,
    #[serde(default)]
    yarn: Option<Value>,
    #[serde(default)]
    kv_sharing: Option<Value>,
    #[serde(default)]
    gdp: Option<RawGdp>,
    #[serde(default)]
    dsa: Option<RawDsa>,
    #[serde(default)]
    moe: Option<RawMoe>,
    #[serde(default)]
    residual: Option<RawResidual>,
    #[serde(default)]
    quantization: RawQuantization,
    #[serde(default)]
    mtp: Option<RawMtp>,
}

#[derive(Debug, Default, Deserialize)]
struct RawGdp {
    #[serde(default)]
    n_qk_heads: Option<usize>,
    #[serde(default)]
    n_v_heads: Option<usize>,
    #[serde(default)]
    qk_head_dim: Option<usize>,
    #[serde(default)]
    v_head_dim: Option<usize>,
    #[serde(default)]
    conv_kernel_size: Option<usize>,
    #[serde(default)]
    output_gate: Option<String>,
    #[serde(default)]
    decay: Option<RawDecay>,
    #[serde(default)]
    num_householder: Option<usize>,
}

#[derive(Debug, Default, Deserialize)]
struct RawDecay {
    #[serde(default)]
    activation: Option<String>,
    #[serde(default)]
    lower_bound: Option<f32>,
}

#[derive(Debug, Default, Deserialize)]
struct RawDsa {
    #[serde(default)]
    topk: Option<usize>,
    #[serde(default)]
    n_heads: Option<usize>,
    #[serde(default)]
    head_dim: Option<usize>,
    #[serde(default)]
    rope_head_dim: Option<usize>,
    #[serde(default)]
    match_nope: Option<bool>,
    #[serde(default)]
    ssmax_scaling: Option<bool>,
    #[serde(default)]
    norm_eps: Option<f32>,
    #[serde(default)]
    sharing: Option<String>,
    #[serde(default)]
    fp8_indexer: Option<bool>,
    #[serde(default)]
    fp8_kv_cache: Option<bool>,
}

#[derive(Debug, Default, Deserialize)]
struct RawMoe {
    #[serde(default)]
    route_every_n: Option<usize>,
    #[serde(default)]
    first_k_dense_replace: Option<usize>,
    #[serde(default)]
    num_experts: Option<usize>,
    #[serde(default)]
    num_experts_per_tok: Option<usize>,
    #[serde(default)]
    routed_scale: Option<f32>,
    #[serde(default)]
    expert_hidden_dim: Option<usize>,
    #[serde(default)]
    num_shared_experts: Option<usize>,
    #[serde(default)]
    expert_latent_dim: Option<usize>,
    #[serde(default)]
    expert_latent_rms_norm: Option<bool>,
    #[serde(default)]
    shortcut_moe_pos1: Option<bool>,
    #[serde(default)]
    experts_fake_quant: Option<String>,
    #[serde(default)]
    renorm_strategy: Option<String>,
    #[serde(default)]
    use_load_balancing_bias: Option<bool>,
    #[serde(default)]
    router_bias_space: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct RawResidual {
    #[serde(default)]
    residual_discount: Option<f32>,
    #[serde(default)]
    wide_residual: Option<RawWideResidual>,
}

#[derive(Debug, Default, Deserialize)]
struct RawWideResidual {
    #[serde(default)]
    num_residuals: Option<usize>,
    #[serde(default)]
    wide_embedding: Option<bool>,
    #[serde(default)]
    write_init_scale: Option<f32>,
    #[serde(default)]
    retention: Option<RawRetention>,
}

#[derive(Debug, Default, Deserialize)]
struct RawRetention {
    #[serde(default)]
    init: Option<f32>,
    #[serde(default)]
    max_forget: Option<f32>,
}

#[derive(Debug, Default, Deserialize)]
struct RawMtp {
    #[serde(default)]
    n_layers: Option<usize>,
    #[serde(default)]
    norm_strategy: Option<String>,
    #[serde(default)]
    is_moe: Option<bool>,
    #[serde(default)]
    shortcut_moe: Option<bool>,
    #[serde(default)]
    nope: Option<String>,
    #[serde(default)]
    depth: Option<usize>,
}

#[derive(Debug, Default, Deserialize)]
struct RawQuantization {
    #[serde(default)]
    qscheme_act: String,
    #[serde(default)]
    qformat_weight: String,
    #[serde(default)]
    qdynamic_act: bool,
    #[serde(default)]
    qscheme_weight: String,
    #[serde(default)]
    use_ue8m0_for_qscales: bool,
    #[serde(default)]
    block_size_out: usize,
    #[serde(default)]
    block_size_in: usize,
    #[serde(default)]
    quantize_kv_a: bool,
    #[serde(default)]
    qformat_act: String,
    #[serde(default)]
    quantize_attn_projections: bool,
    #[serde(default)]
    quantize_indexer_q_projection: bool,
}

#[cfg(test)]
pub(crate) use tests::NANO_PARAMS_JSON;

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    pub(crate) const NANO_PARAMS_JSON: &str = r#"{
        "dim": 3072,
        "n_layers": 72,
        "head_dim": 256,
        "hidden_dim": 12288,
        "n_heads": 16,
        "n_kv_heads": 1,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": 262144,
        "tied_embeddings": false,
        "max_position_embeddings": 1048576,
        "nope": "nope",
        "ssmax_scaling": false,
        "lerope": false,
        "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": true,
        "ragged_attention": null,
        "softmax_tanh_gating": null,
        "yarn": null,
        "kv_sharing": null,
        "gdp": {
            "n_qk_heads": 24,
            "n_v_heads": 24,
            "qk_head_dim": 128,
            "v_head_dim": 64,
            "conv_kernel_size": 4,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": null},
            "num_householder": 3
        },
        "dsa": {
            "topk": 2048,
            "n_heads": 4,
            "head_dim": 128,
            "rope_head_dim": 0,
            "match_nope": true,
            "ssmax_scaling": false,
            "norm_eps": 1e-6,
            "sharing": "off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off",
            "fp8_indexer": true,
            "fp8_kv_cache": true
        },
        "moe": {
            "route_every_n": 1,
            "first_k_dense_replace": 0,
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "routed_scale": 3.16,
            "expert_hidden_dim": 4096,
            "num_shared_experts": 1,
            "expert_latent_dim": 768,
            "expert_latent_rms_norm": true,
            "shortcut_moe_pos1": true,
            "experts_fake_quant": "mxfp4",
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": true,
            "router_bias_space": "score"
        },
        "residual": {
            "residual_discount": null,
            "wide_residual": {
                "num_residuals": 3,
                "wide_embedding": false,
                "write_init_scale": 0.01,
                "retention": {"init": 0.999, "max_forget": 0.1}
            }
        },
        "mtp": {
            "n_layers": 1,
            "norm_strategy": "megatron",
            "is_moe": true,
            "shortcut_moe": true,
            "nope": "nope",
            "depth": 3
        },
        "quantization": {
            "qscheme_act": "BLOCK",
            "qformat_weight": "fp8_e4m3",
            "qdynamic_act": true,
            "qscheme_weight": "BLOCK",
            "use_ue8m0_for_qscales": true,
            "block_size_out": 1,
            "block_size_in": 32,
            "quantize_kv_a": false,
            "qformat_act": "fp8_e4m3",
            "quantize_attn_projections": true,
            "quantize_indexer_q_projection": true
        }
    }"#;

    #[test]
    fn parses_nano_params() {
        let cfg = NemochonkConfig::from_json(NANO_PARAMS_JSON).expect("Nano params parse");

        assert_eq!(cfg.dim, 3072);
        assert_eq!(cfg.n_layers, 72);
        assert_eq!(cfg.head_dim, 256);
        assert_eq!(cfg.hidden_dim, 12288);
        assert_eq!(cfg.n_heads, 16);
        assert_eq!(cfg.n_kv_heads, 1);
        assert_eq!(cfg.rope_theta, 10000.0);
        assert_eq!(cfg.norm_eps, 1e-5);
        assert_eq!(cfg.vocab_size, 262144);
        assert!(!cfg.tied_embeddings);
        assert_eq!(cfg.max_pos, 1048576);
        assert_eq!(cfg.nope, "nope");
        assert_eq!(cfg.ffn_type, "squared_relu");
        assert_eq!(cfg.squared_relu_tanh_clamp_scale, 16.0);
        assert!(cfg.unemb_logits_in_fp32);
        assert_eq!(cfg.layer_naming_convention.as_deref(), Some("megatron"));

        assert_eq!(cfg.blocks.len(), 40);
        assert_eq!(cfg.n_gdp(), 32);
        assert_eq!(cfg.n_dsa(), 8);
        assert_eq!(cfg.n_dense(), 4);
        assert_eq!(cfg.n_moe(), 28);
        // 4 M-, 8 M, 8 *E, 20 ME.
        assert_eq!(
            cfg.blocks
                .iter()
                .filter(|b| b.mixer == MixerKind::Gdp && b.ffn == Some(FfnKind::Dense))
                .count(),
            4
        );
        assert_eq!(
            cfg.blocks
                .iter()
                .filter(|b| b.mixer == MixerKind::Gdp && b.ffn.is_none())
                .count(),
            8
        );
        assert_eq!(
            cfg.blocks
                .iter()
                .filter(|b| b.mixer == MixerKind::Dsa && b.ffn == Some(FfnKind::Moe))
                .count(),
            8
        );
        assert_eq!(
            cfg.blocks
                .iter()
                .filter(|b| b.mixer == MixerKind::Gdp && b.ffn == Some(FfnKind::Moe))
                .count(),
            20
        );
        // MoE tensors live under the mixer index; dense FFN under its own sublayer.
        let first = cfg.blocks[0];
        assert_eq!(first.mixer, MixerKind::Gdp);
        assert_eq!(first.mix, 0);
        assert_eq!(first.ffn, Some(FfnKind::Dense));
        assert_eq!(first.ffn_at, Some(1));
        let dsa = cfg
            .blocks
            .iter()
            .find(|b| b.mixer == MixerKind::Dsa)
            .unwrap();
        assert_eq!(dsa.mix, 5);
        assert_eq!(dsa.ffn, Some(FfnKind::Moe));
        assert_eq!(dsa.ffn_at, Some(5));

        assert_eq!(cfg.gdp.n_qk_heads, 24);
        assert_eq!(cfg.gdp.n_v_heads, 24);
        assert_eq!(cfg.gdp.qk_head_dim, 128);
        assert_eq!(cfg.gdp.v_head_dim, 64);
        assert_eq!(cfg.gdp.conv_kernel_size, 4);
        assert_eq!(cfg.gdp.output_gate, "mamba2");
        assert_eq!(cfg.gdp.decay_activation, "softplus");
        assert_eq!(cfg.gdp.decay_lower_bound, None);
        assert_eq!(cfg.gdp.num_householder, 3);
        assert_eq!(cfg.gdp_l2_eps, 1e-6);

        assert_eq!(cfg.dsa.topk, 2048);
        assert_eq!(cfg.dsa.n_heads, 4);
        assert_eq!(cfg.dsa.head_dim, 128);
        assert_eq!(cfg.dsa.rope_head_dim, 0);
        assert!(cfg.dsa.match_nope);
        assert_eq!(cfg.dsa.norm_eps, 1e-6);
        assert_eq!(cfg.dsa.sharing.len(), 72);
        assert_eq!(cfg.dsa.sharing[5], "full");
        assert_eq!(cfg.dsa.sharing[0], "off");
        for (i, c) in cfg.hybrid_layer_pattern.chars().enumerate() {
            let expected = if c == '*' { "full" } else { "off" };
            assert_eq!(cfg.dsa.sharing[i], expected, "sharing[{i}]");
        }
        assert!(cfg.dsa.fp8_indexer);
        assert!(cfg.dsa.fp8_kv_cache);

        assert_eq!(cfg.moe.num_experts, 512);
        assert_eq!(cfg.moe.num_experts_per_tok, 10);
        assert_eq!(cfg.moe.routed_scale, 3.16);
        assert_eq!(cfg.moe.expert_hidden_dim, 4096);
        assert_eq!(cfg.moe.num_shared_experts, 1);
        assert_eq!(cfg.moe.expert_latent_dim, 768);
        assert!(cfg.moe.expert_latent_rms_norm);
        assert!(cfg.moe.shortcut_moe_pos1);
        assert_eq!(cfg.moe.experts_fake_quant, "mxfp4");
        assert_eq!(cfg.moe.renorm_strategy, "NORMALIZED_SIGMOID");
        assert!(cfg.moe.use_load_balancing_bias);
        assert_eq!(cfg.moe.router_bias_space, "score");
        assert_eq!(cfg.moe.first_k_dense_replace, 0);
        assert_eq!(cfg.moe.route_every_n, 1);
        assert_eq!(cfg.moe_shared_mi, 4096);
        assert_eq!(cfg.moe_latent_norm_eps, 1e-5);

        assert_eq!(cfg.residual.residual_discount, None);
        let wide = cfg.residual.wide_residual.as_ref().unwrap();
        assert_eq!(wide.num_residuals, 3);
        assert!(!wide.wide_embedding);
        assert_eq!(wide.write_init_scale, 0.01);
        assert_eq!(wide.retention_init, 0.999);
        assert_eq!(wide.retention_max_forget, 0.1);
        assert_eq!(cfg.wide_residual_max_forget, 0.1);

        let mtp = cfg.mtp.as_ref().expect("mtp block");
        assert_eq!(mtp.n_layers, 1);
        assert_eq!(mtp.norm_strategy, "megatron");
        assert!(mtp.is_moe);
        assert!(mtp.shortcut_moe);
        assert_eq!(mtp.nope, "nope");
        assert_eq!(mtp.depth, 3);

        assert_eq!(cfg.quantization.qscheme_act, "BLOCK");
        assert_eq!(cfg.quantization.qformat_weight, "fp8_e4m3");
        assert!(cfg.quantization.qdynamic_act);
        assert_eq!(cfg.quantization.qscheme_weight, "BLOCK");
        assert!(cfg.quantization.use_ue8m0_for_qscales);
        assert_eq!(cfg.quantization.block_size_out, 1);
        assert_eq!(cfg.quantization.block_size_in, 32);
        assert!(!cfg.quantization.quantize_kv_a);
        assert_eq!(cfg.quantization.qformat_act, "fp8_e4m3");
        assert!(cfg.quantization.quantize_attn_projections);
        assert!(cfg.quantization.quantize_indexer_q_projection);
    }

    #[test]
    fn parses_minimal_toy_params() {
        let json = r#"{
            "dim": 32,
            "n_layers": 4,
            "head_dim": 8,
            "hidden_dim": 64,
            "n_heads": 4,
            "n_kv_heads": 1,
            "rope_theta": 10000.0,
            "norm_eps": 1e-5,
            "vocab_size": 128,
            "tied_embeddings": false,
            "max_position_embeddings": 2048,
            "hybrid_layer_pattern": "M-ME",
            "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0,
            "unemb_logits_in_fp32": true,
            "gdp": {
                "n_qk_heads": 2,
                "n_v_heads": 2,
                "qk_head_dim": 8,
                "v_head_dim": 8,
                "conv_kernel_size": 4,
                "output_gate": "mamba2",
                "decay": {"activation": "softplus", "lower_bound": null},
                "num_householder": 3
            },
            "moe": {
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "routed_scale": 1.0,
                "expert_hidden_dim": 16,
                "num_shared_experts": 1,
                "expert_latent_dim": 16,
                "expert_latent_rms_norm": true,
                "shortcut_moe_pos1": true,
                "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": true,
                "router_bias_space": "score",
                "first_k_dense_replace": 0,
                "route_every_n": 1
            },
            "residual": {
                "residual_discount": null,
                "wide_residual": {
                    "num_residuals": 3,
                    "wide_embedding": false,
                    "write_init_scale": 0.01,
                    "retention": {"init": 0.999, "max_forget": 0.1}
                }
            }
        }"#;
        let cfg = NemochonkConfig::from_json(json).expect("toy params parse");
        assert_eq!(cfg.dim, 32);
        assert_eq!(cfg.n_layers, 4);
        assert_eq!(cfg.max_pos, 2048);
        assert_eq!(cfg.blocks.len(), 2);
        assert_eq!(cfg.blocks[0].mixer, MixerKind::Gdp);
        assert_eq!(cfg.blocks[0].ffn, Some(FfnKind::Dense));
        assert_eq!(cfg.blocks[0].ffn_at, Some(1));
        assert_eq!(cfg.blocks[1].mixer, MixerKind::Gdp);
        assert_eq!(cfg.blocks[1].ffn, Some(FfnKind::Moe));
        assert_eq!(cfg.blocks[1].ffn_at, Some(2));
        assert_eq!(cfg.moe.num_experts, 4);
        assert_eq!(cfg.moe.num_experts_per_tok, 2);
        assert_eq!(cfg.moe.expert_hidden_dim, 16);
        assert_eq!(cfg.moe_shared_mi, 16);
        assert_eq!(cfg.moe_latent_norm_eps, 1e-5);
        assert_eq!(cfg.gdp_l2_eps, 1e-6);
        let wide = cfg.residual.wide_residual.as_ref().unwrap();
        assert_eq!(wide.num_residuals, 3);
        assert_eq!(wide.retention_max_forget, 0.1);
        assert_eq!(cfg.wide_residual_max_forget, 0.1);
        assert_eq!(cfg.mtp, None);
    }

    #[test]
    fn rejects_bad_patterns_and_validation() {
        let base = r#"{
            "dim": 32, "n_layers": 2, "head_dim": 8, "hidden_dim": 64,
            "n_heads": 4, "n_kv_heads": 1, "rope_theta": 10000.0,
            "norm_eps": 1e-5, "vocab_size": 128, "tied_embeddings": false,
            "max_position_embeddings": 2048, "hybrid_layer_pattern": "M-",
            "squared_relu_tanh_clamp_scale": 16.0,
            "gdp": {
                "n_qk_heads": 1, "n_v_heads": 1, "qk_head_dim": 8,
                "v_head_dim": 8, "conv_kernel_size": 1,
                "output_gate": "mamba2",
                "decay": {"activation": "softplus", "lower_bound": null},
                "num_householder": 1
            },
            "residual": {
                "residual_discount": null,
                "wide_residual": {
                    "num_residuals": 3, "wide_embedding": false,
                    "write_init_scale": 0.01,
                    "retention": {"init": 0.999, "max_forget": 0.1}
                }
            }
        }"#;
        assert!(NemochonkConfig::from_json(base).is_ok());
        let bad = base.replace("\"M-\"", "\"M--\"");
        assert!(NemochonkConfig::from_json(&bad).is_err());
        let bad = base.replace("\"M-\"", "\"E-\"");
        assert!(NemochonkConfig::from_json(&bad).is_err());
        let bad = base.replace("\"n_layers\": 2", "\"n_layers\": 3");
        assert!(NemochonkConfig::from_json(&bad).is_err());
        let bad = base.replace("\"tied_embeddings\": false", "\"tied_embeddings\": true");
        assert!(NemochonkConfig::from_json(&bad).is_err());
    }

    struct Case {
        name: &'static str,
        key: &'static str,
        path: &'static [&'static str],
        value: Option<Value>,
    }

    fn edit(v: &mut Value, path: &[&str], value: Option<Value>) {
        let (last, parents) = path.split_last().expect("non-empty path");
        let mut cur = v;
        for p in parents {
            cur = cur.get_mut(*p).expect("path parent exists");
        }
        let obj = cur.as_object_mut().expect("object parent");
        match value {
            Some(val) => {
                obj.insert((*last).to_string(), val);
            }
            None => {
                obj.remove(*last);
            }
        }
    }

    #[test]
    fn rejects_one_changed_parameter_per_rule() {
        let base: Value = serde_json::from_str(NANO_PARAMS_JSON).unwrap();
        let sharing = base["dsa"]["sharing"].as_str().unwrap().to_string();
        let bad_sharing_position = sharing.replacen("off", "full", 1);

        let cases = vec![
            // Missing blocks and sizes.
            Case {
                name: "missing gdp block",
                key: "gdp",
                path: &["gdp"],
                value: None,
            },
            Case {
                name: "missing moe block",
                key: "moe",
                path: &["moe"],
                value: None,
            },
            Case {
                name: "missing dsa block",
                key: "dsa",
                path: &["dsa"],
                value: None,
            },
            Case {
                name: "missing wide_residual block",
                key: "residual.wide_residual",
                path: &["residual", "wide_residual"],
                value: None,
            },
            Case {
                name: "missing dim",
                key: "dim",
                path: &["dim"],
                value: None,
            },
            Case {
                name: "missing n_layers",
                key: "n_layers",
                path: &["n_layers"],
                value: None,
            },
            Case {
                name: "missing head_dim",
                key: "head_dim",
                path: &["head_dim"],
                value: None,
            },
            Case {
                name: "missing hidden_dim",
                key: "hidden_dim",
                path: &["hidden_dim"],
                value: None,
            },
            Case {
                name: "missing n_heads",
                key: "n_heads",
                path: &["n_heads"],
                value: None,
            },
            Case {
                name: "missing n_kv_heads",
                key: "n_kv_heads",
                path: &["n_kv_heads"],
                value: None,
            },
            Case {
                name: "missing vocab_size",
                key: "vocab_size",
                path: &["vocab_size"],
                value: None,
            },
            Case {
                name: "missing max_position_embeddings",
                key: "max_position_embeddings",
                path: &["max_position_embeddings"],
                value: None,
            },
            Case {
                name: "missing rope_theta",
                key: "rope_theta",
                path: &["rope_theta"],
                value: None,
            },
            Case {
                name: "missing norm_eps",
                key: "norm_eps",
                path: &["norm_eps"],
                value: None,
            },
            Case {
                name: "missing tied_embeddings",
                key: "tied_embeddings",
                path: &["tied_embeddings"],
                value: None,
            },
            Case {
                name: "missing squared_relu_tanh_clamp_scale",
                key: "squared_relu_tanh_clamp_scale",
                path: &["squared_relu_tanh_clamp_scale"],
                value: None,
            },
            Case {
                name: "missing hybrid_layer_pattern",
                key: "hybrid_layer_pattern",
                path: &["hybrid_layer_pattern"],
                value: None,
            },
            Case {
                name: "missing gdp.n_qk_heads",
                key: "gdp.n_qk_heads",
                path: &["gdp", "n_qk_heads"],
                value: None,
            },
            Case {
                name: "missing gdp.n_v_heads",
                key: "gdp.n_v_heads",
                path: &["gdp", "n_v_heads"],
                value: None,
            },
            Case {
                name: "missing gdp.qk_head_dim",
                key: "gdp.qk_head_dim",
                path: &["gdp", "qk_head_dim"],
                value: None,
            },
            Case {
                name: "missing gdp.v_head_dim",
                key: "gdp.v_head_dim",
                path: &["gdp", "v_head_dim"],
                value: None,
            },
            Case {
                name: "missing gdp.conv_kernel_size",
                key: "gdp.conv_kernel_size",
                path: &["gdp", "conv_kernel_size"],
                value: None,
            },
            Case {
                name: "missing gdp.num_householder",
                key: "gdp.num_householder",
                path: &["gdp", "num_householder"],
                value: None,
            },
            Case {
                name: "missing dsa.topk",
                key: "dsa.topk",
                path: &["dsa", "topk"],
                value: None,
            },
            Case {
                name: "missing dsa.n_heads",
                key: "dsa.n_heads",
                path: &["dsa", "n_heads"],
                value: None,
            },
            Case {
                name: "missing dsa.head_dim",
                key: "dsa.head_dim",
                path: &["dsa", "head_dim"],
                value: None,
            },
            Case {
                name: "missing dsa.rope_head_dim",
                key: "dsa.rope_head_dim",
                path: &["dsa", "rope_head_dim"],
                value: None,
            },
            Case {
                name: "missing dsa.norm_eps",
                key: "dsa.norm_eps",
                path: &["dsa", "norm_eps"],
                value: None,
            },
            Case {
                name: "missing dsa.sharing",
                key: "dsa.sharing",
                path: &["dsa", "sharing"],
                value: None,
            },
            Case {
                name: "missing moe.num_experts",
                key: "moe.num_experts",
                path: &["moe", "num_experts"],
                value: None,
            },
            Case {
                name: "missing moe.num_experts_per_tok",
                key: "moe.num_experts_per_tok",
                path: &["moe", "num_experts_per_tok"],
                value: None,
            },
            Case {
                name: "missing moe.routed_scale",
                key: "moe.routed_scale",
                path: &["moe", "routed_scale"],
                value: None,
            },
            Case {
                name: "missing moe.expert_hidden_dim",
                key: "moe.expert_hidden_dim",
                path: &["moe", "expert_hidden_dim"],
                value: None,
            },
            Case {
                name: "missing moe.expert_latent_dim",
                key: "moe.expert_latent_dim",
                path: &["moe", "expert_latent_dim"],
                value: None,
            },
            Case {
                name: "missing moe.num_shared_experts",
                key: "moe.num_shared_experts",
                path: &["moe", "num_shared_experts"],
                value: None,
            },
            Case {
                name: "missing moe.first_k_dense_replace",
                key: "moe.first_k_dense_replace",
                path: &["moe", "first_k_dense_replace"],
                value: None,
            },
            Case {
                name: "missing moe.route_every_n",
                key: "moe.route_every_n",
                path: &["moe", "route_every_n"],
                value: None,
            },
            Case {
                name: "missing wide.num_residuals",
                key: "residual.wide_residual.num_residuals",
                path: &["residual", "wide_residual", "num_residuals"],
                value: None,
            },
            Case {
                name: "missing wide.write_init_scale",
                key: "residual.wide_residual.write_init_scale",
                path: &["residual", "wide_residual", "write_init_scale"],
                value: None,
            },
            Case {
                name: "missing wide.retention",
                key: "residual.wide_residual.retention",
                path: &["residual", "wide_residual", "retention"],
                value: None,
            },
            Case {
                name: "missing wide.retention.init",
                key: "residual.wide_residual.retention.init",
                path: &["residual", "wide_residual", "retention", "init"],
                value: None,
            },
            Case {
                name: "missing wide.retention.max_forget",
                key: "residual.wide_residual.retention.max_forget",
                path: &["residual", "wide_residual", "retention", "max_forget"],
                value: None,
            },
            Case {
                name: "missing mtp.n_layers",
                key: "mtp.n_layers",
                path: &["mtp", "n_layers"],
                value: None,
            },
            Case {
                name: "missing mtp.norm_strategy",
                key: "mtp.norm_strategy",
                path: &["mtp", "norm_strategy"],
                value: None,
            },
            Case {
                name: "missing mtp.is_moe",
                key: "mtp.is_moe",
                path: &["mtp", "is_moe"],
                value: None,
            },
            Case {
                name: "missing mtp.shortcut_moe",
                key: "mtp.shortcut_moe",
                path: &["mtp", "shortcut_moe"],
                value: None,
            },
            Case {
                name: "missing mtp.nope",
                key: "mtp.nope",
                path: &["mtp", "nope"],
                value: None,
            },
            Case {
                name: "missing mtp.depth",
                key: "mtp.depth",
                path: &["mtp", "depth"],
                value: None,
            },
            // Unsupported values.
            Case {
                name: "wide num_residuals 2",
                key: "residual.wide_residual.num_residuals",
                path: &["residual", "wide_residual", "num_residuals"],
                value: Some(json!(2)),
            },
            Case {
                name: "wide_embedding true",
                key: "residual.wide_residual.wide_embedding",
                path: &["residual", "wide_residual", "wide_embedding"],
                value: Some(json!(true)),
            },
            Case {
                name: "n_kv_heads 2",
                key: "n_kv_heads",
                path: &["n_kv_heads"],
                value: Some(json!(2)),
            },
            Case {
                name: "gdp.decay.activation",
                key: "gdp.decay.activation",
                path: &["gdp", "decay", "activation"],
                value: Some(json!("silu")),
            },
            Case {
                name: "gdp.decay.lower_bound",
                key: "gdp.decay.lower_bound",
                path: &["gdp", "decay", "lower_bound"],
                value: Some(json!(0.1)),
            },
            Case {
                name: "gdp.output_gate",
                key: "gdp.output_gate",
                path: &["gdp", "output_gate"],
                value: Some(json!("silu")),
            },
            Case {
                name: "gdp n_qk != n_v",
                key: "gdp.n_qk_heads",
                path: &["gdp", "n_qk_heads"],
                value: Some(json!(12)),
            },
            Case {
                name: "gdp.conv_kernel_size 0",
                key: "gdp.conv_kernel_size",
                path: &["gdp", "conv_kernel_size"],
                value: Some(json!(0)),
            },
            Case {
                name: "gdp.num_householder 0",
                key: "gdp.num_householder",
                path: &["gdp", "num_householder"],
                value: Some(json!(0)),
            },
            Case {
                name: "moe.num_shared_experts",
                key: "moe.num_shared_experts",
                path: &["moe", "num_shared_experts"],
                value: Some(json!(2)),
            },
            Case {
                name: "moe.use_load_balancing_bias",
                key: "moe.use_load_balancing_bias",
                path: &["moe", "use_load_balancing_bias"],
                value: Some(json!(false)),
            },
            Case {
                name: "moe.first_k_dense_replace",
                key: "moe.first_k_dense_replace",
                path: &["moe", "first_k_dense_replace"],
                value: Some(json!(1)),
            },
            Case {
                name: "moe.route_every_n",
                key: "moe.route_every_n",
                path: &["moe", "route_every_n"],
                value: Some(json!(2)),
            },
            Case {
                name: "moe.expert_latent_rms_norm",
                key: "moe.expert_latent_rms_norm",
                path: &["moe", "expert_latent_rms_norm"],
                value: Some(json!(false)),
            },
            Case {
                name: "moe.shortcut_moe_pos1",
                key: "moe.shortcut_moe_pos1",
                path: &["moe", "shortcut_moe_pos1"],
                value: Some(json!(false)),
            },
            Case {
                name: "moe.renorm_strategy",
                key: "moe.renorm_strategy",
                path: &["moe", "renorm_strategy"],
                value: Some(json!("SIGMOID")),
            },
            Case {
                name: "moe.router_bias_space",
                key: "moe.router_bias_space",
                path: &["moe", "router_bias_space"],
                value: Some(json!("logit")),
            },
            Case {
                name: "moe.num_experts_per_tok 0",
                key: "moe.num_experts_per_tok",
                path: &["moe", "num_experts_per_tok"],
                value: Some(json!(0)),
            },
            Case {
                name: "moe.num_experts_per_tok > experts",
                key: "moe.num_experts_per_tok",
                path: &["moe", "num_experts_per_tok"],
                value: Some(json!(513)),
            },
            Case {
                name: "moe.routed_scale 0",
                key: "moe.routed_scale",
                path: &["moe", "routed_scale"],
                value: Some(json!(0.0)),
            },
            Case {
                name: "ffn_type",
                key: "ffn_type",
                path: &["ffn_type"],
                value: Some(json!("relu")),
            },
            Case {
                name: "tied_embeddings true",
                key: "tied_embeddings",
                path: &["tied_embeddings"],
                value: Some(json!(true)),
            },
            Case {
                name: "nope",
                key: "nope",
                path: &["nope"],
                value: Some(json!("rope")),
            },
            Case {
                name: "layer_naming_convention",
                key: "layer_naming_convention",
                path: &["layer_naming_convention"],
                value: Some(json!("gpt2")),
            },
            Case {
                name: "ragged_attention",
                key: "ragged_attention",
                path: &["ragged_attention"],
                value: Some(json!(1)),
            },
            Case {
                name: "softmax_tanh_gating",
                key: "softmax_tanh_gating",
                path: &["softmax_tanh_gating"],
                value: Some(json!(true)),
            },
            Case {
                name: "yarn",
                key: "yarn",
                path: &["yarn"],
                value: Some(json!("x")),
            },
            Case {
                name: "kv_sharing",
                key: "kv_sharing",
                path: &["kv_sharing"],
                value: Some(json!(1)),
            },
            Case {
                name: "dsa.topk 0",
                key: "dsa.topk",
                path: &["dsa", "topk"],
                value: Some(json!(0)),
            },
            Case {
                name: "dsa.sharing length",
                key: "dsa.sharing",
                path: &["dsa", "sharing"],
                value: Some(json!("off")),
            },
            Case {
                name: "dsa.sharing value",
                key: "dsa.sharing",
                path: &["dsa", "sharing"],
                value: Some(json!("middle")),
            },
            Case {
                name: "dsa.sharing position",
                key: "dsa.sharing",
                path: &["dsa", "sharing"],
                value: Some(json!(bad_sharing_position)),
            },
            Case {
                name: "mtp.n_layers",
                key: "mtp.n_layers",
                path: &["mtp", "n_layers"],
                value: Some(json!(2)),
            },
            Case {
                name: "mtp.norm_strategy",
                key: "mtp.norm_strategy",
                path: &["mtp", "norm_strategy"],
                value: Some(json!("rms")),
            },
            Case {
                name: "mtp.is_moe",
                key: "mtp.is_moe",
                path: &["mtp", "is_moe"],
                value: Some(json!(false)),
            },
            Case {
                name: "mtp.shortcut_moe",
                key: "mtp.shortcut_moe",
                path: &["mtp", "shortcut_moe"],
                value: Some(json!(false)),
            },
            Case {
                name: "mtp.nope",
                key: "mtp.nope",
                path: &["mtp", "nope"],
                value: Some(json!("rope")),
            },
            Case {
                name: "ssmax_scaling",
                key: "ssmax_scaling",
                path: &["ssmax_scaling"],
                value: Some(json!(true)),
            },
            Case {
                name: "lerope",
                key: "lerope",
                path: &["lerope"],
                value: Some(json!(true)),
            },
        ];

        for case in cases {
            let mut v = base.clone();
            edit(&mut v, case.path, case.value);
            let err = match NemochonkConfig::from_json(&v.to_string()) {
                Ok(_) => panic!("{}: expected Err", case.name),
                Err(e) => e,
            };
            assert!(
                err.contains(case.key),
                "{}: error {err:?} does not contain key {:?}",
                case.name,
                case.key
            );
        }

        let mut v = base.clone();
        edit(&mut v, &["hybrid_layer_pattern"], Some(json!("M*E")));
        edit(&mut v, &["n_layers"], Some(json!(3)));
        edit(&mut v, &["dsa", "sharing"], Some(json!("off,off,off")));
        let err = match NemochonkConfig::from_json(&v.to_string()) {
            Ok(_) => panic!("M*E off,off,off: expected Err"),
            Err(e) => e,
        };
        assert!(
            err.contains("dsa.sharing"),
            "M*E off,off,off: error {err:?} does not contain key \"dsa.sharing\""
        );
    }
}
