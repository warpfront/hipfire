// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 tibcsi0407
// hipfire — see LICENSE and NOTICE in the project root.

//! CPU reference forward for NemoChonk Nano.
//!
//! Source: our own NemoChonk engine, written with AI help (Copyright (c) 2026
//! tibcsi0407, the same holder as the file's copyright line above). The
//! arithmetic is unchanged: f64 accumulation in `matvec` and `dot`, f32
//! elsewhere, and BF16 rounding only in the MTP step. All sizes come from
//! [`NemochonkConfig`]; expert matrices are plain `Vec<f32>`.

use crate::config::{FfnKind, MixerKind, NemochonkConfig};

/// GDP linear-attention weights.
pub struct GdpWeights {
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    pub wo_gate: Vec<f32>,
    pub w_decay: Vec<f32>,
    pub w_beta: Vec<f32>,
    pub q_conv: Vec<f32>,
    pub k_conv: Vec<f32>,
    pub v_conv: Vec<f32>,
    pub a_log: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub o_norm: Vec<f32>,
    pub wo: Vec<f32>,
}

/// DSA attention indexer weights.
pub struct IndexerWeights {
    /// `attention.indexer.wk.weight`: `id x dim`.
    pub wk: Vec<f32>,
    /// `attention.indexer.wq_b.weight`: `ih * id x dim`.
    pub wq_b: Vec<f32>,
    /// `attention.indexer.weights_proj.weight`: `ih x dim`.
    pub weights_proj: Vec<f32>,
    /// `attention.indexer.k_norm.weight`: `id`.
    pub k_norm_weight: Vec<f32>,
    /// `attention.indexer.k_norm.bias`: `id`.
    pub k_norm_bias: Vec<f32>,
    /// `attention.indexer.q_input_norm.weight`: `dim`.
    pub q_norm_weight: Vec<f32>,
    /// `attention.indexer.q_input_norm.bias`: `dim`.
    pub q_norm_bias: Vec<f32>,
}

/// DSA sparse-attention weights.
pub struct DsaWeights {
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    pub wo: Vec<f32>,
    pub indexer: Option<IndexerWeights>,
}

/// Dense squared-ReLU FFN weights.
pub struct DenseWeights {
    pub w1: Vec<f32>,
    pub w2: Vec<f32>,
}

/// Shortcut-MoE weights. Expert matrices are plain `Vec<f32>`:
/// `w1` is `expert_hidden_dim x expert_latent_dim`, `w2` is
/// `expert_latent_dim x expert_hidden_dim`.
pub struct MoeWeights {
    pub gate: Vec<f32>,
    pub router_bias: Vec<f32>,
    pub latent_down: Vec<f32>,
    pub latent_norm: Vec<f32>,
    pub latent_up: Vec<f32>,
    pub shared_w1: Vec<f32>,
    pub shared_w2: Vec<f32>,
    pub expert_w1: Vec<Vec<f32>>,
    pub expert_w2: Vec<Vec<f32>>,
}

/// Mixer kind for one block.
#[allow(clippy::large_enum_variant)]
pub enum Mixer {
    Gdp(GdpWeights),
    Dsa(DsaWeights),
}

/// FFN kind for one block.
pub enum Ffn {
    Dense(DenseWeights),
    Moe(MoeWeights),
}

/// One mixer + optional FFN block.
pub struct BlockWeights {
    pub mixer: Mixer,
    pub ffn: Option<Ffn>,
    pub mixer_norm: Vec<f32>,
    pub mixer_read_logit: [f32; 3],
    pub mixer_write_logit: [f32; 3],
    pub mixer_retention_logit: [f32; 3],
    pub shortcut_read_logit: Option<[f32; 3]>,
    pub shortcut_norm: Option<Vec<f32>>,
    pub ffn_norm: Option<Vec<f32>>,
    pub ffn_read_logit: Option<[f32; 3]>,
    pub ffn_write_logit: Option<[f32; 3]>,
    pub ffn_retention_logit: Option<[f32; 3]>,
}

/// MTP sidecar weights.
pub struct MtpWeights {
    pub mtp_linear: Vec<f32>,
    pub embed_norm: Vec<f32>,
    pub hidden_norm: Vec<f32>,
    pub final_norm: Vec<f32>,
    pub layer: BlockWeights,
}

/// Complete model weights for the CPU oracle.
pub struct ModelWeights {
    pub embedding: Vec<f32>,
    pub output: Vec<f32>,
    pub readout_read_logit: [f32; 3],
    pub readout_norm: Vec<f32>,
    pub blocks: Vec<BlockWeights>,
    pub mtp: Option<MtpWeights>,
}

/// Recurrent state for the trunk forward.
pub struct OracleState {
    /// Next token position.
    pub pos: usize,
    gdp_states: Vec<Vec<f32>>,
    gdp_rings: Vec<GdpRings>,
    dsa_k_caches: Vec<Vec<f32>>,
    dsa_v_caches: Vec<Vec<f32>>,
    dsa_indexer_k_caches: Vec<Vec<f32>>,
}

/// Recurrent state for the MTP step.
pub struct MtpState {
    /// Next token position.
    pub pos: usize,
    pub k_cache: Vec<f32>,
    pub v_cache: Vec<f32>,
}

/// Output of one trunk step.
#[derive(Debug)]
pub struct StepOutput {
    /// Result of the final wide read.
    pub hidden: Vec<f32>,
    /// Output logits.
    pub logits: Vec<f32>,
}

impl OracleState {
    /// Allocate zeroed state for `cfg`.
    pub fn new(cfg: &NemochonkConfig) -> Self {
        let mut gdp_states = Vec::new();
        let mut gdp_rings = Vec::new();
        let mut dsa_k_caches = Vec::new();
        let mut dsa_v_caches = Vec::new();
        let mut dsa_indexer_k_caches = Vec::new();
        let n_qk = cfg.gdp.n_qk_heads;
        let n_v = cfg.gdp.n_v_heads;
        let dq = cfg.gdp.qk_head_dim;
        let dv = cfg.gdp.v_head_dim;
        let rank = cfg.gdp.num_householder;
        let hist = cfg.gdp.conv_kernel_size.saturating_sub(1);
        let dsa_ctx = cfg.dsa.topk;
        let kv_heads = cfg.n_kv_heads;
        let head_dim = cfg.head_dim;
        for b in &cfg.blocks {
            match b.mixer {
                MixerKind::Gdp => {
                    gdp_states.push(vec![0.0f32; n_v * dv * dq]);
                    gdp_rings.push(GdpRings {
                        q: vec![0.0f32; n_qk * dq * hist],
                        k: vec![0.0f32; n_qk * rank * dq * hist],
                        v: vec![0.0f32; n_v * rank * dv * hist],
                    });
                }
                MixerKind::Dsa => {
                    dsa_k_caches.push(vec![0.0f32; dsa_ctx * kv_heads * head_dim]);
                    dsa_v_caches.push(vec![0.0f32; dsa_ctx * kv_heads * head_dim]);
                    dsa_indexer_k_caches.push(vec![0.0f32; dsa_ctx * cfg.dsa.head_dim]);
                }
            }
        }
        Self {
            pos: 0,
            gdp_states,
            gdp_rings,
            dsa_k_caches,
            dsa_v_caches,
            dsa_indexer_k_caches,
        }
    }
}

impl MtpState {
    /// Allocate zeroed MTP state for `cfg`.
    pub fn new(cfg: &NemochonkConfig) -> Self {
        let len = cfg.dsa.topk * cfg.n_kv_heads * cfg.head_dim;
        Self {
            pos: 0,
            k_cache: vec![0.0f32; len],
            v_cache: vec![0.0f32; len],
        }
    }
}

fn check_len(name: &str, got: usize, want: usize) -> Result<(), String> {
    if got != want {
        Err(format!(
            "nemochonk: tensor {name} has {got} elements, expected {want}"
        ))
    } else {
        Ok(())
    }
}

fn validate_gdp(name: &str, g: &GdpWeights, cfg: &NemochonkConfig) -> Result<(), String> {
    let dim = cfg.dim;
    let n_qk = cfg.gdp.n_qk_heads;
    let n_v = cfg.gdp.n_v_heads;
    let dq = cfg.gdp.qk_head_dim;
    let dv = cfg.gdp.v_head_dim;
    let rank = cfg.gdp.num_householder;
    let conv = cfg.gdp.conv_kernel_size;
    check_len(&format!("{name}.wq"), g.wq.len(), n_qk * dq * dim)?;
    check_len(&format!("{name}.wk"), g.wk.len(), n_qk * rank * dq * dim)?;
    check_len(&format!("{name}.wv"), g.wv.len(), n_v * rank * dv * dim)?;
    check_len(&format!("{name}.wo_gate"), g.wo_gate.len(), n_v * dv * dim)?;
    check_len(&format!("{name}.w_decay"), g.w_decay.len(), n_v * dim)?;
    check_len(&format!("{name}.w_beta"), g.w_beta.len(), n_v * rank * dim)?;
    check_len(&format!("{name}.q_conv"), g.q_conv.len(), n_qk * dq * conv)?;
    check_len(
        &format!("{name}.k_conv"),
        g.k_conv.len(),
        n_qk * rank * dq * conv,
    )?;
    check_len(
        &format!("{name}.v_conv"),
        g.v_conv.len(),
        n_v * rank * dv * conv,
    )?;
    check_len(&format!("{name}.a_log"), g.a_log.len(), n_v)?;
    check_len(&format!("{name}.dt_bias"), g.dt_bias.len(), n_v)?;
    check_len(&format!("{name}.o_norm"), g.o_norm.len(), n_v * dv)?;
    check_len(&format!("{name}.wo"), g.wo.len(), dim * n_v * dv)?;
    Ok(())
}

fn validate_dsa(name: &str, d: &DsaWeights, cfg: &NemochonkConfig) -> Result<(), String> {
    let dim = cfg.dim;
    let heads = cfg.n_heads;
    let head_dim = cfg.head_dim;
    let kv_heads = cfg.n_kv_heads;
    check_len(&format!("{name}.wq"), d.wq.len(), heads * head_dim * dim)?;
    check_len(&format!("{name}.wk"), d.wk.len(), kv_heads * head_dim * dim)?;
    check_len(&format!("{name}.wv"), d.wv.len(), kv_heads * head_dim * dim)?;
    check_len(&format!("{name}.wo"), d.wo.len(), dim * heads * head_dim)?;
    if let Some(indexer) = &d.indexer {
        if !cfg.dsa.match_nope {
            return Err(
                "nemochonk: indexer requires dsa.match_nope = true (found: false; supported: true)"
                    .to_string(),
            );
        }
        if cfg.dsa.ssmax_scaling {
            return Err(
                "nemochonk: indexer requires dsa.ssmax_scaling = false (found: true; supported: false)"
                    .to_string(),
            );
        }
        if cfg.dsa.rope_head_dim != 0 {
            return Err(format!(
                "nemochonk: indexer requires dsa.rope_head_dim = 0 (found: {}; supported: 0)",
                cfg.dsa.rope_head_dim
            ));
        }
        let id = cfg.dsa.head_dim;
        let ih = cfg.dsa.n_heads;
        check_len(&format!("{name}.indexer.wk"), indexer.wk.len(), id * dim)?;
        check_len(
            &format!("{name}.indexer.wq_b"),
            indexer.wq_b.len(),
            ih * id * dim,
        )?;
        check_len(
            &format!("{name}.indexer.weights_proj"),
            indexer.weights_proj.len(),
            ih * dim,
        )?;
        check_len(
            &format!("{name}.indexer.k_norm_weight"),
            indexer.k_norm_weight.len(),
            id,
        )?;
        check_len(
            &format!("{name}.indexer.k_norm_bias"),
            indexer.k_norm_bias.len(),
            id,
        )?;
        check_len(
            &format!("{name}.indexer.q_norm_weight"),
            indexer.q_norm_weight.len(),
            dim,
        )?;
        check_len(
            &format!("{name}.indexer.q_norm_bias"),
            indexer.q_norm_bias.len(),
            dim,
        )?;
    }
    Ok(())
}

fn validate_dense(name: &str, d: &DenseWeights, cfg: &NemochonkConfig) -> Result<(), String> {
    let dim = cfg.dim;
    let inner = cfg.hidden_dim;
    check_len(&format!("{name}.w1"), d.w1.len(), inner * dim)?;
    check_len(&format!("{name}.w2"), d.w2.len(), dim * inner)?;
    Ok(())
}

fn validate_moe(name: &str, m: &MoeWeights, cfg: &NemochonkConfig) -> Result<(), String> {
    let dim = cfg.dim;
    let latent = cfg.moe.expert_latent_dim;
    let expert_mi = cfg.moe.expert_hidden_dim;
    let shared_mi = cfg.moe_shared_mi;
    let n_experts = cfg.moe.num_experts;
    check_len(&format!("{name}.gate"), m.gate.len(), n_experts * dim)?;
    check_len(
        &format!("{name}.router_bias"),
        m.router_bias.len(),
        n_experts,
    )?;
    check_len(
        &format!("{name}.latent_down"),
        m.latent_down.len(),
        latent * dim,
    )?;
    check_len(&format!("{name}.latent_norm"), m.latent_norm.len(), latent)?;
    check_len(
        &format!("{name}.latent_up"),
        m.latent_up.len(),
        dim * latent,
    )?;
    check_len(
        &format!("{name}.shared_w1"),
        m.shared_w1.len(),
        shared_mi * dim,
    )?;
    check_len(
        &format!("{name}.shared_w2"),
        m.shared_w2.len(),
        dim * shared_mi,
    )?;
    if m.expert_w1.len() != n_experts {
        return Err(format!(
            "nemochonk: tensor {name}.expert_w1 has {} experts, expected {n_experts}",
            m.expert_w1.len()
        ));
    }
    if m.expert_w2.len() != n_experts {
        return Err(format!(
            "nemochonk: tensor {name}.expert_w2 has {} experts, expected {n_experts}",
            m.expert_w2.len()
        ));
    }
    for e in 0..n_experts {
        check_len(
            &format!("{name}.expert_w1[{e}]"),
            m.expert_w1[e].len(),
            expert_mi * latent,
        )?;
        check_len(
            &format!("{name}.expert_w2[{e}]"),
            m.expert_w2[e].len(),
            latent * expert_mi,
        )?;
    }
    Ok(())
}

fn validate_block(name: &str, b: &BlockWeights, cfg: &NemochonkConfig) -> Result<(), String> {
    let dim = cfg.dim;
    check_len(&format!("{name}.mixer_norm"), b.mixer_norm.len(), dim)?;
    match &b.mixer {
        Mixer::Gdp(g) => validate_gdp(&format!("{name}.mixer.gdp"), g, cfg)?,
        Mixer::Dsa(d) => validate_dsa(&format!("{name}.mixer.dsa"), d, cfg)?,
    }
    if let Some(norm) = &b.shortcut_norm {
        check_len(&format!("{name}.shortcut_norm"), norm.len(), dim)?;
    }
    if let Some(norm) = &b.ffn_norm {
        check_len(&format!("{name}.ffn_norm"), norm.len(), dim)?;
    }
    if let Some(ffn) = &b.ffn {
        match ffn {
            Ffn::Dense(d) => validate_dense(&format!("{name}.ffn.dense"), d, cfg)?,
            Ffn::Moe(m) => validate_moe(&format!("{name}.ffn.moe"), m, cfg)?,
        }
    }
    Ok(())
}

impl ModelWeights {
    /// Check every tensor length against `cfg`, naming the first mismatch.
    pub fn validate(&self, cfg: &NemochonkConfig) -> Result<(), String> {
        let dim = cfg.dim;
        let vocab = cfg.vocab_size;
        check_len("embedding", self.embedding.len(), vocab * dim)?;
        check_len("output", self.output.len(), vocab * dim)?;
        check_len("readout_norm", self.readout_norm.len(), dim)?;
        if self.blocks.len() != cfg.blocks.len() {
            return Err(format!(
                "nemochonk: model has {} blocks, config expects {}",
                self.blocks.len(),
                cfg.blocks.len()
            ));
        }
        for (i, (b, cb)) in self.blocks.iter().zip(&cfg.blocks).enumerate() {
            let name = format!("blocks[{i}]");
            let mixer_ok = matches!(
                (&b.mixer, cb.mixer),
                (Mixer::Gdp(_), MixerKind::Gdp) | (Mixer::Dsa(_), MixerKind::Dsa)
            );
            if !mixer_ok {
                return Err(format!(
                    "nemochonk: tensor {name}.mixer kind does not match config"
                ));
            }
            let ffn_ok = matches!(
                (&b.ffn, cb.ffn),
                (None, None)
                    | (Some(Ffn::Dense(_)), Some(FfnKind::Dense))
                    | (Some(Ffn::Moe(_)), Some(FfnKind::Moe))
            );
            if !ffn_ok {
                return Err(format!(
                    "nemochonk: tensor {name}.ffn kind does not match config"
                ));
            }
            validate_block(&name, b, cfg)?;
        }
        let dsa_layers = self
            .blocks
            .iter()
            .filter(|b| matches!(&b.mixer, Mixer::Dsa(_)))
            .count();
        let indexed_layers = self
            .blocks
            .iter()
            .filter(|b| matches!(&b.mixer, Mixer::Dsa(d) if d.indexer.is_some()))
            .count();
        if indexed_layers != 0 && indexed_layers != dsa_layers {
            return Err(format!(
                "nemochonk: indexer weights present in {indexed_layers} of {dsa_layers} DSA layers; an indexer must be present in every DSA layer or none"
            ));
        }
        if let Some(mtp) = &self.mtp {
            check_len("mtp.mtp_linear", mtp.mtp_linear.len(), dim * 2 * dim)?;
            check_len("mtp.embed_norm", mtp.embed_norm.len(), dim)?;
            check_len("mtp.hidden_norm", mtp.hidden_norm.len(), dim)?;
            check_len("mtp.final_norm", mtp.final_norm.len(), dim)?;
            validate_block("mtp.layer", &mtp.layer, cfg)?;
        }
        Ok(())
    }
}

fn bf16_round(v: f32) -> f32 {
    let u = v.to_bits();
    if (u & 0x7fff_ffff) > 0x7f80_0000 {
        return v;
    }
    let r = u.wrapping_add(0x7fff + ((u >> 16) & 1)) & 0xffff_0000;
    f32::from_bits(r)
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn matvec(w: &[f32], x: &[f32], m: usize, k: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; m];
    for r in 0..m {
        let mut sum = 0.0f64;
        let row = &w[r * k..(r + 1) * k];
        for c in 0..k {
            sum += row[c] as f64 * x[c] as f64;
        }
        y[r] = sum as f32;
    }
    y
}

pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f64;
    for i in 0..a.len() {
        sum += a[i] as f64 * b[i] as f64;
    }
    sum as f32
}

fn layernorm(v: &[f32], weight: &[f32], bias: &[f32], eps: f32) -> Vec<f32> {
    let n = v.len() as f32;
    let mut mean = 0.0f32;
    for &x in v {
        mean += x;
    }
    mean /= n;
    let mut var = 0.0f32;
    for &x in v {
        let d = x - mean;
        var += d * d;
    }
    var /= n;
    let denom = (var + eps).sqrt();
    v.iter()
        .enumerate()
        .map(|(i, &x)| (x - mean) / denom * weight[i] + bias[i])
        .collect()
}

pub(crate) fn select_positions(score: &[f32], topk: usize) -> Vec<usize> {
    if score.len() <= topk {
        return (0..score.len()).collect();
    }
    let mut order: Vec<usize> = (0..score.len()).collect();
    order.sort_by(|&a, &b| {
        let sa = score[a] + 0.0;
        let sb = score[b] + 0.0;
        sb.total_cmp(&sa).then(a.cmp(&b))
    });
    order.truncate(topk);
    order.sort_unstable();
    order
}

pub(crate) fn wide_read(
    streams: &[Vec<f32>; 3],
    read_logit: &[f32; 3],
    norm: &[f32],
    dim: usize,
    norm_eps: f32,
) -> Vec<f32> {
    let w0 = sigmoid(read_logit[0]);
    let w1 = sigmoid(read_logit[1]);
    let w2 = sigmoid(read_logit[2]);
    let mut sum = vec![0.0f32; dim];
    for i in 0..dim {
        sum[i] = (w0 * streams[0][i] + w1 * streams[1][i]) + w2 * streams[2][i];
    }
    let mut ss = 0.0f32;
    for &v in &sum {
        ss += v * v;
    }
    let inv = 1.0 / (ss / dim as f32 + norm_eps).sqrt();
    let mut out = vec![0.0f32; dim];
    for i in 0..dim {
        out[i] = sum[i] * inv * norm[i];
    }
    out
}

pub(crate) fn wide_write(
    streams: &mut [Vec<f32>; 3],
    update: &[f32],
    write_logit: &[f32; 3],
    retention_logit: &[f32; 3],
    dim: usize,
    max_forget: f32,
) {
    for s in 0..3 {
        let keep = 1.0 - max_forget * sigmoid(-retention_logit[s]);
        let gain = 2.0 * sigmoid(write_logit[s]);
        for i in 0..dim {
            streams[s][i] = streams[s][i] * keep + update[i] * gain;
        }
    }
}

pub(crate) struct GdpRings {
    pub(crate) q: Vec<f32>,
    pub(crate) k: Vec<f32>,
    pub(crate) v: Vec<f32>,
}

pub(crate) fn conv_silu(
    raw: &[f32],
    w: &[f32],
    ring: &mut [f32],
    channels: usize,
    kernel: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; channels];
    let hist = kernel.saturating_sub(1);
    for c in 0..channels {
        let x = raw[c];
        let mut y = w[c * kernel + hist] * x;
        for j in 1..kernel {
            let s = ring[c * hist + (j - 1)];
            y += w[c * kernel + (hist - j)] * s;
        }
        out[c] = y * sigmoid(y);
        if hist > 0 {
            for j in (1..hist).rev() {
                ring[c * hist + j] = ring[c * hist + j - 1];
            }
            ring[c * hist] = x;
        }
    }
    out
}

pub(crate) fn gdp_step(
    g: &GdpWeights,
    x: &[f32],
    state: &mut [f32],
    rings: &mut GdpRings,
    cfg: &NemochonkConfig,
) -> Vec<f32> {
    let dim = cfg.dim;
    let n_qk = cfg.gdp.n_qk_heads;
    let n_v = cfg.gdp.n_v_heads;
    let dq = cfg.gdp.qk_head_dim;
    let dv = cfg.gdp.v_head_dim;
    let rank = cfg.gdp.num_householder;
    let kernel = cfg.gdp.conv_kernel_size;
    let norm_eps = cfg.norm_eps;
    let l2_eps = cfg.gdp_l2_eps;
    let q_ch = n_qk * dq;
    let k_ch = n_qk * rank * dq;
    let v_ch = n_v * rank * dv;
    let q_raw = matvec(&g.wq, x, q_ch, dim);
    let k_raw = matvec(&g.wk, x, k_ch, dim);
    let v_raw = matvec(&g.wv, x, v_ch, dim);
    let gate_raw = matvec(&g.wo_gate, x, n_v * dv, dim);
    let decay_raw = matvec(&g.w_decay, x, n_v, dim);
    let beta_raw = matvec(&g.w_beta, x, n_v * rank, dim);
    let q_post = conv_silu(&q_raw, &g.q_conv, &mut rings.q, q_ch, kernel);
    let k_post = conv_silu(&k_raw, &g.k_conv, &mut rings.k, k_ch, kernel);
    let v_post = conv_silu(&v_raw, &g.v_conv, &mut rings.v, v_ch, kernel);
    let mut q_norm = q_post.clone();
    for head in 0..n_qk {
        let base = head * dq;
        let mut ss = 0.0f32;
        for i in 0..dq {
            ss += q_norm[base + i] * q_norm[base + i];
        }
        let inv = 1.0 / (ss + l2_eps).sqrt();
        for i in 0..dq {
            q_norm[base + i] *= inv;
        }
    }
    let mut k_norm = k_post.clone();
    for head in 0..n_qk {
        for j in 0..rank {
            let base = (head * rank + j) * dq;
            let mut ss = 0.0f32;
            for i in 0..dq {
                ss += k_norm[base + i] * k_norm[base + i];
            }
            let inv = 1.0 / (ss + l2_eps).sqrt();
            for i in 0..dq {
                k_norm[base + i] *= inv;
            }
        }
    }
    let q_scale = 1.0 / (dq as f32).sqrt();
    for v in q_norm.iter_mut() {
        *v *= q_scale;
    }
    let mut decay = vec![0.0f32; n_v];
    for i in 0..n_v {
        let biased = decay_raw[i] + g.dt_bias[i];
        let sp = if biased > 20.0 {
            biased
        } else if biased < -20.0 {
            biased.exp()
        } else {
            (1.0 + biased.exp()).ln()
        };
        decay[i] = sp * (-g.a_log[i].exp());
    }
    let beta: Vec<f32> = beta_raw.iter().map(|&v| sigmoid(v)).collect();
    // Output gate: silu of the raw gate projection (wo_gate * x), applied
    // once before the head RMS norm.
    let mut out = vec![0.0f32; n_v * dv];
    for head in 0..n_v {
        let alpha = decay[head].exp();
        let sbase = head * dv * dq;
        for r in 0..dv {
            for c in 0..dq {
                state[sbase + r * dq + c] *= alpha;
            }
        }
        for j in 0..rank {
            let kbase = (head * rank + j) * dq;
            let vbase = (head * rank + j) * dv;
            for r in 0..dv {
                let mut kv = 0.0f32;
                for c in 0..dq {
                    kv += state[sbase + r * dq + c] * k_norm[kbase + c];
                }
                let d = (v_post[vbase + r] - kv) * beta[head * rank + j];
                for c in 0..dq {
                    state[sbase + r * dq + c] += k_norm[kbase + c] * d;
                }
            }
        }
        for r in 0..dv {
            let mut ov = 0.0f32;
            for c in 0..dq {
                ov += state[sbase + r * dq + c] * q_norm[head * dq + c];
            }
            let zval = gate_raw[head * dv + r];
            out[head * dv + r] = ov * (zval * sigmoid(zval));
        }
    }
    let mut normed = vec![0.0f32; n_v * dv];
    for head in 0..n_v {
        let base = head * dv;
        let mut ss = 0.0f32;
        for r in 0..dv {
            ss += out[base + r] * out[base + r];
        }
        let inv = 1.0 / (ss / dv as f32 + norm_eps).sqrt();
        for r in 0..dv {
            normed[base + r] = out[base + r] * inv * g.o_norm[base + r];
        }
    }
    matvec(&g.wo, &normed, dim, n_v * dv)
}

fn indexer_scores(
    iq: &[f32],
    iw: &[f32],
    keys: &[f32],
    ih: usize,
    id: usize,
    count: usize,
) -> Vec<f32> {
    let mut scores = vec![0.0f32; count];
    for j in 0..count {
        let ik = &keys[j * id..(j + 1) * id];
        let mut score = 0.0f32;
        for h in 0..ih {
            let qh = &iq[h * id..(h + 1) * id];
            let d = dot(qh, ik);
            let relu = if d > 0.0 { d } else { 0.0 };
            score += relu * iw[h];
        }
        scores[j] = score;
    }
    scores
}

fn dsa_attention(
    d: &DsaWeights,
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    positions: &[usize],
    cfg: &NemochonkConfig,
) -> Vec<f32> {
    let dim = cfg.dim;
    let heads = cfg.n_heads;
    let head_dim = cfg.head_dim;
    let kv_heads = cfg.n_kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut attn = vec![0.0f32; heads * head_dim];
    for h in 0..heads {
        let qh = &q[h * head_dim..(h + 1) * head_dim];
        let mut scores = vec![0.0f32; positions.len()];
        let mut max_s = f32::NEG_INFINITY;
        for (idx, &t) in positions.iter().enumerate() {
            let kt = &k_cache[t * kv_heads * head_dim..(t + 1) * kv_heads * head_dim];
            let mut dot = 0.0f32;
            for i in 0..head_dim {
                dot += qh[i] * kt[i];
            }
            let s = dot * scale;
            scores[idx] = s;
            if s > max_s {
                max_s = s;
            }
        }
        let mut sum = 0.0f32;
        for score in scores.iter_mut() {
            *score = (*score - max_s).exp();
            sum += *score;
        }
        for score in scores.iter_mut() {
            *score /= sum;
        }
        for i in 0..head_dim {
            let mut val = 0.0f32;
            for (idx, &t) in positions.iter().enumerate() {
                let vt = &v_cache[t * kv_heads * head_dim..(t + 1) * kv_heads * head_dim];
                val += scores[idx] * vt[i];
            }
            attn[h * head_dim + i] = val;
        }
    }
    matvec(&d.wo, &attn, dim, heads * head_dim)
}

fn dsa_attend_step(
    d: &DsaWeights,
    x: &[f32],
    pos: usize,
    k_cache: &mut [f32],
    v_cache: &mut [f32],
    positions: &[usize],
    cfg: &NemochonkConfig,
) -> Vec<f32> {
    let dim = cfg.dim;
    let heads = cfg.n_heads;
    let head_dim = cfg.head_dim;
    let kv_heads = cfg.n_kv_heads;
    let q = matvec(&d.wq, x, heads * head_dim, dim);
    let k = matvec(&d.wk, x, kv_heads * head_dim, dim);
    let v = matvec(&d.wv, x, kv_heads * head_dim, dim);
    let row_off = pos * kv_heads * head_dim;
    k_cache[row_off..row_off + kv_heads * head_dim].copy_from_slice(&k);
    v_cache[row_off..row_off + kv_heads * head_dim].copy_from_slice(&v);
    dsa_attention(d, &q, k_cache, v_cache, positions, cfg)
}

fn dsa_dense_step(
    d: &DsaWeights,
    x: &[f32],
    pos: usize,
    k_cache: &mut [f32],
    v_cache: &mut [f32],
    cfg: &NemochonkConfig,
) -> Vec<f32> {
    let positions: Vec<usize> = (0..=pos).collect();
    dsa_attend_step(d, x, pos, k_cache, v_cache, &positions, cfg)
}

fn dsa_step(
    d: &DsaWeights,
    x: &[f32],
    pos: usize,
    k_cache: &mut Vec<f32>,
    v_cache: &mut Vec<f32>,
    indexer_cache: &mut Vec<f32>,
    cfg: &NemochonkConfig,
) -> Vec<f32> {
    let kv_row = cfg.n_kv_heads * cfg.head_dim;
    let need = (pos + 1) * kv_row;
    if k_cache.len() < need {
        k_cache.resize(need, 0.0);
    }
    if v_cache.len() < need {
        v_cache.resize(need, 0.0);
    }
    if let Some(indexer) = &d.indexer {
        let id = cfg.dsa.head_dim;
        let idx_need = (pos + 1) * id;
        if indexer_cache.len() < idx_need {
            indexer_cache.resize(idx_need, 0.0);
        }
        let ik_raw = matvec(&indexer.wk, x, id, cfg.dim);
        let ik = layernorm(
            &ik_raw,
            &indexer.k_norm_weight,
            &indexer.k_norm_bias,
            cfg.dsa.norm_eps,
        );
        indexer_cache[pos * id..(pos + 1) * id].copy_from_slice(&ik);
    }
    let positions = if let Some(indexer) = &d.indexer {
        if pos < cfg.dsa.topk {
            (0..=pos).collect()
        } else {
            let ih = cfg.dsa.n_heads;
            let id = cfg.dsa.head_dim;
            let x_norm = layernorm(
                x,
                &indexer.q_norm_weight,
                &indexer.q_norm_bias,
                cfg.dsa.norm_eps,
            );
            let iq = matvec(&indexer.wq_b, &x_norm, ih * id, cfg.dim);
            let w_raw = matvec(&indexer.weights_proj, x, ih, cfg.dim);
            let norm = ((ih * id) as f32).sqrt();
            let iw: Vec<f32> = w_raw.iter().map(|&v| v / norm).collect();
            let score = indexer_scores(&iq, &iw, indexer_cache, ih, id, pos + 1);
            select_positions(&score, cfg.dsa.topk)
        }
    } else {
        (0..=pos).collect()
    };
    dsa_attend_step(d, x, pos, k_cache, v_cache, &positions, cfg)
}

fn dense_step(d: &DenseWeights, x: &[f32], cfg: &NemochonkConfig) -> Vec<f32> {
    let dim = cfg.dim;
    let inner = cfg.hidden_dim;
    let clamp = cfg.squared_relu_tanh_clamp_scale;
    let mid = matvec(&d.w1, x, inner, dim);
    let act: Vec<f32> = mid
        .iter()
        .map(|&v| {
            let t = v.max(0.0);
            let t = clamp * (t / clamp).tanh();
            t * t
        })
        .collect();
    matvec(&d.w2, &act, dim, inner)
}

fn moe_step(m: &MoeWeights, z: &[f32], x_ffn: &[f32], cfg: &NemochonkConfig) -> Vec<f32> {
    let dim = cfg.dim;
    let latent = cfg.moe.expert_latent_dim;
    let expert_mi = cfg.moe.expert_hidden_dim;
    let shared_mi = cfg.moe_shared_mi;
    let n_experts = cfg.moe.num_experts;
    let top_k = cfg.moe.num_experts_per_tok;
    let clamp = cfg.squared_relu_tanh_clamp_scale;
    let routed_scale = cfg.moe.routed_scale;
    let norm_eps = cfg.moe_latent_norm_eps;
    let logits = matvec(&m.gate, z, n_experts, dim);
    let sig: Vec<f32> = logits.iter().map(|&v| sigmoid(v)).collect();
    let scores: Vec<f32> = sig.iter().zip(&m.router_bias).map(|(s, b)| s + b).collect();
    let mut order: Vec<usize> = (0..n_experts).collect();
    // Highest score first; ties on score go to the lower expert id.
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    let ids: Vec<usize> = order[..top_k].to_vec();
    let mut wsum = 0.0f32;
    let mut wts = vec![0.0f32; top_k];
    for j in 0..top_k {
        wts[j] = sig[ids[j]];
        wsum += wts[j];
    }
    for w in &mut wts {
        *w /= wsum;
    }
    let lat = matvec(&m.latent_down, z, latent, dim);
    let mut comb = vec![0.0f32; latent];
    for j in 0..top_k {
        let e = ids[j];
        let w1 = &m.expert_w1[e];
        let mut act = vec![0.0f32; expert_mi];
        for r in 0..expert_mi {
            let g = dot(&w1[r * latent..(r + 1) * latent], &lat);
            let t = g.max(0.0);
            let t = clamp * (t / clamp).tanh();
            act[r] = t * t;
        }
        let w2 = &m.expert_w2[e];
        let mut dn = vec![0.0f32; latent];
        for r in 0..latent {
            dn[r] = dot(&w2[r * expert_mi..(r + 1) * expert_mi], &act);
        }
        for k in 0..latent {
            comb[k] += wts[j] * dn[k];
        }
    }
    for c in &mut comb {
        *c *= routed_scale;
    }
    let mut ss = 0.0f32;
    for v in &comb {
        ss += v * v;
    }
    let inv = 1.0 / (ss / latent as f32 + norm_eps).sqrt();
    let normed: Vec<f32> = comb
        .iter()
        .enumerate()
        .map(|(i, &v)| v * inv * m.latent_norm[i])
        .collect();
    let routed = matvec(&m.latent_up, &normed, dim, latent);
    let s_gate = matvec(&m.shared_w1, x_ffn, shared_mi, dim);
    let s_act: Vec<f32> = s_gate
        .iter()
        .map(|&g| {
            let t = g.max(0.0);
            let t = clamp * (t / clamp).tanh();
            t * t
        })
        .collect();
    let shared = matvec(&m.shared_w2, &s_act, dim, shared_mi);
    let mut out = vec![0.0f32; dim];
    for i in 0..dim {
        out[i] = routed[i] + shared[i];
    }
    out
}

fn draft_norm(x: &[f32], gain: &[f32], norm_eps: f32) -> Vec<f32> {
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0 / (ss / x.len() as f32 + norm_eps).sqrt();
    x.iter()
        .enumerate()
        .map(|(i, &v)| bf16_round(v * inv) * gain[i])
        .collect()
}

/// Run one trunk step for `token`.
///
/// Without indexer weights the oracle attends to all earlier positions,
/// which equals the sparse selection only up to `dsa.topk`; a position at
/// or beyond that limit is an error. With indexer weights in every DSA
/// layer, positions past `dsa.topk` attend only to the selected keys and
/// the limit is `cfg.max_pos`.
pub fn forward_step(
    cfg: &NemochonkConfig,
    weights: &ModelWeights,
    state: &mut OracleState,
    token: u32,
) -> Result<StepOutput, String> {
    weights.validate(cfg)?;
    if token as usize >= cfg.vocab_size {
        return Err(format!(
            "nemochonk: token {token} >= vocab_size {}",
            cfg.vocab_size
        ));
    }
    let has_indexer = weights
        .blocks
        .iter()
        .any(|b| matches!(&b.mixer, Mixer::Dsa(d) if d.indexer.is_some()));
    if cfg.n_dsa() > 0 {
        if has_indexer {
            if state.pos >= cfg.max_pos {
                return Err(format!(
                    "nemochonk: position {} >= max_position_embeddings {}",
                    state.pos, cfg.max_pos
                ));
            }
        } else if state.pos >= cfg.dsa.topk {
            return Err(format!(
                "nemochonk: position {} >= dsa.topk {} (the oracle attends to all earlier positions, which equals the sparse selection only up to that length)",
                state.pos, cfg.dsa.topk
            ));
        }
    }
    let dim = cfg.dim;
    let vocab = cfg.vocab_size;
    let norm_eps = cfg.norm_eps;
    let max_forget = cfg.wide_residual_max_forget;
    let tok = token as usize;
    let emb = &weights.embedding[tok * dim..(tok + 1) * dim];
    let mut streams = [emb.to_vec(), emb.to_vec(), emb.to_vec()];
    let mut gdp_idx = 0usize;
    let mut dsa_idx = 0usize;
    for hb in &weights.blocks {
        let x = wide_read(
            &streams,
            &hb.mixer_read_logit,
            &hb.mixer_norm,
            dim,
            norm_eps,
        );
        let z = if let Some(ref slog) = hb.shortcut_read_logit {
            let norm = hb
                .shortcut_norm
                .as_ref()
                .ok_or_else(|| "nemochonk: block missing shortcut_norm".to_string())?;
            Some(wide_read(&streams, slog, norm, dim, norm_eps))
        } else {
            None
        };
        let u_mix = match &hb.mixer {
            Mixer::Gdp(g) => {
                let out = gdp_step(
                    g,
                    &x,
                    &mut state.gdp_states[gdp_idx],
                    &mut state.gdp_rings[gdp_idx],
                    cfg,
                );
                gdp_idx += 1;
                out
            }
            Mixer::Dsa(d) => {
                let out = dsa_step(
                    d,
                    &x,
                    state.pos,
                    &mut state.dsa_k_caches[dsa_idx],
                    &mut state.dsa_v_caches[dsa_idx],
                    &mut state.dsa_indexer_k_caches[dsa_idx],
                    cfg,
                );
                dsa_idx += 1;
                out
            }
        };
        wide_write(
            &mut streams,
            &u_mix,
            &hb.mixer_write_logit,
            &hb.mixer_retention_logit,
            dim,
            max_forget,
        );
        if let Some(ref ffn) = hb.ffn {
            let ffn_read_logit = hb
                .ffn_read_logit
                .as_ref()
                .ok_or_else(|| "nemochonk: block missing ffn_read_logit".to_string())?;
            let ffn_norm = hb
                .ffn_norm
                .as_ref()
                .ok_or_else(|| "nemochonk: block missing ffn_norm".to_string())?;
            let x_ffn = wide_read(&streams, ffn_read_logit, ffn_norm, dim, norm_eps);
            let u_ffn = match ffn {
                Ffn::Dense(d) => dense_step(d, &x_ffn, cfg),
                Ffn::Moe(m) => {
                    let z = z.as_ref().ok_or_else(|| {
                        "nemochonk: MoE block missing shortcut_read_logit".to_string()
                    })?;
                    moe_step(m, z, &x_ffn, cfg)
                }
            };
            let ffn_write_logit = hb
                .ffn_write_logit
                .as_ref()
                .ok_or_else(|| "nemochonk: block missing ffn_write_logit".to_string())?;
            let ffn_retention_logit = hb
                .ffn_retention_logit
                .as_ref()
                .ok_or_else(|| "nemochonk: block missing ffn_retention_logit".to_string())?;
            wide_write(
                &mut streams,
                &u_ffn,
                ffn_write_logit,
                ffn_retention_logit,
                dim,
                max_forget,
            );
        }
    }
    let hidden_out = wide_read(
        &streams,
        &weights.readout_read_logit,
        &weights.readout_norm,
        dim,
        norm_eps,
    );
    let logits = matvec(&weights.output, &hidden_out, vocab, dim);
    state.pos += 1;
    Ok(StepOutput {
        hidden: hidden_out,
        logits,
    })
}

/// Run one MTP step for `prev_token` and `prev_hidden`.
///
/// The MTP layer stays dense and attends to all earlier positions, which
/// equals the sparse selection only up to `dsa.topk`; a position at or
/// beyond that limit is an error. Indexer weights are ignored.
pub fn mtp_step(
    cfg: &NemochonkConfig,
    weights: &ModelWeights,
    state: &mut MtpState,
    prev_hidden: &[f32],
    prev_token: u32,
) -> Result<Vec<f32>, String> {
    weights.validate(cfg)?;
    if prev_token as usize >= cfg.vocab_size {
        return Err(format!(
            "nemochonk: token {prev_token} >= vocab_size {}",
            cfg.vocab_size
        ));
    }
    if cfg.mtp.is_none() {
        return Err(
            "nemochonk: missing mtp block in config (found: missing; supported: n_layers 1)"
                .to_string(),
        );
    }
    if state.pos >= cfg.dsa.topk {
        return Err(format!(
            "nemochonk: position {} >= dsa.topk {} (the oracle attends to all earlier positions, which equals the sparse selection only up to that length)",
            state.pos, cfg.dsa.topk
        ));
    }
    let dim = cfg.dim;
    let vocab = cfg.vocab_size;
    let norm_eps = cfg.norm_eps;
    if prev_hidden.len() != dim {
        return Err(format!(
            "nemochonk: prev_hidden has {} elements, expected {dim}",
            prev_hidden.len()
        ));
    }
    let mtp = weights
        .mtp
        .as_ref()
        .ok_or_else(|| "nemochonk: model weights have no MTP layer".to_string())?;
    let tok = prev_token as usize;
    let emb = &weights.embedding[tok * dim..(tok + 1) * dim];
    let e = draft_norm(emb, &mtp.embed_norm, norm_eps);
    let h = draft_norm(prev_hidden, &mtp.hidden_norm, norm_eps);
    let mut concat = Vec::with_capacity(2 * dim);
    concat.extend_from_slice(&e);
    concat.extend_from_slice(&h);
    let mut residual = matvec(&mtp.mtp_linear, &concat, dim, 2 * dim);
    let shortcut_norm = mtp
        .layer
        .shortcut_norm
        .as_ref()
        .ok_or_else(|| "nemochonk: MTP layer missing shortcut_norm".to_string())?;
    let shortcut = draft_norm(&residual, shortcut_norm, norm_eps);
    let attn_in = draft_norm(&residual, &mtp.layer.mixer_norm, norm_eps);
    let dsa = match &mtp.layer.mixer {
        Mixer::Dsa(d) => d,
        Mixer::Gdp(_) => return Err("nemochonk: MTP mixer must be DSA".to_string()),
    };
    let mixer_out = dsa_dense_step(
        dsa,
        &attn_in,
        state.pos,
        &mut state.k_cache,
        &mut state.v_cache,
        cfg,
    );
    for i in 0..dim {
        residual[i] += mixer_out[i];
    }
    // FFN residual is rounded to BF16 before the FFN norm.
    let residual_bf: Vec<f32> = residual.iter().map(|&v| bf16_round(v)).collect();
    let ffn_norm = mtp
        .layer
        .ffn_norm
        .as_ref()
        .ok_or_else(|| "nemochonk: MTP layer missing ffn_norm".to_string())?;
    let ffn_in = draft_norm(&residual_bf, ffn_norm, norm_eps);
    let moe = match &mtp.layer.ffn {
        Some(Ffn::Moe(m)) => m,
        _ => return Err("nemochonk: MTP ffn must be MoE".to_string()),
    };
    // Final residual uses RoundBf(update + routed): the combined update is
    // rounded to BF16 before it is added to the residual.
    let update: Vec<f32> = moe_step(moe, &shortcut, &ffn_in, cfg)
        .iter()
        .map(|&v| bf16_round(v))
        .collect();
    for i in 0..dim {
        residual[i] += update[i];
    }
    let final_hidden = draft_norm(&residual, &mtp.final_norm, norm_eps);
    let logits = matvec(&weights.output, &final_hidden, vocab, dim);
    state.pos += 1;
    Ok(logits)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_config_json() -> &'static str {
        r#"{
            "dim": 8, "n_layers": 1, "head_dim": 4, "hidden_dim": 16,
            "n_heads": 2, "n_kv_heads": 1, "rope_theta": 10000.0,
            "norm_eps": 1e-5, "vocab_size": 8, "tied_embeddings": false,
            "max_position_embeddings": 32, "hybrid_layer_pattern": "*",
            "squared_relu_tanh_clamp_scale": 16.0,
            "dsa": {
                "topk": 4, "n_heads": 2, "head_dim": 4, "rope_head_dim": 0,
                "match_nope": true, "norm_eps": 1e-6, "sharing": "full",
                "fp8_indexer": false, "fp8_kv_cache": false
            },
            "residual": {
                "residual_discount": null,
                "wide_residual": {
                    "num_residuals": 3, "wide_embedding": false,
                    "write_init_scale": 0.01,
                    "retention": {"init": 0.999, "max_forget": 0.1}
                }
            }
        }"#
    }

    fn unit_config() -> NemochonkConfig {
        NemochonkConfig::from_json(unit_config_json()).expect("unit config")
    }

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn f(&mut self, lo: f32, hi: f32) -> f32 {
            lo + (hi - lo) * ((self.next() >> 40) as f32) / (1u64 << 24) as f32
        }

        fn vec(&mut self, len: usize, lo: f32, hi: f32) -> Vec<f32> {
            (0..len).map(|_| self.f(lo, hi)).collect()
        }
    }

    fn random_dsa_weights(cfg: &NemochonkConfig, rng: &mut Rng) -> DsaWeights {
        let dim = cfg.dim;
        let heads = cfg.n_heads;
        let head_dim = cfg.head_dim;
        let kv_heads = cfg.n_kv_heads;
        let ih = cfg.dsa.n_heads;
        let id = cfg.dsa.head_dim;
        DsaWeights {
            wq: rng.vec(heads * head_dim * dim, -0.3, 0.3),
            wk: rng.vec(kv_heads * head_dim * dim, -0.3, 0.3),
            wv: rng.vec(kv_heads * head_dim * dim, -0.3, 0.3),
            wo: rng.vec(dim * heads * head_dim, -0.3, 0.3),
            indexer: Some(IndexerWeights {
                wk: rng.vec(id * dim, -0.3, 0.3),
                wq_b: rng.vec(ih * id * dim, -0.3, 0.3),
                weights_proj: rng.vec(ih * dim, -0.5, 0.5),
                k_norm_weight: rng.vec(id, 0.5, 1.2),
                k_norm_bias: rng.vec(id, -0.1, 0.1),
                q_norm_weight: rng.vec(dim, 0.5, 1.2),
                q_norm_bias: rng.vec(dim, -0.1, 0.1),
            }),
        }
    }

    fn ref_matvec(w: &[f32], x: &[f32], m: usize, k: usize) -> Vec<f32> {
        let mut y = vec![0.0f32; m];
        for r in 0..m {
            let mut sum = 0.0f64;
            for c in 0..k {
                sum += w[r * k + c] as f64 * x[c] as f64;
            }
            y[r] = sum as f32;
        }
        y
    }

    fn ref_dot(a: &[f32], b: &[f32]) -> f32 {
        let mut sum = 0.0f64;
        for i in 0..a.len() {
            sum += a[i] as f64 * b[i] as f64;
        }
        sum as f32
    }

    fn ref_ln(v: &[f32], weight: &[f32], bias: &[f32], eps: f32) -> Vec<f32> {
        let n = v.len() as f32;
        let mut mean = 0.0f32;
        for &x in v {
            mean += x;
        }
        mean /= n;
        let mut var = 0.0f32;
        for &x in v {
            let d = x - mean;
            var += d * d;
        }
        var /= n;
        let denom = (var + eps).sqrt();
        v.iter()
            .enumerate()
            .map(|(i, &x)| (x - mean) / denom * weight[i] + bias[i])
            .collect()
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn select_positions_by_hand() {
        assert_eq!(select_positions(&[1.0, 5.0, 2.0, 4.0, 3.0], 2), vec![1, 3]);
        assert_eq!(select_positions(&[2.0, 1.0, 1.0, 0.5], 2), vec![0, 1]);
        let neg_zero = 0.0f32.copysign(-1.0);
        assert_eq!(neg_zero.to_bits(), 0x8000_0000);
        assert_eq!(select_positions(&[neg_zero, 0.0, 1.0], 2), vec![0, 2]);
        assert_eq!(select_positions(&[-5.0, -1.0, -3.0, -2.0], 2), vec![1, 3]);
        assert_eq!(select_positions(&[3.0, 1.0, 2.0], 3), vec![0, 1, 2]);
        assert_eq!(select_positions(&[3.0, 1.0, 2.0], 5), vec![0, 1, 2]);
    }

    #[test]
    fn layernorm_uses_population_variance() {
        let v = [1.0f32, 2.0, 3.0, 4.0];
        let weight = [2.0f32, 1.0, 0.5, 1.0];
        let bias = [0.1f32, -0.2, 0.3, 0.0];
        let got = layernorm(&v, &weight, &bias, 0.0);
        let want = [-2.5832816f32, -0.6472136, 0.5236068, 1.3416408];
        for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
            assert!((g - w).abs() <= 1e-5, "layernorm[{i}] = {g}, expected {w}");
        }
    }

    #[test]
    fn indexer_relu_clips_only_the_dot_and_negative_iw_lowers_score() {
        let iq = [1.0f32, 0.0];
        let below = [-10.0f32, 0.0];
        let clipped = indexer_scores(&iq, &[100.0], &below, 1, 2, 1);
        assert_eq!(clipped, vec![0.0]);
        let positive = [2.0f32, 0.0];
        let up = indexer_scores(&iq, &[10.0], &positive, 1, 2, 1)[0];
        let down = indexer_scores(&iq, &[-10.0], &positive, 1, 2, 1)[0];
        assert!(up > 0.0);
        assert!(down < 0.0);
        assert!(down < up);
    }

    #[test]
    fn sparse_step_matches_independent_rule() {
        let cfg = unit_config();
        assert_eq!(cfg.dsa.topk, 4);
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let d = random_dsa_weights(&cfg, &mut rng);
        let mut x_rng = Rng(0x1234_5678_9abc_def0);
        let dim = cfg.dim;
        let heads = cfg.n_heads;
        let head_dim = cfg.head_dim;
        let kv_heads = cfg.n_kv_heads;
        let ih = cfg.dsa.n_heads;
        let id = cfg.dsa.head_dim;
        let kv_row = kv_heads * head_dim;
        let indexer = d.indexer.as_ref().expect("indexer");
        let mut k_cache = Vec::new();
        let mut v_cache = Vec::new();
        let mut idx_cache = Vec::new();
        let mut ref_k_cache = Vec::new();
        let mut ref_v_cache = Vec::new();
        let mut ref_idx_cache: Vec<f32> = Vec::new();
        for pos in 0..12 {
            let x = x_rng.vec(dim, -1.0, 1.0);
            let got = dsa_step(
                &d,
                &x,
                pos,
                &mut k_cache,
                &mut v_cache,
                &mut idx_cache,
                &cfg,
            );
            let ik_raw = ref_matvec(&indexer.wk, &x, id, dim);
            let ik = ref_ln(
                &ik_raw,
                &indexer.k_norm_weight,
                &indexer.k_norm_bias,
                cfg.dsa.norm_eps,
            );
            if ref_idx_cache.len() < (pos + 1) * id {
                ref_idx_cache.resize((pos + 1) * id, 0.0);
            }
            ref_idx_cache[pos * id..(pos + 1) * id].copy_from_slice(&ik);
            let mut kept = vec![true; pos + 1];
            if pos + 1 > cfg.dsa.topk {
                let x_norm = ref_ln(
                    &x,
                    &indexer.q_norm_weight,
                    &indexer.q_norm_bias,
                    cfg.dsa.norm_eps,
                );
                let iq = ref_matvec(&indexer.wq_b, &x_norm, ih * id, dim);
                let w_raw = ref_matvec(&indexer.weights_proj, &x, ih, dim);
                let norm = ((ih * id) as f32).sqrt();
                let iw: Vec<f32> = w_raw.iter().map(|&v| v / norm).collect();
                let mut score = vec![0.0f32; pos + 1];
                for j in 0..=pos {
                    let key = &ref_idx_cache[j * id..(j + 1) * id];
                    let mut s = 0.0f32;
                    for h in 0..ih {
                        let qh = &iq[h * id..(h + 1) * id];
                        let dp = ref_dot(qh, key);
                        let relu = if dp > 0.0 { dp } else { 0.0 };
                        s += relu * iw[h];
                    }
                    score[j] = s;
                }
                let mut pairs: Vec<(f32, usize)> = score
                    .iter()
                    .enumerate()
                    .map(|(j, &s)| (s + 0.0, j))
                    .collect();
                pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                pairs.truncate(cfg.dsa.topk);
                kept = vec![false; pos + 1];
                for (_, j) in pairs {
                    kept[j] = true;
                }
            }
            let q = ref_matvec(&d.wq, &x, heads * head_dim, dim);
            let k = ref_matvec(&d.wk, &x, kv_heads * head_dim, dim);
            let v = ref_matvec(&d.wv, &x, kv_heads * head_dim, dim);
            if ref_k_cache.len() < (pos + 1) * kv_row {
                ref_k_cache.resize((pos + 1) * kv_row, 0.0);
                ref_v_cache.resize((pos + 1) * kv_row, 0.0);
            }
            ref_k_cache[pos * kv_row..(pos + 1) * kv_row].copy_from_slice(&k);
            ref_v_cache[pos * kv_row..(pos + 1) * kv_row].copy_from_slice(&v);
            let scale = 1.0 / (head_dim as f32).sqrt();
            let mut attn = vec![0.0f32; heads * head_dim];
            for h in 0..heads {
                let qh = &q[h * head_dim..(h + 1) * head_dim];
                let mut scores = vec![0.0f32; pos + 1];
                let mut max_s = f32::NEG_INFINITY;
                for t in 0..=pos {
                    if !kept[t] {
                        continue;
                    }
                    let kt = &ref_k_cache[t * kv_row..(t + 1) * kv_row];
                    let mut dp = 0.0f32;
                    for i in 0..head_dim {
                        dp += qh[i] * kt[i];
                    }
                    let s = dp * scale;
                    scores[t] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum = 0.0f32;
                for t in 0..=pos {
                    if kept[t] {
                        scores[t] = (scores[t] - max_s).exp();
                        sum += scores[t];
                    } else {
                        scores[t] = 0.0;
                    }
                }
                for score in &mut scores {
                    *score /= sum;
                }
                for i in 0..head_dim {
                    let mut val = 0.0f32;
                    for t in 0..=pos {
                        let vt = &ref_v_cache[t * kv_row..(t + 1) * kv_row];
                        val += scores[t] * vt[i];
                    }
                    attn[h * head_dim + i] = val;
                }
            }
            let want = ref_matvec(&d.wo, &attn, dim, heads * head_dim);
            let mut max_diff = 0.0f32;
            let mut max_ref = 0.0f32;
            for (&g, &w) in got.iter().zip(&want) {
                assert!(g.is_finite() && w.is_finite(), "pos {pos}");
                max_diff = max_diff.max((g - w).abs());
                max_ref = max_ref.max(w.abs());
            }
            let rel = max_diff / max_ref.max(1e-6);
            assert!(
                rel <= 1e-5,
                "pos {pos}: relative difference {rel} (max_diff {max_diff}, max_ref {max_ref})"
            );
        }
    }

    #[test]
    fn unselected_current_position_does_not_affect_output() {
        let cfg = unit_config();
        let dim = cfg.dim;
        let id = cfg.dsa.head_dim;
        let ih = cfg.dsa.n_heads;
        let heads = cfg.n_heads;
        let head_dim = cfg.head_dim;
        let kv_row = cfg.n_kv_heads * head_dim;
        let mut indexer_wk = vec![0.0f32; id * dim];
        for i in 0..id {
            indexer_wk[i * dim + i] = 1.0;
        }
        let mut wq_b = vec![0.0f32; ih * id * dim];
        wq_b[0] = 1.0;
        let mut weights_proj = vec![0.0f32; ih * dim];
        weights_proj[0] = 1.0;
        let mut wv = vec![0.0f32; kv_row * dim];
        for i in 0..kv_row {
            wv[i * dim + i] = 1.0;
        }
        let mut wq = vec![0.0f32; heads * head_dim * dim];
        for i in 0..heads * head_dim {
            wq[i * dim + i] = 1.0;
        }
        let mut wk = vec![0.0f32; kv_row * dim];
        for i in 0..kv_row {
            wk[i * dim + i] = 1.0;
        }
        let mut wo = vec![0.0f32; dim * heads * head_dim];
        for i in 0..dim {
            wo[i * (heads * head_dim) + i] = 1.0;
        }
        let d = DsaWeights {
            wq,
            wk,
            wv,
            wo,
            indexer: Some(IndexerWeights {
                wk: indexer_wk,
                wq_b,
                weights_proj,
                k_norm_weight: vec![1.0; id],
                k_norm_bias: vec![0.0; id],
                q_norm_weight: vec![1.0; dim],
                q_norm_bias: vec![0.0; dim],
            }),
        };
        let mut x_early = vec![0.0f32; dim];
        x_early[0] = 1.0;
        let mut x_cur = vec![0.0f32; dim];
        for v in x_cur.iter_mut().take(id) {
            *v = 1.0;
        }
        let mut k_cache = Vec::new();
        let mut v_cache = Vec::new();
        let mut idx_cache = Vec::new();
        for pos in 0..5 {
            let _ = dsa_step(
                &d,
                &x_early,
                pos,
                &mut k_cache,
                &mut v_cache,
                &mut idx_cache,
                &cfg,
            );
        }
        let out = dsa_step(
            &d,
            &x_cur,
            5,
            &mut k_cache,
            &mut v_cache,
            &mut idx_cache,
            &cfg,
        );
        let indexer = d.indexer.as_ref().unwrap();
        let x_norm = layernorm(
            &x_cur,
            &indexer.q_norm_weight,
            &indexer.q_norm_bias,
            cfg.dsa.norm_eps,
        );
        let iq = matvec(&indexer.wq_b, &x_norm, ih * id, dim);
        let w_raw = matvec(&indexer.weights_proj, &x_cur, ih, dim);
        let norm = ((ih * id) as f32).sqrt();
        let iw: Vec<f32> = w_raw.iter().map(|&v| v / norm).collect();
        let score = indexer_scores(&iq, &iw, &idx_cache, ih, id, 6);
        assert!(score[5] < score[0], "current position must lose: {score:?}");
        let selected = select_positions(&score, cfg.dsa.topk);
        assert_eq!(selected, vec![0, 1, 2, 3]);
        assert!(!selected.contains(&5));
        let q = matvec(&d.wq, &x_cur, heads * head_dim, dim);
        let same = dsa_attention(&d, &q, &k_cache, &v_cache, &selected, &cfg);
        assert_eq!(bits(&same), bits(&out), "dsa_step used different positions");
        for (i, val) in v_cache[5 * kv_row..6 * kv_row].iter_mut().enumerate() {
            *val = 1000.0 + i as f32;
        }
        let altered = dsa_attention(&d, &q, &k_cache, &v_cache, &selected, &cfg);
        assert_eq!(
            bits(&altered),
            bits(&out),
            "unselected value row changed output"
        );
    }

    #[test]
    fn router_tie_chooses_lower_expert_id() {
        let json = r#"{
            "dim": 4, "n_layers": 4, "head_dim": 4, "hidden_dim": 8,
            "n_heads": 1, "n_kv_heads": 1, "rope_theta": 10000.0,
            "norm_eps": 1e-5, "vocab_size": 2, "tied_embeddings": false,
            "max_position_embeddings": 16, "hybrid_layer_pattern": "M-ME",
            "squared_relu_tanh_clamp_scale": 16.0,
            "gdp": {
                "n_qk_heads": 1, "n_v_heads": 1, "qk_head_dim": 4,
                "v_head_dim": 4, "conv_kernel_size": 1,
                "output_gate": "mamba2",
                "decay": {"activation": "softplus", "lower_bound": null},
                "num_householder": 1
            },
            "moe": {
                "num_experts": 4, "num_experts_per_tok": 2, "routed_scale": 1.0,
                "expert_hidden_dim": 1, "num_shared_experts": 1,
                "expert_latent_dim": 1, "expert_latent_rms_norm": true,
                "shortcut_moe_pos1": true, "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": true, "router_bias_space": "score",
                "first_k_dense_replace": 0, "route_every_n": 1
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
        let cfg = NemochonkConfig::from_json(json).expect("tie config");

        // Gate is zero, so all sigmoid scores equal 0.5. Expert 0 is above
        // the edge; experts 1 and 2 tie for the second slot. Expert 2 has a
        // negative output so choosing it flips the sign of the routed result.
        let m = MoeWeights {
            gate: vec![0.0; 4 * 4],
            router_bias: vec![0.5, 0.0, 0.0, -1.0],
            latent_down: vec![1.0, 0.0, 0.0, 0.0],
            latent_norm: vec![1.0],
            latent_up: vec![1.0, 0.0, 0.0, 0.0],
            shared_w1: vec![0.0; 4],
            shared_w2: vec![0.0; 4],
            expert_w1: vec![vec![1.0]; 4],
            expert_w2: vec![vec![0.0], vec![1.0], vec![-2.0], vec![0.0]],
        };
        let out = moe_step(&m, &[1.0, 0.0, 0.0, 0.0], &[0.0; 4], &cfg);
        assert!(out[0] > 0.99, "lower expert id must win the tie: {out:?}");
        assert_eq!(out[1..], [0.0, 0.0, 0.0]);
    }
}
