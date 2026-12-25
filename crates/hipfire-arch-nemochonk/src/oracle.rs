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

/// DSA sparse-attention weights.
pub struct DsaWeights {
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    pub wo: Vec<f32>,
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
                }
            }
        }
        Self {
            pos: 0,
            gdp_states,
            gdp_rings,
            dsa_k_caches,
            dsa_v_caches,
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

fn dsa_step(
    d: &DsaWeights,
    x: &[f32],
    pos: usize,
    k_cache: &mut [f32],
    v_cache: &mut [f32],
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
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut attn = vec![0.0f32; heads * head_dim];
    for h in 0..heads {
        let qh = &q[h * head_dim..(h + 1) * head_dim];
        let mut scores = vec![0.0f32; pos + 1];
        let mut max_s = f32::NEG_INFINITY;
        for t in 0..=pos {
            let kt = &k_cache[t * kv_heads * head_dim..(t + 1) * kv_heads * head_dim];
            let mut dot = 0.0f32;
            for i in 0..head_dim {
                dot += qh[i] * kt[i];
            }
            let s = dot * scale;
            scores[t] = s;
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
            for t in 0..=pos {
                let vt = &v_cache[t * kv_heads * head_dim..(t + 1) * kv_heads * head_dim];
                val += scores[t] * vt[i];
            }
            attn[h * head_dim + i] = val;
        }
    }
    matvec(&d.wo, &attn, dim, heads * head_dim)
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
/// The oracle attends to all earlier positions, which equals the sparse
/// selection only up to `dsa.topk`; a position at or beyond that
/// limit is an error.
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
    if cfg.n_dsa() > 0 && state.pos >= cfg.dsa.topk {
        return Err(format!(
            "nemochonk: position {} >= dsa.topk {} (the oracle attends to all earlier positions, which equals the sparse selection only up to that length)",
            state.pos, cfg.dsa.topk
        ));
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
/// The oracle attends to all earlier positions, which equals the sparse
/// selection only up to `dsa.topk`; a position at or beyond that
/// limit is an error.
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
    let mixer_out = dsa_step(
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
