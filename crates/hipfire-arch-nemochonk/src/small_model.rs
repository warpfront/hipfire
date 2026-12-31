// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 tibcsi0407
// hipfire — see LICENSE and NOTICE in the project root.

use crate::config::NemochonkConfig;
use crate::oracle::{
    forward_step, BlockWeights as OBlockWeights, DenseWeights, DsaWeights, Ffn, GdpWeights, Mixer,
    ModelWeights, MoeWeights, OracleState,
};
use crate::weights::{config_entries, plan_load, stored_payload_bytes, StoredType};
use hipfire_runtime::hfq::{write_hfqm_package_mem, HfqFile, HfqMemTensor};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

pub(crate) const TINY_CONFIG_JSON: &str = r#"{
    "dim": 32,
    "n_layers": 8,
    "head_dim": 16,
    "hidden_dim": 32,
    "n_heads": 2,
    "n_kv_heads": 1,
    "rope_theta": 10000.0,
    "norm_eps": 1e-5,
    "vocab_size": 128,
    "tied_embeddings": false,
    "max_position_embeddings": 2048,
    "hybrid_layer_pattern": "M-ME*E*M",
    "ffn_type": "squared_relu",
    "squared_relu_tanh_clamp_scale": 16.0,
    "unemb_logits_in_fp32": true,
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
        "norm_eps": 1e-6,
        "sharing": "off,off,off,off,full,off,full,off",
        "fp8_indexer": true,
        "fp8_kv_cache": true
    },
    "moe": {
        "num_experts": 64,
        "num_experts_per_tok": 10,
        "routed_scale": 3.16,
        "expert_hidden_dim": 32,
        "num_shared_experts": 1,
        "expert_latent_dim": 32,
        "expert_latent_rms_norm": true,
        "shortcut_moe_pos1": true,
        "experts_fake_quant": "mxfp4",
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

    fn i(&mut self, lo: i32, hi: i32) -> i32 {
        let span = (hi - lo + 1) as u64;
        lo + (self.next() % span) as i32
    }
}

fn tiny_config() -> NemochonkConfig {
    NemochonkConfig::from_json(TINY_CONFIG_JSON).expect("tiny config parse")
}

fn f16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127;
    let frac = b & 0x007f_ffff;
    if exp < -14 {
        return sign;
    }
    if exp > 15 {
        return sign | 0x7c00;
    }
    let mut half_exp = (exp + 15) as u32;
    let mut mantissa = frac >> 13;
    let remainder = frac & 0x1fff;
    if remainder > 0x1000 || (remainder == 0x1000 && mantissa & 1 != 0) {
        mantissa += 1;
    }
    if mantissa == 0x400 {
        mantissa = 0;
        half_exp += 1;
    }
    if half_exp >= 31 {
        return sign | 0x7c00;
    }
    sign | (half_exp as u16) << 10 | mantissa as u16
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((bits >> 10) & 0x1f) as i32;
    let frac = (bits & 0x3ff) as f32;
    if exp == 0 {
        sign * frac * 2.0f32.powi(-24)
    } else if exp == 31 {
        if frac == 0.0 {
            sign * f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        sign * (1.0 + frac / 1024.0) * 2.0f32.powi(exp - 15)
    }
}

const HFP4_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

fn encode_q8(rows: usize, k: usize, shuffled_head: bool, rng: &mut Rng) -> Vec<u8> {
    let blocks = k / 32;
    let mut out = Vec::with_capacity(rows * blocks * 34);
    for _ in 0..rows {
        let mut head_q = Vec::new();
        if shuffled_head {
            for _ in 0..k {
                head_q.push(rng.i(-127, 127));
            }
            for i in (1..k).rev() {
                let j = (rng.next() % (i as u64 + 1)) as usize;
                head_q.swap(i, j);
            }
        }
        for block in 0..blocks {
            let exponent = rng.i(-8, -4);
            let scale_bits = f16_bits(2.0f32.powi(exponent));
            out.extend_from_slice(&scale_bits.to_ne_bytes());
            for within in 0..32 {
                let q = if shuffled_head {
                    head_q[block * 32 + within]
                } else {
                    rng.i(-127, 127)
                };
                out.push(q as i8 as u8);
            }
        }
    }
    out
}

fn decode_q8(rows: usize, k: usize, bytes: &[u8]) -> Vec<f32> {
    let blocks = k / 32;
    assert_eq!(bytes.len(), rows * blocks * 34);
    let mut out = Vec::with_capacity(rows * k);
    let mut at = 0;
    for _ in 0..rows {
        for _ in 0..blocks {
            let scale = f16_bits_to_f32(u16::from_le_bytes([bytes[at], bytes[at + 1]]));
            at += 2;
            for i in 0..32 {
                out.push(scale * (bytes[at + i] as i8) as f32);
            }
            at += 32;
        }
    }
    out
}

fn bf16_of(v: f32) -> u16 {
    let b = v.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

fn encode_bf16(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| bf16_of(v).to_le_bytes())
        .collect()
}

fn decode_bf16(bytes: &[u8]) -> Vec<f32> {
    let (pairs, _) = bytes.as_chunks::<2>();
    pairs
        .iter()
        .map(|&c| f32::from_bits((u16::from_le_bytes(c) as u32) << 16))
        .collect()
}

fn encode_hfp4(rows: usize, k: usize, rng: &mut Rng) -> Vec<u8> {
    let stride = 16 + (k / 32) * 17;
    let mut out = vec![0u8; rows * stride];
    let scales = [0.25f32, 0.5, 0.37];
    for row in 0..rows {
        let base = row * stride;
        let scale_bits = f16_bits(scales[row % scales.len()]);
        out[base] = scale_bits as u8;
        out[base + 1] = (scale_bits >> 8) as u8;
        for block in 0..k / 32 {
            let payload = base + 16 + block * 17;
            out[payload] = rng.i(122, 126) as u8;
            for i in 0..16 {
                let (low, high) = if row == 0 && block == 0 {
                    ((2 * i) as u8, (2 * i + 1) as u8)
                } else {
                    (rng.i(0, 15) as u8, rng.i(0, 15) as u8)
                };
                out[payload + 1 + i] = low | (high << 4);
            }
        }
    }
    out
}

fn decode_hfp4(rows: usize, k: usize, bytes: &[u8]) -> Vec<f32> {
    let stride = 16 + (k / 32) * 17;
    assert_eq!(bytes.len(), rows * stride);
    let mut out = Vec::with_capacity(rows * k);
    for row in 0..rows {
        let enc = &bytes[row * stride..(row + 1) * stride];
        let scale = f16_bits_to_f32(u16::from_le_bytes([enc[0], enc[1]]));
        for c in 0..k {
            let block = c / 32;
            let within = c % 32;
            let payload = 16 + block * 17;
            let exponent = enc[payload] as i32;
            let packed = enc[payload + 1 + within / 2];
            let code = if within % 2 == 0 {
                packed & 15
            } else {
                packed >> 4
            } as usize;
            out.push(scale * 2.0f32.powi(exponent - 127) * HFP4_LUT[code]);
        }
    }
    out
}

fn float_value(name: &str, rng: &mut Rng, bf16: bool) -> f32 {
    if name.ends_with("norm.weight") {
        rng.f(0.5, 1.5)
    } else if name.ends_with("dt_bias") {
        rng.f(-2.0, 2.0)
    } else if name.ends_with("A_log") {
        rng.f(-1.0, 1.0)
    } else if name.ends_with("router_biases") {
        rng.f(-0.2, 0.2)
    } else if name.contains("logit") {
        rng.f(-2.0, 2.0)
    } else if bf16 && name == "tok_embeddings.weight" {
        rng.f(-0.5, 0.5)
    } else if bf16 {
        rng.f(-0.08, 0.08)
    } else if name.contains("conv1d") {
        rng.f(-0.2, 0.2)
    } else {
        rng.f(-0.5, 0.5)
    }
}

fn payload_and_values(name: &str, qt: u8, shape: &[usize], rng: &mut Rng) -> (Vec<u8>, Vec<f32>) {
    let elems: usize = shape.iter().product();
    match qt {
        2 => {
            let vals: Vec<f32> = (0..elems).map(|_| float_value(name, rng, false)).collect();
            let bytes = vals.iter().flat_map(|v| v.to_ne_bytes()).collect();
            (bytes, vals)
        }
        16 => {
            let vals: Vec<f32> = (0..elems).map(|_| float_value(name, rng, true)).collect();
            let bytes = encode_bf16(&vals);
            let vals = decode_bf16(&bytes);
            (bytes, vals)
        }
        3 => {
            let (rows, k) = (shape[0], shape[1]);
            let bytes = encode_q8(rows, k, name == "output.weight", rng);
            let vals = decode_q8(rows, k, &bytes);
            (bytes, vals)
        }
        21 => {
            let (rows, k) = (shape[0], shape[1]);
            let bytes = encode_hfp4(rows, k, rng);
            let vals = decode_hfp4(rows, k, &bytes);
            (bytes, vals)
        }
        other => panic!("test payload: unsupported quant type {other} for {name}"),
    }
}

fn temp_hfq(tag: &str) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let next = NEXT.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "hipfire_nemochonk_small_{tag}_{}_{}_{next}.hfq",
        std::process::id(),
        nanos
    ))
}

fn tiny_entries(
    cfg: &NemochonkConfig,
    with_indexer: bool,
) -> (Vec<HfqMemTensor>, HashMap<String, Vec<f32>>) {
    let mut rng = Rng(0x0f1e_2d3c_4b5a_6978);
    let mut entries = config_entries(cfg);
    if !with_indexer {
        entries.retain(|e| !e.name.contains(".attention.indexer."));
    }
    let mut tensors = Vec::with_capacity(entries.len());
    let mut values = HashMap::new();
    for e in entries {
        let (data, vals) = payload_and_values(&e.name, e.quant_type, &e.shape, &mut rng);
        let stored = match e.quant_type {
            2 => StoredType::F32,
            3 => StoredType::Q8F16,
            16 => StoredType::Bf16,
            21 => StoredType::Hfp4g32,
            other => panic!("unknown quant type {other}"),
        };
        assert_eq!(
            data.len() as u64,
            stored_payload_bytes(stored, &e.shape).expect("payload bytes"),
            "payload length for {}",
            e.name
        );
        tensors.push(HfqMemTensor {
            name: e.name.clone(),
            quant_type: e.quant_type,
            shape: e.shape.iter().map(|&d| d as u32).collect(),
            group_size: 0,
            data,
        });
        values.insert(e.name, vals);
    }
    (tensors, values)
}

pub(crate) struct SmallModelFile {
    pub(crate) path: PathBuf,
    pub(crate) config: NemochonkConfig,
    with_indexer: bool,
    tensors: Vec<HfqMemTensor>,
    values: HashMap<String, Vec<f32>>,
}

impl SmallModelFile {
    pub(crate) fn new(tag: &str) -> Self {
        Self::build(tag, false, None)
    }

    pub(crate) fn new_with_indexer(tag: &str) -> Self {
        Self::build(tag, true, None)
    }

    pub(crate) fn new_with_topk(tag: &str, topk: usize) -> Self {
        Self::build(tag, false, Some(topk))
    }

    pub(crate) fn new_with_indexer_topk(tag: &str, topk: usize) -> Self {
        Self::build(tag, true, Some(topk))
    }

    fn build(tag: &str, with_indexer: bool, topk: Option<usize>) -> Self {
        let mut value: Value =
            serde_json::from_str(TINY_CONFIG_JSON).expect("tiny config JSON value");
        if let Some(topk) = topk {
            value["dsa"]["topk"] = json!(topk);
        }
        let config = if topk.is_some() {
            NemochonkConfig::from_json(&value.to_string()).expect("edited tiny config parse")
        } else {
            tiny_config()
        };
        let (tensors, values) = tiny_entries(&config, with_indexer);
        let path = temp_hfq(tag);
        let metadata = json!({
            "architecture": "nemochonk",
            "config": value,
        })
        .to_string();
        let fixture = Self {
            path,
            config,
            with_indexer,
            tensors,
            values,
        };
        write_hfqm_package_mem(&fixture.path, 27, &metadata, &fixture.tensors)
            .expect("write small HFQ");
        fixture
    }

    pub(crate) fn oracle_weights(&self) -> ModelWeights {
        tiny_oracle_weights(&self.config, &self.values, self.with_indexer)
    }
}

impl Drop for SmallModelFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn take_logits(vals: &HashMap<String, Vec<f32>>, name: &str) -> [f32; 3] {
    let v = vals
        .get(name)
        .unwrap_or_else(|| panic!("missing test tensor {name}"));
    assert_eq!(v.len(), 3, "{name}");
    [v[0], v[1], v[2]]
}

fn tiny_oracle_weights(
    cfg: &NemochonkConfig,
    vals: &HashMap<String, Vec<f32>>,
    with_indexer: bool,
) -> ModelWeights {
    let get = |name: &str| -> Vec<f32> {
        vals.get(name)
            .unwrap_or_else(|| panic!("missing test tensor {name}"))
            .clone()
    };
    let mut blocks = Vec::new();
    for block in &cfg.blocks {
        let p = format!("layers.{}.", block.mix);
        let mixer = match block.mixer {
            crate::config::MixerKind::Gdp => Mixer::Gdp(GdpWeights {
                wq: get(&format!("{p}attention.wq.weight")),
                wk: get(&format!("{p}attention.wk.weight")),
                wv: get(&format!("{p}attention.wv.weight")),
                wo_gate: get(&format!("{p}attention.wo_gate.weight")),
                w_decay: get(&format!("{p}attention.w_decay.weight")),
                w_beta: get(&format!("{p}attention.w_beta.weight")),
                q_conv: get(&format!("{p}attention.q_conv1d.weight")),
                k_conv: get(&format!("{p}attention.k_conv1d.weight")),
                v_conv: get(&format!("{p}attention.v_conv1d.weight")),
                a_log: get(&format!("{p}attention.decay.A_log")),
                dt_bias: get(&format!("{p}attention.decay.dt_bias")),
                o_norm: get(&format!("{p}attention.o_norm.weight")),
                wo: get(&format!("{p}attention.wo.weight")),
            }),
            crate::config::MixerKind::Dsa => Mixer::Dsa(DsaWeights {
                wq: get(&format!("{p}attention.wq.weight")),
                wk: get(&format!("{p}attention.wk.weight")),
                wv: get(&format!("{p}attention.wv.weight")),
                wo: get(&format!("{p}attention.wo.weight")),
                indexer: if with_indexer {
                    let n = format!("{p}attention.indexer.");
                    Some(crate::oracle::IndexerWeights {
                        wk: get(&format!("{n}wk.weight")),
                        wq_b: get(&format!("{n}wq_b.weight")),
                        weights_proj: get(&format!("{n}weights_proj.weight")),
                        k_norm_weight: get(&format!("{n}k_norm.weight")),
                        k_norm_bias: get(&format!("{n}k_norm.bias")),
                        q_norm_weight: get(&format!("{n}q_input_norm.weight")),
                        q_norm_bias: get(&format!("{n}q_input_norm.bias")),
                    })
                } else {
                    None
                },
            }),
        };
        let shortcut_read_logit = block.ffn.and_then(|_| {
            vals.get(&format!("{p}shortcut_moe_reader.read_logit"))
                .map(|_| take_logits(vals, &format!("{p}shortcut_moe_reader.read_logit")))
        });
        let shortcut_norm = block.ffn.and_then(|_| {
            vals.get(&format!("{p}shortcut_moe_pre_norm.weight"))
                .map(|_| get(&format!("{p}shortcut_moe_pre_norm.weight")))
        });
        let ffn = block.ffn.map(|kind| match kind {
            crate::config::FfnKind::Dense => {
                let f = format!("layers.{}.", block.ffn_at.unwrap_or(block.mix));
                Ffn::Dense(DenseWeights {
                    w1: get(&format!("{f}ffn.ffn.w1.weight")),
                    w2: get(&format!("{f}ffn.ffn.w2.weight")),
                })
            }
            crate::config::FfnKind::Moe => {
                let ne = cfg.moe.num_experts;
                let mut expert_w1 = Vec::new();
                let mut expert_w2 = Vec::new();
                for e in 0..ne {
                    expert_w1.push(get(&format!("{p}experts.{e}.w1.weight")));
                    expert_w2.push(get(&format!("{p}experts.{e}.w2.weight")));
                }
                Ffn::Moe(MoeWeights {
                    gate: get(&format!("{p}gate.weight")),
                    router_bias: get(&format!("{p}router_biases")),
                    latent_down: get(&format!("{p}routed_expert_down_proj.weight")),
                    latent_norm: get(&format!("{p}routed_expert_norm.weight")),
                    latent_up: get(&format!("{p}routed_expert_up_proj.weight")),
                    shared_w1: get(&format!("{p}shared_experts.w1.weight")),
                    shared_w2: get(&format!("{p}shared_experts.w2.weight")),
                    expert_w1,
                    expert_w2,
                })
            }
        });
        let (ffn_norm, ffn_read_logit, ffn_write_logit, ffn_retention_logit) = match block.ffn {
            Some(crate::config::FfnKind::Dense) => {
                let f = format!("layers.{}.", block.ffn_at.unwrap_or(block.mix));
                (
                    Some(get(&format!("{f}ffn_norm.weight"))),
                    Some(take_logits(
                        vals,
                        &format!("{f}ffn_connection.reader.read_logit"),
                    )),
                    Some(take_logits(
                        vals,
                        &format!("{f}ffn_connection.writer.write_logit"),
                    )),
                    Some(take_logits(
                        vals,
                        &format!("{f}ffn_connection.writer.discount.retention_logit"),
                    )),
                )
            }
            Some(crate::config::FfnKind::Moe) => (
                Some(get(&format!("{p}ffn_norm.weight"))),
                Some(take_logits(
                    vals,
                    &format!("{p}ffn_connection.reader.read_logit"),
                )),
                Some(take_logits(
                    vals,
                    &format!("{p}ffn_connection.writer.write_logit"),
                )),
                Some(take_logits(
                    vals,
                    &format!("{p}ffn_connection.writer.discount.retention_logit"),
                )),
            ),
            None => (None, None, None, None),
        };
        blocks.push(OBlockWeights {
            mixer,
            ffn,
            mixer_norm: get(&format!("{p}attention_norm.weight")),
            mixer_read_logit: take_logits(
                vals,
                &format!("{p}attention_connection.reader.read_logit"),
            ),
            mixer_write_logit: take_logits(
                vals,
                &format!("{p}attention_connection.writer.write_logit"),
            ),
            mixer_retention_logit: take_logits(
                vals,
                &format!("{p}attention_connection.writer.discount.retention_logit"),
            ),
            shortcut_read_logit,
            shortcut_norm,
            ffn_norm,
            ffn_read_logit,
            ffn_write_logit,
            ffn_retention_logit,
        });
    }
    ModelWeights {
        embedding: get("tok_embeddings.weight"),
        output: get("output.weight"),
        readout_read_logit: take_logits(vals, "wide_residual_readout.read_logit"),
        readout_norm: get("norm.weight"),
        blocks,
        mtp: None,
    }
}

fn reverse_router_bias(weights: &mut ModelWeights, target: usize) {
    let mut index = 0;
    for block in &mut weights.blocks {
        if let Some(Ffn::Moe(moe)) = block.ffn.as_mut() {
            if index == target {
                moe.router_bias.reverse();
            }
            index += 1;
        }
    }
    assert_eq!(index, 2, "the fixture has two MoE blocks");
}

#[test]
fn small_model_is_consistent() {
    let fixture = SmallModelFile::new("consistent");
    let cfg = &fixture.config;
    let hfq = HfqFile::open(&fixture.path).expect("open small HFQ");
    let entries: Vec<crate::weights::PlanEntry> = hfq
        .tensors()
        .iter()
        .map(|t| crate::weights::PlanEntry {
            name: t.name.clone(),
            quant_type: t.quant_type,
            shape: t.shape.iter().map(|&d| d as usize).collect(),
            byte_size: t.data_size as u64,
        })
        .collect();
    assert!(
        hfq.tensors()
            .iter()
            .all(|t| !t.name.contains(".attention.indexer.")),
        "default small file must carry no index tensors"
    );
    let plan = plan_load(cfg, &entries).expect("small load plan");
    assert!(plan.loaded_tensors > 0);
    assert_eq!(plan.skipped_mtp, 0);

    let weights = fixture.oracle_weights();
    weights.validate(cfg).expect("oracle weights validate");
    let mut state = OracleState::new(cfg);
    let tokens = [3u32, 17, 42, 5, 60, 1];
    let mut greedy = Vec::new();
    let mut original_logits = Vec::new();
    for &token in &tokens {
        let out = forward_step(cfg, &weights, &mut state, token).expect("oracle step");
        for &v in &out.logits {
            assert!(v.is_finite(), "non-finite logit");
        }
        let largest = out.logits.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
        assert!(
            (1.0e-2..=1.0e3).contains(&largest),
            "largest logit magnitude outside [1e-2, 1e3]: {largest}"
        );
        assert!(
            out.hidden.iter().any(|&v| v > 0.0) && out.hidden.iter().any(|&v| v < 0.0),
            "final stream must contain both signs at token {token}"
        );
        original_logits.push(out.logits.clone());
        let best = out
            .logits
            .iter()
            .enumerate()
            .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
            .map(|(i, _)| i)
            .expect("vocab nonempty");
        greedy.push(best);
    }
    for target in 0..2 {
        let mut reversed = fixture.oracle_weights();
        reverse_router_bias(&mut reversed, target);
        let mut reversed_state = OracleState::new(cfg);
        let mut changed = false;
        for (step, &token) in tokens.iter().enumerate() {
            let out = forward_step(cfg, &reversed, &mut reversed_state, token)
                .expect("reversed-router oracle step");
            changed |= out.logits.as_slice() != original_logits[step].as_slice();
        }
        assert!(
            changed,
            "reversing router bias must change the run for MoE block {target}"
        );
    }
    greedy.sort_unstable();
    greedy.dedup();
    assert!(
        greedy.len() >= 2,
        "six tokens must yield at least two distinct greedy ids: {greedy:?}"
    );
}

#[test]
fn small_model_with_indexer_is_consistent() {
    let fixture = SmallModelFile::new_with_indexer("indexer");
    let cfg = &fixture.config;
    let hfq = HfqFile::open(&fixture.path).expect("open indexed small HFQ");
    assert_eq!(
        hfq.tensors()
            .iter()
            .filter(|t| t.name.contains(".attention.indexer."))
            .count(),
        cfg.n_dsa() * 7
    );
    let weights = fixture.oracle_weights();
    let indexed = weights
        .blocks
        .iter()
        .filter(|b| matches!(&b.mixer, Mixer::Dsa(d) if d.indexer.is_some()))
        .count();
    assert_eq!(indexed, cfg.n_dsa());
    weights
        .validate(cfg)
        .expect("indexed oracle weights validate");
    let mut state = OracleState::new(cfg);
    for &token in &[3u32, 17, 42] {
        let out = forward_step(cfg, &weights, &mut state, token).expect("indexed oracle step");
        assert!(out.logits.iter().all(|v| v.is_finite()), "non-finite logit");
    }
}

#[test]
#[ignore = "requires a gfx1151 GPU"]
fn small_model_indexer_loads_gpu() {
    use crate::config::MixerKind;
    use crate::state::NemochonkState;
    use crate::weights::{MixerWeights, NemochonkWeights};
    use rdna_compute::Gpu;

    let mut gpu = Gpu::init_with_device(0).expect("open gfx1151 GPU 0");
    let fixture = SmallModelFile::new_with_indexer("gpu_indexer");
    let mut hfq = HfqFile::open(&fixture.path).expect("open small HFQ for GPU");
    let weights = NemochonkWeights::load(&mut hfq, &fixture.config, &mut gpu)
        .expect("load small GPU weights");
    let dsa_block = fixture
        .config
        .blocks
        .iter()
        .position(|b| b.mixer == MixerKind::Dsa)
        .expect("a DSA block");
    let block = fixture.config.blocks[dsa_block];
    let MixerWeights::Dsa(dsa) = &weights.blocks[dsa_block].mixer else {
        panic!("DSA block has the wrong mixer")
    };
    let indexer = dsa.indexer.as_ref().expect("indexer loaded");
    let p = format!("layers.{}.attention.indexer.", block.mix);
    for (suffix, tensor) in [
        ("wk.weight", &indexer.wk),
        ("wq_b.weight", &indexer.wq_b),
        ("weights_proj.weight", &indexer.weights_proj),
    ] {
        let name = format!("{p}{suffix}");
        let expected: Vec<u8> = fixture.values[&name]
            .iter()
            .flat_map(|&v| bf16_of(v).to_le_bytes())
            .collect();
        let got = gpu
            .download_raw_bytes(&tensor.buf)
            .expect("download BF16 indexer weight");
        assert_eq!(got, expected, "BF16 bits differ for {name}");
    }
    for (suffix, tensor) in [
        ("k_norm.weight", &indexer.k_norm_weight),
        ("k_norm.bias", &indexer.k_norm_bias),
        ("q_input_norm.weight", &indexer.q_norm_weight),
        ("q_input_norm.bias", &indexer.q_norm_bias),
    ] {
        let name = format!("{p}{suffix}");
        let expected = &fixture.values[&name];
        let got = gpu.download_f32(tensor).expect("download widened norm");
        assert_eq!(&got, expected, "widened values differ for {name}");
    }

    let max_ctx = fixture.config.dsa.topk + 40;
    let state = NemochonkState::new_at(&mut gpu, &fixture.config, max_ctx, true)
        .expect("allocate state beyond topk");
    assert_eq!(state.max_ctx, max_ctx);
    assert!(state.index_scratch.is_some(), "index scratch beyond topk");
    let with_keys = state
        .kv
        .iter()
        .filter(|slot| slot.as_ref().is_some_and(|kv| kv.index_keys.is_some()))
        .count();
    assert_eq!(with_keys, fixture.config.n_dsa());
    state.free_gpu(&mut gpu);
    weights.free_gpu(&mut gpu);
}
