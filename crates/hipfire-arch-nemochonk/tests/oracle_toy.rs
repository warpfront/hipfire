// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 tibcsi0407
// hipfire — see LICENSE and NOTICE in the project root.

use hipfire_arch_nemochonk::config::{Block, FfnKind, MixerKind, NemochonkConfig};
use hipfire_arch_nemochonk::oracle::{
    forward_step, mtp_step, BlockWeights, DenseWeights, DsaWeights, Ffn, GdpWeights, Mixer,
    ModelWeights, MoeWeights, MtpState, MtpWeights, OracleState,
};

const SEED: u64 = 0x1234_5678_9abc_def0;

struct Xor(u64);
impl Xor {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn f(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * ((self.next() >> 40) as f32) / (1u64 << 24) as f32
    }
}

fn bf16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

fn bf16_deq(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn gen_bf16(rng: &mut Xor, len: usize, amp: f32) -> Vec<f32> {
    (0..len)
        .map(|_| bf16_deq(bf16_bits(rng.f(-1.0, 1.0) * amp)))
        .collect()
}

fn gen_norm(rng: &mut Xor, len: usize) -> Vec<f32> {
    (0..len)
        .map(|_| bf16_deq(bf16_bits(0.5 + 0.5 * rng.f(0.0, 1.0))))
        .collect()
}

fn gen_logits(rng: &mut Xor) -> [f32; 3] {
    [rng.f(-1.0, 1.0), rng.f(-1.0, 1.0), rng.f(-1.0, 1.0)]
}

fn toy_config_json() -> &'static str {
    r#"{
        "dim": 32,
        "n_layers": 7,
        "head_dim": 16,
        "hidden_dim": 64,
        "n_heads": 2,
        "n_kv_heads": 1,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": 64,
        "tied_embeddings": false,
        "max_position_embeddings": 2048,
        "hybrid_layer_pattern": "M-M*EME",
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
        "dsa": {
            "topk": 2048,
            "n_heads": 4,
            "head_dim": 128,
            "rope_head_dim": 0,
            "match_nope": true,
            "norm_eps": 1e-6,
            "sharing": "off,off,off,full,off,off,off",
            "fp8_indexer": true,
            "fp8_kv_cache": true
        },
        "moe": {
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "routed_scale": 3.16,
            "expert_hidden_dim": 16,
            "num_shared_experts": 1,
            "expert_latent_dim": 16,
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
        },
        "mtp": {
            "n_layers": 1,
            "norm_strategy": "megatron",
            "is_moe": true,
            "shortcut_moe": true,
            "nope": "nope",
            "depth": 3
        }
    }"#
}

fn toy_config() -> NemochonkConfig {
    NemochonkConfig::from_json(toy_config_json()).expect("toy config parse")
}

fn gen_gdp(cfg: &NemochonkConfig, rng: &mut Xor) -> GdpWeights {
    let dim = cfg.dim;
    let n_qk = cfg.gdp.n_qk_heads;
    let n_v = cfg.gdp.n_v_heads;
    let dq = cfg.gdp.qk_head_dim;
    let dv = cfg.gdp.v_head_dim;
    let rank = cfg.gdp.num_householder;
    let kernel = cfg.gdp.conv_kernel_size;
    GdpWeights {
        wq: gen_bf16(rng, n_qk * dq * dim, 0.05),
        wk: gen_bf16(rng, n_qk * rank * dq * dim, 0.05),
        wv: gen_bf16(rng, n_v * rank * dv * dim, 0.05),
        wo_gate: gen_bf16(rng, n_v * dv * dim, 0.05),
        w_decay: gen_bf16(rng, n_v * dim, 0.05),
        w_beta: gen_bf16(rng, n_v * rank * dim, 0.05),
        q_conv: gen_bf16(rng, n_qk * dq * kernel, 0.2),
        k_conv: gen_bf16(rng, n_qk * rank * dq * kernel, 0.2),
        v_conv: gen_bf16(rng, n_v * rank * dv * kernel, 0.2),
        a_log: gen_bf16(rng, n_v, 1.0),
        dt_bias: gen_bf16(rng, n_v, 1.0),
        o_norm: gen_norm(rng, n_v * dv),
        wo: gen_bf16(rng, dim * n_v * dv, 0.05),
    }
}

fn gen_dsa(cfg: &NemochonkConfig, rng: &mut Xor) -> DsaWeights {
    let dim = cfg.dim;
    let heads = cfg.n_heads;
    let head_dim = cfg.head_dim;
    let kv_heads = cfg.n_kv_heads;
    DsaWeights {
        wq: gen_bf16(rng, heads * head_dim * dim, 0.05),
        wk: gen_bf16(rng, kv_heads * head_dim * dim, 0.05),
        wv: gen_bf16(rng, kv_heads * head_dim * dim, 0.05),
        wo: gen_bf16(rng, dim * heads * head_dim, 0.05),
    }
}

fn gen_dense(cfg: &NemochonkConfig, rng: &mut Xor) -> DenseWeights {
    let dim = cfg.dim;
    let inner = cfg.hidden_dim;
    DenseWeights {
        w1: gen_bf16(rng, inner * dim, 0.05),
        w2: gen_bf16(rng, dim * inner, 0.05),
    }
}

fn gen_moe(cfg: &NemochonkConfig, rng: &mut Xor) -> MoeWeights {
    let dim = cfg.dim;
    let latent = cfg.moe.expert_latent_dim;
    let expert_mi = cfg.moe.expert_hidden_dim;
    let shared_mi = cfg.moe_shared_mi;
    let n_experts = cfg.moe.num_experts;
    let mut expert_w1 = Vec::with_capacity(n_experts);
    let mut expert_w2 = Vec::with_capacity(n_experts);
    for _ in 0..n_experts {
        expert_w1.push(gen_bf16(rng, expert_mi * latent, 0.05));
        expert_w2.push(gen_bf16(rng, latent * expert_mi, 0.05));
    }
    MoeWeights {
        gate: gen_bf16(rng, n_experts * dim, 0.05),
        router_bias: (0..n_experts).map(|_| rng.f(-0.2, 0.2)).collect(),
        latent_down: gen_bf16(rng, latent * dim, 0.05),
        latent_norm: gen_norm(rng, latent),
        latent_up: gen_bf16(rng, dim * latent, 0.05),
        shared_w1: gen_bf16(rng, shared_mi * dim, 0.05),
        shared_w2: gen_bf16(rng, dim * shared_mi, 0.05),
        expert_w1,
        expert_w2,
    }
}

fn gen_block(cfg: &NemochonkConfig, rng: &mut Xor, block: &Block) -> BlockWeights {
    let dim = cfg.dim;
    let mixer = match block.mixer {
        MixerKind::Gdp => Mixer::Gdp(gen_gdp(cfg, rng)),
        MixerKind::Dsa => Mixer::Dsa(gen_dsa(cfg, rng)),
    };
    let mut out = BlockWeights {
        mixer,
        ffn: None,
        mixer_norm: gen_norm(rng, dim),
        mixer_read_logit: gen_logits(rng),
        mixer_write_logit: gen_logits(rng),
        mixer_retention_logit: gen_logits(rng),
        shortcut_read_logit: None,
        shortcut_norm: None,
        ffn_norm: None,
        ffn_read_logit: None,
        ffn_write_logit: None,
        ffn_retention_logit: None,
    };
    if let Some(ffn_kind) = block.ffn {
        match ffn_kind {
            FfnKind::Dense => {
                out.ffn = Some(Ffn::Dense(gen_dense(cfg, rng)));
            }
            FfnKind::Moe => {
                out.ffn = Some(Ffn::Moe(gen_moe(cfg, rng)));
                out.shortcut_read_logit = Some(gen_logits(rng));
                out.shortcut_norm = Some(gen_norm(rng, dim));
            }
        }
        out.ffn_norm = Some(gen_norm(rng, dim));
        out.ffn_read_logit = Some(gen_logits(rng));
        out.ffn_write_logit = Some(gen_logits(rng));
        out.ffn_retention_logit = Some(gen_logits(rng));
    }
    out
}

fn gen_mtp(cfg: &NemochonkConfig, rng: &mut Xor) -> MtpWeights {
    let dim = cfg.dim;
    let layer = BlockWeights {
        mixer: Mixer::Dsa(gen_dsa(cfg, rng)),
        ffn: Some(Ffn::Moe(gen_moe(cfg, rng))),
        mixer_norm: gen_norm(rng, dim),
        mixer_read_logit: gen_logits(rng),
        mixer_write_logit: gen_logits(rng),
        mixer_retention_logit: gen_logits(rng),
        shortcut_read_logit: Some(gen_logits(rng)),
        shortcut_norm: Some(gen_norm(rng, dim)),
        ffn_norm: Some(gen_norm(rng, dim)),
        ffn_read_logit: Some(gen_logits(rng)),
        ffn_write_logit: Some(gen_logits(rng)),
        ffn_retention_logit: Some(gen_logits(rng)),
    };
    MtpWeights {
        mtp_linear: gen_bf16(rng, dim * 2 * dim, 0.05),
        embed_norm: gen_norm(rng, dim),
        hidden_norm: gen_norm(rng, dim),
        final_norm: gen_norm(rng, dim),
        layer,
    }
}

fn generate_weights(cfg: &NemochonkConfig, seed: u64) -> ModelWeights {
    let mut rng = Xor(seed);
    let dim = cfg.dim;
    let vocab = cfg.vocab_size;
    let embedding = gen_bf16(&mut rng, vocab * dim, 0.5);
    let output = gen_bf16(&mut rng, vocab * dim, 0.1);
    let readout_read_logit = gen_logits(&mut rng);
    let readout_norm = gen_norm(&mut rng, dim);
    let blocks = cfg
        .blocks
        .iter()
        .map(|b| gen_block(cfg, &mut rng, b))
        .collect();
    let mtp = Some(gen_mtp(cfg, &mut rng));
    ModelWeights {
        embedding,
        output,
        readout_read_logit,
        readout_norm,
        blocks,
        mtp,
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn steps_equal_a_fresh_run() {
    let cfg = toy_config();
    let weights = generate_weights(&cfg, SEED);
    let tokens = [3u32, 17, 42, 5, 60, 1];
    let mut state = OracleState::new(&cfg);
    let mut outputs = Vec::new();
    for &tok in &tokens {
        outputs.push(forward_step(&cfg, &weights, &mut state, tok).expect("step"));
    }
    for k in 0..tokens.len() {
        let mut fresh = OracleState::new(&cfg);
        let mut last = None;
        for &tok in &tokens[..=k] {
            last = Some(forward_step(&cfg, &weights, &mut fresh, tok).expect("fresh step"));
        }
        let last = last.unwrap();
        assert_eq!(
            bits(&last.logits),
            bits(&outputs[k].logits),
            "logits at {k}"
        );
        assert_eq!(
            bits(&last.hidden),
            bits(&outputs[k].hidden),
            "hidden at {k}"
        );
    }
}

#[test]
fn golden_logits() {
    let cfg = toy_config();
    let weights = generate_weights(&cfg, SEED);
    let tokens = [3u32, 17, 42, 5, 60, 1];
    let mut state = OracleState::new(&cfg);
    let mut out = None;
    for &tok in &tokens {
        out = Some(forward_step(&cfg, &weights, &mut state, tok).expect("step"));
    }
    let out = out.unwrap();
    let expected = [
        -0.12920776f32,
        0.06820866,
        -0.0654155,
        -0.16289043,
        0.59026974,
        0.32374156,
        0.012406484,
        0.0862463,
    ];
    for (i, (&got, &want)) in out.logits[..8].iter().zip(&expected).enumerate() {
        assert!(
            (got - want).abs() <= 1e-4,
            "logit[{i}] = {got}, expected {want}"
        );
    }
}

#[test]
fn context_changes_the_result() {
    let cfg = toy_config();
    let weights = generate_weights(&cfg, SEED);
    let tokens_a = [3u32, 17, 42, 5, 60, 1];
    let tokens_b = [4u32, 17, 42, 5, 60, 1];
    let mut state_a = OracleState::new(&cfg);
    let mut state_b = OracleState::new(&cfg);
    let mut out_a = None;
    let mut out_b = None;
    for (&a, &b) in tokens_a.iter().zip(&tokens_b) {
        out_a = Some(forward_step(&cfg, &weights, &mut state_a, a).expect("a"));
        out_b = Some(forward_step(&cfg, &weights, &mut state_b, b).expect("b"));
    }
    let out_a = out_a.unwrap();
    let out_b = out_b.unwrap();
    assert_ne!(bits(&out_a.logits), bits(&out_b.logits));
    assert_ne!(bits(&out_a.hidden), bits(&out_b.hidden));
}

#[test]
fn mtp_step_is_finite_and_uses_the_hidden_state() {
    let cfg = toy_config();
    let weights = generate_weights(&cfg, SEED);
    let dim = cfg.dim;
    let hidden_a: Vec<f32> = (0..dim).map(|i| (i as f32) * 0.01 - 0.15).collect();
    let mut hidden_b = hidden_a.clone();
    hidden_b[0] += 0.5;
    let mut state_a = MtpState::new(&cfg);
    let mut state_b = MtpState::new(&cfg);
    let logits_a = mtp_step(&cfg, &weights, &mut state_a, &hidden_a, 7).expect("mtp a");
    let logits_b = mtp_step(&cfg, &weights, &mut state_b, &hidden_b, 7).expect("mtp b");
    assert_eq!(logits_a.len(), cfg.vocab_size);
    assert!(logits_a.iter().all(|v| v.is_finite()));
    assert!(logits_b.iter().all(|v| v.is_finite()));
    assert_ne!(bits(&logits_a), bits(&logits_b));
}

#[test]
fn bad_inputs_are_errors() {
    let cfg = toy_config();
    let weights = generate_weights(&cfg, SEED);

    let mut state = OracleState::new(&cfg);
    let err = forward_step(&cfg, &weights, &mut state, cfg.vocab_size as u32).unwrap_err();
    assert!(err.contains("token"), "{err}");

    let mut bad = generate_weights(&cfg, SEED);
    bad.output.pop();
    let mut state = OracleState::new(&cfg);
    let err = forward_step(&cfg, &bad, &mut state, 3).unwrap_err();
    assert!(err.contains("output"), "{err}");

    let mut state = OracleState::new(&cfg);
    state.pos = cfg.dsa.topk;
    let err = forward_step(&cfg, &weights, &mut state, 3).unwrap_err();
    assert!(err.contains("dsa.topk"), "{err}");
}

#[test]
fn dsa_topk_position_limit() {
    let json = toy_config_json().replace("\"topk\": 2048", "\"topk\": 2");
    let cfg = NemochonkConfig::from_json(&json).expect("small topk toy config");
    assert_eq!(cfg.dsa.topk, 2);
    let weights = generate_weights(&cfg, SEED);
    let mut state = OracleState::new(&cfg);
    // Positions 0 and 1 are below topk=2: 1 is one below the limit.
    assert!(forward_step(&cfg, &weights, &mut state, 3).is_ok());
    assert!(forward_step(&cfg, &weights, &mut state, 3).is_ok());
    let err = forward_step(&cfg, &weights, &mut state, 3).unwrap_err();
    assert!(err.contains("dsa.topk"), "{err}");
}

#[test]
fn mtp_step_requires_mtp_block() {
    let mut v: serde_json::Value = serde_json::from_str(toy_config_json()).expect("toy json value");
    v.as_object_mut().unwrap().remove("mtp");
    let cfg = NemochonkConfig::from_json(&v.to_string()).expect("config without mtp");
    assert!(cfg.mtp.is_none());
    let weights = generate_weights(&cfg, SEED);
    let hidden: Vec<f32> = (0..cfg.dim).map(|i| (i as f32) * 0.003 - 0.2).collect();
    let mut state = MtpState::new(&cfg);
    let err = mtp_step(&cfg, &weights, &mut state, &hidden, 7).unwrap_err();
    assert!(err.contains("mtp"), "{err}");
}

#[test]
fn mtp_step_rounds_bf16() {
    let cfg = toy_config();
    let mut weights = generate_weights(&cfg, SEED);
    // The expected logit bits pin both BF16 roundings in `mtp_step`: of the
    // residual before the FFN norm, and of the MoE update before it is added to
    // the residual. The output matrices of the MTP MoE are scaled so that the
    // update has about the size of the residual. With the plain toy weights it
    // is ~100x smaller, and the rounding differences vanish in the BF16 rounding
    // of the final norm.
    let scale = 100.0f32;
    let mtp = weights.mtp.as_mut().unwrap();
    match mtp.layer.ffn.as_mut().unwrap() {
        Ffn::Moe(m) => {
            for v in &mut m.shared_w2 {
                *v *= scale;
            }
            for v in &mut m.latent_up {
                *v *= scale;
            }
        }
        _ => panic!("MTP ffn must be MoE"),
    }
    // Values that BF16 cannot hold: they exercise the MTP-step rounding.
    let hidden: Vec<f32> = (0..cfg.dim)
        .map(|i| (i as f32) * 0.003 - 0.2 + 1e-4)
        .collect();
    let mut state = MtpState::new(&cfg);
    let logits = mtp_step(&cfg, &weights, &mut state, &hidden, 7).expect("mtp");
    let expected = [
        1024891580, 1009209886, 1018473965, 3179705101, 1056430654, 3184931008, 1044084636,
        997203608, 3187082702, 1052027225, 1036892618, 1026987130, 3192148215, 1046784457,
        3150103298, 3201886059, 3198127541, 3187771327, 1053658358, 1040979600, 3184713892,
        3184676759, 3179739472, 1046592083, 3200296122, 1050694099, 3198353172, 3188399703,
        1026606661, 1041880762, 1033772577, 1000089048, 1048637768, 1043363911, 3194605131,
        1046868843, 3174578066, 1023620573, 1054451611, 3188444938, 1021896474, 3200646203,
        3178951294, 3179853973, 3198237108, 1050571943, 3181754728, 1027499672, 3182327706,
        1051890702, 1036633114, 1040733150, 3200391076, 3188739594, 3187258976, 1049557801,
        998221116, 1053599808, 3172174012, 3200618630, 1026561359, 3192622786, 1029825872,
        3188722909,
    ];
    assert_eq!(bits(&logits), expected, "MTP BF16 rounding changed");
}
