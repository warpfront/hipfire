// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 tibcsi0407
// hipfire — see LICENSE and NOTICE in the project root.

//! NemoChonk bundle load through the arch-agnostic loader contract.

use hipfire_runtime::loader_api::{LoadCtx, ModelSource};
use hipfire_runtime::weight_manifest::StateEntry;

use crate::arch::config_from_hfq;
use crate::config::NemochonkConfig;
use crate::engine::nemochonk_state_manifest;
use crate::state::{context_limit, NemochonkState};
use crate::weights::NemochonkWeights;

/// Loaded NemoChonk bundle.
pub struct NemochonkBundle {
    pub config: NemochonkConfig,
    pub weights: NemochonkWeights,
    pub state: NemochonkState,
    /// Set from the tokenizer's special tokens; 0 until a carrier sets it.
    pub eos_tok: u32,
    /// Set from the tokenizer's special tokens; empty until a carrier sets it.
    pub stop_tokens: Vec<u32>,
    /// Persistent state placements used by the one-owner engine mesh.
    pub(crate) mesh_state: Vec<StateEntry>,
}

/// Load an HFQ model into a GPU-resident bundle.
pub fn load_nemochonk_bundle(
    src: ModelSource,
    ctx: &mut LoadCtx,
) -> Result<NemochonkBundle, String> {
    if ctx.pp > 1 {
        return Err(match &src {
            ModelSource::Hfq(_) => "nemochonk: pipeline-parallel (pp>1) unsupported".into(),
            ModelSource::Dir(_) => "nemochonk: safetensors + pp>1 unsupported".into(),
        });
    }
    let ModelSource::Hfq(mut hfq) = src else {
        return Err("nemochonk: safetensors directories are unsupported; load an HFQ file".into());
    };
    let config = config_from_hfq(&hfq)?;
    let weights = NemochonkWeights::load(&mut hfq, &config, ctx.gpu)?;
    let has_index = weights.has_index();
    let limit = context_limit(&config, has_index);
    if ctx.max_seq > limit {
        let limit_name = if config.n_dsa() == 0 || has_index {
            "max_position_embeddings"
        } else {
            "dsa.topk"
        };
        eprintln!(
            "nemochonk: requested max_seq {} exceeds context limit {} ({limit_name}); capping context",
            ctx.max_seq, limit,
        );
    }
    let state = match NemochonkState::new(ctx.gpu, &config, ctx.max_seq, has_index) {
        Ok(state) => state,
        Err(err) => {
            weights.free_gpu(ctx.gpu);
            return Err(err);
        }
    };
    let mesh_state = nemochonk_state_manifest(&config);
    Ok(NemochonkBundle {
        config,
        weights,
        state,
        eos_tok: 0,
        stop_tokens: Vec::new(),
        mesh_state,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::NANO_PARAMS_JSON;
    use crate::state::{
        context_limit, scratch_plan, state_bytes as plan_state_bytes, state_bytes_at,
        PROMPT_CHUNK_ROWS,
    };
    use crate::weights::{config_entries, plan_load, LoadPlan, PlanEntry, TensorRole};
    use hipfire_runtime::hfq::{write_hfqm_package_mem, HfqFile, HfqMemTensor};
    use hipfire_runtime::kv_backend::KvBackend;
    use hipfire_runtime::loader_api::SpecLoadCfg;
    use rdna_compute::{DType, Gpu};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    const TOY_CONFIG_JSON: &str = r#"{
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
    }"#;

    fn nano_config() -> NemochonkConfig {
        NemochonkConfig::from_json(NANO_PARAMS_JSON).expect("Nano params parse")
    }

    fn expected_scratch_bytes(cfg: &NemochonkConfig) -> u64 {
        let plan = scratch_plan(cfg).expect("scratch plan");
        let elems: u64 = plan.iter().map(|&(_, len)| len as u64).sum();
        elems * 4 + (PROMPT_CHUNK_ROWS as u64) * 4
    }

    fn toy_config() -> NemochonkConfig {
        NemochonkConfig::from_json(TOY_CONFIG_JSON).expect("toy config parse")
    }

    fn temp_hfq(tag: &str) -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let next = NEXT.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "hipfire_nemochonk_{tag}_{}_{}_{next}.hfq",
            std::process::id(),
            nanos
        ))
    }

    fn indexer_items(plan: &LoadPlan) -> usize {
        plan.items
            .iter()
            .filter(|item| match item {
                crate::weights::PlanItem::Tensor(t) => matches!(
                    t.role,
                    TensorRole::IndexerWk
                        | TensorRole::IndexerWqB
                        | TensorRole::IndexerWeightsProj
                        | TensorRole::IndexerKNormWeight
                        | TensorRole::IndexerKNormBias
                        | TensorRole::IndexerQNormWeight
                        | TensorRole::IndexerQNormBias
                ),
                crate::weights::PlanItem::ExpertBlob(_) => false,
            })
            .count()
    }

    #[test]
    fn plan_trunk_counts() {
        let cfg = nano_config();
        let entries = config_entries(&cfg);
        let plan = plan_load(&cfg, &entries).expect("Nano plan");

        assert_eq!(plan.loaded_tensors, 29_728);
        assert_eq!(plan.counts.hfp4g32, 28_672);
        assert_eq!(plan.counts.q8f16, 313);
        assert_eq!(plan.counts.bf16, 715);
        assert_eq!(plan.counts.f32, 28);
        assert_eq!(plan.device_bytes, 55_164_346_814);
        assert_eq!(plan.host_blobs, 56);
        assert_eq!(plan.host_pad_bytes, 58_720_256);
        assert_eq!(plan.pointer_entries, 28_672);
        assert_eq!(indexer_items(&plan), 56);
    }

    #[test]
    fn plan_loads_indexer_and_skips_mtp() {
        let cfg = nano_config();
        let entries = config_entries(&cfg);
        let plan = plan_load(&cfg, &entries).expect("Nano plan");
        assert_eq!(plan.skipped_mtp, 1_049);
        assert_eq!(indexer_items(&plan), 56);
    }

    #[test]
    fn plan_refuses_partial_indexer() {
        let cfg = nano_config();
        let base = config_entries(&cfg);
        let missing_name = base
            .iter()
            .find(|e| e.name == "layers.5.attention.indexer.k_norm.bias")
            .expect("indexer norm tensor")
            .name
            .clone();
        let mut missing = base.clone();
        missing.retain(|e| e.name != missing_name);
        let err = plan_load(&cfg, &missing).expect_err("partial indexer");
        assert!(
            err.contains(&missing_name),
            "partial-indexer error must name the first missing tensor: {err}"
        );

        let mut wrong_shape = base.clone();
        let e = wrong_shape
            .iter_mut()
            .find(|e| e.name == "layers.5.attention.indexer.wq_b.weight")
            .expect("indexer wq_b");
        e.shape[1] += 1;
        let err = plan_load(&cfg, &wrong_shape).expect_err("wrong indexer shape");
        assert!(
            err.contains("layers.5.attention.indexer.wq_b.weight"),
            "indexer shape error must name tensor: {err}"
        );

        let mut wrong_type = base;
        let e = wrong_type
            .iter_mut()
            .find(|e| e.name == "layers.5.attention.indexer.wk.weight")
            .expect("indexer wk");
        e.quant_type = 3;
        let err = plan_load(&cfg, &wrong_type).expect_err("wrong indexer type");
        assert!(
            err.contains("layers.5.attention.indexer.wk.weight"),
            "indexer type error must name tensor: {err}"
        );
    }

    #[test]
    fn plan_without_indexer_matches_before() {
        let cfg = nano_config();
        let mut entries = config_entries(&cfg);
        entries
            .retain(|e| !(e.name.starts_with("layers.") && e.name.contains(".attention.indexer.")));
        let plan = plan_load(&cfg, &entries).expect("Nano plan without indexer");
        assert_eq!(plan.loaded_tensors, 29_672);
        assert_eq!(plan.counts.bf16, 659);
        assert_eq!(plan.device_bytes, 55_132_590_526);
        assert_eq!(plan.host_blobs, 56);
        assert_eq!(plan.pointer_entries, 28_672);
        assert_eq!(plan.skipped_mtp, 1_049);
        assert_eq!(indexer_items(&plan), 0);
    }

    #[test]
    fn plan_refuses() {
        let cfg = nano_config();
        let base = config_entries(&cfg);

        let mut missing = base.clone();
        missing.retain(|e| e.name != "tok_embeddings.weight");
        let err = plan_load(&cfg, &missing).expect_err("missing tensor");
        assert!(
            err.contains("tok_embeddings.weight"),
            "missing error must name tensor: {err}"
        );

        let mut wrong_shape = base.clone();
        let e = wrong_shape
            .iter_mut()
            .find(|e| e.name == "norm.weight")
            .expect("norm tensor");
        e.shape = vec![cfg.dim + 1];
        let err = plan_load(&cfg, &wrong_shape).expect_err("wrong shape");
        assert!(
            err.contains("norm.weight"),
            "shape error must name tensor: {err}"
        );

        let mut wrong_type = base.clone();
        let e = wrong_type
            .iter_mut()
            .find(|e| e.name == "output.weight")
            .expect("output tensor");
        e.quant_type = 17;
        let err = plan_load(&cfg, &wrong_type).expect_err("wrong type");
        assert!(
            err.contains("output.weight"),
            "type error must name tensor: {err}"
        );

        let mut unknown = base.clone();
        unknown.push(PlanEntry {
            name: "layers.0.attention.nope.weight".into(),
            quant_type: 16,
            shape: vec![1],
            byte_size: 2,
        });
        let err = plan_load(&cfg, &unknown).expect_err("unknown name");
        assert!(
            err.contains("layers.0.attention.nope.weight"),
            "unknown-name error must name tensor: {err}"
        );

        let mut wrong_length = base.clone();
        let e = wrong_length
            .iter_mut()
            .find(|e| e.name == "output.weight")
            .expect("output tensor");
        e.byte_size -= 34;
        let err = plan_load(&cfg, &wrong_length).expect_err("wrong length");
        assert!(
            err.contains("output.weight"),
            "length error must name tensor: {err}"
        );

        let mut twice = base.clone();
        let again = twice[0].clone();
        twice.push(again);
        let err = plan_load(&cfg, &twice).expect_err("duplicate name");
        assert!(err.contains("duplicate"), "duplicate error: {err}");

        let mut bad_expert = base;
        let target = bad_expert
            .iter()
            .find(|e| e.name.ends_with(".experts.7.w1.weight"))
            .expect("expert tensor present")
            .name
            .clone();
        let e = bad_expert
            .iter_mut()
            .find(|e| e.name == target)
            .expect("target expert");
        e.byte_size += 8;
        let err = plan_load(&cfg, &bad_expert).expect_err("expert length");
        assert!(
            err.contains(&target),
            "expert error must name tensor: {err}"
        );
    }

    #[test]
    fn state_bytes() {
        let cfg = nano_config();
        let scratch = expected_scratch_bytes(&cfg);
        let at = plan_state_bytes(&cfg, 2048, false).expect("state plan");
        assert_eq!(at.max_ctx, 2048);
        assert_eq!(at.attention_bytes, 33_554_432);
        assert_eq!(at.index_key_bytes, 0);
        assert_eq!(at.gdp_state_bytes, 25_165_824);
        assert_eq!(at.ring_bytes, 6_488_064);
        assert_eq!(at.scratch_bytes, scratch);
        assert_eq!(at.index_scratch_bytes, 0);
        assert_eq!(
            at.total_bytes,
            33_554_432 + 25_165_824 + 6_488_064 + scratch
        );

        let small = plan_state_bytes(&cfg, 512, false).expect("small state plan");
        assert_eq!(small.max_ctx, 512);
        assert_eq!(small.attention_bytes, 33_554_432 / 4);
        assert_eq!(small.index_key_bytes, 0);
        assert_eq!(small.gdp_state_bytes, 25_165_824);
        assert_eq!(small.ring_bytes, 6_488_064);
        assert_eq!(small.scratch_bytes, at.scratch_bytes);
        assert_eq!(small.index_scratch_bytes, 0);

        let over = plan_state_bytes(&cfg, 4096, false).expect("over-limit state plan");
        assert_eq!(over.max_ctx, 2048);
        assert_eq!(over.attention_bytes, 33_554_432);
        assert_eq!(over, at);

        let err = plan_state_bytes(&cfg, 0, false).expect_err("zero context");
        assert!(err.contains("max_seq"), "zero-context error: {err}");
    }

    #[test]
    fn long_context_state_bytes() {
        let cfg = nano_config();
        let scratch = expected_scratch_bytes(&cfg);
        let rows = PROMPT_CHUNK_ROWS as u64;
        assert_eq!(context_limit(&cfg, false), 2048);
        assert_eq!(context_limit(&cfg, true), 1_048_576);
        for positions in [32_768usize, 131_072usize] {
            let at = state_bytes_at(&cfg, positions).expect("long state plan");
            assert_eq!(at.max_ctx, positions);
            let attention = 8u64 * 2 * positions as u64 * 256 * 4;
            let index_keys = 8u64 * positions as u64 * 128 * 4;
            let index_scratch = {
                let elems = rows * 3072
                    + rows * 4 * 128
                    + rows * 128
                    + rows * 4
                    + 8 * positions as u64
                    + 8 * 2048
                    + 2 * 2048 * 256;
                elems * 4 + 4
            };
            assert_eq!(at.attention_bytes, attention);
            assert_eq!(at.index_key_bytes, index_keys);
            assert_eq!(at.gdp_state_bytes, 25_165_824);
            assert_eq!(at.ring_bytes, 6_488_064);
            assert_eq!(at.scratch_bytes, scratch);
            assert_eq!(at.index_scratch_bytes, index_scratch);
            assert_eq!(
                at.total_bytes,
                attention
                    + index_keys
                    + at.gdp_state_bytes
                    + at.ring_bytes
                    + at.scratch_bytes
                    + index_scratch
            );
        }

        let overflow = state_bytes_at(&cfg, usize::MAX).expect_err("huge positions must error");
        assert!(overflow.contains("overflow"), "overflow error: {overflow}");

        let capped = plan_state_bytes(&cfg, 131_072, false).expect("capped public sizing");
        assert_eq!(capped.max_ctx, 2048);
        assert_eq!(capped.index_key_bytes, 0);
        assert_eq!(capped.index_scratch_bytes, 0);
        assert_eq!(
            capped.total_bytes,
            33_554_432 + 25_165_824 + 6_488_064 + scratch
        );

        let indexed = plan_state_bytes(&cfg, 131_072, true).expect("indexed public sizing");
        assert_eq!(indexed.max_ctx, 131_072);
        assert_eq!(indexed.attention_bytes, 8u64 * 2 * 131_072 * 256 * 4);
        assert_eq!(indexed.index_key_bytes, 8u64 * 131_072 * 128 * 4);
        assert_eq!(indexed.index_scratch_bytes, {
            let elems = rows * 3072
                + rows * 4 * 128
                + rows * 128
                + rows * 4
                + 8 * 131_072
                + 8 * 2048
                + 2 * 2048 * 256;
            elems * 4 + 4
        });
    }

    #[test]
    fn config_and_plan_from_a_small_file() {
        let path = temp_hfq("valid");
        let cfg = toy_config();
        let entries = config_entries(&cfg);
        let tensors: Vec<HfqMemTensor> = entries
            .iter()
            .map(|e| HfqMemTensor {
                name: e.name.clone(),
                quant_type: e.quant_type,
                shape: e.shape.iter().map(|&d| d as u32).collect(),
                group_size: 0,
                data: Vec::new(),
            })
            .collect();
        let metadata = serde_json::json!({
            "architecture": "nemochonk",
            "config": serde_json::from_str::<serde_json::Value>(TOY_CONFIG_JSON)
                .expect("toy config JSON value"),
        })
        .to_string();
        write_hfqm_package_mem(&path, 27, &metadata, &tensors).expect("write toy HFQ");

        let hfq = HfqFile::open(&path).expect("open toy HFQ");
        let parsed = crate::config_from_hfq(&hfq).expect("parse HFQ config");
        assert_eq!(parsed.dim, 32);
        assert_eq!(parsed.blocks.len(), 4);
        let file_entries: Vec<PlanEntry> = hfq
            .tensors()
            .iter()
            .map(|t| PlanEntry {
                name: t.name.clone(),
                quant_type: t.quant_type,
                shape: t.shape.iter().map(|&d| d as usize).collect(),
                byte_size: t.data_size as u64,
            })
            .collect();
        let plan = plan_load(&parsed, &file_entries).expect("plan toy HFQ");
        std::fs::remove_file(&path).expect("remove toy HFQ");
        assert_eq!(plan.loaded_tensors, 134);
        assert_eq!(plan.skipped_mtp, 41);
        assert_eq!(indexer_items(&plan), 7);
        assert_eq!(plan.host_blobs, 4);
        assert_eq!(plan.pointer_entries, 32);

        let wrong_id_path = temp_hfq("wrong_id");
        write_hfqm_package_mem(&wrong_id_path, 5, &metadata, &[]).expect("write wrong-id HFQ");
        let wrong_id = HfqFile::open(&wrong_id_path).expect("open wrong-id HFQ");
        let err = crate::config_from_hfq(&wrong_id).expect_err("wrong arch id refused");
        std::fs::remove_file(&wrong_id_path).expect("remove wrong-id HFQ");
        assert!(
            err.contains("arch_id") && err.contains('5'),
            "wrong-id error must name id: {err}"
        );

        let wrong_arch_path = temp_hfq("wrong_arch");
        let bad_metadata = serde_json::json!({
            "architecture": "other",
            "config": serde_json::from_str::<serde_json::Value>(TOY_CONFIG_JSON)
                .expect("toy config JSON value"),
        })
        .to_string();
        write_hfqm_package_mem(&wrong_arch_path, 27, &bad_metadata, &[])
            .expect("write wrong-arch HFQ");
        let wrong_arch = HfqFile::open(&wrong_arch_path).expect("open wrong-arch HFQ");
        let err = crate::config_from_hfq(&wrong_arch).expect_err("wrong architecture refused");
        std::fs::remove_file(&wrong_arch_path).expect("remove wrong-arch HFQ");
        assert!(
            err.contains("architecture") && err.contains("other"),
            "wrong-architecture error must name value: {err}"
        );
    }

    #[test]
    #[ignore = "requires a gfx1151 GPU"]
    fn layout_roundtrip_gpu() {
        let mut gpu = Gpu::init_with_device(0).expect("open gfx1151 GPU 0");
        let input: Vec<f32> = (0..16).map(|i| i as f32 * 0.25 - 1.5).collect();
        let tensor = gpu
            .upload_f32(&input, &[4, 4])
            .expect("upload 4x4 F32 tensor");
        let got = gpu.download_f32(&tensor).expect("download 4x4 F32 tensor");
        let max_abs_err = input
            .iter()
            .zip(&got)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let _ = gpu.free_tensor(tensor);
        assert_eq!(max_abs_err, 0.0);
    }

    #[test]
    #[ignore = "requires a gfx1151 GPU and the 53.125 GiB Nano HFQ"]
    fn load_nano_bundle_gpu() {
        let path = std::env::var("HIPFIRE_NEMOCHONK_HFQ")
            .expect("set HIPFIRE_NEMOCHONK_HFQ to the Nano HFQ path");
        let mut gpu = Gpu::init_with_device(0).expect("open gfx1151 GPU 0");
        let mut ctx = LoadCtx {
            path: &path,
            max_seq: 2048,
            sequence: None,
            deepseek4_compute_placement: Default::default(),
            deepseek4_experts_per_token: None,
            draft_path: None,
            kv_mode_override: None,
            kv_k_override: None,
            kv_v_override: None,
            kv_backend: KvBackend::Legacy,
            kv_adaptive_override: None,
            state_quant_override: None,
            qwen_default_q8: false,
            vision_path: None,
            mtp_path: None,
            vision_mode: "auto".to_string(),
            pp: 1,
            pp_layer_counts: None,
            admitted_mesh: None,
            band_placement: None,
            spec: SpecLoadCfg::default(),
            gpu: &mut gpu,
            gemma4_drafter_path: None,
            gemma4_draft_len: 3,
            xdna: None,
            batch_request: Default::default(),
            ep_ar_wire: Default::default(),
        };
        let src = ModelSource::from_path(&path).expect("open Nano HFQ");
        let bundle = load_nemochonk_bundle(src, &mut ctx).expect("load Nano bundle");
        assert_eq!(bundle.config.dim, 3072);
        assert_eq!(bundle.config.n_layers, 72);
        assert_eq!(bundle.config.vocab_size, 262_144);
        assert_eq!(bundle.state.max_ctx, 2048);
        assert_eq!(bundle.config.dsa.topk, 2048);
        assert_eq!(bundle.weights.host_blobs.len(), 56);
        let mut pointer_tables = 0usize;
        for block in &bundle.weights.blocks {
            if let Some(crate::weights::FfnWeights::Moe(moe)) = &block.ffn {
                for ptrs in [&moe.experts.w1_ptrs, &moe.experts.w2_ptrs] {
                    assert_eq!(ptrs.shape, vec![1024]);
                    assert_eq!(ptrs.dtype, DType::F32);
                    assert_eq!(ptrs.buf.size(), 512 * 8);
                    pointer_tables += 1;
                }
            }
        }
        assert_eq!(pointer_tables, 56);
        let at =
            plan_state_bytes(&bundle.config, 2048, bundle.weights.has_index()).expect("state plan");
        let resident = 55_164_346_814u64
            + at.total_bytes
            + 56 * 512 * 8
            + 56 * crate::weights::HOST_TAIL_PAD_BYTES;
        // Scratch written out term by term: the per-row buffers, the MoE
        // grouping buffers, one logits row, then the token ids.
        let rows = PROMPT_CHUNK_ROWS as u64;
        let routes = rows * 10;
        let grouped = (routes + routes.min(512) * 15 + 15) / 16 * 16;
        let scratch_elems = rows * 118_901 + 512 + 513 + grouped + grouped / 16 + routes + 262_144;
        let scratch = scratch_elems * 4 + rows * 4;
        // Weights, attention, GDP state, rings, scratch, pointer tables, pads.
        assert_eq!(
            resident,
            55_164_346_814 + 33_554_432 + 25_165_824 + 6_488_064 + scratch + 229_376 + 58_720_256
        );
        bundle.weights.free_gpu(ctx.gpu);
        bundle.state.free_gpu(ctx.gpu);
    }
}
