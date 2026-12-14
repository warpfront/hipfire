// SPDX-License-Identifier: Apache-2.0
// hipfire: see LICENSE and NOTICE in the project root.

use std::sync::Arc;

use hipfire_config::{resolve, ConfigLayer, ConfigSource, NamedLayer, ProcessConfig};
use rdna_compute::prefill_invariant::Qwen4VerifyReference;
use rdna_compute::tensor_ops::{
    indexed_attention_attention_batch, indexed_attention_select_batch_mirrored,
    IndexedAttentionAttentionBatch, IndexedAttentionSelectBatch, QsaKvFormat,
};
use rdna_compute::{DType, FeatureFlags, Gpu, GpuTensor};

const CAPACITY: usize = 2051;
const INDEX_WIDTH: usize = 5 * 128;
const HEADS: usize = 16;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 256;

fn fill(seed: &mut u64, len: usize) -> Vec<f32> {
    (0..len)
        .map(|_| {
            *seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((*seed >> 40) as f32) * (2.0 / (1u32 << 24) as f32) - 1.0
        })
        .collect()
}

fn download(gpu: &Gpu, tensor: &GpuTensor) -> Vec<u8> {
    let mut bytes = vec![0; tensor.numel()];
    gpu.hip.memcpy_dtoh(&mut bytes, &tensor.buf).unwrap();
    bytes
}

fn run_case(gpu: &mut Gpu, start: usize, rows: usize, ties: bool, parallel: bool) {
    let mut seed = 17;
    let end = start + rows;
    let blocks = end / 4;
    let mut data = |gpu: &mut Gpu, len| gpu.upload_f32(&fill(&mut seed, len), &[len]).unwrap();
    let pooled = data(gpu, blocks * 128);
    let query = if ties {
        gpu.zeros(&[rows * INDEX_WIDTH], DType::F32).unwrap()
    } else {
        data(gpu, rows * INDEX_WIDTH)
    };
    let serial_ids = gpu.zeros(&[rows * CAPACITY * 4], DType::Raw).unwrap();
    let fast_ids = gpu.zeros(&[rows * CAPACITY * 4], DType::Raw).unwrap();
    let mirror = gpu.zeros(&[CAPACITY * 4], DType::Raw).unwrap();
    let select = |selected| IndexedAttentionSelectBatch {
        query: &query,
        pooled: &pooled,
        pooled_bf16: None,
        pooled_bf16_valid_blocks: 0,
        selected,
        rows,
        query_row_stride: INDEX_WIDTH,
        block_count: blocks,
        index_heads: 4,
        index_dim: 128,
        budget_blocks: 512,
        compress: 4,
        position_start: start,
        capacity: CAPACITY,
        shape_blocks: blocks,
    };

    Arc::make_mut(&mut gpu.flags).gfx1030_qsa_prefill_select = false;
    Arc::make_mut(&mut gpu.flags).gfx1030_qsa_ar_select = false;
    let serial_mirrored = if rows == 1 {
        Arc::make_mut(&mut gpu.flags).gfx1030_qsa_ar_attend = true;
        gpu.with_qwen4_singleton_ar(|gpu| {
            indexed_attention_select_batch_mirrored(gpu, &select(&serial_ids), &mirror).unwrap()
        })
    } else {
        indexed_attention_select_batch_mirrored(gpu, &select(&serial_ids), &mirror).unwrap()
    };
    assert!(!serial_mirrored);
    assert_eq!(
        gpu.last_launched_kernel(),
        Some("indexed_attention_select_f32_batched_serial")
    );
    let mirrored = if rows == 1 {
        Arc::make_mut(&mut gpu.flags).gfx1030_qsa_ar_attend = false;
        Arc::make_mut(&mut gpu.flags).gfx1030_qsa_ar_select = true;
        gpu.with_qwen4_singleton_ar(|gpu| {
            indexed_attention_select_batch_mirrored(gpu, &select(&fast_ids), &mirror).unwrap()
        })
    } else {
        Arc::make_mut(&mut gpu.flags).gfx1030_qsa_prefill_select = true;
        indexed_attention_select_batch_mirrored(gpu, &select(&fast_ids), &mirror).unwrap()
    };
    assert_eq!(mirrored, parallel);
    assert_eq!(
        gpu.last_launched_kernel(),
        Some(if parallel {
            "indexed_attention_select_f32_batched"
        } else {
            "indexed_attention_select_f32_batched_serial"
        })
    );
    let want = download(gpu, &serial_ids);
    let got = download(gpu, &fast_ids);
    let first_mismatch = got
        .chunks_exact(4)
        .zip(want.chunks_exact(4))
        .position(|(g, w)| g != w);
    assert_eq!(
        first_mismatch, None,
        "selection differs: start={start}, rows={rows}, ties={ties}"
    );
    if parallel {
        assert_eq!(download(gpu, &mirror), want[(rows - 1) * CAPACITY * 4..]);
    }
    if rows == 1 {
        assert!(!indexed_attention_select_batch_mirrored(gpu, &select(&fast_ids), &mirror).unwrap());
        assert_eq!(
            gpu.last_launched_kernel(),
            Some("indexed_attention_select_f32_batched_serial")
        );
    }

    let q = data(gpu, rows * HEADS * HEAD_DIM * 2);
    let k = data(gpu, end * KV_HEADS * HEAD_DIM);
    let v = data(gpu, end * KV_HEADS * HEAD_DIM);
    let serial = gpu.zeros(&[rows * HEADS * HEAD_DIM], DType::F32).unwrap();
    let fast = gpu.zeros(&[rows * HEADS * HEAD_DIM], DType::F32).unwrap();
    let attend = |output| IndexedAttentionAttentionBatch {
        q_with_gate: &q,
        full_keys: &k,
        full_values: &v,
        selected: &serial_ids,
        output,
        rows,
        position_start: start,
        n_heads: HEADS,
        n_kv_heads: KV_HEADS,
        head_dim: HEAD_DIM,
        budget_blocks: 512,
        compress: 4,
        capacity: CAPACITY,
        full_capacity: end,
        format: QsaKvFormat::F32,
        shape_selected: CAPACITY,
    };

    Arc::make_mut(&mut gpu.flags).gfx1030_qsa_prefill_attend = false;
    Arc::make_mut(&mut gpu.flags).gfx1030_qsa_ar_attend = false;
    if rows == 1 {
        gpu.with_qwen4_singleton_ar(|gpu| indexed_attention_attention_batch(gpu, &attend(&serial)))
            .unwrap();
    } else {
        indexed_attention_attention_batch(gpu, &attend(&serial)).unwrap();
    }
    assert_eq!(
        gpu.last_launched_kernel(),
        Some("indexed_attention_attention_f32_batched_serial")
    );
    if rows == 1 {
        Arc::make_mut(&mut gpu.flags).gfx1030_qsa_ar_select = false;
        Arc::make_mut(&mut gpu.flags).gfx1030_qsa_ar_attend = true;
        gpu.with_qwen4_singleton_ar(|gpu| indexed_attention_attention_batch(gpu, &attend(&fast)))
            .unwrap();
    } else {
        Arc::make_mut(&mut gpu.flags).gfx1030_qsa_prefill_attend = true;
        indexed_attention_attention_batch(gpu, &attend(&fast)).unwrap();
    }
    assert_eq!(
        gpu.last_launched_kernel(),
        Some(if parallel {
            "indexed_attention_attention_f32_batched"
        } else {
            "indexed_attention_attention_f32_batched_serial"
        })
    );
    let want = gpu.download_f32(&serial).unwrap();
    let got = gpu.download_f32(&fast).unwrap();
    assert!(want.iter().all(|x| x.is_finite()));
    assert!(got.iter().all(|x| x.is_finite()));
    let first_mismatch = got
        .iter()
        .zip(&want)
        .position(|(g, w)| g.to_bits() != w.to_bits());
    if let Some(i) = first_mismatch {
        let max_abs = got
            .iter()
            .zip(&want)
            .map(|(g, w)| (g - w).abs())
            .fold(0.0, f32::max);
        panic!("attention differs: start={start}, rows={rows}, ties={ties}, i={i}, got={}, want={}, max_abs={max_abs}", got[i], want[i]);
    }
    if rows == 1 {
        indexed_attention_attention_batch(gpu, &attend(&fast)).unwrap();
        assert_eq!(
            gpu.last_launched_kernel(),
            Some("indexed_attention_attention_f32_batched_serial")
        );
    }
    eprintln!(
        "start={start}, rows={rows}, ties={ties}, parallel={parallel}: selector and F32 attention match"
    );
}

#[test]
fn gfx1030_ar_defaults_and_independent_opt_outs() {
    let flags = |arch: &str, disabled: Option<&str>| {
        let mut layer = ConfigLayer::default();
        if let Some(key) = disabled {
            layer.set_cli(key, "false").unwrap();
        }
        let resolved = resolve([NamedLayer {
            source: ConfigSource::LegacyEnv {
                name: "HIPFIRE_GFX1030_QSA_AR_*".into(),
            },
            layer,
        }])
        .unwrap();
        let process = ProcessConfig::from_resolved(&resolved).unwrap();
        let flags = FeatureFlags::from_process_config(arch, &process);
        (flags.gfx1030_qsa_ar_select, flags.gfx1030_qsa_ar_attend)
    };
    assert_eq!(flags("gfx1030", None), (true, true));
    assert_eq!(flags("gfx1031", None), (false, false));
    assert_eq!(flags("gfx1100", None), (false, false));
    assert_eq!(
        flags("gfx1030", Some("kernel.gfx1030_qsa_ar_select")),
        (false, true)
    );
    assert_eq!(
        flags("gfx1030", Some("kernel.gfx1030_qsa_ar_attend")),
        (true, false)
    );
}

#[test]
#[ignore = "requires a gfx1030 GPU; run without other QSA diagnostic overrides"]
fn portable_qsa_ar_matches_serial_bytes() {
    let mut gpu = Gpu::init().unwrap();
    assert_eq!(gpu.arch_caps.arch(), "gfx1030");
    run_case(&mut gpu, 126, 1, false, false);
    run_case(&mut gpu, 738, 1, false, true);
    run_case(&mut gpu, 1872, 1, false, true);
    run_case(&mut gpu, 2056, 1, true, true);
    let prior = gpu.set_qwen4_verify_reference(Some(Qwen4VerifyReference::Recorded));
    run_case(&mut gpu, 738, 1, false, false);
    gpu.set_qwen4_verify_reference(prior);
}

#[test]
#[ignore = "requires a gfx1030 GPU; run without other QSA diagnostic overrides"]
fn portable_qsa_prefill_matches_serial_bytes() {
    let mut gpu = Gpu::init().unwrap();
    assert_eq!(gpu.arch_caps.arch(), "gfx1030");
    run_case(&mut gpu, 0, 32, false, true);
    run_case(&mut gpu, 37, 39, false, true);
    run_case(&mut gpu, 2037, 33, false, true);
    run_case(&mut gpu, 2051, 32, true, true);
    run_case(&mut gpu, 4059, 37, false, true);
    let prior = gpu.set_qwen4_verify_reference(Some(Qwen4VerifyReference::Eager));
    run_case(&mut gpu, 0, 32, false, false);
    gpu.set_qwen4_verify_reference(prior);
}
