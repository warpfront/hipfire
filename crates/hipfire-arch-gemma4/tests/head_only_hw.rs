// SPDX-License-Identifier: Apache-2.0

use hipfire_arch_gemma4::{
    forward_batch, forward_batch_spec, Gemma4Config, Gemma4State, Gemma4Weights,
};
use hipfire_runtime::llama::{EmbeddingFormat, WeightTensor};
use rdna_compute::{DType, Gpu, GpuTensor};

const K: usize = 256;
const M: usize = 8;

fn upload_q8(gpu: &Gpu, matrix: &[f32]) -> GpuTensor {
    let mut raw = Vec::with_capacity(M * K / 32 * 34);
    for block in matrix.chunks_exact(32) {
        raw.extend_from_slice(&0x3c00u16.to_le_bytes());
        raw.extend(block.iter().map(|&v| v as i8 as u8));
    }
    let mut tensor = gpu.upload_raw(&raw, &[M, K]).unwrap();
    tensor.dtype = DType::Q8_0;
    tensor
}

#[test]
#[ignore = "requires HIP hardware"]
fn gemma4_head_only_matches_cpu() {
    let mut gpu = Gpu::init().unwrap();
    let mut cfg = Gemma4Config::from_metadata_json(r#"{"config":{"hidden_size":256,"num_hidden_layers":1,"vocab_size":8,"num_attention_heads":1,"intermediate_size":256,"layer_types":["sliding_attention"]}}"#).unwrap();
    cfg.n_layers = 0;
    cfg.layer_types.clear();
    cfg.final_logit_softcapping = 0.0;
    cfg.tie_word_embeddings = false;

    let mut embeddings = [0.0; M * K];
    let mut head = [0.0; M * K];
    for t in 0..M {
        embeddings[t * K + t] = 1.0;
        head[(M - 1 - t) * K + t] = 2.0;
    }
    let tokens = [3u32, 1, 6, 2, 0, 7];
    let peak = 2.0 * cfg.embed_scale / (cfg.embed_scale.powi(2) / K as f32 + cfg.norm_eps).sqrt();
    let check_logits = |label: &str, actual: &[f32], tokens: &[u32]| {
        assert_eq!(actual.len(), tokens.len() * M, "{label}");
        for (row, &token) in actual.chunks_exact(M).zip(tokens) {
            let pick = M - 1 - token as usize;
            for (i, &got) in row.iter().enumerate() {
                let expected = if i == pick { peak } else { 0.0 };
                assert!(
                    (got - expected).abs() <= 1e-5,
                    "{label}: token {token}, logit {i}: got {got}, expected {expected}"
                );
            }
        }
    };

    for format in [EmbeddingFormat::Q8_0, EmbeddingFormat::F32] {
        let weights = Gemma4Weights {
            embed_tokens: match format {
                EmbeddingFormat::Q8_0 => upload_q8(&gpu, &embeddings),
                _ => gpu.upload_f32(&embeddings, &[M, K]).unwrap(),
            },
            embd_format: format,
            lm_head: WeightTensor {
                buf: upload_q8(&gpu, &head),
                gpu_dtype: DType::Q8_0,
                m: M,
                k: K,
                row_stride: 0,
                awq_scale: None,
                lloyd_lut_e4m3: None,
                lloyd_lut_f16: None,
                lloyd_lut_c16: None,
            },
            final_norm: gpu.upload_f32(&[1.0; K], &[K]).unwrap(),
            per_layer_input: None,
            layers: vec![],
        };
        let mut state = Gemma4State::new_with_max_seq(&mut gpu, &cfg, 16).unwrap();
        let last = forward_batch(&cfg, &weights, &mut state, &mut gpu, &tokens, 0).unwrap();
        check_logits("plain last row", &last, &tokens[5..]);
        let mut picks = Vec::new();
        let mut logits = Vec::new();
        forward_batch_spec(
            &cfg,
            &weights,
            &mut state,
            &mut gpu,
            &tokens[..2],
            0,
            None,
            Some(&mut picks),
            Some(&mut logits),
        )
        .unwrap();
        assert_eq!(picks, [4, 6]);
        check_logits("batched logits", &logits, &tokens[..2]);
        hipfire_runtime::arch_model::ArchModel::free_gpu(
            Box::new(hipfire_arch_gemma4::Gemma4Bundle::new(
                cfg.clone(),
                weights,
                state,
                &gpu,
            )),
            &mut gpu,
        );
    }
}
