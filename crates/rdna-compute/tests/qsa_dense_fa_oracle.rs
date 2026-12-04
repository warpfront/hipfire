// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! GPU oracle of the dense native-fp8 FA2 route for a QSA layer whose selection
//! is the whole causal prefix (`rdna_compute::qsa_dense_fa`) against the
//! incumbent gathered route, on a synthetic H16 / KV2 / D256 fp8 layer.
//!
//! The reference is the production path end to end: the real selector
//! (`indexed_attention_select_batch`, budget 512 blocks, capacity 2051) over
//! random pooled keys, whose per-row selections are first checked to be exactly
//! the visible tokens `[0, visible)` (the equivalence the route rests on), then
//! `indexed_attention_attention_batch` over those selections. The dense route
//! must match within the tolerance of quantising Q to E4M3: the maximum
//! absolute error, the maximum error relative to the largest reference
//! magnitude and the RMS error relative to the reference RMS are printed for
//! every case.
//!
//!   cargo test -p rdna-compute --release --test qsa_dense_fa_oracle -- --ignored --nocapture

use rdna_compute::qsa_dense_fa::{indexed_attention_dense_fa, qsa_dense_fa_applies};
use rdna_compute::tensor_ops::{
    indexed_attention_attention_batch, indexed_attention_cache_append_batch,
    indexed_attention_select_batch, reserve_qsa_gathered_wmma_scratch,
    IndexedAttentionAttentionBatch, IndexedAttentionCacheAppendBatch, IndexedAttentionSelectBatch,
    QsaKvFormat,
};
use rdna_compute::{DType, Gpu, GpuTensor};

const HEADS: usize = 16;
const KV_HEADS: usize = 2;
const HD: usize = 256;
const BUDGET_BLOCKS: usize = 512;
const COMPRESS: usize = 4;
const CAPACITY: usize = BUDGET_BLOCKS * COMPRESS + COMPRESS - 1;
const INDEX_HEADS: usize = 4;
const INDEX_DIM: usize = 128;
const INDEX_WIDTH: usize = (INDEX_HEADS + 1) * INDEX_DIM;

/// Largest error against the reference magnitude and RMS error against the
/// reference RMS accepted. Q is E4M3 (3 mantissa bits, per-head scale): each
/// score carries about 2^-5 relative noise that the softmax averages.
const MAX_ABS_OVER_MAX_REF: f32 = 0.08;
const RMS_OVER_REF_RMS: f32 = 0.05;
const WORST_ROW_RMS_REL: f32 = 0.09;

fn fill(seed: &mut u64, n: usize, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            *seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((*seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

fn raw(gpu: &mut Gpu, bytes: usize) -> GpuTensor {
    gpu.zeros(&[bytes], DType::Raw).expect("raw alloc")
}

fn run_case(gpu: &mut Gpu, position_start: usize, rows: usize, seed: u64) {
    let end = position_start + rows;
    assert!(end <= CAPACITY);
    let mut s = seed;
    let kv_width = KV_HEADS * HD;
    let row_bytes = KV_HEADS * (HD + 2);
    // K / V rows for the whole context [0, end), appended through QSA's own fp8 writer.
    let k = gpu
        .upload_f32(&fill(&mut s, end * kv_width, 2.0), &[end * kv_width])
        .unwrap();
    let v = gpu
        .upload_f32(&fill(&mut s, end * kv_width, 1.0), &[end * kv_width])
        .unwrap();
    let full_keys = raw(gpu, (end + 8) * row_bytes);
    let full_values = raw(gpu, (end + 8) * row_bytes);
    indexed_attention_cache_append_batch(
        gpu,
        &IndexedAttentionCacheAppendBatch {
            key: &k,
            value: &v,
            full_keys: &full_keys,
            full_values: &full_values,
            rows: end,
            position_start: 0,
            kv_heads: KV_HEADS,
            head_dim: HD,
            format: QsaKvFormat::Fp8,
        },
    )
    .expect("cache append");
    // [q (head_dim) | gate (head_dim)] per head, as the QSA prologue leaves it.
    let q_width = HEADS * 2 * HD;
    let mut q_host = fill(&mut s, rows * q_width, 2.0);
    for (i, x) in q_host.iter_mut().enumerate() {
        if (i / HD) % 2 == 1 {
            *x *= 1.5; // gate logits in [-3, 3)
        }
    }
    let q_with_gate = gpu.upload_f32(&q_host, &[rows * q_width]).unwrap();
    // The real selector over random pooled keys.
    let blocks = end / COMPRESS;
    let pooled = gpu
        .upload_f32(
            &fill(&mut s, blocks.max(1) * INDEX_DIM, 1.0),
            &[blocks.max(1) * INDEX_DIM],
        )
        .unwrap();
    let index_rows = gpu
        .upload_f32(
            &fill(&mut s, rows * INDEX_WIDTH, 1.0),
            &[rows * INDEX_WIDTH],
        )
        .unwrap();
    let selected = raw(gpu, rows * CAPACITY * 4);
    indexed_attention_select_batch(
        gpu,
        &IndexedAttentionSelectBatch {
            query: &index_rows,
            pooled: &pooled,
            pooled_bf16: None,
            pooled_bf16_valid_blocks: 0,
            selected: &selected,
            rows,
            query_row_stride: INDEX_WIDTH,
            block_count: blocks,
            index_heads: INDEX_HEADS,
            index_dim: INDEX_DIM,
            budget_blocks: BUDGET_BLOCKS,
            compress: COMPRESS,
            position_start,
            capacity: CAPACITY,
            shape_blocks: blocks.max(1),
        },
    )
    .expect("select");
    // Equivalence: every row selected exactly the visible tokens.
    let mut host = vec![0u8; rows * CAPACITY * 4];
    gpu.hip.memcpy_dtoh(&mut host, &selected.buf).expect("dtoh");
    let ids: Vec<i32> = host
        .chunks_exact(4)
        .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    for row in 0..rows {
        let visible = position_start + row + 1;
        let mut got: Vec<i32> = ids[row * CAPACITY..row * CAPACITY + visible].to_vec();
        got.sort_unstable();
        assert!(
            got.iter().copied().eq(0..visible as i32),
            "row {row}: the selector did not keep exactly the {visible} visible tokens"
        );
    }
    // Reference: the gathered route over those selections.
    reserve_qsa_gathered_wmma_scratch(gpu, QsaKvFormat::Fp8, KV_HEADS, end + 8).unwrap();
    let reference = gpu.zeros(&[rows * HEADS * HD], DType::F32).unwrap();
    let dense_out = gpu.zeros(&[rows * HEADS * HD], DType::F32).unwrap();
    let scratch = raw(gpu, rows * CAPACITY * 4);
    let batch = |output, selected| IndexedAttentionAttentionBatch {
        q_with_gate: &q_with_gate,
        full_keys: &full_keys,
        full_values: &full_values,
        selected,
        output,
        rows,
        position_start,
        n_heads: HEADS,
        n_kv_heads: KV_HEADS,
        head_dim: HD,
        budget_blocks: BUDGET_BLOCKS,
        compress: COMPRESS,
        capacity: CAPACITY,
        full_capacity: end + 8,
        format: QsaKvFormat::Fp8,
        shape_selected: CAPACITY,
    };
    indexed_attention_attention_batch(gpu, &batch(&reference, &selected)).expect("gathered");
    let dense = batch(&dense_out, &scratch);
    assert!(
        qsa_dense_fa_applies(gpu, &dense),
        "dense route not admitted (needs gfx1201 and >= 512 rows)"
    );
    indexed_attention_dense_fa(gpu, &dense).expect("dense");
    let want = gpu.download_f32(&reference).unwrap();
    let got = gpu.download_f32(&dense_out).unwrap();
    let (mut max_abs, mut max_rel_row, mut sq_err, mut sq_ref, mut max_ref) =
        (0f32, 0f32, 0f64, 0f64, 0f32);
    for (w, g) in want.iter().zip(&got) {
        assert!(g.is_finite(), "non-finite dense output");
        let d = (w - g).abs();
        max_abs = max_abs.max(d);
        max_ref = max_ref.max(w.abs());
        sq_err += (d as f64).powi(2);
        sq_ref += (*w as f64).powi(2);
    }
    for row in 0..rows {
        let span = row * HEADS * HD..(row + 1) * HEADS * HD;
        let (e, r) = want[span.clone()]
            .iter()
            .zip(&got[span])
            .fold((0f64, 0f64), |(e, r), (w, g)| {
                (e + ((w - g) as f64).powi(2), r + (*w as f64).powi(2))
            });
        max_rel_row = max_rel_row.max((e / r.max(1e-30)).sqrt() as f32);
    }
    let rms_rel = (sq_err / sq_ref.max(1e-30)).sqrt() as f32;
    eprintln!(
        "pos {position_start:5} rows {rows:5}: max_abs {max_abs:.5e} (max|ref| {max_ref:.4}, ratio {:.4}) \
         rms_rel {rms_rel:.5} worst-row rms_rel {max_rel_row:.5}",
        max_abs / max_ref
    );
    assert!(max_abs <= MAX_ABS_OVER_MAX_REF * max_ref, "max abs error");
    assert!(rms_rel <= RMS_OVER_REF_RMS, "rms relative error");
    assert!(
        max_rel_row <= WORST_ROW_RMS_REL,
        "worst-row rms relative error"
    );
}

#[test]
#[ignore = "needs a gfx1201 GPU"]
fn dense_fp8_fa_matches_the_gathered_route_over_the_real_selection() {
    let mut gpu = Gpu::init().expect("gpu init");
    if !gpu.arch_caps.is_gfx1201() {
        eprintln!("skip: {} is not gfx1201", gpu.arch);
        return;
    }
    // Whole prompt, a mid-prompt chunk with a cached prefix, a ragged row count,
    // and the last context the selector still keeps whole (2051 visible tokens).
    run_case(&mut gpu, 0, 2048, 1);
    run_case(&mut gpu, 1024, 1024, 2);
    run_case(&mut gpu, 37, 1000, 3);
    run_case(&mut gpu, 1539, 512, 4);
}
