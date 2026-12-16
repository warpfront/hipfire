// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

use crate::{
    forward::{self, PrefillBatchScratch},
    DeepseekV4, DeepseekV4Config, DeepseekV4State,
};
use hipfire_runtime::{arch::Architecture, hfq::HfqFile};
use rdna_compute::{Gpu, GpuTensor};
use std::path::Path;

// Include both rings and the live cache prefix, not uncommitted VMM pages.
fn snapshot(gpu: &Gpu, cfg: &DeepseekV4Config, state: &DeepseekV4State) -> Vec<u8> {
    let mut bytes = Vec::new();
    let mut append = |tensor: &Option<GpuTensor>, rows: Option<usize>| {
        let t = tensor.as_ref().unwrap();
        let len = rows.map_or_else(|| t.byte_size(), |n| n * (t.byte_size() / t.shape[0]));
        if len != 0 {
            let start = bytes.len();
            bytes.resize(start + len, 0);
            gpu.hip
                .memcpy_dtoh_at(&mut bytes[start..], &t.buf, 0)
                .unwrap();
        }
    };
    for layer in 0..cfg.num_hidden_layers {
        let swa = &state._attention[layer];
        append(&swa.swa_k, None);
        append(&swa.swa_v, None);
        let ratio = cfg.compress_ratios[layer] as usize;
        if ratio == 0 {
            continue;
        }
        let live = Some(state.n_tokens as usize / ratio);
        let idx = &state._indexer[layer];
        append(&idx.main_kv_state, None);
        append(&idx.main_score_state, None);
        append(&idx.main_kv_cache, live);
        if ratio == 4 {
            append(&idx.indexer_kv_state, None);
            append(&idx.indexer_score_state, None);
            append(&idx.indexer_kv_cache, live);
        }
    }
    bytes
}

// Copy just the recurrent state. All arms start with the same prefix bytes.
fn fork(
    gpu: &mut Gpu,
    cfg: &DeepseekV4Config,
    weights: &crate::DeepseekV4Weights,
    src: &DeepseekV4State,
) -> DeepseekV4State {
    let mut dst = DeepseekV4State::new(cfg).unwrap();
    dst.n_tokens = src.n_tokens;
    forward::ensure_compressor_capacity(cfg, &mut dst, gpu, src.n_tokens as usize + 1).unwrap();
    for l in 0..cfg.num_hidden_layers {
        crate::rows_program::ensure_rows_layer(cfg, weights, &mut dst, gpu, l).unwrap();
        let copy = |a: &Option<GpuTensor>, b: &Option<GpuTensor>| {
            if let Some(a) = a {
                let b = b.as_ref().unwrap();
                assert_eq!(a.buf.size(), b.buf.size());
                gpu.memcpy_dtod_auto(&b.buf, &a.buf, a.buf.size()).unwrap();
            }
        };
        let (a, b) = (&src._attention[l], &dst._attention[l]);
        copy(&a.swa_k, &b.swa_k);
        copy(&a.swa_v, &b.swa_v);
        let (a, b) = (&src._indexer[l], &dst._indexer[l]);
        copy(&a.main_kv_state, &b.main_kv_state);
        copy(&a.main_score_state, &b.main_score_state);
        copy(&a.main_kv_cache, &b.main_kv_cache);
        copy(&a.indexer_kv_state, &b.indexer_kv_state);
        copy(&a.indexer_score_state, &b.indexer_score_state);
        copy(&a.indexer_kv_cache, &b.indexer_kv_cache);
    }
    dst
}

// Keep F32 bit patterns, including the mapped cache tail, to detect stray writes.
fn write_targets(gpu: &Gpu, cfg: &DeepseekV4Config, s: &DeepseekV4State) -> Vec<Vec<u32>> {
    let mut out = Vec::new();
    let mut read = |t: &Option<GpuTensor>| {
        let t = t.as_ref().unwrap();
        assert_eq!(t.dtype, rdna_compute::DType::F32);
        let count = t.numel().min(t.buf.size() / 4);
        out.push(
            gpu.download_f32(&t.sub_offset(0, count))
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect(),
        );
    };
    for l in 0..cfg.num_hidden_layers {
        read(&s._attention[l].swa_k);
        read(&s._attention[l].swa_v);
        let idx = &s._indexer[l];
        if cfg.compress_ratios[l] != 0 {
            read(&idx.main_kv_cache);
        }
        if cfg.compress_ratios[l] == 4 {
            read(&idx.indexer_kv_cache);
        }
    }
    out
}

fn check_writes(gpu: &Gpu, cfg: &DeepseekV4Config, s: &DeepseekV4State, before: Vec<Vec<u32>>) {
    let n = s.n_tokens as usize;
    let after = write_targets(gpu, cfg, s);
    let mut pairs = before.iter().zip(&after);
    for l in 0..cfg.num_hidden_layers {
        for _ in 0..2 {
            let (a, b) = pairs.next().unwrap();
            let mut changed = false;
            for (j, (x, y)) in a.iter().zip(b).enumerate() {
                if x != y {
                    assert_eq!(
                        j % cfg.sliding_window,
                        (n - 1) % cfg.sliding_window,
                        "SWA l{l}"
                    );
                    changed = true;
                }
            }
            assert!(changed, "missing SWA write l{l}");
        }
        let ratio = cfg.compress_ratios[l] as usize;
        if ratio == 0 {
            continue;
        }
        for width in [cfg.head_dim, cfg.index_head_dim]
            .into_iter()
            .take(if ratio == 4 { 2 } else { 1 })
        {
            let (a, b) = pairs.next().unwrap();
            for (slot, (x, y)) in a.chunks_exact(width).zip(b.chunks_exact(width)).enumerate() {
                // A commit is the only permitted change in the compressed cache.
                assert_eq!(
                    x != y,
                    (slot + 1) * ratio == n,
                    "cache l{l} n={n} width={width} slot={slot}"
                );
            }
        }
    }
}

fn recurrent(gpu: &Gpu, s: &DeepseekV4State) -> Vec<(usize, Vec<f32>)> {
    let mut rows = Vec::new();
    for idx in &s._indexer {
        for t in [
            &idx.main_kv_state,
            &idx.main_score_state,
            &idx.indexer_kv_state,
            &idx.indexer_score_state,
        ]
        .into_iter()
        .flatten()
        {
            rows.push((t.shape[1], gpu.download_f32(t).unwrap()));
        }
    }
    rows
}

fn check_recurrent(
    before: &[(usize, Vec<f32>)],
    after: &[(usize, Vec<f32>)],
    single_before: &[(usize, Vec<f32>)],
    single_after: &[(usize, Vec<f32>)],
) {
    assert_eq!(before.len(), after.len());
    assert_eq!(single_before.len(), after.len());
    assert_eq!(single_after.len(), after.len());
    let mut peak = 0.0_f64;
    for (i, (width, values)) in after.iter().enumerate() {
        let mut writes = 0;
        for (row, a) in values.chunks_exact(*width).enumerate() {
            let range = row * width..(row + 1) * width;
            let b = &single_after[i].1[range.clone()];
            let changed = a != &before[i].1[range.clone()];
            assert_eq!(
                changed,
                b != &single_before[i].1[range],
                "tensor {i} row {row}"
            );
            if !changed {
                continue;
            }
            writes += 1;
            let mut error = 0.0;
            let mut norm = 0.0;
            for (&x, &y) in a.iter().zip(b) {
                error += f64::from(x - y).powi(2);
                norm += f64::from(y).powi(2);
            }
            let relative = (error / norm).sqrt();
            assert!(
                relative <= 0.02,
                "tensor {i} row {row} relative L2 {relative}"
            );
            peak = peak.max(relative);
        }
        assert!(writes > 0, "missing recurrent write in tensor {i}");
    }
    eprintln!("recurrent tensors={} peak relative L2={peak}", after.len());
}

fn check_rank(
    gpu: &Gpu,
    cfg: &DeepseekV4Config,
    pbs: &PrefillBatchScratch,
    row: usize,
    s: &DeepseekV4State,
) {
    let n = s.n_tokens as usize / 4;
    let k = cfg.index_topk;
    if n <= k {
        return;
    }
    let l = cfg.num_hidden_layers - 1;
    assert_eq!(cfg.compress_ratios[l], 4);
    let idx = &s._indexer[l];
    let (h, d, hd) = (cfg.index_n_heads, cfg.index_head_dim, cfg.head_dim);
    let read = |t: &GpuTensor, start, len| gpu.download_f32(&t.sub_offset(start, len)).unwrap();
    let q = read(&pbs.idx_q_batch, row * h * d, h * d);
    let w = read(&pbs.idx_w_batch, row * h, h);
    let keys = read(idx.indexer_kv_cache.as_ref().unwrap(), 0, n * d);
    let scores = read(&pbs.idx_scores_batch, row * pbs.idx_score_capacity, n);
    let mut peak = 0.0f32;
    for (slot, key) in keys.chunks_exact(d).enumerate() {
        let mut reference = 0.0;
        let mut magnitude = 0.0;
        for (query, weight) in q.chunks_exact(d).zip(&w) {
            let mut dot = 0.0f32;
            for (x, y) in query.iter().zip(key) {
                dot += x * y;
                magnitude += (x * y * weight).abs();
            }
            reference += dot.max(0.0) * weight;
        }
        // FP32 dot products and different head reduction orders.
        let err = (scores[slot] - reference).abs();
        assert!(
            err <= 0.00002 * magnitude + 1e-5,
            "score row={row} slot={slot} err={err} ref={reference}"
        );
        peak = peak.max(err);
    }
    let mut rank: Vec<_> = (0..n).collect();
    rank.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap());
    let indices = read(&pbs.idx_topk_indices_batch, row * k, k);
    let cache = read(idx.main_kv_cache.as_ref().unwrap(), 0, n * hd);
    let staged = read(&pbs.topk_staged_batch, row * k * hd, k * hd);
    for (j, &slot) in rank[..k].iter().enumerate() {
        assert_eq!(indices[j].to_bits() as usize, slot, "top-k row={row} j={j}");
        for i in 0..hd {
            assert_eq!(
                staged[i * k + j].to_bits(),
                cache[slot * hd + i].to_bits(),
                "gather row={row} j={j} d={i}"
            );
        }
    }
    assert!(scores.iter().any(|&v| v != 0.0), "empty score slab");
    eprintln!("rank row={row} n={n} peak_score_error={peak} topk/gather exact");
}

#[test]
#[ignore = "requires the DeepSeek V4 Flash MQ2R fixture and gfx1151"]
fn staggered() {
    let model = std::env::var("DS4_MODEL").unwrap();
    let mut hfq = HfqFile::open(Path::new(&model)).unwrap();
    let mut cfg = DeepseekV4::config_from_hfq(&hfq).unwrap();
    assert!(cfg.mq2r && cfg.compress_ratios.contains(&4) && cfg.compress_ratios.contains(&128));
    assert_eq!(cfg.sliding_window, 128);
    cfg.load_mtp = false;
    cfg.load_dspark = false;
    let mut gpu = Gpu::init().unwrap();
    assert!(gpu.arch_caps.is_gfx1151());
    // Flash MQ2R uses a rotated head. Exercise the Q8 scratch owner directly.
    let mut head = DeepseekV4State::new(&cfg).unwrap();
    for cycle in 0..4 {
        let before = gpu.pool_stats();
        for width in [2, 1, 2] {
            forward::ensure_head_batch(&cfg, &mut head, &mut gpu, width).unwrap();
            assert_eq!(
                head.head_logits_batch.as_ref().unwrap().numel(),
                width * cfg.vocab_size
            );
        }
        let after = gpu.pool_stats();
        eprintln!("head cycle={cycle} pool={after:?}");
        if cycle > 0 {
            assert_eq!(before.0, after.0);
            assert_eq!(after.1 - before.1, 6);
        }
    }
    let parked = gpu.pool_parked_bytes();
    let bytes: usize = [
        &head.head_norm_batch,
        &head.head_logits_batch,
        &head.head_x_f16,
    ]
    .iter()
    .map(|t| t.as_ref().unwrap().byte_size())
    .sum();
    head.free_gpu(&mut gpu);
    assert!(gpu.pool_parked_bytes() >= parked + bytes);
    eprintln!(
        "head teardown returned {} bytes",
        gpu.pool_parked_bytes() - parked
    );
    let weights = DeepseekV4::load_weights(&mut hfq, &cfg, &mut gpu).unwrap();
    eprintln!("head dtype={:?}", weights.head.as_ref().unwrap().dtype);
    drop(hfq);
    let mut pbs = PrefillBatchScratch::new(&mut gpu, &cfg, 128).unwrap();
    let positions = [2, 127, 2051, 4095];
    let mut lanes = positions.map(|_| DeepseekV4State::new(&cfg).unwrap());
    lanes[1].compressor_cache_dtype = rdna_compute::DType::F16;
    let err = forward::forward_lane_rows(
        &cfg,
        &weights,
        &mut lanes.each_mut(),
        &mut gpu,
        &mut pbs,
        &[1; 4],
    )
    .unwrap_err();
    assert!(err.contains("F32"));
    assert!(lanes.iter().all(|s| s.n_tokens == 0));
    lanes[1].compressor_cache_dtype = rdna_compute::DType::F32;
    for (i, n) in positions.into_iter().enumerate() {
        let prefix: Vec<_> = (0..n)
            .map(|p| ((7919 * p + i * 31 + 42) % cfg.vocab_size) as u32)
            .collect();
        forward::forward_prefill_batch_chunked(
            &cfg,
            &weights,
            &mut lanes[i],
            &mut gpu,
            &prefix,
            0,
            &mut pbs,
        )
        .unwrap();
        lanes[i].n_tokens = n as u64;
    }
    let mut controls = lanes.each_ref().map(|s| fork(&mut gpu, &cfg, &weights, s));
    let mut singles = lanes.each_ref().map(|s| fork(&mut gpu, &cfg, &weights, s));
    let mut one = fork(&mut gpu, &cfg, &weights, &lanes[2]);
    let mut prompt = fork(&mut gpu, &cfg, &weights, &lanes[2]);
    let one_logits =
        forward::forward_lane_rows(&cfg, &weights, &mut [&mut one], &mut gpu, &mut pbs, &[405])
            .unwrap()
            .pop()
            .unwrap();
    check_rank(&gpu, &cfg, &pbs, 0, &one);
    let prompt_logits = forward::forward_prefill_batch_chunked(
        &cfg,
        &weights,
        &mut prompt,
        &mut gpu,
        &[405],
        2051,
        &mut pbs,
    )
    .unwrap();
    prompt.n_tokens += 1;
    // Both paths share the first compressed layer's input. After its top-k,
    // the prompt uses WMMA scores and the lane uses decode-style F32 scores.
    for (a, b) in [
        (
            &one._indexer[2].indexer_kv_cache,
            &prompt._indexer[2].indexer_kv_cache,
        ),
        (
            &one._indexer[2].main_kv_cache,
            &prompt._indexer[2].main_kv_cache,
        ),
    ] {
        let live = |t: &Option<GpuTensor>| {
            let t = t.as_ref().unwrap();
            gpu.download_f32(&t.sub_offset(0, 513 * t.shape[1]))
                .unwrap()
        };
        assert!(
            live(a) == live(b),
            "first compressed layer differs before ranking"
        );
    }
    eprintln!(
        "513 state one/prompt equal={}",
        snapshot(&gpu, &cfg, &one) == snapshot(&gpu, &cfg, &prompt)
    );
    one.free_gpu(&mut gpu);
    prompt.free_gpu(&mut gpu);
    // The control keeps a fixed order. Only the test side reuses a dirty slot.
    for epoch in 0..3 {
        if epoch == 2 {
            lanes[0].reset();
            lanes[0].zero_decode_caches(&mut gpu);
            for s in [&mut controls[0], &mut singles[0]] {
                std::mem::replace(s, DeepseekV4State::new(&cfg).unwrap()).free_gpu(&mut gpu);
            }
            forward::ensure_compressor_capacity(&cfg, &mut singles[0], &mut gpu, 1).unwrap();
            for layer in 0..cfg.num_hidden_layers {
                crate::rows_program::ensure_rows_layer(
                    &cfg,
                    &weights,
                    &mut singles[0],
                    &mut gpu,
                    layer,
                )
                .unwrap();
            }
        }
        let mut before = lanes.each_ref().map(|s| write_targets(&gpu, &cfg, s));
        let prior = lanes.each_ref().map(|s| recurrent(&gpu, s));
        let tokens = [1234, 8789, 405, 945].map(|t| t + epoch as u32);
        let mut order = [0, 1, 2, 3];
        order.rotate_right((epoch % 2) + 1);
        let mut refs = lanes.each_mut();
        refs.rotate_right((epoch % 2) + 1);
        let actual = forward::forward_lane_rows(
            &cfg,
            &weights,
            &mut refs,
            &mut gpu,
            &mut pbs,
            &order.map(|i| tokens[i]),
        )
        .unwrap();
        for (row, i) in order.into_iter().enumerate() {
            check_rank(&gpu, &cfg, &pbs, row, &lanes[i]);
            check_writes(&gpu, &cfg, &lanes[i], std::mem::take(&mut before[i]));
        }
        let control = forward::forward_lane_rows(
            &cfg,
            &weights,
            &mut controls.each_mut(),
            &mut gpu,
            &mut pbs,
            &tokens,
        )
        .unwrap();
        for (row, i) in order.into_iter().enumerate() {
            let pos = singles[i].n_tokens as u32;
            let single_before = recurrent(&gpu, &singles[i]);
            let expected =
                forward::decode_step(&cfg, &weights, &mut singles[i], &mut gpu, tokens[i], pos)
                    .unwrap();
            check_recurrent(
                &prior[i],
                &recurrent(&gpu, &lanes[i]),
                &single_before,
                &recurrent(&gpu, &singles[i]),
            );
            for s in [&lanes[i], &singles[i], &controls[i]] {
                assert_eq!(s.n_tokens, u64::from(pos) + 1);
            }
            if epoch == 0 && i == 2 {
                let rms = |a: &[f32], b: &[f32]| {
                    (a.iter()
                        .zip(b)
                        .map(|(x, y)| f64::from(x - y).powi(2))
                        .sum::<f64>()
                        / a.len() as f64)
                        .sqrt()
                };
                eprintln!(
                    "513 RMS one/prompt={} one/decode={} prompt/decode={} batch/one={}",
                    rms(&one_logits, &prompt_logits),
                    rms(&one_logits, &expected),
                    rms(&prompt_logits, &expected),
                    rms(&actual[row], &one_logits)
                );
                assert!(actual[row]
                    .iter()
                    .map(|x| x.to_bits())
                    .eq(one_logits.iter().map(|x| x.to_bits())));
                assert!(rms(&one_logits, &expected) <= 0.01);
            }
            let data = snapshot(&gpu, &cfg, &lanes[i]);
            let reference = snapshot(&gpu, &cfg, &singles[i]);
            let fixed = snapshot(&gpu, &cfg, &controls[i]);
            assert_eq!(data.len(), reference.len());
            let changed = data.iter().zip(&reference).filter(|(a, b)| a != b).count();
            let logits = &actual[row];
            assert_eq!(logits.len(), cfg.vocab_size);
            assert_eq!(expected.len(), logits.len());
            let mut max = 0.0f32;
            let mut sum = 0.0f64;
            for (&a, &b) in logits.iter().zip(&expected) {
                assert!(a.is_finite() && b.is_finite());
                max = max.max((a - b).abs());
                sum += f64::from(a - b).powi(2);
            }
            let rms = (sum / logits.len() as f64).sqrt();
            let top = |v: &[f32]| (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap();
            eprintln!("epoch={epoch} row={row} lane={i} pos={pos} n={} c4={} c128={} state_diff={changed}/{} max={max:.6} rms={rms:.6} top={}/{}", pos+1, (pos+1)/4, (pos+1)/128, data.len(), top(logits), top(&expected));
            assert!(
                data == fixed,
                "state depends on row at epoch {epoch} lane {i}"
            );
            assert!(
                logits
                    .iter()
                    .map(|x| x.to_bits())
                    .eq(control[i].iter().map(|x| x.to_bits())),
                "logits depend on row at epoch {epoch} lane {i}"
            );
            assert!(rms <= 0.01, "singleton logit RMS {rms}");
            assert_eq!(top(logits), top(&expected));
        }
    }
}
