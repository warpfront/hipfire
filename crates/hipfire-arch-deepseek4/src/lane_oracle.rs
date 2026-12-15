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

// Different reductions can change written values, but not the write addresses.
fn check_writes(
    gpu: &Gpu,
    cfg: &DeepseekV4Config,
    state: &DeepseekV4State,
    single: &DeepseekV4State,
    steps: usize,
) {
    let n = state.n_tokens as usize;
    for l in 0..cfg.num_hidden_layers {
        let a = &state._attention[l];
        let b = &single._attention[l];
        let x = gpu.download_f32(a.swa_k.as_ref().unwrap()).unwrap();
        let y = gpu.download_f32(b.swa_k.as_ref().unwrap()).unwrap();
        for slot in 0..cfg.sliding_window {
            let mut col = x.iter().skip(slot).step_by(cfg.sliding_window);
            if (n - steps..n).any(|p| p % cfg.sliding_window == slot) {
                assert!(col.any(|&v| v != 0.0), "empty SWA slot {slot} l{l}");
            } else {
                assert!(
                    col.eq(y.iter().skip(slot).step_by(cfg.sliding_window)),
                    "wrong SWA slot {slot} l{l}"
                );
            }
        }
    }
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
    let weights = DeepseekV4::load_weights(&mut hfq, &cfg, &mut gpu).unwrap();
    drop(hfq);
    let mut pbs = PrefillBatchScratch::new(&mut gpu, &cfg, 128).unwrap();
    // The last lane needs ranked indexer scores, not the identity top-k.
    let positions = [3, 127, 4 * cfg.index_topk + 3];
    let new_states = || positions.map(|_| DeepseekV4State::new(&cfg).unwrap());
    let mut lanes = new_states();
    let mut controls = new_states();
    let mut singles = new_states();
    for (i, n) in positions.into_iter().enumerate() {
        let prefix: Vec<_> = (0..n)
            .map(|p| ((7919 * p + i * 31 + 42) % cfg.vocab_size) as u32)
            .collect();
        for state in [&mut lanes[i], &mut controls[i], &mut singles[i]] {
            forward::forward_prefill_batch_chunked(
                &cfg, &weights, state, &mut gpu, &prefix, 0, &mut pbs,
            )
            .unwrap();
            state.n_tokens = n as u64;
        }
    }
    // The control keeps a fixed order. Only the test side reuses a dirty slot.
    for epoch in 0..3 {
        if epoch == 2 {
            lanes[0].reset();
            lanes[0].zero_decode_caches(&mut gpu);
            controls[0] = DeepseekV4State::new(&cfg).unwrap();
            singles[0] = DeepseekV4State::new(&cfg).unwrap();
        }
        let tokens = [1234, 8789, 405].map(|t| t + epoch as u32);
        let mut order = [0, 1, 2];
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
            let expected =
                forward::decode_step(&cfg, &weights, &mut singles[i], &mut gpu, tokens[i], pos)
                    .unwrap();
            for s in [&lanes[i], &singles[i], &controls[i]] {
                assert_eq!(s.n_tokens, u64::from(pos) + 1);
            }
            check_writes(
                &gpu,
                &cfg,
                &lanes[i],
                &singles[i],
                (epoch + 1).min(pos as usize + 1),
            );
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
            assert!(rms < 0.5, "singleton logit RMS {rms}");
        }
    }
}
