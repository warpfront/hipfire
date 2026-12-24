// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! Step time of the Gemma 4 mixed prefill + AR decode lane forward
//! (`forward_mixed_prefill_lanes_device`, HIPF-1500) at P prompt rows plus k
//! lane rows, against the pure prefill of the same P rows and the pure lane
//! forward of the same k rows, for HIPF-1611. Profiles the per-kernel time of
//! one mixed forward and one pure prefill and prints the delta, so the cost
//! of the sparse tail M-tile and of the per-row lane LM head is named.
//!
//! Usage: bench_mixed_prefill_gemma4 --model M.mq4 [--prefill 128,192,256]
//!        [--lanes 4] [--pos 800] [--iters 10] [--max-seq 4608] [--profile]
//! Lane `r` decodes at `pos + 37 * r` in lanes of `max_seq` rows; the KV rows
//! are whatever the arena holds (zeros), which does not change the work.
//! The proxies match the production heads (HIPF-1690): the per-row and
//! batched head micro-benches end in one batched argmax over the whole block
//! like forward_rows_impl, the batched head chunks at the few-row route like
//! q8_head_rows, and the pure prefill runs forward_rows_device with the head
//! on device so no arm pays a host logits download the others do not.

use hipfire_arch_gemma4::config::Gemma4Config;
use hipfire_arch_gemma4::forward::{
    forward_lane_rows, forward_mixed_prefill_lanes_device, forward_rows_device, LaneRows,
};
use hipfire_arch_gemma4::gemma4::{Gemma4State, Gemma4Weights};
use hipfire_runtime::hfq::HfqFile;
use hipfire_runtime::llama::KvCache;
use hipfire_runtime::mesh_family::EpochHead;
use rdna_compute::DType;
use std::time::Instant;

fn main() {
    let argv: Vec<String> = std::env::args().collect();
    let arg = |name: &str| {
        argv.iter()
            .position(|a| a == name)
            .map(|i| argv[i + 1].clone())
    };
    let model = arg("--model").expect("--model");
    let prefill: Vec<usize> = arg("--prefill")
        .unwrap_or_else(|| "128,192,256".into())
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect();
    let k: usize = arg("--lanes").map_or(4, |s| s.parse().unwrap());
    assert!((1..=64).contains(&k), "--lanes must be in 1..=64");
    // Active-lane mask for k lanes; u64::MAX >> (64 - k) stays correct at
    // k = 64, where (1u64 << k) - 1 overflows to 0 (HIPF-1690).
    let active_mask: u64 = u64::MAX >> (64 - k);
    let pos: usize = arg("--pos").map_or(800, |s| s.parse().unwrap());
    let iters: usize = arg("--iters").map_or(10, |s| s.parse().unwrap());
    let max_seq: usize = arg("--max-seq").map_or(4608, |s| s.parse().unwrap());
    let profile = argv.iter().any(|a| a == "--profile");

    let mut gpu = rdna_compute::Gpu::init().expect("gpu");
    println!("GPU arch {}", gpu.arch);
    let hfq = HfqFile::open(std::path::Path::new(&model)).expect("open");
    let cfg = Gemma4Config::from_hfq(&hfq).expect("config");
    let weights = Gemma4Weights::load(&hfq, &cfg, &mut gpu).expect("weights");
    let mut state = Gemma4State::new_with_max_seq(&mut gpu, &cfg, max_seq).expect("state");
    println!("lm_head dtype {:?}", weights.lm_head.gpu_dtype);
    let arena = |gpu: &mut rdna_compute::Gpu, kv: &KvCache| {
        KvCache::new_gpu_q8(gpu, kv.k_gpu.len(), kv.n_kv_heads, kv.head_dim, k * max_seq)
            .expect("arena")
    };
    let sliding = arena(&mut gpu, &state.kv_sliding);
    let full = arena(&mut gpu, &state.kv_full);

    let time = |gpu: &mut rdna_compute::Gpu, f: &mut dyn FnMut(&mut rdna_compute::Gpu)| {
        for _ in 0..3 {
            f(gpu);
        }
        gpu.hip.device_synchronize().unwrap();
        let t = Instant::now();
        for _ in 0..iters {
            f(gpu);
        }
        gpu.hip.device_synchronize().unwrap();
        t.elapsed().as_secs_f64() * 1e3 / iters as f64
    };

    let logits = gpu
        .zeros(&[k * cfg.vocab_size], DType::F32)
        .expect("lane logits");
    let top1 = gpu.zeros(&[k], DType::F32).expect("lane argmax");
    let lane_positions: Vec<usize> = (0..k).map(|r| pos + 37 * r).collect();
    let lane_tokens: Vec<u32> = (0..k as u32).map(|r| 1000 + r).collect();

    // The per-row lane LM head loop of forward_rows_impl, timed alone on
    // zero rows (the cost is shape-bound, not data-bound): k single-row
    // rmsnorm + gemv + softcap steps into a [k * vocab] block, then ONE
    // batched argmax over the block, exactly like the production per-row arm
    // (which also runs a single argmax_f32_batched over all lane rows).
    let dim = cfg.dim;
    let vocab = cfg.vocab_size;
    let x_rows = gpu.zeros(&[k * dim], DType::F32).unwrap();
    let normed = gpu.zeros(&[dim], DType::F32).unwrap();
    let row_logits = gpu.zeros(&[k * vocab], DType::F32).unwrap();
    let per_row_head = time(&mut gpu, &mut |gpu| {
        for i in 0..k {
            let x_row = x_rows.sub_offset(i * dim, dim);
            let logits_row = row_logits.sub_offset(i * vocab, vocab);
            gpu.rmsnorm_f32(&x_row, &weights.final_norm, &normed, cfg.norm_eps)
                .unwrap();
            hipfire_runtime::llama::weight_gemv(gpu, &weights.lm_head, &normed, &logits_row)
                .unwrap();
            if cfg.final_logit_softcapping > 0.0 {
                gpu.logit_softcap_f32(&logits_row, vocab, cfg.final_logit_softcapping)
                    .unwrap();
            }
        }
        gpu.argmax_f32_batched(&row_logits, &top1, vocab, k)
            .unwrap();
    });
    println!("per-row lane head loop {k} rows: {per_row_head:.2} ms");

    // The batched alternative: one rmsnorm over the k rows, one batched Q8
    // head read chunked at the few-row route exactly like q8_head_rows (one
    // chunk of all rows off gfx1151), one softcap over the whole block, one
    // batched argmax.
    if weights.lm_head.gpu_dtype == DType::Q8_0 {
        let normed_k = gpu.zeros(&[k * dim], DType::F32).unwrap();
        let logits_k = gpu.zeros(&[k * vocab], DType::F32).unwrap();
        let (m, kk) = (weights.lm_head.m, weights.lm_head.k);
        let chunk = if gpu.arch_caps.is_gfx1151() {
            rdna_compute::prefill_invariant::FEW_ROW_ROUTE_ROWS
        } else {
            k
        };
        let batched_head = time(&mut gpu, &mut |gpu| {
            gpu.rmsnorm_batched(
                &x_rows,
                &weights.final_norm,
                &normed_k,
                k,
                dim,
                cfg.norm_eps,
            )
            .unwrap();
            for start in (0..k).step_by(chunk) {
                let n = chunk.min(k - start);
                gpu.gemm_q8_0_batched_f32_chunked(
                    &weights.lm_head.buf,
                    &normed_k.sub_offset(start * kk, n * kk),
                    &logits_k.sub_offset(start * m, n * m),
                    m,
                    kk,
                    n,
                )
                .unwrap();
            }
            if cfg.final_logit_softcapping > 0.0 {
                gpu.logit_softcap_f32(&logits_k, k * vocab, cfg.final_logit_softcapping)
                    .unwrap();
            }
            gpu.argmax_f32_batched(&logits_k, &top1, vocab, k).unwrap();
        });
        println!("batched lane head {k} rows: {batched_head:.2} ms");
    }

    // Tail-strategy micro-bench on the Q8 lm_head table (m % 64 == 0, the
    // same shape class as the dense Q8 projections): the cost of the sub-64
    // row tail of a 64-row-grid GEMM under each dispatch strategy.
    if weights.lm_head.gpu_dtype == DType::Q8_0 && gpu.arch_caps.is_gfx1151() {
        let (m, kk) = (weights.lm_head.m, weights.lm_head.k);
        let w = &weights.lm_head.buf;
        let x132 = gpu.zeros(&[132 * kk], DType::F32).unwrap();
        let y132 = gpu.zeros(&[132 * m], DType::F32).unwrap();
        let full = 128usize;
        let tail = 4usize;
        let t_4w_128 = time(&mut gpu, &mut |gpu| {
            gpu.gemm_q8_0_wmma_4w(w, &x132.sub_offset(0, full * kk), &y132, m, kk, full)
                .unwrap();
        });
        let t_4w_132 = time(&mut gpu, &mut |gpu| {
            gpu.gemm_q8_0_wmma_4w(w, &x132, &y132, m, kk, 132).unwrap();
        });
        let t_split_16 = time(&mut gpu, &mut |gpu| {
            gpu.gemm_q8_0_wmma_4w(w, &x132.sub_offset(0, full * kk), &y132, m, kk, full)
                .unwrap();
            gpu.gemm_q8_0_wmma(
                w,
                &x132.sub_offset(full * kk, tail * kk),
                &y132.sub_offset(full * m, tail * m),
                m,
                kk,
                tail,
            )
            .unwrap();
        });
        let t_split_fewrow = time(&mut gpu, &mut |gpu| {
            gpu.gemm_q8_0_wmma_4w(w, &x132.sub_offset(0, full * kk), &y132, m, kk, full)
                .unwrap();
            gpu.gemm_q8_0_batched_f32_chunked(
                w,
                &x132.sub_offset(full * kk, tail * kk),
                &y132.sub_offset(full * m, tail * m),
                m,
                kk,
                tail,
            )
            .unwrap();
        });
        println!(
            "tail strategies on Q8 [m={m}, k={kk}] (128+4 rows): 4w@128 {t_4w_128:.2} ms | 4w@132 one launch {t_4w_132:.2} ms | 4w@128+16row-tail {t_split_16:.2} ms (tail {:.2}) | 4w@128+fewrow-tail {t_split_fewrow:.2} ms (tail {:.2})",
            t_split_16 - t_4w_128,
            t_split_fewrow - t_4w_128,
        );
    }

    for &p in &prefill {
        let prompt_tokens: Vec<u32> = (0..p as u32).map(|r| 2000 + r).collect();
        let mut all_tokens = prompt_tokens.clone();
        all_tokens.extend_from_slice(&lane_tokens);

        let t_prefill = time(&mut gpu, &mut |gpu| {
            forward_rows_device(&cfg, &weights, &mut state, gpu, &prompt_tokens, pos, true)
                .unwrap();
        });
        let t_mixed = time(&mut gpu, &mut |gpu| {
            forward_mixed_prefill_lanes_device(
                &cfg,
                &weights,
                &mut state,
                gpu,
                &all_tokens,
                p,
                pos,
                true,
                &LaneRows {
                    kv_sliding: &sliding,
                    kv_full: &full,
                    positions: &lane_positions,
                    active_mask,
                    row_lanes: None,
                    head: Some(EpochHead {
                        logits: &logits,
                        top1: Some(&top1),
                    }),
                },
            )
            .unwrap();
        });
        let t_mixed_nologits = time(&mut gpu, &mut |gpu| {
            forward_mixed_prefill_lanes_device(
                &cfg,
                &weights,
                &mut state,
                gpu,
                &all_tokens,
                p,
                pos,
                false,
                &LaneRows {
                    kv_sliding: &sliding,
                    kv_full: &full,
                    positions: &lane_positions,
                    active_mask,
                    row_lanes: None,
                    head: Some(EpochHead {
                        logits: &logits,
                        top1: Some(&top1),
                    }),
                },
            )
            .unwrap();
        });
        let t_lanes = time(&mut gpu, &mut |gpu| {
            forward_lane_rows(
                &cfg,
                &weights,
                &mut state,
                gpu,
                &lane_tokens,
                &LaneRows {
                    kv_sliding: &sliding,
                    kv_full: &full,
                    positions: &lane_positions,
                    active_mask,
                    row_lanes: None,
                    head: Some(EpochHead {
                        logits: &logits,
                        top1: Some(&top1),
                    }),
                },
                None,
                None,
                None,
            )
            .unwrap();
        });
        println!(
            "P={p} k={k}: prefill {t_prefill:.2} ms | mixed {t_mixed:.2} ms (delta {d:.2}) | mixed no-prompt-head {t_mixed_nologits:.2} ms (prompt head {ph:.2}) | lanes {t_lanes:.2} ms | prefill+lanes {pl:.2} ms",
            d = t_mixed - t_prefill,
            ph = t_mixed - t_mixed_nologits,
            pl = t_prefill + t_lanes,
        );

        if profile {
            let mut prof = |gpu: &mut rdna_compute::Gpu, mixed: bool| {
                rdna_compute::profile::start();
                if mixed {
                    forward_mixed_prefill_lanes_device(
                        &cfg,
                        &weights,
                        &mut state,
                        gpu,
                        &all_tokens,
                        p,
                        pos,
                        true,
                        &LaneRows {
                            kv_sliding: &sliding,
                            kv_full: &full,
                            positions: &lane_positions,
                            active_mask,
                            row_lanes: None,
                            head: Some(EpochHead {
                                logits: &logits,
                                top1: Some(&top1),
                            }),
                        },
                    )
                    .unwrap();
                } else {
                    forward_rows_device(&cfg, &weights, &mut state, gpu, &prompt_tokens, pos, true)
                        .unwrap();
                }
                let mut agg =
                    std::collections::BTreeMap::<(String, String), (f64, usize, usize)>::new();
                for e in rdna_compute::profile::stop().unwrap_or_default() {
                    let key = (e.category.to_string(), e.kernel.to_string());
                    let v = agg.entry(key).or_default();
                    v.0 += e.time_us / 1e3;
                    v.1 += 1;
                    v.2 += e.bytes;
                }
                agg
            };
            let a = prof(&mut gpu, false);
            let b = prof(&mut gpu, true);
            let mut keys: Vec<_> = a.keys().chain(b.keys()).cloned().collect();
            keys.sort();
            keys.dedup();
            println!("  per-kernel delta (mixed - prefill), ms:");
            let mut rows: Vec<(f64, String, String, f64, f64)> = Vec::new();
            for key in keys {
                let ta = a.get(&key).map_or(0.0, |v| v.0);
                let tb = b.get(&key).map_or(0.0, |v| v.0);
                if (tb - ta).abs() > 0.05 {
                    rows.push((tb - ta, key.0.clone(), key.1.clone(), ta, tb));
                }
            }
            rows.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap());
            for (d, cat, ker, ta, tb) in rows.iter().take(25) {
                println!("    {d:8.2}  {cat}/{ker}  (prefill {ta:.2} -> mixed {tb:.2})");
            }
            let sa: f64 = a.values().map(|v| v.0).sum();
            let sb: f64 = b.values().map(|v| v.0).sum();
            println!(
                "    total profiled: prefill {sa:.2} ms -> mixed {sb:.2} ms (delta {:.2})",
                sb - sa
            );
        }
    }
}
