// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! Step time of the Gemma 4 engine-lane forward (`forward_lane_rows`) at 2..=N
//! rows vs the one-row decode (eager and captured graph), for HIPF-545; the
//! shared verify of whole `--draft + 1`-row lane blocks with the all-row head
//! (HIPF-700; it runs the lane program even at 1 lane: lane KV views, and
//! one-row MoE up to 4 rows); with `--drafter`, `--draft` draft steps, one
//! draft round over each `--rows` count of lanes (HIPF-1004 K4), the
//! `--draft + 1`-row `forward_batch` (last-row head only), and the Q8 lm_head
//! alone. The singleton window's verify (`forward_batch_spec`, crate-private)
//! is not timed; it is about the `forward_batch` line plus the batched head
//! at `--draft + 1` rows minus 1 row.
//!
//! Usage: bench_lane_rows_gemma4 --model M.mq4 [--rows 2,3,4] [--pos 800] [--iters 20]
//!        [--drafter D.hfq] [--draft 3] [--max-seq 2048] [--profile]
//! Lane `r` decodes at `pos + 37 * r` in lanes of `max_seq` rows; the KV rows
//! are whatever the arena holds (zeros), which does not change the work.
//! `--profile` also prints the synchronized per-kernel time of the attention
//! category for one lane forward per row count.

use hipfire_arch_gemma4::config::Gemma4Config;
use hipfire_arch_gemma4::drafter::{
    begin_lane_round, draft_step, lane_draft_step, Gemma4DrafterConfig, Gemma4DrafterScratch,
    Gemma4DrafterWeights, LaneDraftRow,
};
use hipfire_arch_gemma4::forward::{
    decode_step_device, decode_step_with_graph_device, forward_lane_rows, LaneRows,
};
use hipfire_arch_gemma4::forward_batch;
use hipfire_arch_gemma4::gemma4::{Gemma4State, Gemma4Weights};
use hipfire_runtime::hfq::HfqFile;
use hipfire_runtime::llama::KvCache;
use hipfire_runtime::mesh_family::{EpochHead, LaneSlots};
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
    let rows: Vec<usize> = arg("--rows")
        .unwrap_or_else(|| "2,3,4".into())
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect();
    let pos: usize = arg("--pos").map_or(800, |s| s.parse().unwrap());
    let iters: usize = arg("--iters").map_or(20, |s| s.parse().unwrap());
    let max_seq: usize = arg("--max-seq").map_or(2048, |s| s.parse().unwrap());
    let profile = argv.iter().any(|a| a == "--profile");
    let lanes = *rows.iter().max().unwrap();

    let mut gpu = rdna_compute::Gpu::init().expect("gpu");
    let hfq = HfqFile::open(std::path::Path::new(&model)).expect("open");
    let cfg = Gemma4Config::from_hfq(&hfq).expect("config");
    let weights = Gemma4Weights::load(&hfq, &cfg, &mut gpu).expect("weights");
    let mut state = Gemma4State::new_with_max_seq(&mut gpu, &cfg, max_seq).expect("state");
    let arena = |gpu: &mut rdna_compute::Gpu, kv: &KvCache| {
        KvCache::new_gpu_q8(
            gpu,
            kv.k_gpu.len(),
            kv.n_kv_heads,
            kv.head_dim,
            lanes * max_seq,
        )
        .expect("arena")
    };
    let sliding = arena(&mut gpu, &state.kv_sliding);
    let full = arena(&mut gpu, &state.kv_full);
    let token = 1000u32;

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

    let profile_attn =
        |gpu: &mut rdna_compute::Gpu, label: &str, f: &mut dyn FnMut(&mut rdna_compute::Gpu)| {
            rdna_compute::profile::start();
            f(gpu);
            let mut per_kernel = std::collections::BTreeMap::<&str, (f64, usize)>::new();
            for e in rdna_compute::profile::stop().unwrap_or_default() {
                if e.category == "attention" {
                    let k = per_kernel.entry(e.kernel).or_default();
                    k.0 += e.time_us / 1e3;
                    k.1 += 1;
                }
            }
            let total: f64 = per_kernel.values().map(|k| k.0).sum();
            println!("  attention kernels {label}: {total:.3} ms");
            for (kernel, (kms, launches)) in per_kernel {
                println!("    {kernel}: {kms:.3} ms over {launches} launches");
            }
        };

    let eager = time(&mut gpu, &mut |gpu| {
        decode_step_device(&cfg, &weights, &mut state, gpu, token, pos as u32).unwrap();
    });
    // A capture cannot synchronize, so a step profile (HIPF545_PROF) skips it.
    let graph = if std::env::var_os("HIPF545_PROF").is_some() {
        eager
    } else {
        time(&mut gpu, &mut |gpu| {
            decode_step_with_graph_device(&cfg, &weights, &mut state, gpu, token, pos as u32)
                .unwrap();
        })
    };
    println!("one-row decode: eager {eager:.2} ms, graph {graph:.2} ms");
    for &n in &rows {
        let positions: Vec<usize> = (0..n).map(|r| pos + 37 * r).collect();
        let tokens: Vec<u32> = (0..n as u32).map(|r| token + r).collect();
        let logits = gpu
            .zeros(&[n * cfg.vocab_size], DType::F32)
            .expect("lane logits");
        let top1 = gpu.zeros(&[n], DType::F32).expect("lane argmax");
        {
            let mut step = |gpu: &mut rdna_compute::Gpu| {
                forward_lane_rows(
                    &cfg,
                    &weights,
                    &mut state,
                    gpu,
                    &tokens,
                    &LaneRows {
                        kv_sliding: &sliding,
                        kv_full: &full,
                        positions: &positions,
                        active_mask: (1u64 << n) - 1,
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
                // The engine reads the picks back after every lane epoch.
                gpu.download_raw_bytes(&top1).unwrap();
            };
            let ms = time(&mut gpu, &mut step);
            println!(
                "lane forward {n} rows: {ms:.2} ms ({:.2} ms/row; graph one-row x{n} = {:.2} ms)",
                ms / n as f64,
                graph * n as f64
            );
            if profile {
                profile_attn(&mut gpu, &format!("{n} rows"), &mut step);
            }
        }
        gpu.free_tensor(logits).expect("free lane logits");
        gpu.free_tensor(top1).expect("free lane argmax");
    }
    // Shared verify of `rows / (draft + 1)` lanes' blocks: `draft + 1` rows
    // per lane at consecutive positions, post-norm rows and argmax out.
    let block = arg("--draft").map_or(3, |s| s.parse::<usize>().unwrap()) + 1;
    let verify_rows = gpu
        .zeros(&[lanes * cfg.dim], DType::F32)
        .expect("verify hidden");
    for &n in rows.iter().filter(|&&n| n % block == 0) {
        let row_lanes: Vec<usize> = (0..n).map(|r| r / block).collect();
        let positions: Vec<usize> = (0..n).map(|r| pos + 37 * (r / block) + r % block).collect();
        let tokens: Vec<u32> = (0..n as u32).map(|r| token + r).collect();
        let mut picks = Vec::new();
        let mut step = |gpu: &mut rdna_compute::Gpu| {
            forward_lane_rows(
                &cfg,
                &weights,
                &mut state,
                gpu,
                &tokens,
                &LaneRows {
                    kv_sliding: &sliding,
                    kv_full: &full,
                    positions: &positions,
                    active_mask: u64::MAX >> (64 - n),
                    row_lanes: Some(&row_lanes),
                    head: None,
                },
                Some(&verify_rows),
                Some(&mut picks),
                None,
            )
            .unwrap();
        };
        let ms = time(&mut gpu, &mut step);
        println!(
            "shared verify {} lanes x {block} rows: {ms:.2} ms",
            n / block
        );
        if profile {
            profile_attn(
                &mut gpu,
                &format!("shared verify {} lanes x {block} rows", n / block),
                &mut step,
            );
        }
    }

    // The singleton EAGLE window's drafts, and the same rows through
    // `forward_batch` (the head on the last row only).
    println!("lm_head dtype {:?}", weights.lm_head.gpu_dtype);
    let Some(path) = arg("--drafter") else {
        return;
    };
    let draft: usize = arg("--draft").map_or(3, |s| s.parse().unwrap());
    let dhfq = HfqFile::open(std::path::Path::new(&path)).expect("open drafter");
    let dcfg = Gemma4DrafterConfig::from_hfq(&dhfq).expect("drafter config");
    let dw = Gemma4DrafterWeights::load(&dhfq, &dcfg, &mut gpu).expect("drafter weights");
    let mut ds = Gemma4DrafterScratch::new(&mut gpu, &dcfg, &dw).expect("drafter scratch");
    let dim = cfg.dim;
    let hidden = gpu.zeros(&[dim], DType::F32).unwrap();
    let drafts = time(&mut gpu, &mut |gpu| {
        ds.begin_round(gpu, &hidden, pos, false).unwrap();
        let mut prev = token;
        for _ in 0..draft {
            prev = draft_step(gpu, &dw, &dcfg, &mut ds, &weights, &state, &cfg, prev, pos).unwrap();
        }
    });
    let block: Vec<u32> = (0..=draft as u32).map(|r| token + r).collect();
    let verify = time(&mut gpu, &mut |gpu| {
        forward_batch(&cfg, &weights, &mut state, gpu, &block, pos).unwrap();
    });
    println!(
        "singleton window: {draft} draft steps {drafts:.2} ms; {}-row forward_batch (last-row head) {verify:.2} ms",
        block.len()
    );
    // One draft round over `n` lanes (K4, HIPF-1004): each step reads the
    // head's weights once for all lanes.
    let slots = LaneSlots {
        arenas: vec![sliding, full],
        lane_capacity: max_seq,
    };
    let mut lane_scratch = None;
    for &n in &rows {
        let lane_rows: Vec<LaneDraftRow<'_>> = (0..n)
            .map(|r| LaneDraftRow {
                lane: r,
                position: pos + 37 * r,
                row_cached: false,
                hidden: &hidden,
            })
            .collect();
        let ms = time(&mut gpu, &mut |gpu| {
            begin_lane_round(gpu, &dcfg, &mut lane_scratch, &slots, &lane_rows).unwrap();
            let mut prev = vec![token; n];
            for _ in 0..draft {
                let s = lane_scratch.as_ref().unwrap();
                prev = lane_draft_step(
                    gpu, &dw, &dcfg, &mut ds, s, &weights, &state, &cfg, &slots, &prev,
                )
                .unwrap();
            }
        });
        println!(
            "lane draft round {n} lanes x {draft} steps: {ms:.2} ms (per-lane rounds {:.2} ms)",
            drafts * n as f64
        );
    }
    if weights.lm_head.gpu_dtype != DType::Q8_0 {
        return;
    }
    let (m, k) = (weights.lm_head.m, weights.lm_head.k);
    for &b in &[1usize, 4, 8, 12, 16] {
        let x = gpu.zeros(&[b * k], DType::F32).unwrap();
        let y = gpu.zeros(&[b * m], DType::F32).unwrap();
        let ms = time(&mut gpu, &mut |gpu| {
            gpu.gemm_q8_0_batched_f32_chunked(&weights.lm_head.buf, &x, &y, m, k, b)
                .unwrap();
        });
        println!("batched Q8 lm_head {b} rows: {ms:.2} ms");
    }
}
