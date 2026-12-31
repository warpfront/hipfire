// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! maple_lane_bench — time one stateless engine-lane step of
//! `forward_lane_rows` at 2..=8 rows on halo (HIPF-1297).
//!
//! Each row count R gets R lane KVs prefilled with distinct pseudo-random
//! prompts (7 + 5r tokens, the `maple_lane_parity` prompts), then the SAME
//! lane step (same tokens, same positions — stateless, so the KV writes
//! repeat onto the same cells) is timed over `--steps` calls after `--warmup`
//! warmups, each call followed by a default-stream synchronize. The median
//! call time is printed as ms per lane step, next to the mean and the min.
//!
//! Run it twice in fresh processes under the halo lock for the A/B:
//!   maple_lane_bench --model maple-preview.mq2lloydu            # batched trunk (default)
//!   HIPFIRE_MAPLE_LANE_BATCHED=0 maple_lane_bench --model ...   # per-row trunk (beta)
//!
//! cargo run --release -p hipfire-arch-maple --features lab --example maple_lane_bench -- \
//!     --model maple-preview.mq2lloydu [--rows 2,3,4,5,6,7,8] [--steps 24] [--warmup 4] [--kv q8]

use hipfire_arch_maple::bundle::load_maple_from_hfq;
use hipfire_arch_maple::forward::{decode_step_device, forward_lane_rows};
use hipfire_runtime::hfq::HfqFile;
use hipfire_runtime::llama::KvCache;
use rdna_compute::{DType, Gpu};
use std::path::Path;
use std::time::Instant;

fn lane_kv(gpu: &mut Gpu, like: &KvCache) -> KvCache {
    let layers = like.k_gpu.len();
    if like.quant_q8 {
        KvCache::new_gpu_q8(gpu, layers, like.n_kv_heads, like.head_dim, like.max_seq)
    } else {
        KvCache::new_gpu_bf16(gpu, layers, like.n_kv_heads, like.head_dim, like.max_seq)
    }
    .expect("lane KV")
}

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

fn main() {
    let argv: Vec<String> = std::env::args().collect();
    let arg = |name: &str| {
        argv.iter()
            .position(|a| a == name)
            .map(|i| argv[i + 1].clone())
    };
    let model = arg("--model").expect("--model <maple .mq2lloydu>");
    let steps: usize = arg("--steps").map_or(24, |s| s.parse().expect("--steps"));
    let warmup: usize = arg("--warmup").map_or(4, |s| s.parse().expect("--warmup"));
    let row_sets: Vec<usize> = arg("--rows")
        .unwrap_or_else(|| "2,3,4,5,6,7,8".into())
        .split(',')
        .map(|s| s.parse().expect("--rows"))
        .collect();
    let kv_mode = arg("--kv").unwrap_or_else(|| "q8".into());
    let batched_env = std::env::var("HIPFIRE_MAPLE_LANE_BATCHED").unwrap_or_default();

    let mut gpu = Gpu::init().expect("gpu init");
    let mut hfq = HfqFile::open(Path::new(&model)).expect("open model");
    assert_eq!(hfq.arch_id, 15, "expected arch_id 15");
    let mut b = load_maple_from_hfq(&mut hfq, &mut gpu, 512, &kv_mode).expect("load maple");
    let vocab = b.config.vocab_size;
    println!(
        "arch {} head {:?} kv {} vocab {vocab} steps {steps} warmup {warmup} HIPFIRE_MAPLE_LANE_BATCHED={batched_env:?}",
        gpu.arch,
        b.weights.lm_head.gpu_dtype,
        if b.state.kv.quant_q8 { "q8" } else { "bf16" },
    );

    for &rows in &row_sets {
        let mut lanes: Vec<KvCache> = (0..rows).map(|_| lane_kv(&mut gpu, &b.state.kv)).collect();
        let mut at = vec![0usize; rows];
        let mut next = vec![0u32; rows];
        // Prefill each lane with its own pseudo-random prompt (the parity
        // example's), so the rows sit at different positions.
        for r in 0..rows {
            let mut x = 0x9E37_79B9u32.wrapping_mul(r as u32 + 1);
            let prompt: Vec<u32> = (0..7 + 5 * r)
                .map(|_| {
                    x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    1000 + x % 50_000
                })
                .collect();
            std::mem::swap(&mut b.state.kv, &mut lanes[r]);
            for (i, &t) in prompt.iter().enumerate() {
                decode_step_device(&b.config, &b.weights, &mut b.state, &mut gpu, t, i as u32)
                    .expect("prompt row");
            }
            std::mem::swap(&mut b.state.kv, &mut lanes[r]);
            at[r] = prompt.len();
            next[r] = argmax(&gpu.download_f32(&b.state.logits).expect("logits"));
        }
        let shared = gpu.zeros(&[rows * vocab], DType::F32).expect("lane logits");
        let kvs: Vec<(&KvCache, usize)> = lanes.iter().zip(&at).map(|(kv, &p)| (kv, p)).collect();
        for _ in 0..warmup {
            forward_lane_rows(
                &b.config, &b.weights, &b.state, &mut gpu, &next, &kvs, &shared,
            )
            .expect("lane rows warmup");
        }
        gpu.hip.stream_synchronize_default().expect("sync");
        let mut times = Vec::with_capacity(steps);
        for _ in 0..steps {
            let t0 = Instant::now();
            forward_lane_rows(
                &b.config, &b.weights, &b.state, &mut gpu, &next, &kvs, &shared,
            )
            .expect("lane rows");
            gpu.hip.stream_synchronize_default().expect("sync");
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let median = times[times.len() / 2];
        let mean = times.iter().sum::<f64>() / times.len() as f64;
        println!(
            "rows {rows}: median {median:.2} ms  mean {mean:.2} ms  min {:.2} ms  max {:.2} ms  per-lane-step",
            times[0],
            times[times.len() - 1]
        );
        let _ = gpu.free_tensor(shared);
        for kv in lanes {
            let _ = kv.free_gpu(&mut gpu);
        }
    }
}
