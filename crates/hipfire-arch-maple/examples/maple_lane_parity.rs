// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! maple_lane_parity — the row-parity oracle of the shared lane forward.
//!
//! `forward_lane_rows` (one lane epoch for 2+ rows) must give each row the
//! bits of the one-row `decode_step_device` on the same lane KV before exact
//! rows (`serve.batch_exact`) may share it. Each lane holds its own prompt
//! (different lengths, so the rows sit at different positions). Lane set A
//! first holds a 64-row junk prompt, then every byte of its KV is poisoned to
//! `0xFF` (a bf16 NaN, a Q8 NaN scale), so a kernel that reads a row past the
//! position fails the compare (finite junk would hide behind weight 0); set B
//! starts zeroed. Every step runs the shared forward on A and the one-row
//! decode on B, then compares every logit word and, at the end, every KV byte
//! of the committed rows. The next token of each row is the singleton's
//! argmax. A last check prefills the resident state, plus 8 decode rows, over
//! poisoned KV with only the position reset (the engine's cold
//! `begin_prompt`) and after the clear (`generate_maple`): same bits.
//! `--control` poisons the committed rows too and must fail. Exit 1 on any
//! differing word. `--base N` puts N more prompt rows in front of each lane
//! prompt (with `--max-seq` above N + 512, the sliding layers then clip to the
//! window). `--expect-batched` fails when the batched trunk does not run at
//! 2..=MAPLE_LANE_MAX_ROWS rows, or runs above them; the trunk is admitted
//! only on gfx1151 (the arch with the bitwise receipt), so the flag also
//! proves the arch gate.
//!
//! cargo run --release -p hipfire-arch-maple --features lab --example maple_lane_parity -- \
//!     --model maple-preview.mq2lloydu [--steps 32] [--rows 2,3,4,5,6,7,8] [--kv q8] [--control] \
//!     [--max-seq 512] [--base 0] [--expect-batched]

use hipfire_arch_maple::bundle::load_maple_from_hfq;
use hipfire_arch_maple::forward::{
    decode_step_device, forward_batch_device, forward_lane_rows, lane_batched_admitted,
};
use hipfire_runtime::hfq::HfqFile;
use hipfire_runtime::llama::KvCache;
use rdna_compute::{DType, Gpu};
use std::path::Path;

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

fn bytes(gpu: &Gpu, t: &rdna_compute::GpuTensor, n: usize) -> Vec<u8> {
    let mut out = vec![0u8; n];
    gpu.memcpy_dtoh_auto(&mut out, &t.buf).expect("dtoh");
    out
}

fn main() {
    let argv: Vec<String> = std::env::args().collect();
    let arg = |name: &str| {
        argv.iter()
            .position(|a| a == name)
            .map(|i| argv[i + 1].clone())
    };
    let model = arg("--model").expect("--model <maple .mq2lloydu>");
    let steps: usize = arg("--steps").map_or(32, |s| s.parse().expect("--steps"));
    let row_sets: Vec<usize> = arg("--rows")
        .unwrap_or_else(|| "2,3,4,5,6,7,8".into())
        .split(',')
        .map(|s| s.parse().expect("--rows"))
        .collect();

    let mut gpu = Gpu::init().expect("gpu init");
    let mut hfq = HfqFile::open(Path::new(&model)).expect("open model");
    assert_eq!(hfq.arch_id, 15, "expected arch_id 15");
    let kv_mode = arg("--kv").unwrap_or_default();
    let control = argv.iter().any(|a| a == "--control");
    let poison = |gpu: &mut Gpu, kv: &KvCache| {
        for t in kv
            .k_gpu
            .iter()
            .chain(&kv.v_gpu)
            .chain(&kv.k_scales)
            .chain(&kv.v_scales)
        {
            gpu.hip.memset(&t.buf, 0xFF, t.buf.size()).expect("poison");
        }
    };
    let max_seq: usize = arg("--max-seq").map_or(512, |s| s.parse().expect("--max-seq"));
    let base: usize = arg("--base").map_or(0, |s| s.parse().expect("--base"));
    let expect_batched = argv.iter().any(|a| a == "--expect-batched");
    let mut b = load_maple_from_hfq(&mut hfq, &mut gpu, max_seq, &kv_mode).expect("load maple");
    println!("control {control} kv_mode {kv_mode:?}");
    let vocab = b.config.vocab_size;
    println!(
        "arch {} head {:?} kv {} vocab {vocab} steps {steps}",
        gpu.arch,
        b.weights.lm_head.gpu_dtype,
        if b.state.kv.quant_q8 { "q8" } else { "bf16" }
    );

    let mut differ = 0usize;
    let gfx1151 = gpu.arch_caps.is_gfx1151();
    for &rows in &row_sets {
        let batched = lane_batched_admitted(&b.weights, rows, gfx1151);
        println!(
            "rows {rows}: trunk {}",
            if batched { "batched" } else { "per-row" }
        );
        if expect_batched {
            // The batched trunk is admitted only on gfx1151 (the arch with the
            // bitwise receipt); --expect-batched therefore also proves the arch.
            let want =
                gfx1151 && (2..=hipfire_arch_maple::batch::MAPLE_LANE_MAX_ROWS).contains(&rows);
            assert_eq!(batched, want, "rows {rows}: batched trunk admission");
        }
        let mut a: Vec<KvCache> = (0..rows).map(|_| lane_kv(&mut gpu, &b.state.kv)).collect();
        let mut s: Vec<KvCache> = (0..rows).map(|_| lane_kv(&mut gpu, &b.state.kv)).collect();
        let mut at = vec![0usize; rows];
        let mut next = vec![0u32; rows];
        // Prompt r: 7 + 5 r pseudo-random ids, run by the one-row decode into
        // both lane KVs (A after its junk prompt).
        let junk: Vec<u32> = (0..64).map(|i| 2000 + i * 131).collect();
        for kv in a.iter_mut() {
            std::mem::swap(&mut b.state.kv, kv);
            for (i, &t) in junk.iter().enumerate() {
                decode_step_device(&b.config, &b.weights, &mut b.state, &mut gpu, t, i as u32)
                    .expect("junk row");
            }
            std::mem::swap(&mut b.state.kv, kv);
        }
        for kv in a.iter() {
            poison(&mut gpu, kv);
        }
        for r in 0..rows {
            let mut x = 0x9E37_79B9u32.wrapping_mul(r as u32 + 1);
            let prompt: Vec<u32> = (0..base + 7 + 5 * r)
                .map(|_| {
                    x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    1000 + x % 50_000
                })
                .collect();
            for kv in [&mut a[r], &mut s[r]] {
                std::mem::swap(&mut b.state.kv, kv);
                for (i, &t) in prompt.iter().enumerate() {
                    decode_step_device(&b.config, &b.weights, &mut b.state, &mut gpu, t, i as u32)
                        .expect("prompt row");
                }
                std::mem::swap(&mut b.state.kv, kv);
            }
            at[r] = prompt.len();
            next[r] = argmax(&gpu.download_f32(&b.state.logits).expect("logits"));
        }
        if control {
            for kv in a.iter() {
                poison(&mut gpu, kv);
            }
        }
        let shared = gpu.zeros(&[rows * vocab], DType::F32).expect("lane logits");
        let mut row_differ = 0usize;
        for _ in 0..steps {
            let kvs: Vec<(&KvCache, usize)> = a.iter().zip(&at).map(|(kv, &p)| (kv, p)).collect();
            forward_lane_rows(
                &b.config, &b.weights, &b.state, &mut gpu, &next, &kvs, &shared,
            )
            .expect("lane rows");
            let got = gpu.download_f32(&shared).expect("lane logits");
            for r in 0..rows {
                std::mem::swap(&mut b.state.kv, &mut s[r]);
                decode_step_device(
                    &b.config,
                    &b.weights,
                    &mut b.state,
                    &mut gpu,
                    next[r],
                    at[r] as u32,
                )
                .expect("one-row decode");
                std::mem::swap(&mut b.state.kv, &mut s[r]);
                let want = gpu.download_f32(&b.state.logits).expect("logits");
                let row = &got[r * vocab..(r + 1) * vocab];
                row_differ += row
                    .iter()
                    .zip(&want[..vocab])
                    .filter(|(x, y)| x.to_bits() != y.to_bits())
                    .count();
                next[r] = argmax(&want[..vocab]);
                at[r] += 1;
            }
        }
        let row_bytes = if b.state.kv.quant_q8 {
            b.state.kv.n_kv_heads * (b.state.kv.head_dim / 32) * 34
        } else {
            b.state.kv.kv_dim * 2
        };
        let mut kv_differ = 0usize;
        for r in 0..rows {
            let n = at[r] * row_bytes;
            for (x, y) in a[r]
                .k_gpu
                .iter()
                .chain(&a[r].v_gpu)
                .zip(s[r].k_gpu.iter().chain(&s[r].v_gpu))
            {
                kv_differ += bytes(&gpu, x, n)
                    .iter()
                    .zip(bytes(&gpu, y, n))
                    .filter(|(p, q)| **p != *q)
                    .count();
            }
        }
        println!(
            "rows {rows}: {} logit words, {row_differ} differ; KV bytes differ {kv_differ}",
            steps * rows * vocab
        );
        differ += row_differ + kv_differ;
        let _ = gpu.free_tensor(shared);
        for kv in a.into_iter().chain(s) {
            let _ = kv.free_gpu(&mut gpu);
        }
    }
    // Cold resident prefill: a 40-row prompt after the KV clear, and after a
    // 200-row junk prompt with only the position reset.
    let junk: Vec<u32> = (0..200).map(|i| 3000 + i * 97).collect();
    let prompt: Vec<u32> = (0..40).map(|i| 1000 + i * 37).collect();
    let mut prefill = |clear: bool| {
        forward_batch_device(
            &b.config,
            &b.weights,
            &mut b.state,
            &mut gpu,
            &junk,
            0,
            true,
        )
        .expect("junk prefill");
        if clear {
            b.state.reset(&mut gpu).expect("reset");
        } else {
            b.state.n_tokens = 0;
            poison(&mut gpu, &b.state.kv);
        }
        forward_batch_device(
            &b.config,
            &b.weights,
            &mut b.state,
            &mut gpu,
            &prompt,
            0,
            true,
        )
        .expect("prefill");
        let mut out = gpu.download_f32(&b.state.logits).expect("logits");
        // 8 greedy decode rows on the resident state after the cold prefill.
        for p in 0..8 {
            let t = argmax(&out[out.len() - vocab..]);
            decode_step_device(
                &b.config,
                &b.weights,
                &mut b.state,
                &mut gpu,
                t,
                (prompt.len() + p) as u32,
            )
            .expect("cold decode");
            out.extend(gpu.download_f32(&b.state.logits).expect("logits"));
        }
        out
    };
    let (cleared, stale) = (prefill(true), prefill(false));
    let cold_differ = cleared
        .iter()
        .zip(&stale)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count();
    println!(
        "cold prefill over stale KV: {} logit words, {cold_differ} differ",
        cleared.len()
    );
    differ += cold_differ;
    println!("{}", if differ == 0 { "PASS: bitwise" } else { "FAIL" });
    std::process::exit(i32::from(differ != 0));
}
