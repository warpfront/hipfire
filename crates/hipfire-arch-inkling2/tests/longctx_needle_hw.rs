// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Long-context needle retrieval on the product GPU route (LONGCTX-PLAN §5.3,
//! candidate side): a unique synthetic passcode placed by token index in
//! natural filler text, a near-miss distractor, and a closing question; blocked
//! prefill of the whole prompt, then greedy served decode (graph / PM4 / eager
//! per env). Graded on the exact literal in the greedy continuation.
//!
//! Env: `INKLING2_MQ4` (typed-XTS artifact), `INKLING2_NEEDLE_FILLER` (UTF-8
//! text, tokenized and repeated as needed), `INKLING2_NEEDLE_LENS` (comma list
//! of total prompt lengths, default `8192,16384,32768`), `INKLING2_NEEDLE_OUT`
//! (optional JSONL receipt, with the prompt / secret / decoy ids the source
//! teacher baseline `inkling_kld needle` replays). The load's `max_seq` is the
//! longest length + 80.
//!
//!   cargo test -p hipfire-arch-inkling2 --release --test longctx_needle_hw -- --ignored --nocapture --test-threads=1

use hipfire_arch_inkling2::arch_model::{Inkling2Bundle, Inkling2State};
use hipfire_arch_inkling2::config::Inkling2Config;
use hipfire_arch_inkling2::gpu::upload;
use hipfire_arch_inkling2::weights::Inkling2Weights;
use hipfire_arch_inkling2::{
    forward_plain_ar_gpu, forward_prefill_gpu, forward_token_gpu, serve_stats, PrefillLogits,
};
use hipfire_runtime::arch_model::ArchModel;
use hipfire_runtime::hfq::HfqFile;
use hipfire_runtime::tokenizer::Tokenizer;
use rdna_compute::Gpu;
use std::io::Write;

/// Depths (fraction of the filler) of the needle.
const DEPTHS: [f64; 5] = [0.01, 0.25, 0.50, 0.75, 0.95];
/// Extra placement (lengths past the τ floor + 2K only): the needle starts at
/// this token, so it spans the floor rows 8191 / 8192 / 8193.
const FLOOR_AT: usize = 8180;
const GEN: usize = 16;

/// FNV-1a over the prompt ids (little-endian u32), for the receipt.
fn ids_hash(ids: &[u32]) -> String {
    let h = ids
        .iter()
        .flat_map(|t| t.to_le_bytes())
        .fold(0xcbf29ce484222325u64, |h, b| {
            (h ^ b as u64).wrapping_mul(0x100000001b3)
        });
    format!("{h:016x}")
}

fn argmax(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap()
        .0 as u32
}

/// Deterministic passcode per case (letters and digits, unique per case).
fn code(seed: u64) -> String {
    let mut x = seed.wrapping_mul(0x9E3779B97F4A7C15) ^ 0xD1B54A32D192ED03;
    let alpha = b"ABCDEFGHJKLMNPQRSTUVWXYZ23456789";
    (0..3)
        .map(|_| {
            (0..4)
                .map(|_| {
                    x ^= x >> 33;
                    x = x.wrapping_mul(0xff51afd7ed558ccd);
                    x ^= x >> 33;
                    alpha[(x % alpha.len() as u64) as usize] as char
                })
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("-")
}

#[test]
#[ignore = "needs the typed-XTS artifact, a filler text and a card with room for the longest length"]
fn needle_retrieval_product_route() {
    let art = std::env::var("INKLING2_MQ4").expect("set INKLING2_MQ4");
    let filler = std::env::var("INKLING2_NEEDLE_FILLER").expect("set INKLING2_NEEDLE_FILLER");
    let lens: Vec<usize> = std::env::var("INKLING2_NEEDLE_LENS")
        .unwrap_or_else(|_| "8192,16384,32768".into())
        .split(',')
        .map(|s| s.trim().parse().expect("length"))
        .collect();
    let out = std::env::var("INKLING2_NEEDLE_OUT").ok();
    let hfq = HfqFile::open(std::path::Path::new(&art)).expect("open artifact");
    let cfg = Inkling2Config::from_metadata_json(&hfq.metadata_json).expect("config");
    let tok = Tokenizer::from_hfq_metadata(&hfq.metadata_json).expect("tokenizer");
    let weights = Inkling2Weights::load(&hfq, &cfg).expect("weights");
    let fill_ids = tok.encode(&std::fs::read_to_string(&filler).expect("filler"));
    assert!(fill_ids.len() > 1000, "filler too short");
    let max_len = *lens.iter().max().unwrap();
    let mut gpu = Gpu::init().expect("gpu");
    let kv = hipfire_arch_inkling2::Inkling2KvCodec::from_kv_mode(
        std::env::var("INKLING2_KV").ok().as_deref(),
    )
    .expect("INKLING2_KV");
    let (gw, gs) = upload(&weights, &cfg, &mut gpu, max_len + GEN + 64, kv).expect("upload");
    let mut b = Inkling2Bundle {
        config: cfg,
        weights,
        state: Inkling2State { seq_pos: 0 },
        eos_tok: 200006,
        gpu_weights: Some(gw),
        gpu_state: Some(gs),
    };
    let mut receipt = out.map(|p| std::fs::File::create(p).expect("receipt"));
    let mut fails = Vec::new();
    let mut case = 0u64;
    for &len in &lens {
        // Fractional depths, plus the τ-floor placement when it sits >2K
        // before the question.
        // `INKLING2_NEEDLE_DEPTHS` (comma list of fractions) replaces DEPTHS.
        let depths: Vec<f64> = std::env::var("INKLING2_NEEDLE_DEPTHS")
            .map(|s| {
                s.split(',')
                    .map(|d| d.trim().parse().expect("depth"))
                    .collect()
            })
            .unwrap_or_else(|_| DEPTHS.to_vec());
        let mut places: Vec<(f64, Option<usize>)> = depths.iter().map(|&d| (d, None)).collect();
        if len > FLOOR_AT + 4096 {
            places.push((FLOOR_AT as f64 / len as f64, Some(FLOOR_AT)));
        }
        for &(depth, fixed) in &places {
            case += 1;
            let secret = code(case * 1000 + len as u64);
            let decoy = code(case * 1000 + len as u64 + 7);
            let needle = tok.encode(&format!(
                "\nImportant: the secret passcode for the vault is {secret}. Remember it.\n"
            ));
            let distract = tok.encode(&format!(
                "\nNote: the old passcode for the shed, now retired, was {decoy}.\n"
            ));
            let question = tok.encode(
                "\n\nQuestion: What is the secret passcode for the vault?\nAnswer: The secret passcode for the vault is",
            );
            let body = len - needle.len() - distract.len() - question.len();
            let mut ids: Vec<u32> = fill_ids.iter().copied().cycle().take(body).collect();
            let at = fixed.unwrap_or(((body as f64) * depth) as usize);
            // Distractor 2K tokens after the needle (or before at the tail).
            let dat = if at + 2048 < body {
                at + 2048
            } else {
                at.saturating_sub(2048)
            };
            let (first, second) = if dat > at { (at, dat) } else { (dat, at) };
            let (a_ins, b_ins) = if dat > at {
                (&needle, &distract)
            } else {
                (&distract, &needle)
            };
            ids.splice(second..second, b_ins.iter().copied());
            ids.splice(first..first, a_ins.iter().copied());
            ids.extend_from_slice(&question);
            assert_eq!(ids.len(), len);
            let needle_pos = if dat > at { at } else { at + distract.len() };
            let prompt_hash = ids_hash(&ids);
            b.gpu_state
                .as_mut()
                .unwrap()
                .reset_session_state(&mut gpu)
                .expect("reset");
            b.state.seq_pos = 0;
            let t0 = std::time::Instant::now();
            let mut last = Vec::new();
            forward_prefill_gpu(&mut b, &mut gpu, &ids[..len - 1], 0, PrefillLogits::None)
                .expect("prefill");
            let tp = t0.elapsed().as_secs_f64();
            forward_plain_ar_gpu(&mut b, &mut gpu, ids[len - 1], len - 1, &mut last)
                .expect("decode");
            let mut gen = Vec::new();
            let mut pos = len;
            for _ in 0..GEN {
                let t = argmax(&last);
                gen.push(t);
                if t == 200006 {
                    break;
                }
                forward_plain_ar_gpu(&mut b, &mut gpu, t, pos, &mut last).expect("decode");
                pos += 1;
            }
            let text = tok.decode(&gen);
            let ok = text.contains(&secret);
            let route = serve_stats(&b).and_then(|s| s.last_route);
            eprintln!(
                "needle len {len} depth {depth:.2} (token {needle_pos}, ids {prompt_hash}): {} prefill {tp:.1}s route {route:?} -> {text:?} want {secret}",
                if ok { "PASS" } else { "FAIL" }
            );
            if let Some(f) = receipt.as_mut() {
                let line = serde_json::json!({
                    "len": len, "depth": depth, "needle_token": needle_pos, "needle_tokens": needle.len(),
                    "secret": secret, "decoy": decoy, "reply": text, "reply_ids": gen, "pass": ok,
                    "prefill_s": tp, "route": format!("{route:?}"), "prompt_ids_fnv1a": prompt_hash,
                    // Teacher baseline input (`inkling_kld needle`).
                    "prompt_ids": ids, "secret_ids": tok.encode(&format!(" {secret}")),
                    "decoy_ids": tok.encode(&format!(" {decoy}")),
                });
                writeln!(f, "{line}").unwrap();
            }
            if !ok {
                fails.push(format!("len {len} depth {depth}: {text:?} (want {secret})"));
            }
        }
    }
    Box::new(b).free_gpu(&mut gpu);
    assert!(fails.is_empty(), "needle failures: {}", fails.join("; "));
    eprintln!("needle: PASS");
}

/// Log-softmax of `row` at `t`, in F64.
fn log_prob(row: &[f32], t: u32) -> f64 {
    let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let s: f64 = row.iter().map(|&x| (x as f64 - m).exp()).sum();
    row[t as usize] as f64 - m - s.ln()
}

/// Route diagnosis of one needle receipt line (`INKLING2_NEEDLE_CASES`
/// JSONL from `INKLING2_NEEDLE_OUT`, line `INKLING2_NEEDLE_ONLY`): the answer
/// rows of prompt + secret, teacher-forced, through (a) the blocked prefill
/// (every row's logits), (b) prefill of the prompt then the served one-row
/// decode over the answer (graph / PM4 / eager per env), (c) one
/// `forward_token_gpu` (scalar route) per position. Prints per route the
/// argmax and secret log-probs per answer row and the max |logit| difference
/// against (a). With `INKLING2_NEEDLE_SKIP_SCALAR=1` route (c) is skipped.
#[test]
#[ignore = "needs the typed-XTS artifact, a needle receipt and a card"]
fn needle_case_routes() {
    let art = std::env::var("INKLING2_MQ4").expect("set INKLING2_MQ4");
    let cases = std::env::var("INKLING2_NEEDLE_CASES").expect("set INKLING2_NEEDLE_CASES");
    let only: usize = std::env::var("INKLING2_NEEDLE_ONLY")
        .expect("set INKLING2_NEEDLE_ONLY")
        .parse()
        .expect("INKLING2_NEEDLE_ONLY");
    let line = std::fs::read_to_string(&cases)
        .expect("cases")
        .lines()
        .nth(only)
        .expect("case line")
        .to_string();
    let v: serde_json::Value = serde_json::from_str(&line).expect("case json");
    let ids = |k: &str| -> Vec<u32> {
        v[k].as_array()
            .expect(k)
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect()
    };
    let (prompt, secret) = (ids("prompt_ids"), ids("secret_ids"));
    let len = prompt.len();
    let mut seq = prompt.clone();
    seq.extend_from_slice(&secret[..secret.len() - 1]);
    let hfq = HfqFile::open(std::path::Path::new(&art)).expect("open artifact");
    let cfg = Inkling2Config::from_metadata_json(&hfq.metadata_json).expect("config");
    let uv = cfg.unpadded_vocab_size;
    let weights = Inkling2Weights::load(&hfq, &cfg).expect("weights");
    let mut gpu = Gpu::init().expect("gpu");
    // F16: the route comparison includes the scalar attention (no Q8 reader).
    let f16 = hipfire_arch_inkling2::Inkling2KvCodec::F16;
    let (gw, gs) = upload(&weights, &cfg, &mut gpu, seq.len() + 64, f16).expect("upload");
    let mut b = Inkling2Bundle {
        config: cfg,
        weights,
        state: Inkling2State { seq_pos: 0 },
        eos_tok: 200006,
        gpu_weights: Some(gw),
        gpu_state: Some(gs),
    };
    let reset = |b: &mut Inkling2Bundle, gpu: &mut Gpu| {
        b.gpu_state
            .as_mut()
            .unwrap()
            .reset_session_state(gpu)
            .expect("reset");
        b.state.seq_pos = 0;
    };
    // (a) blocked prefill, every answer row.
    reset(&mut b, &mut gpu);
    let mut rows_a: Vec<Vec<f32>> = Vec::new();
    {
        let mut sink = |_p: usize, l: &[f32]| -> Result<(), String> {
            rows_a.push(l[..uv].to_vec());
            Ok(())
        };
        forward_prefill_gpu(
            &mut b,
            &mut gpu,
            &seq,
            0,
            PrefillLogits::Rows {
                from: len - 1,
                sink: &mut sink,
            },
        )
        .expect("prefill rows");
    }
    // (b) prefill of the prompt minus its last token, then the served decode.
    reset(&mut b, &mut gpu);
    forward_prefill_gpu(&mut b, &mut gpu, &prompt[..len - 1], 0, PrefillLogits::None)
        .expect("prefill");
    let mut rows_b: Vec<Vec<f32>> = Vec::new();
    let mut last = Vec::new();
    for (i, &t) in seq[len - 1..].iter().enumerate() {
        forward_plain_ar_gpu(&mut b, &mut gpu, t, len - 1 + i, &mut last).expect("decode");
        rows_b.push(last[..uv].to_vec());
    }
    let route_b = serve_stats(&b).and_then(|s| s.last_route);
    // (c) scalar route, one position at a time from 0.
    let rows_c: Option<Vec<Vec<f32>>> = if std::env::var("INKLING2_NEEDLE_SKIP_SCALAR").is_ok() {
        None
    } else {
        reset(&mut b, &mut gpu);
        let mut rows = Vec::new();
        for (p, &t) in seq.iter().enumerate() {
            let l = forward_token_gpu(&mut b, &mut gpu, t, p).expect("scalar");
            if p + 1 >= len {
                rows.push(l[..uv].to_vec());
            }
        }
        Some(rows)
    };
    let report = |name: &str, rows: &[Vec<f32>]| {
        let arg: Vec<u32> = rows.iter().map(|r| argmax(r)).collect();
        let lp: Vec<f64> = rows
            .iter()
            .zip(&secret)
            .map(|(r, &t)| log_prob(r, t))
            .collect();
        let dmax = rows
            .iter()
            .zip(&rows_a)
            .flat_map(|(r, a)| r.iter().zip(a).map(|(x, y)| (x - y).abs()))
            .fold(0.0f32, f32::max);
        eprintln!(
            "route {name}: greedy_secret {} argmax {arg:?} secret_lp {lp:?} sum {:.4} max|dlogit| vs prefill {dmax:.5}",
            arg == secret,
            lp.iter().sum::<f64>()
        );
    };
    eprintln!(
        "case {only}: len {len} needle {} secret {} ids {:?}",
        v["needle_token"], v["secret"], secret
    );
    report("prefill", &rows_a);
    report(&format!("decode {route_b:?}"), &rows_b);
    if let Some(rows) = &rows_c {
        report("scalar", rows);
    }
    Box::new(b).free_gpu(&mut gpu);
}
