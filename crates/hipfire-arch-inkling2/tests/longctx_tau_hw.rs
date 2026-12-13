// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Real-model full-attention τ gate on a reduced floor (LONGCTX-PLAN §5.1
//! item 1): the typed-XTS artifact with `log_floor` 3 and `log_alpha` 1.0 (τ
//! up to ~2 within eight tokens, so a dropped or misplaced τ moves logits far
//! past the Gate-3b bars), against the CPU cached decode with the same config.
//!
//! Arms, each over positions 0..8 from a reset state:
//! * scalar eager (`forward_token_gpu`: CPU τ into the clip epilogue);
//! * blocked one-row eager (`forward_decode_gpu`: the fused producer's table);
//! * blocked prefill of the whole prompt in one block straddling the floor
//!   (`PrefillLogits::Rows`);
//! * the served product route (graph, or PM4 under the redline env): the
//!   frozen body reading the device position; bitwise equal to the one-row
//!   eager arm at every position.
//! Planted fault: the same GPU load built at the stock floor (τ omitted) must
//! fail the bars at some position past the reduced floor.
//!
//!   INKLING2_MQ4=... cargo test -p hipfire-arch-inkling2 --release --test longctx_tau_hw -- --ignored --nocapture --test-threads=1
//!   (PM4: plus HIPFIRE_REPLAY_BACKEND=redline HIPFIRE_REPLAY_TRANSPORT=pm4; gfx1151 graph: HIPFIRE_REPLAY_BACKEND=hip)

use hipfire_arch_inkling2::arch_model::{Inkling2Bundle, Inkling2State};
use hipfire_arch_inkling2::config::Inkling2Config;
use hipfire_arch_inkling2::forward::{forward_token_cached, lm_head_logits, CpuDecodeState};
use hipfire_arch_inkling2::gpu::upload;
use hipfire_arch_inkling2::weights::Inkling2Weights;
use hipfire_arch_inkling2::{
    forward_decode_gpu, forward_plain_ar_gpu, forward_prefill_gpu, forward_token_gpu,
    prefill_supported, release_decode_graph, serve_stats, PrefillLogits,
};
use hipfire_runtime::arch_model::ArchModel;
use hipfire_runtime::hfq::HfqFile;
use rdna_compute::Gpu;

const TOKENS: [u32; 8] = [5000, 12345, 777, 31274, 42, 9001, 123, 64000];
const FLOOR: usize = 3;
const ALPHA: f32 = 1.0;
const R_MIN: f32 = 0.99;

fn open() -> (Inkling2Config, Inkling2Weights) {
    let art = std::env::var("INKLING2_MQ4").expect("set INKLING2_MQ4");
    let hfq = HfqFile::open(std::path::Path::new(&art)).expect("open artifact");
    let cfg = Inkling2Config::from_metadata_json(&hfq.metadata_json).expect("config");
    let weights = Inkling2Weights::load(&hfq, &cfg).expect("weights");
    (cfg, weights)
}

fn small(mut cfg: Inkling2Config) -> Inkling2Config {
    cfg.log_floor = FLOOR;
    cfg.log_alpha = ALPHA;
    cfg
}

fn cpu_ref(cfg: &Inkling2Config, weights: &Inkling2Weights) -> Vec<Vec<f32>> {
    let (_, emb) = weights.f32("model.llm.embed.weight").expect("embed");
    let e = cfg.n_embd;
    let mut st = CpuDecodeState::new(cfg, 16).expect("cpu state");
    TOKENS
        .iter()
        .enumerate()
        .map(|(pos, &t)| {
            let x = &emb[t as usize * e..(t as usize + 1) * e];
            let h = forward_token_cached(weights, cfg, &mut st, x, pos).expect("cpu forward");
            lm_head_logits(weights, cfg, &h).expect("cpu logits")[..cfg.unpadded_vocab_size]
                .to_vec()
        })
        .collect()
}

fn pearson(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len() as f64;
    let ma = a.iter().map(|&v| v as f64).sum::<f64>() / n;
    let mb = b.iter().map(|&v| v as f64).sum::<f64>() / n;
    let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        let (dx, dy) = (*x as f64 - ma, *y as f64 - mb);
        sxy += dx * dy;
        sxx += dx * dx;
        syy += dy * dy;
    }
    (sxy / (sxx * syy).sqrt()) as f32
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap()
        .0
}

/// CPU top-1 minus top-2 logit, and the top-2 index.
fn margin(v: &[f32]) -> (f32, usize) {
    let a = argmax(v);
    let (i2, v2) = v
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != a)
        .max_by(|x, y| x.1.partial_cmp(y.1).unwrap())
        .unwrap();
    (v[a] - v2, i2)
}

/// Argmax must match where the CPU top-1 margin is at least this many logits
/// (the Gate-3b "high-margin witness" rule); below it the GPU pick must be the
/// CPU top-1 or top-2.
const MARGIN_MIN: f32 = 1.0;

/// Bars per position; returns the failures.
fn judge(label: &str, got: &[Vec<f32>], want: &[Vec<f32>]) -> Vec<String> {
    let mut fails = Vec::new();
    for (pos, (g, w)) in got.iter().zip(want).enumerate() {
        let r = pearson(g, w);
        let (a, b) = (argmax(g), argmax(w));
        let (m, second) = margin(w);
        let max_d = g
            .iter()
            .zip(w)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "{label}: pos {pos}: r={r:.7} argmax gpu={a} cpu={b} cpu-margin={m:.3} max|d|={max_d:.3e}"
        );
        if a != b && (m >= MARGIN_MIN || a != second) {
            fails.push(format!(
                "{label} pos {pos}: argmax {a} vs {b} (margin {m:.3})"
            ));
        }
        if r < R_MIN {
            fails.push(format!("{label} pos {pos}: r {r}"));
        }
    }
    fails
}

fn reset(b: &mut Inkling2Bundle, gpu: &mut Gpu) {
    b.gpu_state
        .as_mut()
        .unwrap()
        .reset_session_state(gpu)
        .expect("reset");
    b.state.seq_pos = 0;
}

fn bundle(cfg: Inkling2Config, weights: Inkling2Weights, gpu: &mut Gpu) -> Inkling2Bundle {
    let (gw, gs) = upload(
        &weights,
        &cfg,
        gpu,
        64,
        hipfire_arch_inkling2::Inkling2KvCodec::F16,
    )
    .expect("upload");
    Inkling2Bundle {
        config: cfg,
        weights,
        state: Inkling2State { seq_pos: 0 },
        eos_tok: 200006,
        gpu_weights: Some(gw),
        gpu_state: Some(gs),
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
#[ignore = "needs the typed-XTS artifact + gfx1201 / gfx1100 / gfx1151; CPU reference"]
fn small_floor_tau_all_routes_match_cpu() {
    let (cfg0, weights) = open();
    let cfg = small(cfg0);
    let want = cpu_ref(&cfg, &weights);
    let mut gpu = Gpu::init().expect("gpu");
    let mut b = bundle(cfg, weights, &mut gpu);
    let mut fails = Vec::new();

    let scalar: Vec<Vec<f32>> = TOKENS
        .iter()
        .enumerate()
        .map(|(p, &t)| forward_token_gpu(&mut b, &mut gpu, t, p).expect("scalar"))
        .collect();
    fails.extend(judge("scalar", &scalar, &want));

    let blocked = prefill_supported(&b, &gpu);
    let mut eager1 = Vec::new();
    if blocked {
        reset(&mut b, &mut gpu);
        eager1 = TOKENS
            .iter()
            .enumerate()
            .map(|(p, &t)| forward_decode_gpu(&mut b, &mut gpu, t, p).expect("one-row"))
            .collect();
        fails.extend(judge("one-row", &eager1, &want));

        reset(&mut b, &mut gpu);
        let mut rows: Vec<Vec<f32>> = Vec::new();
        let mut sink = |_p: usize, l: &[f32]| -> Result<(), String> {
            rows.push(l.to_vec());
            Ok(())
        };
        forward_prefill_gpu(
            &mut b,
            &mut gpu,
            &TOKENS,
            0,
            PrefillLogits::Rows {
                from: 0,
                sink: &mut sink,
            },
        )
        .expect("prefill");
        assert_eq!(rows.len(), TOKENS.len());
        fails.extend(judge("prefill-block", &rows, &want));

        // Served product route (graph / PM4 per env) vs one-row eager, bitwise.
        reset(&mut b, &mut gpu);
        for (p, &t) in TOKENS.iter().enumerate() {
            let mut l = Vec::new();
            forward_plain_ar_gpu(&mut b, &mut gpu, t, p, &mut l).expect("served");
            let route = serve_stats(&b).and_then(|s| s.last_route);
            eprintln!("served pos {p}: {route:?}");
            if bits(&l) != bits(&eager1[p]) {
                fails.push(format!(
                    "served pos {p} ({route:?}) differs from one-row eager"
                ));
            }
        }
        if let Some(s) = serve_stats(&b) {
            eprintln!("served counts: {:?}", s.counts);
        }
        release_decode_graph(&mut b, &mut gpu);
    } else {
        eprintln!("blocked body unsupported on this load: scalar arm only");
    }
    Box::new(b).free_gpu(&mut gpu);
    assert!(fails.is_empty(), "{}", fails.join("; "));
    eprintln!("small-floor τ: PASS");
}

/// Planted fault: the GPU at the stock floor (τ omitted below 8192) against
/// the reduced-floor CPU reference must fail.
#[test]
#[ignore = "needs the typed-XTS artifact + a card; CPU reference"]
fn small_floor_tau_omitted_is_caught() {
    let (cfg0, weights) = open();
    let want = cpu_ref(&small(cfg0.clone()), &weights);
    let mut gpu = Gpu::init().expect("gpu");
    let mut b = bundle(cfg0, weights, &mut gpu);
    let got: Vec<Vec<f32>> = TOKENS
        .iter()
        .enumerate()
        .map(|(p, &t)| forward_token_gpu(&mut b, &mut gpu, t, p).expect("scalar"))
        .collect();
    Box::new(b).free_gpu(&mut gpu);
    let fails = judge("planted-no-tau", &got, &want);
    assert!(!fails.is_empty(), "omitting τ was not caught by the bars");
    eprintln!("planted τ omission caught: {fails:?}");
}
