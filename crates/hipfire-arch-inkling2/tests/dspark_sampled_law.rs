// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Law test of the sampled rejection verify on the explicit Inkling DSpark
//! route (design veto rule 3), at the driver level on any GPU.
//!
//! The REAL `DsparkDrafter` (committed binding) and the REAL
//! `InklingSpecTarget` run over a synthetic history-dependent language: the
//! target's logits are a fixed function of the last two tokens (so a wrong
//! penalty history is visible), the draft is a Markov chain over its own
//! proposals that is only partly aligned with the target (so windows reject
//! and accept). What is exercised is everything the route adds for temp>0:
//! `q` rows from the draft's logits under the request policy, the lazy `p`
//! rows from the target's logits under `apply_logit_policy_cpu` semantics and
//! the penalty history `prompt ‖ emitted ‖ proposals`, the residual draw, the
//! bonus from `p_K`, the first token from the prefill row, EOS handling.
//!
//! Claim (law-equivalence, NOT seed-equivalence): the distribution of the
//! first 1, 2 and 3 emitted tokens of the speculative stream equals AR's.
//!
//! Pre-declared bar, fixed before any run. With `N` requests per arm and a
//! support of at most `S_n = K^n` sequences of length `n` (`K` = top-k), the
//! expected total-variation distance between an empirical law of `N` draws
//! and the exact law is at most `E_n = 0.5 * sqrt(2 * S_n / (pi * N))`. The
//! bar of an exact-law comparison is `3 * E_n`; the bar of a two-sample
//! comparison (two empirical laws) is `3 * sqrt(2) * E_n`. A planted
//! wrong-history control (the pending seed dropped from the history the driver
//! is handed) must EXCEED the exact-law bar on at least one order, or the test
//! has no power and fails. Seeded requests must replay exactly.
//!
//! ```sh
//! cargo test --release -p hipfire-arch-inkling2 --test dspark_sampled_law -- --ignored --nocapture
//! ```

use hipfire_arch_inkling2::dspark_body::TAP_ROW;
use hipfire_arch_inkling2::spec_target::{InklingSpecTarget, InklingTapForward};
use hipfire_runtime::dspark_core::{
    new_dspark_committed_drafter, DraftPick, DraftResult, DsparkCommittedBody, DsparkTapSchema,
};
use hipfire_runtime::sampler::{apply_logit_policy_cpu, sample_cpu};
use hipfire_runtime::spec::{MtpDrafter, PrefillOutcome, SpecRequestConfig};
use hipfire_runtime::spec_sampling::{naive_target_sampler, SampleSpec, SparseDist};
use rdna_compute::{Gpu, GpuTensor};
use std::collections::HashMap;

const V: usize = 256;
const EOS: u32 = 250;
const TOP_K: u32 = 4;
/// Draft proposals per window (the body's `proposal_capacity`).
const K: usize = 3;
/// Tokens whose joint law is compared.
const DEPTH: usize = 3;
const PROMPT: [u32; 6] = [7, 19, 33, 48, 101, 17];
/// Requests per arm.
const N: usize = 60_000;

fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Exp(1) field over `(salt, a, v)`.
fn field(salt: u64, a: u32, v: usize) -> f32 {
    let h = mix(salt.wrapping_mul(0x1000_0000_01B3) ^ ((a as u64) << 20) ^ v as u64);
    let u = (h >> 40) as f32 / (1u32 << 24) as f32;
    -(1.0 - u).max(1e-7).ln()
}

#[derive(Clone, Copy)]
struct Scenario {
    name: &'static str,
    temp: f32,
    top_p: f32,
    repeat_penalty: f32,
    repeat_window: usize,
    presence: f32,
    frequency: f32,
    eos_boost: f32,
}

impl Scenario {
    fn request(&self, seed: u64) -> SpecRequestConfig {
        SpecRequestConfig {
            temp: self.temp,
            top_p: self.top_p,
            top_k: Some(TOP_K),
            min_p: 0.0,
            rng_seed: seed,
            repeat_penalty: self.repeat_penalty,
            repeat_window: self.repeat_window,
            presence_penalty: self.presence,
            frequency_penalty: self.frequency,
            ..SpecRequestConfig::default()
        }
    }
}

const SCENARIOS: [Scenario; 3] = [
    Scenario {
        name: "plain temp 1.0 top-k 4",
        temp: 1.0,
        top_p: 1.0,
        repeat_penalty: 1.0,
        repeat_window: 0,
        presence: 0.0,
        frequency: 0.0,
        eos_boost: 0.0,
    },
    Scenario {
        name: "penalized (repeat 1.3, presence 1.5, frequency 0.5, window 8) top-p 0.95",
        temp: 0.9,
        top_p: 0.95,
        repeat_penalty: 1.3,
        repeat_window: 8,
        presence: 1.5,
        frequency: 0.5,
        eos_boost: 0.0,
    },
    Scenario {
        name: "EOS-heavy temp 1.2",
        temp: 1.2,
        top_p: 1.0,
        repeat_penalty: 1.0,
        repeat_window: 0,
        presence: 0.0,
        frequency: 0.0,
        eos_boost: 2.5,
    },
];

/// The language repeats itself: the previous token pulls its own next
/// occurrence, so a penalty history that misses a token is visible.
const REPEAT_PULL: f32 = 6.0;

/// The target's logits after `hist` (the whole conversation so far).
fn target_logits(hist: &[u32], eos_boost: f32) -> Vec<f32> {
    let prev = hist[hist.len() - 1];
    let prev2 = if hist.len() >= 2 {
        hist[hist.len() - 2]
    } else {
        0
    };
    (0..V)
        .map(|v| {
            field(1, prev, v)
                + 0.5 * field(2, prev2, v)
                + if v == prev as usize { REPEAT_PULL } else { 0.0 }
                + if v == EOS as usize { eos_boost } else { 0.0 }
        })
        .collect()
}

/// The draft's logits after its previous proposal `prev`: a Markov chain that
/// carries the target's dominant term and its own noise.
fn draft_logits(prev: u32, eos_boost: f32) -> Vec<f32> {
    (0..V)
        .map(|v| {
            0.8 * field(1, prev, v)
                + 0.4 * field(3, prev, v)
                + if v == prev as usize { REPEAT_PULL } else { 0.0 }
                + if v == EOS as usize {
                    0.8 * eos_boost
                } else {
                    0.0
                }
        })
        .collect()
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

/// The tap seam over the synthetic target.
struct FakeFwd {
    fed: Vec<u32>,
    last: Option<Vec<f32>>,
    eos_boost: f32,
}

impl InklingTapForward for FakeFwd {
    fn forward_row_taps(
        &mut self,
        _gpu: &mut Gpu,
        token: u32,
        position: usize,
        _taps: &GpuTensor,
    ) -> Result<u32, String> {
        self.fed.truncate(position);
        self.fed.push(token);
        let logits = target_logits(&self.fed, self.eos_boost);
        let pick = argmax(&logits);
        self.last = Some(logits);
        Ok(pick)
    }

    fn forward_row_taps_logits(
        &mut self,
        _gpu: &mut Gpu,
        token: u32,
        position: usize,
        _taps: &GpuTensor,
        logits: &mut Vec<f32>,
    ) -> Result<(), String> {
        self.fed.truncate(position);
        self.fed.push(token);
        *logits = target_logits(&self.fed, self.eos_boost);
        Ok(())
    }

    fn take_last_logits(&mut self) -> Option<Vec<f32>> {
        self.last.take()
    }

    fn reset_state(&mut self, _gpu: &mut Gpu) -> Result<(), String> {
        self.fed.clear();
        Ok(())
    }

    fn eos_token(&self) -> u32 {
        EOS
    }

    fn ctx_capacity(&self) -> usize {
        1 << 20
    }
}

/// A committed body with no weights: it tracks the committed length and
/// scores by the synthetic draft chain.
struct FakeBody {
    schema: DsparkTapSchema,
    len: usize,
    eos_boost: f32,
}

impl DsparkCommittedBody for FakeBody {
    fn tap_schema(&self) -> &DsparkTapSchema {
        &self.schema
    }
    fn block_size(&self) -> usize {
        K + 1
    }
    fn proposal_capacity(&self) -> usize {
        K
    }
    fn committed_len(&self) -> usize {
        self.len
    }
    fn position_capacity(&self) -> usize {
        1 << 20
    }
    fn ingest_committed(
        &mut self,
        _gpu: &mut Gpu,
        _taps: &GpuTensor,
        start: usize,
        rows: usize,
    ) -> Result<(), String> {
        assert_eq!(start, self.len, "ingest out of order");
        self.len += rows;
        Ok(())
    }
    fn truncate_committed(&mut self, _gpu: &mut Gpu, len: usize) -> Result<(), String> {
        self.len = len;
        Ok(())
    }
    fn draft_block(
        &mut self,
        _gpu: &mut Gpu,
        _seed: u32,
        _position: usize,
        _x_head: &GpuTensor,
    ) -> Result<(), String> {
        Ok(())
    }
    fn score_block_with(
        &mut self,
        _gpu: &mut Gpu,
        _x_head: &GpuTensor,
        seed: u32,
        k: usize,
        mut pick: Option<&mut DraftPick<'_>>,
    ) -> Result<DraftResult, String> {
        let mut tokens = Vec::with_capacity(k);
        let mut prev = seed;
        for step in 0..k {
            let mut row = draft_logits(prev, self.eos_boost);
            let token = match pick.as_mut() {
                Some(f) => f(step, &mut row)?,
                None => argmax(&row),
            };
            tokens.push(token);
            prev = token;
        }
        Ok(DraftResult {
            tokens,
            logits: Vec::new(),
            confidence: Vec::new(),
        })
    }
    fn reset(&mut self, _gpu: &mut Gpu) -> Result<(), String> {
        self.len = 0;
        Ok(())
    }
    fn free(self: Box<Self>, _gpu: &mut Gpu) {}
}

type Seq = Vec<u32>;
type Law = HashMap<Seq, f64>;

/// One speculative request: the first `DEPTH` emitted tokens (shorter after an
/// EOS). `wrong_history` is the planted control: the driver is handed an
/// `emitted` that lacks the pending seed.
fn spec_request(
    gpu: &mut Gpu,
    drafter: &mut impl MtpDrafter,
    target: &mut InklingSpecTarget<FakeFwd>,
    sc: &Scenario,
    seed: u64,
    wrong_history: bool,
) -> Seq {
    drafter.configure_request(sc.request(seed));
    let never = || false;
    let first = match drafter
        .mtp_prefill(gpu, target, &PROMPT, &PROMPT, 0, false, &never)
        .expect("prefill")
    {
        PrefillOutcome::Ready { first_token } => first_token,
        PrefillOutcome::Aborted => unreachable!("never aborted"),
    };
    let mut emitted = vec![first];
    let mut position = PROMPT.len();
    while emitted.len() < DEPTH && *emitted.last().unwrap() != EOS {
        let seed_tok = *emitted.last().unwrap();
        let history = if wrong_history {
            &emitted[..emitted.len() - 1]
        } else {
            &emitted[..]
        };
        let w = drafter
            .mtp_step(gpu, target, position, seed_tok, history, K, EOS, None)
            .expect("window");
        position += w.committed.len();
        emitted.extend_from_slice(&w.committed);
    }
    emitted.truncate(DEPTH);
    // Tokens after an EOS are not part of the stream.
    if let Some(i) = emitted.iter().position(|&t| t == EOS) {
        emitted.truncate(i + 1);
    }
    emitted
}

/// The AR sampler's request: `sample_cpu` over the whole conversation.
fn ar_request(sc: &Scenario) -> Seq {
    let cfg = naive_target_sampler(&sc.request(1));
    let mut conv: Vec<u32> = PROMPT.to_vec();
    let mut out = Vec::new();
    while out.len() < DEPTH {
        let mut logits = target_logits(&conv, sc.eos_boost);
        let t = sample_cpu(&mut logits, &conv, &cfg);
        conv.push(t);
        out.push(t);
        if t == EOS {
            break;
        }
    }
    out
}

/// The exact law of the first `DEPTH` tokens of AR, by enumeration of
/// `build_from_logits` over `apply_logit_policy_cpu` rows (the distribution
/// `sample_cpu` draws from).
fn ar_exact(sc: &Scenario) -> Law {
    let req = sc.request(1);
    let cfg = naive_target_sampler(&req);
    let spec = SampleSpec::cpu_ar(req.temp, req.top_p, req.top_k, req.min_p);
    let mut out = Law::new();
    fn rec(
        conv: &mut Vec<u32>,
        gen: &mut Vec<u32>,
        mass: f64,
        sc: &Scenario,
        cfg: &hipfire_runtime::sampler::SamplerConfig,
        spec: SampleSpec,
        out: &mut Law,
    ) {
        if gen.len() == DEPTH || gen.last() == Some(&EOS) {
            *out.entry(gen.clone()).or_insert(0.0) += mass;
            return;
        }
        let mut logits = target_logits(conv, sc.eos_boost);
        apply_logit_policy_cpu(&mut logits, conv, cfg);
        let mut p = SparseDist::default();
        let mut scratch = Vec::new();
        p.build_from_logits(&logits, spec, &mut scratch).unwrap();
        for &(t, pt) in p.entries() {
            conv.push(t);
            gen.push(t);
            rec(conv, gen, mass * f64::from(pt), sc, cfg, spec, out);
            gen.pop();
            conv.pop();
        }
    }
    let mut conv = PROMPT.to_vec();
    rec(&mut conv, &mut Vec::new(), 1.0, sc, &cfg, spec, &mut out);
    out
}

fn counts(seqs: &[Seq]) -> Law {
    let mut m = Law::new();
    for s in seqs {
        *m.entry(s.clone()).or_insert(0.0) += 1.0 / seqs.len() as f64;
    }
    m
}

/// Marginal law of the first `n` tokens (sequences that ended earlier keep
/// their own length).
fn prefix_law(law: &Law, n: usize) -> Law {
    let mut m = Law::new();
    for (s, &p) in law {
        let key: Seq = s.iter().copied().take(n).collect();
        *m.entry(key).or_insert(0.0) += p;
    }
    m
}

fn tv(a: &Law, b: &Law) -> f64 {
    let mut keys: Vec<&Seq> = a.keys().chain(b.keys()).collect();
    keys.sort();
    keys.dedup();
    0.5 * keys
        .iter()
        .map(|k| (a.get(*k).copied().unwrap_or(0.0) - b.get(*k).copied().unwrap_or(0.0)).abs())
        .sum::<f64>()
}

/// `E_n`: the pre-declared expected TV of `N` draws against the exact law.
fn expected_tv(n: usize) -> f64 {
    let support = (TOP_K as f64).powi(n as i32);
    0.5 * (2.0 * support / (std::f64::consts::PI * N as f64)).sqrt()
}

fn bar_exact(n: usize) -> f64 {
    3.0 * expected_tv(n)
}

fn bar_two_sample(n: usize) -> f64 {
    3.0 * std::f64::consts::SQRT_2 * expected_tv(n)
}

fn make_drafter(eos_boost: f32) -> hipfire_runtime::dspark_core::DsparkDrafter {
    new_dspark_committed_drafter(
        Box::new(FakeBody {
            schema: DsparkTapSchema {
                taps: vec![5, 23, 41, 48],
                dim: TAP_ROW / 4,
            },
            len: 0,
            eos_boost,
        }),
        1 << 20,
    )
}

fn make_target(eos_boost: f32) -> InklingSpecTarget<FakeFwd> {
    InklingSpecTarget::new(FakeFwd {
        fed: Vec::new(),
        last: None,
        eos_boost,
    })
}

#[test]
#[ignore = "needs a GPU"]
fn sampled_stream_has_the_ar_law() {
    let mut gpu = Gpu::init().expect("gpu init");
    println!(
        "[law] arch={} N={N} K={K} depth={DEPTH} top_k={TOP_K}",
        gpu.arch
    );
    for sc in SCENARIOS {
        let exact = ar_exact(&sc);
        let total: f64 = exact.values().sum();
        assert!((total - 1.0).abs() < 1e-4, "exact law mass {total}");
        let mut drafter = make_drafter(sc.eos_boost);
        let mut target = make_target(sc.eos_boost);

        let spec_seqs: Vec<Seq> = (0..N)
            .map(|i| {
                spec_request(
                    &mut gpu,
                    &mut drafter,
                    &mut target,
                    &sc,
                    1_000 + i as u64,
                    false,
                )
            })
            .collect();
        // One seeding, then N consecutive requests: AR's own stream (a reseed
        // per request would sample the first xorshift outputs of nearby seeds).
        hipfire_runtime::llama::reset_cpu_sampler_rng(0x5EED_0001);
        let ar_seqs: Vec<Seq> = (0..N).map(|_| ar_request(&sc)).collect();
        let spec_law = counts(&spec_seqs);
        let ar_law = counts(&ar_seqs);

        println!("[law] scenario: {}", sc.name);
        let mut failures = Vec::new();
        for n in 1..=DEPTH {
            let (se, ae, sa) = (
                tv(&prefix_law(&spec_law, n), &prefix_law(&exact, n)),
                tv(&prefix_law(&ar_law, n), &prefix_law(&exact, n)),
                tv(&prefix_law(&spec_law, n), &prefix_law(&ar_law, n)),
            );
            println!(
                "[law]   n={n}: TV(spec,exact)={se:.4} TV(ar,exact)={ae:.4} (bar {:.4})  TV(spec,ar)={sa:.4} (bar {:.4})",
                bar_exact(n),
                bar_two_sample(n)
            );
            if se > bar_exact(n) {
                failures.push(format!(
                    "n={n}: spec vs exact {se:.4} > {:.4}",
                    bar_exact(n)
                ));
            }
            if ae > bar_exact(n) {
                failures.push(format!("n={n}: AR vs exact {ae:.4} > {:.4}", bar_exact(n)));
            }
            if sa > bar_two_sample(n) {
                failures.push(format!(
                    "n={n}: spec vs AR {sa:.4} > {:.4}",
                    bar_two_sample(n)
                ));
            }
        }
        assert!(failures.is_empty(), "{}: {failures:?}", sc.name);
    }
}

/// The planted control: the same pipeline with a wrong penalty history must
/// FAIL the exact-law bar, or the bar above proves nothing.
#[test]
#[ignore = "needs a GPU"]
fn planted_wrong_history_fails_the_bar() {
    let mut gpu = Gpu::init().expect("gpu init");
    let sc = SCENARIOS[1];
    let exact = ar_exact(&sc);
    let unpenalized = ar_exact(&Scenario {
        repeat_penalty: 1.0,
        repeat_window: 0,
        presence: 0.0,
        frequency: 0.0,
        ..sc
    });
    println!(
        "[control] the penalties move the exact 2-token law by TV {:.4}",
        tv(&prefix_law(&exact, 2), &prefix_law(&unpenalized, 2))
    );
    let mut drafter = make_drafter(sc.eos_boost);
    let mut target = make_target(sc.eos_boost);
    let seqs: Vec<Seq> = (0..N)
        .map(|i| {
            spec_request(
                &mut gpu,
                &mut drafter,
                &mut target,
                &sc,
                1_000 + i as u64,
                true,
            )
        })
        .collect();
    let law = counts(&seqs);
    let mut exceeded = false;
    for n in 1..=DEPTH {
        let d = tv(&prefix_law(&law, n), &prefix_law(&exact, n));
        println!(
            "[control] wrong history n={n}: TV(spec,exact)={d:.4} (bar {:.4})",
            bar_exact(n)
        );
        exceeded |= d > bar_exact(n);
    }
    assert!(
        exceeded,
        "the wrong-history control stayed inside the bar: the test has no power"
    );
}

/// Seeded requests replay exactly, run to run; another seed draws differently.
#[test]
#[ignore = "needs a GPU"]
fn seeded_requests_are_reproducible() {
    let mut gpu = Gpu::init().expect("gpu init");
    for sc in SCENARIOS {
        let mut drafter = make_drafter(sc.eos_boost);
        let mut target = make_target(sc.eos_boost);
        let mut run = |seed: u64| -> Vec<Seq> {
            (0..400)
                .map(|i| spec_request(&mut gpu, &mut drafter, &mut target, &sc, seed + i, false))
                .collect()
        };
        let a = run(42);
        let b = run(42);
        let c = run(43);
        assert_eq!(a, b, "{}: same seeds must replay", sc.name);
        assert_ne!(
            a, c,
            "{}: another seed range must draw differently",
            sc.name
        );
    }
}
