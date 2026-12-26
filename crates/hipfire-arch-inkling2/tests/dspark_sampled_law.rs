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
//! ## The copy lane (slice B4)
//!
//! The same claim is checked with the n-gram copy lane armed on the route:
//! `DsparkCopy` (DSpark body plus the lane: a copy hit takes the window, else
//! the body drafts) and `CopyOnly` (no drafting body: a copy hit or one target
//! row). The prompt is a 64-token path of the target's own law, so copy
//! candidates (`n_match` 1, windows of up to `K + 1` rows) are often inside
//! the target's top-k and often accepted, often not. The target verifies the
//! copy windows through the batched-window seam (`set_batched_verify`; the
//! fake forward implements `forward_window` / `publish_window`), so the lazy
//! `p` rows come from one window and the rejected tail is undone at publish.
//! A copied token is drawn from no distribution: its proposal law is the point
//! mass (`q = 1`). The planted wrong-penalty-history control must FAIL the
//! exact-law bar on every arm.
//!
//! ```sh
//! cargo test --release -p hipfire-arch-inkling2 --test dspark_sampled_law -- --ignored --nocapture
//! ```

use hipfire_arch_inkling2::dflash2_body::choose_candidate;
use hipfire_arch_inkling2::dspark_body::TAP_ROW;
use hipfire_arch_inkling2::spec_target::verify_window::{WindowLease, WindowRows};
use hipfire_arch_inkling2::spec_target::{InklingSpecTarget, InklingTapForward};
use hipfire_runtime::copy_lane::CopyLane;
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
/// Candidates per step of the DFlash-2-shaped body (its sparse support).
const SPARSE_S: usize = 6;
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
    /// Whether the forward owns a batched window (the copy arms).
    windowed: bool,
    /// The open window: `(start, tokens)`.
    window: Option<(usize, Vec<u32>)>,
    /// Windows run / rows published, for the arms' coverage asserts.
    windows_run: usize,
    rows_published: usize,
    /// The resident-rows forward (the product's `RowsOnDemand` contract): a
    /// sampled window returns a lease and no host rows and no picks, and
    /// serves its rows one at a time while the window is unpublished.
    resident: bool,
    /// Planted fault of the resident path: row `r` is served as row `r - 1`.
    resident_fault: bool,
    /// The open resident window: its lease and rows.
    resident_rows: Option<(WindowLease, Vec<Vec<f32>>)>,
    /// The last resolved window's lease (must be refused from then on).
    stale: Option<WindowLease>,
    next_ticket: u64,
    /// Rows pulled through `read_window_logit_row` / rows a resident window
    /// held: the lazy walk reads fewer than it forwarded.
    rows_read: usize,
    rows_resident: usize,
}

impl InklingTapForward for FakeFwd {
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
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

    fn window_capable(&self) -> bool {
        self.windowed
    }

    fn forward_window(
        &mut self,
        _gpu: &mut Gpu,
        tokens: &[u32],
        position: usize,
        _taps: &GpuTensor,
        want_logits: bool,
    ) -> Result<WindowRows, String> {
        assert!(self.window.is_none(), "a window is already open");
        assert_eq!(
            self.fed.len(),
            position,
            "window entry is the committed prefix"
        );
        let mut rows = WindowRows::default();
        let mut resident = Vec::new();
        for i in 0..tokens.len() {
            let mut hist = self.fed[..position].to_vec();
            hist.extend_from_slice(&tokens[..=i]);
            let logits = target_logits(&hist, self.eos_boost);
            if want_logits && self.resident {
                // Sampled on the resident path: no pick, no host row.
                resident.push(logits);
                continue;
            }
            rows.picks.push(argmax(&logits));
            if want_logits {
                rows.logits.push(logits);
            }
        }
        if want_logits && self.resident {
            self.next_ticket += 1;
            let lease = WindowLease::new(1, self.next_ticket, position, tokens.len());
            self.rows_resident += tokens.len();
            self.resident_rows = Some((lease, resident));
            rows.lease = Some(lease);
        }
        self.window = Some((position, tokens.to_vec()));
        self.windows_run += 1;
        Ok(rows)
    }

    fn read_window_logit_row(
        &mut self,
        _gpu: &mut Gpu,
        lease: &WindowLease,
        row: usize,
        host: &mut Vec<f32>,
    ) -> Result<(), String> {
        let Some((open, rows)) = self.resident_rows.as_ref() else {
            return Err("no open resident window".into());
        };
        if open != lease || row >= rows.len() {
            return Err("stale lease or row out of range".into());
        }
        let src = if self.resident_fault {
            row.saturating_sub(1)
        } else {
            row
        };
        host.clear();
        host.extend_from_slice(&rows[src]);
        self.rows_read += 1;
        Ok(())
    }

    fn publish_window(&mut self, _gpu: &mut Gpu, keep: usize) -> Result<(), String> {
        let (start, tokens) = self.window.take().ok_or("no open window")?;
        self.fed.truncate(start);
        self.fed.extend_from_slice(&tokens[..keep]);
        self.rows_published += keep;
        if let Some((lease, _)) = self.resident_rows.take() {
            self.stale = Some(lease);
        }
        Ok(())
    }

    fn abort_window(&mut self, _gpu: &mut Gpu) -> Result<(), String> {
        self.window = None;
        if let Some((lease, _)) = self.resident_rows.take() {
            self.stale = Some(lease);
        }
        Ok(())
    }

    fn reset_state(&mut self, _gpu: &mut Gpu) -> Result<(), String> {
        self.fed.clear();
        self.window = None;
        self.resident_rows = None;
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
    /// `false`: the copy-only route (no drafting body).
    drafts: bool,
    /// A DFlash-2-shaped body: each step's proposal law is sparse (the top
    /// `SPARSE_S` draft candidates, `-inf` elsewhere, through the real
    /// `dflash2_body::choose_candidate`) and learned blocks verify through
    /// the target's batched window.
    sparse: bool,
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
    fn can_draft(&self) -> bool {
        self.drafts
    }
    fn mechanism(&self) -> &'static str {
        if self.sparse {
            "dflash2"
        } else {
            "dspark"
        }
    }
    fn verify_learned_in_window(&self) -> bool {
        self.sparse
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
            let token = if self.sparse {
                // The DFlash 2 shape: candidates are the draft row's top
                // `SPARSE_S` (descending, ties by id), scored by its logits.
                let logits = draft_logits(prev, self.eos_boost);
                let mut order: Vec<usize> = (0..V).collect();
                order.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap().then(a.cmp(&b)));
                let ids: Vec<u32> = order[..SPARSE_S].iter().map(|&i| i as u32).collect();
                let scores: Vec<f32> = ids.iter().map(|&i| logits[i as usize]).collect();
                let mut row = vec![f32::NEG_INFINITY; V];
                choose_candidate(&mut row, &mut pick, step, &ids, &scores)?
            } else {
                let mut row = draft_logits(prev, self.eos_boost);
                match pick.as_mut() {
                    Some(f) => f(step, &mut row)?,
                    None => argmax(&row),
                }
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
    prompt: &[u32],
    sc: &Scenario,
    seed: u64,
    wrong_history: bool,
) -> Seq {
    spec_request_retiring(gpu, drafter, target, prompt, sc, seed, wrong_history, None)
}

/// [`spec_request`] with the spec → AR retirement forced: after
/// `retire_after` speculative windows every further token is the drafter's AR
/// step (`mtp_ar_step`), as the driver runs a retired request. `None`: never.
#[allow(clippy::too_many_arguments)]
fn spec_request_retiring(
    gpu: &mut Gpu,
    drafter: &mut impl MtpDrafter,
    target: &mut InklingSpecTarget<FakeFwd>,
    prompt: &[u32],
    sc: &Scenario,
    seed: u64,
    wrong_history: bool,
    retire_after: Option<usize>,
) -> Seq {
    drafter.configure_request(sc.request(seed));
    let never = || false;
    let first = match drafter
        .mtp_prefill(gpu, target, prompt, prompt, 0, false, &never)
        .expect("prefill")
    {
        PrefillOutcome::Ready { first_token } => first_token,
        PrefillOutcome::Aborted => unreachable!("never aborted"),
    };
    let mut emitted = vec![first];
    let mut position = prompt.len();
    let mut windows = 0usize;
    while emitted.len() < DEPTH && *emitted.last().unwrap() != EOS {
        let seed_tok = *emitted.last().unwrap();
        let history = if wrong_history {
            &emitted[..emitted.len() - 1]
        } else {
            &emitted[..]
        };
        if retire_after.is_some_and(|n| windows >= n) {
            let token = drafter
                .mtp_ar_step(gpu, target, position, seed_tok, history)
                .expect("ar step");
            position += 1;
            emitted.push(token);
            continue;
        }
        windows += 1;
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
fn ar_request(prompt: &[u32], sc: &Scenario) -> Seq {
    let cfg = naive_target_sampler(&sc.request(1));
    let mut conv: Vec<u32> = prompt.to_vec();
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
fn ar_exact(prompt: &[u32], sc: &Scenario) -> Law {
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
    let mut conv = prompt.to_vec();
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

/// The routes under law test: the DSpark body alone (A4), the DSpark body with
/// the copy lane (a copy hit wins, else the body drafts), the copy-only route
/// (a copy hit, else one target row), and the DFlash-2-shaped sparse-`q` body
/// (top-`SPARSE_S` candidates, learned blocks through the batched window).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Arm {
    Dspark,
    DsparkCopy,
    CopyOnly,
    DflashSparse,
}

impl Arm {
    fn name(self) -> &'static str {
        match self {
            Arm::Dspark => "dspark",
            Arm::DsparkCopy => "dspark+copy",
            Arm::CopyOnly => "copy-only",
            Arm::DflashSparse => "dflash-sparse",
        }
    }

    fn prompt(self) -> Vec<u32> {
        match self {
            Arm::Dspark | Arm::DflashSparse => PROMPT.to_vec(),
            _ => copy_prompt(),
        }
    }
}

/// A 64-token path of the target's own law (rank `mix(t) % 4` of the top 4 at
/// each step): copy candidates drawn from it are often inside the target's
/// support, so a copy window accepts some rows and rejects others.
fn copy_prompt() -> Vec<u32> {
    let mut conv: Vec<u32> = PROMPT.to_vec();
    for t in 0..58u64 {
        let logits = target_logits(&conv, 0.0);
        let mut order: Vec<usize> = (0..V).collect();
        order.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap().then(a.cmp(&b)));
        conv.push(order[(mix(t + 77) % TOP_K as u64) as usize] as u32);
    }
    conv
}

fn make_drafter(eos_boost: f32, arm: Arm) -> hipfire_runtime::dspark_core::DsparkDrafter {
    let drafter = new_dspark_committed_drafter(
        Box::new(FakeBody {
            schema: DsparkTapSchema {
                taps: vec![5, 23, 41, 48],
                dim: TAP_ROW / 4,
            },
            len: 0,
            eos_boost,
            drafts: arm != Arm::CopyOnly,
            sparse: arm == Arm::DflashSparse,
        }),
        1 << 20,
    );
    match arm {
        Arm::Dspark | Arm::DflashSparse => drafter,
        // n_match 1 so a short prompt offers copy hits at almost every window.
        _ => drafter
            .with_copy_lane(CopyLane::new((1, 1, 63), K + 1).expect("copy lane"))
            .expect("copy lane on the committed binding"),
    }
}

fn make_target(eos_boost: f32, arm: Arm) -> InklingSpecTarget<FakeFwd> {
    make_target_with(eos_boost, arm, false, false)
}

/// [`make_target`] whose window serves its sampled rows through the resident
/// lease contract; `fault` plants the row-shift fault on that path.
fn make_target_with(
    eos_boost: f32,
    arm: Arm,
    resident: bool,
    fault: bool,
) -> InklingSpecTarget<FakeFwd> {
    InklingSpecTarget::new(FakeFwd {
        fed: Vec::new(),
        last: None,
        eos_boost,
        windowed: arm != Arm::Dspark,
        window: None,
        windows_run: 0,
        rows_published: 0,
        resident,
        resident_fault: fault,
        resident_rows: None,
        stale: None,
        next_ticket: 0,
        rows_read: 0,
        rows_resident: 0,
    })
}

/// The law claim of one arm: the first `DEPTH` tokens of the speculative
/// stream have AR's law under every scenario.
fn law_of_arm(gpu: &mut Gpu, arm: Arm) {
    law_of_arm_retiring(gpu, arm, None);
}

/// [`law_of_arm`] with the retirement forced after `retire_after` windows.
fn law_of_arm_retiring(gpu: &mut Gpu, arm: Arm, retire_after: Option<usize>) {
    law_of_arm_with(gpu, arm, retire_after, false);
}

/// [`law_of_arm_retiring`] with the target's sampled window serving its rows
/// through the resident lease contract (`resident`): no host rows, no picks,
/// one row read on demand per row the rejection walk asks for.
fn law_of_arm_with(gpu: &mut Gpu, arm: Arm, retire_after: Option<usize>, resident: bool) {
    println!(
        "[law] arch={} arm={} N={N} K={K} depth={DEPTH} top_k={TOP_K}",
        gpu.arch,
        arm.name()
    );
    let prompt = arm.prompt();
    for sc in SCENARIOS {
        let exact = ar_exact(&prompt, &sc);
        let total: f64 = exact.values().sum();
        assert!((total - 1.0).abs() < 1e-4, "exact law mass {total}");
        let mut drafter = make_drafter(sc.eos_boost, arm);
        let mut target = make_target_with(sc.eos_boost, arm, resident, false);

        let spec_seqs: Vec<Seq> = (0..N)
            .map(|i| {
                spec_request_retiring(
                    gpu,
                    &mut drafter,
                    &mut target,
                    &prompt,
                    &sc,
                    1_000 + i as u64,
                    false,
                    retire_after,
                )
            })
            .collect();
        if arm != Arm::Dspark && retire_after.is_none() {
            // The lane did its work: windows ran through the batched seam and
            // rows were published (a copy-armed arm that never proposed would
            // prove nothing).
            let fwd = target.forward();
            println!(
                "[law]   windows run {} rows published {}",
                fwd.windows_run, fwd.rows_published
            );
            assert!(
                fwd.windows_run > N / 50,
                "{}: the copy lane took only {} windows in {N} requests",
                sc.name,
                fwd.windows_run
            );
            assert!(fwd.rows_published > fwd.windows_run, "no copy row accepted");
            if resident {
                println!(
                    "[law]   resident rows held {} read {}",
                    fwd.rows_resident, fwd.rows_read
                );
                assert!(fwd.rows_read > 0, "{}: no resident row was read", sc.name);
                assert!(
                    fwd.rows_read < fwd.rows_resident,
                    "{}: the lazy walk pulled every resident row ({} of {})",
                    sc.name,
                    fwd.rows_read,
                    fwd.rows_resident
                );
                // The resolved window's lease is refused from then on.
                let stale = fwd.stale.expect("a resolved resident window");
                let mut host = Vec::new();
                assert!(
                    fwd.read_window_logit_row(gpu, &stale, 0, &mut host)
                        .is_err(),
                    "{}: a stale lease was served",
                    sc.name
                );
            }
        }
        // One seeding, then N consecutive requests: AR's own stream (a reseed
        // per request would sample the first xorshift outputs of nearby seeds).
        hipfire_runtime::llama::reset_cpu_sampler_rng(0x5EED_0001);
        let ar_seqs: Vec<Seq> = (0..N).map(|_| ar_request(&prompt, &sc)).collect();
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

#[test]
#[ignore = "needs a GPU"]
fn sampled_stream_has_the_ar_law() {
    let mut gpu = Gpu::init().expect("gpu init");
    law_of_arm(&mut gpu, Arm::Dspark);
}

/// Slice B4: the DSpark route with the copy lane armed (copy hit wins, else
/// the body drafts); copy windows verify through the batched window.
#[test]
#[ignore = "needs a GPU"]
fn copy_armed_dspark_stream_has_the_ar_law() {
    let mut gpu = Gpu::init().expect("gpu init");
    law_of_arm(&mut gpu, Arm::DsparkCopy);
}

/// Slice B4: the copy-only route (no drafting body; a window without a copy
/// hit is one target row).
#[test]
#[ignore = "needs a GPU"]
fn copy_only_stream_has_the_ar_law() {
    let mut gpu = Gpu::init().expect("gpu init");
    law_of_arm(&mut gpu, Arm::CopyOnly);
}

/// The DFlash-2-shaped route: each proposal's law is the draft row restricted
/// to its top `SPARSE_S` candidates (zero elsewhere) under the request policy,
/// built by the real `dflash2_body::choose_candidate`, and the learned blocks
/// verify through the batched window. The stream must still have AR's law.
#[test]
#[ignore = "needs a GPU"]
fn dflash_shaped_sparse_q_stream_has_the_ar_law() {
    let mut gpu = Gpu::init().expect("gpu init");
    law_of_arm(&mut gpu, Arm::DflashSparse);
}

/// The DFlash-2-shaped route on the RESIDENT head path: the window's sampled
/// rows stay behind a ticket-scoped lease (no host rows, no picks) and the
/// rejection walk pulls only the rows its verdict reads, one at a time. The
/// stream must still have AR's law, fewer rows than the window held must have
/// been read, and the resolved window's lease must be refused.
#[test]
#[ignore = "needs a GPU"]
fn dflash_shaped_sparse_q_stream_has_the_ar_law_on_the_resident_path() {
    let mut gpu = Gpu::init().expect("gpu init");
    law_of_arm_with(&mut gpu, Arm::DflashSparse, None, true);
}

/// The copy lane's windows on the resident head path (copy-armed DSpark and
/// copy-only): same claim.
#[test]
#[ignore = "needs a GPU"]
fn copy_windows_have_the_ar_law_on_the_resident_path() {
    let mut gpu = Gpu::init().expect("gpu init");
    law_of_arm_with(&mut gpu, Arm::DsparkCopy, None, true);
    law_of_arm_with(&mut gpu, Arm::CopyOnly, None, true);
}

/// Planted fault on the resident path (row `r` served as row `r - 1`): the law
/// must FAIL the exact bar on the DFlash-2-shaped arm (the route this path
/// serves; measured TV 0.7468 at n=3 against a 0.0391 bar), or the
/// resident-path law test has no power. The copy arms are not asked to see it:
/// the same fault on the `dspark+copy` arm measured TV 0.0067, inside the bar
/// (not distinguishable at this N); the resident rows of those arms are
/// checked bit for bit against fresh C1 on the real window instead
/// (`eager_argmax`).
#[test]
#[ignore = "needs a GPU"]
fn planted_resident_row_shift_fails_the_bar() {
    let mut gpu = Gpu::init().expect("gpu init");
    planted_control_on(&mut gpu, Arm::DflashSparse, false, true);
}

/// The planted control: the same pipeline with a wrong penalty history must
/// FAIL the exact-law bar, or the bar above proves nothing (every arm).
fn planted_control(gpu: &mut Gpu, arm: Arm, wrong_history: bool) {
    planted_control_on(gpu, arm, wrong_history, false);
}

/// [`planted_control`] with the resident path's row-shift fault planted
/// (`resident_fault`: the resident window serves row `r - 1` for row `r`).
fn planted_control_on(gpu: &mut Gpu, arm: Arm, wrong_history: bool, resident_fault: bool) {
    let sc = SCENARIOS[1];
    let prompt = arm.prompt();
    let exact = ar_exact(&prompt, &sc);
    let unpenalized = ar_exact(
        &prompt,
        &Scenario {
            repeat_penalty: 1.0,
            repeat_window: 0,
            presence: 0.0,
            frequency: 0.0,
            ..sc
        },
    );
    println!(
        "[control] the penalties move the exact 2-token law by TV {:.4}",
        tv(&prefix_law(&exact, 2), &prefix_law(&unpenalized, 2))
    );
    let mut drafter = make_drafter(sc.eos_boost, arm);
    let mut target = make_target_with(sc.eos_boost, arm, resident_fault, resident_fault);
    let seqs: Vec<Seq> = (0..N)
        .map(|i| {
            spec_request(
                gpu,
                &mut drafter,
                &mut target,
                &prompt,
                &sc,
                1_000 + i as u64,
                wrong_history,
            )
        })
        .collect();
    let law = counts(&seqs);
    let mut exceeded = false;
    for n in 1..=DEPTH {
        let d = tv(&prefix_law(&law, n), &prefix_law(&exact, n));
        println!(
            "[control] {} wrong_history={wrong_history} n={n}: TV(spec,exact)={d:.4} (bar {:.4})",
            arm.name(),
            bar_exact(n)
        );
        exceeded |= d > bar_exact(n);
    }
    assert!(
        exceeded,
        "the planted control ({} wrong_history={wrong_history}) stayed inside the bar: the test has no power",
        arm.name()
    );
}

#[test]
#[ignore = "needs a GPU"]
fn planted_wrong_history_fails_the_bar() {
    let mut gpu = Gpu::init().expect("gpu init");
    planted_control(&mut gpu, Arm::Dspark, true);
    planted_control(&mut gpu, Arm::DsparkCopy, true);
    planted_control(&mut gpu, Arm::CopyOnly, true);
    planted_control(&mut gpu, Arm::DflashSparse, true);
}

/// Seeded requests replay exactly, run to run; another seed draws differently.
#[test]
#[ignore = "needs a GPU"]
fn seeded_requests_are_reproducible() {
    let mut gpu = Gpu::init().expect("gpu init");
    for arm in [
        Arm::Dspark,
        Arm::DsparkCopy,
        Arm::CopyOnly,
        Arm::DflashSparse,
    ] {
        let prompt = arm.prompt();
        for sc in SCENARIOS {
            let mut drafter = make_drafter(sc.eos_boost, arm);
            let mut target = make_target(sc.eos_boost, arm);
            let mut run = |seed: u64| -> Vec<Seq> {
                (0..400)
                    .map(|i| {
                        spec_request(
                            &mut gpu,
                            &mut drafter,
                            &mut target,
                            &prompt,
                            &sc,
                            seed + i,
                            false,
                        )
                    })
                    .collect()
            };
            let a = run(42);
            let b = run(42);
            let c = run(43);
            assert_eq!(a, b, "{} {}: same seeds must replay", arm.name(), sc.name);
            assert_ne!(
                a,
                c,
                "{} {}: another seed range must draw differently",
                arm.name(),
                sc.name
            );
        }
    }
}

/// Greedy: the copy-armed stream is AR's byte for byte, a window with a
/// rejected copy tail leaves the target exactly as if it had never run it
/// (the fake forward's committed prefix is checked after every request), and
/// the copy index never records a candidate.
#[test]
#[ignore = "needs a GPU"]
fn greedy_copy_stream_is_ar_and_leaves_no_trace() {
    let mut gpu = Gpu::init().expect("gpu init");
    for arm in [Arm::DsparkCopy, Arm::CopyOnly] {
        let prompt = arm.prompt();
        let greedy = Scenario {
            name: "greedy",
            temp: 0.0,
            top_p: 1.0,
            repeat_penalty: 1.0,
            repeat_window: 0,
            presence: 0.0,
            frequency: 0.0,
            eos_boost: 0.0,
        };
        let mut drafter = make_drafter(0.0, arm);
        let mut target = make_target(0.0, arm);
        let (mut tot_windows, mut tot_drafts, mut tot_accepted) = (0usize, 0usize, 0usize);
        for round in 0..6u64 {
            let want_len = 40 + 11 * round as usize;
            drafter.configure_request(greedy.request(round));
            let never = || false;
            let first = match drafter
                .mtp_prefill(&mut gpu, &mut target, &prompt, &prompt, 0, false, &never)
                .expect("prefill")
            {
                PrefillOutcome::Ready { first_token } => first_token,
                PrefillOutcome::Aborted => unreachable!(),
            };
            let mut emitted = vec![first];
            let mut position = prompt.len();
            while emitted.len() < want_len && *emitted.last().unwrap() != EOS {
                let seed_tok = *emitted.last().unwrap();
                let w = drafter
                    .mtp_step(
                        &mut gpu,
                        &mut target,
                        position,
                        seed_tok,
                        &emitted,
                        K,
                        EOS,
                        None,
                    )
                    .expect("window");
                position += w.committed.len();
                emitted.extend_from_slice(&w.committed);
            }
            // AR's greedy chain.
            let mut conv = prompt.clone();
            let mut ar = Vec::new();
            while ar.len() < emitted.len() {
                let t = argmax(&target_logits(&conv, 0.0));
                conv.push(t);
                ar.push(t);
            }
            assert_eq!(
                emitted,
                ar,
                "{} round {round}: greedy stream is AR's",
                arm.name()
            );
            // The target consumed exactly the rows before the pending seed (a
            // stream that ended on EOS may or may not have consumed the EOS row).
            if *emitted.last().unwrap() != EOS {
                assert_eq!(
                    target.forward().fed,
                    conv[..prompt.len() + emitted.len() - 1].to_vec(),
                    "{} round {round}: the committed prefix is AR's (no rejected row left)",
                    arm.name()
                );
            }
            // The copy index holds prompt ++ emitted only.
            let lane = drafter.request_stats();
            assert!(lane.mtp_ngram, "lane armed");
            println!(
                "[greedy] {} round {round}: tokens {} copy windows {} proposed {} accepted {} dspark windows {} ar windows {}",
                arm.name(),
                emitted.len(),
                lane.ngram_mod_windows,
                lane.ngram_mod_drafts,
                lane.ngram_mod_accepted,
                lane.mtp_windows,
                lane.ar_windows
            );
            tot_windows += lane.ngram_mod_windows;
            tot_drafts += lane.ngram_mod_drafts;
            tot_accepted += lane.ngram_mod_accepted;
            if arm == Arm::CopyOnly {
                assert_eq!(lane.mtp_windows, 0, "a copy-only route never drafts");
            }
        }
        assert!(tot_windows > 0, "{}: no copy window ran", arm.name());
        assert!(
            tot_accepted > 0,
            "{}: no copy candidate was accepted",
            arm.name()
        );
        // Rejected tails are exercised by the sampled arms and the hardware
        // seam tests; a greedy chain that loops may accept every candidate.
        println!(
            "[greedy] {}: copy candidates offered {tot_drafts} accepted {tot_accepted}",
            arm.name()
        );
    }
}

// ── spec → AR retirement (S2 retire slice) ──────────────────────────────────
//
// A retired request continues with `MtpDrafter::mtp_ar_step`: the committed
// binding's own one-row window. Claims, at the driver level over the same
// synthetic language:
//
// 1. Sampled: with retirement forced before the first window (`Some(0)`) and
//    after one window (`Some(1)`), the first `DEPTH` tokens keep AR's law
//    (same pre-declared bars; `supports_sampled_ar_step` rests on this).
// 2. A planted wrong-history AR step must exceed the exact-law bar (power).
// 3. Greedy: a request retired after `n` windows emits AR's chain byte for
//    byte, the draft context and the target hold exactly the committed rows
//    (the fake body asserts in-order ingest; the fake forward's committed
//    prefix is checked), and the AR steps are counted as one-row windows.

#[test]
#[ignore = "needs a GPU"]
fn retired_sampled_stream_has_the_ar_law() {
    let mut gpu = Gpu::init().expect("gpu init");
    for arm in [Arm::Dspark, Arm::DsparkCopy] {
        for retire_after in [0usize, 1] {
            println!("[retire-law] retire_after={retire_after}");
            law_of_arm_retiring(&mut gpu, arm, Some(retire_after));
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn planted_wrong_history_ar_step_fails_the_bar() {
    let mut gpu = Gpu::init().expect("gpu init");
    let sc = SCENARIOS[1];
    let prompt = Arm::Dspark.prompt();
    let exact = ar_exact(&prompt, &sc);
    let mut drafter = make_drafter(sc.eos_boost, Arm::Dspark);
    let mut target = make_target(sc.eos_boost, Arm::Dspark);
    let seqs: Vec<Seq> = (0..N)
        .map(|i| {
            spec_request_retiring(
                &mut gpu,
                &mut drafter,
                &mut target,
                &prompt,
                &sc,
                1_000 + i as u64,
                true,
                Some(0),
            )
        })
        .collect();
    let law = counts(&seqs);
    let mut exceeded = false;
    for n in 1..=DEPTH {
        let d = tv(&prefix_law(&law, n), &prefix_law(&exact, n));
        println!(
            "[control] retired wrong_history n={n}: TV(spec,exact)={d:.4} (bar {:.4})",
            bar_exact(n)
        );
        exceeded |= d > bar_exact(n);
    }
    assert!(
        exceeded,
        "the planted AR-step control stayed inside the bar: the test has no power"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn retired_greedy_stream_is_ar_and_leaves_no_trace() {
    let mut gpu = Gpu::init().expect("gpu init");
    let greedy = Scenario {
        name: "greedy",
        temp: 0.0,
        top_p: 1.0,
        repeat_penalty: 1.0,
        repeat_window: 0,
        presence: 0.0,
        frequency: 0.0,
        eos_boost: 0.0,
    };
    for arm in [Arm::Dspark, Arm::DsparkCopy] {
        let prompt = arm.prompt();
        let mut drafter = make_drafter(0.0, arm);
        let mut target = make_target(0.0, arm);
        for retire_after in [0usize, 1, 3, 8] {
            let want_len = 48usize;
            drafter.configure_request(greedy.request(retire_after as u64));
            let never = || false;
            let first = match drafter
                .mtp_prefill(&mut gpu, &mut target, &prompt, &prompt, 0, false, &never)
                .expect("prefill")
            {
                PrefillOutcome::Ready { first_token } => first_token,
                PrefillOutcome::Aborted => unreachable!(),
            };
            let mut emitted = vec![first];
            let mut position = prompt.len();
            let (mut windows, mut ar_steps) = (0usize, 0usize);
            while emitted.len() < want_len && *emitted.last().unwrap() != EOS {
                let seed_tok = *emitted.last().unwrap();
                if windows >= retire_after {
                    let t = drafter
                        .mtp_ar_step(&mut gpu, &mut target, position, seed_tok, &emitted)
                        .expect("ar step");
                    position += 1;
                    emitted.push(t);
                    ar_steps += 1;
                    continue;
                }
                windows += 1;
                let w = drafter
                    .mtp_step(
                        &mut gpu,
                        &mut target,
                        position,
                        seed_tok,
                        &emitted,
                        K,
                        EOS,
                        None,
                    )
                    .expect("window");
                position += w.committed.len();
                emitted.extend_from_slice(&w.committed);
            }
            let mut conv = prompt.clone();
            let mut ar = Vec::new();
            while ar.len() < emitted.len() {
                let t = argmax(&target_logits(&conv, 0.0));
                conv.push(t);
                ar.push(t);
            }
            assert_eq!(
                emitted,
                ar,
                "{} retire_after={retire_after}: greedy stream is AR's",
                arm.name()
            );
            if *emitted.last().unwrap() != EOS {
                assert_eq!(
                    target.forward().fed,
                    conv[..prompt.len() + emitted.len() - 1].to_vec(),
                    "{} retire_after={retire_after}: the committed prefix is AR's",
                    arm.name()
                );
            }
            let stats = drafter.request_stats();
            assert!(
                stats.ar_windows >= ar_steps,
                "{} retire_after={retire_after}: {ar_steps} AR steps, {} one-row windows counted",
                arm.name(),
                stats.ar_windows
            );
            println!(
                "[retire-greedy] {} retire_after={retire_after}: tokens {} spec windows {windows} ar steps {ar_steps}",
                arm.name(),
                emitted.len()
            );
            assert!(
                ar_steps > 0 || *emitted.last().unwrap() == EOS,
                "{} retire_after={retire_after}: no AR step ran",
                arm.name()
            );
        }
    }
}
