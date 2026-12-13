// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! G4-PORTABLE-VERDICT T4, the veto authority of the owned decode program: the K-step bitwise self-check
//! (`owned_selfcheck`) on the real route, end to end on a card (exact gfx1100 or exact gfx1201; the product
//! default, `HIPFIRE_INKLING2_OWNED_DECODE` not `0`).
//!
//! `g4_selfcheck_veto_clean_and_warm_hw` proves, on one loaded model with an isolated `HIPFIRE_HOME`:
//!
//! 1. **A planted fault is caught.** The lab plant (`railgun_decode::lab::SelfCheckPlant`: every internal
//!    boundary's acquire dropped, else every wait and acquire dropped) lowers a relaxed copy of the admitted plan;
//!    the K-step check finds a difference between it and the strict `UnreceiptedSystem` plan, declines the load
//!    (`SelfCheckVeto`, load-sticky, the tokens run on retained PM4), and records a `veto` memo of the key under
//!    `<home>/g4-veto/`.
//! 2. **The next load declines with no device work.** A fresh serving state (the "next load": the per-load
//!    controller is new, the memo is the only carry-over) declines on the memo alone: no check run, no check
//!    step, no owned submit.
//! 3. **A clean check admits.** With the plant off and the memo deleted (deleting it re-runs the check) the check
//!    runs 32 steps per plan, finds nothing, records a `clean` note and the load serves owned tokens.
//! 4. **The warm load decides from the memo.** The next load skips the check (no steps), and its served logits
//!    are bit-identical to the checked load's, token for token: the check put the state back exactly.
//!
//! It prints the added first-load time (decision + check, ms) and the warm-load decision time (ms).
//! `g4_selfcheck_kill_switch_hw` (run with `HIPFIRE_INKLING2_OWNED_DECODE=0`, also with a lab opt-in set) proves
//! the kill switch disables the owned route on every arch and bypasses everything: no policy, no memo, no check
//! step.
//!
//! GPU runs need an isolated `HOME` and
//! `HIPFIRE_HOME`; `HIPFIRE_GRAPH` / `HIPFIRE_AR_GRAPH` must not be `0`.
//!
//! ```sh
//! HIPFIRE_HOME=<isolated dir> INKLING2_MQ4=.../inkling2-mini-xts-c.hfq \
//!   cargo test --release -p hipfire-arch-inkling2 --features lab --test g4_selfcheck_hw -- \
//!   --ignored --nocapture --test-threads=1 --exact g4_selfcheck_veto_clean_and_warm_hw
//! # R9700: the same command on exact gfx1201.  Q8 KV: add INKLING2_SELFCHECK_KV=q8.
//! # kill switch: HIPFIRE_INKLING2_OWNED_DECODE=0 ... --exact g4_selfcheck_kill_switch_hw
//! ```
#![cfg(feature = "lab")]

use std::path::PathBuf;
use std::time::Instant;

use hipfire_arch_inkling2::arch_model::{Inkling2Bundle, Inkling2State};
use hipfire_arch_inkling2::config::Inkling2Config;
use hipfire_arch_inkling2::decode_serve::{
    owned_default_policy, owned_glue::OwnedStats, owned_registry_prelude, owned_stats,
    prepare_owned_at_load, set_lab_resident_preload,
};
use hipfire_arch_inkling2::gpu::upload;
use hipfire_arch_inkling2::railgun_decode::lab::{self, SelfCheckPlant};
use hipfire_arch_inkling2::railgun_decode::{DeclineReason, DeclineScope};
use hipfire_arch_inkling2::weights::Inkling2Weights;
use hipfire_arch_inkling2::{
    ensure_decode_arena, forward_plain_ar_gpu, forward_prefill_gpu, release_decode_graph,
    serve_stats, Inkling2KvCodec, OwnedDecodePolicy, PrefillLogits, ServeRoute,
};
use hipfire_runtime::hfq::HfqFile;
use railgun::g4_veto::{self, Verdict, VetoSource};
use rdna_compute::Gpu;
use sha2::{Digest, Sha256};

/// Cache rows of the load (the bucket cuts clip to it; the first owned token lands in bucket `[1, 128]`).
const MAX_SEQ: usize = 2053;
/// Prompt tokens prefilled before the decode. The first served token is R's warm token (position `PROMPT`),
/// the owned prepare, and with it the check, runs at position `PROMPT + 1`: 62 positions of its bucket are
/// left, so the check runs the full 32 steps.
const PROMPT: usize = 64;
/// Served tokens per load.
const DECODED: usize = 8;
const K_STEPS: u64 = hipfire_arch_inkling2::owned_selfcheck::K_STEPS as u64;

fn tokens(n: usize) -> Vec<u32> {
    let mut s = 0x1234_5678_9abc_def0u64;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) % 199_000) as u32 + 100
        })
        .collect()
}

fn codec() -> Inkling2KvCodec {
    match std::env::var("INKLING2_SELFCHECK_KV").as_deref() {
        Ok("q8") => Inkling2KvCodec::Q8,
        _ => Inkling2KvCodec::F16,
    }
}

fn load(gpu: &mut Gpu) -> Inkling2Bundle {
    load_with(gpu, MAX_SEQ)
}

fn load_with(gpu: &mut Gpu, max_seq: usize) -> Inkling2Bundle {
    let art = std::env::var("INKLING2_MQ4").expect("set INKLING2_MQ4 to the typed-XTS .hfq");
    let hfq = HfqFile::open(std::path::Path::new(&art)).expect("open artifact");
    let cfg = Inkling2Config::from_metadata_json(&hfq.metadata_json).expect("config");
    let weights = Inkling2Weights::load(&hfq, &cfg).expect("weights");
    let (gw, gs) = upload(&weights, &cfg, gpu, max_seq, codec()).expect("upload");
    Inkling2Bundle {
        config: cfg,
        weights,
        state: Inkling2State { seq_pos: 0 },
        eos_tok: 200006,
        gpu_weights: Some(gw),
        gpu_state: Some(gs),
    }
}

/// The memo lives under the hipfire home: refuse to run against the real one.
fn isolated_home() -> PathBuf {
    let set = std::env::var_os("HIPFIRE_HOME")
        .expect("set HIPFIRE_HOME to an isolated directory: the veto memo is written under it");
    let home = hipfire_config::hipfire_home().expect("hipfire home");
    assert_eq!(home, PathBuf::from(set));
    let default = std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".hipfire"));
    assert_ne!(
        Some(home.clone()),
        default,
        "HIPFIRE_HOME must not be the real home"
    );
    home
}

fn clear_memos(home: &std::path::Path) {
    let _ = std::fs::remove_dir_all(home.join(g4_veto::DIR));
}

fn memos(home: &std::path::Path) -> Vec<(String, g4_veto::VetoMemo)> {
    g4_veto::list(home).into_iter().collect()
}

fn digest(l: &[f32]) -> [u8; 32] {
    let mut h = Sha256::new();
    for x in l {
        h.update(x.to_bits().to_le_bytes());
    }
    h.finalize().into()
}

/// One served load of the model: a fresh serving state (the per-load controller and counters are new; the
/// memo is the only thing a load inherits), a reset session, the prompt, then plain-AR tokens.
struct Load {
    /// Logits digest of every served token.
    logits: Vec<[u8; 32]>,
    /// Wall ms of every served token (token 0 is R's warm token; token 1 carries the owned prepare).
    token_ms: Vec<f64>,
    routes: Vec<ServeRoute>,
    stats: Option<OwnedStats>,
    /// After every served token: `(self-check runs, clean-memo admissions, prepares, resident hits)`.
    after: Vec<(u64, u64, u64, u64)>,
}

/// A load of `PROMPT` prompt tokens and `DECODED` served tokens with the load's eager prepare of the other
/// buckets OFF: the lazy path (the one program of the first owned token is prepared and checked in that token)
/// this file proves cell by cell.
fn run_load(b: &mut Inkling2Bundle, gpu: &mut Gpu) -> Load {
    run_load_with(b, gpu, PROMPT, DECODED, false)
}

/// A load of `prompt` prompt tokens and `decoded` served tokens. `preload` is the product default: the first
/// owned token also prepares every other bucket's program and checks it at the first position of its bucket.
fn run_load_with(
    b: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    prompt: usize,
    decoded: usize,
    preload: bool,
) -> Load {
    assert!(
        release_decode_graph(b, gpu),
        "the previous load's executors must retire"
    );
    b.state.seq_pos = 0;
    b.gpu_state
        .as_mut()
        .unwrap()
        .reset_session_state(gpu)
        .expect("reset");
    set_lab_resident_preload(b, preload).expect("resident preload");
    let toks = tokens(prompt + decoded);
    forward_prefill_gpu(b, gpu, &toks[..prompt], 0, PrefillLogits::None).expect("prefill");
    let mut out = Load {
        logits: Vec::new(),
        token_ms: Vec::new(),
        routes: Vec::new(),
        stats: None,
        after: Vec::new(),
    };
    let mut logits = Vec::new();
    for i in 0..decoded {
        let t = Instant::now();
        forward_plain_ar_gpu(b, gpu, toks[prompt + i], prompt + i, &mut logits).expect("decode");
        out.token_ms.push(t.elapsed().as_secs_f64() * 1e3);
        out.logits.push(digest(&logits));
        out.routes
            .push(serve_stats(b).expect("served").last_route.expect("route"));
        if let Some(s) = owned_stats(b) {
            out.after.push((
                s.selfcheck.runs,
                s.selfcheck.memo_clean,
                s.counters.prepares,
                s.counters.resident_hits,
            ));
        }
    }
    out.stats = owned_stats(b);
    out
}

fn owned_policy(gpu: &Gpu) -> OwnedDecodePolicy {
    owned_default_policy(&gpu.arch_caps)
}

fn init() -> Gpu {
    for var in ["HIPFIRE_GRAPH", "HIPFIRE_AR_GRAPH"] {
        assert_ne!(
            std::env::var(var).as_deref(),
            Ok("0"),
            "{var}=0 is the kill switch; this test runs the product default"
        );
    }
    let gpu = Gpu::init().expect("gpu");
    // The registry records from before the first model allocation, as the carrier does at load.
    owned_registry_prelude(&gpu).expect("owned prelude");
    gpu
}

fn is_owned(r: &ServeRoute) -> bool {
    matches!(r, ServeRoute::Owned)
}

#[test]
#[ignore = "needs a card (exact gfx1100 or exact gfx1201) and INKLING2_MQ4"]
fn g4_selfcheck_veto_clean_and_warm_hw() {
    let home = isolated_home();
    let mut gpu = init();
    let policy = owned_policy(&gpu);
    assert!(
        matches!(
            policy,
            OwnedDecodePolicy::TryQualifiedGfx1100 | OwnedDecodePolicy::TryQualifiedGfx1201
        ),
        "the owned route is not selected on this card/env: {policy:?}"
    );
    let mut b = load(&mut gpu);
    ensure_decode_arena(&mut gpu, &mut b).expect("decode arena");
    clear_memos(&home);

    // ---- 1. a planted fault must make the check mismatch, decline the load and record a veto -------------
    lab::clear();
    let mut caught = None;
    for mode in [SelfCheckPlant::DropAcquires, SelfCheckPlant::DropWaits] {
        clear_memos(&home);
        lab::set_selfcheck_plant(Some(mode));
        let l = run_load(&mut b, &mut gpu);
        let s = l.stats.as_ref().expect("owned stats");
        eprintln!(
            "plant {mode:?}: runs {} steps {} vetoes {} last: {:?}",
            s.selfcheck.runs, s.selfcheck.steps, s.selfcheck.vetoes_recorded, s.selfcheck.last
        );
        if s.selfcheck.vetoes_recorded == 1 {
            caught = Some((mode, l));
            break;
        }
        assert!(
            s.first_failure.is_none(),
            "plant {mode:?} faulted the device: {:?}",
            s.first_failure
        );
    }
    let (mode, planted) = caught.expect("a planted fault must make the K-step check mismatch");
    let s = planted.stats.as_ref().unwrap();
    assert_eq!(
        (s.selfcheck.runs, s.selfcheck.steps, s.selfcheck.memo_veto),
        (1, 2 * K_STEPS, 0),
        "{:?}",
        s.selfcheck
    );
    match &s.first_decline {
        Some((DeclineScope::LoadSticky, DeclineReason::SelfCheckVeto(why), _)) => {
            eprintln!("veto declined the load: {why}")
        }
        other => panic!("expected a load-sticky SelfCheckVeto, got {other:?}"),
    }
    assert!(s.load_sticky.is_some());
    assert_eq!(
        (s.counters.owned_steps, s.counters.submits),
        (0, 0),
        "no owned token may run after a veto: {:?}",
        s.counters
    );
    assert!(s.first_failure.is_none() && !s.quarantined);
    assert!(
        planted.routes.iter().all(|r| !is_owned(r)),
        "every token of the vetoed load runs on the incumbent: {:?}",
        planted.routes
    );
    let veto = memos(&home);
    assert_eq!(veto.len(), 1, "exactly one memo: {veto:?}");
    let (name, memo) = &veto[0];
    assert_eq!(
        (memo.verdict, memo.source),
        (Verdict::Veto, VetoSource::SelfCheck)
    );
    assert_eq!(memo.program.len(), 64, "the real program digest is the key");
    eprintln!("veto memo {name}: {}", memo.detail);

    // ---- 2. the next load declines on the memo with no device work -------------------------------------------
    let next = run_load(&mut b, &mut gpu);
    let n = next.stats.as_ref().expect("owned stats");
    assert_eq!(
        (n.selfcheck.runs, n.selfcheck.steps, n.selfcheck.memo_veto),
        (0, 0, 1),
        "the vetoed load must decide from the memo alone: {:?}",
        n.selfcheck
    );
    assert!(matches!(
        n.first_decline,
        Some((DeclineScope::LoadSticky, DeclineReason::SelfCheckVeto(_), _))
    ));
    assert_eq!(
        (n.counters.owned_steps, n.counters.submits),
        (0, 0),
        "{:?}",
        n.counters
    );
    assert!(next.routes.iter().all(|r| !is_owned(r)));
    let veto_decision_ms = n.selfcheck.last_decision_ms.expect("decision time");
    // The vetoed load served the same tokens on the incumbent: same logits as the first vetoed load.
    assert_eq!(
        next.logits, planted.logits,
        "the incumbent serves the same logits on both vetoed loads"
    );

    // ---- 3. a clean check admits: plant off, memo deleted (deleting it re-runs the check) ---------------------
    lab::set_selfcheck_plant(Some(SelfCheckPlant::Off));
    clear_memos(&home);
    let clean = run_load(&mut b, &mut gpu);
    let c = clean.stats.as_ref().expect("owned stats");
    assert_eq!(
        (
            c.selfcheck.runs,
            c.selfcheck.steps,
            c.selfcheck.vetoes_recorded
        ),
        (1, 2 * K_STEPS, 0),
        "{:?}",
        c.selfcheck
    );
    assert!(
        c.first_decline.is_none() && c.first_failure.is_none(),
        "declined {:?} failed {:?}",
        c.first_decline,
        c.first_failure
    );
    assert!(
        clean.routes[1..].iter().all(is_owned),
        "every token after the warm token runs owned: {:?}",
        clean.routes
    );
    assert_eq!(
        c.counters.owned_steps as usize,
        DECODED - 1,
        "{:?}",
        c.counters
    );
    assert!(c.counters.is_clean(), "{:?}", c.counters);
    let note = memos(&home);
    assert_eq!(note.len(), 1, "{note:?}");
    assert_eq!(
        (note[0].1.verdict, note[0].1.source),
        (Verdict::Clean, VetoSource::SelfCheck)
    );
    // The check restored the state exactly: the vetoed loads' tokens (the incumbent) and the checked load's
    // (owned) are the same logits, bit for bit.
    assert_eq!(
        clean.logits, planted.logits,
        "owned-after-check serves the incumbent's logits bit for bit"
    );
    let added_decision = c.selfcheck.last_decision_ms.expect("decision ms");
    let added_run = c.selfcheck.last_run_ms.expect("run ms");

    // ---- 4. the warm load decides from the memo --------------------------------------------------------------
    let warm = run_load(&mut b, &mut gpu);
    let w = warm.stats.as_ref().expect("owned stats");
    assert_eq!(
        (w.selfcheck.runs, w.selfcheck.steps, w.selfcheck.memo_clean),
        (0, 0, 1),
        "{:?}",
        w.selfcheck
    );
    assert!(w.first_decline.is_none() && w.first_failure.is_none());
    assert!(warm.routes[1..].iter().all(is_owned));
    assert_eq!(
        warm.logits, clean.logits,
        "the memo-admitted load serves the checked load's logits bit for bit"
    );
    let warm_decision_ms = w.selfcheck.last_decision_ms.expect("decision ms");

    eprintln!(
        "== G4 SELFCHECK COST ({:?}, {:?} KV, plant {mode:?}) ==",
        policy,
        codec()
    );
    eprintln!(
        "added first-load: {:.1} ms = decision {:.1} ms (home, identity, memo) + check {:.1} ms \
         (strict twin lowering, journal, {} steps x 2 plans, digests, memo write)",
        added_decision + added_run,
        added_decision,
        added_run,
        K_STEPS
    );
    eprintln!(
        "warm-load decision: clean memo {warm_decision_ms:.2} ms, veto memo {veto_decision_ms:.2} ms"
    );
    eprintln!(
        "first owned token wall: checked load {:.1} ms vs memo-admitted load {:.1} ms (token 1 carries the prepare)",
        clean.token_ms[1], warm.token_ms[1]
    );
    lab::clear();
}

#[test]
#[ignore = "run with HIPFIRE_INKLING2_OWNED_DECODE=0 on a card, with INKLING2_MQ4"]
fn g4_selfcheck_kill_switch_hw() {
    assert_eq!(
        std::env::var("HIPFIRE_INKLING2_OWNED_DECODE").as_deref(),
        Ok("0"),
        "this test is the kill-switch arm"
    );
    let home = isolated_home();
    clear_memos(&home);
    let mut gpu = init();
    let mut b = load(&mut gpu);
    ensure_decode_arena(&mut gpu, &mut b).expect("decode arena");
    lab::clear();
    // The switch overrides every opt-in (also the lab gfx1201 / Halo ones the process may carry), and even a
    // plant in the lab seam must not be reached: no policy, no controller, no check.
    assert_eq!(
        owned_policy(&gpu),
        OwnedDecodePolicy::Incumbent,
        "HIPFIRE_INKLING2_OWNED_DECODE=0 must leave only the incumbent on every arch"
    );
    lab::set_selfcheck_plant(Some(SelfCheckPlant::DropAcquires));
    let l = run_load(&mut b, &mut gpu);
    assert!(
        l.stats.is_none(),
        "the kill switch took the owned route out of the load: {:?}",
        l.stats
    );
    assert!(l.routes.iter().all(|r| !is_owned(r)), "{:?}", l.routes);
    assert!(
        memos(&home).is_empty(),
        "the kill switch bypasses the memo: {:?}",
        memos(&home)
    );
    lab::clear();
}

/// The product default's eager prepare of the load's bucket programs (A+) and their self-check at the first
/// position of each bucket (B1), on one loaded model with an isolated `HIPFIRE_HOME`:
///
/// 1. **A fresh home**: the first owned step prepares one program per bucket and decides every one of them
///    (checked on the device, or admitted on a clean memo of an identical program: the memo is keyed by the
///    program digest, not the bucket); no later token of the load prepares or checks anything, and the two
///    bucket edges the tokens cross (128/129, 192/193) are switches to resident programs.
/// 2. **The next load of the same home** decides every program from its memo (no check run, no check step) and
///    serves the same logits bit for bit: the check at the forged position put the state back exactly.
#[test]
#[ignore = "needs a card (exact gfx1100 or exact gfx1201) and INKLING2_MQ4"]
fn g4_resident_preload_checks_every_bucket_ahead_hw() {
    /// Prompt and served tokens: the served positions 120..219 cross two bucket edges.
    const WIDE_PROMPT: usize = 120;
    const WIDE_DECODED: usize = 100;
    /// Every bucket of this load is at least `K_STEPS` positions wide, so every check is a full one (a short
    /// check records no memo, and a load would then run it again).
    const WIDE_MAX_SEQ: usize = 8192;
    let home = isolated_home();
    let mut gpu = init();
    let policy = owned_policy(&gpu);
    assert!(
        matches!(
            policy,
            OwnedDecodePolicy::TryQualifiedGfx1100 | OwnedDecodePolicy::TryQualifiedGfx1201
        ),
        "the owned route is not selected on this card/env: {policy:?}"
    );
    let mut b = load_with(&mut gpu, WIDE_MAX_SEQ);
    ensure_decode_arena(&mut gpu, &mut b).expect("decode arena");
    lab::clear();
    clear_memos(&home);
    let buckets = hipfire_arch_inkling2::decode_step::plan_decode_step_buckets(&b, &gpu)
        .expect("one plan per bucket")
        .len() as u64;
    assert!(
        buckets >= 3,
        "the load must have the edges the tokens cross"
    );

    // ---- 1. a fresh home: every program is prepared and decided in the first owned step ----------------------
    let first = run_load_with(&mut b, &mut gpu, WIDE_PROMPT, WIDE_DECODED, true);
    let s = first.stats.as_ref().expect("owned stats");
    assert!(
        s.first_decline.is_none() && s.first_failure.is_none(),
        "declined {:?} failed {:?}",
        s.first_decline,
        s.first_failure
    );
    assert!(first.routes[1..].iter().all(is_owned), "{:?}", first.routes);
    let (runs, memo, prepares, hits) = first.after[1];
    assert_eq!(
        prepares, buckets,
        "the first owned step prepared one program per bucket"
    );
    assert_eq!(
        (runs + memo, hits),
        (buckets, 0),
        "every program decided: {:?}",
        s.selfcheck
    );
    assert!(runs >= 1, "a fresh home checks on the device");
    assert!(
        first.after[2..]
            .iter()
            .all(|a| (a.0, a.1, a.2) == (runs, memo, prepares)),
        "no check and no prepare on the request path: {:?}",
        first.after
    );
    assert_eq!(
        first.after.last().expect("tokens").3,
        2,
        "the 128/129 and 192/193 edges are served from the resident programs"
    );
    assert_eq!(s.resident as u64, buckets);
    assert!(s.counters.is_clean(), "{:?}", s.counters);
    let notes = memos(&home);
    assert!(
        !notes.is_empty()
            && notes
                .iter()
                .all(|(_, m)| (m.verdict, m.source) == (Verdict::Clean, VetoSource::SelfCheck)),
        "{notes:?}"
    );
    eprintln!(
        "resident preload, fresh home: {buckets} programs, {runs} checked on the device, {memo} on a memo; token 1 wall {:.0} ms",
        first.token_ms[1]
    );

    // ---- 2. the next load of the same home decides everything from the memo, except the program the first --------
    // owned token prepares itself. That token lands at position 121, seven positions before the edge of its
    // bucket, and a program first prepared inside a request checks at the live position (not at the first
    // position of its bucket): the check has 7 steps, fewer than K, so it records no memo and runs again at every
    // load that starts there. The load hook (`prepare_owned_at_load`, what the daemon runs) executes that step at
    // position 1, 127 positions from the edge, so its check is a full one and is memoized.
    let second = run_load_with(&mut b, &mut gpu, WIDE_PROMPT, WIDE_DECODED, true);
    let w = second.stats.as_ref().expect("owned stats");
    assert_eq!(
        w.selfcheck.runs + w.selfcheck.memo_clean,
        buckets,
        "every program decided: {:?}",
        w.selfcheck
    );
    assert!(
        w.selfcheck.runs <= 1 && w.selfcheck.memo_clean >= buckets - 1,
        "at most the first token's own program is checked again: {:?}",
        w.selfcheck
    );
    assert!(
        w.selfcheck.steps <= w.selfcheck.runs * 2 * (K_STEPS - 1),
        "a check that ran again was a short one (no memo is recorded below K steps): {:?}",
        w.selfcheck
    );
    assert!(w.first_decline.is_none() && w.first_failure.is_none());
    assert_eq!(w.counters.prepares, buckets);
    assert_eq!(
        second.logits, first.logits,
        "the memo-admitted load serves the checked load's logits bit for bit"
    );
    lab::clear();
}

/// The load-time owned preparation (`prepare_owned_at_load`, what the daemon runs before it reports `loaded`):
/// on a fresh home it prepares one program per bucket and decides every one of them (device check or clean
/// memo), leaves the session fresh, and the requests that follow run their prefill, cross the bucket edges and
/// serve every token owned (the load's warm token already ran) with no self-check of their own and logits
/// bit-identical to the lazy path's.
#[test]
#[ignore = "needs a card (exact gfx1100 or exact gfx1201) and INKLING2_MQ4"]
fn g4_load_time_owned_preparation_leaves_no_check_for_the_requests_hw() {
    const WIDE_PROMPT: usize = 120;
    const WIDE_DECODED: usize = 100;
    const WIDE_MAX_SEQ: usize = 8192;
    let home = isolated_home();
    let mut gpu = init();
    let policy = owned_policy(&gpu);
    assert!(
        matches!(
            policy,
            OwnedDecodePolicy::TryQualifiedGfx1100 | OwnedDecodePolicy::TryQualifiedGfx1201
        ),
        "the owned route is not selected on this card/env: {policy:?}"
    );
    let mut b = load_with(&mut gpu, WIDE_MAX_SEQ);
    lab::clear();
    clear_memos(&home);
    ensure_decode_arena(&mut gpu, &mut b).expect("decode arena");
    let buckets = hipfire_arch_inkling2::decode_step::plan_decode_step_buckets(&b, &gpu)
        .expect("one plan per bucket")
        .len();

    // The load: warm token, first owned step, every bucket's program and its check, session reset.
    let prep =
        prepare_owned_at_load(&mut b, &mut gpu).expect("the session reset after the preparation");
    let resident = prep
        .resident()
        .expect("the preparation applies to this load");
    assert_eq!(resident, buckets, "one resident program per bucket");
    let hipfire_arch_inkling2::owned_load_report::OwnedLoadPrep::Ran(report) = &prep else {
        unreachable!("resident() is Some only for a ran preparation")
    };
    assert!(report.abandoned.is_none(), "{:?}", report.abandoned);
    assert!(
        matches!(
            report.pregrow,
            hipfire_arch_inkling2::owned_load_report::ScratchPregrow::Grown { .. }
        ),
        "the shared prefill scratch is pre-grown before the programs: {:?}",
        report.pregrow
    );
    assert_eq!(report.rows.len(), buckets, "one report row per bucket");
    assert!(
        report
            .rows
            .iter()
            .all(|r| r.outcome.is_clean() && r.digest.is_some()),
        "every bucket program is vetted: {:?}",
        report.rows
    );
    let s = owned_stats(&b).expect("owned stats");
    assert_eq!(
        s.selfcheck.runs + s.selfcheck.memo_clean,
        buckets as u64,
        "every program decided at the load: {:?}",
        s.selfcheck
    );
    assert!(s.selfcheck.runs >= 1, "a fresh home checks on the device");
    assert!(s.first_decline.is_none() && s.first_failure.is_none());
    assert_eq!(
        (b.state.seq_pos, b.gpu_state.as_ref().unwrap().seq_pos),
        (0, 0),
        "the first request sees a fresh session"
    );
    let checked = s.selfcheck.runs;

    // A request on the prepared load: the scratch was pre-grown at the load, so its prefill retires none of the
    // programs prepared there.
    let toks = tokens(WIDE_PROMPT + WIDE_DECODED);
    forward_prefill_gpu(
        &mut b,
        &mut gpu,
        &toks[..WIDE_PROMPT],
        0,
        PrefillLogits::None,
    )
    .expect("prefill");
    let (mut digests, mut routes, mut logits) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..WIDE_DECODED {
        forward_plain_ar_gpu(
            &mut b,
            &mut gpu,
            toks[WIDE_PROMPT + i],
            WIDE_PROMPT + i,
            &mut logits,
        )
        .expect("decode");
        digests.push(digest(&logits));
        routes.push(serve_stats(&b).expect("served").last_route.expect("route"));
    }
    let s = owned_stats(&b).expect("owned stats");
    assert!(
        routes.iter().all(is_owned),
        "every token of the request is owned, the warm token ran at the load: {routes:?}"
    );
    assert_eq!(
        s.selfcheck.runs, checked,
        "no self-check ran on the request path: {:?}",
        s.selfcheck
    );
    assert!(s.first_decline.is_none() && s.first_failure.is_none());
    assert!(s.counters.is_clean(), "{:?}", s.counters);

    // The same tokens on the lazy path (no eager prepare; the memo decides): bit-identical logits.
    let lazy = run_load_with(&mut b, &mut gpu, WIDE_PROMPT, WIDE_DECODED, false);
    assert_eq!(
        lazy.logits, digests,
        "the load-time preparation changes no logit"
    );
    lab::clear();
}
