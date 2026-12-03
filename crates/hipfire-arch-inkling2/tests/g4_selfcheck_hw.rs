// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! G4-PORTABLE-VERDICT T4, the veto authority of the owned decode program: the K-step bitwise self-check
//! (`owned_selfcheck`) on the real route, end to end on a card (exact gfx1100, or exact gfx1201 with
//! `HIPFIRE_LAB_INKLING2_OWNED_GFX1201=1`).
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
//! `g4_selfcheck_kill_switch_hw` (run with `HIPFIRE_INKLING2_OWNED_DECODE=0`) proves the kill switch bypasses
//! everything: no memo, no check step.
//!
//! GPU runs go through the fabric (`--lever inkling --campaign upward-default-fast`), with an isolated `HOME` and
//! `HIPFIRE_HOME`; `HIPFIRE_GRAPH` / `HIPFIRE_AR_GRAPH` must not be `0`.
//!
//! ```sh
//! HIPFIRE_HOME=<isolated dir> INKLING2_MQ4=.../inkling2-mini-xts-c.hfq \
//!   cargo test --release -p hipfire-arch-inkling2 --features lab --test g4_selfcheck_hw -- \
//!   --ignored --nocapture --test-threads=1 --exact g4_selfcheck_veto_clean_and_warm_hw
//! # R9700: add HIPFIRE_LAB_INKLING2_OWNED_GFX1201=1.  Q8 KV: add INKLING2_SELFCHECK_KV=q8.
//! # kill switch: HIPFIRE_INKLING2_OWNED_DECODE=0 ... --exact g4_selfcheck_kill_switch_hw
//! ```
#![cfg(feature = "lab")]

use std::path::PathBuf;
use std::time::Instant;

use hipfire_arch_inkling2::arch_model::{Inkling2Bundle, Inkling2State};
use hipfire_arch_inkling2::config::Inkling2Config;
use hipfire_arch_inkling2::decode_serve::{
    owned_default_policy, owned_glue::OwnedStats, owned_registry_prelude, owned_stats,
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
    let art = std::env::var("INKLING2_MQ4").expect("set INKLING2_MQ4 to the typed-XTS .hfq");
    let hfq = HfqFile::open(std::path::Path::new(&art)).expect("open artifact");
    let cfg = Inkling2Config::from_metadata_json(&hfq.metadata_json).expect("config");
    let weights = Inkling2Weights::load(&hfq, &cfg).expect("weights");
    let (gw, gs) = upload(&weights, &cfg, gpu, MAX_SEQ, codec()).expect("upload");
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
/// memo is the only thing a load inherits), a reset session, the prompt, then `DECODED` plain-AR tokens.
struct Load {
    /// Logits digest of every served token.
    logits: Vec<[u8; 32]>,
    /// Wall ms of every served token (token 0 is R's warm token; token 1 carries the owned prepare).
    token_ms: Vec<f64>,
    routes: Vec<ServeRoute>,
    stats: Option<OwnedStats>,
}

fn run_load(b: &mut Inkling2Bundle, gpu: &mut Gpu) -> Load {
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
    let toks = tokens(PROMPT + DECODED);
    forward_prefill_gpu(b, gpu, &toks[..PROMPT], 0, PrefillLogits::None).expect("prefill");
    let mut out = Load {
        logits: Vec::new(),
        token_ms: Vec::new(),
        routes: Vec::new(),
        stats: None,
    };
    let mut logits = Vec::new();
    for i in 0..DECODED {
        let t = Instant::now();
        forward_plain_ar_gpu(b, gpu, toks[PROMPT + i], PROMPT + i, &mut logits).expect("decode");
        out.token_ms.push(t.elapsed().as_secs_f64() * 1e3);
        out.logits.push(digest(&logits));
        out.routes
            .push(serve_stats(b).expect("served").last_route.expect("route"));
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
#[ignore = "needs a card (exact gfx1100, or gfx1201 with HIPFIRE_LAB_INKLING2_OWNED_GFX1201=1) and INKLING2_MQ4"]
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
    // Even a veto planted in the lab seam must not be reached.
    lab::set_selfcheck_plant(Some(SelfCheckPlant::DropAcquires));
    let l = run_load(&mut b, &mut gpu);
    match l.stats {
        // The kill switch took the owned route out of the load: no controller, no check.
        None => {}
        // The lab gfx1201 opt-in keeps the owned route selected under the switch; the check is bypassed.
        Some(s) => {
            assert_eq!(
                (
                    s.selfcheck.runs,
                    s.selfcheck.steps,
                    s.selfcheck.memo_veto,
                    s.selfcheck.memo_clean
                ),
                (0, 0, 0, 0),
                "{:?}",
                s.selfcheck
            );
            assert!(s.selfcheck.bypassed >= 1, "{:?}", s.selfcheck);
        }
    }
    assert!(
        memos(&home).is_empty(),
        "the kill switch bypasses the memo: {:?}",
        memos(&home)
    );
    lab::clear();
}
