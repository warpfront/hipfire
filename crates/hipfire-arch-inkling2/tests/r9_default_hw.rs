// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! R9700 default-on hardware test (exact gfx1201, PRODUCT build, no lab feature, no `HIPFIRE_LAB_*` variable): the
//! owned whole-step decode program is the default one-row decode there, served under the G4 authority the card
//! earns (`ExactOrigin` on the origin board, `RedlineParity` elsewhere) after the first-load self-check, and the
//! kill switch `HIPFIRE_INKLING2_OWNED_DECODE=0` restores the incumbent retained PM4 route.
//!
//! One load per process (the policy is resolved once per process spelling of the kill switch). `n` served tokens
//! cross the 128/129 bucket edge; per KV codec (`INKLING2_KV=f16|q8`):
//!
//! * kill switch unset: the default policy is `TryQualifiedGfx1201`, the allocation registry records, the load's
//!   first token is the incumbent's eager warm token, and every later token is one owned submit:
//!   `owned_steps == g4_admitted_steps == submits == retired == commits == n - 1 > 0`, `fallback_tokens == 0`, no
//!   decline, no failure, the self-check ran or was decided by its memo and recorded no veto, no PM4 replay.
//! * `HIPFIRE_INKLING2_OWNED_DECODE=0`: the default policy is the incumbent, the registry is off, no owned stats
//!   exist (`owned_steps == 0`), no step is owned, and the incumbent PM4 route serves every post-warm token.
//!
//! In both arms the logits of every step are bitwise the stock eager decode's, so the two processes' logits are
//! bitwise equal; each step's digest is printed as `R9-DEFAULT-DIGEST` (and appended to `R9_DEFAULT_DIGEST_OUT`)
//! for the cross-process comparison. The attach itself is logged on stderr (`owned G4 attach: authority=...`,
//! `decode backend: owned whole-step railgun program`, `owned G4 self-check clean`), so run with `--nocapture`.
//!
//! ```sh
//! HIPFIRE_REPLAY_BACKEND=redline HIPFIRE_REPLAY_TRANSPORT=pm4 INKLING2_MQ4=... INKLING2_KV=f16|q8 \
//!   cargo test --release -p hipfire-arch-inkling2 --test r9_default_hw -- \
//!   --ignored --nocapture --test-threads=1 --exact r9_default_owned_decode
//! ```
//! `HIPFIRE_GRAPH` / `HIPFIRE_AR_GRAPH` must be unset (they kill the serve route). Use an isolated `HIPFIRE_HOME` and
//! kernel cache; the receipt corpus is provisioned by the first owned attempt (`railgun-jit-corpus` beside the
//! test executable, in `$HIPFIRE_HOME/bin` or on `PATH`). `R9_DEFAULT_CAP` (default 2053) is the load's `max_seq`.

#[path = "decode_step_hw.rs"]
#[allow(dead_code)]
mod oracle;

use hipfire_arch_inkling2::arch_model::Inkling2State;
use hipfire_arch_inkling2::config::Inkling2Config;
use hipfire_arch_inkling2::decode_replay::{pm4_dev_opt_in, Pm4Route};
use hipfire_arch_inkling2::decode_serve::{
    owned_default_policy, owned_registry_prelude, owned_stats, OWNED_ENV,
};
use hipfire_arch_inkling2::gpu::upload;
use hipfire_arch_inkling2::weights::Inkling2Weights;
use hipfire_arch_inkling2::{
    forward_decode_gpu, forward_plain_ar_gpu, forward_prefill_gpu, release_decode_graph,
    serve_stats, Inkling2Bundle, Inkling2KvCodec, OwnedDecodePolicy, PrefillLogits, ServeRoute,
};
use hipfire_runtime::hfq::HfqFile;
use oracle::{f32_bytes, reset, sha, tokens};
use rdna_compute::Gpu;

fn codec() -> Inkling2KvCodec {
    match std::env::var("INKLING2_KV").as_deref() {
        Ok("q8") => Inkling2KvCodec::Q8,
        Ok("f16") | Err(_) => Inkling2KvCodec::F16,
        Ok(o) => panic!("INKLING2_KV {o}"),
    }
}

fn load_kv(gpu: &mut Gpu, max_seq: usize, codec: Inkling2KvCodec) -> Inkling2Bundle {
    let art = std::env::var("INKLING2_MQ4").expect("set INKLING2_MQ4 to the typed-XTS .hfq");
    let hfq = HfqFile::open(std::path::Path::new(&art)).expect("open artifact");
    let cfg = Inkling2Config::from_metadata_json(&hfq.metadata_json).expect("config");
    let weights = Inkling2Weights::load(&hfq, &cfg).expect("weights");
    let (gw, gs) = upload(&weights, &cfg, gpu, max_seq, codec).expect("upload");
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

fn n_tokens() -> usize {
    std::env::var("R9_DEFAULT_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(12)
}

fn cap() -> usize {
    std::env::var("R9_DEFAULT_CAP")
        .ok()
        .map(|s| s.parse().expect("R9_DEFAULT_CAP"))
        .unwrap_or(2053)
}

/// Whether this process runs with the kill switch set to `0` (any other spelling but `1` / unset is refused by
/// the registry prelude, so it is not a cell of this test).
fn killed() -> bool {
    match std::env::var(OWNED_ENV).as_deref() {
        Ok("0") => true,
        Ok("1") | Err(_) => false,
        Ok(o) => {
            panic!("{OWNED_ENV}={o:?}: this test runs the default (unset / 1) or the kill (0)")
        }
    }
}

#[test]
#[ignore = "needs the typed-XTS artifact, the corpus tool and an exact gfx1201 (R9700) card"]
fn r9_default_owned_decode() {
    let (n, killed, codec) = (n_tokens(), killed(), codec());
    let f16 = codec == Inkling2KvCodec::F16;
    for var in [
        "HIPFIRE_GRAPH",
        "HIPFIRE_AR_GRAPH",
        "HIPFIRE_LAB_INKLING2_OWNED_LEDGER",
        "HIPFIRE_LAB_INKLING2_OWNED_CORPUS",
    ] {
        assert!(std::env::var_os(var).is_none(), "{var} must be unset");
    }
    let mut gpu = Gpu::init().expect("gpu");
    assert!(gpu.arch_caps.is_gfx1201(), "exact gfx1201 only");
    assert!(
        pm4_dev_opt_in(&gpu),
        "needs HIPFIRE_REPLAY_BACKEND=redline HIPFIRE_REPLAY_TRANSPORT=pm4 (the retained PM4 serve route)"
    );
    let policy = owned_default_policy(&gpu.arch_caps);
    let want_policy = if killed {
        OwnedDecodePolicy::Incumbent
    } else {
        OwnedDecodePolicy::TryQualifiedGfx1201
    };
    assert_eq!(
        policy, want_policy,
        "the default policy (kill switch {killed})"
    );
    // The load's registry prelude, as the daemon runs it before the first model allocation.
    owned_registry_prelude(&gpu).expect("owned prelude");
    assert_eq!(
        hip_bridge::registry::enabled(),
        !killed,
        "the allocation registry follows the owned default and its kill switch"
    );

    let mut b = load_kv(&mut gpu, cap(), codec);
    let toks = tokens(512);
    // Start so the run crosses the 128 / 129 bucket edge: two buckets entered, one switch.
    let start = 128 - n / 2;

    // The stock eager decode: the bitwise reference.
    assert!(
        release_decode_graph(&mut b, &mut gpu),
        "release proves retirement"
    );
    reset(&mut b, &mut gpu);
    if start > 0 {
        forward_prefill_gpu(&mut b, &mut gpu, &toks[..start], 0, PrefillLogits::None)
            .expect("prefix");
    }
    let eager_rows: Vec<Vec<u32>> = (0..n)
        .map(|i| {
            let p = start + i;
            bits(&forward_decode_gpu(&mut b, &mut gpu, toks[p], p).expect("eager token"))
        })
        .collect();

    // The served arm: no policy installed; the first step resolves the process default.
    assert!(
        release_decode_graph(&mut b, &mut gpu),
        "release proves retirement"
    );
    reset(&mut b, &mut gpu);
    if start > 0 {
        forward_prefill_gpu(&mut b, &mut gpu, &toks[..start], 0, PrefillLogits::None)
            .expect("prefix");
    }
    let (mut rows, mut routes) = (Vec::new(), Vec::new());
    for i in 0..n {
        let p = start + i;
        let mut l = Vec::new();
        forward_plain_ar_gpu(&mut b, &mut gpu, toks[p], p, &mut l)
            .unwrap_or_else(|e| panic!("served token at {p}: {e}"));
        rows.push(bits(&l));
        routes.push(serve_stats(&b).expect("stats").last_route.expect("route"));
    }
    let counts = serve_stats(&b).expect("stats").counts;
    println!(
        "R9-DEFAULT codec {codec:?} killed {killed} n {n} policy {policy:?} counts {counts:?}"
    );
    for (i, r) in routes.iter().enumerate() {
        println!("  token {i} (pos {}): {r:?}", start + i);
    }
    assert_eq!(
        routes[0],
        ServeRoute::Pm4(Pm4Route::Warm),
        "the load's first token is the incumbent's eager warm token"
    );

    if killed {
        // The incumbent PM4 route and its (absent) registry: no owned state, no owned step.
        assert!(
            owned_stats(&b).is_none(),
            "no owned stats under the kill switch"
        );
        assert!(
            routes.iter().all(|r| *r != ServeRoute::Owned),
            "no owned step under the kill switch"
        );
        assert!(
            counts.pm4_replays + counts.pm4_record_steps >= n as u64 - 1,
            "the incumbent PM4 route serves every post-warm token: {counts:?}"
        );
        println!("R9-DEFAULT-KILLED owned_steps 0 (no owned stats), incumbent PM4 route serves");
    } else {
        let s = owned_stats(&b).expect("owned stats under the default");
        let c = s.counters;
        println!(
            "R9-DEFAULT-OWNED codec {codec:?} counters {c:?} first_decline {:?} first_failure {:?} selfcheck {:?}",
            s.first_decline, s.first_failure, s.selfcheck
        );
        assert!(s.first_failure.is_none(), "failed: {:?}", s.first_failure);
        assert!(s.first_decline.is_none(), "declined: {:?}", s.first_decline);
        let owned = n as u64 - 1;
        assert!(owned > 0);
        assert_eq!(
            (
                c.owned_steps,
                c.g4_admitted_steps,
                c.submits,
                c.retired,
                c.commits,
                c.fallback_tokens,
                c.plan_declines
            ),
            (owned, owned, owned, owned, owned, 0, 0),
            "owned_steps == submits == retired == commits == N - 1, fallback 0"
        );
        // The load's first owned step prepared its own bucket's program and then every other bucket's, ahead of
        // the steps that would need them (each vetted at the first position of its bucket, or admitted on its
        // clean memo): one prepare per bucket of the load, and the 128 / 129 edge is a switch to a resident
        // program that prepares nothing.
        let buckets = hipfire_arch_inkling2::decode_step::plan_decode_step_buckets(&b, &gpu)
            .expect("one plan per bucket")
            .len() as u64;
        assert_eq!(
            c.prepares, buckets,
            "one prepare per bucket of the load, all ahead of the steps"
        );
        assert_eq!(
            c.resident_hits, 1,
            "the edge crossing is served from the map"
        );
        assert_eq!(s.resident as u64, buckets);
        assert!(c.is_clean());
        assert_eq!(
            routes.iter().filter(|r| **r == ServeRoute::Owned).count() as u64,
            owned
        );
        assert_eq!(counts.pm4_replays + counts.pm4_record_steps, 0);
        // The first-load self-check decided every attached program: run on the device, or admitted on its clean
        // memo; never a veto.
        let sc = s.selfcheck;
        assert_eq!(
            (sc.vetoes_recorded, sc.memo_veto, sc.bypassed),
            (0, 0, 0),
            "{sc:?}"
        );
        assert_eq!(
            sc.runs + sc.memo_clean,
            buckets,
            "the self-check decided every attached program, none on the request path: {sc:?}"
        );
        println!(
            "R9-DEFAULT-ATTACH codec {codec:?} owned_steps {owned} submits {owned} fallback 0"
        );
    }

    assert_eq!(rows, eager_rows, "served logits bitwise stock eager");
    for (i, row) in rows.iter().enumerate() {
        let f: Vec<f32> = row.iter().map(|b| f32::from_bits(*b)).collect();
        let line = format!(
            "R9-DEFAULT-DIGEST codec {codec:?} step{i} pos{} {}",
            start + i,
            sha(f32_bytes(&f))
        );
        println!("{line}");
        if let Some(path) = std::env::var_os("R9_DEFAULT_DIGEST_OUT") {
            use std::io::Write;
            let mut out = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .expect("digest file");
            writeln!(out, "{line}").expect("digest write");
        }
    }
    println!("R9-DEFAULT logits of all {n} steps bitwise equal to stock eager");
}
