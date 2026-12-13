// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Halo default-on hardware test (exact gfx1151, PRODUCT build, no lab feature, no `HIPFIRE_LAB_*` variable): the
//! owned whole-step decode program is the default one-row decode there, strict (`UnreceiptedSystem`: WaitIdle +
//! System at every boundary; no G4 attach, no receipt, no device identity), and the kill switch
//! `HIPFIRE_INKLING2_OWNED_DECODE=0` restores the incumbent eager route with the bound PM mix.
//!
//! One load per process (the policy is resolved once per process spelling of the kill switch). `n` served tokens
//! cross the 128/129 bucket edge; per KV codec (`INKLING2_KV=f16|q8`):
//!
//! * kill switch unset: the default policy is `StrictGfx1151`, the allocation registry records, the first token of
//!   every bucket entered is the frozen eager warm token (committed normally, never a fallback), and every other
//!   token is one owned submit: `owned_steps == submits == retired == commits == n - warm tokens > 0`,
//!   `fallback_tokens == 0`, `plan_declines == 0`, no decline, no failure, no G4 admission.
//! * `HIPFIRE_INKLING2_OWNED_DECODE=0`: the default policy is the incumbent, the registry is off, no owned stats
//!   exist (`owned_steps == 0`), no step is owned, and every token runs the eager route.
//!
//! In both arms the logits of every step are bitwise the stock eager decode's, so the two processes' logits are
//! bitwise equal; each step's digest is printed as `HALO-DEFAULT-DIGEST` (and appended to `HALO_DEFAULT_DIGEST_OUT`)
//! for the cross-process comparison. The first-load wall of each arm (weights upload, first token, and the first
//! owned token, which provisions the receipt corpus) is printed as `HALO-DEFAULT-WALL`. The route is logged on
//! stderr (`decode backend: owned whole-step railgun program (StrictGfx1151)`), so run with `--nocapture`.
//!
//! ```sh
//! INKLING2_MQ4=... INKLING2_KV=f16|q8 \
//!   cargo test --release -p hipfire-arch-inkling2 --test halo_default_hw -- \
//!   --ignored --nocapture --test-threads=1 --exact halo_default_owned_decode
//! ```
//! `HIPFIRE_GRAPH` / `HIPFIRE_AR_GRAPH` / `HIPFIRE_REPLAY_BACKEND` must be unset (they pin the serve route). Use an
//! isolated `HIPFIRE_HOME` and kernel cache; the receipt corpus is provisioned by the first owned attempt
//! (`railgun-jit-corpus` beside the test executable, in `$HIPFIRE_HOME/bin` or on `PATH`). `HALO_DEFAULT_CAP`
//! (default 2053) is the load's `max_seq`.

#[path = "decode_step_hw.rs"]
#[allow(dead_code)]
mod oracle;

use hipfire_arch_inkling2::arch_model::Inkling2State;
use hipfire_arch_inkling2::config::Inkling2Config;
use hipfire_arch_inkling2::decode_serve::{
    owned_default_policy, owned_registry_prelude, owned_stats, OWNED_ENV,
};
use hipfire_arch_inkling2::gpu::upload;
use hipfire_arch_inkling2::weights::Inkling2Weights;
use hipfire_arch_inkling2::{
    forward_decode_gpu, forward_plain_ar_gpu, forward_prefill_gpu, release_decode_graph,
    serve_stats, EagerReason, Inkling2Bundle, Inkling2KvCodec, OwnedDecodePolicy, PrefillLogits,
    ServeRoute,
};
use hipfire_runtime::hfq::HfqFile;
use oracle::{f32_bytes, reset, sha, tokens};
use rdna_compute::Gpu;
use std::time::Instant;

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
    std::env::var("HALO_DEFAULT_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(12)
}

fn cap() -> usize {
    std::env::var("HALO_DEFAULT_CAP")
        .ok()
        .map(|s| s.parse().expect("HALO_DEFAULT_CAP"))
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
#[ignore = "needs the typed-XTS artifact, the corpus tool and an exact gfx1151 (Strix Halo) card"]
fn halo_default_owned_decode() {
    let (n, killed, codec) = (n_tokens(), killed(), codec());
    for var in [
        "HIPFIRE_GRAPH",
        "HIPFIRE_AR_GRAPH",
        "HIPFIRE_REPLAY_BACKEND",
        "HIPFIRE_LAB_INKLING2_OWNED_LEDGER",
        "HIPFIRE_LAB_INKLING2_OWNED_CORPUS",
        "HIPFIRE_LAB_INKLING2_HALO_ROUTER_PM",
    ] {
        assert!(std::env::var_os(var).is_none(), "{var} must be unset");
    }
    let t_start = Instant::now();
    let mut gpu = Gpu::init().expect("gpu");
    assert!(gpu.arch_caps.is_gfx1151(), "exact gfx1151 only");
    assert!(
        hipfire_arch_inkling2::gfx1151_unpinned_eager(&gpu).is_some(),
        "the Halo route runs only on an unpinned gfx1151 load"
    );
    let policy = owned_default_policy(&gpu.arch_caps);
    let want_policy = if killed {
        OwnedDecodePolicy::Incumbent
    } else {
        OwnedDecodePolicy::StrictGfx1151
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

    let init_wall = t_start.elapsed();
    let t_load = Instant::now();
    let mut b = load_kv(&mut gpu, cap(), codec);
    let load_wall = t_load.elapsed();
    let toks = tokens(512);
    // Start so the run crosses the 128 / 129 bucket edge: two buckets, two prepares.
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
    let mut walls = Vec::new();
    for i in 0..n {
        let p = start + i;
        let mut l = Vec::new();
        let t = Instant::now();
        forward_plain_ar_gpu(&mut b, &mut gpu, toks[p], p, &mut l)
            .unwrap_or_else(|e| panic!("served token at {p}: {e}"));
        walls.push(t.elapsed());
        rows.push(bits(&l));
        routes.push(serve_stats(&b).expect("stats").last_route.expect("route"));
    }
    let counts = serve_stats(&b).expect("stats").counts;
    println!(
        "HALO-DEFAULT codec {codec:?} killed {killed} n {n} policy {policy:?} counts {counts:?}"
    );
    for (i, r) in routes.iter().enumerate() {
        println!("  token {i} (pos {}): {r:?}", start + i);
    }
    // First-load wall: device init, weights upload and the first served token (the frozen eager warm token on the
    // default arm), with the second token broken out (the first owned token: it provisions the receipt corpus
    // and prepares the program on the default arm).
    println!(
        "HALO-DEFAULT-WALL codec {codec:?} killed {killed} init_ms {:.1} load_ms {:.1} first_token_ms {:.1} \
         second_token_ms {:.1} first_load_wall_ms {:.1}",
        init_wall.as_secs_f64() * 1e3,
        load_wall.as_secs_f64() * 1e3,
        walls[0].as_secs_f64() * 1e3,
        walls.get(1).map_or(0.0, |d| d.as_secs_f64() * 1e3),
        (init_wall + load_wall + walls[0]).as_secs_f64() * 1e3
    );

    if killed {
        // The incumbent eager route and its (absent) registry: no owned state, no owned step.
        assert!(
            owned_stats(&b).is_none(),
            "no owned stats under the kill switch"
        );
        assert!(
            routes.iter().all(|r| matches!(r, ServeRoute::Eager(_))),
            "every token runs the eager route under the kill switch: {routes:?}"
        );
        assert!(
            routes
                .iter()
                .all(|r| *r != ServeRoute::Eager(EagerReason::OwnedWarm)),
            "no owned warm token under the kill switch"
        );
        println!("HALO-DEFAULT-KILLED owned_steps 0 (no owned stats), eager route serves");
    } else {
        let s = owned_stats(&b).expect("owned stats under the default");
        let c = s.counters;
        println!(
            "HALO-DEFAULT-OWNED codec {codec:?} counters {c:?} warm_steps {} first_decline {:?} first_failure {:?}",
            s.warm_steps, s.first_decline, s.first_failure
        );
        assert!(s.first_failure.is_none(), "failed: {:?}", s.first_failure);
        assert!(s.first_decline.is_none(), "declined: {:?}", s.first_decline);
        assert!(s.session_sticky.is_none() && s.load_sticky.is_none());
        let warm = routes
            .iter()
            .filter(|r| **r == ServeRoute::Eager(EagerReason::OwnedWarm))
            .count() as u64;
        assert_eq!(warm, 2, "one frozen warm token per bucket entered");
        assert_eq!(s.warm_steps, warm);
        let owned = n as u64 - warm;
        assert!(owned > 0);
        assert_eq!(
            (
                c.owned_steps,
                c.submits,
                c.retired,
                c.commits,
                c.fallback_tokens,
                c.plan_declines
            ),
            (owned, owned, owned, owned, 0, 0),
            "owned_steps == submits == retired == commits == N - warm tokens, fallback 0"
        );
        assert_eq!(c.prepares, 2, "one prepare per bucket entered");
        assert!(c.is_clean());
        assert_eq!(
            routes.iter().filter(|r| **r == ServeRoute::Owned).count() as u64,
            owned
        );
        println!(
            "HALO-DEFAULT-ATTACH codec {codec:?} owned_steps {owned} submits {owned} warm {warm} fallback 0"
        );
    }

    assert_eq!(rows, eager_rows, "served logits bitwise stock eager");
    for (i, row) in rows.iter().enumerate() {
        let f: Vec<f32> = row.iter().map(|b| f32::from_bits(*b)).collect();
        let line = format!(
            "HALO-DEFAULT-DIGEST codec {codec:?} step{i} pos{} {}",
            start + i,
            sha(f32_bytes(&f))
        );
        println!("{line}");
        if let Some(path) = std::env::var_os("HALO_DEFAULT_DIGEST_OUT") {
            use std::io::Write;
            let mut out = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .expect("digest file");
            writeln!(out, "{line}").expect("digest write");
        }
    }
    println!("HALO-DEFAULT logits of all {n} steps bitwise equal to stock eager");
}
