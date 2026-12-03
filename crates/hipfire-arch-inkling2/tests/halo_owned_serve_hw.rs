// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Halo slice-D W10 hardware smoke (exact gfx1151, lab): the Halo owned route's host integration. The lab
//! opt-in (`OwnedDecodePolicy::TryQualifiedGfx1151`, process spelling `HIPFIRE_LAB_INKLING2_OWNED_HALO=1`)
//! selects the owned whole-step program inside `DecodeServe::step`; the first token of each bucket is the
//! frozen eager warm token, every later token is one strict `UnreceiptedSystem` IB through the I2 Halo window
//! owner (device-wide HIP join, no G4 attach). The test runs `N` tokens across the 128/129 bucket edge and
//! requires
//!
//! * `owned_steps == g4_admitted_steps == submits == retired == commits == N - warm tokens`, `fallback == 0`,
//!   `prepares == buckets entered`, `warm_steps == buckets entered`, no decline, no failure;
//! * the logits of every step bitwise the stock eager decode's (`forward_decode_gpu`) over the same prefix.
//!
//! The owned receipt corpus of the exact-gfx1151 closed body comes from `HALO_OWNED_CORPUS` (a directory of
//! `railgun-jit-corpus from-cache --arch gfx1151 --program inkling2-owned-decode-{f16,q8}[-gu49]-gfx1151`)
//! when set; unset, the runtime resolves it like a user load (beside the installed pack, the per-user one, or
//! built on the first owned attempt with the `railgun-jit-corpus` beside the test executable). The owned
//! program's kernels are loaded before planning on every path, so a fresh kernel cache with a corpus already
//! present is a covered case. With no corpus and no tool the first prepare declines load-sticky ("no receipt
//! corpus"), the eager route runs and the counter assertions fail by design.
//!
//! ```sh
//! INKLING2_MQ4=... INKLING2_KV=f16|q8 [HALO_OWNED_CORPUS=DIR] HIPFIRE_LAB_INKLING2_OWNED_HALO=1 \
//!   cargo test --release -p hipfire-arch-inkling2 --features lab --test halo_owned_serve_hw -- \
//!   --ignored --nocapture --test-threads=1 --exact halo_owned_serve_smoke
//! ```
//! `HIPFIRE_GRAPH` must be unset (it is the kill switch of the serve route).
#![cfg(feature = "lab")]

#[path = "decode_step_hw.rs"]
#[allow(dead_code)]
mod oracle;

use hipfire_arch_inkling2::arch_model::Inkling2State;
use hipfire_arch_inkling2::config::Inkling2Config;
use hipfire_arch_inkling2::decode_serve::{
    install_owned_policy, owned_stats, serve_stats, ServeRoute,
};
use hipfire_arch_inkling2::gpu::upload;
use hipfire_arch_inkling2::owned_program::set_corpus_dir;
use hipfire_arch_inkling2::weights::Inkling2Weights;
use hipfire_arch_inkling2::{
    forward_decode_gpu, forward_plain_ar_gpu, forward_prefill_gpu, EagerReason, Inkling2Bundle,
    Inkling2KvCodec, OwnedDecodePolicy, PrefillLogits,
};
use hipfire_runtime::hfq::HfqFile;
use oracle::{reset, tokens};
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

#[test]
#[ignore = "needs the typed-XTS artifact, the gfx1151 owned receipt corpus and the Halo card"]
fn halo_owned_serve_smoke() {
    if let Some(corpus) = std::env::var_os("HALO_OWNED_CORPUS").filter(|v| !v.is_empty()) {
        set_corpus_dir(corpus);
    }
    assert!(
        std::env::var("HIPFIRE_GRAPH").is_err() && std::env::var("HIPFIRE_AR_GRAPH").is_err(),
        "the serve route needs HIPFIRE_GRAPH / HIPFIRE_AR_GRAPH unset"
    );
    assert!(
        std::env::var("HIPFIRE_REPLAY_BACKEND").is_err(),
        "an explicit HIPFIRE_REPLAY_BACKEND pin is not the unpinned Halo route"
    );
    let n: usize = std::env::var("HALO_OWNED_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(12);
    // The ledger's provenance: recording must be on before the first device allocation.
    hip_bridge::registry::enable_programmatic();
    let mut gpu = Gpu::init().expect("gpu");
    assert!(gpu.arch_caps.is_gfx1151(), "exact gfx1151 only");
    let codec = codec();
    let mut b = load_kv(&mut gpu, 2053, codec);
    let toks = tokens(512);
    // Start so the run crosses the 128 / 129 bucket edge: two buckets, two warm tokens.
    let start = 128 - n / 2;
    let run_prefix = |b: &mut Inkling2Bundle, gpu: &mut Gpu| {
        reset(b, gpu);
        if start > 0 {
            forward_prefill_gpu(b, gpu, &toks[..start], 0, PrefillLogits::None).expect("prefix");
        }
    };

    // Reference: the stock eager decode, the policy not installed yet (this entry never reads it).
    run_prefix(&mut b, &mut gpu);
    let mut eager_rows = Vec::new();
    for i in 0..n {
        let p = start + i;
        let l = forward_decode_gpu(&mut b, &mut gpu, toks[p], p).expect("eager token");
        eager_rows.push(bits(&l));
    }

    // The Halo owned route through the serving entry.
    run_prefix(&mut b, &mut gpu);
    install_owned_policy(&mut b, OwnedDecodePolicy::TryQualifiedGfx1151).expect("policy");
    let mut owned_rows = Vec::new();
    let mut routes = Vec::new();
    for i in 0..n {
        let p = start + i;
        let mut l = Vec::new();
        forward_plain_ar_gpu(&mut b, &mut gpu, toks[p], p, &mut l)
            .unwrap_or_else(|e| panic!("owned token at {p}: {e}"));
        owned_rows.push(bits(&l));
        routes.push(serve_stats(&b).expect("stats").last_route.expect("route"));
    }
    let s = owned_stats(&b).expect("owned stats");
    let c = s.counters;
    println!(
        "halo owned smoke: codec {codec:?} n {n} counters {c:?} warm_steps {} first_decline {:?} first_failure {:?}",
        s.warm_steps, s.first_decline, s.first_failure
    );
    for (i, r) in routes.iter().enumerate() {
        println!("  token {} (pos {}): {r:?}", i, start + i);
    }
    assert!(s.first_decline.is_none(), "declined: {:?}", s.first_decline);
    assert!(s.first_failure.is_none(), "failed: {:?}", s.first_failure);
    let warm = routes
        .iter()
        .filter(|r| **r == ServeRoute::Eager(EagerReason::OwnedWarm))
        .count() as u64;
    assert_eq!(warm, 2, "one frozen warm token per bucket entered");
    assert_eq!(s.warm_steps, warm);
    let owned = n as u64 - warm;
    assert_eq!(
        (
            c.owned_steps,
            c.g4_admitted_steps,
            c.submits,
            c.retired,
            c.commits,
            c.fallback_tokens
        ),
        (owned, owned, owned, owned, owned, 0),
        "owned_steps == submits == retired == commits, fallback 0"
    );
    assert_eq!(c.prepares, 2, "one prepare per bucket entered");
    assert!(c.is_clean());
    assert_eq!(
        routes.iter().filter(|r| **r == ServeRoute::Owned).count() as u64,
        owned
    );
    for (i, (e, o)) in eager_rows.iter().zip(&owned_rows).enumerate() {
        assert_eq!(
            e,
            o,
            "logits of step {i} (pos {}) differ from eager",
            start + i
        );
    }
    println!("halo owned smoke: logits of all {n} steps bitwise equal to stock eager");
}
