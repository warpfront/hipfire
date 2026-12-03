// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! R9 W10 hardware smoke (exact gfx1201, lab): the R9700 owned route's host integration. The lab opt-in
//! (`OwnedDecodePolicy::TryQualifiedGfx1201`, process spelling `HIPFIRE_LAB_INKLING2_OWNED_GFX1201=1`) selects the
//! owned whole-step program inside `DecodeServe::step`'s PM4-eligible branch: the first token of the load is the
//! incumbent's eager warm token (R's), every later token is one G4-attached IB through the owned queue. The tests
//! run `N` tokens across the 128/129 bucket edge on one load and require, per KV codec:
//!
//! * `r9_owned_serve_smoke`: `owned_steps == g4_admitted_steps == submits == retired == commits == N - 1`
//!   (one warm token), `fallback == 0`, `prepares == buckets entered`, no decline, no failure; the served plan
//!   carries the census registered for the closed program (F16 `0 / 974 / 1`, System at node 973; Q8
//!   `48 / 1022 / 1`, System at node 1069) and the G4 witness; the logits of every step are bitwise the stock
//!   eager decode's (both codecs: the Q8 program's mixed profile is pinned per decode bucket, so Q8 attaches).
//!   With `R9_OWNED_EXPECT_DECLINE=<text>` the same test asserts the fail-closed contract instead (the W11
//!   missing / stale corpus cells): the first decline names `<text>`, no owned step, every post-warm token the
//!   incumbent PM4 route's, route ledger, serving counters and logits identical to the incumbent arm.
//! * `r9_owned_refusal_ledgers_equal_the_incumbent`: the opt-in off (incumbent policy), a forced prepare error
//!   and an unadmitted codec each leave the route ledger (per-token routes, serving counters) and every logits
//!   row bitwise the incumbent's.
//!
//! ```sh
//! HIPFIRE_REPLAY_BACKEND=redline HIPFIRE_REPLAY_TRANSPORT=pm4 INKLING2_MQ4=... INKLING2_KV=f16|q8 \
//!   HIPFIRE_LAB_INKLING2_OWNED_GFX1201=1 HIPFIRE_LAB_INKLING2_OWNED_LEDGER=1 \
//!   cargo test --release -p hipfire-arch-inkling2 --features lab --test r9_owned_serve_hw -- \
//!   --ignored --nocapture --test-threads=1 --exact r9_owned_serve_smoke
//! ```
//! `HIPFIRE_GRAPH` must be unset (it is the kill switch of the serve route). The receipt corpus is provisioned by
//! the first owned attempt (`railgun-jit-corpus` beside the test executable, in `$HIPFIRE_HOME/bin` or on
//! `PATH`), or named by `HIPFIRE_LAB_INKLING2_OWNED_CORPUS`. `R9_OWNED_CAP` (default 2053) is the load's `max_seq`:
//! the Q8 attach is checked against the mixed-trace profile pinned for the decode bucket of that cap, so an
//! uninventoried cap is refused fail-closed (`R9_OWNED_EXPECT_DECLINE=<text>` asserts that arm), while an
//! inventoried cap (4096, 32768) attaches.
#![cfg(feature = "lab")]

#[path = "decode_step_hw.rs"]
#[allow(dead_code)]
mod oracle;

use hipfire_arch_inkling2::arch_model::Inkling2State;
use hipfire_arch_inkling2::config::Inkling2Config;
use hipfire_arch_inkling2::decode_replay::{pm4_dev_opt_in, Pm4Route};
use hipfire_arch_inkling2::decode_serve::{
    install_owned_policy, owned_registry_prelude, owned_served_plan, owned_stats,
};
use hipfire_arch_inkling2::gpu::upload;
use hipfire_arch_inkling2::railgun_decode::lab as rlab;
use hipfire_arch_inkling2::weights::Inkling2Weights;
use hipfire_arch_inkling2::{
    forward_decode_gpu, forward_plain_ar_gpu, forward_prefill_gpu, release_decode_graph,
    serve_stats, Inkling2Bundle, Inkling2KvCodec, OwnedDecodePolicy, PrefillLogits, ServeCounts,
    ServeRoute,
};
use hipfire_runtime::hfq::HfqFile;
use oracle::{f32_bytes, reset, sha, tokens};
use railgun::g4::AttachAuthority;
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
    std::env::var("R9_OWNED_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(12)
}

/// The load's `max_seq` (`R9_OWNED_CAP`, default 2053): the decode buckets, and the mixed-trace profile the Q8 attach
/// is checked against, depend on it (an uninventoried cap refuses a Q8 attach, fail-closed).
fn cap() -> usize {
    std::env::var("R9_OWNED_CAP")
        .ok()
        .map(|s| s.parse().expect("R9_OWNED_CAP"))
        .unwrap_or(2053)
}

/// The process gate shared by the tests: exact gfx1201, the PM4 serve route, the lab opt-in, the product
/// default not killed. The registry records from before the first model allocation (the carrier does the same).
fn init() -> Gpu {
    assert!(
        std::env::var("HIPFIRE_GRAPH").is_err() && std::env::var("HIPFIRE_AR_GRAPH").is_err(),
        "the serve route needs HIPFIRE_GRAPH / HIPFIRE_AR_GRAPH unset"
    );
    let gpu = Gpu::init().expect("gpu");
    assert!(gpu.arch_caps.is_gfx1201(), "exact gfx1201 only");
    assert!(
        pm4_dev_opt_in(&gpu),
        "needs HIPFIRE_REPLAY_BACKEND=redline HIPFIRE_REPLAY_TRANSPORT=pm4 (the PM4 serve route)"
    );
    assert!(
        hipfire_arch_inkling2::decode_serve::lab_owned_gfx1201_requested(),
        "needs HIPFIRE_LAB_INKLING2_OWNED_GFX1201=1"
    );
    assert_eq!(
        hipfire_arch_inkling2::decode_serve::owned_default_policy(&gpu.arch_caps),
        OwnedDecodePolicy::TryQualifiedGfx1201,
        "the opt-in selects the gfx1201 policy"
    );
    owned_registry_prelude(&gpu).expect("owned prelude");
    gpu
}

struct Arm {
    rows: Vec<Vec<u32>>,
    routes: Vec<ServeRoute>,
    counts: ServeCounts,
}

/// One arm of the load: a fresh serving state under `policy`, the session reset to the prefix, `n` served
/// tokens from `start`.
fn run_arm(
    b: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    toks: &[u32],
    start: usize,
    n: usize,
    policy: OwnedDecodePolicy,
) -> Arm {
    assert!(release_decode_graph(b, gpu), "release proves retirement");
    reset(b, gpu);
    if start > 0 {
        forward_prefill_gpu(b, gpu, &toks[..start], 0, PrefillLogits::None).expect("prefix");
    }
    install_owned_policy(b, policy).expect("policy");
    let (mut rows, mut routes) = (Vec::new(), Vec::new());
    for i in 0..n {
        let p = start + i;
        let mut l = Vec::new();
        forward_plain_ar_gpu(b, gpu, toks[p], p, &mut l)
            .unwrap_or_else(|e| panic!("served token at {p} ({policy:?}): {e}"));
        rows.push(bits(&l));
        routes.push(serve_stats(b).expect("stats").last_route.expect("route"));
    }
    let counts = serve_stats(b).expect("stats").counts;
    Arm {
        rows,
        routes,
        counts,
    }
}

fn eager_reference(
    b: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    toks: &[u32],
    start: usize,
    n: usize,
) -> Vec<Vec<u32>> {
    assert!(release_decode_graph(b, gpu));
    reset(b, gpu);
    if start > 0 {
        forward_prefill_gpu(b, gpu, &toks[..start], 0, PrefillLogits::None).expect("prefix");
    }
    (0..n)
        .map(|i| {
            let p = start + i;
            bits(&forward_decode_gpu(b, gpu, toks[p], p).expect("eager token"))
        })
        .collect()
}

#[test]
#[ignore = "needs the typed-XTS artifact, the corpus tool and the R9700 card"]
fn r9_owned_serve_smoke() {
    let n = n_tokens();
    let mut gpu = init();
    let codec = codec();
    let f16 = codec == Inkling2KvCodec::F16;
    let expect_decline = std::env::var("R9_OWNED_EXPECT_DECLINE")
        .ok()
        .filter(|s| !s.is_empty());
    let mut b = load_kv(&mut gpu, cap(), codec);
    let toks = tokens(512);
    // Start so the run crosses the 128 / 129 bucket edge: two buckets, two prepares.
    let start = 128 - n / 2;

    let eager_rows = eager_reference(&mut b, &mut gpu, &toks, start, n);
    let inc = run_arm(
        &mut b,
        &mut gpu,
        &toks,
        start,
        n,
        OwnedDecodePolicy::Incumbent,
    );
    assert_eq!(inc.rows, eager_rows, "incumbent PM4 route == stock eager");
    let own = run_arm(
        &mut b,
        &mut gpu,
        &toks,
        start,
        n,
        OwnedDecodePolicy::TryQualifiedGfx1201,
    );
    let s = owned_stats(&b).expect("owned stats");
    let c = s.counters;
    println!(
        "R9-OWNED-SMOKE codec {codec:?} n {n} counters {c:?} first_decline {:?} first_failure {:?}",
        s.first_decline, s.first_failure
    );
    for (i, r) in own.routes.iter().enumerate() {
        println!("  token {i} (pos {}): {r:?}", start + i);
    }
    let census = owned_served_plan(&b);
    println!("R9-OWNED-PLAN {census:?}");
    assert_eq!(
        own.routes[0],
        ServeRoute::Pm4(Pm4Route::Warm),
        "the load's first token is R's eager warm token"
    );
    assert!(s.first_failure.is_none(), "failed: {:?}", s.first_failure);
    if expect_decline.is_none() {
        assert!(s.first_decline.is_none(), "declined: {:?}", s.first_decline);
        let owned = n as u64 - 1;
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
        assert_eq!(c.prepares, 2, "one prepare per bucket entered");
        assert!(c.is_clean());
        assert_eq!(
            own.routes
                .iter()
                .filter(|r| **r == ServeRoute::Owned)
                .count() as u64,
            owned
        );
        assert_eq!(own.counts.pm4_replays + own.counts.pm4_record_steps, 0);
        // The served plan is the registered census, System at the head site, G4-attached. The closed program is
        // the fused-route one (976 F16 / 1,072 Q8 nodes; System at 973 / 1069: the registered numbers) under
        // `HIPFIRE_LAB_INKLING2_ROUTE_ROW_FUSED=1`, the split-route one (1,024 / 1,120 nodes: the 48 route
        // rows add 48 nodes before the head site, System at 1021 / 1117) by default. The shape follows the
        // admitting authority: `ExactOrigin`, or `RedlineParity` on the origin card, serves that plan as planned;
        // `RedlineParity` off the origin card also lowers the route-split writer-side boundaries (no Redline
        // site; 47 on the split route) from `WaitIdle + InterNode` to `WaitIdle + System`, each one exactly.
        let census = census.expect("a held program");
        let attach = census
            .attach
            .clone()
            .expect("the held program was G4-admitted");
        let fused = std::env::var("HIPFIRE_LAB_INKLING2_ROUTE_ROW_FUSED").as_deref() == Ok("1");
        let (nodes, system_at) = match (f16, fused) {
            (true, true) => (976usize, 973usize),
            (true, false) => (1024, 1021),
            (false, true) => (1072, 1069),
            (false, false) => (1120, 1117),
        };
        let empty = if f16 { 0usize } else { 48 };
        let lowered = match (attach.authority, attach.origin) {
            (AttachAuthority::ExactOrigin, origin) => {
                assert!(origin, "ExactOrigin is the origin card: {attach:?}");
                assert!(attach.route_split_system_sites.is_empty(), "{attach:?}");
                Vec::new()
            }
            (AttachAuthority::RedlineParity, true) => {
                assert!(attach.route_split_system_sites.is_empty(), "{attach:?}");
                Vec::new()
            }
            (AttachAuthority::RedlineParity, false) => {
                let sites = attach.route_split_system_sites.clone();
                if !fused {
                    assert_eq!(
                        sites.len(),
                        47,
                        "route-split writer-side sites off the origin card: {attach:?}"
                    );
                }
                assert!(
                    !sites.is_empty(),
                    "off the origin card the route split is lowered: {attach:?}"
                );
                assert!(sites.iter().all(|&j| j >= 1 && j < system_at), "{attach:?}");
                sites
            }
        };
        let mut system = lowered.clone();
        system.push(system_at);
        system.sort_unstable();
        system.dedup();
        assert_eq!(
            system.len(),
            lowered.len() + 1,
            "head site not among the lowered ones: {attach:?}"
        );
        let (internal, inter) = (nodes - 1, nodes - 1 - empty - system.len());
        println!(
            "R9-OWNED-PLAN-EXPECT authority {:?} origin {} fused {fused} nodes {nodes} empty {empty} inter {inter} system {} (head @{system_at}, {} lowered)",
            attach.authority,
            attach.origin,
            system.len(),
            lowered.len()
        );
        assert_eq!(census.internal, internal);
        assert_eq!(census.empty_positions.len(), empty, "{census:?}");
        assert_eq!(census.inter_node, inter, "{census:?}");
        assert_eq!(census.system_positions, system, "{census:?}");
        assert_eq!(census.other, 0);
        assert!(
            census.g4_witness,
            "the served plan carries the G4 admission"
        );
        println!(
            "R9-OWNED-SMOKE-PLAN-OK authority {:?} system@{system_at} lowered {}",
            attach.authority,
            lowered.len()
        );
    } else {
        // The corpus cell named by the environment: the whole token is the incumbent's before stage.
        let want = expect_decline.as_deref().unwrap_or_default();
        let (scope, reason, _) = s.first_decline.clone().expect("the attach is refused");
        println!("R9-OWNED-DECLINE {scope:?} {reason:?}");
        assert!(
            format!("{reason:?}").contains(want),
            "decline {reason:?} does not name {want:?}"
        );
        assert_eq!(
            (c.owned_steps, c.submits, c.retired, c.commits),
            (0, 0, 0, 0)
        );
        assert!(c.fallback_tokens as usize >= n - 1, "{c:?}");
        assert_eq!(own.routes, inc.routes, "route ledger == incumbent");
        assert_eq!(own.counts, inc.counts, "serving counters == incumbent");
    }
    assert_eq!(own.rows, eager_rows, "owned logits bitwise stock eager");
    for (i, (e, o)) in eager_rows.iter().zip(&own.rows).enumerate() {
        assert_eq!(
            e,
            o,
            "logits of step {i} (pos {}) differ from eager",
            start + i
        );
    }
    println!("R9-OWNED-SMOKE logits of all {n} steps bitwise equal to stock eager");
    // The logits SHA-256 of every owned step (`R9-OWNED-DIGEST`), appended to `INKLING2_QT49_DIGEST_OUT` when set:
    // a run of the same route on a 3-bit-GU artifact (native qt49 gate/up) and on its emulation twin (the same 3-bit
    // codes stored as qt44) must print identical digests.
    for (i, row) in own.rows.iter().enumerate() {
        let f: Vec<f32> = row.iter().map(|b| f32::from_bits(*b)).collect();
        let line = format!(
            "R9-OWNED-DIGEST codec {codec:?} step{i} pos{} {}",
            start + i,
            sha(f32_bytes(&f))
        );
        println!("{line}");
        if let Some(path) = std::env::var_os("INKLING2_QT49_DIGEST_OUT") {
            use std::io::Write;
            let mut out = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .expect("digest file");
            writeln!(out, "{line}").expect("digest write");
        }
    }
}

#[test]
#[ignore = "needs the typed-XTS artifact, the corpus tool and the R9700 card"]
fn r9_owned_refusal_ledgers_equal_the_incumbent() {
    let n = n_tokens();
    let mut gpu = init();
    let codec = codec();
    let f16 = codec == Inkling2KvCodec::F16;
    let mut b = load_kv(&mut gpu, cap(), codec);
    let toks = tokens(512);
    let start = 128 - n / 2;
    let eager_rows = eager_reference(&mut b, &mut gpu, &toks, start, n);
    // Off: the incumbent policy (the opt-in not taken).
    let inc = run_arm(
        &mut b,
        &mut gpu,
        &toks,
        start,
        n,
        OwnedDecodePolicy::Incumbent,
    );
    assert_eq!(inc.rows, eager_rows);
    let mut ledgers = Vec::new();
    // A forced prepare error: bucket-sticky decline before any stage.
    rlab::set_prepare_error(true);
    let a = run_arm(
        &mut b,
        &mut gpu,
        &toks,
        start,
        n,
        OwnedDecodePolicy::TryQualifiedGfx1201,
    );
    rlab::set_prepare_error(false);
    let st = owned_stats(&b).expect("stats");
    println!(
        "R9-REFUSAL prepare-error counters {:?} decline {:?}",
        st.counters, st.first_decline
    );
    assert!(st.first_decline.is_some());
    assert_eq!((st.counters.owned_steps, st.counters.submits), (0, 0));
    ledgers.push(("prepare-error", a));
    // An unadmitted codec (the other one): load-sticky decline before any prepare.
    rlab::set_admitted(rlab::AdmittedSet {
        codec_f16_only: Some(!f16),
        buckets: None,
    });
    let a = run_arm(
        &mut b,
        &mut gpu,
        &toks,
        start,
        n,
        OwnedDecodePolicy::TryQualifiedGfx1201,
    );
    rlab::set_admitted(rlab::AdmittedSet::default());
    let st = owned_stats(&b).expect("stats");
    println!(
        "R9-REFUSAL unadmitted-codec counters {:?} decline {:?}",
        st.counters, st.first_decline
    );
    assert!(st.first_decline.is_some());
    assert_eq!((st.counters.owned_steps, st.counters.prepares), (0, 0));
    ledgers.push(("unadmitted-codec", a));
    // An unadmitted bucket (an empty admitted list): bucket-sticky, no prepare.
    rlab::set_admitted(rlab::AdmittedSet {
        codec_f16_only: None,
        buckets: Some(Vec::new()),
    });
    let a = run_arm(
        &mut b,
        &mut gpu,
        &toks,
        start,
        n,
        OwnedDecodePolicy::TryQualifiedGfx1201,
    );
    rlab::set_admitted(rlab::AdmittedSet::default());
    let st = owned_stats(&b).expect("stats");
    println!(
        "R9-REFUSAL unadmitted-bucket counters {:?} decline {:?}",
        st.counters, st.first_decline
    );
    assert!(st.first_decline.is_some());
    assert_eq!((st.counters.owned_steps, st.counters.prepares), (0, 0));
    ledgers.push(("unadmitted-bucket", a));
    for (name, arm) in &ledgers {
        assert_eq!(arm.routes, inc.routes, "{name}: route ledger == incumbent");
        assert_eq!(
            arm.counts, inc.counts,
            "{name}: serving counters == incumbent"
        );
        assert_eq!(arm.rows, inc.rows, "{name}: logits bitwise the incumbent's");
        println!("R9-REFUSAL {name}: ledger and logits identical to the incumbent");
    }
}
