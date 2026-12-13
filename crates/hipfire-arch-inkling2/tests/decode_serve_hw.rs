// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! The served decode wrapper (`decode_serve::forward_plain_ar_gpu`) on the
//! typed-XTS artifact, gfx1201 / gfx1100 / gfx1151: the replay-vs-eager state oracle (C1) through
//! the entry the generation loop and `bench_decode` call.
//!
//! Both arms are the SAME wrapper: the eager arm runs it with the existing
//! kill switch (`graph_forward = Some(false)`, i.e. `HIPFIRE_GRAPH=0`), which
//! must select the incumbent `forward_decode_gpu`; the graph arm runs it with
//! the product default (`graph_forward = None`). Every compared step starts
//! both arms from the IDENTICAL pre-step state (conv, K/V rows at the write
//! slot, host cursors saved and restored; FA2 partials and the whole arena
//! slab poisoned with a changing pattern before each arm). Compared bit for
//! bit after each step: the full unpadded-vocab logits, all eight K and eight
//! V F16 planes of all 48 visits at the write slot, the `[3, 6656]` conv of
//! every visit, every `visit_cap`, `visit_pos_tags`, `seq_pos`, and (witness
//! steps) a hash of every other live K/V row. Route proof per step from the
//! wrapper's own ledger plus the hip-bridge counters: a replay is exactly one
//! `hipGraphLaunch` and zero module launches; a bucket arm is the eager warm
//! token plus the recording (no graph launch).
//!
//! ```sh
//! INKLING2_MQ4=.../inkling2-mini-xts-c.hfq \
//!   cargo test --release -p hipfire-arch-inkling2 --test decode_serve_hw -- \
//!   --ignored --nocapture --test-threads=1 --exact <name>
//! ```
//! (`--exact`: the shared `oracle` module also registers `decode_step_hw`'s
//! own tests in this binary; and `HIPFIRE_GRAPH` / `HIPFIRE_AR_GRAPH` must not
//! be `0` in the environment: the product default is what is under test.)

#[path = "decode_step_hw.rs"]
#[allow(dead_code)]
mod oracle;

use hip_bridge::{launch_counters, memory_effects};
use hipfire_arch_inkling2::arch_model::{Inkling2Bundle, Inkling2State};
use hipfire_arch_inkling2::config::Inkling2Config;
use hipfire_arch_inkling2::decode_replay::{pm4_dev_opt_in, EagerWhy, Pm4Route, StepRoute};
use hipfire_arch_inkling2::forward::{forward_token_cached, lm_head_logits, CpuDecodeState};
use hipfire_arch_inkling2::gpu::upload;
use hipfire_arch_inkling2::weights::Inkling2Weights;
use hipfire_arch_inkling2::{
    admit_row, ensure_decode_arena, forward_decode_gpu, forward_plain_ar_gpu, forward_prefill_gpu,
    plan_decode_step, release_decode_graph, serve_stats, DecodeBackend, DecodeStepKey, EagerReason,
    PrefillLogits, PrefillRoutes, ServeRoute,
};
use hipfire_runtime::arch_model::ArchModel;
use hipfire_runtime::hfq::HfqFile;
use oracle::{
    compare_post, expect_nodes, f32_bytes, poison, post_state, prefill, reset, restore, save_pre,
    sha, tokens, witness, Receipt,
};
use rdna_compute::Gpu;
use std::collections::BTreeSet;

/// `HIPFIRE_AR_GRAPH` / `HIPFIRE_GRAPH` as the product resolves them, replaced
/// on the device's shared flag set.
fn set_graph_flags(gpu: &mut Gpu, graph_ar: bool, graph_forward: Option<bool>) {
    let mut f = (*gpu.flags).clone();
    f.graph_ar = graph_ar;
    f.graph_forward = graph_forward;
    gpu.flags = std::sync::Arc::new(f);
}

/// The graph tests run with the replay controller on HIP: the route the graph
/// owns. `HIPFIRE_REPLAY_BACKEND` is unset / `hip` everywhere except gfx1151,
/// where an unpinned load is eager by default (no measured graph win) and the
/// graph tests therefore require `HIPFIRE_REPLAY_BACKEND=hip`.
fn init_gpu() -> Gpu {
    let gpu = init_gpu_any();
    assert!(
        !pm4_dev_opt_in(&gpu),
        "the graph tests need HIPFIRE_REPLAY_BACKEND unset or hip (hip on gfx1151)"
    );
    assert!(
        hipfire_arch_inkling2::gfx1151_unpinned_eager(&gpu).is_none(),
        "on gfx1151 the graph tests need HIPFIRE_REPLAY_BACKEND=hip (the unpinned default is eager)"
    );
    gpu
}

/// The PM4 tests run with `HIPFIRE_REPLAY_BACKEND=redline` (PM4 transport).
fn init_gpu_pm4() -> Gpu {
    let gpu = init_gpu_any();
    assert!(
        pm4_dev_opt_in(&gpu),
        "the PM4 tests need HIPFIRE_REPLAY_BACKEND=redline HIPFIRE_REPLAY_TRANSPORT=pm4 on gfx1201 or gfx1100"
    );
    gpu
}

/// The exact-gfx1201 policy (the product default on that card).
fn is_gfx1201_policy(p: &hipfire_arch_inkling2::OwnedDecodePolicy) -> bool {
    *p == hipfire_arch_inkling2::OwnedDecodePolicy::TryQualifiedGfx1201
}

fn init_gpu_any() -> Gpu {
    for var in ["HIPFIRE_GRAPH", "HIPFIRE_AR_GRAPH"] {
        assert_ne!(
            std::env::var(var).as_deref(),
            Ok("0"),
            "{var}=0 is the kill switch; this oracle tests the product default"
        );
    }
    let gpu = Gpu::init().expect("gpu");
    // The owned decode default's registry records from before the first model allocation (the carrier does the
    // same at load); whether the product default is the owned program on this card decides `owned_on`. Exact
    // gfx1201 is the same PM4-eligible owned route as exact gfx1100.
    hipfire_arch_inkling2::decode_serve::owned_registry_prelude(&gpu).expect("owned prelude");
    let policy = hipfire_arch_inkling2::decode_serve::owned_default_policy(&gpu.arch_caps);
    OWNED_ON.store(
        policy == hipfire_arch_inkling2::OwnedDecodePolicy::TryQualifiedGfx1100
            || is_gfx1201_policy(&policy),
        std::sync::atomic::Ordering::SeqCst,
    );
    R9_HOOK.store(
        is_gfx1201_policy(&policy),
        std::sync::atomic::Ordering::SeqCst,
    );
    assert!(
        gpu.flags.graph_ar && gpu.flags.graph_forward != Some(false),
        "the product default must not be killed: graph_ar {} graph_forward {:?}",
        gpu.flags.graph_ar,
        gpu.flags.graph_forward
    );
    gpu
}

/// The Halo owned-route tests: exact gfx1151, unpinned `HIPFIRE_REPLAY_BACKEND`, and the product default not
/// killed (`HIPFIRE_INKLING2_OWNED_DECODE` is not `0`: the Halo owned program is the default). The default is
/// asserted so these tests can never silently run the eager route; `HIPFIRE_LAB_INKLING2_OWNED_CORPUS` names
/// the receipt corpus.
fn init_gpu_halo() -> Gpu {
    for var in [
        "HIPFIRE_REPLAY_BACKEND",
        "HIPFIRE_GRAPH",
        "HIPFIRE_AR_GRAPH",
    ] {
        assert!(
            std::env::var(var).is_err(),
            "the Halo owned tests need {var} unset (the unpinned Halo route)"
        );
    }
    let gpu = init_gpu_any();
    assert!(
        gpu.arch_caps.is_gfx1151(),
        "the Halo owned tests need exact gfx1151"
    );
    assert!(
        hipfire_arch_inkling2::gfx1151_unpinned_eager(&gpu).is_some(),
        "the Halo owned route runs only on an unpinned gfx1151 load"
    );
    assert!(
        halo_owned_on(&gpu),
        "the Halo owned tests need HIPFIRE_INKLING2_OWNED_DECODE unset (the product default)"
    );
    gpu
}

/// The same loader as the oracle's, without its `HIPFIRE_GRAPH=0` requirement.
fn load(gpu: &mut Gpu, max_seq: usize) -> Inkling2Bundle {
    let art = std::env::var("INKLING2_MQ4").expect("set INKLING2_MQ4 to the typed-XTS .hfq");
    let hfq = HfqFile::open(std::path::Path::new(&art)).expect("open artifact");
    let cfg = Inkling2Config::from_metadata_json(&hfq.metadata_json).expect("config");
    let weights = Inkling2Weights::load(&hfq, &cfg).expect("weights");
    // F16 only: the plane / census oracles below read F16 head planes.
    let (gw, gs) = upload(
        &weights,
        &cfg,
        gpu,
        max_seq,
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

/// The product wrapper with the kill switch on (eager) or off (graph).
fn served(
    b: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    tok: u32,
    pos: usize,
    graph: bool,
) -> Result<Vec<f32>, String> {
    set_graph_flags(gpu, true, if graph { None } else { Some(false) });
    let mut l = Vec::new();
    let r = forward_plain_ar_gpu(b, gpu, tok, pos, &mut l);
    set_graph_flags(gpu, true, None);
    r.map(|()| l)
}

fn last_route(b: &Inkling2Bundle) -> ServeRoute {
    serve_stats(b)
        .expect("a served step ran")
        .last_route
        .expect("last route")
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Expect {
    /// Replay iff the test's own copy of the last captured key equals the plan's.
    Auto,
    Replay,
    Captured,
}

struct Rig {
    rec: Receipt,
    salt: u32,
    key: Option<DecodeStepKey>,
    replays: usize,
    captured: usize,
    /// The PM4 route is under test (warm / record / replay), not the graph.
    pm4: bool,
    /// The PM4 executor's eager warm token ran.
    warmed: bool,
    /// The Halo owned route is under test (per-bucket warm token, then owned steps).
    halo: bool,
    /// Buckets `(lo, hi)` of this load whose frozen warm token already ran (reset with the load).
    halo_warm: BTreeSet<(u32, u32)>,
    /// The keys the owned route holds resident for this load: prepared by a step, or ahead of it by the load's
    /// eager prepare of the other buckets (a newer layout epoch or load retires every older one).
    resident: Vec<DecodeStepKey>,
    /// The load's eager prepare of the other bucket programs ran (the first committed owned step of an exact
    /// gfx1100 / gfx1201 load; Halo prepares only buckets whose frozen warm token ran, so it adds nothing).
    preloaded: bool,
}

impl Rig {
    fn new(name: &str) -> Self {
        Self {
            rec: Receipt::new(name),
            salt: 0,
            key: None,
            replays: 0,
            captured: 0,
            pm4: false,
            warmed: false,
            halo: false,
            halo_warm: BTreeSet::new(),
            resident: Vec::new(),
            preloaded: false,
        }
    }

    fn new_pm4(name: &str) -> Self {
        Self {
            pm4: true,
            ..Self::new(name)
        }
    }

    fn new_halo(name: &str) -> Self {
        Self {
            halo: true,
            ..Self::new(name)
        }
    }

    /// The owned route's prepare count this step must add, mirroring the controller: the resident programs of an
    /// older layout epoch or load go first; the step's own key prepares once unless it is resident (a switch
    /// back is a resident hit and prepares nothing); on the first committed owned step of an exact gfx1100 /
    /// gfx1201 load (`eager`) every other bucket's program is prepared ahead. Returns `(prepares, resident
    /// hit)` and keeps the resident set.
    fn owned_expected(
        &mut self,
        b: &Inkling2Bundle,
        gpu: &Gpu,
        key: &DecodeStepKey,
        eager: bool,
    ) -> (u64, bool) {
        self.resident.retain(|k| {
            k.load_generation == key.load_generation && k.layout_epoch == key.layout_epoch
        });
        let hit = self.resident.contains(key);
        let mut prepares = 0;
        if !hit {
            prepares += 1;
            self.resident.push(key.clone());
        }
        if eager && !self.preloaded {
            self.preloaded = true;
            for plan in hipfire_arch_inkling2::decode_step::plan_decode_step_buckets(b, gpu)
                .expect("one plan per bucket")
            {
                if !self.resident.contains(&plan.key) {
                    prepares += 1;
                    self.resident.push(plan.key);
                }
            }
        }
        (prepares, hit)
    }
}

fn route_name(r: &ServeRoute) -> &'static str {
    match r {
        ServeRoute::Graph(StepRoute::Replay) => "replay",
        ServeRoute::Graph(StepRoute::EagerCaptured) => "eager+capture",
        ServeRoute::Graph(StepRoute::Eager(EagerWhy::Sticky(_))) => "graph-eager(sticky)",
        ServeRoute::Graph(StepRoute::Eager(_)) => "graph-eager",
        ServeRoute::Pm4(Pm4Route::Replay) => "pm4-replay",
        ServeRoute::Pm4(Pm4Route::Recorded) => "pm4-record",
        ServeRoute::Pm4(Pm4Route::Warm) => "pm4-warm",
        ServeRoute::Pm4(Pm4Route::Eager(_)) => "pm4-eager",
        ServeRoute::Owned => "owned",
        ServeRoute::Eager(EagerReason::Killed) => "eager(killed)",
        ServeRoute::Eager(_) => "eager",
    }
}

/// M4b S4 (STATUS gate 3): on exact gfx1100 the owned whole-step program is the product default wherever the
/// PM4 route runs (`HIPFIRE_INKLING2_OWNED_DECODE=0` asks for R). The PM4 tests then prove the same
/// served-vs-eager bitwise oracle with the owned program as the executor; what they assert about R's own
/// route evidence (record / replay) becomes the owned counters instead.
fn owned_on() -> bool {
    OWNED_ON.load(std::sync::atomic::Ordering::SeqCst)
}

/// Set by `init_gpu_any` from the card's default owned policy.
static OWNED_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Set by `init_gpu_any`: the owned route of this process is the lab exact-gfx1201 hook. Unlike the exact-gfx1100
/// default it carries the Halo hook's decline discipline: a step plan that fails (past the cap, a corrupted visit
/// state) is counted (`plan_declines`, `fallback_tokens`), a stale visit cursor or tag latches the session
/// (`sticky_hits`) until a reset, and the token runs on the incumbent PM4 route.
static R9_HOOK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn r9_hook() -> bool {
    R9_HOOK.load(std::sync::atomic::Ordering::SeqCst)
}

/// The Halo default: every load of the process is on the Halo owned program when it runs unpinned on exact
/// gfx1151, unless the kill switch (`HIPFIRE_INKLING2_OWNED_DECODE=0`) is set.
fn halo_owned_on(gpu: &Gpu) -> bool {
    hipfire_arch_inkling2::decode_serve::owned_default_policy(&gpu.arch_caps)
        == hipfire_arch_inkling2::OwnedDecodePolicy::StrictGfx1151
}

/// The Halo owned route's frozen warm tokens of a load (zero without the lab policy).
fn halo_warm_steps(b: &Inkling2Bundle) -> u64 {
    #[cfg(feature = "lab")]
    if let Some(s) = hipfire_arch_inkling2::decode_serve::owned_stats(b) {
        return s.warm_steps;
    }
    let _ = b;
    0
}

/// Whether a route is the Halo owned route's frozen eager warm token.
fn is_owned_warm(r: &ServeRoute) -> bool {
    #[cfg(feature = "lab")]
    {
        *r == ServeRoute::Eager(EagerReason::OwnedWarm)
    }
    #[cfg(not(feature = "lab"))]
    {
        let _ = r;
        false
    }
}

/// The owned route's counters of a load (all zero without the lab policy).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
struct Oc {
    owned: u64,
    g4: u64,
    submits: u64,
    retired: u64,
    commits: u64,
    fallback: u64,
    prepares: u64,
    sticky: u64,
    plan_declines: u64,
    hits: u64,
}

fn owned_ctr(b: &Inkling2Bundle) -> Oc {
    if let Some(s) = hipfire_arch_inkling2::decode_serve::owned_stats(b) {
        let c = s.counters;
        return Oc {
            owned: c.owned_steps,
            g4: c.g4_admitted_steps,
            submits: c.submits,
            retired: c.retired,
            commits: c.commits,
            fallback: c.fallback_tokens,
            prepares: c.prepares,
            sticky: c.sticky_hits,
            plan_declines: c.plan_declines,
            hits: c.resident_hits,
        };
    }
    let _ = b;
    Oc::default()
}

/// STATUS gate 6: owned_steps == g4_admitted_steps == submits (== retired == commits), no fallback, no decline,
/// no failure, for the load of `b`.
fn assert_owned_clean(b: &Inkling2Bundle, what: &str) -> Oc {
    let o = owned_ctr(b);
    assert_eq!(
        (o.owned, o.g4, o.submits, o.retired, o.commits),
        (o.owned, o.owned, o.owned, o.owned, o.owned),
        "{what}: owned_steps == g4_admitted_steps == submits == retired == commits: {o:?}"
    );
    assert_eq!(o.fallback, 0, "{what}: no fallback: {o:?}");
    {
        let s = hipfire_arch_inkling2::decode_serve::owned_stats(b).expect("owned stats");
        assert!(
            s.first_decline.is_none(),
            "{what}: declined: {:?}",
            s.first_decline
        );
        assert!(
            s.first_failure.is_none(),
            "{what}: failed: {:?}",
            s.first_failure
        );
    }
    eprintln!("owned ledger [{what}]: {o:?}");
    o
}

/// The Halo variant of [`assert_owned_clean`] (also the lab exact-gfx1201 hook's: it carries the same decline
/// discipline): the refused inputs of the rig (past the cap, out of order) are plan declines the hook counts and
/// sends to the incumbent, so the cell is clean when every fallback token is one of them
/// (`fallback == plan_declines`), nothing is sticky, and the owned counters agree.
fn assert_halo_ledger(b: &Inkling2Bundle, what: &str) -> Oc {
    let o = owned_ctr(b);
    assert_eq!(
        (o.owned, o.g4, o.submits, o.retired, o.commits),
        (o.owned, o.owned, o.owned, o.owned, o.owned),
        "{what}: owned_steps == g4_admitted_steps == submits == retired == commits: {o:?}"
    );
    assert_eq!(
        o.fallback, o.plan_declines,
        "{what}: every fallback token is a counted plan decline: {o:?}"
    );
    assert_eq!(o.sticky, 0, "{what}: nothing sticky: {o:?}");
    #[cfg(feature = "lab")]
    {
        let s = hipfire_arch_inkling2::decode_serve::owned_stats(b).expect("owned stats");
        assert!(
            s.first_decline.is_none() && s.session_sticky.is_none(),
            "{what}: declined: {:?} {:?}",
            s.first_decline,
            s.session_sticky
        );
        assert!(
            s.first_failure.is_none(),
            "{what}: failed: {:?}",
            s.first_failure
        );
    }
    eprintln!("halo owned ledger [{what}]: {o:?}");
    o
}

/// One compared step at `pos`; leaves the state post-step (the graph arm's).
fn step(
    b: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    rig: &mut Rig,
    tok: u32,
    pos: usize,
    wit: bool,
    expect: Expect,
) -> ServeRoute {
    ensure_decode_arena(gpu, b).expect("arena");
    let plan = plan_decode_step(b, gpu, pos).expect("plan");
    let bucket = (plan.key.bucket.lo, plan.key.bucket.hi);
    let want_replay = match expect {
        Expect::Auto => rig.key.as_ref() == Some(&plan.key),
        Expect::Replay => true,
        Expect::Captured => false,
    };
    let pre = save_pre(b, gpu, pos);
    let w_pre = wit.then(|| witness(b, gpu, pos));

    // Arm 1: the wrapper with the kill switch = the incumbent eager decode.
    rig.salt += 1;
    poison(b, gpu, rig.salt);
    let g0 = launch_counters::graph_launch::count();
    let le = served(b, gpu, tok, pos, false)
        .unwrap_or_else(|e| panic!("pos {pos}: eager arm failed: {e}"));
    assert_eq!(
        last_route(b),
        ServeRoute::Eager(EagerReason::Killed),
        "pos {pos}: the kill switch must select the incumbent eager decode"
    );
    assert_eq!(
        launch_counters::graph_launch::count(),
        g0,
        "pos {pos}: the kill switch launched a graph"
    );
    let pe = post_state(b, gpu, pos, le);
    let w_e = wit.then(|| witness(b, gpu, pos));

    // Arm 2: the wrapper, product default, from the same pre-state.
    restore(b, gpu, &pre);
    rig.salt += 1;
    poison(b, gpu, rig.salt);
    let s0 = serve_stats(b).unwrap();
    let o0 = owned_ctr(b);
    let ws0 = halo_warm_steps(b);
    let g0 = launch_counters::graph_launch::count();
    let obs0 = gpu.replay.replay_observation();
    let fx0 = memory_effects::snapshot();
    let lg = served(b, gpu, tok, pos, true)
        .unwrap_or_else(|e| panic!("pos {pos}: graph arm failed: {e}"));
    let fxg = memory_effects::snapshot().since(fx0);
    let glaunch = launch_counters::graph_launch::count() - g0;
    let s1 = serve_stats(b).unwrap();
    let route = last_route(b);
    if rig.halo {
        // Halo owned route: the first token of every bucket of the load is the frozen eager warm token (a
        // bypass: owned counters unchanged); every later token is one owned step (no PM4 tape, no R).
        let o1 = owned_ctr(b);
        let ws1 = halo_warm_steps(b);
        assert_eq!(glaunch, 0, "pos {pos}: the owned route launches no graph");
        assert_eq!(
            (
                s1.counts.pm4_replays,
                s1.counts.pm4_record_steps,
                s1.counts.pm4_warm_steps
            ),
            (
                s0.counts.pm4_replays,
                s0.counts.pm4_record_steps,
                s0.counts.pm4_warm_steps
            ),
            "pos {pos}: R untouched (there is no R on Halo)"
        );
        assert_eq!(
            (s1.counts.graph_replays, s1.counts.graph_arm_steps),
            (s0.counts.graph_replays, s0.counts.graph_arm_steps),
            "pos {pos}: no graph step"
        );
        if rig.halo_warm.insert(bucket) {
            assert!(
                is_owned_warm(&route),
                "pos {pos} bucket {bucket:?}: the first token of a bucket is the frozen warm token, got {route:?}"
            );
            assert_eq!(ws1, ws0 + 1, "pos {pos}: warm_steps +1");
            assert_eq!(o1, o0, "pos {pos}: a bypass counts nothing");
        } else {
            assert!(
                is_owned(&route),
                "pos {pos} bucket {bucket:?}: expected the owned whole-step program, got {route:?}"
            );
            // The owned route reports the backend of the program's submit (`ServeRoute::Owned`), not Eager.
            assert_eq!(route.backend(), DecodeBackend::Pm4);
            assert_eq!(ws1, ws0, "pos {pos}: a hot step is not a warm token");
            assert_eq!(
                fxg.launches, 0,
                "pos {pos}: an owned step issues no HIP module launch"
            );
            assert_eq!(
                (
                    o1.owned - o0.owned,
                    o1.g4 - o0.g4,
                    o1.submits - o0.submits,
                    o1.retired - o0.retired,
                    o1.commits - o0.commits,
                    o1.fallback - o0.fallback,
                    o1.sticky - o0.sticky
                ),
                (1, 1, 1, 1, 1, 0, 0),
                "pos {pos}: one admitted submit that retired and committed"
            );
            if want_replay {
                assert_eq!(
                    o1.prepares, o0.prepares,
                    "pos {pos}: same key, no re-prepare"
                );
                assert_eq!(
                    (fxg.htod, fxg.dtoh, fxg.dtod, fxg.memset),
                    (1, 1, 0, 0),
                    "pos {pos}: owned step effects {fxg:?}"
                );
            } else {
                let (prepares, hit) = rig.owned_expected(b, gpu, &plan.key, false);
                let counted_hit = hit && rig.key.as_ref() != Some(&plan.key);
                assert_eq!(
                    o1.prepares,
                    o0.prepares + prepares,
                    "pos {pos}: a key that is not resident prepares once, a resident one never"
                );
                assert_eq!(
                    o1.hits,
                    o0.hits + u64::from(counted_hit),
                    "pos {pos}: a switch to a resident program is a resident hit"
                );
                rig.key = Some(plan.key.clone());
                rig.captured += prepares as usize;
            }
            rig.replays += 1;
        }
    } else if rig.pm4 && owned_on() {
        let o1 = owned_ctr(b);
        assert_eq!(glaunch, 0, "pos {pos}: the owned route launches no graph");
        assert_eq!(
            s1.counts.pm4_replays, s0.counts.pm4_replays,
            "pos {pos}: R untouched"
        );
        assert_eq!(
            s1.pm4.recordings, s0.pm4.recordings,
            "pos {pos}: R recorded nothing"
        );
        if !rig.warmed {
            assert_eq!(
                route,
                ServeRoute::Pm4(Pm4Route::Warm),
                "pos {pos}: the load's first step is R's eager warm token (a per-call bypass of a cold load)"
            );
            assert_eq!(s1.counts.pm4_warm_steps, s0.counts.pm4_warm_steps + 1);
            assert_eq!(o1, o0, "pos {pos}: a bypass counts nothing");
            rig.warmed = true;
        } else {
            assert!(
                is_owned(&route),
                "pos {pos} bucket {bucket:?}: expected the owned whole-step program, got {route:?}"
            );
            assert_eq!(route.backend(), DecodeBackend::Pm4);
            assert_eq!(
                fxg.launches, 0,
                "pos {pos}: an owned step issues no HIP module launch"
            );
            assert_eq!(
                (
                    o1.owned - o0.owned,
                    o1.g4 - o0.g4,
                    o1.submits - o0.submits,
                    o1.retired - o0.retired,
                    o1.commits - o0.commits,
                    o1.fallback - o0.fallback
                ),
                (1, 1, 1, 1, 1, 0),
                "pos {pos}: one G4-admitted submit that retired and committed"
            );
            if want_replay {
                assert_eq!(
                    o1.prepares, o0.prepares,
                    "pos {pos}: same key, no re-prepare"
                );
                assert_eq!(
                    (fxg.htod, fxg.dtoh, fxg.dtod, fxg.memset),
                    (1, 1, 0, 0),
                    "pos {pos}: owned step effects {fxg:?}"
                );
            } else {
                let (prepares, hit) = rig.owned_expected(b, gpu, &plan.key, true);
                let counted_hit = hit && rig.key.as_ref() != Some(&plan.key);
                assert_eq!(
                    o1.prepares,
                    o0.prepares + prepares,
                    "pos {pos}: a key that is not resident prepares once, a resident one never; the load's first \
                     owned step also prepares every other bucket's program"
                );
                assert_eq!(
                    o1.hits,
                    o0.hits + u64::from(counted_hit),
                    "pos {pos}: a switch to a resident program is a resident hit"
                );
                rig.key = Some(plan.key.clone());
                rig.captured += prepares as usize;
            }
            rig.replays += 1;
        }
    } else if rig.pm4 {
        let obs = gpu.replay.replay_observation();
        assert_eq!(glaunch, 0, "pos {pos}: the PM4 route launches no graph");
        if want_replay {
            assert_eq!(
                route,
                ServeRoute::Pm4(Pm4Route::Replay),
                "pos {pos} bucket {bucket:?}: expected a replay of the retained PM4 tape"
            );
            assert_eq!(route.backend(), DecodeBackend::Pm4);
            assert_eq!(
                fxg.launches, 0,
                "pos {pos}: a PM4 replay issues no HIP module launch"
            );
            assert_eq!(
                (fxg.htod, fxg.dtoh, fxg.dtod, fxg.memset),
                (1, 1, 0, 0),
                "pos {pos}: PM4 replay effects {fxg:?}"
            );
            assert_eq!(s1.counts.pm4_replays, s0.counts.pm4_replays + 1);
            assert_eq!(
                (obs.count, obs.last_position, obs.failed),
                (obs0.count + 1, Some(pos), false),
                "pos {pos}: retained replay observation {obs:?}"
            );
            rig.replays += 1;
        } else if !rig.warmed {
            assert_eq!(
                route,
                ServeRoute::Pm4(Pm4Route::Warm),
                "pos {pos}: the load's first PM4 step is the eager warm token"
            );
            assert_eq!(s1.counts.pm4_warm_steps, s0.counts.pm4_warm_steps + 1);
            rig.warmed = true;
        } else {
            assert_eq!(
                route,
                ServeRoute::Pm4(Pm4Route::Recorded),
                "pos {pos} bucket {bucket:?}: expected the recording token of a new key"
            );
            assert_eq!(route.backend(), DecodeBackend::Eager);
            assert_eq!(
                fxg.launches,
                expect_nodes(&gpu) as u64,
                "pos {pos}: the recording token is one real full-body launch census"
            );
            assert_eq!(s1.counts.pm4_record_steps, s0.counts.pm4_record_steps + 1);
            assert_eq!(s1.pm4.recordings, s0.pm4.recordings + 1);
            assert_eq!(
                s1.pm4.nodes,
                expect_nodes(&gpu),
                "pos {pos}: the exact target's dispatch tape"
            );
            rig.key = Some(plan.key.clone());
            rig.captured += 1;
        }
        assert_eq!(s1.pm4.record_failures, 0, "pos {pos}: no record failure");
    } else if want_replay {
        assert_eq!(
            route,
            ServeRoute::Graph(StepRoute::Replay),
            "pos {pos} bucket {bucket:?}: expected a replay of the retained graph"
        );
        assert_eq!(route.backend(), DecodeBackend::Graph);
        assert_eq!(
            glaunch, 1,
            "pos {pos}: a replay is exactly one hipGraphLaunch"
        );
        assert_eq!(
            fxg.launches, 0,
            "pos {pos}: a replay issues no module launch"
        );
        assert_eq!(
            (fxg.htod, fxg.dtoh, fxg.dtod, fxg.memset),
            (1, 1, 0, 0),
            "pos {pos}: replay effects {fxg:?}"
        );
        assert_eq!(s1.counts.graph_replays, s0.counts.graph_replays + 1);
        rig.replays += 1;
    } else {
        assert_eq!(
            route,
            ServeRoute::Graph(StepRoute::EagerCaptured),
            "pos {pos} bucket {bucket:?}: expected eager token + capture"
        );
        assert_eq!(route.backend(), DecodeBackend::Eager);
        assert_eq!(glaunch, 0, "pos {pos}: capture launches nothing");
        assert_eq!(s1.counts.graph_arm_steps, s0.counts.graph_arm_steps + 1);
        assert_eq!(s1.graph.captures, s0.graph.captures + 1);
        assert_eq!(
            s1.graph.nodes,
            expect_nodes(&gpu),
            "pos {pos}: the exact target's launch census"
        );
        rig.key = Some(plan.key.clone());
        rig.captured += 1;
    }
    assert_eq!(
        serve_stats(b).unwrap().graph.capture_failures,
        0,
        "pos {pos}: no capture failure"
    );
    let pg = post_state(b, gpu, pos, lg);
    let w_g = wit.then(|| witness(b, gpu, pos));
    if let Some(d) = compare_post(&pe, &pg) {
        let d = d.replace("stock", "eager").replace("frozen", "served");
        panic!(
            "MISMATCH pos {pos} ({}): served graph vs served eager first differing site: {d}",
            route_name(&route)
        );
    }
    if wit {
        let (wp, we, wg) = (w_pre.unwrap(), w_e.unwrap(), w_g.unwrap());
        assert_eq!(
            we, wp,
            "pos {pos}: eager arm changed a non-write-slot KV row"
        );
        assert_eq!(
            wg, wp,
            "pos {pos}: graph arm changed a non-write-slot KV row"
        );
    }
    rig.rec.line(format!(
        "{{\"pos\":{pos},\"bucket\":[{},{}],\"route\":\"{}\",\"graph_launches\":{glaunch},\"module_launches\":{},\"logits_sha256\":\"{}\",\"ok\":true}}",
        bucket.0,
        bucket.1,
        route_name(&route),
        fxg.launches,
        sha(f32_bytes(&pe.logits))
    ));
    eprintln!(
        "  pos {pos:5} bucket [{},{}] {:13} bitwise-equal to the eager arm (logits+KV slot+conv+tags){}",
        bucket.0,
        bucket.1,
        route_name(&route),
        if wit { " witness" } else { "" }
    );
    route
}

fn segment(
    b: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    rig: &mut Rig,
    toks: &[u32],
    (start, end, first): (usize, usize, Expect),
) {
    reset(b, gpu);
    prefill(b, gpu, &toks[..start]);
    eprintln!("segment {start}..={end} (first step expects {first:?})");
    for pos in start..=end {
        let wit = matches!(pos, 1023 | 1024 | 1025 | 2047 | 2048 | 4095 | 4096) || pos == start;
        let e = if pos == start { first } else { Expect::Auto };
        step(b, gpu, rig, toks[pos], pos, wit, e);
    }
}

/// Prime the shared scratch to its prefill high-water before the first capture.
fn prewarm(b: &mut Inkling2Bundle, gpu: &mut Gpu, toks: &[u32], max_seq: usize) {
    reset(b, gpu);
    prefill(b, gpu, &toks[..max_seq.saturating_sub(1).min(2052)]);
}

fn run_matrix(max_seq: usize, segments: &[(usize, usize, Expect)], name: &str, pm4: bool) {
    run_matrix_rig(max_seq, segments, name, pm4, false);
}

/// `run_matrix` for the graph (`pm4 == false`), the PM4 route (`pm4`) or the Halo owned route (`halo`).
fn run_matrix_rig(
    max_seq: usize,
    segments: &[(usize, usize, Expect)],
    name: &str,
    pm4: bool,
    halo: bool,
) {
    let mut gpu = if halo {
        init_gpu_halo()
    } else if pm4 {
        init_gpu_pm4()
    } else {
        init_gpu()
    };
    let mut b = load(&mut gpu, max_seq);
    admit_row(&b, &gpu).expect("the artifact must be in the admitted row");
    let toks = tokens(max_seq + 16);
    prewarm(&mut b, &mut gpu, &toks, max_seq);
    let mut rig = if halo {
        Rig::new_halo(name)
    } else if pm4 {
        Rig::new_pm4(name)
    } else {
        Rig::new(name)
    };
    for &s in segments {
        segment(&mut b, &mut gpu, &mut rig, &toks, s);
        // The last legal row's successor and an out-of-order step are refused
        // with the state and the tape untouched.
        let last = max_seq.min(8192) - 1;
        if s.1 == last {
            refusals(&mut b, &mut gpu, s.1);
            if rig.halo || (pm4 && r9_hook()) {
                // The out-of-order refusal is a stale-cursor plan error: it latches the owned route's session
                // decline (the product's contract). A session reset lifts it; the ledger below then sees only
                // the counted plan declines of the refused inputs.
                reset(&mut b, &mut gpu);
            }
        }
    }
    if rig.halo {
        // The deciding ledger first: the corrupted-state cells below add declined tokens on purpose.
        let o = assert_halo_ledger(&b, name);
        assert_eq!(o.owned as usize, rig.replays);
        assert_eq!(o.prepares as usize, rig.captured);
        assert_eq!(halo_warm_steps(&b) as usize, rig.halo_warm.len());
        bad_state_halo(&mut b, &mut gpu, &toks);
    } else if pm4 && r9_hook() {
        // The lab exact-gfx1201 hook: the owned program was the executor (R replayed / recorded nothing so far),
        // and the deciding ledger comes first, as on Halo: the corrupted-state cells below add declined tokens
        // (counted plan declines and sticky hits) and run those tokens on R on purpose.
        let st = serve_stats(&b).unwrap();
        assert_eq!(st.counts.pm4_replays + st.counts.pm4_record_steps, 0);
        assert_eq!(st.pm4.recordings, 0);
        assert_eq!(st.counts.graph_replays + st.counts.graph_arm_steps, 0);
        let o = assert_halo_ledger(&b, name);
        assert_eq!(o.owned as usize, rig.replays);
        assert_eq!(o.prepares as usize, rig.captured);
        bad_state_halo(&mut b, &mut gpu, &toks);
    } else {
        bad_state_refusals(&mut b, &mut gpu, &toks);
    }
    let st = serve_stats(&b).unwrap();
    eprintln!(
        "decode_serve_hw {name}: ALL BITWISE-EQUAL; pm4 {} replays / {} recordings / {} releases, graph {} replays / {} captures / {} destroys / {} graph launches, eager steps {} (killed arm)",
        st.counts.pm4_replays,
        st.pm4.recordings,
        st.pm4.releases,
        st.counts.graph_replays,
        st.graph.captures,
        st.graph.destroys,
        st.graph.graph_launches,
        st.counts.eager,
    );
    if halo {
        // The Halo owned program was the executor: no R, no graph (the clean ledger, one frozen warm token per
        // bucket entered and one prepare per key change were asserted before the corrupted-state cells).
        assert_eq!(
            st.counts.pm4_replays + st.counts.pm4_record_steps + st.counts.pm4_warm_steps,
            0
        );
        assert_eq!(st.pm4.recordings, 0);
        assert_eq!(st.counts.graph_replays + st.counts.graph_arm_steps, 0);
        assert!(release_decode_graph(&mut b, &mut gpu));
    } else if pm4 && owned_on() {
        if !r9_hook() {
            // The owned program was the executor: R replayed / recorded nothing; the ledger is clean. (The
            // gfx1201 hook's ledger and R's idleness were asserted before its corrupted-state cells.)
            assert_eq!(st.counts.pm4_replays + st.counts.pm4_record_steps, 0);
            assert_eq!(st.pm4.recordings, 0);
            let o = assert_owned_clean(&b, name);
            assert_eq!(o.owned as usize, rig.replays);
            assert_eq!(o.prepares as usize, rig.captured);
        }
        assert_eq!(st.counts.graph_replays + st.counts.graph_arm_steps, 0);
        assert!(st.pm4_sticky.is_none() && !st.pm4_quarantined);
        assert!(release_decode_graph(&mut b, &mut gpu));
    } else if pm4 {
        assert_eq!(st.counts.pm4_replays as usize, rig.replays);
        assert_eq!(st.pm4.recordings as usize, rig.captured);
        assert_eq!(st.counts.graph_replays + st.counts.graph_arm_steps, 0);
        assert!(st.pm4_sticky.is_none() && !st.pm4_quarantined);
        assert!(release_decode_graph(&mut b, &mut gpu));
        assert!(
            !gpu.replay.prepared_pm4_plan_ready(),
            "release dropped the prepared tape"
        );
    } else {
        assert_eq!(st.counts.graph_replays as usize, rig.replays);
        assert_eq!(st.counts.graph_arm_steps as usize, rig.captured);
        assert_eq!(st.graph.graph_launches, st.counts.graph_replays);
        assert_eq!(st.graph.capture_failures, 0);
        assert!(st.sticky.is_none());
        assert_eq!(st.counts.pm4_replays + st.counts.pm4_warm_steps, 0);
        assert!(release_decode_graph(&mut b, &mut gpu));
        assert!(
            gpu.graphs.graph_exec.is_none(),
            "release destroyed the graph"
        );
        assert!(
            gpu.graphs.ar_forward_blobs.is_empty(),
            "release freed the graph-owned blobs"
        );
    }
}

fn refusals(b: &mut Inkling2Bundle, gpu: &mut Gpu, last_legal: usize) {
    let gs = b.gpu_state.as_ref().unwrap();
    assert_eq!(gs.seq_pos, last_legal + 1);
    let before = (gs.seq_pos, gs.visit_cap.clone(), gs.visit_pos_tags.clone());
    let s0 = serve_stats(b).unwrap();
    let e = served(b, gpu, 7, last_legal + 1, true).expect_err("next position past the cap");
    eprintln!("  refused pos {} (cap): {e}", last_legal + 1);
    let e = served(b, gpu, 7, last_legal, true).expect_err("out-of-order position");
    eprintln!("  refused pos {last_legal} (out-of-order): {e}");
    let gs = b.gpu_state.as_ref().unwrap();
    assert_eq!(
        (gs.seq_pos, &gs.visit_cap, &gs.visit_pos_tags),
        (before.0, &before.1, &before.2),
        "a refusal advanced the host state"
    );
    let s1 = serve_stats(b).unwrap();
    assert_eq!(s0.counts, s1.counts, "a refusal executed nothing");
    assert_eq!(s0.graph.graph_launches, s1.graph.graph_launches);
}

/// Halo: a corrupted host state (visit cap, position tag) makes `plan_decode_step_with` fail, which the Halo
/// owned hook sends to the incumbent eager step before anything is staged. That incumbent (stock decode) does
/// not validate the visit cap itself (the graph and PM4 routes refuse through the plan; the eager step publishes
/// every cursor from the step's own position when it succeeds, so a stale cap is repaired), and it reads a
/// position tag only for the keys of an SWA window. A tag it does read and finds wrong is refused mid-step: the
/// eager route then joins the device and latches `NeedsReset` (cursors untouched), which the reset below lifts
/// together with the owned route's session decline. The contract is that the owned route behaves exactly as the
/// incumbent eager route does: the same accept/refuse outcome, no
/// owned step and no warm step moved. The decline is never silent and sticky: the plan error is counted once
/// (`plan_declines`, and the token in `fallback_tokens`), the next token runs eager without planning the owned
/// route again (`sticky_hits`, even when the incumbent's step repaired the cursor), and a reset re-admits the
/// owned route. Position out-of-order steps are refused by both.
fn bad_state_halo(b: &mut Inkling2Bundle, gpu: &mut Gpu, toks: &[u32]) {
    for kind in 0..2 {
        let corrupt = |b: &mut Inkling2Bundle| {
            let gs = b.gpu_state.as_mut().unwrap();
            if kind == 0 {
                gs.visit_cap[7] += 1;
            } else {
                gs.visit_pos_tags[3][10] = 999;
            }
        };
        reset(b, gpu);
        prefill(b, gpu, &toks[..40]);
        corrupt(b);
        let o0 = owned_ctr(b);
        let w0 = halo_warm_steps(b);
        let owned_ok = served(b, gpu, toks[40], 40, true).is_ok();
        let o1 = owned_ctr(b);
        assert_eq!(
            o1,
            Oc {
                plan_declines: o0.plan_declines + 1,
                fallback: o0.fallback + 1,
                ..o0
            },
            "kind {kind}: one plan decline, one fallback token, no owned step on a corrupted state"
        );
        assert_eq!(
            halo_warm_steps(b),
            w0,
            "kind {kind}: no warm step on a corrupted state"
        );
        #[cfg(feature = "lab")]
        {
            let st = hipfire_arch_inkling2::decode_serve::owned_stats(b).expect("owned stats");
            assert!(
                st.session_sticky.is_some(),
                "kind {kind}: a state-inconsistency plan error latches the session"
            );
            assert!(
                !st.counters.is_clean(),
                "kind {kind}: a declined token is not a clean owned cell"
            );
        }
        if owned_ok {
            // The next token: eager without re-planning the owned route (sticky), whatever the state is now.
            served(b, gpu, toks[41], 41, true).expect("the incumbent runs the next token");
            assert_eq!(
                owned_ctr(b),
                Oc {
                    sticky: o1.sticky + 1,
                    fallback: o1.fallback + 1,
                    ..o1
                },
                "kind {kind}: a sticky token is one sticky hit and one fallback, no new plan decline, no owned step"
            );
            assert_eq!(halo_warm_steps(b), w0, "kind {kind}: sticky, no warm step");
        }
        // A reset re-admits: the clean token runs on the owned route (or its frozen warm token), declined no more.
        let o2 = owned_ctr(b);
        let w2 = halo_warm_steps(b);
        reset(b, gpu);
        prefill(b, gpu, &toks[..40]);
        served(b, gpu, toks[40], 40, true).expect("a clean token after the reset");
        let o3 = owned_ctr(b);
        assert_eq!(
            (o3.plan_declines, o3.fallback, o3.sticky),
            (o2.plan_declines, o2.fallback, o2.sticky),
            "kind {kind}: a reset re-admits the owned route"
        );
        assert_eq!(
            o3.owned + halo_warm_steps(b),
            o2.owned + w2 + 1,
            "kind {kind}: the clean token after the reset is an owned step or the bucket's warm token"
        );
        #[cfg(feature = "lab")]
        assert!(
            hipfire_arch_inkling2::decode_serve::owned_stats(b)
                .expect("owned stats")
                .session_sticky
                .is_none(),
            "kind {kind}: the reset lifted the session decline"
        );
        reset(b, gpu);
        prefill(b, gpu, &toks[..40]);
        corrupt(b);
        let eager_ok = if r9_hook() {
            // The incumbent of the gfx1201 route is R (the retained PM4 route): the owned route must accept or
            // refuse a corrupted state exactly as R does. R is the lab per-call route selector (the policy is
            // immutable per load; the selector sends the one token to R and counts nothing).
            lab_route_to_r(b, true);
            let ok = served(b, gpu, toks[40], 40, true).is_ok();
            lab_route_to_r(b, false);
            ok
        } else {
            served(b, gpu, toks[40], 40, false).is_ok()
        };
        assert_eq!(
            owned_ok, eager_ok,
            "kind {kind}: the owned route must accept or refuse a corrupted state exactly as the incumbent eager route"
        );
        eprintln!(
            "  corrupted state kind {kind}: owned route and incumbent eager both {}",
            if eager_ok { "accept" } else { "refuse" }
        );
    }
    reset(b, gpu);
    prefill(b, gpu, &toks[..40]);
    served(b, gpu, toks[40], 41, true).expect_err("ahead");
    served(b, gpu, toks[40], 39, true).expect_err("behind");
}

/// The lab per-call route selector (`true`: R, `false`: the owned route); only a lab build has it, and only the
/// lab exact-gfx1201 policy (`r9_hook`) reaches it.
fn lab_route_to_r(b: &mut Inkling2Bundle, on: bool) {
    #[cfg(feature = "lab")]
    hipfire_arch_inkling2::decode_serve::set_lab_route_to_r(b, on).expect("route selector");
    #[cfg(not(feature = "lab"))]
    let _ = (b, on);
}

fn bad_state_refusals(b: &mut Inkling2Bundle, gpu: &mut Gpu, toks: &[u32]) {
    reset(b, gpu);
    prefill(b, gpu, &toks[..40]);
    let gs = b.gpu_state.as_mut().unwrap();
    gs.visit_cap[7] += 1;
    let e = served(b, gpu, toks[40], 40, true).expect_err("bad visit_cap");
    eprintln!("  refused (visit_cap): {e}");
    let gs = b.gpu_state.as_mut().unwrap();
    gs.visit_cap[7] -= 1;
    let t = gs.visit_pos_tags[3][10];
    gs.visit_pos_tags[3][10] = 999;
    let e = served(b, gpu, toks[40], 40, true).expect_err("bad tag");
    eprintln!("  refused (tag): {e}");
    let gs = b.gpu_state.as_mut().unwrap();
    gs.visit_pos_tags[3][10] = t;
    served(b, gpu, toks[40], 41, true).expect_err("ahead");
    served(b, gpu, toks[40], 39, true).expect_err("behind");
}

/// Clipped non-power-of-two capacity 2053 through the served wrapper: 64
/// consecutive same-bucket steps from ctx 128, the 190..194 crossing, an
/// 81-step run, the 1022..1026 SWA wrap, the 2046..2052 wrap + 8->16 split
/// crossing and last legal row, a reset into a different bucket (127 -> 128),
/// and a reset into the retained bucket again.
#[test]
#[ignore = "needs the typed-XTS artifact on a gfx1201 / gfx1100 / gfx1151 card"]
fn served_graph_vs_eager_clipped_2053() {
    use Expect::*;
    run_matrix(
        2053,
        &[
            (128, 191, Captured),
            (190, 194, Replay),
            (300, 380, Replay),
            (1022, 1026, Replay),
            (2046, 2052, Replay),
            (96, 134, Captured),
            (186, 198, Replay),
        ],
        "serve-clipped2053.jsonl",
        false,
    );
}

/// 4094..4098 across the 4095 -> 4096 16 -> 8 split-band change; 4100 refused.
#[test]
#[ignore = "needs the typed-XTS artifact on a gfx1201 / gfx1100 / gfx1151 card"]
fn served_graph_vs_eager_4100() {
    run_matrix(
        4100,
        &[(4090, 4099, Expect::Captured)],
        "serve-cap4100.jsonl",
        false,
    );
}

/// Capacity exactly at the 1024 ring break.
#[test]
#[ignore = "needs the typed-XTS artifact on a gfx1201 / gfx1100 / gfx1151 card"]
fn served_graph_vs_eager_1024() {
    run_matrix(
        1024,
        &[(1010, 1023, Expect::Captured), (0, 30, Expect::Captured)],
        "serve-cap1024.jsonl",
        false,
    );
}

/// Positive control: a flipped conv bit in the graph arm of a replay step is
/// reported at its first differing site (the oracle is able to fail).
#[test]
#[ignore = "needs the typed-XTS artifact on a gfx1201 / gfx1100 / gfx1151 card"]
#[should_panic(expected = "MISMATCH")]
fn planted_conv_fault_in_a_served_replay_is_caught() {
    let mut gpu = init_gpu();
    let mut b = load(&mut gpu, 300);
    let toks = tokens(320);
    prewarm(&mut b, &mut gpu, &toks, 300);
    reset(&mut b, &mut gpu);
    prefill(&mut b, &mut gpu, &toks[..130]);
    let mut rig = Rig::new("serve-planted.jsonl");
    step(
        &mut b,
        &mut gpu,
        &mut rig,
        toks[130],
        130,
        false,
        Expect::Captured,
    );
    // The step itself restores the pre-state before the graph arm; flip a conv
    // bit between the arms by hand in a replay-only variant of the lockstep.
    let pos = 131;
    let pre = save_pre(&b, &gpu, pos);
    poison(&mut b, &mut gpu, 5);
    let le = served(&mut b, &mut gpu, toks[pos], pos, false).unwrap();
    let pe = post_state(&b, &gpu, pos, le);
    restore(&mut b, &gpu, &pre);
    let gs = b.gpu_state.as_ref().unwrap();
    let mut bytes = gpu.download_raw_bytes(&gs.conv[20]).unwrap();
    bytes[6656 * 4 + 5 * 4 + 3] ^= 0x20;
    gpu.memcpy_htod_auto(&gs.conv[20].buf, &bytes).unwrap();
    let lg = served(&mut b, &mut gpu, toks[pos], pos, true).unwrap();
    assert_eq!(last_route(&b), ServeRoute::Graph(StepRoute::Replay));
    let pg = post_state(&b, &gpu, pos, lg);
    if let Some(d) = compare_post(&pe, &pg) {
        panic!("MISMATCH pos {pos} (replay): first differing site: {d}");
    }
}

/// The existing kill switches select the incumbent eager decode and never
/// touch a graph; an out-of-row load (here: F16 expert tier) is refused with a
/// typed reason and runs eager; flipping back re-admits.
#[test]
#[ignore = "needs the typed-XTS artifact on a gfx1201 / gfx1100 / gfx1151 card"]
fn kill_switches_and_ineligible_rows_run_eager() {
    let mut gpu = init_gpu();
    let mut b = load(&mut gpu, 400);
    let toks = tokens(420);
    prewarm(&mut b, &mut gpu, &toks, 400);
    reset(&mut b, &mut gpu);
    prefill(&mut b, &mut gpu, &toks[..140]);
    let g0 = launch_counters::graph_launch::count();
    let mut pos = 140;

    // HIPFIRE_GRAPH=0 (flags.graph_forward = Some(false)).
    served(&mut b, &mut gpu, toks[pos], pos, false).unwrap();
    pos += 1;
    assert_eq!(last_route(&b), ServeRoute::Eager(EagerReason::Killed));
    // HIPFIRE_AR_GRAPH=0 (flags.graph_ar = false).
    set_graph_flags(&mut gpu, false, None);
    let mut l = Vec::new();
    forward_plain_ar_gpu(&mut b, &mut gpu, toks[pos], pos, &mut l).unwrap();
    set_graph_flags(&mut gpu, true, None);
    pos += 1;
    assert_eq!(last_route(&b), ServeRoute::Eager(EagerReason::Killed));
    // An explicit HIPFIRE_GRAPH=1 still admits the row (not the kill switch).
    set_graph_flags(&mut gpu, true, Some(true));
    forward_plain_ar_gpu(&mut b, &mut gpu, toks[pos], pos, &mut l).unwrap();
    set_graph_flags(&mut gpu, true, None);
    pos += 1;
    assert_eq!(
        last_route(&b),
        ServeRoute::Graph(StepRoute::EagerCaptured),
        "an explicit HIPFIRE_GRAPH=1 arms the graph"
    );
    assert_eq!(launch_counters::graph_launch::count(), g0);

    // Out-of-row: the F16 expert tier is not A8. Typed reason, exact eager
    // logits (it IS the incumbent), the armed tape untouched.
    let armed = serve_stats(&b).unwrap().graph.clone();
    let epoch0 = rdna_compute::scratch::scratch_growth_epoch();
    let saved = b.gpu_state.as_ref().unwrap().prefill_routes;
    b.gpu_state.as_mut().unwrap().prefill_routes =
        PrefillRoutes::parse("dense=f16,experts=f16").unwrap();
    let want = {
        let pre = save_pre(&b, &gpu, pos);
        let l = forward_decode_gpu(&mut b, &mut gpu, toks[pos], pos).unwrap();
        restore(&mut b, &gpu, &pre);
        l
    };
    forward_plain_ar_gpu(&mut b, &mut gpu, toks[pos], pos, &mut l).unwrap();
    b.gpu_state.as_mut().unwrap().prefill_routes = saved;
    match last_route(&b) {
        ServeRoute::Eager(EagerReason::Ineligible(why)) => {
            eprintln!("  F16 expert tier refused: {why}");
            assert!(why.contains("A8"), "{why}");
        }
        other => panic!("expected a typed ineligible reason, got {other:?}"),
    }
    assert_eq!(sha(f32_bytes(&want)), sha(f32_bytes(&l)));
    assert_eq!(
        serve_stats(&b).unwrap().graph.graph_launches,
        armed.graph_launches
    );
    pos += 1;

    // Re-admitted. The F16-tier steps may have grown the shared scratch (a new
    // layout epoch = a new key): then the tape re-arms, otherwise the retained
    // tape replays. Either way the graph backend is back and the step is exact.
    let want = {
        let pre = save_pre(&b, &gpu, pos);
        let l = served(&mut b, &mut gpu, toks[pos], pos, false).unwrap();
        restore(&mut b, &gpu, &pre);
        l
    };
    let epoch_moved = rdna_compute::scratch::scratch_growth_epoch() != epoch0;
    forward_plain_ar_gpu(&mut b, &mut gpu, toks[pos], pos, &mut l).unwrap();
    assert_eq!(
        last_route(&b),
        ServeRoute::Graph(if epoch_moved {
            StepRoute::EagerCaptured
        } else {
            StepRoute::Replay
        }),
        "re-admission: the key rule (scratch epoch moved: {epoch_moved})"
    );
    assert_eq!(sha(f32_bytes(&want)), sha(f32_bytes(&l)));
    pos += 1;
    if epoch_moved {
        forward_plain_ar_gpu(&mut b, &mut gpu, toks[pos], pos, &mut l).unwrap();
        assert_eq!(last_route(&b), ServeRoute::Graph(StepRoute::Replay));
    }
    assert!(release_decode_graph(&mut b, &mut gpu));
}

/// A prompt prefill whose last block is ONE row (the one-row tail) runs the
/// incumbent blocked prefill and never selects, arms, replays or disturbs the
/// graph; decode after it matches the eager arm.
#[test]
#[ignore = "needs the typed-XTS artifact on a gfx1201 / gfx1100 / gfx1151 card"]
fn prefill_one_row_tail_never_selects_the_graph() {
    let mut gpu = init_gpu();
    let mut b = load(&mut gpu, 400);
    let toks = tokens(420);
    prewarm(&mut b, &mut gpu, &toks, 400);
    let mut rig = Rig::new("serve-prefill-tail.jsonl");
    segment(
        &mut b,
        &mut gpu,
        &mut rig,
        &toks,
        (60, 64, Expect::Captured),
    );
    let s0 = serve_stats(&b).unwrap();
    assert!(s0.counts.graph_replays >= 3);
    let g0 = launch_counters::graph_launch::count();

    // Same prompt, prefilled with a final one-row block (forward_prefill_gpu,
    // PrefillLogits::Last), exactly as the generation loop's prompt prefill.
    reset(&mut b, &mut gpu);
    forward_prefill_gpu(&mut b, &mut gpu, &toks[..60], 0, PrefillLogits::None).unwrap();
    let fx0 = memory_effects::snapshot();
    let mut tail = Vec::new();
    forward_prefill_gpu(
        &mut b,
        &mut gpu,
        &toks[60..61],
        60,
        PrefillLogits::Last(&mut tail),
    )
    .unwrap();
    let fx = memory_effects::snapshot().since(fx0);
    assert!(fx.launches > 0, "the one-row tail ran module launches");
    assert_eq!(
        launch_counters::graph_launch::count(),
        g0,
        "the one-row prefill tail launched a graph"
    );
    let s1 = serve_stats(&b).unwrap();
    assert_eq!(s0.counts, s1.counts, "no served step: nothing selected");
    assert_eq!(s0.graph.graph_launches, s1.graph.graph_launches);
    assert_eq!(s0.graph.captures, s1.graph.captures);
    // The tail is the incumbent one-row decode, bit for bit.
    reset(&mut b, &mut gpu);
    forward_prefill_gpu(&mut b, &mut gpu, &toks[..60], 0, PrefillLogits::None).unwrap();
    let eager = forward_decode_gpu(&mut b, &mut gpu, toks[60], 60).unwrap();
    assert_eq!(sha(f32_bytes(&tail)), sha(f32_bytes(&eager)));
    // A prefill of ONE row from position 0 (a one-token prompt) likewise.
    reset(&mut b, &mut gpu);
    let g1 = launch_counters::graph_launch::count();
    forward_prefill_gpu(
        &mut b,
        &mut gpu,
        &toks[..1],
        0,
        PrefillLogits::Last(&mut tail),
    )
    .unwrap();
    assert_eq!(launch_counters::graph_launch::count(), g1);
    // Decode after the prefill is exact against the eager arm, whichever route
    // (retained tape or re-arm) the wrapper picks.
    reset(&mut b, &mut gpu);
    forward_prefill_gpu(&mut b, &mut gpu, &toks[..60], 0, PrefillLogits::None).unwrap();
    forward_prefill_gpu(&mut b, &mut gpu, &toks[60..61], 60, PrefillLogits::None).unwrap();
    for pos in 61..66 {
        step(
            &mut b,
            &mut gpu,
            &mut rig,
            toks[pos],
            pos,
            false,
            Expect::Auto,
        );
    }
    assert!(release_decode_graph(&mut b, &mut gpu));
}

/// What the fail-closed rollback does to the Gpu (`invalidate_graph_state`)
/// and the explicit release never leave the wrapper replaying a destroyed
/// graph: the next step re-arms (an eager token + a recording) and is exact.
#[test]
#[ignore = "needs the typed-XTS artifact on a gfx1201 / gfx1100 / gfx1151 card"]
fn rollback_and_release_invalidate_the_tape_without_panic() {
    let mut gpu = init_gpu();
    let mut b = load(&mut gpu, 400);
    let toks = tokens(420);
    prewarm(&mut b, &mut gpu, &toks, 400);
    let mut rig = Rig::new("serve-rollback.jsonl");
    use Expect::*;
    segment(&mut b, &mut gpu, &mut rig, &toks, (150, 153, Captured));
    // The production rollback epilogue: reset + invalidate captured graphs.
    gpu.invalidate_graph_state();
    reset(&mut b, &mut gpu);
    segment(&mut b, &mut gpu, &mut rig, &toks, (150, 153, Captured));
    // Explicit release (what free_gpu does), then the same step range.
    assert!(release_decode_graph(&mut b, &mut gpu));
    assert!(gpu.graphs.graph_exec.is_none());
    segment(&mut b, &mut gpu, &mut rig, &toks, (150, 153, Captured));
    assert!(release_decode_graph(&mut b, &mut gpu));
}

/// A capture failure after the warm token through the wrapper: that step's
/// exact eager logits, one commit, sticky eager afterwards (not cleared by a
/// reset or another bucket), the kill-free wrapper still reports why.
#[test]
#[ignore = "needs the typed-XTS artifact on a gfx1201 / gfx1100 / gfx1151 card"]
fn capture_failure_is_sticky_through_the_wrapper() {
    let mut gpu = init_gpu();
    let mut b = load(&mut gpu, 400);
    let toks = tokens(420);
    prewarm(&mut b, &mut gpu, &toks, 400);
    reset(&mut b, &mut gpu);
    prefill(&mut b, &mut gpu, &toks[..140]);
    let want = {
        let pre = save_pre(&b, &gpu, 140);
        let l = forward_decode_gpu(&mut b, &mut gpu, toks[140], 140).unwrap();
        restore(&mut b, &gpu, &pre);
        l
    };
    gpu.graphs.host_cpu_weights = true; // begin_graph_capture refuses (injected)
    let l = served(&mut b, &mut gpu, toks[140], 140, true)
        .expect("the eager token is returned despite the capture failure");
    gpu.graphs.host_cpu_weights = false;
    match last_route(&b) {
        ServeRoute::Graph(StepRoute::Eager(EagerWhy::CaptureFailed(why))) => {
            eprintln!("  capture failed (injected): {why}")
        }
        other => panic!("expected a capture failure, got {other:?}"),
    }
    assert_eq!(sha(f32_bytes(&want)), sha(f32_bytes(&l)));
    assert_eq!(b.gpu_state.as_ref().unwrap().seq_pos, 141, "committed once");
    assert!(gpu.graphs.graph_exec.is_none());
    for pos in 141..145 {
        let pre = save_pre(&b, &gpu, pos);
        let want = forward_decode_gpu(&mut b, &mut gpu, toks[pos], pos).unwrap();
        restore(&mut b, &gpu, &pre);
        let l = served(&mut b, &mut gpu, toks[pos], pos, true).unwrap();
        assert!(matches!(
            last_route(&b),
            ServeRoute::Eager(EagerReason::Sticky(_))
        ));
        assert_eq!(sha(f32_bytes(&want)), sha(f32_bytes(&l)));
    }
    reset(&mut b, &mut gpu);
    prefill(&mut b, &mut gpu, &toks[..100]);
    served(&mut b, &mut gpu, toks[100], 100, true).unwrap();
    assert!(matches!(
        last_route(&b),
        ServeRoute::Eager(EagerReason::Sticky(_))
    ));
    let st = serve_stats(&b).unwrap();
    assert_eq!((st.graph.replays, st.graph.graph_launches), (0, 0));
    assert!(release_decode_graph(&mut b, &mut gpu));
}

/// Reload: freeing the load (`ArchModel::free_gpu`) quiesces and destroys its
/// graph before the weights/state go; a fresh load starts a fresh executor
/// (no stale tape, no inherited sticky) and is bitwise the eager arm.
#[test]
#[ignore = "needs the typed-XTS artifact on a gfx1201 / gfx1100 / gfx1151 card"]
fn reload_releases_the_graph_and_starts_a_fresh_executor() {
    let mut gpu = init_gpu();
    let mut b = load(&mut gpu, 400);
    let toks = tokens(420);
    prewarm(&mut b, &mut gpu, &toks, 400);
    let mut rig = Rig::new("serve-reload.jsonl");
    segment(
        &mut b,
        &mut gpu,
        &mut rig,
        &toks,
        (150, 154, Expect::Captured),
    );
    assert!(gpu.graphs.graph_exec.is_some(), "a graph is held");
    let blobs = gpu.graphs.ar_forward_blobs.len();
    assert_eq!(blobs, expect_nodes(&gpu));
    Box::new(b).free_gpu(&mut gpu);
    assert!(
        gpu.graphs.graph_exec.is_none(),
        "free_gpu destroyed the graph before the weights"
    );
    assert!(gpu.graphs.ar_forward_blobs.is_empty());
    // Unload drains the pool once (parked scratch is not live): a 24 GiB card
    // cannot hold the first load's parked blocks plus a second full upload.
    gpu.drain_pool();

    let mut b2 = load(&mut gpu, 400);
    assert!(
        serve_stats(&b2).is_none(),
        "a new load has no inherited serving state"
    );
    prewarm(&mut b2, &mut gpu, &toks, 400);
    let mut rig2 = Rig::new("serve-reload2.jsonl");
    segment(
        &mut b2,
        &mut gpu,
        &mut rig2,
        &toks,
        (150, 154, Expect::Captured),
    );
    assert!(release_decode_graph(&mut b2, &mut gpu));
    Box::new(b2).free_gpu(&mut gpu);
}

fn pearson(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let n = a.len() as f64;
    let (ma, mb) = (
        a.iter().map(|&v| v as f64).sum::<f64>() / n,
        b.iter().map(|&v| v as f64).sum::<f64>() / n,
    );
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

/// Gate 3b (tokens 1..N logits against the CPU cached decode; same tokens,
/// reference and bars as `gpu_parity::gate3b`) through the SERVED wrapper at
/// the product default: position 0 arms the graph (eager warm token + capture),
/// positions 1..3 are graph replays, and every one must clear the same bars.
fn gate3b_served(pm4: bool) {
    gate3b_served_rig(pm4, false);
}

/// `gate3b_served` for the graph, the PM4 route, or (`halo`) the Halo owned route: position 0 is the
/// bucket's frozen warm token, positions 1..3 are owned steps of one prepared program.
fn gate3b_served_rig(pm4: bool, halo: bool) {
    const TOKENS: [u32; 4] = [5000, 12345, 777, 31274];
    const R_MIN: f32 = 0.99;
    let art = std::env::var("INKLING2_MQ4").expect("set INKLING2_MQ4");
    let hfq = HfqFile::open(std::path::Path::new(&art)).expect("open artifact");
    let cfg = Inkling2Config::from_metadata_json(&hfq.metadata_json).expect("config");
    let weights = Inkling2Weights::load(&hfq, &cfg).expect("weights");
    let vocab = cfg.unpadded_vocab_size;
    let e = cfg.n_embd;
    let mut want = Vec::new();
    {
        let (_, emb) = weights.f32("model.llm.embed.weight").expect("embed");
        let mut st = CpuDecodeState::new(&cfg, 16).expect("cpu state");
        for (pos, &t) in TOKENS.iter().enumerate() {
            let x = &emb[t as usize * e..(t as usize + 1) * e];
            let hidden =
                forward_token_cached(&weights, &cfg, &mut st, x, pos).expect("cpu forward");
            let l = lm_head_logits(&weights, &cfg, &hidden).expect("cpu logits");
            want.push(l[..vocab].to_vec());
        }
    }
    let mut gpu = if halo {
        init_gpu_halo()
    } else if pm4 {
        init_gpu_pm4()
    } else {
        init_gpu()
    };
    let (gw, gs) = upload(
        &weights,
        &cfg,
        &mut gpu,
        64,
        hipfire_arch_inkling2::Inkling2KvCodec::F16,
    )
    .expect("upload");
    let mut b = Inkling2Bundle {
        config: cfg,
        weights,
        state: Inkling2State { seq_pos: 0 },
        eos_tok: 200006,
        gpu_weights: Some(gw),
        gpu_state: Some(gs),
    };
    admit_row(&b, &gpu).expect("the artifact must be in the admitted row");
    let mut fails = Vec::new();
    for (pos, &t) in TOKENS.iter().enumerate() {
        let got = served(&mut b, &mut gpu, t, pos, true).expect("served logits");
        let route = last_route(&b);
        let w = &want[pos];
        assert_eq!(got.len(), w.len());
        let r = pearson(&got, w);
        let (am_got, am_want) = (argmax(&got), argmax(w));
        eprintln!(
            "gate3b-served: pos {pos} tok {t} [{}]: r={r:.7} argmax gpu={am_got} cpu={am_want}",
            route_name(&route)
        );
        if am_got != am_want {
            fails.push(format!("pos {pos}: argmax gpu {am_got} vs cpu {am_want}"));
        }
        if r < R_MIN {
            fails.push(format!("pos {pos}: r {r} below {R_MIN}"));
        }
    }
    let st = serve_stats(&b).unwrap();
    if halo {
        assert_eq!(
            (
                st.counts.pm4_warm_steps,
                st.counts.pm4_record_steps,
                st.counts.pm4_replays,
                st.counts.graph_arm_steps,
                st.counts.graph_replays
            ),
            (0, 0, 0, 0, 0),
            "the gate must exercise the Halo owned route: no R, no graph"
        );
        let o = assert_owned_clean(&b, "gate3b-halo");
        assert_eq!(
            (o.owned, o.prepares, o.sticky),
            (3, 1, 0),
            "positions 1..3 are owned steps of one prepared program"
        );
        assert_eq!(
            halo_warm_steps(&b),
            1,
            "position 0 is the bucket's warm token"
        );
    } else if pm4 && owned_on() {
        // The owned program ran the replays: R warmed once and recorded / replayed nothing.
        assert_eq!(
            (
                st.counts.pm4_warm_steps,
                st.counts.pm4_record_steps,
                st.counts.pm4_replays
            ),
            (1, 0, 0),
            "the gate must exercise the owned route: R warm token only"
        );
        let o = assert_owned_clean(&b, "gate3b");
        // Position 1 is the first owned step: it prepares its own bucket's program and then every other
        // bucket's, ahead of the steps that would need them (one prepare per bucket of the load, no switch).
        let buckets = hipfire_arch_inkling2::decode_step::plan_decode_step_buckets(&b, &gpu)
            .expect("one plan per bucket")
            .len() as u64;
        assert_eq!(
            (o.owned, o.prepares),
            (3, buckets),
            "positions 1..3 are owned steps of the load's prepared programs, one per bucket"
        );
        assert_eq!(o.hits, 0, "no bucket switch");
    } else if pm4 {
        assert_eq!(
            (
                st.counts.pm4_warm_steps,
                st.counts.pm4_record_steps,
                st.counts.pm4_replays
            ),
            (1, 1, 2),
            "the gate must exercise PM4: warm + record + 2 replays"
        );
    } else {
        assert_eq!(
            (st.counts.graph_arm_steps, st.counts.graph_replays),
            (1, 3),
            "the gate must exercise the graph: 1 arm + 3 replays"
        );
    }
    assert!(release_decode_graph(&mut b, &mut gpu));
    Box::new(b).free_gpu(&mut gpu);
    assert!(fails.is_empty(), "gate3b-served: {}", fails.join("; "));
    eprintln!("gate3b-served: PASS");
}

#[test]
#[ignore = "needs the typed-XTS artifact + gfx1201 / gfx1100 / gfx1151; slow CPU reference"]
fn gate3b_multi_token_logits_served_graph() {
    gate3b_served(false);
}

#[test]
#[ignore = "needs the typed-XTS artifact + gfx1201 or gfx1100 + HIPFIRE_REPLAY_BACKEND=redline; slow CPU reference"]
fn gate3b_multi_token_logits_served_pm4() {
    gate3b_served(true);
}

#[cfg(feature = "lab")]
#[test]
#[ignore = "needs the typed-XTS artifact + exact gfx1151 (--features lab), HIPFIRE_REPLAY_BACKEND unset; slow CPU reference"]
fn gate3b_multi_token_logits_served_halo_owned() {
    gate3b_served_rig(false, true);
}

/// The served PM4 route through the same lockstep oracle: warm token, recording
/// token, retained PM4 replays (bucket crossings, wraps, resets), against the
/// incumbent eager decode.
#[test]
#[ignore = "needs the typed-XTS artifact + gfx1201 or gfx1100 + HIPFIRE_REPLAY_BACKEND=redline"]
fn served_pm4_vs_eager_clipped_2053() {
    use Expect::*;
    run_matrix(
        2053,
        &[
            (128, 191, Captured),
            (190, 194, Replay),
            (300, 380, Replay),
            (1022, 1026, Replay),
            (2046, 2052, Replay),
            (96, 134, Captured),
            (186, 198, Replay),
        ],
        "serve-pm4-clipped2053.jsonl",
        true,
    );
}

#[test]
#[ignore = "needs the typed-XTS artifact + gfx1201 or gfx1100 + HIPFIRE_REPLAY_BACKEND=redline"]
fn served_pm4_vs_eager_4100() {
    run_matrix(
        4100,
        &[(4090, 4099, Expect::Captured)],
        "serve-pm4-cap4100.jsonl",
        true,
    );
}

#[test]
#[ignore = "needs the typed-XTS artifact + gfx1201 or gfx1100 + HIPFIRE_REPLAY_BACKEND=redline"]
fn served_pm4_vs_eager_1024() {
    run_matrix(
        1024,
        &[(1010, 1023, Expect::Captured), (0, 30, Expect::Captured)],
        "serve-pm4-cap1024.jsonl",
        true,
    );
}

/// The served Halo owned route through the same lockstep oracle: a frozen warm token per bucket, then owned
/// steps (bucket crossings, wraps, resets), against the incumbent eager decode.
#[cfg(feature = "lab")]
#[test]
#[ignore = "needs the typed-XTS artifact + exact gfx1151 (--features lab), HIPFIRE_REPLAY_BACKEND unset"]
fn served_halo_owned_vs_eager_clipped_2053() {
    use Expect::*;
    run_matrix_rig(
        2053,
        &[
            (128, 191, Captured),
            (190, 194, Replay),
            (300, 380, Replay),
            (1022, 1026, Replay),
            (2046, 2052, Replay),
            (96, 134, Captured),
            (186, 198, Replay),
        ],
        "serve-halo-owned-clipped2053.jsonl",
        false,
        true,
    );
}

#[cfg(feature = "lab")]
#[test]
#[ignore = "needs the typed-XTS artifact + exact gfx1151 (--features lab), HIPFIRE_REPLAY_BACKEND unset"]
fn served_halo_owned_vs_eager_4100() {
    run_matrix_rig(
        4100,
        &[(4090, 4099, Expect::Captured)],
        "serve-halo-owned-cap4100.jsonl",
        false,
        true,
    );
}

#[cfg(feature = "lab")]
#[test]
#[ignore = "needs the typed-XTS artifact + exact gfx1151 (--features lab), HIPFIRE_REPLAY_BACKEND unset"]
fn served_halo_owned_vs_eager_1024() {
    run_matrix_rig(
        1024,
        &[(1010, 1023, Expect::Captured), (0, 30, Expect::Captured)],
        "serve-halo-owned-cap1024.jsonl",
        false,
        true,
    );
}

/// A refused PM4 record (injected: the replay controller is poisoned before
/// the first step) returns that step's exact eager token once; the load then
/// leaves PM4 (tape released, controller poisoned) and runs the HIP graph: arm,
/// then replays, every step exact against the incumbent eager decode.
#[test]
#[ignore = "needs the typed-XTS artifact + gfx1201 or gfx1100 + HIPFIRE_REPLAY_BACKEND=redline"]
fn pm4_refusal_falls_back_to_the_graph() {
    let mut gpu = init_gpu_pm4();
    let mut b = load(&mut gpu, 400);
    let toks = tokens(420);
    prewarm(&mut b, &mut gpu, &toks, 400);
    reset(&mut b, &mut gpu);
    prefill(&mut b, &mut gpu, &toks[..140]);
    gpu.replay
        .poison("injected: controller poisoned before the first PM4 step");
    let mut pos = 140;
    // 1) the PM4 executor sees the poisoned controller: a sticky eager token.
    let want = {
        let pre = save_pre(&b, &gpu, pos);
        let l = served(&mut b, &mut gpu, toks[pos], pos, false).unwrap();
        restore(&mut b, &gpu, &pre);
        l
    };
    let l = served(&mut b, &mut gpu, toks[pos], pos, true).unwrap();
    assert!(
        matches!(
            last_route(&b),
            ServeRoute::Pm4(Pm4Route::Eager(EagerWhy::Sticky(_)))
        ),
        "{:?}",
        last_route(&b)
    );
    assert_eq!(sha(f32_bytes(&want)), sha(f32_bytes(&l)));
    assert_eq!(
        b.gpu_state.as_ref().unwrap().seq_pos,
        pos + 1,
        "committed once"
    );
    pos += 1;
    // 2) the load leaves PM4: graph arm, then replays; all exact.
    let mut rig = Rig::new("serve-pm4-fallback.jsonl");
    for (i, p) in (pos..pos + 6).enumerate() {
        let expect = if i == 0 {
            Expect::Captured
        } else {
            Expect::Auto
        };
        let r = step(&mut b, &mut gpu, &mut rig, toks[p], p, false, expect);
        assert!(matches!(r, ServeRoute::Graph(_)), "{r:?}");
    }
    let st = serve_stats(&b).unwrap();
    assert!(st.pm4_sticky.is_some());
    assert!(!st.pm4_quarantined);
    assert_eq!((st.counts.graph_arm_steps, st.counts.graph_replays), (1, 5));
    assert_eq!(st.counts.pm4_replays, 0);
    assert!(release_decode_graph(&mut b, &mut gpu));
}

/// Prompt prefill (including a final one-row block) never selects PM4: no
/// retained replay observation, no served step, and decode afterwards is exact.
#[test]
#[ignore = "needs the typed-XTS artifact + gfx1201 or gfx1100 + HIPFIRE_REPLAY_BACKEND=redline"]
fn pm4_prefill_one_row_tail_never_selects_the_route() {
    let mut gpu = init_gpu_pm4();
    let mut b = load(&mut gpu, 400);
    let toks = tokens(420);
    prewarm(&mut b, &mut gpu, &toks, 400);
    let mut rig = Rig::new_pm4("serve-pm4-prefill-tail.jsonl");
    segment(
        &mut b,
        &mut gpu,
        &mut rig,
        &toks,
        (60, 65, Expect::Captured),
    );
    let s0 = serve_stats(&b).unwrap();
    let obs0 = gpu.replay.replay_observation();
    if owned_on() {
        assert!(owned_ctr(&b).owned >= 3, "the owned route ran the segment");
    } else {
        assert!(s0.counts.pm4_replays >= 3);
    }
    reset(&mut b, &mut gpu);
    forward_prefill_gpu(&mut b, &mut gpu, &toks[..60], 0, PrefillLogits::None).unwrap();
    let mut tail = Vec::new();
    forward_prefill_gpu(
        &mut b,
        &mut gpu,
        &toks[60..61],
        60,
        PrefillLogits::Last(&mut tail),
    )
    .unwrap();
    let s1 = serve_stats(&b).unwrap();
    assert_eq!(s0.counts, s1.counts, "no served step: nothing selected");
    let obs1 = gpu.replay.replay_observation();
    assert_eq!(
        (obs0.count, obs0.last_position),
        (obs1.count, obs1.last_position),
        "the prefill tail issued a retained PM4 replay"
    );
    reset(&mut b, &mut gpu);
    forward_prefill_gpu(&mut b, &mut gpu, &toks[..60], 0, PrefillLogits::None).unwrap();
    let eager = forward_decode_gpu(&mut b, &mut gpu, toks[60], 60).unwrap();
    assert_eq!(sha(f32_bytes(&tail)), sha(f32_bytes(&eager)));
    reset(&mut b, &mut gpu);
    forward_prefill_gpu(&mut b, &mut gpu, &toks[..61], 0, PrefillLogits::None).unwrap();
    for pos in 61..66 {
        step(
            &mut b,
            &mut gpu,
            &mut rig,
            toks[pos],
            pos,
            false,
            Expect::Auto,
        );
    }
    assert!(release_decode_graph(&mut b, &mut gpu));
}

/// Freeing the load (`ArchModel::free_gpu`) proves the queue idle and drops the
/// prepared tape before the weights go; a fresh load starts a fresh executor
/// (warm, record, replay) and is exact.
#[test]
#[ignore = "needs the typed-XTS artifact + gfx1201 or gfx1100 + HIPFIRE_REPLAY_BACKEND=redline"]
fn pm4_reload_releases_the_tape_and_starts_fresh() {
    let mut gpu = init_gpu_pm4();
    let mut b = load(&mut gpu, 400);
    let toks = tokens(420);
    prewarm(&mut b, &mut gpu, &toks, 400);
    let mut rig = Rig::new_pm4("serve-pm4-reload.jsonl");
    segment(
        &mut b,
        &mut gpu,
        &mut rig,
        &toks,
        (150, 155, Expect::Captured),
    );
    if owned_on() {
        assert!(
            owned_ctr(&b).owned >= 5,
            "the owned program ran the segment"
        );
    } else {
        assert!(gpu.replay.prepared_pm4_plan_ready(), "a PM4 tape is held");
    }
    Box::new(b).free_gpu(&mut gpu);
    assert!(
        !gpu.replay.prepared_pm4_plan_ready(),
        "free_gpu released the tape before the weights"
    );
    // Unload drains the pool once (as the product unload does): a 24 GiB card
    // cannot hold the first load's parked blocks plus a second full upload.
    gpu.drain_pool();
    let mut b2 = load(&mut gpu, 400);
    assert!(serve_stats(&b2).is_none(), "no inherited serving state");
    prewarm(&mut b2, &mut gpu, &toks, 400);
    let mut rig2 = Rig::new_pm4("serve-pm4-reload2.jsonl");
    segment(
        &mut b2,
        &mut gpu,
        &mut rig2,
        &toks,
        (150, 155, Expect::Captured),
    );
    assert!(release_decode_graph(&mut b2, &mut gpu));
    Box::new(b2).free_gpu(&mut gpu);
}

/// Freeing the load drops its owned program and warm set; a fresh load starts a fresh serving state: its
/// first token is a frozen warm token again, its counters start at zero, and every step is bitwise eager.
#[cfg(feature = "lab")]
#[test]
#[ignore = "needs the typed-XTS artifact + exact gfx1151 (--features lab), HIPFIRE_REPLAY_BACKEND unset"]
fn halo_owned_reload_starts_fresh() {
    let mut gpu = init_gpu_halo();
    let mut b = load(&mut gpu, 400);
    let toks = tokens(420);
    prewarm(&mut b, &mut gpu, &toks, 400);
    let mut rig = Rig::new_halo("serve-halo-owned-reload.jsonl");
    segment(
        &mut b,
        &mut gpu,
        &mut rig,
        &toks,
        (150, 155, Expect::Captured),
    );
    let o = assert_owned_clean(&b, "halo reload first load");
    assert_eq!(
        (o.owned, o.prepares, halo_warm_steps(&b)),
        (5, 1, 1),
        "one warm token, then five owned steps of one prepared program"
    );
    Box::new(b).free_gpu(&mut gpu);
    // Unload drains the pool once (as the product unload does).
    gpu.drain_pool();
    let mut b2 = load(&mut gpu, 400);
    assert!(serve_stats(&b2).is_none(), "no inherited serving state");
    assert!(
        hipfire_arch_inkling2::decode_serve::owned_stats(&b2).is_none(),
        "no inherited owned state"
    );
    prewarm(&mut b2, &mut gpu, &toks, 400);
    let mut rig2 = Rig::new_halo("serve-halo-owned-reload2.jsonl");
    segment(
        &mut b2,
        &mut gpu,
        &mut rig2,
        &toks,
        (150, 155, Expect::Captured),
    );
    let o2 = assert_owned_clean(&b2, "halo reload fresh load");
    assert_eq!(
        (o2.owned, o2.prepares, halo_warm_steps(&b2)),
        (5, 1, 1),
        "the fresh load warms its bucket again and counts from zero"
    );
    assert!(release_decode_graph(&mut b2, &mut gpu));
    Box::new(b2).free_gpu(&mut gpu);
}

/// With the Halo opt-in ON, the kill switches (`HIPFIRE_GRAPH=0`, `HIPFIRE_AR_GRAPH=0`) still select the
/// incumbent eager decode: `Eager(Killed)`, the owned counters and the warm count unmoved; lifting them
/// re-admits the owned route.
#[cfg(feature = "lab")]
#[test]
#[ignore = "needs the typed-XTS artifact + exact gfx1151 (--features lab), HIPFIRE_REPLAY_BACKEND unset"]
fn halo_owned_ineligible_rows_and_kill_switch_stay_eager() {
    let mut gpu = init_gpu_halo();
    let mut b = load(&mut gpu, 400);
    let toks = tokens(420);
    prewarm(&mut b, &mut gpu, &toks, 400);
    reset(&mut b, &mut gpu);
    prefill(&mut b, &mut gpu, &toks[..140]);
    let mut pos = 140;
    let mut l = Vec::new();

    // The bucket's warm token, then one owned step.
    served(&mut b, &mut gpu, toks[pos], pos, true).unwrap();
    pos += 1;
    assert!(is_owned_warm(&last_route(&b)), "{:?}", last_route(&b));
    served(&mut b, &mut gpu, toks[pos], pos, true).unwrap();
    pos += 1;
    assert!(is_owned(&last_route(&b)), "{:?}", last_route(&b));
    let o0 = owned_ctr(&b);
    let w0 = halo_warm_steps(&b);
    assert_eq!((o0.owned, w0), (1, 1));

    // HIPFIRE_GRAPH=0 (flags.graph_forward = Some(false)).
    served(&mut b, &mut gpu, toks[pos], pos, false).unwrap();
    pos += 1;
    assert_eq!(last_route(&b), ServeRoute::Eager(EagerReason::Killed));
    // HIPFIRE_AR_GRAPH=0 (flags.graph_ar = false).
    set_graph_flags(&mut gpu, false, None);
    forward_plain_ar_gpu(&mut b, &mut gpu, toks[pos], pos, &mut l).unwrap();
    set_graph_flags(&mut gpu, true, None);
    pos += 1;
    assert_eq!(last_route(&b), ServeRoute::Eager(EagerReason::Killed));
    assert_eq!(owned_ctr(&b), o0, "a killed step moves no owned counter");
    assert_eq!(halo_warm_steps(&b), w0, "a killed step is not a warm token");

    // Lifted: the owned route takes the next token of the warmed bucket again.
    served(&mut b, &mut gpu, toks[pos], pos, true).unwrap();
    assert!(is_owned(&last_route(&b)), "{:?}", last_route(&b));
    let o1 = owned_ctr(&b);
    assert_eq!(o1.owned, o0.owned + 1, "re-admitted: one owned step");
    assert_eq!(halo_warm_steps(&b), w0);
    assert_owned_clean(&b, "halo kill switch");
    assert!(release_decode_graph(&mut b, &mut gpu));
}

/// The admitted row per exact target: gfx1100 / gfx1151 run the split-producer
/// recipe (the gfx12 fusion flag is off there and does not gate the graph),
/// and the retained PM4 default is qualified for gfx1201 and gfx1100 (not gfx1151).
#[test]
#[ignore = "needs the typed-XTS artifact on a gfx1201 / gfx1100 / gfx1151 card"]
fn admitted_row_and_pm4_default_per_exact_target() {
    let mut gpu = init_gpu_any();
    let b = load(&mut gpu, 400);
    admit_row(&b, &gpu).expect("the artifact must be in the admitted row");
    let gfx1201 = gpu.arch == "gfx1201";
    assert_eq!(
        gpu.flags.gfx12_producer_quant_fused_enabled(),
        gfx1201,
        "the producer-quant fusion flag is exact-gfx1201"
    );
    assert_eq!(
        hipfire_arch_inkling2::retained_default_qualified(&b, &gpu),
        gfx1201 || gpu.arch == "gfx1100",
        "the PM4 default is qualified for gfx1201 and gfx1100 only"
    );
    let facts = hipfire_arch_inkling2::retained_facts(&b, &gpu);
    let pm4_card = gfx1201 || gpu.arch == "gfx1100";
    assert_eq!(
        (facts.plain_ar, facts.tapped_dspark),
        (pm4_card, pm4_card),
        "plain and tapped PM4 identities are qualified for gfx1201 and gfx1100 only"
    );
    use hipfire_runtime::config::AttachedDraft;
    for (draft, want) in [
        (AttachedDraft::None, pm4_card),
        // The paired DSpark drafter keeps the default on the cards whose
        // tapped identity is qualified; no other drafter kind does.
        (AttachedDraft::Other, pm4_card),
        (AttachedDraft::Dflash, false),
        (AttachedDraft::NativeMtp, false),
    ] {
        assert_eq!(
            hipfire_runtime::config::inkling2_redline_default(&gpu.arch, 1, 1, 1, draft, facts),
            want,
            "the daemon's Inkling-2 PM4 default for drafter {draft:?}"
        );
    }
    // An unqualified tapped identity withholds the default only with a drafter.
    let mut no_tapped = facts;
    no_tapped.tapped_dspark = false;
    assert_eq!(
        hipfire_runtime::config::inkling2_redline_default(
            &gpu.arch,
            1,
            1,
            1,
            AttachedDraft::None,
            no_tapped
        ),
        pm4_card
    );
    assert!(!hipfire_runtime::config::inkling2_redline_default(
        &gpu.arch,
        1,
        1,
        1,
        AttachedDraft::Other,
        no_tapped
    ));
    assert!(
        !gpu.replay.is_enabled(),
        "an unpinned load must not carry an active retained controller"
    );
    assert!(!pm4_dev_opt_in(&gpu));
    // The unpinned non-PM4 default per exact target: gfx1201 / gfx1100
    // PM4-qualified (above), gfx1151 eager with the named reason unless the
    // process requested a replay backend explicitly.
    let explicit = std::env::var("HIPFIRE_REPLAY_BACKEND")
        .map(|v| v != "auto")
        .unwrap_or(false);
    match hipfire_arch_inkling2::gfx1151_unpinned_eager(&gpu) {
        Some(r) => {
            assert!(
                gpu.arch == "gfx1151" && !explicit,
                "{} explicit {explicit}",
                gpu.arch
            );
            assert!(
                r.to_string().contains("gfx1151: HIP graph not the default"),
                "{r}"
            );
        }
        None => assert!(
            gpu.arch != "gfx1151" || explicit,
            "gfx1151 unpinned must be eager"
        ),
    }
    // The fused-producer requirement is gfx1201's: with the flag off a
    // gfx1201 load is refused by name, gfx11 is not.
    let mut f = (*gpu.flags).clone();
    f.gfx12_producer_quant_fused = false;
    gpu.flags = std::sync::Arc::new(f);
    match admit_row(&b, &gpu) {
        Ok(()) => assert!(
            !gfx1201,
            "gfx1201 must still require the fused producer recipe"
        ),
        Err(why) => {
            assert!(
                gfx1201,
                "gfx11 must not require the gfx12 fusion flag: {why}"
            );
            assert!(why.contains("fused producer"), "{why}");
        }
    }
    Box::new(b).free_gpu(&mut gpu);
}

/// An explicit PM4 request (`HIPFIRE_REPLAY_BACKEND=redline`, any transport)
/// on gfx1151 is refused by name (PM4 is qualified for Inkling-2 on gfx1201 and
/// gfx1100 only) and the served decode runs the HIP graph: never reported as
/// PM4, no PM4 counter moves, the graph is exactly the eager decode, and the
/// foreign controller does not defeat it.
#[test]
#[ignore = "needs the typed-XTS artifact on gfx1151 with HIPFIRE_REPLAY_BACKEND=redline"]
fn explicit_pm4_request_on_gfx1151_is_refused_by_name_and_runs_the_graph() {
    let mut gpu = init_gpu_any();
    assert!(
        gpu.arch == "gfx1151",
        "gfx1151-only test: gfx1100 / gfx1201 run the explicit PM4 route (device {})",
        gpu.arch
    );
    assert_eq!(
        gpu.replay.request(),
        rdna_compute::replay::ReplayBackendRequest::Auto,
        "run with HIPFIRE_REPLAY_BACKEND=redline"
    );
    assert!(gpu.replay.is_enabled(), "the explicit controller is armed");
    assert!(!pm4_dev_opt_in(&gpu), "gfx1151 is never a PM4 opt-in");
    let mut b = load(&mut gpu, 400);
    admit_row(&b, &gpu).expect("the artifact must be in the admitted row");
    assert!(!hipfire_arch_inkling2::retained_default_qualified(&b, &gpu));
    let toks = tokens(420);
    prewarm(&mut b, &mut gpu, &toks, 400);
    reset(&mut b, &mut gpu);
    prefill(&mut b, &mut gpu, &toks[..140]);
    let g0 = launch_counters::graph_launch::count();
    let mut pos = 140;
    // Step 1: refused by name, the graph arms (eager token + capture).
    let want = {
        let pre = save_pre(&b, &gpu, pos);
        let l = forward_decode_gpu(&mut b, &mut gpu, toks[pos], pos).unwrap();
        restore(&mut b, &gpu, &pre);
        l
    };
    let l = served(&mut b, &mut gpu, toks[pos], pos, true).unwrap();
    assert_eq!(
        last_route(&b),
        ServeRoute::Graph(StepRoute::EagerCaptured),
        "the refused PM4 request must leave the HIP graph, not eager or PM4"
    );
    assert_eq!(sha(f32_bytes(&want)), sha(f32_bytes(&l)));
    assert!(
        !gpu.replay.is_enabled(),
        "the refused controller is poisoned"
    );
    pos += 1;
    // Step 2: the captured graph replays, bitwise the eager arm.
    let want = {
        let pre = save_pre(&b, &gpu, pos);
        let l = served(&mut b, &mut gpu, toks[pos], pos, false).unwrap();
        restore(&mut b, &gpu, &pre);
        l
    };
    let l = served(&mut b, &mut gpu, toks[pos], pos, true).unwrap();
    assert_eq!(last_route(&b), ServeRoute::Graph(StepRoute::Replay));
    assert_eq!(sha(f32_bytes(&want)), sha(f32_bytes(&l)));
    assert_eq!(launch_counters::graph_launch::count(), g0 + 1);
    let s = serve_stats(&b).unwrap();
    assert_eq!(
        (
            s.counts.pm4_replays,
            s.counts.pm4_warm_steps,
            s.counts.pm4_record_steps,
            s.counts.pm4_failed_steps
        ),
        (0, 0, 0, 0),
        "no PM4 step may be reported on gfx11"
    );
    assert_eq!((s.pm4.nodes, s.pm4.recordings), (0, 0));
    assert!(release_decode_graph(&mut b, &mut gpu));
    Box::new(b).free_gpu(&mut gpu);
}

/// Whether a route is the lab owned program's.
fn is_owned(r: &ServeRoute) -> bool {
    matches!(r, ServeRoute::Owned)
}

/// The explicit DSpark route's one-row rows through the serving entry
/// (`forward_plain_ar_gpu_taps`): ten tapped steps, ten plain AR steps, ten
/// tapped, ... on one load. Each is compared bit for bit (logits, whole
/// post-state, and for tapped steps the DSpark taps) against the stock decode
/// of its identity (`forward_decode_gpu_taps` / `forward_decode_gpu`) from the
/// identical pre-state. Where PM4 is the load's route (gfx1201 / gfx1100 under
/// `HIPFIRE_REPLAY_BACKEND=redline`) the tapped rows replay their own tape next
/// to plain AR's; elsewhere (gfx1151, the HIP-graph backend) they run eager,
/// never a PM4 route. Plain AR keeps its route and its launch census.
#[test]
#[ignore = "needs the typed-XTS artifact on a gfx1201 / gfx1100 / gfx1151 card"]
fn served_tapped_rows_vs_stock_and_plain_ar_unchanged() {
    use hipfire_arch_inkling2::dspark_body::TAP_ROW;
    use hipfire_arch_inkling2::{forward_decode_gpu_taps, forward_plain_ar_gpu_taps};
    let mut gpu = init_gpu_any();
    let pm4 = pm4_dev_opt_in(&gpu);
    let max_seq = 600;
    let mut b = load(&mut gpu, max_seq);
    admit_row(&b, &gpu).expect("the artifact must be in the admitted row");
    let toks = tokens(max_seq + 16);
    prewarm(&mut b, &mut gpu, &toks, max_seq);
    reset(&mut b, &mut gpu);
    prefill(&mut b, &mut gpu, &toks[..130]);
    let dst = gpu
        .alloc_tensor(&[TAP_ROW], rdna_compute::DType::F32)
        .unwrap();
    let mut tapped_steps = 0u64;
    for (pos, &tok) in toks.iter().enumerate().take(190).skip(130) {
        let tapped = ((pos - 130) / 10) % 2 == 0;
        let pre = save_pre(&b, &gpu, pos);
        gpu.fill_f32(&dst, f32::from_bits(0x7fc1_0001)).unwrap();
        let l0 = if tapped {
            forward_decode_gpu_taps(&mut b, &mut gpu, tok, pos, &dst).unwrap()
        } else {
            forward_decode_gpu(&mut b, &mut gpu, tok, pos).unwrap()
        };
        let p0 = post_state(&b, &gpu, pos, l0);
        let t0 = gpu.download_raw_bytes(&dst).unwrap();
        restore(&mut b, &gpu, &pre);
        gpu.fill_f32(&dst, f32::from_bits(0x7fc1_0002)).unwrap();
        let mut l1 = Vec::new();
        let fx0 = memory_effects::snapshot();
        if tapped {
            forward_plain_ar_gpu_taps(&mut b, &mut gpu, tok, pos, &mut l1, &dst).unwrap();
            tapped_steps += 1;
        } else {
            forward_plain_ar_gpu(&mut b, &mut gpu, tok, pos, &mut l1).unwrap();
        }
        let fx = memory_effects::snapshot().since(fx0);
        let route = last_route(&b);
        let p1 = post_state(&b, &gpu, pos, l1);
        if let Some(d) = compare_post(&p0, &p1) {
            panic!(
                "MISMATCH pos {pos} ({}): served vs stock: {d}",
                route_name(&route)
            );
        }
        if tapped {
            assert_eq!(
                gpu.download_raw_bytes(&dst).unwrap(),
                t0,
                "pos {pos} ({}): served taps differ from the stock tapped decode",
                route_name(&route)
            );
            match (&route, pm4) {
                (ServeRoute::Pm4(_), true) | (ServeRoute::Eager(_), false) => {}
                other => panic!("pos {pos}: tapped step took {other:?} (pm4 load {pm4})"),
            }
            if matches!(route, ServeRoute::Pm4(Pm4Route::Replay)) {
                assert_eq!(
                    fx.launches, 0,
                    "pos {pos}: a tapped replay issues no HIP launch"
                );
                assert_eq!(
                    (fx.htod, fx.dtoh, fx.dtod, fx.memset),
                    (1, 1, 1, 0),
                    "pos {pos}: tapped replay effects {fx:?}"
                );
            }
        } else if pm4 {
            assert!(
                matches!(route, ServeRoute::Pm4(_)) || (owned_on() && is_owned(&route)),
                "pos {pos}: plain AR left the PM4 route: {route:?}"
            );
            if matches!(route, ServeRoute::Pm4(Pm4Route::Replay)) {
                assert_eq!(
                    fx.launches, 0,
                    "pos {pos}: a plain replay issues no HIP launch"
                );
                assert_eq!(
                    (fx.htod, fx.dtoh, fx.dtod, fx.memset),
                    (1, 1, 0, 0),
                    "pos {pos}: plain replay effects {fx:?} (no tap work added)"
                );
            }
        }
        eprintln!(
            "  pos {pos:4} {} {:13} bitwise-equal to the stock decode{}",
            if tapped { "tapped" } else { "plain " },
            route_name(&route),
            if tapped { " (taps included)" } else { "" }
        );
    }
    let s = serve_stats(&b).unwrap();
    assert_eq!(s.counts.tapped_steps, tapped_steps);
    if pm4 {
        assert!(s.counts.pm4_replays > 0 && s.pm4.tapped_replays > 0);
        if owned_on() {
            // Plain rows ran owned (nothing recorded for them); the tapped identity stayed on R's tape.
            assert!(s.pm4.tapped_recordings >= 2 && s.pm4.recordings == s.pm4.tapped_recordings);
            let o = assert_owned_clean(&b, "tapped-and-plain rows");
            assert!(o.owned > 0, "plain rows ran owned");
        } else {
            assert!(s.pm4.tapped_recordings >= 2 && s.pm4.recordings > s.pm4.tapped_recordings);
        }
        assert!(s.pm4_sticky.is_none() && !s.pm4_quarantined);
        assert_eq!(s.counts.graph_replays + s.counts.graph_arm_steps, 0);
    } else {
        assert_eq!(
            s.counts.pm4_replays + s.counts.pm4_warm_steps + s.counts.pm4_record_steps,
            0
        );
    }
    let _ = gpu.free_tensor(dst);
    assert!(release_decode_graph(&mut b, &mut gpu));
    Box::new(b).free_gpu(&mut gpu);
}

/// L3 / verdict change 4, through the product serving wrapper (the path where
/// `pick` used to leave a failed PM4 route for the HIP graph or the eager
/// decode on the same prefix): a host fault planted after the stage of a
/// retained PM4 replay (the `lab` seam
/// `decode_serve::lab_plant_pm4_fault_after_stage`, absent from the product
/// build). F16, caps 400, one job:
/// (4) the control, seam off: warm, record, replays to `F`, health `Usable`;
/// (1) the planted run: the step at `F` errors, health `NeedsReset`, no commit;
/// (2) a second `forward_plain_ar_gpu` at `F`: the typed health error, zero
///     launches / copies, no graph launch, every route counter unmoved (no graph
///     arm, no eager step, the PM4 route not left);
/// (3) `reset_session_state` + re-prefill: `Usable`, the logits at `F` are
///     bitwise the control's.
#[cfg(feature = "lab")]
#[test]
#[ignore = "needs the typed-XTS artifact + gfx1201 or gfx1100 + HIPFIRE_REPLAY_BACKEND=redline, --features lab"]
fn pm4_planted_replay_failure_refuses_the_retry_on_the_serve_path() {
    use hipfire_arch_inkling2::decode_serve::lab_plant_pm4_fault_after_stage;
    use hipfire_arch_inkling2::gpu::DecodeHealth;
    let mut gpu = init_gpu_pm4();
    let mut b = load(&mut gpu, 400);
    let toks = tokens(420);
    prewarm(&mut b, &mut gpu, &toks, 400);
    // This test is about R's own failure handling: with the owned opt-in on, the lab schedule asks R for these
    // tokens (the per-call bypass of the taxonomy). The owned route's failure handling is `m4b_serve_hw`'s.
    #[cfg(feature = "lab")]
    if owned_on() {
        hipfire_arch_inkling2::decode_serve::set_lab_route_to_r(&mut b, true).unwrap();
    }
    let (p0, f) = (140usize, 146usize);

    // (4) control, seam off.
    reset(&mut b, &mut gpu);
    prefill(&mut b, &mut gpu, &toks[..p0]);
    let mut clean = Vec::new();
    for q in p0..=f {
        clean = served(&mut b, &mut gpu, toks[q], q, true)
            .unwrap_or_else(|e| panic!("control step {q}: {e}"));
    }
    assert_eq!(last_route(&b), ServeRoute::Pm4(Pm4Route::Replay));
    assert_eq!(b.decode_health(), DecodeHealth::Usable);
    let st = serve_stats(&b).unwrap();
    assert!(st.pm4_sticky.is_none() && !st.pm4_quarantined);
    let clean_sha = sha(f32_bytes(&clean));
    eprintln!(
        "  control: {} pm4 replays, logits@{f} {clean_sha}",
        st.counts.pm4_replays
    );

    // (1) planted run over the retained tape.
    reset(&mut b, &mut gpu);
    prefill(&mut b, &mut gpu, &toks[..p0]);
    for q in p0..f {
        served(&mut b, &mut gpu, toks[q], q, true)
            .unwrap_or_else(|e| panic!("pre-fault step {q}: {e}"));
    }
    assert_eq!(last_route(&b), ServeRoute::Pm4(Pm4Route::Replay));
    lab_plant_pm4_fault_after_stage(&mut b, f);
    let e = served(&mut b, &mut gpu, toks[f], f, true).expect_err("the planted fault");
    eprintln!("  planted: {e}");
    assert!(e.contains("planted host fault after stage"), "{e}");
    assert_eq!(b.decode_health(), DecodeHealth::NeedsReset);
    assert_eq!(
        b.gpu_state.as_ref().unwrap().seq_pos,
        f,
        "nothing committed"
    );

    // (2) the second step at F.
    let s0 = serve_stats(&b).unwrap();
    let r0 = last_route(&b);
    let fx0 = memory_effects::snapshot();
    let g0 = launch_counters::graph_launch::count();
    let e2 =
        served(&mut b, &mut gpu, toks[f], f, true).expect_err("a second step at the same position");
    let fx = memory_effects::snapshot().since(fx0);
    eprintln!("  second step: {e2}");
    assert!(e2.contains("needs a session reset"), "{e2}");
    assert_eq!(
        (fx.launches, fx.htod, fx.dtod, fx.dtoh, fx.memset),
        (0, 0, 0, 0, 0),
        "the refused step touched the device: {fx:?}"
    );
    assert_eq!(
        launch_counters::graph_launch::count(),
        g0,
        "no graph launch"
    );
    let s1 = serve_stats(&b).unwrap();
    assert_eq!(
        s1.counts, s0.counts,
        "no route counter moved: no graph arm, no eager step"
    );
    assert_eq!(last_route(&b), r0, "no new route");
    assert_eq!(s1.counts.eager, s0.counts.eager);
    assert_eq!(
        s1.counts.graph_arm_steps, 0,
        "the PM4 route was not left for the graph"
    );
    assert_eq!(b.gpu_state.as_ref().unwrap().seq_pos, f);
    assert_eq!(b.decode_health(), DecodeHealth::NeedsReset);

    // (3) reset + re-prefill.
    reset(&mut b, &mut gpu);
    assert_eq!(b.decode_health(), DecodeHealth::Usable);
    prefill(&mut b, &mut gpu, &toks[..p0]);
    let mut l = Vec::new();
    for q in p0..=f {
        l = served(&mut b, &mut gpu, toks[q], q, true)
            .unwrap_or_else(|e| panic!("post-reset step {q}: {e}"));
    }
    assert_eq!(
        sha(f32_bytes(&l)),
        clean_sha,
        "logits at {f} after reset == the clean run"
    );
    assert!(
        l.iter()
            .zip(&clean)
            .all(|(x, y)| x.to_bits() == y.to_bits()),
        "bitwise"
    );
    assert_eq!(b.decode_health(), DecodeHealth::Usable);
    assert!(release_decode_graph(&mut b, &mut gpu));
    eprintln!("decode_serve_hw pm4_planted_replay_failure: control ok, fault -> NeedsReset, retry refused with zero effects and no route, reset -> logits bitwise the clean run");
}
