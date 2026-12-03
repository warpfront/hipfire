// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Slice 1A oracle: the frozen verify-window body (`gpu_prefill::enqueue_window_body`,
//! `WINDOW-TAPE-DESIGN.md` §2, §9) against the eager window, on the typed-XTS artifact, on the
//! exact gfx1201 (the frozen body is admitted nowhere else).
//!
//! Three kinds of evidence:
//!
//! * **Identity.** `frozen_equals_eager_bitwise`: from one snapshot, the eager window and the
//!   frozen window (latent scratch poisoned with *different* patterns) produce bit-identical
//!   rows (every F32 logit bit, the four taps, the greedy picks), identical bytes of every K/V
//!   plane and conv history after the rows (the dirty rejected slots included), the identical
//!   `Raw8` journal bank, and the identical reachable state after every `keep`. The whole
//!   `verify_window_hw` oracle (fresh C1 at every keep, the next 1/2/8 C1 rows, double shrink,
//!   abort, the B5 planted mechanism faults, the entry positions 57-63, 121-128 and the 4096
//!   straddle) runs unchanged on the frozen body with `INKLING2_WINDOW_FROZEN=pm`, and asserts
//!   per window which route ran (`frozen_expect_route`).
//! * **Route.** `frozen_route_matrix`: `N < 8`, sites other than `all`, the `Snapshots`
//!   journal, an arena built with other than 8 rows (B4) and no head each take the eager route
//!   with a typed decline; an 8-row `Raw8` window of sites `all` takes the frozen body.
//! * **Census.** `frozen_body_census`: two frozen windows at distinct `P` with different tokens
//!   in the same end bucket record identical per-node inventories (symbol, owning object, grid,
//!   block, LDS, kernarg bytes: zero position-dependent kernargs) and issue no transfer,
//!   memset or allocation inside the body bracket. `eager_window_position_dependence` prints
//!   what the eager window bakes in (the inventory of what blocks recording).
//!
//! ```sh
//! INKLING2_MQ4=.../inkling2-mini-xts-c.hfq INKLING2_KV=f16|q8 INKLING2_WINDOW_SITES=all \
//!   HIPFIRE_GRAPH=0 HIPFIRE_REPLAY_BACKEND=redline HIPFIRE_REPLAY_TRANSPORT=pm4 \
//!   cargo test --release -p hipfire-arch-inkling2 --test window_frozen_hw -- \
//!   --ignored --nocapture --test-threads=1 --exact <name>
//! ```

#[path = "verify_window_hw.rs"]
#[allow(dead_code)]
mod vw;

use hip_bridge::memory_effects;
use hipfire_arch_inkling2::arch_model::Inkling2Bundle;
use hipfire_arch_inkling2::gpu_prefill::{
    enqueue_window_body, plan_window8, stage_window8, window_picks_postlude, WindowDense,
    WindowRefusal, WindowSites,
};
use hipfire_arch_inkling2::spec_target::verify_window::{
    HeadOut, PrefixEncoding, PrefixPolicy, VerifyWindow, WindowRoute,
};
use rdna_compute::Gpu;
use vw::oracle::{prefill, reset, tokens};
use vw::{
    bits_diff, diff, digest, load, planes, poison_scratch, poison_window_latent, restore, snap,
    taps_buf, Digest, Snap, MAX_SEQ, ROWS,
};

fn all() -> WindowSites {
    WindowSites::parse("all").unwrap()
}

/// The dense tile under test: `INKLING2_WINDOW_FROZEN=pm|hipcc`; the recorded gfx1201 recipe
/// is the hipcc tile, so that is the default (`pm` is the parity cross-check).
fn dense() -> WindowDense {
    vw::frozen_mode().unwrap_or(WindowDense::Hipcc)
}

/// An 8-row `all`-sites window with the frozen route armed ([`dense`]).
fn frozen_win(b: &Inkling2Bundle, gpu: &mut Gpu) -> VerifyWindow {
    let mut w = VerifyWindow::new(b, gpu, ROWS).expect("window");
    w.set_sites(Some(all()));
    w.enable_frozen(b, gpu, dense()).expect("enable frozen");
    w
}

fn positions(var: &str, default: &str) -> Vec<usize> {
    std::env::var(var)
        .unwrap_or_else(|_| default.to_string())
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().parse().expect(var))
        .collect()
}

// ---------------------------------------------------------------------------
// Identity: frozen vs eager, bit for bit
// ---------------------------------------------------------------------------

/// Everything one window leaves behind, before and after its verdict.
struct Probe {
    logits: Vec<Vec<f32>>,
    taps: Vec<f32>,
    picks: Vec<u32>,
    /// `[visit][plane]` full plane bytes after the rows, rejected slots included.
    planes: Vec<Vec<Vec<u8>>>,
    conv: Vec<Vec<u8>>,
    /// The whole journal bank (entry slot 0, the Raw8 rows, undo-adjacent bytes).
    bank: Vec<u8>,
    after: Digest,
}

#[allow(clippy::too_many_arguments)]
fn probe(
    b: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    win: &mut VerifyWindow,
    s: &Snap,
    p: usize,
    ids: &[u32],
    frozen: bool,
    keep: usize,
    taps_on: bool,
) -> Result<Probe, String> {
    restore(b, gpu, s);
    win.set_frozen_route(frozen);
    // Different latent patterns per route: a read of an unwritten word cannot agree.
    let salt = if frozen { 7 } else { 3 } + keep as u32;
    win.poison(gpu, 0xA5 ^ salt as u8)?;
    poison_scratch(b, gpu, salt);
    poison_window_latent(win, gpu, salt);
    let t = win.prepare(b, gpu, p, ids)?;
    let taps = taps_buf(gpu, ROWS);
    let rows = win.enqueue(
        b,
        gpu,
        &t,
        HeadOut::AllLogits,
        if taps_on { Some(&taps) } else { None },
    )?;
    let route = win.last_route().ok_or("no route")?.clone();
    let want = if frozen {
        WindowRoute::Frozen
    } else {
        WindowRoute::Eager
    };
    if route.route != want {
        return Err(format!("took {route:?}, wanted {want:?}"));
    }
    let gs = b.gpu_state.as_ref().unwrap();
    let conv: Vec<Vec<u8>> = gs
        .conv
        .iter()
        .map(|c| gpu.download_raw_bytes(c).expect("conv"))
        .collect();
    let planes_bytes: Vec<Vec<Vec<u8>>> = (0..gs.conv.len())
        .map(|v| {
            planes(b, v)
                .into_iter()
                .map(|pl| gpu.download_raw_bytes(pl).expect("plane"))
                .collect()
        })
        .collect();
    // The journal bank up to the end of the Raw8 payload: slot 0 (the entry history) and the
    // raw producer rows. The slots past it are never written by either route (the poison
    // pattern differs per route on purpose).
    let bank = {
        let all = gpu.download_raw_bytes(win.journal_bank()).expect("bank");
        let conv_bytes = gs.conv[0].buf.size();
        let end = gs.conv.len() * conv_bytes + gs.conv.len() * 8 * (conv_bytes / 12) * 4;
        all[..end].to_vec()
    };
    let taps_host = if taps_on {
        gpu.download_f32(&taps).expect("taps")
    } else {
        Vec::new()
    };
    gpu.free_tensor(taps).ok();
    win.publish_prefix(b, gpu, &t, keep)?;
    let after = digest(b, gpu);
    win.finalize(b)?;
    Ok(Probe {
        logits: rows.logits,
        taps: taps_host,
        picks: rows.picks,
        planes: planes_bytes,
        conv,
        bank,
        after,
    })
}

fn probe_diff(eager: &Probe, frozen: &Probe) -> Option<String> {
    for (i, (a, b)) in eager.logits.iter().zip(&frozen.logits).enumerate() {
        if let Some(d) = bits_diff(a, b) {
            return Some(format!("row {i} logits: {d}"));
        }
    }
    if eager.logits.len() != frozen.logits.len() {
        return Some("row count".into());
    }
    if let Some(d) = bits_diff(&eager.taps, &frozen.taps) {
        return Some(format!("taps: {d}"));
    }
    if eager.picks != frozen.picks {
        return Some(format!("picks {:?} vs {:?}", eager.picks, frozen.picks));
    }
    for (v, (a, b)) in eager.conv.iter().zip(&frozen.conv).enumerate() {
        if let Some(o) = a.iter().zip(b).position(|(x, y)| x != y) {
            return Some(format!("visit {v} conv history byte {o} after the rows"));
        }
    }
    for (v, (a, b)) in eager.planes.iter().zip(&frozen.planes).enumerate() {
        for (pl, (x, y)) in a.iter().zip(b).enumerate() {
            if let Some(o) = x.iter().zip(y).position(|(p, q)| p != q) {
                return Some(format!("visit {v} plane {pl} byte {o} after the rows"));
            }
        }
    }
    if let Some(o) = eager
        .bank
        .iter()
        .zip(&frozen.bank)
        .position(|(x, y)| x != y)
    {
        return Some(format!("journal bank byte {o}"));
    }
    diff(&eager.after, &frozen.after).map(|d| format!("state after publish: {d}"))
}

#[test]
#[ignore = "needs the typed-XTS Inkling-2 artifact + exact gfx1201"]
fn frozen_equals_eager_bitwise() {
    let mut gpu = Gpu::init().expect("gpu");
    assert!(
        gpu.arch_caps.is_gfx1201(),
        "the frozen body is gfx1201 only"
    );
    let mut b = load(&mut gpu, MAX_SEQ);
    let ps = positions(
        "INKLING2_FROZEN_P",
        "0,3,57,60,63,64,121,124,128,129,184,185,1017,1021,1023,1024,1025,2041,2046,2048,2104",
    );
    let keeps = positions("INKLING2_FROZEN_KEEPS", "0,1,2,3,5,7,8");
    let toks = tokens(MAX_SEQ + 64);
    let mut win = frozen_win(&b, &mut gpu);
    println!(
        "arch {} window arena {} KiB (frozen arena {} KiB)",
        gpu.arch,
        win.bytes() / 1024,
        win.frozen_arena().map_or(0, |a| a.bytes() / 1024)
    );
    let mut fails = Vec::new();
    let mut count = 0;
    for &p in &ps {
        reset(&mut b, &mut gpu);
        prefill(&mut b, &mut gpu, &toks[..p]);
        let s = snap(&b, &gpu);
        let ids: Vec<u32> = toks[p..p + ROWS].to_vec();
        for &keep in &keeps {
            for taps_on in [true, false] {
                let e = probe(
                    &mut b, &mut gpu, &mut win, &s, p, &ids, false, keep, taps_on,
                );
                let f = probe(&mut b, &mut gpu, &mut win, &s, p, &ids, true, keep, taps_on);
                count += 1;
                match (e, f) {
                    (Ok(e), Ok(f)) => {
                        if let Some(d) = probe_diff(&e, &f) {
                            fails.push(format!("P={p} keep={keep} taps={taps_on}: {d}"));
                        }
                    }
                    (e, f) => fails.push(format!(
                        "P={p} keep={keep} taps={taps_on}: eager {:?} frozen {:?}",
                        e.err(),
                        f.err()
                    )),
                }
            }
        }
        println!(
            "P={p}: {count} windows compared so far, {} failures",
            fails.len()
        );
    }
    let (hw, cap) = win.frozen_arena().map_or((0, 0), |a| a.vis_high_water());
    println!("visit slab high water {hw} of {cap} bytes");
    win.free(&mut gpu);
    assert!(
        fails.is_empty(),
        "{} of {count} frozen-vs-eager windows differ (first 12): {:#?}",
        fails.len(),
        &fails[..fails.len().min(12)]
    );
    println!(
        "{count} frozen windows bit-identical to the eager window on {}",
        gpu.arch
    );
}

// ---------------------------------------------------------------------------
// Route matrix: N < 8, sites, journal, arena rows (B4), no head
// ---------------------------------------------------------------------------

fn expect_eager(win: &VerifyWindow, why: impl Fn(&WindowRefusal) -> bool, what: &str) {
    let r = win
        .last_route()
        .unwrap_or_else(|| panic!("{what}: no route"));
    assert_eq!(r.route, WindowRoute::Eager, "{what}: took {r:?}");
    let d = r
        .declined
        .as_ref()
        .unwrap_or_else(|| panic!("{what}: eager without a typed decline: {r:?}"));
    assert!(why(d), "{what}: declined with {d:?}");
    println!("route {what}: eager, declined: {d}");
}

#[test]
#[ignore = "needs the typed-XTS Inkling-2 artifact + exact gfx1201"]
fn frozen_route_matrix() {
    let mut gpu = Gpu::init().expect("gpu");
    assert!(
        gpu.arch_caps.is_gfx1201(),
        "the frozen body is gfx1201 only"
    );
    let mut b = load(&mut gpu, MAX_SEQ);
    let p = 130;
    let toks = tokens(MAX_SEQ + 64);
    reset(&mut b, &mut gpu);
    prefill(&mut b, &mut gpu, &toks[..p]);
    let s = snap(&b, &gpu);
    let run = |b: &mut Inkling2Bundle,
               gpu: &mut Gpu,
               win: &mut VerifyWindow,
               n: usize,
               head: HeadOut|
     -> Result<(), String> {
        restore(b, gpu, &s);
        let t = win.prepare(b, gpu, p, &toks[p..p + n])?;
        win.enqueue(b, gpu, &t, head, None)?;
        win.publish_prefix(b, gpu, &t, n)?;
        win.finalize(b)
    };
    let mut win = frozen_win(&b, &mut gpu);
    // N = 8, all, Raw8, a head: frozen.
    run(&mut b, &mut gpu, &mut win, 8, HeadOut::Picks).expect("8 rows");
    let r = win.last_route().unwrap().clone();
    assert_eq!(
        (r.route, &r.declined),
        (WindowRoute::Frozen, &None),
        "N=8 takes the frozen body"
    );
    // Every N < 8 takes the eager route.
    for n in 1..8 {
        run(&mut b, &mut gpu, &mut win, n, HeadOut::Picks).unwrap_or_else(|e| panic!("n {n}: {e}"));
        expect_eager(
            &win,
            |d| matches!(d, WindowRefusal::Rows { rows } if *rows == n),
            &format!("N={n}"),
        );
    }
    // Rows-only head variants of the same N = 8 window.
    for head in [HeadOut::AllLogits, HeadOut::RowsOnDemand] {
        run(&mut b, &mut gpu, &mut win, 8, head).expect("head variant");
        assert_eq!(
            win.last_route().unwrap().route,
            WindowRoute::Frozen,
            "{head:?}"
        );
    }
    // No head: the existing eager route.
    run(&mut b, &mut gpu, &mut win, 8, HeadOut::None).expect("no head");
    expect_eager(&win, |d| matches!(d, WindowRefusal::NoHead), "no head");
    // Sites other than `all`.
    for spec in ["dense,experts", "dense", "head", "rows"] {
        win.set_sites(Some(WindowSites::parse(spec).unwrap()));
        run(&mut b, &mut gpu, &mut win, 8, HeadOut::Picks).expect("sites variant");
        expect_eager(
            &win,
            |d| matches!(d, WindowRefusal::Sites { .. }),
            &format!("sites {spec}"),
        );
    }
    win.set_sites(Some(all()));
    // The Snapshots journal: the producers write arena temporaries, not the bank.
    win.set_prefix_policy(PrefixPolicy::Snapshots);
    run(&mut b, &mut gpu, &mut win, 8, HeadOut::Picks).expect("snapshots");
    assert_eq!(win.prefix_encoding(), None, "finalized");
    expect_eager(
        &win,
        |d| matches!(d, WindowRefusal::NotRaw8),
        "Snapshots journal",
    );
    win.set_prefix_policy(PrefixPolicy::Auto);
    // The legacy engine (no sites at all) never reaches the frozen body.
    win.set_sites(None);
    run(&mut b, &mut gpu, &mut win, 8, HeadOut::Picks).expect("legacy");
    expect_eager(
        &win,
        |d| matches!(d, WindowRefusal::Sites { .. }),
        "legacy sites",
    );
    win.set_sites(Some(all()));
    // Routed off by the caller (same arena, A/B): eager with the typed reason.
    win.set_frozen_route(false);
    run(&mut b, &mut gpu, &mut win, 8, HeadOut::Picks).expect("routed off");
    expect_eager(
        &win,
        |d| matches!(d, WindowRefusal::NotEnabled),
        "frozen route off",
    );
    win.set_frozen_route(true);
    run(&mut b, &mut gpu, &mut win, 8, HeadOut::Picks).expect("routed back on");
    assert_eq!(win.last_route().unwrap().route, WindowRoute::Frozen);
    // A lent arena cannot be used twice: the window declines.
    let lent = win.lend_frozen_arena().expect("lend");
    run(&mut b, &mut gpu, &mut win, 8, HeadOut::Picks).expect("lent");
    expect_eager(
        &win,
        |d| matches!(d, WindowRefusal::ArenaBusy),
        "arena lent out",
    );
    win.return_frozen_arena(lent);
    win.free(&mut gpu);

    // B4, both ways: an arena built with other than 8 rows refuses Raw8 and so the frozen body;
    // an 8-row arena admits both.
    let mut w7 = VerifyWindow::new(&b, &mut gpu, 7).expect("7-row window");
    w7.set_sites(Some(all()));
    assert!(w7.raw8_refusal().is_some(), "7 rows: Raw8 refused");
    let err = w7
        .enable_frozen(&b, &mut gpu, WindowDense::PmTile)
        .expect_err("a 7-row arena cannot enable the frozen body");
    println!("B4: 7-row arena: {err}");
    assert!(matches!(
        err,
        WindowRefusal::Rows { rows: 7 } | WindowRefusal::Raw8Refused(_)
    ));
    assert!(!w7.frozen_route());
    run(&mut b, &mut gpu, &mut w7, 7, HeadOut::Picks).expect("7-row eager window");
    assert_eq!(w7.last_route().unwrap().route, WindowRoute::Eager);
    w7.free(&mut gpu);
    let w8 = VerifyWindow::new(&b, &mut gpu, 8).expect("8-row window");
    assert!(w8.raw8_refusal().is_none(), "8 rows: Raw8 admitted");
    w8.free(&mut gpu);
    println!("frozen route matrix PASS on {}", gpu.arch);
}

// ---------------------------------------------------------------------------
// Census: the recorded body, per node
// ---------------------------------------------------------------------------

/// One recorded node: symbol, owning code object, grid, block, LDS, kernarg bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Node {
    kernel: String,
    object: Option<String>,
    /// The owning code object is an embedded native (PeaceMaker) image.
    native: bool,
    grid: [u32; 3],
    block: [u32; 3],
    lds: u32,
    kernarg: Vec<u8>,
}

struct Census {
    nodes: Vec<Node>,
    effects: memory_effects::MemoryEffects,
    allocs: usize,
    epoch_start: u64,
    epoch_moved: bool,
    summary_launches: usize,
    retained: usize,
    bucket: (u32, u32),
    picks: Vec<u32>,
}

fn nodes_of(gpu: &Gpu) -> Vec<Node> {
    gpu.replay
        .recorded_launches()
        .iter()
        .map(|l| Node {
            kernel: l.kernel.clone(),
            object: l.artifact.as_ref().map(|a| format!("{}", a.id())),
            native: l.artifact.as_ref().is_some_and(|a| {
                matches!(
                    a.origin(),
                    rdna_compute::code_object::CodeObjectOrigin::NativeEmbedded(_)
                )
            }),
            grid: l.grid,
            block: l.block,
            lds: l.shared_mem,
            kernarg: l.kernarg.clone(),
        })
        .collect()
}

fn quiesce(gpu: &Gpu) {
    match gpu.active_stream.as_ref() {
        Some(s) => gpu.hip.stream_synchronize(s).expect("stream sync"),
        None => gpu.hip.device_synchronize().expect("device sync"),
    }
}

/// Run ONE frozen window at `p` (taps as asked) with the body bracketed by the recorder:
/// plan, stage and the greedy postlude stay outside.
fn census_window(
    b: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    win: &mut VerifyWindow,
    s: &Snap,
    p: usize,
    ids: &[u32],
    taps: bool,
) -> Census {
    restore(b, gpu, s);
    let _ticket = win.prepare(b, gpu, p, ids).expect("prepare");
    let mut arena = win.lend_frozen_arena().expect("arena");
    let cfg = b.config.clone();
    let gw = b.gpu_weights.as_ref().unwrap();
    let gs = b.gpu_state.as_ref().unwrap();
    let plan = plan_window8(&arena, gs, p, taps).expect("plan");
    stage_window8(gpu, gw, &mut arena, &plan, ids).expect("stage");
    gpu.replay.begin_capture().expect("begin_capture");
    gpu.replay.set_forward_eligible(true);
    let fx0 = memory_effects::snapshot();
    let (n0, r0, _) = gpu.pool_stats();
    let e0 = rdna_compute::scratch::scratch_growth_epoch();
    let body = enqueue_window_body(gpu, &cfg, gw, gs, &arena, &plan, &win.window_journal());
    let effects = memory_effects::snapshot().since(fx0);
    let (n1, r1, _) = gpu.pool_stats();
    let e1 = rdna_compute::scratch::scratch_growth_epoch();
    let summary = gpu.replay.finish_capture().expect("finish_capture");
    quiesce(gpu);
    body.expect("window body");
    let nodes = nodes_of(gpu);
    window_picks_postlude(gpu, &cfg, &arena).expect("postlude");
    let picks = arena.head().read_picks(gpu, ROWS).expect("picks");
    let b8 = arena.buckets().list()[plan.bucket];
    win.return_frozen_arena(arena);
    win.force_close(b);
    Census {
        nodes,
        effects,
        allocs: (n1 + r1) - (n0 + r0),
        epoch_start: e0,
        epoch_moved: e1 != e0,
        summary_launches: summary.launch_count,
        retained: gpu.replay.retained_body_launches(),
        bucket: (b8.lo, b8.hi),
        picks,
    }
}

fn nodes_diff(a: &[Node], b: &[Node]) -> Option<String> {
    if a.len() != b.len() {
        return Some(format!("{} nodes vs {}", a.len(), b.len()));
    }
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        if x.kernel != y.kernel {
            return Some(format!("node {i}: symbol {} vs {}", x.kernel, y.kernel));
        }
        if x.object != y.object {
            return Some(format!(
                "node {i} {}: owning object {:?} vs {:?}",
                x.kernel, x.object, y.object
            ));
        }
        if x.grid != y.grid {
            return Some(format!(
                "node {i} {}: grid {:?} vs {:?}",
                x.kernel, x.grid, y.grid
            ));
        }
        if x.block != y.block {
            return Some(format!(
                "node {i} {}: block {:?} vs {:?}",
                x.kernel, x.block, y.block
            ));
        }
        if x.lds != y.lds {
            return Some(format!("node {i} {}: LDS {} vs {}", x.kernel, x.lds, y.lds));
        }
        if x.kernarg != y.kernarg {
            let o = x.kernarg.iter().zip(&y.kernarg).position(|(p, q)| p != q);
            return Some(format!(
                "node {i} {}: kernarg bytes differ (len {} vs {}, first at {o:?})",
                x.kernel,
                x.kernarg.len(),
                y.kernarg.len()
            ));
        }
    }
    None
}

#[test]
#[ignore = "needs the typed-XTS Inkling-2 artifact + exact gfx1201 + HIPFIRE_REPLAY_BACKEND=redline HIPFIRE_REPLAY_TRANSPORT=pm4"]
fn frozen_body_census() {
    let mut gpu = Gpu::init().expect("gpu");
    assert!(
        gpu.arch_caps.is_gfx1201(),
        "the frozen body is gfx1201 only"
    );
    assert!(
        hipfire_arch_inkling2::decode_replay::pm4_dev_opt_in(&gpu),
        "needs HIPFIRE_REPLAY_BACKEND=redline HIPFIRE_REPLAY_TRANSPORT=pm4 (the recorder)"
    );
    let mut b = load(&mut gpu, MAX_SEQ);
    let toks = tokens(MAX_SEQ + 64);
    let mut win = frozen_win(&b, &mut gpu);
    // Warm window: the first real window resolves every lazily built module.
    {
        let p = 130;
        reset(&mut b, &mut gpu);
        prefill(&mut b, &mut gpu, &toks[..p]);
        let s = snap(&b, &gpu);
        let t = win
            .prepare(&mut b, &mut gpu, p, &toks[p..p + ROWS])
            .expect("prepare");
        let taps = taps_buf(&mut gpu, ROWS);
        win.enqueue(&mut b, &mut gpu, &t, HeadOut::Picks, Some(&taps))
            .expect("warm");
        assert_eq!(win.last_route().unwrap().route, WindowRoute::Frozen);
        win.abort(&mut b, &mut gpu, &t).expect("abort");
        gpu.free_tensor(taps).ok();
        restore(&mut b, &gpu, &s);
    }
    // Size the shared scratch for the biggest prefill any window below needs: a later growth
    // moves the (shared) pointees baked into the kernargs, which the retained key's layout
    // epoch rejects by design and which two compared windows must not straddle.
    reset(&mut b, &mut gpu);
    prefill(&mut b, &mut gpu, &toks[..MAX_SEQ - ROWS]);
    // (P_a, P_b) pairs: both ends in one bucket, different tokens; the last pair straddles
    // a split break inside the window (2041..2048 keys -> 8 splits to 16).
    let pairs = [(130usize, 150usize), (300, 301), (2041, 2046), (60, 100)];
    for taps in [false, true] {
        for &(pa, pb) in &pairs {
            let mut got: Vec<(usize, Census)> = Vec::new();
            for &p in &[pa, pb] {
                reset(&mut b, &mut gpu);
                prefill(&mut b, &mut gpu, &toks[..p]);
                let s = snap(&b, &gpu);
                let ids: Vec<u32> = toks[p + 5..p + 5 + ROWS].to_vec();
                got.push((
                    p,
                    census_window(&mut b, &mut gpu, &mut win, &s, p, &ids, taps),
                ));
            }
            let (a, c) = (&got[0].1, &got[1].1);
            assert_eq!(
                a.epoch_start, c.epoch_start,
                "the shared scratch grew between the two compared windows"
            );
            assert_eq!(
                a.bucket, c.bucket,
                "pair {pa}/{pb} must share an end bucket"
            );
            for (p, x) in &got {
                assert!(!x.nodes.is_empty(), "P={p}: no nodes recorded");
                assert_eq!(
                    (
                        x.effects.htod,
                        x.effects.dtod,
                        x.effects.dtoh,
                        x.effects.memset
                    ),
                    (0, 0, 0, 0),
                    "P={p} taps={taps}: transfers or memsets inside the body bracket: {:?}",
                    x.effects
                );
                assert_eq!(
                    x.allocs, 0,
                    "P={p}: pool allocations inside the body bracket"
                );
                assert!(
                    !x.epoch_moved,
                    "P={p}: the shared scratch grew inside the body"
                );
                assert_eq!(
                    x.effects.launches as usize,
                    x.nodes.len(),
                    "P={p}: launches in the window == recorded nodes"
                );
                assert_eq!(x.summary_launches, x.nodes.len(), "P={p}: capture summary");
                assert_eq!(x.retained, x.nodes.len(), "P={p}: retained body launches");
            }
            if let Some(d) = nodes_diff(&a.nodes, &c.nodes) {
                panic!(
                    "P {pa} vs {pb} taps={taps} bucket {:?}: inventories differ: {d}",
                    a.bucket
                );
            }
            let native = a.nodes.iter().filter(|n| n.native).count();
            let unowned = a.nodes.iter().filter(|n| n.object.is_none()).count();
            if dense() == WindowDense::Hipcc {
                assert_eq!(
                    native, 0,
                    "the hipcc recipe records no embedded native (PeaceMaker) object"
                );
            }
            let bytes: usize = a.nodes.iter().map(|n| n.kernarg.len()).sum();
            let mut syms: Vec<&str> = a.nodes.iter().map(|n| n.kernel.as_str()).collect();
            syms.sort_unstable();
            syms.dedup();
            let pm = syms.iter().filter(|s| s.contains("_pm")).count();
            println!(
                "CENSUS {:?} P {pa} vs {pb} taps={taps} bucket {:?}: {} nodes, {} unique symbols ({pm} _pm symbols, {native} native-object nodes, {unowned} nodes without an artifact), {bytes} B kernargs: IDENTICAL; body effects {:?}, 0 allocs, scratch epoch stable, picks {:?} / {:?}",
                dense(),
                a.bucket,
                a.nodes.len(),
                syms.len(),
                a.effects,
                a.picks,
                c.picks
            );
        }
    }
    // Two different buckets differ only where the bucket's grid capacity does.
    {
        let mut inv = Vec::new();
        for &p in &[130usize, 300] {
            reset(&mut b, &mut gpu);
            prefill(&mut b, &mut gpu, &toks[..p]);
            let s = snap(&b, &gpu);
            inv.push(census_window(
                &mut b,
                &mut gpu,
                &mut win,
                &s,
                p,
                &toks[p..p + ROWS],
                false,
            ));
        }
        println!(
            "buckets {:?} vs {:?}: {}",
            inv[0].bucket,
            inv[1].bucket,
            nodes_diff(&inv[0].nodes, &inv[1].nodes).unwrap_or_else(|| "identical".into())
        );
    }
    win.free(&mut gpu);
}

/// What the EAGER window bakes into its launches: two eager windows at distinct `P` in the
/// same end bucket, recorded; prints every node whose symbol, geometry or kernarg words differ
/// and the effects (transfers, memsets, allocations) of the whole eager call. Evidence for the
/// inventory, not an assertion.
#[test]
#[ignore = "needs the typed-XTS Inkling-2 artifact + exact gfx1201 + HIPFIRE_REPLAY_BACKEND=redline HIPFIRE_REPLAY_TRANSPORT=pm4"]
fn eager_window_position_dependence() {
    let mut gpu = Gpu::init().expect("gpu");
    assert!(gpu.arch_caps.is_gfx1201());
    assert!(hipfire_arch_inkling2::decode_replay::pm4_dev_opt_in(&gpu));
    let mut b = load(&mut gpu, MAX_SEQ);
    let toks = tokens(MAX_SEQ + 64);
    let mut win = VerifyWindow::new(&b, &mut gpu, ROWS).expect("window");
    win.set_sites(Some(all()));
    let mut rec = Vec::new();
    for round in 0..3 {
        for &p in &[130usize, 150] {
            reset(&mut b, &mut gpu);
            prefill(&mut b, &mut gpu, &toks[..p]);
            let t = win
                .prepare(&mut b, &mut gpu, p, &toks[p + round..p + round + ROWS])
                .expect("prepare");
            let taps = taps_buf(&mut gpu, ROWS);
            gpu.replay.begin_capture().expect("begin_capture");
            gpu.replay.set_forward_eligible(true);
            let fx0 = memory_effects::snapshot();
            let (n0, r0, _) = gpu.pool_stats();
            let e0 = rdna_compute::scratch::scratch_growth_epoch();
            let r = win.enqueue(&mut b, &mut gpu, &t, HeadOut::Picks, Some(&taps));
            let fx = memory_effects::snapshot().since(fx0);
            let (n1, r1, _) = gpu.pool_stats();
            let e1 = rdna_compute::scratch::scratch_growth_epoch();
            gpu.replay.finish_capture().expect("finish");
            quiesce(&gpu);
            r.expect("eager window");
            let nodes = nodes_of(&gpu);
            win.abort(&mut b, &mut gpu, &t).expect("abort");
            gpu.free_tensor(taps).ok();
            if round == 2 {
                println!(
                    "EAGER P={p}: {} recorded nodes, effects {fx:?}, pool allocations {}, shared scratch growth {}",
                    nodes.len(),
                    (n1 + r1) - (n0 + r0),
                    e1 != e0
                );
                rec.push(nodes);
            }
        }
    }
    let (a, c) = (&rec[0], &rec[1]);
    if a.len() != c.len() {
        println!("EAGER node counts differ: {} vs {}", a.len(), c.len());
    } else {
        // Kernarg words as 8-byte units: a device address (high half in the HIP VA range) or
        // scalar words (positions, counts, strides). Addresses differ window to window because
        // every visit temporary is a fresh pool allocation; scalars that differ are values the
        // host computed from the window.
        let ptr_like = |v: u64| (0x6000..=0x7fff).contains(&(v >> 32));
        let word = |c: &[u8]| {
            let mut b = [0u8; 8];
            b[..c.len()].copy_from_slice(c);
            u64::from_le_bytes(b)
        };
        let mut by_symbol: std::collections::BTreeMap<String, (usize, usize, usize)> =
            Default::default();
        let mut examples: std::collections::BTreeMap<String, Vec<String>> = Default::default();
        let (mut n_ptr, mut n_scalar, mut n_geom) = (0, 0, 0);
        for (i, (x, y)) in a.iter().zip(c).enumerate() {
            if x.kernel != y.kernel {
                println!("EAGER node {i}: symbol {} vs {}", x.kernel, y.kernel);
                continue;
            }
            let geom = x.grid != y.grid || x.block != y.block || x.lds != y.lds;
            let mut ptrs = 0;
            let mut scalars = Vec::new();
            for (w, (p, q)) in x.kernarg.chunks(8).zip(y.kernarg.chunks(8)).enumerate() {
                if p == q {
                    continue;
                }
                let (u, v) = (word(p), word(q));
                if ptr_like(u) && ptr_like(v) {
                    ptrs += 1;
                } else {
                    scalars.push(format!("+{}: {u:#x} -> {v:#x}", w * 8));
                }
            }
            let e = by_symbol.entry(x.kernel.clone()).or_default();
            if ptrs > 0 {
                e.0 += 1;
                n_ptr += 1;
            }
            if !scalars.is_empty() {
                e.1 += 1;
                n_scalar += 1;
                let ex = examples.entry(x.kernel.clone()).or_default();
                if ex.len() < 2 {
                    ex.push(format!("node {i}: {scalars:?}"));
                }
            }
            if geom {
                e.2 += 1;
                n_geom += 1;
                if e.2 <= 2 {
                    println!(
                        "EAGER geometry differs, node {i} {}: grid {:?} -> {:?}",
                        x.kernel, x.grid, y.grid
                    );
                }
            }
        }
        println!(
            "EAGER between P=130 and P=150 (same end bucket) of {} nodes: {n_ptr} differ in device addresses, {n_scalar} differ in scalar kernarg words, {n_geom} differ in grid/block/LDS",
            a.len()
        );
        for (k, (p, s, g)) in &by_symbol {
            println!("EAGER symbol {k}: {p} nodes with address diffs, {s} with scalar diffs, {g} with geometry diffs");
        }
        for (k, ex) in &examples {
            println!("EAGER scalar example {k}: {ex:?}");
        }
    }
    win.free(&mut gpu);
}

/// The planted fault and control (per planted `window_attn8` / raw8 / KV fault) tests of the
/// whole oracle run on the frozen body through `INKLING2_WINDOW_FROZEN` (see the module doc);
/// this test checks that the environment really selects the frozen route, so those runs cannot
/// be vacuous.
#[test]
#[ignore = "needs the typed-XTS Inkling-2 artifact + exact gfx1201"]
fn oracle_environment_selects_the_frozen_route() {
    let mode = vw::frozen_mode().expect("INKLING2_WINDOW_FROZEN=pm|hipcc");
    let mut gpu = Gpu::init().expect("gpu");
    let mut b = load(&mut gpu, MAX_SEQ);
    let win = vw::new_win(&b, &mut gpu);
    assert!(
        win.frozen_route(),
        "{mode:?}: new_win armed no frozen route"
    );
    assert_eq!(win.sites(), Some(all()), "INKLING2_WINDOW_SITES=all");
    let p = 130;
    let toks = tokens(p + 16);
    let mut win = win;
    reset(&mut b, &mut gpu);
    prefill(&mut b, &mut gpu, &toks[..p]);
    let t = win
        .prepare(&mut b, &mut gpu, p, &toks[p..p + ROWS])
        .expect("prepare");
    win.enqueue(&mut b, &mut gpu, &t, HeadOut::AllLogits, None)
        .expect("enqueue");
    vw::frozen_expect_route(&win, ROWS).expect("route");
    assert_eq!(win.last_route().unwrap().route, WindowRoute::Frozen);
    assert_eq!(win.prefix_encoding(), Some(PrefixEncoding::Raw8));
    win.abort(&mut b, &mut gpu, &t).expect("abort");
    drop(t);
    win.free(&mut gpu);
}
