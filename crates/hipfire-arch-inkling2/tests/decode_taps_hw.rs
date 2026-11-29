// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! The tapped one-row retained identity (A6): the frozen C1 body that also
//! copies the DSpark taps (the streams entering visits 5 / 23 / 41 and the
//! final normalized hidden) into the load's fixed tap row, as a SEPARATE
//! retained PM4 tape next to plain AR's, on gfx1201 and gfx1100.
//!
//! Per compared step the arms start from the IDENTICAL pre-state (conv, write
//! slot K/V rows and host cursors restored; FA2 partials, the arena slab and
//! the destination tap row poisoned before each arm):
//!   0. the stock tapped decode (`forward_decode_gpu_taps`, A2): the oracle;
//!   1. the frozen eager tapped step (`forward_decode_frozen_taps`);
//!   2. the UNTAPPED frozen step (logits and state must not see the taps);
//!   3. the exact recorded HIP blobs of the held tapped tape;
//!   4. the PM4 tapped executor (warm eager / recording token / replay).
//!
//! Compared bit for bit: logits, the whole post-state, and the taps.
//!
//! ```sh
//! INKLING2_MQ4=.../inkling2-mini-xts-c.hfq HIPFIRE_GRAPH=0 \
//!   HIPFIRE_REPLAY_BACKEND=redline HIPFIRE_REPLAY_TRANSPORT=pm4 \
//!   cargo test --release -p hipfire-arch-inkling2 --test decode_taps_hw -- \
//!   --ignored --nocapture --test-threads=1 --exact <name>
//! ```

#[path = "decode_step_hw.rs"]
#[allow(dead_code)]
mod oracle;

use hip_bridge::memory_effects;
use hipfire_arch_inkling2::arch_model::Inkling2Bundle;
use hipfire_arch_inkling2::decode_replay::{pm4_dev_opt_in, DecodePm4, EagerWhy, Pm4Route};
use hipfire_arch_inkling2::dspark_body::TAP_ROW;
use hipfire_arch_inkling2::{
    ensure_decode_arena, ensure_decode_taps, forward_decode_frozen, forward_decode_frozen_taps,
    forward_decode_gpu, forward_decode_gpu_taps, plan_decode_step, plan_decode_step_with,
    DecodeStepKey,
};
use hipfire_runtime::arch_model::ArchModel;
use oracle::{
    compare_post, expect_nodes, load, poison, post_state, prefill, reset, restore, save_pre, sha,
    tokens, witness, Post, Receipt,
};
use rdna_compute::{DType, Gpu, GpuTensor};

/// Launches the tapped body adds over the untapped one: three stream taps and
/// the final hidden, one bank-copy launch each.
const TAP_LAUNCHES: usize = 4;

fn tap_dst(gpu: &mut Gpu) -> GpuTensor {
    gpu.alloc_tensor(&[TAP_ROW], DType::F32).expect("tap dst")
}

fn poison_dst(gpu: &mut Gpu, dst: &GpuTensor, salt: u32) {
    gpu.fill_f32(dst, f32::from_bits(0x7fc1_0000 | (salt & 0xffff)))
        .expect("poison dst");
}

fn dst_bytes(gpu: &Gpu, dst: &GpuTensor) -> Vec<u8> {
    gpu.download_raw_bytes(dst).expect("tap row")
}

/// Every one of the four tap slots is finite and not all zero: the comparison
/// is not between two empty rows.
fn assert_taps_live(bytes: &[u8], what: &str) {
    assert_eq!(bytes.len(), TAP_ROW * 4);
    for slot in 0..4 {
        let w = &bytes[slot * (TAP_ROW / 4) * 4..(slot + 1) * (TAP_ROW / 4) * 4];
        let mut any = false;
        for c in w.chunks_exact(4) {
            let f = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            assert!(
                f.is_finite(),
                "{what}: tap slot {slot} holds a non-finite value"
            );
            any |= f != 0.0;
        }
        assert!(any, "{what}: tap slot {slot} is all zero");
    }
}

fn first_byte_diff(a: &[u8], b: &[u8]) -> Option<usize> {
    a.iter().zip(b).position(|(x, y)| x != y)
}

fn init_pm4() -> Gpu {
    assert_eq!(
        std::env::var("HIPFIRE_GRAPH").as_deref(),
        Ok("0"),
        "the oracle requires HIPFIRE_GRAPH=0"
    );
    let gpu = Gpu::init().expect("gpu");
    assert!(
        pm4_dev_opt_in(&gpu),
        "run with HIPFIRE_REPLAY_BACKEND=redline HIPFIRE_REPLAY_TRANSPORT=pm4 on gfx1201 or gfx1100"
    );
    gpu
}

struct Rig {
    p: DecodePm4,
    rec: Receipt,
    salt: u32,
    /// The key the test saw recorded last: its own prediction of the held tape.
    key: Option<DecodeStepKey>,
    /// `[untapped, tapped]`: the identity's eager warm token ran.
    warm: [bool; 2],
    replays: usize,
    blob_replays: usize,
    recorded: usize,
    releases: usize,
}

impl Rig {
    fn new(name: &str) -> Self {
        Self {
            p: DecodePm4::new(
                true,
                std::env::var("INKLING2_PM4_STREAM").as_deref() == Ok("1"),
            ),
            rec: Receipt::new(name),
            salt: 0,
            key: None,
            warm: [false; 2],
            replays: 0,
            blob_replays: 0,
            recorded: 0,
            releases: 0,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Opts {
    witness: bool,
    /// Positive controls (arm 4 only, on a step that replays): 1 flips a conv
    /// bit before the PM4 submission, 2 flips a bit of the delivered tap row.
    plant: u8,
}

fn route_name(r: &Pm4Route) -> &'static str {
    match r {
        Pm4Route::Replay => "pm4-replay",
        Pm4Route::Recorded => "eager+record",
        Pm4Route::Warm => "eager(warm)",
        Pm4Route::Eager(EagerWhy::Disabled) => "eager(disabled)",
        Pm4Route::Eager(EagerWhy::Sticky(_)) => "eager(sticky)",
        Pm4Route::Eager(EagerWhy::CaptureFailed(_)) => "eager(record-failed)",
    }
}

/// One compared step at `pos` of the tapped (`tapped`) or plain identity;
/// leaves the state post-step. `Err` carries the first differing site (so a
/// planted fault can be asserted caught).
fn step(
    b: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    rig: &mut Rig,
    tok: u32,
    pos: usize,
    tapped: bool,
    o: Opts,
) -> Result<Pm4Route, String> {
    ensure_decode_arena(gpu, b).expect("arena");
    ensure_decode_taps(gpu, b).expect("tap row");
    let plan = plan_decode_step_with(b, gpu, pos, tapped).expect("plan");
    // The two identities differ in the recipe flag and nothing else.
    {
        let other = plan_decode_step_with(b, gpu, pos, !tapped).expect("other plan");
        let (kt, ku) = if tapped {
            (&plan.key, &other.key)
        } else {
            (&other.key, &plan.key)
        };
        assert!(kt.recipe.taps && !ku.recipe.taps);
        let mut k = kt.clone();
        k.recipe.taps = false;
        assert_eq!(&k, ku, "tapped and plain keys differ only by recipe.taps");
        assert_ne!(kt, ku);
    }
    let bucket = (plan.key.bucket.lo, plan.key.bucket.hi);
    let flavor = usize::from(tapped);
    let nodes = expect_nodes(gpu) + if tapped { TAP_LAUNCHES } else { 0 };
    let dtod = u64::from(tapped);
    let held = rig.key.is_some();
    let want = if rig.key.as_ref() == Some(&plan.key) {
        Pm4Route::Replay
    } else if rig.warm[flavor] {
        Pm4Route::Recorded
    } else {
        Pm4Route::Warm
    };
    let dst = tap_dst(gpu);
    let pre = save_pre(b, gpu, pos);
    let w_pre = o.witness.then(|| witness(b, gpu, pos));

    // Arm 0: the stock decode of this identity.
    rig.salt += 1;
    poison(b, gpu, rig.salt);
    poison_dst(gpu, &dst, rig.salt);
    let l0 = if tapped {
        forward_decode_gpu_taps(b, gpu, tok, pos, &dst).expect("stock tapped arm")
    } else {
        forward_decode_gpu(b, gpu, tok, pos).expect("stock arm")
    };
    let p0 = post_state(b, gpu, pos, l0);
    let t0 = tapped.then(|| dst_bytes(gpu, &dst));
    if let Some(t) = &t0 {
        assert_taps_live(t, "stock tapped arm");
    }
    let w0 = o.witness.then(|| witness(b, gpu, pos));

    let same = |what: &str, p: &Post, t: Option<&Vec<u8>>| -> Result<(), String> {
        if let Some(d) = compare_post(&p0, p) {
            return Err(format!(
                "pos {pos} ({what}): vs stock first differing site: {d}"
            ));
        }
        if let (Some(a), Some(g)) = (t0.as_ref(), t) {
            if let Some(i) = first_byte_diff(a, g) {
                return Err(format!(
                    "pos {pos} ({what}): taps differ from stock at byte {i} (slot {}, word {})",
                    i / 4 / (TAP_ROW / 4),
                    i / 4 % (TAP_ROW / 4)
                ));
            }
        }
        Ok(())
    };

    // Arm 1: the frozen eager step of this identity.
    restore(b, gpu, &pre);
    rig.salt += 1;
    poison(b, gpu, rig.salt);
    poison_dst(gpu, &dst, rig.salt);
    let fx = memory_effects::snapshot();
    let mut l1 = Vec::new();
    if tapped {
        forward_decode_frozen_taps(b, gpu, tok, pos, &mut l1, &dst).expect("frozen tapped arm");
    } else {
        forward_decode_frozen(b, gpu, tok, pos, &mut l1).expect("frozen arm");
    }
    let fx1 = memory_effects::snapshot().since(fx);
    assert_eq!(
        (
            fx1.launches as usize,
            fx1.htod,
            fx1.dtoh,
            fx1.dtod,
            fx1.memset
        ),
        (nodes, 1, 1, dtod, 0),
        "pos {pos}: frozen eager step effects {fx1:?}"
    );
    let p1 = post_state(b, gpu, pos, l1);
    let t1 = tapped.then(|| dst_bytes(gpu, &dst));
    same("frozen eager", &p1, t1.as_ref())?;

    // Arm 2 (tapped only): the UNTAPPED frozen step from the same pre-state:
    // the taps change neither the logits nor any state.
    if tapped {
        restore(b, gpu, &pre);
        rig.salt += 1;
        poison(b, gpu, rig.salt);
        let mut l2 = Vec::new();
        forward_decode_frozen(b, gpu, tok, pos, &mut l2).expect("untapped control");
        let p2 = post_state(b, gpu, pos, l2);
        same("untapped control", &p2, None)?;
    }

    // Arm 3: the exact recorded HIP blobs of the held tape.
    if want == Pm4Route::Replay {
        restore(b, gpu, &pre);
        rig.salt += 1;
        poison(b, gpu, rig.salt);
        poison_dst(gpu, &dst, rig.salt);
        let fx = memory_effects::snapshot();
        let mut l3 = Vec::new();
        let r = if tapped {
            rig.p
                .forward_blob_oracle_taps(b, gpu, tok, pos, &mut l3, &dst)
        } else {
            rig.p.forward_blob_oracle(b, gpu, tok, pos, &mut l3)
        }
        .unwrap_or_else(|e| panic!("pos {pos}: blob oracle failed: {e}"));
        let fx3 = memory_effects::snapshot().since(fx);
        assert_eq!(r.route, Pm4Route::Replay);
        assert_eq!(
            (
                fx3.launches as usize,
                fx3.htod,
                fx3.dtoh,
                fx3.dtod,
                fx3.memset
            ),
            (nodes, 1, 1, dtod, 0),
            "pos {pos}: blob-oracle effects {fx3:?}"
        );
        rig.blob_replays += 1;
        let p3 = post_state(b, gpu, pos, l3);
        let t3 = tapped.then(|| dst_bytes(gpu, &dst));
        same("recorded blob", &p3, t3.as_ref())?;
        if o.witness {
            assert_eq!(witness(b, gpu, pos), *w_pre.as_ref().unwrap());
        }
    }

    // Arm 4: the PM4 executor.
    restore(b, gpu, &pre);
    rig.salt += 1;
    poison(b, gpu, rig.salt);
    poison_dst(gpu, &dst, rig.salt);
    if o.plant == 1 && want == Pm4Route::Replay {
        let gs = b.gpu_state.as_ref().unwrap();
        let mut bytes = gpu.download_raw_bytes(&gs.conv[20]).unwrap();
        bytes[6656 * 4 + 5 * 4 + 3] ^= 0x20;
        gpu.memcpy_htod_auto(&gs.conv[20].buf, &bytes).unwrap();
    }
    gpu.replay.begin_replay_observation_window();
    let stats0 = rig.p.stats().clone();
    let fx = memory_effects::snapshot();
    let mut l4 = Vec::new();
    let rep = if tapped {
        rig.p.forward_taps(b, gpu, tok, pos, &mut l4, &dst)
    } else {
        rig.p.forward(b, gpu, tok, pos, &mut l4)
    }
    .unwrap_or_else(|e| panic!("pos {pos}: pm4 arm failed: {e}"));
    let fx4 = memory_effects::snapshot().since(fx);
    let stats1 = rig.p.stats().clone();
    let obs = gpu.replay.replay_observation();
    assert_eq!(
        rep.route,
        want,
        "pos {pos} bucket {bucket:?} ({}): route {} != expected {}",
        if tapped { "tapped" } else { "plain" },
        route_name(&rep.route),
        route_name(&want)
    );
    // A different identity than the held tape releases it first.
    if held && want != Pm4Route::Replay {
        rig.releases += 1;
        assert_eq!(stats1.releases, stats0.releases + 1);
        rig.key = None;
    }
    match want {
        Pm4Route::Replay => {
            assert_eq!(
                fx4.launches, 0,
                "pos {pos}: a PM4 replay issues no HIP launch"
            );
            assert_eq!(
                (fx4.htod, fx4.dtoh, fx4.dtod, fx4.memset),
                (1, 1, dtod, 0),
                "pos {pos}: pm4 replay effects {fx4:?}"
            );
            assert_eq!(
                (obs.count, obs.first_position, obs.last_position, obs.failed),
                (1, Some(pos), Some(pos), false),
                "pos {pos}: retained-replay observation {obs:?}"
            );
            assert_eq!(stats1.replays, stats0.replays + 1);
            assert_eq!(
                stats1.tapped_replays,
                stats0.tapped_replays + u64::from(tapped)
            );
            rig.replays += 1;
        }
        Pm4Route::Recorded => {
            assert_eq!(
                fx4.launches as usize, nodes,
                "pos {pos}: the recording token is a real full-body HIP token"
            );
            assert_eq!(obs.count, 0, "a recording token is not a retained replay");
            assert_eq!(stats1.recordings, stats0.recordings + 1);
            assert_eq!(
                stats1.tapped_recordings,
                stats0.tapped_recordings + u64::from(tapped)
            );
            assert_eq!(stats1.nodes, nodes, "pos {pos}: recorded == body count");
            assert_eq!(
                stats1.nodes as u64,
                if tapped {
                    stats1.tapped_eager_launches
                } else {
                    stats1.eager_launches
                }
            );
            assert!(stats1.unique_symbols > 0);
            rig.key = Some(plan.key.clone());
            rig.recorded += 1;
        }
        Pm4Route::Warm => {
            assert_eq!(fx4.launches as usize, nodes);
            rig.warm[flavor] = true;
        }
        Pm4Route::Eager(_) => unreachable!(),
    }
    if want != Pm4Route::Warm {
        assert_eq!(
            rig.p.active_key(),
            Some(&plan.key),
            "pos {pos}: tape is for this key"
        );
        assert_eq!(
            rig.p.active_key().is_some_and(|k| k.recipe.taps),
            tapped,
            "pos {pos}: the held tape is the {} identity",
            if tapped { "tapped" } else { "plain" }
        );
    }
    let p4 = post_state(b, gpu, pos, l4);
    let mut t4 = tapped.then(|| dst_bytes(gpu, &dst));
    if o.plant == 2 && want == Pm4Route::Replay {
        if let Some(t) = t4.as_mut() {
            t[TAP_ROW * 2 + 17] ^= 0x01;
        }
    }
    let w4 = o.witness.then(|| witness(b, gpu, pos));
    same(route_name(&rep.route), &p4, t4.as_ref())?;
    if o.witness {
        let (wp, w0, w4) = (w_pre.unwrap(), w0.unwrap(), w4.unwrap());
        assert_eq!(
            w0, wp,
            "pos {pos}: stock arm changed a non-write-slot KV row"
        );
        assert_eq!(w4, wp, "pos {pos}: pm4 arm changed a non-write-slot KV row");
    }
    rig.rec.line(format!(
        "{{\"pos\":{pos},\"bucket\":[{},{}],\"identity\":\"{}\",\"route\":\"{}\",\"logits_sha256\":\"{}\",\"taps_sha256\":\"{}\",\"ok\":true}}",
        bucket.0,
        bucket.1,
        if tapped { "tapped" } else { "plain" },
        route_name(&rep.route),
        sha(oracle::f32_bytes(&p0.logits)),
        t0.as_ref().map_or(String::new(), |t| sha(t))
    ));
    eprintln!(
        "  pos {pos:5} bucket [{},{}] {} {:13} bitwise-equal (logits+state{}){}{}",
        bucket.0,
        bucket.1,
        if tapped { "tapped" } else { "plain " },
        route_name(&rep.route),
        if tapped { "+taps" } else { "" },
        if want == Pm4Route::Replay {
            " +blob"
        } else {
            ""
        },
        if o.witness { " witness" } else { "" }
    );
    let _ = gpu.free_tensor(dst);
    Ok(rep.route)
}

fn ok(
    b: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    rig: &mut Rig,
    tok: u32,
    pos: usize,
    tapped: bool,
    o: Opts,
) -> Pm4Route {
    step(b, gpu, rig, tok, pos, tapped, o).unwrap_or_else(|e| panic!("MISMATCH {e}"))
}

fn wit(p: usize) -> bool {
    matches!(p, 1023 | 1024 | 1025 | 2047 | 2048)
}

fn prewarm(b: &mut Inkling2Bundle, gpu: &mut Gpu, toks: &[u32], max_seq: usize) {
    reset(b, gpu);
    prefill(b, gpu, &toks[..max_seq.saturating_sub(1).min(2052)]);
}

fn finish(b: &mut Inkling2Bundle, gpu: &mut Gpu, rig: &mut Rig, name: &str) {
    let s = rig.p.stats().clone();
    eprintln!(
        "decode_taps_hw {name}: ALL BITWISE-EQUAL (stock == frozen eager == recorded blob == PM4, taps included); {} pm4 replays ({} tapped), {} blob replays, {} recordings ({} tapped; last {} launches, {} unique symbols), {} releases, {} eager (warm {})",
        s.replays,
        s.tapped_replays,
        s.blob_replays,
        s.recordings,
        s.tapped_recordings,
        s.nodes,
        s.unique_symbols,
        s.releases,
        s.eager_steps,
        s.warm_steps
    );
    assert_eq!(s.replays as usize, rig.replays);
    assert_eq!(s.blob_replays as usize, rig.blob_replays);
    assert_eq!(s.recordings as usize, rig.recorded);
    assert_eq!(s.releases as usize, rig.releases);
    assert_eq!(s.record_failures, 0);
    assert!(rig.p.sticky_reason().is_none());
    assert!(!rig.p.quarantined());
    rig.p.release(gpu).expect("release");
    assert!(rig.p.active_key().is_none());
    assert!(
        !gpu.replay.prepared_pm4_plan_ready(),
        "release dropped the tape"
    );
    let _ = b;
}

fn run_segments(max_seq: usize, segments: &[(usize, usize)], name: &str) {
    let mut gpu = init_pm4();
    let mut b = load(&mut gpu, max_seq);
    let toks = tokens(max_seq + 16);
    prewarm(&mut b, &mut gpu, &toks, max_seq);
    let mut rig = Rig::new(name);
    for &(start, end) in segments {
        reset(&mut b, &mut gpu);
        prefill(&mut b, &mut gpu, &toks[..start]);
        eprintln!("segment {start}..={end}");
        for pos in start..=end {
            let o = Opts {
                witness: wit(pos) || pos == start,
                plant: 0,
            };
            ok(&mut b, &mut gpu, &mut rig, toks[pos], pos, true, o);
        }
    }
    finish(&mut b, &mut gpu, &mut rig, name);
    Box::new(b).free_gpu(&mut gpu);
}

/// The tapped tape on the clipped 2053 capacity: a fresh load's tapped warm
/// token (pos 128), the recording token (129), 48 consecutive replays (keys
/// 129..=176), the 190..194 bucket crossing (release + re-record), an 81-step
/// run, the 1022..1026 SWA wrap and the 2046..2052 wrap + split crossing.
#[test]
#[ignore = "needs the typed-XTS artifact on a gfx1201 or gfx1100 card"]
fn tapped_pm4_vs_eager_and_blob_clipped_2053() {
    run_segments(
        2053,
        &[
            (128, 129),
            (128, 175),
            (190, 194),
            (300, 380),
            (1022, 1026),
            (2046, 2052),
            (96, 134),
            (186, 198),
        ],
        "tapped-pm4-clipped2053.jsonl",
    );
}

#[test]
#[ignore = "needs the typed-XTS artifact on a gfx1201 or gfx1100 card"]
fn tapped_pm4_vs_eager_and_blob_4100() {
    run_segments(4100, &[(4090, 4099)], "tapped-pm4-cap4100.jsonl");
}

/// Plain and tapped identities share one load: a tapped tape, then a plain
/// step (the held tapped tape is a stale key: released, plain's own warm
/// token, recording, replay), then tapped again (released, re-recorded, no
/// second warm token), then plain again. Every step bitwise its stock arm;
/// the identities' keys differ by the recipe flag only.
#[test]
#[ignore = "needs the typed-XTS artifact on a gfx1201 or gfx1100 card"]
fn tapped_and_plain_identities_coexist_on_one_load() {
    let name = "tapped-plain-coexist.jsonl";
    let max_seq = 2053;
    let mut gpu = init_pm4();
    let mut b = load(&mut gpu, max_seq);
    let toks = tokens(max_seq + 16);
    prewarm(&mut b, &mut gpu, &toks, max_seq);
    let mut rig = Rig::new(name);
    reset(&mut b, &mut gpu);
    prefill(&mut b, &mut gpu, &toks[..128]);
    let mut pos = 128;
    let mut run = |tapped: bool, n: usize, b: &mut Inkling2Bundle, gpu: &mut Gpu, rig: &mut Rig| {
        for _ in 0..n {
            ok(b, gpu, rig, toks[pos], pos, tapped, Opts::default());
            pos += 1;
        }
    };
    run(true, 3, &mut b, &mut gpu, &mut rig); // warm, record, replay
    run(false, 4, &mut b, &mut gpu, &mut rig); // release, plain warm, record, replay
    run(true, 3, &mut b, &mut gpu, &mut rig); // release, tapped record, replay, replay
    run(false, 3, &mut b, &mut gpu, &mut rig); // release, plain record, replay, replay
                                               // A stale key within the tapped identity: the bucket crossing at 192.
    run(true, 70, &mut b, &mut gpu, &mut rig);
    let s = rig.p.stats();
    assert_eq!(
        s.warm_steps, 2,
        "one eager warm token per identity, never per switch"
    );
    assert!(s.tapped_recordings >= 3 && s.tapped_replays >= 3);
    finish(&mut b, &mut gpu, &mut rig, name);
    Box::new(b).free_gpu(&mut gpu);
}

/// Positive controls: a conv bit flipped before a tapped PM4 replay, and a bit
/// flipped in the delivered tap row, are each reported by the comparison (the
/// harness can fail on a state fault AND on a tap fault).
#[test]
#[ignore = "needs the typed-XTS artifact on a gfx1201 or gfx1100 card"]
fn tapped_planted_faults_are_caught() {
    let mut gpu = init_pm4();
    let mut b = load(&mut gpu, 512);
    let toks = tokens(528);
    prewarm(&mut b, &mut gpu, &toks, 512);
    let mut rig = Rig::new("tapped-planted.jsonl");
    reset(&mut b, &mut gpu);
    prefill(&mut b, &mut gpu, &toks[..128]);
    let clean = Opts::default();
    ok(&mut b, &mut gpu, &mut rig, toks[128], 128, true, clean); // warm
    ok(&mut b, &mut gpu, &mut rig, toks[129], 129, true, clean); // record
    for plant in [1u8, 2] {
        // Back to position 130 (the held tape's key: a replay step).
        reset(&mut b, &mut gpu);
        prefill(&mut b, &mut gpu, &toks[..130]);
        let planted = Opts {
            witness: false,
            plant,
        };
        let r = step(&mut b, &mut gpu, &mut rig, toks[130], 130, true, planted);
        let e = r.expect_err("the planted fault must be reported");
        eprintln!("plant {plant}: caught: {e}");
        assert!(
            if plant == 1 {
                !e.contains("taps differ")
            } else {
                e.contains("taps differ")
            },
            "{e}"
        );
    }
    rig.p.release(&mut gpu).expect("release");
    Box::new(b).free_gpu(&mut gpu);
}

/// Fail-closed: a refusal before submission (out-of-order position, past the
/// cap, a bad cursor, an undersized or mistyped tap destination) leaves host
/// state, the held tapped tape and the tap row alone and executes nothing; a
/// controller poisoned under a held tapped tape makes the next tapped step
/// eager (sticky), still bitwise the stock tapped step, taps included.
#[test]
#[ignore = "needs the typed-XTS artifact on a gfx1201 or gfx1100 card"]
fn tapped_refusals_and_failed_submit_are_fail_closed() {
    let max_seq = 400;
    let mut gpu = init_pm4();
    let mut b = load(&mut gpu, max_seq);
    let toks = tokens(max_seq + 16);
    prewarm(&mut b, &mut gpu, &toks, max_seq);
    let mut rig = Rig::new("tapped-refusals.jsonl");
    reset(&mut b, &mut gpu);
    prefill(&mut b, &mut gpu, &toks[..130]);
    for pos in 130..134 {
        ok(
            &mut b,
            &mut gpu,
            &mut rig,
            toks[pos],
            pos,
            true,
            Opts::default(),
        );
    }
    let dst = tap_dst(&mut gpu);
    poison_dst(&mut gpu, &dst, 7);
    let before_dst = dst_bytes(&gpu, &dst);
    let gs = b.gpu_state.as_ref().unwrap();
    let before = (gs.seq_pos, gs.visit_cap.clone(), gs.visit_pos_tags.clone());
    let key_before = rig.p.active_key().cloned();
    let s0 = rig.p.stats().clone();
    let mut l = Vec::new();
    for (what, pos) in [("ahead", 135usize), ("behind", 133), ("past the cap", 4000)] {
        let e = rig
            .p
            .forward_taps(&mut b, &mut gpu, 7, pos, &mut l, &dst)
            .expect_err(what);
        eprintln!("  refused ({what}): {e}");
    }
    // A bad destination is refused before anything is submitted.
    let small = gpu.alloc_tensor_exact(&[TAP_ROW - 1], DType::F32).unwrap();
    let wrong = gpu.alloc_tensor(&[TAP_ROW], DType::Raw).unwrap();
    for (what, bad) in [("undersized", &small), ("mistyped", &wrong)] {
        let e = rig
            .p
            .forward_taps(&mut b, &mut gpu, 7, 134, &mut l, bad)
            .expect_err(what);
        eprintln!("  refused ({what} destination): {e}");
        let e = forward_decode_frozen_taps(&mut b, &mut gpu, 7, 134, &mut l, bad).expect_err(what);
        assert!(e.contains("destination"), "{e}");
    }
    let _ = gpu.free_tensor(small);
    let _ = gpu.free_tensor(wrong);
    // A bad cursor / tag is refused by the plan.
    let gs = b.gpu_state.as_mut().unwrap();
    gs.visit_cap[7] += 1;
    rig.p
        .forward_taps(&mut b, &mut gpu, toks[134], 134, &mut l, &dst)
        .expect_err("bad visit_cap");
    let gs = b.gpu_state.as_mut().unwrap();
    gs.visit_cap[7] -= 1;
    let gs = b.gpu_state.as_ref().unwrap();
    assert_eq!(
        (gs.seq_pos, &gs.visit_cap, &gs.visit_pos_tags),
        (before.0, &before.1, &before.2),
        "a refusal advanced the host state"
    );
    assert_eq!(
        rig.p.active_key().cloned(),
        key_before,
        "refusal kept the tape"
    );
    let s1 = rig.p.stats();
    assert_eq!(
        (
            s1.replays,
            s1.recordings,
            s1.eager_steps,
            s1.releases,
            s1.warm_steps
        ),
        (
            s0.replays,
            s0.recordings,
            s0.eager_steps,
            s0.releases,
            s0.warm_steps
        ),
        "a refusal executed nothing"
    );
    assert_eq!(
        dst_bytes(&gpu, &dst),
        before_dst,
        "a refusal wrote the destination"
    );
    // The held tape still replays after the refusals.
    ok(
        &mut b,
        &mut gpu,
        &mut rig,
        toks[134],
        134,
        true,
        Opts::default(),
    );
    // Failed submit: poison the retained controller under the held tape; the
    // next tapped step must run eager (sticky) and stay bitwise the stock one.
    gpu.replay.poison("planted: failed submit".to_string());
    let pos = 135;
    let pre = save_pre(&b, &gpu, pos);
    poison_dst(&mut gpu, &dst, 9);
    let l0 = forward_decode_gpu_taps(&mut b, &mut gpu, toks[pos], pos, &dst).unwrap();
    let p0 = post_state(&b, &gpu, pos, l0);
    let t0 = dst_bytes(&gpu, &dst);
    assert_taps_live(&t0, "stock after poison");
    restore(&mut b, &mut gpu, &pre);
    poison_dst(&mut gpu, &dst, 10);
    let mut l1 = Vec::new();
    let rep = rig
        .p
        .forward_taps(&mut b, &mut gpu, toks[pos], pos, &mut l1, &dst)
        .expect("a poisoned controller falls back to eager, it does not fail the step");
    assert!(
        matches!(rep.route, Pm4Route::Eager(EagerWhy::Sticky(_))),
        "{}",
        route_name(&rep.route)
    );
    let p1 = post_state(&b, &gpu, pos, l1);
    assert_eq!(
        compare_post(&p0, &p1),
        None,
        "sticky eager tapped step vs stock"
    );
    assert_eq!(dst_bytes(&gpu, &dst), t0, "sticky eager taps vs stock");
    assert!(rig.p.sticky_reason().is_some());
    let _ = gpu.free_tensor(dst);
    let _ = rig.p.release(&mut gpu);
    Box::new(b).free_gpu(&mut gpu);
}

/// Reload: a fresh bundle starts a fresh executor and a fresh tap row. The old
/// load's tapped tape is released before its owners are freed; the new load's
/// first tapped step is the eager warm token (nothing of the old tape is
/// selectable: the key carries the load generation), then records and replays,
/// each bitwise the stock tapped decode.
#[test]
#[ignore = "needs the typed-XTS artifact on a gfx1201 or gfx1100 card"]
fn tapped_reload_starts_a_fresh_identity() {
    let max_seq = 400;
    let mut gpu = init_pm4();
    let toks = tokens(max_seq + 16);
    let mut gens = Vec::new();
    let mut prev_key: Option<DecodeStepKey> = None;
    for round in 0..2 {
        let mut b = load(&mut gpu, max_seq);
        prewarm(&mut b, &mut gpu, &toks, max_seq);
        let mut rig = Rig::new("tapped-reload.jsonl");
        reset(&mut b, &mut gpu);
        prefill(&mut b, &mut gpu, &toks[..130]);
        ensure_decode_arena(&mut gpu, &mut b).unwrap();
        ensure_decode_taps(&mut gpu, &mut b).unwrap();
        let key = plan_decode_step(&b, &gpu, 130).unwrap().key;
        if let Some(old) = &prev_key {
            assert_ne!(old.load_generation, key.load_generation);
            assert_ne!(old, &key, "a reloaded bundle never reuses the old key");
        }
        gens.push(key.load_generation);
        let r0 = ok(
            &mut b,
            &mut gpu,
            &mut rig,
            toks[130],
            130,
            true,
            Opts::default(),
        );
        assert_eq!(
            r0,
            Pm4Route::Warm,
            "round {round}: a fresh load's first tapped step is the warm token"
        );
        let r1 = ok(
            &mut b,
            &mut gpu,
            &mut rig,
            toks[131],
            131,
            true,
            Opts::default(),
        );
        assert_eq!(r1, Pm4Route::Recorded);
        let r2 = ok(
            &mut b,
            &mut gpu,
            &mut rig,
            toks[132],
            132,
            true,
            Opts::default(),
        );
        assert_eq!(r2, Pm4Route::Replay);
        prev_key = Some(plan_decode_step_with(&b, &gpu, 133, true).unwrap().key);
        finish(&mut b, &mut gpu, &mut rig, "reload");
        Box::new(b).free_gpu(&mut gpu);
        // Unload drains the pool once (as the product unload does): a 24 GiB
        // card cannot hold the first load's parked blocks plus a second upload.
        gpu.drain_pool();
    }
    assert_eq!(gens.len(), 2);
}
