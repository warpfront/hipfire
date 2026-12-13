// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Retained window executor (`window_replay::WindowExec`, reached through the
//! load's PM4 slot `decode_replay::Pm4Slot`) on exact gfx1201 / gfx1100.
//!
//! Most scenarios drive the executor with a SYNTHETIC capture-clean body: a few
//! hipcc dispatches that read device position and slot buffers and write fixed
//! buffers (add, rope with a device position, rmsnorm gated on the slot buffer,
//! F32 -> F16 cache store at the device slot), six chained repetitions = 24
//! dispatches. The body is a pure function of the staged `(pos, slot)` and the
//! constant inputs, so a hit can be compared bit for bit with the same body on
//! plain HIP. The model-backed scenario (`handoff_c1_window_both_ways`)
//! interleaves the synthetic windows with the served one-row C1 tape of a real
//! typed-XTS load; it needs `INKLING2_MQ4`.
//!
//! Run (PM4 selected, graph kill NOT set):
//!
//! ```sh
//! HIPFIRE_REPLAY_BACKEND=redline HIPFIRE_REPLAY_TRANSPORT=pm4 \
//!   HIPFIRE_REDLINE_LEDGER=<jsonl> \
//!   cargo test --release -p hipfire-arch-inkling2 --features lab --test window_replay_hw -- \
//!   --ignored --nocapture --test-threads=1 --exact <name>
//! ```
//!
//! The Redline dispatch ledger (`HIPFIRE_REDLINE_LEDGER`) is the independent
//! witness of node count and order: its retain-time `dispatch` rows name every
//! prepared dispatch in order and its `replay_summary` counts the submissions.
//! Scenarios that read it skip that check when the variable is unset.

use hip_bridge::memory_effects::{self, MemoryEffects};
use hipfire_arch_inkling2::decode_replay::{pm4_dev_opt_in, Pm4Slot, SlotOwner};
use hipfire_arch_inkling2::window_replay::{
    fresh_window_generation, FailStage, PrebodyDecline, WindowExecOutcome, WindowKey, WindowKind,
    WindowOwner, WindowProof,
};
use rdna_compute::replay::{ReplayQuiescence, ReplayState};
use rdna_compute::{DType, Gpu, GpuTensor};
use std::cell::Cell;

#[path = "verify_window_hw.rs"]
#[allow(dead_code)]
mod vw;

/// Elements per repetition, repetitions, cache slots; dispatches per window.
const N: usize = 256;
const R: usize = 6;
const S: usize = 64;
const NODES: usize = 4 * R;

fn det(n: usize, salt: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 37 + salt * 101 + 13) % 997) as f32 / 500.0 - 1.0)
        .collect()
}

struct Bufs {
    a: GpuTensor,
    b: Vec<GpuTensor>,
    c: Vec<GpuTensor>,
    w: GpuTensor,
    pos: GpuTensor,
    slot: GpuTensor,
    cache: Vec<GpuTensor>,
}

fn bufs(gpu: &mut Gpu) -> Bufs {
    let a = gpu.upload_f32(&det(N, 1), &[N]).unwrap();
    let b = (0..R)
        .map(|r| gpu.upload_f32(&det(N, 10 + r), &[N]).unwrap())
        .collect();
    let c = (0..R)
        .map(|_| gpu.alloc_tensor(&[N], DType::F32).unwrap())
        .collect();
    let w = gpu
        .upload_f32(
            &det(N, 99).iter().map(|v| v + 1.5).collect::<Vec<_>>(),
            &[N],
        )
        .unwrap();
    let pos = gpu.alloc_tensor(&[1], DType::F32).unwrap();
    let slot = gpu.alloc_tensor(&[1], DType::F32).unwrap();
    let cache = (0..R)
        .map(|_| gpu.alloc_tensor(&[S * N], DType::F16).unwrap())
        .collect();
    Bufs {
        a,
        b,
        c,
        w,
        pos,
        slot,
        cache,
    }
}

/// Body variants. `Normal` is the capture-clean body; the others plant one
/// defect the executor must refuse (or fail) without losing the window.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Variant {
    Normal,
    /// A kernarg scalar equal to `200 + (P - 128)`: tracks the position.
    PosScalar,
    /// A kernarg scalar moving by twice the position delta.
    NonDeltaScalar,
    /// The second recording launches rmsnorm with another block size.
    ShapeAtRecord2,
    /// An extra dispatch inside the recorder window only (census mismatch).
    ExtraLaunchWhenRecording,
    /// A host-to-device copy inside the recorder window.
    HtodInBody,
    /// The body fails inside the recorder window.
    BodyErrRecording,
    /// The body fails on plain HIP.
    BodyErrEager,
    /// The stage fails.
    StageErr,
    /// The stage moves a shared scratch pointee (a stage that grew scratch).
    StageMovesScratch,
}

fn stage(gpu: &mut Gpu, b: &Bufs, pos: usize) -> Result<(), String> {
    let e = |x: hip_bridge::HipError| format!("{x:?}");
    gpu.upload_stream_ordered(&b.pos.buf, &(pos as i32).to_ne_bytes())
        .map_err(e)?;
    gpu.upload_stream_ordered(&b.slot.buf, &((pos % S) as i32).to_ne_bytes())
        .map_err(e)
}

fn body(gpu: &mut Gpu, b: &Bufs, v: Variant, pos: usize) -> Result<(), String> {
    let e = |x: hip_bridge::HipError| format!("{x:?}");
    let recording = gpu.replay.is_recording();
    if (v == Variant::BodyErrRecording && recording) || (v == Variant::BodyErrEager && !recording) {
        return Err("planted body failure".into());
    }
    for r in 0..R {
        if r == 0 {
            gpu.add_f32(&b.a, &b.b[0], &b.c[0]).map_err(e)?;
        } else {
            gpu.add_f32(&b.c[r - 1], &b.b[r], &b.c[r]).map_err(e)?;
        }
        gpu.rope_tail_yarn_interleaved_staged_buf(
            &b.c[r], &b.pos, &b.slot, N as i32, 64, 10000.0, 1.0, 0.0, 1.0, 0.0, 0.0,
        )
        .map_err(e)?;
        let n_norm = match (v, r) {
            (Variant::PosScalar, 0) => 200 + (pos as i32 - 128),
            (Variant::NonDeltaScalar, 0) => 200 + 2 * (pos as i32 - 128),
            (Variant::ShapeAtRecord2, 0) if recording && pos >= 132 => 100,
            _ => N as i32,
        };
        gpu.rmsnorm_f32_staged_buf(&b.c[r], &b.w, &b.slot, n_norm, 1e-6)
            .map_err(e)?;
        gpu.cast_f32_to_f16_at_slot_buf(&b.c[r], &b.cache[r], &b.slot, N as i32)
            .map_err(e)?;
    }
    if recording {
        match v {
            Variant::ExtraLaunchWhenRecording => {
                gpu.add_f32(&b.a, &b.b[0], &b.c[0]).map_err(e)?;
            }
            Variant::HtodInBody => {
                gpu.upload_stream_ordered(&b.pos.buf, &(pos as i32).to_ne_bytes())
                    .map_err(e)?;
            }
            _ => {}
        }
    }
    Ok(())
}

type Snap = Vec<Vec<u8>>;

fn snapshot(gpu: &Gpu, b: &Bufs) -> Snap {
    let mut s = vec![gpu.download_raw_bytes(&b.c[R - 1]).unwrap()];
    for c in &b.cache {
        s.push(gpu.download_raw_bytes(c).unwrap());
    }
    s
}

fn poison(gpu: &mut Gpu, b: &Bufs) {
    for c in &b.c {
        gpu.fill_f32(c, f32::NAN).unwrap();
    }
    let zeros = vec![0u8; S * N * 2];
    for c in &b.cache {
        gpu.memcpy_htod_auto(&c.buf, &zeros).unwrap();
    }
}

fn first_diff(a: &Snap, b: &Snap) -> Option<String> {
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        if let Some(o) = x.iter().zip(y).position(|(p, q)| p != q) {
            return Some(format!(
                "buffer {i} byte {o}: {:#04x} vs {:#04x}",
                x[o], y[o]
            ));
        }
    }
    None
}

struct Run {
    out: WindowExecOutcome,
    /// Memory effects of the whole executor call (stage included).
    fx: MemoryEffects,
    stage_calls: usize,
    body_calls: usize,
    snap: Snap,
}

struct Rig {
    gpu: Gpu,
    slot: Pm4Slot,
    key: WindowKey,
    b: Bufs,
}

impl Rig {
    fn new() -> Self {
        let mut gpu = Gpu::init().expect("gpu");
        assert!(
            pm4_dev_opt_in(&gpu),
            "run with HIPFIRE_REPLAY_BACKEND=redline HIPFIRE_REPLAY_TRANSPORT=pm4 on gfx1201 or gfx1100"
        );
        gpu.ensure_capture_stream().expect("owned stream");
        let b = bufs(&mut gpu);
        let mut slot = Pm4Slot::new(true, false);
        slot.window_mut().set_enabled(true);
        let key = WindowKey {
            load_generation: fresh_window_generation(),
            layout_epoch: 7,
            owner: WindowOwner::of(&gpu),
            schedule: 0x5c4e,
            capacity: 0xca9a,
            recipe: 0x4ec1,
            n: 8,
            sites_bits: 7,
            bucket: (129, 192),
            taps: false,
        };
        Self { gpu, slot, key, b }
    }

    fn run(&mut self, key: &WindowKey, pos: usize, v: Variant) -> Run {
        poison(&mut self.gpu, &self.b);
        let stage_calls = Cell::new(0usize);
        let body_calls = Cell::new(0usize);
        let b = &self.b;
        let fx0 = memory_effects::snapshot();
        let out = self.slot.execute_window8(
            &mut self.gpu,
            key,
            pos,
            |g| {
                stage_calls.set(stage_calls.get() + 1);
                if v == Variant::StageErr {
                    Err("planted stage failure".to_string())
                } else if v == Variant::StageMovesScratch {
                    let t = g
                        .alloc_tensor(&[2048], DType::F32)
                        .map_err(|e| format!("{e:?}"))?;
                    if let Some(old) = g.scratch.mq_x_rot.replace(t) {
                        g.hip.device_synchronize().map_err(|e| format!("{e:?}"))?;
                        g.free_tensor(old).map_err(|e| format!("{e:?}"))?;
                    }
                    stage(g, b, pos)
                } else {
                    stage(g, b, pos)
                }
            },
            |g| {
                body_calls.set(body_calls.get() + 1);
                body(g, b, v, pos)
            },
        );
        let fx = memory_effects::snapshot().since(fx0);
        let snap = snapshot(&self.gpu, &self.b);
        Run {
            out,
            fx,
            stage_calls: stage_calls.get(),
            body_calls: body_calls.get(),
            snap,
        }
    }

    /// The same window on plain HIP, outside the executor.
    fn reference(&mut self, pos: usize) -> Snap {
        poison(&mut self.gpu, &self.b);
        stage(&mut self.gpu, &self.b, pos).unwrap();
        body(&mut self.gpu, &self.b, Variant::Normal, pos).unwrap();
        self.gpu.hip.device_synchronize().unwrap();
        snapshot(&self.gpu, &self.b)
    }

    fn run_ok(&mut self, key: &WindowKey, pos: usize, want: WindowKind) -> Run {
        let r = self.run(key, pos, Variant::Normal);
        assert_eq!(
            r.out,
            WindowExecOutcome::Completed { kind: want },
            "pos {pos}"
        );
        assert_eq!(
            (r.stage_calls, r.body_calls),
            (1, usize::from(want != WindowKind::Hit))
        );
        let want_snap = self.reference(pos);
        if let Some(d) = first_diff(&r.snap, &want_snap) {
            panic!("pos {pos} ({want:?}): window vs plain HIP first differing buffer: {d}");
        }
        r
    }

    fn state(&self) -> ReplayState {
        self.gpu.replay.state()
    }

    fn stats(&self) -> hipfire_arch_inkling2::window_replay::WindowStats {
        self.slot.window().stats().clone()
    }
}

type Sig = Vec<(String, [u8; 32], [u32; 3], [u32; 3], u32, Vec<u8>)>;

fn recorded_sig(gpu: &Gpu) -> Sig {
    gpu.replay
        .recorded_launches()
        .iter()
        .map(|l| {
            (
                l.kernel.clone(),
                l.artifact.as_ref().expect("owning code object").id().0,
                l.grid,
                l.block,
                l.shared_mem,
                l.kernarg.clone(),
            )
        })
        .collect()
}

fn ledger_rows() -> Option<Vec<serde_json::Value>> {
    let path = std::env::var("HIPFIRE_REDLINE_LEDGER").ok()?;
    if path.is_empty() || path == "0" {
        return None;
    }
    let text = std::fs::read_to_string(&path).expect("ledger file");
    let pid = u64::from(std::process::id());
    Some(
        text.lines()
            .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
            .filter(|v| v["pid"].as_u64() == Some(pid))
            .collect(),
    )
}

/// The full lifecycle on one key, with the §8.2 equalities.
#[test]
#[ignore = "needs a gfx1201 or gfx1100 card with the redline PM4 transport"]
fn lifecycle_warm_record_hit() {
    let mut rig = Rig::new();
    let key = rig.key.clone();
    assert_eq!(rig.slot.owner(), SlotOwner::Idle);

    // Window 1: warm. Eager body, fixes the body-only census.
    let w = rig.run_ok(&key, 130, WindowKind::Warm);
    assert_eq!(
        (w.fx.launches as usize, w.fx.dtoh, w.fx.dtod, w.fx.memset),
        (NODES, 0, 0, 0)
    );
    assert_eq!(rig.stats().last_warm_launches as usize, NODES);
    assert_eq!(
        rig.slot.owner(),
        SlotOwner::Idle,
        "a warm window claims nothing"
    );
    assert_eq!(rig.state(), ReplayState::Armed);

    // Window 2: first recording (a real window; sample held, owner = this key).
    let r1 = rig.run_ok(&key, 131, WindowKind::Record);
    let rep = rig.slot.window().last_report().unwrap().clone();
    assert_eq!(rep.nodes, NODES);
    assert_eq!(rep.body_launches as usize, NODES);
    assert_eq!(
        (
            rep.body_effects.htod,
            rep.body_effects.dtoh,
            rep.body_effects.dtod,
            rep.body_effects.memset
        ),
        (0, 0, 0, 0),
        "no transfer inside the recorder bracket"
    );
    assert_eq!(r1.fx.launches as usize, NODES);
    assert_eq!(rig.slot.owner(), SlotOwner::Window8(key.clone()));
    assert!(!rig.slot.window().ready(), "one sample is not a tape");
    assert_eq!(rig.state(), ReplayState::Captured);
    assert_eq!(rig.gpu.replay.capture_summary().launch_count, NODES);
    let sig1 = recorded_sig(&rig.gpu);
    assert_eq!(sig1.len(), NODES);

    // Window 3: second recording at a larger P on the same key.
    let _r2 = rig.run_ok(&key, 132, WindowKind::Record);
    let rep = rig.slot.window().last_report().unwrap().clone();
    assert_eq!(rep.nodes, NODES);
    assert!(rep.tape_declined.is_none(), "{:?}", rep.tape_declined);
    assert!(rig.slot.window().ready());
    assert_eq!(rig.state(), ReplayState::Ready);
    let sig2 = recorded_sig(&rig.gpu);
    assert_eq!(sig1.len(), sig2.len());
    for (i, (x, y)) in sig1.iter().zip(&sig2).enumerate() {
        assert_eq!(x.0, y.0, "launch {i}: symbol");
        assert_eq!(x.1, y.1, "launch {i} {}: owning object", x.0);
        assert_eq!(x.2, y.2, "launch {i} {}: grid", x.0);
        assert_eq!(x.3, y.3, "launch {i} {}: block", x.0);
        assert_eq!(x.4, y.4, "launch {i} {}: LDS", x.0);
        assert_eq!(x.5, y.5, "launch {i} {}: padded kernarg bytes", x.0);
    }
    // warm HIP body launches == capture launch_count == retained body ==
    // prepared dispatches == nodes (all nonzero).
    let st = rig.stats();
    assert_eq!(st.last_warm_launches as usize, NODES);
    assert_eq!(rig.gpu.replay.capture_summary().launch_count, NODES);
    assert_eq!(rig.gpu.replay.retained_body_launches(), NODES);
    let ident = rig
        .gpu
        .replay
        .prepared_route_identity()
        .expect("prepared identity");
    assert_eq!(ident.dispatch_count, NODES);
    assert_eq!(st.nodes, NODES);
    assert_eq!(ident.queue_id, st.queue_id);
    assert_eq!(st.prepares, 1);
    assert_eq!(st.record_windows, 2);
    assert!(!rig.slot.window().recorded_symbols().is_empty());

    // Hits: one checked retired submit, zero HIP body launches, bit-exact.
    let mut hits = 0u64;
    for pos in [133usize, 134, 135, 150, 133, 190] {
        rig.gpu.replay.begin_replay_observation_window();
        let h = rig.run_ok(&key, pos, WindowKind::Hit);
        hits += 1;
        assert_eq!(h.fx.launches, 0, "pos {pos}: a hit issues no HIP launch");
        assert_eq!(
            (h.fx.htod, h.fx.dtoh, h.fx.dtod, h.fx.memset),
            (2, 0, 0, 0),
            "pos {pos}: only the two stage uploads"
        );
        let obs = rig.gpu.replay.replay_observation();
        assert_eq!(
            (obs.count, obs.first_position, obs.last_position, obs.failed),
            (1, Some(pos), Some(pos), false),
            "pos {pos}: exactly one retained submission observed at this P"
        );
        let rep = rig.slot.window().last_report().unwrap();
        assert_eq!(
            (rep.kind, rep.nodes, rep.body_launches),
            (WindowKind::Hit, NODES, 0)
        );
    }
    let st = rig.stats();
    assert_eq!(st.hits, hits);
    assert_eq!(
        st.dispatched_nodes,
        hits * NODES as u64,
        "dispatched nodes on hits"
    );
    assert_eq!(st.hit_hip_launches, 0);
    assert_eq!((st.misses, st.failures, st.tape_declines), (0, 0, 0));
    assert_eq!(rig.stats().warm_windows, 1);

    // Independent witness: the dispatch ledger.
    let sym: Vec<String> = sig2.iter().map(|s| s.0.clone()).collect();
    rig.slot.release(&mut rig.gpu).expect("release");
    assert_eq!(rig.slot.owner(), SlotOwner::Idle);
    assert_eq!(rig.state(), ReplayState::Armed);
    match ledger_rows() {
        None => eprintln!("ledger witness skipped: HIPFIRE_REDLINE_LEDGER is unset"),
        Some(rows) => {
            let progs: Vec<_> = rows.iter().filter(|r| r["kind"] == "program").collect();
            assert_eq!(progs.len(), 1, "one prepared program in this process");
            assert_eq!(progs[0]["dispatches"].as_u64(), Some(NODES as u64));
            let id = progs[0]["program"].as_u64().unwrap();
            let mut disp: Vec<_> = rows
                .iter()
                .filter(|r| r["kind"] == "dispatch" && r["program"].as_u64() == Some(id))
                .collect();
            disp.sort_by_key(|r| r["index"].as_u64().unwrap());
            let order: Vec<String> = disp
                .iter()
                .map(|r| r["kernel"].as_str().unwrap().to_owned())
                .collect();
            assert_eq!(order, sym, "ledger dispatch order == recorded order");
            let summary = rows
                .iter()
                .find(|r| r["kind"] == "replay_summary" && r["program"].as_u64() == Some(id))
                .expect("replay_summary flushed at shutdown");
            assert_eq!(summary["replays"].as_u64(), Some(hits));
            eprintln!(
                "ledger witness: {} dispatches in order, {} replays -> {} kernel packets",
                order.len(),
                hits,
                hits * order.len() as u64
            );
        }
    }
    eprintln!(
        "lifecycle ok: warm 1, record 2, hits {hits}, nodes {NODES}, {} cmd dwords, queue {}",
        rig.stats().command_dwords,
        rig.stats().queue_id
    );
}

/// Any key or layout change is a miss: the held tape is released and a stale
/// IB is never replayed.
#[test]
#[ignore = "needs a gfx1201 or gfx1100 card with the redline PM4 transport"]
fn key_and_layout_change_is_a_miss() {
    let mut rig = Rig::new();
    let key = rig.key.clone();
    rig.run_ok(&key, 130, WindowKind::Warm);
    rig.run_ok(&key, 131, WindowKind::Record);
    // The same P again cannot be differenced: a real window on frozen HIP,
    // the sample stays.
    let same = rig.run_ok(&key, 131, WindowKind::Warm);
    assert_eq!(same.body_calls, 1);
    assert_eq!(rig.slot.owner(), SlotOwner::Window8(key.clone()));
    assert!(!rig.slot.window().ready());
    rig.run_ok(&key, 132, WindowKind::Record);
    assert!(rig.slot.window().ready());
    rig.run_ok(&key, 133, WindowKind::Hit);
    let base = rig.stats();
    let mut misses = base.misses;

    // (1) layout_epoch (the caller's arena fingerprint folded with the growth
    // epoch): never a hit; the census exists (no warm), two recordings re-prepare.
    let mut k2 = key.clone();
    k2.layout_epoch += 1;
    let r = rig.run_ok(&k2, 134, WindowKind::Record);
    assert_eq!(r.body_calls, 1);
    misses += 1;
    assert_eq!(rig.stats().misses, misses);
    assert_eq!(rig.slot.owner(), SlotOwner::Window8(k2.clone()));
    assert!(!rig.slot.window().ready());
    rig.run_ok(&k2, 135, WindowKind::Record);
    rig.run_ok(&k2, 136, WindowKind::Hit);
    // The old key is a miss again.
    let r = rig.run_ok(&key, 137, WindowKind::Record);
    assert_eq!(r.body_calls, 1);
    misses += 1;
    assert_eq!(rig.stats().misses, misses);
    rig.run_ok(&key, 138, WindowKind::Record);
    rig.run_ok(&key, 139, WindowKind::Hit);

    // (2) every census field: a different key never hits; it needs its own
    // warm window first (the census discriminates every admitted combination).
    let changes: Vec<(&str, WindowKey)> = vec![
        (
            "load_generation",
            WindowKey {
                load_generation: fresh_window_generation(),
                ..key.clone()
            },
        ),
        (
            "schedule",
            WindowKey {
                schedule: key.schedule + 1,
                ..key.clone()
            },
        ),
        (
            "capacity",
            WindowKey {
                capacity: key.capacity + 1,
                ..key.clone()
            },
        ),
        (
            "recipe",
            WindowKey {
                recipe: key.recipe + 1,
                ..key.clone()
            },
        ),
        (
            "sites_bits",
            WindowKey {
                sites_bits: 1,
                ..key.clone()
            },
        ),
        (
            "bucket",
            WindowKey {
                bucket: (193, 2048),
                ..key.clone()
            },
        ),
        (
            "taps",
            WindowKey {
                taps: true,
                ..key.clone()
            },
        ),
    ];
    for (i, (what, k)) in changes.iter().enumerate() {
        // Re-establish the original tape first so each change is a change
        // against a Ready tape.
        let pos = 200 + 10 * i;
        let r = rig.run(&key, pos, Variant::Normal);
        assert!(
            matches!(r.out, WindowExecOutcome::Completed { .. }),
            "{what}: {:?}",
            r.out
        );
        let before = rig.stats();
        let r = rig.run(k, pos + 1, Variant::Normal);
        assert_eq!(
            r.out,
            WindowExecOutcome::Completed {
                kind: WindowKind::Warm
            },
            "{what}: a changed key is a new census identity: warm first, never a hit"
        );
        assert_eq!(r.body_calls, 1, "{what}");
        let after = rig.stats();
        assert_eq!(after.hits, before.hits, "{what}");
    }

    // (3) a width other than eight and a foreign owner decline before any effect.
    let mut k = key.clone();
    k.n = 4;
    let r = rig.run(&k, 300, Variant::Normal);
    assert_eq!(
        r.out,
        WindowExecOutcome::PrebodyDecline(PrebodyDecline::Width(4))
    );
    assert_eq!((r.stage_calls, r.body_calls), (0, 0));
    let mut k = key.clone();
    k.owner.queue ^= 0x10;
    let r = rig.run(&k, 300, Variant::Normal);
    assert_eq!(
        r.out,
        WindowExecOutcome::PrebodyDecline(PrebodyDecline::OwnerMismatch)
    );
    assert_eq!((r.stage_calls, r.body_calls), (0, 0));

    // (4) the Gpu-side layout (a shared scratch pointer moved): the held tape
    // can no longer be replayed.
    rig.gpu.hip.device_synchronize().unwrap();
    let mut pos = 400;
    rig.run(&key, pos, Variant::Normal);
    pos += 1;
    rig.run(&key, pos, Variant::Normal);
    pos += 1;
    rig.run(&key, pos, Variant::Normal);
    pos += 1;
    // Ready under `key` now (warm exists; recordings may already be held).
    let mut tries = 0;
    while !rig.slot.window().ready() {
        pos += 1;
        tries += 1;
        assert!(tries < 6, "never prepared");
        rig.run(&key, pos, Variant::Normal);
    }
    pos += 1;
    rig.run_ok(&key, pos, WindowKind::Hit);
    let before = rig.stats();
    let moved = rig.gpu.alloc_tensor(&[1024], DType::F32).unwrap();
    let old = rig.gpu.scratch.mq_x_rot.replace(moved);
    pos += 1;
    let r = rig.run(&key, pos, Variant::Normal);
    assert_ne!(
        r.out,
        WindowExecOutcome::Completed {
            kind: WindowKind::Hit
        },
        "a moved scratch pointee must never replay a stale IB"
    );
    assert_eq!(rig.stats().misses, before.misses + 1);
    assert_eq!(r.body_calls, 1, "the miss ran the body once on HIP");
    let moved = std::mem::replace(&mut rig.gpu.scratch.mq_x_rot, old);
    if let Some(t) = moved {
        rig.gpu.free_tensor(t).unwrap();
    }
    // (5) a stage that moves shared scratch AFTER the entry check: the tape is
    // re-evaluated immediately before the submit, so it is released and the
    // window runs on HIP (a real window, never a stale IB).
    while !rig.slot.window().ready() {
        pos += 1;
        rig.run(&key, pos, Variant::Normal);
    }
    pos += 1;
    rig.run_ok(&key, pos, WindowKind::Hit);
    let before = rig.stats();
    pos += 1;
    let r = rig.run(&key, pos, Variant::StageMovesScratch);
    assert_eq!(
        r.out,
        WindowExecOutcome::Completed {
            kind: WindowKind::Warm
        },
        "late miss"
    );
    assert_eq!((r.stage_calls, r.body_calls), (1, 1));
    assert_eq!(rig.stats().misses, before.misses + 1);
    assert_eq!(rig.stats().hits, before.hits);
    assert_eq!(rig.slot.owner(), SlotOwner::Idle);
    let want = rig.reference(pos);
    assert!(
        first_diff(&r.snap, &want).is_none(),
        "the late-miss window is a real window"
    );
    rig.slot.release(&mut rig.gpu).expect("release");
    eprintln!("key/layout miss matrix ok: {} misses", rig.stats().misses);
}

/// A recording that does not qualify only declines the tape after a successful
/// body: the window completes once, the recipe goes sticky, and the next
/// window is a clean pre-body decline (never re-forwarded).
#[test]
#[ignore = "needs a gfx1201 or gfx1100 card with the redline PM4 transport"]
fn dynamic_bindings_and_census_refusals() {
    // (variant, the recording that declines the tape, expects a dynamic-binding
    // refusal, the reason's text). A defect visible against the census (an extra
    // dispatch, a transfer in the bracket) declines at the first recording; one
    // visible only against the first recording declines at the second.
    let cases: [(Variant, usize, bool, &str); 5] = [
        (Variant::PosScalar, 2, true, "position-tracking kernarg"),
        (Variant::NonDeltaScalar, 2, true, "kernargs differ"),
        (Variant::ShapeAtRecord2, 2, false, "differ in symbol"),
        (
            Variant::ExtraLaunchWhenRecording,
            1,
            false,
            "capture census",
        ),
        (Variant::HtodInBody, 1, false, "transfer-free"),
    ];
    for (v, at, dynamic, needle) in cases {
        let mut rig = Rig::new();
        let key = rig.key.clone();
        let w = rig.run(&key, 130, Variant::Normal);
        assert_eq!(
            w.out,
            WindowExecOutcome::Completed {
                kind: WindowKind::Warm
            }
        );
        let n_before = rig.stats();
        let r1 = rig.run(&key, 131, v);
        assert_eq!(
            r1.out,
            WindowExecOutcome::Completed {
                kind: WindowKind::Record
            },
            "{v:?}"
        );
        assert_eq!(r1.body_calls, 1, "{v:?}: the body ran once");
        if at == 2 {
            assert_eq!(
                rig.stats().tape_declines,
                n_before.tape_declines,
                "{v:?}: one sample is fine"
            );
            let r2 = rig.run(&key, 132, v);
            assert_eq!(
                r2.out,
                WindowExecOutcome::Completed {
                    kind: WindowKind::Record
                },
                "{v:?}"
            );
            assert_eq!(r2.body_calls, 1, "{v:?}: the body ran once");
        }
        let st = rig.stats();
        assert_eq!(
            st.record_windows,
            n_before.record_windows + at as u64,
            "{v:?}"
        );
        assert_eq!(st.tape_declines, n_before.tape_declines + 1, "{v:?}");
        assert_eq!(
            st.dynamic_binding_refusals,
            n_before.dynamic_binding_refusals + u64::from(dynamic),
            "{v:?}"
        );
        let why = rig
            .slot
            .window()
            .declined(&key)
            .expect("sticky decline")
            .to_owned();
        assert!(why.contains(needle), "{v:?}: {why}");
        assert!(!rig.slot.window().ready(), "{v:?}");
        assert_eq!(
            rig.slot.owner(),
            SlotOwner::Idle,
            "{v:?}: the controller is re-armed"
        );
        assert_eq!(rig.state(), ReplayState::Armed, "{v:?}");
        // Sticky: the next window never reaches stage or body.
        let r3 = rig.run(&key, 133, Variant::Normal);
        assert!(
            matches!(
                r3.out,
                WindowExecOutcome::PrebodyDecline(PrebodyDecline::Sticky(_))
            ),
            "{v:?}: {:?}",
            r3.out
        );
        assert_eq!((r3.stage_calls, r3.body_calls), (0, 0), "{v:?}");
        eprintln!("{v:?}: declined after a successful body ({why})");
    }
}

/// Failure classes: proven retirement -> Proven (restore-capable NeedsReset);
/// unproven -> Unproven (Quarantined, no further effect), and no body ever runs
/// again for a failed ticket.
#[cfg(feature = "lab")]
#[test]
#[ignore = "needs a gfx1201 or gfx1100 card with the redline PM4 transport"]
fn failures_are_classed_and_never_retried() {
    // (a) stage failure on a warm window, (b) eager body failure.
    {
        let mut rig = Rig::new();
        let key = rig.key.clone();
        let r = rig.run(&key, 130, Variant::StageErr);
        match &r.out {
            WindowExecOutcome::Failed(f) => {
                assert_eq!((f.proof, f.stage), (WindowProof::Proven, FailStage::Stage));
                assert_eq!(
                    f.health(),
                    hipfire_arch_inkling2::gpu::DecodeHealth::NeedsReset
                );
            }
            o => panic!("{o:?}"),
        }
        assert_eq!(
            (r.stage_calls, r.body_calls),
            (1, 0),
            "a failed stage never runs the body"
        );
        assert_eq!(rig.stats().failures, 1);
        let r = rig.run(&key, 130, Variant::BodyErrEager);
        match &r.out {
            WindowExecOutcome::Failed(f) => {
                assert_eq!((f.proof, f.stage), (WindowProof::Proven, FailStage::Body));
            }
            o => panic!("{o:?}"),
        }
        assert_eq!((r.stage_calls, r.body_calls), (1, 1));
        assert!(!rig.slot.window().quarantined());
        // The warm census was not recorded by a failed window.
        assert_eq!(rig.stats().warm_windows, 0);
    }
    // (c) a body failing inside the recorder window re-arms the controller.
    {
        let mut rig = Rig::new();
        let key = rig.key.clone();
        rig.run_ok(&key, 130, WindowKind::Warm);
        let r = rig.run(&key, 131, Variant::BodyErrRecording);
        match &r.out {
            WindowExecOutcome::Failed(f) => {
                assert_eq!((f.proof, f.stage), (WindowProof::Proven, FailStage::Body));
            }
            o => panic!("{o:?}"),
        }
        assert_eq!(r.body_calls, 1);
        assert_eq!(rig.state(), ReplayState::Armed, "the recorder was closed");
        assert_eq!(rig.slot.owner(), SlotOwner::Idle);
        assert!(!rig.gpu.replay.is_recording());
    }
    // (d) a hit that fails after its stage with proven retirement.
    {
        let mut rig = Rig::new();
        let key = rig.key.clone();
        rig.run_ok(&key, 130, WindowKind::Warm);
        rig.run_ok(&key, 131, WindowKind::Record);
        rig.run_ok(&key, 132, WindowKind::Record);
        rig.run_ok(&key, 133, WindowKind::Hit);
        rig.slot
            .window_mut()
            .lab_plant_hit_fault(ReplayQuiescence::Proven);
        let r = rig.run(&key, 134, Variant::Normal);
        match &r.out {
            WindowExecOutcome::Failed(f) => {
                assert_eq!((f.proof, f.stage), (WindowProof::Proven, FailStage::Replay));
                assert_eq!(
                    f.health(),
                    hipfire_arch_inkling2::gpu::DecodeHealth::NeedsReset
                );
            }
            o => panic!("{o:?}"),
        }
        assert_eq!((r.stage_calls, r.body_calls), (1, 0), "never re-forwarded");
        assert!(!rig.slot.window().quarantined());
        assert_eq!(
            rig.state(),
            ReplayState::Fallback,
            "the controller is poisoned"
        );
        // No retry: the recipe is declined for this load generation, the next
        // call reaches neither stage nor body.
        let r = rig.run(&key, 134, Variant::Normal);
        assert!(
            matches!(
                r.out,
                WindowExecOutcome::PrebodyDecline(PrebodyDecline::Sticky(_))
            ),
            "{:?}",
            r.out
        );
        assert_eq!((r.stage_calls, r.body_calls), (0, 0));
        // Teardown still proves idle and re-arms.
        rig.slot
            .release(&mut rig.gpu)
            .expect("release after a proven failure");
        assert_eq!(rig.state(), ReplayState::Armed);
    }
}

/// Unproven retirement quarantines: no further stage, body or release effect.
/// Its own test (the Gpu's retained owners are quarantined: no later HIP call
/// of this process is legal).
#[cfg(feature = "lab")]
#[test]
#[ignore = "needs a gfx1201 or gfx1100 card with the redline PM4 transport"]
fn unproven_retirement_quarantines() {
    let mut rig = Rig::new();
    let key = rig.key.clone();
    rig.run_ok(&key, 130, WindowKind::Warm);
    rig.run_ok(&key, 131, WindowKind::Record);
    rig.run_ok(&key, 132, WindowKind::Record);
    rig.run_ok(&key, 133, WindowKind::Hit);
    rig.slot
        .window_mut()
        .lab_plant_hit_fault(ReplayQuiescence::Unknown);
    let stage_calls = Cell::new(0);
    let body_calls = Cell::new(0);
    let out = rig.slot.execute_window8(
        &mut rig.gpu,
        &key,
        134,
        |g| {
            stage_calls.set(stage_calls.get() + 1);
            stage(g, &rig.b, 134)
        },
        |g| {
            body_calls.set(body_calls.get() + 1);
            body(g, &rig.b, Variant::Normal, 134)
        },
    );
    match &out {
        WindowExecOutcome::Failed(f) => {
            assert_eq!(
                (f.proof, f.stage),
                (WindowProof::Unproven, FailStage::Replay)
            );
            assert_eq!(
                f.health(),
                hipfire_arch_inkling2::gpu::DecodeHealth::Quarantined
            );
        }
        o => panic!("{o:?}"),
    }
    assert_eq!((stage_calls.get(), body_calls.get()), (1, 0));
    assert!(rig.slot.window().quarantined());
    assert!(rig.slot.quarantined());
    // Every later window is refused before any effect, with no rollback class.
    let again = rig.slot.execute_window8(
        &mut rig.gpu,
        &key,
        135,
        |_g| -> Result<(), String> { panic!("stage after quarantine") },
        |_g| -> Result<(), String> { panic!("body after quarantine") },
    );
    match again {
        WindowExecOutcome::Failed(f) => {
            assert_eq!(
                (f.proof, f.stage),
                (WindowProof::Unproven, FailStage::Quarantined)
            );
        }
        o => panic!("{o:?}"),
    }
    // Nothing is freed or reused: leak the rig.
    std::mem::forget(rig);
}

/// Pre-body declines: the caller keeps a valid ticket and takes its eager engine.
#[test]
#[ignore = "needs a gfx1201 or gfx1100 card with the redline PM4 transport"]
fn preflight_declines_before_any_effect() {
    let mut rig = Rig::new();
    let key = rig.key.clone();
    fn decline(rig: &mut Rig, key: &WindowKey) -> WindowExecOutcome {
        rig.slot.execute_window8(
            &mut rig.gpu,
            key,
            130,
            |_g| -> Result<(), String> { panic!("stage reached after a pre-body decline") },
            |_g| -> Result<(), String> { panic!("body reached after a pre-body decline") },
        )
    }

    // Disabled (the default).
    rig.slot.window_mut().set_enabled(false);
    assert_eq!(
        decline(&mut rig, &key),
        WindowExecOutcome::PrebodyDecline(PrebodyDecline::Disabled)
    );
    rig.slot.window_mut().set_enabled(true);

    // A foreign graph capture is never joined or evicted.
    rig.gpu.graphs.capture_mode = true;
    let o = decline(&mut rig, &key);
    assert!(
        matches!(
            o,
            WindowExecOutcome::PrebodyDecline(PrebodyDecline::Foreign(_))
        ),
        "{o:?}"
    );
    rig.gpu.graphs.capture_mode = false;

    // A foreign recorder window.
    rig.gpu.replay.begin_capture().expect("begin");
    rig.gpu.replay.set_forward_eligible(true);
    let o = decline(&mut rig, &key);
    assert!(
        matches!(
            o,
            WindowExecOutcome::PrebodyDecline(PrebodyDecline::Foreign(_))
        ),
        "{o:?}"
    );
    let _ = rig.gpu.replay.finish_capture();
    // A closed foreign recording (Captured, not ours) is not evicted either.
    let o = decline(&mut rig, &key);
    assert!(
        matches!(
            o,
            WindowExecOutcome::PrebodyDecline(PrebodyDecline::Foreign(_))
        ),
        "{o:?}"
    );
    rig.gpu.replay.rearm_after_layout_growth();

    // The graph kill.
    let was = rig.gpu.flags.graph_ar;
    std::sync::Arc::make_mut(&mut rig.gpu.flags).graph_ar = false;
    assert_eq!(
        decline(&mut rig, &key),
        WindowExecOutcome::PrebodyDecline(PrebodyDecline::GraphKilled)
    );
    std::sync::Arc::make_mut(&mut rig.gpu.flags).graph_ar = was;

    // All declines left the slot idle; the first real window still warms.
    assert_eq!(rig.slot.owner(), SlotOwner::Idle);
    assert_eq!(rig.stats().prebody_declines, 5);
    rig.run_ok(&key, 130, WindowKind::Warm);
}

/// With the redline PM4 transport NOT selected the executor never takes part.
#[test]
#[ignore = "needs a gfx1201 or gfx1100 card WITHOUT the redline PM4 transport selected"]
fn not_pm4_declines() {
    let mut gpu = Gpu::init().expect("gpu");
    if pm4_dev_opt_in(&gpu) {
        eprintln!("skipped: run this test WITHOUT HIPFIRE_REPLAY_BACKEND=redline");
        return;
    }
    gpu.ensure_capture_stream().unwrap();
    let mut slot = Pm4Slot::new(true, false);
    slot.window_mut().set_enabled(true);
    let key = WindowKey {
        load_generation: fresh_window_generation(),
        layout_epoch: 1,
        owner: WindowOwner::of(&gpu),
        schedule: 1,
        capacity: 1,
        recipe: 1,
        n: 8,
        sites_bits: 7,
        bucket: (1, 2),
        taps: false,
    };
    let out = slot.execute_window8(
        &mut gpu,
        &key,
        130,
        |_g| -> Result<(), String> { panic!("stage") },
        |_g| -> Result<(), String> { panic!("body") },
    );
    assert!(
        matches!(
            out,
            WindowExecOutcome::PrebodyDecline(PrebodyDecline::NotPm4(_))
        ),
        "{out:?}"
    );
}

// ===========================================================================
// Model-backed: C1 <-> window handoff on one load.
// ===========================================================================

mod model {
    use super::*;
    use hipfire_arch_inkling2::arch_model::{Inkling2Bundle, Inkling2State};
    use hipfire_arch_inkling2::config::Inkling2Config;
    use hipfire_arch_inkling2::decode_replay::{recorded_tape_digest, Pm4Route};
    use hipfire_arch_inkling2::gpu::upload;
    use hipfire_arch_inkling2::weights::Inkling2Weights;
    use hipfire_arch_inkling2::{
        enable_window_tape, forward_plain_ar_gpu, forward_prefill_gpu, release_decode_graph,
        restore_decode_serve, serve_stats, take_decode_serve, Inkling2KvCodec, PrefillLogits,
        ServeRoute,
    };
    use hipfire_runtime::hfq::HfqFile;
    use sha2::{Digest, Sha256};

    pub(super) fn tokens(n: usize) -> Vec<u32> {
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

    /// The typed-XTS load with the KV codec named by `INKLING2_KV`. Unlike the
    /// frozen-eager oracles it does NOT require `HIPFIRE_GRAPH=0`: the served
    /// route (and the window tape's graph-kill rule) is the object under test.
    pub(super) fn load(gpu: &mut Gpu, max_seq: usize) -> Inkling2Bundle {
        let kv = Inkling2KvCodec::from_kv_mode(std::env::var("INKLING2_KV").ok().as_deref())
            .expect("INKLING2_KV");
        let art = std::env::var("INKLING2_MQ4").expect("set INKLING2_MQ4 to the typed-XTS .hfq");
        let hfq = HfqFile::open(std::path::Path::new(&art)).expect("open artifact");
        let cfg = Inkling2Config::from_metadata_json(&hfq.metadata_json).expect("config");
        let weights = Inkling2Weights::load(&hfq, &cfg).expect("weights");
        let (gw, gs) = upload(&weights, &cfg, gpu, max_seq, kv).expect("upload");
        Inkling2Bundle {
            config: cfg,
            weights,
            state: Inkling2State { seq_pos: 0 },
            eos_tok: 200006,
            gpu_weights: Some(gw),
            gpu_state: Some(gs),
        }
    }

    pub(super) fn reset(b: &mut Inkling2Bundle, gpu: &mut Gpu) {
        b.state.seq_pos = 0;
        b.gpu_state
            .as_mut()
            .unwrap()
            .reset_session_state(gpu)
            .expect("reset");
    }

    pub(super) fn prefill(b: &mut Inkling2Bundle, gpu: &mut Gpu, toks: &[u32]) {
        forward_prefill_gpu(b, gpu, toks, 0, PrefillLogits::None).expect("prefill");
    }

    fn sha(v: &[f32]) -> String {
        // SAFETY: f32 has no padding.
        let bytes = unsafe {
            std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v))
        };
        format!("{:x}", Sha256::digest(bytes))
    }

    struct C1Facts {
        digest: String,
        dispatches: usize,
        packets: Option<usize>,
        dwords: Option<u32>,
    }

    fn c1_facts(gpu: &Gpu) -> C1Facts {
        let id = gpu
            .replay
            .prepared_route_identity()
            .expect("a prepared C1 tape");
        C1Facts {
            digest: recorded_tape_digest(gpu),
            dispatches: id.dispatch_count,
            packets: id.packet_count,
            dwords: id.command_dwords,
        }
    }

    fn step(b: &mut Inkling2Bundle, gpu: &mut Gpu, toks: &[u32], p: usize) -> String {
        let mut l = Vec::new();
        forward_plain_ar_gpu(b, gpu, toks[p], p, &mut l)
            .unwrap_or_else(|e| panic!("step {p}: {e}"));
        sha(&l)
    }

    /// One window through the load's serving state.
    fn window(
        b: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        bufs: &Bufs,
        key: &WindowKey,
        pos: usize,
        want: WindowKind,
    ) {
        let mut serve = take_decode_serve(b).expect("gpu state");
        poison(gpu, bufs);
        let out = serve.execute_window8(
            gpu,
            key,
            pos,
            |g| stage(g, bufs, pos),
            |g| body(g, bufs, Variant::Normal, pos),
        );
        let got = snapshot(gpu, bufs);
        restore_decode_serve(b, serve);
        assert_eq!(
            out,
            WindowExecOutcome::Completed { kind: want },
            "window pos {pos}"
        );
        poison(gpu, bufs);
        stage(gpu, bufs, pos).unwrap();
        body(gpu, bufs, Variant::Normal, pos).unwrap();
        gpu.hip.device_synchronize().unwrap();
        if let Some(d) = first_diff(&got, &snapshot(gpu, bufs)) {
            panic!("window pos {pos} ({want:?}) vs plain HIP: {d}");
        }
    }

    #[test]
    #[ignore = "needs the typed-XTS artifact on a gfx1201 or gfx1100 card with the redline PM4 transport"]
    pub fn handoff_c1_window_both_ways() {
        let mut gpu = Gpu::init().expect("gpu");
        assert!(pm4_dev_opt_in(&gpu), "select the redline PM4 transport");
        assert!(
            gpu.flags.graph_ar && gpu.flags.graph_forward != Some(false),
            "the served route needs the graph kill NOT set (no HIPFIRE_GRAPH=0)"
        );
        let max_seq = 400;
        let mut b = load(&mut gpu, max_seq);
        let toks = tokens(max_seq + 16);
        let last = 146;

        // Arm A: the incumbent C1 route, window option never enabled.
        reset(&mut b, &mut gpu);
        prefill(&mut b, &mut gpu, &toks[..130]);
        let mut want: Vec<String> = Vec::new();
        let mut facts_a = None;
        for p in 130..=last {
            want.push(step(&mut b, &mut gpu, &toks, p));
            if p == 131 {
                facts_a = Some(c1_facts(&gpu));
            }
        }
        let facts_a = facts_a.unwrap();
        let sa = serve_stats(&b).unwrap();
        assert_eq!(
            sa.window.warm_windows + sa.window.record_windows + sa.window.hits,
            0
        );
        assert_eq!(sa.pm4_owner, SlotOwner::C1);
        assert!(sa.counts.pm4_replays > 0);
        assert!(b.gpu_state.as_ref().unwrap().decode_serve.is_some());
        assert!(release_decode_graph(&mut b, &mut gpu), "release (A)");

        // Arm B: the same steps with the window tape interleaved.
        reset(&mut b, &mut gpu);
        prefill(&mut b, &mut gpu, &toks[..130]);
        gpu.ensure_capture_stream().expect("owned stream");
        enable_window_tape(&mut b, &gpu).expect("admitted load");
        let bufs = bufs(&mut gpu);
        let key = WindowKey {
            load_generation: fresh_window_generation(),
            layout_epoch: 1,
            owner: WindowOwner::of(&gpu),
            schedule: 0x5c4e,
            capacity: 0xca9a,
            recipe: 0x4ec1,
            n: 8,
            sites_bits: 7,
            bucket: (129, 192),
            taps: false,
        };
        let mut got: Vec<String> = Vec::new();
        let check = |got: &Vec<String>, p: usize| {
            assert_eq!(
                got[p - 130],
                want[p - 130],
                "C1 logits at pos {p} changed by the window tape"
            );
        };
        for p in 130..=133 {
            got.push(step(&mut b, &mut gpu, &toks, p));
            check(&got, p);
        }
        assert_eq!(serve_stats(&b).unwrap().pm4_owner, SlotOwner::C1);

        // C1 -> window: a warm window claims nothing; the first recording
        // hands the controller over (C1 identity cleared first).
        window(&mut b, &mut gpu, &bufs, &key, 200, WindowKind::Warm);
        assert_eq!(serve_stats(&b).unwrap().pm4_owner, SlotOwner::C1);
        window(&mut b, &mut gpu, &bufs, &key, 201, WindowKind::Record);
        let s = serve_stats(&b).unwrap();
        assert_eq!(s.pm4_owner, SlotOwner::Window8(key.clone()));
        assert!(
            b.gpu_state
                .as_ref()
                .unwrap()
                .decode_serve
                .as_ref()
                .unwrap()
                .pm4_active_key()
                .is_none(),
            "the C1 accessor stays C1-only"
        );
        assert_eq!(s.window.handoffs_in, 1);
        window(&mut b, &mut gpu, &bufs, &key, 202, WindowKind::Record);
        window(&mut b, &mut gpu, &bufs, &key, 203, WindowKind::Hit);
        assert!(serve_stats(&b).unwrap().window.hits >= 1);

        // window -> C1: the next served step proves the queue idle, re-arms,
        // and re-records the one-row tape (warmed: no second warm token).
        let pm4_rec0 = serve_stats(&b).unwrap().counts.pm4_record_steps;
        for p in 134..=136 {
            got.push(step(&mut b, &mut gpu, &toks, p));
            check(&got, p);
            if p == 134 {
                let s = serve_stats(&b).unwrap();
                assert_eq!(s.pm4_owner, SlotOwner::C1);
                assert_eq!(s.window.handoffs_out, 1);
                assert_eq!(
                    s.counts.pm4_record_steps,
                    pm4_rec0 + 1,
                    "C1 re-recorded after the handoff"
                );
                assert_eq!(s.last_route, Some(ServeRoute::Pm4(Pm4Route::Recorded)));
                let f = c1_facts(&gpu);
                assert_eq!(
                    f.digest, facts_a.digest,
                    "C1 tape digest unchanged by the handoff"
                );
                assert_eq!(
                    (f.dispatches, f.packets, f.dwords),
                    (facts_a.dispatches, facts_a.packets, facts_a.dwords),
                    "C1 prepared IB shape unchanged by the handoff"
                );
            }
        }
        // C1 -> window again (window census persists: no second warm).
        window(&mut b, &mut gpu, &bufs, &key, 210, WindowKind::Record);
        assert_eq!(serve_stats(&b).unwrap().window.handoffs_in, 2);
        window(&mut b, &mut gpu, &bufs, &key, 211, WindowKind::Record);
        window(&mut b, &mut gpu, &bufs, &key, 212, WindowKind::Hit);
        window(&mut b, &mut gpu, &bufs, &key, 213, WindowKind::Hit);
        for p in 137..=140 {
            got.push(step(&mut b, &mut gpu, &toks, p));
            check(&got, p);
        }
        let f = c1_facts(&gpu);
        assert_eq!(f.digest, facts_a.digest);
        assert_eq!(f.dispatches, facts_a.dispatches);

        // A session reset invalidates a calibration sample: the sample is
        // dropped (never differenced against the new session), the tape later
        // re-prepares from two fresh recordings.
        window(&mut b, &mut gpu, &bufs, &key, 220, WindowKind::Record);
        assert_eq!(
            serve_stats(&b).unwrap().pm4_owner,
            SlotOwner::Window8(key.clone())
        );
        let releases = serve_stats(&b).unwrap().window.releases;
        reset(&mut b, &mut gpu);
        window(&mut b, &mut gpu, &bufs, &key, 221, WindowKind::Record);
        let s = serve_stats(&b).unwrap();
        assert_eq!(
            s.window.releases,
            releases + 1,
            "the stale sample was released"
        );
        assert!(s.window.prepares >= 2);
        window(&mut b, &mut gpu, &bufs, &key, 222, WindowKind::Record);
        window(&mut b, &mut gpu, &bufs, &key, 223, WindowKind::Hit);
        let hits = serve_stats(&b).unwrap().window.hits;

        // Teardown proves idle and clears whichever owner holds the slot.
        assert!(release_decode_graph(&mut b, &mut gpu));
        assert_eq!(gpu.replay.state(), ReplayState::Armed);
        eprintln!(
            "handoff ok: C1 logits equal at every pos 130..={last} across {} window hits and two handovers each way; C1 digest {}",
            hits, &facts_a.digest[..16]
        );
        let _ = want.len();
    }
}

// ===========================================================================
// The real frozen body (slice 1A's `enqueue_window_body`) through the executor.
// ===========================================================================

mod real {
    use super::model::{load, prefill, reset, tokens};
    use super::*;
    use hipfire_arch_inkling2::arch_model::Inkling2Bundle;
    use hipfire_arch_inkling2::dspark_body::TAP_ROW;
    use hipfire_arch_inkling2::gpu_prefill::head_faults;
    use hipfire_arch_inkling2::gpu_prefill::{
        enqueue_window_body, plan_window8, stage_window8, window_picks_postlude, WindowArena8,
        WindowDense, WindowPlan8, WindowSites,
    };
    use hipfire_arch_inkling2::spec_target::verify_window::WindowFault;
    use hipfire_arch_inkling2::spec_target::verify_window::{
        HeadOut, TapeOutcome, VerifyWindow, WindowRoute,
    };
    use hipfire_arch_inkling2::{
        enable_window_tape, release_decode_graph, restore_decode_serve, take_decode_serve,
        window_stats, DecodeServe,
    };
    use rdna_compute::inkling2_attention_window::{
        WINDOW_ATTN8_FAULT, WINDOW_FAULT_LIVE_READ_FROM_P, WINDOW_FAULT_MERGE_PADDED,
        WINDOW_FAULT_STAGE_READ_BELOW_P, WINDOW_FAULT_STORE_BEFORE_PARTIAL,
    };
    use std::cell::RefCell;
    use std::sync::atomic::Ordering;
    use vw::{bits_diff, poison_window_latent, restore, snap, MAX_SEQ, ROWS};

    /// Everything one window leaves behind (before any verdict).
    struct Probe {
        logits: Vec<Vec<f32>>,
        taps: Vec<f32>,
        picks: Vec<u32>,
        conv: Vec<Vec<u8>>,
        /// `[visit][plane]` full plane bytes (empty unless `deep`).
        planes: Vec<Vec<Vec<u8>>>,
        bank: Vec<u8>,
    }

    fn collect(
        b: &Inkling2Bundle,
        gpu: &mut Gpu,
        win: &VerifyWindow,
        arena: &WindowArena8,
        taps_on: bool,
        deep: bool,
    ) -> Probe {
        // The postlude and every read run only after the window retired.
        window_picks_postlude(gpu, &b.config, arena).expect("postlude");
        let picks = arena.head().read_picks(gpu, ROWS).expect("picks");
        let mut logits = Vec::new();
        for i in 0..ROWS {
            let mut row = Vec::new();
            arena.head().read_row(gpu, i, &mut row).expect("row");
            logits.push(row);
        }
        let taps = if taps_on {
            let mut t = gpu.download_f32(arena.taps()).expect("taps");
            t.truncate(ROWS * TAP_ROW);
            t
        } else {
            Vec::new()
        };
        let gs = b.gpu_state.as_ref().unwrap();
        let conv = gs
            .conv
            .iter()
            .map(|c| gpu.download_raw_bytes(c).expect("conv"))
            .collect();
        let planes = if deep {
            (0..gs.conv.len())
                .map(|v| {
                    vw::planes(b, v)
                        .into_iter()
                        .map(|p| gpu.download_raw_bytes(p).expect("plane"))
                        .collect()
                })
                .collect()
        } else {
            Vec::new()
        };
        let bank = gpu.download_raw_bytes(win.journal_bank()).expect("bank");
        Probe {
            logits,
            taps,
            picks,
            conv,
            planes,
            bank,
        }
    }

    fn probe_diff(want: &Probe, got: &Probe) -> Option<String> {
        for (i, (a, b)) in want.logits.iter().zip(&got.logits).enumerate() {
            if let Some(d) = bits_diff(a, b) {
                return Some(format!("row {i} logits: {d}"));
            }
        }
        if let Some(d) = bits_diff(&want.taps, &got.taps) {
            return Some(format!("taps: {d}"));
        }
        if want.picks != got.picks {
            return Some(format!("picks {:?} vs {:?}", want.picks, got.picks));
        }
        for (v, (a, b)) in want.conv.iter().zip(&got.conv).enumerate() {
            if let Some(o) = a.iter().zip(b).position(|(x, y)| x != y) {
                return Some(format!("visit {v} conv history byte {o}"));
            }
        }
        for (v, (a, b)) in want.planes.iter().zip(&got.planes).enumerate() {
            for (pl, (x, y)) in a.iter().zip(b).enumerate() {
                if let Some(o) = x.iter().zip(y).position(|(p, q)| p != q) {
                    return Some(format!("visit {v} plane {pl} byte {o}"));
                }
            }
        }
        want.bank
            .iter()
            .zip(&got.bank)
            .position(|(x, y)| x != y)
            .map(|o| format!("journal bank byte {o}"))
    }

    fn key_of(arena: &WindowArena8, plan: &WindowPlan8, gpu: &Gpu) -> WindowKey {
        let k = plan.key;
        WindowKey {
            load_generation: arena.generation(),
            layout_epoch: arena.layout_fingerprint(),
            owner: WindowOwner::of(gpu),
            schedule: k.schedule,
            capacity: k.capacity,
            recipe: k.recipe,
            n: k.n,
            sites_bits: k.sites_bits,
            bucket: (k.bucket_lo, k.bucket_hi),
            taps: k.taps,
        }
    }

    /// The same window on plain HIP, outside the executor (frozen body, eager).
    #[allow(clippy::too_many_arguments)]
    fn run_ref(
        b: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        win: &mut VerifyWindow,
        s: &vw::Snap,
        p: usize,
        ids: &[u32],
        taps_on: bool,
        deep: bool,
    ) -> Probe {
        restore(b, gpu, s);
        win.poison(gpu, 0x5a).expect("poison");
        poison_window_latent(win, gpu, 3);
        let t = win.prepare(b, gpu, p, ids).expect("prepare");
        let mut arena = win.lend_frozen_arena().expect("arena");
        let probe = {
            let gw = b.gpu_weights.as_ref().unwrap();
            let gs = b.gpu_state.as_ref().unwrap();
            let plan = plan_window8(&arena, gs, p, taps_on).expect("plan");
            stage_window8(gpu, gw, &mut arena, &plan, ids).expect("stage");
            enqueue_window_body(gpu, &b.config, gw, gs, &arena, &plan, &win.window_journal())
                .expect("body");
            gpu.hip.device_synchronize().unwrap();
            collect(b, gpu, win, &arena, taps_on, deep)
        };
        win.return_frozen_arena(arena);
        win.abort(b, gpu, &t).expect("abort");
        probe
    }

    /// The window through the executor. `Err` is a non-completed outcome.
    #[allow(clippy::too_many_arguments)]
    fn run_cand(
        b: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        win: &mut VerifyWindow,
        serve: &mut DecodeServe,
        s: &vw::Snap,
        p: usize,
        ids: &[u32],
        taps_on: bool,
        deep: bool,
    ) -> (WindowExecOutcome, MemoryEffects, Option<Probe>) {
        restore(b, gpu, s);
        // The journal bank beyond the Raw8 payload is unwritten by design: both
        // arms poison it alike (only the arena's latent scratch differs by salt).
        win.poison(gpu, 0x5a).expect("poison");
        poison_window_latent(win, gpu, 7);
        let t = win.prepare(b, gpu, p, ids).expect("prepare");
        let arena = win.lend_frozen_arena().expect("arena");
        let (out, fx, probe, arena) = {
            let gw = b.gpu_weights.as_ref().unwrap();
            let gs = b.gpu_state.as_ref().unwrap();
            arena
                .check_binding(gw, gs, win.journal_bank())
                .expect("binding");
            let plan = plan_window8(&arena, gs, p, taps_on).expect("plan");
            let key = key_of(&arena, &plan, gpu);
            let cell = RefCell::new(arena);
            let fx0 = memory_effects::snapshot();
            let out = serve.execute_window8(
                gpu,
                &key,
                p,
                |g| stage_window8(g, gw, &mut cell.borrow_mut(), &plan, ids),
                |g| {
                    enqueue_window_body(
                        g,
                        &b.config,
                        gw,
                        gs,
                        &cell.borrow(),
                        &plan,
                        &win.window_journal(),
                    )
                },
            );
            let fx = memory_effects::snapshot().since(fx0);
            let arena = cell.into_inner();
            let probe = matches!(out, WindowExecOutcome::Completed { .. })
                .then(|| collect(b, gpu, win, &arena, taps_on, deep));
            (out, fx, probe, arena)
        };
        win.return_frozen_arena(arena);
        win.abort(b, gpu, &t).expect("abort");
        (out, fx, probe)
    }

    /// Warm, two recordings, hits on the real eight-row body; every window's
    /// outputs equal the same window on plain HIP bit for bit (all logit rows,
    /// the four taps, the picks, every conv history, every K/V plane on the deep
    /// windows, the Raw8 journal bank); then a bucket change and a tap-flag
    /// change are misses with their own census.
    #[test]
    #[ignore = "needs the typed-XTS artifact on a gfx1201 card with the redline PM4 transport"]
    pub fn real_body_through_the_executor() {
        let mut gpu = Gpu::init().expect("gpu");
        assert!(
            gpu.arch_caps.is_gfx1201(),
            "the frozen body is gfx1201 only"
        );
        assert!(pm4_dev_opt_in(&gpu), "select the redline PM4 transport");
        let mut b = load(&mut gpu, MAX_SEQ);
        let toks = tokens(MAX_SEQ + 64);
        // The PM tile by default (the test-only recording of the PeaceMaker object);
        // `INKLING2_WINDOW_FROZEN=hipcc` runs the shipped recipe, the hipcc dense tile.
        let dense = vw::frozen_mode().unwrap_or(WindowDense::PmTile);
        // A longer prefill grows the shared scratch (it moves baked pointers, so the
        // growth epoch rightly changes the key). Grow it to the longest entry of
        // this scenario first; the per-window re-prefills below then never grow it.
        reset(&mut b, &mut gpu);
        prefill(&mut b, &mut gpu, &toks[..200]);
        let mut win = VerifyWindow::new(&b, &mut gpu, ROWS).expect("window");
        win.set_sites(Some(WindowSites::parse("all").unwrap()));
        win.enable_frozen(&b, &mut gpu, dense)
            .expect("enable frozen");
        gpu.ensure_capture_stream().expect("owned stream");
        enable_window_tape(&mut b, &gpu).expect("admitted load");
        let mut serve = take_decode_serve(&mut b).expect("gpu state");

        // (P, tap flag, expected kind, deep compare)
        let seq: [(usize, bool, WindowKind, bool); 15] = [
            (130, false, WindowKind::Warm, false),
            (131, false, WindowKind::Record, false),
            (133, false, WindowKind::Record, true),
            (135, false, WindowKind::Hit, true),
            (140, false, WindowKind::Hit, false),
            (150, false, WindowKind::Hit, true),
            // another end bucket ([193, 2048]): its own census, then a hit
            (190, false, WindowKind::Warm, false),
            (191, false, WindowKind::Record, false),
            (193, false, WindowKind::Record, false),
            (195, false, WindowKind::Hit, true),
            // the tapped identity of the first bucket
            (136, true, WindowKind::Warm, false),
            (137, true, WindowKind::Record, false),
            (139, true, WindowKind::Record, false),
            (141, true, WindowKind::Hit, true),
            (146, true, WindowKind::Hit, false),
        ];
        let mut hits = 0u64;
        let mut dispatched = 0u64;
        let mut nodes = 0usize;
        for (p, taps_on, want, deep) in seq {
            reset(&mut b, &mut gpu);
            prefill(&mut b, &mut gpu, &toks[..p]);
            let s = snap(&b, &gpu);
            let ids: Vec<u32> = toks[p + 5..p + 5 + ROWS].to_vec();
            let reference = run_ref(&mut b, &mut gpu, &mut win, &s, p, &ids, taps_on, deep);
            let (out, fx, cand) = run_cand(
                &mut b, &mut gpu, &mut win, &mut serve, &s, p, &ids, taps_on, deep,
            );
            assert_eq!(
                out,
                WindowExecOutcome::Completed { kind: want },
                "P {p} taps {taps_on}"
            );
            let rep = serve.slot().window().last_report().unwrap().clone();
            assert_eq!(rep.kind, want);
            let st = serve.slot().window().stats().clone();
            match want {
                WindowKind::Warm => {
                    assert_eq!(rep.body_launches, st.last_warm_launches);
                    assert!(rep.body_launches > 0);
                    assert_eq!(
                        (
                            rep.body_effects.htod,
                            rep.body_effects.dtoh,
                            rep.body_effects.dtod,
                            rep.body_effects.memset
                        ),
                        (0, 0, 0, 0),
                        "the warm body is transfer-free"
                    );
                }
                WindowKind::Record => {
                    assert_eq!(rep.body_launches, st.last_warm_launches);
                    assert_eq!(
                        (
                            rep.body_effects.htod,
                            rep.body_effects.dtoh,
                            rep.body_effects.dtod,
                            rep.body_effects.memset
                        ),
                        (0, 0, 0, 0),
                        "no transfer inside the recorder bracket"
                    );
                    assert_eq!(rep.nodes as u64, rep.body_launches);
                    assert_eq!(rep.tape_declined, None, "P {p}: the recording must qualify");
                    if serve.slot().window().ready() {
                        let n = rep.nodes;
                        // warm HIP body launches == capture launch_count ==
                        // retained body == prepared dispatches == nodes
                        assert_eq!(gpu.replay.capture_summary().launch_count, n);
                        assert_eq!(gpu.replay.retained_body_launches(), n);
                        assert_eq!(
                            gpu.replay.prepared_route_identity().unwrap().dispatch_count,
                            n
                        );
                        assert_eq!(st.last_warm_launches as usize, n);
                        nodes = n;
                        let native = gpu
                            .replay
                            .recorded_launches()
                            .iter()
                            .filter(|l| {
                                matches!(
                                    l.artifact.as_ref().map(|a| a.origin()),
                                    Some(
                                        rdna_compute::code_object::CodeObjectOrigin::NativeEmbedded(
                                            _
                                        )
                                    )
                                )
                            })
                            .count();
                        eprintln!(
                            "P {p} taps {taps_on}: tape ready, {n} nodes ({native} PeaceMaker objects), {} unique symbols, {} cmd dwords",
                            serve.slot().window().recorded_symbols().len(),
                            st.command_dwords
                        );
                    }
                }
                WindowKind::Hit => {
                    hits += 1;
                    dispatched += rep.nodes as u64;
                    assert_eq!(fx.launches, 0, "P {p}: a hit issues no HIP launch");
                    assert_eq!(
                        (fx.htod, fx.dtoh, fx.dtod, fx.memset),
                        (1, 0, 0, 0),
                        "P {p}: one stage upload and nothing else"
                    );
                    assert_eq!(rep.nodes, st.nodes);
                    assert_eq!(rep.body_launches, 0);
                }
            }
            let cand = cand.expect("probe");
            if let Some(d) = probe_diff(&reference, &cand) {
                panic!("P {p} taps {taps_on} ({want:?}): window vs plain HIP first differing site: {d}");
            }
            eprintln!(
                "P {p:4} taps {taps_on:5} {want:?}: bitwise-equal to plain HIP{}",
                if deep { " (deep: every K/V plane)" } else { "" }
            );
        }
        let st = serve.slot().window().stats().clone();
        assert_eq!(st.hits, hits);
        assert_eq!(st.dispatched_nodes, dispatched, "dispatched nodes on hits");
        assert_eq!(st.hit_hip_launches, 0);
        assert_eq!(st.failures, 0);
        assert_eq!(st.tape_declines, 0);
        assert!(st.misses >= 2, "bucket and tap changes are misses");
        assert_eq!(st.prepares, 3, "one tape per (bucket, tap) identity");
        assert!(nodes > 0);
        restore_decode_serve(&mut b, serve);
        assert!(release_decode_graph(&mut b, &mut gpu), "release");

        // The independent ledger witness: dispatch rows in order and replay counts.
        match ledger_rows() {
            None => eprintln!("ledger witness skipped: HIPFIRE_REDLINE_LEDGER is unset"),
            Some(rows) => {
                let progs: Vec<_> = rows.iter().filter(|r| r["kind"] == "program").collect();
                assert_eq!(progs.len(), 3, "three prepared window programs");
                let mut replays = 0u64;
                let mut packets = 0u64;
                for pr in &progs {
                    let id = pr["program"].as_u64().unwrap();
                    let n = pr["dispatches"].as_u64().unwrap();
                    let rows_of = rows
                        .iter()
                        .filter(|r| r["kind"] == "dispatch" && r["program"].as_u64() == Some(id))
                        .count() as u64;
                    assert_eq!(rows_of, n);
                    let summary = rows
                        .iter()
                        .find(|r| {
                            r["kind"] == "replay_summary" && r["program"].as_u64() == Some(id)
                        })
                        .map_or(0, |r| r["replays"].as_u64().unwrap());
                    replays += summary;
                    packets += summary * n;
                }
                assert_eq!(replays, hits, "ledger replays == executor hits");
                eprintln!("ledger witness: {replays} replays, {packets} kernel packets");
            }
        }
        eprintln!("real body ok: {hits} hits, {nodes} nodes per window (last tape)");
        win.free(&mut gpu);
    }

    /// One window's outputs through the served call.
    struct Served {
        p: usize,
        head: &'static str,
        picks: Vec<u32>,
        rows: Vec<Vec<f32>>,
        taps: Vec<f32>,
        route: WindowRoute,
        tape: Option<TapeOutcome>,
    }

    /// A served-shaped chain: windows through [`VerifyWindow::enqueue`] (ticket, tapped window,
    /// resolution) as the speculation driver runs them, alternating the three heads (the greedy
    /// device picks, every row, resident rows read one by one), a narrow window now and then
    /// (the copy lane's, always eager), `publish_prefix` with a varying keep and `finalize`,
    /// each window starting where the last one's kept prefix ended. The arena's latent scratch
    /// is poisoned before every window.
    fn served_chain(
        b: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        win: &mut VerifyWindow,
        toks: &[u32],
        start: usize,
        windows: usize,
        salt: u32,
    ) -> Vec<Served> {
        const KEEPS: [usize; 12] = [8, 3, 5, 8, 1, 6, 8, 2, 7, 4, 8, 8];
        let taps = vw::taps_buf(gpu, ROWS);
        let mut p = start;
        let mut out = Vec::new();
        for i in 0..windows {
            let narrow = i % 9 == 4;
            let n = if narrow { 5 } else { ROWS };
            let ids = toks[p + 5..p + 5 + n].to_vec();
            let (name, head) = match (narrow, i % 3) {
                (true, _) | (_, 0) => ("picks", HeadOut::Picks),
                (_, 1) => ("all", HeadOut::AllLogits),
                _ => ("rows", HeadOut::RowsOnDemand),
            };
            poison_window_latent(win, gpu, salt + i as u32);
            let t = win.prepare(b, gpu, p, &ids).expect("prepare");
            let w = win
                .enqueue(b, gpu, &t, head, Some(&taps))
                .unwrap_or_else(|e| panic!("window {i} at P {p}: {e}"));
            let rows = match head {
                HeadOut::AllLogits => w.logits.clone(),
                HeadOut::RowsOnDemand => {
                    let lease = w.lease.as_ref().expect("a resident window carries a lease");
                    (0..n)
                        .map(|r| {
                            let mut row = Vec::new();
                            win.read_logit_row(gpu, lease, r, &mut row).expect("row");
                            row
                        })
                        .collect()
                }
                _ => Vec::new(),
            };
            gpu.hip.device_synchronize().unwrap();
            let mut tap_host = gpu.download_f32(&taps).expect("taps");
            tap_host.truncate(n * TAP_ROW);
            let route = win.last_route().expect("route").clone();
            out.push(Served {
                p,
                head: name,
                picks: w.picks.clone(),
                rows,
                taps: tap_host,
                route: route.route,
                tape: route.tape,
            });
            let keep = KEEPS[i % KEEPS.len()].min(n);
            win.publish_prefix(b, gpu, &t, keep).expect("publish");
            win.finalize(b).expect("finalize");
            p += keep;
        }
        out
    }

    /// B6 on the served call: every window the tape produces (warm, both recordings, hits, the
    /// misses after a bucket change, the narrow windows in between) is bit-equal to the same
    /// call on the eager window, and so is the state the chain ends in.
    #[test]
    #[ignore = "needs the typed-XTS artifact on a gfx1201 card with the redline PM4 transport"]
    pub fn served_window_chain_is_bit_equal_to_the_eager_window() {
        let mut gpu = Gpu::init().expect("gpu");
        assert!(
            gpu.arch_caps.is_gfx1201(),
            "the frozen body is gfx1201 only"
        );
        assert!(pm4_dev_opt_in(&gpu), "select the redline PM4 transport");
        let mut b = load(&mut gpu, MAX_SEQ);
        let toks = tokens(MAX_SEQ + 64);
        // The shipped recipe by default (`INKLING2_WINDOW_FROZEN=pm` runs the test-only PM tile).
        let dense = vw::frozen_mode().unwrap_or(WindowDense::Hipcc);
        // The longest entry first: a longer prefill grows the shared scratch, which is a key
        // change by design.
        reset(&mut b, &mut gpu);
        prefill(&mut b, &mut gpu, &toks[..300]);
        let mut win = VerifyWindow::new(&b, &mut gpu, ROWS).expect("window");
        win.set_sites(Some(WindowSites::parse("all").unwrap()));
        win.enable_tape(&mut b, &mut gpu, dense)
            .expect("the tape is admitted");
        assert!(win.tape_on());
        let (start, windows) = (130, 30);
        reset(&mut b, &mut gpu);
        prefill(&mut b, &mut gpu, &toks[..start]);
        let entry = snap(&b, &gpu);

        win.set_frozen_route(false);
        let eager = served_chain(&mut b, &mut gpu, &mut win, &toks, start, windows, 11);
        let eager_end = vw::digest(&b, &gpu);
        let before = window_stats(&b).unwrap_or_default();
        assert_eq!(before.hits + before.warm_windows + before.record_windows, 0);

        restore(&mut b, &gpu, &entry);
        win.set_frozen_route(true);
        let tape = served_chain(&mut b, &mut gpu, &mut win, &toks, start, windows, 29);
        let tape_end = vw::digest(&b, &gpu);

        assert_eq!(eager.len(), tape.len());
        let (mut warm, mut record, mut hit, mut full) = (0, 0, 0, 0);
        for (i, (e, t)) in eager.iter().zip(&tape).enumerate() {
            assert_eq!(
                (e.p, e.head),
                (t.p, t.head),
                "window {i}: the chains diverged"
            );
            if e.picks != t.picks {
                panic!(
                    "window {i} P {} ({}): picks {:?} vs {:?}",
                    t.p, t.head, e.picks, t.picks
                );
            }
            assert_eq!(e.rows.len(), t.rows.len());
            for (r, (x, y)) in e.rows.iter().zip(&t.rows).enumerate() {
                if let Some(d) = bits_diff(x, y) {
                    panic!("window {i} P {} ({}) row {r} logits: {d}", t.p, t.head);
                }
            }
            if let Some(d) = bits_diff(&e.taps, &t.taps) {
                panic!("window {i} P {} ({}) taps: {d}", t.p, t.head);
            }
            if i % 9 == 4 {
                assert_eq!(t.route, WindowRoute::Eager, "window {i} is a narrow window");
                assert_eq!(t.tape, None);
                continue;
            }
            full += 1;
            assert_eq!(t.route, WindowRoute::Frozen, "window {i} P {}", t.p);
            match t.tape {
                Some(TapeOutcome::Ran(WindowKind::Warm)) => warm += 1,
                Some(TapeOutcome::Ran(WindowKind::Record)) => record += 1,
                Some(TapeOutcome::Ran(WindowKind::Hit)) => hit += 1,
                ref other => panic!("window {i} P {}: the tape did not run it: {other:?}", t.p),
            }
            eprintln!(
                "window {i:2} P {:4} {:5} {:?}: bitwise-equal to the eager window",
                t.p, t.head, t.tape
            );
        }
        if let Some(d) = vw::diff(&eager_end, &tape_end) {
            panic!("the chain's final state differs from the eager chain's: {d}");
        }
        let st = window_stats(&b).expect("window stats");
        assert_eq!(full, warm + record + hit);
        assert_eq!(st.warm_windows, warm);
        assert_eq!(st.record_windows, record);
        assert_eq!(st.hits, hit);
        assert_eq!(st.failures, 0);
        assert_eq!(st.tape_declines, 0);
        assert_eq!(st.prebody_declines, 0);
        assert_eq!(st.hit_hip_launches, 0);
        assert!(
            warm >= 2 && record >= 4,
            "two buckets calibrated: {warm} warm, {record} record"
        );
        assert!(hit >= 8, "hits after the calibrations: {hit}");
        assert!(st.misses >= 1, "the bucket change is a miss");
        eprintln!(
            "served chain ok: {full} full windows ({warm} warm, {record} record, {hit} hit, {} miss), final state equal",
            st.misses
        );
        let _ = release_decode_graph(&mut b, &mut gpu);
        win.free(&mut gpu);
    }

    // ===================================================================
    // B5/B6: every planted mechanism fault fails the oracle on a recorded hit
    // ===================================================================

    /// One planted fault (test seams only; nothing in a product path sets any of them).
    #[derive(Clone, Copy)]
    enum Plant {
        /// The unplanted control.
        None,
        /// The journal restore and KV undo seam of the window.
        Window(WindowFault),
        /// Bits of the window attention kernel's fault word.
        Attn(u32),
        /// The head seam (`head_faults`).
        Head(u32),
    }

    impl Plant {
        fn apply(self, win: &mut VerifyWindow) {
            match self {
                Plant::None => {}
                Plant::Window(f) => win.set_fault(Some(f)),
                Plant::Attn(bits) => WINDOW_ATTN8_FAULT.store(bits, Ordering::SeqCst),
                Plant::Head(f) => head_faults::set(f),
            }
        }

        fn clear(self, win: &mut VerifyWindow) {
            match self {
                Plant::None => {}
                Plant::Window(_) => win.set_fault(None),
                Plant::Attn(_) => WINDOW_ATTN8_FAULT.store(0, Ordering::SeqCst),
                Plant::Head(_) => head_faults::set(head_faults::NONE),
            }
        }
    }

    /// One window's outputs and the state right after its publish and every shrink.
    struct Arm {
        picks: Vec<u32>,
        rows: Vec<Vec<f32>>,
        taps: Vec<f32>,
        /// Whether a row read after publish was honoured (`RowsOnDemand` windows).
        late_lease: Option<bool>,
        digests: Vec<vw::Digest>,
        route: WindowRoute,
        tape: Option<TapeOutcome>,
    }

    /// How one window ends: `publish_prefix(keep)` then each `shrink_last` length in order.
    type End = (usize, Vec<usize>);

    /// One full eight-row window through the served call (ticket, tapped window, head, publish,
    /// shrinks, finalize) from the state the caller restored.
    #[allow(clippy::too_many_arguments)]
    fn run_arm(
        b: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        win: &mut VerifyWindow,
        taps: &GpuTensor,
        p: usize,
        ids: &[u32],
        head: HeadOut,
        end: &End,
        salt: u32,
    ) -> Result<Arm, String> {
        let n = ids.len();
        poison_window_latent(win, gpu, salt);
        let t = win.prepare(b, gpu, p, ids)?;
        let w = win.enqueue(b, gpu, &t, head, Some(taps))?;
        let rows = match head {
            HeadOut::AllLogits => w.logits.clone(),
            HeadOut::RowsOnDemand => {
                let lease = w
                    .lease
                    .as_ref()
                    .ok_or("a resident window carries no lease")?;
                let mut rows = Vec::new();
                for r in 0..n {
                    let mut row = Vec::new();
                    win.read_logit_row(gpu, lease, r, &mut row)?;
                    rows.push(row);
                }
                rows
            }
            _ => Vec::new(),
        };
        gpu.hip
            .device_synchronize()
            .map_err(|e| format!("synchronize: {e:?}"))?;
        let mut taps_host = gpu.download_f32(taps).map_err(|e| format!("taps: {e:?}"))?;
        taps_host.truncate(n * TAP_ROW);
        let route = win.last_route().ok_or("no route report")?.clone();
        win.publish_prefix(b, gpu, &t, end.0)?;
        let late_lease = if matches!(head, HeadOut::RowsOnDemand) {
            let lease = w.lease.as_ref().ok_or("no lease")?;
            let mut row = Vec::new();
            Some(win.read_logit_row(gpu, lease, 0, &mut row).is_ok())
        } else {
            None
        };
        let mut digests = vec![vw::digest(b, gpu)];
        for &k2 in &end.1 {
            win.shrink_last(b, gpu, &t, &ids[..k2])?;
            digests.push(vw::digest(b, gpu));
        }
        win.finalize(b)?;
        Ok(Arm {
            picks: w.picks.clone(),
            rows,
            taps: taps_host,
            late_lease,
            digests,
            route: route.route,
            tape: route.tape,
        })
    }

    /// The first difference between the eager window and the window under test.
    fn arm_diff(want: &Arm, got: &Arm) -> Option<String> {
        if want.picks != got.picks {
            return Some(format!("picks {:?} vs {:?}", want.picks, got.picks));
        }
        if want.rows.len() != got.rows.len() {
            return Some(format!("{} rows vs {}", want.rows.len(), got.rows.len()));
        }
        for (r, (x, y)) in want.rows.iter().zip(&got.rows).enumerate() {
            if let Some(d) = bits_diff(x, y) {
                return Some(format!("row {r} logits: {d}"));
            }
        }
        if let Some(d) = bits_diff(&want.taps, &got.taps) {
            return Some(format!("taps: {d}"));
        }
        if want.late_lease != got.late_lease {
            return Some(format!(
                "row read after publish honoured: {:?} vs {:?}",
                want.late_lease, got.late_lease
            ));
        }
        if want.digests.len() != got.digests.len() {
            return Some("resolution steps differ".into());
        }
        for (k, (x, y)) in want.digests.iter().zip(&got.digests).enumerate() {
            if let Some(d) = vw::diff(x, y) {
                let at = if k == 0 {
                    "publish".to_string()
                } else {
                    format!("shrink {k}")
                };
                return Some(format!("state after {at}: {d}"));
            }
        }
        None
    }

    /// What one window of a planted chain did against the unplanted eager window.
    struct WinResult {
        i: usize,
        p: usize,
        head: &'static str,
        route: Option<WindowRoute>,
        tape: Option<TapeOutcome>,
        diff: Option<String>,
    }

    impl WinResult {
        fn hit(&self) -> bool {
            matches!(self.tape, Some(TapeOutcome::Ran(WindowKind::Hit)))
        }
    }

    /// A served-shaped chain with a verdict per window. Every window runs twice from the same
    /// entry state: on the eager window (unplanted, the reference) and then on the tape with
    /// `plant` in force from the first window of the chain (so a body-side plant is in the warm
    /// window and both recordings, and a restore-side plant acts at each publish and shrink).
    /// The state is put back between the two arms and after the pair, so a fault of one window
    /// cannot reach the next one's comparison: a difference on a hit is the hit's own. The
    /// tail ids differ from window to window, so cache rows left past the kept prefix by an
    /// earlier window never equal the rows a later window stages there.
    #[allow(clippy::too_many_arguments)]
    fn chain(
        b: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        win: &mut VerifyWindow,
        toks: &[u32],
        entry: &vw::Snap,
        start: usize,
        ends: &[End],
        plant: Plant,
        salt: u32,
    ) -> Vec<WinResult> {
        const HEADS: [(&str, HeadOut); 3] = [
            ("picks", HeadOut::Picks),
            ("all", HeadOut::AllLogits),
            ("rows", HeadOut::RowsOnDemand),
        ];
        let taps = vw::taps_buf(gpu, ROWS);
        restore(b, gpu, entry);
        let mut carried: Option<vw::Snap> = None;
        let mut p = start;
        let mut out = Vec::new();
        for (i, end) in ends.iter().enumerate() {
            let ids: Vec<u32> = (0..ROWS)
                .map(|r| toks[(p + 5 + r + 97 * i) % toks.len()])
                .collect();
            let (name, head) = HEADS[i % HEADS.len()];
            // The reference, from the state this window starts in.
            win.set_frozen_route(false);
            let eager = run_arm(b, gpu, win, &taps, p, &ids, head, end, salt + i as u32)
                .unwrap_or_else(|e| panic!("eager window {i} at P {p}: {e}"));
            let after = vw::snap(b, gpu);
            restore(b, gpu, carried.as_ref().unwrap_or(entry));
            win.set_frozen_route(true);
            plant.apply(win);
            let got = run_arm(
                b,
                gpu,
                win,
                &taps,
                p,
                &ids,
                head,
                end,
                salt + 100 + i as u32,
            );
            plant.clear(win);
            let (route, tape, diff) = match got {
                Ok(arm) => (Some(arm.route), arm.tape.clone(), arm_diff(&eager, &arm)),
                Err(e) => {
                    let seen = win.last_route().cloned();
                    win.force_close(b);
                    (
                        seen.as_ref().map(|r| r.route),
                        seen.and_then(|r| r.tape),
                        Some(format!("window error: {e}")),
                    )
                }
            };
            out.push(WinResult {
                i,
                p,
                head: name,
                route,
                tape,
                diff,
            });
            restore(b, gpu, &after);
            carried = Some(after);
            p += end.1.last().copied().unwrap_or(end.0);
        }
        gpu.free_tensor(taps).ok();
        out
    }

    fn tape_window(b: &mut Inkling2Bundle, gpu: &mut Gpu, dense: WindowDense) -> VerifyWindow {
        let mut win = VerifyWindow::new(b, gpu, ROWS).expect("window");
        win.set_sites(Some(WindowSites::parse("all").unwrap()));
        win.enable_tape(b, gpu, dense)
            .expect("the tape is admitted");
        assert!(win.tape_on());
        win
    }

    /// Retire the load's tape first (it names the arena), then free the window.
    fn retire_window(b: &mut Inkling2Bundle, gpu: &mut Gpu, win: VerifyWindow) {
        assert!(release_decode_graph(b, gpu), "tape retirement unproven");
        win.free(gpu);
    }

    fn entry_snap(b: &mut Inkling2Bundle, gpu: &mut Gpu, toks: &[u32], start: usize) -> vw::Snap {
        reset(b, gpu);
        prefill(b, gpu, &toks[..start]);
        snap(b, gpu)
    }

    /// The windows of a group: where the chain starts, how each window ends, and its plants.
    struct Group {
        what: &'static str,
        start: usize,
        ends: Vec<End>,
        /// `(name, plant, must fail the oracle)`.
        plants: Vec<(&'static str, Plant, bool)>,
    }

    /// B5 through the tape (WINDOW-TAPE-VERDICT B5, B6): each planted mechanism fault of the
    /// restore, the KV undo, the window attention and the head is present from the first window
    /// of a served-shaped chain on the tape, and the comparison of every window with the
    /// unplanted eager window must FAIL on at least one window the tape served as a recorded
    /// hit (on its outputs, or on the state right after its publish and shrinks). A fault that
    /// shows only on a warm or recording window does not count. After every plant a fresh
    /// window on a fresh tape runs the unplanted control, which must stay bit-equal to the
    /// eager window on every window, so no plant leaks into the next case.
    #[test]
    #[ignore = "needs the typed-XTS artifact on a gfx1201 card with the redline PM4 transport"]
    pub fn planted_faults_fail_on_recorded_hits() {
        let mut gpu = Gpu::init().expect("gpu");
        assert!(
            gpu.arch_caps.is_gfx1201(),
            "the frozen body is gfx1201 only"
        );
        assert!(pm4_dev_opt_in(&gpu), "select the redline PM4 transport");
        let kv = std::env::var("INKLING2_KV").unwrap_or_else(|_| "f16".into());
        let mut b = load(&mut gpu, MAX_SEQ);
        let toks = tokens(MAX_SEQ + 64);
        let dense = vw::frozen_mode().unwrap_or(WindowDense::Hipcc);
        // The longest entry first: a longer prefill grows the shared scratch, which is a key
        // change by design.
        reset(&mut b, &mut gpu);
        prefill(&mut b, &mut gpu, &toks[..1100]);
        let swa_visit = {
            let gs = b.gpu_state.as_ref().unwrap();
            (0..gs.visit_rows.len())
                .find(|&v| gs.visit_rows[v] < MAX_SEQ)
                .expect("an SWA visit")
        };
        let steps = |keeps: &[usize]| -> Vec<End> { keeps.iter().map(|&k| (k, vec![])).collect() };
        let groups = vec![
            // Entry 1021: rows 3.. of the first window wrap the 1024-row SWA ring, and every
            // later window wraps it. Keeps below eight, double shrinks and a shrink after a
            // restore all happen on windows past the two recordings.
            Group {
                what: "SWA wrap at P 1021",
                start: 1021,
                ends: vec![
                    (8, vec![]),
                    (5, vec![]),
                    (6, vec![2]),
                    (7, vec![1]),
                    (3, vec![]),
                    (8, vec![3]),
                    (4, vec![]),
                    (5, vec![]),
                    (6, vec![3]),
                    (7, vec![2]),
                    (2, vec![]),
                    (8, vec![]),
                ],
                plants: vec![
                    (
                        "Raw8 restore k+1",
                        Plant::Window(WindowFault::RawRestoreKPlus1),
                        true,
                    ),
                    (
                        "Raw8 restore k-1",
                        Plant::Window(WindowFault::RawRestoreKMinus1),
                        true,
                    ),
                    (
                        "Raw8 base = latest live history on a second shrink",
                        Plant::Window(WindowFault::RawBaseLive),
                        true,
                    ),
                    (
                        "K and V raw streams swapped",
                        Plant::Window(WindowFault::RawSwapKV),
                        true,
                    ),
                    (
                        "attention-out and MoE raw streams swapped",
                        Plant::Window(WindowFault::RawSwapAttnMoe),
                        true,
                    ),
                    (
                        "raw rows of visit v+1",
                        Plant::Window(WindowFault::RawNextVisit),
                        true,
                    ),
                    (
                        "raw bank overwritten between publish and shrink",
                        Plant::Window(WindowFault::RawBankOverwrittenAfterPublish),
                        true,
                    ),
                    (
                        "KV undo skipped on one SWA visit",
                        Plant::Window(WindowFault::KvUndoSkipVisit(swa_visit)),
                        true,
                    ),
                    (
                        "KV undo restored for a kept row",
                        Plant::Window(WindowFault::KvUndoRestoresKeptRow),
                        true,
                    ),
                    (
                        "attention store before partial",
                        Plant::Attn(WINDOW_FAULT_STORE_BEFORE_PARTIAL),
                        true,
                    ),
                ],
            },
            // Entry 57: the live/stage boundary `t = P` falls inside the first key tile for the
            // first six windows; keeps of one and two put the hits at P 61..63.
            Group {
                what: "live/stage boundary at P 57..63",
                start: 57,
                ends: steps(&[1, 2, 1, 1, 1, 1, 1, 1, 1]),
                plants: vec![
                    (
                        "attention live read for t>=P",
                        Plant::Attn(WINDOW_FAULT_LIVE_READ_FROM_P),
                        true,
                    ),
                    (
                        "attention stage read for t<P",
                        Plant::Attn(WINDOW_FAULT_STAGE_READ_BELOW_P),
                        true,
                    ),
                ],
            },
            // Entry 121: the bucket cap is four splits, rows with at most 128 keys use two
            // (hits at P 125..127 have such rows).
            Group {
                what: "padded merge at P 121..130",
                start: 121,
                ends: steps(&[1, 2, 1, 1, 1, 1, 1, 1, 1]),
                plants: vec![(
                    "attention merge to the padded cap",
                    Plant::Attn(WINDOW_FAULT_MERGE_PADDED),
                    true,
                )],
            },
            // Entry 130: the three heads in turn, picks / all rows / rows on demand.
            Group {
                what: "head at P 130",
                start: 130,
                ends: steps(&[8, 3, 5, 8, 1, 6, 8, 2, 7, 4]),
                plants: vec![
                    (
                        "picks rotated by one row",
                        Plant::Head(head_faults::PICK_OFF_BY_ONE),
                        true,
                    ),
                    (
                        "argmax reads the padded tail",
                        Plant::Head(head_faults::ARGMAX_READS_PAD),
                        true,
                    ),
                    (
                        "argmax skipped (stale picks)",
                        Plant::Head(head_faults::ARGMAX_SKIPPED),
                        true,
                    ),
                    (
                        "softcap skipped",
                        Plant::Head(head_faults::NO_SOFTCAP),
                        true,
                    ),
                    (
                        "softcap applied twice",
                        Plant::Head(head_faults::DOUBLE_SOFTCAP),
                        true,
                    ),
                    (
                        "lazy row at stride vreal",
                        Plant::Head(head_faults::ROW_STRIDE),
                        true,
                    ),
                    (
                        "lazy row off by one",
                        Plant::Head(head_faults::ROW_OFF_BY_ONE),
                        true,
                    ),
                    (
                        "lease honoured after publish",
                        Plant::Head(head_faults::LEASE_AFTER_PUBLISH),
                        true,
                    ),
                    // Not a fault: a decoy in every row's padded tail that a correct argmax
                    // and row read never see.
                    (
                        "padded-tail decoy (control)",
                        Plant::Head(head_faults::TAIL_DECOY),
                        false,
                    ),
                ],
            },
        ];

        let mut failures: Vec<String> = Vec::new();
        for g in groups {
            eprintln!("=== {} (kv {kv}, start P {})", g.what, g.start);
            let entry = entry_snap(&mut b, &mut gpu, &toks, g.start);
            for (name, plant, must_fail) in &g.plants {
                let mut win = tape_window(&mut b, &mut gpu, dense);
                let res = chain(
                    &mut b, &mut gpu, &mut win, &toks, &entry, g.start, &g.ends, *plant, 100,
                );
                let st = window_stats(&b).unwrap_or_default();
                retire_window(&mut b, &mut gpu, win);
                for r in &res {
                    eprintln!(
                        "  [{name}] window {:2} P {:4} {:5} {:?}: {}",
                        r.i,
                        r.p,
                        r.head,
                        r.tape,
                        r.diff.as_deref().unwrap_or("bit-equal")
                    );
                }
                let hits = res.iter().filter(|r| r.hit()).count();
                let first_hit = res.iter().find(|r| r.hit() && r.diff.is_some());
                let off_tape = res.iter().any(|r| r.route != Some(WindowRoute::Frozen));
                if hits == 0 || off_tape {
                    failures.push(format!(
                        "{name}: the chain did not run the tape ({hits} hits, off-tape window {off_tape})"
                    ));
                }
                let caught = first_hit.is_some();
                match first_hit {
                    Some(r) => println!(
                        "PLANT '{name}' kv {kv}: FAILS the oracle on hit window {} (P {}, {} head, {} hits of {} windows; stats hits {}): {}",
                        r.i,
                        r.p,
                        r.head,
                        hits,
                        res.len(),
                        st.hits,
                        r.diff.as_deref().unwrap_or("")
                    ),
                    None => println!(
                        "PLANT '{name}' kv {kv}: no difference on any of {hits} hit windows (first difference anywhere: {:?})",
                        res.iter().find_map(|r| r
                            .diff
                            .as_ref()
                            .map(|d| (r.i, r.tape.clone(), d.clone())))
                    ),
                }
                if caught != *must_fail {
                    failures.push(format!(
                        "{name}: {}",
                        if *must_fail {
                            "NOT caught on a recorded hit"
                        } else {
                            "the control plant changed a recorded hit"
                        }
                    ));
                }

                // The unplanted control on a fresh window and a fresh tape.
                let mut win = tape_window(&mut b, &mut gpu, dense);
                let ctl = chain(
                    &mut b,
                    &mut gpu,
                    &mut win,
                    &toks,
                    &entry,
                    g.start,
                    &g.ends,
                    Plant::None,
                    300,
                );
                let cst = window_stats(&b).unwrap_or_default();
                retire_window(&mut b, &mut gpu, win);
                let chits = ctl.iter().filter(|r| r.hit()).count();
                let clean = ctl
                    .iter()
                    .all(|r| r.diff.is_none() && r.route == Some(WindowRoute::Frozen));
                println!(
                    "CONTROL after '{name}' kv {kv}: {} windows, {chits} hits (stats {}), {}",
                    ctl.len(),
                    cst.hits,
                    if clean && chits > 0 {
                        "bit-equal to the eager window".to_string()
                    } else {
                        format!(
                            "DIFFERS: {:?}",
                            ctl.iter().find_map(|r| r.diff.as_ref().map(|d| (
                                r.i,
                                r.tape.clone(),
                                d.clone()
                            )))
                        )
                    }
                );
                if !clean || chits == 0 {
                    failures.push(format!("control after '{name}' is not bit-equal on hits"));
                }
            }
        }
        assert!(failures.is_empty(), "planted-fault verdict: {failures:#?}");
    }
}
