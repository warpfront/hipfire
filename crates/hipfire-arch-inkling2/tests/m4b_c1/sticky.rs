// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! `m4b_c1_sticky_decline_production`: an injected pre-stage decline through the REAL controller
//! (`OwnedController`, the production decision logic) over a host that prepares exactly like the production
//! host, on hardware (verdict change 8; gate 7 "sticky per load+bucket with counter").
//!
//! The decline is not a synthetic return value: one band's program is mutated (a node stripped of its effects,
//! so a boundary of the trace is no longer `WaitIdle + InterNode`) and the real admission (strict plan + G4
//! attach) refuses it before stage, bucket-sticky. Then:
//!
//! 1. band A (positions 125, 126), first request: `ToR`, `prepares` 1, one fallback; R runs the token once.
//! 2. band A, second request: `ToR` again, **`sticky_hits` 1, `prepares` still 1** (no O re-probe in the band).
//! 3. band B (position 200), unmutated: the owned program prepares (`prepares` 2) and the step commits,
//!    bitwise the stock reference's.
//! 4. back to band A (restored prefix): both requests are sticky hits (`prepares` still 2), R runs each once.
//!
//! Every R token executed exactly once (one serving-state PM4 event per token, none staged by O), every
//! token's logits and the final state are bitwise the stock reference's, and the owned counters are exactly
//! those of the schedule above.
//!
//! This test is gfx1100 only (its decline is a G4-attach refusal): on exact gfx1151, which has no G4 attach,
//! `run` returns early; the Halo sticky / decline cells are the gate-5 negative cells of `m4b_serve_hw`.

use hipfire_arch_inkling2::decode_serve::serve_stats;
use hipfire_arch_inkling2::owned_route::{OwnedController, OwnedStep};
use hipfire_arch_inkling2::railgun_decode::{DeclineScope, OwnedCounters};
use hipfire_arch_inkling2::{DecodeStepKey, Inkling2KvCodec};
use railgun::kernel::KernelProgram;
use serde_json::json;

use super::host::{self, LabHost, LabProgram};
use super::{ArmId, Cell};
use crate::oracle::poison;
use crate::{compare_checked, require, Arm, ArmSource};
use crate::{restore, snapshot, Classes, Cov, SlabMode, WriteSet, SEED_E_A, SEED_FR_A};

const BAND_A: [usize; 2] = [125, 126];
const BAND_B: usize = 200;

pub fn run() {
    let mut cell = Cell::new(Inkling2KvCodec::F16, 2053);
    if super::is_halo(&cell.gpu) {
        // The G4-attach-based decline of this test exists on gfx1100 only (no G4 attach on Halo); the Halo
        // sticky / decline cells are the gate-5 negative cells of `m4b_serve_hw`.
        eprintln!(
            "m4b_c1_sticky_decline_production: gfx1151 has no G4 attach; the sticky / decline cells are the gate-5 negative cells of m4b_serve_hw"
        );
        if let Some(gs) = cell.b.gpu_state.as_mut() {
            if let Some(mut serve) = gs.decode_serve.take() {
                assert!(serve.release(&mut cell.gpu), "release of both executors");
            }
        }
        return;
    }
    cell.cold_chain();
    let tables = host::tables(&mut cell.book.borrow_mut(), &mut cell.gpu);
    let mut ctl: OwnedController<LabProgram, DecodeStepKey> = OwnedController::default();
    let strip = 600usize;
    let mutate = move |p: &mut KernelProgram| -> Result<(), String> {
        p.nodes[strip].effects.clear();
        Ok(())
    };

    // References (stock) for both prefixes.
    let ws_a = WriteSet::new(&cell.lay.spec.visit_rows, BAND_A[0], BAND_A[1]);
    let s0a = cell.fresh_prefix(8001, BAND_A[0]);
    let (e_a, _) = cell.traj(
        "E_a",
        &vec![ArmId::Stock; 2],
        SEED_E_A,
        &s0a,
        (BAND_A[0], BAND_A[1]),
        None,
        None,
        false,
    );
    let ws_b = WriteSet::new(&cell.lay.spec.visit_rows, BAND_B, BAND_B);
    let s0b = cell.fresh_prefix(8002, BAND_B);
    let (e_b, _) = cell.traj(
        "E_b",
        &vec![ArmId::Stock],
        SEED_E_A,
        &s0b,
        (BAND_B, BAND_B),
        None,
        None,
        false,
    );

    let mut log = Vec::new();
    let mut counters: Vec<OwnedCounters> = Vec::new();
    let mut pm4_events: Vec<u64> = Vec::new();
    let cl = Classes {
        logits: true,
        host: true,
        kv_conv: true,
        ro: true,
        slab: SlabMode::Off,
        fa2: false,
    };

    // One request of the controller, then (when it says `ToR`) R runs the token exactly once.
    let mut request = |cell: &mut Cell,
                       ctl: &mut OwnedController<LabProgram, DecodeStepKey>,
                       pos: usize,
                       inject: bool,
                       rows: &mut Vec<Vec<f32>>|
     -> OwnedStep {
        let tok = cell.toks[pos];
        let mut l = Vec::new();
        let r = {
            let mut lh = LabHost {
                bundle: &mut cell.b,
                gpu: &mut cell.gpu,
                tables: tables.clone(),
                warmed: true,
                inject: if inject { Some(&mutate) } else { None },
                stage_override: None,
                prepare_declines: Vec::new(),
            };
            ctl.step(&mut lh, tok, pos, &mut l)
        };
        let ev0 = serve_stats(&cell.b)
            .map(|s| s.pm4.replays + s.pm4.recordings + s.pm4.warm_steps)
            .unwrap_or(0);
        if r == OwnedStep::ToR {
            let ev =
                cell.arms
                    .get(ArmId::ServedR)
                    .step(&mut cell.b, &mut cell.gpu, tok, pos, &mut l);
            assert!(ev.arm == ArmId::ServedR);
        }
        let ev1 = serve_stats(&cell.b)
            .map(|s| s.pm4.replays + s.pm4.recordings + s.pm4.warm_steps)
            .unwrap_or(0);
        pm4_events.push(ev1 - ev0);
        counters.push(ctl.counters());
        rows.push(l);
        r
    };

    // 1 + 2: band A with the mutation: decline, then sticky.
    restore(&mut cell.b, &cell.gpu, &s0a);
    poison(&mut cell.b, &mut cell.gpu, SEED_FR_A);
    let mut rows_a1 = Vec::new();
    let r1 = request(&mut cell, &mut ctl, BAND_A[0], true, &mut rows_a1);
    let r2 = request(&mut cell, &mut ctl, BAND_A[1], true, &mut rows_a1);
    assert_eq!(
        (r1, r2),
        (OwnedStep::ToR, OwnedStep::ToR),
        "band A takes R twice"
    );
    let snap_a1 = snapshot(&cell.b, &cell.gpu, false, rows_a1);
    let mut cov = Cov::new(cell.lay.spec.n_visits);
    let r = compare_checked(&cell.lay, &e_a, &snap_a1, &cl, &ws_a, &mut cov);
    require(
        &mut cell.rec,
        "sticky: band A (decline + sticky) tokens vs stock",
        &r,
    );
    cell.check_guards("sticky: after band A");

    // 3: band B, unmutated: the owned program prepares and commits.
    restore(&mut cell.b, &cell.gpu, &s0b);
    poison(&mut cell.b, &mut cell.gpu, SEED_FR_A);
    let mut rows_b = Vec::new();
    let r3 = request(&mut cell, &mut ctl, BAND_B, false, &mut rows_b);
    assert_eq!(r3, OwnedStep::Committed, "band B runs owned");
    let snap_b = snapshot(&cell.b, &cell.gpu, false, rows_b);
    let r = compare_checked(&cell.lay, &e_b, &snap_b, &cl, &ws_b, &mut cov);
    require(&mut cell.rec, "sticky: band B owned token vs stock", &r);
    cell.check_guards("sticky: after band B");

    // 4: back to band A: sticky hits, no second prepare.
    restore(&mut cell.b, &cell.gpu, &s0a);
    poison(&mut cell.b, &mut cell.gpu, SEED_FR_A);
    let mut rows_a2 = Vec::new();
    let r4 = request(&mut cell, &mut ctl, BAND_A[0], true, &mut rows_a2);
    let r5 = request(&mut cell, &mut ctl, BAND_A[1], true, &mut rows_a2);
    assert_eq!(
        (r4, r5),
        (OwnedStep::ToR, OwnedStep::ToR),
        "the return to band A takes R twice"
    );
    let snap_a2 = snapshot(&cell.b, &cell.gpu, false, rows_a2);
    let r = compare_checked(&cell.lay, &e_a, &snap_a2, &cl, &ws_a, &mut cov);
    require(
        &mut cell.rec,
        "sticky: band A after the return vs stock",
        &r,
    );
    cell.check_guards("sticky: after the return to band A");

    let c = ctl.counters();
    let steps = [
        (1u64, 1u64, 0u64), // after request 1: prepares, fallback, sticky
        (1, 2, 1),
        (2, 2, 1),
        (2, 3, 2),
        (2, 4, 3),
    ];
    for (i, (prep, fb, st)) in steps.iter().enumerate() {
        let k = &counters[i];
        log.push(json!({"request": i + 1, "prepares": k.prepares, "resident_hits": k.resident_hits, "fallback_tokens": k.fallback_tokens, "sticky_hits": k.sticky_hits,
                        "owned_steps": k.owned_steps, "pm4_events": pm4_events[i]}));
        assert_eq!(
            (k.prepares, k.fallback_tokens, k.sticky_hits),
            (*prep, *fb, *st),
            "request {}: prepares / fallback / sticky_hits",
            i + 1
        );
    }
    assert_eq!(
        [
            c.owned_steps,
            c.g4_admitted_steps,
            c.submits,
            c.retired,
            c.commits
        ],
        [1; 5],
        "exactly the band-B step was owned"
    );
    // R executed each ToR token exactly once; the owned token staged nothing on R.
    assert_eq!(
        pm4_events,
        vec![1, 1, 0, 1, 1],
        "one serving-state PM4 event per R token, none for the owned step"
    );
    let first = ctl
        .first_decline()
        .cloned()
        .expect("a decline was recorded");
    assert_eq!(first.0, DeclineScope::BucketSticky, "bucket-sticky");
    assert!(ctl.first_failure().is_none() && !ctl.is_quarantined() && ctl.load_sticky().is_none());
    cell.b
        .check_decode_health()
        .expect("the state stays usable after a decline");
    cell.rec.line(json!({
        "section": "sticky_decline_production", "requests": log,
        "first_decline": format!("{:?}", first), "counters": format!("{c:?}"),
        "no_o_reprobe_in_band": true, "r_executed_once_per_token": true, "ok": true,
    }));
    if let Some(gs) = cell.b.gpu_state.as_mut() {
        if let Some(mut serve) = gs.decode_serve.take() {
            assert!(serve.release(&mut cell.gpu), "release of both executors");
        }
    }
    eprintln!("m4b_c1_sticky_decline_production: decline -> sticky hit (prepares unchanged) -> leave -> return -> sticky hit; R once per token; counters {c:?}");
}
