// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Correctness mode: U and D state against B bitwise, controls that must trip, the normalized IB census.

use std::time::Instant;

use railgun::plan::{
    gfx1151_pm_twins_kill_table, gfx1151_pm_twins_table, plan_gfx1151_kill_sizing,
    plan_gfx1151_pm_twins, Boundary, Pm4Plan, Rung, Visibility,
};
use rdna_compute::railgun_window::HaloVariant;
use rdna_compute::Gpu;
use serde_json::{json, Value};

use crate::device::*;
use crate::fixture::*;
use crate::util::*;

pub struct Cell<'a> {
    pub n: usize,
    pub nodes: &'a [Node],
    pub fin: Vec<FinalNode>,
    pub records: Vec<railgun::kernel::LaunchRecord>,
}

pub fn build_cell<'a>(
    gpu: &Gpu,
    n: usize,
    nodes: &'a [Node],
    lay: &Layout,
    al: &Allocs,
    facts: &FactMap,
) -> Cell<'a> {
    let fin = finals(nodes, lay, &al.bases, facts);
    let probe = |a: u64| gpu.railgun_probe_allocation(a);
    let records = launch_records(&fin, facts, &probe);
    Cell {
        n,
        nodes,
        fin,
        records,
    }
}

fn packets(dwords: &[u32]) -> Vec<&[u32]> {
    let mut out = Vec::new();
    let mut at = 0usize;
    while at < dwords.len() {
        let next = (at + 2 + ((dwords[at] >> 16) & 0x3fff) as usize).min(dwords.len());
        out.push(&dwords[at..next]);
        at = next;
    }
    out
}

/// The normalized IB with every INTERNAL acquire packet (all but the first and the last of its kind-set
/// `{system, inter-node}` packets of `acq`) replaced by one marker, plus the packet indices that were replaced.
fn mask_internal(norm: &[u32], acq: &[&[u32]]) -> (Vec<Vec<u32>>, Vec<usize>) {
    let ps = packets(norm);
    let is_acq: Vec<usize> = ps
        .iter()
        .enumerate()
        .filter(|(_, p)| acq.iter().any(|a| a == *p))
        .map(|(i, _)| i)
        .collect();
    let mut internal = Vec::new();
    let mut out: Vec<Vec<u32>> = ps.iter().map(|p| p.to_vec()).collect();
    for (k, i) in is_acq.iter().enumerate() {
        let keep_end = k == 0 || k + 1 == is_acq.len();
        // Entry and exit acquires are the system packets and stay; an internal one is masked.
        if !keep_end || !acq[0].eq(ps[*i]) {
            internal.push(*i);
            out[*i] = vec![0xA0C0_0000];
        }
    }
    (out, internal)
}

fn drop_boundary(plan: &mut Pm4Plan, at: usize) {
    plan.boundaries[at] = Boundary {
        visibility: Visibility {
            wait_idle: false,
            acquire: Rung::None,
            pre_writer: false,
        },
        edges: Vec::new(),
        split: false,
    };
}

/// CPU plan-guard controls: a stripped boundary is refused by the guard of each variant's own table, a
/// kill plan is refused by the strict table (weaker), a strict plan passes the kill table (stronger).
pub fn guard_controls(program: &railgun::kernel::KernelProgram) -> Result<Value, String> {
    let strict_t = gfx1151_pm_twins_table();
    let kill_t = gfx1151_pm_twins_kill_table();
    let strict = plan_gfx1151_pm_twins(program)?;
    let kill = plan_gfx1151_kill_sizing(program)?;
    let ok_strict = railgun::planguard::check_plan_floor(program, &strict, &strict_t);
    let ok_kill = railgun::planguard::check_plan_floor(program, &kill, &kill_t);
    let kill_vs_strict = railgun::planguard::check_plan_floor(program, &kill, &strict_t);
    let strict_vs_kill = railgun::planguard::check_plan_floor(program, &strict, &kill_t);
    let mut out = json!({
        "strict_plan_passes_strict_table": ok_strict.is_ok(),
        "kill_plan_passes_kill_table": ok_kill.is_ok(),
        "kill_plan_refused_by_strict_table": kill_vs_strict.is_err(),
        "strict_plan_passes_kill_table": strict_vs_kill.is_ok(),
    });
    let multi = program.nodes.len() > 1;
    let mut all = ok_strict.is_ok()
        && ok_kill.is_ok()
        && (kill_vs_strict.is_err() == multi)
        && strict_vs_kill.is_ok();
    if program.nodes.len() > 6 {
        for (name, plan, table) in [("strict", &strict, &strict_t), ("kill", &kill, &kill_t)] {
            let mut stripped = plan.clone();
            drop_boundary(&mut stripped, 5);
            let r = railgun::planguard::check_plan_floor(program, &stripped, table);
            out[format!("stripped_boundary_5_refused_{name}")] =
                json!({"refused": r.is_err(), "message": r.err().map(|e| e.to_string())});
            all &= out[format!("stripped_boundary_5_refused_{name}")]["refused"] == json!(true);
        }
    }
    out["pass"] = json!(all);
    Ok(out)
}

/// Correctness of one cell: every arm from the same initial state, bitwise against the eager reference.
#[allow(clippy::too_many_arguments)]
pub fn oracle_cell(
    gpu: &mut Gpu,
    lay: &Layout,
    al: &mut Allocs,
    meta: &Meta,
    arena: Option<&[u8]>,
    cell: &mut Cell<'_>,
    planted: bool,
) -> Result<Value, String> {
    let mut arms = Vec::new();
    let mut failures: Vec<String> = Vec::new();
    let tag = format!("ctx{} N{}", meta.ctx, cell.n);
    let sync = |g: &Gpu| g.hip.device_synchronize().map_err(|e| e.to_string());

    // reference E, twice
    al.reset(gpu, lay, meta, arena)?;
    let initial = snapshot(gpu, al, lay)?;
    run_e(gpu, &cell.fin)?;
    let reference = snapshot(gpu, al, lay)?;
    al.reset(gpu, lay, meta, arena)?;
    run_e(gpu, &cell.fin)?;
    let again = snapshot(gpu, al, lay)?;
    let (e2, _) = diff_snapshots(lay, &reference, &again);
    let (changed, _) = diff_snapshots(lay, &initial, &reference);
    if e2 != 0 {
        failures.push(format!(
            "{tag}: eager reference is not deterministic ({e2} words)"
        ));
    }
    if changed == 0 {
        failures.push(format!(
            "{tag}: the eager arm changed nothing (vacuous oracle)"
        ));
    }
    let nonfinite: usize = reference
        .iter()
        .map(|v| {
            words(v)
                .filter(|w| (w & 0x7f80_0000) == 0x7f80_0000)
                .count()
        })
        .sum();
    let total_words: usize = reference.iter().map(|v| v.len() / 4).sum();
    let g = check_guards(gpu, al)?;
    arms.push(
        json!({"arm": "E", "changed_words_vs_initial": changed, "nonfinite_words": nonfinite,
        "state_words": total_words, "rerun_mismatch": e2, "guard_violations": g.guard_violations,
        "readonly_modified": g.readonly_modified}),
    );
    if g.guard_violations != 0 || g.readonly_modified != 0 {
        failures.push(format!("{tag}: eager arm broke guards/read-only data"));
    }

    // B: the product eager funnel against E
    al.reset(gpu, lay, meta, arena)?;
    run_b(gpu, &mut cell.fin)?;
    sync(gpu)?;
    let snap_b = snapshot(gpu, al, lay)?;
    let (mm, first) = diff_snapshots(lay, &reference, &snap_b);
    let g = check_guards(gpu, al)?;
    if mm != 0 || g.guard_violations != 0 || g.readonly_modified != 0 {
        failures.push(format!(
            "{tag}: B vs E {mm} words {first:?}, guards {}, ro {}",
            g.guard_violations, g.readonly_modified
        ));
    }
    arms.push(
        json!({"arm": "B", "mismatch_words_vs_E": mm, "first": first,
        "guard_violations": g.guard_violations, "readonly_modified": g.readonly_modified}),
    );

    // U, U again on the same IB, then D
    let mut census = Vec::new();
    let mut norm: Vec<(HaloVariant, Vec<u32>, Value)> = Vec::new();
    let mut snap_u: Option<Vec<Vec<u8>>> = None;
    for (name, variant, rerun) in [
        ("U", HaloVariant::Strict, true),
        ("D", HaloVariant::InterNodeKill, false),
    ] {
        let mut prog = prepare(gpu, &cell.records, variant)?;
        let c = census_json(&prog);
        census.push(c.clone());
        norm.push((variant, prog.receipt().normalized_ib.clone(), c.clone()));
        for pass in 0..(1 + usize::from(rerun)) {
            al.reset(gpu, lay, meta, arena)?;
            prog.submit(gpu)?;
            sync(gpu)?;
            let snap = snapshot(gpu, al, lay)?;
            let (mm, first) = diff_snapshots(lay, &snap_b, &snap);
            let (mm_e, _) = diff_snapshots(lay, &reference, &snap);
            let g = check_guards(gpu, al)?;
            let mut mm_u = 0;
            if variant == HaloVariant::InterNodeKill {
                if let Some(u) = &snap_u {
                    mm_u = diff_snapshots(lay, u, &snap).0;
                }
            }
            if mm != 0
                || mm_e != 0
                || mm_u != 0
                || g.guard_violations != 0
                || g.readonly_modified != 0
            {
                failures.push(format!(
                    "{tag}: {name}#{pass} vs B {mm} words {first:?}, vs E {mm_e}, vs U {mm_u}, guards {}, ro {}",
                    g.guard_violations, g.readonly_modified
                ));
            }
            arms.push(json!({"arm": name, "pass": pass, "mismatch_words_vs_B": mm, "mismatch_words_vs_E": mm_e,
                "mismatch_words_vs_U": if variant == HaloVariant::InterNodeKill { json!(mm_u) } else { Value::Null },
                "first": first, "guard_violations": g.guard_violations, "readonly_modified": g.readonly_modified,
                "census": if pass == 0 { c.clone() } else { Value::Null }}));
            if variant == HaloVariant::Strict && pass == 0 {
                snap_u = Some(snap);
            }
        }
        drop(prog);
    }

    // census relations between U and D
    let (u_norm, d_norm) = (&norm[0].1, &norm[1].1);
    let (cu, cd) = (&census[0], &census[1]);
    let n = cell.n;
    let internal_expected = n.saturating_sub(1);
    let sys_pkt: Vec<u32> = cu["rung_dwords"]
        .as_array()
        .and_then(|a| a.iter().find(|r| r["rung"] == json!("entry_system")))
        .map(|r| {
            r["dwords"]
                .as_array()
                .unwrap()
                .iter()
                .map(|d| {
                    u32::from_str_radix(d.as_str().unwrap().trim_start_matches("0x"), 16).unwrap()
                })
                .collect()
        })
        .unwrap_or_default();
    let inter_pkt: Vec<u32> = cd["rung_dwords"]
        .as_array()
        .and_then(|a| a.iter().find(|r| r["rung"] == json!("internal_inter_node")))
        .map(|r| {
            r["dwords"]
                .as_array()
                .unwrap()
                .iter()
                .map(|d| {
                    u32::from_str_radix(d.as_str().unwrap().trim_start_matches("0x"), 16).unwrap()
                })
                .collect()
        })
        .unwrap_or_default();
    let u_int = cu["system_acquires"].as_u64().unwrap_or(0) as usize;
    let d_sys = cd["system_acquires"].as_u64().unwrap_or(0) as usize;
    let d_int = cd["inter_node_acquires"].as_u64().unwrap_or(0) as usize;
    let mut census_ok = true;
    let mut why = Vec::new();
    let mut check = |ok: bool, m: String| {
        if !ok {
            census_ok = false;
            why.push(m);
        }
    };
    check(
        cu["dispatches"] == cd["dispatches"] && cu["dispatches"] == json!(n),
        format!(
            "dispatches U {} D {} N {n}",
            cu["dispatches"], cd["dispatches"]
        ),
    );
    check(
        cu["partial_flushes"] == cd["partial_flushes"],
        format!(
            "partial flushes U {} D {}",
            cu["partial_flushes"], cd["partial_flushes"]
        ),
    );
    check(
        cu["inter_node_acquires"] == json!(0),
        "U holds inter-node acquires".to_owned(),
    );
    check(
        d_int == internal_expected,
        format!("D inter-node acquires {d_int} != N-1 {internal_expected}"),
    );
    check(
        u_int == d_sys + internal_expected,
        format!("U system {u_int} != D system {d_sys} + N-1 {internal_expected}"),
    );
    check(
        d_sys == 2,
        format!("D keeps {d_sys} system acquires, expected the 2 ends"),
    );
    check(
        cu["register_runs"] == cd["register_runs"],
        "register runs differ".to_owned(),
    );
    let mut masked_equal = Value::Null;
    if !sys_pkt.is_empty() {
        let acq: Vec<&[u32]> = if inter_pkt.is_empty() {
            vec![&sys_pkt]
        } else {
            vec![&sys_pkt, &inter_pkt]
        };
        let (mu, iu) = mask_internal(u_norm, &acq);
        let (md, id) = mask_internal(d_norm, &acq);
        let eq = mu == md && iu == id && iu.len() == internal_expected;
        check(
            eq,
            format!(
                "normalized IB differs outside the {internal_expected} internal acquires (U masked {}, D masked {})",
                iu.len(),
                id.len()
            ),
        );
        masked_equal = json!(eq);
    } else if n > 1 {
        check(false, "no system rung dwords in the U census".to_owned());
    }
    if n == 1 {
        check(
            norm[0].2["normalized_ib_sha256"] == norm[1].2["normalized_ib_sha256"],
            "N=1: U and D normalized IBs differ (no internal edge exists)".to_owned(),
        );
    }
    if !census_ok {
        failures.push(format!("{tag}: census: {}", why.join("; ")));
    }
    let census_rel = json!({"pass": census_ok, "why": why, "internal_boundaries_expected": internal_expected,
        "u_system_acquires": u_int, "d_system_acquires": d_sys, "d_inter_node_acquires": d_int,
        "ib_equal_outside_internal_acquires": masked_equal,
        "u_ib_dwords": cu["ib_dwords"], "d_ib_dwords": cd["ib_dwords"]});

    // controls (only where the cell is large enough to have something to swap or omit)
    let mut controls = Value::Null;
    if planted {
        let mut swaps = Vec::new();
        let mut swap_detected = false;
        for i in 0..8.min(cell.records.len().saturating_sub(1)) {
            let mut r = cell.records.clone();
            r.swap(i, i + 1);
            let mut prog = prepare(gpu, &r, HaloVariant::Strict)?;
            al.reset(gpu, lay, meta, arena)?;
            prog.submit(gpu)?;
            sync(gpu)?;
            let (mm, first) = diff_snapshots(lay, &reference, &snapshot(gpu, al, lay)?);
            swaps.push(
                json!({"swapped": [i, i + 1], "executed": true, "mismatch_words_vs_E": mm,
                "first": first, "detected": mm > 0}),
            );
            swap_detected |= mm > 0;
            drop(prog);
            if swap_detected {
                break;
            }
        }
        let mut omits = Vec::new();
        let mut omit_detected = false;
        for k in 1..9.min(cell.records.len()) {
            let mut r = cell.records.clone();
            r.remove(k);
            let mut prog = prepare(gpu, &r, HaloVariant::Strict)?;
            al.reset(gpu, lay, meta, arena)?;
            prog.submit(gpu)?;
            sync(gpu)?;
            let (mm, first) = diff_snapshots(lay, &reference, &snapshot(gpu, al, lay)?);
            omits.push(
                json!({"omitted": k, "executed": true, "mismatch_words_vs_E": mm,
                "first": first, "detected": mm > 0}),
            );
            omit_detected |= mm > 0;
            drop(prog);
            if omit_detected {
                break;
            }
        }
        // device word flip after handback: the comparison must see it
        let mut prog = prepare(gpu, &cell.records, HaloVariant::Strict)?;
        al.reset(gpu, lay, meta, arena)?;
        prog.submit(gpu)?;
        sync(gpu)?;
        let flip_at = meta.logits_off.min(lay.arena_real.saturating_sub(8));
        let mut w = al.arena().read_range(gpu, flip_at, 4)?;
        w[0] ^= 1;
        gpu.hip
            .memcpy_htod_offset(&al.arena().buf, GUARD + flip_at, &w)
            .map_err(|e| e.to_string())?;
        let (flip_mm, _) = diff_snapshots(lay, &reference, &snapshot(gpu, al, lay)?);
        drop(prog);
        // guard control: poison one guard word of the arena, the guard check must report it
        let mut poison = GUARD_WORD.to_le_bytes();
        poison[0] ^= 0xff;
        gpu.hip
            .memcpy_htod_offset(&al.arena().buf, 0, &poison)
            .map_err(|e| e.to_string())?;
        let gv = check_guards(gpu, al)?;
        gpu.hip
            .memcpy_htod_offset(&al.arena().buf, 0, &GUARD_WORD.to_le_bytes())
            .map_err(|e| e.to_string())?;
        let gc = guard_controls(&author_program(&cell.records)?)?;
        let ok = swap_detected
            && omit_detected
            && flip_mm > 0
            && gv.guard_violations > 0
            && gc["pass"] == json!(true);
        if !ok {
            failures.push(format!(
                "{tag}: controls: swap {swap_detected}, omit {omit_detected}, word flip {flip_mm}, guard poison {}, plan guard {}",
                gv.guard_violations, gc["pass"]
            ));
        }
        controls = json!({"swap": swaps, "swap_detected": swap_detected, "omit": omits,
            "omit_detected": omit_detected, "word_flip_mismatch_words": flip_mm,
            "guard_poison_violations": gv.guard_violations, "plan_guard": gc, "pass": ok});
    }
    Ok(
        json!({"cell": tag, "n": cell.n, "arms": arms, "census_relation": census_rel, "controls": controls,
        "failures": failures, "pass": failures.is_empty()}),
    )
}

pub fn negatives(gpu: &mut Gpu, data: &Data) -> Result<(Value, bool), String> {
    let spec = data.objects()?.into_iter().next().ok_or("no objects")?;
    let (image, receipt) = data.object(&spec)?;
    let syms: Vec<&str> = spec.symbols.iter().map(String::as_str).collect();
    let refused = |r: Result<Vec<std::sync::Arc<railgun::kernel::NodeFacts>>, String>| match r {
        Ok(_) => json!({"refused": false}),
        Err(m) => json!({"refused": true, "message": m}),
    };
    let mut flipped = spec.sha.as_bytes().to_vec();
    flipped[0] = if flipped[0] == b'0' { b'1' } else { b'0' };
    let flipped = String::from_utf8(flipped).unwrap();
    let stale_pin = refused(gpu.railgun_register_pinned_object(
        static_str(&spec.module),
        std::sync::Arc::from(image.as_slice()),
        &flipped,
        &receipt,
        &syms,
    ));
    let mut bad = image.clone();
    let mid = bad.len() / 2;
    bad[mid] ^= 1;
    let stale_object = refused(gpu.railgun_register_pinned_object(
        static_str(&spec.module),
        std::sync::Arc::from(bad.as_slice()),
        &spec.sha,
        &receipt,
        &syms,
    ));
    let wrong_symbol = refused(gpu.railgun_register_pinned_object(
        static_str(&spec.module),
        std::sync::Arc::from(image.as_slice()),
        &spec.sha,
        &receipt,
        &["not_a_symbol_of_this_object"],
    ));
    let all = [&stale_pin, &stale_object, &wrong_symbol]
        .iter()
        .all(|v| v["refused"] == json!(true));
    Ok((
        json!({"stale_pin": stale_pin, "stale_object": stale_object, "uncertified_symbol": wrong_symbol, "pass": all}),
        all,
    ))
}

pub fn elapsed_s(t: Instant) -> f64 {
    t.elapsed().as_secs_f64()
}
