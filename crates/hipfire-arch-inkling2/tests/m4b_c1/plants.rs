// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! C1 plants (verdict change 6, gate 2) and the program-structure discovery they were designed from.
//!
//! Every plant is injected by one of the closed mechanisms and judged by the full-state comparator against the
//! stock reference E of the same step, and every plant has a CONTROL in the same job: the same harness, the same
//! pre-state, the same position, the plant switched off, which must run to commit and compare with zero
//! differences. A plant passes only if the control passed AND the comparator localised the plant where the
//! injected defect must first show.
//!
//! * (a) a lab COPY of the authored program is mutated (kernarg pointer / node list), then pushed through the
//!   real admission (ledger, strict plan, G4 attach, lowering with planguard) and the real transport
//!   (`prepare_owned`, `run_admitted`). No (a) plant writes outside its own plane: the red zones are verified
//!   after every plant run.
//! * (b) the staged record is mutated: `run_admitted` stages `(token, pos)` into the arena record, so a wrong
//!   token or a wrong position IS a mutated staged record (same key, same addresses).
//! * (a, plan) the program is intact but the PLAN is mutated (dropped / weakened boundary): the planguard of the
//!   owned lowering and the independent floor check must refuse, with exact node coordinates, before any
//!   packet is built or submitted.
//!
//! On exact gfx1151 (Halo) the program-mutation plants and the staged-record plants run unchanged through the
//! arch-generic lab host (the node symbols are shared). The plan plants take the strict `plan_gfx1151_pm_twins`
//! plan and the strict Halo table and refuse through `check_plan_floor` only: the Halo window owner re-plans
//! internally, so a mutated plan can not reach its lowering (the stream gate is pinned by the rdna-compute
//! `halo_pm_*` CPU tests). The G4-attach plant (`weakened_boundary_admission`) is not run there.
//!
//! Detail of the injected defects (all on the step at [`PLANT_POS`] = 1024, the SWA ring wrap, so visit 0 writes
//! ring slot 0 and the full visits write row 1024):
//!
//! | plant | mutation |
//! |---|---|
//! | `stale_pos` | staged position is `p - 1` (host cursor aligned so the step commits) |
//! | `stale_token` | staged token is another token (stale embedding) |
//! | `wrong_kv_slot_full` | K write destination of a full visit, plane 0, shifted by one row |
//! | `wrong_kv_slot_swa` | V write destination of an SWA visit, plane 0, shifted by one ring row |
//! | `missing_kv_write` | Q8: the V ring-write node of visit 0 is removed. F16: the write is fused in the attention-post kernel (no node to drop), so its V destination of a full visit is redirected to the last, unused row of the SAME plane: the slot row is never written (missing) and an unused row is dirtied |
//! | `conv_skip` / `conv_double` | the conv-update node of visit 0 removed / duplicated |
//! | `expert_swap` | the expert gate/up tables of visits 0 and 1 swapped (arg and effect) |
//! | `missing_softcap` | the final `logit_softcap_f32` node removed |
//! | `dropped_boundary` / `weakened_boundary` | plan mutations (below) |

use std::collections::BTreeMap;

use hip_bridge::memory_effects;
use hipfire_arch_inkling2::owned_program::strict_table;
use hipfire_arch_inkling2::owned_route::HostPrepared;
use hipfire_arch_inkling2::plan_decode_step;
use hipfire_arch_inkling2::railgun_decode::RunOutcome;
use hipfire_arch_inkling2::Inkling2KvCodec;
use railgun::kernel::{Arg, KernelProgram};
use railgun::plan::{plan, plan_gfx1151_pm_twins, CacheTable, RowPolicy, Rung, Visibility};
use railgun::planguard::{check_plan_floor, PlanGuardError};
use rdna_compute::owned_subst::OwnedArch;
use serde_json::{json, Value};

use super::host::{self, LabHost, Mutation, Probe};
use super::{codec_tag, Cell};
use crate::oracle::poison;
use crate::{
    compare_checked, get, restore, snapshot, Classes, Cov, Layout, Owner, Rec, SlabMode, Snap,
    WriteSet, SEED_E_A,
};

/// The step every plant runs: the SWA ring wrap.
pub const PLANT_POS: usize = 1024;

// ---------------------------------------------------------------------------
// Detection helpers over snapshots (pure)
// ---------------------------------------------------------------------------

/// `(visit, side, plane)` -> the rows whose bytes differ between `w` and `g`.
pub fn kv_diff_rows(lay: &Layout, w: &Snap, g: &Snap) -> BTreeMap<(usize, u8, usize), Vec<usize>> {
    let mut m = BTreeMap::new();
    for spec in &lay.spec.kv {
        let Owner::Kv { visit, side, plane } = spec.owner else {
            continue;
        };
        let (a, b) = (get(w, spec.owner), get(g, spec.owner));
        if a == b {
            continue;
        }
        let rb = spec.row_bytes;
        let rows: Vec<usize> = (0..spec.rows)
            .filter(|&r| a[r * rb..(r + 1) * rb] != b[r * rb..(r + 1) * rb])
            .collect();
        if !rows.is_empty() {
            m.insert((visit as usize, side, plane as usize), rows);
        }
    }
    m
}

/// The lexicographically first differing `(visit, side, plane, row)` in visit, K-then-V, plane, row order.
pub fn first_kv_diff(
    map: &BTreeMap<(usize, u8, usize), Vec<usize>>,
) -> Option<(usize, u8, usize, usize)> {
    map.iter()
        .next()
        .map(|(&(v, s, p), rows)| (v, s, p, rows[0]))
}

pub fn conv_diff_visits(lay: &Layout, w: &Snap, g: &Snap) -> Vec<usize> {
    (0..lay.spec.n_visits)
        .filter(|&v| get(w, Owner::Conv(v as u8)) != get(g, Owner::Conv(v as u8)))
        .collect()
}

pub fn logit_diffs(w: &Snap, g: &Snap) -> usize {
    match (w.logits.first(), g.logits.first()) {
        (Some(a), Some(b)) if a.len() == b.len() => a
            .iter()
            .zip(b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count(),
        _ => 0,
    }
}

// ---------------------------------------------------------------------------
// Program mutations (pure over a KernelProgram, designed from the discovery dump)
// ---------------------------------------------------------------------------

const POST: &str = "inkling2_fz_attn_post_decode_f32_own_gfx11";
const CONV: &str = "inkling2_fz_conv_res_f32";
const GU: &str = "moe_grouped_qt44_a8_sym_m1_gu";
const SOFTCAP: &str = "logit_softcap_f32";
const KV_RING_WRITE: &str = "kv_cache_write_q8_0_ring";
const KV_FULL_WRITE: &str = "kv_cache_write_q8_0";

fn only_nodes(p: &KernelProgram) -> Result<(), String> {
    if p.words.is_empty() && p.conditionals.is_empty() && p.groups.is_empty() {
        Ok(())
    } else {
        Err("the program carries words / conditionals / groups: node-list mutations would need re-indexing".into())
    }
}

fn abs_of(p: &KernelProgram, a: &Arg) -> Option<u64> {
    match a {
        Arg::Resource { resource, interior } => {
            Some(p.resources[resource.0 as usize].base + interior)
        }
        _ => None,
    }
}

/// `(node, kernarg offset)` of every pointer argument that names the base of plane `owner` and is written
/// through (a store effect on that argument).
pub fn plane_writers(p: &KernelProgram, probe: &Probe, owner: Owner) -> Vec<(usize, u32)> {
    let mut v = Vec::new();
    for (i, n) in p.nodes.iter().enumerate() {
        for (off, a) in &n.args {
            let Some(abs) = abs_of(p, a) else { continue };
            if probe.plane_of(abs) != Some((owner, 0)) {
                continue;
            }
            if n.effects.iter().any(|e| e.arg_offset == *off && e.writes()) {
                v.push((i, *off));
            }
        }
    }
    v
}

/// The first node with `symbol` that has a pointer argument naming conv history `visit`.
pub fn conv_node(p: &KernelProgram, probe: &Probe, visit: usize) -> Option<usize> {
    p.nodes.iter().position(|n| {
        n.symbol == CONV
            && n.args.iter().any(|(_, a)| {
                abs_of(p, a).and_then(|x| probe.plane_of(x)).map(|(o, _)| o)
                    == Some(Owner::Conv(visit as u8))
            })
    })
}

fn nth_symbol(p: &KernelProgram, symbol: &str, k: usize) -> Option<usize> {
    p.nodes
        .iter()
        .enumerate()
        .filter(|(_, n)| n.symbol == symbol)
        .nth(k)
        .map(|(i, _)| i)
}

fn shift_arg(p: &mut KernelProgram, node: usize, off: u32, delta: i64) -> Result<(), String> {
    let n = p.nodes.get_mut(node).ok_or("no such node")?;
    for (o, a) in &mut n.args {
        if *o == off {
            if let Arg::Resource { interior, .. } = a {
                *interior = (*interior as i64 + delta) as u64;
                return Ok(());
            }
        }
    }
    Err(format!("node {node} has no resource argument at +{off}"))
}

/// Swap the argument at `off` between two nodes and the effects that name it (resource ids follow the
/// argument), so the program stays self-consistent.
fn swap_pointer_arg(p: &mut KernelProgram, a: usize, b: usize, off: u32) -> Result<(), String> {
    let take = |p: &KernelProgram, n: usize| -> Result<(Arg, usize), String> {
        let node = &p.nodes[n];
        let (_, arg) = node
            .args
            .iter()
            .find(|(o, _)| *o == off)
            .ok_or(format!("node {n} has no argument at +{off}"))?;
        let Arg::Resource { resource, .. } = arg else {
            return Err(format!("node {n} +{off} is not a resource pointer"));
        };
        let eff = node
            .effects
            .iter()
            .position(|e| e.arg_offset == off && e.resource == *resource)
            .ok_or(format!("node {n} has no effect on its +{off} argument"))?;
        Ok((arg.clone(), eff))
    };
    let (arg_a, eff_a) = take(p, a)?;
    let (arg_b, eff_b) = take(p, b)?;
    let (Arg::Resource { resource: ra, .. }, Arg::Resource { resource: rb, .. }) = (&arg_a, &arg_b)
    else {
        unreachable!("checked above")
    };
    let (ra, rb) = (*ra, *rb);
    for (n, new_arg, new_res, eff) in [(a, arg_b.clone(), rb, eff_a), (b, arg_a.clone(), ra, eff_b)]
    {
        let node = &mut p.nodes[n];
        for (o, x) in &mut node.args {
            if *o == off {
                *x = new_arg.clone();
            }
        }
        node.effects[eff].resource = new_res;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Execution of one lab-host step
// ---------------------------------------------------------------------------

enum Outcome {
    Committed,
    Failed(String),
    Declined(String),
}

struct Exec {
    snap: Snap,
    outcome: Outcome,
}

impl Exec {
    fn committed(&self) -> bool {
        matches!(self.outcome, Outcome::Committed)
    }
    fn label(&self) -> String {
        match &self.outcome {
            Outcome::Committed => "committed".into(),
            Outcome::Failed(e) => format!("failed: {e}"),
            Outcome::Declined(e) => format!("declined: {e}"),
        }
    }
}

/// Restore `s0`, one dirty-scratch write, then the step at `p` through the lab host: build, mutate (if any),
/// admit, lower, stage, submit, wait, finish.
fn exec(
    cell: &mut Cell,
    s0: &Snap,
    p: usize,
    seed: u32,
    mutate: Option<&Mutation>,
    stage: Option<(u32, u32)>,
    cursor: Option<usize>,
) -> Exec {
    restore(&mut cell.b, &cell.gpu, s0);
    poison(&mut cell.b, &mut cell.gpu, seed);
    let tables = host::tables(&mut cell.book.borrow_mut(), &mut cell.gpu);
    let tok = cell.toks[p];
    let key = plan_decode_step(&cell.b, &cell.gpu, p)
        .expect("plan at the plant position")
        .key;
    let mut lh = LabHost {
        bundle: &mut cell.b,
        gpu: &mut cell.gpu,
        tables,
        warmed: true,
        inject: mutate,
        stage_override: stage,
        prepare_declines: Vec::new(),
    };
    let mut logits = Vec::new();
    let outcome = match lh.prepare_at(&key, p) {
        HostPrepared::Ready(mut prog) => {
            if let Some(c) = cursor {
                lh.bundle.gpu_state.as_mut().expect("gpu state").seq_pos = c;
            }
            let out = lh.run_at(&mut prog, tok, p as u32, &mut logits);
            match out {
                RunOutcome::Committed => Outcome::Committed,
                RunOutcome::Failed(f) => {
                    Outcome::Failed(format!("{:?}/{:?}: {}", f.phase, f.step, f.reason))
                }
            }
        }
        HostPrepared::Declined(d) => Outcome::Declined(format!("{:?}: {:?}", d.scope, d.reason)),
        HostPrepared::Fatal(e) => panic!("plant harness fault (not a verdict): {e}"),
    };
    let committed = matches!(outcome, Outcome::Committed);
    let snap = snapshot(
        &cell.b,
        &cell.gpu,
        false,
        if committed { vec![logits] } else { Vec::new() },
    );
    cell.check_guards("after a plant / control step (red zones)");
    Exec { snap, outcome }
}

fn state_classes(logits: bool) -> Classes {
    Classes {
        logits,
        host: true,
        kv_conv: true,
        ro: true,
        slab: SlabMode::Off,
        fa2: false,
    }
}

/// What the judge sees.
struct Judge<'a> {
    lay: &'a Layout,
    want: &'a Snap,
    got: &'a Snap,
    // (no report field: the judge works on the snapshots)
    kv: BTreeMap<(usize, u8, usize), Vec<usize>>,
    conv: Vec<usize>,
    logit_diffs: usize,
}

type JudgeFn<'a> = Box<dyn Fn(&Judge) -> Result<Value, String> + 'a>;

struct Plant<'a> {
    name: &'static str,
    mechanism: &'static str,
    mutate: Option<Box<Mutation<'a>>>,
    stage: Option<(u32, u32)>,
    cursor: Option<usize>,
    judge: JudgeFn<'a>,
}

fn first_n(m: &BTreeMap<(usize, u8, usize), Vec<usize>>, n: usize) -> Value {
    json!(m
        .iter()
        .take(n)
        .map(|(k, v)| json!({"visit": k.0, "side": k.1, "plane": k.2, "rows": v.iter().take(8).collect::<Vec<_>>()}))
        .collect::<Vec<_>>())
}

fn expect_first(j: &Judge, want: (usize, u8, usize, usize), rows: &[usize]) -> Result<(), String> {
    let first = first_kv_diff(&j.kv);
    if first != Some(want) {
        return Err(format!(
            "first KV difference {first:?}, expected {want:?} (differing rows {})",
            first_n(&j.kv, 4)
        ));
    }
    let got =
        j.kv.get(&(want.0, want.1, want.2))
            .cloned()
            .unwrap_or_default();
    if got != rows {
        return Err(format!(
            "plane (visit {}, side {}, plane {}): differing rows {got:?}, expected exactly {rows:?}",
            want.0, want.1, want.2
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The plant table
// ---------------------------------------------------------------------------

fn kv_row_bytes(lay: &Layout, owner: Owner) -> usize {
    lay.spec
        .kv
        .iter()
        .find(|k| k.owner == owner)
        .map(|k| k.row_bytes)
        .expect("plane in the layout")
}

fn plants<'a>(
    lay: &'a Layout,
    program: &'a KernelProgram,
    probe: &'a Probe,
    q8: bool,
    toks: &'a [u32],
) -> Vec<Plant<'a>> {
    let p = PLANT_POS;
    let rows_full = lay.spec.visit_rows[5];
    let rows_swa = lay.spec.visit_rows[0];
    assert!(rows_swa == 1024 && rows_full > p + 1, "plant geometry");
    let mut v: Vec<Plant<'a>> = Vec::new();

    // (b) stale position: staged `p - 1`, cursor aligned so the step commits.
    v.push(Plant {
        name: "stale_pos",
        mechanism: "b: mutated staged record",
        mutate: None,
        stage: Some((toks[p], (p - 1) as u32)),
        cursor: Some(p - 1),
        judge: Box::new(move |j| {
            // Visit 0 (SWA ring 1024): the write lands in slot 1023 instead of slot 0.
            expect_first(j, (0, 0, 0, 0), &[0, 1023])?;
            if j.got.host.gs_seq_pos != p || j.want.host.gs_seq_pos != p + 1 {
                return Err(format!("cursor {} vs {}", j.got.host.gs_seq_pos, j.want.host.gs_seq_pos));
            }
            Ok(json!({"first_kv": first_n(&j.kv, 2), "cursor": [j.want.host.gs_seq_pos, j.got.host.gs_seq_pos], "logit_diffs": j.logit_diffs}))
        }),
    });
    // (b) stale embedding: another token's row staged at the same position.
    let other = toks[p + 7];
    assert_ne!(other, toks[p]);
    v.push(Plant {
        name: "stale_token",
        mechanism: "b: mutated staged record",
        mutate: None,
        stage: Some((other, p as u32)),
        cursor: None,
        judge: Box::new(move |j| {
            expect_first(j, (0, 0, 0, 0), &[0])?;
            // Every plane that differs differs only in the written slot of its ring.
            for (k, rows) in &j.kv {
                let ring = j.lay.spec.visit_rows[k.0];
                if rows.iter().any(|r| *r != p % ring) {
                    return Err(format!(
                        "plane {k:?}: rows {rows:?} beyond the written slot {}",
                        p % ring
                    ));
                }
            }
            if j.logit_diffs == 0 {
                return Err("logits agree".into());
            }
            Ok(json!({"first_kv": first_n(&j.kv, 2), "logit_diffs": j.logit_diffs}))
        }),
    });

    // (a) wrong KV slot: full visit 5, K, plane 0 shifted +1 row.
    let k5 = Owner::Kv {
        visit: 5,
        side: 0,
        plane: 0,
    };
    let w5 = plane_writers(program, probe, k5);
    assert!(!w5.is_empty(), "no writer of {k5:?} in the program");
    let rb5 = kv_row_bytes(lay, k5) as i64;
    {
        let (n, off) = w5[0];
        v.push(Plant {
            name: "wrong_kv_slot_full",
            mechanism: "a: mutated kernarg of a lab program copy",
            mutate: Some(Box::new(move |pr| shift_arg(pr, n, off, rb5))),
            stage: None,
            cursor: None,
            judge: Box::new(move |j| {
                expect_first(j, (5, 0, 0, p), &[p, p + 1])?;
                Ok(json!({"writer": [n, off], "first_kv": first_n(&j.kv, 2), "logit_diffs": j.logit_diffs}))
            }),
        });
    }
    // (a) wrong KV slot: SWA visit 0, V, plane 0 shifted +1 ring row.
    let v0 = Owner::Kv {
        visit: 0,
        side: 1,
        plane: 0,
    };
    let w0 = plane_writers(program, probe, v0);
    assert!(!w0.is_empty(), "no writer of {v0:?} in the program");
    let rb0 = kv_row_bytes(lay, v0) as i64;
    {
        let (n, off) = w0[0];
        v.push(Plant {
            name: "wrong_kv_slot_swa",
            mechanism: "a: mutated kernarg of a lab program copy",
            mutate: Some(Box::new(move |pr| shift_arg(pr, n, off, rb0))),
            stage: None,
            cursor: None,
            judge: Box::new(move |j| {
                expect_first(j, (0, 1, 0, 0), &[0, 1])?;
                Ok(json!({"writer": [n, off], "first_kv": first_n(&j.kv, 2), "logit_diffs": j.logit_diffs}))
            }),
        });
    }

    // (a) missing KV write.
    if q8 {
        // The V ring-write node of visit 0 (a standalone node in the Q8 program) is removed.
        let (n, _) = w0[0];
        assert_eq!(program.nodes[n].symbol, KV_RING_WRITE);
        let _ = KV_FULL_WRITE;
        v.push(Plant {
            name: "missing_kv_write",
            mechanism: "a: node removed from a lab program copy",
            mutate: Some(Box::new(move |pr| {
                only_nodes(pr)?;
                if pr.nodes[n].symbol != KV_RING_WRITE {
                    return Err(format!("node {n} is {}", pr.nodes[n].symbol));
                }
                pr.nodes.remove(n);
                Ok(())
            })),
            stage: None,
            cursor: None,
            judge: Box::new(move |j| {
                expect_first(j, (0, 1, 0, 0), &[0])?;
                Ok(json!({"removed_node": n, "first_kv": first_n(&j.kv, 2), "logit_diffs": j.logit_diffs}))
            }),
        });
    } else {
        let v5 = Owner::Kv {
            visit: 5,
            side: 1,
            plane: 0,
        };
        let w = plane_writers(program, probe, v5);
        assert!(!w.is_empty(), "no writer of {v5:?}");
        let (n, off) = w[0];
        assert_eq!(program.nodes[n].symbol, POST);
        let rb = kv_row_bytes(lay, v5) as i64;
        let delta = (rows_full as i64 - 1 - p as i64) * rb;
        v.push(Plant {
            name: "missing_kv_write",
            mechanism: "a: kernarg of a lab program copy (write fused in the post kernel: redirected to the last, unused row of its own plane)",
            mutate: Some(Box::new(move |pr| shift_arg(pr, n, off, delta))),
            stage: None,
            cursor: None,
            judge: Box::new(move |j| {
                expect_first(j, (5, 1, 0, p), &[p, rows_full - 1])?;
                Ok(json!({"writer": [n, off], "first_kv": first_n(&j.kv, 2), "unused_row_dirtied": rows_full - 1, "logit_diffs": j.logit_diffs}))
            }),
        });
    }

    // (a) conv skip / double on visit 0.
    let cn = conv_node(program, probe, 0).expect("conv-update node of visit 0");
    v.push(Plant {
        name: "conv_skip",
        mechanism: "a: node removed from a lab program copy",
        mutate: Some(Box::new(move |pr| {
            only_nodes(pr)?;
            if pr.nodes[cn].symbol != CONV {
                return Err(format!("node {cn} is {}", pr.nodes[cn].symbol));
            }
            pr.nodes.remove(cn);
            Ok(())
        })),
        stage: None,
        cursor: None,
        judge: Box::new(move |j| {
            if j.conv.first() != Some(&0) {
                return Err(format!("first differing conv history {:?}, expected visit 0", j.conv.first()));
            }
            if let Some(k) = first_kv_diff(&j.kv) {
                if k.0 == 0 {
                    return Err(format!("KV of visit 0 differs ({k:?}); the conv update follows the visit's cache write"));
                }
            }
            Ok(json!({"removed_node": cn, "conv_visits_differing": j.conv.len(), "first_kv": first_n(&j.kv, 1), "logit_diffs": j.logit_diffs}))
        }),
    });
    v.push(Plant {
        name: "conv_double",
        mechanism: "a: node duplicated in a lab program copy",
        mutate: Some(Box::new(move |pr| {
            only_nodes(pr)?;
            if pr.nodes[cn].symbol != CONV {
                return Err(format!("node {cn} is {}", pr.nodes[cn].symbol));
            }
            let dup = pr.nodes[cn].clone();
            pr.nodes.insert(cn + 1, dup);
            Ok(())
        })),
        stage: None,
        cursor: None,
        judge: Box::new(move |j| {
            if j.conv.first() != Some(&0) {
                return Err(format!("first differing conv history {:?}, expected visit 0", j.conv.first()));
            }
            Ok(json!({"duplicated_node": cn, "conv_visits_differing": j.conv.len(), "logit_diffs": j.logit_diffs}))
        }),
    });

    // (a) expert swap: the gate/up tables of visits 0 and 1.
    let (g0, g1) = (
        nth_symbol(program, GU, 0).expect("gu node of visit 0"),
        nth_symbol(program, GU, 1).expect("gu node of visit 1"),
    );
    v.push(Plant {
        name: "expert_swap",
        mechanism: "a: kernarg + effect swapped in a lab program copy",
        mutate: Some(Box::new(move |pr| {
            if pr.nodes[g0].symbol != GU || pr.nodes[g1].symbol != GU {
                return Err("expert nodes moved".into());
            }
            swap_pointer_arg(pr, g0, g1, 0)
        })),
        stage: None,
        cursor: None,
        judge: Box::new(move |j| {
            if j.conv.first() != Some(&0) {
                return Err(format!("first differing conv history {:?}, expected visit 0 (the MoE output feeds its conv update)", j.conv.first()));
            }
            if let Some(k) = first_kv_diff(&j.kv) {
                if k.0 == 0 {
                    return Err(format!("KV of visit 0 differs ({k:?}); the MoE follows the cache write"));
                }
            }
            Ok(json!({"swapped_nodes": [g0, g1], "conv_visits_differing": j.conv.len(), "first_kv": first_n(&j.kv, 1), "logit_diffs": j.logit_diffs}))
        }),
    });

    // (a) missing final softcap.
    let sc = program
        .nodes
        .iter()
        .rposition(|n| n.symbol == SOFTCAP)
        .expect("softcap node");
    v.push(Plant {
        name: "missing_softcap",
        mechanism: "a: node removed from a lab program copy",
        mutate: Some(Box::new(move |pr| {
            only_nodes(pr)?;
            if pr.nodes[sc].symbol != SOFTCAP {
                return Err(format!("node {sc} is {}", pr.nodes[sc].symbol));
            }
            pr.nodes.remove(sc);
            Ok(())
        })),
        stage: None,
        cursor: None,
        judge: Box::new(move |j| {
            // Only the head differs: every plane, history and cursor is bitwise the reference's.
            if !j.kv.is_empty() || !j.conv.is_empty() {
                return Err(format!(
                    "state differs beyond the head: KV {} conv {:?}",
                    first_n(&j.kv, 2),
                    j.conv
                ));
            }
            if j.logit_diffs < 1000 {
                return Err(format!("only {} logits differ", j.logit_diffs));
            }
            Ok(json!({"removed_node": sc, "logit_diffs": j.logit_diffs}))
        }),
    });
    v
}

fn run_one(cell: &mut Cell, s0: &Snap, e_snap: &Snap, ws: &WriteSet, pl: &Plant) -> Value {
    // (the layout is shared behind an `Rc`, so the judge can borrow it while `cell` executes)
    // CONTROL: the same path, the plant off.
    let ctl = exec(cell, s0, PLANT_POS, 21, None, None, None);
    let ctl_cl = state_classes(ctl.committed());
    let mut cov = Cov::new(cell.lay.spec.n_visits);
    let ctl_rep = compare_checked(&cell.lay, e_snap, &ctl.snap, &ctl_cl, ws, &mut cov)
        .unwrap_or_else(|e| panic!("plant {} control: {e}", pl.name));
    let control_clean = ctl.committed() && ctl_rep.total == 0;
    // PLANT.
    let pr = exec(
        cell,
        s0,
        PLANT_POS,
        22,
        pl.mutate.as_deref(),
        pl.stage,
        pl.cursor,
    );
    let cl = state_classes(pr.committed());
    let rep = compare_checked(&cell.lay, e_snap, &pr.snap, &cl, ws, &mut cov)
        .unwrap_or_else(|e| panic!("plant {}: {e}", pl.name));
    let (caught, detail) = match &pr.outcome {
        Outcome::Declined(why) => (
            true,
            json!({"detector": "admission (the mutated program was refused before stage)", "reason": why}),
        ),
        _ => {
            let j = Judge {
                lay: &cell.lay,
                want: e_snap,
                got: &pr.snap,
                // (the report itself is only used for the pass count below)
                kv: kv_diff_rows(&cell.lay, e_snap, &pr.snap),
                conv: conv_diff_visits(&cell.lay, e_snap, &pr.snap),
                logit_diffs: logit_diffs(e_snap, &pr.snap),
            };
            let _ = &rep;
            match (pl.judge)(&j) {
                Ok(d) => (
                    rep.total > 0,
                    json!({"detector": "full-state comparator", "localised": d}),
                ),
                Err(e) => (
                    false,
                    json!({"detector": "full-state comparator", "not_localised": e}),
                ),
            }
        }
    };
    let ok = control_clean && caught;
    let rec = json!({
        "plant": pl.name, "mechanism": pl.mechanism, "position": PLANT_POS,
        "control": {"outcome": ctl.label(), "differences": ctl_rep.total, "clean": control_clean},
        "plant_outcome": pr.label(), "plant_differences": rep.total,
        "detail": detail, "caught": caught, "ok": ok,
    });
    cell.rec.line(rec.clone());
    rec
}

// ---------------------------------------------------------------------------
// Plan plants: dropped / weakened boundary (planguard refusal counts)
// ---------------------------------------------------------------------------

fn plan_plants(cell: &mut Cell, s0: &Snap, p: usize) -> Vec<Value> {
    if cell.halo {
        return plan_plants_halo(cell, s0, p);
    }
    // The cursor must be `p` for the program build and the plan: restore the plant pre-state.
    restore(&mut cell.b, &cell.gpu, s0);
    let tables = host::tables(&mut cell.book.borrow_mut(), &mut cell.gpu);
    let (authored, _key) = host::build(&mut cell.b, &mut cell.gpu, &tables, p)
        .unwrap_or_else(|e| panic!("plan plants: build at {p}: {e}"));
    let program = &authored.program;
    let table = CacheTable::for_arch(&program.arch).expect("cache table");
    let strict = plan(program, &table, RowPolicy::UnreceiptedSystem);
    let n = program.nodes.len();
    assert!(
        strict.is_single_segment(n),
        "the strict plan is one segment"
    );
    // CONTROL: the intact strict plan passes the floor check and lowers.
    let ctl_floor = check_plan_floor(program, &strict, &table);
    let mut ctx = cell
        .gpu
        .railgun_lowering_context()
        .expect("lowering context");
    let ctl_lower = cell.gpu.lower_railgun_window(&mut ctx, program, &strict);
    let control_clean = ctl_floor.is_ok() && ctl_lower.is_ok();
    drop(ctl_lower);
    let mut out = vec![json!({
        "plant": "boundary_plan_control", "mechanism": "a: strict plan, nothing mutated",
        "floor_check": format!("{ctl_floor:?}"), "control": {"clean": control_clean}, "ok": control_clean,
    })];
    let picks = [1usize, n / 3, n / 2, n - 2];
    let kinds = boundary_kinds();
    for (kind, vis) in kinds {
        let mut refused = 0usize;
        let mut sites = Vec::new();
        let mut lower_refused = 0usize;
        for &j in &picks {
            let mut bad = strict.clone();
            bad.boundaries[j].visibility = vis;
            let floor = check_plan_floor(program, &bad, &table);
            let at = match &floor {
                Err(PlanGuardError::Weaker { node, .. }) => Some(*node),
                _ => None,
            };
            if at == Some(j) {
                refused += 1;
            }
            // The lowering gate refuses too, before any load, allocation or submit.
            let fx = memory_effects::snapshot();
            let mut ctx2 = cell
                .gpu
                .railgun_lowering_context()
                .expect("lowering context");
            let lowered = cell.gpu.lower_railgun_window(&mut ctx2, program, &bad);
            let d = memory_effects::snapshot().since(fx);
            let nothing_ran = (d.launches, d.htod, d.dtod, d.memset) == (0, 0, 0, 0);
            let refusal = matches!(&lowered, Err(e) if e.contains("plan guard"));
            if refusal && nothing_ran {
                lower_refused += 1;
            }
            sites.push(json!({"boundary": j, "floor_refused_at": at, "lowering": lowered.as_ref().err().map(|e| e.chars().take(160).collect::<String>()), "no_launch_or_copy": nothing_ran}));
            drop(lowered);
        }
        let ok = control_clean && refused == picks.len() && lower_refused == picks.len();
        out.push(json!({
            "plant": kind, "mechanism": "a: mutated plan boundary (program intact)",
            "mutated_boundaries": picks, "planguard_floor_refusals": refused, "lowering_refusals": lower_refused,
            "refusal_counts": {"expected": picks.len(), "floor": refused, "lowering": lower_refused},
            "sites": sites, "control": {"clean": control_clean}, "caught": refused == picks.len() && lower_refused == picks.len(), "ok": ok,
        }));
    }
    // The program-level form of a weakened boundary: a node stripped of its effects. The real admission
    // (strict plan + G4 attach: every boundary must be WaitIdle + InterNode) declines it before stage.
    let strip = n / 2;
    let key = plan_decode_step(&cell.b, &cell.gpu, p).expect("plan").key;
    let tables = host::tables(&mut cell.book.borrow_mut(), &mut cell.gpu);
    let m = move |pr: &mut KernelProgram| -> Result<(), String> {
        pr.nodes[strip].effects.clear();
        Ok(())
    };
    let mut lh = LabHost {
        bundle: &mut cell.b,
        gpu: &mut cell.gpu,
        tables,
        warmed: true,
        inject: Some(&m),
        stage_override: None,
        prepare_declines: Vec::new(),
    };
    let r = lh.prepare_at(&key, p);
    let declined = matches!(&r, HostPrepared::Declined(_));
    let reason = lh.prepare_declines.first().cloned();
    out.push(json!({
        "plant": "weakened_boundary_admission", "mechanism": "a: node effects stripped in a lab program copy; strict plan + G4 attach",
        "stripped_node": strip, "declined_before_stage": declined, "reason": reason,
        "control": {"clean": control_clean}, "caught": declined, "ok": control_clean && declined,
    }));
    out
}

/// The three boundary mutations: the boundary dropped, `WaitIdle` without an acquire, an acquire without
/// `WaitIdle`.
fn boundary_kinds() -> [(&'static str, Visibility); 3] {
    [
        ("dropped_boundary", Visibility::default()),
        (
            "weakened_boundary_wait_without_acquire",
            Visibility {
                wait_idle: true,
                acquire: Rung::None,
                pre_writer: false,
            },
        ),
        (
            "weakened_boundary_acquire_without_wait",
            Visibility {
                wait_idle: false,
                acquire: Rung::System,
                pre_writer: false,
            },
        ),
    ]
}

/// Exact gfx1151: the plan plants against the strict `plan_gfx1151_pm_twins` plan (the plan admission uses) and
/// the strict Halo table. The control is the intact plan passing the floor check; each of the three boundary
/// kinds at the same four picks must be refused by `check_plan_floor` at exactly the mutated boundary. There is
/// no lowering gate here (the Halo window owner re-plans internally) and no G4-attach plant.
fn plan_plants_halo(cell: &mut Cell, s0: &Snap, p: usize) -> Vec<Value> {
    // The cursor must be `p` for the program build and the plan: restore the plant pre-state.
    restore(&mut cell.b, &cell.gpu, s0);
    let tables = host::tables(&mut cell.book.borrow_mut(), &mut cell.gpu);
    let (authored, _key) = host::build(&mut cell.b, &mut cell.gpu, &tables, p)
        .unwrap_or_else(|e| panic!("plan plants: build at {p}: {e}"));
    let program = &authored.program;
    let arch = OwnedArch::from_name(&program.arch).expect("an owned-decode arch");
    let table = strict_table(arch).unwrap_or_else(|e| panic!("plan plants: strict table: {e}"));
    let strict = plan_gfx1151_pm_twins(program)
        .unwrap_or_else(|e| panic!("plan plants: the strict gfx1151 plan: {e}"));
    let n = program.nodes.len();
    assert!(
        strict.is_single_segment(n),
        "the strict plan is one segment"
    );
    // CONTROL: the intact strict plan passes the floor check (nothing is lowered on Halo).
    let ctl_floor = check_plan_floor(program, &strict, &table);
    let control_clean = ctl_floor.is_ok();
    let mut out = vec![json!({
        "plant": "boundary_plan_control", "mechanism": "a: strict gfx1151 plan, nothing mutated",
        "floor_check": format!("{ctl_floor:?}"), "control": {"clean": control_clean}, "ok": control_clean,
    })];
    let picks = [1usize, n / 3, n / 2, n - 2];
    for (kind, vis) in boundary_kinds() {
        let mut refused = 0usize;
        let mut sites = Vec::new();
        for &j in &picks {
            let mut bad = strict.clone();
            bad.boundaries[j].visibility = vis;
            let floor = check_plan_floor(program, &bad, &table);
            let at = match &floor {
                Err(PlanGuardError::Weaker { node, .. }) => Some(*node),
                _ => None,
            };
            if at == Some(j) {
                refused += 1;
            }
            sites.push(json!({"boundary": j, "floor_refused_at": at}));
        }
        let caught = refused == picks.len();
        out.push(json!({
            "plant": kind, "mechanism": "a: mutated plan boundary (program intact)",
            "mutated_boundaries": picks, "planguard_floor_refusals": refused,
            "lowering_refusals": Value::Null,
            "refusal_counts": {"expected": picks.len(), "floor": refused, "lowering": Value::Null},
            "note": "Halo window owner re-plans internally; stream gate pinned by the rdna-compute halo_pm_* CPU tests",
            "sites": sites, "control": {"clean": control_clean}, "caught": caught, "ok": control_clean && caught,
        }));
    }
    cell.book.borrow_mut().graveyard.push(authored);
    out
}

// ---------------------------------------------------------------------------
// Entry points
// ---------------------------------------------------------------------------

pub fn run_all(cell: &mut Cell) -> Vec<Value> {
    let p = PLANT_POS;
    let s0 = cell.fresh_prefix(7000, p);
    let ws = WriteSet::new(&cell.lay.spec.visit_rows, p, p);
    // The stock reference for the step (seed A), from the same pre-state.
    let (e_snap, _) = cell.traj(
        "E_plant",
        &vec![crate::ArmId::Stock],
        SEED_E_A,
        &s0,
        (p, p),
        None,
        None,
        false,
    );
    // Reference program (structure only): the node indices the plants address.
    let tables = host::tables(&mut cell.book.borrow_mut(), &mut cell.gpu);
    restore(&mut cell.b, &cell.gpu, &s0);
    let (authored, _key) = host::build(&mut cell.b, &mut cell.gpu, &tables, p)
        .unwrap_or_else(|e| panic!("plants: reference build at {p}: {e}"));
    let probe = Probe::of(&cell.b);
    let q8 = cell.codec == Inkling2KvCodec::Q8;
    let toks = cell.toks.clone();
    // The plant table borrows the (frozen, immutable) layout while `cell` is borrowed mutably for execution.
    let lay = std::rc::Rc::clone(&cell.lay);
    let table = plants(&lay, &authored.program, &probe, q8, &toks);
    let mut out = Vec::new();
    for pl in &table {
        eprintln!("plant {} ({})", pl.name, pl.mechanism);
        let rec = run_one(cell, &s0, &e_snap, &ws, pl);
        out.push(rec);
    }
    drop(table);
    cell.book.borrow_mut().graveyard.push(authored);
    out.extend(plan_plants(cell, &s0, p));
    out
}

/// Dump the structure of the owned program of the fresh load (node list, arguments with owner labels,
/// effects) to `discover-<codec>.jsonl`.
pub fn discover(codec: Inkling2KvCodec) {
    let mut cell = Cell::new(codec, 2053);
    cell.cold_chain();
    let pos = cell.b.gpu_state.as_ref().expect("gpu state").seq_pos;
    let t = host::tables(&mut cell.book.borrow_mut(), &mut cell.gpu);
    let (authored, key) = host::build(&mut cell.b, &mut cell.gpu, &t, pos)
        .unwrap_or_else(|e| panic!("discover: build at {pos}: {e}"));
    let probe = Probe::of(&cell.b);
    let mut out = Rec::in_dir("M4BC1_OUT", &format!("discover-{}.jsonl", codec_tag(codec)));
    out.line(json!({
        "pos": pos, "bucket": [key.bucket.lo, key.bucket.hi], "kv_f16": key.recipe.kv_f16,
        "visit_rows": cell.lay.spec.visit_rows,
    }));
    for line in host::dump_program(&authored.program, &probe) {
        out.line(line);
    }
    if let Some(gs) = cell.b.gpu_state.as_mut() {
        if let Some(mut serve) = gs.decode_serve.take() {
            assert!(serve.release(&mut cell.gpu), "release of both executors");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use railgun::kernel::{KernelNode, Lowering, MemClass, ReadCache, RegionEffect};
    use railgun::{Binding, ResourceId};

    fn node(symbol: &str, args: Vec<(u32, Arg)>, eff: Vec<(u32, u32, MemClass)>) -> KernelNode {
        KernelNode {
            symbol: symbol.into(),
            kref: None,
            grid: [1, 1, 1],
            block: [64, 1, 1],
            dynamic_lds: 0,
            explicit_bytes: 16,
            segment_bytes: Some(16),
            args,
            hidden: Vec::new(),
            effects: eff
                .into_iter()
                .map(|(o, r, c)| RegionEffect {
                    arg_offset: o,
                    resource: ResourceId(r),
                    classes: vec![c],
                })
                .collect(),
            atomic_ops: Vec::new(),
            read_cache: ReadCache::NotRead,
            lowering: Lowering::Pm4,
            indexed: None,
            table: None,
            guard: None,
            arena: None,
        }
    }

    fn prog(nodes: Vec<KernelNode>) -> KernelProgram {
        KernelProgram {
            arch: "gfx1100".into(),
            resources: (0..4u64)
                .map(|i| Binding {
                    base: 0x1000_0000 * (i + 1),
                    bytes: 0x1000_0000,
                })
                .collect(),
            words: Vec::new(),
            nodes,
            conditionals: Vec::new(),
            kinds: Default::default(),
            groups: Vec::new(),
        }
    }

    fn res(r: u32, interior: u64) -> Arg {
        Arg::Resource {
            resource: ResourceId(r),
            interior,
        }
    }

    #[test]
    fn shift_moves_only_the_named_pointer_by_the_row() {
        let mut p = prog(vec![node(
            "w",
            vec![(0, res(1, 32768)), (8, res(2, 0))],
            vec![(0, 1, MemClass::VmemStore)],
        )]);
        shift_arg(&mut p, 0, 0, 256).unwrap();
        assert_eq!(p.nodes[0].args[0].1, res(1, 32768 + 256));
        assert_eq!(p.nodes[0].args[1].1, res(2, 0));
        assert!(shift_arg(&mut p, 0, 16, 1).is_err());
    }

    #[test]
    fn swap_exchanges_the_pointer_and_the_effect_resource() {
        let mut p = prog(vec![
            node("gu", vec![(0, res(1, 0))], vec![(0, 1, MemClass::SmemLoad)]),
            node("gu", vec![(0, res(2, 0))], vec![(0, 2, MemClass::SmemLoad)]),
        ]);
        swap_pointer_arg(&mut p, 0, 1, 0).unwrap();
        assert_eq!(p.nodes[0].args[0].1, res(2, 0));
        assert_eq!(p.nodes[1].args[0].1, res(1, 0));
        assert_eq!(p.nodes[0].effects[0].resource, ResourceId(2));
        assert_eq!(p.nodes[1].effects[0].resource, ResourceId(1));
    }

    #[test]
    fn node_list_mutations_refuse_a_program_with_words_or_groups() {
        let mut p = prog(vec![node("x", vec![], vec![])]);
        assert!(only_nodes(&p).is_ok());
        p.conditionals.push(railgun::kernel::Conditional {
            flag: ResourceId(0),
            body: 0..1,
            lowering: railgun::kernel::CondLowering::KernelGuard,
        });
        assert!(only_nodes(&p).is_err());
    }

    #[test]
    fn first_kv_diff_orders_by_visit_side_plane_row() {
        let mut m: BTreeMap<(usize, u8, usize), Vec<usize>> = BTreeMap::new();
        m.insert((5, 1, 0), vec![3]);
        m.insert((5, 0, 2), vec![9, 11]);
        m.insert((0, 1, 7), vec![4]);
        assert_eq!(first_kv_diff(&m), Some((0, 1, 7, 4)));
        m.remove(&(0, 1, 7));
        assert_eq!(first_kv_diff(&m), Some((5, 0, 2, 9)));
    }
}
