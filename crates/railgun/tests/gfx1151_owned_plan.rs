// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! `plan_gfx1151_pm_twins` (I2 ticket A): the strict exact-gfx1151 plan of a
//! real MQ6 four-node program authored from the checked-in native receipt.
//! CPU only; the addresses are host-only and never submitted.

use railgun::kernel::{CondLowering, Conditional, KernelProgram, Lowering};
use railgun::mq6::{self, Mq6Facts, Mq6Op, Mq6Part, Mq6Span};
use railgun::plan::{
    gfx1151_pm_twins_kill_table, gfx1151_pm_twins_table, plan_gfx1151_kill_sizing,
    plan_gfx1151_pm_twins, CacheTable, Edge, Hazard, Pm4Op, Rung, Visibility,
    GFX1151_KILL_SIZING_EVIDENCE, GFX1151_PM_TWINS_EVIDENCE,
};
use railgun::{Binding, ResourceId};
use railgun_corpus::Hit;

const K: u32 = 256;
const BATCH: u32 = 2;

fn facts() -> Mq6Facts {
    let mut value: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/native_mq6_hit.json")).unwrap();
    let hit = Hit {
        record: serde_json::from_value(value["record"].take()).unwrap(),
        receipt: serde_json::from_value(value["receipt"].take()).unwrap(),
    };
    Mq6Facts::from_hit(&hit).unwrap()
}

fn span(address: u64, bytes: u64) -> Mq6Span {
    Mq6Span {
        address,
        allocation: Binding {
            base: address,
            bytes,
        },
        bytes,
    }
}

/// Each call is its own allocation: W0..W3, X, U, V, T, Y never share a base.
fn weight(slot: u64, m: u32) -> Mq6Span {
    span(
        0x1000_0000 + slot * 0x10_0000,
        u64::from(m) * u64::from(K / 256) * 200,
    )
}

fn activations(slot: u64) -> Mq6Span {
    span(
        0x4000_0000 + slot * 0x10_0000,
        u64::from(BATCH) * u64::from(K) * 4,
    )
}

fn output(slot: u64, m: u32) -> Mq6Span {
    span(
        0x8000_0000 + slot * 0x10_0000,
        u64::from(BATCH) * u64::from(m) * 4,
    )
}

fn single(weight: Mq6Span, x: Mq6Span, output: Mq6Span, m: u32) -> Mq6Op {
    Mq6Op::Single {
        part: Mq6Part { weight, output, m },
        x,
        k: K,
        batch: BATCH,
    }
}

struct Fixture {
    program: KernelProgram,
    t: u32,
    y: u32,
}

/// T = W0·X; Y = W1·T; T = W2·U; T = W3·V.
fn four_node() -> Fixture {
    let t = output(0, 256);
    let y = output(1, 19);
    let ops = [
        single(weight(0, 256), activations(0), t, 256),
        single(weight(1, 19), t, y, 19),
        single(weight(2, 256), activations(1), t, 256),
        single(weight(3, 256), activations(2), t, 256),
    ];
    let program = mq6::author(&facts(), &ops).unwrap();
    let written = |node: usize| {
        program.nodes[node]
            .effects
            .iter()
            .find(|e| e.arg_offset == 16)
            .unwrap()
            .resource
            .0
    };
    let (t, y) = (written(0), written(1));
    assert_ne!(t, y);
    assert_eq!(written(2), t);
    assert_eq!(written(3), t);
    Fixture { program, t, y }
}

const STRICT: Visibility = Visibility {
    wait_idle: true,
    acquire: Rung::System,
    pre_writer: false,
};

fn edge(producer: usize, consumer: usize, hazard: Hazard, resource: u32) -> Edge {
    Edge {
        producer,
        consumer,
        hazard,
        resource,
    }
}

#[test]
fn four_node_fixture_has_raw_war_waw_edges_and_strict_boundaries() {
    let Fixture { program, t, y } = four_node();
    assert_ne!(t, y);
    let grids: Vec<_> = program.nodes.iter().map(|n| n.grid).collect();
    assert_eq!(grids, [[64, 1, 1], [5, 1, 1], [64, 1, 1], [64, 1, 1]]);

    let plan = plan_gfx1151_pm_twins(&program).unwrap();
    assert!(plan.is_single_segment(4));
    assert!(plan.skips.is_empty() && plan.groups.is_empty());
    assert!(plan.pending.is_empty());

    let b = &plan.boundaries;
    assert_eq!(b.len(), 4);
    // Entry: the IB's system acquire, no wait, no edges.
    assert!(b[0].split && b[0].edges.is_empty());
    assert_eq!(b[0].visibility.acquire, Rung::System);
    assert!(!b[0].visibility.wait_idle);

    assert_eq!(b[1].edges, [edge(0, 1, Hazard::Raw, t)]);
    assert_eq!(b[1].visibility, STRICT);

    assert_eq!(
        b[2].edges,
        [
            edge(1, 2, Hazard::War, t),
            edge(1, 2, Hazard::WarPreWriter, t)
        ]
    );
    assert_eq!(
        b[2].visibility,
        Visibility {
            pre_writer: true,
            ..STRICT
        }
    );

    assert_eq!(b[3].edges, [edge(2, 3, Hazard::Waw, t)]);
    assert_eq!(b[3].visibility, STRICT);

    for hazard in [Hazard::Raw, Hazard::War, Hazard::Waw, Hazard::WarPreWriter] {
        assert_eq!(plan.rows_used[&hazard], 1, "{hazard:?}");
    }
    let counts = plan.counts();
    assert_eq!(
        (
            counts.waits,
            counts.system,
            counts.inter_node,
            counts.pre_writer
        ),
        (3, 3, 0, 1)
    );
    assert_eq!(counts.elided, 0);

    // Census: 4 dispatches; entry + 3 boundaries + exit.
    let ops = plan.segment_ops(&plan.segments[0]);
    let dispatches: Vec<_> = ops
        .iter()
        .filter_map(|op| match op {
            Pm4Op::Dispatch(n) => Some(*n),
            _ => None,
        })
        .collect();
    assert_eq!(dispatches, [0, 1, 2, 3]);
    let boundaries: Vec<_> = ops
        .iter()
        .filter_map(|op| match op {
            Pm4Op::Boundary(v) => Some(*v),
            _ => None,
        })
        .collect();
    assert_eq!(boundaries.len(), 3);
    assert!(boundaries
        .iter()
        .all(|v| v.wait_idle && v.acquire == Rung::System));
    assert_eq!(ops.first(), Some(&Pm4Op::Entry));
    assert_eq!(ops.last(), Some(&Pm4Op::Exit));
    assert_eq!(ops.len(), 4 + 3 + 2);
}

#[test]
fn independent_and_covered_edges_emit_no_boundary() {
    // Independent: separate weights, inputs and outputs.
    let ops = [
        single(weight(0, 256), activations(0), output(0, 256), 256),
        single(weight(1, 19), activations(1), output(1, 19), 19),
    ];
    let program = mq6::author(&facts(), &ops).unwrap();
    let plan = plan_gfx1151_pm_twins(&program).unwrap();
    assert!(plan.boundaries[1].visibility.is_empty());
    assert!(plan.boundaries[1].edges.is_empty());
    assert_eq!(plan.counts().elided, 1);
    assert!(plan.rows_used.is_empty());
    let ops = plan.segment_ops(&plan.segments[0]);
    assert!(!ops.iter().any(|op| matches!(op, Pm4Op::Boundary(_))));

    // Covered: node 2 reads T again, but node 1's boundary already ordered
    // node 0's write of T, and node 2 touches nothing node 1 wrote.
    let t = output(0, 256);
    let ops = [
        single(weight(0, 256), activations(0), t, 256),
        single(weight(1, 19), t, output(1, 19), 19),
        single(weight(2, 19), t, output(2, 19), 19),
    ];
    let program = mq6::author(&facts(), &ops).unwrap();
    let plan = plan_gfx1151_pm_twins(&program).unwrap();
    assert_eq!(plan.boundaries[1].visibility, STRICT);
    assert_eq!(plan.boundaries[1].edges.len(), 1);
    assert!(plan.boundaries[2].visibility.is_empty());
    assert!(plan.boundaries[2].edges.is_empty());
    assert_eq!(plan.counts().elided, 1);
}

#[test]
fn only_exact_gfx1151_is_planned_and_for_arch_is_unchanged() {
    let Fixture { mut program, .. } = four_node();
    for arch in [
        "gfx1100", "gfx1150", "gfx1201", "GFX1151", "gfx1151 ", "gfx11",
    ] {
        program.arch = arch.to_owned();
        let err = plan_gfx1151_pm_twins(&program).unwrap_err();
        assert!(err.contains("gfx1151"), "{arch}: {err}");
    }
    program.arch = "gfx1151".to_owned();
    assert!(plan_gfx1151_pm_twins(&program).is_ok());
    // The generic lookup still has no gfx1151 rows.
    assert!(CacheTable::for_arch("gfx1151").is_none());
}

#[test]
fn conditional_group_pending_and_degenerate_programs_are_refused() {
    let Fixture { program, .. } = four_node();

    let mut conditional = program.clone();
    conditional.nodes[2].lowering = Lowering::Conditional {
        reason: "bind witness unconsumed".to_owned(),
    };
    assert!(plan_gfx1151_pm_twins(&conditional).is_err());

    let mut guarded = program.clone();
    guarded.conditionals.push(Conditional {
        flag: ResourceId(0),
        body: 1..2,
        lowering: CondLowering::KernelGuard,
    });
    assert!(plan_gfx1151_pm_twins(&guarded).is_err());

    let mut skip = program.clone();
    skip.conditionals.push(Conditional {
        flag: ResourceId(0),
        body: 1..2,
        lowering: CondLowering::CpSkip,
    });
    assert!(plan_gfx1151_pm_twins(&skip).is_err());

    let mut pending = program.clone();
    pending.nodes[1].lowering = Lowering::LabPending {
        pending: "lab: differential-verified, certificate pending".to_owned(),
    };
    assert!(plan_gfx1151_pm_twins(&pending).is_err());

    for lowering in [
        Lowering::Graph {
            reason: "x".to_owned(),
        },
        Lowering::HipDirect {
            reason: "x".to_owned(),
        },
    ] {
        let mut split = program.clone();
        split.nodes[1].lowering = lowering;
        assert!(plan_gfx1151_pm_twins(&split).is_err());
    }

    let mut zero_grid = program.clone();
    zero_grid.nodes[0].grid = [0, 1, 1];
    assert!(plan_gfx1151_pm_twins(&zero_grid).is_err());

    let mut no_segment = program.clone();
    no_segment.nodes[0].segment_bytes = None;
    assert!(plan_gfx1151_pm_twins(&no_segment).is_err());

    let mut empty = program;
    empty.nodes.clear();
    assert!(plan_gfx1151_pm_twins(&empty).is_err());
}

#[test]
fn evidence_label_names_the_missing_receipt() {
    assert_eq!(
        GFX1151_PM_TWINS_EVIDENCE,
        "conservative, no Halo G4 receipt"
    );
}

fn chain(n: usize) -> KernelProgram {
    let ops: Vec<Mq6Op> = (0..n)
        .map(|i| {
            let x = if i == 0 {
                activations(0)
            } else {
                output(i as u64 - 1, 256)
            };
            single(weight(i as u64, 256), x, output(i as u64, 256), 256)
        })
        .collect();
    mq6::author(&facts(), &ops).unwrap()
}

#[test]
fn kill_plan_has_the_strict_boundary_set_and_differs_only_in_internal_acquire() {
    let Fixture { program, .. } = four_node();
    let strict = plan_gfx1151_pm_twins(&program).unwrap();
    let kill = plan_gfx1151_kill_sizing(&program).unwrap();
    assert!(kill.is_single_segment(4));
    assert!(kill.skips.is_empty() && kill.groups.is_empty() && kill.pending.is_empty());
    assert_eq!(kill.rows_used, strict.rows_used);
    assert_eq!(kill.boundaries.len(), strict.boundaries.len());
    // Entry boundary unchanged: the System entry acquire.
    assert_eq!(
        kill.boundaries[0].visibility,
        strict.boundaries[0].visibility
    );
    assert_eq!(kill.boundaries[0].visibility.acquire, Rung::System);
    assert_eq!(kill.boundaries[0].split, strict.boundaries[0].split);
    for (i, (k, s)) in kill.boundaries.iter().zip(&strict.boundaries).enumerate() {
        assert_eq!(k.edges, s.edges, "edges {i}");
        assert_eq!(k.split, s.split, "split {i}");
        assert_eq!(k.visibility.wait_idle, s.visibility.wait_idle, "wait {i}");
        assert_eq!(k.visibility.pre_writer, s.visibility.pre_writer, "pre {i}");
        if i > 0 && !s.visibility.is_empty() {
            assert_eq!(s.visibility.acquire, Rung::System);
            assert_eq!(k.visibility.acquire, Rung::InterNode, "internal {i}");
        } else {
            assert_eq!(k.visibility, s.visibility, "unchanged {i}");
        }
    }
    let counts = kill.counts();
    assert_eq!((counts.system, counts.inter_node), (0, 3));
    let table = gfx1151_pm_twins_kill_table();
    assert_eq!(table.arch, "gfx1151");
    assert!(table
        .rows
        .iter()
        .all(|r| r.evidence == GFX1151_KILL_SIZING_EVIDENCE && r.g4_receipt.is_none()));
    assert!(gfx1151_pm_twins_table()
        .rows
        .iter()
        .all(|r| r.visibility.acquire == Rung::System));
}

#[test]
fn dependent_chain_of_n_nodes_has_n_minus_one_inter_node_boundaries() {
    for n in [2usize, 3, 8] {
        let program = chain(n);
        let strict = plan_gfx1151_pm_twins(&program).unwrap();
        let kill = plan_gfx1151_kill_sizing(&program).unwrap();
        let internal = |plan: &railgun::plan::Pm4Plan, rung: Rung| {
            plan.boundaries
                .iter()
                .skip(1)
                .filter(|b| b.visibility.wait_idle && b.visibility.acquire == rung)
                .count()
        };
        assert_eq!(internal(&strict, Rung::System), n - 1, "n={n}");
        assert_eq!(internal(&kill, Rung::InterNode), n - 1, "n={n}");
        assert_eq!(internal(&kill, Rung::System), 0, "n={n}");
    }
}

#[test]
fn kill_plan_refuses_what_the_strict_plan_refuses() {
    let Fixture { mut program, .. } = four_node();
    program.arch = "gfx1100".to_owned();
    assert!(plan_gfx1151_kill_sizing(&program).is_err());
}

#[test]
fn each_variant_is_floored_by_its_own_table() {
    use railgun::planguard::check_plan_floor;
    let Fixture { program, .. } = four_node();
    let strict_table = gfx1151_pm_twins_table();
    let kill_table = gfx1151_pm_twins_kill_table();
    let strict = plan_gfx1151_pm_twins(&program).unwrap();
    let kill = plan_gfx1151_kill_sizing(&program).unwrap();
    assert!(check_plan_floor(&program, &strict, &strict_table).is_ok());
    assert!(check_plan_floor(&program, &kill, &kill_table).is_ok());
    // A stronger plan is legal against the weaker floor.
    assert!(check_plan_floor(&program, &strict, &kill_table).is_ok());
    // The inter-node plan is below the strict floor.
    assert!(check_plan_floor(&program, &kill, &strict_table).is_err());
    // A dropped wait or boundary is below both floors.
    for plan in [&strict, &kill] {
        let mut no_wait = plan.clone();
        no_wait.boundaries[1].visibility.wait_idle = false;
        let mut dropped = plan.clone();
        dropped.boundaries[1].visibility = Visibility::default();
        for weak in [&no_wait, &dropped] {
            assert!(check_plan_floor(&program, weak, &kill_table).is_err());
            assert!(check_plan_floor(&program, weak, &strict_table).is_err());
        }
    }
}
