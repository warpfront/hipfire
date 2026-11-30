// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! The plan guard of the owned railgun lowering.
//!
//! A caller hands the owned lowering a [`Pm4Plan`]. Nothing in the lowering
//! used to prove that plan is the program's own: a plan with a dropped
//! boundary (or one weakened below its arch table's row) lowered and ran, and
//! produced wrong output (`receipts/m2hilo/OWNED-GFX1100.md`, dropped-boundary
//! variant 2). [`check_plan_floor`] re-derives, from the program's certified
//! effects alone, the least visibility each boundary must carry, and refuses
//! a plan below it.
//!
//! The derivation is independent of [`crate::plan::plan`]: a boundary is
//! required before node `j` iff `j` shares a resource with a node issued since
//! the last waiting boundary and at least one of the two effects writes it
//! (RAW, WAR, WAW), or `j` stores into a resource an earlier node loaded
//! through VMEM with no system acquire since (the gfx12 writer-side hazard).
//! A required boundary must [`cover`](Visibility::covers) the arch
//! [`CacheTable`] row of every hazard it answers. The table row is the floor
//! whether or not a G4 receipt is attached: receipts never change a row's
//! visibility, so a receipted tier-D plan and a strict plan both pass, and a
//! plan below the row is refused. A stronger plan is always legal.
//!
//! "Since the last waiting boundary" is read off the plan under test (a
//! boundary that waits retires everything before it); a dropped wait therefore
//! keeps earlier writers open and shows up as a missing boundary later.
//! The owned lowering refuses `CpSkip` bodies, so the derivation treats every
//! body as executed, which is the stronger reading.

use std::collections::HashMap;
use std::fmt;

use crate::kernel::{KernelProgram, MemClass};
use crate::plan::{CacheTable, Hazard, Pm4Plan, Rung, Visibility};
use crate::ResourceId;

/// Why a plan was refused. Raised before any device work.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlanGuardError {
    /// The table belongs to another arch than the program.
    TableArch { program: String, table: String },
    /// The program's arch has no cache table, so there is no floor to check
    /// against.
    NoTable { arch: String },
    /// The plan is not one segment over the program, or has no boundary per
    /// node.
    Shape {
        nodes: usize,
        segments: usize,
        boundaries: usize,
    },
    /// The boundary before `node` lacks what its hazards require.
    Weaker {
        node: usize,
        /// `(hazard, producer node, resource id)` that required it.
        hazards: Vec<(Hazard, usize, u32)>,
        required: Visibility,
        actual: Visibility,
    },
}

impl fmt::Display for PlanGuardError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TableArch { program, table } => {
                write!(f, "plan guard: program arch {program}, cache table {table}")
            }
            Self::NoTable { arch } => write!(f, "plan guard: no cache table for arch {arch}"),
            Self::Shape {
                nodes,
                segments,
                boundaries,
            } => write!(
                f,
                "an owned window lowers exactly one segment over {nodes} nodes \
                 ({segments} segments, {boundaries} boundaries)"
            ),
            Self::Weaker {
                node,
                hazards,
                required,
                actual,
            } => {
                let why: Vec<String> = hazards
                    .iter()
                    .map(|(h, producer, resource)| {
                        format!("{h:?} on resource {resource} from node {producer}")
                    })
                    .collect();
                write!(
                    f,
                    "plan guard: the boundary before node {node} is weaker than the arch \
                     cache table requires: required wait_idle={} acquire={:?}, plan has \
                     wait_idle={} acquire={:?} ({})",
                    required.wait_idle,
                    required.acquire,
                    actual.wait_idle,
                    actual.acquire,
                    why.join("; ")
                )
            }
        }
    }
}

impl std::error::Error for PlanGuardError {}

/// Refuse `plan` unless every boundary covers the table-row visibility of the
/// hazards `program`'s effects create there. See the module docs.
pub fn check_plan_floor(
    program: &KernelProgram,
    plan: &Pm4Plan,
    table: &CacheTable,
) -> Result<(), PlanGuardError> {
    if table.arch != program.arch {
        return Err(PlanGuardError::TableArch {
            program: program.arch.clone(),
            table: table.arch.clone(),
        });
    }
    let n = program.nodes.len();
    if !plan.is_single_segment(n) || plan.boundaries.len() != n {
        return Err(PlanGuardError::Shape {
            nodes: n,
            segments: plan.segments.len(),
            boundaries: plan.boundaries.len(),
        });
    }
    // Nodes issued since the last boundary of the plan that waits.
    let mut open: Vec<usize> = Vec::new();
    let mut last_vmem_load: HashMap<ResourceId, usize> = HashMap::new();
    // Node index of the latest system-acquire boundary (readers before it are
    // covered for the writer-side hazard).
    let mut last_system = 0usize;
    let mut open_group: Option<usize> = None;
    let note_loads = |j: usize, loads: &mut HashMap<ResourceId, usize>| {
        for effect in &program.nodes[j].effects {
            if effect.has(MemClass::VmemLoad) {
                loads.insert(effect.resource, j);
            }
        }
    };
    for j in 0..n {
        let group_member = program.groups.iter().position(|g| g.nodes.contains(&j));
        if j == 0 {
            open.push(0);
            open_group = group_member.filter(|&g| program.groups[g].nodes.start == 0);
            note_loads(0, &mut last_vmem_load);
            continue;
        }
        // A later member of the open co-resident group: the first member's
        // boundary answers for every member (members run concurrently).
        if let (Some(g), Some(open_g)) = (group_member, open_group) {
            if g == open_g {
                open.push(j);
                note_loads(j, &mut last_vmem_load);
                continue;
            }
        }
        let group_start = group_member.filter(|&g| program.groups[g].nodes.start == j);
        let consumers = match group_start {
            Some(g) => program.groups[g].nodes.clone(),
            None => j..j + 1,
        };
        let mut why: Vec<(Hazard, usize, u32)> = Vec::new();
        for m in consumers {
            for effect in &program.nodes[m].effects {
                for &i in &open {
                    for earlier in &program.nodes[i].effects {
                        if earlier.resource != effect.resource {
                            continue;
                        }
                        let resource = effect.resource.0;
                        if earlier.writes() && effect.reads() {
                            why.push((Hazard::Raw, i, resource));
                        }
                        if earlier.reads() && effect.writes() {
                            why.push((Hazard::War, i, resource));
                        }
                        if earlier.writes() && effect.writes() {
                            why.push((Hazard::Waw, i, resource));
                        }
                    }
                }
                if effect.has(MemClass::VmemStore) {
                    if let Some(&i) = last_vmem_load.get(&effect.resource) {
                        if i >= last_system && i < j {
                            why.push((Hazard::WarPreWriter, i, effect.resource.0));
                        }
                    }
                }
            }
        }
        why.sort();
        why.dedup();
        let required = why.iter().fold(Visibility::default(), |acc, (h, _, _)| {
            acc.join(table.row(*h).visibility)
        });
        let actual = plan.boundaries[j].visibility;
        if !actual.covers(&required) {
            return Err(PlanGuardError::Weaker {
                node: j,
                hazards: why,
                required,
                actual,
            });
        }
        if actual.wait_idle {
            open.clear();
        }
        open.push(j);
        if actual.acquire == Rung::System {
            last_system = j;
        }
        note_loads(j, &mut last_vmem_load);
        open_group = group_start;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::tests::{launch, ptr};
    use crate::kernel::{author, MemClass::*};
    use crate::plan::{plan, Boundary, RowPolicy};

    const A: u64 = 0x7000_0000;
    const B: u64 = 0x7100_0000;
    const C: u64 = 0x7200_0000;

    /// n0 loads A stores B; n1 loads B stores C (RAW on B: the down→blend
    /// shape); n2 stores A (WAR + writer-side on A).
    fn chain(arch: &str) -> KernelProgram {
        let two = vec![ptr(0, &[VmemLoad]), ptr(8, &[VmemStore])];
        let launches = vec![
            launch(&[(0, A), (8, B)], 16, two.clone()),
            launch(&[(0, B), (8, C)], 16, two),
            launch(&[(8, A)], 16, vec![ptr(8, &[VmemStore])]),
        ];
        author(arch, &launches)
    }

    fn table(arch: &str) -> CacheTable {
        CacheTable::for_arch(arch).unwrap()
    }

    const ARCHES: [&str; 2] = ["gfx1201", "gfx1100"];

    #[test]
    fn planner_derived_plans_pass_under_both_policies() {
        for arch in ARCHES {
            let p = chain(arch);
            for policy in [RowPolicy::TierD, RowPolicy::UnreceiptedSystem] {
                let pl = plan(&p, &table(arch), policy);
                check_plan_floor(&p, &pl, &table(arch)).unwrap_or_else(|e| {
                    panic!("{arch} {policy:?}: {e}");
                });
            }
        }
    }

    #[test]
    fn a_receipted_table_does_not_change_the_floor() {
        // attach_receipts only sets `g4_receipt`: a receipted weaker row is
        // the table's own row, which the guard uses.
        for arch in ARCHES {
            let mut t = table(arch);
            for row in &mut t.rows {
                row.g4_receipt = Some("receipt".into());
            }
            let p = chain(arch);
            let pl = plan(&p, &t, RowPolicy::TierD);
            check_plan_floor(&p, &pl, &table(arch)).unwrap();
        }
    }

    #[test]
    fn a_dropped_down_to_blend_boundary_is_refused() {
        for arch in ARCHES {
            let p = chain(arch);
            let mut pl = plan(&p, &table(arch), RowPolicy::UnreceiptedSystem);
            // The e8d9508e60 variant: the dependent boundary replaced by
            // {wait_idle:false, acquire:None} with no edges.
            pl.boundaries[1] = Boundary {
                visibility: Visibility::default(),
                edges: Vec::new(),
                split: false,
            };
            match check_plan_floor(&p, &pl, &table(arch)) {
                Err(PlanGuardError::Weaker {
                    node: 1, hazards, ..
                }) => {
                    assert!(hazards.iter().any(|h| h.0 == Hazard::Raw), "{hazards:?}")
                }
                other => panic!("{arch}: {other:?}"),
            }
        }
    }

    #[test]
    fn a_boundary_below_the_table_row_is_refused() {
        for arch in ARCHES {
            let p = chain(arch);
            for weaker in [
                Visibility {
                    wait_idle: true,
                    acquire: Rung::None,
                    pre_writer: false,
                },
                Visibility {
                    wait_idle: false,
                    acquire: Rung::System,
                    pre_writer: false,
                },
            ] {
                let mut pl = plan(&p, &table(arch), RowPolicy::TierD);
                pl.boundaries[1].visibility = weaker;
                assert!(
                    matches!(
                        check_plan_floor(&p, &pl, &table(arch)),
                        Err(PlanGuardError::Weaker { node: 1, .. })
                    ),
                    "{arch} {weaker:?}"
                );
            }
        }
    }

    #[test]
    fn a_stronger_plan_is_legal() {
        for arch in ARCHES {
            let p = chain(arch);
            let mut pl = plan(&p, &table(arch), RowPolicy::TierD);
            for b in pl.boundaries.iter_mut().skip(1) {
                b.visibility = Visibility {
                    wait_idle: true,
                    acquire: Rung::System,
                    pre_writer: false,
                };
            }
            check_plan_floor(&p, &pl, &table(arch)).unwrap();
        }
    }

    #[test]
    fn a_plan_reordered_from_another_program_is_refused() {
        for arch in ARCHES {
            // The plan of the chain with its last two nodes swapped, applied
            // to the original: the RAW boundary of n1 is missing.
            let p = chain(arch);
            let two = vec![ptr(0, &[VmemLoad]), ptr(8, &[VmemStore])];
            let swapped = author(
                arch,
                &[
                    launch(&[(0, A), (8, B)], 16, two.clone()),
                    launch(&[(8, A)], 16, vec![ptr(8, &[VmemStore])]),
                    launch(&[(0, B), (8, C)], 16, two),
                ],
            );
            let mut pl = plan(&swapped, &table(arch), RowPolicy::UnreceiptedSystem);
            pl.boundaries[1].visibility = Visibility::default();
            assert!(
                check_plan_floor(&p, &pl, &table(arch)).is_err(),
                "{arch}: reordered plan accepted"
            );
        }
    }

    #[test]
    fn independent_nodes_need_no_boundary() {
        for arch in ARCHES {
            let launches = vec![
                launch(&[(0, A)], 16, vec![ptr(0, &[VmemLoad])]),
                launch(&[(0, B)], 16, vec![ptr(0, &[VmemLoad])]),
            ];
            let p = author(arch, &launches);
            let pl = plan(&p, &table(arch), RowPolicy::TierD);
            assert!(pl.boundaries[1].visibility.is_empty());
            check_plan_floor(&p, &pl, &table(arch)).unwrap();
        }
    }

    #[test]
    fn shape_and_arch_mismatches_are_typed() {
        let p = chain("gfx1201");
        let mut pl = plan(&p, &table("gfx1201"), RowPolicy::TierD);
        pl.boundaries.pop();
        assert!(matches!(
            check_plan_floor(&p, &pl, &table("gfx1201")),
            Err(PlanGuardError::Shape { .. })
        ));
        let pl = plan(&p, &table("gfx1201"), RowPolicy::TierD);
        assert!(matches!(
            check_plan_floor(&p, &pl, &table("gfx1100")),
            Err(PlanGuardError::TableArch { .. })
        ));
    }
}
