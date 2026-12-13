// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! The G4 sentinel probe recipe and its outcome (G4-PORTABLE-VERDICT §3, T5).
//!
//! The sentinel is the short silicon check behind `hipfire qualify --g4`: the
//! rungs the pinned tables admit, each beside the stale control that proves
//! the row can discriminate, plus the planted faults that prove the checker
//! can trip, all at [`SENTINEL_TRIALS`] (2^14) trials, on the prebuilt probe
//! code object (no compiler at run time). Diagnostic rungs and the System
//! references are not part of it.
//!
//! The outcome can only veto. [`judge`] returns [`Outcome::Veto`] when any
//! admitted row went stale or any plant failed to trip; otherwise
//! [`Outcome::Clean`], a note that admits nothing. A run that did not produce
//! every row, or whose control stayed at 0 stale (the row cannot discriminate:
//! VOID), is [`Outcome::Incomplete`]: no evidence either way, never clean, and
//! no memo. The memo is [`crate::g4_veto`].
//!
//! The recipe repeats the (row, admitted rung, control rung) triples of the
//! pinned policies in `g4.rs` (`BACKING`, `BACKING_GFX1201`, the planted
//! faults); it never feeds admission, so a drift can only make the sentinel
//! test the wrong rung, and the tests below pin the rows.

use serde_json::Value;

/// Trials of every sentinel row (admitted, control and plant): 2^14.
pub const SENTINEL_TRIALS: u64 = 1 << 14;

/// What a recipe row is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// A rung the pinned table admits: must stay at 0 stale.
    Admitted,
    /// The discriminating weaker rung: must go stale.
    Control,
    /// A planted fault: must trip (stale).
    Plant,
}

/// One probe (row, rung) of the sentinel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Item {
    pub row: &'static str,
    pub rung: &'static str,
    pub role: Role,
}

const fn it(row: &'static str, rung: &'static str, role: Role) -> Item {
    Item { row, rung, role }
}

use Role::{Admitted as A, Control as C, Plant as P};

/// gfx11 (`BACKING` in `g4.rs`). The motif rows are gfx12 only, so the single
/// plant is the checker plant that works on both families.
const GFX11: &[Item] = &[
    it("raw_vmem", "wait_inter_node", A),
    it("raw_vmem", "wait", C),
    it("raw_smem", "wait_inter_node", A),
    it("raw_smem", "wait_vmem", C),
    it("war", "wait_inter_node", A),
    it("war", "none", C),
    it("waw", "wait_inter_node", A),
    it("waw", "none", C),
    it("war_pre_writer", "wait", A),
    it("war_pre_writer", "none", C),
    it("raw_vmem_plant_epoch", "wait_inter_node", P),
];

/// gfx12 (`BACKING_GFX1201` and its three planted faults).
const GFX12: &[Item] = &[
    it("raw_vmem", "wait_inter_node", A),
    it("raw_vmem", "wait", C),
    it("raw_smem", "wait_inter_node", A),
    it("raw_smem", "wait_vmem", C),
    it("war", "wait_inter_node", A),
    it("war", "none", C),
    it("waw", "wait_inter_node", A),
    it("waw", "none", C),
    it("war_pre_writer", "wait_inter_node", A),
    it("war_pre_writer", "none", C),
    it("pw_motif", "wait_inter_node", A),
    it("pw_motif", "none", C),
    it("pw_motif_plant_raw", "wait_inter_node", P),
    it("pw_motif_plant_epoch", "wait_inter_node", P),
    it("raw_vmem_plant_epoch", "wait_inter_node", P),
];

/// The sentinel rows for `arch`, or `None` for an arch with no pinned policy.
pub fn recipe(arch: &str) -> Option<&'static [Item]> {
    match arch {
        "gfx1100" => Some(GFX11),
        "gfx1201" => Some(GFX12),
        _ => None,
    }
}

/// The only footprint `raw_smem` runs in the sentinel: its `wait_vmem` control goes stale
/// only at small footprints (SMEM verdict V3), so the 16 KiB cell, in both layouts, is the
/// row. Every other row uses the probe's default footprints.
pub const SMEM_FOOTPRINT_BYTES: u64 = 16 << 10;

/// The footprints a sentinel row overrides, if any.
pub fn row_footprints(row: &str) -> Option<&'static [u64]> {
    const SMEM: &[u64] = &[SMEM_FOOTPRINT_BYTES];
    (row == "raw_smem").then_some(SMEM)
}

/// The probe's `--plan` argument (`row:rung,rung;row:rung`) for `items`.
pub fn plan_arg(items: &[Item]) -> String {
    let mut rows: Vec<(&str, Vec<&str>)> = Vec::new();
    for i in items {
        match rows.iter_mut().find(|(r, _)| *r == i.row) {
            Some((_, rungs)) => rungs.push(i.rung),
            None => rows.push((i.row, vec![i.rung])),
        }
    }
    rows.iter()
        .map(|(r, rungs)| format!("{r}:{}", rungs.join(",")))
        .collect::<Vec<_>>()
        .join(";")
}

/// One probed (row, rung) as the probe reported it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Observed {
    pub row: String,
    pub rung: String,
    pub trials: u64,
    pub stale_trials: u64,
}

/// The observations in one probe receipt (`receipt.<arch>.<row>.json`, the
/// `row.rungs[]` entries).
pub fn observations(receipt: &Value) -> Result<Vec<Observed>, String> {
    let row = receipt.get("row").ok_or("receipt has no `row`")?;
    let name = row["row"].as_str().ok_or("receipt row has no name")?;
    row["rungs"]
        .as_array()
        .ok_or("receipt row has no rungs")?
        .iter()
        .map(|r| {
            Ok(Observed {
                row: name.to_owned(),
                rung: r["rung"].as_str().ok_or("rung has no name")?.to_owned(),
                trials: r["trials"].as_u64().ok_or("rung has no trials")?,
                stale_trials: r["stale_trials"]
                    .as_u64()
                    .ok_or("rung has no stale_trials")?,
            })
        })
        .collect()
}

/// The sentinel's result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// Record a veto: the first reasons found, one line each.
    Veto(Vec<String>),
    /// Every row behaved. A note only; it never admits.
    Clean,
    /// Rows missing or short of [`SENTINEL_TRIALS`] with nothing vetoing: no
    /// evidence either way (no memo).
    Incomplete(Vec<String>),
}

/// Judge `observed` against `items`.
pub fn judge(items: &[Item], observed: &[Observed]) -> Outcome {
    let mut veto = Vec::new();
    let mut incomplete = Vec::new();
    for i in items {
        let tag = format!("{}@{}", i.row, i.rung);
        let Some(o) = observed.iter().find(|o| o.row == i.row && o.rung == i.rung) else {
            incomplete.push(format!("{tag}: not run"));
            continue;
        };
        let full = o.trials >= SENTINEL_TRIALS;
        match i.role {
            Role::Admitted => {
                if o.stale_trials > 0 {
                    veto.push(format!(
                        "admitted {tag}: {}/{} trials stale",
                        o.stale_trials, o.trials
                    ));
                } else if !full {
                    incomplete.push(format!("admitted {tag}: only {} trials", o.trials));
                }
            }
            Role::Control | Role::Plant => {
                let what = if i.role == Role::Control {
                    "control"
                } else {
                    "plant"
                };
                if o.stale_trials == 0 {
                    if !full {
                        incomplete.push(format!("{what} {tag}: only {} trials", o.trials));
                    } else if i.role == Role::Control {
                        // The row cannot discriminate here: no evidence either way.
                        incomplete.push(format!(
                            "VOID {what} {tag}: 0/{} trials stale (the row cannot discriminate)",
                            o.trials
                        ));
                    } else {
                        veto.push(format!(
                            "{what} {tag}: 0/{} trials stale (the checker did not trip)",
                            o.trials
                        ));
                    }
                }
            }
        }
    }
    if !veto.is_empty() {
        Outcome::Veto(veto)
    } else if !incomplete.is_empty() {
        Outcome::Incomplete(incomplete)
    } else {
        Outcome::Clean
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use sha2::{Digest, Sha256};

    /// Observations that satisfy `items`: admitted clean, controls and plants stale.
    fn good(items: &[Item]) -> Vec<Observed> {
        items
            .iter()
            .map(|i| Observed {
                row: i.row.into(),
                rung: i.rung.into(),
                trials: SENTINEL_TRIALS,
                stale_trials: if i.role == Role::Admitted { 0 } else { 1000 },
            })
            .collect()
    }

    #[test]
    fn trial_count_is_two_to_the_fourteen() {
        assert_eq!(SENTINEL_TRIALS, 16384);
    }

    #[test]
    fn recipe_is_admitted_rungs_with_their_controls_and_plants_and_no_diagnostics() {
        for arch in ["gfx1100", "gfx1201"] {
            let items = recipe(arch).unwrap();
            for i in items {
                assert_ne!(i.row, "pre_writer_after_barrier", "diagnostic row");
                assert_ne!(
                    i.rung, "wait_system",
                    "System references are not sentinel rows"
                );
            }
            let n = |r| items.iter().filter(|i| i.role == r).count();
            // Every admitted rung has exactly one control on its own row.
            assert_eq!(n(Role::Admitted), n(Role::Control));
            for a in items.iter().filter(|i| i.role == Role::Admitted) {
                assert_eq!(
                    items
                        .iter()
                        .filter(|i| i.row == a.row && i.role == Role::Control)
                        .count(),
                    1,
                    "{}",
                    a.row
                );
            }
        }
        assert_eq!(
            recipe("gfx1201")
                .unwrap()
                .iter()
                .filter(|i| i.role == Role::Plant)
                .count(),
            3
        );
        assert_eq!(
            recipe("gfx1100")
                .unwrap()
                .iter()
                .filter(|i| i.role == Role::Plant)
                .count(),
            1
        );
        assert!(recipe("gfx1030").is_none());
    }

    #[test]
    fn recipe_pins_the_admitted_rungs_of_the_shipped_policies() {
        let admitted = |arch: &str| -> Vec<(&str, &str)> {
            recipe(arch)
                .unwrap()
                .iter()
                .filter(|i| i.role == Role::Admitted)
                .map(|i| (i.row, i.rung))
                .collect()
        };
        assert_eq!(
            admitted("gfx1100"),
            [
                ("raw_vmem", "wait_inter_node"),
                ("raw_smem", "wait_inter_node"),
                ("war", "wait_inter_node"),
                ("waw", "wait_inter_node"),
                ("war_pre_writer", "wait"),
            ]
        );
        assert_eq!(
            admitted("gfx1201"),
            [
                ("raw_vmem", "wait_inter_node"),
                ("raw_smem", "wait_inter_node"),
                ("war", "wait_inter_node"),
                ("waw", "wait_inter_node"),
                ("war_pre_writer", "wait_inter_node"),
                ("pw_motif", "wait_inter_node"),
            ]
        );
    }

    #[test]
    fn plan_arg_groups_rungs_by_row_in_recipe_order() {
        assert_eq!(
            plan_arg(recipe("gfx1100").unwrap()),
            "raw_vmem:wait_inter_node,wait;raw_smem:wait_inter_node,wait_vmem;\
             war:wait_inter_node,none;waw:wait_inter_node,none;war_pre_writer:wait,none;\
             raw_vmem_plant_epoch:wait_inter_node"
        );
        let p = plan_arg(recipe("gfx1201").unwrap());
        assert!(p.ends_with(
            "pw_motif:wait_inter_node,none;pw_motif_plant_raw:wait_inter_node;\
             pw_motif_plant_epoch:wait_inter_node;raw_vmem_plant_epoch:wait_inter_node"
        ));
        assert!(!p.contains("pre_writer_after_barrier") && !p.contains("wait_system"));
    }

    #[test]
    fn well_behaved_run_is_clean_and_clean_is_not_an_admission() {
        for arch in ["gfx1100", "gfx1201"] {
            let items = recipe(arch).unwrap();
            assert_eq!(judge(items, &good(items)), Outcome::Clean);
        }
    }

    #[test]
    fn a_stale_admitted_row_vetoes() {
        let items = recipe("gfx1201").unwrap();
        let mut o = good(items);
        o.iter_mut()
            .find(|x| x.row == "raw_smem" && x.rung == "wait_inter_node")
            .unwrap()
            .stale_trials = 1;
        let Outcome::Veto(why) = judge(items, &o) else {
            panic!("expected veto")
        };
        assert_eq!(why.len(), 1);
        assert!(why[0].contains("raw_smem@wait_inter_node"));
    }

    #[test]
    fn a_control_with_zero_stale_voids_the_run_and_is_never_clean() {
        // V3 (SMEM verdict): a control that cannot go stale means the row cannot
        // discriminate, so the run is VOID (incomplete, no memo), not clean.
        for (arch, row, rung) in [
            ("gfx1100", "war", "none"),
            ("gfx1100", "raw_smem", "wait_vmem"),
            ("gfx1201", "raw_smem", "wait_vmem"),
        ] {
            let items = recipe(arch).unwrap();
            let mut o = good(items);
            o.iter_mut()
                .find(|x| x.row == row && x.rung == rung)
                .unwrap()
                .stale_trials = 0;
            let out = judge(items, &o);
            assert!(
                matches!(&out, Outcome::Incomplete(w) if w[0].contains("VOID") && w[0].contains(row)),
                "{arch} {row}@{rung}: {out:?}"
            );
            assert_ne!(out, Outcome::Clean);
            // A real veto elsewhere still wins over a VOID control.
            o.iter_mut()
                .find(|x| x.row == "waw" && x.rung == "wait_inter_node")
                .unwrap()
                .stale_trials = 3;
            assert!(matches!(judge(items, &o), Outcome::Veto(_)));
        }
    }

    #[test]
    fn raw_smem_runs_the_16_kib_footprint_and_no_other_row_overrides() {
        assert_eq!(SMEM_FOOTPRINT_BYTES, 16 << 10);
        assert_eq!(row_footprints("raw_smem"), Some(&[16u64 << 10][..]));
        for arch in ["gfx1100", "gfx1201"] {
            for i in recipe(arch).unwrap() {
                if i.row != "raw_smem" {
                    assert_eq!(row_footprints(i.row), None, "{}", i.row);
                }
            }
        }
    }

    #[test]
    fn a_planted_fault_that_does_not_trip_vetoes() {
        let items = recipe("gfx1201").unwrap();
        for plant in [
            "pw_motif_plant_raw",
            "pw_motif_plant_epoch",
            "raw_vmem_plant_epoch",
        ] {
            let mut o = good(items);
            o.iter_mut().find(|x| x.row == plant).unwrap().stale_trials = 0;
            assert!(
                matches!(judge(items, &o), Outcome::Veto(w) if w[0].contains(plant)),
                "{plant}"
            );
        }
    }

    #[test]
    fn missing_or_short_rows_are_incomplete_not_clean_and_a_veto_wins() {
        let items = recipe("gfx1100").unwrap();
        let mut o = good(items);
        o.pop();
        assert!(matches!(judge(items, &o), Outcome::Incomplete(_)));
        let mut o = good(items);
        o[0].trials = 100;
        assert!(matches!(judge(items, &o), Outcome::Incomplete(_)));
        // A short control that is already stale is enough evidence.
        let mut o = good(items);
        o[1].trials = 100;
        assert_eq!(judge(items, &o), Outcome::Clean);
        // A veto is not hidden by a missing row.
        let mut o = good(items);
        o.pop();
        o[0].stale_trials = 5;
        assert!(matches!(judge(items, &o), Outcome::Veto(_)));
    }

    #[test]
    fn observations_read_the_probe_receipt() {
        let r = json!({"row": {"row": "war", "rungs": [
            {"rung": "wait_inter_node", "trials": 16384, "stale_trials": 0, "stale": false},
            {"rung": "none", "trials": 16384, "stale_trials": 9000, "stale": true}]}});
        let o = observations(&r).unwrap();
        assert_eq!(o.len(), 2);
        assert_eq!(
            (o[1].row.as_str(), o[1].rung.as_str(), o[1].stale_trials),
            ("war", "none", 9000)
        );
        assert!(observations(&json!({})).is_err());
    }

    fn hex(b: &[u8]) -> String {
        Sha256::digest(b)
            .iter()
            .map(|x| format!("{x:02x}"))
            .collect()
    }

    /// The prebuilt code objects must be the committed source's: a `.hip` edit
    /// without a rebuild fails here.
    #[test]
    fn prebuilt_objects_match_the_probe_source() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
        let m: Value =
            serde_json::from_slice(&std::fs::read(dir.join("g4_probe.prebuilt.json")).unwrap())
                .unwrap();
        let src = std::fs::read(dir.join("g4_probe.hip")).unwrap();
        assert_eq!(m["source_sha256"].as_str().unwrap(), hex(&src));
        for arch in ["gfx1100", "gfx1201"] {
            let o = &m["objects"][arch];
            let bytes = std::fs::read(dir.join(o["file"].as_str().unwrap())).unwrap();
            assert_eq!(o["sha256"].as_str().unwrap(), hex(&bytes), "{arch}");
            // `hipcc --genco` writes a clang offload bundle, which the probe's own compile
            // path loads unchanged.
            assert!(bytes.starts_with(b"__CLANG_OFFLOAD_BUNDLE__"), "{arch}");
        }
    }
}
