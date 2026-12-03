//! What a load's owned preparation did, per bucket program (`hipfire qualify --owned`).
//!
//! [`crate::decode_serve::prepare_owned_at_load`] prepares and vets every bucket's owned program before the
//! daemon reports `loaded`. This module turns what that left behind (the self-check's per-decision events,
//! the controller's declines, the load's bucket plan) into one row per bucket program, and the rows into the
//! JSON object the daemon adds to its `loaded` acknowledgement as `owned_load`. The decision is pure so the
//! CPU tests drive every row without a device.

use serde_json::{json, Value};

use crate::owned_selfcheck::{CheckEvent, CheckVerdict, K_STEPS};

/// What one bucket program's check came to.
#[derive(Clone, Debug, PartialEq)]
pub enum ProgramOutcome {
    /// A `clean` memo of the program existed: no device work.
    MemoClean { ms: f64 },
    /// The check ran on the device and the admitted and the strict plan agreed bitwise. `memo` is whether the
    /// `clean` note was recorded: a run of fewer than [`K_STEPS`] steps (a bucket narrower than the check)
    /// records none by design and still counts as clean ([`ProgramOutcome::is_clean`]); a full run whose note
    /// could not be written does not.
    Ran { ms: f64, steps: usize, memo: bool },
    /// The check ran and the plans differ (a veto is recorded).
    Veto { ms: f64, detail: String },
    /// A veto memo already applies to the program.
    MemoVeto { ms: f64, detail: String },
    /// No verdict for this bucket: its program was not prepared or its check could not give one.
    Unchecked { why: String },
}

impl ProgramOutcome {
    /// Stable spelling of the JSON `outcome` field.
    pub fn name(&self) -> &'static str {
        match self {
            Self::MemoClean { .. } => "memo_clean",
            Self::Ran { .. } if self.recorded() => "ran",
            Self::Ran { .. } => "ran_unrecorded",
            Self::Veto { .. } => "veto",
            Self::MemoVeto { .. } => "memo_veto",
            Self::Unchecked { .. } => "unchecked",
        }
    }

    /// The memo state the next load can rely on: `true` for a memo hit, a recorded `clean` note, and a short
    /// run (which records none by design).
    fn recorded(&self) -> bool {
        match self {
            Self::MemoClean { .. } => true,
            Self::Ran { steps, memo, .. } => *memo || *steps < K_STEPS,
            _ => false,
        }
    }

    /// Whether the program is vetted for the next load without a device run: clean on the device or by memo,
    /// with the memo in place.
    pub fn is_clean(&self) -> bool {
        matches!(self, Self::MemoClean { .. } | Self::Ran { .. }) && self.recorded()
    }

    pub fn is_veto(&self) -> bool {
        matches!(self, Self::Veto { .. } | Self::MemoVeto { .. })
    }
}

/// One bucket's program.
#[derive(Clone, Debug, PartialEq)]
pub struct ProgramRow {
    /// The `(lo, hi)` position bucket.
    pub bucket: (u32, u32),
    /// [`crate::owned_selfcheck::program_digest`] of the program and plan; `None` when none was computed.
    pub digest: Option<String>,
    pub outcome: ProgramOutcome,
}

/// A load's owned preparation, one row per bucket of the load.
#[derive(Clone, Debug, PartialEq)]
pub struct OwnedLoadReport {
    /// KV codec of the load (`f16` / `q8`).
    pub kv: &'static str,
    /// Prepared programs resident when the preparation ended.
    pub resident: usize,
    /// Wall ms of the whole preparation (synthetic tokens, every prepare and check; not the session reset).
    pub ms: f64,
    /// A synthetic token that did not take the expected route ends the preparation early; the rows still say
    /// why (a veto declines the route, so the second token runs on the incumbent).
    pub abandoned: Option<String>,
    pub rows: Vec<ProgramRow>,
}

/// What a load's owned preparation did.
#[derive(Clone, Debug, PartialEq)]
pub enum OwnedLoadPrep {
    /// It does not apply to this load (exact gfx1151 strict, an unqualified card, the route switched off, a
    /// load that already served a token): nothing ran and nothing needs to.
    NotApplicable(String),
    /// It ran.
    Ran(OwnedLoadReport),
}

impl OwnedLoadPrep {
    /// Programs resident after the preparation, `None` when it did not apply.
    pub fn resident(&self) -> Option<usize> {
        match self {
            Self::NotApplicable(_) => None,
            Self::Ran(r) => Some(r.resident),
        }
    }

    /// The `owned_load` object of the daemon's `loaded` acknowledgement.
    pub fn to_json(&self) -> Value {
        match self {
            Self::NotApplicable(reason) => json!({"state": "not_applicable", "reason": reason}),
            Self::Ran(r) => json!({
                "state": "ran",
                "kv": r.kv,
                "resident": r.resident,
                "ms": r.ms,
                "abandoned": r.abandoned,
                "programs": r.rows.iter().map(ProgramRow::to_json).collect::<Vec<_>>(),
            }),
        }
    }
}

impl ProgramRow {
    fn to_json(&self) -> Value {
        let mut v = json!({
            "bucket": [self.bucket.0, self.bucket.1],
            "digest": self.digest,
            "outcome": self.outcome.name(),
        });
        let o = v.as_object_mut().expect("object");
        match &self.outcome {
            ProgramOutcome::MemoClean { ms } => {
                o.insert("ms".into(), json!(ms));
            }
            ProgramOutcome::Ran { ms, steps, memo } => {
                o.insert("ms".into(), json!(ms));
                o.insert("steps".into(), json!(steps));
                o.insert("memo".into(), json!(memo));
            }
            ProgramOutcome::Veto { ms, detail } | ProgramOutcome::MemoVeto { ms, detail } => {
                o.insert("ms".into(), json!(ms));
                o.insert("detail".into(), json!(detail));
            }
            ProgramOutcome::Unchecked { why } => {
                o.insert("detail".into(), json!(why));
            }
        }
        v
    }
}

/// One row per bucket of the load, from the decisions the check recorded. `buckets` is the load's bucket plan
/// in order, each with the reason its program was declined (`None` when the controller recorded none for it).
/// The last decision recorded for a bucket speaks for it (a program re-prepared after a layout epoch is
/// decided again, by the memo); a bucket with none is `Unchecked` with its decline, else `fallback`.
pub fn build_rows(
    buckets: &[((u32, u32), Option<String>)],
    events: &[CheckEvent],
    fallback: &str,
) -> Vec<ProgramRow> {
    buckets
        .iter()
        .map(|(bucket, declined)| {
            let Some(e) = events.iter().rev().find(|e| e.bucket == Some(*bucket)) else {
                return ProgramRow {
                    bucket: *bucket,
                    digest: None,
                    outcome: ProgramOutcome::Unchecked {
                        why: declined.clone().unwrap_or_else(|| fallback.to_owned()),
                    },
                };
            };
            let outcome = match &e.verdict {
                CheckVerdict::MemoClean => ProgramOutcome::MemoClean { ms: e.ms },
                CheckVerdict::Clean { steps, memo } => ProgramOutcome::Ran {
                    ms: e.ms,
                    steps: *steps,
                    memo: *memo,
                },
                CheckVerdict::Veto(d) => ProgramOutcome::Veto {
                    ms: e.ms,
                    detail: d.clone(),
                },
                CheckVerdict::MemoVeto(d) => ProgramOutcome::MemoVeto {
                    ms: e.ms,
                    detail: d.clone(),
                },
                CheckVerdict::Unavailable(d) => ProgramOutcome::Unchecked {
                    why: format!("no verdict: {d}"),
                },
                CheckVerdict::Fatal(d) => ProgramOutcome::Unchecked {
                    why: format!("fatal: {d}"),
                },
            };
            ProgramRow {
                bucket: *bucket,
                digest: e.digest.clone(),
                outcome,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(bucket: Option<(u32, u32)>, verdict: CheckVerdict) -> CheckEvent {
        CheckEvent {
            bucket,
            digest: Some("ab".repeat(32)),
            verdict,
            ms: 12.5,
        }
    }

    fn plan() -> Vec<((u32, u32), Option<String>)> {
        vec![((1, 128), None), ((129, 192), None), ((193, 256), None)]
    }

    #[test]
    fn every_bucket_gets_a_row_and_the_last_decision_speaks() {
        let events = [
            ev(
                Some((1, 128)),
                CheckVerdict::Clean {
                    steps: 32,
                    memo: true,
                },
            ),
            ev(Some((129, 192)), CheckVerdict::MemoClean),
            ev(Some((129, 192)), CheckVerdict::MemoClean),
            ev(Some((193, 256)), CheckVerdict::MemoClean),
        ];
        let rows = build_rows(&plan(), &events, "not prepared");
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0].outcome.name(), "ran");
        assert_eq!(rows[1].outcome.name(), "memo_clean");
        assert!(rows.iter().all(|r| r.outcome.is_clean()));
        assert_eq!(rows[0].digest.as_deref(), Some("ab".repeat(32).as_str()));
    }

    #[test]
    fn a_bucket_with_no_decision_is_unchecked_with_its_reason() {
        let events = [ev(Some((1, 128)), CheckVerdict::MemoClean)];
        let mut buckets = plan();
        buckets[1].1 = Some("PrepareFailed".into());
        let rows = build_rows(&buckets, &events, "not prepared");
        assert_eq!(
            rows[1].outcome,
            ProgramOutcome::Unchecked {
                why: "PrepareFailed".into()
            }
        );
        assert_eq!(
            rows[2].outcome,
            ProgramOutcome::Unchecked {
                why: "not prepared".into()
            }
        );
        assert!(!rows[1].outcome.is_clean() && !rows[1].outcome.is_veto());
        assert!(rows[1].digest.is_none());
    }

    #[test]
    fn a_veto_and_a_memo_veto_are_vetoes_and_never_clean() {
        let events = [
            ev(Some((1, 128)), CheckVerdict::Veto("differs".into())),
            ev(Some((129, 192)), CheckVerdict::MemoVeto("memo".into())),
            ev(
                Some((193, 256)),
                CheckVerdict::Unavailable("no twin".into()),
            ),
        ];
        let rows = build_rows(&plan(), &events, "x");
        assert!(rows[0].outcome.is_veto() && rows[1].outcome.is_veto());
        assert!(rows.iter().all(|r| !r.outcome.is_clean()));
        assert_eq!(rows[0].outcome.name(), "veto");
        assert_eq!(rows[1].outcome.name(), "memo_veto");
        assert_eq!(rows[2].outcome.name(), "unchecked");
    }

    #[test]
    fn a_short_run_is_clean_without_a_memo_and_a_full_run_without_one_is_not() {
        let short = ProgramOutcome::Ran {
            ms: 1.0,
            steps: K_STEPS - 1,
            memo: false,
        };
        assert!(short.is_clean());
        assert_eq!(short.name(), "ran");
        let unrecorded = ProgramOutcome::Ran {
            ms: 1.0,
            steps: K_STEPS,
            memo: false,
        };
        assert!(!unrecorded.is_clean());
        assert_eq!(unrecorded.name(), "ran_unrecorded");
    }

    #[test]
    fn events_of_another_bucket_or_none_never_speak_for_a_bucket() {
        let events = [
            ev(None, CheckVerdict::MemoClean),
            ev(Some((7, 9)), CheckVerdict::MemoClean),
        ];
        let rows = build_rows(&plan(), &events, "x");
        assert!(rows.iter().all(|r| !r.outcome.is_clean()));
    }

    #[test]
    fn json_carries_the_state_and_one_object_per_program() {
        let none = OwnedLoadPrep::NotApplicable("gfx1151".into());
        assert_eq!(
            none.to_json(),
            json!({"state": "not_applicable", "reason": "gfx1151"})
        );
        assert_eq!(none.resident(), None);

        let rows = build_rows(
            &plan(),
            &[
                ev(
                    Some((1, 128)),
                    CheckVerdict::Clean {
                        steps: 32,
                        memo: true,
                    },
                ),
                ev(Some((129, 192)), CheckVerdict::MemoClean),
            ],
            "not prepared",
        );
        let ran = OwnedLoadPrep::Ran(OwnedLoadReport {
            kv: "q8",
            resident: 2,
            ms: 99.0,
            abandoned: Some("took Pm4".into()),
            rows,
        });
        assert_eq!(ran.resident(), Some(2));
        let j = ran.to_json();
        assert_eq!(j["state"], "ran");
        assert_eq!(j["kv"], "q8");
        assert_eq!(j["abandoned"], "took Pm4");
        let p = j["programs"].as_array().unwrap();
        assert_eq!(p.len(), 3);
        assert_eq!(p[0]["bucket"], json!([1, 128]));
        assert_eq!(p[0]["outcome"], "ran");
        assert_eq!(p[0]["steps"], 32);
        assert_eq!(p[0]["memo"], true);
        assert_eq!(p[1]["outcome"], "memo_clean");
        assert_eq!(p[2]["outcome"], "unchecked");
        assert_eq!(p[2]["digest"], Value::Null);
        assert_eq!(p[2]["detail"], "not prepared");
    }
}
