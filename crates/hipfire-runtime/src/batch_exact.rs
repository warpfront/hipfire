// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! The `serve.batch_exact` rule of every lane family (HIPF-940) and the load
//! ack it gives.
//!
//! `serve.batch_exact` names the row-exact request classes: `off` none,
//! `greedy` the greedy requests, `seeded` also the sampled requests with a
//! client seed. A row of a row-exact class commits the singleton's token on
//! the same load, whatever the batch; other rows may drift. An unseeded
//! sampled request has no deterministic reference and is never row-exact.
//! Each family states, per [`LanePhase`], whether its lane forward keeps a
//! class exact; [`ExactAck::of`] folds that predicate into the load ack.

use hipfire_config::LaneRowExact;

/// A lane forward phase.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LanePhase {
    /// One lane's prompt tile on its lane state; rows: the tile's prompt rows.
    PrefillTile,
    /// Several lanes' prompts in one forward; rows: one lane's prompt rows.
    JointWave,
    /// One decode row per lane; rows: the step's rows over all lanes.
    Decode,
    /// Speculative windows of all lanes; rows: the step's rows over all lanes.
    Verify,
}

impl LanePhase {
    pub const ALL: [Self; 4] = [
        Self::PrefillTile,
        Self::JointWave,
        Self::Decode,
        Self::Verify,
    ];
}

/// Whether a request has a deterministic singleton reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RequestClass {
    /// `temperature <= 0`.
    Greedy,
    /// `temperature > 0` with a client seed.
    SeededSampled,
    /// `temperature > 0` without a client seed: no deterministic reference.
    UnseededSampled,
}

/// Whether `mode` (`serve.batch_exact`) puts `class` in the row-exact class.
pub fn class_row_exact(mode: LaneRowExact, class: RequestClass) -> bool {
    match (mode, class) {
        (LaneRowExact::Off, _) | (_, RequestClass::UnseededSampled) => false,
        (LaneRowExact::Greedy, class) => class == RequestClass::Greedy,
        (LaneRowExact::GreedySeeded, _) => true,
    }
}

/// The row-exact predicate of the families whose lanes only decode (the
/// resident state runs each prompt as the singleton does): a row of the
/// row-exact class, a lone row and every row of a load without the shared
/// lane forward (`mixed` false) run the one-row decode.
pub fn decode_lane_row_exact(
    mixed: bool,
    mode: LaneRowExact,
    phase: LanePhase,
    rows: usize,
    class: RequestClass,
) -> bool {
    phase != LanePhase::Decode || !mixed || rows < 2 || class_row_exact(mode, class)
}

/// The exactness fields of a lane load's ack.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExactAck {
    /// `continuous_batch_exact`: every deterministic class the lanes admit is
    /// row-exact (`continuous_batch_nonexact` is its negation).
    pub exact: bool,
    /// `continuous_batch_exact_greedy`: the greedy class is row-exact.
    pub exact_greedy: bool,
}

impl ExactAck {
    /// A class is row-exact when `row_exact` holds for it in every phase at
    /// every row count up to `row_budget`. The lanes admit
    /// [`RequestClass::SeededSampled`] only when `sampled`.
    pub fn of(
        sampled: bool,
        row_budget: usize,
        row_exact: impl Fn(LanePhase, usize, RequestClass) -> bool,
    ) -> Self {
        let class_exact = |class| {
            LanePhase::ALL
                .iter()
                .all(|&phase| (1..=row_budget.max(1)).all(|rows| row_exact(phase, rows, class)))
        };
        let exact_greedy = class_exact(RequestClass::Greedy);
        Self {
            exact: exact_greedy && (!sampled || class_exact(RequestClass::SeededSampled)),
            exact_greedy,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use LaneRowExact::{Greedy, GreedySeeded, Off};
    use RequestClass::{SeededSampled, UnseededSampled};

    #[test]
    fn modes_name_the_row_exact_classes() {
        for (mode, want) in [
            (Off, [false, false, false]),
            (Greedy, [true, false, false]),
            (GreedySeeded, [true, true, false]),
        ] {
            let got = [RequestClass::Greedy, SeededSampled, UnseededSampled]
                .map(|class| class_row_exact(mode, class));
            assert_eq!(got, want, "{mode:?}");
        }
    }

    /// Unseeded sampled rows have no reference: their drift never makes the
    /// ack false, also under `seeded`.
    #[test]
    fn unseeded_sampled_rows_do_not_count() {
        let ack = ExactAck::of(true, 64, |phase, rows, class| {
            decode_lane_row_exact(true, GreedySeeded, phase, rows, class)
                && class != UnseededSampled
        });
        assert_eq!(
            ack,
            ExactAck {
                exact: true,
                exact_greedy: true
            }
        );
    }
}
