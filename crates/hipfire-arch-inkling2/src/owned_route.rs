// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! M4b slice 3, packet B1: the routing controller of the owned gfx1100 decode program `O` (lab only).
//!
//! The controller is the decision logic of the PM4-eligible branch of [`crate::decode_serve::DecodeServe::step`]
//! and nothing else: it owns the verdict's counters (change 9), the sticky decline masks (change 8), the one
//! active program of the load, the first-failure record, and the mapping of every transport result to a
//! [`DecodeHealth`] through [`classify`] (change 1). It touches the device only through [`OwnedHost`], so the
//! CPU tests drive every row with a mock host and assert health, counters and that no second stage happened.
//!
//! One token has exactly one outcome ([`OwnedStep`]):
//!
//! * `Committed`: stage, `submit_nowait`, `wait` and `finish_decode_step` all succeeded; the host cursors moved
//!   once and the logits row was swapped to the caller.
//! * `ToR`: nothing was staged (a bypass, a sticky hit or a pre-stage decline); the caller runs the stock R
//!   controller for this token, once.
//! * `Failed`: the token failed at or after stage (or a setup error with unknown work outstanding). Health is
//!   latched through the host; the token is never retried on any backend.

use std::collections::BTreeMap;
use std::mem::ManuallyDrop;

use crate::gpu::DecodeHealth;
use crate::railgun_decode::{
    DeclineReason, DeclineScope, Declined, FailStep, FailureRecord, OwnedCounters, Phase,
    RunOutcome,
};

/// The row of the change-1 table for one transport result. `hip_join_ok` is the result of the explicit HIP
/// device join that follows a stage or readback error. A `HipJoin` or `Release` failure carries no phase of its
/// own (the caller's [`FailureRecord::phase`] stands); the phase returned for them is the latest one.
pub fn classify(step: FailStep, hip_join_ok: bool) -> (Phase, DecodeHealth) {
    use DecodeHealth::{NeedsReset, Quarantined, Usable};
    let (phase, health) = match step {
        FailStep::Refusal => (Phase::PreStage, Usable),
        FailStep::StageH2d => (Phase::Staged, NeedsReset),
        FailStep::Submit => (Phase::Staged, NeedsReset),
        FailStep::Wait => (Phase::Published, Quarantined),
        FailStep::Readback => (Phase::Published, NeedsReset),
        FailStep::HipJoin | FailStep::Release => (Phase::Published, Quarantined),
    };
    // Any row with an unproven HIP join is Quarantined (an unproven join proves nothing about retirement).
    if !hip_join_ok {
        return (phase, Quarantined);
    }
    (phase, health)
}

/// `(load generation, codec, capacity, bucket)`: the sticky-decline and counter granularity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct BucketKey {
    pub load_generation: u64,
    pub kv_f16: bool,
    pub max_seq: u32,
    pub lo: u32,
    pub hi: u32,
}

/// What `step` decided for one token.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OwnedStep {
    Committed,
    /// Run the stock R controller for this token, once.
    ToR,
    /// Terminal: no further stage, submit, readback or commit of this token on any backend.
    Failed {
        health: DecodeHealth,
        message: String,
    },
}

/// The first failure of a load (verdict change 9): phase, health, reason, position.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OwnedFailure {
    pub record: FailureRecord,
    pub health: DecodeHealth,
}

/// What preparing a program for a key returned.
pub enum HostPrepared<P> {
    Ready(P),
    Declined(Declined),
    /// A setup error with unknown work outstanding or damaged state.
    Fatal(String),
}

/// Everything the controller asks of the device and the load.
pub trait OwnedHost {
    type Program;
    /// The exact selection key of a step (equality decides program reuse).
    type Key: Clone + PartialEq;

    /// The load's R warm token has run: every lazily built module and scratch exists, so the plan sink can
    /// collect the body (a module load inside plan mode is a refusal).
    fn warmed(&self) -> bool;
    /// `hip_bridge::registry::free_count()`.
    fn free_count(&self) -> u64;
    /// Host validation of the step (`P(p)`: cursor, tags, token, bucket). `Err` means the input is invalid for
    /// any transport: the token goes to R, which refuses it with its own error; nothing is counted.
    fn plan(&mut self, token: u32, pos: usize) -> Result<(Self::Key, BucketKey), String>;
    /// The admitted set of the owned route: `Err` is the typed decline of a (codec, bucket) outside it
    /// (`UnadmittedCodec`, load-sticky; `UnadmittedBucket`, bucket-sticky), taken before any prepare.
    fn admitted(&self, _key: &Self::Key) -> Result<(), Declined> {
        Ok(())
    }
    /// Prepare (collect, author, admit, lower) a program; stages nothing.
    fn prepare(&mut self, key: &Self::Key) -> HostPrepared<Self::Program>;
    /// Cheap per-step grant check (one integer).
    fn current(&self, program: &Self::Program) -> bool;
    /// Revalidate a stale grant before stage (at most once per free-counter value).
    fn revalidate(&mut self, program: &mut Self::Program) -> Result<(), Declined>;
    /// Run ONE token: stage, submit, wait, finish. Never retried.
    fn run(
        &mut self,
        program: &mut Self::Program,
        token: u32,
        pos: u32,
        private_logits: &mut Vec<f32>,
    ) -> RunOutcome;
    /// Latch the load's health (and, for `Quarantined`, quarantine the device owners). Called at most once per
    /// failed token.
    fn latch(&mut self, health: DecodeHealth, reason: &str);
    /// A program the controller no longer holds (its key changed, its grant could not be revalidated, or a
    /// refused step left its queue idle): hand back whatever device memory it owns outside its queue. The
    /// queue is idle here (every owned step blocks to retirement). The default drops the program.
    fn retire(&mut self, program: Self::Program) {
        drop(program);
    }
}

struct Slot<P, K> {
    key: K,
    program: P,
}

/// The per-load owned route state.
pub struct OwnedController<P, K> {
    counters: OwnedCounters,
    first_failure: Option<OwnedFailure>,
    first_decline: Option<(DeclineScope, DeclineReason, Option<BucketKey>)>,
    load_sticky: Option<DeclineReason>,
    /// Latched by a state-inconsistency plan error; cleared by [`Self::reset_session`].
    session_sticky: Option<DeclineReason>,
    bucket_sticky: BTreeMap<BucketKey, DeclineReason>,
    slot: Option<Slot<P, K>>,
    /// A program whose queue may still be executing: never dropped.
    quarantined: Option<ManuallyDrop<P>>,
    /// The private logits vector `run` fills; swapped to the caller on a commit.
    logits: Vec<f32>,
}

impl<P, K> Default for OwnedController<P, K> {
    fn default() -> Self {
        Self {
            counters: OwnedCounters::default(),
            first_failure: None,
            first_decline: None,
            load_sticky: None,
            session_sticky: None,
            bucket_sticky: BTreeMap::new(),
            slot: None,
            quarantined: None,
            logits: Vec::new(),
        }
    }
}

impl<P, K: Clone + PartialEq> OwnedController<P, K> {
    pub fn counters(&self) -> OwnedCounters {
        self.counters
    }

    pub fn first_failure(&self) -> Option<&OwnedFailure> {
        self.first_failure.as_ref()
    }

    /// The first decline of the load (typed reason, scope, bucket): the log line is the caller's.
    pub fn first_decline(&self) -> Option<&(DeclineScope, DeclineReason, Option<BucketKey>)> {
        self.first_decline.as_ref()
    }

    pub fn load_sticky(&self) -> Option<&DeclineReason> {
        self.load_sticky.as_ref()
    }

    /// The session-sticky decline (a state-inconsistency plan error), until the next reset.
    pub fn session_sticky(&self) -> Option<&DeclineReason> {
        self.session_sticky.as_ref()
    }

    /// A fresh session (the host state was reset): the session-sticky decline is lifted.
    pub fn reset_session(&mut self) {
        self.session_sticky = None;
    }

    /// A plan error the caller met before `step`: the token goes to the incumbent. `session` latches the
    /// decline at session scope (a state inconsistency); otherwise it is this call's only. Counted in
    /// `plan_declines` and `fallback_tokens`, never as an owned step.
    pub fn decline_plan(&mut self, reason: String, session: bool) {
        self.counters.plan_declines += 1;
        self.counters.fallback_tokens += 1;
        if session {
            self.record_decline(
                None,
                Declined {
                    scope: DeclineScope::SessionSticky,
                    reason: DeclineReason::Other(reason),
                },
            );
        }
    }

    /// Whether the session-sticky decline is latched; if so, counts the token as a sticky hit (the caller
    /// runs the incumbent without planning the owned route again).
    pub fn take_session_sticky_token(&mut self) -> bool {
        if self.session_sticky.is_none() {
            return false;
        }
        self.counters.sticky_hits += 1;
        self.counters.fallback_tokens += 1;
        true
    }

    pub fn bucket_sticky(&self, b: &BucketKey) -> Option<&DeclineReason> {
        self.bucket_sticky.get(b)
    }

    pub fn is_quarantined(&self) -> bool {
        self.quarantined.is_some()
    }

    /// Whether a program is held (idle).
    pub fn holds_program(&self) -> bool {
        self.slot.is_some()
    }

    /// The program held (idle) for the active key, if any.
    pub fn program(&self) -> Option<&P> {
        self.slot.as_ref().map(|s| &s.program)
    }

    /// Take the held program (idle) out of the controller, so the caller can return its device memory before
    /// it drops ([`OwnedHost::retire`] does the same for a program the controller drops itself).
    pub fn take_program(&mut self) -> Option<P> {
        self.slot.take().map(|s| s.program)
    }

    /// Drop the held program (idle: every step blocks to retirement). `false` when a quarantined program is
    /// retained instead (its owners must not be freed).
    #[must_use]
    pub fn release(&mut self) -> bool {
        self.slot = None;
        self.quarantined.is_none()
    }

    fn record_decline(&mut self, bucket: Option<BucketKey>, d: Declined) {
        if self.first_decline.is_none() && d.scope != DeclineScope::SessionSticky {
            self.first_decline = Some((d.scope, d.reason.clone(), bucket));
        }
        match d.scope {
            DeclineScope::PerCall => {}
            DeclineScope::BucketSticky => {
                if let Some(b) = bucket {
                    self.bucket_sticky.entry(b).or_insert(d.reason);
                }
            }
            DeclineScope::LoadSticky => {
                self.load_sticky.get_or_insert(d.reason);
            }
            DeclineScope::SessionSticky => {
                self.session_sticky.get_or_insert(d.reason);
            }
        }
    }

    fn fail(
        &mut self,
        h: &mut impl OwnedHost<Program = P, Key = K>,
        record: FailureRecord,
        health: DecodeHealth,
    ) -> OwnedStep {
        let message = record.reason.clone();
        if self.first_failure.is_none() {
            self.first_failure = Some(OwnedFailure { record, health });
        }
        h.latch(health, &message);
        OwnedStep::Failed { health, message }
    }

    /// Decide and run one token. See the module docs for the three outcomes.
    pub fn step<H: OwnedHost<Program = P, Key = K>>(
        &mut self,
        h: &mut H,
        token: u32,
        pos: usize,
        caller_logits: &mut Vec<f32>,
    ) -> OwnedStep {
        if self.quarantined.is_some() {
            // Defensive: the load's health latch refuses before this is reached.
            return OwnedStep::Failed {
                health: DecodeHealth::Quarantined,
                message: "the owned program is quarantined".into(),
            };
        }
        // Per-call bypass: the load has not warmed (the plan sink cannot collect a cold body). A bypass is
        // not a failed attach (taxonomy row 1): nothing is latched and no fallback is counted; the R
        // counters show the warm token.
        if !h.warmed() {
            return OwnedStep::ToR;
        }
        let (key, bucket) = match h.plan(token, pos) {
            Ok(k) => k,
            Err(_) => return OwnedStep::ToR,
        };
        if self.load_sticky.is_some()
            || self.session_sticky.is_some()
            || self.bucket_sticky.contains_key(&bucket)
        {
            self.counters.sticky_hits += 1;
            self.counters.fallback_tokens += 1;
            return OwnedStep::ToR;
        }
        if let Err(d) = h.admitted(&key) {
            // Outside the admitted (codec, bucket) set: the whole token goes to R before any prepare.
            self.record_decline(Some(bucket), d);
            self.counters.fallback_tokens += 1;
            return OwnedStep::ToR;
        }
        if self.slot.as_ref().is_none_or(|s| s.key != key) {
            // One active program per load: idle and destroy the old one before the new one exists.
            if let Some(old) = self.slot.take() {
                h.retire(old.program);
            }
            self.counters.prepares += 1;
            match h.prepare(&key) {
                HostPrepared::Ready(program) => {
                    self.slot = Some(Slot { key, program });
                }
                HostPrepared::Declined(d) => {
                    self.record_decline(Some(bucket), d);
                    self.counters.fallback_tokens += 1;
                    return OwnedStep::ToR;
                }
                HostPrepared::Fatal(reason) => {
                    let record = FailureRecord {
                        phase: Phase::PreStage,
                        step: FailStep::Release,
                        quiescence: None,
                        reason,
                        position: pos as u32,
                    };
                    return self.fail(h, record, DecodeHealth::Quarantined);
                }
            }
        }
        let Some(slot) = self.slot.as_mut() else {
            return OwnedStep::ToR;
        };
        if !h.current(&slot.program) {
            if let Err(d) = h.revalidate(&mut slot.program) {
                // A grant that cannot be revalidated: the program is dropped (idle) and the decline latches
                // at its scope (a second revalidation at one free-counter value is bucket-sticky).
                if let Some(old) = self.slot.take() {
                    h.retire(old.program);
                }
                self.record_decline(Some(bucket), d);
                self.counters.fallback_tokens += 1;
                return OwnedStep::ToR;
            }
        }
        self.counters.owned_steps += 1;
        self.counters.g4_admitted_steps += 1;
        let p = pos as u32;
        let outcome = {
            let slot = self.slot.as_mut().expect("slot held above");
            h.run(&mut slot.program, token, p, &mut self.logits)
        };
        match outcome {
            RunOutcome::Committed => {
                self.counters.submits += 1;
                self.counters.retired += 1;
                self.counters.commits += 1;
                std::mem::swap(caller_logits, &mut self.logits);
                OwnedStep::Committed
            }
            RunOutcome::Failed(rec) => {
                let (_, health) = classify(rec.step, rec.step != FailStep::HipJoin);
                if rec.phase == Phase::Published {
                    self.counters.submits += 1;
                    if rec.step != FailStep::Wait {
                        self.counters.retired += 1;
                    }
                }
                if health == DecodeHealth::Usable {
                    // A refusal before stage (a stale grant): the token goes to R once.
                    self.counters.owned_steps -= 1;
                    self.counters.g4_admitted_steps -= 1;
                    self.counters.fallback_tokens += 1;
                    return OwnedStep::ToR;
                }
                if health == DecodeHealth::Quarantined {
                    // The queue may still be executing: retain the program as a unit, never run its destructor.
                    if let Some(s) = self.slot.take() {
                        self.quarantined = Some(ManuallyDrop::new(s.program));
                    }
                } else {
                    // NeedsReset: invalidate the executable identity (the queue is idle: proven by the join).
                    if let Some(old) = self.slot.take() {
                        h.retire(old.program);
                    }
                }
                self.fail(h, rec, health)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_is_the_change_1_table() {
        use DecodeHealth::*;
        assert_eq!(classify(FailStep::Refusal, true), (Phase::PreStage, Usable));
        assert_eq!(
            classify(FailStep::StageH2d, true),
            (Phase::Staged, NeedsReset)
        );
        assert_eq!(
            classify(FailStep::Submit, true),
            (Phase::Staged, NeedsReset)
        );
        assert_eq!(
            classify(FailStep::Wait, true),
            (Phase::Published, Quarantined)
        );
        assert_eq!(
            classify(FailStep::Readback, true),
            (Phase::Published, NeedsReset)
        );
        assert_eq!(classify(FailStep::HipJoin, true).1, Quarantined);
        assert_eq!(classify(FailStep::Release, true).1, Quarantined);
        // An unproven join makes every row Quarantined, keeping its phase.
        for s in [
            FailStep::StageH2d,
            FailStep::Submit,
            FailStep::Readback,
            FailStep::Wait,
        ] {
            let (phase_ok, _) = classify(s, true);
            assert_eq!(classify(s, false), (phase_ok, Quarantined));
        }
    }
}
