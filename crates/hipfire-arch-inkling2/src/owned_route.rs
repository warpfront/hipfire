// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! M4b slice 3, packet B1: the routing controller of the owned gfx1100 decode program `O` (lab only).
//!
//! The controller is the decision logic of the PM4-eligible branch of [`crate::decode_serve::DecodeServe::step`]
//! and nothing else: it owns the verdict's counters (change 9), the sticky decline masks (change 8), the
//! resident prepared programs of the load (one per step key, a small bounded set, most recently used first),
//! the first-failure record, and the mapping of every transport result to a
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

/// What [`OwnedController::preload`] did for one key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Preload {
    /// The program was prepared (and vetted by the host) and is resident.
    Prepared,
    /// It already was resident.
    Resident,
    /// No free resident capacity: nothing was prepared, nothing retired.
    NoRoom,
    /// A sticky decline, a quarantined program or a cold load: nothing was prepared.
    Skipped,
    /// The key is outside the admitted set, or its prepare declined; the decline latched at its scope.
    Declined,
    /// A setup error with unknown work outstanding: the load's health latched `Quarantined`.
    Failed,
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
    /// How many prepared programs the load may keep resident at once (at least 1; a smaller answer reads as 1).
    /// With 1 the controller is the one-active-program route: a key change retires the old program before the
    /// new one is prepared. The default is 1.
    fn resident_capacity(&self) -> usize {
        1
    }
    /// Whether a program prepared for `held` can never run again once the step is keyed `new`, because what it
    /// bakes (the load, or the shared scratch its kernel arguments name) was replaced. The controller retires
    /// every such resident program as soon as it sees `new` (idle: every owned step blocks to retirement). The
    /// default is `false`: a held program is only ever reused for an equal key.
    fn stale(&self, _held: &Self::Key, _new: &Self::Key) -> bool {
        false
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
    /// The resident prepared programs, most recently used first: the first is the one the last step ran. At
    /// most [`OwnedHost::resident_capacity`] of them; every key is distinct.
    slots: Vec<Slot<P, K>>,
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
            slots: Vec::new(),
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
        !self.slots.is_empty()
    }

    /// How many prepared programs are resident (idle).
    pub fn resident_len(&self) -> usize {
        self.slots.len()
    }

    /// Whether the program of `key` is resident.
    pub fn is_resident(&self, key: &K) -> bool {
        self.slots.iter().any(|s| s.key == *key)
    }

    /// The program the last step ran (the most recently used resident one), if any.
    pub fn program(&self) -> Option<&P> {
        self.slots.first().map(|s| &s.program)
    }

    /// Take every resident program (idle) out of the controller, most recently used first, so the caller can
    /// return their device memory before they drop ([`OwnedHost::retire`] does the same for a program the
    /// controller drops itself).
    pub fn take_programs(&mut self) -> Vec<P> {
        std::mem::take(&mut self.slots)
            .into_iter()
            .map(|s| s.program)
            .collect()
    }

    /// Drop every resident program (idle: every step blocks to retirement). `false` when a quarantined program
    /// is retained instead (its owners must not be freed).
    #[must_use]
    pub fn release(&mut self) -> bool {
        self.slots.clear();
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
        // A resident program prepared for a replaced load or a replaced shared scratch names memory that may be
        // gone: it can never match this key, so it is retired now, before anything else touches the device.
        self.evict_stale(h, &key);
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
        match self.slots.iter().position(|s| s.key == key) {
            // The program of this key ran last: nothing to do.
            Some(0) => {}
            // A switch to a bucket whose program is already resident: no collect, author, admit, lower,
            // attach or vet, and nothing is retired.
            Some(i) => {
                let hit = self.slots.remove(i);
                self.slots.insert(0, hit);
                self.counters.resident_hits += 1;
            }
            None => {
                // Over capacity: the least recently used programs are idled and destroyed before the new one
                // exists (with capacity 1 that is the one-active-program route).
                self.make_room(h);
                self.counters.prepares += 1;
                match h.prepare(&key) {
                    HostPrepared::Ready(program) => {
                        self.slots.insert(0, Slot { key, program });
                    }
                    HostPrepared::Declined(d) => {
                        self.decline_prepared(h, bucket, d);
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
        }
        let Some(slot) = self.slots.first_mut() else {
            return OwnedStep::ToR;
        };
        if !h.current(&slot.program) {
            if let Err(d) = h.revalidate(&mut slot.program) {
                // A grant that cannot be revalidated: every resident program is dropped (idle; they were all
                // admitted under the same registry generation) and the decline latches at its scope (a second
                // revalidation at one free-counter value is bucket-sticky).
                self.evict_all(h);
                self.record_decline(Some(bucket), d);
                self.counters.fallback_tokens += 1;
                return OwnedStep::ToR;
            }
        }
        self.counters.owned_steps += 1;
        self.counters.g4_admitted_steps += 1;
        let p = pos as u32;
        let outcome = {
            let slot = self.slots.first_mut().expect("slot held above");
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
                    // The queue may still be executing: retain the failing program as a unit, never run its
                    // destructor. Every other resident program is idle (each blocked to retirement at its
                    // last step and none was submitted since) and shares no allocation with it, so it is
                    // retired like any dropped program: a quarantined load keeps nothing it does not need.
                    if !self.slots.is_empty() {
                        let failing = self.slots.remove(0);
                        self.quarantined = Some(ManuallyDrop::new(failing.program));
                    }
                    self.evict_all(h);
                } else {
                    // NeedsReset: invalidate the executable identity (the queue is idle: proven by the join):
                    // every resident program goes.
                    self.evict_all(h);
                }
                self.fail(h, rec, health)
            }
        }
    }

    /// Retire every resident program (idle).
    fn evict_all<H: OwnedHost<Program = P, Key = K>>(&mut self, h: &mut H) {
        for s in std::mem::take(&mut self.slots) {
            h.retire(s.program);
        }
    }

    /// Retire every resident program the host reports stale for `new` (idle).
    fn evict_stale<H: OwnedHost<Program = P, Key = K>>(&mut self, h: &mut H, new: &K) {
        let mut i = 0;
        while i < self.slots.len() {
            if h.stale(&self.slots[i].key, new) {
                let gone = self.slots.remove(i);
                h.retire(gone.program);
            } else {
                i += 1;
            }
        }
    }

    /// Retire the least recently used programs until one more fits under the host's capacity.
    fn make_room<H: OwnedHost<Program = P, Key = K>>(&mut self, h: &mut H) {
        let cap = h.resident_capacity().max(1);
        while self.slots.len() >= cap {
            let Some(old) = self.slots.pop() else { break };
            h.retire(old.program);
        }
    }

    /// A prepare declined: the decline latches at its scope. A load-sticky decline ends the owned route for
    /// the load, so the resident programs (which can never run again) are retired; a bucket or per-call
    /// decline leaves them resident.
    fn decline_prepared<H: OwnedHost<Program = P, Key = K>>(
        &mut self,
        h: &mut H,
        bucket: BucketKey,
        d: Declined,
    ) {
        let load = d.scope == DeclineScope::LoadSticky;
        self.record_decline(Some(bucket), d);
        if load {
            self.evict_all(h);
        }
    }

    /// Prepare the program of `key` without running a token (the load's eager prepare of every bucket). It
    /// fills free capacity only: nothing resident is retired to make room, and the newly prepared program
    /// joins at the least recently used end, so the program of the last step stays the active one. A sticky
    /// decline, a quarantined program or a bucket outside the admitted set prepares nothing. Counted in
    /// `prepares`; never an owned step or a fallback token. `pos` is only the position a fatal prepare is
    /// reported at.
    pub fn preload<H: OwnedHost<Program = P, Key = K>>(
        &mut self,
        h: &mut H,
        key: &K,
        bucket: BucketKey,
        pos: u32,
    ) -> Preload {
        if self.quarantined.is_some() || !h.warmed() {
            return Preload::Skipped;
        }
        self.evict_stale(h, key);
        if self.load_sticky.is_some()
            || self.session_sticky.is_some()
            || self.bucket_sticky.contains_key(&bucket)
        {
            return Preload::Skipped;
        }
        if let Err(d) = h.admitted(key) {
            self.decline_prepared(h, bucket, d);
            return Preload::Declined;
        }
        if self.is_resident(key) {
            return Preload::Resident;
        }
        if self.slots.len() >= h.resident_capacity().max(1) {
            return Preload::NoRoom;
        }
        self.counters.prepares += 1;
        match h.prepare(key) {
            HostPrepared::Ready(program) => {
                self.slots.push(Slot {
                    key: key.clone(),
                    program,
                });
                Preload::Prepared
            }
            HostPrepared::Declined(d) => {
                self.decline_prepared(h, bucket, d);
                Preload::Declined
            }
            HostPrepared::Fatal(reason) => {
                let record = FailureRecord {
                    phase: Phase::PreStage,
                    step: FailStep::Release,
                    quiescence: None,
                    reason,
                    position: pos,
                };
                self.fail(h, record, DecodeHealth::Quarantined);
                Preload::Failed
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
