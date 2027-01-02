// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Speculative decode on the engine loop (G12 P3), over the shared
//! [`Speculator`] / [`SpecTarget`] seam.
//!
//! A speculative request's [`RequestRun`](super::RequestRun) owns its
//! [`Drafting`]: the drafter itself (moved out of the load for the request's
//! life) and the window state of the `generate_spec` loop. It names
//! [`Work::Verify`](super::Work::Verify) (one window, or the drafter's AR step
//! once retired) and [`Work::Advance`](super::Work::Advance) (forced template
//! tokens, the terminal flush); [`DraftForwards`] runs them on a single-card
//! target. Window semantics follow the legacy loop: a window starts at the
//! target's `position` on the last committed token (its seed, not yet run),
//! commits `SpecStep::emit`, and its last token is the next seed. A window the
//! emitter stops or forces strictly inside is trimmed back to its kept prefix
//! ([`Trim`]): repaired in place, else reset (a terminal) or re-prefilled (a
//! continuing request).

use super::Forwards;
use crate::qwen::{
    spec_forced_advance, spec_prefill, spec_repair_terminal_prefix, spec_reset_for_realign,
};
use hipfire_engine::terminal::{batch_check_abort_key, check_abort, AttemptKey, BatchGeneration};
use hipfire_runtime::arch_model::ArchModel;
use hipfire_runtime::session_cache::SessionRoute;
use hipfire_runtime::spec::{
    FloorControl, MtpRequestStats, PrefillOutcome, SpecAdvance, SpecRequestConfig, SpecStep,
    SpecTarget, Speculator,
};
use hipfire_runtime::spec_retire::{BreakEven, SpecRetire};
use std::ops::Range;
use std::time::Instant;

/// A request's drafter and its window state.
pub struct Drafting {
    pub(super) drafter: Box<dyn Speculator>,
    /// Committed tokens the target has not run yet, oldest first; the last is
    /// the next window's seed.
    pub(super) owed: Vec<u32>,
    /// Decode tokens committed so far: the drafter's repeat / n-gram context.
    pub(super) emitted: Vec<u32>,
    pub(super) retire: SpecRetire,
    pub(super) floor_owner: crate::qwen::FloorOwner,
    pub(super) floor_policy: crate::qwen::SpecFloorPolicy,
    pub(super) floor_run: crate::qwen::SpecFloorRun,
    pub(super) tally: Tally,
    /// An unrepaired terminal window reset the live state: nothing to flush,
    /// nothing to keep live.
    pub(super) invalidated: bool,
}

impl Drafting {
    /// `retire`: the spec → AR count line (`None` never retires).
    pub fn new(drafter: Box<dyn Speculator>, retire: Option<BreakEven>) -> Self {
        let floor_policy = retire.map_or(
            crate::qwen::SpecFloorPolicy::Off,
            crate::qwen::SpecFloorPolicy::CountsLine,
        );
        Self {
            drafter,
            owed: Vec::new(),
            emitted: Vec::new(),
            retire: SpecRetire::new(retire),
            floor_owner: crate::qwen::FloorOwner::Unsupported,
            floor_policy,
            floor_run: crate::qwen::SpecFloorRun::new(floor_policy, None),
            tally: Tally::default(),
            invalidated: false,
        }
    }

    pub(crate) fn with_floor(
        mut drafter: Box<dyn Speculator>,
        retire: Option<BreakEven>,
        floor_owner: crate::qwen::FloorOwner,
        floor_policy: crate::qwen::SpecFloorPolicy,
        think_close: Option<u32>,
    ) -> Self {
        let mut floor_run = crate::qwen::SpecFloorRun::new(floor_policy, think_close);
        if floor_policy.driver() {
            if let FloorControl::Driver(df) = drafter.floor_control() {
                floor_run.start(df);
            }
        }
        Self {
            drafter,
            owed: Vec::new(),
            emitted: Vec::new(),
            retire: SpecRetire::new(retire),
            floor_owner,
            floor_policy,
            floor_run,
            tally: Tally::default(),
            invalidated: false,
        }
    }
}

/// A speculative request's windows, for its `done`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tally {
    /// Speculative windows (AR steps excluded).
    pub windows: usize,
    /// Drafts accepted over every window.
    pub accepted: usize,
    /// The drafter's AR steps after retirement.
    pub ar_steps: usize,
    /// Position of the retirement to AR.
    pub retired_at: Option<usize>,
}

/// What [`Forwards::trim`] left of a window committed past its kept prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trim {
    /// Target and drafter hold the pre-window state plus the kept prefix.
    Repaired,
    /// A terminal the drafter could not repair: the live state was reset.
    Reset,
    /// A continuing request re-prefilled its committed history.
    Realigned,
    /// A client abort stopped the realign part way: the live state holds
    /// none of the request, which rolls back.
    Aborted,
}

/// A speculative route's request: the drafter's configuration and the
/// route's `done` fields.
#[derive(Clone)]
pub struct SpecRequest {
    pub config: SpecRequestConfig,
    /// Fold the route's speculative fields into `done`.
    pub stamp: fn(&mut serde_json::Value, &SpecDone),
}

/// A finished speculative request, for its route's `done` stamp.
pub struct SpecDone {
    pub drafter: &'static str,
    pub tally: Tally,
    /// The drafter's proposal width.
    pub block: usize,
    /// The drafter's request counters. `None` for a request that finished in
    /// a window lane: the drafter saw only its resident part, and the lane
    /// counts windows by other rules (HIPF-605).
    pub stats: Option<MtpRequestStats>,
    /// The drafter's own done fields ([`Speculator::done_fields`]).
    pub fields: Option<serde_json::Value>,
    /// Driver-owned spec floor report (`done["floor"]`), when `FloorControl::Driver`.
    pub floor: Option<serde_json::Value>,
}

impl SpecDone {
    pub fn of(d: &Drafting) -> Self {
        let retired_at = if d.floor_policy.driver() {
            d.floor_run.retired_at
        } else {
            d.retire.retired_at()
        };
        Self {
            drafter: d.drafter.name(),
            tally: Tally {
                retired_at,
                ..d.tally
            },
            block: d.drafter.block_size(),
            stats: Some(d.drafter.request_stats()),
            fields: d.drafter.done_fields(),
            floor: None,
        }
    }

    /// Build `SpecDone` and finalize any driver-owned spec floor snapshot
    /// (retiring stale price cells once at request end and emitting `floor`).
    pub fn finish(d: &mut Drafting) -> Self {
        let floor = (d.floor_owner == crate::qwen::FloorOwner::Driver).then(|| {
            match d.drafter.floor_control() {
                FloorControl::Driver(df) => {
                    df.retire_stale_snapshot();
                    d.floor_run.report(Some(df))
                }
                _ => d.floor_run.report(None),
            }
        });
        Self {
            floor,
            ..Self::of(d)
        }
    }
}

/// A speculative request's start on the resident target, before anything
/// runs: the reused prompt prefix and the drafter's session route.
pub struct Plan {
    pub reused: usize,
    pub resume_from: Option<usize>,
    pub route: Option<SessionRoute>,
    retire: Option<BreakEven>,
    floor_owner: crate::qwen::FloorOwner,
    floor_policy: crate::qwen::SpecFloorPolicy,
    think_close: Option<u32>,
}

impl Plan {
    pub(super) fn reuse_with_resume_media(
        model: &dyn ArchModel,
        drafter: &dyn Speculator,
        prompt: &[u32],
        media: Option<&hipfire_runtime::vision::MediaIdentity>,
    ) -> (usize, Option<usize>) {
        let has_media = media.is_some_and(|m| !m.is_empty());
        if !has_media {
            if let Some(plan) = model.spec_reuse_plan(prompt, drafter) {
                return plan;
            }
        }
        let reused = if !has_media && model.spec_session_reuse() {
            crate::qwen::plan_spec_session(model, drafter, prompt).map_or(0, |(_, start)| start)
        } else {
            model.session_plan_media(
                prompt,
                // Without a generic session, Gemma 4 restores in its own Mtp prefill.
                crate::qwen::spec_session_route(model, drafter).unwrap_or(SessionRoute::Mtp),
                media,
            )
        };
        (reused, None)
    }

    pub(super) fn reuse_media(
        model: &dyn ArchModel,
        drafter: &dyn Speculator,
        prompt: &[u32],
        media: Option<&hipfire_runtime::vision::MediaIdentity>,
    ) -> usize {
        Self::reuse_with_resume_media(model, drafter, prompt, media).0
    }

    pub(super) fn reuse(model: &dyn ArchModel, drafter: &dyn Speculator, prompt: &[u32]) -> usize {
        Self::reuse_media(model, drafter, prompt, None)
    }

    /// The drafter takes the request's configuration; `reused` is the session
    /// point it can resume. The count line or driver-owned floor is enabled
    /// identically to legacy `generate_spec`; a producer-owned floor decides
    /// inside its own step.
    pub fn new(
        drafter: &mut dyn Speculator,
        model: &dyn ArchModel,
        (reused, resume_from): (usize, Option<usize>),
        config: &SpecRequestConfig,
        temperature: f32,
        gpu: Option<&rdna_compute::Gpu>,
        think_close: Option<u32>,
    ) -> Result<Self, String> {
        let retire_raw = hipfire_config::developer_var("HIPFIRE_SPEC_RETIRE").ok();
        let retire_armed = (temperature <= 1e-6 || drafter.supports_sampled_ar_step())
            && drafter.supports_ar_step()
            && (retire_raw.is_some()
                || drafter.retire_break_even().is_some()
                || drafter.retires_on_default_line());
        let retire_line = retire_armed
            .then(|| {
                crate::qwen::spec_retire_break_even(
                    retire_raw.as_deref(),
                    drafter.retire_break_even(),
                )
            })
            .flatten();
        let (floor_owner, floor_snapshot) = match drafter.floor_control() {
            FloorControl::Driver(df) => {
                if let Some(gpu) = gpu {
                    df.prices.set_route(crate::qwen::spec_floor_route_key(gpu));
                }
                (
                    crate::qwen::FloorOwner::Driver,
                    df.snapshot().map(|(prices, _)| prices),
                )
            }
            FloorControl::Producer => (crate::qwen::FloorOwner::Producer, None),
            FloorControl::Unsupported => (crate::qwen::FloorOwner::Unsupported, None),
        };
        let floor_policy = crate::qwen::select_spec_floor_policy(
            floor_owner,
            retire_armed,
            retire_raw.is_some(),
            retire_line,
            floor_snapshot,
        );
        // A live media prefix (dots-ocr) does not imply a target session_begin.
        let route = crate::qwen::spec_session_route(model, drafter);
        drafter.configure_request(*config);
        let retire = match floor_policy {
            crate::qwen::SpecFloorPolicy::CountsLine(line) => Some(line),
            _ => None,
        };
        Ok(Self {
            reused,
            resume_from,
            route,
            retire,
            floor_owner,
            floor_policy,
            think_close,
        })
    }

    /// The request's [`Drafting`] over the drafter it now owns.
    pub fn drafting(&self, drafter: Box<dyn Speculator>) -> Drafting {
        Drafting::with_floor(
            drafter,
            self.retire,
            self.floor_owner,
            self.floor_policy,
            self.think_close,
        )
    }
}

/// The engine's one CACTUS check, for every route and both entry points
/// (the scheduler's `serve::speculative`, refusal `spec_to_ar`; the singleton
/// `run.rs`, refusal `engine_to_legacy`). The delta is normalized
/// ([`SpecRequestConfig::with_cactus_delta`]); one that remains needs a
/// drafter that applies the shared rule ([`Speculator::supports_cactus`]);
/// `Err` is the reason the request does not speculate.
pub(crate) fn admit_cactus(
    config: &mut SpecRequestConfig,
    drafter: &dyn Speculator,
) -> Result<(), String> {
    *config = config.with_cactus_delta(config.cactus_delta);
    let delta = config.cactus_delta;
    if delta == 0.0 || drafter.supports_cactus() {
        Ok(())
    } else {
        Err(format!(
            "drafter {} does not apply CACTUS (cactus_delta {delta})",
            drafter.name()
        ))
    }
}

/// A client abort of a speculative request past its prompt: a target that
/// keeps sessions keeps the `fed` rows of `history` it ran live (target and
/// drafter sit at that row between forwards), as the legacy cancel does, so
/// the next turn continues it. `false`: nothing kept, the caller rolls back.
pub fn keep_fed(
    state: &mut dyn ArchModel,
    gpus: &mut hipfire_runtime::multi_gpu::Gpus,
    history: &[u32],
    fed: usize,
    prompt_len: usize,
) -> bool {
    if !state.keeps_spec_abort_session() || !fed_keepable(history.len(), fed, prompt_len) {
        return false;
    }
    if !crate::common::fail_closed_device_sync(&mut gpus.devices[0]).rolled_back {
        return false;
    }
    state.session_commit_live_mesh(gpus, &history[..fed]);
    true
}

/// `fed` rows are a whole prompt plus decode rows of the history.
fn fed_keepable(history: usize, fed: usize, prompt_len: usize) -> bool {
    (prompt_len..=history).contains(&fed)
}

/// How a forward borrows its speculative target.
pub enum SpecTargetAccess<'a> {
    Borrowed(&'a mut dyn SpecTarget),
    WithModel(&'a mut dyn ArchModel),
}

impl SpecTargetAccess<'_> {
    fn with<R>(&mut self, mut f: impl FnMut(&mut dyn SpecTarget) -> R) -> Result<R, String> {
        match self {
            Self::Borrowed(target) => Ok(f(&mut **target)),
            Self::WithModel(model) => {
                let mut result = None;
                if !model.with_spec_target(&mut |target| result = Some(f(target))) {
                    return Err("the model is no speculative target".into());
                }
                result.ok_or_else(|| "the model did not lend a speculative target".into())
            }
        }
    }
}

/// The engine's speculative forwards on a single-card target: the legacy
/// loop's prefill, window, repair, realign and forced-advance calls.

pub struct DraftForwards<'a> {
    pub gpu: &'a mut rdna_compute::Gpu,
    pub target: SpecTargetAccess<'a>,
    pub id: &'a str,
    pub prompt: &'a [u32],
    /// The session route the drafter resumes on (it begins its own on `Mtp`;
    /// the target begins an `Ar` one).
    pub route: Option<SessionRoute>,
    /// Divergent-render checkpoint position to rewind to before suffix prefill.
    pub resume_from: Option<usize>,
    /// Decode tokens the request may emit (maps the target's context ahead).
    pub budget: usize,
    pub temperature: f32,
    /// When the prompt finished (the prefill/decode split).
    pub prompt_done: &'a mut Option<Instant>,
    /// The exact owner when this request is in the resident batch.
    pub batch_admission: Option<(&'a AttemptKey, BatchGeneration)>,
}

fn abort_requested(id: &str, batch_admission: Option<(&AttemptKey, BatchGeneration)>) -> bool {
    match batch_admission {
        Some((key, generation)) => batch_check_abort_key(key, generation),
        None => check_abort(id),
    }
}

fn set_prefill_rewind(d: &mut dyn Speculator, start: Option<usize>) {
    if let Some(native) = d
        .drafter_any_mut()
        .and_then(|any| any.downcast_mut::<hipfire_arch_qwen4::mtp_spec::Qwen4MtpDrafter>())
    {
        native.set_prefill_rewind(start);
    }
}

impl Forwards for DraftForwards<'_> {
    fn first_use_marker(&self) -> Option<rdna_compute::FirstUseMarker> {
        Some(self.gpu.first_use_marker())
    }

    fn prefill(&mut self, _rows: Range<usize>) -> Result<(usize, Option<Vec<f32>>), String> {
        Err("a speculative prompt runs through its drafter".into())
    }

    fn decode(&mut self, _token: Option<u32>, _top1: bool) -> Result<(u32, super::Next), String> {
        Err("a speculative request decodes in windows".into())
    }

    fn draft_prefill(
        &mut self,
        d: &mut dyn Speculator,
        start: usize,
    ) -> Result<Option<u32>, String> {
        let DraftForwards {
            gpu,
            target,
            id,
            prompt,
            route,
            resume_from,
            budget,
            prompt_done,
            batch_admission,
            ..
        } = self;
        let gpu = &mut **gpu;
        let id = *id;
        let prompt = *prompt;
        let route = *route;
        let resume_from = *resume_from;
        let budget = *budget;
        let batch_admission = *batch_admission;
        let _progress = batch_admission
            .map(|(key, _)| hipfire_runtime::prefill_progress::scope(id, Some(key.attempt_id)));
        let outcome = target.with(|target| -> Result<PrefillOutcome, String> {
            // The request writes the prompt, its budget and one window past the
            // last seed (one-shot advisory for the session begin inside prefill).
            target.session_request_write_limit(
                prompt
                    .len()
                    .saturating_add(budget)
                    .saturating_add(d.block_size()),
            );
            // Two-stage prefill: the first token returns before the drafter's
            // last head fill ([`Forwards::finish_prefill`]).
            d.defer_prefill_tail(true);
            if batch_admission.is_some() && start > 0 {
                set_prefill_rewind(d, Some(start));
            }
            if let Some(ckpt) = resume_from {
                d.rewind_to(gpu, target, ckpt)?;
            }
            let abort = || abort_requested(id, batch_admission);
            let outcome = spec_prefill(
                None,
                gpu,
                d,
                target,
                route,
                prompt,
                &prompt[start..],
                start,
                start > 0,
                resume_from,
                &abort,
            );
            d.defer_prefill_tail(false);
            if batch_admission.is_some() && start > 0 {
                set_prefill_rewind(d, None);
            }
            match outcome? {
                PrefillOutcome::Ready { first_token } => {
                    target.map_ahead_for_decode(gpu, prompt.len(), budget, d.block_size());
                    Ok(PrefillOutcome::Ready { first_token })
                }
                PrefillOutcome::Aborted => Ok(PrefillOutcome::Aborted),
            }
        });
        match outcome?? {
            PrefillOutcome::Ready { first_token } => {
                **prompt_done = Some(Instant::now());
                Ok(Some(first_token))
            }
            PrefillOutcome::Aborted => {
                if let Some((key, _)) = batch_admission {
                    eprintln!(
                        "[engine] speculative prefill abort: {}",
                        serde_json::json!({"id": key.id, "attempt_id": key.attempt_id})
                    );
                }
                Ok(None)
            }
        }
    }

    fn finish_prefill(&mut self, d: &mut dyn Speculator) -> Result<(), String> {
        let DraftForwards { gpu, target, .. } = self;
        target.with(|target| d.finish_prefill(&mut **gpu, target))?
    }

    fn verify(
        &mut self,
        d: &mut dyn Speculator,
        position: usize,
        seed: u32,
        emitted: &[u32],
        max_emit: usize,
        ar: bool,
    ) -> Result<SpecStep, String> {
        let DraftForwards {
            gpu,
            target,
            temperature,
            ..
        } = self;
        let gpu = &mut **gpu;
        let temperature = *temperature;
        target.with(|target| {
            if ar {
                return d
                    .ar_step(gpu, target, position, seed, emitted)
                    .map(|token| SpecStep::new([token], token, 0, 0));
            }
            d.step(
                gpu,
                target,
                position,
                seed,
                emitted,
                None,
                temperature,
                max_emit,
            )
        })?
    }

    fn advance(
        &mut self,
        d: &mut dyn Speculator,
        tokens: &[u32],
        position: usize,
    ) -> Result<bool, String> {
        let DraftForwards {
            gpu,
            target,
            id,
            batch_admission,
            ..
        } = self;
        let gpu = &mut **gpu;
        let id = *id;
        let batch_admission = *batch_admission;
        let abort = || abort_requested(id, batch_admission);
        // Some drafters report "handled" after an abort interrupted their
        // partial advance. The driver treats true as complete, so report the
        // abort and let it roll back instead of committing every forced token.
        target.with(|target| {
            if spec_forced_advance(None, gpu, d, target, tokens, position, &abort)? {
                return Ok(!abort());
            }
            match target.spec_advance(gpu, tokens, position, false, &abort, None)? {
                SpecAdvance::Ready { .. } => Ok(true),
                SpecAdvance::Aborted => Ok(false),
            }
        })?
    }

    fn trim(
        &mut self,
        d: &mut dyn Speculator,
        start: usize,
        seed: u32,
        kept: &[u32],
        ar: bool,
        replay: Option<&[u32]>,
    ) -> Result<Trim, String> {
        let DraftForwards {
            gpu,
            target,
            prompt,
            id,
            route,
            batch_admission,
            ..
        } = self;
        let gpu = &mut **gpu;
        let prompt = *prompt;
        let id = *id;
        let route = *route;
        let batch_admission = *batch_admission;
        target.with(|target| {
            // An AR step retains no pre-window state to restore.
            if !ar && spec_repair_terminal_prefix(None, gpu, d, target, start, seed, kept)? {
                return Ok(Trim::Repaired);
            }
            let Some(tail) = replay else {
                // Inkling finalizes its published window on return; reset
                // invalidates state but leaves the emitted token prefix intact.
                if let Some(error) = spec_reset_for_realign(None, gpu, d, target, true) {
                    return Err(format!("terminal prefix reset failed: {error}"));
                }
                return Ok(Trim::Reset);
            };
            if let Some(error) = spec_reset_for_realign(None, gpu, d, target, false) {
                return Err(format!("prefix realign reset failed: {error}"));
            }
            let mut history = Vec::with_capacity(prompt.len() + tail.len());
            history.extend_from_slice(prompt);
            history.extend_from_slice(tail);
            // The prefill's pick is not history.
            let abort = || abort_requested(id, batch_admission);
            let outcome = spec_prefill(
                None, gpu, d, target, route, &history, &history, 0, false, None, &abort,
            )
            .map_err(|error| format!("spec_prefix_realign: {error}"))?;
            Ok(match outcome {
                PrefillOutcome::Ready { .. } => Trim::Realigned,
                PrefillOutcome::Aborted => Trim::Aborted,
            })
        })?
    }
}

/// The drafter's name stands for it in a `Debug` print.
impl std::fmt::Debug for Drafting {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Drafting")
            .field("drafter", &self.drafter.name())
            .field("owed", &self.owed)
            .field("tally", &self.tally)
            .finish()
    }
}

#[cfg(test)]
pub(crate) use test_drafter::{CactusDrafter, NoDrafter, SampledNgram, SampledNgramCactus};

#[cfg(test)]
mod test_drafter {
    use super::*;
    use rdna_compute::Gpu;

    /// A drafter the fake forwards of the engine's tests never call: they
    /// model target and drafter themselves. [`CactusDrafter`] is the same
    /// drafter with [`Speculator::supports_cactus`]; the two `SampledNgram*`
    /// drafters are named `ngram` and verify sampled requests (the Gemma 4
    /// admission gate without `HIPFIRE_GEMMA4_EAGLE`).
    pub(crate) struct NoDrafter;
    pub(crate) struct CactusDrafter;
    pub(crate) struct SampledNgram;
    pub(crate) struct SampledNgramCactus;

    macro_rules! test_drafter {
        ($name:ident, $cactus:expr, $drafter:expr, $greedy:expr) => {
            impl Speculator for $name {
                fn supports_cactus(&self) -> bool {
                    $cactus
                }
                fn name(&self) -> &'static str {
                    $drafter
                }
                fn requires_greedy(&self) -> bool {
                    $greedy
                }
                fn prefill(
                    &mut self,
                    _: &mut Gpu,
                    _: &mut dyn SpecTarget,
                    _: &[u32],
                    _: &[u32],
                    _: usize,
                    _: bool,
                    _: Option<usize>,
                    _: &dyn Fn() -> bool,
                ) -> Result<PrefillOutcome, String> {
                    unreachable!()
                }
                fn step(
                    &mut self,
                    _: &mut Gpu,
                    _: &mut dyn SpecTarget,
                    _: usize,
                    _: u32,
                    _: &[u32],
                    _: Option<&mut dyn hipfire_runtime::spec::SpecGrammar>,
                    _: f32,
                    _: usize,
                ) -> Result<SpecStep, String> {
                    unreachable!()
                }
                fn reset(&mut self, _: &mut Gpu) -> Result<(), String> {
                    unreachable!()
                }
                fn block_size(&self) -> usize {
                    4
                }
                fn ctx_capacity(&self) -> usize {
                    1 << 20
                }
                fn free(self: Box<Self>, _: &mut Gpu) {}
            }
        };
    }
    test_drafter!(NoDrafter, false, "spec", true);
    test_drafter!(CactusDrafter, true, "spec", true);
    test_drafter!(SampledNgram, false, "ngram", false);
    test_drafter!(SampledNgramCactus, true, "ngram", false);
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::engine::{drive, Emit, Exit, Finish, RequestRun, Verdict};
    use hipfire_runtime::sampler::SamplerConfig;
    use std::cell::{Cell, RefCell};

    pub(in crate::engine) struct ReuseModel {
        pub(in crate::engine) spec_plan_calls: Cell<usize>,
        pub(in crate::engine) spec_session_reuse_calls: Cell<usize>,
        pub(in crate::engine) session_plan_calls: Cell<usize>,
        pub(in crate::engine) media_plan_calls: Cell<usize>,
        pub(in crate::engine) planned_media:
            RefCell<Option<hipfire_runtime::vision::MediaIdentity>>,
        /// The staged engine lanes; `None`: the model stages none.
        pub(in crate::engine) lanes: Option<UnparkFailsLanes>,
        spec_plan: Option<(usize, Option<usize>)>,
        media_reuse: usize,
    }

    impl ReuseModel {
        pub(in crate::engine) fn new(
            spec_plan: Option<(usize, Option<usize>)>,
            media_reuse: usize,
        ) -> Self {
            Self {
                spec_plan_calls: Cell::new(0),
                spec_session_reuse_calls: Cell::new(0),
                session_plan_calls: Cell::new(0),
                media_plan_calls: Cell::new(0),
                planned_media: RefCell::new(None),
                lanes: None,
                spec_plan,
                media_reuse,
            }
        }
    }

    /// Engine lanes whose unpark fails with a transfer error: the move left
    /// state unattested. A CPU test's fake `ReuseGpus::unpark` never calls
    /// it; only the real `Gpus` route of the GPU test reaches the error.
    pub(in crate::engine) struct UnparkFailsLanes;

    impl hipfire_runtime::mesh_family::MeshLanes for UnparkFailsLanes {
        fn lane_capacity(&self) -> usize {
            1
        }
        fn free_lanes(&self) -> usize {
            0
        }
        fn lane_rows(&self) -> usize {
            1
        }
        fn park(
            &mut self,
            _: &mut hipfire_runtime::multi_gpu::Gpus,
            _: u64,
            _: &[u32],
            _: &[u32],
            _: u32,
            _: usize,
        ) -> Result<(), hipfire_runtime::mesh_family::LaneTransferError> {
            unreachable!()
        }
        fn unpark(
            &mut self,
            _: &mut hipfire_runtime::multi_gpu::Gpus,
            _: u64,
            _: &[u32],
            _: Option<&mut dyn Speculator>,
        ) -> Result<(), hipfire_runtime::mesh_family::LaneTransferError> {
            Err(hipfire_runtime::mesh_family::LaneTransferError::Transferred("unpark".into()))
        }
        fn step_lanes(
            &mut self,
            _: &mut hipfire_runtime::multi_gpu::Gpus,
            _: &[(u64, u32, hipfire_runtime::mesh_family::LanePick)],
        ) -> Result<Vec<hipfire_runtime::mesh_family::DecodeOut>, String> {
            unreachable!()
        }
        fn free_lane(&mut self, _: u64) {}
    }

    impl hipfire_runtime::arch_model::ArchModel for ReuseModel {
        fn dim(&self) -> usize {
            1
        }
        fn n_layers(&self) -> usize {
            1
        }
        fn vocab_size(&self) -> usize {
            VOCAB as usize
        }
        fn arch_key(&self) -> &'static str {
            "reuse-test"
        }
        fn kv_cache_mut(&mut self) -> Option<&mut hipfire_runtime::llama::KvCache> {
            None
        }
        fn spec_reuse_plan(&self, _: &[u32], _: &dyn Speculator) -> Option<(usize, Option<usize>)> {
            self.spec_plan_calls.set(self.spec_plan_calls.get() + 1);
            self.spec_plan
        }
        fn spec_session_reuse(&self) -> bool {
            self.spec_session_reuse_calls
                .set(self.spec_session_reuse_calls.get() + 1);
            true
        }
        fn session_plan_capped(
            &self,
            _: &[u32],
            _: hipfire_runtime::session_cache::SessionRoute,
            _: usize,
        ) -> usize {
            self.session_plan_calls
                .set(self.session_plan_calls.get() + 1);
            2
        }
        fn session_plan_media(
            &self,
            _: &[u32],
            _: hipfire_runtime::session_cache::SessionRoute,
            media: Option<&hipfire_runtime::vision::MediaIdentity>,
        ) -> usize {
            self.media_plan_calls.set(self.media_plan_calls.get() + 1);
            *self.planned_media.borrow_mut() = media.cloned();
            self.media_reuse
        }
        fn engine_lanes(&mut self) -> Option<&mut dyn hipfire_runtime::mesh_family::MeshLanes> {
            self.lanes
                .as_mut()
                .map(|l| l as &mut dyn hipfire_runtime::mesh_family::MeshLanes)
        }
        fn free_gpu(self: Box<Self>, _: &mut rdna_compute::Gpu) {}
    }

    struct SessionReuseDrafter;

    impl Speculator for SessionReuseDrafter {
        fn prefill(
            &mut self,
            _: &mut rdna_compute::Gpu,
            _: &mut dyn SpecTarget,
            _: &[u32],
            _: &[u32],
            _: usize,
            _: bool,
            _: Option<usize>,
            _: &dyn Fn() -> bool,
        ) -> Result<PrefillOutcome, String> {
            unreachable!()
        }
        fn step(
            &mut self,
            _: &mut rdna_compute::Gpu,
            _: &mut dyn SpecTarget,
            _: usize,
            _: u32,
            _: &[u32],
            _: Option<&mut dyn hipfire_runtime::spec::SpecGrammar>,
            _: f32,
            _: usize,
        ) -> Result<SpecStep, String> {
            unreachable!()
        }
        fn reset(&mut self, _: &mut rdna_compute::Gpu) -> Result<(), String> {
            unreachable!()
        }
        fn block_size(&self) -> usize {
            4
        }
        fn ctx_capacity(&self) -> usize {
            1 << 20
        }
        fn session_route(&self) -> Option<hipfire_runtime::session_cache::SessionRoute> {
            Some(hipfire_runtime::session_cache::SessionRoute::Mtp)
        }
        fn free(self: Box<Self>, _: &mut rdna_compute::Gpu) {}
    }

    const VOCAB: u64 = 50;
    const EOS: u32 = 49;
    const CLOSE: [u32; 2] = [47, 48];

    /// The target's greedy pick after `state`: a hash of everything it ran.
    fn truth(state: &[u32]) -> u32 {
        let h = state.iter().fold(17u64, |h, &t| {
            h.wrapping_mul(31).wrapping_add(u64::from(t) + 1)
        });
        // Never the EOS or a close token by accident.
        (h % (VOCAB - 3)) as u32
    }

    /// Target and drafter: `ran` is every token the target ran. A window
    /// commits `width` greedy tokens (all accepted but the bonus).
    struct Model {
        prompt: Vec<u32>,
        ran: Vec<u32>,
        width: usize,
        /// A terminal the drafter cannot repair resets; a continuing one
        /// re-prefills.
        repairs: bool,
        trims: Vec<(usize, Vec<u32>, Option<Vec<u32>>)>,
        /// Where each drafter prompt fill started.
        prefills: Vec<usize>,
        /// AR steps (`verify` with `ar`) the request ran.
        ar_steps: usize,
        /// The next advance or realign stops part way on a client abort,
        /// which the wire then reports.
        abort: std::rc::Rc<std::cell::Cell<bool>>,
        abort_in_forward: bool,
        /// A window ends on an accepted EOS draft: it runs every emitted token
        /// and has no bonus (`accepted == emit.len()`), as the committed DSpark
        /// binding does.
        eos_row: bool,
        /// The client aborts while a window runs, before any of it is emitted.
        abort_in_verify: bool,
    }

    impl Forwards for Model {
        fn first_use_marker(&self) -> Option<rdna_compute::FirstUseMarker> {
            Some(rdna_compute::FirstUseMarker {
                kernels: 0,
                recorded_launches: 0,
                graph_blobs: 0,
                replay_state: rdna_compute::replay::ReplayState::Hip,
            })
        }
        fn prefill(&mut self, _: Range<usize>) -> Result<(usize, Option<Vec<f32>>), String> {
            unreachable!()
        }
        fn decode(
            &mut self,
            _: Option<u32>,
            _: bool,
        ) -> Result<(u32, crate::engine::Next), String> {
            unreachable!()
        }
        fn draft_prefill(
            &mut self,
            _: &mut dyn Speculator,
            start: usize,
        ) -> Result<Option<u32>, String> {
            self.prefills.push(start);
            self.ran = self.prompt.clone();
            Ok(Some(truth(&self.ran)))
        }
        fn finish_prefill(&mut self, _: &mut dyn Speculator) -> Result<(), String> {
            Ok(())
        }
        fn verify(
            &mut self,
            _: &mut dyn Speculator,
            position: usize,
            seed: u32,
            _: &[u32],
            max_emit: usize,
            ar: bool,
        ) -> Result<SpecStep, String> {
            assert_eq!(
                self.ran.len(),
                position,
                "a window starts where the target is"
            );
            if self.abort_in_verify {
                self.abort.set(true);
            }
            self.ran.push(seed);
            let n = if ar {
                self.ar_steps += 1;
                1
            } else {
                self.width.min(max_emit)
            };
            let mut emit = Vec::new();
            for i in 0..n {
                let t = truth(&self.ran);
                emit.push(t);
                if i + 1 < n || (self.eos_row && !ar) {
                    self.ran.push(t);
                }
            }
            let last = *emit.last().unwrap();
            let accepted = if self.eos_row && !ar { n } else { n - 1 };
            Ok(SpecStep::new(emit, last, accepted, accepted))
        }
        fn advance(
            &mut self,
            _: &mut dyn Speculator,
            tokens: &[u32],
            position: usize,
        ) -> Result<bool, String> {
            if self.abort_in_forward {
                self.abort.set(true);
                self.ran.extend_from_slice(&tokens[..tokens.len() / 2]);
                return Ok(false);
            }
            assert_eq!(self.ran.len(), position);
            self.ran.extend_from_slice(tokens);
            Ok(true)
        }
        fn trim(
            &mut self,
            _: &mut dyn Speculator,
            start: usize,
            seed: u32,
            kept: &[u32],
            _: bool,
            replay: Option<&[u32]>,
        ) -> Result<Trim, String> {
            self.trims
                .push((start, kept.to_vec(), replay.map(<[u32]>::to_vec)));
            if self.repairs {
                self.ran.truncate(start);
                self.ran.push(seed);
                self.ran.extend_from_slice(&kept[..kept.len() - 1]);
                return Ok(Trim::Repaired);
            }
            Ok(match replay {
                None => {
                    self.ran.clear();
                    Trim::Reset
                }
                Some(_) if self.abort_in_forward => {
                    self.abort.set(true);
                    self.ran.clear();
                    Trim::Aborted
                }
                Some(tail) => {
                    self.ran = [&self.prompt[..], tail].concat();
                    Trim::Realigned
                }
            })
        }
    }

    /// The wire: `eos_at`-th emission is the EOS id; the `close_at`-th forces
    /// the two close tokens.
    #[derive(Default)]
    struct Wire {
        history: Vec<u32>,
        emitted: Vec<u32>,
        eos_at: Option<usize>,
        close_at: Option<usize>,
        cap: Option<usize>,
        abort: std::rc::Rc<std::cell::Cell<bool>>,
        /// The EOS id stays out of the history (the Inkling-2 wire).
        eos_uncommitted: bool,
        /// The client aborts right after this emission.
        abort_after: Option<usize>,
    }

    impl Emit for Wire {
        fn commit_prompt(&mut self) {}
        fn emit(&mut self, token: u32) -> Result<(Verdict, Vec<u32>), String> {
            self.emitted.push(token);
            self.history.push(token);
            let n = self.emitted.len();
            if self.abort_after == Some(n) {
                self.abort.set(true);
            }
            if self.eos_at == Some(n) {
                // The fake model never picks the EOS id: substitute it.
                *self.emitted.last_mut().unwrap() = EOS;
                if self.eos_uncommitted {
                    self.history.pop();
                }
                return Ok((Verdict::Eos, Vec::new()));
            }
            let close = if self.close_at == Some(n) {
                CLOSE.to_vec()
            } else {
                Vec::new()
            };
            Ok((Verdict::Continue, close))
        }
        fn history(&self) -> &[u32] {
            &self.history
        }
        fn aborted(&self) -> bool {
            self.abort.get()
        }
        fn window_cap(&self) -> Option<usize> {
            self.cap
        }
    }

    fn greedy() -> SamplerConfig {
        SamplerConfig {
            temperature: 0.0,
            top_p: 1.0,
            repeat_penalty: 1.0,
            repeat_window: 0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            blocked_tokens: Vec::new(),
            top_k: None,
            min_p: None,
        }
    }

    fn model(width: usize, repairs: bool) -> Model {
        Model {
            prompt: vec![1, 2, 3, 4, 5],
            ran: Vec::new(),
            width,
            repairs,
            trims: Vec::new(),
            prefills: Vec::new(),
            ar_steps: 0,
            abort: Default::default(),
            abort_in_forward: false,
            eos_row: false,
            abort_in_verify: false,
        }
    }

    fn run(m: &mut Model, wire: &mut Wire, budget: usize) -> (Exit, RequestRun) {
        run_from(m, wire, budget, 0)
    }

    fn run_from(
        m: &mut Model,
        wire: &mut Wire,
        budget: usize,
        reused: usize,
    ) -> (Exit, RequestRun) {
        let mut run = RequestRun::new(m.prompt.len(), reused, budget, greedy(), 1)
            .with_drafting(Drafting::new(Box::new(NoDrafter), None));
        let exit = drive(&mut run, m, wire);
        (exit, run)
    }

    /// The tokens greedy AR emits: each the target's pick after the prompt
    /// and every earlier emission (forced tokens included).
    fn ar_reference(prompt: &[u32], emitted: &[u32]) -> Vec<u32> {
        let mut state = prompt.to_vec();
        let mut out = Vec::new();
        for &t in emitted {
            if CLOSE.contains(&t) || t == EOS {
                out.push(t);
            } else {
                out.push(truth(&state));
            }
            state.push(t);
        }
        out
    }

    /// HIPF-1724: a delta acts only on a sampled request with a finite
    /// positive delta; a drafter without the shared rule refuses it.
    #[test]
    fn admit_cactus_clears_idle_deltas_and_refuses_unsupported_drafters() {
        let config = |temp: f32, cactus_delta: f32| SpecRequestConfig {
            temp,
            cactus_delta,
            ..SpecRequestConfig::default()
        };
        for (temp, delta) in [
            (0.0, 0.1),
            (1e-7, 0.1),
            (0.7, 0.0),
            (0.7, -0.1),
            (0.7, f32::NAN),
            (0.7, f32::INFINITY),
        ] {
            let mut c = config(temp, delta);
            assert_eq!(admit_cactus(&mut c, &NoDrafter), Ok(()), "{temp} {delta}");
            assert_eq!(c.cactus_delta.to_bits(), 0f32.to_bits(), "{temp} {delta}");
        }
        let mut c = config(0.7, 0.1);
        let refused = admit_cactus(&mut c, &NoDrafter).unwrap_err();
        assert!(refused.contains("does not apply CACTUS"), "{refused}");
        assert_eq!(c.cactus_delta, 0.1);
    }

    /// HIPF-1724 B1: every engine config builder carries the request delta to
    /// `admit_cactus` (the singleton producers once dropped it): a drafter
    /// without the rule refuses it, a drafter with the rule keeps it, and a
    /// greedy request clears it.
    #[test]
    fn every_engine_config_builder_carries_the_delta_to_admit_cactus() {
        let sampler = |temperature: f32| SamplerConfig {
            temperature,
            top_p: 0.9,
            ..SamplerConfig::greedy()
        };
        let builders: [(&str, &dyn Fn(f32, f32) -> SpecRequestConfig); 4] = [
            ("inkling", &|t, d| {
                crate::dense::inkling_spec_config(&sampler(t), 7, d)
            }),
            ("gemma4", &|t, d| {
                crate::dense::gemma4_spec_config(&sampler(t), 7, false, d)
            }),
            ("glimmer", &|t, d| {
                crate::engine::glimmer::spec_config(&sampler(t), 7, d)
            }),
            ("qwen", &|t, d| {
                crate::qwen::qwen_spec_config(
                    0,
                    false,
                    false,
                    &NoDrafter,
                    "gfx1151",
                    &sampler(t),
                    7,
                    false,
                    d,
                )
            }),
        ];
        for (name, build) in builders {
            let mut refused = build(0.7, 0.5);
            assert_eq!(refused.cactus_delta, 0.5, "{name}");
            assert!(admit_cactus(&mut refused, &NoDrafter).is_err(), "{name}");
            let mut kept = build(0.7, 0.5);
            assert_eq!(admit_cactus(&mut kept, &CactusDrafter), Ok(()), "{name}");
            assert_eq!(kept.cactus_delta, 0.5, "{name}");
            for (t, d) in [(0.0, 0.5), (0.7, f32::INFINITY), (0.7, -1.0)] {
                assert_eq!(
                    build(t, d).cactus_delta.to_bits(),
                    0f32.to_bits(),
                    "{name} {t} {d}"
                );
            }
        }
    }

    #[test]
    fn a_whole_prompt_reuse_still_runs_the_drafter_prefill_for_the_first_token() {
        let mut m = model(4, true);
        let mut wire = Wire::default();
        let (exit, _) = run_from(&mut m, &mut wire, 6, 5);
        assert_eq!(exit, Exit::Finished(Finish::Length));
        assert_eq!(m.prefills, [5]);
        assert_eq!(wire.emitted, ar_reference(&m.prompt, &wire.emitted));
    }

    #[test]
    fn full_windows_emit_the_ar_stream_and_flush_the_last_seed() {
        let mut m = model(4, true);
        let mut wire = Wire::default();
        let (exit, run) = run(&mut m, &mut wire, 10);
        assert_eq!(exit, Exit::Finished(Finish::Length));
        assert_eq!(wire.emitted, ar_reference(&m.prompt, &wire.emitted));
        assert_eq!(wire.emitted.len(), 10);
        // first token, then windows of 4, 4, 1 (the budget caps the last).
        let d = run.drafting().unwrap();
        assert_eq!((d.tally.windows, d.tally.accepted), (3, 3 + 3));
        assert!(m.trims.is_empty());
        assert_eq!(
            m.ran,
            [&m.prompt[..], &wire.emitted[..]].concat(),
            "the target ends on the history"
        );
    }

    #[test]
    fn a_stop_inside_a_window_is_repaired_and_the_stop_flushed() {
        let mut m = model(4, true);
        let mut wire = Wire {
            eos_at: Some(3),
            ..Wire::default()
        };
        let (exit, run) = run(&mut m, &mut wire, 10);
        assert_eq!(exit, Exit::Finished(Finish::Stop));
        assert_eq!(wire.emitted.len(), 3);
        assert_eq!(run.generated(), 2, "EOS is not counted");
        assert_eq!(m.trims.len(), 1);
        assert_eq!(m.trims[0].2, None, "a terminal trims without a replay");
        // The EOS committed like any token (the wire's history holds the id
        // the model ran).
        assert_eq!(m.ran, [&m.prompt[..], &wire.history[..]].concat());
        assert!(!run.drafting().unwrap().invalidated);
    }

    #[test]
    fn an_unrepairable_terminal_resets_and_flushes_nothing() {
        let mut m = model(4, false);
        let mut wire = Wire {
            eos_at: Some(3),
            ..Wire::default()
        };
        let (exit, run) = run(&mut m, &mut wire, 10);
        assert_eq!(exit, Exit::Finished(Finish::Stop));
        assert!(m.ran.is_empty(), "no flush onto the reset state");
        assert!(run.drafting().unwrap().invalidated);
    }

    /// A drafter whose windows leave an accepted EOS row on the target
    /// ([`Speculator::commits_accepted_eos_row`]); the fake forwards model it.
    struct EosRowDrafter;

    impl Speculator for EosRowDrafter {
        fn prefill(
            &mut self,
            _: &mut rdna_compute::Gpu,
            _: &mut dyn SpecTarget,
            _: &[u32],
            _: &[u32],
            _: usize,
            _: bool,
            _: Option<usize>,
            _: &dyn Fn() -> bool,
        ) -> Result<PrefillOutcome, String> {
            unreachable!()
        }
        fn step(
            &mut self,
            _: &mut rdna_compute::Gpu,
            _: &mut dyn SpecTarget,
            _: usize,
            _: u32,
            _: &[u32],
            _: Option<&mut dyn hipfire_runtime::spec::SpecGrammar>,
            _: f32,
            _: usize,
        ) -> Result<SpecStep, String> {
            unreachable!()
        }
        fn reset(&mut self, _: &mut rdna_compute::Gpu) -> Result<(), String> {
            unreachable!()
        }
        fn block_size(&self) -> usize {
            4
        }
        fn ctx_capacity(&self) -> usize {
            1 << 20
        }
        fn commits_accepted_eos_row(&self) -> bool {
            true
        }
        fn free(self: Box<Self>, _: &mut rdna_compute::Gpu) {}
    }

    /// A window that ends on an accepted EOS (no bonus) ran the EOS row; the
    /// history excludes the EOS, so the engine trims that row away and the
    /// target holds exactly the prompt and the emitted tokens (the legacy
    /// Inkling terminal). A bonus EOS ran no row and needs no trim.
    #[test]
    fn an_accepted_eos_row_is_trimmed_off_the_target() {
        for (eos_row, want_trims) in [(true, 1), (false, 0)] {
            let mut m = model(4, true);
            m.eos_row = eos_row;
            // Emission 5 is the last token of the first window (1 + 4).
            let mut wire = Wire {
                eos_at: Some(5),
                eos_uncommitted: true,
                ..Wire::default()
            };
            let mut run = RequestRun::new(m.prompt.len(), 0, 10, greedy(), 1)
                .with_drafting(Drafting::new(Box::new(EosRowDrafter), None));
            let exit = drive(&mut run, &mut m, &mut wire);
            assert_eq!(exit, Exit::Finished(Finish::Stop), "eos_row={eos_row}");
            assert_eq!(m.trims.len(), want_trims, "eos_row={eos_row}");
            assert_eq!(wire.history.len(), 4, "the EOS stays out of the history");
            assert_eq!(
                m.ran,
                [&m.prompt[..], &wire.history[..]].concat(),
                "eos_row={eos_row}"
            );
            assert!(!run.drafting().unwrap().invalidated);
        }
    }

    #[test]
    fn a_close_at_a_window_end_runs_ahead_of_the_next_window() {
        let mut m = model(4, true);
        // Emission 5 ends the second window (1 + 4).
        let mut wire = Wire {
            close_at: Some(5),
            ..Wire::default()
        };
        let (exit, _) = run(&mut m, &mut wire, 12);
        assert_eq!(exit, Exit::Finished(Finish::Length));
        assert_eq!(&wire.emitted[5..7], &CLOSE);
        assert_eq!(wire.emitted, ar_reference(&m.prompt, &wire.emitted));
        assert!(m.trims.is_empty());
        assert_eq!(m.ran, [&m.prompt[..], &wire.emitted[..]].concat());
    }

    #[test]
    fn a_close_inside_a_window_realigns_when_unrepairable() {
        let mut m = model(4, false);
        let mut wire = Wire {
            close_at: Some(3),
            ..Wire::default()
        };
        let (exit, _) = run(&mut m, &mut wire, 12);
        assert_eq!(exit, Exit::Finished(Finish::Length));
        assert_eq!(&wire.emitted[3..5], &CLOSE);
        assert_eq!(wire.emitted, ar_reference(&m.prompt, &wire.emitted));
        // The realign replays every committed token but the seed.
        assert_eq!(m.trims[0].2.as_deref(), Some(&wire.emitted[..2]));
        assert_eq!(m.ran, [&m.prompt[..], &wire.emitted[..]].concat());
    }

    #[test]
    fn the_window_cap_keeps_a_close_on_a_window_end() {
        let mut m = model(4, false);
        let mut wire = Wire {
            close_at: Some(3),
            cap: Some(2),
            ..Wire::default()
        };
        let (exit, _) = run(&mut m, &mut wire, 12);
        assert_eq!(exit, Exit::Finished(Finish::Length));
        assert!(m.trims.is_empty(), "windows of 2 end exactly on the close");
        assert_eq!(wire.emitted, ar_reference(&m.prompt, &wire.emitted));
    }

    #[test]
    fn a_request_below_the_retire_line_retires_to_ar_steps() {
        let mut m = model(4, true);
        let mut wire = Wire::default();
        // Each window costs 100 tokens against 4 committed: the early check
        // retires after its 8 windows.
        let line = BreakEven {
            base: 100.0,
            per_1k_ctx: 0.0,
            per_row: 0.0,
        };
        let mut run = RequestRun::new(m.prompt.len(), 0, 50, greedy(), 1)
            .with_drafting(Drafting::new(Box::new(NoDrafter), Some(line)));
        assert_eq!(
            drive(&mut run, &mut m, &mut wire),
            Exit::Finished(Finish::Length)
        );
        let d = SpecDone::of(run.drafting().unwrap());
        // The first token, 8 windows of 4, then one token per AR step.
        assert_eq!(d.tally.windows, 8);
        assert_eq!(d.tally.retired_at, Some(5 + 8 * 4));
        assert_eq!(d.tally.ar_steps, 50 - 1 - 8 * 4);
        assert_eq!(m.ar_steps, d.tally.ar_steps);
        assert_eq!(wire.emitted, ar_reference(&m.prompt, &wire.emitted));
        assert_eq!(m.ran, [&m.prompt[..], &wire.emitted[..]].concat());
    }

    #[test]
    fn an_advance_stopped_by_an_abort_keeps_nothing_live() {
        let mut m = model(4, true);
        let mut wire = Wire {
            close_at: Some(5),
            abort: m.abort.clone(),
            ..Wire::default()
        };
        m.abort_in_forward = true;
        let (exit, run) = run(&mut m, &mut wire, 12);
        assert_eq!(exit, Exit::Aborted);
        assert_eq!(&wire.emitted[5..7], &CLOSE, "the close was forced");
        // `keep_fed` refuses a position under the prompt: the abort rolls back.
        assert_eq!(run.position, 0);
    }

    #[test]
    fn a_realign_stopped_by_an_abort_keeps_nothing_live() {
        let mut m = model(4, false);
        let mut wire = Wire {
            close_at: Some(3),
            abort: m.abort.clone(),
            ..Wire::default()
        };
        m.abort_in_forward = true;
        let (exit, run) = run(&mut m, &mut wire, 12);
        assert_eq!(exit, Exit::Aborted);
        assert_eq!(m.trims.len(), 1);
        assert_eq!(
            wire.emitted.len(),
            3,
            "no template tokens after cancellation"
        );
        assert_eq!(run.generated(), 3);
        assert_eq!(run.position, 0);
    }

    /// An abort inside a window stops the stream before the next token and
    /// trims the window to the emitted prefix as a terminal (no replay); the
    /// target holds the `fed` rows of the history that `keep_fed` keeps.
    #[test]
    fn an_abort_inside_a_window_trims_to_the_emitted_prefix() {
        let mut m = model(4, true);
        // Emission 1 is the prompt's pick; the first window emits 2..=5.
        let mut wire = Wire {
            abort_after: Some(3),
            abort: m.abort.clone(),
            ..Wire::default()
        };
        let (exit, run) = run(&mut m, &mut wire, 12);
        assert_eq!(exit, Exit::Aborted);
        assert_eq!(wire.emitted.len(), 3, "no token after the abort");
        assert_eq!(wire.emitted, ar_reference(&m.prompt, &wire.emitted));
        assert_eq!(m.trims, [(5, wire.emitted[1..].to_vec(), None)]);
        assert_eq!(run.position, m.prompt.len() + wire.history.len() - 1);
        assert_eq!(
            m.ran,
            [&m.prompt[..], &wire.history[..wire.history.len() - 1]].concat()
        );
        assert!(fed_keepable(
            m.prompt.len() + wire.history.len(),
            run.position,
            m.prompt.len()
        ));

        // A drafter that cannot repair resets: nothing is kept.
        let mut m = model(4, false);
        let mut wire = Wire {
            abort_after: Some(3),
            abort: m.abort.clone(),
            ..Wire::default()
        };
        let (exit, run) = run_from(&mut m, &mut wire, 12, 0);
        assert_eq!(exit, Exit::Aborted);
        assert_eq!(wire.emitted.len(), 3);
        assert_eq!(m.trims[0].2, None, "an abort trims without a replay");
        assert!(m.ran.is_empty());
        assert_eq!(run.position, 0);

        // The token the abort follows forced template tokens: none goes out,
        // and the window trims without a replay.
        let mut m = model(4, false);
        let mut wire = Wire {
            abort_after: Some(3),
            close_at: Some(3),
            abort: m.abort.clone(),
            ..Wire::default()
        };
        let (exit, _) = run_from(&mut m, &mut wire, 12, 0);
        assert_eq!(exit, Exit::Aborted);
        assert_eq!(wire.emitted.len(), 3, "no forced token after the abort");
        assert_eq!(m.trims[0].2, None, "an abort trims without a replay");
    }

    /// An abort that lands while a window runs emits none of it; the window
    /// trims to its seed's row, so the target holds the committed history,
    /// which `keep_fed` keeps (as when the abort lands between windows).
    #[test]
    fn an_abort_during_a_window_emits_none_of_it() {
        let mut m = model(4, true);
        m.abort_in_verify = true;
        let mut wire = Wire {
            abort: m.abort.clone(),
            ..Wire::default()
        };
        let (exit, run) = run(&mut m, &mut wire, 12);
        assert_eq!(exit, Exit::Aborted);
        assert_eq!(wire.emitted.len(), 1, "only the prompt's pick");
        assert_eq!(m.trims.len(), 1);
        assert_eq!(m.trims[0].1.len(), 1, "the seed's row only");
        assert_eq!(m.trims[0].2, None, "an abort trims without a replay");
        assert_eq!(m.ran, [&m.prompt[..], &wire.history[..]].concat());
        assert_eq!(run.position, m.prompt.len() + wire.history.len());
        assert!(fed_keepable(
            m.prompt.len() + wire.history.len(),
            run.position,
            m.prompt.len()
        ));
    }

    #[test]
    fn an_abort_after_the_finishing_token_still_finishes() {
        let mut m = model(4, true);
        let mut wire = Wire {
            eos_at: Some(3),
            abort_after: Some(3),
            eos_uncommitted: true,
            abort: m.abort.clone(),
            ..Wire::default()
        };
        let (exit, _) = run(&mut m, &mut wire, 12);
        assert!(matches!(exit, Exit::Finished(_)), "{exit:?}");
    }

    #[test]
    fn only_a_whole_prompt_within_the_history_is_kept() {
        assert!(fed_keepable(9, 5, 5));
        assert!(fed_keepable(9, 9, 5));
        assert!(!fed_keepable(9, 4, 5), "a part-run prompt is not kept");
        assert!(!fed_keepable(9, 0, 5), "an aborted advance or realign");
        assert!(!fed_keepable(9, 10, 5), "past the committed history");
    }

    #[test]
    fn batch_abort_poll_matches_the_exact_admission_generation() {
        let _guard = crate::ar::generation_test_lock();
        let id = format!("spec-abort-generation-{}", std::process::id());
        let attempt_id = 1;
        let old = hipfire_engine::terminal::batch_announce_terminal(&id, attempt_id)
            .expect("first batch admission");
        assert!(hipfire_engine::terminal::batch_clear_terminal_at_generation(&id, attempt_id, old));
        let current = hipfire_engine::terminal::batch_announce_terminal(&id, attempt_id)
            .expect("replacement batch admission");
        hipfire_engine::terminal::batch_apply_terminal_control("abort", &id, attempt_id);

        let key = AttemptKey::new(&id, attempt_id);
        assert!(!abort_requested(&id, Some((&key, old))));
        assert!(abort_requested(&id, Some((&key, current))));
        assert!(
            hipfire_engine::terminal::batch_clear_terminal_at_generation(&id, attempt_id, current)
        );
    }

    #[test]
    fn speculative_reuse_keeps_text_checkpoint_but_uses_media_aware_planning() {
        use hipfire_runtime::vision::{ImageFingerprint, MediaIdentity, MediaSlot};

        let prompt = [1, 2, 3, 4, 5];
        let drafter = SessionReuseDrafter;
        let text_model = ReuseModel::new(Some((3, Some(2))), 7);
        assert_eq!(
            Plan::reuse_with_resume_media(&text_model, &drafter, &prompt, None),
            (3, Some(2))
        );
        assert_eq!(text_model.spec_plan_calls.get(), 1);
        assert_eq!(text_model.spec_session_reuse_calls.get(), 0);

        let media = MediaIdentity::new(vec![MediaSlot {
            fingerprint: ImageFingerprint::from_bytes(b"resume-media"),
            slot_start: 2,
            len: 2,
        }]);
        let media_model = ReuseModel::new(Some((1, Some(0))), 7);
        assert_eq!(
            Plan::reuse_with_resume_media(&media_model, &drafter, &prompt, Some(&media)),
            (7, None)
        );
        assert_eq!(media_model.spec_plan_calls.get(), 0);
        assert_eq!(media_model.spec_session_reuse_calls.get(), 1);
        assert_eq!(media_model.session_plan_calls.get(), 0);
        assert_eq!(media_model.media_plan_calls.get(), 1);
        assert_eq!(*media_model.planned_media.borrow(), Some(media));
    }

    #[test]
    fn driver_owned_floor_admits_retires_and_stamps_floor_report() {
        use hipfire_runtime::spec::{DriverFloor, FloorControl, FloorSnapshotSource};
        use hipfire_runtime::spec_prices::{PinnedPrices, LOAD_PRICE_WINDOW_ROWS};

        struct DriverFloorDrafter {
            floor: DriverFloor,
        }
        impl Speculator for DriverFloorDrafter {
            fn prefill(
                &mut self,
                _: &mut rdna_compute::Gpu,
                _: &mut dyn SpecTarget,
                _: &[u32],
                _: &[u32],
                _: usize,
                _: bool,
                _: Option<usize>,
                _: &dyn Fn() -> bool,
            ) -> Result<PrefillOutcome, String> {
                unreachable!()
            }
            fn step(
                &mut self,
                _: &mut rdna_compute::Gpu,
                _: &mut dyn SpecTarget,
                _: usize,
                _: u32,
                _: &[u32],
                _: Option<&mut dyn hipfire_runtime::spec::SpecGrammar>,
                _: f32,
                _: usize,
            ) -> Result<SpecStep, String> {
                unreachable!()
            }
            fn reset(&mut self, _: &mut rdna_compute::Gpu) -> Result<(), String> {
                unreachable!()
            }
            fn block_size(&self) -> usize {
                4
            }
            fn ctx_capacity(&self) -> usize {
                1 << 20
            }
            fn supports_ar_step(&self) -> bool {
                true
            }
            fn floor_control(&mut self) -> FloorControl<'_> {
                FloorControl::Driver(&mut self.floor)
            }
            fn free(self: Box<Self>, _: &mut rdna_compute::Gpu) {}
        }

        let mut drafter = DriverFloorDrafter {
            floor: DriverFloor::new(4, false),
        };
        let mut window_us = [0.0f32; LOAD_PRICE_WINDOW_ROWS + 1];
        window_us[3] = 1000.0;
        window_us[4] = 1000.0;
        drafter.floor.freeze_snapshot(
            PinnedPrices {
                ar_us: 100.0,
                window_us,
                full_rows: 4,
            },
            FloorSnapshotSource::LoadCalibrated,
        );
        let cfg = SpecRequestConfig::default();
        let target = crate::qwen::plan_spec_session_tests::Model { spec_reuse: false };
        let plan = Plan::new(&mut drafter, &target, (0, None), &cfg, 0.0, None, None)
            .expect("driver-owned floor must be admitted on the engine loop");
        assert!(plan.floor_policy.driver());
        let mut m = model(4, true);
        let mut wire = Wire::default();
        let mut run = RequestRun::new(m.prompt.len(), 0, 50, greedy(), 1)
            .with_drafting(plan.drafting(Box::new(drafter)));
        assert_eq!(
            drive(&mut run, &mut m, &mut wire),
            Exit::Finished(Finish::Length)
        );
        let done = SpecDone::finish(run.draft.as_mut().unwrap());
        assert!(m.ar_steps > 0, "floor retirement must run AR steps");
        assert!(done.tally.retired_at.is_some());
        assert!(done.floor.is_some(), "driver floor must emit floor report");
        let mut wire_done = serde_json::json!({});
        crate::qwen::qwen_spec_engine_done(&mut wire_done, &done);
        assert_eq!(wire_done["floor"]["policy"], "counts-pinned");
        assert_eq!(wire_done["floor"]["source"], "load-calibrated");
        assert_eq!(wire_done["floor"]["retires"], 1);
        assert!(wire_done["floor"]["observed_windows"].as_u64().unwrap() > 0);
        assert!(wire_done["floor"]["break_even"].is_number());
    }

    #[test]
    fn dots_ocr_ngram_keeps_live_prefix_without_target_session() {
        use hipfire_runtime::spec_ngram::{ChainSpeculator, NgramDrafter};

        let mut drafter = ChainSpeculator::new(NgramDrafter::new(2, 4), 4, 64, false);
        let cfg = SpecRequestConfig::default();
        let target = crate::qwen::plan_spec_session_tests::Model { spec_reuse: false };
        for reused in [0, 6] {
            let plan =
                Plan::new(&mut drafter, &target, (reused, None), &cfg, 0.0, None, None).unwrap();
            assert_eq!((plan.route, plan.reused), (None, reused));
        }
        let target = crate::qwen::plan_spec_session_tests::Model { spec_reuse: true };
        let plan = Plan::new(&mut drafter, &target, (0, None), &cfg, 0.0, None, None).unwrap();
        assert_eq!(plan.route, Some(SessionRoute::Ar));
    }

    /// A drafter with an AR step and no measured line retires on the shared
    /// default line unless it declines it (the Inkling-2 routes, whose legacy
    /// loop retires only on a measured line or `HIPFIRE_SPEC_RETIRE`); a
    /// measured line arms it either way.
    #[test]
    fn a_drafter_without_a_default_line_never_retires() {
        struct LineDrafter {
            default_line: bool,
            line: Option<hipfire_runtime::spec_retire::BreakEven>,
        }
        impl Speculator for LineDrafter {
            fn prefill(
                &mut self,
                _: &mut rdna_compute::Gpu,
                _: &mut dyn SpecTarget,
                _: &[u32],
                _: &[u32],
                _: usize,
                _: bool,
                _: Option<usize>,
                _: &dyn Fn() -> bool,
            ) -> Result<PrefillOutcome, String> {
                unreachable!()
            }
            fn step(
                &mut self,
                _: &mut rdna_compute::Gpu,
                _: &mut dyn SpecTarget,
                _: usize,
                _: u32,
                _: &[u32],
                _: Option<&mut dyn hipfire_runtime::spec::SpecGrammar>,
                _: f32,
                _: usize,
            ) -> Result<SpecStep, String> {
                unreachable!()
            }
            fn reset(&mut self, _: &mut rdna_compute::Gpu) -> Result<(), String> {
                unreachable!()
            }
            fn block_size(&self) -> usize {
                4
            }
            fn ctx_capacity(&self) -> usize {
                1 << 20
            }
            fn supports_ar_step(&self) -> bool {
                true
            }
            fn retires_on_default_line(&self) -> bool {
                self.default_line
            }
            fn retire_break_even(&self) -> Option<hipfire_runtime::spec_retire::BreakEven> {
                self.line
            }
            fn free(self: Box<Self>, _: &mut rdna_compute::Gpu) {}
        }

        let cfg = SpecRequestConfig::default();
        let target = crate::qwen::plan_spec_session_tests::Model { spec_reuse: false };
        let default = hipfire_runtime::spec_retire::DEFAULT_BREAK_EVEN;
        let measured = hipfire_runtime::spec_retire::BreakEven {
            base: 3.0,
            per_1k_ctx: 0.2,
            per_row: 0.1,
        };
        for (default_line, line, want) in [
            (true, None, Some(default)),
            (false, None, None),
            (true, Some(measured), Some(measured)),
            (false, Some(measured), Some(measured)),
        ] {
            let mut drafter = LineDrafter { default_line, line };
            let plan = Plan::new(&mut drafter, &target, (0, None), &cfg, 0.0, None, None).unwrap();
            assert_eq!(
                plan.retire, want,
                "default_line={default_line} line={line:?}"
            );
        }
    }
}
