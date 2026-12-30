// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! The engine loop's N-request scheduler (G12, the #868 batch-of-N step).
//!
//! Every live request is a [`RequestRun`]; [`Scheduler::tick`] is one step of
//! all of them, and the tick boundary is the yield point between epochs: the
//! caller drains its inbox, admits arrivals and settles terminals there.
//!
//! - **Resident.** One request at a time owns the model's resident state: it
//!   prefills there at the singleton's prompt cadence (hybrid state is
//!   chunking-sensitive, so prompts never run as lane tiles), and a request
//!   that is alone also decodes there exactly as the batch of one does
//!   (device-token greedy decode, nothing drained between tokens). Requests
//!   wait for it in arrival order.
//! - **Joint prompts.** Ordinary backends prefill two or more queued cold
//!   prompts the lanes take ([`Batch::joins`]) together in lanes of their own,
//!   in joint forwards byte-equal to singleton prefill
//!   ([`Batch::prefill_joint`]), within free lanes and the tick's row budget.
//!   Direct-only backends use this path even for one long prompt and never fall
//!   back to resident prefill; their first tokens stream with the burst.
//! - **Lanes.** A greedy request that decodes while others are live moves into
//!   a lane of its own ([`Batch::park`]); every tick runs one decode epoch
//!   over the decoding lanes, at most `lane_rows` of them, round-robin. A lane
//!   row is byte-identical to the singleton's decode row, so a request's
//!   tokens do not depend on how many others ran beside it.
//! - **One tick** = resident epochs, then one lane epoch: a prompt and other
//!   requests' decode rows advance in the same step. The resident state runs
//!   one epoch per tick (a prompt chunk, a decode, or the move into a lane);
//!   once its request moved into a lane the next queued request takes it in
//!   the same tick, so a burst of short prompts all prefill before the lane
//!   epoch that runs their first tokens; requests that arrive while the
//!   resident state is free join the burst ([`Scheduler::takes_arrivals`]).
//!   The requests that moved this tick stream their first lane token
//!   together right before that epoch. Established AR lanes can stream before
//!   resident prefill when every lane fits in the next epoch. A prompt epoch
//!   that takes the tick past its row budget ([`Batch::row_budget`]) streams
//!   held tokens first: they never wait for more prompt rows than one tick
//!   runs. While lanes decode, a resident prompt epoch runs at most that
//!   budget (where the family's prompt bytes do not follow the cut), so a
//!   long prompt stalls them for one budget of rows per tick, not a chunk.
//! - A request that samples (temperature, penalties) parks like a greedy one:
//!   its lane row comes back as logits and it draws with its own RNG, so its
//!   tokens are the singleton's for the same seed.
//! - An abort or failure ends only its own request; [`Ended`] names where its
//!   state was, so the caller releases exactly that.
//!   An abort during prefill ends a lane as aborted even if it already sent
//!   a terminal token before that prefill.
//! - A speculative request ([`super::spec`]) runs one window ([`Work::Verify`])
//!   per tick on the resident state, beside the lane epoch of the AR
//!   requests. Where the lanes run windows ([`Batch::lane_takes`]) it moves
//!   into a lane at a window boundary like a decoding AR request, its
//!   drafter's state with it, and the drafter goes back to the load for the
//!   next one; every tick then runs one window epoch over the window lanes.
//!   The tick's first prompt streams its first token at once; one that
//!   moves into its lane right after a later prompt of the tick holds its
//!   first token ([`Emit::holds_first`]) and streams it with the tick's
//!   burst. Native MTP streams a ready seed pair before another prefill;
//!   the next lane epoch still runs the entire burst together.
//!   "First" counts prompt rows: a prompt the session restored whole runs
//!   0 rows, so the request after it is still the tick's first prompt.
//!   Otherwise it stays resident until it finishes and the next queued
//!   request takes the resident state after it. [`Ended`] hands a resident
//!   one's drafter back.

use super::spec::{Drafting, Trim};
use super::{step, Emit, Exit, Forwards, Next, RequestRun, Verdict, Work};
use hipfire_runtime::spec::{SpecStep, Speculator};
use std::collections::VecDeque;
use std::ops::Range;

/// Where a request's state lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    /// Waiting for the resident state; nothing allocated.
    Queued,
    Resident,
    Lane,
}

/// An AR prompt slice's disposition on the resident state.
#[derive(Debug, PartialEq)]
pub enum PromptSlice {
    /// Leave the whole prompt epoch to the standard request step.
    Whole,
    /// The slicer estimates that this many rows fit in one forward.
    Fits(usize),
    /// The prompt is still in flight; keep the resident request in place.
    Pending,
    /// A completed prompt forward, applied like a normal prefill result.
    Complete(usize, Option<Vec<f32>>),
}

/// The model and wire side of the scheduled requests, addressed by the
/// caller's request index.
pub trait Batch {
    /// Requests the model's lanes hold at once (0: no lanes).
    fn lane_capacity(&mut self) -> usize;
    /// Lanes one lane epoch runs at most.
    fn lane_rows(&mut self) -> usize;
    /// Rows one tick runs at most (`serve.max_batch_tokens`): first tokens
    /// held for a burst never wait for prompt rows past it.
    fn row_budget(&mut self) -> usize;
    /// Prompt row cap while `active_lanes` decode and `queued_prompts` wait.
    /// Defaults to [`Self::row_budget`].
    fn prompt_row_budget(&mut self, _active_lanes: usize, _queued_prompts: usize) -> usize {
        self.row_budget()
    }
    /// Minimum prompt-row grid step for adaptive leftovers after earlier rows ran.
    fn prompt_grid_step(&mut self) -> usize {
        1
    }
    /// Optionally run an AR resident prompt slice. `peers` reports whether
    /// lanes were active at the start of this resident epoch.
    fn prefill_slice(
        &mut self,
        _idx: usize,
        _rows: Range<usize>,
        _peers: bool,
    ) -> Result<PromptSlice, String> {
        Ok(PromptSlice::Whole)
    }

    /// Whether cold requests must enter lanes directly instead of the resident state.
    fn direct_lanes(&mut self) -> bool {
        false
    }
    /// Whether direct lane prefills create speculative window lanes.
    fn direct_windows(&mut self) -> bool {
        false
    }
    /// Whether [`Self::prefill_with_lanes`] may run on this backend.
    fn supports_mixed_prefill_lanes(&mut self) -> bool {
        false
    }
    /// Optional combined resident prefill + AR lane decode in one GPU forward.
    /// Returns `Ok(None)` when the backend declines mixed execution (leaving
    /// resident state and lanes untouched).
    #[allow(clippy::type_complexity)]
    fn prefill_with_lanes(
        &mut self,
        _idx: usize,
        _rows: Range<usize>,
        _lanes: &[(usize, u32, bool)],
    ) -> Result<Option<((usize, Option<Vec<f32>>), Vec<Next>)>, String> {
        Ok(None)
    }
    /// Marker for first-use costs on the resident device's driver-owned spec floor.
    fn first_use_marker(&self) -> Option<rdna_compute::FirstUseMarker>;
    /// Begin `idx` on the resident state (session restore or reset).
    /// `concurrent` excludes idle slots and completed conversation records.
    fn begin(&mut self, idx: usize, concurrent: bool) -> Result<RequestRun, String>;
    /// [`Forwards::prefill`] of the resident `idx`.
    fn prefill(
        &mut self,
        idx: usize,
        rows: Range<usize>,
    ) -> Result<(usize, Option<Vec<f32>>), String>;
    /// [`Forwards::prefill_rerun`] of the resident `idx`.
    fn prefill_rerun(&mut self, idx: usize) -> Result<Option<usize>, String>;
    /// [`Forwards::decode`] of the resident `idx`; `keep` lets a greedy
    /// row's argmax stay on the device ([`Next::Device`]).
    fn decode(
        &mut self,
        idx: usize,
        token: Option<u32>,
        top1: bool,
        keep: bool,
    ) -> Result<(u32, Next), String>;
    /// Move the resident `idx` into a lane; its next row runs `seed`.
    fn park(&mut self, idx: usize, seed: u32, remaining: usize) -> Result<(), String>;
    /// Whether queued `idx` may prefill cold in a lane of its own beside
    /// other queued prompts ([`Self::prefill_joint`]): its prompt rows.
    fn joins(&mut self, idx: usize) -> Option<usize>;
    /// Whether a lone queued `idx` should prefill straight into a free lane
    /// when peer lanes are already decoding (keeping `k=1` on resident state).
    fn joins_with_peers(&mut self, _idx: usize) -> bool {
        false
    }
    /// Prefill every queued `idxs` cold into a lane of its own, the prompts
    /// in joint forwards: each one's run and, in order, its prompt's final
    /// logits row ([`Next::Logits`], the run picks the first token) or, in a
    /// lane that runs windows, the lane's own pick ([`Next::Top1`], its first
    /// window's seed). `Ok(None)`: refused before any lane was taken (records
    /// may already have given their lanes up to make room).
    #[allow(clippy::type_complexity)]
    fn prefill_joint(&mut self, idxs: &[usize]) -> Result<Option<Vec<(RequestRun, Next)>>, String>;
    /// Whether `idx` may decode in a lane: an AR request in AR lanes, a
    /// speculative one in lanes that run windows.
    fn lane_takes(&mut self, idx: usize) -> bool;
    /// Move the resident speculative `idx`, at a window boundary, into a
    /// lane that runs its windows ([`RequestRun::take_window_drafting`]).
    fn park_window(&mut self, idx: usize, run: &mut RequestRun) -> Result<(), String>;
    /// One lane epoch: each `(idx, token, logits)` runs `token`; each row's
    /// argmax ([`Next::Top1`]) or, with `logits`, the row ([`Next::Logits`]).
    fn step_lanes(&mut self, rows: &[(usize, u32, bool)]) -> Result<Vec<Next>, String>;
    /// One window epoch: each `(idx, drafts)` lane verifies at most `drafts`
    /// drafts on its seed; returns each one's committed tokens.
    fn step_windows(&mut self, rows: &[(usize, usize)]) -> Result<Vec<Vec<u32>>, String>;
    /// The window lane `idx` stopped on the `kept`-th token its last window
    /// committed, before the last one: [`MeshLanes::trim_window`].
    ///
    /// [`MeshLanes::trim_window`]: hipfire_runtime::mesh_family::MeshLanes::trim_window
    fn trim_window(&mut self, idx: usize, kept: usize) -> Result<(), String>;
    /// Record how many requests hold state when `idx` also holds state.
    fn note_active_lanes(&mut self, idx: usize, active: usize);
    /// [`Emit::commit_prompt`] of `idx`.
    fn commit_prompt(&mut self, idx: usize);
    /// Like [`Emit::emit`], but an AR lane streams before it runs the row.
    fn emit(&mut self, idx: usize, token: u32) -> Result<(Verdict, Vec<u32>), String>;
    /// [`Emit::history`] of `idx`.
    fn history(&self, idx: usize) -> &[u32];
    /// [`Emit::aborted`] of `idx`.
    fn aborted(&self, idx: usize) -> bool;
    /// [`Emit::window_cap`] of `idx`.
    fn window_cap(&self, idx: usize) -> Option<usize>;
    /// The speculative forwards of the resident `idx`.
    type Draft<'a>: Forwards
    where
        Self: 'a;
    fn draft(&mut self, idx: usize) -> Result<Self::Draft<'_>, String>;
}

/// A request that left the scheduler: how, and where its state was.
#[derive(Debug)]
pub struct Ended {
    pub idx: usize,
    pub place: Place,
    pub exit: Exit,
    /// Completion tokens it counted.
    pub generated: usize,
    pub(super) first_commit: Option<std::time::Instant>,
    /// A speculative request's drafter and windows.
    pub drafting: Option<Drafting>,
    /// Rows its model state ran (prompt included).
    pub fed: usize,
}

struct Req {
    place: Place,
    /// `None` while queued.
    run: Option<RequestRun>,
    /// Moved into its lane this tick; its next row's token is not streamed
    /// yet ([`Scheduler::stream_fresh`]).
    fresh: bool,
    /// The next AR row's wire result, if it already streamed.
    ahead: Option<Result<ArEmit, String>>,
    /// Its lane runs speculative windows.
    window: bool,
}

struct ArEmit {
    verdict: Verdict,
    close: Vec<u32>,
    forward: bool,
}

#[derive(Default)]
pub struct Scheduler {
    reqs: Vec<Option<Req>>,
    /// Admitted requests waiting for the resident state, oldest first.
    queue: VecDeque<usize>,
    resident: Option<usize>,
    /// A request that ended on the resident state still holds it until the
    /// caller settled it ([`Self::release_resident`]): a finished one until
    /// its terminal commits, an aborted or failed one until its rollback ran
    /// (and a speculative one's drafter is back), so the next request never
    /// begins on a state that rollback then resets.
    held: bool,
    /// Round-robin start of the next lane epoch.
    cursor: usize,
    /// Prompt rows this tick ran so far ([`Batch::row_budget`]).
    prompt_rows: usize,
    /// Do not hold ready MTP seed pairs behind the rest of the prompt burst.
    stream_seed_pairs: bool,
    /// Whether this tick's lane epoch already ran inside a mixed prefill+lanes forward.
    lanes_ran_this_tick: bool,
}

impl Scheduler {
    pub(super) fn new(stream_seed_pairs: bool) -> Self {
        Self {
            stream_seed_pairs,
            ..Self::default()
        }
    }

    /// Admit request `idx`: it waits for the resident state.
    pub fn admit(&mut self, idx: usize) {
        if self.reqs.len() <= idx {
            self.reqs.resize_with(idx + 1, || None);
        }
        self.reqs[idx] = Some(Req {
            place: Place::Queued,
            run: None,
            fresh: false,
            ahead: None,
            window: false,
        });
        self.queue.push_back(idx);
    }

    /// The resident request that ended was settled: the resident state takes
    /// the next request.
    pub fn release_resident(&mut self) {
        self.held = false;
    }

    /// The drafter a live speculative request holds (route decisions read
    /// the load's drafter while it is out).
    pub fn drafter(&self) -> Option<&dyn Speculator> {
        self.reqs
            .iter()
            .flatten()
            .find_map(|req| req.run.as_ref()?.drafting())
            .map(|d| &*d.drafter)
    }

    /// Every live speculative request's drafting, taken out of its run (a
    /// driver that stops serving hands the drafter back to its load).
    pub fn take_drafting(&mut self) -> Vec<Drafting> {
        self.reqs
            .iter_mut()
            .flatten()
            .filter_map(|req| req.run.take().and_then(RequestRun::into_drafting))
            .collect()
    }

    /// Whether a tick would run anything.
    pub fn busy(&self) -> bool {
        self.reqs
            .iter()
            .flatten()
            .any(|req| req.place != Place::Queued)
            || !self.queue.is_empty()
    }

    /// Requests that hold state (resident or in a lane), by index.
    pub fn active(&self) -> impl Iterator<Item = usize> + '_ {
        self.reqs
            .iter()
            .enumerate()
            .filter(|(_, req)| req.as_ref().is_some_and(|req| req.place != Place::Queued))
            .map(|(idx, _)| idx)
    }

    fn lanes(&self) -> impl Iterator<Item = usize> + '_ {
        self.reqs
            .iter()
            .enumerate()
            .filter(|(_, req)| req.as_ref().is_some_and(|req| req.place == Place::Lane))
            .map(|(idx, _)| idx)
    }

    fn run_mut(&mut self, idx: usize) -> &mut RequestRun {
        self.reqs[idx]
            .as_mut()
            .and_then(|req| req.run.as_mut())
            .expect("a scheduled request past the queue has its run")
    }

    fn end(&mut self, idx: usize, exit: Exit) -> Ended {
        let req = self.reqs[idx].take().expect("ending a live request");
        if self.resident == Some(idx) {
            self.resident = None;
            self.held = true;
        }
        self.queue.retain(|&queued| queued != idx);
        // A token streamed ahead of its lane row counts too.
        let generated = req.run.as_ref().map_or(0, RequestRun::generated)
            + usize::from(req.ahead.is_some_and(|result| {
                result.is_ok_and(|emit| emit.forward && emit.verdict != Verdict::Eos)
            }));
        Ended {
            idx,
            place: req.place,
            exit,
            generated,
            first_commit: req.run.as_ref().and_then(|run| run.first_commit),
            fed: req.run.as_ref().map_or(0, |run| run.position),
            drafting: req.run.and_then(RequestRun::into_drafting),
        }
    }

    /// One step of every live request: [`Self::prompts`], then
    /// [`Self::lanes_step`]. Returns the requests that ended.
    pub fn tick(&mut self, b: &mut impl Batch) -> Vec<Ended> {
        let mut ended = self.prompts(b);
        ended.extend(self.lanes_step(b));
        ended
    }

    /// The prompt epochs of a tick: [`Self::joint`], then the resident
    /// epochs. A request that left the resident state for a lane hands it to
    /// the next in line within the tick: queued prompts that each finish in
    /// one epoch all reach this tick's lane epoch (their first tokens share
    /// it), a longer prompt takes one epoch per tick. Aborts are polled again
    /// before every epoch inside the tick, as `drive` does. While
    /// [`Self::takes_arrivals`], requests admitted after it returned run
    /// their prompts in this tick on a further call.
    pub fn prompts(&mut self, b: &mut impl Batch) -> Vec<Ended> {
        let mut ended = Vec::new();
        let live: Vec<usize> = (0..self.reqs.len())
            .filter(|&idx| self.reqs[idx].is_some())
            .collect();
        for idx in live {
            if b.aborted(idx) {
                ended.push(self.end(idx, Exit::Aborted));
            }
        }
        self.joint(b, &mut ended);
        while self.start(b, &mut ended) && self.resident_epoch(b, &mut ended) {}
        ended
    }

    /// One joint prompt epoch: the queued prompts [`Batch::joins`] takes, in
    /// arrival order while they fit the free lanes and the tick's row budget,
    /// prefill together. Direct-only backends use every free lane regardless
    /// of prompt size and send even one cold prompt here.
    fn joint(&mut self, b: &mut impl Batch, ended: &mut Vec<Ended>) {
        let direct = b.direct_lanes();
        let lane_count = self.lanes().count();
        let held = lane_count + usize::from(self.resident.is_some());
        let capacity = b.lane_capacity();
        let free = capacity.saturating_sub(held);
        if direct && capacity == 0 {
            while let Some(idx) = self.queue.front().copied() {
                ended.push(self.end(
                    idx,
                    Exit::Failed("direct lane prefill is unavailable".into()),
                ));
            }
            return;
        }
        // A lone queued prompt joins only when peer lanes are already decoding
        // and the family prefers batched lane prefill over serial resident
        // prefill plus park copy.
        let allow_lone_peer = !direct
            && lane_count > 0
            && self.resident.is_none()
            && self
                .queue
                .front()
                .is_some_and(|&idx| b.joins_with_peers(idx));
        let min_pick = if direct || allow_lone_peer { 1 } else { 2 };
        if self.queue.len() < min_pick || free < min_pick {
            return;
        }
        let budget = if direct {
            usize::MAX
        } else {
            let has_window_lanes = self
                .lanes()
                .any(|l| self.reqs[l].as_ref().is_some_and(|r| r.window));
            let resident_spec = self
                .resident
                .is_some_and(|idx| self.run_mut(idx).drafting().is_some());
            let row_budget = b.row_budget();
            let dynamic_budget = if lane_count > 0 && !has_window_lanes && !resident_spec {
                b.prompt_row_budget(lane_count, self.queue.len())
            } else {
                row_budget
            };
            row_budget
                .min(dynamic_budget)
                .saturating_sub(self.prompt_rows)
        };
        let (mut picked, mut rows) = (Vec::new(), 0);
        let queue: Vec<usize> = self.queue.iter().copied().collect();
        for idx in queue {
            if picked.len() == free {
                break;
            }
            let Some(n) = b.joins(idx) else {
                if direct {
                    ended.push(self.end(
                        idx,
                        Exit::Failed("request cannot prefill directly into lanes".into()),
                    ));
                }
                continue;
            };
            if !direct {
                if n > budget - rows {
                    break;
                }
                rows += n;
            }
            picked.push(idx);
        }
        if picked.len() < min_pick {
            return;
        }
        let runs = match b.prefill_joint(&picked) {
            Ok(Some(runs)) if runs.len() == picked.len() => runs,
            Ok(None) if direct => {
                for idx in picked {
                    ended.push(
                        self.end(idx, Exit::Failed("direct lane prefill was refused".into())),
                    );
                }
                return;
            }
            Ok(None) => return,
            failed => {
                let error = failed.err().unwrap_or_else(|| {
                    format!(
                        "a joint prefill of {} prompts returned another count",
                        picked.len()
                    )
                });
                for idx in picked {
                    ended.push(self.end(idx, Exit::Failed(error.clone())));
                }
                return;
            }
        };
        self.prompt_rows = self.prompt_rows.saturating_add(rows);
        self.queue.retain(|idx| !picked.contains(idx));
        let direct_windows = direct && b.direct_windows();
        for (idx, (run, first)) in picked.into_iter().zip(runs) {
            let req = self.reqs[idx].as_mut().expect("a queued request is live");
            req.place = Place::Lane;
            req.fresh = true;
            req.window = matches!(first, Next::Top1(_)) && (!direct || direct_windows);
            req.run = Some(run);
            b.commit_prompt(idx);
            let run = self.run_mut(idx);
            let end = run.prompt_len;
            let applied = match first {
                Next::Logits(row) => run.apply_prefill(end, Some(row), b.history(idx)),
                Next::Top1(seed) => run.apply_prefill_pick(end, seed),
                Next::Device => Err("a joint prompt's first token stayed on the device".into()),
            };
            if let Err(error) = applied {
                ended.push(self.end(idx, Exit::Failed(error)));
            }
        }
    }

    /// Whether a request admitted now still begins in this tick: the
    /// resident state is free and nothing holds it.
    pub fn takes_arrivals(&self) -> bool {
        self.resident.is_none() && !self.held
    }

    /// A new prompt can start before the next lane epoch; no prompt is ready.
    pub(super) fn waits_for_refill(&self) -> bool {
        self.takes_arrivals() && self.queue.is_empty() && self.lanes().next().is_some()
    }

    /// The lane epoch that ends a tick.
    pub fn lanes_step(&mut self, b: &mut impl Batch) -> Vec<Ended> {
        let mut ended = Vec::new();
        if self.lanes_ran_this_tick {
            self.stream_fresh(b, &mut ended);
            self.lanes_ran_this_tick = false;
        } else {
            self.lane_epoch(b, &mut ended);
        }
        self.prompt_rows = 0;
        ended
    }

    /// Whether a request holds the resident state now: the one already on
    /// it, or the queue front if it can later leave it for a lane (or,
    /// without lanes, if it is alone).
    fn start(&mut self, b: &mut impl Batch, ended: &mut Vec<Ended>) -> bool {
        if self.resident.is_some() {
            return true;
        }
        if self.held {
            return false;
        }
        let idx = loop {
            let Some(&idx) = self.queue.front() else {
                return false;
            };
            if !b.aborted(idx) {
                break idx;
            }
            ended.push(self.end(idx, Exit::Aborted));
        };
        let lanes = self.lanes().count();
        let capacity = b.lane_capacity();
        if lanes > 0 && lanes >= capacity {
            return false;
        }
        if b.direct_lanes() {
            return false;
        }
        self.queue.pop_front();
        self.resident = Some(idx);
        let req = self.reqs[idx].as_mut().expect("a queued request is live");
        req.place = Place::Resident;
        match b.begin(idx, lanes > 0 || !self.queue.is_empty()) {
            Ok(run) => {
                req.run = Some(run);
                true
            }
            Err(error) => {
                ended.push(self.end(idx, Exit::Failed(error)));
                false
            }
        }
    }

    /// The resident request's next epoch; a request that decodes while
    /// others are live moves into a lane (after one drained decode when its
    /// next token is still on the device; a speculative one at its next
    /// window boundary). Whether the resident state is free for the next
    /// request (it moved or was aborted).
    fn resident_epoch(&mut self, b: &mut impl Batch, ended: &mut Vec<Ended>) -> bool {
        let Some(idx) = self.resident else {
            return false;
        };
        if b.aborted(idx) {
            ended.push(self.end(idx, Exit::Aborted));
            return true;
        }
        // While AR lanes decode, a prompt epoch runs at most the tick's row
        // budget, so a long prompt never stalls them past it (an AR prompt:
        // a speculative one's drafter owns its chunking, and speculative
        // window lanes do not calibrate the AR dynamic budget so they keep
        // `row_budget()`).
        let lane_count = self.lanes().count();
        let has_lanes = lane_count > 0;
        let has_window_lanes = self
            .lanes()
            .any(|l| self.reqs[l].as_ref().is_some_and(|r| r.window));
        let resident_spec = self.run_mut(idx).drafting().is_some();
        let prompt_range = match self.run_mut(idx).next_work() {
            Work::Prefill { rows } => Some(rows),
            _ => None,
        };
        let row_budget = b.row_budget();
        let mut cap = if has_lanes {
            if has_window_lanes || resident_spec {
                row_budget.max(1)
            } else {
                let budget = b.prompt_row_budget(lane_count, self.queue.len()).max(1);
                if budget < row_budget.max(1) {
                    let remaining = budget.saturating_sub(self.prompt_rows);
                    if prompt_range.is_some()
                        && self.prompt_rows > 0
                        && remaining < b.prompt_grid_step().max(1)
                    {
                        return false;
                    }
                    remaining.max(1)
                } else {
                    budget
                }
            }
        } else {
            usize::MAX
        };
        let prompt_position = prompt_range.as_ref().map(|rows| rows.start);
        let prompt = prompt_range.as_ref().map(|rows| rows.len().min(cap));
        // Only the first prompt streams its first token before the burst.
        let later = self.prompt_rows > 0;
        if let Some(rows) = prompt {
            // Stream before a snapshot drain, but not when an early token
            // could wait another tick for its forward.
            if has_lanes && b.lane_capacity() <= b.lane_rows().max(1) {
                self.stream_ready_ar(b);
            }
            if self.prompt_rows.saturating_add(rows) > row_budget {
                self.stream_fresh(b, ended);
            }
        }
        let is_ar_prefill = prompt_range.is_some() && self.run_mut(idx).drafting().is_none();
        let mut ran_mixed = false;
        if let (true, Some(rows)) = (
            is_ar_prefill
                && has_lanes
                && !self.lanes_ran_this_tick
                && b.supports_mixed_prefill_lanes(),
            prompt_range.as_ref(),
        ) {
            let live_lanes: Vec<usize> = self.lanes().collect();
            let all_ready_ar = !live_lanes.is_empty()
                && live_lanes
                    .iter()
                    .all(|&l| self.reqs[l].as_ref().is_some_and(|r| !r.window && !r.fresh));
            if all_ready_ar {
                let take = live_lanes.len().min(b.lane_rows().max(1));
                let mut lane_rows = Vec::with_capacity(take);
                for j in 0..take {
                    let lidx = live_lanes[(self.cursor + j) % live_lanes.len()];
                    if b.aborted(lidx) {
                        ended.push(self.end(lidx, Exit::Aborted));
                        continue;
                    }
                    let run = self.run_mut(lidx);
                    if let Work::Decode { token: Some(token) } = run.next_work() {
                        let logits = !run.greedy();
                        if self.stream_ar(b, lidx, token, ended) {
                            lane_rows.push((lidx, token, logits));
                        }
                    }
                }
                if !lane_rows.is_empty() {
                    let end = rows.end.min(rows.start.saturating_add(cap));
                    match b.prefill_with_lanes(idx, rows.start..end, &lane_rows) {
                        Ok(Some(((new_end, logits), picks))) if picks.len() == lane_rows.len() => {
                            self.cursor = (self.cursor + take) % live_lanes.len();
                            self.lanes_ran_this_tick = true;
                            ran_mixed = true;
                            for (&(lidx, ..), pick) in lane_rows.iter().zip(picks) {
                                let ArEmit { verdict, close, .. } = self.reqs[lidx]
                                    .as_mut()
                                    .and_then(|req| req.ahead.take())
                                    .expect("each AR row streamed before its forward")
                                    .expect("each scheduled AR row has a successful emit");
                                let run = self.run_mut(lidx);
                                run.apply_decode(pick, verdict, &close, b.history(lidx));
                                if let Work::Done(finish) = run.next_work() {
                                    ended.push(self.end(lidx, Exit::Finished(finish)));
                                }
                            }
                            if logits.is_some() {
                                b.commit_prompt(idx);
                            }
                            let history = b.history(idx);
                            if let Err(error) =
                                self.run_mut(idx).apply_prefill(new_end, logits, history)
                            {
                                ended.push(self.end(idx, Exit::Failed(error)));
                                return false;
                            }
                        }
                        Ok(None) => {}
                        failed => {
                            let error = failed.err().unwrap_or_else(|| {
                                format!(
                                    "a mixed epoch of {} lanes returned another count",
                                    lane_rows.len()
                                )
                            });
                            for &(lidx, ..) in &lane_rows {
                                ended.push(self.end(lidx, Exit::Failed(error.clone())));
                            }
                            ended.push(self.end(idx, Exit::Failed(error)));
                            return false;
                        }
                    }
                }
            }
        }
        let mut ran_slice = false;
        if !ran_mixed && is_ar_prefill {
            let rows = prompt_range
                .as_ref()
                .expect("an AR prefill has prompt rows");
            // Offer the operator limit to the slicer. Keep the adaptive cap
            // on refusal and the remaining budget after earlier prompts.
            let tile_cap = if has_lanes && !later {
                row_budget.max(1)
            } else {
                cap
            };
            let rows = rows.start..rows.end.min(rows.start.saturating_add(tile_cap));
            let _phase = hipfire_runtime::prefill_progress::prompt_phase();
            match b.prefill_slice(idx, rows, has_lanes) {
                Ok(PromptSlice::Whole) => {}
                Ok(PromptSlice::Fits(count)) => cap = count,
                Ok(PromptSlice::Pending) => return false,
                Ok(PromptSlice::Complete(end, logits)) => {
                    if logits.is_some() {
                        b.commit_prompt(idx);
                    }
                    if let Err(error) = self.run_mut(idx).apply_prefill(end, logits, b.history(idx))
                    {
                        ended.push(self.end(idx, Exit::Failed(error)));
                        return false;
                    }
                    ran_slice = true;
                }
                Err(error) => {
                    // A partial tile changed device state. Only rollback may discard it.
                    ended.push(self.end(idx, Exit::Failed(error)));
                    return false;
                }
            }
        }

        let lanes = self.lanes().count();
        let others = lanes > 0 || !self.queue.is_empty();
        let parks = others && lanes < b.lane_capacity() && b.lane_takes(idx);
        // Where a request moves: its seed is host-known (a speculative
        // request's already emitted).
        let boundary = |work: &Work| {
            matches!(
                work,
                Work::Decode { token: Some(_) } | Work::Verify { ar: false, .. }
            )
        };
        let run = self.run_mut(idx);
        // A parking request at its boundary moves without an epoch; every
        // other resident request runs one.
        if !ran_mixed && !ran_slice && !(parks && boundary(&run.next_work())) {
            let mut one = One {
                b,
                idx,
                keep: !parks,
                hold: parks && later,
                cap,
            };
            if let Err(error) = step(run, &mut one) {
                ended.push(self.end(idx, Exit::Failed(error)));
                return false;
            }
        }
        if let Some(before) = prompt_position {
            let rows = self.run_mut(idx).position.saturating_sub(before);
            self.prompt_rows = self.prompt_rows.saturating_add(rows);
        }
        let run = self.run_mut(idx);
        if run.interrupted {
            ended.push(self.end(idx, Exit::Aborted));
            return false;
        }
        let work = run.next_work();
        if let Work::Done(finish) = work {
            ended.push(self.end(idx, Exit::Finished(finish)));
            return false;
        }
        if !(parks && boundary(&work)) {
            return false;
        }
        let window = matches!(work, Work::Verify { .. });
        let held = run.generated() == 0;
        let parked = match work {
            Work::Decode {
                token: Some(seed), ..
            } => {
                let remaining = run.remaining();
                b.park(idx, seed, remaining)
            }
            _ => b.park_window(idx, run),
        };
        if let Err(error) = parked {
            ended.push(self.end(idx, Exit::Failed(error)));
            return false;
        }
        self.resident = None;
        let req = self.reqs[idx].as_mut().expect("parked request is live");
        req.place = Place::Lane;
        // A window lane's seed was streamed on the resident state, unless
        // its prompt held it (nothing emitted yet).
        req.fresh = !window || held;
        req.window = window;
        // A ready pair need not wait for the remaining serial prefills.
        if self.stream_seed_pairs
            && window
            && held
            && self
                .reqs
                .iter()
                .flatten()
                .filter(|req| req.fresh && req.window)
                .nth(1)
                .is_some()
        {
            self.stream_fresh(b, ended);
        }
        true
    }

    /// Stream the first lane token of every request that moved into its lane
    /// this tick, all at once before the lane epoch runs them (a burst's
    /// first tokens go out together, one lane step earlier than run-then-
    /// emit).
    fn stream_fresh(&mut self, b: &mut impl Batch, ended: &mut Vec<Ended>) {
        // A seed can finish its request before the lane epoch counts it.
        let active = self.active().count();
        for idx in self.active() {
            b.note_active_lanes(idx, active);
        }
        let fresh: Vec<usize> = self
            .lanes()
            .filter(|&idx| self.reqs[idx].as_ref().is_some_and(|req| req.fresh))
            .collect();
        for idx in fresh {
            if b.aborted(idx) {
                ended.push(self.end(idx, Exit::Aborted));
                continue;
            }
            let req = self.reqs[idx].as_mut().expect("a lane request is live");
            req.fresh = false;
            let window = req.window;
            let run = req.run.as_mut().expect("a lane request has its run");
            let Work::Decode { token: Some(seed) } = run.next_work() else {
                continue;
            };
            if window {
                // The seed is not run yet: a stop on it trims nothing.
                self.window_token(b, idx, seed, None, ended);
                continue;
            }
            self.stream_ar(b, idx, seed, ended);
        }
    }

    fn stream_ready_ar(&mut self, b: &mut impl Batch) {
        for (idx, req) in self.reqs.iter_mut().enumerate() {
            let Some(req) = req else {
                continue;
            };
            if req.place != Place::Lane
                || req.fresh
                || req.window
                || req.ahead.is_some()
                || b.aborted(idx)
            {
                continue;
            }
            let run = req.run.as_ref().expect("a lane request has its run");
            if let Work::Decode { token: Some(token) } = run.next_work() {
                // Keep the lane reserved until its epoch handles the result.
                req.ahead = Some(Self::emit_ar(b, idx, token));
            }
        }
    }

    fn emit_ar(b: &mut impl Batch, idx: usize, token: u32) -> Result<ArEmit, String> {
        let before = b.history(idx).len();
        let (verdict, close) = b.emit(idx, token)?;
        Ok(ArEmit {
            verdict,
            close,
            forward: verdict == Verdict::Continue || b.history(idx).len() != before,
        })
    }

    /// Stream once, even if a prompt epoch or the burst sent the token.
    fn stream_ar(
        &mut self,
        b: &mut impl Batch,
        idx: usize,
        token: u32,
        ended: &mut Vec<Ended>,
    ) -> bool {
        let req = self.reqs[idx].as_mut().expect("a lane request is live");
        match req
            .ahead
            .take()
            .unwrap_or_else(|| Self::emit_ar(b, idx, token))
        {
            Ok(emitted) if !emitted.forward => {
                let run = self.run_mut(idx);
                run.apply_decode(
                    Next::Top1(token),
                    emitted.verdict,
                    &emitted.close,
                    b.history(idx),
                );
                let Work::Done(finish) = run.next_work() else {
                    unreachable!("a terminal verdict finishes the request");
                };
                ended.push(self.end(idx, Exit::Finished(finish)));
                false
            }
            Ok(emitted) => {
                req.ahead = Some(Ok(emitted));
                true
            }
            Err(error) => {
                ended.push(self.end(idx, Exit::Failed(error)));
                false
            }
        }
    }

    /// One decode epoch over at most `lane_rows` decoding lanes, round-robin
    /// (window lanes run theirs as one window epoch).
    fn lane_epoch(&mut self, b: &mut impl Batch, ended: &mut Vec<Ended>) {
        self.stream_fresh(b, ended);
        let lanes: Vec<usize> = self.lanes().collect();
        if lanes.is_empty() {
            return;
        }
        let take = lanes.len().min(b.lane_rows().max(1));
        let mut rows = Vec::with_capacity(take);
        let mut windows = Vec::new();
        for j in 0..take {
            let idx = lanes[(self.cursor + j) % lanes.len()];
            if b.aborted(idx) {
                ended.push(self.end(idx, Exit::Aborted));
                continue;
            }
            let window = self.reqs[idx].as_ref().is_some_and(|req| req.window);
            let run = self.run_mut(idx);
            match run.next_work() {
                // A window commits at most its drafts plus one.
                Work::Decode { token: Some(_) } if window => {
                    windows.push((idx, run.remaining() - 1));
                }
                Work::Decode { token: Some(token) } => {
                    let logits = !run.greedy();
                    if self.stream_ar(b, idx, token, ended) {
                        rows.push((idx, token, logits));
                    }
                }
                work => {
                    let error = format!("a lane request has no host token to run: {work:?}");
                    ended.push(self.end(idx, Exit::Failed(error)));
                }
            }
        }
        self.cursor = (self.cursor + take) % lanes.len();
        if !windows.is_empty() {
            // Reserve every seed before sharing the remaining rows among drafts
            // (`serve.max_batch_tokens` counts verify rows; same rule as #1525).
            let spare = b.row_budget().saturating_sub(rows.len() + windows.len());
            let share = spare / windows.len();
            let extra = spare % windows.len();
            for (i, (_, drafts)) in windows.iter_mut().enumerate() {
                *drafts = (*drafts).min(share + usize::from(i < extra));
            }
            self.window_epoch(b, &windows, ended);
        }
        if rows.is_empty() {
            return;
        }
        let picks = match b.step_lanes(&rows) {
            Ok(picks) if picks.len() == rows.len() => picks,
            failed => {
                let error = failed.err().unwrap_or_else(|| {
                    format!("a lane epoch of {} rows returned another count", rows.len())
                });
                for &(idx, ..) in &rows {
                    ended.push(self.end(idx, Exit::Failed(error.clone())));
                }
                return;
            }
        };
        for (&(idx, ..), pick) in rows.iter().zip(picks) {
            let ArEmit { verdict, close, .. } = self.reqs[idx]
                .as_mut()
                .and_then(|req| req.ahead.take())
                .expect("each AR row streamed before its forward")
                .expect("each scheduled AR row has a successful emit");
            let run = self.run_mut(idx);
            run.apply_decode(pick, verdict, &close, b.history(idx));
            if let Work::Done(finish) = run.next_work() {
                ended.push(self.end(idx, Exit::Finished(finish)));
            }
        }
    }

    /// One window epoch: every `(idx, drafts)` window lane commits a window,
    /// whose tokens are emitted in order until one ends the request; the
    /// lane then drops the rows after it ([`Batch::trim_window`]).
    fn window_epoch(
        &mut self,
        b: &mut impl Batch,
        rows: &[(usize, usize)],
        ended: &mut Vec<Ended>,
    ) {
        let windows = match b.step_windows(rows) {
            Ok(windows) if windows.len() == rows.len() => windows,
            failed => {
                let error = failed.err().unwrap_or_else(|| {
                    format!(
                        "a window epoch of {} lanes returned another count",
                        rows.len()
                    )
                });
                for &(idx, _) in rows {
                    ended.push(self.end(idx, Exit::Failed(error.clone())));
                }
                return;
            }
        };
        for (&(idx, _), committed) in rows.iter().zip(windows) {
            for (i, &token) in committed.iter().enumerate() {
                // A client abort stops the stream before the next token; the
                // cancelled lane rewinds to its turn start whatever it ran.
                if b.aborted(idx) {
                    ended.push(self.end(idx, Exit::Aborted));
                    break;
                }
                let trim = (i + 1 < committed.len()).then_some(i + 1);
                if !self.window_token(b, idx, token, trim, ended) {
                    break;
                }
            }
        }
    }

    /// Emit a window lane's committed `token`; a request it ends or fails
    /// leaves. A request it ends trims its window to `trim` tokens. Whether
    /// the request continues.
    fn window_token(
        &mut self,
        b: &mut impl Batch,
        idx: usize,
        token: u32,
        trim: Option<usize>,
        ended: &mut Vec<Ended>,
    ) -> bool {
        let continues = match b.emit(idx, token) {
            // Template tokens are never forced on a window lane
            // ([`Batch::lane_takes`]).
            Ok((_, close)) if !close.is_empty() => {
                Err("a window lane was forced template tokens".to_string())
            }
            Ok((verdict, _)) => Ok(self.run_mut(idx).apply_window_token(token, verdict)),
            Err(error) => Err(error),
        };
        match continues {
            Ok(true) => true,
            Ok(false) => {
                if let Work::Done(finish) = self.run_mut(idx).next_work() {
                    let exit = match trim.map_or(Ok(()), |kept| b.trim_window(idx, kept)) {
                        Ok(()) => Exit::Finished(finish),
                        Err(error) => Exit::Failed(format!("terminal window trim: {error}")),
                    };
                    ended.push(self.end(idx, exit));
                }
                false
            }
            Err(error) => {
                ended.push(self.end(idx, Exit::Failed(error)));
                false
            }
        }
    }
}

/// The resident request as one request's [`Forwards`] and [`Emit`], so its
/// epochs run the batch of one's [`step`].
struct One<'a, B> {
    b: &'a mut B,
    idx: usize,
    keep: bool,
    /// A speculative prompt that moves into its lane after the tick's first
    /// prompt: its first token streams with the tick's burst.
    hold: bool,
    /// Most rows one prompt epoch runs (while lanes decode).
    cap: usize,
}

impl<B: Batch> Forwards for One<'_, B> {
    fn first_use_marker(&self) -> Option<rdna_compute::FirstUseMarker> {
        self.b.first_use_marker()
    }

    fn prefill(&mut self, rows: Range<usize>) -> Result<(usize, Option<Vec<f32>>), String> {
        let end = rows.end.min(rows.start.saturating_add(self.cap));
        self.b.prefill(self.idx, rows.start..end)
    }

    fn decode(&mut self, token: Option<u32>, top1: bool) -> Result<(u32, Next), String> {
        self.b.decode(self.idx, token, top1, self.keep)
    }

    fn prefill_rerun(&mut self) -> Result<Option<usize>, String> {
        self.b.prefill_rerun(self.idx)
    }

    fn draft_prefill(
        &mut self,
        d: &mut dyn Speculator,
        start: usize,
    ) -> Result<Option<u32>, String> {
        self.b.draft(self.idx)?.draft_prefill(d, start)
    }

    fn finish_prefill(&mut self, d: &mut dyn Speculator) -> Result<(), String> {
        self.b.draft(self.idx)?.finish_prefill(d)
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
        self.b
            .draft(self.idx)?
            .verify(d, position, seed, emitted, max_emit, ar)
    }

    fn advance(
        &mut self,
        d: &mut dyn Speculator,
        tokens: &[u32],
        position: usize,
    ) -> Result<bool, String> {
        self.b.draft(self.idx)?.advance(d, tokens, position)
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
        self.b
            .draft(self.idx)?
            .trim(d, start, seed, kept, ar, replay)
    }
}

impl<B: Batch> Emit for One<'_, B> {
    fn commit_prompt(&mut self) {
        self.b.commit_prompt(self.idx);
    }

    fn emit(&mut self, token: u32) -> Result<(Verdict, Vec<u32>), String> {
        self.b.emit(self.idx, token)
    }

    fn history(&self) -> &[u32] {
        self.b.history(self.idx)
    }

    fn aborted(&self) -> bool {
        self.b.aborted(self.idx)
    }

    fn window_cap(&self) -> Option<usize> {
        self.b.window_cap(self.idx)
    }

    fn holds_first(&self) -> bool {
        self.hold
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hipfire_runtime::sampler::SamplerConfig;
    use std::collections::HashMap;

    const FIRST_USE_MARKER: rdna_compute::FirstUseMarker = rdna_compute::FirstUseMarker {
        kernels: 3,
        recorded_launches: 5,
        graph_blobs: 7,
        replay_state: rdna_compute::replay::ReplayState::Captured,
    };

    #[test]
    fn resident_forwards_first_use_marker() {
        let mut batch = fake(&[vec![1]], 0, 0);
        let one = One {
            b: &mut batch,
            idx: 0,
            keep: false,
            hold: false,
            cap: 0,
        };
        assert_eq!(one.first_use_marker(), Some(FIRST_USE_MARKER));
    }

    const VOCAB: usize = 40;
    const CHUNK: usize = 3;

    /// The fake model: a row's argmax is a hash of the state's whole history,
    /// so a token depends only on its own request's tokens.
    fn pick(state: &[u32]) -> u32 {
        let h = state.iter().fold(17u64, |h, &t| {
            h.wrapping_mul(31).wrapping_add(u64::from(t) + 1)
        });
        (h % VOCAB as u64) as u32
    }

    #[derive(Debug, Clone, PartialEq)]
    enum Call {
        Prefill(usize),
        Decode {
            idx: usize,
            token: Option<u32>,
            keep: bool,
        },
        Park(usize),
        Lanes(Vec<usize>),
        Emit(usize),
        Window(usize),
        Windows(Vec<usize>),
        Trim(usize, usize),
        Joint(Vec<usize>),
        Mixed(usize, Vec<usize>),
    }

    #[derive(Default)]
    struct Fake {
        prompts: HashMap<usize, Vec<u32>>,
        prompt_starts: Vec<(usize, bool)>,
        budget: usize,
        one_token: Vec<usize>,
        lane_peaks: HashMap<usize, usize>,
        eos: u32,
        lanes_fail: bool,
        quarantine: Option<&'static str>,
        capacity: usize,
        rows: usize,
        /// [`Batch::row_budget`].
        row_budget: usize,
        verify_widths: Vec<Vec<usize>>,
        /// Enable `prefill_with_lanes` in `Fake`.
        mixed_enabled: bool,
        /// Enable adaptive `prompt_row_budget` (`active_lanes <= 1 || queued > 0 => MAX`).
        adaptive_k1: bool,
        /// Optional distinct dynamic cap returned by `prompt_row_budget` (to tell it apart from `row_budget`).
        prompt_budget_override: Option<usize>,
        /// Fake model prompt grid step (zero uses the one-row default).
        grid_step: usize,
        /// Each request's model state: the tokens it ran.
        state: HashMap<usize, Vec<u32>>,
        /// The device argmax a keep-mode decode left.
        device: HashMap<usize, u32>,
        history: HashMap<usize, Vec<u32>>,
        emitted: HashMap<usize, Vec<u32>>,
        aborted: HashMap<usize, bool>,
        in_lane: HashMap<usize, bool>,
        /// Requests that sample (temperature 0.8) instead of argmax.
        sampled: Vec<usize>,
        /// Whether a lone queued prompt joins peer lanes via `prefill_joint`.
        joins_peers: bool,
        /// `(a, b)`: the client aborts `b` while `a` prefills (mid-tick).
        abort_during_prefill: Option<(usize, usize)>,
        /// The client aborts this lane during the next resident admission.
        abort_during_begin: Option<usize>,
        /// The client aborts this request inside its final speculative advance.
        abort_during_advance: Option<usize>,
        /// Requests that decode in speculative windows of 3 greedy tokens.
        spec: Vec<usize>,
        /// The lanes run speculative windows (only speculative requests park).
        windows: bool,
        /// A window lane's pending seed.
        seeds: HashMap<usize, u32>,
        /// A window lane's last committed window.
        last_window: HashMap<usize, Vec<u32>>,
        /// Requests whose every emit fails.
        emit_fails: Vec<usize>,
        /// Every [`Batch::trim_window`] fails.
        trim_fails: bool,
        /// The lanes prefill cold AR prompts ([`Batch::joins`]); with
        /// `joint_refused` they refuse every joint prefill.
        joint: bool,
        /// Requests the lanes never take cold.
        no_join: Vec<usize>,
        joint_refused: bool,
        /// Direct-only topology: cold requests cannot use the resident state.
        direct: bool,
        /// Direct lanes that run speculative windows.
        direct_windows: bool,
        /// The client aborts this request while the joint prefill runs.
        abort_during_joint: Option<usize>,
        /// Each resident prompt epoch's `(idx, rows asked)`.
        asks: Vec<(usize, usize)>,
        /// Target request and number of pending results for the slice test.
        slice_pending: Option<(usize, usize)>,
        slice_fits: Option<usize>,
        /// `(idx, rows, peers)` passed to `prefill_slice`.
        slice_calls: Vec<(usize, Range<usize>, bool)>,
        /// `prefill_slice` of this request fails.
        slice_fails: Option<usize>,

        /// [`Batch::joins`] calls.
        joins_asked: usize,
        calls: Vec<Call>,
        host_only: bool,
        abort_at_emit: Option<u32>,
        abort_in_windows: Option<(usize, usize)>,
        decode_fails: Option<u32>,
        uncommitted_eos: Option<u32>,
        counted_stop: Option<u32>,
    }

    /// A speculative request's forwards on the fake model.
    struct FakeDraft<'a> {
        idx: usize,
        prompt: &'a [u32],
        state: &'a mut Vec<u32>,
        calls: &'a mut Vec<Call>,
        abort_during_advance: bool,
        aborted: &'a mut HashMap<usize, bool>,
    }

    impl Forwards for FakeDraft<'_> {
        fn prefill(&mut self, _: Range<usize>) -> Result<(usize, Option<Vec<f32>>), String> {
            unreachable!()
        }
        fn decode(&mut self, _: Option<u32>, _: bool) -> Result<(u32, Next), String> {
            unreachable!()
        }
        fn draft_prefill(
            &mut self,
            _: &mut dyn Speculator,
            _: usize,
        ) -> Result<Option<u32>, String> {
            self.calls.push(Call::Prefill(self.idx));
            *self.state = self.prompt.to_vec();
            Ok(Some(pick(self.state)))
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
            _: bool,
        ) -> Result<SpecStep, String> {
            self.calls.push(Call::Window(self.idx));
            assert_eq!(self.state.len(), position);
            self.state.push(seed);
            let n = max_emit.min(3);
            let mut emit = Vec::new();
            for i in 0..n {
                emit.push(pick(self.state));
                if i + 1 < n {
                    self.state.push(*emit.last().unwrap());
                }
            }
            let last = *emit.last().unwrap();
            Ok(SpecStep::new(emit, last, n - 1, n - 1))
        }
        fn advance(
            &mut self,
            _: &mut dyn Speculator,
            tokens: &[u32],
            position: usize,
        ) -> Result<bool, String> {
            assert_eq!(self.state.len(), position);
            if self.abort_during_advance {
                self.aborted.insert(self.idx, true);
                return Ok(false);
            }
            self.state.extend_from_slice(tokens);
            Ok(true)
        }
        fn trim(
            &mut self,
            _: &mut dyn Speculator,
            start: usize,
            seed: u32,
            kept: &[u32],
            _: bool,
            _: Option<&[u32]>,
        ) -> Result<Trim, String> {
            self.state.truncate(start);
            self.state.push(seed);
            self.state.extend_from_slice(&kept[..kept.len() - 1]);
            Ok(Trim::Repaired)
        }
    }

    /// A logits row over the state's history for a sampled request: several
    /// near values, so the draw depends on the request's own RNG.
    fn row_of(state: &[u32]) -> Vec<f32> {
        let h = u64::from(pick(state)) + 1;
        (0..VOCAB as u64)
            .map(|i| ((h * (i + 3)) % 11) as f32 / 4.0)
            .collect()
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

    fn one_hot(token: u32) -> Vec<f32> {
        let mut row = vec![0.0; VOCAB];
        row[token as usize] = 1.0;
        row
    }

    impl Batch for Fake {
        fn first_use_marker(&self) -> Option<rdna_compute::FirstUseMarker> {
            Some(FIRST_USE_MARKER)
        }

        fn lane_capacity(&mut self) -> usize {
            self.capacity
        }

        fn lane_rows(&mut self) -> usize {
            self.rows
        }
        fn direct_lanes(&mut self) -> bool {
            self.direct
        }

        fn direct_windows(&mut self) -> bool {
            self.direct_windows
        }

        fn note_active_lanes(&mut self, idx: usize, active: usize) {
            let peak = self.lane_peaks.entry(idx).or_default();
            *peak = (*peak).max(active);
        }

        fn row_budget(&mut self) -> usize {
            self.row_budget
        }

        fn begin(&mut self, idx: usize, concurrent: bool) -> Result<RequestRun, String> {
            self.prompt_starts.push((idx, concurrent));
            if let Some(other) = self.abort_during_begin.take() {
                self.aborted.insert(other, true);
            }
            self.state.insert(idx, Vec::new());
            let len = self.prompts[&idx].len();
            let sampler = if self.sampled.contains(&idx) {
                SamplerConfig {
                    temperature: 0.8,
                    ..greedy()
                }
            } else {
                greedy()
            };
            let budget = if self.one_token.contains(&idx) {
                1
            } else {
                self.budget
            };
            let run = RequestRun::new(len, 0, budget, sampler, 7 + idx as u32);
            Ok(if self.spec.contains(&idx) {
                run.with_drafting(Drafting::new(Box::new(super::super::spec::NoDrafter), None))
            } else {
                run
            })
        }

        fn prefill(
            &mut self,
            idx: usize,
            rows: Range<usize>,
        ) -> Result<(usize, Option<Vec<f32>>), String> {
            assert!(
                !self.in_lane.contains_key(&idx),
                "prompts run on the resident state"
            );
            self.calls.push(Call::Prefill(idx));
            self.asks.push((idx, rows.len()));
            if let Some((_, other)) = self.abort_during_prefill.filter(|&(a, _)| a == idx) {
                self.aborted.insert(other, true);
            }
            let end = (rows.start + CHUNK).min(rows.end);
            let state = self.state.get_mut(&idx).unwrap();
            state.extend_from_slice(&self.prompts[&idx][rows.start..end]);
            let row = if self.sampled.contains(&idx) {
                row_of(state)
            } else {
                one_hot(pick(state))
            };
            Ok((end, (end == self.prompts[&idx].len()).then_some(row)))
        }

        fn prefill_slice(
            &mut self,
            idx: usize,
            rows: Range<usize>,
            peers: bool,
        ) -> Result<PromptSlice, String> {
            self.slice_calls.push((idx, rows.clone(), peers));
            if self.slice_fails == Some(idx) {
                self.quarantine = Some("slice sync failed");
                return Err("slice failed".into());
            }
            if let Some(count) = self.slice_fits {
                return Ok(PromptSlice::Fits(count));
            }
            let Some((waiting, left)) = self.slice_pending.as_mut() else {
                return Ok(PromptSlice::Whole);
            };
            if *waiting != idx {
                return Ok(PromptSlice::Whole);
            }
            if *left > 0 {
                *left -= 1;
                return Ok(PromptSlice::Pending);
            }
            self.prefill(idx, rows)
                .map(|(end, logits)| PromptSlice::Complete(end, logits))
        }

        fn prompt_row_budget(&mut self, active_lanes: usize, queued_prompts: usize) -> usize {
            if let Some(ov) = self.prompt_budget_override {
                return ov;
            }
            if self.adaptive_k1 && (active_lanes <= 1 || queued_prompts > 0) {
                usize::MAX
            } else {
                self.row_budget
            }
        }
        fn prompt_grid_step(&mut self) -> usize {
            self.grid_step.max(1)
        }

        fn supports_mixed_prefill_lanes(&mut self) -> bool {
            self.mixed_enabled
        }

        fn prefill_with_lanes(
            &mut self,
            idx: usize,
            rows: Range<usize>,
            lane_rows: &[(usize, u32, bool)],
        ) -> Result<Option<((usize, Option<Vec<f32>>), Vec<Next>)>, String> {
            if !self.mixed_enabled {
                return Ok(None);
            }
            let lane_idxs: Vec<usize> = lane_rows.iter().map(|&(i, ..)| i).collect();
            self.calls.push(Call::Mixed(idx, lane_idxs));
            self.asks.push((idx, rows.len()));
            let end = (rows.start + CHUNK).min(rows.end);
            let p_out = {
                let state = self.state.get_mut(&idx).unwrap();
                state.extend_from_slice(&self.prompts[&idx][rows.start..end]);
                let row = if self.sampled.contains(&idx) {
                    row_of(state)
                } else {
                    one_hot(pick(state))
                };
                (end, (end == self.prompts[&idx].len()).then_some(row))
            };
            let mut picks = Vec::with_capacity(lane_rows.len());
            for &(lidx, token, logits) in lane_rows {
                assert!(self.in_lane.contains_key(&lidx));
                let state = self.state.get_mut(&lidx).unwrap();
                state.push(token);
                picks.push(if logits {
                    Next::Logits(row_of(state))
                } else {
                    Next::Top1(pick(state))
                });
            }
            Ok(Some((p_out, picks)))
        }

        fn prefill_rerun(&mut self, _idx: usize) -> Result<Option<usize>, String> {
            Ok(None)
        }

        fn decode(
            &mut self,
            idx: usize,
            token: Option<u32>,
            top1: bool,
            keep: bool,
        ) -> Result<(u32, Next), String> {
            assert_eq!(top1, !self.sampled.contains(&idx));
            self.calls.push(Call::Decode { idx, token, keep });
            if token.is_some() && self.decode_fails == token {
                return Err(format!("decode of {idx} failed"));
            }
            let ran = match token {
                Some(token) => token,
                None => self.device.remove(&idx).expect("a device token was left"),
            };
            let state = self.state.get_mut(&idx).unwrap();
            state.push(ran);
            if self.host_only {
                assert_eq!(state, &self.history[&idx], "commit before forward");
            }
            if !top1 {
                return Ok((ran, Next::Logits(row_of(state))));
            }
            let next = pick(state);
            if keep && !self.host_only {
                self.device.insert(idx, next);
                Ok((ran, Next::Device))
            } else {
                Ok((ran, Next::Top1(next)))
            }
        }

        fn park(&mut self, idx: usize, _seed: u32, _remaining: usize) -> Result<(), String> {
            assert!(
                !self.device.contains_key(&idx),
                "parks with its token on the host"
            );
            self.calls.push(Call::Park(idx));
            if self.host_only {
                assert_eq!(self.state[&idx], self.history[&idx], "aligned at park");
            }
            self.in_lane.insert(idx, true);
            Ok(())
        }

        fn joins(&mut self, idx: usize) -> Option<usize> {
            self.joins_asked += 1;
            (self.joint && self.spec.contains(&idx) == self.windows && !self.no_join.contains(&idx))
                .then(|| self.prompts[&idx].len())
        }

        fn joins_with_peers(&mut self, idx: usize) -> bool {
            self.joins_peers && self.joins(idx).is_some()
        }

        fn prefill_joint(
            &mut self,
            idxs: &[usize],
        ) -> Result<Option<Vec<(RequestRun, Next)>>, String> {
            if self.joint_refused {
                return Ok(None);
            }
            self.calls.push(Call::Joint(idxs.to_vec()));
            if let Some(idx) = self.abort_during_joint {
                self.aborted.insert(idx, true);
            }
            idxs.iter()
                .map(|&idx| {
                    let mut run = self.begin(idx, true)?;
                    let state = self.state.get_mut(&idx).unwrap();
                    state.extend_from_slice(&self.prompts[&idx]);
                    self.in_lane.insert(idx, true);
                    let first = if self.spec.contains(&idx) {
                        // A window lane's run holds no drafter, as a parked one.
                        run.draft = None;
                        let seed = pick(state);
                        self.seeds.insert(idx, seed);
                        Next::Top1(seed)
                    } else if self.direct {
                        Next::Top1(pick(state))
                    } else if self.sampled.contains(&idx) {
                        Next::Logits(row_of(state))
                    } else {
                        Next::Logits(one_hot(pick(state)))
                    };
                    Ok((run, first))
                })
                .collect::<Result<Vec<_>, String>>()
                .map(Some)
        }

        fn lane_takes(&mut self, idx: usize) -> bool {
            self.spec.contains(&idx) == self.windows
        }

        fn park_window(&mut self, idx: usize, run: &mut RequestRun) -> Result<(), String> {
            self.calls.push(Call::Park(idx));
            let d = run.drafting().ok_or("a window lane needs a drafter")?;
            // The lane's committed tokens end in its seed, streamed or held.
            let streamed = self.emitted.get(&idx).map_or(&[][..], Vec::as_slice);
            assert_eq!(d.emitted.last(), d.owed.last());
            assert!(d.emitted.starts_with(streamed) && d.emitted.len() <= streamed.len() + 1);
            run.take_window_drafting()
                .ok_or("not at a window boundary")?;
            let Work::Decode { token: Some(seed) } = run.next_work() else {
                return Err("a window lane runs its seed next".into());
            };
            self.seeds.insert(idx, seed);
            self.in_lane.insert(idx, true);
            Ok(())
        }

        fn step_lanes(&mut self, rows: &[(usize, u32, bool)]) -> Result<Vec<Next>, String> {
            self.calls
                .push(Call::Lanes(rows.iter().map(|r| r.0).collect()));
            if self.lanes_fail {
                self.quarantine = Some("lane sync failed");
                return Err("lane forward failed".into());
            }
            Ok(rows
                .iter()
                .map(|&(idx, token, logits)| {
                    assert!(self.in_lane.contains_key(&idx));
                    assert_eq!(logits, self.sampled.contains(&idx));
                    let state = self.state.get_mut(&idx).unwrap();
                    state.push(token);
                    if logits {
                        Next::Logits(row_of(state))
                    } else {
                        Next::Top1(pick(state))
                    }
                })
                .collect())
        }

        /// The fake's resident window ([`FakeDraft::verify`]) in a lane.
        fn step_windows(&mut self, rows: &[(usize, usize)]) -> Result<Vec<Vec<u32>>, String> {
            self.calls
                .push(Call::Windows(rows.iter().map(|r| r.0).collect()));
            let mut widths = Vec::new();
            let windows = rows
                .iter()
                .map(|&(idx, drafts)| {
                    assert!(self.in_lane.contains_key(&idx));
                    if let Some((at, n)) = self.abort_in_windows.as_mut() {
                        if *n == usize::MAX {
                            *at = idx;
                            self.aborted.insert(idx, true);
                            *n = self.emitted.get(&idx).map_or(0, Vec::len);
                        }
                    }
                    let state = self.state.get_mut(&idx).unwrap();
                    state.push(self.seeds[&idx]);
                    let requested = drafts + 1;
                    widths.push(requested);
                    let n = requested.min(3);
                    let mut committed = Vec::new();
                    for i in 0..n {
                        committed.push(pick(state));
                        if i + 1 < n {
                            state.push(*committed.last().unwrap());
                        }
                    }
                    self.seeds.insert(idx, *committed.last().unwrap());
                    self.last_window.insert(idx, committed.clone());
                    committed
                })
                .collect();
            self.verify_widths.push(widths);
            Ok(windows)
        }

        /// The lane keeps the seed and the window's first `kept - 1` tokens
        /// ran; the stop token is its unrun pick.
        fn trim_window(&mut self, idx: usize, kept: usize) -> Result<(), String> {
            self.calls.push(Call::Trim(idx, kept));
            if self.trim_fails {
                return Err(format!("trim of {idx} failed"));
            }
            let committed = &self.last_window[&idx];
            assert!((1..committed.len()).contains(&kept));
            let state = self.state.get_mut(&idx).unwrap();
            state.truncate(state.len() + kept - committed.len());
            self.seeds.insert(idx, committed[kept - 1]);
            Ok(())
        }

        fn commit_prompt(&mut self, idx: usize) {
            self.history.insert(idx, self.prompts[&idx].clone());
        }

        fn emit(&mut self, idx: usize, token: u32) -> Result<(Verdict, Vec<u32>), String> {
            self.calls.push(Call::Emit(idx));
            if self.emit_fails.contains(&idx) {
                return Err(format!("emit of {idx} failed"));
            }
            if self.abort_at_emit == Some(token) {
                self.aborted.insert(idx, true);
            }
            self.emitted.entry(idx).or_default().push(token);
            let uncommitted = self.uncommitted_eos == Some(token);
            if !uncommitted {
                self.history.get_mut(&idx).unwrap().push(token);
            }
            let verdict = if token == self.eos || uncommitted {
                Verdict::Eos
            } else if self.counted_stop == Some(token) {
                Verdict::Stop
            } else {
                Verdict::Continue
            };
            Ok((verdict, Vec::new()))
        }

        fn history(&self, idx: usize) -> &[u32] {
            self.history.get(&idx).map_or(&[], Vec::as_slice)
        }

        fn aborted(&self, idx: usize) -> bool {
            self.aborted.get(&idx).copied().unwrap_or(false)
        }

        fn window_cap(&self, _: usize) -> Option<usize> {
            None
        }

        type Draft<'a> = FakeDraft<'a>;

        fn draft(&mut self, idx: usize) -> Result<FakeDraft<'_>, String> {
            // The client aborts the other request while this prompt runs.
            if let Some((_, other)) = self.abort_during_prefill.filter(|&(a, _)| a == idx) {
                self.aborted.insert(other, true);
            }
            Ok(FakeDraft {
                idx,
                prompt: &self.prompts[&idx],
                state: self.state.get_mut(&idx).unwrap(),
                calls: &mut self.calls,
                abort_during_advance: self.abort_during_advance == Some(idx),
                aborted: &mut self.aborted,
            })
        }
    }

    fn fake(prompts: &[Vec<u32>], capacity: usize, rows: usize) -> Fake {
        Fake {
            prompts: prompts.iter().cloned().enumerate().collect(),
            budget: 12,
            eos: 0,
            capacity,
            rows,
            row_budget: 100,
            // Request 1 samples in every scenario.
            sampled: vec![1],
            ..Fake::default()
        }
    }

    fn prompts() -> Vec<Vec<u32>> {
        vec![
            vec![5, 6, 7, 8, 9, 10, 11],
            vec![3, 1, 4, 1, 5],
            vec![2, 7, 1, 8, 2, 8, 1, 8, 2, 8],
            vec![9],
        ]
    }

    /// Tick until every request ended; the ended list in order.
    fn run_all(s: &mut Scheduler, b: &mut Fake) -> Vec<Ended> {
        let mut ended = Vec::new();
        for _ in 0..1000 {
            if !s.busy() {
                return ended;
            }
            for e in s.tick(b) {
                if e.place == Place::Resident {
                    s.release_resident();
                }
                ended.push(e);
            }
        }
        panic!("the scheduler did not drain");
    }

    fn pending_slice_setup(prompts: &[Vec<u32>]) -> (Scheduler, Fake) {
        let mut b = fake(prompts, 2, 1);
        b.eos = u32::MAX;
        b.slice_pending = Some((1, 1));
        let mut s = Scheduler::default();
        s.admit(0);
        s.admit(1);
        assert!(s.tick(&mut b).is_empty());
        (s, b)
    }

    #[test]
    fn sliced_join_uses_operator_rows_but_whole_fallback_keeps_the_dynamic_cap() {
        let prompts = vec![vec![1], vec![2], (10..20).collect()];
        for (sliced, fits) in [(true, None), (false, Some(3)), (false, None)] {
            let mut b = fake(&prompts, 3, 3);
            b.joint = true;
            b.eos = u32::MAX;
            b.row_budget = 8;
            b.prompt_budget_override = Some(2);
            b.slice_pending = sliced.then_some((2, 1));
            b.slice_fits = fits;
            let mut s = Scheduler::default();
            s.admit(0);
            s.admit(1);
            s.tick(&mut b);
            b.calls.clear();
            s.admit(2);
            s.tick(&mut b);

            assert!(b.calls.contains(&Call::Lanes(vec![0, 1])));
            if sliced {
                assert!(b.slice_calls.contains(&(2, 0..8, true)));
                assert!(b.state[&2].is_empty());
            } else if fits.is_some() {
                assert_eq!(b.asks.last(), Some(&(2, 3)));
                assert_eq!(b.state[&2], [10, 11, 12]);
            } else {
                assert_eq!(b.state[&2], [10, 11]);
            }
        }
    }

    #[test]
    fn pending_prompt_slice_yields_then_finishes_after_its_peer_leaves() {
        let prompts = vec![vec![2], vec![3, 4, 5, 6, 7]];
        let mut reference = fake(&prompts, 2, 1);
        reference.eos = u32::MAX;
        let mut alone = Scheduler::default();
        alone.admit(1);
        run_all(&mut alone, &mut reference);
        let expected = reference.emitted[&1].clone();

        let (mut s, mut b) = pending_slice_setup(&prompts);
        assert_eq!(b.state[&1], Vec::<u32>::new());
        assert!(!b.history.contains_key(&1), "Pending does not commit");
        assert!(
            b.calls.iter().any(|call| matches!(call, Call::Lanes(_))),
            "Pending yields to the peer lane epoch"
        );

        b.aborted.insert(0, true);
        let ended = s.tick(&mut b);
        assert!(ended.iter().any(|e| e.idx == 0 && e.exit == Exit::Aborted));
        let slice_calls: Vec<_> = b
            .slice_calls
            .iter()
            .filter(|(idx, _, _)| *idx == 1)
            .take(2)
            .map(|(_, rows, peers)| (rows.clone(), *peers))
            .collect();
        assert_eq!(slice_calls, vec![(0..5, true), (0..5, false)]);

        run_all(&mut s, &mut b);
        assert_eq!(b.emitted[&1], expected);
    }

    #[test]
    fn pending_prompt_slice_can_be_aborted_without_committing() {
        let prompts = vec![vec![2], vec![3, 4, 5, 6, 7]];
        let (mut s, mut b) = pending_slice_setup(&prompts);
        b.aborted.insert(1, true);

        let ended = s.tick(&mut b);
        assert!(ended
            .iter()
            .any(|e| { e.idx == 1 && e.place == Place::Resident && e.exit == Exit::Aborted }));
        assert_eq!(b.state[&1], Vec::<u32>::new());
        assert!(!b.history.contains_key(&1));
        assert_eq!(
            b.slice_calls.iter().filter(|(idx, _, _)| *idx == 1).count(),
            1
        );
    }

    #[test]
    fn slice_rows_obey_the_tick_cap_and_a_complete_tile_is_the_epoch() {
        let prompts = vec![vec![2], vec![3, 4, 5, 6, 7]];
        let mut b = fake(&prompts, 2, 1);
        b.eos = u32::MAX;
        b.prompt_budget_override = Some(2);
        b.slice_pending = Some((1, 0));
        let mut s = Scheduler::default();
        s.admit(0);
        s.admit(1);
        assert!(s.tick(&mut b).is_empty());
        let calls: Vec<_> = b.slice_calls.iter().filter(|c| c.0 == 1).collect();
        assert_eq!(calls.len(), 1);
        assert!(
            calls[0].1.len() <= 2,
            "slice rows obey the cap: {:?}",
            calls[0].1
        );
        assert_eq!(
            b.state[&1].len(),
            calls[0].1.len(),
            "one tile per resident epoch"
        );
    }

    #[test]
    fn a_failed_slice_fails_the_request_without_a_whole_epoch() {
        let prompts = vec![vec![2], vec![3, 4, 5, 6, 7]];
        let mut b = fake(&prompts, 2, 1);
        b.eos = u32::MAX;
        b.slice_fails = Some(1);
        let mut s = Scheduler::default();
        s.admit(0);
        s.admit(1);
        let ended = s.tick(&mut b);
        assert!(ended.iter().any(|e| e.idx == 1
            && e.place == Place::Resident
            && matches!(e.exit, Exit::Failed(_))));
        assert_eq!(b.state[&1], Vec::<u32>::new());
    }

    impl crate::engine::serve::TickBatch for Fake {
        fn check_epoch(&mut self) -> Result<(), String> {
            match self.quarantine {
                Some(reason) => Err(reason.into()),
                None => Ok(()),
            }
        }

        fn settle(&mut self, _: &mut Scheduler, _: Ended) -> Result<(), String> {
            panic!("must not settle after a failed drain")
        }
    }

    #[test]
    fn failed_slice_drain_stops_a_live_peer() {
        let (mut s, mut b) = pending_slice_setup(&[vec![2], vec![3, 4, 5, 6, 7]]);
        b.calls.clear();
        b.slice_fails = Some(1);
        let mut ended = Vec::new();
        assert_eq!(
            crate::engine::serve::checked_tick(&mut s, &mut b, true, &mut ended),
            Err("slice sync failed".into())
        );
        assert!(matches!(
            ended.as_slice(),
            [Ended {
                idx: 1,
                exit: Exit::Failed(_),
                ..
            }]
        ));
        assert_eq!(s.lanes().count(), 1);
        assert!(!b
            .calls
            .iter()
            .any(|c| matches!(c, Call::Emit(_) | Call::Lanes(_) | Call::Park(_))));
        assert!(!b.history.contains_key(&1));
    }

    #[test]
    fn failed_lane_drain_stops_settlement() {
        use crate::engine::serve::checked_tick;

        let mut b = fake(&[vec![2], vec![3]], 2, 2);
        let mut s = Scheduler::default();
        s.admit(0);
        s.admit(1);
        assert!(s.tick(&mut b).is_empty());
        b.lanes_fail = true;
        let mut ended = Vec::new();
        assert!(checked_tick(&mut s, &mut b, true, &mut ended).unwrap());
        assert_eq!(
            checked_tick(&mut s, &mut b, false, &mut ended),
            Err("lane sync failed".into())
        );
        assert_eq!(ended.len(), 2);
        assert!(ended
            .iter()
            .all(|ended| matches!(ended.exit, Exit::Failed(_))));
    }

    /// Each request's tokens served alone.
    fn alone() -> Vec<Vec<u32>> {
        let prompts = prompts();
        (0..prompts.len())
            .map(|idx| {
                let mut b = fake(&prompts, 4, 4);
                let mut s = Scheduler::default();
                s.admit(idx);
                run_all(&mut s, &mut b);
                assert!(
                    !b.calls
                        .iter()
                        .any(|c| matches!(c, Call::Park(_) | Call::Lanes(_))),
                    "a lone request never leaves the resident state"
                );
                b.emitted.remove(&idx).unwrap()
            })
            .collect()
    }

    #[test]
    fn tokens_do_not_depend_on_concurrency_or_the_row_budget() {
        let reference = alone();
        for (capacity, rows) in [(4, 4), (4, 1), (2, 2), (1, 1)] {
            let prompts = prompts();
            let mut b = fake(&prompts, capacity, rows);
            let mut s = Scheduler::default();
            for idx in 0..prompts.len() {
                s.admit(idx);
            }
            let ended = run_all(&mut s, &mut b);
            assert_eq!(ended.len(), prompts.len());
            assert!(ended.iter().all(|e| matches!(e.exit, Exit::Finished(_))));
            for (idx, tokens) in reference.iter().enumerate() {
                assert_eq!(
                    &b.emitted[&idx], tokens,
                    "request {idx} at capacity {capacity}, rows {rows}"
                );
            }
            if capacity > 1 {
                assert!(
                    b.calls.contains(&Call::Park(1)),
                    "the sampled request decodes in a lane too"
                );
            }
            if capacity > 1 && rows > 1 {
                assert!(
                    b.calls
                        .iter()
                        .any(|c| matches!(c, Call::Lanes(rows) if rows.len() > 1)),
                    "lanes decode together"
                );
            }
        }
    }

    /// Every request of a burst on lanes that take cold prompts, driven to
    /// the end: the fake and what ended.
    fn joint_burst(setup: impl FnOnce(&mut Fake)) -> (Fake, Vec<Ended>) {
        let prompts = prompts();
        let mut b = fake(&prompts, 4, 4);
        b.joint = true;
        setup(&mut b);
        let mut s = Scheduler::default();
        for idx in 0..prompts.len() {
            s.admit(idx);
        }
        let ended = run_all(&mut s, &mut b);
        (b, ended)
    }

    fn joints(b: &Fake) -> Vec<Vec<usize>> {
        b.calls
            .iter()
            .filter_map(|c| match c {
                Call::Joint(idxs) => Some(idxs.clone()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn cold_prompts_prefill_together_and_keep_their_tokens() {
        let reference = alone();
        let (b, ended) = joint_burst(|_| {});
        assert!(ended.iter().all(|e| matches!(e.exit, Exit::Finished(_))));
        for (idx, tokens) in reference.iter().enumerate() {
            assert_eq!(&b.emitted[&idx], tokens, "request {idx}");
        }
        assert_eq!(b.calls[0], Call::Joint(vec![0, 1, 2, 3]));
        assert!(
            !b.calls
                .iter()
                .any(|c| matches!(c, Call::Prefill(_) | Call::Park(_))),
            "no prompt runs on the resident state"
        );
        // The burst's first tokens all stream before the first lane epoch.
        let first_lanes = b
            .calls
            .iter()
            .position(|c| matches!(c, Call::Lanes(_)))
            .unwrap();
        let emits: Vec<&Call> = b.calls[1..first_lanes].iter().collect();
        assert_eq!(emits.len(), 4);
        assert!(emits.iter().all(|c| matches!(c, Call::Emit(_))));
    }

    #[test]
    fn cold_speculative_prompts_prefill_together_into_window_lanes() {
        let reference = alone();
        let (b, ended) = joint_burst(|b| {
            b.spec = vec![0, 2, 3];
            b.windows = true;
        });
        assert!(ended.iter().all(|e| matches!(e.exit, Exit::Finished(_))));
        for (idx, tokens) in reference.iter().enumerate() {
            assert_eq!(&b.emitted[&idx], tokens, "request {idx}");
        }
        // The AR request cannot take a window lane: it stays out of the joint.
        assert_eq!(b.calls[0], Call::Joint(vec![0, 2, 3]));
        for idx in [0, 2, 3] {
            assert!(
                !b.calls.contains(&Call::Prefill(idx)) && !b.calls.contains(&Call::Park(idx)),
                "request {idx} runs no prompt on the resident state"
            );
        }
        // Each lane's own pick streams before the first window epoch, which runs every joint
        // lane its first token did not end.
        let first = b
            .calls
            .iter()
            .position(|c| matches!(c, Call::Windows(_)))
            .unwrap();
        let Call::Windows(lanes) = &b.calls[first] else {
            unreachable!()
        };
        assert!(lanes.len() > 1 && lanes.iter().all(|idx| [0, 2, 3].contains(idx)));
        for idx in [0, 2, 3] {
            assert!(b.calls[..first].contains(&Call::Emit(idx)), "request {idx}");
        }
        assert!(ended
            .iter()
            .filter(|e| e.idx != 1)
            .all(|e| e.drafting.is_none() && e.place == Place::Lane));
    }

    #[test]
    fn a_lone_cold_prompt_keeps_the_resident_state() {
        let prompts = prompts();
        let mut b = fake(&prompts, 4, 4);
        b.joint = true;
        let mut s = Scheduler::default();
        s.admit(2);
        run_all(&mut s, &mut b);
        assert!(joints(&b).is_empty());
        assert_eq!(b.joins_asked, 0, "a lone prompt is never asked to join");
        assert!(b.calls.contains(&Call::Prefill(2)));
        assert_eq!(b.emitted[&2], alone()[2]);
    }

    #[test]
    fn direct_ar_prefills_single_and_long_prompts_in_lanes() {
        let prompts = prompts();
        let mut b = fake(&prompts, 3, 3);
        b.joint = true;
        b.direct = true;
        b.row_budget = 1;
        let mut s = Scheduler::default();
        for idx in [0, 2, 3] {
            s.admit(idx);
        }
        let ended = run_all(&mut s, &mut b);
        assert!(ended
            .iter()
            .all(|e| { e.place == Place::Lane && matches!(e.exit, Exit::Finished(_)) }));
        let reference = alone();
        for idx in [0, 2, 3] {
            assert_eq!(b.emitted[&idx], reference[idx], "request {idx}");
        }
        assert_eq!(joints(&b), [vec![0, 2, 3]]);
        assert!(b
            .calls
            .iter()
            .any(|c| matches!(c, Call::Lanes(rows) if rows.len() > 1)));
        assert!(!b
            .calls
            .iter()
            .any(|c| matches!(c, Call::Prefill(_) | Call::Park(_))));

        let mut b = fake(&prompts, 4, 4);
        b.joint = true;
        b.direct = true;
        b.row_budget = 1;
        let mut s = Scheduler::default();
        s.admit(2);
        let ended = run_all(&mut s, &mut b);
        assert_eq!(ended.len(), 1);
        assert!(matches!(ended[0].exit, Exit::Finished(_)));
        assert_eq!(ended[0].place, Place::Lane);
        assert_eq!(b.emitted[&2], reference[2]);
        assert_eq!(
            joints(&b),
            [vec![2]],
            "a lone long prompt still goes direct"
        );
        assert!(!b
            .calls
            .iter()
            .any(|c| matches!(c, Call::Prefill(_) | Call::Park(_))));
    }

    #[test]
    fn direct_admissions_split_into_free_lane_groups() {
        // Twelve cold prompts on four direct slots: the first wave splits at
        // admission (sched.rs:422-471) into groups bounded by the free lanes,
        // and each group prefills jointly behind the joint completion barrier.
        let prompts: Vec<Vec<u32>> = (0..12).map(|i| vec![(i + 1) as u32; 7]).collect();
        let mut b = fake(&prompts, 4, 4);
        b.joint = true;
        b.direct = true;
        b.eos = u32::MAX;
        b.row_budget = 1;
        let mut s = Scheduler::default();
        for idx in 0..12 {
            s.admit(idx);
        }
        let ended = run_all(&mut s, &mut b);
        assert_eq!(ended.len(), 12);
        let groups = joints(&b);
        println!("joint prefill groups: {groups:?}");
        // Every prompt prefills jointly exactly once, in arrival order.
        assert_eq!(groups.concat(), (0..12).collect::<Vec<_>>());
        // No group exceeds the four free lanes; the first wave takes four of
        // the twelve and leaves eight waiting.
        assert!(groups.iter().all(|g| !g.is_empty() && g.len() <= 4));
        assert_eq!(groups[0], [0, 1, 2, 3]);
        assert!(
            groups.len() >= 3,
            "twelve prompts on four slots: {groups:?}"
        );
    }

    #[test]
    fn direct_window_prefill_enters_window_steps() {
        let prompts = prompts();
        let mut b = fake(&prompts, 3, 3);
        b.joint = true;
        b.direct = true;
        b.direct_windows = true;
        b.windows = true;
        b.spec = vec![0, 2, 3];
        let mut s = Scheduler::default();
        for idx in [0, 2, 3] {
            s.admit(idx);
        }
        let ended = run_all(&mut s, &mut b);
        assert!(ended
            .iter()
            .all(|e| { e.place == Place::Lane && matches!(e.exit, Exit::Finished(_)) }));
        let reference = alone();
        for idx in [0, 2, 3] {
            assert_eq!(b.emitted[&idx], reference[idx], "request {idx}");
        }
        assert_eq!(joints(&b), [vec![0, 2, 3]]);
        assert!(b
            .calls
            .iter()
            .any(|c| matches!(c, Call::Windows(rows) if rows.len() > 1)));
        assert!(!b
            .calls
            .iter()
            .any(|c| matches!(c, Call::Prefill(_) | Call::Park(_))));
    }

    #[test]
    fn a_direct_joint_abort_does_not_stream_or_fall_back_to_resident() {
        let prompts = prompts();
        let mut b = fake(&prompts, 2, 2);
        b.joint = true;
        b.direct = true;
        b.abort_during_joint = Some(2);
        let mut s = Scheduler::default();
        s.admit(0);
        s.admit(2);
        let ended = run_all(&mut s, &mut b);
        let aborted = ended.iter().find(|e| e.idx == 2).unwrap();
        assert_eq!(aborted.exit, Exit::Aborted);
        assert_eq!(aborted.place, Place::Lane);
        assert!(!b.emitted.contains_key(&2));
        assert_eq!(b.emitted[&0], alone()[0]);
        assert!(!b
            .calls
            .iter()
            .any(|c| matches!(c, Call::Prefill(_) | Call::Park(_))));
        assert!(matches!(
            ended.iter().find(|e| e.idx == 0).unwrap().exit,
            Exit::Finished(_)
        ));
    }

    #[test]
    fn a_refused_direct_prefill_fails_without_resident_fallback() {
        let prompts = prompts();
        let mut b = fake(&prompts, 4, 4);
        b.joint = true;
        b.direct = true;
        b.joint_refused = true;
        let mut s = Scheduler::default();
        s.admit(2);
        let ended = run_all(&mut s, &mut b);
        assert_eq!(ended.len(), 1);
        assert!(matches!(ended[0].exit, Exit::Failed(_)));
        assert_eq!(ended[0].place, Place::Queued);
        assert!(
            !s.busy(),
            "a refusal must not leave the direct request queued"
        );
        assert!(
            b.calls.is_empty(),
            "refusal did not start or prefill the resident"
        );
    }

    #[test]
    fn a_refused_joint_prefill_waits_for_the_resident_state() {
        let reference = alone();
        let (b, ended) = joint_burst(|b| b.joint_refused = true);
        assert!(ended.iter().all(|e| matches!(e.exit, Exit::Finished(_))));
        assert!(joints(&b).is_empty());
        for (idx, tokens) in reference.iter().enumerate() {
            assert!(b.calls.contains(&Call::Prefill(idx)));
            assert_eq!(&b.emitted[&idx], tokens, "request {idx}");
        }
    }

    #[test]
    fn one_joinable_prompt_among_others_keeps_the_resident_state() {
        let reference = alone();
        let (b, ended) = joint_burst(|b| b.no_join = vec![0, 2, 3]);
        assert!(ended.iter().all(|e| matches!(e.exit, Exit::Finished(_))));
        assert!(joints(&b).is_empty(), "a joint of one: {:?}", joints(&b));
        for (idx, tokens) in reference.iter().enumerate() {
            assert_eq!(&b.emitted[&idx], tokens, "request {idx}");
        }
    }

    #[test]
    fn a_non_joinable_prompt_at_the_front_does_not_block_later_joint_prompts() {
        let reference = alone();
        let (b, ended) = joint_burst(|b| b.no_join = vec![0]);
        assert!(ended.iter().all(|e| matches!(e.exit, Exit::Finished(_))));
        assert_eq!(joints(&b), [vec![1, 2, 3]]);
        assert!(b.calls.contains(&Call::Prefill(0)));
        for (idx, tokens) in reference.iter().enumerate() {
            assert_eq!(&b.emitted[&idx], tokens, "request {idx}");
        }
    }

    #[test]
    fn the_row_budget_and_the_free_lanes_bound_a_joint_prefill() {
        let reference = alone();
        // 7 + 5 rows fit 12, the next 10 do not: that prompt takes the
        // resident state in the same tick, past the budget, so the joint
        // prompts' first tokens stream before it runs.
        let (b, _) = joint_burst(|b| b.row_budget = 12);
        assert_eq!(joints(&b)[0], [0, 1]);
        assert_eq!(
            b.calls[1..4],
            [Call::Emit(0), Call::Emit(1), Call::Prefill(2)]
        );
        for (idx, tokens) in reference.iter().enumerate() {
            assert_eq!(&b.emitted[&idx], tokens, "request {idx}");
        }
        let (b, _) = joint_burst(|b| b.capacity = 2);
        assert_eq!(joints(&b)[0], [0, 1]);
        for (idx, tokens) in reference.iter().enumerate() {
            assert_eq!(&b.emitted[&idx], tokens, "request {idx}");
        }
    }

    #[test]
    fn joint_prompts_join_in_arrival_order_up_to_the_first_that_does_not_fit() {
        let reference = alone();
        // 7 rows, then 10 past the 12-row budget: no smaller later prompt
        // overtakes it, so 0 runs alone on the resident state.
        let prompts = prompts();
        let mut b = fake(&prompts, 4, 4);
        (b.joint, b.row_budget) = (true, 12);
        let mut s = Scheduler::default();
        for idx in [0, 2, 1, 3] {
            s.admit(idx);
        }
        run_all(&mut s, &mut b);
        assert_eq!(b.calls[0], Call::Prefill(0));
        assert!(!joints(&b).contains(&vec![0, 1]), "{:?}", joints(&b));
        for (idx, tokens) in reference.iter().enumerate() {
            assert_eq!(&b.emitted[&idx], tokens, "request {idx}");
        }
    }

    #[test]
    fn a_later_joint_in_the_tick_counts_the_rows_the_tick_ran() {
        let reference = alone();
        let prompts = prompts();
        let mut b = fake(&prompts, 4, 4);
        (b.joint, b.row_budget) = (true, 13);
        let mut s = Scheduler::default();
        s.admit(0);
        s.admit(1);
        s.prompts(&mut b);
        assert_eq!(joints(&b), [vec![0, 1]]);
        assert!(s.takes_arrivals());
        // Arrivals in the same tick: 12 of 13 rows are spent, so 10 + 1 rows
        // do not join.
        s.admit(2);
        s.admit(3);
        s.prompts(&mut b);
        assert_eq!(joints(&b), [vec![0, 1]]);
        s.lanes_step(&mut b);
        run_all(&mut s, &mut b);
        for (idx, tokens) in reference.iter().enumerate() {
            assert_eq!(&b.emitted[&idx], tokens, "request {idx}");
        }
    }

    #[test]
    fn an_abort_during_a_joint_prefill_ends_only_its_request() {
        let reference = alone();
        let (b, ended) = joint_burst(|b| b.abort_during_joint = Some(2));
        let aborted = ended.iter().find(|e| e.idx == 2).unwrap();
        assert_eq!(aborted.exit, Exit::Aborted);
        assert_eq!(aborted.place, Place::Lane, "its lane is freed");
        assert_eq!(aborted.generated, 0);
        assert!(!b.emitted.contains_key(&2), "its first token never streams");
        for idx in [0, 1, 3] {
            assert_eq!(b.emitted[&idx], reference[idx], "request {idx}");
        }
    }

    #[test]
    fn a_prompt_beside_decoding_lanes_asks_at_most_the_row_budget() {
        let reference = alone();
        let prompts = prompts();
        let mut b = fake(&prompts, 4, 4);
        b.row_budget = 2;
        let mut s = Scheduler::default();
        // Request 2 decodes its whole budget (no EOS), so a lane decodes
        // while every later prompt runs.
        for idx in [2, 3, 1, 0] {
            s.admit(idx);
        }
        run_all(&mut s, &mut b);
        for (idx, tokens) in reference.iter().enumerate() {
            assert_eq!(&b.emitted[&idx], tokens, "request {idx}");
        }
        // The first prompt runs before any lane decodes; once one does, no
        // prompt epoch asks for more than the budget.
        assert_eq!(b.asks[0], (2, prompts[2].len()));
        let first_lane = b.asks.iter().position(|&(idx, _)| idx != 2).unwrap();
        assert!(b.asks[first_lane..].iter().all(|&(_, rows)| rows <= 2));
        assert!(b.asks.iter().any(|&(idx, rows)| idx == 1 && rows == 2));
    }

    #[test]
    fn abort_inside_final_speculative_advance_releases_the_resident_slot() {
        let prompts = prompts();
        let mut b = fake(&prompts, 1, 1);
        b.budget = 1;
        b.eos = u32::MAX;
        b.sampled.clear();
        b.spec = vec![0];
        b.abort_during_advance = Some(0);
        let mut s = Scheduler::default();
        s.admit(0);
        s.admit(1);

        assert!(s.tick(&mut b).is_empty(), "prefill leaves a token to flush");
        let ended = s.tick(&mut b);
        assert_eq!(ended.len(), 1);
        assert_eq!(ended[0].idx, 0);
        assert_eq!(
            ended[0].exit,
            Exit::Aborted,
            "do not stage a normal terminal"
        );
        assert_eq!(ended[0].generated, 1, "the seed went out before the abort");
        assert_eq!(ended[0].fed, 0, "an interrupted advance attests no rows");
        assert_eq!(b.state[&0], prompts[0], "the seed did not run");
        assert!(
            !s.takes_arrivals(),
            "settlement still owns the resident slot"
        );
        s.release_resident();
        assert!(s.takes_arrivals());
        let peer = run_all(&mut s, &mut b);
        assert_eq!(peer.len(), 1);
        assert_eq!(peer[0].idx, 1);
        assert_eq!(peer[0].exit, Exit::Finished(super::super::Finish::Length));
        assert_eq!(b.emitted[&1], [pick(&prompts[1])]);
    }

    #[test]
    fn a_speculative_request_verifies_on_the_resident_state_beside_the_lanes() {
        let reference = alone();
        let prompts = prompts();
        let mut b = fake(&prompts, 4, 4);
        b.spec = vec![2];
        let mut s = Scheduler::default();
        for idx in 0..prompts.len() {
            s.admit(idx);
        }
        let ended = run_all(&mut s, &mut b);
        for (idx, tokens) in reference.iter().enumerate() {
            assert_eq!(&b.emitted[&idx], tokens, "request {idx}");
        }
        assert!(
            !b.calls.contains(&Call::Park(2)),
            "a speculative request keeps the resident state"
        );
        // A window and a lane epoch share a tick.
        let windows: Vec<usize> = (0..b.calls.len())
            .filter(|&i| b.calls[i] == Call::Window(2))
            .collect();
        assert!(windows.len() > 1);
        assert!(
            b.calls[windows[0]..windows[1]]
                .iter()
                .any(|c| matches!(c, Call::Lanes(_))),
            "AR lanes decode between windows"
        );
        let spec = ended.iter().find(|e| e.idx == 2).unwrap();
        assert!(
            spec.drafting.is_some(),
            "the drafter comes back with its request"
        );
        assert!(ended
            .iter()
            .filter(|e| e.idx != 2)
            .all(|e| e.drafting.is_none()));
    }

    #[test]
    fn window_seeds_and_drafts_share_the_row_budget() {
        for (budget, widths, final_widths) in [
            (2, [1, 1], None),
            (3, [2, 1], None),
            (4, [2, 2], None),
            (6, [3, 3], Some([2, 2])),
            (8, [4, 4], None),
        ] {
            let mut b = fake(&[vec![1, 2], vec![3, 4]], 2, 2);
            b.row_budget = budget;
            b.sampled.clear();
            b.spec = vec![0, 1];
            b.windows = true;
            let mut s = Scheduler::default();
            s.admit(0);
            s.admit(1);
            run_all(&mut s, &mut b);
            assert!(b.verify_widths.iter().any(|w| w == &widths));
            assert!(b
                .verify_widths
                .iter()
                .all(|w| w.iter().sum::<usize>() <= budget));
            if let Some(final_widths) = final_widths {
                assert_eq!(b.verify_widths.last().unwrap().as_slice(), &final_widths);
            }
        }
    }

    /// Four window lanes under a two-row budget: two lanes per epoch (the
    /// backend caps `lane_rows` at the budget), each verifying its seed only.
    #[test]
    fn four_window_lanes_keep_a_two_row_budget() {
        let mut b = fake(&[vec![1, 2], vec![3, 4], vec![5, 6], vec![7, 8]], 4, 2);
        b.row_budget = 2;
        b.sampled.clear();
        b.spec = vec![0, 1, 2, 3];
        b.windows = true;
        let mut s = Scheduler::default();
        for idx in 0..4 {
            s.admit(idx);
        }
        run_all(&mut s, &mut b);
        assert!(!b.verify_widths.is_empty());
        assert!(b.verify_widths.iter().all(|w| w.iter().sum::<usize>() <= 2));
    }

    #[test]
    fn speculative_requests_run_their_windows_together_in_window_lanes() {
        let reference = alone();
        for (capacity, rows) in [(4, 4), (4, 2), (2, 2), (1, 1)] {
            let prompts = prompts();
            let mut b = fake(&prompts, capacity, rows);
            b.spec = vec![0, 2, 3];
            b.windows = true;
            let mut s = Scheduler::default();
            for idx in 0..prompts.len() {
                s.admit(idx);
            }
            let ended = run_all(&mut s, &mut b);
            assert!(ended.iter().all(|e| matches!(e.exit, Exit::Finished(_))));
            for (idx, tokens) in reference.iter().enumerate() {
                assert_eq!(
                    &b.emitted[&idx], tokens,
                    "request {idx} at capacity {capacity}, rows {rows}"
                );
            }
            assert!(
                !b.calls.contains(&Call::Park(1)),
                "an AR request does not park in window lanes"
            );
            if capacity > 1 && rows > 1 {
                assert!(
                    b.calls
                        .iter()
                        .any(|c| matches!(c, Call::Windows(lanes) if lanes.len() > 1)),
                    "window lanes verify together"
                );
            }
            // A parked request's drafter went back to the load at its park.
            for e in &ended {
                assert_eq!(
                    e.drafting.is_some(),
                    e.place == Place::Resident && e.idx != 1
                );
            }
        }
    }

    /// A stop inside a lane window trims the lane to the rows before the
    /// stop token: the finished lane holds its history but the last token
    /// (its unrun pick), as when a window ends on the stop.
    #[test]
    fn a_stop_inside_a_lane_window_trims_the_lane() {
        let prompts = prompts();
        let mut trims = 0;
        for eos in alone().concat() {
            for trim_fails in [false, true] {
                let mut b = fake(&prompts, 4, 4);
                b.spec = vec![0, 2, 3];
                b.windows = true;
                b.eos = eos;
                b.trim_fails = trim_fails;
                let mut s = Scheduler::default();
                for idx in 0..prompts.len() {
                    s.admit(idx);
                }
                let ended = run_all(&mut s, &mut b);
                let trimmed: Vec<usize> = b
                    .calls
                    .iter()
                    .filter_map(|c| match c {
                        Call::Trim(idx, _) => Some(*idx),
                        _ => None,
                    })
                    .collect();
                trims += trimmed.len();
                for e in ended.iter().filter(|e| e.place == Place::Lane) {
                    // A failed trim fails the request: its lane is no record.
                    if trim_fails && trimmed.contains(&e.idx) {
                        assert!(
                            matches!(&e.exit, Exit::Failed(error) if error.contains("trim")),
                            "request {} with eos {eos}: {:?}",
                            e.idx,
                            e.exit
                        );
                        continue;
                    }
                    assert!(matches!(e.exit, Exit::Finished(_)));
                    let history = &b.history[&e.idx];
                    assert_eq!(
                        b.state[&e.idx],
                        history[..history.len() - 1],
                        "request {} with eos {eos}",
                        e.idx
                    );
                }
            }
        }
        assert!(trims > 0, "no stop fell inside a lane window");
    }

    /// A client abort inside a window, resident or in a lane, stops the
    /// stream at the token it followed. A resident request's target then
    /// holds exactly its `fed` rows of the history, which `keep_fed` keeps.
    #[test]
    fn an_abort_inside_a_window_streams_no_later_token() {
        let prompts = prompts();
        let reference = alone();
        let (mut aborted, mut kept) = (0, 0);
        for windows in [false, true] {
            for &token in [&reference[0], &reference[2], &reference[3]]
                .into_iter()
                .flatten()
            {
                let mut b = fake(&prompts, 4, 4);
                b.spec = vec![0, 2, 3];
                b.windows = windows;
                b.abort_at_emit = Some(token);
                let mut s = Scheduler::default();
                for idx in 0..prompts.len() {
                    s.admit(idx);
                }
                let ended = run_all(&mut s, &mut b);
                for e in ended.iter().filter(|e| e.exit == Exit::Aborted) {
                    aborted += 1;
                    let at = format!("request {} aborted at {token}, windows {windows}", e.idx);
                    assert_eq!(b.emitted[&e.idx].last(), Some(&token), "{at}");
                    if e.place == Place::Resident && e.drafting.is_some() && e.fed > 0 {
                        kept += 1;
                        assert_eq!(b.state[&e.idx], b.history[&e.idx][..e.fed], "{at}");
                    }
                }
            }
        }
        assert!(
            aborted > 0 && kept > 0,
            "no abort landed, or none kept a prefix"
        );
    }

    #[test]
    fn an_abort_during_a_lane_window_emits_none_of_it() {
        let prompts = prompts();
        let mut b = fake(&prompts, 4, 4);
        b.spec = vec![0, 2, 3];
        b.windows = true;
        b.abort_in_windows = Some((usize::MAX, usize::MAX));
        let mut s = Scheduler::default();
        for idx in 0..prompts.len() {
            s.admit(idx);
        }
        let ended = run_all(&mut s, &mut b);
        let (idx, n) = b.abort_in_windows.unwrap();
        assert_ne!(n, usize::MAX, "no lane window ran");
        assert!(ended
            .iter()
            .any(|e| e.idx == idx && e.exit == Exit::Aborted));
        assert_eq!(
            b.emitted[&idx].len(),
            n,
            "a token of the aborted window went out"
        );
    }

    #[test]
    fn prompt_concurrency_counts_queued_and_decoding_peers_only_at_start() {
        for late in [false, true] {
            let mut b = fake(&prompts(), 4, 4);
            b.eos = u32::MAX;
            let mut s = Scheduler::default();
            s.admit(0);
            if late {
                // Request 0 has more than one prompt chunk. A peer cannot restart it.
                s.tick(&mut b);
                assert_eq!(b.prompt_starts, [(0, false)]);
            }
            s.admit(1);
            run_all(&mut s, &mut b);
            // Request 1 starts beside lane 0 with no queued peers.
            s.admit(2);
            run_all(&mut s, &mut b);
            assert_eq!(b.prompt_starts, [(0, !late), (1, true), (2, false)]);
        }
    }

    #[test]
    fn a_prompt_epoch_and_other_requests_decode_rows_share_a_tick() {
        let prompts = prompts();
        let mut b = fake(&prompts, 4, 4);
        b.eos = u32::MAX;
        let mut s = Scheduler::default();
        s.admit(0);
        // Alone: prompt epochs, then device-token decode on the resident state.
        for _ in 0..4 {
            s.tick(&mut b);
        }
        let last_forward = b.calls.iter().rev().find(|c| !matches!(c, Call::Emit(_)));
        assert!(matches!(
            last_forward,
            Some(Call::Decode {
                idx: 0,
                token: Some(_),
                keep: true
            })
        ));
        s.admit(2);
        b.calls.clear();
        s.tick(&mut b);
        // A peer queued: one drained decode brings the token to the host, the
        // request moves into a lane, the peer's first prompt epoch takes the
        // resident state, then the lane's token streams and its row runs,
        // all in this tick.
        assert_eq!(
            b.calls,
            vec![
                Call::Decode {
                    idx: 0,
                    token: None,
                    keep: false
                },
                Call::Emit(0),
                Call::Park(0),
                Call::Prefill(2),
                Call::Emit(0),
                Call::Lanes(vec![0])
            ]
        );
        b.calls.clear();
        s.tick(&mut b);
        assert_eq!(
            b.calls,
            vec![Call::Emit(0), Call::Prefill(2), Call::Lanes(vec![0])]
        );
    }

    #[test]
    fn ready_ar_lanes_stream_before_prefill_only_when_the_epoch_fits() {
        for (rows, fail, abort) in [
            (1, false, false),
            (3, false, false),
            (3, true, false),
            (3, false, true),
        ] {
            let mut b = fake(&[vec![1], vec![2], vec![3; 3 * CHUNK]], 3, 3);
            b.eos = u32::MAX;
            let mut s = Scheduler::default();
            s.admit(0);
            s.admit(1);
            assert!(s.tick(&mut b).is_empty());
            assert_eq!(b.emitted[&0].len(), 1);
            assert_eq!(b.emitted[&1].len(), 1);

            s.admit(2);
            b.calls.clear();
            b.rows = rows;
            if fail {
                b.emit_fails.push(0);
            }
            b.abort_during_begin = abort.then_some(0);
            let ended = s.tick(&mut b);
            let expected = match (rows, fail, abort) {
                (1, _, _) => vec![Call::Prefill(2), Call::Emit(0), Call::Lanes(vec![0])],
                (_, true, _) => vec![
                    Call::Emit(0),
                    Call::Emit(1),
                    Call::Prefill(2),
                    Call::Lanes(vec![1]),
                ],
                (_, _, true) => vec![Call::Emit(1), Call::Prefill(2), Call::Lanes(vec![1])],
                _ => vec![
                    Call::Emit(0),
                    Call::Emit(1),
                    Call::Prefill(2),
                    Call::Lanes(vec![0, 1]),
                ],
            };
            assert_eq!(b.calls, expected);
            if fail || abort {
                assert_eq!(ended.len(), 1);
                assert_eq!(ended[0].idx, 0);
                assert_eq!(ended[0].generated, 1);
                if fail {
                    assert!(matches!(ended[0].exit, Exit::Failed(_)));
                } else {
                    assert_eq!(ended[0].exit, Exit::Aborted);
                }
            } else {
                assert!(ended.is_empty());
            }
        }
    }

    #[test]
    fn ready_ar_lanes_wait_for_prefill_if_joining_prompts_can_fill_the_epoch() {
        for rows in [3, 4] {
            let mut b = fake(&[vec![1], vec![2], vec![3], vec![4]], 4, rows);
            b.eos = u32::MAX;
            let mut s = Scheduler::default();
            s.admit(2);
            s.admit(3);
            assert!(s.tick(&mut b).is_empty());

            s.admit(0);
            s.admit(1);
            b.calls.clear();
            assert!(s.tick(&mut b).is_empty());
            if rows == 3 {
                assert_eq!(b.calls.first(), Some(&Call::Prefill(0)));
                assert_eq!(b.calls.last(), Some(&Call::Lanes(vec![0, 1, 2])));
                assert_eq!(b.emitted[&3].len(), 1);
            } else {
                assert_eq!(
                    &b.calls[..3],
                    &[Call::Emit(2), Call::Emit(3), Call::Prefill(0)]
                );
                assert_eq!(b.calls.last(), Some(&Call::Lanes(vec![0, 1, 2, 3])));
            }
        }
    }

    #[test]
    fn abort_during_prefill_counts_an_early_send_without_running_its_row() {
        let mut b = fake(&[vec![1], vec![2], vec![3; 3 * CHUNK]], 3, 3);
        b.eos = u32::MAX;
        let mut s = Scheduler::default();
        s.admit(0);
        s.admit(1);
        assert!(s.tick(&mut b).is_empty());

        s.admit(2);
        b.calls.clear();
        b.abort_during_prefill = Some((2, 0));
        let ended = s.tick(&mut b);
        assert_eq!(
            b.calls,
            vec![
                Call::Emit(0),
                Call::Emit(1),
                Call::Prefill(2),
                Call::Lanes(vec![1])
            ]
        );
        assert_eq!(ended.len(), 1);
        assert_eq!(
            (ended[0].idx, &ended[0].exit, ended[0].generated),
            (0, &Exit::Aborted, 2)
        );
    }

    #[test]
    fn an_early_omitted_eos_does_not_make_its_lane_available_to_the_prompt_burst() {
        let mut b = fake(&[vec![1], vec![2; CHUNK + 1], vec![3]], 2, 2);
        b.eos = u32::MAX;
        let mut s = Scheduler::default();
        s.admit(0);
        s.admit(1);
        assert!(s.tick(&mut b).is_empty());
        b.uncommitted_eos = Some(pick(&b.state[&0]));

        s.admit(2);
        b.calls.clear();
        let ended = s.tick(&mut b);
        assert_eq!(b.calls.first(), Some(&Call::Emit(0)));
        assert!(!b.calls.contains(&Call::Prefill(2)));
        assert!(b.calls.contains(&Call::Lanes(vec![1])));
        assert_eq!(ended[0].idx, 0);
        assert_eq!(ended[0].exit, Exit::Finished(super::super::Finish::Stop));
        assert_eq!(ended[0].generated, 1);
        assert_eq!(b.state[&0], b.history[&0]);

        b.calls.clear();
        s.tick(&mut b);
        assert!(b.calls.contains(&Call::Prefill(2)));
    }

    #[test]
    fn fresh_and_parked_lanes_stream_once_before_each_forward() {
        let reference = alone();
        let mut b = fake(&prompts(), 2, 2);
        let mut s = Scheduler::default();
        s.admit(2);
        for _ in 0..5 {
            s.tick(&mut b);
        }
        s.admit(3);
        run_all(&mut s, &mut b);
        for idx in [2, 3] {
            let events: String = b
                .calls
                .iter()
                .filter_map(|call| match call {
                    Call::Park(i) if *i == idx => Some('P'),
                    Call::Emit(i) if *i == idx => Some('E'),
                    Call::Lanes(rows) if rows.contains(&idx) => Some('L'),
                    _ => None,
                })
                .collect();
            assert!(events.contains("PELEL"), "{idx}: {events}");
            assert_eq!(b.emitted[&idx], reference[idx]);
            assert_eq!(b.state[&idx], b.history[&idx]);
        }
    }

    #[test]
    fn a_burst_of_short_prompts_streams_first_tokens_before_its_lane_epoch() {
        let prompts = vec![vec![1, 2], vec![3, 4, 5], vec![6], vec![7, 8, 9, 10]];
        let mut b = fake(&prompts, 4, 4);
        b.eos = u32::MAX;
        let mut s = Scheduler::default();
        for idx in 0..4 {
            s.admit(idx);
        }
        s.tick(&mut b);
        // Prompts of one epoch each: each prefills and moves into a lane;
        // then every first token streams together and one lane epoch runs
        // them. The fourth prompt takes two epochs.
        assert_eq!(
            b.calls,
            vec![
                Call::Prefill(0),
                Call::Park(0),
                Call::Prefill(1),
                Call::Park(1),
                Call::Prefill(2),
                Call::Park(2),
                Call::Prefill(3),
                Call::Emit(0),
                Call::Emit(1),
                Call::Emit(2),
                Call::Lanes(vec![0, 1, 2])
            ]
        );
    }

    #[test]
    fn a_burst_of_speculative_prompts_streams_first_tokens_before_its_window_epoch() {
        let prompts = vec![vec![1, 2], vec![3, 4, 5], vec![6]];
        let mut b = fake(&prompts, 4, 4);
        b.eos = u32::MAX;
        b.sampled = Vec::new();
        b.spec = vec![0, 1, 2];
        b.windows = true;
        let mut s = Scheduler::default();
        for idx in 0..3 {
            s.admit(idx);
        }
        s.tick(&mut b);
        // The tick's first prompt streams its first token at once; the
        // later ones move into their window lanes holding theirs, which
        // stream together right before one window epoch runs them all.
        assert_eq!(
            b.calls,
            vec![
                Call::Prefill(0),
                Call::Emit(0),
                Call::Park(0),
                Call::Prefill(1),
                Call::Park(1),
                Call::Prefill(2),
                Call::Park(2),
                Call::Emit(1),
                Call::Emit(2),
                Call::Windows(vec![0, 1, 2]),
                Call::Emit(0),
                Call::Emit(0),
                Call::Emit(0),
                Call::Emit(1),
                Call::Emit(1),
                Call::Emit(1),
                Call::Emit(2),
                Call::Emit(2),
                Call::Emit(2),
            ]
        );
    }

    #[test]
    fn ready_seed_pair_streams_before_the_next_prompt_not_the_next_window() {
        let prompts = vec![vec![1, 2], vec![3, 4, 5], vec![6], vec![7, 8]];
        let mut b = fake(&prompts, 4, 4);
        b.eos = u32::MAX;
        b.sampled.clear();
        b.spec = vec![0, 1, 2, 3];
        b.windows = true;
        let mut s = Scheduler::new(true);
        for idx in 0..4 {
            s.admit(idx);
        }
        assert!(s.tick(&mut b).is_empty());
        let fourth_prefill = b.calls.iter().position(|c| *c == Call::Prefill(3)).unwrap();
        assert_eq!(
            &b.calls[fourth_prefill - 2..fourth_prefill],
            &[Call::Emit(1), Call::Emit(2)]
        );
        assert_eq!(
            &b.calls[fourth_prefill + 1..fourth_prefill + 4],
            &[
                Call::Park(3),
                Call::Emit(3),
                Call::Windows(vec![0, 1, 2, 3])
            ]
        );
    }

    #[test]
    fn seed_only_requests_count_peers_without_entering_the_first_window() {
        let prompts = vec![vec![1, 2], vec![3, 4, 5], vec![6], vec![7, 8]];
        let mut b = fake(&prompts, 4, 4);
        b.eos = u32::MAX;
        b.sampled.clear();
        b.spec = vec![0, 1, 2, 3];
        b.windows = true;
        b.one_token = vec![1, 2];
        let mut s = Scheduler::new(true);
        for idx in 0..4 {
            s.admit(idx);
        }
        let ended = s.tick(&mut b);
        assert_eq!(ended.len(), 2);
        for (request, idx) in ended.iter().zip([1, 2]) {
            assert_eq!(request.idx, idx);
            assert_eq!(request.exit, Exit::Finished(super::super::Finish::Length));
            assert_eq!(request.generated, 1);
            assert_eq!(b.lane_peaks.get(&idx), Some(&3));
        }
        assert_eq!(b.lane_peaks[&0], 3);
        assert_eq!(b.lane_peaks[&3], 2);
        assert!(b.calls.contains(&Call::Windows(vec![0, 3])));
    }

    #[test]
    fn held_first_tokens_stream_before_a_prompt_past_the_row_budget() {
        let prompts = vec![vec![1, 2], vec![3; 150], vec![6]];
        let mut b = fake(&prompts, 4, 4);
        b.eos = u32::MAX;
        b.sampled = Vec::new();
        b.spec = vec![0, 1, 2];
        b.windows = true;
        let mut s = Scheduler::default();
        for idx in 0..3 {
            s.admit(idx);
        }
        s.tick(&mut b);
        // The long prompt takes the tick past its 100-row budget: the first
        // token it held goes out before the next prompt.
        assert_eq!(
            b.calls[..10],
            [
                Call::Prefill(0),
                Call::Emit(0),
                Call::Park(0),
                Call::Prefill(1),
                Call::Park(1),
                Call::Emit(1),
                Call::Prefill(2),
                Call::Park(2),
                Call::Emit(2),
                Call::Windows(vec![0, 1, 2]),
            ]
        );
    }

    #[test]
    fn the_first_prompt_of_every_tick_streams_its_first_token_at_once() {
        let prompts = vec![vec![1, 2], vec![3, 4, 5], vec![6, 7], vec![8, 9]];
        let mut b = fake(&prompts, 4, 4);
        b.eos = u32::MAX;
        b.sampled = Vec::new();
        b.spec = vec![0, 1, 2, 3];
        b.windows = true;
        let mut s = Scheduler::default();
        s.admit(0);
        s.admit(1);
        s.tick(&mut b);
        b.calls.clear();
        // The next tick counts its prompt rows from zero again.
        s.admit(2);
        s.admit(3);
        s.tick(&mut b);
        assert_eq!(
            b.calls[..7],
            [
                Call::Prefill(2),
                Call::Emit(2),
                Call::Park(2),
                Call::Prefill(3),
                Call::Park(3),
                Call::Emit(3),
                Call::Windows(vec![0, 1, 2, 3]),
            ]
        );
    }

    #[test]
    fn requests_admitted_while_the_resident_state_is_free_join_the_ticks_burst() {
        let prompts = vec![vec![1, 2], vec![3, 4, 5], vec![6], vec![7, 8]];
        let mut b = fake(&prompts, 4, 4);
        b.eos = u32::MAX;
        b.sampled = Vec::new();
        b.spec = vec![0, 1, 2, 3];
        b.windows = true;
        let mut s = Scheduler::default();
        assert!(!s.waits_for_refill(), "no peer is decoding");
        s.admit(0);
        s.admit(1);
        s.prompts(&mut b);
        // Both moved into their lanes: the resident state is free, so the
        // next arrivals prefill in this tick and stream with them.
        assert!(s.takes_arrivals());
        assert!(s.waits_for_refill(), "the resident state is free");
        s.admit(2);
        s.admit(3);
        assert!(!s.waits_for_refill(), "the newly queued prompts can run");
        s.prompts(&mut b);
        s.lanes_step(&mut b);
        assert_eq!(
            b.calls[..13],
            [
                Call::Prefill(0),
                Call::Emit(0),
                Call::Park(0),
                Call::Prefill(1),
                Call::Park(1),
                Call::Prefill(2),
                Call::Park(2),
                Call::Prefill(3),
                Call::Park(3),
                Call::Emit(1),
                Call::Emit(2),
                Call::Emit(3),
                Call::Windows(vec![0, 1, 2, 3]),
            ]
        );
        // A lone request keeps the resident state: an arrival waits for the
        // next tick.
        let mut b = fake(&prompts, 4, 4);
        b.eos = u32::MAX;
        let mut s = Scheduler::default();
        s.admit(0);
        s.prompts(&mut b);
        assert!(!s.takes_arrivals());
        assert!(!s.waits_for_refill(), "the resident state is occupied");
    }

    #[test]
    fn a_held_first_token_that_ends_its_request_never_runs_in_its_window_lane() {
        let prompts = vec![vec![9], vec![1, 2], vec![3, 4, 5], vec![6], vec![7, 8]];
        let setup = |b: &mut Fake| {
            b.eos = pick(&[1, 2]);
            b.sampled = Vec::new();
            b.spec = vec![0, 1, 2, 3, 4];
            b.windows = true;
            b.capacity = 5;
        };
        let mut b = fake(&prompts, 4, 4);
        setup(&mut b);
        // Behind the tick's first prompt: 1's first token is EOS, 2 is
        // aborted after its park, 3's emit fails.
        b.abort_during_prefill = Some((3, 2));
        b.emit_fails = vec![3];
        let mut s = Scheduler::default();
        for idx in 0..5 {
            s.admit(idx);
        }
        let ended = run_all(&mut s, &mut b);
        let ended_of = |idx| ended.iter().find(|e| e.idx == idx).unwrap();
        assert_eq!(ended_of(1).exit, Exit::Finished(super::super::Finish::Stop));
        assert_eq!(ended_of(2).exit, Exit::Aborted);
        assert!(matches!(ended_of(3).exit, Exit::Failed(_)));
        assert!(matches!(ended_of(4).exit, Exit::Finished(_)));
        assert!((1..5)
            .all(|idx| ended_of(idx).place == Place::Lane && ended_of(idx).drafting.is_none()));
        assert_eq!(b.emitted[&1], vec![b.eos]);
        assert!(!b.emitted.contains_key(&2) && !b.emitted.contains_key(&3));
        assert!(b.calls.iter().all(
            |c| !matches!(c, Call::Windows(lanes) if lanes.iter().any(|l| (1..4).contains(l)))
        ));
        // The survivor's tokens are its own alone.
        let mut alone = fake(&prompts, 4, 4);
        setup(&mut alone);
        let mut s = Scheduler::default();
        s.admit(4);
        run_all(&mut s, &mut alone);
        assert_eq!(b.emitted[&4], alone.emitted[&4]);
    }

    #[test]
    fn a_committed_eos_seed_runs_in_its_lane_without_counting_as_output() {
        let prompts = vec![vec![1, 2], vec![3, 4, 5, 6]];
        let mut b = fake(&prompts, 4, 4);
        b.eos = pick(&prompts[0]);
        let mut s = Scheduler::default();
        s.admit(0);
        s.admit(1);
        let ended = s.tick(&mut b);
        assert_eq!(ended.len(), 1);
        assert_eq!(ended[0].idx, 0);
        assert_eq!(ended[0].place, Place::Lane);
        assert_eq!(ended[0].exit, Exit::Finished(super::super::Finish::Stop));
        assert_eq!(b.emitted[&0], vec![b.eos]);
        assert_eq!(ended[0].generated, 0);
        assert_eq!(b.state[&0], b.history[&0]);
    }

    #[test]
    fn an_uncommitted_eos_does_not_advance_the_lane() {
        let mut b = fake(&[vec![2], vec![3]], 2, 2);
        b.uncommitted_eos = Some(pick(&[2, pick(&[2])]));
        let mut s = Scheduler::default();
        s.admit(0);
        s.admit(1);
        let ended = run_all(&mut s, &mut b);
        let eos = ended.iter().find(|e| e.idx == 0).unwrap();
        assert_eq!(eos.exit, Exit::Finished(super::super::Finish::Stop));
        assert_eq!(eos.generated, 1);
        assert_eq!(b.state[&0], b.history[&0]);
    }

    #[test]
    fn failed_lane_forward_counts_streamed_tokens_but_not_eos() {
        let mut b = fake(&[vec![2], vec![3]], 2, 2);
        b.sampled.clear();
        b.eos = pick(&[2, pick(&[2])]);
        let mut s = Scheduler::default();
        s.admit(0);
        s.admit(1);
        assert!(s.tick(&mut b).is_empty());
        b.lanes_fail = true;
        let ended = s.tick(&mut b);
        assert_eq!(ended.len(), 2);
        for e in ended {
            assert!(matches!(e.exit, Exit::Failed(_)));
            assert_eq!(e.place, Place::Lane);
            assert_eq!(e.generated, if e.idx == 0 { 1 } else { 2 });
        }
    }

    #[test]
    fn lanes_take_turns_under_a_row_budget() {
        let prompts = vec![vec![1, 2], vec![3, 4], vec![5, 6]];
        let mut b = fake(&prompts, 3, 2);
        b.budget = 30;
        let mut s = Scheduler::default();
        for idx in 0..3 {
            s.admit(idx);
        }
        for _ in 0..12 {
            s.tick(&mut b);
        }
        let steps: Vec<Vec<usize>> = b
            .calls
            .iter()
            .filter_map(|c| match c {
                Call::Lanes(rows) => Some(rows.clone()),
                _ => None,
            })
            .collect();
        let full: Vec<&Vec<usize>> = steps.iter().filter(|rows| rows.len() == 2).collect();
        assert!(full.len() >= 3, "{steps:?}");
        // Over three full steps of two rows, every lane ran exactly twice.
        let mut runs = [0; 3];
        for rows in &full[full.len() - 3..] {
            for &idx in rows.iter() {
                runs[idx] += 1;
            }
        }
        assert_eq!(runs, [2, 2, 2], "{steps:?}");
    }

    #[test]
    fn an_abort_ends_only_its_request() {
        let reference = alone();
        let prompts = prompts();
        let mut b = fake(&prompts, 4, 4);
        let mut s = Scheduler::default();
        for idx in 0..prompts.len() {
            s.admit(idx);
        }
        let mut ended = Vec::new();
        // Request 1 decodes in a lane; request 3 is still queued.
        while !b.in_lane.contains_key(&1) {
            ended.extend(s.tick(&mut b));
        }
        b.aborted.insert(1, true);
        b.aborted.insert(3, true);
        ended.extend(s.tick(&mut b));
        b.aborted.clear();
        ended.extend(run_all(&mut s, &mut b));
        let exit = |idx| {
            ended
                .iter()
                .find(|e| e.idx == idx)
                .map(|e| (&e.exit, e.place))
        };
        assert_eq!(exit(1), Some((&Exit::Aborted, Place::Lane)));
        assert_eq!(exit(3), Some((&Exit::Aborted, Place::Queued)));
        for idx in [0, 2] {
            assert!(matches!(exit(idx), Some((Exit::Finished(_), _))));
            assert_eq!(b.emitted[&idx], reference[idx], "request {idx}");
        }
        assert!(!b.emitted.contains_key(&3));
    }

    #[test]
    fn the_next_request_waits_for_an_aborted_resident_requests_rollback() {
        let prompts = prompts();
        let mut b = fake(&prompts, 4, 4);
        // Request 2 speculates: it keeps the resident state while it decodes.
        b.spec = vec![2];
        let mut s = Scheduler::default();
        s.admit(2);
        s.admit(3);
        assert!(s.drafter().is_none(), "no request runs yet");
        while !b.calls.contains(&Call::Window(2)) {
            assert!(s.tick(&mut b).is_empty());
        }
        assert!(s.drafter().is_some(), "the live request holds the drafter");
        b.aborted.insert(2, true);
        b.calls.clear();
        let ended = s.tick(&mut b);
        assert_eq!(ended.len(), 1);
        assert_eq!(
            (&ended[0].exit, ended[0].place),
            (&Exit::Aborted, Place::Resident)
        );
        assert!(ended[0].drafting.is_some());
        assert!(s.drafter().is_none(), "the drafter left with the request");
        assert!(
            !b.calls.contains(&Call::Prefill(3)),
            "nothing begins on the resident state before its rollback"
        );
        assert!(s.tick(&mut b).is_empty());
        assert!(!b.calls.contains(&Call::Prefill(3)));
        s.release_resident();
        s.tick(&mut b);
        assert!(b.calls.contains(&Call::Prefill(3)));
    }

    #[test]
    fn an_abort_latched_mid_tick_stops_the_request_before_its_next_epoch() {
        let prompts = vec![vec![1, 2], vec![3, 4], vec![5, 6]];
        let mut b = fake(&prompts, 4, 4);
        b.eos = u32::MAX;
        // 1 is aborted while 0 prefills, before it took the resident state.
        b.abort_during_prefill = Some((0, 1));
        let mut s = Scheduler::default();
        for idx in 0..3 {
            s.admit(idx);
        }
        let ended = s.tick(&mut b);
        assert!(!b.calls.contains(&Call::Prefill(1)), "{:?}", b.calls);
        assert!(!b.emitted.contains_key(&1));
        let one = ended
            .iter()
            .find(|e| e.idx == 1)
            .expect("1 ended this tick");
        assert_eq!((&one.exit, one.place), (&Exit::Aborted, Place::Queued));
        // The resident state went on to the next request in the same tick.
        assert!(b.calls.contains(&Call::Prefill(2)), "{:?}", b.calls);
    }

    #[test]
    fn a_request_parked_this_tick_and_aborted_later_in_it_streams_nothing() {
        let prompts = vec![vec![1, 2], vec![3, 4], vec![5, 6]];
        let mut b = fake(&prompts, 4, 4);
        b.eos = u32::MAX;
        // 0 parks after its prompt; it is aborted while 2 prefills, before
        // the tick's lane epoch would stream its first token.
        b.abort_during_prefill = Some((2, 0));
        let mut s = Scheduler::default();
        for idx in 0..3 {
            s.admit(idx);
        }
        let ended = s.tick(&mut b);
        assert!(b.calls.contains(&Call::Park(0)), "{:?}", b.calls);
        assert!(!b.emitted.contains_key(&0), "{:?}", b.emitted);
        let zero = ended
            .iter()
            .find(|e| e.idx == 0)
            .expect("0 ended this tick");
        assert_eq!((&zero.exit, zero.place), (&Exit::Aborted, Place::Lane));
        assert!(b.emitted.contains_key(&1) && b.emitted.contains_key(&2));
    }

    #[test]
    fn a_full_lane_set_holds_the_queue() {
        let prompts = prompts();
        let mut b = fake(&prompts, 1, 1);
        b.eos = u32::MAX;
        let mut s = Scheduler::default();
        s.admit(0);
        s.admit(1);
        while !b.in_lane.contains_key(&0) {
            s.tick(&mut b);
        }
        let before = b.calls.len();
        s.tick(&mut b);
        assert!(
            !b.calls[before..].contains(&Call::Prefill(1)),
            "request 1 waits for the lane request 0 holds"
        );
    }

    fn host_reference() -> Vec<u32> {
        host_lone(|_| {}).0.emitted.remove(&0).unwrap()
    }

    fn host_lone(setup: impl FnOnce(&mut Fake)) -> (Fake, Vec<Ended>) {
        let prompts = prompts();
        let mut b = fake(&prompts, 4, 4);
        b.host_only = true;
        b.eos = u32::MAX;
        setup(&mut b);
        let mut s = Scheduler::default();
        s.admit(0);
        let ended = run_all(&mut s, &mut b);
        (b, ended)
    }

    #[test]
    fn resident_host_runs_each_commit_before_the_next_emit() {
        use super::super::Finish;
        let reference = host_reference();
        let last = reference[2];
        assert!(!reference[..2].contains(&last));
        for (finish, eos, counted) in [
            (Finish::Length, false, 3),
            (Finish::Stop, true, 2),
            (Finish::Stop, false, 3),
        ] {
            let (b, ended) = host_lone(|b| {
                if eos {
                    b.eos = last;
                } else if finish == Finish::Stop {
                    b.counted_stop = Some(last);
                } else {
                    b.budget = 3;
                }
            });
            assert_eq!(ended[0].exit, Exit::Finished(finish));
            assert_eq!(ended[0].generated, counted);
            assert!(ended[0].first_commit.is_some());
            assert_eq!(b.emitted[&0], reference[..3]);
            let mut calls = b
                .calls
                .iter()
                .filter(|c| matches!(c, Call::Emit(_) | Call::Decode { .. }));
            for &token in &reference[..3] {
                assert_eq!(calls.next(), Some(&Call::Emit(0)));
                assert_eq!(
                    calls.next(),
                    Some(&Call::Decode {
                        idx: 0,
                        token: Some(token),
                        keep: true
                    })
                );
            }
            assert_eq!(calls.next(), None);
            assert_eq!(b.state[&0], b.history[&0]);
        }
    }

    #[test]
    fn uncommitted_stop_has_no_row_or_first_commit() {
        let stop = host_reference()[0];
        let (b, ended) = host_lone(|b| b.uncommitted_eos = Some(stop));
        assert_eq!(ended[0].exit, Exit::Finished(super::super::Finish::Stop));
        assert_eq!(ended[0].generated, 0);
        assert!(ended[0].first_commit.is_none());
        assert_eq!(b.state[&0], prompts()[0]);
        assert_eq!(b.history[&0], prompts()[0]);
    }

    #[test]
    fn cancellation_during_emit_takes_effect_after_the_forward() {
        let first = host_reference()[0];
        let (b, ended) = host_lone(|b| b.abort_at_emit = Some(first));
        assert_eq!(ended[0].exit, Exit::Aborted);
        assert_eq!(ended[0].generated, 1);
        assert_eq!(b.emitted[&0], [first]);
        assert_eq!(b.state[&0], b.history[&0]);
    }

    #[test]
    fn failed_forward_cannot_retract_its_visible_input() {
        let reference = host_reference();
        let (b, ended) = host_lone(|b| b.decode_fails = Some(reference[1]));
        assert!(matches!(ended[0].exit, Exit::Failed(_)));
        assert_eq!(ended[0].generated, 2);
        assert_eq!(b.emitted[&0], reference[..2]);
        assert_eq!(b.state[&0], b.history[&0][..prompts()[0].len() + 1]);
    }

    #[test]
    fn resident_host_tokens_run_exactly_once_across_a_park() {
        let mut b = fake(&prompts(), 4, 4);
        b.host_only = true;
        b.eos = u32::MAX;
        b.sampled.clear();
        let mut s = Scheduler::default();
        s.admit(0);
        for _ in 0..4 {
            assert!(s.tick(&mut b).is_empty());
        }
        assert!(!b.emitted[&0].is_empty());
        s.admit(3);
        run_all(&mut s, &mut b);
        assert!(b.calls.contains(&Call::Park(0)));
        assert_eq!(b.emitted[&0], host_reference());
        assert_eq!(b.state[&0], b.history[&0]);
    }

    #[test]
    fn mixed_prefill_lanes_runs_one_forward_per_tick_and_matches_singleton() {
        let reference = alone();
        let prompts = prompts();
        let mut b = fake(&prompts, 4, 4);
        b.row_budget = 2;
        b.mixed_enabled = true;
        let mut s = Scheduler::default();
        for idx in [2, 3, 1, 0] {
            s.admit(idx);
        }
        let mut mixed_count = 0usize;
        while s.busy() {
            let start = b.calls.len();
            for e in s.tick(&mut b) {
                if e.place == Place::Resident {
                    s.release_resident();
                }
            }
            let tick_calls = &b.calls[start..];
            let lane_forwards = tick_calls
                .iter()
                .filter(|c| matches!(c, Call::Mixed(..) | Call::Lanes(..)))
                .count();
            assert!(
                lane_forwards <= 1,
                "lanes ran more than once in one tick: {tick_calls:?}"
            );
            mixed_count += tick_calls
                .iter()
                .filter(|c| matches!(c, Call::Mixed(..)))
                .count();
        }
        for (idx, tokens) in reference.iter().enumerate() {
            assert_eq!(&b.emitted[&idx], tokens, "request {idx}");
        }
        assert!(mixed_count > 0, "expected mixed prefill+lanes calls");
    }

    #[test]
    fn mixed_prefill_declines_when_resident_prompt_is_speculative() {
        let prompts = prompts();
        let mut b = fake(&prompts, 4, 4);
        b.row_budget = 2;
        b.mixed_enabled = true;
        b.spec.push(0);
        let mut s = Scheduler::default();
        s.admit(2);
        s.admit(3);
        for _ in 0..3 {
            s.tick(&mut b);
        }
        s.admit(0);
        run_all(&mut s, &mut b);
        assert!(
            !b.calls.iter().any(|c| matches!(c, Call::Mixed(0, ..))),
            "speculative resident prompt must not run Call::Mixed: {:?}",
            b.calls
        );
    }

    #[test]
    fn mixed_prefill_declines_and_keeps_row_budget_with_window_lanes() {
        let mut ps = prompts();
        ps[0] = (10..20).collect();
        let mut b = fake(&ps, 4, 4);
        b.row_budget = 4;
        b.prompt_budget_override = Some(2);
        b.mixed_enabled = true;
        b.windows = true;
        b.spec.extend([2, 3]);
        let mut s = Scheduler::default();
        s.admit(2);
        s.admit(3);
        for _ in 0..4 {
            s.tick(&mut b);
        }
        // Admit AR prompt 0 while window lanes decode: must not run Call::Mixed
        // and must use `row_budget` (4), not `prompt_row_budget` (2).
        s.admit(0);
        run_all(&mut s, &mut b);
        assert!(
            !b.calls.iter().any(|c| matches!(c, Call::Mixed(..))),
            "window lanes must not run Call::Mixed: {:?}",
            b.calls
        );
        assert!(
            b.asks.iter().any(|&(idx, rows)| idx == 0 && rows == 4),
            "AR prompt beside window lanes must use row_budget=4 (not prompt_budget_override=2): {:?}",
            b.asks
        );
        assert!(
            !b.asks.iter().any(|&(idx, rows)| idx == 0 && rows == 2),
            "AR prompt beside window lanes must not call prompt_row_budget: {:?}",
            b.asks
        );
    }

    #[test]
    fn mixed_prefill_runs_at_most_once_per_tick_when_second_prompt_starts() {
        let mut ps = prompts();
        ps[0] = vec![10, 11];
        ps[1] = vec![20, 21];
        ps[2] = vec![1];
        ps[3] = vec![2];
        let mut b = fake(&ps, 4, 4);
        b.budget = 6;
        b.eos = u32::MAX;
        b.row_budget = 8;
        b.mixed_enabled = true;
        let mut s = Scheduler::default();
        // Park 2 active AR lanes (requests 2 and 3).
        s.admit(2);
        s.tick(&mut b);
        s.admit(3);
        s.tick(&mut b);
        // Queue two 2-token prompts (0 and 1): prompt 0 runs `Call::Mixed`,
        // finishes prefill, emits first token, parks into a lane, and prompt 1
        // starts inside the same tick. Prompt 1 MUST run separate `Call::Prefill`
        // (not a second `Call::Mixed`) because `lanes_ran_this_tick` is already set.
        s.admit(0);
        s.admit(1);
        let before = b.calls.len();
        s.tick(&mut b);
        let tick_calls = &b.calls[before..];
        let mixed_in_tick = tick_calls
            .iter()
            .filter(|c| matches!(c, Call::Mixed(..)))
            .count();
        assert_eq!(
            mixed_in_tick, 1,
            "at most one Call::Mixed may run in a single tick: {tick_calls:?}"
        );
        run_all(&mut s, &mut b);
    }

    #[test]
    fn adaptive_prompt_row_budget_uncaps_single_lane_and_caps_multi_lane() {
        let reference = alone();
        let prompts = prompts();
        let mut b = fake(&prompts, 4, 4);
        b.row_budget = 2;
        b.adaptive_k1 = true;
        b.mixed_enabled = true;
        let mut s = Scheduler::default();
        // Admit two requests: request 2 finishes and parks as 1 lane; request 1
        // then prefills beside 1 lane with empty queue -> uncapped ask (len 5).
        s.admit(2);
        s.admit(1);
        for _ in 0..5 {
            s.tick(&mut b);
        }
        assert!(
            b.asks
                .iter()
                .any(|&(idx, rows)| idx == 1 && rows == prompts[1].len()),
            "1-lane prefill should ask full prompt rows, got {:?}",
            b.asks
        );
        // Once 2 lanes decode, a third request sees the cap (row_budget = 2).
        s.admit(0);
        run_all(&mut s, &mut b);
        assert!(
            b.asks.iter().any(|&(idx, rows)| idx == 0 && rows == 2),
            "2-lane prefill should be capped to row_budget, got {:?}",
            b.asks
        );
        for idx in [2, 1, 0] {
            assert_eq!(b.emitted[&idx], reference[idx], "request {idx}");
        }
    }

    #[test]
    fn adaptive_grid_remainder_defers_until_next_tick_and_keeps_lanes_running() {
        let prompts = vec![(10..42).collect(), (50..82).collect(), (100..170).collect()];
        let mut b = fake(&prompts, 3, 3);
        b.eos = u32::MAX;
        b.row_budget = 128;
        b.prompt_budget_override = Some(127);
        b.grid_step = 64;
        b.joint = true;
        b.no_join = vec![2];
        let mut s = Scheduler::default();
        for idx in 0..prompts.len() {
            s.admit(idx);
        }

        s.tick(&mut b);
        assert_eq!(joints(&b), [vec![0, 1]]);
        assert!(
            !b.asks.iter().any(|&(idx, _)| idx == 2),
            "the 63-row adaptive remainder is smaller than the 64-row grid"
        );
        assert!(
            b.calls.contains(&Call::Lanes(vec![0, 1])),
            "joint lanes still run while resident prefill is deferred"
        );

        s.tick(&mut b);
        assert_eq!(b.state[&2].len(), CHUNK, "prefill progresses next tick");
    }

    #[test]
    fn adaptive_budget_below_grid_progresses_before_any_rows_are_spent() {
        let prompts = vec![vec![], vec![], (100..110).collect()];
        let mut b = fake(&prompts, 3, 3);
        b.eos = u32::MAX;
        b.row_budget = 128;
        b.prompt_budget_override = Some(32);
        b.grid_step = 64;
        b.joint = true;
        b.no_join = vec![2];
        let mut s = Scheduler::default();
        for idx in 0..prompts.len() {
            s.admit(idx);
        }

        s.tick(&mut b);
        assert!(
            b.asks.iter().any(|&(idx, _)| idx == 2),
            "a sub-grid adaptive budget must not starve a prompt at tick start"
        );
        assert_eq!(b.state[&2].len(), CHUNK);
    }

    #[test]
    fn dynamic_budget_switches_mid_prompt_when_lanes_drain() {
        let mut ps = prompts();
        // Long prompt (10 tokens) arrives while 2 active lanes decode; lane 2
        // finishes mid-prompt so active lanes drop 2 -> 1.
        ps[0] = (10..20).collect();
        ps[2] = vec![1];
        ps[3] = vec![2];
        let mut b = fake(&ps, 4, 4);
        b.budget = 6;
        b.eos = u32::MAX;
        b.row_budget = 2;
        b.adaptive_k1 = true;
        b.mixed_enabled = true;
        let mut s = Scheduler::default();
        s.admit(2);
        // Advance request 2 so it will finish mid-prompt of request 0.
        for _ in 0..4 {
            s.tick(&mut b);
        }
        s.admit(3);
        s.tick(&mut b);
        // Admit long request 0 while 2 lanes are active: first chunk capped to 2;
        // once request 2 finishes (dropping active lanes from 2 -> 1), the very
        // next chunk of request 0 widens uncapped (> 2).
        s.admit(0);
        run_all(&mut s, &mut b);
        let req0_asks: Vec<usize> = b
            .asks
            .iter()
            .filter_map(|&(idx, rows)| (idx == 0).then_some(rows))
            .collect();
        assert!(
            req0_asks.first() == Some(&2) && req0_asks.iter().any(|&r| r > 2),
            "expected req 0 to start capped (2) and widen mid-prompt (>2) once lanes drain, got {req0_asks:?}"
        );
    }

    #[test]
    fn adaptive_budget_bounds_joint_admissions_and_preserves_progress() {
        let prompts = vec![vec![10], vec![20], vec![30, 31], vec![40, 41], vec![50, 51]];
        let mut b = fake(&prompts, 5, 5);
        b.budget = 10;
        b.eos = u32::MAX;
        b.joint = true;
        b.row_budget = 8;
        b.prompt_budget_override = Some(4);
        let mut s = Scheduler::default();
        s.admit(0);
        s.admit(1);
        s.tick(&mut b);

        b.calls.clear();
        for idx in 2..5 {
            s.admit(idx);
        }
        s.prompts(&mut b);
        assert_eq!(joints(&b), [vec![2, 3]]);
        assert!(
            !b.calls.contains(&Call::Prefill(4)),
            "joint rows spent the dynamic tick budget"
        );

        s.lanes_step(&mut b);
        let ended = run_all(&mut s, &mut b);
        assert!(ended.iter().all(|e| matches!(e.exit, Exit::Finished(_))));
        assert_eq!(b.emitted.len(), prompts.len());
    }

    #[test]
    fn adaptive_budget_accumulates_actual_resident_rows() {
        let prompts = vec![
            vec![10],
            vec![20],
            vec![30, 31, 32, 33],
            vec![40, 41, 42, 43],
            vec![50, 51, 52, 53],
        ];
        let mut b = fake(&prompts, 5, 5);
        b.budget = 10;
        b.eos = u32::MAX;
        b.joint = true;
        b.row_budget = 8;
        b.prompt_budget_override = Some(5);
        let mut s = Scheduler::default();
        s.admit(0);
        s.admit(1);
        s.tick(&mut b);

        b.asks.clear();
        for idx in 2..5 {
            s.admit(idx);
        }
        s.prompts(&mut b);
        assert_eq!(b.asks, [(2, 4)]);
        assert_eq!(b.state[&2].len(), CHUNK);
        s.prompts(&mut b);
        assert_eq!(b.asks, [(2, 4), (2, 1), (3, 1)]);
        assert_eq!(b.state[&2].len() + b.state[&3].len(), 5);
    }

    #[test]
    fn joins_with_peers_lets_lone_arrival_use_joint_prefill_only_when_peers_decode() {
        // 1. With joins_peers=true, a lone idle prompt (active_lanes == 0) still takes resident.
        let mut idle = fake(&prompts(), 4, 4);
        idle.joint = true;
        idle.joins_peers = true;
        let mut s_idle = Scheduler::default();
        s_idle.admit(0);
        assert!(s_idle.tick(&mut idle).is_empty());
        assert!(
            !idle.calls.iter().any(|c| matches!(c, Call::Joint(_))),
            "lone idle prompt must not call prefill_joint: {:?}",
            idle.calls
        );

        // 2. With active peer lanes and free resident: joins_peers=true admits lone arrival via prefill_joint.
        let mut b = fake(&prompts(), 4, 4);
        b.eos = u32::MAX;
        b.joint = true;
        b.joins_peers = true;
        let mut s = Scheduler::default();
        s.admit(0);
        s.admit(1);
        assert!(s.tick(&mut b).is_empty());
        assert!(
            b.calls
                .iter()
                .any(|c| matches!(c, Call::Joint(idxs) if idxs == &[0, 1])),
            "pair prefilled into lanes: {:?}",
            b.calls
        );
        let calls_before = b.calls.len();
        s.admit(2);
        let _ = s.tick(&mut b);
        assert!(
            b.calls[calls_before..]
                .iter()
                .any(|c| matches!(c, Call::Joint(idxs) if idxs == &[2])),
            "lone arrival with active peer lanes must join prefill_joint: {:?}",
            &b.calls[calls_before..]
        );
        run_all(&mut s, &mut b);

        // 3. With joins_peers=false, the same lone arrival takes resident instead of prefill_joint.
        let mut b_off = fake(&prompts(), 4, 4);
        b_off.eos = u32::MAX;
        b_off.joint = true;
        b_off.joins_peers = false;
        let mut s_off = Scheduler::default();
        s_off.admit(0);
        s_off.admit(1);
        assert!(s_off.tick(&mut b_off).is_empty());
        let calls_before_off = b_off.calls.len();
        s_off.admit(2);
        let _ = s_off.tick(&mut b_off);
        assert!(
            !b_off.calls[calls_before_off..]
                .iter()
                .any(|c| matches!(c, Call::Joint(_))),
            "joins_peers=false must keep lone arrival off prefill_joint: {:?}",
            &b_off.calls[calls_before_off..]
        );
        run_all(&mut s_off, &mut b_off);

        // 4. With active peer lanes AND an active resident request, lone arrival must NOT call prefill_joint (kills M12).
        let mut res_prompts = prompts();
        res_prompts[2] = vec![7; 32];
        let mut b_res = fake(&res_prompts, 4, 4);
        b_res.eos = u32::MAX;
        b_res.joint = true;
        b_res.joins_peers = true;
        b_res.no_join = vec![2];
        let mut s_res = Scheduler::default();
        s_res.admit(0);
        s_res.admit(1);
        assert!(s_res.tick(&mut b_res).is_empty());
        // Limit row_budget so non-joining prompt 2 stays in resident across ticks.
        b_res.row_budget = 4;
        s_res.admit(2);
        assert!(s_res.tick(&mut b_res).is_empty());
        assert!(
            s_res.resident == Some(2),
            "non-joining request 2 must occupy resident while peers decode"
        );
        let calls_before_res = b_res.calls.len();
        s_res.admit(3);
        let _ = s_res.tick(&mut b_res);
        assert!(
            !b_res.calls[calls_before_res..]
                .iter()
                .any(|c| matches!(c, Call::Joint(_))),
            "lone arrival must not call prefill_joint while resident is active: {:?}",
            &b_res.calls[calls_before_res..]
        );
        b_res.row_budget = 100;
        run_all(&mut s_res, &mut b_res);
    }
}
