// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! The engine loop's lane store (HIPF-917 F1): one [`MeshLanes`] over every
//! family that allocates and moves its lane state ([`LaneStateFamily`]) and
//! supplies a lane epoch ([`LaneEpoch`]).
//!
//! The runtime owns request-to-lane assignment and positions. The mesh adapter
//! also splits shared and row-exact steps and manages optional device head
//! rows; another [`LaneEpoch`] can run its typed forward directly. Families
//! own lane buffers and request-state transfers.

use crate::batch_exact::{
    class_row_exact, decode_lane_row_exact, ExactAck, LanePhase, RequestClass,
};
use crate::mesh_family::{
    DecodeOut, EpochHead, EpochInput, EpochRecipe, LaneCapture, LanePick, LaneRows, LaneSlots,
    LaneTransferError, LaneWindow, MeshFamily, MeshLanes, MeshRequest,
};
use crate::multi_gpu::executor::{ForwardEpoch, MeshRoute, Result};
use crate::multi_gpu::Gpus;
use crate::spec::Speculator;
use hipfire_config::LaneRowExact;
use rdna_compute::{DType, Gpu, GpuTensor};

pub mod packed;
mod windows;
use windows::WindowPool;
pub use windows::{shares_verify, LaneDrafter, WindowCapture};

/// How a family backs its lanes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaneBackingPolicy {
    /// One lane-major arena: lane `l` holds the rows from `l` times the lane
    /// capacity. A park copies the resident request's rows into its lane, so
    /// the resident buffers (and a decode graph captured on them) never move.
    /// A shared epoch is a tile of `max_lane + 1` rows in which row `r` is
    /// lane `r` ([`LaneRows::row_slot`] `None`).
    ArenaCopy,
    /// Same storage and park as `ArenaCopy`, but `row_slot` maps compact
    /// rows to physical lanes. A sparse pair needs no padding.
    CompactArenaCopy,
    /// Independent per-lane owners of the request state: a park swaps them
    /// with the resident owners, and slot-owned state stays. A shared epoch
    /// holds only the live rows, each addressed by its lane.
    DescriptorSwap,
}

/// What a family's lane allocation reports to the runtime.
#[derive(Clone, Copy, Debug)]
pub struct LaneAlloc {
    pub policy: LaneBackingPolicy,
    /// The lanes may run [`EpochRecipe::LaneRows`] epochs of 2 or more rows;
    /// otherwise every row runs [`EpochRecipe::ExactLaneRows`].
    pub shared: bool,
}

/// Runtime hooks for a lane epoch. A family may use the mesh adapter below
/// or run typed lane forwards without implementing [`MeshFamily`].
pub trait LaneEpoch {
    /// Committed rows of the resident state.
    fn resident_position(&self) -> usize;
    /// Vocabulary size of the device head. `None` selects a host head, which
    /// is supported only for shared, non-window DescriptorSwap lanes with
    /// `serve.batch_exact` off.
    fn device_head_vocab(&self) -> Option<usize>;
    /// Run one step. `lanes` aligns with `rows` and contains no duplicates;
    /// return one output per row in input order. Host-head failures release
    /// participating tags; mesh failures keep the existing poisoned lanes.
    fn run_lane_step(
        &mut self,
        store: &LaneStore,
        gpus: &mut Gpus,
        lanes: &[usize],
        rows: &[(u64, u32, LanePick)],
    ) -> Result<Vec<DecodeOut>>;
    /// Run one resident prompt epoch together with AR decode lanes in a single
    /// shared forward. Returns `Ok(None)` when mixed execution is declined.
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn run_mixed_step(
        &mut self,
        _store: &LaneStore,
        _gpus: &mut Gpus,
        _request: &MeshRequest,
        _prompt: &[u32],
        _limit: usize,
        _lanes: &[usize],
        _rows: &[(u64, u32, LanePick)],
    ) -> Result<Option<((usize, Option<Vec<f32>>), Vec<DecodeOut>)>> {
        Ok(None)
    }
}

/// Lane-state hooks for [`MeshLanes`]: the family allocates and moves state;
/// [`LaneEpoch`] supplies each step.
pub trait LaneStateFamily: LaneEpoch {
    /// Multi-rank backing that cannot park a one-owner resident state.
    fn direct_slots(&self) -> Option<&DirectSlots> {
        None
    }
    fn direct_prefill(
        &mut self,
        _gpus: &mut Gpus,
        _prompts: &[(u64, &[u32], usize)],
    ) -> std::result::Result<Vec<DecodeOut>, LaneTransferError> {
        Err(LaneTransferError::Refused(
            "no direct prompt backing".into(),
        ))
    }
    fn direct_step(
        &mut self,
        _gpus: &mut Gpus,
        _rows: &[(u64, u32, LanePick)],
    ) -> Result<Vec<DecodeOut>> {
        Err("no direct decode backing".into())
    }
    fn direct_reset(&mut self, _gpus: &mut Gpus, _tag: u64) -> Result<()> {
        Err("no direct reset backing".into())
    }

    /// Allocate the slot-owned bases. The store frees them after the
    /// family's non-owning views, including on a failed stage.
    fn lane_slots(&self, gpu: &mut Gpu, n: usize) -> Result<LaneSlots>;
    /// Allocate the state of `n` lanes. `exact` is `serve.batch_exact`, for
    /// a lane format that depends on it. The runtime owns the draft state.
    fn alloc_lane_state(
        &mut self,
        gpu: &mut Gpu,
        n: usize,
        slots: &LaneSlots,
        exact: LaneRowExact,
    ) -> Result<LaneAlloc>;
    /// Free the state [`Self::alloc_lane_state`] allocated.
    fn free_lane_state(&mut self, gpu: &mut Gpu);
    /// The staged store; `None` without lanes.
    fn lane_store(&self) -> Option<&LaneStore>;
    fn lane_store_mut(&mut self) -> &mut Option<LaneStore>;
    /// Move the resident rows (including a cached seed) into the free
    /// lane. `prompt` and `ran` are the tokens of the committed rows, for a
    /// family that keeps them with its lane state. `Refused` leaves the
    /// resident state intact.
    fn transfer_to_lane(
        &mut self,
        gpus: &mut Gpus,
        lane: usize,
        rows: usize,
        prompt: &[u32],
        ran: &[u32],
    ) -> std::result::Result<(), LaneTransferError>;
    /// Move lane `lane`, a prefix of `tokens`, back into the resident state
    /// as its live state (and its draft state into `drafter`). Only for
    /// lanes that [`Self::keeps_records`].
    fn transfer_to_resident(
        &mut self,
        _gpus: &mut Gpus,
        lane: usize,
        _tokens: &[u32],
        _drafter: Option<&mut dyn Speculator>,
    ) -> std::result::Result<(), LaneTransferError> {
        Err(LaneTransferError::Refused(format!(
            "lane {lane} is not a conversation record"
        )))
    }
    /// [`MeshLanes::keeps_records`].
    fn keeps_records(&self) -> bool {
        false
    }
    /// Whether the lanes can run speculative windows. A family that returns
    /// `false` never gets a window pool: staging with a drafter fails, so the
    /// window hooks below are never called.
    fn runs_windows(&self) -> bool {
        true
    }
    /// [`MeshLanes::prefers_lane_prefill`].
    fn prefers_lane_prefill(&self) -> bool {
        false
    }
    /// Whether window epochs share [`Self::verify_window_lanes`] at any lane
    /// count, one lane included. [`LaneStore::rows_exact`] then acknowledges
    /// the verify rows as exact, which holds when that verify equals each
    /// lane's singleton verify in every `serve.batch_exact` mode. Inkling-2
    /// returns `true` although its shared `off` window can drift: it
    /// acknowledges through its own `engine_lanes_exact`, not `rows_exact`.
    fn exact_window_verify(&self) -> bool {
        false
    }
    /// The resident's committed rows at a window park. `None`: only the
    /// request's drafter knows them, and its [`LaneDrafter::park`] checks them.
    fn window_park_position(&self) -> Option<usize> {
        Some(self.resident_position())
    }
    /// The resident target, for one draft round over the caches of every
    /// window lane ([`crate::spec_eagle::draft_lanes`]). `None` drafts each
    /// lane in turn on its swapped-in caches.
    fn window_target(&mut self) -> Option<&mut dyn crate::spec::SpecTarget> {
        None
    }
    /// The resident turn's start: the reused prefix of its prompt. A park
    /// keeps it as the lane's rewind mark ([`MeshLanes::rewind_point`]), so a
    /// cancelled turn keeps its conversation's committed prefix. 0: no mark.
    fn turn_start(&self) -> usize {
        0
    }
    /// Prepare lane `lane` before [`Self::swap_window_lane`] on a singleton
    /// window step (e.g. transpose conv state from lane slab into swap layout).
    fn prepare_window_lane(&mut self, _gpu: &mut Gpu, _lane: usize) -> Result<()> {
        Ok(())
    }
    /// Finish lane `lane` after the restoring [`Self::swap_window_lane`] on a
    /// singleton window step (e.g. transpose updated conv state back into lane slab).
    fn finish_window_lane(&mut self, _gpu: &mut Gpu, _lane: usize) -> Result<()> {
        Ok(())
    }
    /// Exchange the resident and lane caches. A second swap restores the resident.
    fn swap_window_lane(
        &mut self,
        lane: usize,
        position: usize,
    ) -> &mut dyn crate::spec::SpecTarget;
    /// Bind one mapped verify. Hidden capture also returns the batched head's picks.
    fn verify_lanes(
        &mut self,
        gpu: &mut Gpu,
        tokens: &[u32],
        rows: &LaneRows<'_>,
        picks: &mut Vec<u32>,
    ) -> Result<()>;
    /// Finalize recurrent or convolution lane state after a shared verify
    /// epoch. Each entry is `(lane, row0, block_len, keep)` where `keep` is the
    /// number of committed rows (`<= block_len`). Pure-KV families ignore this.
    fn commit_verify_lanes(
        &mut self,
        _gpu: &mut Gpu,
        _kept: &[(usize, usize, usize, usize)],
    ) -> Result<()> {
        Ok(())
    }
    /// Rewind a lane whose singleton window stopped mid-window after `kept_block`
    /// tokens starting at `start_pos`. KV-only families keep the default no-op
    /// because [`LaneStore`] already rewinds `lane.position`; recurrent/conv
    /// families restore their pre-window snapshot and replay `kept_block`.
    fn trim_singleton_window_lane(
        &mut self,
        _gpu: &mut Gpu,
        _lane: usize,
        _start_pos: usize,
        _kept_block: &[u32],
    ) -> Result<()> {
        Ok(())
    }
    /// Maximum cold prompt rows accepted by [`Self::prefill_joint_lanes`]
    /// (`0`: family does not support joint multi-lane prefill).
    fn joint_prompt_rows(&self) -> usize {
        0
    }
    /// Prefill cold prompts directly into the named physical `lanes`
    /// (`(slot, prompt)`), returning one [`DecodeOut::Logits`] (when `!top1`)
    /// or [`DecodeOut::Top1`] (when `top1`) per lane in order.
    fn prefill_joint_lanes(
        &mut self,
        _gpu: &mut Gpu,
        _slots: &LaneSlots,
        _lanes: &[(usize, &[u32])],
        _top1: bool,
    ) -> std::result::Result<Vec<DecodeOut>, LaneTransferError> {
        Err(LaneTransferError::Refused(
            "family does not support joint prefill".into(),
        ))
    }
    /// [`Self::verify_lanes`] of a window epoch. `drafters` holds the drafter of
    /// each verified lane in row order, for a family that keeps verify inputs
    /// or outputs in their state ([`WindowCapture::Own`]).
    fn verify_window_lanes(
        &mut self,
        gpu: &mut Gpu,
        tokens: &[u32],
        rows: &LaneRows<'_>,
        picks: &mut Vec<u32>,
        _drafters: &mut [&mut dyn LaneDrafter],
    ) -> Result<()> {
        self.verify_lanes(gpu, tokens, rows, picks)
    }
    /// Accept and commit lane `lane`'s verified window `block` (`[seed,
    /// drafts..]`) with its drafter: the window's committed tokens (the last is
    /// the next seed) and accepted drafts. Only for [`WindowCapture::Own`]
    /// drafters; the store accepts every other window itself.
    fn accept_window(
        &mut self,
        _gpu: &mut Gpu,
        lane: usize,
        _drafter: &mut dyn LaneDrafter,
        _block: &[u32],
    ) -> Result<crate::spec::GreedyAccept> {
        Err(format!("lane {lane}: the family accepts no windows"))
    }
}

/// Stage `n` lanes of `family`: its lane state and the runtime's store.
/// `sampled` admits sampled requests; `drafter` makes them window lanes.
pub fn stage_lanes<F: LaneStateFamily>(
    family: &mut F,
    gpu: &mut Gpu,
    n: usize,
    sampled: bool,
    drafter: Option<&mut dyn Speculator>,
) -> Result<()> {
    if family.lane_store().is_some() {
        return Err("engine lanes are already staged".into());
    }
    if drafter.is_some() && !family.runs_windows() {
        return Err("these engine lanes run no speculative windows".into());
    }
    let head_vocab = family.device_head_vocab();
    let exact = hipfire_config::qwen4_lane_row_exact();
    let slots = family.lane_slots(gpu, n)?;
    let mut alloc = match family.alloc_lane_state(gpu, n, &slots, exact) {
        Ok(alloc) => alloc,
        Err(error) => {
            slots.free_gpu(gpu);
            return Err(error);
        }
    };
    // A padded tile's `active_mask` holds 64 lanes.
    alloc.shared &= alloc.policy == LaneBackingPolicy::DescriptorSwap || n <= 64;
    let windows = if let Some(spec) = drafter {
        // Window lanes verify on the device head.
        let pool = match head_vocab {
            Some(vocab) => WindowPool::new(
                family,
                gpu,
                spec,
                n,
                alloc.shared && exact == LaneRowExact::Off,
                vocab,
            ),
            None => Err("window lanes require a device head".into()),
        };
        match pool {
            Ok(pool) => Some(pool),
            Err(error) => {
                family.free_lane_state(gpu);
                slots.free_gpu(gpu);
                return Err(error);
            }
        }
    } else {
        None
    };
    if head_vocab.is_none() && !supports_host_head(alloc, exact) {
        family.free_lane_state(gpu);
        slots.free_gpu(gpu);
        return Err(
            "host lane heads require shared DescriptorSwap lanes with batch_exact off".into(),
        );
    }
    let vocab = head_vocab.unwrap_or(0);
    finish_stage(
        (family, gpu, slots),
        windows.is_some() || head_vocab.is_none(),
        |(_, gpu, _), buffer| {
            let len = match buffer {
                HeadBuffer::Logits => n * vocab,
                HeadBuffer::Argmax => n,
            };
            gpu.alloc_tensor(&[len], DType::F32)
        },
        |(_, gpu, _), logits| {
            let _ = gpu.free_tensor(logits);
        },
        |(family, gpu, _)| family.free_lane_state(gpu),
        |(_, gpu, slots)| slots.free_gpu(gpu),
        |(family, _, slots), head| {
            *family.lane_store_mut() = Some(LaneStore {
                lanes: vec![Lane::default(); n],
                alloc,
                slots,
                sampled,
                exact,
                vocab: head_vocab,
                head,
                windows,
            });
        },
    )
}

fn supports_host_head(alloc: LaneAlloc, exact: LaneRowExact) -> bool {
    alloc.policy == LaneBackingPolicy::DescriptorSwap && alloc.shared && exact == LaneRowExact::Off
}

/// Load acknowledgement for the store's admitted classes and row budget.
/// `exact_verify`: the windows verify like each lane's singleton
/// ([`LaneStateFamily::exact_window_verify`]).
pub fn lane_rows_exact(
    shared: bool,
    windows: bool,
    exact_verify: bool,
    sampled: bool,
    exact: LaneRowExact,
    row_budget: usize,
) -> ExactAck {
    ExactAck::of(sampled, row_budget, |phase, rows, class| match phase {
        LanePhase::Verify => {
            exact_verify || !(windows && shared && exact == LaneRowExact::Off && rows >= 2)
        }
        LanePhase::Decode if windows => true,
        _ => decode_lane_row_exact(shared, exact, phase, rows, class),
    })
}

/// Direct mesh lanes have one tag map across all ranks. Unlike a resident
/// transfer, a prompt wave must claim every slot before any rank starts.
pub struct DirectSlots {
    tags: Vec<Option<u64>>,
    max_seq: usize,
}

impl DirectSlots {
    pub fn new(count: usize, max_seq: usize) -> Self {
        Self {
            tags: vec![None; count],
            max_seq,
        }
    }

    pub fn capacity(&self) -> usize {
        self.tags.len()
    }

    pub fn free_count(&self) -> usize {
        self.tags.iter().filter(|tag| tag.is_none()).count()
    }

    pub fn lane(&self, tag: u64) -> Option<usize> {
        self.tags.iter().position(|&held| held == Some(tag))
    }

    pub fn reserve(
        &mut self,
        prompts: &[(u64, &[u32], usize)],
    ) -> std::result::Result<Vec<usize>, LaneTransferError> {
        if prompts.len() > self.free_count() {
            return Err(LaneTransferError::Refused(
                "not enough free mesh lanes".into(),
            ));
        }
        for (i, &(tag, prompt, remaining)) in prompts.iter().enumerate() {
            if self.lane(tag).is_some() || prompts[..i].iter().any(|p| p.0 == tag) {
                return Err(LaneTransferError::Refused(format!(
                    "duplicate mesh request {tag}"
                )));
            }
            if prompt.is_empty()
                || remaining == 0
                || prompt
                    .len()
                    .checked_add(remaining)
                    .is_none_or(|n| n > self.max_seq)
            {
                return Err(LaneTransferError::Refused(format!(
                    "request {tag} does not fit its lane"
                )));
            }
        }
        let free = self
            .tags
            .iter_mut()
            .enumerate()
            .filter(|(_, t)| t.is_none());
        let mut lanes = Vec::with_capacity(prompts.len());
        for ((lane, slot), &(tag, ..)) in free.zip(prompts) {
            *slot = Some(tag);
            lanes.push(lane);
        }
        Ok(lanes)
    }

    pub fn resolve(&self, rows: &[(u64, u32, LanePick)]) -> Result<Vec<usize>> {
        let mut lanes = Vec::with_capacity(rows.len());
        for &(tag, _, pick) in rows {
            if pick != LanePick::Top1 {
                return Err("direct mesh lanes require greedy picks".into());
            }
            let lane = self
                .lane(tag)
                .ok_or_else(|| format!("no mesh lane holds request {tag}"))?;
            if lanes.contains(&lane) {
                return Err(format!("mesh lane {lane} appears twice"));
            }
            lanes.push(lane);
        }
        Ok(lanes)
    }

    /// Call only after every rank has reset the slot.
    pub fn release(&mut self, tag: u64) -> Option<usize> {
        let lane = self.lane(tag)?;
        self.tags[lane] = None;
        Some(lane)
    }
}

#[derive(Clone, Copy, Default)]
struct Lane {
    /// The request holding the lane; `None` = free.
    tag: Option<u64>,
    /// Committed rows in the lane.
    position: usize,
    /// A window lane's pending seed: emitted, not in the state.
    seed: u32,
    /// [`LaneStateFamily::turn_start`] at the park; 0 = no mark.
    mark: usize,
}

impl LaneSlots {
    fn free_gpu(self, gpu: &mut Gpu) {
        for arena in self.arenas {
            let _ = arena.free_gpu(gpu);
        }
    }
}

/// The runtime half of staged lanes: the lane table, epoch policy, and
/// optional device head rows every epoch writes.
pub struct LaneStore {
    lanes: Vec<Lane>,
    alloc: LaneAlloc,
    slots: LaneSlots,
    sampled: bool,
    exact: LaneRowExact,
    vocab: Option<usize>,
    head: Option<ArHead>,
    windows: Option<WindowPool>,
}

struct LaneTile {
    padded: bool,
    tile_rows: Vec<usize>,
    tokens: Vec<u32>,
    positions: Vec<usize>,
    slots: Vec<usize>,
    mask: u64,
}

struct ArHead<T = GpuTensor> {
    /// `[lanes, vocab]` logits rows of an epoch.
    logits: T,
    /// `[lanes]` device argmax of an epoch's rows (i32 in F32 slots).
    top1: T,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HeadBuffer {
    Logits,
    Argmax,
}

/// Once views exist, only publication or the final release can consume the bases.
fn finish_stage<C, T, E: std::fmt::Debug>(
    mut state: C,
    headless: bool,
    mut allocate: impl FnMut(&mut C, HeadBuffer) -> Result<T, E>,
    free_logits: impl FnOnce(&mut C, T),
    free_views: impl FnOnce(&mut C),
    free_bases: impl FnOnce(C),
    publish: impl FnOnce(C, Option<ArHead<T>>),
) -> Result<()> {
    if headless {
        publish(state, None);
        return Ok(());
    }
    let result = allocate(&mut state, HeadBuffer::Logits)
        .map_err(|error| format!("lane logits rows: {error:?}"))
        .and_then(|logits| match allocate(&mut state, HeadBuffer::Argmax) {
            Ok(top1) => Ok(ArHead { logits, top1 }),
            Err(error) => {
                free_logits(&mut state, logits);
                Err(format!("lane argmax rows: {error:?}"))
            }
        });
    match result {
        Ok(head) => {
            publish(state, Some(head));
            Ok(())
        }
        Err(error) => {
            free_views(&mut state);
            free_bases(state);
            Err(error)
        }
    }
}

impl LaneStore {
    pub fn free_gpu(self, gpu: &mut Gpu) {
        if let Some(pool) = self.windows {
            pool.free(gpu);
        }
        self.slots.free_gpu(gpu);
        if let Some(head) = self.head {
            let _ = gpu.free_tensor(head.logits);
            let _ = gpu.free_tensor(head.top1);
        }
    }

    pub fn slots(&self) -> &LaneSlots {
        &self.slots
    }

    pub fn capacity(&self) -> usize {
        self.lanes.len()
    }

    pub fn sampled(&self) -> bool {
        self.sampled
    }

    pub fn exact(&self) -> LaneRowExact {
        self.exact
    }

    /// [`LaneAlloc::shared`].
    pub fn shared(&self) -> bool {
        self.alloc.shared
    }

    /// [`lane_rows_exact`] of these lanes.
    pub fn rows_exact(&self, row_budget: usize) -> ExactAck {
        lane_rows_exact(
            self.alloc.shared,
            self.windows.is_some(),
            self.windows.as_ref().is_some_and(|pool| pool.exact),
            self.sampled,
            self.exact,
            row_budget,
        )
    }

    /// The lane `tag` holds.
    pub fn lane_of(&self, tag: u64) -> Result<usize> {
        self.lanes
            .iter()
            .position(|lane| lane.tag == Some(tag))
            .ok_or_else(|| format!("no engine lane holds request {tag}"))
    }

    fn resolve_lanes(&self, rows: &[(u64, u32, LanePick)]) -> Result<Vec<usize>> {
        let mut lanes = Vec::with_capacity(rows.len());
        for &(tag, ..) in rows {
            let lane = self.lane_of(tag)?;
            if lanes.contains(&lane) {
                return Err(format!("lane {lane} appears more than once in a step"));
            }
            lanes.push(lane);
        }
        Ok(lanes)
    }

    pub fn position(&self, lane: usize) -> usize {
        self.lanes[lane].position
    }

    /// Whether this staged lane store admits mixed prefill + AR decode lanes.
    pub fn admits_mixed(&self) -> bool {
        admits_mixed_flags(
            self.alloc,
            self.exact,
            self.windows.is_some(),
            self.head.is_some(),
            self.vocab.is_some(),
        )
    }

    fn commit(&mut self, lane: usize, committed: &[u32]) -> Result<()> {
        let seed = *committed.last().ok_or("a lane window committed no token")?;
        self.lanes[lane].position += committed.len();
        self.lanes[lane].seed = seed;
        Ok(())
    }

    fn free_count(&self) -> usize {
        self.lanes.iter().filter(|lane| lane.tag.is_none()).count()
    }

    fn park_lane_index(&self, tag: u64) -> std::result::Result<usize, LaneTransferError> {
        if self.lanes.iter().any(|lane| lane.tag == Some(tag)) {
            return Err(LaneTransferError::Refused(format!(
                "request {tag} already holds an engine lane"
            )));
        }
        self.lanes
            .iter()
            .position(|lane| lane.tag.is_none())
            .ok_or_else(|| LaneTransferError::Refused("no free engine lane".into()))
    }

    fn release(&mut self, tag: u64) {
        if let Some((slot, lane)) = self
            .lanes
            .iter_mut()
            .enumerate()
            .find(|(_, lane)| lane.tag == Some(tag))
        {
            *lane = Lane::default();
            if let Some(windows) = self.windows.as_mut() {
                windows.clear_last(slot);
            }
        }
    }

    /// The turn mark `tag`'s lane took at its park; `None` without one (a
    /// cold turn's mark is 0) or without the lane.
    fn rewind_mark(&self, tag: u64) -> Option<usize> {
        let mark = self.lanes[self.lane_of(tag).ok()?].mark;
        (mark > 0).then_some(mark)
    }

    /// Step `rows` once per lane. Resolve tags before dispatch and commit
    /// positions only after a complete result in input order.
    fn step(
        &mut self,
        rows: &[(u64, u32, LanePick)],
        run: impl FnOnce(&Self, &[usize]) -> Result<Vec<DecodeOut>>,
    ) -> Result<Vec<DecodeOut>> {
        let lanes = self.resolve_lanes(rows)?;
        let result = run(self, &lanes);
        let outs = match result {
            Ok(outs) if outs.len() == rows.len() => outs,
            failed => {
                if self.vocab.is_none() {
                    // A host forward may have written any of its rows before it failed.
                    for &lane in &lanes {
                        self.lanes[lane] = Lane::default();
                    }
                }
                return Err(failed
                    .err()
                    .unwrap_or_else(|| "wrong lane output count".into()));
            }
        };
        for &lane in &lanes {
            self.lanes[lane].position += 1;
        }
        Ok(outs)
    }

    /// Step `rows` once per lane together with a resident prompt epoch in one
    /// shared forward. Returns `Ok(None)` without mutating positions when the
    /// family or chunk declines mixed execution.
    #[allow(clippy::type_complexity)]
    fn step_with_prompt<F: LaneEpoch + ?Sized>(
        &mut self,
        family: &mut F,
        gpus: &mut Gpus,
        request: &MeshRequest,
        prompt: &[u32],
        limit: usize,
        rows: &[(u64, u32, LanePick)],
    ) -> Result<Option<((usize, Option<Vec<f32>>), Vec<DecodeOut>)>> {
        let lanes = self.resolve_lanes(rows)?;
        let Some((prompt_out, outs)) =
            family.run_mixed_step(self, gpus, request, prompt, limit, &lanes, rows)?
        else {
            return Ok(None);
        };
        if outs.len() != rows.len() {
            return Err("wrong mixed lane output count".into());
        }
        for &lane in &lanes {
            self.lanes[lane].position += 1;
        }
        Ok(Some((prompt_out, outs)))
    }

    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn mesh_step_with_prompt<F: MeshFamily + ?Sized>(
        &self,
        family: &mut F,
        gpus: &mut Gpus,
        request: &MeshRequest,
        prompt: &[u32],
        limit: usize,
        lanes: &[usize],
        rows: &[(u64, u32, LanePick)],
    ) -> Result<Option<((usize, Option<Vec<f32>>), Vec<DecodeOut>)>> {
        if !family.supports_mixed_prefill_lanes() || !self.admits_mixed() || rows.is_empty() {
            return Ok(None);
        }
        let Some(head) = self.head.as_ref() else {
            return Ok(None);
        };
        let Some(vocab) = self.vocab else {
            return Ok(None);
        };
        let start = family.position();
        let prefill_rows = family.next_prompt_rows(gpus, prompt, limit)?;
        let end = start
            .checked_add(prefill_rows)
            .filter(|&end| prefill_rows > 0 && end <= prompt.len())
            .ok_or_else(|| {
                format!("mixed prompt epoch of {prefill_rows} rows at {start} leaves the prompt")
            })?;
        if !family.admits_mixed_prompt_chunk(start, prefill_rows, prompt.len()) {
            return Ok(None);
        }
        let n = lanes.iter().copied().max().map_or(0, |l| l + 1);
        if n == 0 || n > 64 {
            return Ok(None);
        }
        let mut all_tokens = Vec::with_capacity(prefill_rows + n);
        all_tokens.extend_from_slice(&prompt[start..end]);
        all_tokens.resize(prefill_rows + n, 0);
        let mut positions = vec![0usize; n];
        let mut picks = vec![LanePick::Top1; n];
        let mut mask = 0u64;
        for (i, &lane) in lanes.iter().enumerate() {
            all_tokens[prefill_rows + lane] = rows[i].1;
            positions[lane] = self.lanes[lane].position;
            picks[lane] = rows[i].2;
            mask |= 1u64 << lane;
        }
        let want_top1 = rows.iter().any(|row| row.2 == LanePick::Top1);
        let want_logits = rows.iter().any(|row| row.2 != LanePick::Top1);
        let last = end == prompt.len();
        let prompt_head = last.then_some(EpochHead {
            logits: request.logits(),
            top1: None,
        });
        run_mixed_epoch(
            family,
            gpus,
            &all_tokens,
            start,
            prefill_rows,
            prompt_head,
            LaneRows {
                recipe: EpochRecipe::LaneRows,
                slots: &self.slots,
                capture: LaneCapture::Head {
                    output: EpochHead {
                        logits: &head.logits,
                        top1: want_top1.then_some(&head.top1),
                    },
                    picks: &picks,
                },
                positions: &positions,
                row_slot: None,
                active_mask: mask,
            },
        )?;
        let gpu = one_owner(gpus)?;
        let top1 = if want_top1 {
            let bytes = gpu
                .download_raw_bytes(&head.top1.try_sub_offset(0, n)?)
                .map_err(|e| format!("mixed lane argmax readback: {e:?}"))?;
            bytes
                .chunks_exact(4)
                .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect()
        } else {
            Vec::new()
        };
        let logits = if want_logits {
            gpu.download_f32(&head.logits.try_sub_offset(0, n * vocab)?)
                .map_err(|e| format!("mixed lane logits readback: {e:?}"))?
        } else {
            Vec::new()
        };
        let mut outs = Vec::with_capacity(rows.len());
        for (i, &lane) in lanes.iter().enumerate() {
            outs.push(match rows[i].2 {
                LanePick::Top1 => DecodeOut::Top1(top1[lane]),
                _ => DecodeOut::Logits(logits[lane * vocab..(lane + 1) * vocab].to_vec()),
            });
        }
        family.prompt_rows_done(gpus, prompt, end)?;
        let prompt_logits = if last {
            Some(request.read_logits(gpus)?)
        } else {
            None
        };
        Ok(Some(((end, prompt_logits), outs)))
    }

    fn lane_tile(
        &self,
        recipe: EpochRecipe,
        members: &[usize],
        lanes: &[usize],
        rows: &[(u64, u32, LanePick)],
        picks: &mut Vec<LanePick>,
    ) -> LaneTile {
        let padded =
            recipe == EpochRecipe::LaneRows && self.alloc.policy == LaneBackingPolicy::ArenaCopy;
        let (n, tile_rows): (usize, Vec<usize>) = if padded {
            let n = members.iter().map(|&i| lanes[i]).max().map_or(0, |l| l + 1);
            (n, members.iter().map(|&i| lanes[i]).collect())
        } else {
            (members.len(), (0..members.len()).collect())
        };
        let (mut tokens, mut positions, mut slots) = (vec![0u32; n], vec![0usize; n], vec![0; n]);
        let mut mask = 0u64;
        // Reuse the planner's buffer in tile order. Ignore masked rows.
        picks.resize(n, LanePick::Top1);
        for (&i, &row) in members.iter().zip(&tile_rows) {
            tokens[row] = rows[i].1;
            picks[row] = rows[i].2;
            positions[row] = self.lanes[lanes[i]].position;
            slots[row] = lanes[i];
            if row < 64 {
                mask |= 1 << row;
            }
        }
        LaneTile {
            padded,
            tile_rows,
            tokens,
            positions,
            slots,
            mask,
        }
    }

    fn mesh_step<F: MeshFamily + ?Sized>(
        &self,
        family: &mut F,
        gpus: &mut Gpus,
        lanes: &[usize],
        rows: &[(u64, u32, LanePick)],
    ) -> Result<Vec<DecodeOut>> {
        let head = self.head.as_ref().ok_or("window lanes have no AR head")?;
        let vocab = self
            .vocab
            .ok_or("mesh lane step has no device head vocabulary")?;
        let mut picks: Vec<LanePick> = rows.iter().map(|row| row.2).collect();
        let (shared, exact) = plan_step(
            self.alloc.policy,
            self.alloc.shared,
            self.exact,
            lanes,
            &picks,
        );
        let mut outs: Vec<Option<DecodeOut>> = rows.iter().map(|_| None).collect();
        for (recipe, members) in [
            (EpochRecipe::LaneRows, shared),
            (EpochRecipe::ExactLaneRows, exact),
        ] {
            if members.is_empty() {
                continue;
            }
            let LaneTile {
                padded,
                tile_rows,
                tokens,
                positions,
                slots,
                mask,
            } = self.lane_tile(recipe, &members, lanes, rows, &mut picks);
            let n = tokens.len();
            let want_top1 = members.iter().any(|&i| rows[i].2 == LanePick::Top1);
            let want_logits = members.iter().any(|&i| rows[i].2 != LanePick::Top1);
            run_lane_epoch(
                family,
                gpus,
                &tokens,
                LaneRows {
                    recipe,
                    slots: &self.slots,
                    capture: LaneCapture::Head {
                        output: EpochHead {
                            logits: &head.logits,
                            top1: want_top1.then_some(&head.top1),
                        },
                        picks: &picks,
                    },
                    positions: &positions,
                    row_slot: (!padded).then_some(slots.as_slice()),
                    active_mask: mask,
                },
            )?;
            let gpu = one_owner(gpus)?;
            let top1 = if want_top1 {
                let bytes = gpu
                    .download_raw_bytes(&head.top1.try_sub_offset(0, n)?)
                    .map_err(|e| format!("lane argmax readback: {e:?}"))?;
                bytes
                    .chunks_exact(4)
                    .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect()
            } else {
                Vec::new()
            };
            let logits = if want_logits {
                gpu.download_f32(&head.logits.try_sub_offset(0, n * vocab)?)
                    .map_err(|e| format!("lane logits readback: {e:?}"))?
            } else {
                Vec::new()
            };
            for (&i, &row) in members.iter().zip(&tile_rows) {
                outs[i] = Some(match picks[row] {
                    LanePick::Top1 => DecodeOut::Top1(top1[row]),
                    _ => DecodeOut::Logits(logits[row * vocab..(row + 1) * vocab].to_vec()),
                });
            }
        }
        Ok(outs.into_iter().flatten().collect())
    }
}

impl<F: MeshFamily + ?Sized> LaneEpoch for F {
    fn resident_position(&self) -> usize {
        self.position()
    }

    fn device_head_vocab(&self) -> Option<usize> {
        Some(self.vocab_size())
    }

    fn run_lane_step(
        &mut self,
        store: &LaneStore,
        gpus: &mut Gpus,
        lanes: &[usize],
        rows: &[(u64, u32, LanePick)],
    ) -> Result<Vec<DecodeOut>> {
        store.mesh_step(self, gpus, lanes, rows)
    }

    fn run_mixed_step(
        &mut self,
        store: &LaneStore,
        gpus: &mut Gpus,
        request: &MeshRequest,
        prompt: &[u32],
        limit: usize,
        lanes: &[usize],
        rows: &[(u64, u32, LanePick)],
    ) -> Result<Option<((usize, Option<Vec<f32>>), Vec<DecodeOut>)>> {
        store.mesh_step_with_prompt(self, gpus, request, prompt, limit, lanes, rows)
    }
}

/// The rows of one step: those of one shared epoch, then the rest (row
/// indices). The row-exact class (`exact`) never shares. Under
/// [`LaneBackingPolicy::ArenaCopy`] a shared epoch needs 2 rows in lanes 0
/// and 1 or 3 and more rows: a pair in a wider padded tile costs more than
/// two one-row epochs. halo 26B-A4B: 2 rows 36.6 ms vs 2 x 20.1 ms
/// (HIPF-545).
fn plan_step(
    policy: LaneBackingPolicy,
    shared_ok: bool,
    exact: LaneRowExact,
    lanes: &[usize],
    picks: &[LanePick],
) -> (Vec<usize>, Vec<usize>) {
    let (shared, rest): (Vec<usize>, Vec<usize>) =
        (0..lanes.len()).partition(|&i| !class_row_exact(exact, picks[i].class()));
    let tile_ok = match policy {
        LaneBackingPolicy::ArenaCopy => shared.len() > 2 || shared.iter().all(|&i| lanes[i] < 2),
        LaneBackingPolicy::CompactArenaCopy | LaneBackingPolicy::DescriptorSwap => true,
    };
    if shared_ok && shared.len() >= 2 && tile_ok {
        (shared, rest)
    } else {
        (Vec::new(), (0..lanes.len()).collect())
    }
}

fn one_owner(gpus: &mut Gpus) -> Result<&mut Gpu> {
    match gpus.devices.as_mut_slice() {
        [gpu] => Ok(gpu),
        _ => Err("engine lanes run on a one-owner mesh".into()),
    }
}

/// Run one lane epoch through the family's bindings on its one-owner mesh:
/// no split plan, the family's trunk runs once on owner 0. Load, request
/// and op id 0 name no runner request (the runner numbers from 1).
fn run_lane_epoch<F: MeshFamily + ?Sized>(
    family: &mut F,
    gpus: &mut Gpus,
    tokens: &[u32],
    lanes: LaneRows<'_>,
) -> Result<()> {
    let rows = tokens.len();
    let epoch = ForwardEpoch {
        mesh_epoch: gpus.mesh.epoch(),
        load_id: 0,
        request_id: 0,
        op_id: 0,
        route: MeshRoute::Decode,
        start_position: 0,
        actual_rows: rows,
        route_rows: rows,
        policy_id: family.policy_id(),
    };
    let gpu = one_owner(gpus)?;
    let input = EpochInput {
        tokens,
        route: MeshRoute::Decode,
        route_rows: rows,
        head: None,
        device_token: None,
        edge_epochs: Vec::new(),
        lanes: Some(lanes),
    };
    family.with_bindings(input, &mut |bindings| {
        bindings.prepare_epoch(&epoch)?;
        bindings.run_ops(0, gpu, &epoch, &[])
    })
}

/// Run one mixed prefill + AR lanes epoch through the family's bindings on its
/// one-owner mesh: `tokens[..prefill_rows]` prefill the resident state from
/// `start_position`, and `tokens[prefill_rows..]` step the lanes in `lanes`.
fn run_mixed_epoch<F: MeshFamily + ?Sized>(
    family: &mut F,
    gpus: &mut Gpus,
    tokens: &[u32],
    start_position: usize,
    prefill_rows: usize,
    prompt_head: Option<EpochHead<'_>>,
    lanes: LaneRows<'_>,
) -> Result<()> {
    let epoch = ForwardEpoch {
        mesh_epoch: gpus.mesh.epoch(),
        load_id: 0,
        request_id: 0,
        op_id: 0,
        route: MeshRoute::Prefill,
        start_position,
        actual_rows: prefill_rows,
        route_rows: prefill_rows,
        policy_id: family.policy_id(),
    };
    let gpu = one_owner(gpus)?;
    let input = EpochInput {
        tokens,
        route: MeshRoute::Prefill,
        route_rows: prefill_rows,
        head: prompt_head,
        device_token: None,
        edge_epochs: Vec::new(),
        lanes: Some(lanes),
    };
    family.with_bindings(input, &mut |bindings| {
        bindings.prepare_epoch(&epoch)?;
        bindings.run_ops(0, gpu, &epoch, &[])?;
        bindings.apply_rank_marks(0, &epoch)
    })
}

/// The free lane `tag` parks into, once the resident state sits after its
/// `position` committed rows and the lane holds those rows and the up to
/// `remaining` decode rows that follow. A drafter that alone tracks the
/// resident's rows checks them in its `park`
/// ([`LaneStateFamily::window_park_position`]).
fn park_index<F: LaneStateFamily + ?Sized>(
    family: &F,
    tag: u64,
    position: usize,
    window: bool,
    remaining: usize,
) -> std::result::Result<usize, LaneTransferError> {
    let resident_position = if window {
        family.window_park_position()
    } else {
        Some(family.resident_position())
    };
    if let Some(at) = resident_position.filter(|&at| at != position) {
        return Err(LaneTransferError::Refused(format!(
            "park: the resident state sits at {at}, not after its {position} tokens"
        )));
    }
    let store = family.lane_store().ok_or("no engine lanes staged")?;
    let cap = store.slots.lane_capacity;
    if position.saturating_add(remaining) > cap {
        return Err(LaneTransferError::Refused(format!(
            "park: {position} rows + {remaining} remaining exceed lane capacity {cap}"
        )));
    }
    store.park_lane_index(tag)
}

/// Move the resident state after `prompt` and `ran` into a free lane as `tag`,
/// with `seed` its next row, the first of up to `remaining` decode rows.
#[allow(clippy::too_many_arguments)]
fn park_lane<F: LaneStateFamily + ?Sized>(
    family: &mut F,
    gpus: &mut Gpus,
    tag: u64,
    prompt: &[u32],
    ran: &[u32],
    seed: u32,
    remaining: usize,
    window: Option<(&mut dyn Speculator, &[u32])>,
) -> std::result::Result<(), LaneTransferError> {
    let position = prompt.len().checked_add(ran.len()).ok_or_else(|| {
        LaneTransferError::Refused("park: token count overflows lane position".into())
    })?;
    // The transfer resets the resident state, its turn start included.
    let mark = family.turn_start();
    let lane = park_index(family, tag, position, window.is_some(), remaining)?;
    if let Some((spec, emitted)) = window {
        let pool = family
            .lane_store_mut()
            .as_mut()
            .and_then(|s| s.windows.as_mut())
            .ok_or("these lanes run no windows")?;
        let fork = &mut pool.drafters[lane];
        fork.park(one_owner(gpus)?, spec, emitted, position)?;
        let rows = position + usize::from(fork.cached_seed());
        if let Err(error) = family.transfer_to_lane(gpus, lane, rows, prompt, ran) {
            return Err(refuse_park(error, || {
                let pool = family
                    .lane_store_mut()
                    .as_mut()
                    .and_then(|s| s.windows.as_mut())
                    .ok_or("lost window state during park")?;
                pool.drafters[lane].unpark(one_owner(gpus)?, spec)
            }));
        }
    } else {
        family.transfer_to_lane(gpus, lane, position, prompt, ran)?;
    }
    let store = family.lane_store_mut().as_mut().ok_or_else(|| {
        LaneTransferError::Transferred("engine lane store disappeared after transfer".into())
    })?;
    store.lanes[lane] = Lane {
        tag: Some(tag),
        position,
        seed,
        mark,
    };
    if let Some(windows) = store.windows.as_mut() {
        windows.clear_last(lane);
    }
    Ok(())
}

/// A refused row move leaves the request resident, so its window state goes
/// back to the resident drafter. A failed `unpark` leaves that state in the
/// lane: the owners changed, so the park reports `Transferred`.
fn refuse_park(error: LaneTransferError, unpark: impl FnOnce() -> Result<()>) -> LaneTransferError {
    match unpark() {
        Ok(()) => error,
        Err(lost) => LaneTransferError::Transferred(format!("{error}; window rollback: {lost}")),
    }
}

impl<F: LaneStateFamily> MeshLanes for F {
    fn direct_lanes(&self) -> bool {
        self.direct_slots().is_some()
    }

    fn release_direct(&mut self, gpus: &mut Gpus, tag: u64) -> Result<()> {
        if self.direct_lanes() {
            return self.direct_reset(gpus, tag);
        }
        self.free_lane(tag);
        Ok(())
    }

    fn lane_capacity(&self) -> usize {
        if let Some(slots) = self.direct_slots() {
            return slots.capacity();
        }
        self.lane_store().map_or(0, LaneStore::capacity)
    }

    fn free_lanes(&self) -> usize {
        if let Some(slots) = self.direct_slots() {
            return slots.free_count();
        }
        self.lane_store().map_or(0, LaneStore::free_count)
    }

    /// One epoch steps every decoding lane.
    fn lane_rows(&self) -> usize {
        self.lane_capacity()
    }

    fn park(
        &mut self,
        gpus: &mut Gpus,
        tag: u64,
        prompt: &[u32],
        ran: &[u32],
        seed: u32,
        remaining: usize,
    ) -> std::result::Result<(), LaneTransferError> {
        park_lane(self, gpus, tag, prompt, ran, seed, remaining, None)
    }

    fn joint_prompt_rows(&self, _gpus: &Gpus) -> usize {
        let Some(store) = self.lane_store() else {
            return 0;
        };
        if !store.alloc.shared || store.exact != LaneRowExact::Off {
            return 0;
        }
        if let Some(windows) = store.windows.as_ref() {
            if !windows.supports_joint_prefill() {
                return 0;
            }
        }
        LaneStateFamily::joint_prompt_rows(self)
    }

    fn prefers_lane_prefill(&self) -> bool {
        LaneStateFamily::prefers_lane_prefill(self)
    }

    fn prefill_joint(
        &mut self,
        gpus: &mut Gpus,
        prompts: &[(u64, &[u32], usize)],
    ) -> std::result::Result<Vec<DecodeOut>, LaneTransferError> {
        if prompts.is_empty() {
            return Err(LaneTransferError::Refused("no prompts to prefill".into()));
        }
        if self.direct_lanes() {
            return self.direct_prefill(gpus, prompts);
        }
        let max_rows = MeshLanes::joint_prompt_rows(self, gpus);
        if max_rows == 0 {
            return Err(LaneTransferError::Refused(
                "these lanes take no joint prompt".into(),
            ));
        }
        let mut store = self
            .lane_store_mut()
            .take()
            .ok_or_else(|| LaneTransferError::Refused("no engine lanes staged".into()))?;
        let cap = store.slots.lane_capacity;
        let mut chosen: Vec<usize> = Vec::with_capacity(prompts.len());
        let mut refusal: Option<String> = None;
        let mut seen_tags: Vec<u64> = Vec::with_capacity(prompts.len());
        for &(tag, prompt, remaining) in prompts {
            if prompt.is_empty() || prompt.len() > max_rows {
                refusal = Some(format!(
                    "joint prompt length {} outside 1..={max_rows}",
                    prompt.len()
                ));
                break;
            }
            if prompt.len().saturating_add(remaining) > cap {
                refusal = Some(format!(
                    "joint prompt {} + remaining {remaining} exceeds lane capacity {cap}",
                    prompt.len()
                ));
                break;
            }
            if seen_tags.contains(&tag) || store.lanes.iter().any(|l| l.tag == Some(tag)) {
                refusal = Some(format!("lane tag {tag} is already live"));
                break;
            }
            seen_tags.push(tag);
        }
        if refusal.is_none() {
            for (slot, lane) in store.lanes.iter().enumerate() {
                if lane.tag.is_none() {
                    chosen.push(slot);
                    if chosen.len() == prompts.len() {
                        break;
                    }
                }
            }
            if chosen.len() < prompts.len() {
                refusal = Some(format!(
                    "need {} free lanes, have {}",
                    prompts.len(),
                    chosen.len()
                ));
            }
        }
        if let Some(reason) = refusal {
            *self.lane_store_mut() = Some(store);
            return Err(LaneTransferError::Refused(reason));
        }
        let top1 = store.windows.is_some();
        let slot_prompts: Vec<(usize, &[u32])> = chosen
            .iter()
            .zip(prompts.iter())
            .map(|(&slot, &(_, prompt, _))| (slot, prompt))
            .collect();
        let result = (|| -> std::result::Result<Vec<DecodeOut>, LaneTransferError> {
            let gpu = one_owner(gpus).map_err(LaneTransferError::Refused)?;
            let outs = self.prefill_joint_lanes(gpu, &store.slots, &slot_prompts, top1)?;
            if outs.len() != prompts.len() {
                return Err(LaneTransferError::Transferred(format!(
                    "joint prefill returned {} outputs for {} prompts",
                    outs.len(),
                    prompts.len()
                )));
            }
            for ((&slot, &(tag, prompt, _)), out) in
                chosen.iter().zip(prompts.iter()).zip(outs.iter())
            {
                let seed = if let Some(windows) = store.windows.as_mut() {
                    let DecodeOut::Top1(tok) = *out else {
                        return Err(LaneTransferError::Transferred(
                            "window joint prefill must return DecodeOut::Top1".into(),
                        ));
                    };
                    windows.drafters[slot]
                        .seed_prompt(prompt, tok)
                        .map_err(LaneTransferError::Transferred)?;
                    windows.clear_last(slot);
                    tok
                } else {
                    0
                };
                store.lanes[slot] = Lane {
                    tag: Some(tag),
                    position: prompt.len(),
                    seed,
                    mark: 0,
                };
            }
            Ok(outs)
        })();
        *self.lane_store_mut() = Some(store);
        result
    }

    fn unpark(
        &mut self,
        gpus: &mut Gpus,
        tag: u64,
        tokens: &[u32],
        drafter: Option<&mut dyn Speculator>,
    ) -> std::result::Result<(), LaneTransferError> {
        let lane = self
            .lane_store()
            .ok_or("no engine lanes staged")?
            .lane_of(tag)?;
        if !LaneStateFamily::keeps_records(self) {
            return Err(LaneTransferError::Refused(format!(
                "lane {tag} is not a conversation record"
            )));
        }
        self.transfer_to_resident(gpus, lane, tokens, drafter)?;
        let store = self.lane_store_mut().as_mut().ok_or_else(|| {
            LaneTransferError::Transferred("engine lane store disappeared after transfer".into())
        })?;
        store.release(tag);
        Ok(())
    }

    fn step_lanes(
        &mut self,
        gpus: &mut Gpus,
        rows: &[(u64, u32, LanePick)],
    ) -> Result<Vec<DecodeOut>> {
        if self.direct_lanes() {
            return self.direct_step(gpus, rows);
        }
        // The family's bindings borrow it whole: the store steps outside it.
        let mut store = self
            .lane_store_mut()
            .take()
            .ok_or("no engine lanes staged")?;
        let outs = store.step(rows, |store, lanes| {
            self.run_lane_step(store, gpus, lanes, rows)
        });
        *self.lane_store_mut() = Some(store);
        outs
    }

    fn admits_mixed(&self) -> bool {
        self.lane_store().is_some_and(LaneStore::admits_mixed)
    }

    fn step_lanes_with_prompt(
        &mut self,
        gpus: &mut Gpus,
        request: &MeshRequest,
        prompt: &[u32],
        limit: usize,
        rows: &[(u64, u32, LanePick)],
    ) -> Result<Option<((usize, Option<Vec<f32>>), Vec<DecodeOut>)>> {
        let mut store = self
            .lane_store_mut()
            .take()
            .ok_or("no engine lanes staged")?;
        let out = store.step_with_prompt(self, gpus, request, prompt, limit, rows);
        *self.lane_store_mut() = Some(store);
        out
    }

    fn free_lane(&mut self, tag: u64) {
        if let Some(store) = self.lane_store_mut() {
            store.release(tag);
        }
    }

    fn keeps_records(&self) -> bool {
        !self.direct_lanes() && LaneStateFamily::keeps_records(self)
    }

    fn rewind_point(&self, tag: u64) -> Option<usize> {
        self.lane_store()?.rewind_mark(tag)
    }

    fn mark_for(&self, ran: &[u32]) -> Option<usize> {
        crate::mesh_family::dense_turn_mark(self.turn_start(), ran)
    }

    fn windows(&self) -> bool {
        self.lane_store()
            .is_some_and(|store| store.windows.is_some())
    }

    /// All forks of one drafter decline the same requests.
    fn windows_take(&self, config: &crate::spec::SpecRequestConfig) -> bool {
        self.lane_store()
            .and_then(|store| store.windows.as_ref())
            .and_then(|pool| pool.drafters.first())
            .is_some_and(|fork| fork.takes(config))
    }

    /// The request's window state moves with it; its seed (the last emitted
    /// token) is not in the state yet.
    fn park_window(
        &mut self,
        gpus: &mut Gpus,
        tag: u64,
        prompt: &[u32],
        emitted: &[u32],
        drafter: &mut dyn Speculator,
        remaining: usize,
        _request_class: RequestClass,
    ) -> std::result::Result<(), LaneTransferError> {
        let (&seed, ran) = emitted
            .split_last()
            .ok_or("a window lane parks with its seed")?;
        park_lane(
            self,
            gpus,
            tag,
            prompt,
            ran,
            seed,
            remaining,
            Some((drafter, emitted)),
        )
    }

    fn step_windows(&mut self, gpus: &mut Gpus, rows: &[(u64, usize)]) -> Result<Vec<LaneWindow>> {
        let mut store = self
            .lane_store_mut()
            .take()
            .ok_or("no engine lanes staged")?;
        let result = store.step_windows(self, gpus, rows);
        *self.lane_store_mut() = Some(store);
        result
    }

    fn trim_window(&mut self, gpus: &mut Gpus, tag: u64, kept: usize) -> Result<()> {
        let mut store = self
            .lane_store_mut()
            .take()
            .ok_or("no engine lanes staged")?;
        let result = store.trim_window(self, gpus, tag, kept);
        *self.lane_store_mut() = Some(store);
        result
    }
}

fn admits_mixed_flags(
    alloc: LaneAlloc,
    exact: LaneRowExact,
    has_windows: bool,
    has_head: bool,
    has_vocab: bool,
) -> bool {
    alloc.shared
        && exact == LaneRowExact::Off
        && alloc.policy == LaneBackingPolicy::ArenaCopy
        && !has_windows
        && has_head
        && has_vocab
}

#[cfg(test)]
mod tests {
    use super::{
        lane_rows_exact, plan_step, Lane, LaneAlloc, LaneBackingPolicy, LaneSlots, LaneStore,
        LaneTransferError,
    };
    use crate::mesh_family::LanePick::{GreedyLogits, SampledLogits, SeededLogits, Top1};
    use hipfire_config::LaneRowExact::{Greedy, GreedySeeded, Off};
    use LaneBackingPolicy::{ArenaCopy, DescriptorSwap};

    #[test]
    fn direct_slots_reserve_atomically_and_resolve_sparse_epochs_in_request_order() {
        let mut slots = super::DirectSlots::new(3, 5);
        let prompt = &[1, 2][..];
        assert!(slots.reserve(&[(1, prompt, 3), (2, prompt, 4)]).is_err());
        assert!(slots.reserve(&[(1, prompt, 3), (1, prompt, 2)]).is_err());
        assert_eq!(
            slots
                .reserve(&[(1, prompt, 3), (2, prompt, 1), (3, prompt, 2)])
                .unwrap(),
            [0, 1, 2]
        );
        assert_eq!(slots.release(2), Some(1));
        assert!(slots.resolve(&[(2, 1, Top1)]).is_err());
        assert!(slots.resolve(&[(1, 1, Top1), (1, 2, Top1)]).is_err());
        assert_eq!(
            slots.resolve(&[(3, 1, Top1), (1, 2, Top1)]).unwrap(),
            [2, 0]
        );
        assert_eq!(slots.reserve(&[(4, prompt, 2)]).unwrap(), [1]);
    }

    fn store_with_tags(tags: &[Option<u64>]) -> LaneStore {
        LaneStore {
            lanes: tags
                .iter()
                .map(|&tag| Lane {
                    tag,
                    position: 0,
                    seed: 0,
                    mark: 0,
                })
                .collect(),
            alloc: LaneAlloc {
                policy: DescriptorSwap,
                shared: true,
            },
            slots: LaneSlots {
                arenas: Vec::new(),
                lane_capacity: 0,
            },
            sampled: false,
            exact: Off,
            vocab: None,
            head: None,
            windows: None,
        }
    }

    #[test]
    fn stage_releases_views_before_bases_and_publishes_only_complete_stores() {
        use super::HeadBuffer::{Argmax, Logits};
        for (windows, failure, expected) in [
            (false, Some(Logits), &["views", "bases"][..]),
            (false, Some(Argmax), &["logits", "views", "bases"]),
            (true, None, &[]),
            (false, None, &[]),
        ] {
            let mut releases = Vec::new();
            let mut allocations = 0;
            let mut published = None;
            let result = super::finish_stage(
                &mut releases,
                windows,
                |_, buffer| {
                    allocations += 1;
                    if Some(buffer) == failure {
                        Err("out of memory")
                    } else {
                        Ok(buffer)
                    }
                },
                |log, buffer| {
                    assert!(buffer == Logits);
                    log.push("logits");
                },
                |log| log.push("views"),
                |log| log.push("bases"),
                |_, head| {
                    if let Some(head) = &head {
                        assert!(head.logits == Logits && head.top1 == Argmax);
                    }
                    published = Some(head.is_some());
                },
            );
            assert_eq!(releases, expected);
            assert_eq!(result.is_err(), failure.is_some());
            assert_eq!(published, failure.is_none().then_some(!windows));
            if windows {
                assert_eq!(allocations, 0);
            }
        }
    }

    #[test]
    fn host_head_requires_shared_descriptor_lanes_with_exact_off() {
        let alloc = LaneAlloc {
            policy: DescriptorSwap,
            shared: true,
        };
        assert!(super::supports_host_head(alloc, Off));
        assert!(!super::supports_host_head(
            LaneAlloc {
                policy: ArenaCopy,
                ..alloc
            },
            Off
        ));
        assert!(!super::supports_host_head(
            LaneAlloc {
                shared: false,
                ..alloc
            },
            Off
        ));
        assert!(!super::supports_host_head(alloc, Greedy));
    }

    #[test]
    fn lane_steps_reject_duplicate_rows_and_parks_reject_duplicate_tags() {
        let store = store_with_tags(&[Some(7), None]);
        assert!(store
            .resolve_lanes(&[(7, 11, Top1), (7, 12, Top1)])
            .is_err());
        assert!(matches!(
            store.park_lane_index(7),
            Err(LaneTransferError::Refused(_))
        ));
    }

    /// A lane rewinds to the turn start it took at its park; a cold turn
    /// (mark 0), a released lane and an unknown tag have no rewind point.
    #[test]
    fn a_lane_rewinds_to_its_parked_turn_start_only() {
        let mut store = store_with_tags(&[Some(7), Some(8)]);
        store.lanes[0].mark = 3;
        assert_eq!(store.rewind_mark(7), Some(3));
        assert_eq!(store.rewind_mark(8), None, "cold turn");
        assert_eq!(store.rewind_mark(9), None, "unknown tag");
        store.release(7);
        assert_eq!(store.lanes[0].mark, 0);
        assert_eq!(store.rewind_mark(7), None, "released lane");
    }

    /// The `beta` Gemma 4 tile rule (HIPF-545, HIPF-1007 S4): sparse pairs
    /// and lone rows step one row each on the arena; descriptor lanes have
    /// no padded tile.
    #[test]
    fn arena_tiles_skip_sparse_pairs() {
        let picks = [Top1; 4];
        let plan =
            |policy, lanes: &[usize]| plan_step(policy, true, Off, lanes, &picks[..lanes.len()]);
        assert_eq!(plan(ArenaCopy, &[0, 1]), (vec![0, 1], vec![]));
        assert_eq!(
            plan(ArenaCopy, &[0, 2]),
            (vec![], vec![0, 1]),
            "pair in a 3-row tile"
        );
        assert_eq!(
            plan(ArenaCopy, &[3, 0, 2]),
            (vec![0, 1, 2], vec![]),
            "sparse triple"
        );
        assert_eq!(plan(ArenaCopy, &[2]), (vec![], vec![0]), "lone row");
        assert_eq!(plan(DescriptorSwap, &[0, 2]), (vec![0, 1], vec![]));
        let compact = LaneBackingPolicy::CompactArenaCopy;
        assert_eq!(plan(compact, &[3, 0]), (vec![0, 1], vec![]));
        assert_eq!(
            plan_step(compact, true, Greedy, &[3, 0], &picks[..2]),
            (vec![], vec![0, 1])
        );
        assert_eq!(
            plan_step(ArenaCopy, false, Off, &[0, 1, 2], &picks[..3]),
            (vec![], vec![0, 1, 2]),
            "no shared epochs on this load"
        );
    }

    #[test]
    fn compact_plans_preserve_sparse_lane_order_positions_and_exact_picks() {
        for (first, second) in [(1, 3), (3, 1)] {
            let mut store = store_with_tags(&[Some(90), Some(10), Some(80), Some(30)]);
            store.alloc.policy = LaneBackingPolicy::CompactArenaCopy;
            let positions = [44, 7, 31, 19];
            for (lane, position) in store.lanes.iter_mut().zip(positions) {
                lane.position = position;
            }
            let rows = [
                (first as u64 * 10, 11, SeededLogits),
                (second as u64 * 10, 12, SampledLogits),
            ];
            store
                .step(&rows, |store, lanes| {
                    assert_eq!(lanes, [first, second]);
                    let plan_picks = [SeededLogits, SampledLogits];
                    let plan = |mode| {
                        plan_step(
                            store.alloc.policy,
                            store.alloc.shared,
                            mode,
                            lanes,
                            &plan_picks,
                        )
                    };
                    let (shared, exact) = plan(Off);
                    assert_eq!(shared, [0, 1]);
                    assert!(exact.is_empty());
                    assert_eq!(plan(Greedy), (vec![0, 1], vec![]));
                    assert_eq!(plan(GreedySeeded), (vec![], vec![0, 1]));
                    let mut picks = vec![Top1; rows.len()];
                    let tile = store.lane_tile(
                        super::EpochRecipe::LaneRows,
                        &shared,
                        lanes,
                        &rows,
                        &mut picks,
                    );
                    assert!(!tile.padded);
                    assert_eq!(tile.slots, [first, second]);
                    assert_eq!(tile.positions, [positions[first], positions[second]]);
                    assert_eq!(tile.tokens, [11, 12]);
                    assert_eq!(tile.mask, 0b11);
                    assert!(picks == plan_picks);
                    Ok(tile
                        .tokens
                        .into_iter()
                        .map(super::DecodeOut::Top1)
                        .collect())
                })
                .unwrap();
            assert_eq!(
                store
                    .lanes
                    .iter()
                    .map(|l| (l.tag, l.position))
                    .collect::<Vec<_>>(),
                [
                    (Some(90), 44),
                    (Some(10), 8),
                    (Some(80), 31),
                    (Some(30), 20)
                ]
            );
        }
    }

    #[test]
    fn arena_tiles_overwrite_reused_top1_pick_for_sparse_live_lanes() {
        let mut store = store_with_tags(&[Some(10), None, Some(12), Some(13)]);
        store.alloc.policy = ArenaCopy;
        let lanes = [0, 2, 3];
        let rows = [
            (10, 11, SeededLogits),
            (12, 22, Top1),
            (13, 33, SampledLogits),
        ];
        let mut picks = vec![SeededLogits, Top1, SampledLogits];

        store.lane_tile(
            super::EpochRecipe::LaneRows,
            &[0, 1, 2],
            &lanes,
            &rows,
            &mut picks,
        );

        assert!(picks[0] == SeededLogits && picks[2] == Top1 && picks[3] == SampledLogits);
    }

    #[test]
    fn arena_tiles_preserve_sparse_rows_and_pick_modes() {
        let mut store = store_with_tags(&[Some(10), None, Some(12), Some(13)]);
        store.alloc.policy = ArenaCopy;
        let lanes = [0, 2, 3];
        let rows = [
            (10, 11, Top1),
            (12, 22, SeededLogits),
            (13, 33, SampledLogits),
        ];
        for (lane, position) in store.lanes.iter_mut().zip([44, 7, 31, 19]) {
            lane.position = position;
        }

        let picks = [Top1, SeededLogits, SampledLogits];
        let (shared, exact) = plan_step(ArenaCopy, true, Off, &lanes, &picks);
        assert_eq!(shared, [0, 1, 2]);
        assert!(exact.is_empty());

        let mut tile_picks = vec![Top1; rows.len()];
        let tile = store.lane_tile(
            super::EpochRecipe::LaneRows,
            &shared,
            &lanes,
            &rows,
            &mut tile_picks,
        );
        assert!(tile.padded);
        assert_eq!(tile.tile_rows, [0, 2, 3]);
        assert_eq!(tile.tokens, [11, 0, 22, 33]);
        assert_eq!(tile.positions, [44, 0, 31, 19]);
        assert_eq!(tile.slots, [0, 0, 2, 3]);
        assert_eq!(tile.mask, 0b1101);
        assert!(tile_picks == [Top1, Top1, SeededLogits, SampledLogits]);

        let exact_tile = store.lane_tile(
            super::EpochRecipe::ExactLaneRows,
            &[1],
            &lanes,
            &rows,
            &mut tile_picks,
        );
        assert!(!exact_tile.padded);
        assert_eq!(exact_tile.tile_rows, [0]);
        assert_eq!(exact_tile.tokens, [22]);
        assert_eq!(exact_tile.positions, [31]);
        assert_eq!(exact_tile.slots, [2]);
        assert_eq!(exact_tile.mask, 0b1);
        assert!(tile_picks == [SeededLogits]);
    }

    /// `serve.batch_exact` keeps its class on the one-row program; the rest
    /// still share, so a sampled pair next to greedy rows shares under
    /// `greedy`.
    #[test]
    fn exact_rows_never_share() {
        // The sampled rows sit in lanes 0 and 1, a dense pair.
        let lanes = [2, 0, 1];
        let picks = [Top1, SeededLogits, SeededLogits];
        assert_eq!(
            plan_step(ArenaCopy, true, Off, &lanes, &picks),
            (vec![0, 1, 2], vec![])
        );
        assert_eq!(
            plan_step(ArenaCopy, true, Greedy, &lanes, &picks),
            (vec![1, 2], vec![0])
        );
        assert_eq!(
            plan_step(ArenaCopy, true, GreedySeeded, &lanes, &picks),
            (vec![], vec![0, 1, 2])
        );
        assert_eq!(
            plan_step(
                ArenaCopy,
                true,
                GreedySeeded,
                &lanes,
                &[SeededLogits, SampledLogits, SampledLogits]
            ),
            (vec![1, 2], vec![0])
        );
        let picks = [GreedyLogits, SampledLogits, Top1];
        assert_eq!(
            plan_step(ArenaCopy, true, Greedy, &lanes, &picks),
            (vec![], vec![0, 1, 2]),
            "one shared row steps alone"
        );
    }

    #[test]
    fn admits_mixed_requires_shared_arena_ar_off_exact_with_head_and_vocab() {
        let base = LaneAlloc {
            policy: ArenaCopy,
            shared: true,
        };
        assert!(super::admits_mixed_flags(base, Off, false, true, true));
        assert!(!super::admits_mixed_flags(
            LaneAlloc {
                shared: false,
                ..base
            },
            Off,
            false,
            true,
            true
        ));
        assert!(!super::admits_mixed_flags(
            LaneAlloc {
                policy: DescriptorSwap,
                ..base
            },
            Off,
            false,
            true,
            true
        ));
        assert!(!super::admits_mixed_flags(base, Greedy, false, true, true));
        assert!(!super::admits_mixed_flags(
            base,
            GreedySeeded,
            false,
            true,
            true
        ));
        assert!(!super::admits_mixed_flags(base, Off, true, true, true));
        assert!(!super::admits_mixed_flags(base, Off, false, false, true));
        assert!(!super::admits_mixed_flags(base, Off, false, true, false));
    }

    #[test]
    fn a_single_row_budget_never_shares_decode_or_verify() {
        for windows in [false, true] {
            let ack = lane_rows_exact(true, windows, false, true, Off, 1);
            assert!(ack.exact && ack.exact_greedy);
            let ack = lane_rows_exact(true, windows, false, true, Off, 2);
            assert!(!ack.exact && !ack.exact_greedy);
        }
    }

    /// Windows whose shared verify equals each lane's singleton verify stay
    /// exact at every row count; their lanes decode no AR rows.
    #[test]
    fn exact_window_verify_acknowledges_shared_windows_exact() {
        for rows in [1, 2, 64] {
            let ack = lane_rows_exact(true, true, true, true, Off, rows);
            assert!(ack.exact && ack.exact_greedy, "{rows} rows");
        }
    }

    /// A refused park always hands the window state back; only a failed
    /// hand-back changes the owners.
    #[test]
    fn a_failed_window_rollback_reports_the_park_transferred() {
        use crate::mesh_family::LaneTransferError::{Refused, Transferred};
        let mut unparks = 0;
        let kept = super::refuse_park(Refused("no room".into()), || {
            unparks += 1;
            Ok(())
        });
        assert!(matches!(kept, Refused(m) if m == "no room"));
        let lost = super::refuse_park(Refused("no room".into()), || {
            unparks += 1;
            Err("copy failed".into())
        });
        assert!(
            matches!(&lost, Transferred(m) if m.contains("no room") && m.contains("copy failed"))
        );
        assert_eq!(unparks, 2);
    }

    /// Halo-only test for `park_lane` rollback on a real one-device `Gpus`
    /// (HIPF-1547, HIPF-1519 S2):
    /// 1. When `transfer_to_lane` refuses and `NgramLane::unpark` succeeds,
    ///    `park_window` returns `Refused`, the lane stays free, and the
    ///    resident `NgramDrafter` gets its state back (kills W2c).
    ///    1b. When the committed rows plus `remaining` exceed the lane
    ///    capacity, `park` and `park_window` refuse before the transfer
    ///    (kills P4 and P5).
    ///    1c. When the committed rows plus `remaining` fill the lane exactly,
    ///    both parks reach the transfer (kills P10, P11 and P13).
    /// 2. When the rollback `unpark` fails, `park_window` returns
    ///    `Transferred` with both messages (kills C3 and W2c).
    ///
    /// Run with `halo-gpu-run --class short`:
    ///   cargo test -p hipfire-runtime --lib park_lane_rolls_back_window_drafter -- --ignored
    #[test]
    #[ignore = "needs a real GPU; run with halo-gpu-run --class short"]
    fn park_lane_rolls_back_window_drafter_and_reports_rollback_failure() {
        use super::{stage_lanes, LaneDrafter, LaneEpoch, LaneStateFamily, WindowCapture};
        use crate::batch_exact::RequestClass;
        use crate::mesh_family::{DecodeOut, LanePick, LaneRows, LaneWindow, MeshLanes};
        use crate::multi_gpu::executor::Result;
        use crate::multi_gpu::Gpus;
        use crate::spec::{SpecTarget, Speculator};
        use crate::spec_ngram::{BlockDrafter, ChainSpeculator, NgramDrafter};
        use hipfire_config::LaneRowExact;
        use rdna_compute::{Gpu, GpuTensor};

        struct FailingUnparkDrafter;

        impl LaneDrafter for FailingUnparkDrafter {
            fn park(
                &mut self,
                _gpu: &mut Gpu,
                _from: &mut dyn Speculator,
                _emitted: &[u32],
                _position: usize,
            ) -> Result<()> {
                unreachable!("park is not called on the rollback stub")
            }

            fn unpark(&mut self, _gpu: &mut Gpu, _to: &mut dyn Speculator) -> Result<()> {
                Err("rollback copy failed".into())
            }

            fn capture(&self) -> WindowCapture {
                WindowCapture::Picks
            }

            fn max_drafts(&self) -> usize {
                0
            }

            fn draft(
                &mut self,
                _gpu: &mut Gpu,
                _target: &mut dyn SpecTarget,
                _position: usize,
                _seed: u32,
                _k: usize,
            ) -> Result<Vec<u32>> {
                unreachable!("draft is not called during park")
            }

            fn singleton(
                &mut self,
                _gpu: &mut Gpu,
                _target: &mut dyn SpecTarget,
                _position: usize,
                _seed: u32,
                _k: usize,
            ) -> Result<LaneWindow> {
                unreachable!("singleton is not called during park")
            }

            fn commit(
                &mut self,
                _gpu: &mut Gpu,
                _committed: &[u32],
                _block_len: usize,
                _hidden: Option<&GpuTensor>,
            ) -> Result<()> {
                unreachable!("commit is not called during park")
            }
        }

        struct RefusingLaneFamily {
            store: Option<LaneStore>,
            position: usize,
            fail_unpark: bool,
        }

        impl LaneEpoch for RefusingLaneFamily {
            fn resident_position(&self) -> usize {
                self.position
            }

            fn device_head_vocab(&self) -> Option<usize> {
                Some(4)
            }

            fn run_lane_step(
                &mut self,
                _store: &LaneStore,
                _gpus: &mut Gpus,
                _lanes: &[usize],
                _rows: &[(u64, u32, LanePick)],
            ) -> Result<Vec<DecodeOut>> {
                unreachable!("run_lane_step is not called during park")
            }
        }

        impl LaneStateFamily for RefusingLaneFamily {
            fn lane_slots(&self, _gpu: &mut Gpu, _n: usize) -> Result<LaneSlots> {
                Ok(LaneSlots {
                    arenas: Vec::new(),
                    lane_capacity: 64,
                })
            }

            fn alloc_lane_state(
                &mut self,
                _gpu: &mut Gpu,
                _n: usize,
                _slots: &LaneSlots,
                _exact: LaneRowExact,
            ) -> Result<LaneAlloc> {
                Ok(LaneAlloc {
                    policy: DescriptorSwap,
                    shared: false,
                })
            }

            fn free_lane_state(&mut self, _gpu: &mut Gpu) {}

            fn lane_store(&self) -> Option<&LaneStore> {
                self.store.as_ref()
            }

            fn lane_store_mut(&mut self) -> &mut Option<LaneStore> {
                &mut self.store
            }

            fn transfer_to_lane(
                &mut self,
                _gpus: &mut Gpus,
                lane: usize,
                _rows: usize,
                _prompt: &[u32],
                _ran: &[u32],
            ) -> std::result::Result<(), LaneTransferError> {
                if self.fail_unpark {
                    let pool = self
                        .store
                        .as_mut()
                        .and_then(|s| s.windows.as_mut())
                        .expect("window pool is staged");
                    pool.drafters[lane] = Box::new(FailingUnparkDrafter);
                }
                Err(LaneTransferError::Refused("no room".into()))
            }

            fn swap_window_lane(&mut self, _lane: usize, _position: usize) -> &mut dyn SpecTarget {
                unreachable!("swap_window_lane is not called during park")
            }

            fn verify_lanes(
                &mut self,
                _gpu: &mut Gpu,
                _tokens: &[u32],
                _rows: &LaneRows<'_>,
                _picks: &mut Vec<u32>,
            ) -> Result<()> {
                unreachable!("verify_lanes is not called during park")
            }
        }

        let gpu = Gpu::init().expect("GPU required for park_lane rollback test");
        let mut gpus = Gpus::single(gpu, 1);

        let prompt = [10, 11, 12, 13, 14, 15];
        let emitted = [10, 11, 12];
        let mut drafter = NgramDrafter::new(1, 4);
        drafter.prefill_seed(&prompt);
        let mut spec = ChainSpeculator::new(drafter, 4, 64, false);
        assert_eq!(spec.drafter_mut().propose(&emitted, 12, 3), [13, 14, 15]);

        let mut family = RefusingLaneFamily {
            store: None,
            // prompt (6) + ran (emitted without its final seed = 2).
            position: prompt.len() + emitted.len() - 1,
            fail_unpark: false,
        };
        stage_lanes(&mut family, &mut gpus.devices[0], 1, false, Some(&mut spec))
            .expect("stage n-gram window lane");
        assert!(family.windows());

        // Case 1: transfer_to_lane refuses, NgramLane::unpark restores the resident drafter.
        let refused = family
            .park_window(
                &mut gpus,
                7,
                &prompt,
                &emitted,
                &mut spec,
                8,
                RequestClass::Greedy,
            )
            .expect_err("transfer refuses");
        assert!(
            matches!(&refused, LaneTransferError::Refused(m) if m == "no room"),
            "expected Refused(\"no room\"), got {refused:?}"
        );
        assert_eq!(family.free_lanes(), 1);
        assert_eq!(
            spec.drafter_mut().propose(&emitted, 12, 3),
            [13, 14, 15],
            "rollback must restore the resident drafter"
        );

        // Case 1b (HIPF-2074): 8 committed rows + 57 remaining exceed the
        // 64-row lane, so both parks refuse at the seam, before the transfer.
        let over = family
            .park_window(
                &mut gpus,
                7,
                &prompt,
                &emitted,
                &mut spec,
                57,
                RequestClass::Greedy,
            )
            .expect_err("a window park past the lane end refuses");
        assert!(
            matches!(&over, LaneTransferError::Refused(m) if m.contains("lane capacity 64")),
            "expected the capacity refusal, got {over:?}"
        );
        let over = family
            .park(&mut gpus, 7, &prompt, &emitted[..2], emitted[2], 57)
            .expect_err("an AR park past the lane end refuses");
        assert!(
            matches!(&over, LaneTransferError::Refused(m) if m.contains("lane capacity 64")),
            "expected the capacity refusal, got {over:?}"
        );
        assert_eq!(family.free_lanes(), 1);
        assert_eq!(spec.drafter_mut().propose(&emitted, 12, 3), [13, 14, 15]);

        // Case 1c: 8 + 56 rows fill the lane exactly, so both parks pass the
        // seam and reach the stub transfer (its "no room").
        let fits = family
            .park_window(
                &mut gpus,
                7,
                &prompt,
                &emitted,
                &mut spec,
                56,
                RequestClass::Greedy,
            )
            .expect_err("transfer refuses");
        assert!(
            matches!(&fits, LaneTransferError::Refused(m) if m == "no room"),
            "a window park that fills the lane must reach the transfer, got {fits:?}"
        );
        let fits = family
            .park(&mut gpus, 7, &prompt, &emitted[..2], emitted[2], 56)
            .expect_err("transfer refuses");
        assert!(
            matches!(&fits, LaneTransferError::Refused(m) if m == "no room"),
            "an AR park that fills the lane must reach the transfer, got {fits:?}"
        );
        assert_eq!(family.free_lanes(), 1);
        assert_eq!(spec.drafter_mut().propose(&emitted, 12, 3), [13, 14, 15]);

        // Case 2: transfer_to_lane refuses and rollback unpark fails -> Transferred.
        family.fail_unpark = true;
        let lost = family
            .park_window(
                &mut gpus,
                7,
                &prompt,
                &emitted,
                &mut spec,
                8,
                RequestClass::Greedy,
            )
            .expect_err("failed rollback must fail the park");
        assert!(
            matches!(
                &lost,
                LaneTransferError::Transferred(m)
                    if m.contains("no room") && m.contains("rollback copy failed")
            ),
            "expected Transferred with both messages, got {lost:?}"
        );
        assert_eq!(family.free_lanes(), 1);

        if let Some(store) = family.store.take() {
            store.free_gpu(&mut gpus.devices[0]);
        }
    }
}
