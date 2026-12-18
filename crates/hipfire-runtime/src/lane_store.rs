// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! The engine loop's lane store (HIPF-917 F1): one [`MeshLanes`] over every
//! family that allocates and moves its lane state ([`LaneStateFamily`]) and
//! binds lane epochs ([`EpochInput::lanes`]).
//!
//! The runtime owns which request holds which lane, each lane's position,
//! the split of a step's rows into one shared forward and the row-exact rows
//! (`serve.batch_exact`), the epoch shape of the backing policy, and the
//! head rows. The family owns its lane buffers, the moves of request state
//! into and out of a lane, and the kernels of each [`EpochRecipe`].

use crate::batch_exact::{
    class_row_exact, decode_lane_row_exact, ExactAck, LanePhase, RequestClass,
};
use crate::mesh_family::{
    DecodeOut, EpochHead, EpochInput, EpochRecipe, LaneCapture, LanePick, LaneRows, LaneSlots,
    LaneTransferError, LaneWindow, MeshFamily, MeshLanes,
};
use crate::multi_gpu::executor::{ForwardEpoch, MeshRoute, Result};
use crate::multi_gpu::Gpus;
use crate::spec::Speculator;
use hipfire_config::LaneRowExact;
use rdna_compute::{DType, Gpu, GpuTensor};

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

/// The lane-state hooks of a family on the runtime's [`MeshLanes`]: the
/// family allocates and moves its lanes' state, the runtime runs the epochs.
pub trait LaneStateFamily: MeshFamily {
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
    /// lane. `Refused` leaves the resident state intact.
    fn transfer_to_lane(
        &mut self,
        gpus: &mut Gpus,
        lane: usize,
        rows: usize,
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
    /// Fork the model-specific drafter. Token-only drafters need no family hook.
    fn fork_drafter(
        &self,
        gpu: &mut Gpu,
        spec: &mut dyn Speculator,
    ) -> Result<Box<dyn LaneDrafter>>;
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
    let vocab = family.vocab_size();
    let windows = if let Some(spec) = drafter {
        match WindowPool::new(
            family,
            gpu,
            spec,
            n,
            alloc.shared && exact == LaneRowExact::Off,
        ) {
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
    finish_stage(
        (family, gpu, slots),
        windows.is_some(),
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
                vocab,
                head,
                windows,
            });
        },
    )
}

/// Load acknowledgement for the store's admitted classes and row budget.
pub fn lane_rows_exact(
    shared: bool,
    windows: bool,
    sampled: bool,
    exact: LaneRowExact,
    row_budget: usize,
) -> ExactAck {
    ExactAck::of(sampled, row_budget, |phase, rows, class| match phase {
        LanePhase::Verify => !(windows && shared && exact == LaneRowExact::Off && rows >= 2),
        LanePhase::Decode if windows => true,
        _ => decode_lane_row_exact(shared, exact, phase, rows, class),
    })
}

#[derive(Clone, Copy, Default)]
struct Lane {
    /// The request holding the lane; `None` = free.
    tag: Option<u64>,
    /// Committed rows in the lane.
    position: usize,
    /// A window lane's pending seed: emitted, not in the state.
    seed: u32,
}

impl LaneSlots {
    fn free_gpu(self, gpu: &mut Gpu) {
        for arena in self.arenas {
            let _ = arena.free_gpu(gpu);
        }
    }
}

/// The runtime half of staged lanes: the lane table, the epoch policy and
/// the head rows every epoch writes.
pub struct LaneStore {
    lanes: Vec<Lane>,
    alloc: LaneAlloc,
    slots: LaneSlots,
    sampled: bool,
    exact: LaneRowExact,
    vocab: usize,
    head: Option<ArHead>,
    windows: Option<WindowPool>,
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
    windows: bool,
    mut allocate: impl FnMut(&mut C, HeadBuffer) -> Result<T, E>,
    free_logits: impl FnOnce(&mut C, T),
    free_views: impl FnOnce(&mut C),
    free_bases: impl FnOnce(C),
    publish: impl FnOnce(C, Option<ArHead<T>>),
) -> Result<()> {
    if windows {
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

    pub fn position(&self, lane: usize) -> usize {
        self.lanes[lane].position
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

    fn release(&mut self, tag: u64) {
        if let Some(lane) = self.lanes.iter_mut().find(|lane| lane.tag == Some(tag)) {
            *lane = Lane::default();
        }
    }

    /// One step of `rows` (`(tag, token, pick)`, each lane once) on
    /// `family`: the shared rows as one [`EpochRecipe::LaneRows`] epoch, the
    /// rest as one [`EpochRecipe::ExactLaneRows`] epoch, in that order.
    fn step<F: MeshFamily + ?Sized>(
        &mut self,
        family: &mut F,
        gpus: &mut Gpus,
        rows: &[(u64, u32, LanePick)],
    ) -> Result<Vec<DecodeOut>> {
        let head = self.head.as_ref().ok_or("window lanes have no AR head")?;
        let lanes = rows
            .iter()
            .map(|&(tag, ..)| self.lane_of(tag))
            .collect::<Result<Vec<_>>>()?;
        let mut picks: Vec<LanePick> = rows.iter().map(|row| row.2).collect();
        let (shared, exact) = plan_step(
            self.alloc.policy,
            self.alloc.shared,
            self.exact,
            &lanes,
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
            // The epoch's row of each member.
            let (n, tile_rows): (usize, Vec<usize>) = match (recipe, self.alloc.policy) {
                (EpochRecipe::LaneRows, LaneBackingPolicy::ArenaCopy) => {
                    let n = members.iter().map(|&i| lanes[i]).max().map_or(0, |l| l + 1);
                    (n, members.iter().map(|&i| lanes[i]).collect())
                }
                _ => (members.len(), (0..members.len()).collect()),
            };
            let (mut tokens, mut positions, mut slots) =
                (vec![0u32; n], vec![0usize; n], vec![0; n]);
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
            let padded = recipe == EpochRecipe::LaneRows
                && self.alloc.policy == LaneBackingPolicy::ArenaCopy;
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
                gpu.download_f32(&head.logits.try_sub_offset(0, n * self.vocab)?)
                    .map_err(|e| format!("lane logits readback: {e:?}"))?
            } else {
                Vec::new()
            };
            for (&i, &row) in members.iter().zip(&tile_rows) {
                outs[i] = Some(match picks[row] {
                    LanePick::Top1 => DecodeOut::Top1(top1[row]),
                    _ => {
                        DecodeOut::Logits(logits[row * self.vocab..(row + 1) * self.vocab].to_vec())
                    }
                });
            }
        }
        for &lane in &lanes {
            self.lanes[lane].position += 1;
        }
        Ok(outs.into_iter().flatten().collect())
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
        LaneBackingPolicy::DescriptorSwap => true,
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

/// Move the resident request, `position` rows in, into a free lane as
/// `tag`, with `seed` its next row.
fn park_lane<F: LaneStateFamily + ?Sized>(
    family: &mut F,
    gpus: &mut Gpus,
    tag: u64,
    position: usize,
    seed: u32,
    window: Option<(&mut dyn Speculator, &[u32])>,
) -> std::result::Result<(), LaneTransferError> {
    if family.position() != position {
        return Err(LaneTransferError::Refused(format!(
            "park: the resident state sits at {}, not after its {position} tokens",
            family.position()
        )));
    }
    let store = family.lane_store().ok_or("no engine lanes staged")?;
    let lane = store
        .lanes
        .iter()
        .position(|lane| lane.tag.is_none())
        .ok_or("no free engine lane")?;
    if let Some((spec, emitted)) = window {
        let pool = family
            .lane_store_mut()
            .as_mut()
            .and_then(|s| s.windows.as_mut())
            .ok_or("these lanes run no windows")?;
        let fork = &mut pool.drafters[lane];
        fork.park(one_owner(gpus)?, spec, emitted)?;
        let rows = position + usize::from(fork.cached_seed());
        if let Err(error) = family.transfer_to_lane(gpus, lane, rows) {
            let pool = family
                .lane_store_mut()
                .as_mut()
                .and_then(|s| s.windows.as_mut())
                .ok_or("lost window state during park")?;
            pool.drafters[lane].unpark(one_owner(gpus)?, spec)?;
            return Err(error);
        }
    } else {
        family.transfer_to_lane(gpus, lane, position)?;
    }
    let store = family
        .lane_store_mut()
        .as_mut()
        .ok_or("no engine lanes staged")?;
    store.lanes[lane] = Lane {
        tag: Some(tag),
        position,
        seed,
    };
    Ok(())
}

impl<F: LaneStateFamily> MeshLanes for F {
    fn lane_capacity(&self) -> usize {
        self.lane_store().map_or(0, LaneStore::capacity)
    }

    fn free_lanes(&self) -> usize {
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
        _remaining: usize,
    ) -> std::result::Result<(), LaneTransferError> {
        park_lane(self, gpus, tag, prompt.len() + ran.len(), seed, None)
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
        if let Some(store) = self.lane_store_mut() {
            store.release(tag);
        }
        Ok(())
    }

    fn step_lanes(
        &mut self,
        gpus: &mut Gpus,
        rows: &[(u64, u32, LanePick)],
    ) -> Result<Vec<DecodeOut>> {
        // The family's bindings borrow it whole: the store steps outside it.
        let mut store = self
            .lane_store_mut()
            .take()
            .ok_or("no engine lanes staged")?;
        let outs = store.step(self, gpus, rows);
        *self.lane_store_mut() = Some(store);
        outs
    }

    fn free_lane(&mut self, tag: u64) {
        if let Some(store) = self.lane_store_mut() {
            store.release(tag);
        }
    }

    fn keeps_records(&self) -> bool {
        LaneStateFamily::keeps_records(self)
    }

    fn windows(&self) -> bool {
        self.lane_store()
            .is_some_and(|store| store.windows.is_some())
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
        _remaining: usize,
        _request_class: RequestClass,
    ) -> std::result::Result<(), LaneTransferError> {
        let seed = *emitted.last().ok_or("a window lane parks with its seed")?;
        let position = prompt.len() + emitted.len() - 1;
        park_lane(self, gpus, tag, position, seed, Some((drafter, emitted)))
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
}

#[cfg(test)]
mod tests {
    use super::{lane_rows_exact, plan_step, LaneBackingPolicy};
    use crate::mesh_family::LanePick::{GreedyLogits, SampledLogits, SeededLogits, Top1};
    use hipfire_config::LaneRowExact::{Greedy, GreedySeeded, Off};
    use LaneBackingPolicy::{ArenaCopy, DescriptorSwap};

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
        assert_eq!(
            plan_step(ArenaCopy, false, Off, &[0, 1, 2], &picks[..3]),
            (vec![], vec![0, 1, 2]),
            "no shared epochs on this load"
        );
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
    fn a_single_row_budget_never_shares_decode_or_verify() {
        for windows in [false, true] {
            let ack = lane_rows_exact(true, windows, true, Off, 1);
            assert!(ack.exact && ack.exact_greedy);
            let ack = lane_rows_exact(true, windows, true, Off, 2);
            assert!(!ack.exact && !ack.exact_greedy);
        }
    }
}
