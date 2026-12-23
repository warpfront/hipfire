// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Layer-sliced lane prompt tiles (`serve.lane_prefill_step_ms`).
//!
//! A lane's prompt runs in tiles of the singleton's chunk grid
//! ([`crate::bundle::Qwen4Bundle::lane_prefill_tile_len`]), and the chunk size changes the
//! logits, so a tile is never shortened. One 8192-row tile of a long prompt still takes
//! seconds, and every decoding lane waits for it. Here such a tile runs over several lane
//! steps, a few trunk layers per step, and the decoding lanes' windows run between them:
//! each slice is one segment of the tile's own chunk program
//! (`Qwen4GpuForward::prefill_slice`), the steps of its layers, so the tile launches exactly
//! the kernels of its whole run. Across a slice boundary (a layer boundary) the tile keeps one
//! thing in the forward's scratch, the HC streams; the executor stashes them after a slice and
//! restores them before the next one, so the decode windows in between may use the scratch.
//! The lane's GDN and QSA state stay with the lane; positions, QSA marks and PLE history
//! commit with the last slice, which also runs the head (and an MTP lane's head fill).
//!
//! While slicing, a step runs one prompt unit: the slice of the tile in flight, or the next
//! tile of the oldest waiting prompt ([`TileQueue`]: a prompt whose whole remainder fits the
//! step may go first, but no waiting prompt is passed over more than [`MAX_PASSED_OVER`] times
//! in a row); every other planned tile waits for a later step. Planned tiles that all fit the
//! step whole run as without slicing. Serve slices only while some lane decodes
//! ([`PrefillSlicing::StepMs`]) and only on the measured cell ([`serve_slicing_cell`]); the lab
//! slices every tile ([`PrefillSlicing::Layers`], lane oracle `--slice-layers`).

use crate::config::Qwen4Profile;
use hipfire_runtime::slot_batch::RequestEpoch;
use rdna_compute::arch_caps::ArchCaps;
use rdna_compute::GpuTensor;

/// Whether serve slices lane prompt tiles (`serve.lane_prefill_step_ms`) on a single-device
/// load of `profile` on `caps`: only the measured cell, Qwen4-35B-A3B on gfx1151 (slice oracle,
/// edge cases and serve timing there). Every other model and GPU keeps whole tiles (and its
/// joint prefill waves), and its lane reservation charges no stash.
pub fn serve_slicing_cell(profile: &Qwen4Profile, caps: &ArchCaps) -> bool {
    profile.is_moe_35b() && caps.is_gfx1151()
}

/// How many times in a row a waiting prompt may be passed over by later prompts whose whole
/// remainder fits one step. Each pass costs it one step (about `serve.lane_prefill_step_ms`),
/// so a long prompt behind a stream of short ones waits at most 4 steps (about 1.4 s at the
/// default) before its next tile starts, while short prompts arriving beside a long one still
/// get their first token without waiting for all of it.
pub(crate) const MAX_PASSED_OVER: u32 = 4;

/// The prompts waiting to start their next tile, in admission order (the step a lane's first
/// tile was first planned; lanes planned in the same step in plan order), each with how many
/// times in a row a later prompt went ahead of it.
#[derive(Default)]
pub(crate) struct TileQueue {
    waiting: Vec<(RequestEpoch, u32)>,
}

impl TileQueue {
    /// The planned tile (index into `planned`: each tile's lane and whether its prompt's whole
    /// remainder fits one step) whose tile starts now: the oldest prompt passed over
    /// [`MAX_PASSED_OVER`] times, else the oldest prompt whose remainder fits, else the oldest.
    /// Every older prompt the choice skips counts one pass; the chosen one's count restarts.
    /// Lanes no longer planned (finished, released) leave the queue.
    pub(crate) fn pick(&mut self, planned: &[(RequestEpoch, bool)]) -> Option<usize> {
        self.waiting
            .retain(|(epoch, _)| planned.iter().any(|(p, _)| p == epoch));
        for (epoch, _) in planned {
            if !self.waiting.iter().any(|(w, _)| w == epoch) {
                self.waiting.push((*epoch, 0));
            }
        }
        let fits = |epoch: &RequestEpoch| planned.iter().any(|(p, fits)| p == epoch && *fits);
        let chosen = self
            .waiting
            .iter()
            .position(|(_, passed)| *passed >= MAX_PASSED_OVER)
            .or_else(|| self.waiting.iter().position(|(epoch, _)| fits(epoch)))
            .or((!self.waiting.is_empty()).then_some(0))?;
        for (_, passed) in &mut self.waiting[..chosen] {
            *passed += 1;
        }
        self.waiting[chosen].1 = 0;
        let epoch = self.waiting[chosen].0;
        planned.iter().position(|(p, _)| *p == epoch)
    }

    fn forget(&mut self, epoch: &RequestEpoch) {
        self.waiting.retain(|(w, _)| w != epoch);
    }
}

/// How the lane executor slices prompt tiles.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PrefillSlicing {
    /// Serve: while lanes decode, size each slice so the lane step lasts about this many
    /// milliseconds (the step's decode part is measured, the slice takes the rest, at least half).
    StepMs(f64),
    /// Lab: every tile in slices of this many layers, with or without decoding lanes.
    Layers(usize),
}

/// The tile in flight: the lane, the prompt rows of its tile and the next layer to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SliceCursor {
    pub(crate) epoch: RequestEpoch,
    /// The tile's first prompt row (the lane's `prefilled` while the tile is in flight).
    pub(crate) start: usize,
    pub(crate) rows: usize,
    pub(crate) next_layer: usize,
}

/// A lane store's slicing state.
#[derive(Default)]
pub(crate) struct PrefillSlicer {
    pub(crate) policy: Option<PrefillSlicing>,
    pub(crate) cursor: Option<SliceCursor>,
    /// The HC streams of the tile in flight between two slices; allocated for a prompt whose
    /// tile slices and kept for its later tiles, freed when its last tile completes or no
    /// prompt is planned.
    pub(crate) stash: Option<GpuTensor>,
    /// The prompts waiting to start a tile, oldest first.
    pub(crate) queue: TileQueue,
    /// Synchronized milliseconds per (row x layer) of the last slice that stopped short of its
    /// tile's last layer: the next slice's size.
    pub(crate) row_layer_ms: Option<f64>,
    /// Synchronized milliseconds per row a tile's last slice spends beyond its layers (the LM
    /// head and capture; index 1: an MTP lane, whose last slice also fills the head over every
    /// row), measured on the last slice of a tile that sliced.
    pub(crate) tail_row_ms: [Option<f64>; 2],
    /// The planned prompt tiles the last forwarded step did not complete (a tile short of its
    /// last layer, or one waiting behind the tile in flight): their commit leaves the lane
    /// where it was.
    pub(crate) held: Vec<RequestEpoch>,
}

impl PrefillSlicer {
    /// Forget `epoch`'s tile in flight and queue place (its lane was released or poisoned).
    pub(crate) fn drop_lane(&mut self, epoch: &RequestEpoch) {
        if self.cursor.is_some_and(|cursor| cursor.epoch == *epoch) {
            self.cursor = None;
        }
        self.held.retain(|held| held != epoch);
        self.queue.forget(epoch);
    }
}

/// The slice budget of a step whose decode part took `decode_ms`: the rest of `step_ms`, never
/// below half of it (a decode part longer than the step still lets the prompt advance).
pub(crate) fn slice_budget_ms(step_ms: f64, decode_ms: f64) -> f64 {
    (step_ms - decode_ms).max(step_ms / 2.0)
}

/// Layers that fit `budget_ms` at `layer_ms` each (at least one); one layer without an estimate
/// (the first slice ever is the probe).
pub(crate) fn layers_within(budget_ms: f64, layer_ms: Option<f64>) -> usize {
    match layer_ms.filter(|ms| ms.is_finite() && *ms > 0.0) {
        Some(ms) => ((budget_ms / ms).floor() as usize).max(1),
        None => 1,
    }
}

/// The layer after a slice of `count` layers starting at `next` of a `layers`-layer tile. The
/// first slice runs at least to `min_cut` (the PLE layer stays in it); never past the tile.
pub(crate) fn slice_end(next: usize, layers: usize, min_cut: usize, count: usize) -> usize {
    let end = next.saturating_add(count.max(1));
    let end = if next == 0 { end.max(min_cut) } else { end };
    end.min(layers)
}

/// The layer after a slice starting at `next` that fits `budget_ms` at `layer_ms` per layer.
/// The tile's last slice also runs its tail (`tail_ms`, the heads), so it carries only the
/// layers that fit beside the tail: a slice that would reach the last layer with more stops
/// where that last slice starts. Every slice runs at least one layer.
pub(crate) fn fitted_slice_end(
    next: usize,
    layers: usize,
    min_cut: usize,
    budget_ms: f64,
    layer_ms: Option<f64>,
    tail_ms: f64,
) -> usize {
    let end = slice_end(next, layers, min_cut, layers_within(budget_ms, layer_ms));
    if end < layers || tail_ms <= 0.0 {
        return end;
    }
    let last = layers_within(budget_ms - tail_ms, layer_ms);
    if next + last >= layers {
        return layers;
    }
    slice_end(next, layers, min_cut, layers - last - next)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_takes_the_rest_of_the_step_but_at_least_half() {
        assert_eq!(slice_budget_ms(350.0, 30.0), 320.0);
        assert_eq!(slice_budget_ms(350.0, 300.0), 175.0);
    }

    #[test]
    fn layers_within_floors_and_probes_one_layer_without_an_estimate() {
        assert_eq!(layers_within(320.0, Some(75.0)), 4);
        assert_eq!(layers_within(50.0, Some(75.0)), 1);
        assert_eq!(layers_within(320.0, None), 1);
        assert_eq!(layers_within(320.0, Some(0.0)), 1);
        assert_eq!(layers_within(320.0, Some(f64::NAN)), 1);
    }

    #[test]
    fn the_first_slice_keeps_the_ple_layer_and_no_slice_passes_the_tile() {
        assert_eq!(slice_end(0, 40, 2, 1), 2);
        assert_eq!(slice_end(0, 40, 2, 4), 4);
        assert_eq!(slice_end(4, 40, 2, 1), 5);
        assert_eq!(slice_end(38, 40, 2, 4), 40);
        assert_eq!(slice_end(0, 40, 2, 100), 40);
    }

    #[test]
    fn a_slice_reaching_the_last_layer_leaves_room_for_the_tail() {
        // 4 layers fit 320 ms; the last slice also runs a 150 ms head, beside which 2 layers
        // fit: 36..40 stops at 38 and 38..40 is the last slice.
        assert_eq!(fitted_slice_end(36, 40, 2, 320.0, Some(75.0), 150.0), 38);
        assert_eq!(fitted_slice_end(38, 40, 2, 320.0, Some(75.0), 150.0), 40);
        // A slice short of the last layer ignores the tail.
        assert_eq!(fitted_slice_end(8, 40, 2, 320.0, Some(75.0), 150.0), 12);
        // A tail past the budget leaves one layer to the last slice.
        assert_eq!(fitted_slice_end(36, 40, 2, 320.0, Some(75.0), 400.0), 39);
        assert_eq!(fitted_slice_end(39, 40, 2, 320.0, Some(75.0), 400.0), 40);
        assert_eq!(fitted_slice_end(36, 40, 2, 320.0, Some(75.0), 0.0), 40);
    }

    #[test]
    fn dropping_a_lane_forgets_its_tile_only() {
        let epoch = |tag| RequestEpoch {
            request_tag: tag,
            owner_generation: 1,
        };
        let mut slicer = PrefillSlicer {
            cursor: Some(SliceCursor {
                epoch: epoch(1),
                start: 0,
                rows: 8192,
                next_layer: 4,
            }),
            held: vec![epoch(1), epoch(2)],
            ..PrefillSlicer::default()
        };
        slicer.drop_lane(&epoch(2));
        assert!(slicer.cursor.is_some());
        assert_eq!(slicer.held, vec![epoch(1)]);
        slicer.drop_lane(&epoch(1));
        assert!(slicer.cursor.is_none());
        assert!(slicer.held.is_empty());
    }

    fn ep(tag: u64) -> RequestEpoch {
        RequestEpoch {
            request_tag: tag,
            owner_generation: 1,
        }
    }

    /// The lane `queue` starts a tile for, `planned` in plan (slot) order.
    fn next(queue: &mut TileQueue, planned: &[(u64, bool)]) -> u64 {
        let planned: Vec<_> = planned.iter().map(|&(t, fits)| (ep(t), fits)).collect();
        planned[queue.pick(&planned).unwrap()].0.request_tag
    }

    #[test]
    fn a_later_long_prompt_in_a_lower_slot_waits_for_the_older_one() {
        let mut queue = TileQueue::default();
        // A (tag 5) arrives first; B (tag 1) arrives later into a lower slot, so it is planned
        // first, and both tiles have the same 8192 rows.
        assert_eq!(next(&mut queue, &[(5, false)]), 5);
        for _ in 0..3 {
            assert_eq!(next(&mut queue, &[(1, false), (5, false)]), 5);
        }
        // A finished: B starts.
        assert_eq!(next(&mut queue, &[(1, false)]), 1);
    }

    #[test]
    fn short_prompts_pass_a_long_one_at_most_max_passed_over_times_in_a_row() {
        let mut queue = TileQueue::default();
        assert_eq!(next(&mut queue, &[(100, false)]), 100);
        // An endless stream of short prompts whose whole remainder fits one step, each
        // admitted into a lower slot than the 16k prompt.
        let mut picks = Vec::new();
        for tag in 0..15u64 {
            picks.push(next(&mut queue, &[(tag, true), (100, false)]));
        }
        let longs: Vec<usize> = (0..picks.len()).filter(|&i| picks[i] == 100).collect();
        assert_eq!(longs, vec![4, 9, 14]);
        // 1-3k prompts do not fit one step: they never go ahead of the older 16k prompt.
        for tag in 200..210u64 {
            assert_eq!(next(&mut queue, &[(tag, false), (100, false)]), 100);
        }
    }

    #[test]
    fn long_prompts_arriving_over_time_start_in_arrival_order() {
        let mut queue = TileQueue::default();
        // A (slot 2) first, then B (slot 1), then C (slot 0); each has three tiles.
        assert_eq!(next(&mut queue, &[(2, false)]), 2);
        assert_eq!(next(&mut queue, &[(1, false), (2, false)]), 2);
        assert_eq!(next(&mut queue, &[(0, false), (1, false), (2, false)]), 2);
        assert_eq!(next(&mut queue, &[(0, false), (1, false)]), 1);
        assert_eq!(next(&mut queue, &[(0, false), (1, false)]), 1);
        assert_eq!(next(&mut queue, &[(0, false), (1, false)]), 1);
        assert_eq!(next(&mut queue, &[(0, false)]), 0);
    }

    #[test]
    fn serve_slices_only_the_35b_on_gfx1151() {
        use crate::config::Qwen4Profile;
        use rdna_compute::feature_flags::FeatureFlags;
        let caps =
            |arch: &str| ArchCaps::new(arch, std::sync::Arc::new(FeatureFlags::for_test(arch)));
        assert!(serve_slicing_cell(
            &Qwen4Profile::Moe35bA3b,
            &caps("gfx1151")
        ));
        for arch in ["gfx1201", "gfx1100", "gfx942"] {
            assert!(
                !serve_slicing_cell(&Qwen4Profile::Moe35bA3b, &caps(arch)),
                "{arch}"
            );
        }
        assert!(!serve_slicing_cell(
            &Qwen4Profile::FlashNext,
            &caps("gfx1151")
        ));
    }
}
