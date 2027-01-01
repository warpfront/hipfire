// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! One resident AR tile across scheduler ticks. The lane epoch can reuse all
//! forward scratch except the HC streams, which have one reserved stash.

use super::{Gpus, Instant, Live, MeshRunner, PromptSlice, Range};
use hipfire_arch_qwen4::lane_slice::{fitted_slice_end, slice_budget_ms};
use hipfire_runtime::mesh_family::SlicedPrompt;
use rdna_compute::{DType, Gpu, GpuTensor};

#[derive(Default)]
pub(super) struct Slices {
    pub step_ms: u64,
    pub decode_ms: f64,
    tile: Option<(Range<usize>, usize)>,
    row_layer_ms: Option<f64>,
    tail_row_ms: f64,
    stash: Option<GpuTensor>,
}

impl Slices {
    pub fn active(&self, peers: bool) -> bool {
        self.has_partial_tile() || (peers && self.step_ms != 0)
    }

    pub(super) fn has_partial_tile(&self) -> bool {
        self.tile.is_some()
    }

    fn cursor(
        &self,
        rows: &Range<usize>,
        choose: impl FnOnce(usize) -> Result<usize, String>,
    ) -> Result<(Range<usize>, usize), String> {
        // A new budget or the last peer's exit must not recut a tile.
        if let Some(cursor) = &self.tile {
            return Ok(cursor.clone());
        }
        let count = choose(rows.len())?;
        Ok((rows.start..rows.start + count, 0))
    }

    /// Hold the resident tile of a running slice at its fitted end and
    /// return the layer end to run, before the GPU call (HIPF-2212 R2).
    /// Only the `Run` arm reaches this: `run` returns the `Exit` arms
    /// first, so they never strand a partial tile. Pure so the CPU tests
    /// pin the update.
    fn hold_tile(&mut self, tile: Range<usize>, end: usize) -> usize {
        self.tile = Some((tile, end));
        end
    }

    pub fn release(&mut self, gpu: &mut Gpu) -> Result<(), String> {
        self.tile = None;
        if let Some(stash) = self.stash.take() {
            gpu.free_tensor(stash).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    pub fn new(step_ms: u64) -> Self {
        Self {
            step_ms,
            ..Self::default()
        }
    }

    fn layer_end(
        &self,
        peers: bool,
        rows: f64,
        next: usize,
        layers: usize,
        min_cut: usize,
    ) -> usize {
        if !peers {
            return layers;
        }
        // The first slice also stages the prompt. HIPF-1971 measured up to
        // 17% more time than the preceding six-layer sample at a tile boundary.
        let margin = if next == 0 { 1.20 } else { 1.10 };
        fitted_slice_end(
            next,
            layers,
            min_cut,
            slice_budget_ms(self.step_ms as f64, self.decode_ms),
            self.row_layer_ms.map(|ms| ms * rows * margin),
            self.tail_row_ms * rows,
        )
    }

    pub fn run(
        &mut self,
        bundle: &mut dyn SlicedPrompt,
        runner: &mut MeshRunner,
        gpus: &mut Gpus,
        live: &mut Live,
        rows: Range<usize>,
        peers: bool,
    ) -> Result<PromptSlice, String> {
        let layers = bundle.n_layers();
        let (tile, next) = self.cursor(&rows, |cap| {
            bundle.next_prompt_rows(gpus, &live.prompt, cap)
        })?;
        if tile.start != rows.start
            || bundle.position() != tile.start
            || tile.is_empty()
            || tile.end > live.prompt.len()
        {
            return Err("resident slice does not match the prompt position".into());
        }
        let n = tile.len() as f64;
        let layout = bundle.slice_layout(tile.len());
        let fitted = match &layout {
            Some((min_cut, _)) => self.layer_end(peers, n, next, layers, *min_cut),
            // No plan means no fitted end; decide() ignores it without one.
            None => layers,
        };
        let end = match decide(layout.is_some(), next, fitted, layers, tile.len()) {
            SlicePlan::Exit(Ok(slice)) => return Ok(slice),
            SlicePlan::Exit(Err(reason)) => return Err(reason),
            SlicePlan::Run { end } => end,
        };
        let (_, bytes) = layout.expect("decide() runs a slice only with a layout");
        runner.settle(gpus)?;
        let gpu = &mut gpus.devices[0];
        if self.stash.is_none() {
            match gpu.alloc_tensor(&[bytes.div_ceil(4)], DType::F32) {
                Ok(stash) => self.stash = Some(stash),
                Err(error) => {
                    eprintln!("[engine] no HC streams stash ({error}); the tile runs whole");
                    return Ok(PromptSlice::Whole);
                }
            }
        }
        let request = live
            .request
            .as_ref()
            .ok_or("slice off the resident state")?;
        let _progress =
            hipfire_runtime::prefill_progress::scope(&live.key.id, Some(live.key.attempt_id));
        let last = end == layers && tile.end == live.prompt.len();
        let start = Instant::now();
        let end = self.hold_tile(tile.clone(), end);
        let result = bundle.resident_prefill_slice(
            gpu,
            &live.prompt[tile.clone()],
            next..end,
            self.stash.as_ref().expect("allocated above"),
            last.then(|| request.logits()),
        );
        // Drain even after an error.
        if let Err(reason) = super::drain_forward(runner, gpus, "resident slice") {
            // The device can still write the stash. Treat it as an undrained mesh output.
            std::mem::forget(self.stash.take());
            return Err(reason);
        }
        result?;
        let ms = start.elapsed().as_secs_f64() * 1000.0;
        static TRACE: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
            hipfire_config::developer_var("HIPFIRE_CB_PHASES").is_ok_and(|v| v.trim() == "1")
        });
        if *TRACE {
            eprintln!("[engine-prefill-slice] tag={} rows={tile:?} layers={next}..{end} of {layers} ms={ms:.1}", live.tag);
        }
        let units = n * (end - next) as f64;
        // An edit of the `in_flight` call moves the branch and the exit
        // together; the call-site wiring stays GPU-only (HIPF-2225 S1).
        let pending = in_flight(end, layers);
        let logits = if pending {
            // The tile stays in flight with its cursor.
            self.row_layer_ms = Some(ms / units);
            None
        } else {
            if let Some(rate) = self.row_layer_ms {
                self.tail_row_ms = (ms - rate * units).max(0.0) / n;
            }
            bundle.prompt_rows_done(gpus, &live.prompt, tile.end)?;
            self.release(&mut gpus.devices[0])?;
            hipfire_runtime::prefill_progress::report(
                tile.end - live.reused,
                live.prompt.len() - live.reused,
            );
            if last {
                let logits = request.read_logits(gpus)?;
                live.prompt_done = Some(Instant::now());
                bundle.reserve_decode(gpus, live.budget);
                Some(logits)
            } else {
                None
            }
        };
        Ok(slice_exit(pending, tile.end, logits))
    }
}

/// The decision of one [`Slices::run`] call before any GPU work. Pure so
/// the CPU tests pin every arm (HIPF-2150, HIPF-2212 R1 to R3).
///
/// `Exit` is the exact return of `run` for the arms that leave before any
/// GPU work. The resident tile and its cursor stay untouched, so these
/// arms carry no cursor: an earlier test pinned a cursor value that no
/// code reads (HIPF-2212). `Run` runs the layers up to `end` on the GPU.
/// The call holds the tile cursor at `end` before the GPU work
/// ([`Slices::hold_tile`]) and exits after it with [`slice_exit`].
#[derive(Debug, PartialEq)]
enum SlicePlan {
    Exit(Result<PromptSlice, String>),
    Run { end: usize },
}

/// `layout` reports whether `slice_layout` planned the tile, `next` the
/// first unrun layer, `end` the fitted end of the call (unused without a
/// plan), `layers` the layer total and `tile_rows` the rows of the tile,
/// which build the `Fits` exit.
fn decide(layout: bool, next: usize, end: usize, layers: usize, tile_rows: usize) -> SlicePlan {
    if !layout {
        // No plan, no fitted end: a fresh tile runs whole and a tile in
        // flight has lost its layout.
        return if next == 0 {
            SlicePlan::Exit(Ok(PromptSlice::Whole))
        } else {
            SlicePlan::Exit(Err("resident slice lost its tile layout".into()))
        };
    }
    if next == 0 && end == layers {
        // The whole tile fits one step before any layer ran: cap the
        // epoch to the tile instead of slicing it.
        return SlicePlan::Exit(Ok(PromptSlice::Fits(tile_rows)));
    }
    SlicePlan::Run { end }
}

/// After a slice ran layers up to `end`: the tile stays in flight while
/// `end < layers` and completes at `end == layers`. `run()` evaluates
/// this one time and uses the result for both the side effects (the
/// complete arm releases the cursor there) and the exit. An edit of the
/// `in_flight` call moves the branch and the exit together; the
/// call-site wiring stays GPU-only (HIPF-2225 S1).
fn in_flight(end: usize, layers: usize) -> bool {
    end < layers
}

/// The exit of a slice, from the disposition `run()` evaluated one time
/// (HIPF-2212 R4, HIPF-2225 S1): [`PromptSlice::Pending`] while the tile
/// stays in flight, and [`PromptSlice::Complete`] at the last layer.
/// `tile_end` and `logits` build the complete exit. The cursor release
/// happens in the complete arm of `run()`, not here. Pure so the CPU
/// tests pin both arms.
fn slice_exit(pending: bool, tile_end: usize, logits: Option<Vec<f32>>) -> PromptSlice {
    if pending {
        PromptSlice::Pending
    } else {
        PromptSlice::Complete(tile_end, logits)
    }
}

#[cfg(test)]
#[cfg(feature = "serve-fault-inject")]
impl Slices {
    pub(super) fn assert_tile(&self, expected: Option<(Range<usize>, usize)>) {
        assert_eq!(self.tile, expected);
        assert_eq!(self.stash.is_some(), expected.is_some());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_tile_allows_for_layer_variation_but_fits_the_short_tail() {
        let mut slices = Slices::new(350);
        // HIPF-1971: six layers took 242 ms inside a tile, then 284 ms at restart.
        slices.row_layer_ms = Some(242. / (6. * 4096.));
        slices.decode_ms = 74.;
        assert_eq!(slices.layer_end(true, 4096., 6, 40, 2), 12);
        assert!(slices.layer_end(true, 4096., 0, 40, 2) < 6);
        assert_eq!(slices.layer_end(true, 401., 0, 40, 2), 40);
    }

    #[test]
    fn shared_tile_spends_the_remaining_budget_then_finishes_when_peers_leave() {
        assert!(!Slices::new(0).active(true));
        let mut slices = Slices::new(350);
        assert!(!slices.active(false));
        assert!(slices.active(true));
        assert_eq!(slices.layer_end(true, 8192., 0, 40, 2), 2);
        slices.tile = Some((0..8192, 2));
        slices.row_layer_ms = Some(50. / 8192.);
        slices.decode_ms = 60.;
        assert_eq!(slices.layer_end(true, 8192., 2, 40, 2), 7);
        assert!(slices.active(false));
        assert_eq!(slices.layer_end(false, 8192., 2, 40, 2), 40);
    }

    #[test]
    fn cursor_keeps_the_original_tile_after_peers_exit() {
        let mut slices = Slices::new(350);
        slices.tile = Some((40..56, 6));
        let cursor = slices.cursor(&(40..80), |_| panic!("recut a partial tile"));
        assert_eq!(cursor.unwrap(), (40..56, 6));
    }

    #[test]
    fn return_variant_decision_pins_every_arm() {
        // No plan: a fresh tile runs whole; a tile in flight lost its
        // layout. Both exits return before any GPU work and leave the
        // resident tile and its cursor untouched.
        assert_eq!(
            decide(false, 0, 40, 40, 100),
            SlicePlan::Exit(Ok(PromptSlice::Whole))
        );
        assert_eq!(
            decide(false, 6, 40, 40, 100),
            SlicePlan::Exit(Err("resident slice lost its tile layout".into()))
        );
        // A partial first slice runs and holds the cursor at its fitted end.
        assert_eq!(decide(true, 0, 12, 40, 100), SlicePlan::Run { end: 12 });
        // The last slice runs to the last layer and completes.
        assert_eq!(decide(true, 6, 40, 40, 100), SlicePlan::Run { end: 40 });
        assert!(!in_flight(40, 40));
    }

    #[test]
    fn the_fitted_tail_decides_fits_and_a_final_slice_never_does() {
        let mut slices = Slices::new(350);
        slices.row_layer_ms = Some(242. / (6. * 4096.));
        slices.decode_ms = 74.;
        // The 401-row tail fits all 40 layers in one step before any layer
        // ran: Fits, never Whole. The exit carries the tile rows; an early
        // exit has no cursor to pin (HIPF-2212).
        let end = slices.layer_end(true, 401., 0, 40, 2);
        assert_eq!(end, 40);
        assert_eq!(
            decide(true, 0, end, 40, 401),
            SlicePlan::Exit(Ok(PromptSlice::Fits(401)))
        );
        // A final slice with layers already run must run, never Fits:
        // without the next == 0 guard the standard epoch would rerun tile
        // rows on state that already holds those layers, cursor still set.
        assert_eq!(decide(true, 6, 40, 40, 401), SlicePlan::Run { end: 40 });
    }

    #[test]
    fn a_running_slice_holds_its_tile_at_the_fitted_end() {
        // HIPF-2212 R2: run() sets the tile cursor through this update,
        // pinned here on CPU.
        let mut slices = Slices::new(350);
        assert_eq!(slices.tile, None);
        assert_eq!(slices.hold_tile(0..100, 12), 12);
        assert_eq!(slices.tile, Some((0..100, 12)));
        // The next slice of the same tile moves the cursor to its own end.
        assert_eq!(slices.hold_tile(0..100, 40), 40);
        assert_eq!(slices.tile, Some((0..100, 40)));
    }

    #[test]
    fn a_slice_exit_pends_in_flight_and_completes_at_the_last_layer() {
        // HIPF-2212 R4: the final slice must complete, never pend.
        // HIPF-2225 S1: run() evaluates in_flight one time and passes the
        // result to slice_exit, so the branch and the exit share one value.
        assert!(in_flight(12, 40));
        assert!(!in_flight(40, 40));
        assert_eq!(slice_exit(true, 100, None), PromptSlice::Pending);
        assert_eq!(
            slice_exit(false, 100, None),
            PromptSlice::Complete(100, None)
        );
        assert_eq!(
            slice_exit(false, 100, Some(vec![1.0, 2.0])),
            PromptSlice::Complete(100, Some(vec![1.0, 2.0]))
        );
        // A pending exit ignores the complete payload.
        assert_eq!(slice_exit(true, 100, Some(vec![1.0])), PromptSlice::Pending);
    }
}
