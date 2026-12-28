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
        let Some((min_cut, bytes)) = bundle.slice_layout(tile.len()) else {
            return if next == 0 {
                Ok(PromptSlice::Whole)
            } else {
                Err("resident slice lost its tile layout".into())
            };
        };
        let end = self.layer_end(peers, n, next, layers, min_cut);
        if next == 0 && end == layers {
            return Ok(PromptSlice::Fits(tile.len()));
        }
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
        self.tile = Some((tile.clone(), end));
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
        if end < layers {
            self.row_layer_ms = Some(ms / units);
            return Ok(PromptSlice::Pending);
        }
        if let Some(rate) = self.row_layer_ms {
            self.tail_row_ms = (ms - rate * units).max(0.0) / n;
        }
        bundle.prompt_rows_done(gpus, &live.prompt, tile.end)?;
        self.release(&mut gpus.devices[0])?;
        hipfire_runtime::prefill_progress::report(
            tile.end - live.reused,
            live.prompt.len() - live.reused,
        );
        let logits = if last {
            let logits = request.read_logits(gpus)?;
            live.prompt_done = Some(Instant::now());
            bundle.reserve_decode(gpus, live.budget);
            Some(logits)
        } else {
            None
        };
        Ok(PromptSlice::Complete(tile.end, logits))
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
}
