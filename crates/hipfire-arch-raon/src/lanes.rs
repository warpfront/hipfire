// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Björn Bösel

//! Descriptor bindings for the runtime lane store. Each slot owns a full
//! recurrent slab and latent caches. Only the verify tape is shared.

use crate::forward::{forward_lanes, readout_logits, DflashCapture};
use crate::state::{RaonState, RaonStateSnapshot};
use crate::RaonBundle;
use hipfire_config::LaneRowExact;
use hipfire_runtime::lane_store::{LaneAlloc, LaneBackingPolicy, LaneStateFamily, LaneStore};
use hipfire_runtime::mesh_family::{
    EpochRecipe, LaneCapture, LaneRows, LaneSlots, LaneTransferError,
};
use hipfire_runtime::multi_gpu::Gpus;
use hipfire_runtime::spec::SpecTarget;
use rdna_compute::tensor_ops::{argmax_f32, ArgmaxF32};
use rdna_compute::{DType, Gpu};

#[derive(Default)]
pub(crate) struct RaonLanes {
    pub store: Option<LaneStore>,
    pub states: Vec<RaonState>,
    pub snapshots: Vec<RaonStateSnapshot>,
    pub verify_rows: usize,
    pub spans: Vec<(usize, usize, usize)>,
}

impl RaonLanes {
    pub fn free(self, gpu: &mut Gpu) {
        if let Some(store) = self.store {
            store.free_gpu(gpu);
        }
        for snapshot in self.snapshots {
            let _ = snapshot.free_gpu(gpu);
        }
        for state in self.states {
            let _ = state.free_gpu(gpu);
        }
    }
}

impl LaneStateFamily for RaonBundle {
    fn lane_slots(&self, _: &mut Gpu, _: usize) -> Result<LaneSlots, String> {
        Ok(LaneSlots {
            arenas: Vec::new(),
            lane_capacity: self.max_seq(),
        })
    }

    fn alloc_lane_state(
        &mut self,
        gpu: &mut Gpu,
        n: usize,
        _: &LaneSlots,
        _: LaneRowExact,
    ) -> Result<LaneAlloc, String> {
        let mut staged = RaonLanes {
            states: Vec::with_capacity(n),
            spans: Vec::with_capacity(n),
            ..Default::default()
        };
        for _ in 0..n {
            let slot = RaonState::new_with_backend(
                gpu,
                self.state.dims(),
                self.max_seq(),
                self.state.backend(),
            );
            match slot {
                Ok(mut state) => {
                    state.set_mirror_budget_rows(self.state.mirror_budget_rows());
                    staged.states.push(state);
                }
                Err(e) => {
                    staged.free(gpu);
                    return Err(e);
                }
            }
            if self.spec.layers().is_some() {
                match self.state.snapshot_alloc(gpu) {
                    Ok(snapshot) => staged.snapshots.push(snapshot),
                    Err(e) => {
                        staged.free(gpu);
                        return Err(e);
                    }
                }
            }
        }
        self.lanes = staged;
        Ok(LaneAlloc {
            policy: LaneBackingPolicy::DescriptorSwap,
            shared: true,
        })
    }

    fn free_lane_state(&mut self, gpu: &mut Gpu) {
        std::mem::take(&mut self.lanes).free(gpu);
    }

    fn lane_store(&self) -> Option<&LaneStore> {
        self.lanes.store.as_ref()
    }
    fn lane_store_mut(&mut self) -> &mut Option<LaneStore> {
        &mut self.lanes.store
    }

    fn transfer_to_lane(
        &mut self,
        gpus: &mut Gpus,
        lane: usize,
        rows: usize,
        _: &[u32],
        _: &[u32],
    ) -> Result<(), LaneTransferError> {
        if self.n_tokens() != rows {
            return Err("Raon lane position differs from resident state".into());
        }
        let slot = self
            .lanes
            .states
            .get_mut(lane)
            .ok_or("Raon lane not staged")?;
        // Clear only the free owner. A refusal must leave the request resident.
        slot.reset(&mut gpus.devices[0])?;
        std::mem::swap(&mut self.state, slot);
        Ok(())
    }

    fn prepare_window_lane(&mut self, gpu: &mut Gpu, lane: usize) -> Result<(), String> {
        self.lanes.states[lane].snapshot_into(gpu, &mut self.lanes.snapshots[lane])
    }

    fn swap_window_lane(&mut self, lane: usize, _: usize) -> &mut dyn SpecTarget {
        std::mem::swap(&mut self.state, &mut self.lanes.states[lane]);
        self
    }

    fn verify_lanes(
        &mut self,
        gpu: &mut Gpu,
        tokens: &[u32],
        rows: &LaneRows<'_>,
        picks: &mut Vec<u32>,
    ) -> Result<(), String> {
        let LaneCapture::Hidden(dst) = rows.capture else {
            return Err("Raon DFlash2 requires feature capture".into());
        };
        self.bind_spans(rows, tokens.len())?;
        let n = tokens.len();
        self.ensure_head_buffers(gpu, n)?;
        self.ensure_rda_ring(gpu, n)?;
        for &(lane, _, _) in &self.lanes.spans {
            self.lanes.states[lane].snapshot_into(gpu, &mut self.lanes.snapshots[lane])?;
        }
        let layers = self.spec.layers().ok_or("Raon DFlash2 capture not armed")?;
        let capture = DflashCapture {
            layers,
            dst,
            row0: 0,
        };
        forward_lanes(
            gpu,
            &self.config,
            &self.weights,
            &mut self.scratch,
            &mut self.work,
            &mut self.lanes.states,
            &self.lanes.spans,
            tokens,
            Some(capture),
            self.spec.ring(),
        )?;
        self.lanes.verify_rows = n;
        let (logits, _) = self.spec.verify_head().expect("head just sized");
        readout_logits(
            &self.config,
            &self.weights,
            &mut self.scratch,
            &mut self.work,
            gpu,
            0,
            n,
            &logits.try_sub_offset(0, n * self.config.vocab)?,
        )?;
        *picks = self.verify_picks(gpu, n, false)?;
        Ok(())
    }

    fn commit_verify_lanes(
        &mut self,
        gpu: &mut Gpu,
        kept: &[(usize, usize, usize, usize)],
    ) -> Result<(), String> {
        self.rollback_lanes(gpu, kept)
    }

    fn trim_singleton_window_lane(
        &mut self,
        gpu: &mut Gpu,
        lane: usize,
        start: usize,
        kept: &[u32],
    ) -> Result<(), String> {
        let snapshot = &self.lanes.snapshots[lane];
        if snapshot.n_tokens() != start {
            return Err("Raon trim needs the last window snapshot".into());
        }
        self.lanes.states[lane].restore(gpu, snapshot)?;
        std::mem::swap(&mut self.state, &mut self.lanes.states[lane]);
        let result = self.forward_chunk(gpu, kept, false);
        std::mem::swap(&mut self.state, &mut self.lanes.states[lane]);
        result
    }
}

impl RaonBundle {
    fn bind_spans(&mut self, rows: &LaneRows<'_>, n: usize) -> Result<(), String> {
        let slots = rows.row_slot.ok_or("Raon requires compact lane rows")?;
        if slots.len() != n || rows.positions.len() != n {
            return Err("Raon needs one lane and position per token".into());
        }
        bind_spans(&mut self.lanes.spans, slots, rows.positions, |lane| {
            self.lanes.states.get(lane).map(RaonState::n_tokens)
        })
    }

    pub(crate) fn decode_lanes(
        &mut self,
        gpu: &mut Gpu,
        tokens: &[u32],
        rows: &LaneRows<'_>,
    ) -> Result<(), String> {
        let LaneCapture::Head { output, .. } = rows.capture else {
            return Err("Raon AR lanes require a head".into());
        };
        let n = tokens.len();
        let vocab = self.config.vocab;
        let logits = output.logits.try_sub_offset(0, n * vocab)?;
        if rows.recipe == EpochRecipe::ExactLaneRows {
            hipfire_dispatch::pipeline::singleton::run(
                tokens,
                rows.positions,
                rows.row_slot,
                |row, lane, token, pos| {
                    let slot = self
                        .lanes
                        .states
                        .get_mut(lane)
                        .ok_or("Raon lane not staged")?;
                    if slot.n_tokens() != pos {
                        return Err("Raon exact lane position mismatch".into());
                    }
                    std::mem::swap(&mut self.state, slot);
                    let result = self.decode_step(gpu, token);
                    std::mem::swap(&mut self.state, &mut self.lanes.states[lane]);
                    result?;
                    let dst = logits.try_sub_offset(row * vocab, vocab)?;
                    gpu.memcpy_dtod_auto(&dst.buf, &self.logits().buf, vocab * 4)
                        .map_err(|e| format!("Raon lane logits: {e:?}"))
                },
            )?;
        } else {
            self.bind_spans(rows, n)?;
            forward_lanes(
                gpu,
                &self.config,
                &self.weights,
                &mut self.scratch,
                &mut self.work,
                &mut self.lanes.states,
                &self.lanes.spans,
                tokens,
                None,
                None,
            )?;
            readout_logits(
                &self.config,
                &self.weights,
                &mut self.scratch,
                &mut self.work,
                gpu,
                0,
                n,
                &logits,
            )?;
        }
        if let Some(top1) = output.top1 {
            let mut indices = top1.try_sub_offset(0, n)?;
            indices.dtype = DType::Raw;
            indices.shape = vec![n * 4];
            argmax_f32(
                gpu,
                &ArgmaxF32 {
                    logits: &logits,
                    indices: &indices,
                    rows: n,
                    vocab,
                },
            )
            .map_err(|e| format!("Raon lane argmax: {e:?}"))?;
        }
        Ok(())
    }
}

fn bind_spans(
    spans: &mut Vec<(usize, usize, usize)>,
    slots: &[usize],
    positions: &[usize],
    position: impl Fn(usize) -> Option<usize>,
) -> Result<(), String> {
    spans.clear();
    let mut row = 0;
    let mut seen = 0u64;
    for block in slots.chunk_by(|a, b| a == b) {
        let lane = block[0];
        let start = position(lane).ok_or("Raon lane not staged")?;
        let end = row + block.len();
        if seen & (1 << lane) != 0
            || positions[row..end]
                .iter()
                .copied()
                .ne(start..start + block.len())
        {
            return Err("Raon expects one contiguous block at each lane's position".into());
        }
        seen |= 1 << lane;
        spans.push((lane, row, block.len()));
        row = end;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn unequal_windows_use_local_positions_and_packed_tape_offsets() {
        let mut spans = Vec::new();
        let pos = |lane: usize| [40, 13, 7].get(lane).copied();
        super::bind_spans(&mut spans, &[2, 2, 0], &[7, 8, 40], pos).unwrap();
        assert_eq!(spans, [(2, 0, 2), (0, 2, 1)]);
        assert!(super::bind_spans(&mut spans, &[2, 2, 0], &[7, 8, 9], pos).is_err());
        assert!(super::bind_spans(&mut spans, &[2, 0, 2], &[7, 40, 7], pos).is_err());
    }
}
