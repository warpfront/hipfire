// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Inkling-2's engine lanes ([`MeshLanes`]): one extra per-request state
//! (per-visit KV planes, conv histories, cursors and position tags) for each
//! request that decodes beside others.
//!
//! When two or more eligible rows decode in the same epoch and the load runs
//! the blocked prefill (`mixed`), [`MeshLanes::step_lanes`] runs one shared
//! forward over all of them ([`forward_lane_rows`]): every weight-bound op
//! (embed, AttnRes mix, controllers, dense projections, router, grouped MoE,
//! LM head) runs batched over `N` rows so the weights are read once, while
//! each lane's short conv and decode attention run against its own state at
//! its own position. Its rows can drift from the one-row decode (batched
//! GEMMs vs GEMVs).
//!
//! Rows of the row-exact class (`serve.batch_exact`), lone shared rows, and
//! loads without the blocked prefill run the one-row eager decode instead
//! ([`forward_decode_device_head`] / [`forward_decode_gpu`]), with the lane's
//! state swapped into the resident state for the step. The load's scratch,
//! decode arena and serve state stay put, so a one-row lane step is the
//! resident row of the same state (C1 == CN).
//!
//! A lane is never a conversation record ([`MeshLanes::keeps_records`]):
//! decode rows are not prefill rows ([`crate::session`]), so a finished lane
//! is freed.

use crate::arch_model::Inkling2Bundle;
use crate::gpu::{DecodeHealth, Inkling2GpuState};
use crate::gpu_prefill::{
    forward_decode_device_head, forward_decode_gpu, forward_lane_rows, prefill_chunk_rows,
    prefill_supported,
};
use hipfire_config::LaneRowExact;
use hipfire_runtime::mesh_family::{DecodeOut, LanePick, LaneTransferError, MeshLanes};
use hipfire_runtime::multi_gpu::executor::Result;
use hipfire_runtime::multi_gpu::Gpus;
use rdna_compute::{DType, Gpu, GpuTensor};

struct Lane {
    /// The lane's per-request state (only its request fields are used).
    state: Inkling2GpuState,
    /// The request holding the lane; `None` = free.
    tag: Option<u64>,
}

/// The staged lanes, the one-row device head for lone/exact greedy rows, and
/// the multi-lane device argmax slot buffer.
pub struct Inkling2Lanes {
    lanes: Vec<Lane>,
    /// One unpadded logits row for lone/exact greedy rows (no D2H/H2D).
    logits: GpuTensor,
    /// `[lanes.len()]` u32 argmax slots (raw bytes).
    top1: GpuTensor,
    /// Sampled requests may take a lane (`serve.batch_sampled`).
    sampled: bool,
    /// The load supports the blocked prefill over `>= 2` rows, so an epoch of
    /// 2+ shared rows runs [`forward_lane_rows`] in one forward.
    mixed: bool,
    /// `serve.batch_exact`: which rows keep the one-row decode.
    exact: LaneRowExact,
}

impl Inkling2Lanes {
    pub(crate) fn free_gpu(self, gpu: &mut Gpu) {
        for lane in self.lanes {
            if lane.state.decode_health() == DecodeHealth::Quarantined {
                // Unproven device retirement: never return its buffers to the pool.
                std::mem::forget(lane.state);
            } else {
                lane.state.free_gpu(gpu);
            }
        }
        let _ = gpu.free_tensor(self.logits);
        let _ = gpu.free_tensor(self.top1);
    }
}

/// Whether `lane` can accept a new parked request: free and not quarantined.
fn lane_is_parkable(lane: &Lane) -> bool {
    lane.tag.is_none() && lane.state.decode_health() != DecodeHealth::Quarantined
}

/// [`Inkling2Bundle::engine_lanes_exact`] of staged lanes: whether every
/// request admitted to the lanes runs the exact one-row forward.
fn lanes_exact(mixed: bool, sampled: bool, exact: LaneRowExact) -> bool {
    !mixed || exact == LaneRowExact::GreedySeeded || (exact == LaneRowExact::Greedy && !sampled)
}

/// Whether `pick` must stay on the one-row exact path under `mode`.
fn row_is_exact(mode: LaneRowExact, pick: LanePick) -> bool {
    match mode {
        LaneRowExact::Off => false,
        LaneRowExact::Greedy => pick != LanePick::SampledLogits,
        LaneRowExact::GreedySeeded => true,
    }
}

/// Indices into `rows` that can share a batched multi-lane forward.
fn shared_row_indices(mode: LaneRowExact, picks: &[LanePick]) -> Vec<usize> {
    picks
        .iter()
        .enumerate()
        .filter_map(|(i, &pick)| (!row_is_exact(mode, pick)).then_some(i))
        .collect()
}

/// Copy a host logits row into the device tensor `logits`.
pub(crate) fn upload_row(gpu: &mut Gpu, row: &[f32], logits: &GpuTensor) -> Result<()> {
    // SAFETY: an f32 slice viewed as its bytes (no padding, u8 align 1).
    let bytes = unsafe { std::slice::from_raw_parts(row.as_ptr().cast::<u8>(), row.len() * 4) };
    gpu.memcpy_htod_auto(&logits.buf, bytes)
        .map_err(|e| format!("inkling2 logits upload: {e:?}"))
}

/// Device argmax of `logits` (`unpadded_vocab_size` F32) into the first 4
/// bytes of `top1_buf`.
fn argmax_device_row(
    gpu: &mut Gpu,
    logits: &GpuTensor,
    top1_buf: &GpuTensor,
    vocab: usize,
) -> Result<u32> {
    let slot = GpuTensor {
        buf: top1_buf.buf.byte_view(0, 4),
        shape: vec![4],
        dtype: DType::Raw,
    };
    gpu.argmax_f32_batched(logits, &slot, vocab, 1)
        .map_err(|e| format!("inkling2 argmax: {e:?}"))?;
    let bytes = gpu
        .download_raw_bytes(&slot)
        .map_err(|e| format!("inkling2 argmax readback: {e:?}"))?;
    bytes
        .get(..4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .ok_or_else(|| "inkling2 argmax readback is short".to_string())
}

/// Copy the request state of `src` (written rows, conv, host cursors) into
/// `dst`, a state of the same shape.
fn copy_request_state(
    gpu: &mut Gpu,
    dst: &mut Inkling2GpuState,
    src: &Inkling2GpuState,
) -> Result<()> {
    let position = src.seq_pos;
    for v in 0..src.visit_rows.len() {
        let ring = src.visit_rows[v];
        let planes = src.k_cache[v].iter().chain(&src.v_cache[v]);
        let targets = dst.k_cache[v].iter().chain(&dst.v_cache[v]);
        for (d, s) in targets.zip(planes) {
            let bytes = position.min(ring) * (s.byte_size() / ring);
            gpu.memcpy_dtod_at_auto(&d.buf, 0, &s.buf, 0, bytes)
                .map_err(|e| format!("inkling2 lane KV copy: {e:?}"))?;
        }
        gpu.memcpy_dtod_at_auto(
            &dst.conv[v].buf,
            0,
            &src.conv[v].buf,
            0,
            src.conv[v].byte_size(),
        )
        .map_err(|e| format!("inkling2 lane conv copy: {e:?}"))?;
    }
    dst.visit_cap.clone_from(&src.visit_cap);
    dst.visit_pos_tags.clone_from(&src.visit_pos_tags);
    dst.seq_pos = position;
    Ok(())
}

/// Borrow distinct `lanes[indices[k]].state` mutably in the order of `indices`.
fn borrow_lane_states_mut<'a>(
    lanes: &'a mut [Lane],
    indices: &[usize],
) -> Result<Vec<&'a mut Inkling2GpuState>> {
    let mut order: Vec<(usize, usize)> = indices
        .iter()
        .enumerate()
        .map(|(pos, &idx)| (idx, pos))
        .collect();
    order.sort_unstable_by_key(|&(idx, _)| idx);
    for w in order.windows(2) {
        if w[0].0 == w[1].0 {
            return Err(format!(
                "inkling2 lane decode: duplicate lane index {} in one epoch",
                w[0].0
            ));
        }
    }
    let mut slots: Vec<Option<&'a mut Inkling2GpuState>> =
        (0..indices.len()).map(|_| None).collect();
    let mut next = 0usize;
    for (idx, lane) in lanes.iter_mut().enumerate() {
        if next < order.len() && order[next].0 == idx {
            slots[order[next].1] = Some(&mut lane.state);
            next += 1;
        }
    }
    if next != order.len() {
        return Err("inkling2 lane decode: lane index out of range".into());
    }
    Ok(slots.into_iter().map(|s| s.expect("filled")).collect())
}

impl Inkling2Bundle {
    /// Stage `n` engine lanes, each a request state shaped like the resident
    /// one; `sampled` admits sampled requests to them. AR only: a load with
    /// a speculator keeps its legacy loop, so its caller refuses before this.
    pub fn stage_engine_lanes(&mut self, gpu: &mut Gpu, n: usize, sampled: bool) -> Result<()> {
        if n == 0 {
            return Err("inkling2 engine lanes need at least one lane".into());
        }
        let mixed = prefill_supported(self, gpu)
            && (2..=64).contains(&n)
            && prefill_chunk_rows(self, gpu) >= n;
        let cfg = self.config.clone();
        let gs = self
            .gpu_state
            .as_mut()
            .ok_or("inkling2 engine lanes need the GPU state")?;
        if gs.lanes.is_some() {
            return Err("inkling2 engine lanes are already staged".into());
        }
        let attn_fa2 = gs.attn_fa2;
        let vocab = cfg.unpadded_vocab_size;
        let logits = gpu
            .zeros(&[vocab], DType::F32)
            .map_err(|e| format!("inkling2 lane logits: {e:?}"))?;
        let top1 = match gpu.zeros(&[n * std::mem::size_of::<u32>()], DType::Raw) {
            Ok(top1) => top1,
            Err(e) => {
                let _ = gpu.free_tensor(logits);
                return Err(format!("inkling2 lane argmax slot: {e:?}"));
            }
        };
        let mut staged = Inkling2Lanes {
            lanes: Vec::with_capacity(n),
            logits,
            top1,
            sampled,
            mixed,
            exact: hipfire_config::qwen4_lane_row_exact(),
        };
        for _ in 0..n {
            match Inkling2GpuState::new_with_max_seq(gpu, &cfg, gs.max_seq, gs.kv_codec) {
                Ok(mut state) => {
                    state.attn_fa2 = attn_fa2;
                    staged.lanes.push(Lane { state, tag: None });
                }
                Err(e) => {
                    staged.free_gpu(gpu);
                    return Err(format!("inkling2 lane state: {e}"));
                }
            }
        }
        gs.lanes = Some(staged);
        Ok(())
    }

    /// The staged lanes' `sampled` flag; `None` without lanes.
    pub fn engine_lanes_sampled(&self) -> Option<bool> {
        self.gpu_state.as_ref()?.lanes.as_ref().map(|l| l.sampled)
    }

    /// Whether all requests admitted to the staged lanes use the exact one-row
    /// decode; `None` without lanes.
    pub fn engine_lanes_exact(&self) -> Option<bool> {
        self.gpu_state
            .as_ref()?
            .lanes
            .as_ref()
            .map(|l| lanes_exact(l.mixed, l.sampled, l.exact))
    }

    fn staged(&self) -> Option<&Inkling2Lanes> {
        self.gpu_state.as_ref()?.lanes.as_ref()
    }
}

impl MeshLanes for Inkling2Bundle {
    fn lane_capacity(&self) -> usize {
        self.staged().map_or(0, |staged| staged.lanes.len())
    }

    fn free_lanes(&self) -> usize {
        self.staged().map_or(0, |staged| {
            staged
                .lanes
                .iter()
                .filter(|lane| lane_is_parkable(lane))
                .count()
        })
    }

    /// One epoch steps every decoding lane.
    fn lane_rows(&self) -> usize {
        self.lane_capacity()
    }

    fn keeps_records(&self) -> bool {
        false
    }

    /// Copy the resident request into a free lane; the prompt's snapshots
    /// publish now (as on a client cancel), and the resident state resets.
    fn park(
        &mut self,
        gpus: &mut Gpus,
        tag: u64,
        prompt: &[u32],
        ran: &[u32],
        _seed: u32,
        _remaining: usize,
    ) -> std::result::Result<(), LaneTransferError> {
        let gpu = crate::mesh_family::device(gpus)?;
        let position = prompt.len() + ran.len();
        let gs = self
            .gpu_state
            .as_mut()
            .ok_or("inkling2 park: no GPU state")?;
        gs.check_decode_health()
            .map_err(|e| LaneTransferError::Refused(e.into()))?;
        if gs.seq_pos != position {
            return Err(LaneTransferError::Refused(format!(
                "park: the resident state sits at {}, not after its {position} tokens",
                gs.seq_pos
            )));
        }
        let mut staged = gs.lanes.take().ok_or("no inkling2 engine lanes staged")?;
        let copied = match staged.lanes.iter_mut().find(|lane| lane_is_parkable(lane)) {
            None => Err(LaneTransferError::Refused(
                "no free inkling2 engine lane".into(),
            )),
            // A failed copy may have written the lane: it stays free, the
            // resident state is untouched. Reset a previously latched lane
            // before copying fresh state into it.
            Some(lane) => {
                let ready = if lane.state.check_decode_health().is_err() {
                    lane.state.reset_session_state(gpu)
                } else {
                    Ok(())
                };
                ready
                    .and_then(|()| copy_request_state(gpu, &mut lane.state, gs))
                    .map(|()| lane.tag = Some(tag))
                    .map_err(LaneTransferError::Refused)
            }
        };
        gs.lanes = Some(staged);
        copied?;
        if let Some(session) = gs.session.as_mut() {
            session.publish_captures();
            session.forget_live();
        }
        gs.reset_session_state(gpu)
            .map_err(LaneTransferError::Transferred)?;
        self.state.seq_pos = 0;
        Ok(())
    }

    fn unpark(
        &mut self,
        _gpus: &mut Gpus,
        tag: u64,
        _tokens: &[u32],
        _drafter: Option<&mut dyn hipfire_runtime::spec::Speculator>,
    ) -> std::result::Result<(), LaneTransferError> {
        Err(LaneTransferError::Refused(format!(
            "inkling2 lane {tag} is not a conversation record"
        )))
    }

    fn step_lanes(
        &mut self,
        gpus: &mut Gpus,
        rows: &[(u64, u32, LanePick)],
    ) -> Result<Vec<DecodeOut>> {
        let gpu = crate::mesh_family::device(gpus)?;
        let mut staged = self
            .gpu_state
            .as_mut()
            .and_then(|gs| gs.lanes.take())
            .ok_or("no inkling2 engine lanes staged")?;
        let result = (|| -> Result<Vec<DecodeOut>> {
            let lane_of = rows
                .iter()
                .map(|&(tag, ..)| {
                    staged
                        .lanes
                        .iter()
                        .position(|lane| lane.tag == Some(tag))
                        .ok_or_else(|| format!("no inkling2 lane holds request {tag}"))
                })
                .collect::<Result<Vec<_>>>()?;
            let picks: Vec<LanePick> = rows.iter().map(|&(_, _, pick)| pick).collect();
            let shared = shared_row_indices(staged.exact, &picks);
            let mut outs: Vec<Option<DecodeOut>> = rows.iter().map(|_| None).collect();
            if staged.mixed && shared.len() >= 2 {
                let shared_lanes: Vec<usize> = shared.iter().map(|&i| lane_of[i]).collect();
                let tokens: Vec<u32> = shared.iter().map(|&i| rows[i].1).collect();
                let need_logits: Vec<bool> = shared
                    .iter()
                    .map(|&i| rows[i].2 != LanePick::Top1)
                    .collect();
                let gw = self
                    .gpu_weights
                    .as_ref()
                    .ok_or("inkling2 lane decode: no GPU weights")?;
                let gs = self
                    .gpu_state
                    .as_ref()
                    .ok_or("inkling2 lane decode: no GPU state")?;
                let scratch = gs
                    .prefill_scratch
                    .as_ref()
                    .ok_or("inkling2 lane decode: no prefill scratch")?;
                let routes = gs.prefill_routes;
                let mut lane_states = borrow_lane_states_mut(&mut staged.lanes, &shared_lanes)?;
                let mixed_outs = forward_lane_rows(
                    &self.config,
                    gw,
                    scratch,
                    routes,
                    gpu,
                    &mut lane_states,
                    &tokens,
                    &need_logits,
                    &staged.top1,
                )?;
                for (&i, out) in shared.iter().zip(mixed_outs) {
                    outs[i] = Some(out);
                }
            }
            let vocab = self.config.unpadded_vocab_size;
            for (i, &(_, token, pick)) in rows.iter().enumerate() {
                if outs[i].is_some() {
                    continue;
                }
                let lane = &mut staged.lanes[lane_of[i]];
                let gs = self
                    .gpu_state
                    .as_mut()
                    .ok_or("inkling2 lane: no GPU state")?;
                gs.swap_request_state(&mut lane.state);
                let position = gs.seq_pos;
                let out = match pick {
                    LanePick::Top1 => {
                        forward_decode_device_head(self, gpu, token, position, &staged.logits)
                            .and_then(|()| {
                                argmax_device_row(gpu, &staged.logits, &staged.top1, vocab)
                            })
                            .map(DecodeOut::Top1)
                    }
                    LanePick::GreedyLogits | LanePick::SampledLogits => {
                        forward_decode_gpu(self, gpu, token, position).map(DecodeOut::Logits)
                    }
                };
                if let Some(gs) = self.gpu_state.as_mut() {
                    gs.swap_request_state(&mut lane.state);
                }
                outs[i] = Some(out?);
            }
            Ok(outs.into_iter().map(|o| o.expect("filled")).collect())
        })();
        if let Some(gs) = self.gpu_state.as_mut() {
            gs.lanes = Some(staged);
        }
        result
    }

    fn free_lane(&mut self, tag: u64) {
        if let Some(lane) = self
            .gpu_state
            .as_mut()
            .and_then(|gs| gs.lanes.as_mut())
            .and_then(|staged| staged.lanes.iter_mut().find(|lane| lane.tag == Some(tag)))
        {
            lane.tag = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lanes_exact_matches_mixed_sampled_and_mode() {
        for sampled in [false, true] {
            for mode in [
                LaneRowExact::Off,
                LaneRowExact::Greedy,
                LaneRowExact::GreedySeeded,
            ] {
                assert!(lanes_exact(false, sampled, mode));
            }
        }
        assert!(!lanes_exact(true, false, LaneRowExact::Off));
        assert!(!lanes_exact(true, true, LaneRowExact::Off));
        assert!(lanes_exact(true, false, LaneRowExact::Greedy));
        assert!(!lanes_exact(true, true, LaneRowExact::Greedy));
        assert!(lanes_exact(true, false, LaneRowExact::GreedySeeded));
        assert!(lanes_exact(true, true, LaneRowExact::GreedySeeded));
    }

    #[test]
    fn shared_row_indices_honors_batch_exact_mode() {
        let picks = [
            LanePick::Top1,
            LanePick::GreedyLogits,
            LanePick::SampledLogits,
            LanePick::Top1,
        ];
        assert_eq!(
            shared_row_indices(LaneRowExact::Off, &picks),
            vec![0, 1, 2, 3]
        );
        assert_eq!(shared_row_indices(LaneRowExact::Greedy, &picks), vec![2]);
        assert!(shared_row_indices(LaneRowExact::GreedySeeded, &picks).is_empty());
    }

    #[test]
    fn borrow_lane_states_mut_reorders_and_rejects_duplicates_and_oob() {
        let mut lanes: Vec<Lane> = (0..4)
            .map(|pos| {
                let mut state = Inkling2GpuState::cpu_stub();
                state.seq_pos = pos * 10 + 1;
                Lane { state, tag: None }
            })
            .collect();

        // Out-of-order indices preserve the requested order and allow independent mutation.
        {
            let mut borrowed = borrow_lane_states_mut(&mut lanes, &[3, 1, 0]).unwrap();
            let positions: Vec<usize> = borrowed.iter().map(|s| s.seq_pos).collect();
            assert_eq!(positions, vec![31, 11, 1]);
            borrowed[0].seq_pos += 100;
            borrowed[1].seq_pos += 200;
            borrowed[2].seq_pos += 300;
        }
        assert_eq!(lanes[3].state.seq_pos, 131);
        assert_eq!(lanes[1].state.seq_pos, 211);
        assert_eq!(lanes[0].state.seq_pos, 301);
        assert_eq!(lanes[2].state.seq_pos, 21);

        // Duplicate lane index is refused.
        let dup = borrow_lane_states_mut(&mut lanes, &[2, 0, 2])
            .err()
            .expect("duplicate lane index should fail");
        assert!(dup.contains("duplicate"), "{dup}");

        // Out-of-range lane index is refused.
        let oob = borrow_lane_states_mut(&mut lanes, &[1, 4])
            .err()
            .expect("out-of-range lane index should fail");
        assert!(oob.contains("out of range"), "{oob}");
    }

    #[test]
    fn quarantined_lane_is_excluded_from_parkable_lanes() {
        let mut lanes: Vec<Lane> = (0..3)
            .map(|_| Lane {
                state: Inkling2GpuState::cpu_stub(),
                tag: None,
            })
            .collect();
        lanes[0].state.latch_decode_quarantined("join failed");
        lanes[1].state.latch_decode_needs_reset("step failed");
        lanes[2].tag = Some(7);

        // Lane 0 is Quarantined (unparkable), lane 1 is NeedsReset (parkable
        // after reset_session_state), lane 2 is occupied.
        assert!(!lane_is_parkable(&lanes[0]));
        assert!(lane_is_parkable(&lanes[1]));
        assert!(!lane_is_parkable(&lanes[2]));
        let picked = lanes.iter().position(lane_is_parkable);
        assert_eq!(picked, Some(1));
    }
}
