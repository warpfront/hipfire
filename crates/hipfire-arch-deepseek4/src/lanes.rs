// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! DeepSeek V4's single-device autoregressive engine lanes.

use crate::deepseek4::{CompressorCachePlacement, DeepseekV4State};
use crate::forward;
use crate::spec_impl::Deepseek4Bundle;
use hipfire_runtime::batch_exact::ExactAck;
use hipfire_runtime::mesh_family::{DecodeOut, LanePick, LaneTransferError, MeshLanes};
use hipfire_runtime::multi_gpu::Gpus;
use hipfire_runtime::spec::Speculator;
use rdna_compute::replay::{ReplayBackendRequest, ReplayController, ReplayState};
use rdna_compute::scratch::scratch_growth_epoch;
use rdna_compute::{DType, Gpu};

const MAX_LANES: usize = 64;

struct Lane {
    state: DeepseekV4State,
    tag: Option<u64>,
    // A drained AR tape names this state's buffers and the shared scratch at this epoch.
    tape: Option<(u64, ReplayController)>,
}

impl Lane {
    fn swap_resident(&mut self, gpu: &mut Gpu, resident: &mut DeepseekV4State) {
        std::mem::swap(resident, &mut self.state);
        resident.ar_forward_warmed_up = false;
        self.state.ar_forward_warmed_up = false;
        gpu.invalidate_graph_state();
        let epoch = scratch_growth_epoch();
        let incoming = self.tape.take();
        let status = gpu.replay.state();
        if status == ReplayState::Fallback {
            return; // A poisoned controller must stay installed.
        }
        if !gpu.replay.automatic_lifecycle_enabled()
            || !gpu.replay.uses_pm4_transport()
            || gpu.replay.request() != ReplayBackendRequest::Auto
            || !matches!(status, ReplayState::Ready | ReplayState::Armed)
            || (status == ReplayState::Ready && !gpu.replay.prepared_pm4_plan_ready())
            || gpu.replay.binding_refresh_pending()
        {
            gpu.replay.rearm_after_layout_growth();
            return;
        }
        let incoming = incoming
            .filter(|(saved, tape)| *saved == epoch || tape.survived_scratch_growth(gpu, *saved));
        if status == ReplayState::Ready {
            // AR waits for PM4 completion before returning logits. Only idle tapes park.
            let next = incoming.map_or_else(
                || {
                    let mut next = ReplayController::from_config();
                    next.configure_model_default(true);
                    next.set_host_cpu_weights(gpu.owns_host_cpu_weights());
                    next
                },
                |(_, tape)| tape,
            );
            self.tape = Some((epoch, std::mem::replace(&mut gpu.replay, next)));
        } else if let Some((_, tape)) = incoming {
            gpu.replay = tape;
        }
        // A restored tape must not attest the previous request's replays.
        gpu.replay.begin_replay_observation_window();
    }
}

/// DeepSeek V4's independent autoregressive lane cache states.
pub struct Deepseek4Lanes {
    lanes: Vec<Lane>,
    sampled: bool,
}

impl Deepseek4Lanes {
    pub(crate) fn free_gpu(self, gpu: &mut Gpu) {
        for lane in self.lanes {
            drop(lane.tape);
            lane.state.free_gpu(gpu);
        }
    }
}

fn device(gpus: &mut Gpus) -> std::result::Result<&mut Gpu, LaneTransferError> {
    match gpus.devices.as_mut_slice() {
        [gpu] if gpu.quarantined().is_some() => Err(LaneTransferError::Transferred(
            "DeepSeek V4 device is quarantined".into(),
        )),
        [gpu] => Ok(gpu),
        _ => Err(LaneTransferError::Refused(
            "DeepSeek V4 engine lanes require one device".into(),
        )),
    }
}

impl Deepseek4Bundle {
    /// The loaded backend attests the P3 tensor map and device, not the filename.
    /// MQ2RXT shares that backend but did not run the Flash MQ2R lane gate.
    pub fn engine_auto_supported(&self) -> bool {
        self.weights.mq2r_backend.is_gfx1151()
            && !self.config.mq2rxt
            && self.config.num_hidden_layers == 43
            && self.config.num_experts_per_tok == 6
            && self.replicated_f32_cache()
    }

    fn replicated_f32_cache(&self) -> bool {
        self.state.compressor_cache_placement == CompressorCachePlacement::Replicated
            && self.state.compressor_cache_dtype == DType::F32
    }

    pub fn stage_engine_lanes(
        &mut self,
        gpu: &mut Gpu,
        n: usize,
        sampled: bool,
        drafter: Option<&mut dyn Speculator>,
    ) -> Result<(), String> {
        if self.lanes.is_some() {
            return Err("DeepSeek V4 engine lanes are already staged".into());
        }
        if drafter.is_some() {
            return Err("DeepSeek V4 engine lanes do not support speculation".into());
        }
        if !(2..=MAX_LANES).contains(&n) {
            return Err(format!(
                "DeepSeek V4 lane count {n} outside 2..={MAX_LANES}"
            ));
        }
        if hipfire_config::qwen4_lane_row_exact() != hipfire_config::LaneRowExact::Off {
            return Err("DeepSeek V4 engine lanes require serve.batch_exact=off".into());
        }
        if !gpu.arch_caps.is_gfx1151() || gpu.graphs.capture_mode || !self.replicated_f32_cache() {
            return Err(
                "DeepSeek V4 engine lanes require uncaptured gfx1151 with replicated F32 caches"
                    .into(),
            );
        }
        if self.state.n_tokens != 0 || !self.state.live_tokens.is_empty() {
            return Err("DeepSeek V4 engine lanes must be staged before serving".into());
        }

        if self.pbs.as_ref().is_none_or(|pbs| pbs.max_batch < n) {
            return Err(format!(
                "DeepSeek V4 lane width {n} exceeds its prefill scratch capacity"
            ));
        }
        let mut lanes = Vec::with_capacity(n);
        for _ in 0..n {
            let mut state = DeepseekV4State::new(&self.config)?;
            state.compressor_cache_backend = self.state.compressor_cache_backend;
            state.compressor_cache_placement = self.state.compressor_cache_placement;
            state.compressor_cache_dtype = self.state.compressor_cache_dtype;
            state.compressor_cache_access_devices = self.state.compressor_cache_access_devices;
            state.compressor_cache_access_count = self.state.compressor_cache_access_count;
            lanes.push(Lane {
                state,
                tag: None,
                tape: None,
            });
        }
        self.lanes = Some(Deepseek4Lanes { lanes, sampled });
        Ok(())
    }

    pub fn engine_lanes_sampled(&self) -> Option<bool> {
        self.lanes.as_ref().map(|lanes| lanes.sampled)
    }

    pub fn engine_lanes_exact(&self, row_budget: usize) -> Option<ExactAck> {
        self.lanes
            .as_ref()
            .map(|lanes| ExactAck::of(lanes.sampled, row_budget, |_, _, _| false))
    }
}

impl MeshLanes for Deepseek4Bundle {
    fn lane_capacity(&self) -> usize {
        self.lanes.as_ref().map_or(0, |lanes| lanes.lanes.len())
    }

    fn free_lanes(&self) -> usize {
        self.lanes.as_ref().map_or(0, |lanes| {
            lanes.lanes.iter().filter(|lane| lane.tag.is_none()).count()
        })
    }

    fn lane_rows(&self) -> usize {
        self.lane_capacity()
    }

    fn keeps_records(&self) -> bool {
        true
    }

    fn park(
        &mut self,
        gpus: &mut Gpus,
        tag: u64,
        prompt: &[u32],
        ran: &[u32],
        _seed: u32,
        _remaining: usize,
    ) -> std::result::Result<(), LaneTransferError> {
        let gpu = device(gpus)?;
        let position = prompt.len().checked_add(ran.len()).ok_or_else(|| {
            LaneTransferError::Refused("DeepSeek V4 lane position overflow".into())
        })?;
        if u64::try_from(position).ok() != Some(self.state.n_tokens) {
            return Err(LaneTransferError::Refused(format!(
                "DeepSeek V4 park: resident state has {} tokens, expected {position}",
                self.state.n_tokens
            )));
        }
        let lanes = self.lanes.as_mut().ok_or_else(|| {
            LaneTransferError::Refused("no DeepSeek V4 engine lanes staged".into())
        })?;
        if lanes.lanes.iter().any(|lane| lane.tag == Some(tag)) {
            return Err(LaneTransferError::Refused(format!(
                "DeepSeek V4 lane tag {tag} is already active"
            )));
        }
        let lane = lanes
            .lanes
            .iter_mut()
            .find(|lane| lane.tag.is_none())
            .ok_or_else(|| LaneTransferError::Refused("no free DeepSeek V4 engine lane".into()))?;

        self.state.live_tokens.clear();
        self.state.live_tokens.reserve(position);
        self.state.live_tokens.extend_from_slice(prompt);
        self.state.live_tokens.extend_from_slice(ran);
        lane.swap_resident(gpu, &mut self.state);
        lane.tag = Some(tag);
        self.state.n_tokens = 0;
        self.state.live_tokens.clear();
        Ok(())
    }

    fn unpark(
        &mut self,
        gpus: &mut Gpus,
        tag: u64,
        tokens: &[u32],
        drafter: Option<&mut dyn Speculator>,
    ) -> std::result::Result<(), LaneTransferError> {
        if drafter.is_some() {
            return Err(LaneTransferError::Refused(
                "DeepSeek V4 engine lanes do not support speculation".into(),
            ));
        }
        let gpu = device(gpus)?;
        let lanes = self.lanes.as_mut().ok_or_else(|| {
            LaneTransferError::Refused("no DeepSeek V4 engine lanes staged".into())
        })?;
        let lane = lanes
            .lanes
            .iter_mut()
            .find(|lane| lane.tag == Some(tag))
            .ok_or_else(|| {
                LaneTransferError::Refused(format!("no DeepSeek V4 lane holds {tag}"))
            })?;
        if usize::try_from(lane.state.n_tokens).ok() != Some(tokens.len())
            || lane.state.live_tokens != tokens
        {
            return Err(LaneTransferError::Refused(format!(
                "DeepSeek V4 lane {tag} does not hold exactly {} cached tokens",
                tokens.len()
            )));
        }

        lane.swap_resident(gpu, &mut self.state);
        lane.state.n_tokens = 0;
        lane.state.live_tokens.clear();
        lane.tag = None;
        Ok(())
    }

    fn step_lanes(
        &mut self,
        gpus: &mut Gpus,
        rows: &[(u64, u32, LanePick)],
    ) -> Result<Vec<DecodeOut>, String> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let gpu = device(gpus).map_err(|error| error.to_string())?;
        let lanes = self
            .lanes
            .as_mut()
            .ok_or("no DeepSeek V4 engine lanes staged")?;
        let pbs = self
            .pbs
            .as_mut()
            .ok_or("DeepSeek V4 lane scratch is missing")?;
        let width = lanes.lanes.len();
        if rows.len() > width {
            return Err("DeepSeek V4 epoch exceeds the staged lane count".into());
        }

        // Take each state once, in scheduler order. A duplicate tag cannot alias a row.
        let mut available: [Option<&mut Lane>; MAX_LANES] = [const { None }; MAX_LANES];
        for (slot, lane) in available.iter_mut().zip(&mut lanes.lanes) {
            *slot = Some(lane);
        }
        let mut tokens = [0; MAX_LANES];
        let mut states = Vec::with_capacity(rows.len());
        for (i, &(tag, token, _)) in rows.iter().enumerate() {
            let lane = available[..width]
                .iter_mut()
                .find(|slot| slot.as_ref().is_some_and(|lane| lane.tag == Some(tag)))
                .and_then(Option::take)
                .ok_or_else(|| format!("missing or duplicate DeepSeek V4 lane {tag}"))?;
            if lane.state.n_tokens != lane.state.live_tokens.len() as u64 {
                return Err(format!("DeepSeek V4 lane {tag} has stale token metadata"));
            }
            // The row forward can grow compressor buffers while its AR tape is parked.
            lane.tape = None;
            tokens[i] = token;
            states.push(&mut lane.state);
        }
        let result = forward::forward_lane_rows(
            &self.config,
            &self.weights,
            &mut states,
            gpu,
            pbs,
            &tokens[..rows.len()],
        );
        match result {
            Ok(logits) if logits.len() == rows.len() => {
                for (state, &(_, token, _)) in states.into_iter().zip(rows) {
                    state.live_tokens.push(token);
                }
                Ok(logits.into_iter().map(DecodeOut::Logits).collect())
            }
            failed => {
                // A failed dispatch can leave partial writes in every active cache.
                for &(tag, _, _) in rows {
                    self.free_lane(tag);
                }
                Err(failed
                    .err()
                    .unwrap_or_else(|| "wrong DeepSeek V4 logits row count".into()))
            }
        }
    }

    fn free_lane(&mut self, tag: u64) {
        if let Some(lane) = self
            .lanes
            .as_mut()
            .and_then(|lanes| lanes.lanes.iter_mut().find(|lane| lane.tag == Some(tag)))
        {
            lane.tag = None;
            lane.state.n_tokens = 0;
            lane.state.live_tokens.clear();
            lane.state.ar_forward_warmed_up = false;
        }
    }
}
