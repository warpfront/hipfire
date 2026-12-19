// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! DeepSeek V4's single-device autoregressive engine lanes.

use crate::deepseek4::{CompressorCachePlacement, DeepseekV4State};
use crate::forward;
use crate::spec_impl::Deepseek4Bundle;
use hipfire_config::LaneRowExact;
use hipfire_runtime::lane_store::{
    LaneAlloc, LaneBackingPolicy, LaneDrafter, LaneEpoch, LaneStateFamily, LaneStore,
};
use hipfire_runtime::mesh_family::{DecodeOut, LanePick, LaneRows, LaneSlots, LaneTransferError};
use hipfire_runtime::multi_gpu::Gpus;
use hipfire_runtime::spec::{SpecTarget, Speculator};
use rdna_compute::replay::{ReplayBackendRequest, ReplayController, ReplayState};
use rdna_compute::scratch::scratch_growth_epoch;
use rdna_compute::{DType, Gpu};

const MAX_LANES: usize = 64;

struct Lane {
    state: DeepseekV4State,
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
#[derive(Default)]
pub struct Deepseek4Lanes {
    lanes: Vec<Lane>,
    store: Option<LaneStore>,
}

impl Deepseek4Lanes {
    pub(crate) fn free_gpu(self, gpu: &mut Gpu) {
        for lane in self.lanes {
            drop(lane.tape);
            lane.state.free_gpu(gpu);
        }
        if let Some(store) = self.store {
            store.free_gpu(gpu);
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
}

impl LaneStateFamily for Deepseek4Bundle {
    fn lane_slots(&self, _gpu: &mut Gpu, _n: usize) -> Result<LaneSlots, String> {
        // G9 owns the SWA, compressor and indexer buffers in each descriptor.
        Ok(LaneSlots {
            arenas: Vec::new(),
            lane_capacity: self.config.max_position_embeddings,
        })
    }

    fn alloc_lane_state(
        &mut self,
        gpu: &mut Gpu,
        n: usize,
        _slots: &LaneSlots,
        exact: LaneRowExact,
    ) -> Result<LaneAlloc, String> {
        if !(2..=MAX_LANES).contains(&n) {
            return Err(format!(
                "DeepSeek V4 lane count {n} outside 2..={MAX_LANES}"
            ));
        }
        if exact != LaneRowExact::Off {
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
            lanes.push(Lane { state, tape: None });
        }
        self.lanes.lanes = lanes;
        Ok(LaneAlloc {
            policy: LaneBackingPolicy::DescriptorSwap,
            shared: true,
        })
    }

    fn free_lane_state(&mut self, gpu: &mut Gpu) {
        std::mem::take(&mut self.lanes).free_gpu(gpu);
    }

    fn lane_store(&self) -> Option<&LaneStore> {
        self.lanes.store.as_ref()
    }

    fn lane_store_mut(&mut self) -> &mut Option<LaneStore> {
        &mut self.lanes.store
    }

    fn keeps_records(&self) -> bool {
        true
    }

    fn transfer_to_lane(
        &mut self,
        gpus: &mut Gpus,
        lane: usize,
        rows: usize,
        prompt: &[u32],
        ran: &[u32],
    ) -> std::result::Result<(), LaneTransferError> {
        if rows != prompt.len() + ran.len() {
            return Err(LaneTransferError::Refused(format!(
                "DeepSeek V4 lane transfer of {rows} rows needs their tokens"
            )));
        }
        let gpu = device(gpus)?;
        let lane = self.lanes.lanes.get_mut(lane).ok_or("invalid G9 lane")?;
        self.state.live_tokens.clear();
        self.state.live_tokens.reserve(prompt.len() + ran.len());
        self.state.live_tokens.extend_from_slice(prompt);
        self.state.live_tokens.extend_from_slice(ran);
        lane.swap_resident(gpu, &mut self.state);
        self.state.n_tokens = 0;
        self.state.live_tokens.clear();
        Ok(())
    }

    fn transfer_to_resident(
        &mut self,
        gpus: &mut Gpus,
        lane: usize,
        tokens: &[u32],
        drafter: Option<&mut dyn Speculator>,
    ) -> std::result::Result<(), LaneTransferError> {
        if drafter.is_some() {
            return Err(LaneTransferError::Refused(
                "DeepSeek V4 engine lanes do not support speculation".into(),
            ));
        }
        let gpu = device(gpus)?;
        let lane = self.lanes.lanes.get_mut(lane).ok_or("invalid G9 lane")?;
        if lane.state.n_tokens != tokens.len() as u64 || lane.state.live_tokens != tokens {
            return Err(LaneTransferError::Refused(
                "DeepSeek V4 requires the full cached token sequence".into(),
            ));
        }

        lane.swap_resident(gpu, &mut self.state);
        lane.state.n_tokens = 0;
        lane.state.live_tokens.clear();
        Ok(())
    }

    /// DeepSeek V4 lanes run no speculative windows: staging with a drafter fails.
    fn runs_windows(&self) -> bool {
        false
    }

    fn fork_drafter(
        &self,
        _gpu: &mut Gpu,
        _spec: &mut dyn Speculator,
    ) -> Result<Box<dyn LaneDrafter>, String> {
        Err("DeepSeek V4 engine lanes do not support speculation".into())
    }

    fn swap_window_lane(&mut self, _lane: usize, _position: usize) -> &mut dyn SpecTarget {
        unreachable!("DeepSeek V4 engine lanes run no speculative windows (runs_windows is false)")
    }

    fn verify_lanes(
        &mut self,
        _gpu: &mut Gpu,
        _tokens: &[u32],
        _rows: &LaneRows<'_>,
        _picks: &mut Vec<u32>,
    ) -> Result<(), String> {
        Err("DeepSeek V4 engine lanes do not support speculation".into())
    }
}

impl LaneEpoch for Deepseek4Bundle {
    fn resident_position(&self) -> usize {
        self.state.n_tokens as usize
    }

    fn device_head_vocab(&self) -> Option<usize> {
        // The typed G9 forward returns host logits, including for greedy rows.
        None
    }

    fn run_lane_step(
        &mut self,
        store: &LaneStore,
        gpus: &mut Gpus,
        indices: &[usize],
        rows: &[(u64, u32, LanePick)],
    ) -> Result<Vec<DecodeOut>, String> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let gpu = device(gpus).map_err(|error| error.to_string())?;
        let lanes = &mut self.lanes.lanes;
        let pbs = self
            .pbs
            .as_mut()
            .ok_or("DeepSeek V4 lane scratch is missing")?;
        if indices.len() != rows.len() || rows.len() > lanes.len() {
            return Err("DeepSeek V4 epoch exceeds the staged lane count".into());
        }

        // Take each state once, in scheduler order. A duplicate tag cannot alias a row.
        let mut available: [Option<&mut Lane>; MAX_LANES] = [const { None }; MAX_LANES];
        for (slot, lane) in available.iter_mut().zip(lanes) {
            *slot = Some(lane);
        }
        let mut tokens = [0; MAX_LANES];
        let mut states = Vec::with_capacity(rows.len());
        for (i, (&index, &(_, token, _))) in indices.iter().zip(rows).enumerate() {
            let lane = available
                .get_mut(index)
                .and_then(Option::take)
                .ok_or("invalid or duplicate DeepSeek V4 lane")?;
            if lane.state.n_tokens != store.position(index) as u64
                || lane.state.live_tokens.len() != store.position(index)
            {
                return Err(format!("DeepSeek V4 lane {index} has a stale position"));
            }
            // The row forward can grow compressor buffers while its AR tape is parked.
            lane.tape = None;
            tokens[i] = token;
            states.push(&mut lane.state);
        }
        let logits = forward::forward_lane_rows(
            &self.config,
            &self.weights,
            &mut states,
            gpu,
            pbs,
            &tokens[..rows.len()],
        )?;
        if logits.len() != rows.len() {
            return Err("wrong DeepSeek V4 logits row count".into());
        }
        for (state, &(_, token, _)) in states.into_iter().zip(rows) {
            state.live_tokens.push(token);
        }
        Ok(logits.into_iter().map(DecodeOut::Logits).collect())
    }
}
