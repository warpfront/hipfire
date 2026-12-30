// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

use hipfire_arch_deepseek4::deepseek4::{
    CompressorCachePlacement, DeepseekV4Config, DeepseekV4State,
};
use hipfire_arch_deepseek4::forward::{ensure_request_capacity, PrefillBatchScratch};
use hipfire_loader::{EpArch, EpLanePool};
use hipfire_runtime::arch_model::ArchModel;
use hipfire_runtime::batch_exact::ExactAck;
use hipfire_runtime::lane_store::DirectSlots;
use hipfire_runtime::mesh_family::{DecodeOut, LanePick, LaneTransferError, MeshLanes};
use hipfire_runtime::multi_gpu::Gpus;
use rdna_compute::{DType, Gpu, GpuTensor};

/// Separate per-lane cache state over the existing homogeneous EP weight ranks.
pub(super) struct DeepseekEpLanes {
    inner: Option<EpArch>,
    // Keep each lane's ranks contiguous for the singleton EP forward.
    rank_states: Vec<Vec<DeepseekV4State>>,
    pbs: Vec<PrefillBatchScratch>,
    routed_partials: Vec<GpuTensor>,
    host_logits: Vec<f32>,
    slots: DirectSlots,
    max_seq: usize,
    lane_errors: Vec<Option<String>>,
    dim: usize,
    n_layers: usize,
    vocab_size: usize,
}

// SAFETY: the carrier is moved only under exclusive ArchModel ownership and all
// HIP work is issued by the daemon thread through the bound rank Gpus.
unsafe impl Send for DeepseekEpLanes {}

impl DeepseekEpLanes {
    pub(super) fn stage(
        inner: EpArch,
        gpus: &mut Gpus,
        requested: usize,
        max_seq: usize,
    ) -> Result<Self, (EpArch, String)> {
        let config = match Self::validate(&inner, gpus, requested, max_seq) {
            Ok(config) => config,
            Err(error) => return Err((inner, error)),
        };
        let (rank_states_result, dim, n_layers, vocab_size) = match &inner {
            EpArch::Ds4 {
                config,
                state: templates,
                ..
            } => {
                let rank_states_result = (|| {
                    let mut rank_states = Vec::with_capacity(requested);
                    for _ in 0..requested {
                        let mut ranks = Vec::with_capacity(templates.len());
                        for template in templates {
                            let mut state = DeepseekV4State::new(config)?;
                            state.compressor_capacity = template.compressor_capacity;
                            state.compressor_cache_placement = template.compressor_cache_placement;
                            state.compressor_cache_backend = template.compressor_cache_backend;
                            state.compressor_cache_dtype = template.compressor_cache_dtype;
                            state.compressor_cache_access_devices =
                                template.compressor_cache_access_devices;
                            state.compressor_cache_access_count =
                                template.compressor_cache_access_count;
                            ranks.push(state);
                        }
                        rank_states.push(ranks);
                    }
                    Ok(rank_states)
                })();
                (
                    rank_states_result,
                    config.hidden_size,
                    config.num_hidden_layers,
                    config.vocab_size,
                )
            }
            _ => unreachable!("DeepseekEpLanes::validate accepted a non-DS4 EP arch"),
        };
        let rank_states = match rank_states_result {
            Ok(rank_states) => rank_states,
            Err(error) => return Err((inner, error)),
        };

        let pbs_bytes = match PrefillBatchScratch::projected_allocation_bytes(&config, requested) {
            Ok(bytes) => bytes,
            Err(error) => return Err((inner, error)),
        };
        let partial_bytes = match requested
            .checked_mul(config.hidden_size)
            .and_then(|elements| elements.checked_mul(std::mem::size_of::<f32>()))
        {
            Some(bytes) => bytes,
            None => return Err((inner, "DeepSeek4 EP lane partial size overflow".into())),
        };
        let required = match pbs_bytes.checked_add(partial_bytes) {
            Some(bytes) => bytes,
            None => return Err((inner, "DeepSeek4 EP lane scratch size overflow".into())),
        };
        for rank in 0..gpus.devices.len() {
            let gpu = &mut gpus.devices[rank];
            if let Err(error) = gpu.bind_thread() {
                return Err((
                    inner,
                    format!("DeepSeek4 EP lane preflight bind rank {rank}: {error:?}"),
                ));
            }
            let (free, _) = match gpu.device_mem_info_for(gpu.device_id) {
                Ok(info) => info,
                Err(error) => {
                    return Err((
                        inner,
                        format!("DeepSeek4 EP lane memory query rank {rank}: {error:?}"),
                    ));
                }
            };
            if free < required {
                return Err((
                    inner,
                    format!(
                        "DeepSeek4 EP lane rank {rank}: need {:.2} GiB lane scratch, only {:.2} GiB free",
                        required as f64 / (1u64 << 30) as f64,
                        free as f64 / (1u64 << 30) as f64,
                    ),
                ));
            }
        }

        let mut pbs = Vec::with_capacity(gpus.devices.len());
        let mut routed_partials = Vec::with_capacity(gpus.devices.len());
        for rank in 0..gpus.devices.len() {
            let allocated = Self::allocate_rank(&mut gpus.devices[rank], &config, requested, rank);
            match allocated {
                Ok((rank_pbs, partial)) => {
                    pbs.push(rank_pbs);
                    routed_partials.push(partial);
                }
                Err(error) => {
                    let cleanup = Self::free_staged(gpus, pbs, routed_partials);
                    return Err((inner, Self::with_cleanup_error(error, cleanup)));
                }
            }
        }

        Ok(Self {
            inner: Some(inner),
            rank_states,
            pbs,
            routed_partials,
            host_logits: Vec::new(),
            slots: DirectSlots::new(requested, max_seq),
            max_seq,
            lane_errors: vec![None; requested],
            dim,
            n_layers,
            vocab_size,
        })
    }

    fn validate(
        inner: &EpArch,
        gpus: &Gpus,
        requested: usize,
        max_seq: usize,
    ) -> Result<DeepseekV4Config, String> {
        let EpArch::Ds4 {
            config,
            weights,
            state,
            partials,
            prefill,
        } = inner
        else {
            return Err("Deepseek EP lane pool requires EpArch::Ds4".into());
        };
        let ranks = gpus.devices.len();
        if !(1..=64).contains(&requested) {
            return Err(format!(
                "Deepseek4 EP lane count {requested} outside 1..=64"
            ));
        }
        if ranks < 2 || weights.len() != ranks || state.len() != ranks || partials.len() != ranks {
            return Err(format!(
                "Deepseek4 EP lane rank mismatch: gpus={ranks}, weights={}, states={}, partials={}",
                weights.len(),
                state.len(),
                partials.len(),
            ));
        }
        if max_seq == 0 || max_seq > i32::MAX as usize || max_seq > config.max_position_embeddings {
            return Err(format!(
                "Deepseek4 EP lane max_seq {max_seq} is outside 1..={}",
                config.max_position_embeddings.min(i32::MAX as usize),
            ));
        }
        if config.mq2rxt || config.num_hidden_layers != 43 || config.num_experts_per_tok != 6 {
            return Err(
                "Deepseek4 EP lanes require the supported homogeneous MQ2R model shape".into(),
            );
        }
        if !prefill.is_empty() {
            return Err(
                "Deepseek4 EP lanes exclude attention/shared tensor-parallel prefill".into(),
            );
        }
        if gpus
            .devices
            .iter()
            .any(|gpu| !gpu.arch_caps.is_gfx1151() || gpu.graphs.capture_mode)
        {
            return Err("Deepseek4 EP lanes require uncaptured gfx1151 ranks".into());
        }
        if weights.iter().any(|rank| {
            rank.layers.len() != config.num_hidden_layers
                || (0..config.num_hidden_layers).any(|layer_idx| {
                    let layer = rank.resolve_layer(layer_idx);
                    layer.attn_tp_size != 1 || layer.shared_tp_size != 1
                })
        }) {
            return Err(
                "Deepseek4 EP lanes exclude attention/shared tensor-parallel splits".into(),
            );
        }
        if state.iter().any(|rank| {
            rank.compressor_cache_placement != CompressorCachePlacement::Replicated
                || rank.compressor_cache_dtype != DType::F32
                || rank.dspark_capture_active
        }) {
            return Err(
                "Deepseek4 EP lanes require replicated F32 caches without DSpark capture".into(),
            );
        }
        Ok(config.clone())
    }

    fn allocate_rank(
        gpu: &mut Gpu,
        config: &DeepseekV4Config,
        requested: usize,
        rank: usize,
    ) -> Result<(PrefillBatchScratch, GpuTensor), String> {
        gpu.bind_thread()
            .map_err(|error| format!("Deepseek4 EP lane bind rank {rank}: {error:?}"))?;
        let partial = gpu
            .zeros(&[requested, config.hidden_size], DType::F32)
            .map_err(|error| format!("Deepseek4 EP lane partial rank {rank}: {error:?}"))?;
        match PrefillBatchScratch::new(gpu, config, requested) {
            Ok(pbs) => Ok((pbs, partial)),
            Err(error) => {
                let cleanup = gpu.free_tensor(partial).map_err(|free_error| {
                    format!("free partial after PBS failure: {free_error:?}")
                });
                Err(Self::with_cleanup_error(
                    format!("Deepseek4 EP lane PBS rank {rank}: {error}"),
                    cleanup,
                ))
            }
        }
    }

    fn free_staged(
        gpus: &mut Gpus,
        pbs: Vec<PrefillBatchScratch>,
        partials: Vec<GpuTensor>,
    ) -> Result<(), String> {
        let mut pbs = pbs.into_iter().map(Some).collect::<Vec<_>>();
        let mut partials = partials.into_iter().map(Some).collect::<Vec<_>>();
        let mut first_error = None;
        for rank in 0..pbs.len().max(partials.len()) {
            let Some(gpu) = gpus.devices.get_mut(rank) else {
                first_error.get_or_insert_with(|| {
                    format!("Deepseek4 EP lane rollback has no GPU for rank {rank}")
                });
                continue;
            };
            if let Err(error) = gpu.bind_thread() {
                first_error.get_or_insert_with(|| {
                    format!("Deepseek4 EP lane rollback bind rank {rank}: {error:?}")
                });
                continue;
            }
            if let Some(Some(rank_pbs)) = pbs.get_mut(rank).map(Option::take) {
                rank_pbs.free_gpu(gpu);
            }
            if let Some(Some(partial)) = partials.get_mut(rank).map(Option::take) {
                if let Err(error) = gpu.free_tensor(partial) {
                    first_error.get_or_insert_with(|| {
                        format!("Deepseek4 EP lane rollback partial rank {rank}: {error:?}")
                    });
                }
            }
        }
        first_error.map_or(Ok(()), Err)
    }

    fn with_cleanup_error(error: String, cleanup: Result<(), String>) -> String {
        match cleanup {
            Ok(()) => error,
            Err(cleanup) => format!("{error}; lane staging cleanup: {cleanup}"),
        }
    }

    fn validate_mesh(&self, gpus: &Gpus) -> Result<(), String> {
        if self.inner.is_none() {
            return Err("Deepseek4 EP lane pool is detached".into());
        }
        let ranks = self.rank_states[0].len();
        if gpus.devices.len() != ranks
            || self.pbs.len() != ranks
            || self.routed_partials.len() != ranks
        {
            return Err(format!(
                "Deepseek4 EP lane rank count changed: devices={}, states={}, PBS={}, partials={}",
                gpus.devices.len(),
                ranks,
                self.pbs.len(),
                self.routed_partials.len(),
            ));
        }
        Ok(())
    }

    fn run_rows(
        &mut self,
        gpus: &mut Gpus,
        lanes: &[usize],
        tokens: &[u32],
        need_pick: bool,
    ) -> Result<Vec<u32>, String> {
        if lanes.is_empty() || lanes.len() != tokens.len() || lanes.windows(2).any(|w| w[0] >= w[1])
        {
            return Err("Deepseek4 EP lane rows must be nonempty, unique, and lane-ordered".into());
        }
        let Self {
            inner,
            rank_states,
            pbs,
            routed_partials,
            ..
        } = self;
        let Some(EpArch::Ds4 {
            config,
            weights,
            partials,
            ..
        }) = inner.as_ref()
        else {
            return Err("Deepseek4 EP lane pool is detached or has the wrong arch".into());
        };
        let ranks = gpus.devices.len();
        if weights.len() != ranks
            || partials.len() != ranks
            || lanes.last().is_some_and(|&lane| rank_states.len() <= lane)
        {
            return Err("Deepseek4 EP lane backing rank/slot mismatch".into());
        }
        // One active lane (one-row prefill step or one-row decode) runs the
        // singleton EP forward and the host argmax, so a lone request matches
        // the legacy singleton. Several lanes share the rows program below.
        // `forward_ep` prepares compressor capacity only for VMM ranks, so
        // prepare every rank here first: on legacy KV a stale plan caps the
        // commit slots below the position, which drops compressed rows or
        // writes past the cache tensor (HIPF-2096 B1).
        if let [lane] = lanes {
            let states = &mut rank_states[*lane];
            let pos = states[0].n_tokens;
            if tokens[0] as usize >= config.vocab_size
                || pos >= self.max_seq as u64
                || states.iter().any(|state| state.n_tokens != pos)
            {
                return Err("invalid DeepSeek4 EP lane token or position".into());
            }
            for rank in 0..ranks {
                gpus.devices[rank]
                    .bind_thread()
                    .map_err(|error| format!("DeepSeek4 EP lane bind rank {rank}: {error:?}"))?;
                ensure_request_capacity(
                    config,
                    &mut states[rank],
                    &mut gpus.devices[rank],
                    &mut pbs[rank],
                    (pos as usize).saturating_add(1),
                )?;
            }
            hipfire_arch_deepseek4::forward::forward_ep(
                gpus, weights, config, states, partials, tokens[0], pos as u32,
            )?;
            gpus.take_device_wait_errors()
                .map_err(|error| format!("DeepSeek4 EP lane device wait: {error}"))?;
            if !need_pick {
                return Ok(Vec::new());
            }
            let logits = states[0]
                .logits
                .as_ref()
                .ok_or("DeepSeek4 EP lane logits unset")?;
            let gpu = &mut gpus.devices[0];
            // Match legacy ties. The batched FWHT head already uses the other
            // `argmax_f32` ABI on this GPU, so do not load the tensor_ops variant.
            gpu.download_f32_into(logits, &mut self.host_logits)
                .map_err(|error| format!("DeepSeek4 EP lane logits: {error:?}"))?;
            return Ok(vec![hipfire_runtime::llama::argmax(&self.host_logits)]);
        }
        let mut states_per_rank: Vec<_> = (0..ranks)
            .map(|_| Vec::with_capacity(lanes.len()))
            .collect();
        for (lane, states) in rank_states.iter_mut().enumerate() {
            if lanes.binary_search(&lane).is_ok() {
                for (rows, state) in states_per_rank.iter_mut().zip(states) {
                    rows.push(state);
                }
            }
        }
        hipfire_arch_deepseek4::forward::forward_lane_rows_ep(
            gpus,
            weights,
            config,
            &mut states_per_rank,
            pbs,
            routed_partials,
            tokens,
        )
    }

    fn poison_lanes(&mut self, lanes: &[usize], context: &str, error: String) -> String {
        let error = format!("{context}: {error}");
        for &lane in lanes {
            if let Some(slot) = self.lane_errors.get_mut(lane) {
                *slot = Some(error.clone());
            }
        }
        error
    }
}

impl EpLanePool for DeepseekEpLanes {
    fn attach(&mut self, inner: EpArch) {
        assert!(
            self.inner.is_none(),
            "Deepseek4 EP lane pool already attached"
        );
        assert!(
            matches!(&inner, EpArch::Ds4 { .. }),
            "wrong EP arch attached to Deepseek4 lane pool"
        );
        self.inner = Some(inner);
    }

    fn detach(&mut self) -> EpArch {
        self.inner
            .take()
            .expect("Deepseek4 EP lane pool is detached")
    }

    fn free_pool(self: Box<Self>, gpus: &mut Gpus) -> Result<(), String> {
        let Self {
            inner,
            mut rank_states,
            pbs,
            routed_partials,
            ..
        } = *self;
        assert!(
            inner.is_none(),
            "Deepseek4 EP lane pool still owns its EP state"
        );
        let mut pbs = pbs.into_iter().rev();
        let mut routed_partials = routed_partials.into_iter().rev();
        let mut first_error = None;
        for rank in (0..rank_states[0].len()).rev() {
            let rank_pbs = pbs.next();
            let partial = routed_partials.next();
            let Some(gpu) = gpus.devices.get_mut(rank) else {
                first_error.get_or_insert_with(|| {
                    format!("Deepseek4 EP lane free has no GPU for rank {rank}")
                });
                continue;
            };
            if let Err(error) = gpu.bind_thread() {
                first_error.get_or_insert_with(|| {
                    format!("Deepseek4 EP lane free bind rank {rank}: {error:?}")
                });
                continue;
            }
            for lane in &mut rank_states {
                lane.swap_remove(rank).free_gpu(gpu);
            }
            if let Some(rank_pbs) = rank_pbs {
                rank_pbs.free_gpu(gpu);
            } else {
                first_error.get_or_insert_with(|| {
                    format!("Deepseek4 EP lane free has no PBS for rank {rank}")
                });
            }
            if let Some(partial) = partial {
                if let Err(error) = gpu.free_tensor(partial) {
                    first_error.get_or_insert_with(|| {
                        format!("Deepseek4 EP lane free partial rank {rank}: {error:?}")
                    });
                }
            } else {
                first_error.get_or_insert_with(|| {
                    format!("Deepseek4 EP lane free has no partial for rank {rank}")
                });
            }
        }
        let extra_pbs = pbs.next().is_some();
        let extra_partials = routed_partials.next().is_some();
        if extra_pbs || extra_partials {
            first_error
                .get_or_insert_with(|| "Deepseek4 EP lane free has unmatched rank backing".into());
        }
        first_error.map_or(Ok(()), Err)
    }
}

impl ArchModel for DeepseekEpLanes {
    fn dim(&self) -> usize {
        self.dim
    }

    fn n_layers(&self) -> usize {
        self.n_layers
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn arch_key(&self) -> &'static str {
        "deepseek4"
    }

    fn kv_cache_mut(&mut self) -> Option<&mut hipfire_runtime::llama::KvCache> {
        None
    }

    fn reset_session_state(&mut self, _gpu: &mut Gpu) -> Result<(), String> {
        Err("Deepseek4 EP direct lanes have no resident session state".into())
    }

    fn engine_lanes_sampled(&self) -> Option<bool> {
        Some(false)
    }

    fn engine_lanes_exact(&self, _row_budget: usize) -> Option<ExactAck> {
        Some(ExactAck {
            exact: false,
            exact_greedy: false,
        })
    }

    fn engine_lanes(&mut self) -> Option<&mut dyn MeshLanes> {
        Some(self)
    }

    fn owns_mesh_lifecycle(&self) -> bool {
        true
    }

    fn free_gpu(self: Box<Self>, _gpu: &mut Gpu) {
        panic!("Deepseek4 EP lane pool must be freed through free_pool with its Gpus");
    }

    fn free_gpu_mesh(self: Box<Self>, _gpu: &mut Gpu, gpus: &mut Gpus) -> Result<(), String> {
        <Self as EpLanePool>::free_pool(self, gpus)
    }
}

impl MeshLanes for DeepseekEpLanes {
    fn lane_capacity(&self) -> usize {
        self.slots.capacity()
    }

    fn free_lanes(&self) -> usize {
        self.slots.free_count()
    }

    fn lane_rows(&self) -> usize {
        self.slots.capacity()
    }

    fn joint_prompt_rows(&self, _gpus: &Gpus) -> usize {
        self.max_seq
    }

    fn park(
        &mut self,
        _gpus: &mut Gpus,
        _tag: u64,
        _prompt: &[u32],
        _ran: &[u32],
        _seed: u32,
        _remaining: usize,
    ) -> Result<(), LaneTransferError> {
        Err(LaneTransferError::Refused(
            "Deepseek4 EP direct lanes do not accept resident requests".into(),
        ))
    }

    fn prefill_joint(
        &mut self,
        gpus: &mut Gpus,
        prompts: &[(u64, &[u32], usize)],
    ) -> Result<Vec<DecodeOut>, LaneTransferError> {
        self.validate_mesh(gpus)
            .map_err(LaneTransferError::Refused)?;
        let assigned = self.slots.reserve(prompts)?;
        let mut offsets = vec![0usize; prompts.len()];
        let mut last_picks = vec![0u32; prompts.len()];
        let mut active = Vec::with_capacity(prompts.len());
        let mut lanes = Vec::with_capacity(prompts.len());
        let mut tokens = Vec::with_capacity(prompts.len());
        while offsets
            .iter()
            .zip(prompts)
            .any(|(&offset, (_, prompt, _))| offset < prompt.len())
        {
            active.clear();
            for (owner, &(_, prompt, _)) in prompts.iter().enumerate() {
                if offsets[owner] < prompt.len() {
                    active.push((assigned[owner], owner, prompt[offsets[owner]]));
                    offsets[owner] += 1;
                }
            }
            active.sort_unstable_by_key(|&(lane, _, _)| lane);
            lanes.clear();
            tokens.clear();
            for &(lane, _, token) in &active {
                lanes.push(lane);
                tokens.push(token);
            }
            let need_pick = active.len() > 1 || {
                let owner = active[0].1;
                offsets[owner] == prompts[owner].1.len()
            };
            let picks = match self.run_rows(gpus, &lanes, &tokens, need_pick) {
                Ok(picks) => picks,
                Err(error) => {
                    let error = self.poison_lanes(&assigned, "Deepseek4 EP joint prefill", error);
                    return Err(LaneTransferError::Transferred(error));
                }
            };
            for (row, &(_, owner, _)) in active.iter().enumerate() {
                if offsets[owner] == prompts[owner].1.len() {
                    last_picks[owner] = picks[row];
                }
            }
        }
        Ok(last_picks.into_iter().map(DecodeOut::Top1).collect())
    }

    fn unpark(
        &mut self,
        _gpus: &mut Gpus,
        _tag: u64,
        _tokens: &[u32],
        _drafter: Option<&mut dyn hipfire_runtime::spec::Speculator>,
    ) -> Result<(), LaneTransferError> {
        Err(LaneTransferError::Refused(
            "Deepseek4 EP direct lanes do not accept resident requests".into(),
        ))
    }

    fn step_lanes(
        &mut self,
        gpus: &mut Gpus,
        rows: &[(u64, u32, LanePick)],
    ) -> Result<Vec<DecodeOut>, String> {
        self.validate_mesh(gpus)?;
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let resolved = self.slots.resolve(rows)?;
        let mut ordered: Vec<(usize, usize, u32)> = resolved
            .into_iter()
            .zip(rows)
            .enumerate()
            .map(|(input, (lane, &(_, token, _)))| (lane, input, token))
            .collect();
        ordered.sort_unstable_by_key(|&(lane, _, _)| lane);
        let mut lanes = Vec::with_capacity(ordered.len());
        let mut tokens = Vec::with_capacity(ordered.len());
        for &(lane, _, token) in &ordered {
            if let Some(error) = self.lane_errors[lane].as_ref() {
                return Err(format!("Deepseek4 EP lane {lane} is poisoned: {error}"));
            }
            if self.rank_states[lane][0].n_tokens as usize >= self.max_seq {
                return Err(format!(
                    "Deepseek4 EP lane {lane} reached max_seq {}",
                    self.max_seq
                ));
            }
            lanes.push(lane);
            tokens.push(token);
        }
        let picks = match self.run_rows(gpus, &lanes, &tokens, true) {
            Ok(picks) => picks,
            Err(error) => return Err(self.poison_lanes(&lanes, "Deepseek4 EP direct step", error)),
        };
        let mut output = Vec::with_capacity(rows.len());
        output.resize_with(rows.len(), || DecodeOut::Top1(0));
        for (row, &(_, input, _)) in ordered.iter().enumerate() {
            output[input] = DecodeOut::Top1(picks[row]);
        }
        Ok(output)
    }

    fn free_lane(&mut self, tag: u64) {
        assert!(
            self.slots.lane(tag).is_none(),
            "Deepseek4 EP direct lanes must use release_direct to reset every rank",
        );
    }

    fn direct_lanes(&self) -> bool {
        true
    }

    fn release_direct(&mut self, gpus: &mut Gpus, tag: u64) -> Result<(), String> {
        let Some(lane) = self.slots.lane(tag) else {
            return Ok(());
        };
        let states = &mut self.rank_states[lane];
        if gpus.devices.len() != states.len() {
            let error = format!(
                "Deepseek4 EP lane release rank mismatch: devices={}, states={}",
                gpus.devices.len(),
                states.len(),
            );
            self.lane_errors[lane] = Some(error.clone());
            return Err(error);
        }
        let mut first_error = None;
        for (rank, state) in states.iter_mut().enumerate() {
            let gpu = &mut gpus.devices[rank];
            if let Err(error) = gpu.bind_thread() {
                first_error.get_or_insert_with(|| {
                    format!("Deepseek4 EP lane release bind rank {rank}: {error:?}")
                });
                continue;
            }
            if let Err(error) = gpu.hip.device_synchronize() {
                first_error.get_or_insert_with(|| {
                    format!("Deepseek4 EP lane release drain rank {rank}: {error:?}")
                });
            }
            state.reset();
            state.zero_decode_caches(gpu);
            if let Err(error) = gpu.hip.device_synchronize() {
                first_error.get_or_insert_with(|| {
                    format!("Deepseek4 EP lane release reset rank {rank}: {error:?}")
                });
            }
        }
        if let Some(error) = first_error {
            self.lane_errors[lane] = Some(error.clone());
            return Err(error);
        }
        self.lane_errors[lane] = None;
        let released = self.slots.release(tag);
        debug_assert_eq!(released, Some(lane));
        Ok(())
    }

    fn keeps_records(&self) -> bool {
        false
    }
}
