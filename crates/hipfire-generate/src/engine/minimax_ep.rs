// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Direct lane carrier for replicated MiniMax expert parallelism.

use hipfire_arch_minimax::ep_lane::{self, EpLaneRows, EpLaneWorkspace};
use hipfire_arch_minimax::MiniMaxConfig;
use hipfire_loader::{EpArch, EpLanePool};
use hipfire_runtime::arch_model::ArchModel;
use hipfire_runtime::batch_exact::ExactAck;
use hipfire_runtime::lane_store::DirectSlots;
use hipfire_runtime::llama::{KvCache, KvCacheExt};
use hipfire_runtime::mesh_family::{DecodeOut, LanePick, LaneTransferError, MeshLanes};
use hipfire_runtime::multi_gpu::Gpus;
use rdna_compute::{DType, Gpu};

pub(super) struct MiniMaxEpLanes {
    inner: Option<EpArch>,
    config: MiniMaxConfig,
    lane_kv: Vec<KvCache>,
    workspaces: Vec<EpLaneWorkspace>,
    slots: DirectSlots,
    positions: Vec<usize>,
    max_seq: usize,
    poisoned: Option<String>,
}

// SAFETY: stage and attach exclude EpArch::Ds4 and its non-Send replay queues.
// The daemon owns the MiniMax ranks exclusively and binds each before HIP work.
unsafe impl Send for MiniMaxEpLanes {}

impl MiniMaxEpLanes {
    pub(super) fn stage(
        inner: EpArch,
        gpus: &mut Gpus,
        requested: usize,
        max_seq: usize,
    ) -> Result<Self, (EpArch, String)> {
        let config = match &inner {
            EpArch::Minimax {
                config,
                weights,
                state,
                partials,
            } => {
                let ranks = gpus.devices.len();
                if !(1..=64).contains(&requested) {
                    return Err((
                        inner,
                        format!("MiniMax EP direct lane count {requested} outside 1..=64"),
                    ));
                }
                if max_seq == 0 || max_seq > i32::MAX as usize {
                    return Err((
                        inner,
                        format!("MiniMax EP direct lane max_seq {max_seq} is invalid"),
                    ));
                }
                if !(1..=64).contains(&ranks) {
                    return Err((
                        inner,
                        format!("MiniMax EP direct lane rank count {ranks} outside 1..=64"),
                    ));
                }
                if weights.len() != ranks || state.len() != ranks || partials.len() != ranks {
                    let error = format!(
                        "MiniMax EP lane rank mismatch: gpus={ranks}, weights={}, states={}, partials={}",
                        weights.len(), state.len(), partials.len()
                    );
                    return Err((inner, error));
                }
                if state.iter().any(|rank| max_seq > rank.max_seq) {
                    return Err((
                        inner,
                        format!(
                            "MiniMax EP direct lane max_seq {max_seq} exceeds a singleton KV capacity"
                        ),
                    ));
                }
                if weights
                    .iter()
                    .any(|rank| !hipfire_arch_minimax::forward::forward_batch_supported(rank))
                {
                    return Err((
                        inner,
                        "MiniMax EP direct lanes require batched expert kernels on every rank"
                            .into(),
                    ));
                }
                if hipfire_config::qwen4_lane_row_exact() != hipfire_config::LaneRowExact::Off {
                    return Err((
                        inner,
                        "MiniMax EP direct lanes do not support serve.batch_exact".into(),
                    ));
                }
                if gpus.devices.iter().any(|gpu| gpu.active_stream.is_none()) {
                    return Err((
                        inner,
                        "MiniMax EP direct lanes require the loader's rank streams".into(),
                    ));
                }
                config.clone()
            }
            _ => {
                return Err((
                    inner,
                    "MiniMax EP lane pool requires EpArch::Minimax".into(),
                ))
            }
        };

        let mut lane_kv = Vec::with_capacity(gpus.devices.len());
        let mut workspaces = Vec::with_capacity(gpus.devices.len());
        let lane_rows = match requested.checked_mul(max_seq) {
            Some(rows) => rows,
            None => {
                return Err((inner, "MiniMax EP lane KV capacity overflow".into()));
            }
        };
        for rank in 0..gpus.devices.len() {
            if let Err(error) = gpus.devices[rank].bind_thread() {
                let cleanup = free_rank_pool(gpus, lane_kv, workspaces);
                return Err((
                    inner,
                    with_cleanup_error(
                        format!("MiniMax EP lane bind rank {rank}: {error:?}"),
                        cleanup,
                    ),
                ));
            }
            let arena = match KvCache::new_gpu_q8(
                &mut gpus.devices[rank],
                config.num_hidden_layers,
                config.num_key_value_heads,
                config.head_dim,
                lane_rows,
            ) {
                Ok(arena) => arena,
                Err(error) => {
                    let cleanup = free_rank_pool(gpus, lane_kv, workspaces);
                    return Err((
                        inner,
                        with_cleanup_error(
                            format!("MiniMax EP lane KV arena rank {rank}: {error:?}"),
                            cleanup,
                        ),
                    ));
                }
            };
            let workspace = match EpLaneWorkspace::new(
                &mut gpus.devices[rank],
                &config,
                requested,
                rank == 0,
            ) {
                Ok(workspace) => workspace,
                Err(error) => {
                    arena.free_gpu(&mut gpus.devices[rank]);
                    let cleanup = free_rank_pool(gpus, lane_kv, workspaces);
                    return Err((inner, with_cleanup_error(error, cleanup)));
                }
            };
            lane_kv.push(arena);
            workspaces.push(workspace);
        }

        Ok(Self {
            inner: Some(inner),
            config,
            lane_kv,
            workspaces,
            slots: DirectSlots::new(requested, max_seq),
            positions: vec![0; requested],
            max_seq,
            poisoned: None,
        })
    }

    fn fail(&mut self, context: &str, error: String) -> String {
        let error = format!("{context}: {error}");
        self.poisoned = Some(error.clone());
        error
    }

    fn validate_mesh(&mut self, gpus: &Gpus) -> Result<(), String> {
        if gpus.devices.len() != self.lane_kv.len() || self.workspaces.len() != self.lane_kv.len() {
            let error = format!(
                "MiniMax EP lane rank count changed: devices={}, lane KV={}, workspaces={}",
                gpus.devices.len(),
                self.lane_kv.len(),
                self.workspaces.len()
            );
            self.poisoned = Some(error.clone());
            return Err(error);
        }
        if let Some(error) = &self.poisoned {
            return Err(format!("MiniMax EP lane pool is poisoned: {error}"));
        }
        if self.inner.is_none() {
            return Err("MiniMax EP lane pool is detached".into());
        }
        Ok(())
    }

    fn run_rows(
        &mut self,
        gpus: &mut Gpus,
        tokens: &[u32],
        positions: &[usize],
        row_lanes: &[usize],
    ) -> Result<Vec<u32>, String> {
        let rows = tokens.len();
        if positions.len() != rows || row_lanes.len() != rows {
            return Err("MiniMax EP direct lane row mapping length mismatch".into());
        }
        let Some(EpArch::Minimax { weights, state, .. }) = self.inner.as_ref() else {
            return Err("MiniMax EP lane pool is detached or has the wrong arch".into());
        };
        ep_lane::forward_rows(
            gpus,
            weights,
            &self.config,
            state,
            &mut self.workspaces,
            tokens,
            &EpLaneRows {
                kv_per_rank: &self.lane_kv,
                lane_capacity: self.max_seq,
                positions,
                row_lanes,
            },
        )
    }
}

impl EpLanePool for MiniMaxEpLanes {
    fn attach(&mut self, inner: EpArch) {
        assert!(
            self.inner.is_none(),
            "MiniMax EP lane pool already attached"
        );
        assert!(
            matches!(&inner, EpArch::Minimax { .. }),
            "wrong EP arch attached to MiniMax lane pool"
        );
        self.inner = Some(inner);
    }

    fn detach(&mut self) -> EpArch {
        self.inner.take().expect("MiniMax EP lane pool is detached")
    }

    fn free_pool(self: Box<Self>, gpus: &mut Gpus) -> Result<(), String> {
        assert!(
            self.inner.is_none(),
            "MiniMax EP lane pool still owns its EP state"
        );
        if gpus.devices.len() != self.lane_kv.len() || self.lane_kv.len() != self.workspaces.len() {
            return Err(format!(
                "MiniMax EP lane free rank mismatch: devices={}, KV={}, workspaces={}",
                gpus.devices.len(),
                self.lane_kv.len(),
                self.workspaces.len()
            ));
        }
        for (rank, gpu) in gpus.devices.iter_mut().enumerate() {
            gpu.bind_thread()
                .map_err(|e| format!("MiniMax EP lane free bind rank {rank}: {e:?}"))?;
            gpu.hip
                .device_synchronize()
                .map_err(|e| format!("MiniMax EP lane free drain rank {rank}: {e:?}"))?;
        }

        let Self {
            lane_kv,
            workspaces,
            ..
        } = *self;
        let mut first_error = None;
        for (rank, (kv, workspace)) in lane_kv.into_iter().zip(workspaces).enumerate() {
            let gpu = &mut gpus.devices[rank];
            if let Err(error) = gpu.bind_thread() {
                first_error.get_or_insert_with(|| {
                    format!("MiniMax EP lane free bind rank {rank}: {error:?}")
                });
                continue;
            }
            if let Err(error) = workspace.free_gpu(gpu) {
                first_error.get_or_insert(error);
            }
            kv.free_gpu(gpu);
        }
        first_error.map_or(Ok(()), Err)
    }
}

impl ArchModel for MiniMaxEpLanes {
    fn dim(&self) -> usize {
        self.config.hidden_size
    }

    fn n_layers(&self) -> usize {
        self.config.num_hidden_layers
    }

    fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    fn arch_key(&self) -> &'static str {
        "minimax"
    }

    fn kv_cache_mut(&mut self) -> Option<&mut KvCache> {
        None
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
        panic!("MiniMax EP lane pool must be freed through free_pool with its Gpus");
    }

    fn free_gpu_mesh(self: Box<Self>, _gpu: &mut Gpu, gpus: &mut Gpus) -> Result<(), String> {
        <Self as EpLanePool>::free_pool(self, gpus)
    }
}

impl MeshLanes for MiniMaxEpLanes {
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
            "MiniMax EP direct lanes cannot park a resident request".into(),
        ))
    }

    fn unpark(
        &mut self,
        _gpus: &mut Gpus,
        _tag: u64,
        _tokens: &[u32],
        _drafter: Option<&mut dyn hipfire_runtime::spec::Speculator>,
    ) -> Result<(), LaneTransferError> {
        Err(LaneTransferError::Refused(
            "MiniMax EP direct lanes cannot restore a resident request".into(),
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
        let mut tokens = Vec::with_capacity(self.slots.capacity());
        let mut positions = Vec::with_capacity(self.slots.capacity());
        let mut row_lanes = Vec::with_capacity(self.slots.capacity());
        let mut owners = Vec::with_capacity(self.slots.capacity());

        while offsets
            .iter()
            .zip(prompts)
            .any(|(&offset, (_, prompt, _))| offset < prompt.len())
        {
            tokens.clear();
            positions.clear();
            row_lanes.clear();
            owners.clear();
            while tokens.len() < self.slots.capacity() {
                let mut added = false;
                for i in 0..prompts.len() {
                    if offsets[i] == prompts[i].1.len() {
                        continue;
                    }
                    let position = offsets[i];
                    tokens.push(prompts[i].1[position]);
                    positions.push(position);
                    row_lanes.push(assigned[i]);
                    owners.push(i);
                    offsets[i] += 1;
                    added = true;
                    if tokens.len() == self.slots.capacity() {
                        break;
                    }
                }
                if !added {
                    break;
                }
            }
            let picks = match self.run_rows(gpus, &tokens, &positions, &row_lanes) {
                Ok(picks) => picks,
                Err(error) => {
                    let error = self.fail("MiniMax EP direct joint prefill", error);
                    return Err(LaneTransferError::Transferred(error));
                }
            };
            for (row, &owner) in owners.iter().enumerate() {
                if positions[row] + 1 == prompts[owner].1.len() {
                    last_picks[owner] = picks[row];
                }
            }
        }
        for (i, &lane) in assigned.iter().enumerate() {
            self.positions[lane] = prompts[i].1.len();
        }
        Ok(last_picks.into_iter().map(DecodeOut::Top1).collect())
    }

    fn step_lanes(
        &mut self,
        gpus: &mut Gpus,
        rows: &[(u64, u32, LanePick)],
    ) -> Result<Vec<DecodeOut>, String> {
        self.validate_mesh(gpus)?;
        let lanes = self.slots.resolve(rows)?;
        let mut tokens = Vec::with_capacity(rows.len());
        let mut positions = Vec::with_capacity(rows.len());
        for (i, &(_, token, _)) in rows.iter().enumerate() {
            let position = self.positions[lanes[i]];
            if position >= self.max_seq {
                return Err(format!(
                    "MiniMax EP direct lane {} reached max_seq {}",
                    lanes[i], self.max_seq
                ));
            }
            tokens.push(token);
            positions.push(position);
        }
        let picks = match self.run_rows(gpus, &tokens, &positions, &lanes) {
            Ok(picks) => picks,
            Err(error) => return Err(self.fail("MiniMax EP direct lane step", error)),
        };
        for lane in lanes {
            self.positions[lane] += 1;
        }
        Ok(picks.into_iter().map(DecodeOut::Top1).collect())
    }

    fn free_lane(&mut self, tag: u64) {
        if let Some(lane) = self.slots.release(tag) {
            self.positions[lane] = 0;
        }
    }

    fn direct_lanes(&self) -> bool {
        true
    }

    fn release_direct(&mut self, gpus: &mut Gpus, tag: u64) -> Result<(), String> {
        let Some(lane) = self.slots.lane(tag) else {
            return Ok(());
        };
        if gpus.devices.len() != self.lane_kv.len() || self.workspaces.len() != self.lane_kv.len() {
            let error =
                format!(
                "MiniMax EP direct release rank mismatch: devices={}, lane KV={}, workspaces={}",
                gpus.devices.len(), self.lane_kv.len(), self.workspaces.len()
            );
            self.poisoned = Some(error.clone());
            return Err(error);
        }
        let row_bytes = self
            .lane_kv
            .first()
            .and_then(|kv| kv.n_kv_heads.checked_mul(kv.head_dim / 32)?.checked_mul(34))
            .ok_or_else(|| self.fail("MiniMax EP direct release", "Q8 row size overflow".into()))?;
        let lane_bytes = self.max_seq.checked_mul(row_bytes).ok_or_else(|| {
            self.fail("MiniMax EP direct release", "Q8 lane size overflow".into())
        })?;
        if !lane_bytes.is_multiple_of(4) {
            return Err(self.fail(
                "MiniMax EP direct release",
                format!("Q8 lane byte count {lane_bytes} is not word aligned"),
            ));
        }
        let lane_words = lane_bytes / 4;
        let offset_words = lane.checked_mul(lane_words).ok_or_else(|| {
            self.fail(
                "MiniMax EP direct release",
                "Q8 lane offset overflow".into(),
            )
        })?;
        for rank in 0..gpus.devices.len() {
            let result = reset_lane(
                &mut gpus.devices[rank],
                &self.lane_kv[rank],
                offset_words,
                lane_words,
                lane_bytes,
                rank,
            );
            if let Err(error) = result {
                return Err(self.fail("MiniMax EP direct release", error));
            }
        }
        self.free_lane(tag);
        Ok(())
    }

    fn keeps_records(&self) -> bool {
        false
    }
}

fn reset_lane(
    gpu: &mut Gpu,
    kv: &KvCache,
    offset_words: usize,
    lane_words: usize,
    lane_bytes: usize,
    rank: usize,
) -> Result<(), String> {
    gpu.bind_thread()
        .map_err(|error| format!("bind rank {rank}: {error:?}"))?;
    for tensor in kv.k_gpu.iter().chain(&kv.v_gpu) {
        let view = tensor
            .try_sub_offset(offset_words, lane_words)
            .map_err(|error| format!("rank {rank} lane view: {error}"))?;
        gpu.hip
            .memset(&view.buf, 0, lane_bytes)
            .map_err(|error| format!("rank {rank} lane reset: {error:?}"))?;
    }
    gpu.hip
        .device_synchronize()
        .map_err(|error| format!("rank {rank} reset drain: {error:?}"))
}

fn with_cleanup_error(error: String, cleanup: Result<(), String>) -> String {
    match cleanup {
        Ok(()) => error,
        Err(cleanup) => format!("{error}; lane staging cleanup: {cleanup}"),
    }
}

fn free_rank_pool(
    gpus: &mut Gpus,
    lane_kv: Vec<KvCache>,
    workspaces: Vec<EpLaneWorkspace>,
) -> Result<(), String> {
    let mut first_error = None;
    if lane_kv.len() != workspaces.len() || lane_kv.len() > gpus.devices.len() {
        first_error = Some(format!(
            "MiniMax EP lane rollback rank mismatch: devices={}, KV={}, workspaces={}",
            gpus.devices.len(),
            lane_kv.len(),
            workspaces.len()
        ));
    }
    for (rank, (kv, workspace)) in lane_kv.into_iter().zip(workspaces).enumerate() {
        let gpu = &mut gpus.devices[rank];
        if let Err(error) = gpu.bind_thread() {
            first_error.get_or_insert_with(|| {
                format!("MiniMax EP lane rollback bind rank {rank}: {error:?}")
            });
            continue;
        }
        if let Err(error) = workspace.free_gpu(gpu) {
            first_error.get_or_insert(error);
        }
        kv.free_gpu(gpu);
    }
    first_error.map_or(Ok(()), Err)
}
