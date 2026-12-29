// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

use hipfire_loader::{EpArch, EpLanePool};
use hipfire_runtime::arch_model::ArchModel;
use hipfire_runtime::lane_store::DirectSlots;
use hipfire_runtime::mesh_family::{DecodeOut, LanePick, LaneTransferError, MeshLanes};
use hipfire_runtime::multi_gpu::Gpus;
use rdna_compute::Gpu;

/// Temporary ArchModel view of the direct Qwen3.5 EP batch lanes.
pub(super) struct QwenEpLanes {
    inner: Option<EpArch>,
    slots: DirectSlots,
    positions: Vec<usize>,
    tokens: Vec<u32>,
    epoch_positions: Vec<usize>,
    position_capacity: usize,
    dim: usize,
    n_layers: usize,
    vocab_size: usize,
    eos_token: u32,
}

// SAFETY: new and attach exclude EpArch::Ds4 and its non-Send replay queues.
// The daemon owns the Qwen ranks exclusively and binds each before HIP work.
unsafe impl Send for QwenEpLanes {}

impl QwenEpLanes {
    pub(super) fn new(inner: EpArch) -> Self {
        let (lanes, position_capacity, dim, n_layers, vocab_size, eos_token) = match &inner {
            EpArch::Qwen35 {
                config,
                batch: Some(batch),
                ..
            } => (
                batch.max_batch(),
                batch.lane_capacity(),
                config.dim,
                config.n_layers,
                config.vocab_size,
                config.eos_token,
            ),
            _ => panic!("QwenEpLanes requires a Qwen35 EP load with batch lanes"),
        };
        assert!(lanes > 0 && lanes <= 64, "invalid Qwen35 EP lane count");
        Self {
            inner: Some(inner),
            slots: DirectSlots::new(lanes, position_capacity),
            positions: vec![0; lanes],
            tokens: vec![0; lanes],
            epoch_positions: vec![0; lanes],
            position_capacity,
            dim,
            n_layers,
            vocab_size,
            eos_token,
        }
    }
}

impl ArchModel for QwenEpLanes {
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
        "qwen35"
    }

    fn eos_ids(&self) -> Vec<u32> {
        vec![self.eos_token]
    }

    fn kv_cache_mut(&mut self) -> Option<&mut hipfire_runtime::llama::KvCache> {
        None
    }

    fn reset_session_state(&mut self, _gpu: &mut Gpu) -> Result<(), String> {
        Err("Qwen35 EP direct lanes have no resident session state".into())
    }

    fn engine_lanes_sampled(&self) -> Option<bool> {
        Some(false)
    }

    fn engine_lanes(&mut self) -> Option<&mut dyn MeshLanes> {
        Some(self)
    }

    fn free_gpu(self: Box<Self>, _gpu: &mut Gpu) {
        panic!("Qwen35 EP lanes must be restored to the EP owner before unload");
    }
}
impl EpLanePool for QwenEpLanes {
    fn attach(&mut self, inner: EpArch) {
        assert!(self.inner.is_none(), "Qwen35 EP pool is already attached");
        assert!(
            matches!(
                &inner,
                EpArch::Qwen35 {
                    config,
                    batch: Some(batch),
                    ..
                } if batch.max_batch() == self.slots.capacity()
                    && batch.lane_capacity() == self.position_capacity
                    && config.dim == self.dim
                    && config.n_layers == self.n_layers
                    && config.vocab_size == self.vocab_size
                    && config.eos_token == self.eos_token
            ),
            "Qwen35 EP pool attached to incompatible state"
        );
        self.inner = Some(inner);
    }

    fn detach(&mut self) -> EpArch {
        self.inner.take().expect("Qwen35 EP pool is not attached")
    }

    fn free_pool(self: Box<Self>, _gpus: &mut Gpus) -> std::result::Result<(), String> {
        assert!(
            self.inner.is_none(),
            "Qwen35 EP pool still owns its EP state"
        );
        Ok(())
    }
}

impl MeshLanes for QwenEpLanes {
    fn lane_capacity(&self) -> usize {
        self.slots.capacity()
    }

    fn free_lanes(&self) -> usize {
        self.slots.free_count()
    }

    fn lane_rows(&self) -> usize {
        self.slots.capacity()
    }

    fn park(
        &mut self,
        _gpus: &mut Gpus,
        _tag: u64,
        _prompt: &[u32],
        _ran: &[u32],
        _seed: u32,
        _remaining: usize,
    ) -> std::result::Result<(), LaneTransferError> {
        Err(LaneTransferError::Refused(
            "Qwen35 EP direct lanes do not accept resident requests".into(),
        ))
    }

    fn prefill_joint(
        &mut self,
        gpus: &mut Gpus,
        prompts: &[(u64, &[u32], usize)],
    ) -> std::result::Result<Vec<DecodeOut>, LaneTransferError> {
        let lanes = self.slots.reserve(prompts)?;
        let Self {
            inner, positions, ..
        } = self;
        let Some(EpArch::Qwen35 {
            config,
            weights,
            batch: Some(batch),
            ..
        }) = inner.as_mut()
        else {
            unreachable!("QwenEpLanes always owns Qwen35 EP batch state while attached");
        };

        let mut outputs = Vec::with_capacity(prompts.len());
        for (lane, &(tag, prompt, _)) in lanes.into_iter().zip(prompts) {
            positions[lane] = 0;
            if let Err(error) = batch.prefill_lane(gpus, weights, config, lane, prompt) {
                return Err(LaneTransferError::Transferred(format!(
                    "Qwen35 EP direct prefill lane {lane} (tag {tag}): {error}"
                )));
            }
            positions[lane] = prompt.len();
            let (token, _) = match batch.sample_lane(gpus, config, lane, 0.0, 1.0, None, 1) {
                Ok(pick) => pick,
                Err(error) => {
                    return Err(LaneTransferError::Transferred(format!(
                        "Qwen35 EP direct prefill sample lane {lane}: {error}"
                    )))
                }
            };
            outputs.push(DecodeOut::Top1(token));
        }
        Ok(outputs)
    }

    fn unpark(
        &mut self,
        _gpus: &mut Gpus,
        _tag: u64,
        _tokens: &[u32],
        _drafter: Option<&mut dyn hipfire_runtime::spec::Speculator>,
    ) -> std::result::Result<(), LaneTransferError> {
        Err(LaneTransferError::Refused(
            "Qwen35 EP direct lanes do not accept resident requests".into(),
        ))
    }

    fn step_lanes(
        &mut self,
        gpus: &mut Gpus,
        rows: &[(u64, u32, LanePick)],
    ) -> std::result::Result<Vec<DecodeOut>, String> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let lanes = self.slots.resolve(rows)?;
        self.tokens.fill(0);
        self.epoch_positions.fill(0);
        let mut active_mask = 0u64;
        for (&(_, token, _), &lane) in rows.iter().zip(&lanes) {
            if self.positions[lane] >= self.position_capacity {
                return Err(format!("Qwen35 EP direct lane {lane} exceeded its context"));
            }
            active_mask |= 1u64 << lane;
            self.tokens[lane] = token;
            self.epoch_positions[lane] = self.positions[lane];
        }

        let Some(EpArch::Qwen35 {
            config,
            weights,
            batch: Some(batch),
            ..
        }) = self.inner.as_mut()
        else {
            unreachable!("QwenEpLanes always owns Qwen35 EP batch state while attached");
        };
        batch
            .forward_engine_tick(
                gpus,
                weights,
                config,
                active_mask,
                &self.tokens,
                &self.epoch_positions,
            )
            .map_err(|error| format!("Qwen35 EP direct forward tick: {error}"))?;

        for &lane in &lanes {
            self.positions[lane] += 1;
        }

        let mut outputs = Vec::with_capacity(rows.len());
        for &lane in &lanes {
            let (token, _) = batch
                .sample_lane(gpus, config, lane, 0.0, 1.0, None, 1)
                .map_err(|error| format!("Qwen35 EP direct sample lane {lane}: {error}"))?;
            outputs.push(DecodeOut::Top1(token));
        }
        Ok(outputs)
    }

    fn free_lane(&mut self, tag: u64) {
        assert!(
            self.slots.lane(tag).is_none(),
            "Qwen35 EP direct lanes must use release_direct to reset slots"
        );
    }

    fn direct_lanes(&self) -> bool {
        true
    }

    fn release_direct(&mut self, gpus: &mut Gpus, tag: u64) -> std::result::Result<(), String> {
        let Some(lane) = self.slots.lane(tag) else {
            return Ok(());
        };
        let Some(EpArch::Qwen35 {
            config,
            batch: Some(batch),
            ..
        }) = self.inner.as_mut()
        else {
            unreachable!("QwenEpLanes always owns Qwen35 EP batch state while attached");
        };
        batch
            .reset_lane(gpus, config, lane)
            .map_err(|error| format!("Qwen35 EP direct reset lane {lane}: {error}"))?;
        let released = self.slots.release(tag);
        debug_assert_eq!(released, Some(lane));
        self.positions[lane] = 0;
        Ok(())
    }

    fn keeps_records(&self) -> bool {
        false
    }
}
