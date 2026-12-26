// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Direct, all-rank Qwen3.5 PP lane state and forwards.

use crate::qwen35::batch::{lm_head_batched, BatchSemantics, PrefillBatchScratch};
use crate::qwen35::config::{DflashFusionCtx, LayerType, Qwen35Config};
use crate::qwen35::forward::Qwen35ScratchSet;
use crate::qwen35::prefill::{forward_batch_chunk_impl, HiddenCapture, PrefillBandCtx};
use crate::qwen35::weights::{DeltaNetState, Qwen35Weights, StateQuant};
use hipfire_dispatch::pipeline::sealed_moe::PrefillRouteMode;
use hipfire_runtime::lane_store::DirectSlots;
use hipfire_runtime::llama::{EmbeddingFormat, KvCache, VMode};
use hipfire_runtime::mesh_family::{DecodeOut, LanePick, LaneTransferError};
use hipfire_runtime::multi_gpu::Gpus;
use rdna_compute::{DType, Gpu, GpuTensor};

struct PpLaneRank {
    layer_start: usize,
    layer_end: usize,
    kv_layer_offset: usize,
    kv: KvCache,
    dn: DeltaNetState,
    pbs: PrefillBatchScratch,
}

#[derive(Clone, Copy)]
enum BandRows<'a> {
    Prompt {
        lane: usize,
        tokens: &'a [u32],
        start: usize,
        last: bool,
    },
    Decode(u64),
}

/// Q8 lane owners for the PP bands. KV and recurrent owners are rank-local;
/// lane positions and row buffers are host-side because the executor uses the
/// fixed lane index as the row index of each shared decode forward.
pub(crate) struct Qwen35PpLanes {
    pub(crate) slots: DirectSlots,
    max_batch: usize,
    max_seq: usize,

    ranks: Vec<PpLaneRank>,
    output_device: usize,
    final_hidden: GpuTensor,
    lm_rot: GpuTensor,
    logits: GpuTensor,
    top1: GpuTensor,
    top1_host: Vec<i32>,
    tokens: Vec<u32>,
    positions: Vec<usize>,
    row_positions: Vec<usize>,
    poisoned: Vec<bool>,
}

fn pp_band(
    layer_types: &[LayerType],
    band_starts: &[usize],
    rank: usize,
) -> Result<(usize, usize, usize), String> {
    let start = *band_starts
        .get(rank)
        .ok_or_else(|| format!("qwen35 PP lane rank {rank} has no band"))?;
    let end = band_starts
        .get(rank + 1)
        .copied()
        .unwrap_or(layer_types.len());
    if start >= end || end > layer_types.len() {
        return Err(format!(
            "qwen35 PP lane rank {rank} has invalid band {start}..{end}"
        ));
    }
    let kv_offset = layer_types[..start]
        .iter()
        .filter(|&&kind| kind == LayerType::FullAttention)
        .count();
    Ok((start, end, kv_offset))
}

fn lm_head_batched_supported(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::Q8_0
            | DType::HFQ4G256
            | DType::MQ4G256
            | DType::MQ4G256V2
            | DType::MQ4G256V2Lloyd
            | DType::MQ4CG256
            | DType::MQ6G256V2
            | DType::MQ5G256V2
            | DType::MQ3G256V2
            | DType::MQ2G256V2
            | DType::HFQ6G256
            | DType::MQ6G256
            | DType::MQ3G256
    )
}

fn free_rank(rank: PpLaneRank, gpu: &mut Gpu) -> Result<(), String> {
    let mut first_error = None;
    if let Err(error) = gpu.bind_thread() {
        first_error = Some(format!("bind rank for Qwen35 PP lane cleanup: {error}"));
    }
    if let Err(error) = rank.kv.free_gpu(gpu) {
        if first_error.is_none() {
            first_error = Some(format!("free Qwen35 PP lane KV: {error}"));
        }
    }
    rank.dn.free_gpu(gpu);
    if let Err(error) = rank.pbs.free_gpu(gpu) {
        if first_error.is_none() {
            first_error = Some(format!("free Qwen35 PP lane scratch: {error}"));
        }
    }
    first_error.map_or(Ok(()), Err)
}

fn free_ranks(ranks: Vec<PpLaneRank>, gpus: &mut Gpus) -> Result<(), String> {
    let mut first_error = None;
    for (rank, owners) in ranks.into_iter().enumerate() {
        if let Err(error) = free_rank(owners, &mut gpus.devices[rank]) {
            if first_error.is_none() {
                first_error = Some(error);
            }
        }
    }
    first_error.map_or(Ok(()), Err)
}

fn append_cleanup(error: String, cleanup: Result<(), String>) -> String {
    match cleanup {
        Ok(()) => error,
        Err(cleanup) => format!("{error}; cleanup also failed: {cleanup}"),
    }
}

impl Qwen35PpLanes {
    pub(crate) fn new(
        gpus: &mut Gpus,
        config: &Qwen35Config,
        weights: &Qwen35Weights,
        pp_scratch: &Qwen35ScratchSet,
        template_kv: &KvCache,
        template_dn: &DeltaNetState,
        requested: usize,
        max_seq: usize,
    ) -> Result<Self, String> {
        let n_ranks = gpus.devices.len();
        if !(1..=64).contains(&requested) {
            return Err(format!("qwen35 PP lane count {requested} outside 1..=64"));
        }
        if n_ranks < 2
            || pp_scratch.per_device.len() != n_ranks
            || gpus.band_starts.len() != n_ranks
            || gpus.layer_to_device.len() != config.n_layers
            || weights.layers.len() != config.n_layers
        {
            return Err("qwen35 PP lanes require the loaded all-rank band layout".into());
        }
        if gpus.output_device + 1 != n_ranks {
            return Err("qwen35 PP lanes require the last band to own the output head".into());
        }
        if template_kv.uses_vmm_backend()
            || !template_kv.quant_q8
            || template_kv.v_mode != VMode::Q8
            || template_dn.quant != StateQuant::Q8
        {
            return Err(
                "qwen35 PP direct lanes require legacy Q8 K/V and Q8 DeltaNet state".into(),
            );
        }
        if max_seq == 0 || max_seq > template_kv.max_seq || max_seq > i32::MAX as usize {
            return Err(format!(
                "qwen35 PP lane max_seq {max_seq} is outside the loaded context"
            ));
        }
        if !matches!(
            weights.embd_format,
            EmbeddingFormat::HFQ4G256 | EmbeddingFormat::Q8_0
        ) {
            return Err(format!(
                "qwen35 PP lanes require batched HFQ4G256 or Q8 embedding, got {:?}",
                weights.embd_format
            ));
        }
        if !lm_head_batched_supported(weights.output.gpu_dtype) {
            return Err(format!(
                "qwen35 PP lanes do not support batched lm_head {:?}",
                weights.output.gpu_dtype
            ));
        }
        for (layer, layer_weights) in weights.layers.iter().enumerate() {
            let owner = gpus.device_for_layer(layer);
            crate::qwen35::prefill::qwen35_layer_batch_admissible(
                layer_weights,
                config,
                gpus.devices[owner].arch.as_str(),
            )
            .map_err(|error| {
                format!(
                    "qwen35 PP lane layer {layer} on rank {owner} is not batch-admissible: {error}"
                )
            })?;
        }
        let pbs_rows = requested.max(max_seq.min(128));
        let lane_capacity = requested
            .checked_mul(max_seq)
            .ok_or_else(|| "qwen35 PP lane KV capacity overflow".to_string())?;
        let hidden_rows = requested
            .checked_mul(config.dim)
            .ok_or_else(|| "qwen35 PP lane hidden size overflow".to_string())?;
        let logits_rows = requested
            .checked_mul(config.vocab_size)
            .ok_or_else(|| "qwen35 PP lane logits size overflow".to_string())?;

        let mut ranks = Vec::with_capacity(n_ranks);
        for rank in 0..n_ranks {
            let (layer_start, layer_end, kv_layer_offset) =
                pp_band(&config.layer_types, &gpus.band_starts, rank)?;
            if gpus.layer_to_device[layer_start..layer_end]
                .iter()
                .any(|&owner| owner as usize != rank)
            {
                return Err(append_cleanup(
                    format!("qwen35 PP lane band {layer_start}..{layer_end} is not rank-local"),
                    free_ranks(ranks, gpus),
                ));
            }
            let kv_layers = config
                .layer_types
                .iter()
                .enumerate()
                .map(|(layer, &kind)| {
                    kind == LayerType::FullAttention && layer_start <= layer && layer < layer_end
                })
                .collect::<Vec<_>>();
            let mut local_config = config.clone();
            local_config.layer_types = config.layer_types[layer_start..layer_end].to_vec();
            let owners = (|| -> Result<PpLaneRank, String> {
                let gpu = &mut gpus.devices[rank];
                gpu.bind_thread()
                    .map_err(|error| format!("qwen35 PP lane rank {rank} bind: {error}"))?;
                if kv_layers.iter().any(|&is_kv| is_kv) {
                    gpu.ensure_attention_q8_0_kv_independent_lds(max_seq, config.head_dim)
                        .map_err(|error| {
                            format!("qwen35 PP lane rank {rank} Q8 attention admission: {error}")
                        })?;
                }
                let kv = KvCache::new_gpu_q8_filtered(
                    gpu,
                    &kv_layers,
                    config.n_kv_heads,
                    config.head_dim,
                    lane_capacity,
                )
                .map_err(|error| format!("qwen35 PP lane rank {rank} KV allocation: {error}"))?;
                let dn = match DeltaNetState::new_batched_with_quant(
                    gpu,
                    &local_config,
                    StateQuant::Q8,
                    requested,
                ) {
                    Ok(dn) => dn,
                    Err(error) => {
                        let cleanup = kv.free_gpu(gpu).map_err(|e| e.to_string());
                        return Err(append_cleanup(
                            format!("qwen35 PP lane rank {rank} DeltaNet allocation: {error}"),
                            cleanup,
                        ));
                    }
                };
                // Independent epochs preserve inactive residuals on dense bands too.
                let scratch =
                    PrefillBatchScratch::new(gpu, config, pbs_rows).and_then(|mut pbs| {
                        if pbs.moe_inactive_backup.is_none() {
                            match gpu.alloc_tensor(&[hidden_rows], DType::F32) {
                                Ok(backup) => pbs.moe_inactive_backup = Some(backup),
                                Err(error) => {
                                    pbs.free_gpu(gpu)?;
                                    return Err(error);
                                }
                            }
                        }
                        Ok(pbs)
                    });
                let pbs = match scratch {
                    Ok(pbs) => pbs,
                    Err(error) => {
                        dn.free_gpu(gpu);
                        let cleanup = kv.free_gpu(gpu).map_err(|e| e.to_string());
                        return Err(append_cleanup(
                            format!("qwen35 PP lane rank {rank} scratch allocation: {error}"),
                            cleanup,
                        ));
                    }
                };
                Ok(PpLaneRank {
                    layer_start,
                    layer_end,
                    kv_layer_offset,
                    kv,
                    dn,
                    pbs,
                })
            })();
            match owners {
                Ok(owners) => ranks.push(owners),
                Err(error) => return Err(append_cleanup(error, free_ranks(ranks, gpus))),
            }
        }

        let output_device = gpus.output_device;
        let outputs = (|| -> Result<Vec<GpuTensor>, String> {
            let gpu = &mut gpus.devices[output_device];
            gpu.bind_thread()
                .map_err(|error| format!("qwen35 PP lane output rank bind: {error}"))?;
            let mut outputs = Vec::with_capacity(4);
            for shape in [[hidden_rows], [hidden_rows], [logits_rows], [requested]] {
                match gpu.alloc_tensor(&shape, DType::F32) {
                    Ok(tensor) => outputs.push(tensor),
                    Err(error) => {
                        let mut cleanup_error = None;
                        for tensor in outputs.drain(..) {
                            if let Err(error) = gpu.free_tensor(tensor) {
                                cleanup_error.get_or_insert_with(|| error.to_string());
                            }
                        }
                        let cleanup = cleanup_error.map_or(Ok(()), Err);
                        return Err(append_cleanup(
                            format!("qwen35 PP lane output allocation: {error}"),
                            cleanup,
                        ));
                    }
                }
            }
            Ok(outputs)
        })();
        let outputs = match outputs {
            Ok(outputs) => outputs,
            Err(error) => return Err(append_cleanup(error, free_ranks(ranks, gpus))),
        };
        let mut outputs = outputs.into_iter();
        Ok(Self {
            slots: DirectSlots::new(requested, max_seq),
            max_batch: requested,
            max_seq,
            ranks,
            output_device,
            final_hidden: outputs.next().expect("four output tensors allocated"),
            lm_rot: outputs.next().expect("four output tensors allocated"),
            logits: outputs.next().expect("four output tensors allocated"),
            top1: outputs.next().expect("four output tensors allocated"),
            top1_host: vec![0; requested],
            tokens: vec![0; requested],
            positions: vec![0; requested],
            row_positions: vec![0; requested],
            poisoned: vec![false; requested],
        })
    }

    fn reset_lane(
        &mut self,
        gpus: &mut Gpus,
        config: &Qwen35Config,
        lane: usize,
    ) -> Result<(), String> {
        if lane >= self.max_batch {
            return Err(format!("qwen35 PP lane {lane} is out of range"));
        }
        for rank in 0..self.ranks.len() {
            let gpu = &mut gpus.devices[rank];
            gpu.bind_thread()
                .map_err(|error| format!("qwen35 PP lane reset rank {rank} bind: {error}"))?;
            let owners = &mut self.ranks[rank];
            let mut kv_lane = owners
                .kv
                .q8_lane_view(lane, self.max_seq)
                .map_err(|error| format!("qwen35 PP lane reset rank {rank} KV view: {error}"))?;
            kv_lane
                .clear_gpu(gpu)
                .map_err(|error| format!("qwen35 PP lane reset rank {rank} KV: {error}"))?;
            let mut dn_lane = owners
                .dn
                .q8_lane_view(config, lane, self.max_batch)
                .map_err(|error| {
                    format!("qwen35 PP lane reset rank {rank} DeltaNet view: {error}")
                })?;
            dn_lane
                .reset(gpu)
                .map_err(|error| format!("qwen35 PP lane reset rank {rank} DeltaNet: {error}"))?;
            owners
                .dn
                .stream
                .adopt_lane_meta(lane, &dn_lane.stream)
                .map_err(|error| format!("qwen35 PP lane reset rank {rank} metadata: {error:?}"))?;
        }
        self.positions[lane] = 0;
        self.poisoned[lane] = false;
        Ok(())
    }

    fn run_bands(
        &mut self,
        gpus: &mut Gpus,
        config: &Qwen35Config,
        weights: &Qwen35Weights,
        scratch_set: &Qwen35ScratchSet,
        rows: BandRows<'_>,
    ) -> Result<(), String> {
        let (tokens, start) = match rows {
            BandRows::Prompt { tokens, start, .. } => (tokens, start),
            BandRows::Decode(_) => (self.tokens.as_slice(), 0),
        };
        for rank in 0..self.ranks.len() {
            {
                let owners = &mut self.ranks[rank];
                let band = PrefillBandCtx {
                    layer_start: owners.layer_start,
                    layer_end: owners.layer_end,
                    delta_layer_offset: 0,
                    kv_layer_offset: owners.kv_layer_offset,
                    is_first_band: rank == 0,
                    is_last_band: rank == self.output_device,
                    givens_cos: None,
                    givens_sin: None,
                    route: PrefillRouteMode::Replicated,
                };
                let gpu = &mut gpus.devices[rank];
                gpu.bind_thread()
                    .map_err(|error| format!("qwen35 PP lane forward rank {rank} bind: {error}"))?;
                let mut lane_kv;
                let mut lane_dn = None;
                let (kv, dn, semantics) = match rows {
                    BandRows::Prompt { lane, .. } => {
                        lane_kv = owners
                            .kv
                            .q8_lane_view(lane, self.max_seq)
                            .map_err(|e| e.to_string())?;
                        let dn = lane_dn.insert(
                            owners
                                .dn
                                .q8_lane_view(config, lane, self.max_batch)
                                .map_err(|e| e.to_string())?,
                        );
                        (&mut lane_kv, dn, BatchSemantics::Sequential)
                    }
                    BandRows::Decode(active_mask) => (
                        &mut owners.kv,
                        &mut owners.dn,
                        BatchSemantics::Independent {
                            positions: &self.row_positions,
                            lane_capacity: self.max_seq,
                            active_mask,
                        },
                    ),
                };
                forward_batch_chunk_impl(
                    gpu,
                    weights,
                    config,
                    tokens,
                    start,
                    kv,
                    dn,
                    &scratch_set.per_device[rank],
                    &owners.pbs,
                    None,
                    (rank == self.output_device && matches!(rows, BandRows::Decode(_)))
                        .then_some((&self.final_hidden, 0, HiddenCapture::Verify)),
                    None,
                    0,
                    false,
                    false,
                    Some(&band),
                    None,
                    matches!(rows, BandRows::Prompt { .. }),
                    None,
                    None,
                    semantics,
                    DflashFusionCtx::Off,
                    None,
                )
                .map_err(|error| format!("qwen35 PP lane forward rank {rank}: {error}"))?;
                if let (BandRows::Prompt { lane, last, .. }, Some(mut dn)) = (rows, lane_dn) {
                    if last {
                        dn.seal_streams(gpu, start + tokens.len())
                            .map_err(|e| e.to_string())?;
                    }
                    let stream = &dn.stream;
                    owners
                        .dn
                        .stream
                        .adopt_lane_meta(lane, stream)
                        .map_err(|e| e.to_string())?;
                }
            }
            if rank + 1 < self.ranks.len() {
                let bytes = tokens.len() * config.dim * 4;
                let event = gpus
                    .boundary_copy(
                        rank,
                        rank + 1,
                        &self.ranks[rank].pbs.x_batch.buf,
                        &self.ranks[rank + 1].pbs.x_batch.buf,
                        bytes,
                    )
                    .map_err(|error| format!("qwen35 PP lane boundary {rank}: {error}"))?;
                gpus.wait_boundary(event)
                    .map_err(|error| format!("qwen35 PP lane boundary wait {rank}: {error}"))?;
            }
        }
        Ok(())
    }

    fn run_head(
        &mut self,
        gpus: &mut Gpus,
        weights: &Qwen35Weights,
        config: &Qwen35Config,
    ) -> Result<(), String> {
        {
            let gpu = &mut gpus.devices[self.output_device];
            gpu.bind_thread()
                .map_err(|error| format!("qwen35 PP lane output bind: {error}"))?;
            lm_head_batched(
                gpu,
                &weights.output,
                &self.final_hidden,
                &self.lm_rot,
                &self.logits,
                self.max_batch,
            )
            .map_err(|error| format!("qwen35 PP lane batched lm_head: {error}"))?;
            gpu.argmax_f32_batched(&self.logits, &self.top1, config.vocab_size, self.max_batch)
                .map_err(|error| format!("qwen35 PP lane batched argmax: {error:?}"))?;
        }
        self.read_top1(gpus)
    }

    fn read_top1(&mut self, gpus: &mut Gpus) -> Result<(), String> {
        let gpu = &mut gpus.devices[self.output_device];
        gpu.bind_thread()
            .map_err(|error| format!("qwen35 PP lane output bind: {error}"))?;
        let bytes: &mut [u8] = unsafe {
            std::slice::from_raw_parts_mut(
                self.top1_host.as_mut_ptr() as *mut u8,
                self.top1_host.len() * std::mem::size_of::<i32>(),
            )
        };
        gpu.hip
            .memcpy_dtoh(bytes, &self.top1.buf)
            .map_err(|error| format!("qwen35 PP lane top1 download: {error}"))
    }

    pub(crate) fn prefill_joint(
        &mut self,
        gpus: &mut Gpus,
        config: &Qwen35Config,
        weights: &Qwen35Weights,
        scratch_set: &Qwen35ScratchSet,
        prompts: &[(u64, &[u32], usize)],
    ) -> Result<Vec<DecodeOut>, LaneTransferError> {
        if prompts.iter().any(|(_, prompt, _)| {
            prompt
                .iter()
                .any(|&token| token as usize >= config.vocab_size)
        }) {
            return Err(LaneTransferError::Refused(
                "qwen35 PP lane prompt token is outside the vocabulary".into(),
            ));
        }
        let lanes = self.slots.reserve(prompts)?;
        for &lane in &lanes {
            if let Err(error) = self.reset_lane(gpus, config, lane) {
                for &lane in &lanes {
                    self.poisoned[lane] = true;
                }
                return Err(LaneTransferError::Transferred(error));
            }
        }
        let mut seeds = Vec::with_capacity(lanes.len());
        let result = (|| -> Result<(), String> {
            let chunk = self.ranks[0].pbs.max_batch;
            for ((_, prompt, _), &lane) in prompts.iter().zip(&lanes) {
                for (i, tokens) in prompt.chunks(chunk).enumerate() {
                    let start = i * chunk;
                    let last = start + tokens.len() == prompt.len();
                    self.run_bands(
                        gpus,
                        config,
                        weights,
                        scratch_set,
                        BandRows::Prompt {
                            lane,
                            tokens,
                            start,
                            last,
                        },
                    )?;
                }
                gpus.devices[self.output_device]
                    .argmax_f32_batched(
                        &scratch_set.per_device[self.output_device].logits,
                        &self.top1,
                        config.vocab_size,
                        1,
                    )
                    .map_err(|e| e.to_string())?;
                self.read_top1(gpus)?;
                seeds.push(DecodeOut::Top1(self.top1_host[0] as u32));
                self.positions[lane] = prompt.len();
            }
            Ok(())
        })();
        if let Err(error) = result {
            for &lane in &lanes {
                self.poisoned[lane] = true;
            }
            return Err(LaneTransferError::Transferred(error));
        }
        Ok(seeds)
    }

    pub(crate) fn step(
        &mut self,
        gpus: &mut Gpus,
        config: &Qwen35Config,
        weights: &Qwen35Weights,
        scratch_set: &Qwen35ScratchSet,
        rows: &[(u64, u32, LanePick)],
    ) -> Result<Vec<DecodeOut>, String> {
        let lanes = self.slots.resolve(rows)?;
        if rows.is_empty() {
            return Err("qwen35 PP lane step has no active rows".into());
        }
        let mut active_mask = 0u64;
        self.tokens.fill(0);
        self.row_positions.fill(0);
        for ((_, token, _), &lane) in rows.iter().zip(&lanes) {
            if self.poisoned[lane] {
                return Err(format!("qwen35 PP lane {lane} is poisoned"));
            }
            let position = self.positions[lane];
            if *token as usize >= config.vocab_size || position >= self.max_seq {
                return Err(format!(
                    "qwen35 PP lane {lane} token or position is out of range"
                ));
            }
            self.tokens[lane] = *token;
            self.row_positions[lane] = position;
            active_mask |= 1u64 << lane;
        }
        let result = self
            .run_bands(
                gpus,
                config,
                weights,
                scratch_set,
                BandRows::Decode(active_mask),
            )
            .and_then(|()| self.run_head(gpus, weights, config));
        if let Err(error) = result {
            for &lane in &lanes {
                self.poisoned[lane] = true;
            }
            return Err(error);
        }
        let mut out = Vec::with_capacity(rows.len());
        for &lane in &lanes {
            self.positions[lane] += 1;
            out.push(DecodeOut::Top1(self.top1_host[lane] as u32));
        }
        Ok(out)
    }

    pub(crate) fn release(
        &mut self,
        gpus: &mut Gpus,
        config: &Qwen35Config,
        tag: u64,
    ) -> Result<(), String> {
        let Some(lane) = self.slots.lane(tag) else {
            return Ok(());
        };
        if let Err(error) = self.reset_lane(gpus, config, lane) {
            self.poisoned[lane] = true;
            return Err(error);
        }
        self.slots.release(tag);
        Ok(())
    }

    pub(crate) fn free_gpu_multi(self, gpus: &mut Gpus) -> Result<(), String> {
        let mut first_error = free_ranks(self.ranks, gpus).err();
        let output_gpu = &mut gpus.devices[self.output_device];
        if let Err(error) = output_gpu.bind_thread() {
            if first_error.is_none() {
                first_error = Some(format!("bind Qwen35 PP lane output cleanup: {error}"));
            }
        }
        for tensor in [self.final_hidden, self.lm_rot, self.logits, self.top1] {
            if let Err(error) = output_gpu.free_tensor(tensor) {
                if first_error.is_none() {
                    first_error = Some(format!("free Qwen35 PP lane output: {error}"));
                }
            }
        }
        first_error.map_or(Ok(()), Err)
    }
}

#[cfg(test)]
mod tests {
    use super::pp_band;
    use crate::qwen35::config::LayerType;

    #[test]
    fn pp_lane_band_offsets_follow_layer_owners() {
        let kinds = [
            LayerType::FullAttention,
            LayerType::LinearAttention,
            LayerType::FullAttention,
            LayerType::LinearAttention,
            LayerType::FullAttention,
        ];
        let starts = [0, 3];
        assert_eq!(pp_band(&kinds, &starts, 0).unwrap(), (0, 3, 0));
        assert_eq!(pp_band(&kinds, &starts, 1).unwrap(), (3, 5, 2));
    }
}
