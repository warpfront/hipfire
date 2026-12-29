// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

use super::device;
use crate::lfm3::lfm3::{Lfm3Weights, Mixer};
use crate::{lfm3, Lfm3Bundle};
use hipfire_config::LaneRowExact;
use hipfire_runtime::lane_store::{LaneAlloc, LaneBackingPolicy, LaneStateFamily, LaneStore};
use hipfire_runtime::llama::EmbeddingFormat;
use hipfire_runtime::mesh_family::{LaneRows, LaneSlots, LaneTransferError};
use hipfire_runtime::multi_gpu::{executor::Result, Gpus};
use hipfire_runtime::session_cache::SessionRoute;
use hipfire_runtime::spec::{SpecTarget, Speculator};
use rdna_compute::DType;
use rdna_compute::Gpu;

// Both the head and the blocks use ProjectLadder::Gemm, without gfx942 BF16 scratch.
fn supports_engine_formats(
    embedding: EmbeddingFormat,
    projections: impl IntoIterator<Item = DType>,
) -> bool {
    matches!(
        embedding,
        EmbeddingFormat::F32 | EmbeddingFormat::Q8_0 | EmbeddingFormat::HFQ4G256
    ) && projections.into_iter().all(|dtype| {
        matches!(
            dtype,
            DType::F32 | DType::Q8_0 | DType::HFQ4G256 | DType::MQ4G256 | DType::MQ4G256V2
        )
    })
}

pub(crate) fn supports_engine_lanes(weights: &Lfm3Weights) -> bool {
    let projections = weights.layers.iter().flat_map(|layer| {
        let mixer = match &layer.mixer {
            Mixer::Conv(conv) => [
                Some(conv.in_proj.gpu_dtype),
                Some(conv.out_proj.gpu_dtype),
                None,
                None,
                None,
            ],
            Mixer::Attention(attn) => [
                Some(attn.wq.gpu_dtype),
                Some(attn.wk.gpu_dtype),
                Some(attn.wv.gpu_dtype),
                Some(attn.wo.gpu_dtype),
                Some(attn.gate_proj.gpu_dtype),
            ],
        };
        mixer.into_iter().flatten().chain([
            layer.ffn.w1.gpu_dtype,
            layer.ffn.w3.gpu_dtype,
            layer.ffn.w2.gpu_dtype,
        ])
    });
    supports_engine_formats(
        weights.embed_format,
        std::iter::once(weights.lm_head.gpu_dtype).chain(projections),
    )
}

fn restore_rows(position: usize, token_count: usize, capacity: usize) -> Result<usize> {
    if position > capacity {
        return Err(format!(
            "lfm3 lane position {position} exceeds KV capacity {capacity}"
        ));
    }
    if token_count < position {
        return Err(format!(
            "lfm3 lane has {position} committed rows, not the {token_count}-token prefix"
        ));
    }
    Ok(position)
}

impl LaneStateFamily for Lfm3Bundle {
    fn lane_slots(&self, _gpu: &mut Gpu, _n: usize) -> Result<LaneSlots> {
        if !self.state.kv.quant_q8 {
            return Err("lfm3 engine lanes require Q8 KV".into());
        }
        Ok(LaneSlots {
            arenas: Vec::new(),
            lane_capacity: self.state.max_seq,
        })
    }

    fn alloc_lane_state(
        &mut self,
        gpu: &mut Gpu,
        n: usize,
        slots: &LaneSlots,
        _exact: LaneRowExact,
    ) -> Result<LaneAlloc> {
        if self.lane_state.is_some() {
            return Err("lfm3 lane state is already allocated".into());
        }
        if !slots.arenas.is_empty() || slots.lane_capacity != self.state.max_seq {
            return Err("lfm3 lanes require an empty slot list at resident KV capacity".into());
        }
        self.lane_state = Some(lfm3::lanes::LaneState::new(
            gpu,
            &self.config,
            n,
            slots.lane_capacity,
        )?);
        Ok(LaneAlloc {
            policy: LaneBackingPolicy::CompactArenaCopy,
            shared: true,
        })
    }

    fn free_lane_state(&mut self, gpu: &mut Gpu) {
        if let Some(lanes) = self.lane_state.take() {
            lanes.free_gpu(gpu);
        }
    }

    fn lane_store(&self) -> Option<&LaneStore> {
        self.lane_store.as_ref()
    }

    fn lane_store_mut(&mut self) -> &mut Option<LaneStore> {
        &mut self.lane_store
    }

    fn transfer_to_lane(
        &mut self,
        gpus: &mut Gpus,
        lane: usize,
        rows: usize,
        _prompt: &[u32],
        _ran: &[u32],
    ) -> std::result::Result<(), LaneTransferError> {
        let gpu = device(gpus).map_err(LaneTransferError::Refused)?;
        if rows != self.state.n_tokens {
            return Err(LaneTransferError::Refused(format!(
                "lfm3 park has {rows} rows, resident state has {}",
                self.state.n_tokens
            )));
        }
        let lanes = self
            .lane_state
            .as_mut()
            .ok_or_else(|| LaneTransferError::Refused("no lfm3 lane state staged".into()))?;
        lfm3::lanes::copy_resident_to_lane(gpu, &self.state, lanes, lane, rows)
            .map_err(LaneTransferError::Refused)?;
        if let Some(session) = self.session.as_mut() {
            session.publish_captures();
            session.forget_live();
        }
        self.last_device_token = None;
        self.state
            .reset(gpu)
            .map_err(|error| LaneTransferError::Transferred(error.to_string()))?;
        self.state.kv.compact_offset = 0;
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
                "lfm3 engine lanes do not support speculative windows".into(),
            ));
        }
        let gpu = device(gpus).map_err(LaneTransferError::Refused)?;
        let position = {
            let store = self
                .lane_store
                .as_ref()
                .ok_or_else(|| LaneTransferError::Refused("no lfm3 lane store staged".into()))?;
            if lane >= store.capacity() {
                return Err(LaneTransferError::Refused(format!(
                    "lfm3 lane {lane} is not staged"
                )));
            }
            restore_rows(
                store.position(lane),
                tokens.len(),
                store.slots().lane_capacity,
            )
            .map_err(LaneTransferError::Refused)?
        };
        let lanes = self
            .lane_state
            .as_ref()
            .ok_or_else(|| LaneTransferError::Refused("no lfm3 lane state staged".into()))?;
        lfm3::lanes::copy_lane_to_resident(gpu, &mut self.state, lanes, lane, position)
            .map_err(LaneTransferError::Transferred)?;
        self.state.kv.compact_offset = 0;
        self.last_device_token = None;
        if let Some(session) = self.session.as_mut() {
            session.adopt_live(&tokens[..position], SessionRoute::Ar);
        }
        Ok(())
    }

    fn keeps_records(&self) -> bool {
        true
    }

    fn runs_windows(&self) -> bool {
        false
    }

    fn swap_window_lane(&mut self, _lane: usize, _position: usize) -> &mut dyn SpecTarget {
        unreachable!("LFM3 engine lanes run no speculative windows")
    }

    fn verify_lanes(
        &mut self,
        _gpu: &mut Gpu,
        _tokens: &[u32],
        _rows: &LaneRows<'_>,
        _picks: &mut Vec<u32>,
    ) -> Result<()> {
        Err("lfm3 engine lanes do not support speculative windows".into())
    }
}

#[cfg(test)]
mod tests {
    use super::{restore_rows, supports_engine_formats, DType, EmbeddingFormat};

    #[test]
    fn engine_lanes_require_supported_gemm_and_embedding_formats() {
        assert!(supports_engine_formats(
            EmbeddingFormat::F32,
            [DType::MQ4G256V2, DType::Q8_0]
        ));
        assert!(supports_engine_formats(
            EmbeddingFormat::HFQ4G256,
            [DType::MQ4G256, DType::Q8_0]
        ));
        for dtype in [DType::F16, DType::HFQ6G256, DType::MQ6G256, DType::MQ3G256] {
            assert!(!supports_engine_formats(
                EmbeddingFormat::F32,
                [DType::MQ4G256V2, DType::Q8_0, dtype]
            ));
        }
        assert!(!supports_engine_formats(
            EmbeddingFormat::HFQ4G128,
            [DType::Q8_0]
        ));
        assert!(!supports_engine_formats(
            EmbeddingFormat::Ggml(DType::Q8_0),
            [DType::Q8_0]
        ));
    }

    #[test]
    fn lane_restore_uses_the_full_committed_prefix() {
        assert_eq!(restore_rows(3, 3, 8).unwrap(), 3);
        assert_eq!(restore_rows(3, 5, 8).unwrap(), 3);
        assert!(restore_rows(3, 2, 8).is_err());
        assert!(restore_rows(9, 9, 8).is_err());
    }
}
