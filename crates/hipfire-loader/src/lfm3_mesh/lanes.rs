// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

use super::device;
use crate::lfm3::lfm3::{Lfm3Weights, Mixer};
use crate::{lfm3, Lfm3Bundle};
use hipfire_config::LaneRowExact;
use hipfire_runtime::lane_store::{LaneAlloc, LaneBackingPolicy, LaneStateFamily, LaneStore};
use hipfire_runtime::llama::EmbeddingFormat;
use hipfire_runtime::mesh_family::{DecodeOut, LaneRows, LaneSlots, LaneTransferError};
use hipfire_runtime::multi_gpu::{executor::Result, Gpus};
use hipfire_runtime::session_cache::{
    RowStream, SessionRoute, SnapshotParts, StateLayout, StatePart,
};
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

    /// Cold prompts prefill into their own lanes in joint chunks. The
    /// runtime admits this only with `serve.batch_exact` off; exact modes
    /// keep the singleton prefill cadence.
    fn joint_prompt_rows(&self) -> usize {
        self.state.max_seq.saturating_sub(1)
    }

    fn prefers_lane_prefill(&self) -> bool {
        true
    }

    fn prefill_joint_lanes(
        &mut self,
        gpu: &mut Gpu,
        slots: &LaneSlots,
        lanes: &[(usize, &[u32])],
        top1: bool,
    ) -> std::result::Result<Vec<DecodeOut>, LaneTransferError> {
        // Validate every input before any GPU state moves: a refusal here
        // keeps the prompts queued for the resident prefill.
        if !slots.arenas.is_empty() || slots.lane_capacity != self.state.max_seq {
            return Err(LaneTransferError::Refused(
                "lfm3 joint prefill expects empty slot arenas at resident KV capacity".into(),
            ));
        }
        if lanes.is_empty() {
            return Err(LaneTransferError::Refused(
                "lfm3 joint prefill has no prompts".into(),
            ));
        }
        {
            let lane_state = self
                .lane_state
                .as_ref()
                .ok_or_else(|| LaneTransferError::Refused("no lfm3 lane state staged".into()))?;
            for &(slot, prompt) in lanes {
                if slot >= lane_state.lane_count() {
                    return Err(LaneTransferError::Refused(format!(
                        "lfm3 joint prefill slot {slot} is not staged"
                    )));
                }
                if prompt.is_empty() || prompt.len() > slots.lane_capacity {
                    return Err(LaneTransferError::Refused(format!(
                        "lfm3 joint prefill prompt length {} outside 1..={}",
                        prompt.len(),
                        slots.lane_capacity
                    )));
                }
                if prompt.iter().any(|&t| t as usize >= self.config.vocab_size) {
                    return Err(LaneTransferError::Refused(
                        "lfm3 joint prefill token outside the vocabulary".into(),
                    ));
                }
            }
        }
        if self.prefill_scratch.is_none() {
            self.prefill_scratch = Some(
                lfm3::prefill::PrefillScratch::new(gpu, &self.config, slots.lane_capacity)
                    .map_err(LaneTransferError::Refused)?,
            );
        }
        let lane_state = self.lane_state.as_ref().expect("lfm3 lane state staged");
        let scratch = self
            .prefill_scratch
            .as_ref()
            .expect("lfm3 prefill scratch initialized");
        // Every error after the first GPU mutation is a transferred failure.
        let outs = lfm3::prefill::prefill_joint(
            &self.config,
            &self.weights,
            lane_state,
            scratch,
            gpu,
            slots.lane_capacity,
            lanes,
            top1,
        )
        .map_err(LaneTransferError::Transferred)?;
        // HIPF-2257: a turn that prefilled into lanes never touched the
        // resident session, so no boundary snapshot exists for it and a
        // follow-up whose re-render diverges from the committed answer finds
        // nothing to restore at k>1 and loses every cached token. Capture
        // each prompt's end boundary from the lane state — prefill_joint runs
        // no decode rows, so every ring sits exactly at its prompt end here.
        self.capture_lane_prompt_ends(gpu, lanes);
        Ok(outs)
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

/// HIPF-2257: capture each joint-prefilled prompt's end boundary from its
/// lane state, so a follow-up whose re-render diverges from the committed
/// answer can still restore it at k>1. Runs right after
/// `lfm3::prefill::prefill_joint`, when every lane's rings sit exactly at
/// its prompt end (the joint prefill runs no decode rows). A refused capture
/// skips like any other capture and never fails the prefill.
impl Lfm3Bundle {
    fn capture_lane_prompt_ends(&mut self, gpu: &mut Gpu, lanes: &[(usize, &[u32])]) {
        if !hipfire_config::developer_bool("HIPFIRE_LFM3_LANE_SNAPSHOTS", true) {
            return;
        }
        let Some(mut session) = self.session.take() else {
            return;
        };
        let mut failed = None;
        for &(slot, prompt) in lanes {
            if prompt.len() < 2 {
                continue;
            }
            let Some(parts) = self.lane_prompt_end_parts(slot, prompt.len()) else {
                continue;
            };
            if let Err(error) =
                session.capture_lane_boundary(gpu, self, prompt, SessionRoute::Ar, parts, true)
            {
                failed = Some(error);
                break;
            }
        }
        self.session = Some(session);
        if let Some(error) = failed {
            eprintln!("[engine] lfm3 lane snapshot capture skipped: {error}");
        }
    }

    /// The prompt-end snapshot parts of one lane, over the lane's own view
    /// buffers (byte 0 of each is the lane's base); mirrors the resident
    /// layout in `lfm3_mesh`.
    fn lane_prompt_end_parts(&self, slot: usize, position: usize) -> Option<SnapshotParts<'_>> {
        let lane_state = self.lane_state.as_ref()?;
        let kv = lane_state.kv_lane(slot)?;
        let cap = lane_state.lane_capacity();
        let mut rows = Vec::with_capacity(kv.k_gpu.len() + kv.v_gpu.len());
        for tensor in kv.k_gpu.iter().chain(&kv.v_gpu) {
            rows.push(RowStream {
                buf: &tensor.buf,
                row_bytes: tensor.buf.size() / cap,
                rows: position,
            });
        }
        let fixed = lane_state
            .conv_lane(slot)?
            .iter()
            .map(|tensor| StatePart {
                buf: &tensor.buf,
                offset: 0,
                bytes: tensor.buf.size(),
            })
            .collect();
        Some(SnapshotParts {
            meta: (position as u64).to_le_bytes().to_vec(),
            layout: StateLayout { fixed, rows },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{
        restore_rows, supports_engine_formats, supports_engine_lanes, DType, EmbeddingFormat,
    };
    use crate::lfm3::lfm3::{
        AttnWeights, ConvWeights, DenseFfn, Lfm3LayerWeights, Lfm3Weights, Mixer,
    };
    use hipfire_runtime::llama::WeightTensor;
    use rdna_compute::GpuTensor;

    fn dummy_tensor(dtype: DType) -> GpuTensor {
        GpuTensor {
            // SAFETY: admission reads only dtype metadata, never the buffer.
            buf: unsafe { hip_bridge::DeviceBuffer::metadata_only(std::ptr::null_mut(), 0) },
            shape: vec![1],
            dtype,
        }
    }

    fn dummy_weight(dtype: DType) -> WeightTensor {
        WeightTensor {
            buf: dummy_tensor(dtype),
            gpu_dtype: dtype,
            m: 1,
            k: 1,
            row_stride: 0,
            awq_scale: None,
            lloyd_lut_e4m3: None,
            lloyd_lut_f16: None,
            lloyd_lut_c16: None,
        }
    }

    fn dummy_ffn() -> DenseFfn {
        DenseFfn {
            w1: dummy_weight(DType::F32),
            w3: dummy_weight(DType::F32),
            w2: dummy_weight(DType::F32),
        }
    }

    fn dummy_layer(mixer: Mixer) -> Lfm3LayerWeights {
        Lfm3LayerWeights {
            operator_norm: dummy_tensor(DType::F32),
            ffn_norm: dummy_tensor(DType::F32),
            post_operator_norm: None,
            post_ffn_norm: None,
            mixer,
            ffn: dummy_ffn(),
        }
    }

    fn synthetic_weights() -> Lfm3Weights {
        Lfm3Weights {
            embed: dummy_tensor(DType::F32),
            embed_format: EmbeddingFormat::F32,
            embedding_norm: dummy_tensor(DType::F32),
            lm_head: dummy_weight(DType::F32),
            layers: vec![
                dummy_layer(Mixer::Conv(ConvWeights {
                    in_proj: dummy_weight(DType::F32),
                    conv_weight: dummy_tensor(DType::F32),
                    out_proj: dummy_weight(DType::F32),
                    conv_state_idx: 0,
                })),
                dummy_layer(Mixer::Attention(AttnWeights {
                    wq: dummy_weight(DType::F32),
                    wk: dummy_weight(DType::F32),
                    wv: dummy_weight(DType::F32),
                    wo: dummy_weight(DType::F32),
                    q_norm: dummy_tensor(DType::F32),
                    k_norm: dummy_tensor(DType::F32),
                    gate_proj: dummy_weight(DType::F32),
                    kv_idx: 0,
                })),
            ],
        }
    }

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
    fn engine_lanes_walk_all_lfm3_projection_weights() {
        let mut weights = synthetic_weights();
        assert!(supports_engine_lanes(&weights));
        macro_rules! rejects_f16 {
            ($projection:expr) => {{
                $projection.gpu_dtype = DType::F16;
                assert!(
                    !supports_engine_lanes(&weights),
                    "{}",
                    stringify!($projection)
                );
                $projection.gpu_dtype = DType::F32;
            }};
        }
        rejects_f16!(weights.lm_head);
        rejects_f16!(weights.layers[0].ffn.w1);
        rejects_f16!(weights.layers[0].ffn.w3);
        rejects_f16!(weights.layers[0].ffn.w2);
        rejects_f16!(weights.layers[1].ffn.w1);
        rejects_f16!(weights.layers[1].ffn.w3);
        rejects_f16!(weights.layers[1].ffn.w2);
        fn conv(weights: &mut Lfm3Weights) -> &mut ConvWeights {
            let Mixer::Conv(conv) = &mut weights.layers[0].mixer else {
                unreachable!()
            };
            conv
        }
        fn attn(weights: &mut Lfm3Weights) -> &mut AttnWeights {
            let Mixer::Attention(attn) = &mut weights.layers[1].mixer else {
                unreachable!()
            };
            attn
        }
        rejects_f16!(conv(&mut weights).in_proj);
        rejects_f16!(conv(&mut weights).out_proj);
        rejects_f16!(attn(&mut weights).wq);
        rejects_f16!(attn(&mut weights).wk);
        rejects_f16!(attn(&mut weights).wv);
        rejects_f16!(attn(&mut weights).wo);
        rejects_f16!(attn(&mut weights).gate_proj);
    }

    #[test]
    fn lane_restore_uses_the_full_committed_prefix() {
        assert_eq!(restore_rows(3, 3, 8).unwrap(), 3);
        assert_eq!(restore_rows(3, 5, 8).unwrap(), 3);
        assert!(restore_rows(3, 2, 8).is_err());
        assert!(restore_rows(9, 9, 8).is_err());
    }
}
