// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! LFM2 prompt snapshots and live continuation for the engine loop ([`SessionState`]).
//!
//! Each snapshot at position `p` stores:
//! - Per attention layer (`0..num_attn_layers`), the Q8 KV `RowStream`s for
//!   rows `[0, p)` (K and V).
//! - Per short-convolution layer (`0..num_conv_layers`), the full `[hidden, K - 1]`
//!   F32 rolling conv history as a fixed [`StatePart`].
//!
//! Because LFM2's singleton prefill runs one token at a time (`decode_device`),
//! every position `p` is split-invariant, and both `SessionRoute::Ar` and
//! `SessionRoute::Spec` share one scope so AR and n-gram turns reuse each
//! other's snapshots and live state seamlessly.

use crate::spec_impl::Lfm2MoeBundle;
use hipfire_runtime::session_cache::{
    stride_boundaries, RowStream, SessionCache, SessionDriver, SessionRoute, SessionState,
    SnapshotParts, StateLayout, StatePart,
};
use rdna_compute::Gpu;

/// Rows between periodic stride snapshots of a long prompt.
pub const SESSION_STRIDE: usize = 256;

fn meta_position(meta: &[u8]) -> Result<usize, String> {
    let bytes: [u8; 8] = meta
        .try_into()
        .map_err(|_| "lfm2 session snapshot metadata mismatch".to_string())?;
    Ok(u64::from_le_bytes(bytes) as usize)
}

impl Lfm2MoeBundle {
    /// Run `f` with the session driver temporarily taken out so it can drive
    /// `self` as its [`SessionState`]. Returns `None` when no cache is attached.
    pub(crate) fn with_session<R>(
        &mut self,
        f: impl FnOnce(&mut SessionDriver, &mut Self) -> R,
    ) -> Option<R> {
        let mut session = self.engine.session.take()?;
        let result = f(&mut session, self);
        self.engine.session = Some(session);
        Some(result)
    }

    pub(crate) fn session(&self) -> Option<&SessionDriver> {
        self.engine.session.as_ref()
    }

    /// Attach the engine loop's snapshot cache.
    pub fn attach_session_cache(&mut self, cache: SessionCache) {
        self.engine.session = Some(SessionDriver::new(cache));
    }

    /// Device bytes of one snapshot at [`SESSION_STRIDE`] rows.
    pub fn session_snapshot_bytes(&self) -> usize {
        let p = SESSION_STRIDE.min(self.state.max_seq);
        let cap = self.state.kv.physical_cap.max(1);
        let kv_bytes: usize = self
            .state
            .kv
            .k_gpu
            .iter()
            .chain(&self.state.kv.v_gpu)
            .map(|t| (t.buf.size() / cap) * p)
            .sum();
        let conv_bytes: usize = self.state.conv_states.iter().map(|t| t.buf.size()).sum();
        kv_bytes + conv_bytes
    }

    fn layout(&self, position: usize) -> Result<StateLayout<'_>, String> {
        let cap = self.state.kv.physical_cap;
        if cap == 0 || position > cap {
            return Err(format!(
                "lfm2 session layout: position {position} outside KV capacity {cap}"
            ));
        }
        let mut rows = Vec::with_capacity(self.state.kv.k_gpu.len() * 2);
        for t in self.state.kv.k_gpu.iter().chain(&self.state.kv.v_gpu) {
            let row_bytes = t.buf.size() / cap;
            rows.push(RowStream {
                buf: &t.buf,
                row_bytes,
                rows: position,
            });
        }
        let mut fixed = Vec::with_capacity(self.state.conv_states.len());
        for cs in &self.state.conv_states {
            fixed.push(StatePart {
                buf: &cs.buf,
                offset: 0,
                bytes: cs.buf.size(),
            });
        }
        Ok(StateLayout { fixed, rows })
    }

    fn restore_layout(&self, meta: &[u8]) -> Result<StateLayout<'_>, String> {
        let position = meta_position(meta)?;
        if position == 0 || position >= self.state.max_seq {
            return Err(format!(
                "lfm2 session restore: position {position} on a state of {} rows",
                self.state.max_seq
            ));
        }
        self.layout(position)
    }

    fn apply_finish_restore(&mut self, meta: &[u8]) -> Result<(), String> {
        let position = meta_position(meta)?;
        self.state.n_tokens = position;
        self.state.kv.compact_offset = 0;
        Ok(())
    }
}

impl SessionState for Lfm2MoeBundle {
    fn snapshot_scope(&self, route: SessionRoute) -> Option<String> {
        if !self.state.kv.quant_q8 {
            return None;
        }
        match route {
            SessionRoute::Ar | SessionRoute::Mtp => {
                Some(format!("lfm2/q8/seq{}", self.state.max_seq))
            }
        }
    }

    fn snapshot_boundaries(&self, prompt: &[u32], after: usize, up_to: usize) -> Vec<usize> {
        stride_boundaries(SESSION_STRIDE, prompt, None, after, up_to)
    }

    fn snapshot_parts(
        &mut self,
        _route: SessionRoute,
        position: usize,
    ) -> Result<SnapshotParts<'_>, String> {
        if self.state.retained_state_poisoned {
            return Err("lfm2 session capture: retained state poisoned".into());
        }
        let at = self.state.n_tokens;
        if at != position {
            return Err(format!(
                "lfm2 session capture: state at {at}, not {position}"
            ));
        }
        Ok(SnapshotParts {
            meta: (position as u64).to_le_bytes().to_vec(),
            layout: self.layout(position)?,
        })
    }

    fn restore_parts(
        &mut self,
        gpu: &mut Gpu,
        _route: SessionRoute,
        meta: &[u8],
    ) -> Result<StateLayout<'_>, String> {
        let position = meta_position(meta)?;
        if position == 0 || position >= self.state.max_seq {
            return Err(format!(
                "lfm2 session restore: position {position} on a state of {} rows",
                self.state.max_seq
            ));
        }
        if self.state.retained_state_poisoned {
            self.state.reset(gpu)?;
        }
        self.restore_layout(meta)
    }

    fn finish_restore(
        &mut self,
        _gpu: &mut Gpu,
        _route: SessionRoute,
        meta: &[u8],
    ) -> Result<(), String> {
        self.apply_finish_restore(meta)
    }

    fn live_position(&self, _route: SessionRoute) -> Option<usize> {
        (!self.state.retained_state_poisoned).then_some(self.state.n_tokens)
    }

    fn growth_reserve_bytes(&self, _gpu: &Gpu, _through: usize) -> u64 {
        // LFM2 KV and conv buffers are eagerly allocated at load.
        0
    }

    fn reset(&mut self, gpu: &mut Gpu) -> Result<(), String> {
        self.state.reset(gpu)?;
        self.state.kv.compact_offset = 0;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Lfm2MoeConfig, MixerKind};
    use crate::engine::Lfm2EngineState;
    use crate::lfm2moe::{
        AttnWeights, ConvWeights, DenseFfn, Ffn, Lfm2MoeLayerWeights, Lfm2MoeState, Lfm2MoeWeights,
        Mixer,
    };
    use hipfire_runtime::llama::{EmbeddingFormat, KvCache, VMode, WeightTensor};
    use rdna_compute::{DType, GpuTensor};

    fn dummy_tensor(dtype: DType, elems: usize) -> GpuTensor {
        GpuTensor {
            buf: unsafe {
                hip_bridge::DeviceBuffer::from_raw(0x2000 as *mut std::ffi::c_void, elems * 4)
            },
            shape: vec![elems],
            dtype,
        }
    }

    fn dummy_wt(m: usize, k: usize) -> WeightTensor {
        WeightTensor {
            buf: dummy_tensor(DType::Q8_0, m * k),
            gpu_dtype: DType::Q8_0,
            m,
            k,
            row_stride: 0,
            awq_scale: None,
            lloyd_lut_e4m3: None,
            lloyd_lut_f16: None,
            lloyd_lut_c16: None,
        }
    }

    fn dummy_bundle(max_seq: usize, n_tokens: usize, poisoned: bool) -> Lfm2MoeBundle {
        let cfg = Lfm2MoeConfig {
            hidden_size: 64,
            vocab_size: 128,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            num_key_value_heads: 2,
            head_dim: 32,
            intermediate_size: 128,
            moe_intermediate_size: 0,
            num_experts: 0,
            num_experts_per_tok: 0,
            num_dense_layers: 2,
            conv_kernel_size: 3,
            rms_norm_eps: 1e-5,
            rope_theta: 1_000_000.0,
            max_position_embeddings: max_seq,
            routed_scaling_factor: 1.0,
            norm_topk_prob: true,
            use_expert_bias: true,
            tie_word_embeddings: true,
            layer_types: vec![MixerKind::Conv, MixerKind::Attention],
            reap_keep: None,
        };
        let weights = Lfm2MoeWeights {
            embed: dummy_tensor(DType::Q8_0, 128 * 64),
            embd_format: EmbeddingFormat::Q8_0,
            embedding_norm: dummy_tensor(DType::F32, 64),
            lm_head: dummy_wt(128, 64),
            layers: vec![
                Lfm2MoeLayerWeights {
                    operator_norm: dummy_tensor(DType::F32, 64),
                    mixer: Mixer::Conv(ConvWeights {
                        in_proj: dummy_wt(192, 64),
                        conv_weight: dummy_tensor(DType::F32, 64 * 3),
                        out_proj: dummy_wt(64, 64),
                        conv_state_idx: 0,
                    }),
                    ffn_norm: dummy_tensor(DType::F32, 64),
                    ffn: Ffn::Dense(DenseFfn {
                        w1: dummy_wt(128, 64),
                        w3: dummy_wt(128, 64),
                        w2: dummy_wt(64, 128),
                    }),
                },
                Lfm2MoeLayerWeights {
                    operator_norm: dummy_tensor(DType::F32, 64),
                    mixer: Mixer::Attention(AttnWeights {
                        wq: dummy_wt(64, 64),
                        wk: dummy_wt(64, 64),
                        wv: dummy_wt(64, 64),
                        wo: dummy_wt(64, 64),
                        q_norm: dummy_tensor(DType::F32, 32),
                        k_norm: dummy_tensor(DType::F32, 32),
                        kv_idx: 0,
                    }),
                    ffn_norm: dummy_tensor(DType::F32, 64),
                    ffn: Ffn::Dense(DenseFfn {
                        w1: dummy_wt(128, 64),
                        w3: dummy_wt(128, 64),
                        w2: dummy_wt(64, 128),
                    }),
                },
            ],
        };
        let kv_row_bytes = 64 * 4;
        let kv = KvCache {
            k_gpu: vec![dummy_tensor(DType::F32, max_seq * (kv_row_bytes / 4))],
            v_gpu: vec![dummy_tensor(DType::F32, max_seq * (kv_row_bytes / 4))],
            k_scales: Vec::new(),
            v_scales: Vec::new(),
            kv_dim: 64,
            max_seq,
            physical_cap: max_seq,
            n_kv_heads: 2,
            head_dim: 32,
            quantized: true,
            quant_q8: true,
            quant_int8: false,
            quant_hfq4: false,
            quant_asym4: false,
            quant_asym3: false,
            quant_asym2: false,
            boundary_layers: 0,
            givens_cos: None,
            givens_sin: None,
            quant_fwht: false,
            quant_bf16: false,
            quant_fp8: false,
            v_mode: VMode::Q8,
            layer_is_boundary: vec![false],
            compact_offset: 0,
            admitted_tokens: None,
        };
        let state = Lfm2MoeState {
            kv,
            conv_states: vec![dummy_tensor(DType::F32, 64 * 2)],
            pos_buf: unsafe {
                hip_bridge::DeviceBuffer::from_raw(0x3000 as *mut std::ffi::c_void, 4)
            },
            graph_warmed_up: false,
            retained_warmed_up: false,
            retained_state_poisoned: poisoned,
            max_seq,
            n_tokens,
            h: dummy_tensor(DType::F32, 64),
            tmp: dummy_tensor(DType::F32, 64),
            fa_q: dummy_tensor(DType::F32, 64),
            fa_k: dummy_tensor(DType::F32, 64),
            fa_v: dummy_tensor(DType::F32, 64),
            fa_attn_out: dummy_tensor(DType::F32, 64),
            conv_bcx: dummy_tensor(DType::F32, 192),
            conv_y: dummy_tensor(DType::F32, 64),
            ffn_tmp: dummy_tensor(DType::F32, 64),
            ffn_x_rot: dummy_tensor(DType::F32, 64),
            dense_gate: dummy_tensor(DType::F32, 128),
            dense_up: dummy_tensor(DType::F32, 128),
            dense_act: dummy_tensor(DType::F32, 128),
            router_logits: dummy_tensor(DType::F32, 4),
            topk_indices: dummy_tensor(DType::F32, 4),
            topk_weights: dummy_tensor(DType::F32, 4),
            gate_batch: dummy_tensor(DType::F32, 4),
            up_batch: dummy_tensor(DType::F32, 4),
            rot_batch: dummy_tensor(DType::F32, 4),
            down_expanded: dummy_tensor(DType::F32, 4),
            final_norm_buf: dummy_tensor(DType::F32, 64),
            logits: dummy_tensor(DType::F32, 128),
        };
        Lfm2MoeBundle {
            engine: Lfm2EngineState::new(&cfg),
            config: cfg,
            weights,
            state,
            eos_tok: 2,
            stop_tokens: vec![2],
            vision_config: None,
            vision_weights: None,
            vision_spec: None,
        }
    }

    #[test]
    fn session_snapshot_parts_cover_all_kv_and_conv_layers_and_reject_mismatches() {
        let mut b = dummy_bundle(512, 128, false);
        assert_eq!(
            b.snapshot_scope(SessionRoute::Ar),
            Some("lfm2/q8/seq512".to_string())
        );
        assert_eq!(
            b.snapshot_scope(SessionRoute::Mtp),
            Some("lfm2/q8/seq512".to_string())
        );
        assert_eq!(b.live_position(SessionRoute::Ar), Some(128));
        assert_eq!(
            b.session_snapshot_bytes(),
            2 * (64 * 4) * SESSION_STRIDE + 64 * 2 * 4
        );

        let meta = {
            let parts = b
                .snapshot_parts(SessionRoute::Ar, 128)
                .expect("aligned snapshot captures KV + conv");
            assert_eq!(meta_position(&parts.meta).unwrap(), 128);
            assert_eq!(parts.layout.rows.len(), 2, "1 attn layer => K + V streams");
            assert_eq!(parts.layout.rows[0].rows, 128);
            assert_eq!(parts.layout.fixed.len(), 1, "1 conv layer => 1 fixed part");
            assert_eq!(parts.layout.fixed[0].bytes, 64 * 2 * 4);
            parts.meta
        };

        assert!(
            b.snapshot_parts(SessionRoute::Ar, 64).is_err(),
            "position mismatch must be refused"
        );
        assert!(meta_position(&[1, 2, 3]).is_err());

        let mut poisoned = dummy_bundle(512, 128, true);
        assert_eq!(poisoned.live_position(SessionRoute::Ar), None);
        assert!(poisoned.snapshot_parts(SessionRoute::Ar, 128).is_err());

        // Restore round trip: valid metadata yields matching KV+conv layout and updates state.
        let mut target = dummy_bundle(512, 0, false);
        target.state.kv.compact_offset = 17;
        let restored = target
            .restore_layout(&meta)
            .expect("valid snapshot metadata restores layout");
        assert_eq!(restored.rows.len(), 2);
        assert_eq!(restored.rows[0].rows, 128);
        assert_eq!(restored.fixed.len(), 1);
        assert_eq!(restored.fixed[0].bytes, 64 * 2 * 4);
        target
            .apply_finish_restore(&meta)
            .expect("finish_restore updates n_tokens and clears compact_offset");
        assert_eq!(target.state.n_tokens, 128);
        assert_eq!(target.state.kv.compact_offset, 0);

        // Out-of-bounds and malformed restore metadata must be refused.
        assert!(target.restore_layout(&0u64.to_le_bytes()).is_err());
        assert!(target.restore_layout(&512u64.to_le_bytes()).is_err());
        assert!(target.restore_layout(&[1, 2, 3]).is_err());
    }
}
