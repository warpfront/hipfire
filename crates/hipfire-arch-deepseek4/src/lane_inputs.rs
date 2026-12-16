// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

use super::{
    attn_state_slots, fill_pos_array_host, PrefillBatchScratch, ATTN_STATE_SLOTS,
    POS_SLOTS_PER_LAYER,
};
use crate::{DeepseekV4Config, DeepseekV4State};
use rdna_compute::Gpu;

fn build_host_inputs(
    cfg: &DeepseekV4Config,
    idx_score_capacity: usize,
    tokens: &[u32],
    states: &[&mut DeepseekV4State],
) -> Vec<i32> {
    let n = tokens.len();
    // The first six columns match the device arrays in `upload`.
    let pos_slots_per_row = (cfg.num_hidden_layers + 1) * POS_SLOTS_PER_LAYER;
    let pos_array_start = 6 * n;
    let pos_array_len = n * pos_slots_per_row;
    let attn_state_start = pos_array_start + pos_array_len;
    let mut host = vec![0_i32; attn_state_start + n * ATTN_STATE_SLOTS];
    let max_compressed = idx_score_capacity as i32;

    for (row, (&token, state)) in tokens.iter().zip(states).enumerate() {
        let position = state.n_tokens as u32;
        let pos = position as i32;
        let slots = attn_state_slots(cfg, state.compressor_cache_placement, max_compressed, pos);

        host[row] = token as i32;
        host[n + row] = pos;
        host[2 * n + row] = slots[1];
        host[3 * n + row] = slots[2];
        host[4 * n + row] = slots[4];
        host[5 * n + row] = slots[5];

        let pos_array_row = pos_array_start + row * pos_slots_per_row;
        fill_pos_array_host(
            cfg,
            &mut host[pos_array_row..pos_array_row + pos_slots_per_row],
            position,
        );
        let attn_state_row = attn_state_start + row * ATTN_STATE_SLOTS;
        host[attn_state_row..attn_state_row + ATTN_STATE_SLOTS].copy_from_slice(&slots);
    }

    host
}

fn as_bytes(values: &[i32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

pub(super) fn upload(
    cfg: &DeepseekV4Config,
    gpu: &mut Gpu,
    pbs: &PrefillBatchScratch,
    tokens: &[u32],
    states: &[&mut DeepseekV4State],
) -> Result<(), String> {
    let n = tokens.len();
    if gpu.active_stream.is_none() {
        gpu.active_stream = Some(
            gpu.hip
                .stream_create()
                .map_err(|e| format!("stream_create for async htod: {e:?}"))?,
        );
    }

    let host = build_host_inputs(cfg, pbs.idx_score_capacity, tokens, states);
    let pos_slots_per_row = (cfg.num_hidden_layers + 1) * POS_SLOTS_PER_LAYER;
    let arrays_len = 6 * n;
    let pos_array_len = n * pos_slots_per_row;
    let attn_state_start = arrays_len + pos_array_len;
    for (dst, column) in [
        &pbs.tokens,
        &pbs.positions,
        &pbs.n_valid_swa_arr,
        &pbs.n_compressed_4_arr,
        &pbs.n_active_topk_4_arr,
        &pbs.n_active_topk_128_arr,
    ]
    .into_iter()
    .zip(host[..arrays_len].chunks_exact(n))
    {
        gpu.memcpy_htod_auto(&dst.buf, as_bytes(column))
            .map_err(|e| format!("upload DeepSeek lane inputs: {e:?}"))?;
    }
    gpu.memcpy_htod_auto(
        &pbs.pos_array_device_batch.buf,
        as_bytes(&host[arrays_len..attn_state_start]),
    )
    .map_err(|e| format!("htod pos_array_device_batch: {e:?}"))?;
    gpu.memcpy_htod_auto(
        &pbs.attn_state_buf_batch.buf,
        as_bytes(&host[attn_state_start..]),
    )
    .map_err(|e| format!("htod attn_state_buf_batch: {e:?}"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_cfg() -> DeepseekV4Config {
        DeepseekV4Config {
            vocab_size: 32,
            hidden_size: 16,
            num_hidden_layers: 2,
            num_attention_heads: 1,
            num_key_value_heads: 1,
            head_dim: 8,
            max_position_embeddings: 256,
            rms_norm_eps: 1e-6,
            q_lora_rank: 8,
            o_lora_rank: 8,
            qk_rope_head_dim: 4,
            o_groups: 1,
            n_routed_experts: 1,
            n_shared_experts: 0,
            num_experts_per_tok: 1,
            moe_intermediate_size: 16,
            routed_scaling_factor: 1.0,
            topk_method: "noaux_tc".into(),
            scoring_func: "sqrtsoftplus".into(),
            norm_topk_prob: true,
            swiglu_limit: 10.0,
            hc_mult: 4,
            hc_sinkhorn_iters: 1,
            hc_eps: 1e-6,
            index_n_heads: 1,
            index_head_dim: 8,
            index_topk: 4,
            compress_ratios: vec![4, 128],
            compress_rope_theta: 160000.0,
            rope_theta: 10000.0,
            rope_scaling_factor: 1.0,
            rope_scaling_original_max_position_embeddings: 256,
            rope_scaling_beta_fast: 32,
            rope_scaling_beta_slow: 1,
            sliding_window: 8,
            num_nextn_predict_layers: 0,
            num_hash_layers: 0,
            reap_keep: None,
            load_dspark: true,
            load_mtp: true,
            mq2r: false,
            mq2rxt: false,
        }
    }

    #[test]
    fn host_inputs_follow_each_lane_position() {
        let cfg = tiny_cfg();
        let mut state0 = DeepseekV4State::new(&cfg).unwrap();
        let mut state1 = DeepseekV4State::new(&cfg).unwrap();
        state0.n_tokens = 3;
        state1.n_tokens = 127;
        let states = [&mut state0, &mut state1];
        let host = build_host_inputs(&cfg, 64, &[17, 23], &states);

        assert_eq!(&host[0..2], &[17, 23]);
        assert_eq!(&host[2..4], &[3, 127]);
        assert_eq!(&host[4..6], &[4, 8]);
        assert_eq!(&host[6..8], &[1, 32]);
        assert_eq!(&host[8..10], &[1, 4]);
        assert_eq!(&host[10..12], &[0, 1]);

        let pos_start = 12;
        let pos_slots = (cfg.num_hidden_layers + 1) * POS_SLOTS_PER_LAYER;
        assert_eq!(
            &host[pos_start..pos_start + pos_slots],
            &[3, 0, 0, 3, 0, 0, 3, 0, 0]
        );
        assert_eq!(
            &host[pos_start + pos_slots..pos_start + 2 * pos_slots],
            &[127, 124, 124, 127, 0, 0, 127, 0, 0],
        );

        let attn_start = pos_start + 2 * pos_slots;
        assert_eq!(
            &host[attn_start..attn_start + ATTN_STATE_SLOTS],
            &[3, 4, 1, 0, 1, 0, 7, 0, 3, -1, 0, -1],
        );
        assert_eq!(
            &host[attn_start + ATTN_STATE_SLOTS..],
            &[7, 8, 32, 1, 4, 1, 7, 31, 127, 0, 31, 0],
        );
    }
}
