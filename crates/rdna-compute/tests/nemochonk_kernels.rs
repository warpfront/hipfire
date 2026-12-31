// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 tibcsi0407
// hipfire — see LICENSE and NOTICE in the project root.

use std::ffi::c_void;

use hip_bridge::DeviceBuffer;
use rdna_compute::gemv::{
    nemochonk_moe_down_check, nemochonk_moe_down_grouped_check, nemochonk_moe_up_check,
    nemochonk_moe_up_grouped_check, nemochonk_moe_zero_unrouted_check,
};
use rdna_compute::index::{
    nemochonk_gather_rows_check, nemochonk_index_score_check, nemochonk_index_select_check,
    nemochonk_layer_norm_check,
};
use rdna_compute::kernels;
use rdna_compute::moe::{nemochonk_comb_norm_check, nemochonk_router_top10_check};
use rdna_compute::norm::{
    nemochonk_conv_seq_check, nemochonk_gdp_decay_beta_check, nemochonk_gdp_norm_check,
    nemochonk_gdp_scan_check, nemochonk_wide_read_check, nemochonk_wide_write_check,
    relu_clamp_sq_check, NEMOCHONK_GDP_SCAN_ROWS,
};
use rdna_compute::{DType, GpuTensor};

struct MetadataTensor {
    _storage: Box<[u8]>,
    tensor: GpuTensor,
}

impl MetadataTensor {
    fn new(len: usize, dtype: DType) -> Self {
        let mut storage = vec![0u8; len * 4].into_boxed_slice();
        let ptr = storage.as_mut_ptr() as *mut c_void;
        let tensor = GpuTensor {
            buf: unsafe { DeviceBuffer::from_raw(ptr, storage.len()) },
            shape: vec![len],
            dtype,
        };
        Self {
            _storage: storage,
            tensor,
        }
    }

    fn alias(&self, len: usize, dtype: DType) -> GpuTensor {
        GpuTensor {
            buf: unsafe { DeviceBuffer::from_raw(self.tensor.buf.as_ptr(), len * 4) },
            shape: vec![len],
            dtype,
        }
    }
}

#[test]
fn wide_shape_checks() {
    let streams = MetadataTensor::new(192, DType::F32);
    let read_logit = MetadataTensor::new(3, DType::F32);
    let norm = MetadataTensor::new(32, DType::F32);
    let out = MetadataTensor::new(64, DType::F32);
    assert!(nemochonk_wide_read_check(
        &streams.tensor,
        &read_logit.tensor,
        &norm.tensor,
        &out.tensor,
        2,
        1.0e-5,
    )
    .is_ok());

    let update = MetadataTensor::new(64, DType::F32);
    let write_logit = MetadataTensor::new(3, DType::F32);
    let retention_logit = MetadataTensor::new(3, DType::F32);
    assert!(nemochonk_wide_write_check(
        &streams.tensor,
        &update.tensor,
        &write_logit.tensor,
        &retention_logit.tensor,
        0.1,
        2,
    )
    .is_ok());

    let zero = MetadataTensor::new(0, DType::F32);
    assert!(nemochonk_wide_read_check(
        &streams.tensor,
        &read_logit.tensor,
        &zero.tensor,
        &out.tensor,
        2,
        1.0e-5,
    )
    .is_err());
    assert!(nemochonk_wide_read_check(
        &streams.tensor,
        &read_logit.tensor,
        &norm.tensor,
        &out.tensor,
        0,
        1.0e-5,
    )
    .is_err());
    assert!(nemochonk_wide_read_check(
        &streams.tensor,
        &read_logit.tensor,
        &norm.tensor,
        &out.tensor,
        2,
        0.0,
    )
    .is_err());

    let short_logits = MetadataTensor::new(2, DType::F32);
    assert!(nemochonk_wide_read_check(
        &streams.tensor,
        &short_logits.tensor,
        &norm.tensor,
        &out.tensor,
        2,
        1.0e-5,
    )
    .is_err());
    let short_streams = MetadataTensor::new(191, DType::F32);
    assert!(nemochonk_wide_read_check(
        &short_streams.tensor,
        &read_logit.tensor,
        &norm.tensor,
        &out.tensor,
        2,
        1.0e-5,
    )
    .is_err());
    let bf16_logits = MetadataTensor::new(3, DType::BF16);
    assert!(nemochonk_wide_read_check(
        &streams.tensor,
        &bf16_logits.tensor,
        &norm.tensor,
        &out.tensor,
        2,
        1.0e-5,
    )
    .is_err());
    let out_alias = streams.alias(64, DType::F32);
    assert!(nemochonk_wide_read_check(
        &streams.tensor,
        &read_logit.tensor,
        &norm.tensor,
        &out_alias,
        2,
        1.0e-5,
    )
    .is_err());

    assert!(nemochonk_wide_write_check(
        &streams.tensor,
        &update.tensor,
        &write_logit.tensor,
        &retention_logit.tensor,
        0.1,
        0,
    )
    .is_err());
    let update_alias = streams.alias(64, DType::F32);
    assert!(nemochonk_wide_write_check(
        &streams.tensor,
        &update_alias,
        &write_logit.tensor,
        &retention_logit.tensor,
        0.1,
        2,
    )
    .is_err());
    assert!(nemochonk_wide_write_check(
        &short_streams.tensor,
        &update.tensor,
        &write_logit.tensor,
        &retention_logit.tensor,
        0.1,
        2,
    )
    .is_err());
}

#[test]
fn wide_source_entries() {
    let read = kernels::NEMOCHONK_WIDE_READ_SRC;
    assert_eq!(read.matches("extern \"C\" __global__ void").count(), 1);
    assert!(read.contains("void nemochonk_wide_read("));
    assert!(read.contains("sigmoid"));
    assert!(read.contains("rsqrtf"));
    assert!(read.contains("(w0 * s0 + w1 * s1) + w2 * s2"));
    assert!(read.contains("sdata[0] / (float)dim + eps"));

    let write = kernels::NEMOCHONK_WIDE_WRITE_SRC;
    assert_eq!(write.matches("extern \"C\" __global__ void").count(), 1);
    assert!(write.contains("void nemochonk_wide_write("));
    assert!(write.contains("sigmoid"));
    assert!(write.contains("keep"));
    assert!(write.contains("gain"));
    assert!(write.contains("max_forget"));
    assert!(write.contains("-retention_logit"));
}

#[test]
fn gdp_shape_checks() {
    let channels = 4;
    let tokens = 5;
    let raw = MetadataTensor::new(tokens * channels, DType::F32);
    let weight = MetadataTensor::new(4 * channels, DType::F32);
    let ring = MetadataTensor::new(3 * channels, DType::F32);
    let post = MetadataTensor::new(tokens * channels, DType::F32);
    assert!(nemochonk_conv_seq_check(
        &raw.tensor,
        &weight.tensor,
        &ring.tensor,
        &post.tensor,
        channels,
        tokens,
    )
    .is_ok());
    assert!(nemochonk_conv_seq_check(
        &raw.tensor,
        &weight.tensor,
        &ring.tensor,
        &post.tensor,
        0,
        tokens,
    )
    .is_err());
    assert!(nemochonk_conv_seq_check(
        &raw.tensor,
        &weight.tensor,
        &ring.tensor,
        &post.tensor,
        channels,
        0,
    )
    .is_err());
    let short_ring = MetadataTensor::new(3 * channels - 1, DType::F32);
    assert!(nemochonk_conv_seq_check(
        &raw.tensor,
        &weight.tensor,
        &short_ring.tensor,
        &post.tensor,
        channels,
        tokens,
    )
    .is_err());
    let short_raw = MetadataTensor::new(tokens * channels - 1, DType::F32);
    assert!(nemochonk_conv_seq_check(
        &short_raw.tensor,
        &weight.tensor,
        &ring.tensor,
        &post.tensor,
        channels,
        tokens,
    )
    .is_err());
    let bf16_weight = MetadataTensor::new(4 * channels, DType::BF16);
    assert!(nemochonk_conv_seq_check(
        &raw.tensor,
        &bf16_weight.tensor,
        &ring.tensor,
        &post.tensor,
        channels,
        tokens,
    )
    .is_err());
    let raw_alias = raw.alias(tokens * channels, DType::F32);
    assert!(nemochonk_conv_seq_check(
        &raw.tensor,
        &weight.tensor,
        &ring.tensor,
        &raw_alias,
        channels,
        tokens,
    )
    .is_ok());

    let norm_len = tokens * 24 * 64;
    let x = MetadataTensor::new(norm_len, DType::F32);
    let o_norm = MetadataTensor::new(24 * 64, DType::F32);
    let out = MetadataTensor::new(norm_len, DType::F32);
    let eps = 1.0e-5;
    assert!(nemochonk_gdp_norm_check(&x.tensor, &o_norm.tensor, &out.tensor, tokens, eps,).is_ok());
    assert!(nemochonk_gdp_norm_check(&x.tensor, &o_norm.tensor, &out.tensor, 0, eps,).is_err());
    assert!(
        nemochonk_gdp_norm_check(&x.tensor, &o_norm.tensor, &out.tensor, tokens, 0.0,).is_err()
    );
    let short_x = MetadataTensor::new(norm_len - 1, DType::F32);
    assert!(
        nemochonk_gdp_norm_check(&short_x.tensor, &o_norm.tensor, &out.tensor, tokens, eps,)
            .is_err()
    );
    let short_o_norm = MetadataTensor::new(24 * 64 - 1, DType::F32);
    assert!(
        nemochonk_gdp_norm_check(&x.tensor, &short_o_norm.tensor, &out.tensor, tokens, eps,)
            .is_err()
    );
    let out_alias = o_norm.alias(24 * 64, DType::F32);
    assert!(nemochonk_gdp_norm_check(&x.tensor, &o_norm.tensor, &out_alias, tokens, eps,).is_err());
    let x_alias = x.alias(norm_len, DType::F32);
    assert!(nemochonk_gdp_norm_check(&x.tensor, &o_norm.tensor, &x_alias, tokens, eps,).is_ok());

    let state_len = 24 * 64 * 128;
    let q_len = tokens * 24 * 128;
    let k_len = tokens * 72 * 128;
    let v_len = tokens * 72 * 64;
    let decay_len = tokens * 24;
    let beta_len = tokens * 72;
    let ov_len = tokens * 24 * 64;
    let state = MetadataTensor::new(state_len, DType::F32);
    let q_norm = MetadataTensor::new(q_len, DType::F32);
    let k_norm = MetadataTensor::new(k_len, DType::F32);
    let v_post = MetadataTensor::new(v_len, DType::F32);
    let decay = MetadataTensor::new(decay_len, DType::F32);
    let beta = MetadataTensor::new(beta_len, DType::F32);
    let ov = MetadataTensor::new(ov_len, DType::F32);
    assert!(nemochonk_gdp_scan_check(
        &state.tensor,
        &q_norm.tensor,
        &k_norm.tensor,
        &v_post.tensor,
        &decay.tensor,
        &beta.tensor,
        &ov.tensor,
        tokens,
    )
    .is_ok());
    assert!(nemochonk_gdp_scan_check(
        &state.tensor,
        &q_norm.tensor,
        &k_norm.tensor,
        &v_post.tensor,
        &decay.tensor,
        &beta.tensor,
        &ov.tensor,
        0,
    )
    .is_err());
    let short_state = MetadataTensor::new(state_len - 1, DType::F32);
    assert!(nemochonk_gdp_scan_check(
        &short_state.tensor,
        &q_norm.tensor,
        &k_norm.tensor,
        &v_post.tensor,
        &decay.tensor,
        &beta.tensor,
        &ov.tensor,
        tokens,
    )
    .is_err());
    let short_q = MetadataTensor::new(q_len - 1, DType::F32);
    assert!(nemochonk_gdp_scan_check(
        &state.tensor,
        &short_q.tensor,
        &k_norm.tensor,
        &v_post.tensor,
        &decay.tensor,
        &beta.tensor,
        &ov.tensor,
        tokens,
    )
    .is_err());
    let bf16_beta = MetadataTensor::new(beta_len, DType::BF16);
    assert!(nemochonk_gdp_scan_check(
        &state.tensor,
        &q_norm.tensor,
        &k_norm.tensor,
        &v_post.tensor,
        &decay.tensor,
        &bf16_beta.tensor,
        &ov.tensor,
        tokens,
    )
    .is_err());
    let ov_alias = state.alias(ov_len, DType::F32);
    assert!(nemochonk_gdp_scan_check(
        &state.tensor,
        &q_norm.tensor,
        &k_norm.tensor,
        &v_post.tensor,
        &decay.tensor,
        &beta.tensor,
        &ov_alias,
        tokens,
    )
    .is_err());

    let decay_raw = MetadataTensor::new(decay_len, DType::F32);
    let dt_bias = MetadataTensor::new(24, DType::F32);
    let a_log = MetadataTensor::new(24, DType::F32);
    let beta_raw = MetadataTensor::new(beta_len, DType::F32);
    let decay_out = MetadataTensor::new(decay_len, DType::F32);
    let beta_out = MetadataTensor::new(beta_len, DType::F32);
    assert!(nemochonk_gdp_decay_beta_check(
        &decay_raw.tensor,
        &dt_bias.tensor,
        &a_log.tensor,
        &beta_raw.tensor,
        &decay_out.tensor,
        &beta_out.tensor,
        tokens,
    )
    .is_ok());
    assert!(nemochonk_gdp_decay_beta_check(
        &decay_raw.tensor,
        &dt_bias.tensor,
        &a_log.tensor,
        &beta_raw.tensor,
        &decay_out.tensor,
        &beta_out.tensor,
        0,
    )
    .is_err());
    let short_decay_raw = MetadataTensor::new(decay_len - 1, DType::F32);
    assert!(nemochonk_gdp_decay_beta_check(
        &short_decay_raw.tensor,
        &dt_bias.tensor,
        &a_log.tensor,
        &beta_raw.tensor,
        &decay_out.tensor,
        &beta_out.tensor,
        tokens,
    )
    .is_err());
    let short_dt_bias = MetadataTensor::new(23, DType::F32);
    assert!(nemochonk_gdp_decay_beta_check(
        &decay_raw.tensor,
        &short_dt_bias.tensor,
        &a_log.tensor,
        &beta_raw.tensor,
        &decay_out.tensor,
        &beta_out.tensor,
        tokens,
    )
    .is_err());
    let short_beta_raw = MetadataTensor::new(beta_len - 1, DType::F32);
    assert!(nemochonk_gdp_decay_beta_check(
        &decay_raw.tensor,
        &dt_bias.tensor,
        &a_log.tensor,
        &short_beta_raw.tensor,
        &decay_out.tensor,
        &beta_out.tensor,
        tokens,
    )
    .is_err());
    let decay_alias = decay_raw.alias(decay_len, DType::F32);
    assert!(nemochonk_gdp_decay_beta_check(
        &decay_raw.tensor,
        &dt_bias.tensor,
        &a_log.tensor,
        &beta_raw.tensor,
        &decay_alias,
        &beta_out.tensor,
        tokens,
    )
    .is_ok());
    let beta_alias = beta_raw.alias(beta_len, DType::F32);
    assert!(nemochonk_gdp_decay_beta_check(
        &decay_raw.tensor,
        &dt_bias.tensor,
        &a_log.tensor,
        &beta_raw.tensor,
        &decay_out.tensor,
        &beta_alias,
        tokens,
    )
    .is_ok());
}

#[test]
fn gdp_source_entries() {
    let conv = kernels::NEMOCHONK_CONV_SEQ_SRC;
    assert_eq!(conv.matches("extern \"C\" __global__ void").count(), 1);
    assert!(conv.contains("void nemochonk_conv_seq("));
    assert!(conv.contains("w[c*4+3]"));
    assert!(conv.contains("ring[c*3"));
    assert!(conv.contains("expf(-y)"));
    assert!(conv.contains("y * sigmoid"));

    let norm = kernels::NEMOCHONK_GDP_NORM_SRC;
    assert_eq!(norm.matches("extern \"C\" __global__ void").count(), 1);
    assert!(norm.contains("void nemochonk_gdp_norm("));
    assert!(norm.contains("sdata[0] / 64.0f + eps"));
    assert!(norm.contains("(value * inv) * o_norm"));

    let scan = kernels::NEMOCHONK_GDP_SCAN_SRC;
    assert_eq!(scan.matches("extern \"C\" __global__ void").count(), 1);
    assert!(scan.contains("void nemochonk_gdp_scan("));
    assert!(scan.contains("for (int j = 0; j < 3; ++j)"));
    assert!(scan.contains("expf(decay"));

    let decay_beta = kernels::NEMOCHONK_GDP_DECAY_BETA_SRC;
    assert_eq!(
        decay_beta.matches("extern \"C\" __global__ void").count(),
        1
    );
    assert!(decay_beta.contains("void nemochonk_gdp_decay_beta("));
    assert!(decay_beta.contains("nemo_decay_softplus"));
    assert!(decay_beta.contains("x > 20.0f"));
    assert!(decay_beta.contains("x < -20.0f"));
    assert!(decay_beta.contains("expf(-beta_raw[i])"));
}

#[test]
fn gdp_scan_rows_matches_kernel_default() {
    let scan = kernels::NEMOCHONK_GDP_SCAN_SRC;
    let default = scan
        .lines()
        .find_map(|line| {
            line.strip_prefix("#define NEMO_GDP_SCAN_ROWS ")
                .and_then(|value| value.trim().parse::<usize>().ok())
        })
        .expect("kernel defines the default NEMO_GDP_SCAN_ROWS");
    assert_eq!(NEMOCHONK_GDP_SCAN_ROWS, default);
    assert!(scan.contains("#ifndef NEMO_GDP_SCAN_ROWS"));
    assert!(scan.contains("#error"));
}

#[test]
fn card3_shape_checks() {
    let activation = MetadataTensor::new(257, DType::F32);
    assert!(relu_clamp_sq_check(&activation.tensor, 16.0).is_ok());
    assert!(relu_clamp_sq_check(&activation.tensor, 0.0).is_err());
    assert!(relu_clamp_sq_check(&activation.tensor, f32::NAN).is_err());
    let empty = MetadataTensor::new(0, DType::F32);
    assert!(relu_clamp_sq_check(&empty.tensor, 16.0).is_err());
    let bf16_activation = MetadataTensor::new(257, DType::BF16);
    assert!(relu_clamp_sq_check(&bf16_activation.tensor, 16.0).is_err());
    let activation_storage = MetadataTensor::new(256, DType::F32);
    let short_activation = GpuTensor {
        buf: unsafe { DeviceBuffer::from_raw(activation_storage.tensor.buf.as_ptr(), 256 * 4) },
        shape: vec![257],
        dtype: DType::F32,
    };
    assert!(relu_clamp_sq_check(&short_activation, 16.0).is_err());

    let tokens = 2;
    let experts = 64;
    let logits = MetadataTensor::new(tokens * experts, DType::F32);
    let bias = MetadataTensor::new(experts, DType::F32);
    let ids = MetadataTensor::new(tokens * 10, DType::Raw);
    let wts = MetadataTensor::new(tokens * 10, DType::F32);
    assert!(nemochonk_router_top10_check(
        &logits.tensor,
        &bias.tensor,
        &ids.tensor,
        &wts.tensor,
        tokens,
    )
    .is_ok());
    let zero_logits = MetadataTensor::new(0, DType::F32);
    let zero_ids = MetadataTensor::new(0, DType::Raw);
    let zero_wts = MetadataTensor::new(0, DType::F32);
    assert!(nemochonk_router_top10_check(
        &zero_logits.tensor,
        &bias.tensor,
        &zero_ids.tensor,
        &zero_wts.tensor,
        0,
    )
    .is_ok());
    let too_few_experts = MetadataTensor::new(9, DType::F32);
    assert!(nemochonk_router_top10_check(
        &logits.tensor,
        &too_few_experts.tensor,
        &ids.tensor,
        &wts.tensor,
        tokens,
    )
    .is_err());
    let short_ids = MetadataTensor::new(tokens * 10 - 1, DType::Raw);
    assert!(nemochonk_router_top10_check(
        &logits.tensor,
        &bias.tensor,
        &short_ids.tensor,
        &wts.tensor,
        tokens,
    )
    .is_err());
    let bf16_ids = MetadataTensor::new(tokens * 10, DType::BF16);
    assert!(nemochonk_router_top10_check(
        &logits.tensor,
        &bias.tensor,
        &bf16_ids.tensor,
        &wts.tensor,
        tokens,
    )
    .is_err());
    let ids_on_logits = logits.alias(tokens * 10, DType::Raw);
    assert!(nemochonk_router_top10_check(
        &logits.tensor,
        &bias.tensor,
        &ids_on_logits,
        &wts.tensor,
        tokens,
    )
    .is_err());
    let wts_on_ids = ids.alias(tokens * 10, DType::F32);
    assert!(nemochonk_router_top10_check(
        &logits.tensor,
        &bias.tensor,
        &ids.tensor,
        &wts_on_ids,
        tokens,
    )
    .is_err());

    let width = 32;
    let dn = MetadataTensor::new(tokens * 10 * width, DType::F32);
    let combine_wts = MetadataTensor::new(tokens * 10, DType::F32);
    let norm = MetadataTensor::new(width, DType::F32);
    let out = MetadataTensor::new(tokens * width, DType::F32);
    assert!(nemochonk_comb_norm_check(
        &dn.tensor,
        &combine_wts.tensor,
        &norm.tensor,
        &out.tensor,
        3.16,
        1.0e-5,
        tokens,
    )
    .is_ok());
    let wide_dn = MetadataTensor::new(10 * 768, DType::F32);
    let wide_wts = MetadataTensor::new(10, DType::F32);
    let wide_norm = MetadataTensor::new(768, DType::F32);
    let wide_out = MetadataTensor::new(768, DType::F32);
    assert!(nemochonk_comb_norm_check(
        &wide_dn.tensor,
        &wide_wts.tensor,
        &wide_norm.tensor,
        &wide_out.tensor,
        3.16,
        1.0e-5,
        1,
    )
    .is_ok());
    assert!(nemochonk_comb_norm_check(
        &dn.tensor,
        &combine_wts.tensor,
        &norm.tensor,
        &out.tensor,
        3.16,
        1.0e-5,
        0,
    )
    .is_err());
    assert!(nemochonk_comb_norm_check(
        &dn.tensor,
        &combine_wts.tensor,
        &norm.tensor,
        &out.tensor,
        3.16,
        0.0,
        tokens,
    )
    .is_err());
    assert!(nemochonk_comb_norm_check(
        &dn.tensor,
        &combine_wts.tensor,
        &norm.tensor,
        &out.tensor,
        f32::NAN,
        1.0e-5,
        tokens,
    )
    .is_err());
    let short_dn = MetadataTensor::new(tokens * 10 * width - 1, DType::F32);
    assert!(nemochonk_comb_norm_check(
        &short_dn.tensor,
        &combine_wts.tensor,
        &norm.tensor,
        &out.tensor,
        3.16,
        1.0e-5,
        tokens,
    )
    .is_err());
    let bf16_norm = MetadataTensor::new(width, DType::BF16);
    assert!(nemochonk_comb_norm_check(
        &dn.tensor,
        &combine_wts.tensor,
        &bf16_norm.tensor,
        &out.tensor,
        3.16,
        1.0e-5,
        tokens,
    )
    .is_err());
    let out_on_dn = dn.alias(tokens * width, DType::F32);
    assert!(nemochonk_comb_norm_check(
        &dn.tensor,
        &combine_wts.tensor,
        &norm.tensor,
        &out_on_dn,
        3.16,
        1.0e-5,
        tokens,
    )
    .is_err());

    let moe_tokens = 2;
    let moe_k = 96;
    let moe_rows = 3;
    let moe_experts = 8;
    let lat = MetadataTensor::new(moe_tokens * moe_k, DType::F32);
    let up_ptrs = MetadataTensor::new(2 * moe_experts, DType::F32);
    let moe_ids = MetadataTensor::new(moe_tokens * 10, DType::Raw);
    let act = MetadataTensor::new(moe_tokens * 10 * moe_rows, DType::F32);
    assert!(nemochonk_moe_up_check(
        &lat.tensor,
        &up_ptrs.tensor,
        &moe_ids.tensor,
        &act.tensor,
        16.0,
        moe_tokens,
    )
    .is_ok());
    assert!(nemochonk_moe_up_check(
        &lat.tensor,
        &up_ptrs.tensor,
        &moe_ids.tensor,
        &act.tensor,
        0.0,
        moe_tokens,
    )
    .is_err());
    assert!(nemochonk_moe_up_check(
        &lat.tensor,
        &up_ptrs.tensor,
        &moe_ids.tensor,
        &act.tensor,
        16.0,
        0,
    )
    .is_err());
    let short_act = MetadataTensor::new(moe_tokens * 10 * moe_rows - 1, DType::F32);
    assert!(nemochonk_moe_up_check(
        &lat.tensor,
        &up_ptrs.tensor,
        &moe_ids.tensor,
        &short_act.tensor,
        16.0,
        moe_tokens,
    )
    .is_err());
    let bf16_lat = MetadataTensor::new(moe_tokens * moe_k, DType::BF16);
    assert!(nemochonk_moe_up_check(
        &bf16_lat.tensor,
        &up_ptrs.tensor,
        &moe_ids.tensor,
        &act.tensor,
        16.0,
        moe_tokens,
    )
    .is_err());
    let bf16_ptrs = MetadataTensor::new(2 * moe_experts, DType::BF16);
    assert!(nemochonk_moe_up_check(
        &lat.tensor,
        &bf16_ptrs.tensor,
        &moe_ids.tensor,
        &act.tensor,
        16.0,
        moe_tokens,
    )
    .is_err());
    let odd_ptrs = MetadataTensor::new(2 * moe_experts - 1, DType::F32);
    assert!(nemochonk_moe_up_check(
        &lat.tensor,
        &odd_ptrs.tensor,
        &moe_ids.tensor,
        &act.tensor,
        16.0,
        moe_tokens,
    )
    .is_err());
    let bad_k_lat = MetadataTensor::new(moe_tokens * 31, DType::F32);
    assert!(nemochonk_moe_up_check(
        &bad_k_lat.tensor,
        &up_ptrs.tensor,
        &moe_ids.tensor,
        &act.tensor,
        16.0,
        moe_tokens,
    )
    .is_err());
    let act_on_lat = lat.alias(act.tensor.shape[0], DType::F32);
    assert!(nemochonk_moe_up_check(
        &lat.tensor,
        &up_ptrs.tensor,
        &moe_ids.tensor,
        &act_on_lat,
        16.0,
        moe_tokens,
    )
    .is_err());

    let down_act = MetadataTensor::new(moe_tokens * 10 * moe_k, DType::F32);
    let down_ptrs = MetadataTensor::new(2 * moe_experts, DType::F32);
    let dn = MetadataTensor::new(moe_tokens * 10 * moe_rows, DType::F32);
    assert!(nemochonk_moe_down_check(
        &down_act.tensor,
        &down_ptrs.tensor,
        &moe_ids.tensor,
        &dn.tensor,
        moe_tokens,
    )
    .is_ok());
    assert!(nemochonk_moe_down_check(
        &down_act.tensor,
        &down_ptrs.tensor,
        &moe_ids.tensor,
        &dn.tensor,
        0,
    )
    .is_err());
    let short_dn = MetadataTensor::new(moe_tokens * 10 * moe_rows - 1, DType::F32);
    assert!(nemochonk_moe_down_check(
        &down_act.tensor,
        &down_ptrs.tensor,
        &moe_ids.tensor,
        &short_dn.tensor,
        moe_tokens,
    )
    .is_err());
    let bf16_down_act = MetadataTensor::new(moe_tokens * 10 * moe_k, DType::BF16);
    assert!(nemochonk_moe_down_check(
        &bf16_down_act.tensor,
        &down_ptrs.tensor,
        &moe_ids.tensor,
        &dn.tensor,
        moe_tokens,
    )
    .is_err());
    let dn_on_act = down_act.alias(dn.tensor.shape[0], DType::F32);
    assert!(nemochonk_moe_down_check(
        &down_act.tensor,
        &down_ptrs.tensor,
        &moe_ids.tensor,
        &dn_on_act,
        moe_tokens,
    )
    .is_err());
}

#[test]
fn card3_source_entries() {
    let activation = kernels::RELU_CLAMP_SQ_SRC;
    assert_eq!(
        activation.matches("extern \"C\" __global__ void").count(),
        1
    );
    assert!(activation.contains("void relu_clamp_sq("));
    assert!(activation.contains("clamp * tanhf(t / clamp)"));
    assert!(activation.contains("x[i] = y * y"));

    let router = kernels::NEMOCHONK_ROUTER_TOP10_SRC;
    assert_eq!(router.matches("extern \"C\" __global__ void").count(), 1);
    assert!(router.contains("void nemochonk_router_top10("));
    assert!(router.contains("value + bias[i]"));
    assert!(router.contains("bits >> 31"));
    assert!(router.contains("a < b"));
    assert!(router.contains("const float weight = sig[id]"));
    assert!(router.contains("wsum += weight"));

    let combine = kernels::NEMOCHONK_COMB_NORM_SRC;
    assert_eq!(combine.matches("extern \"C\" __global__ void").count(), 1);
    assert!(combine.contains("void nemochonk_comb_norm("));
    assert!(combine.contains("comb += wts"));
    assert!(combine.contains("comb * routed_scale"));
    assert!(combine.contains("ss / (float)dim + eps"));
    assert!(combine.contains("(scomb[k] * scomb[dim]) * latent_norm[k]"));

    let up = kernels::NEMOCHONK_MOE_UP_SRC;
    assert_eq!(up.matches("extern \"C\" __global__ void").count(), 1);
    assert!(up.contains("void nemochonk_moe_up("));
    assert!(up.contains("#define NEMO_MOE_UP_ROWS 8"));
    assert!(up.contains("__launch_bounds__(32, 16)"));
    assert!(up.contains("__shfl_down"));
    assert!(up.contains("fmaf(s * 16384.0f, block_scale"));
    assert!(up.contains("__builtin_memcpy"));
    assert!(up.contains("float4"));
    assert!(up.contains("0x000F000F"));
    assert!(up.contains("__builtin_bit_cast"));
    assert!(up.contains("0x00400000u"));
    assert!(up.contains("expert >= (unsigned int)n_experts"));
    assert!(up.contains("clamp * tanhf(s / clamp)"));
    assert!(up.contains("y * y"));

    let down = kernels::NEMOCHONK_MOE_DOWN_SRC;
    assert_eq!(down.matches("extern \"C\" __global__ void").count(), 1);
    assert!(down.contains("void nemochonk_moe_down("));
    assert!(down.contains("#define NEMO_MOE_DOWN_ROWS 8"));
    assert!(down.contains("__launch_bounds__(32, 16)"));
    assert!(down.contains("__shfl_down"));
    assert!(down.contains("fmaf(s * 16384.0f, block_scale"));
    assert!(down.contains("__builtin_memcpy"));
    assert!(down.contains("float4"));
    assert!(down.contains("0x000F000F"));
    assert!(down.contains("__builtin_bit_cast"));
    assert!(down.contains("0x00400000u"));
    assert!(down.contains("expert >= (unsigned int)n_experts"));
    assert!(!down.contains("tanhf"));
}

#[test]
fn nemo_moe_grid_limits_rejected() {
    // Fabricate huge extents with alias() over a one-word backing tensor:
    // the shape checks and the grid check run before any buffer-size
    // validation, so no allocation for the huge extents is needed.
    let base = MetadataTensor::new(1, DType::F32);
    let ptrs = base.alias(16, DType::F32);
    let k = 32usize;

    // rows.div_ceil(ROWS) * 32 exceeds u32 at one route.
    let huge_rows = i32::MAX as usize;
    let lat = base.alias(k, DType::F32);
    let ids = base.alias(10, DType::Raw);
    let act = base.alias(10 * huge_rows, DType::F32);
    // Later checks would also refuse these fabricated tensors, so the message
    // is what shows that the grid check is the one that did.
    let refused = |result: Result<(), String>, what: &str| {
        let error = result.expect_err("oversized grid accepted");
        assert!(error.contains(what), "{error}");
    };
    refused(
        nemochonk_moe_up_check(&lat, &ptrs, &ids, &act, 16.0, 1),
        "row-group grid extent",
    );

    let down_act = base.alias(10 * k, DType::F32);
    let dn = base.alias(10 * huge_rows, DType::F32);
    refused(
        nemochonk_moe_down_check(&down_act, &ptrs, &ids, &dn, 1),
        "row-group grid extent",
    );

    // n_tokens * 10 exceeds u32 when n_tokens is i32::MAX.
    let many_tokens = i32::MAX as usize;
    let routes = many_tokens * 10;
    let lat = base.alias(many_tokens * k, DType::F32);
    let ids = base.alias(routes, DType::Raw);
    let act = base.alias(routes, DType::F32);
    refused(
        nemochonk_moe_up_check(&lat, &ptrs, &ids, &act, 16.0, many_tokens),
        "route grid extent",
    );

    let down_act = base.alias(routes * k, DType::F32);
    let dn = base.alias(routes, DType::F32);
    refused(
        nemochonk_moe_down_check(&down_act, &ptrs, &ids, &dn, many_tokens),
        "route grid extent",
    );

    let grouped_sorted = base.alias(144, DType::F32);
    let grouped_tiles = base.alias(9, DType::Raw);
    let grouped_lat = base.alias(k, DType::F32);
    let grouped_act = base.alias(10 * huge_rows, DType::F32);
    refused(
        nemochonk_moe_up_grouped_check(
            &grouped_lat,
            &ptrs,
            &grouped_sorted,
            &grouped_tiles,
            &grouped_act,
            16.0,
            1,
            144,
        ),
        "row-group grid extent",
    );
    let grouped_down_act = base.alias(10 * k, DType::F32);
    refused(
        nemochonk_moe_down_grouped_check(
            &grouped_down_act,
            &ptrs,
            &grouped_sorted,
            &grouped_tiles,
            &grouped_act,
            1,
            144,
        ),
        "row-group grid extent",
    );
}

#[test]
fn grouped_moe_shape_checks() {
    let tokens = 2;
    let routes = tokens * 10;
    let experts = 8;
    let grouped_rows = 144;
    let tile_count = grouped_rows / 16;
    let k = 96;
    let rows = 3;
    let lat = MetadataTensor::new(tokens * k, DType::F32);
    let up_ptrs = MetadataTensor::new(2 * experts, DType::F32);
    let sorted = MetadataTensor::new(grouped_rows, DType::F32);
    let tiles = MetadataTensor::new(tile_count, DType::Raw);
    let act = MetadataTensor::new(routes * rows, DType::F32);
    assert!(nemochonk_moe_up_grouped_check(
        &lat.tensor,
        &up_ptrs.tensor,
        &sorted.tensor,
        &tiles.tensor,
        &act.tensor,
        16.0,
        tokens,
        grouped_rows,
    )
    .is_ok());
    assert!(nemochonk_moe_up_grouped_check(
        &lat.tensor,
        &up_ptrs.tensor,
        &sorted.tensor,
        &tiles.tensor,
        &act.tensor,
        0.0,
        tokens,
        grouped_rows,
    )
    .is_err());
    assert!(nemochonk_moe_up_grouped_check(
        &lat.tensor,
        &up_ptrs.tensor,
        &sorted.tensor,
        &tiles.tensor,
        &act.tensor,
        16.0,
        0,
        grouped_rows,
    )
    .is_err());
    let short_sorted = MetadataTensor::new(grouped_rows - 1, DType::F32);
    assert!(nemochonk_moe_up_grouped_check(
        &lat.tensor,
        &up_ptrs.tensor,
        &short_sorted.tensor,
        &tiles.tensor,
        &act.tensor,
        16.0,
        tokens,
        grouped_rows,
    )
    .is_err());
    let short_tiles = MetadataTensor::new(tile_count - 1, DType::Raw);
    assert!(nemochonk_moe_up_grouped_check(
        &lat.tensor,
        &up_ptrs.tensor,
        &sorted.tensor,
        &short_tiles.tensor,
        &act.tensor,
        16.0,
        tokens,
        grouped_rows,
    )
    .is_err());
    assert!(nemochonk_moe_up_grouped_check(
        &lat.tensor,
        &up_ptrs.tensor,
        &sorted.tensor,
        &tiles.tensor,
        &act.tensor,
        16.0,
        tokens,
        0,
    )
    .is_err());
    assert!(nemochonk_moe_up_grouped_check(
        &lat.tensor,
        &up_ptrs.tensor,
        &sorted.tensor,
        &tiles.tensor,
        &act.tensor,
        16.0,
        tokens,
        128,
    )
    .is_err());
    let bad_lat = MetadataTensor::new(tokens * 31, DType::F32);
    assert!(nemochonk_moe_up_grouped_check(
        &bad_lat.tensor,
        &up_ptrs.tensor,
        &sorted.tensor,
        &tiles.tensor,
        &act.tensor,
        16.0,
        tokens,
        grouped_rows,
    )
    .is_err());
    let short_act = MetadataTensor::new(routes * rows - 1, DType::F32);
    assert!(nemochonk_moe_up_grouped_check(
        &lat.tensor,
        &up_ptrs.tensor,
        &sorted.tensor,
        &tiles.tensor,
        &short_act.tensor,
        16.0,
        tokens,
        grouped_rows,
    )
    .is_err());
    let bf16_act = MetadataTensor::new(routes * rows, DType::BF16);
    assert!(nemochonk_moe_up_grouped_check(
        &lat.tensor,
        &up_ptrs.tensor,
        &sorted.tensor,
        &tiles.tensor,
        &bf16_act.tensor,
        16.0,
        tokens,
        grouped_rows,
    )
    .is_err());
    let act_on_lat = lat.alias(act.tensor.shape[0], DType::F32);
    assert!(nemochonk_moe_up_grouped_check(
        &lat.tensor,
        &up_ptrs.tensor,
        &sorted.tensor,
        &tiles.tensor,
        &act_on_lat,
        16.0,
        tokens,
        grouped_rows,
    )
    .is_err());

    let down_act = MetadataTensor::new(routes * k, DType::F32);
    let down_ptrs = MetadataTensor::new(2 * experts, DType::F32);
    let dn = MetadataTensor::new(routes * rows, DType::F32);
    assert!(nemochonk_moe_down_grouped_check(
        &down_act.tensor,
        &down_ptrs.tensor,
        &sorted.tensor,
        &tiles.tensor,
        &dn.tensor,
        tokens,
        grouped_rows,
    )
    .is_ok());
    assert!(nemochonk_moe_down_grouped_check(
        &down_act.tensor,
        &down_ptrs.tensor,
        &sorted.tensor,
        &tiles.tensor,
        &dn.tensor,
        0,
        grouped_rows,
    )
    .is_err());
    let short_dn = MetadataTensor::new(routes * rows - 1, DType::F32);
    assert!(nemochonk_moe_down_grouped_check(
        &down_act.tensor,
        &down_ptrs.tensor,
        &sorted.tensor,
        &tiles.tensor,
        &short_dn.tensor,
        tokens,
        grouped_rows,
    )
    .is_err());
    let bf16_down_act = MetadataTensor::new(routes * k, DType::BF16);
    assert!(nemochonk_moe_down_grouped_check(
        &bf16_down_act.tensor,
        &down_ptrs.tensor,
        &sorted.tensor,
        &tiles.tensor,
        &dn.tensor,
        tokens,
        grouped_rows,
    )
    .is_err());
    let dn_on_act = down_act.alias(dn.tensor.shape[0], DType::F32);
    assert!(nemochonk_moe_down_grouped_check(
        &down_act.tensor,
        &down_ptrs.tensor,
        &sorted.tensor,
        &tiles.tensor,
        &dn_on_act,
        tokens,
        grouped_rows,
    )
    .is_err());

    let inverse = MetadataTensor::new(routes, DType::F32);
    let out = MetadataTensor::new(routes * rows, DType::F32);
    assert!(nemochonk_moe_zero_unrouted_check(&inverse.tensor, &out.tensor, routes, rows,).is_ok());
    assert!(nemochonk_moe_zero_unrouted_check(&inverse.tensor, &out.tensor, 0, rows).is_err());
    assert!(nemochonk_moe_zero_unrouted_check(&inverse.tensor, &out.tensor, routes, 0).is_err());
    let short_inverse = MetadataTensor::new(routes - 1, DType::F32);
    assert!(
        nemochonk_moe_zero_unrouted_check(&short_inverse.tensor, &out.tensor, routes, rows,)
            .is_err()
    );
    let short_out = MetadataTensor::new(routes * rows - 1, DType::F32);
    assert!(
        nemochonk_moe_zero_unrouted_check(&inverse.tensor, &short_out.tensor, routes, rows,)
            .is_err()
    );
    let bf16_inverse = MetadataTensor::new(routes, DType::BF16);
    assert!(
        nemochonk_moe_zero_unrouted_check(&bf16_inverse.tensor, &out.tensor, routes, rows,)
            .is_err()
    );
    let out_on_inverse = inverse.alias(routes * rows, DType::F32);
    assert!(
        nemochonk_moe_zero_unrouted_check(&inverse.tensor, &out_on_inverse, routes, rows,).is_err()
    );
}

#[test]
fn index_layer_norm_shape_checks() {
    let n = 2;
    let dim = 7;
    let eps = 1.0e-5;
    let x = MetadataTensor::new(n * dim, DType::F32);
    let weight = MetadataTensor::new(dim, DType::F32);
    let bias = MetadataTensor::new(dim, DType::F32);
    let out = MetadataTensor::new(n * dim, DType::F32);
    assert!(nemochonk_layer_norm_check(
        &x.tensor,
        &weight.tensor,
        &bias.tensor,
        &out.tensor,
        n,
        dim,
        eps,
    )
    .is_ok());

    let zero = MetadataTensor::new(0, DType::F32);
    assert!(nemochonk_layer_norm_check(
        &zero.tensor,
        &weight.tensor,
        &bias.tensor,
        &out.tensor,
        n,
        dim,
        eps,
    )
    .is_err());
    assert!(nemochonk_layer_norm_check(
        &x.tensor,
        &weight.tensor,
        &bias.tensor,
        &out.tensor,
        0,
        dim,
        eps,
    )
    .is_err());
    assert!(nemochonk_layer_norm_check(
        &x.tensor,
        &weight.tensor,
        &bias.tensor,
        &out.tensor,
        n,
        0,
        eps,
    )
    .is_err());
    assert!(nemochonk_layer_norm_check(
        &x.tensor,
        &weight.tensor,
        &bias.tensor,
        &out.tensor,
        n,
        dim,
        0.0,
    )
    .is_err());
    assert!(nemochonk_layer_norm_check(
        &x.tensor,
        &weight.tensor,
        &bias.tensor,
        &out.tensor,
        n,
        dim,
        f32::NAN,
    )
    .is_err());

    let short_x = MetadataTensor::new(n * dim - 1, DType::F32);
    let short_out = MetadataTensor::new(n * dim - 1, DType::F32);
    let bf16_x = MetadataTensor::new(n * dim, DType::BF16);
    let bf16_weight = MetadataTensor::new(dim, DType::BF16);
    let bf16_bias = MetadataTensor::new(dim, DType::BF16);
    let bf16_out = MetadataTensor::new(n * dim, DType::BF16);
    for (bad_x, bad_weight, bad_bias, bad_out) in [
        (&short_x.tensor, &weight.tensor, &bias.tensor, &out.tensor),
        (&x.tensor, &weight.tensor, &bias.tensor, &short_out.tensor),
        (&bf16_x.tensor, &weight.tensor, &bias.tensor, &out.tensor),
        (&x.tensor, &bf16_weight.tensor, &bias.tensor, &out.tensor),
        (&x.tensor, &weight.tensor, &bf16_bias.tensor, &out.tensor),
        (&x.tensor, &weight.tensor, &bias.tensor, &bf16_out.tensor),
    ] {
        assert!(
            nemochonk_layer_norm_check(bad_x, bad_weight, bad_bias, bad_out, n, dim, eps,).is_err()
        );
    }
    let out_on_x = x.alias(n * dim, DType::F32);
    assert!(nemochonk_layer_norm_check(
        &x.tensor,
        &weight.tensor,
        &bias.tensor,
        &out_on_x,
        n,
        dim,
        eps,
    )
    .is_err());
}

#[test]
fn index_score_shape_checks() {
    let n = 2;
    let base = 4;
    let ih = 4;
    let id = 8;
    let stride = 8;
    let end = base + n;
    let capacity = 8;
    let iq = MetadataTensor::new(n * ih * id, DType::F32);
    let iw = MetadataTensor::new(n * ih, DType::F32);
    let keys = MetadataTensor::new(capacity * id, DType::F32);
    let score = MetadataTensor::new(n * stride, DType::F32);
    assert!(nemochonk_index_score_check(
        &iq.tensor,
        &iw.tensor,
        &keys.tensor,
        &score.tensor,
        n,
        base,
        ih,
        id,
        0.75,
        stride,
    )
    .is_ok());

    assert!(nemochonk_index_score_check(
        &iq.tensor,
        &iw.tensor,
        &keys.tensor,
        &score.tensor,
        0,
        base,
        ih,
        id,
        0.75,
        stride,
    )
    .is_err());
    assert!(nemochonk_index_score_check(
        &iq.tensor,
        &iw.tensor,
        &keys.tensor,
        &score.tensor,
        n,
        base,
        0,
        id,
        0.75,
        stride,
    )
    .is_err());
    assert!(nemochonk_index_score_check(
        &iq.tensor,
        &iw.tensor,
        &keys.tensor,
        &score.tensor,
        n,
        base,
        ih,
        0,
        0.75,
        stride,
    )
    .is_err());
    assert!(nemochonk_index_score_check(
        &iq.tensor,
        &iw.tensor,
        &keys.tensor,
        &score.tensor,
        n,
        base,
        ih,
        id,
        0.75,
        0,
    )
    .is_err());
    for (bad_ih, bad_id) in [(8, id), (ih, 6), (ih, 260)] {
        assert!(nemochonk_index_score_check(
            &iq.tensor,
            &iw.tensor,
            &keys.tensor,
            &score.tensor,
            n,
            base,
            bad_ih,
            bad_id,
            0.75,
            stride,
        )
        .is_err());
    }
    assert!(nemochonk_index_score_check(
        &iq.tensor,
        &iw.tensor,
        &keys.tensor,
        &score.tensor,
        n,
        base,
        ih,
        id,
        f32::NAN,
        stride,
    )
    .is_err());
    assert!(nemochonk_index_score_check(
        &iq.tensor,
        &iw.tensor,
        &keys.tensor,
        &score.tensor,
        n,
        base,
        ih,
        id,
        0.75,
        end - 1,
    )
    .is_err());

    let short_iq = MetadataTensor::new(n * ih * id - 1, DType::F32);
    let short_iw = MetadataTensor::new(n * ih - 1, DType::F32);
    let short_keys = MetadataTensor::new((end - 1) * id, DType::F32);
    let short_score = MetadataTensor::new(n * stride - 1, DType::F32);
    let bf16_iq = MetadataTensor::new(n * ih * id, DType::BF16);
    let bf16_iw = MetadataTensor::new(n * ih, DType::BF16);
    let bf16_keys = MetadataTensor::new(capacity * id, DType::BF16);
    let bf16_score = MetadataTensor::new(n * stride, DType::BF16);
    for (bad_iq, bad_iw, bad_keys, bad_score) in [
        (&short_iq.tensor, &iw.tensor, &keys.tensor, &score.tensor),
        (&iq.tensor, &short_iw.tensor, &keys.tensor, &score.tensor),
        (&iq.tensor, &iw.tensor, &short_keys.tensor, &score.tensor),
        (&iq.tensor, &iw.tensor, &keys.tensor, &short_score.tensor),
        (&bf16_iq.tensor, &iw.tensor, &keys.tensor, &score.tensor),
        (&iq.tensor, &bf16_iw.tensor, &keys.tensor, &score.tensor),
        (&iq.tensor, &iw.tensor, &bf16_keys.tensor, &score.tensor),
        (&iq.tensor, &iw.tensor, &keys.tensor, &bf16_score.tensor),
    ] {
        assert!(nemochonk_index_score_check(
            bad_iq, bad_iw, bad_keys, bad_score, n, base, ih, id, 0.75, stride,
        )
        .is_err());
    }
    let score_on_iq = iq.alias(n * stride, DType::F32);
    assert!(nemochonk_index_score_check(
        &iq.tensor,
        &iw.tensor,
        &keys.tensor,
        &score_on_iq,
        n,
        base,
        ih,
        id,
        0.75,
        stride,
    )
    .is_err());
    assert!(nemochonk_index_score_check(
        &iq.tensor,
        &iw.tensor,
        &keys.tensor,
        &score.tensor,
        1,
        i32::MAX as usize,
        ih,
        id,
        0.75,
        stride,
    )
    .is_err());
}

#[test]
fn index_select_shape_checks() {
    let n = 2;
    let base = 4;
    let stride = 8;
    let topk = 4;
    let end = base + n;
    let score = MetadataTensor::new(n * stride, DType::F32);
    let ids = MetadataTensor::new(n * topk, DType::Raw);
    assert!(
        nemochonk_index_select_check(&score.tensor, &ids.tensor, n, base, stride, topk,).is_ok()
    );

    assert!(
        nemochonk_index_select_check(&score.tensor, &ids.tensor, 0, base, stride, topk,).is_err()
    );
    assert!(nemochonk_index_select_check(&score.tensor, &ids.tensor, n, base, 0, topk,).is_err());
    assert!(nemochonk_index_select_check(&score.tensor, &ids.tensor, n, base, stride, 0,).is_err());
    assert!(nemochonk_index_select_check(&score.tensor, &ids.tensor, n, 3, stride, topk,).is_err());
    assert!(
        nemochonk_index_select_check(&score.tensor, &ids.tensor, n, base, end - 1, topk,).is_err()
    );
    assert!(nemochonk_index_select_check(
        &score.tensor,
        &ids.tensor,
        n,
        i32::MAX as usize,
        stride,
        topk,
    )
    .is_err());

    let short_score = MetadataTensor::new(n * stride - 1, DType::F32);
    let short_ids = MetadataTensor::new(n * topk - 1, DType::Raw);
    let bf16_score = MetadataTensor::new(n * stride, DType::BF16);
    let bf16_ids = MetadataTensor::new(n * topk, DType::BF16);
    for (bad_score, bad_ids) in [
        (&short_score.tensor, &ids.tensor),
        (&score.tensor, &short_ids.tensor),
        (&bf16_score.tensor, &ids.tensor),
        (&score.tensor, &bf16_ids.tensor),
    ] {
        assert!(nemochonk_index_select_check(bad_score, bad_ids, n, base, stride, topk,).is_err());
    }
    let ids_on_score = score.alias(n * topk, DType::Raw);
    assert!(
        nemochonk_index_select_check(&score.tensor, &ids_on_score, n, base, stride, topk,).is_err()
    );
}

#[test]
fn index_gather_shape_checks() {
    let count = 5;
    let width = 3;
    let src_rows = 4;
    let src = MetadataTensor::new(src_rows * width, DType::F32);
    let ids = MetadataTensor::new(count, DType::Raw);
    let out = MetadataTensor::new(count * width, DType::F32);
    assert!(nemochonk_gather_rows_check(
        &src.tensor,
        &ids.tensor,
        &out.tensor,
        count,
        width,
        src_rows,
    )
    .is_ok());
    let src_with_capacity = MetadataTensor::new((src_rows + 1) * width, DType::F32);
    assert!(nemochonk_gather_rows_check(
        &src_with_capacity.tensor,
        &ids.tensor,
        &out.tensor,
        count,
        width,
        src_rows,
    )
    .is_ok());

    assert!(
        nemochonk_gather_rows_check(&src.tensor, &ids.tensor, &out.tensor, 0, width, src_rows,)
            .is_err()
    );
    assert!(
        nemochonk_gather_rows_check(&src.tensor, &ids.tensor, &out.tensor, count, 0, src_rows,)
            .is_err()
    );
    assert!(
        nemochonk_gather_rows_check(&src.tensor, &ids.tensor, &out.tensor, count, width, 0,)
            .is_err()
    );

    let short_src = MetadataTensor::new(src_rows * width - 1, DType::F32);
    let short_ids = MetadataTensor::new(count - 1, DType::Raw);
    let short_out = MetadataTensor::new(count * width - 1, DType::F32);
    let bf16_src = MetadataTensor::new(src_rows * width, DType::BF16);
    let bf16_ids = MetadataTensor::new(count, DType::BF16);
    let bf16_out = MetadataTensor::new(count * width, DType::BF16);
    for (bad_src, bad_ids, bad_out) in [
        (&short_src.tensor, &ids.tensor, &out.tensor),
        (&src.tensor, &short_ids.tensor, &out.tensor),
        (&src.tensor, &ids.tensor, &short_out.tensor),
        (&bf16_src.tensor, &ids.tensor, &out.tensor),
        (&src.tensor, &bf16_ids.tensor, &out.tensor),
        (&src.tensor, &ids.tensor, &bf16_out.tensor),
    ] {
        assert!(
            nemochonk_gather_rows_check(bad_src, bad_ids, bad_out, count, width, src_rows,)
                .is_err()
        );
    }
    let out_on_src = src.alias(count * width, DType::F32);
    assert!(nemochonk_gather_rows_check(
        &src.tensor,
        &ids.tensor,
        &out_on_src,
        count,
        width,
        src_rows,
    )
    .is_err());
    let out_on_ids = ids.alias(count * width, DType::F32);
    assert!(nemochonk_gather_rows_check(
        &src.tensor,
        &ids.tensor,
        &out_on_ids,
        count,
        width,
        src_rows,
    )
    .is_err());
    assert!(nemochonk_gather_rows_check(
        &src.tensor,
        &ids.tensor,
        &out.tensor,
        i32::MAX as usize,
        width,
        src_rows,
    )
    .is_err());
}

#[test]
fn index_source_entries() {
    let layer = kernels::NEMOCHONK_LAYER_NORM_SRC;
    assert_eq!(layer.matches("extern \"C\" __global__ void").count(), 1);
    assert!(layer.contains("void nemochonk_layer_norm("));
    assert!(layer.contains("red[0] / (float)dim + eps"));

    let score = kernels::NEMOCHONK_INDEX_SCORE_SRC;
    assert_eq!(score.matches("extern \"C\" __global__ void").count(), 1);
    assert!(score.contains("void nemochonk_index_score("));
    assert!(score.contains("fmaxf(dot, 0.0f) * weight"));
    assert!(score.contains("score_row[j] = -INFINITY"));

    let select = kernels::NEMOCHONK_INDEX_SELECT_SRC;
    assert_eq!(select.matches("__global__").count(), 1);
    assert_eq!(select.matches("void nemochonk_index_select(").count(), 1);
    assert!(select.contains("pass < 3"));
    assert!(select.contains("output[slot] = (int)j"));

    let gather = kernels::NEMOCHONK_GATHER_ROWS_SRC;
    assert_eq!(gather.matches("extern \"C\" __global__ void").count(), 1);
    assert!(gather.contains("void nemochonk_gather_rows("));
    assert!(gather.contains("unsigned int value = 0u"));
}
