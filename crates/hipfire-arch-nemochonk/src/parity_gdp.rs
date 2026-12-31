// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 tibcsi0407
// hipfire — see LICENSE and NOTICE in the project root.

#[cfg(test)]
mod tests {
    use rdna_compute::Gpu;

    use crate::config::NemochonkConfig;
    use crate::oracle::{conv_silu, gdp_step, GdpRings, GdpWeights};

    fn next_f32(state: &mut u64) -> f32 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        let unit = (*state >> 40) as f32 / (1u64 << 24) as f32;
        2.0 * unit - 1.0
    }

    fn fill(len: usize, state: &mut u64) -> Vec<f32> {
        (0..len).map(|_| next_f32(state)).collect()
    }

    fn max_abs_error(actual: &[f32], reference: &[f32]) -> f32 {
        assert_eq!(actual.len(), reference.len());
        let mut max_error = 0.0f32;
        for (&actual, &reference) in actual.iter().zip(reference) {
            assert!(actual.is_finite() && reference.is_finite());
            max_error = max_error.max((actual - reference).abs());
        }
        max_error
    }

    fn relative_max_error(actual: &[f32], reference: &[f32]) -> f32 {
        assert_eq!(actual.len(), reference.len());
        let mut max_error = 0.0f32;
        let mut max_reference = 0.0f32;
        for (&actual, &reference) in actual.iter().zip(reference) {
            assert!(actual.is_finite() && reference.is_finite());
            max_error = max_error.max((actual - reference).abs());
            max_reference = max_reference.max(reference.abs());
        }
        if max_reference == 0.0 {
            max_error
        } else {
            max_error / max_reference
        }
    }

    fn conv_reference(
        raw: &[f32],
        weight: &[f32],
        initial_ring: &[f32],
        channels: usize,
        tokens: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let mut rings = GdpRings {
            q: initial_ring.to_vec(),
            k: Vec::new(),
            v: Vec::new(),
        };
        let mut output = vec![0.0f32; tokens * channels];
        for token in 0..tokens {
            let token_raw = raw[token * channels..(token + 1) * channels].to_vec();
            let token_output = conv_silu(&token_raw, weight, &mut rings.q, channels, 4);
            output[token * channels..(token + 1) * channels].copy_from_slice(&token_output);
        }
        (output, rings.q)
    }

    fn norm_reference(x: &[f32], o_norm: &[f32], tokens: usize, eps: f32) -> Vec<f32> {
        let mut output = vec![0.0f32; tokens * 24 * 64];
        for token in 0..tokens {
            for head in 0..24 {
                let base = (token * 24 + head) * 64;
                let mut ss = 0.0f32;
                for r in 0..64 {
                    ss += x[base + r] * x[base + r];
                }
                let inv = 1.0 / (ss / 64.0 + eps).sqrt();
                for r in 0..64 {
                    output[base + r] = x[base + r] * inv * o_norm[head * 64 + r];
                }
            }
        }
        output
    }

    #[allow(clippy::too_many_arguments)]
    fn scan_reference(
        state: &mut [f32],
        q_norm: &[f32],
        k_norm: &[f32],
        v_post: &[f32],
        decay: &[f32],
        beta: &[f32],
        ov: &mut [f32],
        tokens: usize,
    ) {
        for token in 0..tokens {
            for head in 0..24 {
                let alpha = decay[token * 24 + head].exp();
                let state_base = head * 64 * 128;
                for r in 0..64 {
                    for c in 0..128 {
                        state[state_base + r * 128 + c] *= alpha;
                    }
                }
                for j in 0..3 {
                    let kbase = (token * 72 + head * 3 + j) * 128;
                    let vbase = (token * 72 + head * 3 + j) * 64;
                    let beta_value = beta[token * 72 + head * 3 + j];
                    for r in 0..64 {
                        let mut kv = 0.0f32;
                        for c in 0..128 {
                            kv += state[state_base + r * 128 + c] * k_norm[kbase + c];
                        }
                        let d = (v_post[vbase + r] - kv) * beta_value;
                        for c in 0..128 {
                            state[state_base + r * 128 + c] += k_norm[kbase + c] * d;
                        }
                    }
                }
                for r in 0..64 {
                    let mut output = 0.0f32;
                    let qbase = (token * 24 + head) * 128;
                    for c in 0..128 {
                        output += state[state_base + r * 128 + c] * q_norm[qbase + c];
                    }
                    ov[(token * 24 + head) * 64 + r] = output;
                }
            }
        }
    }

    fn decay_beta_reference(
        decay_raw: &[f32],
        dt_bias: &[f32],
        a_log: &[f32],
        beta_raw: &[f32],
        tokens: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let mut decay = vec![0.0f32; tokens * 24];
        let mut beta = vec![0.0f32; tokens * 72];
        for token in 0..tokens {
            for i in 0..24 {
                let index = token * 24 + i;
                let biased = decay_raw[index] + dt_bias[i];
                let sp = if biased > 20.0 {
                    biased
                } else if biased < -20.0 {
                    biased.exp()
                } else {
                    (1.0 + biased.exp()).ln()
                };
                decay[index] = sp * (-a_log[i].exp());
            }
            for j in 0..72 {
                let index = token * 72 + j;
                beta[index] = 1.0 / (1.0 + (-beta_raw[index]).exp());
            }
        }
        (decay, beta)
    }

    #[test]
    #[ignore = "requires a gfx1151 GPU"]
    fn conv_seq_matches_oracle_gpu() {
        for tokens in [1, 5] {
            let channels = 4;
            let mut seed = 0x4e454d32u64 + tokens as u64;
            let raw = fill(tokens * channels, &mut seed);
            let weight = fill(4 * channels, &mut seed);
            let initial_ring = fill(3 * channels, &mut seed);
            let (expected, expected_ring) =
                conv_reference(&raw, &weight, &initial_ring, channels, tokens);

            let mut gpu = Gpu::init_with_device(0).expect("open GPU 0");
            let raw_gpu = gpu
                .upload_f32(&raw, &[tokens, channels])
                .expect("upload raw");
            let weight_gpu = gpu
                .upload_f32(&weight, &[channels, 4])
                .expect("upload weight");
            let ring_gpu = gpu
                .upload_f32(&initial_ring, &[channels, 3])
                .expect("upload ring");
            let post_gpu = gpu
                .upload_f32(&vec![0.0; tokens * channels], &[tokens, channels])
                .expect("allocate post");
            gpu.nemochonk_conv_seq(
                &raw_gpu,
                &weight_gpu,
                &ring_gpu,
                &post_gpu,
                channels,
                tokens,
            )
            .expect("convolution launch");
            let actual = gpu.download_f32(&post_gpu).expect("download post");
            let actual_ring = gpu.download_f32(&ring_gpu).expect("download ring");
            let error = relative_max_error(&actual, &expected);
            assert!(error <= 1.0e-5, "conv relative max_abs_err={error}");
            assert_eq!(actual_ring.len(), expected_ring.len());
            for (&actual, &expected) in actual_ring.iter().zip(&expected_ring) {
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "ring is not bit-equal"
                );
            }

            let mut faulty_reference = expected;
            faulty_reference[0] += 1.0;
            assert!(relative_max_error(&actual, &faulty_reference) > 1.0e-5);
        }
    }

    #[test]
    #[ignore = "requires a gfx1151 GPU"]
    fn gdp_norm_matches_oracle_gpu() {
        let tokens = 3;
        let eps = 1.0e-5f32;
        let mut seed = 0x474e4f524du64;
        let x = fill(tokens * 24 * 64, &mut seed);
        let o_norm: Vec<f32> = fill(24 * 64, &mut seed)
            .into_iter()
            .map(|value| 0.5 + 0.5 * (value + 1.0))
            .collect();
        let expected = norm_reference(&x, &o_norm, tokens, eps);

        let mut gpu = Gpu::init_with_device(0).expect("open GPU 0");
        let x_gpu = gpu.upload_f32(&x, &[tokens, 24, 64]).expect("upload x");
        let o_norm_gpu = gpu
            .upload_f32(&o_norm, &[24, 64])
            .expect("upload output norm");
        let out_gpu = gpu
            .upload_f32(&vec![0.0; tokens * 24 * 64], &[tokens, 24, 64])
            .expect("allocate output");
        gpu.nemochonk_gdp_norm(&x_gpu, &o_norm_gpu, &out_gpu, tokens, eps)
            .expect("norm launch");
        let actual = gpu.download_f32(&out_gpu).expect("download output");
        let error = max_abs_error(&actual, &expected);
        assert!(error <= 1.0e-5, "norm max_abs_err={error}");
        let mut faulty_reference = expected.clone();
        faulty_reference[0] += 1.0;
        assert!(max_abs_error(&actual, &faulty_reference) > 1.0e-5);

        let in_place_gpu = gpu
            .upload_f32(&x, &[tokens, 24, 64])
            .expect("upload in-place x");
        gpu.nemochonk_gdp_norm(&in_place_gpu, &o_norm_gpu, &in_place_gpu, tokens, eps)
            .expect("in-place norm launch");
        let in_place = gpu
            .download_f32(&in_place_gpu)
            .expect("download in-place output");
        let in_place_error = max_abs_error(&in_place, &expected);
        assert!(
            in_place_error <= 1.0e-5,
            "in-place norm max_abs_err={in_place_error}"
        );
    }

    /// Smallest config the parser accepts; the GDP sizes are overridden below.
    const SCAN_CONFIG: &str = r#"{
        "dim": 4, "n_layers": 4, "head_dim": 4, "hidden_dim": 8,
        "n_heads": 1, "n_kv_heads": 1, "rope_theta": 10000.0,
        "norm_eps": 1e-5, "vocab_size": 2, "tied_embeddings": false,
        "max_position_embeddings": 16, "hybrid_layer_pattern": "M-ME",
        "squared_relu_tanh_clamp_scale": 16.0,
        "gdp": {
            "n_qk_heads": 1, "n_v_heads": 1, "qk_head_dim": 4,
            "v_head_dim": 4, "conv_kernel_size": 1,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": null},
            "num_householder": 1
        },
        "moe": {
            "num_experts": 4, "num_experts_per_tok": 2, "routed_scale": 1.0,
            "expert_hidden_dim": 1, "num_shared_experts": 1,
            "expert_latent_dim": 1, "expert_latent_rms_norm": true,
            "shortcut_moe_pos1": true, "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": true, "router_bias_space": "score",
            "first_k_dense_replace": 0, "route_every_n": 1
        },
        "residual": {
            "residual_discount": null,
            "wide_residual": {
                "num_residuals": 3, "wide_embedding": false,
                "write_init_scale": 0.01,
                "retention": {"init": 0.999, "max_forget": 0.1}
            }
        }
    }"#;

    /// L2-normalizes every 128-wide group, as `gdp_step` does for Q and K.
    fn l2_rows(values: &mut [f32], eps: f32) {
        for row in values.chunks_mut(128) {
            let mut ss = 0.0f32;
            for &v in row.iter() {
                ss += v * v;
            }
            let inv = 1.0 / (ss + eps).sqrt();
            for v in row.iter_mut() {
                *v *= inv;
            }
        }
    }

    /// The scan kernel's inputs for `tokens` steps, plus the state the oracle's
    /// `gdp_step` leaves after the same steps. With `dim = 1` and `x = [1.0]`
    /// each projection returns its weight column, so the test knows the raw
    /// values and derives the kernel inputs from them the way `gdp_step` does.
    struct ScanCase {
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        v_post: Vec<f32>,
        decay: Vec<f32>,
        beta: Vec<f32>,
        oracle_state: Vec<f32>,
    }

    fn scan_case(initial_state: &[f32], tokens: usize, seed: &mut u64) -> ScanCase {
        let mut cfg = NemochonkConfig::from_json(SCAN_CONFIG).expect("scan config");
        cfg.dim = 1;
        cfg.gdp.n_qk_heads = 24;
        cfg.gdp.n_v_heads = 24;
        cfg.gdp.qk_head_dim = 128;
        cfg.gdp.v_head_dim = 64;
        cfg.gdp.num_householder = 3;
        cfg.gdp.conv_kernel_size = 4;
        let (q_ch, k_ch, v_ch) = (24 * 128, 72 * 128, 72 * 64);

        let mut weights = GdpWeights {
            wq: Vec::new(),
            wk: Vec::new(),
            wv: Vec::new(),
            wo_gate: fill(24 * 64, seed),
            w_decay: Vec::new(),
            w_beta: Vec::new(),
            q_conv: fill(4 * q_ch, seed),
            k_conv: fill(4 * k_ch, seed),
            v_conv: fill(4 * v_ch, seed),
            a_log: fill(24, seed).into_iter().map(|v| 0.5 * v - 2.0).collect(),
            dt_bias: fill(24, seed),
            o_norm: vec![1.0; 24 * 64],
            wo: vec![0.0; 24 * 64],
        };
        let rings = || GdpRings {
            q: vec![0.0; 3 * q_ch],
            k: vec![0.0; 3 * k_ch],
            v: vec![0.0; 3 * v_ch],
        };
        let mut own = rings();
        let mut oracle_rings = rings();
        let mut case = ScanCase {
            q_norm: Vec::new(),
            k_norm: Vec::new(),
            v_post: Vec::new(),
            decay: Vec::new(),
            beta: Vec::new(),
            oracle_state: initial_state.to_vec(),
        };
        for _ in 0..tokens {
            weights.wq = fill(q_ch, seed);
            weights.wk = fill(k_ch, seed);
            weights.wv = fill(v_ch, seed);
            weights.w_decay = fill(24, seed);
            weights.w_beta = fill(72, seed);

            let mut q = conv_silu(&weights.wq, &weights.q_conv, &mut own.q, q_ch, 4);
            l2_rows(&mut q, cfg.gdp_l2_eps);
            let q_scale = 1.0 / (128f32).sqrt();
            case.q_norm.extend(q.into_iter().map(|v| v * q_scale));
            let mut k = conv_silu(&weights.wk, &weights.k_conv, &mut own.k, k_ch, 4);
            l2_rows(&mut k, cfg.gdp_l2_eps);
            case.k_norm.extend(k);
            case.v_post
                .extend(conv_silu(&weights.wv, &weights.v_conv, &mut own.v, v_ch, 4));
            let (decay, _) = decay_beta_reference(
                &weights.w_decay,
                &weights.dt_bias,
                &weights.a_log,
                &weights.w_beta,
                1,
            );
            case.decay.extend(decay);
            case.beta
                .extend(weights.w_beta.iter().map(|&v| 1.0 / (1.0 + (-v).exp())));

            gdp_step(
                &weights,
                &[1.0],
                &mut case.oracle_state,
                &mut oracle_rings,
                &cfg,
            );
        }
        case
    }

    #[test]
    #[ignore = "requires a gfx1151 GPU"]
    fn gdp_scan_matches_oracle_gpu() {
        for tokens in [1, 3, 64] {
            let state_len = 24 * 64 * 128;
            let ov_len = tokens * 24 * 64;
            let mut seed = 0x5343414eu64 + tokens as u64;
            let initial_state: Vec<f32> = fill(state_len, &mut seed)
                .into_iter()
                .map(|value| 0.1 * value)
                .collect();
            let case = scan_case(&initial_state, tokens, &mut seed);
            // `gdp_step` does not return `ov`, so `ov` comes from the copied
            // loop. The loop's state must equal the oracle's bit for bit.
            let mut copy_state = initial_state.clone();
            let mut expected_ov = vec![0.0f32; ov_len];
            scan_reference(
                &mut copy_state,
                &case.q_norm,
                &case.k_norm,
                &case.v_post,
                &case.decay,
                &case.beta,
                &mut expected_ov,
                tokens,
            );
            let expected_state = case.oracle_state;
            assert!(
                copy_state
                    .iter()
                    .zip(&expected_state)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "copied scan loop differs from gdp_step"
            );

            let mut gpu = Gpu::init_with_device(0).expect("open GPU 0");
            let state_gpu = gpu
                .upload_f32(&initial_state, &[24, 64, 128])
                .expect("upload state");
            let q_gpu = gpu
                .upload_f32(&case.q_norm, &[tokens, 24, 128])
                .expect("upload q");
            let k_gpu = gpu
                .upload_f32(&case.k_norm, &[tokens, 72, 128])
                .expect("upload k");
            let v_gpu = gpu
                .upload_f32(&case.v_post, &[tokens, 72, 64])
                .expect("upload v");
            let decay_gpu = gpu
                .upload_f32(&case.decay, &[tokens, 24])
                .expect("upload decay");
            let beta_gpu = gpu
                .upload_f32(&case.beta, &[tokens, 72])
                .expect("upload beta");
            let ov_gpu = gpu
                .upload_f32(&vec![0.0; ov_len], &[tokens, 24, 64])
                .expect("allocate ov");
            gpu.nemochonk_gdp_scan(
                &state_gpu, &q_gpu, &k_gpu, &v_gpu, &decay_gpu, &beta_gpu, &ov_gpu, tokens,
            )
            .expect("scan launch");
            let actual_state = gpu.download_f32(&state_gpu).expect("download state");
            let actual_ov = gpu.download_f32(&ov_gpu).expect("download ov");
            let state_error = relative_max_error(&actual_state, &expected_state);
            let ov_error = relative_max_error(&actual_ov, &expected_ov);
            assert!(
                state_error <= 2.0e-5,
                "scan state relative error={state_error}"
            );
            assert!(ov_error <= 2.0e-5, "scan ov relative error={ov_error}");

            let mut faulty_state = expected_state.clone();
            faulty_state[0] += 1.0;
            assert!(relative_max_error(&actual_state, &faulty_state) > 2.0e-5);
            let mut faulty_ov = expected_ov;
            faulty_ov[0] += 1.0;
            assert!(relative_max_error(&actual_ov, &faulty_ov) > 2.0e-5);
        }
    }

    fn run_scan_chunks(
        gpu: &mut Gpu,
        case: &ScanCase,
        initial_state: &[f32],
        chunks: &[usize],
    ) -> (Vec<f32>, Vec<f32>) {
        let state_gpu = gpu
            .upload_f32(initial_state, &[24, 64, 128])
            .expect("upload state");
        let q_gpu = gpu
            .upload_f32(&case.q_norm, &[64, 24, 128])
            .expect("upload q");
        let k_gpu = gpu
            .upload_f32(&case.k_norm, &[64, 72, 128])
            .expect("upload k");
        let v_gpu = gpu
            .upload_f32(&case.v_post, &[64, 72, 64])
            .expect("upload v");
        let decay_gpu = gpu
            .upload_f32(&case.decay, &[64, 24])
            .expect("upload decay");
        let beta_gpu = gpu.upload_f32(&case.beta, &[64, 72]).expect("upload beta");
        let ov_gpu = gpu
            .upload_f32(&vec![0.0; 64 * 24 * 64], &[64, 24, 64])
            .expect("allocate ov");
        let mut offset = 0usize;
        for &count in chunks {
            gpu.nemochonk_gdp_scan(
                &state_gpu,
                &q_gpu.sub_offset(offset * 24 * 128, count * 24 * 128),
                &k_gpu.sub_offset(offset * 72 * 128, count * 72 * 128),
                &v_gpu.sub_offset(offset * 72 * 64, count * 72 * 64),
                &decay_gpu.sub_offset(offset * 24, count * 24),
                &beta_gpu.sub_offset(offset * 72, count * 72),
                &ov_gpu.sub_offset(offset * 24 * 64, count * 24 * 64),
                count,
            )
            .expect("scan launch");
            offset += count;
        }
        assert_eq!(offset, 64);
        let state = gpu.download_f32(&state_gpu).expect("download state");
        let ov = gpu.download_f32(&ov_gpu).expect("download ov");
        (state, ov)
    }

    #[test]
    #[ignore = "requires a gfx1151 GPU"]
    fn gdp_scan_split_matches_single_gpu() {
        let state_len = 24 * 64 * 128;
        let mut seed = 0x5343414eu64 + 64;
        let initial_state: Vec<f32> = fill(state_len, &mut seed)
            .into_iter()
            .map(|value| 0.1 * value)
            .collect();
        let case = scan_case(&initial_state, 64, &mut seed);
        let mut gpu = Gpu::init_with_device(0).expect("open GPU 0");
        let (whole_state, whole_ov) = run_scan_chunks(&mut gpu, &case, &initial_state, &[64]);
        let (split_state, split_ov) = run_scan_chunks(&mut gpu, &case, &initial_state, &[40, 24]);
        let (single_state, single_ov) =
            run_scan_chunks(&mut gpu, &case, &initial_state, &vec![1; 64]);
        assert!(
            whole_ov
                .iter()
                .zip(&split_ov)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "64 vs 40+24 ov bits differ"
        );
        assert!(
            whole_state
                .iter()
                .zip(&split_state)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "64 vs 40+24 state bits differ"
        );
        assert!(
            whole_ov
                .iter()
                .zip(&single_ov)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "64 vs 64x1 ov bits differ"
        );
        assert!(
            whole_state
                .iter()
                .zip(&single_state)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "64 vs 64x1 state bits differ"
        );
    }

    #[test]
    #[ignore = "requires a gfx1151 GPU"]
    fn gdp_decay_beta_matches_oracle_gpu() {
        let tokens = 5;
        let decay_len = tokens * 24;
        let beta_len = tokens * 72;
        let mut seed = 0x4445434bu64;
        let decay_raw: Vec<f32> = (0..decay_len)
            .map(|i| {
                let value = -40.0 + 80.0 * i as f32 / (decay_len - 1) as f32;
                if i == 0 {
                    -40.0
                } else if i == 1 {
                    -20.0
                } else if i == decay_len - 2 {
                    20.0
                } else if i == decay_len - 1 {
                    40.0
                } else {
                    value
                }
            })
            .collect();
        let dt_bias: Vec<f32> = fill(24, &mut seed)
            .into_iter()
            .map(|value| 0.5 * value)
            .collect();
        let a_log: Vec<f32> = fill(24, &mut seed)
            .into_iter()
            .map(|value| 0.1 * value)
            .collect();
        let beta_raw: Vec<f32> = (0..beta_len)
            .map(|i| -40.0 + 80.0 * i as f32 / (beta_len - 1) as f32)
            .collect();
        let (expected_decay, expected_beta) =
            decay_beta_reference(&decay_raw, &dt_bias, &a_log, &beta_raw, tokens);

        let mut gpu = Gpu::init_with_device(0).expect("open GPU 0");
        let decay_raw_gpu = gpu
            .upload_f32(&decay_raw, &[tokens, 24])
            .expect("upload decay raw");
        let dt_bias_gpu = gpu.upload_f32(&dt_bias, &[24]).expect("upload bias");
        let a_log_gpu = gpu.upload_f32(&a_log, &[24]).expect("upload a_log");
        let beta_raw_gpu = gpu
            .upload_f32(&beta_raw, &[tokens, 72])
            .expect("upload beta raw");
        let decay_gpu = gpu
            .upload_f32(&vec![0.0; decay_len], &[tokens, 24])
            .expect("allocate decay");
        let beta_gpu = gpu
            .upload_f32(&vec![0.0; beta_len], &[tokens, 72])
            .expect("allocate beta");
        gpu.nemochonk_gdp_decay_beta(
            &decay_raw_gpu,
            &dt_bias_gpu,
            &a_log_gpu,
            &beta_raw_gpu,
            &decay_gpu,
            &beta_gpu,
            tokens,
        )
        .expect("decay/beta launch");
        let actual_decay = gpu.download_f32(&decay_gpu).expect("download decay");
        let actual_beta = gpu.download_f32(&beta_gpu).expect("download beta");
        let decay_error = relative_max_error(&actual_decay, &expected_decay);
        let beta_error = max_abs_error(&actual_beta, &expected_beta);
        assert!(
            decay_error <= 1.0e-6,
            "decay relative max_abs_err={decay_error}"
        );
        assert!(beta_error <= 1.0e-6, "beta max_abs_err={beta_error}");

        let mut faulty_decay = expected_decay;
        faulty_decay[0] += 1.0;
        assert!(relative_max_error(&actual_decay, &faulty_decay) > 1.0e-6);
        let mut faulty_beta = expected_beta;
        faulty_beta[0] += 1.0;
        assert!(max_abs_error(&actual_beta, &faulty_beta) > 1.0e-6);
    }
}
