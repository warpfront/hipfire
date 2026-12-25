// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 tibcsi0407
// hipfire — see LICENSE and NOTICE in the project root.

#[cfg(test)]
mod tests {
    use rdna_compute::{DType, Gpu, GpuTensor};

    use crate::oracle::dot;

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

    const HFP4_LUT: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];

    fn packed_matrix(rows: usize, k: usize, seed: &mut u64) -> Vec<u8> {
        let stride = 16 + (k / 32) * 17;
        let mut bytes = vec![0u8; rows * stride];
        let exponents = [0, 1, 120, 127, 254];
        for row in 0..rows {
            let base = row * stride;
            let scale_bits = if (row + (next_f32(seed) > 0.0) as usize).is_multiple_of(2) {
                0x3c00u16
            } else {
                0x3800u16
            };
            bytes[base] = scale_bits as u8;
            bytes[base + 1] = (scale_bits >> 8) as u8;
            for block in 0..k / 32 {
                let payload = base + 16 + block * 17;
                let exponent_index = (((next_f32(seed) + 1.0) * 2.5) as usize).min(4);
                let mut exponent = exponents[exponent_index];
                if row == 0 && block == 0 {
                    exponent = 254;
                }
                bytes[payload] = exponent as u8;
                for i in 0..16 {
                    bytes[payload + 1 + i] = if exponent == 254 {
                        0
                    } else {
                        let low = (((next_f32(seed) + 1.0) * 8.0) as u8).min(15);
                        let high = (((next_f32(seed) + 1.0) * 8.0) as u8).min(15);
                        low | (high << 4)
                    };
                }
            }
        }
        bytes
    }

    fn reference_fp16(bits: u16) -> f32 {
        let sign = if bits & 0x8000 != 0 { -1.0f64 } else { 1.0f64 };
        let exponent = ((bits >> 10) & 0x1f) as i32;
        let fraction = (bits & 0x3ff) as f64;
        if exponent == 0 {
            return (sign * fraction * 2.0f64.powi(-24)) as f32;
        }
        if exponent == 31 {
            return if fraction == 0.0 {
                (sign * f64::INFINITY) as f32
            } else {
                f32::NAN
            };
        }
        (sign * (1.0 + fraction / 1024.0) * 2.0f64.powi(exponent - 15)) as f32
    }

    fn decode_matrix(packed: &[u8], rows: usize, k: usize) -> Vec<Vec<f32>> {
        let stride = 16 + (k / 32) * 17;
        let mut result = Vec::with_capacity(rows);
        for row in 0..rows {
            let encoded = &packed[row * stride..(row + 1) * stride];
            let scale_bits = encoded[0] as u16 | ((encoded[1] as u16) << 8);
            let scale = reference_fp16(scale_bits);
            let mut values = Vec::with_capacity(k);
            for c in 0..k {
                let block = c / 32;
                let within = c % 32;
                let payload = 16 + block * 17;
                let exponent = encoded[payload] as i32;
                let packed_byte = encoded[payload + 1 + within / 2];
                let code = if within % 2 == 0 {
                    packed_byte & 15
                } else {
                    packed_byte >> 4
                } as usize;
                let value = scale as f64 * 2.0f64.powi(exponent - 127) * HFP4_LUT[code] as f64;
                values.push(value as f32);
            }
            result.push(values);
        }
        result
    }

    fn upload_experts(gpu: &mut Gpu, packed: &[Vec<u8>]) -> (Vec<GpuTensor>, GpuTensor) {
        let mut storage = Vec::with_capacity(packed.len());
        for bytes in packed {
            storage.push(
                gpu.upload_raw(bytes, &[bytes.len()])
                    .expect("upload expert matrix"),
            );
        }
        let ptr_bytes: Vec<u8> = storage
            .iter()
            .flat_map(|tensor| (tensor.buf.as_ptr() as u64).to_ne_bytes())
            .collect();
        let table = gpu
            .alloc_tensor(&[2 * storage.len()], DType::F32)
            .expect("allocate expert pointer table");
        gpu.hip
            .memcpy_htod(&table.buf, &ptr_bytes)
            .expect("upload expert pointer table");
        (storage, table)
    }

    #[derive(Clone, Copy)]
    enum GroupPattern {
        Spread,
        SameTen,
        Seventeen,
        Outside,
    }

    struct GroupedRoutes {
        sorted: Vec<i32>,
        tiles: Vec<i32>,
        inverse: Vec<i32>,
        grouped_rows: usize,
    }

    fn make_group_ids(tokens: usize, experts: usize, pattern: GroupPattern) -> Vec<u32> {
        let routes = tokens * 10;
        let mut ids = vec![0u32; routes];
        for (route, id) in ids.iter_mut().enumerate() {
            let token = route / 10;
            let rank = route % 10;
            *id = match pattern {
                GroupPattern::SameTen => (rank % experts) as u32,
                GroupPattern::Seventeen => {
                    if route < 17 {
                        0
                    } else {
                        1
                    }
                }
                GroupPattern::Spread | GroupPattern::Outside => {
                    ((route * 37 + token * 11 + rank * 7) % experts) as u32
                }
            };
        }
        if matches!(pattern, GroupPattern::Outside) {
            ids[5] = experts as u32;
        }
        ids
    }

    fn grouped_routes(ids: &[u32], experts: usize) -> GroupedRoutes {
        let routes = ids.len();
        let grouped_rows = (routes + routes.min(experts) * 15).div_ceil(16) * 16;
        let mut counts = vec![0usize; experts];
        for &id in ids {
            let expert = id as usize;
            if expert < experts {
                counts[expert] += 1;
            }
        }
        let mut offsets = vec![0usize; experts + 1];
        for (expert, &count) in counts.iter().enumerate() {
            offsets[expert + 1] = offsets[expert] + count.div_ceil(16) * 16;
        }
        let mut sorted = vec![-1i32; grouped_rows];
        let mut tiles = vec![-1i32; grouped_rows / 16];
        let mut inverse = vec![-1i32; routes];
        let mut next = offsets.clone();
        for (route, &id) in ids.iter().enumerate() {
            let expert = id as usize;
            if expert >= experts {
                continue;
            }
            let position = next[expert];
            next[expert] += 1;
            sorted[position] = route as i32;
            inverse[route] = position as i32;
        }
        let used = offsets[experts];
        for (tile, tile_id) in tiles.iter_mut().enumerate() {
            let start = tile * 16;
            if start >= used {
                continue;
            }
            if let Some(expert) =
                (0..experts).find(|&expert| offsets[expert] <= start && start < offsets[expert + 1])
            {
                *tile_id = expert as i32;
            }
        }
        GroupedRoutes {
            sorted,
            tiles,
            inverse,
            grouped_rows,
        }
    }

    fn upload_i32(gpu: &mut Gpu, values: &[i32]) -> GpuTensor {
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_ne_bytes())
            .collect();
        gpu.upload_raw(&bytes, &[bytes.len()])
            .expect("upload grouped route array")
    }

    fn upload_u32(gpu: &mut Gpu, values: &[u32]) -> GpuTensor {
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_ne_bytes())
            .collect();
        gpu.upload_raw(&bytes, &[bytes.len()])
            .expect("upload route id array")
    }

    fn assert_bit_equal(actual: &[f32], expected: &[f32], what: &str) {
        assert_eq!(actual.len(), expected.len(), "{what}: output length");
        for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                actual.is_finite() && expected.is_finite(),
                "{what}: non-finite output at {index}"
            );
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "{what}: bit mismatch at {index}"
            );
        }
    }

    fn check_grouped_up_gpu(
        gpu: &mut Gpu,
        tokens: usize,
        latent: usize,
        rows: usize,
        experts: usize,
        pattern: GroupPattern,
    ) {
        let routes = tokens * 10;
        let mut seed = 0x4755504e4f4d45u64
            ^ (tokens as u64) << 32
            ^ (latent as u64) << 16
            ^ rows as u64
            ^ experts as u64;
        let packed: Vec<Vec<u8>> = (0..experts)
            .map(|_| packed_matrix(rows, latent, &mut seed))
            .collect();
        let (_storage, ptrs) = upload_experts(gpu, &packed);
        let lat = fill(tokens * latent, &mut seed);
        let ids = make_group_ids(tokens, experts, pattern);
        let group = grouped_routes(&ids, experts);
        let lat_gpu = gpu
            .upload_f32(&lat, &[tokens, latent])
            .expect("upload grouped up input");
        let ids_gpu = upload_u32(gpu, &ids);
        let sorted_gpu = upload_i32(gpu, &group.sorted);
        let tiles_gpu = upload_i32(gpu, &group.tiles);
        let inverse_gpu = upload_i32(gpu, &group.inverse);
        let old_gpu = gpu
            .upload_f32(&vec![f32::NAN; routes * rows], &[tokens, 10, rows])
            .expect("allocate single up output");
        let grouped_gpu = gpu
            .upload_f32(&vec![f32::NAN; routes * rows], &[tokens, 10, rows])
            .expect("allocate grouped up output");
        gpu.nemochonk_moe_up(&lat_gpu, &ptrs, &ids_gpu, &old_gpu, 16.0, tokens)
            .expect("single up launch");
        gpu.nemochonk_moe_up_grouped(
            &lat_gpu,
            &ptrs,
            &sorted_gpu,
            &tiles_gpu,
            &grouped_gpu,
            16.0,
            tokens,
            group.grouped_rows,
        )
        .expect("grouped up launch");
        gpu.nemochonk_moe_zero_unrouted(&inverse_gpu, &grouped_gpu, routes, rows)
            .expect("grouped up zero launch");
        let old = gpu
            .download_f32(&old_gpu)
            .expect("download single up output");
        let grouped = gpu
            .download_f32(&grouped_gpu)
            .expect("download grouped up output");
        assert_bit_equal(&grouped, &old, "grouped up");
    }

    fn check_grouped_down_gpu(
        gpu: &mut Gpu,
        tokens: usize,
        hidden: usize,
        rows: usize,
        experts: usize,
        pattern: GroupPattern,
    ) {
        let routes = tokens * 10;
        let mut seed = 0x4755504e444f574eu64
            ^ (tokens as u64) << 32
            ^ (hidden as u64) << 16
            ^ rows as u64
            ^ experts as u64;
        let packed: Vec<Vec<u8>> = (0..experts)
            .map(|_| packed_matrix(rows, hidden, &mut seed))
            .collect();
        let (_storage, ptrs) = upload_experts(gpu, &packed);
        let act = fill(routes * hidden, &mut seed);
        let ids = make_group_ids(tokens, experts, pattern);
        let group = grouped_routes(&ids, experts);
        let act_gpu = gpu
            .upload_f32(&act, &[tokens, 10, hidden])
            .expect("upload grouped down input");
        let ids_gpu = upload_u32(gpu, &ids);
        let sorted_gpu = upload_i32(gpu, &group.sorted);
        let tiles_gpu = upload_i32(gpu, &group.tiles);
        let inverse_gpu = upload_i32(gpu, &group.inverse);
        let old_gpu = gpu
            .upload_f32(&vec![f32::NAN; routes * rows], &[tokens, 10, rows])
            .expect("allocate single down output");
        let grouped_gpu = gpu
            .upload_f32(&vec![f32::NAN; routes * rows], &[tokens, 10, rows])
            .expect("allocate grouped down output");
        gpu.nemochonk_moe_down(&act_gpu, &ptrs, &ids_gpu, &old_gpu, tokens)
            .expect("single down launch");
        gpu.nemochonk_moe_down_grouped(
            &act_gpu,
            &ptrs,
            &sorted_gpu,
            &tiles_gpu,
            &grouped_gpu,
            tokens,
            group.grouped_rows,
        )
        .expect("grouped down launch");
        gpu.nemochonk_moe_zero_unrouted(&inverse_gpu, &grouped_gpu, routes, rows)
            .expect("grouped down zero launch");
        let old = gpu
            .download_f32(&old_gpu)
            .expect("download single down output");
        let grouped = gpu
            .download_f32(&grouped_gpu)
            .expect("download grouped down output");
        assert_bit_equal(&grouped, &old, "grouped down");
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_reference(
        w1: &[Vec<Vec<f32>>],
        w2: &[Vec<Vec<f32>>],
        lat: &[f32],
        ids: &[u32],
        tokens: usize,
        latent: usize,
        hidden: usize,
        clamp: f32,
    ) -> (Vec<f32>, Vec<f32>) {
        let mut up_dot = vec![0.0f32; tokens * 10 * hidden];
        for token in 0..tokens {
            let input = &lat[token * latent..(token + 1) * latent];
            for rank in 0..10 {
                let expert = ids[token * 10 + rank] as usize;
                if expert >= w1.len() {
                    continue;
                }
                for row in 0..hidden {
                    up_dot[(token * 10 + rank) * hidden + row] = dot(&w1[expert][row], input);
                }
            }
        }
        let expected_act = activation_reference(&up_dot, clamp);
        let mut expected_dn = vec![0.0f32; tokens * 10 * latent];
        for token in 0..tokens {
            for rank in 0..10 {
                let expert = ids[token * 10 + rank] as usize;
                if expert >= w2.len() {
                    continue;
                }
                let input =
                    &expected_act[(token * 10 + rank) * hidden..(token * 10 + rank + 1) * hidden];
                for row in 0..latent {
                    expected_dn[(token * 10 + rank) * latent + row] = dot(&w2[expert][row], input);
                }
            }
        }
        (expected_act, expected_dn)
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

    fn activation_reference(input: &[f32], clamp: f32) -> Vec<f32> {
        input
            .iter()
            .map(|&value| {
                let t = value.max(0.0);
                let y = clamp * (t / clamp).tanh();
                y * y
            })
            .collect()
    }

    fn router_reference(
        logits: &[f32],
        bias: &[f32],
        tokens: usize,
        experts: usize,
    ) -> (Vec<u32>, Vec<f32>) {
        let mut ids = vec![0u32; tokens * 10];
        let mut weights = vec![0.0f32; tokens * 10];
        for token in 0..tokens {
            let mut sig = vec![0.0f32; experts];
            let mut scores = vec![0.0f32; experts];
            for i in 0..experts {
                let value = logits[token * experts + i];
                sig[i] = 1.0 / (1.0 + (-value).exp());
                scores[i] = sig[i] + bias[i];
            }
            let mut order: Vec<usize> = (0..experts).collect();
            order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
            let mut sum = 0.0f32;
            for rank in 0..10 {
                let id = order[rank];
                ids[token * 10 + rank] = id as u32;
                let weight = sig[id];
                weights[token * 10 + rank] = weight;
                sum += weight;
            }
            for rank in 0..10 {
                weights[token * 10 + rank] /= sum;
            }
        }
        (ids, weights)
    }

    fn assert_router_weights(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (&actual, &expected) in actual.iter().zip(expected) {
            if expected.is_nan() {
                assert!(actual.is_nan(), "expected NaN router weight");
            } else {
                assert!(actual.is_finite(), "non-finite router weight");
                assert!(
                    (actual - expected).abs() <= 1.0e-6,
                    "router weight error: {actual} vs {expected}"
                );
            }
        }
    }

    fn check_router_gpu(
        gpu: &mut Gpu,
        logits: &[f32],
        bias: &[f32],
        tokens: usize,
        experts: usize,
    ) {
        let (expected_ids, expected_weights) = router_reference(logits, bias, tokens, experts);
        let logits_gpu = gpu
            .upload_f32(logits, &[tokens, experts])
            .expect("upload router logits");
        let bias_gpu = gpu.upload_f32(bias, &[experts]).expect("upload bias");
        let ids_bytes = vec![0u8; tokens * 10 * 4];
        let ids_gpu = gpu
            .upload_raw(&ids_bytes, &[ids_bytes.len()])
            .expect("allocate router ids");
        let weights_gpu = gpu
            .upload_f32(&vec![0.0; tokens * 10], &[tokens, 10])
            .expect("allocate router weights");
        gpu.nemochonk_router_top10(&logits_gpu, &bias_gpu, &ids_gpu, &weights_gpu, tokens)
            .expect("router launch");
        let actual_ids_bytes = gpu.download_raw_bytes(&ids_gpu).expect("download ids");
        let actual_ids: Vec<u32> = actual_ids_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&bytes| u32::from_ne_bytes(bytes))
            .collect();
        assert_eq!(actual_ids, expected_ids, "router ids differ");
        let mut faulty_ids = expected_ids.clone();
        faulty_ids.swap(0, 1);
        assert_ne!(actual_ids, faulty_ids);
        let actual_weights = gpu.download_f32(&weights_gpu).expect("download weights");
        assert_router_weights(&actual_weights, &expected_weights);
    }

    fn combine_reference(
        dn: &[f32],
        weights: &[f32],
        norm: &[f32],
        tokens: usize,
        width: usize,
        routed_scale: f32,
        eps: f32,
    ) -> Vec<f32> {
        let mut expected = vec![0.0f32; tokens * width];
        for token in 0..tokens {
            let mut comb = vec![0.0f32; width];
            for rank in 0..10 {
                for k in 0..width {
                    comb[k] += weights[token * 10 + rank] * dn[(token * 10 + rank) * width + k];
                }
            }
            for value in &mut comb {
                *value *= routed_scale;
            }
            let mut ss = 0.0f32;
            for &value in &comb {
                ss += value * value;
            }
            let inv = 1.0 / (ss / width as f32 + eps).sqrt();
            for k in 0..width {
                expected[token * width + k] = (comb[k] * inv) * norm[k];
            }
        }
        expected
    }

    fn check_combine_gpu(
        gpu: &mut Gpu,
        dn: &[f32],
        weights: &[f32],
        norm: &[f32],
        tokens: usize,
        width: usize,
    ) {
        let routed_scale = 3.16f32;
        let eps = 1.0e-5f32;
        let expected = combine_reference(dn, weights, norm, tokens, width, routed_scale, eps);
        let dn_gpu = gpu
            .upload_f32(dn, &[tokens, 10, width])
            .expect("upload down outputs");
        let weights_gpu = gpu
            .upload_f32(weights, &[tokens, 10])
            .expect("upload route weights");
        let norm_gpu = gpu.upload_f32(norm, &[width]).expect("upload norm");
        let out_gpu = gpu
            .upload_f32(&vec![0.0; tokens * width], &[tokens, width])
            .expect("allocate combine output");
        gpu.nemochonk_comb_norm(
            &dn_gpu,
            &weights_gpu,
            &norm_gpu,
            &out_gpu,
            routed_scale,
            eps,
            tokens,
        )
        .expect("combine launch");
        let actual = gpu.download_f32(&out_gpu).expect("download combine output");
        let error = relative_max_error(&actual, &expected);
        assert!(error <= 1.0e-5, "combine relative max error={error}");
        let mut faulty_reference = expected;
        faulty_reference[0] += 1.0;
        assert!(relative_max_error(&actual, &faulty_reference) > 1.0e-5);
    }

    #[test]
    #[ignore = "requires a gfx1151 GPU"]
    fn relu_clamp_sq_matches_oracle_gpu() {
        let n = 257;
        let clamp = 16.0f32;
        let mut seed = 0x4155435du64;
        let input: Vec<f32> = fill(n, &mut seed)
            .into_iter()
            .map(|value| 40.0 * value)
            .collect();
        let expected = activation_reference(&input, clamp);
        let mut gpu = Gpu::init_with_device(0).expect("open GPU 0");
        let x_gpu = gpu.upload_f32(&input, &[n]).expect("upload activation");
        gpu.relu_clamp_sq(&x_gpu, clamp).expect("activation launch");
        let actual = gpu.download_f32(&x_gpu).expect("download activation");
        let error = relative_max_error(&actual, &expected);
        assert!(error <= 1.0e-5, "activation relative max error={error}");
        let mut faulty_reference = expected;
        faulty_reference[0] = 2.0 * faulty_reference[0] + 1.0;
        assert!(relative_max_error(&actual, &faulty_reference) > 1.0e-5);
    }

    #[test]
    #[ignore = "requires a gfx1151 GPU"]
    fn router_top10_matches_oracle_gpu() {
        let mut gpu = Gpu::init_with_device(0).expect("open GPU 0");
        for experts in [64usize, 512] {
            let tokens = 2;
            let mut seed = 0x524f5554u64 ^ experts as u64;
            let logits: Vec<f32> = fill(tokens * experts, &mut seed)
                .into_iter()
                .map(|value| 8.0 * value)
                .collect();
            let bias: Vec<f32> = fill(experts, &mut seed)
                .into_iter()
                .map(|value| 0.25 * value)
                .collect();
            check_router_gpu(&mut gpu, &logits, &bias, tokens, experts);
            // every score negative: orders the negative half of total_cmp
            let negative: Vec<f32> = bias.iter().map(|&value| value - 3.0).collect();
            check_router_gpu(&mut gpu, &logits, &negative, tokens, experts);
        }

        let experts = 64;
        let tied_logits = vec![0.0f32; experts];
        let mut tied_bias = vec![-1.0f32; experts];
        tied_bias[10] = 1.0;
        tied_bias[11] = 1.0;
        check_router_gpu(&mut gpu, &tied_logits, &tied_bias, 1, experts);
        // No NaN case: gfx1151 and the CPU give the NaN out of the sigmoid opposite
        // signs, so total_cmp ranks it first on one and last on the other. A NaN
        // logit is a broken model state anyway.
    }

    #[test]
    #[ignore = "requires a gfx1151 GPU"]
    fn comb_norm_matches_oracle_gpu() {
        let mut gpu = Gpu::init_with_device(0).expect("open GPU 0");
        for width in [768usize, 32] {
            for tokens in [1usize, 3] {
                let mut seed = 0x434f4d42u64 ^ width as u64 ^ tokens as u64;
                let dn = fill(tokens * 10 * width, &mut seed);
                let mut weights = vec![0.0f32; tokens * 10];
                for token in 0..tokens {
                    let mut sum = 0.0f32;
                    for rank in 0..10 {
                        let weight = 0.05 + 0.1 * (next_f32(&mut seed) + 1.0);
                        weights[token * 10 + rank] = weight;
                        sum += weight;
                    }
                    for rank in 0..10 {
                        weights[token * 10 + rank] /= sum;
                    }
                }
                let norm: Vec<f32> = fill(width, &mut seed)
                    .into_iter()
                    .map(|value| 0.5 + 0.5 * (value + 1.0))
                    .collect();
                check_combine_gpu(&mut gpu, &dn, &weights, &norm, tokens, width);
            }
        }
    }

    #[test]
    #[ignore = "requires a gfx1151 GPU"]
    fn moe_up_down_matches_oracle_gpu() {
        let mut gpu = Gpu::init_with_device(0).expect("open GPU 0");
        // (tokens, latent, hidden): the original small shape, an odd
        // hidden count, and a full-width latent with the production hidden
        // size. Each case carries one route id outside the expert table.
        for (tokens, latent, hidden) in [(2usize, 96usize, 32usize), (1, 768, 33), (3, 288, 4096)] {
            let experts = 8;
            let clamp = 16.0f32;
            let mut seed = 0x4d4f454155505244u64
                ^ ((tokens as u64) << 40)
                ^ ((latent as u64) << 20)
                ^ (hidden as u64);
            // A down matrix has K = hidden and the format needs K % 32 == 0,
            // so the odd hidden count runs the up kernel only.
            let down = hidden.is_multiple_of(32);
            let mut packed_w1 = Vec::new();
            let mut packed_w2 = Vec::new();
            for _ in 0..experts {
                packed_w1.push(packed_matrix(hidden, latent, &mut seed));
                if down {
                    packed_w2.push(packed_matrix(latent, hidden, &mut seed));
                }
            }
            let w1: Vec<Vec<Vec<f32>>> = packed_w1
                .iter()
                .map(|packed| decode_matrix(packed, hidden, latent))
                .collect();
            let w2: Vec<Vec<Vec<f32>>> = packed_w2
                .iter()
                .map(|packed| decode_matrix(packed, latent, hidden))
                .collect();
            let lat = fill(tokens * latent, &mut seed);
            let mut ids = vec![0u32; tokens * 10];
            for token in 0..tokens {
                for rank in 0..10 {
                    ids[token * 10 + rank] = ((token + rank / 2) % experts) as u32;
                }
            }
            ids[5] = experts as u32;
            let (expected_act, expected_dn) =
                moe_reference(&w1, &w2, &lat, &ids, tokens, latent, hidden, clamp);

            let (_w1_storage, w1_ptrs) = upload_experts(&mut gpu, &packed_w1);
            let lat_gpu = gpu
                .upload_f32(&lat, &[tokens, latent])
                .expect("upload latent input");
            let ids_bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_ne_bytes()).collect();
            let ids_gpu = gpu
                .upload_raw(&ids_bytes, &[ids_bytes.len()])
                .expect("upload route ids");
            let act_gpu = gpu
                .upload_f32(&vec![f32::NAN; tokens * 10 * hidden], &[tokens, 10, hidden])
                .expect("allocate up output");
            gpu.nemochonk_moe_up(&lat_gpu, &w1_ptrs, &ids_gpu, &act_gpu, clamp, tokens)
                .expect("up launch");
            let actual_act = gpu.download_f32(&act_gpu).expect("download up output");
            let up_error = relative_max_error(&actual_act, &expected_act);
            assert!(
                up_error <= 2.0e-5,
                "up relative max error={up_error} for tokens={tokens} latent={latent} hidden={hidden}"
            );

            for token in 0..tokens {
                for rank in 0..10 {
                    if ids[token * 10 + rank] as usize >= experts {
                        for row in 0..hidden {
                            assert_eq!(actual_act[(token * 10 + rank) * hidden + row], 0.0);
                        }
                    }
                }
            }
            if !down {
                continue;
            }

            let (_w2_storage, w2_ptrs) = upload_experts(&mut gpu, &packed_w2);
            let down_act_gpu = gpu
                .upload_f32(&expected_act, &[tokens, 10, hidden])
                .expect("upload down input");
            // NaN fill: a slot the kernel does not write fails the check.
            let dn_gpu = gpu
                .upload_f32(&vec![f32::NAN; tokens * 10 * latent], &[tokens, 10, latent])
                .expect("allocate down output");
            gpu.nemochonk_moe_down(&down_act_gpu, &w2_ptrs, &ids_gpu, &dn_gpu, tokens)
                .expect("down launch");
            let actual_dn = gpu.download_f32(&dn_gpu).expect("download down output");
            let down_error = relative_max_error(&actual_dn, &expected_dn);
            assert!(
                down_error <= 2.0e-5,
                "down relative max error={down_error} for tokens={tokens} latent={latent} hidden={hidden}"
            );
            for token in 0..tokens {
                for rank in 0..10 {
                    if ids[token * 10 + rank] as usize >= experts {
                        for row in 0..latent {
                            assert_eq!(actual_dn[(token * 10 + rank) * latent + row], 0.0);
                        }
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "requires a gfx1151 GPU"]
    fn grouped_moe_matches_single_gpu() {
        let mut gpu = Gpu::init_with_device(0).expect("open GPU 0");
        for experts in [8usize, 512] {
            for tokens in [2usize, 16, 64] {
                for pattern in [GroupPattern::Spread, GroupPattern::Outside] {
                    check_grouped_up_gpu(&mut gpu, tokens, 96, 32, experts, pattern);
                    check_grouped_down_gpu(&mut gpu, tokens, 32, 96, experts, pattern);
                }
            }
        }
        for tokens in [2usize, 16, 64] {
            check_grouped_up_gpu(&mut gpu, tokens, 768, 33, 8, GroupPattern::Spread);
            check_grouped_down_gpu(&mut gpu, tokens, 4096, 96, 8, GroupPattern::Spread);
            check_grouped_up_gpu(&mut gpu, tokens, 96, 32, 512, GroupPattern::SameTen);
            check_grouped_down_gpu(&mut gpu, tokens, 32, 96, 512, GroupPattern::SameTen);
            check_grouped_up_gpu(&mut gpu, tokens, 96, 32, 512, GroupPattern::Seventeen);
            check_grouped_down_gpu(&mut gpu, tokens, 32, 96, 512, GroupPattern::Seventeen);
        }
    }
}
