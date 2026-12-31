// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 tibcsi0407
// hipfire — see LICENSE and NOTICE in the project root.

#[cfg(test)]
mod tests {
    use rdna_compute::{Gpu, GpuTensor};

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

    fn upload_i32(gpu: &Gpu, values: &[i32]) -> GpuTensor {
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_ne_bytes())
            .collect();
        gpu.upload_raw(&bytes, &[bytes.len()])
            .expect("upload I32 tensor")
    }

    fn download_i32(gpu: &Gpu, tensor: &GpuTensor) -> Vec<i32> {
        let bytes = gpu.download_raw_bytes(tensor).expect("download I32 tensor");
        assert_eq!(bytes.len() % 4, 0);
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&bytes| i32::from_ne_bytes(bytes))
            .collect()
    }

    fn layer_norm_reference(
        x: &[f32],
        weight: &[f32],
        bias: &[f32],
        n: usize,
        dim: usize,
        eps: f32,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; n * dim];
        for row in 0..n {
            let row_x = &x[row * dim..(row + 1) * dim];
            let mut mean = 0.0f32;
            for &value in row_x {
                mean += value;
            }
            mean /= dim as f32;
            let mut variance = 0.0f32;
            for &value in row_x {
                let difference = value - mean;
                variance += difference * difference;
            }
            variance /= dim as f32;
            let inv = 1.0 / (variance + eps).sqrt();
            for i in 0..dim {
                out[row * dim + i] = ((row_x[i] - mean) * inv) * weight[i] + bias[i];
            }
        }
        out
    }

    fn check_layer_norm_gpu(gpu: &mut Gpu, n: usize, dim: usize, seed: &mut u64) {
        let eps = 1.0e-5f32;
        let x = fill(n * dim, seed);
        let weight = fill(dim, seed)
            .into_iter()
            .map(|value| 0.5 + 0.5 * (value + 1.0))
            .collect::<Vec<_>>();
        let bias = fill(dim, seed);
        let expected = layer_norm_reference(&x, &weight, &bias, n, dim, eps);
        let x_gpu = gpu.upload_f32(&x, &[n, dim]).expect("upload norm x");
        let weight_gpu = gpu.upload_f32(&weight, &[dim]).expect("upload norm weight");
        let bias_gpu = gpu.upload_f32(&bias, &[dim]).expect("upload norm bias");
        let out_gpu = gpu
            .upload_f32(&vec![0.0; n * dim], &[n, dim])
            .expect("allocate norm output");
        gpu.nemochonk_layer_norm(&x_gpu, &weight_gpu, &bias_gpu, &out_gpu, n, dim, eps)
            .expect("layer norm launch");
        let actual = gpu.download_f32(&out_gpu).expect("download norm output");
        let error = relative_max_error(&actual, &expected);
        assert!(error <= 1.0e-5, "layer norm relative error={error}");
    }

    #[allow(clippy::too_many_arguments)]
    fn score_reference(
        iq: &[f32],
        iw: &[f32],
        keys: &[f32],
        n: usize,
        base: usize,
        ih: usize,
        id: usize,
        iw_scale: f32,
        stride: usize,
        sentinel: f32,
    ) -> Vec<f32> {
        let end = base + n;
        let mut score = vec![sentinel; n * stride];
        for t in 0..n {
            for j in 0..end {
                if j > base + t {
                    score[t * stride + j] = f32::NEG_INFINITY;
                    continue;
                }
                let mut sum = 0.0f32;
                for h in 0..ih {
                    let mut dot = 0.0f32;
                    for d in 0..id {
                        dot += iq[(t * ih + h) * id + d] * keys[j * id + d];
                    }
                    let weight = iw[t * ih + h] * iw_scale;
                    sum += dot.max(0.0) * weight;
                }
                score[t * stride + j] = sum;
            }
        }
        score
    }

    fn check_score_gpu(gpu: &mut Gpu, n: usize, base: usize, ih: usize, id: usize, seed: &mut u64) {
        let end = base + n;
        let stride = end + 3;
        let capacity = end;
        let iw_scale = 0.75f32;
        let sentinel = 123.0f32;
        let iq = fill(n * ih * id, seed);
        let iw = fill(n * ih, seed);
        let keys = fill(capacity * id, seed);
        let expected =
            score_reference(&iq, &iw, &keys, n, base, ih, id, iw_scale, stride, sentinel);
        let iq_gpu = gpu
            .upload_f32(&iq, &[n, ih, id])
            .expect("upload index queries");
        let iw_gpu = gpu.upload_f32(&iw, &[n, ih]).expect("upload index weights");
        let keys_gpu = gpu
            .upload_f32(&keys, &[capacity, id])
            .expect("upload index keys");
        let score_gpu = gpu
            .upload_f32(&vec![sentinel; n * stride], &[n, stride])
            .expect("allocate index scores");
        gpu.nemochonk_index_score(
            &iq_gpu, &iw_gpu, &keys_gpu, &score_gpu, n, base, ih, id, iw_scale, stride,
        )
        .expect("index score launch");
        let actual = gpu.download_f32(&score_gpu).expect("download index scores");
        for t in 0..n {
            for j in 0..stride {
                let value = actual[t * stride + j];
                if j >= end {
                    assert_eq!(value.to_bits(), sentinel.to_bits(), "score tail changed");
                } else if j > base + t {
                    assert!(
                        value.is_infinite() && value.is_sign_negative(),
                        "score mask mismatch at row {t}, position {j}"
                    );
                } else {
                    assert!(value.is_finite());
                }
            }
        }
        let mut valid_actual = Vec::new();
        let mut valid_expected = Vec::new();
        for t in 0..n {
            for j in 0..=base + t {
                valid_actual.push(actual[t * stride + j]);
                valid_expected.push(expected[t * stride + j]);
            }
        }
        let error = relative_max_error(&valid_actual, &valid_expected);
        assert!(error <= 1.0e-5, "index score relative error={error}");
    }

    fn check_score_rows_bitwise_gpu(gpu: &mut Gpu, id: usize, seed: &mut u64) {
        let n = 8;
        let base = 5000;
        let ih = 4;
        let end = base + n;
        let stride = end + 3;
        let iw_scale = 0.75f32;
        let sentinel = 123.0f32;
        let iq = fill(n * ih * id, seed);
        let iw = fill(n * ih, seed);
        let keys = fill(end * id, seed);
        let iq_gpu = gpu
            .upload_f32(&iq, &[n, ih, id])
            .expect("upload index queries");
        let iw_gpu = gpu.upload_f32(&iw, &[n, ih]).expect("upload index weights");
        let keys_gpu = gpu
            .upload_f32(&keys, &[end, id])
            .expect("upload index keys");
        let score_gpu = gpu
            .upload_f32(&vec![sentinel; n * stride], &[n, stride])
            .expect("allocate index scores");
        gpu.nemochonk_index_score(
            &iq_gpu, &iw_gpu, &keys_gpu, &score_gpu, n, base, ih, id, iw_scale, stride,
        )
        .expect("index score launch");
        let actual = gpu.download_f32(&score_gpu).expect("download index scores");
        for t in 0..n {
            for j in 0..stride {
                let value = actual[t * stride + j];
                if j >= end {
                    assert_eq!(value.to_bits(), sentinel.to_bits(), "score tail changed");
                } else if j > base + t {
                    assert_eq!(value.to_bits(), f32::NEG_INFINITY.to_bits());
                }
            }
        }
        for t in 0..n {
            let one_iq = gpu
                .upload_f32(&iq[t * ih * id..(t + 1) * ih * id], &[1, ih, id])
                .expect("upload one-row index queries");
            let one_iw = gpu
                .upload_f32(&iw[t * ih..(t + 1) * ih], &[1, ih])
                .expect("upload one-row index weights");
            let one_score = gpu
                .upload_f32(&vec![sentinel; stride], &[1, stride])
                .expect("allocate one-row index scores");
            gpu.nemochonk_index_score(
                &one_iq,
                &one_iw,
                &keys_gpu,
                &one_score,
                1,
                base + t,
                ih,
                id,
                iw_scale,
                stride,
            )
            .expect("one-row index score launch");
            let one = gpu
                .download_f32(&one_score)
                .expect("download one-row index scores");
            // The one-row call ends at its own position; compare its written prefix.
            for j in 0..=base + t {
                assert_eq!(
                    actual[t * stride + j].to_bits(),
                    one[j].to_bits(),
                    "row {t}, position {j} bits differ"
                );
            }
        }
    }

    #[test]
    #[ignore = "requires a gfx1151 GPU"]
    fn layer_norm_matches_plain_loop_gpu() {
        let mut gpu = Gpu::init_with_device(0).expect("open GPU 0");
        let mut seed = 0x4c4e524du64;
        for (n, dim) in [(3, 3072), (1, 128), (3, 300)] {
            check_layer_norm_gpu(&mut gpu, n, dim, &mut seed);
        }
    }

    #[test]
    #[ignore = "requires a gfx1151 GPU"]
    fn index_score_matches_plain_loop_gpu() {
        let mut gpu = Gpu::init_with_device(0).expect("open GPU 0");
        let mut seed = 0x53434f52u64;
        for (n, base, id) in [
            (1, 0, 128),
            (5, 9, 8),
            (7, 1021, 128),
            (1, 700, 128),
            (1, 99_999, 128),
            (8, 99_999, 128),
            (1, 0, 256),
        ] {
            check_score_gpu(&mut gpu, n, base, 4, id, &mut seed);
        }
    }

    #[test]
    #[ignore = "requires a gfx1151 GPU"]
    fn index_score_rows_match_one_row_gpu() {
        let mut gpu = Gpu::init_with_device(0).expect("open GPU 0");
        let mut seed = 0x524f5753u64;
        check_score_rows_bitwise_gpu(&mut gpu, 128, &mut seed);
    }

    #[derive(Clone, Copy)]
    enum SelectPattern {
        Random,
        Rounded,
        AllEqual,
        SignedZero,
        Negative,
        Last,
    }

    fn select_scores(
        n: usize,
        base: usize,
        stride: usize,
        pattern: SelectPattern,
        seed: &mut u64,
    ) -> Vec<f32> {
        let mut score = vec![f32::NAN; n * stride];
        for t in 0..n {
            let m = base + t + 1;
            for j in 0..m {
                score[t * stride + j] = match pattern {
                    SelectPattern::Random => next_f32(seed),
                    SelectPattern::Rounded => (next_f32(seed) * 4.0).round() / 4.0,
                    SelectPattern::AllEqual => 0.5,
                    SelectPattern::SignedZero => {
                        if j & 1 == 0 {
                            0.0
                        } else {
                            -0.0
                        }
                    }
                    SelectPattern::Negative => -1.0 - 0.001 * j as f32,
                    SelectPattern::Last => {
                        if j == base + t {
                            f32::NEG_INFINITY
                        } else {
                            1.0
                        }
                    }
                };
            }
        }
        score
    }

    fn total_key(value: f32) -> u32 {
        let bits = (value + 0.0).to_bits();
        if bits & 0x8000_0000 != 0 {
            !bits
        } else {
            bits | 0x8000_0000
        }
    }

    fn select_reference(
        score: &[f32],
        n: usize,
        base: usize,
        stride: usize,
        topk: usize,
    ) -> Vec<i32> {
        let mut result = Vec::with_capacity(n * topk);
        for t in 0..n {
            let m = base + t + 1;
            let mut items = Vec::with_capacity(m);
            for j in 0..m {
                items.push((total_key(score[t * stride + j]), j));
            }
            items.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
            let mut selected: Vec<i32> = items[..topk]
                .iter()
                .map(|(_, position)| *position as i32)
                .collect();
            selected.sort_unstable();
            result.extend(selected);
        }
        result
    }

    fn check_select_gpu(
        gpu: &mut Gpu,
        score: &[f32],
        n: usize,
        base: usize,
        stride: usize,
        topk: usize,
    ) {
        let expected = select_reference(score, n, base, stride, topk);
        let score_gpu = gpu
            .upload_f32(score, &[n, stride])
            .expect("upload select scores");
        let ids_bytes = vec![0xffu8; n * topk * 4];
        let ids_gpu = gpu
            .upload_raw(&ids_bytes, &[ids_bytes.len()])
            .expect("allocate select ids");
        gpu.nemochonk_index_select(&score_gpu, &ids_gpu, n, base, stride, topk)
            .expect("index select launch");
        let actual = download_i32(gpu, &ids_gpu);
        assert_eq!(actual, expected, "index select ids differ");
    }

    #[test]
    #[ignore = "requires a gfx1151 GPU"]
    fn index_select_matches_plain_loop_gpu() {
        let mut gpu = Gpu::init_with_device(0).expect("open GPU 0");
        let mut seed = 0x53454c45u64;
        for n in [1, 3] {
            let base = 4;
            let topk = 4;
            let stride = base + n + 2;
            for pattern in [
                SelectPattern::Random,
                SelectPattern::Rounded,
                SelectPattern::AllEqual,
                SelectPattern::SignedZero,
                SelectPattern::Negative,
                SelectPattern::Last,
            ] {
                let score = select_scores(n, base, stride, pattern, &mut seed);
                check_select_gpu(&mut gpu, &score, n, base, stride, topk);
            }
        }
        for n in [1, 8] {
            let base = 99_999;
            let topk = 2048;
            let stride = base + n + 3;
            let score = select_scores(n, base, stride, SelectPattern::Rounded, &mut seed);
            check_select_gpu(&mut gpu, &score, n, base, stride, topk);
        }
    }

    fn gather_reference(
        src: &[f32],
        ids: &[i32],
        count: usize,
        width: usize,
        src_rows: usize,
    ) -> Vec<u32> {
        let mut expected = Vec::with_capacity(count * width);
        for &id in &ids[..count] {
            for column in 0..width {
                if id >= 0 && (id as usize) < src_rows {
                    expected.push(src[id as usize * width + column].to_bits());
                } else {
                    expected.push(0);
                }
            }
        }
        expected
    }

    fn check_gather_gpu(
        gpu: &mut Gpu,
        src: &[f32],
        ids: &[i32],
        count: usize,
        width: usize,
        src_rows: usize,
    ) {
        let expected = gather_reference(src, ids, count, width, src_rows);
        let src_gpu = gpu
            .upload_f32(src, &[src_rows, width])
            .expect("upload gather source");
        let ids_gpu = upload_i32(gpu, ids);
        let out_gpu = gpu
            .upload_f32(&vec![0.0; count * width], &[count, width])
            .expect("allocate gather output");
        gpu.nemochonk_gather_rows(&src_gpu, &ids_gpu, &out_gpu, count, width, src_rows)
            .expect("gather rows launch");
        let actual: Vec<u32> = gpu
            .download_f32(&out_gpu)
            .expect("download gather output")
            .iter()
            .map(|value| value.to_bits())
            .collect();
        assert_eq!(actual, expected, "gather rows bits differ");
    }

    #[test]
    #[ignore = "requires a gfx1151 GPU"]
    fn gather_rows_match_plain_loop_gpu() {
        let mut gpu = Gpu::init_with_device(0).expect("open GPU 0");
        let mut seed = 0x47415252u64;
        let count = 5;
        let src_rows = 4;
        let ids = [0, 2, 3, 4, -1];
        for width in [3, 256] {
            let mut src = fill(src_rows * width, &mut seed);
            src[0] = f32::from_bits(0x7fc1_2345);
            src[1] = f32::from_bits(0x8000_0000);
            check_gather_gpu(&mut gpu, &src, &ids, count, width, src_rows);
        }
    }
}
