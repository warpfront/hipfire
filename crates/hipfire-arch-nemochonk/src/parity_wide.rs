// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 tibcsi0407
// hipfire — see LICENSE and NOTICE in the project root.

#[cfg(test)]
mod tests {
    use rdna_compute::Gpu;

    use crate::oracle::{wide_read, wide_write};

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

    fn read_reference(
        streams: &[f32],
        read_logit: &[f32; 3],
        norm: &[f32],
        tokens: usize,
        dim: usize,
        eps: f32,
    ) -> Vec<f32> {
        let mut result = Vec::with_capacity(tokens * dim);
        for token in 0..tokens {
            let token_streams: [Vec<f32>; 3] = std::array::from_fn(|stream| {
                (0..dim)
                    .map(|i| streams[(stream * tokens + token) * dim + i])
                    .collect()
            });
            result.extend(wide_read(&token_streams, read_logit, norm, dim, eps));
        }
        result
    }

    #[test]
    #[ignore = "requires a gfx1151 GPU"]
    fn wide_read_matches_oracle_gpu() {
        let dim = 32;
        let tokens = 2;
        let eps = 1.0e-5f32;
        let mut seed = 0x4e4d4f37u64;
        let streams = fill(3 * tokens * dim, &mut seed);
        let read_logit: [f32; 3] = fill(3, &mut seed).try_into().unwrap();
        let norm: Vec<f32> = fill(dim, &mut seed)
            .into_iter()
            .map(|value| 0.5 + 0.5 * (value + 1.0))
            .collect();
        let expected = read_reference(&streams, &read_logit, &norm, tokens, dim, eps);

        let mut gpu = Gpu::init_with_device(0).expect("open GPU 0");
        let streams_gpu = gpu
            .upload_f32(&streams, &[3, tokens, dim])
            .expect("upload streams");
        let read_logit_gpu = gpu
            .upload_f32(&read_logit, &[3])
            .expect("upload read logits");
        let norm_gpu = gpu.upload_f32(&norm, &[dim]).expect("upload norm");
        let out_gpu = gpu
            .upload_f32(&vec![0.0; tokens * dim], &[tokens, dim])
            .expect("allocate output");
        gpu.nemochonk_wide_read(
            &streams_gpu,
            &read_logit_gpu,
            &norm_gpu,
            &out_gpu,
            tokens,
            eps,
        )
        .expect("wide read launch");
        let actual = gpu.download_f32(&out_gpu).expect("download output");
        let error = max_abs_error(&actual, &expected);
        assert!(error <= 1.0e-5, "wide read max_abs_err={error}");

        let mut faulty_reference = expected;
        faulty_reference[0] += 1.0;
        assert!(max_abs_error(&actual, &faulty_reference) > 1.0e-5);
    }

    #[test]
    #[ignore = "requires a gfx1151 GPU"]
    fn wide_write_matches_oracle_gpu() {
        let dim = 16;
        let tokens = 1;
        let max_forget = 0.1f32;
        let mut seed = 0x57524954u64;
        let streams = fill(3 * tokens * dim, &mut seed);
        let update = fill(tokens * dim, &mut seed);
        let write_logit: [f32; 3] = fill(3, &mut seed).try_into().unwrap();
        let retention_logit: [f32; 3] = fill(3, &mut seed).try_into().unwrap();
        let mut reference_streams: [Vec<f32>; 3] = std::array::from_fn(|stream| {
            (0..tokens * dim)
                .map(|i| streams[stream * tokens * dim + i])
                .collect()
        });
        wide_write(
            &mut reference_streams,
            &update,
            &write_logit,
            &retention_logit,
            dim,
            max_forget,
        );
        let expected: Vec<f32> = reference_streams.into_iter().flatten().collect();

        let mut gpu = Gpu::init_with_device(0).expect("open GPU 0");
        let streams_gpu = gpu
            .upload_f32(&streams, &[3, tokens, dim])
            .expect("upload streams");
        let update_gpu = gpu
            .upload_f32(&update, &[tokens, dim])
            .expect("upload update");
        let write_logit_gpu = gpu
            .upload_f32(&write_logit, &[3])
            .expect("upload write logits");
        let retention_logit_gpu = gpu
            .upload_f32(&retention_logit, &[3])
            .expect("upload retention logits");
        gpu.nemochonk_wide_write(
            &streams_gpu,
            &update_gpu,
            &write_logit_gpu,
            &retention_logit_gpu,
            max_forget,
            tokens,
        )
        .expect("wide write launch");
        let actual = gpu.download_f32(&streams_gpu).expect("download streams");
        assert_eq!(actual.len(), 48);
        assert!(actual.iter().all(|value| value.is_finite()));
        let error = relative_max_error(&actual, &expected);
        assert!(error <= 1.0e-5, "wide write relative max_abs_err={error}");

        let mut faulty_reference = expected;
        faulty_reference[0] += 1.0;
        assert!(relative_max_error(&actual, &faulty_reference) > 1.0e-5);
    }
}
