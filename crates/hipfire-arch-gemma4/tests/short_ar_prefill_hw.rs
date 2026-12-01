// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

use hipfire_arch_gemma4::{
    forward::try_short_ar_prefill_device, Gemma4Config, Gemma4State, Gemma4Weights,
};
use hipfire_runtime::hfq::HfqFile;
use rdna_compute::Gpu;

fn kv(gpu: &Gpu, state: &Gemma4State, rows: usize) -> Vec<u8> {
    let mut bytes = Vec::new();
    for cache in [&state.kv_sliding, &state.kv_full] {
        let len = rows * cache.n_kv_heads * (cache.head_dim / 32) * 34;
        for stream in cache.k_gpu.iter().chain(&cache.v_gpu) {
            bytes.extend_from_slice(&gpu.download_raw_bytes(stream).unwrap()[..len]);
        }
    }
    bytes
}

/// Use the HIPF-790 26B-A4B MQ4 fixture. Hold the halo GPU lock.
#[test]
#[ignore = "needs gfx1151 and HIPFIRE_GEMMA4_CACHE_MODEL"]
fn short_ar_prefill_is_split_exact() {
    let path = std::env::var_os("HIPFIRE_GEMMA4_CACHE_MODEL").unwrap();
    let mut gpu = Gpu::init().unwrap();
    let hfq = HfqFile::open(std::path::Path::new(&path)).unwrap();
    let cfg = Gemma4Config::from_hfq(&hfq).unwrap();
    let weights = Gemma4Weights::load(&hfq, &cfg, &mut gpu).unwrap();
    let mut state = Gemma4State::new_with_max_seq(&mut gpu, &cfg, 255).unwrap();
    for (pos, width) in [(255, 256), (0, 64)] {
        assert!(!try_short_ar_prefill_device(
            &cfg,
            &weights,
            &mut state,
            &mut gpu,
            &[2],
            pos,
            width,
        )
        .unwrap());
        assert_eq!(state.n_tokens, 0);
    }
    let mut run = |tokens: &[u32], pos: usize, prefix: usize| {
        if pos == 0 {
            state.reset();
        } else {
            state.n_tokens = pos;
        }
        assert!(try_short_ar_prefill_device(
            &cfg, &weights, &mut state, &mut gpu, tokens, pos, 256
        )
        .unwrap());
        assert_eq!(state.n_tokens, pos + tokens.len());
        let logits: Vec<_> = gpu
            .download_f32(&state.logits)
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        (
            kv(&gpu, &state, pos + tokens.len()),
            kv(&gpu, &state, prefix),
            logits,
        )
    };
    for mut seed in [779u64, 790] {
        let mut tokens: Vec<u32> = (0..256)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                1000 + ((seed >> 33) % 150_000) as u32
            })
            .collect();
        tokens[0] = 2;
        for (prior, next, split) in [
            (19, 89, 11),
            (89, 182, 81),
            (89, 89, 81),
            (182, 182, 174),
            (64, 182, 64),
            (1, 2, 1),
            (18, 19, 18),
            (63, 64, 63),
            (64, 65, 64),
            (88, 89, 88),
            (181, 182, 181),
            (254, 255, 254),
        ] {
            let mut earlier = tokens[..prior].to_vec();
            if prior != next {
                earlier[split..].reverse();
            }
            let (cold_kv, cold_prefix, cold_logits) = run(&tokens[..next], 0, split);
            let (_, prior_prefix, _) = run(&earlier, 0, split);
            let (resumed_kv, _, resumed_logits) = run(&tokens[split..next], split, 0);
            assert!(
                prior_prefix == cold_prefix,
                "prefix: {prior} -> {next} at {split}"
            );
            assert!(resumed_kv == cold_kv, "KV: {prior} -> {next} at {split}");
            assert!(
                resumed_logits == cold_logits,
                "logits: {prior} -> {next} at {split}"
            );
        }
    }
}
