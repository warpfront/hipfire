// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! HIPF-790: a short Gemma 4 AR prompt prefill is split-exact on gfx1151.
//! An earlier prompt writes the shared prefix rows; the resumed suffix then
//! gives every Q8 KV byte and every last-row logit bit of a cold prefill of
//! the new prompt, one-row suffixes and one-token prompts included.
//!
//! `#[ignore]`d: needs gfx1151 and the Gemma 4 26B-A4B MQ4 artifact named by
//! `HIPFIRE_GEMMA4_CACHE_MODEL`. Hold the halo GPU lock:
//!
//! ```text
//! flock ~/.halo-gpu.lock cargo test --release -p hipfire-arch-gemma4 \
//!   --test short_ar_prefill_hw -- --ignored
//! ```

use hipfire_arch_gemma4::forward::{short_ar_prefill_limit, try_short_ar_prefill_device};
use hipfire_arch_gemma4::{Gemma4Config, Gemma4State, Gemma4Weights};
use hipfire_runtime::hfq::HfqFile;
use rdna_compute::Gpu;
use std::sync::Arc;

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

fn tokens(seed: u64) -> Vec<u32> {
    let mut s = seed;
    let mut t: Vec<u32> = (0..256)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            1000 + ((s >> 33) % 150_000) as u32
        })
        .collect();
    t[0] = 2;
    t
}

#[test]
#[ignore = "needs gfx1151 and HIPFIRE_GEMMA4_CACHE_MODEL"]
fn short_ar_prefill_is_split_exact() {
    let path = std::env::var_os("HIPFIRE_GEMMA4_CACHE_MODEL").unwrap();
    let mut gpu = Gpu::init().unwrap();
    let hfq = HfqFile::open(std::path::Path::new(&path)).unwrap();
    let cfg = Gemma4Config::from_hfq(&hfq).unwrap();
    let weights = Gemma4Weights::load(&hfq, &cfg, &mut gpu).unwrap();
    let mut state = Gemma4State::new_with_max_seq(&mut gpu, &cfg, 256).unwrap();

    // Admission: the first 256-row chunk at the default width only, and never
    // under the legacy batched Q8 override (HIPF-796).
    assert_eq!(
        short_ar_prefill_limit(&cfg, &weights, &state, &gpu, 256),
        255
    );
    for (pos, rows, width) in [(255, 1, 256), (0, 256, 256), (0, 1, 64)] {
        let prompt = vec![2; rows];
        assert!(!try_short_ar_prefill_device(
            &cfg, &weights, &mut state, &mut gpu, &prompt, pos, width
        )
        .unwrap());
        assert_eq!(state.n_tokens, 0);
    }
    let flags = Arc::clone(&gpu.flags);
    gpu.flags = Arc::new(rdna_compute::FeatureFlags {
        q8_batched_legacy: true,
        ..(*flags).clone()
    });
    assert_eq!(short_ar_prefill_limit(&cfg, &weights, &state, &gpu, 256), 0);
    gpu.flags = flags;

    let mut run = |prompt: &[u32], pos: usize, prefix: usize| {
        if pos == 0 {
            state.reset();
        } else {
            state.n_tokens = pos;
        }
        assert!(try_short_ar_prefill_device(
            &cfg, &weights, &mut state, &mut gpu, prompt, pos, 256
        )
        .unwrap());
        assert_eq!(state.n_tokens, pos + prompt.len());
        let logits: Vec<u32> = gpu
            .download_f32(&state.logits)
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        (
            kv(&gpu, &state, pos + prompt.len()),
            kv(&gpu, &state, prefix),
            logits,
        )
    };
    for seed in [779, 790] {
        let tokens = tokens(seed);
        // (earlier prompt rows, next prompt rows, shared prefix rows)
        for (prior, next, cut) in [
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
                earlier[cut..].reverse();
            }
            let (cold_kv, cold_prefix, cold_logits) = run(&tokens[..next], 0, cut);
            let (_, prior_prefix, _) = run(&earlier, 0, cut);
            let (resumed_kv, _, resumed_logits) = run(&tokens[cut..next], cut, 0);
            let case = format!("seed {seed}: {prior} -> {next} at {cut}");
            assert!(prior_prefix == cold_prefix, "prefix KV: {case}");
            assert!(resumed_kv == cold_kv, "KV: {case}");
            assert!(resumed_logits == cold_logits, "logits: {case}");
        }
    }
}
