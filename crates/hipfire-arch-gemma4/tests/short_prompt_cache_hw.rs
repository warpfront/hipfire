// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! HIPF-779: a short Gemma 4 AR prompt captures its prefix through the last
//! `<turn|>` at the natural prompt end, and a later short prompt restores it
//! with every Q8 KV byte and last-row logit bit of a cold prefill.
//!
//! `#[ignore]`d: needs gfx1151 and the Gemma 4 26B-A4B MQ4 artifact named by
//! `HIPFIRE_GEMMA4_CACHE_MODEL`. Hold the halo GPU lock:
//!
//! ```text
//! flock ~/.halo-gpu.lock cargo test --release -p hipfire-arch-gemma4 \
//!   --test short_prompt_cache_hw -- --ignored
//! ```

use hipfire_arch_gemma4::{bundle::Gemma4Bundle, Gemma4Config, Gemma4State, Gemma4Weights};
use hipfire_runtime::{
    arch_model::ArchModel,
    hfq::HfqFile,
    serve_contract::CacheDomain,
    session_cache::{SessionCache, SessionRoute},
    tokenizer::Tokenizer,
};
use rdna_compute::Gpu;

fn kv(gpu: &Gpu, state: &Gemma4State, rows: usize) -> Vec<u8> {
    let mut bytes = Vec::new();
    for cache in [&state.kv_sliding, &state.kv_full] {
        let row_bytes = cache.n_kv_heads * (cache.head_dim / 32) * 34;
        for tensor in cache.k_gpu.iter().chain(&cache.v_gpu) {
            bytes.extend_from_slice(&gpu.download_raw_bytes(tensor).unwrap()[..rows * row_bytes]);
        }
    }
    bytes
}

fn token_ids(len: usize, start: u32, vocab_size: usize, eos_tok: u32) -> Vec<u32> {
    let vocab_size = u32::try_from(vocab_size).unwrap();
    (start..)
        .map(|id| id % vocab_size)
        .filter(|&id| id != eos_tok)
        .take(len)
        .collect()
}

#[test]
#[ignore = "needs gfx1151 and HIPFIRE_GEMMA4_CACHE_MODEL"]
fn bundle_session_snapshots_restore_exact_kv_and_logits() {
    let path = std::env::var_os("HIPFIRE_GEMMA4_CACHE_MODEL").unwrap();
    let mut gpu = Gpu::init().unwrap();
    assert_eq!(gpu.arch, "gfx1151");
    let hfq = HfqFile::open(std::path::Path::new(&path)).unwrap();
    let cfg = Gemma4Config::from_hfq(&hfq).unwrap();
    let vocab_size = cfg.vocab_size;
    let weights = Gemma4Weights::load(&hfq, &cfg, &mut gpu).unwrap();
    let state = Gemma4State::new_with_max_seq(&mut gpu, &cfg, 256).unwrap();
    let mut bundle = Gemma4Bundle::new(cfg, weights, state, &gpu);
    let eos_tok = bundle.eos_tok;

    // The receipt shapes: 19 -> 89 (cut 11), 89 -> 182 (cut 81), and a
    // one-row suffix 19 -> 12 (cut 11).
    let mut target_19_to_89 = token_ids(89, 10, vocab_size, eos_tok);
    target_19_to_89[10] = eos_tok;
    let target_19_to_12 = target_19_to_89[..12].to_vec();
    let mut target_89_to_182 = token_ids(182, 20_000, vocab_size, eos_tok);
    target_89_to_182[80] = eos_tok;

    let mut prior_19 = target_19_to_89[..11].to_vec();
    prior_19.extend(token_ids(8, 30_000, vocab_size, eos_tok));
    let mut prior_89 = target_89_to_182[..81].to_vec();
    prior_89.extend(token_ids(8, 50_000, vocab_size, eos_tok));
    let clobber = token_ids(182, 40_000, vocab_size, eos_tok);

    // Cold destinations, before the snapshot cache is attached.
    let mut cold = Vec::new();
    for prompt in [
        &target_19_to_89[..],
        &target_19_to_12[..],
        &target_89_to_182[..],
    ] {
        let logits = bundle
            .prefill(&mut gpu, prompt, 0, SessionRoute::Ar)
            .unwrap();
        cold.push((
            kv(&gpu, &bundle.state, prompt.len()),
            logits.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
        ));
    }

    let tokenizer = Tokenizer::from_hfq_metadata(&hfq.metadata_json).unwrap();
    let domain = CacheDomain::for_model(&hfq, &tokenizer, None, "gemma4", 0);
    let budget = u64::try_from(bundle.session_snapshot_bytes()).unwrap();
    bundle.attach_session_cache(SessionCache::new(domain, budget));

    for prior in [&prior_19[..], &prior_89[..]] {
        bundle
            .prefill(&mut gpu, prior, 0, SessionRoute::Ar)
            .unwrap();
        ArchModel::session_commit(&mut bundle);
    }

    for (case, prompt, cut, cold_index) in [
        ("19->89 cut 11", &target_19_to_89[..], 11, 0),
        ("19->12 cut 11", &target_19_to_12[..], 11, 1),
        ("89->182 cut 81", &target_89_to_182[..], 81, 2),
    ] {
        // Another prompt rewrites the device rows first.
        bundle
            .prefill(&mut gpu, &clobber, 0, SessionRoute::Ar)
            .unwrap();
        let reused = ArchModel::session_plan(&bundle, prompt, SessionRoute::Ar);
        assert_eq!(reused, cut, "{case}: planned snapshot cut");
        let logits = bundle
            .prefill(&mut gpu, prompt, reused, SessionRoute::Ar)
            .unwrap();
        assert_eq!(
            kv(&gpu, &bundle.state, prompt.len()),
            cold[cold_index].0,
            "{case}: Q8 KV"
        );
        assert_eq!(
            logits.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
            cold[cold_index].1,
            "{case}: last-row logits"
        );
    }
}
