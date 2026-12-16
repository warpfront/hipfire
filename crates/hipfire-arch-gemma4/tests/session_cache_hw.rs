// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! The Gemma 4 session cache rule (`bundle::cache_exact_width`) holds on the
//! kernels: a prefill split at row p leaves the Q8 KV bytes of a one-call
//! prefill exactly when p is a multiple of 64 (HIPF-628, Loki HIPF-679).
//!
//! `#[ignore]`d: it needs a real HIP GPU and the Gemma 4 artifact named by
//! `HIPFIRE_GEMMA4_CACHE_MODEL` (halo: `gemma-4-26b-a4b-it.mq4`). Hold the
//! halo GPU lock:
//!
//! ```text
//! flock ~/.halo-gpu.lock cargo test --release -p hipfire-arch-gemma4 \
//!   --test session_cache_hw -- --ignored
//! ```
//!
//! A split that is not a 64-row multiple must differ: if it no longer does,
//! the kernels became split-exact and the rule can widen.

use hipfire_arch_gemma4::bundle::cache_exact_width;
use hipfire_arch_gemma4::{forward, Gemma4Config, Gemma4State, Gemma4Weights};
use hipfire_runtime::hfq::HfqFile;
use rdna_compute::Gpu;

/// Rows prefilled: past the 1024-row sliding window, so a misaligned chunk
/// origin shows in the window rows too.
const N: usize = 1280;

fn tokens(seed: u64) -> Vec<u32> {
    let mut s = seed;
    let mut t: Vec<u32> = (0..N)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            1000 + ((s >> 33) % 150_000) as u32
        })
        .collect();
    t[0] = 2;
    t
}

/// Q8 KV bytes of rows [0, N) of every layer, K and V.
fn kv_rows(gpu: &Gpu, state: &Gemma4State) -> Vec<u8> {
    let mut out = Vec::new();
    for kv in [&state.kv_sliding, &state.kv_full] {
        let row_bytes = kv.n_kv_heads * (kv.head_dim / 32) * 34;
        for t in kv.k_gpu.iter().chain(&kv.v_gpu) {
            let bytes = gpu.download_raw_bytes(t).expect("download kv");
            out.extend_from_slice(&bytes[..N * row_bytes]);
        }
    }
    out
}

#[test]
#[ignore = "needs a HIP GPU and HIPFIRE_GEMMA4_CACHE_MODEL"]
fn prefill_split_is_kv_exact_iff_cache_exact_width() {
    let model = std::env::var("HIPFIRE_GEMMA4_CACHE_MODEL")
        .expect("HIPFIRE_GEMMA4_CACHE_MODEL names a Gemma 4 .mq4");
    let mut gpu = Gpu::init().expect("gpu init");
    let hfq = HfqFile::open(std::path::Path::new(&model)).expect("open model");
    let cfg = Gemma4Config::from_hfq(&hfq).expect("config");
    let weights = Gemma4Weights::load(&hfq, &cfg, &mut gpu).expect("weights");
    let mut state = Gemma4State::new_with_max_seq(&mut gpu, &cfg, 2048).expect("state");
    let mut run = |gpu: &mut Gpu, toks: &[u32], split: usize| {
        state.reset();
        let mut pos = 0;
        for end in [split, N] {
            if end == pos {
                continue;
            }
            forward::forward_prefill_batch(&cfg, &weights, &mut state, gpu, &toks[pos..end], pos)
                .expect("prefill");
            pos = end;
        }
        kv_rows(gpu, &state)
    };
    for seed in [679u64, 680] {
        let toks = tokens(seed);
        let cold = run(&mut gpu, &toks, N);
        assert_eq!(
            cold,
            run(&mut gpu, &toks, N),
            "seed {seed}: cold prefill nondeterministic"
        );
        // 64-row multiples inside a chunk and past the window; 48 and 100
        // break one kernel fact each (n < 64 rows, chunk origin mod 8).
        for split in [64, 192, 1088, 48, 100] {
            assert_eq!(
                run(&mut gpu, &toks, split) == cold,
                cache_exact_width(split),
                "seed {seed} split {split}"
            );
        }
    }
}
