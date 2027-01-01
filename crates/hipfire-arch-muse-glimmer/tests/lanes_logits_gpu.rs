// SPDX-License-Identifier: MIT OR Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! Legacy Glimmer lanes (`GlimmerLanes`, the continuous-batch route of
//! `serve.continuous_batch_size` on the legacy loop) return each row's logits
//! when a sampled lane asks for them, also on a head without the batched
//! logits GEMM (the MQ4 head of `muse-glimmer-30b.mq4`). Before, every lane
//! decode with a sampled lane failed there ("logits_out requires a
//! Q8/F32/BF16 lm_head"), so concurrent sampled requests all errored.
//!
//! Each prompt is a random sequence followed by a repeat of its start, so
//! the next token is fixed by the context (induction) with a wide margin.

use hipfire_arch_muse_glimmer::config::GlimmerConfig;
use hipfire_arch_muse_glimmer::forward::prefill_with_capture;
use hipfire_arch_muse_glimmer::glimmer::{GlimmerState, GlimmerWeights};
use hipfire_arch_muse_glimmer::lanes::GlimmerLanes;
use hipfire_runtime::hfq::HfqFile;
use hipfire_runtime::kv_backend::KvBackend;
use rdna_compute::Gpu;
use std::path::PathBuf;

const FIXTURE: &str = "muse-glimmer-30b.mq4";
const MAX_SEQ: usize = 128;

fn fixture() -> Option<PathBuf> {
    let dir = std::env::var_os("HIPFIRE_DENSE_FIXTURE")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".hipfire/models")))?;
    let path = dir.join(FIXTURE);
    path.exists().then_some(path)
}

/// `seq_len` pseudo-random tokens, then the first `repeat` of them again.
fn induction_prompt(seed: u32, seq_len: usize, repeat: usize) -> (Vec<u32>, u32, u32) {
    let mut x = seed.wrapping_mul(2_654_435_761).wrapping_add(12345);
    let seq: Vec<u32> = (0..seq_len)
        .map(|_| {
            x = x.wrapping_mul(1_103_515_245).wrapping_add(12345);
            1000 + (x >> 8) % 40_000
        })
        .collect();
    let mut prompt = seq.clone();
    prompt.extend_from_slice(&seq[..repeat]);
    (prompt, seq[repeat], seq[repeat + 1])
}

fn argmax(row: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in row.iter().enumerate() {
        if v > row[best] {
            best = i;
        }
    }
    best as u32
}

#[test]
fn sampled_lane_rows_get_logits_on_every_head() {
    let Some(path) = fixture() else {
        eprintln!("skip: {FIXTURE} not found");
        return;
    };
    let mut gpu = Gpu::init().expect("gpu");
    let hfq = HfqFile::open(&path).expect("open");
    let cfg = GlimmerConfig::from_hfq(&hfq).expect("cfg");
    let weights = GlimmerWeights::load(&hfq, &cfg, &mut gpu).expect("weights");
    let mut state =
        GlimmerState::new_with_max_seq_backend(&mut gpu, &cfg, MAX_SEQ, KvBackend::Legacy)
            .expect("state");
    let lanes = GlimmerLanes::new(&mut gpu, &cfg, 2, MAX_SEQ).expect("lanes");

    let prompts = [induction_prompt(7, 40, 8), induction_prompt(11, 48, 12)];
    let mut hidden = Vec::new();
    for (lane, (prompt, ..)) in prompts.iter().enumerate() {
        state.reset();
        prefill_with_capture(
            &cfg,
            &weights,
            &mut state,
            &mut gpu,
            prompt,
            0,
            &[],
            &mut hidden,
        )
        .expect("prefill");
        lanes
            .import(&mut gpu, &cfg, &state, lane, prompt.len())
            .expect("import");
    }
    let tokens: Vec<u32> = prompts.iter().map(|p| p.1).collect();
    let positions: Vec<usize> = prompts.iter().map(|p| p.0.len()).collect();
    let mut logits = Vec::new();
    let picks = lanes
        .decode(
            &mut gpu,
            &cfg,
            &weights,
            &state,
            &tokens,
            &positions,
            0b11,
            Some(&mut logits),
        )
        .expect("a sampled lane decode returns its logits");
    assert_eq!(logits.len(), 2 * cfg.vocab_size);
    for (r, (_, _, want)) in prompts.iter().enumerate() {
        let row = &logits[r * cfg.vocab_size..][..cfg.vocab_size];
        assert!(row.iter().all(|v| v.is_finite()), "row {r} finite");
        assert_eq!(argmax(row), picks[r], "row {r}: logits and pick agree");
        assert_eq!(picks[r], *want, "row {r} reads its own lane");
    }
}
