// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 tibcsi0407
// hipfire — see LICENSE and NOTICE in the project root.

use crate::bundle::load_nemochonk_bundle;
use crate::engine::prompt_rows_at;
use crate::forward::{decode_device, decode_step, prefill_chunk};
use crate::oracle::{forward_step, OracleState};
use crate::small_model::SmallModelFile;
use crate::state::{NemochonkState, PROMPT_CHUNK_ROWS};
use crate::weights::NemochonkWeights;
use hipfire_runtime::hfq::HfqFile;
use hipfire_runtime::kv_backend::KvBackend;
use hipfire_runtime::loader_api::{LoadCtx, ModelSource, SpecLoadCfg};
use rdna_compute::Gpu;

const TOKENS: [u32; 6] = [3, 17, 42, 5, 60, 1];

fn load_small(
    gpu: &mut Gpu,
    tag: &str,
    max_ctx: usize,
) -> (SmallModelFile, NemochonkWeights, NemochonkState) {
    let fixture = SmallModelFile::new(tag);
    let mut hfq = HfqFile::open(&fixture.path).expect("open small HFQ for GPU");
    let weights =
        NemochonkWeights::load(&mut hfq, &fixture.config, gpu).expect("load small GPU weights");
    let state = NemochonkState::new(gpu, &fixture.config, max_ctx, weights.has_index())
        .expect("allocate small GPU state");
    (fixture, weights, state)
}

fn assert_logits_close(step: usize, got: &[f32], reference: &[f32]) {
    assert!(
        got.len() == reference.len(),
        "step {step}: logit count got {}, reference {}",
        got.len(),
        reference.len()
    );
    let mut largest_error = 0.0f32;
    let mut place = 0usize;
    let mut largest_reference = 0.0f32;
    for (i, (&g, &r)) in got.iter().zip(reference).enumerate() {
        assert!(
            g.is_finite() && r.is_finite(),
            "step {step}: non-finite logit at {i}: got {g}, reference {r}"
        );
        largest_reference = largest_reference.max(r.abs());
        let error = (g - r).abs();
        if error > largest_error {
            largest_error = error;
            place = i;
        }
    }
    let tolerance = 5.0e-4 * largest_reference;
    assert!(
        largest_error <= tolerance,
        "step {step}: largest error {largest_error} at {place}, largest |reference| {largest_reference}, tolerance {tolerance}"
    );
}

fn assert_bitwise(step: usize, got: &[f32], expected: &[f32]) {
    assert!(
        got.len() == expected.len(),
        "step {step}: logit count got {}, expected {}",
        got.len(),
        expected.len()
    );
    let mut largest_error = 0.0f32;
    let mut place = 0usize;
    let mut equal = true;
    for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
        assert!(
            g.is_finite() && e.is_finite(),
            "step {step}: non-finite logit at {i}: got {g}, expected {e}"
        );
        let error = (g - e).abs();
        if error > largest_error {
            largest_error = error;
            place = i;
        }
        equal &= g.to_bits() == e.to_bits();
    }
    assert!(
        equal,
        "step {step}: bitwise mismatch; largest error {largest_error} at {place}"
    );
}

fn assert_vector_close(step: usize, label: &str, got: &[f32], reference: &[f32]) {
    assert_eq!(
        got.len(),
        reference.len(),
        "step {step} {label}: length got {}, reference {}",
        got.len(),
        reference.len()
    );
    let mut largest_error = 0.0f32;
    let mut place = 0usize;
    let mut largest_reference = 0.0f32;
    for (i, (&g, &r)) in got.iter().zip(reference).enumerate() {
        assert!(
            g.is_finite() && r.is_finite(),
            "step {step} {label}: non-finite at {i}: got {g}, reference {r}"
        );
        largest_reference = largest_reference.max(r.abs());
        let error = (g - r).abs();
        if error > largest_error {
            largest_error = error;
            place = i;
        }
    }
    let tolerance = 5.0e-4 * largest_reference;
    assert!(
        largest_error <= tolerance,
        "step {step} {label}: largest error {largest_error} at {place}, largest |reference| {largest_reference}, tolerance {tolerance}"
    );
}

fn assert_vector_bits_equal(label: &str, got: &[f32], expected: &[f32]) {
    assert_eq!(got.len(), expected.len(), "{label}: length");
    for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
        assert!(
            g.to_bits() == e.to_bits(),
            "{label}: mismatch at {i}: got {g}, expected {e}"
        );
    }
}

fn random_tokens(count: usize, vocab: usize, seed: u64) -> Vec<u32> {
    let mut x = seed | 1;
    (0..count)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % vocab as u64) as u32
        })
        .collect()
}

fn load_indexed_small_topk(
    gpu: &mut Gpu,
    tag: &str,
    topk: usize,
    max_ctx: usize,
) -> (SmallModelFile, NemochonkWeights, NemochonkState) {
    // These tests check the attention index against the oracle at decode
    // tolerance, so prompt chunks take the exact Q8 loop here. The matrix
    // route rounds to F16 and has its own tolerance in the forward tests.
    std::sync::Arc::make_mut(&mut gpu.flags).q8_batched_legacy = true;
    let fixture = SmallModelFile::new_with_indexer_topk(tag, topk);
    let mut hfq = HfqFile::open(&fixture.path).expect("open indexed small HFQ for GPU");
    let weights =
        NemochonkWeights::load(&mut hfq, &fixture.config, gpu).expect("load indexed GPU weights");
    assert!(
        weights.has_index(),
        "indexed fixture must load index weights"
    );
    let state = NemochonkState::new(gpu, &fixture.config, max_ctx, weights.has_index())
        .expect("allocate indexed GPU state");
    assert!(state.has_index);
    assert!(state.max_ctx > topk, "state must reach sparse positions");
    (fixture, weights, state)
}

#[test]
#[ignore = "requires a gfx1151 GPU"]
fn decode_small_matches_oracle_gpu() {
    let mut gpu = Gpu::init_with_device(0).expect("open gfx1151 GPU 0");
    let (fixture, weights, mut state) = load_small(&mut gpu, "matches", 64);
    let oracle_weights = fixture.oracle_weights();
    let mut oracle = OracleState::new(&fixture.config);
    let mut first = Vec::new();
    for (pos, &token) in TOKENS.iter().enumerate() {
        let got = decode_step(&fixture.config, &weights, &mut state, &mut gpu, token, pos)
            .expect("GPU decode step");
        let reference = forward_step(&fixture.config, &oracle_weights, &mut oracle, token)
            .expect("oracle step");
        assert_logits_close(pos, &got, &reference.logits);
        first.push(got);
    }

    state.reset(&mut gpu).expect("reset GPU state");
    let mut oracle = OracleState::new(&fixture.config);
    for (pos, &token) in TOKENS.iter().enumerate() {
        let got = decode_step(&fixture.config, &weights, &mut state, &mut gpu, token, pos)
            .expect("GPU decode after reset");
        assert_bitwise(pos, &got, &first[pos]);
        let reference = forward_step(&fixture.config, &oracle_weights, &mut oracle, token)
            .expect("oracle step after reset");
        assert_logits_close(pos, &got, &reference.logits);
    }

    state.reset(&mut gpu).expect("reset GPU state");
    let wrong = decode_step(
        &fixture.config,
        &weights,
        &mut state,
        &mut gpu,
        TOKENS[0],
        1,
    )
    .expect_err("wrong position must be refused");
    assert!(
        !wrong.is_empty(),
        "wrong-position error must be descriptive"
    );
    let mut oracle = OracleState::new(&fixture.config);
    let got = decode_step(
        &fixture.config,
        &weights,
        &mut state,
        &mut gpu,
        TOKENS[0],
        0,
    )
    .expect("right position after refused call");
    let reference = forward_step(&fixture.config, &oracle_weights, &mut oracle, TOKENS[0])
        .expect("oracle step after refused call");
    assert_logits_close(6, &got, &reference.logits);

    weights.free_gpu(&mut gpu);
    state.free_gpu(&mut gpu);
}

#[test]
#[ignore = "requires a gfx1151 GPU"]
fn decode_without_head_gpu() {
    let mut gpu = Gpu::init_with_device(0).expect("open gfx1151 GPU 0");
    let (fixture, weights, mut state) = load_small(&mut gpu, "without-head", 64);
    let mut expected = Vec::new();
    for (pos, &token) in TOKENS.iter().enumerate() {
        expected = decode_step(&fixture.config, &weights, &mut state, &mut gpu, token, pos)
            .expect("full GPU run");
    }

    state.reset(&mut gpu).expect("reset GPU state");
    for (pos, &token) in TOKENS.iter().take(5).enumerate() {
        decode_device(
            &fixture.config,
            &weights,
            &mut state,
            &mut gpu,
            token,
            pos,
            false,
        )
        .expect("GPU decode without head");
    }
    let got = decode_step(
        &fixture.config,
        &weights,
        &mut state,
        &mut gpu,
        TOKENS[5],
        5,
    )
    .expect("GPU decode with head");
    assert_bitwise(5, &got, &expected);

    weights.free_gpu(&mut gpu);
    state.free_gpu(&mut gpu);
}

#[test]
#[ignore = "requires a gfx1151 GPU"]
fn refused_calls_change_nothing_gpu() {
    let mut gpu = Gpu::init_with_device(0).expect("open gfx1151 GPU 0");
    let (fixture, weights, mut state) = load_small(&mut gpu, "refused", 4);
    let oracle_weights = fixture.oracle_weights();
    let mut oracle = OracleState::new(&fixture.config);

    let got = decode_step(
        &fixture.config,
        &weights,
        &mut state,
        &mut gpu,
        TOKENS[0],
        0,
    )
    .expect("first valid GPU step");
    let reference = forward_step(&fixture.config, &oracle_weights, &mut oracle, TOKENS[0])
        .expect("first oracle step");
    assert_logits_close(0, &got, &reference.logits);

    let before = (state.position, state.poisoned);
    let err = decode_step(
        &fixture.config,
        &weights,
        &mut state,
        &mut gpu,
        fixture.config.vocab_size as u32,
        before.0,
    )
    .expect_err("vocabulary-sized token must be refused");
    assert!(!err.is_empty(), "token error must be descriptive");
    assert_eq!(
        (state.position, state.poisoned),
        before,
        "token refusal changed state"
    );

    let err = decode_step(
        &fixture.config,
        &weights,
        &mut state,
        &mut gpu,
        TOKENS[0],
        before.0 + 1,
    )
    .expect_err("wrong position must be refused");
    assert!(!err.is_empty(), "position error must be descriptive");
    assert_eq!(
        (state.position, state.poisoned),
        before,
        "position refusal changed state"
    );

    let got = decode_step(
        &fixture.config,
        &weights,
        &mut state,
        &mut gpu,
        TOKENS[1],
        1,
    )
    .expect("valid step after refused calls");
    let reference = forward_step(&fixture.config, &oracle_weights, &mut oracle, TOKENS[1])
        .expect("oracle step after refused calls");
    assert_logits_close(1, &got, &reference.logits);

    for (pos, &token) in TOKENS.iter().enumerate().take(4).skip(2) {
        decode_step(&fixture.config, &weights, &mut state, &mut gpu, token, pos)
            .expect("fill four-position state");
    }
    assert_eq!(state.position, 4, "four tokens must advance the position");
    let before = (state.position, state.poisoned);
    let max_ctx = state.max_ctx;
    let err = decode_step(
        &fixture.config,
        &weights,
        &mut state,
        &mut gpu,
        TOKENS[0],
        max_ctx,
    )
    .expect_err("position beyond max_ctx must be refused");
    assert!(
        err.contains("max_ctx"),
        "max_ctx error must name max_ctx: {err}"
    );
    assert_eq!(
        (state.position, state.poisoned),
        before,
        "max_ctx refusal changed state"
    );

    weights.free_gpu(&mut gpu);
    state.free_gpu(&mut gpu);
}

#[test]
#[ignore = "requires a gfx1151 GPU"]
fn poisoned_state_needs_reset_gpu() {
    let mut gpu = Gpu::init_with_device(0).expect("open gfx1151 GPU 0");
    let (fixture, weights, mut state) = load_small(&mut gpu, "poisoned", 64);
    state.poisoned = true;
    let err = decode_step(
        &fixture.config,
        &weights,
        &mut state,
        &mut gpu,
        TOKENS[0],
        0,
    )
    .expect_err("poisoned state must be refused");
    assert!(
        err.contains("poisoned"),
        "poisoned error must say poisoned: {err}"
    );

    state.reset(&mut gpu).expect("reset poisoned state");
    assert!(!state.poisoned, "reset must clear poisoned");
    let got = decode_step(
        &fixture.config,
        &weights,
        &mut state,
        &mut gpu,
        TOKENS[0],
        0,
    )
    .expect("decode after reset");
    let oracle_weights = fixture.oracle_weights();
    let mut oracle = OracleState::new(&fixture.config);
    let reference = forward_step(&fixture.config, &oracle_weights, &mut oracle, TOKENS[0])
        .expect("oracle step after reset");
    assert_logits_close(0, &got, &reference.logits);

    weights.free_gpu(&mut gpu);
    state.free_gpu(&mut gpu);
}

#[test]
#[ignore = "requires a gfx1151 GPU"]
fn free_returns_memory_gpu() {
    let mut gpu = Gpu::init_with_device(0).expect("open gfx1151 GPU 0");
    let mut first: Option<Vec<Vec<f32>>> = None;
    for round in 0..2 {
        let tag = format!("free-{round}");
        let (fixture, weights, mut state) = load_small(&mut gpu, &tag, 64);
        let mut logits = Vec::new();
        for (pos, &token) in TOKENS.iter().take(3).enumerate() {
            logits.push(
                decode_step(&fixture.config, &weights, &mut state, &mut gpu, token, pos)
                    .expect("GPU step before free"),
            );
        }
        if let Some(previous) = &first {
            for pos in 0..3 {
                assert_bitwise(pos, &logits[pos], &previous[pos]);
            }
        } else {
            first = Some(logits);
        }
        weights.free_gpu(&mut gpu);
        state.free_gpu(&mut gpu);
    }
}

#[test]
#[ignore = "requires a gfx1151 GPU and the 53.125 GiB Nano HFQ"]
fn nano_decode_smoke_gpu() {
    let path = std::env::var("HIPFIRE_NEMOCHONK_HFQ")
        .expect("set HIPFIRE_NEMOCHONK_HFQ to the Nano HFQ path");
    let mut gpu = Gpu::init_with_device(0).expect("open gfx1151 GPU 0");
    let mut ctx = LoadCtx {
        path: &path,
        max_seq: 2048,
        sequence: None,
        deepseek4_compute_placement: Default::default(),
        deepseek4_experts_per_token: None,
        draft_path: None,
        kv_mode_override: None,
        kv_k_override: None,
        kv_v_override: None,
        kv_backend: KvBackend::Legacy,
        kv_adaptive_override: None,
        state_quant_override: None,
        qwen_default_q8: false,
        vision_path: None,
        mtp_path: None,
        vision_mode: "auto".to_string(),
        pp: 1,
        pp_layer_counts: None,
        admitted_mesh: None,
        band_placement: None,
        spec: SpecLoadCfg::default(),
        gpu: &mut gpu,
        gemma4_drafter_path: None,
        gemma4_draft_len: 3,
        xdna: None,
        batch_request: Default::default(),
        ep_ar_wire: Default::default(),
    };
    let src = ModelSource::from_path(&path).expect("Nano HFQ source");
    let mut bundle = load_nemochonk_bundle(src, &mut ctx).expect("load Nano bundle");
    drop(ctx);
    assert_eq!(bundle.config.vocab_size, 262_144);

    for (pos, token) in [1u32, 4380, 1307].into_iter().enumerate() {
        let logits = decode_step(
            &bundle.config,
            &bundle.weights,
            &mut bundle.state,
            &mut gpu,
            token,
            pos,
        )
        .expect("Nano GPU decode step");
        assert_eq!(logits.len(), 262_144, "Nano step {pos}: logit count");
        if let Some((i, &v)) = logits.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            panic!("Nano step {pos}: non-finite logit at {i}: {v}");
        }
        let (greedy, logit) = logits
            .iter()
            .enumerate()
            .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
            .map(|(i, &v)| (i, v))
            .expect("Nano vocabulary nonempty");
        eprintln!("Nano step {pos}: greedy token {greedy}, logit {logit}");
    }

    bundle.weights.free_gpu(&mut gpu);
    bundle.state.free_gpu(&mut gpu);
}

#[test]
#[ignore = "requires a gfx1151 GPU"]
fn sparse_decode_matches_oracle_gpu() {
    let mut gpu = Gpu::init_with_device(0).expect("open gfx1151 GPU 0");
    let topk = 16;
    let (fixture, weights, mut state) =
        load_indexed_small_topk(&mut gpu, "sparse-decode", topk, 128);
    let cfg = &fixture.config;
    let tokens = random_tokens(60, cfg.vocab_size, 0x51a7_e001);
    let oracle_weights = fixture.oracle_weights();
    let mut oracle = OracleState::new(cfg);

    for (pos, &token) in tokens.iter().enumerate() {
        let got_logits = decode_step(cfg, &weights, &mut state, &mut gpu, token, pos)
            .expect("GPU sparse decode step");
        let got_hidden = gpu
            .download_f32(&state.scratch.x.sub_offset(0, cfg.dim))
            .expect("download GPU hidden state");
        let reference = forward_step(cfg, &oracle_weights, &mut oracle, token)
            .expect("oracle sparse decode step");
        assert_vector_close(pos, "hidden", &got_hidden, &reference.hidden);
        assert_logits_close(pos, &got_logits, &reference.logits);
    }
    assert_eq!(state.position, 60);
    assert!(state.position > topk);

    weights.free_gpu(&mut gpu);
    state.free_gpu(&mut gpu);
}

#[test]
#[ignore = "requires a gfx1151 GPU"]
fn sparse_prefill_matches_oracle_gpu() {
    let mut gpu = Gpu::init_with_device(0).expect("open gfx1151 GPU 0");
    let topk = 16;
    let (fixture, weights, mut state) =
        load_indexed_small_topk(&mut gpu, "sparse-prefill", topk, 128);
    let cfg = &fixture.config;
    let vocab = cfg.vocab_size;
    let tokens = random_tokens(65, vocab, 0x51a7_e002);
    let oracle_weights = fixture.oracle_weights();
    let mut oracle = OracleState::new(cfg);
    let mut references = Vec::with_capacity(tokens.len());
    for &token in &tokens {
        references.push(
            forward_step(cfg, &oracle_weights, &mut oracle, token)
                .expect("oracle sparse prefill step"),
        );
    }

    let mut base = 0usize;
    while base < 60 {
        let rows = prompt_rows_at(cfg, base, 60, state.max_ctx, state.has_index)
            .expect("engine prompt schedule");
        let chunk = &tokens[base..base + rows];
        let got_logits = prefill_chunk(cfg, &weights, &mut state, &mut gpu, chunk, base, true)
            .expect("GPU sparse prefill chunk");
        assert_eq!(got_logits.len(), rows * vocab);
        let got_hidden = gpu
            .download_f32(&state.scratch.x.sub_offset(0, rows * cfg.dim))
            .expect("download prefill hidden rows");
        for row in 0..rows {
            let pos = base + row;
            assert_vector_close(
                pos,
                "prefill hidden",
                &got_hidden[row * cfg.dim..(row + 1) * cfg.dim],
                &references[pos].hidden,
            );
            assert_logits_close(
                pos,
                &got_logits[row * vocab..(row + 1) * vocab],
                &references[pos].logits,
            );
        }
        base += rows;
    }
    assert_eq!(base, 60);

    for pos in 60..65 {
        let token = tokens[pos];
        let got_logits = decode_step(cfg, &weights, &mut state, &mut gpu, token, pos)
            .expect("GPU sparse decode after prefill");
        let got_hidden = gpu
            .download_f32(&state.scratch.x.sub_offset(0, cfg.dim))
            .expect("download sparse decode hidden");
        assert_vector_close(
            pos,
            "post-prefill hidden",
            &got_hidden,
            &references[pos].hidden,
        );
        assert_logits_close(pos, &got_logits, &references[pos].logits);
    }
    assert_eq!(state.position, 65);

    weights.free_gpu(&mut gpu);
    state.free_gpu(&mut gpu);
}

#[test]
#[ignore = "requires a gfx1151 GPU"]
fn sparse_chunk_beyond_topk_matches_oracle_gpu() {
    let mut gpu = Gpu::init_with_device(0).expect("open gfx1151 GPU 0");
    let topk = 16;
    let max_ctx = topk + PROMPT_CHUNK_ROWS;
    let (fixture, weights, mut state) =
        load_indexed_small_topk(&mut gpu, "sparse-chunk", topk, max_ctx);
    let cfg = &fixture.config;
    let vocab = cfg.vocab_size;
    let tokens = random_tokens(max_ctx, vocab, 0x51a7_e003);
    let oracle_weights = fixture.oracle_weights();
    let mut oracle = OracleState::new(cfg);
    let mut references = Vec::with_capacity(tokens.len());
    for &token in &tokens {
        references.push(
            forward_step(cfg, &oracle_weights, &mut oracle, token)
                .expect("oracle sparse chunk step"),
        );
    }

    prefill_chunk(
        cfg,
        &weights,
        &mut state,
        &mut gpu,
        &tokens[..topk],
        0,
        false,
    )
    .expect("dense prefix prefill");
    assert_eq!(state.position, topk);
    let chunk = &tokens[topk..topk + PROMPT_CHUNK_ROWS];
    let got_logits = prefill_chunk(cfg, &weights, &mut state, &mut gpu, chunk, topk, true)
        .expect("sparse chunk");
    assert_eq!(got_logits.len(), PROMPT_CHUNK_ROWS * vocab);
    let got_hidden = gpu
        .download_f32(&state.scratch.x.sub_offset(0, PROMPT_CHUNK_ROWS * cfg.dim))
        .expect("download sparse hidden");
    for row in 0..PROMPT_CHUNK_ROWS {
        let pos = topk + row;
        assert_vector_close(
            pos,
            "sparse chunk hidden",
            &got_hidden[row * cfg.dim..(row + 1) * cfg.dim],
            &references[pos].hidden,
        );
        assert_logits_close(
            pos,
            &got_logits[row * vocab..(row + 1) * vocab],
            &references[pos].logits,
        );
    }
    assert_eq!(state.position, topk + PROMPT_CHUNK_ROWS);

    weights.free_gpu(&mut gpu);
    state.free_gpu(&mut gpu);
}

#[test]
#[ignore = "requires a gfx1151 GPU"]
fn sparse_reset_matches_fresh_state_gpu() {
    let mut gpu = Gpu::init_with_device(0).expect("open gfx1151 GPU 0");
    let topk = 16;
    let (fixture, weights, mut state) =
        load_indexed_small_topk(&mut gpu, "sparse-reset", topk, 128);
    let cfg = &fixture.config;
    let first = random_tokens(48, cfg.vocab_size, 0x51a7_e004);
    let second = random_tokens(40, cfg.vocab_size, 0x51a7_e005);

    for (pos, &token) in first.iter().enumerate() {
        decode_step(cfg, &weights, &mut state, &mut gpu, token, pos)
            .expect("first-sequence decode");
    }
    state.reset(&mut gpu).expect("reset indexed state");
    assert_eq!(state.position, 0);

    let oracle_weights = fixture.oracle_weights();
    let mut oracle = OracleState::new(cfg);
    let mut reference = Vec::with_capacity(second.len());
    for &token in &second {
        reference.push(
            forward_step(cfg, &oracle_weights, &mut oracle, token).expect("second-sequence oracle"),
        );
    }

    let mut reset_logits = Vec::with_capacity(second.len());
    let mut reset_hidden = Vec::with_capacity(second.len());
    for (pos, &token) in second.iter().enumerate() {
        let logits = decode_step(cfg, &weights, &mut state, &mut gpu, token, pos)
            .expect("second-sequence decode on reset state");
        let hidden = gpu
            .download_f32(&state.scratch.x.sub_offset(0, cfg.dim))
            .expect("download reset-hidden");
        assert_vector_close(pos, "reset hidden", &hidden, &reference[pos].hidden);
        assert_logits_close(pos, &logits, &reference[pos].logits);
        reset_logits.push(logits);
        reset_hidden.push(hidden);
    }

    let mut fresh =
        NemochonkState::new(&mut gpu, cfg, 128, weights.has_index()).expect("fresh indexed state");
    for (pos, &token) in second.iter().enumerate() {
        let logits = decode_step(cfg, &weights, &mut fresh, &mut gpu, token, pos)
            .expect("second-sequence decode on fresh state");
        let hidden = gpu
            .download_f32(&fresh.scratch.x.sub_offset(0, cfg.dim))
            .expect("download fresh-hidden");
        assert_vector_bits_equal(
            &format!("reset-vs-fresh hidden {pos}"),
            &reset_hidden[pos],
            &hidden,
        );
        assert_vector_bits_equal(
            &format!("reset-vs-fresh logits {pos}"),
            &reset_logits[pos],
            &logits,
        );
    }

    fresh.free_gpu(&mut gpu);
    weights.free_gpu(&mut gpu);
    state.free_gpu(&mut gpu);
}

#[test]
#[ignore = "requires a gfx1151 GPU"]
fn unindexed_state_serves_indexed_model_below_topk_gpu() {
    let mut gpu = Gpu::init_with_device(0).expect("open gfx1151 GPU 0");
    let topk = 16;
    let (fixture, weights, mut indexed) =
        load_indexed_small_topk(&mut gpu, "unindexed-state", topk, 128);
    indexed.free_gpu(&mut gpu);
    let cfg = &fixture.config;
    let mut state = NemochonkState::new(&mut gpu, cfg, topk, false).expect("unindexed state");
    let tokens = random_tokens(topk, cfg.vocab_size, 0x51a7_e006);
    let oracle_weights = fixture.oracle_weights();
    let mut oracle = OracleState::new(cfg);

    for (pos, &token) in tokens.iter().enumerate() {
        let got_logits = decode_step(cfg, &weights, &mut state, &mut gpu, token, pos)
            .expect("dense decode of an indexed model on an unindexed state");
        let reference =
            forward_step(cfg, &oracle_weights, &mut oracle, token).expect("oracle dense step");
        assert_logits_close(pos, &got_logits, &reference.logits);
    }
    decode_step(cfg, &weights, &mut state, &mut gpu, 1, topk)
        .expect_err("an unindexed state must stop at dsa.topk");
    assert_eq!(state.position, topk);

    weights.free_gpu(&mut gpu);
    state.free_gpu(&mut gpu);
}

#[test]
#[ignore = "requires a gfx1151 GPU"]
fn unindexed_model_stops_at_topk_gpu() {
    let mut gpu = Gpu::init_with_device(0).expect("open gfx1151 GPU 0");
    let topk = 16;
    let fixture = SmallModelFile::new_with_topk("unindexed-topk", topk);
    let mut hfq = HfqFile::open(&fixture.path).expect("open unindexed small HFQ for GPU");
    let weights = NemochonkWeights::load(&mut hfq, &fixture.config, &mut gpu)
        .expect("load unindexed weights");
    assert!(
        !weights.has_index(),
        "unindexed fixture must not load index weights"
    );
    let cfg = &fixture.config;
    let mut state = NemochonkState::new(&mut gpu, cfg, 64, weights.has_index())
        .expect("allocate unindexed state");
    assert!(!state.has_index);
    assert_eq!(
        state.max_ctx, topk,
        "unindexed state must stay capped at dsa.topk"
    );

    for pos in 0..topk {
        let token = ((pos * 7 + 3) % cfg.vocab_size) as u32;
        decode_step(cfg, &weights, &mut state, &mut gpu, token, pos)
            .expect("dense decode below unindexed topk");
    }
    assert_eq!(state.position, topk);
    let err = decode_step(cfg, &weights, &mut state, &mut gpu, 1, topk)
        .expect_err("position dsa.topk must be refused without index");
    assert!(
        err.contains("dsa.topk") && err.contains(&topk.to_string()),
        "unindexed topk refusal must name dsa.topk and the cap: {err}"
    );
    assert_eq!(state.position, topk);

    weights.free_gpu(&mut gpu);
    state.free_gpu(&mut gpu);
}
