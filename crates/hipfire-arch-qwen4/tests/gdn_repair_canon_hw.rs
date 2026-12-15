// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! An unarmed multi-row target forward (what a native-MTP terminal repair and a
//! restore+replay of a consumed prefix run) is the same arithmetic as an armed verify
//! of the same rows, on a Q8-family GDN state.
//!
//! `#[ignore]`d: it needs one real HIP GPU and the 35B-A3B artifact named by
//! `HIPFIRE_MTP_IDENTITY_MODEL`; it fails (never skips) without either. Build with
//! `--features lab,reference-parity` and run inside a fabric hold:
//!
//! ```text
//! HIPFIRE_MTP_IDENTITY_MODEL=$M HIPFIRE_GDN_TEST_STATE_QUANT=q8|fp32 \
//!   gdn_repair_canon_hw --ignored --nocapture --test-threads=1 --exact grouped_unarmed_and_repair
//! ```
//!
//! The reference holds the block shape and the MoE route fixed and changes only whether
//! the verify capture is armed: an armed n-row verify kept whole is what an unarmed n-row
//! replay must reproduce.
//!
//! - Unarmed rows: for n = 2..=5, the n rows of an unarmed forward over a greedy block
//!   equal the rows of an armed n-row verify of the same block bitwise, and the two AR
//!   forwards after each equal as well (that pins the GDN state the forward left).
//! - Terminal repair: for n = 1..=4, the repair of a greedy window at its first n rows
//!   leaves a state whose next two AR forwards equal those after an armed grouped verify
//!   of the replayed block kept whole.

use hipfire_arch_qwen4::bundle::Qwen4Bundle;
use hipfire_arch_qwen4::mtp_spec::Qwen4MtpDrafter;
use hipfire_arch_qwen4::wide_verify_oracle as oracle;
use hipfire_arch_qwen4::{GdnStateFormat, Qwen4KvBackend};
use hipfire_loader::{load_qwen4_rank, Qwen4RankShared, Qwen4SessionSeed};
use hipfire_runtime::hfq::HfqFile;
use hipfire_runtime::loader_api::{ModelSource, SpecLoadCfg};
use hipfire_runtime::spec::{MtpDrafter, SpecRequestConfig, SpecScratch, SpecTarget};
use hipfire_runtime::tokenizer::Tokenizer;
use rdna_compute::{DType, Gpu, GpuTensor};
use std::path::Path;

const MODEL_ENV: &str = "HIPFIRE_MTP_IDENTITY_MODEL";
const STATE_ENV: &str = "HIPFIRE_GDN_TEST_STATE_QUANT";
const MAX_SEQ: usize = 8192;
const MAX_K: usize = 7;
const MAX_ROWS: usize = MAX_K + 1;
/// A token id no model output equals.
const NO_EOS: u32 = 4_000_000_000;

/// A 36-token prose prompt.
const PROMPT: &str = "Every morning the old man walked down to the river, carrying a small \
wooden stool and a thermos of tea, and sat for an hour watching the water move past the stones.";

fn state_request() -> (&'static str, GdnStateFormat) {
    match std::env::var(STATE_ENV).as_deref() {
        Ok("fp32") => ("f32", GdnStateFormat::F32),
        Ok("q8") | Err(_) => ("q8", GdnStateFormat::Q8),
        Ok(other) => panic!("{STATE_ENV}={other:?} is not accepted here (q8 or fp32)"),
    }
}

fn load(model: &str, state_quant: &str) -> (Qwen4Bundle, Gpu, Tokenizer) {
    let tokenizer = {
        let hfq = HfqFile::open(Path::new(model)).expect("open model");
        Tokenizer::from_hfq_metadata(&hfq.metadata_json).expect("tokenizer")
    };
    hipfire_loader::prepare_host_memory_for(Path::new(model));
    let mut gpu = Gpu::init().expect("GPU");
    let mut source = ModelSource::from_path(model).expect("model source");
    hipfire_loader::admission::resolve_qwen4_ple_rows(&mut source, model, &gpu.arch)
        .expect("PLE rows");
    let backend = Qwen4KvBackend::automatic(&gpu);
    let vmm_granularity = match backend {
        Qwen4KvBackend::Vmm => gpu.vmm_recommended_granularity().expect("VMM granularity"),
        Qwen4KvBackend::Legacy => 1,
    };
    let shared = Qwen4RankShared {
        batch: Default::default(),
        path: model.to_string(),
        max_seq: MAX_SEQ,
        sequence: None,
        vision_reserve_bytes: 0,
        backend,
        vmm_granularity,
        kv_mode: hipfire_runtime::config::get().kv_mode.clone(),
        state_quant: Some(state_quant.to_string()),
        spec: SpecLoadCfg::default(),
        native_mtp: true,
        max_k: MAX_K,
    };
    let session = Qwen4SessionSeed {
        tokenizer: &tokenizer,
        chat_template: None,
    };
    let loaded =
        load_qwen4_rank(&mut gpu, None, &shared, None, Some(session), source).expect("load");
    assert!(
        loaded.native_mtp,
        "the product load declined the native MTP head"
    );
    (loaded.bundle, gpu, tokenizer)
}

fn greedy_request() -> SpecRequestConfig {
    SpecRequestConfig {
        temp: 0.0,
        rng_seed: 1,
        stop_sequences: true,
        ..SpecRequestConfig::default()
    }
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn floats(bits: &[u32]) -> Vec<f32> {
    bits.iter().map(|b| f32::from_bits(*b)).collect()
}

fn argmax(row: &[f32]) -> u32 {
    let mut best = 0;
    for (i, v) in row.iter().enumerate() {
        if *v > row[best] {
            best = i;
        }
    }
    best as u32
}

/// Number of words at which two bit rows differ.
fn word_diffs(a: &[u32], b: &[u32]) -> usize {
    assert_eq!(a.len(), b.len(), "compared rows differ in length");
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

/// `max_abs=<largest logit difference> argmax_equal=<same top-1>` of two logits rows.
fn logit_gap(a: &[u32], b: &[u32]) -> String {
    let (fa, fb) = (floats(a), floats(b));
    let max_abs = fa
        .iter()
        .zip(&fb)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    format!(
        "max_abs={max_abs:.4} argmax_equal={}",
        argmax(&fa) == argmax(&fb)
    )
}

struct Rig {
    bundle: Qwen4Bundle,
    gpu: Gpu,
    drafter: Qwen4MtpDrafter,
    scratch: Box<dyn SpecScratch>,
    logits: GpuTensor,
    vocab: usize,
    prefix: Vec<u32>,
    failures: Vec<String>,
}

fn rig() -> Rig {
    let model = std::env::var(MODEL_ENV)
        .unwrap_or_else(|_| panic!("{MODEL_ENV} must name the 35B-A3B artifact"));
    let (state_quant, want_gdn) = state_request();
    let (mut bundle, mut gpu, tokenizer) = load(&model, state_quant);
    assert_eq!(
        bundle.state_format().gdn,
        want_gdn,
        "{STATE_ENV} resolved to another GDN state format"
    );
    oracle::dev_arm_row_capture(&mut bundle, &mut gpu, MAX_ROWS).expect("arm the row capture");
    let chunk = bundle.spec_chunk_rows().expect("chunk rows").max(MAX_ROWS);
    let scratch = SpecTarget::new_spec_scratch(&mut bundle, &mut gpu, chunk).expect("scratch");
    let vocab = bundle.config.vocab_size;
    let logits = gpu.zeros(&[vocab], DType::F32).expect("logits tensor");
    let prefix = tokenizer.encode(PROMPT);
    assert_eq!(prefix.len(), 36, "the fixture is a 36-token prompt");
    println!(
        "SETUP arch={} gdn={:?} ring_rows={} vocab={vocab}",
        gpu.arch,
        bundle.state_format().gdn,
        oracle::dev_row_capture_rows(&bundle),
    );
    Rig {
        bundle,
        gpu,
        drafter: Qwen4MtpDrafter::new(MAX_K, MAX_SEQ, None),
        scratch,
        logits,
        vocab,
        prefix,
        failures: Vec::new(),
    }
}

impl Rig {
    fn fail(&mut self, line: String) {
        println!("FAIL {line}");
        self.failures.push(line);
    }

    /// Fresh target and head state at the prefix, through the drafter's production prefill;
    /// returns the first token.
    fn prefill(&mut self) -> u32 {
        MtpDrafter::configure_request(&mut self.drafter, greedy_request());
        let prefix = self.prefix.clone();
        self.drafter
            .mtp_prefill(
                &mut self.gpu,
                &mut self.bundle,
                &prefix,
                &prefix,
                0,
                false,
                &|| false,
            )
            .and_then(|outcome| outcome.into_first_token())
            .expect("MTP prefill")
    }

    fn position(&self) -> usize {
        oracle::dev_position(&self.bundle)
    }

    /// One AR forward of `token` through the production object: the logits row as raw bits.
    fn ar_step(&mut self, token: u32) -> Vec<u32> {
        self.bundle
            .forward_token(&mut self.gpu, token, &self.logits, None)
            .expect("forward_token");
        bits(
            &self
                .gpu
                .download_f32(&self.logits)
                .expect("download logits"),
        )
    }

    /// The next two one-row AR forwards from `pending`: its logits and its greedy successor's.
    fn next_two(&mut self, pending: u32) -> (Vec<u32>, Vec<u32>) {
        let first = self.ar_step(pending);
        let successor = argmax(&floats(&first));
        let second = self.ar_step(successor);
        (first, second)
    }

    /// The greedy teacher-forced AR chain of `len` consumed tokens, `[seed, argmax, ...]`.
    fn ar_greedy_tokens(&mut self, len: usize) -> Vec<u32> {
        let mut tokens = vec![self.prefill()];
        for i in 0..len - 1 {
            let logits = self.ar_step(tokens[i]);
            tokens.push(argmax(&floats(&logits)));
        }
        tokens
    }

    /// An armed n-row verify of `block` kept whole at the live prefill: the rows' logits and the
    /// two AR forwards after it, from `pending` (default: the last row's argmax).
    fn armed_reference(
        &mut self,
        block: &[u32],
        pending: Option<u32>,
    ) -> (Vec<u32>, Vec<u32>, Vec<u32>, u32) {
        self.prefill();
        let position = self.position();
        assert!(
            oracle::dev_would_arm(&self.bundle, block.len()),
            "the {}-row reference verify does not arm the row capture",
            block.len()
        );
        let logits = SpecTarget::verify_block_logits(
            &mut self.bundle,
            &mut self.gpu,
            block,
            position,
            self.scratch.as_mut(),
            None,
        )
        .expect("armed verify");
        SpecTarget::commit_prefix(
            &mut self.bundle,
            &mut self.gpu,
            block,
            block.len() - 1,
            position,
            self.scratch.as_mut(),
        )
        .expect("commit whole window");
        let last = &logits[(block.len() - 1) * self.vocab..];
        let pending = pending.unwrap_or_else(|| argmax(last));
        let (a1, a2) = self.next_two(pending);
        (bits(&logits), a1, a2, pending)
    }

    /// An unarmed multi-row forward equals the armed one over the same block (rows and the AR
    /// forwards after it).
    fn unarmed_vs_armed(&mut self) {
        let tokens = self.ar_greedy_tokens(MAX_ROWS);
        for rows in 2..=5usize {
            let block = tokens[..rows].to_vec();
            let (armed_logits, armed1, armed2, pending) = self.armed_reference(&block, None);
            self.prefill();
            let (_, logits) =
                match oracle::dev_unarmed_rows(&mut self.bundle, &mut self.gpu, &block) {
                    Ok(ok) => ok,
                    Err(why) => {
                        self.fail(format!("unarmed R={rows}: {why}"));
                        continue;
                    }
                };
            let got = bits(&logits);
            let per_row: Vec<usize> = (0..rows)
                .map(|r| {
                    word_diffs(
                        &got[r * self.vocab..(r + 1) * self.vocab],
                        &armed_logits[r * self.vocab..(r + 1) * self.vocab],
                    )
                })
                .collect();
            let (u1, u2) = self.next_two(pending);
            let (d1, d2) = (word_diffs(&u1, &armed1), word_diffs(&u2, &armed2));
            let gaps: Vec<String> = (1..rows)
                .map(|r| {
                    logit_gap(
                        &got[r * self.vocab..(r + 1) * self.vocab],
                        &armed_logits[r * self.vocab..(r + 1) * self.vocab],
                    )
                })
                .collect();
            println!(
                "UNARMED_VS_ARMED R={rows} rows_bad_words={per_row:?} next1_bad_words={d1} next2_bad_words={d2} row_gaps(1..)={gaps:?}"
            );
            if per_row.iter().sum::<usize>() != 0 || d1 != 0 || d2 != 0 {
                self.fail(format!(
                    "unarmed R={rows}: differs from the armed verify (rows {per_row:?}, next {d1}/{d2})"
                ));
            }
        }
    }

    /// A greedy full-keep window, terminal repair of its first n rows; the AR forwards after it
    /// equal those after an armed verify of the replayed block kept whole.
    fn terminal_repair(&mut self) {
        for n_rows in 1..=4usize {
            let seed0 = self.prefill();
            let position = self.position();
            self.drafter
                .lab_force_window_drafts(Some(3))
                .expect("force window drafts");
            self.drafter.lab_force_window_accept(Some(3));
            let window = match self.drafter.mtp_step(
                &mut self.gpu,
                &mut self.bundle,
                position,
                seed0,
                &[seed0],
                3,
                NO_EOS,
                None,
            ) {
                Ok(window) => window.committed,
                Err(why) => {
                    self.fail(format!("repair n={n_rows}: window failed: {why}"));
                    continue;
                }
            };
            if n_rows > window.len() {
                self.fail(format!(
                    "repair n={n_rows}: window committed {} tokens",
                    window.len()
                ));
                continue;
            }
            let repaired = self.drafter.mtp_repair_terminal_prefix(
                &mut self.gpu,
                &mut self.bundle,
                position,
                seed0,
                &window[..n_rows],
            );
            if !matches!(repaired, Ok(true)) {
                self.fail(format!(
                    "repair n={n_rows}: terminal repair returned {repaired:?}"
                ));
                continue;
            }
            let pending = window[n_rows - 1];
            let (r1, r2) = self.next_two(pending);
            let mut block = vec![seed0];
            block.extend_from_slice(&window[..n_rows - 1]);
            // The reference is an armed verify of the replayed block (n = 1: the AR forward).
            let (e1, e2) = if n_rows == 1 {
                self.prefill();
                self.ar_step(seed0);
                self.next_two(pending)
            } else {
                let (_, e1, e2, _) = self.armed_reference(&block, Some(pending));
                (e1, e2)
            };
            let (d1, d2) = (word_diffs(&r1, &e1), word_diffs(&r2, &e2));
            println!(
                "TERMINAL_REPAIR n={n_rows} window={window:?} next1_bad_words={d1} next2_bad_words={d2} next1_gap[{}]",
                logit_gap(&r1, &e1)
            );
            if d1 != 0 || d2 != 0 {
                self.fail(format!(
                    "terminal repair n={n_rows}: next logits differ from the armed verify kept whole ({d1}/{d2} words)"
                ));
            }
        }
    }

    fn finish(mut self) {
        let failures = std::mem::take(&mut self.failures);
        let Rig {
            bundle,
            mut gpu,
            logits,
            ..
        } = self;
        let _ = gpu.free_tensor(logits);
        let _ = bundle.free_gpu(&mut gpu);
        assert!(
            failures.is_empty(),
            "{} failures, first: {:#?}",
            failures.len(),
            &failures[..failures.len().min(12)]
        );
    }
}

#[test]
#[ignore = "needs a HIP GPU and the 35B-A3B artifact, inside a fabric hold"]
fn grouped_unarmed_and_repair() {
    let mut rig = rig();
    rig.unarmed_vs_armed();
    rig.terminal_repair();
    rig.finish();
}
