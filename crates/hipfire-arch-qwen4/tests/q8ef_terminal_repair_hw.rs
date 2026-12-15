// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Terminal repair of a sampled native-MTP window on an error-feedback (`q8_ef`)
//! GDN state: a stop sequence ends the turn inside the last committed window,
//! and the repaired state must be the state the per-token chain would hold.
//!
//! `#[ignore]`d: it needs one real HIP GPU and the published
//! `qwen4-35b-a3b.mq4-xts` artifact named by `HIPFIRE_MTP_IDENTITY_MODEL`; it
//! fails (never skips) without either. Build with `--features lab,reference-parity`
//! and run inside a fabric hold:
//!
//! ```text
//! HIPFIRE_MTP_IDENTITY_MODEL=$M fabric-run.sh ... -- q8ef_terminal_repair_hw \
//!   --ignored --nocapture --test-threads=1
//! ```
//!
//! The product keeps sampled verification closed for `q8_ef`; the tests build
//! the drafter directly (`with_sampled_allowed(true)`) and configure a sampled
//! request on it.
//!
//! ## Batched windows (`terminal_repair_batched_q8_ef`)
//!
//! For every verify width `R` in 2..=8, every kept length `kept` in `1..=R`
//! (full keep at `kept == R`, partial keep below it) and both ring halves, one
//! forced window (`lab_force_window_drafts(R - 1)`, `lab_force_window_accept(kept
//! - 1)`) is run and a terminal stop is repaired at every consumed length
//! `n` in `1..=kept` (strict prefixes `n < kept`, plus the full window). The
//! binding twin of a stop at `n` is the same window committed at exactly `n`
//! rows by its own partial keep (same entry state, same drafts, same verify).
//! That is the AR chain's state for the GDN rows by the B0 proof (capture kernel
//! equals the singleton kernel); the rest of the state (the verify's own
//! attention rows) is the verify's, not a singleton's, in both arms. After the
//! repair, one row (the pending last consumed token) is advanced in both arms,
//! and the digest of the target state, that row's raw logits and the next
//! window's drafts (which read the head state) and digest must be bitwise
//! equal. A determinism control repeats one twin and must match itself.
//!
//! ## One-row windows (`terminal_repair_one_row_q8_ef`)
//!
//! Windows that run one target row per forward (a `k = 0` window of the forced
//! plan) replay token by token; the twin is the plain window.
//!
//! ## Planted fault (`terminal_repair_fault_q8_ef`)
//!
//! A kernel fault planted after `n` successful launches of the repair
//! (`lab_arm_kernel_fault_after`) must fail the repair (the turn fails) or, when
//! the repair finished before the fault, leave the twin's state: never a
//! partial rebuild reported as repaired.

use hipfire_arch_qwen4::bundle::Qwen4Bundle;
use hipfire_arch_qwen4::mtp_spec::Qwen4MtpDrafter;
use hipfire_arch_qwen4::wide_verify_oracle as oracle;
use hipfire_arch_qwen4::Qwen4KvBackend;
use hipfire_loader::{load_qwen4_rank, Qwen4RankShared, Qwen4SessionSeed};
use hipfire_runtime::hfq::HfqFile;
use hipfire_runtime::loader_api::{ModelSource, SpecLoadCfg};
use hipfire_runtime::spec::{MtpDrafter, SpecRequestConfig};
use hipfire_runtime::tokenizer::Tokenizer;
use rdna_compute::Gpu;
use std::collections::BTreeMap;

const MODEL_ENV: &str = "HIPFIRE_MTP_IDENTITY_MODEL";
const MAX_SEQ: usize = 8192;
const MAX_K: usize = 7;
const PROMPT_ROWS: usize = 160;
/// A token id no model output is compared against.
const EOS: u32 = 4_000_000_000;

fn tokens(seed: u64, len: usize) -> Vec<u32> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (1000 + (state >> 33) % 99_000) as u32
        })
        .collect()
}

fn load(model: &str) -> (Qwen4Bundle, Gpu) {
    let tokenizer = {
        let hfq = HfqFile::open(std::path::Path::new(model)).expect("open model");
        Tokenizer::from_hfq_metadata(&hfq.metadata_json).expect("tokenizer")
    };
    hipfire_loader::prepare_host_memory_for(std::path::Path::new(model));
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
        state_quant: Some("q8_ef".to_string()),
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
    assert!(loaded.native_mtp, "the load declined the native MTP head");
    (loaded.bundle, gpu)
}

type Digest = Vec<(String, String)>;

/// Every digest row except the capture ring's slots (whose stale halves are
/// not part of the committed state).
fn state_rows(bundle: &Qwen4Bundle, gpu: &mut Gpu) -> Digest {
    bundle
        .state
        .debug_digest(gpu)
        .expect("debug digest")
        .into_iter()
        .filter(|(key, _)| !key.starts_with("row_capture"))
        .collect()
}

/// Rows that differ, ignoring the capture ring's live-slot index `gdn_live`:
/// which physical slot holds the live plane is bookkeeping (a repair leaves
/// the live plane in either), its contents are the compared rows.
fn diff(a: &Digest, b: &Digest) -> Vec<String> {
    let keep = |rows: &Digest| -> Digest {
        rows.iter()
            .filter(|(key, _)| key != "gdn_live")
            .cloned()
            .collect()
    };
    diff_exact(&keep(a), &keep(b))
}

/// Rows that differ, every row compared.
fn diff_exact(a: &Digest, b: &Digest) -> Vec<String> {
    let right: BTreeMap<&str, &str> = b.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    let mut bad: Vec<String> = a
        .iter()
        .filter(|(k, v)| right.get(k.as_str()) != Some(&v.as_str()))
        .map(|(k, _)| k.clone())
        .collect();
    if a.len() != b.len() {
        bad.push(format!("rows {} vs {}", a.len(), b.len()));
    }
    bad
}

struct Rig {
    bundle: Qwen4Bundle,
    gpu: Gpu,
    drafter: Qwen4MtpDrafter,
    prompt: Vec<u32>,
}

/// What one trial leaves for comparison.
#[derive(Clone)]
struct Out {
    /// Ring half the target window's verify wrote.
    half: u8,
    /// The target window's committed tokens (all kept rows).
    committed: Vec<u32>,
    before_repair: Digest,
    after_repair: Digest,
    next_logits: Vec<u32>,
    after_next: Digest,
    follow_committed: Vec<u32>,
    after_follow: Digest,
    /// The sampled draw stream where the repaired state hands over to the
    /// common tail.
    rng: Option<hipfire_runtime::spec_sampling::SpecRng>,
}

/// How a trial reaches its state at `n` consumed rows.
#[derive(Clone, Copy)]
enum Arm {
    /// The window kept at `kept` rows, a terminal stop repaired at `n`.
    Stop { kept: usize, n: usize },
    /// A full-keep window of `r` rows whose retained record is planted as not
    /// captured, a terminal stop at `n`: `n > 1` must take the reset path with
    /// the state untouched, `n == 1` replays its one token.
    StopUncaptured { n: usize },
    /// The window committed at exactly `n` rows, no repair.
    Keep { n: usize, next: u32 },
    /// The per-token chain (AR arithmetic): the seed alone advanced one row
    /// by a forced advance, no window.
    Chain {
        next: u32,
        rng: Option<hipfire_runtime::spec_sampling::SpecRng>,
    },
}

fn request() -> SpecRequestConfig {
    SpecRequestConfig {
        temp: 0.7,
        top_k: Some(20),
        top_p: 0.95,
        rng_seed: 0x5eed_0001,
        stop_sequences: true,
        ..SpecRequestConfig::default()
    }
}

impl Rig {
    fn prefill(&mut self) -> (u32, usize) {
        MtpDrafter::configure_request(&mut self.drafter, request());
        let prompt = self.prompt.clone();
        let seed = self
            .drafter
            .mtp_prefill(
                &mut self.gpu,
                &mut self.bundle,
                &prompt,
                &prompt,
                0,
                false,
                &|| false,
            )
            .and_then(|outcome| outcome.into_first_token())
            .expect("MTP prefill");
        (seed, prompt.len())
    }

    fn window(
        &mut self,
        drafts: usize,
        accept: usize,
        position: usize,
        seed: u32,
        emitted: &[u32],
    ) -> Result<Vec<u32>, String> {
        self.drafter.lab_force_window_drafts(Some(drafts))?;
        self.drafter.lab_force_window_accept(Some(accept));
        let window = self.drafter.mtp_step(
            &mut self.gpu,
            &mut self.bundle,
            position,
            seed,
            emitted,
            drafts,
            EOS,
            None,
        )?;
        if window.drafts_generated != drafts || window.committed.len() != accept + 1 {
            return Err(format!(
                "window drafted {} (wanted {drafts}), committed {} (wanted {})",
                window.drafts_generated,
                window.committed.len(),
                accept + 1
            ));
        }
        Ok(window.committed)
    }

    fn row0_bits(&self) -> Vec<u32> {
        let mut host = Vec::new();
        self.bundle
            .spec_row_logits(&self.gpu, 0, &mut host)
            .expect("logits row");
        host.iter().map(|value| value.to_bits()).collect()
    }

    /// The common tail: advance the pending token one row, then run one more
    /// forced window from the resulting (head, target) pair.
    fn tail(
        &mut self,
        pos0: usize,
        consumed: usize,
        history: &[u32],
        next: u32,
        out: &mut Out,
    ) -> Result<(), String> {
        out.rng = self.drafter.lab_sampled_rng();
        let position = pos0 + consumed;
        let flushed = self.drafter.mtp_forced_advance(
            &mut self.gpu,
            &mut self.bundle,
            &[next],
            position,
            &|| false,
        )?;
        if !flushed {
            return Err("forced advance declined".into());
        }
        out.next_logits = self.row0_bits();
        out.after_next = state_rows(&self.bundle, &mut self.gpu);
        let logits = {
            let mut host = Vec::new();
            self.bundle
                .spec_row_logits(&self.gpu, 0, &mut host)
                .map_err(|e| e.to_string())?;
            host
        };
        let seed2 = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .expect("vocab");
        let mut emitted = history.to_vec();
        emitted.push(next);
        emitted.push(seed2);
        out.follow_committed = self.window(2, 2, position + 1, seed2, &emitted)?;
        out.after_follow = state_rows(&self.bundle, &mut self.gpu);
        Ok(())
    }

    /// One trial: prefill, `half` prelude windows (to flip the capture ring's
    /// half), the target window, the arm's way to `n` rows, the common tail.
    fn trial(
        &mut self,
        half: usize,
        r: usize,
        arm: Arm,
        fault_after: Option<usize>,
    ) -> Result<Out, String> {
        let (mut seed, mut position) = self.prefill();
        let mut history = vec![seed];
        for _ in 0..half {
            let committed = self.window(1, 1, position, seed, &history)?;
            position += committed.len();
            history.extend_from_slice(&committed);
            seed = *committed.last().expect("committed");
        }
        if let Arm::Chain { next, rng } = arm {
            if let Some(rng) = rng {
                if !self.drafter.lab_set_sampled_rng(rng) {
                    return Err("no sampled request to resume".into());
                }
            }
            let flushed = self.drafter.mtp_forced_advance(
                &mut self.gpu,
                &mut self.bundle,
                &[seed],
                position,
                &|| false,
            )?;
            if !flushed {
                return Err("forced advance declined".into());
            }
            let mut out = Out {
                half: 9,
                committed: vec![seed],
                before_repair: Vec::new(),
                after_repair: state_rows(&self.bundle, &mut self.gpu),
                next_logits: Vec::new(),
                after_next: Vec::new(),
                follow_committed: Vec::new(),
                rng: None,
                after_follow: Vec::new(),
            };
            self.tail(position, 1, &history, next, &mut out)?;
            return Ok(out);
        }
        let ring_rows = oracle::dev_row_capture_rows(&self.bundle);
        if r >= 2 && ring_rows < r {
            return Err(format!(
                "the capture ring holds {ring_rows} rows, the window needs {r}"
            ));
        }
        let ring_half = self
            .bundle
            .state
            .lab_next_verify_ring_half()
            .ok_or("no capture ring")?;
        let accept = match arm {
            Arm::Stop { kept, .. } => kept - 1,
            Arm::StopUncaptured { .. } => r - 1,
            Arm::Keep { n, .. } => n - 1,
            Arm::Chain { .. } => 0,
        };
        let committed = self.window(r - 1, accept, position, seed, &history)?;
        let mut out = Out {
            half: ring_half,
            committed: committed.clone(),
            after_repair: Vec::new(),
            next_logits: Vec::new(),
            after_next: Vec::new(),
            follow_committed: Vec::new(),
            before_repair: Vec::new(),
            rng: None,
            after_follow: Vec::new(),
        };
        let (n, next) = match arm {
            Arm::StopUncaptured { n } => {
                out.before_repair = state_rows(&self.bundle, &mut self.gpu);
                if !self.drafter.lab_plant_uncaptured_retained() {
                    return Err("no retained window to plant".into());
                }
                let repaired = self.drafter.mtp_repair_terminal_prefix(
                    &mut self.gpu,
                    &mut self.bundle,
                    position,
                    seed,
                    &committed[..n],
                );
                match (n, repaired) {
                    (1, Ok(true)) => {}
                    (1, other) => return Err(format!("one-row replay: repair {other:?}")),
                    (_, Ok(false)) => {
                        // The reset path: the window's end state must stand untouched.
                        out.after_repair = state_rows(&self.bundle, &mut self.gpu);
                        return Ok(out);
                    }
                    (_, other) => {
                        return Err(format!(
                            "uncaptured multi-row repair must fail closed, got {other:?}"
                        ))
                    }
                }
                (n, committed[n - 1])
            }
            Arm::Stop { n, .. } => {
                if let Some(launches) = fault_after {
                    self.gpu
                        .lab_arm_kernel_fault_after(launches)
                        .map_err(|e| e.to_string())?;
                }
                let repaired = self.drafter.mtp_repair_terminal_prefix(
                    &mut self.gpu,
                    &mut self.bundle,
                    position,
                    seed,
                    &committed[..n],
                );
                if fault_after.is_some() {
                    let receipt = self.gpu.lab_disarm_kernel_fault();
                    if !receipt.injected {
                        // Finished before the fault point: the repair stands.
                        if !matches!(repaired, Ok(true)) {
                            return Err(format!("fault not injected, repair {repaired:?}"));
                        }
                    } else if repaired.is_ok() {
                        return Err(format!(
                            "PARTIAL: fault injected after {} launches but the repair reported {repaired:?}",
                            receipt.successful_launches
                        ));
                    }
                }
                match repaired {
                    Ok(true) => {}
                    Ok(false) => return Err("repair declined (reset path)".into()),
                    Err(error) => return Err(format!("REPAIR-ERR {error}")),
                }
                (n, committed[n - 1])
            }
            Arm::Keep { n, next } => (n, next),
            Arm::Chain { .. } => unreachable!("handled before the window"),
        };
        out.after_repair = state_rows(&self.bundle, &mut self.gpu);
        self.tail(position, n, &history, next, &mut out)?;
        Ok(out)
    }
}

/// The target-side rows of a comparison: state after the repair, the next
/// row's logits, the state after the next row.
fn compare_target(a: &Out, b: &Out) -> Vec<String> {
    let mut bad = Vec::new();
    let pre = diff(&a.after_repair, &b.after_repair);
    if !pre.is_empty() {
        bad.push(format!("state after repair differs: {pre:?}"));
    }
    if a.next_logits != b.next_logits {
        bad.push("next-row logits differ".to_string());
    }
    let next = diff(&a.after_next, &b.after_next);
    if !next.is_empty() {
        bad.push(format!("state after next row differs: {next:?}"));
    }
    bad
}

fn compare(a: &Out, b: &Out) -> Vec<String> {
    let mut bad = Vec::new();
    let pre = diff(&a.after_repair, &b.after_repair);
    if !pre.is_empty() {
        bad.push(format!("state after repair differs: {pre:?}"));
    }
    if a.next_logits != b.next_logits {
        bad.push("next-row logits differ".to_string());
    }
    let next = diff(&a.after_next, &b.after_next);
    if !next.is_empty() {
        bad.push(format!("state after next row differs: {next:?}"));
    }
    if a.follow_committed != b.follow_committed {
        bad.push("next window's drafts differ (head state)".to_string());
    }
    let follow = diff(&a.after_follow, &b.after_follow);
    if !follow.is_empty() {
        bad.push(format!("state after next window differs: {follow:?}"));
    }
    bad
}

fn rig() -> Rig {
    let model = std::env::var(MODEL_ENV)
        .unwrap_or_else(|_| panic!("{MODEL_ENV} must name the published qwen4-35b-a3b artifact"));
    let (bundle, gpu) = load(&model);
    assert!(
        bundle.state.gdn_format().has_residual(),
        "the load is not an error-feedback GDN state"
    );
    let caps = oracle::dev_verify_caps(&bundle, &gpu);
    println!(
        "q8ef_terminal_repair arch={} gdn={:?} ring_rows={} spec_verify_rows_cap={} row_exact_rows={}",
        gpu.arch,
        bundle.state_format().gdn,
        oracle::dev_row_capture_rows(&bundle),
        caps.spec_verify_rows_cap,
        caps.row_exact_verify_rows
    );
    println!(
        "q8ef_terminal_repair ring rows are armed by the first drafter window; the trial checks them"
    );
    Rig {
        bundle,
        gpu,
        drafter: Qwen4MtpDrafter::new(MAX_K, MAX_SEQ, None).with_sampled_allowed(true),
        prompt: tokens(0xa1, PROMPT_ROWS),
    }
}

fn finish(mut rig: Rig) {
    let _ = &mut rig.drafter;
    rig.bundle.free_gpu(&mut rig.gpu).expect("free bundle");
}

#[test]
#[ignore = "needs a HIP GPU and the published qwen4-35b-a3b artifact, inside a fabric hold"]
fn terminal_repair_batched_q8_ef() {
    let mut rig = rig();
    // Determinism control: one twin run twice must agree with itself.
    let probe = Arm::Keep { n: 2, next: 1234 };
    let first = rig.trial(0, 4, probe, None).expect("control trial");
    let second = rig.trial(0, 4, probe, None).expect("control trial repeat");
    let control = compare(&first, &second);
    println!(
        "CONTROL twin repeats bitwise: {}",
        if control.is_empty() { "PASS" } else { "FAIL" }
    );
    assert!(
        control.is_empty(),
        "the twin is not deterministic: {control:?}"
    );

    let mut twins: BTreeMap<(usize, usize, usize, u32), Out> = BTreeMap::new();
    let mut failures = Vec::new();
    let mut cells = 0usize;
    let mut cell_summary: BTreeMap<(usize, usize, u8), (usize, usize)> = BTreeMap::new();
    for r in 2..=MAX_K + 1 {
        for kept in 1..=r {
            for half in 0..2usize {
                for n in 1..=kept {
                    let stop = match rig.trial(half, r, Arm::Stop { kept, n }, None) {
                        Ok(out) => out,
                        Err(error) => {
                            let label = format!("R={r} kept={kept} half={half} n={n}");
                            println!("CELL {label} stop trial FAILED: {error}");
                            failures.push(format!("{label}: {error}"));
                            cells += 1;
                            continue;
                        }
                    };
                    let next = stop.committed[n - 1];
                    let key = (r, half, n, next);
                    if !twins.contains_key(&key) {
                        let twin = rig
                            .trial(half, r, Arm::Keep { n, next }, None)
                            .unwrap_or_else(|e| panic!("twin R={r} half={half} n={n}: {e}"));
                        twins.insert(key, twin);
                    }
                    let twin = &twins[&key];
                    // The ring parity a trial starts on carries over from the
                    // previous trial, so the halves of two arms are reported
                    // (cell label), not compared; contents are.
                    let bad = compare(&stop, twin);
                    let entry = cell_summary.entry((r, kept, stop.half)).or_default();
                    entry.0 += 1;
                    if bad.is_empty() {
                        entry.1 += 1;
                    } else {
                        let label = format!(
                            "R={r} kept={kept} half={} n={n}{}",
                            stop.half,
                            if n < kept {
                                " (strict prefix)"
                            } else {
                                " (full)"
                            }
                        );
                        println!("CELL {label} FAIL {}", bad.join("; "));
                        failures.push(format!("{label}: {}", bad.join("; ")));
                    }
                    cells += 1;
                }
            }
        }
    }
    for ((r, kept, half), (total, passed)) in &cell_summary {
        println!(
            "CELL R={r} kept={kept} ({}) half={half}: {passed}/{total} stops equal the twin",
            if *kept == *r {
                "full keep"
            } else {
                "partial keep"
            }
        );
    }
    println!(
        "SUMMARY batched q8_ef: {cells} stop cells, {} failed",
        failures.len()
    );
    finish(rig);
    assert!(
        failures.is_empty(),
        "{} of {cells} cells failed:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
#[ignore = "needs a HIP GPU and the published qwen4-35b-a3b artifact, inside a fabric hold"]
fn terminal_repair_one_row_q8_ef() {
    let mut rig = rig();
    let mut failures = Vec::new();
    for half in 0..2usize {
        // A forced k = 0 window is one target row; stop at its only row.
        let stop = rig.trial_one_row(half, true);
        let twin = rig.trial_one_row(half, false);
        match (stop, twin) {
            (Ok(stop), Ok(twin)) => {
                let bad = compare(&stop, &twin);
                println!(
                    "CELL one-row half={half}: {}",
                    if bad.is_empty() {
                        "PASS".to_string()
                    } else {
                        format!("FAIL {bad:?}")
                    }
                );
                if !bad.is_empty() {
                    failures.push(format!("half={half}: {bad:?}"));
                }
            }
            (a, b) => failures.push(format!(
                "half={half}: stop {:?} twin {:?}",
                a.err(),
                b.err()
            )),
        }
    }
    finish(rig);
    assert!(failures.is_empty(), "one-row cells failed: {failures:?}");
}

impl Rig {
    /// A one-row (`k = 0`) window, repaired at its only row when `stop`.
    fn trial_one_row(&mut self, half: usize, stop: bool) -> Result<Out, String> {
        let (mut seed, mut position) = self.prefill();
        let mut history = vec![seed];
        for _ in 0..half {
            let committed = self.window(1, 1, position, seed, &history)?;
            position += committed.len();
            history.extend_from_slice(&committed);
            seed = *committed.last().expect("committed");
        }
        let ring_half = self.bundle.state.lab_next_verify_ring_half().unwrap_or(0);
        let committed = self.window(0, 0, position, seed, &history)?;
        let mut out = Out {
            half: ring_half,
            committed: committed.clone(),
            after_repair: Vec::new(),
            next_logits: Vec::new(),
            after_next: Vec::new(),
            follow_committed: Vec::new(),
            before_repair: Vec::new(),
            rng: None,
            after_follow: Vec::new(),
        };
        if stop {
            let repaired = self.drafter.mtp_repair_terminal_prefix(
                &mut self.gpu,
                &mut self.bundle,
                position,
                seed,
                &committed[..1],
            )?;
            if !repaired {
                return Err("repair declined (reset path)".into());
            }
        }
        out.after_repair = state_rows(&self.bundle, &mut self.gpu);
        self.tail(position, 1, &history, committed[0], &mut out)?;
        Ok(out)
    }
}

#[test]
#[ignore = "needs a HIP GPU and the published qwen4-35b-a3b artifact, inside a fabric hold"]
fn terminal_repair_fault_q8_ef() {
    let mut rig = rig();
    let (r, kept, n) = (5usize, 5usize, 3usize);
    let mut failures = Vec::new();
    for half in 0..2usize {
        let probe = rig
            .trial(half, r, Arm::Stop { kept, n }, None)
            .expect("clean stop");
        let next = probe.committed[n - 1];
        let twin = rig
            .trial(half, r, Arm::Keep { n, next }, None)
            .expect("twin");
        for fault in [0usize, 1, 2, 4, 8, 16, 32, 64, 128, 100_000] {
            let result = rig.trial(half, r, Arm::Stop { kept, n }, Some(fault));
            let verdict = match &result {
                Err(error) if error.starts_with("REPAIR-ERR") => {
                    "failed turn (repair returned Err)".to_string()
                }
                Err(error) => {
                    failures.push(format!("half={half} fault={fault}: {error}"));
                    format!("FAIL {error}")
                }
                Ok(out) => {
                    let bad = compare(out, &twin);
                    if bad.is_empty() {
                        "fault not reached, repaired state equals the twin".to_string()
                    } else {
                        failures.push(format!("half={half} fault={fault}: {bad:?}"));
                        format!("FAIL partial rebuild accepted: {bad:?}")
                    }
                }
            };
            println!("FAULT half={half} after={fault}: {verdict}");
            // The device and the drafter are usable for a clean turn afterwards.
            let again = rig.trial(half, r, Arm::Stop { kept, n }, None);
            match again {
                Ok(out) if compare(&out, &twin).is_empty() => {}
                other => failures.push(format!(
                    "half={half} fault={fault}: clean turn after the fault failed: {:?}",
                    other.err()
                )),
            }
        }
    }
    finish(rig);
    assert!(failures.is_empty(), "fault cells failed: {failures:?}");
}

/// A multi-row window that was not captured has no exact repair: the stop
/// takes the caller's reset path and the window's end state stands untouched;
/// a stop at its first row (one token) replays token by token and equals the
/// window committed at that length.
#[test]
#[ignore = "needs a HIP GPU and the published qwen4-35b-a3b artifact, inside a fabric hold"]
fn terminal_repair_uncaptured_q8_ef() {
    let mut rig = rig();
    let r = 5usize;
    let mut failures = Vec::new();
    for half in 0..2usize {
        for n in 2..=r {
            match rig.trial(half, r, Arm::StopUncaptured { n }, None) {
                Ok(out) => {
                    // The window's end state before the call and after the
                    // reset-path return, every row (ring index included).
                    let bad = diff_exact(&out.after_repair, &out.before_repair);
                    println!(
                        "UNCAPTURED half={half} n={n}: reset path, state untouched: {} {bad:?}",
                        if bad.is_empty() { "PASS" } else { "FAIL" }
                    );
                    if !bad.is_empty() {
                        failures.push(format!("half={half} n={n}: state moved {bad:?}"));
                    }
                }
                Err(error) => failures.push(format!("half={half} n={n}: {error}")),
            }
        }
        let stop = rig.trial(half, r, Arm::StopUncaptured { n: 1 }, None);
        match stop {
            Ok(stop) => {
                // The window drew from the request's stream; the chain twin
                // never ran it, so it resumes the stream where the repaired
                // state left it (before the common tail's draws).
                let rng = stop.rng;
                let twin = rig
                    .trial(
                        half,
                        r,
                        Arm::Chain {
                            next: stop.committed[0],
                            rng,
                        },
                        None,
                    )
                    .expect("twin at one row");
                // One-row route: equal to the chain's AR arithmetic bitwise,
                // target state, next row, the head's next window drafts (same
                // draw stream) and the state after that window.
                let bad = compare(&stop, &twin);
                println!(
                    "UNCAPTURED half={half} n=1: token replay equals the chain bitwise: {}",
                    if bad.is_empty() { "PASS" } else { "FAIL" }
                );
                println!(
                    "UNCAPTURED half={half} n=1 drafts: stop {:?}, chain {:?}",
                    stop.follow_committed, twin.follow_committed
                );
                if !bad.is_empty() {
                    println!("UNCAPTURED half={half} n=1 differing keys: {bad:?}");
                    failures.push(format!("half={half} n=1: {bad:?}"));
                }
            }
            Err(error) => failures.push(format!("half={half} n=1: {error}")),
        }
    }
    finish(rig);
    assert!(failures.is_empty(), "uncaptured cells failed: {failures:?}");
}
