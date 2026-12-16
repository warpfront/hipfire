// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! A native-MTP prompt leaves the GDN stream open; the first batched verify
//! window after it must seal that stream before it takes its rollback ticket.
//!
//! `#[ignore]`d: it needs one real HIP GPU and the published
//! `qwen4-35b-a3b.mq4-xts` artifact named by `HIPFIRE_MTP_IDENTITY_MODEL`; it
//! fails (never skips) without either. It loads through the product loader
//! with the GDN state format of the test (`q8`, `q8_ef`, `f32`), so run it
//! inside a fabric hold:
//!
//! ```text
//! HIPFIRE_MTP_IDENTITY_MODEL=$M fabric-run.sh ... -- open_stream_window_hw \
//!   --ignored --nocapture --test-threads=1
//! ```
//!
//! Per cell (entry route x kept rows) three arms start from the same prompt
//! state:
//!
//! - **window**: one batched verify window of four rows (`[seed, t1, t2,
//!   t3]`) straight after the prompt, committed with `keep` rows (1, 2 or 3),
//!   so the rejected suffix rolls back from the ticket the verify took;
//! - **sealed twin** (binding): the stream is sealed explicitly, then the
//!   same window is verified and committed with the same `keep`; only the
//!   seal order differs from the window arm;
//! - **singletons** (diagnostic only): the stream is sealed, then the
//!   `keep` tokens are decoded one row at a time. A multi-row verify runs
//!   different kernels from a singleton decode and is not bitwise equal to
//!   it, even at row 0 for f32, so this comparison is printed but never
//!   asserted.
//!
//! After the commit and after one more decoded row, the window and its sealed
//! twin must agree bitwise on the digest rows of the GDN convolution history,
//! the recurrent state and the error-feedback residual
//! (`Qwen4State::debug_digest`) and on the raw logits of that next row. Entry
//! routes: the cold prefill, a prompt end restore (nothing prefilled) and a
//! mid-prompt session restore (the rest of the prompt prefilled). The stream
//! must be open at the entry of the window for every format that carries one,
//! and closed at the entry of the next window (so no later window can launch a
//! seal).
//!
//! Every cell runs before the test fails, and the cell matrix is printed.

use hipfire_arch_qwen4::bundle::Qwen4Bundle;
use hipfire_arch_qwen4::mtp_spec::{native_mtp_row_capture, Qwen4MtpDrafter};
use hipfire_arch_qwen4::{GdnStreamKind, Qwen4KvBackend};
use hipfire_loader::{load_qwen4_rank, Qwen4RankShared, Qwen4SessionSeed};
use hipfire_runtime::arch_model::ArchModel;
use hipfire_runtime::hfq::HfqFile;
use hipfire_runtime::loader_api::{ModelSource, SpecLoadCfg};
use hipfire_runtime::session_cache::SessionRoute;
use hipfire_runtime::spec::{MtpDrafter, SpecScratch, SpecTarget};
use hipfire_runtime::tokenizer::Tokenizer;
use rdna_compute::Gpu;
use std::collections::BTreeMap;

const MODEL_ENV: &str = "HIPFIRE_MTP_IDENTITY_MODEL";
const MAX_SEQ: usize = 32768;
const MTP_K: usize = 3;
const ROWS: usize = MTP_K + 1;
/// Rows past the first prompt tile: the prompt ends inside an incomplete tile, so the
/// stream is open at the prompt end, and a mid-prompt restore has a boundary to restore.
const TAIL_ROWS: usize = 96;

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

fn load(model: &str, state_quant: &str) -> (Qwen4Bundle, Gpu) {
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
        state_quant: Some(state_quant.to_string()),
        spec: SpecLoadCfg::default(),
        native_mtp: true,
        max_k: MTP_K,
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
    assert!(
        loaded.bundle.session_cache().is_some(),
        "the load attached no session cache"
    );
    (loaded.bundle, gpu)
}

type Digest = Vec<(String, String)>;

fn category(key: &str) -> Option<&'static str> {
    if key.ends_with(".ef_residual") {
        Some("residual")
    } else if key.starts_with("gdn[") && key.ends_with(".recurrent") {
        Some("recurrent")
    } else if key.starts_with("gdn[") && key.ends_with(".conv") {
        Some("conv")
    } else if key == "position" {
        Some("position")
    } else {
        None
    }
}

/// Differing rows by category (only the GDN state rows and the position).
fn diff(a: &Digest, b: &Digest) -> BTreeMap<&'static str, usize> {
    let right: BTreeMap<&str, &str> = b.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    let mut out = BTreeMap::new();
    for (key, value) in a {
        let Some(cat) = category(key) else { continue };
        if right.get(key.as_str()) != Some(&value.as_str()) {
            *out.entry(cat).or_insert(0) += 1;
        }
    }
    out
}

fn state_rows(bundle: &Qwen4Bundle, gpu: &mut Gpu) -> Digest {
    bundle
        .state
        .debug_digest(gpu)
        .expect("debug digest")
        .into_iter()
        .filter(|(key, _)| category(key).is_some())
        .collect()
}

#[derive(Clone, Copy, Debug)]
enum Entry {
    Cold,
    PromptEnd,
    MidPrompt,
}

impl Entry {
    const ALL: [Entry; 3] = [Entry::Cold, Entry::PromptEnd, Entry::MidPrompt];
    fn name(self) -> &'static str {
        match self {
            Entry::Cold => "cold",
            Entry::PromptEnd => "prompt-end-restore",
            Entry::MidPrompt => "mid-prompt-restore",
        }
    }
}

struct Rig {
    bundle: Qwen4Bundle,
    gpu: Gpu,
    drafter: Qwen4MtpDrafter,
    scratch: Option<Box<dyn SpecScratch>>,
    prompt_a: Vec<u32>,
    prompt_b: Vec<u32>,
}

impl Rig {
    fn prefill(&mut self, prompt: &[u32], reused: usize) -> u32 {
        self.drafter
            .mtp_prefill(
                &mut self.gpu,
                &mut self.bundle,
                prompt,
                &prompt[reused..],
                reused,
                reused > 0,
                &|| false,
            )
            .and_then(|outcome| outcome.into_first_token())
            .expect("MTP prefill")
    }

    /// Bring the live state to the entry of `entry`; returns `(seed, position)`.
    fn enter(&mut self, entry: Entry) -> (u32, usize) {
        let a = self.prompt_a.clone();
        if matches!(entry, Entry::Cold) {
            let seed = self.prefill(&a, 0);
            return (seed, a.len());
        }
        // Publish the prompt end and its tile boundary of A, then restore from them.
        self.prefill(&a, 0);
        self.bundle.session_commit();
        let prompt = match entry {
            Entry::PromptEnd => a,
            _ => self.prompt_b.clone(),
        };
        let reused = self.bundle.session_plan(&prompt, SessionRoute::Mtp);
        match entry {
            Entry::PromptEnd => assert_eq!(reused, prompt.len(), "the exact prompt plans its end"),
            _ => assert!(
                reused > 0 && reused < prompt.len(),
                "the shared prefix plans a mid-prompt restore (got {reused} of {})",
                prompt.len()
            ),
        }
        let seed = self.prefill(&prompt, reused);
        (seed, prompt.len())
    }

    fn window(&mut self, block: &[u32], position: usize, accept_len: usize) -> Vec<u32> {
        let scratch = self.scratch.as_deref_mut().expect("scratch");
        let picks = self
            .bundle
            .verify_block(&mut self.gpu, block, position, scratch, None)
            .expect("verify block");
        self.bundle
            .commit_prefix(&mut self.gpu, block, accept_len, position, scratch)
            .expect("commit prefix");
        picks
    }

    fn row0_bits(&self) -> Vec<u32> {
        let mut host = Vec::new();
        self.bundle
            .spec_row_logits(&self.gpu, 0, &mut host)
            .expect("logits row");
        host.iter().map(|value| value.to_bits()).collect()
    }
}

struct ArmResult {
    entry_state: Digest,
    entry_open: bool,
    after_commit: Digest,
    open_at_next_entry: bool,
    after_next: Digest,
    next_logits: Vec<u32>,
}

/// How an arm reaches the kept state.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Arm {
    /// The window straight after the prompt, the stream open at its ticket.
    Window,
    /// The same window after an explicit seal: only the seal order differs.
    SealedWindow,
    /// Seal, then decode the kept tokens one at a time.
    Singletons,
}

fn run_arm(rig: &mut Rig, entry: Entry, keep: usize, arm: Arm) -> ArmResult {
    let (seed, position) = rig.enter(entry);
    let mut block = vec![seed];
    block.extend(tokens(0x51ab + keep as u64, ROWS - 1));
    let entry_open = rig.bundle.state.gdn_stream_open();
    let entry_state = state_rows(&rig.bundle, &mut rig.gpu);
    if arm != Arm::Window {
        rig.bundle.seal_gdn_streams(&mut rig.gpu).expect("seal");
    }
    if arm == Arm::Singletons {
        for (i, token) in block[..keep].iter().enumerate() {
            rig.window(std::slice::from_ref(token), position + i, 0);
        }
    } else {
        rig.window(&block, position, keep - 1);
    }
    assert_eq!(rig.bundle.state.position, position + keep);
    let after_commit = state_rows(&rig.bundle, &mut rig.gpu);
    let open_at_next_entry = rig.bundle.state.gdn_stream_open();
    rig.window(&block[keep..=keep], position + keep, 0);
    let next_logits = rig.row0_bits();
    let after_next = state_rows(&rig.bundle, &mut rig.gpu);
    ArmResult {
        entry_state,
        entry_open,
        after_commit,
        open_at_next_entry,
        after_next,
        next_logits,
    }
}

/// What differs between two arms of one cell (empty: bitwise equal).
fn compare(a: &ArmResult, b: &ArmResult) -> Vec<String> {
    let mut bad = Vec::new();
    let pre = diff(&a.entry_state, &b.entry_state);
    if !pre.is_empty() {
        bad.push(format!("entry state differs {pre:?}"));
    }
    let commit = diff(&a.after_commit, &b.after_commit);
    if !commit.is_empty() {
        bad.push(format!("after commit {commit:?}"));
    }
    let next = diff(&a.after_next, &b.after_next);
    if !next.is_empty() {
        bad.push(format!("after next row {next:?}"));
    }
    if a.next_logits != b.next_logits {
        let differing = a
            .next_logits
            .iter()
            .zip(&b.next_logits)
            .filter(|(x, y)| x != y)
            .count();
        bad.push(format!("next-row logits differ at {differing} ids"));
    }
    bad
}

/// Control: from one sealed prompt end, whether the logits of each row of one
/// four-row verify equal the one-row decode of the same tokens (the
/// singleton twin is only a valid reference where they do).
fn row_exactness(rig: &mut Rig) -> Vec<String> {
    let (seed, position) = rig.enter(Entry::Cold);
    rig.bundle.seal_gdn_streams(&mut rig.gpu).expect("seal");
    let mut block = vec![seed];
    block.extend(tokens(0x77, ROWS - 1));
    let vocab = rig.bundle.config.vocab_size;
    let scratch = rig.scratch.as_deref_mut().expect("scratch");
    let batched = rig
        .bundle
        .verify_block_logits(&mut rig.gpu, &block, position, scratch, None)
        .expect("batched logits");
    rig.bundle
        .abandon_verify(&mut rig.gpu, scratch)
        .expect("abandon");
    let scratch = rig.scratch.as_deref_mut().expect("scratch");
    let again = rig
        .bundle
        .verify_block_logits(&mut rig.gpu, &block, position, scratch, None)
        .expect("repeat batched logits");
    rig.bundle
        .abandon_verify(&mut rig.gpu, scratch)
        .expect("abandon");
    println!(
        "ROWCHECK batched verify repeats bitwise: {}",
        batched
            .iter()
            .zip(&again)
            .all(|(x, y)| x.to_bits() == y.to_bits())
    );
    let mut mismatching: Vec<String> = Vec::new();
    for (i, token) in block.iter().enumerate() {
        let scratch = rig.scratch.as_deref_mut().expect("scratch");
        let single = rig
            .bundle
            .verify_block_logits(
                &mut rig.gpu,
                std::slice::from_ref(token),
                position + i,
                scratch,
                None,
            )
            .expect("one-row logits");
        let row = &batched[i * vocab..(i + 1) * vocab];
        let argmax = |v: &[f32]| {
            v.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
        };
        let ids = row
            .iter()
            .zip(&single)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
        let max_abs = row
            .iter()
            .zip(&single)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        mismatching.push(format!(
            "{ids} ids max|d|={max_abs:.3e} same_top1={}",
            argmax(row) == argmax(&single)
        ));
        let scratch = rig.scratch.as_deref_mut().expect("scratch");
        rig.bundle
            .commit_prefix(
                &mut rig.gpu,
                std::slice::from_ref(token),
                0,
                position + i,
                scratch,
            )
            .expect("commit");
    }
    mismatching
}

fn run_cell_matrix(state_quant: &str) {
    let model = std::env::var(MODEL_ENV)
        .unwrap_or_else(|_| panic!("{MODEL_ENV} must name the published qwen4-35b-a3b artifact"));
    let (bundle, mut gpu) = load(&model, state_quant);
    let capture = native_mtp_row_capture(&gpu, &bundle.config);
    let stream = bundle.state_format().gdn_stream;
    println!(
        "open_stream_window arch={} state_quant={state_quant} gdn={:?} stream={stream:?} row_capture={capture}",
        gpu.arch,
        bundle.state_format().gdn
    );
    let mut bundle = bundle;
    // The prompt tile the spec hidden capture holds, as the drafter sizes its own scratch.
    let chunk = bundle.spec_chunk_rows().expect("chunk rows").max(ROWS);
    let scratch = SpecTarget::new_spec_scratch(&mut bundle, &mut gpu, chunk).expect("scratch");
    let prompt_a = tokens(0xa0, chunk + TAIL_ROWS);
    assert!(prompt_a.len() >= 64);
    let mut rig = Rig {
        bundle,
        gpu,
        drafter: Qwen4MtpDrafter::new(MTP_K, MAX_SEQ, None),
        scratch: Some(scratch),
        prompt_b: Vec::new(),
        prompt_a,
    };
    // The second prompt shares the first tile and half of the tail of A, then differs.
    let a = rig.prompt_a.clone();
    let half = chunk + TAIL_ROWS / 2;
    let mut b = a[..half].to_vec();
    b.extend(tokens(0xb0, a.len() - half));
    rig.prompt_b = b;

    let exact = row_exactness(&mut rig);
    println!("ROWCHECK state_quant={state_quant} batched-vs-one-row differing logit ids per row: {exact:?}");

    let mut failures = Vec::new();
    for entry in Entry::ALL {
        for keep in 1..ROWS {
            let window = run_arm(&mut rig, entry, keep, Arm::Window);
            let sealed = run_arm(&mut rig, entry, keep, Arm::SealedWindow);
            let single = run_arm(&mut rig, entry, keep, Arm::Singletons);
            let mut bad = Vec::new();
            if stream != GdnStreamKind::None && !window.entry_open {
                bad.push("stream not open at window entry".to_string());
            }
            if window.open_at_next_entry {
                bad.push("stream open at the next window entry".to_string());
            }
            let vs_sealed = compare(&window, &sealed);
            let vs_single = compare(&window, &single);
            bad.extend(vs_sealed.iter().map(|m| format!("[vs sealed window] {m}")));
            println!(
                "CELL entry={} keep={keep} state_quant={state_quant} open_at_entry={} vs_sealed_window={} vs_singletons(diagnostic)={} {}",
                entry.name(),
                window.entry_open,
                if vs_sealed.is_empty() { "PASS" } else { "FAIL" },
                if vs_single.is_empty() { "SAME" } else { "DIFFERS" },
                bad.join("; ")
            );
            if !bad.is_empty() {
                failures.push(format!("{} keep={keep}: {}", entry.name(), bad.join("; ")));
            }
        }
    }
    rig.scratch.take().expect("scratch").free(&mut rig.gpu);
    rig.bundle.free_gpu(&mut rig.gpu).expect("free bundle");
    assert!(
        failures.is_empty(),
        "{} of {} cells failed on {state_quant}:\n{}",
        failures.len(),
        Entry::ALL.len() * (ROWS - 1),
        failures.join("\n")
    );
}

#[test]
#[ignore = "needs a HIP GPU and the published qwen4-35b-a3b artifact, inside a fabric hold"]
fn open_stream_window_matches_sealed_twin_q8() {
    run_cell_matrix("q8");
}

#[test]
#[ignore = "needs a HIP GPU and the published qwen4-35b-a3b artifact, inside a fabric hold"]
fn open_stream_window_matches_sealed_twin_q8_ef() {
    run_cell_matrix("q8_ef");
}

#[test]
#[ignore = "needs a HIP GPU and the published qwen4-35b-a3b artifact, inside a fabric hold"]
fn open_stream_window_matches_sealed_twin_f32() {
    run_cell_matrix("fp32");
}
