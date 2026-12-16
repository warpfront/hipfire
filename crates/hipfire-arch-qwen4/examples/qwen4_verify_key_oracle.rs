// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! qwen4_verify_key_oracle: oracle of the retained verify-body keys
//! (`HIPFIRE_QWEN4_VERIFY_TAPE_ROWS`, `rdna_compute::retained_keys::RetainedKeys`).
//!
//! Loads the artifact through the production loader, prefills a real prompt,
//! computes the model's own greedy continuation, and walks it window by
//! window in two passes over the identical trajectory (same blocks, same
//! accepted prefixes):
//!
//! 1. **eager pass** (`lab_pause_verify_keys(true)`): every verify window runs
//!    the keys-armed eager route (the keys stay armed, so every tile latches the
//!    recorded QSA reference, but nothing is admitted). Per window: poison every
//!    region the verify writes (capture-ring write half, conv / recurrence
//!    inputs, QSA selection capture, speculative logits / argmax / wide hidden,
//!    PLE normed rows), run the production verify transaction, digest picks,
//!    every logit row (SHA-256 of the bits), the live state and every poisoned
//!    region, observe every HIP launch, then commit the accepted prefix
//!    (`commit_prefix`, mostly full accept, an occasional partial accept) and
//!    digest the committed state;
//! 2. **key pass** (keys admitting): the same walk. A key's first two windows
//!    per ring half record, later ones replay at positions the tape never
//!    recorded. Every window is compared with the eager pass: picks, logits,
//!    verify state, written regions, committed state. A record window must also
//!    launch the same kernels as the eager one (the recorded census), and a
//!    replayed window must make zero body HIP launches.
//!
//! The poison byte depends on the ring half the verify writes, the region and the ring slot, so
//! a tape bound to the wrong ring half leaves different bytes than eager. Control: with
//! `HIPFIRE_LAB_PLANT_WRONG_HALF_TAPE=1` (lab builds) every half replays the other half's tape;
//! the `walk` phase must then FAIL.
//!
//! Phases: `walk` (R = 2..=8, both ring halves, the above), `fault` (planted
//! stale A8 scratch generation: the oracle must flag every planted window, a
//! tape recorded from planted windows must not replay unflagged, and every
//! clean window must stay byte-identical). Run `fault` in its own process:
//! it leaves faulted keys behind. `unarmed` (control: an armed recording of
//! a width, then an unarmed multi-row forward at the same rows and ring half,
//! the shape of a terminal repair replay; it must replay nothing and match
//! the keys-armed eager pass, and fails on a tree that admits an unarmed
//! forward to an armed key).
//!
//! Build: `cargo build --release --features lab,reference-parity -p
//! hipfire-arch-qwen4 --example qwen4_verify_key_oracle`.
//! Usage (with `HIPFIRE_QWEN4_VERIFY_TAPE_ROWS=2-8`):
//! `qwen4_verify_key_oracle --model M.hfq [--prompt-file P.txt] [--out OUT.json]
//! [--n-ctx 4096] [--windows 12] [--phase walk|fault|det|cross|unarmed]
//! [--dflash-layers 19,23,27,31,35] [--cross-first mtp|dflash] [--uniform-poison]`.
//! `--uniform-poison` restores the old half-blind uniform 0xA5 fill (gap demonstration only).
//!
//! `--dflash-layers` arms the DFlash2 layer capture (`Qwen4LayerCapture`): the verify windows
//! are DFlash windows, and the digests of every poisoned region include the capture rows.
//! Phase `cross` (needs the layers) builds the keys of one capture variant, then arms the
//! other and walks again: the first window of every width of the second variant must record
//! its own key (never replay the first variant's tape), and every window must stay
//! byte-identical to eager.

use hipfire_arch_qwen4::bundle::Qwen4Bundle;
use hipfire_arch_qwen4::wide_verify_oracle as oracle;
use hipfire_arch_qwen4::Qwen4KvBackend;
use hipfire_loader::{load_qwen4_rank, Qwen4RankShared};
use hipfire_runtime::llama::argmax;
use hipfire_runtime::loader_api::{ModelSource, SpecLoadCfg};
use hipfire_runtime::spec::{SpecScratch, SpecTarget};
use hipfire_runtime::tokenizer::Tokenizer;
use rdna_compute::retained_keys::KeyWindow;
use rdna_compute::{DType, Gpu, GpuTensor};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

/// Widest verify window the oracle scratch, capture ring and load-time `max_k` cover.
const MAX_ROWS: usize = 8;
/// The verify widths the keys serve.
const ROWS: [usize; 7] = [2, 3, 4, 5, 6, 7, 8];

fn es<E: std::fmt::Display>(error: E) -> String {
    error.to_string()
}

/// The census gate is exact only without the HC pair fusion.
fn census_strict() -> bool {
    std::env::var("HIPFIRE_QWEN4_HC_FUSE").is_ok_and(|v| v == "0")
}
struct Args {
    model: PathBuf,
    prompt_file: Option<PathBuf>,
    out: PathBuf,
    n_ctx: usize,
    windows: usize,
    phase: String,
    /// Arm the DFlash2 layer capture of these zero-based trunk layers: every verify window
    /// then captures them as a DFlash2 drafter's does (the MTP wide hidden is not written).
    dflash_layers: Vec<usize>,
    /// `cross` phase: the capture variant whose keys are built first.
    cross_first: String,
    uniform_poison: bool,
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args {
        model: PathBuf::new(),
        prompt_file: None,
        out: PathBuf::from("verify_key_oracle.json"),
        n_ctx: 4096,
        windows: 12,
        phase: "walk".into(),
        dflash_layers: Vec::new(),
        cross_first: "mtp".into(),
        uniform_poison: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = |name: &str| it.next().ok_or_else(|| format!("{name} needs a value"));
        match flag.as_str() {
            "--model" => args.model = PathBuf::from(value("--model")?),
            "--prompt-file" => args.prompt_file = Some(PathBuf::from(value("--prompt-file")?)),
            "--out" => args.out = PathBuf::from(value("--out")?),
            "--n-ctx" => args.n_ctx = value("--n-ctx")?.parse().map_err(es)?,
            "--windows" => args.windows = value("--windows")?.parse().map_err(es)?,
            "--phase" => args.phase = value("--phase")?,
            "--dflash-layers" => {
                args.dflash_layers = value("--dflash-layers")?
                    .split(',')
                    .map(|layer| layer.trim().parse::<usize>().map_err(es))
                    .collect::<Result<_, _>>()?
            }
            "--uniform-poison" => args.uniform_poison = true,
            "--cross-first" => args.cross_first = value("--cross-first")?,
            other => return Err(format!("unknown argument {other}")),
        }
    }
    if args.model.as_os_str().is_empty() {
        return Err("--model is required".into());
    }
    if !matches!(
        args.phase.as_str(),
        "walk" | "fault" | "det" | "cross" | "unarmed"
    ) {
        return Err(format!("unknown phase {}", args.phase));
    }
    if args.phase == "cross" && args.dflash_layers.is_empty() {
        return Err("--phase cross needs --dflash-layers".into());
    }
    if !matches!(args.cross_first.as_str(), "mtp" | "dflash") {
        return Err(format!("unknown --cross-first {}", args.cross_first));
    }
    Ok(args)
}

struct Rig {
    gpu: Gpu,
    bundle: Qwen4Bundle,
    prompt: Vec<u32>,
    prompt_logits: GpuTensor,
    row: GpuTensor,
    p0: usize,
    cont: Vec<u32>,
    launch_log: Arc<Mutex<Vec<String>>>,
    /// `--uniform-poison`: the old uniform 0xA5 fill (reproduces the half-blind gap).
    uniform_poison: bool,
}

fn load(args: &Args) -> Result<(Gpu, Qwen4Bundle, Tokenizer), String> {
    let model_str = args.model.to_str().ok_or("model path is not UTF-8")?;
    let mut source = ModelSource::from_path(model_str)?;
    let tokenizer = {
        let ModelSource::Hfq(hfq) = &source else {
            return Err("model is not an HFQ artifact".into());
        };
        Tokenizer::from_hfq_metadata(&hfq.metadata_json).map_err(es)?
    };
    hipfire_loader::prepare_host_memory_for(&args.model);
    let mut gpu = Gpu::init().map_err(es)?;
    hipfire_loader::admission::resolve_qwen4_ple_rows(&mut source, model_str, &gpu.arch)?;
    let backend = Qwen4KvBackend::automatic(&gpu);
    let vmm_granularity = match backend {
        Qwen4KvBackend::Vmm => gpu
            .vmm_recommended_granularity()
            .map_err(|e| format!("VMM granularity: {e}"))?,
        Qwen4KvBackend::Legacy => 1,
    };
    let shared = Qwen4RankShared {
        batch: Default::default(),
        path: model_str.to_string(),
        max_seq: args.n_ctx,
        sequence: None,
        vision_reserve_bytes: 0,
        backend,
        vmm_granularity,
        kv_mode: hipfire_runtime::config::get().kv_mode.clone(),
        state_quant: std::env::var("HIPFIRE_STATE_QUANT")
            .ok()
            .filter(|value| !value.is_empty()),
        spec: SpecLoadCfg::default(),
        native_mtp: true,
        max_k: MAX_ROWS - 1,
    };
    let loaded = load_qwen4_rank(&mut gpu, None, &shared, None, None, source)
        .map_err(|e| format!("load_qwen4_rank: {e}"))?;
    Ok((gpu, loaded.bundle, tokenizer))
}

impl Rig {
    fn sync(&mut self) -> Result<(), String> {
        self.gpu.hip.device_synchronize().map_err(es)
    }

    fn prefill(&mut self) -> Result<u32, String> {
        self.bundle
            .prefill_final(&mut self.gpu, &self.prompt, 0, &self.prompt_logits)
            .map_err(|e| format!("prefill: {e}"))?;
        self.sync()?;
        let logits = self.gpu.download_f32(&self.prompt_logits).map_err(es)?;
        Ok(argmax(&logits))
    }

    /// The model's own greedy continuation of the prompt: the real trace.
    fn trace(&mut self, len: usize) -> Result<(), String> {
        let mut tokens = vec![self.prefill()?];
        while tokens.len() < len {
            let last = *tokens.last().expect("non-empty");
            self.bundle
                .forward_token(&mut self.gpu, last, &self.row, None)
                .map_err(|e| format!("trace forward_token: {e}"))?;
            let row = self.gpu.download_f32(&self.row).map_err(es)?;
            tokens.push(argmax(&row));
        }
        self.cont = tokens;
        // Back at the post-prefill state.
        self.prefill()?;
        Ok(())
    }

    fn live(&self) -> usize {
        self.bundle.state.lab_gdn_live()
    }

    fn replays(&self) -> (u32, u64) {
        self.bundle
            .lab_verify_key_report()
            .map_or((0, 0), |(stats, _)| {
                stats.iter().fold((0, 0), |(n, l), (_, _, s)| {
                    (n + s.replays, l + s.replay_hip_launches)
                })
            })
    }
}

/// Everything one verify window produces that the oracle compares.
#[derive(Default, Clone)]
struct Out {
    picks: Vec<u32>,
    logits_sha: String,
    state: Vec<(String, String)>,
    regions: Vec<(String, String)>,
    position: usize,
    launches: Vec<String>,
}

fn hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Poison byte of chunk `chunk` of region `name` for a verify that writes ring half `half`.
/// Distinct per half, per region and per ring slot, so a replay that writes the wrong half
/// (or lands a slot elsewhere) leaves different leftover bytes than the eager window instead of
/// the same uniform fill.
fn poison_byte(half: u8, name: &str, chunk: usize) -> u8 {
    let tag = name
        .bytes()
        .fold(0x11u8, |h, b| h.wrapping_mul(31).wrapping_add(b));
    0xA5u8
        .wrapping_add(half.wrapping_mul(0x4B))
        .wrapping_add((chunk as u8).wrapping_mul(0x1D))
        ^ tag
}

/// Poison every region a `rows`-row verify writes. The capture-ring `.states` view (`rows`
/// consecutive ring slots, the live slot of the other half included when it falls in the view)
/// is filled slot by slot, every other region as one chunk; the pattern depends on the half
/// the verify writes (`lab_next_verify_ring_half`), the region and the slot.
fn poison_window(rig: &mut Rig, rows: usize) -> Result<(), String> {
    let half = rig
        .bundle
        .state
        .lab_next_verify_ring_half()
        .ok_or("no capture ring: cannot pick a half-dependent poison")?;
    rig.sync()?;
    let uniform = rig.uniform_poison;
    for (name, t) in rig.bundle.lab_window_regions(rows) {
        let chunks = if name.ends_with(".states") { rows } else { 1 };
        let per = t.numel() / chunks;
        if per * chunks != t.numel() {
            return Err(format!(
                "poison {name}: {} elems not split in {chunks}",
                t.numel()
            ));
        }
        for chunk in 0..chunks {
            let view = t.sub_offset(chunk * per, per);
            let byte = if uniform {
                0xA5
            } else {
                poison_byte(half, &name, chunk)
            };
            rig.gpu
                .hip
                .memset(&view.buf, i32::from(byte), view.byte_size())
                .map_err(|e| format!("poison {name}[{chunk}]: {e}"))?;
        }
    }
    rig.sync()
}

fn run_window(rig: &mut Rig, scratch: &mut dyn SpecScratch, block: &[u32]) -> Result<Out, String> {
    let rows = block.len();
    poison_window(rig, rows)?;
    rig.launch_log
        .lock()
        .map_err(|_| "launch log poisoned")?
        .clear();
    let (picks, logits) = oracle::dev_verify_logits(&mut rig.bundle, &mut rig.gpu, block, scratch)?;
    let launches = std::mem::take(&mut *rig.launch_log.lock().map_err(|_| "launch log poisoned")?);
    let state = oracle::dev_state_digest(&mut rig.bundle, &mut rig.gpu)?;
    let regions = rig.bundle.lab_window_digest(&mut rig.gpu, rows)?;
    let bits: Vec<u8> = logits
        .iter()
        .flat_map(|v| v.to_bits().to_le_bytes())
        .collect();
    Ok(Out {
        picks,
        logits_sha: hex(&bits),
        state,
        regions,
        position: oracle::dev_position(&rig.bundle),
        launches,
    })
}

/// Launch count per symbol, descending.
fn histogram(launches: &[String]) -> Vec<(String, usize)> {
    let mut counts: std::collections::BTreeMap<&str, usize> = Default::default();
    for s in launches {
        *counts.entry(s.as_str()).or_default() += 1;
    }
    let mut rows: Vec<(String, usize)> =
        counts.into_iter().map(|(s, n)| (s.to_owned(), n)).collect();
    rows.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    rows
}

/// Symbols whose launch counts differ between two launch lists, `symbol want->got`.
fn launch_diff(want: &[String], got: &[String]) -> Vec<String> {
    let mut counts: std::collections::BTreeMap<&str, (i64, i64)> = Default::default();
    for s in want {
        counts.entry(s.as_str()).or_default().0 += 1;
    }
    for s in got {
        counts.entry(s.as_str()).or_default().1 += 1;
    }
    counts
        .into_iter()
        .filter(|(_, (a, b))| a != b)
        .map(|(s, (a, b))| format!("{s} {a}->{b}"))
        .collect()
}

/// [`launch_diff`] without the one device-copy substitution a recording
/// makes by design (`copy_d2d` of the wide hidden becomes the recordable
/// `copy_f32_buffer` kernel: bitwise the same bytes).
fn census_diff(want: &[String], got: &[String]) -> Vec<String> {
    launch_diff(want, got)
        .into_iter()
        .filter(|d| d != "copy_f32_buffer 1->2")
        .collect()
}

fn diff_digest(want: &[(String, String)], got: &[(String, String)]) -> Vec<String> {
    let mut bad = Vec::new();
    if want.len() != got.len() {
        bad.push(format!("length {} vs {}", want.len(), got.len()));
    }
    for (w, g) in want.iter().zip(got) {
        if w != g {
            bad.push(w.0.clone());
        }
    }
    bad
}

/// One window of a pass: the window's output and the committed state after it.
#[derive(Clone)]
struct Step {
    r: usize,
    pos: usize,
    live: usize,
    out: Out,
    committed: Vec<(String, String)>,
    accept: usize,
    /// What the key said it would do (keys pass only).
    predicted: Option<KeyWindow>,
    /// This window replayed (the key's replay counter moved).
    replayed: bool,
    /// HIP launches the replay itself made (zero for a clean replay).
    replay_hip_launches: u64,
}

/// The accepted prefix of window `w` of width `r`: mostly the full block, with
/// occasional partial accepts so the commit restores from the capture ring at
/// different rows and the ring halves flip unevenly.
fn accept_of(r: usize, w: usize) -> usize {
    match w % 7 {
        6 => 1,
        4 if r > 3 => 2,
        _ => r - 1,
    }
}

/// Walk `windows` windows of each width of `plan` over the continuation, one
/// pass. `paused` runs the keys-armed eager route. `planted` marks the
/// `(r, w)` windows run with the stale A8 scratch generation planted.
fn pass(
    rig: &mut Rig,
    scratch: &mut dyn SpecScratch,
    plan: &[usize],
    windows: usize,
    paused: bool,
) -> Result<Vec<Step>, String> {
    rig.prefill()?;
    rig.bundle.lab_pause_verify_keys(paused)?;
    let mut steps = Vec::new();
    let mut idx = 0;
    for &r in plan {
        for w in 0..windows {
            if idx + r + 1 >= rig.cont.len() {
                return Err("the continuation trace is exhausted".into());
            }
            let block: Vec<u32> = rig.cont[idx..idx + r].to_vec();
            let pos = rig.p0 + idx;
            if oracle::dev_position(&rig.bundle) != pos {
                return Err(format!(
                    "state is at {}, the walk expects {pos}",
                    oracle::dev_position(&rig.bundle)
                ));
            }
            let live = rig.live();
            let predicted = rig.bundle.lab_verify_key_window(&rig.gpu, r);
            let before = rig.replays();
            let out = run_window(rig, scratch, &block)
                .map_err(|e| format!("window R={r} at {pos} (paused={paused}): {e}"))?;
            let after = rig.replays();
            let accept = accept_of(r, w);
            rig.bundle
                .commit_prefix(&mut rig.gpu, &block, accept, pos, scratch)
                .map_err(|e| format!("commit_prefix R={r} accept={accept} at {pos}: {e}"))?;
            rig.sync()?;
            let committed = oracle::dev_state_digest(&mut rig.bundle, &mut rig.gpu)?;
            steps.push(Step {
                r,
                pos,
                live,
                out,
                committed,
                accept,
                predicted,
                replayed: after.0 > before.0,
                replay_hip_launches: after.1 - before.1,
            });
            idx += 1 + accept;
        }
    }
    rig.bundle.lab_pause_verify_keys(false)?;
    Ok(steps)
}

/// Why `key` differs from `eager`, empty when byte-identical.
fn diff_step(eager: &Step, key: &Step) -> Vec<String> {
    let mut bad = Vec::new();
    if eager.out.picks != key.out.picks {
        bad.push("picks".to_owned());
    }
    if eager.out.logits_sha != key.out.logits_sha {
        bad.push("logits".to_owned());
    }
    if eager.out.position != key.out.position {
        bad.push("position".to_owned());
    }
    bad.extend(
        diff_digest(&eager.out.state, &key.out.state)
            .into_iter()
            .map(|s| format!("state:{s}")),
    );
    bad.extend(
        diff_digest(&eager.out.regions, &key.out.regions)
            .into_iter()
            .map(|s| format!("region:{s}")),
    );
    bad.extend(
        diff_digest(&eager.committed, &key.committed)
            .into_iter()
            .map(|s| format!("committed:{s}")),
    );
    bad
}

fn kind_of(step: &Step) -> &'static str {
    if step.replayed {
        "replay"
    } else {
        match step.predicted {
            Some(KeyWindow::Record) => "record",
            Some(KeyWindow::Replay) => "declined",
            Some(KeyWindow::None) | None => "eager",
        }
    }
}

fn install_observer(rig: &mut Rig) {
    let sink = rig.launch_log.clone();
    rig.gpu.set_lab_launch_observer(Some(Arc::new(
        move |_gpu: &Gpu, launch: &rdna_compute::LabLaunchWitness<'_>| {
            if let Ok(mut symbols) = sink.lock() {
                symbols.push(launch.symbol.to_owned());
            }
            Ok(())
        },
    )));
}

fn key_report(rig: &Rig) -> Value {
    let Some((stats, pending)) = rig.bundle.lab_verify_key_report() else {
        return json!(null);
    };
    json!({
        "keys": stats.iter().map(|(rows, identity, s)| json!({
            "rows": rows, "identity": format!("{identity:#x}"),
            "records": s.records, "rearms": s.rearms, "replays": s.replays,
            "replay_hip_launches": s.replay_hip_launches,
            "growths_survived": s.growths_survived,
            "synthesized_bindings": s.synthesized_bindings,
            "calibrated_at": s.calibrated_at, "prepare_ms": s.prepare_ms,
        })).collect::<Vec<_>>(),
        "pending": pending,
    })
}

fn step_json(eager: &Step, key: &Step, bad: &[String], ring_rows: usize) -> Value {
    json!({
        "rows": key.r, "pos": key.pos, "live": key.live, "upper_half": key.live >= ring_rows,
        "kind": kind_of(key), "accept": key.accept,
        "identical": bad.is_empty(), "bad": bad,
        "eager_launches": eager.out.launches.len(), "key_launches": key.out.launches.len(),
        "launch_diff": launch_diff(&eager.out.launches, &key.out.launches),
        "replay_hip_launches": key.replay_hip_launches,
        // The eager pass's own digests, for a byte comparison of two builds on one trajectory.
        "picks": eager.out.picks,
        "logits_sha": eager.out.logits_sha,
        "committed_sha": hex(
            eager
                .committed
                .iter()
                .flat_map(|(name, digest)| [name.as_bytes(), digest.as_bytes()])
                .flatten()
                .copied()
                .collect::<Vec<u8>>()
                .as_slice(),
        ),
    })
}

/// Eager against a determinism twin: the same trajectory twice on the
/// keys-armed eager route. Any difference is nondeterminism of the eager
/// route itself (not the key); the walk's per-window digests are only
/// meaningful where this passes.
fn det_phase(
    rig: &mut Rig,
    scratch: &mut dyn SpecScratch,
    args: &Args,
    ring_rows: usize,
) -> Result<(bool, Value), String> {
    let first = pass(rig, scratch, &ROWS, args.windows, true)?;
    let second = pass(rig, scratch, &ROWS, args.windows, true)?;
    let mut ok = true;
    let mut windows = Vec::new();
    for (a, b) in first.iter().zip(&second) {
        let bad = diff_step(a, b);
        ok &= bad.is_empty();
        windows.push(step_json(a, b, &bad, ring_rows));
    }
    Ok((ok, json!({"ok": ok, "windows": windows})))
}

/// `other_variant_keys`: keys of the other capture variant already exist (the `cross`
/// phase's second stage), so every width's first window must record its own key.
fn walk_phase(
    rig: &mut Rig,
    scratch: &mut dyn SpecScratch,
    args: &Args,
    ring_rows: usize,
    other_variant_keys: bool,
) -> Result<(bool, Value), String> {
    // Warm-up pass (see `fault_phase`): reference and key pass start from the
    // ring remainder an identical eager pass leaves.
    let baseline = rig.replays();
    pass(rig, scratch, &ROWS, args.windows, true)?;
    let eager = pass(rig, scratch, &ROWS, args.windows, true)?;
    let eager_report = rig.replays();
    let keys = pass(rig, scratch, &ROWS, args.windows, false)?;
    // The keys-armed eager passes replay nothing.
    let mut ok = eager_report == baseline;
    let mut windows = Vec::new();
    let mut cells = Vec::new();
    for r in ROWS {
        let idxs: Vec<usize> = (0..keys.len()).filter(|&i| keys[i].r == r).collect();
        let mut identical = true;
        let mut halves_replayed = (false, false);
        let mut halves_compared = (false, false);
        let mut record_census_equal = true;
        let mut records = 0;
        let mut replays = 0;
        let mut replay_launch_counts = std::collections::BTreeSet::new();
        let mut body_hip = 0u64;
        for &i in &idxs {
            let bad = diff_step(&eager[i], &keys[i]);
            let upper = keys[i].live >= ring_rows;
            if upper {
                halves_compared.0 = true;
            } else {
                halves_compared.1 = true;
            }
            identical &= bad.is_empty();
            match kind_of(&keys[i]) {
                "record" => {
                    records += 1;
                    record_census_equal &=
                        census_diff(&eager[i].out.launches, &keys[i].out.launches).is_empty();
                }
                "replay" => {
                    replays += 1;
                    body_hip += keys[i].replay_hip_launches;
                    replay_launch_counts.insert(keys[i].out.launches.len());
                    if upper {
                        halves_replayed.0 = true;
                    } else {
                        halves_replayed.1 = true;
                    }
                }
                _ => {}
            }
            windows.push(step_json(&eager[i], &keys[i], &bad, ring_rows));
        }
        // The first window of a width after another capture variant's keys exist must
        // record its own key: a replay (or a declined window) means it matched a foreign tape.
        let first_kind = idxs.first().map_or("none", |&i| kind_of(&keys[i]));
        let first_ok = !other_variant_keys || first_kind == "record";
        // The launch census gates only with the HC pair fusion off
        // (`HIPFIRE_QWEN4_HC_FUSE=0`): fused eager windows launch 80 fewer
        // (bitwise-neutral) norm kernels than any recording.
        let cell_ok = identical
            && first_ok
            && (record_census_equal || !census_strict())
            && replays > 0
            && body_hip == 0
            && halves_replayed.0
            && halves_replayed.1
            && replay_launch_counts.len() == 1;
        ok &= cell_ok;
        let eager_launches: Vec<usize> =
            idxs.iter().map(|&i| eager[i].out.launches.len()).collect();
        cells.push(json!({
            "rows": r, "ok": cell_ok, "windows": idxs.len(),
            "records": records, "replays": replays,
            "byte_identical_all_windows": identical,
            "record_census_equal": record_census_equal,
            "replay_body_hip_launches": body_hip,
            "replay_window_launches": replay_launch_counts,
            "eager_window_launches": eager_launches,
            "halves_compared": {"upper": halves_compared.0, "lower": halves_compared.1},
            "halves_replayed": {"upper": halves_replayed.0, "lower": halves_replayed.1},
            "first_window_kind": first_kind,
            "eager_hist_first": idxs.first().map(|&i| histogram(&eager[i].out.launches)),
            "replay_hist_first": idxs.iter().find(|&&i| keys[i].replayed).map(|&i| histogram(&keys[i].out.launches)),
        }));
    }
    let report = key_report(rig);
    let no_pending = report["pending"].as_array().is_some_and(|p| p.is_empty());
    ok &= no_pending;
    Ok((
        ok,
        json!({"ok": ok, "per_width": cells, "windows": windows, "keys": report,
               "compared_regions": keys.first().map(|s| s.out.regions.iter().map(|(name, _)| name.clone()).collect::<Vec<_>>()),
               "all_keys_prepared": no_pending}),
    ))
}

/// Planted fault: the stale A8 scratch generation. R = 3 windows over the
/// eager trajectory. Windows 0 and 2 (the two recordings of the lower-half key)
/// run with the A8 down producer planted to launch nothing (the down GEMM then
/// consumes the bytes the gate/up generation left in the shared int8 scratch);
/// a planted window is rolled back and rerun clean on the keys-armed eager
/// route, then committed, so the walk stays on the trajectory. The oracle must
/// flag every planted window; a tape recorded from planted windows may replay
/// only flagged; every other window must stay byte-identical.
fn fault_phase(
    rig: &mut Rig,
    scratch: &mut dyn SpecScratch,
    args: &Args,
    ring_rows: usize,
) -> Result<(bool, Value), String> {
    const R: usize = 3;
    let windows = args.windows.max(8);
    // Warm-up: a pass leaves the unpoisoned remainder of the capture ring
    // behind; the reference and the key pass must both start from the
    // remainder an identical pass leaves.
    pass(rig, scratch, &[R], windows, true)?;
    let eager = pass(rig, scratch, &[R], windows, true)?;
    rig.prefill()?;
    let mut idx = 0;
    let mut rows = Vec::new();
    let mut ok = true;
    let mut planted_flagged = 0;
    let mut planted_total = 0;
    let mut faulty_replays_flagged = 0;
    let mut faulty_tape_replayed = 0;
    let mut first_planted_live = None;
    for w in 0..windows {
        let block: Vec<u32> = rig.cont[idx..idx + R].to_vec();
        let pos = rig.p0 + idx;
        let live = rig.live();
        let first_live = *first_planted_live.get_or_insert(live);
        // The two recordings of the lower-half key are the first two windows
        // that start in the first window's half.
        let planted = live == first_live && w <= 2;
        let predicted = rig.bundle.lab_verify_key_window(&rig.gpu, R);
        let before = rig.replays();
        rig.gpu.lab_plant_a8_stale_down_sidecar(planted);
        let got = run_window(rig, scratch, &block);
        rig.gpu.lab_plant_a8_stale_down_sidecar(false);
        let got = got.map_err(|e| format!("fault-phase window {w} at {pos}: {e}"))?;
        let replayed = rig.replays().0 > before.0;
        let accept = accept_of(R, w);
        let mut step = Step {
            r: R,
            pos,
            live,
            out: got,
            committed: Vec::new(),
            accept,
            predicted,
            replayed,
            replay_hip_launches: rig.replays().1 - before.1,
        };
        // Compare the verify output only (a flagged window is never committed).
        let want = &eager[w];
        let mut bad = diff_step(want, &{
            let mut s = step.clone();
            s.committed = want.committed.clone();
            s
        });
        let flagged = !bad.is_empty();
        let kind = kind_of(&step);
        let faulty_tape_window = !planted && live == first_live && w > 2;
        let window_ok = if planted {
            flagged
        } else if kind == "replay" && faulty_tape_window {
            // A replay of the tape recorded from planted windows: any outcome
            // is acceptable only if a deviation is flagged; identical means the
            // recording was not affected by the plant (also reported).
            true
        } else {
            !flagged
        };
        if planted {
            planted_total += 1;
            planted_flagged += usize::from(flagged);
        }
        if faulty_tape_window && kind == "replay" {
            faulty_tape_replayed += 1;
            faulty_replays_flagged += usize::from(flagged);
        }
        ok &= window_ok;
        if flagged {
            // Back to the prestate, rerun clean on the keys-armed eager route.
            oracle::dev_rollback_verify(&mut rig.bundle, &mut rig.gpu, scratch)
                .map_err(|e| format!("rollback of the flagged window {w}: {e}"))?;
            rig.bundle.lab_pause_verify_keys(true)?;
            let clean = run_window(rig, scratch, &block);
            rig.bundle.lab_pause_verify_keys(false)?;
            let clean = clean.map_err(|e| format!("clean rerun of window {w} at {pos}: {e}"))?;
            step.out = clean;
            let rerun_bad = diff_step(want, &{
                let mut s = step.clone();
                s.committed = want.committed.clone();
                s
            });
            ok &= rerun_bad.is_empty();
            bad.extend(rerun_bad.into_iter().map(|b| format!("rerun:{b}")));
        }
        rig.bundle
            .commit_prefix(&mut rig.gpu, &block, accept, pos, scratch)
            .map_err(|e| format!("commit_prefix in the fault phase at {pos}: {e}"))?;
        rig.sync()?;
        let committed = oracle::dev_state_digest(&mut rig.bundle, &mut rig.gpu)?;
        let committed_bad = diff_digest(&want.committed, &committed);
        ok &= committed_bad.is_empty();
        rows.push(json!({
            "window": w, "pos": pos, "live": live, "upper_half": live >= ring_rows,
            "planted": planted, "kind": kind, "flagged": flagged, "window_ok": window_ok,
            "bad": bad, "committed_bad": committed_bad,
        }));
        idx += 1 + accept;
    }
    ok &= planted_total > 0 && planted_flagged == planted_total;
    Ok((
        ok,
        json!({
            "ok": ok, "planted": planted_total, "planted_flagged": planted_flagged,
            "faulty_tape_replays": faulty_tape_replayed,
            "faulty_tape_replays_flagged": faulty_replays_flagged,
            "windows": rows, "keys": key_report(rig),
        }),
    ))
}

/// One window of the `unarmed` phase.
#[derive(Clone)]
struct CtlStep {
    r: usize,
    pos: usize,
    live: usize,
    /// A control window (armed verify, rollback, unarmed forward over the same
    /// rows) rather than a plain armed window committed in full.
    control: bool,
    /// What the key of this width said its next forward would do, were it
    /// admitted (control windows: before the unarmed forward).
    key_would_replay: bool,
    /// The unarmed forward replayed a key body (the replay counter moved).
    replayed: bool,
    replay_hip_launches: u64,
    picks: Vec<u32>,
    logits_sha: String,
    state: Vec<(String, String)>,
}

/// Walk `windows` windows of each width over the continuation, alternating a
/// plain armed window (committed in full) with a control window: an armed
/// verify of the block (which records or replays the width's key), its
/// rollback, then an UNARMED multi-row forward over the same rows at the same
/// ring half, the shape of a terminal repair replay. `paused` runs every
/// window on the keys-armed eager route.
fn unarmed_pass(
    rig: &mut Rig,
    scratch: &mut dyn SpecScratch,
    plan: &[usize],
    windows: usize,
    paused: bool,
) -> Result<Vec<CtlStep>, String> {
    rig.prefill()?;
    rig.bundle.lab_pause_verify_keys(paused)?;
    let mut steps = Vec::new();
    let mut idx = 0;
    for &r in plan {
        for w in 0..windows {
            if idx + r + 1 >= rig.cont.len() {
                return Err("the continuation trace is exhausted".into());
            }
            let block: Vec<u32> = rig.cont[idx..idx + r].to_vec();
            let pos = rig.p0 + idx;
            if oracle::dev_position(&rig.bundle) != pos {
                return Err(format!(
                    "state is at {}, the walk expects {pos}",
                    oracle::dev_position(&rig.bundle)
                ));
            }
            let live = rig.live();
            let control = w % 2 == 1;
            let tag = |e: String| format!("unarmed R={r} w={w} at {pos} (paused={paused}): {e}");
            let out = run_window(rig, scratch, &block).map_err(tag)?;
            if control {
                oracle::dev_rollback_verify(&mut rig.bundle, &mut rig.gpu, scratch)
                    .map_err(|e| tag(format!("rollback: {e}")))?;
                rig.sync()?;
                let key_would_replay = matches!(
                    rig.bundle.lab_verify_key_window(&rig.gpu, r),
                    Some(KeyWindow::Replay)
                );
                let before = rig.replays();
                let (picks, logits) =
                    oracle::dev_unarmed_rows(&mut rig.bundle, &mut rig.gpu, &block)
                        .map_err(|e| tag(format!("unarmed forward: {e}")))?;
                let after = rig.replays();
                let bits: Vec<u8> = logits
                    .iter()
                    .flat_map(|v| v.to_bits().to_le_bytes())
                    .collect();
                rig.sync()?;
                let state = oracle::dev_state_digest(&mut rig.bundle, &mut rig.gpu)?;
                steps.push(CtlStep {
                    r,
                    pos,
                    live,
                    control: true,
                    key_would_replay,
                    replayed: after.0 > before.0,
                    replay_hip_launches: after.1 - before.1,
                    picks,
                    logits_sha: hex(&bits),
                    state,
                });
            } else {
                rig.bundle
                    .commit_prefix(&mut rig.gpu, &block, r - 1, pos, scratch)
                    .map_err(|e| tag(format!("commit_prefix: {e}")))?;
                rig.sync()?;
                let state = oracle::dev_state_digest(&mut rig.bundle, &mut rig.gpu)?;
                steps.push(CtlStep {
                    r,
                    pos,
                    live,
                    control: false,
                    key_would_replay: false,
                    replayed: false,
                    replay_hip_launches: 0,
                    picks: out.picks,
                    logits_sha: out.logits_sha,
                    state,
                });
            }
            idx += r;
        }
    }
    rig.bundle.lab_pause_verify_keys(false)?;
    Ok(steps)
}

/// Control for the verify-key admission: an armed recording, then an unarmed
/// forward at the same rows and ring half. The key says nothing about
/// armed-ness, so an unarmed forward admitted to it replays the armed body
/// (which writes the other ring half and skips the host's ring commit):
/// the control window then differs from the keys-armed eager pass (a flag) and
/// the replay counter moves. A correct admission runs it eager: zero
/// replays, zero flags. The phase passes only then, so it fails on a tree
/// whose admission ignores armed-ness (the planted control catches the old
/// behaviour), and it requires per width that the key could have replayed
/// (the control has teeth) at both ring halves.
fn unarmed_phase(
    rig: &mut Rig,
    scratch: &mut dyn SpecScratch,
    args: &Args,
    ring_rows: usize,
) -> Result<(bool, Value), String> {
    let windows = args.windows.max(12);
    // Warm-up pass (see `fault_phase`), the eager reference, then the keys pass.
    unarmed_pass(rig, scratch, &ROWS, windows, true)?;
    let eager = unarmed_pass(rig, scratch, &ROWS, windows, true)?;
    let keys = unarmed_pass(rig, scratch, &ROWS, windows, false)?;
    let mut ok = eager.len() == keys.len();
    let mut cells = Vec::new();
    for r in ROWS {
        let (mut controls, mut replayed, mut flagged, mut would) = (0, 0, 0, 0);
        let mut replay_hip = 0u64;
        let mut halves = (false, false);
        let mut plain_flagged = 0;
        let mut first_bad = Vec::new();
        for (e, k) in eager.iter().zip(&keys).filter(|(_, k)| k.r == r) {
            let mut bad = Vec::new();
            if e.picks != k.picks {
                bad.push("picks".to_owned());
            }
            if e.logits_sha != k.logits_sha {
                bad.push("logits".to_owned());
            }
            bad.extend(
                diff_digest(&e.state, &k.state)
                    .into_iter()
                    .map(|s| format!("state:{s}")),
            );
            if k.control {
                controls += 1;
                replayed += usize::from(k.replayed);
                replay_hip += k.replay_hip_launches;
                would += usize::from(k.key_would_replay);
                if k.live >= ring_rows {
                    halves.0 = true;
                } else {
                    halves.1 = true;
                }
                flagged += usize::from(!bad.is_empty());
            } else {
                plain_flagged += usize::from(!bad.is_empty());
            }
            if !bad.is_empty() && first_bad.len() < 4 {
                first_bad.push(json!({"pos": k.pos, "control": k.control, "bad": bad}));
            }
        }
        let cell_ok = replayed == 0
            && flagged == 0
            && plain_flagged == 0
            && would > 0
            && halves.0
            && halves.1;
        ok &= cell_ok;
        cells.push(json!({
            "rows": r, "ok": cell_ok, "controls": controls,
            "unarmed_replays": replayed, "unarmed_replay_hip_launches": replay_hip,
            "flagged_controls": flagged,
            "flagged_plain": plain_flagged, "key_would_replay": would,
            "halves": {"upper": halves.0, "lower": halves.1},
            "first_bad": first_bad,
        }));
    }
    Ok((
        ok,
        json!({"ok": ok, "per_width": cells, "keys": key_report(rig)}),
    ))
}

/// Size the spec hidden / DFlash2 capture once for `sizing_rows` (the widest consumer, prompt
/// prefill with capture) before the verify-width scratch, and return the verify-width scratch.
fn new_verify_scratch(rig: &mut Rig, sizing_rows: usize) -> Result<Box<dyn SpecScratch>, String> {
    let sizing = rig
        .bundle
        .new_spec_scratch(&mut rig.gpu, sizing_rows)
        .map_err(|e| format!("sizing new_spec_scratch: {e}"))?;
    sizing.free(&mut rig.gpu);
    rig.bundle
        .new_spec_scratch(&mut rig.gpu, MAX_ROWS)
        .map_err(|e| format!("new_spec_scratch: {e}"))
}

/// Capture-variant discrimination: build the keys of one variant (the MTP wide hidden or the
/// DFlash2 layer capture), arm the other and walk again in the same process. Each stage is
/// the full walk (byte-identical to eager, both halves replayed, replay HIP 0); the second
/// stage's first window of every width must record its own key, never replay the first
/// stage's tape (same rows, same GDN slot).
fn cross_phase(
    rig: &mut Rig,
    scratch: &mut Option<Box<dyn SpecScratch>>,
    args: &Args,
    ring_rows: usize,
) -> Result<(bool, Value), String> {
    let dflash_first = args.cross_first == "dflash";
    let mut ok = true;
    let mut stages = Vec::new();
    for (index, dflash) in [dflash_first, !dflash_first].into_iter().enumerate() {
        // The previous stage's scratch goes first: an MTP verify scratch can still hold the
        // snapshot arena the next scratch's sizing needs.
        if let Some(old) = scratch.take() {
            old.free(&mut rig.gpu);
        }
        rig.bundle.lab_arm_dflash(if dflash {
            args.dflash_layers.clone()
        } else {
            Vec::new()
        });
        // Sized to the verify rows: growing the verify ring (a larger sizing) is refused while
        // the previous stage's last window still holds its retained snapshot entry.
        let stage_scratch = scratch.insert(new_verify_scratch(rig, MAX_ROWS)?);
        let (stage_ok, walk) = walk_phase(rig, &mut **stage_scratch, args, ring_rows, index > 0)?;
        ok &= stage_ok;
        stages.push(json!({
            "capture": if dflash { "dflash_layers" } else { "wide_hidden" },
            "ok": stage_ok, "walk": walk,
        }));
    }
    Ok((
        ok,
        json!({"ok": ok, "first": args.cross_first, "stages": stages}),
    ))
}

fn run() -> Result<bool, String> {
    let args = parse_args()?;
    let (mut gpu, bundle, tokenizer) = load(&args)?;
    let vocab = bundle.config.vocab_size;
    let prompt_text = match &args.prompt_file {
        Some(path) => std::fs::read_to_string(path).map_err(es)?,
        None => "how long would it take for a ball dropped from 10 meter height to hit the ground?"
            .to_string(),
    };
    let prompt = tokenizer.encode(&prompt_text);
    let mut rig = Rig {
        prompt_logits: gpu.zeros(&[vocab], DType::F32).map_err(es)?,
        row: gpu.zeros(&[vocab], DType::F32).map_err(es)?,
        gpu,
        bundle,
        p0: prompt.len(),
        prompt,
        cont: Vec::new(),
        launch_log: Arc::new(Mutex::new(Vec::new())),
        uniform_poison: args.uniform_poison,
    };
    rig.bundle
        .lab_pause_verify_keys(false)
        .map_err(|e| format!("{e} (set HIPFIRE_QWEN4_VERIFY_TAPE_ROWS=2-8)"))?;
    oracle::dev_arm_row_capture(&mut rig.bundle, &mut rig.gpu, MAX_ROWS)
        .map_err(|e| format!("dev_arm_row_capture: {e}"))?;
    let ring_rows = oracle::dev_row_capture_rows(&rig.bundle);
    if ring_rows < MAX_ROWS {
        return Err(format!(
            "row capture ring holds {ring_rows} rows, need {MAX_ROWS}"
        ));
    }
    // The capture the verify windows carry: the DFlash2 layer capture when armed (a `cross`
    // run arms it per stage), else the MTP wide hidden.
    if args.phase != "cross" {
        rig.bundle.lab_arm_dflash(args.dflash_layers.clone());
    }
    let sizing_rows = rig.prompt.len().max(64);
    let mut scratch = Some(new_verify_scratch(&mut rig, sizing_rows)?);
    let trace_len = (12 * args.windows * 2).max(args.windows * 35 + 64) + 32;
    rig.trace(trace_len)?;
    install_observer(&mut rig);
    eprintln!(
        "verify_key_oracle: prompt {} tokens, trace {} tokens, ring rows {ring_rows}, arch {}",
        rig.p0,
        rig.cont.len(),
        rig.gpu.arch
    );
    let mut out = json!({
        "arch": rig.gpu.arch, "phase": args.phase, "prompt_tokens": rig.p0,
        "trace_tokens": rig.cont.len(), "ring_rows": ring_rows,
        "windows_per_width": args.windows,
        "replay_backend": format!("{:?}", rig.gpu.replay.request()),
    });
    let (ok, phase) = match args.phase.as_str() {
        "cross" => cross_phase(&mut rig, &mut scratch, &args, ring_rows)?,
        phase => {
            let scratch = &mut **scratch.as_mut().expect("scratch is built");
            match phase {
                "walk" => walk_phase(&mut rig, scratch, &args, ring_rows, false)?,
                "det" => det_phase(&mut rig, scratch, &args, ring_rows)?,
                "unarmed" => unarmed_phase(&mut rig, scratch, &args, ring_rows)?,
                _ => fault_phase(&mut rig, scratch, &args, ring_rows)?,
            }
        }
    };
    out[args.phase.as_str()] = phase;
    out["ok"] = json!(ok);
    if let Some(scratch) = scratch {
        scratch.free(&mut rig.gpu);
    }
    std::fs::write(&args.out, serde_json::to_vec_pretty(&out).map_err(es)?).map_err(es)?;
    eprintln!("verify_key_oracle: ok={ok}, wrote {}", args.out.display());
    Ok(ok)
}

fn main() {
    match run() {
        Ok(true) => {}
        Ok(false) => {
            eprintln!("verify_key_oracle: FAILED");
            std::process::exit(1);
        }
        Err(error) => {
            eprintln!("verify_key_oracle: error: {error}");
            std::process::exit(2);
        }
    }
}
