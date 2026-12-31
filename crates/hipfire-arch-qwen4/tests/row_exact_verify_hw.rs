// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Row-exact native verify of the Qwen4-35B-A3B against the production AR object
//! (gates G1 and G2 of the row-exact MoE verdict).
//!
//! `#[ignore]`d: one real HIP GPU and the 35B-A3B artifact named by
//! `HIPFIRE_MTP_IDENTITY_MODEL`; it fails (never skips) without either. Build with
//! `--features lab,reference-parity` and run inside a fabric hold, once per launch
//! backend (the backend is process-wide, so the AR-eager and the AR-under-tape arms
//! are two processes of the same binary):
//!
//! ```text
//! HIPFIRE_MTP_IDENTITY_MODEL=$M HIPFIRE_GDN_TEST_STATE_QUANT=q8|fp32 \
//!   HIPFIRE_SAMPLED_MTP_OUT=$O HIPFIRE_REPLAY_BACKEND=hip \
//!   row_exact_verify_hw --ignored --nocapture --test-threads=1 --exact g1_native_verify_equals_ar
//! ... the same with HIPFIRE_REPLAY_BACKEND=auto, then the g2_* tests (backend auto).
//! ```
//!
//! The backend variable is required (`hip` or `auto`). The `hip` run executes AR
//! eagerly and saves its AR reference bits into `HIPFIRE_SAMPLED_MTP_OUT`; the `auto`
//! run executes AR under its retained tape, compares its windows with both its own AR
//! chain and the saved eager one, and fails when the eager reference is missing. Under
//! both backends the verify windows record and replay through their retained keys (the
//! keys own their PM4 controllers); the R >= 2 eager windows come from the `paused` pass,
//! and R = 1 has no verify key, so it runs eagerly in both passes. The rig applies the
//! daemon's model replay default after the load (`configure_model_default`), so the
//! `auto` arm runs the AR tape on the PM4 transport with no `HIPFIRE_REPLAY_TRANSPORT`.
//! With the native MTP drafter the daemon makes this choice on gfx1151 only
//! (`retained_redline_default`); the rig asks for it on every arch. The variables are
//! the existing harness ones; this file adds none.
//!
//! The load runs the product single-GPU 35B path. The test runs the plan the load qualified
//! (reported as `plan=` in SETUP); no lab override. A cell the table has not qualified takes
//! the sampled admission as for a qualified one for this acceptance run only. Under
//! `BatchedRows` (gfx1201) the route log holds the per-row single-row decode seals (the batched
//! FWHT, gate-side and shared tail stages seal no route of their own), so the decode-call count
//! is rows x layers there as for `DecodeRows`. Under `GroupedExact` (gfx1151) the exact program
//! is the grouped few-row chain with the seed-matched split gate/up: one sealed prefill MoE
//! call of the window's rows per layer, one recipe and one key set per load.
//!
//! # G1 (`g1_native_verify_equals_ar`)
//!
//! Prefixes: the 36-token RCA prose fixture and a 4096-token `longctx4k` prefix. For
//! each, the AR chain is `forward_token` teacher-forced on the greedy continuation
//! (three fresh passes, bit-equal to each other). The retained AR replay count of the
//! three passes is 0 under `hip` and exactly `3 x rows - 1` under `auto`: the first
//! forward records the tape, and each later forward replays it. One forward whose
//! observation window adds more than one replay fails, and a single replay must sit at
//! the position of the forward: a tape swap moves the open window to the incoming
//! controller (HIPF-1572), so every replay in the window belongs to the forward (see
//! `ar_step`). Then, for R = 1..=8, `WINDOWS` consecutive native verify windows
//! of R rows (intent `NativeExact`, verify keys armed: the first of each ring half
//! records, later ones replay), each committed at keep 1 (the shape of the RCA
//! history), compare every raw `f32::to_bits` of R x vocab logits and every wide
//! hidden row with the AR chain row of the same absolute position: zero mismatches.
//! The same windows run again with the keys paused (R = 1 has no key and is eager in both
//! passes). Every window is classed
//! record / replay / eager from the key counters; a recorded or eager window must have
//! sealed exactly `R x layers` single-row `decode` MoE calls and no `prefill` call, a
//! replayed window must report `replays > 0` and `replay_hip_launches == 0`; in both
//! arms every (R >= 2, ring half) must have both recorded and replayed. The negative
//! control runs the grouped recipe (intent `Ordinary`, keys paused) on the RCA fixture
//! and must differ from AR in at least one word.
//!
//! # G2 (`g2_*`)
//!
//! The oracle is "the next two one-row AR forwards are bit-equal to the sequential AR
//! chain": after a drafter window (forced drafts and accept length, sampled request
//! through the production drafter) the pending token and its greedy successor are run
//! through `Qwen4Bundle::forward_token` and compared with a fresh teacher-forced AR
//! chain over the same consumed tokens.
//!
//! - `g2_rollback_matrix`: every R = 2..=8 and keep m = 1..=R, both ring halves, RCA
//!   prefix (and `longctx4k` at R = 4, 8); the full-keep cells are the "full keep
//!   (retain)" case.
//! - `g2_named_cases`: the RCA W3 history (R3/keep1, R3/keep1, then R1 and R2 forks),
//!   an unarmed multi-row repair inside a captured width (must run the exact program
//!   eagerly: the key counters do not move), and an accepted EOS left pending followed
//!   by a terminal repair.
//! - `g2_mixed_recipe`: greedy R4 windows, sampled R4 windows at the same slot, greedy
//!   again: two keys (one per recipe and ring half), the sampled logits equal AR, the greedy
//!   ones equal their own earlier greedy twin. Under `GroupedExact` there is one recipe: the
//!   three phases share the two keys of the ring halves and none is recorded anew.

use hipfire_arch_qwen4::bundle::{Moe35bVerifyPlan, Qwen4Bundle, Qwen4TargetIntent};
use hipfire_arch_qwen4::lab_route;
use hipfire_arch_qwen4::mtp_spec::{
    build_qwen4_mtp_speculator, qwen4_mtp_sampled_decision, Qwen4MtpDrafter,
};
use hipfire_arch_qwen4::wide_verify_oracle as oracle;
use hipfire_arch_qwen4::{GdnStateFormat, Qwen4KvBackend};
use hipfire_dispatch::pipeline::gu_screen;
use hipfire_loader::{load_qwen4_rank, Qwen4RankShared, Qwen4SessionSeed};
use hipfire_runtime::hfq::HfqFile;
use hipfire_runtime::loader_api::{ModelSource, SpecLoadCfg};
use hipfire_runtime::spec::{
    MtpDrafter, RowPick, SpecAdvance, SpecRequestConfig, SpecScratch, SpecTarget,
};
use hipfire_runtime::tokenizer::Tokenizer;
use rdna_compute::{DType, Gpu, GpuTensor};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

const MODEL_ENV: &str = "HIPFIRE_MTP_IDENTITY_MODEL";
const OUT_ENV: &str = "HIPFIRE_SAMPLED_MTP_OUT";
const STATE_ENV: &str = "HIPFIRE_GDN_TEST_STATE_QUANT";
const BACKEND_ENV: &str = "HIPFIRE_REPLAY_BACKEND";
const MAX_SEQ: usize = 8192;
/// The load's draft width: windows of up to `MAX_K + 1 = 8` rows.
const MAX_K: usize = 7;
const MAX_ROWS: usize = MAX_K + 1;
/// Consecutive committed windows per (prefix, R): two records per ring half, then replays.
const WINDOWS: usize = 10;
/// A token id no model output equals.
const NO_EOS: u32 = 4_000_000_000;
const LONGCTX_TOKENS: usize = 4096;

/// The RCA fixture prompt (`SAMPLED-MTP-DIVERGENCE.md`): 36 tokens.
const RCA_PROMPT: &str = "Every morning the old man walked down to the river, carrying a small \
wooden stool and a thermos of tea, and sat for an hour watching the water move past the stones.";
/// Source of the `longctx4k` prefix text: the repository's own configuration reference,
/// so the prefix is reproducible from the commit under test and needs no shared path.
const LONGCTX_SOURCE: &str = include_str!("../../../docs/CONFIG.md");
const LONGCTX_LEAD: &str =
    "Read the following document and then answer the question at the end.\n\n";

// ------------------------------------------------------------------------------------------
// Load and rig
// ------------------------------------------------------------------------------------------

/// The launch backend this process runs: `hip` (AR eager) or `auto` (AR under its
/// retained tape). The verify windows run through their retained keys under both.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Backend {
    Hip,
    Auto,
}

impl Backend {
    fn name(self) -> &'static str {
        match self {
            Backend::Hip => "hip",
            Backend::Auto => "auto",
        }
    }

    fn from_env() -> Backend {
        match std::env::var(BACKEND_ENV).as_deref().map(str::to_ascii_lowercase).as_deref() {
            Ok("hip") | Ok("off") => Backend::Hip,
            Ok("auto") | Ok("redline") => Backend::Auto,
            other => panic!(
                "{BACKEND_ENV} must be set to hip or auto for this test (the AR-eager and the AR-under-tape arms are separate processes), got {other:?}"
            ),
        }
    }
}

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

/// A prefix the arms start from.
struct Prefix {
    name: &'static str,
    tokens: Vec<u32>,
}

fn prefixes(tokenizer: &Tokenizer) -> Vec<Prefix> {
    let rca = tokenizer.encode(RCA_PROMPT);
    assert_eq!(rca.len(), 36, "the RCA fixture is a 36-token prompt");
    let mut long = tokenizer.encode(&format!("{LONGCTX_LEAD}{LONGCTX_SOURCE}"));
    assert!(
        long.len() >= LONGCTX_TOKENS,
        "the longctx4k source holds only {} tokens",
        long.len()
    );
    long.truncate(LONGCTX_TOKENS);
    vec![
        Prefix {
            name: "rca36",
            tokens: rca,
        },
        Prefix {
            name: "longctx4k",
            tokens: long,
        },
    ]
}

/// The sampled request of the windows under test.
fn sampled_request(seed: u64) -> SpecRequestConfig {
    SpecRequestConfig {
        temp: 0.7,
        top_k: Some(20),
        top_p: 0.95,
        rng_seed: seed,
        stop_sequences: true,
        ..SpecRequestConfig::default()
    }
}

fn greedy_request() -> SpecRequestConfig {
    SpecRequestConfig {
        temp: 0.0,
        rng_seed: 1,
        stop_sequences: true,
        ..SpecRequestConfig::default()
    }
}

/// The drafter the product loader would build for this load (production admission:
/// `build_qwen4_mtp_speculator` with the load's GDN format and verify plan), taken out
/// of its speculator box so the test can drive windows directly. The box keeps a
/// bare placeholder.
fn production_drafter(
    bundle: &Qwen4Bundle,
    tokenizer: &Tokenizer,
    gpu: &Gpu,
    cell_table_lifted: bool,
) -> Qwen4MtpDrafter {
    let verify_rows = oracle::dev_effective_row_exact_rows(bundle, gpu);
    let mut speculator = build_qwen4_mtp_speculator(
        MAX_K,
        None,
        MAX_SEQ,
        tokenizer.special_token_id("<|im_end|>"),
        tokenizer.special_token_id("</think>"),
        None,
        false,
        (verify_rows, bundle.spec_verify_rows_cap()),
        // A cell the (empty) table has not qualified takes the sampled decision as for a qualified
        // one for this acceptance run: the one lifted input, every other is the load's own.
        if cell_table_lifted {
            qwen4_mtp_sampled_decision(
                bundle.state_format().gdn,
                &bundle.config.profile,
                bundle.moe35b_verify_plan(),
                true,
            )
        } else {
            bundle.sampled_mtp_decision()
        },
        None,
    );
    let drafter = speculator
        .drafter_any_mut()
        .and_then(|any| any.downcast_mut::<Qwen4MtpDrafter>())
        .expect("the production speculator wraps the native Qwen4 MTP drafter");
    std::mem::replace(drafter, Qwen4MtpDrafter::new(MAX_K, MAX_SEQ, None))
}

/// The verify window's few-row routed kernels on exact gfx1201 (`moe_decode_lanes.rs`): the
/// rows router, the dedup gate/up and the dedup down with its combine. A BatchedRows run on
/// gfx1201 must launch every one of them, else its windows ran the per-row program and the
/// gates did not measure the few-row path.
const FEW_ROW_KERNELS: [&str; 4] = [
    rdna_compute::moe_decode_lanes::QWEN4_ROUTER_BF16RT_ROWS,
    rdna_compute::moe_decode_lanes::QWEN4_GATE_UP_DEDUP_BF16RT_ROWS,
    rdna_compute::moe_decode_lanes::QWEN4_DOWN_DEDUP_BF16RT_ROWS,
    rdna_compute::moe_decode_lanes::QWEN4_DOWN_COMBINE_BF16RT_ROWS,
];

struct Rig {
    bundle: Qwen4Bundle,
    gpu: Gpu,
    drafter: Qwen4MtpDrafter,
    scratch: Box<dyn SpecScratch>,
    logits: GpuTensor,
    /// One wide hidden row the AR forwards stage through (allocated once, before any tape).
    hidden_stage: GpuTensor,
    backend: Backend,
    vocab: usize,
    wide: usize,
    layers: usize,
    /// Retained AR replays of `ar_step` so far, one observation window per forward.
    ar_replays: u64,
    forced_plan: bool,
    /// Beta's grouped route (verify plan `Unqualified`): its AR twins prefill greedy.
    grouped: bool,
    out: Option<PathBuf>,
    state_tag: &'static str,
    prefixes: Vec<Prefix>,
    lines: Vec<String>,
    failures: Vec<String>,
    /// Launches of each [`FEW_ROW_KERNELS`] entry so far (eager and recording windows; a
    /// replay relaunches the recorded ones without the launch funnel).
    few_row_launches: Arc<[AtomicU64; 4]>,
}

fn rig(name: &str) -> Rig {
    rig_with_plan(name, false)
}

/// `grouped`: the load runs beta's grouped route: verify plan `Unqualified`, intent never
/// set, no row-exact recipe anywhere (the plan every unqualified load keeps).
fn rig_with_plan(name: &str, grouped: bool) -> Rig {
    let model = std::env::var(MODEL_ENV)
        .unwrap_or_else(|_| panic!("{MODEL_ENV} must name the 35B-A3B artifact"));
    let backend = Backend::from_env();
    let (state_quant, want_gdn) = state_request();
    let (mut bundle, mut gpu, tokenizer) = load(&model, state_quant);
    // The daemon's post-load replay default (`configure_load_replay_and_lanes`): PM4 for the
    // retained AR tape under `auto`; an explicit backend (`hip`) keeps its own setting. With
    // the native MTP drafter the daemon picks this default on gfx1151 only
    // (`retained_redline_default`).
    gpu.replay.configure_model_default(backend == Backend::Auto);
    assert_eq!(
        bundle.state_format().gdn,
        want_gdn,
        "{STATE_ENV} resolved to another GDN state format"
    );
    assert!(
        bundle.config.profile.is_moe_35b(),
        "the artifact is not the 35B-A3B profile"
    );
    let resolved = match gpu.replay.request() {
        rdna_compute::replay::ReplayBackendRequest::Hip => Backend::Hip,
        rdna_compute::replay::ReplayBackendRequest::Auto => Backend::Auto,
        other => panic!("replay backend {other:?} is not an arm of this test"),
    };
    assert_eq!(
        resolved, backend,
        "{BACKEND_ENV} resolved to another backend"
    );

    // The grouped-route test forces the Unqualified plan; every other test runs the plan the
    // load qualified (no lab override). The cell table starts empty, so `cell_qualified` is
    // false and the sampled admission is taken as for a qualified cell for this acceptance
    // run only.
    let forced_plan = !grouped && !bundle.moe35b_cell_qualified();
    if grouped {
        bundle
            .lab_force_moe35b_verify_plan(Moe35bVerifyPlan::Unqualified)
            .expect("force the Unqualified verify plan");
        assert_eq!(bundle.moe35b_verify_plan(), Moe35bVerifyPlan::Unqualified);
    } else {
        match bundle.moe35b_verify_plan() {
            Moe35bVerifyPlan::BatchedRows { max_rows }
            | Moe35bVerifyPlan::DecodeRows { max_rows }
            | Moe35bVerifyPlan::GroupedExact { max_rows }
                if usize::from(max_rows) >= MAX_ROWS => {}
            other => panic!("the load's verify plan {other:?} does not cover {MAX_ROWS} rows"),
        }
    }
    oracle::dev_arm_row_capture(&mut bundle, &mut gpu, MAX_ROWS).expect("arm the row capture");

    let chunk = bundle.spec_chunk_rows().expect("chunk rows").max(MAX_ROWS);
    let scratch = SpecTarget::new_spec_scratch(&mut bundle, &mut gpu, chunk).expect("scratch");
    let vocab = bundle.config.vocab_size;
    let wide = bundle.config.hc_count * bundle.config.hidden_size;
    let layers = bundle.config.num_hidden_layers;
    let logits = gpu.zeros(&[vocab], DType::F32).expect("logits tensor");
    let hidden_stage = gpu
        .zeros(&[wide], DType::F32)
        .expect("hidden staging tensor");
    let drafter = production_drafter(&bundle, &tokenizer, &gpu, forced_plan);
    if forced_plan {
        println!("ADMISSION cell table is empty: the sampled decision is taken as for a qualified cell, for this acceptance run only");
    }
    let prefixes = prefixes(&tokenizer);
    let state_tag = match want_gdn {
        GdnStateFormat::F32 => "fp32",
        _ => "q8",
    };
    let few_row_launches: Arc<[AtomicU64; 4]> = Arc::default();
    let counts = Arc::clone(&few_row_launches);
    gpu.set_lab_launch_observer(Some(Arc::new(
        move |_gpu: &Gpu, launch: &rdna_compute::LabLaunchWitness<'_>| {
            if let Some(i) = FEW_ROW_KERNELS.iter().position(|k| *k == launch.symbol) {
                counts[i].fetch_add(1, Ordering::Relaxed);
            }
            Ok(())
        },
    )));
    let mut rig = Rig {
        bundle,
        gpu,
        drafter,
        scratch,
        logits,
        hidden_stage,
        backend,
        vocab,
        wide,
        layers,
        ar_replays: 0,
        forced_plan,
        grouped,
        out: std::env::var(OUT_ENV).ok().map(PathBuf::from),
        state_tag,
        prefixes,
        lines: Vec::new(),
        failures: Vec::new(),
        few_row_launches,
    };
    let setup = format!(
        "SETUP test={name} arch={} gdn={:?} backend={} transport={} plan={:?} admission_bypass_unqualified_cell={} cell_qualified={} ring_rows={} layers={layers} vocab={vocab} wide={wide}",
        rig.gpu.arch,
        rig.bundle.state_format().gdn,
        backend.name(),
        rig.gpu.replay.transport_name(),
        rig.bundle.moe35b_verify_plan(),
        rig.forced_plan,
        rig.bundle.moe35b_cell_qualified(),
        oracle::dev_row_capture_rows(&rig.bundle),
    );
    rig.emit(setup);
    rig
}

impl Rig {
    fn emit(&mut self, line: String) {
        println!("{line}");
        self.lines.push(line);
    }

    fn fail(&mut self, line: String) {
        println!("FAIL {line}");
        self.lines.push(format!("FAIL {line}"));
        self.failures.push(line);
    }

    fn finish(mut self, name: &str) {
        // The few-row path is the one the gates measure on a gfx1201 BatchedRows load: its
        // kernels must have launched (a refused admission falls back to the per-row program
        // silently, and that program passes the same gates).
        let launches: Vec<u64> = self
            .few_row_launches
            .iter()
            .map(|n| n.load(Ordering::Relaxed))
            .collect();
        let few_row_expected = !self.grouped
            && self.gpu.arch_caps.is_gfx1201()
            && matches!(
                self.bundle.moe35b_verify_plan(),
                Moe35bVerifyPlan::BatchedRows { .. }
            );
        self.emit(format!(
            "FEW-ROW-KERNELS expected={few_row_expected} {}",
            FEW_ROW_KERNELS
                .iter()
                .zip(&launches)
                .map(|(k, n)| format!("{k}={n}"))
                .collect::<Vec<_>>()
                .join(" ")
        ));
        if few_row_expected {
            for (kernel, n) in FEW_ROW_KERNELS.iter().zip(&launches) {
                if *n == 0 {
                    self.fail(format!("{kernel} never launched on the BatchedRows plan"));
                }
            }
        }
        if let Some(dir) = &self.out {
            std::fs::create_dir_all(dir).expect("out dir");
            let path = dir.join(format!(
                "{name}-{}-{}.tsv",
                self.state_tag,
                self.backend.name()
            ));
            std::fs::write(&path, self.lines.join("\n")).expect("write receipt");
        }
        let failures = std::mem::take(&mut self.failures);
        let Rig {
            bundle,
            mut gpu,
            logits,
            hidden_stage,
            ..
        } = self;
        let _ = gpu.free_tensor(logits);
        let _ = gpu.free_tensor(hidden_stage);
        let _ = bundle.free_gpu(&mut gpu);
        assert!(
            failures.is_empty(),
            "{name}: {} failures, first: {:#?}",
            failures.len(),
            &failures[..failures.len().min(12)]
        );
    }

    /// Fresh target and head state at the prefix, through the drafter's production
    /// prefill; returns the first token.
    fn prefill(&mut self, prefix: &[u32], request: SpecRequestConfig) -> u32 {
        MtpDrafter::configure_request(&mut self.drafter, request);
        self.drafter
            .mtp_prefill(
                &mut self.gpu,
                &mut self.bundle,
                prefix,
                prefix,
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

    fn intent_is_clear(&mut self, what: &str) {
        let intent = self.bundle.target_intent();
        if intent != Qwen4TargetIntent::Ordinary {
            self.fail(format!("{what}: intent latch left at {intent:?}"));
            self.bundle.set_target_intent(Qwen4TargetIntent::Ordinary);
        }
    }

    /// One AR forward of `token` through the production object: the logits row and the
    /// wide hidden row the forward left, as raw bits.
    fn ar_step(&mut self, token: u32) -> (Vec<u32>, Vec<u32>) {
        // One observation window per forward, opened before it and closed after it. A re-arm
        // (`rearm_after_layout_growth`, the longctx4k QSA growth) inside the forward resets
        // the window in place, so the forward counts only the replays after the re-arm; that
        // reset is pre-existing and unchanged (HIPF-1640 N1). A tape swap
        // (`select_retained_tape`) moves the open window to the incoming controller
        // (HIPF-1572), so every replay in the window belongs to this forward. A one-row
        // forward replays at most once, so a count above 1 is a miscount, and a single replay
        // must sit at `position`.
        let position = self.position();
        self.gpu.replay.begin_replay_observation_window();
        self.bundle
            .forward_token(&mut self.gpu, token, &self.logits, None)
            .expect("forward_token");
        let obs = self.gpu.replay.replay_observation();
        self.gpu.replay.begin_replay_observation_window();
        if obs.count > 1 {
            self.fail(format!(
                "AR forward of token {token} at {position}: {} retained replays in one forward ({obs:?})",
                obs.count
            ));
        }
        if obs.count == 1
            && (obs.first_position != Some(position) || obs.last_position != Some(position))
        {
            self.fail(format!(
                "AR forward of token {token} at {position}: replay at {:?}..{:?}, not at {position} ({obs:?})",
                obs.first_position, obs.last_position
            ));
        }
        self.ar_replays += obs.count;
        let logits = self
            .gpu
            .download_f32(&self.logits)
            .expect("download logits");
        let hidden = oracle::dev_ar_hidden_row(&self.bundle, &mut self.gpu, &self.hidden_stage)
            .expect("AR hidden");
        (bits(&logits), bits(&hidden))
    }

    /// The AR chain over `tokens` from a fresh prefill of `prefix`: row `i` is the
    /// output of consuming `tokens[i]`.
    fn ar_over(&mut self, prefix: &[u32], tokens: &[u32]) -> ArChain {
        self.prefill(prefix, self.plain_request());
        let mut chain = ArChain::default();
        for &token in tokens {
            let (logits, hidden) = self.ar_step(token);
            chain.logits.push(logits);
            chain.hidden.push(hidden);
        }
        chain.tokens = tokens.to_vec();
        chain
    }

    /// The greedy teacher-forced AR chain of `len` consumed tokens, `[seed, argmax, ...]`.
    fn ar_greedy(&mut self, prefix: &[u32], len: usize) -> ArChain {
        let first = self.prefill(prefix, self.plain_request());
        let mut tokens = vec![first];
        let mut chain = ArChain::default();
        for i in 0..len {
            let (logits, hidden) = self.ar_step(tokens[i]);
            if i + 1 < len {
                let row: Vec<f32> = logits.iter().map(|b| f32::from_bits(*b)).collect();
                tokens.push(argmax(&row));
            }
            chain.logits.push(logits);
            chain.hidden.push(hidden);
        }
        chain.tokens = tokens;
        chain
    }

    /// `(records, replays, replay_hip_launches)` summed over the verify keys of `rows` rows.
    fn key_counts(&self, rows: usize) -> (u32, u32, u64) {
        self.bundle
            .lab_verify_key_report()
            .map(|(keys, _)| {
                keys.iter()
                    .filter(|(r, _, _)| *r == rows)
                    .fold((0, 0, 0), |acc, (_, _, s)| {
                        (
                            acc.0 + s.records,
                            acc.1 + s.replays,
                            acc.2 + s.replay_hip_launches,
                        )
                    })
            })
            .unwrap_or((0, 0, 0))
    }

    /// Every verify key as `(rows, identity, records, replays)`, in creation order.
    fn key_table(&self) -> Vec<(usize, usize, u32, u32)> {
        self.bundle
            .lab_verify_key_report()
            .map(|(keys, _)| {
                keys.iter()
                    .map(|(r, id, s)| (*r, *id, s.records, s.replays))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// The wide hidden rows the last verify wrote, as raw bits.
    fn window_hidden(&mut self, rows: usize) -> Vec<u32> {
        let regions = self.bundle.lab_window_regions(rows);
        let (_, view) = regions
            .iter()
            .find(|(name, _)| name == "spec_hidden")
            .expect("the window's spec_hidden region");
        let host = self.gpu.download_f32(view).expect("download hidden");
        assert_eq!(host.len(), rows * self.wide, "hidden rows");
        bits(&host)
    }
}

/// An AR chain: the consumed tokens, and per consumed token the output logits and wide
/// hidden bits.
#[derive(Default, Clone)]
struct ArChain {
    tokens: Vec<u32>,
    logits: Vec<Vec<u32>>,
    hidden: Vec<Vec<u32>>,
}

impl ArChain {
    fn save(&self, path: &Path) {
        let mut out = Vec::new();
        out.extend_from_slice(&(self.tokens.len() as u32).to_le_bytes());
        for token in &self.tokens {
            out.extend_from_slice(&token.to_le_bytes());
        }
        for part in [&self.logits, &self.hidden] {
            for row in part {
                out.extend_from_slice(&(row.len() as u32).to_le_bytes());
                for word in row {
                    out.extend_from_slice(&word.to_le_bytes());
                }
            }
        }
        std::fs::write(path, out).expect("write AR reference");
    }

    fn load(path: &Path, rows: usize) -> Option<ArChain> {
        let bytes = std::fs::read(path).ok()?;
        let mut at = 0usize;
        let mut next = |bytes: &[u8]| -> Option<u32> {
            let word = bytes.get(at..at + 4)?;
            at += 4;
            Some(u32::from_le_bytes(word.try_into().ok()?))
        };
        let count = next(&bytes)? as usize;
        let mut chain = ArChain::default();
        for _ in 0..count {
            chain.tokens.push(next(&bytes)?);
        }
        for part in 0..2 {
            for _ in 0..rows {
                let len = next(&bytes)? as usize;
                let mut row = Vec::with_capacity(len);
                for _ in 0..len {
                    row.push(next(&bytes)?);
                }
                if part == 0 {
                    chain.logits.push(row);
                } else {
                    chain.hidden.push(row);
                }
            }
        }
        Some(chain)
    }
}

/// A sealed prefill MoE call of the grouped few-row chain that carries the exact program: not
/// the grouped FP16 WMMA route and not the expert IU4 numerics (`lab_route_label`).
fn row_exact_prefill_label(label: &str) -> bool {
    label.starts_with("prefill")
        && label.contains("grouped_fp16=false")
        && label.ends_with("expert_iu4_numerics=None")
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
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

/// Positions at which two bit rows differ.
fn word_diffs(a: &[u32], b: &[u32]) -> Vec<usize> {
    assert_eq!(a.len(), b.len(), "compared rows differ in length");
    a.iter()
        .zip(b)
        .enumerate()
        .filter(|(_, (x, y))| x != y)
        .map(|(i, _)| i)
        .collect()
}

// ------------------------------------------------------------------------------------------
// G1
// ------------------------------------------------------------------------------------------

/// What one native verify window observed.
struct Observed {
    logits: Vec<u32>,
    hidden: Vec<u32>,
    /// `(layer, rows sealed, label)` per sealed MoE call the window built.
    routes: Vec<(usize, usize, String)>,
    class: Class,
    half: Option<u8>,
    replay_hip_launches: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, PartialOrd, Ord)]
enum Class {
    /// The window recorded into its retained key.
    Record,
    /// The window replayed its retained key.
    Replay,
    /// The window ran the eager program (keys paused or no key).
    Eager,
}

impl Rig {
    /// One native verify window of `block` at the live position, under `intent`; the
    /// window is left open (snapshot ticket active), the caller commits or abandons.
    fn verify_window(&mut self, block: &[u32], intent: Qwen4TargetIntent) -> Observed {
        let rows = block.len();
        let position = self.position();
        let half = self.bundle.state.lab_next_verify_ring_half();
        let before = self.key_counts(rows);
        let _ = lab_route::take_routes();
        let prior = self.bundle.set_target_intent(intent);
        let logits = SpecTarget::verify_block_logits(
            &mut self.bundle,
            &mut self.gpu,
            block,
            position,
            self.scratch.as_mut(),
            None,
        );
        self.bundle.set_target_intent(prior);
        let logits = logits.expect("verify block logits");
        let hidden = self.window_hidden(rows);
        let routes = lab_route::take_routes();
        let after = self.key_counts(rows);
        let class = if after.1 > before.1 {
            Class::Replay
        } else if after.0 > before.0 {
            Class::Record
        } else {
            Class::Eager
        };
        Observed {
            logits: bits(&logits),
            hidden,
            routes,
            class,
            half,
            replay_hip_launches: after.2 - before.2,
        }
    }

    fn commit_keep_one(&mut self, block: &[u32], position: usize) {
        SpecTarget::commit_prefix(
            &mut self.bundle,
            &mut self.gpu,
            block,
            0,
            position,
            self.scratch.as_mut(),
        )
        .expect("commit keep 1");
    }

    /// Compare window rows with the AR chain rows starting at `base`; returns the number
    /// of mismatching words in (logits, hidden).
    fn compare_window(
        &self,
        obs: &Observed,
        rows: usize,
        chain: &ArChain,
        base: usize,
    ) -> (usize, usize) {
        let (mut bad_logits, mut bad_hidden) = (0, 0);
        for r in 0..rows {
            let got = &obs.logits[r * self.vocab..(r + 1) * self.vocab];
            bad_logits += word_diffs(got, &chain.logits[base + r]).len();
            let got = &obs.hidden[r * self.wide..(r + 1) * self.wide];
            bad_hidden += word_diffs(got, &chain.hidden[base + r]).len();
        }
        (bad_logits, bad_hidden)
    }

    /// The load runs the grouped few-row program as its exact plan ([`Moe35bVerifyPlan::GroupedExact`],
    /// gfx1151): one recipe, one key set, the seed-matched split gate/up inside the grouped MoE.
    fn grouped_exact(&self) -> bool {
        matches!(
            self.bundle.moe35b_verify_plan(),
            Moe35bVerifyPlan::GroupedExact { .. }
        )
    }

    /// The route proof of one window of `rows` rows built under the exact recipe.
    fn route_proof(&self, obs: &Observed, rows: usize) -> Result<String, String> {
        let decode = obs
            .routes
            .iter()
            .filter(|(_, sealed, label)| *sealed == 1 && label.starts_with("decode"))
            .count();
        let other = obs.routes.len() - decode;
        match obs.class {
            Class::Replay => {
                if obs.replay_hip_launches != 0 {
                    return Err(format!(
                        "replayed window made {} HIP launches",
                        obs.replay_hip_launches
                    ));
                }
                if let Some((layer, sealed, label)) =
                    obs.routes.iter().find(|(_, _, l)| l.starts_with("prefill"))
                {
                    return Err(format!(
                        "replayed window sealed a prefill MoE call (layer {layer} rows {sealed}: {label})"
                    ));
                }
                Ok(format!(
                    "replay launches=0 routes_built={}",
                    obs.routes.len()
                ))
            }
            Class::Eager if rows == 1 && obs.routes.is_empty() => {
                // A one-row window may run the AR body: no program is built, nothing to count.
                Ok("R1 window built no program (AR body)".to_string())
            }
            Class::Record | Class::Eager if self.grouped_exact() && rows >= 2 => {
                // The grouped few-row chain: one sealed prefill MoE call of the window's rows per
                // layer, never the grouped FP16 WMMA or expert IU4 route, no decode call.
                let calls = obs
                    .routes
                    .iter()
                    .filter(|(_, sealed, label)| *sealed == rows && row_exact_prefill_label(label))
                    .count();
                if calls != self.layers || obs.routes.len() != calls {
                    return Err(format!(
                        "window sealed {calls} row-exact grouped MoE calls of {rows} rows among {} sealed calls, wanted {} (one per layer, nothing else)",
                        obs.routes.len(),
                        self.layers
                    ));
                }
                let mut seen: Vec<usize> = obs.routes.iter().map(|(l, _, _)| *l).collect();
                seen.sort_unstable();
                seen.dedup();
                if seen.len() != self.layers {
                    return Err(format!(
                        "route log covers {} layers of {}",
                        seen.len(),
                        self.layers
                    ));
                }
                Ok(format!("grouped-exact x{}", self.layers))
            }
            Class::Record | Class::Eager => {
                let want = rows * self.layers;
                if decode != want || other != 0 {
                    return Err(format!(
                        "window sealed {decode} single-row decode MoE calls and {other} others, wanted {rows} x {} = {want} decode",
                        self.layers
                    ));
                }
                let mut seen: Vec<usize> = obs.routes.iter().map(|(l, _, _)| *l).collect();
                seen.sort_unstable();
                seen.dedup();
                if seen.len() != self.layers {
                    return Err(format!(
                        "route log covers {} layers of {}",
                        seen.len(),
                        self.layers
                    ));
                }
                Ok(format!("decode x{rows}x{}", self.layers))
            }
        }
    }

    /// The AR references of one prefix: the live chain of this process (three passes,
    /// bit-equal), and under `auto` the eager one the `hip` process saved.
    fn g1_references(&mut self, index: usize) -> (ArChain, Option<ArChain>) {
        let prefix = self.prefixes[index].tokens.clone();
        let name = self.prefixes[index].name;
        let len = WINDOWS + MAX_ROWS;
        let replays_before = self.ar_replays;
        let first = self.ar_greedy(&prefix, len);
        let mut passes = vec![first.clone()];
        for _ in 0..2 {
            let again = self.ar_over(&prefix, &first.tokens);
            passes.push(again);
        }
        let replays = self.ar_replays - replays_before;
        for (i, pass) in passes.iter().enumerate().skip(1) {
            let bad: usize = (0..len)
                .map(|row| {
                    word_diffs(&pass.logits[row], &first.logits[row]).len()
                        + word_diffs(&pass.hidden[row], &first.hidden[row]).len()
                })
                .sum();
            if bad != 0 {
                self.fail(format!(
                    "AR chain {name} pass {i} differs from pass 0 in {bad} words"
                ));
            }
        }
        self.emit(format!(
            "AR-CHAIN prefix={name} backend={} rows={len} passes=3 retained_ar_replays={replays} tokens={:?}",
            self.backend.name(),
            first.tokens
        ));
        // Under `auto` the first forward of the three passes records the tape (or re-arms and
        // records it, longctx4k) and each later forward replays it. A later prefix that does
        // not grow the QSA context would replay its first forward too (`3 x len`).
        let want = match self.backend {
            Backend::Hip => 0,
            Backend::Auto => 3 * len as u64 - 1,
        };
        if replays != want {
            self.fail(format!(
                "AR {name}: {replays} retained replays under backend {}, want {want}",
                self.backend.name()
            ));
        }
        let eager_path = self
            .out
            .as_ref()
            .map(|dir| dir.join(format!("g1-ar-eager-{}-{name}.bin", self.state_tag)));
        let eager = match (self.backend, eager_path) {
            (Backend::Hip, Some(path)) => {
                std::fs::create_dir_all(path.parent().unwrap()).expect("out dir");
                first.save(&path);
                None
            }
            (Backend::Hip, None) => None,
            (Backend::Auto, Some(path)) => match ArChain::load(&path, len) {
                Some(eager) => Some(eager),
                None => {
                    self.fail(format!(
                        "AR eager reference {} is missing: run the hip arm first",
                        path.display()
                    ));
                    None
                }
            },
            (Backend::Auto, None) => {
                self.fail(format!(
                    "{OUT_ENV} is required for the auto arm (the eager reference lives there)"
                ));
                None
            }
        };
        if let Some(eager) = &eager {
            if eager.tokens != first.tokens {
                self.fail(format!("AR {name}: eager and tape greedy chains differ"));
            }
            let bad: usize = (0..len)
                .map(|row| {
                    word_diffs(&eager.logits[row], &first.logits[row]).len()
                        + word_diffs(&eager.hidden[row], &first.hidden[row]).len()
                })
                .sum();
            self.emit(format!(
                "AR-EAGER-VS-TAPE prefix={name} mismatching_words={bad}"
            ));
            if bad != 0 {
                self.fail(format!("AR {name}: tape differs from eager in {bad} words"));
            }
        }
        (first, eager)
    }

    /// `WINDOWS` consecutive committed windows of `rows` rows under `intent`, each
    /// compared with the AR chains; returns the classes seen per ring half.
    #[allow(clippy::too_many_arguments)]
    fn g1_windows(
        &mut self,
        prefix_index: usize,
        rows: usize,
        paused: bool,
        chain: &ArChain,
        eager: Option<&ArChain>,
        tally: &mut BTreeMap<(usize, u8, Class), usize>,
    ) {
        let name = self.prefixes[prefix_index].name;
        let prefix = self.prefixes[prefix_index].tokens.clone();
        let tag = if paused { "paused" } else { "keys" };
        let seed = self.prefill(&prefix, sampled_request(1));
        assert_eq!(seed, chain.tokens[0], "the prefill seed repeats");
        self.bundle
            .lab_pause_verify_keys(paused)
            .unwrap_or_else(|why| {
                // `Err`: the load armed no verify key at all; every window runs eagerly.
                if rows >= 2 {
                    println!("note: keys not armed ({why})");
                }
            });
        for w in 0..WINDOWS {
            let position = self.position();
            let block: Vec<u32> = chain.tokens[w..w + rows].to_vec();
            let obs = self.verify_window(&block, Qwen4TargetIntent::NativeExact);
            self.intent_is_clear("native window");
            let (bad_l, bad_h) = self.compare_window(&obs, rows, chain, w);
            let (eager_l, eager_h) = match eager {
                Some(eager) => self.compare_window(&obs, rows, eager, w),
                None => (0, 0),
            };
            let proof = self.route_proof(&obs, rows);
            let half = obs.half.unwrap_or(2);
            *tally.entry((rows, half, obs.class)).or_default() += 1;
            self.emit(format!(
                "G1 prefix={name} {tag} R={rows} window={w} half={half} class={:?} logits_bad_words={bad_l} hidden_bad_words={bad_h} vs_eager_logits={eager_l} vs_eager_hidden={eager_h} route={}",
                obs.class,
                match &proof {
                    Ok(ok) => ok.clone(),
                    Err(why) => format!("PROOF-FAILED {why}"),
                }
            ));
            if bad_l != 0 || bad_h != 0 || eager_l != 0 || eager_h != 0 {
                self.fail(format!(
                    "G1 {name} {tag} R={rows} window={w} half={half} {:?}: logits {bad_l}/{} words, hidden {bad_h}/{} words differ from AR (eager ref {eager_l}/{eager_h})",
                    obs.class,
                    rows * self.vocab,
                    rows * self.wide
                ));
            }
            if let Err(why) = proof {
                self.fail(format!(
                    "G1 {name} {tag} R={rows} window={w} route proof: {why}"
                ));
            }
            self.commit_keep_one(&block, position);
        }
        let _ = self.bundle.lab_pause_verify_keys(false);
    }

    /// The grouped recipe (intent `Ordinary`, keys paused) must differ from AR on the fixture;
    /// where the exact plan is the grouped program (gfx1151) the control is the incumbent
    /// split gate/up (lab switch), whose seeds differ from the single-row decode.
    fn g1_negative_control(&mut self, chain: &ArChain) {
        let incumbent = self.grouped_exact();
        gu_screen::set_incumbent_control(incumbent);
        let prefix = self.prefixes[0].tokens.clone();
        let mut differing = 0usize;
        let mut prefill_calls = 0usize;
        for rows in [2usize, 3, 4, 8] {
            self.prefill(&prefix, sampled_request(1));
            let _ = self.bundle.lab_pause_verify_keys(true);
            let block: Vec<u32> = chain.tokens[..rows].to_vec();
            let obs = self.verify_window(&block, Qwen4TargetIntent::Ordinary);
            let (bad_l, bad_h) = self.compare_window(&obs, rows, chain, 0);
            let grouped = obs
                .routes
                .iter()
                .filter(|(_, _, l)| l.starts_with("prefill"))
                .count();
            self.emit(format!(
                "NEGATIVE-CONTROL grouped incumbent_split={incumbent} R={rows} logits_bad_words={bad_l} hidden_bad_words={bad_h} prefill_route_calls={grouped}"
            ));
            differing += bad_l + bad_h;
            prefill_calls += grouped;
            self.bundle
                .abandon_verify(&mut self.gpu, self.scratch.as_mut())
                .expect("abandon");
            let _ = self.bundle.lab_pause_verify_keys(false);
        }
        gu_screen::set_incumbent_control(false);
        if differing == 0 {
            self.fail(format!(
                "negative control: the {} matched AR on the fixture, the oracle cannot fail",
                if incumbent {
                    "incumbent split gate/up"
                } else {
                    "grouped recipe"
                }
            ));
        }
        if prefill_calls == 0 {
            self.fail(
                "negative control: the Ordinary windows never sealed the grouped prefill route"
                    .into(),
            );
        }
    }
}

#[test]
#[ignore = "needs a HIP GPU and the 35B-A3B artifact, inside a fabric hold"]
fn g1_native_verify_equals_ar() {
    let mut rig = rig("g1_native_verify_equals_ar");
    let mut tally: BTreeMap<(usize, u8, Class), usize> = BTreeMap::new();
    for index in 0..rig.prefixes.len() {
        let (chain, eager) = rig.g1_references(index);
        for rows in 1..=MAX_ROWS {
            for paused in [false, true] {
                rig.g1_windows(index, rows, paused, &chain, eager.as_ref(), &mut tally);
            }
        }
        if index == 0 {
            rig.g1_negative_control(&chain);
        }
    }
    // Route-proof coverage of every (R >= 2, ring half), in both arms.
    let summary: Vec<String> = tally
        .iter()
        .map(|((rows, half, class), n)| format!("R={rows}/half={half}/{class:?}={n}"))
        .collect();
    rig.emit(format!("G1-CLASSES {}", summary.join(" ")));
    // The verify keys record on their own PM4 controllers under either backend (the backend decides the
    // AR body only), so every (R >= 2, ring half) must have recorded and replayed in both arms.
    for rows in 2..=MAX_ROWS {
        for half in 0..2u8 {
            for class in [Class::Record, Class::Replay] {
                if !tally.contains_key(&(rows, half, class)) {
                    rig.fail(format!("no {class:?} window at R={rows} ring half {half}"));
                }
            }
        }
    }
    rig.finish("g1");
}

// ------------------------------------------------------------------------------------------
// G2
// ------------------------------------------------------------------------------------------

/// One drafter window: forced draft count and forced accepted-draft count.
#[derive(Clone, Copy, Debug)]
struct Win {
    drafts: usize,
    accept: usize,
}

/// The state a script of drafter windows leaves: the tokens the target consumed and the
/// pending (committed, unconsumed) token.
struct Left {
    /// Tokens the target consumed, `[seed, ...]`.
    consumed: Vec<u32>,
    pending: u32,
    committed: Vec<Vec<u32>>,
}

impl Rig {
    fn drafter_window(
        &mut self,
        win: Win,
        position: usize,
        seed: u32,
        emitted: &[u32],
        eos: u32,
    ) -> Result<Vec<u32>, String> {
        self.drafter.lab_force_window_drafts(Some(win.drafts))?;
        self.drafter.lab_force_window_accept(Some(win.accept));
        let window = self.drafter.mtp_step(
            &mut self.gpu,
            &mut self.bundle,
            position,
            seed,
            emitted,
            win.drafts,
            eos,
            None,
        )?;
        self.intent_is_clear("drafter window");
        if window.drafts_generated != win.drafts {
            return Err(format!(
                "window drafted {} (wanted {})",
                window.drafts_generated, win.drafts
            ));
        }
        Ok(window.committed)
    }

    /// Fresh prefill, then the `script` of forced windows (sampled request); with `want_half`
    /// the ring half the LAST window writes is arranged first by two-row full-keep windows.
    fn run_script(
        &mut self,
        prefix: &[u32],
        want_half: Option<u8>,
        script: &[Win],
        request: SpecRequestConfig,
        eos: u32,
    ) -> Result<Left, String> {
        let seed0 = self.prefill(prefix, request);
        // The prompt's own prefill sealed grouped prefill MoE calls: the route proof starts here.
        let _ = lab_route::take_routes();
        let mut emitted = vec![seed0];
        let mut consumed: Vec<u32> = Vec::new();
        let mut seed = seed0;
        let mut committed_all: Vec<Vec<u32>> = Vec::new();
        let mut run = |rig: &mut Rig,
                       win: Win,
                       emitted: &mut Vec<u32>,
                       seed: &mut u32|
         -> Result<Vec<u32>, String> {
            let position = rig.position();
            let committed = rig.drafter_window(win, position, *seed, emitted, eos)?;
            // The target consumed the seed and the accepted drafts; the last committed token is pending.
            consumed.push(*seed);
            consumed.extend_from_slice(&committed[..committed.len() - 1]);
            emitted.extend_from_slice(&committed);
            *seed = *committed.last().ok_or("empty window")?;
            Ok(committed)
        };
        if let Some(half) = want_half {
            for _ in 0..2 {
                if self.bundle.state.lab_next_verify_ring_half() == Some(half) {
                    break;
                }
                let committed = run(
                    self,
                    Win {
                        drafts: 1,
                        accept: 1,
                    },
                    &mut emitted,
                    &mut seed,
                )?;
                committed_all.push(committed);
            }
            if self.bundle.state.lab_next_verify_ring_half() != Some(half) {
                return Err(format!("could not arrange ring half {half}"));
            }
        }
        for win in script {
            let committed = run(self, *win, &mut emitted, &mut seed)?;
            committed_all.push(committed);
        }
        Ok(Left {
            consumed,
            pending: seed,
            committed: committed_all,
        })
    }

    /// The next two one-row AR forwards from the state `run_script` left: the pending token,
    /// then its greedy successor. Returns the two logits rows as bits and the successor token.
    fn next_two(&mut self, pending: u32) -> (Vec<u32>, Vec<u32>, u32) {
        let (first, _) = self.ar_step(pending);
        let successor = argmax(&first.iter().map(|b| f32::from_bits(*b)).collect::<Vec<_>>());
        let (second, _) = self.ar_step(successor);
        (first, second, successor)
    }

    /// The sequential AR twin of a left state: fresh prefill, `consumed`, the pending token,
    /// its successor. Returns the same triple as [`Self::next_two`].
    fn twin_next_two(&mut self, prefix: &[u32], left: &Left) -> (Vec<u32>, Vec<u32>, u32) {
        self.prefill(prefix, self.plain_request());
        for &token in &left.consumed {
            self.ar_step(token);
        }
        self.next_two(left.pending)
    }

    /// Run `script` and compare the next two AR forwards with the sequential twin.
    fn g2_cell(&mut self, label: &str, prefix_index: usize, want_half: Option<u8>, script: &[Win]) {
        let prefix = self.prefixes[prefix_index].tokens.clone();
        let _ = lab_route::take_routes();
        let left = match self.run_script(
            &prefix,
            want_half,
            script,
            sampled_request(0x5eed_0001),
            NO_EOS,
        ) {
            Ok(left) => left,
            Err(why) => {
                self.fail(format!("G2 {label}: script failed: {why}"));
                return;
            }
        };
        let routes = lab_route::take_routes();
        let grouped_exact = self.grouped_exact();
        let bad_routes = routes
            .iter()
            .filter(|(_, _, l)| {
                l.starts_with("prefill") && !(grouped_exact && row_exact_prefill_label(l))
            })
            .count();
        let (a1, a2, successor) = self.next_two(left.pending);
        let (b1, b2, twin_successor) = self.twin_next_two(&prefix, &left);
        let d1 = word_diffs(&a1, &b1).len();
        let d2 = word_diffs(&a2, &b2).len();
        self.emit(format!(
            "G2 {label} half={want_half:?} script={script:?} consumed={} next1_bad_words={d1} next2_bad_words={d2} non_decode_route_calls={bad_routes}",
            left.consumed.len()
        ));
        if d1 != 0 || d2 != 0 || successor != twin_successor {
            self.fail(format!(
                "G2 {label} half={want_half:?} script={script:?}: next logits differ from sequential AR ({d1}/{d2} words, successor {successor} vs {twin_successor})"
            ));
        }
        if bad_routes != 0 {
            self.fail(format!(
                "G2 {label} {script:?}: {bad_routes} window MoE calls were neither single-row decode nor the row-exact grouped chain of the plan"
            ));
        }
    }
}

#[test]
#[ignore = "needs a HIP GPU and the 35B-A3B artifact, inside a fabric hold"]
fn g2_rollback_matrix() {
    let mut rig = rig("g2_rollback_matrix");
    for half in 0..2u8 {
        for rows in 2..=MAX_ROWS {
            for keep in 1..=rows {
                let label = if keep == rows {
                    "full_keep"
                } else {
                    "partial_keep"
                };
                rig.g2_cell(
                    &format!("rca36 R={rows} keep={keep} {label}"),
                    0,
                    Some(half),
                    &[Win {
                        drafts: rows - 1,
                        accept: keep - 1,
                    }],
                );
            }
        }
        for rows in [4usize, 8] {
            for keep in 1..=rows {
                rig.g2_cell(
                    &format!("longctx4k R={rows} keep={keep}"),
                    1,
                    Some(half),
                    &[Win {
                        drafts: rows - 1,
                        accept: keep - 1,
                    }],
                );
            }
        }
    }
    rig.finish("g2-matrix");
}

#[test]
#[ignore = "needs a HIP GPU and the 35B-A3B artifact, inside a fabric hold"]
fn g2_named_cases() {
    let mut rig = rig("g2_named_cases");

    // RCA W3 history: two R3/keep-1 windows, then the fork the RCA found (R1 versus R2).
    let history = [
        Win {
            drafts: 2,
            accept: 0,
        },
        Win {
            drafts: 2,
            accept: 0,
        },
    ];
    for (name, tail) in [
        ("w3_history_only", None),
        (
            "w3_fork_r1",
            Some(Win {
                drafts: 0,
                accept: 0,
            }),
        ),
        (
            "w3_fork_r2_keep1",
            Some(Win {
                drafts: 1,
                accept: 0,
            }),
        ),
        (
            "w3_fork_r2_keep2",
            Some(Win {
                drafts: 1,
                accept: 1,
            }),
        ),
    ] {
        let mut script = history.to_vec();
        script.extend(tail);
        rig.g2_cell(name, 0, None, &script);
    }

    rig.g2_unarmed_repair();
    rig.g2_eos_pending_terminal_repair();
    rig.g2_repair_sweep();
    rig.finish("g2-named");
}

impl Rig {
    /// An unarmed multi-row forward inside a captured width (the shape of a terminal-repair
    /// replay) runs the exact program eagerly: it never touches a retained key, and its rows
    /// equal the AR chain.
    fn g2_unarmed_repair(&mut self) {
        let prefix = self.prefixes[0].tokens.clone();
        // Make sure the key of every width under test exists and has been used.
        for rows in 2..=5usize {
            let script = [
                Win {
                    drafts: rows - 1,
                    accept: 0,
                },
                Win {
                    drafts: rows - 1,
                    accept: 0,
                },
                Win {
                    drafts: rows - 1,
                    accept: 0,
                },
                Win {
                    drafts: rows - 1,
                    accept: 0,
                },
            ];
            let _ = self.run_script(&prefix, None, &script, sampled_request(7), NO_EOS);
        }
        let chain = self.ar_greedy(&prefix, MAX_ROWS);
        for rows in 2..=5usize {
            self.prefill(&prefix, sampled_request(1));
            let keys_before = self.key_table();
            let _ = lab_route::take_routes();
            let block = chain.tokens[..rows].to_vec();
            let prior = self
                .bundle
                .set_target_intent(Qwen4TargetIntent::NativeExact);
            let result = oracle::dev_unarmed_rows(&mut self.bundle, &mut self.gpu, &block);
            self.bundle.set_target_intent(prior);
            let routes = lab_route::take_routes();
            let keys_after = self.key_table();
            let (_, logits) = match result {
                Ok(ok) => ok,
                Err(why) => {
                    self.fail(format!("unarmed repair R={rows}: {why}"));
                    continue;
                }
            };
            let got = bits(&logits);
            let per_row: Vec<usize> = (0..rows)
                .map(|r| {
                    word_diffs(&got[r * self.vocab..(r + 1) * self.vocab], &chain.logits[r]).len()
                })
                .collect();
            let bad: usize = per_row.iter().sum();
            let grouped_exact = self.grouped_exact();
            let exact_calls = if grouped_exact {
                routes
                    .iter()
                    .filter(|(_, sealed, l)| *sealed == rows && row_exact_prefill_label(l))
                    .count()
            } else {
                routes
                    .iter()
                    .filter(|(_, sealed, l)| *sealed == 1 && l.starts_with("decode"))
                    .count()
            };
            let want_calls = if grouped_exact {
                self.layers
            } else {
                rows * self.layers
            };
            self.emit(format!(
                "G2 unarmed_repair R={rows} logits_bad_words={bad} per_row={per_row:?} exact_route_calls={exact_calls} (want {want_calls}) keys_untouched={}",
                keys_before == keys_after
            ));
            if bad != 0 {
                self.fail(format!(
                    "unarmed repair R={rows}: {bad} logits words differ from AR"
                ));
            }
            if exact_calls != want_calls || routes.len() != exact_calls {
                self.fail(format!(
                    "unarmed repair R={rows}: {exact_calls} exact-route calls of {} sealed calls, wanted {want_calls}",
                    routes.len()
                ));
            }
            if keys_before != keys_after {
                self.fail(format!(
                    "unarmed repair R={rows}: a retained key recorded or replayed"
                ));
            }
            self.intent_is_clear("unarmed repair");
        }
    }

    /// A window whose accepted draft is the EOS: the EOS stays pending (the target consumes
    /// the rows before it), then a terminal repair rebuilds the consumed prefix. The next two
    /// AR forwards equal the sequential chain.
    fn g2_eos_pending_terminal_repair(&mut self) {
        let prefix = self.prefixes[0].tokens.clone();
        for drafts in [3usize, 6] {
            // Learn the drafts of the full-keep window, then make the second accepted draft the EOS.
            let probe = Win {
                drafts,
                accept: drafts,
            };
            let first =
                match self.run_script(&prefix, None, &[probe], sampled_request(0xe05), NO_EOS) {
                    Ok(left) => left,
                    Err(why) => {
                        self.fail(format!("EOS probe window failed: {why}"));
                        continue;
                    }
                };
            let committed = first.committed.last().cloned().unwrap_or_default();
            if committed.len() < 3 {
                self.fail(format!(
                    "EOS probe committed only {} tokens",
                    committed.len()
                ));
                continue;
            }
            let eos = committed[1];
            let at = committed.iter().position(|t| *t == eos).unwrap_or(1);
            self.g2_repair_cell(&format!("eos_pending drafts={drafts}"), probe, eos, at + 1);
        }
    }

    /// Terminal repair at every consumed length of a full-keep R4 window (no EOS): the repaired
    /// state must equal the sequential AR state. Diagnostic breadth for the cases above.
    fn g2_repair_sweep(&mut self) {
        let probe = Win {
            drafts: 3,
            accept: 3,
        };
        for n_rows in 1..=4usize {
            self.g2_repair_cell(
                &format!("sweep R4 consumed={n_rows}"),
                probe,
                NO_EOS,
                n_rows,
            );
        }
    }

    /// One window (`probe` forced drafts, `eos` passed to the window), a terminal repair of its first
    /// `n_rows` committed tokens (the target then consumed the seed and `n_rows - 1` of them; the
    /// last is pending), then the next two AR forwards against the sequential twin.
    fn g2_repair_cell(&mut self, label: &str, probe: Win, eos: u32, n_rows: usize) {
        let prefix = self.prefixes[0].tokens.clone();
        let seed0 = self.prefill(&prefix, sampled_request(0xe05));
        let position = self.position();
        let emitted = vec![seed0];
        let window = match self.drafter_window(probe, position, seed0, &emitted, eos) {
            Ok(window) => window,
            Err(why) => {
                self.fail(format!("{label}: window failed: {why}"));
                return;
            }
        };
        if n_rows == 0 || n_rows > window.len() {
            self.fail(format!(
                "{label}: window committed {} tokens, repair wanted {n_rows}",
                window.len()
            ));
            return;
        }
        let repaired = self.drafter.mtp_repair_terminal_prefix(
            &mut self.gpu,
            &mut self.bundle,
            position,
            seed0,
            &window[..n_rows],
        );
        self.intent_is_clear("terminal repair");
        if !matches!(repaired, Ok(true)) {
            self.fail(format!(
                "{label}: terminal repair of {n_rows} rows returned {repaired:?}"
            ));
            return;
        }
        let mut consumed = vec![seed0];
        consumed.extend_from_slice(&window[..n_rows - 1]);
        let left = Left {
            consumed,
            pending: window[n_rows - 1],
            committed: vec![window.clone()],
        };
        let (a1, a2, successor) = self.next_two(left.pending);
        let (b1, b2, twin_successor) = self.twin_next_two(&prefix, &left);
        let d1 = word_diffs(&a1, &b1).len();
        let d2 = word_diffs(&a2, &b2).len();
        self.emit(format!(
            "G2 terminal_repair {label} window={window:?} eos={eos} consumed_rows={n_rows} next1_bad_words={d1} next2_bad_words={d2}"
        ));
        if d1 != 0 || d2 != 0 || successor != twin_successor {
            self.fail(format!(
                "terminal repair {label}: next logits differ from sequential AR ({d1}/{d2} words)"
            ));
        }
    }
}

/// Beta's grouped route (plan `Unqualified`, intent `Ordinary`, greedy requests): the two shapes
/// of the row-exact named cases, with a grouped oracle. The oracle holds the block shape and the
/// MoE recipe fixed and changes only whether the verify capture is armed: an armed n-row grouped
/// verify kept whole is what an unarmed n-row grouped replay (a terminal repair) must reproduce.
#[test]
#[ignore = "needs a HIP GPU and the 35B-A3B artifact, inside a fabric hold"]
fn g2_grouped_named_cases() {
    let mut rig = rig_with_plan("g2_grouped_named_cases", true);
    rig.g2_grouped_unarmed_vs_armed();
    rig.g2_grouped_terminal_repair();
    rig.finish("g2-grouped-named");
}

impl Rig {
    /// The request a sequential AR twin prefills with: sampled (the AR law under test) on the
    /// row-exact plan, greedy on the grouped route (no sampled decision is admitted there).
    fn plain_request(&self) -> SpecRequestConfig {
        if self.grouped {
            greedy_request()
        } else {
            sampled_request(1)
        }
    }

    /// `max_abs=<largest logit difference> argmax_equal=<same top-1>` of two logits rows as bits.
    fn logit_gap(a: &[u32], b: &[u32]) -> String {
        let row = |bits: &[u32]| {
            bits.iter()
                .map(|w| f32::from_bits(*w))
                .collect::<Vec<f32>>()
        };
        let (fa, fb) = (row(a), row(b));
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

    /// An armed n-row grouped verify of `block` kept whole at the live prefill: the rows' logits and
    /// the two AR forwards after it, from `pending` (default: the last row's argmax).
    fn grouped_armed_reference(
        &mut self,
        prefix: &[u32],
        block: &[u32],
        pending: Option<u32>,
    ) -> (Vec<u32>, Vec<u32>, Vec<u32>, u32) {
        self.prefill(prefix, greedy_request());
        let position = self.position();
        let obs = self.verify_window(block, Qwen4TargetIntent::Ordinary);
        SpecTarget::commit_prefix(
            &mut self.bundle,
            &mut self.gpu,
            block,
            block.len() - 1,
            position,
            self.scratch.as_mut(),
        )
        .expect("commit whole window");
        let last = &obs.logits[(block.len() - 1) * self.vocab..];
        let pending = pending.unwrap_or_else(|| {
            argmax(&last.iter().map(|b| f32::from_bits(*b)).collect::<Vec<_>>())
        });
        let (a1, a2, _) = self.next_two(pending);
        (obs.logits, a1, a2, pending)
    }

    /// An unarmed multi-row grouped forward equals the armed one over the same block (rows and
    /// the AR forwards after it).
    fn g2_grouped_unarmed_vs_armed(&mut self) {
        let prefix = self.prefixes[0].tokens.clone();
        let chain = self.ar_greedy(&prefix, MAX_ROWS);
        for rows in 2..=5usize {
            let block = chain.tokens[..rows].to_vec();
            let (armed_logits, armed1, armed2, pending) =
                self.grouped_armed_reference(&prefix, &block, None);
            self.prefill(&prefix, greedy_request());
            let _ = lab_route::take_routes();
            let result = oracle::dev_unarmed_rows(&mut self.bundle, &mut self.gpu, &block);
            let routes = lab_route::take_routes();
            let (_, logits) = match result {
                Ok(ok) => ok,
                Err(why) => {
                    self.fail(format!("grouped unarmed R={rows}: {why}"));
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
                    .len()
                })
                .collect();
            let (u1, u2, _) = self.next_two(pending);
            let d1 = word_diffs(&u1, &armed1).len();
            let d2 = word_diffs(&u2, &armed2).len();
            let decode = routes
                .iter()
                .filter(|(_, sealed, l)| *sealed == 1 && l.starts_with("decode"))
                .count();
            let row_gaps: Vec<String> = (1..rows)
                .map(|r| {
                    Self::logit_gap(
                        &got[r * self.vocab..(r + 1) * self.vocab],
                        &armed_logits[r * self.vocab..(r + 1) * self.vocab],
                    )
                })
                .collect();
            let next_gap = Self::logit_gap(&u1, &armed1);
            // The scale of grouped-versus-AR drift the route already ships with.
            let scale =
                Self::logit_gap(&armed_logits[self.vocab..2 * self.vocab], &chain.logits[1]);
            self.emit(format!(
                "GROUPED unarmed_vs_armed R={rows} rows_bad_words={per_row:?} next1_bad_words={d1} next2_bad_words={d2} decode_calls={decode} sealed_calls={} row_gaps(1..)={row_gaps:?} next1_gap[{next_gap}] (scale: armed_grouped_row1_vs_ar[{scale}])",
                routes.len()
            ));
            if per_row.iter().sum::<usize>() != 0 || d1 != 0 || d2 != 0 {
                self.fail(format!(
                    "grouped unarmed R={rows}: differs from the armed grouped verify (rows {per_row:?}, next {d1}/{d2})"
                ));
            }
            self.intent_is_clear("grouped unarmed");
        }
    }

    /// A greedy full-keep R4 window, terminal repair of its first n rows; the AR forwards after it
    /// equal those after an armed n-row grouped verify of the replayed block kept whole.
    fn g2_grouped_terminal_repair(&mut self) {
        let prefix = self.prefixes[0].tokens.clone();
        let probe = Win {
            drafts: 3,
            accept: 3,
        };
        for n_rows in 1..=4usize {
            let seed0 = self.prefill(&prefix, greedy_request());
            let position = self.position();
            let window = match self.drafter_window(probe, position, seed0, &[seed0], NO_EOS) {
                Ok(window) => window,
                Err(why) => {
                    self.fail(format!("grouped repair n={n_rows}: window failed: {why}"));
                    continue;
                }
            };
            if n_rows > window.len() {
                self.fail(format!(
                    "grouped repair n={n_rows}: window committed {} tokens",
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
            self.intent_is_clear("grouped terminal repair");
            if !matches!(repaired, Ok(true)) {
                self.fail(format!(
                    "grouped repair n={n_rows}: terminal repair returned {repaired:?}"
                ));
                continue;
            }
            let pending = window[n_rows - 1];
            let (r1, r2, _) = self.next_two(pending);
            let mut block = vec![seed0];
            block.extend_from_slice(&window[..n_rows - 1]);
            // The reference is an armed grouped verify of the replayed block (n = 1: the AR forward).
            let (e1, e2) = if n_rows == 1 {
                self.prefill(&prefix, greedy_request());
                self.ar_step(seed0);
                let (e1, e2, _) = self.next_two(pending);
                (e1, e2)
            } else {
                let (_, e1, e2, _) = self.grouped_armed_reference(&prefix, &block, Some(pending));
                (e1, e2)
            };
            // Informational: the sequential AR twin (grouped MoE rows are not AR rows).
            let left = Left {
                consumed: block.clone(),
                pending,
                committed: vec![window.clone()],
            };
            let (t1, t2, _) = self.twin_next_two(&prefix, &left);
            let d1 = word_diffs(&r1, &e1).len();
            let d2 = word_diffs(&r2, &e2).len();
            let t1d = word_diffs(&r1, &t1).len();
            let t2d = word_diffs(&r2, &t2).len();
            let repair_gap = Self::logit_gap(&r1, &e1);
            let twin_gap = Self::logit_gap(&r1, &t1);
            self.emit(format!(
                "GROUPED terminal_repair n={n_rows} window={window:?} vs_armed_grouped next1_bad_words={d1} next2_bad_words={d2} next1_gap[{repair_gap}] (info: repaired_vs_sequential_ar {t1d}/{t2d} words, next1_gap[{twin_gap}])"
            ));
            if d1 != 0 || d2 != 0 {
                self.fail(format!(
                    "grouped terminal repair n={n_rows}: next logits differ from the armed grouped verify kept whole ({d1}/{d2} words)"
                ));
            }
        }
    }
}

/// What one mixed-recipe phase leaves: the state, every window's verify rows, the sealed routes.
type PhaseOut = (Left, Vec<Vec<Vec<u32>>>, Vec<(usize, usize, String)>);

#[test]
#[ignore = "needs a HIP GPU and the 35B-A3B artifact, inside a fabric hold"]
fn g2_mixed_recipe() {
    let mut rig = rig("g2_mixed_recipe");
    let prefix = rig.prefixes[0].tokens.clone();
    let rows = 4usize;
    let windows = 8usize;
    let full = Win {
        drafts: rows - 1,
        accept: rows - 1,
    };
    let script = vec![full; windows];

    // The AR twin is built from the sampled phase's tokens, below.
    let run_phase = |rig: &mut Rig, request: SpecRequestConfig| -> Result<PhaseOut, String> {
        // Run window by window so every window's verify rows are read while resident.
        let seed0 = rig.prefill(&prefix, request);
        // The prompt's grouped prefill MoE calls are not part of the windows' route proof.
        let _ = lab_route::take_routes();
        let mut emitted = vec![seed0];
        let mut seed = seed0;
        let mut consumed = Vec::new();
        let mut committed_all = Vec::new();
        let mut rows_by_window = Vec::new();
        for _ in 0..script.len() {
            let position = rig.position();
            let committed = rig.drafter_window(full, position, seed, &emitted, NO_EOS)?;
            let mut window_rows = Vec::new();
            for r in 0..rows {
                let mut host = Vec::new();
                rig.bundle
                    .spec_row_logits(&rig.gpu, r, &mut host)
                    .map_err(|e| e.to_string())?;
                window_rows.push(bits(&host));
            }
            rows_by_window.push(window_rows);
            consumed.push(seed);
            consumed.extend_from_slice(&committed[..committed.len() - 1]);
            emitted.extend_from_slice(&committed);
            seed = *committed.last().ok_or("empty window")?;
            committed_all.push(committed);
        }
        let routes = lab_route::take_routes();
        Ok((
            Left {
                consumed,
                pending: seed,
                committed: committed_all,
            },
            rows_by_window,
            routes,
        ))
    };

    let key_rows = |rig: &Rig| -> Vec<(usize, usize, u32, u32)> {
        rig.key_table()
            .into_iter()
            .filter(|k| k.0 == rows)
            .collect()
    };

    // Phase 1: greedy (grouped recipe).
    let (greedy1, greedy1_rows, _) = run_phase(&mut rig, greedy_request()).expect("greedy phase 1");
    let keys_g1 = key_rows(&rig);
    // Phase 2: sampled (exact recipe), same slot.
    let (sampled, sampled_rows, sampled_routes) =
        run_phase(&mut rig, sampled_request(0x5eed_0002)).expect("sampled phase");
    let keys_s = key_rows(&rig);
    // Phase 3: greedy again.
    let (greedy2, greedy2_rows, _) = run_phase(&mut rig, greedy_request()).expect("greedy phase 2");
    let keys_g2 = key_rows(&rig);
    rig.emit(format!(
        "G2 mixed keys after greedy={keys_g1:?} after sampled={keys_s:?} after greedy again={keys_g2:?}"
    ));

    if rig.backend == Backend::Auto && rig.grouped_exact() {
        // One recipe, one key set per load (gfx1151): the sampled windows at the greedy slot
        // run the greedy keys, no key of another recipe exists.
        if keys_g1.len() != 2 {
            rig.fail(format!(
                "greedy phase left {} R{rows} keys, wanted 2 (ring halves)",
                keys_g1.len()
            ));
        }
        for (phase, keys) in [("sampled", &keys_s), ("greedy again", &keys_g2)] {
            if keys.len() != 2 {
                rig.fail(format!(
                    "{phase} phase left {} R{rows} keys, wanted the same 2 (one recipe)",
                    keys.len()
                ));
            } else if keys_g1.len() == 2
                && keys.iter().zip(&keys_g1).any(|(after, before)| {
                    after.1 != before.1 || after.2 != before.2 || after.3 < before.3
                })
            {
                rig.fail(format!(
                    "{phase} windows recorded a new key body or lost replays: {keys:?} after {keys_g1:?}"
                ));
            }
        }
        if keys_s.len() == 2 && keys_g2.len() == 2 {
            if keys_s.iter().zip(&keys_g1).any(|(s, g)| s.3 <= g.3) {
                rig.fail("the sampled windows never replayed the greedy keys".into());
            }
            if keys_g2.iter().zip(&keys_s).any(|(g, s)| g.3 <= s.3) {
                rig.fail("the second greedy phase never replayed the shared keys".into());
            }
        }
    } else if rig.backend == Backend::Auto {
        // Each recipe owns one key per ring half: two greedy keys, then two sampled ones.
        if keys_g1.len() != 2 {
            rig.fail(format!(
                "greedy phase left {} R{rows} keys, wanted 2 (ring halves)",
                keys_g1.len()
            ));
        }
        if keys_s.len() != 4 {
            rig.fail(format!(
                "sampled phase at the same slot left {} R{rows} keys, wanted 4 (two ring halves per recipe)",
                keys_s.len()
            ));
        } else if keys_g1.len() == 2 {
            if keys_s[..2] != keys_g1[..2] {
                rig.fail("the sampled windows touched the greedy keys".into());
            }
            if keys_s[2..].iter().any(|k| k.2 == 0 || k.3 == 0) {
                rig.fail(
                    "the sampled windows did not both record and replay their own keys".into(),
                );
            }
        }
        if keys_g2.len() != 4 {
            rig.fail(format!(
                "greedy again left {} R{rows} keys, wanted 4",
                keys_g2.len()
            ));
        } else if keys_s.len() == 4 {
            if keys_g2[2..] != keys_s[2..] {
                rig.fail("the second greedy phase touched the sampled keys".into());
            }
            if keys_g2[..2]
                .iter()
                .zip(&keys_s[..2])
                .any(|(after, before)| after.3 <= before.3)
            {
                rig.fail("the second greedy phase never replayed the greedy keys".into());
            }
        }
    }

    // Sampled windows: route proof and equality with AR.
    let decode = sampled_routes
        .iter()
        .filter(|(_, sealed, l)| *sealed == 1 && l.starts_with("decode"))
        .count();
    let grouped = sampled_routes
        .iter()
        .filter(|(_, _, l)| l.starts_with("prefill"))
        .count();
    rig.emit(format!(
        "G2 mixed sampled_route decode_calls={decode} prefill_calls={grouped} windows={windows}"
    ));
    if rig.grouped_exact() {
        let bad = sampled_routes
            .iter()
            .filter(|(_, sealed, l)| !(*sealed == rows && row_exact_prefill_label(l)))
            .count();
        if bad != 0 {
            rig.fail(format!(
                "sampled windows sealed {bad} MoE calls that are not the row-exact grouped chain"
            ));
        }
    } else if grouped != 0 {
        rig.fail(format!(
            "sampled windows sealed {grouped} grouped prefill MoE calls"
        ));
    }
    let twin = {
        let mut tokens = sampled.consumed.clone();
        tokens.push(sampled.pending);
        rig.ar_over(&prefix, &tokens)
    };
    let mut at = 0usize;
    for (w, window_rows) in sampled_rows.iter().enumerate() {
        for (r, got) in window_rows.iter().enumerate() {
            let bad = word_diffs(got, &twin.logits[at + r]).len();
            if bad != 0 {
                rig.fail(format!(
                    "sampled window {w} row {r}: {bad} logits words differ from AR"
                ));
            }
        }
        rig.emit(format!(
            "G2 mixed sampled window={w} rows_equal_ar={}",
            window_rows
                .iter()
                .enumerate()
                .all(|(r, got)| got == &twin.logits[at + r])
        ));
        at += sampled.committed[w].len();
    }

    // Greedy again equals the first greedy phase (same recipe, same key), word for word.
    if greedy1.consumed != greedy2.consumed {
        rig.fail("greedy phases consumed different tokens".into());
    }
    for (w, (a, b)) in greedy1_rows.iter().zip(&greedy2_rows).enumerate() {
        if a != b {
            rig.fail(format!(
                "greedy window {w}: logits differ between the first and second greedy phase"
            ));
        }
    }
    rig.emit(format!(
        "G2 mixed greedy_repeat_equal={}",
        greedy1_rows == greedy2_rows
    ));
    rig.finish("g2-mixed");
}

// ------------------------------------------------------------------------------------------
// Lab: exact (BatchedRows) vs grouped verify window cost (EXACT-MTP-COST)
// ------------------------------------------------------------------------------------------

fn lab_env_list(name: &str, default: &str) -> Vec<String> {
    std::env::var(name)
        .unwrap_or_else(|_| default.to_string())
        .split_whitespace()
        .map(str::to_string)
        .collect()
}

/// Committed verify windows per R, arms `exact` (intent `NativeExact`) and `grouped` (intent
/// `Ordinary`) interleaved with a rotating order, keys armed unless `ROWX_COST_PAUSED=1`.
/// Wall time of `verify_block_logits` (ends in the logits download). Lab only.
#[test]
#[ignore = "needs a HIP GPU and the 35B-A3B artifact, inside a fabric hold"]
fn lab_exact_window_cost() {
    let mut rig = rig("lab_exact_window_cost");
    let rows_list: Vec<usize> = lab_env_list("ROWX_COST_R", "3 5 8")
        .iter()
        .map(|s| s.parse().expect("R"))
        .collect();
    let arms = lab_env_list("ROWX_COST_ARMS", "exact grouped");
    let reps: usize = std::env::var("ROWX_COST_REPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(30);
    let warm: usize = 6;
    let paused = std::env::var("ROWX_COST_PAUSED").as_deref() == Ok("1");
    let prefix_index: usize = std::env::var("ROWX_COST_PREFIX")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let prefix = rig.prefixes[prefix_index].tokens.clone();
    let name = rig.prefixes[prefix_index].name;
    let windows = (warm + reps) * arms.len();
    let chain = rig.ar_greedy(&prefix, windows + MAX_ROWS + 1);
    for &rows in &rows_list {
        let seed = rig.prefill(&prefix, sampled_request(1));
        assert_eq!(seed, chain.tokens[0], "the prefill seed repeats");
        let _ = rig.bundle.lab_pause_verify_keys(paused);
        let mut times: Vec<Vec<f64>> = vec![Vec::new(); arms.len()];
        let mut classes: Vec<[usize; 3]> = vec![[0; 3]; arms.len()];
        let mut w = 0usize;
        // Trace mode (keys paused): host gaps of 400 ms bracket the timed windows so a kernel
        // trace can be cut into one segment per R.
        let gap = || std::thread::sleep(std::time::Duration::from_millis(400));
        for rep in 0..warm + reps {
            if paused && rep == warm {
                gap();
            }
            for k in 0..arms.len() {
                let a = (k + rep) % arms.len();
                let intent = match arms[a].as_str() {
                    "exact" => Qwen4TargetIntent::NativeExact,
                    "grouped" => Qwen4TargetIntent::Ordinary,
                    other => panic!("arm {other}"),
                };
                let position = rig.position();
                let block: Vec<u32> = chain.tokens[w..w + rows].to_vec();
                let before = rig.key_counts(rows);
                let prior = rig.bundle.set_target_intent(intent);
                let t0 = std::time::Instant::now();
                SpecTarget::verify_block_logits(
                    &mut rig.bundle,
                    &mut rig.gpu,
                    &block,
                    position,
                    rig.scratch.as_mut(),
                    None,
                )
                .expect("verify");
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                rig.bundle.set_target_intent(prior);
                let after = rig.key_counts(rows);
                let class = if after.1 > before.1 {
                    1
                } else if after.0 > before.0 {
                    0
                } else {
                    2
                };
                rig.commit_keep_one(&block, position);
                w += 1;
                if rep >= warm {
                    times[a].push(ms);
                    classes[a][class] += 1;
                }
            }
        }
        if paused {
            gap();
        }
        let _ = rig.bundle.lab_pause_verify_keys(false);
        let med = |v: &mut Vec<f64>| {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let q = |f: f64| v[((v.len() - 1) as f64 * f).round() as usize];
            (q(0.5), q(0.25), q(0.75))
        };
        for (a, arm) in arms.iter().enumerate() {
            let (m, q1, q3) = med(&mut times[a]);
            rig.emit(format!(
                "COST prefix={name} R={rows} arm={arm} paused={paused} median_ms={m:.3} q1={q1:.3} q3={q3:.3} n={} record/replay/eager={}/{}/{}",
                times[a].len(),
                classes[a][0],
                classes[a][1],
                classes[a][2]
            ));
        }
    }
    rig.finish("lab-cost");
}

// ------------------------------------------------------------------------------------------
// DFlash2 capture (`g1_dflash2_capture_equals_one_row`)
// ------------------------------------------------------------------------------------------

/// The target layers of the 35B-A3B DFlash2 draft the product ships (`target_layer_ids`).
const DFLASH2_LAYERS: [usize; 5] = [19, 23, 27, 31, 35];

impl Rig {
    /// Arm the DFlash2 layer capture of [`DFLASH2_LAYERS`] and size a fresh verify scratch to
    /// the draft block, as the DFlash2 drafter does (the capture rows are allocated with it).
    fn arm_dflash2(&mut self) {
        self.bundle.lab_arm_dflash(DFLASH2_LAYERS.to_vec());
        let scratch = SpecTarget::new_spec_scratch(&mut self.bundle, &mut self.gpu, MAX_ROWS)
            .expect("DFlash2 verify scratch");
        std::mem::replace(&mut self.scratch, scratch).free(&mut self.gpu);
    }

    /// Fresh target state at `prefix` through the target's own advance (no drafter, no
    /// capture); returns the greedy seed.
    fn advance_fresh(&mut self, prefix: &[u32]) -> u32 {
        match SpecTarget::spec_advance(
            &mut self.bundle,
            &mut self.gpu,
            prefix,
            0,
            true,
            &|| false,
            None,
        )
        .expect("advance")
        {
            SpecAdvance::Ready { last_argmax, .. } => last_argmax,
            SpecAdvance::Aborted => panic!("the prefix advance aborted"),
        }
    }

    /// The single-token chain of DFlash2 (`commit_row`, the drafter's one-row step) over
    /// `len` greedy tokens from a fresh `prefix`: per consumed token its logits and its
    /// captured feature row (`layers x hidden` F32), as raw bits.
    fn dflash2_one_row_chain(&mut self, prefix: &[u32], len: usize) -> ArChain {
        let mut tokens = vec![self.advance_fresh(prefix)];
        let mut chain = ArChain::default();
        for i in 0..len {
            let position = self.position();
            let mut row = Vec::new();
            let pick = SpecTarget::commit_row(
                &mut self.bundle,
                &mut self.gpu,
                tokens[i],
                position,
                self.scratch.as_mut(),
                Some(&mut row),
                true,
            )
            .expect("one-row step");
            let RowPick::Logits(logits) = pick else {
                panic!("commit_row returned no logits");
            };
            if i + 1 < len {
                tokens.push(argmax(&logits));
            }
            chain.logits.push(bits(&logits));
            chain.hidden.push(bits(&row));
        }
        chain.tokens = tokens;
        chain
    }

    /// One DFlash2 verify window of `block` (capture on) under the production exact latch when
    /// `exact`, then committed at keep 1 (`commit`) or abandoned (the snapshot restored):
    /// (logit bits, capture bits, class, ring half).
    fn dflash2_window(
        &mut self,
        block: &[u32],
        exact: bool,
        commit: bool,
    ) -> (Vec<u32>, Vec<u32>, Class, Option<u8>) {
        let rows = block.len();
        let position = self.position();
        let half = self.bundle.state.lab_next_verify_ring_half();
        let before = self.key_counts(rows);
        let prior = SpecTarget::set_exact_rows(&mut self.bundle, exact);
        let mut capture = Vec::new();
        let logits = SpecTarget::verify_block_logits(
            &mut self.bundle,
            &mut self.gpu,
            block,
            position,
            self.scratch.as_mut(),
            Some(&mut capture),
        );
        SpecTarget::set_exact_rows(&mut self.bundle, prior);
        let logits = logits.expect("DFlash2 verify");
        self.intent_is_clear("DFlash2 window");
        let after = self.key_counts(rows);
        let class = if after.1 > before.1 {
            Class::Replay
        } else if after.0 > before.0 {
            Class::Record
        } else {
            Class::Eager
        };
        if commit {
            self.commit_keep_one(block, position);
        } else {
            self.bundle
                .abandon_verify(&mut self.gpu, self.scratch.as_mut())
                .expect("abandon");
        }
        (bits(&logits), bits(&capture), class, half)
    }
}

/// The DFlash2 verify of a sampled request on the exact rows: for R = 2..=8 on both prefixes,
/// windows with the DFlash2 layer capture (the shipped draft's layers, the profile's mixed read)
/// under the exact latch, each committed at keep 1 (the in-place rollback of R - 1 rows), must
/// equal the DFlash2 single-token chain (`commit_row`) of the same absolute positions bit for
/// bit: every logit and every captured feature word. Each width runs once with the verify keys
/// admitting, where every exact window follows a grouped window of the same block, rows,
/// position and ring half that is then abandoned (so a grouped key of that identity records and
/// replays next to the exact one: an exact window that replayed it would differ), and once with
/// the keys paused (eager). Every (R, ring half) must record and replay an exact key and replay
/// a grouped one. Negative control: grouped windows (or, on a grouped-exact plan, the incumbent
/// split gate/up) differ.
#[test]
#[ignore = "needs a HIP GPU and the 35B-A3B artifact, inside a fabric hold"]
fn g1_dflash2_capture_equals_one_row() {
    let mut rig = rig("g1_dflash2_capture_equals_one_row");
    rig.arm_dflash2();
    let len = WINDOWS + MAX_ROWS;
    let mut tally: BTreeMap<(usize, u8, Class), usize> = BTreeMap::new();
    let mut grouped_tally: BTreeMap<(usize, u8, Class), usize> = BTreeMap::new();
    for index in 0..rig.prefixes.len() {
        let name = rig.prefixes[index].name;
        let prefix = rig.prefixes[index].tokens.clone();
        let chain = rig.dflash2_one_row_chain(&prefix, len);
        let again = rig.dflash2_one_row_chain(&prefix, len);
        let bad: usize = (0..len)
            .map(|row| {
                word_diffs(&again.logits[row], &chain.logits[row]).len()
                    + word_diffs(&again.hidden[row], &chain.hidden[row]).len()
            })
            .sum();
        rig.emit(format!(
            "DF2-CHAIN prefix={name} rows={len} capture_words={} repeat_bad_words={bad} tokens={:?}",
            chain.hidden[0].len(),
            chain.tokens
        ));
        if bad != 0 || chain.hidden[0].len() != DFLASH2_LAYERS.len() * rig.bundle.config.hidden_size
        {
            rig.fail(format!(
                "DFlash2 one-row chain {name}: repeat differs in {bad} words or wrong capture width"
            ));
        }
        for rows in 2..=MAX_ROWS {
            for paused in [false, true] {
                let tag = if paused { "paused" } else { "keys" };
                let seed = rig.advance_fresh(&prefix);
                assert_eq!(seed, chain.tokens[0], "the prefix seed repeats");
                let _ = rig.bundle.lab_pause_verify_keys(paused);
                for w in 0..WINDOWS {
                    let block = chain.tokens[w..w + rows].to_vec();
                    if !paused {
                        let (_, _, class, half) = rig.dflash2_window(&block, false, false);
                        *grouped_tally
                            .entry((rows, half.unwrap_or(2), class))
                            .or_default() += 1;
                    }
                    let (logits, capture, class, half) = rig.dflash2_window(&block, true, true);
                    let (mut bad_l, mut bad_c) = (0, 0);
                    let vocab = rig.vocab;
                    let width = chain.hidden[0].len();
                    for r in 0..rows {
                        bad_l +=
                            word_diffs(&logits[r * vocab..(r + 1) * vocab], &chain.logits[w + r])
                                .len();
                        bad_c +=
                            word_diffs(&capture[r * width..(r + 1) * width], &chain.hidden[w + r])
                                .len();
                    }
                    let half = half.unwrap_or(2);
                    if !paused {
                        *tally.entry((rows, half, class)).or_default() += 1;
                    }
                    rig.emit(format!(
                        "DF2 prefix={name} {tag} R={rows} window={w} half={half} class={class:?} logits_bad_words={bad_l} capture_bad_words={bad_c}"
                    ));
                    if bad_l != 0 || bad_c != 0 {
                        rig.fail(format!(
                            "DF2 {name} {tag} R={rows} window={w} half={half} {class:?}: logits {bad_l}/{} words, capture {bad_c}/{} words differ from the one-row chain",
                            rows * vocab,
                            rows * width
                        ));
                    }
                }
                let _ = rig.bundle.lab_pause_verify_keys(false);
            }
        }
        if index == 0 {
            // Negative control: the grouped rows (the incumbent split gate/up where the exact
            // plan is the grouped program) must differ from the one-row chain.
            let incumbent = rig.grouped_exact();
            gu_screen::set_incumbent_control(incumbent);
            let mut differing = 0usize;
            for rows in [2usize, 4, 8] {
                rig.advance_fresh(&prefix);
                let _ = rig.bundle.lab_pause_verify_keys(true);
                let block = chain.tokens[..rows].to_vec();
                let (logits, capture, _, _) = rig.dflash2_window(&block, incumbent, true);
                let width = chain.hidden[0].len();
                let bad: usize = (0..rows)
                    .map(|r| {
                        word_diffs(
                            &logits[r * rig.vocab..(r + 1) * rig.vocab],
                            &chain.logits[r],
                        )
                        .len()
                            + word_diffs(&capture[r * width..(r + 1) * width], &chain.hidden[r])
                                .len()
                    })
                    .sum();
                rig.emit(format!(
                    "DF2-NEGATIVE-CONTROL incumbent_split={incumbent} R={rows} bad_words={bad}"
                ));
                differing += bad;
                let _ = rig.bundle.lab_pause_verify_keys(false);
            }
            gu_screen::set_incumbent_control(false);
            if differing == 0 {
                rig.fail(
                    "DF2 negative control matched the one-row chain: the oracle cannot fail".into(),
                );
            }
        }
    }
    let summary: Vec<String> = tally
        .iter()
        .map(|((rows, half, class), n)| format!("R={rows}/half={half}/{class:?}={n}"))
        .collect();
    rig.emit(format!("DF2-CLASSES {}", summary.join(" ")));
    let grouped_summary: Vec<String> = grouped_tally
        .iter()
        .map(|((rows, half, class), n)| format!("R={rows}/half={half}/{class:?}={n}"))
        .collect();
    rig.emit(format!("DF2-GROUPED-CLASSES {}", grouped_summary.join(" ")));
    for rows in 2..=MAX_ROWS {
        for half in 0..2u8 {
            for class in [Class::Record, Class::Replay] {
                if !tally.contains_key(&(rows, half, class)) {
                    rig.fail(format!(
                        "no exact DFlash2 {class:?} window at R={rows} ring half {half}"
                    ));
                }
            }
            if !grouped_tally.contains_key(&(rows, half, Class::Replay)) {
                rig.fail(format!(
                    "no grouped DFlash2 replay at R={rows} ring half {half}: the recipe split is untested"
                ));
            }
        }
    }
    rig.finish("g1-dflash2");
}
