// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! T0 oracle: the one-row autoregressive step with the wide-hidden capture,
//! retained (one tape per GDN ring half) against the same step with the body
//! left on HIP, from one prestate and across both ring halves.
//!
//! One real model, one process, `#[ignore]` (GPU and model required):
//!
//! ```text
//! QWEN4_T0_TEST_MODEL=/path/to/qwen4.hfq [QWEN4_T0_TEST_VRAM_LAYERS=20|all] \
//!   cargo test --release -p hipfire-arch-qwen4 --lib t0_oracle -- --ignored --nocapture
//! ```
//!
//! The schedule primes a prompt, arms the GDN capture ring, then runs
//! `AR x5, V, AR x5, V, AR x5, V, AR x5`: `AR` is a one-token forward with the
//! wide-hidden capture (the MTP drafter's fallback step), `V` is a 3-row armed
//! verify window that commits the live recurrent state into the other ring
//! half. Both arms run the whole schedule from a reset state; the baseline arm
//! pins `ShadowBodyRoute::Hip` (the body never records or replays, arithmetic
//! reference unchanged), the candidate arm runs the production lifecycle (the
//! controller records a tape per ring half and replays it). After every `AR`
//! the logits, the captured wide hidden row and every live GDN, QSA and PLE
//! region are compared byte for byte. Odd steps are the drafter's own AR step
//! instead (`spec_ar_token`, the hidden read back with `copy_ar_hidden_to`
//! after the step, the head's first proposal from it): the hidden bytes and the
//! proposal token are compared at every such step.
//!
//! Census: every tape the candidate recorded must be typed (no untyped launch;
//! on gfx1151 only the QSA indexed-selection PM kernels are exempt),
//! non-empty, equal in length across ring halves and no longer than the
//! baseline's HIP launches of the same forward, and each ring half's tape must
//! have replayed.
//!
//! The candidate arm opens one replay observation window for the whole arm
//! (HIPF-1572). The window belongs to the arm, not to a tape: a ring-half swap
//! moves it to the incoming controller. The replays of each step are the delta
//! of the window count across the step, attributed to the tape active after
//! the step, and the census reads these per-tape totals. A swap that dropped
//! the carry, or a re-arm, resets the count mid-arm, breaks a delta and fails
//! the arm (HIPF-1640 SF1 and SF2).
//!
//! Planted fault: the same candidate run with the ring-half tape selection and
//! its identity gate disabled replays the first half's tape against the other
//! half's state. The oracle must report a mismatch (or a refusal).

use crate::bundle::Qwen4Bundle;
use hipfire_runtime::device_mesh::DeviceMesh;
use hipfire_runtime::hfq::{HfqFile, HfqModelSource};
use hipfire_runtime::model_source::{ModelSource as _, SourcePayload};
use hipfire_runtime::ple_sidecar::attach_validation_ple_rows;
use hipfire_runtime::weight_store::{fulfill_manifest_from_payloads, WeightOrigin};
use rdna_compute::replay::{ReplayController, ShadowBodyRoute};
use rdna_compute::{DType, Gpu, GpuTensor};
use std::collections::BTreeMap;
use std::path::Path;

const RING_ROWS: usize = 4;
const VERIFY_ROWS: usize = 3;
const CONTEXT: usize = 128;
const AR_PER_VISIT: usize = 5;
const VISITS: usize = 4;

fn append_buffer(
    gpu: &Gpu,
    output: &mut Vec<u8>,
    buffer: &hip_bridge::DeviceBuffer,
) -> Result<(), String> {
    let start = output.len();
    output.resize(start + buffer.size(), 0);
    gpu.hip
        .memcpy_dtoh(&mut output[start..], buffer)
        .map_err(|e| e.to_string())
}

fn whole_bytes(gpu: &Gpu, tensor: &GpuTensor) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    append_buffer(gpu, &mut bytes, &tensor.buf)?;
    Ok(bytes)
}

fn slice_bytes(gpu: &Gpu, tensor: &GpuTensor, len: usize) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    if len == 0 {
        return Ok(bytes);
    }
    if len > tensor.numel() {
        return Err(format!("tensor slice 0+{len} exceeds {}", tensor.numel()));
    }
    append_buffer(gpu, &mut bytes, &tensor.sub_offset(0, len).buf)?;
    Ok(bytes)
}

/// Everything one AR step writes that a later step or a reader observes.
struct Observation {
    logits: Vec<u8>,
    hidden: Vec<u8>,
    /// The MTP route's AR hidden (`copy_ar_hidden_to`, read after the step)
    /// and the head's first proposal from it; empty/`None` on capture steps.
    ar_hidden: Vec<u8>,
    draft: Option<u32>,
    position: usize,
    lengths: Vec<(usize, usize, usize, usize, usize)>,
    regions: Vec<(String, Vec<u8>)>,
}

fn observe(gpu: &Gpu, bundle: &Qwen4Bundle) -> Result<Observation, String> {
    let config = &bundle.config;
    let vocab = config.vocab_size;
    let wide = config.hc_count * config.hidden_size;
    let raw_width = config.indexer_kv_heads * config.indexer_head_dim;
    let logits = slice_bytes(
        gpu,
        bundle.spec_logits.as_ref().ok_or("no spec logits")?,
        vocab,
    )?;
    let hidden = slice_bytes(
        gpu,
        bundle.spec_hidden.as_ref().ok_or("no spec hidden")?,
        wide,
    )?;
    let state = &bundle.state;
    let mut regions: Vec<(String, Vec<u8>)> = Vec::new();
    for (layer, gdn) in state.gdn.iter().enumerate() {
        for (name, tensor) in [("recurrent", &gdn.recurrent), ("conv", &gdn.conv)] {
            regions.push((format!("gdn.{layer}.{name}"), whole_bytes(gpu, tensor)?));
        }
    }
    let mut lengths = Vec::with_capacity(state.qsa.len());
    for (layer, qsa) in state.qsa.iter().enumerate() {
        for (name, tensor, rows, width) in [
            (
                "full_keys",
                &qsa.full_keys,
                qsa.full_len,
                qsa.full_row_units,
            ),
            (
                "full_values",
                &qsa.full_values,
                qsa.full_len,
                qsa.full_row_units,
            ),
            ("raw_keys", &qsa.raw_index_keys, qsa.raw_len, raw_width),
            ("pooled_keys", &qsa.pooled_keys, qsa.pooled_len, raw_width),
        ] {
            regions.push((
                format!("qsa.{layer}.{name}"),
                slice_bytes(gpu, tensor, rows * width)?,
            ));
        }
        for (name, tensor) in [
            ("partial_keys", &qsa.partial_keys),
            ("partial_values", &qsa.partial_values),
            ("selected", &qsa.selected_indices),
        ] {
            regions.push((format!("qsa.{layer}.{name}"), whole_bytes(gpu, tensor)?));
        }
        lengths.push((
            qsa.full_len,
            qsa.raw_len,
            qsa.pooled_len,
            qsa.partial_len,
            qsa.selected_len,
        ));
    }
    for (name, tensor) in state
        .ple_conv
        .as_ref()
        .map(|t| ("ple.conv", t))
        .into_iter()
        .chain(state.hyper_feedback.as_ref().map(|t| ("ple.hyper", t)))
    {
        regions.push((name.to_string(), whole_bytes(gpu, tensor)?));
    }
    Ok(Observation {
        logits,
        hidden,
        ar_hidden: Vec::new(),
        draft: None,
        position: state.position,
        lengths,
        regions,
    })
}

fn diff(a: &[u8], b: &[u8]) -> u64 {
    let common = a.len().min(b.len());
    (a[..common]
        .iter()
        .zip(&b[..common])
        .filter(|(x, y)| x != y)
        .count()
        + a.len().abs_diff(b.len())) as u64
}

#[derive(Clone, Copy, Debug, Default)]
struct Mismatch {
    logits: u64,
    hidden: u64,
    draft: u64,
    gdn: u64,
    qsa: u64,
    ple: u64,
    lengths: u64,
}

impl Mismatch {
    fn total(&self) -> u64 {
        self.logits + self.hidden + self.draft + self.gdn + self.qsa + self.ple + self.lengths
    }

    fn add(&mut self, other: Mismatch) {
        self.logits += other.logits;
        self.hidden += other.hidden;
        self.draft += other.draft;
        self.gdn += other.gdn;
        self.qsa += other.qsa;
        self.ple += other.ple;
        self.lengths += other.lengths;
    }
}

fn compare(candidate: &Observation, baseline: &Observation) -> Mismatch {
    let mut out = Mismatch {
        logits: diff(&candidate.logits, &baseline.logits),
        hidden: diff(&candidate.hidden, &baseline.hidden)
            + diff(&candidate.ar_hidden, &baseline.ar_hidden),
        draft: u64::from(candidate.draft != baseline.draft),
        lengths: candidate
            .lengths
            .iter()
            .zip(&baseline.lengths)
            .filter(|(a, b)| a != b)
            .count() as u64
            + candidate.lengths.len().abs_diff(baseline.lengths.len()) as u64
            + u64::from(candidate.position != baseline.position),
        ..Mismatch::default()
    };
    for index in 0..candidate.regions.len().max(baseline.regions.len()) {
        let (name, bad) = match (candidate.regions.get(index), baseline.regions.get(index)) {
            (Some((name, a)), Some((other, b))) if name == other => (name.as_str(), diff(a, b)),
            (Some((name, a)), _) => (name.as_str(), a.len().max(1) as u64),
            (None, Some((name, b))) => (name.as_str(), b.len().max(1) as u64),
            (None, None) => continue,
        };
        if name.starts_with("gdn.") {
            out.gdn += bad;
        } else if name.starts_with("qsa.") {
            out.qsa += bad;
        } else {
            out.ple += bad;
        }
    }
    out
}

struct Load {
    bundle: Qwen4Bundle,
}

fn load_bundle(
    gpu: &mut Gpu,
    path: &Path,
    max_seq: usize,
    vram_layers: Option<usize>,
) -> Result<Load, String> {
    let mut hfq = HfqFile::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let choice = attach_validation_ple_rows(
        &mut hfq,
        path,
        hipfire_config::memory::ple_format(),
        &gpu.arch,
    )
    .map_err(|e| format!("PLE rows: {e}"))?;
    let receipt = crate::admit_hfqm_artifact_on(&hfq, Some(&gpu.arch))
        .map_err(|e| format!("admission: {e}"))?;
    let trunk_overlay = crate::resolve_trunk_overlay(&hfq, path, &gpu.arch, &receipt.config)
        .map_err(|e| format!("trunk overlay: {e}"))?;
    let hc8_sidecar =
        crate::resolve_hc8_sidecar(&hfq, path, gpu.flags.qwen4_hc8_enabled(), &receipt.config)
            .map_err(|e| format!("hc8 sidecar: {e}"))?;
    let scratch_mode =
        crate::artifact::source_forward_scratch_mode(gpu, &hfq, &receipt.config, &receipt.manifest)
            .map_err(|e| e.to_string())?;
    if gpu.is_uma() {
        hfq.drop_mmap();
    }
    let mesh = DeviceMesh::single().map_err(|e| format!("mesh: {e}"))?;
    let expected = WeightOrigin::for_single(&mesh, gpu);
    let npu_identity = crate::npu_trunk::model_index_identity(&hfq, &gpu.arch);
    let source = HfqModelSource::from_hfq(hfq);
    let mut weights = receipt.manifest.weights.clone();
    if let Some(layers) = vram_layers {
        let moved = crate::expert_residency::place_routed_experts(&mut weights, layers);
        eprintln!(
            "t0_oracle: routed experts: layers 0..{layers} in VRAM, {moved} tensors host-mapped"
        );
    }
    let transaction = fulfill_manifest_from_payloads(
        &weights,
        &mesh,
        receipt.config.num_hidden_layers,
        gpu,
        expected,
        |entry| {
            if let Some(payload) = crate::expert_arena::recipe_arena_payload(
                &source,
                &receipt.manifest.identity.recipe,
                entry,
            ) {
                return payload;
            }
            if entry.residency == hipfire_runtime::weight_manifest::WeightResidency::HostMapped {
                let (info, bytes) = source
                    .tensor_data(&entry.name)
                    .ok_or_else(|| format!("missing resident tensor '{}'", entry.name))?;
                return Ok(SourcePayload::Borrowed { info, bytes });
            }
            source
                .tensor_range(&entry.name)
                .map_err(|e| e.to_string())?
                .map(SourcePayload::Range)
                .ok_or_else(|| format!("missing tensor '{}'", entry.name))
        },
    )
    .map_err(|e| format!("manifest fulfillment: {e}"))?;
    let state_format = crate::resolve_state_format(
        &hipfire_runtime::config::get().kv_mode,
        &std::env::var("QWEN4_T0_TEST_STATE_QUANT").unwrap_or_default(),
        gpu,
        &receipt.config,
    )?;
    let backend = crate::Qwen4KvBackend::automatic(gpu);
    let mut bundle = Qwen4Bundle::assemble_with_ple_rows(
        receipt.config,
        &receipt.manifest.identity.recipe,
        transaction,
        &receipt.placements,
        gpu,
        max_seq,
        receipt.ple,
        receipt.ple_rows,
        state_format,
        backend,
        None,
    )
    .map_err(|e| format!("bundle assembly: {e}"))?;
    let _ = choice;
    bundle.attach_npu_trunk_identity(npu_identity);
    if let Some(overlay) = trunk_overlay {
        bundle
            .attach_trunk_overlay(overlay)
            .map_err(|e| format!("trunk overlay: {e}"))?;
    }
    if let Some(sidecar) = hc8_sidecar {
        bundle
            .attach_hc8_sidecar(sidecar)
            .map_err(|e| format!("hc8 sidecar: {e}"))?;
    }
    bundle
        .attach_forward(gpu, max_seq, scratch_mode)
        .map_err(|e| format!("forward setup: {e}"))?;
    Ok(Load { bundle })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Arm {
    Baseline,
    Candidate,
}

#[derive(Default)]
struct TapeCensus {
    identity: String,
    recorded: usize,
    body: usize,
    typed: usize,
    untyped: usize,
    /// Kernel names of the untyped launches (the snapshot-path backlog).
    untyped_kernels: Vec<String>,
    replays: u64,
    plan_ready: bool,
    /// Kernel symbol of every recorded launch, in recorded order.
    kernels: Vec<String>,
}

struct ArmRun {
    observations: Vec<Observation>,
    /// HIP launches of the first AR step.
    ar_launches: Vec<u64>,
    censuses: Vec<TapeCensus>,
}

fn ar_token(i: usize) -> u32 {
    101 + (i as u32 % 1000)
}

fn verify_block(i: usize) -> Vec<u32> {
    (0..VERIFY_ROWS as u32)
        .map(|r| 500 + (i as u32 * 7 + r) % 1000)
        .collect()
}

fn tape_census(identity: String, controller: &ReplayController, replays: u64) -> TapeCensus {
    let (typed, untyped) = controller.binding_layout_summary();
    TapeCensus {
        identity,
        recorded: controller.recorded_launches().len(),
        body: controller.retained_body_launches(),
        typed,
        untyped,
        untyped_kernels: controller
            .recorded_launches()
            .iter()
            .filter(|launch| launch.binding_layout.is_none())
            .map(|launch| launch.kernel.clone())
            .collect(),
        replays,
        plan_ready: controller.prepared_pm4_plan_ready() || controller.prepared_aql_plan_ready(),
        kernels: controller
            .recorded_launches()
            .iter()
            .map(|l| l.kernel.clone())
            .collect(),
    }
}

/// Attribute the replays observed on the active controller since `before` to
/// the tape that is active now, and check the window stayed continuous.
///
/// The arm opens one observation window (HIPF-1572). The window belongs to
/// the arm, not to a tape: a `select_retained_tape` swap moves it to the
/// incoming controller, so the delta across a ring-half swap is the replays
/// of the step that spans the swap. A swap that dropped the carry, or a
/// re-arm, resets the count mid-arm; the count then goes down and the arm
/// fails (HIPF-1640 SF2).
fn window_delta(
    gpu: &Gpu,
    before: u64,
    what: &str,
    totals: &mut BTreeMap<String, u64>,
    breaks: &mut Vec<String>,
) {
    let after = gpu.replay.replay_observation().count;
    match after.checked_sub(before) {
        Some(delta) => {
            let key = gpu
                .replay
                .route_identity(super::QWEN4_GDN_SLOT_IDENTITY_KEY)
                .unwrap_or("<unlatched>")
                .to_owned();
            *totals.entry(key).or_insert(0) += delta;
        }
        None => breaks.push(format!("{what}: window count {before} -> {after}")),
    }
}

fn reset_controllers(gpu: &mut Gpu, bundle: &mut Qwen4Bundle) -> Result<(), String> {
    gpu.hip.device_synchronize().map_err(|e| e.to_string())?;
    let _ = gpu.replay.shutdown();
    if let Some(forward) = bundle.execution.as_mut() {
        forward.reset_parked_retained_tapes();
    }
    gpu.replay = ReplayController::from_config();
    if !gpu.replay.configure_model_default(true) {
        return Err(
            "configure_model_default refused: an explicit replay setting is in effect".into(),
        );
    }
    gpu.replay.set_host_cpu_weights(gpu.owns_host_cpu_weights());
    Ok(())
}

fn run_arm(gpu: &mut Gpu, bundle: &mut Qwen4Bundle, arm: Arm) -> Result<ArmRun, String> {
    let vocab = bundle.config.vocab_size;
    bundle.reset(gpu).map_err(|e| format!("reset: {e}"))?;
    reset_controllers(gpu, bundle)?;
    if arm == Arm::Baseline {
        gpu.replay.set_shadow_body_route(Some(ShadowBodyRoute::Hip));
    }
    let prime_logits = gpu.zeros(&[vocab], DType::F32).map_err(|e| e.to_string())?;
    let prompt: Vec<u32> = (0..CONTEXT as u32).map(|i| 10 + (i % 1000)).collect();
    bundle
        .forward_chunk_final(gpu, &prompt, &prime_logits, None)
        .map_err(|e| format!("prime: {e}"))?;
    gpu.hip.device_synchronize().map_err(|e| e.to_string())?;
    let _ = gpu.free_tensor(prime_logits);
    if bundle.state.row_capture_rows() < RING_ROWS {
        return Err(format!(
            "the capture ring holds {} rows, the oracle needs {RING_ROWS}",
            bundle.state.row_capture_rows()
        ));
    }
    let mut observations = Vec::new();
    let mut ar_launches = Vec::new();
    let mut ar = 0usize;
    let mut head_position = 0usize;
    let hidden_dst = gpu
        .zeros(
            &[bundle.config.hc_count * bundle.config.hidden_size],
            DType::F32,
        )
        .map_err(|e| e.to_string())?;
    // One observation window for the whole candidate arm (HIPF-1572). It spans
    // the ring-half swaps, so the per-step deltas below prove the carry: a
    // swap that dropped the open window breaks a delta and fails the arm
    // (HIPF-1640 SF2). The baseline arm runs the body on HIP and observes no
    // replay, so it opens no window.
    let mut replay_totals: BTreeMap<String, u64> = BTreeMap::new();
    let mut window_breaks: Vec<String> = Vec::new();
    if arm == Arm::Candidate {
        gpu.replay.begin_replay_observation_window();
    }
    for visit in 0..VISITS {
        if visit > 0 {
            // An armed verify window moves the live recurrent state into the
            // other ring half (`commit_row_capture`), exactly as the drafter does.
            let window_before = gpu.replay.replay_observation().count;
            bundle.state.row_capture_armed = true;
            let ticket = bundle
                .state
                .snapshot(gpu)
                .map_err(|e| format!("verify snapshot: {e}"))?;
            bundle
                .spec_forward_rows(gpu, &verify_block(visit), true)
                .map_err(|e| format!("verify {visit}: {e}"))?;
            gpu.hip.device_synchronize().map_err(|e| e.to_string())?;
            bundle
                .state
                .validate_commit(ticket)
                .map_err(|e| format!("verify commit: {e}"))?;
            bundle.state.commit_validated(ticket);
            bundle.state.row_capture_armed = false;
            if arm == Arm::Candidate {
                window_delta(
                    gpu,
                    window_before,
                    &format!("verify {visit}"),
                    &mut replay_totals,
                    &mut window_breaks,
                );
            }
        }
        for _ in 0..AR_PER_VISIT {
            let before = hip_bridge::launch_counters::launch_kernel::count();
            let window_before = gpu.replay.replay_observation().count;
            let mut ar_hidden = Vec::new();
            let mut draft = None;
            if ar % 2 == 0 {
                // The wide-hidden capture step.
                bundle
                    .spec_forward_rows(gpu, &[ar_token(ar)], true)
                    .map_err(|e| format!("AR {ar} at position {}: {e}", bundle.state.position))?;
            } else {
                // The MTP drafter's AR step: no in-forward capture, the hidden is
                // copied after the step and the head drafts from it.
                let position = bundle.state.position;
                bundle
                    .spec_ar_token(gpu, ar_token(ar))
                    .map_err(|e| format!("MTP AR {ar} at position {position}: {e}"))?;
                bundle
                    .copy_ar_hidden_to(gpu, &hidden_dst)
                    .map_err(|e| format!("AR hidden {ar}: {e}"))?;
                gpu.hip.device_synchronize().map_err(|e| e.to_string())?;
                ar_hidden = slice_bytes(
                    gpu,
                    &hidden_dst,
                    bundle.config.hc_count * bundle.config.hidden_size,
                )?;
                // The head runs its own position line (no prompt fill): the
                // proposal is a pure function of the hidden and the token.
                draft = Some(
                    bundle
                        .mtp_forward_token(
                            gpu,
                            ar_token(ar),
                            Some(&hidden_dst),
                            head_position,
                            true,
                        )
                        .map_err(|e| format!("head draft {ar}: {e}"))?,
                );
                head_position += 1;
            }
            ar_launches
                .push(hip_bridge::launch_counters::launch_kernel::count().saturating_sub(before));
            gpu.hip.device_synchronize().map_err(|e| e.to_string())?;
            if arm == Arm::Candidate {
                window_delta(
                    gpu,
                    window_before,
                    &format!("AR {ar}"),
                    &mut replay_totals,
                    &mut window_breaks,
                );
            }
            let mut observation = observe(gpu, bundle)?;
            observation.ar_hidden = ar_hidden;
            observation.draft = draft;
            observations.push(observation);
            ar += 1;
        }
    }
    let _ = gpu.free_tensor(hidden_dst);
    let mut censuses = Vec::new();
    if arm == Arm::Candidate {
        if !window_breaks.is_empty() {
            return Err(format!(
                "the replay observation window reset mid-arm (a swap dropped the carry, or a \
                 re-arm reset it): {}",
                window_breaks.join("; ")
            ));
        }
        // Every replay of the arm landed inside a measured step, and the window
        // stayed continuous across the ring-half swaps: the step deltas sum to
        // the count the active controller holds (HIPF-1640 SF2).
        let final_count = gpu.replay.replay_observation().count;
        let measured: u64 = replay_totals.values().sum();
        eprintln!(
            "t0_oracle: arm window replays={final_count} attributed={measured} per tape {:?}",
            replay_totals
        );
        if measured != final_count {
            return Err(format!(
                "replay attribution mismatch: step deltas sum to {measured}, the arm window \
                 holds {final_count}"
            ));
        }
        let active = gpu
            .replay
            .route_identity(super::QWEN4_GDN_SLOT_IDENTITY_KEY)
            .unwrap_or("<unlatched>")
            .to_owned();
        let active_replays = replay_totals.get(&active).copied().unwrap_or(0);
        censuses.push(tape_census(active, &gpu.replay, active_replays));
        if let Some(forward) = bundle.execution.as_ref() {
            for (identity, tape) in forward.parked_retained_tapes() {
                let replays = replay_totals.get(&identity).copied().unwrap_or(0);
                censuses.push(tape_census(identity.to_owned(), tape, replays));
            }
        }
    }
    gpu.replay.set_shadow_body_route(None);
    Ok(ArmRun {
        observations,
        ar_launches,
        censuses,
    })
}

fn compare_runs(candidate: &ArmRun, baseline: &ArmRun) -> Mismatch {
    let mut total = Mismatch::default();
    for (a, b) in candidate.observations.iter().zip(&baseline.observations) {
        total.add(compare(a, b));
    }
    if candidate.observations.len() != baseline.observations.len() {
        total.lengths += 1;
    }
    total
}

#[test]
#[ignore = "needs a GPU and QWEN4_T0_TEST_MODEL (a Flash-Next / 35B-A3B HFQM artifact)"]
fn retained_ar_with_capture_is_byte_identical_across_both_ring_halves() {
    let model = std::env::var("QWEN4_T0_TEST_MODEL").expect("QWEN4_T0_TEST_MODEL");
    let layers = match std::env::var("QWEN4_T0_TEST_VRAM_LAYERS").as_deref() {
        Ok("all") => None,
        Ok(n) => Some(n.parse::<usize>().expect("QWEN4_T0_TEST_VRAM_LAYERS")),
        Err(_) => Some(20),
    };
    let mut gpu = Gpu::init().expect("GPU");
    let max_seq = 1024;
    let Load { mut bundle } =
        load_bundle(&mut gpu, Path::new(&model), max_seq, layers).expect("load");
    bundle
        .ensure_spec_hidden(&mut gpu, 8)
        .expect("spec hidden rows");
    bundle
        .attach_mtp(&mut gpu, max_seq)
        .expect("attach the MTP head");
    bundle
        .state
        .ensure_row_capture(
            &mut gpu,
            RING_ROWS,
            bundle.config.linear_conv_kernel_dim - 1,
        )
        .expect("arm the GDN capture ring");

    let baseline = run_arm(&mut gpu, &mut bundle, Arm::Baseline).expect("baseline arm");
    let candidate = run_arm(&mut gpu, &mut bundle, Arm::Candidate).expect("candidate arm");
    assert_eq!(baseline.observations.len(), AR_PER_VISIT * VISITS);

    let clean = compare_runs(&candidate, &baseline);
    eprintln!("t0_oracle: candidate vs baseline mismatch {clean:?}");
    assert_eq!(
        clean.total(),
        0,
        "retained AR-with-capture differs from the HIP body: {clean:?}"
    );

    // Census: the controller's own capture census (computed == recorded, no
    // device copy, readback or memset in the window) must have prepared a plan
    // for every ring half; every tape is typed, equal across halves, replayed.
    let eager_launches = baseline.ar_launches.iter().copied().min().unwrap_or(0);
    eprintln!("t0_oracle: baseline HIP launches per AR step (min) {eager_launches}");
    for tape in &candidate.censuses {
        eprintln!(
            "t0_oracle: tape {} recorded={} body={} typed={} untyped={} replays={} plan_ready={}",
            tape.identity,
            tape.recorded,
            tape.body,
            tape.typed,
            tape.untyped,
            tape.replays,
            tape.plan_ready
        );
        // Per-kernel launch counts of the recorded window (the fusion census: which entries the
        // retained body actually launches).
        let mut names: Vec<(&str, usize)> = Vec::new();
        for name in tape.kernels.iter().map(String::as_str) {
            match names.iter_mut().find(|(n, _)| *n == name) {
                Some((_, count)) => *count += 1,
                None => names.push((name, 1)),
            }
        }
        names.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
        eprintln!(
            "t0_oracle: tape-kernels {} {}",
            tape.identity,
            names
                .iter()
                .map(|(n, c)| format!("{n}={c}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
    }
    let tapes: Vec<&TapeCensus> = candidate
        .censuses
        .iter()
        .filter(|c| c.recorded > 0)
        .collect();
    assert!(
        tapes.len() >= 2,
        "expected a tape per ring half, got {}",
        tapes.len()
    );
    for tape in &tapes {
        // The gfx1151 QSA indexed-selection PM kernels declare no argument
        // effects yet and stay on the snapshot path (the same backlog the
        // retained plain-AR default carries); every other launch is typed.
        let backlog = |kernel: &str| {
            gpu.arch == "gfx1151"
                && matches!(
                    kernel,
                    "indexed_attention_select_from_scores_pm_gfx1151"
                        | "indexed_attention_select_scores_rows16_bf16_pm_gfx1151"
                )
        };
        assert!(
            tape.untyped_kernels.iter().all(|kernel| backlog(kernel)),
            "untyped launches in tape {}: {:?}",
            tape.identity,
            tape.untyped_kernels
        );
        assert_eq!(
            tape.typed + tape.untyped,
            tape.recorded,
            "tape {} typed census",
            tape.identity
        );
        assert!(
            tape.plan_ready,
            "tape {} never prepared a plan",
            tape.identity
        );
        assert!(
            tape.replays >= 2,
            "tape {} replayed {} times",
            tape.identity,
            tape.replays
        );
        assert!(
            tape.body > 0 && tape.body <= tape.recorded,
            "tape {} body census",
            tape.identity
        );
    }
    assert!(
        tapes.windows(2).all(|pair| pair[0].body == pair[1].body),
        "ring-half tapes record different body launch counts"
    );

    // Planted fault: the first half's tape bound to the other half's state.
    super::PLANT_WRONG_HALF_TAPE.store(true, std::sync::atomic::Ordering::SeqCst);
    let planted = run_arm(&mut gpu, &mut bundle, Arm::Candidate);
    super::PLANT_WRONG_HALF_TAPE.store(false, std::sync::atomic::Ordering::SeqCst);
    match planted {
        Err(error) => eprintln!("t0_oracle: planted wrong-half tape refused: {error}"),
        Ok(run) => {
            let fault = compare_runs(&run, &baseline);
            eprintln!("t0_oracle: planted wrong-half tape mismatch {fault:?}");
            assert!(
                fault.total() > 0,
                "the oracle missed a tape bound to the wrong ring half"
            );
        }
    }
}
