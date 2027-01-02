// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Continuous-batch staging, moved out of the daemon load handler.
//!
//! This block constructs `Qwen35DecodeBatchState` and
//! the EP `Qwen35DecodeBatchEpState`, and it was the single largest remaining
//! reason the daemon named architecture types at all (17 of 87 uses).
//!
//! It belongs here rather than in the daemon because `LoadedModel` already
//! owns the typed fields these write (`qwen35_decode_batch`,
//! `EpArch::Qwen35 { batch, .. }`) — only the
//! *construction* had leaked upward.
//!
//! `ContinuousBatchScheduler` lives in `hipfire-engine`, which is *above* this
//! crate, so staging returns the two numbers the scheduler needs and the
//! caller constructs it. That keeps the dependency edge pointing one way.
//!
//! The body is a verbatim move: identical branch order, identical fail-closed
//! EP invariants, identical operator-visible `[daemon]` / `[daemon][EP]`
//! strings. Only the local `staged_*` variables became [`BatchStaging`]
//! fields.

use crate::LoadedModel;
use rdna_compute::Gpu;

/// What the load handler needs to know after staging.
#[derive(Debug, Default, Clone, Copy)]
pub struct BatchStaging {
    /// Continuous batching is live for this model.
    pub capable: bool,
    /// Scheduler slot count (0 when not staged).
    pub slots: usize,
    /// Per-lane KV capacity, clamped to what independent attention admits.
    pub lane_capacity: usize,
    /// The expert-parallel (TP=4) route was taken rather than single-GPU.
    pub ep: bool,
    /// EP slot count, mirrored for the receipt.
    pub ep_slots: usize,
    /// EP lane capacity, mirrored for the receipt.
    pub ep_lane_cap: usize,
    /// The VMM continuous-batching route was staged (per-request VMM KV in
    /// `Qwen35Bundle::vmm_store`, no fixed lanes).
    pub vmm: bool,
    /// Admitted VMM step row budget (scratch-fitted `serve.max_batch_tokens`).
    pub row_budget: usize,
}

/// Load-time request for the VMM continuous-batching route.
#[derive(Debug, Clone, Copy)]
pub struct VmmStagingRequest {
    /// Global trunk-row budget per step (`serve.max_batch_tokens`).
    pub row_budget: usize,
    /// `Exact` (default; byte-identical to the singleton route) or
    /// `Nonexact` (only under `HIPFIRE_SERVE_BATCH_NONEXACT=1`).
    pub route: hipfire_arch_qwen35::forward_slots::vmm::VmmRoute,
    /// Decode requests as cross-request batched MTP spec lanes when the
    /// model serves MTP (`serve_vmm_batch.spec`, default on).
    pub spec: bool,
    /// Admit sampled (temperature>0) requests to the batch route for lane
    /// modes proven byte-identical to the same-mode singleton
    /// (`serve_vmm_batch.sampled`, `serve.batch_sampled`, default off).
    pub sampled: bool,
}

fn vmm_lane_request(
    arch_id: u32,
    requested: usize,
    row_budget: usize,
    exact: hipfire_config::LaneRowExact,
    window_block: Option<usize>,
) -> Option<usize> {
    let slots = if arch_id == hipfire_arch_raon::ARCH_ID {
        // Shorter Raon verifies can change tokens. Exact lanes need the singleton block.
        let rows = match exact {
            hipfire_config::LaneRowExact::Off => 1,
            _ => window_block.unwrap_or(1),
        };
        requested.min(row_budget.checked_div(rows)?)
    } else {
        requested
    };
    (slots >= 2).then_some(slots)
}

/// The `(exact, window_block)` pair `vmm_lane_request` receives for a load.
/// Raon passes the row-exact mode and the speculator block through only when
/// the request windows (`req.spec`); every other family, and Raon without
/// spec, gets `(Off, None)`, the AR control that divides by one row
/// (HIPF-2071 S4). The request travels by reference so the call site cannot
/// flip the `spec` flag with a one-token edit (HIPF-2231 S1, HIPF-2242 N1).
fn lane_row_exact_choice(
    arch_id: u32,
    req: &VmmStagingRequest,
    exact: hipfire_config::LaneRowExact,
    window_block: Option<usize>,
) -> (hipfire_config::LaneRowExact, Option<usize>) {
    if arch_id == hipfire_arch_raon::ARCH_ID && req.spec {
        (exact, window_block)
    } else {
        (hipfire_config::LaneRowExact::Off, None)
    }
}

/// True when embedding and lm_head formats admit the batched decode kernels.
pub fn qwen_batch_weight_formats_supported(
    weights: &hipfire_arch_qwen35::qwen35::Qwen35Weights,
) -> bool {
    use hipfire_runtime::llama::EmbeddingFormat;
    use rdna_compute::DType;
    let embd_ok = matches!(
        weights.embd_format,
        EmbeddingFormat::HFQ4G256 | EmbeddingFormat::Q8_0
    );
    let lm_ok = matches!(
        weights.output.gpu_dtype,
        DType::Q8_0
            | DType::HFQ4G256
            | DType::MQ4G256
            | DType::HFQ6G256
            | DType::MQ6G256
            | DType::MQ3G256
    );
    embd_ok && lm_ok
}

/// Stage continuous batching for `m`, returning what the caller must publish.
///
/// Returns `Err` when staging leaves no usable pool behind: any device-sync
/// or GPU-free failure during batch publication/cleanup is fatal (the batch
/// is unpublished and the sequential PBS/partial pool is drained or
/// untrusted). The caller must roll back the whole staged model and never
/// emit a `loaded` ack. `Ok` preserves the safe sequential fallback: failed
/// optional allocation, or a failed peer-enable whose cleanup succeeds with
/// the sequential pool intact, simply reports `capable == false`.
pub fn stage_continuous_batch(
    m: &mut LoadedModel,
    gpu: &mut Gpu,
    requested: usize,
    vmm: Option<VmmStagingRequest>,
) -> Result<BatchStaging, String> {
    let mut out = BatchStaging::default();
    if let Some(req) = vmm {
        let (exact, window_block) = lane_row_exact_choice(
            m.arch_id,
            &req,
            hipfire_config::qwen4_lane_row_exact(),
            m.speculator.as_ref().map(|spec| spec.block_size()),
        );
        let lane_request =
            vmm_lane_request(m.arch_id, requested, req.row_budget, exact, window_block);
        if let Some(requested) = lane_request {
            // Engine-loop families that stage lanes through `ArchModel`
            // (Gemma 4, LLaMA, Qwen2, dots-ocr, Inkling-2 and eligible
            // single-device DS4).
            let ds4 = m.arch_id == hipfire_arch_deepseek4::expert_source::DS4_ARCH_ID;
            let ds4_lanes_allowed = ds4_engine_lanes_allowed(
                ds4,
                m.deepseek4().is_some(),
                m.speculator.is_some(),
                m.pp,
                m.ep.is_some(),
                req.row_budget,
                requested,
            );
            if ds4 && hipfire_runtime::config::engine_loop() && req.row_budget < requested {
                eprintln!(
                    "[daemon] deepseek4 engine lanes refused: row_budget={} is below lanes={requested} — fallback to sequential",
                    req.row_budget
                );
            }
            if hipfire_runtime::config::engine_loop()
                && !m.engine_lanes_declined
                && ds4_lanes_allowed
            {
                let max_seq = m.max_seq;
                let arch_key = m.state.as_deref().map_or("unknown", |s| s.arch_key());
                let mut speculator = m.speculator.take();
                let qwen35 = m.qwen35().is_some();
                let drafter = speculator
                    .as_deref_mut()
                    // Qwen3.5 forks attached DFlash/MTP drafters into window
                    // lanes, so pass its drafter through even when req.spec is
                    // false. Other families (Inkling-2) window only with
                    // `serve.batch_spec`; without it their lanes run AR rows and
                    // a speculative request verifies on the resident state.
                    .filter(|_| req.spec || qwen35)
                    .map(|spec| spec as &mut dyn hipfire_runtime::spec::Speculator);
                let staged = m.state.as_deref_mut().and_then(|state| {
                    state.stage_engine_lanes(gpu, requested, req.sampled, drafter)
                });
                m.speculator = speculator;
                if let Some(staged) = staged {
                    return Ok(match staged {
                        Ok(()) => {
                            // What the staged lanes run, not what was requested: a family may
                            // stage fewer lanes (Maple caps an exact mode at its row-exact width)
                            // and runs no drafter it was offered but does not window.
                            let (lanes, windows) = m
                                .state
                                .as_deref_mut()
                                .and_then(|s| s.engine_lanes())
                                .map_or((requested, false), |l| (l.lane_capacity(), l.windows()));
                            eprintln!("[daemon] {arch_key} engine lanes staged: lanes={lanes} windows={windows}");
                            BatchStaging {
                                capable: true,
                                slots: lanes,
                                lane_capacity: max_seq,
                                vmm: true,
                                row_budget: req.row_budget,
                                ..BatchStaging::default()
                            }
                        }
                        Err(error) => {
                            eprintln!(
                                "[daemon] {arch_key} engine lanes refused: {error} — fallback to sequential"
                            );
                            BatchStaging::default()
                        }
                    });
                }
            }
            match crate::continuous_batch_route(m.arch_id) {
                // Qwen35's VMM route stays single-device only.
                Some(crate::ContinuousBatchRoute::Qwen35) if m.pp == 1 && m.ep.is_none() => {
                    return Ok(stage_qwen_vmm_batch(m, gpu, requested, req));
                }
                // Qwen4 lanes run under single, topology.ep (replicated
                // ranks, `Qwen4Bundle::stage_lanes`) and topology.pp
                // (band-scoped stores, `pp_stage_lanes`).
                Some(crate::ContinuousBatchRoute::Qwen4) => {
                    return Ok(stage_qwen4_lanes(m, gpu, requested, req));
                }
                _ => {}
            }
        }
        if m.arch_id == hipfire_arch_raon::ARCH_ID && requested > 1 {
            if lane_request.is_none() {
                // The row budget refused the lanes (HIPF-2071 N1).
                eprintln!(
                    "[daemon] Raon engine lanes refused: requested={requested} row_budget={} exact={exact:?} block={window_block:?} — fallback to sequential",
                    req.row_budget
                );
            } else if hipfire_runtime::config::engine_loop() {
                // The budget admitted lanes, but the loop did not stage them:
                // a declined load or a state without lane staging. Under the
                // legacy loop not staging is the expected default and stays
                // silent (HIPF-2231 N1).
                eprintln!(
                    "[daemon] Raon engine lanes not staged: requested={requested} row_budget={} exact={exact:?} block={window_block:?} (load declined or no lane staging) — fallback to sequential",
                    req.row_budget
                );
            }
            return Ok(out);
        }
        eprintln!(
            "[daemon] VMM continuous batch requested but unsupported (arch_id={} pp={} ep={}) — existing route",
            m.arch_id,
            m.pp,
            m.ep.is_some()
        );
    }
    // ── Continuous batch staging (must be before `loaded` ack) ──
    // Stage Qwen35DecodeBatchState (single-GPU) or
    // Qwen35DecodeBatchEpState (EP TP=4 pure gfx1201) + host scheduler.
    // `continuous_batch_capable` reflects the newly staged state, not the previous.
    // EP is batch-only: TP must be 4 and exactly 4×gfx1201, else fail closed.
    // Allocation failure advertises false and preserves sequential/poison handling.
    if requested > 1 && m.pp == 1 && m.ep.is_none() {
        match crate::continuous_batch_route(m.arch_id) {
            Some(crate::ContinuousBatchRoute::Qwen35) => {
                // Immutable borrow of `m` ends after this extraction; mutable borrow for batch field later is disjoint.
                let qwen_info = m.qwen35().map(|b| {
                    (
                        qwen_batch_weight_formats_supported(&b.weights),
                        b.scratch.repeat_buf.buf.size(),
                        b.config.head_dim,
                        b.config.clone(),
                        b.weights.embd_format,
                        b.weights.output.gpu_dtype,
                    )
                });
                if let Some((
                    weight_ok,
                    scratch_size,
                    head_dim,
                    config_clone,
                    embd_fmt,
                    out_dtype,
                )) = qwen_info
                {
                    if !weight_ok {
                        eprintln!(
                                            "[daemon] continuous batch requested but weight formats unsupported (embd={:?} lm_head={:?}) — fallback to sequential",
                                            embd_fmt, out_dtype
                                        );
                    } else {
                        let repeat_cap = (scratch_size / 4).max(1);
                        let max_attention_lane =
                            gpu.attention_q8_0_kv_independent_max_lane_capacity(head_dim);
                        let batch_lane_capacity = m.max_seq.min(max_attention_lane);
                        if batch_lane_capacity == 0 {
                            eprintln!(
                                                "[daemon] continuous batch unavailable: independent attention admits no lanes — fallback to sequential"
                                            );
                        } else {
                            if batch_lane_capacity < m.max_seq {
                                eprintln!(
                                                    "[daemon] continuous batch lane capacity clamped: requested={} supported={}",
                                                    m.max_seq,
                                                    batch_lane_capacity
                                                );
                            }
                            match hipfire_arch_qwen35::qwen35::Qwen35DecodeBatchState::new(
                                gpu,
                                &config_clone,
                                requested,
                                batch_lane_capacity,
                                repeat_cap,
                            ) {
                                Ok(batch_state) => {
                                    m.qwen35_mut().unwrap().qwen35_decode_batch = Some(batch_state);
                                    out.slots = requested;
                                    out.lane_capacity = batch_lane_capacity;
                                    out.capable = true;
                                    eprintln!(
                                                        "[daemon] continuous batch staged: slots={} lane_cap={} repeat_cap={}",
                                                        requested,
                                                        batch_lane_capacity,
                                                        repeat_cap
                                                    );
                                }
                                Err(e) => {
                                    eprintln!(
                                                        "[daemon] continuous batch allocation failed: {e} — fallback to sequential"
                                                    );
                                }
                            }
                        }
                    }
                } else {
                    eprintln!("[daemon] continuous batch requested but model state not Qwen35 — fallback to sequential");
                }
            }
            Some(crate::ContinuousBatchRoute::Qwen4) => {
                // The only qwen4 batch route is the exact fn-lanes store,
                // staged through the VMM branch above; there is no
                // fixed-lane qwen4 batch state.
                eprintln!("[daemon] qwen4 lanes need serve.vmm_batch — fallback to sequential");
            }
            Some(crate::ContinuousBatchRoute::MuseGlimmer) => match m.muse_glimmer_mut() {
                // The lanes share the singleton's verify scratch, so a DFlash
                // drafter (which owns that path) keeps the sequential route.
                Some(b) if b.drafter.is_none() => {
                    use hipfire_arch_muse_glimmer::lanes::GlimmerLanes;
                    let cap = b
                        .state
                        .max_seq
                        .min(GlimmerLanes::max_lane_capacity(gpu, &b.config));
                    match GlimmerLanes::new(gpu, &b.config, requested, cap) {
                        Ok(lanes) => {
                            b.lanes = Some(lanes);
                            out.slots = requested;
                            out.lane_capacity = cap;
                            out.capable = true;
                            eprintln!(
                                "[daemon] continuous batch staged: slots={requested} lane_cap={cap}"
                            );
                        }
                        Err(e) => eprintln!(
                            "[daemon] continuous batch allocation failed: {e} — fallback to sequential"
                        ),
                    }
                }
                _ => eprintln!(
                    "[daemon] continuous batch requested but glimmer has a DFlash drafter or no bundle — fallback to sequential"
                ),
            },
            None => {
                eprintln!("[daemon] continuous batch requested but not capable (arch_id={} pp={} ep={:?}) — fallback to sequential", m.arch_id, m.pp, m.ep.is_some());
            }
        }
    } else if requested > 1 && m.pp == 1 && m.ep.is_some() {
        // EP Qwen35 pure expert-parallel batch route: TP=4, 4×gfx1201, batch-only.
        let tp_ok =
            m.ep.as_ref()
                .map(|ep| ep.gpus.devices.len() == 4)
                .unwrap_or(false);
        let gfx_ok =
            m.ep.as_ref()
                .map(|ep| ep.gpus.devices.iter().all(|d| d.arch_caps.is_gfx1201()))
                .unwrap_or(false);
        let arch_ok = matches!(m.arch_id, 5 | 6);
        if !arch_ok || !tp_ok || !gfx_ok {
            eprintln!("[daemon][EP] continuous batch requires arch 5/6, TP=4, 4×gfx1201 (arch_ok={arch_ok} tp_ok={tp_ok} gfx_ok={gfx_ok}) — fail closed");
            out.capable = false;
        } else if let Some(ep) = m.ep.as_mut() {
            if let crate::EpArch::Qwen35 {
                config,
                weights,
                batch,
                prefill_pbs,
                prefill_partials,
                ..
            } = &mut ep.inner
            {
                // Format admission lives solely in
                // `validate_ep_batch_compatibility` below (single authority).
                // Derive capacities similar to single-GPU but via EP Gpus handle when possible.
                let max_attention_lane = ep.gpus.devices[0]
                    .attention_q8_0_kv_independent_max_lane_capacity(config.head_dim);
                let batch_lane_capacity = m.max_seq.min(max_attention_lane).max(1);
                let repeat_cap = 128usize.max(1);
                let prefill_chunk = hipfire_arch_qwen35::qwen35::prefill_max_batch_ep();
                if batch_lane_capacity == 0 || batch_lane_capacity >= m.max_seq + 1 {
                    eprintln!("[daemon][EP] continuous batch lane capacity invalid — fail closed");
                } else {
                    let load_cfg = hipfire_arch_qwen35::qwen35::Qwen35BatchLoadConfig::new(
                        requested,
                        batch_lane_capacity,
                        repeat_cap,
                        prefill_chunk,
                    );
                    // Fail-closed validation before allocation.
                    match hipfire_arch_qwen35::qwen35::validate_ep_batch_compatibility(
                        &ep.gpus, weights, config, &load_cfg,
                    ) {
                        Ok(compat) => {
                            // Enforce frozen invariants.
                            if compat.rank_count() != 4
                                || compat.rank_mask() != 0x0f
                                || compat.reduce()
                                    != hipfire_arch_qwen35::qwen35::Qwen35EpReduce::PeerRootedF32
                                || compat.topology()
                                    != hipfire_arch_qwen35::qwen35::Qwen35EpTopology::ExpertParallel
                            {
                                eprintln!("[daemon][EP] compat invariants violated — fail closed: rank_count={} mask={:#x} reduce={:?} topo={:?}", compat.rank_count(), compat.rank_mask(), compat.reduce(), compat.topology());
                            } else {
                                // Keep load-owned sequential PBS/partials intact through
                                // batch construction and peer enable so allocation or
                                // enable_peer_all failure can still fall back to them.
                                // Free them only at the publication boundary after both
                                // succeed (post-sync), retaining only the batch seed pool.
                                match hipfire_arch_qwen35::qwen35::Qwen35DecodeBatchEpState::new(
                                    &mut ep.gpus,
                                    weights,
                                    config,
                                    &load_cfg,
                                ) {
                                    Ok(ep_batch) => {
                                        // Attest receipt getters work before publishing.
                                        let _ = ep_batch.max_batch();
                                        let _ = ep_batch.lane_capacity();
                                        // Peer access MUST follow every peer-visible batch
                                        // allocation (partials + leased scratch); ROCm may
                                        // not retroactively map late allocs.
                                        match ep.gpus.enable_peer_all() {
                                            Ok(peer_access) => {
                                                // Publication transaction: sync, free unused
                                                // sequential owners, then publish batch. Any
                                                // cleanup failure must not leave batch=None
                                                // with empty PBS as a silent sequential path.
                                                let mut first_cleanup_err = None;
                                                for dev in ep.gpus.devices.iter_mut() {
                                                    if let Err(e) = dev.bind_thread() {
                                                        first_cleanup_err.get_or_insert(e);
                                                        continue;
                                                    }
                                                    if let Err(e) = dev.hip.device_synchronize() {
                                                        first_cleanup_err.get_or_insert(e);
                                                    }
                                                }
                                                if let Some(sync_err) = first_cleanup_err.take() {
                                                    // A failed device sync leaves neither pool
                                                    // trustworthy: free the batch best-effort
                                                    // and fail the whole load (never `loaded`
                                                    // ack on an unusable resident).
                                                    let cleanup_note = match ep_batch
                                                        .free_gpu(&mut ep.gpus)
                                                    {
                                                        Ok(()) => {
                                                            eprintln!("[daemon][EP] device sync failed after peer enable before sequential free: {sync_err:?} — fail closed (batch freed)");
                                                            String::new()
                                                        }
                                                        Err(cleanup_err) => {
                                                            eprintln!("[daemon][EP] device sync failed after peer enable before sequential free: {sync_err:?}; batch cleanup also failed: {cleanup_err:?} — fail closed");
                                                            format!("; batch cleanup also failed: {cleanup_err:?}")
                                                        }
                                                    };
                                                    return Err(format!("device sync failed after peer enable before sequential free: {sync_err:?}{cleanup_note}"));
                                                } else {
                                                    for (r, pbs) in
                                                        prefill_pbs.drain(..).enumerate()
                                                    {
                                                        if let Some(dev) =
                                                            ep.gpus.devices.get_mut(r)
                                                        {
                                                            if let Err(e) = dev.bind_thread() {
                                                                first_cleanup_err.get_or_insert(e);
                                                            }
                                                            if let Err(e) = pbs.free_gpu(dev) {
                                                                first_cleanup_err.get_or_insert(e);
                                                            }
                                                        }
                                                    }
                                                    for (r, p) in
                                                        prefill_partials.drain(..).enumerate()
                                                    {
                                                        if let Some(dev) =
                                                            ep.gpus.devices.get_mut(r)
                                                        {
                                                            if let Err(e) = dev.bind_thread() {
                                                                first_cleanup_err.get_or_insert(e);
                                                            }
                                                            if let Err(e) = dev.free_tensor(p) {
                                                                first_cleanup_err.get_or_insert(e);
                                                            }
                                                        }
                                                    }
                                                    if let Some(free_err) = first_cleanup_err {
                                                        // Sequential pool already drained — do not
                                                        // publish batch, free it, and fail the
                                                        // load as unusable (no silent empty-PBS
                                                        // sequential fallback).
                                                        let cleanup_note = match ep_batch
                                                            .free_gpu(&mut ep.gpus)
                                                        {
                                                            Ok(()) => {
                                                                eprintln!("[daemon][EP] sequential scratch free failed after peer enable: {free_err:?} — fail closed (batch freed; sequential pool unusable)");
                                                                String::new()
                                                            }
                                                            Err(cleanup_err) => {
                                                                eprintln!("[daemon][EP] sequential scratch free failed after peer enable: {free_err:?}; batch cleanup also failed: {cleanup_err:?} — fail closed (sequential pool unusable)");
                                                                format!("; batch cleanup also failed: {cleanup_err:?}")
                                                            }
                                                        };
                                                        return Err(format!("sequential scratch free failed after peer enable: {free_err:?}{cleanup_note}"));
                                                    } else {
                                                        *batch = Some(ep_batch);
                                                        out.slots = requested;
                                                        out.lane_capacity = batch_lane_capacity;
                                                        out.capable = true;
                                                        out.ep = true;
                                                        out.ep_slots = requested;
                                                        out.ep_lane_cap = batch_lane_capacity;
                                                        eprintln!("[daemon][EP] expert-parallel batch staged: slots={} lane_cap={} repeat_cap={} prefill_chunk={} reduce=peer_rooted_f32 rank_count=4 peer_access={}", requested, batch_lane_capacity, repeat_cap, prefill_chunk, peer_access);
                                                    }
                                                }
                                            }
                                            Err(enable_err) => {
                                                // Sequential owners untouched: a successful
                                                // batch free keeps the sequential fallback
                                                // usable. A failed free leaves neither pool
                                                // trustworthy — fail the whole load.
                                                match ep_batch.free_gpu(&mut ep.gpus) {
                                                    Ok(()) => {
                                                        eprintln!("[daemon][EP] enable_peer_all failed after batch alloc: {enable_err:?} — fail closed (batch freed; sequential pool preserved)");
                                                    }
                                                    Err(cleanup_err) => {
                                                        eprintln!("[daemon][EP] enable_peer_all failed after batch alloc: {enable_err:?}; cleanup also failed: {cleanup_err:?} — fail closed");
                                                        return Err(format!("enable_peer_all failed after batch alloc: {enable_err:?}; batch cleanup also failed: {cleanup_err:?}"));
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    Err(e) => {
                                        // Sequential owners untouched — sequential fallback remains usable.
                                        eprintln!("[daemon][EP] expert-parallel batch allocation failed: {e} — fail closed (sequential pool preserved)");
                                    }
                                }
                            }
                        }
                        Err(e) => {
                            eprintln!("[daemon][EP] expert-parallel batch compatibility failed: {e} — fail closed");
                        }
                    }
                }
            } else {
                eprintln!(
                    "[daemon][EP] continuous batch requested but EP arch not Qwen35 — fail closed"
                );
            }
        }
    } else if requested > 1 {
        eprintln!("[daemon] continuous batch requested but not capable (arch_id={} pp={} ep={:?}) — fallback to sequential", m.arch_id, m.pp, m.ep.is_some());
    }
    // Qwen EP peer finalization after every optional batch alloc/cleanup path.
    // Load defers enable_peer_all so late batch scratch is peer-mapped; sequential
    // (requested<=1) never hits the batch success enable, so without this the flag
    // stays false and EP falls through to RCCL / HIP host-staging allreduce.
    // Batch success already enabled → skip. Err/false: report truthfully; do not
    // claim peer-rooted when unavailable (sequential owners stay usable).
    if let Some(ep) = m.ep.as_mut() {
        if matches!(&ep.inner, crate::EpArch::Qwen35 { .. }) && !ep.gpus.peer_access_enabled {
            match ep.gpus.enable_peer_all() {
                Ok(true) => {
                    eprintln!(
                        "[daemon][EP] peer access enabled after staging (sequential/fallback path)"
                    );
                }
                Ok(false) => {
                    eprintln!("[daemon][EP] peer access incomplete after staging — peer-rooted path unavailable");
                }
                Err(e) => {
                    eprintln!("[daemon][EP] enable_peer_all failed after staging: {e:?} — peer-rooted path unavailable");
                }
            }
        }
    }
    Ok(out)
}

/// Whether a load may stage engine lanes as far as DeepSeek4 is concerned:
/// other architectures pass. DeepSeek4 engine lanes use only the ordinary
/// single-device AR bundle. A loaded drafter disables them even when
/// `serve.batch_spec` is off.
fn ds4_engine_lanes_allowed(
    ds4: bool,
    single_gpu_bundle: bool,
    has_speculator: bool,
    pp: usize,
    has_ep: bool,
    row_budget: usize,
    requested: usize,
) -> bool {
    !ds4 || (single_gpu_bundle && !has_speculator && pp == 1 && !has_ep && row_budget >= requested)
}

/// Return `gpu` from a finished planned kernel route to lazy loading before
/// the fn-lanes staging dispatches anything. A walked plan covers only the
/// header layouts and request shapes its walks drove, so the lane route of a
/// load whose plan did not walk the lanes would hit unplanned kernels.
/// Modules the plan already bound stay cached across the abort;
/// `abort_route_kernel_load` is CPU-only (joins compile workers), so no
/// device bind is needed.
fn leave_planned_route(gpu: &mut Gpu, label: &str) -> Result<(), String> {
    if !gpu.route_kernels_finished() {
        return Ok(());
    }
    gpu.abort_route_kernel_load()
        .map_err(|e| format!("kernel route reset failed ({label}): {e}"))?;
    eprintln!(
        "  kernels: {} [left the planned route: qwen4 fn-lanes ({label})]",
        crate::LAZY_KERNELS_NOTE
    );
    Ok(())
}

/// Opt-in that keeps fn-lanes on a D2-armed single-card load (`HIPFIRE_QWEN4_LANES_ON_D2=1`).
pub const LANES_ON_D2_ENV: &str = "HIPFIRE_QWEN4_LANES_ON_D2";

/// [`LANES_ON_D2_ENV`] from the process configuration (default off: lanes are refused there).
pub fn lanes_on_d2_enabled() -> bool {
    hipfire_config::developer_bool(LANES_ON_D2_ENV, false)
}

/// Why a Qwen4 load must not stage lanes: a SINGLE-card topology with `split_layers > 0` (the CPU
/// split, D2, owns the cold experts of those layers). The D2 CPU arm runs per lane (a lane step's
/// MoE is per lane on gfx1100: no cross-lane row-twin proof, and the executors are 4-row), so a
/// step of N lanes costs N singleton steps while a burst's prefills queue behind one another:
/// measured TTFT 16-60x the singleton's. `None` for every EP / PP load, for a single-card load
/// without D2 layers (e.g. a card that holds every expert) and when `allow` is set.
pub fn d2_single_card_lane_refusal(
    topology: &str,
    split_layers: usize,
    allow: bool,
) -> Option<String> {
    (topology == "single" && split_layers > 0 && !allow).then(|| {
        format!(
            "refused on a D2-armed single-card load ({split_layers} CPU-split layers; the per-lane D2 CPU arm \
             serialises lanes: step = N x singleton; TTFT 16-60x; set {LANES_ON_D2_ENV}=1 to keep lanes)"
        )
    })
}

/// Why a Qwen4 lane request cannot be staged at all: the lane store holds at
/// most [`hipfire_arch_qwen4::lane::MAX_LANES`] lanes, while the configuration
/// ceiling (`serve.continuous_batch_size`) is higher. Refused before any
/// device-byte accounting so the load logs the real cause and stays sequential.
pub fn qwen4_lane_capacity_refusal(requested: usize) -> Option<String> {
    let max = hipfire_arch_qwen4::lane::MAX_LANES;
    (requested == 0 || requested > max)
        .then(|| format!("lanes={requested} outside the lane store capacity 1..={max}"))
}

/// What an EP load reserves for the lane store its batch staging will make:
/// `(spec_k, copy)` for [`BatchLoadRequest`](crate::admission::BatchLoadRequest)
/// (`(None, false)` = AR lanes). The same predicate and K the staging applies
/// (`stage_qwen4_lanes`), so the resident-expert split reserves the bytes the
/// spec store will commit: `serve.batch_spec` on, native MTP explicitly on
/// (EP attaches heads only then),
/// K = the load's resolved draft depth clamped to the lane ring.
pub fn ep_spec_lane_reservation(
    batch_spec: bool,
    spec: hipfire_runtime::loader_api::SpecLoadCfg,
    gpu_arch: &str,
) -> (Option<usize>, bool) {
    let admitted = batch_spec && spec.mtp == Some(true);
    if !admitted {
        return (None, false);
    }
    let k =
        hipfire_arch_qwen4::ep::ep_lane_spec_k(crate::carriers::qwen4_native_mtp_k(spec, gpu_arch));
    (
        Some(k),
        hipfire_arch_qwen4::ep::ep_default_copy_config(gpu_arch).is_some(),
    )
}

/// Stage the exact Flash-Next (qwen4) lane store beside the resident
/// bundle: native MTP lanes when `req.spec` (`serve.batch_spec`) is on and
/// the loaded model carries the MTP head, AR lanes otherwise. Qwen4 has only
/// the exact route: the non-exact `VmmRoute` and any
/// non-VMM QSA backend are refused, as is a lane store that does not fit the
/// free device memory. Every refusal logs the reason and keeps the singleton
/// route (`capable == false`); nothing is staged.
///
/// Topology (`Qwen4Bundle::lane_topology`):
/// - `single`: one-device budget check here, then `stage_lanes`.
/// - `ep`: replicated rank stores (the arch fans staging out and budgets
///   every rank against its own free memory). With `serve.batch_spec`, the MTP
///   head loaded, native-MTP
///   lanes are staged with the default
///   copy lane ([`hipfire_arch_qwen4::ep::ep_default_copy_config`]) and the
///   mesh lane transaction is armed
///   ([`hipfire_arch_qwen4::bundle::Qwen4Bundle::ep_mesh_lanes_arm`]): decode
///   runs as root-planned windows replayed on every rank. A spec store that
///   does not fit is a labeled refusal (per-rank byte message in the log):
///   AR lanes are staged instead and reported as `spec=off`, never as MTP.
///   Route-kernel ownership: only the load's `gpu` (rank 0) ever runs
///   `begin_route_kernels`; peer rank devices are never planned and stay
///   lazy, so resetting rank 0 is sufficient.
/// - `pp`: band-scoped stores through `pp_stage_lanes` (the arch budgets
///   every band on its own device and resets each band device's finished
///   route). Native MTP is unsupported: AR lanes. The daemon `gpu` is a
///   handle separate from `Gpus::devices`, so both are reset here.
fn stage_qwen4_lanes(
    m: &mut LoadedModel,
    gpu: &mut Gpu,
    requested: usize,
    req: VmmStagingRequest,
) -> BatchStaging {
    use hipfire_arch_qwen4::ep::{ep_lane_row_budget, ep_lane_store_device_bytes};
    use hipfire_arch_qwen4::Qwen4KvBackend;
    let refuse = |reason: &str| {
        eprintln!("[daemon] qwen4 lanes refused: {reason} — fallback to sequential");
        BatchStaging::default()
    };
    if req.route == hipfire_arch_qwen35::forward_slots::vmm::VmmRoute::Nonexact {
        return refuse("qwen4 has only the exact lane route");
    }
    if let Some(why) = qwen4_lane_capacity_refusal(requested) {
        return refuse(&why);
    }
    let max_seq = m.max_seq;
    let natural_spec_off = if !req.spec {
        Some("serve.batch_spec off")
    } else if !m.mtp_weights_present {
        Some("no MTP head loaded")
    } else if m.mtp_mode == "off" {
        Some("MTP mode off")
    } else {
        None
    };
    // The lane ring is `K + 1` rows and a verify block is at most
    // `LANE_MAX_ROWS` rows, so the lane draft depth is bounded by it.
    let spec_k = m
        .mtp_k
        .min(hipfire_arch_qwen4::gpu_forward_lanes::LANE_MAX_ROWS - 1)
        .max(1);
    let end_of_turn = m
        .tokenizer
        .as_ref()
        .and_then(|t| t.special_token_id("<|im_end|>"));
    let Some(bundle) = m.qwen4() else {
        return refuse("model state not Qwen4");
    };
    // A 35B load whose row-exact verify cell was refused for its device-code toolchain stages
    // AR lanes: native-MTP lane windows are AR-identical only through that cell. So does a 35B
    // load on an arch where its few-row lane MoE is not proven equal to the AR decode.
    let multi_row_refusal = hipfire_arch_qwen4::gpu_forward_lanes::moe35b_multi_row_lane_refusal(
        &bundle.config.profile,
        gpu.arch.as_str(),
        bundle.moe35b_rows_exact(),
    );
    if let (Some(why), true) = (&multi_row_refusal, req.spec) {
        eprintln!("[daemon] qwen4 lanes: {why}; staging AR lanes");
    }
    let natural_spec_off = natural_spec_off
        .or_else(|| {
            bundle
                .moe35b_cell_toolchain_refusal()
                .map(|_| "35B row-exact verify cell refused for this device-code toolchain")
        })
        .or_else(|| {
            multi_row_refusal
                .as_ref()
                .map(|_| "35B multi-row lane windows not proven on this GPU")
        });
    let topology = bundle.lane_topology();
    if let Some(why) =
        d2_single_card_lane_refusal(topology, bundle.split_layers().len(), lanes_on_d2_enabled())
    {
        eprintln!("[daemon] qwen4 lanes: {why} — fallback to sequential");
        return BatchStaging::default();
    }
    let topology_log = match topology {
        "pp" => format!("pp {}", m.pp),
        "ep" => format!(
            "ep {}",
            bundle
                .ep_mesh()
                .expect("topology ep has an attached EP mesh")
                .device_ids()
                .len()
        ),
        other => other.to_string(),
    };
    // PP stages AR lanes only: a spec config is never forwarded there. EP
    // stages native-MTP lanes. A single card on the engine loop stages
    // native-MTP lanes only under the native MTP drafter (its scheduler runs
    // their windows); any other drafter's requests verify on the resident
    // state beside AR lanes.
    let spec_off_reason: Option<String> = match (natural_spec_off, topology) {
        (None, "pp") => {
            eprintln!(
                "[daemon] qwen4 fn-lanes: native-MTP lanes are not supported under topology.pp yet; staging AR lanes"
            );
            Some("native-MTP unsupported under topology.pp".to_string())
        }
        (None, "single")
            if hipfire_runtime::config::engine_loop()
                && !m.engine_lanes_declined
                && !m.speculator.as_ref().is_some_and(|s| s.name() == "mtp") =>
        {
            Some("engine loop: speculative requests verify on the resident state".to_string())
        }
        (reason, _) => reason.map(str::to_string),
    };
    let spec_k = if topology == "ep" {
        hipfire_arch_qwen4::ep::ep_lane_spec_k(spec_k)
    } else {
        spec_k
    };
    let spec = spec_off_reason
        .is_none()
        .then_some(hipfire_arch_qwen4::lane::LaneSpecConfig {
            k: spec_k,
            end_of_turn,
            // EP mixed store: MTP state only for the lanes the concurrency
            // switch ever runs natively; the rest are AR-only lanes.
            spec_lanes: (topology == "ep").then(|| {
                hipfire_arch_qwen4::lane_switch::spec_lane_count(
                    requested,
                    hipfire_arch_qwen4::lane_switch::max_active(),
                )
            }),
        });
    let spec_on_k = spec.as_ref().map(|s| s.k);
    // A single card on the engine loop under the DFlash2 drafter stages AR
    // lanes that also verify its drafts: one draft block per lane window.
    let external_rows = (req.spec
        && spec.is_none()
        && multi_row_refusal.is_none()
        && topology == "single"
        && hipfire_runtime::config::engine_loop()
        && !m.engine_lanes_declined)
        .then(|| {
            m.speculator
                .as_ref()
                .filter(|s| s.name() == "dflash2")
                .map(|s| {
                    s.block_size()
                        .min(hipfire_arch_qwen4::gpu_forward_lanes::LANE_MAX_ROWS)
                })
        })
        .flatten()
        .filter(|&rows| rows > 1);
    if bundle.state.qsa_backend() != Qwen4KvBackend::Vmm {
        return refuse("QSA context backend is not VMM");
    }
    // The row budget and lane bytes are the EP load reservation's own rule and
    // helper (`Qwen4Carrier` reserves them before splitting the experts).
    let row_budget = ep_lane_row_budget(req.row_budget, requested);
    if topology == "single" {
        // The chunk the attached forward's scratch plan defaults to.
        let mode = bundle
            .forward_scratch_mode()
            .unwrap_or(hipfire_arch_qwen4::gpu_forward::Qwen4ForwardScratchMode::Full);
        let chunk =
            hipfire_arch_qwen4::gpu_forward::qwen4_prefill_chunk_requested(gpu, max_seq, mode);
        let Some(need) = ep_lane_store_device_bytes(
            &bundle.config,
            bundle.state_format(),
            Qwen4KvBackend::Vmm,
            max_seq,
            chunk,
            gpu.vmm_recommended_granularity().unwrap_or(1),
            requested,
            row_budget,
            // The external-verify ring is sized as a native-MTP lane's.
            spec_on_k.or(external_rows.map(|rows| rows - 1)),
            None,
        ) else {
            return refuse("lane store device bytes overflow");
        };
        // The native-MTP estimate does not charge the carry unless batch_exact
        // is on. External lanes keep it for dormant resident records.
        let need = if external_rows.is_some() {
            let Some(need) = bundle
                .external_lane_carry_bytes(requested)
                .and_then(|carry| need.checked_add(carry))
            else {
                return refuse("lane store device bytes overflow");
            };
            need
        } else {
            need
        };
        let free = match gpu.device_mem_info() {
            Ok((free, _)) => free as u64,
            Err(e) => return refuse(&format!("device memory query failed: {e}")),
        };
        if need > free {
            return refuse(&format!(
                "lane store needs {} MiB, {} MiB free (lanes={requested} row_budget={row_budget})",
                need >> 20,
                free >> 20
            ));
        }
    }
    // Return to lazy kernel loading before staging dispatches anything: the
    // load's walked plan may not cover the fn-lanes route (see
    // `leave_planned_route`). Modules the plan already bound stay cached.
    if let Err(e) = leave_planned_route(gpu, "daemon device") {
        return refuse(&e);
    }
    // The default copy lane of EP native-MTP lanes (the singleton's own
    // policy, `speculation.mtp_ngram_copy`); single-card lanes stay copy-off.
    let mut copy = (topology == "ep" && spec.is_some())
        .then(|| hipfire_arch_qwen4::ep::ep_default_copy_config(gpu.arch.as_str()))
        .flatten();
    let mut spec = spec;
    let mut spec_fallback: Option<String> = None;
    let staged = if topology == "pp" {
        let Some((bundle, gpus)) = m.qwen4_mesh_mut() else {
            return refuse("topology.pp bundle has no caller-owned mesh devices");
        };
        for (index, device) in gpus.devices.iter_mut().enumerate() {
            if let Err(e) = leave_planned_route(device, &format!("pp device {index}")) {
                return refuse(&e);
            }
        }
        bundle.pp_stage_lanes(gpus, requested, row_budget, spec)
    } else {
        match m.qwen4_mut() {
            Some(bundle) if external_rows.is_some() => bundle.stage_lanes_external(
                gpu,
                requested,
                row_budget,
                external_rows.unwrap_or_default(),
                end_of_turn,
            ),
            Some(bundle) => {
                match bundle.stage_lanes_with_copy(gpu, requested, row_budget, spec, copy) {
                    // A native-MTP EP store that does not fit (or is refused) is
                    // labeled and replaced by the AR store, never silently
                    // narrowed (no lower K, no copy dropped, no smaller context).
                    Err(e) if topology == "ep" && spec.is_some() => {
                        let reason = format!(
                            "EP native-MTP lanes (k={} copy={}) refused: {e}",
                            spec.map_or(0, |s| s.k),
                            if copy.is_some() { "on" } else { "off" }
                        );
                        eprintln!("[daemon] qwen4 fn-lanes: {reason}; staging AR lanes");
                        spec = None;
                        copy = None;
                        spec_fallback = Some(reason);
                        bundle.stage_lanes_with_copy(gpu, requested, row_budget, None, None)
                    }
                    other => other,
                }
            }
            None => return refuse("model state not Qwen4"),
        }
    };
    if let Err(e) = staged {
        return refuse(&format!("{topology} staging failed: {e}"));
    }
    let spec_on_k = spec.as_ref().map(|s| s.k);
    let spec_off_reason = spec_off_reason.or(spec_fallback);
    // EP native-MTP lanes decode through the mesh lane transaction.
    if topology == "ep" && spec_on_k.is_some() {
        match m.qwen4_mut() {
            Some(bundle) => {
                if let Err(e) = bundle.ep_mesh_lanes_arm(gpu, 1) {
                    return refuse(&format!("ep mesh lanes: {e}"));
                }
            }
            None => return refuse("model state not Qwen4"),
        }
    }
    // serve.batch_sampled: the lane stores take sampled requests (per-lane
    // host draws); recorded on every store of the topology (every EP rank,
    // every PP band). Greedy lanes are unaffected either way.
    match m.qwen4_mut() {
        Some(bundle) => bundle.set_lanes_sampled(req.sampled),
        None => return refuse("model state not Qwen4"),
    }
    // Engine window lanes draw sampled windows naive on the host; the resident
    // windows of the same requests verify naive too, so a parked request
    // continues the singleton's seeded stream. Device lane draws (gfx1201)
    // are another rule: there sampled requests stay resident.
    if topology == "single"
        && hipfire_runtime::config::engine_loop()
        && !m.engine_lanes_declined
        && spec_on_k.is_some()
        && req.sampled
    {
        if hipfire_arch_qwen4::lane::lane_device_sample(gpu) {
            eprintln!(
                "[daemon] qwen4 engine lanes: device lane draws; sampled speculative requests stay resident"
            );
            if let Some(store) = m.qwen4_mut().and_then(|bundle| bundle.lanes_mut()) {
                store.set_promote_sampled(false);
            }
        } else if let Some(drafter) = qwen4_mtp_drafter(m) {
            eprintln!(
                "[daemon] qwen4 engine lanes: sampled MTP verify = naive (HIPFIRE_MTP_SAMPLED_MODE ignored)"
            );
            drafter.force_sampled_naive();
        }
    }
    let Some(store) = m.qwen4().and_then(|bundle| bundle.lanes()) else {
        return refuse("lane store missing after staging");
    };
    let spec_log = match (spec_on_k, spec_off_reason) {
        (Some(k), _) => format!(
            "mtp K={k}{}",
            if topology == "ep" {
                format!(
                    " executor=ep-mesh copy={}",
                    if copy.is_some() { "on" } else { "off" }
                )
            } else {
                String::new()
            }
        ),
        (None, Some(reason)) => format!("off ({reason})"),
        (None, None) => "off".to_string(),
    };
    eprintln!(
        "[daemon] qwen4 fn-lanes staged: topology={topology_log} lanes={requested} row_budget={} spec={spec_log} sampled={} policy={}",
        store.row_budget(),
        store.sampled(),
        store.stage_policy().describe()
    );
    let row_budget = store.row_budget();
    // The greedy text contract (`Qwen4Bundle::greedy_verify_exact`): applied to the singleton
    // drafter and stated once where a lone greedy MTP request could otherwise verify on rows
    // other than the lanes'.
    let contract = m
        .qwen4()
        .filter(|bundle| {
            bundle.sampled_mtp_decision().exact_recipe()
                == Some(rdna_compute::retained_keys::VerifyRecipe::BatchedRows)
        })
        .map(|bundle| bundle.greedy_verify_exact());
    if let (Some(exact), Some(drafter)) = (contract, qwen4_mtp_drafter(m)) {
        drafter.set_greedy_exact_lanes(exact);
        if exact {
            eprintln!(
                "[daemon] qwen4 greedy MTP: lone requests verify on the exact rows while lanes are staged (serve.batch_exact): one text alone, in lanes, AR and MTP"
            );
        } else {
            eprintln!(
                "[daemon] qwen4 greedy MTP: lone requests keep the faster grouped verify (serve.batch_exact=off); their text can differ from the same request in lanes"
            );
        }
    }
    BatchStaging {
        capable: true,
        slots: requested,
        vmm: true,
        row_budget,
        lane_capacity: max_seq,
        ..Default::default()
    }
}

/// The load's native Qwen4 MTP drafter, when its speculator is one.
fn qwen4_mtp_drafter(
    m: &mut LoadedModel,
) -> Option<&mut hipfire_arch_qwen4::mtp_spec::Qwen4MtpDrafter> {
    m.speculator
        .as_mut()
        .and_then(|s| s.drafter_any_mut())
        .and_then(|any| any.downcast_mut::<hipfire_arch_qwen4::mtp_spec::Qwen4MtpDrafter>())
}

/// Stage the VMM continuous-batching store beside the resident Qwen35
/// bundle. No fixed-lane KV is allocated: request owners are created lazily
/// at admission, shaped like the resident (VMM) singleton KV. Any failure
/// keeps the existing singleton route (`capable == false`).
fn stage_qwen_vmm_batch(
    m: &mut LoadedModel,
    gpu: &mut Gpu,
    requested: usize,
    req: VmmStagingRequest,
) -> BatchStaging {
    let mut out = BatchStaging::default();
    let max_seq = m.max_seq;
    let Some(b) = m.qwen35_mut() else {
        eprintln!(
            "[daemon] VMM continuous batch requested but model state not Qwen35 — existing route"
        );
        return out;
    };
    // The executor's own coverage predicate (embedding/lm_head dtypes,
    // slots-body layer coverage, VMM KV route and flash plan) — not the
    // fixed-lane `qwen_batch_weight_formats_supported` gate.
    if let Err(e) = hipfire_arch_qwen35::forward_slots::vmm::vmm_executor_supports(
        gpu,
        &b.weights,
        &b.config,
        &b.kv_cache,
        req.route,
    ) {
        eprintln!("[daemon] VMM continuous batch unsupported for this model: {e} — existing route");
        return out;
    }
    // Requested trunk-row budget; when its stable scratch does not fit,
    // halve (never below the width) and report the admitted value — the
    // planner budget is the store's actual `row_budget()`.
    let mut row_budget = req.row_budget.max(requested);
    // Shared physical KV budget for every request owner: free VRAM after the
    // resident model, minus fixed headroom for executor scratch and
    // transient allocations. Admission/provision refuse past it.
    const KV_HEADROOM: usize = 1 << 30;
    loop {
        let free = gpu.device_mem_info().map(|(f, _)| f).unwrap_or(0);
        let kv_budget_bytes = free.saturating_sub(KV_HEADROOM);
        match hipfire_arch_qwen35::forward_slots::vmm::Qwen35VmmStore::new(
            gpu,
            &b.config,
            &b.kv_cache,
            requested,
            row_budget,
            kv_budget_bytes,
            req.route,
        ) {
            Ok(mut store) => {
                store.set_sampled(req.sampled);
                b.vmm_store = Some(store);
                out.capable = true;
                out.vmm = true;
                out.slots = requested;
                out.lane_capacity = max_seq;
                out.row_budget = row_budget;
                eprintln!(
                    "[daemon] VMM continuous batch staged: width={requested} row_budget={row_budget} (requested {}) max_seq_bound={max_seq} free_vram_mb={}",
                    req.row_budget,
                    free >> 20
                );
                break;
            }
            Err(e) if e.contains("out of memory") && row_budget / 2 >= requested => {
                eprintln!(
                    "[daemon] VMM continuous batch scratch for row_budget={row_budget} does not fit ({e}); halving"
                );
                row_budget /= 2;
            }
            Err(e) => {
                eprintln!(
                    "[daemon] VMM continuous batch unavailable: {e} (row_budget={row_budget}, free_vram_mb={}) — existing route",
                    free >> 20
                );
                break;
            }
        }
    }
    if out.vmm && req.spec {
        if gpu.arch_caps.is_gfx1100()
            && req.route == hipfire_arch_qwen35::forward_slots::vmm::VmmRoute::Exact
        {
            // gfx1100 exact AR uses singleton layers per request. Shared
            // speculative verify has a separate numerical/state contract.
            eprintln!("[daemon] gfx1100 Exact VMM: AR lanes only; batched speculative verification is not admitted");
        } else {
            stage_qwen_vmm_spec(m, gpu, requested, out.row_budget);
        }
    }
    out
}

/// Per-lane context cap of VMM spec lanes: the MTP head KV is dense per
/// lane, so the engine's head is loaded with this cap; longer requests
/// decode as AR lanes.
const VMM_SPEC_LANE_CAP: usize = 32768;

/// Stage the VMM store's speculation engine from the **actually loaded**
/// speculator (singleton load precedence DFlash > MTP > n-gram), never from
/// weight presence alone: a loaded DFlash draft installs a `VmmDflashEngine`
/// (shared draft weights, exact block-16 chain lanes) and never an MTP head;
/// an MTP speculator (or none) keeps the MTP engine path. Any refusal logs a
/// concrete reason and leaves AR lanes only.
fn stage_qwen_vmm_spec(m: &mut LoadedModel, gpu: &mut Gpu, lanes: usize, row_budget: usize) {
    if m.speculator.as_ref().is_some_and(|s| s.name() == "dflash") {
        stage_qwen_vmm_dflash(m, gpu, row_budget);
        return;
    }
    // `auto` armed by a dense load's own admission is a singleton decision:
    // the VMM lane engine stays AR unless MTP was asked for explicitly.
    if !m.mtp_weights_present
        || m.mtp_mode == "off"
        || (m.mtp_mode == "auto" && !m.mtp_measured_ar_floor())
    {
        return;
    }
    let cap = m.max_seq.min(VMM_SPEC_LANE_CAP);
    let k = m.mtp_k;
    let trunk_path = std::path::PathBuf::from(&m.model_path);
    let Some(b) = m.qwen35_mut() else {
        return;
    };
    let (head, errors) = crate::resolve_qwen35_mtp_head(
        &trunk_path,
        None,
        (b.config.dim, b.config.vocab_size),
        gpu,
        cap,
        None,
    );
    let Some(head) = head else {
        eprintln!(
            "[daemon] VMM spec lanes unavailable: MTP head not loaded ({}) — AR lanes",
            errors.join("; ")
        );
        return;
    };
    let route = hipfire_arch_qwen35::mtp_spec::MtpPromptRoute::from_own_prefill(
        hipfire_config::mtp_own_prefill(),
    );
    // AR's penalty window bound: the resident scratch's `repeat_buf` (what
    // `spec_prefill` passes every lane).
    let ar_cap = b.scratch.repeat_buf.buf.size() / 4;
    match hipfire_arch_qwen35::forward_slots::vmm::spec::VmmSpecEngine::new(
        gpu,
        &b.config,
        &b.dn_state,
        head,
        k,
        lanes,
        route,
        ar_cap,
    ) {
        Ok(engine) => {
            let lane_bytes = engine.lane_bytes();
            let store = b.vmm_store.as_mut().expect("staged above");
            match store.install_spec(engine) {
                Ok(()) => {
                    eprintln!("[daemon] VMM MTP lane footprint: lane_state={lane_bytes} B");
                    eprintln!("[daemon] VMM spec lanes staged: MTP K={k} lane_cap={cap}");
                }
                Err(engine) => engine.free_gpu(gpu),
            }
        }
        Err(e) => eprintln!("[daemon] VMM spec lanes unavailable: {e} — AR lanes"),
    }
}

/// Stage the VMM store's DFlash engine over the loaded singleton's resident
/// draft weights (shared by reference count, never reloaded). Eligibility is
/// derived from the resolved loaded speculator (`vmm_assets`: fixed-block
/// chain, no admitted retained PM4, adaptive block off) and the
/// store (Exact route, `max_rows >= block`), not from a second env parse.
fn stage_qwen_vmm_dflash(m: &mut LoadedModel, gpu: &mut Gpu, row_budget: usize) {
    let assets = match m
        .speculator
        .as_mut()
        .and_then(|s| s.drafter_any_mut())
        .and_then(|a| a.downcast_mut::<hipfire_arch_qwen35::dflash_spec::DflashSpeculator>())
    {
        Some(df) => df.vmm_assets(),
        None => Err("loaded speculator is not a Qwen3.5 DFlashSpeculator".to_string()),
    };
    let assets = match assets {
        Ok(a) => a,
        Err(e) => {
            eprintln!("[daemon] VMM DFlash lanes unavailable: {e} — AR lanes (singleton DFlash unchanged)");
            return;
        }
    };
    let Some(b) = m.qwen35_mut() else {
        hipfire_arch_qwen35::dflash_spec::release_shared_dflash_weights(gpu, assets.weights);
        return;
    };
    let route = b.vmm_store.as_ref().map(|s| s.route());
    if route != Some(hipfire_arch_qwen35::forward_slots::vmm::VmmRoute::Exact) {
        eprintln!(
            "[daemon] VMM DFlash lanes unavailable: store route {route:?} is not Exact (exactness is proven only on the Exact route) — AR lanes"
        );
        hipfire_arch_qwen35::dflash_spec::release_shared_dflash_weights(gpu, assets.weights);
        return;
    }
    let engine = match hipfire_arch_qwen35::forward_slots::vmm::dflash::VmmDflashEngine::new(
        gpu,
        &b.weights,
        &b.config,
        &b.dn_state,
        assets,
        row_budget.min(hipfire_arch_qwen35::qwen35::prefill::multi::MULTI_CHUNK_MAX_ROWS),
    ) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[daemon] VMM DFlash lanes unavailable: {e} — AR lanes");
            return;
        }
    };
    let receipt = engine.receipt();
    let (lane_bytes, snapshot_bytes) = (engine.lane_bytes(), engine.snapshot_bytes());
    let store = b.vmm_store.as_mut().expect("route checked above");
    let installed = match store.install_dflash(engine) {
        Ok(()) => {
            eprintln!(
                "[daemon] VMM DFlash lanes staged: block={} chunk_row_limit={} ctx_capacity={} (shared draft weights)",
                receipt.block_size, receipt.chunk_row_limit, receipt.ctx_capacity
            );
            eprintln!("[daemon] VMM DFlash lane footprint: lane_state={lane_bytes} B dn_snapshot={snapshot_bytes} B");
            true
        }
        Err(engine) => {
            eprintln!(
                "[daemon] VMM DFlash lanes unavailable: store row budget {} cannot run a {}-row block — AR lanes",
                store.row_budget(),
                receipt.block_size
            );
            engine.free_gpu(gpu);
            false
        }
    };
    // Lanes never run the verbatim-copy lookup: with lanes staged the
    // singleton must not either, or a request's text would depend on whether
    // it was promoted to a lane.
    if installed {
        if let Some(df) = m
            .speculator
            .as_mut()
            .and_then(|s| s.drafter_any_mut())
            .and_then(|a| a.downcast_mut::<hipfire_arch_qwen35::dflash_spec::DflashSpeculator>())
        {
            df.disarm_lookup("VMM DFlash lanes staged; lanes never run lookup");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        d2_single_card_lane_refusal, ds4_engine_lanes_allowed, ep_spec_lane_reservation,
        lane_row_exact_choice, qwen4_lane_capacity_refusal, VmmStagingRequest,
    };
    use hipfire_runtime::loader_api::SpecLoadCfg;

    /// The `(exact, window_block)` choice of the `stage_continuous_batch` call
    /// site (HIPF-2071 S4): Raon passes the row-exact mode and the speculator
    /// block through only under `req.spec`; every other load is the AR
    /// control `(Off, None)`. The request goes by reference, so a call site
    /// cannot flip `spec` with a one-token edit (mutant C3 of HIPF-2231 S1);
    /// the struct-update forms (HIPF-2242 C3/C4) stay deliberate rewrites.
    #[test]
    fn raon_lane_row_choice_passes_mode_and_block_only_under_spec() {
        use hipfire_config::LaneRowExact::{Greedy, GreedySeeded, Off};
        let raon = hipfire_arch_raon::ARCH_ID;
        let other = hipfire_arch_deepseek4::expert_source::DS4_ARCH_ID;
        let req = |spec: bool| VmmStagingRequest {
            row_budget: 4096,
            route: hipfire_arch_qwen35::forward_slots::vmm::VmmRoute::Exact,
            spec,
            sampled: false,
        };
        for mode in [Off, Greedy, GreedySeeded] {
            assert_eq!(
                lane_row_exact_choice(raon, &req(true), mode, Some(5)),
                (mode, Some(5))
            );
            assert_eq!(
                lane_row_exact_choice(raon, &req(true), mode, None),
                (mode, None)
            );
            assert_eq!(
                lane_row_exact_choice(raon, &req(false), mode, Some(5)),
                (Off, None)
            );
            assert_eq!(
                lane_row_exact_choice(other, &req(true), mode, Some(5)),
                (Off, None)
            );
            assert_eq!(
                lane_row_exact_choice(other, &req(false), mode, None),
                (Off, None)
            );
        }
    }

    #[test]
    fn raon_stages_only_lanes_that_fit_one_epoch() {
        use hipfire_config::LaneRowExact::{Greedy, GreedySeeded, Off};
        let slots = |requested, budget, mode, block| {
            super::vmm_lane_request(hipfire_arch_raon::ARCH_ID, requested, budget, mode, block)
        };
        assert_eq!(slots(2, 1, Off, None), None);
        assert_eq!(slots(2, 2, Greedy, None), Some(2));
        assert_eq!(slots(4, 2, Off, Some(5)), Some(2));
        assert_eq!(slots(2, 4, Off, None), Some(2));
        for mode in [Greedy, GreedySeeded] {
            assert_eq!(slots(2, 2, mode, Some(5)), None);
            assert_eq!(slots(3, 3, mode, Some(5)), None);
            assert_eq!(slots(2, 9, mode, Some(5)), None);
            assert_eq!(slots(4, 10, mode, Some(5)), Some(2));
            assert_eq!(slots(4, 12, mode, Some(3)), Some(4));
        }
        assert_eq!(
            super::vmm_lane_request(
                hipfire_arch_deepseek4::expert_source::DS4_ARCH_ID,
                4,
                2,
                Greedy,
                None
            ),
            Some(4)
        );
    }

    /// Lane counts past the store capacity (64) are refused up front with the cause named;
    /// 32 and 64 (the gfx942 stock-FP8 serve widths) pass.
    #[test]
    fn lane_capacity_refusal_bounds_are_one_to_sixty_four() {
        for ok in [1usize, 8, 32, 64] {
            assert_eq!(qwen4_lane_capacity_refusal(ok), None, "{ok}");
        }
        for bad in [0usize, 65, 128, 256] {
            let why = qwen4_lane_capacity_refusal(bad).expect("refused");
            assert!(
                why.contains(&format!("lanes={bad}")) && why.contains("1..=64"),
                "{why}"
            );
        }
    }

    /// The D2 lane refusal: single-card topology with CPU-split layers only, killed by the env.
    #[test]
    fn single_card_d2_loads_refuse_lanes_unless_allowed_and_nothing_else_changes() {
        // D2-armed single card: refused, with the one explanatory line naming the knob.
        let why = d2_single_card_lane_refusal("single", 5, false).expect("refused");
        assert!(
            why.contains("D2-armed single-card") && why.contains("HIPFIRE_QWEN4_LANES_ON_D2=1"),
            "{why}"
        );
        // The opt-in keeps lanes.
        assert_eq!(d2_single_card_lane_refusal("single", 5, true), None);
        // A single card without D2 layers (e.g. every expert resident) is unchanged.
        for allow in [false, true] {
            assert_eq!(d2_single_card_lane_refusal("single", 0, allow), None);
        }
        // EP and PP lane paths never see the refusal, whatever the split count.
        for topology in ["ep", "pp"] {
            for split in [0usize, 1, 40] {
                for allow in [false, true] {
                    assert_eq!(
                        d2_single_card_lane_refusal(topology, split, allow),
                        None,
                        "{topology} {split} {allow}"
                    );
                }
            }
        }
        // Default (variable unset): lanes are refused.
        assert!(!super::lanes_on_d2_enabled());
    }

    #[test]
    fn ep_native_mtp_lanes_stage_by_default() {
        let on = SpecLoadCfg {
            mtp: Some(true),
            mtp_k: Some(3),
            ..SpecLoadCfg::default()
        };
        assert_eq!(
            ep_spec_lane_reservation(true, on, "gfx1201").0,
            Some(3),
            "the default reserves the native-MTP lane store"
        );
    }

    #[test]
    fn ep_spec_reservation_follows_the_staging_predicate() {
        let on = SpecLoadCfg {
            mtp: Some(true),
            mtp_k: Some(3),
            ..SpecLoadCfg::default()
        };
        let (k, _) = ep_spec_lane_reservation(true, on, "gfx1201");
        assert_eq!(k, Some(3));
        // K is capped at the EP lane depth (`HIPFIRE_EP_MTP_LANE_K`, default 5).
        let wide = SpecLoadCfg {
            mtp_k: Some(63),
            ..on
        };
        let (k, _) = ep_spec_lane_reservation(true, wide, "gfx1201");
        assert_eq!(k, Some(5));
        // `serve.batch_spec` off, MTP not explicit: AR store.
        assert_eq!(
            ep_spec_lane_reservation(false, on, "gfx1201"),
            (None, false)
        );
        assert_eq!(
            ep_spec_lane_reservation(true, SpecLoadCfg::default(), "gfx1201"),
            (None, false)
        );
    }

    #[test]
    fn ds4_engine_lanes_require_single_device_ar_without_a_drafter_or_split_epoch() {
        assert!(ds4_engine_lanes_allowed(true, true, false, 1, false, 4, 4));
        // The attached draft is disqualifying even when the request flag is off.
        assert!(!ds4_engine_lanes_allowed(true, true, true, 1, false, 4, 4));
        // Heterogeneous bundles are not the single-GPU DeepSeek4 bundle.
        assert!(!ds4_engine_lanes_allowed(
            true, false, false, 1, false, 4, 4
        ));
        assert!(!ds4_engine_lanes_allowed(true, true, false, 2, false, 4, 4));
        assert!(!ds4_engine_lanes_allowed(true, true, false, 1, true, 4, 4));
        assert!(!ds4_engine_lanes_allowed(true, true, false, 1, false, 3, 4));
        // Other architectures are not gated by the DeepSeek4 facts.
        assert!(ds4_engine_lanes_allowed(false, false, true, 2, true, 1, 4));
    }
}
