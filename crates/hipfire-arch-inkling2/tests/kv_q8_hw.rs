// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! The shared Q8_0 KV codec of Inkling-2-Mini on the real model
//! (`Inkling2KvCodec::Q8`: one `rows * 1088` B plane per visit and side,
//! written by the shared Qwen Q8_0 writers, read by the `_q8` FA2 kernels), on
//! gfx1201 / gfx1100 / gfx1151.
//!
//! * `q8_vs_f16_first16_greedy_and_logit_envelope`: the same ~3000-token prompt
//!   (past the 1024-row SWA ring, so the ring wraps) on an F16 load and a Q8
//!   load; the F16 arm's greedy tokens teacher-force both arms through 16 steps
//!   (prefill logits, then 15 decode steps). Reports max |Δlogit| and top-1
//!   agreement; asserts finite logits and top-1 agreement >= 15 / 16.
//! * `q8_prefill_is_chunk_invariant`: Q8 prefill in one call vs two calls split
//!   at the 2048-row block rung (the second call wraps the SWA ring and reads
//!   the first from the committed Q8 cache): identical K/V plane bytes
//!   (downloaded and compared) and bitwise-identical last logits.
//! * `q8_served_decode_graph_equals_eager`: the served decode wrapper on a Q8
//!   load, product default (HIP graph or retained PM4, whichever the card and
//!   `HIPFIRE_REPLAY_BACKEND` select) vs the kill-switched eager arm, 16 steps:
//!   bitwise logits and K/V planes.
//! * `kv_state_bytes_q8_matches_the_measured_drop`: `kv_state_bytes(codec, n)`
//!   vs the device free-memory drop of the allocated state, F16 and Q8 after a
//!   warm-up pass, within 4 MiB.
//! * `unknown_kv_mode_is_refused_by_name` (no GPU) and
//!   `carrier_refuses_unknown_kv_mode_before_loading`.
//!
//! ```sh
//! INKLING2_MQ4=.../inkling2-mini-xts-c.hfq \
//!   cargo test --release -p hipfire-arch-inkling2 --test kv_q8_hw -- \
//!   --ignored --nocapture --test-threads=1
//! ```
//! (`HIPFIRE_GRAPH` / `HIPFIRE_AR_GRAPH` must not be `0`: the served test
//! compares the product default against its own kill-switched arm. Run
//! `HIPFIRE_REPLAY_BACKEND=hip` for the HIP graph, or
//! `HIPFIRE_REPLAY_BACKEND=redline HIPFIRE_REPLAY_TRANSPORT=pm4` for PM4.)

use hipfire_arch_inkling2::arch_model::{Inkling2Bundle, Inkling2State};
use hipfire_arch_inkling2::config::Inkling2Config;
use hipfire_arch_inkling2::decode_replay::{Pm4Route, StepRoute};
use hipfire_arch_inkling2::gpu::{kv_state_bytes, upload, Inkling2GpuState, Inkling2KvCodec};
use hipfire_arch_inkling2::weights::Inkling2Weights;
use hipfire_arch_inkling2::{
    admit_row, forward_decode_gpu, forward_plain_ar_gpu, forward_prefill_gpu,
    gfx1151_unpinned_eager, load_inkling2_bundle, serve_stats, EagerReason, PrefillLogits,
    ServeRoute,
};
use hipfire_runtime::hfq::HfqFile;
use hipfire_runtime::kv_backend::KvBackend;
use hipfire_runtime::loader_api::{LoadCtx, ModelSource, SpecLoadCfg};
use rdna_compute::Gpu;

/// Prompt rows of the envelope test: past the 1024-row ring.
const PROMPT_ROWS: usize = 3000;
/// Steps of the envelope test (prefill logits + 15 decode steps).
const STEPS: usize = 16;

fn artifact_path() -> String {
    std::env::var("INKLING2_MQ4").expect("set INKLING2_MQ4 to the typed-XTS .hfq")
}

fn open() -> (HfqFile, Inkling2Config) {
    let hfq = HfqFile::open(std::path::Path::new(&artifact_path())).expect("open artifact");
    let cfg = Inkling2Config::from_metadata_json(&hfq.metadata_json).expect("config");
    (hfq, cfg)
}

/// Deterministic ids inside the vocabulary (LCG); content is irrelevant.
fn tokens(n: usize, seed: u64) -> Vec<u32> {
    let mut s = 0x1234_5678_9abc_def0u64 ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) % 199_000) as u32 + 100
        })
        .collect()
}

fn load(gpu: &mut Gpu, max_seq: usize, codec: Inkling2KvCodec) -> Inkling2Bundle {
    // The owned decode default's registry (the ledger's provenance) records from before the first model allocation.
    hipfire_arch_inkling2::decode_serve::owned_registry_prelude(gpu).expect("owned prelude");
    let (hfq, cfg) = open();
    let weights = Inkling2Weights::load(&hfq, &cfg).expect("weights");
    let (gw, gs) = upload(&weights, &cfg, gpu, max_seq, codec).expect("upload");
    assert_eq!(gs.kv_codec, codec, "the state carries the load's codec");
    Inkling2Bundle {
        config: cfg,
        weights,
        state: Inkling2State { seq_pos: 0 },
        eos_tok: 200006,
        gpu_weights: Some(gw),
        gpu_state: Some(gs),
    }
}

fn teardown(mut b: Inkling2Bundle, gpu: &mut Gpu) {
    if let Some(gs) = b.gpu_state.take() {
        gs.free_gpu(gpu);
    }
    if let Some(gw) = b.gpu_weights.take() {
        gw.free_gpu(gpu);
    }
    // Weight slabs are released only by a drain: without it the next load
    // (24 GiB gfx1100) cannot fit a second copy of the weights.
    gpu.drain_pool();
}

fn reset(b: &mut Inkling2Bundle, gpu: &mut Gpu) {
    b.state.seq_pos = 0;
    b.gpu_state
        .as_mut()
        .expect("gpu state")
        .reset_session_state(gpu)
        .expect("reset");
}

fn argmax(row: &[f32]) -> u32 {
    row.iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |m, (i, &x)| {
            if x > m.1 {
                (i, x)
            } else {
                m
            }
        })
        .0 as u32
}

/// Every K then V plane of every visit, downloaded: `[visit * 2 + side]`
/// (Q8: one byte tensor per visit and side; F16: the side's head planes
/// concatenated).
fn q8_planes(b: &Inkling2Bundle, gpu: &Gpu) -> Vec<Vec<u8>> {
    let gs = b.gpu_state.as_ref().expect("gpu state");
    let mut out = Vec::new();
    for v in 0..gs.k_cache.len() {
        for side in [&gs.k_cache[v], &gs.v_cache[v]] {
            if gs.kv_codec.is_q8() {
                assert_eq!(side.len(), 1, "one Q8 plane per visit and side");
            }
            let mut bytes = Vec::new();
            for t in side {
                bytes.extend(gpu.download_raw_bytes(t).expect("download plane"));
            }
            out.push(bytes);
        }
    }
    out
}

fn first_diff(a: &[u8], b: &[u8]) -> Option<usize> {
    if a.len() != b.len() {
        return Some(a.len().min(b.len()));
    }
    a.iter().zip(b).position(|(x, y)| x != y)
}

fn assert_planes_equal(what: &str, a: &[Vec<u8>], b: &[Vec<u8>]) {
    assert_eq!(a.len(), b.len(), "{what}: plane count");
    for (i, (pa, pb)) in a.iter().zip(b).enumerate() {
        if let Some(off) = first_diff(pa, pb) {
            panic!(
                "{what}: visit {} {} plane differs at byte {off} (row {}, head {}, byte in head {})",
                i / 2,
                if i % 2 == 0 { "K" } else { "V" },
                off / 1088,
                (off % 1088) / 136,
                off % 136
            );
        }
    }
}

// ---------------------------------------------------------------------------
// (a) Q8 vs F16: greedy tokens and logit envelope
// ---------------------------------------------------------------------------

/// One arm: prefill the prompt (logits of its last row), then `STEPS - 1`
/// one-row decode steps. `forced` teacher-forces the fed tokens (the F16 arm's
/// greedy ids); without it the arm feeds its own argmax. Returns the fed
/// tokens (`STEPS`, the last one not fed) and the `STEPS` logit rows.
fn run_arm(
    gpu: &mut Gpu,
    codec: Inkling2KvCodec,
    prompt: &[u32],
    forced: Option<&[u32]>,
) -> (Vec<u32>, Vec<Vec<f32>>) {
    let mut b = load(gpu, PROMPT_ROWS + STEPS + 64, codec);
    reset(&mut b, gpu);
    let mut first = Vec::new();
    forward_prefill_gpu(&mut b, gpu, prompt, 0, PrefillLogits::Last(&mut first)).expect("prefill");
    let mut logits = vec![first];
    let mut fed = Vec::new();
    for i in 0..STEPS {
        let tok = match forced {
            Some(f) => f[i],
            None => argmax(logits.last().unwrap()),
        };
        fed.push(tok);
        if i + 1 == STEPS {
            break;
        }
        let row = forward_decode_gpu(&mut b, gpu, tok, prompt.len() + i)
            .unwrap_or_else(|e| panic!("{codec:?} decode step {i}: {e}"));
        logits.push(row);
    }
    teardown(b, gpu);
    (fed, logits)
}

#[test]
#[ignore = "needs the typed-XTS artifact on a gfx1201 / gfx1100 / gfx1151 card"]
fn q8_vs_f16_first16_greedy_and_logit_envelope() {
    let prompt = tokens(PROMPT_ROWS, 1);
    let mut gpu = Gpu::init().expect("gpu");
    let (greedy, f16) = run_arm(&mut gpu, Inkling2KvCodec::F16, &prompt, None);
    let (_, q8) = run_arm(
        &mut gpu,
        Inkling2KvCodec::Q8,
        &prompt,
        Some(greedy.as_slice()),
    );
    assert_eq!((f16.len(), q8.len()), (STEPS, STEPS));
    let (mut agree, mut max_abs) = (0usize, 0f32);
    for (i, (a, b)) in f16.iter().zip(&q8).enumerate() {
        assert_eq!(a.len(), b.len(), "step {i}: vocab length");
        assert!(
            a.iter().all(|x| x.is_finite()),
            "step {i}: F16 logits not finite"
        );
        assert!(
            b.iter().all(|x| x.is_finite()),
            "step {i}: Q8 logits not finite"
        );
        let d = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        let (ta, tb) = (argmax(a), argmax(b));
        eprintln!(
            "kv_q8 step {i:2}: max|dlogit| {d:.5}  top1 f16 {ta} q8 {tb}{}",
            if ta == tb { "" } else { "  DISAGREE" }
        );
        agree += (ta == tb) as usize;
        max_abs = max_abs.max(d);
    }
    eprintln!(
        "kv_q8 envelope: prompt {PROMPT_ROWS} rows, {STEPS} steps, max |dlogit| {max_abs:.5}, top-1 agreement {agree}/{STEPS}"
    );
    assert!(
        agree + 1 >= STEPS,
        "top-1 agreement {agree}/{STEPS} (need >= {})",
        STEPS - 1
    );
}

// ---------------------------------------------------------------------------
// (b) chunk invariance of the Q8 stage + commit
// ---------------------------------------------------------------------------

#[test]
#[ignore = "needs the typed-XTS artifact on a gfx1201 / gfx1100 / gfx1151 card"]
fn q8_prefill_is_chunk_invariant() {
    let prompt = tokens(2600, 2);
    // At a split off the block rungs (512 / 1024 / 2048) the blocked prefill
    // is not bitwise chunk-invariant even with F16 KV: the block rows change
    // the visit math (gfx1201, split 1337: visit 1 K differs at row 0 on F16
    // and on Q8 alike). At a rung both runs see the same blocks, so the Q8
    // stage, its commit and the cross-call cache reads must reproduce the
    // one-call bytes exactly.
    let split = 2048usize;
    let kv = Inkling2KvCodec::Q8;
    let mut gpu = Gpu::init().expect("gpu");
    let max_seq = prompt.len() + 64;

    let mut b = load(&mut gpu, max_seq, kv);
    reset(&mut b, &mut gpu);
    let mut one = Vec::new();
    forward_prefill_gpu(&mut b, &mut gpu, &prompt, 0, PrefillLogits::Last(&mut one))
        .expect("one-call prefill");
    let planes_one = q8_planes(&b, &gpu);
    teardown(b, &mut gpu);

    let mut b = load(&mut gpu, max_seq, kv);
    reset(&mut b, &mut gpu);
    forward_prefill_gpu(&mut b, &mut gpu, &prompt[..split], 0, PrefillLogits::None)
        .expect("first chunk");
    let mut two = Vec::new();
    forward_prefill_gpu(
        &mut b,
        &mut gpu,
        &prompt[split..],
        split,
        PrefillLogits::Last(&mut two),
    )
    .expect("second chunk");
    let planes_two = q8_planes(&b, &gpu);
    teardown(b, &mut gpu);

    assert!(one.iter().all(|x| x.is_finite()), "last logits not finite");
    assert_planes_equal("one call vs split", &planes_one, &planes_two);
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        bits(&one),
        bits(&two),
        "last logits differ between the one-call and the split prefill"
    );
    eprintln!(
        "kv_q8 chunk invariance: {} rows in one call vs split at {split}: {} planes identical, last logits bitwise equal",
        prompt.len(),
        planes_one.len()
    );
}

// ---------------------------------------------------------------------------
// (c) served decode: retained route == eager, Q8
// ---------------------------------------------------------------------------

fn set_graph_flags(gpu: &mut Gpu, graph_forward: Option<bool>) {
    let mut f = (*gpu.flags).clone();
    f.graph_ar = true;
    f.graph_forward = graph_forward;
    gpu.flags = std::sync::Arc::new(f);
}

/// One served arm on a fresh Q8 load: prefill, then `dec.len()` served steps.
/// `graph` = the product default; otherwise the kill switch (eager).
fn served_arm(
    gpu: &mut Gpu,
    graph: bool,
    prompt: &[u32],
    dec: &[u32],
) -> (Vec<Vec<f32>>, Vec<Vec<u8>>, Option<ServeRoute>) {
    let mut b = load(gpu, prompt.len() + dec.len() + 64, Inkling2KvCodec::Q8);
    reset(&mut b, gpu);
    forward_prefill_gpu(&mut b, gpu, prompt, 0, PrefillLogits::None).expect("prefill");
    if graph {
        admit_row(&b, gpu).unwrap_or_else(|why| panic!("the Q8 load is not admitted: {why}"));
    }
    let mut rows = Vec::new();
    for (i, &tok) in dec.iter().enumerate() {
        set_graph_flags(gpu, if graph { None } else { Some(false) });
        let mut l = Vec::new();
        let r = forward_plain_ar_gpu(&mut b, gpu, tok, prompt.len() + i, &mut l);
        set_graph_flags(gpu, None);
        r.unwrap_or_else(|e| panic!("served step {i} (graph {graph}): {e}"));
        rows.push(l);
    }
    let route = serve_stats(&b).and_then(|s| s.last_route);
    // STATUS gate 6 with the owned opt-in on: every served step after R's warm token was one G4-admitted submit.
    if graph {
        if let Some(s) = hipfire_arch_inkling2::decode_serve::owned_stats(&b) {
            let c = s.counters;
            eprintln!(
                "kv_q8 owned ledger: {c:?} decline {:?} failure {:?}",
                s.first_decline, s.first_failure
            );
            assert!(
                c.owned_steps == c.g4_admitted_steps
                    && c.g4_admitted_steps == c.submits
                    && c.submits == c.retired
                    && c.retired == c.commits
                    && c.fallback_tokens == 0
                    && s.first_decline.is_none()
                    && s.first_failure.is_none(),
                "owned ledger not clean: {c:?} {:?} {:?}",
                s.first_decline,
                s.first_failure
            );
            if matches!(route, Some(ServeRoute::Owned)) {
                assert_eq!(
                    c.owned_steps as usize,
                    dec.len() - 1,
                    "every step after R's warm token ran owned"
                );
            }
        }
    }
    let planes = q8_planes(&b, gpu);
    teardown(b, gpu);
    (rows, planes, route)
}

#[test]
#[ignore = "needs the typed-XTS artifact on a gfx1201 / gfx1100 / gfx1151 card"]
fn q8_served_decode_graph_equals_eager() {
    for var in ["HIPFIRE_GRAPH", "HIPFIRE_AR_GRAPH"] {
        assert_ne!(
            std::env::var(var).as_deref(),
            Ok("0"),
            "{var}=0 is the kill switch; this test compares the product default against it"
        );
    }
    let prompt = tokens(1500, 3);
    let dec = tokens(16, 4);
    let mut gpu = Gpu::init().expect("gpu");
    let (eager_rows, eager_planes, eager_route) = served_arm(&mut gpu, false, &prompt, &dec);
    assert_eq!(
        eager_route,
        Some(ServeRoute::Eager(EagerReason::Killed)),
        "the kill switch selects the incumbent eager decode"
    );
    let (rows, planes, route) = served_arm(&mut gpu, true, &prompt, &dec);
    let route = route.expect("a served step ran");
    eprintln!("kv_q8 served route after {} steps: {route:?}", dec.len());
    if gfx1151_unpinned_eager(&gpu).is_none() {
        let retained = match route {
            ServeRoute::Graph(StepRoute::Replay) | ServeRoute::Pm4(Pm4Route::Replay) => true,
            ServeRoute::Owned => true,
            _ => false,
        };
        assert!(
            retained,
            "the last of {} steps must be a replay of the retained route, got {route:?}",
            dec.len()
        );
    }
    // Halo with the default policy (unpinned, not killed): the served arm must have been the owned program,
    // not a silent eager fall-through (a declined route is caught by the ledger above; this catches "never
    // selected").
    #[cfg(feature = "lab")]
    if gpu.arch_caps.is_gfx1151()
        && hipfire_arch_inkling2::decode_serve::owned_default_policy(&gpu.arch_caps)
            == hipfire_arch_inkling2::OwnedDecodePolicy::StrictGfx1151
        && gfx1151_unpinned_eager(&gpu).is_some()
    {
        assert_eq!(
            route,
            ServeRoute::Owned,
            "the Halo default is on: the last served step must be an owned step"
        );
    }
    for (i, (a, b)) in eager_rows.iter().zip(&rows).enumerate() {
        assert!(
            a.iter().all(|x| x.is_finite()),
            "step {i}: logits not finite"
        );
        let diff = a
            .iter()
            .zip(b)
            .position(|(x, y)| x.to_bits() != y.to_bits());
        assert!(
            a.len() == b.len() && diff.is_none(),
            "step {i}: retained-route logits differ from eager at {diff:?}"
        );
    }
    assert_planes_equal("served route vs eager", &eager_planes, &planes);
    eprintln!(
        "kv_q8 served: {} steps bitwise equal to eager (logits and {} K/V planes)",
        dec.len(),
        planes.len()
    );
}

// ---------------------------------------------------------------------------
// (d) kv_state_bytes vs the measured free-memory drop
// ---------------------------------------------------------------------------

#[test]
#[ignore = "needs the typed-XTS artifact's config and a gfx1201 / gfx1100 / gfx1151 card"]
fn kv_state_bytes_q8_matches_the_measured_drop() {
    let (_hfq, cfg) = open();
    let mut gpu = Gpu::init().expect("gpu");
    let n = 65_536usize;
    // The first state of a process also pays one-time device allocations, so
    // each codec is measured after a warm-up pass (F16, Q8, F16, Q8; the last
    // two count): each warmed drop must equal its kv_state_bytes.
    let mut drops = Vec::new();
    for codec in [Inkling2KvCodec::F16, Inkling2KvCodec::Q8].repeat(2) {
        // Freed buffers park in the pool: drain it so each arm allocates fresh.
        gpu.drain_pool();
        let (free0, _) = gpu.device_mem_info().expect("mem info");
        let gs = Inkling2GpuState::new_with_max_seq(&mut gpu, &cfg, n, codec)
            .expect("allocate the state");
        let (free1, _) = gpu.device_mem_info().expect("mem info");
        let drop = free0 as i64 - free1 as i64;
        eprintln!(
            "kv {codec:?} state at max_seq {n}: kv_state_bytes {} MiB, measured drop {} MiB, state.kv_bytes {} MiB",
            kv_state_bytes(&cfg, n, codec) >> 20,
            drop >> 20,
            gs.kv_bytes >> 20
        );
        gs.free_gpu(&mut gpu);
        drops.push((codec, drop));
    }
    // gfx1151 (unified memory) reports more than kv_state_bytes: measured
    // +8.1 MiB for F16 and +2 MiB for Q8 at 65,536 rows on every warmed rerun
    // (2026-11-29). Likely heap overhead on the F16 load's 640 small SWA
    // planes (256 KiB each); either way it is well inside the 64 MiB state
    // slack of the load reserve. The discrete cards match to 4 MiB.
    let over_bound: i64 = if gpu.arch_caps.is_gfx1151() {
        16 << 20
    } else {
        4 << 20
    };
    for &(codec, drop) in &drops[2..] {
        let want = kv_state_bytes(&cfg, n, codec) as i64;
        assert!(
            drop - want >= -(4 << 20) && drop - want <= over_bound,
            "{codec:?}: measured drop {drop} B vs kv_state_bytes {want} B: off by {} B (bound -4 MiB..+{} MiB)",
            drop - want,
            over_bound >> 20
        );
    }
}

// ---------------------------------------------------------------------------
// (e) unknown kv mode strings are refused by name
// ---------------------------------------------------------------------------

#[test]
fn unknown_kv_mode_is_refused_by_name() {
    for raw in [None, Some(""), Some("auto"), Some("f16")] {
        assert_eq!(
            Inkling2KvCodec::from_kv_mode(raw).unwrap(),
            Inkling2KvCodec::F16
        );
    }
    for raw in ["q8", "q8_0"] {
        assert_eq!(
            Inkling2KvCodec::from_kv_mode(Some(raw)).unwrap(),
            Inkling2KvCodec::Q8
        );
    }
    for raw in ["fp8", "bf16", "fwht2", "fwht3", "fwht4", "q4", "garbage"] {
        let e = Inkling2KvCodec::from_kv_mode(Some(raw)).unwrap_err();
        assert!(e.contains("inkling2") && e.contains(raw), "{raw}: {e}");
    }
}

fn load_ctx<'a>(path: &'a str, gpu: &'a mut Gpu, kv: Option<&'a str>) -> LoadCtx<'a> {
    LoadCtx {
        path,
        max_seq: 4096,
        sequence: None,
        deepseek4_compute_placement: Default::default(),
        deepseek4_experts_per_token: None,
        draft_path: None,
        kv_mode_override: kv,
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
        gpu,
        gemma4_drafter_path: None,
        gemma4_draft_len: 3,
        xdna: None,
        batch_request: Default::default(),
        ep_ar_wire: Default::default(),
    }
}

#[test]
#[ignore = "needs the typed-XTS artifact (opened, never uploaded) and a GPU"]
fn carrier_refuses_unknown_kv_mode_before_loading() {
    let art = artifact_path();
    let mut gpu = Gpu::init().expect("gpu");
    for raw in ["fp8", "bf16", "fwht3", "garbage"] {
        let hfq = HfqFile::open(std::path::Path::new(&art)).expect("open artifact");
        let mut ctx = load_ctx(&art, &mut gpu, Some(raw));
        let e = match load_inkling2_bundle(ModelSource::Hfq(hfq), &mut ctx) {
            Ok(_) => panic!("kv mode {raw:?} was accepted"),
            Err(e) => e,
        };
        assert!(e.contains("inkling2") && e.contains(raw), "{raw}: {e}");
        eprintln!("kv_q8 refusal {raw:?}: {e}");
    }
}
