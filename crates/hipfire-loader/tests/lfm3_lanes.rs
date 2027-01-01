// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

//! Check LFM3 engine lanes against singleton state and independent lane repeats.
use hipfire_arch_lfm3::{
    config::MixerKind,
    forward,
    lfm3::{Lfm3State, Mixer},
    prefill::{
        prefill_resident_chunk_ops, PrefillOps, PrefillProject, PrefillScratch, PREFILL_CHUNK,
    },
};
use hipfire_loader::Lfm3Bundle;
use hipfire_runtime::{
    arch_model::ArchModel,
    batch_exact::class_row_exact,
    llama::argmax,
    mesh_family::{DecodeOut, LanePick, MeshFamily, MeshLanes, MeshRequest, MeshRunner},
    multi_gpu::Gpus,
};
use rdna_compute::Gpu;
use sha2::{Digest, Sha256};

const MAX_SEQ: usize = 320;
const LANE_CAPACITY: usize = 5;
const OFF_COMMITS: usize = 300;
const EXACT_COMMITS: usize = 256;

// Conv-ring tolerance of the chunked prefill against the singleton replay.
// Pinned about 8% above the observed maxima (see the eprintln of
// assert_conv_close); the logits tolerances of assert_logits_close cover the
// rest of the state through continued decode steps.
const CONV_PEAK_LIMIT: f32 = 0.5;
const CONV_RMS_LIMIT: f32 = 0.05;

struct OracleLane {
    tag: u64,
    prompt: Vec<u32>,
    ran: Vec<u32>,
    pending: u32,
    pick: LanePick,
    reference: Lfm3State,
}

#[derive(Default)]
struct LaneTrace {
    logits: Vec<[u8; 32]>,
    states: Vec<[u8; 32]>,
    boundary_logits: [u8; 32],
}

fn state_digest(gpu: &Gpu, state: &Lfm3State) -> [u8; 32] {
    let mut hash = Sha256::new();
    assert!(state.kv.quant_q8);
    let used = state.n_tokens * (state.kv.kv_dim / 32) * 34;
    for tensor in state.kv.k_gpu.iter().chain(&state.kv.v_gpu) {
        hash.update(&gpu.download_raw_bytes(tensor).unwrap()[..used]);
    }
    for tensor in &state.conv_states {
        hash.update(gpu.download_raw_bytes(tensor).unwrap());
    }
    hash.finalize().into()
}

fn assert_logits_equal(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: logits width");
    assert!(
        actual
            .iter()
            .zip(expected)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "{label}: logits differ"
    );
}

/// The shared-row comparison a tolerance applies to. Same-input pairs (abort
/// and reuse, layout repeats) drift far less than the 203/204 sampled pair,
/// whose lanes run different inputs through one shared forward.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SharedPair {
    SameInput,
    SampledPair,
}

fn assert_logits_close(
    actual: &[f32],
    expected: &[f32],
    label: &str,
    exact: hipfire_config::LaneRowExact,
    pair: SharedPair,
) {
    // Keep about 8% above each schedule's observed maxima. The sampled pair
    // has different inputs; its larger errors must not weaken the off-mode
    // gate or the same-input pairs.
    let (peak_limit, rms_limit) = match (exact, pair) {
        (hipfire_config::LaneRowExact::Off, _) => (0.20, 0.032), // HIPF-2101: 0.185253 / 0.029510
        (_, SharedPair::SameInput) => (0.20, 0.032), // HIPF-2120 abort/reuse: 0.019961 / 0.002925
        (_, SharedPair::SampledPair) => (0.375, 0.040), // HIPF-2120 203/204: 0.344983 / 0.037005
    };
    assert_eq!(actual.len(), expected.len(), "{label}: logits width");
    let mut max_abs = 0.0_f32;
    let mut max_rel = 0.0_f32;
    let mut sum_sq = 0.0_f64;
    let mut peak = 0;
    for (index, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite() && b.is_finite(),
            "{label}: non-finite logit at {index}: {a}, {b}"
        );
        let error = (a - b).abs();
        let scale = a.abs().max(b.abs());
        if error > max_abs {
            max_abs = error;
            peak = index;
        }
        if scale > 0.0 {
            max_rel = max_rel.max(error / scale);
        }
        sum_sq += f64::from(error).powi(2);
    }
    let rms = (sum_sq / actual.len() as f64).sqrt();
    eprintln!("{label}: max_abs={max_abs:e} max_rel={max_rel:e} rms={rms:e} index={peak} actual={} expected={}", actual[peak], expected[peak]);
    assert!(
        max_abs <= peak_limit && rms <= rms_limit,
        "{label}: max_abs={max_abs} at {peak}, rms={rms}"
    );
}

fn assert_state_equal(gpu: &Gpu, actual: &Lfm3State, expected: &Lfm3State, label: &str) {
    assert_eq!(actual.n_tokens, expected.n_tokens, "{label}: position");
    assert_eq!(
        state_digest(gpu, actual),
        state_digest(gpu, expected),
        "{label}: KV+conv"
    );
}

fn begin_lane(
    bundle: &mut Lfm3Bundle,
    gpus: &mut Gpus,
    runner: &mut MeshRunner,
    request: &MeshRequest,
    tag: u64,
    token: u32,
    pick: LanePick,
) -> Result<OracleLane, String> {
    let prompt = vec![token];
    let mut reference = Lfm3State::new_with_max_seq(&mut gpus.devices[0], &bundle.config, MAX_SEQ)?;
    let expected = forward::decode_step(
        &bundle.config,
        &bundle.weights,
        &mut reference,
        &mut gpus.devices[0],
        token,
        0,
    )?;

    bundle.begin_prompt(gpus, &prompt, 0)?;
    let (end, actual) = runner.prompt_epoch(request, bundle, gpus, &prompt, 1)?;
    assert_eq!(end, 1);
    let actual = actual.ok_or_else(|| "LFM3 prompt did not return logits".to_string())?;
    assert_logits_equal(&actual, &expected, "single-token prompt");
    assert_state_equal(&gpus.devices[0], &bundle.state, &reference, "prompt state");

    let pending = argmax(&actual);
    MeshLanes::park(
        bundle,
        gpus,
        tag,
        &prompt,
        &[],
        pending,
        MAX_SEQ - prompt.len(),
    )
    .map_err(|error| error.to_string())?;
    Ok(OracleLane {
        tag,
        prompt,
        ran: Vec::new(),
        pending,
        pick,
        reference,
    })
}

fn lane_mut(lanes: &mut [OracleLane], tag: u64) -> &mut OracleLane {
    lanes
        .iter_mut()
        .find(|lane| lane.tag == tag)
        .expect("lane tag")
}

fn inspect_exact_lane(bundle: &mut Lfm3Bundle, gpus: &mut Gpus, lane: &mut OracleLane) {
    let actual = lane_state_digest(bundle, gpus, lane, None);
    assert_eq!(
        actual,
        state_digest(&gpus.devices[0], &lane.reference),
        "tag {} at commit {}",
        lane.tag,
        lane.reference.n_tokens
    );
}

fn logits_digest(row: &[f32]) -> [u8; 32] {
    assert!(row.iter().all(|value| value.is_finite()));
    let mut hash = Sha256::new();
    for value in row {
        hash.update(value.to_le_bytes());
    }
    hash.finalize().into()
}

enum WindowProbe {
    Expired,
    OldestVisible,
}

fn lane_state_digest(
    bundle: &mut Lfm3Bundle,
    gpus: &mut Gpus,
    lane: &mut OracleLane,
    probe: Option<WindowProbe>,
) -> [u8; 32] {
    let mut tokens = lane.prompt.clone();
    tokens.extend_from_slice(&lane.ran);
    MeshLanes::unpark(bundle, gpus, lane.tag, &tokens, None)
        .unwrap_or_else(|error| panic!("unpark {}: {error}", lane.tag));
    assert_eq!(bundle.state.n_tokens, tokens.len());
    let digest = state_digest(&gpus.devices[0], &bundle.state);
    if let Some(probe) = probe {
        // The next query at tokens.len() includes its own key in the window.
        assert_eq!(bundle.config.sliding_window, 256);
        let expired = tokens.len() + 1 - bundle.config.sliding_window;
        let rows = match probe {
            WindowProbe::Expired => expired,
            WindowProbe::OldestVisible => expired + 1,
        };
        let mut block = [127u8; 34];
        block[..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // Q8_0 scale = 1 (FP16).
        let values = block.repeat(rows * (bundle.state.kv.kv_dim / 32));
        let mut changed = 0;
        for (index, layer) in bundle.weights.layers.iter().enumerate() {
            if bundle.config.mixer(index) == MixerKind::SlidingAttention {
                let Mixer::Attention(attn) = &layer.mixer else {
                    unreachable!()
                };
                let cache = &bundle.state.kv.v_gpu[attn.kv_idx];
                gpus.devices[0]
                    .hip
                    .memcpy_htod(&cache.buf, &values)
                    .unwrap();
                changed += 1;
            }
        }
        assert!(changed > 0 && !values.is_empty());
    }
    MeshLanes::park(
        bundle,
        gpus,
        lane.tag,
        &lane.prompt,
        &lane.ran,
        lane.pending,
        MAX_SEQ - tokens.len(),
    )
    .unwrap_or_else(|error| panic!("repark {}: {error}", lane.tag));
    digest
}

fn step_rows(
    bundle: &mut Lfm3Bundle,
    gpus: &mut Gpus,
    lanes: &mut [OracleLane],
    inputs: &[(u64, u32)],
    exact: hipfire_config::LaneRowExact,
    pair: SharedPair,
    commit: usize,
) -> Result<Vec<(u64, DecodeOut)>, String> {
    let rows: Vec<_> = inputs
        .iter()
        .map(|&(tag, token)| {
            let lane = lane_mut(lanes, tag);
            (tag, token, lane.pick)
        })
        .collect();
    let shared_rows = rows
        .iter()
        .filter(|(_, _, pick)| !class_row_exact(exact, pick.class()))
        .count();
    let outputs = MeshLanes::step_lanes(bundle, gpus, &rows)?;
    assert_eq!(outputs.len(), rows.len(), "commit {commit}: output count");

    let mut results = Vec::with_capacity(rows.len());
    for ((tag, input, pick), output) in rows.into_iter().zip(outputs) {
        let lane = lane_mut(lanes, tag);
        let row_exact = class_row_exact(exact, pick.class()) || shared_rows == 1;
        let position = lane.reference.n_tokens as u32;
        let expected = forward::decode_step(
            &bundle.config,
            &bundle.weights,
            &mut lane.reference,
            &mut gpus.devices[0],
            input,
            position,
        )?;
        let label = format!("commit {commit}, tag {tag}");
        match &output {
            DecodeOut::Logits(actual) if row_exact => {
                assert_logits_equal(actual, &expected, &label)
            }
            DecodeOut::Logits(actual) => {
                assert_logits_close(actual, &expected, &label, exact, pair)
            }
            DecodeOut::Top1(actual) => assert_eq!(*actual, argmax(&expected), "{label}: Top1"),
            DecodeOut::Device => return Err(format!("tag {tag}: unexpected device output")),
        }

        lane.ran.push(input);
        lane.pending = match &output {
            DecodeOut::Logits(row) => argmax(row),
            DecodeOut::Top1(token) => *token,
            DecodeOut::Device => return Err(format!("tag {tag}: unexpected device output")),
        };
        if row_exact {
            inspect_exact_lane(bundle, gpus, lane);
        }
        results.push((tag, output));
    }
    Ok(results)
}

fn input_at(tag: u64, step: usize) -> u32 {
    20 + ((tag as usize * 3 + step * 7) % 80) as u32
}

fn clear_lanes(bundle: &mut Lfm3Bundle, gpus: &mut Gpus, lanes: &mut Vec<OracleLane>) {
    for lane in lanes.drain(..) {
        MeshLanes::free_lane(bundle, lane.tag);
        lane.reference.free_gpu(&mut gpus.devices[0]);
    }
}

fn discard_lane(bundle: &mut Lfm3Bundle, gpus: &mut Gpus, lanes: &mut Vec<OracleLane>, tag: u64) {
    MeshLanes::free_lane(bundle, tag);
    let index = lanes
        .iter()
        .position(|lane| lane.tag == tag)
        .expect("lane tag");
    lanes.remove(index).reference.free_gpu(&mut gpus.devices[0]);
}

fn prove_abort_reuse(
    bundle: &mut Lfm3Bundle,
    gpus: &mut Gpus,
    runner: &mut MeshRunner,
    request: &MeshRequest,
    exact: hipfire_config::LaneRowExact,
) -> Result<(), String> {
    let mut lanes = vec![
        begin_lane(bundle, gpus, runner, request, 80, 3, LanePick::Top1)?,
        begin_lane(
            bundle,
            gpus,
            runner,
            request,
            81,
            5,
            LanePick::SampledLogits,
        )?,
        begin_lane(bundle, gpus, runner, request, 82, 7, LanePick::Top1)?,
        begin_lane(
            bundle,
            gpus,
            runner,
            request,
            83,
            9,
            LanePick::SampledLogits,
        )?,
    ];
    step_rows(
        bundle,
        gpus,
        &mut lanes,
        &[(81, 51), (83, 53)],
        exact,
        SharedPair::SameInput,
        0,
    )?;

    discard_lane(bundle, gpus, &mut lanes, 81);
    lanes.push(begin_lane(
        bundle,
        gpus,
        runner,
        request,
        84,
        29,
        LanePick::SampledLogits,
    )?);
    lanes.push(begin_lane(
        bundle,
        gpus,
        runner,
        request,
        85,
        29,
        LanePick::SampledLogits,
    )?);

    for commit in 0..3 {
        let input = 60 + commit as u32;
        let outputs = step_rows(
            bundle,
            gpus,
            &mut lanes,
            &[(85, input), (84, input)],
            exact,
            SharedPair::SameInput,
            commit + 1,
        )?;
        let control = outputs.iter().find(|(tag, _)| *tag == 85).unwrap();
        let reused = outputs.iter().find(|(tag, _)| *tag == 84).unwrap();
        match (&control.1, &reused.1) {
            (DecodeOut::Logits(a), DecodeOut::Logits(b)) => {
                assert_logits_equal(a, b, &format!("abort reuse commit {commit}"));
            }
            _ => panic!("abort reuse expects logits"),
        }
        assert_eq!(
            lane_state_digest(bundle, gpus, lane_mut(&mut lanes, 85), None),
            lane_state_digest(bundle, gpus, lane_mut(&mut lanes, 84), None),
            "abort reuse state at commit {commit}"
        );
    }
    if exact != hipfire_config::LaneRowExact::Off {
        // A shared record can differ from singleton state even for the same tokens.
        // Keep one as a negative control and replay the other as an exact turn.
        let lane = lane_mut(&mut lanes, 84);
        let mut tokens = lane.prompt.clone();
        tokens.extend_from_slice(&lane.ran);
        tokens.push(63);
        let pick = if class_row_exact(exact, LanePick::SeededLogits.class()) {
            LanePick::SeededLogits
        } else {
            LanePick::GreedyLogits
        };
        let expected = forward::decode_step(
            &bundle.config,
            &bundle.weights,
            &mut lane.reference,
            &mut gpus.devices[0],
            63,
            (tokens.len() - 1) as u32,
        )?;
        let outputs = MeshLanes::step_lanes(bundle, gpus, &[(85, 63, pick)])?;
        let DecodeOut::Logits(shared) = &outputs[0] else {
            panic!("expected exact continuation logits");
        };
        assert!(shared.iter().all(|v| v.is_finite()));
        let logits_differ = shared.len() != expected.len()
            || shared
                .iter()
                .zip(expected.iter())
                .any(|(a, b)| a.to_bits() != b.to_bits());
        MeshLanes::unpark(bundle, gpus, 85, &tokens, None).map_err(|error| error.to_string())?;
        let gpu = &gpus.devices[0];
        eprintln!(
            "shared continuation differs from cold: logits={}, KV+conv={}",
            logits_differ,
            state_digest(gpu, &bundle.state) != state_digest(gpu, &lane.reference)
        );
        MeshLanes::free_lane(bundle, lane.tag);
        bundle.begin_prompt(gpus, &tokens, 0)?;
        for end in 1..=tokens.len() {
            let (done, logits) = runner.prompt_epoch(request, bundle, gpus, &tokens, 1)?;
            assert_eq!(done, end);
            if done == tokens.len() {
                assert_logits_equal(&logits.unwrap(), &expected, "exact continuation");
                assert_state_equal(
                    &gpus.devices[0],
                    &bundle.state,
                    &lane.reference,
                    "exact continuation",
                );
            }
        }
        MeshLanes::park(
            bundle,
            gpus,
            lane.tag,
            &tokens,
            &[],
            argmax(&expected),
            MAX_SEQ - tokens.len(),
        )
        .map_err(|error| error.to_string())?;
    }
    clear_lanes(bundle, gpus, &mut lanes);
    Ok(())
}

fn run_shared_repeat(
    bundle: &mut Lfm3Bundle,
    gpus: &mut Gpus,
    runner: &mut MeshRunner,
    request: &MeshRequest,
    exact: hipfire_config::LaneRowExact,
    alternate: bool,
) -> Result<LaneTrace, String> {
    // The normal layout uses identity row slots; the alternate layout reverses them.
    let peer_tag = if alternate { 112 } else { 103 };
    let mut lanes = if alternate {
        vec![
            begin_lane(
                bundle,
                gpus,
                runner,
                request,
                peer_tag,
                23,
                LanePick::GreedyLogits,
            )?,
            begin_lane(
                bundle,
                gpus,
                runner,
                request,
                100,
                11,
                LanePick::GreedyLogits,
            )?,
        ]
    } else {
        vec![
            begin_lane(
                bundle,
                gpus,
                runner,
                request,
                100,
                11,
                LanePick::GreedyLogits,
            )?,
            begin_lane(
                bundle,
                gpus,
                runner,
                request,
                peer_tag,
                19,
                LanePick::GreedyLogits,
            )?,
        ]
    };
    for tag in 300..303 {
        lanes.push(begin_lane(
            bundle,
            gpus,
            runner,
            request,
            tag,
            29 + (tag - 300) as u32,
            LanePick::GreedyLogits,
        )?);
    }

    // Keep the long peer one position ahead of the tracked lane.
    step_rows(
        bundle,
        gpus,
        &mut lanes,
        &[(peer_tag, input_at(peer_tag, 0))],
        exact,
        SharedPair::SameInput,
        0,
    )?;

    let mut trace = LaneTrace::default();
    for commit in 0..=OFF_COMMITS {
        let tracked_position = lane_mut(&mut lanes, 100).reference.n_tokens;
        let mut inputs = vec![
            (100, input_at(100, commit)),
            (peer_tag, input_at(peer_tag, commit + 1)),
        ];
        if (255..=257).contains(&tracked_position) {
            let short_tag = 300 + (tracked_position - 255) as u64;
            inputs.push((short_tag, input_at(short_tag, 0)));
        }
        let outputs = step_rows(
            bundle,
            gpus,
            &mut lanes,
            &inputs,
            exact,
            SharedPair::SameInput,
            commit + 1,
        )?;
        let (_, output) = outputs.iter().find(|(tag, _)| *tag == 100).unwrap();
        let DecodeOut::Logits(row) = output else {
            panic!("tracked lane must return logits");
        };
        trace.logits.push(logits_digest(row));
        if commit < OFF_COMMITS {
            trace.states.push(lane_state_digest(
                bundle,
                gpus,
                lane_mut(&mut lanes, 100),
                (alternate && commit + 1 == OFF_COMMITS).then_some(WindowProbe::Expired),
            ));
        }
    }
    // Include the first visible V row this time. Only the alternate layout must change.
    lane_state_digest(
        bundle,
        gpus,
        lane_mut(&mut lanes, 100),
        alternate.then_some(WindowProbe::OldestVisible),
    );
    let rows = [
        (100, input_at(100, OFF_COMMITS + 1), LanePick::GreedyLogits),
        (
            peer_tag,
            input_at(peer_tag, OFF_COMMITS + 2),
            LanePick::GreedyLogits,
        ),
    ];
    let outputs = MeshLanes::step_lanes(bundle, gpus, &rows)?;
    let DecodeOut::Logits(row) = &outputs[0] else {
        panic!("window probe must return logits");
    };
    trace.boundary_logits = logits_digest(row);
    clear_lanes(bundle, gpus, &mut lanes);
    Ok(trace)
}

fn prove_committed_cold_replay(
    bundle: &mut Lfm3Bundle,
    gpus: &mut Gpus,
    runner: &mut MeshRunner,
    request: &MeshRequest,
    exact: hipfire_config::LaneRowExact,
) -> Result<(), String> {
    let tag = 400;
    let mut lanes = vec![begin_lane(
        bundle,
        gpus,
        runner,
        request,
        tag,
        31,
        LanePick::SeededLogits,
    )?];
    lanes.push(begin_lane(
        bundle,
        gpus,
        runner,
        request,
        401,
        17,
        LanePick::Top1,
    )?);
    for commit in 0..3 {
        step_rows(
            bundle,
            gpus,
            &mut lanes,
            &[(tag, input_at(tag, commit)), (401, input_at(401, commit))],
            exact,
            SharedPair::SameInput,
            commit,
        )?;
    }
    // Replace the reference with a cold replay, keeping the lane's committed state.
    let lane = lane_mut(&mut lanes, tag);
    let mut cold = Lfm3State::new_with_max_seq(&mut gpus.devices[0], &bundle.config, MAX_SEQ)?;
    for (position, &token) in lane.prompt.iter().chain(&lane.ran).enumerate() {
        forward::decode_step(
            &bundle.config,
            &bundle.weights,
            &mut cold,
            &mut gpus.devices[0],
            token,
            position as u32,
        )?;
    }
    std::mem::replace(&mut lane.reference, cold).free_gpu(&mut gpus.devices[0]);
    lane.pick = LanePick::GreedyLogits;
    for commit in 0..3 {
        let next = commit + 3;
        let outputs = step_rows(
            bundle,
            gpus,
            &mut lanes,
            &[(tag, input_at(tag, next)), (401, input_at(401, next))],
            exact,
            SharedPair::SameInput,
            next,
        )?;
        assert!(matches!(outputs[0].1, DecodeOut::Logits(_)));
    }
    clear_lanes(bundle, gpus, &mut lanes);
    Ok(())
}

fn run_exact_singleton(
    bundle: &mut Lfm3Bundle,
    gpus: &mut Gpus,
    runner: &mut MeshRunner,
    request: &MeshRequest,
    exact: hipfire_config::LaneRowExact,
    peer: LanePick,
) -> Result<(), String> {
    let mut lanes = vec![
        begin_lane(
            bundle,
            gpus,
            runner,
            request,
            200,
            11,
            LanePick::GreedyLogits,
        )?,
        begin_lane(bundle, gpus, runner, request, 201, 13, LanePick::Top1)?,
        begin_lane(bundle, gpus, runner, request, 202, 17, LanePick::Top1)?,
        begin_lane(bundle, gpus, runner, request, 203, 19, peer)?,
        begin_lane(
            bundle,
            gpus,
            runner,
            request,
            204,
            23,
            LanePick::SampledLogits,
        )?,
    ];
    for commit in 0..EXACT_COMMITS {
        step_rows(
            bundle,
            gpus,
            &mut lanes,
            &[
                (203, input_at(203, commit)),
                (202, input_at(202, commit)),
                (200, input_at(200, commit)),
                (204, input_at(204, commit)),
            ],
            exact,
            SharedPair::SampledPair,
            commit,
        )?;
    }
    clear_lanes(bundle, gpus, &mut lanes);
    Ok(())
}

#[test]
#[ignore = "requires gfx1151 and LFM3_MODEL pointing to lfm3-1.7b.mq4p"]
fn lfm3_lane_oracle_exactness_isolation_and_reuse() -> Result<(), String> {
    let mut gpu = Gpu::init().unwrap();
    assert_eq!(gpu.arch, "gfx1151", "this oracle targets gfx1151");
    let mut model = hipfire_loader::load_model(
        &std::env::var("LFM3_MODEL").unwrap(),
        MAX_SEQ,
        None,
        None,
        None,
        None,
        1,
        Default::default(),
        &mut gpu,
    )?;
    let bundle = model.lfm3_mut().expect("LFM3 bundle");
    let mut gpus = Gpus::single(gpu, bundle.config.num_hidden_layers);
    bundle
        .stage_engine_lanes(&mut gpus.devices[0], LANE_CAPACITY, true, None)
        .expect("LFM3 stages lanes")?;
    assert_eq!(MeshLanes::lane_capacity(bundle), LANE_CAPACITY);

    let mut runner = MeshRunner::new(gpus.mesh.clone())?;
    let request = runner.begin(bundle, &mut gpus)?;
    let exact = hipfire_config::qwen4_lane_row_exact();
    prove_abort_reuse(bundle, &mut gpus, &mut runner, &request, exact)?;
    if exact == hipfire_config::LaneRowExact::Off {
        let first = run_shared_repeat(bundle, &mut gpus, &mut runner, &request, exact, false)?;
        let second = run_shared_repeat(bundle, &mut gpus, &mut runner, &request, exact, true)?;
        assert_eq!(
            first.logits, second.logits,
            "shared logits across lane layouts"
        );
        assert_eq!(
            first.states, second.states,
            "shared KV+conv across lane layouts"
        );
        assert_ne!(
            first.boundary_logits, second.boundary_logits,
            "sliding attention ignored the oldest visible V row"
        );
    } else {
        if class_row_exact(exact, LanePick::SeededLogits.class()) {
            prove_committed_cold_replay(bundle, &mut gpus, &mut runner, &request, exact)?;
        }
        run_exact_singleton(
            bundle,
            &mut gpus,
            &mut runner,
            &request,
            exact,
            LanePick::SeededLogits,
        )?;
        if class_row_exact(exact, LanePick::SeededLogits.class()) {
            // A lone sampled row above runs singleton math. Exercise a shared pair too.
            run_exact_singleton(
                bundle,
                &mut gpus,
                &mut runner,
                &request,
                exact,
                LanePick::SampledLogits,
            )?;
        }
    }

    runner.end(request, &mut gpus)?;
    hipfire_loader::unload_model(model, &mut gpus.devices[0])
}

/// Replay a prompt token by token on a fresh reference state; returns the
/// state and the last row's logits.
fn singleton_prefill(
    bundle: &Lfm3Bundle,
    gpus: &mut Gpus,
    prompt: &[u32],
) -> Result<(Lfm3State, Vec<f32>), String> {
    let mut reference = Lfm3State::new_with_max_seq(&mut gpus.devices[0], &bundle.config, MAX_SEQ)?;
    let mut logits = Vec::new();
    for (position, &token) in prompt.iter().enumerate() {
        logits = forward::decode_step(
            &bundle.config,
            &bundle.weights,
            &mut reference,
            &mut gpus.devices[0],
            token,
            position as u32,
        )?;
    }
    Ok((reference, logits))
}

/// Compare the conv rings of two states elementwise bitwise (HIPF-2221:
/// mode off must reproduce the singleton replay exactly).
fn assert_conv_equal(gpu: &Gpu, actual: &Lfm3State, expected: &Lfm3State, label: &str) {
    assert_eq!(
        actual.conv_states.len(),
        expected.conv_states.len(),
        "{label}: conv layer count"
    );
    for (a, e) in actual.conv_states.iter().zip(&expected.conv_states) {
        let av = gpu.download_f32(a).unwrap();
        let ev = gpu.download_f32(e).unwrap();
        assert_eq!(av.len(), ev.len(), "{label}: conv ring width");
        assert!(
            av.iter().zip(&ev).all(|(x, y)| x.to_bits() == y.to_bits()),
            "{label}: conv rings differ"
        );
    }
}

/// Compare the conv rings of two states elementwise within the pinned
/// chunked-prefill tolerance.
fn assert_conv_close(gpu: &Gpu, actual: &Lfm3State, expected: &Lfm3State, label: &str) {
    assert_eq!(
        actual.conv_states.len(),
        expected.conv_states.len(),
        "{label}: conv layer count"
    );
    let mut max_abs = 0.0_f32;
    let mut sum_sq = 0.0_f64;
    let mut count = 0usize;
    for (a, e) in actual.conv_states.iter().zip(&expected.conv_states) {
        let av = gpu.download_f32(a).unwrap();
        let ev = gpu.download_f32(e).unwrap();
        assert_eq!(av.len(), ev.len(), "{label}: conv ring width");
        for (&x, &y) in av.iter().zip(&ev) {
            let error = (x - y).abs();
            max_abs = max_abs.max(error);
            sum_sq += f64::from(error).powi(2);
            count += 1;
        }
    }
    let rms = (sum_sq / count.max(1) as f64).sqrt();
    eprintln!("{label}: conv max_abs={max_abs:e} rms={rms:e}");
    assert!(
        max_abs <= CONV_PEAK_LIMIT && rms <= f64::from(CONV_RMS_LIMIT),
        "{label}: conv max_abs={max_abs} rms={rms}"
    );
}

/// Run one greedy decode step on the engine and on the reference; the logits
/// must stay within the mode tolerance and the greedy token must match.
/// Returns the reference's next token.
fn decode_step_close(
    bundle: &mut Lfm3Bundle,
    gpus: &mut Gpus,
    runner: &mut MeshRunner,
    request: &MeshRequest,
    reference: &mut Lfm3State,
    token: u32,
    position: usize,
    exact: hipfire_config::LaneRowExact,
    label: &str,
) -> Result<u32, String> {
    let expected = forward::decode_step(
        &bundle.config,
        &bundle.weights,
        reference,
        &mut gpus.devices[0],
        token,
        position as u32,
    )?;
    let (ran, out) = runner.decode_epoch(request, bundle, gpus, Some(token), false, false)?;
    assert_eq!(ran, token, "{label}: ran token");
    let DecodeOut::Logits(row) = out else {
        return Err(format!("{label}: expected logits"));
    };
    if exact == hipfire_config::LaneRowExact::Off {
        // HIPF-2221: mode off must reproduce the singleton replay bitwise.
        assert_logits_equal(&row, &expected, label);
    } else {
        assert_logits_close(&row, &expected, label, exact, SharedPair::SameInput);
    }
    assert_eq!(argmax(&row), argmax(&expected), "{label}: greedy token");
    Ok(argmax(&expected))
}

/// Overwrite the first `rows` V rows of every SLIDING attention layer with a
/// sentinel Q8 block (scale 1.0, value 127). Full-attention layers keep clean
/// rows: they read every row, so a sentinel there would legitimately change
/// the logits.
fn write_v_sentinel_rows(gpus: &Gpus, bundle: &Lfm3Bundle, rows: usize, label: &str) {
    let mut block = [127u8; 34];
    block[..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // Q8_0 scale = 1 (FP16).
    let values = block.repeat(rows * (bundle.state.kv.kv_dim / 32));
    let mut changed = 0;
    for (index, layer) in bundle.weights.layers.iter().enumerate() {
        if bundle.config.mixer(index) == MixerKind::SlidingAttention {
            let Mixer::Attention(attn) = &layer.mixer else {
                unreachable!()
            };
            let cache = &bundle.state.kv.v_gpu[attn.kv_idx];
            gpus.devices[0]
                .hip
                .memcpy_htod(&cache.buf, &values)
                .unwrap();
            changed += 1;
        }
    }
    assert!(
        changed > 0 && !values.is_empty(),
        "{label}: no sliding layer probed"
    );
}

/// Chunked and joint prefill against the cold singleton replay: logits within
/// the mode tolerance, greedy tokens equal, conv rings within the pinned
/// tolerance, continued decode equal, and the sliding-window edges respected
/// (expired-row probe without teeth, oldest-visible probe with teeth).
#[test]
#[ignore = "requires gfx1151 and LFM3_MODEL pointing to lfm3-1.7b.mq4p"]
fn lfm3_chunked_prefill_oracle() -> Result<(), String> {
    let mut gpu = Gpu::init().unwrap();
    assert_eq!(gpu.arch, "gfx1151", "this oracle targets gfx1151");
    let mut model = hipfire_loader::load_model(
        &std::env::var("LFM3_MODEL").unwrap(),
        MAX_SEQ,
        None,
        None,
        None,
        None,
        1,
        Default::default(),
        &mut gpu,
    )?;
    let bundle = model.lfm3_mut().expect("LFM3 bundle");
    let mut gpus = Gpus::single(gpu, bundle.config.num_hidden_layers);
    bundle
        .stage_engine_lanes(&mut gpus.devices[0], LANE_CAPACITY, true, None)
        .expect("LFM3 stages lanes")?;
    let mut runner = MeshRunner::new(gpus.mesh.clone())?;
    let request = runner.begin(bundle, &mut gpus)?;
    let exact = hipfire_config::qwen4_lane_row_exact();

    // A 300-token prompt crosses the 256 sliding-window edge.
    let prompt: Vec<u32> = (0..300).map(|i| input_at(900, i)).collect();
    let (mut reference, expected_logits) = singleton_prefill(bundle, &mut gpus, &prompt)?;

    bundle.begin_prompt(&mut gpus, &prompt, 0)?;
    let mut end = 0;
    let mut chunks = Vec::new();
    let mut actual_logits = None;
    let prefill_start = std::time::Instant::now();
    while end < prompt.len() {
        let (done, logits) =
            runner.prompt_epoch(&request, bundle, &mut gpus, &prompt, PREFILL_CHUNK)?;
        assert!(done > end, "prompt epoch made no progress");
        chunks.push(done - end);
        end = done;
        if done == prompt.len() {
            actual_logits = logits;
        }
    }
    let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "chunked prefill: {} tokens in {prefill_ms:.1} ms ({:.3} ms/token, indicative)",
        prompt.len(),
        prefill_ms / prompt.len() as f64
    );
    if exact == hipfire_config::LaneRowExact::Off {
        assert_eq!(chunks, [64, 64, 64, 64, 44], "off-mode prefill chunks");
    } else {
        assert!(
            chunks.iter().all(|&chunk| chunk == 1),
            "exact modes keep the singleton cadence: {chunks:?}"
        );
    }
    let actual_logits = actual_logits.ok_or("chunked prefill returned no logits")?;
    assert_eq!(bundle.state.n_tokens, prompt.len(), "prefill position");
    if exact == hipfire_config::LaneRowExact::Off {
        // HIPF-2221: mode off must reproduce the singleton replay bitwise.
        assert_logits_equal(&actual_logits, &expected_logits, "chunked prefill logits");
        assert_conv_equal(
            &gpus.devices[0],
            &bundle.state,
            &reference,
            "chunked prefill conv",
        );
        assert_state_equal(
            &gpus.devices[0],
            &bundle.state,
            &reference,
            "chunked prefill state",
        );
    } else {
        assert_logits_close(
            &actual_logits,
            &expected_logits,
            "chunked prefill logits",
            exact,
            SharedPair::SameInput,
        );
        assert_conv_close(
            &gpus.devices[0],
            &bundle.state,
            &reference,
            "chunked prefill conv",
        );
    }
    assert_eq!(
        argmax(&actual_logits),
        argmax(&expected_logits),
        "chunked prefill greedy token"
    );

    // Continued decode reads the chunk-written KV at every position,
    // including both window edges.
    let mut token = argmax(&expected_logits);
    for step in 0..4 {
        token = decode_step_close(
            bundle,
            &mut gpus,
            &mut runner,
            &request,
            &mut reference,
            token,
            prompt.len() + step,
            exact,
            &format!("chunked prefill decode step {step}"),
        )?;
    }
    reference.free_gpu(&mut gpus.devices[0]);

    if exact == hipfire_config::LaneRowExact::Off {
        // Joint prefill: three cold prompts into their own lanes, one shared
        // forward per chunk. With three active lanes each lane block is 21
        // rows, so the 256 window edge falls inside a block of the 290-token
        // prompt.
        let prompts: Vec<Vec<u32>> = vec![
            (0..100).map(|i| input_at(910, i)).collect(),
            (0..290).map(|i| input_at(911, i)).collect(),
            (0..64).map(|i| input_at(912, i)).collect(),
        ];
        let mut references = Vec::new();
        let mut expecteds = Vec::new();
        for prompt in &prompts {
            let (reference, logits) = singleton_prefill(bundle, &mut gpus, prompt)?;
            references.push(reference);
            expecteds.push(logits);
        }
        let tags = [920u64, 921, 922];
        let joint: Vec<(u64, &[u32], usize)> = tags
            .iter()
            .zip(prompts.iter())
            .map(|(&tag, prompt)| (tag, prompt.as_slice(), 8))
            .collect();
        let outs = {
            let joint_start = std::time::Instant::now();
            let outs = MeshLanes::prefill_joint(bundle, &mut gpus, &joint)
                .map_err(|e| format!("joint prefill: {e:?}"))?;
            let total: usize = prompts.iter().map(|p| p.len()).sum();
            let ms = joint_start.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "joint prefill: {} prompts, {total} tokens in {ms:.1} ms ({:.3} ms/token, indicative)",
                prompts.len(),
                ms / total as f64
            );
            outs
        };
        assert_eq!(outs.len(), prompts.len(), "joint prefill output count");
        for (i, out) in outs.iter().enumerate() {
            let DecodeOut::Logits(row) = out else {
                return Err(format!("joint prefill lane {i}: expected logits"));
            };
            // HIPF-2221: mode off must reproduce the singleton replay bitwise.
            assert_logits_equal(
                row,
                &expecteds[i],
                &format!("joint prefill lane {i} logits"),
            );
            assert_eq!(
                argmax(row),
                argmax(&expecteds[i]),
                "joint prefill lane {i} greedy token"
            );
        }

        // Each lane's state against its cold singleton reference.
        for (i, &tag) in tags.iter().enumerate() {
            MeshLanes::unpark(bundle, &mut gpus, tag, &prompts[i], None)
                .map_err(|e| format!("unpark {tag}: {e:?}"))?;
            assert_eq!(
                bundle.state.n_tokens,
                prompts[i].len(),
                "joint lane {i} unparked position"
            );
            // HIPF-2221: mode off must reproduce the singleton replay bitwise.
            assert_conv_equal(
                &gpus.devices[0],
                &bundle.state,
                &references[i],
                &format!("joint lane {i} conv"),
            );
            assert_state_equal(
                &gpus.devices[0],
                &bundle.state,
                &references[i],
                &format!("joint lane {i} state"),
            );
            let mut token = argmax(&expecteds[i]);
            for step in 0..3 {
                token = decode_step_close(
                    bundle,
                    &mut gpus,
                    &mut runner,
                    &request,
                    &mut references[i],
                    token,
                    prompts[i].len() + step,
                    exact,
                    &format!("joint lane {i} decode step {step}"),
                )?;
            }

            // Expired-row probe on the prompt that crosses the window.
            if prompts[i].len() > bundle.config.sliding_window {
                let window = bundle.config.sliding_window;
                let mut position = prompts[i].len() + 3;
                // Sentinels in the expired V rows must not change the logits.
                let expired = position + 1 - window;
                write_v_sentinel_rows(&gpus, bundle, expired, "expired-row probe");
                token = decode_step_close(
                    bundle,
                    &mut gpus,
                    &mut runner,
                    &request,
                    &mut references[i],
                    token,
                    position,
                    exact,
                    "expired-row probe",
                )?;
                position += 1;
                // A sentinel in the oldest visible row must change them.
                let oldest_visible = position + 1 - window;
                write_v_sentinel_rows(&gpus, bundle, oldest_visible + 1, "oldest-visible probe");
                let expected = forward::decode_step(
                    &bundle.config,
                    &bundle.weights,
                    &mut references[i],
                    &mut gpus.devices[0],
                    token,
                    position as u32,
                )?;
                let (_, out) =
                    runner.decode_epoch(&request, bundle, &mut gpus, Some(token), false, false)?;
                let DecodeOut::Logits(row) = out else {
                    return Err("oldest-visible probe: expected logits".into());
                };
                let max_abs = row
                    .iter()
                    .zip(&expected)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_abs > 0.20,
                    "oldest-visible probe has no teeth: max_abs={max_abs}"
                );
            }
        }
        for reference in references {
            reference.free_gpu(&mut gpus.devices[0]);
        }
    }

    runner.end(request, &mut gpus)?;
    hipfire_loader::unload_model(model, &mut gpus.devices[0])
}

/// Largest absolute difference between two equal-length f32 rows.
fn max_abs_diff(actual: &[f32], expected: &[f32]) -> f32 {
    actual
        .iter()
        .zip(expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max)
}

/// Largest absolute difference between the conv rings of two states.
fn conv_max_abs_diff(gpu: &Gpu, actual: &Lfm3State, expected: &Lfm3State) -> f32 {
    let mut max_abs = 0.0_f32;
    for (a, e) in actual.conv_states.iter().zip(&expected.conv_states) {
        let av = gpu.download_f32(a).unwrap();
        let ev = gpu.download_f32(e).unwrap();
        max_abs = max_abs.max(max_abs_diff(&av, &ev));
    }
    max_abs
}

/// HIPF-2221 probe: attribute the chunked-prefill drift to single ops.
///
/// Each config runs the resident chunked prefill of one 300-token prompt on a
/// fresh state and compares the last row's logits, the conv rings and the KV
/// digest against the cold singleton replay. The configs sweep one batched op
/// group at a time over the all-singleton base, so a config that shows
/// max_abs == 0 everywhere proves its op group batched is bitwise per row,
/// and a config that drifts names the op group that must replay the singleton.
#[test]
#[ignore = "requires gfx1151 and LFM3_MODEL pointing to lfm3-1.7b.mq4p"]
fn lfm3_prefill_ops_probe() -> Result<(), String> {
    let mut gpu = Gpu::init().unwrap();
    assert_eq!(gpu.arch, "gfx1151", "this probe targets gfx1151");
    let mut model = hipfire_loader::load_model(
        &std::env::var("LFM3_MODEL").unwrap(),
        MAX_SEQ,
        None,
        None,
        None,
        None,
        1,
        Default::default(),
        &mut gpu,
    )?;
    let bundle = model.lfm3_mut().expect("LFM3 bundle");
    let mut gpus = Gpus::single(gpu, bundle.config.num_hidden_layers);

    // A 300-token prompt crosses the 256 sliding-window edge.
    let prompt: Vec<u32> = (0..300).map(|i| input_at(900, i)).collect();
    let (reference, expected_logits) = singleton_prefill(bundle, &mut gpus, &prompt)?;
    let reference_digest = state_digest(&gpus.devices[0], &reference);

    let base = PrefillOps::ALL_SINGLETON;
    let configs: Vec<(&str, PrefillOps)> = vec![
        ("all-batched (HIPF-2149 route)", PrefillOps::ALL_BATCHED),
        ("all-singleton", base),
        (
            "all-singleton + batched project (gemm ladder)",
            PrefillOps {
                project: PrefillProject::Batched,
                ..base
            },
        ),
        (
            "all-singleton + rows-exact project",
            PrefillOps {
                project: PrefillProject::RowsExact,
                ..base
            },
        ),
        (
            "all-singleton + batched attention",
            PrefillOps {
                batched_attention: true,
                ..base
            },
        ),
        (
            "all-singleton + batched rope",
            PrefillOps {
                batched_rope: true,
                ..base
            },
        ),
        (
            "all-singleton + batched kv write",
            PrefillOps {
                batched_kv_write: true,
                ..base
            },
        ),
        (
            "all-singleton + batched norms",
            PrefillOps {
                batched_norms: true,
                ..base
            },
        ),
        (
            "all-singleton + batched embed",
            PrefillOps {
                batched_embed: true,
                ..base
            },
        ),
        ("default route", PrefillOps::default()),
    ];

    for (label, ops) in configs {
        let mut state = Lfm3State::new_with_max_seq(&mut gpus.devices[0], &bundle.config, MAX_SEQ)?;
        let scratch = PrefillScratch::new(&mut gpus.devices[0], &bundle.config, MAX_SEQ)?;
        let logits_buf = gpus.devices[0]
            .alloc_tensor(&[bundle.config.vocab_size], rdna_compute::DType::F32)
            .map_err(|e| format!("probe logits alloc: {e:?}"))?;
        let mut start = 0usize;
        while start < prompt.len() {
            let end = (start + PREFILL_CHUNK).min(prompt.len());
            prefill_resident_chunk_ops(
                &bundle.config,
                &bundle.weights,
                &mut state,
                &scratch,
                &mut gpus.devices[0],
                &prompt[start..end],
                start,
                Some(&logits_buf),
                ops,
            )?;
            start = end;
        }
        let actual_logits = gpus.devices[0]
            .download_f32(&logits_buf)
            .map_err(|e| format!("probe logits download: {e:?}"))?;
        let logits_max = max_abs_diff(&actual_logits, &expected_logits);
        let conv_max = conv_max_abs_diff(&gpus.devices[0], &state, &reference);
        let kv_equal = state_digest(&gpus.devices[0], &state) == reference_digest;
        eprintln!(
            "PROBE {label}: logits_max_abs={logits_max:e} conv_max_abs={conv_max:e} kv_digest_equal={kv_equal}"
        );
        state.free_gpu(&mut gpus.devices[0]);
        scratch.free_gpu(&mut gpus.devices[0]);
        let _ = gpus.devices[0].free_tensor(logits_buf);
    }

    reference.free_gpu(&mut gpus.devices[0]);
    hipfire_loader::unload_model(model, &mut gpus.devices[0])
}
